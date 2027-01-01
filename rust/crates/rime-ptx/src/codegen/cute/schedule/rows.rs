//! Unified `TiledProgram` row-wise `[R, C]` element-program PTX lowerer (`#![forbid(unsafe_code)]`).
//!
//! Lowers ANY [`TileOpAttachment::RowProgram`] (`rime.row_map`, `SwiGLU` apart/packed fwd/bwd,
//! pointwise `rime.row_chain`) through ONE vectorized, zero-branch-inner-loop pipeline:
//! - Verifies `TiledProgram` via `verify_schedule` + `validate_schedule_op_contracts_with_attachments`
//!   + `validate_tiled_program_with_access_plan`.
//! - Hoists `held_over` column-invariant hook nodes and all vectorized `(side, entry)` row-0 global
//!   addresses once per row, verifying 16B (`v4`) / 8B (`v2`) alignment for every vectorized input
//!   and output pointer once before entering `L_rm_vec`.
//! - Emits branch-free 128-bit `ld.global.v4` / 64-bit `ld.global.v2` bulk loads & stores, 64-bit
//!   column counters, arbitrary non-power-of-2 scalar tail `L_rm_col`, and single-barrier batched
//!   CTA `RowSums` reduction with convergent warp-0 lane-parallel stores.

use rime_facts::TargetSm;
use rime_schedule::ir::{ScalarDType, TargetCapabilities};
use rime_schedule::tile_graph::{
    GridRemap, RowOutputKind, RowReduceMode, RowReduceStats, TileOpAttachment, TiledProgram,
    validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::VerifiedReport;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule,
    dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::emit::{
    Run, Site, col_vector_entries, defect, emit_load_col_entry_vec_aligned, emit_side_addr,
    emit_where_preloaded_entries, held_over,
};
use crate::codegen::hooks::{
    Axis, Coordinate, Dtype, Extent, Index, Kind, Node, Program, Side, buffer_dtype, side_spec,
    side_specs,
};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    OUTPUT_REG, RowHookRole, RowHookSite, check_param_budget, emit_load_output_ptrs,
    emit_load_side_ptrs, emit_pack_hook_out_elem, emit_store_parted_output, emit_store_row_output,
    emit_store_rowsum_lane, emit_store_rowsum_output, emit_vec_store_b32, hook_out_io_dtype,
    validate_row_program,
};
use crate::codegen::rows::plan::{ROW_CONTROL_REGISTERS, RowSpecError};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_block_reduce_f32, emit_or_aligned_ptr,
    emit_warp_prefix_reduce_f32, emit_warp_reduce_f32, finalize_planned_row_kernel,
    io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
};
use crate::codegen::rows::row_map::{
    RowMapOut, row_map_price_opts, row_map_smem_bytes, row_map_vec_width_and_regs,
};

use super::{LoweredSchedule, ScheduleLowerError};

/// Verifies caller-supplied `facts` match the requested `target_sm` (matching `plan_row_kernel`).
pub(crate) fn check_row_facts(
    target_sm: TargetSm,
    facts: NvidiaTargetFacts,
) -> Result<(), RowSpecError> {
    if target_sm != facts.target_sm {
        return Err(RowSpecError::Legalize(
            crate::codegen::legalize::IsaLegalityError::CatalogFactUnavailable,
        ));
    }
    Ok(())
}

/// Converts a `ReductionIoDType` to the corresponding `hooks::Dtype`.
pub(crate) const fn io_to_hook_dtype(dt: ReductionIoDType) -> Dtype {
    match dt {
        ReductionIoDType::Bf16 => Dtype::Bf16,
        ReductionIoDType::F16 => Dtype::F16,
        ReductionIoDType::F32 => Dtype::F32,
    }
}

/// Converts a `hooks::Dtype` to the closest `rime-schedule` `ScalarDType` for `TiledProgram` views
/// (exact `hooks::Dtype` including `F8E8M0`/`Pred`/`U8` is carried losslessly in `program_canonical`).
pub(crate) const fn hook_dtype_to_scalar(dt: Dtype) -> ScalarDType {
    match dt {
        Dtype::Bf16 => ScalarDType::Bf16,
        Dtype::F16 => ScalarDType::F16,
        Dtype::F32 => ScalarDType::F32,
        Dtype::F8E4M3 => ScalarDType::F8E4M3,
        Dtype::F8E5M2 => ScalarDType::F8E5M2,
        Dtype::F8E8M0 | Dtype::Pred | Dtype::U8 => ScalarDType::Bool,
        Dtype::U32 => ScalarDType::U32,
    }
}

/// Converts a `rime-schedule` `ScalarDType` back to `ReductionIoDType` for row kernels.
const fn scalar_to_io_dtype(dt: ScalarDType) -> Result<ReductionIoDType, RowSpecError> {
    match dt {
        ScalarDType::Bf16 => Ok(ReductionIoDType::Bf16),
        ScalarDType::F16 => Ok(ReductionIoDType::F16),
        ScalarDType::F32 => Ok(ReductionIoDType::F32),
        _ => Err(RowSpecError::InvalidChainConfig),
    }
}

/// Converts a `RowMapOut` descriptor to its device-agnostic `RowOutputKind`.
pub(crate) const fn row_map_out_to_kind(out: RowMapOut) -> RowOutputKind {
    match out {
        RowMapOut::Row(_) => RowOutputKind::Row,
        RowMapOut::Parted { parts, .. } => RowOutputKind::Parted { parts },
        RowMapOut::RowSums { count, .. } => RowOutputKind::RowSums { count },
        RowMapOut::RowSumScalar(_) => RowOutputKind::RowSumScalar,
    }
}

struct DecodedRowProgram {
    hooks_prog: Program,
    outputs: Vec<RowMapOut>,
    total_rowsums: usize,
    threads: u32,
    warps: u32,
    min_cta_per_sm: u32,
    accurate: bool,
    uses_pdl: bool,
}

fn decode_single_elem_op(
    prog: &TiledProgram,
) -> Result<(&[rime_schedule::ir::BufferId], rime_schedule::ir::BufferId), RowSpecError> {
    if prog.schedule.ops.len() != 1
        || prog.grid_remap != GridRemap::Identity
        || prog.schedule.grid != [1, 1, 1]
        || prog.schedule.block[1] != 1
        || prog.schedule.block[2] != 1
        || !prog.tile_maps.is_empty()
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let rime_schedule::ir::ScheduleOp::Elementwise { inputs, output, role: 0, .. } =
        &prog.schedule.ops[0]
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    Ok((inputs.as_slice(), *output))
}

fn validate_row_min_cta(
    threads: u32,
    smem_bytes: u32,
    min_cta_per_sm: u32,
    facts: NvidiaTargetFacts,
) -> Result<u32, RowSpecError> {
    if min_cta_per_sm == 0 {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if min_cta_per_sm > facts.resident_blocks
        || u64::from(threads) * u64::from(min_cta_per_sm) > u64::from(facts.resident_threads)
    {
        return Err(RowSpecError::ThreadsExceedHardwareLimit);
    }
    match crate::codegen::rows::plan::cta_smem_cap(facts, min_cta_per_sm) {
        Some(cap) if smem_bytes <= cap => Ok(min_cta_per_sm),
        _ => Err(RowSpecError::SmemBudgetInsufficient),
    }
}

fn count_gmem_views(prog: &TiledProgram) -> usize {
    prog.schedule
        .views
        .iter()
        .filter(|v| v.space == rime_schedule::ir::MemorySpace::Gmem)
        .count()
}

fn check_row_scratch_view(prog: &TiledProgram, want_smem: u32) -> Result<(), RowSpecError> {
    let non_gmem: Vec<_> = prog
        .schedule
        .views
        .iter()
        .filter(|v| v.space != rime_schedule::ir::MemorySpace::Gmem)
        .collect();
    if want_smem == 0 {
        return if non_gmem.is_empty() {
            Ok(())
        } else {
            Err(RowSpecError::InvalidChainConfig)
        };
    }
    let [scratch] = non_gmem.as_slice() else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    if scratch.space != rime_schedule::ir::MemorySpace::Smem
        || scratch.is_output
        || scratch.dtype != ScalarDType::U32
        || scratch.shape != [u64::from(want_smem.div_ceil(4))]
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    Ok(())
}

fn parse_and_validate_row_hook(
    canonical: &str,
    lanes: u8,
    facts: NvidiaTargetFacts,
) -> Result<Program, RowSpecError> {
    let prog = Program::parse(canonical).map_err(|_| RowSpecError::InvalidChainConfig)?;
    validate_row_program(&prog, lanes, facts)?;
    Ok(prog)
}

fn check_row_pdl(uses_pdl: bool, facts: NvidiaTargetFacts) -> Result<(), RowSpecError> {
    if uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    Ok(())
}

fn extent_scalar_rule(ext: Extent) -> ScalarParamRule {
    if ext.div == 1 {
        ScalarParamRule::EqArgDim { arg: ext.arg, dim: ext.dim }
    } else {
        ScalarParamRule::EqArgDiv { arg: ext.arg, dim: ext.dim, div: u32::from(ext.div) }
    }
}

fn append_row_shape_params(
    params: &mut Vec<PtxParam>,
    param_roles: &mut Vec<FormalParamRole>,
    scalar_rules: &mut Vec<ScalarParamRule>,
    rows_ext: Extent,
    cols_ext: Extent,
) -> GridDimRule {
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([extent_scalar_rule(rows_ext), extent_scalar_rule(cols_ext)]);
    if rows_ext.div == 1 {
        GridDimRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim }
    } else {
        GridDimRule::CeilDivArgDim {
            arg: rows_ext.arg,
            dim: rows_ext.dim,
            div: u32::from(rows_ext.div),
            mul: 1,
        }
    }
}

fn decode_row_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<DecodedRowProgram, RowSpecError> {
    let (op_inputs, op_output) = decode_single_elem_op(prog)?;
    let Some(TileOpAttachment::RowProgram {
        program_canonical, outputs: kind_bindings, accurate, uses_pdl, min_cta_per_sm, ..
    }) = prog.op_attachment(0)
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    check_row_pdl(*uses_pdl, facts)?;
    let hooks_prog = parse_and_validate_row_hook(program_canonical, 0, facts)?;
    if hooks_prog.sides().is_empty()
        || kind_bindings.is_empty()
        || op_inputs.len() != hooks_prog.sides().len()
        || count_gmem_views(prog) != op_inputs.len() + kind_bindings.len()
        || kind_bindings[0].0 != op_output
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut seen_views = std::collections::BTreeSet::new();
    for (&vid, side) in op_inputs.iter().zip(hooks_prog.sides()) {
        if !seen_views.insert(vid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(view) = prog.schedule.views.iter().find(|v| v.id == vid) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if view.space != rime_schedule::ir::MemorySpace::Gmem
            || view.is_output
            || view.dtype != hook_dtype_to_scalar(side.dtype)
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    let mut outputs = Vec::with_capacity(kind_bindings.len());
    let mut offset = 0usize;
    let mut total_rowsums = 0usize;
    for &(out_vid, kind) in kind_bindings {
        if !seen_views.insert(out_vid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let count = match kind {
            RowOutputKind::Row | RowOutputKind::RowSumScalar => 1usize,
            RowOutputKind::Parted { parts } => usize::from(parts),
            RowOutputKind::RowSums { count } => usize::from(count),
        };
        if count == 0 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(slice) = hooks_prog.outputs().get(offset..offset + count) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        let dt = slice[0].dtype;
        if slice.iter().any(|o| o.dtype != dt) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(view) = prog.schedule.views.iter().find(|v| v.id == out_vid) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if view.space != rime_schedule::ir::MemorySpace::Gmem
            || !view.is_output
            || view.dtype != hook_dtype_to_scalar(dt)
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
        match kind {
            RowOutputKind::Row => outputs.push(RowMapOut::Row(dt)),
            RowOutputKind::Parted { parts } => outputs.push(RowMapOut::Parted { parts, dtype: dt }),
            RowOutputKind::RowSums { count } => {
                if dt.kind() != Kind::F32 {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                total_rowsums += usize::from(count);
                outputs.push(RowMapOut::RowSums { count, dtype: dt });
            }
            RowOutputKind::RowSumScalar => {
                if dt.kind() != Kind::F32 {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                total_rowsums += 1;
                outputs.push(RowMapOut::RowSumScalar(dt));
            }
        }
        offset += count;
    }
    if offset != hooks_prog.outputs().len() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let threads = prog.schedule.block[0];
    if threads == 0 || !threads.is_multiple_of(32) || threads > facts.max_threads_per_block {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let warps = threads / 32;
    let want_smem = row_map_smem_bytes(total_rowsums, warps, facts.max_smem_bytes)?;
    check_row_scratch_view(prog, want_smem)?;
    let min_cta_per_sm = validate_row_min_cta(threads, want_smem, *min_cta_per_sm, facts)?;
    let live_regs = ROW_CONTROL_REGISTERS + 16 + u32::try_from(total_rowsums).unwrap_or(255);
    if live_regs > facts.thread_registers {
        return Err(RowSpecError::InvalidChainConfig);
    }
    Ok(DecodedRowProgram {
        hooks_prog,
        outputs,
        total_rowsums,
        threads,
        warps,
        min_cta_per_sm,
        accurate: *accurate,
        uses_pdl: *uses_pdl,
    })
}

fn row_program_legalize_dtype(program: &Program) -> ReductionIoDType {
    let any_bf16 = program.sides().iter().any(|s| matches!(s.dtype, Dtype::Bf16))
        || program.outputs().iter().any(|o| matches!(o.dtype, Dtype::Bf16));
    if any_bf16 {
        ReductionIoDType::Bf16
    } else {
        ReductionIoDType::F32
    }
}

type RowAnchor = (usize, u8, u16);

fn side_slice_anchors(sides: &[Side]) -> Result<(RowAnchor, RowAnchor), RowSpecError> {
    let row_anchor = sides
        .iter()
        .enumerate()
        .find_map(|(i, s)| match s.index.row {
            Axis::Block(1) => Some((i, 0u8, 1u16)),
            Axis::Part { count, .. } | Axis::Parts(count) => Some((i, 0u8, count)),
            _ => None,
        })
        .ok_or(RowSpecError::InvalidChainConfig)?;
    let col_anchor = sides
        .iter()
        .enumerate()
        .find_map(|(i, s)| {
            let col_dim = u8::try_from(s.index.rank().checked_sub(1)?).ok()?;
            match s.index.col {
                Axis::Block(1) => Some((i, col_dim, 1u16)),
                Axis::Part { count, .. } | Axis::Parts(count) => Some((i, col_dim, count)),
                _ => None,
            }
        })
        .ok_or(RowSpecError::InvalidChainConfig)?;
    Ok((row_anchor, col_anchor))
}

fn row_program_anchors(program: &Program) -> Result<(RowAnchor, RowAnchor), RowSpecError> {
    side_slice_anchors(program.sides())
}

fn plan_decoded_row_program(
    dec: &DecodedRowProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let program = &dec.hooks_prog;
    let ((r_idx, r_dim, r_div), (c_idx, c_dim, c_div)) = row_program_anchors(program)?;
    let r_arg = u8::try_from(r_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let c_arg = u8::try_from(c_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let rows_ext = Extent::divided(r_arg, r_dim, r_div);
    let cols_ext = Extent::divided(c_arg, c_dim, c_div);

    let mut side_specs = side_specs(program, rows_ext, cols_ext, DimConstraint::AnyPos)
        .ok_or(RowSpecError::InvalidChainConfig)?;
    side_specs[r_idx].dims[usize::from(r_dim)] = if r_div == 1 {
        DimConstraint::AnyPos
    } else {
        DimConstraint::MultipleOf(u32::from(r_div))
    };
    side_specs[c_idx].dims[usize::from(c_dim)] = if c_div == 1 {
        DimConstraint::AnyPos
    } else {
        DimConstraint::MultipleOf(u32::from(c_div))
    };

    let mut params = Vec::with_capacity(side_specs.len() + dec.outputs.len() + 2);
    let mut param_roles = Vec::with_capacity(side_specs.len() + dec.outputs.len() + 2);
    let mut scalar_rules = Vec::with_capacity(side_specs.len() + dec.outputs.len() + 2);
    let mut arg_specs = Vec::with_capacity(side_specs.len());
    for (idx, buf) in side_specs.into_iter().enumerate() {
        let arg_idx = u8::try_from(idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam {
            name: format!("p_hook_s{idx}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        param_roles.push(FormalParamRole::DeviceArg(arg_idx));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(buf);
    }

    let mut ret_specs = Vec::with_capacity(dec.outputs.len());
    let mut allowed_aliases = Vec::new();
    for (out_idx, &out) in dec.outputs.iter().enumerate() {
        let ret_idx = u8::try_from(out_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam {
            name: format!("p_hook_o{out_idx}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        param_roles.push(FormalParamRole::DeviceRet(ret_idx));
        scalar_rules.push(ScalarParamRule::Any);
        let mut dims = [DimConstraint::AnyPos; 5];
        dims[0] = rows_ext.whole();
        let rank = match out {
            RowMapOut::Row(_) => {
                dims[1] = cols_ext.whole();
                2
            }
            RowMapOut::Parted { parts, .. } => {
                dims[1] = cols_ext
                    .parts(parts)
                    .ok_or(RowSpecError::InvalidChainConfig)?;
                2
            }
            RowMapOut::RowSums { count, .. } => {
                dims[1] = DimConstraint::Fixed(u64::from(count));
                2
            }
            RowMapOut::RowSumScalar(_) => 1,
        };
        let ret_spec = FormalBufferSpec {
            dtype_mask: dtype_bit(buffer_dtype(out.dtype())),
            rank: Some(rank),
            dims,
            same_dtype_as_arg: None,
        };
        if out.row_sum_count().is_none() {
            let expected_parts = match out {
                RowMapOut::Row(_) => 1u16,
                RowMapOut::Parted { parts, .. } => parts,
                RowMapOut::RowSums { .. } | RowMapOut::RowSumScalar(_) => unreachable!(),
            };
            for (arg_i, side) in program.sides().iter().enumerate() {
                let same_geom = matches!(side.index.row, Axis::Block(1))
                    && match (expected_parts, side.index.col) {
                        (1, Axis::Block(1)) => true,
                        (p, Axis::Part { count, .. } | Axis::Parts(count)) if p > 1 && count == p => true,
                        _ => false,
                    };
                if same_geom
                    && side.dtype == out.dtype()
                    && let Ok(arg_u8) = u8::try_from(arg_i)
                {
                    allowed_aliases.push(AliasRule {
                        arg_index: arg_u8,
                        ret_index: ret_idx,
                        required: false,
                    });
                }
            }
        }
        ret_specs.push(ret_spec);
    }

    let grid0 = append_row_shape_params(&mut params, &mut param_roles, &mut scalar_rules, rows_ext, cols_ext);
    check_param_budget(params.len())?;
    let smem_bytes = row_map_smem_bytes(dec.total_rowsums, dec.warps, facts.max_smem_bytes)?;
    let mut formal_abi = plain_row_abi(PlainRowAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        threads_per_block: dec.threads,
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
    });
    formal_abi.allowed_aliases = allowed_aliases;
    plan_row_kernel(
        facts.target_sm,
        row_program_legalize_dtype(program),
        dec.threads,
        dec.min_cta_per_sm,
        dec.uses_pdl,
        facts,
        params,
        formal_abi,
    )
}

/// Plans a `TileOpAttachment::RowProgram` without emitting PTX or auditing.
pub(crate) fn plan_tiled_row_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let dec = decode_row_program(prog, facts)?;
    plan_decoded_row_program(&dec, facts)
}

fn emit_program_preloaded_entries_row(
    body: &mut Vec<String>,
    program: &Program,
    site: RowHookSite<'_>,
    wanted: impl Fn(usize) -> bool,
    preloaded: &[((u8, u16), u32)],
    elem_idx: u32,
) -> Vec<String> {
    let side_regs: Vec<String> = (0..program.sides().len())
        .map(|i| format!("%hks{i}"))
        .collect();
    let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
    let hook_site = Site {
        lanes: &[],
        row: site.row,
        col: site.col,
        group: None,
        rows: site.rows,
        cols: site.cols,
        sides: &side_refs,
        accurate: site.accurate,
    };
    match emit_where_preloaded_entries(body, program, &hook_site, wanted, preloaded, elem_idx) {
        Ok(outputs) => outputs,
        Err(err) => {
            defect(body, &err.to_string());
            Vec::new()
        }
    }
}

fn verify_tiled_row_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<std::borrow::Cow<'_, TiledProgram>, RowSpecError> {
    let target_spec = rime_facts::catalog::target_for_sm(facts.target_sm)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let caps = TargetCapabilities::from_target_spec(&target_spec);
    let mut active = prog
        .normalize_zero_trip_loops()
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let (_, access_plan) = TiledProgram::prepare_access(
        &mut active,
        caps,
        |_| RowSpecError::InvalidChainConfig,
        |_| RowSpecError::InvalidChainConfig,
    )?;
    validate_tiled_program_with_access_plan(active.as_ref(), Some(&access_plan))
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    Ok(active)
}

fn push_pack_out_reg_decls(reg_decls: &mut Vec<PtxRegDecl>, slot_dts: &[ReductionIoDType], vlen: u32) {
    let mut f32_ev: Vec<String> = Vec::new();
    let mut b32_ho: Vec<String> = Vec::new();
    for (slot_idx, &dt) in slot_dts.iter().enumerate() {
        if !matches!(dt, ReductionIoDType::F32) {
            f32_ev.push(format!("%f_ho_ev{slot_idx}"));
        }
        let words = (vlen * dt.element_bytes()) / 4;
        for w in 0..words {
            b32_ho.push(format!("%r_ho{slot_idx}_{w}"));
        }
    }
    if !f32_ev.is_empty() {
        let refs: Vec<&str> = f32_ev.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &refs));
    }
    if !b32_ho.is_empty() {
        let refs: Vec<&str> = b32_ho.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &refs));
    }
}

struct VecSideEntryPlan {
    entry: (u8, u16),
    base_slot: u32,
    anchor_idx: usize,
    part_delta: u16,
}

/// Shares ONE hoisted 64-bit base pointer per `Axis::Parts(P)` column-parted input side instead
/// of hoarding `P` live 64-bit pointer registers across `L_rm_vec`.
struct VecSidePlan {
    anchors: Vec<(u8, u16)>,
    entries: Vec<VecSideEntryPlan>,
}

impl VecSidePlan {
    fn from_entries(program: &Program, vec_entries: &[((u8, u16), u32)]) -> Self {
        let mut anchors: Vec<(u8, u16)> = Vec::new();
        let mut side_anchor: std::collections::BTreeMap<u8, (usize, u16)> =
            std::collections::BTreeMap::new();
        let mut entries = Vec::with_capacity(vec_entries.len());
        for &(entry, base_slot) in vec_entries {
            let (side, part) = entry;
            let is_col_parts = matches!(program.sides()[usize::from(side)].index.col, Axis::Parts(_));
            let (anchor_idx, part_delta) = if is_col_parts {
                if let Some(&(a_idx, base_part)) = side_anchor.get(&side) {
                    (a_idx, part.saturating_sub(base_part))
                } else {
                    let a_idx = anchors.len();
                    anchors.push(entry);
                    side_anchor.insert(side, (a_idx, part));
                    (a_idx, 0)
                }
            } else {
                let a_idx = anchors.len();
                anchors.push(entry);
                (a_idx, 0)
            };
            entries.push(VecSideEntryPlan { entry, base_slot, anchor_idx, part_delta });
        }
        Self { anchors, entries }
    }
}

struct VecSideHoist<'a> {
    program: &'a Program,
    side_refs: &'a [&'a str],
    plan: &'a VecSidePlan,
    reg_prefix: &'a str,
    vlen: u32,
    accurate: bool,
}

fn emit_hoist_vec_side_ptrs(
    body: &mut Vec<String>,
    cfg: VecSideHoist<'_>,
    uses_coff2: &mut bool,
    uses_coff4: &mut bool,
) {
    let site_col0 = Site {
        lanes: &[],
        row: "%r_row",
        col: "0",
        group: None,
        rows: "%r_rows",
        cols: "%r_cols",
        sides: cfg.side_refs,
        accurate: cfg.accurate,
    };
    for (a_idx, &entry) in cfg.plan.anchors.iter().enumerate() {
        let eb = cfg.program.sides()[usize::from(entry.0)].dtype.bytes();
        if eb == 2 {
            *uses_coff2 = true;
        } else {
            *uses_coff4 = true;
        }
        emit_side_addr(body, cfg.program, &site_col0, entry);
        let reg = format!("{}{a_idx}", cfg.reg_prefix);
        body.push(format!("mov.u64 {reg}, %hkd0;"));
        emit_or_aligned_ptr(body, "%rd_al", &reg, (cfg.vlen * eb).min(16));
    }
    for ep in &cfg.plan.entries {
        if ep.part_delta > 0 {
            let eb = cfg.program.sides()[usize::from(ep.entry.0)].dtype.bytes();
            let step_bytes = u64::from(ep.part_delta) * u64::from(eb);
            body.push(format!("mul.lo.u64 %rd_tmp, %rd_cols, {step_bytes};"));
            emit_or_aligned_ptr(body, "%rd_al", "%rd_tmp", (cfg.vlen * eb).min(16));
        }
    }
}

fn emit_preload_vec_chunk_at_elem(
    body: &mut Vec<String>,
    program: &Program,
    plan: &VecSidePlan,
    reg_prefix: &str,
    vlen: u32,
    e: u32,
) {
    for ep in &plan.entries {
        let dtype = program.sides()[usize::from(ep.entry.0)].dtype;
        let eb = dtype.bytes();
        let chunk = (16 / eb).min(vlen);
        if e.is_multiple_of(chunk) {
            let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
            if ep.part_delta == 0 {
                body.push(format!("add.u64 %rd_ptr, {reg_prefix}{}, {coff};", ep.anchor_idx));
            } else {
                let step_bytes = u64::from(ep.part_delta) * u64::from(eb);
                body.push(format!("mul.lo.u64 %rd_tmp, %rd_cols, {step_bytes};"));
                body.push(format!("add.u64 %rd_ptr, {reg_prefix}{}, %rd_tmp;", ep.anchor_idx));
                body.push(format!("add.u64 %rd_ptr, %rd_ptr, {coff};"));
            }
            emit_load_col_entry_vec_aligned(body, dtype, "%rd_ptr", e * eb, chunk, ep.base_slot);
        }
    }
}

/// Verifies `prog` (`RowProgram`) against `rime-schedule` contracts and emits ONE certified,
/// vectorized `[R, C]` PTX `GeneratedKernel`.
pub(crate) fn emit_tiled_row_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let active = verify_tiled_row_program(prog, facts)?;
    emit_verified_row_program_kernel(active.as_ref(), emitter, facts)
}

fn emit_verified_row_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let dec = decode_row_program(prog, facts)?;
    let planned = plan_decoded_row_program(&dec, facts)?;
    let program = &dec.hooks_prog;
    let outputs = &dec.outputs;
    let stride = dec.threads;
    let total_rowsums = dec.total_rowsums;

    let price_opts = row_map_price_opts(program, outputs);
    let (vlen, _) = row_map_vec_width_and_regs(price_opts, stride, facts);
    let vec_entries = if vlen > 1 {
        col_vector_entries(program, vlen)
    } else {
        Vec::new()
    };
    let vec_side_plan = VecSidePlan::from_entries(program, &vec_entries);
    let can_vec = vlen > 1;
    let held = held_over(program, Run { along: Coordinate::Col, length: 0 });
    let has_held = held.iter().any(|&h| h);

    let mut body = Vec::with_capacity(256);
    body.push("// Unified TiledProgram row-wise element program (cute::schedule::rows)".into());
    if dec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_side_ptrs(&mut body, program.sides().len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, outputs.len());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("cvt.u64.u32 %rd_cols, %r_cols; cvt.u64.u32 %rd_tid, %r_tid;".into());

    if has_held {
        let site0 = RowHookSite::standard(RowHookRole::Cotangent, "0", dec.accurate);
        emit_program_preloaded_entries_row(&mut body, program, site0, |i| held[i], &[], 0);
    }

    let uses_smem = total_rowsums > 0 && dec.warps > 1;
    if total_rowsums > 0 {
        if uses_smem {
            body.push("and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
            body.push("mov.u64 %rd_smem_tmp, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        }
        for slot in 0..total_rowsums {
            body.push(format!("mov.f32 %f_rs{slot}, 0f00000000;"));
        }
    }

    #[derive(Clone, Copy)]
    enum VecSlotDest {
        Packed(usize, ReductionIoDType),
        RowSum(usize),
    }
    let mut slot_dts: Vec<ReductionIoDType> = Vec::new();
    let mut vec_slot_dests: Vec<VecSlotDest> = Vec::new();
    let mut vec_out_indices: Vec<usize> = Vec::new();
    let mut uses_coff2 = false;
    let mut uses_coff4 = false;
    if can_vec {
        let mut has_parted_gt1 = false;
        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push("mov.u64 %rd_al, 0;".into());

        // Hoist exact row-0 global byte address and alignment check for EVERY vectorized input
        // `(side, entry)` once per row so the inner `L_rm_vec` loop is 100% branch-free.
        let side_regs: Vec<String> = (0..program.sides().len())
            .map(|i| format!("%hks{i}"))
            .collect();
        let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program,
                side_refs: &side_refs,
                plan: &vec_side_plan,
                reg_prefix: "%rd_hkvr",
                vlen,
                accurate: dec.accurate,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );

        let mut rs_slot = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            if let Some((count, _)) = out.row_sum_count() {
                for _ in 0..count {
                    vec_slot_dests.push(VecSlotDest::RowSum(rs_slot));
                    rs_slot += 1;
                }
                continue;
            }
            let dt = hook_out_io_dtype(out.dtype()).expect("vectorized row program output");
            let eb = dt.element_bytes();
            if eb == 2 {
                uses_coff2 = true;
            } else {
                uses_coff4 = true;
            }
            let row_mult = match out {
                RowMapOut::Row(_) => {
                    let pack_slot = slot_dts.len();
                    slot_dts.push(dt);
                    vec_slot_dests.push(VecSlotDest::Packed(pack_slot, dt));
                    eb
                }
                RowMapOut::Parted { parts, .. } => {
                    if parts > 1 {
                        has_parted_gt1 = true;
                    }
                    for _ in 0..parts {
                        let pack_slot = slot_dts.len();
                        slot_dts.push(dt);
                        vec_slot_dests.push(VecSlotDest::Packed(pack_slot, dt));
                    }
                    u32::from(parts) * eb
                }
                RowMapOut::RowSums { .. } | RowMapOut::RowSumScalar(_) => unreachable!(),
            };
            vec_out_indices.push(out_idx);
            body.push(format!(
                "mul.lo.u64 %rd_tmp, %rd_row_el, {row_mult}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
            ));
            emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), (vlen * eb).min(16));
        }
        body.push("cvt.u32.u64 %r_vtmp, %rd_al; and.b32 %r_vtmp, %r_vtmp, 15;".into());
        if has_parted_gt1 {
            body.push(format!(
                "and.b32 %r_vchk, %r_cols, {}; or.b32 %r_vtmp, %r_vtmp, %r_vchk;",
                vlen - 1
            ));
        }
        body.push("setp.eq.u32 %p_vec, %r_vtmp, 0;".into());
        body.push(format!("and.b32 %r_vlim, %r_cols, {:#x};", !(vlen - 1)));
        body.push("selp.u32 %r_vlim, %r_vlim, 0, %p_vec;".into());
        body.push("cvt.u64.u32 %rd_vlim, %r_vlim;".into());
        body.push(format!("mul.wide.u32 %rd_col, %r_tid, {vlen};"));
        body.push("L_rm_vec: setp.ge.u64 %p_done, %rd_col, %rd_vlim; @%p_done bra L_rm_vec_end;".into());
        body.push("cvt.u32.u64 %r_col, %rd_col;".into());
        if uses_coff2 {
            body.push("shl.b64 %rd_coff2, %rd_col, 1;".into());
        }
        if uses_coff4 {
            body.push("shl.b64 %rd_coff4, %rd_col, 2;".into());
        }
        for e in 0..vlen {
            if e == 0 {
                body.push("mov.u32 %r_ce, %r_col;".into());
            } else {
                body.push(format!("add.u32 %r_ce, %r_col, {e};"));
            }
            emit_preload_vec_chunk_at_elem(&mut body, program, &vec_side_plan, "%rd_hkvr", vlen, e);
            let vsite = RowHookSite::standard(RowHookRole::Cotangent, "%r_ce", dec.accurate);
            let out_regs = emit_program_preloaded_entries_row(
                &mut body,
                program,
                vsite,
                |i| !held[i],
                &vec_entries,
                e,
            );
            for (&dest, hreg) in vec_slot_dests.iter().zip(&out_regs) {
                match dest {
                    VecSlotDest::Packed(pack_slot, dt) => {
                        emit_pack_hook_out_elem(&mut body, pack_slot, dt, e, hreg);
                    }
                    VecSlotDest::RowSum(rs_idx) => {
                        body.push(format!("add.f32 %f_rs{rs_idx}, %f_rs{rs_idx}, {hreg};"));
                    }
                }
            }
        }
        let mut cursor = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            match out {
                RowMapOut::Row(d) => {
                    let dt = hook_out_io_dtype(d).expect("vectorized row program output");
                    let coff = if dt.element_bytes() == 2 { "%rd_coff2" } else { "%rd_coff4" };
                    body.push(format!("add.u64 %rd_ptr, %rd_hkor{out_idx}, {coff};"));
                    emit_vec_store_b32(&mut body, "%rd_ptr", &format!("%r_ho{cursor}_"), vlen, dt);
                    cursor += 1;
                }
                RowMapOut::Parted { parts, dtype } => {
                    let dt = hook_out_io_dtype(dtype).expect("vectorized row program output");
                    let eb = dt.element_bytes();
                    let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
                    body.push(format!("add.u64 %rd_ptr, %rd_hkor{out_idx}, {coff};"));
                    if parts > 1 {
                        body.push(format!("mul.lo.u64 %rd_pstep, %rd_cols, {eb};"));
                    }
                    for p in 0..usize::from(parts) {
                        if p > 0 {
                            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_pstep;".into());
                        }
                        emit_vec_store_b32(&mut body, "%rd_ptr", &format!("%r_ho{}_", cursor + p), vlen, dt);
                    }
                    cursor += usize::from(parts);
                }
                RowMapOut::RowSums { .. } | RowMapOut::RowSumScalar(_) => {}
            }
        }
        body.push(format!(
            "add.u64 %rd_col, %rd_col, {}; bra L_rm_vec; L_rm_vec_end:",
            u64::from(stride) * u64::from(vlen)
        ));
        body.push("add.u64 %rd_col, %rd_vlim, %rd_tid;".into());
    } else {
        body.push("mov.u64 %rd_col, %rd_tid;".into());
    }

    body.push("L_rm_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra L_rm_end;".into());
    body.push("cvt.u32.u64 %r_col, %rd_col;".into());
    let sc_site = RowHookSite::standard(RowHookRole::Cotangent, "%r_col", dec.accurate);
    let out_regs = emit_program_preloaded_entries_row(&mut body, program, sc_site, |i| !held[i], &[], 0);
    let mut k = 0usize;
    let mut rs_slot = 0usize;
    for (out_idx, &out) in outputs.iter().enumerate() {
        match out {
            RowMapOut::Row(dt) => {
                emit_store_row_output(&mut body, out_idx, &out_regs[k], dt, "%r_row", "%r_col", "%r_cols");
                k += 1;
            }
            RowMapOut::Parted { parts, dtype } => {
                for p in 0..u32::from(parts) {
                    emit_store_parted_output(
                        &mut body,
                        out_idx,
                        &out_regs[k + p as usize],
                        dtype,
                        "%r_row",
                        p,
                        u32::from(parts),
                        "%r_col",
                        "%r_cols",
                    );
                }
                k += parts as usize;
            }
            RowMapOut::RowSums { count, .. } => {
                for _ in 0..count {
                    body.push(format!("add.f32 %f_rs{rs_slot}, %f_rs{rs_slot}, {};", out_regs[k]));
                    rs_slot += 1;
                    k += 1;
                }
            }
            RowMapOut::RowSumScalar(_) => {
                body.push(format!("add.f32 %f_rs{rs_slot}, %f_rs{rs_slot}, {};", out_regs[k]));
                rs_slot += 1;
                k += 1;
            }
        }
    }
    body.push(format!("add.u64 %rd_col, %rd_col, {stride}; bra L_rm_col; L_rm_end:"));

    if total_rowsums > 0 {
        let warps = dec.warps;
        let slot_stride = warps * 4;
        for slot in 0..total_rowsums {
            let reg = format!("%f_rs{slot}");
            emit_warp_reduce_f32(&mut body, &reg, &reg, ReduceOp::Sum);
        }
        if warps > 1 {
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_rm_rs_sync;".into());
            body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
            for slot in 0..total_rowsums {
                body.push(format!(
                    "st.shared.f32 [%r_saddr + {}], %f_rs{slot};",
                    (slot as u32) * slot_stride
                ));
            }
            body.push("L_rm_rs_sync: bar.sync 0;".into());
            body.push("setp.eq.u32 %p_w0, %r_warp, 0; @!%p_w0 bra L_exit;".into());
            body.push(format!("setp.lt.u32 %p_inw, %r_lane, {warps};"));
            body.push("shl.b32 %r_soff, %r_lane, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
            for slot in 0..total_rowsums {
                let reg = format!("%f_rs{slot}");
                body.push(format!("mov.f32 {reg}, 0f00000000;"));
                body.push(format!(
                    "@%p_inw ld.shared.f32 {reg}, [%r_saddr + {}];",
                    (slot as u32) * slot_stride
                ));
                emit_warp_prefix_reduce_f32(&mut body, &reg, &reg, ReduceOp::Sum, warps);
            }
        }
        let mut slot = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            if let Some((count, dtype)) = out.row_sum_count() {
                let count_u32 = u32::from(count);
                if count_u32 == 1 {
                    body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_rm_rs_sk_{out_idx};"));
                    emit_store_rowsum_output(&mut body, out_idx, &format!("%f_rs{slot}"), dtype, "%r_row", 0, 1);
                    body.push(format!("L_rm_rs_sk_{out_idx}:"));
                    slot += 1;
                } else {
                    let mut base_s = 0u32;
                    while base_s < count_u32 {
                        let chunk = (count_u32 - base_s).min(32);
                        body.push(format!("mov.f32 %f_sum, %f_rs{slot};"));
                        for l in 1..chunk {
                            body.push(format!(
                                "setp.eq.u32 %p_t0, %r_tid, {l}; selp.f32 %f_sum, %f_rs{}, %f_sum, %p_t0;",
                                slot + (l as usize)
                            ));
                        }
                        body.push(format!(
                            "setp.lt.u32 %p_t0, %r_tid, {chunk}; @!%p_t0 bra L_rm_rs_sk_{out_idx}_{base_s};"
                        ));
                        emit_store_rowsum_lane(
                            &mut body,
                            out_idx,
                            "%f_sum",
                            dtype,
                            "%r_row",
                            base_s,
                            "%r_tid",
                            count_u32,
                        );
                        body.push(format!("L_rm_rs_sk_{out_idx}_{base_s}:"));
                        slot += chunk as usize;
                        base_s += chunk;
                    }
                }
            }
        }
    }

    body.push("L_exit:".into());
    if dec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_cols", "%rd_tid", "%rd_col"],
        ),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done"]),
    ];
    if can_vec {
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_vtmp", "%r_vchk", "%r_vlim", "%r_ce"],
        ));
        let mut u64_vec: Vec<String> = vec![
            "%rd_row_el", "%rd_al", "%rd_vlim", "%rd_tmp", "%rd_ptr", "%rd_pstep",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        if uses_coff2 {
            u64_vec.push("%rd_coff2".into());
        }
        if uses_coff4 {
            u64_vec.push("%rd_coff4".into());
        }
        for k in 0..vec_side_plan.anchors.len() {
            u64_vec.push(format!("%rd_hkvr{k}"));
        }
        for &out_idx in &vec_out_indices {
            u64_vec.push(format!("%rd_hkor{out_idx}"));
        }
        let u64_refs: Vec<&str> = u64_vec.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &u64_refs));
        push_pack_out_reg_decls(&mut reg_decls, &slot_dts, vlen);
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_vec"]));
    }
    if total_rowsums > 0 {
        if uses_smem {
            reg_decls.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_lane", "%r_warp", "%r_smem_base", "%r_soff", "%r_saddr"],
            ));
            reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_smem_tmp"]));
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_lane0", "%p_w0", "%p_inw", "%p_t0"]));
        } else {
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_t0"]));
        }
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_sum", "%f_shfl"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rs", total_rowsums as u32));
    }

    finalize_planned_row_kernel(
        emitter,
        facts,
        planned,
        prog.schedule.name.clone(),
        uses_smem.then(|| "smem_row".into()),
        reg_decls,
        body,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowOutStorage {
    Io(ReductionIoDType),
    Fp8E4M3,
}

struct DecodedRowReduceProgram {
    pre_prog: Program,
    pre_side_args: Vec<usize>,
    post_prog: Option<Program>,
    post_side_args: Vec<usize>,
    reduce: RowReduceMode,
    input_sides: Vec<Side>,
    vlen_io_dtype: ReductionIoDType,
    legalize_dtype: ReductionIoDType,
    row_outputs: Vec<RowOutStorage>,
    aux_sources: Vec<(bool, u16)>,
    threads: u32,
    warps: u32,
    min_cta_per_sm: u32,
    reduce_scratch_bytes: u32,
    stage_cap_elems: u32,
    total_smem_bytes: u32,
    runtime_eps: bool,
    stat_outputs: RowReduceStats,
    warp_per_row: bool,
    precomputed_sum_arg: Option<usize>,
    fp8_scale_output: bool,
    row_width_hint: u32,
    accurate: bool,
    uses_pdl: bool,
}

fn decode_row_reduce_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<DecodedRowReduceProgram, RowSpecError> {
    let (op_inputs, op_output) = decode_single_elem_op(prog)?;
    let Some(TileOpAttachment::RowReduceProgram {
        pre_program,
        pre_side_views,
        post_program,
        post_side_views,
        reduce,
        aux_sources,
        stage_cap_elems,
        outputs: out_views,
        runtime_eps,
        stat_outputs,
        warp_per_row,
        precomputed_sum_view,
        fp8_scale_output,
        accurate,
        uses_pdl,
        min_cta_per_sm,
        row_width_hint,
    }) = prog.op_attachment(0)
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    check_row_pdl(*uses_pdl, facts)?;
    let pre_prog = parse_and_validate_row_hook(pre_program, 0, facts)?;
    let stats_only = post_program.trim().is_empty();
    let post_prog = if stats_only {
        if !matches!(stat_outputs, RowReduceStats::InvStd | RowReduceStats::InvStdAndMsq)
            || *fp8_scale_output
            || !post_side_views.is_empty()
            || aux_sources.iter().any(|&(is_post, _)| is_post)
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
        None
    } else {
        let p = Program::parse(post_program).map_err(|_| RowSpecError::InvalidChainConfig)?;
        if !matches!(p.lanes(), 3 | 4 | 5) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        validate_row_program(&p, p.lanes(), facts)?;
        Some(p)
    };

    let row_out_count = usize::from(!stats_only) + aux_sources.len();
    let expected_outs = row_out_count + stat_outputs.count() + usize::from(*fp8_scale_output);
    if op_inputs.is_empty()
        || out_views.len() != expected_outs
        || out_views.is_empty()
        || out_views[0] != op_output
        || pre_side_views.len() != pre_prog.sides().len()
        || post_side_views.len() != post_prog.as_ref().map_or(0, |p| p.sides().len())
        || count_gmem_views(prog) != op_inputs.len() + out_views.len()
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut seen_views = std::collections::BTreeSet::new();
    let mut input_views = Vec::with_capacity(op_inputs.len());
    for &vid in op_inputs {
        if !seen_views.insert(vid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(view) = prog.schedule.views.iter().find(|v| v.id == vid) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if view.space != rime_schedule::ir::MemorySpace::Gmem || view.is_output {
            return Err(RowSpecError::InvalidChainConfig);
        }
        input_views.push(view);
    }
    if pre_prog.outputs()[0].dtype != Dtype::F32 {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut bound_sides: Vec<Option<Side>> = vec![None; op_inputs.len()];
    let mut map_sides = |side_views: &[rime_schedule::ir::BufferId], hprog: &Program| -> Result<Vec<usize>, RowSpecError> {
        let mut mapped = Vec::with_capacity(side_views.len());
        for (&sv, &side) in side_views.iter().zip(hprog.sides()) {
            let arg_idx = op_inputs
                .iter()
                .position(|&id| id == sv)
                .ok_or(RowSpecError::InvalidChainConfig)?;
            let view = input_views[arg_idx];
            let index_ok = match view.shape.len() {
                1 => match view.dim_names.first().map(String::as_str) {
                    Some("c") => {
                        side.index.row == Axis::Broadcast && side.index.col != Axis::Broadcast
                    }
                    Some("r") => {
                        side.index.row != Axis::Broadcast && side.index.col == Axis::Broadcast
                    }
                    _ => side.index.rank() <= 1,
                },
                2 => side.index.rank() == 2 && !matches!(side.index.col, Axis::Part { .. }),
                _ => false,
            };
            if view.dtype != hook_dtype_to_scalar(side.dtype) || !index_ok {
                return Err(RowSpecError::InvalidChainConfig);
            }
            match bound_sides[arg_idx] {
                None => bound_sides[arg_idx] = Some(side),
                Some(prev) if prev == side => {}
                Some(_) => return Err(RowSpecError::InvalidChainConfig),
            }
            mapped.push(arg_idx);
        }
        Ok(mapped)
    };
    let pre_side_args = map_sides(pre_side_views, &pre_prog)?;
    let post_side_args = match &post_prog {
        Some(p) => map_sides(post_side_views, p)?,
        None => Vec::new(),
    };
    let precomputed_sum_arg = if let Some(sum_vid) = *precomputed_sum_view {
        if !matches!(reduce, RowReduceMode::RmsNorm { .. })
            || *warp_per_row
            || stats_only
            || *fp8_scale_output
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let arg_idx = op_inputs
            .iter()
            .position(|&id| id == sum_vid)
            .ok_or(RowSpecError::InvalidChainConfig)?;
        let view = input_views[arg_idx];
        if view.shape.len() != 1 || view.dtype != ScalarDType::F32 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let row_f32 = Side { dtype: Dtype::F32, index: Index::ROW };
        match bound_sides[arg_idx] {
            None => bound_sides[arg_idx] = Some(row_f32),
            Some(prev) if prev == row_f32 => {}
            Some(_) => return Err(RowSpecError::InvalidChainConfig),
        }
        Some(arg_idx)
    } else {
        None
    };
    let input_sides: Vec<Side> = bound_sides
        .into_iter()
        .enumerate()
        .map(|(idx, s)| {
            if let Some(side) = s {
                Ok(side)
            } else {
                let view = input_views[idx];
                let dtype = io_to_hook_dtype(scalar_to_io_dtype(view.dtype)?);
                let index = match view.shape.len() {
                    1 if view.dim_names.first().map(String::as_str) == Some("r") => Index::ROW,
                    1 => Index::COL,
                    2 => Index::ELEMENT,
                    _ => return Err(RowSpecError::InvalidChainConfig),
                };
                Ok(Side { dtype, index })
            }
        })
        .collect::<Result<_, _>>()?;

    let mut row_outputs = Vec::with_capacity(row_out_count);
    for (out_idx, &oid) in out_views.iter().enumerate() {
        if !seen_views.insert(oid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(view) = prog.schedule.views.iter().find(|v| v.id == oid) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if view.space != rime_schedule::ir::MemorySpace::Gmem || !view.is_output {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if out_idx >= row_out_count {
            if view.shape.len() != 1 || view.dtype != ScalarDType::F32 {
                return Err(RowSpecError::InvalidChainConfig);
            }
            continue;
        }
        if view.shape.len() != 2 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if !stats_only && out_idx == 0 {
            let p_out_dt = post_prog
                .as_ref()
                .ok_or(RowSpecError::InvalidChainConfig)?
                .outputs()[0]
                .dtype;
            if *fp8_scale_output {
                if view.dtype != ScalarDType::F8E4M3Fn || p_out_dt != Dtype::F32 {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                row_outputs.push(RowOutStorage::Fp8E4M3);
            } else {
                let io_dt = scalar_to_io_dtype(view.dtype)?;
                if p_out_dt != io_to_hook_dtype(io_dt) {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                row_outputs.push(RowOutStorage::Io(io_dt));
            }
        } else {
            let aux_i = if stats_only { out_idx } else { out_idx - 1 };
            let (is_post, p_idx) = aux_sources[aux_i];
            let src_prog = if is_post {
                post_prog.as_ref().ok_or(RowSpecError::InvalidChainConfig)?
            } else {
                &pre_prog
            };
            if p_idx == 0 {
                return Err(RowSpecError::InvalidChainConfig);
            }
            let io_dt = scalar_to_io_dtype(view.dtype)?;
            let expected_prog_out = src_prog
                .outputs()
                .get(usize::from(p_idx))
                .ok_or(RowSpecError::InvalidChainConfig)?
                .dtype;
            if expected_prog_out != io_to_hook_dtype(io_dt) {
                return Err(RowSpecError::InvalidChainConfig);
            }
            row_outputs.push(RowOutStorage::Io(io_dt));
        }
    }

    let col_varying_bytes = |hprog: &Program| -> Option<u32> {
        hprog
            .sides()
            .iter()
            .filter(|s| {
                matches!(
                    s.index.col,
                    Axis::Block(_) | Axis::Part { .. } | Axis::Parts(_) | Axis::Member { .. }
                )
            })
            .map(|s| s.dtype.bytes())
            .min()
    };
    let vlen_bytes = col_varying_bytes(&pre_prog)
        .or_else(|| post_prog.as_ref().and_then(col_varying_bytes))
        .unwrap_or_else(|| {
            row_outputs
                .first()
                .and_then(|st| match *st {
                    RowOutStorage::Io(dt) => Some(dt.element_bytes()),
                    RowOutStorage::Fp8E4M3 => Some(2),
                })
                .unwrap_or(2)
        });
    let vlen_io_dtype = if vlen_bytes <= 2 {
        ReductionIoDType::Bf16
    } else {
        ReductionIoDType::F32
    };
    let any_bf16 = input_sides.iter().any(|s| matches!(s.dtype, Dtype::Bf16))
        || row_outputs
            .iter()
            .any(|st| matches!(st, RowOutStorage::Io(ReductionIoDType::Bf16)));
    let legalize_dtype = if any_bf16 {
        ReductionIoDType::Bf16
    } else {
        ReductionIoDType::F32
    };

    let threads = prog.schedule.block[0];
    if threads == 0 || !threads.is_multiple_of(32) || threads > facts.max_threads_per_block {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let warps = threads / 32;
    if *warp_per_row && (*stage_cap_elems != 0 || *fp8_scale_output) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let reduce_scratch_bytes = if *warp_per_row {
        0
    } else {
        (warps * 8).next_multiple_of(128)
    };
    let stage_smem_bytes = stage_cap_elems
        .checked_mul(4)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    let total_smem_bytes = reduce_scratch_bytes
        .checked_add(stage_smem_bytes)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    if total_smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    check_row_scratch_view(prog, total_smem_bytes)?;
    check_param_budget(
        op_inputs.len()
            + out_views.len()
            + 2
            + usize::from(*runtime_eps),
    )?;
    let min_cta_per_sm = validate_row_min_cta(threads, total_smem_bytes, *min_cta_per_sm, facts)?;

    Ok(DecodedRowReduceProgram {
        pre_prog,
        pre_side_args,
        post_prog,
        post_side_args,
        reduce: *reduce,
        input_sides,
        vlen_io_dtype,
        legalize_dtype,
        row_outputs,
        aux_sources: aux_sources.clone(),
        threads,
        warps,
        min_cta_per_sm,
        reduce_scratch_bytes,
        stage_cap_elems: *stage_cap_elems,
        total_smem_bytes,
        runtime_eps: *runtime_eps,
        stat_outputs: *stat_outputs,
        warp_per_row: *warp_per_row,
        precomputed_sum_arg,
        fp8_scale_output: *fp8_scale_output,
        row_width_hint: *row_width_hint,
        accurate: *accurate,
        uses_pdl: *uses_pdl,
    })
}

fn plan_decoded_row_reduce_program(
    dec: &DecodedRowReduceProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let ((r_idx, r_dim, r_div), (c_idx, c_dim, c_div)) = side_slice_anchors(&dec.input_sides)?;
    let r_arg = u8::try_from(r_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let c_arg = u8::try_from(c_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let rows_ext = Extent::divided(r_arg, r_dim, r_div);
    let cols_ext = Extent::divided(c_arg, c_dim, c_div);
    let d_any = DimConstraint::AnyPos;
    let eq_r = rows_ext.whole();
    let eq_c = cols_ext.whole();

    let scalar_row_outs = dec.stat_outputs.count() + usize::from(dec.fp8_scale_output);
    let total_outs = dec.row_outputs.len() + scalar_row_outs;
    let mut params = Vec::with_capacity(dec.input_sides.len() + total_outs + 4);
    let mut param_roles = Vec::with_capacity(params.capacity());
    let mut scalar_rules = Vec::with_capacity(params.capacity());
    let mut arg_specs = Vec::with_capacity(dec.input_sides.len());
    for (idx, side) in dec.input_sides.iter().enumerate() {
        let arg_u8 = u8::try_from(idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam { name: format!("p_hook_s{idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_u8));
        scalar_rules.push(ScalarParamRule::Any);
        let mut spec = side_spec(side, rows_ext, cols_ext, d_any)
            .ok_or(RowSpecError::InvalidChainConfig)?;
        if idx == r_idx {
            spec.dims[usize::from(r_dim)] = if r_div == 1 {
                d_any
            } else {
                DimConstraint::MultipleOf(u32::from(r_div))
            };
        }
        if idx == c_idx {
            spec.dims[usize::from(c_dim)] = if c_div == 1 {
                d_any
            } else {
                DimConstraint::MultipleOf(u32::from(c_div))
            };
        }
        arg_specs.push(spec);
    }
    let mut ret_specs = Vec::with_capacity(total_outs);
    for (out_idx, &storage) in dec.row_outputs.iter().enumerate() {
        let ret_u8 = u8::try_from(out_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam { name: format!("p_hook_o{out_idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_u8));
        scalar_rules.push(ScalarParamRule::Any);
        let buf_dt = match storage {
            RowOutStorage::Io(dt) => io_to_buffer_dtype(dt),
            RowOutStorage::Fp8E4M3 => crate::codegen::tma::BufferDType::F8E4M3Fn,
        };
        ret_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(buf_dt),
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    for s_off in 0..scalar_row_outs {
        let stat_idx = dec.row_outputs.len() + s_off;
        let ret_u8 = u8::try_from(stat_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam { name: format!("p_hook_o{stat_idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(crate::codegen::tma::BufferDType::F32),
            rank: Some(1),
            dims: [eq_r, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    let mut grid0 = append_row_shape_params(&mut params, &mut param_roles, &mut scalar_rules, rows_ext, cols_ext);
    if dec.warp_per_row && dec.warps > 1 {
        let div = dec.warps.saturating_mul(u32::from(r_div));
        grid0 = GridDimRule::CeilDivArgDim { arg: r_arg, dim: r_dim, div, mul: 1 };
    }
    if dec.runtime_eps {
        params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }
    check_param_budget(params.len())?;
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        threads_per_block: dec.threads,
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: dec.total_smem_bytes,
    });
    plan_row_kernel(
        facts.target_sm,
        dec.legalize_dtype,
        dec.threads,
        dec.min_cta_per_sm,
        dec.uses_pdl,
        facts,
        params,
        formal_abi,
    )
}

/// Plans a `TileOpAttachment::RowReduceProgram` without emitting PTX or auditing.
pub(crate) fn plan_tiled_row_reduce_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let dec = decode_row_reduce_program(prog, facts)?;
    plan_decoded_row_reduce_program(&dec, facts)
}

#[derive(Clone, Copy)]
struct RowChunkLoop {
    row_stride: u32,
    lane_reg: &'static str,
    vlen: u32,
    uses_coff2: bool,
    uses_coff4: bool,
}

/// Walks `[0, cols)` in `vlen`-wide vector chunks (`%rd_c < %rd_vlim`), then finishes
/// `[%rd_vlim, cols)` in scalar mode: `chunked_scalar = true` keeps exact per-thread chunked
/// reduction order across alignment (`P1`/`P1B`), while `chunked_scalar = false` uses
/// warp-coalesced `stride = row_stride` steps (`P2`, `coalesced-stores` clean).
fn emit_row_reduce_chunks(
    body: &mut Vec<String>,
    tag: &str,
    cfg: RowChunkLoop,
    chunked_scalar: bool,
    mut emit_body: impl FnMut(&mut Vec<String>, usize),
) {
    let RowChunkLoop { row_stride, lane_reg, vlen, uses_coff2, uses_coff4 } = cfg;
    let chunk_step = u64::from(row_stride) * u64::from(vlen);
    body.push(format!("mul.wide.u32 %rd_c, {lane_reg}, {vlen};"));
    body.push(format!("L_{tag}_V:"));
    body.push("setp.ge.u64 %p_done, %rd_c, %rd_vlim;".into());
    body.push(format!("@%p_done bra L_{tag}_S;"));
    body.push("cvt.u32.u64 %r_col, %rd_c;".into());
    if uses_coff2 {
        body.push("shl.b64 %rd_coff2, %rd_c, 1;".into());
    }
    if uses_coff4 {
        body.push("shl.b64 %rd_coff4, %rd_c, 2;".into());
    }
    emit_body(body, vlen as usize);
    body.push(format!("add.u64 %rd_c, %rd_c, {chunk_step};"));
    body.push(format!("bra L_{tag}_V;"));
    body.push(format!("L_{tag}_S:"));
    if chunked_scalar {
        body.push("setp.ge.u64 %p_done, %rd_c, %rd_cols;".into());
        body.push(format!("@%p_done bra L_{tag}_END;"));
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}_SK:"));
        body.push(format!("setp.ge.u32 %p_done, %r_k, {vlen};"));
        body.push(format!("@%p_done bra L_{tag}_SNEXT;"));
        body.push("cvt.u64.u32 %rd_k, %r_k;".into());
        body.push("add.u64 %rd_col, %rd_c, %rd_k;".into());
        body.push("setp.ge.u64 %p_done, %rd_col, %rd_cols;".into());
        body.push(format!("@%p_done bra L_{tag}_SNEXT;"));
        body.push("cvt.u32.u64 %r_col, %rd_col;".into());
        emit_body(body, 1);
        body.push("add.u32 %r_k, %r_k, 1;".into());
        body.push(format!("bra L_{tag}_SK;"));
        body.push(format!("L_{tag}_SNEXT:"));
        body.push(format!("add.u64 %rd_c, %rd_c, {chunk_step};"));
        body.push(format!("bra L_{tag}_S;"));
    } else {
        body.push(format!("cvt.u64.u32 %rd_k, {lane_reg};"));
        body.push("add.u64 %rd_col, %rd_vlim, %rd_k;".into());
        body.push(format!("L_{tag}_SK:"));
        body.push("setp.ge.u64 %p_done, %rd_col, %rd_cols;".into());
        body.push(format!("@%p_done bra L_{tag}_END;"));
        body.push("cvt.u32.u64 %r_col, %rd_col;".into());
        emit_body(body, 1);
        body.push(format!("add.u64 %rd_col, %rd_col, {row_stride};"));
        body.push(format!("bra L_{tag}_SK;"));
    }
    body.push(format!("L_{tag}_END:"));
}

fn emit_smem_stage_f32_io(body: &mut Vec<String>, lanes: usize, store: bool) {
    let col_reg = if lanes == 1 { "%rd_col" } else { "%rd_c" };
    body.push(format!("cvt.u32.u64 %r_soff, {col_reg};"));
    body.push("shl.b32 %r_soff, %r_soff, 2;".into());
    body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
    let transfer = |body: &mut Vec<String>, ty: &str, regs: &str| {
        if store {
            body.push(format!("st.shared.{ty} [%r_saddr], {regs};"));
        } else {
            body.push(format!("ld.shared.{ty} {regs}, [%r_saddr];"));
        }
    };
    match lanes {
        1 => transfer(body, "f32", "%f_v0"),
        2 => transfer(body, "v2.f32", "{%f_v0, %f_v1}"),
        4 => transfer(body, "v4.f32", "{%f_v0, %f_v1, %f_v2, %f_v3}"),
        8 => {
            transfer(body, "v4.f32", "{%f_v0, %f_v1, %f_v2, %f_v3}");
            body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
            transfer(body, "v4.f32", "{%f_v4, %f_v5, %f_v6, %f_v7}");
        }
        other => unreachable!("unsupported SMEM stage vector width: {other}"),
    }
}

/// Verifies `prog` (`RowReduceProgram`) against `rime-schedule` contracts and emits ONE certified,
/// vectorized multi-pass `[R, C]` PTX `GeneratedKernel`.
pub(crate) fn emit_tiled_row_reduce_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let active = verify_tiled_row_program(prog, facts)?;
    emit_verified_row_reduce_program_kernel(active.as_ref(), emitter, facts)
}

fn emit_verified_row_reduce_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let dec = decode_row_reduce_program(prog, facts)?;
    let planned = plan_decoded_row_reduce_program(&dec, facts)?;
    let threads = dec.threads;
    let warps = dec.warps;
    let row_stride = if dec.warp_per_row { 32 } else { threads };
    let lane_reg = if dec.warp_per_row { "%r_lane" } else { "%r_tid" };
    let base_vlen = 16 / dec.vlen_io_dtype.element_bytes();
    let mut vlen = if col_vector_entries(&dec.pre_prog, base_vlen).len() > 4 && base_vlen > 4 {
        4
    } else {
        base_vlen
    };
    if dec.warp_per_row && dec.row_width_hint > 0 && dec.row_width_hint.is_multiple_of(32) {
        let hint_elems = dec.row_width_hint / 32;
        if matches!(hint_elems, 2 | 4 | 8)
            && hint_elems <= vlen
            && hint_elems * dec.vlen_io_dtype.element_bytes() >= 4
        {
            vlen = hint_elems;
        }
    }
    let ex2 = if dec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let stage_off = dec.reduce_scratch_bytes;
    let stage_cap_elems = dec.stage_cap_elems;
    let is_fast_ln = matches!(dec.reduce, RowReduceMode::LayerNorm { .. }) && !dec.accurate;
    let is_acc_ln = matches!(dec.reduce, RowReduceMode::LayerNorm { .. }) && dec.accurate;
    let uses_smem = dec.total_smem_bytes > 0;

    let pre_side_regs: Vec<String> = dec.pre_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let pre_side_refs: Vec<&str> = pre_side_regs.iter().map(String::as_str).collect();
    let post_side_regs: Vec<String> = dec.post_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let post_side_refs: Vec<&str> = post_side_regs.iter().map(String::as_str).collect();

    let pre_vec_entries = col_vector_entries(&dec.pre_prog, vlen);
    let post_vec_entries = dec
        .post_prog
        .as_ref()
        .map_or_else(Vec::new, |p| col_vector_entries(p, vlen));
    let pre_vec_plan = VecSidePlan::from_entries(&dec.pre_prog, &pre_vec_entries);
    let post_vec_plan = dec.post_prog.as_ref().map_or_else(
        || VecSidePlan { anchors: Vec::new(), entries: Vec::new() },
        |p| VecSidePlan::from_entries(p, &post_vec_entries),
    );
    let pre_held = held_over(&dec.pre_prog, Run { along: Coordinate::Col, length: 0 });
    let has_pre_held = pre_held.iter().any(|&h| h);

    let stats_only = dec.post_prog.is_none();
    let aux_out_base = usize::from(!stats_only);
    let pre_aux_outs: Vec<(usize, usize, ReductionIoDType)> = dec
        .aux_sources
        .iter()
        .enumerate()
        .filter_map(|(i, &(is_post, p_idx))| {
            (!is_post).then(|| {
                let RowOutStorage::Io(dt) = dec.row_outputs[aux_out_base + i] else {
                    unreachable!("pre aux output is non-FP8")
                };
                (aux_out_base + i, usize::from(p_idx), dt)
            })
        })
        .collect();
    let mut post_outs: Vec<(usize, usize, ReductionIoDType)> = Vec::new();
    if !stats_only && !dec.fp8_scale_output {
        let RowOutStorage::Io(dt) = dec.row_outputs[0] else {
            unreachable!("non-FP8 primary output")
        };
        post_outs.push((0, 0, dt));
    }
    for (i, &(is_post, p_idx)) in dec.aux_sources.iter().enumerate() {
        if is_post {
            let RowOutStorage::Io(dt) = dec.row_outputs[aux_out_base + i] else {
                unreachable!("post aux output is non-FP8")
            };
            post_outs.push((aux_out_base + i, usize::from(p_idx), dt));
        }
    }
    let post_reads_nrm = dec
        .post_prog
        .as_ref()
        .is_some_and(|p| p.nodes().iter().any(|n| matches!(*n, Node::Lane(0))));
    let post_reads_pre = dec
        .post_prog
        .as_ref()
        .is_some_and(|p| p.nodes().iter().any(|n| matches!(*n, Node::Lane(1))));
    let need_pre_in_p2 = !stats_only
        && (post_reads_pre
            || (post_reads_nrm
                && !matches!(dec.reduce, RowReduceMode::Sum | RowReduceMode::Max | RowReduceMode::Mean)));
    let need_stage = stage_cap_elems > 0
        && dec.precomputed_sum_arg.is_none()
        && (need_pre_in_p2 || is_acc_ln || matches!(dec.reduce, RowReduceMode::Softmax));
    let scalar_row_outs = dec.stat_outputs.count() + usize::from(dec.fp8_scale_output);
    let total_outs = dec.row_outputs.len() + scalar_row_outs;

    let mut body = Vec::with_capacity(384);
    body.push("// Unified TiledProgram multi-pass row-reduction program (cute::schedule::rows)".into());
    if dec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_side_ptrs(&mut body, dec.input_sides.len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, total_outs);
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if dec.runtime_eps {
        body.push("ld.param.f32 %f_eps, [p_eps];".into());
    }
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    if dec.warp_per_row && warps > 1 {
        body.push(format!("mov.u32 %r_cta, %ctaid.x; mad.lo.u32 %r_row, %r_cta, {warps}, %r_warp;"));
    } else {
        body.push("mov.u32 %r_row, %ctaid.x;".into());
    }
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("cvt.u64.u32 %rd_cols, %r_cols; mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());

    let mut uses_coff2 = false;
    let mut uses_coff4 = false;
    body.push("mov.u64 %rd_al, 0;".into());
    emit_hoist_vec_side_ptrs(
        &mut body,
        VecSideHoist {
            program: &dec.pre_prog,
            side_refs: &pre_side_refs,
            plan: &pre_vec_plan,
            reg_prefix: "%rd_pre_vr",
            vlen,
            accurate: dec.accurate,
        },
        &mut uses_coff2,
        &mut uses_coff4,
    );
    if let Some(post_prog) = &dec.post_prog {
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: post_prog,
                side_refs: &post_side_refs,
                plan: &post_vec_plan,
                reg_prefix: "%rd_post_vr",
                vlen,
                accurate: dec.accurate,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
    }
    for (out_idx, &storage) in dec.row_outputs.iter().enumerate() {
        let (eb, req_align) = match storage {
            RowOutStorage::Io(dt) => {
                let b = dt.element_bytes();
                if b == 2 {
                    uses_coff2 = true;
                } else {
                    uses_coff4 = true;
                }
                (b, (vlen * b).min(16))
            }
            RowOutStorage::Fp8E4M3 => (1u32, vlen.min(16)),
        };
        if eb == 1 {
            body.push(format!("add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_row_el;"));
        } else {
            body.push(format!(
                "mul.lo.u64 %rd_tmp, %rd_row_el, {eb}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
            ));
        }
        emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), req_align);
    }
    body.push("and.b64 %rd_al, %rd_al, 15; setp.eq.u64 %p_vec, %rd_al, 0;".into());
    let vec_shift = vlen.trailing_zeros();
    body.push(format!("shr.u64 %rd_vlim, %rd_cols, {vec_shift}; shl.b64 %rd_vlim, %rd_vlim, {vec_shift};"));
    body.push("@!%p_vec mov.u64 %rd_vlim, 0;".into());
    if uses_smem {
        body.push("mov.u64 %rd_smem, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    }
    if need_stage {
        body.push(format!("setp.le.u32 %p_staged, %r_cols, {stage_cap_elems};"));
        body.push(format!("add.u32 %r_st_base, %r_smem_base, {stage_off};"));
    }

    let run_prog = |body: &mut Vec<String>,
                    program: &Program,
                    sides: &[&str],
                    lanes: &[&str],
                    col_reg: &str,
                    wanted: &dyn Fn(usize) -> bool,
                    preloaded: &[((u8, u16), u32)],
                    elem_idx: u32|
     -> Vec<String> {
        let site = Site {
            lanes,
            row: "%r_row",
            col: col_reg,
            group: None,
            rows: "%r_rows",
            cols: "%r_cols",
            sides,
            accurate: dec.accurate,
        };
        match emit_where_preloaded_entries(body, program, &site, wanted, preloaded, elem_idx) {
            Ok(outs) => outs,
            Err(err) => {
                defect(body, &err.to_string());
                Vec::new()
            }
        }
    };

    if has_pre_held {
        run_prog(&mut body, &dec.pre_prog, &pre_side_refs, &[], "0", &|i| pre_held[i], &[], 0);
    }

    let emit_col_elem_idx = |body: &mut Vec<String>, e: u32| {
        if e == 0 {
            body.push("mov.u32 %r_ce, %r_col;".into());
        } else {
            body.push(format!("add.u32 %r_ce, %r_col, {e};"));
        }
    };
    let emit_store_vec_outs = |body: &mut Vec<String>, outs: &[(usize, usize, ReductionIoDType)]| {
        for &(out_idx, _, dt) in outs {
            let coff = if dt.element_bytes() == 2 { "%rd_coff2" } else { "%rd_coff4" };
            body.push(format!("add.u64 %rd_ptr, %rd_hkor{out_idx}, {coff};"));
            emit_vec_store_b32(body, "%rd_ptr", &format!("%r_ho{out_idx}_"), vlen, dt);
        }
    };
    let emit_row_reduce = |body: &mut Vec<String>, src: &str, dst: &str, op: ReduceOp, slot_off: u32, tag: &str| {
        if dec.warp_per_row {
            emit_warp_reduce_f32(body, src, dst, op);
        } else {
            emit_block_reduce_f32(body, src, dst, op, warps, slot_off, tag);
        }
    };
    let emit_inv_std = |body: &mut Vec<String>, sum_reg: &str, eps_bits: u32| {
        let eps_op = if dec.runtime_eps {
            "%f_eps".to_string()
        } else {
            format!("0f{eps_bits:08x}")
        };
        if dec.accurate {
            body.push(format!("div.rn.f32 %f_msq, {sum_reg}, %f_cols;"));
            body.push(format!("add.f32 %f_msq, %f_msq, {eps_op};"));
            body.push("sqrt.rn.f32 %f_nrm, %f_msq;".into());
            body.push("div.rn.f32 %f_inv_std, 0f3f800000, %f_nrm;".into());
        } else {
            body.push(format!("fma.rn.f32 %f_msq, {sum_reg}, %f_inv_cols, {eps_op};"));
            body.push("rsqrt.approx.ftz.f32 %f_inv_std, %f_msq;".into());
        }
    };

    let emit_store_scalar_outs = |body: &mut Vec<String>, targets: &[(usize, usize, ReductionIoDType)], outs: &[String]| {
        for &(out_idx, p_idx, dt) in targets {
            emit_store_row_output(
                body,
                out_idx,
                &outs[p_idx],
                io_to_hook_dtype(dt),
                "%r_row",
                "%r_col",
                "%r_cols",
            );
        }
    };
    let chunk_cfg = RowChunkLoop { row_stride, lane_reg, vlen, uses_coff2, uses_coff4 };

    let emit_eval_pre = |body: &mut Vec<String>, lanes: usize, write_aux: bool, use_held: bool| {
        let wanted_held = |i: usize| !pre_held[i];
        let wanted_all = |_: usize| true;
        let wanted: &dyn Fn(usize) -> bool = if use_held { &wanted_held } else { &wanted_all };
        if lanes == 1 {
            let outs = run_prog(body, &dec.pre_prog, &pre_side_refs, &[], "%r_col", wanted, &[], 0);
            body.push(format!("mov.f32 %f_v0, {};", outs[0]));
            if write_aux {
                emit_store_scalar_outs(body, &pre_aux_outs, &outs);
            }
        } else {
            for e in 0..vlen {
                emit_col_elem_idx(body, e);
                emit_preload_vec_chunk_at_elem(body, &dec.pre_prog, &pre_vec_plan, "%rd_pre_vr", vlen, e);
                let outs = run_prog(
                    body,
                    &dec.pre_prog,
                    &pre_side_refs,
                    &[],
                    "%r_ce",
                    wanted,
                    &pre_vec_entries,
                    e,
                );
                body.push(format!("mov.f32 %f_v{e}, {};", outs[0]));
                if write_aux {
                    for &(out_idx, p_idx, dt) in &pre_aux_outs {
                        emit_pack_hook_out_elem(body, out_idx, dt, e, &outs[p_idx]);
                    }
                }
            }
            if write_aux {
                emit_store_vec_outs(body, &pre_aux_outs);
            }
        }
    };

    // Pass 1: either read caller-supplied per-row sum-of-squares (`precomputed_sum_arg`) or
    // evaluate `pre_program` (+ write pre-aux once) + optionally stage FP32 + reduce.
    let can_single_reg = dec.precomputed_sum_arg.is_none()
        && !stats_only
        && !dec.fp8_scale_output
        && !matches!(dec.reduce, RowReduceMode::Softmax);

    let emit_load_staged_or_reload = |body: &mut Vec<String>, pass_tag: &str, lanes: usize, use_held: bool| {
        if !need_stage {
            emit_eval_pre(body, lanes, false, use_held);
            return;
        }
        let ltag = if lanes == 1 { "S" } else { "V" };
        body.push(format!("@!%p_staged bra L_{pass_tag}_RELOAD_{ltag};"));
        emit_smem_stage_f32_io(body, lanes, false);
        body.push(format!("bra L_{pass_tag}_USE_{ltag};"));
        body.push(format!("L_{pass_tag}_RELOAD_{ltag}:"));
        emit_eval_pre(body, lanes, false, use_held);
        body.push(format!("L_{pass_tag}_USE_{ltag}:"));
    };

    if let Some(sum_arg) = dec.precomputed_sum_arg {
        body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
        if dec.accurate {
            body.push("div.rn.f32 %f_inv_cols, 0f3f800000, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
        }
        body.push(format!(
            "mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %hks{sum_arg}, %rd_ptr; ld.global.f32 %f_red0, [%rd_ptr];"
        ));
        let RowReduceMode::RmsNorm { eps_bits } = dec.reduce else {
            unreachable!("precomputed_sum_arg requires RmsNorm")
        };
        emit_inv_std(&mut body, "%f_red0", eps_bits);
    } else {
        let init_acc = match dec.reduce {
            RowReduceMode::Max | RowReduceMode::Softmax => "0fff800000",
            _ => "0f00000000",
        };
        body.push(format!("mov.f32 %f_acc, {init_acc};"));
        if is_fast_ln {
            body.push("mov.f32 %f_acc1, 0f00000000;".into());
        }
        let emit_reduce_lanes = |body: &mut Vec<String>, lanes: usize| {
            for e in 0..lanes {
                match dec.reduce {
                    RowReduceMode::Sum | RowReduceMode::Mean => {
                        body.push(format!("add.f32 %f_acc, %f_acc, %f_v{e};"));
                    }
                    RowReduceMode::LayerNorm { .. } => {
                        body.push(format!("add.f32 %f_acc, %f_acc, %f_v{e};"));
                        if is_fast_ln {
                            body.push(format!("fma.rn.f32 %f_acc1, %f_v{e}, %f_v{e}, %f_acc1;"));
                        }
                    }
                    RowReduceMode::Max | RowReduceMode::Softmax => {
                        body.push(format!("max.f32 %f_acc, %f_acc, %f_v{e};"));
                    }
                    RowReduceMode::RmsNorm { .. } => {
                        body.push(format!("fma.rn.f32 %f_acc, %f_v{e}, %f_v{e}, %f_acc;"));
                    }
                }
            }
        };
        if can_single_reg {
            let max_single_cols = u64::from(row_stride) * u64::from(vlen);
            body.push(format!("setp.le.u64 %p_single, %rd_cols, {max_single_cols};"));
            body.push("setp.eq.u64 %p_done, %rd_vlim, %rd_cols;".into());
            body.push("and.pred %p_single, %p_single, %p_done;".into());
            body.push("and.pred %p_single, %p_single, %p_vec;".into());
            body.push("@!%p_single bra L_P1_GEN;".into());
            body.push(format!("mul.wide.u32 %rd_c, {lane_reg}, {vlen};"));
            body.push("setp.lt.u64 %p_active, %rd_c, %rd_vlim;".into());
            body.push("@!%p_active bra L_P1_END;".into());
            body.push("cvt.u32.u64 %r_col, %rd_c;".into());
            if uses_coff2 {
                body.push("shl.b64 %rd_coff2, %rd_c, 1;".into());
            }
            if uses_coff4 {
                body.push("shl.b64 %rd_coff4, %rd_c, 2;".into());
            }
            emit_eval_pre(&mut body, vlen as usize, true, true);
            emit_reduce_lanes(&mut body, vlen as usize);
            body.push("bra L_P1_END;".into());
            body.push("L_P1_GEN:".into());
        }
        emit_row_reduce_chunks(&mut body, "P1", chunk_cfg, true, |body, lanes| {
            let ltag = if lanes == 1 { "S" } else { "V" };
            emit_eval_pre(body, lanes, true, true);
            if need_stage {
                body.push(format!("@!%p_staged bra L_P1_NOST_{ltag};"));
                emit_smem_stage_f32_io(body, lanes, true);
                body.push(format!("L_P1_NOST_{ltag}:"));
            }
            emit_reduce_lanes(body, lanes);
        });
        if !dec.warp_per_row && warps == 1 && need_stage {
            body.push("bar.warp.sync 0xffffffff;".into());
        }

        let red_op = match dec.reduce {
            RowReduceMode::Max | RowReduceMode::Softmax => ReduceOp::Max,
            _ => ReduceOp::Sum,
        };
        emit_row_reduce(&mut body, "%f_acc", "%f_red0", red_op, 0, "ch_r0");
        body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
        if dec.accurate {
            body.push("div.rn.f32 %f_inv_cols, 0f3f800000, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
        }

        match dec.reduce {
            RowReduceMode::Mean => {
                body.push("mul.f32 %f_red0, %f_red0, %f_inv_cols;".into());
            }
            RowReduceMode::RmsNorm { eps_bits } => emit_inv_std(&mut body, "%f_red0", eps_bits),
            RowReduceMode::LayerNorm { eps_bits } if is_fast_ln => {
                let slot_b = warps * 4;
                emit_row_reduce(&mut body, "%f_acc1", "%f_var", ReduceOp::Sum, slot_b, "ch_sq");
                let eps_op = if dec.runtime_eps {
                    "%f_eps".to_string()
                } else {
                    format!("0f{eps_bits:08x}")
                };
                body.push("mul.f32 %f_mean, %f_red0, %f_inv_cols;".into());
                body.push("mul.f32 %f_ex2, %f_var, %f_inv_cols;".into());
                body.push("neg.f32 %f_neg_m, %f_mean;".into());
                body.push("fma.rn.f32 %f_var, %f_neg_m, %f_mean, %f_ex2;".into());
                body.push("max.f32 %f_var, %f_var, 0f00000000;".into());
                body.push(format!("add.f32 %f_msq, %f_var, {eps_op};"));
                body.push("rsqrt.approx.ftz.f32 %f_inv_std, %f_msq;".into());
            }
            RowReduceMode::LayerNorm { eps_bits } => {
                body.push("div.rn.f32 %f_mean, %f_red0, %f_cols;".into());
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                if can_single_reg {
                    body.push("@!%p_single bra L_P1B_GEN;".into());
                    body.push("@!%p_active bra L_P1B_END;".into());
                    for e in 0..vlen {
                        body.push(format!("sub.f32 %f_nrm, %f_v{e}, %f_mean;"));
                        body.push("fma.rn.f32 %f_acc, %f_nrm, %f_nrm, %f_acc;".into());
                    }
                    body.push("bra L_P1B_END;".into());
                    body.push("L_P1B_GEN:".into());
                }
                emit_row_reduce_chunks(&mut body, "P1B", chunk_cfg, true, |body, lanes| {
                    emit_load_staged_or_reload(body, "P1B", lanes, true);
                    for e in 0..lanes {
                        body.push(format!("sub.f32 %f_nrm, %f_v{e}, %f_mean;"));
                        body.push("fma.rn.f32 %f_acc, %f_nrm, %f_nrm, %f_acc;".into());
                    }
                });
                emit_row_reduce(&mut body, "%f_acc", "%f_var", ReduceOp::Sum, 0, "ch_v");
                emit_inv_std(&mut body, "%f_var", eps_bits);
            }
            RowReduceMode::Softmax => {
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                emit_row_reduce_chunks(&mut body, "P1B", chunk_cfg, true, |body, lanes| {
                    emit_load_staged_or_reload(body, "P1B", lanes, true);
                    for e in 0..lanes {
                        body.push(format!("sub.f32 %f_nrm, %f_v{e}, %f_red0;"));
                        body.push("mul.f32 %f_nrm, %f_nrm, 0f3fb8aa3b;".into());
                        body.push(format!("{ex2} %f_nrm, %f_nrm;"));
                        body.push("add.f32 %f_acc, %f_acc, %f_nrm;".into());
                    }
                });
                emit_row_reduce(&mut body, "%f_acc", "%f_sum", ReduceOp::Sum, 0, "ch_s");
                if dec.accurate {
                    body.push("div.rn.f32 %f_inv_std, 0f3f800000, %f_sum;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_inv_std, %f_sum;".into());
                }
            }
            RowReduceMode::Sum | RowReduceMode::Max => {}
        }
    }

    if dec.stat_outputs != RowReduceStats::None {
        let stat_base = dec.row_outputs.len();
        let (pred, tid) = if dec.warp_per_row {
            ("%p_lane0", "%r_lane")
        } else {
            ("%p_t0", "%r_tid")
        };
        body.push(format!("setp.eq.u32 {pred}, {tid}, 0; @!{pred} bra L_stat_skip;"));
        body.push("mul.wide.u32 %rd_tmp, %r_row, 4;".into());
        let primary_reg = match dec.reduce {
            RowReduceMode::RmsNorm { .. } | RowReduceMode::LayerNorm { .. } => "%f_msq",
            RowReduceMode::Softmax => "%f_sum",
            RowReduceMode::Sum | RowReduceMode::Mean | RowReduceMode::Max => "%f_red0",
        };
        match dec.stat_outputs {
            RowReduceStats::None => unreachable!(),
            RowReduceStats::Primary => {
                body.push(format!(
                    "add.u64 %rd_ptr, {OUTPUT_REG}{stat_base}, %rd_tmp; st.global.f32 [%rd_ptr], {primary_reg};"
                ));
            }
            RowReduceStats::MeanAndMsq => {
                body.push(format!(
                    "add.u64 %rd_ptr, {OUTPUT_REG}{stat_base}, %rd_tmp; st.global.f32 [%rd_ptr], %f_mean;"
                ));
                body.push(format!(
                    "add.u64 %rd_ptr, {OUTPUT_REG}{}, %rd_tmp; st.global.f32 [%rd_ptr], %f_msq;",
                    stat_base + 1
                ));
            }
            RowReduceStats::InvStd => {
                body.push(format!(
                    "add.u64 %rd_ptr, {OUTPUT_REG}{stat_base}, %rd_tmp; st.global.f32 [%rd_ptr], %f_inv_std;"
                ));
            }
            RowReduceStats::InvStdAndMsq => {
                body.push(format!(
                    "add.u64 %rd_ptr, {OUTPUT_REG}{stat_base}, %rd_tmp; st.global.f32 [%rd_ptr], %f_inv_std;"
                ));
                body.push(format!(
                    "add.u64 %rd_ptr, {OUTPUT_REG}{}, %rd_tmp; st.global.f32 [%rd_ptr], %f_msq;",
                    stat_base + 1
                ));
            }
        }
        body.push("L_stat_skip:".into());
    }

    // Pass 2: compute normalized/reduced value + run `post_program` + store primary & post-aux
    // (skipped completely when `post_prog.is_none()` for `StatsOnly`).
    if let Some(post_prog) = &dec.post_prog {
        let emit_normed_elem = |body: &mut Vec<String>, vreg: &str| {
            if !post_reads_nrm {
                return;
            }
            match dec.reduce {
                RowReduceMode::Sum | RowReduceMode::Max | RowReduceMode::Mean => {
                    body.push("mov.f32 %f_nrm, %f_red0;".into());
                }
                RowReduceMode::RmsNorm { .. } => {
                    body.push(format!("mul.f32 %f_nrm, {vreg}, %f_inv_std;"));
                }
                RowReduceMode::LayerNorm { .. } => {
                    body.push(format!("sub.f32 %f_nrm, {vreg}, %f_mean;"));
                    body.push("mul.f32 %f_nrm, %f_nrm, %f_inv_std;".into());
                }
                RowReduceMode::Softmax => {
                    body.push(format!("sub.f32 %f_nrm, {vreg}, %f_red0;"));
                    body.push("mul.f32 %f_nrm, %f_nrm, 0f3fb8aa3b;".into());
                    body.push(format!("{ex2} %f_nrm, %f_nrm;"));
                    body.push("mul.f32 %f_nrm, %f_nrm, %f_inv_std;".into());
                }
            }
        };
        let post_lanes = usize::from(post_prog.lanes());
        let eval_post_elem = |body: &mut Vec<String>, vreg: &str, col_reg: &str, preloaded: &[((u8, u16), u32)], e: u32| -> Vec<String> {
            emit_normed_elem(body, vreg);
            let lane_arr = ["%f_nrm", vreg, "%f_red0", "%f_inv_std", "%f_mean"];
            run_prog(
                body,
                post_prog,
                &post_side_refs,
                &lane_arr[..post_lanes],
                col_reg,
                &|_| true,
                preloaded,
                e,
            )
        };
        if dec.fp8_scale_output {
            let scale_out_idx = dec.row_outputs.len() + dec.stat_outputs.count();
            body.push("mov.f32 %f_absmax, 0f00000000;".into());
            emit_row_reduce_chunks(&mut body, "FP8A", chunk_cfg, false, |body, lanes| {
                if need_pre_in_p2 {
                    emit_load_staged_or_reload(body, "FP8A", lanes, false);
                }
                if lanes == 1 {
                    let vreg = if need_pre_in_p2 { "%f_v0" } else { "%f_red0" };
                    let outs = eval_post_elem(body, vreg, "%r_col", &[], 0);
                    body.push(format!("abs.f32 %f_aval, {}; max.f32 %f_absmax, %f_absmax, %f_aval;", outs[0]));
                } else {
                    for e in 0..vlen {
                        emit_col_elem_idx(body, e);
                        emit_preload_vec_chunk_at_elem(body, post_prog, &post_vec_plan, "%rd_post_vr", vlen, e);
                        let vreg = if need_pre_in_p2 { format!("%f_v{e}") } else { "%f_red0".to_string() };
                        let outs = eval_post_elem(body, &vreg, "%r_ce", &post_vec_entries, e);
                        body.push(format!("abs.f32 %f_aval, {}; max.f32 %f_absmax, %f_absmax, %f_aval;", outs[0]));
                    }
                }
            });
            emit_row_reduce(&mut body, "%f_absmax", "%f_row_absmax", ReduceOp::MaxNonNeg, 0, "fp8_max");
            body.push("max.f32 %f_row_absmax, %f_row_absmax, 0f2b8cbccc;".into());
            if dec.accurate {
                body.push("div.rn.f32 %f_scale_val, %f_row_absmax, 0f43e00000;".into());
                body.push("div.rn.f32 %f_qscale, 0f43e00000, %f_row_absmax;".into());
            } else {
                body.push("mul.f32 %f_scale_val, %f_row_absmax, 0f3b124925;".into());
                body.push("rcp.approx.ftz.f32 %f_qscale, %f_scale_val;".into());
            }
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_fp8_scale_skip;".into());
            body.push(format!(
                "mul.wide.u32 %rd_tmp, %r_row, 4; add.u64 %rd_ptr, {OUTPUT_REG}{scale_out_idx}, %rd_tmp; st.global.f32 [%rd_ptr], %f_scale_val;"
            ));
            body.push("L_fp8_scale_skip:".into());

            emit_row_reduce_chunks(&mut body, "FP8O", chunk_cfg, false, |body, lanes| {
                if need_pre_in_p2 {
                    emit_load_staged_or_reload(body, "FP8O", lanes, false);
                }
                if lanes == 1 {
                    let vreg = if need_pre_in_p2 { "%f_v0" } else { "%f_red0" };
                    let outs = eval_post_elem(body, vreg, "%r_col", &[], 0);
                    body.push(format!("mul.f32 %f_aval, {}, %f_qscale;", outs[0]));
                    body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_aval, %f_aval;".into());
                    body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
                    body.push("add.u64 %rd_ptr, %rd_hkor0, %rd_col; st.global.u8 [%rd_ptr], %r_cvt;".into());
                    emit_store_scalar_outs(body, &post_outs, &outs);
                } else {
                    for e in 0..vlen {
                        emit_col_elem_idx(body, e);
                        emit_preload_vec_chunk_at_elem(body, post_prog, &post_vec_plan, "%rd_post_vr", vlen, e);
                        let vreg = if need_pre_in_p2 { format!("%f_v{e}") } else { "%f_red0".to_string() };
                        let outs = eval_post_elem(body, &vreg, "%r_ce", &post_vec_entries, e);
                        body.push(format!("mul.f32 %f_v{e}, {}, %f_qscale;", outs[0]));
                        for &(out_idx, p_idx, dt) in &post_outs {
                            emit_pack_hook_out_elem(body, out_idx, dt, e, &outs[p_idx]);
                        }
                    }
                    body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_v1, %f_v0;".into());
                    body.push("cvt.rn.satfinite.e4m3x2.f32 %h1, %f_v3, %f_v2;".into());
                    body.push("mov.b32 %b_vp0, {%h0, %h1};".into());
                    body.push("add.u64 %rd_ptr, %rd_hkor0, %rd_c;".into());
                    if vlen == 8 {
                        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_v5, %f_v4;".into());
                        body.push("cvt.rn.satfinite.e4m3x2.f32 %h1, %f_v7, %f_v6;".into());
                        body.push("mov.b32 %b_vp1, {%h0, %h1};".into());
                        body.push("st.global.v2.b32 [%rd_ptr], {%b_vp0, %b_vp1};".into());
                    } else {
                        body.push("st.global.b32 [%rd_ptr], %b_vp0;".into());
                    }
                    emit_store_vec_outs(body, &post_outs);
                }
            });
        } else {
            let emit_post_vec = |body: &mut Vec<String>| {
                for e in 0..vlen {
                    emit_col_elem_idx(body, e);
                    emit_preload_vec_chunk_at_elem(body, post_prog, &post_vec_plan, "%rd_post_vr", vlen, e);
                    let vreg = if need_pre_in_p2 {
                        format!("%f_v{e}")
                    } else {
                        "%f_red0".to_string()
                    };
                    let outs = eval_post_elem(body, &vreg, "%r_ce", &post_vec_entries, e);
                    for &(out_idx, p_idx, dt) in &post_outs {
                        emit_pack_hook_out_elem(body, out_idx, dt, e, &outs[p_idx]);
                    }
                }
                emit_store_vec_outs(body, &post_outs);
            };
            if can_single_reg {
                body.push("@!%p_single bra L_P2_GEN;".into());
                body.push("@!%p_active bra L_P2_END;".into());
                body.push("cvt.u32.u64 %r_col, %rd_c;".into());
                if uses_coff2 {
                    body.push("shl.b64 %rd_coff2, %rd_c, 1;".into());
                }
                if uses_coff4 {
                    body.push("shl.b64 %rd_coff4, %rd_c, 2;".into());
                }
                emit_post_vec(&mut body);
                body.push("bra L_P2_END;".into());
                body.push("L_P2_GEN:".into());
            }
            emit_row_reduce_chunks(&mut body, "P2", chunk_cfg, false, |body, lanes| {
                if need_pre_in_p2 {
                    emit_load_staged_or_reload(body, "P2", lanes, false);
                }
                if lanes == 1 {
                    let vreg = if need_pre_in_p2 { "%f_v0" } else { "%f_red0" };
                    let outs = eval_post_elem(body, vreg, "%r_col", &[], 0);
                    emit_store_scalar_outs(body, &post_outs, &outs);
                } else {
                    emit_post_vec(body);
                }
            });
        }
    }

    body.push("L_exit:".into());
    if dec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_regs: Vec<String> = vec![
        "%rd_cols", "%rd_row_el", "%rd_al", "%rd_vlim", "%rd_c", "%rd_k", "%rd_col", "%rd_tmp",
        "%rd_ptr",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if uses_smem {
        u64_regs.push("%rd_smem".into());
    }
    if uses_coff2 {
        u64_regs.push("%rd_coff2".into());
    }
    if uses_coff4 {
        u64_regs.push("%rd_coff4".into());
    }
    for k in 0..pre_vec_plan.anchors.len() {
        u64_regs.push(format!("%rd_pre_vr{k}"));
    }
    for k in 0..post_vec_plan.anchors.len() {
        u64_regs.push(format!("%rd_post_vr{k}"));
    }
    for out_idx in 0..dec.row_outputs.len() {
        u64_regs.push(format!("%rd_hkor{out_idx}"));
    }
    let u64_refs: Vec<&str> = u64_regs.iter().map(String::as_str).collect();

    let mut preds = vec!["%p_oob", "%p_done", "%p_vec", "%p_lane0", "%p_w0", "%p_inw"];
    if can_single_reg {
        preds.extend(["%p_single", "%p_active"]);
    }
    if dec.stat_outputs != RowReduceStats::None || dec.fp8_scale_output {
        preds.push("%p_t0");
    }
    let mut u32s = vec![
        "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_k", "%r_ce", "%r_col",
    ];
    if dec.warp_per_row && warps > 1 {
        u32s.push("%r_cta");
    }
    if uses_smem {
        u32s.extend(["%r_smem_base", "%r_soff", "%r_saddr"]);
    }
    if need_stage {
        preds.push("%p_staged");
        u32s.push("%r_st_base");
    }
    if dec.fp8_scale_output {
        u32s.push("%r_cvt");
    }
    let mut f32s = vec![
        "%f_acc", "%f_red0", "%f_mean", "%f_var", "%f_msq", "%f_sum", "%f_cols", "%f_inv_cols",
        "%f_inv_std", "%f_nrm", "%f_shfl", "%f_wacc",
    ];
    if is_fast_ln {
        f32s.extend(["%f_acc1", "%f_ex2", "%f_neg_m"]);
    }
    if dec.runtime_eps {
        f32s.push("%f_eps");
    }
    if dec.fp8_scale_output {
        f32s.extend(["%f_absmax", "%f_aval", "%f_row_absmax", "%f_scale_val", "%f_qscale"]);
    }
    let mut b32s = vec!["%b_shfl_in", "%b_shfl_out"];
    if dec.fp8_scale_output {
        b32s.extend(["%b_vp0", "%b_vp1"]);
    }
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::B32, &b32s),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(PtxType::F32, &f32s),
        PtxRegDecl::bank(PtxType::F32, "%f_v", vlen),
    ];
    if dec.fp8_scale_output {
        reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U16, &["%uh0"]));
    }
    let pack_dts: Vec<(usize, ReductionIoDType)> = dec
        .row_outputs
        .iter()
        .enumerate()
        .filter_map(|(i, &st)| match st {
            RowOutStorage::Io(dt) => Some((i, dt)),
            RowOutStorage::Fp8E4M3 => None,
        })
        .collect();
    if !pack_dts.is_empty() {
        let mut f32_ev: Vec<String> = Vec::new();
        let mut b32_ho: Vec<String> = Vec::new();
        for &(slot_idx, dt) in &pack_dts {
            if !matches!(dt, ReductionIoDType::F32) {
                f32_ev.push(format!("%f_ho_ev{slot_idx}"));
            }
            let words = (vlen * dt.element_bytes()) / 4;
            for w in 0..words {
                b32_ho.push(format!("%r_ho{slot_idx}_{w}"));
            }
        }
        if !f32_ev.is_empty() {
            let refs: Vec<&str> = f32_ev.iter().map(String::as_str).collect();
            reg_decls.push(PtxRegDecl::named(PtxType::F32, &refs));
        }
        if !b32_ho.is_empty() {
            let refs: Vec<&str> = b32_ho.iter().map(String::as_str).collect();
            reg_decls.push(PtxRegDecl::named(PtxType::B32, &refs));
        }
    }

    finalize_planned_row_kernel(
        emitter,
        facts,
        planned,
        prog.schedule.name.clone(),
        uses_smem.then(|| "smem_row".into()),
        reg_decls,
        body,
    )
}

/// Lowers an already-verified `TileOpAttachment::RowProgram` or `RowReduceProgram` inside
/// `lower_tiled_schedule` into a standard [`LoweredSchedule`].
pub(super) fn lower_tiled_row_program(
    prog: &TiledProgram,
    target: TargetSm,
    report: VerifiedReport,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    let facts = NvidiaTargetFacts::for_sm(target)
        .map_err(|e| ScheduleLowerError::TargetLookup(format!("{e:?}")))?;
    let generated = if matches!(
        prog.op_attachments.get(&0),
        Some(TileOpAttachment::RowReduceProgram { .. })
    ) {
        emit_verified_row_reduce_program_kernel(prog, Emitter::RowChain, facts)
    } else {
        emit_verified_row_program_kernel(prog, Emitter::RowMap, facts)
    }
    .map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;
    Ok(LoweredSchedule::from_generated(generated, report))
}

#[cfg(test)]
mod tests {
    use rime_facts::TargetSm;
    use rime_schedule::ir::{LaunchVariant, ScalarDType};
    use rime_schedule::tile_graph::{RowOutputKind, TiledScheduleLowerer, build_tiled_row_program};

    use crate::codegen::cute::schedule::NvidiaPtxLowerer;
    use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index};
    use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_bf16s, run_ptx_grid};

    #[test]
    fn lower_tiled_row_program_vectorizes_packed_parts_end_to_end() {
        let prog_ir = {
            let mut b = Builder::new(0);
            let s = b.declare(Dtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Parts(2) }).unwrap();
            let a = b.entry(s, 0).unwrap();
            let c = b.entry(s, 1).unwrap();
            let sum = b.binary(Binary::Add, a, c).unwrap();
            let diff = b.binary(Binary::Sub, a, c).unwrap();
            b.output(sum, Dtype::Bf16).unwrap();
            b.output(diff, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let tiled = build_tiled_row_program(
            "tiled_row_packed_parts2_test",
            LaunchVariant::Main,
            64,
            1,
            24,
            false,
            false,
            prog_ir.canonical(),
            &[ScalarDType::Bf16],
            &[(ScalarDType::Bf16, RowOutputKind::Parted { parts: 2 })],
            0,
        )
        .expect("build_tiled_row_program valid");
        let lowered = NvidiaPtxLowerer
            .lower_tiled(&tiled, &TargetSm::Sm103a)
            .expect("NvidiaPtxLowerer lowers RowProgram");
        let p = &lowered.kernel.params;
        for (cols, shift_bytes) in [(16usize, 0usize), (19usize, 0usize), (16usize, 2usize)] {
            let rows = 2usize;
            let mut inp = vec![0.0f32; rows * 2 * cols];
            for r in 0..rows {
                for c in 0..cols {
                    inp[r * 2 * cols + c] = (r * 10 + c) as f32 * 0.5;
                    inp[r * 2 * cols + cols + c] = (c as f32) * 0.25 - 1.0;
                }
            }
            let mut raw_in = vec![0u8; shift_bytes];
            raw_in.extend_from_slice(&bf16_bytes(&inp));
            let res = run_ptx_grid(
                &lowered.ptx_text,
                [rows as u32, 1],
                64,
                0,
                &[
                    (p[0].name.as_str(), if shift_bytes > 0 { ParamVal::BufFrom(0, shift_bytes) } else { ParamVal::Buf(0) }),
                    (p[1].name.as_str(), ParamVal::Buf(1)),
                    (p[2].name.as_str(), ParamVal::U32(rows as u32)),
                    (p[3].name.as_str(), ParamVal::U32(cols as u32)),
                ],
                vec![raw_in, vec![0u8; rows * 2 * cols * 2]],
            );
            let got = read_bf16s(&res.buffers[1]);
            for r in 0..rows {
                for c in 0..cols {
                    let a = inp[r * 2 * cols + c];
                    let b = inp[r * 2 * cols + cols + c];
                    assert!((got[r * 2 * cols + c] - (a + b)).abs() <= 2e-2);
                    assert!((got[r * 2 * cols + cols + c] - (a - b)).abs() <= 2e-2);
                }
            }
        }

        // Mismatched view dtype, wrong side count, non-identity grid, or tile maps must be refused.
        let mut bad_dtype = tiled.clone();
        bad_dtype.schedule.views[0].dtype = ScalarDType::F16;
        assert!(NvidiaPtxLowerer.lower_tiled(&bad_dtype, &TargetSm::Sm103a).is_err());

        let mut bad_grid = tiled.clone();
        bad_grid.schedule.grid = [2, 1, 1];
        assert!(NvidiaPtxLowerer.lower_tiled(&bad_grid, &TargetSm::Sm103a).is_err());

        let mut bad_out_dtype = tiled;
        bad_out_dtype.schedule.views[1].dtype = ScalarDType::F32;
        assert!(NvidiaPtxLowerer.lower_tiled(&bad_out_dtype, &TargetSm::Sm103a).is_err());

        // Positive multi-warp (`64` threads = `2` warps -> SMEM scratch view) `RowSums` execution.
        let rs_ir = {
            let mut b = Builder::new(0);
            let x = b.side(Dtype::F32, Index::ELEMENT).unwrap();
            let x2 = b.binary(Binary::Mul, x, x).unwrap();
            b.output(x, Dtype::F32).unwrap();
            b.output(x2, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let rs_smem = crate::codegen::rows::row_map::row_map_smem_bytes(2, 2, 228 * 1024).unwrap();
        let rs_tiled = build_tiled_row_program(
            "tiled_row_multiwarp_rowsums_test",
            LaunchVariant::Main,
            64,
            1,
            19,
            false,
            false,
            rs_ir.canonical(),
            &[ScalarDType::F32],
            &[(ScalarDType::F32, RowOutputKind::RowSums { count: 2 })],
            rs_smem,
        )
        .expect("multiwarp RowSums builds");
        let rs_low = NvidiaPtxLowerer
            .lower_tiled(&rs_tiled, &TargetSm::Sm103a)
            .expect("multiwarp RowSums lowers cleanly with SMEM scratch view");
        let rp = &rs_low.kernel.params;
        let x_in: Vec<f32> = (0..38).map(|i| (i as f32 - 10.0) * 0.25).collect();
        let x_bytes: Vec<u8> = x_in.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rres = run_ptx_grid(
            &rs_low.ptx_text,
            [2, 1],
            64,
            rs_low.smem_bytes,
            &[
                (rp[0].name.as_str(), ParamVal::Buf(0)),
                (rp[1].name.as_str(), ParamVal::Buf(1)),
                (rp[2].name.as_str(), ParamVal::U32(2)),
                (rp[3].name.as_str(), ParamVal::U32(19)),
            ],
            vec![x_bytes, vec![0u8; 4 * 4]],
        );
        let got_rs: Vec<f32> = rres.buffers[1]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        for row in 0..2usize {
            let s1: f32 = x_in[row * 19..(row + 1) * 19].iter().sum();
            let s2: f32 = x_in[row * 19..(row + 1) * 19].iter().map(|v| v * v).sum();
            assert!((got_rs[row * 2] - s1).abs() < 1e-4);
            assert!((got_rs[row * 2 + 1] - s2).abs() < 1e-4);
        }

        // 4-part `Axis::Parts(4)` single-anchor hoisting witness across aligned & odd-tail widths.
        let p4_ir = {
            let mut b = Builder::new(0);
            let s = b.declare(Dtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Parts(4) }).unwrap();
            let e0 = b.entry(s, 0).unwrap();
            let e1 = b.entry(s, 1).unwrap();
            let e2 = b.entry(s, 2).unwrap();
            let e3 = b.entry(s, 3).unwrap();
            let s01 = b.binary(Binary::Add, e0, e1).unwrap();
            let s23 = b.binary(Binary::Sub, e2, e3).unwrap();
            let tot = b.binary(Binary::Add, s01, s23).unwrap();
            b.output(tot, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let p4_tiled = build_tiled_row_program(
            "tiled_row_parts4_hoist",
            LaunchVariant::Main,
            64,
            1,
            16,
            false,
            false,
            p4_ir.canonical(),
            &[ScalarDType::Bf16],
            &[(ScalarDType::Bf16, RowOutputKind::Row)],
            0,
        )
        .expect("build Parts(4) RowProgram");
        let p4_low = NvidiaPtxLowerer
            .lower_tiled(&p4_tiled, &TargetSm::Sm103a)
            .expect("lower Parts(4) RowProgram");
        let p4p = &p4_low.kernel.params;
        for cols in [16usize, 19usize] {
            let rows = 4usize;
            let mut inp = vec![0.0f32; rows * 4 * cols];
            for r in 0..rows {
                for p in 0..4usize {
                    for c in 0..cols {
                        inp[(r * 4 + p) * cols + c] = ((r + 1) * (p + 1) + c) as f32 * 0.25;
                    }
                }
            }
            let res = run_ptx_grid(
                &p4_low.ptx_text,
                [rows as u32, 1],
                64,
                0,
                &[
                    (p4p[0].name.as_str(), ParamVal::Buf(0)),
                    (p4p[1].name.as_str(), ParamVal::Buf(1)),
                    (p4p[2].name.as_str(), ParamVal::U32(rows as u32)),
                    (p4p[3].name.as_str(), ParamVal::U32(cols as u32)),
                ],
                vec![bf16_bytes(&inp), vec![0u8; rows * cols * 2]],
            );
            let got = read_bf16s(&res.buffers[1]);
            for r in 0..rows {
                for c in 0..cols {
                    let base = r * 4 * cols;
                    let want = inp[base + c]
                        + inp[base + cols + c]
                        + (inp[base + 2 * cols + c] - inp[base + 3 * cols + c]);
                    assert!(
                        (got[r * cols + c] - want).abs() <= 0.125,
                        "Parts(4) ({cols}) [{r},{c}]: got={} want={want}",
                        got[r * cols + c]
                    );
                }
            }
        }
    }

    #[test]
    fn lower_tiled_row_reduce_program_runs_rmsnorm_with_weight_aux_and_alignment() {
        use rime_schedule::tile_graph::{
            RowInputAxis, RowReduceMode, RowReduceProgramConfig, RowReduceStats, TileOpAttachment,
            build_tiled_row_reduce_program,
        };
        let eps = 1e-5f32;
        let pre_prog = {
            let mut b = Builder::new(0);
            let x = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let s0 = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let h = b.binary(Binary::Add, x, s0).unwrap();
            b.output(h, Dtype::F32).unwrap();
            b.output(h, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let post_prog = {
            let mut b = Builder::new(3);
            let nrm = b.lane(0).unwrap();
            let w = b.side(Dtype::Bf16, Index::COL).unwrap();
            let y = b.binary(Binary::Mul, nrm, w).unwrap();
            b.output(y, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        for &(stage_cap, smem_bytes) in &[(32u32, 256u32), (0u32, 128u32)] {
            let tiled = build_tiled_row_reduce_program(RowReduceProgramConfig {
                name: format!("tiled_row_reduce_rms_st{stage_cap}"),
                variant: LaunchVariant::Main,
                block_threads: 64,
                min_cta_per_sm: 2,
                row_width_hint: 19,
                accurate: true,
                uses_pdl: false,
                reduce: RowReduceMode::RmsNorm { eps_bits: eps.to_bits() },
                pre_program: pre_prog.canonical(),
                pre_side_indices: vec![0, 1],
                post_program: post_prog.canonical(),
                post_side_indices: vec![2],
                inputs: vec![
                    (ScalarDType::Bf16, RowInputAxis::Elem2D),
                    (ScalarDType::Bf16, RowInputAxis::Elem2D),
                    (ScalarDType::Bf16, RowInputAxis::Col1D),
                ],
                output_dtypes: vec![ScalarDType::Bf16, ScalarDType::Bf16],
                aux_sources: vec![(false, 1)],
                stage_cap_elems: stage_cap,
                smem_bytes,
                runtime_eps: false,
                stat_outputs: RowReduceStats::None,
                warp_per_row: false,
                precomputed_sum_index: None,
                fp8_scale_output: false,
            })
            .expect("RowReduceProgram builds");
            let lowered = NvidiaPtxLowerer
                .lower_tiled(&tiled, &TargetSm::Sm103a)
                .expect("NvidiaPtxLowerer lowers RowReduceProgram");
            let kp = &lowered.kernel.params;
            let (rows, cols) = (2usize, 19usize);
            let x: Vec<f32> = (0..rows * cols).map(|i| (((i * 7 + 1) % 17) as f32 - 8.0) * 0.15).collect();
            let s0: Vec<f32> = (0..rows * cols).map(|i| (((i * 5 + 3) % 13) as f32 - 6.0) * 0.1).collect();
            let w: Vec<f32> = (0..cols).map(|c| 0.75 + (c as f32) * 0.03).collect();
            let x_q = read_bf16s(&bf16_bytes(&x));
            let s_q = read_bf16s(&bf16_bytes(&s0));
            let w_q = read_bf16s(&bf16_bytes(&w));
            let run = |shift: usize| {
                let mut x_raw = vec![0u8; shift];
                x_raw.extend_from_slice(&bf16_bytes(&x));
                let res = run_ptx_grid(
                    &lowered.ptx_text,
                    [rows as u32, 1],
                    64,
                    lowered.smem_bytes,
                    &[
                        (kp[0].name.as_str(), if shift > 0 { ParamVal::BufFrom(0, shift) } else { ParamVal::Buf(0) }),
                        (kp[1].name.as_str(), ParamVal::Buf(1)),
                        (kp[2].name.as_str(), ParamVal::Buf(2)),
                        (kp[3].name.as_str(), ParamVal::Buf(3)),
                        (kp[4].name.as_str(), ParamVal::Buf(4)),
                        (kp[5].name.as_str(), ParamVal::U32(rows as u32)),
                        (kp[6].name.as_str(), ParamVal::U32(cols as u32)),
                    ],
                    vec![
                        x_raw,
                        bf16_bytes(&s0),
                        bf16_bytes(&w),
                        vec![0u8; rows * cols * 2],
                        vec![0u8; rows * cols * 2],
                    ],
                );
                (read_bf16s(&res.buffers[3]), read_bf16s(&res.buffers[4]))
            };
            let (out_a, aux_a) = run(0);
            let (out_m, aux_m) = run(2);
            assert_eq!(out_a, out_m, "aligned vs misaligned output drift");
            assert_eq!(aux_a, aux_m, "aligned vs misaligned aux drift");
            for r in 0..rows {
                let mut msq = 0.0f64;
                for c in 0..cols {
                    let h = (x_q[r * cols + c] as f64) + (s_q[r * cols + c] as f64);
                    assert!((aux_a[r * cols + c] as f64 - h).abs() <= 2e-2);
                    msq += h * h;
                }
                let inv = 1.0 / (msq / (cols as f64) + (eps as f64)).sqrt();
                for c in 0..cols {
                    let h = (x_q[r * cols + c] as f64) + (s_q[r * cols + c] as f64);
                    let exp = h * inv * (w_q[c] as f64);
                    assert!((out_a[r * cols + c] as f64 - exp).abs() <= 3e-2);
                }
            }
            if stage_cap == 0 {
                // Reject view dtype mismatch, `Index::ROW` on 1-D `[C]` view, `Axis::Part` on
                // 2-D `[R, C]` view, and non-F32 `pre_program` output 0.
                let mut bad_dt = tiled.clone();
                bad_dt.schedule.views[2].dtype = ScalarDType::F32;
                assert!(NvidiaPtxLowerer.lower_tiled(&bad_dt, &TargetSm::Sm103a).is_err());

                let bad_row_post = {
                    let mut b = Builder::new(3);
                    let nrm = b.lane(0).unwrap();
                    let r = b.side(Dtype::Bf16, Index::ROW).unwrap();
                    let y = b.binary(Binary::Mul, nrm, r).unwrap();
                    b.output(y, Dtype::Bf16).unwrap();
                    b.finish().unwrap()
                };
                let mut bad_row = tiled.clone();
                if let Some(TileOpAttachment::RowReduceProgram { post_program, .. }) =
                    bad_row.op_attachments.get_mut(&0)
                {
                    *post_program = bad_row_post.canonical();
                }
                assert!(NvidiaPtxLowerer.lower_tiled(&bad_row, &TargetSm::Sm103a).is_err());

                let bad_part_pre = {
                    let mut b = Builder::new(0);
                    let x = b
                        .side(Dtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } })
                        .unwrap();
                    let s0 = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
                    let h = b.binary(Binary::Add, x, s0).unwrap();
                    b.output(h, Dtype::F32).unwrap();
                    b.output(h, Dtype::Bf16).unwrap();
                    b.finish().unwrap()
                };
                let mut bad_part = tiled.clone();
                if let Some(TileOpAttachment::RowReduceProgram { pre_program, .. }) =
                    bad_part.op_attachments.get_mut(&0)
                {
                    *pre_program = bad_part_pre.canonical();
                }
                assert!(NvidiaPtxLowerer.lower_tiled(&bad_part, &TargetSm::Sm103a).is_err());

                let bad_kind_pre = {
                    let mut b = Builder::new(0);
                    let x = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
                    let s0 = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
                    let h = b.binary(Binary::Add, x, s0).unwrap();
                    b.output(h, Dtype::Bf16).unwrap();
                    b.output(h, Dtype::Bf16).unwrap();
                    b.finish().unwrap()
                };
                let mut bad_kind = tiled.clone();
                if let Some(TileOpAttachment::RowReduceProgram { pre_program, .. }) =
                    bad_kind.op_attachments.get_mut(&0)
                {
                    *pre_program = bad_kind_pre.canonical();
                }
                assert!(NvidiaPtxLowerer.lower_tiled(&bad_kind, &TargetSm::Sm103a).is_err());

                // Reject 2-D block `[32, 2, 1]` instead of silently truncating to `block[0]`.
                let mut bad_block = tiled.clone();
                bad_block.schedule.block = [32, 2, 1];
                assert!(NvidiaPtxLowerer.lower_tiled(&bad_block, &TargetSm::Sm103a).is_err());

                // Exact B300 per-CTA SMEM reservation boundary (`smem_per_sm = 233,472`,
                // `reserved_smem_per_cta = 1,024`, so 2-CTA cap is `115,712 B`):
                // `115,712 B` passes `min_cta_per_sm = 2`, while `115,840 B` (`2*115,840 <= 232,448`
                // without reservation, but `2*(115,840 + 1,024) > 233,472`) must fail `2` and pass `1`,
                // and `derive_row_launch_plan` must auto-select `2` at `28,896` and `1` at `28,928`.
                let sm103 = crate::codegen::legalize::NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
                let p_fit = crate::codegen::rows::plan::derive_row_launch_plan(
                    crate::codegen::reduction::ReductionIoDType::F32, 28_896, 1, false, 64, sm103,
                ).unwrap();
                assert_eq!((p_fit.total_smem_bytes, p_fit.min_cta_per_sm), (115_712, 2));
                let p_over = crate::codegen::rows::plan::derive_row_launch_plan(
                    crate::codegen::reduction::ReductionIoDType::F32, 28_928, 1, false, 64, sm103,
                ).unwrap();
                assert_eq!((p_over.total_smem_bytes, p_over.min_cta_per_sm), (115_840, 1));

                let mut at_cap = tiled.clone();
                if let Some(TileOpAttachment::RowReduceProgram { stage_cap_elems, min_cta_per_sm, .. }) =
                    at_cap.op_attachments.get_mut(&0)
                {
                    *stage_cap_elems = 28_896; // 115,584 + 128 = 115,712 B == cta_smem_cap(sm103, 2)
                    *min_cta_per_sm = 2;
                }
                at_cap.schedule.views.last_mut().unwrap().shape = vec![115_712 / 4];
                assert!(NvidiaPtxLowerer.lower_tiled(&at_cap, &TargetSm::Sm103a).is_ok());

                let mut over_cap = tiled.clone();
                if let Some(TileOpAttachment::RowReduceProgram { stage_cap_elems, min_cta_per_sm, .. }) =
                    over_cap.op_attachments.get_mut(&0)
                {
                    *stage_cap_elems = 28_928; // 115,712 + 128 = 115,840 B > cta_smem_cap(sm103, 2)
                    *min_cta_per_sm = 2;
                }
                over_cap.schedule.views.last_mut().unwrap().shape = vec![115_840 / 4];
                assert!(NvidiaPtxLowerer.lower_tiled(&over_cap, &TargetSm::Sm103a).is_err());

                // Exact hardware `resident_blocks` boundary (`32` CTA slots on B300):
                // `32 × 32` threads passes, while `33 × 32 = 1056 <= 2048` threads must fail `33 > 32`.
                let mut slot_prog = tiled;
                slot_prog.schedule.block = [32, 1, 1];
                slot_prog.schedule.roles[0].threads = 32;
                if let Some(TileOpAttachment::RowReduceProgram { min_cta_per_sm, .. }) =
                    slot_prog.op_attachments.get_mut(&0)
                {
                    *min_cta_per_sm = 32;
                }
                assert!(NvidiaPtxLowerer.lower_tiled(&slot_prog, &TargetSm::Sm103a).is_ok());
                if let Some(TileOpAttachment::RowReduceProgram { min_cta_per_sm, .. }) =
                    slot_prog.op_attachments.get_mut(&0)
                {
                    *min_cta_per_sm = 33;
                }
                assert!(NvidiaPtxLowerer.lower_tiled(&slot_prog, &TargetSm::Sm103a).is_err());
            }
        }
    }
}
