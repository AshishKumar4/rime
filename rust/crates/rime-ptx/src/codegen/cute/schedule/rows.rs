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
    GridRemap, RowOutputKind, TileOpAttachment, TiledProgram,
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
use crate::codegen::hooks::{Axis, Coordinate, Dtype, Extent, Kind, Program, buffer_dtype, side_specs};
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
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_or_aligned_ptr, emit_warp_prefix_reduce_f32,
    emit_warp_reduce_f32, finalize_planned_row_kernel, plain_row_abi, plan_row_kernel,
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

/// Converts a `RowMapOut` descriptor to its device-agnostic `RowOutputKind`.
pub(crate) const fn row_map_out_to_kind(out: RowMapOut) -> RowOutputKind {
    match out {
        RowMapOut::Row(_) => RowOutputKind::Row,
        RowMapOut::Parted { parts, .. } => RowOutputKind::Parted { parts },
        RowMapOut::RowSums { count, .. } => RowOutputKind::RowSums { count },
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

fn decode_row_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<DecodedRowProgram, RowSpecError> {
    if prog.schedule.ops.len() != 1
        || prog.grid_remap != GridRemap::Identity
        || prog.schedule.grid != [1, 1, 1]
        || !prog.tile_maps.is_empty()
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let rime_schedule::ir::ScheduleOp::Elementwise {
        inputs: op_inputs,
        output: op_output,
        role: 0,
        ..
    } = &prog.schedule.ops[0]
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    let Some(TileOpAttachment::RowProgram {
        program_canonical,
        outputs: kind_bindings,
        accurate,
        uses_pdl,
        min_cta_per_sm,
        ..
    }) = prog.op_attachments.get(&0)
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    if *uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    let hooks_prog = Program::parse(program_canonical).map_err(|_| RowSpecError::InvalidChainConfig)?;
    validate_row_program(&hooks_prog, 0, facts)?;
    let gmem_count = prog
        .schedule
        .views
        .iter()
        .filter(|v| v.space == rime_schedule::ir::MemorySpace::Gmem)
        .count();
    if hooks_prog.sides().is_empty()
        || kind_bindings.is_empty()
        || op_inputs.len() != hooks_prog.sides().len()
        || gmem_count != op_inputs.len() + kind_bindings.len()
        || kind_bindings[0].0 != *op_output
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
            RowOutputKind::Row => 1usize,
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
    let non_gmem: Vec<_> = prog
        .schedule
        .views
        .iter()
        .filter(|v| v.space != rime_schedule::ir::MemorySpace::Gmem)
        .collect();
    if want_smem == 0 {
        if !non_gmem.is_empty() {
            return Err(RowSpecError::InvalidChainConfig);
        }
    } else {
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
    }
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
        min_cta_per_sm: (*min_cta_per_sm).max(1),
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

fn row_program_anchors(program: &Program) -> Result<(RowAnchor, RowAnchor), RowSpecError> {
    let row_anchor = program
        .sides()
        .iter()
        .enumerate()
        .find_map(|(i, s)| match s.index.row {
            Axis::Block(1) => Some((i, 0u8, 1u16)),
            Axis::Part { count, .. } | Axis::Parts(count) => Some((i, 0u8, count)),
            _ => None,
        })
        .ok_or(RowSpecError::InvalidChainConfig)?;
    let col_anchor = program
        .sides()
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
        dims[1] = match out {
            RowMapOut::Row(_) => cols_ext.whole(),
            RowMapOut::Parted { parts, .. } => cols_ext
                .parts(parts)
                .ok_or(RowSpecError::InvalidChainConfig)?,
            RowMapOut::RowSums { count, .. } => DimConstraint::Fixed(u64::from(count)),
        };
        let ret_spec = FormalBufferSpec {
            dtype_mask: dtype_bit(buffer_dtype(out.dtype())),
            rank: Some(2),
            dims,
            same_dtype_as_arg: None,
        };
        if !matches!(out, RowMapOut::RowSums { .. }) {
            let expected_parts = match out {
                RowMapOut::Row(_) => 1u16,
                RowMapOut::Parted { parts, .. } => parts,
                RowMapOut::RowSums { .. } => unreachable!(),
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

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        if rows_ext.div == 1 {
            ScalarParamRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim }
        } else {
            ScalarParamRule::EqArgDiv {
                arg: rows_ext.arg,
                dim: rows_ext.dim,
                div: u32::from(rows_ext.div),
            }
        },
        if cols_ext.div == 1 {
            ScalarParamRule::EqArgDim { arg: cols_ext.arg, dim: cols_ext.dim }
        } else {
            ScalarParamRule::EqArgDiv {
                arg: cols_ext.arg,
                dim: cols_ext.dim,
                div: u32::from(cols_ext.div),
            }
        },
    ]);
    check_param_budget(params.len())?;

    let grid0 = if rows_ext.div == 1 {
        GridDimRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim }
    } else {
        GridDimRule::CeilDivArgDim {
            arg: rows_ext.arg,
            dim: rows_ext.dim,
            div: u32::from(rows_ext.div),
            mul: 1,
        }
    };
    let smem_bytes = row_map_smem_bytes(dec.total_rowsums, dec.warps, facts.max_smem_bytes)?;
    let min_cta_per_sm = if smem_bytes <= facts.max_smem_bytes / 2 {
        dec.min_cta_per_sm
    } else {
        1
    };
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
        min_cta_per_sm,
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

/// Verifies `prog` (`RowProgram`) against `rime-schedule` contracts and emits ONE certified,
/// vectorized `[R, C]` PTX `GeneratedKernel`.
pub(crate) fn emit_tiled_row_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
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

    let mut slot_dts: Vec<ReductionIoDType> = Vec::new();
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
        let site_col0 = Site {
            lanes: &[],
            row: "%r_row",
            col: "0",
            group: None,
            rows: "%r_rows",
            cols: "%r_cols",
            sides: &side_refs,
            accurate: dec.accurate,
        };
        for (k, &(entry, _)) in vec_entries.iter().enumerate() {
            let eb = program.sides()[usize::from(entry.0)].dtype.bytes();
            if eb == 2 {
                uses_coff2 = true;
            } else {
                uses_coff4 = true;
            }
            emit_side_addr(&mut body, program, &site_col0, entry);
            body.push(format!("mov.u64 %rd_hkvr{k}, %hkd0;"));
            emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkvr{k}"), (vlen * eb).min(16));
        }

        for (out_idx, &out) in outputs.iter().enumerate() {
            let dt = hook_out_io_dtype(out.dtype()).expect("vectorized row program output");
            let eb = dt.element_bytes();
            if eb == 2 {
                uses_coff2 = true;
            } else {
                uses_coff4 = true;
            }
            let row_mult = match out {
                RowMapOut::Row(_) => {
                    slot_dts.push(dt);
                    eb
                }
                RowMapOut::Parted { parts, .. } => {
                    if parts > 1 {
                        has_parted_gt1 = true;
                    }
                    for _ in 0..parts {
                        slot_dts.push(dt);
                    }
                    u32::from(parts) * eb
                }
                RowMapOut::RowSums { .. } => unreachable!("total_rowsums == 0"),
            };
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
            for (k, &(entry, base_slot)) in vec_entries.iter().enumerate() {
                let dtype = program.sides()[usize::from(entry.0)].dtype;
                let eb = dtype.bytes();
                let chunk = (16 / eb).min(vlen);
                if e.is_multiple_of(chunk) {
                    let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
                    body.push(format!("add.u64 %rd_ptr, %rd_hkvr{k}, {coff};"));
                    emit_load_col_entry_vec_aligned(&mut body, dtype, "%rd_ptr", e * eb, chunk, base_slot);
                }
            }
            let vsite = RowHookSite::standard(RowHookRole::Cotangent, "%r_ce", dec.accurate);
            let out_regs = emit_program_preloaded_entries_row(
                &mut body,
                program,
                vsite,
                |i| !held[i],
                &vec_entries,
                e,
            );
            for (slot_idx, (&dt, hreg)) in slot_dts.iter().zip(&out_regs).enumerate() {
                emit_pack_hook_out_elem(&mut body, slot_idx, dt, e, hreg);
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
                RowMapOut::RowSums { .. } => unreachable!("total_rowsums == 0"),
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
            if let RowMapOut::RowSums { count, dtype } = out {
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
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_cols", "%rd_tid", "%rd_col"]),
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
        for k in 0..vec_entries.len() {
            u64_vec.push(format!("%rd_hkvr{k}"));
        }
        for out_idx in 0..outputs.len() {
            u64_vec.push(format!("%rd_hkor{out_idx}"));
        }
        let u64_refs: Vec<&str> = u64_vec.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &u64_refs));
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

/// Lowers an already-verified `TileOpAttachment::RowProgram` inside `lower_tiled_schedule` into
/// a standard [`LoweredSchedule`].
pub(super) fn lower_tiled_row_program(
    prog: &TiledProgram,
    target: TargetSm,
    report: VerifiedReport,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    let facts = NvidiaTargetFacts::for_sm(target)
        .map_err(|e| ScheduleLowerError::TargetLookup(format!("{e:?}")))?;
    let generated = emit_verified_row_program_kernel(prog, Emitter::RowMap, facts)
        .map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;
    let kernel = generated.module.kernels[0].clone();
    Ok(LoweredSchedule {
        kernel,
        module: generated.module,
        ptx_text: generated.ptx_text,
        abi: generated.formal_abi,
        smem_bytes: generated.smem_bytes,
        peak_tmem_columns: generated.tmem_columns,
        report,
    })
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
    }
}
