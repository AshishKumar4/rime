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

use super::{
    TmemSlice, builder::Reduction, tma_ring::RingBinding,
    order::{emit_column_mask, emit_whole_tile_pred, emit_warp_all_visible}, transfer::emit_packed_store,
};
use crate::codegen::cute::{self, copy::{emit_tmem_ld_issue_at, emit_tmem_row_at, emit_pack_bf16_quads}};
use rime_schedule::ir::{BufferId, TensorView};
use rime_schedule::tile_graph::{FragmentTurn, ProbabilityInput, ProbabilityStore, ReduceKind, TileMask};
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_facts::TargetSm;
use rime_schedule::ir::{ScalarDType, TargetCapabilities};
use rime_schedule::tile_graph::{
    GridRemap, RowOutputKind, RowReduceMode, RowReduceStats, TileOpAttachment, TiledProgram,
    validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::VerifiedReport;

use crate::codegen::abi::{
    DimConstraint, GridDimRule, ScalarParamRule,
    dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::emit::{
    ColumnSlots, ColumnWindow, Run, Site, col_vector_entries, emit_side_addr,
    emit_where_preloaded, held_over_with_invariant_lanes,
};
use crate::codegen::hooks::{
    Axis, Coordinate, Dtype, Extent, Index, Kind, Node, Program, Side, buffer_dtype, operands,
    side_spec,
};
use crate::codegen::ir::{GeneratedKernel, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    OUTPUT_REG, RowHookRole, RowHookSite, check_param_budget, emit_load_output_ptrs,
    emit_load_side_ptrs, emit_pack_hook_out_elem, emit_scalar_store_packed_b32,
    emit_store_parted_output, emit_store_row_output, emit_store_rowsum_lane,
    emit_store_rowsum_output, emit_vec_store_b32, hook_out_io_dtype, validate_row_program,
};
use crate::codegen::rows::plan::{ROW_CONTROL_REGISTERS, RowSpecError};
use crate::codegen::rows::primitives::{
    PlannedRowKernel, ReduceOp, emit_block_reduce_f32, emit_block_reduce_f32_batch,
    emit_or_aligned_ptr, emit_warp_prefix_reduce_f32, emit_warp_reduce_f32,
    finalize_planned_row_kernel_turning, io_to_buffer_dtype, emit_row_exit, plan_row_kernel,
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

pub(crate) fn hook_side_input_axis(index: Index) -> rime_schedule::tile_graph::RowInputAxis {
    use rime_schedule::tile_graph::RowInputAxis;
    if let Axis::Part { count, .. } | Axis::Parts(count) = index.col {
        RowInputAxis::Parted { parts: count }
    } else if index.rank() <= 1 {
        if index.row != Axis::Broadcast && index.col == Axis::Broadcast {
            RowInputAxis::Row1D
        } else {
            RowInputAxis::Col1D
        }
    } else {
        RowInputAxis::Elem2D
    }
}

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

fn checked_output(
    prog: &TiledProgram,
    out_vid: rime_schedule::ir::BufferId,
    kind: RowOutputKind,
    offset: usize,
    program: &Program,
    single: Option<&Program>,
) -> Result<(usize, Dtype), RowSpecError> {
    let count = match kind {
        RowOutputKind::Row | RowOutputKind::RowSumScalar | RowOutputKind::ColPartial { .. } => 1,
        RowOutputKind::Parted { parts } => usize::from(parts),
        RowOutputKind::RowSums { count } => usize::from(count),
    };
    let dt = program.outputs().get(offset).ok_or(RowSpecError::InvalidChainConfig)?.dtype;
    for p in std::iter::once(program).chain(single) {
        let slice = p.outputs().get(offset..offset + count).ok_or(RowSpecError::InvalidChainConfig)?;
        if slice.is_empty() || slice.iter().any(|o| o.dtype != dt) {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    let view = prog.schedule.views.iter().find(|v| v.id == out_vid).ok_or(RowSpecError::InvalidChainConfig)?;
    if view.space != rime_schedule::ir::MemorySpace::Gmem || !view.is_output || view.dtype != hook_dtype_to_scalar(dt) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    Ok((count, dt))
}

fn map_row_sides(
    inputs: &[rime_schedule::ir::BufferId],
    views: &[&rime_schedule::ir::TensorView],
    bound: &mut [Option<Side>],
    ids: &[rime_schedule::ir::BufferId],
    program: &Program,
) -> Result<Vec<usize>, RowSpecError> {
    ids.iter().zip(program.sides()).map(|(&id, &side)| {
        let idx = inputs.iter().position(|&v| v == id).ok_or(RowSpecError::InvalidChainConfig)?;
        let view = views[idx];
        use rime_schedule::tile_graph::RowInputAxis;
        let axes: &[&str] = match hook_side_input_axis(side.index) {
            RowInputAxis::Col1D => &["c"],
            RowInputAxis::Row1D => &["r"],
            RowInputAxis::Elem2D => &["r", "c"],
            RowInputAxis::Parted { parts } => {
                if view.shape.get(1) != Some(&u64::from(parts)) { return Err(RowSpecError::InvalidChainConfig); }
                &["r", "p", "c"]
            }
        };
        if view.dtype != hook_dtype_to_scalar(side.dtype) || view.dim_names.as_slice() != axes
            || bound[idx].is_some_and(|prev| prev != side)
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
        bound[idx] = Some(side);
        Ok(idx)
    }).collect()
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
        let (count, dt) = checked_output(prog, out_vid, kind, offset, &hooks_prog, None)?;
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
            RowOutputKind::ColPartial { .. } => return Err(RowSpecError::InvalidChainConfig),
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
    let live_regs = u64::from(ROW_CONTROL_REGISTERS + 16) + total_rowsums as u64;
    if live_regs > u64::from(facts.thread_registers) {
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
            Axis::Block(1) | Axis::Member { span: 1, .. } => Some((i, 0u8, 1u16)),
            Axis::Part { count, .. } | Axis::Parts(count) => Some((i, 0u8, count)),
            _ => None,
        })
        .ok_or(RowSpecError::InvalidChainConfig)?;
    let col_anchor = sides
        .iter()
        .enumerate()
        .find_map(|(i, s)| {
            let col_dim = u8::try_from(Index { col: Axis::Broadcast, ..s.index }.rank()).ok()?;
            match s.index.col {
                Axis::Block(1) | Axis::Member { span: 1, .. } => Some((i, col_dim, 1u16)),
                Axis::Part { count, .. } | Axis::Parts(count) => Some((i, col_dim, count)),
                _ => None,
            }
        })
        .ok_or(RowSpecError::InvalidChainConfig)?;
    Ok((row_anchor, col_anchor))
}

/// Hook lanes, launch geometry and ABI order of a multi-pass row reduction.
type RowInputs = Vec<(rime_schedule::ir::ScalarDType, rime_schedule::tile_graph::RowInputAxis)>;

pub(crate) fn row_reduction(
    plan: crate::codegen::rows::plan::RowLaunchPlan,
    (name, row_width_hint, accurate, uses_pdl): (String, u32, bool, bool),
    reduce: RowReduceMode,
    [(pre_program, pre_side_indices), (post_program, post_side_indices)]: [(String, Vec<usize>); 2],
    (inputs, output_dtypes, aux_sources): (RowInputs, Vec<rime_schedule::ir::ScalarDType>, Vec<(bool, u16)>),
    (stage_cap_elems, smem_bytes, warp_per_row): (u32, u32, bool),
    (runtime_eps, stat_outputs, precomputed_sum_index, fp8_scale_output): (bool, RowReduceStats, Option<usize>, bool),
) -> Result<TiledProgram, RowSpecError> {
    use rime_schedule::tile_graph::{RowReduceProgramConfig, build_tiled_row_reduce_program};
    build_tiled_row_reduce_program(RowReduceProgramConfig {
        name, variant: rime_schedule::ir::LaunchVariant::Main, block_threads: plan.threads_per_block,
        min_cta_per_sm: plan.min_cta_per_sm, row_width_hint, accurate, uses_pdl,
        reduce, pre_program, pre_side_indices, post_program, post_side_indices,
        inputs, output_dtypes, aux_sources, stage_cap_elems, smem_bytes, runtime_eps,
        stat_outputs, warp_per_row, precomputed_sum_index, fp8_scale_output,
    }).map_err(|_| RowSpecError::InvalidChainConfig)
}

struct RowLaunch {
    threads: u32,
    min_cta: u32,
    dtype: ReductionIoDType,
    uses_pdl: bool,
    smem: u32,
    rows_per_block: u32,
    eps: bool,
    alias_rows: bool,
}

impl RowLaunch {
    fn plan(
        self,
        sides: &[Side],
        outputs: impl Iterator<Item = (RowOutputKind, crate::codegen::tma::BufferDType)>,
        facts: NvidiaTargetFacts,
    ) -> Result<PlannedRowKernel, RowSpecError> {
        let (ra, ca) = side_slice_anchors(sides)?;
        let extent = |(idx, dim, div): RowAnchor| {
            u8::try_from(idx).map(|arg| Extent::divided(arg, dim, div)).map_err(|_| RowSpecError::InvalidChainConfig)
        };
        let (rows, cols) = (extent(ra)?, extent(ca)?);
        let any = DimConstraint::AnyPos;
        let mut abi = super::builder::KernelAbiBuilder::default();
        for (i, side) in sides.iter().enumerate() {
            let mut spec = side_spec(side, rows, cols, any).ok_or(RowSpecError::InvalidChainConfig)?;
            for (idx, dim, div) in [ra, ca] {
                if idx == i {
                    spec.dims[usize::from(dim)] = if div == 1 { any } else { DimConstraint::MultipleOf(div.into()) };
                }
            }
            abi.push_device_arg(format!("p_hook_s{i}"), spec);
        }
        let mut partial = None;
        for (i, (kind, dtype)) in outputs.enumerate() {
            let idx = u8::try_from(i).map_err(|_| RowSpecError::InvalidChainConfig)?;
            let (mut r, mut c) = (rows.whole(), Some(cols.whole()));
            let mut parts = None;
            match kind {
                RowOutputKind::Row => parts = Some(1),
                RowOutputKind::Parted { parts: n } => {
                    parts = Some(n);
                    c = Some(cols.parts(n).ok_or(RowSpecError::InvalidChainConfig)?);
                }
                RowOutputKind::RowSums { count } => c = Some(DimConstraint::Fixed(count.into())),
                RowOutputKind::RowSumScalar => c = None,
                RowOutputKind::ColPartial { period } => {
                    r = match partial {
                        Some(ret) => DimConstraint::EqRetDim { ret, dim: 0 },
                        None => {
                            partial = Some(idx);
                            if period == 1 { any } else { DimConstraint::MultipleOf(period) }
                        }
                    };
                }
            }
            let mask = dtype_bit(dtype);
            let buf = match c {
                Some(c) => super::builder::buf_spec_2d(mask, r, c),
                None => super::builder::buf_spec_1d(mask, r),
            };
            abi.push_ret(format!("p_hook_o{i}"), buf);
            if self.alias_rows && let Some(parts) = parts {
                for (arg, side) in sides.iter().enumerate() {
                    let same = match (parts, side.index.col) {
                        (1, Axis::Block(1)) => true,
                        (n, Axis::Part { count, .. } | Axis::Parts(count)) => n > 1 && count == n,
                        _ => false,
                    };
                    if side.index.row == Axis::Block(1) && same && buffer_dtype(side.dtype) == dtype {
                        abi.alias(arg as u8, idx, false);
                    }
                }
            }
        }
        let extent = abi.params.len();
        abi.push_scalar_u32("p_rows", extent_scalar_rule(rows));
        abi.push_scalar_u32("p_cols", extent_scalar_rule(cols));
        if self.eps {
            abi.push_scalar_f32("p_eps", ScalarParamRule::Any);
        }
        check_param_budget(abi.params.len())?;
        let div = u32::from(rows.div) * self.rows_per_block;
        let x = match partial {
            Some(ret) => GridDimRule::EqRetDim { ret, dim: 0 },
            None if div == 1 => GridDimRule::EqArgDim { arg: rows.arg, dim: rows.dim },
            None => GridDimRule::CeilDivArgDim { arg: rows.arg, dim: rows.dim, div, mul: 1 },
        };
        let (params, formal_abi) = abi.build_abi(self.threads, [x, GridDimRule::Fixed(1), GridDimRule::Fixed(1)], self.smem);
        plan_row_kernel(
            facts.target_sm, self.dtype, self.min_cta, self.uses_pdl, facts, (params, formal_abi),
            match partial {
                Some(result) => crate::codegen::rows::primitives::RowDomain::Partitions {
                    operand: extent, rows: extent_scalar_rule(rows), result,
                },
                None => crate::codegen::rows::primitives::RowDomain::Rows { operand: extent, axis: super::GridAxis::X },
            },
        )
    }
}

fn plan_decoded_row_program(
    dec: &DecodedRowProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let launch = RowLaunch {
        threads: dec.threads, min_cta: dec.min_cta_per_sm, dtype: row_program_legalize_dtype(&dec.hooks_prog),
        uses_pdl: dec.uses_pdl, smem: row_map_smem_bytes(dec.total_rowsums, dec.warps, facts.max_smem_bytes)?,
        rows_per_block: 1, eps: false, alias_rows: true,
    };
    let outputs = dec.outputs.iter().map(|&o| (row_map_out_to_kind(o), buffer_dtype(o.dtype())));
    launch.plan(dec.hooks_prog.sides(), outputs, facts)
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
    body: &mut ins::PtxBody,
    program: &Program,
    site: RowHookSite<'_>,
    wanted: impl Fn(usize) -> bool,
    preloaded: &[ColumnWindow],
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
    emit_row_hook(body, program, &hook_site, wanted, preloaded, elem_idx)
}

fn emit_row_hook(
    body: &mut ins::PtxBody,
    program: &Program,
    site: &Site<'_>,
    wanted: impl Fn(usize) -> bool,
    preloaded: &[ColumnWindow],
    elem_idx: u32,
) -> Vec<String> {
    match emit_where_preloaded(body, program, site, wanted, preloaded, elem_idx) {
        Ok(outputs) => outputs,
        Err(error) => {
            // Preserve the first site error for certification. Output references
            // are determined by the program independently of materialization.
            body.record_defect(error.to_string());
            program.outputs().iter().map(|out| crate::codegen::hooks::emit::register(program, out.value)).collect()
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

fn push_pack_out_reg_decls_indexed(
    reg_decls: &mut Vec<PtxRegDecl>,
    slots: &[(usize, ReductionIoDType, u32)],
    emit_b16: bool,
) {
    let mut f32_ev: Vec<String> = Vec::new();
    let mut b32_ho: Vec<String> = Vec::new();
    for &(slot_idx, dt, drain_elems) in slots {
        if !matches!(dt, ReductionIoDType::F32) {
            f32_ev.push(format!("%f_ho_ev{slot_idx}"));
        }
        let words = (drain_elems * dt.element_bytes()) / 4;
        for w in 0..words {
            b32_ho.push(format!("%r_ho{slot_idx}_{w}"));
        }
    }
    if !f32_ev.is_empty() {
        let refs: Vec<&str> = f32_ev.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &refs));
        if emit_b16 {
            reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]));
        }
    }
    if !b32_ho.is_empty() {
        let refs: Vec<&str> = b32_ho.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &refs));
    }
}

fn emit_col_elem_idx(body: &mut ins::PtxBody, e: u32) {
    if e == 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_ce", [vreg_op("%r_col")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_ce", [vreg_op("%r_col"), imm(e as u64)]));
    }
}

fn finish_row(
    emitter: Emitter, facts: NvidiaTargetFacts, planned: PlannedRowKernel, prog: &TiledProgram,
    regs: Vec<PtxRegDecl>, body: ins::PtxBody,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let symbol = (planned.formal_abi.smem_bytes > 0).then(|| "smem_row".into());
    finalize_planned_row_kernel_turning(emitter, facts, planned, prog.schedule.name.clone(), symbol, regs, body, 0)
}

/// Keep one vector of output values and one accumulator per row sum
/// alongside the induction and reduction registers.
fn vector_register_budget(threads: u32, facts: NvidiaTargetFacts, rows: usize, sums: usize) -> usize {
    let regs = crate::codegen::rows::hooked::target_thread_reg_budget(threads, facts) as usize;
    regs.saturating_sub(ROW_CONTROL_REGISTERS as usize + rows * 4 + sums)
}

fn preload_entries(program: &Program, width: u32, budget: usize) -> Vec<ColumnWindow> {
    let mut words = 0;
    col_vector_entries(program, width).into_iter().take_while(|window| {
        words += 2 + window.words() as usize;
        words <= budget
    }).collect()
}

fn run_hook_program_at(
    body: &mut ins::PtxBody,
    program: &Program,
    (sides, lanes): (&[&str], &[&str]),
    (row_reg, col_reg, accurate): (&str, &str, bool),
    wanted: &dyn Fn(usize) -> bool,
    preloaded: &[ColumnWindow],
    elem_idx: u32,
) -> Vec<String> {
    let site = Site {
        lanes,
        row: row_reg,
        col: col_reg,
        group: None,
        rows: "%r_rows",
        cols: "%r_cols",
        sides,
        accurate,
    };
    emit_row_hook(body, program, &site, wanted, preloaded, elem_idx)
}

fn collect_unique_gmem_input_views<'a>(
    prog: &'a TiledProgram,
    op_inputs: &[rime_schedule::ir::BufferId],
    seen_views: &mut std::collections::BTreeSet<rime_schedule::ir::BufferId>,
) -> Result<Vec<&'a rime_schedule::ir::TensorView>, RowSpecError> {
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
    Ok(input_views)
}

fn finalize_bound_input_sides(
    bound_sides: Vec<Option<Side>>,
    input_views: &[&rime_schedule::ir::TensorView],
) -> Result<Vec<Side>, RowSpecError> {
    bound_sides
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
        .collect()
}

struct VecSideEntryPlan {
    window: ColumnWindow,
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
    fn from_entries(program: &Program, vec_entries: &[ColumnWindow]) -> Self {
        let mut anchors: Vec<(u8, u16)> = Vec::new();
        let mut side_anchor: std::collections::BTreeMap<u8, (usize, u16)> =
            std::collections::BTreeMap::new();
        let mut entries = Vec::with_capacity(vec_entries.len());
        for &window in vec_entries {
            let entry = window.entry;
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
            entries.push(VecSideEntryPlan { window, anchor_idx, part_delta });
        }
        Self { anchors, entries }
    }
}

/// Row-invariant values live beside the vector inputs for the entire
/// column loop. Stream any remaining slots, including their dependents.
fn row_held_over(
    program: &Program, invariant_lane_mask: u64, budget: usize, vectors: &VecSidePlan,
) -> Vec<bool> {
    let mut held = held_over_with_invariant_lanes(
        program, Run { along: Coordinate::Col, length: 0 }, invariant_lane_mask,
    );
    let words: usize = vectors.entries.iter().map(|ep| ep.window.words() as usize).sum();
    let mut free = budget.saturating_sub(2 * vectors.anchors.len() + words);
    for (idx, node) in program.nodes().iter().enumerate() {
        if !held[idx] || operands(node).iter().any(|op| !held[op.index()]) {
            held[idx] = false;
        } else if matches!(*node, Node::Entry(side, _)
            if matches!(program.sides()[usize::from(side)].index.col, Axis::Slots(_)))
        {
            held[idx] = free > 0;
            free = free.saturating_sub(1);
        }
    }
    held
}

struct VecSideHoist<'a> {
    program: &'a Program,
    side_refs: &'a [&'a str],
    plan: &'a VecSidePlan,
    reg_prefix: &'a str,
    row_reg: &'a str,
    vlen: u32,
    accurate: bool,
}

fn emit_hoist_vec_side_ptrs(
    body: &mut ins::PtxBody,
    cfg: VecSideHoist<'_>,
    uses_coff2: &mut bool,
    uses_coff4: &mut bool,
) {
    let site_col0 = Site {
        lanes: &[],
        row: cfg.row_reg,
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
        let reg = format!("{}{a_idx}", cfg.reg_prefix);
        let index = cfg.program.sides()[usize::from(entry.0)].index;
        let arg = cfg.side_refs[usize::from(entry.0)];
        // All row loop forms already calculated row * columns. Keep
        // part zero as the anchor and offset other parts in the load.
        match (index.row, index.col.at_entry(entry.1)) {
            (Axis::Broadcast, Axis::Block(1) | Axis::Part { at: 0, .. }) => {
                body.emit(Line::scalar(Alu::MovU64, &reg, [vreg_op(arg)]));
            }
            (Axis::Block(1), col @ (Axis::Block(1) | Axis::Part { at: 0, .. })) => {
                let count = if let Axis::Part { count, .. } = col { u32::from(count) } else { 1 };
                body.emit(Line::scalar(Alu::MadLoU64, &reg, [vreg_op("%rd_row_el"), imm((count * eb) as u64), vreg_op(arg)]));
            }
            _ => {
                emit_side_addr(body, cfg.program, &site_col0, entry);
                body.emit(Line::scalar(Alu::MovU64, &reg, [vreg_op("%hkd0")]));
            }
        }
        emit_or_aligned_ptr(body, "%rd_al", &reg, (cfg.vlen * eb).min(16));
    }
    // Alignment is a power of two. The strongest constraint on the
    // shared row pitch implies every other anchor-relative offset.
    let pitch_align = cfg.plan.entries.iter().filter(|ep| ep.part_delta != 0).map(|ep| {
        let eb = ep.window.dtype.bytes();
        let align = (cfg.vlen * eb).min(16);
        let step = u32::from(ep.part_delta) * eb;
        align / (1u32 << step.trailing_zeros()).min(align)
    }).max().unwrap_or(1);
    emit_or_aligned_ptr(body, "%rd_al", "%rd_cols", pitch_align);
}

fn emit_preload_vec_chunk_at_elem(
    body: &mut ins::PtxBody, plan: &VecSidePlan, reg_prefix: &str, e: u32,
) {
    for ep in &plan.entries {
        let eb = ep.window.dtype.bytes();
        if e.is_multiple_of(ep.window.chunk()) {
            let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
            if ep.part_delta == 0 {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{reg_prefix}{}", ep.anchor_idx)), vreg_op(coff)]));
            } else {
                let step_bytes = u64::from(ep.part_delta) * u64::from(eb);
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_cols"), imm(step_bytes)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{reg_prefix}{}", ep.anchor_idx)), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op(coff)]));
            }
            ep.window.load_aligned(body, "%rd_ptr", e * eb);
        }
    }
}

/// Verifies `prog` (`RowProgram`) against `rime-schedule` contracts and emits ONE certified,
/// vectorized `[R, C]` PTX `GeneratedKernel`.
pub(crate) fn emit_tiled_row_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    packet: Option<u32>,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let active = verify_tiled_row_program(prog, facts)?;
    emit_verified_row_program_kernel(active.as_ref(), emitter, facts, packet)
}

fn emit_verified_row_program_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    packet: Option<u32>,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let dec = decode_row_program(prog, facts)?;
    let planned = plan_decoded_row_program(&dec, facts)?;
    let program = &dec.hooks_prog;
    let outputs = &dec.outputs;
    let stride = dec.threads;
    let total_rowsums = dec.total_rowsums;

    // A producer with a priced stream layout already chose a legal
    // packet. Generic element programs derive theirs from the graph.
    let vlen = packet.unwrap_or_else(|| {
        row_map_vec_width_and_regs(row_map_price_opts(program, outputs), stride, facts).0
    });
    let vec_entries = if vlen > 1 {
        col_vector_entries(program, vlen)
    } else {
        Vec::new()
    };
    let vec_side_plan = VecSidePlan::from_entries(program, &vec_entries);
    let can_vec = vlen > 1;
    let available = vector_register_budget(stride, facts, outputs.len(), total_rowsums);
    let held = row_held_over(program, 0, available, &vec_side_plan);
    let has_held = held.iter().any(|&h| h);

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(256));
    if dec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_side_ptrs(&mut body, program.sides().len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, outputs.len());
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }),
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }),
    ]);
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
        Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]),
        Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }),
    ]);
    body.emit_all([
        Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_cols"), imm(0)]),
        Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }),
    ]);
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_cols", [vreg_op("%r_cols")]),
        Line::scalar(Alu::CvtU64U32, "%rd_tid", [vreg_op("%r_tid")]),
    ]);

    if has_held {
        let site0 = RowHookSite::standard(RowHookRole::Cotangent, "0", dec.accurate);
        emit_program_preloaded_entries_row(&mut body, program, site0, |i| held[i], &[], 0);
    }

    let uses_smem = total_rowsums > 0 && dec.warps > 1;
    if total_rowsums > 0 {
        if uses_smem {
            body.emit_all([
                Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]),
                Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]),
            ]);
            body.emit_all([
                Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_row".into())]),
                Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]),
            ]);
        }
        for slot in 0..total_rowsums {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_rs{slot}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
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
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_al", [imm(0)]));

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
                row_reg: "%r_row",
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
            let dt = hook_out_io_dtype(out.dtype()).ok_or(RowSpecError::InvalidChainConfig)?;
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
            body.emit_all([
                Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_row_el"), imm(row_mult as u64)]),
                Line::scalar(Alu::AddU64, &format!("%rd_hkor{out_idx}"), [vreg_op(&format!("{OUTPUT_REG}{out_idx}")), vreg_op("%rd_tmp")]),
            ]);
            emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), (vlen * eb).min(16));
        }
        body.emit_all([
            Line::scalar(Alu::CvtU32U64, "%r_vtmp", [vreg_op("%rd_al")]),
            Line::scalar(Alu::AndB32, "%r_vtmp", [vreg_op("%r_vtmp"), imm(15)]),
        ]);
        if has_parted_gt1 {
            body.emit_all([
                Line::scalar(Alu::AndB32, "%r_vchk", [vreg_op("%r_cols"), imm((vlen - 1) as u64)]),
                Line::scalar(Alu::OrB32, "%r_vtmp", [vreg_op("%r_vtmp"), vreg_op("%r_vchk")]),
            ]);
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_vec", [vreg_op("%r_vtmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_vlim", [vreg_op("%r_cols"), imm((!(vlen - 1)).into())]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_vlim", [vreg_op("%r_vlim"), imm(0), vreg_op("%p_vec")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_vlim", [vreg_op("%r_vlim")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_col", [vreg_op("%r_tid"), imm(vlen as u64)]));
        body.emit_all([
            Line::Label("L_rm_vec".into()),
            Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_vlim")]),
            Line::guarded("%p_done", false, Typed::Bra { target: "L_rm_vec_end".into() }),
        ]);
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
        if uses_coff2 {
            body.emit(Line::scalar(Alu::ShlB64, "%rd_coff2", [vreg_op("%rd_col"), imm(1)]));
        }
        if uses_coff4 {
            body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_col"), imm(2)]));
        }
        for e in 0..vlen {
            emit_col_elem_idx(&mut body, e);
            emit_preload_vec_chunk_at_elem(&mut body, &vec_side_plan, "%rd_hkvr", e);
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
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{rs_idx}"), [vreg_op(&format!("%f_rs{rs_idx}")), vreg_op(hreg)]));
                    }
                }
            }
        }
        let mut cursor = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            match out {
                RowMapOut::Row(d) => {
                    let dt = hook_out_io_dtype(d).ok_or(RowSpecError::InvalidChainConfig)?;
                    let coff = if dt.element_bytes() == 2 { "%rd_coff2" } else { "%rd_coff4" };
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_hkor{out_idx}")), vreg_op(coff)]));
                    emit_vec_store_b32(&mut body, "%rd_ptr", &format!("%r_ho{cursor}_"), vlen, dt);
                    cursor += 1;
                }
                RowMapOut::Parted { parts, dtype } => {
                    let dt = hook_out_io_dtype(dtype).ok_or(RowSpecError::InvalidChainConfig)?;
                    let eb = dt.element_bytes();
                    let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_hkor{out_idx}")), vreg_op(coff)]));
                    if parts > 1 {
                        body.emit(Line::scalar(Alu::MulLoU64, "%rd_pstep", [vreg_op("%rd_cols"), imm(eb as u64)]));
                    }
                    for p in 0..usize::from(parts) {
                        if p > 0 {
                            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_pstep")]));
                        }
                        emit_vec_store_b32(&mut body, "%rd_ptr", &format!("%r_ho{}_", cursor + p), vlen, dt);
                    }
                    cursor += usize::from(parts);
                }
                RowMapOut::RowSums { .. } | RowMapOut::RowSumScalar(_) => {}
            }
        }
        body.emit_all([
            Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(u64::from(stride) * u64::from(vlen))]),
            Line::instruction(Typed::Bra { target: "L_rm_vec".into() }),
            Line::Label("L_rm_vec_end".into()),
        ]);
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_vlim"), vreg_op("%rd_tid")]));
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_col", [vreg_op("%rd_tid")]));
    }

    body.emit_all([
        Line::Label("L_rm_col".into()),
        Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
        Line::guarded("%p_done", false, Typed::Bra { target: "L_rm_end".into() }),
    ]);
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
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
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{rs_slot}"), [vreg_op(&format!("%f_rs{rs_slot}")), vreg_op(&out_regs[k])]));
                    rs_slot += 1;
                    k += 1;
                }
            }
            RowMapOut::RowSumScalar(_) => {
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{rs_slot}"), [vreg_op(&format!("%f_rs{rs_slot}")), vreg_op(&out_regs[k])]));
                rs_slot += 1;
                k += 1;
            }
        }
    }
    body.emit_all([
        Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(stride as u64)]),
        Line::instruction(Typed::Bra { target: "L_rm_col".into() }),
        Line::Label("L_rm_end".into()),
    ]);

    if total_rowsums > 0 {
        let warps = dec.warps;
        let slot_stride = warps * 4;
        for slot in 0..total_rowsums {
            let reg = format!("%f_rs{slot}");
            emit_warp_reduce_f32(&mut body, &reg, &reg, ReduceOp::Sum);
        }
        if warps > 1 {
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]),
                Line::guarded("%p_lane0", true, Typed::Bra { target: "L_rm_rs_sync".into() }),
            ]);
            body.emit_all([
                Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]),
                Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]),
            ]);
            for slot in 0..total_rowsums {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_rs{slot}"))], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: ((slot as u32) * slot_stride) as i64 } }));
            }
            body.emit_all([
                Line::Label("L_rm_rs_sync".into()),
                Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }),
            ]);
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]),
                Line::guarded("%p_w0", true, Typed::Bra { target: "L_exit".into() }),
            ]);
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_inw", [vreg_op("%r_lane"), imm(warps as u64)]));
            body.emit_all([
                Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]),
                Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]),
            ]);
            for slot in 0..total_rowsums {
                let reg = format!("%f_rs{slot}");
                body.emit(Line::scalar(Alu::MovF32, &reg, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::guarded("%p_inw", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![reg.to_string().into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: ((slot as u32) * slot_stride) as i64 } }));
                emit_warp_prefix_reduce_f32(&mut body, &reg, &reg, ReduceOp::Sum, warps);
            }
        }
        let rowsums: Vec<(usize, u16, Dtype)> = outputs
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.row_sum_count().map(|(c, d)| (i, c, d)))
            .collect();
        emit_store_rowsum_outputs(&mut body, &rowsums, "%r_tid", "rm_rs");
    }

    emit_row_exit(&mut body, dec.uses_pdl);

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
        let indexed: Vec<_> = slot_dts.iter().enumerate().map(|(i, &dt)| (i, dt, vlen)).collect();
        push_pack_out_reg_decls_indexed(&mut reg_decls, &indexed, false);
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

    finish_row(emitter, facts, planned, prog, reg_decls, body)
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
        accurate, uses_pdl, min_cta_per_sm, row_width_hint,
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
        if !matches!(p.lanes(), 3..=5) {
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
    let input_views = collect_unique_gmem_input_views(prog, op_inputs, &mut seen_views)?;
    if pre_prog.outputs()[0].dtype != Dtype::F32 {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut bound_sides: Vec<Option<Side>> = vec![None; op_inputs.len()];
    let mut map_sides = |ids: &[u32], p: &Program| map_row_sides(op_inputs, &input_views, &mut bound_sides, ids, p);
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
    let input_sides = finalize_bound_input_sides(bound_sides, &input_views)?;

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
                if view.dtype != ScalarDType::F8E4M3 || p_out_dt != Dtype::F32 {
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
                .map(|st| match *st {
                    RowOutStorage::Io(dt) => dt.element_bytes(),
                    RowOutStorage::Fp8E4M3 => 2,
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

fn emit_store_rowsum_outputs(
    body: &mut ins::PtxBody,
    rowsums: &[(usize, u16, Dtype)],
    lane_reg: &str,
    tag: &str,
) {
    let mut slot = 0usize;
    for &(out_idx, count, dtype) in rowsums {
        let count_u32 = u32::from(count);
        if count_u32 == 1 {
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op(lane_reg), imm(0)]),
                Line::guarded("%p_t0", true, Typed::Bra { target: format!("L_{tag}_sk_{out_idx}") }),
            ]);
            emit_store_rowsum_output(body, out_idx, &format!("%f_rs{slot}"), dtype, "%r_row", 0, 1);
            body.emit(Line::Label(format!("L_{tag}_sk_{out_idx}")));
            slot += 1;
        } else {
            let mut base_s = 0u32;
            while base_s < count_u32 {
                let chunk = (count_u32 - base_s).min(32);
                body.emit(Line::scalar(Alu::MovF32, "%f_sum", [vreg_op(&format!("%f_rs{slot}"))]));
                for l in 1..chunk {
                    body.emit_all([
                        Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op(lane_reg), imm(l as u64)]),
                        Line::scalar(Alu::SelpF32, "%f_sum", [vreg_op(&format!("%f_rs{}", slot + (l as usize))), vreg_op("%f_sum"), vreg_op("%p_t0")]),
                    ]);
                }
                body.emit_all([
                    Line::scalar(Alu::SetpLtU32, "%p_t0", [vreg_op(lane_reg), imm(chunk as u64)]),
                    Line::guarded("%p_t0", true, Typed::Bra { target: format!("L_{tag}_sk_{out_idx}_{base_s}") }),
                ]);
                emit_store_rowsum_lane(body, out_idx, "%f_sum", dtype, "%r_row", base_s, lane_reg, count_u32);
                body.emit(Line::Label(format!("L_{tag}_sk_{out_idx}_{base_s}")));
                slot += chunk as usize;
                base_s += chunk;
            }
        }
    }
}

fn plan_decoded_row_reduce_program(
    dec: &DecodedRowReduceProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    use crate::codegen::tma::BufferDType;
    let rows = dec.row_outputs.iter().map(|&storage| {
        let dtype = match storage {
            RowOutStorage::Io(dt) => io_to_buffer_dtype(dt),
            RowOutStorage::Fp8E4M3 => BufferDType::F8E4M3Fn,
        };
        (RowOutputKind::Row, dtype)
    });
    let stats = std::iter::repeat_n((RowOutputKind::RowSumScalar, BufferDType::F32),
        dec.stat_outputs.count() + usize::from(dec.fp8_scale_output));
    RowLaunch {
        threads: dec.threads, min_cta: dec.min_cta_per_sm, dtype: dec.legalize_dtype,
        uses_pdl: dec.uses_pdl, smem: dec.total_smem_bytes,
        rows_per_block: if dec.warp_per_row { dec.warps } else { 1 }, eps: dec.runtime_eps, alias_rows: false,
    }.plan(&dec.input_sides, rows.chain(stats), facts)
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
    body: &mut ins::PtxBody,
    tag: &str,
    cfg: RowChunkLoop,
    chunked_scalar: bool,
    mut emit_body: impl FnMut(&mut ins::PtxBody, usize),
) {
    let RowChunkLoop { row_stride, lane_reg, vlen, uses_coff2, uses_coff4 } = cfg;
    let chunk_step = u64::from(row_stride) * u64::from(vlen);
    // Count vectors, not bytes. Even the last increment beyond the
    // largest u32 row fits because each vector has at least two lanes.
    // Widen the index before addressing the scalar remainder.
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_vec_count", [vreg_op("%rd_vlim")]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_vec_count", [vreg_op("%r_vec_count"), imm(vlen.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op(lane_reg)]));
    body.emit(Line::Label(format!("L_{tag}_V")));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_c", [vreg_op("%r_k"), imm(vlen as u64)]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), vreg_op("%r_vec_count")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_S") }));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_c")]));
    if uses_coff2 {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff2", [vreg_op("%r_k"), imm((2 * vlen) as u64)]));
    }
    if uses_coff4 {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff4", [vreg_op("%r_k"), imm((4 * vlen) as u64)]));
    }
    emit_body(body, vlen as usize);
    body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(row_stride as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_V") }));
    body.emit(Line::Label(format!("L_{tag}_S")));
    if chunked_scalar {
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_c"), vreg_op("%rd_cols")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_END") }));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_SK")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), imm(vlen as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_SNEXT") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_c"), vreg_op("%rd_k")]));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_SNEXT") }));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
        emit_body(body, 1);
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_SK") }));
        body.emit(Line::Label(format!("L_{tag}_SNEXT")));
        body.emit(Line::scalar(Alu::AddU64, "%rd_c", [vreg_op("%rd_c"), imm(chunk_step)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_S") }));
    } else {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op(lane_reg)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_vlim"), vreg_op("%rd_k")]));
        body.emit(Line::Label(format!("L_{tag}_SK")));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_END") }));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
        emit_body(body, 1);
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(row_stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_SK") }));
    }
    body.emit(Line::Label(format!("L_{tag}_END")));
}

fn emit_smem_stage_f32_io(body: &mut ins::PtxBody, lanes: usize, store: bool) {
    let col_reg = if lanes == 1 { "%rd_col" } else { "%rd_c" };
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_soff", [vreg_op(col_reg)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_st_base"), vreg_op("%r_soff")]));
    let regs: Vec<_> = (0..lanes).map(|lane| format!("%f_v{lane}")).collect();
    crate::codegen::cute::copy::emit_word_vectors(body, ins::Space::Shared, "%r_saddr", &regs, PtxTy::F32, store);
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

fn aligned_vector_limit(body: &mut impl ins::EmitPtx, vlen: u32) {
    body.emit_all([
        Line::scalar(Alu::AndB64, "%rd_al", [vreg_op("%rd_al"), imm(15)]),
        Line::scalar(Alu::SetpEqU64, "%p_vec", [vreg_op("%rd_al"), imm(0)]),
    ]);
    let vec_shift = vlen.trailing_zeros();
    body.emit_all([
        Line::scalar(Alu::ShrU64, "%rd_vlim", [vreg_op("%rd_cols"), imm(vec_shift as u64)]),
        Line::scalar(Alu::ShlB64, "%rd_vlim", [vreg_op("%rd_vlim"), imm(vec_shift as u64)]),
    ]);
    body.emit(Line::guarded("%p_vec", true, Typed::Scalar { op: Alu::MovU64, dst: "%rd_vlim".into(), srcs: vec![imm(0)] }));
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
    let ex2 = if dec.accurate { Alu::Ex2F32 } else { Alu::Ex2FtzF32 };
    let stage_off = dec.reduce_scratch_bytes;
    let stage_cap_elems = dec.stage_cap_elems;
    let is_fast_ln = matches!(dec.reduce, RowReduceMode::LayerNorm { .. }) && !dec.accurate;
    let is_acc_ln = matches!(dec.reduce, RowReduceMode::LayerNorm { .. }) && dec.accurate;
    let uses_smem = dec.total_smem_bytes > 0;

    let pre_side_regs: Vec<String> = dec.pre_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let pre_side_refs: Vec<&str> = pre_side_regs.iter().map(String::as_str).collect();
    let post_side_regs: Vec<String> = dec.post_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let post_side_refs: Vec<&str> = post_side_regs.iter().map(String::as_str).collect();

    let available = vector_register_budget(dec.threads, facts, dec.row_outputs.len(), 0);
    let pre_vec_entries = preload_entries(&dec.pre_prog, vlen, available);
    let post_vec_entries = dec
        .post_prog
        .as_ref()
        .map_or_else(Vec::new, |p| preload_entries(p, vlen, available));
    let pre_vec_plan = VecSidePlan::from_entries(&dec.pre_prog, &pre_vec_entries);
    let post_vec_plan = dec.post_prog.as_ref().map_or_else(
        || VecSidePlan { anchors: Vec::new(), entries: Vec::new() },
        |p| VecSidePlan::from_entries(p, &post_vec_entries),
    );
    let pre_held = row_held_over(&dec.pre_prog, 0, available, &pre_vec_plan);
    let has_pre_held = pre_held.iter().any(|&h| h);

    let stats_only = dec.post_prog.is_none();
    let aux_out_base = usize::from(!stats_only);
    let pre_aux_outs: Vec<(usize, usize, ReductionIoDType)> = dec
        .aux_sources
        .iter()
        .enumerate()
        .filter(|(_, binding)| !binding.0)
        .map(|(i, &(_, p_idx))| {
            let RowOutStorage::Io(dt) = dec.row_outputs[aux_out_base + i] else {
                unreachable!("pre aux output is non-FP8")
            };
            (aux_out_base + i, usize::from(p_idx), dt)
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

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(384));
    if dec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_side_ptrs(&mut body, dec.input_sides.len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, total_outs);
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }),
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }),
    ]);
    if dec.runtime_eps {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_eps".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_eps".into()), offset: 0 } }));
    }
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]),
        Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]),
        Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]),
    ]);
    if dec.warp_per_row && warps > 1 {
        body.emit_all([
            Line::scalar(Alu::MovU32, "%r_cta", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
            Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_cta"), imm(warps as u64), vreg_op("%r_warp")]),
        ]);
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    }
    body.emit_all([
        Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]),
        Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }),
    ]);
    body.emit_all([
        Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_cols"), imm(0)]),
        Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }),
    ]);
    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_cols", [vreg_op("%r_cols")]),
        Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]),
    ]);

    let mut uses_coff2 = false;
    let mut uses_coff4 = false;
    body.emit(Line::scalar(Alu::MovU64, "%rd_al", [imm(0)]));
    emit_hoist_vec_side_ptrs(
        &mut body,
        VecSideHoist {
            program: &dec.pre_prog,
            side_refs: &pre_side_refs,
            plan: &pre_vec_plan,
            reg_prefix: "%rd_pre_vr",
            row_reg: "%r_row",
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
                row_reg: "%r_row",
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
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_hkor{out_idx}"), [vreg_op(&format!("{OUTPUT_REG}{out_idx}")), vreg_op("%rd_row_el")]));
        } else {
            body.emit_all([
                Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_row_el"), imm(eb as u64)]),
                Line::scalar(Alu::AddU64, &format!("%rd_hkor{out_idx}"), [vreg_op(&format!("{OUTPUT_REG}{out_idx}")), vreg_op("%rd_tmp")]),
            ]);
        }
        emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), req_align);
    }
    aligned_vector_limit(&mut body, vlen);
    if uses_smem {
        body.emit_all([
            Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_row".into())]),
            Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]),
        ]);
    }
    if need_stage {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_staged", [vreg_op("%r_cols"), imm(stage_cap_elems as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_st_base", [vreg_op("%r_smem_base"), imm(stage_off as u64)]));
    }

    let run_prog = |body: &mut ins::PtxBody,
                    program: &Program,
                    sides: &[&str],
                    lanes: &[&str],
                    col_reg: &str,
                    wanted: &dyn Fn(usize) -> bool,
                    preloaded: &[ColumnWindow],
                    elem_idx: u32| {
        run_hook_program_at(body, program, (sides, lanes), ("%r_row", col_reg, dec.accurate), wanted, preloaded, elem_idx)
    };

    if has_pre_held {
        run_prog(&mut body, &dec.pre_prog, &pre_side_refs, &[], "0", &|i| pre_held[i], &[], 0);
    }

    let emit_store_vec_outs = |body: &mut ins::PtxBody, outs: &[(usize, usize, ReductionIoDType)]| {
        for &(out_idx, _, dt) in outs {
            let coff = if dt.element_bytes() == 2 { "%rd_coff2" } else { "%rd_coff4" };
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_hkor{out_idx}")), vreg_op(coff)]));
            emit_vec_store_b32(body, "%rd_ptr", &format!("%r_ho{out_idx}_"), vlen, dt);
        }
    };
    let emit_row_reduce = |body: &mut ins::PtxBody, src: &str, dst: &str, op: ReduceOp, slot_off: u32, tag: &str| {
        if dec.warp_per_row {
            emit_warp_reduce_f32(body, src, dst, op);
        } else {
            emit_block_reduce_f32(body, src, dst, op, warps, slot_off, tag);
        }
    };
    let emit_inv_std = |body: &mut ins::PtxBody, sum_reg: &str, eps_bits: u32| {
        let eps_op = if dec.runtime_eps { vreg_op("%f_eps") } else { ins::Operand::Imm(ins::Imm::F32(eps_bits)) };
        if dec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_msq", [vreg_op(sum_reg), vreg_op("%f_cols")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_msq", [vreg_op("%f_msq"), eps_op]));
            body.emit(Line::scalar(Alu::SqrtF32, "%f_nrm", [vreg_op("%f_msq")]));
            body.emit(Line::scalar(Alu::DivF32, "%f_inv_std", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_nrm")]));
        } else {
            body.emit(Line::scalar(Alu::FmaF32, "%f_msq", [vreg_op(sum_reg), vreg_op("%f_inv_cols"), eps_op]));
            body.emit(Line::scalar(Alu::RsqrtFtzF32, "%f_inv_std", [vreg_op("%f_msq")]));
        }
    };

    let emit_store_scalar_outs = |body: &mut ins::PtxBody, targets: &[(usize, usize, ReductionIoDType)], outs: &[String]| {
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

    let emit_eval_pre = |body: &mut ins::PtxBody, lanes: usize, write_aux: bool, use_held: bool| {
        let wanted_held = |i: usize| !pre_held[i];
        let wanted_all = |_: usize| true;
        let wanted: &dyn Fn(usize) -> bool = if use_held { &wanted_held } else { &wanted_all };
        if lanes == 1 {
            let outs = run_prog(body, &dec.pre_prog, &pre_side_refs, &[], "%r_col", wanted, &[], 0);
            body.emit(Line::scalar(Alu::MovF32, "%f_v0", [vreg_op(&outs[0])]));
            if write_aux {
                emit_store_scalar_outs(body, &pre_aux_outs, &outs);
            }
        } else {
            for e in 0..vlen {
                emit_col_elem_idx(body, e);
                emit_preload_vec_chunk_at_elem(body, &pre_vec_plan, "%rd_pre_vr", e);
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
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{e}"), [vreg_op(&outs[0])]));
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

    let emit_load_staged_or_reload = |body: &mut ins::PtxBody, pass_tag: &str, lanes: usize, use_held: bool| {
        if !need_stage {
            emit_eval_pre(body, lanes, false, use_held);
            return;
        }
        let ltag = if lanes == 1 { "S" } else { "V" };
        body.emit(Line::guarded("%p_staged", true, Typed::Bra { target: format!("L_{pass_tag}_RELOAD_{ltag}") }));
        emit_smem_stage_f32_io(body, lanes, false);
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{pass_tag}_USE_{ltag}") }));
        body.emit(Line::Label(format!("L_{pass_tag}_RELOAD_{ltag}")));
        emit_eval_pre(body, lanes, false, use_held);
        body.emit(Line::Label(format!("L_{pass_tag}_USE_{ltag}")));
    };

    if let Some(sum_arg) = dec.precomputed_sum_arg {
        body.emit(Line::scalar(Alu::CvtF32U32, "%f_cols", [vreg_op("%r_cols")]));
        if dec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_inv_cols", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_cols")]));
        } else {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv_cols", [vreg_op("%f_cols")]));
        }
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_row"), imm(4)]),
            Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%hks{sum_arg}")), vreg_op("%rd_ptr")]),
            Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_red0".into()], addr: ins::Addr::from("%rd_ptr") }),
        ]);
        let RowReduceMode::RmsNorm { eps_bits } = dec.reduce else {
            unreachable!("precomputed_sum_arg requires RmsNorm")
        };
        emit_inv_std(&mut body, "%f_red0", eps_bits);
    } else {
        let init_acc = match dec.reduce {
            RowReduceMode::Max | RowReduceMode::Softmax => f32::NEG_INFINITY,
            _ => 0.0,
        };
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(init_acc.to_bits()))]));
        if is_fast_ln {
            body.emit(Line::scalar(Alu::MovF32, "%f_acc1", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        let emit_reduce_lanes = |body: &mut ins::PtxBody, lanes: usize| {
            for e in 0..lanes {
                match dec.reduce {
                    RowReduceMode::Sum | RowReduceMode::Mean => {
                        body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op(&format!("%f_v{e}"))]));
                    }
                    RowReduceMode::LayerNorm { .. } => {
                        body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op(&format!("%f_v{e}"))]));
                        if is_fast_ln {
                            body.emit(Line::scalar(Alu::FmaF32, "%f_acc1", [vreg_op(&format!("%f_v{e}")), vreg_op(&format!("%f_v{e}")), vreg_op("%f_acc1")]));
                        }
                    }
                    RowReduceMode::Max | RowReduceMode::Softmax => {
                        body.emit(Line::scalar(Alu::MaxF32, "%f_acc", [vreg_op("%f_acc"), vreg_op(&format!("%f_v{e}"))]));
                    }
                    RowReduceMode::RmsNorm { .. } => {
                        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op(&format!("%f_v{e}")), vreg_op(&format!("%f_v{e}")), vreg_op("%f_acc")]));
                    }
                }
            }
        };
        if can_single_reg {
            let max_single_cols = u64::from(row_stride) * u64::from(vlen);
            body.emit(Line::scalar(Alu::SetpLeU64, "%p_single", [vreg_op("%rd_cols"), imm(max_single_cols)]));
            body.emit(Line::scalar(Alu::SetpEqU64, "%p_done", [vreg_op("%rd_vlim"), vreg_op("%rd_cols")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_single", [vreg_op("%p_single"), vreg_op("%p_done")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_single", [vreg_op("%p_single"), vreg_op("%p_vec")]));
            body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_P1_GEN".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_c", [vreg_op(lane_reg), imm(vlen as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU64, "%p_active", [vreg_op("%rd_c"), vreg_op("%rd_vlim")]));
            body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_P1_END".into() }));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_c")]));
            if uses_coff2 {
                body.emit(Line::scalar(Alu::ShlB64, "%rd_coff2", [vreg_op("%rd_c"), imm(1)]));
            }
            if uses_coff4 {
                body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_c"), imm(2)]));
            }
            emit_eval_pre(&mut body, vlen as usize, true, true);
            emit_reduce_lanes(&mut body, vlen as usize);
            body.emit(Line::instruction(Typed::Bra { target: "L_P1_END".into() }));
            body.emit(Line::Label("L_P1_GEN".into()));
        }
        emit_row_reduce_chunks(&mut body, "P1", chunk_cfg, pre_aux_outs.is_empty(), |body, lanes| {
            let ltag = if lanes == 1 { "S" } else { "V" };
            emit_eval_pre(body, lanes, true, true);
            if need_stage {
                body.emit(Line::guarded("%p_staged", true, Typed::Bra { target: format!("L_P1_NOST_{ltag}") }));
                emit_smem_stage_f32_io(body, lanes, true);
                body.emit(Line::Label(format!("L_P1_NOST_{ltag}")));
            }
            emit_reduce_lanes(body, lanes);
        });
        if !dec.warp_per_row && warps == 1 && need_stage {
            body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        }

        let red_op = match dec.reduce {
            RowReduceMode::Max | RowReduceMode::Softmax => ReduceOp::Max,
            _ => ReduceOp::Sum,
        };
        emit_row_reduce(&mut body, "%f_acc", "%f_red0", red_op, 0, "ch_r0");
        body.emit(Line::scalar(Alu::CvtF32U32, "%f_cols", [vreg_op("%r_cols")]));
        if dec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_inv_cols", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_cols")]));
        } else {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv_cols", [vreg_op("%f_cols")]));
        }

        match dec.reduce {
            RowReduceMode::Mean => {
                body.emit(Line::scalar(Alu::MulF32, "%f_red0", [vreg_op("%f_red0"), vreg_op("%f_inv_cols")]));
            }
            RowReduceMode::RmsNorm { eps_bits } => emit_inv_std(&mut body, "%f_red0", eps_bits),
            RowReduceMode::LayerNorm { eps_bits } if is_fast_ln => {
                let slot_b = warps * 4;
                emit_row_reduce(&mut body, "%f_acc1", "%f_var", ReduceOp::Sum, slot_b, "ch_sq");
                let eps_op = if dec.runtime_eps { vreg_op("%f_eps") } else { ins::Operand::Imm(ins::Imm::F32(eps_bits)) };
                body.emit(Line::scalar(Alu::MulF32, "%f_mean", [vreg_op("%f_red0"), vreg_op("%f_inv_cols")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_ex2", [vreg_op("%f_var"), vreg_op("%f_inv_cols")]));
                body.emit(Line::scalar(Alu::NegF32, "%f_neg_m", [vreg_op("%f_mean")]));
                body.emit(Line::scalar(Alu::FmaF32, "%f_var", [vreg_op("%f_neg_m"), vreg_op("%f_mean"), vreg_op("%f_ex2")]));
                body.emit(Line::scalar(Alu::MaxF32, "%f_var", [vreg_op("%f_var"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::scalar(Alu::AddF32, "%f_msq", [vreg_op("%f_var"), eps_op]));
                body.emit(Line::scalar(Alu::RsqrtFtzF32, "%f_inv_std", [vreg_op("%f_msq")]));
            }
            RowReduceMode::LayerNorm { eps_bits } => {
                body.emit(Line::scalar(Alu::DivF32, "%f_mean", [vreg_op("%f_red0"), vreg_op("%f_cols")]));
                body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                if can_single_reg {
                    body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_P1B_GEN".into() }));
                    body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_P1B_END".into() }));
                    for e in 0..vlen {
                        body.emit(Line::scalar(Alu::SubF32, "%f_nrm", [vreg_op(&format!("%f_v{e}")), vreg_op("%f_mean")]));
                        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_nrm"), vreg_op("%f_nrm"), vreg_op("%f_acc")]));
                    }
                    body.emit(Line::instruction(Typed::Bra { target: "L_P1B_END".into() }));
                    body.emit(Line::Label("L_P1B_GEN".into()));
                }
                emit_row_reduce_chunks(&mut body, "P1B", chunk_cfg, true, |body, lanes| {
                    emit_load_staged_or_reload(body, "P1B", lanes, true);
                    for e in 0..lanes {
                        body.emit(Line::scalar(Alu::SubF32, "%f_nrm", [vreg_op(&format!("%f_v{e}")), vreg_op("%f_mean")]));
                        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_nrm"), vreg_op("%f_nrm"), vreg_op("%f_acc")]));
                    }
                });
                emit_row_reduce(&mut body, "%f_acc", "%f_var", ReduceOp::Sum, 0, "ch_v");
                emit_inv_std(&mut body, "%f_var", eps_bits);
            }
            RowReduceMode::Softmax => {
                body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                emit_row_reduce_chunks(&mut body, "P1B", chunk_cfg, true, |body, lanes| {
                    emit_load_staged_or_reload(body, "P1B", lanes, true);
                    for e in 0..lanes {
                        body.emit(Line::scalar(Alu::SubF32, "%f_nrm", [vreg_op(&format!("%f_v{e}")), vreg_op("%f_red0")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_nrm", [vreg_op("%f_nrm"), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
                        body.emit(Line::scalar(ex2, "%f_nrm", [vreg_op("%f_nrm")]));
                        body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_nrm")]));
                    }
                });
                emit_row_reduce(&mut body, "%f_acc", "%f_sum", ReduceOp::Sum, 0, "ch_s");
                if dec.accurate {
                    body.emit(Line::scalar(Alu::DivF32, "%f_inv_std", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sum")]));
                } else {
                    body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv_std", [vreg_op("%f_sum")]));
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
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, pred, [vreg_op(tid), imm(0)]),
            Line::guarded(pred, true, Typed::Bra { target: "L_stat_skip".into() }),
        ]);
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm(4)]));
        let primary_reg = match dec.reduce {
            RowReduceMode::RmsNorm { .. } | RowReduceMode::LayerNorm { .. } => "%f_msq",
            RowReduceMode::Softmax => "%f_sum",
            RowReduceMode::Sum | RowReduceMode::Mean | RowReduceMode::Max => "%f_red0",
        };
        match dec.stat_outputs {
            RowReduceStats::None => unreachable!(),
            RowReduceStats::Primary => {
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{stat_base}")), vreg_op("%rd_tmp")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(primary_reg)], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
            RowReduceStats::MeanAndMsq => {
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{stat_base}")), vreg_op("%rd_tmp")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_mean")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{}", stat_base + 1)), vreg_op("%rd_tmp")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_msq")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
            RowReduceStats::InvStd => {
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{stat_base}")), vreg_op("%rd_tmp")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_inv_std")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
            RowReduceStats::InvStdAndMsq => {
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{stat_base}")), vreg_op("%rd_tmp")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_inv_std")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{}", stat_base + 1)), vreg_op("%rd_tmp")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_msq")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
        }
        body.emit(Line::Label("L_stat_skip".into()));
    }

    // Pass 2: compute normalized/reduced value + run `post_program` + store primary & post-aux
    // (skipped completely when `post_prog.is_none()` for `StatsOnly`).
    if let Some(post_prog) = &dec.post_prog {
        let emit_normed_elem = |body: &mut ins::PtxBody, vreg: &str| {
            if !post_reads_nrm {
                return;
            }
            match dec.reduce {
                RowReduceMode::Sum | RowReduceMode::Max | RowReduceMode::Mean => {
                    body.emit(Line::scalar(Alu::MovF32, "%f_nrm", [vreg_op("%f_red0")]));
                }
                RowReduceMode::RmsNorm { .. } => {
                    body.emit(Line::scalar(Alu::MulF32, "%f_nrm", [vreg_op(vreg), vreg_op("%f_inv_std")]));
                }
                RowReduceMode::LayerNorm { .. } => {
                    body.emit(Line::scalar(Alu::SubF32, "%f_nrm", [vreg_op(vreg), vreg_op("%f_mean")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_nrm", [vreg_op("%f_nrm"), vreg_op("%f_inv_std")]));
                }
                RowReduceMode::Softmax => {
                    body.emit(Line::scalar(Alu::SubF32, "%f_nrm", [vreg_op(vreg), vreg_op("%f_red0")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_nrm", [vreg_op("%f_nrm"), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
                    body.emit(Line::scalar(ex2, "%f_nrm", [vreg_op("%f_nrm")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_nrm", [vreg_op("%f_nrm"), vreg_op("%f_inv_std")]));
                }
            }
        };
        let post_lanes = usize::from(post_prog.lanes());
        let eval_post_elem = |body: &mut ins::PtxBody, vreg: &str, col_reg: &str, preloaded: &[ColumnWindow], e: u32| -> Vec<String> {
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
            body.emit(Line::scalar(Alu::MovF32, "%f_absmax", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            emit_row_reduce_chunks(&mut body, "FP8A", chunk_cfg, false, |body, lanes| {
                if need_pre_in_p2 {
                    emit_load_staged_or_reload(body, "FP8A", lanes, false);
                }
                if lanes == 1 {
                    let vreg = if need_pre_in_p2 { "%f_v0" } else { "%f_red0" };
                    let outs = eval_post_elem(body, vreg, "%r_col", &[], 0);
                    body.emit_all([
                        Line::scalar(Alu::AbsF32, "%f_aval", [vreg_op(&outs[0])]),
                        Line::scalar(Alu::MaxF32, "%f_absmax", [vreg_op("%f_absmax"), vreg_op("%f_aval")]),
                    ]);
                } else {
                    for e in 0..vlen {
                        emit_col_elem_idx(body, e);
                        emit_preload_vec_chunk_at_elem(body, &post_vec_plan, "%rd_post_vr", e);
                        let vreg = if need_pre_in_p2 { format!("%f_v{e}") } else { "%f_red0".to_string() };
                        let outs = eval_post_elem(body, &vreg, "%r_ce", &post_vec_entries, e);
                        body.emit_all([
                            Line::scalar(Alu::AbsF32, "%f_aval", [vreg_op(&outs[0])]),
                            Line::scalar(Alu::MaxF32, "%f_absmax", [vreg_op("%f_absmax"), vreg_op("%f_aval")]),
                        ]);
                    }
                }
            });
            emit_row_reduce(&mut body, "%f_absmax", "%f_row_absmax", ReduceOp::MaxNonNeg, 0, "fp8_max");
            body.emit(Line::scalar(Alu::MaxF32, "%f_row_absmax", [vreg_op("%f_row_absmax"), ins::Operand::Imm(ins::Imm::F32(0x2b8cbccc))]));
            if dec.accurate {
                body.emit(Line::scalar(Alu::DivF32, "%f_scale_val", [vreg_op("%f_row_absmax"), ins::Operand::Imm(ins::Imm::F32(0x43e00000))]));
                body.emit(Line::scalar(Alu::DivF32, "%f_qscale", [ins::Operand::Imm(ins::Imm::F32(0x43e00000)), vreg_op("%f_row_absmax")]));
            } else {
                body.emit(Line::scalar(Alu::MulF32, "%f_scale_val", [vreg_op("%f_row_absmax"), ins::Operand::Imm(ins::Imm::F32(0x3b124925))]));
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_qscale", [vreg_op("%f_scale_val")]));
            }
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]),
                Line::guarded("%p_t0", true, Typed::Bra { target: "L_fp8_scale_skip".into() }),
            ]);
            body.emit_all([
                Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm(4)]),
                Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("{OUTPUT_REG}{scale_out_idx}")), vreg_op("%rd_tmp")]),
                Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_scale_val")], addr: ins::Addr::from("%rd_ptr") }),
            ]);
            body.emit(Line::Label("L_fp8_scale_skip".into()));

            emit_row_reduce_chunks(&mut body, "FP8O", chunk_cfg, false, |body, lanes| {
                if need_pre_in_p2 {
                    emit_load_staged_or_reload(body, "FP8O", lanes, false);
                }
                if lanes == 1 {
                    let vreg = if need_pre_in_p2 { "%f_v0" } else { "%f_red0" };
                    let outs = eval_post_elem(body, vreg, "%r_col", &[], 0);
                    body.emit(Line::scalar(Alu::MulF32, "%f_aval", [vreg_op(&outs[0]), vreg_op("%f_qscale")]));
                    body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_aval"), vreg_op("%f_aval")]));
                    body.emit_all([
                        Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]),
                        Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]),
                    ]);
                    body.emit_all([
                        Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_hkor0"), vreg_op("%rd_col")]),
                        Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ptr") }),
                    ]);
                    emit_store_scalar_outs(body, &post_outs, &outs);
                } else {
                    for e in 0..vlen {
                        emit_col_elem_idx(body, e);
                        emit_preload_vec_chunk_at_elem(body, &post_vec_plan, "%rd_post_vr", e);
                        let vreg = if need_pre_in_p2 { format!("%f_v{e}") } else { "%f_red0".to_string() };
                        let outs = eval_post_elem(body, &vreg, "%r_ce", &post_vec_entries, e);
                        body.emit(Line::scalar(Alu::MulF32, &format!("%f_v{e}"), [vreg_op(&outs[0]), vreg_op("%f_qscale")]));
                        for &(out_idx, p_idx, dt) in &post_outs {
                            emit_pack_hook_out_elem(body, out_idx, dt, e, &outs[p_idx]);
                        }
                    }
                    body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_v1"), vreg_op("%f_v0")]));
                    body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h1", [vreg_op("%f_v3"), vreg_op("%f_v2")]));
                    body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_vp0".into(), srcs: vec!["%h0".into(), "%h1".into()] }));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_hkor0"), vreg_op("%rd_c")]));
                    if vlen == 8 {
                        body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_v5"), vreg_op("%f_v4")]));
                        body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h1", [vreg_op("%f_v7"), vreg_op("%f_v6")]));
                        body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_vp1".into(), srcs: vec!["%h0".into(), "%h1".into()] }));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_vp0"), vreg_op("%b_vp1")], addr: ins::Addr::from("%rd_ptr") }));
                    } else {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_vp0")], addr: ins::Addr::from("%rd_ptr") }));
                    }
                    emit_store_vec_outs(body, &post_outs);
                }
            });
        } else {
            let emit_post_vec = |body: &mut ins::PtxBody| {
                for e in 0..vlen {
                    emit_col_elem_idx(body, e);
                    emit_preload_vec_chunk_at_elem(body, &post_vec_plan, "%rd_post_vr", e);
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
                body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_P2_GEN".into() }));
                body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_P2_END".into() }));
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_c")]));
                if uses_coff2 {
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_coff2", [vreg_op("%rd_c"), imm(1)]));
                }
                if uses_coff4 {
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_c"), imm(2)]));
                }
                emit_post_vec(&mut body);
                body.emit(Line::instruction(Typed::Bra { target: "L_P2_END".into() }));
                body.emit(Line::Label("L_P2_GEN".into()));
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

    emit_row_exit(&mut body, dec.uses_pdl);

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
        "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_k", "%r_vec_count", "%r_ce", "%r_col",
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
    let pack_dts: Vec<(usize, ReductionIoDType, u32)> = dec
        .row_outputs
        .iter()
        .enumerate()
        .filter_map(|(i, &st)| match st {
            RowOutStorage::Io(dt) => Some((i, dt, vlen)),
            RowOutStorage::Fp8E4M3 => None,
        })
        .collect();
    push_pack_out_reg_decls_indexed(&mut reg_decls, &pack_dts, false);

    finish_row(emitter, facts, planned, prog, reg_decls, body)
}

#[derive(Clone, Copy)]
enum PersistentOutDesc {
    Row(Dtype),
    Parted { parts: u16, dtype: Dtype },
    RowSums { count: u16, dtype: Dtype },
    RowSumScalar(Dtype),
    ColPartial { period: u32 },
}

impl PersistentOutDesc {
    const fn dtype(self) -> Dtype {
        match self {
            Self::Row(d) | Self::Parted { dtype: d, .. } | Self::RowSums { dtype: d, .. } | Self::RowSumScalar(d) => d,
            Self::ColPartial { .. } => Dtype::F32,
        }
    }

    const fn row_sum_count(self) -> Option<(u16, Dtype)> {
        match self {
            Self::RowSums { count, dtype } => Some((count, dtype)),
            Self::RowSumScalar(dtype) => Some((1, dtype)),
            Self::Row(_) | Self::Parted { .. } | Self::ColPartial { .. } => None,
        }
    }
}

struct DecodedRowPersistentReduce {
    pass1_prog: Option<Program>,
    pass1_side_args: Vec<usize>,
    pass2_prog: Program,
    pass2_side_args: Vec<usize>,
    sr_pass2_prog: Option<Program>,
    sr_pass2_side_args: Vec<usize>,
    num_row_reds: u8,
    carried_count: u8,
    input_sides: Vec<Side>,
    outputs: Vec<PersistentOutDesc>,
    total_rowsums: usize,
    num_partials: usize,
    partial_period: u32,
    legalize_dtype: ReductionIoDType,
    threads: u32,
    warps: u32,
    min_cta_per_sm: u32,
    reduce_scratch_bytes: u32,
    stage_smem_bytes: u32,
    total_smem_bytes: u32,
    warp_per_row: bool,
    single_reg: bool,
    single_reg_col_align: u32,
    vector_pass2: bool,
    vector_budget: usize,
    vlen: u32,
    row_width_hint: u32,
    accurate: bool,
    uses_pdl: bool,
}

fn decode_row_persistent_reduce_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<DecodedRowPersistentReduce, RowSpecError> {
    let (op_inputs, op_output) = decode_single_elem_op(prog)?;
    let Some(TileOpAttachment::RowPersistentReduce {
        pass1_program,
        pass1_side_views,
        pass2_program,
        pass2_side_views,
        single_reg_pass2_program,
        single_reg_pass2_side_views,
        num_row_reds,
        carried_count,
        outputs: kind_bindings,
        stage_smem_bytes,
        warp_per_row,
        single_reg_eligible,
        single_reg_col_align,
        wpr_multi_elems,
        accurate, uses_pdl, min_cta_per_sm, row_width_hint,
    }) = prog.op_attachment(0)
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    check_row_pdl(*uses_pdl, facts)?;
    if op_inputs.is_empty() || kind_bindings.is_empty() || kind_bindings[0].0 != op_output {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let pass1_prog = if *num_row_reds > 0 {
        let p = parse_and_validate_row_hook(pass1_program, 2, facts)?;
        let need_outs = usize::from(*num_row_reds) + usize::from(*carried_count);
        if p.outputs().len() != need_outs || p.outputs().iter().any(|o| o.dtype != Dtype::F32) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        Some(p)
    } else {
        if !pass1_program.trim().is_empty() || *carried_count != 0 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        None
    };
    let pass2_lanes = (*num_row_reds).max(2).checked_add(2).ok_or(RowSpecError::InvalidChainConfig)?;
    let pass2_prog = parse_and_validate_row_hook(pass2_program, pass2_lanes, facts)?;
    let sr_pass2_prog = if single_reg_pass2_program.trim().is_empty() {
        None
    } else {
        let lanes = pass2_lanes
            .checked_add(*carried_count)
            .ok_or(RowSpecError::InvalidChainConfig)?;
        Some(parse_and_validate_row_hook(single_reg_pass2_program, lanes, facts)?)
    };
    if pass1_side_views.len() != pass1_prog.as_ref().map_or(0, |p| p.sides().len())
        || pass2_side_views.len() != pass2_prog.sides().len()
        || single_reg_pass2_side_views.len() != sr_pass2_prog.as_ref().map_or(0, |p| p.sides().len())
        || count_gmem_views(prog) != op_inputs.len() + kind_bindings.len()
    {
        return Err(RowSpecError::InvalidChainConfig);
    }

    let mut seen_views = std::collections::BTreeSet::new();
    let input_views = collect_unique_gmem_input_views(prog, op_inputs, &mut seen_views)?;
    let mut bound_sides: Vec<Option<Side>> = vec![None; op_inputs.len()];
    let mut map_sides = |ids: &[u32], p: &Program| map_row_sides(op_inputs, &input_views, &mut bound_sides, ids, p);
    let pass1_side_args = match &pass1_prog {
        Some(p) => map_sides(pass1_side_views, p)?,
        None => Vec::new(),
    };
    let pass2_side_args = map_sides(pass2_side_views, &pass2_prog)?;
    let sr_pass2_side_args = match &sr_pass2_prog {
        Some(p) => map_sides(single_reg_pass2_side_views, p)?,
        None => Vec::new(),
    };
    let input_sides = finalize_bound_input_sides(bound_sides, &input_views)?;

    let mut outputs = Vec::with_capacity(kind_bindings.len());
    let mut offset = 0usize;
    let mut total_rowsums = 0usize;
    let mut num_partials = 0usize;
    let mut partial_period = 1u32;
    for &(out_vid, kind) in kind_bindings {
        if !seen_views.insert(out_vid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let (count, dt) = checked_output(prog, out_vid, kind, offset, &pass2_prog, sr_pass2_prog.as_ref())?;
        match kind {
            RowOutputKind::Row => outputs.push(PersistentOutDesc::Row(dt)),
            RowOutputKind::Parted { parts } => outputs.push(PersistentOutDesc::Parted { parts, dtype: dt }),
            RowOutputKind::RowSums { count } => {
                if dt.kind() != Kind::F32 {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                total_rowsums += usize::from(count);
                outputs.push(PersistentOutDesc::RowSums { count, dtype: dt });
            }
            RowOutputKind::RowSumScalar => {
                if dt.kind() != Kind::F32 {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                total_rowsums += 1;
                outputs.push(PersistentOutDesc::RowSumScalar(dt));
            }
            RowOutputKind::ColPartial { period } => {
                if dt != Dtype::F32 || period == 0 {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                if num_partials == 0 {
                    partial_period = period;
                }
                num_partials += 1;
                outputs.push(PersistentOutDesc::ColPartial { period });
            }
        }
        offset += count;
    }
    if offset != pass2_prog.outputs().len()
        || sr_pass2_prog.as_ref().is_some_and(|sr| sr.outputs().len() != offset)
    {
        return Err(RowSpecError::InvalidChainConfig);
    }

    let threads = prog.schedule.block[0];
    if threads == 0 || !threads.is_multiple_of(32) || threads > facts.max_threads_per_block {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let warps = threads / 32;
    use crate::codegen::rows::hooked::{persistent_reduce_scratch, warp_partial_bytes, warp_row_elements};
    let mut pack_slots_count = 0usize;
    let mut all_row_outs_io = true;
    let mut min_col_bytes = 4u32;
    let mut note_prog_bytes = |p: &Program| {
        for s in p.sides() {
            if matches!(s.index.col, Axis::Block(1) | Axis::Part { .. } | Axis::Parts(_))
                && matches!(s.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
            {
                min_col_bytes = min_col_bytes.min(s.dtype.bytes());
            }
        }
    };
    if let Some(p1) = &pass1_prog {
        note_prog_bytes(p1);
    }
    note_prog_bytes(&pass2_prog);
    for &out in &outputs {
        match out {
            PersistentOutDesc::Row(d) => {
                pack_slots_count += 1;
                if let Some(io) = hook_out_io_dtype(d) {
                    min_col_bytes = min_col_bytes.min(io.element_bytes());
                } else {
                    all_row_outs_io = false;
                }
            }
            PersistentOutDesc::Parted { parts, dtype } => {
                pack_slots_count += usize::from(parts);
                if let Some(io) = hook_out_io_dtype(dtype) {
                    min_col_bytes = min_col_bytes.min(io.element_bytes());
                } else {
                    all_row_outs_io = false;
                }
            }
            PersistentOutDesc::RowSums { .. }
            | PersistentOutDesc::RowSumScalar(_)
            | PersistentOutDesc::ColPartial { .. } => {}
        }
    }
    let available = vector_register_budget(threads, facts, pack_slots_count, total_rowsums);
    let single_reg = *single_reg_eligible && sr_pass2_prog.is_some() && all_row_outs_io;
    let lane_pack = warp_row_elements(*row_width_hint);
    let multi = *wpr_multi_elems != 0;
    if multi {
        if !*warp_per_row || !single_reg || warps == 1 || num_partials == 0
            || lane_pack != Some(u32::from(*wpr_multi_elems))
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if u64::from(*stage_smem_bytes) < warp_partial_bytes(warps, *row_width_hint, num_partials as u32) {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
    }
    let warp_per_row = multi || (*warp_per_row && warps == 1 && single_reg && lane_pack.is_some());
    let vlen = if let Some(width) = lane_pack.filter(|_| warp_per_row) {
        width
    } else if available == 0 {
        1
    } else {
        16 / min_col_bytes.max(2)
    };
    let reduce_scratch_bytes = persistent_reduce_scratch(
        warps, warp_per_row, *num_row_reds > 0 || total_rowsums > 0, *stage_smem_bytes,
    );
    let total_smem_bytes = reduce_scratch_bytes
        .checked_add(*stage_smem_bytes)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    if total_smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    check_row_scratch_view(prog, total_smem_bytes)?;
    check_param_budget(op_inputs.len() + outputs.len() + 2)?;
    let min_cta_per_sm = validate_row_min_cta(threads, total_smem_bytes, *min_cta_per_sm, facts)?;

    let any_bf16 = input_sides.iter().any(|s| matches!(s.dtype, Dtype::Bf16))
        || outputs.iter().any(|o| matches!(o.dtype(), Dtype::Bf16));
    let legalize_dtype = if any_bf16 { ReductionIoDType::Bf16 } else { ReductionIoDType::F32 };

    Ok(DecodedRowPersistentReduce {
        pass1_prog,
        pass1_side_args,
        pass2_prog,
        pass2_side_args,
        sr_pass2_prog,
        sr_pass2_side_args,
        num_row_reds: *num_row_reds,
        carried_count: *carried_count,
        input_sides,
        outputs,
        total_rowsums,
        num_partials,
        partial_period,
        legalize_dtype,
        threads,
        warps,
        min_cta_per_sm,
        reduce_scratch_bytes,
        stage_smem_bytes: *stage_smem_bytes,
        total_smem_bytes,
        warp_per_row,
        single_reg,
        single_reg_col_align: (*single_reg_col_align).max(vlen),
        vector_pass2: vlen > 1 && all_row_outs_io,
        vector_budget: available,
        vlen,
        row_width_hint: *row_width_hint,
        accurate: *accurate,
        uses_pdl: *uses_pdl,
    })
}

fn plan_decoded_row_persistent_reduce(
    dec: &DecodedRowPersistentReduce,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let outputs = dec.outputs.iter().map(|&out| {
        let kind = match out {
            PersistentOutDesc::Row(_) => RowOutputKind::Row,
            PersistentOutDesc::RowSumScalar(_) => RowOutputKind::RowSumScalar,
            PersistentOutDesc::RowSums { count, .. } => RowOutputKind::RowSums { count },
            PersistentOutDesc::Parted { parts, .. } => RowOutputKind::Parted { parts },
            PersistentOutDesc::ColPartial { period } => RowOutputKind::ColPartial { period },
        };
        (kind, buffer_dtype(out.dtype()))
    });
    RowLaunch {
        threads: dec.threads, min_cta: dec.min_cta_per_sm, dtype: dec.legalize_dtype,
        uses_pdl: dec.uses_pdl, smem: dec.total_smem_bytes, rows_per_block: 1, eps: false, alias_rows: false,
    }.plan(&dec.input_sides, outputs, facts)
}

/// Plans a `TileOpAttachment::RowPersistentReduce` without emitting PTX or auditing.
pub(crate) fn plan_tiled_row_persistent_reduce_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let dec = decode_row_persistent_reduce_program(prog, facts)?;
    plan_decoded_row_persistent_reduce(&dec, facts)
}



/// Returns which nodes of `prog` are reachable from outputs `0..out_limit`.
fn nodes_needed_for_outputs(prog: &Program, out_limit: usize) -> Vec<bool> {
    let mut need = vec![false; prog.nodes().len()];
    let mut stack: Vec<usize> = prog
        .outputs()
        .iter()
        .take(out_limit)
        .map(|o| o.value.index())
        .collect();
    while let Some(idx) = stack.pop() {
        if need[idx] {
            continue;
        }
        need[idx] = true;
        for op in operands(&prog.nodes()[idx]) {
            if !need[op.index()] {
                stack.push(op.index());
            }
        }
    }
    need
}

/// Verifies `prog` (`RowPersistentReduce`) against `rime-schedule` contracts and emits ONE
/// certified, vectorized persistent multi-pass `[R, C]` PTX `GeneratedKernel`.
pub(crate) fn emit_tiled_row_persistent_reduce_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let active = verify_tiled_row_program(prog, facts)?;
    emit_verified_row_persistent_reduce_kernel(active.as_ref(), emitter, facts)
}

fn scalar_tail(body: &mut impl ins::EmitPtx, label: &str) {
    body.emit_all([
        Line::Label(label.to_owned()),
        Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
        Line::guarded("%p_done", false, Typed::Bra { target: "L_exit".into() }),
        Line::scalar(Alu::CvtU32U64, "%r_soff", [vreg_op("%rd_col")]),
        Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]),
        Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_col"), imm(2)]),
    ]);
}

fn emit_verified_row_persistent_reduce_kernel(
    prog: &TiledProgram,
    emitter: Emitter,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let dec = decode_row_persistent_reduce_program(prog, facts)?;
    let planned = plan_decoded_row_persistent_reduce(&dec, facts)?;
    let threads = dec.threads;
    let warps = dec.warps;
    let wpr_multi = dec.warp_per_row && warps > 1;
    let warp_reduce_only = wpr_multi || warps == 1;
    let row_stride = if wpr_multi { 32 } else { threads };
    let lane_reg = if wpr_multi { "%r_lane" } else { "%r_tid" };
    let vlen = dec.vlen;
    let available = dec.vector_budget;
    let has_parted_gt1 = dec.outputs.iter().any(|o| matches!(o, PersistentOutDesc::Parted { parts, .. } if *parts > 1));
    let can_vec_p1 = vlen > 1;
    let can_vec_p2 = dec.vector_pass2;
    let use_single_reg = dec.single_reg;
    let uses_smem = dec.total_smem_bytes > 0;
    let stage_off = dec.reduce_scratch_bytes;
    let stage_cap = dec.stage_smem_bytes;
    let bwd_sync = || Line::instruction(if warps > 1 {
        Typed::BarSync { id: 0, threads: None, aligned: true }
    } else {
        Typed::BarWarpSync { mask: imm(u32::MAX.into()) }
    });

    let mut cta_hoist_args = Vec::new();
    let mut cta_slots = ColumnSlots::default();
    if use_single_reg && vlen > 1 {
        for (arg_idx, &side) in dec.input_sides.iter().enumerate() {
            let row_inv = side.index.row == Axis::Broadcast
                || matches!(
                    side.index.row,
                    Axis::Periodic(p) if dec.num_partials == 0 || dec.partial_period.is_multiple_of(u32::from(p))
                );
            if row_inv && side.index.col == Axis::Block(1) && ColumnWindow::eligible(side.dtype, vlen) {
                let window = cta_slots.reserve((arg_idx as u8, 0), side.dtype, vlen);
                cta_hoist_args.push((arg_idx, side, window));
            }
        }
    }

    let split_cta_hoisted = |hprog: &Program, side_args: &[usize]| -> (Vec<ColumnWindow>, Vec<ColumnWindow>) {
        let mut per_row = Vec::new();
        let mut slots = cta_slots;
        let all = preload_entries(hprog, vlen, available).into_iter().map(|w| {
            let arg = side_args[usize::from(w.entry.0)];
            if w.entry.1 == 0
                && let Some(&(_, _, mut held)) = cta_hoist_args.iter().find(|&&(a, _, _)| a == arg)
            {
                held.entry = w.entry;
                held
            } else {
                let window = slots.reserve(w.entry, w.dtype, w.chunk());
                per_row.push(window);
                window
            }
        }).collect();
        (per_row, all)
    };

    let p1_side_regs: Vec<String> = dec.pass1_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let p1_side_refs: Vec<&str> = p1_side_regs.iter().map(String::as_str).collect();
    let p2_side_regs: Vec<String> = dec.pass2_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let p2_side_refs: Vec<&str> = p2_side_regs.iter().map(String::as_str).collect();
    let sr_side_regs: Vec<String> = dec.sr_pass2_side_args.iter().map(|i| format!("%hks{i}")).collect();
    let sr_side_refs: Vec<&str> = sr_side_regs.iter().map(String::as_str).collect();

    let p1_vec_entries_gen = dec.pass1_prog.as_ref().map_or_else(Vec::new, |p| {
        if can_vec_p1 {
            preload_entries(p, vlen, available)
        } else {
            Vec::new()
        }
    });
    let p2_vec_entries_gen = if can_vec_p2 {
        preload_entries(&dec.pass2_prog, vlen, available)
    } else {
        Vec::new()
    };
    let (p1_sr_per_row, p1_sr_all_pre) = dec.pass1_prog.as_ref().map_or_else(
        || (Vec::new(), Vec::new()),
        |p| split_cta_hoisted(p, &dec.pass1_side_args),
    );
    let (sr_p2_per_row, sr_p2_all_pre) = dec.sr_pass2_prog.as_ref().map_or_else(
        || (Vec::new(), Vec::new()),
        |p| split_cta_hoisted(p, &dec.sr_pass2_side_args),
    );

    let p1_vec_plan_gen = dec.pass1_prog.as_ref().map_or_else(
        || VecSidePlan { anchors: Vec::new(), entries: Vec::new() },
        |p| VecSidePlan::from_entries(p, &p1_vec_entries_gen),
    );
    let p2_vec_plan_gen = VecSidePlan::from_entries(&dec.pass2_prog, &p2_vec_entries_gen);
    let p1_sr_plan = dec.pass1_prog.as_ref().map_or_else(
        || VecSidePlan { anchors: Vec::new(), entries: Vec::new() },
        |p| VecSidePlan::from_entries(p, &p1_sr_per_row),
    );
    let sr_p2_plan = dec.sr_pass2_prog.as_ref().map_or_else(
        || VecSidePlan { anchors: Vec::new(), entries: Vec::new() },
        |p| VecSidePlan::from_entries(p, &sr_p2_per_row),
    );

    let p1_held = dec.pass1_prog.as_ref().map_or_else(Vec::new, |p| row_held_over(p, 0b11, available, &p1_vec_plan_gen));
    let p1_red_needed = dec
        .pass1_prog
        .as_ref()
        .map_or_else(Vec::new, |p| nodes_needed_for_outputs(p, usize::from(dec.num_row_reds)));
    let sums = usize::from(dec.num_row_reds);
    let p2_slot_count = usize::from(dec.pass2_prog.lanes()) - 2;
    let mut common_lanes: Vec<_> = (0..p2_slot_count).map(|i| format!("%f_sum{i}")).collect();
    common_lanes.extend(["%f_cols".into(), "%f_inv_cols".into()]);
    let p2_lanes: Vec<_> = common_lanes.iter().map(String::as_str).collect();
    let p2_invariants = 1u64.checked_shl(u32::from(dec.pass2_prog.lanes())).unwrap_or(0).wrapping_sub(1);
    let p2_held = row_held_over(&dec.pass2_prog, p2_invariants, available, &p2_vec_plan_gen);
    // Passes project different sets of side inputs, so identify a held
    // scalar by its bound argument, never its local side or node number.
    let shared_scalar = |program: &Program, args: &[usize], i: usize| {
        let Node::Side(id) = program.nodes()[i] else { return None };
        let arg = args[usize::from(id)];
        let side = program.sides()[usize::from(id)];
        if side.dtype.kind() != Kind::F32 || side.index.col != Axis::Broadcast {
            return None;
        }
        let reg = crate::codegen::hooks::emit::register(program, crate::codegen::hooks::Value(i as u16));
        Some((arg, reg))
    };
    let mut saved = Vec::new();
    let sr_p2_held = dec
        .sr_pass2_prog
        .as_ref()
        .map_or_else(Vec::new, |p| row_held_over(p, p2_invariants, available, &sr_p2_plan));

    #[derive(Clone, Copy)]
    struct PackSlotInfo {
        out_idx: usize,
        part: u16,
        dt: ReductionIoDType,
        drain_elems: u32,
    }
    #[derive(Clone, Copy)]
    enum OutSlotDest {
        Packed { slot: usize, dt: ReductionIoDType, drain_elems: u32 },
        ScalarOut { out_idx: usize, part: Option<(u32, u32)>, dt: Dtype },
        RowSum(usize),
        ColPartial(usize),
    }
    let mut pack_slots: Vec<PackSlotInfo> = Vec::new();
    let mut out_dests: Vec<OutSlotDest> = Vec::new();
    let mut partial_out_indices: Vec<usize> = Vec::new();
    let mut row_out_indices: Vec<(usize, u32, u32)> = Vec::new();
    let mut rs_cursor = 0usize;
    for (out_idx, &out) in dec.outputs.iter().enumerate() {
        match out {
            PersistentOutDesc::Row(d) => {
                if can_vec_p2 && let Some(dt) = hook_out_io_dtype(d) {
                    let eb = dt.element_bytes();
                    let drain_elems = (16 / eb).min(vlen);
                    let slot = pack_slots.len();
                    pack_slots.push(PackSlotInfo { out_idx, part: 0, dt, drain_elems });
                    out_dests.push(OutSlotDest::Packed { slot, dt, drain_elems });
                    row_out_indices.push((out_idx, eb, eb));
                } else {
                    out_dests.push(OutSlotDest::ScalarOut { out_idx, part: None, dt: d });
                }
            }
            PersistentOutDesc::Parted { parts, dtype } => {
                if can_vec_p2 && let Some(dt) = hook_out_io_dtype(dtype) {
                    let eb = dt.element_bytes();
                    let drain_elems = (16 / eb).min(vlen);
                    for p in 0..parts {
                        let slot = pack_slots.len();
                        pack_slots.push(PackSlotInfo { out_idx, part: p, dt, drain_elems });
                        out_dests.push(OutSlotDest::Packed { slot, dt, drain_elems });
                    }
                    row_out_indices.push((out_idx, u32::from(parts) * eb, eb));
                } else {
                    for p in 0..u32::from(parts) {
                        out_dests.push(OutSlotDest::ScalarOut {
                            out_idx,
                            part: Some((p, u32::from(parts))),
                            dt: dtype,
                        });
                    }
                }
            }
            PersistentOutDesc::RowSums { count, .. } => {
                for _ in 0..count {
                    out_dests.push(OutSlotDest::RowSum(rs_cursor));
                    rs_cursor += 1;
                }
            }
            PersistentOutDesc::RowSumScalar(_) => {
                out_dests.push(OutSlotDest::RowSum(rs_cursor));
                rs_cursor += 1;
            }
            PersistentOutDesc::ColPartial { .. } => {
                let p_idx = partial_out_indices.len();
                partial_out_indices.push(out_idx);
                out_dests.push(OutSlotDest::ColPartial(p_idx));
            }
        }
    }

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(512));
    if dec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_side_ptrs(&mut body, dec.input_sides.len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, dec.outputs.len());
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }),
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }),
    ]);
    body.emit_all([
        Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_cols"), imm(0)]),
        Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }),
    ]);
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_cta", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
        Line::scalar(Alu::MovU32, "%r_ncta", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::X))]),
    ]);
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]),
        Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]),
        Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]),
    ]);
    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_rows", [vreg_op("%r_rows")]),
        Line::scalar(Alu::CvtU64U32, "%rd_cols", [vreg_op("%r_cols")]),
    ]);
    body.emit(Line::scalar(Alu::CvtF32U32, "%f_cols", [vreg_op("%r_cols")]));
    if dec.accurate {
        body.emit(Line::scalar(Alu::DivF32, "%f_inv_cols", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_cols")]));
    } else {
        body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv_cols", [vreg_op("%f_cols")]));
    }
    if uses_smem {
        body.emit_all([
            Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_row".into())]),
            Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]),
        ]);
        body.emit(Line::scalar(Alu::AddU32, "%r_stage_base", [vreg_op("%r_smem_base"), imm(stage_off as u64)]));
    }

    let mut uses_coff2 = false;
    let mut uses_coff4 = false;
    if dec.num_partials > 0 {
        uses_coff4 = true;
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_cta"), vreg_op("%r_cols")]),
            Line::scalar(Alu::ShlB64, "%rd_tmp", [vreg_op("%rd_tmp"), imm(2)]),
        ]);
        for (p_idx, &out_idx) in partial_out_indices.iter().enumerate() {
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_cp_row{p_idx}"), [vreg_op(&format!("{OUTPUT_REG}{out_idx}")), vreg_op("%rd_tmp")]));
        }
        if wpr_multi {
            let fast_cols = dec.row_width_hint;
            let warp_bytes = fast_cols * 4;
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_smem", [vreg_op("%r_cols"), imm(fast_cols as u64)]));
            for p_idx in 0..dec.num_partials {
                let p_off = (p_idx as u32) * warps * warp_bytes;
                body.emit(Line::scalar(Alu::AddU32, &format!("%r_cp_sbase{p_idx}"), [vreg_op("%r_stage_base"), imm(p_off as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, &format!("%r_cp_wbase{p_idx}"), [vreg_op("%r_warp"), imm(warp_bytes as u64), vreg_op(&format!("%r_cp_sbase{p_idx}"))]));
            }
        } else if stage_cap > 0 {
            let max_staged_cols = stage_cap / ((dec.num_partials as u32) * 4);
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_smem", [vreg_op("%r_cols"), imm(max_staged_cols as u64)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_cols"), imm(2)]));
            for p_idx in 0..dec.num_partials {
                if p_idx == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_cp_sbase0", [vreg_op("%r_stage_base")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, &format!("%r_cp_sbase{p_idx}"), [vreg_op(&format!("%r_cp_sbase{}", p_idx - 1)), vreg_op("%r_soff")]));
                }
            }
        } else {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_smem", [vreg_op("%r_cols"), imm(0)]));
        }
    }

    if dec.num_partials > 0 && !wpr_multi {
        // A CTA that owns exactly one row has nothing to accumulate.
        // Idle CTAs still publish zero partials, including the last wave.
        body.emit_all([
            Line::scalar(Alu::SetpLtU32, "%p_direct", [vreg_op("%r_cta"), vreg_op("%r_rows")]),
            Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_rows"), vreg_op("%r_cta")]),
            Line::scalar(Alu::SetpLeU32, "%p_done", [vreg_op("%r_tmp"), vreg_op("%r_ncta")]),
            Line::scalar(Alu::AndPred, "%p_direct", [vreg_op("%p_direct"), vreg_op("%p_done")]),
            Line::scalar(Alu::NotPred, "%p_done", [vreg_op("%p_direct")]),
            Line::scalar(Alu::AndPred, "%p_smem", [vreg_op("%p_smem"), vreg_op("%p_done")]),
        ]);
    }
    let run_prog = |body: &mut ins::PtxBody,
                    program: &Program,
                    sides: &[&str],
                    lanes: &[&str],
                    row_reg: &str,
                    col_reg: &str,
                    wanted: &dyn Fn(usize) -> bool,
                    preloaded: &[ColumnWindow],
                    elem_idx: u32| {
        run_hook_program_at(body, program, (sides, lanes), (row_reg, col_reg, dec.accurate), wanted, preloaded, elem_idx)
    };

    if use_single_reg {
        body.emit(Line::scalar(Alu::MovU64, "%rd_al", [imm(0)]));
        for (arg_idx, &side) in dec.input_sides.iter().enumerate() {
            if matches!(side.index.col, Axis::Block(1) | Axis::Part { .. } | Axis::Parts(_)) {
                let eb = side.dtype.bytes();
                let req = (vlen * eb).min(16);
                if req > 1 {
                    emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%hks{arg_idx}"), req);
                    if side.index.row != Axis::Broadcast {
                        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_cols"), imm(eb as u64)]));
                        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_tmp", req);
                    }
                }
            }
        }
        for &(out_idx, _, eb) in &row_out_indices {
            let req = (vlen * eb).min(16);
            if req > 1 {
                emit_or_aligned_ptr(&mut body, "%rd_al", &format!("{OUTPUT_REG}{out_idx}"), req);
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_cols"), imm(eb as u64)]));
                emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_tmp", req);
            }
        }
        for p_idx in 0..dec.num_partials {
            let req = (vlen * 4).min(16);
            if req > 1 {
                emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_cp_row{p_idx}"), req);
            }
        }
        body.emit_all([
            Line::scalar(Alu::AndB64, "%rd_al", [vreg_op("%rd_al"), imm(15)]),
            Line::scalar(Alu::SetpEqU64, "%p_single", [vreg_op("%rd_al"), imm(0)]),
        ]);
        if dec.warp_per_row {
            let fast_cols = dec.row_width_hint;
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_cols"), imm(fast_cols as u64)]),
                Line::scalar(Alu::AndPred, "%p_single", [vreg_op("%p_single"), vreg_op("%p_done")]),
            ]);
        } else {
            let max_single = u64::from(threads) * u64::from(vlen);
            body.emit_all([
                Line::scalar(Alu::SetpLeU64, "%p_done", [vreg_op("%rd_cols"), imm(max_single)]),
                Line::scalar(Alu::AndPred, "%p_single", [vreg_op("%p_single"), vreg_op("%p_done")]),
            ]);
            let align_mask = dec.single_reg_col_align - 1;
            body.emit_all([
                Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cols"), imm(align_mask as u64)]),
                Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_tmp"), imm(0)]),
                Line::scalar(Alu::AndPred, "%p_single", [vreg_op("%p_single"), vreg_op("%p_done")]),
            ]);
        }
        body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_init_general".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sr_c", [vreg_op(lane_reg), imm(vlen as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU64, "%p_active", [vreg_op("%rd_sr_c"), vreg_op("%rd_cols")]));
        if !cta_hoist_args.is_empty() {
            body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_sr_hoist_skip".into() }));
            for &(arg_idx, side, window) in &cta_hoist_args {
                let eb = side.dtype.bytes();
                let mut ptr_reg = format!("%hks{arg_idx}");
                if let Axis::Periodic(period) = side.index.row {
                    if period.is_power_of_two() {
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cta"), imm((period - 1) as u64)]));
                    } else {
                        body.emit(Line::scalar(Alu::RemU32, "%r_tmp", [vreg_op("%r_cta"), imm(period as u64)]));
                    }
                    body.emit_all([
                        Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_tmp"), vreg_op("%r_cols")]),
                        Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), imm(eb as u64)]),
                        Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%hks{arg_idx}")), vreg_op("%rd_tmp")]),
                    ]);
                    ptr_reg = "%rd_ptr".into();
                }
                body.emit_all([
                    Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_sr_c"), imm(eb as u64)]),
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&ptr_reg), vreg_op("%rd_tmp")]),
                ]);
                window.load_aligned(&mut body, "%rd_ptr", 0);
            }
            body.emit(Line::Label("L_sr_hoist_skip".into()));
        }
        for p_idx in 0..dec.num_partials {
            for e in 0..vlen {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_cp{p_idx}_{e}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_init_done".into() }));
        body.emit(Line::Label("L_init_general".into()));
    }

    if dec.num_partials > 0 {
        body.emit(Line::scalar(Alu::MovF32, "%f_zero", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        if wpr_multi {
            body.emit(Line::guarded("%p_smem", true, Typed::Bra { target: "L_z_wpr_gmem".into() }));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op("%r_lane")]));
            body.emit_all([
                Line::Label("L_z_wpr_s".into()),
                Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
                Line::guarded("%p_done", false, Typed::Bra { target: "L_init_done".into() }),
            ]);
            body.emit_all([
                Line::scalar(Alu::CvtU32U64, "%r_soff", [vreg_op("%rd_col")]),
                Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]),
            ]);
            for p_idx in 0..dec.num_partials {
                body.emit_all([
                    Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_wbase{p_idx}")), vreg_op("%r_soff")]),
                    Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_zero")], addr: ins::Addr::from("%r_saddr") }),
                ]);
            }
            body.emit_all([
                Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(32)]),
                Line::instruction(Typed::Bra { target: "L_z_wpr_s".into() }),
            ]);
            body.emit(Line::Label("L_z_wpr_gmem".into()));
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]),
                Line::guarded("%p_w0", true, Typed::Bra { target: "L_init_done".into() }),
            ]);
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op("%r_lane")]));
            body.emit_all([
                Line::Label("L_z_wpr_g".into()),
                Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
                Line::guarded("%p_done", false, Typed::Bra { target: "L_init_done".into() }),
            ]);
            body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_col"), imm(2)]));
            for p_idx in 0..dec.num_partials {
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_zero")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
            body.emit_all([
                Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(32)]),
                Line::instruction(Typed::Bra { target: "L_z_wpr_g".into() }),
            ]);
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op("%r_tid")]));
            body.emit(Line::guarded("%p_direct", false, Typed::Bra { target: "L_z_gen_end".into() }));
            body.emit_all([
                Line::Label("L_z_gen".into()),
                Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
                Line::guarded("%p_done", false, Typed::Bra { target: "L_z_gen_end".into() }),
            ]);
            if stage_cap > 0 {
                body.emit(Line::guarded("%p_smem", true, Typed::Bra { target: "L_z_gen_g".into() }));
                body.emit_all([
                    Line::scalar(Alu::CvtU32U64, "%r_soff", [vreg_op("%rd_col")]),
                    Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]),
                ]);
                for p_idx in 0..dec.num_partials {
                    body.emit_all([
                        Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_sbase{p_idx}")), vreg_op("%r_soff")]),
                        Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_zero")], addr: ins::Addr::from("%r_saddr") }),
                    ]);
                }
                body.emit_all([
                    Line::instruction(Typed::Bra { target: "L_z_gen_n".into() }),
                    Line::Label("L_z_gen_g".into()),
                ]);
            }
            body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_col"), imm(2)]));
            for p_idx in 0..dec.num_partials {
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_zero")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
            body.emit_all([
                Line::Label("L_z_gen_n".into()),
                Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(threads as u64)]),
                Line::instruction(Typed::Bra { target: "L_z_gen".into() }),
                Line::Label("L_z_gen_end".into()),
            ]);
        }
    }
    if use_single_reg || (dec.num_partials > 0 && wpr_multi) {
        body.emit(Line::Label("L_init_done".into()));
    }
    if dec.num_partials > 0 && !wpr_multi {
        body.emit(bwd_sync());
    }

    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_row", [vreg_op("%r_cta")]),
        Line::scalar(Alu::CvtU64U32, "%rd_row_step", [vreg_op("%r_ncta")]),
    ]);
    if wpr_multi {
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_warp"), vreg_op("%r_ncta")]),
            Line::scalar(Alu::AddU64, "%rd_row", [vreg_op("%rd_row"), vreg_op("%rd_tmp")]),
        ]);
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_step", [vreg_op("%r_ncta"), imm(warps as u64)]));
        body.emit(Line::guarded("%p_smem", false, Typed::Bra { target: "L_row_loop".into() }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]));
        body.emit_all([
            Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_cta")]),
            Line::scalar(Alu::SelpB64, "%rd_row", [vreg_op("%rd_tmp"), vreg_op("%rd_rows"), vreg_op("%p_w0")]),
        ]);
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_row_step", [vreg_op("%r_ncta")]));
    }

    for plan in [&p1_vec_plan_gen, &p2_vec_plan_gen, &p1_sr_plan, &sr_p2_plan] {
        for ep in &plan.entries {
            if ep.window.dtype.bytes() == 2 {
                uses_coff2 = true;
            } else {
                uses_coff4 = true;
            }
        }
    }
    for &(_, _, eb) in &row_out_indices {
        if eb == 2 {
            uses_coff2 = true;
        } else {
            uses_coff4 = true;
        }
    }

    let chunk_cfg = RowChunkLoop { row_stride, lane_reg, vlen, uses_coff2, uses_coff4 };

    let single_row = |body: &mut ins::PtxBody, program: &Program, side_refs: &[&str], plan: &VecSidePlan, reg_prefix: &str| {
        if vlen > 1 {
            let (mut c2, mut c4) = (false, false);
            emit_hoist_vec_side_ptrs(body, VecSideHoist {
                program, side_refs, plan, reg_prefix, row_reg: "%r_row", vlen, accurate: dec.accurate,
            }, &mut c2, &mut c4);
        }
        body.emit_all([
            Line::scalar(Alu::MovU64, "%rd_c", [vreg_op("%rd_sr_c")]),
            Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_c")]),
        ]);
        if vlen > 1 && uses_coff2 {
            body.emit(Line::scalar(Alu::ShlB64, "%rd_coff2", [vreg_op("%rd_c"), imm(1)]));
        }
        if vlen > 1 && uses_coff4 {
            body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_c"), imm(2)]));
        }
    };

    let emit_drain_packed_at_elem = |body: &mut ins::PtxBody, e: u32, always_vec: bool, tag: &str| {
        let mut cursor = 0usize;
        for (out_idx, &out) in dec.outputs.iter().enumerate() {
            match out {
                PersistentOutDesc::Row(_) | PersistentOutDesc::Parted { .. } if can_vec_p2 => {
                    let parts = match out { PersistentOutDesc::Parted { parts, .. } => parts, _ => 1 };
                    let info = pack_slots[cursor];
                    if (e + 1).is_multiple_of(info.drain_elems) {
                        let eb = info.dt.element_bytes();
                        let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
                        let off = (e + 1 - info.drain_elems) * eb;
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_hkor{out_idx}")), vreg_op(coff)]));
                        if off > 0 {
                            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(off as u64)]));
                        }
                        if parts > 1 {
                            body.emit(Line::scalar(Alu::MulLoU64, "%rd_pstep", [vreg_op("%rd_cols"), imm(eb as u64)]));
                        }
                        let emit_parts = |body: &mut ins::PtxBody, vec_store: bool| {
                            for p in 0..usize::from(parts) {
                                if p > 0 {
                                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_pstep")]));
                                }
                                let pfx = format!("%r_ho{}_", cursor + p);
                                if vec_store {
                                    emit_vec_store_b32(body, "%rd_ptr", &pfx, info.drain_elems, info.dt);
                                } else {
                                    emit_scalar_store_packed_b32(body, "%rd_ptr", &pfx, info.drain_elems, info.dt);
                                }
                            }
                        };
                        if always_vec {
                            emit_parts(body, true);
                        } else {
                            let lsc = format!("L_{tag}_osc_{out_idx}_{e}");
                            let ldn = format!("L_{tag}_odn_{out_idx}_{e}");
                            body.emit(Line::guarded("%p_ovec", true, Typed::Bra { target: lsc.to_string() }));
                            emit_parts(body, true);
                            body.emit_all([
                                Line::instruction(Typed::Bra { target: ldn.to_string() }),
                                Line::Label(lsc.to_string()),
                            ]);
                            emit_parts(body, false);
                            body.emit(Line::Label(ldn.to_string()));
                        }
                    }
                    cursor += usize::from(parts);
                }
                _ => {}
            }
        }
    };

    let emit_scalar_p2_outs = |body: &mut ins::PtxBody, out_regs: &[String], tag: &str| {
        for (&dest, hreg) in out_dests.iter().zip(out_regs) {
            match dest {
                OutSlotDest::Packed { slot, .. } => {
                    let info = pack_slots[slot];
                    let dt = dec.outputs[info.out_idx].dtype();
                    match dec.outputs[info.out_idx] {
                        PersistentOutDesc::Row(_) => {
                            emit_store_row_output(body, info.out_idx, hreg, dt, "%r_row", "%r_col", "%r_cols");
                        }
                        PersistentOutDesc::Parted { parts, .. } => {
                            emit_store_parted_output(
                                body, info.out_idx, hreg, dt, "%r_row", u32::from(info.part),
                                u32::from(parts), "%r_col", "%r_cols",
                            );
                        }
                        _ => unreachable!(),
                    }
                }
                OutSlotDest::ScalarOut { out_idx, part, dt } => match part {
                    None => emit_store_row_output(body, out_idx, hreg, dt, "%r_row", "%r_col", "%r_cols"),
                    Some((p, parts)) => emit_store_parted_output(
                        body, out_idx, hreg, dt, "%r_row", p, parts, "%r_col", "%r_cols",
                    ),
                },
                OutSlotDest::RowSum(rs_idx) => {
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{rs_idx}"), [vreg_op(&format!("%f_rs{rs_idx}")), vreg_op(hreg)]));
                }
                OutSlotDest::ColPartial(p_idx) => {
                    let base_s = if wpr_multi {
                        format!("%r_cp_wbase{p_idx}")
                    } else {
                        format!("%r_cp_sbase{p_idx}")
                    };
                    if stage_cap > 0 || wpr_multi {
                        body.emit(Line::guarded("%p_smem", true, Typed::Bra { target: format!("L_{tag}_cpg_{p_idx}") }));
                        body.emit_all([
                            Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_col"), imm(2)]),
                            Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&base_s), vreg_op("%r_soff")]),
                        ]);
                        body.emit_all([
                            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }),
                            Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op(hreg)]),
                            Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }),
                        ]);
                        body.emit_all([
                            Line::instruction(Typed::Bra { target: format!("L_{tag}_cpd_{p_idx}") }),
                            Line::Label(format!("L_{tag}_cpg_{p_idx}")),
                        ]);
                    }
                    body.emit_all([
                        Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_col"), imm(2)]),
                        Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]),
                    ]);
                    if wpr_multi {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                    } else {
                        body.emit_all([
                            Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                            Line::guarded("%p_direct", true, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }),
                        ]);
                    }
                    body.emit_all([
                        Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op(hreg)]),
                        Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }),
                    ]);
                    if stage_cap > 0 || wpr_multi {
                        body.emit(Line::Label(format!("L_{tag}_cpd_{p_idx}")));
                    }
                }
            }
        }
    };

    body.emit(Line::Label("L_row_loop".into()));
    body.emit_all([
        Line::scalar(Alu::SetpGeU64, "%p_oob", [vreg_op("%rd_row"), vreg_op("%rd_rows")]),
        Line::guarded("%p_oob", false, Typed::Bra { target: "L_flush".into() }),
    ]);
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_row", [vreg_op("%rd_row")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
    for slot in 0..dec.total_rowsums {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_rs{slot}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }

    let reduce_batch = |body: &mut ins::PtxBody, tag: &str, registers: &[(String, String)]| {
        if warp_reduce_only {
            for (value, result) in registers {
                emit_warp_reduce_f32(body, value, result, ReduceOp::Sum);
            }
        } else {
            let batch = (dec.reduce_scratch_bytes / (warps * 4)) as usize;
            for (turn, chunk) in registers.chunks(batch).enumerate() {
                let pairs: Vec<_> = chunk.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
                emit_block_reduce_f32_batch(body, &pairs, ReduceOp::Sum, warps, 0, &format!("{tag}_{turn}"), true);
            }
        }
    };
    for i in sums..p2_slot_count {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_sum{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    if let Some(p1_prog) = &dec.pass1_prog {
        let accumulators: Vec<_> = (0..sums).map(|i| (format!("%f_acc{i}"), format!("%f_sum{i}"))).collect();
        for (acc, _) in &accumulators {
            body.emit(Line::scalar(Alu::MovF32, acc, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        let accumulate = |body: &mut ins::PtxBody, outputs: &[String]| {
            for ((acc, _), value) in accumulators.iter().zip(outputs) {
                body.emit(Line::scalar(Alu::AddF32, acc, [vreg_op(acc), vreg_op(value)]));
            }
        };
        if p1_held.iter().any(|&h| h) {
            run_prog(
                &mut body,
                p1_prog,
                &p1_side_refs,
                &["%f_cols", "%f_inv_cols"],
                "%r_row",
                "0",
                &|i| p1_held[i],
                &[],
                0,
            );
            for (i, &held) in p1_held.iter().enumerate() {
                if held && let Some((arg, reg)) = shared_scalar(p1_prog, &dec.pass1_side_args, i)
                    && dec.pass2_side_args.contains(&arg)
                {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_saved{}", saved.len()), [vreg_op(&reg)]));
                    saved.push(arg);
                }
            }
        }
        if use_single_reg {
            body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_P1_GEN".into() }));
            body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_P1_RED".into() }));
            single_row(&mut body, p1_prog, &p1_side_refs, &p1_sr_plan, "%rd_p1sr_vr");
            for e in 0..vlen {
                emit_col_elem_idx(&mut body, e);
                if vlen > 1 {
                    emit_preload_vec_chunk_at_elem(&mut body, &p1_sr_plan, "%rd_p1sr_vr", e);
                }
                let outs = run_prog(
                    &mut body,
                    p1_prog,
                    &p1_side_refs,
                    &["%f_cols", "%f_inv_cols"],
                    "%r_row",
                    "%r_ce",
                    &|i| !p1_held[i],
                    &p1_sr_all_pre,
                    e,
                );
                accumulate(&mut body, &outs);
                for k in 0..usize::from(dec.carried_count) {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_car{k}_{e}"), [vreg_op(&outs[usize::from(dec.num_row_reds) + k])]));
                }
            }
            body.emit(Line::instruction(Typed::Bra { target: "L_P1_RED".into() }));
            body.emit(Line::Label("L_P1_GEN".into()));
        }

        let scalar_reduce = |body: &mut ins::PtxBody| {
            let outs = run_prog(body, p1_prog, &p1_side_refs, &["%f_cols", "%f_inv_cols"], "%r_row",
                "%r_col", &|i| !p1_held[i] && p1_red_needed[i], &[], 0);
            accumulate(body, &outs);
        };
        if can_vec_p1 && !wpr_multi {
            let mut dummy_c2 = false;
            let mut dummy_c4 = false;
            body.emit(Line::scalar(Alu::MovU64, "%rd_al", [imm(0)]));
            emit_hoist_vec_side_ptrs(
                &mut body,
                VecSideHoist {
                    program: p1_prog,
                    side_refs: &p1_side_refs,
                    plan: &p1_vec_plan_gen,
                    reg_prefix: "%rd_p1_vr",
                    row_reg: "%r_row",
                    vlen,
                    accurate: dec.accurate,
                },
                &mut dummy_c2,
                &mut dummy_c4,
            );
            aligned_vector_limit(&mut body, vlen);
            emit_row_reduce_chunks(&mut body, "P1", chunk_cfg, true, |body, lanes| {
                if lanes == 1 {
                    scalar_reduce(body);
                } else {
                    for e in 0..vlen {
                        emit_col_elem_idx(body, e);
                        emit_preload_vec_chunk_at_elem(body, &p1_vec_plan_gen, "%rd_p1_vr", e);
                        let outs = run_prog(
                            body,
                            p1_prog,
                            &p1_side_refs,
                            &["%f_cols", "%f_inv_cols"],
                            "%r_row",
                            "%r_ce",
                            &|i| !p1_held[i] && p1_red_needed[i],
                            &p1_vec_entries_gen,
                            e,
                        );
                        accumulate(body, &outs);
                    }
                }
            });
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op(lane_reg)]));
            body.emit_all([
                Line::Label("L_P1_SC".into()),
                Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
                Line::guarded("%p_done", false, Typed::Bra { target: "L_P1_RED".into() }),
            ]);
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
            scalar_reduce(&mut body);
            body.emit_all([
                Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(row_stride as u64)]),
                Line::instruction(Typed::Bra { target: "L_P1_SC".into() }),
            ]);
        }
        body.emit(Line::Label("L_P1_RED".into()));
        reduce_batch(&mut body, "pr_p1", &accumulators);
    }

    let reuse_scalars = |body: &mut ins::PtxBody, program: &Program, args: &[usize], held: &[bool]| {
        let mut evaluate = held.to_vec();
        for (i, needed) in evaluate.iter_mut().enumerate() {
            if *needed && let Some((arg, reg)) = shared_scalar(program, args, i)
                && let Some(slot) = saved.iter().position(|&a| a == arg)
            {
                body.emit(Line::scalar(Alu::MovF32, &reg, [vreg_op(&format!("%f_saved{slot}"))]));
                *needed = false;
            }
        }
        evaluate
    };
    if use_single_reg {
        let sr_p2 = dec.sr_pass2_prog.as_ref().ok_or(RowSpecError::InvalidChainConfig)?;
        body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_P2_GEN".into() }));
        if sr_p2_held.iter().any(|&h| h) {
            let mut lanes = common_lanes.clone();
            for k in 0..usize::from(dec.carried_count) {
                lanes.push(format!("%f_car{k}_0"));
            }
            let lane_refs: Vec<&str> = lanes.iter().map(String::as_str).collect();
            let evaluate = reuse_scalars(&mut body, sr_p2, &dec.sr_pass2_side_args, &sr_p2_held);
            run_prog(
                &mut body,
                sr_p2,
                &sr_side_refs,
                &lane_refs,
                "%r_row",
                "0",
                &|i| evaluate[i],
                &[],
                0,
            );
        }
        body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_P2_END".into() }));
        for &(out_idx, row_mult, _) in &row_out_indices {
            body.emit_all([
                Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_row_el"), imm(row_mult as u64)]),
                Line::scalar(Alu::AddU64, &format!("%rd_hkor{out_idx}"), [vreg_op(&format!("{OUTPUT_REG}{out_idx}")), vreg_op("%rd_tmp")]),
            ]);
        }
        single_row(&mut body, sr_p2, &sr_side_refs, &sr_p2_plan, "%rd_p2sr_vr");
        for e in 0..vlen {
            emit_col_elem_idx(&mut body, e);
            if vlen > 1 {
                emit_preload_vec_chunk_at_elem(&mut body, &sr_p2_plan, "%rd_p2sr_vr", e);
            }
            let mut lanes = common_lanes.clone();
            for k in 0..usize::from(dec.carried_count) {
                lanes.push(format!("%f_car{k}_{e}"));
            }
            let lane_refs: Vec<&str> = lanes.iter().map(String::as_str).collect();
            let out_regs = run_prog(
                &mut body,
                sr_p2,
                &sr_side_refs,
                &lane_refs,
                "%r_row",
                "%r_ce",
                &|i| !sr_p2_held[i],
                &sr_p2_all_pre,
                e,
            );
            for (&dest, hreg) in out_dests.iter().zip(&out_regs) {
                match dest {
                    OutSlotDest::Packed { slot, dt, drain_elems } => {
                        emit_pack_hook_out_elem(&mut body, slot, dt, e % drain_elems, hreg);
                    }
                    OutSlotDest::ScalarOut { out_idx, part, dt } => match part {
                        None => emit_store_row_output(&mut body, out_idx, hreg, dt, "%r_row", "%r_ce", "%r_cols"),
                        Some((p, parts)) => emit_store_parted_output(
                            &mut body, out_idx, hreg, dt, "%r_row", p, parts, "%r_ce", "%r_cols",
                        ),
                    },
                    OutSlotDest::RowSum(rs_idx) => {
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{rs_idx}"), [vreg_op(&format!("%f_rs{rs_idx}")), vreg_op(hreg)]));
                    }
                    OutSlotDest::ColPartial(p_idx) => {
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_cp{p_idx}_{e}"), [vreg_op(&format!("%f_cp{p_idx}_{e}")), vreg_op(hreg)]));
                    }
                }
            }
            if vlen > 1 {
                emit_drain_packed_at_elem(&mut body, e, true, "sr");
            }
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_P2_END".into() }));
        body.emit(Line::Label("L_P2_GEN".into()));
    }

    if p2_held.iter().any(|&h| h) {
        let evaluate = reuse_scalars(&mut body, &dec.pass2_prog, &dec.pass2_side_args, &p2_held);
        run_prog(
            &mut body,
            &dec.pass2_prog,
            &p2_side_refs,
            &p2_lanes,
            "%r_row",
            "0",
            &|i| evaluate[i],
            &[],
            0,
        );
    }
    let scalar_output = |body: &mut ins::PtxBody, tag: &str| {
        let values = run_prog(body, &dec.pass2_prog, &p2_side_refs, &p2_lanes, "%r_row", "%r_col", &|i| !p2_held[i], &[], 0);
        emit_scalar_p2_outs(body, &values, tag);
    };
    if can_vec_p2 && !wpr_multi {
        let mut dummy_c2 = false;
        let mut dummy_c4 = false;
        body.emit(Line::scalar(Alu::MovU64, "%rd_al", [imm(0)]));
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.pass2_prog,
                side_refs: &p2_side_refs,
                plan: &p2_vec_plan_gen,
                reg_prefix: "%rd_p2_vr",
                row_reg: "%r_row",
                vlen,
                accurate: dec.accurate,
            },
            &mut dummy_c2,
            &mut dummy_c4,
        );
        for p_idx in 0..dec.num_partials {
            emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_cp_row{p_idx}"), (vlen * 4).min(16));
        }
        body.emit_all([
            Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_al")]),
            Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]),
        ]);
        if dec.num_partials > 1 && stage_cap > 0 {
            body.emit_all([
                Line::scalar(Alu::AndB32, "%r_vchk", [vreg_op("%r_cols"), imm(3)]),
                Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_vchk")]),
            ]);
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_vec", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_al", [imm(0)]));
        for &(out_idx, row_mult, eb) in &row_out_indices {
            let drain_e = (16 / eb).min(vlen);
            body.emit_all([
                Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_row_el"), imm(row_mult as u64)]),
                Line::scalar(Alu::AddU64, &format!("%rd_hkor{out_idx}"), [vreg_op(&format!("{OUTPUT_REG}{out_idx}")), vreg_op("%rd_tmp")]),
            ]);
            emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), drain_e * eb);
        }
        body.emit_all([
            Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_al")]),
            Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]),
        ]);
        if has_parted_gt1 {
            body.emit_all([
                Line::scalar(Alu::AndB32, "%r_vchk", [vreg_op("%r_cols"), imm((vlen - 1) as u64)]),
                Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_vchk")]),
            ]);
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_ovec", [vreg_op("%r_tmp"), imm(0)]));
        let vec_shift = vlen.trailing_zeros();
        body.emit_all([
            Line::scalar(Alu::ShrU64, "%rd_vlim", [vreg_op("%rd_cols"), imm(vec_shift as u64)]),
            Line::scalar(Alu::ShlB64, "%rd_vlim", [vreg_op("%rd_vlim"), imm(vec_shift as u64)]),
        ]);
        body.emit(Line::guarded("%p_vec", true, Typed::Scalar { op: Alu::MovU64, dst: "%rd_vlim".into(), srcs: vec![imm(0)] }));

        emit_row_reduce_chunks(&mut body, "P2", chunk_cfg, false, |body, lanes| {
            if lanes == 1 {
                scalar_output(body, "p2s");
            } else {
                for e in 0..vlen {
                    emit_col_elem_idx(body, e);
                    emit_preload_vec_chunk_at_elem(body, &p2_vec_plan_gen, "%rd_p2_vr", e);
                    let out_regs = run_prog(
                        body,
                        &dec.pass2_prog,
                        &p2_side_refs,
                        &p2_lanes,
                        "%r_row",
                        "%r_ce",
                        &|i| !p2_held[i],
                        &p2_vec_entries_gen,
                        e,
                    );
                    for (&dest, hreg) in out_dests.iter().zip(&out_regs) {
                        match dest {
                            OutSlotDest::Packed { slot, dt, drain_elems } => {
                                emit_pack_hook_out_elem(body, slot, dt, e % drain_elems, hreg);
                            }
                            OutSlotDest::ScalarOut { out_idx, part, dt } => match part {
                                None => emit_store_row_output(body, out_idx, hreg, dt, "%r_row", "%r_ce", "%r_cols"),
                                Some((p, parts)) => emit_store_parted_output(
                                    body, out_idx, hreg, dt, "%r_row", p, parts, "%r_ce", "%r_cols",
                                ),
                            },
                            OutSlotDest::RowSum(rs_idx) => {
                                body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{rs_idx}"), [vreg_op(&format!("%f_rs{rs_idx}")), vreg_op(hreg)]));
                            }
                            OutSlotDest::ColPartial(p_idx) => {
                                body.emit(Line::scalar(Alu::MovF32, &format!("%f_cpv{p_idx}_{e}"), [vreg_op(hreg)]));
                            }
                        }
                    }
                    emit_drain_packed_at_elem(body, e, false, "p2");
                }
                if dec.num_partials > 0 {
                    let tmp_regs: Vec<String> = (0..vlen).map(|e| format!("%f_cpt{e}")).collect();
                    if stage_cap > 0 {
                        body.emit(Line::guarded("%p_smem", true, Typed::Bra { target: "L_p2v_cpg".into() }));
                        body.emit_all([
                            Line::scalar(Alu::CvtU32U64, "%r_soff", [vreg_op("%rd_c")]),
                            Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]),
                        ]);
                        for p_idx in 0..dec.num_partials {
                            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_sbase{p_idx}")), vreg_op("%r_soff")]));
                            crate::codegen::cute::copy::emit_word_vectors(body, ins::Space::Shared, "%r_saddr", &tmp_regs, PtxTy::F32, false);
                            for (e, reg) in tmp_regs.iter().enumerate() {
                                body.emit(Line::scalar(Alu::AddF32, reg, [vreg_op(reg), vreg_op(&format!("%f_cpv{p_idx}_{e}"))]));
                            }
                            crate::codegen::cute::copy::emit_word_vectors(body, ins::Space::Shared, "%r_saddr", &tmp_regs, PtxTy::F32, true);
                        }
                        body.emit_all([
                            Line::instruction(Typed::Bra { target: "L_p2v_cpd".into() }),
                            Line::Label("L_p2v_cpg".into()),
                        ]);
                    }
                    for p_idx in 0..dec.num_partials {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]));
                        body.emit(Line::guarded("%p_direct", false, Typed::Bra { target: format!("L_P2_DIRECT_{p_idx}") }));
                        crate::codegen::cute::copy::emit_word_vectors(body, ins::Space::Global, "%rd_ptr", &tmp_regs, PtxTy::F32, false);
                        let terms: Vec<_> = (0..vlen).map(|e| format!("%f_cpv{p_idx}_{e}")).collect();
                        for (value, prev) in terms.iter().zip(&tmp_regs) {
                            body.emit(Line::scalar(Alu::AddF32, value, [vreg_op(prev), vreg_op(value)]));
                        }
                        body.emit(Line::Label(format!("L_P2_DIRECT_{p_idx}")));
                        crate::codegen::cute::copy::emit_word_vectors(body, ins::Space::Global, "%rd_ptr", &terms, PtxTy::F32, true);
                    }
                    if stage_cap > 0 {
                        body.emit(Line::Label("L_p2v_cpd".into()));
                    }
                }
            }
        });
    } else {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op(lane_reg)]));
        body.emit_all([
            Line::Label("L_P2_SC".into()),
            Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]),
            Line::guarded("%p_done", false, Typed::Bra { target: "L_P2_END".into() }),
        ]);
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
        scalar_output(&mut body, "p2o");
        body.emit_all([
            Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(row_stride as u64)]),
            Line::instruction(Typed::Bra { target: "L_P2_SC".into() }),
        ]);
        body.emit(Line::Label("L_P2_END".into()));
    }
    if dec.num_partials > 0 && !wpr_multi && (warps == 1 || dec.num_row_reds == 0) {
        body.emit(bwd_sync());
    }

    if dec.total_rowsums > 0 {
        let pairs: Vec<_> = (0..dec.total_rowsums).map(|s| {
            let name = format!("%f_rs{s}");
            (name.clone(), name)
        }).collect();
        reduce_batch(&mut body, "pr_rs", &pairs);
        let store_lane = if wpr_multi || warps == 1 { "%r_lane" } else { "%r_tid" };
        if !warp_reduce_only {
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]),
                Line::guarded("%p_w0", true, Typed::Bra { target: "L_row_next".into() }),
            ]);
        }
        let rowsums: Vec<(usize, u16, Dtype)> = dec
            .outputs
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.row_sum_count().map(|(c, d)| (i, c, d)))
            .collect();
        emit_store_rowsum_outputs(&mut body, &rowsums, store_lane, "rs");
    }

    body.emit(Line::Label("L_row_next".into()));
    body.emit_all([
        Line::scalar(Alu::AddU64, "%rd_row", [vreg_op("%rd_row"), vreg_op("%rd_row_step")]),
        Line::instruction(Typed::Bra { target: "L_row_loop".into() }),
    ]);

    body.emit(Line::Label("L_flush".into()));
    if dec.num_partials > 0 {
        if wpr_multi {
            let warp_bytes = dec.row_width_hint * 4;
            let lane_bytes = vlen * 4;
            body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_fl_wpr_sync".into() }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_lane"), imm(lane_bytes as u64)]));
            for p_idx in 0..dec.num_partials {
                let cp_regs: Vec<String> = (0..vlen).map(|e| format!("%f_cp{p_idx}_{e}")).collect();
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_wbase{p_idx}")), vreg_op("%r_soff")]));
                crate::codegen::cute::copy::emit_word_vectors(&mut body, ins::Space::Shared, "%r_saddr", &cp_regs, PtxTy::F32, true);
            }
            body.emit_all([
                Line::Label("L_fl_wpr_sync".into()),
                Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }),
            ]);
            body.emit(Line::guarded("%p_smem", true, Typed::Bra { target: "L_exit".into() }));
            body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]),
                Line::guarded("%p_w0", true, Typed::Bra { target: "L_exit".into() }),
            ]);
            body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_fl_wpr_sc".into() }));
            let tmp_regs: Vec<String> = (0..vlen).map(|e| format!("%f_cpt{e}")).collect();
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff4", [vreg_op("%r_lane"), imm(lane_bytes as u64)]));
            for p_idx in 0..dec.num_partials {
                let cp_regs: Vec<String> = (0..vlen).map(|e| format!("%f_cp{p_idx}_{e}")).collect();
                for w in 1..warps {
                    let w_off = w * warp_bytes;
                    body.emit_all([
                        Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_sbase{p_idx}")), imm(w_off as u64)]),
                        Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]),
                    ]);
                    crate::codegen::cute::copy::emit_word_vectors(&mut body, ins::Space::Shared, "%r_saddr", &tmp_regs, PtxTy::F32, false);
                    for e in 0..vlen as usize {
                        body.emit(Line::scalar(Alu::AddF32, &cp_regs[e], [vreg_op(&cp_regs[e]), vreg_op(&tmp_regs[e])]));
                    }
                }
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]));
                crate::codegen::cute::copy::emit_word_vectors(&mut body, ins::Space::Global, "%rd_ptr", &cp_regs, PtxTy::F32, true);
            }
            body.emit_all([
                Line::instruction(Typed::Bra { target: "L_exit".into() }),
                Line::Label("L_fl_wpr_sc".into()),
            ]);
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op("%r_lane")]));
            scalar_tail(&mut body, "L_fl_wpr_slp");
            for p_idx in 0..dec.num_partials {
                body.emit_all([
                    Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_sbase{p_idx}")), vreg_op("%r_soff")]),
                    Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sum".into()], addr: ins::Addr::from("%r_saddr") }),
                ]);
                for w in 1..warps {
                    let w_off = w * warp_bytes;
                    body.emit_all([
                        Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_sbase{p_idx}")), imm(w_off as u64)]),
                        Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]),
                        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }),
                        Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_tmp")]),
                    ]);
                }
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]),
                    Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%rd_ptr") }),
                ]);
            }
            body.emit_all([
                Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(32)]),
                Line::instruction(Typed::Bra { target: "L_fl_wpr_slp".into() }),
            ]);
        } else {
            if stage_cap > 0 {
                body.emit(bwd_sync());
            }
            if use_single_reg {
                body.emit(Line::guarded("%p_single", true, Typed::Bra { target: "L_fl_gen".into() }));
                body.emit(Line::guarded("%p_active", true, Typed::Bra { target: "L_exit".into() }));
                body.emit(Line::scalar(Alu::ShlB64, "%rd_coff4", [vreg_op("%rd_sr_c"), imm(2)]));
                for p_idx in 0..dec.num_partials {
                    let cp_regs: Vec<String> = (0..vlen).map(|e| format!("%f_cp{p_idx}_{e}")).collect();
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]));
                    crate::codegen::cute::copy::emit_word_vectors(&mut body, ins::Space::Global, "%rd_ptr", &cp_regs, PtxTy::F32, true);
                }
                body.emit_all([
                    Line::instruction(Typed::Bra { target: "L_exit".into() }),
                    Line::Label("L_fl_gen".into()),
                ]);
            }
            if stage_cap > 0 {
                body.emit(Line::guarded("%p_smem", true, Typed::Bra { target: "L_exit".into() }));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op("%r_tid")]));
                scalar_tail(&mut body, "L_fl_lp");
                for p_idx in 0..dec.num_partials {
                    body.emit_all([
                        Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&format!("%r_cp_sbase{p_idx}")), vreg_op("%r_soff")]),
                        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }),
                    ]);
                    body.emit_all([
                        Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_cp_row{p_idx}")), vreg_op("%rd_coff4")]),
                        Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }),
                    ]);
                }
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(threads as u64)]),
                    Line::instruction(Typed::Bra { target: "L_fl_lp".into() }),
                ]);
            }
        }
    }

    emit_row_exit(&mut body, dec.uses_pdl);

    let mut u32s: Vec<String> = vec![
        "%r_rows", "%r_cols", "%r_row", "%r_cta", "%r_ncta", "%r_tid", "%r_lane", "%r_warp",
        "%r_col", "%r_ce", "%r_k", "%r_vec_count", "%r_tmp", "%r_vchk",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if uses_smem {
        u32s.extend(["%r_smem_base", "%r_stage_base", "%r_soff", "%r_saddr"].into_iter().map(String::from));
    }
    for p_idx in 0..dec.num_partials {
        if stage_cap > 0 || wpr_multi {
            u32s.push(format!("%r_cp_sbase{p_idx}"));
        }
        if wpr_multi {
            u32s.push(format!("%r_cp_wbase{p_idx}"));
        }
    }
    let mut u64s: Vec<String> = vec![
        "%rd_rows", "%rd_cols", "%rd_row", "%rd_row_step", "%rd_row_el", "%rd_col", "%rd_c",
        "%rd_k", "%rd_tmp", "%rd_ptr", "%rd_al", "%rd_vlim", "%rd_pstep",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if uses_smem {
        u64s.push("%rd_smem".into());
    }
    if uses_coff2 {
        u64s.push("%rd_coff2".into());
    }
    if uses_coff4 {
        u64s.push("%rd_coff4".into());
    }
    if use_single_reg {
        u64s.push("%rd_sr_c".into());
    }
    for p_idx in 0..dec.num_partials {
        u64s.push(format!("%rd_cp_row{p_idx}"));
    }
    for &(out_idx, _, _) in &row_out_indices {
        u64s.push(format!("%rd_hkor{out_idx}"));
    }
    for (pfx, len) in [
        ("%rd_p1_vr", p1_vec_plan_gen.anchors.len()),
        ("%rd_p2_vr", p2_vec_plan_gen.anchors.len()),
        ("%rd_p1sr_vr", p1_sr_plan.anchors.len()),
        ("%rd_p2sr_vr", sr_p2_plan.anchors.len()),
    ] {
        for k in 0..len {
            u64s.push(format!("{pfx}{k}"));
        }
    }
    let mut f32s: Vec<String> = vec![
        "%f_cols", "%f_inv_cols", "%f_sum",
        "%f_shfl", "%f_wacc", "%f_tmp", "%f_zero",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    f32s.extend((0..sums).map(|i| format!("%f_acc{i}")));
    f32s.extend((0..p2_slot_count).map(|i| format!("%f_sum{i}")));
    f32s.extend((0..saved.len()).map(|i| format!("%f_saved{i}")));
    if dec.num_partials > 0 && (wpr_multi || can_vec_p2) {
        for e in 0..vlen {
            f32s.push(format!("%f_cpt{e}"));
        }
        if can_vec_p2 && !wpr_multi {
            for p_idx in 0..dec.num_partials {
                for e in 0..vlen {
                    f32s.push(format!("%f_cpv{p_idx}_{e}"));
                }
            }
        }
    }
    if use_single_reg {
        for k in 0..usize::from(dec.carried_count) {
            for e in 0..vlen {
                f32s.push(format!("%f_car{k}_{e}"));
            }
        }
        for p_idx in 0..dec.num_partials {
            for e in 0..vlen {
                f32s.push(format!("%f_cp{p_idx}_{e}"));
            }
        }
    }
    for slot in 0..dec.total_rowsums {
        f32s.push(format!("%f_rs{slot}"));
    }
    let mut preds = vec!["%p_oob", "%p_done", "%p_vec", "%p_ovec", "%p_lane0", "%p_w0", "%p_inw", "%p_t0"];
    if dec.num_partials > 0 {
        preds.push("%p_smem");
        if !wpr_multi {
            preds.push("%p_direct");
        }
    }
    if use_single_reg {
        preds.extend(["%p_single", "%p_active"]);
    }
    let u32_refs: Vec<&str> = u32s.iter().map(String::as_str).collect();
    let u64_refs: Vec<&str> = u64s.iter().map(String::as_str).collect();
    let f32_refs: Vec<&str> = f32s.iter().map(String::as_str).collect();
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::U32, &u32_refs),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(PtxType::F32, &f32_refs),
    ];
    let pack_indexed: Vec<(usize, ReductionIoDType, u32)> = pack_slots
        .iter()
        .enumerate()
        .map(|(i, info)| (i, info.dt, info.drain_elems))
        .collect();
    push_pack_out_reg_decls_indexed(&mut reg_decls, &pack_indexed, true);

    finish_row(emitter, facts, planned, prog, reg_decls, body)
}

/// Lowers an already-verified `TileOpAttachment::RowProgram`, `RowReduceProgram`, or
/// `RowPersistentReduce` inside `lower_tiled_schedule` into a standard [`LoweredSchedule`].
pub(super) fn lower_tiled_row_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
    report: VerifiedReport,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    let generated = match prog.op_attachments.get(&0) {
        Some(TileOpAttachment::RowReduceProgram { .. }) => {
            emit_verified_row_reduce_program_kernel(prog, Emitter::RowChain, facts)
        }
        Some(TileOpAttachment::RowPersistentReduce { .. }) => {
            emit_verified_row_persistent_reduce_kernel(prog, Emitter::RowNormBackward, facts)
        }
        _ => emit_verified_row_program_kernel(prog, Emitter::RowMap, facts, None),
    }
    .map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;
    Ok(LoweredSchedule::from_generated(generated, report))
}

/// Normalizes absent LSE (`-inf`, from a fully masked row or all-`-inf` additive bias) once at load to `+inf` so
/// `s - lse` yields `-inf` (`ex2 = 0`) rather than `(-inf) - (-inf) = NaN`.
pub(crate) fn emit_normalize_lse(body: &mut impl crate::codegen::inst::EmitPtx, lse_reg: &str, pred: &str) {
    body.emit(Line::scalar(Alu::SetpEqF32, pred, [vreg_op(lse_reg), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
    body.emit(Line::guarded(pred, false, Typed::Scalar { op: Alu::NegF32, dst: lse_reg.into(), srcs: vec![vreg_op(lse_reg)] }));
}

pub(crate) fn emit_softcap_from_z_f32(
    body: &mut impl crate::codegen::inst::EmitPtx,
    z_reg: &str,
    score_out_reg: &str,
    cap_log2e_reg: &str,
    dcap_out_reg: Option<&str>,
    exact: bool,
) {
    if !exact {
        body.emit(Line::scalar(Alu::TanhF32, "%f_t", [vreg_op(z_reg)]));
        // Rounded on its own (`.rn`), so that no subtraction of the LSE fuses into it.
        body.emit(Line::scalar(Alu::MulRnF32, score_out_reg, [vreg_op("%f_t"), vreg_op(cap_log2e_reg)]));
        if let Some(dcap) = dcap_out_reg {
            body.emit(Line::scalar(Alu::AbsF32, "%f_tmp", [vreg_op(z_reg)]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xc038aa3b))])); // -2 * log2(e)
            body.emit(Line::scalar(Alu::Ex2FtzF32, "%f_sc_e", [vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_sc_den", [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))])); // 1 + e ∈ [1, 2]
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [vreg_op("%f_sc_den")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::MulF32, dcap, [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
            body.emit(Line::scalar(Alu::MulF32, dcap, [vreg_op(dcap), vreg_op("%f_tmp")]));
        }
    } else {
        let c1 = ((-1.0_f64 / 3.0_f64) as f32).to_bits();
        let c2 = ((2.0_f64 / 15.0_f64) as f32).to_bits();
        let c3 = ((-17.0_f64 / 315.0_f64) as f32).to_bits();
        let c4 = ((62.0_f64 / 2835.0_f64) as f32).to_bits();
        let c5 = ((-1382.0_f64 / 155925.0_f64) as f32).to_bits();
        body.emit(Line::scalar(Alu::AbsF32, "%f_tmp", [vreg_op(z_reg)]));
        body.emit(Line::scalar(Alu::MulF32, "%f_sc_e", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xc038aa3b))])); // -2 * log2(e) * |z|
        body.emit(Line::scalar(Alu::Ex2F32, "%f_sc_e", [vreg_op("%f_sc_e")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sc_den", [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))])); // 1 + e ∈ [1, 2]
        body.emit(Line::scalar(Alu::DivF32, "%f_sc_den", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sc_den")])); // 1 / (1 + e)
        if let Some(dcap) = dcap_out_reg {
            body.emit(Line::scalar(Alu::MulF32, "%f_t", [vreg_op("%f_sc_den"), vreg_op("%f_sc_den")]));
            body.emit(Line::scalar(Alu::MulF32, dcap, [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
            body.emit(Line::scalar(Alu::MulF32, dcap, [vreg_op(dcap), vreg_op("%f_t")]));
        }
        body.emit(Line::scalar(Alu::SubF32, "%f_sc_e", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sc_e")])); // 1 - e
        body.emit(Line::scalar(Alu::MulF32, "%f_t", [vreg_op("%f_sc_e"), vreg_op("%f_sc_den")])); // exp-branch tanh(|z|)
        // Small-|z| (< 0.375) odd Taylor polynomial: a + a^3 * P(a^2), avoiding 1 - e cancellation.
        let coeff = |bits| ins::Operand::Imm(ins::Imm::F32(bits));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_sc_e", [vreg_op("%f_tmp"), vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::FmaF32, "%f_sc_den", [vreg_op("%f_sc_e"), coeff(c5), coeff(c4)]));
        for c in [c3, c2, c1] {
            body.emit(Line::scalar(Alu::FmaF32, "%f_sc_den", [vreg_op("%f_sc_den"), vreg_op("%f_sc_e"), coeff(c)]));
        }
        body.emit(Line::scalar(Alu::MulRnF32, "%f_sc_e", [vreg_op("%f_tmp"), vreg_op("%f_sc_e")]));
        body.emit(Line::scalar(Alu::FmaF32, "%f_sc_den", [vreg_op("%f_sc_e"), vreg_op("%f_sc_den"), vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::SetpLtF32, "%p_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x3ec00000))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_t", [vreg_op("%f_sc_den"), vreg_op("%f_t"), vreg_op("%p_tmp")]));
        body.emit(Line::scalar(Alu::SetpLtF32, "%p_tmp", [vreg_op(z_reg), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::NegF32, "%f_tmp", [vreg_op("%f_t")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_t", [vreg_op("%f_tmp"), vreg_op("%f_t"), vreg_op("%p_tmp")]));
        body.emit(Line::scalar(Alu::MulRnF32, score_out_reg, [vreg_op("%f_t"), vreg_op(cap_log2e_reg)]));
    }
}

pub(crate) fn emit_softcap_z(body: &mut impl ins::EmitPtx, exact: bool, sr: &str, z: &str) {
    let div = if exact { Alu::DivF32 } else { Alu::DivApproxF32 };
    body.emit(Line::scalar(div, z, [vreg_op(sr), vreg_op("%f_cap")]));
}
pub(super) fn emit_f32x2_scale_ex2_8(
    body: &mut impl crate::codegen::inst::EmitPtx,
    bank: &str,
    r0: u32,
    scale2: Option<&str>,
    lse: [&str; 4],
    lt: Option<[&str; 4]>,
    ex2: Alu,
) {
    for p in 0..4u32 {
        let c = r0 + p * 2;
        let pair = format!("%rd_v{p}");
        body.emit(Line::instruction(Typed::Pack {
            wide: true, dst: pair.as_str().into(), srcs: vec![format!("{bank}{c}").into(), format!("{bank}{}", c + 1).into()],
        }));
        let shift = vreg_op(lse[p as usize]);
        body.emit(match scale2 {
            Some(scale) => Line::scalar(Alu::FmaF32x2, &pair, [vreg_op(&pair), vreg_op(scale), shift]),
            None => Line::scalar(Alu::AddF32x2, &pair, [vreg_op(&pair), shift]),
        });
    }
    if let Some(lt) = lt {
        for (p, r) in lt.into_iter().enumerate() {
            body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(r)]));
        }
    }
    for p in 0..4u32 {
        let c = r0 + p * 2;
        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("{bank}{c}").into(), format!("{bank}{}", c + 1).into()], src: format!("%rd_v{p}").into() }));
    }
    for i in 0..8u32 {
        body.emit(Line::scalar(ex2, &format!("{bank}{}", r0 + i), [vreg_op(&format!("{bank}{}", r0 + i))]));
    }
}

/// A statistics panel is two 128-bit transfers, either four
/// individual floats or two packed float pairs per transfer.
fn load_statistics(body: &mut impl ins::EmitPtx, ty: PtxTy, bank: &str, base: &str, first: u32) {
    let lanes = if ty == PtxTy::F32 { 4 } else { 2 };
    for half in 0..2 {
        let dst = (0..lanes).map(|i| format!("{bank}{}", half * lanes + i).into()).collect();
        body.emit(Line::instruction(Typed::Load {
            space: ins::Space::Shared, ty, dst, addr: (base, 4 * (first + half * 4)).into(),
        }));
    }
}

fn emit_column_stats_preload(body: &mut Vec<Line>, spec: &Reduction<'_>, col8: u32) {
    if spec.transform.saturation.is_none() {
        load_statistics(body, PtxTy::B64, "%rd_l", "%r_st_addr", col8);
        if spec.residual {
            load_statistics(body, PtxTy::B64, "%rd_lt", "%r_st_addr", col8 + 128);
        }
    }
}
fn emit_paired_chunks(
    body: &mut Vec<Line>,
    spec: &Reduction<'_>,
    ex2: Alu,
    tag: &str,
    waits: &mut Vec<Line>, peer: bool,
) {
    emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 0, 32, ("%f_s", 0));
    emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 0, 32, ("%f_dp", 0));
    emit_column_stats_preload(body, spec, 0);
    cute::emit_tcgen05_wait_ld(body);
    for ch in 0..2u32 {
        let col_base = ch * 16;
        if ch > 0 {
            emit_column_stats_preload(body, spec, col_base);
        }
        for half in 0..2u32 {
            let reg_off = col_base + half * 8;
            let col8 = col_base + half * 8;
            let skip_mask = format!("L_{tag}_NOMASK_{ch}_{half}");
            emit_column_8col_alu(body, spec, ex2, "%r_q_half", reg_off, col8, Some(&skip_mask));
            if half == 0 {
                emit_column_stats_preload(body, spec, col_base + 8);
            }
            for p in 0..4u32 {
                body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{p}"), [vreg_op(&format!("%f_p{}", p * 2 + 1)), vreg_op(&format!("%f_p{}", p * 2))]));
                body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_ds{p}"), [vreg_op(&format!("%f_s{}", reg_off + p * 2 + 1)), vreg_op(&format!("%f_s{}", reg_off + p * 2))]));
            }
            if ch == 0 && half == 0 {
                body.append(waits);
            }
            let swz_reg = if col8 == 0 {
                "%r_row_swz"
            } else {
                body.emit(Line::scalar(Alu::XorB32, "%r_swz", [vreg_op("%r_row_swz"), imm((col8 * 2) as u64)]));
                "%r_swz"
            };
            let store = |bank: &str, space, addr: &str| Typed::Store {
                space, ty: PtxTy::B32, addr: addr.into(),
                src: (0..4).map(|i| vreg_op(&format!("{bank}{i}"))).collect(),
            };
            for (base, bank) in [("%r_p_st_base", "%r_p"), ("%r_ds_st_base", "%r_ds")] {
                body.emit(Line::scalar(Alu::AddU32, "%r_p_off", [vreg_op(base), vreg_op(swz_reg)]));
                body.emit(Line::instruction(store(bank, ins::Space::Shared, "%r_p_off")));
            }
            if peer {
                body.emit_all([
                    Line::guarded("%p_same_cta", false, Typed::Scalar {
                        op: Alu::AddU32, dst: "%r_p_off".into(), srcs: vec![vreg_op("%r_ds_dq_local"), vreg_op(swz_reg)],
                    }),
                    Line::guarded("%p_same_cta", false, store("%r_ds", ins::Space::Shared, "%r_p_off")),
                    Line::guarded("%p_peer_cta", false, Typed::Scalar {
                        op: Alu::CvtU64U32, dst: "%rd_p_peer".into(), srcs: vec![vreg_op(swz_reg)],
                    }),
                    Line::guarded("%p_peer_cta", false, Typed::Scalar {
                        op: Alu::AddU64, dst: "%rd_p_peer".into(), srcs: vec![vreg_op("%rd_ds_dq_peer"), vreg_op("%rd_p_peer")],
                    }),
                    Line::guarded("%p_peer_cta", false, store("%r_ds", ins::Space::SharedCluster, "%rd_p_peer")),
                ]);
            }
        }
    }
}
/// The softmax Jacobian vanishes on a singleton visible interval.
fn zero_singleton_gradient(body: &mut Vec<Line>, mask: TileMask, base: &str, col: u32, grad: &str) {
    match mask {
        TileMask::Full => body.emit(Line::guarded("%p_any_sg", false, Typed::Scalar { op: Alu::MovF32, dst: grad.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] })),
        TileMask::LowerTriangle => {
            let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
            body.emit(Line::guarded(pred, false, Typed::Scalar { op: Alu::MovF32, dst: grad.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        }
        TileMask::LowerBand { width: 1 } => body.emit(Line::scalar(Alu::MovF32, grad, [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
        TileMask::LowerBand { .. } => body.emit_all([
            Line::scalar(Alu::AddU32, "%r_vm_t", [vreg_op(base), imm(col as u64)]),
            Line::scalar(Alu::SetpEqU32, "%p_m2", [vreg_op("%r_vm_t"), imm(0)]),
            Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_kv_le1")]),
            Line::scalar(Alu::SetpGeU32, "%p_mask", [vreg_op("%r_vm_t"), vreg_op("%r_sg_cut")]),
            Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
            Line::scalar(Alu::SelpF32, grad, [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(grad), vreg_op("%p_m2")]),
        ]),
    }
}

fn emit_masked_gradient_pair(body: &mut Vec<Line>, p: u32, c0: u32) {
    let c1 = c0 + 1;
    body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec!["%f_tmp".into(), "%f_t".into()], src: format!("%rd_l{p}").into() }));
    body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_s{c0}").into(), format!("%f_s{c1}").into()], src: format!("%rd_v{p}").into() }));
    body.emit(Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{c0}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c0}")), vreg_op("%p_m2")]));
    body.emit(Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_t"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{c1}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c1}")), vreg_op("%p_m2")]));
}

fn mask_probability(body: &mut impl crate::codegen::inst::EmitPtx, col: u32, lane: u32) {
    let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
    let value = format!("%f_p{lane}");
    body.emit(Line::scalar(Alu::AndB32, "%r_vm_t", [vreg_op(word), imm(1 << (col & 31))]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_mask", [vreg_op("%r_vm_t"), imm(0)]));
    body.emit(Line::scalar(Alu::SelpF32, &value, [vreg_op(&value), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op("%p_mask")]));
}

/// Apply visibility and singleton-gradient masking to an eight-column panel.
fn emit_column_mask_8col(
    body: &mut Vec<Line>,
    spec: &Reduction<'_>,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
) {
    for i in 0..8u32 {
        let col = col8 + i;
        mask_probability(body, col, i);
        if spec.transform.zero_singleton {
            zero_singleton_gradient(body, spec.axes.mask, q_base_reg, col, &format!("%f_dp{}", reg_off + i));
        }
    }
}

/// Reconstruct eight probabilities and their gradients from interleaved row statistics.
/// When no scalar softcap derivative is needed, pack each pair into one f32x2 operation.
fn emit_column_8col_alu(
    body: &mut Vec<Line>,
    spec: &Reduction<'_>,
    ex2: Alu,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
    skip_mask_lbl: Option<&str>,
) {
    if spec.transform.saturation.is_none() {
        for p in 0..4u32 {
            let c = reg_off + p * 2;
            body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::FmaF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op("%rd_scale2"), vreg_op(&format!("%rd_l{p}"))]));
        }
        // `%rd_l0..3` are dead; issue negated `D` loads early to hide SMEM latency behind `lse_tail` + `ex2`.
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_l0".into(), "%rd_l1".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + col8 * 4) as i64 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_l2".into(), "%rd_l3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + (col8 + 4) * 4) as i64 } }));
        if spec.residual {
            for p in 0..4u32 {
                body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(&format!("%rd_lt{p}"))]));
            }
        }
        for p in 0..4u32 {
            body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_p{}", p * 2).into(), format!("%f_p{}", p * 2 + 1).into()], src: format!("%rd_v{p}").into() }));
        }
        for i in 0..8u32 {
            body.emit(Line::scalar(ex2, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}"))]));
        }
        for p in 0..4u32 {
            let c = reg_off + p * 2;
            body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()] }));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(&format!("%rd_l{p}"))]));
        }
        if let Some(skip_lbl) = skip_mask_lbl {
            body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
            if spec.transform.zero_singleton {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()], src: format!("%rd_v{p}").into() }));
                }
            }
            emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
            if spec.transform.zero_singleton {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()] }));
                }
            }
            body.emit(Line::Label(skip_lbl.to_string()));
        }
        for p in 0..4u32 {
            body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_l{p}").into(), srcs: vec![format!("%f_p{}", p * 2).into(), format!("%f_p{}", p * 2 + 1).into()] }));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_l{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op("%rd_scale_ln2")]));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op(&format!("%rd_v{p}"))]));
        }
        for p in 0..4u32 {
            emit_masked_gradient_pair(body, p, reg_off + p * 2);
        }
        return;
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into(), "%f_l2".into(), "%f_l3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (col8 * 4) as i64 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l4".into(), "%f_l5".into(), "%f_l6".into(), "%f_l7".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: ((col8 + 4) * 4) as i64 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_d0".into(), "%f_d1".into(), "%f_d2".into(), "%f_d3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + col8 * 4) as i64 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_d4".into(), "%f_d5".into(), "%f_d6".into(), "%f_d7".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + (col8 + 4) * 4) as i64 } }));
    if spec.residual {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt0".into(), "%f_lt1".into(), "%f_lt2".into(), "%f_lt3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (512 + col8 * 4) as i64 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt4".into(), "%f_lt5".into(), "%f_lt6".into(), "%f_lt7".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (512 + (col8 + 4) * 4) as i64 } }));
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_s{c}"), [vreg_op(&format!("%f_s{c}")), vreg_op("%f_scale")]));
        emit_softcap_z(body, spec.transform.saturation == Some(true), &format!("%f_s{c}"), "%f_sc_z");
        emit_softcap_from_z_f32(
            body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.transform.saturation == Some(true),
        );
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_s{c}")), vreg_op(&format!("%f_l{i}"))]));
        if spec.residual {
            body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_lt{i}"))]));
        }
        body.emit(Line::scalar(ex2, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}"))]));
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_dp{c}"), [vreg_op(&format!("%f_dp{c}")), vreg_op(&format!("%f_d{i}"))]));
    }
    if let Some(skip_lbl) = skip_mask_lbl {
        body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
        emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
        body.emit(Line::Label(skip_lbl.to_string()));
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_dcap{i}"))]));
        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_scale_ln")]));
        body.emit(Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MulF32, &format!("%f_s{c}"), [vreg_op("%f_tmp"), vreg_op(&format!("%f_dp{c}"))]));
        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c}")), vreg_op("%p_m2")]));
    }
}

type StatAddress = Option<RingBinding>;
type PairedStores = (u32, u32, Option<u32>);

pub(super) fn emit_fragment_reduction(
    body: &mut Vec<Line>,
    spec: &Reduction<'_>,
    (kind, op_idx, src_v, dst_v): (ReduceKind, usize, &TensorView, &TensorView),
    (p_view_info, reg_width): (Option<(BufferId, ScalarDType)>, Option<u32>),
    [s_slice, aux_slice, dst_slice, saved_slice]: [Option<&TmemSlice>; 4],
    (lse_ring, lse_tail_ring, d_ring): (
        StatAddress,
        StatAddress,
        StatAddress,
    ),
    (pair_smem_dsts, mut publish_waits, sparse_bits): (
        Option<PairedStores>, Vec<Line>, bool,
    ),
) -> Result<(), ScheduleLowerError> {
    let emit_stats_addr =
        |body: &mut Vec<Line>, dst_reg: &str, info: StatAddress, add_off: Option<&str>| {
            let binding = info.ok_or_else(|| ScheduleLowerError::Emit(format!("missing statistics for {dst_reg}")))?;
            binding.address(body, dst_reg);
            if let Some(off_reg) = add_off {
                body.emit(Line::scalar(Alu::AddU32, dst_reg, [vreg_op(dst_reg), vreg_op(off_reg)]));
            }
            Ok::<_, ScheduleLowerError>(())
        };
    let emit_stats_wg_addr = |body: &mut Vec<Line>, dst_reg: &str, info: StatAddress| {
        emit_stats_addr(body, dst_reg, info, None)?;
        body.emit(Line::scalar(Alu::SelpU32, "%r_step_a", [imm(256), imm(0), vreg_op("%p_is_wg1")]));
        body.emit(Line::scalar(Alu::AddU32, dst_reg, [vreg_op(dst_reg), vreg_op("%r_step_a")]));
        Ok::<_, ScheduleLowerError>(())
    };
    let ex2 = Alu::ex2(spec.accurate);
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    let req_sl = |sl: Option<&TmemSlice>, msg: &str| sl.map(|s| s.start).ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    match kind {
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Recompute { save: None, .. }, .. } => {
            let (s_col, dp_col, ds_col) = (
                req_sl(s_slice, "pullback requires TMEM src slice")?,
                req_sl(aux_slice, "pullback requires TMEM dp_view slice")?,
                req_sl(dst_slice, "pullback requires TMEM dst slice")?,
            );
            let fast_vis = spec.transform.vector_mask;
            let dq_unmasked = fast_vis && !spec.sparse;
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
            let predicate = spec.transform.predicate.as_ref().ok_or_else(||
                ScheduleLowerError::Emit(format!("missing row predicate for {op_idx}")))?;
            (predicate.begin)(body, op_idx);
            if dq_unmasked {
                emit_warp_all_visible(body);
            }
            for half in 0..2u32 {
                let col_base = half * 32;
                emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 32, ("%f_s", 0));
                emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 32, ("%f_dp", 0));
                cute::emit_tcgen05_wait_ld(body);
                for g8 in 0..4u32 {
                    let (r0, c8) = (g8 * 8, col_base + g8 * 8);
                    emit_f32x2_scale_ex2_8(body, "%f_s", r0, Some("%rd_dq_sc2"), ["%rd_dq_nlse2"; 4], spec.residual.then_some(["%rd_dq_nlt2"; 4]), ex2);
                    for p in 0..4u32 {
                        let c = r0 + p * 2;
                        body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()] }));
                        body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op("%rd_dq_nd2")]));
                    }
                    if dq_unmasked {
                        body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: format!("L_TDQ_NM_{op_idx}_{half}_{g8}") }));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        if !fast_vis {
                            body.emit(Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op("%r_kv_base"), imm(col as u64)]));
                        }
                        (predicate.element)(body, col);
                    }
                    if dq_unmasked {
                        body.emit(Line::Label(format!("L_TDQ_NM_{op_idx}_{half}_{g8}")));
                    }
                    for p in 0..4u32 {
                        let (c0, c1) = (r0 + p * 2, r0 + p * 2 + 1);
                        body.emit(Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_t".into(), srcs: vec![format!("%f_s{c0}").into(), format!("%f_s{c1}").into()] }));
                        body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op("%rd_dq_t"), vreg_op(&format!("%rd_v{p}"))]));
                        body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op("%rd_dq_scln2")]));
                        body.emit(Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op(&format!("%f_s{c0}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::SetpEqF32, "%p_mask", [vreg_op(&format!("%f_s{c1}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_s{c0}").into(), format!("%f_s{c1}").into()], src: format!("%rd_v{p}").into() }));
                        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{c0}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c0}")), vreg_op("%p_m2")]));
                        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{c1}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c1}")), vreg_op("%p_mask")]));
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 16 + g8 * 4 + p), [vreg_op(&format!("%f_s{c1}")), vreg_op(&format!("%f_s{c0}"))]));
                    }
                }
            }
            let row = if s_col == ds_col {
                "%r_tmem_s_row"
            } else {
                emit_tmem_row_at(body, "%r_tmem_col", ds_col, false);
                "%r_tmem_col"
            };
            cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, row, &r_p32_ref);
            cute::emit_tcgen05_wait_st(body);
        }
        ReduceKind::Normalize { .. } if s_slice.is_none() => {
            let block_q = reg_width.ok_or_else(|| ScheduleLowerError::Emit("missing score register bank".into()))?;
            let s_groups = block_q / 8;
            let source = format!("%f_rv{}_", src_v.id);
            let s_bank = if dst_v.dtype == ScalarDType::F32 { format!("%f_rv{}_", dst_v.id) } else { source.clone() };
            emit_stats_addr(body, "%r_lse_addr", lse_ring, Some("%r_q_col_off"))?;
            if spec.residual {
                emit_stats_addr(body, "%r_lt_addr", lse_tail_ring, Some("%r_q_col_off"))?;
            }
            let emit_body = |body: &mut Vec<Line>, masked: bool| {
                for g in 0..s_groups {
                    let (r0, off) = (g * 4, g * 32);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into()], addr: ins::Addr { base: vreg_op("%r_lse_addr"), offset: off as i64 } }));
                    if spec.residual {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt0".into(), "%f_lt1".into()], addr: ins::Addr { base: vreg_op("%r_lt_addr"), offset: off as i64 } }));
                    }
                    for (i, lse_r, lt_r, k_reg, col_d) in [
                        (r0, "%f_l0", "%f_lt0", "%r_kv_tok0", 0u32),
                        (r0 + 1, "%f_l1", "%f_lt1", "%r_kv_tok0", 1),
                        (r0 + 2, "%f_l0", "%f_lt0", "%r_kv_tok1", 0),
                        (r0 + 3, "%f_l1", "%f_lt1", "%r_kv_tok1", 1),
                    ] {
                        body.emit(Line::scalar(Alu::FmaF32, &format!("{s_bank}{i}"), [vreg_op(&format!("{source}{i}")), vreg_op("%f_scale"), vreg_op(lse_r)]));
                        if spec.residual {
                            body.emit(Line::scalar(Alu::AddF32, &format!("{s_bank}{i}"), [vreg_op(&format!("{s_bank}{i}")), vreg_op(lt_r)]));
                        }
                        body.emit(Line::scalar(ex2, &format!("{s_bank}{i}"), [vreg_op(&format!("{s_bank}{i}"))]));
                        if masked {
                            body.emit(Line::scalar(Alu::ShrU32, "%r_step_a", [vreg_op("%r_q_col_off"), imm(2)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), imm((g * 8 + col_d) as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q_tok"), vreg_op("%r_step_a")]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_mask", [vreg_op(k_reg), vreg_op("%r_seq_kv")]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]));
                            match spec.axes.mask {
                                TileMask::Full => {}
                                TileMask::LowerTriangle => body.emit_all([
                                    Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op(k_reg), vreg_op("%r_q_tok")]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                                ]),
                                TileMask::LowerBand { width: window_size } => body.emit_all([
                                    Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op(k_reg), vreg_op("%r_q_tok")]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                                    Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_q_tok"), vreg_op(k_reg)]),
                                    Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_step_a"), imm(window_size as u64)]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                                ]),
                            }
                            body.emit(Line::scalar(Alu::SelpF32, &format!("{s_bank}{i}"), [vreg_op(&format!("{s_bank}{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_mask")]));
                        }
                    }
                }
            };
            let (l_mask, l_pack) = (format!("L_HP1_MASK_{op_idx}"), format!("L_HP1_PACK_{op_idx}"));
            emit_whole_tile_pred(body, spec);
            body.emit(Line::guarded("%p_whole", true, Typed::Bra { target: l_mask.to_string() }));
            emit_body(body, false);
            body.emit(Line::instruction(Typed::Bra { target: l_pack.to_string() }));
            body.emit(Line::Label(l_mask.to_string()));
            emit_body(body, true);
            body.emit(Line::Label(l_pack.to_string()));
            if dst_v.dtype == ScalarDType::Bf16 {
                emit_pack_bf16_quads(body, block_q, &s_bank, &format!("%r_rv{}_", dst_v.id));
            }
        }
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Saved(_), .. } if s_slice.is_none() => {
            let block_q = reg_width.ok_or_else(|| ScheduleLowerError::Emit("missing score register bank".into()))?;
            let s_groups = block_q / 8;
            let (dp_bank, dst_bank) = (format!("%f_rv{}_", src_v.id), format!("%r_rv{}_", dst_v.id));
            let (p_vid, p_dt) = p_view_info.ok_or_else(|| ScheduleLowerError::Emit("register pullback requires p_view".into()))?;
            let unpack_p = p_dt != ScalarDType::F32;
            let p_bank = format!("%{}_rv{p_vid}_", if unpack_p { "r" } else { "f" });
            emit_stats_addr(body, "%r_d_addr", d_ring, Some("%r_q_col_off"))?;
            if spec.transform.zero_singleton && !unpack_p {
                emit_whole_tile_pred(body, spec);
            }
            for g in 0..s_groups {
                let r0 = g * 4;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into()], addr: ins::Addr { base: vreg_op("%r_d_addr"), offset: (g * 32) as i64 } }));
                for (pair_idx, (i0, i1)) in [(r0, r0 + 1), (r0 + 2, r0 + 3)].into_iter().enumerate() {
                    if unpack_p {
                        let pr = 2 * g + pair_idx as u32;
                        body.emit(Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op(&format!("{p_bank}{pr}")), imm(16)]));
                        body.emit(Line::scalar(Alu::MovB32, "%f_lt0", [vreg_op("%r_step_a")]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_step_b", [vreg_op(&format!("{p_bank}{pr}")), ins::Operand::Imm(ins::Imm::Hex(0xffff0000))]));
                        body.emit(Line::scalar(Alu::MovB32, "%f_lt1", [vreg_op("%r_step_b")]));
                    }
                    for (i, d_r, p_reg, col_d) in [(i0, "%f_l0", "%f_lt0", 0u32), (i1, "%f_l1", "%f_lt1", 1u32)] {
                        body.emit(Line::scalar(Alu::AddF32, &format!("{dp_bank}{i}"), [vreg_op(&format!("{dp_bank}{i}")), vreg_op(d_r)]));
                        if spec.transform.zero_singleton {
                            let skip = format!("L_HP2_SG_{op_idx}_{g}_{i}");
                            body.emit(Line::guarded("%p_whole", false, Typed::Bra { target: skip.to_string() }));
                            match spec.axes.mask {
                                TileMask::Full => body.emit(Line::guarded("%p_kv_le1", false, Typed::Scalar { op: Alu::MovF32, dst: format!("{dp_bank}{i}").into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] })),
                                TileMask::LowerBand { width: 1 } => body.emit(Line::scalar(Alu::MovF32, &format!("{dp_bank}{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
                                TileMask::LowerTriangle | TileMask::LowerBand { .. } => {
                                    body.emit(Line::scalar(Alu::ShrU32, "%r_step_a", [vreg_op("%r_q_col_off"), imm(2)]));
                                    body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), imm((g * 8 + col_d) as u64)]));
                                    body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q_tok"), vreg_op("%r_step_a")]));
                                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_m2", [vreg_op("%r_q_tok"), imm(0)]));
                                    body.emit(Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_kv_le1")]));
                                    if matches!(spec.axes.mask, TileMask::LowerBand { .. }) {
                                        body.emit(Line::scalar(Alu::SetpGeU32, "%p_mask", [vreg_op("%r_q_tok"), vreg_op("%r_sg_cut")]));
                                        body.emit(Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]));
                                    }
                                    body.emit(Line::guarded("%p_m2", false, Typed::Scalar { op: Alu::MovF32, dst: format!("{dp_bank}{i}").into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                                }
                            }
                            body.emit(Line::Label(skip.to_string()));
                        }
                        let prob = if unpack_p { p_reg.to_owned() } else { format!("{p_bank}{i}") };
                        body.emit(Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op(&prob), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_dq_add0", [vreg_op(&prob), vreg_op("%f_scale_ln")]));
                        body.emit(Line::scalar(Alu::MulF32, &format!("{dp_bank}{i}"), [vreg_op("%f_dq_add0"), vreg_op(&format!("{dp_bank}{i}"))]));
                        body.emit(Line::scalar(Alu::SelpF32, &format!("{dp_bank}{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("{dp_bank}{i}")), vreg_op("%p_m2")]));
                    }
                }
            }
            emit_pack_bf16_quads(body, block_q, &dp_bank, &dst_bank);
        }
        ReduceKind::Normalize { .. } => {
            let s_col = req_sl(s_slice, "normalization requires TMEM src slice")?;
            let dst = dst_slice.ok_or_else(|| ScheduleLowerError::Emit("missing normalization output".into()))?;
            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_wg_q_off")]));
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_column_mask(body, spec, "%r_q_tok", 64);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring)?;
            if spec.residual {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring)?;
            }
            emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 0, 32, ("%f_p", 0));
            for half in 0..2u32 {
                let col_base = half * 32;
                cute::emit_tcgen05_wait_ld(body);
                if half == 0 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 32, 32, ("%f_p", 32));
                }
                for g8 in 0..4u32 {
                    let c8 = col_base + g8 * 8;
                    load_statistics(body, PtxTy::B64, "%rd_l", "%r_lse_addr", c8);
                    if spec.residual {
                        load_statistics(body, PtxTy::B64, "%rd_lt", "%r_lt_addr", c8);
                    }
                    emit_f32x2_scale_ex2_8(body, "%f_p", c8, Some("%rd_scale2"), ["%rd_l0", "%rd_l1", "%rd_l2", "%rd_l3"], spec.residual.then_some(["%rd_lt0", "%rd_lt1", "%rd_lt2", "%rd_lt3"]), ex2);
                    let skip_lbl = format!("L_128_PM_{op_idx}_{half}_{g8}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    for i in 0..8u32 {
                        let col = c8 + i;
                        mask_probability(body, col, col);
                    }
                    body.emit(Line::Label(skip_lbl.to_string()));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 16 + g8 * 4 + p), [vreg_op(&format!("%f_p{}", c + 1)), vreg_op(&format!("%f_p{c}"))]));
                    }
                }
            }
            emit_packed_store(body, dst, (s_col, "%r_tmem_s_row"), 0, &r_p32_ref);
            cute::emit_tcgen05_wait_st(body);
        }
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Saved(_), .. } => {
            let dp_col = req_sl(s_slice, "pullback requires TMEM dp slice")?;
            let dst = dst_slice.ok_or_else(|| ScheduleLowerError::Emit("missing pullback output".into()))?;
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_stats_wg_addr(body, "%r_d_addr", d_ring)?;
            // One dP vector matches one eight-column statistics panel.
            // Issue its successor while evaluating the current pullback.
            emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 0, 8, ("%f_s", 0));
            for c8 in (0..64u32).step_by(8) {
                cute::emit_tcgen05_wait_ld(body);
                if c8 + 8 < 64 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", c8 + 8, 8, ("%f_s", c8 + 8));
                }
                load_statistics(body, PtxTy::B64, "%rd_l", "%r_d_addr", c8);
                for p in 0..4u32 {
                    let c = c8 + p * 2;
                    body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }));
                    body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(&format!("%rd_l{p}"))]));
                }
                if spec.transform.zero_singleton {
                    let skip_lbl = format!("L_128_SG_{op_idx}_{c8}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()], src: format!("%rd_v{p}").into() }));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        zero_singleton_gradient(body, spec.axes.mask, "%r_q_tok", col, &format!("%f_s{col}"));
                    }
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }));
                    }
                    body.emit(Line::Label(skip_lbl.to_string()));
                }
                for p in 0..4u32 {
                    let c0 = c8 + p * 2;
                    let c1 = c0 + 1;
                    body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_l{p}").into(), srcs: vec![format!("%f_p{c0}").into(), format!("%f_p{c1}").into()] }));
                    body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_l{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op("%rd_scale_ln2")]));
                    body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op(&format!("%rd_v{p}"))]));
                    emit_masked_gradient_pair(body, p, c0);
                    body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", c8 / 2 + p), [vreg_op(&format!("%f_s{c1}")), vreg_op(&format!("%f_s{c0}"))]));
                }
            }
            emit_packed_store(body, dst, (dp_col, "%r_tmem_dp_row"), 0, &r_p32_ref);
            cute::emit_tcgen05_wait_st(body);
        }
        ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute { save: Some(ProbabilityStore { tmem: None, turn, .. }), .. },
            dst_tmem_slice: None, ..
        } => {
            let (s_col, dp_col) = (
                req_sl(s_slice, "Pair pullback requires TMEM s slice")?,
                req_sl(aux_slice, "Pair pullback requires TMEM dp slice")?,
            );
            let (p_off, ds_off, ds_dq_off) = pair_smem_dsts.ok_or_else(|| ScheduleLowerError::Emit("Pair pullback requires SMEM p/ds offsets".into()))?;
            emit_stats_addr(body, "%r_st_addr", lse_ring, None)?;
            body.emit(Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op("%r_half"), imm(7)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_st_addr", [vreg_op("%r_st_addr"), vreg_op("%r_step_a")]));
            if turn == FragmentTurn::Alternating {
                body.emit(Line::scalar(Alu::AddU32, "%r_tmem_s_row", [vreg_op("%r_tmem_row"), vreg_op("%r_tmem")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tmem_s_row", [vreg_op("%r_turn"), imm(64), vreg_op("%r_tmem_s_row")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmem_dp_row", [vreg_op("%r_tmem_s_row"), imm(dp_col as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmem_s_row", [vreg_op("%r_tmem_s_row"), imm(s_col as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_p_st_base", [vreg_op("%r_turn"), imm(16384), vreg_op("%r_smem")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_ds_st_base", [vreg_op("%r_p_st_base"), imm(ds_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_p_st_base", [vreg_op("%r_p_st_base"), imm(p_off as u64)]));
            } else {
                emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
                emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
                body.emit(Line::scalar(Alu::AddU32, "%r_p_st_base", [vreg_op("%r_smem"), imm(p_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_ds_st_base", [vreg_op("%r_smem"), imm(ds_off as u64)]));
            }
            let q_turn = if turn == FragmentTurn::Fixed(1) {
                body.emit(Line::scalar(Alu::AddU32, "%r_q_turn", [vreg_op("%r_q"), imm(64)]));
                "%r_q_turn"
            } else {
                "%r_q"
            };
            if let (Some(_), FragmentTurn::Fixed(turn_mode)) = (ds_dq_off, turn) {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_same_cta", [vreg_op("%r_rank"), imm(turn_mode as u64)]));
                body.emit(Line::scalar(Alu::NotPred, "%p_peer_cta", [vreg_op("%p_same_cta")]));
            }
            if !(turn == FragmentTurn::Alternating && sparse_bits) {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_q_half", [vreg_op("%r_half"), imm(32), vreg_op(q_turn)]));
                emit_column_mask(body, spec, "%r_q_half", 32);
            }
            emit_paired_chunks(body, spec, ex2, &format!("P2J_{op_idx}"), &mut publish_waits, ds_dq_off.is_some());
        }
        ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute { save: Some(ProbabilityStore { tmem: Some(_), .. }), .. },
            dst_tmem_slice: Some(_), ..
        } => {
            let (s_col, dp_col) = (
                req_sl(s_slice, "pullback requires TMEM s slice")?,
                req_sl(aux_slice, "pullback requires TMEM dp slice")?,
            );
            let (Some(saved), Some(gradient)) = (saved_slice, dst_slice) else {
                return Err(ScheduleLowerError::Emit("pullback requires both TMEM destinations".into()));
            };
            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_wg_q_off")]));
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_column_mask(body, spec, "%r_q_tok", 64);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring)?;
            if spec.residual {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring)?;
            }
            emit_stats_wg_addr(body, "%r_d_addr", d_ring)?;
            for ch in 0..4u32 {
                let col_base = ch * 16;
                emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", 0));
                emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 16, ("%f_dp", 0));
                cute::emit_tcgen05_wait_ld(body);
                for half in 0..2u32 {
                    let (c8, r0) = (col_base + half * 8, half * 8);
                    load_statistics(body, PtxTy::F32, "%f_l", "%r_lse_addr", c8);
                    load_statistics(body, PtxTy::F32, "%f_d", "%r_d_addr", c8);
                    if spec.residual {
                        load_statistics(body, PtxTy::F32, "%f_lt", "%r_lt_addr", c8);
                    }
                    for i in 0..8u32 {
                        let c = r0 + i;
                        body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_s{c}"), [vreg_op(&format!("%f_s{c}")), vreg_op("%f_scale")]));
                        emit_softcap_z(body, spec.transform.saturation == Some(true), &format!("%f_s{c}"), "%f_sc_z");
                        emit_softcap_from_z_f32(body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.transform.saturation == Some(true));
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_s{c}")), vreg_op(&format!("%f_l{i}"))]));
                        if spec.residual {
                            body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_lt{i}"))]));
                        }
                        body.emit(Line::scalar(ex2, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}"))]));
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_dp{c}"), [vreg_op(&format!("%f_dp{c}")), vreg_op(&format!("%f_d{i}"))]));
                    }
                    let skip_lbl = format!("L_128_SCNM_{op_idx}_{ch}_{half}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    emit_column_mask_8col(body, spec, "%r_q_tok", r0, c8);
                    body.emit(Line::Label(skip_lbl.to_string()));
                    for i in 0..8u32 {
                        let c = r0 + i;
                        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_dcap{i}"))]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_scale_ln")]));
                        body.emit(Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::MulF32, &format!("%f_s{c}"), [vreg_op("%f_tmp"), vreg_op(&format!("%f_dp{c}"))]));
                        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c}")), vreg_op("%p_m2")]));
                    }
                    if ch > 0 && half == 0 {
                        cute::emit_tcgen05_wait_st(body);
                    }
                    for p in 0..4u32 {
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 4 + p), [vreg_op(&format!("%f_p{}", p * 2 + 1)), vreg_op(&format!("%f_p{}", p * 2))]));
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", 8 + half * 4 + p), [vreg_op(&format!("%f_s{}", r0 + p * 2 + 1)), vreg_op(&format!("%f_s{}", r0 + p * 2))]));
                    }
                }
                for (slice, src, reg, values) in [
                    (saved, s_col, "%r_tmem_s_row", &r_p32_ref[..8]),
                    (gradient, dp_col, "%r_tmem_dp_row", &r_p32_ref[8..16]),
                ] {
                    emit_packed_store(body, slice, (src, reg), ch * 8, values);
                }
            }
            cute::emit_tcgen05_wait_st(body);
        }
        _ => return Err(ScheduleLowerError::UnsupportedFeature(format!("op {op_idx}: unexpected fragment reduce kind {kind:?}"))),
    }
    Ok(())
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
    fn dynamic_rows_carry_each_statistic_across_a_partial_replay() {
        use rime_schedule::dynamic_work::{DynamicWorkHeader, WorkLaunch};
        use rime_schedule::tile_graph::{
            RowInputAxis, RowPersistentReduceConfig, build_tiled_row_persistent_reduce_program,
        };
        use crate::codegen::machine::launch::{f32_bytes, read_f32s};
        let mut first = Builder::new(2);
        let x = first.side(Dtype::F32, Index::ELEMENT).unwrap();
        let x2 = first.binary(Binary::Mul, x, x).unwrap();
        let x3 = first.binary(Binary::Mul, x2, x).unwrap();
        for v in [x, x2, x3] {
            first.output(v, Dtype::F32).unwrap();
        }
        let mut second = Builder::new(5);
        let sums = [0, 1, 2].map(|i| second.lane(i).unwrap());
        let sum = second.binary(Binary::Add, sums[0], sums[1]).unwrap();
        let total = second.binary(Binary::Add, sum, sums[2]).unwrap();
        second.output(total, Dtype::F32).unwrap();
        let tiled = build_tiled_row_persistent_reduce_program(RowPersistentReduceConfig {
            name: "row_moments".into(), variant: LaunchVariant::Main,
            block_threads: 64, min_cta_per_sm: 1, row_width_hint: 67, accurate: false, uses_pdl: false,
            num_row_reds: 3, carried_count: 0,
            pass1_program: first.finish().unwrap().canonical(), pass1_side_indices: vec![0],
            pass2_program: second.finish().unwrap().canonical(), pass2_side_indices: vec![],
            single_reg_pass2_program: String::new(), single_reg_pass2_side_indices: vec![],
            inputs: vec![(ScalarDType::F32, RowInputAxis::Elem2D)],
            outputs: vec![(ScalarDType::F32, RowOutputKind::Row)],
            stage_smem_bytes: 0, smem_bytes: 128, warp_per_row: false,
            single_reg_eligible: false, single_reg_col_align: 1, wpr_multi_elems: 0,
        }).unwrap();
        let launch = WorkLaunch::rows(std::num::NonZeroU32::MIN).active_only();
        let kernel = super::super::lower_tiled_schedule_for_work(&tiled, TargetSm::Sm103a, Some(launch), false).unwrap();
        assert!(kernel.abi.zeroed_ret_indices.is_empty());
        let p = &kernel.kernel.params;
        let mut out = vec![-1.0f32; 5 * 67];
        for (seq, n) in [5u32, 0, 1, 4, 2].into_iter().enumerate() {
            let mut header = DynamicWorkHeader::new();
            header.active_rows = n;
            let input: Vec<_> = (0..5*67).map(|i| ((i + seq) % 5) as f32).collect();
            let run = run_ptx_grid(&kernel.ptx_text, [2, 1], 64, kernel.smem_bytes,
                &[(p[0].name.as_str(), ParamVal::Buf(0)), (p[1].name.as_str(), ParamVal::Buf(1)),
                  (p[2].name.as_str(), ParamVal::U32(5)), (p[3].name.as_str(), ParamVal::U32(67)),
                  ("p_dyn_hdr", ParamVal::Buf(2))],
                vec![f32_bytes(&input), f32_bytes(&out), header.to_le_bytes().to_vec()]);
            for (row, src) in input.as_chunks::<67>().0.iter().take(n as usize).enumerate() {
                let sum = src.iter().map(|&x| x + x*x + x*x*x).sum::<f32>();
                out[row * 67..(row + 1) * 67].fill(sum);
            }
            assert_eq!(read_f32s(&run.buffers[1]), out);
        }
    }

    #[test]
    fn persistent_partials_check_warp_storage_and_walk_irregular_packs() {
        use rime_schedule::tile_graph::{
            RowInputAxis, RowPersistentReduceConfig, build_tiled_row_persistent_reduce_program,
        };
        use crate::codegen::machine::launch::{f32_bytes, read_f32s};
        let mut b = Builder::new(4);
        let x = b.side(Dtype::F32, Index::ELEMENT).unwrap();
        b.output(x, Dtype::F32).unwrap();
        let copy = b.finish().unwrap().canonical();
        let program = |cols, threads, elems, bytes| {
            build_tiled_row_persistent_reduce_program(RowPersistentReduceConfig {
                name: "column_partials".into(), variant: LaunchVariant::Backward,
                block_threads: threads, min_cta_per_sm: 1, row_width_hint: cols,
                accurate: false, uses_pdl: false, num_row_reds: 0, carried_count: 0,
                pass1_program: String::new(), pass1_side_indices: vec![],
                pass2_program: copy.clone(), pass2_side_indices: vec![0],
                single_reg_pass2_program: copy.clone(), single_reg_pass2_side_indices: vec![0],
                inputs: vec![(ScalarDType::F32, RowInputAxis::Elem2D)],
                outputs: vec![(ScalarDType::F32, RowOutputKind::ColPartial { period: 1 })],
                stage_smem_bytes: bytes, smem_bytes: bytes, warp_per_row: true,
                single_reg_eligible: true, single_reg_col_align: 1, wpr_multi_elems: elems,
            }).unwrap()
        };
        let plan = |cols, threads, elems, bytes| {
            NvidiaPtxLowerer.lower_tiled(&program(cols, threads, elems, bytes), &TargetSm::Sm103a)
        };
        assert!(plan(64, 64, 2, 128).is_err());
        for (cols, threads, elems, bytes) in [(96, 32, 0, 0), (32, 64, 1, 256), (64, 64, 2, 512)] {
            let kernel = plan(cols, threads, elems, bytes).unwrap();
            let p = &kernel.kernel.params;
            let input: Vec<_> = (0..3 * cols).map(|i| i as f32).collect();
            let run = run_ptx_grid(
                &kernel.ptx_text, [1, 1], threads, kernel.smem_bytes,
                &[(p[0].name.as_str(), ParamVal::Buf(0)), (p[1].name.as_str(), ParamVal::Buf(1)),
                  (p[2].name.as_str(), ParamVal::U32(3)), (p[3].name.as_str(), ParamVal::U32(cols))],
                vec![f32_bytes(&input), vec![0; cols as usize * 4]],
            );
            for (c, value) in read_f32s(&run.buffers[1]).into_iter().enumerate() {
                assert_eq!(value, (3 * (cols + c as u32)) as f32);
            }
            use rime_schedule::dynamic_work::{WorkLaunch, WorkSource, DynamicWorkHeader};
            for source in [WorkSource::Stage(0), WorkSource::RowReads(0)] {
                let launch = WorkLaunch::tiles(source).active_only();
                let bounded = super::super::lower_tiled_schedule_for_work(
                    &program(cols, threads, elems, bytes), TargetSm::Sm103a, Some(launch), false,
                ).unwrap();
                let mut hdr = DynamicWorkHeader::new();
                hdr.stage_tiles_capacity = 1;
                hdr.kv_active_slots = 1;
                hdr.row_kv_capacity = 1;
                hdr.row_kv_table = crate::codegen::machine::buffer_address(3);
                hdr.stage_tiles_table = hdr.row_kv_table;
                let out = run_ptx_grid(&bounded.ptx_text, [1, 1], threads, bounded.smem_bytes,
                    &[(p[0].name.as_str(), ParamVal::Buf(0)), (p[1].name.as_str(), ParamVal::Buf(1)),
                      (p[2].name.as_str(), ParamVal::U32(3)), (p[3].name.as_str(), ParamVal::U32(cols)),
                      ("p_dyn_hdr", ParamVal::Buf(2))],
                    vec![f32_bytes(&input), vec![0xad; cols as usize * 4], hdr.to_le_bytes().to_vec(),
                         [1u32, 0, 0].into_iter().flat_map(u32::to_le_bytes).collect()]);
                assert_eq!(read_f32s(&out.buffers[1]), input[..cols as usize]);
            }
        }
    }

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
