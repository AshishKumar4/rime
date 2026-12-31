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
    GridRemap, RowGridConfig, RowInputLayout, RowOutputKind, RowReduceMode, TileOpAttachment,
    TiledProgram, validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::VerifiedReport;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule,
    dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::emit::{
    Run, Site, col_vector_entries, defect, emit_load_col_entry_vec_aligned, emit_side_addr,
    emit_store, emit_where_preloaded_entries, held_over,
};
use crate::codegen::hooks::{
    Axis, Coordinate, Dtype, Extent, Index, Kind, Node, Program, buffer_dtype, side_specs,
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
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_block_reduce_f32_batch, emit_or_aligned_ptr,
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
    }
}

struct DecodedRowProgram {
    hooks_prog: Program,
    outputs: Vec<RowMapOut>,
    total_rowsums: usize,
    explicit_inputs: Vec<(ReductionIoDType, RowInputLayout)>,
    grid_cfg: RowGridConfig,
    row_width_hint: u32,
    extra_f32_scalars: u8,
    threads: u32,
    warps: u32,
    min_cta_per_sm: u32,
    accurate: bool,
    uses_pdl: bool,
}

fn expected_hoisted_hook_index(layout: RowInputLayout) -> Index {
    match layout {
        RowInputLayout::SiteRowScalar => Index::SCALAR,
        RowInputLayout::PartedElement { parts } => Index {
            group: false,
            row: Axis::Broadcast,
            col: Axis::Parts(parts),
        },
        _ => Index::COL,
    }
}

fn validate_row_input_layout(
    idx: usize,
    layout: RowInputLayout,
    sites: Option<u32>,
) -> Result<(), RowSpecError> {
    if sites == Some(0) {
        return Err(RowSpecError::ZeroRows);
    }
    if idx == 0 {
        match (sites.is_some(), layout) {
            (false, RowInputLayout::Element)
            | (true, RowInputLayout::Element | RowInputLayout::SharedSiteElement) => {}
            _ => return Err(RowSpecError::InvalidChainConfig),
        }
    }
    match layout {
        RowInputLayout::Element | RowInputLayout::ColBroadcast | RowInputLayout::SingletonRow => Ok(()),
        RowInputLayout::PeriodicRows { period } => {
            if period == 0 {
                Err(RowSpecError::ZeroPeriod)
            } else {
                Ok(())
            }
        }
        RowInputLayout::SharedSiteElement | RowInputLayout::SiteRowScalar => {
            if sites.is_some() {
                Ok(())
            } else {
                Err(RowSpecError::InvalidChainConfig)
            }
        }
        RowInputLayout::InnerSiteElement { total_sites, site_offset } => match sites {
            Some(s) if total_sites > 0 && site_offset.checked_add(s).is_some_and(|end| end <= total_sites) => Ok(()),
            _ => Err(RowSpecError::ZeroRows),
        },
        RowInputLayout::PartedElement { parts } => {
            if parts >= 2 {
                Ok(())
            } else {
                Err(RowSpecError::InvalidChainConfig)
            }
        }
    }
}

fn row_input_buffer_spec(
    idx: usize,
    io_dt: ReductionIoDType,
    layout: RowInputLayout,
    sites: Option<u32>,
    col_dim: DimConstraint,
) -> FormalBufferSpec {
    let d_any = DimConstraint::AnyPos;
    let mask = dtype_bit(io_to_buffer_dtype(io_dt));
    let (rank, dims) = match sites {
        None => {
            let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
            let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
            match layout {
                RowInputLayout::Element if idx == 0 => (2, [d_any, col_dim, d_any, d_any, d_any]),
                RowInputLayout::Element => (2, [eq_r, eq_c, d_any, d_any, d_any]),
                RowInputLayout::ColBroadcast => (1, [eq_c, d_any, d_any, d_any, d_any]),
                RowInputLayout::SingletonRow => (2, [DimConstraint::Fixed(1), eq_c, d_any, d_any, d_any]),
                RowInputLayout::PeriodicRows { period } => {
                    (2, [DimConstraint::Fixed(u64::from(period)), eq_c, d_any, d_any, d_any])
                }
                RowInputLayout::PartedElement { parts } => (
                    2,
                    [eq_r, DimConstraint::MulDivArgDim { arg: 0, dim: 1, mul: parts, div: 1 }, d_any, d_any, d_any],
                ),
                RowInputLayout::SharedSiteElement
                | RowInputLayout::InnerSiteElement { .. }
                | RowInputLayout::SiteRowScalar => unreachable!("validated for sites=None"),
            }
        }
        Some(s) => {
            let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 1 };
            let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 2 };
            let fs = DimConstraint::Fixed(u64::from(s));
            match layout {
                RowInputLayout::Element if idx == 0 => (3, [fs, d_any, col_dim, d_any, d_any]),
                RowInputLayout::SharedSiteElement if idx == 0 => {
                    (3, [DimConstraint::Fixed(1), d_any, col_dim, d_any, d_any])
                }
                RowInputLayout::Element => (3, [fs, eq_r, eq_c, d_any, d_any]),
                RowInputLayout::SharedSiteElement => (3, [DimConstraint::Fixed(1), eq_r, eq_c, d_any, d_any]),
                RowInputLayout::InnerSiteElement { total_sites, .. } => {
                    (3, [eq_r, DimConstraint::Fixed(u64::from(total_sites)), eq_c, d_any, d_any])
                }
                RowInputLayout::ColBroadcast => (2, [fs, eq_c, d_any, d_any, d_any]),
                RowInputLayout::SingletonRow => (2, [DimConstraint::Fixed(1), eq_c, d_any, d_any, d_any]),
                RowInputLayout::SiteRowScalar => (2, [fs, eq_r, d_any, d_any, d_any]),
                RowInputLayout::PartedElement { parts } => (
                    3,
                    [fs, eq_r, DimConstraint::MulDivArgDim { arg: 0, dim: 2, mul: parts, div: 1 }, d_any, d_any],
                ),
                RowInputLayout::PeriodicRows { period } => {
                    (2, [DimConstraint::Fixed(u64::from(period)), eq_c, d_any, d_any, d_any])
                }
            }
        }
    };
    FormalBufferSpec { dtype_mask: mask, rank: Some(rank), dims, same_dtype_as_arg: None }
}

fn row_output_buffer_spec(
    io_dt: ReductionIoDType,
    kind: RowOutputKind,
    sites: Option<u32>,
    same_dtype_as_arg: Option<u8>,
) -> FormalBufferSpec {
    let d_any = DimConstraint::AnyPos;
    let mask = dtype_bit(io_to_buffer_dtype(io_dt));
    let (rank, dims) = match sites {
        None => {
            let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
            let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
            match kind {
                RowOutputKind::Row => (2, [eq_r, eq_c, d_any, d_any, d_any]),
                RowOutputKind::Parted { parts } => (
                    2,
                    [eq_r, DimConstraint::MulDivArgDim { arg: 0, dim: 1, mul: parts, div: 1 }, d_any, d_any, d_any],
                ),
                RowOutputKind::RowSums { count } => {
                    (2, [eq_r, DimConstraint::Fixed(u64::from(count)), d_any, d_any, d_any])
                }
                RowOutputKind::RowStat => (1, [eq_r, d_any, d_any, d_any, d_any]),
            }
        }
        Some(s) => {
            let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 1 };
            let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 2 };
            let fs = DimConstraint::Fixed(u64::from(s));
            match kind {
                RowOutputKind::Row => (3, [fs, eq_r, eq_c, d_any, d_any]),
                RowOutputKind::Parted { parts } => (
                    3,
                    [fs, eq_r, DimConstraint::MulDivArgDim { arg: 0, dim: 2, mul: parts, div: 1 }, d_any, d_any],
                ),
                RowOutputKind::RowSums { count } => {
                    (3, [fs, eq_r, DimConstraint::Fixed(u64::from(count)), d_any, d_any])
                }
                RowOutputKind::RowStat => (2, [fs, eq_r, d_any, d_any, d_any]),
            }
        }
    };
    FormalBufferSpec { dtype_mask: mask, rank: Some(rank), dims, same_dtype_as_arg }
}

fn row_grid_rules(grid_cfg: RowGridConfig, threads: u32) -> [GridDimRule; 3] {
    let row_dim = u8::from(grid_cfg.sites.is_some());
    let rows_per_cta = if grid_cfg.sub_lanes > 0 { threads / grid_cfg.sub_lanes } else { 1 };
    let gx = if grid_cfg.persist_ctas > 0 {
        GridDimRule::CeilDivArgDimClamped {
            arg: 0,
            dim: row_dim,
            div: rows_per_cta,
            mul: 1,
            max: grid_cfg.persist_ctas,
        }
    } else if rows_per_cta > 1 {
        GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: rows_per_cta, mul: 1 }
    } else {
        GridDimRule::EqArgDim { arg: 0, dim: row_dim }
    };
    [gx, GridDimRule::Fixed(grid_cfg.sites.unwrap_or(1)), GridDimRule::Fixed(1)]
}

/// Emits per-row hoisted base pointers `%rd_in{idx}` for every explicit-layout input view.
/// Assumes `%r_row`, `%rd_cols`, and (when `sites.is_some()`) `%r_site`, `%rd_site_rows` are live.
fn emit_row_input_bases(
    body: &mut Vec<String>,
    inputs: &[(ReductionIoDType, RowInputLayout)],
    sites: Option<u32>,
) {
    let has_sites = sites.is_some();
    if has_sites {
        body.push("cvt.u64.u32 %rd_tmp, %r_row; add.u64 %rd_sr, %rd_site_rows, %rd_tmp;".into());
    }
    let needs_row_el = !has_sites
        || inputs
            .iter()
            .any(|&(_, l)| matches!(l, RowInputLayout::SharedSiteElement));
    if needs_row_el {
        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    }
    let needs_sr_el = has_sites
        && inputs
            .iter()
            .any(|&(_, l)| matches!(l, RowInputLayout::Element | RowInputLayout::PartedElement { .. }));
    if needs_sr_el {
        body.push("mul.lo.u64 %rd_sr_el, %rd_sr, %rd_cols;".into());
    }
    for (idx, &(io_dt, layout)) in inputs.iter().enumerate() {
        let eb = io_dt.element_bytes();
        let src = format!("%hks{idx}");
        let dst = format!("%rd_in{idx}");
        match layout {
            RowInputLayout::Element => {
                let el = if has_sites { "%rd_sr_el" } else { "%rd_row_el" };
                body.push(format!("mul.lo.u64 %rd_tmp, {el}, {eb}; add.u64 {dst}, {src}, %rd_tmp;"));
            }
            RowInputLayout::SharedSiteElement => {
                body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_el, {eb}; add.u64 {dst}, {src}, %rd_tmp;"));
            }
            RowInputLayout::ColBroadcast => {
                if has_sites {
                    body.push(format!(
                        "mul.wide.u32 %rd_tmp, %r_site, %r_cols; mul.lo.u64 %rd_tmp, %rd_tmp, {eb}; add.u64 {dst}, {src}, %rd_tmp;"
                    ));
                } else {
                    body.push(format!("mov.u64 {dst}, {src};"));
                }
            }
            RowInputLayout::SingletonRow => {
                body.push(format!("mov.u64 {dst}, {src};"));
            }
            RowInputLayout::PeriodicRows { period } => {
                if period == 1 {
                    body.push(format!("mov.u64 {dst}, {src};"));
                } else {
                    if period.is_power_of_two() {
                        body.push(format!("and.b32 %r_per, %r_row, {};", period - 1));
                    } else {
                        body.push(format!("rem.u32 %r_per, %r_row, {period};"));
                    }
                    body.push(format!(
                        "mul.wide.u32 %rd_tmp, %r_per, %r_cols; mul.lo.u64 %rd_tmp, %rd_tmp, {eb}; add.u64 {dst}, {src}, %rd_tmp;"
                    ));
                }
            }
            RowInputLayout::InnerSiteElement { total_sites, site_offset } => {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {total_sites};"));
                body.push("cvt.u64.u32 %rd_ptr, %r_site; add.u64 %rd_tmp, %rd_tmp, %rd_ptr;".into());
                if site_offset > 0 {
                    body.push(format!("add.u64 %rd_tmp, %rd_tmp, {site_offset};"));
                }
                body.push(format!(
                    "mul.lo.u64 %rd_tmp, %rd_tmp, %rd_cols; mul.lo.u64 %rd_tmp, %rd_tmp, {eb}; add.u64 {dst}, {src}, %rd_tmp;"
                ));
            }
            RowInputLayout::SiteRowScalar => {
                body.push(format!("mul.lo.u64 %rd_tmp, %rd_sr, {eb}; add.u64 {dst}, {src}, %rd_tmp;"));
            }
            RowInputLayout::PartedElement { parts } => {
                let el = if has_sites { "%rd_sr_el" } else { "%rd_row_el" };
                let mult = u32::from(parts) * eb;
                body.push(format!("mul.lo.u64 %rd_tmp, {el}, {mult}; add.u64 {dst}, {src}, %rd_tmp;"));
            }
        }
    }
}

/// Computes per-row output base `%rd_hkor{out_idx}` for every output view (`Row`, `Parted`, `RowStat`).
fn emit_row_output_bases(
    body: &mut Vec<String>,
    outputs: &[(ReductionIoDType, RowOutputKind)],
    sites: Option<u32>,
    check_align: bool,
    vlen: u32,
    uses_coff2: &mut bool,
    uses_coff4: &mut bool,
) {
    let has_sites = sites.is_some();
    let row_el = if has_sites { "%rd_sr_el" } else { "%rd_row_el" };
    let needs_row_el = outputs
        .iter()
        .any(|&(_, k)| matches!(k, RowOutputKind::Row | RowOutputKind::Parted { .. }));
    if has_sites && needs_row_el {
        body.push("mul.lo.u64 %rd_sr_el, %rd_sr, %rd_cols;".into());
    }
    for (out_idx, &(dt, kind)) in outputs.iter().enumerate() {
        let eb = dt.element_bytes();
        match kind {
            RowOutputKind::Row => {
                if eb == 2 { *uses_coff2 = true; } else { *uses_coff4 = true; }
                body.push(format!(
                    "mul.lo.u64 %rd_tmp, {row_el}, {eb}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                ));
                if check_align {
                    emit_or_aligned_ptr(body, "%rd_al", &format!("%rd_hkor{out_idx}"), (vlen * eb).min(16));
                }
            }
            RowOutputKind::Parted { parts } => {
                if eb == 2 { *uses_coff2 = true; } else { *uses_coff4 = true; }
                let mult = u32::from(parts) * eb;
                body.push(format!(
                    "mul.lo.u64 %rd_tmp, {row_el}, {mult}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                ));
                if check_align {
                    emit_or_aligned_ptr(body, "%rd_al", &format!("%rd_hkor{out_idx}"), (vlen * eb).min(16));
                }
            }
            RowOutputKind::RowStat => {
                if has_sites {
                    body.push(format!(
                        "shl.b64 %rd_tmp, %rd_sr, 2; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                    ));
                } else {
                    body.push(format!(
                        "mul.wide.u32 %rd_tmp, %r_row, 4; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                    ));
                }
            }
            RowOutputKind::RowSums { .. } => {}
        }
    }
}

/// Stores one scalar element into pre-hoisted row base `%rd_hkor{out_idx}` at `(part * cols + col)`.
fn emit_store_based_scalar(
    body: &mut Vec<String>,
    out_idx: usize,
    val_reg: &str,
    dt: Dtype,
    part: u32,
    col_u64: &str,
) {
    let eb = dt.bytes();
    if part == 0 {
        body.push(format!(
            "mul.lo.u64 %rd_ptr, {col_u64}, {eb}; add.u64 %rd_ptr, %rd_hkor{out_idx}, %rd_ptr;"
        ));
    } else {
        body.push(format!(
            "mad.lo.u64 %rd_ptr, %rd_cols, {part}, {col_u64}; mul.lo.u64 %rd_ptr, %rd_ptr, {eb}; add.u64 %rd_ptr, %rd_hkor{out_idx}, %rd_ptr;"
        ));
    }
    emit_store(body, val_reg, dt, "%rd_ptr");
}

/// Stores one vectorized chunk of a `Row` or `Parted { parts }` output from `%r_ho{slot_base + p}_*`.
fn emit_store_vec_row_or_parted(
    body: &mut Vec<String>,
    out_idx: usize,
    slot_base: usize,
    parts: u16,
    vlen: u32,
    dt: ReductionIoDType,
) {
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
        emit_vec_store_b32(body, "%rd_ptr", &format!("%r_ho{}_", slot_base + p), vlen, dt);
    }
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

fn decode_row_program(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<DecodedRowProgram, RowSpecError> {
    let (op_inputs, op_output) = decode_single_elem_op(prog)?;
    let Some(TileOpAttachment::RowProgram {
        program_canonical,
        outputs: kind_bindings,
        accurate,
        uses_pdl,
        min_cta_per_sm,
        row_width_hint,
        grid_cfg,
        input_layouts,
        extra_f32_scalars,
    }) = prog.op_attachments.get(&0)
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    if *uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if grid_cfg.sub_lanes != 0 || grid_cfg.sites == Some(0) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if !input_layouts.is_empty() && input_layouts.len() != op_inputs.len() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if input_layouts.is_empty() && (grid_cfg.sites.is_some() || *extra_f32_scalars > 0) {
        return Err(RowSpecError::InvalidChainConfig);
    }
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
    let mut explicit_inputs = Vec::with_capacity(input_layouts.len());
    for (idx, (&vid, side)) in op_inputs.iter().zip(hooks_prog.sides()).enumerate() {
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
        if let Some(&layout) = input_layouts.get(idx) {
            validate_row_input_layout(idx, layout, grid_cfg.sites)?;
            let io_dt = scalar_to_io_dtype(view.dtype)?;
            if side.index != expected_hoisted_hook_index(layout) {
                return Err(RowSpecError::InvalidChainConfig);
            }
            explicit_inputs.push((io_dt, layout));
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
            RowOutputKind::RowStat => return Err(RowSpecError::InvalidChainConfig),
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
                if dt.kind() != Kind::F32 || !explicit_inputs.is_empty() {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                total_rowsums += usize::from(count);
                outputs.push(RowMapOut::RowSums { count, dtype: dt });
            }
            RowOutputKind::RowStat => unreachable!(),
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
        explicit_inputs,
        grid_cfg: *grid_cfg,
        row_width_hint: *row_width_hint,
        extra_f32_scalars: *extra_f32_scalars,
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
    if !dec.explicit_inputs.is_empty() {
        let sites = dec.grid_cfg.sites;
        let col_dim = if dec.grid_cfg.register_resident {
            DimConstraint::Fixed(u64::from(dec.row_width_hint))
        } else {
            DimConstraint::AnyPos
        };
        let row_dim = u8::from(sites.is_some());
        let mut params = Vec::with_capacity(
            dec.explicit_inputs.len() + dec.outputs.len() + 2 + usize::from(dec.extra_f32_scalars),
        );
        let mut param_roles = Vec::with_capacity(params.capacity());
        let mut scalar_rules = Vec::with_capacity(params.capacity());
        let mut arg_specs = Vec::with_capacity(dec.explicit_inputs.len());
        for (idx, &(io_dt, layout)) in dec.explicit_inputs.iter().enumerate() {
            let arg_idx = u8::try_from(idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
            params.push(PtxParam { name: format!("p_hook_s{idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_idx));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(row_input_buffer_spec(idx, io_dt, layout, sites, col_dim));
        }
        let mut ret_specs = Vec::with_capacity(dec.outputs.len());
        for (out_idx, &out) in dec.outputs.iter().enumerate() {
            let ret_idx = u8::try_from(out_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
            let io_dt = hook_out_io_dtype(out.dtype()).ok_or(RowSpecError::InvalidChainConfig)?;
            params.push(PtxParam { name: format!("p_hook_o{out_idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_idx));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(row_output_buffer_spec(io_dt, row_map_out_to_kind(out), sites, None));
        }
        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: 0, dim: row_dim },
            ScalarParamRule::EqArgDim { arg: 0, dim: row_dim + 1 },
        ]);
        for s in 0..dec.extra_f32_scalars {
            params.push(PtxParam { name: format!("p_sc{s}"), kind: PtxParamKind::Scalar(PtxType::F32) });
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
            grid_rules: row_grid_rules(dec.grid_cfg, dec.threads),
            smem_bytes: 0,
        });
        return plan_row_kernel(
            facts.target_sm,
            row_program_legalize_dtype(program),
            dec.threads,
            dec.min_cta_per_sm,
            dec.uses_pdl,
            facts,
            params,
            formal_abi,
        );
    }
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
    side_refs: &[&str],
    wanted: impl Fn(usize) -> bool,
    preloaded: &[((u8, u16), u32)],
    elem_idx: u32,
) -> Vec<String> {
    let hook_site = Site {
        lanes: &[],
        row: site.row,
        col: site.col,
        group: None,
        rows: site.rows,
        cols: site.cols,
        sides: side_refs,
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

struct VecSideHoist<'a> {
    program: &'a Program,
    side_refs: &'a [&'a str],
    vec_entries: &'a [((u8, u16), u32)],
    reg_prefix: &'a str,
    vlen: u32,
    accurate: bool,
    check_align: bool,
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
    for (k, &(entry, _)) in cfg.vec_entries.iter().enumerate() {
        let eb = cfg.program.sides()[usize::from(entry.0)].dtype.bytes();
        if eb == 2 {
            *uses_coff2 = true;
        } else {
            *uses_coff4 = true;
        }
        emit_side_addr(body, cfg.program, &site_col0, entry);
        let reg = format!("{}{k}", cfg.reg_prefix);
        body.push(format!("mov.u64 {reg}, %hkd0;"));
        if cfg.check_align {
            emit_or_aligned_ptr(body, "%rd_al", &reg, (cfg.vlen * eb).min(16));
        }
    }
}

fn emit_preload_vec_chunk_at_elem(
    body: &mut Vec<String>,
    program: &Program,
    vec_entries: &[((u8, u16), u32)],
    reg_prefix: &str,
    vlen: u32,
    e: u32,
) {
    for (k, &(entry, base_slot)) in vec_entries.iter().enumerate() {
        let dtype = program.sides()[usize::from(entry.0)].dtype;
        let eb = dtype.bytes();
        let chunk = (16 / eb).min(vlen);
        if e.is_multiple_of(chunk) {
            let coff = if eb == 2 { "%rd_coff2" } else { "%rd_coff4" };
            body.push(format!("add.u64 %rd_ptr, {reg_prefix}{k}, {coff};"));
            emit_load_col_entry_vec_aligned(body, dtype, "%rd_ptr", e * eb, chunk, base_slot);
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
    let explicit = !dec.explicit_inputs.is_empty();
    let sites = dec.grid_cfg.sites;
    let persistent = dec.grid_cfg.persist_ctas > 0;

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

    let side_regs: Vec<String> = (0..program.sides().len())
        .map(|i| if explicit { format!("%rd_in{i}") } else { format!("%hks{i}") })
        .collect();
    let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();

    let mut body = Vec::with_capacity(256);
    body.push("// Unified TiledProgram row-wise element program (cute::schedule::rows)".into());
    if dec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_side_ptrs(&mut body, program.sides().len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, outputs.len());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("cvt.u64.u32 %rd_cols, %r_cols; cvt.u64.u32 %rd_tid, %r_tid;".into());
    if sites.is_some() {
        body.push("mov.u32 %r_site, %ctaid.y; mul.wide.u32 %rd_site_rows, %r_site, %r_rows;".into());
    }
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    if persistent {
        body.push("mov.u32 %r_stride, %nctaid.x;".into());
        body.push("L_row_loop:".into());
    }
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());

    let mut slot_dts: Vec<ReductionIoDType> = Vec::new();
    let mut uses_coff2 = false;
    let mut uses_coff4 = false;
    let mut out_spec_pairs: Vec<(ReductionIoDType, RowOutputKind)> = Vec::new();
    if explicit {
        emit_row_input_bases(&mut body, &dec.explicit_inputs, sites);
        for &out in outputs {
            let dt = hook_out_io_dtype(out.dtype()).expect("explicit row program output");
            out_spec_pairs.push((dt, row_map_out_to_kind(out)));
        }
    }

    if has_held {
        let site0 = RowHookSite::standard(RowHookRole::Cotangent, "0", dec.accurate);
        emit_program_preloaded_entries_row(&mut body, program, site0, &side_refs, |i| held[i], &[], 0);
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

    if can_vec {
        let mut has_parted_gt1 = false;
        body.push("mov.u64 %rd_al, 0;".into());
        if !explicit {
            body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        }
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program,
                side_refs: &side_refs,
                vec_entries: &vec_entries,
                reg_prefix: "%rd_hkvr",
                vlen,
                accurate: dec.accurate,
                check_align: true,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        for &out in outputs {
            let dt = hook_out_io_dtype(out.dtype()).expect("vectorized row program output");
            match out {
                RowMapOut::Row(_) => slot_dts.push(dt),
                RowMapOut::Parted { parts, .. } => {
                    if parts > 1 { has_parted_gt1 = true; }
                    for _ in 0..parts { slot_dts.push(dt); }
                }
                RowMapOut::RowSums { .. } => unreachable!("total_rowsums == 0"),
            }
        }
        if explicit {
            emit_row_output_bases(
                &mut body,
                &out_spec_pairs,
                sites,
                true,
                vlen,
                &mut uses_coff2,
                &mut uses_coff4,
            );
        } else {
            for (out_idx, &out) in outputs.iter().enumerate() {
                let dt = hook_out_io_dtype(out.dtype()).expect("vectorized row program output");
                let eb = dt.element_bytes();
                if eb == 2 { uses_coff2 = true; } else { uses_coff4 = true; }
                let row_mult = match out {
                    RowMapOut::Row(_) => eb,
                    RowMapOut::Parted { parts, .. } => u32::from(parts) * eb,
                    RowMapOut::RowSums { .. } => unreachable!("total_rowsums == 0"),
                };
                body.push(format!(
                    "mul.lo.u64 %rd_tmp, %rd_row_el, {row_mult}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                ));
                emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), (vlen * eb).min(16));
            }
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
            emit_preload_vec_chunk_at_elem(&mut body, program, &vec_entries, "%rd_hkvr", vlen, e);
            let vsite = RowHookSite::standard(RowHookRole::Cotangent, "%r_ce", dec.accurate);
            let out_regs = emit_program_preloaded_entries_row(
                &mut body,
                program,
                vsite,
                &side_refs,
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
                    emit_store_vec_row_or_parted(&mut body, out_idx, cursor, 1, vlen, dt);
                    cursor += 1;
                }
                RowMapOut::Parted { parts, dtype } => {
                    let dt = hook_out_io_dtype(dtype).expect("vectorized row program output");
                    emit_store_vec_row_or_parted(&mut body, out_idx, cursor, parts, vlen, dt);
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
        if explicit {
            emit_row_output_bases(
                &mut body,
                &out_spec_pairs,
                sites,
                false,
                1,
                &mut uses_coff2,
                &mut uses_coff4,
            );
        }
        body.push("mov.u64 %rd_col, %rd_tid;".into());
    }

    body.push("L_rm_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra L_rm_end;".into());
    body.push("cvt.u32.u64 %r_col, %rd_col;".into());
    let sc_site = RowHookSite::standard(RowHookRole::Cotangent, "%r_col", dec.accurate);
    let out_regs = emit_program_preloaded_entries_row(
        &mut body,
        program,
        sc_site,
        &side_refs,
        |i| !held[i],
        &[],
        0,
    );
    let mut k = 0usize;
    let mut rs_slot = 0usize;
    for (out_idx, &out) in outputs.iter().enumerate() {
        match out {
            RowMapOut::Row(dt) => {
                if explicit {
                    emit_store_based_scalar(&mut body, out_idx, &out_regs[k], dt, 0, "%rd_col");
                } else {
                    emit_store_row_output(&mut body, out_idx, &out_regs[k], dt, "%r_row", "%r_col", "%r_cols");
                }
                k += 1;
            }
            RowMapOut::Parted { parts, dtype } => {
                for p in 0..u32::from(parts) {
                    if explicit {
                        emit_store_based_scalar(&mut body, out_idx, &out_regs[k + p as usize], dtype, p, "%rd_col");
                    } else {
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

    if persistent {
        body.push("add.u32 %r_row, %r_row, %r_stride; bra L_row_loop;".into());
    }
    body.push("L_exit:".into());
    if dec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u32_base = vec!["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col"];
    if sites.is_some() {
        u32_base.push("%r_site");
    }
    if persistent {
        u32_base.push("%r_stride");
    }
    if dec.explicit_inputs.iter().any(|&(_, l)| matches!(l, RowInputLayout::PeriodicRows { period } if period > 1)) {
        u32_base.push("%r_per");
    }
    let mut u64_regs: Vec<String> = vec!["%rd_cols".into(), "%rd_tid".into(), "%rd_col".into()];
    if sites.is_some() {
        u64_regs.extend(["%rd_site_rows".into(), "%rd_sr".into(), "%rd_sr_el".into()]);
    }
    if explicit {
        for i in 0..dec.explicit_inputs.len() {
            u64_regs.push(format!("%rd_in{i}"));
        }
    }
    if can_vec || explicit {
        for r in ["%rd_row_el", "%rd_tmp", "%rd_ptr"] {
            if !u64_regs.iter().any(|x| x == r) {
                u64_regs.push(r.into());
            }
        }
        for out_idx in 0..outputs.len() {
            u64_regs.push(format!("%rd_hkor{out_idx}"));
        }
    }
    if can_vec {
        for r in ["%rd_al", "%rd_vlim", "%rd_pstep"] {
            u64_regs.push(r.into());
        }
        if uses_coff2 { u64_regs.push("%rd_coff2".into()); }
        if uses_coff4 { u64_regs.push("%rd_coff4".into()); }
        for k in 0..vec_entries.len() {
            u64_regs.push(format!("%rd_hkvr{k}"));
        }
    }
    let u64_refs: Vec<&str> = u64_regs.iter().map(String::as_str).collect();
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::U32, &u32_base),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done"]),
    ];
    if can_vec {
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_vtmp", "%r_vchk", "%r_vlim", "%r_ce"],
        ));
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

struct DecodedRowReduceProgram {
    pre_prog: Program,
    pre_side_args: Vec<usize>,
    post_prog: Program,
    post_side_args: Vec<usize>,
    reduce: RowReduceMode,
    acc_count: usize,
    explicit_layouts: bool,
    input_specs: Vec<(ReductionIoDType, RowInputLayout)>,
    outputs: Vec<(ReductionIoDType, RowOutputKind)>,
    stat_out_idx: Option<usize>,
    /// `(out_idx, is_post, prog_out_idx)` for each non-primary, non-stat auxiliary output.
    aux_outputs: Vec<(usize, bool, u16)>,
    grid_cfg: RowGridConfig,
    row_width_hint: u32,
    vlen: u32,
    threads: u32,
    warps: u32,
    min_cta_per_sm: u32,
    reduce_scratch_bytes: u32,
    stage_cap_elems: u32,
    total_smem_bytes: u32,
    accurate: bool,
    uses_pdl: bool,
}

fn reduce_runtime_f32_params(reduce: RowReduceMode) -> &'static [&'static str] {
    match reduce {
        RowReduceMode::L2ClipNorm => &["p_thr", "p_eps"],
        RowReduceMode::RmsNormRuntime | RowReduceMode::MultiRmsNormRuntime { .. } => &["p_eps"],
        _ => &[],
    }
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
        output_kinds,
        input_layouts,
        grid_cfg,
        accurate,
        uses_pdl,
        min_cta_per_sm,
        row_width_hint,
    }) = prog.op_attachments.get(&0)
    else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    if *uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    let (acc_count, want_stat) = match *reduce {
        RowReduceMode::MultiRmsNormRuntime { count, emit_first_sigma } => {
            if count == 0 || count > 4 {
                return Err(RowSpecError::InvalidChainConfig);
            }
            (usize::from(count), emit_first_sigma)
        }
        _ => (1usize, false),
    };
    let expected_post_lanes = if matches!(*reduce, RowReduceMode::MultiRmsNormRuntime { .. }) {
        acc_count as u8
    } else {
        3
    };
    let pre_prog = parse_and_validate_row_hook(pre_program, 0, facts)?;
    let post_prog = parse_and_validate_row_hook(post_program, expected_post_lanes, facts)?;

    let explicit_layouts = !input_layouts.is_empty();
    let resolved_out_kinds: Vec<RowOutputKind> = if output_kinds.is_empty() {
        vec![RowOutputKind::Row; out_views.len()]
    } else if output_kinds.len() == out_views.len() {
        output_kinds.clone()
    } else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    let stat_count = resolved_out_kinds
        .iter()
        .filter(|&&k| matches!(k, RowOutputKind::RowStat))
        .count();
    if op_inputs.is_empty()
        || out_views.is_empty()
        || out_views[0] != op_output
        || stat_count != usize::from(want_stat)
        || aux_sources.len() + 1 + stat_count != out_views.len()
        || pre_side_views.len() != pre_prog.sides().len()
        || post_side_views.len() != post_prog.sides().len()
        || count_gmem_views(prog) != op_inputs.len() + out_views.len()
        || (explicit_layouts && input_layouts.len() != op_inputs.len())
        || (!explicit_layouts && (grid_cfg.sites.is_some() || grid_cfg.sub_lanes != 0 || grid_cfg.persist_ctas != 0 || grid_cfg.register_resident))
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if grid_cfg.sub_lanes != 0 {
        if grid_cfg.sub_lanes > 32 || !grid_cfg.sub_lanes.is_power_of_two() || *stage_cap_elems != 0 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if grid_cfg.register_resident && (acc_count != 1 || grid_cfg.sites.is_some()) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if !grid_cfg.register_resident && grid_cfg.sub_lanes != 32 {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }

    let mut seen_views = std::collections::BTreeSet::new();
    let mut input_specs = Vec::with_capacity(op_inputs.len());
    for (idx, &vid) in op_inputs.iter().enumerate() {
        if !seen_views.insert(vid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(view) = prog.schedule.views.iter().find(|v| v.id == vid) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if view.space != rime_schedule::ir::MemorySpace::Gmem || view.is_output {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let layout = if explicit_layouts {
            let l = input_layouts[idx];
            validate_row_input_layout(idx, l, grid_cfg.sites)?;
            l
        } else {
            match view.shape.len() {
                1 if idx > 0 => RowInputLayout::ColBroadcast,
                2 => RowInputLayout::Element,
                _ => return Err(RowSpecError::InvalidChainConfig),
            }
        };
        input_specs.push((scalar_to_io_dtype(view.dtype)?, layout));
    }
    if pre_prog.outputs().len() < acc_count
        || pre_prog.outputs()[..acc_count]
            .iter()
            .any(|o| o.dtype != Dtype::F32)
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let map_sides = |side_views: &[rime_schedule::ir::BufferId], hprog: &Program| -> Result<Vec<usize>, RowSpecError> {
        let mut mapped = Vec::with_capacity(side_views.len());
        for (&sv, side) in side_views.iter().zip(hprog.sides()) {
            let arg_idx = op_inputs
                .iter()
                .position(|&id| id == sv)
                .ok_or(RowSpecError::InvalidChainConfig)?;
            let (io_dt, layout) = input_specs[arg_idx];
            let expected_index = if explicit_layouts {
                expected_hoisted_hook_index(layout)
            } else if matches!(layout, RowInputLayout::ColBroadcast) {
                Index::COL
            } else {
                Index::ELEMENT
            };
            if side.dtype != io_to_hook_dtype(io_dt) || side.index != expected_index {
                return Err(RowSpecError::InvalidChainConfig);
            }
            mapped.push(arg_idx);
        }
        Ok(mapped)
    };
    let pre_side_args = map_sides(pre_side_views, &pre_prog)?;
    let post_side_args = map_sides(post_side_views, &post_prog)?;

    let mut outputs = Vec::with_capacity(out_views.len());
    let mut stat_out_idx = None;
    let mut aux_outputs = Vec::with_capacity(aux_sources.len());
    let mut aux_cursor = 0usize;
    let primary_parts = match resolved_out_kinds[0] {
        RowOutputKind::Row => 1usize,
        RowOutputKind::Parted { parts } if parts >= 1 => usize::from(parts),
        _ => return Err(RowSpecError::InvalidChainConfig),
    };
    for (out_idx, (&oid, &kind)) in out_views.iter().zip(&resolved_out_kinds).enumerate() {
        if !seen_views.insert(oid) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(view) = prog.schedule.views.iter().find(|v| v.id == oid) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if view.space != rime_schedule::ir::MemorySpace::Gmem || !view.is_output {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let io_dt = scalar_to_io_dtype(view.dtype)?;
        if out_idx == 0 {
            let Some(slice) = post_prog.outputs().get(0..primary_parts) else {
                return Err(RowSpecError::InvalidChainConfig);
            };
            if slice.iter().any(|o| o.dtype != io_to_hook_dtype(io_dt)) {
                return Err(RowSpecError::InvalidChainConfig);
            }
        } else if matches!(kind, RowOutputKind::RowStat) {
            if !want_stat || io_dt != ReductionIoDType::F32 || stat_out_idx.is_some() {
                return Err(RowSpecError::InvalidChainConfig);
            }
            stat_out_idx = Some(out_idx);
        } else if matches!(kind, RowOutputKind::Row) {
            let Some(&(is_post, p_idx)) = aux_sources.get(aux_cursor) else {
                return Err(RowSpecError::InvalidChainConfig);
            };
            aux_cursor += 1;
            let src_prog = if is_post { &post_prog } else { &pre_prog };
            let min_p = if is_post { primary_parts } else { acc_count };
            if usize::from(p_idx) < min_p {
                return Err(RowSpecError::InvalidChainConfig);
            }
            let expected_prog_out = src_prog
                .outputs()
                .get(usize::from(p_idx))
                .ok_or(RowSpecError::InvalidChainConfig)?
                .dtype;
            if expected_prog_out != io_to_hook_dtype(io_dt) {
                return Err(RowSpecError::InvalidChainConfig);
            }
            aux_outputs.push((out_idx, is_post, p_idx));
        } else {
            return Err(RowSpecError::InvalidChainConfig);
        }
        outputs.push((io_dt, kind));
    }

    let threads = prog.schedule.block[0];
    if threads == 0 || !threads.is_multiple_of(32) || threads > facts.max_threads_per_block {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let warps = threads / 32;
    let vlen = if explicit_layouts {
        16 / outputs[0].0.element_bytes()
    } else {
        16 / input_specs[0].0.element_bytes()
    };
    if grid_cfg.register_resident {
        if *row_width_hint == 0 || !row_width_hint.is_multiple_of(vlen) || *stage_cap_elems != 0 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if grid_cfg.sub_lanes > 0 {
            if *row_width_hint / vlen > grid_cfg.sub_lanes {
                return Err(RowSpecError::InvalidChainConfig);
            }
        } else if *row_width_hint != threads.saturating_mul(vlen) {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    let reduce_scratch_bytes = if grid_cfg.sub_lanes > 0 {
        0
    } else if explicit_layouts {
        if warps > 1 {
            (warps * 4 * (acc_count as u32)).next_multiple_of(128)
        } else {
            0
        }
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
    let f32_scalars = reduce_runtime_f32_params(*reduce);
    check_param_budget(op_inputs.len() + out_views.len() + 2 + f32_scalars.len())?;
    let min_cta_per_sm = validate_row_min_cta(threads, total_smem_bytes, *min_cta_per_sm, facts)?;

    Ok(DecodedRowReduceProgram {
        pre_prog,
        pre_side_args,
        post_prog,
        post_side_args,
        reduce: *reduce,
        acc_count,
        explicit_layouts,
        input_specs,
        outputs,
        stat_out_idx,
        aux_outputs,
        grid_cfg: *grid_cfg,
        row_width_hint: *row_width_hint,
        vlen,
        threads,
        warps,
        min_cta_per_sm,
        reduce_scratch_bytes,
        stage_cap_elems: *stage_cap_elems,
        total_smem_bytes,
        accurate: *accurate,
        uses_pdl: *uses_pdl,
    })
}

fn plan_decoded_row_reduce_program(
    dec: &DecodedRowReduceProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let sites = dec.grid_cfg.sites;
    let col_dim = if dec.grid_cfg.register_resident {
        DimConstraint::Fixed(u64::from(dec.row_width_hint))
    } else {
        DimConstraint::AnyPos
    };
    let row_dim = u8::from(sites.is_some());
    let f32_scalars = reduce_runtime_f32_params(dec.reduce);
    let mut params = Vec::with_capacity(
        dec.input_specs.len() + dec.outputs.len() + 2 + f32_scalars.len(),
    );
    let mut param_roles = Vec::with_capacity(params.capacity());
    let mut scalar_rules = Vec::with_capacity(params.capacity());
    let mut arg_specs = Vec::with_capacity(dec.input_specs.len());
    for (idx, &(io_dt, layout)) in dec.input_specs.iter().enumerate() {
        let arg_u8 = u8::try_from(idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam { name: format!("p_hook_s{idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(row_input_buffer_spec(idx, io_dt, layout, sites, col_dim));
    }
    let mut ret_specs = Vec::with_capacity(dec.outputs.len());
    for (out_idx, &(io_dt, kind)) in dec.outputs.iter().enumerate() {
        let ret_u8 = u8::try_from(out_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
        params.push(PtxParam { name: format!("p_hook_o{out_idx}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_u8));
        scalar_rules.push(ScalarParamRule::Any);
        let same_as = if matches!(dec.reduce, RowReduceMode::L2ClipNorm) && out_idx == 0 {
            Some(0)
        } else {
            None
        };
        ret_specs.push(row_output_buffer_spec(io_dt, kind, sites, same_as));
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: row_dim },
        ScalarParamRule::EqArgDim { arg: 0, dim: row_dim + 1 },
    ]);
    for &sname in f32_scalars {
        params.push(PtxParam { name: sname.into(), kind: PtxParamKind::Scalar(PtxType::F32) });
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
        grid_rules: row_grid_rules(dec.grid_cfg, dec.threads),
        smem_bytes: dec.total_smem_bytes,
    });
    let any_bf16 = dec.input_specs.iter().any(|&(d, _)| matches!(d, ReductionIoDType::Bf16))
        || dec.outputs.iter().any(|&(d, _)| matches!(d, ReductionIoDType::Bf16));
    let leg_dtype = if any_bf16 { ReductionIoDType::Bf16 } else { dec.input_specs[0].0 };
    plan_row_kernel(
        facts.target_sm,
        leg_dtype,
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
    lane_reg: &'static str,
    lane_stride: u32,
    vlen: u32,
    uses_coff2: bool,
    uses_coff4: bool,
}

/// Walks `[0, cols)` in `vlen`-wide 128-bit chunks (`%rd_c < %rd_vlim`), then finishes
/// `[%rd_vlim, cols)` in scalar mode: `chunked_scalar = true` keeps exact per-thread chunked
/// reduction order across alignment (`P1`/`P1B`), while `chunked_scalar = false` uses
/// warp-coalesced `stride = lane_stride` steps (`P2`, `coalesced-stores` clean).
fn emit_row_reduce_chunks(
    body: &mut Vec<String>,
    tag: &str,
    cfg: RowChunkLoop,
    chunked_scalar: bool,
    mut emit_body: impl FnMut(&mut Vec<String>, usize),
) {
    let RowChunkLoop { lane_reg, lane_stride, vlen, uses_coff2, uses_coff4 } = cfg;
    let chunk_step = u64::from(lane_stride) * u64::from(vlen);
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
        body.push(format!("add.u64 %rd_col, %rd_col, {lane_stride};"));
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
    if lanes == 1 {
        transfer(body, "f32", "%f_v0");
    } else {
        transfer(body, "v4.f32", "{%f_v0, %f_v1, %f_v2, %f_v3}");
        if lanes == 8 {
            body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
            transfer(body, "v4.f32", "{%f_v4, %f_v5, %f_v6, %f_v7}");
        }
    }
}

/// Verifies `prog` (`RowReduceProgram`) against `rime-schedule` contracts and emits ONE certified,
/// vectorized multi-pass `[S?, R, C]` PTX `GeneratedKernel`.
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
    let vlen = dec.vlen;
    let acc_count = dec.acc_count;
    let explicit = dec.explicit_layouts;
    let sites = dec.grid_cfg.sites;
    let sub_lanes = dec.grid_cfg.sub_lanes;
    let persistent = dec.grid_cfg.persist_ctas > 0;
    let reg_res = dec.grid_cfg.register_resident;
    let subwarp_fast = sub_lanes > 0 && reg_res;
    let cta_fast = sub_lanes == 0 && reg_res;
    let wpr_stream = sub_lanes == 32 && !reg_res;
    let uses_smem = dec.total_smem_bytes > 0;
    let ex2 = if dec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let stage_off = dec.reduce_scratch_bytes;
    let stage_cap_elems = dec.stage_cap_elems;

    let side_reg_for = |i: usize| {
        if explicit { format!("%rd_in{i}") } else { format!("%hks{i}") }
    };
    let pre_side_regs: Vec<String> = dec.pre_side_args.iter().map(|&i| side_reg_for(i)).collect();
    let pre_side_refs: Vec<&str> = pre_side_regs.iter().map(String::as_str).collect();
    let post_side_regs: Vec<String> = dec.post_side_args.iter().map(|&i| side_reg_for(i)).collect();
    let post_side_refs: Vec<&str> = post_side_regs.iter().map(String::as_str).collect();

    let pre_vec_entries = col_vector_entries(&dec.pre_prog, vlen);
    let post_vec_entries = col_vector_entries(&dec.post_prog, vlen);
    let pre_held = held_over(&dec.pre_prog, Run { along: Coordinate::Col, length: 0 });
    let has_pre_held = pre_held.iter().any(|&h| h);

    // Pack slot assignment across non-stat outputs (`Row` = 1 slot, `Parted { parts }` = `parts` slots).
    let mut pack_slot_dts: Vec<ReductionIoDType> = Vec::new();
    let mut out_slot_base: Vec<usize> = Vec::with_capacity(dec.outputs.len());
    let mut has_parted_gt1 = false;
    for &(dt, kind) in &dec.outputs {
        out_slot_base.push(pack_slot_dts.len());
        match kind {
            RowOutputKind::Row => pack_slot_dts.push(dt),
            RowOutputKind::Parted { parts } => {
                if parts > 1 { has_parted_gt1 = true; }
                for _ in 0..parts { pack_slot_dts.push(dt); }
            }
            RowOutputKind::RowStat | RowOutputKind::RowSums { .. } => {}
        }
    }
    // `(out_idx, slot_base, first_prog_out, parts, dt)`
    let pre_aux_outs: Vec<(usize, usize, usize, u16, ReductionIoDType)> = dec
        .aux_outputs
        .iter()
        .filter(|&&(_, is_post, _)| !is_post)
        .map(|&(out_idx, _, p_idx)| (out_idx, out_slot_base[out_idx], usize::from(p_idx), 1u16, dec.outputs[out_idx].0))
        .collect();
    let primary_parts = match dec.outputs[0].1 {
        RowOutputKind::Parted { parts } => parts,
        _ => 1,
    };
    let mut post_outs: Vec<(usize, usize, usize, u16, ReductionIoDType)> =
        vec![(0, out_slot_base[0], 0, primary_parts, dec.outputs[0].0)];
    for &(out_idx, is_post, p_idx) in &dec.aux_outputs {
        if is_post {
            post_outs.push((out_idx, out_slot_base[out_idx], usize::from(p_idx), 1, dec.outputs[out_idx].0));
        }
    }
    let post_reads_pre = dec
        .post_prog
        .nodes()
        .iter()
        .any(|n| matches!(*n, Node::Lane(1)));
    let need_pre_in_p2 = post_reads_pre
        || !matches!(dec.reduce, RowReduceMode::Sum | RowReduceMode::Max | RowReduceMode::Mean);
    let need_stage = !reg_res
        && stage_cap_elems > 0
        && (need_pre_in_p2 || matches!(dec.reduce, RowReduceMode::LayerNorm { .. } | RowReduceMode::Softmax));
    let vreg_name = |k: usize, e: usize| {
        if acc_count == 1 { format!("%f_v{e}") } else { format!("%f_v{k}_{e}") }
    };

    let mut body = Vec::with_capacity(384);
    body.push("// Unified TiledProgram multi-pass row-reduction program (cute::schedule::rows)".into());
    if dec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_side_ptrs(&mut body, dec.input_specs.len(), RowHookRole::Cotangent);
    emit_load_output_ptrs(&mut body, dec.outputs.len());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    let f32_scalars = reduce_runtime_f32_params(dec.reduce);
    for (s_idx, &sname) in f32_scalars.iter().enumerate() {
        body.push(format!("ld.param.f32 %f_sc{s_idx}, [{sname}];"));
    }
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("cvt.u64.u32 %rd_cols, %r_cols;".into());
    if dec.stat_out_idx.is_some() {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    }
    if sites.is_some() {
        body.push("mov.u32 %r_site, %ctaid.y; mul.wide.u32 %rd_site_rows, %r_site, %r_rows;".into());
    }
    if uses_smem {
        body.push("mov.u64 %rd_smem, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem;".into());
        if need_stage {
            body.push(format!("setp.le.u32 %p_staged, %r_cols, {stage_cap_elems};"));
            body.push(format!("add.u32 %r_st_base, %r_smem_base, {stage_off};"));
        }
    }
    if !matches!(dec.reduce, RowReduceMode::L2ClipNorm) {
        body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
        if dec.accurate || matches!(dec.reduce, RowReduceMode::RmsNormRuntime | RowReduceMode::MultiRmsNormRuntime { .. }) {
            body.push("div.rn.f32 %f_inv_cols, 0f3f800000, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
        }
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
    let emit_col_elem_idx = |body: &mut Vec<String>, e: u32| {
        if e == 0 {
            body.push("mov.u32 %r_ce, %r_col;".into());
        } else {
            body.push(format!("add.u32 %r_ce, %r_col, {e};"));
        }
    };
    let emit_store_vec_outs = |body: &mut Vec<String>, outs: &[(usize, usize, usize, u16, ReductionIoDType)]| {
        for &(out_idx, slot_base, _, parts, dt) in outs {
            emit_store_vec_row_or_parted(body, out_idx, slot_base, parts, vlen, dt);
        }
    };
    let emit_store_scalar_outs = |body: &mut Vec<String>,
                                  targets: &[(usize, usize, usize, u16, ReductionIoDType)],
                                  outs: &[String]| {
        for &(out_idx, _, first_p, parts, dt) in targets {
            let hdt = io_to_hook_dtype(dt);
            for p in 0..u32::from(parts) {
                let val = &outs[first_p + p as usize];
                if explicit {
                    emit_store_based_scalar(body, out_idx, val, hdt, p, "%rd_col");
                } else {
                    emit_store_row_output(body, out_idx, val, hdt, "%r_row", "%r_col", "%r_cols");
                }
            }
        }
    };
    let emit_eval_pre = |body: &mut Vec<String>, lanes: usize, write_aux: bool, use_held: bool| {
        let wanted_held = |i: usize| !pre_held[i];
        let wanted_all = |_: usize| true;
        let wanted: &dyn Fn(usize) -> bool = if use_held { &wanted_held } else { &wanted_all };
        if lanes == 1 {
            let outs = run_prog(body, &dec.pre_prog, &pre_side_refs, &[], "%r_col", wanted, &[], 0);
            for k in 0..acc_count {
                body.push(format!("mov.f32 {}, {};", vreg_name(k, 0), outs[k]));
            }
            if write_aux {
                emit_store_scalar_outs(body, &pre_aux_outs, &outs);
            }
        } else {
            for e in 0..vlen {
                emit_col_elem_idx(body, e);
                emit_preload_vec_chunk_at_elem(body, &dec.pre_prog, &pre_vec_entries, "%rd_pre_vr", vlen, e);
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
                for k in 0..acc_count {
                    body.push(format!("mov.f32 {}, {};", vreg_name(k, e as usize), outs[k]));
                }
                if write_aux {
                    for &(out_idx, slot_base, first_p, _, dt) in &pre_aux_outs {
                        emit_pack_hook_out_elem(body, slot_base, dt, e, &outs[first_p]);
                        let _ = out_idx;
                    }
                }
            }
            if write_aux {
                emit_store_vec_outs(body, &pre_aux_outs);
            }
        }
    };
    let emit_reduce_post_scalar = |body: &mut Vec<String>, reduce: RowReduceMode, accurate: bool| match reduce {
        RowReduceMode::L2ClipNorm => {
            body.push("sqrt.rn.f32 %f_nrm0, %f_red0;".into());
            body.push("add.f32 %f_nrm0, %f_nrm0, %f_sc1;".into());
            body.push("div.rn.f32 %f_inv_std0, %f_sc0, %f_nrm0;".into());
            body.push("min.f32 %f_inv_std0, %f_inv_std0, 0f3f800000;".into());
        }
        RowReduceMode::RmsNormRuntime => {
            body.push("fma.rn.f32 %f_nrm0, %f_red0, %f_inv_cols, %f_sc0;".into());
            body.push("sqrt.rn.f32 %f_nrm0, %f_nrm0;".into());
            body.push("div.rn.f32 %f_inv_std0, 0f3f800000, %f_nrm0;".into());
        }
        RowReduceMode::MultiRmsNormRuntime { count, emit_first_sigma } => {
            for k in 0..usize::from(count) {
                body.push(format!("fma.rn.f32 %f_nrm{k}, %f_red{k}, %f_inv_cols, %f_sc0;"));
                body.push(format!("sqrt.rn.f32 %f_nrm{k}, %f_nrm{k};"));
                if emit_first_sigma && k == 0 && let Some(s_idx) = dec.stat_out_idx {
                    body.push(format!("@%p_t0 st.global.f32 [%rd_hkor{s_idx}], %f_nrm0;"));
                }
                body.push(format!("div.rn.f32 %f_inv_std{k}, 0f3f800000, %f_nrm{k};"));
            }
        }
        RowReduceMode::RmsNorm { eps_bits } => {
            body.push("mul.f32 %f_nrm0, %f_red0, %f_inv_cols;".into());
            body.push(format!("add.f32 %f_nrm0, %f_nrm0, 0f{eps_bits:08x};"));
            if accurate {
                body.push("sqrt.rn.f32 %f_nrm0, %f_nrm0;".into());
                body.push("div.rn.f32 %f_inv_std0, 0f3f800000, %f_nrm0;".into());
            } else {
                body.push("rsqrt.approx.ftz.f32 %f_inv_std0, %f_nrm0;".into());
            }
        }
        RowReduceMode::Mean => {
            body.push("mul.f32 %f_red0, %f_red0, %f_inv_cols;".into());
        }
        RowReduceMode::Sum | RowReduceMode::Max | RowReduceMode::LayerNorm { .. } | RowReduceMode::Softmax => {}
    };
    let emit_eval_post_elem = |body: &mut Vec<String>,
                               e_idx: usize,
                               col_reg: &str,
                               preloaded: &[((u8, u16), u32)],
                               elem_idx: u32|
     -> Vec<String> {
        if matches!(dec.reduce, RowReduceMode::MultiRmsNormRuntime { .. }) {
            let mut lane_regs = Vec::with_capacity(acc_count);
            for k in 0..acc_count {
                let vr = vreg_name(k, e_idx);
                let nr = format!("%f_nrm{k}");
                body.push(format!("mul.f32 {nr}, {vr}, %f_inv_std{k};"));
                lane_regs.push(nr);
            }
            let lane_refs: Vec<&str> = lane_regs.iter().map(String::as_str).collect();
            return run_prog(
                body,
                &dec.post_prog,
                &post_side_refs,
                &lane_refs,
                col_reg,
                &|_| true,
                preloaded,
                elem_idx,
            );
        }
        let vreg = if need_pre_in_p2 {
            vreg_name(0, e_idx)
        } else {
            "%f_red0".to_string()
        };
        match dec.reduce {
            RowReduceMode::Sum | RowReduceMode::Max | RowReduceMode::Mean => {
                body.push("mov.f32 %f_nrm0, %f_red0;".into());
            }
            RowReduceMode::RmsNorm { .. } | RowReduceMode::RmsNormRuntime | RowReduceMode::L2ClipNorm => {
                body.push(format!("mul.f32 %f_nrm0, {vreg}, %f_inv_std0;"));
            }
            RowReduceMode::LayerNorm { .. } => {
                body.push(format!("sub.f32 %f_nrm0, {vreg}, %f_mean;"));
                body.push("mul.f32 %f_nrm0, %f_nrm0, %f_inv_std0;".into());
            }
            RowReduceMode::Softmax => {
                body.push(format!("sub.f32 %f_nrm0, {vreg}, %f_red0;"));
                body.push("mul.f32 %f_nrm0, %f_nrm0, 0f3fb8aa3b;".into());
                body.push(format!("{ex2} %f_nrm0, %f_nrm0;"));
                body.push("mul.f32 %f_nrm0, %f_nrm0, %f_inv_std0;".into());
            }
            RowReduceMode::MultiRmsNormRuntime { .. } => unreachable!(),
        }
        run_prog(
            body,
            &dec.post_prog,
            &post_side_refs,
            &["%f_nrm0", &vreg, "%f_red0"],
            col_reg,
            &|_| true,
            preloaded,
            elem_idx,
        )
    };

    let mut uses_coff2 = false;
    let mut uses_coff4 = false;

    if subwarp_fast {
        // Mode A: zero-SMEM, zero-barrier cooperative subwarp single-pass register-resident path.
        let rows_per_cta = threads / sub_lanes;
        let rows_per_warp = 32 / sub_lanes;
        let n_chunks = dec.row_width_hint / vlen;
        let partial_sub = n_chunks < sub_lanes;
        let sub_shift = sub_lanes.trailing_zeros();
        body.push("mov.u32 %r_ctaid, %ctaid.x; mov.u32 %r_nctaid, %nctaid.x;".into());
        if sub_lanes == 32 {
            body.push("mov.u32 %r_lane_row, 0; mov.u32 %r_sub_lane, %r_lane;".into());
        } else {
            body.push(format!("shr.u32 %r_lane_row, %r_lane, {sub_shift};"));
            body.push(format!("and.b32 %r_sub_lane, %r_lane, {};", sub_lanes - 1));
        }
        body.push(format!("mul.lo.u32 %r_base_row, %r_ctaid, {rows_per_cta};"));
        body.push(format!("mul.lo.u32 %r_col, %r_warp, {rows_per_warp};"));
        body.push("add.u32 %r_base_row, %r_base_row, %r_col;".into());
        body.push(format!("mul.lo.u32 %r_stride, %r_nctaid, {rows_per_cta};"));
        body.push(format!("mul.wide.u32 %rd_c, %r_sub_lane, {vlen};"));
        body.push("cvt.u32.u64 %r_col, %rd_c;".into());
        for out_idx in 0..dec.outputs.len() {
            body.push(format!("mov.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx};"));
        }
        if partial_sub {
            body.push(format!("setp.lt.u32 %p_col, %r_sub_lane, {n_chunks};"));
        }
        body.push("L_row_loop:".into());
        body.push("setp.ge.u32 %p_done, %r_base_row, %r_rows; @%p_done bra L_exit;".into());
        body.push("add.u32 %r_row, %r_base_row, %r_lane_row;".into());
        body.push("setp.lt.u32 %p_row, %r_row, %r_rows;".into());
        if partial_sub {
            body.push("and.pred %p_act, %p_row, %p_col;".into());
        }
        let act_pred = if partial_sub { "%p_act" } else { "%p_row" };
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        for e in 0..vlen as usize {
            body.push(format!("mov.f32 {}, 0f00000000;", vreg_name(0, e)));
        }
        body.push(format!("@!{act_pred} bra L_skip_ld;"));
        emit_row_input_bases(&mut body, &dec.input_specs, sites);
        emit_row_output_bases(&mut body, &dec.outputs, sites, false, vlen, &mut uses_coff2, &mut uses_coff4);
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.pre_prog,
                side_refs: &pre_side_refs,
                vec_entries: &pre_vec_entries,
                reg_prefix: "%rd_pre_vr",
                vlen,
                accurate: dec.accurate,
                check_align: false,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.post_prog,
                side_refs: &post_side_refs,
                vec_entries: &post_vec_entries,
                reg_prefix: "%rd_post_vr",
                vlen,
                accurate: dec.accurate,
                check_align: false,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        if uses_coff2 { body.push("shl.b64 %rd_coff2, %rd_c, 1;".into()); }
        if uses_coff4 { body.push("shl.b64 %rd_coff4, %rd_c, 2;".into()); }
        if has_pre_held {
            run_prog(&mut body, &dec.pre_prog, &pre_side_refs, &[], "0", &|i| pre_held[i], &[], 0);
        }
        emit_eval_pre(&mut body, vlen as usize, true, true);
        for e in 0..vlen as usize {
            let vr = vreg_name(0, e);
            body.push(format!("fma.rn.f32 %f_acc0, {vr}, {vr}, %f_acc0;"));
        }
        body.push("L_skip_ld:".into());
        for delta in [16u32, 8, 4, 2, 1] {
            if delta < sub_lanes {
                body.push("mov.b32 %b_shfl_in, %f_acc0;".into());
                body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                body.push("mov.b32 %f_shfl, %b_shfl_out; add.f32 %f_acc0, %f_acc0, %f_shfl;".into());
            }
        }
        body.push("mov.f32 %f_red0, %f_acc0;".into());
        emit_reduce_post_scalar(&mut body, dec.reduce, dec.accurate);
        body.push(format!("@!{act_pred} bra L_skip_st;"));
        for e in 0..vlen {
            emit_col_elem_idx(&mut body, e);
            emit_preload_vec_chunk_at_elem(&mut body, &dec.post_prog, &post_vec_entries, "%rd_post_vr", vlen, e);
            let outs = emit_eval_post_elem(&mut body, e as usize, "%r_ce", &post_vec_entries, e);
            for &(_, slot_base, first_p, parts, dt) in &post_outs {
                for p in 0..usize::from(parts) {
                    emit_pack_hook_out_elem(&mut body, slot_base + p, dt, e, &outs[first_p + p]);
                }
            }
        }
        emit_store_vec_outs(&mut body, &post_outs);
        body.push("L_skip_st:".into());
        if persistent {
            body.push("add.u32 %r_base_row, %r_base_row, %r_stride; bra L_row_loop;".into());
        }
    } else if cta_fast {
        // Mode B: CTA-wide single-pass register-resident path (`cols == threads * vlen`, zero SMEM staging).
        body.push(format!("mul.wide.u32 %rd_c, %r_tid, {vlen};"));
        body.push("cvt.u32.u64 %r_col, %rd_c;".into());
        body.push("mov.u32 %r_row, %ctaid.x;".into());
        if persistent {
            body.push("mov.u32 %r_stride, %nctaid.x;".into());
            body.push("L_row_loop:".into());
        }
        body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        emit_row_input_bases(&mut body, &dec.input_specs, sites);
        emit_row_output_bases(&mut body, &dec.outputs, sites, false, vlen, &mut uses_coff2, &mut uses_coff4);
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.pre_prog,
                side_refs: &pre_side_refs,
                vec_entries: &pre_vec_entries,
                reg_prefix: "%rd_pre_vr",
                vlen,
                accurate: dec.accurate,
                check_align: false,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.post_prog,
                side_refs: &post_side_refs,
                vec_entries: &post_vec_entries,
                reg_prefix: "%rd_post_vr",
                vlen,
                accurate: dec.accurate,
                check_align: false,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        if uses_coff2 { body.push("shl.b64 %rd_coff2, %rd_c, 1;".into()); }
        if uses_coff4 { body.push("shl.b64 %rd_coff4, %rd_c, 2;".into()); }
        if has_pre_held {
            run_prog(&mut body, &dec.pre_prog, &pre_side_refs, &[], "0", &|i| pre_held[i], &[], 0);
        }
        emit_eval_pre(&mut body, vlen as usize, true, true);
        for k in 0..acc_count {
            let v0 = vreg_name(k, 0);
            body.push(format!("mul.f32 %f_acc{k}, {v0}, {v0};"));
            for e in 1..vlen as usize {
                let ve = vreg_name(k, e);
                body.push(format!("fma.rn.f32 %f_acc{k}, {ve}, {ve}, %f_acc{k};"));
            }
        }
        let acc_pairs_owned: Vec<(String, String)> = (0..acc_count)
            .map(|k| (format!("%f_acc{k}"), format!("%f_red{k}")))
            .collect();
        let acc_pairs: Vec<(&str, &str)> = acc_pairs_owned
            .iter()
            .map(|(a, r)| (a.as_str(), r.as_str()))
            .collect();
        emit_block_reduce_f32_batch(&mut body, &acc_pairs, ReduceOp::Sum, warps, 0, "rr", persistent);
        emit_reduce_post_scalar(&mut body, dec.reduce, dec.accurate);
        for e in 0..vlen {
            emit_col_elem_idx(&mut body, e);
            emit_preload_vec_chunk_at_elem(&mut body, &dec.post_prog, &post_vec_entries, "%rd_post_vr", vlen, e);
            let outs = emit_eval_post_elem(&mut body, e as usize, "%r_ce", &post_vec_entries, e);
            for &(_, slot_base, first_p, parts, dt) in &post_outs {
                for p in 0..usize::from(parts) {
                    emit_pack_hook_out_elem(&mut body, slot_base + p, dt, e, &outs[first_p + p]);
                }
            }
        }
        emit_store_vec_outs(&mut body, &post_outs);
        if persistent {
            body.push("add.u32 %r_row, %r_row, %r_stride; bra L_row_loop;".into());
        }
    } else {
        // Mode C: general vectorized + scalar-tail streaming (CTA-per-row or warp-per-row `sub_lanes == 32`).
        let loop_rows = persistent || wpr_stream;
        if wpr_stream {
            body.push(format!("mul.lo.u32 %r_row, %ctaid.x, {warps}; add.u32 %r_row, %r_row, %r_warp;"));
            if persistent {
                body.push(format!("mul.lo.u32 %r_stride, %nctaid.x, {warps};"));
            }
        } else {
            body.push("mov.u32 %r_row, %ctaid.x;".into());
            if persistent {
                body.push("mov.u32 %r_stride, %nctaid.x;".into());
            }
        }
        if loop_rows && persistent {
            body.push("L_row_loop:".into());
        }
        body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push("mov.u64 %rd_al, 0;".into());
        if explicit {
            emit_row_input_bases(&mut body, &dec.input_specs, sites);
            emit_row_output_bases(&mut body, &dec.outputs, sites, true, vlen, &mut uses_coff2, &mut uses_coff4);
        } else {
            body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
            for (out_idx, &(dt, _)) in dec.outputs.iter().enumerate() {
                let eb = dt.element_bytes();
                if eb == 2 { uses_coff2 = true; } else { uses_coff4 = true; }
                body.push(format!(
                    "mul.lo.u64 %rd_tmp, %rd_row_el, {eb}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                ));
                emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), (vlen * eb).min(16));
            }
        }
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.pre_prog,
                side_refs: &pre_side_refs,
                vec_entries: &pre_vec_entries,
                reg_prefix: "%rd_pre_vr",
                vlen,
                accurate: dec.accurate,
                check_align: true,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        emit_hoist_vec_side_ptrs(
            &mut body,
            VecSideHoist {
                program: &dec.post_prog,
                side_refs: &post_side_refs,
                vec_entries: &post_vec_entries,
                reg_prefix: "%rd_post_vr",
                vlen,
                accurate: dec.accurate,
                check_align: true,
            },
            &mut uses_coff2,
            &mut uses_coff4,
        );
        body.push("and.b64 %rd_al, %rd_al, 15;".into());
        if has_parted_gt1 {
            body.push(format!("and.b64 %rd_tmp, %rd_cols, {}; or.b64 %rd_al, %rd_al, %rd_tmp;", vlen - 1));
        }
        body.push("setp.eq.u64 %p_vec, %rd_al, 0;".into());
        let vec_shift = vlen.trailing_zeros();
        body.push(format!("shr.u64 %rd_vlim, %rd_cols, {vec_shift}; shl.b64 %rd_vlim, %rd_vlim, {vec_shift};"));
        body.push("@!%p_vec mov.u64 %rd_vlim, 0;".into());
        if has_pre_held {
            run_prog(&mut body, &dec.pre_prog, &pre_side_refs, &[], "0", &|i| pre_held[i], &[], 0);
        }

        let chunk_cfg = RowChunkLoop {
            lane_reg: if wpr_stream { "%r_lane" } else { "%r_tid" },
            lane_stride: if wpr_stream { 32 } else { threads },
            vlen,
            uses_coff2,
            uses_coff4,
        };
        let init_acc = match dec.reduce {
            RowReduceMode::Max | RowReduceMode::Softmax => "0fff800000",
            _ => "0f00000000",
        };
        for k in 0..acc_count {
            body.push(format!("mov.f32 %f_acc{k}, {init_acc};"));
        }
        emit_row_reduce_chunks(&mut body, "P1", chunk_cfg, true, |body, lanes| {
            let ltag = if lanes == 1 { "S" } else { "V" };
            emit_eval_pre(body, lanes, true, true);
            if need_stage {
                body.push(format!("@!%p_staged bra L_P1_NOST_{ltag};"));
                emit_smem_stage_f32_io(body, lanes, true);
                body.push(format!("L_P1_NOST_{ltag}:"));
            }
            for e in 0..lanes {
                match dec.reduce {
                    RowReduceMode::Sum | RowReduceMode::Mean | RowReduceMode::LayerNorm { .. } => {
                        body.push(format!("add.f32 %f_acc0, %f_acc0, {};", vreg_name(0, e)));
                    }
                    RowReduceMode::Max | RowReduceMode::Softmax => {
                        body.push(format!("max.f32 %f_acc0, %f_acc0, {};", vreg_name(0, e)));
                    }
                    RowReduceMode::RmsNorm { .. }
                    | RowReduceMode::L2ClipNorm
                    | RowReduceMode::RmsNormRuntime
                    | RowReduceMode::MultiRmsNormRuntime { .. } => {
                        for k in 0..acc_count {
                            let vr = vreg_name(k, e);
                            body.push(format!("fma.rn.f32 %f_acc{k}, {vr}, {vr}, %f_acc{k};"));
                        }
                    }
                }
            }
        });
        let red_op = match dec.reduce {
            RowReduceMode::Max | RowReduceMode::Softmax => ReduceOp::Max,
            _ => ReduceOp::Sum,
        };
        if wpr_stream {
            for k in 0..acc_count {
                emit_warp_reduce_f32(&mut body, &format!("%f_acc{k}"), &format!("%f_red{k}"), red_op);
            }
        } else {
            let acc_pairs_owned: Vec<(String, String)> = (0..acc_count)
                .map(|k| (format!("%f_acc{k}"), format!("%f_red{k}")))
                .collect();
            let acc_pairs: Vec<(&str, &str)> = acc_pairs_owned
                .iter()
                .map(|(a, r)| (a.as_str(), r.as_str()))
                .collect();
            emit_block_reduce_f32_batch(&mut body, &acc_pairs, red_op, warps, 0, "ch_r0", persistent);
        }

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
        match dec.reduce {
            RowReduceMode::LayerNorm { eps_bits } => {
                body.push("mul.f32 %f_mean, %f_red0, %f_inv_cols;".into());
                body.push("mov.f32 %f_acc0, 0f00000000;".into());
                emit_row_reduce_chunks(&mut body, "P1B", chunk_cfg, true, |body, lanes| {
                    emit_load_staged_or_reload(body, "P1B", lanes, true);
                    for e in 0..lanes {
                        body.push(format!("sub.f32 %f_nrm0, {}, %f_mean;", vreg_name(0, e)));
                        body.push("fma.rn.f32 %f_acc0, %f_nrm0, %f_nrm0, %f_acc0;".into());
                    }
                });
                emit_block_reduce_f32_batch(&mut body, &[("%f_acc0", "%f_red0")], ReduceOp::Sum, warps, 0, "ch_v", persistent);
                emit_reduce_post_scalar(&mut body, RowReduceMode::RmsNorm { eps_bits }, dec.accurate);
            }
            RowReduceMode::Softmax => {
                body.push("mov.f32 %f_acc0, 0f00000000;".into());
                emit_row_reduce_chunks(&mut body, "P1B", chunk_cfg, true, |body, lanes| {
                    emit_load_staged_or_reload(body, "P1B", lanes, true);
                    for e in 0..lanes {
                        body.push(format!("sub.f32 %f_nrm0, {}, %f_red0;", vreg_name(0, e)));
                        body.push("mul.f32 %f_nrm0, %f_nrm0, 0f3fb8aa3b;".into());
                        body.push(format!("{ex2} %f_nrm0, %f_nrm0;"));
                        body.push("add.f32 %f_acc0, %f_acc0, %f_nrm0;".into());
                    }
                });
                emit_block_reduce_f32_batch(&mut body, &[("%f_acc0", "%f_sum")], ReduceOp::Sum, warps, 0, "ch_s", persistent);
                if dec.accurate {
                    body.push("div.rn.f32 %f_inv_std0, 0f3f800000, %f_sum;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_inv_std0, %f_sum;".into());
                }
            }
            other => emit_reduce_post_scalar(&mut body, other, dec.accurate),
        }

        emit_row_reduce_chunks(&mut body, "P2", chunk_cfg, false, |body, lanes| {
            if need_pre_in_p2 {
                emit_load_staged_or_reload(body, "P2", lanes, false);
            }
            if lanes == 1 {
                let outs = emit_eval_post_elem(body, 0, "%r_col", &[], 0);
                emit_store_scalar_outs(body, &post_outs, &outs);
            } else {
                for e in 0..vlen {
                    emit_col_elem_idx(body, e);
                    emit_preload_vec_chunk_at_elem(body, &dec.post_prog, &post_vec_entries, "%rd_post_vr", vlen, e);
                    let outs = emit_eval_post_elem(body, e as usize, "%r_ce", &post_vec_entries, e);
                    for &(_, slot_base, first_p, parts, dt) in &post_outs {
                        for p in 0..usize::from(parts) {
                            emit_pack_hook_out_elem(body, slot_base + p, dt, e, &outs[first_p + p]);
                        }
                    }
                }
                emit_store_vec_outs(body, &post_outs);
            }
        });
        if persistent {
            body.push("add.u32 %r_row, %r_row, %r_stride; bra L_row_loop;".into());
        }
    }

    body.push("L_exit:".into());
    if dec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_regs: Vec<String> = vec!["%rd_cols", "%rd_row_el", "%rd_c", "%rd_tmp", "%rd_ptr"]
        .into_iter()
        .map(String::from)
        .collect();
    if !reg_res {
        u64_regs.extend(["%rd_al".into(), "%rd_vlim".into(), "%rd_k".into(), "%rd_col".into()]);
    }
    if uses_smem {
        u64_regs.push("%rd_smem".into());
    }
    if sites.is_some() {
        u64_regs.extend(["%rd_site_rows".into(), "%rd_sr".into(), "%rd_sr_el".into()]);
    }
    if has_parted_gt1 {
        u64_regs.push("%rd_pstep".into());
    }
    if explicit {
        for i in 0..dec.input_specs.len() {
            u64_regs.push(format!("%rd_in{i}"));
        }
    }
    if uses_coff2 { u64_regs.push("%rd_coff2".into()); }
    if uses_coff4 { u64_regs.push("%rd_coff4".into()); }
    for k in 0..pre_vec_entries.len() {
        u64_regs.push(format!("%rd_pre_vr{k}"));
    }
    for k in 0..post_vec_entries.len() {
        u64_regs.push(format!("%rd_post_vr{k}"));
    }
    for out_idx in 0..dec.outputs.len() {
        u64_regs.push(format!("%rd_hkor{out_idx}"));
    }
    let u64_refs: Vec<&str> = u64_regs.iter().map(String::as_str).collect();

    let mut preds = vec!["%p_oob", "%p_done"];
    if !reg_res {
        preds.push("%p_vec");
    }
    if uses_smem {
        preds.extend(["%p_lane0", "%p_w0", "%p_inw"]);
    }
    if dec.stat_out_idx.is_some() {
        preds.push("%p_t0");
    }
    if subwarp_fast {
        preds.extend(["%p_row", "%p_col", "%p_act"]);
    }
    if need_stage {
        preds.push("%p_staged");
    }
    let mut u32s = vec!["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_ce", "%r_col"];
    if !reg_res {
        u32s.push("%r_k");
    }
    if uses_smem {
        u32s.extend(["%r_smem_base", "%r_soff", "%r_saddr"]);
    }
    if need_stage {
        u32s.push("%r_st_base");
    }
    if sites.is_some() {
        u32s.push("%r_site");
    }
    if persistent || subwarp_fast {
        u32s.push("%r_stride");
    }
    if subwarp_fast {
        u32s.extend(["%r_ctaid", "%r_nctaid", "%r_base_row", "%r_lane_row", "%r_sub_lane"]);
    }
    if dec.input_specs.iter().any(|&(_, l)| matches!(l, RowInputLayout::PeriodicRows { period } if period > 1)) {
        u32s.push("%r_per");
    }

    let mut f32s: Vec<String> = vec![
        "%f_mean", "%f_sum", "%f_cols", "%f_inv_cols", "%f_shfl", "%f_wacc",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for k in 0..acc_count {
        f32s.push(format!("%f_acc{k}"));
        f32s.push(format!("%f_red{k}"));
        f32s.push(format!("%f_inv_std{k}"));
        f32s.push(format!("%f_nrm{k}"));
    }
    for s_idx in 0..f32_scalars.len() {
        f32s.push(format!("%f_sc{s_idx}"));
    }
    let f32_refs: Vec<&str> = f32s.iter().map(String::as_str).collect();
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(PtxType::F32, &f32_refs),
    ];
    if acc_count == 1 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_v", vlen));
    } else {
        for k in 0..acc_count {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, &format!("%f_v{k}_"), vlen));
        }
    }
    push_pack_out_reg_decls(&mut reg_decls, &pack_slot_dts, vlen);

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

    #[test]
    fn lower_tiled_row_reduce_program_runs_rmsnorm_with_weight_aux_and_alignment() {
        use rime_schedule::tile_graph::{
            RowReduceMode, RowReduceProgramConfig, TileOpAttachment, build_tiled_row_reduce_program,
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
                    (ScalarDType::Bf16, false),
                    (ScalarDType::Bf16, false),
                    (ScalarDType::Bf16, true),
                ],
                output_dtypes: vec![ScalarDType::Bf16, ScalarDType::Bf16],
                aux_sources: vec![(false, 1)],
                stage_cap_elems: stage_cap,
                smem_bytes,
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
