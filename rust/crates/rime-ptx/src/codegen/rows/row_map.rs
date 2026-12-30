//! Stage 4 general row-wise element-program composite (`rime.row_map`, `#![forbid(unsafe_code)]`).
//!
//! Runs any `lanes == 0` [`Program`] over `[R, C]` rows: inputs are arbitrary typed [`hooks::Side`]
//! operands (`Row` `[R, C]`, `Parted` `[R, P*C]`, per-row scalars `[R]`, per-col vectors `[C]`,
//! broadcast scalars `[1]`, etc.), and outputs partition `program.outputs()` 1-to-1 into typed
//! `Row` (`[R, C]`), `Parted` (`[R, P*C]`), or per-row `RowSums` (`[R, K]`) buffers. Retires
//! standalone Pallas `rows.pointwise` callers such as `gemm/pulled.py` (`PROLOGUE_PULLBACK`,
//! unpacked and packed in-place, with optional grouped row mask).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule,
    dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::emit::{Run, col_vector_sides, held_over};
use crate::codegen::hooks::{Axis, Coordinate, Dtype, Extent, Kind, Program};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    OUTPUT_REG, RowHookRole, check_param_budget, emit_load_output_ptrs,
    emit_load_row_col_vector_sides, emit_load_side_ptrs, emit_pack_hook_out_elem,
    emit_program_where_preloaded, emit_store_parted_output, emit_store_row_output,
    emit_store_rowsum_lane, emit_store_rowsum_output, emit_vec_store_b32, hook_out_io_dtype,
    target_thread_reg_budget, validate_row_program,
};
use crate::codegen::rows::plan::{
    ROW_CONTROL_REGISTERS, RowLaunchPlan, RowSpecError, derive_row_launch_plan,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_or_aligned_ptr, emit_warp_prefix_reduce_f32,
    emit_warp_reduce_f32, finalize_planned_row_kernel, plain_row_abi, plan_row_kernel,
};

/// One logical output buffer of [`RowMapSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowMapOut {
    /// `[R, C]` elementwise output (consumes 1 `Program` output).
    Row(Dtype),
    /// `[R, parts * C]` packed output (`parts >= 1`, consumes `parts` `Program` outputs).
    Parted { parts: u16, dtype: Dtype },
    /// `[R, count]` per-row FP32 reduction rounded once to `dtype` (`count >= 1`, consumes `count`
    /// `Program` outputs).
    RowSums { count: u16, dtype: Dtype },
}

impl RowMapOut {
    pub const fn dtype(self) -> Dtype {
        match self {
            Self::Row(d) | Self::Parted { dtype: d, .. } | Self::RowSums { dtype: d, .. } => d,
        }
    }

    pub const fn program_outputs(self) -> usize {
        match self {
            Self::Row(_) => 1,
            Self::Parted { parts, .. } => parts as usize,
            Self::RowSums { count, .. } => count as usize,
        }
    }

    pub fn tag_string(self) -> String {
        match self {
            Self::Row(d) => format!("row:{}", d.tag()),
            Self::Parted { parts, dtype } => format!("parted:{parts}:{}", dtype.tag()),
            Self::RowSums { count, dtype } => format!("rowsums:{count}:{}", dtype.tag()),
        }
    }

    /// Reconstructs `RowMapOut` descriptors from wire entries `(kind_tag, count)` (`0=Row`,
    /// `1=Parted`, `2=RowSums`), validating 1-to-1 coverage and uniform dtype per group.
    pub fn from_wire(entries: &[(u8, u16)], program: &Program) -> Result<Vec<Self>, String> {
        if entries.is_empty() {
            return Err("row_map outputs must be non-empty".into());
        }
        let mut outs = Vec::with_capacity(entries.len());
        let mut offset = 0usize;
        for &(tag, count) in entries {
            let n = match tag {
                0 => {
                    if count != 1 {
                        return Err(format!("row_map Row output expects count 1, got {count}"));
                    }
                    1usize
                }
                1 | 2 => {
                    if count == 0 {
                        return Err("row_map Parted/RowSums count must be > 0".into());
                    }
                    count as usize
                }
                other => return Err(format!("unknown row_map output tag {other}")),
            };
            let Some(slice) = program.outputs().get(offset..offset + n) else {
                return Err("row_map outputs exceed program outputs".into());
            };
            let dt = slice[0].dtype;
            if slice.iter().any(|o| o.dtype != dt) {
                return Err("row_map Parted/RowSums outputs must share one dtype".into());
            }
            if tag == 2 && dt.kind() != Kind::F32 {
                return Err("row_map RowSums output must have a floating-point dtype".into());
            }
            outs.push(match tag {
                0 => Self::Row(dt),
                1 => Self::Parted { parts: count, dtype: dt },
                2 => Self::RowSums { count, dtype: dt },
                _ => unreachable!(),
            });
            offset += n;
        }
        if offset != program.outputs().len() {
            return Err("row_map outputs do not cover all program outputs".into());
        }
        Ok(outs)
    }

    /// Parses comma-separated `"row,parted:2,rowsums:4"` (or empty -> all `Row`) against `program`.
    pub fn parse_list(spec_str: Option<&str>, program: &Program) -> Result<Vec<Self>, String> {
        let Some(raw) = spec_str.map(str::trim).filter(|s| !s.is_empty()) else {
            if program.outputs().is_empty() {
                return Err("row_map program must declare at least one output".into());
            }
            return Ok(program.outputs().iter().map(|o| Self::Row(o.dtype)).collect());
        };
        let mut entries = Vec::new();
        for tok in raw.split(',').map(str::trim) {
            if tok.is_empty() {
                return Err("empty entry in row_map outputs".into());
            }
            if tok == "row" {
                entries.push((0u8, 1u16));
            } else if let Some(rest) = tok.strip_prefix("parted:") {
                let parts: u16 = rest
                    .parse()
                    .map_err(|_| format!("invalid row_map parted count {rest:?}"))?;
                entries.push((1u8, parts));
            } else if let Some(rest) = tok.strip_prefix("rowsums:") {
                let count: u16 = rest
                    .parse()
                    .map_err(|_| format!("invalid row_map rowsums count {rest:?}"))?;
                entries.push((2u8, count));
            } else {
                return Err(format!("unsupported row_map output {tok:?}"));
            }
        }
        Self::from_wire(&entries, program)
    }
}

/// Hardware/scheduling parameters for a Stage 4 `rime.row_map` kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowMapSpec {
    pub target_sm: TargetSm,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

fn validate_row_map_inputs(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, usize), RowSpecError> {
    if spec.target_sm != facts.target_sm {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    validate_row_program(program, 0, facts)?;
    if program.sides().is_empty() || outputs.is_empty() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut offset = 0usize;
    let mut total_rowsums = 0usize;
    for &out in outputs {
        let count = out.program_outputs();
        if count == 0 {
            return Err(RowSpecError::InvalidChainConfig);
        }
        let Some(slice) = program.outputs().get(offset..offset + count) else {
            return Err(RowSpecError::InvalidChainConfig);
        };
        if slice.iter().any(|o| o.dtype != out.dtype()) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        if matches!(out, RowMapOut::RowSums { .. }) {
            if out.dtype().kind() != Kind::F32 {
                return Err(RowSpecError::InvalidChainConfig);
            }
            total_rowsums += count;
        }
        offset += count;
    }
    if offset != program.outputs().len() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let live_regs = ROW_CONTROL_REGISTERS + 16 + u32::try_from(total_rowsums).unwrap_or(255);
    if live_regs > facts.thread_registers {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let plan = derive_row_launch_plan(
        ReductionIoDType::Bf16,
        spec.row_width_hint,
        0,
        false,
        spec.threads_per_block,
        facts,
    )?;
    Ok((plan, total_rowsums))
}

fn row_map_legalize_dtype(program: &Program) -> ReductionIoDType {
    let any_bf16 = program.sides().iter().any(|s| matches!(s.dtype, Dtype::Bf16))
        || program.outputs().iter().any(|o| matches!(o.dtype, Dtype::Bf16));
    if any_bf16 {
        ReductionIoDType::Bf16
    } else {
        ReductionIoDType::F32
    }
}

type RowMapAnchor = (usize, u8, u16);

fn row_map_anchors(program: &Program) -> Result<(RowMapAnchor, RowMapAnchor), RowSpecError> {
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

/// Shared SMEM byte footprint for batched `rime.row_map` `RowSums` cross-warp reduction
/// (`0` for 1-warp CTAs or zero rowsums; `align_up(total_rowsums * warps * 4, 128)` otherwise).
pub(crate) fn row_map_smem_bytes(
    total_rowsums: usize,
    warps: u32,
    max_smem_bytes: u32,
) -> Result<u32, RowSpecError> {
    if total_rowsums == 0 || warps <= 1 {
        return Ok(0);
    }
    let bytes = u32::try_from(total_rowsums)
        .ok()
        .and_then(|n| n.checked_mul(warps * 4))
        .and_then(|b| b.checked_next_multiple_of(128))
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    if bytes > max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    Ok(bytes)
}

fn plan_row_map_inner(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, usize, PlannedRowKernel), RowSpecError> {
    let (plan, total_rowsums) = validate_row_map_inputs(spec, program, outputs, facts)?;
    let ((r_idx, r_dim, r_div), (c_idx, c_dim, c_div)) = row_map_anchors(program)?;
    let r_arg = u8::try_from(r_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let c_arg = u8::try_from(c_idx).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let rows_ext = Extent { arg: r_arg, dim: r_dim, div: r_div };
    let cols_ext = Extent { arg: c_arg, dim: c_dim, div: c_div };

    let mut side_specs = program
        .side_specs(rows_ext, cols_ext, DimConstraint::AnyPos)
        .ok_or(RowSpecError::InvalidChainConfig)?;
    // Replace self-referential anchor constraints with their intrinsic divisibilities.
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

    let mut params = Vec::with_capacity(side_specs.len() + outputs.len() + 2);
    let mut param_roles = Vec::with_capacity(side_specs.len() + outputs.len() + 2);
    let mut scalar_rules = Vec::with_capacity(side_specs.len() + outputs.len() + 2);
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

    let mut ret_specs = Vec::with_capacity(outputs.len());
    let mut allowed_aliases = Vec::new();
    for (out_idx, &out) in outputs.iter().enumerate() {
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
            dtype_mask: dtype_bit(out.dtype().buffer()),
            rank: Some(2),
            dims,
            same_dtype_as_arg: None,
        };
        // Thread `(row, col)` reads every element before storing any output, so any `Row` or
        // `Parted` output may safely alias a side operand spanning the exact same `(row, col)`
        // element geometry (e.g. `PROLOGUE_PULLBACK`'s in-place packed `gate||up`).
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
    let smem_bytes = row_map_smem_bytes(total_rowsums, plan.warps_per_block, facts.max_smem_bytes)?;
    let min_cta_per_sm = if smem_bytes <= facts.max_smem_bytes / 2 {
        plan.min_cta_per_sm
    } else {
        1
    };
    let mut formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
    });
    formal_abi.allowed_aliases = allowed_aliases;
    let mut plan = plan;
    if smem_bytes <= 1024 && plan.threads_per_block <= 256 {
        let per_cta_smem = smem_bytes.saturating_add(facts.reserved_smem_per_cta).max(1);
        let max_by_smem = facts.smem_per_sm / per_cta_smem;
        let reg_budget = if !spec.accurate && outputs.len() <= 4 && program.nodes().len() <= 64 {
            48
        } else {
            64
        };
        let max_by_regs = facts.block_registers / (reg_budget * plan.threads_per_block);
        let max_by_thr = facts.resident_threads / plan.threads_per_block;
        plan.min_cta_per_sm = max_by_regs
            .min(max_by_thr)
            .min(max_by_smem)
            .min(facts.resident_blocks)
            .max(plan.min_cta_per_sm);
    }
    let planned = plan_row_kernel(
        spec.target_sm,
        row_map_legalize_dtype(program),
        plan.threads_per_block,
        min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, total_rowsums, planned))
}

/// Plans a Stage 4 `rime.row_map` kernel without emitting PTX or auditing.
pub fn plan_row_map_with_facts(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_map_inner(spec, program, outputs, facts).map(|(_, _, planned)| planned)
}

/// Copyable pricing & vectorization summary for a `rime.row_map` program + outputs, shared
/// between PTX emission (`row_map_vec_elems`) and Stage 4 cost ranking (`codegen::cost`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RowMapPriceOpts {
    pub io_bytes: u32,
    pub row_sums: u32,
    pub ops: u32,
    /// All outputs are vectorizable (`Bf16`/`F16`/`F32`) and `row_sums == 0`.
    pub vectorizable: bool,
    /// Maximum output element byte width (`2` or `4`) when `vectorizable`.
    pub max_out_bytes: u32,
    /// Total packed output bytes per column across all outputs.
    pub out_bytes_per_col: u32,
    /// Total narrow (`< 4 B`) output slots across all outputs.
    pub out_narrow_slots: u32,
    /// Any output is multi-part `Parted { parts > 1 }` (forces scalar fallback when `cols % vlen != 0`).
    pub has_parted_gt1: bool,
    /// Count of `col_vector_sides(program, 8)` operands.
    pub vec_sides_8: u32,
    /// Count of `col_vector_sides(program, 4)` operands.
    pub vec_sides_4: u32,
    /// Whether any `col_vector_sides(program, 8)` operand has `Dtype::F32`.
    pub any_f32_col_side: bool,
}

/// Summarizes a `rime.row_map` program and outputs for Stage 4 cost ranking and shared
/// vectorization/register budgeting.
pub fn row_map_price_opts(program: &Program, outputs: &[RowMapOut]) -> RowMapPriceOpts {
    let io_bytes: u32 = program
        .sides()
        .iter()
        .filter(|s| !matches!(s.index.row, Axis::Broadcast) && !matches!(s.index.col, Axis::Broadcast))
        .map(|s| s.dtype.bytes())
        .sum::<u32>()
        + outputs
            .iter()
            .map(|o| match *o {
                RowMapOut::Row(d) => d.bytes(),
                RowMapOut::Parted { parts, dtype } => u32::from(parts) * dtype.bytes(),
                RowMapOut::RowSums { .. } => 0,
            })
            .sum::<u32>();
    let row_sums: u32 = outputs
        .iter()
        .map(|o| match *o {
            RowMapOut::RowSums { count, .. } => u32::from(count),
            _ => 0,
        })
        .sum();
    let ops = (program.nodes().len() as u32).max(1);
    let mut vectorizable = outputs
        .iter()
        .any(|o| matches!(o, RowMapOut::Row(_) | RowMapOut::Parted { .. }));
    let mut max_out_bytes = 0u32;
    let mut out_bytes_per_col = 0u32;
    let mut out_narrow_slots = 0u32;
    let mut has_parted_gt1 = false;
    if vectorizable {
        for &out in outputs {
            if matches!(out, RowMapOut::RowSums { .. }) {
                continue;
            }
            let Some(io) = hook_out_io_dtype(out.dtype()) else {
                vectorizable = false;
                break;
            };
            if matches!(out, RowMapOut::Parted { parts, .. } if parts > 1) {
                has_parted_gt1 = true;
            }
            let eb = io.element_bytes();
            let slots = out.program_outputs() as u32;
            max_out_bytes = max_out_bytes.max(eb);
            out_bytes_per_col = out_bytes_per_col.saturating_add(slots.saturating_mul(eb));
            if eb < 4 {
                out_narrow_slots = out_narrow_slots.saturating_add(slots);
            }
        }
    }
    let (vec_sides_8, vec_sides_4, any_f32_col_side) = if vectorizable {
        let s8 = col_vector_sides(program, 8);
        let s4 = col_vector_sides(program, 4);
        let any_f32 = s8
            .iter()
            .any(|&(s, _)| matches!(program.sides()[usize::from(s)].dtype, Dtype::F32));
        (s8.len() as u32, s4.len() as u32, any_f32)
    } else {
        (0, 0, false)
    };
    RowMapPriceOpts {
        io_bytes,
        row_sums,
        ops,
        vectorizable,
        max_out_bytes,
        out_bytes_per_col,
        out_narrow_slots,
        has_parted_gt1,
        vec_sides_8,
        vec_sides_4,
        any_f32_col_side,
    }
}

/// Shared hardware-register-bounded column vector width (`8`, `4`, or `1`) and estimated live
/// register footprint for `rime.row_map` at `threads` threads/CTA.
pub(crate) fn row_map_vec_width_and_regs(
    opts: RowMapPriceOpts,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> (u32, u32) {
    let scalar_regs = 40u32.saturating_add(opts.row_sums).min(facts.thread_registers);
    if !opts.vectorizable {
        return (1, scalar_regs);
    }
    let per_thread = target_thread_reg_budget(threads, facts);
    // `col_vector_sides` allocates 4 slots per F32 side (`4 * 4 = 16 B` at `v = 4`), so cap to
    // `v = 4` whenever any F32 vector side or F32 output is present.
    let start_v = if opts.max_out_bytes == 4 || opts.any_f32_col_side { 4 } else { 8 };
    let mut v = start_v;
    while v >= 4 {
        let side_count = if v == 8 { opts.vec_sides_8 } else { opts.vec_sides_4 };
        let side_regs = side_count.saturating_mul(4);
        let out_packed_regs = opts.out_bytes_per_col.saturating_mul(v) / 4;
        let est_regs = ROW_CONTROL_REGISTERS
            .saturating_add(32)
            .saturating_add(side_regs)
            .saturating_add(out_packed_regs)
            .saturating_add(opts.out_narrow_slots)
            .saturating_add(opts.row_sums);
        if est_regs <= per_thread {
            return (v, est_regs);
        }
        v /= 2;
    }
    (1, scalar_regs)
}

/// Selects hardware-register-bounded column vector width (`8`, `4`, or `1`) and `col_vector_sides`
/// for pointwise `rime.row_map`, sharing [`row_map_vec_width_and_regs`] with `codegen::cost`.
fn row_map_vec_elems(
    program: &Program,
    outputs: &[RowMapOut],
    threads: u32,
    facts: NvidiaTargetFacts,
) -> (u32, Vec<(u8, u32)>) {
    let (vlen, _) = row_map_vec_width_and_regs(row_map_price_opts(program, outputs), threads, facts);
    let vec_sides = if vlen > 1 { col_vector_sides(program, vlen) } else { Vec::new() };
    (vlen, vec_sides)
}

/// Emits a certified Stage 4 `rime.row_map` kernel for `program` and `outputs`.
pub fn emit_row_map_ptx_with_facts(
    spec: RowMapSpec,
    program: &Program,
    outputs: &[RowMapOut],
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, total_rowsums, planned) = plan_row_map_inner(spec, program, outputs, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let stride = plan.threads_per_block;

    let mut sig = program.canonical();
    for out in outputs {
        sig.push('|');
        sig.push_str(&out.tag_string());
    }
    let spec_key = format!(
        "rime_rows_map_{}{}_t{}_mc{}_{}_{}",
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        stride,
        plan.min_cta_per_sm,
        sig,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rows_map", &spec_key);

    let (vlen, vec_sides) = row_map_vec_elems(program, outputs, stride, facts);
    let can_vec = vlen > 1;
    let held = held_over(program, Run { along: Coordinate::Col, length: 0 });
    let has_held = held.iter().any(|&h| h);

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 general row-wise element program (rime.row_map)".into());
    if spec.uses_pdl {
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
        // Hoist column-invariant nodes (row-indexed masks/scales, constants) once per row.
        emit_program_where_preloaded(
            &mut body,
            program,
            RowHookRole::Cotangent,
            &[],
            "%r_row",
            "0",
            "%r_rows",
            "%r_cols",
            spec.accurate,
            |i| held[i],
            &[],
            0,
        );
    }
    let uses_smem = total_rowsums > 0 && plan.warps_per_block > 1;
    if total_rowsums > 0 {
        if uses_smem {
            body.push("and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
            body.push("mov.u64 %rd_smem_tmp, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        }
        for slot in 0..total_rowsums {
            body.push(format!("mov.f32 %f_rs{slot}, 0f00000000;"));
        }
    }

    enum VecOutSlot {
        Pack(usize, ReductionIoDType),
        RowSum(usize),
    }
    let mut slot_dts: Vec<ReductionIoDType> = Vec::new();
    let mut vec_slots: Vec<VecOutSlot> = Vec::new();
    let mut vec_out_ptrs: Vec<usize> = Vec::new();
    if can_vec {
        let mut has_parted_gt1 = false;
        let mut rs_cursor = 0usize;
        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push("mov.u64 %rd_al, 0;".into());
        for (out_idx, &out) in outputs.iter().enumerate() {
            match out {
                RowMapOut::Row(d) => {
                    let dt = hook_out_io_dtype(d).expect("vectorized row_map output");
                    let eb = dt.element_bytes();
                    let pack_idx = slot_dts.len();
                    slot_dts.push(dt);
                    vec_slots.push(VecOutSlot::Pack(pack_idx, dt));
                    vec_out_ptrs.push(out_idx);
                    body.push(format!(
                        "mul.lo.u64 %rd_tmp, %rd_row_el, {eb}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                    ));
                    emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), vlen * eb);
                }
                RowMapOut::Parted { parts, dtype } => {
                    let dt = hook_out_io_dtype(dtype).expect("vectorized row_map output");
                    let eb = dt.element_bytes();
                    if parts > 1 {
                        has_parted_gt1 = true;
                    }
                    for _ in 0..parts {
                        let pack_idx = slot_dts.len();
                        slot_dts.push(dt);
                        vec_slots.push(VecOutSlot::Pack(pack_idx, dt));
                    }
                    vec_out_ptrs.push(out_idx);
                    let row_mult = u32::from(parts) * eb;
                    body.push(format!(
                        "mul.lo.u64 %rd_tmp, %rd_row_el, {row_mult}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                    ));
                    emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), vlen * eb);
                }
                RowMapOut::RowSums { count, .. } => {
                    for _ in 0..count {
                        vec_slots.push(VecOutSlot::RowSum(rs_cursor));
                        rs_cursor += 1;
                    }
                }
            }
        }
        body.push("cvt.u32.u64 %r_vtmp, %rd_al; and.b32 %r_vtmp, %r_vtmp, 15;".into());
        if has_parted_gt1 {
            body.push(format!("and.b32 %r_vchk, %r_cols, {}; or.b32 %r_vtmp, %r_vtmp, %r_vchk;", vlen - 1));
        }
        body.push("setp.eq.u32 %p_vec, %r_vtmp, 0;".into());
        body.push(format!("and.b32 %r_vlim, %r_cols, {:#x};", !(vlen - 1)));
        body.push("selp.u32 %r_vlim, %r_vlim, 0, %p_vec;".into());
        body.push("cvt.u64.u32 %rd_vlim, %r_vlim;".into());
        body.push(format!("mul.wide.u32 %rd_col, %r_tid, {vlen};"));
        body.push("L_rm_vec: setp.ge.u64 %p_done, %rd_col, %rd_vlim; @%p_done bra L_rm_vec_end;".into());
        body.push("cvt.u32.u64 %r_col, %rd_col;".into());
        if !vec_sides.is_empty() {
            emit_load_row_col_vector_sides(
                &mut body,
                program,
                RowHookRole::Cotangent,
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
                &vec_sides,
                vlen,
                "RM",
            );
        }
        for e in 0..vlen {
            if e == 0 {
                body.push("mov.u32 %r_ce, %r_col;".into());
            } else {
                body.push(format!("add.u32 %r_ce, %r_col, {e};"));
            }
            let out_regs = emit_program_where_preloaded(
                &mut body,
                program,
                RowHookRole::Cotangent,
                &[],
                "%r_row",
                "%r_ce",
                "%r_rows",
                "%r_cols",
                spec.accurate,
                |i| !held[i],
                &vec_sides,
                e,
            );
            for (slot, hreg) in vec_slots.iter().zip(&out_regs) {
                match *slot {
                    VecOutSlot::Pack(pack_idx, dt) => {
                        emit_pack_hook_out_elem(&mut body, pack_idx, dt, e, hreg);
                    }
                    VecOutSlot::RowSum(rs_slot) => {
                        body.push(format!("add.f32 %f_rs{rs_slot}, %f_rs{rs_slot}, {hreg};"));
                    }
                }
            }
        }
        let mut cursor = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            match out {
                RowMapOut::Row(d) => {
                    let dt = hook_out_io_dtype(d).expect("vectorized row_map output");
                    let eb = dt.element_bytes();
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_col, {eb}; add.u64 %rd_ptr, %rd_hkor{out_idx}, %rd_tmp;"));
                    emit_vec_store_b32(&mut body, "%rd_ptr", &format!("%r_ho{cursor}_"), vlen, dt);
                    cursor += 1;
                }
                RowMapOut::Parted { parts, dtype } => {
                    let dt = hook_out_io_dtype(dtype).expect("vectorized row_map output");
                    let eb = dt.element_bytes();
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_col, {eb}; add.u64 %rd_ptr, %rd_hkor{out_idx}, %rd_tmp;"));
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
                RowMapOut::RowSums { .. } => {}
            }
        }
        body.push(format!("add.u64 %rd_col, %rd_col, {}; bra L_rm_vec; L_rm_vec_end:", u64::from(stride) * u64::from(vlen)));
        body.push("add.u64 %rd_col, %rd_vlim, %rd_tid;".into());
    } else {
        body.push("mov.u64 %rd_col, %rd_tid;".into());
    }

    body.push("L_rm_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra L_rm_end;".into());
    body.push("cvt.u32.u64 %r_col, %rd_col;".into());
    let out_regs = emit_program_where_preloaded(
        &mut body,
        program,
        RowHookRole::Cotangent,
        &[],
        "%r_row",
        "%r_col",
        "%r_rows",
        "%r_cols",
        spec.accurate,
        |i| !held[i],
        &[],
        0,
    );
    let mut k = 0usize;
    let mut rs_slot = 0usize;
    for (out_idx, &out) in outputs.iter().enumerate() {
        match out {
            RowMapOut::Row(dt) => {
                emit_store_row_output(
                    &mut body,
                    out_idx,
                    &out_regs[k],
                    dt,
                    "%r_row",
                    "%r_col",
                    "%r_cols",
                );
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
                    body.push(format!(
                        "add.f32 %f_rs{rs_slot}, %f_rs{rs_slot}, {};",
                        out_regs[k]
                    ));
                    rs_slot += 1;
                    k += 1;
                }
            }
        }
    }
    body.push(format!("add.u64 %rd_col, %rd_col, {stride}; bra L_rm_col; L_rm_end:"));

    if total_rowsums > 0 {
        // Batched single-barrier CTA reduction across all `RowSums` slots: warp-reduce every slot,
        // publish all warp partials into disjoint `[slot * warps * 4 + warp * 4]` SMEM slots behind
        // ONE `bar.sync 0`, then finish in warp 0 and write all results from thread 0 (0 barriers
        // for 1-warp CTAs, 1 barrier total instead of `2 * total_rowsums` for multi-warp CTAs).
        let warps = plan.warps_per_block;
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
        // Convergent warp-0 lane-parallel stores: every lane in warp 0 holds all final `%f_rs{slot}`
        // values after the butterfly reduction, so each chunk of up to 32 outputs selects its lane's
        // value via branchless `selp.f32` and issues ONE coalesced warp store (`stride >= 32 elems`
        // per lane, `coalesced-stores` clean across all floating-point dtypes and alignments).
        let mut slot = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            if let RowMapOut::RowSums { count, dtype } = out {
                let count_u32 = u32::from(count);
                if count_u32 == 1 {
                    body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_rm_rs_sk_{out_idx};"));
                    emit_store_rowsum_output(
                        &mut body,
                        out_idx,
                        &format!("%f_rs{slot}"),
                        dtype,
                        "%r_row",
                        0,
                        1,
                    );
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
    if spec.uses_pdl {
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
        for &out_idx in &vec_out_ptrs {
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
        Emitter::RowMap,
        facts,
        planned,
        kernel_name,
        uses_smem.then(|| "smem_row".into()),
        reg_decls,
        body,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::hooks::{Builder, Index};
    use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};

    #[test]
    fn row_map_batched_rowsums_matches_oracle_across_single_and_multi_warp() {
        let p = {
            let mut b = Builder::new(0);
            for part in 0..4u16 {
                let s = b
                    .side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Part { at: part, count: 4 } })
                    .unwrap();
                b.output(s, Dtype::F32).unwrap();
            }
            b.finish().unwrap()
        };
        let outs = [RowMapOut::RowSums { count: 4, dtype: Dtype::F32 }];
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let (rows, cols) = (2usize, 130usize);
        let input: Vec<f32> = (0..rows * 4 * cols)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let mut want = vec![0.0f64; rows * 4];
        for r in 0..rows {
            for part in 0..4 {
                for c in 0..cols {
                    want[r * 4 + part] += f64::from(input[(r * 4 + part) * cols + c]);
                }
            }
        }
        for &(threads, uses_pdl, want_smem) in &[
            (32u32, false, 0u32),
            (64u32, false, 128u32),
            (128u32, true, 128u32),
            (192u32, false, 128u32),
            (512u32, false, 256u32),
        ] {
            let spec = RowMapSpec {
                target_sm: TargetSm::Sm103a,
                accurate: false,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: cols as u32,
            };
            let k = emit_row_map_ptx_with_facts(spec, &p, &outs, facts).unwrap();
            assert_eq!(k.smem_bytes, want_smem, "threads={threads} SMEM mismatch");
            assert_eq!(
                row_map_smem_bytes(4, threads / 32, facts.max_smem_bytes).unwrap(),
                want_smem,
                "shared SMEM sizer must match emitted kernel"
            );
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_hook_s0", ParamVal::Buf(0)),
                    ("p_hook_s1", ParamVal::Buf(0)),
                    ("p_hook_s2", ParamVal::Buf(0)),
                    ("p_hook_s3", ParamVal::Buf(0)),
                    ("p_hook_o0", ParamVal::Buf(1)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![f32_bytes(&input), vec![0u8; rows * 4 * 4]],
            );
            let got = read_f32s(&res.buffers[1]);
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!((f64::from(g) - w).abs() < 1e-4, "threads={threads} idx={i}: got={g} want={w}");
            }
        }
    }

    #[test]
    fn row_map_vectorized_pointwise_and_parted_match_scalar_across_alignment_and_tails() {
        use crate::codegen::hooks::{Binary, Compare};
        use crate::codegen::machine::launch::{bf16_bytes, read_bf16s};

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        // 1. Two-output BF16 `Row` map with 3 column-contiguous BF16 sides + 1 hoisted `U8`
        //    row mask (`Index::ROW`) over non-multiple-of-8 width (`cols = 19`, 2 vector chunks +
        //    3-element tail): exercises `held_over`, 128-bit `col_vector_sides`, 128-bit `v4.b32`
        //    stores, misaligned input fallback (`p_hook_s0`), and misaligned output fallback (`p_hook_o1`).
        let prog = {
            let mut b = Builder::new(0);
            let g = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let u = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let dy = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let act = b.side(Dtype::U8, Index::ROW).unwrap();
            let zero_u = b.integer(0).unwrap();
            let live = b.compare(Compare::Ne, act, zero_u).unwrap();
            let zero_f = b.constant(0.0).unwrap();
            let gu = b.binary(Binary::Mul, g, u).unwrap();
            let dg = b.binary(Binary::Add, gu, dy).unwrap();
            let du = b.binary(Binary::Sub, u, dy).unwrap();
            let dg_m = b.select(live, dg, zero_f).unwrap();
            let du_m = b.select(live, du, zero_f).unwrap();
            b.output(dg_m, Dtype::Bf16).unwrap();
            b.output(du_m, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let outs = [RowMapOut::Row(Dtype::Bf16), RowMapOut::Row(Dtype::Bf16)];
        let (rows, cols) = (3usize, 19usize);
        let spec = RowMapSpec {
            target_sm: TargetSm::Sm103a,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };
        assert_eq!(row_map_vec_elems(&prog, &outs, 32, facts).0, 8);
        let k = emit_row_map_ptx_with_facts(spec, &prog, &outs, facts).unwrap();
        let g_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17 - 0.3).sin()).collect();
        let u_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.23 + 0.1).cos()).collect();
        let dy_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.11 - 0.5).sin() * 0.7).collect();
        let act_b = vec![1u8, 0u8, 1u8];
        let prepend = |n: usize, data: &[u8]| {
            let mut v = vec![0u8; n];
            v.extend_from_slice(data);
            v
        };
        let run = |shift_s0: usize, shift_o1: usize| {
            let g_b = prepend(shift_s0, &bf16_bytes(&g_v));
            let u_b = bf16_bytes(&u_v);
            let dy_b = bf16_bytes(&dy_v);
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_hook_s0", if shift_s0 > 0 { ParamVal::BufFrom(0, shift_s0) } else { ParamVal::Buf(0) }),
                    ("p_hook_s1", ParamVal::Buf(1)),
                    ("p_hook_s2", ParamVal::Buf(2)),
                    ("p_hook_s3", ParamVal::Buf(3)),
                    ("p_hook_o0", ParamVal::Buf(4)),
                    ("p_hook_o1", if shift_o1 > 0 { ParamVal::BufFrom(5, shift_o1) } else { ParamVal::Buf(5) }),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    g_b,
                    u_b,
                    dy_b,
                    act_b.clone(),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; shift_o1 + rows * cols * 2],
                ],
            );
            (res.buffers[4].clone(), res.buffers[5][shift_o1..].to_vec())
        };
        let aligned = run(0, 0);
        assert_eq!(aligned, run(2, 0), "misaligned input side must match aligned vector path");
        assert_eq!(aligned, run(0, 2), "misaligned output must match aligned vector path");
        // Row 1 is masked off (`act[1] == 0`), rows 0 & 2 non-zero.
        let o0 = read_bf16s(&aligned.0);
        assert!(o0[cols..2 * cols].iter().all(|&v| v == 0.0), "masked row 1 must be zero");
        assert!(o0[..cols].iter().any(|&v| v != 0.0), "active row 0 must be non-zero");

        // 2. In-place `Parted { parts: 2, dtype: F32 }` (`vlen = 4`) aliasing input side 0 on
        //    both `cols = 16` (vector path) and `cols = 10` (`parts > 1` non-divisible scalar fallback).
        let p_parted = {
            let mut b = Builder::new(0);
            let s = b
                .declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Parts(2) })
                .unwrap();
            let p0 = b.entry(s, 0).unwrap();
            let p1 = b.entry(s, 1).unwrap();
            let sum = b.binary(Binary::Add, p0, p1).unwrap();
            let diff = b.binary(Binary::Sub, p0, p1).unwrap();
            b.output(sum, Dtype::F32).unwrap();
            b.output(diff, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let p_outs = [RowMapOut::Parted { parts: 2, dtype: Dtype::F32 }];
        assert_eq!(row_map_vec_elems(&p_parted, &p_outs, 32, facts).0, 4);
        let kp = emit_row_map_ptx_with_facts(spec, &p_parted, &p_outs, facts).unwrap();
        for p_cols in [16usize, 10usize] {
            let inp: Vec<f32> = (0..2 * 2 * p_cols).map(|i| ((i as f32) * 0.25) - 3.0).collect();
            let run_p = |inplace: bool| {
                let bufs = if inplace {
                    vec![f32_bytes(&inp)]
                } else {
                    vec![f32_bytes(&inp), vec![0u8; inp.len() * 4]]
                };
                let out_buf = if inplace { 0 } else { 1 };
                let res = run_ptx_grid(
                    &kp.ptx_text,
                    [2, 1],
                    kp.threads_per_block,
                    kp.smem_bytes,
                    &[
                        ("p_hook_s0", ParamVal::Buf(0)),
                        ("p_hook_o0", ParamVal::Buf(out_buf)),
                        ("p_rows", ParamVal::U32(2)),
                        ("p_cols", ParamVal::U32(p_cols as u32)),
                    ],
                    bufs,
                );
                read_f32s(&res.buffers[out_buf])
            };
            let got = run_p(true);
            assert_eq!(got, run_p(false), "in-place Parted row_map cols={p_cols} must match out-of-place");
            for r in 0..2 {
                for c in 0..p_cols {
                    let a = inp[(r * 2) * p_cols + c];
                    let b = inp[(r * 2 + 1) * p_cols + c];
                    assert_eq!(got[(r * 2) * p_cols + c], a + b);
                    assert_eq!(got[(r * 2 + 1) * p_cols + c], a - b);
                }
            }
        }

        // 3. Mixed `Row` + `RowSums` vectorization (`3 BF16 Row + 1 F32 RowSums`, `vlen = 8`):
        //    verifies multi-warp vectorized accumulation + scalar tail + aligned/unaligned parity.
        let p_mix = {
            let mut b = Builder::new(0);
            let s0 = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let s1 = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let s2 = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let a = b.binary(Binary::Add, s0, s1).unwrap();
            let d = b.binary(Binary::Sub, s0, s2).unwrap();
            let m = b.binary(Binary::Mul, s1, s2).unwrap();
            let prod = b.binary(Binary::Mul, a, m).unwrap();
            b.output(a, Dtype::Bf16).unwrap();
            b.output(d, Dtype::Bf16).unwrap();
            b.output(m, Dtype::Bf16).unwrap();
            b.output(prod, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let mix_outs = [
            RowMapOut::Row(Dtype::Bf16),
            RowMapOut::Row(Dtype::Bf16),
            RowMapOut::Row(Dtype::Bf16),
            RowMapOut::RowSums { count: 1, dtype: Dtype::F32 },
        ];
        assert_eq!(row_map_vec_elems(&p_mix, &mix_outs, 64, facts).0, 8);
        let km = emit_row_map_ptx_with_facts(
            RowMapSpec { threads_per_block: 64, row_width_hint: 512, ..spec },
            &p_mix,
            &mix_outs,
            facts,
        )
        .unwrap();
        assert!(km.ptx_text.contains("st.global.v4.b32"));
        for m_cols in [512usize, 133usize] {
            let m_rows = 2usize;
            let mk = |off: usize| -> Vec<f32> {
                let raw: Vec<f32> = (0..m_rows * m_cols)
                    .map(|i| (((i * 7 + off) % 19) as f32 - 9.0) * 0.125)
                    .collect();
                read_bf16s(&bf16_bytes(&raw))
            };
            let (v0, v1, v2) = (mk(1), mk(5), mk(11));
            let res = run_ptx_grid(
                &km.ptx_text,
                [m_rows as u32, 1],
                km.threads_per_block,
                km.smem_bytes,
                &[
                    ("p_hook_s0", ParamVal::Buf(0)),
                    ("p_hook_s1", ParamVal::Buf(1)),
                    ("p_hook_s2", ParamVal::Buf(2)),
                    ("p_hook_o0", ParamVal::Buf(3)),
                    ("p_hook_o1", ParamVal::Buf(4)),
                    ("p_hook_o2", ParamVal::Buf(5)),
                    ("p_hook_o3", ParamVal::Buf(6)),
                    ("p_rows", ParamVal::U32(m_rows as u32)),
                    ("p_cols", ParamVal::U32(m_cols as u32)),
                ],
                vec![
                    bf16_bytes(&v0),
                    bf16_bytes(&v1),
                    bf16_bytes(&v2),
                    vec![0u8; m_rows * m_cols * 2],
                    vec![0u8; m_rows * m_cols * 2],
                    vec![0u8; m_rows * m_cols * 2],
                    vec![0u8; m_rows * 4],
                ],
            );
            let o0 = read_bf16s(&res.buffers[3]);
            let o1 = read_bf16s(&res.buffers[4]);
            let o2 = read_bf16s(&res.buffers[5]);
            let rs = read_f32s(&res.buffers[6]);
            for r in 0..m_rows {
                let mut want_rs = 0.0f64;
                for c in 0..m_cols {
                    let idx = r * m_cols + c;
                    let a = f64::from(v0[idx]) + f64::from(v1[idx]);
                    let d = f64::from(v0[idx]) - f64::from(v2[idx]);
                    let m = f64::from(v1[idx]) * f64::from(v2[idx]);
                    want_rs += a * m;
                    assert!((f64::from(o0[idx]) - a).abs() <= 2e-2 * a.abs().max(1.0));
                    assert!((f64::from(o1[idx]) - d).abs() <= 2e-2 * d.abs().max(1.0));
                    assert!((f64::from(o2[idx]) - m).abs() <= 2e-2 * m.abs().max(1.0));
                }
                assert!(
                    (f64::from(rs[r]) - want_rs).abs() <= 1e-3 * want_rs.abs().max(1.0),
                    "mixed row_map cols={m_cols} row={r}: got {} want {want_rs}",
                    rs[r],
                );
            }
        }
    }
}
