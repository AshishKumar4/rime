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
use crate::codegen::hooks::emit::{
    Run, Site, col_vector_entries, defect, emit_load_col_entry_vec, emit_where_preloaded_entries,
    held_over,
};
use crate::codegen::hooks::{Axis, Coordinate, Dtype, Extent, Kind, Program};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    RowHookRole, check_param_budget, emit_load_output_ptrs, emit_load_side_ptrs, emit_program_at,
    emit_store_parted_output, emit_store_row_output, emit_store_rowsum_output, validate_row_program,
};
use crate::codegen::rows::plan::{
    ROW_CONTROL_REGISTERS, RowLaunchPlan, RowSpecError, derive_row_launch_plan,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_block_reduce_f32, finalize_planned_row_kernel,
    plain_row_abi, plan_row_kernel,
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
    let smem_bytes = if total_rowsums > 0 {
        plan.reduce_scratch_bytes
    } else {
        0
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
        plan.min_cta_per_sm,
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
    if total_rowsums > 0 {
        body.push("and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
        body.push("mov.u64 %rd_smem_tmp, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        for slot in 0..total_rowsums {
            body.push(format!("mov.f32 %f_rs{slot}, 0f00000000;"));
        }
    }

    // 128-bit vectorized `v4` fast path (`vlen = 8`: 16B for BF16/F16, 32B = 2×16B for F32)
    // whenever every Row/Parted output is a vectorizable float dtype and total output scalars fit
    // cleanly in thread registers (`<= 8` outputs = `<= 64` FP32 regs). Loads all vectorized
    // `Row`/`Parted` sides BEFORE writing any outputs, preserving exact in-place alias safety.
    let vec_entries = col_vector_entries(program, 8);
    let mut narrow_out_slots = 0usize;
    let mut f32_out_slots = 0usize;
    for &o in outputs {
        match o {
            RowMapOut::Row(Dtype::Bf16 | Dtype::F16) => narrow_out_slots += 1,
            RowMapOut::Row(Dtype::F32) => f32_out_slots += 1,
            RowMapOut::Parted { parts, dtype: Dtype::Bf16 | Dtype::F16 } => {
                narrow_out_slots += usize::from(parts);
            }
            RowMapOut::Parted { parts, dtype: Dtype::F32 } => {
                f32_out_slots += usize::from(parts);
            }
            RowMapOut::Row(_) | RowMapOut::Parted { .. } | RowMapOut::RowSums { .. } => {}
        }
    }
    let vec_out_scalars = narrow_out_slots + f32_out_slots;
    let can_vec8 = vec_out_scalars <= 8
        && (!vec_entries.is_empty() || vec_out_scalars > 0)
        && outputs.iter().all(|o| match *o {
            RowMapOut::Row(d) | RowMapOut::Parted { dtype: d, .. } => {
                matches!(d, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
            }
            RowMapOut::RowSums { .. } => true,
        });

    if can_vec8 {
        // Require `cols >= 8`, 16B alignment on every Row/Parted output row base, and
        // `(cols * dtype.bytes()) % 16 == 0` for Parted outputs so every part starts 16B-aligned.
        body.push("mov.u32 %r_vchk, 0;".into());
        for (out_idx, &out) in outputs.iter().enumerate() {
            match out {
                RowMapOut::Row(dt) => {
                    let eb = dt.bytes();
                    body.push(format!("mul.wide.u32 %rd_vtmp, %r_row, %r_cols; mul.lo.u64 %rd_vtmp, %rd_vtmp, {eb}; add.u64 %rd_vtmp, %hko{out_idx}, %rd_vtmp;"));
                    body.push("cvt.u32.u64 %r_vtmp, %rd_vtmp; or.b32 %r_vchk, %r_vchk, %r_vtmp;".into());
                }
                RowMapOut::Parted { parts, dtype } => {
                    let eb = dtype.bytes();
                    body.push(format!("mul.lo.u32 %r_vtmp, %r_cols, {eb}; or.b32 %r_vchk, %r_vchk, %r_vtmp;"));
                    body.push(format!("mul.wide.u32 %rd_vtmp, %r_row, %r_cols; mul.lo.u64 %rd_vtmp, %rd_vtmp, {}; add.u64 %rd_vtmp, %hko{out_idx}, %rd_vtmp;", u64::from(parts) * u64::from(eb)));
                    body.push("cvt.u32.u64 %r_vtmp, %rd_vtmp; or.b32 %r_vchk, %r_vchk, %r_vtmp;".into());
                }
                RowMapOut::RowSums { .. } => {}
            }
        }
        body.push("and.b32 %r_vchk, %r_vchk, 15;".into());
        body.push("setp.eq.u32 %p_done, %r_vchk, 0;".into());
        body.push("and.b32 %r_vcols, %r_cols, 0xfffffff8;".into());
        body.push("selp.u32 %r_vcols, %r_vcols, 0, %p_done;".into());
        body.push("shl.b32 %r_col, %r_tid, 3;".into());
        body.push("L_rm_vcol: setp.ge.u32 %p_done, %r_col, %r_vcols; @%p_done bra L_rm_vend;".into());

        let side_regs: Vec<String> = (0..program.sides().len()).map(|i| format!("%hks{i}")).collect();
        let side_refs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
        let base_site = Site {
            lanes: &[],
            row: "%r_row",
            col: "%r_col",
            group: None,
            rows: "%r_rows",
            cols: "%r_cols",
            sides: &side_refs,
            accurate: spec.accurate,
        };
        let held = held_over(program, Run { along: Coordinate::Col, length: 8 });
        if held.iter().any(|&h| h) {
            if let Err(err) = emit_where_preloaded_entries(
                &mut body,
                program,
                &base_site,
                |at| held[at],
                &[],
                0,
                false,
            ) {
                defect(&mut body, &err.to_string());
            }
        }
        for &(side, entry, base_slot) in &vec_entries {
            emit_load_col_entry_vec(&mut body, program, &base_site, (side, entry), 8, base_slot, "rmv");
        }
        // Evaluate all 8 elements BEFORE storing any output (safe under in-place input/output aliasing).
        for e in 0..8u32 {
            let elem_col = if e == 0 {
                "%r_col"
            } else {
                body.push(format!("add.u32 %r_ecol, %r_col, {e};"));
                "%r_ecol"
            };
            let elem_site = Site { col: elem_col, ..base_site };
            let out_regs = match emit_where_preloaded_entries(
                &mut body,
                program,
                &elem_site,
                |at| !held[at],
                &vec_entries,
                e,
                false,
            ) {
                Ok(regs) => regs,
                Err(err) => {
                    defect(&mut body, &err.to_string());
                    Vec::new()
                }
            };
            let mut k = 0usize;
            let mut rs_slot = 0usize;
            let mut n_slot = 0usize;
            let mut f_slot = 0usize;
            for &out in outputs {
                match out {
                    RowMapOut::Row(dt) => {
                        match dt {
                            Dtype::Bf16 | Dtype::F16 => {
                                if e % 2 == 0 {
                                    body.push(format!("mov.f32 %f_rme{n_slot}, {};", out_regs[k]));
                                } else {
                                    let pack = if dt == Dtype::Bf16 { "cvt.rn.bf16x2.f32" } else { "cvt.rn.f16x2.f32" };
                                    body.push(format!(
                                        "{pack} %b_rmo{}, {}, %f_rme{n_slot};",
                                        n_slot * 4 + (e as usize / 2),
                                        out_regs[k]
                                    ));
                                }
                                n_slot += 1;
                            }
                            Dtype::F32 => {
                                body.push(format!("mov.f32 %f_rmo{}, {};", f_slot * 8 + e as usize, out_regs[k]));
                                f_slot += 1;
                            }
                            _ => unreachable!(),
                        }
                        k += 1;
                    }
                    RowMapOut::Parted { parts, dtype } => {
                        for p in 0..usize::from(parts) {
                            match dtype {
                                Dtype::Bf16 | Dtype::F16 => {
                                    if e % 2 == 0 {
                                        body.push(format!("mov.f32 %f_rme{n_slot}, {};", out_regs[k + p]));
                                    } else {
                                        let pack = if dtype == Dtype::Bf16 { "cvt.rn.bf16x2.f32" } else { "cvt.rn.f16x2.f32" };
                                        body.push(format!(
                                            "{pack} %b_rmo{}, {}, %f_rme{n_slot};",
                                            n_slot * 4 + (e as usize / 2),
                                            out_regs[k + p]
                                        ));
                                    }
                                    n_slot += 1;
                                }
                                Dtype::F32 => {
                                    body.push(format!("mov.f32 %f_rmo{}, {};", f_slot * 8 + e as usize, out_regs[k + p]));
                                    f_slot += 1;
                                }
                                _ => unreachable!(),
                            }
                        }
                        k += usize::from(parts);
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
        }
        // Emit coalesced 128-bit vector stores for every Row / Parted output.
        let emit_store_vec8 = |body: &mut Vec<String>, dt: Dtype, slot: usize| {
            match dt {
                Dtype::Bf16 | Dtype::F16 => {
                    let s = slot * 4;
                    body.push(format!(
                        "st.global.v4.b32 [%rd_vptr], {{%b_rmo{}, %b_rmo{}, %b_rmo{}, %b_rmo{}}};",
                        s, s + 1, s + 2, s + 3
                    ));
                }
                Dtype::F32 => {
                    let s = slot * 8;
                    body.push(format!(
                        "st.global.v4.f32 [%rd_vptr], {{%f_rmo{}, %f_rmo{}, %f_rmo{}, %f_rmo{}}};",
                        s, s + 1, s + 2, s + 3
                    ));
                    body.push(format!(
                        "st.global.v4.f32 [%rd_vptr + 16], {{%f_rmo{}, %f_rmo{}, %f_rmo{}, %f_rmo{}}};",
                        s + 4, s + 5, s + 6, s + 7
                    ));
                }
                _ => unreachable!(),
            }
        };
        let mut n_slot = 0usize;
        let mut f_slot = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            match out {
                RowMapOut::Row(dt) => {
                    body.push("mul.wide.u32 %rd_vptr, %r_row, %r_cols; cvt.u64.u32 %rd_vtmp, %r_col; add.u64 %rd_vptr, %rd_vptr, %rd_vtmp;".into());
                    body.push(format!("mul.lo.u64 %rd_vptr, %rd_vptr, {}; add.u64 %rd_vptr, %hko{out_idx}, %rd_vptr;", dt.bytes()));
                    if dt == Dtype::F32 {
                        emit_store_vec8(&mut body, dt, f_slot);
                        f_slot += 1;
                    } else {
                        emit_store_vec8(&mut body, dt, n_slot);
                        n_slot += 1;
                    }
                }
                RowMapOut::Parted { parts, dtype } => {
                    let eb = dtype.bytes();
                    body.push("mul.wide.u32 %rd_vptr, %r_row, %r_cols;".into());
                    body.push(format!("mul.lo.u64 %rd_vptr, %rd_vptr, {};", u64::from(parts)));
                    body.push("cvt.u64.u32 %rd_vtmp, %r_col; add.u64 %rd_vptr, %rd_vptr, %rd_vtmp;".into());
                    body.push(format!("mul.lo.u64 %rd_vptr, %rd_vptr, {eb}; add.u64 %rd_vptr, %hko{out_idx}, %rd_vptr;"));
                    body.push(format!("mul.wide.u32 %rd_vstep, %r_cols, {eb};"));
                    for p in 0..u32::from(parts) {
                        if p > 0 {
                            body.push("add.u64 %rd_vptr, %rd_vptr, %rd_vstep;".into());
                        }
                        if dtype == Dtype::F32 {
                            emit_store_vec8(&mut body, dtype, f_slot);
                            f_slot += 1;
                        } else {
                            emit_store_vec8(&mut body, dtype, n_slot);
                            n_slot += 1;
                        }
                    }
                }
                RowMapOut::RowSums { .. } => {}
            }
        }
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_rm_vcol; L_rm_vend:", stride * 8));
        body.push("add.u32 %r_col, %r_vcols, %r_tid;".into());
    } else {
        body.push("mov.u32 %r_col, %r_tid;".into());
    }
    body.push("L_rm_col: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_rm_end;".into());
    let out_regs = emit_program_at(
        &mut body,
        program,
        RowHookRole::Cotangent,
        &[],
        "%r_row",
        "%r_col",
        "%r_rows",
        "%r_cols",
        spec.accurate,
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
    body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_rm_col; L_rm_end:"));

    if total_rowsums > 0 {
        let mut slot = 0usize;
        for (out_idx, &out) in outputs.iter().enumerate() {
            if let RowMapOut::RowSums { count, dtype } = out {
                for s in 0..u32::from(count) {
                    emit_block_reduce_f32(
                        &mut body,
                        &format!("%f_rs{slot}"),
                        "%f_sum",
                        ReduceOp::Sum,
                        plan.warps_per_block,
                        0,
                        &format!("rm_rs_{out_idx}_{s}"),
                    );
                    body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_rm_rsn_{out_idx}_{s};"));
                    emit_store_rowsum_output(
                        &mut body,
                        out_idx,
                        "%f_sum",
                        dtype,
                        "%r_row",
                        s,
                        u32::from(count),
                    );
                    body.push(format!("L_rm_rsn_{out_idx}_{s}:"));
                    slot += 1;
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
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done"]),
    ];
    if can_vec8 {
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_vchk", "%r_vtmp", "%r_vcols", "%r_ecol"],
        ));
        reg_decls.push(PtxRegDecl::named(
            PtxType::U64,
            &["%rd_vtmp", "%rd_vptr", "%rd_vstep"],
        ));
        if narrow_out_slots > 0 {
            reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%b_rmo", (narrow_out_slots * 4) as u32));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rme", narrow_out_slots as u32));
        }
        if f32_out_slots > 0 {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rmo", (f32_out_slots * 8) as u32));
        }
    }
    if total_rowsums > 0 {
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_lane", "%r_warp", "%r_smem_base", "%r_soff", "%r_saddr"],
        ));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_smem_tmp"]));
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_sum", "%f_shfl", "%f_wacc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_lane0", "%p_w0", "%p_inw", "%p_t0"]));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rs", total_rowsums as u32));
    }

    finalize_planned_row_kernel(
        Emitter::RowMap,
        facts,
        planned,
        kernel_name,
        (total_rowsums > 0).then(|| "smem_row".into()),
        reg_decls,
        body,
    )
}
