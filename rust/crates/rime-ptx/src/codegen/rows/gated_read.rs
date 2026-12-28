//! Stage 4 fused hyper-connection gated read kernel (`rime.gated_read`, forward & backward,
//! contiguous `[R, ways, D]` and `wide.interleaved` run layouts, `sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).
//!
//! Forward:
//!   `out[r, c] = (1 / ways) * sum_{s=0}^{ways-1} (logistic(up[r, up_idx(s, c)]) * streams[r, s*D + c])`
//!
//! Backward (avoids materializing the intermediate FP32 logistic slope tensor, row 17769):
//!   `d_up[r, up_idx(s, c)] = (d_read[r, c] / ways) * streams[r, s*D + c] * g'(up_s)`
//!   `d_streams[r, s*D + c] = (d_read[r, c] / ways) * g(up_s) (+ other[r, s*D + c])`
//! with optional post-`d_streams` element-program hook (`CollapsedHookOut::Row`/`Parted`).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::{Extent, Program};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    CollapsedHookOut, CollapsedHooks, RowAbiTables, RowHookRole, check_param_budget,
    declare_collapsed_cotangent_outputs, declare_sides, emit_load_output_ptrs, emit_load_side_ptrs,
    emit_program_at, emit_store_parted_output, emit_store_row_output, hooks_symbol_tag,
    validate_collapsed_hooks, validate_row_program,
};
use crate::codegen::rows::plan::{
    GateActivation, MAX_ABI_STREAM_DIVISOR, RowLaunchPlan, RowSpecError, derive_row_launch_plan,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_gate_act_f32, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, finalize_planned_row_kernel,
    io_to_buffer_dtype, plain_row_abi, plan_row_kernel, row_legalize_dtype,
};

/// Specification for Stage 4 fused `gated_read` (forward or backward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatedReadSpec {
    pub target_sm: TargetSm,
    /// `streams` / `d_streams` / `other` storage dtype.
    pub io_dtype: ReductionIoDType,
    /// `up` / `d_up` storage dtype.
    pub up_dtype: ReductionIoDType,
    /// Forward `out` / backward `d_read` storage dtype.
    pub out_dtype: ReductionIoDType,
    /// Number of streams (`1..=MAX_ABI_STREAM_DIVISOR`).
    pub ways: u32,
    /// Interleaved run width (`0` = contiguous `[R, ways, D]`; `> 0` = interleaved runs of
    /// `run_cols` columns per stream, `((col / run_cols) * ways + s) * run_cols + (col % run_cols)`).
    pub run_cols: u32,
    pub backward: bool,
    /// Backward only: add `other [R, ways * D]` into `d_streams` in one pass.
    pub has_other: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

impl GatedReadSpec {
    fn legalize_dtype(self) -> ReductionIoDType {
        row_legalize_dtype(self.io_dtype, &[self.up_dtype, self.out_dtype])
    }
}

/// Optional element-program hooks attached to `GatedReadSpec`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GatedReadHooks<'a> {
    /// 1-lane element program over `[R, ways * D]` transforming each loaded `streams` element in
    /// registers (forward: before multiplying by `logistic(up)`; backward: before forming `d_up`).
    pub streams_prologue: Option<&'a Program>,
    /// Backward-only post-`d_streams` cotangent consumer hook (`hook=`, `hook_outs=`).
    pub cotangent: Option<(&'a Program, &'a [CollapsedHookOut])>,
}

/// Pricing metadata derived from [`GatedReadHooks`] and shared across Stage 4 launch selection
/// (`stage4_rows.rs`), Stage 5 cost gating (`rms_split_fusion.rs`), and `cost.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GatedReadPriceOpts {
    /// True when `streams_prologue` or `cotangent` disables the 128-bit `v4.b32` fast path.
    pub has_hooks: bool,
    /// When `Some(bytes_per_elem)`, backward replaces the `[R, ways * C]` `d_streams` store with
    /// cotangent hook outputs writing `bytes_per_elem` bytes per `(row, col)` element.
    pub cotangent_out_bytes_per_elem: Option<u32>,
    /// Narrow (`< 4 B`) output elements written per `(row, col)` by cotangent hook outputs.
    pub cotangent_narrow_out_elems: u32,
    /// Extra per-`(row, col)` bytes read by 2D cotangent hook side tensors (`[R, C]` / `[R, ways, C]`).
    pub cotangent_side_bytes_per_elem: u32,
    /// Extra per-row bytes read by row-varying cotangent hook side tensors (`[R]` / `[R, ways]`).
    pub cotangent_side_bytes_per_row: u32,
    /// Narrow (`< 4 B`) side elements loaded per `(row, col)` by 2D cotangent hook side tensors.
    pub cotangent_narrow_side_elems: u32,
}

impl GatedReadHooks<'_> {
    pub(crate) const fn has_any(&self) -> bool {
        self.streams_prologue.is_some() || self.cotangent.is_some()
    }

    /// Derives exact traffic and vectorization pricing metadata from the attached hooks.
    pub fn price_opts(&self, ways: u32) -> GatedReadPriceOpts {
        let mut opts = GatedReadPriceOpts {
            has_hooks: self.has_any(),
            ..GatedReadPriceOpts::default()
        };
        if let Some((prog, outs)) = self.cotangent {
            let mut out_bytes = 0u32;
            let mut narrow_outs = 0u32;
            for &out in outs {
                let (lanes, dt) = match out {
                    CollapsedHookOut::Row(d) => (1u32, d),
                    CollapsedHookOut::Parted(d) => (ways, d),
                    CollapsedHookOut::RowSums(d) => (0u32, d),
                };
                out_bytes = out_bytes.saturating_add(lanes.saturating_mul(dt.bytes()));
                if dt.bytes() < 4 {
                    narrow_outs = narrow_outs.saturating_add(lanes);
                }
            }
            let mut side_elem_bytes = 0u32;
            let mut side_row_bytes = 0u32;
            let mut side_narrow_elems = 0u32;
            for side in prog.sides() {
                use crate::codegen::hooks::Axis;
                let b = side.dtype.bytes();
                let row_mult = match side.index.row {
                    Axis::Block(1) | Axis::Part { .. } => 1u32,
                    Axis::Parts(n) | Axis::Slots(n) => u32::from(n),
                    Axis::Broadcast | Axis::Periodic(_) | Axis::Block(_) | Axis::Member { .. } | Axis::Slot { .. } => 0u32,
                };
                if row_mult == 0 {
                    continue;
                }
                match side.index.col {
                    Axis::Block(1) | Axis::Part { .. } => {
                        side_elem_bytes = side_elem_bytes.saturating_add(row_mult.saturating_mul(b));
                        if b < 4 {
                            side_narrow_elems = side_narrow_elems.saturating_add(row_mult);
                        }
                    }
                    Axis::Parts(n) => {
                        let lanes = row_mult.saturating_mul(u32::from(n));
                        side_elem_bytes = side_elem_bytes.saturating_add(lanes.saturating_mul(b));
                        if b < 4 {
                            side_narrow_elems = side_narrow_elems.saturating_add(lanes);
                        }
                    }
                    Axis::Broadcast | Axis::Slot { .. } => {
                        side_row_bytes = side_row_bytes.saturating_add(row_mult.saturating_mul(b));
                    }
                    Axis::Slots(n) => {
                        side_row_bytes =
                            side_row_bytes.saturating_add(row_mult.saturating_mul(u32::from(n)).saturating_mul(b));
                    }
                    Axis::Periodic(p) => {
                        side_row_bytes =
                            side_row_bytes.saturating_add(row_mult.saturating_mul(u32::from(p)).saturating_mul(b));
                    }
                    Axis::Block(span) => {
                        side_elem_bytes =
                            side_elem_bytes.saturating_add(row_mult.saturating_mul(b).div_ceil(u32::from(span.max(1))));
                    }
                    Axis::Member { span, count, .. } => {
                        side_elem_bytes = side_elem_bytes.saturating_add(
                            row_mult
                                .saturating_mul(u32::from(count))
                                .saturating_mul(b)
                                .div_ceil(u32::from(span.max(1))),
                        );
                    }
                }
            }
            opts.cotangent_out_bytes_per_elem = Some(out_bytes);
            opts.cotangent_narrow_out_elems = narrow_outs;
            opts.cotangent_side_bytes_per_elem = side_elem_bytes;
            opts.cotangent_side_bytes_per_row = side_row_bytes;
            opts.cotangent_narrow_side_elems = side_narrow_elems;
        }
        opts
    }
}

/// Vector width (`16 / element_bytes` for contiguous, hookless, uniform-dtype BF16/F16/F32; `1` otherwise)
/// shared between [`emit_gated_read_ptx_with_facts`], [`gated_read_launch_plan`], and cost-model
/// candidate warp generation.
pub(crate) const fn gated_read_vec_elems(spec: GatedReadSpec, has_hooks: bool) -> u32 {
    if spec.run_cols == 0
        && !has_hooks
        && spec.io_dtype as u8 == spec.up_dtype as u8
        && spec.io_dtype as u8 == spec.out_dtype as u8
        && matches!(
            spec.io_dtype,
            ReductionIoDType::Bf16 | ReductionIoDType::F16 | ReductionIoDType::F32
        )
    {
        16 / spec.io_dtype.element_bytes()
    } else {
        1
    }
}

/// Validates static `GatedReadSpec` parameters and derives the launch plan for `has_hooks`
/// without requiring full hook ASTs, shared between kernel planning and `cost.rs`.
pub(crate) fn gated_read_launch_plan(
    spec: GatedReadSpec,
    has_hooks: bool,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if spec.ways == 0 || spec.ways > MAX_ABI_STREAM_DIVISOR {
        return Err(RowSpecError::InvalidStreamCount);
    }
    if spec.has_other && !spec.backward {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let plan = derive_row_launch_plan(
        spec.io_dtype,
        spec.row_width_hint,
        0,
        false,
        spec.threads_per_block,
        facts,
    )?;
    let warps = if spec.threads_per_block == 0 && spec.row_width_hint > 0 {
        let vlen = gated_read_vec_elems(spec, has_hooks);
        let width = if spec.row_width_hint.is_multiple_of(vlen) { vlen } else { 1 };
        plan.warps_per_block.min(spec.row_width_hint.div_ceil(width * 32).max(1))
    } else {
        plan.warps_per_block
    };
    Ok(RowLaunchPlan {
        threads_per_block: warps * 32,
        warps_per_block: warps,
        reduce_scratch_bytes: 0,
        stage_smem_bytes: 0,
        total_smem_bytes: 0,
        ..plan
    })
}

pub(crate) fn validate_gated_read_spec(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    if let Some(prog) = hooks.streams_prologue {
        validate_row_program(prog, 1, facts)?;
        if prog.outputs().len() != 1
            || prog.outputs()[0].dtype.kind() != crate::codegen::hooks::Kind::F32
        {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    if let Some((prog, outs)) = hooks.cotangent {
        validate_collapsed_hooks(
            CollapsedHooks { formed: None, cotangent: Some((prog, outs)), epilogue: None },
            spec.ways,
            spec.backward,
            facts,
        )?;
        if outs.iter().any(|o| matches!(o, CollapsedHookOut::RowSums(_))) {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    gated_read_launch_plan(spec, hooks.has_any(), facts)
}

fn plan_gated_read_inner(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_gated_read_spec(spec, hooks, facts)?;
    let ways = spec.ways;
    let ways_u16 = u16::try_from(ways).map_err(|_| RowSpecError::InvalidStreamCount)?;
    let up_div = if spec.run_cols > 0 {
        ways.checked_mul(spec.run_cols)
            .ok_or(RowSpecError::InvalidChainConfig)?
    } else {
        ways
    };
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let up_mask = dtype_bit(io_to_buffer_dtype(spec.up_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(spec.out_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_wd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: ways_u16 };

    let mut params = vec![
        PtxParam { name: "p_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: up_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::MultipleOf(up_div), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_wd, d_any, d_any, d_any],
            same_dtype_as_arg: (spec.io_dtype == spec.up_dtype).then_some(0),
        },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];
    let mut ret_specs = Vec::new();

    if !spec.backward {
        if let Some(prog) = hooks.streams_prologue {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_sides(
                &mut tables,
                prog,
                RowHookRole::Formed,
                Extent::of(0, 0),
                Extent::of(0, 1),
            )?;
        }
        params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, div_d, d_any, d_any, d_any],
            same_dtype_as_arg: (spec.out_dtype == spec.up_dtype).then_some(0),
        });
    } else {
        params.push(PtxParam { name: "p_dread".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, div_d, d_any, d_any, d_any],
            same_dtype_as_arg: (spec.out_dtype == spec.up_dtype).then_some(0),
        });
        if spec.has_other {
            params.push(PtxParam { name: "p_other".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wd, d_any, d_any, d_any],
                same_dtype_as_arg: Some(1),
            });
        }
        if let Some((prog, _)) = hooks.cotangent {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_sides(
                &mut tables,
                prog,
                RowHookRole::Cotangent,
                Extent::of(0, 0),
                Extent { arg: 0, dim: 1, div: ways_u16 },
            )?;
        }
        if let Some(prog) = hooks.streams_prologue {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_sides(
                &mut tables,
                prog,
                RowHookRole::Formed,
                Extent::of(0, 0),
                Extent::of(0, 1),
            )?;
        }
        params.push(PtxParam { name: "p_dup".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: up_mask,
            rank: Some(2),
            dims: [eq_r, eq_wd, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        if let Some((_, outs)) = hooks.cotangent {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_collapsed_cotangent_outputs(
                &mut tables,
                outs,
                ways,
                Extent::of(0, 0),
                Extent { arg: 0, dim: 1, div: ways_u16 },
            )?;
        } else {
            params.push(PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(1));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wd, d_any, d_any, d_any],
                same_dtype_as_arg: Some(1),
            });
        }
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    check_param_budget(params.len())?;
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: ways },
    ]);

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: 0,
    });
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.legalize_dtype(),
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 `gated_read` kernel without emitting PTX or auditing.
pub fn plan_gated_read_with_facts(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_gated_read_inner(spec, hooks, facts).map(|(_, planned)| planned)
}

/// Emits a certified Stage 4 `gated_read` kernel (forward or backward, contiguous or interleaved
/// runs, optional `other` add, optional forward `streams_prologue`, optional post-`d_streams`
/// cotangent hook).
pub fn emit_gated_read_ptx_with_facts(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_gated_read_inner(spec, hooks, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let ways = spec.ways;
    let run_cols = spec.run_cols;
    let stride = plan.threads_per_block;
    let io_bytes = spec.io_dtype.element_bytes();
    let up_bytes = spec.up_dtype.element_bytes();
    let out_bytes = spec.out_dtype.element_bytes();
    let inv_ways_hex = format!("0f{:08x}", (1.0f32 / (ways as f32)).to_bits());
    let hook_tag = hooks_symbol_tag(
        hooks.streams_prologue,
        hooks.cotangent.map(|(p, _)| p),
        hooks.cotangent.map_or(&[], |(_, o)| o),
    );
    let spec_key = format!(
        "rime_rows_gated_read_{}_{}_{}_{}_w{}_rc{}_o{}_{}{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        spec.up_dtype.tag(),
        spec.out_dtype.tag(),
        ways,
        run_cols,
        u8::from(spec.has_other),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        hook_tag,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_gated_read_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 fused hyper-connection gated read".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_up, [p_up]; cvta.to.global.u64 %rd_up, %rd_up;".into());
    body.push("ld.param.u64 %rd_st, [p_streams]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    if !spec.backward {
        body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    } else {
        body.push("ld.param.u64 %rd_dr, [p_dread]; cvta.to.global.u64 %rd_dr, %rd_dr;".into());
        if spec.has_other {
            body.push("ld.param.u64 %rd_oth, [p_other]; cvta.to.global.u64 %rd_oth, %rd_oth;".into());
        }
        body.push("ld.param.u64 %rd_dup, [p_dup]; cvta.to.global.u64 %rd_dup, %rd_dup;".into());
        if let Some((prog, outs)) = hooks.cotangent {
            emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Cotangent);
            emit_load_output_ptrs(&mut body, outs.len());
        } else {
            body.push("ld.param.u64 %rd_dst, [p_dstreams]; cvta.to.global.u64 %rd_dst, %rd_dst;".into());
        }
    }
    if let Some(prog) = hooks.streams_prologue {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Formed);
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if hooks.streams_prologue.is_some() {
        body.push(format!("mul.lo.u32 %r_wcols, %r_cols, {ways};"));
    }
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());

    // Row base pointers (all in 64-bit byte offsets).
    body.push("cvt.u64.u32 %rd_cols64, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_d_io, %rd_cols64, {io_bytes};"));
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_io, %rd_row_el, {io_bytes};"));
    body.push(format!("mul.lo.u64 %rd_row_up, %rd_row_el, {up_bytes};"));
    body.push(format!("mul.lo.u64 %rd_row_out, %rd_row_el, {out_bytes};"));
    body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_io, {ways};"));
    body.push(format!("mul.lo.u64 %rd_up_off, %rd_row_up, {ways};"));
    body.push("add.u64 %rd_up_row, %rd_up, %rd_up_off;".into());
    body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
    if !spec.backward {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_out;".into());
    } else {
        body.push("add.u64 %rd_dr_row, %rd_dr, %rd_row_out;".into());
        if spec.has_other {
            body.push("add.u64 %rd_oth_row, %rd_oth, %rd_st_off;".into());
        }
        body.push("add.u64 %rd_dup_row, %rd_dup, %rd_up_off;".into());
        if hooks.cotangent.is_none() {
            body.push("add.u64 %rd_dst_row, %rd_dst, %rd_st_off;".into());
        }
    }

    // Helper: compute byte offset within row for stream `s_reg` at `%r_col` in `up` / `d_up`.
    let emit_up_off = |body: &mut Vec<String>, s_reg: &str| {
        if run_cols == 0 {
            body.push(format!("cvt.u64.u32 %rd_tmp, {s_reg}; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_cols64;"));
            body.push("add.u64 %rd_tmp, %rd_tmp, %rd_col64;".into());
            body.push(format!("mul.lo.u64 %rd_uoff, %rd_tmp, {up_bytes};"));
        } else {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_run, {ways};"));
            body.push(format!("cvt.u64.u32 %rd_s64, {s_reg}; add.u64 %rd_tmp, %rd_tmp, %rd_s64;"));
            body.push(format!("mul.lo.u64 %rd_tmp, %rd_tmp, {run_cols};"));
            body.push("add.u64 %rd_tmp, %rd_tmp, %rd_in_run;".into());
            body.push(format!("mul.lo.u64 %rd_uoff, %rd_tmp, {up_bytes};"));
        }
    };

    let contiguous = run_cols == 0;
    // 128-bit vectorized `v4.b32` fast path for contiguous, hookless, uniform-dtype BF16/F16/F32
    // forward & backward: cuts global load/store instructions 8x (BF16/F16) or 4x (F32).
    let vec_elems: u32 = gated_read_vec_elems(spec, hooks.has_any());
    let can_vec16 = vec_elems > 1;
    if can_vec16 {
        // Runtime alignment check: `cols % vec_elems == 0` AND all row bases 16-byte aligned.
        body.push(format!("and.b32 %r_vtmp, %r_cols, {};", vec_elems - 1));
        body.push("cvt.u32.u64 %r_vchk, %rd_up_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
        body.push("cvt.u32.u64 %r_vchk, %rd_st_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
        if !spec.backward {
            body.push("cvt.u32.u64 %r_vchk, %rd_out_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
        } else {
            body.push("cvt.u32.u64 %r_vchk, %rd_dr_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
            body.push("cvt.u32.u64 %r_vchk, %rd_dup_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
            body.push("cvt.u32.u64 %r_vchk, %rd_dst_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
            if spec.has_other {
                body.push("cvt.u32.u64 %r_vchk, %rd_oth_row; or.b32 %r_vtmp, %r_vtmp, %r_vchk;".into());
            }
        }
        body.push("and.b32 %r_vtmp, %r_vtmp, 15;".into());
        body.push("setp.ne.u32 %p_done, %r_vtmp, 0; @%p_done bra L_scalar_entry;".into());
        let is_f32 = matches!(spec.io_dtype, ReductionIoDType::F32);
        let is_bf16 = matches!(spec.io_dtype, ReductionIoDType::Bf16);
        let cvt_u = if is_bf16 { "cvt.f32.bf16" } else { "cvt.f32.f16" };
        let pack_2 = if is_bf16 { "cvt.rn.bf16x2.f32" } else { "cvt.rn.f16x2.f32" };
        let emit_unpack_v4 = |body: &mut Vec<String>, r_pfx: &str, f_pfx: &str| {
            if is_f32 {
                for i in 0..4u32 {
                    body.push(format!("mov.b32 {f_pfx}{i}, {r_pfx}{i};"));
                }
            } else {
                for p in 0..4u32 {
                    body.push(format!("mov.b32 {{%h0, %h1}}, {r_pfx}{p};"));
                    body.push(format!("{cvt_u} {f_pfx}{}, %h0; {cvt_u} {f_pfx}{}, %h1;", 2 * p, 2 * p + 1));
                }
            }
        };
        let emit_pack_v4 = |body: &mut Vec<String>, f_pfx: &str, r_pfx: &str| {
            if is_f32 {
                for i in 0..4u32 {
                    body.push(format!("mov.b32 {r_pfx}{i}, {f_pfx}{i};"));
                }
            } else {
                for p in 0..4u32 {
                    body.push(format!("{pack_2} {r_pfx}{p}, {f_pfx}{}, {f_pfx}{};", 2 * p + 1, 2 * p));
                }
            }
        };
        let emit_prefetch_pair = |body: &mut Vec<String>, nxt_u: &str, nxt_s: &str| {
            body.push("add.u64 %rd_up_p, %rd_up_p, %rd_d_io;".into());
            body.push("add.u64 %rd_st_p, %rd_st_p, %rd_d_io;".into());
            body.push(format!("ld.global.v4.b32 {{{nxt_u}0, {nxt_u}1, {nxt_u}2, {nxt_u}3}}, [%rd_up_p];"));
            body.push(format!("ld.global.v4.b32 {{{nxt_s}0, {nxt_s}1, {nxt_s}2, {nxt_s}3}}, [%rd_st_p];"));
        };
        let emit_vec_fwd_elem = |body: &mut Vec<String>, up_reg: &str, st_reg: &str, acc_reg: &str| {
            emit_gate_act_f32(body, up_reg, "%f_g", None, GateActivation::Sigmoid, spec.accurate);
            emit_round_to_io_f32(body, "%f_g", spec.up_dtype);
            body.push(format!("mul.f32 %f_prod, %f_g, {st_reg};"));
            emit_round_to_io_f32(body, "%f_prod", spec.out_dtype);
            body.push(format!("add.f32 {acc_reg}, {acc_reg}, %f_prod;"));
        };
        let emit_vec_bwd_elem = |body: &mut Vec<String>, up_reg: &str, st_reg: &str, oth_reg: Option<&str>, va_reg: &str| {
            emit_gate_act_f32(body, up_reg, "%f_g", Some("%f_gp"), GateActivation::Sigmoid, spec.accurate);
            emit_round_to_io_f32(body, "%f_g", spec.up_dtype);
            body.push(format!("mul.f32 %f_dup, {va_reg}, {st_reg};"));
            emit_round_to_io_f32(body, "%f_dup", spec.out_dtype);
            body.push(format!("mul.f32 {up_reg}, %f_dup, %f_gp;"));
            body.push(format!("mul.f32 {st_reg}, {va_reg}, %f_g;"));
            emit_round_to_io_f32(body, st_reg, spec.out_dtype);
            if let Some(oth) = oth_reg {
                body.push(format!("add.f32 {st_reg}, {st_reg}, {oth};"));
            }
        };
        let emit_stream_body = |body: &mut Vec<String>, cur_u: &str, cur_s: &str, advance: bool| {
            if !spec.backward {
                for p in 0..4u32 {
                    if is_f32 {
                        body.push(format!("mov.b32 %f_up, {cur_u}{p}; mov.b32 %f_st, {cur_s}{p};"));
                        emit_vec_fwd_elem(body, "%f_up", "%f_st", &format!("%f_va{p}"));
                    } else {
                        body.push(format!("mov.b32 {{%h0, %h1}}, {cur_u}{p}; {cvt_u} %f_vu0, %h0; {cvt_u} %f_vu1, %h1;"));
                        body.push(format!("mov.b32 {{%h0, %h1}}, {cur_s}{p}; {cvt_u} %f_vs0, %h0; {cvt_u} %f_vs1, %h1;"));
                        for k in 0..2u32 {
                            emit_vec_fwd_elem(body, &format!("%f_vu{k}"), &format!("%f_vs{k}"), &format!("%f_va{}", 2 * p + k));
                        }
                    }
                }
            } else {
                if spec.has_other {
                    body.push("ld.global.v4.b32 {%r_vo0, %r_vo1, %r_vo2, %r_vo3}, [%rd_oth_p];".into());
                }
                for p in 0..4u32 {
                    if is_f32 {
                        body.push(format!("mov.b32 %f_up, {cur_u}{p}; mov.b32 %f_st, {cur_s}{p};"));
                        if spec.has_other {
                            body.push(format!("mov.b32 %f_oth, %r_vo{p};"));
                        }
                        emit_vec_bwd_elem(
                            body,
                            "%f_up",
                            "%f_st",
                            spec.has_other.then_some("%f_oth"),
                            &format!("%f_va{p}"),
                        );
                        body.push(format!("mov.b32 {cur_u}{p}, %f_up; mov.b32 {cur_s}{p}, %f_st;"));
                    } else {
                        body.push(format!("mov.b32 {{%h0, %h1}}, {cur_u}{p}; {cvt_u} %f_vu0, %h0; {cvt_u} %f_vu1, %h1;"));
                        body.push(format!("mov.b32 {{%h0, %h1}}, {cur_s}{p}; {cvt_u} %f_vs0, %h0; {cvt_u} %f_vs1, %h1;"));
                        if spec.has_other {
                            body.push(format!("mov.b32 {{%h0, %h1}}, %r_vo{p}; {cvt_u} %f_vo0, %h0; {cvt_u} %f_vo1, %h1;"));
                        }
                        for k in 0..2u32 {
                            let oth = spec.has_other.then(|| format!("%f_vo{k}"));
                            emit_vec_bwd_elem(
                                body,
                                &format!("%f_vu{k}"),
                                &format!("%f_vs{k}"),
                                oth.as_deref(),
                                &format!("%f_va{}", 2 * p + k),
                            );
                        }
                        body.push(format!("{pack_2} {cur_u}{p}, %f_vu1, %f_vu0; {pack_2} {cur_s}{p}, %f_vs1, %f_vs0;"));
                    }
                }
                body.push(format!("st.global.v4.b32 [%rd_dup_p], {{{cur_u}0, {cur_u}1, {cur_u}2, {cur_u}3}};"));
                body.push(format!("st.global.v4.b32 [%rd_dst_p], {{{cur_s}0, {cur_s}1, {cur_s}2, {cur_s}3}};"));
                if advance {
                    body.push("add.u64 %rd_dup_p, %rd_dup_p, %rd_d_io; add.u64 %rd_dst_p, %rd_dst_p, %rd_d_io;".into());
                    if spec.has_other {
                        body.push("add.u64 %rd_oth_p, %rd_oth_p, %rd_d_io;".into());
                    }
                }
            }
        };
        // 64-bit byte cursor avoids u32 wrap on valid large rows near `u32::MAX` elements.
        body.push("mul.wide.u32 %rd_cio, %r_tid, 16;".into());
        body.push("L_vcol: setp.ge.u64 %p_done, %rd_cio, %rd_d_io; @%p_done bra L_exit;".into());
        if !spec.backward {
            for e in 0..vec_elems {
                body.push(format!("mov.f32 %f_va{e}, 0f00000000;"));
            }
        } else {
            body.push("add.u64 %rd_ptr, %rd_dr_row, %rd_cio;".into());
            body.push("ld.global.v4.b32 {%r_vo0, %r_vo1, %r_vo2, %r_vo3}, [%rd_ptr];".into());
            body.push("add.u64 %rd_dup_p, %rd_dup_row, %rd_cio;".into());
            body.push("add.u64 %rd_dst_p, %rd_dst_row, %rd_cio;".into());
            if spec.has_other {
                body.push("add.u64 %rd_oth_p, %rd_oth_row, %rd_cio;".into());
            }
        }
        // Issue stream 0 (`up`, `streams`) load (overlapped with `d_read` on backward), then run
        // a 2-stage software-pipelined walk (unrolled for `ways <= 8`, paired loop + tail for `ways > 8`).
        body.push("add.u64 %rd_up_p, %rd_up_row, %rd_cio;".into());
        body.push("add.u64 %rd_st_p, %rd_st_row, %rd_cio;".into());
        body.push("ld.global.v4.b32 {%r_vu0, %r_vu1, %r_vu2, %r_vu3}, [%rd_up_p];".into());
        body.push("ld.global.v4.b32 {%r_vs0, %r_vs1, %r_vs2, %r_vs3}, [%rd_st_p];".into());
        if spec.backward {
            emit_unpack_v4(&mut body, "%r_vo", "%f_va");
            for e in 0..vec_elems {
                body.push(format!("mul.f32 %f_va{e}, %f_va{e}, {inv_ways_hex};"));
                emit_round_to_io_f32(&mut body, &format!("%f_va{e}"), spec.out_dtype);
            }
        }
        if ways <= 8 {
            for s in 0..ways {
                let (cur_u, cur_s) = if (s & 1) == 0 { ("%r_vu", "%r_vs") } else { ("%r_pu", "%r_ps") };
                let (nxt_u, nxt_s) = if (s & 1) == 0 { ("%r_pu", "%r_ps") } else { ("%r_vu", "%r_vs") };
                if s + 1 < ways {
                    emit_prefetch_pair(&mut body, nxt_u, nxt_s);
                }
                emit_stream_body(&mut body, cur_u, cur_s, s + 1 < ways);
            }
        } else {
            let pairs = ways / 2;
            let odd = (ways & 1) == 1;
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_vp: setp.ge.u32 %p_sd, %r_s, {}; @%p_sd bra L_vpe;", pairs - 1));
            emit_prefetch_pair(&mut body, "%r_pu", "%r_ps");
            emit_stream_body(&mut body, "%r_vu", "%r_vs", true);
            emit_prefetch_pair(&mut body, "%r_vu", "%r_vs");
            emit_stream_body(&mut body, "%r_pu", "%r_ps", true);
            body.push("add.u32 %r_s, %r_s, 1; bra L_vp; L_vpe:".into());
            emit_prefetch_pair(&mut body, "%r_pu", "%r_ps");
            emit_stream_body(&mut body, "%r_vu", "%r_vs", true);
            if odd {
                emit_prefetch_pair(&mut body, "%r_vu", "%r_vs");
                emit_stream_body(&mut body, "%r_pu", "%r_ps", true);
                emit_stream_body(&mut body, "%r_vu", "%r_vs", false);
            } else {
                emit_stream_body(&mut body, "%r_pu", "%r_ps", false);
            }
        }
        if !spec.backward {
            for e in 0..vec_elems {
                body.push(format!("mul.f32 %f_va{e}, %f_va{e}, {inv_ways_hex};"));
            }
            emit_pack_v4(&mut body, "%f_va", "%r_vo");
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_cio;".into());
            body.push("st.global.v4.b32 [%rd_ptr], {%r_vo0, %r_vo1, %r_vo2, %r_vo3};".into());
        }
        body.push(format!("add.u64 %rd_cio, %rd_cio, {}; bra L_vcol;", u64::from(stride) * 16));
        body.push("L_scalar_entry:".into());
    }

    body.push("cvt.u64.u32 %rd_col64, %r_tid;".into());
    body.push("L_col: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_exit;".into());
    body.push("cvt.u32.u64 %r_col, %rd_col64;".into());
    body.push(format!("mul.lo.u64 %rd_cio, %rd_col64, {io_bytes};"));
    body.push(format!("mul.lo.u64 %rd_cout, %rd_col64, {out_bytes};"));
    if run_cols > 0 {
        body.push(format!("div.u32 %r_run, %r_col, {run_cols};"));
        body.push(format!("rem.u32 %r_in_run, %r_col, {run_cols};"));
        body.push("cvt.u64.u32 %rd_in_run, %r_in_run;".into());
    }

    let emit_streams_prologue = |body: &mut Vec<String>| {
        if let Some(prog) = hooks.streams_prologue {
            body.push("mad.lo.u32 %r_cflat, %r_s, %r_cols, %r_col;".into());
            let outs = emit_program_at(
                body,
                prog,
                RowHookRole::Formed,
                &["%f_st"],
                "%r_row",
                "%r_cflat",
                "%r_rows",
                "%r_wcols",
                spec.accurate,
            );
            if let Some(res_reg) = outs.first() {
                crate::codegen::hooks::emit::emit_round(
                    body,
                    prog.outputs()[0].dtype,
                    res_reg,
                    "%f_st",
                );
            }
        }
    };

    if !spec.backward {
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push(format!("L_fs: setp.ge.u32 %p_sd, %r_s, {ways}; @%p_sd bra L_fse;"));
        emit_up_off(&mut body, "%r_s");
        body.push("add.u64 %rd_ptr, %rd_up_row, %rd_uoff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_up", "%rd_ptr", spec.up_dtype);
        emit_gate_act_f32(&mut body, "%f_up", "%f_g", None, GateActivation::Sigmoid, spec.accurate);
        body.push("cvt.u64.u32 %rd_s64, %r_s; mul.lo.u64 %rd_tmp, %rd_s64, %rd_d_io;".into());
        body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_cio;".into());
        emit_scalar_load_to_f32(&mut body, "%f_st", "%rd_ptr", spec.io_dtype);
        emit_streams_prologue(&mut body);
        if contiguous {
            // Dew `gated_read.py:156-162` + `activations.py:89-91`: round `logistic(up)` to
            // `up_dtype`, multiply in `out_dtype = result_type(up, streams)`, then sum in f32.
            emit_round_to_io_f32(&mut body, "%f_g", spec.up_dtype);
            body.push("mul.f32 %f_prod, %f_g, %f_st;".into());
            emit_round_to_io_f32(&mut body, "%f_prod", spec.out_dtype);
            body.push("add.f32 %f_acc, %f_acc, %f_prod;".into());
        } else {
            body.push("fma.rn.f32 %f_acc, %f_g, %f_st, %f_acc;".into());
        }
        body.push("add.u32 %r_s, %r_s, 1; bra L_fs; L_fse:".into());
        body.push(format!("mul.f32 %f_acc, %f_acc, {inv_ways_hex};"));
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_cout;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.out_dtype);
    } else {
        body.push("add.u64 %rd_ptr, %rd_dr_row, %rd_cout;".into());
        emit_scalar_load_to_f32(&mut body, "%f_dr", "%rd_ptr", spec.out_dtype);
        body.push(format!("mul.f32 %f_sc, %f_dr, {inv_ways_hex};"));
        if contiguous {
            // Transpose of `prod.astype(f32)` in Dew `gated_read.py:162,183` rounds `d_read / ways`
            // to `out_dtype` before pulling back through `logistic(up) * stream`.
            emit_round_to_io_f32(&mut body, "%f_sc", spec.out_dtype);
        }
        let emit_bwd_stream = |body: &mut Vec<String>, dst_reg: &str, round_for_hook: bool| {
            body.push("add.u64 %rd_ptr, %rd_up_row, %rd_uoff;".into());
            emit_scalar_load_to_f32(body, "%f_up", "%rd_ptr", spec.up_dtype);
            emit_gate_act_f32(body, "%f_up", "%f_g", Some("%f_gp"), GateActivation::Sigmoid, spec.accurate);
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_cio;".into());
            emit_scalar_load_to_f32(body, "%f_st", "%rd_ptr", spec.io_dtype);
            emit_streams_prologue(body);
            if contiguous {
                // Contiguous VJP (`gated_read.py:183` + `tangents.py:295-300`):
                // `g_r = round_up(sig(up))`, `d_g = round_up(round_out(d_prod * stream))`,
                // `d_up = round_up(d_g * slope_f32)`, `d_stream = round_io(round_out(d_prod * g_r))`.
                emit_round_to_io_f32(body, "%f_g", spec.up_dtype);
                body.push("mul.f32 %f_dup, %f_sc, %f_st;".into());
                emit_round_to_io_f32(body, "%f_dup", spec.out_dtype);
                if spec.up_dtype != spec.out_dtype {
                    emit_round_to_io_f32(body, "%f_dup", spec.up_dtype);
                }
                body.push("mul.f32 %f_dup, %f_dup, %f_gp;".into());
                body.push("add.u64 %rd_ptr, %rd_dup_row, %rd_uoff;".into());
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dup", spec.up_dtype);
                body.push(format!("mul.f32 {dst_reg}, %f_sc, %f_g;"));
                emit_round_to_io_f32(body, dst_reg, spec.out_dtype);
                if spec.io_dtype != spec.out_dtype {
                    emit_round_to_io_f32(body, dst_reg, spec.io_dtype);
                }
                if spec.has_other {
                    body.push("add.u64 %rd_ptr, %rd_oth_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_cio;".into());
                    emit_scalar_load_to_f32(body, "%f_oth", "%rd_ptr", spec.io_dtype);
                    body.push(format!("add.f32 {dst_reg}, {dst_reg}, %f_oth;"));
                    if round_for_hook {
                        emit_round_to_io_f32(body, dst_reg, spec.io_dtype);
                    }
                }
            } else {
                // Interleaved `read_reverse` (`gated_read.py:277-282`): unrounded FP32 math, rounded once.
                body.push("mul.f32 %f_dup, %f_sc, %f_st; mul.f32 %f_dup, %f_dup, %f_gp;".into());
                body.push("add.u64 %rd_ptr, %rd_dup_row, %rd_uoff;".into());
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dup", spec.up_dtype);
                body.push(format!("mul.f32 {dst_reg}, %f_sc, %f_g;"));
                if spec.has_other {
                    body.push("add.u64 %rd_ptr, %rd_oth_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_cio;".into());
                    emit_scalar_load_to_f32(body, "%f_oth", "%rd_ptr", spec.io_dtype);
                    body.push(format!("add.f32 {dst_reg}, {dst_reg}, %f_oth;"));
                }
                if round_for_hook {
                    emit_round_to_io_f32(body, dst_reg, spec.io_dtype);
                }
            }
        };

        if let Some((prog, outs)) = hooks.cotangent {
            let lane_names: Vec<String> = (0..ways).map(|s| format!("%f_ds{s}")).collect();
            for s in 0..ways {
                body.push(format!("mov.u32 %r_s, {s};"));
                emit_up_off(&mut body, "%r_s");
                body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_io, {s};"));
                emit_bwd_stream(&mut body, &lane_names[s as usize], true);
            }
            let lane_refs: Vec<&str> = lane_names.iter().map(String::as_str).collect();
            let hook_regs = emit_program_at(
                &mut body,
                prog,
                RowHookRole::Cotangent,
                &lane_refs,
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            let mut cursor = 0usize;
            for (out_idx, out_kind) in outs.iter().enumerate() {
                match *out_kind {
                    CollapsedHookOut::Row(dt) => {
                        emit_store_row_output(&mut body, out_idx, &hook_regs[cursor], dt, "%r_row", "%r_col", "%r_cols");
                        cursor += 1;
                    }
                    CollapsedHookOut::Parted(dt) => {
                        for s in 0..ways {
                            emit_store_parted_output(
                                &mut body,
                                out_idx,
                                &hook_regs[cursor + s as usize],
                                dt,
                                "%r_row",
                                s,
                                ways,
                                "%r_col",
                                "%r_cols",
                            );
                        }
                        cursor += ways as usize;
                    }
                    CollapsedHookOut::RowSums(_) => unreachable!("validated above"),
                }
            }
        } else {
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_bs: setp.ge.u32 %p_sd, %r_s, {ways}; @%p_sd bra L_bse;"));
            emit_up_off(&mut body, "%r_s");
            body.push("cvt.u64.u32 %rd_s64, %r_s; mul.lo.u64 %rd_tmp, %rd_s64, %rd_d_io;".into());
            emit_bwd_stream(&mut body, "%f_dst", false);
            body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_cio;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dst", spec.io_dtype);
            body.push("add.u32 %r_s, %r_s, 1; bra L_bs; L_bse:".into());
        }
    }
    body.push(format!("add.u64 %rd_col64, %rd_col64, {stride}; bra L_col;"));

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_regs: Vec<String> = vec![
        "%f_acc", "%f_prod", "%f_up", "%f_g", "%f_gp", "%f_st", "%f_dr", "%f_sc", "%f_dup", "%f_dst", "%f_oth",
        "%f_sig_tmp", "%f_one_m_sig",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if can_vec16 {
        for e in 0..vec_elems {
            f32_regs.push(format!("%f_va{e}"));
        }
        for k in 0..2u32 {
            f32_regs.push(format!("%f_vu{k}"));
            f32_regs.push(format!("%f_vs{k}"));
            if spec.backward && spec.has_other {
                f32_regs.push(format!("%f_vo{k}"));
            }
        }
    }
    if hooks.cotangent.is_some() {
        for s in 0..ways {
            f32_regs.push(format!("%f_ds{s}"));
        }
    }
    let f32_refs: Vec<&str> = f32_regs.iter().map(String::as_str).collect();
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &f32_refs),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col", "%r_s", "%r_run", "%r_in_run",
                "%r_cvt", "%r_wcols", "%r_cflat", "%r_vtmp", "%r_vchk",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_up", "%rd_st", "%rd_out", "%rd_dr", "%rd_oth", "%rd_dup", "%rd_dst",
                "%rd_cols64", "%rd_d_io", "%rd_row_el", "%rd_row_io", "%rd_row_up", "%rd_row_out",
                "%rd_st_off", "%rd_up_off", "%rd_up_row", "%rd_st_row", "%rd_out_row", "%rd_dr_row",
                "%rd_oth_row", "%rd_dup_row", "%rd_dst_row", "%rd_col64", "%rd_cio", "%rd_cout",
                "%rd_s64", "%rd_in_run", "%rd_uoff", "%rd_tmp", "%rd_ptr",
                "%rd_up_p", "%rd_st_p", "%rd_dup_p", "%rd_dst_p", "%rd_oth_p",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_cvt",
                "%r_vu0", "%r_vu1", "%r_vu2", "%r_vu3",
                "%r_vs0", "%r_vs1", "%r_vs2", "%r_vs3",
                "%r_pu0", "%r_pu1", "%r_pu2", "%r_pu3",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3",
                "%r_vo0", "%r_vo1", "%r_vo2", "%r_vo3",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_sd", "%p_sig_zero"]),
    ];

    finalize_planned_row_kernel(
        Emitter::GatedRead,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}
