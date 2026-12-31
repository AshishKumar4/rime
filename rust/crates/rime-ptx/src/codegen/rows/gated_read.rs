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
use crate::codegen::hooks::emit::col_vector_sides;
use crate::codegen::hooks::{Extent, Program};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    CollapsedHookOut, CollapsedHooks, OUTPUT_REG, RowAbiTables, RowHookRole, RowHookSite,
    check_param_budget, declare_collapsed_cotangent_outputs, declare_sides, emit_load_output_ptrs,
    emit_load_side_ptrs, emit_pack_hook_out_elem, emit_program_at, emit_program_preloaded_at,
    emit_store_parted_output, emit_store_row_output, emit_vec_store_b32, hook_out_io_dtype,
    hooks_symbol_tag, target_thread_reg_budget, validate_collapsed_hooks, validate_row_program,
};
use crate::codegen::rows::plan::{
    GateActivation, MAX_ABI_STREAM_DIVISOR, RowLaunchPlan, RowSpecError, derive_row_launch_plan,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_gate_act_f32, emit_or_aligned_ptr, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, finalize_planned_row_kernel,
    io_to_buffer_dtype, plain_row_abi, plan_row_kernel, row_legalize_dtype,
    row_target_min_cta_per_sm,
};

/// Register target for unhooked vectorized `rime.gated_read` launches (50%+ occupancy at 256t).
pub(crate) const GATED_READ_TARGET_REGS: u32 = 64;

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

/// Pricing metadata derived from [`GatedReadHooks`] and `[rows, cols]` via
/// `cost::gated_read_price_opts`, shared across Stage 4 launch selection (`stage4_rows.rs`),
/// Stage 5 cost gating (`rms_split_fusion.rs`), and `cost.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GatedReadPriceOpts {
    /// True when `streams_prologue` or `cotangent` hooks are attached.
    pub has_hooks: bool,
    /// When `Some(bytes_per_elem)`, backward replaces the `[R, ways * C]` `d_streams` store with
    /// cotangent hook outputs writing `bytes_per_elem` bytes per `(row, col)` element.
    pub cotangent_out_bytes_per_elem: Option<u32>,
    /// Max element byte width across vectorizable (`Bf16`/`F16`/`F32`) cotangent outputs (`0` when none).
    pub cotangent_vec_max_bytes: u32,
    /// Number of narrow (16-bit) cotangent output lanes needing an even-element staging float.
    pub cotangent_narrow_out_slots: u32,
    /// True when any cotangent output has a non-vectorizable dtype (outside `Bf16`/`F16`/`F32`).
    pub cotangent_unvectorizable: bool,
    /// Total distinct bytes read by cotangent hook side operands across `[rows, cols]`.
    pub cotangent_side_bytes: u64,
    /// Per-element narrow (`< 4 B`) conversions from cotangent hook outputs and side/entry reads.
    pub cotangent_narrow_convs_per_elem: u32,
}

impl GatedReadHooks<'_> {
    pub(crate) const fn has_any(&self) -> bool {
        self.streams_prologue.is_some() || self.cotangent.is_some()
    }

    /// Shape-independent layout & vectorization metadata shared by kernel planning and `cost.rs`.
    pub(crate) fn layout_price_opts(&self, ways: u32) -> GatedReadPriceOpts {
        let mut opts = GatedReadPriceOpts {
            has_hooks: self.has_any(),
            ..GatedReadPriceOpts::default()
        };
        if let Some((_, outs)) = self.cotangent {
            let mut out_bytes = 0u32;
            let mut max_elem = 0u32;
            let mut narrow_slots = 0u32;
            let mut unvec = false;
            for &out in outs {
                let (lanes, dt) = match out {
                    CollapsedHookOut::Row(d) => (1u32, d),
                    CollapsedHookOut::Parted(d) => (ways, d),
                    CollapsedHookOut::RowSums(d) => (0u32, d),
                };
                out_bytes = out_bytes.saturating_add(lanes.saturating_mul(dt.bytes()));
                match hook_out_io_dtype(dt) {
                    Some(io) => {
                        let eb = io.element_bytes();
                        max_elem = max_elem.max(eb);
                        if eb < 4 {
                            narrow_slots = narrow_slots.saturating_add(lanes);
                        }
                    }
                    None => unvec = true,
                }
            }
            opts.cotangent_out_bytes_per_elem = Some(out_bytes);
            opts.cotangent_vec_max_bytes = max_elem;
            opts.cotangent_narrow_out_slots = narrow_slots;
            opts.cotangent_unvectorizable = unvec;
        }
        opts
    }
}

const fn gated_read_packed_reg_budget(
    opts: GatedReadPriceOpts,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    target_thread_reg_budget(threads, facts)
        .saturating_sub(48u32.saturating_add(opts.cotangent_narrow_out_slots))
}

/// Compile-time vector width (`4` or `8` for contiguous BF16/F16/F32 forward/backward, including
/// hooked `streams_prologue` and hardware-register-bounded `cotangent` outputs; `1` otherwise)
/// shared between [`emit_gated_read_ptx_with_facts`], [`gated_read_launch_plan`], and `cost.rs`.
pub(crate) const fn gated_read_vec_elems(
    spec: GatedReadSpec,
    opts: GatedReadPriceOpts,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    if spec.run_cols > 0 || opts.cotangent_unvectorizable {
        return 1;
    }
    let io_b = spec.io_dtype.element_bytes();
    let up_b = spec.up_dtype.element_bytes();
    let out_b = spec.out_dtype.element_bytes();
    let mut max_b = if io_b >= up_b { io_b } else { up_b };
    if out_b > max_b {
        max_b = out_b;
    }
    if opts.cotangent_vec_max_bytes > max_b {
        max_b = opts.cotangent_vec_max_bytes;
    }
    let base_v = 16 / max_b;
    let Some(cot_bpe) = opts.cotangent_out_bytes_per_elem else {
        return base_v;
    };
    let budget = gated_read_packed_reg_budget(opts, threads, facts);
    let per_col_bytes = spec.ways * io_b + cot_bpe;
    let mut v = base_v;
    while v >= 4 {
        if (per_col_bytes * v) / 4 <= budget {
            return v;
        }
        v /= 2;
    }
    1
}

/// Runtime effective vector width for `cols` columns (`v` when `cols % v == 0`, else scalar `1`),
/// shared across launch warp derivation, `cost.rs` register pricing, and warp candidate filtering.
pub(crate) const fn gated_read_runtime_vec_elems(
    spec: GatedReadSpec,
    opts: GatedReadPriceOpts,
    threads: u32,
    cols: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    let v = gated_read_vec_elems(spec, opts, threads, facts);
    if cols > 0 && cols.is_multiple_of(v) { v } else { 1 }
}

/// Validates static `GatedReadSpec` parameters and derives the launch plan for `opts`
/// without requiring full hook ASTs, shared between kernel planning and `cost.rs`.
pub(crate) fn gated_read_launch_plan(
    spec: GatedReadSpec,
    opts: GatedReadPriceOpts,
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
    let mut warps = plan.warps_per_block;
    if spec.threads_per_block == 0 && spec.row_width_hint > 0 {
        for _ in 0..2 {
            let width = gated_read_runtime_vec_elems(spec, opts, warps * 32, spec.row_width_hint, facts);
            warps = plan.warps_per_block.min(spec.row_width_hint.div_ceil(width * 32).max(1));
        }
    }
    let threads = warps * 32;
    let vlen = gated_read_vec_elems(spec, opts, threads, facts);
    let min_cta_per_sm = if !opts.has_hooks && threads <= 512 {
        row_target_min_cta_per_sm(threads, 0, GATED_READ_TARGET_REGS, plan.min_cta_per_sm, facts)
    } else {
        plan.min_cta_per_sm
    };
    Ok(RowLaunchPlan {
        threads_per_block: threads,
        warps_per_block: warps,
        vec_elems: vlen,
        reduce_scratch_bytes: 0,
        stage_smem_bytes: 0,
        total_smem_bytes: 0,
        min_cta_per_sm,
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
    gated_read_launch_plan(spec, hooks.layout_price_opts(spec.ways), facts)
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
                Extent::divided(0, 1, ways_u16),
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
                Extent::divided(0, 1, ways_u16),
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
        "rime_rows_gated_read_{}_{}_{}_{}_w{}_rc{}_o{}_t{stride}_{}{}{}_{}",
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
    let emit_streams_prologue_reg = |body: &mut Vec<String>, prog: &Program, reg: &str| {
        let outs = emit_program_at(
            body, prog, RowHookRole::Formed, &[reg], "%r_row", "%r_cflat", "%r_rows", "%r_wcols",
            spec.accurate,
        );
        if let Some(res_reg) = outs.first() {
            crate::codegen::hooks::emit::emit_round(body, prog.outputs()[0].dtype, res_reg, reg);
        }
    };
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
    body.push(format!("mul.lo.u64 %rd_d_up, %rd_cols64, {up_bytes};"));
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
    // Coalesced 128-bit (`v4.b32`) / 64-bit (`v2.b32`) fast path for contiguous BF16/F16/F32
    // forward & backward (uniform or mixed-dtype), including `streams_prologue` and `cotangent`.
    let vec_elems: u32 = plan.vec_elems;
    let can_vec16 = vec_elems > 1;
    let mut cot_slot_dts: Vec<ReductionIoDType> = Vec::new();
    let mut cot_out_count = 0usize;
    if can_vec16 {
        // Runtime alignment check: `cols % vec_elems == 0` (also guarantees stream-stride alignment)
        // AND every row/output base aligned to its own vector transaction width (`8 B` or `16 B`).
        let up_align = vec_elems * up_bytes;
        let io_align = vec_elems * io_bytes;
        let out_align = vec_elems * out_bytes;
        body.push("mov.u64 %rd_al, 0;".into());
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_up_row", up_align);
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_st_row", io_align);
        if !spec.backward {
            emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_out_row", out_align);
        } else {
            emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_dr_row", out_align);
            emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_dup_row", up_align);
            if let Some((_, outs)) = hooks.cotangent {
                cot_out_count = outs.len();
                for (out_idx, out_kind) in outs.iter().enumerate() {
                    let dt = hook_out_io_dtype(out_kind.dtype()).expect("vectorized cotangent output");
                    let eb = dt.element_bytes();
                    let row_mult = match out_kind {
                        CollapsedHookOut::Row(_) => {
                            cot_slot_dts.push(dt);
                            eb
                        }
                        CollapsedHookOut::Parted(_) => {
                            for _ in 0..ways {
                                cot_slot_dts.push(dt);
                            }
                            ways * eb
                        }
                        CollapsedHookOut::RowSums(_) => unreachable!("validated above"),
                    };
                    body.push(format!(
                        "mul.lo.u64 %rd_tmp, %rd_row_el, {row_mult}; add.u64 %rd_hkor{out_idx}, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                    ));
                    emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_hkor{out_idx}"), vec_elems * eb);
                }
            } else {
                emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_dst_row", io_align);
            }
            if spec.has_other {
                emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_oth_row", io_align);
            }
        }
        body.push("cvt.u32.u64 %r_vtmp, %rd_al; and.b32 %r_vtmp, %r_vtmp, 15;".into());
        body.push(format!("and.b32 %r_vchk, %r_cols, {}; or.b32 %r_vtmp, %r_vtmp, %r_vchk;", vec_elems - 1));
        body.push("setp.ne.u32 %p_done, %r_vtmp, 0; @%p_done bra L_scalar_entry;".into());

        let emit_vec_ld_b32 = |body: &mut Vec<String>, pfx: &str, ptr: &str, dt: ReductionIoDType| {
            match (vec_elems * dt.element_bytes()) / 4 {
                4 => body.push(format!("ld.global.v4.b32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [{ptr}];")),
                2 => body.push(format!("ld.global.v2.b32 {{{pfx}0, {pfx}1}}, [{ptr}];")),
                other => unreachable!("unsupported gated_read vector word count: {other}"),
            }
        };
        let emit_vec_st_b32 = |body: &mut Vec<String>, ptr: &str, pfx: &str, dt: ReductionIoDType| {
            emit_vec_store_b32(body, ptr, pfx, vec_elems, dt);
        };
        let emit_unpack_vec = |body: &mut Vec<String>, r_pfx: &str, f_pfx: &str, dt: ReductionIoDType| {
            match dt {
                ReductionIoDType::F32 => {
                    for i in 0..vec_elems {
                        body.push(format!("mov.b32 {f_pfx}{i}, {r_pfx}{i};"));
                    }
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    let cvt = if matches!(dt, ReductionIoDType::Bf16) { "cvt.f32.bf16" } else { "cvt.f32.f16" };
                    for p in 0..(vec_elems / 2) {
                        body.push(format!("mov.b32 {{%h0, %h1}}, {r_pfx}{p};"));
                        body.push(format!("{cvt} {f_pfx}{}, %h0; {cvt} {f_pfx}{}, %h1;", 2 * p, 2 * p + 1));
                    }
                }
            }
        };
        let emit_pack_vec = |body: &mut Vec<String>, f_pfx: &str, r_pfx: &str, dt: ReductionIoDType| {
            match dt {
                ReductionIoDType::F32 => {
                    for i in 0..vec_elems {
                        body.push(format!("mov.b32 {r_pfx}{i}, {f_pfx}{i};"));
                    }
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    let pack = if matches!(dt, ReductionIoDType::Bf16) {
                        "cvt.rn.bf16x2.f32"
                    } else {
                        "cvt.rn.f16x2.f32"
                    };
                    for p in 0..(vec_elems / 2) {
                        body.push(format!("{pack} {r_pfx}{p}, {f_pfx}{}, {f_pfx}{};", 2 * p + 1, 2 * p));
                    }
                }
            }
        };
        let emit_unpack_pair = |body: &mut Vec<String>,
                                r_pfx: &str,
                                f0: &str,
                                f1: &str,
                                p: u32,
                                dt: ReductionIoDType| {
            match dt {
                ReductionIoDType::F32 => {
                    body.push(format!("mov.b32 {f0}, {r_pfx}{}; mov.b32 {f1}, {r_pfx}{};", 2 * p, 2 * p + 1));
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    let cvt = if matches!(dt, ReductionIoDType::Bf16) { "cvt.f32.bf16" } else { "cvt.f32.f16" };
                    body.push(format!("mov.b32 {{%h0, %h1}}, {r_pfx}{p}; {cvt} {f0}, %h0; {cvt} {f1}, %h1;"));
                }
            }
        };
        let emit_pack_pair = |body: &mut Vec<String>,
                              f0: &str,
                              f1: &str,
                              r_pfx: &str,
                              p: u32,
                              dt: ReductionIoDType| {
            match dt {
                ReductionIoDType::F32 => {
                    body.push(format!("mov.b32 {r_pfx}{}, {f0}; mov.b32 {r_pfx}{}, {f1};", 2 * p, 2 * p + 1));
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    let pack = if matches!(dt, ReductionIoDType::Bf16) {
                        "cvt.rn.bf16x2.f32"
                    } else {
                        "cvt.rn.f16x2.f32"
                    };
                    body.push(format!("{pack} {r_pfx}{p}, {f1}, {f0};"));
                }
            }
        };
        let sp_vec_sides = hooks
            .streams_prologue
            .map_or_else(Vec::new, |p| col_vector_sides(p, vec_elems));
        let emit_vec_streams_prologue_elem =
            |body: &mut Vec<String>, s_imm: Option<u32>, e: u32, reg: &str| {
                if let Some(prog) = hooks.streams_prologue {
                    let tag = match s_imm {
                        Some(s) => format!("GRSP{s}"),
                        None => "GRSPL".into(),
                    };
                    if e == 0 {
                        match s_imm {
                            Some(0) => body.push("mov.u32 %r_cflat, %r_col;".into()),
                            Some(s) => body.push(format!("mad.lo.u32 %r_cflat, %r_cols, {s}, %r_col;")),
                            None => body.push("mad.lo.u32 %r_cflat, %r_s, %r_cols, %r_col;".into()),
                        }
                    } else {
                        body.push("add.u32 %r_cflat, %r_cflat, 1;".into());
                    }
                    let sp_site = RowHookSite {
                        role: RowHookRole::Formed,
                        row: "%r_row",
                        col: "%r_cflat",
                        rows: "%r_rows",
                        cols: "%r_wcols",
                        accurate: spec.accurate,
                    };
                    let outs = emit_program_preloaded_at(
                        body, prog, sp_site, &[reg], &sp_vec_sides, e, &tag,
                    );
                    if let Some(res_reg) = outs.first() {
                        crate::codegen::hooks::emit::emit_round(
                            body,
                            prog.outputs()[0].dtype,
                            res_reg,
                            reg,
                        );
                    }
                }
            };
        let emit_prefetch_pair = |body: &mut Vec<String>, nxt_u: &str, nxt_s: &str| {
            body.push("add.u64 %rd_up_p, %rd_up_p, %rd_d_up;".into());
            body.push("add.u64 %rd_st_p, %rd_st_p, %rd_d_io;".into());
            emit_vec_ld_b32(body, nxt_u, "%rd_up_p", spec.up_dtype);
            emit_vec_ld_b32(body, nxt_s, "%rd_st_p", spec.io_dtype);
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
            if spec.up_dtype != spec.out_dtype {
                emit_round_to_io_f32(body, "%f_dup", spec.up_dtype);
            }
            body.push(format!("mul.f32 {up_reg}, %f_dup, %f_gp;"));
            body.push(format!("mul.f32 {st_reg}, {va_reg}, %f_g;"));
            emit_round_to_io_f32(body, st_reg, spec.out_dtype);
            if spec.io_dtype != spec.out_dtype {
                emit_round_to_io_f32(body, st_reg, spec.io_dtype);
            }
            if let Some(oth) = oth_reg {
                body.push(format!("add.f32 {st_reg}, {st_reg}, {oth};"));
            }
        };
        // Pair-by-pair (word-by-word) unpack/compute/pack keeps live unpacked FP32 state at 4..6
        // registers instead of 16..24, cutting register pressure by 12..18 regs on BF16/F16.
        let emit_stream_body = |body: &mut Vec<String>,
                                cur_u: &str,
                                cur_s: &str,
                                advance: bool,
                                s_imm: Option<u32>,
                                cot_dst_pfx: Option<&str>| {
            if spec.backward && spec.has_other {
                emit_vec_ld_b32(body, "%r_vo", "%rd_oth_p", spec.io_dtype);
            }
            for p in 0..(vec_elems / 2) {
                let (lane0, lane1) = (2 * p, 2 * p + 1);
                emit_unpack_pair(body, cur_u, "%f_u0", "%f_u1", p, spec.up_dtype);
                emit_unpack_pair(body, cur_s, "%f_s0", "%f_s1", p, spec.io_dtype);
                emit_vec_streams_prologue_elem(body, s_imm, lane0, "%f_s0");
                emit_vec_streams_prologue_elem(body, s_imm, lane1, "%f_s1");
                if !spec.backward {
                    emit_vec_fwd_elem(body, "%f_u0", "%f_s0", &format!("%f_va{lane0}"));
                    emit_vec_fwd_elem(body, "%f_u1", "%f_s1", &format!("%f_va{lane1}"));
                } else {
                    if spec.has_other {
                        emit_unpack_pair(body, "%r_vo", "%f_o0", "%f_o1", p, spec.io_dtype);
                    }
                    emit_vec_bwd_elem(
                        body,
                        "%f_u0",
                        "%f_s0",
                        spec.has_other.then_some("%f_o0"),
                        &format!("%f_va{lane0}"),
                    );
                    emit_vec_bwd_elem(
                        body,
                        "%f_u1",
                        "%f_s1",
                        spec.has_other.then_some("%f_o1"),
                        &format!("%f_va{lane1}"),
                    );
                    emit_pack_pair(body, "%f_u0", "%f_u1", cur_u, p, spec.up_dtype);
                    let ds_dst = cot_dst_pfx.unwrap_or(cur_s);
                    emit_pack_pair(body, "%f_s0", "%f_s1", ds_dst, p, spec.io_dtype);
                }
            }
            if spec.backward {
                emit_vec_st_b32(body, "%rd_dup_p", cur_u, spec.up_dtype);
                if cot_dst_pfx.is_none() {
                    emit_vec_st_b32(body, "%rd_dst_p", cur_s, spec.io_dtype);
                }
                if advance {
                    body.push("add.u64 %rd_dup_p, %rd_dup_p, %rd_d_up;".into());
                    if cot_dst_pfx.is_none() {
                        body.push("add.u64 %rd_dst_p, %rd_dst_p, %rd_d_io;".into());
                    }
                    if spec.has_other {
                        body.push("add.u64 %rd_oth_p, %rd_oth_p, %rd_d_io;".into());
                    }
                }
            }
        };
        // 64-bit column cursor + direct per-row pointer advancement avoids `%rd_cio`/`%rd_cup`/
        // `%rd_cout` live across the inner stream walk (path is disjoint from `L_scalar_entry`).
        let col_step = u64::from(stride) * u64::from(vec_elems);
        body.push(format!("mul.wide.u32 %rd_col64, %r_tid, {vec_elems};"));
        body.push(format!("mul.lo.u64 %rd_tmp, %rd_col64, {up_bytes}; add.u64 %rd_up_row, %rd_up_row, %rd_tmp;"));
        if spec.backward {
            body.push("add.u64 %rd_dup_row, %rd_dup_row, %rd_tmp;".into());
        }
        body.push(format!("mul.lo.u64 %rd_tmp, %rd_col64, {io_bytes}; add.u64 %rd_st_row, %rd_st_row, %rd_tmp;"));
        if spec.backward {
            if hooks.cotangent.is_none() {
                body.push("add.u64 %rd_dst_row, %rd_dst_row, %rd_tmp;".into());
            }
            if spec.has_other {
                body.push("add.u64 %rd_oth_row, %rd_oth_row, %rd_tmp;".into());
            }
        }
        body.push(format!("mul.lo.u64 %rd_tmp, %rd_col64, {out_bytes};"));
        if !spec.backward {
            body.push("add.u64 %rd_out_row, %rd_out_row, %rd_tmp;".into());
        } else {
            body.push("add.u64 %rd_dr_row, %rd_dr_row, %rd_tmp;".into());
        }
        body.push("L_vcol: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_exit;".into());
        if hooks.has_any() {
            body.push("cvt.u32.u64 %r_col, %rd_col64;".into());
        }
        if !spec.backward {
            for e in 0..vec_elems {
                body.push(format!("mov.f32 %f_va{e}, 0f00000000;"));
            }
        } else {
            emit_vec_ld_b32(&mut body, "%r_vo", "%rd_dr_row", spec.out_dtype);
            body.push("mov.u64 %rd_dup_p, %rd_dup_row;".into());
            if hooks.cotangent.is_none() {
                body.push("mov.u64 %rd_dst_p, %rd_dst_row;".into());
            }
            if spec.has_other {
                body.push("mov.u64 %rd_oth_p, %rd_oth_row;".into());
            }
        }
        // Issue stream 0 (`up`, `streams`) load (overlapped with `d_read` on backward), then run
        // a 2-stage software-pipelined walk.
        body.push("mov.u64 %rd_up_p, %rd_up_row;".into());
        body.push("mov.u64 %rd_st_p, %rd_st_row;".into());
        emit_vec_ld_b32(&mut body, "%r_vu", "%rd_up_p", spec.up_dtype);
        emit_vec_ld_b32(&mut body, "%r_vs", "%rd_st_p", spec.io_dtype);
        if spec.backward {
            emit_unpack_vec(&mut body, "%r_vo", "%f_va", spec.out_dtype);
            for e in 0..vec_elems {
                body.push(format!("mul.f32 %f_va{e}, %f_va{e}, {inv_ways_hex};"));
                emit_round_to_io_f32(&mut body, &format!("%f_va{e}"), spec.out_dtype);
            }
        }
        if let Some((prog, outs)) = hooks.cotangent {
            for s in 0..ways {
                let (cur_u, cur_s) = if (s & 1) == 0 { ("%r_vu", "%r_vs") } else { ("%r_pu", "%r_ps") };
                let (nxt_u, nxt_s) = if (s & 1) == 0 { ("%r_pu", "%r_ps") } else { ("%r_vu", "%r_vs") };
                if s + 1 < ways {
                    emit_prefetch_pair(&mut body, nxt_u, nxt_s);
                }
                let hds_pfx = format!("%r_hds{s}_");
                emit_stream_body(&mut body, cur_u, cur_s, s + 1 < ways, Some(s), Some(&hds_pfx));
            }
            let lane_names: Vec<String> = (0..ways).map(|s| format!("%f_ds{s}")).collect();
            let lane_refs: Vec<&str> = lane_names.iter().map(String::as_str).collect();
            let cot_vec_sides = col_vector_sides(prog, vec_elems);
            for e in 0..vec_elems {
                for s in 0..ways {
                    match spec.io_dtype {
                        ReductionIoDType::F32 => {
                            body.push(format!("mov.b32 %f_ds{s}, %r_hds{s}_{e};"));
                        }
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            let cvt = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                                "cvt.f32.bf16"
                            } else {
                                "cvt.f32.f16"
                            };
                            let p = e / 2;
                            let h = if (e & 1) == 0 { "%h0" } else { "%h1" };
                            body.push(format!("mov.b32 {{%h0, %h1}}, %r_hds{s}_{p}; {cvt} %f_ds{s}, {h};"));
                        }
                    }
                }
                if e == 0 {
                    body.push("mov.u32 %r_ce, %r_col;".into());
                } else {
                    body.push(format!("add.u32 %r_ce, %r_col, {e};"));
                }
                let cot_site = RowHookSite::standard(RowHookRole::Cotangent, "%r_ce", spec.accurate);
                let hook_regs = emit_program_preloaded_at(
                    &mut body, prog, cot_site, &lane_refs, &cot_vec_sides, e, "GRC",
                );
                for (slot_idx, (&dt, hreg)) in cot_slot_dts.iter().zip(&hook_regs).enumerate() {
                    emit_pack_hook_out_elem(&mut body, slot_idx, dt, e, hreg);
                }
            }
            let mut cursor = 0usize;
            for (out_idx, out_kind) in outs.iter().enumerate() {
                match *out_kind {
                    CollapsedHookOut::Row(d) => {
                        let dt = hook_out_io_dtype(d).expect("vectorized cotangent output");
                        let eb = dt.element_bytes();
                        body.push(format!("mul.lo.u64 %rd_tmp, %rd_col64, {eb}; add.u64 %rd_ptr, %rd_hkor{out_idx}, %rd_tmp;"));
                        emit_vec_st_b32(&mut body, "%rd_ptr", &format!("%r_ho{cursor}_"), dt);
                        cursor += 1;
                    }
                    CollapsedHookOut::Parted(d) => {
                        let dt = hook_out_io_dtype(d).expect("vectorized cotangent output");
                        let eb = dt.element_bytes();
                        body.push(format!("mul.lo.u64 %rd_tmp, %rd_col64, {eb}; add.u64 %rd_ptr, %rd_hkor{out_idx}, %rd_tmp;"));
                        if ways > 1 {
                            body.push(format!("mul.lo.u64 %rd_s64, %rd_cols64, {eb};"));
                        }
                        for s in 0..ways {
                            if s > 0 {
                                body.push("add.u64 %rd_ptr, %rd_ptr, %rd_s64;".into());
                            }
                            emit_vec_st_b32(&mut body, "%rd_ptr", &format!("%r_ho{}_", cursor + s as usize), dt);
                        }
                        cursor += ways as usize;
                    }
                    CollapsedHookOut::RowSums(_) => unreachable!("validated above"),
                }
            }
        } else if hooks.streams_prologue.is_some() {
            // Compact runtime loop keeps `streams_prologue` PTX size O(vec_elems) for any `ways`.
            let up_words = (vec_elems * up_bytes) / 4;
            let io_words = (vec_elems * io_bytes) / 4;
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_vs: setp.ge.u32 %p_sd, %r_s, {ways}; @%p_sd bra L_vse;"));
            body.push(format!("add.u32 %r_snext, %r_s, 1; setp.lt.u32 %p_vnxt, %r_snext, {ways}; @!%p_vnxt bra L_vnopf;"));
            emit_prefetch_pair(&mut body, "%r_pu", "%r_ps");
            body.push("L_vnopf:".into());
            emit_stream_body(&mut body, "%r_vu", "%r_vs", true, None, None);
            body.push("@!%p_vnxt bra L_vse;".into());
            for w in 0..up_words {
                body.push(format!("mov.b32 %r_vu{w}, %r_pu{w};"));
            }
            for w in 0..io_words {
                body.push(format!("mov.b32 %r_vs{w}, %r_ps{w};"));
            }
            body.push("mov.u32 %r_s, %r_snext; bra L_vs; L_vse:".into());
        } else if ways <= 8 {
            for s in 0..ways {
                let (cur_u, cur_s) = if (s & 1) == 0 { ("%r_vu", "%r_vs") } else { ("%r_pu", "%r_ps") };
                let (nxt_u, nxt_s) = if (s & 1) == 0 { ("%r_pu", "%r_ps") } else { ("%r_vu", "%r_vs") };
                if s + 1 < ways {
                    emit_prefetch_pair(&mut body, nxt_u, nxt_s);
                }
                emit_stream_body(&mut body, cur_u, cur_s, s + 1 < ways, Some(s), None);
            }
        } else {
            let pairs = ways / 2;
            let odd = (ways & 1) == 1;
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_vp: setp.ge.u32 %p_sd, %r_s, {}; @%p_sd bra L_vpe;", pairs - 1));
            emit_prefetch_pair(&mut body, "%r_pu", "%r_ps");
            emit_stream_body(&mut body, "%r_vu", "%r_vs", true, None, None);
            emit_prefetch_pair(&mut body, "%r_vu", "%r_vs");
            emit_stream_body(&mut body, "%r_pu", "%r_ps", true, None, None);
            body.push("add.u32 %r_s, %r_s, 1; bra L_vp; L_vpe:".into());
            emit_prefetch_pair(&mut body, "%r_pu", "%r_ps");
            emit_stream_body(&mut body, "%r_vu", "%r_vs", true, None, None);
            if odd {
                emit_prefetch_pair(&mut body, "%r_vu", "%r_vs");
                emit_stream_body(&mut body, "%r_pu", "%r_ps", true, None, None);
                emit_stream_body(&mut body, "%r_vu", "%r_vs", false, None, None);
            } else {
                emit_stream_body(&mut body, "%r_pu", "%r_ps", false, None, None);
            }
        }
        if !spec.backward {
            for e in 0..vec_elems {
                body.push(format!("mul.f32 %f_va{e}, %f_va{e}, {inv_ways_hex};"));
            }
            emit_pack_vec(&mut body, "%f_va", "%r_vo", spec.out_dtype);
            emit_vec_st_b32(&mut body, "%rd_out_row", "%r_vo", spec.out_dtype);
            body.push(format!("add.u64 %rd_out_row, %rd_out_row, {};", col_step * u64::from(out_bytes)));
        } else {
            body.push(format!("add.u64 %rd_dr_row, %rd_dr_row, {};", col_step * u64::from(out_bytes)));
            body.push(format!("add.u64 %rd_dup_row, %rd_dup_row, {};", col_step * u64::from(up_bytes)));
            if hooks.cotangent.is_none() {
                body.push(format!("add.u64 %rd_dst_row, %rd_dst_row, {};", col_step * u64::from(io_bytes)));
            }
            if spec.has_other {
                body.push(format!("add.u64 %rd_oth_row, %rd_oth_row, {};", col_step * u64::from(io_bytes)));
            }
        }
        body.push(format!("add.u64 %rd_up_row, %rd_up_row, {};", col_step * u64::from(up_bytes)));
        body.push(format!("add.u64 %rd_st_row, %rd_st_row, {};", col_step * u64::from(io_bytes)));
        body.push(format!("add.u64 %rd_col64, %rd_col64, {col_step}; bra L_vcol;"));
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
            emit_streams_prologue_reg(body, prog, "%f_st");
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
        f32_regs.extend(["%f_u0", "%f_u1", "%f_s0", "%f_s1"].into_iter().map(String::from));
        if spec.backward && spec.has_other {
            f32_regs.extend(["%f_o0", "%f_o1"].into_iter().map(String::from));
        }
    }
    if hooks.cotangent.is_some() {
        for s in 0..ways {
            f32_regs.push(format!("%f_ds{s}"));
        }
        if can_vec16 {
            for (slot_idx, &dt) in cot_slot_dts.iter().enumerate() {
                if !matches!(dt, ReductionIoDType::F32) {
                    f32_regs.push(format!("%f_ho_ev{slot_idx}"));
                }
            }
        }
    }
    let mut u64_regs: Vec<String> = vec![
        "%rd_up", "%rd_st", "%rd_out", "%rd_dr", "%rd_oth", "%rd_dup", "%rd_dst",
        "%rd_cols64", "%rd_d_io", "%rd_d_up", "%rd_row_el", "%rd_row_io", "%rd_row_up", "%rd_row_out",
        "%rd_st_off", "%rd_up_off", "%rd_up_row", "%rd_st_row", "%rd_out_row", "%rd_dr_row",
        "%rd_oth_row", "%rd_dup_row", "%rd_dst_row", "%rd_col64", "%rd_cio", "%rd_cup", "%rd_cout",
        "%rd_al", "%rd_s64", "%rd_in_run", "%rd_uoff", "%rd_tmp", "%rd_ptr",
        "%rd_up_p", "%rd_st_p", "%rd_dup_p", "%rd_dst_p", "%rd_oth_p",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let mut b32_regs: Vec<String> = vec![
        "%b_cvt",
        "%r_vu0", "%r_vu1", "%r_vu2", "%r_vu3",
        "%r_vs0", "%r_vs1", "%r_vs2", "%r_vs3",
        "%r_pu0", "%r_pu1", "%r_pu2", "%r_pu3",
        "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3",
        "%r_vo0", "%r_vo1", "%r_vo2", "%r_vo3",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if can_vec16 && hooks.cotangent.is_some() {
        for out_idx in 0..cot_out_count {
            u64_regs.push(format!("%rd_hkor{out_idx}"));
        }
        let io_words = (vec_elems * io_bytes) / 4;
        for s in 0..ways {
            for w in 0..io_words {
                b32_regs.push(format!("%r_hds{s}_{w}"));
            }
        }
        for (slot_idx, &dt) in cot_slot_dts.iter().enumerate() {
            let words = (vec_elems * dt.element_bytes()) / 4;
            for w in 0..words {
                b32_regs.push(format!("%r_ho{slot_idx}_{w}"));
            }
        }
    }
    let f32_refs: Vec<&str> = f32_regs.iter().map(String::as_str).collect();
    let u64_refs: Vec<&str> = u64_regs.iter().map(String::as_str).collect();
    let b32_refs: Vec<&str> = b32_regs.iter().map(String::as_str).collect();
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &f32_refs),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col", "%r_s", "%r_snext", "%r_ce",
                "%r_run", "%r_in_run", "%r_cvt", "%r_wcols", "%r_cflat", "%r_vtmp", "%r_vchk",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(PtxType::B32, &b32_refs),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_sd", "%p_vnxt", "%p_sig_zero"]),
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
