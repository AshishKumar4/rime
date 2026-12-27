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
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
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
    PlannedRowKernel, emit_gate_act_f32, emit_round_to_io_f32, emit_scalar_load_to_f32,
    emit_scalar_store_from_f32, finalize_planned_row_kernel, io_to_buffer_dtype, plan_row_kernel,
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
        if matches!(self.io_dtype, ReductionIoDType::Bf16)
            || matches!(self.up_dtype, ReductionIoDType::Bf16)
            || matches!(self.out_dtype, ReductionIoDType::Bf16)
        {
            ReductionIoDType::Bf16
        } else {
            self.io_dtype
        }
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

pub(crate) fn validate_gated_read_spec(
    spec: GatedReadSpec,
    hooks: GatedReadHooks<'_>,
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
    let plan = derive_row_launch_plan(
        spec.io_dtype,
        spec.row_width_hint,
        0,
        false,
        spec.threads_per_block,
        facts,
    )?;
    Ok(RowLaunchPlan {
        stage_smem_bytes: 0,
        total_smem_bytes: 0,
        ..plan
    })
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

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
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

    body.push("mov.u32 %r_col, %r_tid;".into());
    body.push("L_col: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
    body.push("cvt.u64.u32 %rd_col64, %r_col;".into());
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

    let contiguous = run_cols == 0;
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
    body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_col;"));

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
                "%r_cvt", "%r_wcols", "%r_cflat",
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
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_cvt"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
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
