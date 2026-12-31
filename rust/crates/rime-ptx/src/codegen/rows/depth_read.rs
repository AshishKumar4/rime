//! Single-pass register-resident multi-query block attention residual (`rime.depth_read`).
//!
//! Normalizes `N` depth sources per row (`vals[R, N_base, D]` plus optional `extra[R, D]`),
//! computes `Q` query dot products (`queries[Q, D]`), applies row-wise softmax, and writes
//! weighted outputs `[R, Q, D]` in a single HBM read pass (with a general 2-pass streaming
//! fallback for arbitrary widths/source counts).
//!
//! Uses disjoint SMEM reduction slots (`0` for `sum_sq[0..N]`, `4 * warps * N` for `dot[0..Q*N]`)
//! with `trailing_barrier = false` so each persistent row executes 2 CTA barriers instead of 4.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::check_row_facts;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::RowSpecError;
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_block_reduce_f32, emit_block_reduce_f32_batch,
    emit_round_to_io_f32, emit_row_exit, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_unpack_b32s_to_f32s, emit_v4_global_store_from_f32, emit_vec_global_load_matching,
    finalize_planned_row_kernel, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
    row_legalize_dtype, row_target_min_cta_per_sm,
};

/// Compile-time specification for fused single-pass multi-query block attention residual (`rime.depth_read`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthReadSpec {
    pub target_sm: rime_facts::TargetSm,
    pub io_dtype: ReductionIoDType,
    pub query_dtype: ReductionIoDType,
    pub sources: u32,
    pub num_queries: u32,
    pub has_extra: bool,
    pub normalize_values: bool,
    pub scaled: bool,
    pub row_width_hint: u32,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthReadLayout {
    pub threads: u32,
    pub warps: u32,
    pub smem_bytes: u32,
    pub inv_off: u32,
    pub w_off: u32,
    pub persist_ctas: u32,
    pub fast_reg: bool,
    pub min_cta_per_sm: u32,
}

/// Derives single-pass register-resident (`fast_reg`) or general 2-pass streaming geometry for [`DepthReadSpec`].
pub fn depth_read_layout(
    spec: DepthReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<DepthReadLayout, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if spec.sources == 0 || spec.num_queries == 0 || (spec.has_extra && spec.sources < 2) {
        return Err(RowSpecError::ZeroRows);
    }
    let is_b16 = matches!(spec.io_dtype, ReductionIoDType::Bf16 | ReductionIoDType::F16);
    let fast_threads = spec.row_width_hint / 8;
    let est_regs = 24u32
        .saturating_add(spec.sources.saturating_mul(4))
        .saturating_add(spec.num_queries.saturating_mul(8));
    let fast_smem = if fast_threads >= 32 {
        (fast_threads / 32)
            .checked_mul(spec.sources)
            .and_then(|v| v.checked_mul(1 + spec.num_queries))
            .and_then(|v| v.checked_mul(4))
            .map(|b| align_up(b, 128))
    } else {
        None
    };
    let fast_reg = is_b16
        && spec.row_width_hint > 0
        && spec.row_width_hint.is_multiple_of(256)
        && fast_threads <= 512.min(facts.max_threads_per_block)
        && est_regs <= 128.min(facts.thread_registers)
        && fast_smem.is_some_and(|b| b <= facts.max_smem_bytes)
        && (spec.threads_per_block == 0 || spec.threads_per_block == fast_threads);

    let (threads, smem_bytes, inv_off, w_off, min_cta_per_sm) = if fast_reg {
        let smem = fast_smem.unwrap();
        let target_cta = row_target_min_cta_per_sm(fast_threads, smem, est_regs.max(32), 1, facts).min(2);
        (fast_threads, smem, 0, 0, target_cta)
    } else {
        let threads = if spec.threads_per_block == 0 {
            128
        } else if spec.threads_per_block >= 32
            && spec.threads_per_block <= facts.max_threads_per_block
            && spec.threads_per_block.is_multiple_of(32)
        {
            spec.threads_per_block
        } else {
            return Err(RowSpecError::InvalidThreadsPerBlock);
        };
        let warps = threads / 32;
        let inv_off = align_up(warps * 4, 16);
        let w_off = align_up(inv_off + spec.sources * 4, 16);
        let smem = align_up(
            w_off
                .checked_add(
                    spec.num_queries
                        .checked_mul(spec.sources)
                        .and_then(|v| v.checked_mul(4))
                        .ok_or(RowSpecError::SmemBudgetInsufficient)?,
                )
                .ok_or(RowSpecError::SmemBudgetInsufficient)?,
            128,
        );
        if smem > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        let target_cta = row_target_min_cta_per_sm(threads, smem, 64, 1, facts).min(2);
        (threads, smem, inv_off, w_off, target_cta)
    };
    let persist_ctas = facts.multiprocessors.max(1).saturating_mul(8).min(65_535);
    Ok(DepthReadLayout {
        threads,
        warps: threads / 32,
        smem_bytes,
        inv_off,
        w_off,
        persist_ctas,
        fast_reg,
        min_cta_per_sm,
    })
}

fn plan_depth_read_inner(
    spec: DepthReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<(DepthReadLayout, PlannedRowKernel), RowSpecError> {
    let layout = depth_read_layout(spec, facts)?;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let q_mask = dtype_bit(io_to_buffer_dtype(spec.query_dtype));
    let d_any = DimConstraint::AnyPos;
    let col_dim = if layout.fast_reg {
        DimConstraint::Fixed(u64::from(spec.row_width_hint))
    } else {
        d_any
    };
    let base_sources = spec.sources - u32::from(spec.has_extra);
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 2 };

    let mut params = vec![
        PtxParam { name: "p_vals".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(3),
            dims: [d_any, DimConstraint::Fixed(u64::from(base_sources)), col_dim, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: q_mask,
            rank: Some(2),
            dims: [DimConstraint::Fixed(u64::from(spec.num_queries)), eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];
    if spec.has_extra {
        params.push(PtxParam { name: "p_extra".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(2));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
    }
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(3),
        dims: [eq_r, DimConstraint::Fixed(u64::from(spec.num_queries)), eq_c, d_any, d_any],
        same_dtype_as_arg: Some(0),
    }];
    params.extend([
        PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
    ]);
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 2 },
        ScalarParamRule::Any,
    ]);
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        threads_per_block: layout.threads,
        grid_rules: [
            GridDimRule::CeilDivArgDimClamped {
                arg: 0,
                dim: 0,
                div: 1,
                mul: 1,
                max: layout.persist_ctas,
            },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: layout.smem_bytes,
    });
    let planned = plan_row_kernel(
        spec.target_sm,
        row_legalize_dtype(spec.io_dtype, &[spec.query_dtype]),
        layout.threads,
        layout.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((layout, planned))
}

/// Plans `rime.depth_read` without emitting PTX.
pub fn plan_depth_read_with_facts(
    spec: DepthReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_depth_read_inner(spec, facts).map(|(_, p)| p)
}

/// Emits certified PTX for `rime.depth_read`.
pub fn emit_depth_read_ptx_with_facts(
    spec: DepthReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (layout, planned) = plan_depth_read_inner(spec, facts).map_err(EmitError::Plan)?;
    let n = spec.sources;
    let qn = spec.num_queries;
    let base_sources = n - u32::from(spec.has_extra);
    let io_bytes = spec.io_dtype.element_bytes();
    let q_bytes = spec.query_dtype.element_bytes();
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_rows_depth_read_{}_{}_n{}_q{}_ex{}_nv{}_sc{}_fr{}_c{}_t{}{}_{arch}",
        spec.io_dtype.tag(),
        spec.query_dtype.tag(),
        n,
        qn,
        u8::from(spec.has_extra),
        u8::from(spec.normalize_values),
        u8::from(spec.scaled),
        u8::from(layout.fast_reg),
        if layout.fast_reg { spec.row_width_hint } else { 0 },
        layout.threads,
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rows_depth_read", &spec_key);

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 fused multi-query block attention residual (depth_read)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_vals, [p_vals]; cvta.to.global.u64 %rd_vals, %rd_vals;".into());
    body.push("ld.param.u64 %rd_q, [p_q]; cvta.to.global.u64 %rd_q, %rd_q;".into());
    if spec.has_extra {
        body.push("ld.param.u64 %rd_extra, [p_extra]; cvta.to.global.u64 %rd_extra, %rd_extra;".into());
    }
    body.extend([
        "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "ld.param.u32 %r_rows, [p_rows];".into(),
        "ld.param.u32 %r_cols, [p_cols];".into(),
        "ld.param.f32 %f_eps, [p_eps];".into(),
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "mov.u64 %rd_smem_tmp, smem_dr; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into(),
        "cvt.rn.f32.u32 %f_d, %r_cols;".into(),
        "rcp.approx.ftz.f32 %f_inv_d, %f_d;".into(),
    ]);
    if spec.scaled {
        body.push("rsqrt.approx.ftz.f32 %f_sc, %f_d;".into());
    }
    body.extend([
        "mov.u32 %r_row, %ctaid.x;".into(),
        "mov.u32 %r_stride, %nctaid.x;".into(),
    ]);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_vals", "%rd_q", "%rd_out", "%rd_smem_tmp", "%rd_ptr", "%rd_off", "%rd_row_off", "%rd_src_off"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_rows", "%r_cols", "%r_tid", "%r_warp", "%r_lane", "%r_smem_base", "%r_soff", "%r_saddr", "%r_row", "%r_stride"],
        ),
        PtxRegDecl::named(PtxType::Pred, &["%p_done", "%p_lane0", "%p_inw"]),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_eps", "%f_d", "%f_inv_d", "%f_wacc", "%f_shfl", "%f_tmp", "%f_max", "%f_sum"],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
    ];
    if spec.has_extra {
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_extra"]));
    }
    if spec.scaled {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_sc"]));
    }

    if layout.fast_reg {
        let x_regs = ["%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7"];
        let a_regs = ["%f_a0", "%f_a1", "%f_a2", "%f_a3", "%f_a4", "%f_a5", "%f_a6", "%f_a7"];
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_x", 8));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_a", 8));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]));
        if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
            reg_decls.push(PtxRegDecl::named(PtxType::U16, &["%uh0"]));
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_cvt"]));
        }
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_coff"]));
        for q in 0..qn {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, format!("%f_q{q}_"), 8));
        }
        for s in 0..n {
            reg_decls.push(PtxRegDecl::bank(PtxType::B32, format!("%b_s{s}_"), 4));
        }
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_ss", n));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_ir", n));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_lg", n));
        for q in 0..qn {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, format!("%f_dt{q}_"), n));
        }

        // Cache all `Q` query rows into thread registers once per CTA.
        body.push("mul.wide.u32 %rd_coff, %r_tid, 16;".into());
        let q_row_bytes = u64::from(spec.row_width_hint) * u64::from(q_bytes);
        for q in 0..qn {
            let q_regs: Vec<String> = (0..8).map(|i| format!("%f_q{q}_{i}")).collect();
            let q_refs: Vec<&str> = q_regs.iter().map(String::as_str).collect();
            let q_off = u64::from(q) * q_row_bytes;
            if q_off == 0 {
                body.push("mov.u64 %rd_src_off, %rd_q;".into());
            } else {
                body.push(format!("add.u64 %rd_src_off, %rd_q, {q_off};"));
            }
            emit_vec_global_load_matching(
                &mut body,
                &q_refs,
                "%rd_src_off",
                "%rd_coff",
                "%rd_ptr",
                spec.io_dtype,
                spec.query_dtype,
            );
            if spec.query_dtype != spec.io_dtype {
                for &qr in &q_refs {
                    emit_round_to_io_f32(&mut body, qr, spec.io_dtype);
                }
            }
        }

        let row_vec_bytes = u64::from(spec.row_width_hint) * u64::from(io_bytes);
        let vals_row_bytes = u64::from(base_sources) * row_vec_bytes;
        let out_row_bytes = u64::from(qn) * row_vec_bytes;
        let dt_smem_off = layout.warps * n * 4;

        body.push("L_row_loop:".into());
        body.push("setp.ge.u32 %p_done, %r_row, %r_rows;".into());
        body.push("@%p_done bra L_exit;".into());
        body.push("cvt.u64.u32 %rd_row_off, %r_row;".into());

        // Single HBM read pass over all `N` sources into packed registers + `sum_sq[s]`.
        for s in 0..n {
            if spec.has_extra && s == n - 1 {
                body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_off, {row_vec_bytes};"));
                body.push("add.u64 %rd_ptr, %rd_extra, %rd_ptr;".into());
            } else {
                body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_off, {vals_row_bytes};"));
                let s_off = u64::from(s) * row_vec_bytes;
                if s_off > 0 {
                    body.push(format!("add.u64 %rd_ptr, %rd_ptr, {s_off};"));
                }
                body.push("add.u64 %rd_ptr, %rd_vals, %rd_ptr;".into());
            }
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            let w0 = format!("%b_s{s}_0");
            let w1 = format!("%b_s{s}_1");
            let w2 = format!("%b_s{s}_2");
            let w3 = format!("%b_s{s}_3");
            body.push(format!("ld.global.v4.b32 {{{w0}, {w1}, {w2}, {w3}}}, [%rd_ptr];"));
            emit_unpack_b32s_to_f32s(&mut body, &[&w0, &w1, &w2, &w3], &x_regs, spec.io_dtype);
            body.push(format!("mul.f32 %f_ss{s}, {}, {};", x_regs[0], x_regs[0]));
            for &xr in &x_regs[1..] {
                body.push(format!("fma.rn.f32 %f_ss{s}, {xr}, {xr}, %f_ss{s};"));
            }
        }

        // Barrier 1 (offset 0, trailing_barrier=false): `dr_dt` uses disjoint offset `dt_smem_off`,
        // so the alternating reduction barriers protect reuse across persistent rows (2 barriers total).
        let ss_names: Vec<String> = (0..n).map(|s| format!("%f_ss{s}")).collect();
        let ss_pairs: Vec<(&str, &str)> = ss_names.iter().map(|r| (r.as_str(), r.as_str())).collect();
        emit_block_reduce_f32_batch(&mut body, &ss_pairs, ReduceOp::Sum, layout.warps, 0, "dr_ss", false);
        for s in 0..n {
            body.push(format!("fma.rn.f32 %f_tmp, %f_ss{s}, %f_inv_d, %f_eps;"));
            body.push(format!("rsqrt.approx.ftz.f32 %f_ir{s}, %f_tmp;"));
            emit_round_to_io_f32(&mut body, &format!("%f_ir{s}"), spec.io_dtype);
        }

        // Compute `dot[q, s]` over rounded normalized keys directly from register-packed sources.
        for s in 0..n {
            let w0 = format!("%b_s{s}_0");
            let w1 = format!("%b_s{s}_1");
            let w2 = format!("%b_s{s}_2");
            let w3 = format!("%b_s{s}_3");
            emit_unpack_b32s_to_f32s(&mut body, &[&w0, &w1, &w2, &w3], &x_regs, spec.io_dtype);
            for &xr in &x_regs {
                body.push(format!("mul.f32 {xr}, {xr}, %f_ir{s};"));
                emit_round_to_io_f32(&mut body, xr, spec.io_dtype);
            }
            for q in 0..qn {
                body.push(format!("mul.f32 %f_dt{q}_{s}, {}, %f_q{q}_0;", x_regs[0]));
                for (i, &xr) in x_regs.iter().enumerate().skip(1) {
                    body.push(format!("fma.rn.f32 %f_dt{q}_{s}, {xr}, %f_q{q}_{i}, %f_dt{q}_{s};"));
                }
            }
        }

        // Barrier 2 (disjoint offset `dt_smem_off`, trailing_barrier=false).
        let mut dt_names: Vec<String> = Vec::with_capacity((n * qn) as usize);
        for q in 0..qn {
            for s in 0..n {
                dt_names.push(format!("%f_dt{q}_{s}"));
            }
        }
        let dt_pairs: Vec<(&str, &str)> = dt_names.iter().map(|r| (r.as_str(), r.as_str())).collect();
        emit_block_reduce_f32_batch(&mut body, &dt_pairs, ReduceOp::Sum, layout.warps, dt_smem_off, "dr_dt", false);

        for q in 0..qn {
            for s in 0..n {
                body.push(format!("mov.f32 %f_lg{s}, %f_dt{q}_{s};"));
                if spec.scaled {
                    body.push(format!("mul.f32 %f_lg{s}, %f_lg{s}, %f_sc;"));
                }
            }
            body.push("mov.f32 %f_max, %f_lg0;".into());
            for s in 1..n {
                body.push(format!("max.f32 %f_max, %f_max, %f_lg{s};"));
            }
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            for s in 0..n {
                body.push(format!("sub.f32 %f_tmp, %f_lg{s}, %f_max;"));
                body.push("mul.f32 %f_tmp, %f_tmp, 0f3fb8aa3b;".into());
                body.push(format!("ex2.approx.ftz.f32 %f_lg{s}, %f_tmp;"));
                body.push(format!("add.f32 %f_sum, %f_sum, %f_lg{s};"));
            }
            body.push("rcp.approx.ftz.f32 %f_sum, %f_sum;".into());
            for s in 0..n {
                body.push(format!("mul.f32 %f_lg{s}, %f_lg{s}, %f_sum;"));
                emit_round_to_io_f32(&mut body, &format!("%f_lg{s}"), spec.io_dtype);
            }
            for &ar in &a_regs {
                body.push(format!("mov.f32 {ar}, 0f00000000;"));
            }
            for s in 0..n {
                let w0 = format!("%b_s{s}_0");
                let w1 = format!("%b_s{s}_1");
                let w2 = format!("%b_s{s}_2");
                let w3 = format!("%b_s{s}_3");
                emit_unpack_b32s_to_f32s(&mut body, &[&w0, &w1, &w2, &w3], &x_regs, spec.io_dtype);
                if spec.normalize_values {
                    for &xr in &x_regs {
                        body.push(format!("mul.f32 {xr}, {xr}, %f_ir{s};"));
                        emit_round_to_io_f32(&mut body, xr, spec.io_dtype);
                    }
                }
                for i in 0..8 {
                    body.push(format!("fma.rn.f32 {}, %f_lg{s}, {}, {};", a_regs[i], x_regs[i], a_regs[i]));
                }
            }
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_off, {out_row_bytes};"));
            let q_off = u64::from(q) * row_vec_bytes;
            if q_off > 0 {
                body.push(format!("add.u64 %rd_ptr, %rd_ptr, {q_off};"));
            }
            body.push("add.u64 %rd_ptr, %rd_out, %rd_ptr; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &a_regs, spec.io_dtype);
        }
        body.push("add.u32 %r_row, %r_row, %r_stride; bra L_row_loop;".into());
    } else {
        // General arbitrary-width / arbitrary-source 2-pass streaming fallback.
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_s", "%r_qi", "%r_col", "%r_idx", "%r_cvt"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_s", "%p_q", "%p_c", "%p_ex", "%p_t0"]));
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_x", "%f_qv", "%f_acc", "%f_ir", "%f_wt"]));
        if matches!(spec.io_dtype, ReductionIoDType::Bf16)
            || matches!(spec.query_dtype, ReductionIoDType::Bf16)
        {
            reg_decls.push(PtxRegDecl::named(PtxType::U16, &["%uh0"]));
        }
        if !matches!(spec.io_dtype, ReductionIoDType::F32)
            || !matches!(spec.query_dtype, ReductionIoDType::F32)
        {
            reg_decls.push(PtxRegDecl::named(PtxType::B16, &["%h0"]));
        }

        let emit_src_row_base = |body: &mut Vec<String>, s_reg: &str, dst_reg: &str, tag: &str| {
            if spec.has_extra {
                body.push(format!("setp.eq.u32 %p_ex, {s_reg}, {base_sources}; @%p_ex bra L_{tag}_ex;"));
            }
            body.push(format!("mul.wide.u32 {dst_reg}, %r_row, {base_sources};"));
            body.push(format!("cvt.u64.u32 %rd_off, {s_reg}; add.u64 {dst_reg}, {dst_reg}, %rd_off;"));
            body.push(format!("cvt.u64.u32 %rd_off, %r_cols; mul.lo.u64 {dst_reg}, {dst_reg}, %rd_off;"));
            body.push(format!("mul.lo.u64 {dst_reg}, {dst_reg}, {io_bytes}; add.u64 {dst_reg}, %rd_vals, {dst_reg};"));
            if spec.has_extra {
                body.push(format!("bra L_{tag}_dn; L_{tag}_ex:"));
                body.push(format!("mul.wide.u32 {dst_reg}, %r_row, %r_cols;"));
                body.push(format!("mul.lo.u64 {dst_reg}, {dst_reg}, {io_bytes}; add.u64 {dst_reg}, %rd_extra, {dst_reg}; L_{tag}_dn:"));
            }
        };

        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("L_row_loop:".into());
        body.push("setp.ge.u32 %p_done, %r_row, %r_rows; @%p_done bra L_exit;".into());

        // Pass 1: for each source `s`, compute `inv_rms[s]` and `logit[q, s]` into SMEM.
        body.push("mov.u32 %r_s, 0;".into());
        body.push("L_p1_s:".into());
        body.push(format!("setp.ge.u32 %p_s, %r_s, {n}; @%p_s bra L_p1_s_done;"));
        emit_src_row_base(&mut body, "%r_s", "%rd_src_off", "p1s");
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_col, %r_tid;".into());
        body.push("L_p1_sq:".into());
        body.push("setp.ge.u32 %p_c, %r_col, %r_cols; @%p_c bra L_p1_sq_done;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {io_bytes}; add.u64 %rd_ptr, %rd_src_off, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_x", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_x, %f_x, %f_acc;".into());
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_p1_sq;", layout.threads));
        body.push("L_p1_sq_done:".into());
        emit_block_reduce_f32(&mut body, "%f_acc", "%f_acc", ReduceOp::Sum, layout.warps, 0, "dr_sq");
        body.push("fma.rn.f32 %f_tmp, %f_acc, %f_inv_d, %f_eps; rsqrt.approx.ftz.f32 %f_ir, %f_tmp;".into());
        emit_round_to_io_f32(&mut body, "%f_ir", spec.io_dtype);
        body.push(format!("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", layout.inv_off));
        body.push("@%p_t0 st.shared.f32 [%r_saddr], %f_ir;".into());

        body.push("mov.u32 %r_qi, 0;".into());
        body.push("L_p1_q:".into());
        body.push(format!("setp.ge.u32 %p_q, %r_qi, {qn}; @%p_q bra L_p1_q_done;"));
        body.push(format!("mul.wide.u32 %rd_row_off, %r_qi, %r_cols; mul.lo.u64 %rd_row_off, %rd_row_off, {q_bytes}; add.u64 %rd_row_off, %rd_q, %rd_row_off;"));
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_col, %r_tid;".into());
        body.push("L_p1_dot:".into());
        body.push("setp.ge.u32 %p_c, %r_col, %r_cols; @%p_c bra L_p1_dot_done;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {io_bytes}; add.u64 %rd_ptr, %rd_src_off, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_x", "%rd_ptr", spec.io_dtype);
        body.push("mul.f32 %f_x, %f_x, %f_ir;".into());
        emit_round_to_io_f32(&mut body, "%f_x", spec.io_dtype);
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {q_bytes}; add.u64 %rd_ptr, %rd_row_off, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_qv", "%rd_ptr", spec.query_dtype);
        if spec.query_dtype != spec.io_dtype {
            emit_round_to_io_f32(&mut body, "%f_qv", spec.io_dtype);
        }
        body.push("fma.rn.f32 %f_acc, %f_x, %f_qv, %f_acc;".into());
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_p1_dot;", layout.threads));
        body.push("L_p1_dot_done:".into());
        emit_block_reduce_f32(&mut body, "%f_acc", "%f_acc", ReduceOp::Sum, layout.warps, 0, "dr_dt");
        body.push("mov.f32 %f_tmp, %f_acc;".into());
        if spec.scaled {
            body.push("mul.f32 %f_tmp, %f_tmp, %f_sc;".into());
        }
        body.push(format!("mad.lo.u32 %r_idx, %r_qi, {n}, %r_s; shl.b32 %r_soff, %r_idx, 2;"));
        body.push(format!("add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", layout.w_off));
        body.push("@%p_t0 st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push("add.u32 %r_qi, %r_qi, 1; bra L_p1_q;".into());
        body.push("L_p1_q_done: add.u32 %r_s, %r_s, 1; bra L_p1_s;".into());
        body.push("L_p1_s_done: bar.sync 0;".into());

        // Thread 0 computes softmax weights in SMEM.
        body.push("@!%p_t0 bra L_sm_done;".into());
        body.push("mov.u32 %r_qi, 0;".into());
        body.push("L_sm_q:".into());
        body.push(format!("setp.ge.u32 %p_q, %r_qi, {qn}; @%p_q bra L_sm_done;"));
        body.push("mov.f32 %f_max, 0fff800000; mov.u32 %r_s, 0;".into());
        body.push("L_sm_m:".into());
        body.push(format!("setp.ge.u32 %p_s, %r_s, {n}; @%p_s bra L_sm_m_done;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_qi, {n}, %r_s; shl.b32 %r_soff, %r_idx, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", layout.w_off));
        body.push("ld.shared.f32 %f_tmp, [%r_saddr]; max.f32 %f_max, %f_max, %f_tmp; add.u32 %r_s, %r_s, 1; bra L_sm_m;".into());
        body.push("L_sm_m_done: mov.f32 %f_sum, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push("L_sm_e:".into());
        body.push(format!("setp.ge.u32 %p_s, %r_s, {n}; @%p_s bra L_sm_e_done;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_qi, {n}, %r_s; shl.b32 %r_soff, %r_idx, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", layout.w_off));
        body.push("ld.shared.f32 %f_tmp, [%r_saddr]; sub.f32 %f_tmp, %f_tmp, %f_max; mul.f32 %f_tmp, %f_tmp, 0f3fb8aa3b; ex2.approx.ftz.f32 %f_tmp, %f_tmp; st.shared.f32 [%r_saddr], %f_tmp; add.f32 %f_sum, %f_sum, %f_tmp; add.u32 %r_s, %r_s, 1; bra L_sm_e;".into());
        body.push("L_sm_e_done: rcp.approx.ftz.f32 %f_sum, %f_sum; mov.u32 %r_s, 0;".into());
        body.push("L_sm_n:".into());
        body.push(format!("setp.ge.u32 %p_s, %r_s, {n}; @%p_s bra L_sm_n_done;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_qi, {n}, %r_s; shl.b32 %r_soff, %r_idx, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", layout.w_off));
        body.push("ld.shared.f32 %f_tmp, [%r_saddr]; mul.f32 %f_tmp, %f_tmp, %f_sum;".into());
        emit_round_to_io_f32(&mut body, "%f_tmp", spec.io_dtype);
        body.push("st.shared.f32 [%r_saddr], %f_tmp; add.u32 %r_s, %r_s, 1; bra L_sm_n;".into());
        body.push("L_sm_n_done: add.u32 %r_qi, %r_qi, 1; bra L_sm_q;".into());
        body.push("L_sm_done: bar.sync 0;".into());

        // Pass 2: weighted sum across `N` sources for each query `q`.
        body.push("mov.u32 %r_qi, 0;".into());
        body.push("L_p2_q:".into());
        body.push(format!("setp.ge.u32 %p_q, %r_qi, {qn}; @%p_q bra L_p2_done;"));
        body.push(format!("mul.wide.u32 %rd_row_off, %r_row, {qn}; cvt.u64.u32 %rd_off, %r_qi; add.u64 %rd_row_off, %rd_row_off, %rd_off; cvt.u64.u32 %rd_off, %r_cols; mul.lo.u64 %rd_row_off, %rd_row_off, %rd_off; mul.lo.u64 %rd_row_off, %rd_row_off, {io_bytes}; add.u64 %rd_row_off, %rd_out, %rd_row_off;"));
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_p2_c:".into());
        body.push("setp.ge.u32 %p_c, %r_col, %r_cols; @%p_c bra L_p2_c_done;".into());
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push("L_p2_s:".into());
        body.push(format!("setp.ge.u32 %p_s, %r_s, {n}; @%p_s bra L_p2_s_done;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_qi, {n}, %r_s; shl.b32 %r_soff, %r_idx, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", layout.w_off));
        body.push("ld.shared.f32 %f_wt, [%r_saddr];".into());
        emit_src_row_base(&mut body, "%r_s", "%rd_src_off", "p2s");
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {io_bytes}; add.u64 %rd_ptr, %rd_src_off, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_x", "%rd_ptr", spec.io_dtype);
        if spec.normalize_values {
            body.push(format!("shl.b32 %r_soff, %r_s, 2; add.u32 %r_idx, %r_smem_base, {}; add.u32 %r_idx, %r_idx, %r_soff; ld.shared.f32 %f_ir, [%r_idx];", layout.inv_off));
            body.push("mul.f32 %f_x, %f_x, %f_ir;".into());
            emit_round_to_io_f32(&mut body, "%f_x", spec.io_dtype);
        }
        body.push("fma.rn.f32 %f_acc, %f_wt, %f_x, %f_acc; add.u32 %r_s, %r_s, 1; bra L_p2_s;".into());
        body.push("L_p2_s_done:".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {io_bytes}; add.u64 %rd_ptr, %rd_row_off, %rd_off;"));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_p2_c;", layout.threads));
        body.push("L_p2_c_done: add.u32 %r_qi, %r_qi, 1; bra L_p2_q;".into());
        body.push("L_p2_done: bar.sync 0; add.u32 %r_row, %r_row, %r_stride; bra L_row_loop;".into());
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    finalize_planned_row_kernel(
        Emitter::RowNorm,
        facts,
        planned,
        kernel_name,
        Some("smem_dr".into()),
        reg_decls,
        body,
    )
}
