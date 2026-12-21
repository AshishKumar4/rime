//! Stage 4 MoE Ragged Grouped GEMM (`gmm`) & Split-K Weight-Gradient (`tgmm`) Direct PTX Emitters.
//!
//! Covers arbitrary ragged group sizes (`group_offsets[G + 1]`), optional zero-copy token
//! permutation (`gather_indices[M]`), split-K wave filling (`tgmm`), planar-snake L2 swizzle
//! (`grid_block_n = 1` on `GatheredSteps`), fused activations/bias/residual/SwiGLU epilogues,
//! and `FormalKernelAbi` v2 across ALL NVIDIA GPU families (`sm_80`..`sm_120a`).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, compute_ptx_blake3, dtype_bit, mma_dtype_mask, verify_ptx_header_matches_abi,
};
use crate::codegen::gemm::epilogue::{
    TileRowSource, emit_epilogue_elem_f32, emit_epilogue_load_f32, emit_epilogue_store_f32,
    emit_planar_snake_coords, emit_stage_rowmajor_tile_to_smem, epilogue_side_elem_bytes,
    resolve_gemm_ptx_version,
};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmHardwareFacts, GemmKernelKind, GemmLaunchPlan,
    GemmOutputDType, GemmPlanError, GemmPlanRequest, derive_gemm_plan,
};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxModule, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, audit_kernel_ir,
};
use crate::codegen::legalize::{IsaRequest, legalize_nvidia_request};
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::emit_gate_act_f32;
use crate::codegen::tma::BufferDType;

/// Complete Stage 4 MoE grouped GEMM (`gmm` or `tgmm`) specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedGemmSpec {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
}

fn grouped_output_mask(out: GemmOutputDType) -> u16 {
    match out {
        GemmOutputDType::F32 => dtype_bit(BufferDType::F32),
        GemmOutputDType::Bf16 => dtype_bit(BufferDType::Bf16),
        GemmOutputDType::F16 => dtype_bit(BufferDType::F16),
        GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8 => {
            dtype_bit(BufferDType::F8E4M3Fn) | dtype_bit(BufferDType::U8)
        }
        GemmOutputDType::NvFp4 => dtype_bit(BufferDType::U8),
    }
}

/// Emits ragged MoE forward / input-gradient grouped GEMM (`emit_grouped_gmm_ptx`):
/// `Y[t, n] = sum_k A[row_of(t), k] * W[g(t), n, k]` across `G` experts given `group_offsets[G+1]`,
/// optional zero-copy `gather_indices[M_total]` (`GatheredRows`), arbitrary ragged token counts,
/// and fused epilogues across `sm_80`..`sm_120a`.
pub fn emit_grouped_gmm_ptx(spec: GroupedGemmSpec) -> Result<GeneratedKernel, GemmPlanError> {
    let facts = GemmHardwareFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_grouped_gmm_ptx_with_facts(spec, facts)
}

/// Emits a Stage 4 MoE ragged grouped GEMM (`gmm`) kernel under explicit [`GemmHardwareFacts`].
pub fn emit_grouped_gmm_ptx_with_facts(
    spec: GroupedGemmSpec,
    facts: GemmHardwareFacts,
) -> Result<GeneratedKernel, GemmPlanError> {
    if !matches!(spec.req.kind, GemmKernelKind::GroupedGmm) || facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let plan: GemmLaunchPlan = derive_gemm_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_swiglu = matches!(req.epilogue, GemmEpilogue::SwigluPacked);

    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let smem_bytes = plan.smem_bytes;
    let threads_per_block = plan.threads_per_block;
    let active_ctas = plan.active_ctas;

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m,
        tile_n,
        tile_k,
        stages,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let mut isa_plan = legalize_nvidia_request(legalize_req).map_err(GemmPlanError::Legalize)?;
    isa_plan.ptx_version = resolve_gemm_ptx_version(
        spec.target_sm,
        isa_plan.ptx_version,
        req.dtype,
        req.output_dtype,
    );

    let kernel_name = format!(
        "rime_gmm_{}_{}_{}_{}{}_{}",
        req.dtype.ptx_elem(),
        req.output_dtype.tag(),
        req.epilogue.tag(),
        if has_gather { "gath" } else { "seq" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = grouped_output_mask(req.output_dtype);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_n = DimConstraint::EqArgDim { arg: 1, dim: 1 };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let out_n = if is_swiglu {
        DimConstraint::DivArgDim { arg: 1, dim: 1, div: 2 }
    } else {
        eq_n
    };

    // Args: `p_a [M_src, K]`, `p_w [G, N, K]`, `p_offsets [G + 1]`, optional `p_gather [M_out]`,
    // optional `p_bias [G, N]`, optional `p_residual [M_out, N_out]`, `p_out [M_out, N_out]`,
    // scalars `(p_groups, p_n, p_k)`.
    let mut params = vec![
        PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_offsets".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: [d_any, d_any, eq_k, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [DimConstraint::AddArgDim { arg: 1, dim: 0, add: 1 }, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];
    let mut allowed_aliases = Vec::new();

    if has_gather {
        params.push(PtxParam { name: "p_gather".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.epilogue.has_bias() {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    let out_m = if has_gather {
        DimConstraint::EqArgDim { arg: 3, dim: 0 }
    } else {
        DimConstraint::EqArgDim { arg: 0, dim: 0 }
    };
    if req.epilogue.has_residual() {
        params.push(PtxParam { name: "p_residual".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [out_m, out_n, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.accumulate {
        let acc_arg_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [out_m, out_n, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule {
            arg_index: acc_arg_idx,
            ret_index: 0,
            required: false,
        });
    }

    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [out_m, out_n, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_src".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_out".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: if has_gather { 3 } else { 0 }, dim: 0 },
    ]);

    let mut formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases,
        required_block: [threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::Fixed(active_ctas), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let m_atoms = (tile_m / 2) / 16; // 2
    let n_atoms = (tile_n / 2) / 8; // 4
    let n_acc_regs = m_atoms * n_atoms * 4; // 32
    let warp_m = tile_m / 2; // 32
    let warp_n = tile_n / 2; // 32
    let warp_m_bytes = warp_m * row_bytes;
    let warp_n_bytes = warp_n * row_bytes;

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 MoE ragged grouped GEMM (gmm) with optional zero-copy gather".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_a, [p_a];".into());
    body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    body.push("ld.param.u64 %rd_w, [p_w];".into());
    body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias_all, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias_all, %rd_bias_all;".into());
    }
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    if is_swiglu {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
    let k_shift = match req.dtype {
        MmaDType::Tf32 => 2u32,
        MmaDType::Bf16 | MmaDType::F16 => 1u32,
        _ => 0u32,
    };
    if req.dtype.is_block_scaled_fp4() {
        body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
    } else if k_shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {k_shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }
    body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_kbytes;".into()); // bytes per expert weight matrix
    body.push(format!("add.u32 %r_tn, %r_N, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.push(format!("mov.b32 %r_sfa, 0x{unit_sf:08X};"));
        body.push(format!("mov.b32 %r_sfb, 0x{unit_sf:08X};"));
    }

    // Precompute warp & lane `ldmatrix` offsets once.
    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    body.push("and.b32 %r_l0, %r_tid, 15;".into());
    body.push("and.b32 %r_l1, %r_tid, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {row_bytes}, %r_l1;"));
    body.push("and.b32 %r_l0, %r_tid, 7;".into());
    body.push("and.b32 %r_l1, %r_tid, 8;".into());
    body.push("shl.b32 %r_l1, %r_l1, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r_l0, {row_bytes}, %r_l1;"));

    // Persistent grouped scheduler: walk experts `g = 0..G`, claiming ragged tiles across `active_ctas`.
    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());

    body.push("L_GRP_LOOP:".into());
    body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
    body.push("@%p_gdone bra L_EXIT;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
    body.push("@%p_empty bra L_GRP_NEXT;".into());
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
    // Expert weight base `W[g]` (+ optional `bias[g]`).
    body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
    body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
    if req.epilogue.has_bias() {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }

    body.push("L_TILE_IN_GRP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_GRP_ADV;".into());
    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
    // Group tile coordinates `(mt, nt)` honoring planar-snake L2 band (`plan.grid_block_n`).
    emit_planar_snake_coords(
        &mut body,
        "%r_ltile",
        "%r_gtm",
        "%r_tn",
        plan.grid_block_n,
        "%r_mt",
        "%r_nt",
    );
    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
    let out_tile_n = if is_swiglu { tile_n / 2 } else { tile_n };
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_K_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_EPILOGUE;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));

    // Stage A `[tile_m, tile_k]` and expert weights W `[tile_n, tile_k]` via dual-path
    // aligned `cp.async.cg` / naturally aligned scalar fallback (handles arbitrary odd K!).
    let a_row_src = if has_gather {
        TileRowSource::Gathered {
            base_row: "%r_arow",
            row_lim: "%r_gend",
            gather_ptr: "%rd_gath",
            m_src: "%r_M_src",
        }
    } else {
        TileRowSource::Direct {
            base_row: "%r_arow",
            row_lim: "%r_gend",
        }
    };
    emit_stage_rowmajor_tile_to_smem(
        &mut body,
        req.dtype,
        tile_m,
        tile_k,
        threads_per_block,
        "%r_sbase",
        0,
        "%rd_a",
        "%r_kbytes",
        "%r_koff",
        a_row_src,
        false,
        "GA",
    );
    let b_row_src = if is_swiglu {
        TileRowSource::SwigluHalves {
            base_out_col: "%r_bcol",
            ldo: "%r_ldo",
            warp_n,
        }
    } else {
        TileRowSource::Direct {
            base_row: "%r_bcol",
            row_lim: "%r_N",
        }
    };
    emit_stage_rowmajor_tile_to_smem(
        &mut body,
        req.dtype,
        tile_n,
        tile_k,
        threads_per_block,
        "%r_sbase",
        a_bytes,
        "%rd_wg",
        "%r_kbytes",
        "%r_koff",
        b_row_src,
        false,
        "GB",
    );
    body.push("cp.async.commit_group;".into());
    body.push("cp.async.wait_group 0;".into());
    body.push("bar.sync 0;".into());

    for ks in 0..k_subtiles {
        let sub_off = ks * k_sub_stride_bytes;
        for mi in 0..m_atoms {
            let a_off = mi * 16 * row_bytes + sub_off;
            body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_off};"));
            }
            body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
            body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
            for ni in 0..n_atoms {
                let b_off = a_bytes + ni * 8 * row_bytes + sub_off;
                body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                body.push(format!("add.u32 %r_baddr, %r_baddr, {b_off};"));
                body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                let fb = (mi * n_atoms + ni) * 4;
                let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                body.push(req.dtype.mma_sync_instruction(
                    &d_reg,
                    "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                    "{%r_fb0,%r_fb1}",
                    &d_reg,
                    "%r_sfa",
                    "%r_sfb",
                ));
            }
        }
    }
    body.push("bar.sync 0;".into());
    body.push("xor.b32 %r_stage, %r_stage, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_K_LOOP;".into());

    // Ragged-bounded epilogue (`row < g_end && col < ldo`).
    body.push("L_EPILOGUE:".into());
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    let warp_out_n = if is_swiglu { warp_n / 2 } else { warp_n };
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_out_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_bcol, %r_cbase;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let eff_atoms = if is_swiglu { n_atoms / 2 } else { n_atoms };
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_gend;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_gend;".into());
        for ni in 0..eff_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            if is_swiglu {
                let ub = (mi * n_atoms + ni + eff_atoms) * 4;
                for (rreg, rok, gi, ui, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", fb, ub, ni * 8, format!("L_GSW0_{mi}_{ni}")),
                    ("%r_gr0", "%p_r0_ok", fb + 1, ub + 1, ni * 8 + 1, format!("L_GSW1_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 2, ub + 2, ni * 8, format!("L_GSW2_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 3, ub + 3, ni * 8 + 1, format!("L_GSW3_{mi}_{ni}")),
                ] {
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_gate_act_f32(&mut body, &format!("%f{gi}"), "%f_ep_tmp", None, GateActivation::Silu, req.accurate);
                    body.push(format!("mul.f32 %f_ep_tmp, %f_ep_tmp, %f{ui};"));
                    emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            } else {
                for (rreg, rok, ri, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_GE0_{mi}_{ni}")),
                    ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_GE1_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_GE2_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_GE3_{mi}_{ni}")),
                ] {
                    let reg = format!("%f{ri}");
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_epilogue_elem_f32(
                        &mut body,
                        &reg,
                        req.epilogue,
                        req.output_dtype,
                        req.accurate,
                        bias_ptr,
                        res_ptr,
                        acc_in_ptr,
                        rreg,
                        "%r_gcol",
                        "%r_ldo",
                    );
                    emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            }
        }
    }
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
    body.push("bra L_TILE_IN_GRP;".into());

    body.push("L_GRP_ADV:".into());
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push("L_GRP_NEXT:".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_GRP_LOOP;".into());

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_gdone", "%p_empty", "%p_tdone", "%p_kdone", "%p_v", "%p_r_in", "%p_k_in",
                "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store", "%p_sig_zero", "%p_ps0",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb",
                "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_tn",
                "%r_kt", "%r_tid", "%r_cx", "%r_smem", "%r_t16", "%r_w", "%r_wmi", "%r_wni",
                "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb", "%r_g", "%r_gtile_base",
                "%r_gtile_end", "%r_my_tile", "%r_stage", "%r_gstart", "%r_gend", "%r_glen",
                "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt", "%r_nt", "%r_arow", "%r_bcol",
                "%r_kidx", "%r_sbase", "%r_koff", "%r_off", "%r_lr", "%r_lc", "%r_src_row",
                "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr", "%r_ln", "%r_grp", "%r_pr",
                "%r_rbase", "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol", "%r_cvt",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_a", "%rd_w", "%rd_wg", "%rd_off", "%rd_gath", "%rd_bias_all", "%rd_bias",
                "%rd_res", "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_w_stride", "%rd_ep_off",
                "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(PtxType::F32, &["%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig"]),
    ];

    let kernel = PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body,
    };
    audit_kernel_ir(&kernel).map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module.emit_text().map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    Ok(GeneratedKernel {
        plan: isa_plan,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block,
        uses_tma: false,
        formal_abi,
        module,
        ptx_text,
    })
}

/// Emits MoE weight-gradient grouped GEMM (`emit_grouped_tgmm_ptx`):
/// `dW[split, g, n, k] = sum_{t in split(group g)} dY[t, n] * X[row_of(t), k]`
/// with optional zero-copy `gather_indices` (`GatheredSteps`), hardware-derived split-K
/// (`plan.splits`), and `grid_block_n = 1` column-major band walk across `sm_80`..`sm_120a`.
pub fn emit_grouped_tgmm_ptx(spec: GroupedGemmSpec) -> Result<GeneratedKernel, GemmPlanError> {
    let facts = GemmHardwareFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_grouped_tgmm_ptx_with_facts(spec, facts)
}

/// Emits a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel under explicit
/// [`GemmHardwareFacts`].
pub fn emit_grouped_tgmm_ptx_with_facts(
    spec: GroupedGemmSpec,
    facts: GemmHardwareFacts,
) -> Result<GeneratedKernel, GemmPlanError> {
    if !matches!(spec.req.kind, GemmKernelKind::GroupedTgmm) || facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let plan: GemmLaunchPlan = derive_gemm_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredSteps);
    let splits = plan.splits.max(1);

    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let smem_bytes = plan.smem_bytes;
    let threads_per_block = plan.threads_per_block;
    let active_ctas = plan.active_ctas;

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m,
        tile_n,
        tile_k,
        stages,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let mut isa_plan = legalize_nvidia_request(legalize_req).map_err(GemmPlanError::Legalize)?;
    isa_plan.ptx_version = resolve_gemm_ptx_version(
        spec.target_sm,
        isa_plan.ptx_version,
        req.dtype,
        req.output_dtype,
    );

    let kernel_name = format!(
        "rime_tgmm_{}_{}_sp{}_{}{}_{}",
        req.dtype.ptx_elem(),
        req.output_dtype.tag(),
        splits,
        if has_gather { "gath" } else { "seq" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = grouped_output_mask(req.output_dtype);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_dy_n = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_x_k = DimConstraint::EqArgDim { arg: 1, dim: 1 };

    // Args: `p_dy [M_tok, N]`, `p_x [M_src, K]` (`M_src == M_tok` when ungathered), `p_offsets [G + 1]`,
    // optional `p_gather [M_tok]`, optional `p_acc_in [G, N, K]` (when `accumulate=true`),
    // `p_dw [splits * G, N, K]`, scalars `(p_groups = G, p_n = N, p_k = K, p_m_tok, p_m_src)`.
    let x_rows_dim = if has_gather {
        d_any
    } else {
        DimConstraint::EqArgDim { arg: 0, dim: 0 }
    };
    let mut params = vec![
        PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_offsets".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [x_rows_dim, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::AtLeast(2), d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];
    let mut allowed_aliases = Vec::new();
    if has_gather {
        params.push(PtxParam { name: "p_gather".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.accumulate {
        let acc_arg_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(3),
            dims: [
                DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 },
                eq_dy_n,
                eq_x_k,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        if splits == 1 {
            allowed_aliases.push(AliasRule {
                arg_index: acc_arg_idx,
                ret_index: 0,
                required: false,
            });
        }
    }

    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(3),
        dims: [
            DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: splits as u16 },
            eq_dy_n,
            eq_x_k,
            d_any,
        ],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_tok".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_src".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::SubArgDim { arg: 2, dim: 0, sub: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
    ]);

    let mut formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases,
        required_block: [threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::Fixed(active_ctas), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let elem_bytes = match req.dtype {
        MmaDType::Tf32 => 4u32,
        MmaDType::Bf16 | MmaDType::F16 => 2u32,
        _ => 1u32,
    };
    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let m_atoms = (tile_m / 2) / 16;
    let n_atoms = (tile_n / 2) / 8;
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m = tile_m / 2;
    let warp_n = tile_n / 2;
    let warp_m_bytes = warp_m * row_bytes;
    let warp_n_bytes = warp_n * row_bytes;
    let a_elems = tile_m * tile_k;
    let b_elems = tile_n * tile_k;

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 MoE split-K grouped weight gradient (tgmm) with optional gather".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_dy, [p_dy];".into());
    body.push("cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    body.push("ld.param.u64 %rd_x, [p_x];".into());
    body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());

    let out_eb = req.output_dtype.element_bytes();
    body.push("mul.wide.u32 %rd_dw_stride, %r_N, %r_K;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_dw_stride, %rd_dw_stride, {out_eb};"));
    }
    body.push(format!("add.u32 %r_tm, %r_N, {};", tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {tile_m};"));
    body.push(format!("add.u32 %r_tn, %r_K, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push("mul.lo.u32 %r_tiles_per_g, %r_tm, %r_tn;".into());
    body.push(format!("mul.lo.u32 %r_tiles_per_sg, %r_tiles_per_g, {splits};"));
    body.push("mul.lo.u32 %r_total_tiles, %r_tiles_per_sg, %r_G;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.push(format!("mov.b32 %r_sfa, 0x{unit_sf:08X};"));
        body.push(format!("mov.b32 %r_sfb, 0x{unit_sf:08X};"));
    }

    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    body.push("and.b32 %r_l0, %r_tid, 15;".into());
    body.push("and.b32 %r_l1, %r_tid, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {row_bytes}, %r_l1;"));
    body.push("and.b32 %r_l0, %r_tid, 7;".into());
    body.push("and.b32 %r_l1, %r_tid, 8;".into());
    body.push("shl.b32 %r_l1, %r_l1, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r_l0, {row_bytes}, %r_l1;"));

    // Persistent wave over `(group, split, k_col_tile, n_row_tile)` (column-major `band = 1`!).
    body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("L_TILE_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_EXIT;".into());

    body.push("div.u32 %r_g, %r_tile_idx, %r_tiles_per_sg;".into());
    body.push("rem.u32 %r_rem0, %r_tile_idx, %r_tiles_per_sg;".into());
    body.push("div.u32 %r_sp, %r_rem0, %r_tiles_per_g;".into());
    body.push("rem.u32 %r_rem1, %r_rem0, %r_tiles_per_g;".into());
    // Band-1 column-major walk (`nt` outer, `mt` inner) matching measured H100 `tgmm` win!
    body.push("div.u32 %r_nt, %r_rem1, %r_tm;".into());
    body.push("rem.u32 %r_mt, %r_rem1, %r_tm;".into());
    body.push(format!("mul.lo.u32 %r_nbase, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_kbase, %r_nt, {tile_n};"));

    // Read group token range `[gstart, gend)` and slice across `splits`.
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_k_in, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_k_in;".into());
    body.push("setp.ge.u32 %p_k_in, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_k_in;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_tok;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_tok;".into());
    body.push("max.u32 %r_gend, %r_gend, %r_gstart;".into());
    body.push("mov.u32 %r_sstart, %r_gstart;".into());
    body.push("mov.u32 %r_send, %r_gend;".into());
    if splits > 1 {
        body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
        body.push(format!("add.u32 %r_sp_sz, %r_glen, {};", splits - 1));
        body.push(format!("div.u32 %r_sp_sz, %r_sp_sz, {splits};"));
        body.push("mad.lo.u32 %r_sstart, %r_sp, %r_sp_sz, %r_gstart;".into());
        body.push("add.u32 %r_send, %r_sstart, %r_sp_sz;".into());
        body.push("min.u32 %r_sstart, %r_sstart, %r_gend;".into());
        body.push("min.u32 %r_send, %r_send, %r_gend;".into());
    }

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }

    // Transpose-load `dY^T[nbase..nbase+tile_m, t..t+tile_k]` and `X^T[kbase..kbase+tile_n, t..t+tile_k]`
    // into SMEM (`row_bytes` per row -> directly consumable by `ldmatrix` + `mma.sync`!).
    body.push("mov.u32 %r_t, %r_sstart;".into());
    body.push("L_T_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
    body.push("@%p_kdone bra L_EPILOGUE;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));

    // Cooperative transpose-fill of A (`dY^T`, `tile_m × tile_k`) and B (`X^T`, `tile_n × tile_k`).
    for (total_el, base_c_reg, lim_c_reg, gptr, s_off, use_gath, pfx) in [
        (a_elems, "%r_nbase", "%r_N", "%rd_dy", 0u32, false, "DY"),
        (b_elems, "%r_kbase", "%r_K", "%rd_x", a_bytes, has_gather, "X"),
    ] {
        body.push("mov.u32 %r_el, %r_tid;".into());
        body.push(format!("L_LD_{pfx}:"));
        body.push(format!("setp.ge.u32 %p_v, %r_el, {total_el};"));
        body.push(format!("@%p_v bra L_LDE_{pfx};"));
        body.push(format!("div.u32 %r_lr, %r_el, {tile_k};")); // output row (`n` or `k`)
        body.push(format!("rem.u32 %r_lt, %r_el, {tile_k};")); // token offset in tile
        body.push(format!("add.u32 %r_gc, {base_c_reg}, %r_lr;"));
        body.push("add.u32 %r_gt, %r_t, %r_lt;".into());
        body.push(format!("setp.lt.u32 %p_r_in, %r_gc, {lim_c_reg};"));
        body.push("setp.lt.u32 %p_k_in, %r_gt, %r_send;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("mov.u32 %r_val, 0;".into());
        body.push("mov.u16 %uh0, 0;".into());
        body.push(format!("@!%p_r_in bra L_ST_{pfx};"));
        if use_gath {
            body.push("mul.wide.u32 %rd_ep_off, %r_gt, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
            body.push("ld.global.u32 %r_gt, [%rd_ep_ptr];".into());
            body.push("setp.lt.u32 %p_k_in, %r_gt, 0x80000000;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push("setp.lt.u32 %p_k_in, %r_gt, %r_M_src;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push(format!("@!%p_r_in bra L_ST_{pfx};"));
        }
        body.push(format!("mul.wide.u32 %rd_ep_off, %r_gt, {lim_c_reg};"));
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_gc;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        if elem_bytes > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {elem_bytes};"));
        }
        body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
        match elem_bytes {
            4 => body.push("ld.global.u32 %r_val, [%rd_ep_ptr];".into()),
            2 => body.push("ld.global.u16 %uh0, [%rd_ep_ptr];".into()),
            _ => body.push("ld.global.u8 %r_val, [%rd_ep_ptr];".into()),
        }
        body.push(format!("L_ST_{pfx}:"));
        body.push(format!("mul.lo.u32 %r_soff, %r_el, {elem_bytes};"));
        body.push(format!("add.u32 %r_dst, %r_sbase, {s_off};"));
        body.push("add.u32 %r_dst, %r_dst, %r_soff;".into());
        match elem_bytes {
            4 => body.push("st.shared.u32 [%r_dst], %r_val;".into()),
            2 => {
                body.push("selp.u16 %uh0, %uh0, 0, %p_r_in;".into());
                body.push("st.shared.u16 [%r_dst], %uh0;".into());
            }
            _ => body.push("st.shared.u8 [%r_dst], %r_val;".into()),
        }
        body.push(format!("add.u32 %r_el, %r_el, {threads_per_block};"));
        body.push(format!("bra L_LD_{pfx};"));
        body.push(format!("L_LDE_{pfx}:"));
    }
    body.push("bar.sync 0;".into());

    for ks in 0..k_subtiles {
        let sub_off = ks * k_sub_stride_bytes;
        for mi in 0..m_atoms {
            let a_off = mi * 16 * row_bytes + sub_off;
            body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_off};"));
            }
            body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
            body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
            for ni in 0..n_atoms {
                let b_off = a_bytes + ni * 8 * row_bytes + sub_off;
                body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                body.push(format!("add.u32 %r_baddr, %r_baddr, {b_off};"));
                body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                let fb = (mi * n_atoms + ni) * 4;
                let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                body.push(req.dtype.mma_sync_instruction(
                    &d_reg,
                    "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                    "{%r_fb0,%r_fb1}",
                    &d_reg,
                    "%r_sfa",
                    "%r_sfb",
                ));
            }
        }
    }
    body.push("bar.sync 0;".into());
    body.push("xor.b32 %r_stage, %r_stage, 1;".into());
    body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
    body.push("bra L_T_LOOP;".into());

    // Store partial `dW[sp * G + g, n, k]` with bounds checks `n < N && k < K`.
    // When `accumulate=true`, add `p_acc_in[g, n, k]` ONLY on slice `sp == 0` so the final sum
    // across all `splits` applies the initial accumulator exactly once per logical `(g, n, k)`.
    body.push("L_EPILOGUE:".into());
    body.push("mad.lo.u32 %r_slot, %r_sp, %r_G, %r_g;".into());
    body.push("cvt.u64.u32 %rd_ep_off, %r_slot;".into());
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
    body.push("add.u64 %rd_dw_g, %rd_dw, %rd_ep_off;".into());
    if req.accumulate {
        body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
        body.push("add.u64 %rd_acc_g, %rd_acc_in, %rd_ep_off;".into());
        body.push("setp.eq.u32 %p_sp0, %r_sp, 0;".into());
    }
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_nbase, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_kbase, %r_cbase;".into());
    let side_eb = epilogue_side_elem_bytes(req.output_dtype);
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_N;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_N;".into());
        for ni in 0..n_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            for (rreg, rok, ri, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_TE0_{mi}_{ni}")),
                ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_TE1_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_TE2_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_TE3_{mi}_{ni}")),
            ] {
                let reg = format!("%f{ri}");
                body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    None,
                    None,
                    if req.accumulate && splits == 1 { Some("%rd_acc_g") } else { None },
                    rreg,
                    "%r_gcol",
                    "%r_K",
                );
                if req.accumulate && splits > 1 {
                    body.push(format!("@!%p_sp0 bra {tag}_NA;"));
                    body.push(format!("mul.wide.u32 %rd_ep_off, {rreg}, %r_K;"));
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    if side_eb > 1 {
                        body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {side_eb};"));
                    }
                    body.push("add.u64 %rd_ep_ptr, %rd_acc_g, %rd_ep_off;".into());
                    emit_epilogue_load_f32(&mut body, "%f_ep_tmp", "%rd_ep_ptr", req.output_dtype);
                    body.push(format!("add.f32 {reg}, {reg}, %f_ep_tmp;"));
                    body.push(format!("{tag}_NA:"));
                }
                emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_dw_g", rreg, "%r_gcol", "%r_K");
                body.push(format!("{tag}:"));
            }
        }
    }

    body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {active_ctas};"));
    body.push("bra L_TILE_LOOP;".into());

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_tdone", "%p_kdone", "%p_v", "%p_r_in", "%p_k_in", "%p_r0_ok", "%p_r1_ok",
                "%p_col_ok", "%p_store", "%p_sig_zero", "%p_sp0",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb",
                "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_tok", "%r_M_src", "%r_tm", "%r_tn", "%r_tiles_per_g",
                "%r_tiles_per_sg", "%r_total_tiles", "%r_tid", "%r_cx", "%r_smem", "%r_w",
                "%r_wmi", "%r_wni", "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb",
                "%r_tile_idx", "%r_stage", "%r_g", "%r_rem0", "%r_sp", "%r_rem1", "%r_mt",
                "%r_nt", "%r_nbase", "%r_kbase", "%r_gstart", "%r_gend", "%r_glen", "%r_sp_sz",
                "%r_sstart", "%r_send", "%r_t", "%r_sbase", "%r_el", "%r_lr", "%r_lt", "%r_gc",
                "%r_gt", "%r_val", "%r_soff", "%r_dst", "%r_aaddr", "%r_baddr", "%r_slot",
                "%r_ln", "%r_grp", "%r_pr", "%r_rbase", "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol",
                "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_dy", "%rd_x", "%rd_off", "%rd_gath", "%rd_acc_in", "%rd_acc_g", "%rd_dw",
                "%rd_dw_g", "%rd_dw_stride", "%rd_smem", "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(PtxType::F32, &["%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig"]),
    ];

    let kernel = PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body,
    };
    audit_kernel_ir(&kernel).map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module.emit_text().map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    Ok(GeneratedKernel {
        plan: isa_plan,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block,
        uses_tma: false,
        formal_abi,
        module,
        ptx_text,
    })
}
