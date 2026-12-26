//! Stage 5.4 Specialized GEMM Emitters (`#![forbid(unsafe_code)]`):
//! - **SYRK (`emit_syrk_ptx`)**: symmetric `C[M, M] = A[M, K] @ A[M, K]^T` (+ optional `accumulate`)
//!   with single-TMA operand reuse and upper-triangle tile skipping (`nt < mt` retires immediately,
//!   mirroring upper-triangle outputs into the lower triangle for ~2× FLOP/HBM speedup on Muon).
//! - **Chained / Beside QKV GEMM (`emit_chained_gemm_ptx`)**: single-TMA shared-`X` contraction
//!   against `P ∈ {2, 3}` separate weights `W_0[N_0, K]..W_{P-1}[N_{P-1}, K]` (`N_0 >= N_p`) into
//!   separate outputs `Y_0..Y_{P-1}` (+ optional per-output bias), halving/thirding activation HBM traffic.
//! - **3D Batched GEMM (`emit_batched_gemm_ptx`)**: `Y[B, M, N] = A[B, M, K] @ B_w[B, N, K]^T`
//!   with native 3D TMA (`grid.z = B`) on Blackwell/Hopper/SM120 and `cp.async`/scalar on Ampere/Ada.
//!
//! Every emitter derives its tile, stage, swizzle, and TMEM budgets through `derive_gemm_plan`,
//! legalizes through `legalize_gemm_isa_request`, passes `audit_kernel_ir`, and binds `FormalKernelAbi`.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::prefetch::{
    Copies, SplitBarriers, StepRing, emit_producer, emit_shared_ring, emit_split_ring,
    insert_tmem_free, one_tile, with_ring_registers,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    PlannedGemmKernel, TileRowSource, emit_epilogue_elem_f32, emit_epilogue_load_f32,
    emit_epilogue_store_f32, StageLayout, emit_stage_rowmajor_tile_to_smem, epilogue_side_elem_bytes,
    format_hopper_wgmma_ss_inst, legalize_gemm_isa_request,
};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan,
    GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmScaleMode, derive_gemm_plan,
    gemm_stage_trailer_bytes, next_tmem_pow2, raw_operand_bytes, RawOperand,
};
use crate::codegen::gemm::ring::{WsRing, emit_coalesced_row_stores};
use crate::codegen::sync_check::Ring;
use crate::codegen::gemm::staging::{Staging, stage_atom_bytes, stage_lbo_sbo};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, checked_align_up,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_idesc,
    encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets,
};
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::tma::{BufferDType, emit_tma_swizzle, tma_atom_bytes, tma_atom_subtile_offset};

fn spec_output_mask(out: GemmOutputDType) -> u16 {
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

fn k_shift_for(dtype: MmaDType) -> u32 {
    match dtype {
        MmaDType::Tf32 => 2,
        MmaDType::Bf16 | MmaDType::F16 => 1,
        _ => 0,
    }
}

fn tma_k_align_for(dtype: MmaDType) -> u32 {
    match dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        _ => 16,
    }
}

/// Emits 2D TMA swizzle-atom loads from ONE tensor map `tmap_reg` into `[a_base_reg]` (`rows` rows
/// at `row_reg`) when `rank == 2`, or 3D TMA at `{k_reg, row_reg, b_reg}` when `rank == 3`.
#[allow(clippy::too_many_arguments)]
fn emit_single_tma_atoms(
    body: &mut Vec<String>,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_k: u32,
    rows: u32,
    tmap_reg: &str,
    dst_base_reg: &str,
    dst_extra_off: u32,
    k_reg: &str,
    row_reg: &str,
    batch_reg: Option<&str>,
    bar_reg: &str,
) {
    let k_row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, tile_k);
    let num_atoms = k_row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let atom_elems = tile_k / num_atoms.max(1);
    let atom_tile_bytes = rows * atom_bytes;
    body.push(format!("mov.u32 %r_kcur, {k_reg};"));
    for atom in 0..num_atoms {
        if atom > 0 {
            body.push(format!("add.u32 %r_kcur, %r_kcur, {atom_elems};"));
        }
        let off = dst_extra_off + atom * atom_tile_bytes;
        let dst = if off == 0 {
            format!("[{dst_base_reg}]")
        } else {
            format!("[{dst_base_reg} + {off}]")
        };
        if let Some(breg) = batch_reg {
            body.push(format!(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst}, [{tmap_reg}, {{%r_kcur, {row_reg}, {breg}}}], [{bar_reg}];"
            ));
        } else {
            body.push(format!(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst}, [{tmap_reg}, {{%r_kcur, {row_reg}}}], [{bar_reg}];"
            ));
        }
    }
}

/// Emits one symmetric store for SYRK (`C[row, col]` and, when `mirror`, `C[col, row]`) with
/// optional initial-accumulator addition.
#[allow(clippy::too_many_arguments)]
fn emit_syrk_store_pair(
    body: &mut Vec<String>,
    val_reg: &str,
    row_reg: &str,
    col_reg: &str,
    out_dtype: GemmOutputDType,
    accumulate: bool,
    tag: &str,
) {
    let side_eb = epilogue_side_elem_bytes(out_dtype);
    // Upper/diagonal store: `C[row, col]` (valid whenever `row <= col` on diag or any `nt > mt`).
    body.push(format!("mov.f32 %f_sv, {val_reg};"));
    if accumulate {
        body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, %r_M;"));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        if side_eb > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {side_eb};"));
        }
        body.push("add.u64 %rd_ep_ptr, %rd_acc_in, %rd_ep_off;".into());
        emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", out_dtype);
        body.push("add.f32 %f_sv, %f_sv, %f_ep_tmp;".into());
    }
    emit_epilogue_store_f32(body, "%f_sv", out_dtype, "%rd_out", row_reg, col_reg, "%r_M");

    // Mirror lower store: `C[col, row]` strictly when `row < col` (avoids diagonal double-write).
    body.push(format!("setp.lt.u32 %p_mir, {row_reg}, {col_reg};"));
    body.push(format!("@!%p_mir bra {tag}_NM;"));
    body.push(format!("mov.f32 %f_sv, {val_reg};"));
    if accumulate {
        body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, %r_M;"));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {row_reg};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        if side_eb > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {side_eb};"));
        }
        body.push("add.u64 %rd_ep_ptr, %rd_acc_in, %rd_ep_off;".into());
        emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", out_dtype);
        body.push("add.f32 %f_sv, %f_sv, %f_ep_tmp;".into());
    }
    emit_epilogue_store_f32(body, "%f_sv", out_dtype, "%rd_out", col_reg, row_reg, "%r_M");
    body.push(format!("{tag}_NM:"));
}

// =================================================================================================
// 1. SYRK: Symmetric `C[M, M] = A[M, K] @ A[M, K]^T` (+ optional `accumulate`)
// =================================================================================================

/// Complete specification for Stage 5.4 symmetric rank-K update (`rime.syrk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyrkSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    pub m: u32,
    pub k: u32,
    pub accumulate: bool,
    pub uses_pdl: bool,
    pub requested_tile: u32,
}

/// Emits symmetric `C[M, M] = A[M, K] @ A[M, K]^T` (`rime.syrk`) across `sm_80`..`sm_120a`.
pub fn emit_syrk_ptx(spec: SyrkSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_syrk_ptx_with_facts(spec, facts)
}

/// Plans symmetric `C[M, M] = A[M, K] @ A[M, K]^T` under explicit [`NvidiaTargetFacts`] without
/// emitting PTX or running `audit_protocol`.
pub fn plan_syrk_with_facts(
    spec: SyrkSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    if facts.target_sm != spec.target_sm
        || spec.dtype.is_block_scaled_fp4()
        || !matches!(
            spec.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let tile_req = if spec.requested_tile > 0 {
        spec.requested_tile
    } else if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && spec.m >= 128 {
        128
    } else {
        64
    };
    let req = GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype: spec.dtype,
        output_dtype: spec.output_dtype,
        epilogue: GemmEpilogue::Plain,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: spec.m,
        n: spec.m,
        k: spec.k,
        groups: 1,
        accumulate: spec.accumulate,
        tiled_scales: false,
        persistent: false,
        uses_pdl: spec.uses_pdl,
        uses_clc: false,
        accurate: false,
        requested_tile_m: tile_req,
        requested_tile_n: tile_req,
        requested_tile_k: 0,
        requested_stages: 0,
        requested_splits: 0,
    };
    let mut plan = one_tile(derive_gemm_plan(req, facts)?);
    // SYRK uses scalar global stores rather than Hopper's dense TMA output staging buffer.
    plan.smem_bytes = plan.stage_stride_bytes * plan.stages + gemm_stage_trailer_bytes(plan.stages);
    if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        plan.threads_per_block = 128;
    }
    if plan.tile_m != plan.tile_n || plan.uses_cta_group_2 {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let tile = plan.tile_m;
    let tile_k = plan.tile_k;
    let exec_family = plan.exec_family();
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_syrk_{}_{}{}{}_{}x{}_{}",
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        if spec.accumulate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        tile,
        tile_k,
        arch,
    );

    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let k_rule = if plan.uses_tma {
        DimConstraint::LogicalMultipleOf(tma_k_align_for(spec.dtype))
    } else {
        d_any
    };

    let mut params = Vec::with_capacity(6);
    let mut param_roles = Vec::with_capacity(6);
    let mut scalar_rules = Vec::with_capacity(6);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    if plan.uses_tma {
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, tile, tile_k, spec.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
    }
    scalar_rules.push(ScalarParamRule::Any);

    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(2),
        dims: [d_any, k_rule, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    if spec.accumulate {
        let acc_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_m, eq_m, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule { arg_index: acc_idx, ret_index: 0, required: false });
    }
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [eq_m, eq_m, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.extend([
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [plan.threads_per_block, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: tile, mul: 1 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: tile, mul: 1 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations,
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family,
        b_kn_swz: None,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits symmetric `C[M, M] = A[M, K] @ A[M, K]^T` under explicit [`NvidiaTargetFacts`].
pub fn emit_syrk_ptx_with_facts(
    spec: SyrkSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_syrk_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let kernel = match planned.exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_syrk_blackwell(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            build_syrk_hopper(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            build_syrk_mma_sync(spec, plan, planned.kernel_name, planned.params)
        }
    };
    certify_kernel(
        Emitter::Syrk,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

fn build_syrk_blackwell(
    spec: SyrkSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let tile = plan.tile_m;
    let tile_k = plan.tile_k;
    let a_bytes = spec.dtype.checked_tile_bytes(tile * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes * 2;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let tma_bars = stage_stride * stages;
    let mma_bars = tma_bars + stages * 8;
    let tmem_addr_off = mma_bars + stages * 8;
    let idesc = encode_tcgen05_idesc(spec.dtype, tile, tile);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(tile), desc(tile));
    let k_unit = spec.dtype.tcgen05_k();
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(spec.dtype, plan.swizzle, tile_k);
    let staging = Staging::of_tile(
        spec.dtype,
        plan,
        2 * a_bytes,
        &[("%r_arow", "%r_M", tile, 0), ("%r_bcol", "%r_M", tile, a_bytes)],
    );

    let tc_kind = spec.dtype.tcgen05_kind();

    let mut body = Vec::with_capacity(280);
    let mut drained = 0;
    body.push("// Stage 5.4 Blackwell tcgen05 symmetric SYRK (single TMA + upper-triangle skip)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("setp.lt.u32 %p_lower, %r_nt, %r_mt;".into());
    body.push("@%p_lower bra L_EXIT;".into());

    staging.emit_operand(&mut body, 0, "a");
    if !staging.is_empty() {
        staging.emit_operand(&mut body, 1, "a");
    }
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    staging.emit_setup(&mut body);
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_tma_bars, %r_smem, {tma_bars};"));
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {tmem_addr_off};"));
    body.push(format!("add.u32 %r_done, %r_smem, {};", tmem_addr_off + 8));
    staging.emit_bars(&mut body, "%r_smem", tmem_addr_off + 16);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());

    body.push("@!%p_w0 bra L_ALLOC_DONE;".into());
    body.push(format!(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
    body.push("L_ALLOC_DONE:".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], {loaded};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {off}], 1;"));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("mbarrier.init.shared::cta.b64 [%r_done], 1;".into());
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    body.push("bar.sync 0;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());

    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile};"));
    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let bars =
        SplitBarriers { loaded: "%r_tma_bars", freed: "%r_mma_bars", done: "%r_done", pair: None };
    let load = |body: &mut Vec<String>, step: &str, _: &str| {
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile,
            "%rd_tmap_a", "%r_sbase", 0, "%r_kcoord", "%r_arow", None, "%r_tma_bar",
        );
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile,
            "%rd_tmap_a", "%r_sbase", a_bytes, "%r_kcoord", "%r_bcol", None, "%r_tma_bar",
        );
    };
    let product = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let a_off = tma_atom_subtile_offset(tile, atom_bytes, k_sub_stride_bytes, ks);
            let b_off = a_bytes + a_off;
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            body.push(format!(
                "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem_base], %rd_da, %rd_db, %r_idesc, %p_acc;"
            ));
        }
    };
    emit_split_ring(&mut body, ring, bars, &staging, &load, &product);

    body.push("L_EPILOGUE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tcgen05_local_row_map(&mut body, tile, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_M;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem_base, %r_wbase;".into());
    let chunks_16 = tile / 16;
    for cc in 0..chunks_16 {
        let off = cc * 16;
        body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
        body.push("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        drained = body.len();
        for c in 0..16u32 {
            let reg = format!("%f{c}");
            body.push(format!("add.u32 %r_gcol, %r_bcol, {};", off + c));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_M;".into());
            body.push("setp.le.u32 %p_up, %r_grow, %r_gcol;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push("and.pred %p_store, %p_store, %p_up;".into());
            body.push(format!("@!%p_store bra L_SY_{cc}_{c};"));
            emit_syrk_store_pair(
                &mut body, &reg, "%r_grow", "%r_gcol", spec.output_dtype, spec.accumulate,
                &format!("L_SY_{cc}_{c}"),
            );
            body.push(format!("L_SY_{cc}_{c}:"));
        }
    }

    insert_tmem_free(&mut body, drained, ("%r_tmem_base", plan.tmem_columns), 1, "%p_w0");
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(with_ring_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_lower", "%p_w0", "%p_t0", "%p_kdone", "%p_wait", "%p_acc", "%p_wrap",
                    "%p_row_ok", "%p_m_ok", "%p_col_ok", "%p_up", "%p_store", "%p_mir",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(PtxType::B32, &["%r_idesc", "%r_tmem_base", "%b_qf16x2"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_nt", "%r_mt", "%r_M", "%r_K", "%r_kt", "%r_tid", "%r_warp", "%r_smem",
                    "%r_tma_bars", "%r_mma_bars", "%r_taddr", "%r_arow", "%r_bcol",
                    "%r_stage", "%r_par", "%r_kidx", "%r_sbase", "%r_boff", "%r_tma_bar",
                    "%r_mma_bar", "%r_kcoord", "%r_kcur", "%r_da", "%r_db", "%r_lrow",
                    "%r_grow", "%r_tmp", "%r_wbase", "%r_tcol", "%r_gcol", "%r_cvt",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::named(
                PtxType::U64,
                &["%rd_tmap_a", "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_ep_off", "%rd_ep_ptr"],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", 16),
            PtxRegDecl::named(PtxType::F32, &["%f_sv", "%f_ep_tmp"]),
        ])),
        body: body.into(),
    }
}

fn build_syrk_hopper(
    spec: SyrkSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let tile = plan.tile_m;
    let tile_k = plan.tile_k;
    let a_bytes = spec.dtype.checked_tile_bytes(tile * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes * 2;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let (prod_dec, cons_inc) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(tile), desc(tile));
    let wk = spec.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(spec.dtype, plan.swizzle, tile_k);
    let staging = Staging::of_tile(
        spec.dtype,
        plan,
        2 * a_bytes,
        &[("%r_arow", "%r_M", tile, 0), ("%r_bcol", "%r_M", tile, a_bytes)],
    );

    let cwg_a_stride = 64 * atom_bytes;
    let n_acc_regs = tile / 2;
    let n_groups = tile / 8;

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 5.4 Hopper warp-specialized WGMMA symmetric SYRK".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("setp.lt.u32 %p_lower, %r_nt, %r_mt;".into());
    body.push("@%p_lower bra L_EARLY_EXIT;".into());

    staging.emit_operand(&mut body, 0, "a");
    if !staging.is_empty() {
        staging.emit_operand(&mut body, 1, "a");
    }
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    staging.emit_setup(&mut body);
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("setp.lt.u32 %p_rel, %r_twg, 1;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    staging.emit_bars(&mut body, "%r_smem", empty_bars + stages * 8);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {loaded};"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"
        ));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec};"));
    let ws = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();
    rings.extend(emit_producer(&mut body, &staging, (ws, tx_bytes), &|body, step, sbase, bar| {
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile,
            "%rd_tmap_a", sbase, 0, "%r_kcoord", "%r_arow", None, bar,
        );
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile,
            "%rd_tmap_a", sbase, a_bytes, "%r_kcoord", "%r_bcol", None, bar,
        );
    }));
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride};"));
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let acc_tuple: String = (0..n_acc_regs).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
    let wgmma_inst = format_hopper_wgmma_ss_inst(spec.dtype, tile, wk, &acc_tuple, "%rd_da", "%rd_db");
    WsRing::start(&mut body);
    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut Vec<String>, _kidx: &str, _sbase: &str| {
        for ks in 0..k_subtiles {
            let a_off = tma_atom_subtile_offset(tile, atom_bytes, k_sub_stride_bytes, ks);
            let b_off = a_bytes + a_off;
            body.push("add.u32 %r_da, %r_sbase, %r_cwg_a;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_da, %r_da, {a_off};"));
            }
            body.push("shr.u32 %r_da, %r_da, 4;".into());
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
            body.push(wgmma_inst.clone());
        }
    };
    rings.push(ws.consume_wgmma(&mut body, false, None, multiply));

    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    for g in 0..n_groups {
        let br = g * 4;
        for (rreg, rok, ri, coff, tag) in [
            ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HS0_{g}")),
            ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HS1_{g}")),
            ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HS2_{g}")),
            ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HS3_{g}")),
        ] {
            let reg = format!("%f{ri}");
            body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_M;".into());
            body.push(format!("setp.le.u32 %p_up, {rreg}, %r_gcol;"));
            body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
            body.push("and.pred %p_store, %p_store, %p_up;".into());
            body.push(format!("@!%p_store bra {tag};"));
            emit_syrk_store_pair(
                &mut body, &reg, rreg, "%r_gcol", spec.output_dtype, spec.accumulate, &tag,
            );
            body.push(format!("{tag}:"));
        }
    }
    if spec.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
    body.push("L_EARLY_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_lower", "%p_t0", "%p_rel", "%p_prod", "%p_kdone", "%p_pre", "%p_wait", "%p_held", "%p_wrap",
                    "%p_not_pre", "%p_flip", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_up",
                    "%p_store", "%p_mir",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_nt", "%r_mt", "%r_M", "%r_K", "%r_kt", "%r_arow", "%r_bcol", "%r_tid",
                    "%r_wg", "%r_smem", "%r_full_bars", "%r_empty_bars", "%r_stage", "%r_epar",
                    "%r_par", "%r_pbar", "%r_psbase", "%r_kidx", "%r_boff", "%r_hoff", "%r_fbar", "%r_ebar", "%r_sbase", "%r_kcoord",
                    "%r_kcur", "%r_cwg", "%r_cwg_a", "%r_twg", "%r_w4", "%r_ln", "%r_grp",
                    "%r_lquad", "%r_pr", "%r_da", "%r_db", "%r_gr0", "%r_gr1", "%r_gc0", "%r_gcol",
                    "%r_cvt",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::named(
                PtxType::U64,
                &["%rd_tmap_a", "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_ep_off", "%rd_ep_ptr"],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_sv", "%f_ep_tmp"]),
        ]),
        body: crate::codegen::sync_check::checked(body, &rings),
    }
}

fn build_syrk_mma_sync(
    spec: SyrkSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let tile = plan.tile_m;
    let tile_k = plan.tile_k;
    let warp_m = tile / 2;
    let warp_n = tile / 2;
    let m_atoms = warp_m / 16;
    let n_atoms = warp_n / 8;
    let n_acc_regs = m_atoms * n_atoms * 4;
    let a_bytes = spec.dtype.checked_tile_bytes(tile * tile_k).unwrap_or(0);
    let row_bytes = spec.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = a_bytes * 2;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let k_step = spec.dtype.mma_sync_k();
    let k_subtiles = (tile_k / k_step).max(1);
    let k_sub_bytes = spec.dtype.checked_tile_bytes(k_step).unwrap_or(16);
    let atom_bytes = if plan.uses_tma {
        tma_atom_bytes(spec.dtype, plan.swizzle, tile_k)
    } else {
        row_bytes
    };
    let elem_shift = k_shift_for(spec.dtype);
    let swizzle = if plan.uses_tma { plan.swizzle } else { SwizzleMode::None };

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 5.4 Ampere/Ada/SM120 mma.sync symmetric SYRK".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("setp.lt.u32 %p_lower, %r_nt, %r_mt;".into());
    body.push("@%p_lower bra L_EXIT;".into());

    if plan.uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    }
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    if elem_shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {elem_shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n};"));
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("and.b32 %r_la, %r_ln, 15;".into());
    body.push("shr.u32 %r_l1, %r_ln, 4;".into());
    body.push("and.b32 %r_lb, %r_ln, 7;".into());
    body.push("shr.u32 %r_l0, %r_ln, 3;".into());
    body.push("and.b32 %r_l0, %r_l0, 1;".into());
    if plan.uses_tma {
        body.push(format!("add.u32 %r_bars, %r_smem, {bars_base};"));
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {}], 1;", s * 8));
        }
        body.push("L_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let copies = if plan.uses_tma {
        Copies::Tma { bars: "%r_bars", bar: "%r_fbar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        if plan.uses_tma {
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
            ));
            body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile,
                "%rd_tmap_a", "%r_sbase", 0, "%r_kcoord", "%r_arow", None, "%r_fbar",
            );
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile,
                "%rd_tmap_a", "%r_sbase", a_bytes, "%r_kcoord", "%r_bcol", None, "%r_fbar",
            );
        } else {
            body.push(format!("mul.lo.u32 %r_koff, {step}, {row_bytes};"));
            emit_stage_rowmajor_tile_to_smem(
                body, spec.dtype, tile, tile_k, plan.threads_per_block, "%r_sbase", 0, "%rd_a",
                "%r_kbytes", "%r_koff",
                TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" }, StageLayout::Rows, &format!("SYA_{suffix}"),
            );
            emit_stage_rowmajor_tile_to_smem(
                body, spec.dtype, tile, tile_k, plan.threads_per_block, "%r_sbase", a_bytes, "%rd_a",
                "%r_kbytes", "%r_koff",
                TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_M" }, StageLayout::Rows, &format!("SYB_{suffix}"),
            );
        }
    };
    let step = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            let k_byte = ks * k_sub_bytes;
            let atom_idx = k_byte / atom_bytes;
            let col_in_atom = k_byte % atom_bytes;
            let a_atom_off = atom_idx * tile * atom_bytes;
            let b_atom_off = a_bytes + a_atom_off;
            for mi in 0..m_atoms {
                body.push(format!("add.u32 %r_lr, %r_wm, {};", mi * 16));
                body.push("add.u32 %r_lr, %r_lr, %r_la;".into());
                body.push(format!("mul.lo.u32 %r_aaddr, %r_lr, {atom_bytes};"));
                body.push("shl.b32 %r_lc, %r_l1, 4;".into());
                body.push(format!("add.u32 %r_lc, %r_lc, {col_in_atom};"));
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_lc;".into());
                emit_tma_swizzle(body, "%r_aaddr", "%r_swz_r", swizzle);
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
                if a_atom_off > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                }
                body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
                for ni in 0..n_atoms {
                    body.push(format!("add.u32 %r_lr, %r_wn, {};", ni * 8));
                    body.push("add.u32 %r_lr, %r_lr, %r_lb;".into());
                    body.push(format!("mul.lo.u32 %r_baddr, %r_lr, {atom_bytes};"));
                    body.push("shl.b32 %r_lc, %r_l0, 4;".into());
                    body.push(format!("add.u32 %r_lc, %r_lc, {col_in_atom};"));
                    body.push("add.u32 %r_baddr, %r_baddr, %r_lc;".into());
                    emit_tma_swizzle(body, "%r_baddr", "%r_swz_r", swizzle);
                    body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_atom_off};"));
                    body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                    let fb = (mi * n_atoms + ni) * 4;
                    let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                    body.push(spec.dtype.mma_sync_instruction(
                        &d_reg, "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}", "{%r_fb0,%r_fb1}", &d_reg, "%r_sfa", "%r_sfb",
                    ));
                }
            }
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_EPILOGUE", &load, &step, &|_| {});

    body.push("L_EPILOGUE:".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_bcol, %r_cbase;".into());
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
        for ni in 0..n_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            for (rreg, rok, ri, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_MS0_{mi}_{ni}")),
                ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_MS1_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_MS2_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_MS3_{mi}_{ni}")),
            ] {
                let reg = format!("%f{ri}");
                body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_M;".into());
                body.push(format!("setp.le.u32 %p_up, {rreg}, %r_gcol;"));
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push("and.pred %p_store, %p_store, %p_up;".into());
                body.push(format!("@!%p_store bra {tag};"));
                emit_syrk_store_pair(
                    &mut body, &reg, rreg, "%r_gcol", spec.output_dtype, spec.accumulate, &tag,
                );
                body.push(format!("{tag}:"));
            }
        }
    }
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: with_ring_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_lower", "%p_t0", "%p_kdone", "%p_wait", "%p_wrap", "%p_v", "%p_r_in",
                    "%p_k_in", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_up", "%p_store", "%p_mir",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb", "%b_qf16x2"],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_nt", "%r_mt", "%r_M", "%r_K", "%r_kbytes", "%r_kt", "%r_arow", "%r_bcol",
                    "%r_tid", "%r_smem", "%r_t16", "%r_w", "%r_wmi", "%r_wni", "%r_wm", "%r_wn",
                    "%r_ln", "%r_la", "%r_l1", "%r_lb", "%r_l0", "%r_bars", "%r_stage", "%r_par",
                    "%r_kidx", "%r_sbase", "%r_boff", "%r_fbar", "%r_kcoord", "%r_kcur", "%r_koff",
                    "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr",
                    "%r_swz_r", "%r_grp", "%r_pr", "%r_rbase", "%r_cbase", "%r_gr0", "%r_gr1",
                    "%r_gcol", "%r_cvt",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &["%rd_tmap_a", "%rd_a", "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_ep_off", "%rd_ep_ptr"],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_sv", "%f_ep_tmp"]),
        ]),
        body: body.into(),
    }
}

// =================================================================================================
// 2. Chained / Beside QKV GEMM: Shared-`X` Multi-Output `Y_p[M, N_p] = X[M, K] @ W_p[N_p, K]^T`
// =================================================================================================

/// Complete specification for Stage 5.4 single-TMA shared-`X` multi-output GEMM (`rime.chained_gemm`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainedGemmSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    /// Number of parallel weight/output projections (`num_outputs >= 2`, bounded by TMEM/SMEM/register capacity).
    pub num_outputs: u8,
    pub m: u32,
    pub k: u32,
    /// Output widths (`n_dims.len() == num_outputs`, each positive, arbitrary ordering).
    pub n_dims: Vec<u32>,
    pub has_bias: bool,
    pub uses_pdl: bool,
}

/// Emits shared-`X` multi-output QKV / Gate+Up GEMM (`rime.chained_gemm`) across `sm_80`..`sm_120a`.
pub fn emit_chained_gemm_ptx(spec: ChainedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_chained_gemm_ptx_with_facts(&spec, facts)
}

/// Plans shared-`X` multi-output GEMM under explicit [`NvidiaTargetFacts`] without emitting PTX
/// or running `audit_protocol`.
pub fn plan_chained_gemm_with_facts(
    spec: &ChainedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    let p_cnt = usize::from(spec.num_outputs);
    if facts.target_sm != spec.target_sm
        || p_cnt < 2
        || spec.dtype.is_block_scaled_fp4()
        || !matches!(
            spec.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    if spec.m == 0 || spec.k == 0 || spec.n_dims.len() != p_cnt || spec.n_dims.iter().any(|&n| n == 0) {
        return Err(GemmPlanError::InvalidDimensions.into());
    }
    let widest_idx = (0..p_cnt)
        .max_by_key(|&p| spec.n_dims[p])
        .ok_or(GemmPlanError::InvalidDimensions)?;
    let max_n = spec.n_dims[widest_idx];

    // Derive `(tile_m, tile_n, tile_k)` from hardware TMEM (Blackwell), register file (Hopper /
    // MMA-sync), and shared-memory budgets, trying widest-to-narrowest legal tile widths until
    // all `P` accumulators and at least 2 SMEM pipeline stages fit.
    let trailer = 1024u32;
    if facts.max_smem_bytes <= trailer {
        return Err(GemmPlanError::SmemBudgetExceeded.into());
    }
    let is_blackwell_dc = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(facts.family, NvidiaIsaFamily::HopperWgmmaTma);
    let per_p_overhead = 3u32 + if spec.has_bias { 2 } else { 0 };
    let base_reg_overhead = 32u32;
    let reg_budget = if is_hopper {
        hopper_setmaxnreg_budgets(2, 1).1.min(facts.thread_registers)
    } else {
        facts.thread_registers
    };
    let tile_candidates: Vec<(u32, u32)> = if is_blackwell_dc {
        let tm = if spec.m >= 128 { 128 } else { 64 };
        let widths: &[u32] = if max_n >= 128 { &[128, 64, 32, 16] } else { &[64, 32, 16] };
        widths
            .iter()
            .copied()
            .filter(|&tn| {
                (p_cnt as u32)
                    .checked_mul(tn)
                    .and_then(|cols| next_tmem_pow2(cols).ok())
                    .is_some_and(|cols| cols <= facts.max_tmem_columns)
            })
            .map(|tn| (tm, tn))
            .collect()
    } else if is_hopper {
        [64u32, 32, 16, 8]
            .into_iter()
            .filter(|&tn| {
                let acc_per_p = tn / 2;
                (p_cnt as u32)
                    .checked_mul(acc_per_p + per_p_overhead)
                    .and_then(|r| r.checked_add(base_reg_overhead))
                    .is_some_and(|regs| regs <= reg_budget)
            })
            .map(|tn| (64u32, tn))
            .collect()
    } else {
        [(64u32, 64u32), (64, 32), (64, 16), (32, 16)]
            .into_iter()
            .filter(|&(tm, tn)| {
                let acc_per_p = (tm * tn) / 128;
                (p_cnt as u32)
                    .checked_mul(acc_per_p + per_p_overhead)
                    .and_then(|r| r.checked_add(base_reg_overhead))
                    .is_some_and(|regs| regs <= reg_budget)
            })
            .collect()
    };
    if tile_candidates.is_empty() {
        return Err(if is_blackwell_dc {
            GemmPlanError::TmemBudgetExceeded.into()
        } else {
            GemmPlanError::TileUnsupportedOnFamily.into()
        });
    }
    // A stage holds one shared `X[tile_m, tile_k]` and `P` weight tiles `W_p[tile_n, tile_k]`, and beside each the rows
    // TMA cannot load, if it cannot.
    let stage_stride_of = |plan: GemmLaunchPlan| -> Option<u32> {
        let staged = !plan.uses_tma
            && matches!(
                plan.exec_family(),
                NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
            );
        let operand = |rows: u32| {
            let raw = if staged { raw_operand_bytes(RawOperand::Elements(spec.dtype), rows, plan.tile_k).ok()? } else { 0 };
            spec.dtype.checked_tile_bytes(rows * plan.tile_k)?.checked_add(raw)
        };
        let weights = operand(plan.tile_n)?.checked_mul(p_cnt as u32)?;
        checked_align_up(operand(plan.tile_m)?.checked_add(weights)?, 1024)
    };
    let mut chosen: Option<(GemmPlanRequest, GemmLaunchPlan, u32)> = None;
    let mut last_err = GemmPlanError::SmemBudgetExceeded;
    for (tile_m_req, tile_n_req) in tile_candidates {
        let cand_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: spec.dtype,
            output_dtype: spec.output_dtype,
            epilogue: if spec.has_bias { GemmEpilogue::Bias } else { GemmEpilogue::Plain },
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: spec.m,
            n: max_n,
            k: spec.k,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: spec.uses_pdl,
            uses_clc: false,
            accurate: false,
            requested_tile_m: tile_m_req,
            requested_tile_n: tile_n_req,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let mut plan = match derive_gemm_plan(cand_req, facts) {
            Ok(p) => p,
            Err(e) => {
                last_err = e;
                continue;
            }
        };
        let mut stride = stage_stride_of(plan);
        let fits_2 = |s: Option<u32>| {
            s.is_some_and(|st| 2 * u64::from(st) + u64::from(trailer) <= u64::from(facts.max_smem_bytes))
        };
        if !fits_2(stride) && plan.tile_k >= 32 {
            // Half the step so two stages fit inside shared memory.
            if let Ok(half) = derive_gemm_plan(
                GemmPlanRequest { requested_tile_k: plan.tile_k / 2, ..cand_req },
                facts,
            ) {
                let half_stride = stage_stride_of(half);
                if fits_2(half_stride) {
                    plan = half;
                    stride = half_stride;
                }
            }
        }
        if let Some(st) = stride
            && fits_2(Some(st))
        {
            chosen = Some((cand_req, plan, st));
            break;
        }
        last_err = GemmPlanError::SmemBudgetExceeded;
    }
    let (base_req, mut plan, stage_stride) = chosen.ok_or(last_err)?;
    if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        plan.threads_per_block = 128;
    }
    let exec_family = plan.exec_family();
    let max_stages = ((facts.max_smem_bytes - trailer) / stage_stride).min(4);
    if max_stages < 2 {
        return Err(GemmPlanError::SmemBudgetExceeded.into());
    }
    plan.stages = max_stages;
    plan.stage_stride_bytes = stage_stride;
    plan.smem_bytes = stage_stride * max_stages + trailer;
    if matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        let total_cols = next_tmem_pow2(plan.tile_n * (p_cnt as u32))?;
        if total_cols > facts.max_tmem_columns {
            return Err(GemmPlanError::TmemBudgetExceeded.into());
        }
        plan.tmem_columns = total_cols;
        plan.tmem_turns = 1;
    }

    let isa_plan = legalize_gemm_isa_request(spec.target_sm, base_req, plan, exec_family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_chained{}_{}_{}{}{}_{}x{}x{}_{}",
        p_cnt,
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        if spec.has_bias { "_bias" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        arch,
    );

    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let k_rule = if plan.uses_tma {
        DimConstraint::LogicalMultipleOf(tma_k_align_for(spec.dtype))
    } else {
        d_any
    };

    let mut params = Vec::with_capacity(16);
    let mut param_roles = Vec::with_capacity(16);
    let mut scalar_rules = Vec::with_capacity(16);
    let mut tma_expectations = Vec::new();
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(2),
        dims: [d_any, k_rule, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];

    if plan.uses_tma {
        params.push(PtxParam { name: "tmap_x".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, plan.tile_m, plan.tile_k, spec.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
    } else {
        params.push(PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
    }
    scalar_rules.push(ScalarParamRule::Any);

    for p in 0..p_cnt {
        let arg_i = (1 + p) as u8;
        arg_specs.push(FormalBufferSpec {
            dtype_mask: in_mask,
            rank: Some(2),
            dims: [DimConstraint::Fixed(spec.n_dims[p].into()), eq_k, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        if plan.uses_tma {
            let param_idx = params.len() as u8;
            params.push(PtxParam { name: format!("tmap_w{p}"), kind: PtxParamKind::TensorMap });
            param_roles.push(FormalParamRole::TmaInput(arg_i));
            tma_expectations.push(
                derive_expected_tma_spec(param_idx, 2, plan.tile_n, plan.tile_k, spec.dtype, plan.swizzle)
                    .map_err(EmitError::<GemmPlanError>::Internal)?,
            );
        } else {
            params.push(PtxParam { name: format!("p_w{p}"), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_i));
        }
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.has_bias {
        for p in 0..p_cnt {
            let arg_i = arg_specs.len() as u8;
            params.push(PtxParam { name: format!("p_bias{p}"), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_i));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [DimConstraint::EqArgDim { arg: (1 + p) as u8, dim: 0 }, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }

    let mut ret_specs = Vec::with_capacity(p_cnt);
    for p in 0..p_cnt {
        params.push(PtxParam { name: format!("p_out{p}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(p as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_m, DimConstraint::EqArgDim { arg: (1 + p) as u8, dim: 0 }, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    params.push(PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);
    for p in 0..p_cnt {
        params.push(PtxParam { name: format!("p_n{p}"), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: (1 + p) as u8, dim: 0 });
    }

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [plan.threads_per_block, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: (1 + widest_idx) as u8, dim: 0, div: plan.tile_n, mul: 1 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: plan.tile_m, mul: 1 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations,
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family,
        b_kn_swz: None,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits shared-`X` multi-output GEMM under explicit [`NvidiaTargetFacts`].
pub fn emit_chained_gemm_ptx_with_facts(
    spec: &ChainedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_chained_gemm_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let kernel = match planned.exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_chained_blackwell(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            build_chained_hopper(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            build_chained_mma_sync(spec, plan, planned.kernel_name, planned.params)
        }
    };
    certify_kernel(
        Emitter::ChainedGemm,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

fn build_chained_blackwell(
    spec: &ChainedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let p_cnt = usize::from(spec.num_outputs);
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = spec.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes * (p_cnt as u32);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let tma_bars = stage_stride * stages;
    let mma_bars = tma_bars + stages * 8;
    let tmem_addr_off = mma_bars + stages * 8;
    let idesc = encode_tcgen05_idesc(spec.dtype, tile_m, tile_n);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(tile_m), desc(tile_n));
    let k_unit = spec.dtype.tcgen05_k();
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(spec.dtype, plan.swizzle, tile_k);
    let n_regs: Vec<String> = (0..p_cnt).map(|p| format!("%r_N{p}")).collect();
    let mut operands = vec![("%r_arow", "%r_M", tile_m, 0)];
    for (p, columns) in n_regs.iter().enumerate() {
        operands.push(("%r_bcol", columns.as_str(), tile_n, a_bytes + (p as u32) * b_bytes));
    }
    let staging = Staging::of_tile(spec.dtype, plan, tx_bytes, &operands);

    let tc_kind = spec.dtype.tcgen05_kind();

    let mut body = Vec::with_capacity(320);
    let mut drained = 0;
    body.push("// Stage 5.4 Blackwell tcgen05 shared-X Chained QKV/Gate+Up GEMM".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    staging.emit_operand(&mut body, 0, "x");
    for p in 0..p_cnt {
        staging.emit_operand(&mut body, 1 + p, &format!("w{p}"));
        if spec.has_bias {
            body.push(format!("ld.param.u64 %rd_bias{p}, [p_bias{p}];"));
            body.push(format!("cvta.to.global.u64 %rd_bias{p}, %rd_bias{p};"));
        }
        body.push(format!("ld.param.u64 %rd_out{p}, [p_out{p}];"));
        body.push(format!("cvta.to.global.u64 %rd_out{p}, %rd_out{p};"));
        body.push(format!("ld.param.u32 %r_N{p}, [p_n{p}];"));
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    staging.emit_setup(&mut body);
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile_n};"));
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_tma_bars, %r_smem, {tma_bars};"));
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {tmem_addr_off};"));
    body.push(format!("add.u32 %r_done, %r_smem, {};", tmem_addr_off + 8));
    staging.emit_bars(&mut body, "%r_smem", tmem_addr_off + 16);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());

    body.push("@!%p_w0 bra L_ALLOC_DONE;".into());
    body.push(format!(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
    body.push("L_ALLOC_DONE:".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], {loaded};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {off}], 1;"));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("mbarrier.init.shared::cta.b64 [%r_done], 1;".into());
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    body.push("bar.sync 0;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());

    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let bars =
        SplitBarriers { loaded: "%r_tma_bars", freed: "%r_mma_bars", done: "%r_done", pair: None };
    let load = |body: &mut Vec<String>, step: &str, _: &str| {
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        // Load shared `X[mt, k]` ONCE into SMEM, then each `W_p[nt, k]` (`TmaOobFill::Zero` safely
        // zero-fills any narrower projection `bcol >= N_p`).
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile_m,
            "%rd_tmap_x", "%r_sbase", 0, "%r_kcoord", "%r_arow", None, "%r_tma_bar",
        );
        for p in 0..p_cnt {
            let w_off = a_bytes + (p as u32) * b_bytes;
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile_n,
                &format!("%rd_tmap_w{p}"), "%r_sbase", w_off, "%r_kcoord", "%r_bcol", None, "%r_tma_bar",
            );
        }
    };
    let product = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let a_off = tma_atom_subtile_offset(tile_m, atom_bytes, k_sub_stride_bytes, ks);
            let b_sub = tma_atom_subtile_offset(tile_n, atom_bytes, k_sub_stride_bytes, ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            for p in 0..p_cnt {
                let b_off = a_bytes + (p as u32) * b_bytes + b_sub;
                let tmem_off = (p as u32) * tile_n;
                body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
                if tmem_off == 0 {
                    body.push("mov.u32 %r_tmem_p, %r_tmem_base;".into());
                } else {
                    body.push(format!("add.u32 %r_tmem_p, %r_tmem_base, {tmem_off};"));
                }
                body.push(format!(
                    "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem_p], %rd_da, %rd_db, %r_idesc, %p_acc;"
                ));
            }
        }
    };
    emit_split_ring(&mut body, ring, bars, &staging, &load, &product);

    body.push("L_EPILOGUE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tcgen05_local_row_map(&mut body, tile_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_M;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem_base, %r_wbase;".into());
    let ep = if spec.has_bias { GemmEpilogue::Bias } else { GemmEpilogue::Plain };
    let chunks_16 = tile_n / 16;
    for p in 0..p_cnt {
        let tmem_p = (p as u32) * tile_n;
        let n_reg = format!("%r_N{p}");
        let out_reg = format!("%rd_out{p}");
        let bias_reg = format!("%rd_bias{p}");
        let bias_ptr = spec.has_bias.then_some(bias_reg.as_str());
        if p + 1 < p_cnt {
            // The last output is never skipped: tensor memory is freed among its stores.
            body.push(format!("setp.ge.u32 %p_skip_p, %r_bcol, {n_reg};"));
            body.push(format!("@%p_skip_p bra L_CEP_DONE_{p};"));
        }
        for cc in 0..chunks_16 {
            let off = cc * 16;
            body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_p + off));
            body.push("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            drained = body.len();
            body.push(format!("add.u32 %r_gcol, %r_bcol, {off};"));
            if spec.has_bias {
                for c in 0..16u32 {
                    let reg = format!("%f{c}");
                    body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                    body.push(format!("setp.lt.u32 %p_col_ok, %r_c1, {n_reg};"));
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_CEP_{p}_{cc}_{c};"));
                    emit_epilogue_elem_f32(
                        &mut body, &reg, ep, spec.output_dtype, false,
                        bias_ptr, None, None, "%r_grow", "%r_c1", &n_reg,
                    );
                    body.push(format!("L_CEP_{p}_{cc}_{c}:"));
                }
            }
            let regs: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
            emit_coalesced_row_stores(
                &mut body,
                &regs,
                spec.output_dtype,
                false,
                false,
                &out_reg,
                "%r_grow",
                "%r_gcol",
                &n_reg,
                &format!("C{p}_{cc}"),
            );
        }
        body.push(format!("L_CEP_DONE_{p}:"));
    }

    insert_tmem_free(&mut body, drained, ("%r_tmem_base", plan.tmem_columns), 1, "%p_w0");
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_names: Vec<String> = vec![
        "%rd_tmap_x".into(), "%rd_smem".into(), "%rd_ep_off".into(), "%rd_ep_ptr".into(),
    ];
    let mut u32_names: Vec<String> = vec![
        "%r_M".into(), "%r_K".into(), "%r_kt".into(), "%r_tid".into(), "%r_warp".into(),
        "%r_nt".into(), "%r_mt".into(), "%r_arow".into(), "%r_bcol".into(), "%r_smem".into(),
        "%r_tma_bars".into(), "%r_mma_bars".into(), "%r_taddr".into(),
        "%r_stage".into(), "%r_par".into(), "%r_kidx".into(),
        "%r_sbase".into(), "%r_boff".into(), "%r_tma_bar".into(), "%r_mma_bar".into(),
        "%r_kcoord".into(), "%r_kcur".into(), "%r_da".into(), "%r_db".into(),
        "%r_lrow".into(), "%r_grow".into(), "%r_tmp".into(), "%r_wbase".into(), "%r_tcol".into(),
        "%r_gcol".into(), "%r_c1".into(), "%r_cvt".into(),
    ];
    for p in 0..p_cnt {
        u64_names.push(format!("%rd_tmap_w{p}"));
        u64_names.push(format!("%rd_bias{p}"));
        u64_names.push(format!("%rd_out{p}"));
        u32_names.push(format!("%r_N{p}"));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(with_ring_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0", "%p_t0", "%p_kdone", "%p_wait", "%p_acc", "%p_wrap", "%p_row_ok",
                    "%p_m_ok", "%p_col_ok", "%p_store", "%p_skip_p",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(
                PtxType::B32,
                &[
                    "%r_idesc", "%r_tmem_base", "%r_tmem_p", "%r_pk0", "%r_pk1", "%r_pk2",
                    "%r_pk3", "%b_qf16x2",
                ],
            ),
            PtxRegDecl::Named { ty: PtxType::U32, names: u32_names },
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
            PtxRegDecl::bank(PtxType::F32, "%f", 16),
            PtxRegDecl::named(PtxType::F32, &["%f_ep_tmp"]),
        ])),
        body: body.into(),
    }
}

fn build_chained_hopper(
    spec: &ChainedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    // Hopper WGMMA: consumer warpgroups hold `P * (tile_n / 2) <= 192` acc regs
    // alongside 1 producer warpgroup issuing 1 shared `X` TMA + `P` weight TMAs per stage.
    let p_cnt = usize::from(spec.num_outputs);
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = spec.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes * (p_cnt as u32);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let (prod_dec, cons_inc) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(tile_m), desc(tile_n));
    let wk = spec.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(spec.dtype, plan.swizzle, tile_k);
    let n_regs: Vec<String> = (0..p_cnt).map(|p| format!("%r_N{p}")).collect();
    let mut operands = vec![("%r_arow", "%r_M", tile_m, 0)];
    for (p, columns) in n_regs.iter().enumerate() {
        operands.push(("%r_bcol", columns.as_str(), tile_n, a_bytes + (p as u32) * b_bytes));
    }
    let staging = Staging::of_tile(spec.dtype, plan, tx_bytes, &operands);

    let cwg_a_stride = 64 * atom_bytes;
    let acc_per_p = tile_n / 2;
    let n_groups = tile_n / 8;

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 5.4 Hopper warp-specialized WGMMA shared-X Chained GEMM".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    staging.emit_operand(&mut body, 0, "x");
    for p in 0..p_cnt {
        staging.emit_operand(&mut body, 1 + p, &format!("w{p}"));
        if spec.has_bias {
            body.push(format!("ld.param.u64 %rd_bias{p}, [p_bias{p}];"));
            body.push(format!("cvta.to.global.u64 %rd_bias{p}, %rd_bias{p};"));
        }
        body.push(format!("ld.param.u64 %rd_out{p}, [p_out{p}];"));
        body.push(format!("cvta.to.global.u64 %rd_out{p}, %rd_out{p};"));
        body.push(format!("ld.param.u32 %r_N{p}, [p_n{p}];"));
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    staging.emit_setup(&mut body);
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile_n};"));
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("setp.lt.u32 %p_rel, %r_twg, 1;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    staging.emit_bars(&mut body, "%r_smem", empty_bars + stages * 8);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {loaded};"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"
        ));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec};"));
    let ws = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();
    rings.extend(emit_producer(&mut body, &staging, (ws, tx_bytes), &|body, step, sbase, bar| {
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile_m,
            "%rd_tmap_x", sbase, 0, "%r_kcoord", "%r_arow", None, bar,
        );
        for p in 0..p_cnt {
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile_n,
                &format!("%rd_tmap_w{p}"), sbase, a_bytes + (p as u32) * b_bytes,
                "%r_kcoord", "%r_bcol", None, bar,
            );
        }
    }));
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride};"));
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    let total_acc = acc_per_p * (p_cnt as u32);
    for fi in 0..total_acc {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    WsRing::start(&mut body);
    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut Vec<String>, _kidx: &str, _sbase: &str| {
        for ks in 0..k_subtiles {
            let a_off = tma_atom_subtile_offset(tile_m, atom_bytes, k_sub_stride_bytes, ks);
            let b_sub = tma_atom_subtile_offset(tile_n, atom_bytes, k_sub_stride_bytes, ks);
            body.push("add.u32 %r_da, %r_sbase, %r_cwg_a;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_da, %r_da, {a_off};"));
            }
            body.push("shr.u32 %r_da, %r_da, 4;".into());
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            for p in 0..p_cnt {
                let b_off = a_bytes + (p as u32) * b_bytes + b_sub;
                body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
                let base = (p as u32) * acc_per_p;
                let acc_tuple: String = (base..base + acc_per_p)
                    .map(|i| format!("%f{i}"))
                    .collect::<Vec<_>>()
                    .join(",");
                body.push(format_hopper_wgmma_ss_inst(spec.dtype, tile_n, wk, &acc_tuple, "%rd_da", "%rd_db"));
            }
        }
    };
    rings.push(ws.consume_wgmma(&mut body, false, None, multiply));

    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    let ep = if spec.has_bias { GemmEpilogue::Bias } else { GemmEpilogue::Plain };
    for p in 0..p_cnt {
        let base = (p as u32) * acc_per_p;
        let n_reg = format!("%r_N{p}");
        let out_reg = format!("%rd_out{p}");
        let bias_reg = format!("%rd_bias{p}");
        let bias_ptr = spec.has_bias.then_some(bias_reg.as_str());
        for g in 0..n_groups {
            let br = base + g * 4;
            for (rreg, rok, ri, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HC0_{p}_{g}")),
                ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HC1_{p}_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HC2_{p}_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HC3_{p}_{g}")),
            ] {
                let reg = format!("%f{ri}");
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                body.push(format!("setp.lt.u32 %p_col_ok, %r_gcol, {n_reg};"));
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                emit_epilogue_elem_f32(
                    &mut body, &reg, ep, spec.output_dtype, false,
                    bias_ptr, None, None, rreg, "%r_gcol", &n_reg,
                );
                emit_epilogue_store_f32(&mut body, &reg, spec.output_dtype, &out_reg, rreg, "%r_gcol", &n_reg);
                body.push(format!("{tag}:"));
            }
        }
    }
    if spec.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_names: Vec<String> = vec![
        "%rd_tmap_x".into(), "%rd_smem".into(), "%rd_ep_off".into(), "%rd_ep_ptr".into(),
    ];
    let mut u32_names: Vec<String> = vec![
        "%r_M".into(), "%r_K".into(), "%r_kt".into(), "%r_nt".into(), "%r_mt".into(),
        "%r_arow".into(), "%r_bcol".into(), "%r_tid".into(), "%r_wg".into(), "%r_smem".into(),
        "%r_full_bars".into(), "%r_empty_bars".into(), "%r_stage".into(), "%r_epar".into(),
        "%r_par".into(), "%r_pbar".into(), "%r_psbase".into(), "%r_kidx".into(), "%r_boff".into(), "%r_hoff".into(),
        "%r_fbar".into(), "%r_ebar".into(),
        "%r_sbase".into(), "%r_kcoord".into(), "%r_kcur".into(), "%r_cwg".into(), "%r_cwg_a".into(),
        "%r_twg".into(), "%r_w4".into(), "%r_ln".into(), "%r_grp".into(), "%r_lquad".into(),
        "%r_pr".into(), "%r_da".into(), "%r_db".into(), "%r_gr0".into(), "%r_gr1".into(),
        "%r_gc0".into(), "%r_gcol".into(), "%r_cvt".into(),
    ];
    for p in 0..p_cnt {
        u64_names.push(format!("%rd_tmap_w{p}"));
        u64_names.push(format!("%rd_bias{p}"));
        u64_names.push(format!("%rd_out{p}"));
        u32_names.push(format!("%r_N{p}"));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_t0", "%p_rel", "%p_prod", "%p_kdone", "%p_pre", "%p_wait", "%p_held", "%p_wrap", "%p_not_pre",
                    "%p_flip", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
            PtxRegDecl::Named { ty: PtxType::U32, names: u32_names },
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
            PtxRegDecl::bank(PtxType::F32, "%f", total_acc),
            PtxRegDecl::named(PtxType::F32, &["%f_ep_tmp"]),
        ]),
        body: crate::codegen::sync_check::checked(body, &rings),
    }
}

fn build_chained_mma_sync(
    spec: &ChainedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let p_cnt = usize::from(spec.num_outputs);
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let warp_m = tile_m / 2;
    let warp_n = tile_n / 2;
    let m_atoms = warp_m / 16;
    let n_atoms = warp_n / 8;
    let acc_per_p = m_atoms * n_atoms * 4;
    let total_acc = acc_per_p * (p_cnt as u32);
    let a_bytes = spec.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = spec.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes * (p_cnt as u32);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let k_step = spec.dtype.mma_sync_k();
    let k_subtiles = (tile_k / k_step).max(1);
    let k_sub_bytes = spec.dtype.checked_tile_bytes(k_step).unwrap_or(16);
    let atom_bytes = if plan.uses_tma {
        tma_atom_bytes(spec.dtype, plan.swizzle, tile_k)
    } else {
        row_bytes
    };
    let elem_shift = k_shift_for(spec.dtype);
    let swizzle = if plan.uses_tma { plan.swizzle } else { SwizzleMode::None };

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 5.4 Ampere/Ada/SM120 mma.sync shared-X Chained GEMM".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if plan.uses_tma {
        body.push("mov.u64 %rd_tmap_x, tmap_x;".into());
        body.push("cvta.param.u64 %rd_tmap_x, %rd_tmap_x;".into());
    } else {
        body.push("ld.param.u64 %rd_x, [p_x];".into());
        body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    }
    for p in 0..p_cnt {
        if plan.uses_tma {
            body.push(format!("mov.u64 %rd_tmap_w{p}, tmap_w{p};"));
            body.push(format!("cvta.param.u64 %rd_tmap_w{p}, %rd_tmap_w{p};"));
        } else {
            body.push(format!("ld.param.u64 %rd_w{p}, [p_w{p}];"));
            body.push(format!("cvta.to.global.u64 %rd_w{p}, %rd_w{p};"));
        }
        if spec.has_bias {
            body.push(format!("ld.param.u64 %rd_bias{p}, [p_bias{p}];"));
            body.push(format!("cvta.to.global.u64 %rd_bias{p}, %rd_bias{p};"));
        }
        body.push(format!("ld.param.u64 %rd_out{p}, [p_out{p}];"));
        body.push(format!("cvta.to.global.u64 %rd_out{p}, %rd_out{p};"));
        body.push(format!("ld.param.u32 %r_N{p}, [p_n{p}];"));
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    if elem_shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {elem_shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile_n};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n};"));
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("and.b32 %r_la, %r_ln, 15;".into());
    body.push("shr.u32 %r_l1, %r_ln, 4;".into());
    body.push("and.b32 %r_lb, %r_ln, 7;".into());
    body.push("shr.u32 %r_l0, %r_ln, 3;".into());
    body.push("and.b32 %r_l0, %r_l0, 1;".into());
    if plan.uses_tma {
        body.push(format!("add.u32 %r_bars, %r_smem, {bars_base};"));
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {}], 1;", s * 8));
        }
        body.push("L_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }
    for fi in 0..total_acc {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let copies = if plan.uses_tma {
        Copies::Tma { bars: "%r_bars", bar: "%r_fbar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        if plan.uses_tma {
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
            ));
            body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile_m,
                "%rd_tmap_x", "%r_sbase", 0, "%r_kcoord", "%r_arow", None, "%r_fbar",
            );
            for p in 0..p_cnt {
                emit_single_tma_atoms(
                    body, spec.dtype, plan.swizzle, tile_k, tile_n,
                    &format!("%rd_tmap_w{p}"), "%r_sbase", a_bytes + (p as u32) * b_bytes,
                    "%r_kcoord", "%r_bcol", None, "%r_fbar",
                );
            }
        } else {
            body.push(format!("mul.lo.u32 %r_koff, {step}, {row_bytes};"));
            emit_stage_rowmajor_tile_to_smem(
                body, spec.dtype, tile_m, tile_k, plan.threads_per_block, "%r_sbase", 0, "%rd_x",
                "%r_kbytes", "%r_koff",
                TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" }, StageLayout::Rows, &format!("CHX_{suffix}"),
            );
            for p in 0..p_cnt {
                let w_off = a_bytes + (p as u32) * b_bytes;
                emit_stage_rowmajor_tile_to_smem(
                    body, spec.dtype, tile_n, tile_k, plan.threads_per_block, "%r_sbase", w_off,
                    &format!("%rd_w{p}"), "%r_kbytes", "%r_koff",
                    TileRowSource::Direct { base_row: "%r_bcol", row_lim: &format!("%r_N{p}") },
                    StageLayout::Rows, &format!("CHW{p}_{suffix}"),
                );
            }
        }
    };
    let step = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            let k_byte = ks * k_sub_bytes;
            let atom_idx = k_byte / atom_bytes;
            let col_in_atom = k_byte % atom_bytes;
            let a_atom_off = atom_idx * tile_m * atom_bytes;
            let b_atom_base = atom_idx * tile_n * atom_bytes;
            for mi in 0..m_atoms {
                body.push(format!("add.u32 %r_lr, %r_wm, {};", mi * 16));
                body.push("add.u32 %r_lr, %r_lr, %r_la;".into());
                body.push(format!("mul.lo.u32 %r_aaddr, %r_lr, {atom_bytes};"));
                body.push("shl.b32 %r_lc, %r_l1, 4;".into());
                body.push(format!("add.u32 %r_lc, %r_lc, {col_in_atom};"));
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_lc;".into());
                emit_tma_swizzle(body, "%r_aaddr", "%r_swz_r", swizzle);
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
                if a_atom_off > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                }
                body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
                for p in 0..p_cnt {
                    let p_off = a_bytes + (p as u32) * b_bytes + b_atom_base;
                    let acc_base = (p as u32) * acc_per_p;
                    for ni in 0..n_atoms {
                        body.push(format!("add.u32 %r_lr, %r_wn, {};", ni * 8));
                        body.push("add.u32 %r_lr, %r_lr, %r_lb;".into());
                        body.push(format!("mul.lo.u32 %r_baddr, %r_lr, {atom_bytes};"));
                        body.push("shl.b32 %r_lc, %r_l0, 4;".into());
                        body.push(format!("add.u32 %r_lc, %r_lc, {col_in_atom};"));
                        body.push("add.u32 %r_baddr, %r_baddr, %r_lc;".into());
                        emit_tma_swizzle(body, "%r_baddr", "%r_swz_r", swizzle);
                        body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {p_off};"));
                        body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                        let fb = acc_base + (mi * n_atoms + ni) * 4;
                        let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                        body.push(spec.dtype.mma_sync_instruction(
                            &d_reg, "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}", "{%r_fb0,%r_fb1}", &d_reg, "%r_sfa", "%r_sfb",
                        ));
                    }
                }
            }
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_EPILOGUE", &load, &step, &|_| {});

    body.push("L_EPILOGUE:".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_bcol, %r_cbase;".into());
    let ep = if spec.has_bias { GemmEpilogue::Bias } else { GemmEpilogue::Plain };
    for p in 0..p_cnt {
        let acc_base = (p as u32) * acc_per_p;
        let n_reg = format!("%r_N{p}");
        let out_reg = format!("%rd_out{p}");
        let bias_reg = format!("%rd_bias{p}");
        let bias_ptr = spec.has_bias.then_some(bias_reg.as_str());
        for mi in 0..m_atoms {
            body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
            body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
            body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
            body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
            for ni in 0..n_atoms {
                let fb = acc_base + (mi * n_atoms + ni) * 4;
                for (rreg, rok, ri, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_MC0_{p}_{mi}_{ni}")),
                    ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_MC1_{p}_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_MC2_{p}_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_MC3_{p}_{mi}_{ni}")),
                ] {
                    let reg = format!("%f{ri}");
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push(format!("setp.lt.u32 %p_col_ok, %r_gcol, {n_reg};"));
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_epilogue_elem_f32(
                        &mut body, &reg, ep, spec.output_dtype, false,
                        bias_ptr, None, None, rreg, "%r_gcol", &n_reg,
                    );
                    emit_epilogue_store_f32(&mut body, &reg, spec.output_dtype, &out_reg, rreg, "%r_gcol", &n_reg);
                    body.push(format!("{tag}:"));
                }
            }
        }
    }
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_names: Vec<String> = vec![
        "%rd_tmap_x".into(), "%rd_x".into(), "%rd_smem".into(), "%rd_ep_off".into(), "%rd_ep_ptr".into(),
    ];
    let mut u32_names: Vec<String> = vec![
        "%r_M".into(), "%r_K".into(), "%r_kbytes".into(), "%r_kt".into(), "%r_nt".into(),
        "%r_mt".into(), "%r_arow".into(), "%r_bcol".into(), "%r_tid".into(), "%r_smem".into(),
        "%r_t16".into(), "%r_w".into(), "%r_wmi".into(), "%r_wni".into(), "%r_wm".into(),
        "%r_wn".into(), "%r_ln".into(), "%r_la".into(), "%r_l1".into(), "%r_lb".into(),
        "%r_l0".into(), "%r_bars".into(), "%r_stage".into(), "%r_par".into(), "%r_kidx".into(),
        "%r_sbase".into(), "%r_boff".into(), "%r_fbar".into(), "%r_kcoord".into(), "%r_kcur".into(),
        "%r_koff".into(), "%r_off".into(), "%r_lr".into(), "%r_lc".into(), "%r_dst".into(),
        "%r_remk".into(), "%r_aaddr".into(), "%r_baddr".into(), "%r_swz_r".into(), "%r_grp".into(),
        "%r_pr".into(), "%r_rbase".into(), "%r_cbase".into(), "%r_gr0".into(), "%r_gr1".into(),
        "%r_gcol".into(), "%r_cvt".into(),
    ];
    for p in 0..p_cnt {
        u64_names.push(format!("%rd_tmap_w{p}"));
        u64_names.push(format!("%rd_w{p}"));
        u64_names.push(format!("%rd_bias{p}"));
        u64_names.push(format!("%rd_out{p}"));
        u32_names.push(format!("%r_N{p}"));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: with_ring_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_t0", "%p_kdone", "%p_wait", "%p_wrap", "%p_v", "%p_r_in", "%p_k_in",
                    "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb", "%b_qf16x2"],
            ),
            PtxRegDecl::Named { ty: PtxType::U32, names: u32_names },
            PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
            PtxRegDecl::bank(PtxType::F32, "%f", total_acc),
            PtxRegDecl::named(PtxType::F32, &["%f_ep_tmp"]),
        ]),
        body: body.into(),
    }
}

// =================================================================================================
// 3. 3D Batched GEMM: `Y[B, M, N] = A[B, M, K] @ B_w[B, N, K]^T` (+ optional bias/residual/acc/act)
// =================================================================================================

/// Complete specification for Stage 5.4 3D Batched GEMM (`rime.batched_gemm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedGemmSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    pub epilogue: GemmEpilogue,
    pub batch: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub accumulate: bool,
    pub uses_pdl: bool,
    pub accurate: bool,
}

/// Emits 3D Batched GEMM (`rime.batched_gemm`) across `sm_80`..`sm_120a`.
pub fn emit_batched_gemm_ptx(spec: BatchedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_batched_gemm_ptx_with_facts(spec, facts)
}

/// Plans 3D Batched GEMM under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_batched_gemm_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    if facts.target_sm != spec.target_sm
        || spec.batch == 0
        || spec.dtype.is_block_scaled_fp4()
        || spec.output_dtype.is_block_quant()
        || spec.epilogue.is_gated_packed()
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let tile_m_req = if matches!(
        facts.family,
        NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
    ) && spec.m >= 128
    {
        128
    } else {
        64
    };
    let req = GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype: spec.dtype,
        output_dtype: spec.output_dtype,
        epilogue: spec.epilogue,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: spec.m,
        n: spec.n,
        k: spec.k,
        groups: 1,
        accumulate: spec.accumulate,
        tiled_scales: false,
        persistent: false,
        uses_pdl: spec.uses_pdl,
        uses_clc: false,
        accurate: spec.accurate,
        requested_tile_m: tile_m_req,
        requested_tile_n: 0,
        requested_tile_k: 0,
        requested_stages: 0,
        requested_splits: 0,
    };
    let mut plan = one_tile(derive_gemm_plan(req, facts)?);
    // Batched GEMM uses scalar global stores rather than Hopper's dense TMA output staging buffer.
    plan.smem_bytes = plan.stage_stride_bytes * plan.stages + gemm_stage_trailer_bytes(plan.stages);
    if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        plan.threads_per_block = 128;
    }
    if plan.uses_cta_group_2 {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let exec_family = plan.exec_family();
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_bgemm_{}_{}_{}{}{}{}_{}x{}x{}_{}",
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        spec.epilogue.tag(),
        if spec.accumulate { "_acc" } else { "" },
        if spec.accurate { "_ex" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        arch,
    );

    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_n = DimConstraint::EqArgDim { arg: 1, dim: 1 };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 2 };
    let k_rule = if plan.uses_tma {
        DimConstraint::LogicalMultipleOf(tma_k_align_for(spec.dtype))
    } else {
        d_any
    };

    let mut params = Vec::with_capacity(12);
    let mut param_roles = Vec::with_capacity(12);
    let mut scalar_rules = Vec::with_capacity(12);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    if plan.uses_tma {
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        params.push(PtxParam { name: "tmap_b".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        param_roles.push(FormalParamRole::TmaInput(1));
        tma_expectations.push(
            derive_expected_tma_spec(0, 3, plan.tile_m, plan.tile_k, spec.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
        tma_expectations.push(
            derive_expected_tma_spec(1, 3, plan.tile_n, plan.tile_k, spec.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        param_roles.push(FormalParamRole::DeviceArg(1));
    }
    scalar_rules.extend([ScalarParamRule::Any; 2]);

    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: [d_any, d_any, k_rule, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: [eq_b, d_any, eq_k, d_any, d_any], same_dtype_as_arg: Some(0) },
    ];
    if spec.epilogue.has_bias() {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_b, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.epilogue.has_residual() {
        params.push(PtxParam { name: "p_residual".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(3), dims: [eq_b, eq_m, eq_n, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.accumulate {
        let acc_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(3), dims: [eq_b, eq_m, eq_n, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule { arg_index: acc_idx, ret_index: 0, required: false });
    }
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(3),
        dims: [eq_b, eq_m, eq_n, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.extend([
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 2 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [plan.threads_per_block, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 1, dim: 1, div: plan.tile_n, mul: 1 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: plan.tile_m, mul: 1 },
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations,
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family,
        b_kn_swz: None,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits 3D Batched GEMM under explicit [`NvidiaTargetFacts`].
pub fn emit_batched_gemm_ptx_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_batched_gemm_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let kernel = match planned.exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_batched_blackwell(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            build_batched_hopper(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            build_batched_mma_sync(spec, plan, planned.kernel_name, planned.params)
        }
    };
    certify_kernel(
        Emitter::BatchedGemm,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

fn emit_batched_ptr_offsets(body: &mut Vec<String>, spec: BatchedGemmSpec) {
    let out_eb = spec.output_dtype.element_bytes();
    body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_N;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {out_eb};"));
    }
    body.push("cvt.u64.u32 %rd_ep_ptr, %r_b;".into());
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
    body.push("add.u64 %rd_out, %rd_out, %rd_ep_off;".into());
    if spec.epilogue.has_residual() {
        body.push("add.u64 %rd_res, %rd_res, %rd_ep_off;".into());
    }
    if spec.accumulate {
        body.push("add.u64 %rd_acc_in, %rd_acc_in, %rd_ep_off;".into());
    }
    if spec.epilogue.has_bias() {
        body.push("mul.wide.u32 %rd_ep_off, %r_b, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias, %rd_ep_off;".into());
    }
}

fn build_batched_blackwell(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = spec.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let tma_bars = stage_stride * stages;
    let mma_bars = tma_bars + stages * 8;
    let tmem_addr_off = mma_bars + stages * 8;
    let idesc = encode_tcgen05_idesc(spec.dtype, tile_m, tile_n);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(tile_m), desc(tile_n));
    let k_unit = spec.dtype.tcgen05_k();
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(spec.dtype, plan.swizzle, tile_k);
    let staging = Staging::of_tile(
        spec.dtype,
        plan,
        tx_bytes,
        &[("%r_arow", "%r_M", tile_m, 0), ("%r_bcol", "%r_N", tile_n, a_bytes)],
    );

    let tc_kind = spec.dtype.tcgen05_kind();

    let mut body = Vec::with_capacity(280);
    let mut drained = 0;
    body.push("// Stage 5.4 Blackwell tcgen05 3D-TMA Batched GEMM".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    staging.emit_operand(&mut body, 0, "a");
    staging.emit_operand(&mut body, 1, "b");
    if spec.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if spec.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("mov.u32 %r_b, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    emit_batched_ptr_offsets(&mut body, spec);

    staging.emit_setup(&mut body);
    staging.emit_batch(&mut body, "%r_b", &["%r_M", "%r_N"]);
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile_n};"));
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_tma_bars, %r_smem, {tma_bars};"));
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {tmem_addr_off};"));
    body.push(format!("add.u32 %r_done, %r_smem, {};", tmem_addr_off + 8));
    staging.emit_bars(&mut body, "%r_smem", tmem_addr_off + 16);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());

    body.push("@!%p_w0 bra L_ALLOC_DONE;".into());
    body.push(format!(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
    body.push("L_ALLOC_DONE:".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], {loaded};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {off}], 1;"));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("mbarrier.init.shared::cta.b64 [%r_done], 1;".into());
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    body.push("bar.sync 0;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());

    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let bars =
        SplitBarriers { loaded: "%r_tma_bars", freed: "%r_mma_bars", done: "%r_done", pair: None };
    let load = |body: &mut Vec<String>, step: &str, _: &str| {
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile_m,
            "%rd_tmap_a", "%r_sbase", 0, "%r_kcoord", "%r_arow", Some("%r_b"), "%r_tma_bar",
        );
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile_n,
            "%rd_tmap_b", "%r_sbase", a_bytes, "%r_kcoord", "%r_bcol", Some("%r_b"), "%r_tma_bar",
        );
    };
    let product = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let a_off = tma_atom_subtile_offset(tile_m, atom_bytes, k_sub_stride_bytes, ks);
            let b_off = a_bytes + tma_atom_subtile_offset(tile_n, atom_bytes, k_sub_stride_bytes, ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            body.push(format!(
                "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem_base], %rd_da, %rd_db, %r_idesc, %p_acc;"
            ));
        }
    };
    emit_split_ring(&mut body, ring, bars, &staging, &load, &product);

    body.push("L_EPILOGUE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tcgen05_local_row_map(&mut body, tile_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_M;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem_base, %r_wbase;".into());
    let bias_ptr = spec.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = spec.epilogue.has_residual().then_some("%rd_res");
    let acc_ptr = spec.accumulate.then_some("%rd_acc_in");
    let chunks_16 = tile_n / 16;
    let has_tail_8 = (tile_n % 16) == 8;
    let needs_b_elem = !matches!(spec.epilogue, GemmEpilogue::Plain) || spec.accumulate;
    for cc in 0..chunks_16 {
        let off = cc * 16;
        body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
        body.push("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        drained = body.len();
        body.push(format!("add.u32 %r_gcol, %r_bcol, {off};"));
        if needs_b_elem {
            for c in 0..16u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_N;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_BE_{cc}_{c};"));
                emit_epilogue_elem_f32(
                    &mut body, &reg, spec.epilogue, spec.output_dtype, spec.accurate,
                    bias_ptr, res_ptr, acc_ptr, "%r_grow", "%r_c1", "%r_N",
                );
                body.push(format!("L_BE_{cc}_{c}:"));
            }
        }
        let regs: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
        emit_coalesced_row_stores(
            &mut body, &regs, spec.output_dtype, false, false, "%rd_out", "%r_grow", "%r_gcol",
            "%r_N", &format!("B{cc}"),
        );
    }
    if has_tail_8 {
        let off = chunks_16 * 16;
        body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
        body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];".into());
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        drained = body.len();
        body.push(format!("add.u32 %r_gcol, %r_bcol, {off};"));
        if needs_b_elem {
            for c in 0..8u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_N;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_BET_{c};"));
                emit_epilogue_elem_f32(
                    &mut body, &reg, spec.epilogue, spec.output_dtype, spec.accurate,
                    bias_ptr, res_ptr, acc_ptr, "%r_grow", "%r_c1", "%r_N",
                );
                body.push(format!("L_BET_{c}:"));
            }
        }
        let regs: Vec<String> = (0..8u32).map(|c| format!("%f{c}")).collect();
        emit_coalesced_row_stores(
            &mut body, &regs, spec.output_dtype, false, false, "%rd_out", "%r_grow", "%r_gcol",
            "%r_N", "BT",
        );
    }

    insert_tmem_free(&mut body, drained, ("%r_tmem_base", plan.tmem_columns), 1, "%p_w0");
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(with_ring_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_oob", "%p_w0", "%p_t0", "%p_kdone", "%p_wait", "%p_acc", "%p_wrap",
                    "%p_row_ok", "%p_m_ok", "%p_col_ok", "%p_store", "%p_sig_zero",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_idesc", "%r_tmem_base", "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3", "%b_qf16x2"],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_B", "%r_M", "%r_N", "%r_K", "%r_nt", "%r_mt", "%r_b", "%r_kt", "%r_arow",
                    "%r_bcol", "%r_tid", "%r_warp", "%r_smem", "%r_tma_bars", "%r_mma_bars",
                    "%r_taddr", "%r_stage", "%r_par", "%r_kidx", "%r_sbase",
                    "%r_boff", "%r_tma_bar", "%r_mma_bar", "%r_kcoord", "%r_kcur", "%r_da",
                    "%r_db", "%r_lrow", "%r_grow", "%r_tmp", "%r_wbase", "%r_tcol",
                    "%r_gcol", "%r_c1", "%r_cvt",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_tmap_a", "%rd_tmap_b", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_out",
                    "%rd_smem", "%rd_ep_off", "%rd_ep_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", 16),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2",
                    "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
                ],
            ),
        ])),
        body: body.into(),
    }
}


fn build_batched_hopper(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = spec.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let (prod_dec, cons_inc) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(tile_m), desc(tile_n));
    let wk = spec.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(spec.dtype, plan.swizzle, tile_k);
    let staging = Staging::of_tile(
        spec.dtype,
        plan,
        tx_bytes,
        &[("%r_arow", "%r_M", tile_m, 0), ("%r_bcol", "%r_N", tile_n, a_bytes)],
    );

    let cwg_a_stride = 64 * atom_bytes;
    let n_acc_regs = tile_n / 2;
    let n_groups = tile_n / 8;

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 5.4 Hopper warp-specialized WGMMA 3D-TMA Batched GEMM".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    staging.emit_operand(&mut body, 0, "a");
    staging.emit_operand(&mut body, 1, "b");
    if spec.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if spec.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("mov.u32 %r_b, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EARLY_EXIT;".into());
    emit_batched_ptr_offsets(&mut body, spec);

    staging.emit_setup(&mut body);
    staging.emit_batch(&mut body, "%r_b", &["%r_M", "%r_N"]);
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile_n};"));
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("setp.lt.u32 %p_rel, %r_twg, 1;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    staging.emit_bars(&mut body, "%r_smem", empty_bars + stages * 8);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {loaded};"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"
        ));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec};"));
    let ws = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();
    rings.extend(emit_producer(&mut body, &staging, (ws, tx_bytes), &|body, step, sbase, bar| {
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile_m,
            "%rd_tmap_a", sbase, 0, "%r_kcoord", "%r_arow", Some("%r_b"), bar,
        );
        emit_single_tma_atoms(
            body, spec.dtype, plan.swizzle, tile_k, tile_n,
            "%rd_tmap_b", sbase, a_bytes, "%r_kcoord", "%r_bcol", Some("%r_b"), bar,
        );
    }));
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride};"));
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let acc_tuple: String = (0..n_acc_regs).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
    let wgmma_inst = format_hopper_wgmma_ss_inst(spec.dtype, tile_n, wk, &acc_tuple, "%rd_da", "%rd_db");
    WsRing::start(&mut body);
    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut Vec<String>, _kidx: &str, _sbase: &str| {
        for ks in 0..k_subtiles {
            let a_off = tma_atom_subtile_offset(tile_m, atom_bytes, k_sub_stride_bytes, ks);
            let b_off = a_bytes + tma_atom_subtile_offset(tile_n, atom_bytes, k_sub_stride_bytes, ks);
            body.push("add.u32 %r_da, %r_sbase, %r_cwg_a;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_da, %r_da, {a_off};"));
            }
            body.push("shr.u32 %r_da, %r_da, 4;".into());
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
            body.push(wgmma_inst.clone());
        }
    };
    rings.push(ws.consume_wgmma(&mut body, false, None, multiply));

    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    let bias_ptr = spec.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = spec.epilogue.has_residual().then_some("%rd_res");
    let acc_ptr = spec.accumulate.then_some("%rd_acc_in");
    for g in 0..n_groups {
        let br = g * 4;
        for (rreg, rok, ri, coff, tag) in [
            ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HB0_{g}")),
            ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HB1_{g}")),
            ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HB2_{g}")),
            ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HB3_{g}")),
        ] {
            let reg = format!("%f{ri}");
            body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
            body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
            body.push(format!("@!%p_store bra {tag};"));
            emit_epilogue_elem_f32(
                &mut body, &reg, spec.epilogue, spec.output_dtype, spec.accurate,
                bias_ptr, res_ptr, acc_ptr, rreg, "%r_gcol", "%r_N",
            );
            emit_epilogue_store_f32(&mut body, &reg, spec.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_N");
            body.push(format!("{tag}:"));
        }
    }
    if spec.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
    body.push("L_EARLY_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_oob", "%p_t0", "%p_rel", "%p_prod", "%p_kdone", "%p_pre", "%p_wait", "%p_held", "%p_wrap",
                    "%p_not_pre", "%p_flip", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store",
                    "%p_sig_zero",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_B", "%r_M", "%r_N", "%r_K", "%r_nt", "%r_mt", "%r_b", "%r_kt", "%r_arow",
                    "%r_bcol", "%r_tid", "%r_wg", "%r_smem", "%r_full_bars", "%r_empty_bars",
                    "%r_stage", "%r_epar", "%r_par", "%r_pbar", "%r_psbase", "%r_kidx", "%r_boff", "%r_hoff", "%r_fbar", "%r_ebar",
                    "%r_sbase", "%r_kcoord", "%r_kcur", "%r_cwg", "%r_cwg_a", "%r_twg", "%r_w4",
                    "%r_ln", "%r_grp", "%r_lquad", "%r_pr", "%r_da", "%r_db", "%r_gr0", "%r_gr1",
                    "%r_gc0", "%r_gcol", "%r_cvt",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_tmap_a", "%rd_tmap_b", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_out",
                    "%rd_smem", "%rd_ep_off", "%rd_ep_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2",
                    "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
                ],
            ),
        ]),
        body: crate::codegen::sync_check::checked(body, &rings),
    }
}


fn build_batched_mma_sync(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let warp_m = tile_m / 2;
    let warp_n = tile_n / 2;
    let m_atoms = warp_m / 16;
    let n_atoms = warp_n / 8;
    let n_acc_regs = m_atoms * n_atoms * 4;
    let a_bytes = spec.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = spec.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let k_step = spec.dtype.mma_sync_k();
    let k_subtiles = (tile_k / k_step).max(1);
    let k_sub_bytes = spec.dtype.checked_tile_bytes(k_step).unwrap_or(16);
    let atom_bytes = if plan.uses_tma {
        tma_atom_bytes(spec.dtype, plan.swizzle, tile_k)
    } else {
        row_bytes
    };
    let elem_shift = k_shift_for(spec.dtype);
    let swizzle = if plan.uses_tma { plan.swizzle } else { SwizzleMode::None };

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 5.4 Ampere/Ada/SM120 mma.sync 3D Batched GEMM".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if plan.uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
        body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
        body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        body.push("ld.param.u64 %rd_b, [p_b];".into());
        body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if spec.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if spec.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("mov.u32 %r_b, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    if elem_shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {elem_shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }
    if !plan.uses_tma {
        body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_kbytes;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_b;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_a, %rd_a, %rd_ep_off;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_N, %r_kbytes;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_b, %rd_b, %rd_ep_off;".into());
    }
    emit_batched_ptr_offsets(&mut body, spec);

    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {tile_n};"));
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n};"));
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("and.b32 %r_la, %r_ln, 15;".into());
    body.push("shr.u32 %r_l1, %r_ln, 4;".into());
    body.push("and.b32 %r_lb, %r_ln, 7;".into());
    body.push("shr.u32 %r_l0, %r_ln, 3;".into());
    body.push("and.b32 %r_l0, %r_l0, 1;".into());
    if plan.uses_tma {
        body.push(format!("add.u32 %r_bars, %r_smem, {bars_base};"));
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {}], 1;", s * 8));
        }
        body.push("L_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let copies = if plan.uses_tma {
        Copies::Tma { bars: "%r_bars", bar: "%r_fbar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        if plan.uses_tma {
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
            ));
            body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile_m,
                "%rd_tmap_a", "%r_sbase", 0, "%r_kcoord", "%r_arow", Some("%r_b"), "%r_fbar",
            );
            emit_single_tma_atoms(
                body, spec.dtype, plan.swizzle, tile_k, tile_n,
                "%rd_tmap_b", "%r_sbase", a_bytes, "%r_kcoord", "%r_bcol", Some("%r_b"), "%r_fbar",
            );
        } else {
            body.push(format!("mul.lo.u32 %r_koff, {step}, {row_bytes};"));
            emit_stage_rowmajor_tile_to_smem(
                body, spec.dtype, tile_m, tile_k, plan.threads_per_block, "%r_sbase", 0, "%rd_a",
                "%r_kbytes", "%r_koff",
                TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" }, StageLayout::Rows, &format!("BGA_{suffix}"),
            );
            emit_stage_rowmajor_tile_to_smem(
                body, spec.dtype, tile_n, tile_k, plan.threads_per_block, "%r_sbase", a_bytes, "%rd_b",
                "%r_kbytes", "%r_koff",
                TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }, StageLayout::Rows, &format!("BGB_{suffix}"),
            );
        }
    };
    let step = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            let k_byte = ks * k_sub_bytes;
            let atom_idx = k_byte / atom_bytes;
            let col_in_atom = k_byte % atom_bytes;
            let a_atom_off = atom_idx * tile_m * atom_bytes;
            let b_atom_off = a_bytes + atom_idx * tile_n * atom_bytes;
            for mi in 0..m_atoms {
                body.push(format!("add.u32 %r_lr, %r_wm, {};", mi * 16));
                body.push("add.u32 %r_lr, %r_lr, %r_la;".into());
                body.push(format!("mul.lo.u32 %r_aaddr, %r_lr, {atom_bytes};"));
                body.push("shl.b32 %r_lc, %r_l1, 4;".into());
                body.push(format!("add.u32 %r_lc, %r_lc, {col_in_atom};"));
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_lc;".into());
                emit_tma_swizzle(body, "%r_aaddr", "%r_swz_r", swizzle);
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
                if a_atom_off > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                }
                body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
                for ni in 0..n_atoms {
                    body.push(format!("add.u32 %r_lr, %r_wn, {};", ni * 8));
                    body.push("add.u32 %r_lr, %r_lr, %r_lb;".into());
                    body.push(format!("mul.lo.u32 %r_baddr, %r_lr, {atom_bytes};"));
                    body.push("shl.b32 %r_lc, %r_l0, 4;".into());
                    body.push(format!("add.u32 %r_lc, %r_lc, {col_in_atom};"));
                    body.push("add.u32 %r_baddr, %r_baddr, %r_lc;".into());
                    emit_tma_swizzle(body, "%r_baddr", "%r_swz_r", swizzle);
                    body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_atom_off};"));
                    body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                    let fb = (mi * n_atoms + ni) * 4;
                    let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                    body.push(spec.dtype.mma_sync_instruction(
                        &d_reg, "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}", "{%r_fb0,%r_fb1}", &d_reg, "%r_sfa", "%r_sfb",
                    ));
                }
            }
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_EPILOGUE", &load, &step, &|_| {});

    body.push("L_EPILOGUE:".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_bcol, %r_cbase;".into());
    let bias_ptr = spec.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = spec.epilogue.has_residual().then_some("%rd_res");
    let acc_ptr = spec.accumulate.then_some("%rd_acc_in");
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
        for ni in 0..n_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            for (rreg, rok, ri, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_MB0_{mi}_{ni}")),
                ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_MB1_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_MB2_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_MB3_{mi}_{ni}")),
            ] {
                let reg = format!("%f{ri}");
                body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                emit_epilogue_elem_f32(
                    &mut body, &reg, spec.epilogue, spec.output_dtype, spec.accurate,
                    bias_ptr, res_ptr, acc_ptr, rreg, "%r_gcol", "%r_N",
                );
                emit_epilogue_store_f32(&mut body, &reg, spec.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_N");
                body.push(format!("{tag}:"));
            }
        }
    }
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: with_ring_registers(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_oob", "%p_t0", "%p_kdone", "%p_wait", "%p_wrap", "%p_v", "%p_r_in",
                    "%p_k_in", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store", "%p_sig_zero",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb", "%b_qf16x2"],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_B", "%r_M", "%r_N", "%r_K", "%r_kbytes", "%r_nt", "%r_mt", "%r_b", "%r_kt",
                    "%r_arow", "%r_bcol", "%r_tid", "%r_smem", "%r_t16", "%r_w", "%r_wmi",
                    "%r_wni", "%r_wm", "%r_wn", "%r_ln", "%r_la", "%r_l1", "%r_lb", "%r_l0",
                    "%r_bars", "%r_stage", "%r_par", "%r_kidx", "%r_sbase", "%r_boff", "%r_fbar",
                    "%r_kcoord", "%r_kcur", "%r_koff", "%r_off", "%r_lr", "%r_lc", "%r_dst",
                    "%r_remk", "%r_aaddr", "%r_baddr", "%r_swz_r", "%r_grp", "%r_pr", "%r_rbase",
                    "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol", "%r_cvt",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_tmap_a", "%rd_tmap_b", "%rd_a", "%rd_b", "%rd_bias", "%rd_res",
                    "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_ep_off", "%rd_ep_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2",
                    "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
                ],
            ),
        ]),
        body: body.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::gemm::epilogue::GemmEpilogueScales;
    use crate::codegen::gemm::{
        GroupedGemmSpec, SplitKGemvSpec, emit_grouped_gmm_ptx, emit_grouped_tgmm_ptx,
        emit_splitk_gemv_ptx,
    };
    use crate::codegen::reduction::ReductionIoDType;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f32_to_bf16, f32_to_e4m3fn_satfinite,
        read_f32s, run_ptx_grid, run_ptx_grid_3d,
    };

    fn decode_ue4m3(byte: u8) -> f64 {
        let exp = (byte >> 3) & 0xF;
        let man = byte & 0x7;
        if exp == 0 {
            (man as f64) * 2.0_f64.powi(-9)
        } else {
            (1.0 + (man as f64) / 8.0) * 2.0_f64.powi((exp as i32) - 7)
        }
    }

    fn decode_e2m1(nib: u8) -> f64 {
        const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = MAG[(nib & 7) as usize];
        if (nib & 8) != 0 { -v } else { v }
    }

    fn decode_ue8m0(byte: u8) -> f64 {
        if byte == 0 {
            2.0_f64.powi(-127)
        } else {
            2.0_f64.powi((byte as i32) - 127)
        }
    }

    #[test]
    fn behavioral_witness_quantized_mxfp8_and_nvfp4_decode_gemv() {
        // 1. Dense BF16 × MXFP8 decode GEMV on both sm_100a (HW e4m3x2 cvt) and sm_80 (ALU decode).
        let (m, n, k) = (2usize, 16usize, 128usize);
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)))
            .collect();
        let x_bytes = bf16_bytes(&x_f32);
        let w_e4m3: Vec<u8> = (0..n * k)
            .map(|i| f32_to_e4m3fn_satfinite((((i * 11 + 5) % 17) as f32 - 8.0) * 0.25))
            .collect();
        let sf_pool: [u8; 4] = [126, 127, 128, 125]; // 0.5, 1.0, 2.0, 0.25
        let wsf: Vec<u8> = (0..n * (k / 32))
            .map(|i| sf_pool[(i * 3 + 1) % sf_pool.len()])
            .collect();

        for target_sm in [TargetSm::Sm100a, TargetSm::Sm80] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let gk = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest { requested_splits: 1, ..req },
                round_pre_act: false,
            })
            .unwrap();
            let res = run_ptx_grid(
                &gk.ptx_text,
                [(n as u32).div_ceil(16), m as u32],
                64,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_wsf", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m_src", ParamVal::U32(m as u32)),
                    ("p_m_out", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_groups", ParamVal::U32(1)),
                ],
                vec![x_bytes.clone(), w_e4m3.clone(), wsf.clone(), vec![0u8; m * n * 4]],
            );
            let out = read_f32s(&res.buffers[3]);
            for r in 0..m {
                for c in 0..n {
                    let mut exp = 0.0_f64;
                    for kk in 0..k {
                        let wv = e4m3fn_to_f32(w_e4m3[c * k + kk]) as f64
                            * decode_ue8m0(wsf[c * (k / 32) + kk / 32]);
                        exp += (x_f32[r * k + kk] as f64) * wv;
                    }
                    assert!(
                        (out[r * n + c] as f64 - exp).abs() < 1e-3,
                        "{target_sm} MXFP8 GEMV mismatch at ({r},{c}): got {} vs {exp}",
                        out[r * n + c]
                    );
                }
            }
        }

        // 2. Routed MoE BF16 × NVFP4 SwigluPacked decode GEMV with dropped route (-1) + w_tscale.
        let (g, m_src, m_out, n_full, k_fp4) = (4usize, 2usize, 4usize, 32usize, 128usize);
        let out_n = n_full / 2;
        let x2_f32: Vec<f32> = (0..m_src * k_fp4)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 13) as f32 - 6.0) * 0.125)))
            .collect();
        let x2_bytes = bf16_bytes(&x2_f32);
        let mut w_fp4 = vec![0u8; g * n_full * (k_fp4 / 2)];
        let ue4_pool: [u8; 4] = [0x38, 0x3C, 0x34, 0x40]; // 1.0, 1.5, 0.75, 2.0
        let mut wsf_fp4 = vec![0u8; g * n_full * (k_fp4 / 16)];
        for e in 0..g {
            for r in 0..n_full {
                for kb in 0..(k_fp4 / 16) {
                    wsf_fp4[(e * n_full + r) * (k_fp4 / 16) + kb] =
                        ue4_pool[(e + r + kb) % ue4_pool.len()];
                }
                for kk in 0..k_fp4 {
                    let nib = ((e * 3 + r * 5 + kk * 7) % 16) as u8;
                    let idx = (e * n_full + r) * (k_fp4 / 2) + (kk >> 1);
                    w_fp4[idx] |= nib << ((kk & 1) * 4);
                }
            }
        }
        let routes_i32: [i32; 4] = [2, -1, 0, 3];
        let mut routes_bytes = Vec::with_capacity(16);
        for &r in &routes_i32 {
            routes_bytes.extend_from_slice(&r.to_le_bytes());
        }
        let w_tscale = 0.375_f32;
        let req_fp4 = GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::SwigluPacked,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            gather_mode: GemmGatherMode::GatheredRows,
            m: m_out as u32,
            n: n_full as u32,
            k: k_fp4 as u32,
            groups: g as u32,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let gk_fp4 = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest { requested_splits: 1, ..req_fp4 },
            round_pre_act: false,
        })
        .unwrap();
        let res_fp4 = run_ptx_grid(
            &gk_fp4.ptx_text,
            [(out_n as u32).div_ceil(16), m_out as u32],
            64,
            0,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_routes", ParamVal::Buf(2)),
                ("p_wsf", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_m_src", ParamVal::U32(m_src as u32)),
                ("p_m_out", ParamVal::U32(m_out as u32)),
                ("p_n", ParamVal::U32(n_full as u32)),
                ("p_k", ParamVal::U32(k_fp4 as u32)),
                ("p_groups", ParamVal::U32(g as u32)),
                ("p_w_tscale", ParamVal::U32(w_tscale.to_bits())),
            ],
            vec![x2_bytes, w_fp4.clone(), routes_bytes, wsf_fp4.clone(), vec![0u8; m_out * out_n * 4]],
        );
        let out_fp4 = read_f32s(&res_fp4.buffers[4]);
        for mo in 0..m_out {
            let exp_id = routes_i32[mo];
            let src_r = mo / 2;
            for c in 0..out_n {
                let exp_val = if exp_id < 0 || (exp_id as usize) >= g {
                    0.0_f64
                } else {
                    let e = exp_id as usize;
                    let mut g_dot = 0.0_f64;
                    let mut u_dot = 0.0_f64;
                    for kk in 0..k_fp4 {
                        let xv = x2_f32[src_r * k_fp4 + kk] as f64;
                        let g_nib = (w_fp4[(e * n_full + c) * (k_fp4 / 2) + (kk >> 1)] >> ((kk & 1) * 4)) & 0xF;
                        let g_sf = decode_ue4m3(wsf_fp4[(e * n_full + c) * (k_fp4 / 16) + kk / 16]);
                        g_dot += xv * decode_e2m1(g_nib) * g_sf;
                        let u_nib = (w_fp4[(e * n_full + out_n + c) * (k_fp4 / 2) + (kk >> 1)] >> ((kk & 1) * 4)) & 0xF;
                        let u_sf = decode_ue4m3(wsf_fp4[(e * n_full + out_n + c) * (k_fp4 / 16) + kk / 16]);
                        u_dot += xv * decode_e2m1(u_nib) * u_sf;
                    }
                    let g_s = g_dot * (w_tscale as f64);
                    let u_s = u_dot * (w_tscale as f64);
                    (g_s / (1.0 + (-g_s).exp())) * u_s
                };
                assert!(
                    (out_fp4[mo * out_n + c] as f64 - exp_val).abs() < 1e-2,
                    "NVFP4 routed SwiGLU GEMV mismatch at ({mo},{c}): got {} vs {exp_val}",
                    out_fp4[mo * out_n + c]
                );
            }
        }
    }

    #[test]
    fn behavioral_witness_syrk_chained_qkv_and_batched_gemm() {
        // TMA loads rows of 64 elements and not of 65.
        syrk_chained_qkv_and_batched_match(64);
        syrk_chained_qkv_and_batched_match(65);
    }

    fn syrk_chained_qkv_and_batched_match(k: usize) {
        // `cp.async` with `ldmatrix`, TMA with `wgmma`, TMA with `tcgen05`, and TMA with `ldmatrix`, which reads
        // swizzled tiles.
        let targets = [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm120a];
        // Matrix `buf` of `[batches, rows, cols]` through the tensor map parameter `arg` of `gk` expects.
        let tensor_map = |gk: &GeneratedKernel, arg: usize, buf: usize, [batches, rows, cols]: [usize; 3]| {
            let tma = &gk.formal_abi.tma_expectations[arg];
            let (box_cols, box_rows) = (tma.box_dim[0], tma.box_dim[1]);
            let (rows, cols, elem_bytes) = (rows as u32, cols as u32, 2);
            let map = if tma.rank == 3 {
                ParamVal::Tma3d { buf, batches: batches as u32, rows, cols, box_rows, box_cols, elem_bytes }
            } else {
                ParamVal::Tma2d { buf, rows, cols, box_rows, box_cols, elem_bytes }
            };
            if gk.ptx_text.contains("ldmatrix") { ParamVal::Swizzled(Box::new(map), tma.swizzle) } else { map }
        };

        // 1. SYRK `C[64,64] = A[64,64] @ A^T + C_in`.
        let m = 64usize;
        let a_f32: Vec<f32> = (0..m * k)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 7) % 17) as f32 - 8.0) * 0.125)))
            .collect();
        let a_bytes = bf16_bytes(&a_f32);
        let mut c_in_f32 = vec![0.0_f32; m * m];
        for r in 0..m {
            for c in r..m {
                let v = ((r * 3 + c * 5) % 11) as f32 * 0.25 - 1.0;
                c_in_f32[r * m + c] = v;
                c_in_f32[c * m + r] = v;
            }
        }
        let c_in_bytes: Vec<u8> = c_in_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        for target_sm in targets {
            let gk = emit_syrk_ptx(SyrkSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                m: m as u32,
                k: k as u32,
                accumulate: true,
                uses_pdl: false,
                requested_tile: 64,
            })
            .unwrap();
            let params = if gk.uses_tma {
                vec![
                    ("tmap_a", tensor_map(&gk, 0, 0, [1, m, k])),
                    ("p_acc_in", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ]
            } else {
                vec![
                    ("p_a", ParamVal::Buf(0)),
                    ("p_acc_in", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ]
            };
            let res = run_ptx_grid(
                &gk.ptx_text,
                [1, 1],
                gk.threads_per_block,
                gk.smem_bytes,
                &params,
                vec![a_bytes.clone(), c_in_bytes.clone(), vec![0u8; m * m * 4]],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..m {
                    assert_eq!(out[r * m + c], out[c * m + r], "{target_sm} SYRK asymmetry at ({r},{c})");
                    let mut exp = c_in_f32[r * m + c] as f64;
                    for kk in 0..k {
                        exp += (a_f32[r * k + kk] as f64) * (a_f32[c * k + kk] as f64);
                    }
                    assert!(
                        (out[r * m + c] as f64 - exp).abs() < 1e-3,
                        "{target_sm} SYRK mismatch at ({r},{c}): got {} vs {exp}",
                        out[r * m + c]
                    );
                }
            }
        }

        // 2. Chained QKV GEMM (`N_q=64, N_k=32, N_v=32, M=64, K=64`, has_bias=true).
        let (nq, nk, nv) = (64usize, 32usize, 32usize);
        let mk_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (seed + 3) + seed) % 15) as f32 - 7.0) * 0.125)))
                .collect()
        };
        let wq = mk_mat(nq, k, 1);
        let wk = mk_mat(nk, k, 2);
        let wv = mk_mat(nv, k, 4);
        let bq: Vec<f32> = (0..nq).map(|i| (i as f32) * 0.05 - 1.0).collect();
        let bk: Vec<f32> = (0..nk).map(|i| (i as f32) * 0.03 + 0.25).collect();
        let bv: Vec<f32> = (0..nv).map(|i| -(i as f32) * 0.04 + 0.5).collect();
        let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        for target_sm in targets {
            let gk = emit_chained_gemm_ptx(ChainedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                num_outputs: 3,
                m: m as u32,
                k: k as u32,
                n_dims: vec![nq as u32, nk as u32, nv as u32],
                has_bias: true,
                uses_pdl: false,
            })
            .unwrap();
            let params = if gk.uses_tma {
                vec![
                    ("tmap_x", tensor_map(&gk, 0, 0, [1, m, k])),
                    ("tmap_w0", tensor_map(&gk, 1, 1, [1, nq, k])),
                    ("tmap_w1", tensor_map(&gk, 2, 2, [1, nk, k])),
                    ("tmap_w2", tensor_map(&gk, 3, 3, [1, nv, k])),
                    ("p_bias0", ParamVal::Buf(4)),
                    ("p_bias1", ParamVal::Buf(5)),
                    ("p_bias2", ParamVal::Buf(6)),
                    ("p_out0", ParamVal::Buf(7)),
                    ("p_out1", ParamVal::Buf(8)),
                    ("p_out2", ParamVal::Buf(9)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_n0", ParamVal::U32(nq as u32)),
                    ("p_n1", ParamVal::U32(nk as u32)),
                    ("p_n2", ParamVal::U32(nv as u32)),
                ]
            } else {
                vec![
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w0", ParamVal::Buf(1)),
                    ("p_w1", ParamVal::Buf(2)),
                    ("p_w2", ParamVal::Buf(3)),
                    ("p_bias0", ParamVal::Buf(4)),
                    ("p_bias1", ParamVal::Buf(5)),
                    ("p_bias2", ParamVal::Buf(6)),
                    ("p_out0", ParamVal::Buf(7)),
                    ("p_out1", ParamVal::Buf(8)),
                    ("p_out2", ParamVal::Buf(9)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_n0", ParamVal::U32(nq as u32)),
                    ("p_n1", ParamVal::U32(nk as u32)),
                    ("p_n2", ParamVal::U32(nv as u32)),
                ]
            };
            let res = run_ptx_grid(
                &gk.ptx_text,
                [1, 1],
                gk.threads_per_block,
                gk.smem_bytes,
                &params,
                vec![
                    a_bytes.clone(),
                    bf16_bytes(&wq),
                    bf16_bytes(&wk),
                    bf16_bytes(&wv),
                    to_f32_bytes(&bq),
                    to_f32_bytes(&bk),
                    to_f32_bytes(&bv),
                    vec![0u8; m * nq * 4],
                    vec![0u8; m * nk * 4],
                    vec![0u8; m * nv * 4],
                ],
            );
            for (bi, (n_out, w_ref, b_ref)) in [
                (7usize, (nq, &wq, &bq)),
                (8usize, (nk, &wk, &bk)),
                (9usize, (nv, &wv, &bv)),
            ] {
                let got = read_f32s(&res.buffers[bi]);
                for r in 0..m {
                    for c in 0..n_out {
                        let mut exp = b_ref[c] as f64;
                        for kk in 0..k {
                            exp += (a_f32[r * k + kk] as f64) * (w_ref[c * k + kk] as f64);
                        }
                        assert!(
                            (got[r * n_out + c] as f64 - exp).abs() < 1e-3,
                            "{target_sm} ChainedGemm out {bi} mismatch at ({r},{c}): got {} vs {exp}",
                            got[r * n_out + c]
                        );
                    }
                }
            }
        }

        // 3. 3D Batched GEMM (`B=2, M=64, N=64, K=64`, Bias + accumulate).
        let batch = 2usize;
        let ba = mk_mat(batch * m, k, 5);
        let bb = mk_mat(batch * m, k, 8);
        let bbias: Vec<f32> = (0..batch * m).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let bacc: Vec<f32> = (0..batch * m * m).map(|i| ((i % 7) as f32) * 0.1).collect();
        for target_sm in targets {
            let gk = emit_batched_gemm_ptx(BatchedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Bias,
                batch: batch as u32,
                m: m as u32,
                n: m as u32,
                k: k as u32,
                accumulate: true,
                uses_pdl: false,
                accurate: false,
            })
            .unwrap();
            let mut params = if gk.uses_tma {
                vec![
                    ("tmap_a", tensor_map(&gk, 0, 0, [batch, m, k])),
                    ("tmap_b", tensor_map(&gk, 1, 1, [batch, m, k])),
                ]
            } else {
                vec![("p_a", ParamVal::Buf(0)), ("p_b", ParamVal::Buf(1))]
            };
            params.extend([
                ("p_bias", ParamVal::Buf(2)),
                ("p_acc_in", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_batch", ParamVal::U32(batch as u32)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(m as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ]);
            let buffers = vec![
                bf16_bytes(&ba),
                bf16_bytes(&bb),
                to_f32_bytes(&bbias),
                to_f32_bytes(&bacc),
                vec![0u8; batch * m * m * 4],
            ];
            let grid = [1, 1, batch as u32];
            let res = run_ptx_grid_3d(&gk.ptx_text, grid, gk.threads_per_block, gk.smem_bytes, &params, buffers);
            let got = read_f32s(&res.buffers[4]);
            for b in 0..batch {
                for r in 0..m {
                    for c in 0..m {
                        let at = (b * m + r) * m + c;
                        let mut exp = (bbias[b * m + c] + bacc[at]) as f64;
                        for kk in 0..k {
                            let (row, col) = ((b * m + r) * k, (b * m + c) * k);
                            exp += (ba[row + kk] as f64) * (bb[col + kk] as f64);
                        }
                        assert!(
                            (got[at] as f64 - exp).abs() < 1e-3,
                            "{target_sm} BatchedGemm mismatch at ({b},{r},{c}): got {} vs {exp}",
                            got[at]
                        );
                    }
                }
            }
        }
    }

    #[test]

    fn witness_grouped_gmm_and_tgmm_blackwell_2cta_cluster_multicast() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::SwigluPacked,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 1024,
            n: 256,
            k: 128,
            groups: 4,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: true,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let gmm_plan = derive_gemm_plan(gmm_req, b300).unwrap();
        assert!(gmm_plan.uses_cta_group_2);
        assert_eq!((gmm_plan.tile_m, gmm_plan.cluster_ctas), (256, 2));
        let gmm_k = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm103a,
        req: gmm_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert_eq!(gmm_k.formal_abi.required_cluster, [2, 1, 1]);
        assert!(gmm_k.ptx_text.contains("tcgen05.mma.cta_group::2"));
        assert!(gmm_k.ptx_text.contains("multicast::cluster"));
        assert!(gmm_k.ptx_text.contains(".reqnctapercluster 2, 1, 1"));

        // A pair asked for: rows that lie take one CTA's tiles unasked.
        let tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            epilogue: GemmEpilogue::Plain,
            output_dtype: GemmOutputDType::F32,
            m: 2048,
            n: 256,
            k: 128,
            groups: 4,
            requested_tile_m: 256,
            ..gmm_req
        };
        let tgmm_plan = derive_gemm_plan(tgmm_req, b300).unwrap();
        assert!(tgmm_plan.uses_cta_group_2);
        assert_eq!((tgmm_plan.tile_m, tgmm_plan.cluster_ctas), (256, 2));
        let tgmm_k = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm103a,
        req: tgmm_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert_eq!(tgmm_k.formal_abi.required_cluster, [2, 1, 1]);
        assert!(tgmm_k.ptx_text.contains("tcgen05.mma.cta_group::2"));
        assert!(tgmm_k.ptx_text.contains("multicast::cluster"));
        assert!(tgmm_k.ptx_text.contains(".reqnctapercluster 2, 1, 1"));
    }

    /// A B300 kernel gradient whose rows lie MN-major in its stages, gathered or not, multiplies one CTA's 128 x 256
    /// tiles; one narrower than 256 columns takes 128, and one asking for 256 rows a tile pairs.
    #[test]
    fn a_kernel_gradient_whose_rows_lie_mn_major_multiplies_one_ctas_wide_tiles() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 8192,
            n: 2048,
            k: 512,
            groups: 32,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let plan = derive_gemm_plan(req, b300).unwrap();
        assert_eq!((plan.tile_m, plan.tile_n, plan.cluster_ctas, plan.uses_cta_group_2), (128, 256, 1, false));
        let narrow = derive_gemm_plan(GemmPlanRequest { k: 192, ..req }, b300).unwrap();
        assert_eq!((narrow.tile_m, narrow.tile_n, narrow.uses_cta_group_2), (128, 128, false));
        let gathered =
            derive_gemm_plan(GemmPlanRequest { gather_mode: GemmGatherMode::GatheredSteps, ..req }, b300).unwrap();
        assert_eq!(
            (gathered.tile_m, gathered.tile_n, gathered.cluster_ctas, gathered.uses_cta_group_2),
            (128, 256, 1, false)
        );
        let paired = derive_gemm_plan(
            GemmPlanRequest { gather_mode: GemmGatherMode::GatheredSteps, requested_tile_m: 256, ..req },
            b300,
        )
        .unwrap();
        assert!(paired.uses_cta_group_2);
    }

    #[test]
    fn row_20390_r15_chained_gemm_four_outputs_non_first_widest_emulated() {
        let (m, k) = (64usize, 64usize);
        let widths = [32usize, 64, 32, 96];
        let mk_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (seed + 5) + seed) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        let x = mk_mat(m, k, 1);
        let ws: Vec<Vec<f32>> = widths.iter().enumerate().map(|(p, &n)| mk_mat(n, k, 2 + p)).collect();
        let to_bf16_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|&f| f32_to_bf16(f).to_le_bytes()).collect()
        };
        let tensor_map = |target_sm: TargetSm, gk: &GeneratedKernel, arg: usize, buf: usize, [batches, rows, cols]: [usize; 3]| {
            let tma = &gk.formal_abi.tma_expectations[arg];
            let (box_cols, box_rows) = (tma.box_dim[0], tma.box_dim[1]);
            let (rows, cols, elem_bytes) = (rows as u32, cols as u32, 2);
            let map = if tma.rank == 3 {
                ParamVal::Tma3d { buf, batches: batches as u32, rows, cols, box_rows, box_cols, elem_bytes }
            } else {
                ParamVal::Tma2d { buf, rows, cols, box_rows, box_cols, elem_bytes }
            };
            if matches!(target_sm, TargetSm::Sm120a) {
                ParamVal::Swizzled(Box::new(map), tma.swizzle)
            } else {
                map
            }
        };
        let buf2 = |dt: BufferDType, d0: usize, d1: usize| crate::codegen::tma::BufferContract {
            dtype: dt,
            rank: 2,
            dims: [d0 as u64, d1 as u64, 0, 0, 0],
        };
        for target_sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            let spec = ChainedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                num_outputs: 4,
                m: m as u32,
                k: k as u32,
                n_dims: widths.iter().map(|&n| n as u32).collect(),
                has_bias: false,
                uses_pdl: false,
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let planned = plan_chained_gemm_with_facts(&spec, facts).unwrap();
            let lp = planned.launch_plan.unwrap();
            let gk = emit_chained_gemm_ptx(spec).unwrap();
            let mut arg_contracts = vec![buf2(BufferDType::Bf16, m, k)];
            let mut ret_contracts = Vec::with_capacity(widths.len());
            for &n in &widths {
                arg_contracts.push(buf2(BufferDType::Bf16, n, k));
                ret_contracts.push(buf2(BufferDType::F32, m, n));
            }
            let certified = gk
                .formal_abi
                .eval_launch(target_sm, &arg_contracts, &ret_contracts, &[], None)
                .unwrap();
            let [gx, gy, gz] = certified.grid();
            assert_eq!(gz, 1);
            let max_n = *widths.iter().max().unwrap();
            assert_eq!(
                gx,
                max_n.div_ceil(lp.tile_n as usize) as u32,
                "{target_sm:?} formal_abi.eval_launch grid.x must cover widest non-first output {max_n}"
            );
            assert_eq!(gy, m.div_ceil(lp.tile_m as usize) as u32);
            if gk.uses_tma {
                assert_eq!(gk.formal_abi.tma_expectations.len(), 1 + widths.len());
                let want_swz = crate::codegen::abi::swizzle_mode_to_tma_swizzle(lp.swizzle);
                for tma in &gk.formal_abi.tma_expectations {
                    assert_eq!(tma.swizzle, want_swz);
                }
            }
            let mut params = Vec::new();
            if gk.uses_tma {
                params.push(("tmap_x", tensor_map(target_sm, &gk, 0, 0, [1, m, k])));
                for (p, &n) in widths.iter().enumerate() {
                    params.push((
                        Box::leak(format!("tmap_w{p}").into_boxed_str()),
                        tensor_map(target_sm, &gk, 1 + p, 1 + p, [1, n, k]),
                    ));
                }
            } else {
                params.push(("p_x", ParamVal::Buf(0)));
                for p in 0..widths.len() {
                    params.push((Box::leak(format!("p_w{p}").into_boxed_str()), ParamVal::Buf(1 + p)));
                }
            }
            for p in 0..widths.len() {
                params.push((Box::leak(format!("p_out{p}").into_boxed_str()), ParamVal::Buf(5 + p)));
            }
            params.push(("p_m", ParamVal::U32(m as u32)));
            params.push(("p_k", ParamVal::U32(k as u32)));
            for (p, &n) in widths.iter().enumerate() {
                params.push((Box::leak(format!("p_n{p}").into_boxed_str()), ParamVal::U32(n as u32)));
            }
            let mut bufs = vec![to_bf16_bytes(&x)];
            for w in &ws {
                bufs.push(to_bf16_bytes(w));
            }
            for &n in &widths {
                bufs.push(vec![0u8; m * n * 4]);
            }
            let res = run_ptx_grid(&gk.ptx_text, [gx, gy], gk.threads_per_block, gk.smem_bytes, &params, bufs);
            for (p, &n) in widths.iter().enumerate() {
                let got = read_f32s(&res.buffers[5 + p]);
                for r in 0..m {
                    for c in 0..n {
                        let exp: f32 = (0..k).map(|kk| x[r * k + kk] * ws[p][c * k + kk]).sum();
                        assert!(got[r * n + c].is_finite(), "non-finite at out {p} ({r},{c})");
                        assert!(
                            (got[r * n + c] - exp).abs() < 1e-2,
                            "{target_sm:?} 4-out non-first-widest out {p} mismatch at ({r},{c}): got {} vs {exp}",
                            got[r * n + c]
                        );
                    }
                }
            }
        }

        // Derived tile-width fitting (no hardcoded 192 cutoff): P=13 Hopper BF16 fits cleanly at tile_n=16.
        let p13_widths: Vec<u32> = (0..13).map(|i| if i == 10 { 64 } else { 32 }).collect();
        let p13_spec = ChainedGemmSpec {
            target_sm: TargetSm::Sm90a,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            num_outputs: 13,
            m: 64,
            k: 64,
            n_dims: p13_widths.clone(),
            has_bias: false,
            uses_pdl: false,
        };
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let p13_plan = plan_chained_gemm_with_facts(&p13_spec, h100).unwrap();
        assert_eq!(p13_plan.launch_plan.unwrap().tile_n, 16);
        let p13_gk = emit_chained_gemm_ptx(p13_spec).unwrap();
        let mut p13_args = vec![buf2(BufferDType::Bf16, 64, 64)];
        let mut p13_rets = Vec::with_capacity(13);
        for &w in &p13_widths {
            p13_args.push(buf2(BufferDType::Bf16, w as usize, 64));
            p13_rets.push(buf2(BufferDType::Bf16, 64, w as usize));
        }
        let p13_grid = p13_gk
            .formal_abi
            .eval_launch(TargetSm::Sm90a, &p13_args, &p13_rets, &[], None)
            .unwrap()
            .grid();
        assert_eq!(p13_grid, [4, 1, 1]);
    }
}
