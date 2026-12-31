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
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole,
    FormalScratchSpec, FormalTmaExpectation, GridDimRule, ScalarParamRule, ScratchFactor,
    derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::{
    self, CopyAtom, MmaAtom, Tcgen05A, Tcgen05Collector, Tcgen05LdShape, Tcgen05Operands,
    TmaClusterMode, TmaCopyMode, WgmmaA,
};
use crate::codegen::gemm::persistent::SplitPair;
use crate::codegen::prefetch::{
    Copies, SplitBarriers, StepRing, emit_producer, emit_shared_ring, emit_split_ring,
    insert_tmem_free, one_tile, with_ring_registers,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    PlannedGemmKernel, StageLayout, TileRowSource, TmaLoadCluster, emit_epilogue_elem_f32,
    emit_epilogue_load_f32, emit_epilogue_store_f32, emit_mma_sync_quad, emit_pdl_consumer_exit,
    emit_stage_kn_b_tile_to_smem, emit_stage_rowmajor_tile_to_smem, emit_tma_kn_b_atoms,
    epilogue_side_elem_bytes, legalize_gemm_aux_request, legalize_gemm_isa_request,
    smem_offset_expr, tcgen05_tile_spec,
};
use crate::codegen::gemm::plan::{
    BatchedSplitPolicy, GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan,
    GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmScaleMode, RawOperand,
    batched_mn_swizzles, derive_batched_gemm_plan, derive_gemm_plan, next_tmem_pow2,
    raw_operand_bytes,
};
use crate::codegen::gemm::ring::{
    BlackwellWarpSmem, CoalescedAdd, WsRing, emit_blackwell_smem_coalesced_stores,
    emit_coalesced_row_stores,
};
use crate::codegen::sync_check::Ring;
use crate::codegen::gemm::staging::{Staging, stage_atom_bytes, stage_lbo_sbo};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl,
    PtxType, SwizzleMode, checked_align_up, emit_tcgen05_local_row_map, encode_smem_matrix_desc,
    encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets,
    swizzle_mn_major_lbo_sbo,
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
        let dst = smem_offset_expr(dst_base_reg, dst_extra_off + atom * atom_tile_bytes);
        let mode = TmaCopyMode::Load { bar: bar_reg, cluster: TmaClusterMode::Local };
        if let Some(breg) = batch_reg {
            cute::emit_tma_copy(body, 3, mode, &dst, tmap_reg, &["%r_kcur", row_reg, breg]);
        } else {
            cute::emit_tma_copy(body, 2, mode, &dst, tmap_reg, &["%r_kcur", row_reg]);
        }
    }
}

fn emit_spec_tmem_ld(body: &mut Vec<String>, tcol_off: u32, width: u32, drained: &mut usize) {
    let regs: Vec<String> = (0..width).map(|i| format!("%f{i}")).collect();
    let refs: Vec<&str> = regs.iter().map(String::as_str).collect();
    body.push(format!("add.u32 %r_tcol, %r_wbase, {tcol_off};"));
    cute::emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_tcol");
    cute::emit_tcgen05_wait_ld(body);
    *drained = body.len();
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

/// Architecture-independent tile contraction contract shared by SYRK (`p = 1`), Chained (`p >= 2`),
/// and 3D Batched (`p = 1`, `batch_coord = Some("%r_b")`) GEMM emitters.
struct SpecContract {
    banner: &'static str,
    dtype: MmaDType,
    plan: GemmLaunchPlan,
    uses_pdl: bool,
    a_tmap: &'static str,
    a_ptr: &'static str,
    b_tmaps: Vec<String>,
    b_ptrs: Vec<String>,
    b_row_lims: Vec<String>,
    batch_coord: Option<&'static str>,
    b_batch_coord: Option<&'static str>,
    has_early_exit: bool,
    stage_prefix_a: &'static str,
    stage_prefix_b: &'static str,
    a_km: bool,
    b_kn: bool,
    a_km_swz: Option<SwizzleMode>,
    b_kn_swz: Option<SwizzleMode>,
    split_k: bool,
    refills: bool,
}

#[derive(Default)]
struct SpecExtraRegs {
    preds: Vec<String>,
    b32s: Vec<String>,
    u32s: Vec<String>,
    u64s: Vec<String>,
    f32s: Vec<String>,
}

fn push_unique(dst: &mut Vec<String>, items: impl IntoIterator<Item = String>) {
    for item in items {
        if !dst.contains(&item) {
            dst.push(item);
        }
    }
}

fn emit_kbytes(body: &mut Vec<String>, dtype: MmaDType) {
    let shift = k_shift_for(dtype);
    if shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }
}

fn spec_staging(cfg: &SpecContract, a_bytes: u32, b_bytes: u32) -> Staging<'_> {
    let mut operands: Vec<(&str, &str, u32, u32)> = Vec::with_capacity(1 + cfg.b_row_lims.len());
    operands.push(("%r_arow", "%r_M", cfg.plan.tile_m, 0));
    for (p, lim) in cfg.b_row_lims.iter().enumerate() {
        operands.push(("%r_bcol", lim.as_str(), cfg.plan.tile_n, a_bytes + (p as u32) * b_bytes));
    }
    let tx_bytes = a_bytes + b_bytes * (cfg.b_row_lims.len() as u32);
    if !cfg.a_km && !cfg.b_kn {
        return Staging::of_tile(cfg.dtype, cfg.plan, tx_bytes, &operands);
    }
    let mut staging = Staging::new(
        cfg.dtype,
        cfg.plan.tile_k,
        "%r_K",
        cfg.b_kn.then_some(cfg.b_row_lims[0].as_str()),
        cfg.plan.stages,
        false,
        tx_bytes,
    );
    if cfg.a_km {
        staging = staging.with_m_minor("%r_M", "%r_arow");
    }
    if cfg.b_kn {
        staging = staging.with_n_col("%r_bcol");
    }
    if !cfg.plan.uses_tma {
        if cfg.a_km {
            staging.add_m_minor("%rd_sg_base0", cfg.plan.tile_m, 0, cfg.a_km_swz, cfg.plan.swizzle, "S0");
        } else {
            let source = TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" };
            staging.add_k_minor("%rd_sg_base0", source, cfg.plan.tile_m, 0, cfg.plan.swizzle, "S0", None);
        }
        if cfg.b_kn {
            staging.add_n_minor(
                ("%rd_sg_base1", None),
                cfg.plan.tile_n,
                false,
                a_bytes,
                cfg.b_kn_swz,
                cfg.plan.swizzle,
                None,
            );
        } else {
            let source = TileRowSource::Direct { base_row: "%r_bcol", row_lim: cfg.b_row_lims[0].as_str() };
            staging.add_k_minor("%rd_sg_base1", source, cfg.plan.tile_n, a_bytes, cfg.plan.swizzle, "S1", None);
        }
    }
    staging
}

/// Emits the TMA tile loads for A and all B weights in `build_spec_blackwell` and `build_spec_hopper`.
fn emit_spec_tma_load(
    body: &mut Vec<String>,
    cfg: &SpecContract,
    a_bytes: u32,
    b_bytes: u32,
    sbase: &str,
    bar: &str,
) {
    let plan = cfg.plan;
    if let Some(a_swz) = cfg.a_km_swz {
        emit_tma_kn_b_atoms(
            body, cfg.dtype, a_swz, plan.tile_k, plan.tile_m, cfg.a_tmap, sbase,
            "%r_arow", "%r_kcoord", cfg.batch_coord, ("", "0"), bar, false, TmaLoadCluster::Local,
        );
    } else {
        emit_single_tma_atoms(
            body, cfg.dtype, plan.swizzle, plan.tile_k, plan.tile_m,
            cfg.a_tmap, sbase, 0, "%r_kcoord", "%r_arow", cfg.batch_coord, bar,
        );
    }
    for (p, b_tmap) in cfg.b_tmaps.iter().enumerate() {
        let b_off = a_bytes + (p as u32) * b_bytes;
        if let Some(b_swz) = cfg.b_kn_swz {
            body.push(format!("add.u32 %r_bbase, {sbase}, {b_off};"));
            emit_tma_kn_b_atoms(
                body, cfg.dtype, b_swz, plan.tile_k, plan.tile_n, b_tmap, "%r_bbase",
                "%r_bcol", "%r_kcoord", cfg.b_batch_coord, ("", "0"), bar, false, TmaLoadCluster::Local,
            );
        } else {
            emit_single_tma_atoms(
                body, cfg.dtype, plan.swizzle, plan.tile_k, plan.tile_n,
                b_tmap, sbase, b_off,
                "%r_kcoord", "%r_bcol", cfg.b_batch_coord, bar,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn planned_spec_kernel(
    target_sm: TargetSm,
    isa_plan: crate::codegen::legalize::LegalizedIsaPlan,
    plan: GemmLaunchPlan,
    exec_family: NvidiaIsaFamily,
    b_kn_swz: Option<SwizzleMode>,
    formal_abi: FormalKernelAbi,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PlannedGemmKernel {
    let (tmem_columns, threads_per_block) = (plan.tmem_columns, plan.threads_per_block);
    PlannedGemmKernel {
        target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family,
        b_kn_swz,
        tmem_columns,
        threads_per_block,
        formal_abi,
        kernel_name,
        params,
    }
}

/// Builds the `PtxKernel` and shared register banks for Blackwell and Hopper specialized harnesses.
#[allow(clippy::too_many_arguments)]
fn finish_spec_kernel(
    cfg: &SpecContract,
    kernel_name: String,
    params: Vec<PtxParam>,
    preds: Vec<String>,
    b32s: Vec<String>,
    base_u32s: &[&str],
    extra: SpecExtraRegs,
    f_acc_count: u32,
    staging: &Staging<'_>,
    with_ring: bool,
    min_cta: u32,
    body: crate::codegen::inst::PtxBody,
) -> PtxKernel {
    let mut u32s: Vec<String> = base_u32s.iter().map(|&s| s.to_owned()).collect();
    if cfg.plan.uses_tma && (cfg.a_km_swz.is_some() || cfg.b_kn_swz.is_some()) {
        push_unique(&mut u32s, ["%r_bcol_u".into(), "%r_bbase".into()]);
    }
    push_unique(&mut u32s, extra.u32s);
    let mut u64s: Vec<String> = [cfg.a_tmap, "%rd_smem", "%rd_ep_off", "%rd_ep_ptr"]
        .into_iter().map(String::from).collect();
    push_unique(&mut u64s, cfg.b_tmaps.iter().cloned());
    push_unique(&mut u64s, extra.u64s);
    let mut f32s: Vec<String> = vec!["%f_ep_tmp".into()];
    push_unique(&mut f32s, extra.f32s);
    let mut decls = vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: preds },
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::Named { ty: PtxType::B32, names: b32s },
        PtxRegDecl::Named { ty: PtxType::U32, names: u32s },
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::Named { ty: PtxType::U64, names: u64s },
        PtxRegDecl::bank(PtxType::F32, "%f", f_acc_count),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32s },
    ];
    if with_ring {
        decls = with_ring_registers(decls);
    }
    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([cfg.plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(min_cta.max(1)),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(decls),
        body,
    }
}

fn emit_spec_prologue_tail(
    body: &mut Vec<String>,
    cfg: &SpecContract,
    staging: &Staging,
    emit_prologue: impl FnOnce(&mut Vec<String>, &Staging),
) {
    let plan = cfg.plan;
    body.push(cfg.banner.into());
    if cfg.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_prologue(body, staging);
    staging.emit_setup(body);
    if let Some(batch) = cfg.batch_coord {
        let b_batch = cfg.b_batch_coord.unwrap_or(batch);
        staging.emit_batch(body, &[(batch, "%r_M"), (b_batch, cfg.b_row_lims[0].as_str())]);
    }
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    body.push("mov.u32 %r_tid, %tid.x;".into());
}

/// Precomputes the `(a_off, b_off)` SMEM byte offsets for every `(ks, panel)` step of a
/// specialized K-subtile loop so `build_spec_blackwell` and `build_spec_hopper` share
/// `ir::emit_smem_desc_steps` directly.
#[allow(clippy::too_many_arguments)]
fn spec_ab_offsets(
    k_subtiles: u32,
    p_cnt: usize,
    k_step: u32,
    tile_mn: (u32, u32),
    ab_bytes: (u32, u32),
    atom_bytes: u32,
    k_sub_stride_bytes: u32,
    mn_atoms: (Option<u32>, Option<u32>),
) -> Vec<(u32, u32)> {
    let mut offsets = Vec::with_capacity((k_subtiles as usize) * p_cnt);
    for ks in 0..k_subtiles {
        let a_off = mn_atoms.0.map_or_else(
            || tma_atom_subtile_offset(tile_mn.0, atom_bytes, k_sub_stride_bytes, ks),
            |ab| ks * k_step * ab,
        );
        let b_sub = mn_atoms.1.map_or_else(
            || tma_atom_subtile_offset(tile_mn.1, atom_bytes, k_sub_stride_bytes, ks),
            |ab| ks * k_step * ab,
        );
        for p in 0..p_cnt {
            offsets.push((a_off, ab_bytes.0 + (p as u32) * ab_bytes.1 + b_sub));
        }
    }
    offsets
}

/// Shared Blackwell `tcgen05` 1-CTA tile-contraction harness for SYRK, Chained, and Batched GEMMs.
#[allow(clippy::too_many_arguments)]
fn build_spec_blackwell(
    cfg: &SpecContract,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    extra: SpecExtraRegs,
    emit_prologue: impl FnOnce(&mut Vec<String>, &Staging),
    emit_epilogue: impl FnOnce(&mut Vec<String>, &mut usize),
) -> PtxKernel {
    let plan = cfg.plan;
    let p_cnt = cfg.b_tmaps.len();
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = cfg.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = cfg.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes * (p_cnt as u32);
    let (stage_stride, stages) = (plan.stage_stride_bytes, plan.stages);
    let (k_unit, tc_kind, tc_tiled, idesc) = tcgen05_tile_spec(
        cfg.dtype, 1, tile_m, tile_n, false, cfg.a_km_swz.is_some(), cfg.b_kn_swz.is_some(),
    );
    let k_minor_desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let mn_major_desc = |swz: SwizzleMode| {
        let (lbo, sbo) = swizzle_mn_major_lbo_sbo(swz, tile_k);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, swz)
    };
    let desc_a = cfg.a_km_swz.map_or_else(|| k_minor_desc(tile_m), mn_major_desc);
    let desc_b = cfg.b_kn_swz.map_or_else(|| k_minor_desc(tile_n), mn_major_desc);
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = cfg.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(cfg.dtype, plan.swizzle, tile_k);
    let a_mn_atom_bytes = cfg.a_km_swz.map(|swz| stage_atom_bytes(cfg.dtype, swz, tile_m));
    let b_mn_atom_bytes = cfg.b_kn_swz.map(|swz| stage_atom_bytes(cfg.dtype, swz, tile_n));
    let staging = spec_staging(cfg, a_bytes, b_bytes);

    let mut body = Vec::with_capacity(300);
    let mut drained = 0;
    emit_spec_prologue_tail(&mut body, cfg, &staging, emit_prologue);
    if cfg.split_k {
        body.extend([
            format!("div.u32 %r_kper, %r_kt, {};", plan.splits),
            format!("rem.u32 %r_krem, %r_kt, {};", plan.splits),
            "min.u32 %r_kstart, %r_sp, %r_krem;".into(),
            "mad.lo.u32 %r_kstart, %r_sp, %r_kper, %r_kstart;".into(),
            "setp.lt.u32 %p_kempty, %r_sp, %r_krem;".into(),
            "selp.u32 %r_kt, 1, 0, %p_kempty;".into(),
            "add.u32 %r_kt, %r_kt, %r_kper;".into(),
            "setp.eq.u32 %p_kempty, %r_kt, 0;".into(),
            "@%p_kempty bra L_EXIT;".into(),
        ]);
    }
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    staging.emit_ring_start(&mut body, plan);
    body.push("tcgen05.fence::before_thread_sync;".into());
    body.push("bar.sync 0;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());

    let ring =
        StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: cfg.refills };
    let bars = SplitBarriers { loaded: "%r_tma_bars", freed: "%r_mma_bars", done: "%r_done", pair: None };
    let load = |body: &mut Vec<String>, step: &str, _: &str| {
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        if cfg.split_k {
            body.push(format!("add.u32 %r_kcoord, %r_kstart, {step};"));
            body.push(format!("mul.lo.u32 %r_kcoord, %r_kcoord, {tile_k};"));
        } else {
            body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
        }
        emit_spec_tma_load(body, cfg, a_bytes, b_bytes, "%r_sbase", "%r_tma_bar");
    };
    let product = |body: &mut Vec<String>| {
        body.push(format!("mov.u32 %r_idesc, {idesc};"));
        let offsets = spec_ab_offsets(
            k_subtiles, p_cnt, k_unit, (tile_m, tile_n), (a_bytes, b_bytes), atom_bytes,
            k_sub_stride_bytes, (a_mn_atom_bytes, b_mn_atom_bytes),
        );
        crate::codegen::ir::emit_smem_desc_steps(
            body, "%r_sbase", None, (desc_a, desc_b), &offsets, |body, idx, da, db| {
                let ks = idx / (p_cnt as u32);
                let p = (idx as usize) % p_cnt;
                if p == 0 {
                    if ks == 0 {
                        body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
                    } else if ks == 1 {
                        body.push("setp.eq.u32 %p_acc, %r_kidx, %r_kidx;".into());
                    }
                }
                let tmem_dst = if p_cnt == 1 {
                    "%r_tmem_base"
                } else {
                    let tmem_off = (p as u32) * tile_n;
                    if tmem_off == 0 {
                        body.push("mov.u32 %r_tmem_p, %r_tmem_base;".into());
                    } else {
                        body.push(format!("add.u32 %r_tmem_p, %r_tmem_base, {tmem_off};"));
                    }
                    "%r_tmem_p"
                };
                // Reuse shared `A` across `P >= 2` chained projections via Blackwell's hardware
                // A-collector buffer (`fill -> use* -> lastuse`), cutting A SMEM reads by `P`×.
                let collector = if p_cnt > 1 {
                    Some(if p == 0 {
                        Tcgen05Collector::AFill
                    } else if p + 1 < p_cnt {
                        Tcgen05Collector::AUse
                    } else {
                        Tcgen05Collector::ALastUse
                    })
                } else {
                    None
                };
                cute::emit_tcgen05_mma(body, tc_tiled, Tcgen05Operands {
                    pred: None, d_tmem: tmem_dst, a: Tcgen05A::SmemDesc(da), b_desc: db,
                    idesc_reg: "%r_idesc", acc_pred: "%p_acc", scale_tmem: None, kind: tc_kind, collector,
                });
            },
        );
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
    emit_epilogue(&mut body, &mut drained);

    insert_tmem_free(&mut body, drained, ("%r_tmem_base", plan.tmem_columns), 1, "%p_w0");
    body.push("L_EXIT:".into());
    if cfg.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut preds: Vec<String> = [
        "%p_w0", "%p_t0", "%p_kdone", "%p_wait", "%p_acc", "%p_wrap",
        "%p_row_ok", "%p_m_ok", "%p_col_ok", "%p_store",
    ].into_iter().map(String::from).collect();
    push_unique(&mut preds, extra.preds);
    let mut b32s: Vec<String> = ["%r_idesc", "%r_tmem_base", "%b_qf16x2"]
        .into_iter().map(String::from).collect();
    if p_cnt > 1 {
        push_unique(&mut b32s, ["%r_tmem_p".into()]);
    }
    push_unique(&mut b32s, extra.b32s);
    let extra_tail = SpecExtraRegs { preds: Vec::new(), b32s: Vec::new(), ..extra };
    const BW_U32S: &[&str] = &[
        "%r_nt", "%r_mt", "%r_M", "%r_K", "%r_kt", "%r_tid", "%r_warp", "%r_smem",
        "%r_tma_bars", "%r_mma_bars", "%r_taddr", "%r_arow", "%r_bcol",
        "%r_stage", "%r_par", "%r_kidx", "%r_sbase", "%r_boff", "%r_tma_bar",
        "%r_mma_bar", "%r_kcoord", "%r_kcur", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_lrow",
        "%r_grow", "%r_tmp", "%r_wbase", "%r_tcol", "%r_gcol", "%r_cvt",
    ];
    let min_cta = super::epilogue::blackwell_min_cta_per_sm(plan, facts);
    finish_spec_kernel(cfg, kernel_name, params, preds, b32s, BW_U32S, extra_tail, 16, &staging, true, min_cta, body.into())
}

/// Shared Hopper warp-specialized WGMMA tile-contraction harness for SYRK, Chained, and Batched GEMMs.
#[allow(clippy::too_many_arguments)]
fn build_spec_hopper(
    cfg: &SpecContract,
    kernel_name: String,
    params: Vec<PtxParam>,
    extra: SpecExtraRegs,
    emit_prologue: impl FnOnce(&mut Vec<String>, &Staging),
    emit_epilogue: impl FnOnce(&mut Vec<String>, u32, u32),
) -> PtxKernel {
    let plan = cfg.plan;
    let p_cnt = cfg.b_tmaps.len();
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = cfg.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = cfg.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes * (p_cnt as u32);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let (prod_dec, cons_inc) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let k_minor_desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let mn_major_desc = |swz: SwizzleMode| {
        let (lbo, sbo) = swizzle_mn_major_lbo_sbo(swz, tile_k);
        encode_smem_matrix_desc(0, lbo, sbo, 0, swz)
    };
    let desc_a = cfg.a_km_swz.map_or_else(|| k_minor_desc(tile_m), mn_major_desc);
    let desc_b = cfg.b_kn_swz.map_or_else(|| k_minor_desc(tile_n), mn_major_desc);
    let wk = cfg.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = cfg.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let row_bytes = cfg.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = stage_atom_bytes(cfg.dtype, plan.swizzle, tile_k);
    let a_mn_atom_bytes = cfg.a_km_swz.map(|swz| stage_atom_bytes(cfg.dtype, swz, tile_m));
    let b_mn_atom_bytes = cfg.b_kn_swz.map(|swz| stage_atom_bytes(cfg.dtype, swz, tile_n));
    let staging = spec_staging(cfg, a_bytes, b_bytes);
    let cwg_a_stride = if cfg.a_km_swz.is_some() { 64 * row_bytes } else { 64 * atom_bytes };
    let acc_per_p = tile_n / 2;
    let total_acc = acc_per_p * (p_cnt as u32);
    let n_groups = tile_n / 8;

    let mut body = Vec::with_capacity(300);
    emit_spec_prologue_tail(&mut body, cfg, &staging, emit_prologue);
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
        emit_spec_tma_load(body, cfg, a_bytes, b_bytes, sbase, bar);
    }));
    let a_cwg_reg = crate::codegen::ir::emit_hopper_consumer_entry(
        &mut body,
        cons_inc,
        consumer_wgs,
        cwg_a_stride,
        true,
    );
    for fi in 0..total_acc {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let wgmma_atom = MmaAtom::wgmma(cute::mma_operand_type(cfg.dtype), tile_n, wk);
    WsRing::start(&mut body);
    let multiply = |body: &mut Vec<String>, _kidx: &str, _sbase: &str| {
        let offsets = spec_ab_offsets(
            k_subtiles, p_cnt, wk, (tile_m, tile_n), (a_bytes, b_bytes), atom_bytes,
            k_sub_stride_bytes, (a_mn_atom_bytes, b_mn_atom_bytes),
        );
        crate::codegen::ir::emit_smem_desc_steps(
            body, "%r_sbase", a_cwg_reg, (desc_a, desc_b), &offsets, |body, idx, da, db| {
                let p = (idx as usize) % p_cnt;
                cute::emit_wgmma_atom(
                    body,
                    wgmma_atom,
                    cfg.dtype,
                    WgmmaA::SmemDesc(da),
                    db,
                    "%f",
                    (p as u32) * acc_per_p,
                    true,
                    cfg.a_km_swz.is_some(),
                    cfg.b_kn_swz.is_some(),
                );
            },
        );
    };
    rings.push(ws.consume_wgmma(&mut body, false, None, multiply));

    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    emit_epilogue(&mut body, acc_per_p, n_groups);
    emit_pdl_consumer_exit(&mut body, cfg.uses_pdl, consumer_threads);
    if cfg.has_early_exit {
        body.push("L_EARLY_EXIT:".into());
        if cfg.uses_pdl {
            body.push("bar.sync 0;".into());
            body.push("griddepcontrol.launch_dependents;".into());
        }
        body.push("ret;".into());
    }

    let mut preds: Vec<String> = [
        "%p_t0", "%p_rel", "%p_prod", "%p_kdone", "%p_pre", "%p_wait", "%p_held", "%p_wrap",
        "%p_not_pre", "%p_flip", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store",
    ].into_iter().map(String::from).collect();
    push_unique(&mut preds, extra.preds);
    let mut b32s: Vec<String> = vec!["%b_qf16x2".into()];
    push_unique(&mut b32s, extra.b32s);
    let extra_tail = SpecExtraRegs { preds: Vec::new(), b32s: Vec::new(), ..extra };
    const HOP_U32S: &[&str] = &[
        "%r_nt", "%r_mt", "%r_M", "%r_K", "%r_kt", "%r_arow", "%r_bcol", "%r_tid",
        "%r_wg", "%r_smem", "%r_full_bars", "%r_empty_bars", "%r_stage", "%r_epar",
        "%r_par", "%r_pbar", "%r_psbase", "%r_kidx", "%r_boff", "%r_hoff", "%r_fbar", "%r_ebar",
        "%r_sbase", "%r_kcoord", "%r_kcur", "%r_cwg", "%r_cwg_a", "%r_twg", "%r_w4",
        "%r_ln", "%r_grp", "%r_lquad", "%r_pr", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_gr0", "%r_gr1",
        "%r_gc0", "%r_gcol", "%r_cvt",
    ];
    let checked = crate::codegen::sync_check::checked(body, &rings);
    finish_spec_kernel(cfg, kernel_name, params, preds, b32s, HOP_U32S, extra_tail, total_acc, &staging, false, 1, checked)
}

/// Shared Ampere/Ada/SM120 2x2 warp-grid `mma.sync` tile-contraction harness for SYRK, Chained, and Batched GEMMs.
#[allow(clippy::too_many_arguments)]
fn build_spec_mma_sync(
    cfg: &SpecContract,
    kernel_name: String,
    params: Vec<PtxParam>,
    extra: SpecExtraRegs,
    emit_prologue: impl FnOnce(&mut Vec<String>),
    emit_epilogue: impl FnOnce(&mut Vec<String>, u32, u32, u32),
) -> PtxKernel {
    let plan = cfg.plan;
    let p_cnt = cfg.b_tmaps.len();
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let warp_m = tile_m / 2;
    let warp_n = tile_n / 2;
    let m_atoms = warp_m / 16;
    let n_atoms = warp_n / 8;
    let acc_per_p = m_atoms * n_atoms * 4;
    let total_acc = acc_per_p * (p_cnt as u32);
    let a_bytes = cfg.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = cfg.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = cfg.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes * (p_cnt as u32);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let k_step = cfg.dtype.mma_sync_k();
    let k_subtiles = (tile_k / k_step).max(1);
    let k_sub_bytes = cfg.dtype.checked_tile_bytes(k_step).unwrap_or(16);
    let atom_bytes = if plan.uses_tma {
        tma_atom_bytes(cfg.dtype, plan.swizzle, tile_k)
    } else {
        row_bytes
    };
    let swizzle = if plan.uses_tma { plan.swizzle } else { SwizzleMode::None };

    let mut body = Vec::with_capacity(300);
    body.push(cfg.banner.into());
    if cfg.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_prologue(&mut body);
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
    for fi in 0..total_acc {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let ring =
        StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: cfg.refills };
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
                body, cfg.dtype, plan.swizzle, tile_k, tile_m,
                cfg.a_tmap, "%r_sbase", 0, "%r_kcoord", "%r_arow", cfg.batch_coord, "%r_fbar",
            );
            for (p, b_tmap) in cfg.b_tmaps.iter().enumerate() {
                emit_single_tma_atoms(
                    body, cfg.dtype, plan.swizzle, tile_k, tile_n,
                    b_tmap, "%r_sbase", a_bytes + (p as u32) * b_bytes,
                    "%r_kcoord", "%r_bcol", cfg.b_batch_coord, "%r_fbar",
                );
            }
        } else {
            if !cfg.a_km || !cfg.b_kn {
                body.push(format!("mul.lo.u32 %r_koff, {step}, {row_bytes};"));
            }
            if cfg.a_km || cfg.b_kn {
                body.push(format!("mul.lo.u32 %r_kcoord, {step}, {tile_k};"));
            }
            let a_tag = format!("{}_{suffix}", cfg.stage_prefix_a);
            if cfg.a_km {
                emit_stage_kn_b_tile_to_smem(
                    body, cfg.dtype, tile_m, tile_k, plan.threads_per_block, "%r_sbase", 0, cfg.a_ptr,
                    "%r_M", "%r_K", "%r_kcoord",
                    TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" }, false, &a_tag,
                );
            } else {
                emit_stage_rowmajor_tile_to_smem(
                    body, cfg.dtype, tile_m, tile_k, plan.threads_per_block, "%r_sbase", 0, cfg.a_ptr,
                    "%r_kbytes", "%r_koff",
                    TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" }, StageLayout::Rows,
                    &a_tag,
                );
            }
            for p in 0..p_cnt {
                let w_off = a_bytes + (p as u32) * b_bytes;
                let tag = if p_cnt == 1 {
                    format!("{}_{suffix}", cfg.stage_prefix_b)
                } else {
                    format!("{}{p}_{suffix}", cfg.stage_prefix_b)
                };
                if cfg.b_kn {
                    emit_stage_kn_b_tile_to_smem(
                        body, cfg.dtype, tile_n, tile_k, plan.threads_per_block, "%r_sbase", w_off,
                        &cfg.b_ptrs[p], &cfg.b_row_lims[p], "%r_K", "%r_kcoord",
                        TileRowSource::Direct { base_row: "%r_bcol", row_lim: &cfg.b_row_lims[p] },
                        false, &tag,
                    );
                } else {
                    emit_stage_rowmajor_tile_to_smem(
                        body, cfg.dtype, tile_n, tile_k, plan.threads_per_block, "%r_sbase", w_off,
                        &cfg.b_ptrs[p], "%r_kbytes", "%r_koff",
                        TileRowSource::Direct { base_row: "%r_bcol", row_lim: &cfg.b_row_lims[p] },
                        StageLayout::Rows, &tag,
                    );
                }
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
                let a_regs = ["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3"];
                cute::emit_ldmatrix(
                    body,
                    CopyAtom::LdMatrix { matrices: 4, transpose: false },
                    &a_regs,
                    "%r_aaddr",
                );
                if cfg.dtype == MmaDType::Tf32 {
                    crate::codegen::attention::emit_tf32_nearest(body, &a_regs);
                }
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
                        let b_regs = ["%r_fb0", "%r_fb1"];
                        cute::emit_ldmatrix(
                            body,
                            CopyAtom::LdMatrix { matrices: 2, transpose: false },
                            &b_regs,
                            "%r_baddr",
                        );
                        if cfg.dtype == MmaDType::Tf32 {
                            crate::codegen::attention::emit_tf32_nearest(body, &b_regs);
                        }
                        emit_mma_sync_quad(
                            body, cfg.dtype, "%f", acc_base + (mi * n_atoms + ni) * 4, 0, b_regs, false,
                        );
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
    emit_epilogue(&mut body, m_atoms, n_atoms, acc_per_p);
    body.push("L_EXIT:".into());
    if cfg.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut preds: Vec<String> = [
        "%p_t0", "%p_kdone", "%p_wait", "%p_wrap", "%p_v", "%p_r_in", "%p_k_in",
        "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store", "%p_tf_nan",
    ].into_iter().map(String::from).collect();
    push_unique(&mut preds, extra.preds);
    let mut b32s: Vec<String> = [
        "%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb", "%b_qf16x2",
    ].into_iter().map(String::from).collect();
    push_unique(&mut b32s, extra.b32s);
    let mut u32s: Vec<String> = [
        "%r_nt", "%r_mt", "%r_M", "%r_K", "%r_kbytes", "%r_kt", "%r_arow", "%r_bcol",
        "%r_tid", "%r_smem", "%r_t16", "%r_w", "%r_wmi", "%r_wni", "%r_wm", "%r_wn",
        "%r_ln", "%r_la", "%r_l1", "%r_lb", "%r_l0", "%r_bars", "%r_stage", "%r_par",
        "%r_kidx", "%r_sbase", "%r_boff", "%r_fbar", "%r_kcoord", "%r_kcur", "%r_koff",
        "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr",
        "%r_swz_r", "%r_grp", "%r_pr", "%r_rbase", "%r_cbase", "%r_gr0", "%r_gr1",
        "%r_gcol", "%r_cvt",
    ].into_iter().map(String::from).collect();
    push_unique(&mut u32s, extra.u32s);
    let mut u64s: Vec<String> = [cfg.a_tmap, cfg.a_ptr, "%rd_smem", "%rd_ep_off", "%rd_ep_ptr"]
        .into_iter().map(String::from).collect();
    push_unique(&mut u64s, cfg.b_tmaps.iter().cloned());
    push_unique(&mut u64s, cfg.b_ptrs.iter().cloned());
    push_unique(&mut u64s, extra.u64s);
    let mut f32s: Vec<String> = vec!["%f_ep_tmp".into()];
    push_unique(&mut f32s, extra.f32s);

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
            PtxRegDecl::Named { ty: PtxType::Pred, names: preds },
            PtxRegDecl::named(PtxType::U16, &["%uh0"]),
            PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
            PtxRegDecl::Named { ty: PtxType::B32, names: b32s },
            PtxRegDecl::Named { ty: PtxType::U32, names: u32s },
            PtxRegDecl::Named { ty: PtxType::U64, names: u64s },
            PtxRegDecl::bank(PtxType::F32, "%f", total_acc),
            PtxRegDecl::Named { ty: PtxType::F32, names: f32s },
        ]),
        body: body.into(),
    }
}

// =================================================================================================
// 1. SYRK: Symmetric `C[M, M] = A[M, K] @ A[M, K]^T` or `A[K, M]^T @ A[K, M]` (2D or 3D batched)
// =================================================================================================

/// Complete specification for Stage 5.4 symmetric rank-K update (`rime.syrk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyrkSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    /// `None` for 2D `A[M, K]`/`A[K, M] -> C[M, M]`; `Some(B)` for 3D batched `A[B, M, K]`/`A[B, K, M] -> C[B, M, M]`.
    pub batch: Option<u32>,
    pub m: u32,
    pub k: u32,
    /// `false` = `A[..., M, K]` (`A @ A^T`), `true` = `A[..., K, M]` (`A^T @ A`).
    pub a_km: bool,
    pub accumulate: bool,
    pub uses_pdl: bool,
    pub requested_tile: u32,
}

/// Specialized (SYRK, Chained, Batched) emitters run Hopper WGMMA with its planned consumer
/// warpgroup count and every non-Hopper family with a 128-thread (4-warp) block.
fn specialized_threads_per_block(plan: &GemmLaunchPlan) -> u32 {
    if matches!(plan.exec_family(), NvidiaIsaFamily::HopperWgmmaTma) {
        plan.threads_per_block
    } else {
        128
    }
}

/// Emits symmetric `C[M, M] = A[M, K] @ A[M, K]^T` (`rime.syrk`) across `sm_80`..`sm_120a`.
pub fn emit_syrk_ptx(spec: SyrkSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_syrk_ptx_with_facts(spec, facts)
}

/// Plans symmetric `C = A @ A^T` or `A^T @ A` (2D or 3D batched) under explicit
/// [`NvidiaTargetFacts`] without emitting PTX or running `audit_protocol`.
pub fn plan_syrk_with_facts(
    spec: SyrkSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    if spec.batch == Some(0) {
        return Err(GemmPlanError::InvalidDimensions.into());
    }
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
    let b_syrk = spec.batch.unwrap_or(1);
    let (mut raw_plan, a_km_swz, _) = derive_batched_gemm_plan(
        req,
        facts,
        (b_syrk, b_syrk),
        (spec.a_km, spec.a_km),
        BatchedSplitPolicy::None,
    )?;
    raw_plan.threads_per_block = specialized_threads_per_block(&raw_plan);
    let syrk_tiles = u64::from(spec.m.div_ceil(raw_plan.tile_m));
    let syrk_out_tiles = u64::from(b_syrk).saturating_mul(syrk_tiles * (syrk_tiles + 1) / 2);
    if let Some(s) = super::epilogue::blackwell_half_smem_stages(raw_plan, syrk_out_tiles, facts)
        && let Ok((capped, _, _)) = derive_batched_gemm_plan(
            GemmPlanRequest { requested_stages: s, ..req },
            facts,
            (b_syrk, b_syrk),
            (spec.a_km, spec.a_km),
            BatchedSplitPolicy::None,
        )
    {
        raw_plan = capped;
    }
    let mut plan = one_tile(req, raw_plan);
    plan.threads_per_block = specialized_threads_per_block(&plan);
    if plan.tile_m != plan.tile_n || plan.uses_cta_group_2 {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let tile = plan.tile_m;
    let tile_k = plan.tile_k;
    let exec_family = plan.exec_family();
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_syrk_{}_{}{}{}{}{}{}_{}x{}_s{}_{}",
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        if spec.batch.is_some() { "_b3d" } else { "" },
        if spec.a_km { "_akm" } else { "" },
        if spec.accumulate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        if plan.uses_tma { "" } else { "_st" },
        tile,
        tile_k,
        plan.stages,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_syrk_{}", spec.dtype.tag()),
        &spec_key,
    );

    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let d_any = DimConstraint::AnyPos;
    let batched = spec.batch.is_some();
    let rank = if batched { 3u8 } else { 2u8 };
    let (m_dim, k_dim) = match (batched, spec.a_km) {
        (false, false) => (0u8, 1u8),
        (false, true) => (1u8, 0u8),
        (true, false) => (1u8, 2u8),
        (true, true) => (2u8, 1u8),
    };
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: m_dim };
    let tma_align = if plan.uses_tma {
        DimConstraint::LogicalMultipleOf(tma_k_align_for(spec.dtype))
    } else {
        d_any
    };

    let mut params = Vec::with_capacity(7);
    let mut param_roles = Vec::with_capacity(7);
    let mut scalar_rules = Vec::with_capacity(7);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    if plan.uses_tma {
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        let tma_a = if let Some(a_swz) = a_km_swz {
            derive_expected_tma_spec(0, rank, tile_k, tile, spec.dtype, a_swz)
        } else {
            derive_expected_tma_spec(0, rank, tile, tile_k, spec.dtype, plan.swizzle)
        };
        tma_expectations.push(tma_a.map_err(EmitError::<GemmPlanError>::Internal)?);
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
    }
    scalar_rules.push(ScalarParamRule::Any);

    let a_dims = if batched {
        [d_any, d_any, tma_align, d_any, d_any]
    } else {
        [d_any, tma_align, d_any, d_any, d_any]
    };
    let out_dims = if batched {
        [eq_b, eq_m, eq_m, d_any, d_any]
    } else {
        [eq_m, eq_m, d_any, d_any, d_any]
    };
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(rank),
        dims: a_dims,
        same_dtype_as_arg: None,
    }];
    if spec.accumulate {
        let acc_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(rank),
            dims: out_dims,
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule { arg_index: acc_idx, ret_index: 0, required: false });
    }
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(rank),
        dims: out_dims,
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);
    if batched {
        params.push(PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    }
    params.extend([
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: m_dim },
        ScalarParamRule::EqArgDim { arg: 0, dim: k_dim },
    ]);

    let formal_abi = FormalKernelAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1], required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: m_dim, div: tile, mul: 1 },
            GridDimRule::CeilDivArgDim { arg: 0, dim: m_dim, div: tile, mul: 1 },
            if batched { GridDimRule::EqArgDim { arg: 0, dim: 0 } } else { GridDimRule::Fixed(1) },
        ],
        smem_bytes: plan.smem_bytes, subbyte_fp4: false, tma_expectations,
        starts: Default::default(), ptx_blake3: [0u8; 32],
    };

    Ok(planned_spec_kernel(
        spec.target_sm,
        isa_plan,
        plan,
        exec_family,
        a_km_swz,
        formal_abi,
        kernel_name,
        params,
    ))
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
            build_syrk_blackwell(spec, plan, facts, planned.kernel_name, planned.params)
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

fn syrk_contract(spec: SyrkSpec, plan: GemmLaunchPlan, banner: &'static str) -> SpecContract {
    let (a_km_swz, _) = batched_mn_swizzles(
        plan.exec_family(),
        spec.dtype,
        plan.tile_m,
        plan.tile_n,
        plan.swizzle,
        (spec.a_km, spec.a_km),
    );
    SpecContract {
        banner,
        dtype: spec.dtype,
        plan,
        uses_pdl: spec.uses_pdl,
        a_tmap: "%rd_tmap_a",
        a_ptr: "%rd_a",
        b_tmaps: vec!["%rd_tmap_a".into()],
        b_ptrs: vec!["%rd_a".into()],
        b_row_lims: vec!["%r_M".into()],
        batch_coord: spec.batch.map(|_| "%r_b"),
        b_batch_coord: spec.batch.map(|_| "%r_b"),
        has_early_exit: true,
        stage_prefix_a: "SYA",
        stage_prefix_b: "SYB",
        a_km: spec.a_km,
        b_kn: spec.a_km,
        a_km_swz,
        b_kn_swz: a_km_swz,
        split_k: false,
        refills: true,
    }
}

fn syrk_extra_regs(batched: bool, blackwell_coalesced: bool) -> SpecExtraRegs {
    let mut extra = SpecExtraRegs {
        preds: vec!["%p_lower".into(), "%p_up".into(), "%p_mir".into()],
        u64s: vec!["%rd_acc_in".into(), "%rd_out".into()],
        f32s: vec!["%f_sv".into()],
        ..SpecExtraRegs::default()
    };
    if batched {
        extra.preds.push("%p_oob".into());
        extra.u32s.extend(["%r_B".into(), "%r_b".into()]);
    }
    if blackwell_coalesced {
        extra.preds.push("%p_row_base".into());
        extra.u32s.extend(
            [
                "%r_lane", "%r_ep_rb", "%r_ep_re", "%r_ep_r", "%r_ep_g", "%r_ep_c",
                "%r_ep_s", "%r_lr", "%r_c1", "%r_dst", "%r_off",
            ]
            .into_iter()
            .map(String::from),
        );
    }
    extra
}

fn emit_syrk_common_prologue(body: &mut Vec<String>, spec: SyrkSpec, exit_lbl: &str, emit_a: impl FnOnce(&mut Vec<String>)) {
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("setp.lt.u32 %p_lower, %r_nt, %r_mt;".into());
    body.push(format!("@%p_lower bra {exit_lbl};"));
    if spec.batch.is_some() {
        body.push("ld.param.u32 %r_B, [p_batch];".into());
        body.push("mov.u32 %r_b, %ctaid.z;".into());
        body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
        body.push(format!("@%p_oob bra {exit_lbl};"));
    }
    emit_a(body);
    if spec.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    if spec.batch.is_some() {
        let out_eb = spec.output_dtype.element_bytes();
        body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_M;".into());
        if out_eb > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {out_eb};"));
        }
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_b;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_out, %rd_out, %rd_ep_off;".into());
        if spec.accumulate {
            body.push("add.u64 %rd_acc_in, %rd_acc_in, %rd_ep_off;".into());
        }
    }
}

fn build_syrk_blackwell(
    spec: SyrkSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let cfg = syrk_contract(
        spec,
        plan,
        "// Stage 5.4 Blackwell tcgen05 symmetric SYRK (single TMA + upper-triangle skip)",
    );
    let tile = plan.tile_m;
    let coalesced_f32 = !spec.accumulate
        && matches!(spec.output_dtype, GemmOutputDType::F32)
        && (tile == 64 || tile == 128)
        && plan.smem_bytes >= tile.saturating_mul(64);
    build_spec_blackwell(
        &cfg,
        facts,
        kernel_name,
        params,
        syrk_extra_regs(spec.batch.is_some(), coalesced_f32),
        |body, staging| {
            emit_syrk_common_prologue(body, spec, "L_EXIT", |b| {
                staging.emit_operand(b, 0, "a");
                if !staging.is_empty() {
                    staging.emit_operand(b, 1, "a");
                }
            });
        },
        |body, drained| {
            let chunks_16 = tile / 16;
            let rows_per_warp = tile / 4; // 16 or 32
            let emit_f32_v4_out = |b: &mut Vec<String>| {
                b.extend([
                    "mul.wide.u32 %rd_ep_off, %r_c1, %r_M;".into(),
                    "cvt.u64.u32 %rd_ep_ptr, %r_off;".into(),
                    "add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into(),
                    "shl.b64 %rd_ep_off, %rd_ep_off, 2;".into(),
                    "add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into(),
                    "st.global.v4.f32 [%rd_ep_ptr], {%f0, %f1, %f2, %f3};".into(),
                ]);
            };
            if coalesced_f32 {
                let warp_bytes = rows_per_warp * 64;
                body.extend([
                    "fence.proxy.async.shared::cta;".into(),
                    "bar.sync 0;".into(),
                    "and.b32 %r_lane, %r_tid, 31;".into(),
                    format!("mad.lo.u32 %r_ep_rb, %r_warp, {rows_per_warp}, %r_arow;"),
                    format!("add.u32 %r_ep_re, %r_ep_rb, {rows_per_warp};"),
                    format!("shl.b32 %r_sbase, %r_warp, {};", warp_bytes.trailing_zeros()),
                    "add.u32 %r_sbase, %r_sbase, %r_smem;".into(),
                ]);
                if tile == 64 {
                    body.push("setp.lt.u32 %p_row_base, %r_lane, 16;".into());
                }
            }
            for cc in 0..chunks_16 {
                let off = cc * 16;
                let done_lbl = format!("L_SY_DONE_{cc}");
                emit_spec_tmem_ld(body, off, 16, drained);
                if coalesced_f32 {
                    let slow_lbl = format!("L_SY_SLOW_{cc}");
                    body.extend([
                        format!("add.u32 %r_dst, %r_bcol, {off};"),
                        "add.u32 %r_off, %r_dst, 16;".into(),
                        "setp.le.u32 %p_up, %r_off, %r_ep_rb;".into(),
                        format!("@%p_up bra {done_lbl};"),
                        "setp.le.u32 %p_col_ok, %r_ep_re, %r_dst;".into(),
                        format!("@!%p_col_ok bra {slow_lbl};"),
                        "setp.le.u32 %p_col_ok, %r_ep_re, %r_M;".into(),
                        format!("@!%p_col_ok bra {slow_lbl};"),
                        "setp.le.u32 %p_col_ok, %r_off, %r_M;".into(),
                        format!("@!%p_col_ok bra {slow_lbl};"),
                        "and.b32 %r_tmp, %r_M, 3;".into(),
                        "setp.eq.u32 %p_col_ok, %r_tmp, 0;".into(),
                        format!("@!%p_col_ok bra {slow_lbl};"),
                        "cvt.u32.u64 %r_tmp, %rd_out;".into(),
                        "and.b32 %r_tmp, %r_tmp, 15;".into(),
                        "setp.eq.u32 %p_col_ok, %r_tmp, 0;".into(),
                        format!("@!%p_col_ok bra {slow_lbl};"),
                    ]);
                    if tile == 64 {
                        body.push(format!("@!%p_row_base bra L_SY_PA_E_{cc};"));
                    }
                    body.extend([
                        "and.b32 %r_ep_g, %r_lane, 3;".into(),
                        "shr.u32 %r_tmp, %r_lane, 2;".into(),
                        "and.b32 %r_tmp, %r_tmp, 3;".into(),
                        "xor.b32 %r_ep_g, %r_ep_g, %r_tmp;".into(),
                        "shl.b32 %r_ep_r, %r_lane, 6;".into(),
                        "add.u32 %r_ep_r, %r_ep_r, %r_sbase;".into(),
                    ]);
                    for g in 0..4u32 {
                        let f0 = g * 4;
                        if g == 0 {
                            body.push("shl.b32 %r_ep_s, %r_ep_g, 4;".into());
                        } else {
                            body.push(format!("xor.b32 %r_ep_s, %r_ep_g, {g};"));
                            body.push("shl.b32 %r_ep_s, %r_ep_s, 4;".into());
                        }
                        body.push("add.u32 %r_ep_s, %r_ep_r, %r_ep_s;".into());
                        body.push(format!(
                            "st.shared.v4.f32 [%r_ep_s], {{%f{f0}, %f{}, %f{}, %f{}}};",
                            f0 + 1, f0 + 2, f0 + 3
                        ));
                    }
                    if tile == 64 {
                        body.push(format!("L_SY_PA_E_{cc}:"));
                    }
                    body.extend([
                        "bar.warp.sync 0xffffffff;".into(),
                        "and.b32 %r_ep_g, %r_lane, 3;".into(),
                        "shr.u32 %r_ep_r, %r_lane, 2;".into(),
                        "shl.b32 %r_off, %r_ep_g, 2;".into(),
                        "add.u32 %r_off, %r_dst, %r_off;".into(),
                    ]);
                    for p in 0..(rows_per_warp / 8) {
                        if p == 0 {
                            body.push("mov.u32 %r_lr, %r_ep_r;".into());
                        } else {
                            body.push(format!("add.u32 %r_lr, %r_ep_r, {};", p * 8));
                        }
                        body.extend([
                            "and.b32 %r_tmp, %r_lr, 3;".into(),
                            "shr.u32 %r_ep_c, %r_lr, 2;".into(),
                            "and.b32 %r_ep_c, %r_ep_c, 3;".into(),
                            "xor.b32 %r_tmp, %r_tmp, %r_ep_c;".into(),
                            "xor.b32 %r_tmp, %r_tmp, %r_ep_g;".into(),
                            "shl.b32 %r_tmp, %r_tmp, 4;".into(),
                            "shl.b32 %r_ep_s, %r_lr, 6;".into(),
                            "add.u32 %r_ep_s, %r_ep_s, %r_tmp;".into(),
                            "add.u32 %r_ep_s, %r_ep_s, %r_sbase;".into(),
                            "ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_ep_s];".into(),
                            "add.u32 %r_c1, %r_ep_rb, %r_lr;".into(),
                        ]);
                        emit_f32_v4_out(body);
                    }
                    let v_vecs = rows_per_warp / 4;
                    let v_shift = v_vecs.trailing_zeros();
                    let t_rows = 32 / v_vecs;
                    body.extend([
                        format!("and.b32 %r_ep_r, %r_lane, {};", v_vecs - 1),
                        format!("shr.u32 %r_ep_g, %r_lane, {v_shift};"),
                        "shl.b32 %r_off, %r_ep_r, 2;".into(),
                        "add.u32 %r_off, %r_ep_rb, %r_off;".into(),
                    ]);
                    for p in 0..(16 / t_rows) {
                        if p == 0 {
                            body.push("mov.u32 %r_ep_c, %r_ep_g;".into());
                        } else {
                            body.push(format!("add.u32 %r_ep_c, %r_ep_g, {};", p * t_rows));
                        }
                        body.extend([
                            "shr.u32 %r_lr, %r_ep_c, 2;".into(),
                            "and.b32 %r_tmp, %r_ep_r, 3;".into(),
                            "xor.b32 %r_lr, %r_lr, %r_tmp;".into(),
                            "and.b32 %r_c1, %r_ep_c, 3;".into(),
                            "shl.b32 %r_c1, %r_c1, 2;".into(),
                        ]);
                        for k in 0..4u32 {
                            if k == 0 {
                                body.push("shl.b32 %r_tmp, %r_lr, 4;".into());
                            } else {
                                body.push(format!("xor.b32 %r_tmp, %r_lr, {k};"));
                                body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                            }
                            body.extend([
                                "shl.b32 %r_ep_s, %r_ep_r, 8;".into(),
                                format!("add.u32 %r_ep_s, %r_ep_s, {};", k * 64),
                                "add.u32 %r_ep_s, %r_ep_s, %r_tmp;".into(),
                                "add.u32 %r_ep_s, %r_ep_s, %r_c1;".into(),
                                "add.u32 %r_ep_s, %r_ep_s, %r_sbase;".into(),
                                format!("ld.shared.f32 %f{k}, [%r_ep_s];"),
                            ]);
                        }
                        body.push("add.u32 %r_c1, %r_dst, %r_ep_c;".into());
                        emit_f32_v4_out(body);
                    }
                    body.extend([
                        "bar.warp.sync 0xffffffff;".into(),
                        format!("bra {done_lbl};"),
                        format!("{slow_lbl}:"),
                    ]);
                }
                for c in 0..16u32 {
                    let reg = format!("%f{c}");
                    body.push(format!("add.u32 %r_gcol, %r_bcol, {};", off + c));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_M;".into());
                    body.push("setp.le.u32 %p_up, %r_grow, %r_gcol;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push("and.pred %p_store, %p_store, %p_up;".into());
                    body.push(format!("@!%p_store bra L_SY_{cc}_{c};"));
                    emit_syrk_store_pair(
                        body, &reg, "%r_grow", "%r_gcol", spec.output_dtype, spec.accumulate,
                        &format!("L_SY_{cc}_{c}"),
                    );
                    body.push(format!("L_SY_{cc}_{c}:"));
                }
                if coalesced_f32 {
                    body.push(format!("{done_lbl}:"));
                }
            }
        },
    )
}

fn build_syrk_hopper(
    spec: SyrkSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let cfg = syrk_contract(
        spec,
        plan,
        "// Stage 5.4 Hopper warp-specialized WGMMA symmetric SYRK",
    );
    build_spec_hopper(
        &cfg,
        kernel_name,
        params,
        syrk_extra_regs(spec.batch.is_some(), false),
        |body, staging| {
            emit_syrk_common_prologue(body, spec, "L_EARLY_EXIT", |b| {
                staging.emit_operand(b, 0, "a");
                if !staging.is_empty() {
                    staging.emit_operand(b, 1, "a");
                }
            });
        },
        |body, _acc_per_p, n_groups| {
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
                        body, &reg, rreg, "%r_gcol", spec.output_dtype, spec.accumulate, &tag,
                    );
                    body.push(format!("{tag}:"));
                }
            }
        },
    )
}

fn build_syrk_mma_sync(
    spec: SyrkSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let cfg = syrk_contract(
        spec,
        plan,
        "// Stage 5.4 Ampere/Ada/SM120 mma.sync symmetric SYRK",
    );
    build_spec_mma_sync(
        &cfg,
        kernel_name,
        params,
        syrk_extra_regs(spec.batch.is_some(), false),
        |body| {
            emit_syrk_common_prologue(body, spec, "L_EXIT", |b| {
                if plan.uses_tma {
                    b.push("mov.u64 %rd_tmap_a, tmap_a;".into());
                    b.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
                } else {
                    b.push("ld.param.u64 %rd_a, [p_a];".into());
                    b.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
                }
            });
            emit_kbytes(body, spec.dtype);
            if spec.batch.is_some() && !plan.uses_tma {
                body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_kbytes;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_b;".into());
                body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_a, %rd_a, %rd_ep_off;".into());
            }
        },
        |body, m_atoms, n_atoms, _acc_per_p| {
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
                            body, &reg, rreg, "%r_gcol", spec.output_dtype, spec.accumulate, &tag,
                        );
                        body.push(format!("{tag}:"));
                    }
                }
            }
        },
    )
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
    if spec.m == 0 || spec.k == 0 || spec.n_dims.len() != p_cnt || spec.n_dims.contains(&0) {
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
    plan.threads_per_block = specialized_threads_per_block(&plan);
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
    let spec_key = format!(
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
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_chained_{}", spec.dtype.tag()),
        &spec_key,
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
            build_chained_blackwell(spec, plan, facts, planned.kernel_name, planned.params)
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

fn chained_contract(spec: &ChainedGemmSpec, plan: GemmLaunchPlan, banner: &'static str) -> SpecContract {
    let p_cnt = usize::from(spec.num_outputs);
    SpecContract {
        banner,
        dtype: spec.dtype,
        plan,
        uses_pdl: spec.uses_pdl,
        a_tmap: "%rd_tmap_x",
        a_ptr: "%rd_x",
        b_tmaps: (0..p_cnt).map(|p| format!("%rd_tmap_w{p}")).collect(),
        b_ptrs: (0..p_cnt).map(|p| format!("%rd_w{p}")).collect(),
        b_row_lims: (0..p_cnt).map(|p| format!("%r_N{p}")).collect(),
        batch_coord: None,
        b_batch_coord: None,
        has_early_exit: false,
        stage_prefix_a: "CHX",
        stage_prefix_b: "CHW",
        a_km: false,
        b_kn: false,
        a_km_swz: None,
        b_kn_swz: None,
        split_k: false,
        refills: true,
    }
}

fn chained_extra_regs(p_cnt: usize, blackwell: bool) -> SpecExtraRegs {
    let mut extra = SpecExtraRegs::default();
    if blackwell {
        extra.preds.push("%p_skip_p".into());
        extra.b32s.extend(["%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"].into_iter().map(String::from));
        extra.u32s.push("%r_c1".into());
    }
    for p in 0..p_cnt {
        extra.u64s.push(format!("%rd_bias{p}"));
        extra.u64s.push(format!("%rd_out{p}"));
        extra.u32s.push(format!("%r_N{p}"));
    }
    extra
}

fn emit_chained_common_prologue(
    body: &mut Vec<String>,
    spec: &ChainedGemmSpec,
    emit_inputs: impl FnOnce(&mut Vec<String>),
) {
    let p_cnt = usize::from(spec.num_outputs);
    emit_inputs(body);
    for p in 0..p_cnt {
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
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
}

fn build_chained_blackwell(
    spec: &ChainedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let p_cnt = usize::from(spec.num_outputs);
    let tile_n = plan.tile_n;
    let cfg = chained_contract(
        spec,
        plan,
        "// Stage 5.4 Blackwell tcgen05 shared-X Chained QKV/Gate+Up GEMM",
    );
    build_spec_blackwell(
        &cfg,
        facts,
        kernel_name,
        params,
        chained_extra_regs(p_cnt, true),
        |body, staging| {
            emit_chained_common_prologue(body, spec, |b| {
                staging.emit_operand(b, 0, "x");
                for p in 0..p_cnt {
                    staging.emit_operand(b, 1 + p, &format!("w{p}"));
                }
            });
        },
        |body, drained| {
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
                    emit_spec_tmem_ld(body, tmem_p + off, 16, drained);
                    body.push(format!("add.u32 %r_gcol, %r_bcol, {off};"));
                    if spec.has_bias {
                        for c in 0..16u32 {
                            let reg = format!("%f{c}");
                            body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                            body.push(format!("setp.lt.u32 %p_col_ok, %r_c1, {n_reg};"));
                            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                            body.push(format!("@!%p_store bra L_CEP_{p}_{cc}_{c};"));
                            emit_epilogue_elem_f32(
                                body, &reg, ep, spec.output_dtype, false,
                                bias_ptr, None, None, "%r_grow", "%r_c1", &n_reg,
                            );
                            body.push(format!("L_CEP_{p}_{cc}_{c}:"));
                        }
                    }
                    let regs: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
                    emit_coalesced_row_stores(
                        body, &regs, spec.output_dtype, false, false,
                        &out_reg, "%r_grow", "%r_gcol", &n_reg, &format!("C{p}_{cc}"),
                    );
                }
                body.push(format!("L_CEP_DONE_{p}:"));
            }
        },
    )
}

fn build_chained_hopper(
    spec: &ChainedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let p_cnt = usize::from(spec.num_outputs);
    let cfg = chained_contract(
        spec,
        plan,
        "// Stage 5.4 Hopper warp-specialized WGMMA shared-X Chained GEMM",
    );
    build_spec_hopper(
        &cfg,
        kernel_name,
        params,
        chained_extra_regs(p_cnt, false),
        |body, staging| {
            emit_chained_common_prologue(body, spec, |b| {
                staging.emit_operand(b, 0, "x");
                for p in 0..p_cnt {
                    staging.emit_operand(b, 1 + p, &format!("w{p}"));
                }
            });
        },
        |body, acc_per_p, n_groups| {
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
                            body, &reg, ep, spec.output_dtype, false,
                            bias_ptr, None, None, rreg, "%r_gcol", &n_reg,
                        );
                        emit_epilogue_store_f32(body, &reg, spec.output_dtype, &out_reg, rreg, "%r_gcol", &n_reg);
                        body.push(format!("{tag}:"));
                    }
                }
            }
        },
    )
}

fn build_chained_mma_sync(
    spec: &ChainedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let p_cnt = usize::from(spec.num_outputs);
    let cfg = chained_contract(
        spec,
        plan,
        "// Stage 5.4 Ampere/Ada/SM120 mma.sync shared-X Chained GEMM",
    );
    build_spec_mma_sync(
        &cfg,
        kernel_name,
        params,
        chained_extra_regs(p_cnt, false),
        |body| {
            emit_chained_common_prologue(body, spec, |b| {
                if plan.uses_tma {
                    b.push("mov.u64 %rd_tmap_x, tmap_x;".into());
                    b.push("cvta.param.u64 %rd_tmap_x, %rd_tmap_x;".into());
                    for p in 0..p_cnt {
                        b.push(format!("mov.u64 %rd_tmap_w{p}, tmap_w{p};"));
                        b.push(format!("cvta.param.u64 %rd_tmap_w{p}, %rd_tmap_w{p};"));
                    }
                } else {
                    b.push("ld.param.u64 %rd_x, [p_x];".into());
                    b.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
                    for p in 0..p_cnt {
                        b.push(format!("ld.param.u64 %rd_w{p}, [p_w{p}];"));
                        b.push(format!("cvta.to.global.u64 %rd_w{p}, %rd_w{p};"));
                    }
                }
            });
            emit_kbytes(body, spec.dtype);
        },
        |body, m_atoms, n_atoms, acc_per_p| {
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
                                body, &reg, ep, spec.output_dtype, false,
                                bias_ptr, None, None, rreg, "%r_gcol", &n_reg,
                            );
                            emit_epilogue_store_f32(body, &reg, spec.output_dtype, &out_reg, rreg, "%r_gcol", &n_reg);
                            body.push(format!("{tag}:"));
                        }
                    }
                }
            }
        },
    )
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
    /// Batch dimension of `B` (`0` means equal to `batch`; otherwise a positive divisor of `batch`,
    /// broadcasting `B[b / (batch / b_batch), ...]` across each head/batch group without copying).
    pub b_batch: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// When `true`, `A` is stored M-minor `[B, K, M]` (`a_layout="km"`), else `[B, M, K]`.
    pub a_km: bool,
    /// When `true`, `B` is stored N-minor `[B, K, N]` (`b_layout="kn"`), else `[B, N, K]`.
    pub b_kn: bool,
    pub accumulate: bool,
    pub uses_pdl: bool,
    pub accurate: bool,
    /// When `true`, forbids nondeterministic atomic Split-K reductions (`splits == 1`).
    pub deterministic: bool,
}

impl BatchedGemmSpec {
    /// Effective batch extent of `B`, or `None` when `batch == 0` or `b_batch` does not divide `batch`.
    pub const fn effective_b_batch(self) -> Option<u32> {
        if self.batch == 0 {
            return None;
        }
        let bb = if self.b_batch == 0 { self.batch } else { self.b_batch };
        if bb == 0 || bb > self.batch || !self.batch.is_multiple_of(bb) {
            return None;
        }
        Some(bb)
    }
}

/// Emits 3D Batched GEMM (`rime.batched_gemm`) across `sm_80`..`sm_120a`.
pub fn emit_batched_gemm_ptx(spec: BatchedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_batched_gemm_ptx_with_facts(spec, facts)
}

fn batched_plan_request(spec: BatchedGemmSpec, facts: NvidiaTargetFacts) -> GemmPlanRequest {
    let tile_m_req = if matches!(
        facts.family,
        NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
    ) && spec.m >= 128
    {
        128
    } else {
        64
    };
    let tile_n_req = if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && tile_m_req == 128
        && spec.n >= 256
        && matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
        && u64::from(spec.batch)
            .saturating_mul(u64::from(spec.m.div_ceil(128)))
            .saturating_mul(u64::from(spec.n.div_ceil(256)))
            >= u64::from(facts.multiprocessors)
    {
        256
    } else {
        0
    };
    GemmPlanRequest {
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
        requested_tile_n: tile_n_req,
        requested_tile_k: 0,
        requested_stages: 0,
        requested_splits: 0,
    }
}

fn batched_tma_expectations(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    a_km_swz: Option<SwizzleMode>,
    b_kn_swz: Option<SwizzleMode>,
) -> Result<Vec<FormalTmaExpectation>, EmitError<GemmPlanError>> {
    let tma_a = if let Some(a_swz) = a_km_swz {
        derive_expected_tma_spec(0, 3, plan.tile_k, plan.tile_m, spec.dtype, a_swz)
    } else {
        derive_expected_tma_spec(0, 3, plan.tile_m, plan.tile_k, spec.dtype, plan.swizzle)
    };
    let tma_b = if let Some(b_swz) = b_kn_swz {
        derive_expected_tma_spec(1, 3, plan.tile_k, plan.tile_n, spec.dtype, b_swz)
    } else {
        derive_expected_tma_spec(1, 3, plan.tile_n, plan.tile_k, spec.dtype, plan.swizzle)
    };
    Ok(vec![
        tma_a.map_err(EmitError::<GemmPlanError>::Internal)?,
        tma_b.map_err(EmitError::<GemmPlanError>::Internal)?,
    ])
}

/// Plans 3D Batched GEMM under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_batched_gemm_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    if facts.target_sm != spec.target_sm
        || spec.dtype.is_block_scaled_fp4()
        || spec.output_dtype.is_block_quant()
        || spec.epilogue.is_gated_packed()
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let Some(b_batch) = spec.effective_b_batch() else {
        return Err(GemmPlanError::InvalidDimensions.into());
    };
    let b_group = spec.batch / b_batch;
    let req = batched_plan_request(spec, facts);
    let split_policy = if spec.deterministic {
        BatchedSplitPolicy::None
    } else {
        BatchedSplitPolicy::Atomic
    };
    let (mut raw_plan, a_km_swz, b_kn_swz) = derive_batched_gemm_plan(
        req,
        facts,
        (spec.batch, b_batch),
        (spec.a_km, spec.b_kn),
        split_policy,
    )?;
    raw_plan.threads_per_block = specialized_threads_per_block(&raw_plan);
    let bg_out_tiles = u64::from(spec.batch)
        .saturating_mul(u64::from(spec.m.div_ceil(raw_plan.tile_m)))
        .saturating_mul(u64::from(spec.n.div_ceil(raw_plan.tile_n)))
        .saturating_mul(u64::from(raw_plan.splits.max(1)));
    if let Some(s) = super::epilogue::blackwell_half_smem_stages(raw_plan, bg_out_tiles, facts)
        && let Ok((capped, _, _)) = derive_batched_gemm_plan(
            GemmPlanRequest { requested_stages: s, ..req },
            facts,
            (spec.batch, b_batch),
            (spec.a_km, spec.b_kn),
            split_policy,
        )
    {
        raw_plan = capped;
    }
    let mut plan = one_tile(req, raw_plan);
    plan.threads_per_block = specialized_threads_per_block(&plan);
    let exec_family = plan.exec_family();
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_bgemm_{}_{}_{}{}{}{}{}{}{}{}{}_{}x{}x{}_s{}_{}",
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        spec.epilogue.tag(),
        if spec.a_km { "_akm" } else { "" },
        if spec.b_kn { "_bkn" } else { "" },
        if b_group > 1 { format!("_bg{b_group}") } else { String::new() },
        if spec.accumulate { "_acc" } else { "" },
        if spec.accurate { "_ex" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        if plan.splits > 1 { format!("_sp{}", plan.splits) } else { String::new() },
        if plan.uses_tma { "" } else { "_st" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_bgemm_{}", spec.dtype.tag()),
        &spec_key,
    );

    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_arg = |arg: u8, dim: u8| DimConstraint::EqArgDim { arg, dim };
    let (a_m_dim, a_k_dim, b_n_dim) = (if spec.a_km { 2u8 } else { 1u8 }, if spec.a_km { 1u8 } else { 2u8 }, if spec.b_kn { 2u8 } else { 1u8 });
    let (eq_b, eq_m, eq_n, eq_k) = (eq_arg(0, 0), eq_arg(0, a_m_dim), eq_arg(1, b_n_dim), eq_arg(0, a_k_dim));
    let tma_align = if plan.uses_tma {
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
        tma_expectations = batched_tma_expectations(spec, plan, a_km_swz, b_kn_swz)?;
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        param_roles.push(FormalParamRole::DeviceArg(1));
    }
    scalar_rules.extend([ScalarParamRule::Any; 2]);

    let a_b_rule = if b_group > 1 { DimConstraint::Fixed(u64::from(spec.batch)) } else { d_any };
    let b_b_rule = if b_group > 1 { DimConstraint::Fixed(u64::from(b_batch)) } else { eq_b };
    let a_dims = if spec.a_km {
        let k_rule = if !spec.b_kn { tma_align } else { d_any };
        [a_b_rule, k_rule, tma_align, d_any, d_any]
    } else {
        [a_b_rule, d_any, tma_align, d_any, d_any]
    };
    let b_dims = if spec.b_kn {
        [b_b_rule, eq_k, tma_align, d_any, d_any]
    } else {
        [b_b_rule, d_any, eq_k, d_any, d_any]
    };
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: a_dims, same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: b_dims, same_dtype_as_arg: Some(0) },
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
        if b_group > 1 {
            ScalarParamRule::Fixed(spec.batch)
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 }
        },
        ScalarParamRule::EqArgDim { arg: 0, dim: a_m_dim },
        ScalarParamRule::EqArgDim { arg: 1, dim: b_n_dim },
        ScalarParamRule::EqArgDim { arg: 0, dim: a_k_dim },
    ]);

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices: if plan.splits > 1 { vec![0] } else { Vec::new() },
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 1, dim: b_n_dim, div: plan.tile_n, mul: 1 },
            GridDimRule::CeilDivArgDim { arg: 0, dim: a_m_dim, div: plan.tile_m, mul: 1 },
            if plan.splits > 1 {
                GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: plan.splits }
            } else {
                GridDimRule::EqArgDim { arg: 0, dim: 0 }
            },
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: false,
        tma_expectations,
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };

    Ok(planned_spec_kernel(
        spec.target_sm,
        isa_plan,
        plan,
        exec_family,
        b_kn_swz,
        formal_abi,
        kernel_name,
        params,
    ))
}

/// Exact grid/block geometry `(vec4, col_blocks, threads, col_threads, row_threads, col_loop)`
/// for the ordered Split-K batched finish kernel (`build_batched_finish`).
///
/// `grid.z = batch` and `grid.y = m / row_threads` (exact power-of-2 divisor of `m`) eliminate
/// symbolic CTA bounds guards. When `work_cols` divides cleanly by `col_threads`, `grid.x =
/// work_cols / col_threads` also needs no guard; otherwise `grid.x = 1` so column bounds depend
/// solely on concrete `%tid.x` (`machine/affine`).
fn batched_finish_geometry(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> (bool, u32, u32, u32, u32, bool) {
    let vec4 = spec.n.is_multiple_of(4);
    let work_cols = if vec4 { spec.n / 4 } else { spec.n };
    let total_items = u64::from(spec.batch)
        .saturating_mul(u64::from(spec.m))
        .saturating_mul(u64::from(work_cols));
    let target_threads = if total_items >= u64::from(facts.multiprocessors).saturating_mul(128) {
        128u32
    } else {
        64u32
    };
    let max_threads = facts.max_threads_per_block.min(256);
    let (col_blocks, mut col_threads, col_loop) = if work_cols <= max_threads {
        (1, work_cols.next_power_of_two().min(max_threads), false)
    } else {
        let tz = work_cols.trailing_zeros();
        let exact_ct = (1u32 << tz.min(max_threads.trailing_zeros())).min(max_threads);
        if exact_ct >= 32 {
            let blocks = work_cols / exact_ct;
            if blocks <= crate::codegen::abi::CUDA_MAX_GRID_X {
                (blocks, exact_ct, false)
            } else {
                (1, max_threads, true)
            }
        } else {
            (1, max_threads, true)
        }
    };
    let max_r = (target_threads / col_threads).max(1).min(max_threads / col_threads);
    let row_threads = 1u32 << spec.m.trailing_zeros().min(max_r.trailing_zeros());
    if col_threads * row_threads < 32 {
        // Only reachable when `col_blocks == 1` and `work_cols < 32`: widen `col_threads` to fill
        // one warp while keeping `grid.x = 1` so the column tail check stays thread-only.
        col_threads = 32 / row_threads;
    }
    let threads = col_threads * row_threads;
    (vec4, col_blocks, threads, col_threads, row_threads, col_loop)
}

/// Plans a deterministic 2-launch ordered partial-plane `SplitPair` for Blackwell Split-K 3D
/// `BatchedGemm` (`output_dtype ∈ {F32, Bf16, F16}`, plain epilogue, `!accumulate`, zero atomics,
/// zero `cuMemset`). Returns `Ok(None)` when unsplit single-launch execution applies.
pub fn plan_batched_gemm_pair_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<GemmPlanError>> {
    if facts.target_sm != spec.target_sm
        || spec.dtype.is_block_scaled_fp4()
        || !matches!(
            spec.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
        || !matches!(spec.epilogue, GemmEpilogue::Plain)
        || spec.accumulate
        || spec.accurate
    {
        return Ok(None);
    }
    let Some(b_batch) = spec.effective_b_batch() else {
        return Ok(None);
    };
    let b_group = spec.batch / b_batch;
    let req = batched_plan_request(spec, facts);
    let Ok((raw_plan, a_km_swz, b_kn_swz)) = derive_batched_gemm_plan(
        req,
        facts,
        (spec.batch, b_batch),
        (spec.a_km, spec.b_kn),
        BatchedSplitPolicy::OrderedPair,
    ) else {
        return Ok(None);
    };
    if raw_plan.splits <= 1
        || !raw_plan.uses_tma
        || !matches!(raw_plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
    {
        return Ok(None);
    }
    let tma_align = tma_k_align_for(spec.dtype);
    let a_inner = if spec.a_km { spec.m } else { spec.k };
    let b_inner = if spec.b_kn { spec.n } else { spec.k };
    if !a_inner.is_multiple_of(tma_align) || !b_inner.is_multiple_of(tma_align) {
        return Ok(None);
    }
    let mut plan = one_tile(req, raw_plan);
    plan.threads_per_block = specialized_threads_per_block(&plan);
    let exec_family = plan.exec_family();
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_100a");

    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let d_any = DimConstraint::AnyPos;
    let (a_m_dim, a_k_dim, b_n_dim) = (
        if spec.a_km { 2u8 } else { 1u8 },
        if spec.a_km { 1u8 } else { 2u8 },
        if spec.b_kn { 2u8 } else { 1u8 },
    );
    let [eq_b, eq_m, eq_n, eq_k] = [
        DimConstraint::EqArgDim { arg: 0, dim: 0 },
        DimConstraint::EqArgDim { arg: 0, dim: a_m_dim },
        DimConstraint::EqArgDim { arg: 1, dim: b_n_dim },
        DimConstraint::EqArgDim { arg: 0, dim: a_k_dim },
    ];
    let [fix_b, fix_m, fix_n, fix_k] = [spec.batch, spec.m, spec.n, spec.k]
        .map(|v| DimConstraint::Fixed(u64::from(v)));
    let a_dims = if spec.a_km {
        [fix_b, fix_k, fix_m, d_any, d_any]
    } else {
        [fix_b, fix_m, fix_k, d_any, d_any]
    };
    let b_b_rule = if b_group > 1 { DimConstraint::Fixed(u64::from(b_batch)) } else { eq_b };
    let b_dims = if spec.b_kn {
        [b_b_rule, eq_k, fix_n, d_any, d_any]
    } else {
        [b_b_rule, fix_n, eq_k, d_any, d_any]
    };
    let arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: a_dims, same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: b_dims, same_dtype_as_arg: Some(0) },
    ];

    let scratch_spec = |finishes: bool| FormalScratchSpec {
        min_align: 16,
        size_factors: [
            ScratchFactor::ArgDim { arg: 0, dim: 0 },
            ScratchFactor::ArgDim { arg: 0, dim: a_m_dim },
            ScratchFactor::ArgDim { arg: 1, dim: b_n_dim },
            ScratchFactor::Fixed(4u64.saturating_mul(u64::from(plan.splits))),
        ],
        needs_initialized: finishes,
        writes_output: !finishes,
        unique_writes: !finishes,
    };

    // Launch 1 (`sums`): writes FP32 partial planes `[B, splits, M, N]` with coalesced stores.
    let ua_tag = if !batched_blackwell_smem_ep_n_aligned(true, spec.n, GemmOutputDType::F32) {
        "_ua"
    } else {
        ""
    };
    let sums_key = format!(
        "rime_bgemm_{}_f32_plain{}{}{}{}{}_sp{}_ord_sums_{}x{}x{}_{}",
        spec.dtype.ptx_elem(),
        if spec.a_km { "_akm" } else { "" },
        if spec.b_kn { "_bkn" } else { "" },
        if b_group > 1 { format!("_bg{b_group}") } else { String::new() },
        if spec.uses_pdl { "_pdl" } else { "" },
        ua_tag,
        plan.splits,
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        arch,
    );
    let sums_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_bgemm_{}", spec.dtype.tag()),
        &sums_key,
    );
    let tma_expectations = batched_tma_expectations(spec, plan, a_km_swz, b_kn_swz)?;
    let sums_params = vec![
        PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap },
        PtxParam { name: "tmap_b".into(), kind: PtxParamKind::TensorMap },
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ];
    let sums_abi = FormalKernelAbi {
        param_roles: vec![
            FormalParamRole::TmaInput(0),
            FormalParamRole::TmaInput(1),
            FormalParamRole::Scratch(0),
            FormalParamRole::ScalarU32,
            FormalParamRole::ScalarU32,
            FormalParamRole::ScalarU32,
            FormalParamRole::ScalarU32,
        ],
        scalar_rules: vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Fixed(spec.batch),
            ScalarParamRule::Fixed(spec.m),
            ScalarParamRule::Fixed(spec.n),
            ScalarParamRule::Fixed(spec.k),
        ],
        arg_specs: arg_specs.clone(),
        ret_specs: Vec::new(),
        scratch_specs: vec![scratch_spec(false)],
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(spec.n.div_ceil(plan.tile_n)),
            GridDimRule::Fixed(spec.m.div_ceil(plan.tile_m)),
            GridDimRule::Fixed(spec.batch.saturating_mul(plan.splits)),
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: false,
        tma_expectations,
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let sums = planned_spec_kernel(
        spec.target_sm,
        isa_plan,
        plan,
        exec_family,
        b_kn_swz,
        sums_abi,
        sums_name,
        sums_params,
    );

    // Launch 2 (`finish`): reduces `[B, splits, M, N]` in ascending `0..splits` order and rounds
    // once to `spec.output_dtype` (`F32`/`Bf16`/`F16`).
    let (vec4, col_blocks, finish_threads, col_threads, row_threads, col_loop) =
        batched_finish_geometry(spec, facts);
    let finish_isa = legalize_gemm_aux_request(
        crate::codegen::gemm::epilogue::gemm_finish_aux_isa_req(
            spec.target_sm, spec.dtype, finish_threads,
        ),
        facts,
        spec.dtype,
        spec.output_dtype,
    )?;
    let work_cols = if vec4 { spec.n / 4 } else { spec.n };
    let col_exact = !col_loop && col_blocks.saturating_mul(col_threads) == work_cols;
    let finish_key = format!(
        "rime_bgemm_finish_{}_{}_sp{}_gx{}_t{}_c{}{}{}_{}",
        spec.output_dtype.tag(),
        if vec4 { "v4" } else { "s1" },
        plan.splits,
        col_blocks,
        finish_threads,
        col_threads,
        if col_loop { "_cl" } else { "" },
        if col_exact { "" } else { "_tail" },
        arch,
    );
    let finish_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_bgemm_finish_{}", spec.output_dtype.tag()),
        &finish_key,
    );
    let finish_params = vec![
        PtxParam { name: "p_sums".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ];
    let finish_abi = FormalKernelAbi {
        param_roles: vec![
            FormalParamRole::Scratch(0),
            FormalParamRole::DeviceRet(0),
            FormalParamRole::ScalarU32,
            FormalParamRole::ScalarU32,
        ],
        scalar_rules: vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Fixed(spec.m),
            ScalarParamRule::Fixed(spec.n),
        ],
        arg_specs,
        ret_specs: vec![FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(3),
            dims: [eq_b, eq_m, eq_n, d_any, d_any],
            same_dtype_as_arg: None,
        }],
        scratch_specs: vec![scratch_spec(true)],
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [finish_threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(col_blocks),
            GridDimRule::Fixed(spec.m / row_threads),
            GridDimRule::Fixed(spec.batch),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let finish = PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan: finish_isa,
        launch_plan: None,
        exec_family: facts.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: finish_threads,
        formal_abi: finish_abi,
        kernel_name: finish_name,
        params: finish_params,
    };
    let scratch_bytes = u64::from(spec.batch)
        .checked_mul(u64::from(spec.m))
        .and_then(|v| v.checked_mul(u64::from(spec.n)))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(u64::from(plan.splits)))
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;

    Ok(Some(SplitPair {
        sums,
        finish,
        sums_operands: vec![0, 1],
        finish_operands: vec![0, 1],
        scratch_bytes,
        zero_scratch: false,
    }))
}

/// Emits the deterministic 2-launch ordered partial-plane `SplitPair` planned by
/// [`plan_batched_gemm_pair_with_facts`], each launch certified.
pub fn emit_batched_gemm_pair_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<GemmPlanError>> {
    let Some(pair) = plan_batched_gemm_pair_with_facts(spec, facts)? else {
        return Ok(None);
    };
    let SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch } = pair;
    let plan = sums
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let sums_kernel = build_batched_blackwell(
        spec,
        plan,
        facts,
        sums.kernel_name,
        sums.params,
        true,
    );
    let sums = certify_kernel(
        Emitter::BatchedGemm,
        facts,
        sums.isa_plan,
        sums.tmem_columns,
        sums_kernel,
        sums.formal_abi,
    )?;
    let (vec4, col_blocks, finish_threads, col_threads, row_threads, col_loop) =
        batched_finish_geometry(spec, facts);
    let finish_kernel = build_batched_finish(
        spec,
        plan.splits,
        (vec4, col_blocks, finish_threads, col_threads, row_threads, col_loop),
        finish.kernel_name,
        finish.params,
    );
    let finish = certify_kernel(
        Emitter::BatchedGemm,
        facts,
        finish.isa_plan,
        0,
        finish_kernel,
        finish.formal_abi,
    )?;
    Ok(Some(SplitPair {
        sums,
        finish,
        sums_operands,
        finish_operands,
        scratch_bytes,
        zero_scratch,
    }))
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
            build_batched_blackwell(spec, plan, facts, planned.kernel_name, planned.params, false)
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

fn emit_batched_ptr_offsets(body: &mut Vec<String>, spec: BatchedGemmSpec, partials_out: bool) {
    if partials_out {
        // Ordered partial planes lie as `[B, splits, M, N]` FP32 (`plane = %ctaid.z = b * splits + sp`).
        body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("mov.u32 %r_tmp, %ctaid.z;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_out, %rd_out, %rd_ep_off;".into());
        return;
    }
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

fn batched_contract(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    banner: &'static str,
    fixed_k: bool,
) -> SpecContract {
    let (a_km_swz, b_kn_swz) = batched_mn_swizzles(
        plan.exec_family(),
        spec.dtype,
        plan.tile_m,
        plan.tile_n,
        plan.swizzle,
        (spec.a_km, spec.b_kn),
    );
    let refills = !fixed_k
        || spec.k.div_ceil(plan.tile_k.max(1)).div_ceil(plan.splits.max(1)) > plan.stages;
    let b_group = spec.effective_b_batch().map_or(1, |bb| spec.batch / bb);
    SpecContract {
        banner,
        dtype: spec.dtype,
        plan,
        uses_pdl: spec.uses_pdl,
        a_tmap: "%rd_tmap_a",
        a_ptr: "%rd_a",
        b_tmaps: vec!["%rd_tmap_b".into()],
        b_ptrs: vec!["%rd_b".into()],
        b_row_lims: vec!["%r_N".into()],
        batch_coord: Some("%r_b"),
        b_batch_coord: Some(if b_group > 1 { "%r_bb" } else { "%r_b" }),
        has_early_exit: true,
        stage_prefix_a: "BGA",
        stage_prefix_b: "BGB",
        a_km: spec.a_km,
        b_kn: spec.b_kn,
        a_km_swz,
        b_kn_swz,
        split_k: plan.splits > 1,
        refills,
    }
}

fn batched_extra_regs(blackwell: bool) -> SpecExtraRegs {
    let mut extra = SpecExtraRegs {
        preds: vec!["%p_oob".into(), "%p_sig_zero".into()],
        u32s: vec!["%r_B".into(), "%r_N".into(), "%r_b".into(), "%r_bb".into()],
        u64s: vec!["%rd_bias".into(), "%rd_res".into(), "%rd_acc_in".into(), "%rd_out".into()],
        f32s: [
            "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
        ].into_iter().map(String::from).collect(),
        ..SpecExtraRegs::default()
    };
    if blackwell {
        extra.preds.extend(
            ["%p_kempty", "%p_row_base", "%p_ep_ok0", "%p_ep_ok1", "%p_ep_ok2", "%p_ep_ok3"]
                .into_iter()
                .map(String::from),
        );
        extra.b32s.extend((0..16u32).map(|i| format!("%r_pk{i}")));
        extra.u32s.extend(
            [
                "%r_sp", "%r_kstart", "%r_kper", "%r_krem", "%r_red_al", "%r_c1",
                "%r_lane", "%r_off", "%r_lr", "%r_dst", "%r_ep_r", "%r_ep_rb", "%r_ep_gv",
                "%r_ep_s", "%r_ep_s0", "%r_ep_s1", "%r_ep_s2", "%r_ep_s3", "%r_ep_al",
                "%r_st0", "%r_st1", "%r_st2",
            ]
            .into_iter()
            .map(String::from),
        );
        extra.u64s.extend(
            [
                "%rd_red_ptr",
                "%rd_ep_ptr0", "%rd_ep_ptr1", "%rd_ep_ptr2", "%rd_ep_ptr3",
                "%rd_acc_ptr0", "%rd_acc_ptr1", "%rd_acc_ptr2", "%rd_acc_ptr3",
            ]
            .into_iter()
            .map(String::from),
        );
        extra.f32s.extend(
            ["%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc", "%f_qodd", "%f_qdec", "%f_qden", "%f_qinv"]
                .into_iter()
                .map(String::from),
        );
    }
    extra
}

fn emit_batched_common_prologue(
    body: &mut Vec<String>,
    spec: BatchedGemmSpec,
    splits: u32,
    exit_lbl: &str,
    emit_ab: impl FnOnce(&mut Vec<String>),
) {
    emit_ab(body);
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
    if splits > 1 {
        body.push("mov.u32 %r_tmp, %ctaid.z;".into());
        body.push(format!("div.u32 %r_b, %r_tmp, {splits};"));
        body.push(format!("rem.u32 %r_sp, %r_tmp, {splits};"));
    } else {
        body.push("mov.u32 %r_b, %ctaid.z;".into());
    }
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push(format!("@%p_oob bra {exit_lbl};"));
    let b_group = spec.effective_b_batch().map_or(1, |bb| spec.batch / bb);
    if b_group > 1 {
        if b_group.is_power_of_two() {
            body.push(format!("shr.u32 %r_bb, %r_b, {};", b_group.trailing_zeros()));
        } else {
            body.push(format!("div.u32 %r_bb, %r_b, {b_group};"));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_batched_finish(
    spec: BatchedGemmSpec,
    splits: u32,
    (vec4, col_blocks, threads, col_threads, row_threads, col_loop): (bool, u32, u32, u32, u32, bool),
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let out_shift = spec.output_dtype.element_bytes().trailing_zeros();
    let work_cols = if vec4 { spec.n / 4 } else { spec.n };
    let col_exact = !col_loop && col_blocks.saturating_mul(col_threads) == work_cols;
    let has_col_guard = !col_exact || col_loop;
    let use_loop = splits > 32;
    let mut body = Vec::with_capacity(64);
    body.push("// Stage 5.4 Ordered Partial-Plane Batched GEMM Finish (strict 0..splits FP32 sum)".into());
    body.push("ld.param.u64 %rd_sums, [p_sums];".into());
    body.push("cvta.to.global.u64 %rd_sums, %rd_sums;".into());
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.z;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    if col_blocks > 1 {
        body.push("mov.u32 %r_cx, %ctaid.x;".into());
        if row_threads == 1 {
            body.push(format!("mad.lo.u32 %r_col, %r_cx, {col_threads}, %r_tid;"));
            body.push("mov.u32 %r_row, %r_cy;".into());
        } else {
            body.push(format!("and.b32 %r_lc, %r_tid, {};", col_threads - 1));
            body.push(format!("shr.u32 %r_lr, %r_tid, {};", col_threads.trailing_zeros()));
            body.push(format!("mad.lo.u32 %r_col, %r_cx, {col_threads}, %r_lc;"));
            body.push(format!("mad.lo.u32 %r_row, %r_cy, {row_threads}, %r_lr;"));
        }
    } else if row_threads == 1 {
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("mov.u32 %r_row, %r_cy;".into());
    } else {
        body.push(format!("and.b32 %r_col, %r_tid, {};", col_threads - 1));
        body.push(format!("shr.u32 %r_lr, %r_tid, {};", col_threads.trailing_zeros()));
        body.push(format!("mad.lo.u32 %r_row, %r_cy, {row_threads}, %r_lr;"));
    }
    if vec4 {
        body.push("shl.b32 %r_col, %r_col, 2;".into());
    }

    body.push("mul.wide.u32 %rd_plane_elems, %r_M, %r_N;".into());
    body.push("shl.b64 %rd_plane_stride, %rd_plane_elems, 2;".into());
    body.push(format!("mul.lo.u32 %r_tmp, %r_b, {splits};"));
    body.push("cvt.u64.u32 %rd_off, %r_tmp;".into());
    body.push("mul.lo.u64 %rd_off, %rd_off, %rd_plane_stride;".into());
    body.push("add.u64 %rd_sums, %rd_sums, %rd_off;".into());
    body.push("cvt.u64.u32 %rd_off, %r_b;".into());
    body.push("mul.lo.u64 %rd_off, %rd_off, %rd_plane_elems;".into());
    if out_shift > 0 {
        body.push(format!("shl.b64 %rd_off, %rd_off, {out_shift};"));
    }
    body.push("add.u64 %rd_out, %rd_out, %rd_off;".into());
    body.push("mul.wide.u32 %rd_row_off, %r_row, %r_N;".into());

    if col_loop {
        body.push("L_COL:".into());
    }
    if has_col_guard {
        body.push("setp.ge.u32 %p_oob, %r_col, %r_N;".into());
        body.push("@%p_oob bra L_EXIT;".into());
    }

    body.push("cvt.u64.u32 %rd_tmp, %r_col;".into());
    body.push("add.u64 %rd_in_plane, %rd_row_off, %rd_tmp;".into());
    body.push("shl.b64 %rd_tmp, %rd_in_plane, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_sums, %rd_tmp;".into());

    // Straight-line unrolled ascending `0..splits` reduction for `splits <= 32` for max load ILP
    // and zero loop overhead; bottom-tested `L_SP` loop for wider splits.
    if vec4 {
        body.push("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_ptr];".into());
        if use_loop {
            body.extend([
                "mov.u32 %r_sp, 1;".into(),
                "L_SP:".into(),
                "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                "ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];".into(),
                "add.f32 %f0, %f0, %f_v0;".into(),
                "add.f32 %f1, %f1, %f_v1;".into(),
                "add.f32 %f2, %f2, %f_v2;".into(),
                "add.f32 %f3, %f3, %f_v3;".into(),
                "add.u32 %r_sp, %r_sp, 1;".into(),
                format!("setp.lt.u32 %p_sp, %r_sp, {splits};"),
                "@%p_sp bra L_SP;".into(),
            ]);
        } else {
            for _ in 1..splits {
                body.extend([
                    "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                    "ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];".into(),
                    "add.f32 %f0, %f0, %f_v0;".into(),
                    "add.f32 %f1, %f1, %f_v1;".into(),
                    "add.f32 %f2, %f2, %f_v2;".into(),
                    "add.f32 %f3, %f3, %f_v3;".into(),
                ]);
            }
        }
    } else {
        body.push("ld.global.f32 %f0, [%rd_ptr];".into());
        if use_loop {
            body.extend([
                "mov.u32 %r_sp, 1;".into(),
                "L_SP:".into(),
                "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                "ld.global.f32 %f_v0, [%rd_ptr];".into(),
                "add.f32 %f0, %f0, %f_v0;".into(),
                "add.u32 %r_sp, %r_sp, 1;".into(),
                format!("setp.lt.u32 %p_sp, %r_sp, {splits};"),
                "@%p_sp bra L_SP;".into(),
            ]);
        } else {
            for _ in 1..splits {
                body.extend([
                    "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                    "ld.global.f32 %f_v0, [%rd_ptr];".into(),
                    "add.f32 %f0, %f0, %f_v0;".into(),
                ]);
            }
        }
    }

    if out_shift > 0 {
        body.push(format!("shl.b64 %rd_off, %rd_in_plane, {out_shift};"));
        body.push("add.u64 %rd_ptr, %rd_out, %rd_off;".into());
    } else {
        body.push("add.u64 %rd_ptr, %rd_out, %rd_in_plane;".into());
    }

    if vec4 {
        match spec.output_dtype {
            GemmOutputDType::F32 => {
                body.push("st.global.v4.f32 [%rd_ptr], {%f0, %f1, %f2, %f3};".into());
            }
            GemmOutputDType::Bf16 => {
                body.push("cvt.rn.bf16x2.f32 %b_vp0, %f1, %f0;".into());
                body.push("cvt.rn.bf16x2.f32 %b_vp1, %f3, %f2;".into());
                body.push("st.global.v2.b32 [%rd_ptr], {%b_vp0, %b_vp1};".into());
            }
            GemmOutputDType::F16 => {
                body.push("cvt.rn.f16x2.f32 %b_vp0, %f1, %f0;".into());
                body.push("cvt.rn.f16x2.f32 %b_vp1, %f3, %f2;".into());
                body.push("st.global.v2.b32 [%rd_ptr], {%b_vp0, %b_vp1};".into());
            }
            _ => unreachable!("batched finish admits only F32/Bf16/F16"),
        }
    } else {
        match spec.output_dtype {
            GemmOutputDType::F32 => {
                body.push("st.global.f32 [%rd_ptr], %f0;".into());
            }
            GemmOutputDType::Bf16 => {
                body.push("cvt.rn.bf16.f32 %h0, %f0;".into());
                body.push("st.global.b16 [%rd_ptr], %h0;".into());
            }
            GemmOutputDType::F16 => {
                body.push("cvt.rn.f16.f32 %h0, %f0;".into());
                body.push("st.global.b16 [%rd_ptr], %h0;".into());
            }
            _ => unreachable!("batched finish admits only F32/Bf16/F16"),
        }
    }
    if col_loop {
        let col_step = if vec4 { col_threads * 4 } else { col_threads };
        body.push(format!("add.u32 %r_col, %r_col, {col_step};"));
        body.push("bra L_COL;".into());
    }
    if has_col_guard {
        body.push("L_EXIT:".into());
    }
    body.push("ret;".into());

    let mut preds: Vec<String> = Vec::new();
    if has_col_guard {
        preds.push("%p_oob".into());
    }
    let mut u32s: Vec<String> = [
        "%r_M", "%r_N", "%r_tid", "%r_b", "%r_lc", "%r_lr", "%r_cx", "%r_cy", "%r_col", "%r_row",
        "%r_tmp",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if use_loop {
        preds.push("%p_sp".into());
        u32s.push("%r_sp".into());
    }
    let mut reg_decls = Vec::new();
    if !preds.is_empty() {
        reg_decls.push(PtxRegDecl::Named { ty: PtxType::Pred, names: preds });
    }
    reg_decls.extend([
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1"]),
        PtxRegDecl::Named { ty: PtxType::U32, names: u32s },
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_sums",
                "%rd_out",
                "%rd_plane_elems",
                "%rd_plane_stride",
                "%rd_row_off",
                "%rd_in_plane",
                "%rd_tmp",
                "%rd_off",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f0", "%f1", "%f2", "%f3", "%f_v0", "%f_v1", "%f_v2", "%f_v3"],
        ),
    ]);
    crate::codegen::gemm::epilogue::finish_ptx_kernel(kernel_name, params, threads, reg_decls, body)
}

/// Whether `build_batched_blackwell`'s warp-local SMEM coalesced store path can emit for `spec`:
/// whole launches keep `N` dynamic (`AnyPos`) and guard 16 B row alignment at runtime; fixed-`N`
/// ordered `Sums` launches (`Fixed(spec.n)`) prune the unreachable 16 B aligned branch (and key
/// `_ua` in `sums_key`) when `n * elem_bytes` is statically not 16 B aligned.
const fn batched_blackwell_smem_ep_n_aligned(
    partials_out: bool,
    n: u32,
    out_dtype: GemmOutputDType,
) -> bool {
    !partials_out
        || (n as u64)
            .saturating_mul(out_dtype.element_bytes() as u64)
            .is_multiple_of(16)
}

fn build_batched_blackwell(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    partials_out: bool,
) -> PtxKernel {
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let ep_out_dtype = if partials_out { GemmOutputDType::F32 } else { spec.output_dtype };
    let split_k = !partials_out && plan.splits > 1;
    let vec_red = crate::codegen::tma::target_reduces_vectors(spec.target_sm);
    let cfg = batched_contract(
        spec,
        plan,
        "// Stage 5.4 Blackwell tcgen05 3D-TMA Batched GEMM",
        partials_out,
    );
    build_spec_blackwell(
        &cfg,
        facts,
        kernel_name,
        params,
        batched_extra_regs(true),
        |body, staging| {
            emit_batched_common_prologue(body, spec, plan.splits, "L_EXIT", |b| {
                staging.emit_operand(b, 0, "a");
                staging.emit_operand(b, 1, "b");
            });
            emit_batched_ptr_offsets(body, spec, partials_out);
        },
        |body, drained| {
            let bias_ptr = (!partials_out && spec.epilogue.has_bias()).then_some("%rd_bias");
            let res_ptr = (!partials_out && spec.epilogue.has_residual()).then_some("%rd_res");
            let acc_ptr = (!partials_out && spec.accumulate).then_some("%rd_acc_in");
            let chunks_16 = tile_n / 16;
            let has_tail_8 = (tile_n % 16) == 8;
            // Reuse retired mainloop SMEM at offset 0 for warp-local coalesced 128-bit stores
            // (zero extra SMEM, eliminates 32-row-strided uncoalesced epilogue writes).
            let coalesced_res = !partials_out
                && !split_k
                && !spec.accumulate
                && matches!(spec.epilogue, GemmEpilogue::ResidualAdd)
                && matches!(
                    ep_out_dtype,
                    GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
                );
            let coalesced_acc = !partials_out
                && !split_k
                && spec.accumulate
                && matches!(spec.epilogue, GemmEpilogue::Plain)
                && matches!(
                    ep_out_dtype,
                    GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
                );
            let stage_eb = if coalesced_res || coalesced_acc {
                4u32
            } else {
                ep_out_dtype.element_bytes()
            };
            let want_rb = 16u32.saturating_mul(stage_eb);
            let smem_ep = ((tile_m == 64 || tile_m == 128)
                && want_rb >= 32
                && plan.smem_bytes >= tile_m * want_rb
                && batched_blackwell_smem_ep_n_aligned(partials_out, spec.n, ep_out_dtype))
                .then_some(BlackwellWarpSmem { off: 0, row_bytes: want_rb });
            let add_in = smem_ep.and(if coalesced_acc {
                Some(CoalescedAdd::Accumulate("%rd_acc_in"))
            } else if coalesced_res {
                Some(CoalescedAdd::Residual("%rd_res"))
            } else {
                None
            });
            let needs_b_elem = !partials_out
                && add_in.is_none()
                && (!matches!(spec.epilogue, GemmEpilogue::Plain) || spec.accumulate);
            if smem_ep.is_some() {
                body.push("fence.proxy.async.shared::cta;".into());
                body.push("bar.sync 0;".into());
                body.push("and.b32 %r_lane, %r_tid, 31;".into());
                if tile_m == 64 {
                    body.push("setp.lt.u32 %p_row_base, %r_lane, 16;".into());
                }
            }
            for cc in 0..chunks_16 {
                let off = cc * 16;
                emit_spec_tmem_ld(body, off, 16, drained);
                body.push(format!("add.u32 %r_gcol, %r_bcol, {off};"));
                if needs_b_elem {
                    for c in 0..16u32 {
                        let reg = format!("%f{c}");
                        body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                        body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_N;".into());
                        body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                        body.push(format!("@!%p_store bra L_BE_{cc}_{c};"));
                        emit_epilogue_elem_f32(
                            body, &reg, spec.epilogue, ep_out_dtype, spec.accurate,
                            bias_ptr, res_ptr, acc_ptr, "%r_grow", "%r_c1", "%r_N",
                        );
                        body.push(format!("L_BE_{cc}_{c}:"));
                    }
                }
                let regs: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
                if smem_ep.is_some() {
                    emit_blackwell_smem_coalesced_stores(
                        body, smem_ep, tile_m, false, &regs, ep_out_dtype, split_k, vec_red,
                        "%rd_out", add_in, "%r_grow", "%r_arow", "%r_gcol", "%r_N", "%r_M", false,
                        &format!("B{cc}"),
                    );
                } else {
                    emit_coalesced_row_stores(
                        body, &regs, ep_out_dtype, split_k, vec_red, "%rd_out", "%r_grow", "%r_gcol",
                        "%r_N", &format!("B{cc}"),
                    );
                }
            }
            if has_tail_8 {
                let needs_tail_elem = !partials_out
                    && (!matches!(spec.epilogue, GemmEpilogue::Plain) || spec.accumulate);
                let off = chunks_16 * 16;
                emit_spec_tmem_ld(body, off, 8, drained);
                body.push(format!("add.u32 %r_gcol, %r_bcol, {off};"));
                if needs_tail_elem {
                    for c in 0..8u32 {
                        let reg = format!("%f{c}");
                        body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                        body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_N;".into());
                        body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                        body.push(format!("@!%p_store bra L_BET_{c};"));
                        emit_epilogue_elem_f32(
                            body, &reg, spec.epilogue, ep_out_dtype, spec.accurate,
                            bias_ptr, res_ptr, acc_ptr, "%r_grow", "%r_c1", "%r_N",
                        );
                        body.push(format!("L_BET_{c}:"));
                    }
                }
                let regs: Vec<String> = (0..8u32).map(|c| format!("%f{c}")).collect();
                emit_coalesced_row_stores(
                    body, &regs, ep_out_dtype, split_k, vec_red, "%rd_out", "%r_grow", "%r_gcol",
                    "%r_N", "BT",
                );
            }
        },
    )
}

fn build_batched_hopper(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let cfg = batched_contract(spec, plan, "// Stage 5.4 Hopper warp-specialized WGMMA 3D-TMA Batched GEMM", false);
    build_spec_hopper(
        &cfg,
        kernel_name,
        params,
        batched_extra_regs(false),
        |body, staging| {
            emit_batched_common_prologue(body, spec, 1, "L_EARLY_EXIT", |b| {
                staging.emit_operand(b, 0, "a");
                staging.emit_operand(b, 1, "b");
            });
            emit_batched_ptr_offsets(body, spec, false);
        },
        |body, _acc_per_p, n_groups| {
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
                        body, &reg, spec.epilogue, spec.output_dtype, spec.accurate,
                        bias_ptr, res_ptr, acc_ptr, rreg, "%r_gcol", "%r_N",
                    );
                    emit_epilogue_store_f32(body, &reg, spec.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_N");
                    body.push(format!("{tag}:"));
                }
            }
        },
    )
}

fn build_batched_mma_sync(
    spec: BatchedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let cfg = batched_contract(spec, plan, "// Stage 5.4 Ampere/Ada/SM120 mma.sync 3D Batched GEMM", false);
    let extra_regs = batched_extra_regs(false);
    build_spec_mma_sync(
        &cfg,
        kernel_name,
        params,
        extra_regs,
        |body| {
            emit_batched_common_prologue(body, spec, 1, "L_EXIT", |b| {
                if plan.uses_tma {
                    b.push("mov.u64 %rd_tmap_a, tmap_a;".into());
                    b.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
                    b.push("mov.u64 %rd_tmap_b, tmap_b;".into());
                    b.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
                } else {
                    b.push("ld.param.u64 %rd_a, [p_a];".into());
                    b.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
                    b.push("ld.param.u64 %rd_b, [p_b];".into());
                    b.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
                }
            });
            emit_kbytes(body, spec.dtype);
            if !plan.uses_tma {
                let b_group = spec.effective_b_batch().map_or(1, |bb| spec.batch / bb);
                body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_kbytes;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_b;".into());
                body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_a, %rd_a, %rd_ep_off;".into());
                body.push("mul.wide.u32 %rd_ep_off, %r_N, %r_kbytes;".into());
                if b_group > 1 {
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_bb;".into());
                }
                body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_b, %rd_b, %rd_ep_off;".into());
            }
            emit_batched_ptr_offsets(body, spec, false);
        },
        |body, m_atoms, n_atoms, _acc_per_p| {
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
                            body, &reg, spec.epilogue, spec.output_dtype, spec.accurate,
                            bias_ptr, res_ptr, acc_ptr, rreg, "%r_gcol", "%r_N",
                        );
                        emit_epilogue_store_f32(body, &reg, spec.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_N");
                        body.push(format!("{tag}:"));
                    }
                }
            }
        },
    )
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
        let all_targets = [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm120a];
        syrk_chained_qkv_and_batched_match(64, 64, &all_targets);
        syrk_chained_qkv_and_batched_match(64, 65, &all_targets);
        // Multi-M-tile Sm120a TMA (tile_m=64 -> 2 M-tiles, 128 threads) and Hopper 2-WG (384 threads).
        syrk_chained_qkv_and_batched_match(128, 64, &[TargetSm::Sm120a, TargetSm::Sm90a]);
    }

    fn syrk_chained_qkv_and_batched_match(m: usize, k: usize, targets: &[TargetSm]) {
        // `cp.async` with `ldmatrix`, TMA with `wgmma`, TMA with `tcgen05`, and TMA with `ldmatrix`, which reads
        // swizzled tiles.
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

        // 1. SYRK `C[M,M] = A[M,K] @ A^T + C_in`.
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
        for &target_sm in targets {
            let syrk_tile = if matches!(target_sm, TargetSm::Sm90a) && m >= 128 { 128 } else { 64 };
            let gk = emit_syrk_ptx(SyrkSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                batch: None,
                m: m as u32,
                k: k as u32,
                a_km: false,
                accumulate: true,
                uses_pdl: false,
                requested_tile: syrk_tile,
            })
            .unwrap();
            if matches!(target_sm, TargetSm::Sm120a) {
                assert_eq!(gk.threads_per_block, 128);
            } else if matches!(target_sm, TargetSm::Sm90a) && m >= 128 {
                assert_eq!(gk.threads_per_block, 384);
            }
            let params = if gk.uses_tma {
                vec![
                    ("tmap_a", tensor_map(target_sm, &gk, 0, 0, [1, m, k])),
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
            let syrk_grid = [(m / syrk_tile as usize) as u32, (m / syrk_tile as usize) as u32];
            let res = run_ptx_grid(
                &gk.ptx_text,
                syrk_grid,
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
        for &target_sm in targets {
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
            if matches!(target_sm, TargetSm::Sm120a) {
                assert_eq!(gk.threads_per_block, 128);
            } else if matches!(target_sm, TargetSm::Sm90a) {
                // Hopper Chained QKV retains producer + consumer warpgroups (`>= 256` threads).
                assert!(gk.threads_per_block >= 256, "Hopper Chained must retain WGMMA warpgroups");
            }
            let params = if gk.uses_tma {
                vec![
                    ("tmap_x", tensor_map(target_sm, &gk, 0, 0, [1, m, k])),
                    ("tmap_w0", tensor_map(target_sm, &gk, 1, 1, [1, nq, k])),
                    ("tmap_w1", tensor_map(target_sm, &gk, 2, 2, [1, nk, k])),
                    ("tmap_w2", tensor_map(target_sm, &gk, 3, 3, [1, nv, k])),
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
            let ch_tile_m = if matches!(target_sm, TargetSm::Sm90a) {
                ((gk.threads_per_block / 128) - 1) * 64
            } else {
                64
            };
            let ch_gy = (m as u32).div_ceil(ch_tile_m);
            let res = run_ptx_grid(
                &gk.ptx_text,
                [1, ch_gy],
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

        // 3. 3D Batched GEMM (`B=2, M=m, N=64, K=k`, Bias + accumulate).
        let (batch, bn) = (2usize, 64usize);
        let ba = mk_mat(batch * m, k, 5);
        let bb = mk_mat(batch * bn, k, 8);
        let bbias: Vec<f32> = (0..batch * bn).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let bacc: Vec<f32> = (0..batch * m * bn).map(|i| ((i % 7) as f32) * 0.1).collect();
        for &target_sm in targets {
            let gk = emit_batched_gemm_ptx(BatchedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Bias,
                batch: batch as u32,
                b_batch: 0,
                m: m as u32,
                n: bn as u32,
                k: k as u32,
                a_km: false,
                b_kn: false,
                accumulate: true,
                uses_pdl: false,
                accurate: false,
                deterministic: false,
            })
            .unwrap();
            if matches!(target_sm, TargetSm::Sm120a) {
                assert_eq!(gk.threads_per_block, 128);
            } else if matches!(target_sm, TargetSm::Sm90a) && m >= 128 {
                assert_eq!(gk.threads_per_block, 384);
            }
            let mut params = if gk.uses_tma {
                vec![
                    ("tmap_a", tensor_map(target_sm, &gk, 0, 0, [batch, m, k])),
                    ("tmap_b", tensor_map(target_sm, &gk, 1, 1, [batch, bn, k])),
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
                ("p_n", ParamVal::U32(bn as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ]);
            let buffers = vec![
                bf16_bytes(&ba),
                bf16_bytes(&bb),
                to_f32_bytes(&bbias),
                to_f32_bytes(&bacc),
                vec![0u8; batch * m * bn * 4],
            ];
            let bg_gy = if matches!(target_sm, TargetSm::Sm90a) && m >= 128 { 1 } else { (m / 64) as u32 };
            let grid = [1, bg_gy, batch as u32];
            let res = run_ptx_grid_3d(&gk.ptx_text, grid, gk.threads_per_block, gk.smem_bytes, &params, buffers);
            let got = read_f32s(&res.buffers[4]);
            for b in 0..batch {
                for r in 0..m {
                    for c in 0..bn {
                        let at = (b * m + r) * bn + c;
                        let mut exp = (bbias[b * bn + c] + bacc[at]) as f64;
                        for kk in 0..k {
                            let (row, col) = ((b * m + r) * k, (b * bn + c) * k);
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
            requested_tile_m: 256,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let assert_typed_2cta = |label: &str, kern: &GeneratedKernel, expect_direct_2cta_tma: bool| {
            use crate::codegen::inst::{PtxInst, PtxStmt};
            assert_eq!(kern.formal_abi.required_cluster, [2, 1, 1], "{label} cluster ABI");
            assert_eq!(
                kern.module.kernels[0].directives.reqnctapercluster,
                Some([2, 1, 1]),
                "{label} cluster directive"
            );
            let stmts = kern.module.kernels[0]
                .body
                .stmts()
                .unwrap_or_else(|e| panic!("{label} PTX parse failed: {e}"));
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::Tcgen05Mma { group: 2, .. }, .. }
                )),
                "{label} must emit typed cta_group::2 MMA"
            );
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::Tcgen05Commit { group: 2, peers: Some(_), .. }, .. }
                )),
                "{label} must emit typed cta_group::2 multicast commit"
            );
            if expect_direct_2cta_tma {
                assert!(
                    stmts.iter().any(|s| matches!(
                        s,
                        PtxStmt::Op { inst: PtxInst::TmaLoad { cta_group_2: true, .. }, .. }
                    )),
                    "{label} must emit typed cta_group::2 TMA load"
                );
            }
        };
        // Explicit `requested_tile_m = 256` exercises 2-CTA emission directly (unforced CM02
        // pricing may legally choose 1-CTA on small 4-expert shapes).
        let gmm_plan = derive_gemm_plan(gmm_req, b300).unwrap();
        assert!(gmm_plan.uses_cta_group_2);
        assert_eq!((gmm_plan.tile_m, gmm_plan.cluster_ctas), (256, 2));
        let gmm_k = emit_grouped_gmm_ptx(GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: gmm_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert_typed_2cta("sm103 grouped_gmm swiglu 2-CTA", &gmm_k, true);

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
        let tgmm_k = emit_grouped_tgmm_ptx(GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: tgmm_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert_typed_2cta("sm103 grouped_tgmm 2-CTA", &tgmm_k, false);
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
    fn chained_gemm_four_outputs_non_first_widest_emulated() {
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

    #[test]
    fn batched_gemm_all_layouts_behavioral_ptx_eval() {
        let mk_mat = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + seed * 13) % 19) as f32 - 9.0) * 0.125)))
                .collect()
        };
        let run_case = |target_sm: TargetSm,
                        dtype: MmaDType,
                        [batch, m, n, k]: [usize; 4],
                        (a_km, b_kn): (bool, bool),
                        expect_tma: bool,
                        tol: f64| {
            let spec = BatchedGemmSpec {
                target_sm,
                dtype,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                batch: batch as u32,
                b_batch: 0,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                a_km,
                b_kn,
                accumulate: false,
                uses_pdl: false,
                accurate: false,
                deterministic: false,
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let planned = plan_batched_gemm_with_facts(spec, facts).unwrap();
            let plan = planned.launch_plan.unwrap();
            let grid = [
                (n as u32).div_ceil(plan.tile_n),
                (m as u32).div_ceil(plan.tile_m),
                batch as u32,
            ];
            assert_eq!(plan.splits, 1, "{target_sm} {dtype:?} batched plan must keep splits == 1");
            let total_ctas = grid[0] * grid[1] * grid[2];
            assert_eq!(
                plan.active_ctas,
                total_ctas,
                "{target_sm} {dtype:?} batched plan active_ctas must match launched grid {grid:?}"
            );
            let gk = emit_batched_gemm_ptx_with_facts(spec, facts).unwrap();
            assert_eq!(gk.uses_tma, expect_tma, "{target_sm} {dtype:?} ({m},{n},{k}) a_km={a_km} b_kn={b_kn}");
            let a_dims = if a_km { [batch, k, m] } else { [batch, m, k] };
            let b_dims = if b_kn { [batch, k, n] } else { [batch, n, k] };
            let elem_bytes = if dtype == MmaDType::Bf16 { 2u32 } else { 1u32 };
            let (a_bytes, b_bytes, a_f64, b_f64): (Vec<u8>, Vec<u8>, Vec<f64>, Vec<f64>) =
                if dtype == MmaDType::Bf16 {
                    let ba = mk_mat(batch * m * k, 3 + usize::from(a_km));
                    let bb = mk_mat(batch * n * k, 11 + usize::from(b_kn));
                    (
                        bf16_bytes(&ba),
                        bf16_bytes(&bb),
                        ba.iter().map(|&v| v as f64).collect(),
                        bb.iter().map(|&v| v as f64).collect(),
                    )
                } else {
                    let a_u8: Vec<u8> = (0..batch * k * m)
                        .map(|i| f32_to_e4m3fn_satfinite((((i * 5 + 3) % 13) as f32 - 6.0) * 0.25))
                        .collect();
                    let b_u8: Vec<u8> = (0..batch * k * n)
                        .map(|i| f32_to_e4m3fn_satfinite((((i * 7 + 1) % 11) as f32 - 5.0) * 0.25))
                        .collect();
                    let af = a_u8.iter().map(|&b| e4m3fn_to_f32(b) as f64).collect();
                    let bf = b_u8.iter().map(|&b| e4m3fn_to_f32(b) as f64).collect();
                    (a_u8, b_u8, af, bf)
                };
            let mut params = if gk.uses_tma {
                let mk_tma = |arg: usize, buf: usize, [batches, rows, cols]: [usize; 3]| {
                    let tma = &gk.formal_abi.tma_expectations[arg];
                    ParamVal::Tma3d {
                        buf,
                        batches: batches as u32,
                        rows: rows as u32,
                        cols: cols as u32,
                        box_rows: tma.box_dim[1],
                        box_cols: tma.box_dim[0],
                        elem_bytes,
                    }
                };
                vec![("tmap_a", mk_tma(0, 0, a_dims)), ("tmap_b", mk_tma(1, 1, b_dims))]
            } else {
                vec![("p_a", ParamVal::Buf(0)), ("p_b", ParamVal::Buf(1))]
            };
            params.extend([
                ("p_out", ParamVal::Buf(2)),
                ("p_batch", ParamVal::U32(batch as u32)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ]);
            let res = run_ptx_grid_3d(
                &gk.ptx_text,
                grid,
                gk.threads_per_block,
                gk.smem_bytes,
                &params,
                vec![a_bytes, b_bytes, vec![0u8; batch * m * n * 4]],
            );
            let got = read_f32s(&res.buffers[2]);
            for b in 0..batch {
                for r in 0..m {
                    for c in 0..n {
                        let mut exp = 0.0f64;
                        for kk in 0..k {
                            let av = if a_km { a_f64[(b * k + kk) * m + r] } else { a_f64[(b * m + r) * k + kk] };
                            let bv = if b_kn { b_f64[(b * k + kk) * n + c] } else { b_f64[(b * n + c) * k + kk] };
                            exp += av * bv;
                        }
                        let actual = got[(b * m + r) * n + c] as f64;
                        assert!(
                            (actual - exp).abs() < tol,
                            "{target_sm} {dtype:?} ({m},{n},{k}) a_km={a_km} b_kn={b_kn} mismatch at ({b},{r},{c}): got {actual} vs {exp}"
                        );
                    }
                }
            }
        };

        // Cover aligned 3D TMA (including 2-WG Hopper M=128) and unaligned staged/cp.async paths
        // across all non-default `(a_km, b_kn)` combinations on Blackwell, Hopper, and Ampere.
        for &(target_sm, dims, expect_tma) in &[
            (TargetSm::Sm103a, [2, 128, 64, 64], true),
            (TargetSm::Sm103a, [2, 65, 67, 65], false),
            (TargetSm::Sm90a, [2, 128, 64, 64], true),
            (TargetSm::Sm90a, [2, 65, 67, 65], false),
            (TargetSm::Sm80, [2, 65, 67, 65], false),
            (TargetSm::Sm120a, [2, 64, 64, 64], false),
        ] {
            for layouts in [(false, true), (true, false), (true, true)] {
                run_case(target_sm, MmaDType::Bf16, dims, layouts, expect_tma, 1e-3);
            }
        }
        // Aligned M=N=64 with odd K=1025 on B300 FP8 TMA, H100 BF16 TMA, and H100 FP8 staged+transposed.
        for &(target_sm, dtype, k, expect_tma) in &[
            (TargetSm::Sm90a, MmaDType::F8E4M3, 64usize, false),
            (TargetSm::Sm90a, MmaDType::F8E4M3, 1025usize, false),
            (TargetSm::Sm103a, MmaDType::F8E4M3, 1025usize, true),
            (TargetSm::Sm90a, MmaDType::Bf16, 1025usize, true),
        ] {
            run_case(target_sm, dtype, [2, 64, 64, k], (true, true), expect_tma, 1e-2);
        }
    }

    #[test]
    fn batched_and_km_syrk_behavioral_ptx_eval() {
        let mk_mat = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + seed * 11) % 17) as f32 - 8.0) * 0.125)))
                .collect()
        };
        let run_case = |target_sm: TargetSm,
                        batch: Option<usize>,
                        m: usize,
                        k: usize,
                        a_km: bool,
                        accumulate: bool,
                        expect_tma: bool| {
            let b_cnt = batch.unwrap_or(1);
            let spec = SyrkSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                batch: batch.map(|b| b as u32),
                m: m as u32,
                k: k as u32,
                a_km,
                accumulate,
                uses_pdl: false,
                requested_tile: 0,
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let planned = plan_syrk_with_facts(spec, facts).unwrap();
            let plan = planned.launch_plan.unwrap();
            let tiles = (m as u32).div_ceil(plan.tile_m);
            let grid = [tiles, tiles, b_cnt as u32];
            assert_eq!(plan.splits, 1);
            assert_eq!(plan.active_ctas, grid[0] * grid[1] * grid[2]);
            let gk = emit_syrk_ptx_with_facts(spec, facts).unwrap();
            assert_eq!(gk.uses_tma, expect_tma, "{target_sm} batch={batch:?} ({m},{k}) a_km={a_km}");

            let a_f32 = mk_mat(b_cnt * m * k, 3 + usize::from(a_km) + b_cnt);
            let a_bytes = bf16_bytes(&a_f32);
            let mut acc_f32 = vec![0.0f32; b_cnt * m * m];
            if accumulate {
                for b in 0..b_cnt {
                    for r in 0..m {
                        for c in 0..m {
                            // Deliberately asymmetric (`acc[r, c] != acc[c, r]`) so upper & lower
                            // triangle accumulator reads are both verified independently.
                            acc_f32[(b * m + r) * m + c] =
                                (((b * 7 + r * 13 + c * 5) % 19) as f32 - 9.0) * 0.25;
                        }
                    }
                }
            }
            let acc_bytes: Vec<u8> = acc_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            for &inplace in if accumulate { [false, true].as_slice() } else { [false].as_slice() } {
                let mut buffers = vec![a_bytes.clone()];
                let mut params: Vec<(&str, ParamVal)> = if gk.uses_tma {
                    let tma = &gk.formal_abi.tma_expectations[0];
                    let (rows, cols) = if a_km { (k, m) } else { (m, k) };
                    let p = if let Some(b) = batch {
                        ParamVal::Tma3d {
                            buf: 0,
                            batches: b as u32,
                            rows: rows as u32,
                            cols: cols as u32,
                            box_rows: tma.box_dim[1],
                            box_cols: tma.box_dim[0],
                            elem_bytes: 2,
                        }
                    } else {
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: rows as u32,
                            cols: cols as u32,
                            box_rows: tma.box_dim[1],
                            box_cols: tma.box_dim[0],
                            elem_bytes: 2,
                        }
                    };
                    vec![("tmap_a", p)]
                } else {
                    vec![("p_a", ParamVal::Buf(0))]
                };
                let out_idx = if accumulate && inplace {
                    let idx = buffers.len();
                    buffers.push(acc_bytes.clone());
                    params.push(("p_acc_in", ParamVal::Buf(idx)));
                    params.push(("p_out", ParamVal::Buf(idx)));
                    idx
                } else {
                    if accumulate {
                        params.push(("p_acc_in", ParamVal::Buf(buffers.len())));
                        buffers.push(acc_bytes.clone());
                    }
                    let idx = buffers.len();
                    buffers.push(vec![0u8; b_cnt * m * m * 4]);
                    params.push(("p_out", ParamVal::Buf(idx)));
                    idx
                };
                if let Some(b) = batch {
                    params.push(("p_batch", ParamVal::U32(b as u32)));
                }
                params.push(("p_m", ParamVal::U32(m as u32)));
                params.push(("p_k", ParamVal::U32(k as u32)));

                let res = run_ptx_grid_3d(&gk.ptx_text, grid, gk.threads_per_block, gk.smem_bytes, &params, buffers);
                let got = read_f32s(&res.buffers[out_idx]);
                for b in 0..b_cnt {
                    for r in 0..m {
                        for c in 0..m {
                            let mut exp = if accumulate { acc_f32[(b * m + r) * m + c] as f64 } else { 0.0 };
                            for kk in 0..k {
                                let av = if a_km { a_f32[(b * k + kk) * m + r] } else { a_f32[(b * m + r) * k + kk] } as f64;
                                let bv = if a_km { a_f32[(b * k + kk) * m + c] } else { a_f32[(b * m + c) * k + kk] } as f64;
                                exp += av * bv;
                            }
                            let actual = got[(b * m + r) * m + c] as f64;
                            assert!(
                                (actual - exp).abs() < 1e-3,
                                "{target_sm} batch={batch:?} ({m},{k}) a_km={a_km} acc={accumulate} inplace={inplace} mismatch at ({b},{r},{c}): {actual} vs {exp}"
                            );
                        }
                    }
                }
            }
        };

        for &(sm, expect_tma) in &[(TargetSm::Sm103a, true), (TargetSm::Sm90a, true), (TargetSm::Sm80, false)] {
            run_case(sm, None, 64, 64, true, false, expect_tma);
            run_case(sm, Some(2), 64, 64, false, true, expect_tma);
            run_case(sm, Some(2), 64, 96, true, false, expect_tma);
            // Odd K=65 forces non-TMA staged/cp.async path for `a_km=false` and stays TMA for aligned `M=64, a_km=true` on Hopper/Blackwell.
            run_case(sm, Some(2), 64, 65, false, false, false);
            run_case(sm, Some(2), 65, 65, true, false, false);
        }
    }

    #[test]
    fn blackwell_batched_gemm_split_k_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid_3d,
        };
        use crate::codegen::tma::{BufferContract, BufferDType};

        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let (batch, m, n, k_plan) = (3usize, 64usize, 64usize, 512usize);
        let spec = BatchedGemmSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            batch: batch as u32,
            b_batch: 0,
            m: m as u32,
            n: n as u32,
            k: k_plan as u32,
            a_km: false,
            b_kn: false,
            accumulate: false,
            uses_pdl: false,
            accurate: false,
            deterministic: false,
        };
        let planned = plan_batched_gemm_with_facts(spec, facts).unwrap();
        let lp = planned.launch_plan.unwrap();
        assert!(lp.splits > 1, "B=3 M=64 N=64 K=512 on B300 must split K, got {lp:?}");
        assert_eq!(lp.active_ctas, (batch as u32) * lp.splits);
        assert_eq!(planned.formal_abi.zeroed_ret_indices, vec![0]);
        let det_planned = plan_batched_gemm_with_facts(BatchedGemmSpec { deterministic: true, ..spec }, facts).unwrap();
        assert_eq!(det_planned.launch_plan.unwrap().splits, 1, "deterministic batched GEMM must disable atomic split-K");
        assert!(det_planned.formal_abi.zeroed_ret_indices.is_empty());
        let gk = emit_batched_gemm_ptx_with_facts(spec, facts).unwrap();
        assert!(gk.ptx_text.contains("red.global.add"));

        let make_ab = |k_len: usize| -> (Vec<f32>, Vec<f32>) {
            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            (
                (0..batch * m * k_len).map(|i| r_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.0625)).collect(),
                (0..batch * n * k_len).map(|i| r_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.0625)).collect(),
            )
        };
        for k in [k_plan, 128usize] {
            let (a, b) = make_ab(k);
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let grid = gk.formal_abi.eval_launch(sm, &ops, &rets, &[], None).unwrap().grid();
            assert_eq!(grid[2], (batch as u32) * lp.splits);
            let (ta, tb) = (&gk.formal_abi.tma_expectations[0], &gk.formal_abi.tma_expectations[1]);
            let params = [
                ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 0, batches: batch as u32, rows: m as u32, cols: k as u32, box_rows: ta.box_dim[1], box_cols: ta.box_dim[0], elem_bytes: 2 }), ta.swizzle)),
                ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: batch as u32, rows: n as u32, cols: k as u32, box_rows: tb.box_dim[1], box_cols: tb.box_dim[0], elem_bytes: 2 }), tb.swizzle)),
                ("p_out", ParamVal::Buf(2)), ("p_batch", ParamVal::U32(batch as u32)),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
            ];
            let res = run_ptx_grid_3d(&gk.ptx_text, grid, gk.threads_per_block, gk.smem_bytes, &params, vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; batch * m * n * 4]]);
            assert_batched_gemm_near(&a, &b, &read_f32s(&res.buffers[2]), (batch, m, n, k), 2e-3, &format!("Split-K BatchedGemm K={k}"));
        }
    }

    fn assert_batched_gemm_near(
        a: &[f32],
        b: &[f32],
        got: &[f32],
        (batch, m, n, k): (usize, usize, usize, usize),
        tol: f64,
        label: &str,
    ) {
        for bi in 0..batch {
            for r in 0..m {
                for c in 0..n {
                    let exp: f64 = (0..k)
                        .map(|kk| f64::from(a[(bi * m + r) * k + kk]) * f64::from(b[(bi * n + c) * k + kk]))
                        .sum();
                    let actual = f64::from(got[(bi * m + r) * n + c]);
                    assert!(
                        (actual - exp).abs() < tol * exp.abs().max(1.0),
                        "{label} mismatch at ({bi},{r},{c}): {actual} vs {exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn blackwell_batched_gemm_ordered_split_pair_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f16_to_f32, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid_3d,
        };
        use crate::codegen::tma::{BufferContract, BufferDType};

        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        // Exercise vectorized v4 (F32, F16, Bf16) and unaligned scalar N=66 with partial M=65,
        // both under deterministic=true and deterministic=false (zero atomics, zero memset).
        let mk_bf16_spec = |target_sm, output_dtype, batch, b_batch, m, n, k, deterministic| BatchedGemmSpec {
            target_sm, dtype: MmaDType::Bf16, output_dtype, epilogue: GemmEpilogue::Plain,
            batch: batch as u32, b_batch: b_batch as u32, m: m as u32, n: n as u32, k: k as u32,
            a_km: false, b_kn: false, accumulate: false, uses_pdl: false, accurate: false, deterministic,
        };
        for &(out_dt, out_buf_dt, batch, m, n, k, det) in &[
            (GemmOutputDType::Bf16, BufferDType::Bf16, 3usize, 64usize, 64usize, 512usize, true),
            (GemmOutputDType::F32, BufferDType::F32, 3, 64, 64, 512, true),
            (GemmOutputDType::F16, BufferDType::F16, 3, 64, 64, 512, false),
            (GemmOutputDType::Bf16, BufferDType::Bf16, 2, 65, 66, 512, true),
        ] {
            let spec = mk_bf16_spec(sm, out_dt, batch, 0, m, n, k, det);
            let planned = plan_batched_gemm_pair_with_facts(spec, facts)
                .unwrap()
                .unwrap_or_else(|| panic!("expected planned ordered SplitPair for {out_dt:?} {batch}x{m}x{n}x{k}"));
            let lp = planned.sums.launch_plan.unwrap();
            let pair = emit_batched_gemm_pair_with_facts(spec, facts)
                .unwrap()
                .unwrap_or_else(|| panic!("expected ordered SplitPair for {out_dt:?} {batch}x{m}x{n}x{k}"));
            assert!(!pair.zero_scratch);
            assert!(pair.sums.formal_abi.zeroed_ret_indices.is_empty());
            assert!(pair.finish.formal_abi.zeroed_ret_indices.is_empty());
            for kmod in [&pair.sums, &pair.finish] {
                let stmts = kmod.module.kernels[0].body.stmts().unwrap();
                assert!(!stmts.iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::RedGlobal { .. }
                            | crate::codegen::inst::PtxInst::TmaReduceAdd { .. },
                        ..
                    }
                )));
            }
            assert!(lp.splits > 1);
            assert_eq!(pair.scratch_bytes, (batch * m * n * 4 * lp.splits as usize) as u64);

            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            let a: Vec<f32> = (0..batch * m * k).map(|i| r_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.0625)).collect();
            let b: Vec<f32> = (0..batch * n * k).map(|i| r_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.0625)).collect();
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: out_buf_dt, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let sums_grid = pair.sums.formal_abi.eval_launch(sm, &ops, &[], &[], None).unwrap().grid();
            let finish_grid = pair.finish.formal_abi.eval_launch(sm, &ops, &rets, &[], None).unwrap().grid();
            assert_eq!(sums_grid[2], (batch as u32) * lp.splits);
            assert_eq!(finish_grid[2], batch as u32);

            let (ta, tb) = (&pair.sums.formal_abi.tma_expectations[0], &pair.sums.formal_abi.tma_expectations[1]);
            // Poison scratch with qNaN to prove `zero_scratch = false` overwrites every element.
            let sentinel_scratch: Vec<u8> = (0..(pair.scratch_bytes as usize) / 4)
                .flat_map(|_| f32::NAN.to_le_bytes())
                .collect();
            let sums_params = [
                ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 0, batches: batch as u32, rows: m as u32, cols: k as u32, box_rows: ta.box_dim[1], box_cols: ta.box_dim[0], elem_bytes: 2 }), ta.swizzle)),
                ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: batch as u32, rows: n as u32, cols: k as u32, box_rows: tb.box_dim[1], box_cols: tb.box_dim[0], elem_bytes: 2 }), tb.swizzle)),
                ("p_out", ParamVal::Buf(2)), ("p_batch", ParamVal::U32(batch as u32)),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
            ];
            let sums_res = run_ptx_grid_3d(&pair.sums.ptx_text, sums_grid, pair.sums.threads_per_block, pair.sums.smem_bytes, &sums_params, vec![bf16_bytes(&a), bf16_bytes(&b), sentinel_scratch]);
            let out_bytes = batch * m * n * (out_dt.element_bytes() as usize);
            let finish_params = [
                ("p_sums", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)),
            ];
            let finish_res = run_ptx_grid_3d(&pair.finish.ptx_text, finish_grid, pair.finish.threads_per_block, pair.finish.smem_bytes, &finish_params, vec![sums_res.buffers[2].clone(), vec![0u8; out_bytes]]);
            let got: Vec<f32> = match out_dt {
                GemmOutputDType::F32 => read_f32s(&finish_res.buffers[1]),
                GemmOutputDType::Bf16 => read_bf16s(&finish_res.buffers[1]),
                GemmOutputDType::F16 => finish_res.buffers[1]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                _ => unreachable!(),
            };
            let tol = if out_dt == GemmOutputDType::F32 { 2e-3 } else { 2e-2 };
            assert_batched_gemm_near(&a, &b, &got, (batch, m, n, k), tol, &format!("Ordered SplitPair BatchedGemm {out_dt:?} {batch}x{m}x{n}x{k}"));
        }

        // Strided broadcast dim-3 (`B[b / (batch / b_batch), N, K]`): verify pow2 (`4 / 1`) and
        // non-pow2 (`6 / 2`) across Blackwell 3D TMA (+ Ordered SplitPair), Hopper 3D TMA, SM120a 3D TMA, and Ampere.
        for &(target_sm, batch, b_batch, m, n, k, use_pair) in &[
            (TargetSm::Sm103a, 6usize, 2usize, 64usize, 64usize, 64usize, false),
            (TargetSm::Sm103a, 4, 1, 64, 64, 512, true),
            (TargetSm::Sm90a, 6, 2, 64, 64, 64, false),
            (TargetSm::Sm120a, 6, 2, 64, 64, 64, false),
            (TargetSm::Sm80, 6, 2, 64, 64, 64, false),
        ] {
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let spec = mk_bf16_spec(target_sm, GemmOutputDType::F32, batch, b_batch, m, n, k, true);
            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            let a: Vec<f32> = (0..batch * m * k).map(|i| r_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.0625)).collect();
            let b: Vec<f32> = (0..b_batch * n * k).map(|i| r_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625)).collect();
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [b_batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let got = if use_pair {
                let pair = emit_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
                let (ta, tb) = (&pair.sums.formal_abi.tma_expectations[0], &pair.sums.formal_abi.tma_expectations[1]);
                let sums_grid = pair.sums.formal_abi.eval_launch(target_sm, &ops, &[], &[], None).unwrap().grid();
                let finish_grid = pair.finish.formal_abi.eval_launch(target_sm, &ops, &rets, &[], None).unwrap().grid();
                let sres = run_ptx_grid_3d(
                    &pair.sums.ptx_text, sums_grid, pair.sums.threads_per_block, pair.sums.smem_bytes,
                    &[
                        ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 0, batches: batch as u32, rows: m as u32, cols: k as u32, box_rows: ta.box_dim[1], box_cols: ta.box_dim[0], elem_bytes: 2 }), ta.swizzle)),
                        ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: b_batch as u32, rows: n as u32, cols: k as u32, box_rows: tb.box_dim[1], box_cols: tb.box_dim[0], elem_bytes: 2 }), tb.swizzle)),
                        ("p_out", ParamVal::Buf(2)), ("p_batch", ParamVal::U32(batch as u32)),
                        ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                    ],
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; pair.scratch_bytes as usize]],
                );
                let fres = run_ptx_grid_3d(
                    &pair.finish.ptx_text, finish_grid, pair.finish.threads_per_block, pair.finish.smem_bytes,
                    &[("p_sums", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)), ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32))],
                    vec![sres.buffers[2].clone(), vec![0u8; batch * m * n * 4]],
                );
                read_f32s(&fres.buffers[1])
            } else {
                let gk = emit_batched_gemm_ptx_with_facts(spec, facts).unwrap();
                let grid = gk.formal_abi.eval_launch(target_sm, &ops, &rets, &[], None).unwrap().grid();
                let mut params: Vec<(&str, ParamVal)> = if gk.formal_abi.tma_expectations.is_empty() {
                    vec![("p_a", ParamVal::Buf(0)), ("p_b", ParamVal::Buf(1))]
                } else {
                    let (ta, tb) = (&gk.formal_abi.tma_expectations[0], &gk.formal_abi.tma_expectations[1]);
                    vec![
                        ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 0, batches: batch as u32, rows: m as u32, cols: k as u32, box_rows: ta.box_dim[1], box_cols: ta.box_dim[0], elem_bytes: 2 }), ta.swizzle)),
                        ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: b_batch as u32, rows: n as u32, cols: k as u32, box_rows: tb.box_dim[1], box_cols: tb.box_dim[0], elem_bytes: 2 }), tb.swizzle)),
                    ]
                };
                params.extend([
                    ("p_out", ParamVal::Buf(2)), ("p_batch", ParamVal::U32(batch as u32)),
                    ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                ]);
                let res = run_ptx_grid_3d(
                    &gk.ptx_text, grid, gk.threads_per_block, gk.smem_bytes, &params,
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; batch * m * n * 4]],
                );
                read_f32s(&res.buffers[2])
            };
            let b_group = batch / b_batch;
            for bi in 0..batch {
                let bb = bi / b_group;
                for r in [0usize, 17, m - 1] {
                    for c in [0usize, 19, n - 1] {
                        let exp: f64 = (0..k)
                            .map(|kk| f64::from(a[(bi * m + r) * k + kk]) * f64::from(b[(bb * n + c) * k + kk]))
                            .sum();
                        let actual = f64::from(got[(bi * m + r) * n + c]);
                        assert!(
                            (actual - exp).abs() < 2e-3 * exp.abs().max(1.0),
                            "Broadcast BatchedGemm {target_sm:?} {batch}/{b_batch} pair={use_pair} ({bi},{r},{c}): {actual} vs {exp}"
                        );
                    }
                }
            }
        }
        // Reject non-divisor `b_batch`.
        assert!(plan_batched_gemm_with_facts(
            BatchedGemmSpec {
                target_sm: TargetSm::Sm103a, dtype: MmaDType::Bf16, output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain, batch: 6, b_batch: 4, m: 64, n: 64, k: 64,
                a_km: false, b_kn: false, accumulate: false, uses_pdl: false, accurate: false, deterministic: true,
            },
            facts,
        ).is_err());

        // Distinct symbols when `col_exact` toggles the column tail guard (`N=124` vs `N=128`).
        let mk_pair_spec = |batch: u32, m: u32, n: u32, k: u32| BatchedGemmSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            batch,
            b_batch: 0,
            m,
            n,
            k,
            a_km: false,
            b_kn: false,
            accumulate: false,
            uses_pdl: false,
            accurate: false,
            deterministic: true,
        };
        let p124 = plan_batched_gemm_pair_with_facts(mk_pair_spec(1, 65, 124, 512), facts).unwrap().unwrap();
        let p128 = plan_batched_gemm_pair_with_facts(mk_pair_spec(1, 65, 128, 512), facts).unwrap().unwrap();
        assert_ne!(
            p124.finish.kernel_name, p128.finish.kernel_name,
            "col_exact=false (N=124) and col_exact=true (N=128) must not share a finish symbol"
        );

        // Exercise >32-split looped `L_SP` finish AND >64 finish CTAs (so `verify_launch_scratch_coverage`
        // actually runs `machine/affine`, not the <=64 CTA exhaustive path), plus bit-exact emulation
        // for every finish path (vec4 `L_SP`, scalar tail `L_SP`, and `col_loop`):
        // - `(1, 64, 64, 20_480)`: `splits = 40 > 32`, `vec4`, `col_exact`, bit-exact 4-lane emulation
        // - `(2, 128, 128, 32_768)`: `splits > 32`, `vec4`, `col_exact`, 128 finish CTAs (`machine/affine`)
        // - `(1, 65, 62, 32_768)`: `splits > 32`, scalar, thread-only tail guard, 65 finish CTAs (`machine/affine` + emulation)
        // - `(1, 65, 1030, 512)`: `col_loop`, odd `M`, 65 finish CTAs (`machine/affine` + emulation)
        for &(batch, m, n, k, expect_gt_32, expect_gt_64_ctas, run_emu) in &[
            (1usize, 64usize, 64usize, 20_480usize, true, false, true),
            (2, 128, 128, 32_768, true, true, false),
            (1, 65, 62, 32_768, true, true, true),
            (1, 65, 1030, 512, false, true, true),
        ] {
            let spec = mk_pair_spec(batch as u32, m as u32, n as u32, k as u32);
            let planned = plan_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
            let splits = planned.sums.launch_plan.unwrap().splits as usize;
            if expect_gt_32 {
                assert!(splits > 32, "{batch}x{m}x{n}x{k} must exercise >32-split loop, got splits={splits}");
            } else {
                assert!(splits > 1, "{batch}x{m}x{n}x{k} must split K, got splits={splits}");
            }
            let pair = emit_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let finish_grid = pair.finish.formal_abi.eval_launch(sm, &ops, &rets, &[], None).unwrap().grid();
            let finish_ctas = u64::from(finish_grid[0]) * u64::from(finish_grid[1]) * u64::from(finish_grid[2]);
            if expect_gt_64_ctas {
                assert!(finish_ctas > 64, "{batch}x{m}x{n}x{k} finish must exceed 64 CTAs to exercise affine, got {finish_ctas}");
            }
            crate::codegen::protocol::verify_launch_scratch_coverage(
                &pair.sums.module.kernels[0],
                &pair.sums.formal_abi,
                sm,
                &ops,
                &[],
                &[],
            )
            .unwrap_or_else(|e| panic!("sums affine scratch coverage failed on {batch}x{m}x{n}x{k}: {e}"));
            crate::codegen::protocol::verify_launch_scratch_coverage(
                &pair.finish.module.kernels[0],
                &pair.finish.formal_abi,
                sm,
                &ops,
                &rets,
                &[],
            )
            .unwrap_or_else(|e| panic!("finish affine scratch coverage failed on {batch}x{m}x{n}x{k}: {e}"));
            if !run_emu {
                continue;
            }
            // Verify finish kernel reduces synthetic partial planes in exact ascending `0..splits` order.
            let mut sums_buf = vec![0u8; batch * splits * m * n * 4];
            let mut expected = vec![0.0f32; batch * m * n];
            for bi in 0..batch {
                for sp in 0..splits {
                    for r in 0..m {
                        for c in 0..n {
                            let v = if sp == 0 {
                                16_777_216.0f32
                            } else {
                                (((bi * 13 + sp * 7 + r * 3 + c * 5) % 11) as f32 - 5.0) * 0.25
                            };
                            let idx = ((bi * splits + sp) * m + r) * n + c;
                            sums_buf[idx * 4..(idx + 1) * 4].copy_from_slice(&v.to_le_bytes());
                            expected[(bi * m + r) * n + c] += v;
                        }
                    }
                }
            }
            let finish_params = [
                ("p_sums", ParamVal::Buf(0)),
                ("p_out", ParamVal::Buf(1)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
            ];
            let res = run_ptx_grid_3d(
                &pair.finish.ptx_text,
                finish_grid,
                pair.finish.threads_per_block,
                pair.finish.smem_bytes,
                &finish_params,
                vec![sums_buf, vec![0u8; batch * m * n * 4]],
            );
            let got = read_f32s(&res.buffers[1]);
            for idx in 0..batch * m * n {
                assert_eq!(
                    got[idx].to_bits(),
                    expected[idx].to_bits(),
                    "finish exact ascending sum mismatch on {batch}x{m}x{n} splits={splits} at {idx}: {} vs {}",
                    got[idx],
                    expected[idx]
                );
            }
        }
    }

    #[test]
    fn blackwell_syrk_and_batched_half_smem_2cta_and_coalesced_mirror_exact() {
        use crate::codegen::machine::launch::read_bf16s;
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let half_room = (b300.smem_per_sm / 2).saturating_sub(b300.reserved_smem_per_cta);
        let mk_dyadic = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + seed * 7 + 1) % 9) as f32 - 4.0) * 0.125)))
                .collect()
        };

        // 1. Multi-wave Blackwell SYRK caps stages to half-SMEM (2 CTAs/SM).
        let big_syrk = SyrkSpec {
            target_sm: TargetSm::Sm103a,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            batch: Some(3328),
            m: 512,
            k: 2048,
            a_km: false,
            accumulate: false,
            uses_pdl: false,
            requested_tile: 0,
        };
        let big_syrk_p = plan_syrk_with_facts(big_syrk, b300).unwrap().launch_plan.unwrap();
        assert_eq!((big_syrk_p.tile_m, big_syrk_p.stages), (128, 3));
        assert!(big_syrk_p.smem_bytes <= half_room, "SYRK must fit half-SMEM: {big_syrk_p:?}");
        let big_syrk_k = emit_syrk_ptx_with_facts(big_syrk, b300).unwrap();
        assert_eq!(big_syrk_k.module.kernels[0].directives.minnctapersm, Some(2));

        // 2. Coalesced SMEM upper + transposed mirror SYRK on both `tile=128` (`B=2, M=256, K=128`)
        //    and `tile=64` (`B=1, M=128, K=64`): exact dyadic FP32 + exact bitwise symmetry.
        let b300_2 = NvidiaTargetFacts { multiprocessors: 2, ..b300 };
        for (b_cnt, m, k, req_tile) in [(2usize, 256usize, 128usize, 0u32), (1, 128, 64, 64)] {
            let spec = SyrkSpec {
                target_sm: TargetSm::Sm103a,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                batch: Some(b_cnt as u32),
                m: m as u32,
                k: k as u32,
                a_km: false,
                accumulate: false,
                uses_pdl: false,
                requested_tile: req_tile,
            };
            let gk = emit_syrk_ptx_with_facts(spec, b300_2).unwrap();
            let tma = &gk.formal_abi.tma_expectations[0];
            let tiles = (m as u32) / if req_tile > 0 { req_tile } else { 128 };
            let a = mk_dyadic(b_cnt * m * k, b_cnt + m);
            let res = run_ptx_grid_3d(
                &gk.ptx_text,
                [tiles, tiles, b_cnt as u32],
                gk.threads_per_block,
                gk.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Swizzled(
                            Box::new(ParamVal::Tma3d {
                                buf: 0,
                                batches: b_cnt as u32,
                                rows: m as u32,
                                cols: k as u32,
                                box_rows: tma.box_dim[1],
                                box_cols: tma.box_dim[0],
                                elem_bytes: 2,
                            }),
                            tma.swizzle,
                        ),
                    ),
                    ("p_out", ParamVal::Buf(1)),
                    ("p_batch", ParamVal::U32(b_cnt as u32)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![bf16_bytes(&a), vec![0u8; b_cnt * m * m * 4]],
            );
            let got = read_f32s(&res.buffers[1]);
            for b in 0..b_cnt {
                for r in 0..m {
                    for c in 0..m {
                        let dot: f64 = (0..k)
                            .map(|kk| f64::from(a[(b * m + r) * k + kk]) * f64::from(a[(b * m + c) * k + kk]))
                            .sum();
                        let g = got[(b * m + r) * m + c];
                        let gm = got[(b * m + c) * m + r];
                        assert!(
                            g == dot as f32 && g.to_bits() == gm.to_bits(),
                            "SYRK tile={req_tile} ({b},{r},{c}): got={g} mirror={gm} exp={dot}",
                        );
                    }
                }
            }
        }

        // 3. Multi-wave Blackwell Batched GEMM (`b_kn=true`, `N>=256`) selects `128x256x64 st=2`
        //    (half-SMEM, 2 CTAs/SM) and matches exact rounded BF16 across all elements.
        let big_bg = BatchedGemmSpec {
            target_sm: TargetSm::Sm103a,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            batch: 3328,
            b_batch: 0,
            m: 512,
            n: 2048,
            k: 512,
            a_km: false,
            b_kn: true,
            accumulate: false,
            deterministic: false,
            accurate: false,
            uses_pdl: false,
        };
        let big_bg_p = plan_batched_gemm_with_facts(big_bg, b300).unwrap().launch_plan.unwrap();
        assert_eq!((big_bg_p.tile_m, big_bg_p.tile_n, big_bg_p.stages), (128, 256, 2));
        assert!(big_bg_p.smem_bytes <= half_room, "BatchedGemm 128x256 must fit half-SMEM: {big_bg_p:?}");
        let big_bg_k = emit_batched_gemm_ptx_with_facts(big_bg, b300).unwrap();
        assert_eq!(big_bg_k.module.kernels[0].directives.minnctapersm, Some(2));

        let (bg_b, bg_m, bg_n, bg_k) = (2usize, 128usize, 256usize, 128usize);
        let small_bg = BatchedGemmSpec {
            batch: bg_b as u32,
            m: bg_m as u32,
            n: bg_n as u32,
            k: bg_k as u32,
            ..big_bg
        };
        let bg_p = plan_batched_gemm_with_facts(small_bg, b300_2).unwrap().launch_plan.unwrap();
        assert_eq!((bg_p.tile_m, bg_p.tile_n, bg_p.stages), (128, 256, 2));
        let bg_gk = emit_batched_gemm_ptx_with_facts(small_bg, b300_2).unwrap();
        let ta = &bg_gk.formal_abi.tma_expectations[0];
        let tb = &bg_gk.formal_abi.tma_expectations[1];
        let a_bg = mk_dyadic(bg_b * bg_m * bg_k, 3);
        let b_bg = mk_dyadic(bg_b * bg_k * bg_n, 11);
        let bg_res = run_ptx_grid_3d(
            &bg_gk.ptx_text,
            [1, 1, bg_b as u32],
            bg_gk.threads_per_block,
            bg_gk.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma3d {
                            buf: 0, batches: bg_b as u32, rows: bg_m as u32, cols: bg_k as u32,
                            box_rows: ta.box_dim[1], box_cols: ta.box_dim[0], elem_bytes: 2,
                        }),
                        ta.swizzle,
                    ),
                ),
                (
                    "tmap_b",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma3d {
                            buf: 1, batches: bg_b as u32, rows: bg_k as u32, cols: bg_n as u32,
                            box_rows: tb.box_dim[1], box_cols: tb.box_dim[0], elem_bytes: 2,
                        }),
                        tb.swizzle,
                    ),
                ),
                ("p_out", ParamVal::Buf(2)),
                ("p_batch", ParamVal::U32(bg_b as u32)),
                ("p_m", ParamVal::U32(bg_m as u32)),
                ("p_n", ParamVal::U32(bg_n as u32)),
                ("p_k", ParamVal::U32(bg_k as u32)),
            ],
            vec![bf16_bytes(&a_bg), bf16_bytes(&b_bg), vec![0u8; bg_b * bg_m * bg_n * 2]],
        );
        let bg_got = read_bf16s(&bg_res.buffers[2]);
        for b in 0..bg_b {
            for r in 0..bg_m {
                for c in 0..bg_n {
                    let dot: f64 = (0..bg_k)
                        .map(|kk| f64::from(a_bg[(b * bg_m + r) * bg_k + kk]) * f64::from(b_bg[(b * bg_k + kk) * bg_n + c]))
                        .sum();
                    let exp = bf16_to_f32(f32_to_bf16(dot as f32));
                    let g = bg_got[(b * bg_m + r) * bg_n + c];
                    assert!(g == exp, "BatchedGemm 128x256 b_kn ({b},{r},{c}): got={g} exp={exp}");
                }
            }
        }
    }
}
