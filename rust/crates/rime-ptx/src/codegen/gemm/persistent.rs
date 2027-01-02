//! Dense products with persistent work distribution and shared-memory staging.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;
use rime_schedule::gemm_programs::{ClusterProduct, Distribution, build_cluster_product};
use rime_schedule::tile_graph::{GridRemap, TiledScheduleLowerer};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
    GridDimRule, ScalarParamRule, ScratchFactor, derive_expected_tma_spec,
    derive_expected_tma_spec_with_dtype, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::schedule::{LoweredSchedule, NvidiaPtxLowerer};
use crate::codegen::cute::{self, CopyAtom, TmaCopyMode};
use crate::codegen::cute::schedule::{Packing, WarpgroupStage};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::hooked::{Extents, Hooked, Hooks, Read, Role};
use crate::codegen::hooks::Extent;
use crate::codegen::gemm::epilogue::{
    GemmAbiBuilder, GemmEpilogueScales, NMinorB, PlannedGemmKernel, SplitFinishMode, StageLayout,
    StepPromoteMode, TileRowSource, TmaLoadCluster, build_gemm_split_finish_kernel,
    emit_epilogue_store_f32, emit_fragment_block_quant_epilogue, emit_fragment_elem_quad,
    emit_fragment_gated_prepass, emit_hopper_step_scale_promote, emit_kbytes_from_k,
    emit_load_block_scale_word, emit_load_epilogue_scales, emit_load_global_ptr,
    emit_load_global_ptrs, emit_load_tma_or_ptr, emit_mma_sync_quad, emit_mma_sync_row_swizzle,
    emit_pdl_barrier_exit, emit_pdl_consumer_exit, emit_planar_snake_coords,
    emit_stage_kn_b_tile_to_smem, emit_stage_rowmajor_tile_to_smem, emit_step_scale_column,
    emit_step_scale_row, emit_tma_kn_b_atoms, gemm_buf_1d, gemm_buf_2d,
    hopper_mcast_b_peer_sliced, legalize_gemm_aux_request, legalize_gemm_isa_request,
    mma_sync_row_swizzle, step_scale_registers, step_scale_row,
    validate_gemm_round_pre_act,
};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan, GemmOutputDType,
    GemmPlanError, GemmPlanRequest, GemmScaleMode, blackwell_epilogue_smem_box,
    blackwell_is_layout_b, blackwell_max_active_clusters, block_scale_smem_bytes_per_stage,
    block_scale_tmem_cols, copy_bytes, derive_blackwell_tmem_turns_with_scales, derive_gemm_box_mn,
    derive_gemm_tma_box_mn, derive_planar_snake_band, finished_splits, gemm_stage_trailer_bytes,
    hopper_epilogue_tma_box, validate_gemm_epilogue_and_scales,
};
use crate::codegen::gemm::ring::{
    Arrival, BlackwellTmaEpilogue, Fetched, Turns, WsRing, blackwell_tcgen05_drain_chunk,
    build_ws_tcgen05_dense_kernel, build_ws_tcgen05_dense_residual2_kernel,
    emit_pipelined_mma_sync_k_loop, emit_pipelined_mma_sync_k_loop_interleaved,
};
use crate::codegen::sync_check::Ring;
use crate::codegen::gemm::staging::{
    Coords, FETCH_LANES, Fragment, HOPPER_SETTLE_THREADS, ReadTile, Staging, emit_issue_read_tile,
    emit_read_fragment, stage_atom_bytes, stage_lbo_sbo, staged_reads, with_tile_read_registers,
};
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, encode_smem_matrix_desc, hopper_setmaxnreg_budgets,
    swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};
use crate::codegen::tma::{
    BufferDType, TmaDataType, emit_elected_tma_issue, emit_tma_swizzle, tma_atom_bytes,
    tma_physical_inner_elems,
};

/// Hopper epilogue SMEM staging geometry derived directly from the planner's reserved epilogue SMEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HopperTmaEpilogue {
    pub(crate) atom_bytes: u32,
    pub(crate) cols: u32,
    pub(crate) subtiles: u32,
    pub(crate) bufs: u32,
    pub(crate) sub_bytes: u32,
    pub(crate) base_offset: u32,
    pub(crate) swizzle: SwizzleMode,
    pub(crate) tma_dtype: TmaDataType,
}

impl HopperTmaEpilogue {
    /// Returns `(batch_subtiles, banks)`: when all subtiles fit in SMEM (`bufs >= subtiles > 1`),
    /// stages the entire tile in one bank (1 PRE/POST barrier pair + 1 `commit_group`); otherwise
    /// double-buffers `banks = 2` banks of `bufs / 2` subtiles when `bufs >= 2`, or single-buffers.
    pub(crate) const fn batch_plan(self) -> (u32, u32) {
        if self.bufs >= self.subtiles && self.subtiles > 1 {
            (self.subtiles, 1)
        } else if self.bufs >= 2 {
            (self.bufs / 2, 2)
        } else {
            (1, 1)
        }
    }

    /// Number of emitted epilogue TMA batches (`ceil(subtiles / batch_sz)`), shared across
    /// `persistent.rs` emission and `cost.rs` dense/split-K barrier & fence pricing.
    pub(crate) const fn batch_count(self) -> u32 {
        let (batch_sz, _) = self.batch_plan();
        self.subtiles.div_ceil(batch_sz)
    }

    /// Strictly smaller buffer counts legally realizable by [`hopper_epilogue_tma_box`] /
    /// [`hopper_epilogue_tma_box_expanded`] for a multi-subtile epilogue: `1` only for
    /// double-buffered (`banks == 2`, `bufs < subtiles`) epilogues, followed by even
    /// double-buffered counts `2, 4, ... < bufs`. Single-shot 2-subtile (`subtiles == 2, bufs == 2`)
    /// and 1-subtile (`subtiles <= 1`) boxes yield empty so mandatory single-shot/cross-tile boxes
    /// retain exact `smem_bytes`.
    pub(crate) fn smaller_legal_bufs(self) -> impl Iterator<Item = u32> {
        let (_, banks) = self.batch_plan();
        let include_one = self.subtiles > 1 && banks == 2;
        let even_end = if self.subtiles > 1 { self.bufs } else { 0 };
        include_one
            .then_some(1u32)
            .into_iter()
            .chain((2..even_end).step_by(2))
    }
}

/// Expands Hopper dense TMA epilogue staging `bufs` into already-free occupancy-preserving
/// `slack_smem` (single-shot all `subtiles` or largest even double-buffered batch `2 * batch`)
/// without altering `plan.rs` stage reservation or resident CTA occupancy.
pub(crate) fn hopper_epilogue_tma_box_expanded(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
    slack_smem: u32,
) -> (u32, u32, u32) {
    let uses_tma = plan.uses_tma || plan.b_uses_tma;
    let (atom, base_bufs, base_bytes) = hopper_epilogue_tma_box(
        req, exec_family, plan.warpgroups, plan.tile_n, slack_smem, uses_tma, plan.persistent,
    );
    if atom == 0 || base_bufs == 0 || !req.kind.is_dense() || !uses_tma {
        return (atom, base_bufs, base_bytes);
    }
    let one = plan.warpgroups.saturating_mul(64 * atom);
    let out_tile_n = if req.epilogue.is_gated_packed() { plan.tile_n / 2 } else { plan.tile_n };
    let out_elem = req.output_dtype.element_bytes();
    let subtiles = ((u64::from(out_tile_n) * u64::from(out_elem)) / u64::from(atom)).max(1) as u32;
    let max_fit = slack_smem / one.max(1);
    if subtiles > 1 {
        if max_fit >= subtiles {
            return (atom, subtiles, one.saturating_mul(subtiles));
        }
        if max_fit >= 2 {
            let bufs = (max_fit / 2) * 2;
            return (atom, bufs, one.saturating_mul(bufs));
        }
    }
    (atom, base_bufs, base_bytes)
}

pub(crate) fn hopper_smem_epilogue(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
) -> Option<HopperTmaEpilogue> {
    if !exec_family.warpgroup() {
        return None;
    }
    let base_offset = plan
        .stage_stride_bytes
        .checked_mul(plan.stages)?
        .checked_add(gemm_stage_trailer_bytes(plan.stages))?;
    let ep_smem = plan.smem_bytes.checked_sub(base_offset)?;
    if ep_smem == 0 {
        return None;
    }
    let (atom_bytes, bufs, got_smem) =
        hopper_epilogue_tma_box_expanded(req, plan, exec_family, ep_smem);
    if atom_bytes == 0 || bufs == 0 || got_smem > ep_smem {
        return None;
    }
    let tma_dtype = match req.output_dtype {
        GemmOutputDType::F32 => TmaDataType::Float32,
        GemmOutputDType::Bf16 => TmaDataType::BFloat16,
        GemmOutputDType::F16 => TmaDataType::Float16,
        GemmOutputDType::F8E4M3 => TmaDataType::Uint8,
        GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => return None,
    };
    let out_elem = req.output_dtype.element_bytes();
    let out_tile_n = if req.epilogue.is_gated_packed() { plan.tile_n / 2 } else { plan.tile_n };
    let cols = atom_bytes / out_elem;
    let subtiles = out_tile_n / cols;
    let swizzle = match atom_bytes {
        128 => SwizzleMode::B128,
        64 => SwizzleMode::B64,
        32 => SwizzleMode::B32,
        _ => SwizzleMode::None,
    };
    Some(HopperTmaEpilogue {
        atom_bytes,
        cols,
        subtiles,
        bufs,
        sub_bytes: 64 * atom_bytes,
        base_offset,
        swizzle,
        tma_dtype,
    })
}

fn hopper_tma_epilogue(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
    launch: Launch,
) -> Option<HopperTmaEpilogue> {
    if launch != Launch::Whole {
        return None;
    }
    hopper_smem_epilogue(req, plan, exec_family)
}

/// Shared Blackwell `tcgen05` 2D TMA epilogue geometry for pricing (`cost.rs`) and emission.
/// `has_elem_ops` reflects per-element epilogue work (`has_b_column_scales || hooks.epilogue.is_some()`),
/// `scratch` disables TMA for split-pair FP32 scratch launches (`Launch::Sums`), and
/// `inline_stores` disables multi-chunk TMA stores (whose non-final `st.global` cannot precede
/// TMA's CTA-wide `bar.sync 1, 128` before TMEM release) while preserving single-chunk TMA stores
/// where TMEM releases immediately before any hook store.
pub(crate) fn blackwell_smem_epilogue(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
    has_elem_ops: bool,
    scratch: bool,
    inline_stores: bool,
) -> Option<BlackwellTmaEpilogue> {
    if scratch {
        return None;
    }
    blackwell_tma_epilogue_inner(req, has_elem_ops, inline_stores, plan, exec_family)
}

/// Derives Blackwell `tcgen05` double-buffered 2D `TmaStore` / `TmaReduceAdd` epilogue geometry
/// for dense TMA GEMMs (plain, fused epilogue, SwiGLU/GeGLU, and Split-K F32) whose drain chunk
/// matches a TMA swizzle box (`32`/`64`/`128` B/row) inside the planned epilogue SMEM slack.
fn blackwell_tma_epilogue(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
    hooks: Hooks<'_>,
    launch: Launch,
) -> Option<BlackwellTmaEpilogue> {
    blackwell_smem_epilogue(
        spec.req,
        plan,
        exec_family,
        spec.epilogue_scales.has_b_column_scales || hooks.epilogue().is_some(),
        launch != Launch::Whole,
        hooks.epilogue_has_inline_stores(),
    )
}

fn blackwell_tma_epilogue_inner(
    req: GemmPlanRequest,
    has_elem_ops: bool,
    inline_stores: bool,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
) -> Option<BlackwellTmaEpilogue> {
    if !super::plan::blackwell_dense_tma_epilogue_allowed(
        req,
        exec_family,
        plan.uses_tma,
        plan.b_uses_tma,
        plan.splits,
    ) {
        return None;
    }
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let local_m = plan.tile_m / cta_group;
    let base_offset = plan
        .stage_stride_bytes
        .checked_mul(plan.stages)?
        .checked_add(gemm_stage_trailer_bytes(plan.stages))?;
    let slack = plan.smem_bytes.checked_sub(base_offset)?;
    let out_elem = req.output_dtype.element_bytes();
    let tma_dtype = match req.output_dtype {
        GemmOutputDType::F32 => TmaDataType::Float32,
        GemmOutputDType::Bf16 => TmaDataType::BFloat16,
        GemmOutputDType::F16 => TmaDataType::Float16,
        GemmOutputDType::F8E4M3 => TmaDataType::Uint8,
        GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => return None,
    };
    if super::plan::is_blackwell_dense_swapped_ab(req, plan) {
        if has_elem_ops || inline_stores {
            return None;
        }
        let out_row_bytes = (req.n as u64).checked_mul(out_elem as u64)?;
        if out_row_bytes < 16 || !out_row_bytes.is_multiple_of(16) {
            return None;
        }
        let (chunk_m, bufs, ep_bytes) = super::plan::blackwell_swapped_ab_epilogue_box(
            req.output_dtype,
            plan.tile_m,
            slack,
            true,
            plan.persistent,
        );
        if chunk_m == 0 || bufs == 0 {
            return None;
        }
        return Some(BlackwellTmaEpilogue {
            box_rows: chunk_m,
            atom_bytes: 128,
            cols: 128 / out_elem,
            bufs,
            sub_bytes: ep_bytes / bufs,
            base_offset,
            swizzle: SwizzleMode::B128,
            tma_dtype,
        });
    }
    let (max_row_bytes, _, _) = blackwell_epilogue_smem_box(
        req,
        exec_family,
        plan.tile_m,
        plan.tile_n,
        cta_group,
        plan.splits,
        slack,
        true,
    );
    if max_row_bytes == 0 {
        return None;
    }
    let chunk = blackwell_tcgen05_drain_chunk(req, has_elem_ops, plan, cta_group);
    let atom_bytes = chunk.checked_mul(out_elem)?;
    if !matches!(atom_bytes, 32 | 64 | 128) || atom_bytes > max_row_bytes {
        return None;
    }
    let out_n = if req.epilogue.is_gated_packed() { req.n / 2 } else { req.n };
    if (out_n as u64) * (out_elem as u64) < (atom_bytes as u64) {
        return None;
    }
    let layout_b = super::plan::blackwell_is_layout_b(exec_family, plan.tile_m, cta_group);
    let ep_rows = if layout_b { 128 } else { local_m };
    let seg_n = if req.epilogue.is_gated_packed() {
        (plan.tile_n / cta_group) / 2
    } else if layout_b {
        plan.tile_n / 2
    } else {
        plan.tile_n
    };
    let total_chunks = if req.epilogue.is_gated_packed() {
        let pairs = if layout_b { 1u32 } else { cta_group };
        pairs.saturating_mul(seg_n / chunk.max(1))
    } else {
        seg_n / chunk.max(1)
    };
    if inline_stores && total_chunks > 1 {
        return None;
    }
    let sub_bytes = ep_rows.checked_mul(atom_bytes)?;
    if sub_bytes > slack {
        return None;
    }
    let bufs = if seg_n > chunk && sub_bytes.checked_mul(2).is_some_and(|two| two <= slack) {
        2u32
    } else {
        1u32
    };
    let swizzle = match atom_bytes {
        128 => SwizzleMode::B128,
        64 => SwizzleMode::B64,
        32 => SwizzleMode::B32,
        _ => return None,
    };
    Some(BlackwellTmaEpilogue {
        box_rows: local_m,
        atom_bytes,
        cols: chunk,
        bufs,
        sub_bytes,
        base_offset,
        swizzle,
        tma_dtype,
    })
}

/// Emits a 128-thread warpgroup-local barrier (`barrier.sync 2, 128` for consumer WG 0, `barrier.sync 3, 128` for WG 1).
pub(crate) fn emit_wg_bar_sync(body: &mut ins::PtxBody, consumer_wgs: u32, tag: &str) {
    if consumer_wgs <= 1 {
        body.emit(Line::instruction(Typed::BarSync { id: 2, threads: Some(128), aligned: false }));
    } else {
        body.emit(Line::guarded("%p_cwg1", false, Typed::Bra { target: format!("L_EP_B1_{tag}") }));
        body.emit(Line::instruction(Typed::BarSync { id: 2, threads: Some(128), aligned: false }));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_EP_BD_{tag}") }));
        body.emit(Line::Label(format!("L_EP_B1_{tag}")));
        body.emit(Line::instruction(Typed::BarSync { id: 3, threads: Some(128), aligned: false }));
        body.emit(Line::Label(format!("L_EP_BD_{tag}")));
    }
}

/// Stores one subtile `subtile` (`ep.cols` columns) from WGMMA Table 139 accumulator registers `%f0..`
/// into the swizzled SMEM staging box at `smem_dst_reg` (`stmatrix.m8n8.x{2,4}` for BF16/F16,
/// swizzled `st.shared.v2.f32` for F32, `st.shared.b16` for F8E4M3).
pub(crate) fn emit_hopper_smem_store_subtile(
    body: &mut ins::PtxBody,
    output_dtype: GemmOutputDType,
    ep: HopperTmaEpilogue,
    subtile: u32,
    smem_dst_reg: &str,
    (r0_smem_off, r1_smem_off): (&str, &str),
) {
    let ep_groups = ep.cols / 8;
    let g_start = subtile * ep_groups;
    match output_dtype {
        GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
            let cvt = Alu::pack_16x2(output_dtype == GemmOutputDType::Bf16);
            if ep.cols >= 16 {
                let pairs = ep.cols / 16;
                for q in 0..pairs {
                    let br0 = (g_start + 2 * q) * 4;
                    let br1 = (g_start + 2 * q + 1) * 4;
                    body.emit(Line::scalar(cvt, "%b_stm0", [vreg_op(&format!("%f{}", br0 + 1)), vreg_op(&format!("%f{br0}"))]));
                    body.emit(Line::scalar(cvt, "%b_stm1", [vreg_op(&format!("%f{}", br0 + 3)), vreg_op(&format!("%f{}", br0 + 2))]));
                    body.emit(Line::scalar(cvt, "%b_stm2", [vreg_op(&format!("%f{}", br1 + 1)), vreg_op(&format!("%f{br1}"))]));
                    body.emit(Line::scalar(cvt, "%b_stm3", [vreg_op(&format!("%f{}", br1 + 3)), vreg_op(&format!("%f{}", br1 + 2))]));
                    if q == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_stm_a", [vreg_op("%r_stm_base")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op("%r_stm_base"), imm((q * 32) as u64)]));
                    }
                    emit_tma_swizzle(body, "%r_stm_a", "%r_st0", ep.swizzle);
                    body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op(smem_dst_reg), vreg_op("%r_stm_a")]));
                    cute::emit_stmatrix(
                        body,
                        CopyAtom::StMatrix { matrices: 4, transpose: false },
                        "%r_stm_a",
                        &["%b_stm0", "%b_stm1", "%b_stm2", "%b_stm3"],
                    );
                }
            } else {
                let br0 = g_start * 4;
                body.emit(Line::scalar(cvt, "%b_stm0", [vreg_op(&format!("%f{}", br0 + 1)), vreg_op(&format!("%f{br0}"))]));
                body.emit(Line::scalar(cvt, "%b_stm1", [vreg_op(&format!("%f{}", br0 + 3)), vreg_op(&format!("%f{}", br0 + 2))]));
                body.emit(Line::scalar(Alu::MovU32, "%r_stm_a", [vreg_op("%r_stm_base")]));
                emit_tma_swizzle(body, "%r_stm_a", "%r_st0", ep.swizzle);
                body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op(smem_dst_reg), vreg_op("%r_stm_a")]));
                cute::emit_stmatrix(
                    body,
                    CopyAtom::StMatrix { matrices: 2, transpose: false },
                    "%r_stm_a",
                    &["%b_stm0", "%b_stm1"],
                );
            }
        }
        GemmOutputDType::F32 => {
            body.emit(Line::scalar(Alu::ShlB32, "%r_st2", [vreg_op("%r_lquad"), imm(3)]));
            for lg in 0..ep_groups {
                let br = (g_start + lg) * 4;
                for (r_base, r_lo, r_hi) in [(r0_smem_off, br, br + 1), (r1_smem_off, br + 2, br + 3)] {
                    body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op(r_base), vreg_op("%r_st2")]));
                    if lg > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op("%r_stm_a"), imm((lg * 32) as u64)]));
                    }
                    emit_tma_swizzle(body, "%r_stm_a", "%r_st0", ep.swizzle);
                    body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op(smem_dst_reg), vreg_op("%r_stm_a")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f{r_lo}")), vreg_op(&format!("%f{r_hi}"))], addr: ins::Addr::from("%r_stm_a") }));
                }
            }
        }
        GemmOutputDType::F8E4M3 => {
            body.emit(Line::scalar(Alu::ShlB32, "%r_st2", [vreg_op("%r_lquad"), imm(1)]));
            for lg in 0..ep_groups {
                let br = (g_start + lg) * 4;
                for (r_base, r_lo, r_hi) in [(r0_smem_off, br, br + 1), (r1_smem_off, br + 2, br + 3)] {
                    body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op(&format!("%f{r_hi}")), vreg_op(&format!("%f{r_lo}"))]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op(r_base), vreg_op("%r_st2")]));
                    if lg > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op("%r_stm_a"), imm((lg * 8) as u64)]));
                    }
                    emit_tma_swizzle(body, "%r_stm_a", "%r_st0", ep.swizzle);
                    body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op(smem_dst_reg), vreg_op("%r_stm_a")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr::from("%r_stm_a") }));
                }
            }
        }
        GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => unreachable!(),
    }
}

/// Single source of truth for dense Split-K atomic FP32 reduction (`red.global.add.f32` /
/// `cp.reduce.async.bulk.tensor.2d...add`, which requires output buffer 0 to be zero-initialized
/// before every launch).
const fn uses_dense_split_k(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    _exec_family: ProductPath,
) -> bool {
    plan.splits > 1
        && matches!(req.output_dtype, GemmOutputDType::F32)
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && !req.accumulate
}

/// Which of a dense product's launches a kernel is: the whole product, or one of the two a split depth takes where the
/// product's own kernel cannot add its parts (`split_sums`): the parts' FP32 sums added into a scratch buffer of zeros,
/// `[M, N]` (`Sums`), then their finish, the epilogue taken from them (`Finish`, `build_dense_finish`).
/// A finish's block (`build_dense_finish`) has `threads` threads, which walk a row's columns side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Launch {
    Whole,
    Sums { ordered: bool },
    Finish { threads: u32, col_blocks: u32, ordered_splits: u32 },
}

impl Launch {
    /// Whether it multiplies, reading the operands A and B, their input scales and their programs' sides: a finish
    /// takes A's and B's extents alone, from its first two arguments.
    fn multiplies(self) -> bool {
        !self.finishes()
    }

    fn finishes(self) -> bool {
        matches!(self, Self::Finish { .. })
    }

    fn is_sums(self) -> bool {
        matches!(self, Self::Sums { .. })
    }

    fn ordered_splits(self, plan_splits: u32) -> u32 {
        match self {
            Self::Sums { ordered: true } => plan_splits.max(1),
            Self::Finish { ordered_splits, .. } => ordered_splits.max(1),
            Self::Whole | Self::Sums { ordered: false } => 1,
        }
    }
}

/// The threads of a single-block finish row (`grouped.rs` TGMM split-finish and `finish_geometry` fallback).
pub(crate) fn finish_threads(columns: u32, facts: NvidiaTargetFacts) -> u32 {
    columns.next_multiple_of(32).min(facts.max_threads_per_block).max(32)
}

/// Whether `Launch::Finish` uses the vectorized 4-element-per-thread (`ld.global.v4.f32` +
/// `st.global.v2.b32`/`v4.f32`) fast path: plain or residual-add non-quantized BF16/F16/F32 with 4-aligned columns.
fn finish_vectorized_v4(spec: Stage4GemmSpec, hooks: Hooks<'_>) -> bool {
    let req = spec.req;
    !req.output_dtype.is_block_quant()
        && matches!(req.epilogue, GemmEpilogue::Plain | GemmEpilogue::ResidualAdd)
        && hooks.epilogue().is_none()
        && !spec.epilogue_scales.any()
        && !req.accumulate
        && matches!(
            req.output_dtype,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32
        )
        && req.n.is_multiple_of(4)
}

/// `(threads, col_blocks)` of a finish block (`Launch::Finish`): jointly prices warp-multiple CTA widths
/// (`32, 64, 128, 256`) and exact `grid.y` column partitions (`work_cols % (threads * col_blocks) == 0`)
/// to saturate the GPU's SMs when `m < multiprocessors`, preferring wider blocks once SMs are filled.
fn finish_geometry(m: u32, work_cols: u32, facts: NvidiaTargetFacts) -> (u32, u32) {
    let single = (finish_threads(work_cols, facts), 1);
    if m >= facts.multiprocessors || work_cols <= 32 {
        return single;
    }
    let target_ctas = facts.multiprocessors.saturating_mul(2);
    let want = target_ctas.div_ceil(m.max(1)).min(65_535);
    let mut best = single;
    let mut best_key = (m.min(target_ctas), single.0);
    for threads in [32u32, 64, 128, 256] {
        if threads > facts.max_threads_per_block || !work_cols.is_multiple_of(threads) {
            continue;
        }
        let tiles = work_cols / threads;
        if tiles <= 1 {
            continue;
        }
        let mut exact = 1u32;
        let mut d = 1u32;
        while d.saturating_mul(d) <= tiles {
            if tiles.is_multiple_of(d) {
                if d <= want && d > exact {
                    exact = d;
                }
                let q = tiles / d;
                if q <= want && q > exact {
                    exact = q;
                }
            }
            d += 1;
        }
        let col_blocks = exact.min(65_535);
        if col_blocks <= 1 {
            continue;
        }
        let covered = m.saturating_mul(col_blocks).min(target_ctas);
        let key = (covered, threads);
        if key > best_key {
            best_key = key;
            best = (threads, col_blocks);
        }
    }
    best
}

/// The bytes of a dense product's FP32 sums, `[M, N]`, which a split depth's parts add into (`Launch::Sums`).
fn sums_bytes(req: GemmPlanRequest) -> Result<u64, GemmPlanError> {
    u64::from(req.m)
        .checked_mul(u64::from(req.n))
        .and_then(|elements| elements.checked_mul(4))
        .ok_or(GemmPlanError::InvalidDimensions)
}

/// Complete Stage 4 dense/persistent GEMM lowering request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage4GemmSpec {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    /// When `true`, operand `B` is N-minor `[K, N]` (`C = A @ B`) instead of K-minor `[N, K]`.
    pub b_kn: bool,
    /// The buffers `B` lies in side by side along N, the product's columns their rows in order (`1`, one
    /// buffer; a gated pair's `2`, its gates' and the values they multiply apart, `rime.gemm`'s `b_parts`).
    pub b_parts: u8,
    /// Optional traced device-buffer tensor/column epilogue scale operands.
    pub epilogue_scales: GemmEpilogueScales,
    /// When `true`, block-scaled input scale tensors use Blackwell 128×4 tiled layout
    /// `[ceil(rows / 128), ceil((K / blk) / 4), 32, 16]` instead of linear `[rows, K / blk]`.
    pub input_tiled_scales: bool,
    /// When `true` on packed gated epilogues (`SwigluPacked`/`GegluPacked`), rounds gate and up
    /// accumulators to `output_dtype` before applying SiLU/GeLU.
    pub round_pre_act: bool,
}

fn output_buffer_dtype_mask(out: GemmOutputDType) -> u16 {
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

/// Where a gated pair's values lie for a TMA load of B (`emit_tma_2d_atoms_stage4`'s `up`): `map`'s
/// `%r_ldo` rows past the gates' where B is one buffer, or the gates' own rows of the values' own map
/// (`parted`) where B lies in two parts (`Stage4GemmSpec::b_parts`).
pub(crate) const fn tma_up(b_parts: u8, map: &'static str, parted: &'static str) -> (&'static str, &'static str) {
    if b_parts == 2 { (parted, "0") } else { (map, "%r_ldo") }
}

/// Loads B's second part where it lies in two (`b_parts == 2`, a gated pair's values apart from its gates):
/// its TMA map `tmap_{name}1` into `%rd_tmap_{name}1`, else its address `p_{name}1` into `%rd_{name}1`
/// (`name` B's: `b`, or a grouped call's `w`).
pub(crate) fn emit_load_b_part(body: &mut ins::PtxBody, b_parts: u8, tma: bool, name: &str) {
    if b_parts != 2 {
        return;
    }
    if tma {
        body.emit(Line::scalar(Alu::MovU64, &format!("%rd_tmap_{name}1"), [ins::Operand::Symbol(format!("tmap_{name}1"))]));
        body.emit(Line::scalar(Alu::CvtaParamU64, &format!("%rd_tmap_{name}1"), [vreg_op(&format!("%rd_tmap_{name}1"))]));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![format!("%rd_{name}1").into()], addr: ins::Addr { base: ins::Operand::Symbol(format!("p_{name}1")), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, &format!("%rd_{name}1"), [vreg_op(&format!("%rd_{name}1"))]));
    }
}

/// Whether a request takes B in `b_parts` parts (`Stage4GemmSpec::b_parts`): one, a gated pair's two
/// halves (unscaled or weight-only grouped), or two side-by-side block-scaled dense/grouped banks
/// written to `[M, 2I]` (`epilogue == Plain`, Blackwell `tcgen05`).
pub(crate) fn parts_taken(b_parts: u8, req: GemmPlanRequest, b_read: bool) -> bool {
    b_parts == 1
        || (b_parts == 2
            && !b_read
            && ((req.epilogue.is_gated_packed()
                && (matches!(req.scale_mode, GemmScaleMode::None)
                    || (matches!(req.kind, GemmKernelKind::GroupedGmm)
                        && req.scale_mode.is_weight_only())))
                || (matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
                    && matches!(req.epilogue, GemmEpilogue::Plain)
                    && matches!(
                        req.scale_mode,
                        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
                    ))))
}

/// Shared eligibility rule for two-part plain block-scaled (`b_parts == 2`, `epilogue == Plain`,
/// `BlockScaledMxFp8 | BlockScaledNvFp4`) kernels across `persistent.rs` (`Dense`) and
/// `grouped.rs` (`GroupedGmm`): requires Blackwell `tcgen05` with TMA B and each bank width
/// (`N / 2`) divisible by `plan.tile_n` so every output tile lies strictly in bank 0 or bank 1.
pub(crate) fn plain_parted_bs_admitted(
    b_parts: u8,
    req: GemmPlanRequest,
    ef: ProductPath,
    plan: GemmLaunchPlan,
) -> bool {
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    if !(is_block_scaled_in && b_parts == 2) {
        return true;
    }
    ef.uses_tmem()
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && plan.b_uses_tma
        && req.n.is_multiple_of(2)
        && (req.n / 2).is_multiple_of(plan.tile_n)
}

/// Sets `%r_ldo`, the output's columns, from `%r_N`, the product's: half of them for a gated pair (`gated`), all
/// else. Where B lies in two parts (`b_parts == 2`), `p_n` is one part's rows (`I`), so `%r_N` becomes `2 * I`,
/// while `%r_ldo` is `I` for a gated pair and `2 * I` for a plain two-part product.
pub(crate) fn emit_gated_rows(body: &mut ins::PtxBody, gated: bool, b_parts: u8) {
    if b_parts == 2 {
        if gated {
            body.emit(Line::scalar(Alu::MovU32, "%r_ldo", [vreg_op("%r_N")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_N", [vreg_op("%r_N"), imm(1)]));
        } else {
            body.emit(Line::scalar(Alu::ShlB32, "%r_N", [vreg_op("%r_N"), imm(1)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_ldo", [vreg_op("%r_N")]));
        }
    } else if gated {
        body.emit(Line::scalar(Alu::ShrU32, "%r_ldo", [vreg_op("%r_N"), imm(1)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_ldo", [vreg_op("%r_N")]));
    }
}

/// The register with a part of B's rows: a group's matrix's in a bank, a staged N-minor B's row length. Where B lies
/// in two parts (`b_parts`) it is a part's, the output's columns (`emit_gated_rows`).
pub(crate) const fn b_rows(b_parts: u8) -> &'static str {
    if b_parts == 2 { "%r_ldo" } else { "%r_N" }
}

/// Rows of A a Hopper or 1-CTA Blackwell dense product's TMA box loads: the tile's, or A's own where one tile
/// holds them all, so no box runs past A's rows. A box past a tensor is filled with zeros a K step at a time: an
/// H100's 8-row decode products ran 1.5 times as long as the same kernels at 64 rows, the boxes past A's rows the
/// one difference. The stage rows past A's, which no box writes, are zeroed once before the K-loop, as the fill
/// did: the tensor cores read every row of a stage. A staged A's threads fill its rows themselves, and an
/// unswizzled stage lies in core matrices.
pub(crate) fn dense_a_box_rows(req: &GemmPlanRequest, plan: &GemmLaunchPlan) -> u32 {
    let (box_m, _) = derive_gemm_box_mn(*plan, req.epilogue);
    let one_tile = matches!(
        plan.family,
        ProductPath::Wgmma | ProductPath::Tcgen05
    ) && req.kind == GemmKernelKind::Dense
        && plan.cluster_ctas == 1
        && plan.uses_tma
        && plan.swizzle != SwizzleMode::None;
    if one_tile { box_m.min(req.m) } else { box_m }
}

/// Zeroes, once, the rows past `rows` (`hopper_a_box_rows`) of every A atom of every stage: a TMA box lays its rows
/// one after another, `atom_bytes` each (its swizzle moves pieces within a row only), so they are bytes `[rows,
/// tile_m)` of each atom's rows. The consumers' `threads` share them in 16-byte stores, fence them to the tensor
/// cores' proxy and wait for one another before their first product; the producer's boxes write the rows before them.
fn emit_zeroed_a_rows(body: &mut ins::PtxBody, plan: &GemmLaunchPlan, atom_bytes: u32, atoms: u32, rows: u32, threads: u32) {
    let chunks = (plan.tile_m - rows) * atom_bytes / 16;
    body.emit(Line::scalar(Alu::SubU32, "%r_z", [vreg_op("%r_tid"), imm(128)]));
    body.emit(Line::Label("L_ZERO_A".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_z", [vreg_op("%r_z"), imm((plan.stages * atoms * chunks) as u64)]));
    body.emit(Line::guarded("%p_z", false, Typed::Bra { target: "L_ZERO_A_DONE".into() }));
    body.emit(Line::scalar(Alu::DivU32, "%r_zr", [vreg_op("%r_z"), imm(chunks as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_zw", [vreg_op("%r_z"), imm(chunks as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_zs", [vreg_op("%r_zr"), imm(atoms as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_za", [vreg_op("%r_zr"), imm(atoms as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_zaddr", [vreg_op("%r_zs"), imm((plan.stage_stride_bytes) as u64), vreg_op("%r_smem")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_zaddr", [vreg_op("%r_za"), imm((plan.tile_m * atom_bytes) as u64), vreg_op("%r_zaddr")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_zaddr", [vreg_op("%r_zw"), imm(16), vreg_op("%r_zaddr")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![imm(0), imm(0), imm(0), imm(0)], addr: ins::Addr { base: vreg_op("%r_zaddr"), offset: (rows * atom_bytes) as i64 } }));
    body.emit(Line::scalar(Alu::AddU32, "%r_z", [vreg_op("%r_z"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_ZERO_A".into() }));
    body.emit(Line::Label("L_ZERO_A_DONE".into()));
    body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    body.emit(Line::instruction(Typed::BarSync { id: 1, threads: Some(threads), aligned: false }));
}

/// Emits contiguous swizzle-atom 2D TMA loads for A `[rows_a, tile_k]` and B `[rows_b, tile_k]`.
///
/// `swiglu_b_segments`:
/// - `0`: standard single contiguous B load (`rows_b` rows at `n_reg`).
/// - `2`: Blackwell/Hopper `SwigluPacked` `[gate | up]` halves (`seg = rows_b / 2` rows at `n_reg`
///   and `seg` rows at `n_reg + up_rows` of the map `up_map` inside every swizzle atom: the same B's `ldo`
///   rows on, or the gates' own rows of the values' own map where B lies in two parts).
/// - `4`: SM120 `2×2` warp-grid `SwigluPacked` (`q = rows_b / 4` rows per warp half:
///   `warp0 gate`, `warp0 up`, `warp1 gate`, `warp1 up` inside every swizzle atom).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tma_2d_atoms_stage4(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_k: u32,
    rows_a: u32,
    rows_b: u32,
    (load_a, load_b): (bool, bool),
    a_base_reg: &str,
    b_base_reg: &str,
    k_reg: &str,
    m_reg: &str,
    n_reg: &str,
    b_map: &str,
    (up_map, up_rows): (&str, &str),
    bar_reg: &str,
    a_bytes: u32,
    swiglu_b_segments: u32,
    b_kn_swz: Option<SwizzleMode>,
    cluster: TmaLoadCluster<'_>,
) {
    let k_row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, tile_k);
    let num_atoms = k_row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let tma_k_step = tma_physical_inner_elems(dtype, tile_k);
    let atom_elems = tma_k_step / num_atoms.max(1);
    let a_atom_bytes = rows_a * atom_bytes;
    let b_atom_bytes = rows_b * atom_bytes;
    body.emit(Line::scalar(Alu::AddU32, b_base_reg, [vreg_op(a_base_reg), imm(a_bytes as u64)]));
    let a_cluster = match cluster {
        TmaLoadCluster::Paired2Cta => TmaLoadCluster::Paired2Cta,
        TmaLoadCluster::Paired2CtaPeerSlicedA { .. } => cluster,
        _ => TmaLoadCluster::Local,
    };
    let a_tma_mode = TmaCopyMode::Load { bar: bar_reg, cluster: a_cluster.to_cute() };
    let emit_a_atom = |body: &mut ins::PtxBody, k_cur: &str, atom: u32| {
        if let TmaLoadCluster::Paired2CtaPeerSlicedA { npeer, .. } = cluster {
            let half_a = rows_a / 2;
            let half_a_bytes = half_a * atom_bytes;
            if atom == 0 {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_arow_m", [vreg_op(npeer), imm(half_a.into()), vreg_op(m_reg)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_abase_m", [vreg_op(npeer), imm(half_a_bytes.into()), vreg_op(a_base_reg)]));
            }
            let a_dst = ("%r_abase_m", atom * a_atom_bytes);
            cute::emit_tma_copy(body, 2, a_tma_mode, a_dst, "%rd_tmap_a", &[k_cur, "%r_arow_m"]);
        } else {
            let a_dst = (a_base_reg, atom * a_atom_bytes);
            cute::emit_tma_copy(body, 2, a_tma_mode, a_dst, "%rd_tmap_a", &[k_cur, m_reg]);
        }
    };
    let emit_b_atom = |body: &mut ins::PtxBody, k_cur: &str, atom: u32, cl: TmaLoadCluster<'_>| {
        let b_mode = TmaCopyMode::Load { bar: bar_reg, cluster: cl.to_cute() };
        let b_off = atom * b_atom_bytes;
        let segs: &[(u32, &str, &str)] = match swiglu_b_segments {
            2 => &[(0, n_reg, b_map), ((rows_b / 2) * atom_bytes, "%r_bcol_u", up_map)],
            4 => &[
                (0, n_reg, b_map),
                ((rows_b / 4) * atom_bytes, "%r_bcol_u", up_map),
                ((rows_b / 2) * atom_bytes, "%r_bcol_g1", b_map),
                ((rows_b / 4) * 3 * atom_bytes, "%r_bcol_u1", up_map),
            ],
            _ => &[(0, n_reg, b_map)],
        };
        for &(seg_off, row_r, map) in segs {
            let dst = (b_base_reg, b_off + seg_off);
            cute::emit_tma_copy(body, 2, b_mode, dst, map, &[k_cur, row_r]);
        }
    };
    let emit_b_setup = |body: &mut ins::PtxBody, k_cur: &str, cl: TmaLoadCluster<'_>| {
        if let Some(b_swz) = b_kn_swz {
            emit_tma_kn_b_atoms(
                body, dtype, b_swz, tile_k, rows_b, b_map, b_base_reg, n_reg, k_cur,
                None, (up_map, up_rows), bar_reg, swiglu_b_segments == 2, cl,
            );
        } else if swiglu_b_segments == 2 {
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_rows)]));
        } else if swiglu_b_segments == 4 {
            let q = rows_b / 4;
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_rows)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_g1", [vreg_op(n_reg), imm(q as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u1", [vreg_op("%r_bcol_g1"), vreg_op(up_rows)]));
        }
    };
    let emit_mcast_a = |body: &mut ins::PtxBody| -> &str {
        let b_k_reg = if load_a && num_atoms > 1 {
            body.emit(Line::scalar(Alu::MovU32, "%r_kcoord_b", [vreg_op(k_reg)]));
            "%r_kcoord_b"
        } else {
            k_reg
        };
        if load_a {
            for atom in 0..num_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
                }
                emit_a_atom(body, k_reg, atom);
            }
        }
        b_k_reg
    };
    if let TmaLoadCluster::PeerSlicedMulticast { mask, rank } = cluster
        && load_b
    {
        let b_k_reg = emit_mcast_a(body);
        let mc = TmaLoadCluster::PeerSlicedMulticast { mask, rank };
        if let Some(b_swz) = b_kn_swz {
            emit_tma_kn_b_atoms(
                body, dtype, b_swz, tile_k, rows_b, "%rd_tmap_b", b_base_reg, n_reg, b_k_reg,
                None, (up_map, up_rows), bar_reg, swiglu_b_segments == 2, mc,
            );
            return;
        }
        let mc_mode = TmaCopyMode::Load { bar: bar_reg, cluster: mc.to_cute() };
        let half_b = rows_b / 2;
        let half_b_bytes = half_b * atom_bytes;
        if swiglu_b_segments == 2 {
            // Rank 0 multicasts gate, Rank 1 multicasts up.
            body.emit(Line::guarded("%p_leader", true, Typed::Bra { target: "L_MCAST_B_UP".into() }));
            for atom in 0..num_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, b_k_reg, [vreg_op(b_k_reg), imm(atom_elems as u64)]));
                }
                let dst = (b_base_reg, atom * b_atom_bytes);
                cute::emit_tma_copy(body, 2, mc_mode, dst, "%rd_tmap_b", &[b_k_reg, n_reg]);
            }
            body.emit(Line::instruction(Typed::Bra { target: "L_MCAST_B_DONE".into() }));
            body.emit(Line::Label("L_MCAST_B_UP".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_rows)]));
            for atom in 0..num_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, b_k_reg, [vreg_op(b_k_reg), imm(atom_elems as u64)]));
                }
                let dst = (b_base_reg, atom * b_atom_bytes + half_b_bytes);
                cute::emit_tma_copy(body, 2, mc_mode, dst, up_map, &[b_k_reg, "%r_bcol_u"]);
            }
            body.emit(Line::Label("L_MCAST_B_DONE".into()));
            return;
        }
        // Plain K-major: zero-divergence symmetric half-B multicast (Rank 0: [0..half_b), Rank 1: [half_b..rows_b)).
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bcol_m", [vreg_op(rank), imm(half_b.into()), vreg_op(n_reg)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bbase_m", [vreg_op(rank), imm(half_b_bytes.into()), vreg_op(b_base_reg)]));
        for atom in 0..num_atoms {
            if atom > 0 {
                body.emit(Line::scalar(Alu::AddU32, b_k_reg, [vreg_op(b_k_reg), imm(atom_elems as u64)]));
            }
            let dst = ("%r_bbase_m", atom * b_atom_bytes);
            cute::emit_tma_copy(body, 2, mc_mode, dst, "%rd_tmap_b", &[b_k_reg, "%r_bcol_m"]);
        }
        return;
    }
    if let TmaLoadCluster::Multicast(mask) = cluster
        && load_b
    {
        let b_k_reg = emit_mcast_a(body);
        body.emit(Line::guarded("%p_leader", true, Typed::Bra { target: "L_MCAST_B_DONE".into() }));
        let mc = TmaLoadCluster::Multicast(mask);
        emit_b_setup(body, b_k_reg, mc);
        if b_kn_swz.is_none() {
            for atom in 0..num_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, b_k_reg, [vreg_op(b_k_reg), imm(atom_elems as u64)]));
                }
                emit_b_atom(body, b_k_reg, atom, mc);
            }
        }
        body.emit(Line::Label("L_MCAST_B_DONE".into()));
        return;
    }
    let b_cluster = match cluster {
        TmaLoadCluster::Paired2Cta | TmaLoadCluster::Paired2CtaPeerSlicedA { .. } => {
            TmaLoadCluster::Paired2Cta
        }
        _ => TmaLoadCluster::Local,
    };
    if let Some(b_swz) = b_kn_swz {
        if load_b {
            let kn = super::epilogue::KnTmaBAtoms::new(
                dtype,
                b_swz,
                tile_k,
                rows_b,
                swiglu_b_segments == 2,
            );
            let total_b = kn.total_atoms();
            let b_k_reg = if load_a && num_atoms > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_kcoord_b", [vreg_op(k_reg)]));
                "%r_kcoord_b"
            } else {
                k_reg
            };
            let iters = if load_a { num_atoms.max(total_b) } else { total_b };
            for i in 0..iters {
                if load_a && i < num_atoms {
                    if i > 0 {
                        body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
                    }
                    emit_a_atom(body, k_reg, i);
                }
                if i < total_b {
                    kn.emit_one(
                        body,
                        i,
                        "%rd_tmap_b",
                        b_base_reg,
                        n_reg,
                        b_k_reg,
                        None,
                        (up_map, up_rows),
                        bar_reg,
                        b_cluster,
                    );
                }
            }
        } else if load_a {
            for atom in 0..num_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
                }
                emit_a_atom(body, k_reg, atom);
            }
        }
        return;
    }
    if load_b {
        emit_b_setup(body, k_reg, b_cluster);
    }
    for atom in 0..num_atoms {
        if atom > 0 {
            body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
        }
        if load_a {
            emit_a_atom(body, k_reg, atom);
        }
        if load_b {
            emit_b_atom(body, k_reg, atom, b_cluster);
        }
    }
}

/// Builds the common `.param` list and `FormalKernelAbi` for Stage 4 dense/persistent GEMM.
/// The parameters and formal ABI of `launch` of the dense product `spec` planned as `plan` (a finish, as its sums'
/// plan): its arguments the whole product's in order, which a finish takes up to its epilogue program's sides and
/// its sums take but for the epilogue's (`SplitPair`).
fn build_stage4_gemm_abi_and_params(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
    b_kn_swz: Option<SwizzleMode>,
    hooks: Hooks<'_>,
    (launch, residual2): (Launch, bool),
) -> Result<(Vec<PtxParam>, FormalKernelAbi), EmitError<GemmPlanError>> {
    let req = spec.req;
    let b_n_dim: u8 = if spec.b_kn { 1 } else { 0 };
    let slice_div: u16 = if residual2 { 2 } else { 1 };
    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = output_buffer_dtype_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let e4m3_u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E4M3Fn);
    let e8m0_u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E8M0Fnu);
    let d_any = DimConstraint::AnyPos;
    let eq_m = if residual2 {
        DimConstraint::DivArgDim { arg: 0, dim: 0, div: 2 }
    } else {
        DimConstraint::EqArgDim { arg: 0, dim: 0 }
    };
    // The product's columns: B's rows, or its two parts' (`b_parts == 2`, a gated pair's halves apart).
    let parted = spec.b_parts == 2;
    let eq_n = if residual2 {
        DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 2 }
    } else if parted {
        DimConstraint::MulDivArgDim { arg: 1, dim: b_n_dim, mul: 2, div: 1 }
    } else {
        DimConstraint::EqArgDim { arg: 1, dim: b_n_dim }
    };
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let (tile_box_m, _) = derive_gemm_box_mn(plan, req.epilogue);
    let (_, raw_tma_box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);
    let mcast_peer_sliced = super::plan::hopper_mcast_2x1(&plan)
        && plan.b_uses_tma
        && hopper_mcast_b_peer_sliced(
            req.dtype,
            b_kn_swz,
            plan.tile_n,
            if req.epilogue.is_gated_packed() { 2 } else { 0 },
        );
    let tma_box_n = if mcast_peer_sliced && b_kn_swz.is_none() && !req.epilogue.is_gated_packed() {
        raw_tma_box_n / 2
    } else {
        raw_tma_box_n
    };
    let tma_box_m = if residual2 {
        (plan.tile_m / cta_div) / plan.blackwell_a_mcast_peers()
    } else {
        dense_a_box_rows(&req, &plan) / plan.blackwell_a_mcast_peers()
    };

    let mut ab = GemmAbiBuilder::new(16);

    // A finish reads none of A and B, whose extents alone it takes from its first two arguments.
    if launch.multiplies() {
        if plan.uses_tma {
            let tma = derive_expected_tma_spec(0, 2, tma_box_m, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?;
            ab.push_tma_param("tmap_a", FormalParamRole::TmaInput(0), tma);
        } else {
            ab.push_ptr_param("p_a", FormalParamRole::DeviceArg(0));
        }
        if plan.b_uses_tma {
            let tma_b = if let Some(b_swz) = b_kn_swz {
                derive_expected_tma_spec(1, 2, plan.tile_k, tma_box_n, req.dtype, b_swz)
            } else {
                derive_expected_tma_spec(1, 2, tma_box_n, plan.tile_k, req.dtype, plan.swizzle)
            }
            .map_err(EmitError::<GemmPlanError>::Internal)?;
            ab.push_tma_param("tmap_b", FormalParamRole::TmaInput(1), tma_b);
        } else {
            ab.push_ptr_param("p_b", FormalParamRole::DeviceArg(1));
        }
        // B's second part, the next argument, read as the first (`emit_load_b_part`).
        if parted {
            if plan.b_uses_tma {
                ab.push_tma_clone_param("tmap_b1", 2, ab.tma_expectations.len() - 1);
            } else {
                ab.push_ptr_param("p_b1", FormalParamRole::DeviceArg(2));
            }
        }
    }

    let tma_k_align: u32 = match req.dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => 16,
        MmaDType::NvFp4 | MmaDType::MxFp4 => 32,
    };
    // A packed operand's K is the planned one (`Hooks::packed_depth`).
    let k_dim_rule = match (hooks.packed_depth(req), req.scale_mode) {
        (Some(planned), _) => planned,
        (None, GemmScaleMode::None) => {
            if plan.loads_k_rows_by_tma(spec.b_kn) {
                DimConstraint::LogicalMultipleOf(tma_k_align)
            } else if req.dtype.is_block_scaled_fp4() {
                DimConstraint::LogicalMultipleOf(2)
            } else {
                d_any
            }
        }
        (None, GemmScaleMode::StepScales1x128) => DimConstraint::LogicalMultipleOf(128),
        (
            None,
            GemmScaleMode::BlockScaledMxFp8
                | GemmScaleMode::WeightOnlyMxFp8
                | GemmScaleMode::WeightOnlyNvFp4,
        ) => {
            DimConstraint::LogicalMultipleOf(32)
        }
        (None, GemmScaleMode::BlockScaledNvFp4) => DimConstraint::LogicalMultipleOf(64),
    };
    let tma_ep = hopper_tma_epilogue(req, plan, exec_family, launch);
    let bw_tma_ep = blackwell_tma_epilogue(spec, plan, exec_family, hooks, launch);
    let out_tma = tma_ep
        .map(|ep| (64u32, ep.cols, ep.tma_dtype, ep.swizzle))
        .or_else(|| bw_tma_ep.map(|ep| (ep.box_rows, ep.cols, ep.tma_dtype, ep.swizzle)));
    let tma_out_align = out_tma.map(|_| {
        let halved_b = if req.epilogue.is_gated_packed() && !parted { 2u32 } else { 1u32 };
        (16 / req.output_dtype.element_bytes()) * halved_b
    });
    let b_dims = if spec.b_kn {
        let n_rule = if plan.b_uses_tma {
            let align = tma_out_align.map_or(tma_k_align, |a| a.max(tma_k_align));
            DimConstraint::LogicalMultipleOf(align)
        } else {
            // Rows an `mma.sync` stage copies 16 bytes at a time (`NMinorB`).
            let base = NMinorB::planned(req, plan, true, hooks.b.is_some()).and_then(NMinorB::n_rule);
            match (base, tma_out_align) {
                (Some(r), None) => r,
                (None, Some(a)) => DimConstraint::MultipleOf(a),
                (Some(DimConstraint::MultipleOf(m)), Some(a)) => DimConstraint::MultipleOf(m.max(a)),
                (Some(r), Some(_)) => r,
                (None, None) => d_any,
            }
        };
        [DimConstraint::EqArgDim { arg: 0, dim: 1 }, n_rule, d_any, d_any, d_any]
    } else {
        // B read through a program spans K as it lies (`hooked::Stored::depth_rule`).
        let b_k = match hooks.b {
            Some(read) => read.stored.depth_rule(0, 1).ok_or(GemmPlanError::InvalidDimensions)?,
            None => DimConstraint::EqArgDim { arg: 0, dim: 1 },
        };
        let b_n = if residual2 {
            let row_mult = if spec.input_tiled_scales { 256u32 } else { 2u32 };
            DimConstraint::MultipleOf(row_mult.max(tma_out_align.map_or(2, |a| a * 2)))
        } else if parted
            && matches!(
                req.scale_mode,
                GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
            )
            && !req.epilogue.is_gated_packed()
        {
            DimConstraint::MultipleOf(plan.tile_n.max(tma_out_align.unwrap_or(1)))
        } else {
            tma_out_align.map_or(d_any, DimConstraint::MultipleOf)
        };
        [b_n, b_k, d_any, d_any, d_any]
    };
    // An operand read through a program lies as its own type (`hooked::Read`), each other as the product's.
    let read_mask = |read: Option<Read<'_>>| read.map_or(in_mask, |read| read.stored.buffer_mask());
    let b_same_as_a = (hooks.a.is_none() && hooks.b.is_none()).then_some(0);
    let a_m_rule = if residual2 {
        DimConstraint::MultipleOf(if spec.input_tiled_scales { 256 } else { 2 })
    } else {
        d_any
    };
    ab.arg_specs = vec![
        gemm_buf_2d(read_mask(hooks.a), a_m_rule, k_dim_rule),
        FormalBufferSpec {
            dtype_mask: read_mask(hooks.b),
            rank: Some(2),
            dims: b_dims,
            same_dtype_as_arg: b_same_as_a,
        },
    ];
    let ordered_splits = launch.ordered_splits(plan.splits);
    let ordered_sums = launch.is_sums() && ordered_splits > 1;
    let b_n_fixed = if parted { req.n / 2 } else { req.n };
    if launch.finishes() || ordered_sums {
        ab.arg_specs[0].dims[0] = DimConstraint::Fixed(req.m.into());
        ab.arg_specs[1].dims[usize::from(b_n_dim)] = DimConstraint::Fixed(b_n_fixed.into());
        if ordered_sums {
            ab.arg_specs[0].dims[1] = match hooks.packed_depth(req) {
                Some(planned) => planned,
                None if req.dtype.is_block_scaled_fp4() => DimConstraint::LogicalFixed(req.k.into()),
                None => DimConstraint::Fixed(req.k.into()),
            };
        }
    }
    if tma_box_m < tile_box_m {
        ab.arg_specs[0].dims[0] = DimConstraint::Fixed(u64::from(req.m) * u64::from(slice_div));
    }
    if parted {
        let mut dims = b_dims;
        dims[usize::from(b_n_dim)] = DimConstraint::EqArgDim { arg: 1, dim: b_n_dim };
        ab.arg_specs.push(FormalBufferSpec {
            dtype_mask: read_mask(hooks.b),
            rank: Some(2),
            dims,
            same_dtype_as_arg: Some(1),
        });
    }

    // Optional input scale tensors (`StepScales1x128`, `BlockScaledMxFp8`, `BlockScaledNvFp4`): A's, then B's.
    let input_scales = match req.scale_mode {
        GemmScaleMode::None | GemmScaleMode::WeightOnlyMxFp8 | GemmScaleMode::WeightOnlyNvFp4 => None,
        GemmScaleMode::StepScales1x128 => {
            let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: 128 };
            let b_columns = if spec.input_tiled_scales {
                DimConstraint::CeilDivArgDim { arg: 1, dim: b_n_dim, div: 128 }
            } else {
                eq_n
            };
            Some([gemm_buf_2d(f32_mask, k_blocks, eq_m), gemm_buf_2d(f32_mask, k_blocks, b_columns)])
        }
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4 => {
            let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
            let logical_div = if is_nvfp4 { 16u16 } else { 32u16 };
            let sf_mask = if is_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
            let blocks = |rows: DimConstraint, row_tiles: DimConstraint| {
                if spec.input_tiled_scales {
                    let k_scale_tiles = DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
                    FormalBufferSpec {
                        dtype_mask: sf_mask,
                        rank: Some(4),
                        dims: [row_tiles, k_scale_tiles, DimConstraint::Fixed(32), DimConstraint::Fixed(16), d_any],
                        same_dtype_as_arg: None,
                    }
                } else {
                    let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
                    gemm_buf_2d(sf_mask, rows, k_blocks)
                }
            };
            let sfb_rows = if parted { DimConstraint::EqArgDim { arg: 1, dim: b_n_dim } } else { eq_n };
            let (sfa_rows, sfa_tiles, sfb_rows, sfb_tiles) = if residual2 {
                (
                    DimConstraint::EqArgDim { arg: 0, dim: 0 },
                    DimConstraint::DivArgDim { arg: 0, dim: 0, div: 128 },
                    DimConstraint::EqArgDim { arg: 1, dim: b_n_dim },
                    DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 128 },
                )
            } else {
                (
                    eq_m,
                    DimConstraint::CeilDivArgDim { arg: 0, dim: 0, div: 128 },
                    sfb_rows,
                    DimConstraint::CeilDivArgDim { arg: 1, dim: b_n_dim, div: 128 },
                )
            };
            Some([blocks(sfa_rows, sfa_tiles), blocks(sfb_rows, sfb_tiles)])
        }
    };
    let mut sfb_spec_for_part1: Option<(u8, FormalBufferSpec)> = None;
    for (name, scales) in ["p_sfa", "p_sfb"].into_iter().zip(input_scales.into_iter().flatten()) {
        let idx = ab.arg_specs.len() as u8;
        if name == "p_sfb"
            && parted
            && matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4)
            && !req.epilogue.is_gated_packed()
        {
            sfb_spec_for_part1 = Some((idx, scales));
        }
        if launch.multiplies() {
            ab.push_device_arg(name, scales);
        } else {
            ab.arg_specs.push(scales);
        }
    }
    if let Some((sfb0_idx, sfb1_spec)) = sfb_spec_for_part1 {
        let spec1 = FormalBufferSpec { same_dtype_as_arg: Some(sfb0_idx), ..sfb1_spec };
        if launch.multiplies() {
            ab.push_device_arg("p_sfb1", spec1);
        } else {
            ab.arg_specs.push(spec1);
        }
    }

    // Optional traced device-buffer epilogue scales (`a_tensor_scale`, `b_tensor_scale`,
    // `b_column_scales`, `out_tensor_scale_buf`).
    let scales = spec.epilogue_scales;
    ab.push_epilogue_scales(scales, gemm_buf_1d(f32_mask, eq_n), true);

    // Optional epilogue side inputs (`bias[N]`, `residual[M, N_out]`, `acc_in[M, N_out]`).
    let is_swiglu = req.epilogue.is_gated_packed();
    let halved = u16::from(is_swiglu && !parted) + 1;
    let out_n_dim = if residual2 {
        DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 2 * halved }
    } else {
        match (is_swiglu, parted) {
            (true, true) => DimConstraint::EqArgDim { arg: 1, dim: b_n_dim },
            (true, false) => DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 2 },
            (false, _) => eq_n,
        }
    };
    if req.epilogue.has_bias() {
        ab.push_device_arg("p_bias", gemm_buf_1d(f32_mask, eq_n));
    }
    if req.epilogue.has_residual() {
        let res_mask = if req.output_dtype.is_block_quant() { f32_mask } else { out_mask };
        ab.push_device_arg("p_residual", gemm_buf_2d(res_mask, eq_m, out_n_dim));
    }

    // Output buffer(s): `p_out` (+ `p_out_scales` for post-GEMM MXFP8 / NVFP4 quantizing epilogue).
    let out_code_cols = if matches!(req.output_dtype, GemmOutputDType::NvFp4) {
        DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 2 * halved * slice_div }
    } else {
        out_n_dim
    };
    if req.accumulate {
        ab.push_acc_in(gemm_buf_2d(out_mask, eq_m, out_code_cols), false);
    }
    let sums = || FormalScratchSpec {
        min_align: 16,
        size_factors: [
            ScratchFactor::ArgDim { arg: 0, dim: 0 },
            ScratchFactor::ArgDim { arg: 1, dim: b_n_dim },
            ScratchFactor::Fixed(4u64.saturating_mul(u64::from(ordered_splits.max(1)))),
            ScratchFactor::One,
        ],
        needs_initialized: ordered_splits <= 1 || launch.finishes(),
        writes_output: launch.is_sums(),
        unique_writes: ordered_splits > 1 && !launch.finishes(),
    };
    if launch.finishes() {
        ab.push_scratch("p_sums", sums());
    }
    if launch.is_sums() {
        ab.push_scratch("p_out", sums());
    } else if let Some((box_rows, cols, tma_dtype, swizzle)) = out_tma {
        let tma = derive_expected_tma_spec_with_dtype(0, 2, box_rows, cols, tma_dtype, swizzle)
            .map_err(EmitError::<GemmPlanError>::Internal)?;
        ab.push_tma_param("tmap_out", FormalParamRole::TmaOutput(0), tma);
        ab.ret_specs.push(gemm_buf_2d(out_mask, eq_m, out_code_cols));
    } else {
        ab.push_ret("p_out", gemm_buf_2d(out_mask, eq_m, out_code_cols));
    }

    if req.output_dtype.is_block_quant() {
        let is_nvfp4_out = matches!(req.output_dtype, GemmOutputDType::NvFp4);
        let blk = if is_nvfp4_out { 16u16 } else { 32u16 };
        let out_sf_mask = if is_nvfp4_out { e4m3_u8_mask } else { e8m0_u8_mask };
        let mul = halved;
        let scale_spec = if req.tiled_scales {
            FormalBufferSpec {
                dtype_mask: out_sf_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::DivArgDim { arg: 0, dim: 0, div: 128 * slice_div },
                    DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 4 * blk * mul * slice_div },
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                    d_any,
                ],
                same_dtype_as_arg: None,
            }
        } else {
            gemm_buf_2d(out_sf_mask, eq_m, DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: blk * mul * slice_div })
        };
        ab.push_ret("p_out_scales", scale_spec);
    }

    // Problem dimensions `(M, N, K)` (+ optional NVFP4 output `tensor_scale`).
    let mnk_rules = if launch.finishes() || ordered_sums {
        [req.m, b_n_fixed, req.k].map(ScalarParamRule::Fixed)
    } else {
        [
            if residual2 { ScalarParamRule::EqArgDiv { arg: 0, dim: 0, div: 2 } }
            else { ScalarParamRule::EqArgDim { arg: 0, dim: 0 } },
            if residual2 { ScalarParamRule::EqArgDiv { arg: 1, dim: b_n_dim, div: 2 } }
            else { ScalarParamRule::EqArgDim { arg: 1, dim: b_n_dim } },
            if req.dtype.is_block_scaled_fp4() { ScalarParamRule::EqArgLogicalDiv { arg: 0, dim: 1, div: 1 } }
            else { ScalarParamRule::EqArgDim { arg: 0, dim: 1 } },
        ]
    };
    ab.push_scalar_u32s(&[("p_m", mnk_rules[0]), ("p_n", mnk_rules[1]), ("p_k", mnk_rules[2])]);
    if matches!(req.output_dtype, GemmOutputDType::NvFp4) && !scales.has_out_tensor_scale_buf {
        ab.push_scalar_f32("p_out_tscale", ScalarParamRule::Any);
    }
    let groups = DimConstraint::Fixed(1);
    if let Some(hooked) = hooks.epilogue() {
        let rows = Extent::divided(0, 0, slice_div);
        let cols = Extent::divided(1, b_n_dim, halved * slice_div);
        let mut allowed_aliases = std::mem::take(&mut ab.allowed_aliases);
        hooked.declare_epilogue(&mut ab.declared(), Extents { rows, cols, groups }, &mut allowed_aliases, false)?;
        ab.allowed_aliases = allowed_aliases;
    }
    if let Some(read) = hooks.a.filter(|_| launch.multiplies()) {
        let extents = Extents { rows: Extent::of(0, 0), cols: Extent::of(0, 1), groups };
        Hooked::of(read.program, Role::A).declare(&mut ab.declared(), extents)?;
    }
    if let Some(read) = hooks.b.filter(|_| launch.multiplies()) {
        let extents = Extents { rows: Extent::of(1, b_n_dim), cols: Extent::of(0, 1), groups };
        Hooked::of(read.program, Role::B).declare(&mut ab.declared(), extents)?;
    }

    // CLC dynamic work-stealing requires the full 2D tile grid so `try_cancel` steals pending tiles;
    // static persistent wave schedules launch `active_ctas` CTAs linearly.
    let grid_rules = if let Launch::Finish { col_blocks, .. } = launch {
        [GridDimRule::Fixed(req.m), GridDimRule::Fixed(col_blocks), GridDimRule::Fixed(1)]
    } else if plan.persistent && !plan.uses_clc {
        [GridDimRule::Fixed(plan.active_ctas), GridDimRule::Fixed(1), GridDimRule::Fixed(1)]
    } else if ordered_sums {
        let tiles_n = req.n.div_ceil(plan.tile_n);
        let tiles_m = req.m.div_ceil(plan.tile_m);
        [
            GridDimRule::Fixed(tiles_n.saturating_mul(cta_div)),
            GridDimRule::Fixed(tiles_m),
            GridDimRule::Fixed(plan.splits.max(1)),
        ]
    } else {
        let bw_a_peers = plan.blackwell_a_mcast_peers();
        [
            GridDimRule::CeilDivArgDim {
                arg: 1,
                dim: b_n_dim,
                div: (if parted { plan.tile_n / 2 } else { plan.tile_n * u32::from(slice_div) }) * bw_a_peers,
                mul: cta_div * bw_a_peers,
            },
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: plan.tile_m * u32::from(slice_div), mul: 1 },
            GridDimRule::Fixed(plan.splits.max(1)),
        ]
    };

    let zeroed_ret_indices = if launch == Launch::Whole && uses_dense_split_k(req, plan, exec_family) {
        vec![0]
    } else {
        Vec::new()
    };
    let (block, cluster, smem_bytes) = match launch {
        Launch::Finish { threads, .. } => (threads, 1, 0),
        Launch::Whole | Launch::Sums { .. } => (plan.threads_per_block, plan.cluster_ctas, plan.smem_bytes),
    };
    let (params, abi) = ab.finish((block, cluster, grid_rules, smem_bytes), req.dtype.is_block_scaled_fp4(), zeroed_ret_indices);
    abi.validate_wire_counts().map_err(|_| GemmPlanError::InvalidDimensions)?;
    Ok((params, abi))
}

/// Emits Blackwell Datacenter (`sm_100a`/`sm_103a`) Stage 4 persistent / CLC / double-buffered
/// TMEM `tcgen05.mma` GEMM with fused epilogues, block-scaled inputs, and arbitrary `(M, N, K)`.
/// Loads dense `(M, N, K)` dimensions from either standard Stage 4 `(p_m, p_n, p_k)` params or
/// legacy `GemmCodegenSpec` `(k_tiles, ld_out)` params (where `M = %nctaid.y * tile_m`).
pub(crate) fn emit_dense_dim_loads(
    body: &mut ins::PtxBody,
    legacy_params: bool,
    tile_m: u32,
    tile_k: u32,
) {
    if legacy_params {
        body.emit(Line::scalar(Alu::MovU32, "%r_M", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Y))]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_M", [vreg_op("%r_M"), imm(tile_m as u64)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("ld_out".into()), offset: 0 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_K".into()], addr: ins::Addr { base: ins::Operand::Symbol("k_tiles".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_K", [vreg_op("%r_K"), imm(tile_k as u64)]));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m".into()), offset: 0 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_n".into()), offset: 0 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_K".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_k".into()), offset: 0 } }));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_stage4_blackwell_tcgen05(
    facts: NvidiaTargetFacts,
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    ordered_planes: bool,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    let dense_split_k = uses_dense_split_k(spec.req, plan, ProductPath::Tcgen05);
    let bw_tma_ep = if params.iter().any(|p| p.name == "tmap_out") {
        blackwell_tma_epilogue(spec, plan, ProductPath::Tcgen05, hooks, Launch::Whole)
    } else {
        None
    };
    build_ws_tcgen05_dense_kernel(
        facts, spec, plan, b_kn_swz, dense_split_k, ordered_planes && dense_split_k, false, bw_tma_ep,
        kernel_name, params, hooks,
    )
}

/// Hopper (`sm_90a`) warp-specialized register split `(prod_dec, cons_inc)` for GEMM/GMM/TGMM:
/// bare TMA/copy producers use `hopper_setmaxnreg_budgets` (`(40, 232)` for 2 CWGs), while hooked
/// producers (`emit_settle_read` / `emit_tgmm_mn_rows_copy` + vectorized side loads) keep enough
/// registers to eliminate local-memory spilling (`0 B` frame) within the 64K CTA register file.
pub(crate) const fn hopper_gemm_setmaxnreg_budgets(
    consumer_wgs: u32,
    prod_hooked: bool,
    has_step_scales: bool,
    tile_n: u32,
) -> (u32, u32) {
    if !prod_hooked {
        return hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    }
    match consumer_wgs {
        1 => (104, 256),
        2 if has_step_scales && tile_n >= 128 => (64, 224),
        2 if tile_n > 192 => (88, 208),
        2 => (104, 200),
        _ => hopper_setmaxnreg_budgets(1 + consumer_wgs, 1),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HopperDenseMode {
    Standard,
    OrderedPlanes,
    Legacy,
}

fn tile_counts(body: &mut impl ins::EmitPtx, plan: GemmLaunchPlan) {
    for (count, extent, tile) in [
        ("%r_tm", "%r_M", plan.tile_m),
        ("%r_tn", "%r_N", plan.tile_n),
        ("%r_kt", "%r_K", plan.tile_k),
    ] {
        body.emit(Line::scalar(Alu::AddU32, count, [vreg_op(extent), imm((tile - 1).into())]));
        body.emit(Line::scalar(Alu::DivU32, count, [vreg_op(count), imm(tile.into())]));
    }
}

/// Emits Hopper (`sm_90a`) persistent cooperative / ping-pong warp-specialized `wgmma.mma_async`
/// GEMM with planar-snake L2 swizzle, `StepScales1x128`, fused epilogues, and arbitrary `(M, N, K)`.
fn build_stage4_hopper_wgmma(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    mode: HopperDenseMode,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> Result<PtxKernel, EmitError<GemmPlanError>> {
    let hooked = hooks.epilogue();
    let req = spec.req;
    let mcast = super::plan::hopper_mcast_2x1(&plan);
    let local_m = if mcast { plan.tile_m / plan.cluster_ctas } else { plan.tile_m };
    let work_stride = if mcast { plan.active_ctas / plan.cluster_ctas } else { plan.active_ctas };
    let a_bytes = req.dtype.checked_tile_bytes(local_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let (a_uses_tma, b_uses_tma) = (plan.uses_tma, plan.b_uses_tma);
    // A's box rows (`dense_a_box_rows`): its stage keeps the tile's rows, its transactions the box's.
    let (tile_rows, _) = derive_gemm_box_mn(plan, req.epilogue);
    let a_rows = dense_a_box_rows(&req, &plan);
    let a_loaded = req.dtype.checked_tile_bytes(a_rows * plan.tile_k).unwrap_or(0);
    let tx_bytes = u32::from(a_uses_tma) * a_loaded + u32::from(b_uses_tma) * b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let empty_bars_base = bars_base + stages * 8;
    // Ping-pong uses an independent second full-barrier array (`full_bars_1`) so Producer wakes
    // consumer WG 0 on even tile iterations and WG 1 on odd tile iterations, overlapping WG 0's
    // epilogue 100% with WG 1's WGMMA with zero deadlock (`empty_bar` count = 128 per WG!).
    let full_bars_1_base = empty_bars_base + stages * 8;
    let raw_bars_base = full_bars_1_base + stages * 8;
    let is_swiglu = req.epilogue.is_gated_packed();
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let scale_bytes = if has_step_scales { 4 * (local_m + plan.tile_n) } else { 0 };
    let mut staging = Staging::new(
        req.dtype,
        plan.tile_k,
        "%r_K",
        spec.b_kn.then_some(b_rows(spec.b_parts)),
        stages,
        tx_bytes > 0,
        a_bytes + b_bytes + scale_bytes,
    )
    .with_settle_threads(HOPPER_SETTLE_THREADS);
    // Operands read through programs (`hooked::Read`): A's rows span M, B's its N.
    let (a_read, b_read) = staged_reads(hooks, ("%r_M", "%r_N"), None, spec.req.accurate);
    if !a_uses_tma {
        let rows = TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" };
        staging.add_k_minor("%rd_a", rows, local_m, 0, plan.swizzle, "A", a_read);
    }
    // A gated pair's values where they lie apart from its gates (`Stage4GemmSpec::b_parts`).
    let up = (spec.b_parts == 2).then_some("%rd_b1");
    if !b_uses_tma && spec.b_kn {
        staging.add_n_minor(("%rd_b", up), plan.tile_n, is_swiglu, a_bytes, b_kn_swz, plan.swizzle, b_read);
    } else if !b_uses_tma {
        let rows = if is_swiglu {
            TileRowSource::SwigluHalves { base_out_col: "%r_bcol", ldo: "%r_ldo", up, warp_n: plan.tile_n }
        } else {
            TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }
        };
        staging.add_k_minor("%rd_b", rows, plan.tile_n, a_bytes, plan.swizzle, "B", b_read);
    }
    let staging = staging;
    let k_minor_desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let desc_template = k_minor_desc(local_m);
    let desc_b_template = if let Some(b_swz) = b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swz, plan.tile_k);
        encode_smem_matrix_desc(0, b_lbo, b_sbo, 0, b_swz)
    } else {
        k_minor_desc(plan.tile_n)
    };
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let legacy_params = mode == HopperDenseMode::Legacy;
    let dense_split_k = uses_dense_split_k(req, plan, ProductPath::Wgmma);
    let ordered_planes = mode == HopperDenseMode::OrderedPlanes && dense_split_k;
    let splits = plan.splits.max(1);
    let tma_ep = if legacy_params || !params.iter().any(|p| p.name == "tmap_out") {
        None
    } else {
        hopper_tma_epilogue(req, plan, ProductPath::Wgmma, Launch::Whole)
    };
    let sums_smem_ep = if dense_split_k
        && tma_ep.is_none()
        && !legacy_params
        && matches!(req.output_dtype, GemmOutputDType::F32)
        && !is_swiglu
        && !req.accumulate
        && hooks.epilogue().is_none()
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && !spec.epilogue_scales.has_input_scales()
    {
        hopper_smem_epilogue(req, plan, ProductPath::Wgmma)
    } else {
        None
    };
    let local_empty_count = if plan.pingpong { 1 } else { consumer_wgs };
    let leader_empty_count = if mcast { plan.cluster_ctas * local_empty_count } else { local_empty_count };
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
        stage_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let cwg_a_stride_bytes = if plan.pingpong { 0 } else { 64 * atom_bytes };
    let wgmma_n = plan.tile_n;
    let prod_hooked = !staging.is_empty() && (hooks.a.is_some() || hooks.b.is_some());
    let (prod_dec_regs, cons_inc_regs) =
        hopper_gemm_setmaxnreg_budgets(consumer_wgs, prod_hooked, has_step_scales, wgmma_n);
    let n_acc_regs = wgmma_n / 2;
    let n_groups = wgmma_n / 8;

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(416));
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_tma_or_ptr(&mut body, a_uses_tma, ("%rd_tmap_a", "tmap_a"), ("%rd_a", "p_a"));
    emit_load_tma_or_ptr(&mut body, b_uses_tma, ("%rd_tmap_b", "tmap_b"), ("%rd_b", "p_b"));
    emit_load_b_part(&mut body, spec.b_parts, b_uses_tma, "b");
    if has_step_scales {
        emit_load_global_ptrs(&mut body, &[("%rd_sfa", "p_sfa"), ("%rd_sfb", "p_sfb")]);
    }
    if req.epilogue.has_bias() {
        emit_load_global_ptr(&mut body, "%rd_bias", "p_bias");
    }
    if req.epilogue.has_residual() {
        emit_load_global_ptr(&mut body, "%rd_res", "p_residual");
    }
    if req.accumulate {
        emit_load_global_ptr(&mut body, "%rd_acc_in", "p_acc_in");
    }
    let out_param = if legacy_params { "out_ptr" } else { "p_out" };
    emit_load_tma_or_ptr(&mut body, tma_ep.is_some(), ("%rd_tmap_out", "tmap_out"), ("%rd_out", out_param));
    hooks.loads(&mut body);
    if req.output_dtype.is_block_quant() {
        emit_load_global_ptr(&mut body, "%rd_os", "p_out_scales");
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, false);
    emit_dense_dim_loads(&mut body, legacy_params, plan.tile_m, plan.tile_k);
    emit_gated_rows(&mut body, is_swiglu, spec.b_parts);
    emit_step_scale_row(&mut body, spec.input_tiled_scales && spec.req.scale_mode.is_per_step());
    staging.emit_setup(&mut body);
    tile_counts(&mut body, plan);
    body.emit(Line::scalar(Alu::MulLoU32, "%r_total_tiles", [vreg_op("%r_tm"), vreg_op("%r_tn")]));
    if dense_split_k {
        body.emit(Line::scalar(Alu::MovU32, "%r_kt_total", [vreg_op("%r_kt")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_total_work", [vreg_op("%r_total_tiles"), imm(splits as u64)]));
        super::ring::split_partition(&mut body, "%r_kt_total", splits);
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_twg", [vreg_op("%r_tid"), imm(127)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rel", [vreg_op("%r_twg"), imm(1)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_tid"), imm(7)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cy", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    if mcast {
        body.emit(Line::scalar(Alu::ShrU32, "%r_clx", [vreg_op("%r_cx"), imm(1)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_rank", [ins::Operand::Special(ins::SpecialReg::ClusterCtaRank)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_leader", [vreg_op("%r_rank"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_peer", [vreg_op("%r_rank"), imm(0)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_peer", [vreg_op("%r_rank"), imm(1)]));
        body.emit(Line::scalar(Alu::MovU16, "%rh_mcast", [imm(3)]));
    }
    let mcast_peer_sliced = mcast
        && hopper_mcast_b_peer_sliced(
            req.dtype,
            b_kn_swz,
            plan.tile_n,
            if is_swiglu { 2 } else { 0 },
        );
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(bars_base as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(empty_bars_base as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars1", [vreg_op("%r_smem"), imm(full_bars_1_base as u64)]));
    staging.emit_bars(&mut body, "%r_smem", raw_bars_base);
    let full_arrivals = staging.loaded_arrivals(tx_bytes > 0);

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
    for s in 0..stages {
        let off = s * 8;
        body.emit(Line::instruction(Typed::MbarInit { addr: ("%r_full_bars", off).into(), arrivals: imm(full_arrivals.into()) }));
        if mcast && !mcast_peer_sliced {
            // Only rank 0 (`%p_leader`) multicasts B to both CTAs; rank 1 loads only local A, so
            // rank 0's empty barrier awaits both CTAs while rank 1's awaits only its own consumers.
            body.emit(Line::guarded("%p_leader", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_empty_bars"), offset: (off) as i64 }, arrivals: imm(leader_empty_count as u64) }));
            body.emit(Line::guarded("%p_peer", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_empty_bars"), offset: (off) as i64 }, arrivals: imm(local_empty_count as u64) }));
        } else {
            let empty_count = if mcast { leader_empty_count } else { local_empty_count };
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_empty_bars"), offset: (off) as i64 }, arrivals: imm(empty_count as u64) }));
        }
        if plan.pingpong {
            body.emit(Line::instruction(Typed::MbarInit { addr: ("%r_full_bars1", off).into(), arrivals: imm(full_arrivals.into()) }));
        }
        staging.emit_bar_init(&mut body, s);
    }
    body.emit(Line::Label("L_MBAR_DONE".into()));
    if mcast {
        body.emit(Line::instruction(Typed::MbarInitFence));
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        crate::codegen::cute::emit_cluster_barrier(&mut body);
    } else {
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_prod", [vreg_op("%r_wg"), imm(0)]));
    body.emit(Line::guarded("%p_prod", true, Typed::Bra { target: "L_CONSUMER".into() }));

    // Producer warpgroup: lane 0 of warp 0 issues the TMA loads, all lanes of warp 0 fetch rows TMA
    // cannot load, and warps 1..3 (96 threads) settle them into place.
    body.emit(Line::instruction(Typed::SetMaxNReg { raise: false, count: prod_dec_regs }));
    if staging.is_empty() {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_wrap", [vreg_op("%r_tid"), imm(32)]));
        body.emit(Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }));
        body.emit(Line::instruction(Typed::ElectSync { dst: None, pred: "%p_wrap".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }));
    } else {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_wrap", [vreg_op("%r_tid"), imm(FETCH_LANES as u64)]));
        body.emit(Line::guarded("%p_wrap", false, Typed::Bra { target: "L_PROD_SETTLE".into() }));
    }
    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    // The ring the producers fill and the consumers drain, each side's walk the engine's (`WsRing`), a staged
    // operand's through raw slots of its own (`Staging`): every kernel is checked against the engine's templates
    // (`sync_check`). Ping-pong consumers take the tiles in turns, the producer's tile `piter` warpgroup
    // `piter % 2`'s, each tile's slots filling on its warpgroup's full barriers (`%r_fb_sel`).
    let full = if plan.pingpong { "%r_fb_sel" } else { "%r_full_bars" };
    let ring = if mcast {
        WsRing::acquiring_cluster(stages, stage_stride, full, "%r_empty_bars", "%r_peer", !mcast_peer_sliced)
    } else {
        WsRing::acquiring(stages, stage_stride, full, "%r_empty_bars")
    };
    let linear_idx = if mcast { "%r_clx" } else { "%r_cx" };
    // A side's view of the ring, its turn counted in `counter` where it takes turns.
    // A CTA revisits the same split when its work stride is divisible by the split count.
    let varying = dense_split_k && plan.pingpong && !work_stride.is_multiple_of(splits);
    let side = |counter| {
        let splits = varying.then_some((splits, work_stride));
        if plan.pingpong { ring.taking_turns(Turns { counter, splits, full: ["%r_full_bars", "%r_full_bars1"] }) } else { ring }
    };
    let producer_ring = side("%r_piter");
    let staged = !staging.is_empty();
    let mut rings: Vec<Ring> = Vec::new();
    // Goes through every tile of this CTA, `steps` printing each tile's walk of its K steps, which leaves to
    // `L_{p}_NEXT_TILE`, after `start` set the walk's counters. `p` keeps the labels apart.
    let emit_split_k_range = |body: &mut ins::PtxBody| {
        if dense_split_k {
            super::ring::split_interval(body, "%r_kt");
        }
    };
    let init_tile_idx = |body: &mut ins::PtxBody| {
        if plan.persistent {
            if dense_split_k {
                body.emit(Line::scalar(Alu::MovU32, "%r_work_idx", [vreg_op(linear_idx)]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_tile_idx", [vreg_op(linear_idx)]));
            }
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_tile_idx", [vreg_op("%r_cy"), vreg_op("%r_tn"), vreg_op("%r_cx")]));
            if dense_split_k {
                body.emit(Line::scalar(Alu::MovU32, "%r_sp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
            }
        }
    };
    let pp_paired = plan.pingpong && plan.persistent && !dense_split_k;
    // L2-coherent ping-pong tile pairing: on every full or partial 2-tile wave across `work_stride`
    // CTAs, pairs adjacent tiles `(2*c, 2*c + 1)` onto WG 0 and WG 1 of the same SM (sharing A/B
    // inside the same L2 band instead of striding `active_ctas` tiles apart), while keeping all
    // `min(work_stride, total_tiles)` SMs active and `iter = 0, 1, ..., n_c - 1` contiguous per CTA.
    let emit_pp_tile_step = |body: &mut ins::PtxBody, iter_reg: &str, exit_label: &str, tag: &str| {
        let wave_tiles = work_stride.saturating_mul(2);
        body.emit(Line::scalar(Alu::ShrU32, "%r_ps0", [vreg_op(iter_reg), imm(1)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_ps1", [vreg_op(iter_reg), imm(1)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_ps2", [vreg_op("%r_ps0"), imm(wave_tiles as u64)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_ps2"), vreg_op("%r_total_tiles")]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: exit_label.to_string() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_ps3", [vreg_op("%r_total_tiles"), vreg_op("%r_ps2")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_tdone", [vreg_op("%r_ps3"), imm(work_stride as u64)]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: format!("L_{tag}_PP_SINGLE") }));
        body.emit(Line::scalar(Alu::SubU32, "%r_ps0", [vreg_op("%r_ps3"), imm(work_stride as u64)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_ps0", [vreg_op("%r_ps0"), imm(work_stride as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tdone", [vreg_op(linear_idx), vreg_op("%r_ps0")]));
        body.emit(Line::guarded("%p_tdone", true, Typed::Bra { target: format!("L_{tag}_PP_TAIL") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tile_idx", [vreg_op(linear_idx), imm(1)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), vreg_op("%r_ps1")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), vreg_op("%r_ps2")]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_PP_READY") }));
        body.emit(Line::Label(format!("L_{tag}_PP_TAIL")));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_tdone", [vreg_op("%r_ps1"), imm(0)]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: exit_label.to_string() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_ps0"), vreg_op(linear_idx)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), vreg_op("%r_ps2")]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_PP_READY") }));
        body.emit(Line::Label(format!("L_{tag}_PP_SINGLE")));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_tdone", [vreg_op("%r_ps1"), imm(0)]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: exit_label.to_string() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_ps2"), vreg_op(linear_idx)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_tile_idx"), vreg_op("%r_total_tiles")]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: exit_label.to_string() }));
        body.emit(Line::Label(format!("L_{tag}_PP_READY")));
    };
    let walk = |body: &mut ins::PtxBody,
                p: &str,
                start: &dyn Fn(&mut ins::PtxBody),
                steps: &mut dyn FnMut(&mut ins::PtxBody)| {
        start(body);
        body.emit(Line::scalar(Alu::MovU32, "%r_piter", [imm(0)]));
        if !pp_paired {
            init_tile_idx(body);
        }
        body.emit(Line::Label(format!("L_{p}_TILE")));
        if pp_paired {
            emit_pp_tile_step(body, "%r_piter", "L_PROD_EXIT", p);
        } else if dense_split_k && plan.persistent {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_work_idx"), vreg_op("%r_total_work")]));
            body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_PROD_EXIT".into() }));
            body.emit(Line::scalar(Alu::DivU32, "%r_tile_idx", [vreg_op("%r_work_idx"), imm(splits as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_sp", [vreg_op("%r_work_idx"), imm(splits as u64)]));
        } else {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_tile_idx"), vreg_op("%r_total_tiles")]));
            body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_PROD_EXIT".into() }));
        }
        emit_split_k_range(body);
        emit_planar_snake_coords(body, "%r_tile_idx", "%r_tm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
        body.emit(Line::scalar(Alu::MulLoU32, "%r_arow", [vreg_op("%r_mt"), imm(plan.tile_m as u64)]));
        if mcast {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_arow", [vreg_op("%r_rank"), imm(local_m as u64), vreg_op("%r_arow")]));
        }
        body.emit(Line::scalar(Alu::MulLoU32, "%r_bcol", [vreg_op("%r_nt"), imm(out_tile_n as u64)]));
        steps(body);
        body.emit(Line::Label(format!("L_{p}_NEXT_TILE")));
        if plan.persistent {
            body.emit(Line::scalar(Alu::AddU32, "%r_piter", [vreg_op("%r_piter"), imm(1)]));
            if !pp_paired {
                if dense_split_k {
                    body.emit(Line::scalar(Alu::AddU32, "%r_work_idx", [vreg_op("%r_work_idx"), imm(work_stride as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm(work_stride as u64)]));
                }
            }
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{p}_TILE") }));
        } else {
            body.emit(Line::instruction(Typed::Bra { target: "L_PROD_EXIT".into() }));
        }
    };
    // A stage's TMA loads of its K step into the slot at `sbase`, completing the transactions on the barrier in `bar`.
    let load_tma = |body: &mut ins::PtxBody, kidx: &str, sbase: &str, bar: &str| {
        let step_reg = if dense_split_k {
            body.emit(Line::scalar(Alu::AddU32, "%r_kabs", [vreg_op("%r_kstart"), vreg_op(kidx)]));
            "%r_kabs"
        } else {
            kidx
        };
        body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(step_reg), imm(plan.tile_k as u64)]));
        emit_tma_2d_atoms_stage4(
            body,
            req.dtype,
            plan.swizzle,
            plan.tile_k,
            local_m,
            plan.tile_n,
            (a_uses_tma, b_uses_tma),
            sbase,
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%rd_tmap_b",
            tma_up(spec.b_parts, "%rd_tmap_b", "%rd_tmap_b1"),
            bar,
            a_bytes,
            if is_swiglu { 2 } else { 0 },
            b_kn_swz,
            if !mcast {
                TmaLoadCluster::Local
            } else if mcast_peer_sliced {
                TmaLoadCluster::PeerSlicedMulticast { mask: "%rh_mcast", rank: "%r_rank" }
            } else {
                TmaLoadCluster::Multicast("%rh_mcast")
            },
        );
    };
    if staged {
        // The fetching lanes fill the raw slots (and lane 0 has TMA load the stage's other operands beside them); the
        // settling threads move the rows into the stage and complete it: two rings, the stages' and the raw slots'.
        let raw = staging.raw_slots();
        let coords = Coords {
            step: if dense_split_k { "%r_kabs" } else { "%r_kidx" },
            b_col: "%r_bcol",
            half: "%r_ldo",
        };
        walk(&mut body, "PROD", &WsRing::start, &mut |body: &mut ins::PtxBody| {
            let fetched = if tx_bytes > 0 { Fetched::BesideTma { bytes: tx_bytes, load: load_tma } } else { Fetched::Alone };
            rings.push(producer_ring.fetch_staged(body, ("PROD", "L_PROD_K", "L_PROD_NEXT_TILE"), raw, fetched,
                |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
                    let step_reg = if dense_split_k {
                        body.emit(Line::scalar(Alu::AddU32, "%r_kabs", [vreg_op("%r_kstart"), vreg_op(kidx)]));
                        "%r_kabs"
                    } else {
                        kidx
                    };
                    staging.emit_copies(body, step_reg, ("%r_bcol", "%r_ldo"), sbase, "%r_tid");
                }));
        });
        body.emit(Line::Label("L_PROD_SETTLE".into()));
        body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(FETCH_LANES as u64)]));
        walk(&mut body, "SETTLE", &WsRing::start, &mut |body: &mut ins::PtxBody| {
            rings.push(producer_ring.settle_staged(body, ("SETTLE", "L_SETTLE_K", "L_SETTLE_NEXT_TILE"), raw,
                |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
                    if dense_split_k {
                        body.emit(Line::scalar(Alu::AddU32, "%r_kabs", [vreg_op("%r_kstart"), vreg_op(kidx)]));
                    }
                    staging.emit_moves(body, sbase, "%r_tid", Some(coords));
                }));
        });
    } else {
        // Unstaged, TMA loads A and B (staging takes either otherwise), so there are transactions to expect.
        walk(&mut body, "PROD", &WsRing::start, &mut |body: &mut ins::PtxBody| {
            rings.push(producer_ring.produce(body, ("PROD", "L_PROD_K", "L_PROD_NEXT_TILE"), Arrival::Transactions(tx_bytes), load_tma));
        });
    }
    body.emit(Line::Label("L_PROD_EXIT".into()));
    if mcast {
        crate::codegen::cute::emit_cluster_barrier(&mut body);
        if req.uses_pdl {
            body.emit(Line::guarded("%p_t0", false, Typed::LaunchDependents));
        }
    }
    body.emit(Line::instruction(Typed::Ret));

    // Consumer warpgroup(s): cooperative (both WGs share each tile) or ping-pong (WG 0 takes even
    // tile iterations, WG 1 takes odd tile iterations, reading disjoint `full_bars`/`full_bars1`
    // and releasing `empty_bars` after WGMMA so epilogue overlaps the peer WG's MMA!).
    body.emit(Line::Label("L_CONSUMER".into()));
    body.emit(Line::instruction(Typed::SetMaxNReg { raise: true, count: cons_inc_regs }));
    if a_rows < tile_rows {
        let atoms = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0) / atom_bytes;
        emit_zeroed_a_rows(&mut body, &plan, atom_bytes, atoms, a_rows, consumer_threads);
    }
    body.emit(Line::scalar(Alu::SubU32, "%r_cwg", [vreg_op("%r_wg"), imm(1)]));
    let a_cwg_reg = crate::codegen::ir::emit_hopper_cwg_a_offset(&mut body, consumer_wgs, cwg_a_stride_bytes);
    if let Some(ep) = tma_ep.or(sums_smem_ep) {
        if consumer_wgs > 1 {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_cwg1", [vreg_op("%r_cwg"), imm(1)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_ep_wg_base", [vreg_op("%r_smem"), imm(ep.base_offset as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_wg_base", [vreg_op("%r_cwg"), imm((ep.bufs * ep.sub_bytes) as u64), vreg_op("%r_ep_wg_base")]));
        if tma_ep.is_some_and(|t| t.batch_plan().1 > 1) {
            body.emit(Line::scalar(Alu::MovU32, "%r_ep_buf", [imm(0)]));
        }
        if matches!(req.output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16) {
            body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_twg"), imm(5)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_twg"), imm(31)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_stm_row", [vreg_op("%r_w4"), imm(4)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_st0", [vreg_op("%r_ln"), imm(15)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_stm_row", [vreg_op("%r_stm_row"), vreg_op("%r_st0")]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_stm_base", [vreg_op("%r_stm_row"), imm(ep.atom_bytes as u64)]));
            if ep.cols >= 16 {
                body.emit(Line::scalar(Alu::ShrU32, "%r_st0", [vreg_op("%r_ln"), imm(4)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_st0", [vreg_op("%r_st0"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_stm_base", [vreg_op("%r_stm_base"), vreg_op("%r_st0")]));
            }
        }
    }
    if plan.pingpong {
        Turns::start(&mut body);
        body.emit(Line::scalar(Alu::MovU32, "%r_citer", [vreg_op("%r_cwg")]));
        if !pp_paired {
            if dense_split_k {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_work_idx", [vreg_op("%r_cwg"), imm(work_stride.into()), vreg_op(linear_idx)]));
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tile_idx", [vreg_op("%r_cwg"), imm(work_stride.into()), vreg_op(linear_idx)]));
            }
        }
    } else {
        WsRing::start(&mut body);
        init_tile_idx(&mut body);
    }
    body.emit(Line::Label("L_CONS_TILE".into()));
    if pp_paired {
        emit_pp_tile_step(&mut body, "%r_citer", "L_CONS_DONE", "CONS");
    } else if dense_split_k && plan.persistent {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_work_idx"), vreg_op("%r_total_work")]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_CONS_DONE".into() }));
        body.emit(Line::scalar(Alu::DivU32, "%r_tile_idx", [vreg_op("%r_work_idx"), imm(splits as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_sp", [vreg_op("%r_work_idx"), imm(splits as u64)]));
    } else {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_tile_idx"), vreg_op("%r_total_tiles")]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_CONS_DONE".into() }));
    }
    emit_split_k_range(&mut body);
    emit_planar_snake_coords(&mut body, "%r_tile_idx", "%r_tm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
    for fi in 0..n_acc_regs {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    }

    let product = WarpgroupStage::plan(
        req.dtype, [local_m, wgmma_n, plan.tile_k], plan.threads_per_block,
        [Packing::ContiguousK(atom_bytes), b_kn_atom_bytes.map_or(Packing::ContiguousK(atom_bytes), Packing::ContiguousOuter)],
        (desc_template, desc_b_template), a_bytes,
    ).map_err(|e| EmitError::Internal(e.to_string()))?;
    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut ins::PtxBody, _kidx: &str, sbase: &str| {
        product.emit(body, sbase, a_cwg_reg);
    };
    let emit_wgmma_rows = |body: &mut ins::PtxBody, quad_reg: &str| {
        body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_twg"), imm(5)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_twg"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
        body.emit(Line::scalar(Alu::AndB32, quad_reg, [vreg_op("%r_ln"), imm(3)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op(quad_reg), imm(1)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_w4", [vreg_op("%r_w4"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_w4"), vreg_op("%r_grp")]));
        if !plan.pingpong {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_gr0")]));
        }
        body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_mt"), imm(plan.tile_m as u64), vreg_op("%r_gr0")]));
        if mcast {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_rank"), imm(local_m as u64), vreg_op("%r_gr0")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
    };
    // Blockwise FP8: the step's products scaled into the accumulators, which then start the next step's products at
    // zero (the tile's first step's are zeroed before its walk).
    let promote = |body: &mut ins::PtxBody, _kidx: &str| {
        if has_step_scales {
            emit_hopper_step_scale_promote(
                body,
                n_groups,
                StepPromoteMode::Dense { tiled: spec.input_tiled_scales, is_gated: is_swiglu },
                |body| {
                    emit_wgmma_rows(body, "%r_pr");
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_gc0", [vreg_op("%r_nt"), imm(out_tile_n as u64), vreg_op("%r_pr")]));
                },
                "%r_gc0",
            );
            for fi in 0..n_acc_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        }
    };
    // Ping-pong: each warpgroup takes every other tile, its turn `%r_citer`. Step scales read each step's products as
    // they land; plain sums leave them in flight.
    let consumer = side("%r_citer");
    let steps = if ordered_planes {
        Some(req.k.div_ceil(plan.tile_k).div_ceil(plan.splits.max(1)))
    } else if !dense_split_k {
        hooks.packed_depth(req).map(|_| req.k.div_ceil(plan.tile_k))
    } else {
        None
    };
    rings.push(if has_step_scales {
        consumer.consume_wgmma_read(&mut body, false, multiply, promote)
    } else {
        consumer.consume_wgmma(&mut body, false, steps, multiply)
    });
    if dense_split_k && !ordered_planes {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_kdone", [vreg_op("%r_kt"), imm(0)]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_CONS_NEXT_TILE".into() }));
    }
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [vreg_op(&format!("%f_s{fi}"))]));
        }
    }
    // WGMMA Table 139 coordinates + fused epilogue with arbitrary `(M, N)` bounds predicates.
    emit_wgmma_rows(&mut body, "%r_lquad");
    body.emit(Line::scalar(Alu::MulLoU32, "%r_gc_tile", [vreg_op("%r_nt"), imm(out_tile_n as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gc0", [vreg_op("%r_gc_tile"), vreg_op("%r_pr")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_M")]));

    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_groups = if is_swiglu { n_groups / 2 } else { n_groups };
    if is_swiglu {
        emit_fragment_gated_prepass(
            &mut body,
            (req, spec.epilogue_scales, spec.round_pre_act, hooked.is_none()),
            (0, eff_groups),
            "%r_gc0",
            b_col_ptr,
            "L_HSWSC",
        );
    }
    let emit_ep_row_setup = |body: &mut ins::PtxBody, ep: HopperTmaEpilogue| {
        // Base global row of this consumer warpgroup's 64-row SMEM output box.
        body.emit(Line::scalar(Alu::MulLoU32, "%r_ep_row", [vreg_op("%r_mt"), imm(plan.tile_m as u64)]));
        if mcast {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_row", [vreg_op("%r_rank"), imm(local_m as u64), vreg_op("%r_ep_row")]));
        }
        if !plan.pingpong {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_row", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_ep_row")]));
        }
        // Row offsets inside the 64-row SMEM box for F32 / F8E4M3 direct shared stores.
        if matches!(req.output_dtype, GemmOutputDType::F32 | GemmOutputDType::F8E4M3) {
            body.emit(Line::scalar(Alu::AddU32, "%r_st1", [vreg_op("%r_w4"), vreg_op("%r_grp")]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_ep_r0", [vreg_op("%r_st1"), imm(ep.atom_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_ep_r1", [vreg_op("%r_ep_r0"), imm((8 * ep.atom_bytes) as u64)]));
            ("%r_ep_r0", "%r_ep_r1")
        } else {
            ("", "")
        }
    };
    if ordered_planes {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_off", [vreg_op("%r_M"), vreg_op("%r_ldo")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op("%r_sp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_out_off", [vreg_op("%rd_out_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_plane_out", [vreg_op("%rd_out"), vreg_op("%rd_out_off")]));
    }
    if matches!(req.output_dtype, GemmOutputDType::MxFp8) {
        emit_fragment_block_quant_epilogue(
            &mut body,
            (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
            (0, eff_groups),
            "%r_gc_tile",
            (bias_ptr, res_ptr, b_col_ptr, None),
            "hmx",
        );
    } else if let Some(ep) = tma_ep {
        let ep_groups = ep.cols / 8;
        let needs_elem_ep = hooked.is_some()
            || req.accumulate
            || (!is_swiglu
                && (!matches!(req.epilogue, GemmEpilogue::Plain)
                    || spec.epilogue_scales.has_input_scales()));
        let (r0_smem_off, r1_smem_off) = emit_ep_row_setup(&mut body, ep);
        let (batch_sz, banks) = ep.batch_plan();
        let n_batches = ep.batch_count();
        let emit_wg_tma = |body: &mut ins::PtxBody, done_label: &str, issue: &dyn Fn(&mut ins::PtxBody)| {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_wg0", [vreg_op("%r_twg"), imm(32)]));
            body.emit(Line::guarded("%p_wg0", true, Typed::Bra { target: done_label.to_string() }));
            emit_elected_tma_issue(body, "%p_wg0", done_label, true, issue);
        };
        for b in 0..n_batches {
            let s0 = b * batch_sz;
            let s1 = (s0 + batch_sz).min(ep.subtiles);
            let len = s1 - s0;
            if needs_elem_ep {
                for s in s0..s1 {
                    let g_start = s * ep_groups;
                    for g in g_start..g_start + ep_groups {
                        emit_fragment_elem_quad(
                            &mut body, (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                            (g * 4, eff_groups * 4, g * 8, true),
                            ("%r_gr0", "%r_gr1", "%r_gc0", "%r_ldo", "%r_M", "%r_ldo", None),
                            (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr), &format!("L_HTE_{g}_"),
                            super::epilogue::keep_fragment_value,
                        );
                    }
                }
            }
            // Wait until the TMA batch that last used this staging bank finished reading SMEM.
            emit_wg_tma(&mut body, &format!("L_EP_WAIT_{b}"), &|body| {
                body.emit(Line::instruction(Typed::BulkWait { read: true, pending: banks - 1 }));
            });
            emit_wg_bar_sync(&mut body, consumer_wgs, &format!("PRE_{b}"));
            if banks > 1 {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_src", [vreg_op("%r_ep_buf"), imm((batch_sz * ep.sub_bytes) as u64), vreg_op("%r_ep_wg_base")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_ep_src", [vreg_op("%r_ep_wg_base")]));
            }
            for k in 0..len {
                if k > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_ep_src", [vreg_op("%r_ep_src"), imm((ep.sub_bytes) as u64)]));
                }
                emit_hopper_smem_store_subtile(
                    &mut body,
                    req.output_dtype,
                    ep,
                    s0 + k,
                    "%r_ep_src",
                    (r0_smem_off, r1_smem_off),
                );
            }
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            emit_wg_bar_sync(&mut body, consumer_wgs, &format!("POST_{b}"));
            emit_wg_tma(&mut body, &format!("L_EP_TMA_{b}"), &|body| {
                let mode = if dense_split_k { TmaCopyMode::ReduceAdd } else { TmaCopyMode::Store };
                if len > 1 {
                    body.emit(Line::scalar(Alu::SubU32, "%r_ep_src", [vreg_op("%r_ep_src"), imm(((len - 1) * ep.sub_bytes) as u64)]));
                }
                for k in 0..len {
                    if k > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_ep_src", [vreg_op("%r_ep_src"), imm((ep.sub_bytes) as u64)]));
                    }
                    let col_off = (s0 + k) * ep.cols;
                    if col_off == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_ep_col", [vreg_op("%r_gc_tile")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_ep_col", [vreg_op("%r_gc_tile"), imm(col_off as u64)]));
                    }
                    cute::emit_tma_copy(body, 2, mode, "%r_ep_src", "%rd_tmap_out", &["%r_ep_col", "%r_ep_row"]);
                }
                body.emit(Line::instruction(Typed::BulkCommit));
            });
            if banks > 1 {
                body.emit(Line::scalar(Alu::XorB32, "%r_ep_buf", [vreg_op("%r_ep_buf"), imm(1)]));
            }
        }
    } else if let Some(ep) = sums_smem_ep {
        let _ = emit_ep_row_setup(&mut body, ep);
        for s in 0..ep.subtiles {
            crate::codegen::gemm::epilogue::emit_hopper_smem_coalesced_subtile_stores(
                &mut body,
                ep,
                s,
                consumer_wgs,
                GemmOutputDType::F32,
                false,
                if ordered_planes {
                    crate::codegen::gemm::epilogue::HopperCoalescedStoreMode::IsolatedScratch
                } else {
                    crate::codegen::gemm::epilogue::HopperCoalescedStoreMode::ReduceF32
                },
                None,
                if ordered_planes { "%rd_plane_out" } else { "%rd_out" },
                "%r_gc_tile",
                "%r_M",
                "%r_ldo",
                "HDS",
            );
        }
    } else if !dense_split_k
        && crate::codegen::gemm::epilogue::hopper_plain_acc_pair_eligible(
            req,
            is_swiglu,
            hooked.is_some(),
            spec.epilogue_scales,
        )
    {
        let regs = crate::codegen::gemm::epilogue::PairRegs {
            tmp_u32: "%r_st0",
            pred_align: "%p_col_ok",
            packed_b32: "%b_stm0",
            off_u64: "%rd_ep_off",
            ptr_u64: "%rd_ep_ptr",
        };
        for g in 0..eff_groups {
            if spec.epilogue_scales.has_tensor_scale() {
                for r in g * 4..g * 4 + 4 {
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f{r}"), [vreg_op(&format!("%f{r}")), vreg_op("%f_ab_ts")]));
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gc0"), imm((g * 8) as u64)]));
            crate::codegen::gemm::epilogue::emit_plain_pair_acc_store_rows(
                &mut body, g * 4, req.output_dtype, "%rd_out", acc_in_ptr, "%r_gcol", "%r_ldo",
                regs, &format!("HDPA_{g}"),
            );
        }
    } else {
        for g in 0..eff_groups {
            emit_fragment_elem_quad(
                &mut body, (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                (g * 4, eff_groups * 4, g * 8, true),
                ("%r_gr0", "%r_gr1", "%r_gc0", "%r_ldo", "%r_M", "%r_ldo", None),
                (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr), &format!("L_HE_{g}_"),
                |body, out, _, row_reg, _, _| {
                    if ordered_planes {
                        crate::codegen::gemm::epilogue::emit_epilogue_store_f32_to(
                            body,
                            out,
                            GemmOutputDType::F32,
                            "%rd_plane_out",
                            ("%rd_out_off", "%rd_out_ptr"),
                            row_reg,
                            "%r_gcol",
                            "%r_ldo",
                        );
                    } else if dense_split_k {
                        body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_off", [vreg_op(row_reg), vreg_op("%r_ldo")]));
                        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op("%r_gcol")]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
                        body.emit(Line::scalar(Alu::ShlB64, "%rd_out_off", [vreg_op("%rd_out_off"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_red_ptr", [vreg_op("%rd_out"), vreg_op("%rd_out_off")]));
                        body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_red_ptr".into(), src: vec![vreg_op(out)] }));
                    } else {
                        emit_epilogue_store_f32(body, out, req.output_dtype, "%rd_out", row_reg, "%r_gcol", "%r_ldo");
                    }
                },
            );
        }
    }
    if dense_split_k && !ordered_planes {
        body.emit(Line::Label("L_CONS_NEXT_TILE".into()));
    }
    if plan.pingpong {
        body.emit(Line::scalar(Alu::AddU32, "%r_citer", [vreg_op("%r_citer"), imm(2)]));
        if !pp_paired {
            if dense_split_k {
                body.emit(Line::scalar(Alu::AddU32, "%r_work_idx", [vreg_op("%r_work_idx"), imm((work_stride * 2) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm((work_stride * 2) as u64)]));
            }
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_CONS_TILE".into() }));
    } else if plan.persistent {
        if dense_split_k {
            body.emit(Line::scalar(Alu::AddU32, "%r_work_idx", [vreg_op("%r_work_idx"), imm(work_stride as u64)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm(work_stride as u64)]));
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_CONS_TILE".into() }));
    }

    body.emit(Line::Label("L_CONS_DONE".into()));
    if tma_ep.is_some() {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_wg0", [vreg_op("%r_twg"), imm(32)]));
        body.emit(Line::guarded("%p_wg0", true, Typed::Bra { target: "L_EP_DRAIN".into() }));
        emit_elected_tma_issue(&mut body, "%p_wg0", "L_EP_DRAIN", true, |body| {
            body.emit(Line::instruction(Typed::BulkWait { read: false, pending: 0 }));
        });
    }
    if mcast {
        crate::codegen::cute::emit_cluster_barrier(&mut body);
        body.emit(Line::instruction(Typed::Ret));
    } else {
        emit_pdl_consumer_exit(&mut body, req.uses_pdl, consumer_threads);
    }

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_rel", "%p_wg0", "%p_cwg1", "%p_prod", "%p_tdone", "%p_kdone", "%p_kempty", "%p_wait", "%p_held",
                "%p_wrap", "%p_owner", "%p_m_ok", "%p_r0_ok", "%p_r1_ok", "%p_col_ok",
                "%p_store", "%p_ev_vec", "%p_v", "%p_ps0", "%p_sig_zero", "%p_qfin", "%p_qgt8",
                "%p_qinv", "%p_qpos", "%p_z",
            ],
        ),
        PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qsi", "%b_qso", "%b_qf16x2", "%b_stm0", "%b_stm1", "%b_stm2", "%b_stm3"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_N", "%r_K", "%r_ldo", "%r_tm", "%r_tn", "%r_kt", "%r_kt_total", "%r_total_tiles",
                "%r_total_work", "%r_work_idx", "%r_sp", "%r_kper", "%r_krem", "%r_kstart", "%r_kend", "%r_kabs",
                "%r_tid", "%r_wg", "%r_cwg", "%r_cwg_a", "%r_cx", "%r_cy", "%r_smem",
                "%r_full_bars", "%r_empty_bars", "%r_full_bars1", "%r_fb_sel", "%r_stage",
                "%r_par", "%r_epar", "%r_pbar", "%r_psbase", "%r_fpar_mask", "%r_bit", "%r_tkt",
                "%r_piter",
                "%r_citer", "%r_owner", "%r_tile_idx", "%r_mt", "%r_nt", "%r_arow", "%r_bcol",
                "%r_bcol_u", "%r_kidx", "%r_boff", "%r_hoff", "%r_fbar", "%r_sbase", "%r_bbase",
                "%r_kcoord", "%r_kcoord_b", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_twg", "%r_w4", "%r_ln", "%r_grp", "%r_lquad",
                "%r_pr", "%r_gr0", "%r_gr1", "%r_gc_tile", "%r_gc0", "%r_gcol", "%r_bcol_ep",
                "%r_cvt", "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
                "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qib", "%r_qblk",
                "%r_qnblks", "%r_st0", "%r_st1", "%r_st2", "%r_z", "%r_zr", "%r_zw", "%r_zs", "%r_za", "%r_zaddr",
                "%r_ep_wg_base", "%r_ep_buf", "%r_ep_src", "%r_ep_row", "%r_ep_col", "%r_ep_r0", "%r_ep_r1",
                "%r_ev_lrow", "%r_ev_row", "%r_red_al", "%r_stm_row", "%r_stm_base", "%r_stm_a",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_tmap_b1", "%rd_tmap_out", "%rd_sfa", "%rd_sfb", "%rd_bias", "%rd_b_col_s",
                "%rd_res", "%rd_acc_in", "%rd_out", "%rd_plane_out", "%rd_os", "%rd_smem",
                "%rd_da", "%rd_db",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_out_off", "%rd_out_ptr", "%rd_red_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_ep0", "%f_ep1", "%f_ep2", "%f_ep3",
                "%f_sig_tmp", "%f_one_m_sig", "%f_rs0",
                "%f_rs1", "%f_cs", "%f_qinv", "%f_qsc", "%f_qenc", "%f_qheld", "%f_qheld6",
                "%f_qdec", "%f_qden", "%f_qodd", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1",
                "%f_hk_sig",
            ],
        ),
    ];
    if mcast {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_leader", "%p_peer"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U16, &["%rh_mcast"]));
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_rank", "%r_peer", "%r_clx", "%r_bcol_m", "%r_bbase_m"],
        ));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_pbar"]));
    }
    if has_step_scales {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_s", n_acc_regs));
        reg_decls.push(step_scale_registers());
    }
    if !staging.is_empty() {
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_a", "%rd_b", "%rd_b1"]));
    }
    let reg_decls = staging.with_registers(reg_decls);

    Ok(block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(1), (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1])), Some("smem_pool".into()),
        reg_decls, crate::codegen::sync_check::checked(body, &rings),
    ))
}

/// Emits Stage 4 `2×2` warp-grid `mma.sync` persistent GEMM for Ampere (`sm_80`/`sm_86`),
/// Ada (`sm_89`), and Blackwell Consumer (`sm_120a`) with arbitrary `(M, N, K)` boundary masking,
/// planar-snake L2 swizzle, `StepScales1x128`, and full fused epilogues.
/// Whether `build_stage4_mma_sync`'s warp-local SMEM `v4` epilogue can emit for `req`:
/// whole launches keep `N` dynamic (`AnyPos` ABI) and guard alignment at runtime; fixed-`N`
/// ordered `Sums` launches (`DimConstraint::Fixed(req.n)`) prune the unreachable `v4` branch
/// when `out_n` is statically unaligned (and key `_ua` in the symbol).
const fn mma_sync_smem_v4_ep_n_aligned(ordered_planes: bool, req: GemmPlanRequest) -> bool {
    if !ordered_planes {
        return true;
    }
    let out_n = if req.epilogue.is_gated_packed() { req.n / 2 } else { req.n };
    let vec_elems = 16 / req.output_dtype.element_bytes();
    vec_elems > 0 && out_n.is_multiple_of(vec_elems)
}

#[allow(clippy::too_many_arguments)]
fn build_stage4_mma_sync(
    spec: Stage4GemmSpec,
    facts: Option<NvidiaTargetFacts>,
    plan: GemmLaunchPlan,
    legacy_params: bool,
    ordered_planes: bool,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    let hooked = hooks.epilogue();
    let uses_tma = plan.uses_tma;
    let req = spec.req;
    let dense_split_k = !legacy_params && uses_dense_split_k(req, plan, plan.exec_family());
    let ordered_planes = ordered_planes && dense_split_k;
    let atomic_split = dense_split_k && !ordered_planes;
    let splits = plan.splits.max(1);
    // Operands read through programs (`hooked::Read`): A's rows span M, B's its N.
    let (a_read, b_read) = staged_reads(hooks, ("%r_M", "%r_N"), None, req.accurate);
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    // An operand read through its program lies in its stage as its copy (`plan::gemm_stages`), B's after A's.
    let a_region = a_read.map_or(a_bytes, |read| copy_bytes(read.stored.raw(), plan.tile_m, plan.tile_k).unwrap_or(a_bytes));
    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let atom_bytes = if uses_tma {
        tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k)
    } else {
        row_bytes
    };
    let swizzle = if uses_tma { plan.swizzle } else { SwizzleMode::None };
    let a_row_swz = if !uses_tma && a_read.is_none() {
        mma_sync_row_swizzle(row_bytes)
    } else {
        (StageLayout::Rows, 0)
    };
    let b_row_swz = if !uses_tma && b_read.is_none() && !spec.b_kn {
        mma_sync_row_swizzle(row_bytes)
    } else {
        (StageLayout::Rows, 0)
    };
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bar_off = stage_stride * stages;
    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (plan.tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let subtiles_per_atom = (atom_bytes / k_sub_stride_bytes.max(1)).max(1);
    let a_swz_atom_bytes = plan.tile_m * atom_bytes;
    let b_swz_atom_bytes = plan.tile_n * atom_bytes;
    let (warps_m, warps_n) =
        crate::codegen::gemm::plan::mma_sync_warp_grid(plan.tile_m, plan.tile_n, plan.warpgroups);
    let warp_m = (plan.tile_m / warps_m).max(16);
    let warp_n = (plan.tile_n / warps_n).max(8);
    let m_atoms = (warp_m / 16).max(1);
    let n_atoms = (warp_n / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m_bytes = warp_m * atom_bytes;
    let warp_n_bytes = warp_n * atom_bytes;
    let is_swiglu = req.epilogue.is_gated_packed();
    // An N-minor B whose stage `ldmatrix.trans` reads as it lies (`NMinorB`): copied row by row, not transposed.
    let n_minor = NMinorB::planned(req, plan, spec.b_kn, b_read.is_some());
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(448));
    let mut rings = Vec::new();
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    let (a_param, b_param) = if legacy_params { ("a_ptr", "b_ptr") } else { ("p_a", "p_b") };
    emit_load_tma_or_ptr(&mut body, uses_tma, ("%rd_tmap_a", "tmap_a"), ("%rd_a", a_param));
    emit_load_tma_or_ptr(&mut body, uses_tma, ("%rd_tmap_b", "tmap_b"), ("%rd_b", b_param));
    emit_load_b_part(&mut body, spec.b_parts, uses_tma, "b");
    if has_step_scales || is_block_scaled_in {
        emit_load_global_ptrs(&mut body, &[("%rd_sfa", "p_sfa"), ("%rd_sfb", "p_sfb")]);
    }
    if req.epilogue.has_bias() {
        emit_load_global_ptr(&mut body, "%rd_bias", "p_bias");
    }
    if req.epilogue.has_residual() {
        emit_load_global_ptr(&mut body, "%rd_res", "p_residual");
    }
    if req.accumulate {
        emit_load_global_ptr(&mut body, "%rd_acc_in", "p_acc_in");
    }
    emit_load_global_ptr(&mut body, "%rd_out", if legacy_params { "out_ptr" } else { "p_out" });
    hooks.loads(&mut body);
    if req.output_dtype.is_block_quant() {
        emit_load_global_ptr(&mut body, "%rd_os", "p_out_scales");
    }
    emit_dense_dim_loads(&mut body, legacy_params, plan.tile_m, plan.tile_k);
    if matches!(req.output_dtype, GemmOutputDType::NvFp4)
        && !spec.epilogue_scales.has_out_tensor_scale_buf
    {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_otscale".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_tscale".into()), offset: 0 } }));
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, false);
    emit_gated_rows(&mut body, is_swiglu, spec.b_parts);
    emit_step_scale_row(&mut body, spec.input_tiled_scales && spec.req.scale_mode.is_per_step());
    emit_kbytes_from_k(&mut body, req.dtype, "%r_K", "%r_kbytes");

    tile_counts(&mut body, plan);
    if dense_split_k {
        super::ring::split_partition(&mut body, "%r_kt", splits);
    }
    body.emit(Line::scalar(Alu::MulLoU32, "%r_total_tiles", [vreg_op("%r_tm"), vreg_op("%r_tn")]));
    if dense_split_k && plan.persistent {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_total_work", [vreg_op("%r_total_tiles"), imm(splits as u64)]));
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cy", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bars", [vreg_op("%r_smem"), imm(bar_off as u64)]));
    if uses_tma {
        let ebar_off = bar_off + stages * 8;
        body.emit(Line::scalar(Alu::AddU32, "%r_ebars", [vreg_op("%r_smem"), imm(ebar_off as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
        for s in 0..stages {
            let off = s * 8;
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_bars"), offset: off as i64 }, arrivals: imm(1) }));
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_ebars"), offset: off as i64 }, arrivals: imm(1) }));
        }
        body.emit(Line::Label("L_MBAR_DONE".into()));
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.emit(Line::scalar(Alu::MovB32, "%r_sfa", [ins::Operand::Imm(ins::Imm::Hex(unit_sf as u64))]));
        body.emit(Line::scalar(Alu::MovB32, "%r_sfb", [ins::Operand::Imm(ins::Imm::Hex(unit_sf as u64))]));
    }

    // Precompute warp & lane `ldmatrix` offsets once.
    body.emit(Line::scalar(Alu::ShrU32, "%r_w", [vreg_op("%r_tid"), imm(5)]));
    if uses_tma {
        // Warp-specialized `sm_120a` TMA: warps 0..3 run `ldmatrix` + `mma.sync` + epilogue;
        // warp 4 lane 0 continuously prefetches TMA stages across persistent tile boundaries.
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_prod", [vreg_op("%r_w"), imm(4)]));
        body.emit(Line::guarded("%p_prod", false, Typed::Bra { target: "L_SM120_PROD".into() }));
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_wmi", [vreg_op("%r_w"), imm(warps_n.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_wni", [vreg_op("%r_w"), imm((warps_n - 1) as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wm", [vreg_op("%r_wmi"), imm(warp_m_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wn", [vreg_op("%r_wni"), imm(warp_n_bytes as u64)]));
    super::epilogue::emit_mma_sync_lane_offsets(&mut body, atom_bytes);
    body.emit(Line::scalar(Alu::AndB32, "%r_a_lane_hi", [vreg_op("%r_lquad"), imm(1)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_a_lane_hi", [vreg_op("%r_a_lane_hi"), imm(3)]));

    let use_b_x4 = !has_step_scales
        && !is_block_scaled_in
        && b_read.is_none()
        && n_atoms >= 2
        && n_atoms.is_multiple_of(2);
    let min_ctas_per_sm = if a_read.is_none()
        && b_read.is_none()
        && facts.is_some_and(|f| {
            super::plan::ampere_2cta_per_sm(
                req,
                plan.exec_family(),
                f,
                plan.tile_m,
                plan.tile_n,
                plan.warpgroups,
                uses_tma,
                plan.stages.saturating_mul(plan.stage_stride_bytes),
            )
        })
    {
        2u32
    } else {
        1u32
    };
    let max_regs_per_thread = (65_536u32
        / min_ctas_per_sm.saturating_mul(plan.threads_per_block).max(1))
        .min(255);
    let base_live_regs = n_acc_regs.saturating_add(m_atoms.saturating_mul(4)).saturating_add(24);
    let hoist_reg_budget = max_regs_per_thread.saturating_sub(base_live_regs);
    let use_x4_loop = use_b_x4 && a_read.is_none() && m_atoms <= 4;
    if let Some(nm) = n_minor {
        if use_x4_loop {
            nm.emit_lanes_x4(&mut body, "%r_wni");
        } else {
            nm.emit_lanes(&mut body, "%r_wni");
        }
    }
    let hoist_swz_a = !uses_tma
        && use_x4_loop
        && row_bytes.is_power_of_two()
        && subtiles_per_atom == k_subtiles
        && k_sub_stride_bytes == 32
        && matches!(a_row_swz.0, StageLayout::Swizzled { .. })
        && m_atoms <= hoist_reg_budget;
    let swz_a_regs = if hoist_swz_a { m_atoms } else { 0 };
    let hoist_swz_b = !uses_tma
        && use_x4_loop
        && (n_minor.is_some()
            || (row_bytes.is_power_of_two()
                && subtiles_per_atom == k_subtiles
                && k_sub_stride_bytes == 32
                && matches!(b_row_swz.0, StageLayout::Swizzled { .. })))
        && swz_a_regs.saturating_add(n_atoms / 2) <= hoist_reg_budget;
    let swz_hoist_regs = swz_a_regs.saturating_add(if hoist_swz_b { n_atoms / 2 } else { 0 });
    if hoist_swz_a {
        for mi in 0..m_atoms {
            let reg = format!("%r_aswz{mi}");
            body.emit(Line::scalar(Alu::AddU32, &reg, [vreg_op("%r_wm"), vreg_op("%r_la")]));
            let off = mi * 16 * atom_bytes;
            if off > 0 {
                body.emit(Line::scalar(Alu::AddU32, &reg, [vreg_op(&reg), imm(off as u64)]));
            }
            emit_mma_sync_row_swizzle(&mut body, &reg, "%r_swz", false, SwizzleMode::None, a_row_swz);
        }
    }
    if hoist_swz_b {
        for p in 0..(n_atoms / 2) {
            let reg = format!("%r_bswz{p}");
            if let Some(nm) = n_minor {
                nm.emit_swz_base_x4(&mut body, p, &reg);
            } else {
                body.emit(Line::scalar(Alu::AddU32, &reg, [vreg_op("%r_wn"), vreg_op("%r_la")]));
                let off = p * 16 * atom_bytes;
                if off > 0 {
                    body.emit(Line::scalar(Alu::AddU32, &reg, [vreg_op(&reg), imm(off as u64)]));
                }
                emit_mma_sync_row_swizzle(&mut body, &reg, "%r_swz", false, SwizzleMode::None, b_row_swz);
            }
        }
    }

    let cp_vec_stride = plan.threads_per_block.saturating_mul(16);
    let b_cp_row_bytes = n_minor.map_or(row_bytes, NMinorB::row_bytes);
    let b_cp_layout = n_minor.map_or(b_row_swz.0, NMinorB::layout);
    let cp_rows_per_vec = cp_vec_stride.checked_div(row_bytes).unwrap_or(0);
    let cp_b_rows_per_vec = cp_vec_stride.checked_div(b_cp_row_bytes).unwrap_or(0);
    let cp_n_vecs_a = a_bytes.div_ceil(cp_vec_stride.max(1));
    let cp_n_vecs_b = b_bytes.div_ceil(cp_vec_stride.max(1));
    let a_cp_rem = a_bytes % cp_vec_stride.max(1);
    let b_cp_rem = b_bytes % cp_vec_stride.max(1);
    // Fold live 64-bit copy-pointer banks (`>= 4` full even vectors; quarter-fold `>= 8` B vectors)
    // via hoisted row-stride offsets (`%rd_acp_half` / `%rd_bcp_half`, shared when identical), and
    // pack in-bounds flags into `%r_cp_inmask` so Ampere stays within its 7 hardware predicates.
    let a_fold: u32 =
        if a_cp_rem == 0 && cp_n_vecs_a >= 4 && cp_n_vecs_a.is_multiple_of(2) { 2 } else { 1 };
    let b_fold: u32 = if b_cp_rem == 0 && cp_n_vecs_b >= 8 && cp_n_vecs_b.is_multiple_of(4) {
        4
    } else if b_cp_rem == 0 && cp_n_vecs_b >= 4 && cp_n_vecs_b.is_multiple_of(2) {
        2
    } else {
        1
    };
    let fold_a_ptrs = a_fold > 1;
    let fold_b_ptrs = b_fold > 1;
    let a_ptr_regs = cp_n_vecs_a / a_fold;
    let b_ptr_regs = cp_n_vecs_b / b_fold;
    let share_b_half = n_minor.is_none() && fold_a_ptrs && fold_b_ptrs && a_ptr_regs == b_ptr_regs;
    let need_b_half = fold_b_ptrs && !share_b_half;
    let use_cp_inmask = cp_n_vecs_a.saturating_add(cp_n_vecs_b) <= 32;
    let cp_hoist_regs = 3u32
        .saturating_add(u32::from(use_cp_inmask))
        .saturating_add(a_ptr_regs.saturating_add(b_ptr_regs).saturating_mul(2))
        .saturating_add(u32::from(fold_a_ptrs) * 2)
        .saturating_add(u32::from(need_b_half) * 2)
        .saturating_add(if n_minor.is_some() { 6 } else { 0 });
    let hoist_cp_async = !uses_tma
        && a_read.is_none()
        && b_read.is_none()
        && ((!spec.b_kn && n_minor.is_none()) || n_minor.is_some_and(|nm| nm.aligned))
        && !is_swiglu
        && row_bytes >= 32
        && row_bytes.is_power_of_two()
        && matches!(a_row_swz.0, StageLayout::Swizzled { .. })
        && b_cp_row_bytes >= 32
        && b_cp_row_bytes.is_power_of_two()
        && matches!(b_cp_layout, StageLayout::Swizzled { .. })
        && (n_minor.is_some() || a_row_swz == b_row_swz)
        && a_bytes > 0
        && b_bytes > 0
        && cp_vec_stride.is_multiple_of(8 * row_bytes)
        && cp_vec_stride.is_multiple_of(8 * b_cp_row_bytes)
        && a_cp_rem.is_multiple_of(row_bytes)
        && b_cp_rem.is_multiple_of(b_cp_row_bytes)
        && swz_hoist_regs.saturating_add(cp_hoist_regs) <= hoist_reg_budget;
    if hoist_cp_async {
        let StageLayout::Swizzled { row_shl, byte_mask } = a_row_swz.0 else { unreachable!() };
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_a")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_off", [vreg_op("%rd_b")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_off")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_kbytes")]));
        if n_minor.is_some() {
            body.emit(Line::scalar(Alu::ShlB32, "%r_nb_row", [vreg_op("%r_N"), imm(1)]));
            body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_nb_row")]));
        }
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_cp_fast", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_cp_lr0", [vreg_op("%r_t16"), imm(row_bytes.trailing_zeros() as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_cp_lc0", [vreg_op("%r_t16"), imm((row_bytes - 1) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_sw_cp0", [vreg_op("%r_cp_lr0"), imm(row_shl as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sw_cp0", [vreg_op("%r_sw_cp0"), imm(byte_mask as u64)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_sw_cp0", [vreg_op("%r_sw_cp0"), vreg_op("%r_t16")]));
        if fold_a_ptrs {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_acp_half", [vreg_op("%r_kbytes"), imm((a_ptr_regs * cp_rows_per_vec) as u64)]));
        }
        if n_minor.is_some() {
            let StageLayout::Swizzled { row_shl: b_shl, byte_mask: b_mask } = b_cp_layout else { unreachable!() };
            body.emit(Line::scalar(Alu::ShrU32, "%r_cp_b_lr0", [vreg_op("%r_t16"), imm(b_cp_row_bytes.trailing_zeros() as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_cp_b_lc0", [vreg_op("%r_t16"), imm((b_cp_row_bytes - 1) as u64)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sw_bcp0", [vreg_op("%r_cp_b_lr0"), imm(b_shl as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sw_bcp0", [vreg_op("%r_sw_bcp0"), imm(b_mask as u64)]));
            body.emit(Line::scalar(Alu::XorB32, "%r_sw_bcp0", [vreg_op("%r_sw_bcp0"), vreg_op("%r_t16")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_b_kstep", [vreg_op("%r_nb_row"), imm(plan.tile_k as u64)]));
            if need_b_half {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_bcp_half", [vreg_op("%r_nb_row"), imm((b_ptr_regs * cp_b_rows_per_vec) as u64)]));
            }
        } else if need_b_half {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_bcp_half", [vreg_op("%r_kbytes"), imm((b_ptr_regs * cp_rows_per_vec) as u64)]));
        }
        if a_cp_rem > 0 {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_a_last", [vreg_op("%r_t16"), imm(a_cp_rem as u64)]));
        }
        if b_cp_rem > 0 {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_b_last", [vreg_op("%r_t16"), imm(b_cp_rem as u64)]));
        }
    }

    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    let warp_out_n = if is_swiglu { warp_n / 2 } else { warp_n };
    let emit_mma_tile_init = |body: &mut ins::PtxBody| {
        if plan.persistent && dense_split_k {
            body.emit(Line::scalar(Alu::MovU32, "%r_work_idx", [vreg_op("%r_cx")]));
        } else if plan.persistent {
            body.emit(Line::scalar(Alu::MovU32, "%r_tile_idx", [vreg_op("%r_cx")]));
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_tile_idx", [vreg_op("%r_cy"), vreg_op("%r_tn"), vreg_op("%r_cx")]));
            if dense_split_k {
                body.emit(Line::scalar(Alu::MovU32, "%r_sp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
            }
        }
    };
    let emit_mma_tile_enter = |body: &mut ins::PtxBody| {
        if plan.persistent && dense_split_k {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_work_idx"), vreg_op("%r_total_work")]));
            body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_EXIT".into() }));
            body.emit(Line::scalar(Alu::DivU32, "%r_tile_idx", [vreg_op("%r_work_idx"), imm(splits as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_sp", [vreg_op("%r_work_idx"), imm(splits as u64)]));
        } else {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_tile_idx"), vreg_op("%r_total_tiles")]));
            body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_EXIT".into() }));
        }
        if dense_split_k {
            super::ring::split_interval(body, "%r_kt");
        }
        if plan.persistent {
            emit_planar_snake_coords(
                body,
                "%r_tile_idx",
                "%r_tm",
                "%r_tn",
                plan.grid_block_n,
                "%r_mt",
                "%r_nt",
            );
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_mt", [vreg_op("%r_cy")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_nt", [vreg_op("%r_cx")]));
        }
        body.emit(Line::scalar(Alu::MulLoU32, "%r_arow", [vreg_op("%r_mt"), imm(plan.tile_m as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_bcol", [vreg_op("%r_nt"), imm(out_tile_n as u64)]));
    };

    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_pstage", [imm(0)]));
    emit_mma_tile_init(&mut body);

    body.emit(Line::Label("L_TILE_LOOP".into()));
    emit_mma_tile_enter(&mut body);
    if hoist_cp_async {
        body.emit(Line::guarded("%p_cp_fast", true, Typed::Bra { target: "L_CP_INIT_DONE".into() }));
        if dense_split_k {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_kstart"), imm(row_bytes as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_cp_lc0")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_cp_lc0")]));
        }
        if use_cp_inmask {
            body.emit(Line::scalar(Alu::MovU32, "%r_cp_inmask", [imm(0)]));
        }
        for v in 0..cp_n_vecs_a {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_arow"), vreg_op("%r_cp_lr0")]));
            if v > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm((v * cp_rows_per_vec) as u64)]));
            }
            let pred = if use_cp_inmask { "%p_v".to_string() } else { format!("%p_ain{v}") };
            body.emit(Line::scalar(Alu::SetpLtU32, &pred, [vreg_op("%r_lr"), vreg_op("%r_M")]));
            if a_cp_rem > 0 && v + 1 == cp_n_vecs_a {
                body.emit(Line::scalar(Alu::AndPred, &pred, [vreg_op(&pred), vreg_op("%p_a_last")]));
            }
            if use_cp_inmask {
                body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm((1u32 << v) as u64), imm(0), vreg_op(&pred)]));
                body.emit(Line::scalar(Alu::OrB32, "%r_cp_inmask", [vreg_op("%r_cp_inmask"), vreg_op("%r_tmp")]));
            }
            if v < a_ptr_regs {
                body.emit(Line::scalar(Alu::SelpU32, "%r_lr", [vreg_op("%r_lr"), imm(0), vreg_op(&pred)]));
                body.emit(Line::scalar(Alu::MulWideU32, &format!("%rd_acp{v}"), [vreg_op("%r_lr"), vreg_op("%r_kbytes")]));
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_acp{v}"), [vreg_op(&format!("%rd_acp{v}")), vreg_op("%rd_a")]));
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_acp{v}"), [vreg_op(&format!("%rd_acp{v}")), vreg_op("%rd_ep_off")]));
            }
        }
        if n_minor.is_some() {
            body.emit(Line::scalar(Alu::ShlB32, "%r_nb_col", [vreg_op("%r_bcol"), imm(1)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_nb_col", [vreg_op("%r_nb_col"), vreg_op("%r_cp_b_lc0")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bcol_in", [vreg_op("%r_nb_col"), vreg_op("%r_nb_row")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_nb_col", [vreg_op("%r_nb_col"), imm(0), vreg_op("%p_bcol_in")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_nb_col")]));
            if dense_split_k {
                body.emit(Line::scalar(Alu::MulLoU32, "%r_nb_krow", [vreg_op("%r_kstart"), imm(plan.tile_k as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_nb_krow", [vreg_op("%r_nb_krow"), vreg_op("%r_cp_b_lr0")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_nb_krow", [vreg_op("%r_cp_b_lr0")]));
            }
            for v in 0..b_ptr_regs {
                if v == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_nb_krow")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_nb_krow"), imm((v * cp_b_rows_per_vec) as u64)]));
                }
                body.emit(Line::scalar(Alu::MulWideU32, &format!("%rd_bcp{v}"), [vreg_op("%r_lr"), vreg_op("%r_nb_row")]));
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_bcp{v}"), [vreg_op(&format!("%rd_bcp{v}")), vreg_op("%rd_b")]));
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_bcp{v}"), [vreg_op(&format!("%rd_bcp{v}")), vreg_op("%rd_ep_off")]));
            }
        } else {
            for v in 0..cp_n_vecs_b {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_bcol"), vreg_op("%r_cp_lr0")]));
                if v > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm((v * cp_rows_per_vec) as u64)]));
                }
                let pred = if use_cp_inmask { "%p_v".to_string() } else { format!("%p_bin{v}") };
                body.emit(Line::scalar(Alu::SetpLtU32, &pred, [vreg_op("%r_lr"), vreg_op("%r_N")]));
                if b_cp_rem > 0 && v + 1 == cp_n_vecs_b {
                    body.emit(Line::scalar(Alu::AndPred, &pred, [vreg_op(&pred), vreg_op("%p_b_last")]));
                }
                if use_cp_inmask {
                    body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm((1u32 << (cp_n_vecs_a + v)) as u64), imm(0), vreg_op(&pred)]));
                    body.emit(Line::scalar(Alu::OrB32, "%r_cp_inmask", [vreg_op("%r_cp_inmask"), vreg_op("%r_tmp")]));
                }
                if v < b_ptr_regs {
                    body.emit(Line::scalar(Alu::SelpU32, "%r_lr", [vreg_op("%r_lr"), imm(0), vreg_op(&pred)]));
                    body.emit(Line::scalar(Alu::MulWideU32, &format!("%rd_bcp{v}"), [vreg_op("%r_lr"), vreg_op("%r_kbytes")]));
                    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_bcp{v}"), [vreg_op(&format!("%rd_bcp{v}")), vreg_op("%rd_b")]));
                    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_bcp{v}"), [vreg_op(&format!("%rd_bcp{v}")), vreg_op("%rd_ep_off")]));
                }
            }
        }
        body.emit(Line::Label("L_CP_INIT_DONE".into()));
    }
    body.emit(Line::scalar(Alu::MadLoU32, "%r_rbase", [vreg_op("%r_wmi"), imm(warp_m as u64), vreg_op("%r_grp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_rbase", [vreg_op("%r_arow"), vreg_op("%r_rbase")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase_tile", [vreg_op("%r_wni"), imm(warp_out_n as u64), vreg_op("%r_bcol")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_cbase_tile"), vreg_op("%r_pr")]));
    for fi in 0..n_acc_regs {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }

    // Operands read through programs lie copied as stored, each its stage's region (`staging::ReadTile`), and the
    // products' fragments are made from the copies, element by element, through their programs
    // (`staging::emit_read_fragment`).
    let a_tile = a_read.map(|read| ReadTile::of(read.stored, plan.tile_k, 0));
    let b_tile = b_read.map(|read| ReadTile::of(read.stored, plan.tile_k, a_region));
    let a_row_src = TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" };
    let b_row_src = if is_swiglu {
        // A gated pair's values where they lie apart from its gates (`Stage4GemmSpec::b_parts`).
        let up = (spec.b_parts == 2).then_some("%rd_b1");
        TileRowSource::SwigluHalves { base_out_col: "%r_bcol", ldo: "%r_ldo", up, warp_n }
    } else {
        TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }
    };
    let ring_steps_opt = if uses_tma {
        None
    } else if dense_split_k {
        ordered_planes.then(|| req.k.div_ceil(plan.tile_k).div_ceil(splits))
    } else {
        hooks.packed_depth(req).map(|_| req.k.div_ceil(plan.tile_k))
    };
    let eff_ring_stages = ring_steps_opt.map_or(stages, |kt| stages.min(kt.max(1)));
    let ring_refills = ring_steps_opt.is_none_or(|kt| kt > eff_ring_stages);
    let total_cp_vecs = cp_n_vecs_a.saturating_add(cp_n_vecs_b);
    let total_x4_steps = k_subtiles.saturating_mul(n_atoms / 2);
    // Extra registers held live across the HMMA fragment loop by interleaved `cp.async`:
    // `%r_cp_da`, `%r_cp_db`, `%r_remk` (3) + optional `%r_nb_krow` (1).
    let interleave_extra_regs = 3u32.saturating_add(u32::from(n_minor.is_some()));
    let interleave_cp = hoist_cp_async
        && use_x4_loop
        && !is_block_scaled_in
        && !has_step_scales
        && !uses_tma
        && eff_ring_stages >= 3
        && ring_refills
        && total_cp_vecs > 0
        && total_x4_steps > 0
        && swz_hoist_regs
            .saturating_add(cp_hoist_regs)
            .saturating_add(interleave_extra_regs)
            <= hoist_reg_budget;
    let emit_cp_fast_setup = |body: &mut ins::PtxBody, k_step: &str, psbase: &str, da_reg: &str, db_reg: &str| {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(k_step), imm(row_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_koff"), vreg_op("%r_cp_lc0")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op("%r_kbytes")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op("%r_kbytes"), vreg_op("%r_lc")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_remk", [vreg_op("%r_remk"), imm(16)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_remk"), imm(0), vreg_op("%p_k_in")]));
        body.emit(Line::scalar(Alu::AddU32, da_reg, [vreg_op(psbase), vreg_op("%r_sw_cp0")]));
        if n_minor.is_some() {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_nb_krow", [vreg_op(k_step), imm(plan.tile_k as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_nb_krow", [vreg_op("%r_nb_krow"), vreg_op("%r_cp_b_lr0")]));
            body.emit(Line::scalar(Alu::AddU32, db_reg, [vreg_op(psbase), vreg_op("%r_sw_bcp0")]));
            body.emit(Line::scalar(Alu::AddU32, db_reg, [vreg_op(db_reg), imm(a_region as u64)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, db_reg, [vreg_op(da_reg), imm(a_region as u64)]));
        }
    };
    let b_half_reg = if share_b_half { "%rd_acp_half" } else { "%rd_bcp_half" };
    let emit_cp_fast_vec = |body: &mut ins::PtxBody, idx: u32, da_reg: &str, db_reg: &str, tag: &str| {
        if idx < cp_n_vecs_a {
            let v = idx;
            let off = v * cp_vec_stride;
            let dst = (da_reg, off);
            let partial = a_cp_rem > 0 && v + 1 == cp_n_vecs_a;
            if partial {
                body.emit(Line::guarded("%p_a_last", true, Typed::Bra { target: format!("L_CPA_SK_{tag}_{v}") }));
            }
            let base = v % a_ptr_regs;
            let q = v / a_ptr_regs;
            let src = if q == 0 {
                format!("%rd_acp{base}")
            } else {
                body.emit(Line::scalar(Alu::AddU64, "%rd_cp_src", [vreg_op(&format!("%rd_acp{base}")), vreg_op("%rd_acp_half")]));
                "%rd_cp_src".to_string()
            };
            if use_cp_inmask {
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cp_inmask"), imm((1u32 << v) as u64)]));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_remk"), imm(0), vreg_op("%p_v")]));
            } else {
                body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_remk"), imm(0), vreg_op(&format!("%p_ain{v}"))]));
            }
            cute::emit_cp_async(
                body, CopyAtom::CpAsync { bytes: 16, cache_global: true },
                dst, &src, Some("%r_tmp"),
            );
            if q + 1 == a_fold {
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_acp{base}"), [vreg_op(&format!("%rd_acp{base}")), imm(row_bytes as u64)]));
            }
            if partial {
                body.emit(Line::Label(format!("L_CPA_SK_{tag}_{v}")));
            }
        } else {
            let v = idx - cp_n_vecs_a;
            let off = v * cp_vec_stride;
            let dst = (db_reg, off);
            let partial = b_cp_rem > 0 && v + 1 == cp_n_vecs_b;
            if partial {
                body.emit(Line::guarded("%p_b_last", true, Typed::Bra { target: format!("L_CPB_SK_{tag}_{v}") }));
            }
            let base = v % b_ptr_regs;
            let q = v / b_ptr_regs;
            let src = match q {
                0 => format!("%rd_bcp{base}"),
                1 => {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_cp_src", [vreg_op(&format!("%rd_bcp{base}")), vreg_op(b_half_reg)]));
                    "%rd_cp_src".to_string()
                }
                2 => {
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_cp_src", [vreg_op(b_half_reg), imm(1)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_cp_src", [vreg_op(&format!("%rd_bcp{base}")), vreg_op("%rd_cp_src")]));
                    "%rd_cp_src".to_string()
                }
                3 => {
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_cp_src", [vreg_op(b_half_reg), imm(1)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_cp_src", [vreg_op("%rd_cp_src"), vreg_op(b_half_reg)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_cp_src", [vreg_op(&format!("%rd_bcp{base}")), vreg_op("%rd_cp_src")]));
                    "%rd_cp_src".to_string()
                }
                _ => unreachable!("b_fold <= 4"),
            };
            if n_minor.is_some() {
                if v == 0 {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_nb_krow"), vreg_op("%r_K")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_nb_krow"), imm((v * cp_b_rows_per_vec) as u64)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lr"), vreg_op("%r_K")]));
                }
                body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_bcol_in")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(16), imm(0), vreg_op("%p_k_in")]));
                cute::emit_cp_async(
                    body, CopyAtom::CpAsync { bytes: 16, cache_global: true },
                    dst, &src, Some("%r_tmp"),
                );
                if q + 1 == b_fold {
                    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_bcp{base}"), [vreg_op(&format!("%rd_bcp{base}")), vreg_op("%rd_b_kstep")]));
                }
            } else {
                if use_cp_inmask {
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cp_inmask"), imm((1u32 << (cp_n_vecs_a + v)) as u64)]));
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
                    body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_remk"), imm(0), vreg_op("%p_v")]));
                } else {
                    body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_remk"), imm(0), vreg_op(&format!("%p_bin{v}"))]));
                }
                cute::emit_cp_async(
                    body, CopyAtom::CpAsync { bytes: 16, cache_global: true },
                    dst, &src, Some("%r_tmp"),
                );
                if q + 1 == b_fold {
                    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_bcp{base}"), [vreg_op(&format!("%rd_bcp{base}")), imm(row_bytes as u64)]));
                }
            }
            if partial {
                body.emit(Line::Label(format!("L_CPB_SK_{tag}_{v}")));
            }
        }
    };
    let emit_cp_slow_stage = |body: &mut ins::PtxBody, k_step: &str, psbase: &str, itag: &str| {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(k_step), imm(row_bytes as u64)]));
        crate::codegen::gemm::epilogue::emit_stage_rows(
            body, req.dtype, (plan.tile_m, plan.tile_k), plan.threads_per_block,
            (psbase, 0), "%rd_a", ("%r_kbytes", "%r_koff"), a_row_src, a_row_swz.0,
            crate::codegen::gemm::epilogue::Copies::Elements, &format!("MA_{itag}"),
        );
        if let Some(nm) = n_minor {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(k_step), imm(plan.tile_k as u64)]));
            nm.emit_copy(
                body, req.dtype, plan.tile_k, plan.threads_per_block, (psbase, a_region), "%rd_b",
                ("%r_N", "%r_bcol"), ("%r_K", "%r_kcoord"), &format!("MB_{itag}"),
            );
        } else {
            crate::codegen::gemm::epilogue::emit_stage_rows(
                body, req.dtype, (plan.tile_n, plan.tile_k), plan.threads_per_block,
                (psbase, a_region), "%rd_b", ("%r_kbytes", "%r_koff"), b_row_src, b_row_swz.0,
                crate::codegen::gemm::epilogue::Copies::Elements, &format!("MB_{itag}"),
            );
        }
    };
    let emit_cp_hoisted_stage = |body: &mut ins::PtxBody, k_step: &str, psbase: &str, da_reg: &str, itag: &str| {
        body.emit(Line::guarded("%p_cp_fast", true, Typed::Bra { target: format!("L_CP_SLOW_{itag}") }));
        emit_cp_fast_setup(body, k_step, psbase, da_reg, "%r_cp_db");
        for v in 0..total_cp_vecs {
            emit_cp_fast_vec(body, v, da_reg, "%r_cp_db", itag);
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_CP_DONE_{itag}") }));
        body.emit(Line::Label(format!("L_CP_SLOW_{itag}")));
        emit_cp_slow_stage(body, k_step, psbase, itag);
        body.emit(Line::Label(format!("L_CP_DONE_{itag}")));
    };
    fn resolve_k_step<'a>(body: &mut ins::PtxBody, pk: &'a str, split: bool) -> &'a str {
        if split {
            body.emit(Line::scalar(Alu::AddU32, "%r_kabs", [vreg_op("%r_kstart"), vreg_op(pk)]));
            "%r_kabs"
        } else {
            pk
        }
    }
    let emit_compute_stage = |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
        // 2×2 warp-grid `ldmatrix` + `mma.sync.aligned.m16n8` (with optional `StepScales1x128` 4-reg
        // partial promotion or SM120 block-scaled `mxf4nvf4` / `mxf4` / `mxf8f6f4` scale loads).
        let emit_load_b_smem = |body: &mut ins::PtxBody, ni: u32, sub_off: u32, b_blk_off: u32, fb: [&str; 2]| {
            let b_in_atom = ni * 8 * atom_bytes + sub_off;
            crate::codegen::gemm::epilogue::emit_mma_sync_load_b_x2(
                body, sbase, "%r_swz", (uses_tma, swizzle, b_row_swz), (b_in_atom, a_region + b_blk_off), fb,
            );
        };
        let k_step = if dense_split_k
            && (a_read.is_some() || b_read.is_some() || has_step_scales || is_block_scaled_in)
        {
            body.emit(Line::scalar(Alu::AddU32, "%r_kabs", [vreg_op("%r_kstart"), vreg_op(kidx)]));
            "%r_kabs"
        } else {
            kidx
        };
        if a_read.is_some() || b_read.is_some() {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(k_step), imm(plan.tile_k as u64)]));
        }
        if has_step_scales {
                let hoist_tiled_b_scale =
                    spec.input_tiled_scales && !is_swiglu && 128u32.is_multiple_of(plan.tile_n);
                if hoist_tiled_b_scale {
                    body.emit(Line::scalar(Alu::MovF32, "%f_cs0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_cbase"), vreg_op("%r_N")]));
                    body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: "L_MC_HOIST_DONE".into() }));
                    let col = emit_step_scale_column(body, "%r_cbase", true);
                    let row = step_scale_row(true);
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(kidx), vreg_op(row)]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(&col)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_cs0".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                    body.emit(Line::Label("L_MC_HOIST_DONE".into()));
                }
                for mi in 0..m_atoms {
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
                    for (rreg, sreg, lbl) in [
                        ("%r_gr0", "%f_rs0", format!("L_MR0_{mi}")),
                        ("%r_gr1", "%f_rs1", format!("L_MR1_{mi}")),
                    ] {
                        body.emit(Line::scalar(Alu::MovF32, sreg, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op(rreg), vreg_op("%r_M")]));
                        body.emit(Line::guarded("%p_r0_ok", true, Typed::Bra { target: lbl.to_string() }));
                        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(kidx), vreg_op("%r_M")]));
                        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(rreg)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfa"), vreg_op("%rd_ep_off")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![sreg.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                        body.emit(Line::Label(lbl.to_string()));
                    }
                    if hoist_tiled_b_scale {
                        body.emit(Line::scalar(Alu::MulF32, "%f_rs0", [vreg_op("%f_rs0"), vreg_op("%f_cs0")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_rs1", [vreg_op("%f_rs1"), vreg_op("%f_cs0")]));
                    }
                    for ni in 0..n_atoms {
                        body.emit(Line::scalar(Alu::MovF32, "%f_p0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::MovF32, "%f_p1", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::MovF32, "%f_p2", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        body.emit(Line::scalar(Alu::MovF32, "%f_p3", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                        for ks in 0..k_subtiles {
                            let atom = ks / subtiles_per_atom;
                            let inner = ks % subtiles_per_atom;
                            let sub_off = inner * k_sub_stride_bytes;
                            let a_blk_off = atom * a_swz_atom_bytes;
                            let b_blk_off = atom * b_swz_atom_bytes;
                            let a_in_atom = mi * 16 * atom_bytes + sub_off;
                            body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_wm"), vreg_op("%r_la")]));
                            if a_in_atom > 0 {
                                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_in_atom as u64)]));
                            }
                            emit_mma_sync_row_swizzle(body, "%r_aaddr", "%r_swz", uses_tma, swizzle, a_row_swz);
                            if a_blk_off > 0 {
                                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_blk_off as u64)]));
                            }
                            body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), vreg_op(sbase)]));
                            cute::emit_ldmatrix(
                                body,
                                CopyAtom::LdMatrix { matrices: 4, transpose: false },
                                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3"],
                                "%r_aaddr",
                            );
                            emit_load_b_smem(body, ni, sub_off, b_blk_off, ["%r_fb0", "%r_fb1"]);
                            emit_mma_sync_quad(body, req.dtype, "%f_p", 0, 0, ["%r_fb0", "%r_fb1"], false);
                        }
                        let fbase = (mi * n_atoms + ni) * 4;
                        if hoist_tiled_b_scale {
                            body.emit(Line::scalar(Alu::FmaF32, &format!("%f{fbase}"), [vreg_op("%f_p0"), vreg_op("%f_rs0"), vreg_op(&format!("%f{fbase}"))]));
                            body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fbase + 1), [vreg_op("%f_p1"), vreg_op("%f_rs0"), vreg_op(&format!("%f{}", fbase + 1))]));
                            body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fbase + 2), [vreg_op("%f_p2"), vreg_op("%f_rs1"), vreg_op(&format!("%f{}", fbase + 2))]));
                            body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fbase + 3), [vreg_op("%f_p3"), vreg_op("%f_rs1"), vreg_op(&format!("%f{}", fbase + 3))]));
                            continue;
                        }
                        let half_atoms = n_atoms / 2;
                        let (ni_eff, is_up_a) = if is_swiglu && ni >= half_atoms {
                            (ni - half_atoms, true)
                        } else {
                            (ni, false)
                        };
                        for (coff, sreg, lbl) in [
                            (ni_eff * 8, "%f_cs0", format!("L_MC0_{mi}_{ni}")),
                            (ni_eff * 8 + 1, "%f_cs1", format!("L_MC1_{mi}_{ni}")),
                        ] {
                            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm(coff as u64)]));
                            if is_up_a {
                                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                            }
                            body.emit(Line::scalar(Alu::MovF32, sreg, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_N")]));
                            body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: lbl.to_string() }));
                            let col = emit_step_scale_column(body, "%r_gcol", spec.input_tiled_scales);
                            let row = step_scale_row(spec.input_tiled_scales);
                            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(kidx), vreg_op(row)]));
                            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(&col)]));
                            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
                            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
                            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![sreg.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                            body.emit(Line::Label(lbl.to_string()));
                        }
                        // Exact `scaled_partial` order: `(partial * row_scale) * col_scale`.
                        body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op("%f_p0"), vreg_op("%f_rs0")]));
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f{fbase}"), [vreg_op("%f_ep_tmp"), vreg_op("%f_cs0"), vreg_op(&format!("%f{fbase}"))]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op("%f_p1"), vreg_op("%f_rs0")]));
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fbase + 1), [vreg_op("%f_ep_tmp"), vreg_op("%f_cs1"), vreg_op(&format!("%f{}", fbase + 1))]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op("%f_p2"), vreg_op("%f_rs1")]));
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fbase + 2), [vreg_op("%f_ep_tmp"), vreg_op("%f_cs0"), vreg_op(&format!("%f{}", fbase + 2))]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op("%f_p3"), vreg_op("%f_rs1")]));
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fbase + 3), [vreg_op("%f_ep_tmp"), vreg_op("%f_cs1"), vreg_op(&format!("%f{}", fbase + 3))]));
                    }
                }
            } else {
                let (blk_shift, blk_size, scale_vec, unit_byte) = if matches!(req.dtype, MmaDType::NvFp4) {
                    (4u32, 16u32, 4u32, 0x38u8)
                } else if matches!(req.dtype, MmaDType::MxFp4) {
                    (5u32, 32u32, 2u32, 0x7Fu8)
                } else {
                    (5u32, 32u32, 1u32, 0x7Fu8)
                };
                let fast_u32_scales = true;
                if is_block_scaled_in {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(blk_shift as u64)]));
                }
                let m_blk = m_atoms.min(4);
                let dbl_b = !is_block_scaled_in && b_read.is_none() && n_atoms >= 2;
                let dbl_a = dbl_b && a_read.is_none() && m_atoms <= 2 && k_subtiles >= 2;
                let emit_load_a_plain = |body: &mut ins::PtxBody, ks: u32, mi: u32, slot: u32| {
                    if hoist_swz_a {
                        let fa = crate::codegen::gemm::epilogue::reg_quad("%r_fa", slot * 4);
                        let refs = [fa[0].as_str(), fa[1].as_str(), fa[2].as_str(), fa[3].as_str()];
                        crate::codegen::gemm::epilogue::emit_mma_sync_load_hoisted_x4(
                            body, req.dtype, "%r_aaddr", &format!("%r_aswz{mi}"), sbase, ks * k_sub_stride_bytes, &refs,
                        );
                    } else {
                        let a_in_atom = mi * 16 * atom_bytes + (ks % subtiles_per_atom) * k_sub_stride_bytes;
                        let a_blk_off = (ks / subtiles_per_atom) * a_swz_atom_bytes;
                        crate::codegen::gemm::epilogue::emit_mma_sync_load_a_x4(
                            body, req.dtype, sbase, "%r_swz", (uses_tma, swizzle, a_row_swz), (a_in_atom, a_blk_off), slot,
                        );
                    }
                };
                let emit_load_b_plain = |body: &mut ins::PtxBody, ks: u32, ni: u32, fb: [&str; 2]| {
                    let atom = ks / subtiles_per_atom;
                    let inner = ks % subtiles_per_atom;
                    let sub_off = inner * k_sub_stride_bytes;
                    let b_blk_off = atom * b_swz_atom_bytes;
                    if let Some(n_minor) = n_minor {
                        n_minor.emit_fragment(body, (sbase, a_region), (ks, ni), fb);
                    } else {
                        emit_load_b_smem(body, ni, sub_off, b_blk_off, fb);
                    }
                    if req.dtype == MmaDType::Tf32 {
                        crate::codegen::cute::mma::emit_tf32_nearest(body, &fb);
                    }
                };
                if use_x4_loop {
                    if hoist_swz_b {
                        body.emit(Line::scalar(Alu::AddU32, "%r_sb_b", [vreg_op(sbase), imm(a_region as u64)]));
                    }
                    let emit_load_b_x4 = |body: &mut ins::PtxBody, ks: u32, p: u32, fb: [&str; 4]| {
                        if let Some(nm) = n_minor {
                            if hoist_swz_b {
                                nm.emit_load_hoisted_x4(body, "%r_baddr", &format!("%r_bswz{p}"), "%r_sb_b", ks, fb);
                            } else {
                                nm.emit_fragment_x4(body, (sbase, a_region), (ks, p), fb);
                            }
                        } else if hoist_swz_b {
                            crate::codegen::gemm::epilogue::emit_mma_sync_load_hoisted_x4(
                                body, req.dtype, "%r_baddr", &format!("%r_bswz{p}"), "%r_sb_b", ks * k_sub_stride_bytes, &fb,
                            );
                        } else {
                            let atom = ks / subtiles_per_atom;
                            let inner = ks % subtiles_per_atom;
                            let b_in_atom = p * 16 * atom_bytes + inner * k_sub_stride_bytes;
                            let b_blk_off = a_region + atom * b_swz_atom_bytes;
                            crate::codegen::gemm::epilogue::emit_mma_sync_load_b_x4(
                                body, req.dtype, sbase, "%r_swz", (uses_tma, swizzle, b_row_swz), (b_in_atom, b_blk_off), fb,
                            );
                        }
                    };
                    crate::codegen::gemm::epilogue::emit_mma_sync_dbl_k_subtiles_x4_with_step(
                        body,
                        req.dtype,
                        (m_atoms, n_atoms, k_subtiles, dbl_a),
                        emit_load_a_plain,
                        emit_load_b_x4,
                        |body, step| {
                            if !interleave_cp {
                                return;
                            }
                            for v in 0..total_cp_vecs {
                                if (v * total_x4_steps) / total_cp_vecs == step {
                                    body.emit(Line::guarded("%p_cp_int", true, Typed::Bra { target: format!("L_CPI_SK_{v}") }));
                                    emit_cp_fast_vec(body, v, "%r_cp_da", "%r_cp_db", "INT");
                                    body.emit(Line::Label(format!("L_CPI_SK_{v}")));
                                }
                            }
                        },
                    );
                } else if dbl_a {
                    crate::codegen::gemm::epilogue::emit_mma_sync_dbl_k_subtiles(
                        body,
                        req.dtype,
                        (m_atoms, n_atoms, k_subtiles),
                        emit_load_a_plain,
                        emit_load_b_plain,
                    );
                } else {
                for ks in 0..k_subtiles {
                    let atom = ks / subtiles_per_atom;
                    let inner = ks % subtiles_per_atom;
                    let sub_off = inner * k_sub_stride_bytes;
                    let b_blk_off = atom * b_swz_atom_bytes;
                    if is_block_scaled_in {
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_kblk", [vreg_op(k_step), imm((plan.tile_k / blk_size) as u64)]));
                        if ks > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_kblk", [vreg_op("%r_kblk"), imm((ks * scale_vec) as u64)]));
                        }
                    }
                    // Preload up to 4 A fragments once per `ks`, then reuse each loaded B fragment
                    // (and SM120a SFB scale) across all preloaded M-atoms (`m_blk`× fewer B loads).
                    let mut mi0 = 0u32;
                    while mi0 < m_atoms {
                        let mi1 = (mi0 + m_blk).min(m_atoms);
                        for mi in mi0..mi1 {
                            let slot = mi - mi0;
                        let fa_regs = crate::codegen::gemm::epilogue::reg_quad("%r_fa", slot * 4);
                            let sfa_reg = format!("%r_sfab{slot}");
                            if is_block_scaled_in {
                                // PTX §9.7.16.3 Figure 46 (`threadA = 0`): quad `r % 8`, pos `r / 8` (`0` -> rows 0..7, `1` -> rows 8..15).
                                body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
                                body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_a_lane_hi")]));
                                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_M")]));
                                emit_load_block_scale_word(
                                    body,
                                    "%rd_sfa",
                                    "%r_gr0",
                                    "%p_r0_ok",
                                    "%r_kblk",
                                    "%r_kblks",
                                    None,
                                    scale_vec,
                                    fast_u32_scales,
                                    spec.input_tiled_scales,
                                    unit_byte,
                                    &sfa_reg,
                                    &format!("sa_{ks}_{mi}"),
                                );
                            }
                            if let (Some(read), Some(tile)) = (a_read, a_tile) {
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_fr_first", [vreg_op("%r_wmi"), imm(warp_m as u64), imm((mi * 16) as u64)]));
                                let refs = [
                                    fa_regs[0].as_str(),
                                    fa_regs[1].as_str(),
                                    fa_regs[2].as_str(),
                                    fa_regs[3].as_str(),
                                ];
                                emit_read_fragment(
                                    body, read, tile, req.dtype, Fragment::A, (sbase, "%r_fr_first"), ks * mk,
                                    ("%r_K", "%r_kcoord"), a_row_src, &refs,
                                );
                                if req.dtype == MmaDType::Tf32 {
                                    crate::codegen::cute::mma::emit_tf32_nearest(body, &refs);
                                }
                            } else {
                                emit_load_a_plain(body, ks, mi, slot);
                            }
                        }
                        if dbl_b {
                            emit_load_b_plain(body, ks, 0, crate::codegen::gemm::epilogue::mma_sync_fb_pair(0));
                        }
                        for ni in 0..n_atoms {
                            let cur_fb = if dbl_b {
                                crate::codegen::gemm::epilogue::mma_sync_fb_pair(ni)
                            } else {
                                ["%r_fb0", "%r_fb1"]
                            };
                            if dbl_b {
                                if ni + 1 < n_atoms {
                                    emit_load_b_plain(
                                        body,
                                        ks,
                                        ni + 1,
                                        crate::codegen::gemm::epilogue::mma_sync_fb_pair(ni + 1),
                                    );
                                }
                            } else {
                                if is_block_scaled_in {
                                    // PTX §9.7.16.3 Figure 47 (`threadB = 0`): lane `4 * n` (quad `n`).
                                    super::epilogue::scale_column(body, ni, n_atoms, is_swiglu);
                                    emit_load_block_scale_word(
                                        body,
                                        "%rd_sfb",
                                        "%r_gcol",
                                        "%p_col_ok",
                                        "%r_kblk",
                                        "%r_kblks",
                                        None,
                                        scale_vec,
                                        fast_u32_scales,
                                        spec.input_tiled_scales,
                                        unit_byte,
                                        "%r_sfb",
                                        &format!("sb_{ks}_{mi0}_{ni}"),
                                    );
                                }
                                if let Some(n_minor) = n_minor {
                                    n_minor.emit_fragment(body, (sbase, a_region), (ks, ni), cur_fb);
                                } else if let (Some(read), Some(tile)) = (b_read, b_tile) {
                                    body.emit(Line::scalar(Alu::MadLoU32, "%r_fr_first", [vreg_op("%r_wni"), imm(warp_n as u64), imm((ni * 8) as u64)]));
                                    emit_read_fragment(
                                        body, read, tile, req.dtype, Fragment::B, (sbase, "%r_fr_first"), ks * mk,
                                        ("%r_K", "%r_kcoord"), b_row_src, &cur_fb,
                                    );
                                } else {
                                    emit_load_b_smem(body, ni, sub_off, b_blk_off, cur_fb);
                                }
                                if req.dtype == MmaDType::Tf32 {
                                    crate::codegen::cute::mma::emit_tf32_nearest(body, &cur_fb);
                                }
                            }
                            for mi in mi0..mi1 {
                                emit_mma_sync_quad(
                                    body, req.dtype, "%f", (mi * n_atoms + ni) * 4, mi - mi0, cur_fb, is_block_scaled_in,
                                );
                            }
                        }
                        mi0 = mi1;
                    }
                }
                }
            }
    };

    // `sm_120a`'s ring: warp 4's TMA producer beside the multiplying warpgroup.
    let ws_ring = WsRing::acquiring(stages, stage_stride, "%r_bars", "%r_ebars");
    if uses_tma {
        rings.push(ws_ring.consume(&mut body, true, emit_compute_stage));
    } else if interleave_cp {
        rings.push(Ring::Pipelined(emit_pipelined_mma_sync_k_loop_interleaved(
            &mut body,
            eff_ring_stages,
            stage_stride,
            "%r_kt",
            "DM",
            |body, pk, psbase, itag| {
                let k_step = resolve_k_step(body, pk, dense_split_k);
                emit_cp_hoisted_stage(body, k_step, psbase, "%r_cp_da", itag);
            },
            |body, pk, psbase, itag| {
                let k_step = resolve_k_step(body, pk, dense_split_k);
                body.emit(Line::scalar(Alu::AndPred, "%p_cp_int", [vreg_op("%p_pref"), vreg_op("%p_cp_fast")]));
                body.emit(Line::guarded("%p_pref", true, Typed::Bra { target: format!("L_CP_PREP_DONE_{itag}") }));
                body.emit(Line::guarded("%p_cp_fast", true, Typed::Bra { target: format!("L_CP_SLOW_{itag}") }));
                emit_cp_fast_setup(body, k_step, psbase, "%r_cp_da", "%r_cp_db");
                body.emit(Line::instruction(Typed::Bra { target: format!("L_CP_PREP_DONE_{itag}") }));
                body.emit(Line::Label(format!("L_CP_SLOW_{itag}")));
                emit_cp_slow_stage(body, k_step, psbase, itag);
                body.emit(Line::Label(format!("L_CP_PREP_DONE_{itag}")));
            },
            emit_compute_stage,
        )));
    } else {
        rings.push(Ring::Pipelined(emit_pipelined_mma_sync_k_loop(
            &mut body,
            stages,
            stage_stride,
            ("%r_kt", ring_steps_opt),
            "DM",
            |body, pk, psbase, _pbar, itag| {
                let k_step = resolve_k_step(body, pk, dense_split_k);
                // Dual-path aligned 16B `cp.async.cg` / naturally aligned scalar fallback (arbitrary K!).
                if hoist_cp_async {
                    emit_cp_hoisted_stage(body, k_step, psbase, "%r_dst", itag);
                    return;
                }
                body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(k_step), imm(row_bytes as u64)]));
                // An operand read through its program is copied as stored (`staging::emit_issue_read_tile`).
                if let (Some(read), Some(tile)) = (a_read, a_tile) {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(k_step), imm(plan.tile_k as u64)]));
                    emit_issue_read_tile(
                        body, read.stored, tile, plan.tile_m, plan.threads_per_block, psbase,
                        "%rd_a", ("%r_K", "%r_kcoord"), a_row_src, &format!("MA_{itag}"),
                    );
                } else {
                    emit_stage_rowmajor_tile_to_smem(
                        body,
                        req.dtype,
                        plan.tile_m,
                        plan.tile_k,
                        plan.threads_per_block,
                        psbase,
                        0,
                        "%rd_a",
                        "%r_kbytes",
                        "%r_koff",
                        a_row_src,
                        a_row_swz.0,
                        &format!("MA_{itag}"),
                    );
                }
                if let Some(n_minor) = n_minor {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(k_step), imm(plan.tile_k as u64)]));
                    n_minor.emit_copy(
                        body, req.dtype, plan.tile_k, plan.threads_per_block, (psbase, a_region), "%rd_b",
                        ("%r_N", "%r_bcol"), ("%r_K", "%r_kcoord"), &format!("MB_{itag}"),
                    );
                } else if spec.b_kn {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(k_step), imm(plan.tile_k as u64)]));
                    emit_stage_kn_b_tile_to_smem(
                        body,
                        req.dtype,
                        plan.tile_n,
                        plan.tile_k,
                        plan.threads_per_block,
                        psbase,
                        a_region,
                        "%rd_b",
                        b_rows(spec.b_parts),
                        "%r_K",
                        "%r_kcoord",
                        b_row_src,
                        false,
                        &format!("MB_{itag}"),
                    );
                } else if let (Some(read), Some(tile)) = (b_read, b_tile) {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(k_step), imm(plan.tile_k as u64)]));
                    emit_issue_read_tile(
                        body, read.stored, tile, plan.tile_n, plan.threads_per_block, psbase,
                        "%rd_b", ("%r_K", "%r_kcoord"), b_row_src, &format!("MB_{itag}"),
                    );
                } else {
                    emit_stage_rowmajor_tile_to_smem(
                        body,
                        req.dtype,
                        plan.tile_n,
                        plan.tile_k,
                        plan.threads_per_block,
                        psbase,
                        a_region,
                        "%rd_b",
                        "%r_kbytes",
                        "%r_koff",
                        b_row_src,
                        b_row_swz.0,
                        &format!("MB_{itag}"),
                    );
                }
            },
            emit_compute_stage,
        )));
    }

    // Bounds-checked fused epilogue for `mma.sync.m16n8`.
    body.emit(Line::Label("L_EPILOGUE".into()));
    if atomic_split {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_kdone", [vreg_op("%r_kt"), imm(0)]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_NEXT_TILE".into() }));
    }
    if ordered_planes {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_off", [vreg_op("%r_M"), vreg_op("%r_ldo")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op("%r_sp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_out_off", [vreg_op("%rd_out_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_plane_out", [vreg_op("%rd_out"), vreg_op("%rd_out_off")]));
    }
    let ep_out_ptr = if ordered_planes { "%rd_plane_out" } else { "%rd_out" };
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let out_tscale = matches!(req.output_dtype, GemmOutputDType::NvFp4).then_some("%f_otscale");
    let eff_atoms = if is_swiglu { n_atoms / 2 } else { n_atoms };
    let plain_pair = !is_swiglu
        && hooked.is_none()
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && !spec.epilogue_scales.has_input_scales()
        && matches!(
            req.output_dtype,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32
        );
    let ep_elem_bytes = req.output_dtype.element_bytes();
    let ep_row_bytes = warp_out_n * ep_elem_bytes;
    let ep_row_stride = ep_row_bytes + 16;
    let ep_warp_slice = 16 * ep_row_stride;
    let smem_v4_ep = !uses_tma
        && !req.accumulate
        && !atomic_split
        && plain_pair
        && ep_row_bytes >= 16
        && ep_row_bytes.is_multiple_of(16)
        && mma_sync_smem_v4_ep_n_aligned(ordered_planes, req)
        && (ep_row_bytes / 16) <= 32
        && (warps_m * warps_n).saturating_mul(ep_warp_slice) <= plan.smem_bytes;
    let smem_split_chunk = (!legacy_params)
        .then(|| {
            crate::codegen::gemm::epilogue::mma_sync_smem_atomic_reduce_chunk(
                req,
                plan,
                hooked.is_some(),
                spec.epilogue_scales.has_input_scales(),
                ordered_planes,
            )
        })
        .flatten();
    if smem_v4_ep {
        // Warp-uniform alignment & full-column bounds guard for 16 B `st.global.v4.b32` SMEM staging.
        let eb_shift = ep_elem_bytes.trailing_zeros();
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_k_in", [vreg_op("%r_cbase_tile"), vreg_op("%r_ldo")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_ldo"), vreg_op("%r_cbase_tile")]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_tmp"), imm(warp_out_n as u64)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_v")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_ldo"), imm(eb_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_v")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_cbase_tile"), imm(eb_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_v")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op(ep_out_ptr)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_v")]));
    }
    if let Some(ep_chunk_n) = smem_split_chunk {
        crate::codegen::gemm::epilogue::emit_mma_sync_smem_atomic_reduce_f32(
            &mut body,
            (warp_m, warp_out_n, m_atoms, n_atoms, ep_chunk_n),
            ("%r_arow", "%r_bcol", "%r_M", "%r_ldo"),
            ("%r_st0", "%r_st1", "%r_st2"),
            "DSR",
            |body, val, row, col, _tag| {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_off", [vreg_op(row), vreg_op("%r_ldo")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op(col)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
                body.emit(Line::scalar(Alu::ShlB64, "%rd_out_off", [vreg_op("%rd_out_off"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_out_ptr", [vreg_op("%rd_out"), vreg_op("%rd_out_off")]));
                body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_out_ptr".into(), src: vec![vreg_op(val)] }));
            },
        );
    } else {
    for mi in 0..m_atoms {
        body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_M")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_M")]));
        if is_swiglu {
            emit_fragment_gated_prepass(
                &mut body,
                (req, spec.epilogue_scales, spec.round_pre_act, hooked.is_none()),
                (mi * n_atoms, eff_atoms),
                "%r_cbase",
                b_col_ptr,
                &format!("L_MSWSC_{mi}"),
            );
        }
        if req.output_dtype.is_block_quant() {
            emit_fragment_block_quant_epilogue(
                &mut body,
                (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                (mi * n_atoms, eff_atoms),
                "%r_cbase_tile",
                (bias_ptr, res_ptr, b_col_ptr, out_tscale),
                &format!("mq_{mi}"),
            );
            continue;
        }
        if plain_pair && !atomic_split {
            let regs = crate::codegen::gemm::epilogue::PairRegs {
                tmp_u32: "%r_tmp",
                pred_align: "%p_v",
                packed_b32: "%b_qpair",
                off_u64: "%rd_out_off",
                ptr_u64: "%rd_out_ptr",
            };
            if smem_v4_ep {
                let eb_shift = ep_elem_bytes.trailing_zeros();
                let vecs = ep_row_bytes / 16;
                let rows_per_pass = 32 / vecs;
                let active_lanes = rows_per_pass * vecs;
                let passes = 16u32.div_ceil(rows_per_pass);
                body.emit(Line::guarded("%p_k_in", true, Typed::Bra { target: format!("L_EPV4_FALL_{mi}") }));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_dst", [vreg_op("%r_w"), imm(ep_warp_slice as u64), vreg_op("%r_smem")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_grp"), imm(ep_row_stride as u64), vreg_op("%r_dst")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_pr"), imm(eb_shift as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), vreg_op("%r_tmp")]));
                for ni in 0..eff_atoms {
                    let fb = (mi * n_atoms + ni) * 4;
                    let col_off = ni * 8 * ep_elem_bytes;
                    let hi_off = 8 * ep_row_stride + col_off;
                    if matches!(req.output_dtype, GemmOutputDType::F32) {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f{fb}")), vreg_op(&format!("%f{}", fb + 1))], addr: ins::Addr { base: vreg_op("%r_off"), offset: (col_off) as i64 } }));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f{}", fb + 2)), vreg_op(&format!("%f{}", fb + 3))], addr: ins::Addr { base: vreg_op("%r_off"), offset: (hi_off) as i64 } }));
                    } else {
                        let cvt = Alu::pack_16x2(req.output_dtype == GemmOutputDType::Bf16);
                        body.emit(Line::scalar(cvt, "%b_qpair", [vreg_op(&format!("%f{}", fb + 1)), vreg_op(&format!("%f{fb}"))]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%b_qpair")], addr: ins::Addr { base: vreg_op("%r_off"), offset: (col_off) as i64 } }));
                        body.emit(Line::scalar(cvt, "%b_qpair", [vreg_op(&format!("%f{}", fb + 3)), vreg_op(&format!("%f{}", fb + 2))]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%b_qpair")], addr: ins::Addr { base: vreg_op("%r_off"), offset: (hi_off) as i64 } }));
                    }
                }
                body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                if vecs.is_power_of_two() {
                    let v_shift = vecs.trailing_zeros();
                    body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_ln"), imm(v_shift as u64)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_ln"), imm((vecs - 1) as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_ln"), imm(vecs as u64)]));
                    body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_ln"), imm(vecs as u64)]));
                }
                body.emit(Line::scalar(Alu::ShlB32, "%r_st0", [vreg_op("%r_lc"), imm(4)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_st1", [vreg_op("%r_wmi"), imm(warp_m as u64), vreg_op("%r_arow")]));
                if mi > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_st1", [vreg_op("%r_st1"), imm((mi * 16) as u64)]));
                }
                for p in 0..passes {
                    if p == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [vreg_op("%r_lr")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_lr"), imm((p * rows_per_pass) as u64)]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_st1"), vreg_op("%r_tmp")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_store", [vreg_op("%r_gcol"), vreg_op("%r_M")]));
                    if active_lanes < 32 {
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_lr"), imm(rows_per_pass as u64)]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op("%p_store"), vreg_op("%p_v")]));
                    }
                    if p + 1 == passes && passes * rows_per_pass > 16 {
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tmp"), imm(16)]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op("%p_store"), vreg_op("%p_v")]));
                    }
                    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_EPV4_SK_{mi}_{p}") }));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_tmp"), imm(ep_row_stride as u64), vreg_op("%r_dst")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), vreg_op("%r_st0")]));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_off", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op("%r_cbase_tile")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_out_off", [vreg_op("%rd_out_off"), imm(eb_shift as u64)]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op("%r_st0")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_out_ptr", [vreg_op(ep_out_ptr), vreg_op("%rd_out_off")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_fb0".into(), "%r_fb1".into(), "%r_fb2".into(), "%r_fb3".into()], addr: ins::Addr::from("%r_off") }));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_fb0"), vreg_op("%r_fb1"), vreg_op("%r_fb2"), vreg_op("%r_fb3")], addr: ins::Addr::from("%rd_out_ptr") }));
                    body.emit(Line::Label(format!("L_EPV4_SK_{mi}_{p}")));
                }
                body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_EPV4_DONE_{mi}") }));
                body.emit(Line::Label(format!("L_EPV4_FALL_{mi}")));
            }
            for ni in 0..eff_atoms {
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm((ni * 8) as u64)]));
                crate::codegen::gemm::epilogue::emit_plain_pair_acc_store_rows(
                    &mut body, (mi * n_atoms + ni) * 4, req.output_dtype, ep_out_ptr, acc_in_ptr,
                    "%r_gcol", "%r_ldo", regs, &format!("MPR_{mi}_{ni}"),
                );
            }
            if smem_v4_ep {
                body.emit(Line::Label(format!("L_EPV4_DONE_{mi}")));
            }
            continue;
        }
        for ni in 0..eff_atoms {
            emit_fragment_elem_quad(
                &mut body, (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                ((mi * n_atoms + ni) * 4, eff_atoms * 4, ni * 8, true),
                ("%r_gr0", "%r_gr1", "%r_cbase", "%r_ldo", "%r_M", "%r_ldo", None),
                (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr), &format!("L_ME_{mi}_{ni}_"),
                |body, out, _, rreg, _, _| {
                    if atomic_split {
                        body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_off", [vreg_op(rreg), vreg_op("%r_ldo")]));
                        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_ptr", [vreg_op("%r_gcol")]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_out_off", [vreg_op("%rd_out_off"), vreg_op("%rd_out_ptr")]));
                        body.emit(Line::scalar(Alu::ShlB64, "%rd_out_off", [vreg_op("%rd_out_off"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_out_ptr", [vreg_op("%rd_out"), vreg_op("%rd_out_off")]));
                        body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_out_ptr".into(), src: vec![vreg_op(out)] }));
                    } else {
                        crate::codegen::gemm::epilogue::emit_epilogue_store_f32_to(
                            body,
                            out,
                            req.output_dtype,
                            ep_out_ptr,
                            ("%rd_out_off", "%rd_out_ptr"),
                            rreg,
                            "%r_gcol",
                            "%r_ldo",
                        );
                    }
                },
            );
        }
    }
    if smem_v4_ep && plan.persistent {
        // Ensure all warps finish reading the reused SMEM pool before the next tile's cp.async prologue.
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    }
    if atomic_split {
        body.emit(Line::Label("L_NEXT_TILE".into()));
    }
    if plan.persistent {
        if dense_split_k {
            body.emit(Line::scalar(Alu::AddU32, "%r_work_idx", [vreg_op("%r_work_idx"), imm((plan.active_ctas) as u64)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm((plan.active_ctas) as u64)]));
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_TILE_LOOP".into() }));
    } else if uses_tma {
        body.emit(Line::instruction(Typed::Bra { target: "L_EXIT".into() }));
    }

    if uses_tma {
        body.emit(Line::Label("L_SM120_PROD".into()));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_p0", [vreg_op("%r_w"), imm(4)]));
        body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::instruction(Typed::ElectSync { dst: None, pred: "%p_p0".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: "L_EXIT".into() }));
        WsRing::start(&mut body);
        emit_mma_tile_init(&mut body);
        body.emit(Line::Label("L_P_TILE".into()));
        emit_mma_tile_enter(&mut body);
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            plan.tile_k / 2
        } else {
            plan.tile_k
        };
        let load_tma = |body: &mut ins::PtxBody, kidx: &str, psbase: &str, pbar: &str| {
            if dense_split_k {
                body.emit(Line::scalar(Alu::AddU32, "%r_kabs", [vreg_op("%r_kstart"), vreg_op(kidx)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op("%r_kabs"), imm(tma_k_step as u64)]));
            } else {
                body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(kidx), imm(tma_k_step as u64)]));
            }
            emit_tma_2d_atoms_stage4(
                body,
                req.dtype,
                plan.swizzle,
                plan.tile_k,
                plan.tile_m,
                plan.tile_n,
                (true, true),
                psbase,
                "%r_bbase",
                "%r_kcoord",
                "%r_arow",
                "%r_bcol",
                "%rd_tmap_b",
                tma_up(spec.b_parts, "%rd_tmap_b", "%rd_tmap_b1"),
                pbar,
                a_region,
                if is_swiglu { 4 } else { 0 },
                None,
                TmaLoadCluster::Local,
            );
        };
        rings.push(ws_ring.produce(&mut body, ("P", "L_P_K", "L_P_NEXT"), Arrival::Transactions(tx_bytes), load_tma));
        body.emit(Line::Label("L_P_NEXT".into()));
        if plan.persistent {
            if dense_split_k {
                body.emit(Line::scalar(Alu::AddU32, "%r_work_idx", [vreg_op("%r_work_idx"), imm((plan.active_ctas) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm((plan.active_ctas) as u64)]));
            }
            body.emit(Line::instruction(Typed::Bra { target: "L_P_TILE".into() }));
        }
    }

    body.emit(Line::Label("L_EXIT".into()));
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_prod", "%p_p0", "%p_tdone", "%p_kdone", "%p_kempty", "%p_wait", "%p_wrap",
                "%p_pref", "%p_v", "%p_r_in", "%p_k_in", "%p_r0_ok", "%p_r1_ok", "%p_col_ok",
                "%p_store", "%p_ps0", "%p_sig_zero", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos",
                "%p_kb_ok", "%p_tf_nan",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
        PtxRegDecl::bank(
            PtxType::B32,
            "%r_fa",
            if !has_step_scales && !is_block_scaled_in && a_read.is_none() && b_read.is_none() && m_atoms <= 2 && n_atoms >= 2 && k_subtiles >= 2 {
                16
            } else {
                (m_atoms.min(4) * 4).max(4)
            },
        ),
        PtxRegDecl::bank(PtxType::B32, "%r_sfab", m_atoms.clamp(1, 4)),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fb0", "%r_fb1", "%r_fb2", "%r_fb3", "%r_fb4", "%r_fb5", "%r_fb6", "%r_fb7",
                "%r_sfa", "%r_sfb", "%b_qsi", "%b_qso", "%b_qf16x2", "%b_qpair",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_N", "%r_K", "%r_ldo", "%r_kbytes", "%r_tm", "%r_tn", "%r_kt",
                "%r_total_tiles", "%r_total_work", "%r_work_idx", "%r_sp", "%r_kper", "%r_krem",
                "%r_kstart", "%r_kend", "%r_kabs", "%r_tid", "%r_cx", "%r_cy", "%r_smem", "%r_t16", "%r_bars",
                "%r_ebars", "%r_epar", "%r_w", "%r_wmi", "%r_wni", "%r_wm", "%r_wn", "%r_l0",
                "%r_l1", "%r_la", "%r_lb", "%r_stage", "%r_par", "%r_pstage", "%r_pk", "%r_plim",
                "%r_psbase", "%r_pbar", "%r_tile_idx", "%r_mt", "%r_nt", "%r_arow", "%r_bcol",
                "%r_bcol_u", "%r_bcol_g1", "%r_bcol_u1", "%r_src_row",
                "%r_kidx", "%r_sbase", "%r_sb_b", "%r_bbase", "%r_boff", "%r_fbar", "%r_kcoord", "%r_kcoord_b", "%r_koff",
                "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr", "%r_swz",
                "%r_ln", "%r_grp", "%r_lquad", "%r_pr", "%r_a_lane_hi", "%r_rbase", "%r_cbase_tile",
                "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol", "%r_bcol_ep", "%r_cvt",
                "%r_kblks", "%r_kblk", "%r_sb_acc", "%r_sb_k", "%r_sb_u", "%r_tmp",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
                "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qib", "%r_qblk",
                "%r_qnblks", "%r_st0", "%r_st1", "%r_st2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_tmap_b1", "%rd_a", "%rd_b", "%rd_b1", "%rd_sfa", "%rd_sfb", "%rd_bias",
                "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_plane_out", "%rd_os", "%rd_smem",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_out_off", "%rd_out_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_p0", "%f_p1", "%f_p2", "%f_p3", "%f_rs0", "%f_rs1", "%f_cs0", "%f_cs1",
                "%f_ab_ts", "%f_otscale", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_qinv", "%f_qsc", "%f_qenc", "%f_qheld", "%f_qheld6", "%f_qdec", "%f_qden",
                "%f_qodd", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
        step_scale_registers(),
    ];
    if a_read.is_some() || b_read.is_some() {
        reg_decls = with_tile_read_registers(reg_decls);
    }
    if n_minor.is_some() {
        reg_decls.push(NMinorB::registers());
    }
    if hoist_swz_a {
        reg_decls.push(PtxRegDecl::bank(PtxType::U32, "%r_aswz", m_atoms));
    }
    if hoist_swz_b {
        reg_decls.push(PtxRegDecl::bank(PtxType::U32, "%r_bswz", n_atoms / 2));
    }
    if hoist_cp_async {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_cp_fast"]));
        if a_cp_rem > 0 {
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_a_last"]));
        }
        if b_cp_rem > 0 {
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_b_last"]));
        }
        if use_cp_inmask {
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_cp_inmask"]));
        } else {
            reg_decls.push(PtxRegDecl::bank(PtxType::Pred, "%p_ain", cp_n_vecs_a));
        }
        if n_minor.is_some() {
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_bcol_in"]));
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_cp_b_lr0", "%r_cp_b_lc0", "%r_sw_bcp0", "%r_nb_krow"]));
            reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_b_kstep"]));
        } else if !use_cp_inmask {
            reg_decls.push(PtxRegDecl::bank(PtxType::Pred, "%p_bin", cp_n_vecs_b));
        }
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_cp_lr0", "%r_cp_lc0", "%r_sw_cp0", "%r_cp_db"]));
        if interleave_cp {
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_cp_int"]));
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_cp_da"]));
        }
        reg_decls.push(PtxRegDecl::bank(PtxType::U64, "%rd_acp", a_ptr_regs));
        reg_decls.push(PtxRegDecl::bank(PtxType::U64, "%rd_bcp", b_ptr_regs));
        if fold_a_ptrs || fold_b_ptrs {
            reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_cp_src"]));
        }
        if fold_a_ptrs {
            reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_acp_half"]));
        }
        if need_b_half {
            reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_bcp_half"]));
        }
    }

    block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(min_ctas_per_sm), (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1])), Some("smem_pool".into()),
        reg_decls, crate::codegen::sync_check::checked(body, &rings),
    )
}

/// Emits a complete, hardware-certified Stage 4 dense/persistent GEMM kernel across `sm_80`..`sm_120a`.
pub fn emit_stage4_gemm_ptx(spec: Stage4GemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_stage4_gemm_ptx_with_facts(spec, facts)
}

/// Emits a Stage 4 dense GEMM kernel forced onto the direct-overwrite (`splits = 1`) schedule so
/// raw FFI / non-pre-zeroing backends never require pre-zeroed reduction outputs.
pub fn emit_stage4_gemm_ptx_overwrite(
    spec: Stage4GemmSpec,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    let req = GemmPlanRequest { requested_splits: 1, ..spec.req };
    emit_stage4_gemm_ptx_with_facts(Stage4GemmSpec { req, ..spec }, facts)
}

/// Plans a Stage 4 dense/persistent GEMM kernel under explicit [`NvidiaTargetFacts`] without
/// emitting PTX or running `audit_protocol`.
pub fn plan_stage4_gemm_with_facts(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    plan_stage4_gemm_hooked(spec, facts, Hooks::default())
}

/// The spec a dense GEMM running `hooks` is planned and built for: an epilogue's program reads each element's
/// whole sum, so its kernel takes K in one pass (`requested_splits = 1`), declining any explicit `requested_splits > 1`
/// that did not go through a split pair.
fn hooked_spec(spec: Stage4GemmSpec, hooks: Hooks<'_>) -> Result<Stage4GemmSpec, GemmPlanError> {
    match hooks.epilogue {
        Some(_) if spec.req.requested_splits > 1 => Err(GemmPlanError::TileUnsupportedOnFamily),
        Some(_) => Ok(Stage4GemmSpec { req: GemmPlanRequest { requested_splits: 1, ..spec.req }, ..spec }),
        None => Ok(spec),
    }
}

/// Plans a Stage 4 dense GEMM kernel running `hooks` (`gemm::hooked`) without emitting PTX: an epilogue's
/// program at each element of the output, its lanes the accumulator or a gated pair's gate and up, in place
/// of the fused epilogue the request names; an operand's at each element of A or B as threads stage it.
pub fn plan_stage4_gemm_hooked(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    admit_dense(spec, facts, hooks)?;
    plan_dense(hooked_spec(spec, hooks)?, facts, hooks, None)
}

/// Whether a target of `facts` takes the dense product `spec` running `hooks`: its programs at their sites
/// (`Hooks::admitted`), its operands lying as the programs read them, its scales and its parts as its request names.
fn admit_dense(spec: Stage4GemmSpec, facts: NvidiaTargetFacts, hooks: Hooks<'_>) -> Result<(), EmitError<GemmPlanError>> {
    hooks.admitted(spec.req, spec.round_pre_act, facts)?;
    hooks.lies(spec.b_kn)?;
    if !matches!(spec.req.kind, GemmKernelKind::Dense) || facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    if spec.epilogue_scales.has_out_tensor_scale_buf
        && !matches!(spec.req.output_dtype, GemmOutputDType::NvFp4)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    // Input scales in tiles: block-scaled inputs' (`[.., 32, 16]` tiles), or B's step scales one each 128 columns.
    if spec.input_tiled_scales
        && !matches!(
            spec.req.scale_mode,
            GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::StepScales1x128
        )
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    if !validate_gemm_round_pre_act(spec.req.epilogue, spec.req.output_dtype, spec.round_pre_act)
        || !parts_taken(spec.b_parts, spec.req, hooks.b.is_some())
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct DenseTile {
    distribution: Distribution,
    stages: u32,
    use_tma_store: bool,
    columns: u32,
}

fn dense_tile(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    launch: Launch,
) -> Option<DenseTile> {
    let req = spec.req;
    if !matches!(launch, Launch::Whole) || !hooks.is_empty() || spec.b_parts != 1
        || req.accumulate || req.accurate || req.uses_pdl || req.uses_clc || spec.epilogue_scales.any()
        || plan.splits != 1 || !plan.uses_tma || !plan.b_uses_tma || plan.stages < 2
        || !matches!(req.kind, GemmKernelKind::Dense) || !matches!(req.scale_mode, GemmScaleMode::None)
        || !matches!(req.epilogue, GemmEpilogue::Plain)
        || !matches!(req.output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32)
    {
        return None;
    }
    let wide = super::plan::is_blackwell_wide_n_2subtile(req, plan);
    let (distribution, rows, columns, peers) = match plan.exec_family() {
        ProductPath::Tcgen05 if plan.uses_cta_group_2 && matches!(plan.cluster_ctas, 2 | 4)
            && !super::plan::is_blackwell_dense_swapped_ab(req, plan)
            && matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16 | MmaDType::F8E4M3 | MmaDType::F8E5M2)
            && (wide || (matches!(plan.tile_m, 128 | 256) && matches!(plan.tile_n, 128 | 192 | 256))) =>
        {
            let local_rows = plan.tile_m / 2;
            (Distribution::SplitColumns { local_rows, group: 2, available_columns: facts.max_tmem_columns },
                local_rows, plan.tile_n / 2, plan.blackwell_a_mcast_peers())
        }
        ProductPath::Wgmma if !plan.pingpong && plan.warpgroups == 2
            && plan.tile_m == 128 * plan.cluster_ctas && matches!(plan.cluster_ctas, 1 | 2)
            && matches!(plan.tile_n, 128 | 192 | 256) && req.m >= plan.tile_m
            && matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) =>
        {
            (Distribution::Cooperative, 128, plan.tile_n, 1)
        }
        _ => return None,
    };
    let units = u64::from(req.m.div_ceil(plan.tile_m)) * u64::from(req.n.div_ceil(plan.tile_n * peers));
    let waves = if plan.persistent { units.div_ceil(u64::from(plan.active_ctas / plan.cluster_ctas)) } else { 1 };
    let steps = waves * u64::from(req.k.div_ceil(plan.tile_k));
    if !wide && steps < 2 {
        return None;
    }
    let stages = u64::from(plan.stages).min(steps.max(2)) as u32;
    let input_bytes = u64::from(rows + columns) * u64::from(plan.tile_k) * u64::from(req.dtype.element_bits() / 8);
    let output_bytes = u64::from(req.n) * u64::from(super::epilogue::epilogue_side_elem_bytes(req.output_dtype));
    let ring = u64::from(stages) * input_bytes;
    let cooperative = matches!(distribution, Distribution::Cooperative);
    let needed = if cooperative {
        ring.next_multiple_of(1024) + 16_384 + 512
    } else {
        ring + 2_048 + if rows == 64 { 16_384 } else { 8_192 }
    };
    let use_tma_store = output_bytes >= 128 && output_bytes.is_multiple_of(16) && needed <= u64::from(facts.max_smem_bytes);
    (!cooperative || use_tma_store).then_some(DenseTile { distribution, stages, use_tma_store, columns })
}

fn lower_dense_tile(
    tile: DenseTile, spec: Stage4GemmSpec, plan: GemmLaunchPlan, name: String,
) -> Result<LoweredSchedule, EmitError<GemmPlanError>> {
    let dtype = super::specialized::mma_to_scalar(spec.req.dtype)?;
    let prog = build_cluster_product(ClusterProduct {
        name,
        dims: [spec.req.m, spec.req.n, spec.req.k].map(u64::from),
        distribution: tile.distribution,
        tile_n: plan.tile_n,
        tile_k: plan.tile_k,
        stages: tile.stages,
        cluster_x: plan.cluster_ctas,
        dtype,
        out_dtype: super::specialized::out_to_scalar(spec.req.output_dtype)?,
        swizzles: super::specialized::input_swizzles(dtype, [plan.tile_k, if spec.b_kn { tile.columns } else { plan.tile_k }]),
        use_tma_store: tile.use_tma_store,
        b_kn: spec.b_kn,
        grid_remap: GridRemap::SwizzleGroup { group_x: plan.grid_block_n.max(1) },
        persistent_workers: plan.persistent.then_some(plan.active_ctas / plan.cluster_ctas),
    }).map_err(|e| EmitError::Internal(format!("cluster product: {e:?}")))?;
    let mut lowered = NvidiaPtxLowerer
        .lower_tiled(&prog, &spec.target_sm)
        .map_err(|e| EmitError::Internal(format!("lower dense product: {e:?}")))?;
    let b_n_dim = u8::from(spec.b_kn);
    if let Some(ret0) = lowered.abi.ret_specs.first_mut() {
        ret0.dims = [
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            DimConstraint::EqArgDim { arg: 1, dim: b_n_dim },
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ];
    }
    lowered.abi.validate_self().map_err(EmitError::Internal)?;
    Ok(lowered)
}

/// The whole product, or the sums feeding `finish`, of the admitted dense product `spec` (`admit_dense`) planned on a
/// target of `facts`: the kernel its request costs least on (`cheapest_gemm_request_for_layout`).
fn plan_dense(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    finish: Option<(GemmPlanRequest, bool, bool)>,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    let launch = match finish {
        Some((_, _, ordered)) => Launch::Sums { ordered },
        None => Launch::Whole,
    };
    let admit_plan = |plan: &GemmLaunchPlan, swz: Option<SwizzleMode>| -> Result<(), GemmPlanError> {
        // A split-pair `Sums` launch must actually split K (`splits > 1`); `plan_pair_mode`
        // compares the best split pair against `direct` directly with `gemm_product_seconds_mode`.
        if finish.is_some() && plan.splits <= 1 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        if super::plan::is_blackwell_dense_swapped_ab(spec.req, *plan) && hooks.epilogue.is_some() {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        if super::plan::is_blackwell_wide_n_2subtile(spec.req, *plan)
            && dense_tile(spec, *plan, facts, hooks, launch).is_none()
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        let ef = plan.exec_family();
        if !plain_parted_bs_admitted(spec.b_parts, spec.req, ef, *plan) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        hooks.sums_on(ef, plan, spec.req)?;
        if matches!(
            ef,
            ProductPath::MmaSync(_)
        ) && spec.req.dtype.is_block_scaled_fp4()
            && matches!(plan.family, ProductPath::MmaSync(false))
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        hooks.read_on(!spec.b_kn || swz.is_some())?;
        legalize_gemm_isa_request(spec.target_sm, spec.req, *plan, ef, facts)?;
        Ok(())
    };
    let ep_drain = crate::codegen::cost::DrainMode::from_epilogue(
        spec.epilogue_scales,
        hooks,
        match finish {
            None => crate::codegen::cost::PairMode::Whole,
            Some((_, _, false)) => crate::codegen::cost::PairMode::Atomic,
            Some((_, _, true)) => crate::codegen::cost::PairMode::Ordered,
        },
    )
    .with_tiled_scales(spec.input_tiled_scales, spec.input_tiled_scales);
    let (_, plan, b_kn_swz) = crate::codegen::cost::cheapest_gemm_launch(
        spec.req,
        &facts,
        (spec.b_kn, spec.b_parts),
        hooks.reads(),
        crate::codegen::cost::OperandReadHooks::from_hooks(hooks),
        ep_drain,
        finish.map(|(req, _, ordered)| (req, ordered)),
        admit_plan,
    )?;
    let exec_family = plan.exec_family();
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let hook_tag = hooks.tag();
    let cl_tag = if plan.cluster_ctas > 1 { format!("_cl{}", plan.cluster_ctas) } else { String::new() };
    let sums_tag = match launch {
        Launch::Sums { ordered: true } => {
            let ua = if !plan.uses_tma
                && matches!(
                    exec_family,
                    ProductPath::MmaSync(_)
                )
                && !mma_sync_smem_v4_ep_n_aligned(true, spec.req)
            {
                "ua_"
            } else {
                ""
            };
            format!("sums_ord_s{}_{ua}", plan.splits)
        }
        Launch::Sums { ordered: false } => format!("sums_s{}_", plan.splits),
        Launch::Whole | Launch::Finish { .. } => {
            if plan.splits > 1 {
                format!("s{}_", plan.splits)
            } else {
                String::new()
            }
        }
    };
    let ep_tag = if let Some(ep) = hopper_tma_epilogue(spec.req, plan, exec_family, launch) {
        format!("_ep{}b{}", ep.atom_bytes, ep.bufs)
    } else if let Some(ep) = blackwell_tma_epilogue(spec, plan, exec_family, hooks, launch) {
        format!("_ep{}x{}b{}", ep.box_rows, ep.atom_bytes, ep.bufs)
    } else {
        String::new()
    };
    let geom_tag = format!(
        "_{}x{}x{}_st{}_cta{}_gbn{}_cg{}_t{}{}{}{}{}",
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        plan.active_ctas,
        plan.grid_block_n,
        if plan.uses_cta_group_2 { 2 } else { 1 },
        plan.tmem_turns,
        if plan.uses_tma { "_ta" } else { "" },
        if plan.b_uses_tma { "_tb" } else { "" },
        if super::plan::is_blackwell_dense_swapped_ab(spec.req, plan) { "_swab" } else { "" },
        ep_tag,
    );
    let narrow_ep = super::ring::blackwell_epilogue_narrow(spec.req, plan);
    let tiled = dense_tile(spec, plan, facts, hooks, launch);
    let tiled_wn_tag = if tiled.is_some() {
        format!("_twn_{}x{}x{}", spec.req.m, spec.req.n, spec.req.k)
    } else {
        String::new()
    };
    let spec_key = format!(
        "rime_gemm_s4_{}_{}_{}_{}_{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}_{}",
        spec.req.dtype.ptx_elem(),
        spec.req.output_dtype.tag(),
        spec.req.epilogue.tag(),
        spec.req.scale_mode.tag(),
        sums_tag,
        if plan.uses_clc {
            "clc"
        } else if plan.pingpong {
            "pp"
        } else if super::plan::hopper_mcast_2x1(&plan) {
            "mcast"
        } else if plan.persistent {
            "persist"
        } else {
            "grid"
        },
        cl_tag,
        geom_tag,
        tiled_wn_tag,
        if spec.b_kn { "_kn" } else { "" },
        if spec.b_parts == 2 { "_p2" } else { "" },
        if spec.input_tiled_scales { "_its" } else { "" },
        if spec.round_pre_act { "_rpa" } else { "" },
        sc_tag,
        if spec.req.accumulate { "_accum" } else { "" },
        if spec.req.accurate { "_acc" } else { "" },
        if spec.req.uses_pdl { "_pdl" } else { "" },
        if narrow_ep { "_nrw" } else { "" },
        hook_tag,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_gemm_{}", spec.req.dtype.tag()),
        &spec_key,
    );

    let isa_plan = legalize_gemm_isa_request(spec.target_sm, spec.req, plan, exec_family, facts)?;
    if let Some(tile) = tiled {
        let lowered = lower_dense_tile(tile, spec, plan, kernel_name)?;
        let mut plan_mut = plan;
        plan_mut.smem_bytes = lowered.smem_bytes;
        plan_mut.tmem_columns = lowered.peak_tmem_columns;
        plan_mut.threads_per_block = lowered.abi.required_block[0];
        let mut plan_abi = lowered.abi;
        plan_abi.ptx_blake3 = [0u8; 32];
        plan_abi.starts = Default::default();
        return Ok(PlannedGemmKernel {
            target_sm: spec.target_sm,
            isa_plan,
            launch_plan: Some(plan_mut),
            exec_family,
            b_kn_swz,
            tmem_columns: lowered.peak_tmem_columns,
            threads_per_block: plan_mut.threads_per_block,
            formal_abi: plan_abi,
            kernel_name: lowered.kernel.name,
            params: lowered.kernel.params,
        });
    }
    let abi = build_stage4_gemm_abi_and_params(spec, plan, exec_family, b_kn_swz, hooks, (launch, false))?;
    Ok(PlannedGemmKernel::for_plan(
        spec.target_sm, isa_plan, plan, exec_family, b_kn_swz, kernel_name, abi,
    ))
}

/// Emits a Stage 4 dense/persistent GEMM kernel under explicit target [`NvidiaTargetFacts`]
/// (e.g., tighter device `max_smem_bytes` or exact `multiprocessors` reported by XLA).
pub fn emit_stage4_gemm_ptx_with_facts(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    emit_stage4_gemm_ptx_hooked(spec, facts, Hooks::default())
}

/// Emits a Stage 4 dense GEMM kernel running `hooks`, as `plan_stage4_gemm_hooked` plans it.
pub fn emit_stage4_gemm_ptx_hooked(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_stage4_gemm_hooked(spec, facts, hooks)?;
    emit_dense(hooked_spec(spec, hooks)?, facts, hooks, planned, false)
}

#[cfg(test)]
pub(crate) fn emit_stage4_gemm_with_cluster_for_test(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    requested_cluster: u32,
) -> Result<(GemmLaunchPlan, GeneratedKernel), EmitError<GemmPlanError>> {
    let hooks = Hooks::default();
    let (plan, b_kn_swz) = super::epilogue::derive_gemm_plan_for_layout_cluster(
        spec.req,
        facts,
        (spec.b_kn, spec.b_parts),
        hooks.reads(),
        requested_cluster,
    )?;
    let exec_family = plan.exec_family();
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, spec.req, plan, exec_family, facts)?;
    let abi = build_stage4_gemm_abi_and_params(spec, plan, exec_family, b_kn_swz, hooks, (Launch::Whole, false))?;
    let planned = PlannedGemmKernel::for_plan(
        spec.target_sm, isa_plan, plan, exec_family, b_kn_swz,
        format!("rime_gemm_test_cl{requested_cluster}"), abi,
    );
    let kernel = emit_dense(spec, facts, hooks, planned, false)?;
    Ok((plan, kernel))
}

/// The kernel `planned` plans for the dense product `spec` (`plan_dense`), built for its family and certified.
fn emit_dense(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    planned: PlannedGemmKernel,
    ordered_planes: bool,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let (b_kn_swz, kernel_name, params) = (planned.b_kn_swz, planned.kernel_name, planned.params);
    if !ordered_planes && let Some(tile) = dense_tile(spec, plan, facts, hooks, Launch::Whole) {
        let lowered = lower_dense_tile(tile, spec, plan, kernel_name)?;
        return certify_kernel(
            Emitter::PersistentGemm, facts, planned.isa_plan,
            lowered.peak_tmem_columns, lowered.kernel, lowered.abi,
        );
    }
    let mut kernel = match planned.exec_family {
        ProductPath::Tcgen05 => {
            build_stage4_blackwell_tcgen05(facts, spec, plan, b_kn_swz, ordered_planes, kernel_name, params, hooks)
        }
        ProductPath::Wgmma => {
            let mode = if ordered_planes {
                HopperDenseMode::OrderedPlanes
            } else {
                HopperDenseMode::Standard
            };
            build_stage4_hopper_wgmma(spec, plan, b_kn_swz, mode, kernel_name, params, hooks)?
        }
        ProductPath::MmaSync(_) => {
            build_stage4_mma_sync(spec, Some(facts), plan, false, ordered_planes, kernel_name, params, hooks)
        }
    };
    if plan.pingpong {
        // The second consumer starts one grid width beyond the first.
        // Grow N and K together so no empty split skips its epilogue.
        let tiles = (u64::from(plan.active_ctas) + 1).div_ceil(plan.splits.into());
        let width = plan.tile_n / u32::from(spec.b_parts);
        kernel.body.samples.turns = vec![
            (1, u8::from(spec.b_kn), tiles * u64::from(width)),
            (0, 1, u64::from(plan.tile_k) * u64::from(plan.splits)),
        ];
    }
    certify_kernel(
        Emitter::PersistentGemm,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

/// Lowers an explicit low-level [`super::GemmCodegenSpec`] directly through the single shared Stage 4
/// dense GEMM emitter family (`build_ws_tcgen05_dense_kernel` / `build_stage4_hopper_wgmma` /
/// `build_stage4_mma_sync`), preserving the 5-param `(tmap_a/a_ptr, tmap_b/b_ptr, out_ptr, k_tiles, ld_out)` ABI.
pub(crate) fn build_legacy_dense_gemm_kernel(
    facts: NvidiaTargetFacts,
    spec: &super::GemmCodegenSpec,
    plan: &crate::codegen::legalize::LegalizedIsaPlan,
    smem_bytes: u32,
    tmem_columns: u32,
    threads_per_block: u32,
    uses_tma: bool,
) -> Result<PtxKernel, EmitError<GemmPlanError>> {
    let cta_div = if spec.uses_cta_group_2 { 2 } else { 1 };
    let a_bytes = spec.dtype.checked_tile_bytes((spec.tile_m / cta_div) * spec.tile_k).unwrap_or(0);
    let b_bytes = spec.dtype.checked_tile_bytes((spec.tile_n / cta_div) * spec.tile_k).unwrap_or(0);
    let stage_stride_bytes = crate::codegen::ir::checked_align_up(a_bytes + b_bytes, 1024).unwrap_or(0);
    let warpgroups = if plan.family.warpgroup() {
        (spec.tile_m / 64).max(1)
    } else {
        1
    };
    let req = GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype: spec.dtype,
        output_dtype: GemmOutputDType::F32,
        epilogue: GemmEpilogue::Plain,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: spec.tile_m,
        n: spec.tile_n,
        k: spec.tile_k,
        groups: 1,
        accumulate: false,
        tiled_scales: false,
        persistent: false,
        uses_pdl: spec.uses_pdl,
        uses_clc: false,
        accurate: false,
        requested_tile_m: spec.tile_m,
        requested_tile_n: spec.tile_n,
        requested_tile_k: spec.tile_k,
        requested_stages: spec.stages,
        requested_splits: 1,
    };
    let stage4 = Stage4GemmSpec {
        target_sm: spec.target_sm,
        req,
        b_kn: false,
        b_parts: 1,
        epilogue_scales: GemmEpilogueScales::default(),
        input_tiled_scales: false,
        round_pre_act: false,
    };
    let launch_plan = GemmLaunchPlan {
        family: plan.family,
        tile_m: spec.tile_m,
        tile_n: spec.tile_n,
        tile_k: spec.tile_k,
        stages: spec.stages,
        cluster_ctas: spec.cluster_ctas.max(1),
        uses_cta_group_2: spec.uses_cta_group_2,
        warpgroups,
        threads_per_block,
        stage_stride_bytes,
        smem_bytes,
        tmem_columns,
        tmem_turns: 1,
        grid_block_n: 1,
        pingpong: false,
        persistent: false,
        uses_clc: false,
        uses_tma,
        b_uses_tma: uses_tma,
        splits: 1,
        swizzle: spec.swizzle,
        active_ctas: 1,
    };
    let params = if uses_tma {
        vec![
            PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "tmap_b".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "out_ptr".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "k_tiles".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            PtxParam { name: "ld_out".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        ]
    } else {
        vec![
            PtxParam { name: "a_ptr".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "b_ptr".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "out_ptr".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "k_tiles".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            PtxParam { name: "ld_out".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        ]
    };
    Ok(match plan.family {
        ProductPath::Tcgen05 => build_ws_tcgen05_dense_kernel(
            facts, stage4, launch_plan, None, false, false, true, None, spec.symbol.clone(), params, Hooks::default(),
        ),
        ProductPath::Wgmma => build_stage4_hopper_wgmma(
            stage4, launch_plan, None, HopperDenseMode::Legacy, spec.symbol.clone(), params, Hooks::default(),
        )?,
        ProductPath::MmaSync(_) => {
            build_stage4_mma_sync(
                stage4, None, launch_plan, true, false, spec.symbol.clone(), params, Hooks::default(),
            )
        }
    })
}

/// A dense product whose depth its blocks split where its own kernel cannot add the parts (`split_sums`): `sums`, each
/// part's FP32 sums added into a scratch buffer of zeros, `[M, N]` (`scratch_bytes`), then `finish`, taking the
/// epilogue, its scales, its program and the output's type from them (`build_dense_finish`). Each launch's operands
/// are its arguments' places among the whole product's (`plan_stage4_gemm_hooked`'s), which a call passes: the
/// finish's the first of them, up to its epilogue program's sides; the sums' all but the epilogue's.
#[derive(Debug, Clone)]
pub struct SplitPair<K> {
    pub sums: K,
    pub finish: K,
    pub sums_operands: Vec<u32>,
    pub finish_operands: Vec<u32>,
    pub scratch_bytes: u64,
    /// Whether the sums launch requires its scratch buffer zeroed before launch (`true` for
    /// unordered atomic `[M, N]` sums, `false` for ordered `[S, M, N]` partial planes where every
    /// split writes its plane).
    pub zero_scratch: bool,
}

impl<K> SplitPair<K> {
    /// Split-K pairing mode carried by this pair (`Ordered` for disjoint partial planes,
    /// `Atomic` for zeroed single-plane atomic reduction).
    pub const fn pair_mode(&self) -> crate::codegen::cost::PairMode {
        if self.zero_scratch {
            crate::codegen::cost::PairMode::Atomic
        } else {
            crate::codegen::cost::PairMode::Ordered
        }
    }
}

fn split_sums<'a>(spec: Stage4GemmSpec, hooks: Hooks<'a>, ordered: bool) -> Option<(Stage4GemmSpec, Hooks<'a>)> {
    let req = spec.req;
    let splits_itself = !ordered
        && req.output_dtype == GemmOutputDType::F32
        && req.epilogue == GemmEpilogue::Plain
        && !req.accumulate
        && hooks.epilogue.is_none();
    let finished = spec.b_parts == 1
        && !hooks.epilogue.is_some_and(|program| program.sums_rows())
        && !(spec.b_kn && req.dtype.is_block_scaled_fp4());
    if splits_itself || !finished || req.requested_splits == 1 {
        return None;
    }
    let sums = req.fp32_sums();
    Some((
        Stage4GemmSpec { req: sums, epilogue_scales: GemmEpilogueScales::default(), round_pre_act: false, ..spec },
        Hooks { epilogue: None, ..hooks },
    ))
}

#[allow(clippy::type_complexity)]
fn plan_pair_mode<'a>(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'a>,
    ordered: bool,
    direct: Option<Option<f64>>,
) -> Result<Option<(SplitPair<PlannedGemmKernel>, Stage4GemmSpec, Hooks<'a>, u32, Option<f64>)>, EmitError<GemmPlanError>> {
    let Some((sums_spec, sums_hooks)) = split_sums(spec, hooks, ordered) else {
        return Ok(None);
    };
    let automatic = spec.req.requested_splits == 0;
    let sums = match plan_dense(sums_spec, facts, sums_hooks, Some((spec.req, direct.is_some(), ordered))) {
        Err(EmitError::Plan(_)) if automatic => return Ok(None),
        other => other?,
    };
    let Some(plan) = sums.launch_plan.filter(|plan| plan.splits > 1) else {
        return Ok(None);
    };
    let pair_mode = if ordered {
        crate::codegen::cost::PairMode::Ordered
    } else {
        crate::codegen::cost::PairMode::Atomic
    };
    let split_seconds = crate::codegen::cost::gemm_product_seconds_mode_tiled(
        &spec.req,
        &plan,
        &facts,
        spec.b_kn,
        hooks,
        spec.epilogue_scales,
        pair_mode,
        (spec.input_tiled_scales, spec.input_tiled_scales),
    )?;
    if let Some(whole_seconds) = direct {
        // The sums and the direct result can use different tile shapes.
        // Compare their actual launches plus materialization, instead of
        // a per-tile count that assumes both use the sums' tile.
        let reject = match (whole_seconds, split_seconds) {
            (Some(single), Some(split)) => split >= single,
            _ => !ordered && !finished_splits(sums_spec.req, plan, facts),
        };
        if reject {
            return Ok(None);
        }
    }
    let ordered_splits = if ordered { plan.splits } else { 1 };
    let req = spec.req;
    let out_cols = req.n / (1 + u32::from(req.epilogue.is_gated_packed()));
    let vec4 = finish_vectorized_v4(spec, hooks);
    let work_cols = if vec4 { out_cols / 4 } else { out_cols };
    let (threads, col_blocks) = finish_geometry(req.m, work_cols, facts);
    let isa_plan = legalize_gemm_aux_request(
        crate::codegen::gemm::epilogue::gemm_finish_aux_isa_req(spec.target_sm, req.dtype, threads),
        facts,
        req.dtype,
        req.output_dtype,
    )?;
    // Its arguments' extents those of the sums' operands (`plan`).
    let (params, formal_abi) = build_stage4_gemm_abi_and_params(
        spec,
        plan,
        sums.exec_family,
        sums.b_kn_swz,
        hooks,
        (Launch::Finish { threads, col_blocks, ordered_splits }, false),
    )?;
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let stride = threads * col_blocks;
    let exact_iters = (col_blocks > 1 && work_cols.is_multiple_of(stride)).then_some(work_cols / stride);
    let ord_tag = if ordered_splits > 1 { format!("_ord{ordered_splits}") } else { String::new() };
    let geom_tag = if col_blocks > 1 {
        let it_tag = exact_iters.map_or_else(String::new, |it| format!("_it{it}"));
        format!("{}{ord_tag}_t{threads}_ny{col_blocks}{it_tag}", if vec4 { "_v4" } else { "" })
    } else if vec4 {
        format!("_v4{ord_tag}")
    } else {
        ord_tag
    };
    let spec_key = format!(
        "rime_gemm_s4_finish_{}_{}{}{}{}{}{}{}_{}",
        req.output_dtype.tag(),
        req.epilogue.tag(),
        if spec.round_pre_act { "_rpa" } else { "" },
        sc_tag,
        if req.accumulate { "_accum" } else { "" },
        if req.accurate { "_accurate" } else { "" },
        geom_tag,
        Hooks { a: None, b: None, ..hooks }.tag(),
        spec.target_sm.ptx_arch_name().unwrap_or("sm_100a"),
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_gemm_finish_{}", req.output_dtype.tag()),
        &spec_key,
    );
    // The sums' arguments: A and B and their input scales, then their programs' sides, the whole product's last.
    let finish_args = formal_abi.arg_specs.len() as u32;
    let sides = |read: Option<Read<'_>>| read.map_or(0, |read| read.program.sides().len() as u32);
    let read_sides = sides(hooks.a) + sides(hooks.b);
    let lead = sums.formal_abi.arg_specs.len() as u32 - read_sides;
    let sums_operands = (0..lead).chain(finish_args..finish_args + read_sides).collect();
    let finish = PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: None,
        exec_family: facts.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    };
    let scratch_bytes = sums_bytes(req)?
        .checked_mul(u64::from(ordered_splits))
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let pair = SplitPair {
        sums,
        finish,
        sums_operands,
        finish_operands: (0..finish_args).collect(),
        scratch_bytes,
        zero_scratch: ordered_splits <= 1,
    };
    Ok(Some((pair, sums_spec, sums_hooks, ordered_splits, split_seconds)))
}

#[allow(clippy::type_complexity)]
fn plan_pair<'a>(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'a>,
    deterministic: bool,
) -> Result<Option<(SplitPair<PlannedGemmKernel>, Stage4GemmSpec, Hooks<'a>, u32)>, EmitError<GemmPlanError>> {
    admit_dense(spec, facts, hooks)?;
    let automatic = spec.req.requested_splits == 0;
    let direct = if automatic {
        // Plan the single-launch baseline once: under `deterministic`, force `requested_splits = 1`
        // so ordered split pairs compete against the repeatable unsplit launch rather than an
        // atomic whole-kernel split; in auto mode, compete against the best unsplit/atomic whole launch.
        let direct_spec = if deterministic {
            Stage4GemmSpec { req: GemmPlanRequest { requested_splits: 1, ..spec.req }, ..spec }
        } else {
            spec
        };
        match plan_dense(hooked_spec(direct_spec, hooks)?, facts, hooks, None) {
            Ok(kernel) => match kernel.launch_plan {
                Some(lp) => {
                    let s = crate::codegen::cost::gemm_product_seconds_mode_tiled(
                        &spec.req,
                        &lp,
                        &facts,
                        spec.b_kn,
                        hooks,
                        spec.epilogue_scales,
                        crate::codegen::cost::PairMode::Whole,
                        (spec.input_tiled_scales, spec.input_tiled_scales),
                    )?;
                    Some(s)
                }
                None => None,
            },
            Err(EmitError::Plan(_)) => None,
            Err(defect) => return Err(defect),
        }
    } else {
        None
    };
    let strip = |(p, s, h, o, _)| (p, s, h, o);
    if deterministic {
        return Ok(plan_pair_mode(spec, facts, hooks, true, direct)?.map(strip));
    }
    let atomic = plan_pair_mode(spec, facts, hooks, false, direct)?;
    if !automatic {
        return Ok(atomic.map(strip));
    }
    let ordered = plan_pair_mode(spec, facts, hooks, true, direct)?;
    match (atomic, ordered) {
        (Some(a), Some(o)) => {
            if matches!((a.4, o.4), (Some(as_), Some(os_)) if os_ < as_) {
                Ok(Some(strip(o)))
            } else {
                Ok(Some(strip(a)))
            }
        }
        (Some(a), None) => Ok(Some(strip(a))),
        (None, Some(o)) => Ok(Some(strip(o))),
        (None, None) => Ok(None),
    }
}

/// Plans the split pair (`SplitPair`) of a dense product running `hooks`, without emitting PTX.
pub fn plan_stage4_gemm_pair(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<GemmPlanError>> {
    plan_stage4_gemm_pair_for(spec, facts, hooks, false)
}

/// Plans a split pair, restricting to bit-exact ordered `[S, M, N]` partial planes when `deterministic`.
pub fn plan_stage4_gemm_pair_for(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    deterministic: bool,
) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<GemmPlanError>> {
    Ok(plan_pair(spec, facts, hooks, deterministic)?.map(|(pair, _, _, _)| pair))
}

/// Emits the split pair `plan_stage4_gemm_pair` plans, each launch certified.
pub fn emit_stage4_gemm_pair(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<GemmPlanError>> {
    emit_stage4_gemm_pair_for(spec, facts, hooks, false)
}

/// Emits a split pair, restricting to bit-exact ordered `[S, M, N]` partial planes when `deterministic`.
pub fn emit_stage4_gemm_pair_for(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    deterministic: bool,
) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<GemmPlanError>> {
    let Some((pair, sums_spec, sums_hooks, ordered_splits)) = plan_pair(spec, facts, hooks, deterministic)? else {
        return Ok(None);
    };
    let SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch } = pair;
    let sums = emit_dense(sums_spec, facts, sums_hooks, sums, ordered_splits > 1)?;
    let PlannedGemmKernel { isa_plan, formal_abi, kernel_name, params, threads_per_block, .. } = finish;
    let col_blocks = match formal_abi.grid_rules[1] {
        GridDimRule::Fixed(n) => n.max(1),
        _ => 1,
    };
    let kernel = build_gemm_split_finish_kernel(
        SplitFinishMode::Dense {
            req: spec.req,
            scales: spec.epilogue_scales,
            b_parts: spec.b_parts,
            round_pre_act: spec.round_pre_act,
            col_blocks,
            ordered_splits,
            vec4: finish_vectorized_v4(spec, hooks),
        },
        hooks,
        threads_per_block,
        kernel_name,
        params,
    );
    let finish = certify_kernel(Emitter::PersistentGemm, facts, isa_plan, 0, kernel, formal_abi)?;
    Ok(Some(SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch }))
}

/// Plans a single-kernel fused 2-slice residual NVFP4 Blackwell `tcgen05` GEMM
/// (`A0@B0 + A0@B1 + A1@B0` sharing one FP32 TMEM accumulator, consuming `[2*M, K/2]` / `[2*N, K/2]`
/// plane-stacked outputs of `rows::quantize` `slice_planes = true` on `sm_100a` K=64 and `sm_103a`
/// K=96 triples) ranked by CM02 (`cost::gemm_residual2_seconds`).
pub fn plan_stage4_gemm_residual2(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    plan_stage4_gemm_residual2_inner(spec, facts, hooks, None)
}

fn plan_stage4_gemm_residual2_inner(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    requested_cluster: Option<u32>,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    admit_dense(spec, facts, hooks)?;
    let spec = hooked_spec(spec, hooks)?;
    let req = spec.req;
    if req.dtype != MmaDType::NvFp4
        || req.scale_mode != GemmScaleMode::BlockScaledNvFp4
        || spec.b_kn
        || spec.b_parts != 1
        || hooks.a.is_some()
        || hooks.b.is_some()
        || facts.family != ProductPath::Tcgen05
        || req.requested_splits > 1
    {
        return Err(EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily));
    }
    if req.m == 0
        || req.n == 0
        || req.k < 64
        || !req.k.is_multiple_of(64)
        || (req.epilogue.is_gated_packed() && !req.n.is_multiple_of(2))
        || (spec.input_tiled_scales && (!req.m.is_multiple_of(128) || !req.n.is_multiple_of(128)))
    {
        return Err(EmitError::Plan(GemmPlanError::InvalidDimensions));
    }
    validate_gemm_epilogue_and_scales(req, facts)?;

    let family = ProductPath::Tcgen05;
    let candidates: &[(u32, bool, u32, u32, u32)] = &[
        (4, true, 256, 256, 256),
        (4, true, 256, 128, 256),
        (2, true, 256, 256, 256),
        (2, true, 256, 128, 256),
        (2, true, 256, 256, 128),
        (2, true, 256, 128, 128),
        (1, false, 128, 256, 256),
        (1, false, 128, 128, 256),
        (1, false, 128, 64, 256),
        (1, false, 128, 128, 128),
        (1, false, 128, 64, 128),
    ];

    let mut best: Option<(f64, GemmLaunchPlan)> = None;
    for &(cluster_ctas, uses_cta_group_2, tile_m, tile_n, tile_k) in candidates {
        if let Some(rc) = requested_cluster
            && cluster_ctas != rc
        {
            continue;
        }
        if (req.requested_tile_m != 0 && req.requested_tile_m != tile_m)
            || (req.requested_tile_n != 0 && req.requested_tile_n != tile_n)
            || (req.requested_tile_k != 0 && req.requested_tile_k != tile_k)
        {
            continue;
        }
        if cluster_ctas == 4 && (req.n <= tile_n || req.uses_clc) {
            continue;
        }
        if req.epilogue.is_gated_packed() && (tile_n < 128 || !tile_n.is_multiple_of(32)) {
            continue;
        }
        let cta_group = if uses_cta_group_2 { 2u32 } else { 1u32 };
        let local_m = tile_m / cta_group;
        let local_n = tile_n / cta_group;
        let a_bytes = req.dtype.checked_tile_bytes(local_m * tile_k).unwrap_or(0);
        let b_bytes = req.dtype.checked_tile_bytes(local_n * tile_k).unwrap_or(0);
        let sf_bytes = block_scale_smem_bytes_per_stage(req, family, true, tile_n, tile_k);
        let Some(half_stage) = crate::codegen::ir::checked_align_up(a_bytes + b_bytes + sf_bytes, 1024) else {
            continue;
        };
        let Some(stage_stride_bytes) = half_stage.checked_mul(2) else { continue };
        let sf_tmem_cols = 2 * block_scale_tmem_cols(req, tile_n, tile_k);
        let layout_b = blackwell_is_layout_b(family, tile_m, cta_group);
        let turn_stride = if layout_b { tile_n / 2 } else { tile_n };
        let Ok((tmem_turns, tmem_columns)) =
            derive_blackwell_tmem_turns_with_scales(turn_stride, sf_tmem_cols, facts.max_tmem_columns)
        else {
            continue;
        };
        let swizzle = if tile_k >= 256 { SwizzleMode::B128 } else { SwizzleMode::B64 };
        let k_tiles = req.k.div_ceil(tile_k).max(1);
        let bw_a_peers = if cluster_ctas == 4 && uses_cta_group_2 { 2u32 } else { 1u32 };
        let m_tiles = req.m.div_ceil(tile_m);
        let n_tiles = req.n.div_ceil(tile_n);
        let n_groups = n_tiles.div_ceil(bw_a_peers);
        let total_clusters = m_tiles.saturating_mul(n_groups).max(1);
        let uses_clc = req.uses_clc && facts.supports_clc && cluster_ctas <= 2;
        let persistent = req.persistent || uses_clc;
        let max_clusters = blackwell_max_active_clusters(facts.multiprocessors, cluster_ctas).max(1);
        let active_ctas = if persistent && !uses_clc {
            total_clusters.min(max_clusters).saturating_mul(cluster_ctas)
        } else {
            total_clusters.saturating_mul(cluster_ctas)
        };
        let grid_block_n = derive_planar_snake_band(
            (tile_m, tile_n * bw_a_peers),
            (m_tiles, n_groups),
            max_clusters,
            GemmGatherMode::None,
        );

        let max_stages = (1..=crate::codegen::gemm::plan::GEMM_MAX_STAGES)
            .take_while(|&st| {
                st.saturating_mul(stage_stride_bytes)
                    .saturating_add(gemm_stage_trailer_bytes(st))
                    <= facts.max_smem_bytes
            })
            .last()
            .unwrap_or(0);
        if max_stages == 0 {
            continue;
        }
        let stage_choices: Vec<u32> = if req.requested_stages > 0 {
            vec![req.requested_stages]
        } else {
            let cap = max_stages.min(k_tiles.max(2));
            if cap >= 3 { vec![cap, cap - 1] } else { vec![cap] }
        };
        for stages in stage_choices {
            if stages == 0 || stages > max_stages {
                continue;
            }
            let base_smem = stages
                .saturating_mul(stage_stride_bytes)
                .saturating_add(gemm_stage_trailer_bytes(stages));
            if base_smem > facts.max_smem_bytes {
                continue;
            }
            let mut plan = GemmLaunchPlan {
                family,
                tile_m,
                tile_n,
                tile_k,
                stages,
                cluster_ctas,
                uses_cta_group_2,
                warpgroups: 1,
                threads_per_block: 256,
                stage_stride_bytes,
                smem_bytes: facts.max_smem_bytes,
                tmem_columns,
                tmem_turns,
                grid_block_n,
                pingpong: false,
                persistent,
                uses_clc,
                uses_tma: true,
                b_uses_tma: true,
                splits: 1,
                swizzle,
                active_ctas,
            };
            let ep_slack = facts.max_smem_bytes.saturating_sub(base_smem);
            let ep_bytes = if let Some(tma_ep) =
                blackwell_tma_epilogue(spec, plan, family, hooks, Launch::Whole)
            {
                let (f32_cnt, f16_cnt) = if spec.epilogue_scales.has_input_scales() {
                    (0, 0)
                } else {
                    super::ring::blackwell_hooked_2d_side_counts(hooks.epilogue)
                };
                super::ring::blackwell_2d_side_epilogue_smem(
                    req, plan, tma_ep, f32_cnt, f16_cnt, ep_slack,
                )
            } else {
                blackwell_epilogue_smem_box(req, family, tile_m, tile_n, cta_group, 1, ep_slack, false).2
            };
            plan.smem_bytes = base_smem.saturating_add(ep_bytes);
            if plan.smem_bytes > facts.max_smem_bytes {
                continue;
            }
            if hooks.sums_on(family, &plan, req).is_err()
                || legalize_gemm_isa_request(spec.target_sm, req, plan, family, facts).is_err()
            {
                continue;
            }
            let secs = match crate::codegen::cost::gemm_residual2_seconds(
                &req,
                &plan,
                &facts,
                hooks,
                spec.epilogue_scales,
            ) {
                Ok(Some(s)) if s.is_finite() => s,
                _ => continue,
            };
            if best.as_ref().is_none_or(|&(b, _)| secs < b) {
                best = Some((secs, plan));
            }
        }
    }

    let (_, plan) = best.ok_or(EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily))?;
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, family, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_100a");
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let cl_tag = if plan.cluster_ctas > 1 { format!("_cl{}", plan.cluster_ctas) } else { String::new() };
    let spec_key = format!(
        "rime_gemm_s4_res2_{}_{}_{}_{}x{}x{}_s{}{}{}{}{}{}{}{}{}_{}",
        req.output_dtype.tag(),
        req.epilogue.tag(),
        if plan.uses_clc { "clc" } else if plan.persistent { "persist" } else { "grid" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        cl_tag,
        if spec.input_tiled_scales { "_its" } else { "" },
        if spec.round_pre_act { "_rpa" } else { "" },
        sc_tag,
        if req.accumulate { "_accum" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        hooks.tag(),
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_gemm_nvfp4_res2", &spec_key);
    let abi = build_stage4_gemm_abi_and_params(spec, plan, family, None, hooks, (Launch::Whole, true))?;
    Ok(PlannedGemmKernel::for_plan(
        spec.target_sm, isa_plan, plan, family, None, kernel_name, abi,
    ))
}

/// Emits a formally certified single-kernel fused 2-slice residual NVFP4 Blackwell `tcgen05` GEMM
/// (`A0@B0 + A0@B1 + A1@B0`, sharing one FP32 TMEM accumulator on `sm_100a` K=64 and `sm_103a` K=96).
pub fn emit_stage4_gemm_residual2_with_facts(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_stage4_gemm_residual2(spec, facts, hooks)?;
    emit_stage4_gemm_residual2_planned(spec, facts, hooks, planned)
}

#[cfg(test)]
pub(crate) fn emit_stage4_gemm_residual2_with_cluster_for_test(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    requested_cluster: u32,
) -> Result<(GemmLaunchPlan, GeneratedKernel), EmitError<GemmPlanError>> {
    let planned = plan_stage4_gemm_residual2_inner(spec, facts, Hooks::default(), Some(requested_cluster))?;
    let lp = planned.launch_plan.ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let kern = emit_stage4_gemm_residual2_planned(spec, facts, Hooks::default(), planned)?;
    Ok((lp, kern))
}

fn emit_stage4_gemm_residual2_planned(
    spec: Stage4GemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    planned: PlannedGemmKernel,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let spec = hooked_spec(spec, hooks)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let tma_ep = blackwell_tma_epilogue(spec, plan, planned.exec_family, hooks, Launch::Whole);
    let kernel = build_ws_tcgen05_dense_residual2_kernel(
        facts, spec,
        plan,
        tma_ep,
        planned.kernel_name,
        planned.params,
        hooks,
    );
    certify_kernel(
        Emitter::PersistentGemm,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}
