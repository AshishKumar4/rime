//! Unified Composable Ring-Pipeline Engine (`#![forbid(unsafe_code)]`) for Stage 4 GEMM & MoE
//! kernels across Ampere, Ada, Hopper, Blackwell Datacenter (`sm_100a`/`sm_103a`), and Blackwell
//! Consumer (`sm_120a`).
//!
//! One engine owns barrier/ring synchronization for every GEMM family:
//! - **Mode A (`WarpSpecializedTcgen05`):** 256-thread 3-role Blackwell `tcgen05` persistent TMA
//!   pipeline (`warps 0..3` epilogue, `warp 4` TMA producer, `warp 5` MMA + `tcgen05.cp` issuer,
//!   `warps 6..7` gathered-A `cp.async` / 512 B block-scale stager or idle) serving BOTH dense
//!   `rime.gemm` AND ragged MoE `rime.grouped_gmm` (unscaled, gathered, constant-scale FP4, and
//!   block-scaled MXFP8/NVFP4/MxFp4; 1-CTA & 2-CTA; `b_kn`; Split-K; all fused epilogues) with a
//!   **global step counter** across persistent tiles (zero per-tile bubbles), double-buffered TMEM
//!   turns (tile `t+1` issues MMA into turn `(t+1)%T` while tile `t` drains turn `t%T`),
//!   planner-derived `drain_chunk_cols <= 128` (zero register spills even at `tile_n = 256`),
//!   early `tmem_empty` release right after the last chunk's `tcgen05.wait::ld` before epilogue
//!   math & coalesced `st.global.v4` stores, and exact 2-CTA cluster multicast + `mapa` arrives.
//! - **Mode B (`PipelinedMmaSync`):** 128-thread overlapped `S`-stage ring for Ampere/Ada
//!   `cp.async`, SM120 TMA, and hybrid `cp.async` A + TMA W `mma.sync` loops, prefetching
//!   `min(kt, S - 1)` stages into the global ring, issuing prefetch `k + S - 1` ahead of wait `k`,
//!   and ending every slot with `epilogue::emit_slot_release`.

use rime_facts::TargetSm;

use crate::codegen::cute::{
    self, Tcgen05A, Tcgen05Kind, Tcgen05LdShape, Tcgen05Operands, TiledMma, TmaCopyMode,
};
use crate::codegen::gemm::epilogue::{
    GemmEpilogueScales, TileRowSource, TmaLoadCluster, emit_apply_epilogue_input_scales_f32,
    emit_apply_gated_input_scales_f32, emit_cache_gathered_rows, emit_epilogue_load_f32,
    emit_epilogue_store_f32, emit_gated_pair_f32, emit_gather4_load_indices,
    emit_gmm_unrouted_tail_fill, emit_load_epilogue_scales, emit_planar_snake_coords,
    emit_slot_release, emit_stage_block_scales_to_smem, emit_stage_cached_gathered_rows,
    emit_stage_cached_gathered_rows_b128, emit_step_scale_column, emit_step_scale_row, emit_tgmm_smem_mask_k_bounds,
    emit_thread_block_quantize_store, emit_tma_gather4_atoms, emit_tma_kn_b_atoms,
    emit_tmem_barrier, epilogue_side_elem_bytes, gather4_registers, GatheredStageSpec, step_scale_registers,
    step_scale_row, tcgen05_kind_for, tcgen05_sfb_panel_chunks, tcgen05_tiled_mma,
};
use crate::codegen::gemm::grouped::{
    GroupedCall, GroupedGemmSpec, MnCopy, MnRows, TgmmLoads, bank_group,
    emit_bank_group, emit_gmm_tma_atoms, emit_load_first, extend_bank_group_registers,
    emit_load_scatter, emit_load_tgmm_gathers, emit_load_tgmm_operands_kind, emit_pos_ceil_div_u32,
    emit_scattered_row, emit_tgmm_grid_setup, emit_tgmm_mn_rows_copy,
    emit_tgmm_rows_past_part, emit_tgmm_tile_header, emit_tgmm_transpose_stage, scatter_registers,
    tgmm_copy_registers, tgmm_element, tgmm_mn_copies, tgmm_reads, tgmm_stage_registers,
};
use crate::codegen::gemm::hooked::{Element, Hooked, Hooks, Kept, epilogue_element};
use crate::codegen::gemm::persistent::{
    Stage4GemmSpec, b_rows, dense_a_box_rows, emit_gated_rows, emit_load_b_part,
    emit_tma_2d_atoms_stage4, tma_up,
};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanRequest,
    GemmScaleMode, blackwell_epilogue_smem_box, blackwell_gmm_a_gather4, blackwell_gmm_uses_prefix,
    blackwell_swapped_ab_epilogue_box, blackwell_swapped_ab_tmem_turn_stride,
    block_scale_sf_slots, block_scale_smem_bytes_per_stage, gemm_stage_trailer_bytes,
    is_blackwell_dense_swapped_ab, tgmm_gathers,
};
use crate::codegen::gemm::weight_only::{emit_expert_bsearch_smem, emit_expert_prefix_smem};
use crate::codegen::gemm::staging::{
    Coords, SETTLE_THREADS, Staging, at, stage_atom_bytes, stage_lbo_sbo, staged_reads,
};
use crate::codegen::ir::{
    KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType, SwizzleMode,
    core_matrix_lbo_sbo, emit_tcgen05_local_row_map, encode_tcgen05_smem_desc,
    encode_tcgen05_smem_desc_abs, encode_tcgen05_smem_desc_b128_atom32b, swizzle_lbo_sbo,
    swizzle_mn_major_b128_atom32b_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::sync_check::{
    AUX_STAGERS, CONSUMERS, Consumed, OwnedArrival, OwnedTurns, Ring, RingSkeleton, WsRole, WsSide,
};
use crate::codegen::tma::{
    TmaDataType, emit_elected_tma_issue, target_reduces_vectors, tma_atom_bytes,
    tma_atom_subtile_offset,
};

/// Bytes of A shared memory zeroed serially per physical CTA before `bar.sync 0` in
/// `build_ws_tcgen05_kernel` (`L_ZERO_A`) for dense Blackwell TMA launches where
/// `dense_a_box_rows < local_m` (exact unloaded tail complement across all stages).
pub(crate) fn blackwell_dense_a_zero_bytes_per_cta(
    req: &GemmPlanRequest,
    plan: &GemmLaunchPlan,
) -> u32 {
    if !matches!(plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !req.kind.is_dense()
        || !plan.uses_tma
    {
        return 0;
    }
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let local_m = plan.tile_m / cta_div;
    let a_box_rows = dense_a_box_rows(req, plan);
    if a_box_rows >= local_m {
        return 0;
    }
    req.dtype
        .checked_tile_bytes((local_m - a_box_rows).saturating_mul(plan.tile_k))
        .unwrap_or(0)
        .saturating_mul(plan.stages)
}

/// Execution pipeline topology derived from `(req, exec_family, uses_tma)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineMode {
    /// 256-thread 3-role Blackwell `tcgen05` TMA / `cp.async` + MMA + Epilogue double-ring pipeline.
    WarpSpecializedTcgen05,
    /// 128-thread `S`-stage overlapped `mma.sync` ring (`cp.async` on Ampere/Ada, TMA on SM120).
    PipelinedMmaSync,
    /// Hopper `sm_90a` warp-specialized `setmaxnreg` producer + 1–2 consumer warpgroups.
    WarpSpecializedHopper,
}

/// Derives the unified pipeline mode for a Stage 4 GEMM kernel.
pub const fn derive_pipeline_mode(
    _req: GemmPlanRequest,
    exec_family: NvidiaIsaFamily,
    _uses_tma: bool,
) -> PipelineMode {
    match exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => PipelineMode::WarpSpecializedTcgen05,
        NvidiaIsaFamily::HopperWgmmaTma => PipelineMode::WarpSpecializedHopper,
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            PipelineMode::PipelinedMmaSync
        }
    }
}

/// Derives the epilogue TMEM drain chunk width (`<= max_cols`, exact divisor of `tile_n`) so
/// every lane holds bounded FP32 accumulators in registers (zero register spills even at
/// `tile_n = 256` with fused epilogue/accumulate side-loads) while overlapping the last chunk's
/// epilogue math & stores with the next tile's MMA.
pub const fn derive_drain_chunk_cols_capped(tile_n: u32, max_cols: u32) -> u32 {
    if max_cols >= 64 && tile_n.is_multiple_of(64) {
        64
    } else if max_cols >= 32 && tile_n.is_multiple_of(32) {
        32
    } else if max_cols >= 16 && tile_n.is_multiple_of(16) {
        16
    } else if tile_n.is_multiple_of(8) {
        8
    } else {
        4
    }
}

/// Derives the default epilogue TMEM drain chunk width (`<= 32` columns, exact divisor of `tile_n`).
pub const fn derive_drain_chunk_cols(tile_n: u32) -> u32 {
    derive_drain_chunk_cols_capped(tile_n, 32)
}

/// Mode B (`PipelinedMmaSync`): emits one overlapped `S`-stage `cp.async` ring K-loop (Ampere/Ada and skinny
/// `mxfp8_w` `mma.sync` dense and grouped kernels): its counters restart a tile, its prologue fills every slot (a
/// group committed on each even past the launch's steps), and each step waits for all but `S - 1` groups, multiplies,
/// releases its slot (`emit_slot_release`) and refills it `S` steps ahead; a ring of one slot issues, waits for every
/// group and multiplies each step.
///
/// Precondition: a ring of one slot needs `(%r_stage, %r_par)` started before the tile loop.
///
/// Scratch registers used beyond `(%r_stage, %r_par, %r_pstage, %r_kidx, %r_sbase)`: `%r_pk`, `%r_psbase`,
/// `%p_pref`, `%p_kdone`, `%p_wrap`. `emit_issue_stage` is given the step, the slot's base, the barrier register
/// (`%r_pbar`, which a `cp.async` ring never sets) and its tag.
fn emit_ring_wrap_inc(body: &mut Vec<String>, reg: &str, stages: u32) {
    body.extend([
        format!("add.u32 {reg}, {reg}, 1;"),
        format!("setp.eq.u32 %p_wrap, {reg}, {stages};"),
        format!("@%p_wrap mov.u32 {reg}, 0;"),
    ]);
}

fn emit_single_loop_ring_init(body: &mut Vec<String>, kt_reg: &str, tag: &str, prefill: u32) {
    body.extend([
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_pstage, 0;".into(),
        "mov.u32 %r_pk, 0;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        format!("setp.eq.u32 %p_kdone, {kt_reg}, 0;"),
        format!("@%p_kdone bra L_K_DONE_{tag};"),
        format!("L_K_LOOP_{tag}:"),
        format!("setp.lt.u32 %p_kdone, %r_pk, {prefill};"),
    ]);
}

/// Single-loop `S - 1` overlapped Ampere `cp.async` ring where steady-state `cp.async.cg` issues
/// are interleaved inside `emit_compute_interleaved` while keeping one `cp.async.commit_group` and
/// one loop back-edge (`stages >= 3 && refills`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pipelined_mma_sync_k_loop_interleaved<FWarm, FPrep, FCompute>(
    body: &mut Vec<String>,
    stages: u32,
    stage_stride: u32,
    kt_reg: &str,
    tag: &str,
    mut emit_warm_stage: FWarm,
    mut emit_steady_prep: FPrep,
    mut emit_compute_interleaved: FCompute,
) -> RingSkeleton
where
    FWarm: FnMut(&mut Vec<String>, &str, &str, &str),
    FPrep: FnMut(&mut Vec<String>, &str, &str, &str),
    FCompute: FnMut(&mut Vec<String>, &str, &str),
{
    debug_assert!(stages >= 3);
    let prefill = stages - 1;
    let ring = RingSkeleton {
        tag: tag.into(),
        stages,
        stride: stage_stride,
        kt: kt_reg.into(),
        refills: true,
        interleaved: true,
    };
    emit_single_loop_ring_init(body, kt_reg, tag, prefill);
    body.push(format!("@%p_kdone bra L_WARM_{tag};"));
    cute::emit_cp_async_wait(body, stages - 2);
    body.extend([
        "bar.sync 0;".into(),
        format!("setp.lt.u32 %p_pref, %r_pk, {kt_reg};"),
        format!("mad.lo.u32 %r_psbase, %r_pstage, {stage_stride}, %r_smem;"),
    ]);
    emit_steady_prep(body, "%r_pk", "%r_psbase", &format!("{tag}_S"));
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    emit_compute_interleaved(body, "%r_kidx", "%r_sbase");
    emit_ring_wrap_inc(body, "%r_stage", stages);
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        format!("bra L_REF_COM_{tag};"),
        format!("L_WARM_{tag}:"),
        format!("setp.lt.u32 %p_pref, %r_pk, {kt_reg};"),
        format!("@!%p_pref bra L_REF_COM_{tag};"),
        format!("mad.lo.u32 %r_psbase, %r_pstage, {stage_stride}, %r_smem;"),
    ]);
    emit_warm_stage(body, "%r_pk", "%r_psbase", &format!("{tag}_W"));
    body.push(format!("L_REF_COM_{tag}:"));
    cute::emit_cp_async_commit(body);
    emit_ring_wrap_inc(body, "%r_pstage", stages);
    body.extend([
        "add.u32 %r_pk, %r_pk, 1;".into(),
        format!("setp.lt.u32 %p_kdone, %r_kidx, {kt_reg};"),
        format!("@%p_kdone bra L_K_LOOP_{tag};"),
        format!("L_K_DONE_{tag}:"),
        "bar.sync 0;".into(),
    ]);
    ring
}

pub(crate) fn emit_pipelined_mma_sync_k_loop<FIssue, FCompute>(
    body: &mut Vec<String>,
    stages: u32,
    stage_stride: u32,
    (kt_reg, steps): (&str, Option<u32>),
    tag: &str,
    mut emit_issue_stage: FIssue,
    mut emit_compute_stage: FCompute,
) -> RingSkeleton
where
    FIssue: FnMut(&mut Vec<String>, &str, &str, &str, &str),
    FCompute: FnMut(&mut Vec<String>, &str, &str),
{
    // A ring as deep as the launch's steps where they are known (`steps`, a depth its ABI pins): slots past them would
    // only hold the empty groups the waits count, so each wait drains more than the step it reads.
    let stages = steps.map_or(stages, |kt| stages.min(kt.max(1)));
    // Whether the loop issues the steps past those its prologue issued: never where its prologue's reach them all.
    let refills = steps.is_none_or(|kt| kt > stages);
    let ring = RingSkeleton {
        tag: tag.into(),
        stages,
        stride: stage_stride,
        kt: kt_reg.into(),
        refills,
        interleaved: false,
    };
    if stages >= 3 && refills {
        // Single-loop CUTLASS `S - 1` overlapped ring: warms up `stages - 1` slots without waiting, then
        // runs one `bar.sync 0` per K-step (`wait_group (stages - 2); bar.sync 0; issue(k + S - 1); compute(k)`).
        // Keeping one `cp.async.commit_group` and one back-edge ensures all `stages` slots form one ring
        // across every runtime K depth (`kt >= 1`), with `>= 2` loads in flight and all `stages` live.
        let prefill = stages - 1;
        emit_single_loop_ring_init(body, kt_reg, tag, prefill);
        body.push(format!("@%p_kdone bra L_ISSUE_{tag};"));
        cute::emit_cp_async_wait(body, stages - 2);
        body.push("bar.sync 0;".into());
        body.push(format!("L_ISSUE_{tag}:"));
        body.push(format!("setp.lt.u32 %p_pref, %r_pk, {kt_reg};"));
        body.push(format!("@!%p_pref bra L_REF_COM_{tag};"));
        body.push(format!("mad.lo.u32 %r_psbase, %r_pstage, {stage_stride}, %r_smem;"));
        emit_issue_stage(body, "%r_pk", "%r_psbase", "%r_pbar", &format!("{tag}_M"));
        body.push(format!("L_REF_COM_{tag}:"));
        cute::emit_cp_async_commit(body);
        emit_ring_wrap_inc(body, "%r_pstage", stages);
        body.push("add.u32 %r_pk, %r_pk, 1;".into());
        body.push(format!("@%p_kdone bra L_K_NEXT_{tag};"));
        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        emit_compute_stage(body, "%r_kidx", "%r_sbase");
        emit_ring_wrap_inc(body, "%r_stage", stages);
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push(format!("L_K_NEXT_{tag}:"));
        body.push(format!("setp.lt.u32 %p_kdone, %r_kidx, {kt_reg};"));
        body.push(format!("@%p_kdone bra L_K_LOOP_{tag};"));
        body.push(format!("L_K_DONE_{tag}:"));
        body.push("bar.sync 0;".into());
        return ring;
    }
    if stages > 1 {
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_pstage, 0;".into());
        body.push("mov.u32 %r_pk, 0;".into());
        body.push(format!("L_PRE_{tag}:"));
        body.push(format!("setp.ge.u32 %p_kdone, %r_pk, {stages};"));
        body.push(format!("@%p_kdone bra L_PRE_DONE_{tag};"));
        body.push(format!("setp.lt.u32 %p_pref, %r_pk, {kt_reg};"));
        body.push(format!("@!%p_pref bra L_PRE_COM_{tag};"));
        body.push(format!("mad.lo.u32 %r_psbase, %r_pstage, {stage_stride}, %r_smem;"));
        emit_issue_stage(body, "%r_pk", "%r_psbase", "%r_pbar", &format!("{tag}_P"));
        body.push(format!("L_PRE_COM_{tag}:"));
        cute::emit_cp_async_commit(body);
        body.push("add.u32 %r_pstage, %r_pstage, 1;".into());
        body.push("add.u32 %r_pk, %r_pk, 1;".into());
        body.push(format!("bra L_PRE_{tag};"));
        body.push(format!("L_PRE_DONE_{tag}:"));

        body.push("mov.u32 %r_kidx, 0;".into());
        body.push(format!("L_K_LOOP_{tag}:"));
        body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {kt_reg};"));
        body.push(format!("@%p_kdone bra L_K_DONE_{tag};"));
        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        cute::emit_cp_async_wait(body, stages - 1);
        body.push("bar.sync 0;".into());
        emit_compute_stage(body, "%r_kidx", "%r_sbase");
        emit_slot_release(body, false);
        if refills {
            body.push(format!("add.u32 %r_pk, %r_kidx, {stages};"));
            body.push(format!("setp.lt.u32 %p_pref, %r_pk, {kt_reg};"));
            body.push(format!("@!%p_pref bra L_REF_COM_{tag};"));
            emit_issue_stage(body, "%r_pk", "%r_sbase", "%r_pbar", &format!("{tag}_M"));
            body.push(format!("L_REF_COM_{tag}:"));
        }
        cute::emit_cp_async_commit(body);
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push(format!("bra L_K_LOOP_{tag};"));
        body.push(format!("L_K_DONE_{tag}:"));
        return ring;
    }
    body.push("mov.u32 %r_kidx, 0;".into());
    body.push(format!("L_K_LOOP_{tag}:"));
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {kt_reg};"));
    body.push(format!("@%p_kdone bra L_K_DONE_{tag};"));
    body.push(format!("mad.lo.u32 %r_psbase, %r_stage, {stage_stride}, %r_smem;"));
    emit_issue_stage(body, "%r_kidx", "%r_psbase", "%r_pbar", &format!("{tag}_S"));
    cute::emit_cp_async_commit(body);
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    cute::emit_cp_async_wait(body, 0);
    body.push("bar.sync 0;".into());
    emit_compute_stage(body, "%r_kidx", "%r_sbase");
    emit_slot_release(body, false);
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push(format!("bra L_K_LOOP_{tag};"));
    body.push(format!("L_K_DONE_{tag}:"));
    ring
}

/// Mode C: a warp-specialized mbarrier ring, copying warps beside multiplying ones (`sm_80`'s `cp.async` copiers,
/// `sm_120a`'s TMA producer and gathered-`A` stagers, or Hopper's TMA producer and gathered-rows copiers beside its
/// `wgmma` consumers): `stages` slots `stride` bytes apart from `%r_smem`, each with
/// its full barrier among the 8-byte mbarriers from `full` (complete once its stage is written) and its empty one from
/// `empty` (the consumers' arrival frees it). Each side walks the launch's K steps (`%r_kt`) with its own `%r_stage` and
/// `%r_par`, which start at zero before its walk ([`WsRing::start`]), waiting with `wait` (`try_wait.parity`, or
/// Ampere's `test_wait`) and arriving with `arrive`. Where two consumer warpgroups take the tiles in `turns`, the side
/// fills or drains its turn's own full barriers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WsRing<'a> {
    pub stages: u32,
    pub stride: u32,
    pub full: &'a str,
    pub empty: &'a str,
    pub wait: &'a str,
    pub arrive: &'a str,
    pub cluster_peer: Option<(&'a str, bool)>,
    pub turns: Option<Turns<'a>>,
}

/// Two consumer warpgroups taking a ring's tiles in turns (ping-pong): turn `t`, the tile count in `counter` (the
/// producer's, or a consumer's own, which starts at its warpgroup and steps by two), is warpgroup `t % 2`'s, whose slots
/// fill on that warpgroup's full barriers, `full[t % 2]`, selected into the ring's `full` register as the turn starts
/// ([`Turns::select`]). Both share the empty barriers. A consumer keeps each slot's phase apart, as bit `s` of
/// `%r_fpar_mask` (started at zero before its tiles, [`Turns::start`]; a 32-bit mask, so 32 slots at most), and starts
/// each turn by advancing past the steps of the other warpgroup's intervening turn. Split-K turns may
/// have different lengths, including zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Turns<'a> {
    pub counter: &'a str,
    /// Split count and CTA work stride when successive turns can have different lengths.
    pub splits: Option<(u32, u32)>,
    pub full: [&'a str; 2],
}

/// A staged ring's raw slots (`Staging`), one beside each stage: `rows`' barriers complete once a slot's rows have
/// come (the fetching lanes' copies and their notes), `moved`'s once the settling threads have moved them on, where
/// the fetching lanes wait for that and not for the stage to be read (`Staging::waits_for_slots`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawSlots<'a> {
    pub rows: &'a str,
    pub moved: Option<&'a str>,
}

/// What a staged ring's fetching lanes wait for before they overwrite a raw slot: its rows moved on, or, where TMA
/// loads the stage's other operands beside them, the stage read, thread 0 then expecting the loads' `bytes` on the
/// stage's full barrier and `load`ing the step there (given the step's index, the stage's base and the barrier's
/// register).
pub(crate) enum Fetched<L> {
    Alone,
    BesideTma { bytes: u32, load: L },
}

/// Steps of one K split. The first K % splits partitions take one extra.
pub(crate) fn split_steps(body: &mut Vec<String>, index: &str, dst: &str) {
    body.push(format!("setp.lt.u32 %p_kempty, {index}, %r_krem;"));
    body.push(format!("selp.u32 {dst}, 1, 0, %p_kempty;"));
    body.push(format!("add.u32 {dst}, {dst}, %r_kper;"));
}

impl Turns<'_> {
    /// A consumer's slot phases at the start of its tiles: every slot at phase 0.
    pub(crate) fn start(body: &mut Vec<String>) {
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_fpar_mask, 0;".into());
    }

    /// The turn's full barriers into the register `full`: its warpgroup's, `self.full[counter % 2]`.
    pub(crate) fn select(&self, body: &mut Vec<String>, full: &str) {
        body.push(format!("and.b32 %r_owner, {}, 1;", self.counter));
        body.push("setp.eq.u32 %p_owner, %r_owner, 1;".into());
        body.push(format!("selp.u32 {full}, {}, {}, %p_owner;", self.full[1], self.full[0]));
    }
}

/// How a producer's stage completes its slot's full barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arrival<'a> {
    /// Its TMA loads complete the `u32` bytes of transactions its one producing thread expects of the barrier first.
    Transactions(u32),
    /// Its threads' `cp.async` copies each arrive once they land (`arrive`, the spelling given, `.noinc`), then each
    /// thread does. Where the tensor cores read the slot through the async proxy (`proxied`, Hopper's `wgmma`), a proxy
    /// fence comes before the copies, after those reads of the slot's last stage, and another between the copies'
    /// arrival and the thread's own, after what the thread wrote itself.
    Copies { arrive: &'a str, proxied: bool },
}

impl<'a> WsRing<'a> {
    /// A ring of `stages` slots `stride` bytes apart, its barriers from `full` and `empty`, whose sides wait with
    /// `try_wait.parity.acquire` and arrive with `arrive.release` (`sm_90` and later).
    pub(crate) const fn acquiring(stages: u32, stride: u32, full: &'a str, empty: &'a str) -> Self {
        Self {
            stages,
            stride,
            full,
            empty,
            wait: "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
            arrive: "mbarrier.arrive.release.cta.shared::cta.b64 _,",
            cluster_peer: None,
            turns: None,
        }
    }

    /// A 2-CTA Hopper cluster ring whose sides acquire across the cluster and whose consumers free
    /// their own CTA's empty barrier plus the peer CTA's (`peer` register, `%r_rank ^ 1`) via
    /// `mapa.shared::cluster` — symmetrically for peer-sliced multicast (`leader_only_empty = false`)
    /// or from rank 1 (`%p_peer`) to leader rank 0 alone (`leader_only_empty = true`) when only rank 0
    /// issues multicast B loads (PTX §9.7.15.16.5.1).
    pub(crate) const fn acquiring_cluster(
        stages: u32,
        stride: u32,
        full: &'a str,
        empty: &'a str,
        peer: &'a str,
        leader_only_empty: bool,
    ) -> Self {
        Self {
            stages,
            stride,
            full,
            empty,
            wait: "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64",
            arrive: "mbarrier.arrive.release.cta.shared::cta.b64 _,",
            cluster_peer: Some((peer, leader_only_empty)),
            turns: None,
        }
    }

    /// The ring as a side whose tiles go to two consumer warpgroups in `turns` sees it: its full barriers the turn's,
    /// selected into `self.full`.
    pub(crate) const fn taking_turns(self, turns: Turns<'a>) -> Self {
        Self { turns: Some(turns), ..self }
    }
}

impl WsRing<'_> {
    /// The side's counters at the start of its walk: slot 0, phase 0.
    pub(crate) fn start(body: &mut Vec<String>) {
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_par, 0;".into());
    }

    /// One step along the ring: the next slot, and the next phase where the slots wrap.
    fn step(&self, body: &mut Vec<String>) {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", self.stages));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    }

    /// The head of the consumers' walk of the K steps (loop `L_WS_CK`): the step's slot base and full barrier, and the
    /// wait for that barrier at the side's phase. A consumer taking turns first selects its turn's full barriers and
    /// starts at the slot of the turn's first step, and waits at the slot's own phase (its bit of `%r_fpar_mask`).
    fn consume_head(&self, body: &mut Vec<String>) {
        if let Some(turns) = &self.turns {
            turns.select(body, self.full);
            body.push(format!("setp.ne.u32 %p_wrap, {}, 0;", turns.counter));
            let steps = if let Some((splits, stride)) = turns.splits {
                // Turn zero ignores the predecessor. Every subsequent turn
                // follows the split one work stride behind this one.
                body.push(format!("sub.u32 %r_tkt, %r_work_idx, {stride};"));
                body.push(format!("rem.u32 %r_tkt, %r_tkt, {splits};"));
                split_steps(body, "%r_tkt", "%r_tkt");
                "%r_tkt"
            } else {
                "%r_kt"
            };
            body.push(format!("rem.u32 %r_tkt, {steps}, {};", self.stages));
            body.push("@%p_wrap add.u32 %r_stage, %r_stage, %r_tkt;".into());
            body.push(format!("rem.u32 %r_stage, %r_stage, {};", self.stages));
        }
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push("L_WS_CK:".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push("@%p_kdone bra L_WS_CK_DONE;".into());
        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {}, %r_smem;", self.stride));
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push(format!("add.u32 %r_fbar, {}, %r_boff;", self.full));
        if self.turns.is_some() {
            body.push("shr.u32 %r_par, %r_fpar_mask, %r_stage;".into());
            body.push("and.b32 %r_par, %r_par, 1;".into());
        }
        body.push("L_WS_SPIN_F:".into());
        body.push(format!("{} %p_wait, [%r_fbar], %r_par;", self.wait));
        body.push("@!%p_wait bra L_WS_SPIN_F;".into());
    }

    /// The tail of the consumers' walk: the next slot and step. A consumer taking turns flips the phase of the slot it
    /// leaves, and no other.
    fn consume_tail(&self, body: &mut Vec<String>) {
        if self.turns.is_some() {
            body.push("mov.u32 %r_bit, 1;".into());
            body.push("shl.b32 %r_bit, %r_bit, %r_stage;".into());
            body.push("xor.b32 %r_fpar_mask, %r_fpar_mask, %r_bit;".into());
            body.push("add.u32 %r_stage, %r_stage, 1;".into());
            body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", self.stages));
            body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        } else {
            self.step(body);
        }
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push("bra L_WS_CK;".into());
        body.push("L_WS_CK_DONE:".into());
    }

    /// The consumers' arrival on their CTA's empty barrier that frees the slot whose barrier lies `at` (a register) past
    /// the empty ones, where `guard` holds (`""` always, else a predicate's guard and a space).
    fn free_slot(&self, body: &mut Vec<String>, at: &str, guard: &str) {
        body.push(format!("{guard}add.u32 %r_fbar, {}, {at};", self.empty));
        body.push(format!("{guard}{} [%r_fbar];", self.arrive));
    }

    /// Once-per-warpgroup arrival freeing the WGMMA slot at `at`, guarded by `pred` (`%p_rel` or `%p_held`, which
    /// holds only on thread `%r_twg == 0` of each consumer warpgroup), plus the cluster peer CTA's empty barrier
    /// symmetrically when peer-sliced or from rank 1 (`%p_peer`) to leader rank 0 when leader-only multicast.
    fn free_wgmma_slot(&self, body: &mut Vec<String>, at: &str, pred: &str) {
        body.push(format!("@{pred} add.u32 %r_fbar, {}, {at};", self.empty));
        body.push(format!("@{pred} {} [%r_fbar];", self.arrive));
        if let Some((peer, leader_only)) = self.cluster_peer {
            let remote_pred = if leader_only {
                body.push(format!("and.pred %p_wrap, {pred}, %p_peer;"));
                "%p_wrap"
            } else {
                pred
            };
            body.push(format!("@{remote_pred} cvt.u64.u32 %rd_pbar, %r_fbar;"));
            body.push(format!("@{remote_pred} mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, {peer};"));
            // Relaxed cluster arrive: WGMMA only read SMEM through the async proxy (already ordered
            // by `wgmma.wait_group`); `.release.cluster` compiles to `MEMBAR.ALL.GPU` and drains
            // the producer warp's in-flight bulk TMA copies every K-step.
            body.push(format!(
                "@{remote_pred} mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%rd_pbar];"
            ));
        }
    }

    /// The consumers' walk of the K steps (loop `L_WS_CK`): each step waits for its slot's full barrier at its phase,
    /// `compute`s its stage (given the step's index and the slot's base, `%r_kidx` and `%r_sbase`), then frees the slot:
    /// a proxy fence first where the slot's next stage is written by TMA (`async_writes`), the consumers' barrier, and
    /// thread 0's arrival on its empty barrier.
    pub(crate) fn consume<F: FnOnce(&mut Vec<String>, &str, &str)>(
        &self,
        body: &mut Vec<String>,
        async_writes: bool,
        compute: F,
    ) -> Ring {
        let (id, threads) = CONSUMERS;
        self.consume_head(body);
        compute(body, "%r_kidx", "%r_sbase");
        if async_writes {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push(format!("barrier.sync {id}, {threads};"));
        body.push("@!%p_t0 bra L_WS_SKIP_E;".into());
        self.free_slot(body, "%r_boff", "");
        body.push("L_WS_SKIP_E:".into());
        self.consume_tail(body);
        self.side(WsRole::Consumer(Consumed::Synchronously { async_writes }))
    }

    /// The consumers' walk of the K steps as Hopper's tensor cores take them (`wgmma`, loop `L_WS_CK`), whose products
    /// only add to their accumulators: each step waits for its slot's full barrier at its phase, fences the async proxy
    /// where producers wrote the slot through the generic one (`copied`, `cp.async`'s gathered rows), and issues
    /// `multiply`'s asynchronous products of the slot (given `%r_kidx` and `%r_sbase`) between `wgmma.fence` and their
    /// commit. Where the ring has a slot past the one a step reads and the one its producer loads, they stay in flight
    /// while the next step's issue, so the tensor cores never wait for a step's barrier: each step waits until only its
    /// own products are pending and frees the slot of the step before (its barrier's offset kept in `%r_hoff`), every
    /// consumer thread arriving on its empty barrier, and the walk's last slot is freed once all have landed, past its
    /// loop. A ring of two slots frees each as [`Self::consume_wgmma_read`] does: the slot it held would leave its
    /// producer no slot to load ahead; and so does a walk of one step where its ABI pins its steps (`steps`).
    fn consume_wgmma_step<M>(&self, body: &mut Vec<String>, copied: bool, wait_pending: u32, multiply: M)
    where
        M: FnOnce(&mut Vec<String>, &str, &str),
    {
        self.consume_head(body);
        if copied {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        cute::emit_wgmma_fence(body);
        multiply(body, "%r_kidx", "%r_sbase");
        cute::emit_wgmma_commit(body);
        cute::emit_wgmma_wait(body, wait_pending);
    }

    pub(crate) fn consume_wgmma<M>(
        &self,
        body: &mut Vec<String>,
        copied: bool,
        steps: Option<u32>,
        multiply: M,
    ) -> Ring
    where
        M: FnOnce(&mut Vec<String>, &str, &str),
    {
        if self.stages < 3 || steps.is_some_and(|kt| kt < 2) {
            return self.consume_wgmma_read(body, copied, multiply, |_, _| {});
        }
        self.consume_wgmma_step(body, copied, 1, multiply);
        self.free_held(body, "%r_kidx");
        body.push("mov.u32 %r_hoff, %r_boff;".into());
        self.consume_tail(body);
        cute::emit_wgmma_wait(body, 0);
        self.free_held(body, "%r_kt");
        self.side(WsRole::Consumer(Consumed::Wgmma { copied, in_flight: true }))
    }

    /// Per-warpgroup arrival on the empty barrier of the slot a walk holds (`%r_hoff`), where `steps`, the steps it
    /// has taken, is not 0 and this thread is a warpgroup signaling lane (`%p_rel`).
    fn free_held(&self, body: &mut Vec<String>, steps: &str) {
        body.push(format!("setp.ne.u32 %p_held, {steps}, 0;"));
        body.push("and.pred %p_held, %p_held, %p_rel;".into());
        self.free_wgmma_slot(body, "%r_hoff", "%p_held");
    }

    /// The consumers' walk of the K steps as Hopper's tensor cores take them (`wgmma`, loop `L_WS_CK`), whose products
    /// a stage reads as each step's land: each step waits for its slot's full barrier at its phase, fences the async
    /// proxy where producers wrote the slot through the generic one (`copied`), issues `multiply`'s asynchronous
    /// products of the slot (given `%r_kidx` and `%r_sbase`) between `wgmma.fence` and their commit, waits for them to
    /// have read it, and frees it once per warpgroup per destination CTA (`%p_rel`). Then `after` (given `%r_kidx`)
    /// does what the step's products leave to its registers alone, the slot already free.
    pub(crate) fn consume_wgmma_read<M, A>(&self, body: &mut Vec<String>, copied: bool, multiply: M, after: A) -> Ring
    where
        M: FnOnce(&mut Vec<String>, &str, &str),
        A: FnOnce(&mut Vec<String>, &str),
    {
        self.consume_wgmma_step(body, copied, 0, multiply);
        self.free_wgmma_slot(body, "%r_boff", "%p_rel");
        after(body, "%r_kidx");
        self.consume_tail(body);
        self.side(WsRole::Consumer(Consumed::Wgmma { copied, in_flight: false }))
    }

    /// A staged ring's fetching lanes' walk of the K steps (loop `k_loop`, leaving to `done`; this ring the stages'):
    /// each step waits until its raw slot is free (`raw.moved`'s barrier, or where TMA loads beside, this ring's
    /// empty one) at the phase before the settling threads' (its first lap passes at once), has TMA's loads expected
    /// and issued where `fetched` says, then `copy`s the step's rows into the raw slot (given the step's index and the
    /// stage's base) and arrives on its rows barrier as the copies land, then once for the lanes' notes. `role` names
    /// its labels (`L_<role>_SPIN_E`, `L_<role>_ISSUED`).
    pub(crate) fn fetch_staged<L, C>(
        &self,
        body: &mut Vec<String>,
        (role, k_loop, done): (&str, &str, &str),
        raw: RawSlots<'_>,
        fetched: Fetched<L>,
        copy: C,
    ) -> Ring
    where
        L: FnOnce(&mut Vec<String>, &str, &str, &str),
        C: FnOnce(&mut Vec<String>, &str, &str),
    {
        if let Some(turns) = &self.turns {
            turns.select(body, self.full);
        }
        let free = match &fetched {
            Fetched::Alone => raw.moved.unwrap_or(self.empty),
            Fetched::BesideTma { .. } => self.empty,
        };
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push(format!("{k_loop}:"));
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push(format!("@%p_kdone bra {done};"));
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push(format!("add.u32 %r_pbar, {free}, %r_boff;"));
        body.push("xor.b32 %r_epar, %r_par, 1;".into());
        body.push(format!("L_{role}_SPIN_E:"));
        body.push(format!("{} %p_wait, [%r_pbar], %r_epar;", self.wait));
        body.push(format!("@!%p_wait bra L_{role}_SPIN_E;"));
        body.push(format!("mad.lo.u32 %r_psbase, %r_stage, {}, %r_smem;", self.stride));
        let beside = match fetched {
            Fetched::Alone => None,
            Fetched::BesideTma { bytes, load } => {
                body.push(format!("add.u32 %r_pbar, {}, %r_boff;", self.full));
                body.push("setp.lt.u32 %p_wrap, %r_tid, 32;".into());
                body.push(format!("@!%p_wrap bra L_{role}_ISSUED;"));
                body.push("bar.warp.sync 0xffffffff;".into());
                body.push("elect.sync _|%p_wrap, 0xffffffff;".into());
                body.push(format!("@!%p_wrap bra L_{role}_ISSUED;"));
                body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_pbar], {bytes};"));
                load(body, "%r_kidx", "%r_psbase", "%r_pbar");
                body.push(format!("L_{role}_ISSUED:"));
                body.push("bar.warp.sync 0xffffffff;".into());
                Some(bytes)
            }
        };
        copy(body, "%r_kidx", "%r_psbase");
        body.push(format!("add.u32 %r_pbar, {}, %r_boff;", raw.rows));
        body.push("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_pbar];".into());
        body.push(format!("{} [%r_pbar];", self.arrive));
        self.step(body);
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push(format!("bra {k_loop};"));
        self.side(WsRole::Fetch {
            role: role.into(),
            k_loop: k_loop.into(),
            done: done.into(),
            rows: raw.rows.into(),
            free: free.into(),
            beside,
        })
    }

    /// A staged ring's settling threads' walk of the K steps (loop `k_loop`, leaving to `done`; this ring the
    /// stages'): each step waits until its raw slot's rows have come, at its phase, and where the fetching lanes wait
    /// for the rows to move on (`raw.moved`) and not for the stage to be read, until the stage has been, at the phase
    /// before; fences the async proxy (the tensor cores read the stage last), `settle`s the rows into the stage (given
    /// the step's index and the stage's base), fences again (the tensor cores read them next), gives the raw slot back
    /// where it is waited for, and every thread arrives on the stage's full barrier. `role` names its labels
    /// (`L_<role>_SPIN_R`, `L_<role>_SPIN_E`).
    pub(crate) fn settle_staged<S>(
        &self,
        body: &mut Vec<String>,
        (role, k_loop, done): (&str, &str, &str),
        raw: RawSlots<'_>,
        settle: S,
    ) -> Ring
    where
        S: FnOnce(&mut Vec<String>, &str, &str),
    {
        if let Some(turns) = &self.turns {
            turns.select(body, self.full);
        }
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push(format!("{k_loop}:"));
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push(format!("@%p_kdone bra {done};"));
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push(format!("add.u32 %r_fbar, {}, %r_boff;", raw.rows));
        body.push(format!("L_{role}_SPIN_R:"));
        body.push(format!("{} %p_wait, [%r_fbar], %r_par;", self.wait));
        body.push(format!("@!%p_wait bra L_{role}_SPIN_R;"));
        if raw.moved.is_some() {
            body.push(format!("add.u32 %r_pbar, {}, %r_boff;", self.empty));
            body.push("xor.b32 %r_epar, %r_par, 1;".into());
            body.push(format!("L_{role}_SPIN_E:"));
            body.push(format!("{} %p_wait, [%r_pbar], %r_epar;", self.wait));
            body.push(format!("@!%p_wait bra L_{role}_SPIN_E;"));
        }
        body.push("fence.proxy.async.shared::cta;".into());
        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {}, %r_smem;", self.stride));
        settle(body, "%r_kidx", "%r_sbase");
        body.push("fence.proxy.async.shared::cta;".into());
        if let Some(moved) = raw.moved {
            body.push(format!("add.u32 %r_pbar, {moved}, %r_boff;"));
            body.push(format!("{} [%r_pbar];", self.arrive));
        }
        body.push(format!("add.u32 %r_fbar, {}, %r_boff;", self.full));
        body.push(format!("{} [%r_fbar];", self.arrive));
        self.step(body);
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push(format!("bra {k_loop};"));
        self.side(WsRole::Settle {
            role: role.into(),
            k_loop: k_loop.into(),
            done: done.into(),
            rows: raw.rows.into(),
            moved: raw.moved.map(Into::into),
        })
    }

    fn side(&self, role: WsRole) -> Ring {
        Ring::WarpSpecialized(Box::new(WsSide {
            stages: self.stages,
            stride: self.stride,
            full: self.full.into(),
            empty: self.empty.into(),
            wait: self.wait.into(),
            arrive: self.arrive.into(),
            cluster_peer: self.cluster_peer.map(|(p, leader_only)| (p.into(), leader_only)),
            turns: self
                .turns
                .map(|turns| Box::new(OwnedTurns {
                    counter: turns.counter.into(),
                    splits: turns.splits,
                    full: turns.full.map(Into::into),
                })),
            role,
        }))
    }

    /// A producer's walk of the K steps (loop `k_loop`, leaving to `done`): each step waits for its slot's empty
    /// barrier at the phase before the consumers' (its first lap passes at once), then `issue`s its stage into the slot
    /// (given the step's index, the slot's base and the barrier register, `%r_kidx`, `%r_psbase`, `%r_pbar`; for
    /// `Transactions` the slot's full barrier, which the loads complete, for `Copies` still its empty one), and
    /// completes the slot's full barrier as `arrival` does. `role` names its spin (`L_<role>_SPIN_E`). A producer whose
    /// tiles go to consumers in turns first selects its turn's full barriers.
    pub(crate) fn produce<F: FnOnce(&mut Vec<String>, &str, &str, &str)>(
        &self,
        body: &mut Vec<String>,
        (role, k_loop, done): (&str, &str, &str),
        arrival: Arrival<'_>,
        issue: F,
    ) -> Ring {
        if let Some(turns) = &self.turns {
            turns.select(body, self.full);
        }
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push(format!("{k_loop}:"));
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push(format!("@%p_kdone bra {done};"));
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push(format!("add.u32 %r_pbar, {}, %r_boff;", self.empty));
        body.push("xor.b32 %r_epar, %r_par, 1;".into());
        body.push(format!("L_{role}_SPIN_E:"));
        body.push(format!("{} %p_wait, [%r_pbar], %r_epar;", self.wait));
        body.push(format!("@!%p_wait bra L_{role}_SPIN_E;"));
        body.push(format!("mad.lo.u32 %r_psbase, %r_stage, {}, %r_smem;", self.stride));
        match arrival {
            Arrival::Transactions(bytes) => {
                body.push(format!("add.u32 %r_pbar, {}, %r_boff;", self.full));
                body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_pbar], {bytes};"));
                issue(body, "%r_kidx", "%r_psbase", "%r_pbar");
            }
            Arrival::Copies { arrive, proxied } => {
                if proxied {
                    body.push("fence.proxy.async.shared::cta;".into());
                }
                issue(body, "%r_kidx", "%r_psbase", "%r_pbar");
                body.push(format!("add.u32 %r_pbar, {}, %r_boff;", self.full));
                body.push(format!("{arrive} [%r_pbar];"));
                if proxied {
                    body.push("fence.proxy.async.shared::cta;".into());
                }
                body.push(format!("{} [%r_pbar];", self.arrive));
            }
        }
        self.step(body);
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push(format!("bra {k_loop};"));
        let arrival = match arrival {
            Arrival::Transactions(bytes) => OwnedArrival::Transactions(bytes),
            Arrival::Copies { arrive, proxied } => OwnedArrival::Copies { arrive: arrive.into(), proxied },
        };
        self.side(WsRole::Producer { role: role.into(), k_loop: k_loop.into(), done: done.into(), arrival })
    }
}

/// Emits coalesced 16-byte `st.global.v4` stores (or 8-byte `st.global.v2.b32` for 8-col `F8E4M3`,
/// or `red.global.add.v4.f32` reductions on `sm_90+` when `dense_split_k && vec_red`) for a
/// contiguous block of `n_cols` post-epilogue FP32 values in `regs` (`F32`, `Bf16`, `F16`,
/// `F8E4M3`) when the row is in bounds and the target address is aligned with columns in bounds;
/// falls back cleanly to scalar `emit_epilogue_store_f32` / `red.global.add.f32` for partial edge
/// columns or unaligned rows.
/// Packs `4 * n_words` FP32 registers in `regs` into `%r_pk0..%r_pk{n_words-1}` as E4M3x4 words.
fn emit_pack_f8e4m3_words(body: &mut Vec<String>, regs: &[String], n_words: usize) {
    for p in 0..n_words {
        body.push(format!(
            "cvt.rn.satfinite.e4m3x2.f32 %h0, {}, {};",
            regs[4 * p + 1],
            regs[4 * p]
        ));
        body.push(format!(
            "cvt.rn.satfinite.e4m3x2.f32 %h1, {}, {};",
            regs[4 * p + 3],
            regs[4 * p + 2]
        ));
        body.push(format!("mov.b32 %r_pk{p}, {{%h0, %h1}};"));
    }
}

/// Computes `%r_tcol` from `%r_wbase`, optional `%r_ch_off`, and compile-time column offset `c`.
fn emit_tcol_chunk_addr(body: &mut Vec<String>, multi_chunk: bool, c: u32) {
    if multi_chunk {
        body.push("add.u32 %r_tcol, %r_wbase, %r_ch_off;".into());
        if c > 0 {
            body.push(format!("add.u32 %r_tcol, %r_tcol, {c};"));
        }
    } else if c == 0 {
        body.push("mov.u32 %r_tcol, %r_wbase;".into());
    } else {
        body.push(format!("add.u32 %r_tcol, %r_wbase, {c};"));
    }
}

/// Computes wrap-free remaining columns `%r_gcol = min(tile_n, %r_K - %r_kbase)` for empty TGMM
/// zero-fill, branching to `exit_label` when `%r_kbase >= %r_K`.
pub(crate) fn emit_tgmm_empty_col_limit(body: &mut Vec<String>, tile_n: u32, exit_label: &str) {
    body.push("setp.lt.u32 %p_col_ok, %r_kbase, %r_K;".into());
    body.push(format!("@!%p_col_ok bra {exit_label};"));
    body.push("sub.u32 %r_gcol, %r_K, %r_kbase;".into());
    body.push(format!("min.u32 %r_gcol, %r_gcol, {tile_n};"));
}

/// Tests whether `%r_ch + v4_step <= %r_gcol` for empty TGMM vectorized zero-fill, branching to
/// `fallback_label` when fewer than `v4_step` columns remain.
pub(crate) fn emit_tgmm_empty_v4_check(
    body: &mut Vec<String>,
    v4_step: u32,
    fallback_label: &str,
) {
    body.push(format!("add.u32 %r_tmp, %r_ch, {v4_step};"));
    body.push("setp.gt.u32 %p_v, %r_tmp, %r_gcol;".into());
    body.push(format!("@%p_v bra {fallback_label};"));
}

/// Issues one `tcgen05.ld.sync.aligned.32x32b.x{32|16|8|4}` sequence filling `regs` without waiting.
fn emit_tcgen05_ld_issue(
    body: &mut Vec<String>,
    regs: &[String],
    mut set_tcol: impl FnMut(&mut Vec<String>, u32),
) {
    let width = regs.len() as u32;
    let mut c = 0u32;
    while c < width {
        let rem = width - c;
        let step = if rem >= 32 {
            32u32
        } else if rem >= 16 {
            16u32
        } else if rem >= 8 {
            8u32
        } else {
            4u32
        };
        set_tcol(body, c);
        let slice: Vec<&str> = regs[c as usize..(c + step) as usize].iter().map(String::as_str).collect();
        cute::emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &slice, "%r_tcol");
        c += step;
    }
}

/// Emits one `tcgen05.ld.sync.aligned.32x32b.x{32|16|8|4}` sequence filling `regs` and waits once.
fn emit_tcgen05_ld_regs(
    body: &mut Vec<String>,
    regs: &[String],
    set_tcol: impl FnMut(&mut Vec<String>, u32),
) {
    emit_tcgen05_ld_issue(body, regs, set_tcol);
    cute::emit_tcgen05_wait_ld(body);
}

/// Emits a 2-bank double-buffered `tcgen05.ld` epilogue loop (`n_chunks >= 2`,
/// `ep_tile_n == n_chunks * chunk`): overlaps chunk `c + 1`'s `tcgen05.ld` behind chunk `c`'s store
/// for `c < n_chunks - 2`, drains the final two chunks into both banks, calls `on_tmem_released`
/// immediately after the final `tcgen05.wait::ld` (`OverlapRule::ReleaseBeforeStore` compliant),
/// and stores both final chunks after TMEM is released so the next tile's MMA starts two chunks earlier.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_dbuf_drain<FRelease, FStore>(
    body: &mut Vec<String>,
    ep_tile_n: u32,
    chunk: u32,
    col_base_reg: &str,
    tag: &str,
    mut on_tmem_released: FRelease,
    mut emit_store: FStore,
) where
    FRelease: FnMut(&mut Vec<String>),
    FStore: FnMut(&mut Vec<String>, &[String], &str),
{
    let n_chunks = ep_tile_n / chunk;
    debug_assert!(n_chunks >= 2 && ep_tile_n.is_multiple_of(chunk));
    let bank0: Vec<String> = (0..chunk).map(|i| format!("%f{i}")).collect();
    let bank1: Vec<String> = (0..chunk).map(|i| format!("%f{}", chunk + i)).collect();
    let issue_const = |body: &mut Vec<String>, bank: &[String], col_off: u32| {
        emit_tcgen05_ld_issue(body, bank, |b, c| emit_tcol_chunk_addr(b, false, col_off + c));
    };
    let issue_dyn = |body: &mut Vec<String>, bank: &[String], extra_off: u32| {
        emit_tcgen05_ld_issue(body, bank, |b, c| emit_tcol_chunk_addr(b, true, extra_off + c));
    };
    let set_gcol_const = |body: &mut Vec<String>, off: u32| {
        if off == 0 {
            body.push(format!("mov.u32 %r_gcol, {col_base_reg};"));
        } else {
            body.push(format!("add.u32 %r_gcol, {col_base_reg}, {off};"));
        }
    };
    let n_over = n_chunks - 2;
    if n_over == 0 {
        issue_const(body, &bank0, 0);
        issue_const(body, &bank1, chunk);
        cute::emit_tcgen05_wait_ld(body);
        on_tmem_released(body);
        set_gcol_const(body, 0);
        emit_store(body, &bank0, &format!("{tag}0"));
        set_gcol_const(body, chunk);
        emit_store(body, &bank1, &format!("{tag}1"));
        return;
    }
    let loop_start = if n_over % 2 == 1 {
        issue_const(body, &bank1, 0);
        cute::emit_tcgen05_wait_ld(body);
        issue_const(body, &bank0, chunk);
        set_gcol_const(body, 0);
        emit_store(body, &bank1, &format!("{tag}P"));
        chunk
    } else {
        issue_const(body, &bank0, 0);
        0
    };
    let loop_end = n_over * chunk;
    if loop_start < loop_end {
        let loop_iters = (loop_end - loop_start) / (2 * chunk);
        if loop_iters == 1 {
            cute::emit_tcgen05_wait_ld(body);
            issue_const(body, &bank1, loop_start + chunk);
            set_gcol_const(body, loop_start);
            emit_store(body, &bank0, &format!("{tag}A"));
            cute::emit_tcgen05_wait_ld(body);
            issue_const(body, &bank0, loop_start + 2 * chunk);
            set_gcol_const(body, loop_start + chunk);
            emit_store(body, &bank1, &format!("{tag}B"));
        } else {
            body.push(format!("mov.u32 %r_ch_off, {loop_start};"));
            body.push(format!("L_{tag}_DB:"));
            body.push(".pragma \"nounroll\";".into());
            cute::emit_tcgen05_wait_ld(body);
            issue_dyn(body, &bank1, chunk);
            body.push(format!("add.u32 %r_gcol, {col_base_reg}, %r_ch_off;"));
            emit_store(body, &bank0, &format!("{tag}A"));
            cute::emit_tcgen05_wait_ld(body);
            issue_dyn(body, &bank0, 2 * chunk);
            body.push(format!("add.u32 %r_gcol, {col_base_reg}, %r_ch_off;"));
            body.push(format!("add.u32 %r_gcol, %r_gcol, {chunk};"));
            emit_store(body, &bank1, &format!("{tag}B"));
            body.push(format!("add.u32 %r_ch_off, %r_ch_off, {};", 2 * chunk));
            body.push(format!("setp.lt.u32 %p_v, %r_ch_off, {loop_end};"));
            body.push(format!("@%p_v bra L_{tag}_DB;"));
        }
    }
    cute::emit_tcgen05_wait_ld(body);
    issue_const(body, &bank1, (n_chunks - 1) * chunk);
    cute::emit_tcgen05_wait_ld(body);
    on_tmem_released(body);
    set_gcol_const(body, (n_chunks - 2) * chunk);
    emit_store(body, &bank0, &format!("{tag}F0"));
    set_gcol_const(body, (n_chunks - 1) * chunk);
    emit_store(body, &bank1, &format!("{tag}F1"));
}

/// Vector store/reduce width in bytes (`16` or `8`, or `0` for scalar) used by
/// `emit_coalesced_row_stores`, shared with `cost.rs` drain classification.
pub(crate) fn blackwell_coalesced_vec_bytes(
    out_dtype: GemmOutputDType,
    chunk_cols: u32,
    dense_split_k: bool,
    vec_red: bool,
) -> u32 {
    if dense_split_k {
        if vec_red && matches!(out_dtype, GemmOutputDType::F32) && chunk_cols.is_multiple_of(4) {
            16
        } else {
            0
        }
    } else {
        match out_dtype {
            GemmOutputDType::F32 if chunk_cols.is_multiple_of(4) => 16,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 if chunk_cols.is_multiple_of(8) => 16,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 if chunk_cols.is_multiple_of(4) => 8,
            GemmOutputDType::F8E4M3 if chunk_cols.is_multiple_of(16) => 16,
            GemmOutputDType::F8E4M3 if chunk_cols.is_multiple_of(8) => 8,
            _ => 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_coalesced_row_stores(
    body: &mut Vec<String>,
    regs: &[String],
    out_dtype: GemmOutputDType,
    dense_split_k: bool,
    vec_red: bool,
    out_ptr: &str,
    row_reg: &str,
    col_base_reg: &str,
    ldo_reg: &str,
    tag: &str,
) {
    let n = regs.len() as u32;
    let vec_bytes = blackwell_coalesced_vec_bytes(out_dtype, n, dense_split_k, vec_red);
    if vec_bytes > 0 {
        let elem_bytes: u32 = match out_dtype {
            GemmOutputDType::F32 => 4,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 => 2,
            GemmOutputDType::F8E4M3 => 1,
            _ => unreachable!(),
        };
        let elems_per_vec: u32 = vec_bytes / elem_bytes;
        let n_vec = n / elems_per_vec;
        let ptr_reg = if dense_split_k { "%rd_red_ptr" } else { "%rd_ep_ptr" };
        let al_reg = if dense_split_k { "%r_red_al" } else { "%r_tmp" };
        let emit_vec_group = |body: &mut Vec<String>, v: u32| {
            let byte_off = v * vec_bytes;
            let dst = if byte_off == 0 {
                format!("[{ptr_reg}]")
            } else {
                format!("[{ptr_reg} + {byte_off}]")
            };
            let b = (v * elems_per_vec) as usize;
            if dense_split_k {
                body.push(format!(
                    "red.global.add.v4.f32 {dst}, {{{},{},{},{}}};",
                    regs[b], regs[b + 1], regs[b + 2], regs[b + 3]
                ));
                return;
            }
            match out_dtype {
                GemmOutputDType::F32 => {
                    body.push(format!(
                        "st.global.v4.f32 {dst}, {{{},{},{},{}}};",
                        regs[b], regs[b + 1], regs[b + 2], regs[b + 3]
                    ));
                }
                GemmOutputDType::Bf16 => {
                    let n_words = (vec_bytes / 4) as usize;
                    for p in 0..n_words {
                        body.push(format!(
                            "cvt.rn.bf16x2.f32 %r_pk{p}, {}, {};",
                            regs[b + 2 * p + 1],
                            regs[b + 2 * p]
                        ));
                    }
                    if n_words == 4 {
                        body.push(format!("st.global.v4.b32 {dst}, {{%r_pk0,%r_pk1,%r_pk2,%r_pk3}};"));
                    } else {
                        body.push(format!("st.global.v2.b32 {dst}, {{%r_pk0,%r_pk1}};"));
                    }
                }
                GemmOutputDType::F16 => {
                    let n_words = (vec_bytes / 4) as usize;
                    for p in 0..n_words {
                        body.push(format!(
                            "cvt.rn.f16x2.f32 %r_pk{p}, {}, {};",
                            regs[b + 2 * p + 1],
                            regs[b + 2 * p]
                        ));
                    }
                    if n_words == 4 {
                        body.push(format!("st.global.v4.b32 {dst}, {{%r_pk0,%r_pk1,%r_pk2,%r_pk3}};"));
                    } else {
                        body.push(format!("st.global.v2.b32 {dst}, {{%r_pk0,%r_pk1}};"));
                    }
                }
                GemmOutputDType::F8E4M3 => {
                    let n_words = (vec_bytes / 4) as usize;
                    emit_pack_f8e4m3_words(body, &regs[b..], n_words);
                    if n_words == 4 {
                        body.push(format!(
                            "st.global.v4.b32 {dst}, {{%r_pk0,%r_pk1,%r_pk2,%r_pk3}};"
                        ));
                    } else {
                        body.push(format!("st.global.v2.b32 {dst}, {{%r_pk0,%r_pk1}};"));
                    }
                }
                _ => unreachable!(),
            }
        };
        let emit_scalar_elem = |body: &mut Vec<String>, i: usize, s_tag: &str| {
            let reg = &regs[i];
            body.push(format!("setp.gt.u32 %p_col_ok, %r_tmp, {i};"));
            body.push(format!("@!%p_col_ok bra {s_tag};"));
            body.push(format!("add.u32 %r_c1, {col_base_reg}, {i};"));
            body.push(format!("setp.lt.u32 %p_col_ok, %r_c1, {ldo_reg};"));
            body.push(format!("@!%p_col_ok bra {s_tag};"));
            if dense_split_k {
                body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ldo_reg};"));
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_c1;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                body.push(format!("add.u64 %rd_red_ptr, {out_ptr}, %rd_ep_off;"));
                body.push(format!("red.global.add.f32 [%rd_red_ptr], {reg};"));
            } else {
                emit_epilogue_store_f32(body, reg, out_dtype, out_ptr, row_reg, "%r_c1", ldo_reg);
            }
            body.push(format!("{s_tag}:"));
        };

        let emit_ptr_and_align = |body: &mut Vec<String>, fail_label: &str| {
            body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ldo_reg};"));
            body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_base_reg};"));
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            if elem_bytes == 4 {
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            } else if elem_bytes == 2 {
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 1;".into());
            }
            body.push(format!("add.u64 {ptr_reg}, {out_ptr}, %rd_ep_off;"));
            body.push(format!("cvt.u32.u64 {al_reg}, {ptr_reg};"));
            body.push(format!("and.b32 {al_reg}, {al_reg}, {};", vec_bytes - 1));
            body.push(format!("setp.eq.u32 %p_store, {al_reg}, 0;"));
            body.push(format!("@!%p_store bra {fail_label};"));
        };

        body.push(format!("@!%p_row_ok bra L_V4D_{tag};"));
        body.push(format!("setp.lt.u32 %p_col_ok, {col_base_reg}, {ldo_reg};"));
        body.push(format!("@!%p_col_ok bra L_V4D_{tag};"));
        emit_ptr_and_align(body, &format!("L_V4U_{tag}"));
        body.push(format!("sub.u32 %r_tmp, {ldo_reg}, {col_base_reg};"));
        body.push(format!("setp.ge.u32 %p_col_ok, %r_tmp, {n};"));
        body.push(format!("@!%p_col_ok bra L_V4P_{tag};"));
        // Recompute `ptr_reg` AFTER refining `col_base_reg <= ldo - n` for split-K reductions so the
        // affine concrete scratch-coverage verifier proves every `v4` reduction within `[0, M*ldo*4)`.
        if dense_split_k {
            emit_ptr_and_align(body, &format!("L_V4U_{tag}"));
        }
        for v in 0..n_vec {
            emit_vec_group(body, v);
        }
        body.push(format!("bra L_V4D_{tag};"));

        // Aligned boundary tile (`col_base < ldo` and `ldo - col_base < n`): vectorize every full
        // group before falling back to scalar only for the final tail.
        body.push(format!("L_V4P_{tag}:"));
        for v in 0..n_vec {
            let end_col = (v + 1) * elems_per_vec;
            body.push(format!("setp.ge.u32 %p_col_ok, %r_tmp, {end_col};"));
            body.push(format!("@!%p_col_ok bra L_V4PT_{tag}_{v};"));
            // Alignment already verified before `L_V4P`; never branch into the scalar tail `L_V4PT`
            // on a path where `end_col` elements fit (keeps `coalesced-stores` certified).
            if dense_split_k {
                emit_ptr_and_align(body, &format!("L_V4D_{tag}"));
            }
            emit_vec_group(body, v);
            body.push(format!("bra L_V4PN_{tag}_{v};"));
            body.push(format!("L_V4PT_{tag}_{v}:"));
            let b = (v * elems_per_vec) as usize;
            for k in 0..(elems_per_vec as usize) {
                emit_scalar_elem(body, b + k, &format!("L_V4PE_{tag}_{v}_{k}"));
            }
            body.push(format!("bra L_V4D_{tag};"));
            body.push(format!("L_V4PN_{tag}_{v}:"));
        }
        body.push(format!("bra L_V4D_{tag};"));

        body.push(format!("L_V4U_{tag}:"));
        body.push(format!("sub.u32 %r_tmp, {ldo_reg}, {col_base_reg};"));
        for i in 0..regs.len() {
            emit_scalar_elem(body, i, &format!("L_V4UE_{tag}_{i}"));
        }
        body.push(format!("L_V4D_{tag}:"));
        return;
    }

    body.push(format!("@!%p_row_ok bra L_V4D_{tag};"));
    body.push(format!("setp.lt.u32 %p_col_ok, {col_base_reg}, {ldo_reg};"));
    body.push(format!("@!%p_col_ok bra L_V4D_{tag};"));
    body.push(format!("sub.u32 %r_tmp, {ldo_reg}, {col_base_reg};"));
    for (i, reg) in regs.iter().enumerate() {
        body.push(format!("setp.gt.u32 %p_col_ok, %r_tmp, {i};"));
        body.push(format!("@!%p_col_ok bra L_V4E_{tag}_{i};"));
        body.push(format!("add.u32 %r_c1, {col_base_reg}, {i};"));
        body.push(format!("setp.lt.u32 %p_col_ok, %r_c1, {ldo_reg};"));
        body.push(format!("@!%p_col_ok bra L_V4E_{tag}_{i};"));
        if dense_split_k {
            body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ldo_reg};"));
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_c1;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push(format!("add.u64 %rd_red_ptr, {out_ptr}, %rd_ep_off;"));
            body.push(format!("red.global.add.f32 [%rd_red_ptr], {reg};"));
        } else {
            emit_epilogue_store_f32(body, reg, out_dtype, out_ptr, row_reg, "%r_c1", ldo_reg);
        }
        body.push(format!("L_V4E_{tag}_{i}:"));
    }
    body.push(format!("L_V4D_{tag}:"));
}

/// A program's further outputs kept over a row of `width` of a thread's elements, stored as the row's own
/// (`emit_coalesced_row_stores`) at `row` from `%r_gcol` on, `tag` the row's.
#[allow(clippy::too_many_arguments)]
fn store_kept(
    body: &mut Vec<String>,
    hooked: Option<&Hooked<'_>>,
    smem_ep: Option<BlackwellWarpSmem>,
    local_m: u32,
    layout_b: bool,
    row: &str,
    row_lim_reg: &str,
    is_scattered: bool,
    width: u32,
    tag: &str,
) {
    if let Some(hooked) = hooked {
        hooked.store_kept(body, width, |body, regs, dtype, base| {
            let ktag = format!("{tag}_{}", base.trim_start_matches('%'));
            if smem_ep.is_some() {
                // Output 0 and every prior kept output end `emit_blackwell_smem_coalesced_stores`
                // with `bar.warp.sync 0xffffffff`, so reusing warp-local `smem_ep` is race-free.
                emit_blackwell_smem_coalesced_stores(
                    body,
                    smem_ep,
                    local_m,
                    layout_b,
                    regs,
                    dtype,
                    false,
                    false,
                    base,
                    None,
                    row,
                    "%r_arow",
                    "%r_gcol",
                    "%r_ldo",
                    row_lim_reg,
                    is_scattered,
                    &ktag,
                );
            } else {
                emit_coalesced_row_stores(
                    body,
                    regs,
                    dtype,
                    false,
                    false,
                    base,
                    row,
                    "%r_gcol",
                    "%r_ldo",
                    &ktag,
                );
            }
        });
    }
}

/// A gated pair's element: the program where one runs, guarded to the output's bounds (its further outputs
/// kept at `kept` for the row's stores, `store_kept`), its lanes the gate's and up's registers, its result left
/// in the gate's; else the fused pair in place.
#[allow(clippy::too_many_arguments)]
fn emit_gated_element(
    body: &mut Vec<String>,
    req: GemmPlanRequest,
    round_pre_act: bool,
    hooked: Option<&Hooked<'_>>,
    element: Element<'_>,
    (gate, up): (&str, &str),
    (col_base, col_off): (&str, u32),
    kept: Kept,
    skip: &str,
) {
    let emit_col = |body: &mut Vec<String>| {
        if col_off == 0 {
            body.push(format!("mov.u32 {}, {col_base};", element.col));
        } else {
            body.push(format!("add.u32 {}, {col_base}, {col_off};", element.col));
        }
    };
    match hooked {
        None => emit_gated_pair_f32(
            body, req.epilogue, req.output_dtype, gate, up, gate, round_pre_act, req.accurate,
        ),
        Some(hooked) if hooked.is_pure_kept() => {
            emit_col(body);
            let out = hooked.element_kept(body, &[gate, up], element, req.accurate, Some(kept));
            body.push(format!("mov.f32 {gate}, {out};"));
        }
        Some(hooked) => {
            emit_col(body);
            body.push(format!("setp.lt.u32 %p_col_ok, {}, {};", element.col, element.cols));
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra {skip};"));
            let out = hooked.element_kept(body, &[gate, up], element, req.accurate, Some(kept));
            body.push(format!("mov.f32 {gate}, {out};"));
            body.push(format!("{skip}:"));
        }
    }
}

/// Blackwell `tcgen05` double-buffered 2D `TmaStore` / `TmaReduceAdd` epilogue geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlackwellTmaEpilogue {
    pub(crate) box_rows: u32,
    pub(crate) atom_bytes: u32,
    pub(crate) cols: u32,
    pub(crate) bufs: u32,
    pub(crate) sub_bytes: u32,
    pub(crate) base_offset: u32,
    pub(crate) swizzle: SwizzleMode,
    pub(crate) tma_dtype: TmaDataType,
}

/// Warp-local SMEM coalesced store staging geometry for Blackwell `tcgen05`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlackwellWarpSmem {
    pub(super) off: u32,
    pub(super) row_bytes: u32,
}

/// Phase-B coalesced global read-add-store operand for warp-local SMEM epilogues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CoalescedAdd<'a> {
    /// F32/BF16/F16 `req.accumulate`: supports posted in-place `red.global.add.v4.f32` when `out == acc_in`.
    Accumulate(&'a str),
    /// F32/BF16/F16 residual add (`GemmEpilogue::ResidualAdd`, matching `out_dtype`).
    Residual(&'a str),
}

impl<'a> CoalescedAdd<'a> {
    const fn ptr(self) -> &'a str {
        match self {
            Self::Accumulate(p) | Self::Residual(p) => p,
        }
    }
}

const fn blackwell_narrow_add_v4_batch(n_subs: u32, passes: u32) -> u32 {
    if n_subs == 1 && passes >= 4 && passes.is_multiple_of(4) {
        4
    } else if n_subs == 1 && passes >= 2 && passes.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Initializes Blackwell `cta_group::2` cluster rank (`%r_rank`, `%r_peer`, `%r_lrank`,
/// `%p_leader`) and pair multicast mask (`%rh0 = 3 << %r_lrank`).
pub(crate) fn emit_tcgen05_cta_group2_rank_mask(body: &mut Vec<String>) {
    body.push("mov.u32 %r_rank, %cluster_ctarank;".into());
    body.push("and.b32 %r_peer, %r_rank, 1;".into());
    body.push("and.b32 %r_lrank, %r_rank, 0xFFFFFFFE;".into());
    body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
    body.push("mov.u32 %r_mask, 3;".into());
    body.push("shl.b32 %r_mask, %r_mask, %r_lrank;".into());
    body.push("cvt.u16.u32 %rh0, %r_mask;".into());
}

/// Allocate TMEM in warp zero before thread zero initializes the barriers.
pub(crate) fn emit_tcgen05_tmem_alloc_and_mbar_start(
    body: &mut Vec<String>,
    cta_group: u32,
    slot: &str,
    tmem_columns: u32,
) {
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    cute::emit_tmem_alloc(body, cta_group, "%p_w0", "L_AFTER_ALLOC", slot, tmem_columns);
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_AFTER_MBAR;".into());
}

/// Waits for `%r_turn`'s empty mbarrier (`%r_tempty_bars`), issues `tcgen05.fence::after_thread_sync`,
/// and sets `%r_tmem_cur` for the turn (`turns == 2` offsets by `turn_stride`).
pub(crate) fn emit_tcgen05_wait_tmem_turn(
    body: &mut Vec<String>,
    sync_scope: &str,
    turns: u32,
    turn_stride: u32,
) {
    body.push("shl.b32 %r_boff, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_tpar, 1;".into());
    body.push("L_MMA_SPIN_TE:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push("@!%p_wait bra L_MMA_SPIN_TE;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    if turns == 2 {
        body.push(format!("mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"));
    } else {
        body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
    }
}

/// Returns whether a plain unhooked narrow-float (`Bf16`/`F16`) Blackwell `GroupedGmm` launch is
/// eligible for full-cache-line `128 B` (`64`-column) warp-local coalesced SMEM epilogue staging,
/// returning `(ep_rows, ep_128_bytes)` when eligible.
fn blackwell_gmm_ep128_dims(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    cta_group: u32,
    has_elem_ops: bool,
) -> Option<(u32, u32)> {
    let exec_family = plan.exec_family();
    if !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || !matches!(req.kind, GemmKernelKind::GroupedGmm)
        || !matches!(req.output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16)
        || !matches!(req.epilogue, GemmEpilogue::Plain)
        || req.accumulate
        || has_elem_ops
        || req.scale_mode.is_weight_only()
        || req.scale_mode.is_per_step()
        || super::plan::is_block_scaled_tcgen05_was_a(req, plan)
        || cta_group == 0
    {
        return None;
    }
    let local_m = plan.tile_m / cta_group;
    if local_m != 64 && local_m != 128 {
        return None;
    }
    let layout_b = super::plan::blackwell_is_layout_b(exec_family, plan.tile_m, cta_group);
    let ep_rows = if layout_b { 128 } else { local_m };
    let ep_tile_n = if layout_b { plan.tile_n / 2 } else { plan.tile_n };
    let out_row_bytes = u64::from(req.n).saturating_mul(2);
    if ep_tile_n < 64
        || !ep_tile_n.is_multiple_of(64)
        || out_row_bytes < 128
        || !out_row_bytes.is_multiple_of(16)
    {
        return None;
    }
    Some((ep_rows, ep_rows.saturating_mul(128)))
}

/// Expands `plan.smem_bytes` in place within already-free occupancy-preserving SMEM slack to hold
/// a full-cache-line `128 B` (`64`-column) warp-local epilogue box for plain unhooked `Bf16`/`F16`
/// Blackwell `GroupedGmm`, preserving `blackwell_gmm_uses_prefix` and resident CTA occupancy.
pub(crate) fn blackwell_gmm_expand_epilogue_smem(
    plan: &mut GemmLaunchPlan,
    req: GemmPlanRequest,
    has_elem_ops: bool,
    facts: NvidiaTargetFacts,
) -> bool {
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let Some((_, ep_128_bytes)) = blackwell_gmm_ep128_dims(req, *plan, cta_group, has_elem_ops) else {
        return false;
    };
    let Some(base_smem) = plan
        .stage_stride_bytes
        .checked_mul(plan.stages)
        .and_then(|s| s.checked_add(super::plan::gemm_stage_trailer_bytes(plan.stages)))
    else {
        return false;
    };
    let resident = (plan.active_ctas / facts.multiprocessors.max(1)).max(1);
    let per_cta_cap = if resident <= 1 {
        facts.max_smem_bytes
    } else {
        (facts.smem_per_sm / resident)
            .saturating_sub(facts.reserved_smem_per_cta)
            .min(facts.max_smem_bytes)
    };
    let orig_uses_prefix = super::plan::blackwell_gmm_uses_prefix(req, *plan);
    if req.groups > 1 && !orig_uses_prefix {
        return false;
    }
    let free_slack = per_cta_cap.saturating_sub(base_smem);
    let pfx_bytes = if orig_uses_prefix {
        super::plan::blackwell_gmm_prefix_smem_bytes(req, plan.exec_family(), free_slack)
    } else {
        0
    };
    if orig_uses_prefix && pfx_bytes == 0 {
        return false;
    }
    let Some(need_total) = base_smem
        .checked_add(ep_128_bytes)
        .and_then(|v| v.checked_add(pfx_bytes))
    else {
        return false;
    };
    if need_total <= per_cta_cap && need_total > plan.smem_bytes {
        plan.smem_bytes = need_total;
        return true;
    }
    false
}

/// Single owner for the non-TMA Blackwell warp-local coalesced SMEM epilogue box `(row_bytes, bufs,
/// smem_bytes)` shared by `blackwell_tcgen05_drain_chunk`, `build_ws_tcgen05_kernel`, and `cost.rs`.
pub(crate) fn blackwell_lsu_epilogue_smem_box(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    cta_group: u32,
    has_elem_ops: bool,
    avail_smem: u32,
) -> (u32, u32, u32) {
    if let Some((_, ep_128_bytes)) = blackwell_gmm_ep128_dims(req, plan, cta_group, has_elem_ops) {
        let pfx_bytes = if super::plan::blackwell_gmm_uses_prefix(req, plan) {
            super::plan::blackwell_gmm_prefix_smem_bytes(req, plan.exec_family(), avail_smem)
        } else {
            0
        };
        if ep_128_bytes.saturating_add(pfx_bytes) <= avail_smem {
            return (128, 1, ep_128_bytes);
        }
    }
    blackwell_epilogue_smem_box(
        req,
        plan.exec_family(),
        plan.tile_m,
        plan.tile_n,
        cta_group,
        plan.splits,
        avail_smem,
        false,
    )
}

/// Single owner for the Blackwell `tcgen05` epilogue drain chunk width (shared by
/// `persistent::blackwell_tma_epilogue` and `emit_ws_tcgen05_epilogue`).
pub(crate) fn blackwell_tcgen05_drain_chunk(
    req: GemmPlanRequest,
    has_elem_ops: bool,
    plan: GemmLaunchPlan,
    cta_group: u32,
) -> u32 {
    let layout_b = super::plan::blackwell_is_layout_b(plan.exec_family(), plan.tile_m, cta_group);
    let ep_tile_n = if layout_b { plan.tile_n / 2 } else { plan.tile_n };
    let allow_tma = super::plan::blackwell_dense_tma_epilogue_allowed(
        req,
        plan.exec_family(),
        plan.uses_tma,
        plan.b_uses_tma,
        plan.splits,
    );
    let max_row_bytes = if let Some(slack) = plan
            .stage_stride_bytes
            .checked_mul(plan.stages)
            .and_then(|s| s.checked_add(super::plan::gemm_stage_trailer_bytes(plan.stages)))
            .and_then(|base| plan.smem_bytes.checked_sub(base))
    {
        if allow_tma {
            super::plan::blackwell_epilogue_smem_box(
                req,
                plan.exec_family(),
                plan.tile_m,
                plan.tile_n,
                cta_group,
                plan.splits,
                slack,
                true,
            )
        } else {
            blackwell_lsu_epilogue_smem_box(req, plan, cta_group, has_elem_ops, slack)
        }
        .0
    } else {
        0
    };
    let out_elem = req.output_dtype.element_bytes();
    if req.epilogue.is_gated_packed() {
        let seg = (plan.tile_n / cta_group) / 2;
        let max_pair_chunk = (derive_drain_chunk_cols(plan.tile_n) / 2).min(seg);
        let pair_chunk = if seg.is_multiple_of(max_pair_chunk) {
            max_pair_chunk
        } else if seg >= 8 {
            8
        } else {
            4
        };
        if allow_tma && max_row_bytes > 0 && pair_chunk.saturating_mul(out_elem) > max_row_bytes {
            let capped = derive_drain_chunk_cols_capped(seg, max_row_bytes / out_elem);
            if matches!(capped.saturating_mul(out_elem), 32 | 64 | 128) {
                return capped;
            }
        }
        return pair_chunk;
    }
    let needs_elem_ops = has_elem_ops
        || !matches!(req.epilogue, GemmEpilogue::Plain)
        || req.accumulate;
    let max_cols = if !needs_elem_ops
        && matches!(req.output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16)
        && max_row_bytes >= 128
    {
        64
    } else if max_row_bytes > 0 {
        // Match the actual planned SMEM epilogue box (`64 B` F32 -> 16 cols so narrow-slack
        // TMA stores stay enabled; `128 B` F32 / `64 B` BF16 -> 32 cols with zero dead slack).
        (max_row_bytes / out_elem).min(32)
    } else if needs_elem_ops {
        16
    } else {
        32
    };
    derive_drain_chunk_cols_capped(ep_tile_n, max_cols)
}

/// Single owner for the Blackwell `tcgen05` non-TMA epilogue drain chunk width and coalesced
/// F32-accumulate flag across `Dense`, `GroupedGmm`, `GroupedTgmm`, and `cost.rs`.
pub(crate) fn blackwell_tcgen05_lsu_drain_chunk(
    req: GemmPlanRequest,
    has_elem_ops: bool,
    plan: GemmLaunchPlan,
    cta_group: u32,
    has_smem_ep: bool,
    dense_split_k: bool,
    is_scattered: bool,
) -> (u32, bool) {
    if req.kind.is_tgmm() {
        let coalesced_acc = has_smem_ep
            && req.accumulate
            && !dense_split_k
            && !req.scale_mode.is_per_step()
            && matches!(
                req.output_dtype,
                GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
            )
            && !has_elem_ops;
        let needs_elem = has_elem_ops || (req.accumulate && !dense_split_k && !coalesced_acc);
        let max_cols = if has_smem_ep || !needs_elem { 32 } else { 16 };
        return (derive_drain_chunk_cols_capped(plan.tile_n, max_cols), coalesced_acc);
    }
    if req.epilogue.is_gated_packed() {
        let chunk = if req.scale_mode.is_per_step() {
            let seg = (plan.tile_n / cta_group) / 2;
            let max_pair = 16u32.min(seg);
            if seg.is_multiple_of(max_pair) { max_pair } else if seg >= 8 { 8 } else { 4 }
        } else {
            blackwell_tcgen05_drain_chunk(req, has_elem_ops, plan, cta_group)
        };
        return (chunk, false);
    }
    if req.scale_mode.is_per_step() {
        return (derive_drain_chunk_cols(plan.tile_n), false);
    }
    let layout_b = super::plan::blackwell_is_layout_b(plan.exec_family(), plan.tile_m, cta_group);
    let ep_tile_n = if layout_b { plan.tile_n / 2 } else { plan.tile_n };
    let coalesced_add = has_smem_ep
        && !dense_split_k
        && !is_scattered
        && matches!(
            req.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
        && !has_elem_ops
        && ((req.accumulate && matches!(req.epilogue, GemmEpilogue::Plain))
            || (!req.accumulate && matches!(req.epilogue, GemmEpilogue::ResidualAdd)));
    let chunk = if coalesced_add {
        derive_drain_chunk_cols_capped(ep_tile_n, 32)
    } else {
        blackwell_tcgen05_drain_chunk(req, has_elem_ops, plan, cta_group)
    };
    (chunk, coalesced_add)
}

/// Element dtype staged in warp-local SMEM by `emit_blackwell_smem_coalesced_stores`:
/// `Bf16`/`F16` accumulate stages full FP32 accumulators so Phase B adds global `Bf16`/`F16`
/// in FP32 with single rounding.
pub(crate) const fn blackwell_smem_coalesced_stage_dtype(
    out_dtype: GemmOutputDType,
    has_acc_in: bool,
) -> GemmOutputDType {
    if has_acc_in && matches!(out_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16) {
        GemmOutputDType::F32
    } else {
        out_dtype
    }
}

/// Global vector width in bytes emitted by Phase B of `emit_blackwell_smem_coalesced_stores`:
/// narrow `Bf16`/`F16` accumulate or residual-add stages FP32 accumulators (4 B/elem in SMEM)
/// and pairs two 16 B SMEM loads into 16 B global `ld/st.global.v4.b32` whenever `sub_bytes >= 64`
/// (`>= 16` cols = `>= 32 B`/row); at `sub_bytes == 32` (8 cols = 16 B/row) it emits 8 B
/// `ld/st.global.v2.b32` so two lanes cooperate per row. All other paths emit 16 B `v4` vectors.
pub(crate) const fn blackwell_smem_coalesced_vec_bytes(
    out_dtype: GemmOutputDType,
    has_acc_in: bool,
    sub_bytes: u32,
) -> u32 {
    if has_acc_in
        && matches!(out_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16)
        && sub_bytes < 64
    {
        8
    } else {
        16
    }
}

/// Warp-local SMEM coalescing sub-chunk width in bytes (`128`/`64`/`32`, or `0` when the chunk
/// bypasses SMEM and dispatches directly through `emit_coalesced_row_stores`), shared with `cost.rs`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blackwell_smem_coalesced_sub_bytes(
    row_bytes: u32,
    chunk: u32,
    local_m: u32,
    out_dtype: GemmOutputDType,
    dense_split_k: bool,
    vec_red: bool,
    has_acc_in: bool,
    is_scattered: bool,
) -> u32 {
    let stage_dtype = blackwell_smem_coalesced_stage_dtype(out_dtype, has_acc_in);
    let stage_elem_bytes: u32 = match stage_dtype {
        GemmOutputDType::F32 => 4,
        GemmOutputDType::Bf16 | GemmOutputDType::F16 => 2,
        GemmOutputDType::F8E4M3 => 1,
        _ => 0,
    };
    let total_stage_bytes = chunk.saturating_mul(stage_elem_bytes);
    if row_bytes == 0
        || stage_elem_bytes == 0
        || (local_m != 64 && local_m != 128)
        || (dense_split_k && !(vec_red && matches!(out_dtype, GemmOutputDType::F32)))
        || (has_acc_in
            && !(matches!(
                out_dtype,
                GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
            ) && !dense_split_k
                && !is_scattered))
    {
        0
    } else if row_bytes >= 128 && total_stage_bytes.is_multiple_of(128) {
        128
    } else if row_bytes >= 64 && total_stage_bytes.is_multiple_of(64) {
        64
    } else if row_bytes >= 32 && total_stage_bytes.is_multiple_of(32) {
        32
    } else {
        0
    }
}

/// Maps a Blackwell epilogue SMEM box row stride (`32`/`64`/`128` B) to its `rime-cute` `SwizzleMode`.
fn blackwell_epilogue_swizzle(row_bytes: u32) -> SwizzleMode {
    match row_bytes {
        128 => SwizzleMode::B128,
        64 => SwizzleMode::B64,
        32 => SwizzleMode::B32,
        _ => unreachable!("Blackwell epilogue SMEM row_bytes must be 32, 64, or 128"),
    }
}

/// Computes the 16 B vector-column XOR selector `((row * swz.bytes()) >> 7) & (swz.tma_xor_mask() >> 4)`
/// directly from `rime-cute`'s `SwizzleMode`, shared by Phase A writes and Phase B coalesced reads.
fn emit_blackwell_epilogue_row_xor(
    body: &mut Vec<String>,
    swz: SwizzleMode,
    row_reg: &str,
    dst_reg: &str,
) {
    let row_shift = swz.bytes().trailing_zeros(); // 5 (B32), 6 (B64), 7 (B128)
    let xor_shift = 7 - row_shift; // 2, 1, 0
    let xor_mask = swz.tma_xor_mask() >> 4; // 1, 3, 7
    if xor_shift == 0 {
        body.push(format!("and.b32 {dst_reg}, {row_reg}, {xor_mask};"));
    } else {
        body.push(format!("shr.u32 {dst_reg}, {row_reg}, {xor_shift};"));
        body.push(format!("and.b32 {dst_reg}, {dst_reg}, {xor_mask};"));
    }
}

/// Shared Phase A `rime-cute` TMA-swizzled SMEM staging from epilogue accumulator registers `regs`
/// into `buf_base_reg` (`chunk_bytes ∈ {32, 64, 128}` B/row, zero bank conflicts, exact TMA
/// `SwizzleMode::{B32,B64,B128}` bijection). Used by BOTH 2D `TmaStore` (`row_reg = "%r_lrow"`)
/// and warp-local coalesced SMEM stores (`row_reg = "%r_lane"`).
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_smem_epilogue_phase_a(
    body: &mut Vec<String>,
    local_m: u32,
    row_reg: &str,
    regs: &[String],
    out_dtype: GemmOutputDType,
    buf_base_reg: &str,
    tag: &str,
) {
    let chunk = regs.len() as u32;
    let elem_bytes = out_dtype.element_bytes();
    let chunk_bytes = chunk.saturating_mul(elem_bytes);
    let swz = blackwell_epilogue_swizzle(chunk_bytes);
    let vecs_per_row = chunk_bytes / 16;
    let elems_per_v4 = 16 / elem_bytes;
    let row_shift = swz.bytes().trailing_zeros();

    if local_m == 64 {
        body.push(format!("@!%p_row_base bra L_SEP_W_{tag};"));
    }
    emit_blackwell_epilogue_row_xor(body, swz, row_reg, "%r_ep_gv");
    body.push(format!("shl.b32 %r_ep_rb, {row_reg}, {row_shift};"));
    body.push(format!("add.u32 %r_ep_rb, %r_ep_rb, {buf_base_reg};"));
    for v in 0..vecs_per_row {
        let b = (v * elems_per_v4) as usize;
        if v == 0 {
            body.push("shl.b32 %r_ep_s, %r_ep_gv, 4;".into());
        } else {
            body.push(format!("xor.b32 %r_ep_s, %r_ep_gv, {v};"));
            body.push("shl.b32 %r_ep_s, %r_ep_s, 4;".into());
        }
        body.push("add.u32 %r_ep_s, %r_ep_rb, %r_ep_s;".into());
        match out_dtype {
            GemmOutputDType::F32 => {
                body.push(format!(
                    "st.shared.v4.f32 [%r_ep_s], {{{},{},{},{}}};",
                    regs[b], regs[b + 1], regs[b + 2], regs[b + 3]
                ));
            }
            GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
                let cvt = if matches!(out_dtype, GemmOutputDType::Bf16) {
                    "cvt.rn.bf16x2.f32"
                } else {
                    "cvt.rn.f16x2.f32"
                };
                for p in 0..4usize {
                    body.push(format!(
                        "{cvt} %r_pk{p}, {}, {};",
                        regs[b + 2 * p + 1],
                        regs[b + 2 * p]
                    ));
                }
                body.push("st.shared.v4.b32 [%r_ep_s], {%r_pk0,%r_pk1,%r_pk2,%r_pk3};".into());
            }
            GemmOutputDType::F8E4M3 => {
                emit_pack_f8e4m3_words(body, &regs[b..], 4);
                body.push("st.shared.v4.b32 [%r_ep_s], {%r_pk0,%r_pk1,%r_pk2,%r_pk3};".into());
            }
            _ => unreachable!(),
        }
    }
    if local_m == 64 {
        body.push(format!("L_SEP_W_{tag}:"));
    }
}

/// Counts 2D `Index::ELEMENT` epilogue sides (`(f32_count, f16_or_bf16_count)`) eligible for
/// coalesced warp-cooperative SMEM staging inside Blackwell `tcgen05` epilogues.
pub(crate) fn blackwell_hooked_2d_side_counts(
    program: Option<&crate::codegen::hooks::Program>,
) -> (u8, u8) {
    let Some(program) = program else {
        return (0, 0);
    };
    let mut f32_cnt = 0u8;
    let mut f16_cnt = 0u8;
    for (idx, laid) in program.sides().iter().enumerate() {
        let side = idx as u8;
        if laid.index != crate::codegen::hooks::Index::ELEMENT {
            continue;
        }
        if !program
            .nodes()
            .iter()
            .any(|n| matches!(*n, crate::codegen::hooks::Node::Side(s) if s == side))
        {
            continue;
        }
        match laid.dtype {
            crate::codegen::hooks::Dtype::F32 => f32_cnt = f32_cnt.saturating_add(1),
            crate::codegen::hooks::Dtype::Bf16 | crate::codegen::hooks::Dtype::F16 => {
                f16_cnt = f16_cnt.saturating_add(1);
            }
            _ => {}
        }
    }
    (f32_cnt, f16_cnt)
}

/// Computes dense Blackwell TMA epilogue SMEM bytes (`>= ep.bufs * ep.sub_bytes`), expanding only
/// within already-free occupancy-preserving `free_slack` when ALL 2D `Index::ELEMENT` epilogue
/// sides fit cooperatively in SMEM so `live-buffers` sees zero unreferenced trailing bytes.
pub(crate) fn blackwell_2d_side_epilogue_smem(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    ep: BlackwellTmaEpilogue,
    f32_cnt: u8,
    f16_cnt: u8,
    free_slack: u32,
) -> u32 {
    let tma_bytes = ep.bufs.saturating_mul(ep.sub_bytes);
    if (f32_cnt == 0 && f16_cnt == 0)
        || req.epilogue.is_gated_packed()
        || req.output_dtype.is_block_quant()
        || req.scale_mode.is_per_step()
        || super::plan::is_blackwell_dense_swapped_ab(req, plan)
    {
        return tma_bytes;
    }
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let local_m = plan.tile_m / cta_group;
    if local_m != 64 && local_m != 128 {
        return tma_bytes;
    }
    let layout_b = super::plan::blackwell_is_layout_b(plan.exec_family(), plan.tile_m, cta_group);
    let ep_rows = if layout_b { 128 } else { local_m };
    let (stage_cols, row_bytes) = if f16_cnt > 0 {
        (16u32, u32::from(f32_cnt) * 64 + u32::from(f16_cnt) * 32)
    } else {
        (8u32, u32::from(f32_cnt) * 32)
    };
    if ep.cols < stage_cols || !ep.cols.is_multiple_of(stage_cols) {
        return tma_bytes;
    }
    let side_need = ep_rows.saturating_mul(row_bytes);
    if side_need > tma_bytes && side_need <= free_slack {
        side_need
    } else {
        tma_bytes
    }
}

/// One 2D `Index::ELEMENT` epilogue side staged cooperatively into warp-local SMEM.
#[derive(Clone, Copy)]
pub(super) struct StagedSide {
    side: u8,
    base: u32,
    dtype: crate::codegen::hooks::Dtype,
    row_bytes: u32,
    smem_off: u32,
}

/// Coalesced warp-cooperative SMEM staging plan for 2D `Index::ELEMENT` (`F32`/`Bf16`/`F16`)
/// epilogue side operands inside Blackwell `tcgen05` Layout D epilogue warps.
pub(super) struct Blackwell2DSidePlan {
    pub(super) stage_cols: u32,
    pub(super) warp_stride: u32,
    pub(super) uses_full_tma_pool: bool,
    pub(super) sides: Vec<StagedSide>,
}

pub(super) fn plan_blackwell_2d_side_staging(
    program: &crate::codegen::hooks::Program,
    vec_sides: &[(u8, u32)],
    chunk: u32,
    vlen: u32,
    rows_per_warp: u32,
    avail_smem: u32,
    tma_sub_bytes: Option<u32>,
) -> Option<Blackwell2DSidePlan> {
    use crate::codegen::hooks::{Dtype, Index};
    let candidates: Vec<(u8, u32, Dtype)> = vec_sides
        .iter()
        .copied()
        .filter_map(|(side, base)| {
            let laid = program.sides()[usize::from(side)];
            (laid.index == Index::ELEMENT && matches!(laid.dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16))
                .then_some((side, base, laid.dtype))
        })
        .collect();
    if candidates.is_empty() || avail_smem < 4 * rows_per_warp * 32 {
        return None;
    }
    let warp_avail = avail_smem / 4;
    let mut best: Option<(u32, Vec<StagedSide>, u32)> = None;
    for stage_cols in [32u32, 16, 8] {
        if stage_cols > chunk || !chunk.is_multiple_of(stage_cols) || !stage_cols.is_multiple_of(vlen) {
            continue;
        }
        let mut off = 0u32;
        let mut staged = Vec::new();
        for &(side, base, dtype) in &candidates {
            let row_bytes = stage_cols * dtype.bytes();
            if !matches!(row_bytes, 32 | 64 | 128) {
                continue;
            }
            let need = rows_per_warp * row_bytes;
            if off + need <= warp_avail {
                staged.push(StagedSide { side, base, dtype, row_bytes, smem_off: off });
                off += need;
            }
        }
        if staged.is_empty() {
            continue;
        }
        if best.as_ref().is_none_or(|b| staged.len() > b.1.len()) {
            best = Some((stage_cols, staged, off));
        }
    }
    let (stage_cols, sides, used_per_warp) = best?;
    let (uses_full_tma_pool, warp_stride) = if let Some(sub_bytes) = tma_sub_bytes {
        if used_per_warp * 4 <= sub_bytes {
            (false, sub_bytes / 4)
        } else {
            (true, used_per_warp)
        }
    } else {
        // Non-TMA `smem_ep`: keep the exact per-warp reservation `rows_per_warp * ep.row_bytes`
        // (`warp_avail`) shared with `emit_blackwell_smem_coalesced_stores` so all 4 warps stay
        // strictly disjoint across side staging, output stores, and multi-chunk iterations.
        (false, warp_avail)
    };
    Some(Blackwell2DSidePlan { stage_cols, warp_stride, uses_full_tma_pool, sides })
}

/// Cooperatively loads all staged 2D `Index::ELEMENT` epilogue sides for one `stage_cols`-column
/// window starting at `%r_gcol + win` via 100% 32/64/128 B coalesced batched `ld.global.v4.b32`
/// into zero-bank-conflict CuTe-swizzled SMEM (`%r_sbase`), setting `%p_k_in` on fast-path success.
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_2d_side_stage_window(
    body: &mut Vec<String>,
    side_plan: &Blackwell2DSidePlan,
    rows_per_warp: u32,
    layout_b: bool,
    row_lim_reg: &str,
    win: u32,
) {
    let stage_cols = side_plan.stage_cols;
    let fall_lbl = format!("L_S2D_FALL_{win}");
    if win == 0 {
        body.push("mov.u32 %r_dst, %r_gcol;".into());
    } else {
        body.push(format!("add.u32 %r_dst, %r_gcol, {win};"));
    }
    body.push("setp.ne.u32 %p_k_in, %r_tid, %r_tid;".into());
    // Keep bounds and alignment checks separate so `protocol.rs` retains exact pointer/stride facts.
    body.push("setp.lt.u32 %p_col_ok, %r_dst, %r_ldo;".into());
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    body.push("sub.u32 %r_tmp, %r_ldo, %r_dst;".into());
    body.push(format!("setp.ge.u32 %p_col_ok, %r_tmp, {stage_cols};"));
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    let mut checked_eb = [false; 5];
    for s in &side_plan.sides {
        let eb = s.dtype.bytes() as usize;
        if !checked_eb[eb] {
            checked_eb[eb] = true;
            body.push(format!("mul.lo.u32 %r_tmp, %r_ldo, {eb};"));
            body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
            body.push("setp.eq.u32 %p_col_ok, %r_tmp, 0;".into());
            body.push(format!("@!%p_col_ok bra {fall_lbl};"));
            body.push(format!("mul.lo.u32 %r_tmp, %r_dst, {eb};"));
            body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
            body.push("setp.eq.u32 %p_col_ok, %r_tmp, 0;".into());
            body.push(format!("@!%p_col_ok bra {fall_lbl};"));
        }
    }
    for s in &side_plan.sides {
        body.push(format!("cvt.u32.u64 %r_ep_al, %hks{};", s.side));
        body.push("and.b32 %r_ep_al, %r_ep_al, 15;".into());
        body.push("setp.eq.u32 %p_col_ok, %r_ep_al, 0;".into());
        body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    }
    body.push("setp.eq.u32 %p_k_in, %r_tid, %r_tid;".into());
    if layout_b {
        body.push("and.b32 %r_tmp, %r_warp, 1;".into());
        body.push("mad.lo.u32 %r_ep_rb, %r_tmp, 32, %r_arow;".into());
    } else {
        body.push(format!("mad.lo.u32 %r_ep_rb, %r_warp, {rows_per_warp}, %r_arow;"));
    }
    for s in &side_plan.sides {
        let (side, dtype, rb, smem_off) = (s.side, s.dtype, s.row_bytes, s.smem_off);
        let eb_shift = dtype.bytes().trailing_zeros();
        let swz = blackwell_epilogue_swizzle(rb);
        let row_shift = swz.bytes().trailing_zeros();
        let vecs = rb / 16;
        let v_shift = vecs.trailing_zeros();
        let rows_per_pass = 32 / vecs;
        let passes = rows_per_warp / rows_per_pass;
        let batch: u32 = if passes >= 4 && passes.is_multiple_of(4) {
            4
        } else if passes >= 2 && passes.is_multiple_of(2) {
            2
        } else {
            1
        };
        body.push(format!("and.b32 %r_off, %r_lane, {};", vecs - 1));
        body.push(format!("shr.u32 %r_ep_r, %r_lane, {v_shift};"));
        body.push("shl.b32 %r_ep_gv, %r_off, 4;".into());
        if smem_off == 0 {
            body.push("mov.u32 %r_ep_src, %r_sbase;".into());
        } else {
            body.push(format!("add.u32 %r_ep_src, %r_sbase, {smem_off};"));
        }
        for grp in (0..passes).step_by(batch as usize) {
            for k in 0..batch {
                let r_add = (grp + k) * rows_per_pass;
                if r_add == 0 {
                    body.push("mov.u32 %r_lr, %r_ep_r;".into());
                } else {
                    body.push(format!("add.u32 %r_lr, %r_ep_r, {r_add};"));
                }
                body.push("add.u32 %r_c1, %r_ep_rb, %r_lr;".into());
                body.push(format!("setp.lt.u32 %p_ep_ok{k}, %r_c1, {row_lim_reg};"));
                emit_blackwell_epilogue_row_xor(body, swz, "%r_lr", "%r_tmp");
                body.push("xor.b32 %r_tmp, %r_tmp, %r_off;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                body.push(format!("shl.b32 %r_ep_s{k}, %r_lr, {row_shift};"));
                body.push(format!("add.u32 %r_ep_s{k}, %r_ep_s{k}, %r_tmp;"));
                body.push(format!("add.u32 %r_ep_s{k}, %r_ep_s{k}, %r_ep_src;"));
                body.push("mul.wide.u32 %rd_ep_off, %r_c1, %r_ldo;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_dst;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {eb_shift};"));
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_ep_gv;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push(format!("add.u64 %rd_ep_ptr{k}, %hks{side}, %rd_ep_off;"));
            }
            for k in 0..batch as usize {
                let p0 = k * 4;
                body.push(format!(
                    "@%p_ep_ok{k} ld.global.v4.b32 {{%r_pk{p0},%r_pk{},%r_pk{},%r_pk{}}}, [%rd_ep_ptr{k}];",
                    p0 + 1, p0 + 2, p0 + 3
                ));
            }
            for k in 0..batch as usize {
                let p0 = k * 4;
                body.push(format!(
                    "@%p_ep_ok{k} st.shared.v4.b32 [%r_ep_s{k}], {{%r_pk{p0},%r_pk{},%r_pk{},%r_pk{}}};",
                    p0 + 1, p0 + 2, p0 + 3
                ));
            }
        }
    }
    body.push("bar.warp.sync 0xffffffff;".into());
    body.push(format!("{fall_lbl}:"));
}

/// Loads due staged 2D sides for column `sub + e` directly from swizzled SMEM (`%r_sbase`) into
/// `%hkv` / `%hkvp` when `%p_k_in` holds, falling back to `hooked.load_col_vector_sides` on tail
/// or unaligned columns.
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_2d_side_load_from_smem(
    body: &mut Vec<String>,
    hooked: &Hooked<'_>,
    element: Element<'_>,
    side_plan: &Blackwell2DSidePlan,
    rows_per_warp: u32,
    win: u32,
    sub: u32,
    e: u32,
) {
    use crate::codegen::hooks::Dtype;
    let due: Vec<StagedSide> = side_plan
        .sides
        .iter()
        .copied()
        .filter(|s| e.is_multiple_of(16 / s.dtype.bytes()))
        .collect();
    if due.is_empty() {
        return;
    }
    let fb_lbl = format!("L_S2D_LFB_{sub}_{e}");
    let ok_lbl = format!("L_S2D_LOK_{sub}_{e}");
    body.push(format!("@!%p_k_in bra {fb_lbl};"));
    let lr_reg = if rows_per_warp == 16 {
        body.push("and.b32 %r_lr, %r_lane, 15;".into());
        "%r_lr"
    } else {
        "%r_lane"
    };
    for s in &due {
        let (base, dtype, rb, smem_off) = (s.base, s.dtype, s.row_bytes, s.smem_off);
        let side_len = 16 / dtype.bytes();
        let vec_idx = ((sub - win) + e) / side_len;
        let swz = blackwell_epilogue_swizzle(rb);
        let row_shift = swz.bytes().trailing_zeros();
        emit_blackwell_epilogue_row_xor(body, swz, lr_reg, "%r_tmp");
        if vec_idx > 0 {
            body.push(format!("xor.b32 %r_tmp, %r_tmp, {vec_idx};"));
        }
        body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
        body.push(format!("shl.b32 %r_ep_s, {lr_reg}, {row_shift};"));
        body.push("add.u32 %r_ep_s, %r_ep_s, %r_tmp;".into());
        body.push("add.u32 %r_ep_s, %r_ep_s, %r_sbase;".into());
        if smem_off > 0 {
            body.push(format!("add.u32 %r_ep_s, %r_ep_s, {smem_off};"));
        }
        match dtype {
            Dtype::F32 => body.push(format!(
                "ld.shared.v4.f32 {{%hkv{base}, %hkv{}, %hkv{}, %hkv{}}}, [%r_ep_s];",
                base + 1, base + 2, base + 3
            )),
            Dtype::Bf16 | Dtype::F16 => body.push(format!(
                "ld.shared.v4.b32 {{%hkvp{base}, %hkvp{}, %hkvp{}, %hkvp{}}}, [%r_ep_s];",
                base + 1, base + 2, base + 3
            )),
            _ => unreachable!(),
        }
    }
    body.push(format!("bra {ok_lbl};"));
    body.push(format!("{fb_lbl}:"));
    let fallback_sides: Vec<(u8, u32)> = due.iter().map(|s| (s.side, s.base)).collect();
    hooked.load_col_vector_sides(body, element, &fallback_sides, e, &format!("EPF{sub}"));
    body.push(format!("{ok_lbl}:"));
}

/// Asynchronous double-buffered 2D `TmaStore` / `TmaReduceAdd` epilogue for Blackwell `tcgen05`
/// dense GEMMs (warps 0..3): stages each thread's `ep.cols` columns into TMA-swizzled SMEM,
/// bridges to async proxy, and fires 2D TMA bulk store (or Split-K F32 bulk add) with zero LSU stores.
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_tma_epilogue_store(
    body: &mut Vec<String>,
    ep: BlackwellTmaEpilogue,
    regs: &[String],
    out_dtype: GemmOutputDType,
    dense_split_k: bool,
    layout_b_half_cols: Option<u32>,
    arow_reg: &str,
    col_base_reg: &str,
    pre_waited: bool,
    tag: &str,
) {
    if !pre_waited {
        emit_elected_tma_issue(body, "%p_ep_ok", &format!("L_BTMA_W_{tag}"), false, |body| {
            body.push(format!("cp.async.bulk.wait_group.read {};", ep.bufs - 1));
        });
        body.push("barrier.sync 1, 128;".into());
    }
    if ep.bufs > 1 {
        body.push(format!("mad.lo.u32 %r_ep_src, %r_ep_buf, {}, %r_smem;", ep.sub_bytes));
        body.push(format!("add.u32 %r_ep_src, %r_ep_src, {};", ep.base_offset));
    } else {
        body.push(format!("add.u32 %r_ep_src, %r_smem, {};", ep.base_offset));
    }
    if layout_b_half_cols.is_some() {
        let half_bytes = ep.sub_bytes / 2;
        body.push("shr.u32 %r_tmp, %r_warp, 1;".into());
        body.push(format!("mad.lo.u32 %r_dst, %r_tmp, {half_bytes}, %r_ep_src;"));
        emit_blackwell_smem_epilogue_phase_a(body, 128, "%r_lrow", regs, out_dtype, "%r_dst", tag);
    } else {
        emit_blackwell_smem_epilogue_phase_a(body, ep.box_rows, "%r_lrow", regs, out_dtype, "%r_ep_src", tag);
    }
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("barrier.sync 1, 128;".into());
    emit_elected_tma_issue(body, "%p_ep_ok", &format!("L_BTMA_S_{tag}"), false, |body| {
        let emit_store = |body: &mut Vec<String>, col_r: &str, src_r: &str, part: u32| {
            body.push(format!("setp.ge.u32 %p_col_ok, {col_r}, %r_ldo;"));
            body.push(format!("@%p_col_ok bra L_BTMA_OOB_{tag}_{part};"));
            cute::emit_tma_copy(
                body,
                2,
                if dense_split_k { TmaCopyMode::ReduceAdd } else { TmaCopyMode::Store },
                src_r,
                "%rd_tmap_out",
                &[col_r, arow_reg],
            );
            body.push(format!("L_BTMA_OOB_{tag}_{part}:"));
        };
        emit_store(body, col_base_reg, "%r_ep_src", 0);
        if let Some(half_cols) = layout_b_half_cols {
            let half_bytes = ep.sub_bytes / 2;
            body.push(format!("add.u32 %r_tmp, {col_base_reg}, {half_cols};"));
            body.push(format!("add.u32 %r_dst, %r_ep_src, {half_bytes};"));
            emit_store(body, "%r_tmp", "%r_dst", 1);
        }
        body.push("cp.async.bulk.commit_group;".into());
    });
    if ep.bufs > 1 {
        body.push("xor.b32 %r_ep_buf, %r_ep_buf, 1;".into());
    }
}

/// Emits separate warp-uniform column-span bounds and `align_mask` pointer/stride alignment checks
/// (keeping each check distinct so `protocol.rs` retains exact alignment facts) for Blackwell
/// SMEM-coalesced Phase-B global vector stores, branching to `fall_lbl` on partial/unaligned tails.
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_vec_bounds_and_align_guard(
    body: &mut Vec<String>,
    col_reg: &str,
    ldo_reg: &str,
    span_elems: u32,
    elem_bytes: u32,
    align_mask: u32,
    out_ptr: &str,
    al_reg: &str,
    fall_lbl: &str,
) {
    body.push(format!("setp.lt.u32 %p_col_ok, {col_reg}, {ldo_reg};"));
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    body.push(format!("sub.u32 %r_tmp, {ldo_reg}, {col_reg};"));
    body.push(format!("setp.ge.u32 %p_col_ok, %r_tmp, {span_elems};"));
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    body.push(format!("mul.lo.u32 %r_tmp, {ldo_reg}, {elem_bytes};"));
    body.push(format!("and.b32 %r_tmp, %r_tmp, {align_mask};"));
    body.push("setp.eq.u32 %p_col_ok, %r_tmp, 0;".into());
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    body.push(format!("mul.lo.u32 %r_tmp, {col_reg}, {elem_bytes};"));
    body.push(format!("and.b32 %r_tmp, %r_tmp, {align_mask};"));
    body.push("setp.eq.u32 %p_col_ok, %r_tmp, 0;".into());
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
    body.push(format!("cvt.u32.u64 {al_reg}, {out_ptr};"));
    body.push(format!("and.b32 {al_reg}, {al_reg}, {align_mask};"));
    body.push(format!("setp.eq.u32 %p_col_ok, {al_reg}, 0;"));
    body.push(format!("@!%p_col_ok bra {fall_lbl};"));
}

/// Emits one 16 B Phase-B global write (`red.global.add.v4.f32`, `st.global.v4.f32`, or
/// `st.global.v4.b32`) loaded from `smem_addr` into `[ptr_reg]`.
fn emit_blackwell_smem_v4_global_store(
    body: &mut Vec<String>,
    ep_reduce: bool,
    out_dtype: GemmOutputDType,
    smem_addr: &str,
    ptr_reg: &str,
    al_reg: &str,
    skip_lbl: &str,
) {
    if ep_reduce {
        body.push(format!("cvt.u32.u64 {al_reg}, {ptr_reg};"));
        body.push(format!("and.b32 {al_reg}, {al_reg}, 15;"));
        body.push(format!("setp.eq.u32 %p_col_ok, {al_reg}, 0;"));
        body.push(format!("@!%p_col_ok bra {skip_lbl};"));
        body.push(format!(
            "ld.shared.v4.f32 {{%f_qenc, %f_qheld, %f_qheld6, %f_qsc}}, [{smem_addr}];"
        ));
        body.push(format!(
            "red.global.add.v4.f32 [{ptr_reg}], {{%f_qenc, %f_qheld, %f_qheld6, %f_qsc}};"
        ));
    } else if matches!(out_dtype, GemmOutputDType::F32) {
        body.push(format!(
            "ld.shared.v4.f32 {{%f_qenc, %f_qheld, %f_qheld6, %f_qsc}}, [{smem_addr}];"
        ));
        body.push(format!(
            "st.global.v4.f32 [{ptr_reg}], {{%f_qenc, %f_qheld, %f_qheld6, %f_qsc}};"
        ));
    } else {
        body.push(format!("ld.shared.v4.b32 {{%r_pk0, %r_pk1, %r_pk2, %r_pk3}}, [{smem_addr}];"));
        body.push(format!("st.global.v4.b32 [{ptr_reg}], {{%r_pk0, %r_pk1, %r_pk2, %r_pk3}};"));
    }
}

/// Zero-bank-conflict `B128`-swizzled transpose epilogue for Blackwell `tcgen05` dense swapped-A/B
/// (`C^T[128, tile_m]` in each CTA's TMEM -> `C[tile_m, 128]` row-major output via 2D `TmaStore` /
/// `TmaReduceAdd` or coalesced 16 B `v4` global stores + scalar tail for `Launch::Sums` / unaligned `N`).
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_swapped_ab_epilogue<FRelease: FnMut(&mut Vec<String>)>(
    body: &mut Vec<String>,
    req: GemmPlanRequest,
    epilogue_scales: GemmEpilogueScales,
    plan: GemmLaunchPlan,
    ep_reduce: bool,
    ep_out_ptr: &str,
    tma_ep: Option<BlackwellTmaEpilogue>,
    base_smem_off: u32,
    mut on_tmem_released: FRelease,
) {
    let out_dtype = req.output_dtype;
    let out_elem = out_dtype.element_bytes();
    let atom_cols = 128 / out_elem; // 64 for BF16/F16, 32 for F32
    let n_atoms = 128 / atom_cols; // 2 for BF16/F16, 4 for F32
    let chunk_m = if let Some(ep) = tma_ep {
        ep.box_rows
    } else {
        blackwell_swapped_ab_epilogue_box(
            out_dtype,
            plan.tile_m,
            plan.smem_bytes.saturating_sub(base_smem_off),
            false,
            plan.persistent,
        )
        .0
    };
    assert!(chunk_m > 0, "swapped-AB epilogue SMEM box missing from planned smem_bytes");
    let atom_bytes = chunk_m * 128;
    let n_chunks = plan.tile_m / chunk_m;
    let eb_shift = out_elem.trailing_zeros();
    let ptr_reg = if ep_reduce { "%rd_red_ptr" } else { "%rd_ep_ptr" };
    let al_reg = if ep_reduce { "%r_red_al" } else { "%r_ep_al" };

    if epilogue_scales.has_b_column_scales {
        body.push("add.u32 %r_gcol, %r_bcol, %r_tid;".into());
        body.push("mov.f32 %f_cs, 0f00000000;".into());
        body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
        body.push("@!%p_col_ok bra L_BSW_BCS_DONE;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_gcol, 4;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_b_col_s, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
        body.push("L_BSW_BCS_DONE:".into());
    }

    for ci in 0..n_chunks {
        let m_off = ci * chunk_m;
        let regs: Vec<String> = (0..chunk_m).map(|i| format!("%f{i}")).collect();
        emit_tcgen05_ld_regs(body, &regs, |b, c| {
            let col = m_off + c;
            if col == 0 {
                b.push("mov.u32 %r_tcol, %r_wbase;".into());
            } else {
                b.push(format!("add.u32 %r_tcol, %r_wbase, {col};"));
            }
        });
        if ci + 1 == n_chunks {
            on_tmem_released(body);
        }
        if epilogue_scales.has_tensor_scale() {
            for r in &regs {
                body.push(format!("mul.f32 {r}, {r}, %f_ab_ts;"));
            }
        }
        if epilogue_scales.has_b_column_scales {
            for r in &regs {
                body.push(format!("mul.f32 {r}, {r}, %f_cs;"));
            }
        }
        if let Some(ep) = tma_ep {
            emit_elected_tma_issue(body, "%p_ep_ok", &format!("L_BSW_W_{ci}"), false, |b| {
                b.push(format!("cp.async.bulk.wait_group.read {};", ep.bufs - 1));
            });
            body.push("barrier.sync 1, 128;".into());
            if ep.bufs > 1 {
                body.push(format!("mad.lo.u32 %r_ep_src, %r_ep_buf, {}, %r_smem;", ep.sub_bytes));
                body.push(format!("add.u32 %r_ep_src, %r_ep_src, {};", ep.base_offset));
            } else {
                body.push(format!("add.u32 %r_ep_src, %r_smem, {};", ep.base_offset));
            }
        } else {
            body.push(format!("add.u32 %r_ep_src, %r_smem, {base_smem_off};"));
        }

        // Phase A: zero-bank-conflict `B128`-swizzled `[128, chunk_m] -> [chunk_m, 128]` SMEM transpose.
        match out_dtype {
            GemmOutputDType::F32 => {
                body.push(format!("mad.lo.u32 %r_ep_s, %r_warp, {atom_bytes}, %r_ep_src;"));
                body.push("shr.u32 %r_st0, %r_lane, 2;".into());
                body.push("and.b32 %r_st1, %r_lane, 3;".into());
                body.push("shl.b32 %r_st1, %r_st1, 2;".into());
                for m in 0..chunk_m {
                    let swz_m = m & 7;
                    if swz_m == 0 {
                        body.push("shl.b32 %r_tmp, %r_st0, 4;".into());
                    } else {
                        body.push(format!("xor.b32 %r_tmp, %r_st0, {swz_m};"));
                        body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                    }
                    body.push("add.u32 %r_tmp, %r_tmp, %r_st1;".into());
                    body.push("add.u32 %r_tmp, %r_ep_s, %r_tmp;".into());
                    let off = m * 128;
                    if off == 0 {
                        body.push(format!("st.shared.f32 [%r_tmp], %f{m};"));
                    } else {
                        body.push(format!("st.shared.f32 [%r_tmp + {off}], %f{m};"));
                    }
                }
            }
            GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
                let cvt_x2 = if matches!(out_dtype, GemmOutputDType::Bf16) {
                    "cvt.rn.bf16x2.f32"
                } else {
                    "cvt.rn.f16x2.f32"
                };
                body.push("shr.u32 %r_tmp, %r_warp, 1;".into());
                body.push(format!("mad.lo.u32 %r_ep_s, %r_tmp, {atom_bytes}, %r_ep_src;"));
                body.push("and.b32 %r_tmp, %r_warp, 1;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                body.push("shr.u32 %r_st0, %r_lane, 1;".into());
                body.push("add.u32 %r_st0, %r_st0, %r_tmp;".into());
                body.push("and.b32 %r_st1, %r_st0, 3;".into());
                body.push("shl.b32 %r_st1, %r_st1, 2;".into());
                body.push("shr.u32 %r_st0, %r_st0, 2;".into());
                body.push("and.b32 %r_st2, %r_lane, 1;".into());
                body.push("setp.ne.u32 %p_v, %r_st2, 0;".into());
                body.push("shl.b32 %r_off, %r_st2, 2;".into());
                body.push("shl.b32 %r_lr, %r_st2, 9;".into());
                body.push("add.u32 %r_ep_s, %r_ep_s, %r_lr;".into());
                for m_grp in 0..(chunk_m / 8) {
                    for m0 in 0..4u32 {
                        let m_even = m_grp * 8 + m0;
                        let m_odd = m_even + 4;
                        body.push(format!("selp.f32 %f_ep_tmp, %f{m_even}, %f{m_odd}, %p_v;"));
                        body.push("mov.b32 %b_qsi, %f_ep_tmp;".into());
                        body.push("shfl.sync.bfly.b32 %b_qso, %b_qsi, 1, 31, 0xffffffff;".into());
                        body.push("mov.b32 %f_ep_tmp2, %b_qso;".into());
                        body.push(format!("selp.f32 %f_qenc, %f_ep_tmp2, %f{m_even}, %p_v;"));
                        body.push(format!("selp.f32 %f_qheld, %f{m_odd}, %f_ep_tmp2, %p_v;"));
                        body.push(format!("{cvt_x2} %r_pk0, %f_qheld, %f_qenc;"));
                        body.push("xor.b32 %r_tmp, %r_st0, %r_off;".into());
                        if m0 > 0 {
                            body.push(format!("xor.b32 %r_tmp, %r_tmp, {m0};"));
                        }
                        body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                        body.push("add.u32 %r_tmp, %r_tmp, %r_st1;".into());
                        body.push("add.u32 %r_tmp, %r_ep_s, %r_tmp;".into());
                        let off = m_even * 128;
                        if off == 0 {
                            body.push("st.shared.b32 [%r_tmp], %r_pk0;".into());
                        } else {
                            body.push(format!("st.shared.b32 [%r_tmp + {off}], %r_pk0;"));
                        }
                    }
                }
            }
            _ => unreachable!("blackwell swapped-AB supports BF16, F16, and F32 outputs"),
        }

        // Phase B: 2D `TmaStore`/`TmaReduceAdd` or coalesced 16 B `v4` global drain + scalar tail.
        if let Some(ep) = tma_ep {
            body.push("fence.proxy.async.shared::cta;".into());
            body.push("barrier.sync 1, 128;".into());
            emit_elected_tma_issue(body, "%p_ep_ok", &format!("L_BSW_S_{ci}"), false, |b| {
                if m_off == 0 {
                    b.push("mov.u32 %r_ep_r, %r_ep_rb;".into());
                } else {
                    b.push(format!("add.u32 %r_ep_r, %r_ep_rb, {m_off};"));
                }
                b.push("setp.ge.u32 %p_col_ok, %r_ep_r, %r_M;".into());
                b.push(format!("@%p_col_ok bra L_BSW_SKIP_{ci};"));
                for a in 0..n_atoms {
                    if a == 0 {
                        b.push("mov.u32 %r_dst, %r_bcol;".into());
                        b.push("mov.u32 %r_ep_s, %r_ep_src;".into());
                    } else {
                        b.push(format!("add.u32 %r_dst, %r_bcol, {};", a * atom_cols));
                        b.push(format!("add.u32 %r_ep_s, %r_ep_src, {};", a * atom_bytes));
                    }
                    b.push("setp.ge.u32 %p_col_ok, %r_dst, %r_ldo;".into());
                    b.push(format!("@%p_col_ok bra L_BSW_OOB_{ci}_{a};"));
                    cute::emit_tma_copy(
                        b,
                        2,
                        if ep_reduce { TmaCopyMode::ReduceAdd } else { TmaCopyMode::Store },
                        "%r_ep_s",
                        "%rd_tmap_out",
                        &["%r_dst", "%r_ep_r"],
                    );
                    b.push(format!("L_BSW_OOB_{ci}_{a}:"));
                }
                b.push(format!("L_BSW_SKIP_{ci}:"));
                b.push("cp.async.bulk.commit_group;".into());
            });
            if ep.bufs > 1 {
                body.push("xor.b32 %r_ep_buf, %r_ep_buf, 1;".into());
            }
        } else {
            body.push("barrier.sync 1, 128;".into());
            body.push("and.b32 %r_off, %r_tid, 7;".into());
            body.push("shr.u32 %r_ep_r, %r_tid, 3;".into());
            let passes = chunk_m.div_ceil(16);
            for a in 0..n_atoms {
                let col_off = a * atom_cols;
                let a_off = a * atom_bytes;
                if col_off == 0 {
                    body.push("mov.u32 %r_dst, %r_bcol;".into());
                } else {
                    body.push(format!("add.u32 %r_dst, %r_bcol, {col_off};"));
                }
                if a_off == 0 {
                    body.push("mov.u32 %r_ep_s, %r_ep_src;".into());
                } else {
                    body.push(format!("add.u32 %r_ep_s, %r_ep_src, {a_off};"));
                }
                let fall_lbl = format!("L_BSW_F_{ci}_{a}");
                emit_blackwell_vec_bounds_and_align_guard(
                    body, "%r_dst", "%r_ldo", atom_cols, out_elem, 15, ep_out_ptr, al_reg, &fall_lbl,
                );

                for g in 0..passes {
                    if g == 0 {
                        body.push("mov.u32 %r_lr, %r_ep_r;".into());
                    } else {
                        body.push(format!("add.u32 %r_lr, %r_ep_r, {};", g * 16));
                    }
                    if m_off == 0 {
                        body.push("add.u32 %r_c1, %r_ep_rb, %r_lr;".into());
                    } else {
                        body.push(format!("add.u32 %r_c1, %r_ep_rb, {m_off};"));
                        body.push("add.u32 %r_c1, %r_c1, %r_lr;".into());
                    }
                    body.push("setp.lt.u32 %p_store, %r_c1, %r_M;".into());
                    if chunk_m < 16 {
                        body.push(format!("setp.lt.u32 %p_v, %r_lr, {chunk_m};"));
                        body.push("and.pred %p_store, %p_store, %p_v;".into());
                    }
                    let skip_lbl = format!("L_BSW_SK_{ci}_{a}_{g}");
                    body.push(format!("@!%p_store bra {skip_lbl};"));
                    body.push("and.b32 %r_tmp, %r_lr, 7;".into());
                    body.push("xor.b32 %r_tmp, %r_tmp, %r_off;".into());
                    body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                    body.push("shl.b32 %r_st0, %r_lr, 7;".into());
                    body.push("add.u32 %r_st0, %r_st0, %r_tmp;".into());
                    body.push("add.u32 %r_st0, %r_st0, %r_ep_s;".into());
                    body.push("mul.wide.u32 %rd_ep_off, %r_c1, %r_ldo;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_dst;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    if eb_shift > 0 {
                        body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {eb_shift};"));
                    }
                    body.push("shl.b32 %r_tmp, %r_off, 4;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push(format!("add.u64 {ptr_reg}, {ep_out_ptr}, %rd_ep_off;"));
                    emit_blackwell_smem_v4_global_store(
                        body, ep_reduce, out_dtype, "%r_st0", ptr_reg, al_reg, &skip_lbl,
                    );
                    body.push(format!("{skip_lbl}:"));
                }
                body.push(format!("bra L_BSW_D_{ci}_{a};"));

                // Scalar tail fallback for unaligned `N` or partial trailing atom.
                body.push(format!("L_BSW_F_{ci}_{a}:"));
                body.push(format!("setp.lt.u32 %p_col_ok, %r_tid, {atom_cols};"));
                body.push(format!("@!%p_col_ok bra L_BSW_D_{ci}_{a};"));
                body.push("add.u32 %r_lc, %r_dst, %r_tid;".into());
                body.push("setp.lt.u32 %p_col_ok, %r_lc, %r_ldo;".into());
                body.push(format!("@!%p_col_ok bra L_BSW_D_{ci}_{a};"));
                body.push(format!("shl.b32 %r_st1, %r_tid, {eb_shift};"));
                body.push("shr.u32 %r_st0, %r_st1, 4;".into());
                body.push("and.b32 %r_st1, %r_st1, 15;".into());
                body.push("mov.u32 %r_lr, 0;".into());
                body.push(format!("L_BSW_FL_{ci}_{a}:"));
                body.push(format!("setp.ge.u32 %p_v, %r_lr, {chunk_m};"));
                body.push(format!("@%p_v bra L_BSW_D_{ci}_{a};"));
                if m_off == 0 {
                    body.push("add.u32 %r_c1, %r_ep_rb, %r_lr;".into());
                } else {
                    body.push(format!("add.u32 %r_c1, %r_ep_rb, {m_off};"));
                    body.push("add.u32 %r_c1, %r_c1, %r_lr;".into());
                }
                body.push("setp.lt.u32 %p_store, %r_c1, %r_M;".into());
                body.push(format!("@!%p_store bra L_BSW_D_{ci}_{a};"));
                body.push("and.b32 %r_tmp, %r_lr, 7;".into());
                body.push("xor.b32 %r_tmp, %r_tmp, %r_st0;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                body.push("add.u32 %r_tmp, %r_tmp, %r_st1;".into());
                body.push("shl.b32 %r_st2, %r_lr, 7;".into());
                body.push("add.u32 %r_tmp, %r_tmp, %r_st2;".into());
                body.push("add.u32 %r_tmp, %r_tmp, %r_ep_s;".into());
                body.push("mul.wide.u32 %rd_ep_off, %r_c1, %r_ldo;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_lc;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                if eb_shift > 0 {
                    body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {eb_shift};"));
                }
                body.push(format!("add.u64 {ptr_reg}, {ep_out_ptr}, %rd_ep_off;"));
                if ep_reduce {
                    body.push("ld.shared.f32 %f_ep_tmp, [%r_tmp];".into());
                    body.push(format!("red.global.add.f32 [{ptr_reg}], %f_ep_tmp;"));
                } else if matches!(out_dtype, GemmOutputDType::F32) {
                    body.push("ld.shared.f32 %f_ep_tmp, [%r_tmp];".into());
                    body.push(format!("st.global.f32 [{ptr_reg}], %f_ep_tmp;"));
                } else {
                    body.push("ld.shared.b16 %h0, [%r_tmp];".into());
                    body.push(format!("st.global.b16 [{ptr_reg}], %h0;"));
                }
                body.push("add.u32 %r_lr, %r_lr, 1;".into());
                body.push(format!("bra L_BSW_FL_{ci}_{a};"));
                body.push(format!("L_BSW_D_{ci}_{a}:"));
            }
            body.push("barrier.sync 1, 128;".into());
        }
    }
}

/// Warp-local SMEM coalesced epilogue stores for Blackwell `tcgen05` (`128/64/32 B/row`, zero CTA
/// barrier, zero row-table SMEM, zero bank conflicts): stages each warp's `rows_per_warp × sub_bytes`
/// slice via `emit_blackwell_smem_epilogue_phase_a`, syncs intra-warp (`bar.warp.sync`), then issues
/// batched 128/64/32 B coalesced `st.global.v4`, Split-K `red.global.add.v4.f32`, or coalesced
/// accumulate / residual-add (`ld.global.v4` + add + `st.global.v4`, with 4-pass MLP batching).
/// Falls back cleanly to `emit_coalesced_row_stores` (with `emit_accumulated` when `add_in` is
/// `Some`) on partial/unaligned boundary sub-chunks.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_blackwell_smem_coalesced_stores(
    body: &mut Vec<String>,
    smem_ep: Option<BlackwellWarpSmem>,
    local_m: u32,
    layout_b: bool,
    regs: &[String],
    out_dtype: GemmOutputDType,
    dense_split_k: bool,
    vec_red: bool,
    out_ptr: &str,
    add_in: Option<CoalescedAdd<'_>>,
    row_reg: &str,
    arow_base_reg: &str,
    col_base_reg: &str,
    ldo_reg: &str,
    row_lim_reg: &str,
    is_scattered: bool,
    tag: &str,
) {
    let elem_bytes: u32 = match out_dtype {
        GemmOutputDType::F32 => 4,
        GemmOutputDType::Bf16 | GemmOutputDType::F16 => 2,
        GemmOutputDType::F8E4M3 => 1,
        _ => 0,
    };
    let n = regs.len() as u32;
    let is_acc = matches!(add_in, Some(CoalescedAdd::Accumulate(_)));
    let stage_dtype = blackwell_smem_coalesced_stage_dtype(out_dtype, add_in.is_some());
    let stage_elem_bytes = stage_dtype.element_bytes();
    let sub_bytes: u32 = smem_ep.map_or(0, |ep| {
        blackwell_smem_coalesced_sub_bytes(
            ep.row_bytes,
            n,
            local_m,
            out_dtype,
            dense_split_k,
            vec_red,
            add_in.is_some(),
            is_scattered,
        )
    });
    let Some(ep) = smem_ep.filter(|_| sub_bytes > 0) else {
        if let Some(add) = add_in {
            for (i, reg) in regs.iter().enumerate() {
                body.push(format!("add.u32 %r_c1, {col_base_reg}, {i};"));
                body.push(format!("setp.lt.u32 %p_col_ok, %r_c1, {ldo_reg};"));
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_BWA_NO_{tag}_{i};"));
                crate::codegen::gemm::epilogue::emit_accumulated(
                    body, reg, out_dtype, add.ptr(), row_reg, "%r_c1", ldo_reg,
                );
                body.push(format!("L_BWA_NO_{tag}_{i}:"));
            }
        }
        emit_coalesced_row_stores(
            body, regs, out_dtype, dense_split_k, vec_red, out_ptr, row_reg, col_base_reg, ldo_reg, tag,
        );
        return;
    };
    let swz = blackwell_epilogue_swizzle(sub_bytes);
    let rows_per_warp = if layout_b { 32 } else { local_m / 4 }; // 16 or 32
    // Use the fixed per-warp `smem_ep` reservation (`rows_per_warp * ep.row_bytes`) so peer warps
    // remain strictly disjoint even when `sub_bytes < ep.row_bytes` or side staging precedes stores.
    let warp_bytes = rows_per_warp * ep.row_bytes;
    let warp_shift = warp_bytes.trailing_zeros();
    let sub_elems = sub_bytes / stage_elem_bytes;
    let n_subs = n / sub_elems;
    let vec_bytes = blackwell_smem_coalesced_vec_bytes(out_dtype, add_in.is_some(), sub_bytes);
    let is_narrow_add_any =
        add_in.is_some() && matches!(out_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16);
    let is_narrow_add_v4 = is_narrow_add_any && vec_bytes == 16;
    let is_narrow_add = is_narrow_add_any && vec_bytes == 8;
    let vecs = (sub_elems * elem_bytes) / vec_bytes; // 2, 4, or 8
    let v_shift = vecs.trailing_zeros(); // 1, 2, or 3
    let rows_per_pass = 32 / vecs; // 16, 8, or 4
    let passes = rows_per_warp / rows_per_pass; // 1, 2, 4, or 8
    let vec_shift = vec_bytes.trailing_zeros(); // 3 (v2.b32) or 4 (v4)
    let align_mask = vec_bytes - 1; // 7 or 15
    let row_shift = swz.bytes().trailing_zeros();
    let ptr_reg = if dense_split_k { "%rd_red_ptr" } else { "%rd_ep_ptr" };
    let al_reg = if dense_split_k { "%r_red_al" } else { "%r_tmp" };

    body.push(format!("shl.b32 %r_sbase, %r_warp, {warp_shift};"));
    body.push(format!("add.u32 %r_sbase, %r_sbase, {};", ep.off));
    body.push("add.u32 %r_sbase, %r_sbase, %r_smem;".into());
    if is_scattered {
        body.push(format!("selp.u32 %r_lc, {row_reg}, 0xFFFFFFFF, %p_row_ok;"));
    }
    // Keep separate alignment checks (not bit-OR combined) so `protocol.rs`'s abstract
    // interpreter retains exact pointer/stride alignment facts across all ABI-wide checks.
    // For plain stores (`!dense_split_k && add_in.is_none()`), run Phase A unconditionally first
    // so the cold unaligned/partial fallback `L_BWS_FALL` drains from warp-local SMEM via one
    // tiny rolled loop instead of duplicating 64-col unrolled scalar stores across every chunk
    // (cutting `GroupedGmm` SASS size by >3× to fit L1 instruction cache).
    let rolled_smem_fall = add_in.is_none()
        && !dense_split_k
        && matches!(
            out_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F8E4M3
        );
    for sub in 0..n_subs {
        let sub_off = sub * sub_elems;
        if sub_off == 0 {
            body.push(format!("mov.u32 %r_dst, {col_base_reg};"));
        } else {
            body.push(format!("add.u32 %r_dst, {col_base_reg}, {sub_off};"));
        }
        let fall_lbl = format!("L_BWS_FALL_{tag}_{sub}");
        let slice = &regs[sub_off as usize..(sub_off + sub_elems) as usize];
        let emit_phase_a = |body: &mut Vec<String>| {
            emit_blackwell_smem_epilogue_phase_a(
                body,
                if layout_b { 128 } else { local_m },
                "%r_lane",
                slice,
                stage_dtype,
                "%r_sbase",
                &format!("W_{tag}_{sub}"),
            );
            body.push("bar.warp.sync 0xffffffff;".into());
        };
        if rolled_smem_fall {
            emit_phase_a(body);
        }
        emit_blackwell_vec_bounds_and_align_guard(
            body, "%r_dst", ldo_reg, sub_elems, elem_bytes, align_mask, out_ptr, al_reg, &fall_lbl,
        );
        if let Some(add) = add_in {
            body.push(format!("cvt.u32.u64 %r_ep_al, {};", add.ptr()));
            body.push(format!("and.b32 %r_ep_al, %r_ep_al, {align_mask};"));
            body.push("setp.eq.u32 %p_col_ok, %r_ep_al, 0;".into());
            body.push(format!("@!%p_col_ok bra {fall_lbl};"));
        }

        // 1. Phase A: zero-bank-conflict warp-local SMEM staging (already emitted above for `rolled_smem_fall`).
        if !rolled_smem_fall {
            emit_phase_a(body);
        }

        // 2. Phase B: coalesced global reads/writes (`2/4/8` lanes × `vec_bytes`/lane per row).
        body.push(format!("and.b32 %r_off, %r_lane, {};", vecs - 1));
        body.push(format!("shl.b32 %r_ep_gv, %r_off, {vec_shift};"));
        let eb_shift = elem_bytes.trailing_zeros();

        let emit_ep_row_base = |body: &mut Vec<String>| {
            if layout_b {
                body.push("and.b32 %r_tmp, %r_warp, 1;".into());
                body.push(format!("mad.lo.u32 %r_ep_rb, %r_tmp, 32, {arow_base_reg};"));
            } else {
                body.push(format!("mad.lo.u32 %r_ep_rb, %r_warp, {rows_per_warp}, {arow_base_reg};"));
            }
            body.push(format!("shr.u32 %r_ep_r, %r_lane, {v_shift};"));
        };

        if is_narrow_add_v4 {
            let add_ptr = add_in.unwrap().ptr();
            let cvt_pack = if matches!(out_dtype, GemmOutputDType::Bf16) {
                "cvt.rn.bf16x2.f32"
            } else {
                "cvt.rn.f16x2.f32"
            };
            let batch = blackwell_narrow_add_v4_batch(n_subs, passes);
            emit_ep_row_base(body);
            body.push("shl.b32 %r_ep_gv, %r_off, 3;".into());
            body.push("shl.b32 %r_st0, %r_off, 1;".into());
            let emit_smem_pair = |body: &mut Vec<String>, lr: &str, dst_lo: &str, dst_hi: &str| {
                emit_blackwell_epilogue_row_xor(body, swz, lr, "%r_tmp");
                body.push(format!("shl.b32 %r_st2, {lr}, {row_shift};"));
                body.push("add.u32 %r_st2, %r_st2, %r_sbase;".into());
                body.push("xor.b32 %r_st1, %r_tmp, %r_st0;".into());
                body.push("shl.b32 %r_st1, %r_st1, 4;".into());
                body.push(format!("add.u32 {dst_lo}, %r_st2, %r_st1;"));
                body.push("xor.b32 %r_st1, %r_st0, 1;".into());
                body.push("xor.b32 %r_st1, %r_tmp, %r_st1;".into());
                body.push("shl.b32 %r_st1, %r_st1, 4;".into());
                body.push(format!("add.u32 {dst_hi}, %r_st2, %r_st1;"));
            };
            let scratch8 = [
                "%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc",
                "%f_qodd", "%f_qdec", "%f_qden", "%f_qinv",
            ];
            let emit_ep_row_step = |body: &mut Vec<String>, r_add: u32, k: u32| {
                if r_add == 0 {
                    body.push("mov.u32 %r_lr, %r_ep_r;".into());
                } else {
                    body.push(format!("add.u32 %r_lr, %r_ep_r, {r_add};"));
                }
                body.push("add.u32 %r_c1, %r_ep_rb, %r_lr;".into());
                body.push(format!("setp.lt.u32 %p_ep_ok{k}, %r_c1, {row_lim_reg};"));
            };
            for grp in (0..passes).step_by(batch as usize) {
                for k in 0..batch {
                    emit_ep_row_step(body, (grp + k) * rows_per_pass, k);
                    body.push(format!("mul.wide.u32 %rd_ep_off, %r_c1, {ldo_reg};"));
                    body.push("add.u32 %r_tmp, %r_dst, %r_ep_gv;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push(format!("shl.b64 %rd_ep_ptr, %rd_ep_off, {eb_shift};"));
                    body.push(format!("add.u64 %rd_ep_ptr{k}, {out_ptr}, %rd_ep_ptr;"));
                    body.push(format!("add.u64 %rd_acc_ptr{k}, {add_ptr}, %rd_ep_ptr;"));
                }
                for k in 0..batch as usize {
                    let p0 = k * 4;
                    body.push(format!(
                        "@%p_ep_ok{k} ld.global.v4.b32 {{%r_pk{p0},%r_pk{},%r_pk{},%r_pk{}}}, [%rd_acc_ptr{k}];",
                        p0 + 1, p0 + 2, p0 + 3
                    ));
                }
                for k in 0..batch {
                    let r_add = (grp + k) * rows_per_pass;
                    if r_add == 0 {
                        body.push("mov.u32 %r_lr, %r_ep_r;".into());
                    } else {
                        body.push(format!("add.u32 %r_lr, %r_ep_r, {r_add};"));
                    }
                    emit_smem_pair(body, "%r_lr", "%r_ep_s0", "%r_ep_s1");
                    body.push(format!(
                        "@%p_ep_ok{k} ld.shared.v4.f32 {{{},{},{},{}}}, [%r_ep_s0];",
                        scratch8[0], scratch8[1], scratch8[2], scratch8[3]
                    ));
                    body.push(format!(
                        "@%p_ep_ok{k} ld.shared.v4.f32 {{{},{},{},{}}}, [%r_ep_s1];",
                        scratch8[4], scratch8[5], scratch8[6], scratch8[7]
                    ));
                    let p0 = (k as usize) * 4;
                    let pred = format!("@%p_ep_ok{k} ");
                    for p in 0..4usize {
                        let w = format!("%r_pk{}", p0 + p);
                        crate::codegen::gemm::epilogue::emit_unpack_add_f32_pair(
                            body, out_dtype, &pred, &w, scratch8[2 * p], scratch8[2 * p + 1],
                        );
                        body.push(format!(
                            "{pred}{cvt_pack} {w}, {}, {};",
                            scratch8[2 * p + 1], scratch8[2 * p]
                        ));
                    }
                    body.push(format!(
                        "{pred}st.global.v4.b32 [%rd_ep_ptr{k}], {{%r_pk{p0},%r_pk{},%r_pk{},%r_pk{}}};",
                        p0 + 1, p0 + 2, p0 + 3
                    ));
                }
            }
        } else {
            // Split-K `red.global.add.v4.f32` uses branch-guarded passes (`@!%p_store bra`) so
            // `protocol.rs` narrows `r_c1 < row_lim` and alignment directly on the reduction address.
            let batch: u32 = if is_scattered || dense_split_k {
                1
            } else if is_narrow_add {
                if sub_elems >= 16 && passes >= 4 && passes.is_multiple_of(4) {
                    4
                } else if passes >= 2 && passes.is_multiple_of(2) {
                    2
                } else {
                    1
                }
            } else if add_in.is_some() {
                if n_subs == 1 && n >= 32 && passes >= 4 && passes.is_multiple_of(4) {
                    4
                } else if passes >= 2 && passes.is_multiple_of(2) {
                    2
                } else {
                    1
                }
            } else if passes >= 4 && passes.is_multiple_of(4) {
                4
            } else if passes >= 2 && passes.is_multiple_of(2) {
                2
            } else {
                1
            };
            let emit_smem_addr = |body: &mut Vec<String>, lr: &str, dst: &str| {
                emit_blackwell_epilogue_row_xor(body, swz, lr, "%r_tmp");
                body.push("xor.b32 %r_tmp, %r_tmp, %r_off;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                body.push(format!("shl.b32 {dst}, {lr}, {row_shift};"));
                body.push(format!("add.u32 {dst}, {dst}, %r_tmp;"));
                body.push(format!("add.u32 {dst}, {dst}, %r_sbase;"));
            };

            if batch > 1 {
                emit_ep_row_base(body);
                for grp in (0..passes).step_by(batch as usize) {
                    for k in 0..batch {
                        let r_add = (grp + k) * rows_per_pass;
                        let set_lr = if r_add == 0 {
                            "mov.u32 %r_lr, %r_ep_r;".to_owned()
                        } else {
                            format!("add.u32 %r_lr, %r_ep_r, {r_add};")
                        };
                        body.push(set_lr);
                        body.push("add.u32 %r_c1, %r_ep_rb, %r_lr;".into());
                        body.push(format!("setp.lt.u32 %p_ep_ok{k}, %r_c1, {row_lim_reg};"));
                        emit_smem_addr(body, "%r_lr", &format!("%r_ep_s{k}"));
                        body.push(format!("mul.wide.u32 %rd_ep_off, %r_c1, {ldo_reg};"));
                        body.push("cvt.u64.u32 %rd_ep_ptr, %r_dst;".into());
                        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                        if eb_shift > 0 {
                            body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {eb_shift};"));
                        }
                        body.push("cvt.u64.u32 %rd_ep_ptr, %r_ep_gv;".into());
                        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                        body.push(format!("add.u64 %rd_ep_ptr{k}, {out_ptr}, %rd_ep_off;"));
                        if let Some(add) = add_in {
                            body.push(format!("add.u64 %rd_acc_ptr{k}, {}, %rd_ep_off;", add.ptr()));
                        }
                    }
                    if is_narrow_add {
                        let pack_op = match out_dtype {
                            GemmOutputDType::Bf16 => "cvt.rn.bf16x2.f32",
                            GemmOutputDType::F16 => "cvt.rn.f16x2.f32",
                            _ => unreachable!(),
                        };
                        let f_groups: [[String; 4]; 4] = if batch == 4 {
                            std::array::from_fn(|k| {
                                std::array::from_fn(|i| slice[k * 4 + i].clone())
                            })
                        } else {
                            [
                                ["%f_qenc".into(), "%f_qheld".into(), "%f_qheld6".into(), "%f_qsc".into()],
                                ["%f_qodd".into(), "%f_qdec".into(), "%f_qden".into(), "%f_qinv".into()],
                                Default::default(),
                                Default::default(),
                            ]
                        };
                        for (k, fg) in f_groups.iter().enumerate().take(batch as usize) {
                            body.push(format!(
                                "@%p_ep_ok{k} ld.shared.v4.f32 {{{}}}, [%r_ep_s{k}];",
                                fg.join(",")
                            ));
                        }
                        for k in 0..batch as usize {
                            let p = k * 2;
                            body.push(format!(
                                "@%p_ep_ok{k} ld.global.v2.b32 {{%r_pk{p}, %r_pk{}}}, [%rd_acc_ptr{k}];",
                                p + 1
                            ));
                        }
                        for (k, fg) in f_groups.iter().enumerate().take(batch as usize) {
                            let pred = format!("@%p_ep_ok{k} ");
                            let (w0, w1) = (format!("%r_pk{}", k * 2), format!("%r_pk{}", k * 2 + 1));
                            crate::codegen::gemm::epilogue::emit_unpack_add_f32_pair(
                                body, out_dtype, &pred, &w0, &fg[0], &fg[1],
                            );
                            body.push(format!("{pred}{pack_op} {w0}, {}, {};", fg[1], fg[0]));
                            crate::codegen::gemm::epilogue::emit_unpack_add_f32_pair(
                                body, out_dtype, &pred, &w1, &fg[2], &fg[3],
                            );
                            body.push(format!("{pred}{pack_op} {w1}, {}, {};", fg[3], fg[2]));
                        }
                        for k in 0..batch as usize {
                            let p = k * 2;
                            body.push(format!(
                                "@%p_ep_ok{k} st.global.v2.b32 [%rd_ep_ptr{k}], {{%r_pk{p}, %r_pk{}}};",
                                p + 1
                            ));
                        }
                    } else if let Some(add) = add_in {
                        if is_acc {
                            // When aliased in-place (`out == acc_in`), fire-and-forget posted `red.global.add.v4.f32`
                            // eliminates the blocking `ld.global.v4.f32` round-trip that stalls TMEM release.
                            body.push(format!("setp.eq.u64 %p_col_ok, {out_ptr}, {};", add.ptr()));
                            body.push(format!("@!%p_col_ok bra L_BWS_OAC_{tag}_{sub}_{grp};"));
                            if batch == 4 {
                                for k in 0..4usize {
                                    let s = k * 4;
                                    body.push(format!(
                                        "@%p_ep_ok{k} ld.shared.v4.f32 {{{}}}, [%r_ep_s{k}];",
                                        slice[s..s + 4].join(",")
                                    ));
                                }
                                for k in 0..4usize {
                                    let s = k * 4;
                                    body.push(format!("@!%p_ep_ok{k} bra L_BWS_IR_{tag}_{sub}_{grp}_{k};"));
                                    body.push(format!("cvt.u32.u64 %r_ep_al, %rd_ep_ptr{k};"));
                                    body.push("and.b32 %r_ep_al, %r_ep_al, 15;".into());
                                    body.push("setp.eq.u32 %p_col_ok, %r_ep_al, 0;".into());
                                    body.push(format!("@!%p_col_ok bra L_BWS_IR_{tag}_{sub}_{grp}_{k};"));
                                    body.push(format!(
                                        "red.global.add.v4.f32 [%rd_ep_ptr{k}], {{{}}};",
                                        slice[s..s + 4].join(",")
                                    ));
                                    body.push(format!("L_BWS_IR_{tag}_{sub}_{grp}_{k}:"));
                                }
                            } else {
                                let s0 = ["%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc"];
                                let s1 = ["%f_qodd", "%f_qdec", "%f_qden", "%f_qinv"];
                                body.push(format!("@%p_ep_ok0 ld.shared.v4.f32 {{{}}}, [%r_ep_s0];", s0.join(",")));
                                body.push(format!("@%p_ep_ok1 ld.shared.v4.f32 {{{}}}, [%r_ep_s1];", s1.join(",")));
                                for (k, sr) in [(0usize, s0.join(",")), (1usize, s1.join(","))] {
                                    body.push(format!("@!%p_ep_ok{k} bra L_BWS_IR_{tag}_{sub}_{grp}_{k};"));
                                    body.push(format!("cvt.u32.u64 %r_ep_al, %rd_ep_ptr{k};"));
                                    body.push("and.b32 %r_ep_al, %r_ep_al, 15;".into());
                                    body.push("setp.eq.u32 %p_col_ok, %r_ep_al, 0;".into());
                                    body.push(format!("@!%p_col_ok bra L_BWS_IR_{tag}_{sub}_{grp}_{k};"));
                                    body.push(format!("red.global.add.v4.f32 [%rd_ep_ptr{k}], {{{sr}}};"));
                                    body.push(format!("L_BWS_IR_{tag}_{sub}_{grp}_{k}:"));
                                }
                            }
                            body.push(format!("bra L_BWS_ACD_{tag}_{sub}_{grp};"));
                            body.push(format!("L_BWS_OAC_{tag}_{sub}_{grp}:"));
                        }
                        if batch == 4 {
                            for k in 0..4usize {
                                let s = k * 4;
                                body.push(format!(
                                    "@%p_ep_ok{k} ld.shared.v4.f32 {{{}}}, [%r_ep_s{k}];",
                                    slice[s..s + 4].join(",")
                                ));
                            }
                            for k in 0..4usize {
                                let a = 16 + k * 4;
                                body.push(format!(
                                    "@%p_ep_ok{k} ld.global.v4.f32 {{{}}}, [%rd_acc_ptr{k}];",
                                    slice[a..a + 4].join(",")
                                ));
                            }
                            for k in 0..4usize {
                                let (s, a) = (k * 4, 16 + k * 4);
                                for i in 0..4usize {
                                    body.push(format!(
                                        "@%p_ep_ok{k} add.f32 {}, {}, {};",
                                        slice[s + i], slice[s + i], slice[a + i]
                                    ));
                                }
                            }
                            for k in 0..4usize {
                                let s = k * 4;
                                body.push(format!(
                                    "@%p_ep_ok{k} st.global.v4.f32 [%rd_ep_ptr{k}], {{{}}};",
                                    slice[s..s + 4].join(",")
                                ));
                            }
                        } else {
                            let s0 = ["%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc"];
                            let s1 = ["%f_qodd", "%f_qdec", "%f_qden", "%f_qinv"];
                            let a0 = ["%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig"];
                            let a1 = ["%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig"];
                            body.push(format!("@%p_ep_ok0 ld.shared.v4.f32 {{{}}}, [%r_ep_s0];", s0.join(",")));
                            body.push(format!("@%p_ep_ok1 ld.shared.v4.f32 {{{}}}, [%r_ep_s1];", s1.join(",")));
                            body.push(format!("@%p_ep_ok0 ld.global.v4.f32 {{{}}}, [%rd_acc_ptr0];", a0.join(",")));
                            body.push(format!("@%p_ep_ok1 ld.global.v4.f32 {{{}}}, [%rd_acc_ptr1];", a1.join(",")));
                            for i in 0..4 {
                                body.push(format!("@%p_ep_ok0 add.f32 {}, {}, {};", s0[i], s0[i], a0[i]));
                                body.push(format!("@%p_ep_ok1 add.f32 {}, {}, {};", s1[i], s1[i], a1[i]));
                            }
                            body.push(format!("@%p_ep_ok0 st.global.v4.f32 [%rd_ep_ptr0], {{{}}};", s0.join(",")));
                            body.push(format!("@%p_ep_ok1 st.global.v4.f32 [%rd_ep_ptr1], {{{}}};", s1.join(",")));
                        }
                        if is_acc {
                            body.push(format!("L_BWS_ACD_{tag}_{sub}_{grp}:"));
                        }
                    } else {
                        for k in 0..batch {
                            let p0 = k * 4;
                            body.push(format!(
                                "@%p_ep_ok{k} ld.shared.v4.b32 {{%r_pk{p0},%r_pk{},%r_pk{},%r_pk{}}}, [%r_ep_s{k}];",
                                p0 + 1, p0 + 2, p0 + 3
                            ));
                        }
                        for k in 0..batch {
                            let p0 = k * 4;
                            body.push(format!(
                                "@%p_ep_ok{k} st.global.v4.b32 [%rd_ep_ptr{k}], {{%r_pk{p0},%r_pk{},%r_pk{},%r_pk{}}};",
                                p0 + 1, p0 + 2, p0 + 3
                            ));
                        }
                    }
                }
            } else {
                for g in 0..passes {
                    body.push(format!("shr.u32 %r_lr, %r_lane, {v_shift};"));
                    if g > 0 {
                        body.push(format!("add.u32 %r_lr, %r_lr, {};", g * rows_per_pass));
                    }
                    if is_scattered {
                        body.push("mov.b32 %b_qsi, %r_lc;".into());
                        body.push("shfl.sync.idx.b32 %b_qso, %b_qsi, %r_lr, 31, 0xffffffff;".into());
                        body.push("mov.b32 %r_c1, %b_qso;".into());
                        body.push("setp.lt.u32 %p_store, %r_c1, %r_M_out;".into());
                        body.push("setp.ne.u32 %p_col_ok, %r_c1, 0xFFFFFFFF;".into());
                        body.push("and.pred %p_store, %p_store, %p_col_ok;".into());
                    } else {
                        if layout_b {
                            body.push("and.b32 %r_tmp, %r_warp, 1;".into());
                            body.push(format!("mad.lo.u32 %r_c1, %r_tmp, 32, {arow_base_reg};"));
                        } else {
                            body.push(format!("mad.lo.u32 %r_c1, %r_warp, {rows_per_warp}, {arow_base_reg};"));
                        }
                        body.push("add.u32 %r_c1, %r_c1, %r_lr;".into());
                        body.push(format!("setp.lt.u32 %p_store, %r_c1, {row_lim_reg};"));
                    }
                    body.push(format!("@!%p_store bra L_BWS_SK_{tag}_{sub}_{g};"));
                    emit_smem_addr(body, "%r_lr", "%r_tcol");
                    body.push(format!("mul.wide.u32 %rd_ep_off, %r_c1, {ldo_reg};"));
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_dst;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    if eb_shift > 0 {
                        body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {eb_shift};"));
                    }
                    body.push(format!("add.u64 {ptr_reg}, {out_ptr}, %rd_ep_off;"));
                    body.push(format!("shl.b32 %r_tmp, %r_off, {vec_shift};"));
                    body.push("cvt.u64.u32 %rd_ep_off, %r_tmp;".into());
                    body.push(format!("add.u64 {ptr_reg}, {ptr_reg}, %rd_ep_off;"));
                    if is_narrow_add {
                        let add_ptr = add_in.expect("narrow_add requires add_in").ptr();
                        let pack_op = match out_dtype {
                            GemmOutputDType::Bf16 => "cvt.rn.bf16x2.f32",
                            GemmOutputDType::F16 => "cvt.rn.f16x2.f32",
                            _ => unreachable!(),
                        };
                        body.push(format!("sub.u64 %rd_acc_ptr0, {ptr_reg}, {out_ptr};"));
                        body.push(format!("add.u64 %rd_acc_ptr0, {add_ptr}, %rd_acc_ptr0;"));
                        body.push("ld.shared.v4.f32 {%f_qenc, %f_qheld, %f_qheld6, %f_qsc}, [%r_tcol];".into());
                        body.push("ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_acc_ptr0];".into());
                        crate::codegen::gemm::epilogue::emit_unpack_add_f32_pair(
                            body, out_dtype, "", "%r_pk0", "%f_qenc", "%f_qheld",
                        );
                        body.push(format!("{pack_op} %r_pk0, %f_qheld, %f_qenc;"));
                        crate::codegen::gemm::epilogue::emit_unpack_add_f32_pair(
                            body, out_dtype, "", "%r_pk1", "%f_qheld6", "%f_qsc",
                        );
                        body.push(format!("{pack_op} %r_pk1, %f_qsc, %f_qheld6;"));
                        body.push(format!("st.global.v2.b32 [{ptr_reg}], {{%r_pk0, %r_pk1}};"));
                    } else if let Some(add) = add_in {
                        body.push(format!("sub.u64 %rd_acc_ptr0, {ptr_reg}, {out_ptr};"));
                        body.push(format!("add.u64 %rd_acc_ptr0, {}, %rd_acc_ptr0;", add.ptr()));
                        body.push("ld.shared.v4.f32 {%f_qenc, %f_qheld, %f_qheld6, %f_qsc}, [%r_tcol];".into());
                        body.push("ld.global.v4.f32 {%f_qodd, %f_qdec, %f_qden, %f_qinv}, [%rd_acc_ptr0];".into());
                        body.push("add.f32 %f_qenc, %f_qenc, %f_qodd;".into());
                        body.push("add.f32 %f_qheld, %f_qheld, %f_qdec;".into());
                        body.push("add.f32 %f_qheld6, %f_qheld6, %f_qden;".into());
                        body.push("add.f32 %f_qsc, %f_qsc, %f_qinv;".into());
                        body.push(format!(
                            "st.global.v4.f32 [{ptr_reg}], {{%f_qenc, %f_qheld, %f_qheld6, %f_qsc}};"
                        ));
                    } else {
                        emit_blackwell_smem_v4_global_store(
                            body,
                            dense_split_k,
                            if dense_split_k { GemmOutputDType::F32 } else { GemmOutputDType::Bf16 },
                            "%r_tcol",
                            ptr_reg,
                            al_reg,
                            &format!("L_BWS_SK_{tag}_{sub}_{g}"),
                        );
                    }
                    body.push(format!("L_BWS_SK_{tag}_{sub}_{g}:"));
                }
            }
        }
        if !rolled_smem_fall {
            body.push("bar.warp.sync 0xffffffff;".into());
        }
        body.push(format!("bra L_BWS_DONE_{tag}_{sub};"));
        body.push(format!("L_BWS_FALL_{tag}_{sub}:"));
        if rolled_smem_fall {
            let elems_per_v4 = 16 / elem_bytes;
            let vecs_per_row = sub_bytes / 16;
            let done_lbl = format!("L_BWS_DONE_{tag}_{sub}");
            let v_lbl = format!("L_BWS_FV_{tag}_{sub}");
            let s_lbl = format!("L_BWS_FS_{tag}_{sub}");
            let sl_lbl = format!("L_BWS_FSL_{tag}_{sub}");
            let n_lbl = format!("L_BWS_FN_{tag}_{sub}");
            body.push(format!("@!%p_row_ok bra {done_lbl};"));
            emit_blackwell_epilogue_row_xor(body, swz, "%r_lane", "%r_ep_gv");
            body.push(format!("shl.b32 %r_ep_rb, %r_lane, {row_shift};"));
            body.push("add.u32 %r_ep_rb, %r_ep_rb, %r_sbase;".into());
            body.push("mov.u32 %r_lr, 0;".into());
            body.push(format!("{v_lbl}:"));
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("mad.lo.u32 %r_c1, %r_lr, {elems_per_v4}, %r_dst;"));
            body.push(format!("setp.ge.u32 %p_col_ok, %r_c1, {ldo_reg};"));
            body.push(format!("@%p_col_ok bra {done_lbl};"));
            body.push("xor.b32 %r_tmp, %r_ep_gv, %r_lr;".into());
            body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
            body.push("add.u32 %r_tcol, %r_ep_rb, %r_tmp;".into());
            body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ldo_reg};"));
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_c1;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            if eb_shift > 0 {
                body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {eb_shift};"));
            }
            body.push(format!("add.u64 {ptr_reg}, {out_ptr}, %rd_ep_off;"));
            body.push(format!("add.u32 %r_tmp, %r_c1, {elems_per_v4};"));
            body.push(format!("setp.le.u32 %p_col_ok, %r_tmp, {ldo_reg};"));
            body.push(format!("cvt.u32.u64 %r_tmp, {ptr_reg};"));
            body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
            body.push("setp.eq.u32 %p_store, %r_tmp, 0;".into());
            body.push("and.pred %p_store, %p_store, %p_col_ok;".into());
            body.push(format!("@!%p_store bra {s_lbl};"));
            body.push("ld.shared.v4.b32 {%r_pk0,%r_pk1,%r_pk2,%r_pk3}, [%r_tcol];".into());
            body.push(format!("st.global.v4.b32 [{ptr_reg}], {{%r_pk0,%r_pk1,%r_pk2,%r_pk3}};"));
            body.push(format!("bra {n_lbl};"));
            body.push(format!("{s_lbl}:"));
            body.push("mov.u32 %r_off, 0;".into());
            body.push(format!("{sl_lbl}:"));
            body.push(".pragma \"nounroll\";".into());
            body.push("add.u32 %r_tmp, %r_c1, %r_off;".into());
            body.push(format!("setp.ge.u32 %p_col_ok, %r_tmp, {ldo_reg};"));
            body.push(format!("@%p_col_ok bra {done_lbl};"));
            if eb_shift > 0 {
                body.push(format!("shl.b32 %r_tmp, %r_off, {eb_shift};"));
                body.push("add.u32 %r_ep_s, %r_tcol, %r_tmp;".into());
                body.push("cvt.u64.u32 %rd_ep_off, %r_tmp;".into());
            } else {
                body.push("add.u32 %r_ep_s, %r_tcol, %r_off;".into());
                body.push("cvt.u64.u32 %rd_ep_off, %r_off;".into());
            }
            body.push(format!("add.u64 %rd_ep_off, {ptr_reg}, %rd_ep_off;"));
            match out_dtype {
                GemmOutputDType::F32 => {
                    body.push("ld.shared.f32 %f_ep_tmp, [%r_ep_s];".into());
                    body.push("st.global.f32 [%rd_ep_off], %f_ep_tmp;".into());
                }
                GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
                    body.push("ld.shared.b16 %h0, [%r_ep_s];".into());
                    body.push("st.global.b16 [%rd_ep_off], %h0;".into());
                }
                GemmOutputDType::F8E4M3 => {
                    body.push("ld.shared.u8 %r_tmp, [%r_ep_s];".into());
                    body.push("st.global.u8 [%rd_ep_off], %r_tmp;".into());
                }
                _ => unreachable!(),
            }
            body.push("add.u32 %r_off, %r_off, 1;".into());
            body.push(format!("setp.lt.u32 %p_col_ok, %r_off, {elems_per_v4};"));
            body.push(format!("@%p_col_ok bra {sl_lbl};"));
            body.push(format!("{n_lbl}:"));
            body.push("add.u32 %r_lr, %r_lr, 1;".into());
            body.push(format!("setp.lt.u32 %p_col_ok, %r_lr, {vecs_per_row};"));
            body.push(format!("@%p_col_ok bra {v_lbl};"));
            body.push(format!("{done_lbl}:"));
            body.push("bar.warp.sync 0xffffffff;".into());
        } else {
            if let Some(add) = add_in {
                for (i, reg) in slice.iter().enumerate() {
                    body.push(format!("add.u32 %r_c1, %r_dst, {i};"));
                    body.push(format!("setp.lt.u32 %p_col_ok, %r_c1, {ldo_reg};"));
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_BWA_F_{tag}_{sub}_{i};"));
                    crate::codegen::gemm::epilogue::emit_accumulated(
                        body, reg, out_dtype, add.ptr(), row_reg, "%r_c1", ldo_reg,
                    );
                    body.push(format!("L_BWA_F_{tag}_{sub}_{i}:"));
                }
            }
            emit_coalesced_row_stores(
                body,
                slice,
                out_dtype,
                dense_split_k,
                vec_red,
                out_ptr,
                row_reg,
                "%r_dst",
                ldo_reg,
                &format!("{tag}_{sub}"),
            );
            body.push(format!("L_BWS_DONE_{tag}_{sub}:"));
        }
    }
}

/// Whether `req`'s output column width is narrower than one Blackwell `tcgen05` epilogue tile
/// (forcing the rolled chunk loop instead of unrolled 2-bank double-buffered TMEM drain).
/// Shared by both the emitter and kernel specialization keys so narrow vs full variants stay unique.
pub(crate) const fn blackwell_epilogue_narrow(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
) -> bool {
    let exec_family = plan.exec_family();
    if !matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || req.epilogue.is_gated_packed()
        || req.scale_mode.is_per_step()
        || super::plan::is_blackwell_dense_swapped_ab(req, plan)
    {
        return false;
    }
    if matches!(req.kind, GemmKernelKind::GroupedTgmm) {
        req.k < plan.tile_n
    } else {
        let cta_group = if plan.uses_cta_group_2 { 2 } else { 1 };
        let ep_tile_n = if super::plan::blackwell_is_layout_b(exec_family, plan.tile_m, cta_group) {
            plan.tile_n / 2
        } else {
            plan.tile_n
        };
        req.n < ep_tile_n
    }
}

/// Emits the shared chunked Blackwell `tcgen05` epilogue (drain width `<= 128` columns) for BOTH
/// dense `rime.gemm` and ragged `rime.grouped_gmm`, firing `on_tmem_released` immediately after
/// the **last** chunk's `tcgen05.wait::ld` and BEFORE that chunk's epilogue math & global stores.
#[allow(clippy::too_many_arguments)]
fn emit_ws_tcgen05_epilogue<FRelease>(
    body: &mut Vec<String>,
    target_sm: TargetSm,
    req: GemmPlanRequest,
    epilogue_scales: GemmEpilogueScales,
    round_pre_act: bool,
    plan: GemmLaunchPlan,
    cta_group: u32,
    local_m: u32,
    local_n: u32,
    dense_split_k: bool,
    out_ptr: &str,
    from_step_acc: bool,
    tma_ep: Option<BlackwellTmaEpilogue>,
    smem_ep: Option<BlackwellWarpSmem>,
    row_lim_reg: &str,
    is_scattered: bool,
    hooked: Option<&Hooked<'_>>,
    element: Element<'_>,
    max_dbuf_chunk: u32,
    mut on_tmem_released: FRelease,
) -> u32
where
    FRelease: FnMut(&mut Vec<String>),
{
    let vec_red = target_reduces_vectors(target_sm);
    let is_swiglu = req.epilogue.is_gated_packed();
    let layout_b = super::plan::blackwell_is_layout_b(plan.exec_family(), plan.tile_m, cta_group);
    let ep_tile_n = if layout_b { plan.tile_n / 2 } else { plan.tile_n };
    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    let swiglu_pairs = if layout_b { 1u32 } else { cta_group };
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let out_tscale = matches!(req.output_dtype, GemmOutputDType::NvFp4).then_some("%f_otscale");

    let emit_ld_span_issue = |body: &mut Vec<String>, tmem_off: u32, dst_base: u32, width: u32| {
        if from_step_acc {
            for i in 0..width {
                body.push(format!("mov.f32 %f{}, %f_acc{};", dst_base + i, tmem_off + i));
            }
            return;
        }
        let regs: Vec<String> = (0..width).map(|i| format!("%f{}", dst_base + i)).collect();
        emit_tcgen05_ld_issue(body, &regs, |body, c| {
            body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_off + c));
        });
    };
    let emit_ld_span = |body: &mut Vec<String>, tmem_off: u32, dst_base: u32, width: u32| {
        emit_ld_span_issue(body, tmem_off, dst_base, width);
        if !from_step_acc {
            cute::emit_tcgen05_wait_ld(body);
        }
    };
    let emit_store_chunk = |body: &mut Vec<String>,
                            regs: &[String],
                            add_in: Option<CoalescedAdd<'_>>,
                            allow_tma: bool,
                            tma_pre_waited: bool,
                            tag: &str| {
        if let Some(ep) = tma_ep.filter(|_| allow_tma) {
            emit_blackwell_tma_epilogue_store(
                body, ep, regs, req.output_dtype, dense_split_k,
                layout_b.then_some(out_tile_n / 2), "%r_arow", "%r_gcol", tma_pre_waited, tag,
            );
        } else {
            emit_blackwell_smem_coalesced_stores(
                body,
                smem_ep,
                local_m,
                layout_b,
                regs,
                req.output_dtype,
                dense_split_k,
                vec_red,
                out_ptr,
                add_in,
                element.stored,
                "%r_arow",
                "%r_gcol",
                "%r_ldo",
                row_lim_reg,
                is_scattered,
                tag,
            );
        }
        store_kept(
            body,
            hooked,
            smem_ep,
            local_m,
            layout_b,
            element.stored,
            row_lim_reg,
            is_scattered,
            regs.len() as u32,
            tag,
        );
    };

    let emit_gated_chunk = |body: &mut Vec<String>, col_base: &str, base_off: u32, w: u32, tag: &str| {
        for c in 0..w {
            let g_reg = format!("%f{c}");
            let u_reg = format!("%f{}", w + c);
            let col_off = base_off + c;
            if epilogue_scales.has_input_scales() {
                if col_off == 0 {
                    body.push(format!("mov.u32 %r_c1, {col_base};"));
                } else {
                    body.push(format!("add.u32 %r_c1, {col_base}, {col_off};"));
                }
                body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_ldo;".into());
                body.push(format!("@!%p_col_ok bra L_{tag}_SC_{c};"));
                emit_apply_gated_input_scales_f32(
                    body, &g_reg, &u_reg, "%r_c1", "%r_ldo", epilogue_scales, b_col_ptr,
                );
                body.push(format!("L_{tag}_SC_{c}:"));
            }
            emit_gated_element(
                body, req, round_pre_act, hooked, element, (&g_reg, &u_reg), (col_base, col_off),
                Kept { column: c, width: w }, &format!("L_{tag}_H_{c}"),
            );
        }
    };
    let emit_swiglu_dyn_chunk_begin = |body: &mut Vec<String>,
                                       seg: u32,
                                       w: u32,
                                       total_out: u32,
                                       dynamic: bool,
                                       on_rel: &mut FRelease| -> Vec<String> {
        if dynamic {
            body.push("mov.u32 %r_ch_off, 0;".into());
            body.push("L_EP_CH:".into());
            body.push(".pragma \"nounroll\";".into());
        }
        let gate_regs: Vec<String> = (0..w).map(|i| format!("%f{i}")).collect();
        let up_regs: Vec<String> = (0..w).map(|i| format!("%f{}", w + i)).collect();
        if dynamic && swiglu_pairs > 1 {
            body.push(format!("setp.ge.u32 %p_v, %r_ch_off, {seg};"));
            body.push(format!("selp.u32 %r_off, {seg}, 0, %p_v;"));
            body.push("add.u32 %r_off, %r_ch_off, %r_off;".into());
            emit_tcgen05_ld_issue(body, &gate_regs, |body, c| {
                body.push("add.u32 %r_tcol, %r_wbase, %r_off;".into());
                if c > 0 {
                    body.push(format!("add.u32 %r_tcol, %r_tcol, {c};"));
                }
            });
            emit_tcgen05_ld_issue(body, &up_regs, |body, c| {
                body.push("add.u32 %r_tcol, %r_wbase, %r_off;".into());
                body.push(format!("add.u32 %r_tcol, %r_tcol, {};", seg + c));
            });
            cute::emit_tcgen05_wait_ld(body);
        } else {
            emit_tcgen05_ld_issue(body, &gate_regs, |body, c| emit_tcol_chunk_addr(body, dynamic, c));
            emit_tcgen05_ld_issue(body, &up_regs, |body, c| emit_tcol_chunk_addr(body, dynamic, seg + c));
            cute::emit_tcgen05_wait_ld(body);
        }
        if dynamic {
            body.push(format!("setp.eq.u32 %p_last_k, %r_ch_off, {};", total_out - w));
            body.push("@!%p_last_k bra L_EP_NOREL;".into());
            on_rel(body);
            body.push("L_EP_NOREL:".into());
            body.push("add.u32 %r_gcol, %r_dcol, %r_ch_off;".into());
        } else {
            on_rel(body);
            body.push("mov.u32 %r_gcol, %r_dcol;".into());
        }
        gate_regs
    };

    if matches!(req.output_dtype, GemmOutputDType::MxFp8) && !is_swiglu {
        let chunks_32 = ep_tile_n / 32;
        for cc in 0..chunks_32 {
            let off = cc * 32;
            emit_ld_span(body, off, 0, 32);
            if cc + 1 == chunks_32 {
                on_tmem_released(body);
            }
            body.push(format!("add.u32 %r_gcol, %r_dcol, {off};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra L_EPQ_{cc};"));
            for c in 0..32u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                emit_apply_epilogue_input_scales_f32(
                    body, &reg, "%r_c1", epilogue_scales, b_col_ptr,
                );
                let kept = Some(Kept { column: c, width: 32 });
                let out = epilogue_element(
                    body, req, round_pre_act, hooked, &[reg.as_str()], element, kept, bias_ptr, res_ptr, None,
                );
                if out != reg {
                    body.push(format!("mov.f32 {reg}, {out};"));
                }
            }
            let regs: Vec<String> = (0..32u32).map(|c| format!("%f{c}")).collect();
            emit_thread_block_quantize_store(
                body, &regs, GemmOutputDType::MxFp8, req.tiled_scales, req.accurate,
                "%rd_out", "%rd_os", None, element.stored, "%r_gcol", "%r_ldo",
            );
            store_kept(body, hooked, None, local_m, layout_b, element.stored, row_lim_reg, is_scattered, 32, &format!("Q{cc}"));
            body.push(format!("L_EPQ_{cc}:"));
        }
    } else if matches!(req.output_dtype, GemmOutputDType::NvFp4) && !is_swiglu {
        let chunks_16 = ep_tile_n / 16;
        for cc in 0..chunks_16 {
            let off = cc * 16;
            emit_ld_span(body, off, 0, 16);
            if cc + 1 == chunks_16 {
                on_tmem_released(body);
            }
            body.push(format!("add.u32 %r_gcol, %r_dcol, {off};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra L_EPQ_{cc};"));
            for c in 0..16u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                emit_apply_epilogue_input_scales_f32(
                    body, &reg, "%r_c1", epilogue_scales, b_col_ptr,
                );
                let kept = Some(Kept { column: c, width: 16 });
                let out = epilogue_element(
                    body, req, round_pre_act, hooked, &[reg.as_str()], element, kept, bias_ptr, res_ptr, None,
                );
                if out != reg {
                    body.push(format!("mov.f32 {reg}, {out};"));
                }
            }
            let regs: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
            emit_thread_block_quantize_store(
                body, &regs, GemmOutputDType::NvFp4, req.tiled_scales, req.accurate,
                "%rd_out", "%rd_os", out_tscale, element.stored, "%r_gcol", "%r_ldo",
            );
            store_kept(body, hooked, None, local_m, layout_b, element.stored, row_lim_reg, is_scattered, 16, &format!("Q{cc}"));
            body.push(format!("L_EPQ_{cc}:"));
        }
    } else if is_swiglu && req.output_dtype.is_block_quant() {
        let is_fp4_out = matches!(req.output_dtype, GemmOutputDType::NvFp4);
        let blk_elems: u32 = if is_fp4_out { 16 } else { 32 };
        let seg = local_n / 2;
        let total_out = swiglu_pairs * seg;
        let n_blks = total_out / blk_elems;
        if !from_step_acc && seg.is_multiple_of(blk_elems) {
            let dynamic = n_blks > 1;
            let gate_regs = emit_swiglu_dyn_chunk_begin(
                body, seg, blk_elems, total_out, dynamic, &mut on_tmem_released,
            );
            emit_gated_chunk(body, "%r_gcol", 0, blk_elems, "BSWQ");
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push("@!%p_store bra L_EPSWQ_SKIP;".into());
            emit_thread_block_quantize_store(
                body, &gate_regs, req.output_dtype, req.tiled_scales, req.accurate,
                "%rd_out", "%rd_os", out_tscale, element.stored, "%r_gcol", "%r_ldo",
            );
            store_kept(body, hooked, None, local_m, layout_b, element.stored, row_lim_reg, is_scattered, blk_elems, "SWQ");
            body.push("L_EPSWQ_SKIP:".into());
            if dynamic {
                body.push(format!("add.u32 %r_ch_off, %r_ch_off, {blk_elems};"));
                body.push(format!("setp.lt.u32 %p_v, %r_ch_off, {total_out};"));
                body.push("@%p_v bra L_EP_CH;".into());
            }
        } else {
            let blks_per_seg = seg / blk_elems;
            let total_blks = swiglu_pairs * blks_per_seg;
            let mut blk_idx = 0u32;
            for p in 0..swiglu_pairs {
                let tmem_seg = p * local_n;
                let out_seg = p * seg;
                for b in 0..blks_per_seg {
                    let seg_off = b * blk_elems;
                    emit_ld_span_issue(body, tmem_seg + seg_off, 0, blk_elems);
                    emit_ld_span_issue(body, tmem_seg + seg + seg_off, blk_elems, blk_elems);
                    if !from_step_acc {
                        cute::emit_tcgen05_wait_ld(body);
                    }
                    blk_idx += 1;
                    if blk_idx == total_blks {
                        on_tmem_released(body);
                    }
                    emit_gated_chunk(body, "%r_dcol", out_seg + seg_off, blk_elems, &format!("BSWQ_{p}_{b}"));
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_EPSWQ_{p}_{b};"));
                    let regs: Vec<String> = (0..blk_elems).map(|c| format!("%f{c}")).collect();
                    emit_thread_block_quantize_store(
                        body, &regs, req.output_dtype, req.tiled_scales, req.accurate,
                        "%rd_out", "%rd_os", out_tscale, element.stored, "%r_gcol", "%r_ldo",
                    );
                    store_kept(body, hooked, None, local_m, layout_b, element.stored, row_lim_reg, is_scattered, blk_elems, &format!("SWQ_{p}_{b}"));
                    body.push(format!("L_EPSWQ_{p}_{b}:"));
                }
            }
        }
    } else if is_swiglu {
        let seg = local_n / 2;
        let (pair_chunk, _) = blackwell_tcgen05_lsu_drain_chunk(
            req,
            epilogue_scales.has_b_column_scales || hooked.is_some(),
            plan,
            cta_group,
            tma_ep.is_none() && smem_ep.is_some(),
            dense_split_k,
            is_scattered,
        );
        if !from_step_acc && seg.is_multiple_of(pair_chunk) {
            let total_out = swiglu_pairs * seg;
            let dynamic = total_out / pair_chunk > 1;
            let gate_regs = emit_swiglu_dyn_chunk_begin(
                body, seg, pair_chunk, total_out, dynamic, &mut on_tmem_released,
            );
            emit_gated_chunk(body, "%r_gcol", 0, pair_chunk, "EPSW");
            emit_store_chunk(body, &gate_regs, None, true, false, "SW");
            if dynamic {
                body.push(format!("add.u32 %r_ch_off, %r_ch_off, {pair_chunk};"));
                body.push(format!("setp.lt.u32 %p_v, %r_ch_off, {total_out};"));
                body.push("@%p_v bra L_EP_CH;".into());
            }
        } else {
            let mut total_chunks = 0u32;
            for _ in 0..swiglu_pairs {
                let mut o = 0u32;
                while o < seg {
                    let w = (seg - o).min(pair_chunk);
                    o += w;
                    total_chunks += 1;
                }
            }
            let mut done_chunks = 0u32;
            for p in 0..swiglu_pairs {
                let tmem_seg = p * local_n;
                let out_seg = p * seg;
                let mut seg_off = 0u32;
                while seg_off < seg {
                    let w = (seg - seg_off).min(pair_chunk);
                    emit_ld_span_issue(body, tmem_seg + seg_off, 0, w);
                    emit_ld_span_issue(body, tmem_seg + seg + seg_off, w, w);
                    if !from_step_acc {
                        cute::emit_tcgen05_wait_ld(body);
                    }
                    done_chunks += 1;
                    if done_chunks == total_chunks {
                        on_tmem_released(body);
                    }
                    emit_gated_chunk(body, "%r_dcol", out_seg + seg_off, w, &format!("EPSW_{p}_{seg_off}"));
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off));
                    let regs: Vec<String> = (0..w).map(|c| format!("%f{c}")).collect();
                    emit_store_chunk(body, &regs, None, true, false, &format!("SW_{p}_{seg_off}"));
                    seg_off += w;
                }
            }
        }
    } else if !from_step_acc {
        // Fold unhooked `accumulate` or `ResidualAdd` into warp-local Phase B (`coalesced_add`) so
        // TMEM drains at full 32-col `.x32` with coalesced 128-bit batched global loads and stores.
        let has_elem_ops = epilogue_scales.has_b_column_scales || hooked.is_some();
        let (chunk, coalesced_add) = blackwell_tcgen05_lsu_drain_chunk(
            req,
            has_elem_ops,
            plan,
            cta_group,
            tma_ep.is_none() && smem_ep.is_some(),
            dense_split_k,
            is_scattered,
        );
        let phase_b_add = coalesced_add.then_some(if req.accumulate {
            CoalescedAdd::Accumulate("%rd_acc_in")
        } else {
            CoalescedAdd::Residual("%rd_res")
        });
        // Scalar tensor scales (`has_a_tensor_scale`/`has_b_tensor_scale`) need no per-element
        // bounds checks or side loads: keep full 32-col TMEM drain and apply one combined multiply.
        let needs_elem_ops = has_elem_ops
            || (!matches!(req.epilogue, GemmEpilogue::Plain) && phase_b_add.is_none())
            || (req.accumulate && phase_b_add.is_none());
        let n_chunks = ep_tile_n / chunk;
        // Unrolled 2-bank double-buffered TMEM drain requires at least one full epilogue tile
        // width (`!blackwell_epilogue_narrow`) so trailing chunks are not dead OOB blocks on narrow `N`.
        if !needs_elem_ops
            && n_chunks >= 2
            && chunk <= max_dbuf_chunk
            && !blackwell_epilogue_narrow(req, plan)
        {
            emit_tcgen05_dbuf_drain(
                body,
                ep_tile_n,
                chunk,
                "%r_dcol",
                "EL",
                on_tmem_released,
                |b, bank, tag| {
                    if epilogue_scales.has_tensor_scale() {
                        for reg in bank {
                            emit_apply_epilogue_input_scales_f32(
                                b, reg, "%r_gcol", epilogue_scales, None,
                            );
                        }
                    }
                    emit_store_chunk(b, bank, phase_b_add, true, false, tag);
                },
            );
            return chunk * 2;
        }
        if n_chunks > 1 {
            body.push("mov.u32 %r_ch_off, 0;".into());
            body.push("L_EP_CH:".into());
            body.push(".pragma \"nounroll\";".into());
        }
        let regs: Vec<String> = (0..chunk).map(|i| format!("%f{i}")).collect();
        emit_tcgen05_ld_regs(body, &regs, |body, c| emit_tcol_chunk_addr(body, n_chunks > 1, c));
        if n_chunks > 1 {
            body.push(format!("setp.eq.u32 %p_last_k, %r_ch_off, {};", ep_tile_n - chunk));
            body.push("@!%p_last_k bra L_EP_NOREL;".into());
            on_tmem_released(body);
            body.push("L_EP_NOREL:".into());
            body.push("add.u32 %r_gcol, %r_dcol, %r_ch_off;".into());
        } else {
            on_tmem_released(body);
            body.push("mov.u32 %r_gcol, %r_dcol;".into());
        }
        let mut tma_pre_waited = false;
        if !needs_elem_ops {
            if epilogue_scales.has_tensor_scale() {
                for i in 0..chunk {
                    emit_apply_epilogue_input_scales_f32(body, &format!("%f{i}"), "%r_gcol", epilogue_scales, None);
                }
            }
        } else {
            if let Some(hooked) = hooked
                && !epilogue_scales.has_input_scales()
                && chunk.is_multiple_of(4)
            {
                let vlen = if chunk.is_multiple_of(8) { 8u32 } else { 4u32 };
                let held = hooked.held(crate::codegen::hooks::emit::Run {
                    along: crate::codegen::hooks::Coordinate::Col,
                    length: vlen as u16,
                });
                let vec_sides = hooked.col_vector_sides(vlen);
                let rows_per_warp = if layout_b { 32 } else { local_m / 4 };
                let avail_side_smem = if let Some(ep) = tma_ep {
                    plan.smem_bytes.saturating_sub(ep.base_offset)
                } else if let Some(ep) = smem_ep {
                    4 * rows_per_warp * ep.row_bytes
                } else {
                    0
                };
                let side_plan = if local_m == 64 || local_m == 128 {
                    plan_blackwell_2d_side_staging(
                        hooked.program,
                        &vec_sides,
                        chunk,
                        vlen,
                        rows_per_warp,
                        avail_side_smem,
                        tma_ep.map(|ep| ep.sub_bytes),
                    )
                } else {
                    None
                };
                let emit_sub_block = |body: &mut Vec<String>,
                                      sub: u32,
                                      load_sides: &mut dyn FnMut(&mut Vec<String>, u32)| {
                    if sub == 0 {
                        body.push("mov.u32 %r_c1, %r_gcol;".into());
                    } else {
                        body.push(format!("add.u32 %r_c1, %r_gcol, {sub};"));
                    }
                    body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_EPSUB_{sub};"));
                    hooked.hold(body, &["%f0"], element, req.accurate, &held);
                    for e in 0..vlen {
                        let i = sub + e;
                        let reg = format!("%f{i}");
                        body.push(format!("add.u32 %r_c1, %r_gcol, {i};"));
                        body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_ldo;".into());
                        body.push(format!("@!%p_col_ok bra L_EPM_{i};"));
                        load_sides(body, e);
                        let kept = Some(Kept { column: i, width: chunk });
                        let out = hooked.element_held_preloaded(
                            body,
                            &[reg.as_str()],
                            element,
                            req.accurate,
                            &held,
                            &vec_sides,
                            e,
                            kept,
                        );
                        if out != reg {
                            body.push(format!("mov.f32 {reg}, {out};"));
                        }
                        if let Some(acc_in) = acc_in_ptr {
                            crate::codegen::gemm::epilogue::emit_accumulated(
                                body,
                                &reg,
                                req.output_dtype,
                                acc_in,
                                element.stored,
                                element.col,
                                element.cols,
                            );
                        }
                        body.push(format!("L_EPM_{i}:"));
                    }
                    body.push(format!("L_EPSUB_{sub}:"));
                };
                if let Some(side_plan) = side_plan {
                    let unstaged_vec_sides: Vec<(u8, u32)> = vec_sides
                        .iter()
                        .copied()
                        .filter(|&(s, _)| !side_plan.sides.iter().any(|st| st.side == s))
                        .collect();
                    if let Some(ep) = tma_ep {
                        let wait_n = if side_plan.uses_full_tma_pool { 0 } else { ep.bufs - 1 };
                        emit_elected_tma_issue(body, "%p_ep_ok", "L_S2D_TW", false, |b| {
                            b.push(format!("cp.async.bulk.wait_group.read {wait_n};"));
                        });
                        body.push("barrier.sync 1, 128;".into());
                        if side_plan.uses_full_tma_pool || ep.bufs == 1 {
                            body.push(format!("add.u32 %r_sbase, %r_smem, {};", ep.base_offset));
                        } else {
                            body.push(format!("mad.lo.u32 %r_sbase, %r_ep_buf, {}, %r_smem;", ep.sub_bytes));
                            body.push(format!("add.u32 %r_sbase, %r_sbase, {};", ep.base_offset));
                        }
                        body.push(format!("mad.lo.u32 %r_sbase, %r_warp, {}, %r_sbase;", side_plan.warp_stride));
                    } else if let Some(ep) = smem_ep {
                        body.push(format!("mad.lo.u32 %r_sbase, %r_warp, {}, %r_smem;", side_plan.warp_stride));
                        body.push(format!("add.u32 %r_sbase, %r_sbase, {};", ep.off));
                    }
                    let stage_cols = side_plan.stage_cols;
                    for win in (0..chunk).step_by(stage_cols as usize) {
                        if win > 0 {
                            body.push("bar.warp.sync 0xffffffff;".into());
                        }
                        emit_blackwell_2d_side_stage_window(
                            body, &side_plan, rows_per_warp, layout_b, row_lim_reg, win,
                        );
                        for sub in (win..win + stage_cols).step_by(vlen as usize) {
                            let sp = &side_plan;
                            let unstaged = &unstaged_vec_sides;
                            emit_sub_block(
                                body,
                                sub,
                                &mut |b, e| {
                                    if !unstaged.is_empty() {
                                        hooked.load_col_vector_sides(
                                            b, element, unstaged, e, &format!("EP{sub}"),
                                        );
                                    }
                                    emit_blackwell_2d_side_load_from_smem(
                                        b, hooked, element, sp, rows_per_warp, win, sub, e,
                                    );
                                },
                            );
                        }
                    }
                    if tma_ep.is_some() {
                        body.push("barrier.sync 1, 128;".into());
                        tma_pre_waited = true;
                    } else {
                        body.push("bar.warp.sync 0xffffffff;".into());
                    }
                } else {
                    for sub in (0..chunk).step_by(vlen as usize) {
                        let vs = &vec_sides;
                        emit_sub_block(
                            body,
                            sub,
                            &mut |b, e| {
                                hooked.load_col_vector_sides(b, element, vs, e, &format!("EP{sub}"));
                            },
                        );
                    }
                }
            } else {
                for i in 0..chunk {
                    let reg = format!("%f{i}");
                    body.push(format!("add.u32 %r_c1, %r_gcol, {i};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_EPM_{i};"));
                    emit_apply_epilogue_input_scales_f32(
                        body, &reg, "%r_c1", epilogue_scales, b_col_ptr,
                    );
                    let kept = Some(Kept { column: i, width: chunk });
                    let out = epilogue_element(
                        body, req, round_pre_act, hooked, &[reg.as_str()], element, kept, bias_ptr, res_ptr,
                        acc_in_ptr,
                    );
                    if out != reg {
                        body.push(format!("mov.f32 {reg}, {out};"));
                    }
                    body.push(format!("L_EPM_{i}:"));
                }
            }
        }
        emit_store_chunk(body, &regs, phase_b_add, true, tma_pre_waited, "EL");
        if n_chunks > 1 {
            body.push(format!("add.u32 %r_ch_off, %r_ch_off, {chunk};"));
            body.push(format!("setp.lt.u32 %p_v, %r_ch_off, {ep_tile_n};"));
            body.push("@%p_v bra L_EP_CH;".into());
        }
    } else {
        let (chunk, _) = blackwell_tcgen05_lsu_drain_chunk(
            req,
            epilogue_scales.has_b_column_scales || hooked.is_some(),
            plan,
            cta_group,
            false,
            dense_split_k,
            is_scattered,
        );
        let n_chunks = plan.tile_n / chunk;
        for ch in 0..n_chunks {
            let off = ch * chunk;
            emit_ld_span(body, off, 0, chunk);
            if ch + 1 == n_chunks {
                on_tmem_released(body);
            }
            let needs_elem_ops = epilogue_scales.has_input_scales()
                || !matches!(req.epilogue, GemmEpilogue::Plain)
                || req.accumulate
                || hooked.is_some();
            if needs_elem_ops {
                for c in 0..chunk {
                    let reg = format!("%f{c}");
                    body.push(format!("add.u32 %r_c1, %r_dcol, {};", off + c));
                    body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_EPM_{ch}_{c};"));
                    emit_apply_epilogue_input_scales_f32(
                        body, &reg, "%r_c1", epilogue_scales, b_col_ptr,
                    );
                    let kept = Some(Kept { column: c, width: chunk });
                    let out = epilogue_element(
                        body, req, round_pre_act, hooked, &[reg.as_str()], element, kept, bias_ptr, res_ptr,
                        acc_in_ptr,
                    );
                    if out != reg {
                        body.push(format!("mov.f32 {reg}, {out};"));
                    }
                    body.push(format!("L_EPM_{ch}_{c}:"));
                }
            }
            body.push(format!("add.u32 %r_gcol, %r_dcol, {off};"));
            let regs: Vec<String> = (0..chunk).map(|c| format!("%f{c}")).collect();
            emit_store_chunk(body, &regs, None, false, false, &format!("EL_{ch}"));
        }
    }
    0
}

/// How the MMA warp learns that all inputs to a stage are visible.
/// Multicast and direct paired TMA can signal a remote CTA's full
/// barrier, including when a separate peer relay is also necessary.
#[derive(Clone, Copy)]
struct StageArrivals {
    full_scope: cute::Scope,
    relay: bool,
    copies_land_async: bool,
}

impl StageArrivals {
    fn new(plan: GemmLaunchPlan, direct: bool, copies_land_async: bool) -> Self {
        let full_scope = if direct || plan.blackwell_a_mcast_peers() > 1 {
            cute::Scope::Cluster
        } else {
            cute::Scope::Cta
        };
        Self { full_scope, relay: plan.uses_cta_group_2 && !direct, copies_land_async }
    }

    fn wait(self, body: &mut Vec<String>, tag: &str, peer: bool) {
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        let mut poll = |bar: &str, label: &str, scope| {
            body.push(format!("add.u32 %r_bar, {bar}, %r_boff;"));
            cute::emit_mbar_try_wait_spin(body, label, "%p_wait", "%r_bar", "%r_par", scope)
                .expect("shared stages use CTA or cluster barriers");
        };
        poll("%r_full_bars", &format!("L_MMA_SPIN_F{tag}"), self.full_scope);
        if self.relay && !peer {
            poll("%r_pfull_bars", &format!("L_MMA_SPIN_PF{tag}"), cute::Scope::Cluster);
        }
        if self.copies_land_async {
            // Bridge completed cp.async writes from the generic proxy.
            body.push("fence.proxy.async.shared::cta;".into());
        }
    }
}

/// Emits post-mbarrier-init CTA/cluster sync, `%r_tmem_base` load, and optional constant-scale FP4
/// unit scale panel initialization in TMEM (shared by dense/GMM and TGMM `tcgen05` rings).
fn emit_ring_post_init_sync_and_const_fp4(
    body: &mut Vec<String>,
    cta_group: u32,
    is_const_fp4: bool,
    dtype: MmaDType,
    sf_tmem: (u32, u32),
    taddr_off: u32,
    load_tmem_base: bool,
) {
    let (sf_tmem_off, sfb_chunks) = sf_tmem;
    body.push("fence.proxy.async.shared::cta;".into());
    if cta_group == 2 {
        body.push("fence.mbarrier_init.release.cluster;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        cute::emit_cluster_barrier(body);
    } else {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    if load_tmem_base || is_const_fp4 {
        body.push(format!("ld.shared.u32 %r_tmem_base, [%r_smem + {taddr_off}];"));
    }
    if is_const_fp4 {
        let unit_sf: u32 = if matches!(dtype, MmaDType::NvFp4) { 0x3838_3838 } else { 0x7F7F_7F7F };
        body.push("setp.lt.u32 %p_role, %r_warp, 4;".into());
        body.push("@!%p_role bra L_AFTER_UNIT_SF;".into());
        body.push(format!("mov.b32 %r_sfa0, 0x{unit_sf:08X};"));
        body.push("shl.b32 %r_sf_row, %r_warp, 21;".into());
        body.push("add.u32 %r_sf_row, %r_sf_row, %r_tmem_base;".into());
        body.push(format!("add.u32 %r_sf_col, %r_sf_row, {sf_tmem_off};"));
        let unit_regs = ["%r_sfa0", "%r_sfa0", "%r_sfa0", "%r_sfa0"];
        cute::emit_tcgen05_st(body, Tcgen05LdShape::S32x32b, "%r_sf_col", &unit_regs);
        for ch in 0..sfb_chunks {
            body.push(format!("add.u32 %r_sf_col, %r_sf_row, {};", sf_tmem_off + 4 + ch * 4));
            cute::emit_tcgen05_st(body, Tcgen05LdShape::S32x32b, "%r_sf_col", &unit_regs);
        }
        cute::emit_tcgen05_wait_st(body);
        body.push("L_AFTER_UNIT_SF:".into());
        emit_tmem_barrier(body, cta_group);
    }
}

/// Emits one `tcgen05.commit` arrival on `bar_base + boff`.
fn emit_tcgen05_commit_mask(
    body: &mut Vec<String>,
    cta_group: u32,
    bar_base: &str,
    boff: &str,
    mask_reg: &str,
) {
    body.push(format!("add.u32 %r_bar, {bar_base}, {boff};"));
    cute::emit_tcgen05_commit(
        body,
        cta_group as u8,
        None,
        "%r_bar",
        (cta_group == 2).then_some(mask_reg),
    );
}

fn emit_tcgen05_commit(
    body: &mut Vec<String>,
    cta_group: u32,
    bar_base: &str,
    boff: &str,
) {
    emit_tcgen05_commit_mask(body, cta_group, bar_base, boff, "%rh0");
}

/// Emits TMEM-full commit, optional per-step turn advance, ring stage advance (`L_MMA_K_NEXT`),
/// K-loop branch, and `L_MMA_TILE_END` turn advance shared by dense/GMM and TGMM `tcgen05` rings.
fn emit_mma_tfull_and_loop_tail(
    body: &mut Vec<String>,
    cta_group: u32,
    has_step_scales: bool,
    turns: u32,
    stages: u32,
    step_advance: &str,
) {
    body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
    emit_tcgen05_commit(body, cta_group, "%r_tfull_bars", "%r_tmp");
    if has_step_scales {
        body.push("add.u32 %r_tcnt, %r_tcnt, 1;".into());
        emit_next_turn(body, turns);
    }
    body.push("L_MMA_K_NEXT:".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push(step_advance.into());
    body.push("bra L_MMA_K;".into());
    body.push("L_MMA_TILE_END:".into());
    if !has_step_scales {
        body.push("add.u32 %r_tcnt, %r_tcnt, 1;".into());
        emit_next_turn(body, turns);
    }
    body.push("bra L_MMA_NEXT;".into());
}

/// Stages all `ceil((tile_k / blk_size) / 4)` scale-factor quartets for one Blackwell warp-specialized
/// K-stage (full 4-byte quartets plus any trailing 1..=3-byte partial quartet for e.g. MXFP8/MxFp4 `tile_k=192`).
#[allow(clippy::too_many_arguments)]
fn emit_stage_block_scale_slots(
    body: &mut Vec<String>,
    dtype: MmaDType,
    tiled_scales: (bool, bool),
    tile_n: u32,
    local_n: u32,
    is_swiglu: bool,
    tile_k: u32,
    blk_size: u32,
    sf_slots: u32,
    sfb_chunks: u32,
    a_base_row_reg: &str,
    a_lim_row_reg: &str,
    gather_a: Option<(&str, &str)>,
    b_base_col_reg: &str,
    b_lim_reg: &str,
    kblk_bounds: Option<(&str, &str)>,
    fast_u32_scales: bool,
    tag: &str,
    loop_lbl: &str,
) {
    let total_blks = (tile_k / blk_size).max(1);
    let full_slots = total_blks / 4;
    let rem_bytes = total_blks % 4;
    debug_assert_eq!(sf_slots, full_slots + u32::from(rem_bytes > 0));
    let panels_per_slot = 1 + sfb_chunks;

    let emit_slot = |body: &mut Vec<String>, bytes: u32, slot_tag: &str| {
        emit_stage_block_scales_to_smem(
            body,
            dtype,
            tiled_scales,
            tile_n,
            local_n,
            is_swiglu,
            "%r_sf_base",
            "%rd_sfa",
            "%rd_sfb",
            a_base_row_reg,
            a_lim_row_reg,
            gather_a,
            b_base_col_reg,
            b_lim_reg,
            "%r_kblk",
            "%r_kblks",
            kblk_bounds,
            bytes,
            fast_u32_scales,
            slot_tag,
        );
    };
    if full_slots > 0 {
        if full_slots > 1 {
            body.push("mov.u32 %r_sf_slot, 0;".into());
            body.push(format!("{loop_lbl}:"));
        }
        emit_slot(body, 4, tag);
        if full_slots > 1 || rem_bytes > 0 {
            body.push("add.u32 %r_kblk, %r_kblk, 4;".into());
            body.push(format!("add.u32 %r_sf_base, %r_sf_base, {};", panels_per_slot * 512));
        }
        if full_slots > 1 {
            body.push("add.u32 %r_sf_slot, %r_sf_slot, 1;".into());
            body.push(format!("setp.lt.u32 %p_v, %r_sf_slot, {full_slots};"));
            body.push(format!("@%p_v bra {loop_lbl};"));
        }
    }
    if rem_bytes > 0 {
        let ptag = format!("{tag}p");
        emit_slot(body, rem_bytes, &ptag);
    }
}

/// Emits the Blackwell Ultra (`sm_103a`) K=96 NVFP4 triple-stage MMA loop (`L_MMA_K96`):
/// consumes 3 standard 128 B SW128 TMA stages (`X, Y, Z` = `768` FP4 elements) as 8 K=96
/// `tcgen05.mma.*.kind::mxf4nvf4.block_scale.block16` instructions in absolute LBO mode (`bit 52 = 1`),
/// releasing `X` before waiting on `Z` (peak 2 live stages, zero extra SMEM/TMEM or TMA changes).
/// Any leftover 1–2 stages (`K % 768 ∈ {256, 512}`) fall directly through to `L_MMA_K` (K=64).
#[allow(clippy::too_many_arguments)]
fn emit_sm103_k96_triple_loop(
    body: &mut Vec<String>,
    arrivals: StageArrivals,
    cta_group: u32,
    empty_mask: &str,
    tile_m: u32,
    tile_n: u32,
    stages: u32,
    stage_stride: u32,
    a_bytes: u32,
    b_bytes: u32,
    sf_tmem_off: u32,
    sfb_chunks: u32,
    sbo_tma: u32,
    desc_sf_template: u64,
    residual2_half_stage: Option<u32>,
) {
    let desc_abs_template = encode_tcgen05_smem_desc_abs(0, 0, sbo_tma, SwizzleMode::B128);
    let panels_per_slot = 1 + sfb_chunks;
    let sfb_tmem_off = sf_tmem_off + 12;
    let sfb_q_stride = 4 * sfb_chunks;
    let slice_sf_cols_k96 = 12 + 12 * sfb_chunks;

    let emit_advance = |body: &mut Vec<String>| {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    };
    let emit_empty = |body: &mut Vec<String>, boff: &str| {
        emit_tcgen05_commit_mask(body, cta_group, "%r_empty_bars", boff, empty_mask);
    };
    let emit_cp_panel = |body: &mut Vec<String>, stage_reg: &str, smem_off: u32, tmem_col: u32| {
        crate::codegen::ir::emit_smem_desc_base(
            body, "%rd_da", "%r_da", stage_reg, None, smem_off, desc_sf_template,
        );
        body.push(format!("add.u32 %r_tcol, %r_tmem_base, {tmem_col};"));
        cute::emit_tcgen05_cp_32x128b(body, cta_group as u8, "%r_tcol", "%rd_da");
    };
    let emit_load_quartets = |body: &mut Vec<String>, sources: [(&str, u32); 3]| {
        for (q, (sreg, slot)) in sources.into_iter().enumerate() {
            let q = q as u32;
            let a_off = a_bytes + b_bytes + slot * panels_per_slot * 512;
            emit_cp_panel(body, sreg, a_off, sf_tmem_off + q * 4);
            for ch in 0..sfb_chunks {
                let b_off = a_bytes + b_bytes + (slot * panels_per_slot + 1 + ch) * 512;
                emit_cp_panel(body, sreg, b_off, sfb_tmem_off + q * sfb_q_stride + ch * 4);
            }
            if let Some(half_stage) = residual2_half_stage {
                let sf1_off = sf_tmem_off + slice_sf_cols_k96;
                let sfb1_off = sf1_off + 12;
                emit_cp_panel(body, sreg, half_stage + a_off, sf1_off + q * 4);
                for ch in 0..sfb_chunks {
                    let b_off = a_bytes + b_bytes + (slot * panels_per_slot + 1 + ch) * 512;
                    emit_cp_panel(body, sreg, half_stage + b_off, sfb1_off + q * sfb_q_stride + ch * 4);
                }
            }
        }
    };
    let emit_abs_desc = |body: &mut Vec<String>,
                         dst64: &str,
                         tmp32: &str,
                         start_reg: &str,
                         start_off: u32,
                         lbo_reg: &str,
                         lbo_off: u32| {
        if start_off == 0 {
            body.push(format!("shr.u32 {tmp32}, {start_reg}, 4;"));
        } else {
            body.push(format!("add.u32 {tmp32}, {start_reg}, {start_off};"));
            body.push(format!("shr.u32 {tmp32}, {tmp32}, 4;"));
        }
        body.push(format!("and.b32 {tmp32}, {tmp32}, 0x3FFF;"));
        if lbo_off == 0 {
            body.push(format!("shr.u32 %r_tmp, {lbo_reg}, 4;"));
        } else {
            body.push(format!("add.u32 %r_tmp, {lbo_reg}, {lbo_off};"));
            body.push("shr.u32 %r_tmp, %r_tmp, 4;".into());
        }
        body.push("and.b32 %r_tmp, %r_tmp, 0x3FFF;".into());
        body.push("shl.b32 %r_tmp, %r_tmp, 16;".into());
        body.push(format!("or.b32 {tmp32}, {tmp32}, %r_tmp;"));
        body.push(format!("cvt.u64.u32 {dst64}, {tmp32};"));
        body.push(format!("or.b64 {dst64}, {dst64}, {desc_abs_template};"));
    };
    let tiled_k96 = tcgen05_tiled_mma(MmaDType::NvFp4, cta_group as u8, tile_m, tile_n, 96, true);
    let emit_mma_k96 = |body: &mut Vec<String>,
                        start_reg: &str,
                        start_off: u32,
                        lbo_reg: &str,
                        sf_q: u32,
                        sf_id: u32,
                        first_of_triple: bool| {
        emit_abs_desc(body, "%rd_da", "%r_da", start_reg, start_off, lbo_reg, 0);
        emit_abs_desc(body, "%rd_db", "%r_db", start_reg, a_bytes + start_off, lbo_reg, a_bytes);
        let idesc_val = cute::tcgen05_idesc(
            tiled_k96.atom, MmaDType::NvFp4, false, false, Some((sf_id, sf_id)),
        );
        body.push(format!("mov.u32 %r_idesc, {idesc_val};"));
        if first_of_triple {
            body.push("setp.ne.u32 %p_acc, %r_kidx, %r_kstart;".into());
        } else {
            body.push("setp.eq.u32 %p_acc, %r_kidx, %r_kidx;".into());
        }
        body.push(format!("add.u32 %r_tmem_sfa, %r_tmem_base, {};", sf_tmem_off + sf_q * 4));
        body.push(format!(
            "add.u32 %r_tmem_sfb, %r_tmem_base, {};",
            sfb_tmem_off + sf_q * sfb_q_stride
        ));
        let emit_k96_op = |body: &mut Vec<String>, a: &str, b: &str, sfa: &str, sfb: &str| {
            cute::emit_tcgen05_mma(
                body,
                tiled_k96,
                Tcgen05Operands {
                    pred: None,
                    d_tmem: "%r_tmem_cur",
                    a: Tcgen05A::SmemDesc(a),
                    b_desc: b,
                    idesc_reg: "%r_idesc",
                    acc_pred: "%p_acc",
                    scale_tmem: Some((sfa, sfb)),
                    kind: Tcgen05Kind::Mxf4Nvf4Block16,
                    collector: None,
                },
            );
        };
        emit_k96_op(body, "%rd_da", "%rd_db", "%r_tmem_sfa", "%r_tmem_sfb");
        if let Some(half_stage) = residual2_half_stage {
            // Both `start_addr` ([13:0]) and `second_buf` ([29:16]) lie < 256 KiB, so shifting both
            // fields by `half_stage >> 4` via one `add.u64` is carry-free and keeps descriptors uniform.
            let delta_abs = u64::from(half_stage >> 4) | (u64::from(half_stage >> 4) << 16);
            if first_of_triple {
                body.push("setp.eq.u32 %p_acc, %r_kidx, %r_kidx;".into());
            }
            body.push(format!("add.u64 %rd_db1, %rd_db, {delta_abs};"));
            body.push(format!("add.u32 %r_tmem_sfb1, %r_tmem_sfb, {slice_sf_cols_k96};"));
            emit_k96_op(body, "%rd_da", "%rd_db1", "%r_tmem_sfa", "%r_tmem_sfb1");
            body.push(format!("add.u64 %rd_da1, %rd_da, {delta_abs};"));
            body.push(format!("add.u32 %r_tmem_sfa1, %r_tmem_sfa, {slice_sf_cols_k96};"));
            emit_k96_op(body, "%rd_da1", "%rd_db", "%r_tmem_sfa1", "%r_tmem_sfb");
        }
    };

    body.push("L_MMA_K96:".into());
    body.push("add.u32 %r_tmp, %r_kidx, 3;".into());
    body.push("setp.gt.u32 %p_kdone, %r_tmp, %r_kend;".into());
    body.push("@%p_kdone bra L_MMA_K;".into());

    // Stage X (`%r_sbase`, barrier offset `%r_st0`): Pair 0 (`X+0`, `X+48`).
    arrivals.wait(body, "_K96X", false);
    body.push("mov.u32 %r_st0, %r_boff;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    emit_advance(body);
    emit_load_quartets(body, [("%r_sbase", 0), ("%r_sbase", 1), ("%r_sbase", 2)]);
    emit_mma_k96(body, "%r_sbase", 0, "%r_sbase", 0, 0, true);
    emit_mma_k96(body, "%r_sbase", 48, "%r_sbase", 1, 2, false);

    // Stage Y (`%r_bbase`, barrier offset `%r_st1`): Pair 1 (`X+96 -> Y`, release X, `Y+16`).
    arrivals.wait(body, "_K96Y", false);
    body.push("mov.u32 %r_st1, %r_boff;".into());
    body.push(format!("mad.lo.u32 %r_bbase, %r_stage, {stage_stride}, %r_smem;"));
    emit_advance(body);
    emit_load_quartets(body, [("%r_sbase", 3), ("%r_bbase", 0), ("%r_bbase", 1)]);
    emit_mma_k96(body, "%r_sbase", 96, "%r_bbase", 0, 0, false);
    emit_empty(body, "%r_st0");
    emit_mma_k96(body, "%r_bbase", 16, "%r_bbase", 1, 2, false);

    // Stage Z (reuses `%r_sbase`, `%r_st0`): Pair 2 (`Y+64`, `Y+112 -> Z`, release Y) + Pair 3 (`Z+32`, `Z+80`, release Z).
    arrivals.wait(body, "_K96Z", false);
    body.push("mov.u32 %r_st0, %r_boff;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    emit_advance(body);
    emit_load_quartets(body, [("%r_bbase", 2), ("%r_bbase", 3), ("%r_sbase", 0)]);
    emit_mma_k96(body, "%r_bbase", 64, "%r_bbase", 0, 0, false);
    emit_mma_k96(body, "%r_bbase", 112, "%r_sbase", 1, 2, false);
    emit_empty(body, "%r_st1");
    emit_load_quartets(body, [("%r_sbase", 1), ("%r_sbase", 2), ("%r_sbase", 3)]);
    emit_mma_k96(body, "%r_sbase", 32, "%r_sbase", 0, 0, false);
    emit_mma_k96(body, "%r_sbase", 80, "%r_sbase", 1, 2, false);
    emit_empty(body, "%r_st0");

    body.push("add.u32 %r_kidx, %r_kidx, 3;".into());
    body.push("setp.eq.u32 %p_last_k, %r_kidx, %r_kend;".into());
    body.push("@!%p_last_k bra L_MMA_K96;".into());
    body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
    emit_tcgen05_commit(body, cta_group, "%r_tfull_bars", "%r_tmp");
    body.push("bra L_MMA_TILE_END;".into());
}

/// Issues pipelined `tcgen05.cp` for every 512 B block-scale panel staged in SMEM at `a_plus_b_bytes`
/// into the shared scale-factor TMEM region at `[sf_base_reg + sf_tmem_off ..)`.
#[allow(clippy::too_many_arguments)]
fn emit_mma_copy_block_scales(
    body: &mut Vec<String>,
    cta_group: u8,
    a_plus_b_bytes: u32,
    sf_base_reg: &str,
    sf_tmem_off: u32,
    total_panels: u32,
    desc_sf_template: u64,
    loop_lbl: &str,
) {
    crate::codegen::ir::emit_smem_desc_base(
        body, "%rd_da", "%r_da", "%r_sbase", None, a_plus_b_bytes, desc_sf_template,
    );
    if sf_tmem_off == 0 {
        body.push(format!("mov.u32 %r_tcol, {sf_base_reg};"));
    } else {
        body.push(format!("add.u32 %r_tcol, {sf_base_reg}, {sf_tmem_off};"));
    }
    if total_panels > 1 {
        body.push("mov.u32 %r_sf_ch, 0;".into());
        body.push(format!("{loop_lbl}:"));
    }
    cute::emit_tcgen05_cp_32x128b(body, cta_group, "%r_tcol", "%rd_da");
    if total_panels > 1 {
        body.push("add.u64 %rd_da, %rd_da, 32;".into());
        body.push("add.u32 %r_tcol, %r_tcol, 4;".into());
        body.push("add.u32 %r_sf_ch, %r_sf_ch, 1;".into());
        body.push(format!("setp.lt.u32 %p_v, %r_sf_ch, {total_panels};"));
        body.push(format!("@%p_v bra {loop_lbl};"));
    }
}

/// Power-of-2 rotating TMEM scale-factor slots (`1`, `2`, or `4`) fitting inside unused TMEM
/// columns past the accumulators (`tmem_columns - sf_tmem_off`), eliminating `tcgen05.cp` <->
/// `tcgen05.mma` WAR stalls across consecutive K-steps and persistent tiles with zero extra TMEM.
const fn derive_sf_tmem_slots(
    active: bool,
    tmem_columns: u32,
    sf_tmem_off: u32,
    step_sf_cols: u32,
) -> u32 {
    if !active || step_sf_cols == 0 {
        return 1;
    }
    let free = tmem_columns.saturating_sub(sf_tmem_off);
    if free >= step_sf_cols.saturating_mul(4) {
        4
    } else if free >= step_sf_cols.saturating_mul(2) {
        2
    } else {
        1
    }
}

/// Computes `(sf_base_reg, sf_base_off)` for the current rotating TMEM scale-factor slot.
fn emit_sf_tmem_base(
    body: &mut Vec<String>,
    slots: u32,
    sf_tmem_off: u32,
    step_sf_cols: u32,
) -> (&'static str, u32) {
    if slots > 1 {
        body.push(format!("mad.lo.u32 %r_tmem_sf, %r_sf_step, {step_sf_cols}, %r_tmem_base;"));
        body.push(format!("add.u32 %r_tmem_sf, %r_tmem_sf, {sf_tmem_off};"));
        ("%r_tmem_sf", 0u32)
    } else {
        ("%r_tmem_base", sf_tmem_off)
    }
}

fn emit_sf_tmem_step(body: &mut Vec<String>, slots: u32) {
    if slots > 1 {
        body.push("add.u32 %r_sf_step, %r_sf_step, 1;".into());
        body.push(format!("and.b32 %r_sf_step, %r_sf_step, {};", slots - 1));
    }
}

/// Emits the 2-CTA peer-CTA MMA warp K-loop: waits on local `full_bars`, bridges `cp.async` if
/// present, and signals leader CTA's `pfull_bars` via `mapa.shared::cluster` + cluster arrive.
fn emit_mma_peer_k_loop(
    body: &mut Vec<String>,
    arrivals: StageArrivals,
    stages: u32,
    init_inst: &str,
    cond_inst: &str,
    step_inst: &str,
) {
    body.push("L_MMA_PEER:".into());
    body.push(init_inst.into());
    body.push("L_MMA_PEER_K:".into());
    body.push(cond_inst.into());
    body.push("@%p_kdone bra L_MMA_NEXT;".into());
    arrivals.wait(body, "_PEER", true);
    body.push("add.u32 %r_bar, %r_pfull_bars, %r_boff;".into());
    body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
    body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
    body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push(step_inst.into());
    body.push("bra L_MMA_PEER_K;".into());
}

/// Emits the shared warp-specialized rejoin barrier and warp-0 TMEM deallocation (`L_REJOIN`..`L_EXIT`).
/// Advances a ring's TMEM accumulator to its next turn (`%r_turn` of `turns`), flipping its phase parity
/// (`%r_tpar`) each time the turns wrap.
fn emit_next_turn(body: &mut Vec<String>, turns: u32) {
    if turns == 2 {
        body.push("xor.b32 %r_turn, %r_turn, 1;".into());
        body.push("setp.eq.u32 %p_wrap, %r_turn, 0;".into());
        body.push("@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into());
    } else {
        body.push("xor.b32 %r_tpar, %r_tpar, 1;".into());
    }
}

/// Register-specialized roles retire from separate blocks. Cluster
/// alignment is warp-wide, whereas bar.sync requires the whole CTA.
fn emit_ring_rejoin(body: &mut Vec<String>, cluster: bool, disjoint: bool) {
    body.push("tcgen05.fence::before_thread_sync;".into());
    if cluster {
        cute::emit_cluster_barrier(body);
    } else if disjoint {
        body.push("barrier.sync 0;".into());
    } else {
        cute::emit_bar_sync(body, 0);
    }
}

fn emit_ring_rejoin_dealloc(
    body: &mut Vec<String>,
    cluster_sync: bool,
    disjoint_cta_bar: bool,
    cta_mod: &str,
    tmem_columns: u32,
    taddr_off: u32,
) {
    body.push("L_REJOIN:".into());
    emit_ring_rejoin(body, cluster_sync, disjoint_cta_bar);
    body.push("mov.u32 %r_tmp, %tid.x;".into());
    body.push("setp.lt.u32 %p_w0, %r_tmp, 32;".into());
    body.push("@!%p_w0 bra L_EXIT;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!("ld.shared.u32 %r_tmem_base, [%r_smem + {taddr_off}];"));
    body.push(format!(
        "tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem_base, {tmem_columns};"
    ));
}

/// The K96 instructions issue eight times per complete group of three
/// K stages. Because each triple holds two stages simultaneously across
/// the K-boundary, pipelined TMA overlap (`LoadsInFlight`) requires at
/// least three ring stages. The emitter and cost model share this rule.
pub(crate) fn k96_triples(target: TargetSm, req: GemmPlanRequest, plan: GemmLaunchPlan, b_kn: bool) -> bool {
    use super::plan::GemmKernelKind;
    matches!(target, TargetSm::Sm103a)
        && matches!(req.dtype, MmaDType::NvFp4)
        && matches!(req.scale_mode, GemmScaleMode::BlockScaledNvFp4)
        && matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
        && !(req.kind == GemmKernelKind::GroupedGmm && req.gather_mode == GemmGatherMode::GatheredRows && plan.uses_tma)
        && !b_kn
        && plan.swizzle == SwizzleMode::B128
        && plan.tile_k == 256
        && plan.stages >= 3
}

/// Family-specific configuration driving the ONE unified Blackwell 256-thread 3-role `RingPipeline`.
struct WsTcgen05Config {
    target_sm: TargetSm,
    req: GemmPlanRequest,
    epilogue_scales: GemmEpilogueScales,
    input_tiled_scales: bool,
    b_tiled_scales: bool,
    round_pre_act: bool,
    b_kn: bool,
    /// The buffers B lies in side by side (`Stage4GemmSpec::b_parts`): a gated pair's values apart in `2`.
    b_parts: u8,
    /// When `true` on Blackwell TMA `GroupedGmm`, loads `(tmap_a, tmap_w)` for `k < kt/2` and
    /// `(tmap_a1, tmap_w1)` for `k >= kt/2` into one accumulator (`A0 @ W0^T + A1 @ W1^T`).
    k_parted: bool,
    b_kn_swz: Option<SwizzleMode>,
    is_gmm: bool,
    dense_split_k: bool,
    ordered_planes: bool,
    legacy_params: bool,
    tma_ep: Option<BlackwellTmaEpilogue>,
    /// Residual NVFP4 planes per stage (`1` standard, `2` fused `A0@B0 + A0@B1 + A1@B0`).
    residual_slices: u8,
}

/// Emits the ONE unified 256-thread 3-role Blackwell `tcgen05` `RingPipeline` serving EVERY
/// Blackwell dense `rime.gemm` (TMA, non-TMA, CLC, `StepScales1x128`, block-scaled MXFP8/NVFP4,
/// constant-scale FP4, Split-K) AND ragged MoE `rime.grouped_gmm` (TMA, non-TMA, gathered,
/// block-scaled MXFP8/NVFP4, constant-scale FP4).
fn build_ws_tcgen05_kernel(
    cfg: WsTcgen05Config,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> PtxKernel {
    let req = cfg.req;
    let is_gmm = cfg.is_gmm;
    let (hooks, bg) = (call.hooks, call.bank_group());
    let hooked = hooks.epilogue();
    // The bank's matrix a group multiplies, where the call's matrices are a bank's (`GroupedCall::first`)
    // or a single matrix shared across all logical groups (`GroupedCall::shared_matrix`).
    let gw = bank_group(bg);
    // An element of the output: its row, column and group, the row it lies at (where a grouped call
    // scatters its rows, loaded at each tile's rows), the extents the program's sides are laid over.
    let element = Element {
        row: "%r_grow",
        col: "%r_c1",
        stored: if call.scatter { "%r_srow" } else { "%r_grow" },
        group: is_gmm.then_some("%r_g"),
        rows: if is_gmm { "%r_M_out" } else { "%r_M" },
        cols: "%r_ldo",
    };
    let has_gather = is_gmm && matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let a_gather4 = is_gmm && blackwell_gmm_a_gather4(req, plan);
    let a_uses_tma = plan.uses_tma && (!has_gather || a_gather4);
    let b_uses_tma = plan.b_uses_tma;
    let has_tma_producer = a_uses_tma || b_uses_tma;
    // Gathered rows not loaded via TMA gather4 are copied into SMEM by Role 2 while TMA loads B.
    let a_copied = has_gather && plan.uses_tma && !a_gather4;
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    // B's step scales one each 128 columns (`input_tiled_scales`, `step_scale_row`).
    let tiled_steps = has_step_scales && cfg.input_tiled_scales;
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_block_scaled_tc = req.dtype.is_block_scaled_fp4() || is_mxfp8;
    let is_const_fp4 = is_block_scaled_tc && !is_block_scaled_in;
    let is_swiglu = req.epilogue.is_gated_packed();
    let plain_parted_bs = is_block_scaled_in && cfg.b_parts == 2 && !is_swiglu;
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let cta_mod = if cta_group == 2 { "cta_group::2" } else { "cta_group::1" };
    let sync_scope = if cta_group == 2 { "cluster" } else { "cta" };
    let local_m = plan.tile_m / cta_group;
    let local_n = plan.tile_n / cta_group;
    let residual2 = cfg.residual_slices == 2;
    let a_bytes = req.dtype.checked_tile_bytes(local_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(local_n * plan.tile_k).unwrap_or(0);
    let a_box_rows = if is_gmm || residual2 { local_m } else { dense_a_box_rows(&req, &plan) };
    let a_tx_bytes = req.dtype.checked_tile_bytes(a_box_rows * plan.tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let a_copied_b128 = a_copied
        && matches!(plan.swizzle, SwizzleMode::B128)
        && row_bytes.is_multiple_of(128)
        && local_m.is_multiple_of(8);
    let stage_stride = plan.stage_stride_bytes;
    let sf_stage_bytes =
        block_scale_smem_bytes_per_stage(req, plan.family, plan.uses_tma, plan.tile_n, plan.tile_k);
    let half_stage = crate::codegen::ir::align_up(a_bytes + b_bytes + sf_stage_bytes, 1024);
    let stages = plan.stages;
    let turns = plan.tmem_turns.max(1);
    let swapped_ab = is_blackwell_dense_swapped_ab(req, plan);
    let layout_b = super::plan::blackwell_is_layout_b(plan.exec_family(), plan.tile_m, cta_group);
    let turn_stride = if swapped_ab {
        blackwell_swapped_ab_tmem_turn_stride(plan.tile_m)
    } else if layout_b {
        plan.tile_n / 2
    } else {
        plan.tile_n
    };
    let sf_tmem_off = turns * turn_stride;
    let splits = if cfg.dense_split_k { plan.splits.max(1) } else { 1u32 };
    let bw_a_peers = plan.blackwell_a_mcast_peers();
    let is_bw_mcast_a = bw_a_peers > 1;
    let tile_stride = (plan.active_ctas / plan.cluster_ctas.max(1)).max(1);
    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    let b_peer_stride = if is_swiglu { local_n / 2 } else { local_n };

    let full_bars_off = stage_stride * stages;
    let empty_bars_off = full_bars_off + stages * 8;
    let peer_full_bars_off = empty_bars_off + stages * 8;
    let tmem_full_bars_off = peer_full_bars_off + stages * 8;
    let tmem_empty_bars_off = tmem_full_bars_off + turns * 8;
    let taddr_off = tmem_empty_bars_off + turns * 8;
    let clc_full_off = taddr_off + 8;
    let clc_empty_off = clc_full_off + 8;
    let clc_arm_off = clc_empty_off + 8;
    let clc_buf_off = (clc_arm_off + 8 + 15) & !15;
    let raw_bars_off = clc_buf_off + 16;

    let scale_bytes = block_scale_smem_bytes_per_stage(req, plan.family, plan.uses_tma, plan.tile_n, plan.tile_k)
        + if has_step_scales { 4 * (local_m + local_n) } else { 0 };
    let mut staging = Staging::new(
        req.dtype,
        plan.tile_k,
        "%r_K",
        cfg.b_kn.then_some(b_rows(cfg.b_parts)),
        stages,
        has_tma_producer,
        a_bytes + b_bytes + scale_bytes,
    )
    .with_hw_e2m1(crate::codegen::legalize::dtype_supported_on(cfg.target_sm, MmaDType::NvFp4));
    // Operands read through programs (`hooked::Read`): A's rows span `M_src` (or `M_out` when
    // `routed_prologue_a` indexes routed slots; `M` where dense), B's its N.
    let a_routed = is_gmm && has_gather && call.routed_prologue_a;
    let a_rows = if is_gmm { if a_routed { "%r_M_out" } else { "%r_M_src" } } else { "%r_M" };
    let (a_read, b_read) = staged_reads(hooks, (a_rows, "%r_N"), is_gmm.then_some(("%r_g", gw)), req.accurate);
    let a_read = a_read.map(|r| r.with_routed_rows(a_routed));
    if !a_uses_tma && !a_copied {
        let row_lim = if is_gmm { "%r_gend" } else { "%r_M" };
        let rows = if has_gather {
            TileRowSource::Gathered { base_row: "%r_arow", row_lim, gather_ptr: "%rd_gath", m_src: "%r_M_src" }
        } else {
            TileRowSource::Direct { base_row: "%r_arow", row_lim }
        };
        staging.add_k_minor("%rd_a", rows, local_m, 0, plan.swizzle, "A", a_read);
    }
    if !b_uses_tma {
        let base = if is_gmm { "%rd_wg" } else { "%rd_b" };
        // A gated pair's values (a group's matrix of them) where they lie apart from its gates (`b_parts`).
        let up = (cfg.b_parts == 2).then_some(if is_gmm { "%rd_wg1" } else { "%rd_b1" });
        if cfg.b_kn {
            staging.add_n_minor((base, up), local_n, is_swiglu, a_bytes, cfg.b_kn_swz, plan.swizzle, b_read);
        } else {
            let rows = if is_swiglu {
                TileRowSource::SwigluHalves { base_out_col: "%r_bcol", ldo: "%r_ldo", up, warp_n: local_n }
            } else {
                TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }
            };
            staging.add_k_minor(base, rows, local_n, a_bytes, plan.swizzle, "B", b_read);
        }
    }
    let staging = staging;
    // A copied A's tile rows, read from the gather table once a tile, lie past the staging's barriers: 4 bytes a row
    // (`emit_cache_gathered_rows`), within the planned trailer, as at most 128 rows of a tcgen05 tile are.
    let gathered_rows_off = (raw_bars_off + staging.bar_bytes()).next_multiple_of(16);
    let base_smem_off = stage_stride * stages + gemm_stage_trailer_bytes(stages);
    let ep_slack = plan.smem_bytes.saturating_sub(base_smem_off);
    let has_elem_ops = cfg.epilogue_scales.has_b_column_scales || hooks.epilogue.is_some();
    let (ep_row_bytes, _, ep_smem_need) = if cfg.tma_ep.is_some() {
        blackwell_epilogue_smem_box(
            req,
            plan.family,
            plan.tile_m,
            plan.tile_n,
            cta_group,
            splits,
            ep_slack,
            true,
        )
    } else {
        blackwell_lsu_epilogue_smem_box(req, plan, cta_group, has_elem_ops, ep_slack)
    };
    let smem_ep = (cfg.tma_ep.is_none() && ep_row_bytes > 0 && ep_smem_need > 0).then_some(BlackwellWarpSmem {
        off: base_smem_off,
        row_bytes: ep_row_bytes,
    });
    let prefix_off = (is_gmm && blackwell_gmm_uses_prefix(req, plan))
        .then_some(base_smem_off + ep_smem_need);
    assert!(
        (!a_copied && !a_gather4) || gathered_rows_off + 4 * local_m <= base_smem_off,
        "a gathered A's {local_m} rows past {gathered_rows_off} bytes of base shared memory, of {base_smem_off}"
    );
    let sfb_chunks = tcgen05_sfb_panel_chunks(plan.tile_n);
    let sf_slots = block_scale_sf_slots(req, plan.tile_k);
    let tma_direct_block_scales = is_block_scaled_in
        && !is_const_fp4
        && !a_copied
        && staging.is_empty()
        && !cfg.k_parted
        && !plain_parted_bs
        && super::plan::blackwell_dense_tma_block_scales(
            req, plan, cfg.input_tiled_scales, cfg.b_parts, cfg.residual_slices,
        );
    let sf_tx_bytes = u32::from(tma_direct_block_scales) * sf_slots * (1 + sfb_chunks) * 512;
    let tx_bytes = (if residual2 { 2 } else { 1 })
        * (u32::from(a_uses_tma) * a_tx_bytes + u32::from(b_uses_tma) * b_bytes)
        + sf_tx_bytes;
    let has_loader = has_tma_producer || !staging.is_empty();
    let has_aux_stager =
        a_copied || !staging.is_empty() || (is_block_scaled_in && !tma_direct_block_scales);
    // Pure-TMA 2-CTA pairs (`cta_group::2`, no aux/staged operand, non-block-scaled) complete both
    // CTAs' TMA loads directly onto the leader CTA's `full_bars` via `.cta_group::2.shared::cluster.global`.
    // 1D `cp.async.bulk` (`tma_direct_block_scales`) has no `.cta_group::2` modifier and requires
    // `dst` and `mbarrier` in the same CTA (PTX ISA §9.7.8.24.5), so 2-CTA block-scaled direct-TMA
    // completes each CTA's 2D+1D bulk loads on its local `full_bars` (still eliminating `L_ROLE_AUX`
    // and both `fence.proxy.async` per K-step) and signals leader via `L_MMA_PEER`.
    let direct_2cta_tma = super::plan::blackwell_direct_2cta_tma(req, plan);
    debug_assert_eq!(
        direct_2cta_tma,
        cta_group == 2 && has_tma_producer && !has_aux_stager && !tma_direct_block_scales
    );

    let k_unit = req.dtype.tcgen05_k();
    let tc_kind = tcgen05_kind_for(req.dtype, is_block_scaled_tc);
    let (mma_m, mma_n) = if swapped_ab {
        (plan.tile_n, plan.tile_m)
    } else {
        (plan.tile_m, plan.tile_n)
    };
    let tc_tiled = tcgen05_tiled_mma(
        req.dtype, cta_group as u8, mma_m, mma_n, k_unit, is_block_scaled_tc,
    );
    let idesc = cute::tcgen05_idesc(
        tc_tiled.atom,
        req.dtype,
        swapped_ab && cfg.b_kn_swz.is_some(),
        !swapped_ab && !is_block_scaled_tc && cfg.b_kn_swz.is_some(),
        None,
    );
    let k_minor_desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let desc_a_template = if a_copied && !a_copied_b128 {
        let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, false);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, SwizzleMode::None)
    } else {
        k_minor_desc(local_m)
    };
    let desc_b_template = if let Some(swz) = cfg.b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(swz, plan.tile_k);
        encode_tcgen05_smem_desc(0, b_lbo, b_sbo, 0, swz)
    } else {
        k_minor_desc(local_n)
    };
    // Linear 512 B `[32, 16]` descriptor for `tcgen05.cp.32x128b.warpx4` (NV/Async/Tcgen05.lean).
    let desc_sf_template = encode_tcgen05_smem_desc(0, 128, 128, 0, SwizzleMode::None);

    let k_subtiles = (plan.tile_k / k_unit).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let b_kn_atom_bytes = cfg.b_kn_swz.map(|swz| {
        let seg_n = if is_swiglu { local_n / 2 } else { local_n };
        stage_atom_bytes(req.dtype, swz, seg_n)
    });
    let (blk_shift, blk_size, scale_vec) = if matches!(req.dtype, MmaDType::NvFp4) {
        (4u32, 16u32, 4u32)
    } else if matches!(req.dtype, MmaDType::MxFp4) {
        (5u32, 32u32, 2u32)
    } else {
        (5u32, 32u32, 1u32)
    };
    let fast_u32_scales = true;
    let use_k96_triples = k96_triples(cfg.target_sm, req, plan, b_kn_atom_bytes.is_some());
    let sub_sf_cols = 4 + 4 * sfb_chunks;
    let step_sf_cols = sf_slots * sub_sf_cols * if residual2 { 2 } else { 1 };
    let sf_tmem_slots = derive_sf_tmem_slots(
        is_block_scaled_in && !is_const_fp4 && !use_k96_triples,
        plan.tmem_columns,
        sf_tmem_off,
        step_sf_cols,
    );
    let subtiles_per_slot = (4 / scale_vec).max(1);
    let tma_k_step = if req.dtype.is_block_scaled_fp4() {
        plan.tile_k / 2
    } else {
        plan.tile_k
    };
    let mut drain_regs = if swapped_ab {
        blackwell_swapped_ab_epilogue_box(
            req.output_dtype,
            plan.tile_m,
            u32::MAX,
            false,
            plan.persistent,
        )
        .0
        .max(16)
    } else if is_swiglu && matches!(req.output_dtype, GemmOutputDType::MxFp8) {
        64
    } else if has_step_scales {
        32
    } else {
        blackwell_tcgen05_drain_chunk(
            req,
            cfg.epilogue_scales.has_b_column_scales || hooks.epilogue.is_some(),
            plan,
            cta_group,
        )
        .max(derive_drain_chunk_cols(plan.tile_n))
        .max(32)
    };

    let mut body = Vec::with_capacity(800);
    body.push("// Stage 4 Blackwell 256-thread 3-role Warp-Specialized tcgen05 RingPipeline".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }

    // 0. Shared parameter loads (role-private 64-bit pointers, barrier bases, and grouped dims are
    //    sunk into L_ROLE_TMA / L_ROLE_AUX / L_ROLE_MMA / L_ROLE_EPILOGUE / L_EXIT to keep uniform
    //    registers off unrelated roles and prevent Blackwell UR spills).
    let emit_gmm_off_g_mout = |body: &mut Vec<String>| {
        body.push("ld.param.u64 %rd_off, [p_offsets];".into());
        body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
        body.push("ld.param.u32 %r_G, [p_groups];".into());
        body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    };
    let emit_gmm_n_tn = |body: &mut Vec<String>| {
        body.push("ld.param.u32 %r_N, [p_n];".into());
        emit_gated_rows(body, is_swiglu, cfg.b_parts);
        emit_pos_ceil_div_u32(body, "%r_tn", "%r_N", plan.tile_n * bw_a_peers);
    };
    let emit_gmm_k_kt = |body: &mut Vec<String>| {
        body.push("ld.param.u32 %r_K, [p_k];".into());
        emit_pos_ceil_div_u32(body, "%r_kt", "%r_K", plan.tile_k);
    };
    let emit_kbytes = |body: &mut Vec<String>| {
        let k_elem_shift = match req.dtype {
            MmaDType::Tf32 => 2u32,
            MmaDType::Bf16 | MmaDType::F16 => 1u32,
            _ => 0u32,
        };
        if req.dtype.is_block_scaled_fp4() {
            body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
        } else if k_elem_shift > 0 {
            body.push(format!("shl.b32 %r_kbytes, %r_K, {k_elem_shift};"));
        } else {
            body.push("mov.u32 %r_kbytes, %r_K;".into());
        }
    };
    let emit_role_dense_dims = |body: &mut Vec<String>, need_k_extras: bool, need_k_loop: bool| {
        crate::codegen::gemm::persistent::emit_dense_dim_loads(
            body,
            cfg.legacy_params,
            plan.tile_m,
            plan.tile_k,
        );
        emit_gated_rows(body, is_swiglu, cfg.b_parts);
        if plain_parted_bs {
            body.push("shr.u32 %r_part_n, %r_N, 1;".into());
        }
        if need_k_extras {
            emit_step_scale_row(body, tiled_steps);
            if !a_uses_tma || !b_uses_tma {
                emit_kbytes(body);
            }
            if is_block_scaled_in {
                body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
            }
        }
        emit_pos_ceil_div_u32(body, "%r_tn", "%r_N", plan.tile_n * bw_a_peers);
        emit_pos_ceil_div_u32(body, "%r_tm", "%r_M", plan.tile_m);
        body.push("mul.lo.u32 %r_total_tiles, %r_tm, %r_tn;".into());
        if need_k_loop || cfg.dense_split_k {
            emit_pos_ceil_div_u32(body, "%r_kt", "%r_K", plan.tile_k);
        }
        if cfg.dense_split_k {
            // Each split takes `kt / splits` steps, the first `kt % splits` of them one more: none waits on a longer one.
            body.push(format!("div.u32 %r_kper, %r_kt, {splits};"));
            body.push(format!("rem.u32 %r_krem, %r_kt, {splits};"));
            if plan.persistent {
                body.push(format!("mul.lo.u32 %r_total_work, %r_total_tiles, {splits};"));
            }
        }
    };
    let emit_role_rank = |body: &mut Vec<String>| {
        if cta_group == 2 {
            emit_tcgen05_cta_group2_rank_mask(body);
            if is_bw_mcast_a {
                body.push("shr.u32 %r_npeer, %r_rank, 1;".into());
                body.push("mov.u32 %r_tmp, 5;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, %r_peer;".into());
                body.push("cvt.u16.u32 %rh_amcast, %r_tmp;".into());
                body.push("mov.u16 %rh_empty, 15;".into());
            }
        }
    };

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());

    if cta_group == 2 && plan.uses_clc {
        emit_tcgen05_cta_group2_rank_mask(&mut body);
    }

    // The slot address dies immediately after allocation.
    body.push(format!("add.u32 %r_bar, %r_smem, {taddr_off};"));
    emit_tcgen05_tmem_alloc_and_mbar_start(&mut body, cta_group, "%r_bar", plan.tmem_columns);

    // Warps 6..7 (or 6..9 when `plan.threads_per_block == 320` on `a_copied` gathered MoE):
    // each thread arrives once its own `cp.async` copies land, and once for its own stores.
    let aux_writes = !staging.is_empty() || a_copied;
    let aux_threads = if a_copied && staging.is_empty() && !is_block_scaled_in {
        plan.threads_per_block.saturating_sub(192).max(SETTLE_THREADS)
    } else {
        SETTLE_THREADS
    };
    let aux_arrivals = if aux_writes {
        aux_threads * (1 + u32::from(a_copied))
    } else if has_aux_stager {
        2
    } else {
        0
    };
    let full_arrivals = u32::from(has_tma_producer) + aux_arrivals;
    staging.emit_bars(&mut body, "%r_smem", raw_bars_off);
    for s in 0..stages {
        let off = s * 8;
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_smem + {}], {full_arrivals};",
            full_bars_off + off
        ));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_smem + {}], {bw_a_peers};",
            empty_bars_off + off
        ));
        staging.emit_bar_init(&mut body, s);
        if cta_group == 2 && !direct_2cta_tma {
            body.push(format!(
                "mbarrier.init.shared::cta.b64 [%r_smem + {}], 1;",
                peer_full_bars_off + off
            ));
        }
    }
    let ep_arrivals = 4 * cta_group;
    for t in 0..turns {
        let off = t * 8;
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_smem + {}], 1;",
            tmem_full_bars_off + off
        ));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_smem + {}], {ep_arrivals};",
            tmem_empty_bars_off + off
        ));
    }
    if plan.uses_clc {
        let clc_consumers: u32 = 5 + if has_aux_stager { 2 } else { 0 };
        if cta_group == 2 {
            body.push("@%p_leader bra L_MBAR_CLCF_L;".into());
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {clc_full_off}], 2;"));
            body.push("bra L_MBAR_CLCF_D;".into());
            body.push("L_MBAR_CLCF_L:".into());
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {clc_full_off}], 1;"));
            body.push("L_MBAR_CLCF_D:".into());
        } else {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {clc_full_off}], 1;"));
        }
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_smem + {clc_empty_off}], {clc_consumers};"
        ));
        if cta_group == 2 {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {clc_arm_off}], 1;"));
        }
    }
    body.push("L_AFTER_MBAR:".into());
    if a_copied || (a_uses_tma && a_box_rows < local_m) {
        // Gathered/staged A zeroes all `a_bytes` per stage; dense TMA loads `[0, a_box_rows)`
        // of each swizzle atom, so zero only its unloaded tail `[a_box_rows, local_m)`.
        let (limit_bytes, num_atoms, a_atom_bytes, tail_base) = if a_copied {
            (a_bytes, 1u32, 0u32, 0u32)
        } else {
            let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
            let num_atoms = row_bytes.checked_div(atom_bytes).unwrap_or(1);
            (
                (local_m - a_box_rows) * atom_bytes,
                num_atoms,
                local_m * atom_bytes,
                a_box_rows * atom_bytes,
            )
        };
        body.push("mov.b32 %r_pk0, 0;".into());
        body.push("shl.b32 %r_off, %r_tid, 4;".into());
        body.push("L_ZERO_A:".into());
        body.push(format!("setp.ge.u32 %p_v, %r_off, {limit_bytes};"));
        body.push("@%p_v bra L_ZEROED_A;".into());
        body.push("add.u32 %r_dst, %r_smem, %r_off;".into());
        for s in 0..stages {
            for a in 0..num_atoms {
                let at_stage = at("%r_dst", s * stage_stride + a * a_atom_bytes + tail_base);
                body.push(format!("st.shared.v4.b32 {at_stage}, {{%r_pk0, %r_pk0, %r_pk0, %r_pk0}};"));
            }
        }
        body.push(format!("add.u32 %r_off, %r_off, {};", 16 * plan.threads_per_block));
        body.push("bra L_ZERO_A;".into());
        body.push("L_ZEROED_A:".into());
    }
    if let Some(pfx_off) = prefix_off {
        emit_gmm_off_g_mout(&mut body);
        emit_gmm_n_tn(&mut body);
        emit_expert_prefix_smem(&mut body, plan.tile_m, plan.threads_per_block, pfx_off);
    }
    emit_ring_post_init_sync_and_const_fp4(
        &mut body, cta_group, is_const_fp4, req.dtype, (sf_tmem_off, sfb_chunks), taddr_off, false,
    );

    // Shared role tile-walker helpers (Dense planar-snake vs GroupedGmm ragged group walker).
    let emit_role_init = |body: &mut Vec<String>| {
        body.push("mov.u32 %r_cx, %ctaid.x;".into());
        if is_gmm {
            if let Some(pfx_off) = prefix_off {
                body.push(format!(
                    "ld.shared.u32 %r_total_tiles, [%r_smem + {}];",
                    pfx_off + req.groups * 4
                ));
            } else {
                body.push("mov.u32 %r_g, 0;".into());
                body.push("mov.u32 %r_gtile_base, 0;".into());
            }
            if cta_group == 2 {
                body.push("shr.u32 %r_my_tile, %r_cx, 1;".into());
            } else {
                body.push("mov.u32 %r_my_tile, %r_cx;".into());
            }
        } else if plan.persistent && !plan.uses_clc {
            let dst = if cfg.dense_split_k { "%r_work_idx" } else { "%r_tile_idx" };
            let cl_shift = plan.cluster_ctas.trailing_zeros();
            if cl_shift > 0 {
                body.push(format!("shr.u32 {dst}, %r_cx, {cl_shift};"));
            } else {
                body.push(format!("mov.u32 {dst}, %r_cx;"));
            }
        } else {
            let n_unit_shift = (cta_group * bw_a_peers).trailing_zeros();
            if n_unit_shift > 0 {
                body.push(format!("shr.u32 %r_nt, %r_cx, {n_unit_shift};"));
            } else {
                body.push("mov.u32 %r_nt, %r_cx;".into());
            }
            body.push("mov.u32 %r_mt, %ctaid.y;".into());
            body.push("mad.lo.u32 %r_tile_idx, %r_mt, %r_tn, %r_nt;".into());
            if cfg.dense_split_k {
                body.push("mov.u32 %r_sp, %ctaid.z;".into());
            }
            if plan.uses_clc {
                body.push("mov.u32 %r_cpar, 0;".into());
                body.push("mov.u32 %r_ccnt, 0;".into());
            }
        }
    };

    let aux_needs_bg = is_block_scaled_in || hooks.b.is_some_and(|r| r.program.reads_group());
    let ep_needs_bg =
        req.epilogue.has_bias() || cfg.epilogue_scales.has_b_column_scales || has_step_scales;
    let role_needs_bg = |role: &str| match role {
        "TMA" => true,
        "AUX" => aux_needs_bg,
        "EP" => ep_needs_bg,
        _ => false,
    };

    // Emits the start of a role's tile loop (including outer group loop for GroupedGmm).
    let emit_role_begin = |body: &mut Vec<String>,
                           role: &str,
                           done_lbl: &str,
                           compute_coords: bool,
                           setup_ep_ptrs: bool,
                           setup_sfb_ptr: bool| {
        let emit_plain_parted_bs_coords = |body: &mut Vec<String>| {
            if plain_parted_bs {
                body.push("setp.ge.u32 %p_bpart1, %r_dcol, %r_part_n;".into());
                body.push("sub.u32 %r_dcol_sf, %r_dcol, %r_part_n;".into());
                body.push("selp.u32 %r_dcol_sf, %r_dcol_sf, %r_dcol, %p_bpart1;".into());
                body.push("sub.u32 %r_bcol_loc, %r_bcol, %r_part_n;".into());
                body.push("selp.u32 %r_bcol_loc, %r_bcol_loc, %r_bcol, %p_bpart1;".into());
                if setup_sfb_ptr {
                    body.push("selp.b64 %rd_sfb, %rd_sfb1, %rd_sfb0, %p_bpart1;".into());
                }
            }
        };
        if is_gmm {
            let emit_gmm_group_ptrs = |body: &mut Vec<String>| {
                if role_needs_bg(role) {
                    emit_bank_group(body, bg);
                }
                if setup_ep_ptrs && req.epilogue.has_bias() {
                    body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
                }
                if setup_ep_ptrs && cfg.epilogue_scales.has_b_column_scales {
                    body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
                }
                if role == "TMA" && !b_uses_tma {
                    body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
                    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
                    body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
                    if cfg.b_parts == 2 {
                        body.push("add.u64 %rd_wg1, %rd_w1, %rd_ep_off;".into());
                    }
                }
                if setup_sfb_ptr && is_block_scaled_in {
                    let sfb_n_reg = if plain_parted_bs { "%r_part_n" } else { "%r_N" };
                    if cfg.input_tiled_scales || cfg.b_tiled_scales {
                        body.push(format!("add.u32 %r_tmp, {sfb_n_reg}, 127;"));
                        body.push("shr.u32 %r_tmp, %r_tmp, 7;".into());
                        body.push("add.u32 %r_sb_k, %r_kblks, 3;".into());
                        body.push("shr.u32 %r_sb_k, %r_sb_k, 2;".into());
                        body.push("mul.wide.u32 %rd_ep_off, %r_tmp, %r_sb_k;".into());
                        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 9;".into());
                    } else {
                        body.push(format!("mul.wide.u32 %rd_ep_off, {sfb_n_reg}, %r_kblks;"));
                    }
                    body.push(format!("cvt.u64.u32 %rd_ep_ptr, {gw};"));
                    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    if plain_parted_bs {
                        body.push("add.u64 %rd_sfb0, %rd_sfb_all, %rd_ep_off;".into());
                        body.push("add.u64 %rd_sfb1, %rd_sfb1_all, %rd_ep_off;".into());
                    } else {
                        body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
                    }
                }
                if setup_sfb_ptr && has_step_scales {
                    body.push("shr.u32 %r_tmp, %r_K, 7;".into());
                    body.push(format!("mul.wide.u32 %rd_ep_off, {}, %r_tmp;", step_scale_row(tiled_steps)));
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push(format!("cvt.u64.u32 %rd_ep_ptr, {gw};"));
                    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
                }
            };
            let emit_gmm_tile_coords = |body: &mut Vec<String>| {
                if compute_coords {
                    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
                    emit_planar_snake_coords(
                        body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt",
                    );
                    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {}, %r_gstart;", plan.tile_m));
                    body.push(format!("mul.lo.u32 %r_dcol, %r_nt, {out_tile_n};"));
                    if cta_group == 2 {
                        body.push(format!("mad.lo.u32 %r_arow, %r_peer, {local_m}, %r_arow;"));
                        body.push(format!(
                            "mad.lo.u32 %r_bcol, %r_peer, {b_peer_stride}, %r_dcol;"
                        ));
                    } else {
                        body.push("mov.u32 %r_bcol, %r_dcol;".into());
                    }
                    emit_plain_parted_bs_coords(body);
                }
            };
            if let Some(pfx_off) = prefix_off {
                // O(log G) SMEM prefix binary search (`p_groups == Fixed(req.groups)`); MMA skips group lookup completely.
                body.push(format!("L_{role}_PTILE:"));
                body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_total_tiles;".into());
                body.push(format!("@%p_tdone bra {done_lbl};"));
                if compute_coords || setup_ep_ptrs || setup_sfb_ptr {
                    emit_gmm_off_g_mout(body);
                    body.push(format!("add.u32 %r_pfx_base, %r_smem, {pfx_off};"));
                    emit_expert_bsearch_smem(body, req.groups);
                    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
                    emit_pos_ceil_div_u32(body, "%r_gtm", "%r_glen", plan.tile_m);
                    emit_gmm_group_ptrs(body);
                    emit_gmm_tile_coords(body);
                }
                if role == "MMA" {
                    body.push("mov.u32 %r_kstart, 0;".into());
                    body.push("mov.u32 %r_kend, %r_kt;".into());
                }
            } else {
                // Linear group walker (`G == 1` or insufficient remaining SMEM slack for prefix table).
                body.push(format!("L_{role}_GRP:"));
                body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
                body.push(format!("@%p_gdone bra {done_lbl};"));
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
                body.push(format!("@%p_empty bra L_{role}_GNEXT;"));
                body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
                emit_pos_ceil_div_u32(body, "%r_gtm", "%r_glen", plan.tile_m);
                body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
                body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
                // Skip group pointer setup whenever this CTA's next tile lies past this group.
                body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
                body.push(format!("@%p_tdone bra L_{role}_GADV;"));
                emit_gmm_group_ptrs(body);

                body.push(format!("L_{role}_TILE:"));
                body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
                body.push(format!("@%p_tdone bra L_{role}_GADV;"));
                emit_gmm_tile_coords(body);
                if role == "MMA" {
                    body.push("mov.u32 %r_kstart, 0;".into());
                    body.push("mov.u32 %r_kend, %r_kt;".into());
                }
            }
        } else {
            body.push(format!("L_{role}_TILE:"));
            if cfg.dense_split_k && plan.persistent && !plan.uses_clc {
                body.push("setp.ge.u32 %p_tdone, %r_work_idx, %r_total_work;".into());
                body.push(format!("@%p_tdone bra {done_lbl};"));
                body.push(format!("div.u32 %r_tile_idx, %r_work_idx, {splits};"));
                body.push(format!("rem.u32 %r_sp, %r_work_idx, {splits};"));
            } else {
                body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
                body.push(format!("@%p_tdone bra {done_lbl};"));
            }
            if cfg.dense_split_k {
                body.push("min.u32 %r_kend, %r_sp, %r_krem;".into());
                body.push("mad.lo.u32 %r_kstart, %r_sp, %r_kper, %r_kend;".into());
                body.push("setp.lt.u32 %p_kempty, %r_sp, %r_krem;".into());
                body.push("selp.u32 %r_kend, 1, 0, %p_kempty;".into());
                body.push("add.u32 %r_kend, %r_kend, %r_kper;".into());
                body.push("add.u32 %r_kend, %r_kend, %r_kstart;".into());
                body.push("setp.ge.u32 %p_kempty, %r_kstart, %r_kend;".into());
                if !(cfg.ordered_planes && role == "EP") {
                    body.push(format!("@%p_kempty bra L_{role}_NEXT;"));
                }
            } else if role == "MMA" {
                body.push("mov.u32 %r_kstart, 0;".into());
                body.push("mov.u32 %r_kend, %r_kt;".into());
            }
            if compute_coords {
                if plan.persistent && !plan.uses_clc {
                    emit_planar_snake_coords(
                        body, "%r_tile_idx", "%r_tm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt",
                    );
                }
                if is_bw_mcast_a {
                    body.push("shl.b32 %r_nt, %r_nt, 1;".into());
                    body.push("add.u32 %r_nt, %r_nt, %r_npeer;".into());
                }
                if cta_group == 2 {
                    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
                    body.push(format!("mad.lo.u32 %r_arow, %r_peer, {local_m}, %r_arow;"));
                    body.push(format!("mul.lo.u32 %r_dcol, %r_nt, {out_tile_n};"));
                    body.push(format!(
                        "mad.lo.u32 %r_bcol, %r_peer, {b_peer_stride}, %r_dcol;"
                    ));
                } else {
                    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {local_m};"));
                    body.push(format!("mul.lo.u32 %r_dcol, %r_nt, {out_tile_n};"));
                    body.push("mov.u32 %r_bcol, %r_dcol;".into());
                }
                emit_plain_parted_bs_coords(body);
            }
        }
    };

    let emit_role_end = |body: &mut Vec<String>, role: &str, done_lbl: &str| {
        body.push(format!("L_{role}_NEXT:"));
        if is_gmm && role == "TMA" && a_gather4 {
            body.push("bar.warp.sync 0xffffffff;".into());
        }
        if is_gmm {
            body.push(format!("add.u32 %r_my_tile, %r_my_tile, {tile_stride};"));
            if prefix_off.is_some() {
                body.push(format!("bra L_{role}_PTILE;"));
            } else {
                body.push(format!("bra L_{role}_TILE;"));
                body.push(format!("L_{role}_GADV:"));
                body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
                body.push(format!("L_{role}_GNEXT:"));
                body.push("add.u32 %r_g, %r_g, 1;".into());
                body.push(format!("bra L_{role}_GRP;"));
            }
        } else if plan.uses_clc {
            if role == "TMA" {
                body.push("@!%p_l0 bra L_TMA_CLC_SPINF;".into());
                body.push("xor.b32 %r_epar, %r_cpar, 1;".into());
                body.push("L_TMA_CLC_SPINE:".into());
                body.push(format!(
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_smem + {clc_empty_off}], %r_epar;"
                ));
                body.push("@!%p_wait bra L_TMA_CLC_SPINE;".into());
                if cta_group == 2 {
                    body.push("@%p_leader bra L_TMA_CLC_LDR;".into());
                    body.push(format!(
                        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem + {clc_full_off}], 16;"
                    ));
                    body.push(format!("add.u32 %r_bar, %r_smem, {clc_arm_off};"));
                    body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
                    body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
                    body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
                    body.push("bra L_TMA_CLC_WAITF;".into());
                    body.push("L_TMA_CLC_LDR:".into());
                    body.push("L_TMA_CLC_SPINA:".into());
                    body.push(format!(
                        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_wait, [%r_smem + {clc_arm_off}], %r_cpar;"
                    ));
                    body.push("@!%p_wait bra L_TMA_CLC_SPINA;".into());
                    body.push("or.b32 %r_tmp, %r_lrank, 1;".into());
                    body.push(format!("add.u32 %r_bar, %r_smem, {clc_full_off};"));
                    body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
                    body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_tmp;".into());
                    body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
                    body.push("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], 16;".into());
                    body.push(format!("add.u32 %r_dst, %r_smem, {clc_buf_off};"));
                    body.push(
                        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r_dst], [%r_bar];"
                            .into(),
                    );
                    body.push("L_TMA_CLC_WAITF:".into());
                } else {
                    body.push(format!("add.u32 %r_bar, %r_smem, {clc_full_off};"));
                    body.push("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], 16;".into());
                    body.push(format!("add.u32 %r_dst, %r_smem, {clc_buf_off};"));
                    body.push(
                        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r_dst], [%r_bar];"
                            .into(),
                    );
                }
                body.push("L_TMA_CLC_SPINF:".into());
                body.push(format!(
                    "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_smem + {clc_full_off}], %r_cpar;"
                ));
                body.push("@!%p_wait bra L_TMA_CLC_SPINF;".into());
                body.push(format!("ld.shared.b128 %q_clc, [%r_smem + {clc_buf_off}];"));
                body.push("fence.proxy.async.shared::cta;".into());
                body.push("bar.warp.sync 0xffffffff;".into());
            } else {
                body.push(format!("L_{role}_CLC_SPINF:"));
                body.push(format!(
                    "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_smem + {clc_full_off}], %r_cpar;"
                ));
                body.push(format!("@!%p_wait bra L_{role}_CLC_SPINF;"));
                body.push(format!("ld.shared.b128 %q_clc, [%r_smem + {clc_buf_off}];"));
                body.push("fence.proxy.async.shared::cta;".into());
                body.push("bar.warp.sync 0xffffffff;".into());
                body.push(format!("@!%p_l0 bra L_{role}_CLC_AD;"));
                body.push(format!(
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {clc_empty_off}];"
                ));
                body.push(format!("L_{role}_CLC_AD:"));
            }
            body.push("clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p_clc_ok, %q_clc;".into());
            body.push(format!("@!%p_clc_ok bra {done_lbl};"));
            body.push("clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r_nt, %q_clc;".into());
            body.push("clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %r_mt, %q_clc;".into());
            if cta_group == 2 {
                body.push("shr.u32 %r_nt, %r_nt, 1;".into());
            }
            body.push("mad.lo.u32 %r_tile_idx, %r_mt, %r_tn, %r_nt;".into());
            body.push("xor.b32 %r_cpar, %r_cpar, 1;".into());
            body.push(format!("bra L_{role}_TILE;"));
        } else if plan.persistent {
            if cfg.dense_split_k {
                body.push(format!("add.u32 %r_work_idx, %r_work_idx, {tile_stride};"));
            } else {
                body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
            }
            body.push(format!("bra L_{role}_TILE;"));
        } else {
            body.push(format!("bra {done_lbl};"));
        }
    };

    let emit_load_sf_ptrs = |body: &mut Vec<String>| {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        let sfb_reg = if is_gmm {
            "%rd_sfb_all"
        } else if plain_parted_bs {
            "%rd_sfb0"
        } else {
            "%rd_sfb"
        };
        body.push(format!("ld.param.u64 {sfb_reg}, [p_sfb];"));
        body.push(format!("cvta.to.global.u64 {sfb_reg}, {sfb_reg};"));
        if plain_parted_bs {
            let sfb1_reg = if is_gmm { "%rd_sfb1_all" } else { "%rd_sfb1" };
            body.push(format!("ld.param.u64 {sfb1_reg}, [p_sfb1];"));
            body.push(format!("cvta.to.global.u64 {sfb1_reg}, {sfb1_reg};"));
        }
    };
    let emit_load_gather = |body: &mut Vec<String>| {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    };
    // 2. Role dispatch (`warps 0..3` epilogue, `warp 4` TMA, `warp 5` MMA, `warps 6..7` aux/rejoin).
    //    On pure-TMA 256-thread kernels (`!has_aux_stager`), derive the resident CTA tier from
    //    target SMEM/TMEM facts (`blackwell_tcgen05_cta_occupancy_tier`): 2-CTA/SM tiers stay within
    //    the 32,768-reg/CTA half-file (`192 + 64`) and emit `.minnctapersm 2`, while 1-CTA/SM tiers
    //    reallocate `232 + 64` so wide `tcgen05.ld` + fused epilogues stay spill-free.
    let use_setmaxnreg = !has_aux_stager && plan.threads_per_block == 256;
    let cta_occ_tier = crate::codegen::legalize::NvidiaTargetFacts::for_sm(cfg.target_sm).map_or(
        1,
        |facts| {
            super::plan::blackwell_tcgen05_cta_occupancy_tier(
                facts,
                plan.tmem_columns,
                plan.smem_bytes,
                2,
            )
        },
    );
    let ep_inc_regs = if cta_occ_tier >= 2 { 192 } else { 232 };
    let min_ctas_per_sm = if use_setmaxnreg && cta_occ_tier >= 2 { 2 } else { 1 };
    // Producer (`setmaxnreg.dec`) and consumer (`setmaxnreg.inc`) warpgroups must never rejoin on
    // the same CFG block (`ir::check_setmaxnreg_disjoint`); route warps 4..7 to `L_REJOIN_PROD`.
    let prod_rejoin = if use_setmaxnreg { "L_REJOIN_PROD" } else { "L_REJOIN" };
    body.push("setp.lt.u32 %p_role, %r_warp, 4;".into());
    body.push("@%p_role bra L_ROLE_EPILOGUE;".into());
    if use_setmaxnreg {
        body.push("setmaxnreg.dec.sync.aligned.u32 64;".into());
    }
    if has_loader {
        body.push("setp.eq.u32 %p_role, %r_warp, 4;".into());
        body.push("@%p_role bra L_ROLE_TMA;".into());
    }
    body.push("setp.eq.u32 %p_role, %r_warp, 5;".into());
    body.push("@%p_role bra L_ROLE_MMA;".into());
    if has_aux_stager {
        body.push("setp.ge.u32 %p_role, %r_warp, 6;".into());
        body.push("@%p_role bra L_ROLE_AUX;".into());
    }
    body.push(format!("bra {prod_rejoin};"));

    let emit_role_gmm_common = |body: &mut Vec<String>, need_m_src: bool| {
        if prefix_off.is_none() {
            emit_gmm_off_g_mout(body);
        }
        emit_gmm_n_tn(body);
        emit_gmm_k_kt(body);
        if need_m_src {
            body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
        }
        if plain_parted_bs {
            body.push("shr.u32 %r_part_n, %r_N, 1;".into());
        }
    };

    let emit_k_loop_begin = |body: &mut Vec<String>, label: &str| {
        if cfg.dense_split_k {
            body.push("mov.u32 %r_kidx, %r_kstart;".into());
            body.push(format!("{label}:"));
            body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kend;".into());
        } else {
            body.push("mov.u32 %r_kidx, 0;".into());
            body.push(format!("{label}:"));
            body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        }
    };

    // ============================================================================================
    // ROLE 1: Loader (warp 4). Lane 0 issues the TMA loads, all lanes fetch the rows TMA cannot load.
    // ============================================================================================
    if has_loader {
        body.push("L_ROLE_TMA:".into());
        body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
        if !plan.uses_clc && staging.is_empty() && !a_gather4 {
            body.push("elect.sync _|%p_role, 0xffffffff;".into());
            body.push(format!("@!%p_role bra {prod_rejoin};"));
        }
        emit_role_rank(&mut body);
        staging.emit_bars(&mut body, "%r_smem", raw_bars_off);
        if is_gmm {
            emit_role_gmm_common(&mut body, (!a_uses_tma && !a_copied) || !staging.is_empty());
            if role_needs_bg("TMA") {
                emit_load_first(&mut body, bg);
            }
            if !a_uses_tma || !b_uses_tma {
                emit_kbytes(&mut body);
                if !b_uses_tma {
                    let w_row = match hooks.b {
                        Some(read) => {
                            read.emit_row_bytes(&mut body, "%r_K", "%r_sg_tmp");
                            "%r_sg_tmp"
                        }
                        None => "%r_kbytes",
                    };
                    body.push(format!("mul.wide.u32 %rd_w_stride, {}, {w_row};", b_rows(cfg.b_parts)));
                }
            }
        } else {
            emit_role_dense_dims(&mut body, !a_uses_tma || !b_uses_tma, true);
        }
        staging.emit_setup(&mut body);
        if a_uses_tma {
            body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
            body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
        } else if !a_copied {
            body.push("ld.param.u64 %rd_a, [p_a];".into());
            body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        }
        if is_gmm {
            if b_uses_tma {
                body.push("mov.u64 %rd_tmap_w, tmap_w;".into());
                body.push("cvta.param.u64 %rd_tmap_w, %rd_tmap_w;".into());
            } else {
                body.push("ld.param.u64 %rd_w, [p_w];".into());
                body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
            }
        } else if b_uses_tma {
            body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
            body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
        } else {
            body.push("ld.param.u64 %rd_b, [p_b];".into());
            body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
        }
        emit_load_b_part(&mut body, cfg.b_parts, b_uses_tma, if is_gmm { "w" } else { "b" });
        if tma_direct_block_scales {
            emit_load_sf_ptrs(&mut body);
            body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
            for (src, count_dst, max_dst, add, sh) in [
                ("%r_kblks", Some("%r_sf_ktiles"), "%r_sf_kmax", 3u32, 2u32),
                ("%r_M", None, "%r_sf_mmax", 127, 7),
                ("%r_N", None, "%r_sf_nmax", 127, 7),
            ] {
                body.push(format!("add.u32 %r_tmp, {src}, {add};"));
                body.push(format!("shr.u32 %r_tmp, %r_tmp, {sh};"));
                body.push("max.u32 %r_tmp, %r_tmp, 1;".into());
                if let Some(cnt) = count_dst {
                    body.push(format!("mov.u32 {cnt}, %r_tmp;"));
                }
                body.push(format!("sub.u32 {max_dst}, %r_tmp, 1;"));
            }
        }
        if cfg.k_parted {
            body.push("mov.u64 %rd_tmap_a1, tmap_a1;".into());
            body.push("cvta.param.u64 %rd_tmap_a1, %rd_tmap_a1;".into());
            body.push("mov.u64 %rd_tmap_w1, tmap_w1;".into());
            body.push("cvta.param.u64 %rd_tmap_w1, %rd_tmap_w1;".into());
            body.push("shr.u32 %r_kt_half, %r_kt, 1;".into());
        }
        if has_gather && !a_gather4 && !a_uses_tma && !a_copied {
            emit_load_gather(&mut body);
        }
        if a_gather4 {
            emit_load_gather(&mut body);
            body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
        }
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_par, 0;".into());
        emit_role_init(&mut body);
        emit_role_begin(&mut body, "TMA", prod_rejoin, true, false, false);
        if a_gather4 {
            body.push(format!("add.u32 %r_g4_buf, %r_smem, {gathered_rows_off};"));
            emit_gather4_load_indices(
                &mut body,
                local_m,
                0,
                ("%r_arow", "%r_gend"),
                ("%rd_gath", "%r_M_src"),
                "%r_g4_buf",
                "gmma",
            );
        }
        if (plan.uses_clc || a_gather4) && staging.is_empty() {
            body.push("bar.warp.sync 0xffffffff;".into());
            body.push("elect.sync _|%p_role, 0xffffffff;".into());
            body.push("@!%p_role bra L_TMA_NEXT;".into());
        }
        if tma_direct_block_scales {
            let emit_sf_tile_ptr = |body: &mut Vec<String>, idx: &str, max: &str, base: &str, dst: &str| {
                body.push(format!("min.u32 %r_tmp, {idx}, {max};"));
                body.push(format!("mul.wide.u32 {dst}, %r_tmp, %r_sf_ktiles;"));
                body.push(format!("shl.b64 {dst}, {dst}, 9;"));
                body.push(format!("add.u64 {dst}, {base}, {dst};"));
            };
            body.push("shr.u32 %r_sf_row, %r_arow, 7;".into());
            emit_sf_tile_ptr(&mut body, "%r_sf_row", "%r_sf_mmax", "%rd_sfa", "%rd_sfa_tile");
            body.push("shr.u32 %r_sf_col, %r_dcol, 7;".into());
            emit_sf_tile_ptr(&mut body, "%r_sf_col", "%r_sf_nmax", "%rd_sfb", "%rd_sfb_tile");
            if sfb_chunks > 1 {
                body.push("add.u32 %r_tmp, %r_sf_col, 1;".into());
                emit_sf_tile_ptr(&mut body, "%r_tmp", "%r_sf_nmax", "%rd_sfb", "%rd_sfb_tile1");
            }
        }

        emit_k_loop_begin(&mut body, "L_TMA_K");
        body.push("@%p_kdone bra L_TMA_NEXT;".into());

        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        let (free_bar, scope) = if staging.waits_for_slots() {
            staging.emit_slot_bar(&mut body);
            ("%r_sg_bar", "cta")
        } else {
            body.push("add.u32 %r_bar, %r_smem, %r_boff;".into());
            body.push(format!("add.u32 %r_bar, %r_bar, {empty_bars_off};"));
            ("%r_bar", sync_scope)
        };
        body.push("xor.b32 %r_epar, %r_par, 1;".into());
        body.push("L_TMA_SPIN_E:".into());
        body.push(format!(
            "mbarrier.try_wait.parity.acquire.{scope}.shared::cta.b64 %p_wait, [{free_bar}], %r_epar;"
        ));
        body.push("@!%p_wait bra L_TMA_SPIN_E;".into());

        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        if has_tma_producer {
            if !staging.is_empty() {
                body.push("bar.warp.sync 0xffffffff;".into());
                body.push("elect.sync _|%p_role, 0xffffffff;".into());
                body.push("@!%p_role bra L_TMA_ISSUED;".into());
            }
            body.push("add.u32 %r_bar, %r_smem, %r_boff;".into());
            body.push(format!("add.u32 %r_bar, %r_bar, {full_bars_off};"));
            emit_tma_expect_tx_or_pair_map(&mut body, direct_2cta_tma, tx_bytes);
            if cfg.k_parted {
                body.push("setp.ge.u32 %p_kp1, %r_kidx, %r_kt_half;".into());
                body.push("sub.u32 %r_kidx_loc, %r_kidx, %r_kt_half;".into());
                body.push("selp.u32 %r_kidx_loc, %r_kidx_loc, %r_kidx, %p_kp1;".into());
                body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx_loc, {tma_k_step};"));
            } else {
                body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {tma_k_step};"));
            }
        }
        let tma_cluster = if is_bw_mcast_a {
            TmaLoadCluster::Paired2CtaPeerSlicedA { a_mask: "%rh_amcast", npeer: "%r_npeer" }
        } else if direct_2cta_tma {
            TmaLoadCluster::Paired2Cta
        } else {
            TmaLoadCluster::Local
        };
        if has_tma_producer && is_gmm {
            let emit_gmm_b_tma = |body: &mut Vec<String>, a_map: &str, b_map: &str, bcol_reg: &str, tag: &str| {
                // `emit_gmm_tma_atoms` advances its K-coordinate cursor across multi-atom tiles;
                // copy onto `%r_kcoord_b` whenever `a_gather4` runs afterwards so A reads from the
                // original K coordinate rather than an advanced cursor.
                let b_kreg = if a_gather4 {
                    body.push("mov.u32 %r_kcoord_b, %r_kcoord;".into());
                    "%r_kcoord_b"
                } else {
                    "%r_kcoord"
                };
                emit_gmm_tma_atoms(
                    body,
                    req.dtype,
                    plan.swizzle,
                    plan.tile_k,
                    local_m,
                    local_n,
                    (a_uses_tma && !a_gather4, b_uses_tma),
                    "%r_sbase",
                    "%r_bbase",
                    b_kreg,
                    "%r_arow",
                    bcol_reg,
                    gw,
                    a_map,
                    b_map,
                    tma_up(cfg.b_parts, "%rd_tmap_w", "%rd_tmap_w1"),
                    "%r_bar",
                    a_bytes,
                    if is_swiglu { 2 } else { 0 },
                    cfg.b_kn_swz,
                    tma_cluster,
                    Some(tag),
                );
            };
            // Issue B's bulk 3D TMA load BEFORE the serial `gather4` A quartets so B's DRAM
            // transfer overlaps completely with the 16..32 `UTMALDG.GATHER4` issue slots.
            if cfg.k_parted {
                body.push("@%p_kp1 bra L_TMA_KP1;".into());
                emit_gmm_b_tma(&mut body, "%rd_tmap_a", "%rd_tmap_w", "%r_bcol", "kp0");
                body.push("bra L_TMA_KP_DONE;".into());
                body.push("L_TMA_KP1:".into());
                emit_gmm_b_tma(&mut body, "%rd_tmap_a1", "%rd_tmap_w1", "%r_bcol", "kp1");
                body.push("L_TMA_KP_DONE:".into());
            } else if plain_parted_bs {
                body.push("@%p_bpart1 bra L_TMA_BP1;".into());
                emit_gmm_b_tma(&mut body, "%rd_tmap_a", "%rd_tmap_w", "%r_bcol_loc", "0");
                body.push("bra L_TMA_BP_DONE;".into());
                body.push("L_TMA_BP1:".into());
                emit_gmm_b_tma(&mut body, "%rd_tmap_a", "%rd_tmap_w1", "%r_bcol_loc", "1");
                body.push("L_TMA_BP_DONE:".into());
            } else {
                emit_gmm_b_tma(&mut body, "%rd_tmap_a", "%rd_tmap_w", "%r_bcol", "g");
            }
            if a_gather4 {
                body.push(format!("add.u32 %r_g4_buf, %r_smem, {gathered_rows_off};"));
                emit_tma_gather4_atoms(
                    &mut body,
                    req.dtype,
                    plan.swizzle,
                    plan.tile_k,
                    (local_m, local_m, 0),
                    "%rd_tmap_a",
                    "%r_sbase",
                    "%r_kcoord",
                    "%r_bar",
                    "%r_g4_buf",
                    tma_cluster,
                    "gmma",
                );
            }
        } else if has_tma_producer {
            let emit_tma_plane = |body: &mut Vec<String>, sbase: &str, arow: &str, bcol: &str, b_map: &str| {
                emit_tma_2d_atoms_stage4(
                    body,
                    req.dtype,
                    plan.swizzle,
                    plan.tile_k,
                    local_m,
                    local_n,
                    (a_uses_tma, b_uses_tma),
                    sbase,
                    "%r_bbase",
                    "%r_kcoord",
                    arow,
                    bcol,
                    b_map,
                    tma_up(cfg.b_parts, "%rd_tmap_b", "%rd_tmap_b1"),
                    "%r_bar",
                    a_bytes,
                    if is_swiglu { 2 } else { 0 },
                    cfg.b_kn_swz,
                    tma_cluster,
                );
            };
            if plain_parted_bs {
                body.push("@%p_bpart1 bra L_TMA_DBP1;".into());
                emit_tma_plane(&mut body, "%r_sbase", "%r_arow", "%r_bcol_loc", "%rd_tmap_b");
                body.push("bra L_TMA_DBP_DONE;".into());
                body.push("L_TMA_DBP1:".into());
                emit_tma_plane(&mut body, "%r_sbase", "%r_arow", "%r_bcol_loc", "%rd_tmap_b1");
                body.push("L_TMA_DBP_DONE:".into());
            } else {
                emit_tma_plane(&mut body, "%r_sbase", "%r_arow", "%r_bcol", "%rd_tmap_b");
            }
            if tma_direct_block_scales {
                let slot_bytes = (1 + sfb_chunks) * 512;
                let bulk_op = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes";
                let emit_sf_bulk = |body: &mut Vec<String>, tile_ptr: &str, smem_off: u32| {
                    body.push(format!("add.u64 %rd_ep_ptr, {tile_ptr}, %rd_ep_off;"));
                    body.push(format!("add.u32 %r_sf_dst, %r_sbase, {smem_off};"));
                    body.push(format!("{bulk_op} [%r_sf_dst], [%rd_ep_ptr], 512, [%r_bar];"));
                };
                for slot in 0..sf_slots {
                    let smem_slot = a_bytes + b_bytes + slot * slot_bytes;
                    if sf_slots == 1 {
                        body.push("min.u32 %r_sf_kt, %r_kidx, %r_sf_kmax;".into());
                    } else if slot == 0 {
                        body.push(format!("mul.lo.u32 %r_sf_kt, %r_kidx, {sf_slots};"));
                        body.push("min.u32 %r_sf_kt, %r_sf_kt, %r_sf_kmax;".into());
                    } else {
                        body.push(format!("mad.lo.u32 %r_sf_kt, %r_kidx, {sf_slots}, {slot};"));
                        body.push("min.u32 %r_sf_kt, %r_sf_kt, %r_sf_kmax;".into());
                    }
                    body.push("mul.wide.u32 %rd_ep_off, %r_sf_kt, 512;".into());
                    emit_sf_bulk(&mut body, "%rd_sfa_tile", smem_slot);
                    for ch in 0..sfb_chunks {
                        let b_tile = if ch == 0 { "%rd_sfb_tile" } else { "%rd_sfb_tile1" };
                        emit_sf_bulk(&mut body, b_tile, smem_slot + (1 + ch) * 512);
                    }
                }
            }
            if residual2 {
                body.push(format!("add.u32 %r_sbase1, %r_sbase, {half_stage};"));
                body.push("add.u32 %r_arow1, %r_arow, %r_M;".into());
                body.push("add.u32 %r_bcol1, %r_bcol, %r_N;".into());
                emit_tma_plane(&mut body, "%r_sbase1", "%r_arow1", "%r_bcol1", "%rd_tmap_b");
            }
        }
        if !staging.is_empty() {
            if has_tma_producer {
                body.push("L_TMA_ISSUED:".into());
                body.push("bar.warp.sync 0xffffffff;".into());
            }
            staging.emit_fetch(&mut body, "%r_kidx", ("%r_bcol", "%r_ldo"), "%r_sbase", "%r_lane");
        }

        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push("bra L_TMA_K;".into());
        emit_role_end(&mut body, "TMA", prod_rejoin);
    }

    // ============================================================================================
    // ROLE 2 (optional): Auxiliary Async Stager (warps 6..7, 64 threads) — copies gathered A, puts fetched rows in
    // their place, and stages 512 B `[32, 16]` block-scale panels for `tcgen05.cp`.
    // ============================================================================================
    if has_aux_stager {
        body.push("L_ROLE_AUX:".into());
        body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
        emit_role_rank(&mut body);
        body.push("sub.u32 %r_tid, %r_tid, 192;".into());
        body.push("shl.b32 %r_t16, %r_tid, 4;".into());
        body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars_off};"));
        body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_off};"));
        staging.emit_bars(&mut body, "%r_smem", raw_bars_off);
        if is_gmm {
            emit_role_gmm_common(&mut body, has_gather || a_copied || !staging.is_empty());
            if role_needs_bg("AUX") {
                emit_load_first(&mut body, bg);
            }
            if is_block_scaled_in {
                body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
            }
            if a_copied {
                emit_kbytes(&mut body);
            }
        } else {
            emit_role_dense_dims(&mut body, true, true);
        }
        staging.emit_setup(&mut body);
        if a_copied {
            body.push("ld.param.u64 %rd_a, [p_a];".into());
            body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        }
        if is_block_scaled_in {
            emit_load_sf_ptrs(&mut body);
        }
        if has_gather && (a_copied || is_block_scaled_in || !a_uses_tma) {
            emit_load_gather(&mut body);
        }
        hooks.loads_operands(&mut body);
        if a_copied {
            // Its pieces copied whole where the operand and its rows start 16 bytes apart.
            body.push(format!("add.u32 %r_gathered, %r_smem, {gathered_rows_off};"));
            body.push("cvt.u32.u64 %r_tmp, %rd_a;".into());
            body.push("or.b32 %r_tmp, %r_tmp, %r_kbytes;".into());
            body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
            body.push("setp.eq.u32 %p_a_whole, %r_tmp, 0;".into());
        }
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_par, 0;".into());
        emit_role_init(&mut body);
        emit_role_begin(&mut body, "AUX", prod_rejoin, true, false, is_block_scaled_in);
        if a_copied {
            emit_cache_gathered_rows(
                &mut body,
                (local_m, row_bytes),
                (AUX_STAGERS.0, aux_threads),
                ("%r_arow", "%r_gend"),
                ("%rd_gath", "%r_M_src"),
                ("%r_gathered", "%r_a_bytes"),
            );
        }

        emit_k_loop_begin(&mut body, "L_AUX_K");
        body.push("@%p_kdone bra L_AUX_NEXT;".into());

        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        if staging.is_empty() {
            body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
            body.push("xor.b32 %r_epar, %r_par, 1;".into());
            body.push("L_AUX_SPIN_E:".into());
            body.push(format!(
                "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
            ));
            body.push("@!%p_wait bra L_AUX_SPIN_E;".into());
            // Bridge prior async-tensor reads (`tcgen05.mma`/`tcgen05.cp`) before generic/cp.async refill.
            body.push("fence.proxy.async.shared::cta;".into());
        } else {
            staging.emit_await(&mut body, "%r_par", "%r_empty_bars", sync_scope);
        }

        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        if a_copied {
            body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));
            let stage_fn = if a_copied_b128 {
                emit_stage_cached_gathered_rows_b128
            } else {
                emit_stage_cached_gathered_rows
            };
            stage_fn(
                &mut body,
                GatheredStageSpec {
                    dtype: req.dtype,
                    tile_rows: local_m,
                    tile_k: plan.tile_k,
                    threads: aux_threads,
                    sbase: "%r_sbase",
                    gptr: "%rd_a",
                    k_bytes: "%r_kbytes",
                    k_off: "%r_koff",
                    rows: "%r_gathered",
                    valid_bytes: "%r_a_bytes",
                    aligned: "%p_a_whole",
                    tag: "WSA",
                },
            );
        }
        if !staging.is_empty() {
            let coords = Coords { step: "%r_kidx", b_col: "%r_bcol", half: "%r_ldo" };
            staging.emit_settle(&mut body, "%r_sbase", "%r_tid", Some(coords));
        }
        if is_block_scaled_in {
            let a_lim_reg = if is_gmm { "%r_gend" } else { "%r_M" };
            let gather_a = has_gather.then_some(("%rd_gath", "%r_M_src"));
            body.push(format!(
                "mul.lo.u32 %r_kblk, %r_kidx, {};",
                plan.tile_k / blk_size
            ));
            body.push(format!("add.u32 %r_sf_base, %r_sbase, {};", a_bytes + b_bytes));
            let emit_sf_plane = |body: &mut Vec<String>,
                                 (arow, alim): (&str, &str),
                                 gather: Option<(&str, &str)>,
                                 (dcol, blim): (&str, &str),
                                 (tag, lbl): (&str, &str)| {
                emit_stage_block_scale_slots(
                    body,
                    req.dtype,
                    (cfg.input_tiled_scales, cfg.input_tiled_scales || cfg.b_tiled_scales),
                    plan.tile_n,
                    local_n,
                    is_swiglu,
                    plan.tile_k,
                    blk_size,
                    sf_slots,
                    sfb_chunks,
                    arow,
                    alim,
                    gather,
                    dcol,
                    blim,
                    None,
                    fast_u32_scales,
                    tag,
                    lbl,
                );
            };
            let (sf_dcol, sf_blim) = if plain_parted_bs {
                ("%r_dcol_sf", "%r_part_n")
            } else {
                ("%r_dcol", "%r_N")
            };
            emit_sf_plane(&mut body, ("%r_arow", a_lim_reg), gather_a, (sf_dcol, sf_blim), ("ws", "L_WS_SF_SLOT"));
            if residual2 {
                body.push(format!(
                    "mul.lo.u32 %r_kblk, %r_kidx, {};",
                    plan.tile_k / blk_size
                ));
                body.push(format!(
                    "add.u32 %r_sf_base, %r_sbase, {};",
                    half_stage + a_bytes + b_bytes
                ));
                body.push("add.u32 %r_arow1, %r_arow, %r_M;".into());
                body.push("shl.b32 %r_m2, %r_M, 1;".into());
                body.push("add.u32 %r_dcol1, %r_dcol, %r_N;".into());
                body.push("shl.b32 %r_n2, %r_N, 1;".into());
                emit_sf_plane(&mut body, ("%r_arow1", "%r_m2"), None, ("%r_dcol1", "%r_n2"), ("ws1", "L_WS_SF_SLOT1"));
            }
        }
        // `staging.emit_settle` already issues `fence.proxy.async.shared::cta` after all staged
        // operand writes (and any prior `a_copied` stores); emit a trailing fence only when no
        // settle ran or block-scale writes followed it.
        let needs_tail_fence = staging.is_empty() || is_block_scaled_in;
        if aux_writes {
            if needs_tail_fence {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
            if a_copied {
                // Arrives when this thread's copies are there, so that it need not wait for them.
                body.push("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_bar];".into());
            }
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
        } else {
            if needs_tail_fence {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.warp.sync 0xffffffff;".into());
            body.push("@!%p_l0 bra L_AUX_ARR_DONE;".into());
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
            body.push("L_AUX_ARR_DONE:".into());
        }

        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push("bra L_AUX_K;".into());
        emit_role_end(&mut body, "AUX", prod_rejoin);
    }

    // ============================================================================================
    // ROLE 3: MMA + `tcgen05.cp` Issuer (warp 5, lane 0 only; 2-CTA peer forwards full -> leader)
    // ============================================================================================
    body.push("L_ROLE_MMA:".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    emit_role_rank(&mut body);
    if !plan.uses_clc {
        body.push(format!("@!%p_l0 bra {prod_rejoin};"));
        if direct_2cta_tma {
            body.push(format!("@!%p_leader bra {prod_rejoin};"));
        }
    }
    body.push(format!("ld.shared.u32 %r_tmem_base, [%r_smem + {taddr_off}];"));
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars_off};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_off};"));
    if cta_group == 2 && !direct_2cta_tma {
        body.push(format!("add.u32 %r_pfull_bars, %r_smem, {peer_full_bars_off};"));
    }
    body.push(format!("add.u32 %r_tfull_bars, %r_smem, {tmem_full_bars_off};"));
    body.push(format!("add.u32 %r_tempty_bars, %r_smem, {tmem_empty_bars_off};"));
    if is_gmm {
        emit_gmm_k_kt(&mut body);
        if prefix_off.is_none() {
            emit_gmm_off_g_mout(&mut body);
            emit_gmm_n_tn(&mut body);
        }
    } else {
        emit_role_dense_dims(&mut body, false, true);
    }
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    body.push("mov.u32 %r_tcnt, 0;".into());
    if sf_tmem_slots > 1 {
        body.push("mov.u32 %r_sf_step, 0;".into());
    }
    emit_role_init(&mut body);
    emit_role_begin(&mut body, "MMA", "L_MMA_DRAIN", false, false, false);
    if plan.uses_clc {
        body.push("@!%p_l0 bra L_MMA_NEXT;".into());
        if direct_2cta_tma {
            body.push("@!%p_leader bra L_MMA_NEXT;".into());
        }
    }

    if cta_group == 2 && !direct_2cta_tma {
        body.push("@!%p_leader bra L_MMA_PEER;".into());
    }

    if !has_step_scales {
        if plan.persistent || is_gmm {
            emit_tcgen05_wait_tmem_turn(&mut body, sync_scope, turns, turn_stride);
        } else if turns == 2 {
            body.push(format!(
                "mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"
            ));
        } else {
            body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
        }
    }
    body.push("mov.u32 %r_kidx, %r_kstart;".into());
    let arrivals = StageArrivals::new(plan, direct_2cta_tma, a_copied);
    if use_k96_triples {
        emit_sm103_k96_triple_loop(
            &mut body,
            arrivals,
            cta_group,
            if is_bw_mcast_a { "%rh_empty" } else { "%rh0" },
            plan.tile_m,
            plan.tile_n,
            stages,
            stage_stride,
            a_bytes,
            b_bytes,
            sf_tmem_off,
            sfb_chunks,
            swizzle_lbo_sbo(SwizzleMode::B128).1,
            desc_sf_template,
            residual2.then_some(half_stage),
        );
    }
    body.push("L_MMA_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kend;".into());
    body.push("@%p_kdone bra L_MMA_TILE_END;".into());

    if has_step_scales {
        emit_tcgen05_wait_tmem_turn(&mut body, sync_scope, turns, turn_stride);
    }

    arrivals.wait(&mut body, "", false);

    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));

    let (sf_base_reg, sf_base_off) = emit_sf_tmem_base(&mut body, sf_tmem_slots, sf_tmem_off, step_sf_cols);
    // Issue pipelined `tcgen05.cp` for every 512 B block-scale panel staged in SMEM.
    if is_block_scaled_in {
        let total_panels = sf_slots * (1 + sfb_chunks);
        emit_mma_copy_block_scales(&mut body, cta_group as u8, a_bytes + b_bytes, sf_base_reg, sf_base_off, total_panels, desc_sf_template, "L_MMA_CP");
        if residual2 {
            emit_mma_copy_block_scales(&mut body, cta_group as u8, half_stage + a_bytes + b_bytes, sf_base_reg, sf_base_off + sf_slots * sub_sf_cols, total_panels, desc_sf_template, "L_MMA_CP1");
        }
    }

    emit_tcgen05_k_subtiles(
        &mut body,
        Tcgen05KSubtiles {
            k_subtiles, idesc, is_block_scaled_tc, is_const_fp4, has_step_scales,
            subtiles_per_slot, scale_vec, sf_tmem_base_reg: sf_base_reg, sf_tmem_off: sf_base_off,
            sub_sf_cols, tiled: tc_tiled, tc_kind,
            k_loop_cmp: ("%r_kidx", "%r_kstart"),
            desc_a_template: if swapped_ab { desc_b_template } else { desc_a_template },
            desc_b_template: if swapped_ab { desc_a_template } else { desc_b_template },
            residual2_stage: residual2.then_some((half_stage, sf_slots * sub_sf_cols)),
        },
        |ks| {
            let a_off = if a_copied && !a_copied_b128 {
                ks * (k_sub_stride_bytes / 16) * 128
            } else {
                tma_atom_subtile_offset(local_m, atom_bytes, k_sub_stride_bytes, ks)
            };
            let b_off = a_bytes
                + if let Some(b_ab) = b_kn_atom_bytes {
                    ks * k_unit * b_ab
                } else {
                    tma_atom_subtile_offset(local_n, atom_bytes, k_sub_stride_bytes, ks)
                };
            if swapped_ab { (b_off, a_off) } else { (a_off, b_off) }
        },
    );
    emit_sf_tmem_step(&mut body, sf_tmem_slots);

    emit_tcgen05_commit_mask(
        &mut body,
        cta_group,
        "%r_empty_bars",
        "%r_boff",
        if is_bw_mcast_a { "%rh_empty" } else { "%rh0" },
    );

    if !has_step_scales {
        body.push("add.u32 %r_tmp, %r_kidx, 1;".into());
        body.push("setp.eq.u32 %p_last_k, %r_tmp, %r_kend;".into());
        body.push("@!%p_last_k bra L_MMA_K_NEXT;".into());
    }
    emit_mma_tfull_and_loop_tail(
        &mut body, cta_group, has_step_scales, turns, stages, "add.u32 %r_kidx, %r_kidx, 1;",
    );

    if arrivals.relay {
        emit_mma_peer_k_loop(
            &mut body,
            arrivals,
            stages,
            "mov.u32 %r_kidx, %r_kstart;",
            "setp.ge.u32 %p_kdone, %r_kidx, %r_kend;",
            "add.u32 %r_kidx, %r_kidx, 1;",
        );
    }

    emit_role_end(&mut body, "MMA", "L_MMA_DRAIN");

    body.push("L_MMA_DRAIN:".into());
    if plan.uses_clc {
        body.push(format!("@!%p_l0 bra {prod_rejoin};"));
    }
    if cta_group == 2 {
        body.push(format!("@!%p_leader bra {prod_rejoin};"));
    }
    body.push(format!("setp.gt.u32 %p_wait_t, %r_tcnt, {turns};"));
    body.push(format!("sub.u32 %r_di, %r_tcnt, {turns};"));
    body.push("selp.u32 %r_di, %r_di, 0, %p_wait_t;".into());
    body.push("L_MMA_DRAIN_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_di, %r_tcnt;".into());
    body.push(format!("@%p_kdone bra {prod_rejoin};"));
    if turns == 2 {
        body.push("and.b32 %r_tmp, %r_di, 1;".into());
        body.push("shr.u32 %r_epar, %r_di, 1;".into());
        body.push("and.b32 %r_epar, %r_epar, 1;".into());
    } else {
        body.push("mov.u32 %r_tmp, 0;".into());
        body.push("and.b32 %r_epar, %r_di, 1;".into());
    }
    body.push("shl.b32 %r_tmp, %r_tmp, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_tmp;".into());
    body.push("L_MMA_DRAIN_SPIN:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push("@!%p_wait bra L_MMA_DRAIN_SPIN;".into());
    body.push("add.u32 %r_di, %r_di, 1;".into());
    body.push("bra L_MMA_DRAIN_LOOP;".into());

    // ============================================================================================
    // ROLE 4: Epilogue Consumer (warps 0..3, threads 0..127; preserves `%r_tid` TMEM row map!)
    // ============================================================================================
    body.push("L_ROLE_EPILOGUE:".into());
    if use_setmaxnreg {
        body.push(format!("setmaxnreg.inc.sync.aligned.u32 {ep_inc_regs};"));
    }
    emit_role_rank(&mut body);
    body.push(format!("ld.shared.u32 %r_tmem_base, [%r_smem + {taddr_off}];"));
    if is_gmm {
        if prefix_off.is_none() {
            emit_gmm_off_g_mout(&mut body);
        }
        emit_gmm_n_tn(&mut body);
        if plain_parted_bs {
            body.push("shr.u32 %r_part_n, %r_N, 1;".into());
        }
        if role_needs_bg("EP") {
            emit_load_first(&mut body, bg);
        }
        if has_step_scales {
            emit_gmm_k_kt(&mut body);
            body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
            emit_step_scale_row(&mut body, tiled_steps);
        }
    } else {
        emit_role_dense_dims(&mut body, has_step_scales, has_step_scales);
    }
    let emit_load_epilogue_ptrs = |body: &mut Vec<String>, include_tma_out: bool| {
        if include_tma_out && cfg.tma_ep.is_some() {
            body.push("mov.u64 %rd_tmap_out, tmap_out;".into());
            body.push("cvta.param.u64 %rd_tmap_out, %rd_tmap_out;".into());
        } else {
            let out_param = if cfg.legacy_params { "out_ptr" } else { "p_out" };
            body.push(format!("ld.param.u64 %rd_out, [{out_param}];"));
            body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
        }
        if req.epilogue.has_residual() {
            body.push("ld.param.u64 %rd_res, [p_residual];".into());
            body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
        }
        if req.accumulate {
            body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
            body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
        }
        if is_gmm {
            emit_load_scatter(body, call.scatter);
        }
        hooks.loads_epilogue(body);
    };
    if has_step_scales {
        emit_load_sf_ptrs(&mut body);
        if has_gather {
            emit_load_gather(&mut body);
        }
    }
    if req.epilogue.has_bias() {
        let bias_reg = if is_gmm { "%rd_bias_all" } else { "%rd_bias" };
        body.push(format!("ld.param.u64 {bias_reg}, [p_bias];"));
        body.push(format!("cvta.to.global.u64 {bias_reg}, {bias_reg};"));
    }
    emit_load_epilogue_scales(&mut body, cfg.epilogue_scales, is_gmm);
    emit_load_epilogue_ptrs(&mut body, true);
    if req.output_dtype.is_block_quant() {
        body.push("ld.param.u64 %rd_os, [p_out_scales];".into());
        body.push("cvta.to.global.u64 %rd_os, %rd_os;".into());
    }
    if !is_gmm
        && matches!(req.output_dtype, GemmOutputDType::NvFp4)
        && !cfg.epilogue_scales.has_out_tensor_scale_buf
    {
        body.push("ld.param.f32 %f_otscale, [p_out_tscale];".into());
    }
    if swapped_ab {
        body.push("mov.u32 %r_lrow, %r_tid;".into());
        body.push("setp.eq.u32 %p_row_base, %r_tid, %r_tid;".into());
    } else if layout_b {
        body.push("and.b32 %r_lrow, %r_tid, 63;".into());
        body.push("setp.eq.u32 %p_row_base, %r_tid, %r_tid;".into());
    } else {
        emit_tcgen05_local_row_map(
            &mut body, local_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_base", "%r_tmp",
        );
    }
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    if cfg.tma_ep.is_some() {
        body.push("mov.u32 %r_ep_buf, 0;".into());
    }
    let ep_done_lbl = if cfg.tma_ep.is_some() { "L_EP_DRAIN" } else { "L_REJOIN" };
    emit_role_init(&mut body);
    // The epilogue reads each group's step scales of its matrix (`StepScales1x128`), so it sets their pointer.
    emit_role_begin(&mut body, "EP", ep_done_lbl, true, true, has_step_scales);
    if swapped_ab {
        body.push(format!("mul.lo.u32 %r_ep_rb, %r_mt, {};", plan.tile_m));
    } else if layout_b {
        body.push("shr.u32 %r_tmp, %r_warp, 1;".into());
        body.push(format!("mad.lo.u32 %r_dcol, %r_tmp, {}, %r_dcol;", out_tile_n / 2));
    }

    let a_lim_reg = if is_gmm { "%r_gend" } else { "%r_M" };
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push(format!("setp.lt.u32 %p_m_ok, %r_grow, {a_lim_reg};"));
    body.push("and.pred %p_row_ok, %p_row_base, %p_m_ok;".into());
    emit_scattered_row(&mut body, call.scatter, "%r_grow", Some("%p_row_ok"), element.stored);

    let emit_ep_tmem_release = |body: &mut Vec<String>, done_lbl: &str| {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.warp.sync 0xffffffff;".into());
        body.push(format!("@!%p_l0 bra {done_lbl};"));
        body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
        body.push("add.u32 %r_bar, %r_smem, %r_tmp;".into());
        body.push(format!("add.u32 %r_bar, %r_bar, {tmem_empty_bars_off};"));
        if cta_group == 2 {
            body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
            body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
            body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
        } else {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
        }
        body.push(format!("{done_lbl}:"));
    };

    let ep_out_ptr = if cfg.ordered_planes {
        body.push("mul.wide.u32 %rd_ep_off, %r_M, %r_ldo;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_sp;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_plane_out, %rd_out, %rd_ep_off;".into());
        "%rd_plane_out"
    } else {
        "%rd_out"
    };
    let ep_reduce = cfg.dense_split_k && !cfg.ordered_planes;
    if cfg.ordered_planes {
        // Empty split on ordered partial planes (`S > k_tiles` or dynamic `K`): directly store
        // exact `0.0` into plane `%r_sp` without waiting on TMEM, so scratch requires no memset.
        body.push("@!%p_kempty bra L_EP_NONEMPTY;".into());
        if swapped_ab {
            body.push("add.u32 %r_gcol, %r_bcol, %r_tid;".into());
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
            body.push("@!%p_col_ok bra L_EP_NEXT;".into());
            body.push("mov.u32 %r_lr, 0;".into());
            body.push("L_SW_OZ:".into());
            body.push(format!("setp.ge.u32 %p_v, %r_lr, {};", plan.tile_m));
            body.push("@%p_v bra L_EP_NEXT;".into());
            body.push("add.u32 %r_c1, %r_ep_rb, %r_lr;".into());
            body.push("setp.lt.u32 %p_store, %r_c1, %r_M;".into());
            body.push("@!%p_store bra L_EP_NEXT;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_c1, %r_ldo;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push(format!("add.u64 %rd_ep_ptr, {ep_out_ptr}, %rd_ep_off;"));
            body.push("st.global.f32 [%rd_ep_ptr], 0f00000000;".into());
            body.push("add.u32 %r_lr, %r_lr, 1;".into());
            body.push("bra L_SW_OZ;".into());
        } else {
            body.push("@!%p_row_ok bra L_EP_NEXT;".into());
            let ep_tile_n = if layout_b { plan.tile_n / 2 } else { plan.tile_n };
            let z_chunk = derive_drain_chunk_cols_capped(ep_tile_n, 16);
            let z_regs: Vec<String> = (0..z_chunk).map(|c| format!("%f{c}")).collect();
            for r in &z_regs {
                body.push(format!("mov.f32 {r}, 0f00000000;"));
            }
            let z_chunks = ep_tile_n / z_chunk;
            for ch in 0..z_chunks {
                body.push(format!("add.u32 %r_gcol, %r_dcol, {};", ch * z_chunk));
                emit_coalesced_row_stores(
                    &mut body,
                    &z_regs,
                    req.output_dtype,
                    false,
                    false,
                    ep_out_ptr,
                    element.stored,
                    "%r_gcol",
                    "%r_ldo",
                    &format!("OZ_{ch}"),
                );
            }
            body.push("bra L_EP_NEXT;".into());
        }
        body.push("L_EP_NONEMPTY:".into());
    }

    let max_dbuf_chunk = if use_setmaxnreg && ep_inc_regs >= 232 { 64u32 } else { 32u32 };
    let emit_ep = |body: &mut Vec<String>, from_step_acc: bool| -> u32 {
        if swapped_ab {
            emit_blackwell_swapped_ab_epilogue(
                body,
                req,
                cfg.epilogue_scales,
                plan,
                ep_reduce,
                ep_out_ptr,
                cfg.tma_ep,
                base_smem_off,
                |b| emit_ep_tmem_release(b, "L_EP_REL_DONE"),
            );
            return 0;
        }
        emit_ws_tcgen05_epilogue(
            body,
            cfg.target_sm,
            req,
            cfg.epilogue_scales,
            cfg.round_pre_act,
            plan,
            cta_group,
            local_m,
            local_n,
            ep_reduce,
            ep_out_ptr,
            from_step_acc,
            if from_step_acc { None } else { cfg.tma_ep },
            smem_ep,
            a_lim_reg,
            call.scatter,
            hooked.as_ref(),
            element,
            max_dbuf_chunk,
            |b| {
                if !from_step_acc {
                    emit_ep_tmem_release(b, "L_EP_REL_DONE");
                }
            },
        )
    };
    let emit_ep_wait_tmem = |body: &mut Vec<String>| {
        body.push("shl.b32 %r_boff, %r_turn, 3;".into());
        body.push("add.u32 %r_bar, %r_smem, %r_boff;".into());
        body.push(format!("add.u32 %r_bar, %r_bar, {tmem_full_bars_off};"));
        body.push("L_EP_SPIN_TF:".into());
        body.push(format!(
            "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_tpar;"
        ));
        body.push("@!%p_wait bra L_EP_SPIN_TF;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        if turns == 2 {
            body.push(format!(
                "mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"
            ));
        } else {
            body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
        }
        body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
        body.push("add.u32 %r_wbase, %r_tmem_cur, %r_wbase;".into());
    };
    if has_step_scales {
        for c in 0..plan.tile_n {
            body.push(format!("mov.f32 %f_acc{c}, 0f00000000;"));
        }
        emit_k_loop_begin(&mut body, "L_EP_SS_K");
        body.push("@%p_kdone bra L_EP_SS_DONE;".into());
        emit_ep_wait_tmem(&mut body);

        body.push("mov.f32 %f_rs, 0f00000000;".into());
        body.push("@!%p_row_ok bra L_SS_RS_DONE;".into());
        // A grouped product's row scale is its A row's: a gathered row's its source row's, of `M_src`; one past the
        // source's (a table's -1 or `M_src`, whose A the copies zero) none.
        let scale_row = if has_gather {
            body.push("mul.wide.u32 %rd_ep_off, %r_grow, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
            body.push("ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
            body.push("setp.lt.u32 %p_m_ok, %r_src_row, %r_M_src;".into());
            body.push("@!%p_m_ok bra L_SS_RS_DONE;".into());
            "%r_src_row"
        } else {
            "%r_grow"
        };
        let scale_rows = if is_gmm { "%r_M_src" } else { "%r_M" };
        body.push(format!("mul.wide.u32 %rd_ep_off, %r_kidx, {scale_rows};"));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {scale_row};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_rs, [%rd_ep_ptr];".into());
        body.push("L_SS_RS_DONE:".into());

        let col_chunks_32 = plan.tile_n / 32;
        let rem_after_32 = plan.tile_n % 32;
        let has_tail_16 = rem_after_32 >= 16;
        let has_tail_8 = (rem_after_32 % 16) == 8;
        let b_seg = local_n / 2;
        // When `tiled_steps` (128×128 blockwise B scales) and `!is_swiglu` with `128 % tile_n == 0`,
        // every column in `[dcol .. dcol + tile_n)` shares ONE scalar B-scale `sfb[kidx, dcol >> 7]`:
        // hoist that single load and fuse `rs * cs` once per K-step (128× fewer global loads, 2× fewer FP32 ops).
        let hoist_tiled_b_scale = tiled_steps && !is_swiglu && 128u32.is_multiple_of(plan.tile_n);
        if hoist_tiled_b_scale {
            body.push("mov.f32 %f_cs, 0f00000000;".into());
            body.push("setp.lt.u32 %p_col_ok, %r_dcol, %r_N;".into());
            body.push("@!%p_col_ok bra L_SS_HOIST_CS_DONE;".into());
            let col = emit_step_scale_column(&mut body, "%r_dcol", true);
            body.push(format!("mul.wide.u32 %rd_ep_off, %r_kidx, {};", step_scale_row(true)));
            body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col};"));
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
            body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
            body.push("L_SS_HOIST_CS_DONE:".into());
            body.push("mul.f32 %f_rs, %f_rs, %f_cs;".into());
        }
        let emit_ss_span = |body: &mut Vec<String>, off: u32, w: u32, is_last: bool, tag: &str| {
            let regs: Vec<String> = (0..w).map(|i| format!("%f{i}")).collect();
            let refs: Vec<&str> = regs.iter().map(String::as_str).collect();
            body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
            cute::emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_tcol");
            cute::emit_tcgen05_wait_ld(body);
            if is_last {
                emit_ep_tmem_release(body, "L_EP_REL_DONE");
            }
            if hoist_tiled_b_scale {
                for c in 0..w {
                    let col_off = off + c;
                    body.push(format!("fma.rn.f32 %f_acc{col_off}, %f{c}, %f_rs, %f_acc{col_off};"));
                }
            } else {
                for c in 0..w {
                    let col_off = off + c;
                    if is_swiglu {
                        let in_seg = col_off % b_seg;
                        let is_up = (col_off / b_seg) % 2 == 1;
                        let pair_idx = col_off / local_n;
                        let out_c = pair_idx * b_seg + in_seg;
                        body.push(format!("add.u32 %r_gcol, %r_dcol, {out_c};"));
                        if is_up {
                            body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                        }
                    } else {
                        body.push(format!("add.u32 %r_gcol, %r_dcol, {col_off};"));
                    }
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                    body.push("mov.f32 %f_cs, 0f00000000;".into());
                    body.push(format!("@!%p_col_ok bra L_SS_{tag}_{c};"));
                    let col = emit_step_scale_column(body, "%r_gcol", tiled_steps);
                    body.push(format!("mul.wide.u32 %rd_ep_off, %r_kidx, {};", step_scale_row(tiled_steps)));
                    body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col};"));
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                    body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
                    body.push(format!("L_SS_{tag}_{c}:"));
                    body.push(format!("mul.f32 %f_ep_tmp, %f{c}, %f_rs;"));
                    body.push(format!(
                        "fma.rn.f32 %f_acc{col_off}, %f_ep_tmp, %f_cs, %f_acc{col_off};"
                    ));
                }
            }
        };
        for cc in 0..col_chunks_32 {
            let is_last = cc + 1 == col_chunks_32 && !has_tail_16 && !has_tail_8;
            emit_ss_span(&mut body, cc * 32, 32, is_last, &format!("C{cc}"));
        }
        let mut tail_off = col_chunks_32 * 32;
        if has_tail_16 {
            emit_ss_span(&mut body, tail_off, 16, !has_tail_8, "T16");
            tail_off += 16;
        }
        if has_tail_8 {
            emit_ss_span(&mut body, tail_off, 8, true, "T8");
        }
        emit_next_turn(&mut body, turns);
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push("bra L_EP_SS_K;".into());
        body.push("L_EP_SS_DONE:".into());

        drain_regs = drain_regs.max(emit_ep(&mut body, true));
    } else {
        emit_ep_wait_tmem(&mut body);
        drain_regs = drain_regs.max(emit_ep(&mut body, false));
        emit_next_turn(&mut body, turns);
    }
    emit_role_end(&mut body, "EP", ep_done_lbl);
    if cfg.tma_ep.is_some() {
        body.push("L_EP_DRAIN:".into());
        emit_elected_tma_issue(&mut body, "%p_ep_ok", "L_BTMA_DR", false, |body| {
            body.push("cp.async.bulk.wait_group.read 0;".into());
        });
        body.push("barrier.sync 1, 128;".into());
        body.push("bra L_REJOIN;".into());
    }

    // ============================================================================================
    // REJOIN, DEALLOC, & OPTIONAL UNROUTED TAIL ZERO-FILL
    // ============================================================================================
    emit_ring_rejoin_dealloc(&mut body, cta_group == 2, use_setmaxnreg, cta_mod, plan.tmem_columns, taddr_off);

    body.push("L_EXIT:".into());
    if is_gmm {
        // Reload grouped dims and epilogue pointers in `L_EXIT` so no role carries tail-fill
        // uniform registers across `L_REJOIN`.
        emit_gmm_off_g_mout(&mut body);
        body.push("ld.param.u32 %r_N, [p_n];".into());
        emit_gated_rows(&mut body, is_swiglu, cfg.b_parts);
        body.push("mov.u32 %r_cx, %ctaid.x;".into());
        emit_load_epilogue_ptrs(&mut body, false);
        body.push("mov.u32 %r_tid, %tid.x;".into());
        let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
        let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
        let tail_threads = if use_setmaxnreg { 128 } else { plan.threads_per_block };
        emit_gmm_unrouted_tail_fill(
            &mut body,
            req,
            plan.active_ctas,
            0,
            tail_threads,
            res_ptr,
            acc_in_ptr,
            hooked.as_ref(),
            call.scatter,
        );
    }
    if req.uses_pdl {
        body.push(if use_setmaxnreg { "barrier.sync 0;" } else { "bar.sync 0;" }.into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
    if use_setmaxnreg {
        body.push("L_REJOIN_PROD:".into());
        emit_ring_rejoin(&mut body, cta_group == 2, true);
        if req.uses_pdl {
            body.push("barrier.sync 0;".into());
            body.push("griddepcontrol.launch_dependents;".into());
        }
        body.push("ret;".into());
    }

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_l0", "%p_leader", "%p_role", "%p_tdone", "%p_kdone",
                "%p_kempty", "%p_gdone", "%p_empty", "%p_wait_e", "%p_wait_t", "%p_wait",
                "%p_acc", "%p_last_k", "%p_wrap", "%p_row_base", "%p_row_ok", "%p_m_ok",
                "%p_col_ok", "%p_store", "%p_ps0", "%p_sig_zero", "%p_qpos", "%p_qfin", "%p_qgt8",
                "%p_qinv", "%p_sfb_ok", "%p_kb_ok", "%p_v", "%p_r_in", "%p_k_in", "%p_clc_ok",
                "%p_a_whole", "%p_ep_ok", "%p_ep_ok0", "%p_ep_ok1", "%p_ep_ok2", "%p_ep_ok3",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0", "%rh0", "%rh_amcast", "%rh_empty"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_idesc", "%r_tmem_cur", "%r_tmem_sfa", "%r_tmem_sfb", "%r_sfa0", "%r_sfb0",
                "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3", "%r_pk4", "%r_pk5", "%r_pk6", "%r_pk7",
                "%r_pk8", "%r_pk9", "%r_pk10", "%r_pk11", "%r_pk12", "%r_pk13", "%r_pk14", "%r_pk15",
                "%b_qsi", "%b_qso", "%b_qf16x2", "%b_qpair",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_N", "%r_K", "%r_G", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes",
                "%r_tm", "%r_tn", "%r_kt", "%r_total_tiles", "%r_total_work", "%r_work_idx",
                "%r_sp", "%r_kper", "%r_krem", "%r_kstart", "%r_kend", "%r_g", "%r_gtile_base",
                "%r_gtile_end", "%r_my_tile", "%r_gstart", "%r_gend", "%r_glen", "%r_gtm",
                "%r_gtiles", "%r_ltile", "%r_tid", "%r_t16", "%r_warp", "%r_lane", "%r_cx",
                "%r_cy", "%r_rank", "%r_peer", "%r_lrank", "%r_npeer", "%r_arow_m", "%r_abase_m",
                "%r_mask", "%r_smem", "%r_full_bars",
                "%r_empty_bars", "%r_pfull_bars", "%r_tfull_bars", "%r_tempty_bars", "%r_taddr",
                "%r_clc_full", "%r_clc_empty", "%r_clc_arm", "%r_clc_buf", "%r_cpar", "%r_ccnt",
                "%r_tmem_base", "%r_tile_idx", "%r_gstep", "%r_stage", "%r_astage",
                "%r_par", "%r_epar", "%r_turn", "%r_tpar", "%r_tcnt", "%r_di", "%r_mt", "%r_nt",
                "%r_arow", "%r_dcol", "%r_bcol", "%r_bcol_u", "%r_kidx", "%r_koff", "%r_off",
                "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_src_row", "%r_sbase", "%r_bbase",
                "%r_boff", "%r_bar", "%r_kcoord", "%r_kcoord_b", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_lrow", "%r_grow",
                "%r_wbase", "%r_tcol", "%r_gcol", "%r_c1", "%r_cvt", "%r_tmp", "%r_kblks",
                "%r_kblk", "%r_sb_acc", "%r_sb_k", "%r_sb_u", "%r_sf_base", "%r_sf_wbit",
                "%r_sf_r16", "%r_sf_q", "%r_sf_row", "%r_sf_col", "%r_sf_dst", "%r_sf_slot",
                "%r_sf_ch", "%r_ch", "%r_ch_off", "%r_ps0", "%r_ps1",
                "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6", "%r_qpeak", "%r_qabs", "%r_qbi",
                "%r_qtmp", "%r_qib", "%r_qst", "%r_qblk", "%r_qnblks", "%r_st0", "%r_st1",
                "%r_st2", "%r_gathered", "%r_a_bytes", "%r_red_al",
                "%r_pfx_base", "%r_bs_i", "%r_bs_lo", "%r_bs_hi", "%r_bs_mid",
                "%r_ep_buf", "%r_ep_src", "%r_ep_gv", "%r_ep_rb", "%r_ep_s", "%r_ep_r", "%r_ep_al",
                "%r_ep_s0", "%r_ep_s1", "%r_ep_s2", "%r_ep_s3",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_tmap_w", "%rd_tmap_out", "%rd_a", "%rd_b", "%rd_w", "%rd_wg",
                // B's second part (`b_parts`): its map, its address, a group's matrix of it.
                "%rd_tmap_b1", "%rd_tmap_w1", "%rd_b1", "%rd_w1", "%rd_wg1",
                "%rd_w_stride", "%rd_off", "%rd_gath", "%rd_sfa", "%rd_sfb", "%rd_sfb_all",
                "%rd_bias", "%rd_bias_all", "%rd_res", "%rd_acc_in", "%rd_b_col_s",
                "%rd_b_col_all", "%rd_out", "%rd_plane_out", "%rd_os", "%rd_smem", "%rd_pbar", "%rd_ep_off",
                "%rd_ep_ptr", "%rd_ep_ptr0", "%rd_ep_ptr1", "%rd_ep_ptr2", "%rd_ep_ptr3",
                "%rd_acc_ptr0", "%rd_acc_ptr1", "%rd_acc_ptr2", "%rd_acc_ptr3", "%rd_red_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", drain_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_otscale",
                "%f_qinv", "%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc", "%f_qodd", "%f_qdec",
                "%f_qden", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig", "%f_rs", "%f_cs",
            ],
        ),
    ];
    if plan.uses_clc {
        reg_decls.push(PtxRegDecl::named(PtxType::B128, &["%q_clc"]));
    }
    let mut reg_decls = staging.with_registers(reg_decls);
    extend_bank_group_registers(&mut reg_decls, bg);
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }
    if has_step_scales {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_acc", plan.tile_n));
        reg_decls.push(step_scale_registers());
    }
    if cfg.k_parted {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_kp1"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_kt_half", "%r_kidx_loc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_tmap_a1"]));
    }
    if plain_parted_bs {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_bpart1"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_part_n", "%r_dcol_sf", "%r_bcol_loc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_sfb0", "%rd_sfb1", "%rd_sfb1_all"]));
    }
    if tma_direct_block_scales {
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_sf_ktiles", "%r_sf_mmax", "%r_sf_nmax", "%r_sf_kmax", "%r_sf_kt"],
        ));
        reg_decls.push(PtxRegDecl::named(
            PtxType::U64,
            &["%rd_sfa_tile", "%rd_sfb_tile", "%rd_sfb_tile1"],
        ));
    }
    if sf_tmem_slots > 1 {
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_sf_step", "%r_tmem_sf"]));
    }
    if residual2 {
        reg_decls.push(PtxRegDecl::named(
            PtxType::B32,
            &["%r_tmem_sfa1", "%r_tmem_sfb1"],
        ));
        reg_decls.push(PtxRegDecl::named(
            PtxType::U32,
            &["%r_sbase1", "%r_arow1", "%r_bcol1", "%r_dcol1", "%r_m2", "%r_n2"],
        ));
        reg_decls.push(PtxRegDecl::named(PtxType::B64, &["%rd_da1", "%rd_db1"]));
    }
    finish_ws_tcgen05_kernel(kernel_name, params, plan, reg_decls, body, a_gather4, min_ctas_per_sm)
}

fn emit_tma_expect_tx_or_pair_map(body: &mut Vec<String>, direct_2cta_tma: bool, tx_bytes: u32) {
    if direct_2cta_tma {
        body.push(format!(
            "@%p_leader mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], {};",
            tx_bytes * 2
        ));
        body.push("@!%p_leader mapa.shared::cluster.u32 %r_bar, %r_bar, %r_lrank;".into());
    } else {
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], {tx_bytes};"
        ));
    }
}

fn finish_ws_tcgen05_kernel(
    name: String,
    params: Vec<PtxParam>,
    plan: GemmLaunchPlan,
    mut reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
    has_gather4: bool,
    min_ctas_per_sm: u32,
) -> PtxKernel {
    if has_gather4 {
        reg_decls.extend(gather4_registers());
    }
    PtxKernel {
        name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(min_ctas_per_sm.max(1)),
            reqnctapercluster: (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
    }
}

fn dense_ws_config(
    spec: Stage4GemmSpec,
    b_kn_swz: Option<SwizzleMode>,
    dense_split_k: bool,
    ordered_planes: bool,
    legacy_params: bool,
    tma_ep: Option<BlackwellTmaEpilogue>,
    residual_slices: u8,
) -> WsTcgen05Config {
    WsTcgen05Config {
        target_sm: spec.target_sm,
        req: spec.req,
        epilogue_scales: spec.epilogue_scales,
        input_tiled_scales: spec.input_tiled_scales,
        b_tiled_scales: false,
        round_pre_act: spec.round_pre_act,
        b_kn: spec.b_kn,
        b_parts: spec.b_parts,
        k_parted: false,
        b_kn_swz,
        is_gmm: false,
        dense_split_k,
        ordered_planes,
        legacy_params,
        tma_ep,
        residual_slices,
    }
}

/// Mode A (`WarpSpecializedTcgen05`) entry for dense Stage 4 Blackwell `tcgen05` GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_ws_tcgen05_dense_kernel(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    dense_split_k: bool,
    ordered_planes: bool,
    legacy_params: bool,
    tma_ep: Option<BlackwellTmaEpilogue>,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    build_ws_tcgen05_kernel(
        dense_ws_config(spec, b_kn_swz, dense_split_k, ordered_planes, legacy_params, tma_ep, 1),
        plan,
        kernel_name,
        params,
        GroupedCall { hooks, ..GroupedCall::default() },
    )
}

/// Mode A (`WarpSpecializedTcgen05`) entry for single-kernel fused 2-slice residual NVFP4
/// (`A0@B0 + A0@B1 + A1@B0` sharing one TMEM FP32 accumulator on `sm_100a` K=64 and `sm_103a` K=96).
pub(crate) fn build_ws_tcgen05_dense_residual2_kernel(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    tma_ep: Option<BlackwellTmaEpilogue>,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    build_ws_tcgen05_kernel(
        dense_ws_config(spec, None, false, false, false, tma_ep, 2),
        plan,
        kernel_name,
        params,
        GroupedCall { hooks, ..GroupedCall::default() },
    )
}

/// Parameters for the K-subtile `tcgen05.mma` issue sequence shared by Dense/GroupedGmm and GroupedTgmm.
struct Tcgen05KSubtiles<'a> {
    k_subtiles: u32,
    idesc: u32,
    is_block_scaled_tc: bool,
    is_const_fp4: bool,
    has_step_scales: bool,
    subtiles_per_slot: u32,
    scale_vec: u32,
    sf_tmem_base_reg: &'a str,
    sf_tmem_off: u32,
    sub_sf_cols: u32,
    tiled: TiledMma,
    tc_kind: Tcgen05Kind,
    k_loop_cmp: (&'a str, &'a str),
    desc_a_template: u64,
    desc_b_template: u64,
    residual2_stage: Option<(u32, u32)>,
}

fn emit_tcgen05_k_subtiles(
    body: &mut Vec<String>,
    cfg: Tcgen05KSubtiles<'_>,
    mut ab_offsets: impl FnMut(u32) -> (u32, u32),
) {
    let Tcgen05KSubtiles {
        k_subtiles, idesc, is_block_scaled_tc, is_const_fp4, has_step_scales,
        subtiles_per_slot, scale_vec, sf_tmem_base_reg, sf_tmem_off, sub_sf_cols, tiled, tc_kind,
        k_loop_cmp, desc_a_template, desc_b_template, residual2_stage,
    } = cfg;
    let constant_idesc = !is_block_scaled_tc || is_const_fp4;
    if constant_idesc {
        body.push(format!("mov.u32 %r_idesc, {idesc};"));
    }
    let emit_mma = |body: &mut Vec<String>, a: &str, b: &str, scales: Option<(&str, &str)>| {
        cute::emit_tcgen05_mma(
            body,
            tiled,
            Tcgen05Operands {
                pred: None,
                d_tmem: "%r_tmem_cur",
                a: Tcgen05A::SmemDesc(a),
                b_desc: b,
                idesc_reg: "%r_idesc",
                acc_pred: "%p_acc",
                scale_tmem: scales,
                kind: tc_kind,
                collector: None,
            },
        );
    };
    let offsets: Vec<(u32, u32)> = (0..k_subtiles).map(&mut ab_offsets).collect();
    crate::codegen::ir::emit_smem_desc_steps(
        body,
        "%r_sbase",
        None,
        (desc_a_template, desc_b_template),
        &offsets,
        |body, ks, da, db| {
            if !constant_idesc {
                let sf_id = ((ks % subtiles_per_slot) * scale_vec) & 0x3;
                let ks_idesc = idesc | (sf_id << 29) | (sf_id << 4);
                body.push(format!("mov.u32 %r_idesc, {ks_idesc};"));
            }
            if ks == 0 {
                if has_step_scales {
                    body.push(format!("setp.ne.u32 %p_acc, {}, {};", k_loop_cmp.0, k_loop_cmp.0));
                } else {
                    body.push(format!("setp.ne.u32 %p_acc, {}, {};", k_loop_cmp.0, k_loop_cmp.1));
                }
            } else if ks == 1 && residual2_stage.is_none() {
                body.push(format!("setp.eq.u32 %p_acc, {}, {};", k_loop_cmp.0, k_loop_cmp.0));
            }
            if is_block_scaled_tc {
                let slot = if is_const_fp4 { 0 } else { ks / subtiles_per_slot };
                let sfa_off = sf_tmem_off + slot * sub_sf_cols;
                let sfb_off = sfa_off + 4;
                body.push(format!("add.u32 %r_tmem_sfa, {sf_tmem_base_reg}, {sfa_off};"));
                body.push(format!("add.u32 %r_tmem_sfb, {sf_tmem_base_reg}, {sfb_off};"));
                emit_mma(body, da, db, Some(("%r_tmem_sfa", "%r_tmem_sfb")));
                if let Some((half_stage, slice_sf_cols)) = residual2_stage {
                    let plane_delta = u64::from(half_stage >> 4);
                    if ks == 0 {
                        body.push(format!("setp.eq.u32 %p_acc, {}, {};", k_loop_cmp.0, k_loop_cmp.0));
                    }
                    body.push(format!("add.u64 %rd_db1, {db}, {plane_delta};"));
                    body.push(format!("add.u32 %r_tmem_sfb1, %r_tmem_sfb, {slice_sf_cols};"));
                    emit_mma(body, da, "%rd_db1", Some(("%r_tmem_sfa", "%r_tmem_sfb1")));
                    body.push(format!("add.u64 %rd_da1, {da}, {plane_delta};"));
                    body.push(format!("add.u32 %r_tmem_sfa1, %r_tmem_sfa, {slice_sf_cols};"));
                    emit_mma(body, "%rd_da1", db, Some(("%r_tmem_sfa1", "%r_tmem_sfb")));
                }
            } else {
                emit_mma(body, da, db, None);
            }
        },
    );
}

/// Mode A (`WarpSpecializedTcgen05`) entry for MoE ragged Stage 4 Blackwell `tcgen05` `grouped_gmm`.
pub(crate) fn build_ws_tcgen05_gmm_kernel(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> PtxKernel {
    build_ws_tcgen05_kernel(
        WsTcgen05Config {
            target_sm: spec.target_sm,
            req: spec.req,
            epilogue_scales: spec.epilogue_scales,
            input_tiled_scales: spec.input_tiled_scales,
            b_tiled_scales: call.b_tiled_scales,
            round_pre_act: spec.round_pre_act,
            b_kn: spec.b_kn,
            b_parts: spec.b_parts,
            k_parted: call.k_parted,
            b_kn_swz,
            is_gmm: true,
            dense_split_k: false,
            ordered_planes: false,
            legacy_params: false,
            tma_ep: None,
            residual_slices: 1,
        },
        plan,
        kernel_name,
        params,
        call,
    )
}

/// Whether a Blackwell `tcgen05` 2-CTA `GroupedTgmm` launch uses direct paired TMA
/// (`TmaLoadCluster::Paired2Cta`) into the leader's `full_bars` on every full interior stage
/// with zero per-step peer `pfull_bars` relay in `L_ROLE_MMA`. Shared between
/// `build_ws_tcgen05_tgmm_kernel` and CM02 `cost.rs`.
pub(crate) fn blackwell_tgmm_direct_2cta_tma(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    loads: TgmmLoads,
) -> bool {
    if !plan.uses_cta_group_2 || !loads.tma() {
        return false;
    }
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    if is_block_scaled_in {
        return false;
    }
    match loads {
        TgmmLoads::MnMajor { a, b } => a.tma && b.tma,
        TgmmLoads::KMajor => true,
        TgmmLoads::Transposed => false,
    }
}

/// Whether a Blackwell `tcgen05` 2-CTA `GroupedTgmm` uses direct paired TMA on full interior
/// stages and routes only expert-terminal partial tail stages through local `tmad_bars` + peer
/// `pfull_bars` zeroing. Shared between `build_ws_tcgen05_tgmm_kernel` and CM02 `cost.rs`.
pub(crate) fn blackwell_tgmm_mn_paired_tail(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    loads: TgmmLoads,
) -> bool {
    if !blackwell_tgmm_direct_2cta_tma(req, plan, loads) {
        return false;
    }
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    match loads {
        TgmmLoads::MnMajor { a, b } if !has_step_scales => {
            a.tma && b.tma && (!a.gather4 || !b.gather4)
        }
        _ => false,
    }
}

/// Mode A (`WarpSpecializedTcgen05`) 256-thread 3-role Blackwell `tcgen05` `RingPipeline` for
/// MoE weight-gradient `grouped_tgmm` (`dW[G, N, K]`, its operands loaded as `loads` says: unscaled rows by TMA
/// MN-major, each step's rows past its part of the group zeroed, or through a coalesced transpose; block-scaled
/// MXFP8/NVFP4 by TMA K-major + `tcgen05.cp` + boundary-poison masking; 1-CTA & 2-CTA, Split-K & overwrite).
pub(crate) fn build_ws_tcgen05_tgmm_kernel(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    loads: TgmmLoads,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    let req = spec.req;
    let uses_tma = loads.tma();
    let mn_major = match loads {
        TgmmLoads::MnMajor { a, b } => Some((a, b)),
        TgmmLoads::KMajor | TgmmLoads::Transposed => None,
    };
    let hooked = hooks.epilogue();
    let gathers = tgmm_gathers(req.gather_mode);
    // Blockwise FP8 (`StepScales1x128`): each slice of rows summed into its own turn of TMEM, then added into the
    // epilogue's sums (`%f_acc*`) times its step's scales of each output row and column (`sfa[step][n]`,
    // `sfb[step][k]`, a step 128 rows of the group), so every slice lies in one step.
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_block_scaled_tc = req.dtype.is_block_scaled_fp4() || is_mxfp8;
    let is_const_fp4 = is_block_scaled_tc && !is_block_scaled_in;
    let splits = plan.splits.max(1);
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let cta_mod = if cta_group == 2 { "cta_group::2" } else { "cta_group::1" };
    let sync_scope = if cta_group == 2 { "cluster" } else { "cta" };
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let local_m = tile_m / cta_group;
    let local_n = tile_n / cta_group;
    let a_bytes = req.dtype.checked_tile_bytes(local_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(local_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    // The bytes TMA brings a stage: both operands', or of MN-major rows those it loads.
    let tx_bytes = match mn_major {
        Some((a, b)) => u32::from(a.tma) * a_bytes + u32::from(b.tma) * b_bytes,
        None => a_bytes + b_bytes,
    };
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let turns = plan.tmem_turns.max(1);
    let turn_stride = tile_n;
    let sf_tmem_off = turns * tile_n;
    let tile_stride = (plan.active_ctas / plan.cluster_ctas.max(1)).max(1);
    let elem_bytes = match req.dtype {
        MmaDType::Tf32 => 4u32,
        MmaDType::Bf16 | MmaDType::F16 => 2u32,
        _ => 1u32,
    };
    let out_eb = req.output_dtype.element_bytes();

    // Trailer barrier layout (`<= 228 B <= 1024 B`):
    // `full_bars[S]`, `empty_bars[S]`, `peer_full_bars[S]`, `tma_done_bars[S]`,
    // `tmem_full_bars[T]`, `tmem_empty_bars[T]`, `taddr`.
    let full_bars_off = stage_stride * stages;
    let empty_bars_off = full_bars_off + stages * 8;
    let peer_full_bars_off = empty_bars_off + stages * 8;
    let tma_done_bars_off = peer_full_bars_off + stages * 8;
    let tmem_full_bars_off = tma_done_bars_off + stages * 8;
    let tmem_empty_bars_off = tmem_full_bars_off + turns * 8;
    let taddr_off = tmem_empty_bars_off + turns * 8;
    let gather_buf_off = (taddr_off + 8).next_multiple_of(16);

    let k_unit = req.dtype.tcgen05_k();
    let tc_kind = tcgen05_kind_for(req.dtype, is_block_scaled_tc);
    let tc_tiled = tcgen05_tiled_mma(
        req.dtype, cta_group as u8, tile_m, tile_n, k_unit, is_block_scaled_tc,
    );
    let mn_flag = !is_block_scaled_tc && mn_major.is_some();
    let idesc = cute::tcgen05_idesc(tc_tiled.atom, req.dtype, mn_flag, mn_flag, None);
    let (lbo_tma, sbo_tma) = swizzle_lbo_sbo(plan.swizzle);
    let desc_tile = if uses_tma {
        encode_tcgen05_smem_desc(0, lbo_tma, sbo_tma, 0, plan.swizzle)
    } else {
        let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, false);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, SwizzleMode::None)
    };
    // Each operand's descriptor, and the bytes of a row of each one's MN-major atoms: `tile_k` rows of an atom's
    // columns each, its atoms `tile_k` rows apart (LBO) and its 8-row groups 8 rows (SBO).
    let mn_desc = |rows: MnRows| {
        if matches!(req.dtype, MmaDType::Tf32) {
            let (lbo, sbo) = swizzle_mn_major_b128_atom32b_lbo_sbo(tile_k);
            encode_tcgen05_smem_desc_b128_atom32b(0, lbo, sbo, 0)
        } else {
            let (lbo, sbo) = swizzle_mn_major_lbo_sbo(rows.swizzle, tile_k);
            encode_tcgen05_smem_desc(0, lbo, sbo, 0, rows.swizzle)
        }
    };
    let (desc_a, desc_b) = mn_major.map_or((desc_tile, desc_tile), |(a, b)| (mn_desc(a), mn_desc(b)));
    // The operands of MN-major rows TMA does not load, each one an aux warp's to copy, every lane of it arriving on a
    // stage's full barrier; any other aux warp arrives once.
    let copied: Vec<(MnCopy<'_>, char)> = match mn_major {
        Some((a, b)) => tgmm_mn_copies(
            req,
            (a, b),
            (local_m, local_n),
            a_bytes,
            gathers,
            tgmm_reads(hooks, gathers, req.accurate),
            ("%r_my_nbase", "%r_my_kbase"),
        )
        .into_iter()
        .filter_map(|(rows, copy, tag)| (!rows.tma).then_some((copy, tag)))
        .collect(),
        None => Vec::new(),
    };
    let mn_atoms = mn_major.map(|(a, b)| {
        (stage_atom_bytes(req.dtype, a.swizzle, local_m), stage_atom_bytes(req.dtype, b.swizzle, local_n))
    });
    let has_g4 = mn_major.is_some_and(|(a, b)| a.gather4 || b.gather4);
    let tma_zero_ops: Vec<(u32, u32, u32)> = match (mn_major, mn_atoms) {
        (Some((a, b)), Some((atom_a, atom_b))) if !has_step_scales => [
            (a, (0, a_bytes, atom_a)),
            (b, (a_bytes, b_bytes, atom_b)),
        ]
        .into_iter()
        .filter_map(|(rows, op)| (rows.tma && !rows.gather4).then_some(op))
        .collect(),
        _ => Vec::new(),
    };
    let tma_direct_full = uses_tma && !is_block_scaled_in && tma_zero_ops.is_empty();
    let uses_tmad = uses_tma && !tma_direct_full;
    // For unscaled MN-major TMA TGMM with non-gather4 TMA operands, interior full stages
    // (`t + tile_k <= send`) arrive directly from TMA onto `full_bars[stage]` with zero aux-warp
    // handoff (and direct `.cta_group::2.shared::cluster` paired TMA on 2-CTA clusters); only
    // expert-terminal partial tail stages (`t + tile_k > send`) route through local `tmad_bars`
    // -> aux tail zeroing (plus tail-only `pfull_bars` peer sync on 2-CTA) -> `full_bars[stage]`.
    let mn_direct_interior = mn_major.is_some() && uses_tmad && !is_block_scaled_in;
    let has_aux_stager = !(tma_direct_full && copied.is_empty());
    let direct_2cta_tma = blackwell_tgmm_direct_2cta_tma(req, plan, loads);
    let mn_paired_tail = blackwell_tgmm_mn_paired_tail(req, plan, loads);
    debug_assert_eq!(
        mn_paired_tail,
        cta_group == 2 && direct_2cta_tma && mn_direct_interior && copied.is_empty(),
    );
    let uses_pfull_bars = cta_group == 2 && (!direct_2cta_tma || mn_paired_tail);
    let g4_batch_cap: u32 = ((stage_stride * stages + gemm_stage_trailer_bytes(stages))
        .saturating_sub(gather_buf_off)
        / 4)
        & !3;
    assert!(
        !has_g4 || g4_batch_cap >= 4,
        "TGMM gather4 buffer overflows trailer"
    );
    let single_copier_64 = mn_major.is_some() && copied.len() == 1;
    let copier_arrivals = if single_copier_64 { 64 } else { 32 * copied.len() as u32 };
    let full_arrivals = if tma_direct_full || mn_direct_interior {
        1 + copier_arrivals
    } else {
        2 + 31 * copied.len() as u32
    };
    let copies_land_async = copied.iter().any(|(copy, _)| copy.cp_async_bytes().is_some());
    let desc_sf_template = encode_tcgen05_smem_desc(0, 128, 128, 0, SwizzleMode::None);
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, tile_k);
    let (blk_shift, blk_size, scale_vec) = if matches!(req.dtype, MmaDType::NvFp4) {
        (4u32, 16u32, 4u32)
    } else if matches!(req.dtype, MmaDType::MxFp4) {
        (5u32, 32u32, 2u32)
    } else {
        (5u32, 32u32, 1u32)
    };
    let sfb_chunks = tcgen05_sfb_panel_chunks(tile_n);
    let sf_slots = block_scale_sf_slots(req, tile_k);
    let subtiles_per_slot = (4 / scale_vec).max(1);
    let sub_sf_cols = 4 + 4 * sfb_chunks;
    let mut drain_regs = derive_drain_chunk_cols(tile_n).max(32);

    let mut body = Vec::with_capacity(800);
    body.push("// Stage 4 Blackwell 256-thread 3-role Warp-Specialized tcgen05 RingPipeline (tgmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    // Role-private 64-bit pointers (`tmap_{a,b}`, `p_{dy,x}`, `p_sfa`/`p_sfb`, gathers, `p_dw`,
    // `p_acc_in`, epilogue scales, hooks) are sunk into L_ROLE_TMA / L_ROLE_AUX / L_ROLE_EPILOGUE.
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    if is_block_scaled_in {
        body.push(format!("shr.u32 %r_kblks, %r_M_tok, {blk_shift};"));
        if !uses_tma {
            if req.dtype.is_block_scaled_fp4() {
                body.push("shr.u32 %r_kbytes, %r_M_tok, 1;".into());
            } else {
                body.push("mov.u32 %r_kbytes, %r_M_tok;".into());
            }
        }
    }

    emit_tgmm_grid_setup(&mut body, out_eb, tile_m, tile_n, splits);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars_off};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_off};"));
    if uses_pfull_bars {
        body.push(format!("add.u32 %r_pfull_bars, %r_smem, {peer_full_bars_off};"));
    }
    if uses_tmad {
        body.push(format!("add.u32 %r_tmad_bars, %r_smem, {tma_done_bars_off};"));
    }
    body.push(format!("add.u32 %r_tfull_bars, %r_smem, {tmem_full_bars_off};"));
    body.push(format!("add.u32 %r_tempty_bars, %r_smem, {tmem_empty_bars_off};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {taddr_off};"));

    if cta_group == 2 {
        body.push("mov.u32 %r_rank, %cluster_ctarank;".into());
        body.push("and.b32 %r_peer, %r_rank, 1;".into());
        body.push("and.b32 %r_lrank, %r_rank, 0xFFFFFFFE;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
        body.push("mov.u16 %rh0, 3;".into());
    } else {
        body.push("mov.u32 %r_rank, 0;".into());
        body.push("mov.u32 %r_peer, 0;".into());
        body.push("mov.u32 %r_lrank, 0;".into());
        body.push("setp.eq.u32 %p_leader, %r_rank, 0;".into());
    }

    // 1. Allocate TMEM & initialize mbarriers (`full_bars` arrived by warps 6 & 7: `full_arrivals`).
    emit_tcgen05_tmem_alloc_and_mbar_start(&mut body, cta_group, "%r_taddr", plan.tmem_columns);
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {full_arrivals};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], 1;"));
        if uses_pfull_bars {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_pfull_bars + {off}], 1;"));
        }
        if uses_tmad {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_tmad_bars + {off}], 1;"));
        }
    }
    let ep_arrivals = 4 * cta_group;
    for t in 0..turns {
        let off = t * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tfull_bars + {off}], 1;"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_tempty_bars + {off}], {ep_arrivals};"
        ));
    }
    body.push("L_AFTER_MBAR:".into());
    emit_ring_post_init_sync_and_const_fp4(
        &mut body, cta_group, is_const_fp4, req.dtype, (sf_tmem_off, sfb_chunks), taddr_off, true,
    );

    let emit_tgmm_init = |body: &mut Vec<String>| {
        if cta_group == 2 {
            body.push("shr.u32 %r_tile_idx, %r_cx, 1;".into());
        } else {
            body.push("mov.u32 %r_tile_idx, %r_cx;".into());
        }
    };
    let emit_tgmm_hdr = |body: &mut Vec<String>, done_lbl: &str, compute_peer: bool| {
        body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
        body.push(format!("@%p_tdone bra {done_lbl};"));
        // A split's rows whole blocks of the scales its operands read: block-scaled inputs' depth tile, blockwise
        // FP8's 128-row steps.
        emit_tgmm_tile_header(
            body,
            tile_m,
            tile_n,
            splits,
            if is_block_scaled_in { tile_k } else if has_step_scales { 128 } else { 1 },
            if is_block_scaled_in { blk_shift } else { 0 },
        );
        if compute_peer {
            if cta_group == 2 {
                body.push(format!("mad.lo.u32 %r_my_nbase, %r_peer, {local_m}, %r_nbase;"));
                body.push(format!("mad.lo.u32 %r_my_kbase, %r_peer, {local_n}, %r_kbase;"));
            } else {
                body.push("mov.u32 %r_my_nbase, %r_nbase;".into());
                body.push("mov.u32 %r_my_kbase, %r_kbase;".into());
            }
        }
    };

    // 2. Role dispatch.
    body.push("setp.lt.u32 %p_role, %r_warp, 4;".into());
    body.push("@%p_role bra L_ROLE_EPILOGUE;".into());
    body.push("setp.eq.u32 %p_role, %r_warp, 4;".into());
    if uses_tma {
        body.push("@%p_role bra L_ROLE_TMA;".into());
    } else {
        body.push("@%p_role bra L_REJOIN;".into());
    }
    body.push("setp.eq.u32 %p_role, %r_warp, 5;".into());
    body.push("@%p_role bra L_ROLE_MMA;".into());
    if has_aux_stager {
        body.push("bra L_ROLE_AUX;".into());
    } else {
        body.push("bra L_REJOIN;".into());
    }

    // ============================================================================================
    // ROLE 1 (TMA): warp 4 issues 2D TMA / `tile::gather4` `lhs`/`rhs` -> `full_bars` or `tma_done`
    // ============================================================================================
    let emit_tgmm_sf_ptrs = |body: &mut Vec<String>| {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb, %rd_sfb;".into());
    };
    if uses_tma {
        body.push("L_ROLE_TMA:".into());
        emit_load_tgmm_operands_kind(&mut body, loads, Some(true));
        if has_g4 {
            emit_load_tgmm_gathers(&mut body, gathers);
        }
        if has_g4 {
            body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
            body.push(format!("add.u32 %r_g4_buf, %r_smem, {gather_buf_off};"));
        } else {
            body.push("elect.sync _|%p_l0, 0xffffffff;".into());
            body.push("@!%p_l0 bra L_REJOIN;".into());
        }
        body.push("mov.u32 %r_gstep, 0;".into());
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_par, 0;".into());
        emit_tgmm_init(&mut body);

        body.push("L_TMA_TILE:".into());
        emit_tgmm_hdr(&mut body, "L_REJOIN", true);
        body.push("mov.u32 %r_t, %r_sstart;".into());
        body.push("L_TMA_K:".into());
        body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
        body.push("@%p_kdone bra L_TMA_NEXT;".into());

        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
        body.push("xor.b32 %r_epar, %r_par, 1;".into());
        body.push("L_TMA_SPIN_E:".into());
        body.push(format!(
            "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
        ));
        body.push("@!%p_wait bra L_TMA_SPIN_E;".into());

        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        let emit_mn_tma_loads = |body: &mut Vec<String>,
                                 (a, b): (MnRows, MnRows),
                                 cluster: TmaLoadCluster,
                                 pfx: &str| {
            // Each operand TMA loads, its `[tile_k, columns]` rows from `%r_t` on as they lie,
            // its CTA's columns of the tile (`tile::gather4` for gathered operands with hardware
            // OOB zero-fill, 2D TMA otherwise).
            body.push(format!("add.u32 %r_bbase, %r_sbase, {a_bytes};"));
            for (rows, columns, map, base, first, gath_ptr, m_lim, tag) in [
                (a, local_m, "%rd_tmap_a", "%r_sbase", "%r_my_nbase", "%rd_gath_a", "%r_M_a", "tga"),
                (b, local_n, "%rd_tmap_b", "%r_bbase", "%r_my_kbase", "%rd_gath", "%r_M_src", "tgb"),
            ] {
                if rows.gather4 {
                    let mut r_off = 0u32;
                    let mut batch_idx = 0u32;
                    while r_off < tile_k {
                        let chunk = (tile_k - r_off).min(g4_batch_cap);
                        let btag = format!("{pfx}{tag}_{batch_idx}");
                        emit_gather4_load_indices(
                            body,
                            chunk,
                            r_off,
                            ("%r_t", "%r_send"),
                            (gath_ptr, m_lim),
                            "%r_g4_buf",
                            &btag,
                        );
                        body.push(format!("@!%p_l0 bra L_G4_ISS_{btag};"));
                        emit_tma_gather4_atoms(
                            body,
                            req.dtype,
                            rows.swizzle,
                            columns,
                            (chunk, tile_k, r_off),
                            map,
                            base,
                            first,
                            "%r_bar",
                            "%r_g4_buf",
                            cluster,
                            &btag,
                        );
                        body.push(format!("L_G4_ISS_{btag}:"));
                        body.push("bar.warp.sync 0xffffffff;".into());
                        r_off += chunk;
                        batch_idx += 1;
                    }
                } else if rows.tma {
                    if has_g4 {
                        body.push(format!("@!%p_l0 bra L_TMA2D_{pfx}{tag};"));
                    }
                    emit_tma_kn_b_atoms(
                        body, req.dtype, rows.swizzle, tile_k, columns, map, base, first, "%r_t", None,
                        (map, first), "%r_bar", false, cluster,
                    );
                    if has_g4 {
                        body.push(format!("L_TMA2D_{pfx}{tag}:"));
                    }
                }
            }
        };
        if mn_paired_tail {
            let (a, b) = mn_major.expect("mn_paired_tail requires mn_major");
            body.push(format!("add.u32 %r_tmp, %r_t, {tile_k};"));
            body.push("setp.gt.u32 %p_k_in, %r_tmp, %r_send;".into());
            body.push("@%p_k_in bra L_TMA_PAIR_TAIL;".into());
            body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
            if has_g4 {
                body.push("@!%p_l0 bra L_TMA_TX_INT_DONE;".into());
            }
            emit_tma_expect_tx_or_pair_map(&mut body, true, tx_bytes);
            if has_g4 {
                body.push("L_TMA_TX_INT_DONE:".into());
            }
            emit_mn_tma_loads(&mut body, (a, b), TmaLoadCluster::Paired2Cta, "i_");
            body.push("bra L_TMA_PAIR_DONE;".into());
            body.push("L_TMA_PAIR_TAIL:".into());
            body.push("add.u32 %r_bar, %r_tmad_bars, %r_boff;".into());
            if has_g4 {
                body.push("@!%p_l0 bra L_TMA_TX_TAIL_DONE;".into());
            }
            emit_tma_expect_tx_or_pair_map(&mut body, false, tx_bytes);
            if has_g4 {
                body.push("L_TMA_TX_TAIL_DONE:".into());
            }
            emit_mn_tma_loads(&mut body, (a, b), TmaLoadCluster::Local, "t_");
            body.push("L_TMA_PAIR_DONE:".into());
        } else {
            if mn_direct_interior {
                body.push(format!("add.u32 %r_tmp, %r_t, {tile_k};"));
                body.push("setp.gt.u32 %p_k_in, %r_tmp, %r_send;".into());
                body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
                body.push("add.u32 %r_tmp, %r_tmad_bars, %r_boff;".into());
                body.push("selp.u32 %r_bar, %r_tmp, %r_bar, %p_k_in;".into());
            } else {
                let dst_bars = if tma_direct_full { "%r_full_bars" } else { "%r_tmad_bars" };
                body.push(format!("add.u32 %r_bar, {dst_bars}, %r_boff;"));
            }
            let tma_cluster = if direct_2cta_tma {
                TmaLoadCluster::Paired2Cta
            } else {
                TmaLoadCluster::Local
            };
            if has_g4 {
                body.push("@!%p_l0 bra L_TMA_TX_DONE;".into());
            }
            emit_tma_expect_tx_or_pair_map(&mut body, direct_2cta_tma, tx_bytes);
            if has_g4 {
                body.push("L_TMA_TX_DONE:".into());
            }
            if let Some((a, b)) = mn_major {
                emit_mn_tma_loads(&mut body, (a, b), tma_cluster, "");
            } else if req.dtype.is_block_scaled_fp4() {
                body.push("shr.u32 %r_kcoord, %r_t, 1;".into());
            } else {
                body.push("mov.u32 %r_kcoord, %r_t;".into());
            }
            if mn_major.is_none() {
                emit_tma_2d_atoms_stage4(
                    &mut body,
                    req.dtype,
                    plan.swizzle,
                    tile_k,
                    local_m,
                    local_n,
                    (true, true),
                    "%r_sbase",
                    "%r_bbase",
                    "%r_kcoord",
                    "%r_my_nbase",
                    "%r_my_kbase",
                    "%rd_tmap_b",
                    ("%rd_tmap_b", "%r_K"),
                    "%r_bar",
                    a_bytes,
                    0,
                    None,
                    TmaLoadCluster::Local,
                );
            }
        }

        body.push("add.u32 %r_gstep, %r_gstep, 1;".into());
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
        body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
        body.push("bra L_TMA_K;".into());

        body.push("L_TMA_NEXT:".into());
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
        body.push("bra L_TMA_TILE;".into());
    }

    // ============================================================================================
    // ROLE 2: Auxiliary Stager (warps 6..7, 64 threads) — coalesced transpose (unscaled, rows TMA cannot
    // load) OR `tma_done` wait + rows past the part zeroed (unscaled MN-major TMA) OR boundary-poison
    // masking + 512 B scale staging (block-scaled TMA).
    // ============================================================================================
    if has_aux_stager {
    body.push("L_ROLE_AUX:".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    emit_load_tgmm_operands_kind(&mut body, loads, Some(false));
    if is_block_scaled_in {
        emit_tgmm_sf_ptrs(&mut body);
    }
    if !uses_tma || !copied.is_empty() || is_block_scaled_in {
        emit_load_tgmm_gathers(&mut body, gathers);
    }
    hooks.loads_operands(&mut body);
    // Tail-only MN-major TMA zeroer (`mn_direct_interior`): skips interior full stages and wakes
    // only on tiles whose `(send - sstart) % tile_k != 0`, tracking per-stage parity in `%r_tstep`.
    let emit_mn_tail_zeroer =
        |body: &mut Vec<String>, loaded: &[(u32, u32, u32)], aux_threads: u32, tag: &str| {
            debug_assert!(stages <= 32);
            body.push("mov.u32 %r_stage, 0;".into());
            body.push("mov.u32 %r_tstep, 0;".into());
            emit_tgmm_init(body);
            body.push(format!("L_{tag}_TILE:"));
            emit_tgmm_hdr(body, "L_REJOIN", false);
            body.push("setp.ge.u32 %p_kempty, %r_sstart, %r_send;".into());
            body.push(format!("@%p_kempty bra L_{tag}_NEXT;"));
            body.push("sub.u32 %r_glen, %r_send, %r_sstart;".into());
            if tile_k.is_power_of_two() {
                body.push(format!("shr.u32 %r_t, %r_glen, {};", tile_k.trailing_zeros()));
                body.push(format!("and.b32 %r_rem, %r_glen, {};", tile_k - 1));
            } else {
                body.push(format!("div.u32 %r_t, %r_glen, {tile_k};"));
                body.push(format!("mul.lo.u32 %r_rem, %r_t, {tile_k};"));
                body.push("sub.u32 %r_rem, %r_glen, %r_rem;".into());
            }
            body.push("setp.ne.u32 %p_mz, %r_rem, 0;".into());
            body.push("selp.u32 %r_tmp, 1, 0, %p_mz;".into());
            body.push("add.u32 %r_tmp, %r_t, %r_tmp;".into());
            body.push("add.u32 %r_stage, %r_stage, %r_tmp;".into());
            if stages.is_power_of_two() {
                body.push(format!("and.b32 %r_stage, %r_stage, {};", stages - 1));
            } else {
                body.push(format!("rem.u32 %r_stage, %r_stage, {stages};"));
            }
            body.push(format!("@!%p_mz bra L_{tag}_NEXT;"));
            body.push(format!("add.u32 %r_astage, %r_stage, {};", stages - 1));
            if stages.is_power_of_two() {
                body.push(format!("and.b32 %r_astage, %r_astage, {};", stages - 1));
            } else {
                body.push(format!("rem.u32 %r_astage, %r_astage, {stages};"));
            }
            body.push("shr.u32 %r_epar, %r_tstep, %r_astage;".into());
            body.push("and.b32 %r_epar, %r_epar, 1;".into());
            body.push("mov.u32 %r_tmp, 1;".into());
            body.push("shl.b32 %r_tmp, %r_tmp, %r_astage;".into());
            body.push("xor.b32 %r_tstep, %r_tstep, %r_tmp;".into());
            body.push("shl.b32 %r_boff, %r_astage, 3;".into());
            body.push("add.u32 %r_bar, %r_tmad_bars, %r_boff;".into());
            body.push(format!("L_{tag}_SPIN:"));
            body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
            body.push(format!("@!%p_wait bra L_{tag}_SPIN;"));
            body.push("fence.proxy.async.shared::cta;".into());
            body.push(format!("mad.lo.u32 %r_sbase, %r_astage, {stage_stride}, %r_smem;"));
            body.push(format!("mad.lo.u32 %r_t, %r_t, {tile_k}, %r_sstart;"));
            emit_tgmm_rows_past_part(body, tile_k, loaded, aux_threads);
            body.push("fence.proxy.async.shared::cta;".into());
            if aux_threads == 64 {
                body.push("barrier.sync 2, 64;".into());
            } else {
                body.push("bar.warp.sync 0xffffffff;".into());
            }
            if mn_paired_tail {
                body.push(format!("@!%p_l0 bra L_{tag}_NEXT;"));
                body.push(format!("@%p_leader bra L_{tag}_LEAD_PF;"));
                body.push("add.u32 %r_bar, %r_pfull_bars, %r_boff;".into());
                body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
                body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
                body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
                body.push(format!("bra L_{tag}_NEXT;"));
                body.push(format!("L_{tag}_LEAD_PF:"));
                body.push("add.u32 %r_bar, %r_pfull_bars, %r_boff;".into());
                body.push(format!("L_{tag}_SPIN_PF:"));
                body.push("mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
                body.push(format!("@!%p_wait bra L_{tag}_SPIN_PF;"));
                body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
                body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
            } else {
                body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
                body.push("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
            }
            body.push(format!("L_{tag}_NEXT:"));
            body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
            body.push(format!("bra L_{tag}_TILE;"));
        };
    let mut copied = copied.into_iter();
    if let (Some((first, _)), Some(_), Some(_)) = (copied.next(), mn_major, mn_atoms) {
        let emit_advance = |body: &mut Vec<String>, tag: &str| {
            body.push("add.u32 %r_stage, %r_stage, 1;".into());
            body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
            body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
            body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
            body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
            body.push(format!("bra L_{tag}_K;"));
        };
        let emit_copier = |body: &mut Vec<String>,
                           copy: MnCopy<'_>,
                           aux_threads: u32,
                           tail_zero_ops: &[(u32, u32, u32)],
                           tag: &str| {
            let async_copy = copy.cp_async_bytes().is_some();
            body.push("mov.u32 %r_stage, 0;".into());
            body.push("mov.u32 %r_par, 0;".into());
            if !tail_zero_ops.is_empty() {
                body.push("mov.u32 %r_tstep, 0;".into());
            }
            emit_tgmm_init(body);
            body.push(format!("L_{tag}_TILE:"));
            emit_tgmm_hdr(body, "L_REJOIN", true);
            body.push("mov.u32 %r_t, %r_sstart;".into());
            body.push(format!("L_{tag}_K:"));
            body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
            body.push(format!("@%p_kdone bra L_{tag}_K_END;"));
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
            body.push("xor.b32 %r_epar, %r_par, 1;".into());
            body.push(format!("L_{tag}_SPIN:"));
            body.push(format!(
                "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
            ));
            body.push(format!("@!%p_wait bra L_{tag}_SPIN;"));
            // Bridge prior async-tensor reads (`tcgen05.mma`) before generic writes.
            body.push("fence.proxy.async.shared::cta;".into());
            body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
            emit_tgmm_mn_rows_copy(body, req.dtype, copy, (tile_k, aux_threads), ("%r_sbase", "%r_t"), true, tag);
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
            if async_copy {
                // Each lane arrives once its copies land, so that it copies on without waiting for them.
                body.push("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_bar];".into());
            } else {
                body.push("fence.proxy.async.shared::cta;".into());
                body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
            }
            emit_advance(body, tag);
            body.push(format!("L_{tag}_K_END:"));
            if !tail_zero_ops.is_empty() {
                body.push("setp.ge.u32 %p_kempty, %r_sstart, %r_send;".into());
                body.push(format!("@%p_kempty bra L_{tag}_NEXT;"));
                body.push("sub.u32 %r_glen, %r_send, %r_sstart;".into());
                if tile_k.is_power_of_two() {
                    body.push(format!("and.b32 %r_rem, %r_glen, {};", tile_k - 1));
                } else {
                    body.push(format!("rem.u32 %r_rem, %r_glen, {tile_k};"));
                }
                body.push("setp.eq.u32 %p_mz, %r_rem, 0;".into());
                body.push(format!("@%p_mz bra L_{tag}_NEXT;"));
                body.push(format!("add.u32 %r_astage, %r_stage, {};", stages - 1));
                if stages.is_power_of_two() {
                    body.push(format!("and.b32 %r_astage, %r_astage, {};", stages - 1));
                } else {
                    body.push(format!("rem.u32 %r_astage, %r_astage, {stages};"));
                }
                body.push("shr.u32 %r_epar, %r_tstep, %r_astage;".into());
                body.push("and.b32 %r_epar, %r_epar, 1;".into());
                body.push("mov.u32 %r_tmp, 1;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, %r_astage;".into());
                body.push("xor.b32 %r_tstep, %r_tstep, %r_tmp;".into());
                body.push("shl.b32 %r_boff, %r_astage, 3;".into());
                body.push("add.u32 %r_bar, %r_tmad_bars, %r_boff;".into());
                body.push(format!("L_{tag}_TZ_SPIN:"));
                body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
                body.push(format!("@!%p_wait bra L_{tag}_TZ_SPIN;"));
                body.push("fence.proxy.async.shared::cta;".into());
                body.push(format!("mad.lo.u32 %r_sbase, %r_astage, {stage_stride}, %r_smem;"));
                body.push("sub.u32 %r_t, %r_send, %r_rem;".into());
                emit_tgmm_rows_past_part(body, tile_k, tail_zero_ops, aux_threads);
                body.push("fence.proxy.async.shared::cta;".into());
                if aux_threads == 64 {
                    body.push("barrier.sync 2, 64;".into());
                } else {
                    body.push("bar.warp.sync 0xffffffff;".into());
                }
                body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
                body.push("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
            }
            body.push(format!("L_{tag}_NEXT:"));
            body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
            body.push(format!("bra L_{tag}_TILE;"));
        };
        if single_copier_64 {
            body.push("sub.u32 %r_tid, %r_tid, 192;".into());
            body.push("setp.eq.u32 %p_l0, %r_tid, 0;".into());
            emit_copier(&mut body, first, 64, &tma_zero_ops, "W67");
        } else {
            body.push("mov.u32 %r_tid, %r_lane;".into());
            body.push("setp.eq.u32 %p_role, %r_warp, 7;".into());
            body.push("@%p_role bra L_AUX_W7;".into());
            emit_copier(&mut body, first, 32, &[], "W6");
            body.push("L_AUX_W7:".into());
            if let Some((second, _)) = copied.next() {
                emit_copier(&mut body, second, 32, &[], "W7");
            } else {
                emit_mn_tail_zeroer(&mut body, &tma_zero_ops, 32, "TZ");
            }
        }
    } else if mn_direct_interior {
        body.push("sub.u32 %r_tid, %r_tid, 192;".into());
        body.push("setp.eq.u32 %p_l0, %r_tid, 0;".into());
        emit_mn_tail_zeroer(&mut body, &tma_zero_ops, 64, "TZ");
    } else {
        body.push("sub.u32 %r_tid, %r_tid, 192;".into());
        body.push("mov.u32 %r_gstep, 0;".into());
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_par, 0;".into());
        emit_tgmm_init(&mut body);

        body.push("L_AUX_TILE:".into());
        emit_tgmm_hdr(&mut body, "L_REJOIN", true);
        body.push("mov.u32 %r_t, %r_sstart;".into());
        body.push("L_AUX_K:".into());
        body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
        body.push("@%p_kdone bra L_AUX_NEXT;".into());

        if uses_tmad {
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push("add.u32 %r_bar, %r_tmad_bars, %r_boff;".into());
            body.push("L_AUX_SPIN_TMA:".into());
            body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_par;".into());
            body.push("@!%p_wait bra L_AUX_SPIN_TMA;".into());
        } else {
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
            body.push("xor.b32 %r_epar, %r_par, 1;".into());
            body.push("L_AUX_SPIN_E:".into());
            body.push(format!(
                "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
            ));
            body.push("@!%p_wait bra L_AUX_SPIN_E;".into());
        }
        // Bridge prior async-tensor reads (`tcgen05.mma`/`tcgen05.cp`) before generic writes.
        body.push("fence.proxy.async.shared::cta;".into());

        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        let mut aux_cold_mask = Vec::new();
        if is_block_scaled_in {
            debug_assert!(uses_tma, "block-scaled TGMM requires TMA");
            emit_tgmm_smem_mask_k_bounds(
                &mut body,
                &mut aux_cold_mask,
                req.dtype,
                plan.swizzle,
                tile_k,
                local_m,
                local_n,
                a_bytes,
                64,
                "%r_sbase",
                "%r_t",
                "%r_gstart",
                "%r_gend",
                "wstg",
            );
            body.push(format!("shr.u32 %r_kblk, %r_t, {blk_shift};"));
            body.push(format!("add.u32 %r_sf_base, %r_sbase, {};", a_bytes + b_bytes));
            emit_stage_block_scale_slots(
                &mut body,
                req.dtype,
                (spec.input_tiled_scales, spec.input_tiled_scales),
                tile_n,
                local_n,
                false,
                tile_k,
                blk_size,
                sf_slots,
                sfb_chunks,
                "%r_my_nbase",
                "%r_N",
                None,
                "%r_kbase",
                "%r_K",
                Some(("%r_kb_lo", "%r_kb_hi")),
                true,
                "wstgs",
                "L_WSTG_SF_SLOT",
            );
        } else if mn_atoms.is_some() {
            emit_tgmm_rows_past_part(&mut body, tile_k, &tma_zero_ops, 64);
        } else {
            emit_tgmm_transpose_stage(
                &mut body,
                elem_bytes,
                local_m,
                local_n,
                tile_k,
                a_bytes,
                row_bytes,
                64,
                gathers,
                tgmm_reads(hooks, gathers, req.accurate),
                true,
                "%r_my_nbase",
                "%r_my_kbase",
                "%r_sbase",
            );
        }

        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.warp.sync 0xffffffff;".into());
        body.push("@!%p_l0 bra L_AUX_ARR_DONE;".into());
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
        body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
        body.push("L_AUX_ARR_DONE:".into());

        body.push("add.u32 %r_gstep, %r_gstep, 1;".into());
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
        body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
        body.push("bra L_AUX_K;".into());

        body.push("L_AUX_NEXT:".into());
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
        body.push("bra L_AUX_TILE;".into());
        body.extend(aux_cold_mask);
    }
    }

    // ============================================================================================
    // ROLE 3: MMA + `tcgen05.cp` Issuer (warp 5, lane 0 only)
    // ============================================================================================
    body.push("L_ROLE_MMA:".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("@!%p_l0 bra L_REJOIN;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    body.push("mov.u32 %r_tcnt, 0;".into());
    emit_tgmm_init(&mut body);

    body.push("L_MMA_TILE:".into());
    emit_tgmm_hdr(&mut body, "L_MMA_DRAIN", false);
    body.push("setp.ge.u32 %p_kempty, %r_sstart, %r_send;".into());
    body.push("@%p_kempty bra L_MMA_NEXT;".into());
    if cta_group == 2 {
        body.push(if direct_2cta_tma {
            "@!%p_leader bra L_MMA_NEXT;".into()
        } else {
            "@!%p_leader bra L_MMA_PEER;".into()
        });
    }

    // The turn of TMEM the sums go into, once its epilogue has drained it: a tile's, or each slice's where its
    // steps are summed apart.
    let emit_turn_wait = |body: &mut Vec<String>| {
        emit_tcgen05_wait_tmem_turn(body, sync_scope, turns, turn_stride);
    };
    if !has_step_scales {
        emit_turn_wait(&mut body);
    }
    body.push("mov.u32 %r_t, %r_sstart;".into());
    body.push("L_MMA_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
    body.push("@%p_kdone bra L_MMA_TILE_END;".into());
    if has_step_scales {
        emit_turn_wait(&mut body);
    }

    let arrivals = StageArrivals::new(plan, direct_2cta_tma, copies_land_async);
    arrivals.wait(&mut body, "", false);

    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    if is_block_scaled_in {
        emit_mma_copy_block_scales(
            &mut body,
            cta_group as u8,
            a_bytes + b_bytes,
            "%r_tmem_base",
            sf_tmem_off,
            sf_slots * (1 + sfb_chunks),
            desc_sf_template,
            "L_MMA_CP",
        );
    }

    emit_tcgen05_k_subtiles(
        &mut body,
        Tcgen05KSubtiles {
            k_subtiles, idesc, is_block_scaled_tc, is_const_fp4, has_step_scales,
            subtiles_per_slot, scale_vec, sf_tmem_base_reg: "%r_tmem_base",
            sf_tmem_off, sub_sf_cols, tiled: tc_tiled, tc_kind,
            k_loop_cmp: ("%r_t", "%r_sstart"),
            desc_a_template: desc_a, desc_b_template: desc_b,
            residual2_stage: None,
        },
        |ks| {
            // A K step `k_unit` rows on in an MN-major operand's atoms.
            if let Some((atom_a, atom_b)) = mn_atoms {
                (ks * k_unit * atom_a, a_bytes + ks * k_unit * atom_b)
            } else if uses_tma {
                (
                    tma_atom_subtile_offset(local_m, atom_bytes, k_sub_stride_bytes, ks),
                    a_bytes + tma_atom_subtile_offset(local_n, atom_bytes, k_sub_stride_bytes, ks),
                )
            } else {
                let sub = ks * (k_sub_stride_bytes / 16) * 128;
                (sub, a_bytes + sub)
            }
        },
    );

    emit_tcgen05_commit(&mut body, cta_group, "%r_empty_bars", "%r_boff");

    // The turn's sums whole: at the tile's last slice, or at each slice where its steps are summed apart.
    if !has_step_scales {
        body.push(format!("add.u32 %r_tmp, %r_t, {tile_k};"));
        body.push("setp.ge.u32 %p_last_k, %r_tmp, %r_send;".into());
        body.push("@!%p_last_k bra L_MMA_K_NEXT;".into());
    }
    emit_mma_tfull_and_loop_tail(
        &mut body, cta_group, has_step_scales, turns, stages, &format!("add.u32 %r_t, %r_t, {tile_k};"),
    );

    if arrivals.relay {
        // The peer's copying lanes arrive as their copies land, through the generic proxy, which the leader's products
        // read through the async one.
        emit_mma_peer_k_loop(
            &mut body,
            arrivals,
            stages,
            "mov.u32 %r_t, %r_sstart;",
            "setp.ge.u32 %p_kdone, %r_t, %r_send;",
            &format!("add.u32 %r_t, %r_t, {tile_k};"),
        );
    }

    body.push("L_MMA_NEXT:".into());
    body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
    body.push("bra L_MMA_TILE;".into());

    body.push("L_MMA_DRAIN:".into());
    if cta_group == 2 {
        body.push("@!%p_leader bra L_REJOIN;".into());
    }
    body.push(format!("setp.gt.u32 %p_wait_t, %r_tcnt, {turns};"));
    body.push(format!("sub.u32 %r_di, %r_tcnt, {turns};"));
    body.push("selp.u32 %r_di, %r_di, 0, %p_wait_t;".into());
    body.push("L_MMA_DRAIN_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_di, %r_tcnt;".into());
    body.push("@%p_kdone bra L_REJOIN;".into());
    if turns == 2 {
        body.push("and.b32 %r_tmp, %r_di, 1;".into());
        body.push("shr.u32 %r_epar, %r_di, 1;".into());
        body.push("and.b32 %r_epar, %r_epar, 1;".into());
    } else {
        body.push("mov.u32 %r_tmp, 0;".into());
        body.push("and.b32 %r_epar, %r_di, 1;".into());
    }
    body.push("shl.b32 %r_tmp, %r_tmp, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_tmp;".into());
    body.push("L_MMA_DRAIN_SPIN:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push("@!%p_wait bra L_MMA_DRAIN_SPIN;".into());
    body.push("add.u32 %r_di, %r_di, 1;".into());
    body.push("bra L_MMA_DRAIN_LOOP;".into());

    // ============================================================================================
    // ROLE 4: Epilogue Consumer (warps 0..3) — early `tmem_empty` release + `st.global.v4` / `red`
    // ============================================================================================
    body.push("L_ROLE_EPILOGUE:".into());
    if has_step_scales {
        emit_tgmm_sf_ptrs(&mut body);
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    hooks.loads_epilogue(&mut body);
    emit_tcgen05_local_row_map(
        &mut body, local_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_base", "%r_tmp",
    );
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    emit_tgmm_init(&mut body);

    let base_smem_off = stage_stride * stages + gemm_stage_trailer_bytes(stages);
    let ep_slack = plan.smem_bytes.saturating_sub(base_smem_off);
    let (ep_row_bytes, _, ep_smem_need) = blackwell_epilogue_smem_box(
        req,
        plan.family,
        tile_m,
        tile_n,
        cta_group,
        splits,
        ep_slack,
        false,
    );
    let tgmm_smem_ep = (ep_row_bytes > 0 && ep_smem_need > 0).then_some(BlackwellWarpSmem {
        off: base_smem_off,
        row_bytes: ep_row_bytes,
    });
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let has_elem_ops = spec.epilogue_scales.has_b_column_scales || hooked.is_some();
    let (chunk, tgmm_coalesced_acc) = blackwell_tcgen05_lsu_drain_chunk(
        req,
        has_elem_ops,
        plan,
        cta_group,
        tgmm_smem_ep.is_some(),
        splits > 1,
        false,
    );
    let needs_elem = has_elem_ops || (req.accumulate && splits == 1 && !tgmm_coalesced_acc);
    let n_chunks = tile_n / chunk;
    let side_eb = epilogue_side_elem_bytes(req.output_dtype);

    body.push("L_EP_TILE:".into());
    emit_tgmm_hdr(&mut body, "L_REJOIN", true);
    body.push("setp.ge.u32 %p_kempty, %r_sstart, %r_send;".into());
    if splits > 1 {
        body.push("@%p_kempty bra L_EP_NEXT;".into());
    }
    body.push("add.u32 %r_grow, %r_my_nbase, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_N;".into());
    body.push("and.pred %p_row_ok, %p_row_base, %p_m_ok;".into());
    body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
    body.push("add.u64 %rd_dw_g, %rd_dw, %rd_ep_off;".into());
    if req.accumulate && splits == 1 {
        body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
        body.push("add.u64 %rd_acc_grp, %rd_acc_in, %rd_ep_off;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_grow, %r_K;".into());
        if side_eb > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {side_eb};"));
        }
        body.push("add.u64 %rd_acc_g, %rd_acc_grp, %rd_ep_off;".into());
    }
    // A chunk of a row's outputs (`regs`, from column `%r_gcol`): its input scales and the output it accumulates
    // into, then stored (or reduced, across splits) via warp-local coalesced SMEM (128/64/32 B/row).
    let emit_chunk_store = |body: &mut Vec<String>, regs: &[String], tag: &str, use_smem: bool| {
        if !needs_elem && spec.epilogue_scales.has_tensor_scale() {
            for reg in regs {
                emit_apply_epilogue_input_scales_f32(body, reg, "%r_gcol", spec.epilogue_scales, None);
            }
        } else if needs_elem {
            for (i, reg) in regs.iter().enumerate() {
                body.push(format!("add.u32 %r_c1, %r_gcol, {i};"));
                body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_K;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_{tag}M_{i};"));
                emit_apply_epilogue_input_scales_f32(body, reg, "%r_c1", spec.epilogue_scales, b_col_ptr);
                let out = tgmm_element(body, hooked.as_ref(), reg, "%r_grow", "%r_c1", req.accurate);
                if out != *reg {
                    body.push(format!("mov.f32 {reg}, {out};"));
                }
                if req.accumulate && splits == 1 {
                    if side_eb > 1 {
                        body.push(format!("mul.wide.u32 %rd_ep_off, %r_c1, {side_eb};"));
                    } else {
                        body.push("cvt.u64.u32 %rd_ep_off, %r_c1;".into());
                    }
                    body.push("add.u64 %rd_ep_ptr, %rd_acc_g, %rd_ep_off;".into());
                    emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", req.output_dtype);
                    body.push(format!("add.f32 {reg}, {reg}, %f_ep_tmp;"));
                }
                body.push(format!("L_{tag}M_{i}:"));
            }
        }
        emit_blackwell_smem_coalesced_stores(
            body,
            if use_smem { tgmm_smem_ep } else { None },
            local_m,
            false,
            regs,
            req.output_dtype,
            splits > 1,
            target_reduces_vectors(spec.target_sm),
            "%rd_dw_g",
            (use_smem && tgmm_coalesced_acc).then_some(CoalescedAdd::Accumulate("%rd_acc_grp")),
            "%r_grow",
            "%r_my_nbase",
            "%r_gcol",
            "%r_K",
            "%r_N",
            false,
            tag,
        );
    };
    if spec.epilogue_scales.has_b_column_scales {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_K;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }
    if splits == 1 {
        // Empty group on `splits == 1`: directly store zero (or `acc_in`) without waiting on TMEM,
        // using 16-byte coalesced `st.global.v4` on aligned interior chunks before scalar tail.
        body.push("@!%p_kempty bra L_EP_NONEMPTY;".into());
        body.push("@!%p_row_ok bra L_EP_NEXT;".into());
        body.push("mov.u32 %r_ch, 0;".into());
        // An epilogue program stores its value of each zero sum as a sum read from tensor memory is stored, a
        // chunk of the row at a time (`emit_chunk_store`).
        if hooked.is_some() {
            for cc in 0..n_chunks {
                for c in 0..chunk {
                    body.push(format!("mov.f32 %f{c}, 0f00000000;"));
                }
                body.push(format!("add.u32 %r_gcol, %r_kbase, {};", cc * chunk));
                let zeros: Vec<String> = (0..chunk).map(|c| format!("%f{c}")).collect();
                emit_chunk_store(&mut body, &zeros, &format!("TZ{cc}"), false);
            }
            body.push("bra L_EP_NEXT;".into());
        } else {
            if req.accumulate {
                // When aliased in-place (`out == acc_in`), an empty group's `0 + acc_in` is a no-op.
                body.push("setp.eq.u64 %p_v, %rd_dw_g, %rd_acc_grp;".into());
                body.push("@%p_v bra L_EP_NEXT;".into());
            }
            emit_tgmm_empty_col_limit(&mut body, tile_n, "L_EP_NEXT");
            let tz_can_v4 = match req.output_dtype {
                GemmOutputDType::F32 => tile_n.is_multiple_of(4),
                GemmOutputDType::Bf16 | GemmOutputDType::F16 => tile_n.is_multiple_of(8),
                GemmOutputDType::F8E4M3 => !req.accumulate && tile_n.is_multiple_of(16),
                _ => false,
            };
            if tz_can_v4 {
                let v4_step: u32 = match req.output_dtype {
                    GemmOutputDType::F32 => 4,
                    GemmOutputDType::Bf16 | GemmOutputDType::F16 => 8,
                    GemmOutputDType::F8E4M3 => 16,
                    _ => unreachable!(),
                };
                body.push("mul.wide.u32 %rd_ep_off, %r_grow, %r_K;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_kbase;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                if out_eb == 4 {
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                } else if out_eb == 2 {
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 1;".into());
                }
                body.push("add.u64 %rd_ep_ptr, %rd_dw_g, %rd_ep_off;".into());
                body.push("cvt.u32.u64 %r_tmp, %rd_ep_ptr;".into());
                body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
                body.push("setp.eq.u32 %p_col_ok, %r_tmp, 0;".into());
                body.push("@!%p_col_ok bra L_TZ_LOOP;".into());
                if req.accumulate {
                    body.push(format!("mul.wide.u32 %rd_ep_off, %r_kbase, {out_eb};"));
                    body.push("add.u64 %rd_pbar, %rd_acc_g, %rd_ep_off;".into());
                    body.push("cvt.u32.u64 %r_tmp, %rd_pbar;".into());
                    body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
                    body.push("setp.eq.u32 %p_col_ok, %r_tmp, 0;".into());
                    body.push("@!%p_col_ok bra L_TZ_LOOP;".into());
                } else if matches!(req.output_dtype, GemmOutputDType::F32) {
                    body.push("mov.f32 %f0, 0f00000000;".into());
                } else {
                    body.push("mov.b32 %r_pk0, 0;".into());
                }
                body.push("L_TZ_V4:".into());
                emit_tgmm_empty_v4_check(&mut body, v4_step, "L_TZ_LOOP");
                if req.accumulate {
                    if matches!(req.output_dtype, GemmOutputDType::F32) {
                        body.push("ld.global.v4.f32 {%f0,%f1,%f2,%f3}, [%rd_pbar];".into());
                        body.push("st.global.v4.f32 [%rd_ep_ptr], {%f0,%f1,%f2,%f3};".into());
                    } else {
                        body.push("ld.global.v4.b32 {%r_pk0,%r_pk1,%r_pk2,%r_pk3}, [%rd_pbar];".into());
                        body.push("st.global.v4.b32 [%rd_ep_ptr], {%r_pk0,%r_pk1,%r_pk2,%r_pk3};".into());
                    }
                    body.push("add.u64 %rd_pbar, %rd_pbar, 16;".into());
                } else if matches!(req.output_dtype, GemmOutputDType::F32) {
                    body.push("st.global.v4.f32 [%rd_ep_ptr], {%f0,%f0,%f0,%f0};".into());
                } else {
                    body.push("st.global.v4.b32 [%rd_ep_ptr], {%r_pk0,%r_pk0,%r_pk0,%r_pk0};".into());
                }
                body.push("add.u64 %rd_ep_ptr, %rd_ep_ptr, 16;".into());
                body.push(format!("add.u32 %r_ch, %r_ch, {v4_step};"));
                body.push("bra L_TZ_V4;".into());
            }
            body.push("L_TZ_LOOP:".into());
            body.push("setp.ge.u32 %p_v, %r_ch, %r_gcol;".into());
            body.push("@%p_v bra L_EP_NEXT;".into());
            body.push("add.u32 %r_c1, %r_kbase, %r_ch;".into());
            body.push("mov.f32 %f0, 0f00000000;".into());
            if req.accumulate {
                if side_eb > 1 {
                    body.push(format!("mul.wide.u32 %rd_ep_off, %r_c1, {side_eb};"));
                } else {
                    body.push("cvt.u64.u32 %rd_ep_off, %r_c1;".into());
                }
                body.push("add.u64 %rd_ep_ptr, %rd_acc_g, %rd_ep_off;".into());
                emit_epilogue_load_f32(&mut body, "%f0", "%rd_ep_ptr", req.output_dtype);
            }
            emit_epilogue_store_f32(&mut body, "%f0", req.output_dtype, "%rd_dw_g", "%r_grow", "%r_c1", "%r_K");
            body.push("add.u32 %r_ch, %r_ch, 1;".into());
            body.push("setp.lt.u32 %p_v, %r_ch, %r_gcol;".into());
            body.push("@%p_v bra L_TZ_LOOP;".into());
            body.push("bra L_EP_NEXT;".into());
        }
        body.push("L_EP_NONEMPTY:".into());
    }

    // The turn's sums once the MMA has made them whole, in this warp's lanes of TMEM.
    let emit_turn_full = |body: &mut Vec<String>| {
        body.push("shl.b32 %r_boff, %r_turn, 3;".into());
        body.push("add.u32 %r_bar, %r_tfull_bars, %r_boff;".into());
        body.push("L_EP_SPIN_TF:".into());
        body.push(format!(
            "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_tpar;"
        ));
        body.push("@!%p_wait bra L_EP_SPIN_TF;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        if turns == 2 {
            body.push(format!("mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"));
        } else {
            body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
        }
        body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
        body.push("add.u32 %r_wbase, %r_tmem_cur, %r_wbase;".into());
    };
    // The turn handed back to the MMA once every lane has read it.
    let emit_turn_release = |body: &mut Vec<String>, done: &str| {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.warp.sync 0xffffffff;".into());
        body.push(format!("@!%p_l0 bra {done};"));
        body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
        body.push("add.u32 %r_bar, %r_tempty_bars, %r_tmp;".into());
        if cta_group == 2 {
            body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
            body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
            body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
        } else {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
        }
        body.push(format!("{done}:"));
    };
    // `chunk` columns of the turn's sums from `%r_tcol` into `regs`.
    let emit_tmem_chunk = |body: &mut Vec<String>, regs: &[String], at: &dyn Fn(&mut Vec<String>, u32)| {
        emit_tcgen05_ld_regs(body, regs, |body, c| at(body, c));
    };
    let drained: Vec<String> = (0..chunk).map(|i| format!("%f{i}")).collect();

    if has_step_scales {
        // Each slice of the group's rows (one step's) times its step's scales of the row (`sfa[step][n]`) and of
        // each column (`sfb[step][k]`), into the row's sums; rows past N and columns past K add nothing.
        for c in 0..tile_n {
            body.push(format!("mov.f32 %f_acc{c}, 0f00000000;"));
        }
        body.push("mov.u32 %r_t, %r_sstart;".into());
        body.push("L_EP_SS_K:".into());
        body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
        body.push("@%p_kdone bra L_EP_SS_DONE;".into());
        emit_turn_full(&mut body);
        body.push("shr.u32 %r_step, %r_t, 7;".into());
        body.push("mov.f32 %f_rs, 0f00000000;".into());
        body.push("@!%p_row_ok bra L_EP_SS_RS;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_step, %r_N;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_grow;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_rs, [%rd_ep_ptr];".into());
        body.push("L_EP_SS_RS:".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_step, %r_K;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_sfb_t, %rd_sfb, %rd_ep_off;".into());
        for cc in 0..n_chunks {
            emit_tmem_chunk(&mut body, &drained, &|body: &mut Vec<String>, c: u32| {
                body.push(format!("add.u32 %r_tcol, %r_wbase, {};", cc * chunk + c));
            });
            if cc + 1 == n_chunks {
                emit_turn_release(&mut body, "L_EP_SS_REL");
            }
            for c in 0..chunk {
                let column = cc * chunk + c;
                body.push(format!("add.u32 %r_gcol, %r_kbase, {column};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
                body.push("mov.f32 %f_cs, 0f00000000;".into());
                body.push(format!("@!%p_col_ok bra L_EP_SS_C{column};"));
                body.push("mul.wide.u32 %rd_ep_off, %r_gcol, 4;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfb_t, %rd_ep_off;".into());
                body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
                body.push(format!("L_EP_SS_C{column}:"));
                body.push(format!("mul.f32 %f_ep_tmp, %f{c}, %f_rs;"));
                body.push(format!("fma.rn.f32 %f_acc{column}, %f_ep_tmp, %f_cs, %f_acc{column};"));
            }
        }
        emit_next_turn(&mut body, turns);
        body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
        body.push("bra L_EP_SS_K;".into());
        body.push("L_EP_SS_DONE:".into());
        for cc in 0..n_chunks {
            body.push(format!("add.u32 %r_gcol, %r_kbase, {};", cc * chunk));
            let sums: Vec<String> = (0..chunk).map(|c| format!("%f_acc{}", cc * chunk + c)).collect();
            emit_chunk_store(&mut body, &sums, &format!("TE{cc}"), true);
        }
    } else {
        emit_turn_full(&mut body);
        if !needs_elem && n_chunks >= 2 && chunk <= 32 && !blackwell_epilogue_narrow(spec.req, plan) {
            drain_regs = drain_regs.max(chunk * 2);
            emit_tcgen05_dbuf_drain(
                &mut body,
                tile_n,
                chunk,
                "%r_kbase",
                "TE",
                |b| emit_turn_release(b, "L_EP_REL_DONE"),
                |b, bank, tag| emit_chunk_store(b, bank, tag, true),
            );
        } else {
            if n_chunks > 1 {
                body.push("mov.u32 %r_ch_off, 0;".into());
                body.push("L_TE_CH:".into());
            }
            emit_tmem_chunk(&mut body, &drained, &|body: &mut Vec<String>, c: u32| {
                emit_tcol_chunk_addr(body, n_chunks > 1, c);
            });
            if n_chunks > 1 {
                body.push(format!("setp.eq.u32 %p_last_k, %r_ch_off, {};", tile_n - chunk));
                body.push("@!%p_last_k bra L_EP_REL_DONE;".into());
            }
            emit_turn_release(&mut body, "L_EP_REL_DONE");
            if n_chunks > 1 {
                body.push("add.u32 %r_gcol, %r_kbase, %r_ch_off;".into());
            } else {
                body.push("mov.u32 %r_gcol, %r_kbase;".into());
            }
            emit_chunk_store(&mut body, &drained, "TE", true);
            if n_chunks > 1 {
                body.push(format!("add.u32 %r_ch_off, %r_ch_off, {chunk};"));
                body.push(format!("setp.lt.u32 %p_v, %r_ch_off, {tile_n};"));
                body.push("@%p_v bra L_TE_CH;".into());
            }
        }
        emit_next_turn(&mut body, turns);
    }
    body.push("L_EP_NEXT:".into());
    body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
    body.push("bra L_EP_TILE;".into());

    // ============================================================================================
    // REJOIN & DEALLOC
    // ============================================================================================
    emit_ring_rejoin_dealloc(&mut body, cta_group == 2, false, cta_mod, plan.tmem_columns, taddr_off);
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_l0", "%p_leader", "%p_role", "%p_tdone", "%p_kdone",
                "%p_kempty", "%p_wait_e", "%p_wait_t", "%p_wait", "%p_acc", "%p_last_k", "%p_wrap",
                "%p_row_base", "%p_row_ok", "%p_m_ok", "%p_col_ok", "%p_store", "%p_sfb_ok",
                "%p_kb_ok", "%p_v", "%p_r_in", "%p_k_in", "%p_mz", "%p_ep_ok0", "%p_ep_ok1",
                "%p_ep_ok2", "%p_ep_ok3",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0", "%rh0", "%rh_amcast", "%rh_empty"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_idesc", "%r_tmem_cur", "%r_tmem_sfa", "%r_tmem_sfb", "%r_sfa0", "%r_sfb0",
                "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3", "%r_pk4", "%r_pk5", "%r_pk6", "%r_pk7",
                "%r_pk8", "%r_pk9", "%r_pk10", "%r_pk11", "%r_pk12", "%r_pk13", "%r_pk14", "%r_pk15",
                "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_tok", "%r_M_src", "%r_kbytes", "%r_tm", "%r_tn",
                "%r_tiles_per_g", "%r_tiles_per_sg", "%r_total_tiles", "%r_tid", "%r_t16",
                "%r_warp", "%r_lane", "%r_cx", "%r_rank", "%r_peer", "%r_lrank", "%r_mask",
                "%r_smem", "%r_full_bars", "%r_empty_bars", "%r_pfull_bars", "%r_tmad_bars",
                "%r_tfull_bars", "%r_tempty_bars", "%r_taddr", "%r_tmem_base", "%r_tile_idx",
                "%r_gstep", "%r_tstep", "%r_stage", "%r_astage", "%r_asbase", "%r_at", "%r_rem",
                "%r_par", "%r_epar", "%r_turn", "%r_tpar", "%r_tcnt",
                "%r_di", "%r_g", "%r_rem0", "%r_sp", "%r_rem1", "%r_mt", "%r_nt", "%r_nbase",
                "%r_kbase", "%r_my_nbase", "%r_my_kbase", "%r_gstart", "%r_gend", "%r_glen",
                "%r_sp_sz", "%r_sstart", "%r_send", "%r_t", "%r_sbase", "%r_bbase", "%r_boff",
                "%r_bar", "%r_kcoord", "%r_kcoord_b", "%r_koff", "%r_off", "%r_el", "%r_lr", "%r_lc", "%r_lt",
                "%r_gc", "%r_gt", "%r_val", "%r_soff", "%r_dst", "%r_remk", "%r_src_row",
                "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_lrow", "%r_grow", "%r_wbase", "%r_tcol", "%r_gcol",
                "%r_c1", "%r_cvt", "%r_tmp", "%r_kblks", "%r_kblk", "%r_kb_lo", "%r_kb_hi",
                "%r_sb_acc", "%r_sb_k", "%r_sb_u", "%r_sf_base", "%r_sf_wbit", "%r_sf_r16",
                "%r_sf_q", "%r_sf_row", "%r_sf_col", "%r_sf_dst", "%r_sf_slot", "%r_sf_ch",
                "%r_ch", "%r_ch_off", "%r_bcol_u", "%r_mvalid", "%r_mz", "%r_mza", "%r_mzero",
                "%r_red_al", "%r_ep_gv", "%r_ep_rb", "%r_ep_s", "%r_ep_r", "%r_ep_al",
                "%r_ep_s0", "%r_ep_s1", "%r_ep_s2", "%r_ep_s3", "%r_st0", "%r_st1", "%r_st2",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_dy", "%rd_x", "%rd_off", "%rd_sfa", "%rd_sfb",
                "%rd_gath", "%rd_b_col_all", "%rd_b_col_s", "%rd_acc_in", "%rd_acc_grp", "%rd_acc_g",
                "%rd_dw", "%rd_dw_g", "%rd_dw_stride", "%rd_smem", "%rd_pbar", "%rd_ep_off",
                "%rd_ep_ptr", "%rd_ep_ptr0", "%rd_ep_ptr1", "%rd_ep_ptr2", "%rd_ep_ptr3",
                "%rd_acc_ptr0", "%rd_acc_ptr1", "%rd_acc_ptr2", "%rd_acc_ptr3", "%rd_red_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", drain_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc", "%f_qodd", "%f_qdec", "%f_qden",
                "%f_qinv", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];
    reg_decls.extend(tgmm_stage_registers());
    reg_decls.extend(tgmm_copy_registers());
    if has_step_scales {
        reg_decls.extend([
            PtxRegDecl::named(PtxType::U32, &["%r_step"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_sfb_t"]),
            PtxRegDecl::named(PtxType::F32, &["%f_rs", "%f_cs"]),
            PtxRegDecl::bank(PtxType::F32, "%f_acc", tile_n),
        ]);
    }
    finish_ws_tcgen05_kernel(kernel_name, params, plan, reg_decls, body, has_g4, 1)
}
