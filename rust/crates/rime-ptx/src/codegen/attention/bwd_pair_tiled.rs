//! `TiledProgram` + `rime-cute` Blackwell (`sm_100a`/`sm_103a`) 5-MMA single-pass paired
//! (`cta_group::2`, `128K × 64Q`-turn) backward emitter (`D, Dv ∈ {128, 256}`, BF16, `B128`).
//!
//! Splits each `128Q` tile into Turn 0 (`[q0..q0+64)`) and Turn 1 (`[q0+64..q0+128)`):
//! - **WG 0 (`warps 0..4`, `232` regs):** Reads `S^T/dP^T` (`32` TMEM cols each) + SMEM-staged
//!   `LSE/D/lse_tail`, runs packed `f32x2` softmax/dS, writes CTA-local `P^T/dS^T` (`dV`/`dK`) and
//!   deposits each CTA's `[64_keys, 64_queries]` `dS^T` quadrant into CTA `turn`'s `ds_dq` slab
//!   (local on `rank == turn`, `st.shared::cluster.v4.b32` on `rank != turn` — half the peer traffic
//!   of full-tile cluster staging and ONE cluster proxy fence per `128Q` pair).
//! - **WG 1 (`warps 4..8`, `96` regs):** Dedicated `dQ` TMEM drain + `red.global.add.v4.f32`
//!   with `ReleaseBeforeStore` restricted cluster arrival on `dq_empty`.
//! - **WG 2 (`warps 8..12`, `40` regs):**
//!   - Warp 8: Stationary paired `K_s`/`K_dq`/`V` + 2-stage `Q_row/dO_row` TMA (`s_full` doubles as empty).
//!   - Warp 10: Independent `dO_col` (`dv_done` empty) + `Q_col` (`dk_col_done` empty) TMA (`1` stage
//!     at `D=256` inside `231,424 B`, `2` stages at `D=128` inside `165,888 B`).
//!   - Warp 11: 2-stage SMEM `LSE`/`D`/`lse_tail` stager (zero global stats loads in Compute WG 0).
//!   - Warp 9 (CTA 0 leader): 1-turn-ahead `S^T/dP^T` lookahead + `dV`/`dK` (`K=64`) per turn +
//!     ONE combined `M128 × ND × K128` `dQ = ds_dq @ K_dq` MMA per `128Q` pair (`5` MMAs vs `7`).

use rime_facts::TargetSm;
use rime_schedule::ir::{LaunchVariant, RoleKind, ScalarDType, Scope};
use rime_schedule::physical_layout::{SmemRegion, SmemSlabMember, TmemColumnLayout, TmemSlicePlacement};

use super::super::tiled_core as tc;
use super::*;

const PAIR64Q_HDR_BYTES: u32 = 2048;
const PAIR64Q_KV_BAR: u32 = 0;
const PAIR64Q_DK_DONE_BAR: u32 = 8;
const PAIR64Q_DQ_BAR: u32 = 16;
const PAIR64Q_DQ_EMPTY_BAR: u32 = 24;
const PAIR64Q_S_FULL_OFF: u32 = 32;
const PAIR64Q_P_FULL_OFF: u32 = 48;
const PAIR64Q_Q_ROW_FULL_OFF: u32 = 64;
const PAIR64Q_DO_COL_FULL_OFF: u32 = 80;
const PAIR64Q_Q_COL_FULL_OFF: u32 = 96;
const PAIR64Q_DV_DONE_OFF: u32 = 112;
const PAIR64Q_DK_COL_DONE_OFF: u32 = 128;
const PAIR64Q_STATS_FULL_OFF: u32 = 144;
const PAIR64Q_STATS_EMPTY_OFF: u32 = 160;
const PAIR64Q_TMEM_SLOT_OFF: u32 = 176;
const PAIR64Q_SLOTS_OFF: u32 = 184;
const PAIR64Q_STATS_OFF: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pair64qSmemLayout {
    col_stages: u32,
    k_s_off: u32,
    k_dq_off: u32,
    v_off: u32,
    q_row_slots_off: u32,
    q_col_slots_off: u32,
    p_t_slots_off: u32,
    ds_dq_off: u32,
    q_row_bytes: u32,
    do_row_bytes: u32,
    row_stage_bytes: u32,
    q_col_bytes: u32,
    do_col_bytes: u32,
    col_stage_bytes: u32,
    k_s_bytes: u32,
    k_dq_bytes: u32,
    v_bytes: u32,
    total_bytes: u32,
}

/// Const physical SMEM derivation for the 5-MMA `128K × 64Q`-turn single-pass paired backward.
/// Automatically selects `col_stages = 2` (`165,888 B` at `D=128`) when it fits in `max_smem_bytes`
/// and `col_stages = 1` (`231,424 B` at `D=256`) otherwise.
pub(crate) const fn blackwell_pair_64q_smem(
    head_cols: u32,
    value_cols: u32,
    max_smem_bytes: u32,
) -> Option<u32> {
    if head_cols < 128 || value_cols < 128 || head_cols > 256 || value_cols > 256 {
        return None;
    }
    let half_d = head_cols / 2;
    let half_dv = value_cols / 2;
    let k_s_bytes = align_up(64 * head_cols * 2, 1024);
    let k_dq_bytes = align_up(128 * half_d * 2, 1024);
    let v_bytes = align_up(64 * value_cols * 2, 1024);
    let q_row_bytes = align_up(32 * head_cols * 2, 1024);
    let do_row_bytes = align_up(32 * value_cols * 2, 1024);
    let row_stage_bytes = q_row_bytes + do_row_bytes;
    let q_col_bytes = align_up(64 * half_d * 2, 1024);
    let do_col_bytes = align_up(64 * half_dv * 2, 1024);
    let col_stage_bytes = q_col_bytes + do_col_bytes;
    let base_fixed = PAIR64Q_HDR_BYTES
        + k_s_bytes
        + k_dq_bytes
        + v_bytes
        + 2 * row_stage_bytes
        + 16_384;
    let double_total = base_fixed + 2 * (col_stage_bytes + 16_384);
    if double_total <= max_smem_bytes {
        return Some(double_total);
    }
    let single_total = base_fixed + col_stage_bytes + 16_384;
    if single_total <= max_smem_bytes {
        Some(single_total)
    } else {
        None
    }
}

pub(crate) fn blackwell_pair_64q_smem_for(spec: &AttentionCodegenSpec, max_smem_bytes: u32) -> Option<u32> {
    if !blackwell_pair_bwd_ws_3wg(spec) || spec.supports_blackwell_paired_keys64() {
        return None;
    }
    blackwell_pair_64q_smem(spec.head_cols(), spec.value_cols(), max_smem_bytes)
}

/// Formally verifies the 5-MMA `128K × 64Q`-turn `cta_group::2` SMEM slab, TMEM budget (`512` cols),
/// and multicast `TcgenCommit` lifetimes through `TiledProgram::prepare_access`.
fn verify_bwd_pair_tiled_layout(
    target_sm: TargetSm,
    head_cols: u32,
    value_cols: u32,
    max_smem_bytes: u32,
) -> Pair64qSmemLayout {
    let half_d = head_cols / 2;
    let half_dv = value_cols / 2;
    let k_s_bytes = align_up(64 * head_cols * 2, 1024);
    let k_dq_bytes = align_up(128 * half_d * 2, 1024);
    let v_bytes = align_up(64 * value_cols * 2, 1024);
    let q_row_bytes = align_up(32 * head_cols * 2, 1024);
    let do_row_bytes = align_up(32 * value_cols * 2, 1024);
    let row_stage_bytes = q_row_bytes + do_row_bytes;
    let q_col_bytes = align_up(64 * half_d * 2, 1024);
    let do_col_bytes = align_up(64 * half_dv * 2, 1024);
    let col_stage_bytes = q_col_bytes + do_col_bytes;
    let base_fixed = PAIR64Q_HDR_BYTES + k_s_bytes + k_dq_bytes + v_bytes + 2 * row_stage_bytes + 16_384;
    let col_stages = if base_fixed + 2 * (col_stage_bytes + 16_384) <= max_smem_bytes { 2u32 } else { 1u32 };

    let mut smem = SmemStorage::new(1024).expect("1024B pair bwd align");
    let _ = smem.tile(1, PAIR64Q_HDR_BYTES, 1).expect("pair hdr");
    let k_s_off = smem.tile(1, k_s_bytes, 1).expect("K_s");
    let k_dq_off = smem.tile(1, k_dq_bytes, 1).expect("K_dq");
    let v_off = smem.tile(1, v_bytes, 1).expect("V");
    let q_row_slots_off = smem.tile(2, row_stage_bytes, 1).expect("Q_row/dO_row ring");
    let q_col_slots_off = smem.tile(col_stages, col_stage_bytes, 1).expect("Q_col/dO_col ring");
    let p_t_slots_off = smem.tile(col_stages, 16_384, 1).expect("P_t/dS_t ring");
    let ds_dq_off = smem.tile(1, 16_384, 1).expect("dS_dq");

    let (d, dv) = (u64::from(head_cols), u64::from(value_cols));
    let mut b = tc::TiledScheduleBuilder::new("blackwell_pair_64q_bwd", LaunchVariant::Backward, 384, 2, 2);
    let k_g = b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false);
    let v_g = b.gmem(ScalarDType::Bf16, vec![128, dv], &["k", "dv"], false);
    let q_g = b.gmem(ScalarDType::Bf16, vec![128, d], &["q", "d"], false);
    let do_g = b.gmem(ScalarDType::Bf16, vec![128, dv], &["q", "dv"], false);

    let hdr_s = b.smem(ScalarDType::U8, vec![u64::from(PAIR64Q_HDR_BYTES)], &["b"]);
    let k_s = b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]);
    let k_dq_s = b.smem(ScalarDType::Bf16, vec![128, u64::from(half_d)], &["k", "hd"]);
    let v_s = b.smem(ScalarDType::Bf16, vec![64, dv], &["k", "dv"]);
    let q_row_s = b.smem(ScalarDType::U8, vec![u64::from(row_stage_bytes)], &["b"]);
    let q_col_s = b.smem(ScalarDType::U8, vec![u64::from(col_stage_bytes)], &["b"]);
    let p_t_s = b.smem(ScalarDType::U8, vec![16_384], &["b"]);
    let ds_dq_s = b.smem(ScalarDType::Bf16, vec![128, 64], &["k", "q"]);

    let t_dk = b.tmem(ScalarDType::F32, vec![128, u64::from(half_d)], &["k", "hd"]);
    let t_dv = b.tmem(ScalarDType::F32, vec![128, u64::from(half_dv)], &["k", "hdv"]);
    let t_s0 = b.tmem(ScalarDType::F32, vec![128, 64], &["k", "q"]);
    let t_dq = b.tmem(ScalarDType::F32, vec![128, u64::from(half_d)], &["q", "hd"]);

    let r_wg0 = b.role(RoleKind::Consumer, 128, Some(232));
    let r_wg1 = b.role(RoleKind::Consumer, 128, Some(96));
    let r_ld_row = b.role(RoleKind::Producer, 32, Some(40));
    let r_mma = b.role(RoleKind::Consumer, 32, Some(40));
    let r_ld_col = b.role(RoleKind::Producer, 32, Some(40));
    let r_stats = b.role(RoleKind::Producer, 32, Some(40));

    let b_qr_full = b.bar(Scope::Cluster, 1, true);
    let b_qr_empty = b.bar(Scope::Cluster, 1, false);
    let b_qc_full = b.bar(Scope::Cluster, 1, true);
    let b_qc_empty = b.bar(Scope::Cluster, 1, false);
    let b_p_full = b.bar(Scope::Cluster, 8, false);
    let b_p_empty = b.bar(Scope::Cluster, 1, false);
    let b_dq_full = b.bar(Scope::Cluster, 1, false);
    let b_dq_empty = b.bar(Scope::Cluster, 8, false);

    let r_qr = b.ring(2, u64::from(row_stage_bytes), b_qr_full, b_qr_empty, r_ld_row, r_mma);
    let r_qc = b.ring(col_stages, u64::from(col_stage_bytes), b_qc_full, b_qc_empty, r_ld_col, r_mma);
    let r_pt = b.ring(col_stages, 16_384, b_p_full, b_p_empty, r_wg0, r_mma);

    let contig = |base, cols| TmemSlicePlacement {
        alloc_id: 0,
        physical_base: base,
        logical_columns: cols,
        layout: TmemColumnLayout::Contiguous,
    };
    let s0_off = half_d + half_dv;
    let dq_off = s0_off + 128;

    b.init_all_bars(r_ld_row);
    b.tmem_alloc(r_wg0, 512);
    b.generic_store(hdr_s, r_stats);
    b.proxy_fence(r_stats);
    b.tma_load(k_g, k_s, None, u64::from(k_s_bytes), r_ld_row);
    b.tma_load(k_g, k_dq_s, None, u64::from(k_dq_bytes), r_ld_row);
    b.tma_load(v_g, v_s, None, u64::from(v_bytes), r_ld_row);
    b.loop_start(r_wg0, 2);
    b.ring_acquire(r_qr, true, r_ld_row);
    b.bar_arrive(b_qr_full, r_ld_row, Scope::Cluster, u64::from(row_stage_bytes));
    b.tma_load(q_g, q_row_s, Some(r_qr), u64::from(row_stage_bytes), r_ld_row);
    b.ring_release(r_qr, true, r_ld_row);
    b.ring_acquire(r_qc, true, r_ld_col);
    b.bar_arrive(b_qc_full, r_ld_col, Scope::Cluster, u64::from(col_stage_bytes));
    b.tma_load(do_g, q_col_s, Some(r_qc), u64::from(col_stage_bytes), r_ld_col);
    b.ring_release(r_qc, true, r_ld_col);
    b.bar_wait(b_qr_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_qr, false, r_mma);
    b.tmem_product(k_s, q_row_s, t_s0, (128, 64, head_cols), r_mma, None, contig(s0_off, 64), (false, false, false, true));
    b.ring_release(r_qr, false, r_mma);
    b.tcgen_commit(b_qr_empty, r_mma, Scope::Cluster, 0b11);
    b.bar_wait(b_qr_empty, r_ld_row, Scope::Cluster);
    b.bar_wait(b_qr_empty, r_wg0, Scope::Cluster);
    b.ring_acquire(r_pt, true, r_wg0);
    b.generic_store(p_t_s, r_wg0);
    b.generic_store(ds_dq_s, r_wg0);
    b.proxy_fence(r_wg0);
    b.bar_arrive(b_p_full, r_wg0, Scope::Cluster, 0);
    b.ring_release(r_pt, true, r_wg0);
    b.bar_wait(b_p_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_pt, false, r_mma);
    b.bar_wait(b_qc_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_qc, false, r_mma);
    b.tmem_product(p_t_s, q_col_s, t_dv, (128, value_cols, 64), r_mma, None, contig(half_d, half_dv), (false, true, false, true));
    b.tmem_product(p_t_s, q_col_s, t_dk, (128, head_cols, 64), r_mma, None, contig(0, half_d), (false, true, false, true));
    b.ring_release(r_qc, false, r_mma);
    b.ring_release(r_pt, false, r_mma);
    b.tcgen_commit(b_qc_empty, r_mma, Scope::Cluster, 0b11);
    b.tcgen_commit(b_p_empty, r_mma, Scope::Cluster, 0b11);
    b.bar_wait(b_qc_empty, r_ld_col, Scope::Cluster);
    b.bar_wait(b_p_empty, r_wg0, Scope::Cluster);
    b.tmem_product(ds_dq_s, k_dq_s, t_dq, (128, head_cols, 128), r_mma, None, contig(dq_off, half_d), (true, true, false, true));
    b.tcgen_commit(b_dq_full, r_mma, Scope::Cluster, 0b11);
    b.bar_wait(b_dq_full, r_wg1, Scope::Cluster);
    b.bar_arrive(b_dq_empty, r_wg1, Scope::Cluster, 0);
    b.bar_wait(b_dq_empty, r_mma, Scope::Cluster);
    b.bar_wait(b_dq_full, r_wg0, Scope::Cluster);
    b.loop_end(r_wg0);
    b.tmem_dealloc(r_wg0, 512);

    let slab = b.verify_slab(
        "bwd_pair_64q_layout",
        target_sm,
        vec![
            SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: u64::from(PAIR64Q_HDR_BYTES) },
            SmemSlabMember { region: SmemRegion::View(k_s), byte_offset: u64::from(k_s_off), extent: u64::from(k_s_bytes) },
            SmemSlabMember { region: SmemRegion::View(k_dq_s), byte_offset: u64::from(k_dq_off), extent: u64::from(k_dq_bytes) },
            SmemSlabMember { region: SmemRegion::View(v_s), byte_offset: u64::from(v_off), extent: u64::from(v_bytes) },
            SmemSlabMember { region: SmemRegion::Ring(r_qr), byte_offset: u64::from(q_row_slots_off), extent: 2 * u64::from(row_stage_bytes) },
            SmemSlabMember { region: SmemRegion::Ring(r_qc), byte_offset: u64::from(q_col_slots_off), extent: u64::from(col_stages) * u64::from(col_stage_bytes) },
            SmemSlabMember { region: SmemRegion::Ring(r_pt), byte_offset: u64::from(p_t_slots_off), extent: u64::from(col_stages) * 16_384 },
            SmemSlabMember { region: SmemRegion::View(ds_dq_s), byte_offset: u64::from(ds_dq_off), extent: 16_384 },
        ],
    );
    debug_assert_eq!(Some(slab.total_bytes), blackwell_pair_64q_smem(head_cols, value_cols, max_smem_bytes));
    Pair64qSmemLayout {
        col_stages,
        k_s_off: slab.offset(SmemRegion::View(k_s)),
        k_dq_off: slab.offset(SmemRegion::View(k_dq_s)),
        v_off: slab.offset(SmemRegion::View(v_s)),
        q_row_slots_off: slab.offset(SmemRegion::Ring(r_qr)),
        q_col_slots_off: slab.offset(SmemRegion::Ring(r_qc)),
        p_t_slots_off: slab.offset(SmemRegion::Ring(r_pt)),
        ds_dq_off: slab.offset(SmemRegion::View(ds_dq_s)),
        q_row_bytes,
        do_row_bytes,
        row_stage_bytes,
        q_col_bytes,
        do_col_bytes,
        col_stage_bytes,
        k_s_bytes,
        k_dq_bytes,
        v_bytes,
        total_bytes: slab.total_bytes,
    }
}

/// Emits Blackwell `cta_group::2` 5-MMA single-pass `128K × 64Q`-turn backward (`384t/CTA`).
pub(super) fn build_blackwell_pair_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    debug_assert!(
        blackwell_pair_bwd_ws_3wg(spec),
        "single-pass cta_group::2 pair backward always runs 3-WG warp specialization"
    );
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).expect("legalized Blackwell TargetSm");
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let layout = verify_bwd_pair_tiled_layout(spec.target_sm, head_cols, value_cols, facts.max_smem_bytes);
    let col_stages = layout.col_stages;
    let half_kdq_bytes = layout.k_dq_bytes / 2;
    let dv_tmem_off = half_d;
    let s0_tmem_off = half_d + half_dv;
    let dq_tmem_off = s0_tmem_off + 128;
    let (walk_order, causal_remap, ex2) = kf_loop_mode(spec);

    let wait_reg = |body: &mut Vec<String>, bar_reg: &str, par: &str, cluster: bool, tag: &str| {
        let scope = if cluster { Scope::Cluster } else { Scope::Cta };
        tc::emit_mbar_wait(body, &format!("L_P2_W_{tag}"), "%p_done", bar_reg, par, scope);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, cluster: bool, tag: &str| {
        let scope = if cluster { Scope::Cluster } else { Scope::Cta };
        tc::emit_mbar_wait_off(body, &format!("L_P2_W_{tag}"), "%p_done", "%r_smem32", off, "%r_bar", par, scope);
    };
    let emit_turn_origin = |body: &mut Vec<String>, idx_reg: &str, turn_reg: &str| {
        body.push(format!("shr.u32 %r_pair_idx, {idx_reg}, 1;"));
        emit_tile_origin_order(body, spec, "%r_pair_idx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        body.extend([
            format!("shl.b32 %r_step_a, {turn_reg}, 6;"),
            "add.u32 %r_q, %r_q, %r_step_a;".into(),
        ]);
    };
    let emit_adv_col = |body: &mut Vec<String>| {
        if col_stages == 1 {
            body.push("xor.b32 %r_par, %r_par, 1;".into());
        } else {
            emit_kf_advance_ring(body, col_stages, "%r_stage", "%r_par");
        }
    };
    let emit_col_bar = |body: &mut Vec<String>, base_off: u32| {
        if col_stages == 1 {
            body.push(format!("add.u32 %r_bar, %r_smem32, {base_off};"));
        } else {
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {base_off};"),
            ]);
        }
    };
    let emit_sdp_pair = |body: &mut Vec<String>, q_reg: &str, do_reg: &str, s_tmem: &str, s_bar: &str| {
        emit_tcgen05_pair_gemm_mma_only(
            body, 64, head_cols, false, false, ("%r_smem32", layout.k_s_off), (q_reg, 0), (s_tmem, 0), "%p_acc_zero",
        );
        emit_tcgen05_pair_gemm_mma_only(
            body, 64, value_cols, false, false, ("%r_smem32", layout.v_off), (do_reg, 0), (s_tmem, 32), "%p_acc_zero",
        );
        cute::emit_tcgen05_commit(body, 2, None, s_bar, Some("%rh_mcast"));
    };

    let mut body: Vec<String> = Vec::with_capacity(640);
    emit_pair_init(&mut body, spec, 256);
    let mut bar_inits: Vec<(u32, u32)> = vec![
        (PAIR64Q_KV_BAR, 1),
        (PAIR64Q_DK_DONE_BAR, 1),
        (PAIR64Q_DQ_BAR, 1),
        (PAIR64Q_DQ_EMPTY_BAR, 8),
    ];
    for t in 0..2u32 {
        bar_inits.extend([
            (PAIR64Q_S_FULL_OFF + 8 * t, 1),
            (PAIR64Q_P_FULL_OFF + 8 * t, 8),
            (PAIR64Q_Q_ROW_FULL_OFF + 8 * t, 1),
            (PAIR64Q_STATS_FULL_OFF + 8 * t, 1),
            (PAIR64Q_STATS_EMPTY_OFF + 8 * t, 4),
        ]);
    }
    for cs in 0..col_stages {
        bar_inits.extend([
            (PAIR64Q_DO_COL_FULL_OFF + 8 * cs, 1),
            (PAIR64Q_Q_COL_FULL_OFF + 8 * cs, 1),
            (PAIR64Q_DV_DONE_OFF + 8 * cs, 1),
            (PAIR64Q_DK_COL_DONE_OFF + 8 * cs, 1),
        ]);
    }
    tc::emit_mbar_init_table(&mut body, "%p_w0", "%r_smem32", &bar_inits);
    emit_pair_tmem_alloc_and_sync(&mut body, "L_P2_AFTER_ALLOC", PAIR64Q_TMEM_SLOT_OFF, tmem_columns);
    emit_pair_heads(&mut body, spec, causal_remap, 288, true, false);
    emit_tile_count(&mut body, spec, threads_per_block, PAIR64Q_SLOTS_OFF);
    body.extend([
        "shl.b32 %r_total_turns, %r_tiles, 1;".into(),
        "setp.lt.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_P2_COMP;".into(),
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_P2_DQ;".into(),
        "setmaxnreg.dec.sync.aligned.u32 40;".into(),
        "setp.eq.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_P2_LOAD_ROW;".into(),
        "setp.eq.u32 %p_role, %r_warp, 10;".into(),
        "@%p_role bra L_P2_LOAD_COL;".into(),
        "setp.eq.u32 %p_role, %r_warp, 11;".into(),
        "@%p_role bra L_P2_LOAD_STATS;".into(),
        "bra L_P2_MMA;".into(),
    ]);

    // ---- Warp 8: Stationary K_s/K_dq/V + 2-stage Q_row/dO_row TMA (BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD_ROW:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_P2_ROLE_EXIT;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_hi_base, %r_kv_base, 64;".into(),
        format!("mul.lo.u32 %r_k_col_base, %r_rank, {half_d};"),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_KV_BAR};"),
        format!("add.u32 %r_k_addr, %r_smem32, {};", layout.k_s_off),
        format!("add.u32 %r_kdq_addr, %r_smem32, {};", layout.k_dq_off),
        format!("add.u32 %r_kdq_hi_addr, %r_kdq_addr, {half_kdq_bytes};"),
        format!("add.u32 %r_v_addr, %r_smem32, {};", layout.v_off),
    ]);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.k_s_bytes + layout.k_dq_bytes + layout.v_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_k", "tmap_k");
    emit_tma_tile_atoms_copy(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
        ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
        "%r_kdq_addr", "%rd_tmap_k", Some("%r_k_col_base"), "%r_tma_col",
        surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
        "%r_kdq_hi_addr", "%rd_tmap_k", Some("%r_k_col_base"), "%r_tma_col",
        surface::tile_rows(spec, "%r_kv_hi_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_desc(&mut body, "%rd_tmap_v", "tmap_v");
    emit_tma_tile_atoms_copy(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 64),
        ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "L_P2_LD_R_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "setp.lt.u32 %p_first, %r_kidx, 2;".into(),
        "@%p_first bra L_P2_LD_R_GO;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_S_FULL_OFF};"),
        "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "LD_R_E");
    body.push("L_P2_LD_R_GO:".into());
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    body.extend([
        "mad.lo.u32 %r_load_q, %r_rank, 32, %r_q;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_turn, {}, %r_smem32;", layout.row_stage_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", layout.q_row_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", layout.q_row_bytes),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_Q_ROW_FULL_OFF};"),
    ]);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.row_stage_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 32, 32, 32),
        ("%r_q_addr", "%rd_tmap_q"), None,
        surface::tile_rows(spec, "%r_load_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 32, 32, 32),
        ("%r_do_addr", "%rd_tmap_do"), None,
        surface::tile_rows(spec, "%r_load_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        "bra L_P2_LD_R_LOOP;".into(),
    ]);

    // ---- Warp 10: Independent dO_col (dv_done) + Q_col (dk_col_done) TMA (BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD_COL:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_P2_ROLE_EXIT;".into(),
        format!("mul.lo.u32 %r_k_col_base, %r_rank, {half_d};"),
    ]);
    let v_col_reg = if half_dv == half_d {
        "%r_k_col_base"
    } else {
        body.push(format!("mul.lo.u32 %r_v_col_base, %r_rank, {half_dv};"));
        "%r_v_col_base"
    };
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_LD_C_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    body.extend([
        format!("mad.lo.u32 %r_q_col_addr, %r_stage, {}, %r_smem32;", layout.col_stage_bytes),
        format!("add.u32 %r_q_col_addr, %r_q_col_addr, {};", layout.q_col_slots_off),
        format!("add.u32 %r_do_col_addr, %r_q_col_addr, {};", layout.q_col_bytes),
        format!("setp.lt.u32 %p_first, %r_kidx, {col_stages};"),
        "@%p_first bra L_P2_LD_DOC_GO;".into(),
    ]);
    emit_col_bar(&mut body, PAIR64Q_DV_DONE_OFF);
    body.push("xor.b32 %r_prev_par, %r_par, 1;".into());
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "LD_DOC_E");
    body.push("L_P2_LD_DOC_GO:".into());
    emit_col_bar(&mut body, PAIR64Q_DO_COL_FULL_OFF);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.do_col_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (half_dv, 64, 64, 32),
        ("%r_do_col_addr", "%rd_tmap_do"), Some((v_col_reg, "%r_tma_col")),
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.push("@%p_first bra L_P2_LD_QC_GO;".into());
    emit_col_bar(&mut body, PAIR64Q_DK_COL_DONE_OFF);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "LD_QC_E");
    body.push("L_P2_LD_QC_GO:".into());
    emit_col_bar(&mut body, PAIR64Q_Q_COL_FULL_OFF);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.q_col_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (half_d, 64, 64, 32),
        ("%r_q_col_addr", "%rd_tmap_q"), Some(("%r_k_col_base", "%r_tma_col")),
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
    ]);
    emit_adv_col(&mut body);
    body.push("bra L_P2_LD_C_LOOP;".into());

    // ---- Warp 11: 2-stage SMEM LSE/D/lse_tail Stats Stager (BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    emit_kf_stats_bases(&mut body, spec);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "L_P2_LD_S_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "setp.lt.u32 %p_first, %r_kidx, 2;".into(),
        "@%p_first bra L_P2_LD_S_GO;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_STATS_EMPTY_OFF};"),
        "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", false, "LD_S_E");
    body.push("L_P2_LD_S_GO:".into());
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    emit_kf_stats_stage_load(&mut body, spec, PAIR64Q_STATS_OFF, PAIR64Q_STATS_FULL_OFF, ("%r_q", "%r_bid_bh", "%r_turn"), "P2_LD");
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        "bra L_P2_LD_S_LOOP;".into(),
    ]);

    // ---- Warp 9: CTA 0 Leader MMA Issuer (1-turn lookahead S^T/dP^T + dV/dK + 1×128Q dQ, 40 regs) ----
    body.extend([
        "L_P2_MMA:".into(),
        "@!%p_leader bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_role, 0xffffffff;".into(),
        "@!%p_role bra L_P2_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_KV_BAR, "0", true, "MMA_KV");
    wait_off(&mut body, PAIR64Q_Q_ROW_FULL_OFF, "0", true, "MMA_Q0");
    body.extend([
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {};", layout.q_row_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", layout.q_row_bytes),
        format!("add.u32 %r_mma_s, %r_tmem_dk, {s0_tmem_off};"),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_S_FULL_OFF};"),
    ]);
    emit_sdp_pair(&mut body, "%r_q_addr", "%r_do_addr", "%r_mma_s", "%r_bar");
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_MMA_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_MMA_DONE;".into(),
        // Lookahead `kidx + 1` onto `next_turn = turn ^ 1`: S^T[next_turn] TMEM is guaranteed free
        // (fresh at kidx == 0; already waited p_full[next_turn] on kidx - 1 for kidx >= 1).
        "add.u32 %r_step_a, %r_kidx, 1;".into(),
        "setp.ge.u32 %p_done, %r_step_a, %r_total_turns;".into(),
        "@%p_done bra L_P2_MMA_NO_LA;".into(),
        "xor.b32 %r_next_turn, %r_turn, 1;".into(),
        "xor.b32 %r_prev_par, %r_tpar, %r_turn;".into(),
        "mad.lo.u32 %r_bar, %r_next_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_Q_ROW_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "MMA_QN");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_next_turn, {}, %r_smem32;", layout.row_stage_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", layout.q_row_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", layout.q_row_bytes),
        "mad.lo.u32 %r_mma_s, %r_next_turn, 64, %r_tmem_dk;".into(),
        format!("add.u32 %r_mma_s, %r_mma_s, {s0_tmem_off};"),
        "mad.lo.u32 %r_bar, %r_next_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_S_FULL_OFF};"),
    ]);
    emit_sdp_pair(&mut body, "%r_q_addr", "%r_do_addr", "%r_mma_s", "%r_bar");
    body.extend([
        "L_P2_MMA_NO_LA:".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_P_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_tpar", true, "MMA_P");
    body.extend([
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "mad.lo.u32 %r_p_addr, %r_stage, 16384, %r_smem32;".into(),
        format!("add.u32 %r_p_addr, %r_p_addr, {};", layout.p_t_slots_off),
        format!("mad.lo.u32 %r_q_col_addr, %r_stage, {}, %r_smem32;", layout.col_stage_bytes),
        format!("add.u32 %r_q_col_addr, %r_q_col_addr, {};", layout.q_col_slots_off),
        format!("add.u32 %r_do_col_addr, %r_q_col_addr, {};", layout.q_col_bytes),
    ]);
    emit_col_bar(&mut body, PAIR64Q_DO_COL_FULL_OFF);
    wait_reg(&mut body, "%r_bar", "%r_par", true, "MMA_DOC");
    emit_tcgen05_pair_gemm_mma_only(
        &mut body, value_cols, 64, false, true, ("%r_p_addr", 0), ("%r_do_col_addr", 0), ("%r_tmem_dk", dv_tmem_off), "%p_acc_kv",
    );
    emit_col_bar(&mut body, PAIR64Q_DV_DONE_OFF);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    emit_col_bar(&mut body, PAIR64Q_Q_COL_FULL_OFF);
    wait_reg(&mut body, "%r_bar", "%r_par", true, "MMA_QC");
    emit_tcgen05_pair_gemm_mma_only(
        &mut body, head_cols, 64, false, true, ("%r_p_addr", 8192), ("%r_q_col_addr", 0), ("%r_tmem_dk", 0), "%p_acc_kv",
    );
    emit_col_bar(&mut body, PAIR64Q_DK_COL_DONE_OFF);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 1;".into(),
        "@!%p_wrap bra L_P2_MMA_AFTER_DQ;".into(),
        "setp.lt.u32 %p_first, %r_kidx, 2;".into(),
        "@%p_first bra L_P2_MMA_DQE_OK;".into(),
        "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_DQ_EMPTY_BAR, "%r_prev_par", true, "MMA_DQE");
    body.extend([
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "L_P2_MMA_DQE_OK:".into(),
    ]);
    emit_tcgen05_pair_gemm_mma_only(
        &mut body, head_cols, 128, true, true,
        ("%r_smem32", layout.ds_dq_off), ("%r_smem32", layout.k_dq_off),
        ("%r_tmem_dk", dq_tmem_off), "%p_acc_zero",
    );
    body.push(format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_DQ_BAR};"));
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "L_P2_MMA_AFTER_DQ:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
    ]);
    emit_adv_col(&mut body);
    body.extend([
        "bra L_P2_MMA_LOOP;".into(),
        "L_P2_MMA_DONE:".into(),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_DK_DONE_BAR};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "L_P2_ROLE_EXIT:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "ret;".into(),
    ]);

    // ---- WG 1: Dedicated dQ TMEM Drain + red.global.add.v4.f32 (warps 4..8, 96 regs) ----
    body.extend([
        "L_P2_DQ:".into(),
        "setmaxnreg.dec.sync.aligned.u32 96;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dq_row, %r_tmem_row, {dq_tmem_off};"),
    ]);
    emit_dq_base(&mut body, spec);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_DQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_DQ_BAR, "%r_par", true, "DQ_WG");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        "mad.lo.u32 %r_q_tok, %r_rank, 64, %r_q;".into(),
        "add.u32 %r_q_tok, %r_q_tok, %r_local_row;".into(),
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
    ]);
    let dq_drained = emit_pair_tmem_grad_out(
        &mut body, spec, Side::Query,
        ("%r_tmem_dq_row", "%rd_ptr", "%rd_dq_base"),
        (("%r_q_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head")),
        spec.head_dim, 16, "DQ_WS", (None, "%p_in_q"), "red.global.add.v4.f32",
    );
    let mut dq_rel = vec![
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_DQ_REL_DONE;".into(),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_DQ_EMPTY_BAR};"),
    ];
    tc::emit_mbar_arrive_cluster_restricted(&mut dq_rel, "%r_bar", "%rd_p_peer");
    dq_rel.push("L_P2_DQ_REL_DONE:".into());
    body.splice(dq_drained..dq_drained, dq_rel);
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "bra L_P2_DQ_LOOP;".into(),
    ]);

    // ---- WG 0: Compute WG (warps 0..4, 232 regs) + Stationary dK/dV Epilogue ----
    body.extend([
        "L_P2_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 232;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
    ]);
    if !spec.softcap {
        body.extend([
            "mov.b64 %rd_scale2, {%f_scale, %f_scale};".into(),
            "mov.b64 %rd_scale_ln2, {%f_scale_ln, %f_scale_ln};".into(),
        ]);
    }
    emit_softcap_constants(&mut body, spec);
    body.extend([
        "setp.eq.u32 %p_same_cta, %r_rank, 0;".into(),
        "not.pred %p_peer_cta, %p_same_cta;".into(),
        "mad.lo.u32 %r_ds_dq_local, %r_rank, 8192, %r_smem32;".into(),
        format!("add.u32 %r_ds_dq_local, %r_ds_dq_local, {};", layout.ds_dq_off),
        "cvt.u64.u32 %rd_ds_dq_peer, %r_ds_dq_local;".into(),
        "mapa.shared::cluster.u64 %rd_ds_dq_peer, %rd_ds_dq_peer, %r_peer;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_tok, %r_kv_local_base, %r_local_row;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_s0, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_s0, %r_tmem_s0, {s0_tmem_off};"),
    ]);
    emit_smem_ld_addr(&mut body, "%r_row_swz", "0", "%r_local_row", "0", 64, 128, 128, 0, true, SwizzleMode::B128, "%r_swz");
    body.extend([
        "shl.b32 %r_swz, %r_half, 6;".into(),
        "xor.b32 %r_row_swz, %r_row_swz, %r_swz;".into(),
    ]);
    if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
        && spec.surface.output_only
        && window_size >= 2
    {
        body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 2));
    }
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_COMP_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_EPILOGUE;".into(),
    ]);
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    body.extend([
        "mad.lo.u32 %r_q_half, %r_half, 32, %r_q;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_STATS_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_tpar", false, "COMP_ST");
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_S_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_tpar", true, "COMP_S");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_st_addr, %r_turn, {KF_STATS_STAGE_BYTES}, %r_smem32;"),
        "shl.b32 %r_step_a, %r_half, 7;".into(),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
        format!("add.u32 %r_st_addr, %r_st_addr, {PAIR64Q_STATS_OFF};"),
        "mad.lo.u32 %r_tmem_s_row, %r_turn, 64, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_s_row, 32;".into(),
        "mad.lo.u32 %r_p_st_base, %r_stage, 16384, %r_smem32;".into(),
        format!("add.u32 %r_p_st_base, %r_p_st_base, {};", layout.p_t_slots_off),
    ]);
    emit_kf_64col_vis_mask(&mut body, spec, "%r_q", "%r_q_half", true);
    emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", 0, 32, ("%f_s", 0));
    emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", 0, 32, ("%f_dp", 0));
    emit_kf_stats_preload(&mut body, spec, 0);
    cute::emit_tcgen05_wait_ld(&mut body);
    for ch in 0..2u32 {
        let col_base = ch * 16;
        let cur_off = ch * 16;
        if ch > 0 {
            emit_kf_stats_preload(&mut body, spec, col_base);
        }
        for half in 0..2u32 {
            let reg_off = cur_off + half * 8;
            let col8 = col_base + half * 8;
            let skip_mask = format!("L_P2_NOMASK_{ch}_{half}");
            emit_kf_8col_alu(&mut body, spec, ex2, "%r_q_half", reg_off, col8, Some(&skip_mask));
            if half == 0 {
                emit_kf_stats_preload(&mut body, spec, col_base + 8);
            }
            for p in 0..4u32 {
                body.push(format!("cvt.rn.bf16x2.f32 %r_p{p}, %f_p{}, %f_p{};", p * 2 + 1, p * 2));
                body.push(format!("cvt.rn.bf16x2.f32 %r_ds{p}, %f_s{}, %f_s{};", reg_off + p * 2 + 1, reg_off + p * 2));
            }
            if ch == 0 && half == 0 {
                body.extend([
                    format!("setp.lt.u32 %p_first, %r_kidx, {col_stages};"),
                    "@%p_first bra L_P2_COMP_SMEM_OK;".into(),
                ]);
                emit_col_bar(&mut body, PAIR64Q_DK_COL_DONE_OFF);
                body.push("xor.b32 %r_prev_par, %r_par, 1;".into());
                wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "COMP_PE");
                body.extend([
                    "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
                    "setp.ge.u32 %p_first, %r_kidx, 2;".into(),
                    "and.pred %p_wrap, %p_wrap, %p_first;".into(),
                    "@!%p_wrap bra L_P2_COMP_CTA_FENCE;".into(),
                    "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
                ]);
                wait_off(&mut body, PAIR64Q_DQ_BAR, "%r_prev_par", true, "COMP_DQ");
                body.extend([
                    "fence.proxy.async.shared::cluster;".into(),
                    "bra L_P2_COMP_SMEM_OK;".into(),
                    "L_P2_COMP_CTA_FENCE:".into(),
                    "fence.proxy.async.shared::cta;".into(),
                    "L_P2_COMP_SMEM_OK:".into(),
                ]);
            }
            let swz_reg = if col8 == 0 {
                "%r_row_swz"
            } else {
                body.push(format!("xor.b32 %r_swz, %r_row_swz, {};", col8 * 2));
                "%r_swz"
            };
            body.extend([
                format!("add.u32 %r_p_off, %r_p_st_base, {swz_reg};"),
                "st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                "st.shared.v4.b32 [%r_p_off + 8192], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                format!("@%p_same_cta add.u32 %r_p_off, %r_ds_dq_local, {swz_reg};"),
                "@%p_same_cta st.shared.v4.b32 [%r_p_off], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                format!("@%p_peer_cta cvt.u64.u32 %rd_p_peer, {swz_reg};"),
                "@%p_peer_cta add.u64 %rd_p_peer, %rd_ds_dq_peer, %rd_p_peer;".into(),
                "@%p_peer_cta st.shared::cluster.v4.b32 [%rd_p_peer], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
            ]);
        }
    }
    // Turn 0 publishes local P_t/dS_t with zero-stall restricted cluster arrival; Turn 1 runs ONE
    // cluster proxy fence covering both CTAs' Turn-0 + Turn-1 peer `ds_dq` deposits before `p_full[1]`.
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 1;".into(),
        "@%p_wrap bra L_P2_COMP_PUB1;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_COMP_AFTER_PUB;".into(),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_P_FULL_OFF};"),
    ]);
    tc::emit_mbar_arrive_cluster_restricted(&mut body, "%r_bar", "%rd_p_peer");
    body.extend([
        "bra L_P2_COMP_AFTER_PUB;".into(),
        "L_P2_COMP_PUB1:".into(),
        "fence.proxy.async.shared::cluster;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_COMP_AFTER_PUB;".into(),
        format!("add.u32 %r_bar, %r_smem32, {};", PAIR64Q_P_FULL_OFF + 8),
        "cvt.u64.u32 %rd_p_peer, %r_bar;".into(),
        "mapa.shared::cluster.u64 %rd_p_peer, %rd_p_peer, 0;".into(),
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_p_peer];".into(),
        "L_P2_COMP_AFTER_PUB:".into(),
        "add.u32 %r_step_a, %r_kidx, 2;".into(),
        "setp.lt.u32 %p_first, %r_step_a, %r_total_turns;".into(),
        "and.pred %p_first, %p_first, %p_l0;".into(),
        "@!%p_first bra L_P2_COMP_NEXT;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_STATS_EMPTY_OFF};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "L_P2_COMP_NEXT:".into(),
        "not.pred %p_same_cta, %p_same_cta;".into(),
        "not.pred %p_peer_cta, %p_peer_cta;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
    ]);
    emit_adv_col(&mut body);
    body.extend([
        "bra L_P2_COMP_LOOP;".into(),
        "L_P2_EPILOGUE:".into(),
        "setp.gt.u32 %p_done, %r_tiles, 0;".into(),
        "@!%p_done bra L_P2_NO_WAIT_DK;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_DK_DONE_BAR, "0", true, "EP_DK");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "L_P2_NO_WAIT_DK:".into(),
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {PAIR64Q_TMEM_SLOT_OFF}];"),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dv_row, %r_tmem_dk_row, {dv_tmem_off};"),
        "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
    ]);
    emit_gradient_bases(&mut body, spec);
    emit_pair_dkv_epilogue_and_dealloc(&mut body, spec, tmem_columns, "P2");

    let mut preds = vec![
        "%p_w0", "%p_l0", "%p_role", "%p_alloc", "%p_leader", "%p_mma", "%p_mma_acc", "%p_mma_k",
        "%p_same_cta", "%p_peer_cta", "%p_done", "%p_first", "%p_wrap", "%p_acc_zero",
        "%p_acc_one", "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_mask", "%p_m2", "%p_vm", "%p_cyc",
    ];
    if spec.surface.output_only {
        preds.extend(["%p_kv_le1", "%p_any_sg"]);
    }
    let mut u32s = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_wq", "%r_local_row", "%r_half", "%r_ctarank",
        "%r_rank", "%r_peer", "%r_smem32", "%r_k_addr", "%r_kdq_addr", "%r_kdq_hi_addr",
        "%r_v_addr", "%r_q_addr", "%r_do_addr", "%r_q_col_addr", "%r_do_col_addr",
        "%r_p_addr", "%r_p_st_base", "%r_ds_dq_local", "%r_st_addr", "%r_bar",
        "%r_k_col_base", "%r_v_col_base", "%r_tma_col", "%r_load_q", "%r_tmem_row",
        "%r_tmem_dk_row", "%r_tmem_dv_row", "%r_tmem_s0", "%r_tmem_s_row",
        "%r_tmem_dp_row", "%r_tmem_dq_row", "%r_tmem_col",
        "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_local_base",
        "%r_kv_hi_base", "%r_kv_tok", "%r_seq_q", "%r_seq_kv", "%r_q0", "%r_q_end",
        "%r_q_lim", "%r_q_tiles", "%r_cyc_off", "%r_cyc_tmp", "%r_tiles", "%r_total_turns",
        "%r_kidx", "%r_pair_idx", "%r_turn", "%r_next_turn", "%r_tpar", "%r_stage",
        "%r_par", "%r_prev_par", "%r_q", "%r_q_half", "%r_q_tok", "%r_row_swz",
        "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz", "%r_vm_lo", "%r_vm_hi",
        "%r_vm_t", "%r_vm0", "%r_vm1",
    ];
    if spec.surface.output_only
        && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2)
    {
        u32s.push("%r_sg_cut");
    }
    let mut regs = surface::surface_registers(spec, &["0", "1"]);
    regs.extend(tma_atom_loop_registers());
    regs.extend(surface::causal_grid_remap_registers(causal_remap));
    regs.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::B16, &["%rh_mcast"]),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
        PtxRegDecl::bank(PtxType::B32, "%r_ds", 4),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_dk", "%r_tmem_dst", "%r_mma_s", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
        bwd_tma_u64_regs(&["%rd_dk_ptr", "%rd_dv_ptr", "%rd_ds_dq_peer", "%rd_p_peer", "%rd_vm"]),
    ]);
    regs.extend(kf_compute_f32_regs(spec.softcap, spec.keeps_tail()));
    let _ = layout.total_bytes;

    blackwell_bwd_ptx_kernel(spec, threads_per_block, Some([2, 1, 1]), false, regs, body)
}
