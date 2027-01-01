//! FA3-matched `TiledProgram` + `rime-cute` Hopper (`sm_90a`) Backward (`D ∈ {64, 128, 256}`, BF16, B128):
//! - **384 threads (`3` WGs, `setmaxnreg` `32 / 232 / 232`):**
//!   - WG 0: Warp 0 TMA loader (`K`/`V` stationary + `Q`/`dO` ring), Warp 1 async `tmap_dq` `ReduceAdd`,
//!     Warp 2 dedicated 2-stage `LSE`/`D`/`lse_tail` stager.
//!   - **`D ∈ {64, 128}` (`128K × 64Q` / `128K × 128Q`):** WG 1 (`K[0..64)`) & WG 2 (`K[64..128)`)
//!     compute `S^T`/`dP^T`, keep `P^T`/`dS^T` register-resident for RS `dV`/`dK`, transpose `dS^T -> dS`
//!     via `stmatrix.m8n8.x4.trans`, and compute disjoint halves of `dQ` (0 merge, 0 bank conflicts).
//!   - **`D = 256` (`64K × 64Q`, 5-MMA single-pass or 4-MMA two-pass `dKV`):** WG 1 owns stationary `dV`
//!     (`128` regs) + computes `S^T -> P^T` (stored bank-conflict-free in FP32 `p_f32_buf`) + RS `dV` +
//!     disjoint `dQ[0..128]`; WG 2 owns stationary `dK` (`128` regs) + simultaneously computes `dP^T -> dS^T`
//!     + RS `dK` + disjoint `dQ[128..256]` (zero duplicate `S^T`/`dP^T` across WGs, `32 KiB` `SmemOverlaySlab`
//!     for 2-half zero-conflict `tmap_dq` `ReduceAdd` inside `231,424 B`).

use rime_cute::CopyAtom;
use rime_facts::TargetSm;
use rime_schedule::ir::{LaunchVariant, RoleKind, ScalarDType, Scope};
use rime_schedule::physical_layout::{SmemRegion, SmemSlabMember};

use super::super as attn;
use super::super::tiled_core as tc;
use super::*;

const HFA3_KV_BAR: u32 = 0;
const HFA3_DQ_SMEM_FULL_BAR: u32 = 8;
const HFA3_DQ_SMEM_EMPTY_BAR: u32 = 16;
const HFA3_DQ_DONE_BAR: u32 = 24;
const HFA3_STATS_FULL_OFF: u32 = 32;  // 2 stages (32, 40)
const HFA3_STATS_EMPTY_OFF: u32 = 48; // 2 stages (48, 56)
const HFA3_Q_FULL_OFF: u32 = 64;      // up to 3 stages (64, 72, 80); D=256 (st=2) uses 80 for DQ_H1_FULL
const HFA3_DQ_H1_FULL_BAR: u32 = 80;
const HFA3_Q_EMPTY_OFF: u32 = 88;     // up to 3 stages (88, 96, 104); D=256 (st=2) uses 104 for DQ_H1_EMPTY
const HFA3_DQ_H1_EMPTY_BAR: u32 = 104;
const HFA3_SLOTS_OFF: u32 = 112;      // 12 warps x 8 B = 96 B -> [112..208)
const HFA3_STATS_OFF: u32 = 256;      // 2 x (3 * block_q * 4 B)

#[derive(Debug, Clone, Copy)]
struct HopperFa3SmemLayout {
    k_off: u32,
    v_off: u32,
    q_slots_off: u32,
    ds_off: u32,
    dq_buf_off: u32,
    q_tile_bytes: u32,
    stage_stride: u32,
    ds_bytes: u32,
    stats_stage_bytes: u32,
}

const fn hopper_fa3_hdr_bytes(block_q: u32) -> u32 {
    if block_q <= 64 { 2048 } else { 4096 }
}

const fn hopper_fa3_smem_bytes(head_cols: u32, block_q: u32, stages: u32) -> u32 {
    let hdr = hopper_fa3_hdr_bytes(block_q);
    let kv_bytes = 128 * head_cols * 2;
    let q_bytes = block_q * head_cols * 2;
    let ds_bytes = block_q * 128 * 2;
    let dq_bytes = block_q * head_cols * 4;
    hdr + 2 * kv_bytes + stages * 2 * q_bytes + 2 * ds_bytes + dq_bytes
}

/// Const physical SMEM derivation for Hopper `D=256` (`64Q × 64K`, `stages = 2`) 5-MMA single-pass
/// (`231,424 B` with `32 KiB` `SmemOverlaySlab`) or 4-MMA two-pass `dKV` (`215,040 B`).
pub(crate) const fn hopper_fa3_d256_smem(adds_dq: bool, max_smem_bytes: u32) -> Option<u32> {
    let overlay = if adds_dq { 32_768 } else { 16_384 };
    let total = 2048 + 2 * 32_768 + 2 * 65_536 + overlay;
    if total <= max_smem_bytes { Some(total) } else { None }
}

fn hopper_fa3_common_surface_ok(spec: &AttentionCodegenSpec) -> bool {
    let Ok((family, _)) = spec.tile_family() else {
        return false;
    };
    matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        && !spec.walks_keys()
        && spec.head_dim == spec.head_cols()
        && spec.value_dim == spec.value_cols()
        && matches!(spec.dtype, MmaDType::Bf16)
        && matches!(spec.swizzle, SwizzleMode::B128)
        && spec.stages >= 2
        && spec.packed_heads == 1
        && spec.makes_key_grads()
        && !spec.surface.delta
        && !spec.surface.split_grads
        && !spec.surface.bias_grads
        && spec.surface.bias.is_none()
        && spec.surface.dropout.is_none()
        && spec.surface.spans.is_none()
        && !spec.surface.fill
        && !spec.softcap
        && !spec.surface.deterministic
        && spec.surface.rope_pullback.is_none()
        && spec.surface.sinks.is_none()
}

/// Whether `spec` runs the FA3-matched `S^T`/`dP^T` RS `dV`/`dK` + disjoint-`dQ` Hopper backward path
/// (`D ∈ {64, 128}`). Returns `Some(eff_stages)` (`2` or `3`) fitting inside `allocated_smem`.
pub(super) fn hopper_fa3_bwd_for(spec: &AttentionCodegenSpec, allocated_smem: u32) -> Option<u32> {
    let (d, dv, bq, bkv) = (spec.head_cols(), spec.value_cols(), spec.block_q, spec.block_kv);
    let geom_ok = bkv == 128 && ((d == 128 && dv == 128 && bq == 64) || (d == 64 && dv == 64 && bq == 128));
    if !geom_ok || !hopper_fa3_common_surface_ok(spec) || !walk_adds_dq(spec) || !hopper_reduces_dq_spec(spec) {
        return None;
    }
    let want = spec.stages.min(3);
    if hopper_fa3_smem_bytes(d, bq, want) <= allocated_smem {
        Some(want)
    } else if hopper_fa3_smem_bytes(d, bq, 2) <= allocated_smem {
        Some(2)
    } else {
        None
    }
}

/// Whether `spec` runs the Hopper `D=256` (`64Q × 64K`, `stages >= 2`) WG1-`dV`/WG2-`dK` 5-MMA
/// single-pass (`adds_dq = true`, `231,424 B`) or 4-MMA two-pass `dKV` (`adds_dq = false`, `215,040 B`).
pub(crate) fn hopper_fa3_d256_smem_for(spec: &AttentionCodegenSpec, max_smem_bytes: u32) -> Option<u32> {
    let (d, dv, bq, bkv) = (spec.head_cols(), spec.value_cols(), spec.block_q, spec.block_kv);
    if d != 256 || dv != 256 || bq != 64 || bkv != 64 || !hopper_fa3_common_surface_ok(spec) {
        return None;
    }
    let adds_dq = walk_adds_dq(spec);
    if adds_dq && !hopper_reduces_dq_spec(spec) {
        return None;
    }
    hopper_fa3_d256_smem(adds_dq, max_smem_bytes)
}

/// Formally verifies the FA3 Hopper backward physical SMEM layout & deferred `tmap_dq` `ReduceAdd`
/// lifecycle through `TiledProgram::prepare_access` (`D ∈ {64, 128}`).
fn verify_hopper_fa3_tiled_layout(
    head_cols: u32,
    block_q: u32,
    eff_stages: u32,
    target_sm: TargetSm,
) -> HopperFa3SmemLayout {
    let (d, bq) = (u64::from(head_cols), u64::from(block_q));
    let hdr_bytes = u64::from(hopper_fa3_hdr_bytes(block_q));
    let kv_bytes = 128 * d * 2;
    let q_tile_bytes = bq * d * 2;
    let stage_stride = 2 * q_tile_bytes;
    let ds_bytes = bq * 128 * 2;
    let dq_bytes = bq * d * 4;

    let mut b = tc::TiledScheduleBuilder::new(
        format!("hopper_fa3_bwd_d{head_cols}_q{block_q}"),
        LaunchVariant::Backward,
        384,
        1,
        1,
    );
    let (k_g, v_g, q_g, do_g) = (
        b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bq, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bq, d], &["q", "d"], false),
    );
    let dq_g = b.gmem(ScalarDType::F32, vec![bq, d], &["q", "d"], true);
    let hdr_s = b.smem(ScalarDType::U32, vec![hdr_bytes / 4], &["hdr"]);
    let (k_s, v_s, qdo_s) = (
        b.smem(ScalarDType::Bf16, vec![128, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![128, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![2 * bq, d], &["qdo", "d"]),
    );
    let ds_s = b.smem(ScalarDType::Bf16, vec![2 * bq, 128], &["q", "k"]);
    let dq_s = b.smem(ScalarDType::F32, vec![bq, d], &["q", "d"]);

    let [r_ld, r_tdq, r_st, _r_idle, r_wg1, _r_wg2] = b.roles([
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Consumer, 128, Some(232)),
    ]);
    let [b_q_full, b_q_empty, b_dq_full, b_dq_empty] = b.bars([
        (Scope::Cta, 1, true),
        (Scope::Cta, 1, false),
        (Scope::Cta, 1, false),
        (Scope::Cta, 1, false),
    ]);
    let r_q = b.ring(eff_stages, stage_stride, b_q_full, b_q_empty, r_ld, r_wg1);

    b.init_all_bars(r_ld);
    b.init_hdr_and_kv(hdr_s, r_st, (k_g, k_s, kv_bytes), (v_g, v_s, kv_bytes), r_ld);
    b.loop_start(r_wg1, 2);
    b.tma_ring_load_pair(r_q, b_q_full, r_ld, (q_g, qdo_s, q_tile_bytes), (do_g, qdo_s, q_tile_bytes));
    b.bar_wait(b_q_full, r_wg1, Scope::Cta);
    b.ring_acquire(r_q, false, r_wg1);
    b.generic_store(ds_s, r_wg1);
    b.proxy_fence(r_wg1);
    b.ring_release(r_q, false, r_wg1);
    b.bar_arrive(b_q_empty, r_wg1, Scope::Cta, 0);
    b.bar_wait(b_q_empty, r_ld, Scope::Cta);
    b.generic_store(dq_s, r_wg1);
    b.proxy_fence(r_wg1);
    b.bar_arrive(b_dq_full, r_wg1, Scope::Cta, 0);
    b.bar_wait(b_dq_full, r_tdq, Scope::Cta);
    b.tma_reduce_deferred(dq_s, dq_g, dq_bytes, r_tdq);
    b.tma_bulk_wait(r_tdq, 0);
    b.bar_arrive(b_dq_empty, r_tdq, Scope::Cta, 0);
    b.bar_wait(b_dq_empty, r_wg1, Scope::Cta);
    b.loop_end(r_wg1);

    let k_off = hdr_bytes;
    let v_off = k_off + kv_bytes;
    let q_slots_off = v_off + kv_bytes;
    let ds_off = q_slots_off + u64::from(eff_stages) * stage_stride;
    let dq_buf_off = ds_off + 2 * ds_bytes;
    let slab = b.verify_slab(
        "hopper_fa3_bwd_layout",
        target_sm,
        vec![
            SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: hdr_bytes },
            SmemSlabMember { region: SmemRegion::View(k_s), byte_offset: k_off, extent: kv_bytes },
            SmemSlabMember { region: SmemRegion::View(v_s), byte_offset: v_off, extent: kv_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: q_slots_off, extent: u64::from(eff_stages) * stage_stride },
            SmemSlabMember { region: SmemRegion::View(ds_s), byte_offset: ds_off, extent: 2 * ds_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_s), byte_offset: dq_buf_off, extent: dq_bytes },
        ],
    );
    debug_assert_eq!(slab.total_bytes, hopper_fa3_smem_bytes(head_cols, block_q, eff_stages));
    HopperFa3SmemLayout {
        k_off: slab.offset(SmemRegion::View(k_s)),
        v_off: slab.offset(SmemRegion::View(v_s)),
        q_slots_off: slab.offset(SmemRegion::Ring(r_q)),
        ds_off: slab.offset(SmemRegion::View(ds_s)),
        dq_buf_off: slab.offset(SmemRegion::View(dq_s)),
        q_tile_bytes: q_tile_bytes as u32,
        stage_stride: stage_stride as u32,
        ds_bytes: ds_bytes as u32,
        stats_stage_bytes: 3 * block_q * 4,
    }
}

/// Formally verifies Hopper `D=256` (`64Q × 64K`, `stages = 2`) `SmemOverlaySlab` (`p_f32[16K] + dS[8K]`
/// overlaid with 2-half `dq_half[32K]` inside `231,424 B`, or `215,040 B` for two-pass `dKV`).
fn verify_hopper_fa3_d256_tiled_layout(adds_dq: bool, target_sm: TargetSm) -> HopperFa3SmemLayout {
    let (hdr_bytes, kv_bytes, q_tile_bytes, stage_stride) = (2048u64, 32_768u64, 32_768u64, 65_536u64);
    let mut b = tc::TiledScheduleBuilder::new("hopper_fa3_bwd_d256_q64", LaunchVariant::Backward, 384, 1, 1);
    let (k_g, v_g, q_g, do_g) = (
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["q", "d"], false),
    );
    let dq_g = b.gmem(ScalarDType::F32, vec![64, 128], &["q", "d"], true);
    let hdr_s = b.smem(ScalarDType::U32, vec![hdr_bytes / 4], &["hdr"]);
    let (k_s, v_s, qdo_s) = (
        b.smem(ScalarDType::Bf16, vec![64, 256], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, 256], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![128, 256], &["qdo", "d"]),
    );
    let p_f32_s = b.smem(ScalarDType::F32, vec![64, 64], &["k", "q"]);
    let ds_s = b.smem(ScalarDType::Bf16, vec![64, 64], &["q", "k"]);
    let dq_s = b.smem(ScalarDType::F32, vec![64, 128], &["q", "d"]);

    let [r_ld, r_tdq, r_st, _r_idle, r_wg1, r_wg2] = b.roles([
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Consumer, 128, Some(232)),
    ]);
    let [b_q_full, b_q_empty, b_p_ready, b_ds_ready, b_slab_free, b_dq0_full, b_dq0_empty, b_dq1_full, b_dq1_empty] =
        b.bars([
            (Scope::Cta, 1, true), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
            (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
            (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        ]);
    let r_q = b.ring(2, stage_stride, b_q_full, b_q_empty, r_ld, r_wg1);

    b.init_all_bars(r_ld);
    b.init_hdr_and_kv(hdr_s, r_st, (k_g, k_s, kv_bytes), (v_g, v_s, kv_bytes), r_ld);
    b.loop_start(r_wg1, 2);
    b.tma_ring_load_pair(r_q, b_q_full, r_ld, (q_g, qdo_s, q_tile_bytes), (do_g, qdo_s, q_tile_bytes));
    b.bar_wait(b_q_full, r_wg1, Scope::Cta);
    b.bar_wait(b_q_full, r_wg2, Scope::Cta);
    b.ring_acquire(r_q, false, r_wg1);
    b.generic_store(p_f32_s, r_wg1);
    b.bar_arrive(b_p_ready, r_wg1, Scope::Cta, 0);
    b.bar_wait(b_p_ready, r_wg2, Scope::Cta);
    if adds_dq {
        b.generic_store(ds_s, r_wg2);
        b.proxy_fence(r_wg2);
        b.bar_arrive(b_ds_ready, r_wg2, Scope::Cta, 0);
        b.bar_wait(b_ds_ready, r_wg1, Scope::Cta);
    }
    b.ring_release(r_q, false, r_wg1);
    b.bar_arrive(b_q_empty, r_wg1, Scope::Cta, 0);
    b.bar_wait(b_q_empty, r_ld, Scope::Cta);
    b.bar_arrive(b_slab_free, r_wg2, Scope::Cta, 0);
    b.bar_wait(b_slab_free, r_wg1, Scope::Cta);
    if adds_dq {
        b.generic_store(dq_s, r_wg1);
        b.proxy_fence(r_wg1);
        b.bar_arrive(b_dq0_full, r_wg1, Scope::Cta, 0);
        b.bar_wait(b_dq0_full, r_tdq, Scope::Cta);
        b.tma_reduce_deferred(dq_s, dq_g, 32_768, r_tdq);
        b.tma_bulk_wait(r_tdq, 0);
        b.bar_arrive(b_dq0_empty, r_tdq, Scope::Cta, 0);
        b.bar_wait(b_dq0_empty, r_wg2, Scope::Cta);
        b.generic_store(dq_s, r_wg2);
        b.proxy_fence(r_wg2);
        b.bar_arrive(b_dq1_full, r_wg2, Scope::Cta, 0);
        b.bar_wait(b_dq1_full, r_tdq, Scope::Cta);
        b.tma_reduce_deferred(dq_s, dq_g, 32_768, r_tdq);
        b.tma_bulk_wait(r_tdq, 0);
        b.bar_arrive(b_dq1_empty, r_tdq, Scope::Cta, 0);
        b.bar_wait(b_dq1_empty, r_wg1, Scope::Cta);
    }
    b.loop_end(r_wg1);

    let (k_off, v_off, q_slots_off) = (hdr_bytes, hdr_bytes + kv_bytes, hdr_bytes + 2 * kv_bytes);
    let overlay_off = q_slots_off + 2 * stage_stride;
    let mut members = vec![
        SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: hdr_bytes },
        SmemSlabMember { region: SmemRegion::View(k_s), byte_offset: k_off, extent: kv_bytes },
        SmemSlabMember { region: SmemRegion::View(v_s), byte_offset: v_off, extent: kv_bytes },
        SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: q_slots_off, extent: 2 * stage_stride },
        SmemSlabMember { region: SmemRegion::View(p_f32_s), byte_offset: overlay_off, extent: 16_384 },
    ];
    if adds_dq {
        members.push(SmemSlabMember { region: SmemRegion::View(ds_s), byte_offset: overlay_off + 16_384, extent: 8_192 });
        members.push(SmemSlabMember { region: SmemRegion::View(dq_s), byte_offset: overlay_off, extent: 32_768 });
    }
    let slab = b.verify_slab("hopper_fa3_d256_overlay", target_sm, members);
    debug_assert_eq!(Some(slab.total_bytes), hopper_fa3_d256_smem(adds_dq, slab.max_smem_bytes));
    HopperFa3SmemLayout {
        k_off: slab.offset(SmemRegion::View(k_s)),
        v_off: slab.offset(SmemRegion::View(v_s)),
        q_slots_off: slab.offset(SmemRegion::Ring(r_q)),
        ds_off: if adds_dq { slab.offset(SmemRegion::View(ds_s)) } else { overlay_off as u32 },
        dq_buf_off: overlay_off as u32,
        q_tile_bytes: q_tile_bytes as u32,
        stage_stride: stage_stride as u32,
        ds_bytes: 8_192,
        stats_stage_bytes: 3 * 64 * 4,
    }
}

/// Shared Hopper FA3 prologue (thread coords, KV grid/heads, mbarriers, `emit_tile_count`, WG0/1/2 dispatch).
fn emit_hfa3_prologue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    causal_remap: bool,
    block_kv: u32,
    mbar_inits: &[(u32, u32)],
) {
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_wg, %r_tid, 7;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    emit_bwd_kv_grid_and_heads(body, spec, causal_remap, block_kv);
    tc::emit_mbar_init_table(body, "%p_w0", "%r_smem32", mbar_inits);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
    ]);
    emit_tile_count(body, spec, 384, HFA3_SLOTS_OFF);
    body.extend([
        "setp.ne.u32 %p_prod, %r_wg, 0;".into(),
        "@%p_prod bra L_HFA3_CONS;".into(),
        "setmaxnreg.dec.sync.aligned.u32 32;".into(),
        "setp.eq.u32 %p_prod, %r_warp, 0;".into(),
        "@%p_prod bra L_HFA3_LOAD;".into(),
        "setp.eq.u32 %p_prod, %r_warp, 1;".into(),
        "@%p_prod bra L_HFA3_TMA_DQ;".into(),
        "setp.eq.u32 %p_prod, %r_warp, 2;".into(),
        "@%p_prod bra L_HFA3_STATS;".into(),
        "ret;".into(),
    ]);
}

/// Shared Producer Warp 0 `Q+dO` TMA ring loop (`eff_stages`-deep).
fn emit_hfa3_load_q_loop(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    lay: HopperFa3SmemLayout,
    eff_stages: u32,
    walk_order: TileWalkOrder,
) {
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_HFA3_PEXIT;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_HFA3_LD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_HFA3_PEXIT;".into(),
    ]);
    if spec.most_tiles() > eff_stages {
        body.extend([
            format!("setp.lt.u32 %p_done, %r_kidx, {eff_stages};"),
            "@%p_done bra L_HFA3_LD_GO;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {HFA3_Q_EMPTY_OFF};"),
            "xor.b32 %r_parity, %r_par, 1;".into(),
        ]);
        tc::emit_mbar_wait(body, "L_HFA3_W_LD_QE", "%p_done", "%r_bar", "%r_parity", Scope::Cta);
        body.push("L_HFA3_LD_GO:".into());
    }
    emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
    emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_stage, {}, %r_smem32;", lay.stage_stride),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", lay.q_tile_bytes),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_Q_FULL_OFF};"),
    ]);
    emit_tma_expect_tx(body, "%r_bar", lay.stage_stride, false);
    emit_tma_tile_atoms_copy(
        body, (MmaDType::Bf16, SwizzleMode::B128), (spec.head_cols(), spec.block_q),
        ("%r_q_addr", "%rd_tmap_q"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::Load("%r_bar"),
    );
    emit_tma_tile_atoms_copy(
        body, (MmaDType::Bf16, SwizzleMode::B128), (spec.head_cols(), spec.block_q),
        ("%r_do_addr", "%rd_tmap_do"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::Load("%r_bar"),
    );
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(body, eff_stages, "%r_stage", "%r_par");
    body.push("bra L_HFA3_LD_LOOP;".into());
}

/// Shared Producer Warp 2 2-stage `LSE` / `D` / `lse_tail` stager loop.
fn emit_hfa3_stats_warp(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    lay: HopperFa3SmemLayout,
    walk_order: TileWalkOrder,
) {
    let bq = spec.block_q;
    let chunks = bq / 32;
    let vec_bytes = bq * 4;
    body.extend([
        "L_HFA3_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_HFA3_PEXIT;".into(),
    ]);
    emit_kf_stats_bases(body, spec);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "L_HFA3_ST_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_HFA3_PEXIT;".into(),
        "and.b32 %r_stage, %r_kidx, 1;".into(),
    ]);
    if spec.most_tiles() > 2 {
        body.extend([
            "setp.lt.u32 %p_done, %r_kidx, 2;".into(),
            "@%p_done bra L_HFA3_ST_GO;".into(),
            "sub.u32 %r_step_a, %r_kidx, 2;".into(),
            "shr.u32 %r_par, %r_step_a, 1;".into(),
            "and.b32 %r_par, %r_par, 1;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_EMPTY_OFF};"),
        ]);
        tc::emit_mbar_wait(body, "L_HFA3_W_ST_E", "%p_done", "%r_bar", "%r_par", Scope::Cta);
        body.push("L_HFA3_ST_GO:".into());
    }
    emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        format!("mad.lo.u32 %r_st_addr, %r_stage, {}, %r_smem32;", lay.stats_stage_bytes),
        format!("add.u32 %r_st_addr, %r_st_addr, {HFA3_STATS_OFF};"),
        "shl.b32 %r_step_a, %r_lane, 2;".into(),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
    ]);
    for c in 0..chunks {
        body.push("add.u32 %r_q_tok, %r_q, %r_lane;".into());
        if c > 0 {
            body.push(format!("add.u32 %r_q_tok, %r_q_tok, {};", c * 32));
        }
        body.extend([
            "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            format!("mov.f32 %f_st_lse{c}, 0f00000000;"),
            format!("mov.f32 %f_st_d{c}, 0f00000000;"),
        ]);
        if spec.keeps_tail() {
            body.push(format!("mov.f32 %f_st_lt{c}, 0f00000000;"));
        }
        body.push(format!("@!%p_in_q bra L_HFA3_STSK_{c};"));
        surface::emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
        body.extend([
            "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
            format!("ld.global.f32 %f_st_lse{c}, [%rd_ptr];"),
            "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
            format!("ld.global.f32 %f_st_d{c}, [%rd_ptr];"),
        ]);
        if spec.keeps_tail() {
            body.extend([
                "add.u64 %rd_ptr, %rd_lse_tail, %rd_off;".into(),
                format!("ld.global.f32 %f_st_lt{c}, [%rd_ptr];"),
            ]);
        }
        body.push(format!("L_HFA3_STSK_{c}:"));
    }
    for c in 0..chunks {
        emit_normalize_lse(body, &format!("%f_st_lse{c}"), "%p_m2");
        let off = c * 128;
        body.extend([
            format!("neg.f32 %f_st_lse{c}, %f_st_lse{c};"),
            format!("neg.f32 %f_st_d{c}, %f_st_d{c};"),
            format!("st.shared.f32 [%r_st_addr + {off}], %f_st_lse{c};"),
            format!("st.shared.f32 [%r_st_addr + {}], %f_st_d{c};", vec_bytes + off),
        ]);
        if spec.keeps_tail() {
            body.extend([
                format!("neg.f32 %f_st_lt{c}, %f_st_lt{c};"),
                format!("st.shared.f32 [%r_st_addr + {}], %f_st_lt{c};", 2 * vec_bytes + off),
            ]);
        }
    }
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_FULL_OFF};"),
        "bar.warp.sync 0xffffffff;".into(),
        "@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_HFA3_ST_LOOP;".into(),
    ]);
}

/// Shared `stmatrix.m8n8.x4.trans` B128 lane offset `%r_stm_base` for `[block_q, 64_k]`.
fn emit_hfa3_stm_base(body: &mut Vec<String>) {
    body.extend([
        "shr.u32 %r_stm_q, %r_lane, 4;".into(),
        "shl.b32 %r_stm_q, %r_stm_q, 3;".into(),
        "and.b32 %r_step_a, %r_lane, 7;".into(),
        "or.b32 %r_stm_q, %r_stm_q, %r_step_a;".into(),
        "shr.u32 %r_stm_k, %r_lane, 3;".into(),
        "and.b32 %r_stm_k, %r_stm_k, 1;".into(),
        "shl.b32 %r_stm_k, %r_stm_k, 4;".into(),
        "shl.b32 %r_step_a, %r_wrow, 5;".into(),
        "or.b32 %r_stm_k, %r_stm_k, %r_step_a;".into(),
        "and.b32 %r_step_a, %r_stm_q, 7;".into(),
        "shl.b32 %r_step_a, %r_step_a, 4;".into(),
        "xor.b32 %r_stm_k, %r_stm_k, %r_step_a;".into(),
        "shl.b32 %r_stm_base, %r_stm_q, 7;".into(),
        "add.u32 %r_stm_base, %r_stm_base, %r_stm_k;".into(),
        "shl.b32 %r_q_col_off, %r_col_lane, 3;".into(),
    ]);
}

/// Shared `S^T = K @ Q^T` / `dP^T = V @ dO^T` (`M=64, N=block_q, K=head_cols`) SS WGMMA emitter.
fn emit_hfa3_ss_st(
    body: &mut Vec<String>,
    head_cols: u32,
    block_q: u32,
    km_desc_hi: &str,
    a_reg: &str,
    b_reg: &str,
    acc_prefix: &str,
) {
    let sq_atom = cute::MmaAtom::wgmma(cute::MmaOperandType::Bf16, block_q, 16);
    cute::emit_wgmma_fence(body);
    let (mut prev_a, mut prev_b) = (None, None);
    for s in 0..(head_cols / 16) {
        let a_off = tma_atom_subtile_offset(64, 128, 32, s);
        let b_off = tma_atom_subtile_offset(block_q, 128, 32, s);
        attn::emit_smem_desc_step(body, ("%rd_desc_a", km_desc_hi), (a_reg, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
        attn::emit_smem_desc_step(body, ("%rd_desc_b", km_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
        prev_a = Some(a_off);
        prev_b = Some(b_off);
        cute::emit_wgmma_atom(
            body, sq_atom, MmaDType::Bf16,
            cute::WgmmaA::SmemDesc("%rd_desc_a"), "%rd_desc_b", acc_prefix, 0, s > 0, false, false,
        );
    }
    cute::emit_wgmma_commit(body);
}

/// Emits whole-tile unmasked predicate `%p_whole` for a 64-key × `block_q`-query tile.
fn emit_hfa3_whole_tile_pred(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv_wg_reg: &str) {
    body.extend([
        format!("add.u32 %r_step_a, {kv_wg_reg}, 63;"),
        "setp.lt.u32 %p_whole, %r_step_a, %r_seq_kv;".into(),
        format!("add.u32 %r_step_b, %r_q, {};", spec.block_q - 1),
        "setp.lt.u32 %p_m2, %r_step_b, %r_seq_q;".into(),
        "and.pred %p_whole, %p_whole, %p_m2;".into(),
    ]);
    match spec.walk_mask() {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.extend([
                "setp.le.u32 %p_m2, %r_step_a, %r_q;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
            ]);
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.extend([
                "setp.le.u32 %p_m2, %r_step_a, %r_q;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
                format!("add.u32 %r_step_a, {kv_wg_reg}, {window_size};"),
                "setp.lt.u32 %p_m2, %r_step_b, %r_step_a;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
            ]);
        }
    }
}

/// Shared Phase 1 (`S^T -> P^T`, pack BF16 `%r_p`, scale `%f_s *= %f_scale_ln`).
fn emit_hfa3_phase1(body: &mut Vec<String>, spec: &AttentionCodegenSpec, ex2: &str, kv_wg_reg: &str) {
    let block_q = spec.block_q;
    let vec_bytes = block_q * 4;
    let s_groups = block_q / 8;
    let s_regs = s_groups * 4;
    let emit_body = |body: &mut Vec<String>, masked: bool| {
        for g in 0..s_groups {
            let r0 = g * 4;
            let off = g * 32;
            body.push(format!("ld.shared.v2.f32 {{%f_l0, %f_l1}}, [%r_st_addr + {off}];"));
            if spec.keeps_tail() {
                body.push(format!("ld.shared.v2.f32 {{%f_lt0, %f_lt1}}, [%r_st_addr + {}];", 2 * vec_bytes + off));
            }
            for (i, lse_r, lt_r, k_reg, col_d) in [
                (r0, "%f_l0", "%f_lt0", "%r_kv_tok0", 0u32),
                (r0 + 1, "%f_l1", "%f_lt1", "%r_kv_tok0", 1),
                (r0 + 2, "%f_l0", "%f_lt0", "%r_kv_tok1", 0),
                (r0 + 3, "%f_l1", "%f_lt1", "%r_kv_tok1", 1),
            ] {
                body.push(format!("fma.rn.f32 %f_s{i}, %f_s{i}, %f_scale, {lse_r};"));
                if spec.keeps_tail() {
                    body.push(format!("add.f32 %f_s{i}, %f_s{i}, {lt_r};"));
                }
                body.push(format!("{ex2} %f_s{i}, %f_s{i};"));
                if masked {
                    body.extend([
                        "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                        format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                        "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                        format!("setp.lt.u32 %p_mask, {k_reg}, %r_seq_kv;"),
                        "setp.lt.u32 %p_m2, %r_q_tok, %r_seq_q;".into(),
                        "and.pred %p_mask, %p_mask, %p_m2;".into(),
                    ]);
                    match spec.walk_mask() {
                        AttentionMask::Full => {}
                        AttentionMask::Causal => {
                            body.extend([
                                format!("setp.le.u32 %p_m2, {k_reg}, %r_q_tok;"),
                                "and.pred %p_mask, %p_mask, %p_m2;".into(),
                            ]);
                        }
                        AttentionMask::SlidingWindow { window_size } => {
                            body.extend([
                                format!("setp.le.u32 %p_m2, {k_reg}, %r_q_tok;"),
                                "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                format!("sub.u32 %r_step_a, %r_q_tok, {k_reg};"),
                                format!("setp.lt.u32 %p_m2, %r_step_a, {window_size};"),
                                "and.pred %p_mask, %p_mask, %p_m2;".into(),
                            ]);
                        }
                    }
                    body.push(format!("selp.f32 %f_s{i}, %f_s{i}, 0f00000000, %p_mask;"));
                }
            }
        }
    };
    emit_hfa3_whole_tile_pred(body, spec, kv_wg_reg);
    body.push("@!%p_whole bra L_HFA3_P1_MASK;".into());
    emit_body(body, false);
    body.extend(["bra L_HFA3_P1_PACK;".into(), "L_HFA3_P1_MASK:".into()]);
    emit_body(body, true);
    body.push("L_HFA3_P1_PACK:".into());
    for qb in 0..(block_q / 16) {
        let (r0, r1) = (qb * 8, qb * 8 + 4);
        let p0 = qb * 4;
        body.extend([
            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{r0};", p0, r0 + 1),
            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", p0 + 1, r0 + 3, r0 + 2),
            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{r1};", p0 + 2, r1 + 1),
            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", p0 + 3, r1 + 3, r1 + 2),
        ]);
    }
    for i in 0..s_regs {
        body.push(format!("mul.f32 %f_s{i}, %f_s{i}, %f_scale_ln;"));
    }
}

/// Shared Phase 2 (`dP^T -> dS^T` from `%f_s` = `P^T * scale_ln` and `%f_dp` -> packs `%r_ds`
/// and optionally transposes into `ds_dst_reg` via `stmatrix.m8n8.x4.trans`).
fn emit_hfa3_phase2(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    ds_dst_reg: Option<&str>,
) {
    let block_q = spec.block_q;
    let vec_bytes = block_q * 4;
    let s_groups = block_q / 8;
    for g in 0..s_groups {
        let r0 = g * 4;
        let off = vec_bytes + g * 32;
        body.push(format!("ld.shared.v2.f32 {{%f_l0, %f_l1}}, [%r_st_addr + {off}];"));
        for (i, d_r, col_d) in [
            (r0, "%f_l0", 0u32), (r0 + 1, "%f_l1", 1),
            (r0 + 2, "%f_l0", 0), (r0 + 3, "%f_l1", 1),
        ] {
            body.push(format!("add.f32 %f_dp{i}, %f_dp{i}, {d_r};"));
            if spec.surface.output_only {
                let skip = format!("L_HFA3_SG_{g}_{i}");
                body.push(format!("@%p_whole bra {skip};"));
                match spec.walk_mask() {
                    AttentionMask::Full => body.push(format!("@%p_kv_le1 mov.f32 %f_dp{i}, 0f00000000;")),
                    AttentionMask::Causal => {
                        body.extend([
                            "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                            format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                            "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                            "setp.eq.u32 %p_m2, %r_q_tok, 0;".into(),
                            "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                            format!("@%p_m2 mov.f32 %f_dp{i}, 0f00000000;"),
                        ]);
                    }
                    AttentionMask::SlidingWindow { window_size: 1 } => body.push(format!("mov.f32 %f_dp{i}, 0f00000000;")),
                    AttentionMask::SlidingWindow { .. } => {
                        body.extend([
                            "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                            format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                            "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                            "setp.eq.u32 %p_m2, %r_q_tok, 0;".into(),
                            "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                            "setp.ge.u32 %p_mask, %r_q_tok, %r_sg_cut;".into(),
                            "or.pred %p_m2, %p_m2, %p_mask;".into(),
                            format!("@%p_m2 mov.f32 %f_dp{i}, 0f00000000;"),
                        ]);
                    }
                }
                body.push(format!("{skip}:"));
            }
            body.extend([
                format!("setp.eq.f32 %p_m2, %f_s{i}, 0f00000000;"),
                format!("mul.f32 %f_dp{i}, %f_s{i}, %f_dp{i};"),
                format!("selp.f32 %f_dp{i}, 0f00000000, %f_dp{i}, %p_m2;"),
            ]);
        }
    }
    for qb in 0..(block_q / 16) {
        let (r0, r1) = (qb * 8, qb * 8 + 4);
        let d0 = qb * 4;
        let (s0, s1, s2, s3) = (
            format!("%r_ds{d0}"), format!("%r_ds{}", d0 + 1),
            format!("%r_ds{}", d0 + 2), format!("%r_ds{}", d0 + 3),
        );
        body.extend([
            format!("cvt.rn.bf16x2.f32 {s0}, %f_dp{}, %f_dp{r0};", r0 + 1),
            format!("cvt.rn.bf16x2.f32 {s1}, %f_dp{}, %f_dp{};", r0 + 3, r0 + 2),
            format!("cvt.rn.bf16x2.f32 {s2}, %f_dp{}, %f_dp{r1};", r1 + 1),
            format!("cvt.rn.bf16x2.f32 {s3}, %f_dp{}, %f_dp{};", r1 + 3, r1 + 2),
        ]);
        if let Some(dst_reg) = ds_dst_reg {
            if qb == 0 {
                body.push(format!("add.u32 %r_p_off, {dst_reg}, %r_stm_base;"));
            } else {
                body.extend([
                    format!("add.u32 %r_p_off, %r_stm_base, {};", qb * 2048),
                    format!("add.u32 %r_p_off, {dst_reg}, %r_p_off;"),
                ]);
            }
            cute::emit_stmatrix(
                body,
                CopyAtom::StMatrix { matrices: 4, transpose: true },
                "%r_p_off",
                &[&s0, &s1, &s2, &s3],
            );
        }
    }
}

/// Shared consumer loop preamble: wait `Q_FULL[stage]`, compute `Q`/`dO` SMEM addrs, issue `S^T` or
/// `dP^T`, wait `STATS_FULL[st_stage]`, wait WGMMA group `wait_n`, and compute `%r_st_addr`.
#[allow(clippy::too_many_arguments)]
fn emit_hfa3_loop_head(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    lay: HopperFa3SmemLayout,
    walk_order: TileWalkOrder,
    tag: &str,
    wait_n: u32,
    mut emit_mma: impl FnMut(&mut Vec<String>),
) {
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_Q_FULL_OFF};"),
    ]);
    tc::emit_mbar_wait(body, &format!("L_HFA3_W_{tag}_QF"), "%p_done", "%r_bar", "%r_par", Scope::Cta);
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_stage, {}, %r_smem32;", lay.stage_stride),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", lay.q_tile_bytes),
    ]);
    emit_mma(body);
    emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        "and.b32 %r_st_stage, %r_kidx, 1;".into(),
        "shr.u32 %r_st_par, %r_kidx, 1;".into(),
        "and.b32 %r_st_par, %r_st_par, 1;".into(),
        "mad.lo.u32 %r_bar, %r_st_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_FULL_OFF};"),
    ]);
    tc::emit_mbar_wait(body, &format!("L_HFA3_W_{tag}_ST"), "%p_done", "%r_bar", "%r_st_par", Scope::Cta);
    cute::emit_wgmma_wait(body, wait_n);
    body.extend([
        format!("mad.lo.u32 %r_st_addr, %r_st_stage, {}, %r_smem32;", lay.stats_stage_bytes),
        format!("add.u32 %r_st_addr, %r_st_addr, {HFA3_STATS_OFF};"),
        "add.u32 %r_st_addr, %r_st_addr, %r_q_col_off;".into(),
    ]);
}

/// Shared Producer Warp 0 stationary K/V load entry + `eff_stages`-deep `Q+dO` ring loop.
fn emit_hfa3_load_warp(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    lay: HopperFa3SmemLayout,
    eff_stages: u32,
    walk_order: TileWalkOrder,
    kv_64_halves: u32,
) {
    let head_cols = spec.head_cols();
    let half_bytes = 64 * head_cols * 2;
    body.extend([
        "L_HFA3_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_HFA3_PEXIT;".into(),
    ]);
    emit_elected_tma_issue(body, "%p_done", "L_HFA3_KV_LD", true, |body| {
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        body.extend([
            format!("add.u32 %r_bar, %r_smem32, {HFA3_KV_BAR};"),
            format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
            format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
        ]);
        if kv_64_halves == 2 {
            body.push("add.u32 %r_kv_hi, %r_kv_base, 64;".into());
        }
        emit_tma_expect_tx(body, "%r_bar", 2 * kv_64_halves * half_bytes, false);
        for h in 0..kv_64_halves {
            let row_r = if h == 0 { "%r_kv_base" } else { "%r_kv_hi" };
            if h > 0 {
                body.extend([
                    format!("add.u32 %r_k_addr, %r_k_addr, {half_bytes};"),
                    format!("add.u32 %r_v_addr, %r_v_addr, {half_bytes};"),
                ]);
            }
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
                ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, row_r, "%r_bid_kv", "%r_kv_head"),
                TmaCopy::Load("%r_bar"),
            );
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
                ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, row_r, "%r_bid_kv", "%r_kv_head"),
                TmaCopy::Load("%r_bar"),
            );
        }
    });
    emit_hfa3_load_q_loop(body, spec, lay, eff_stages, walk_order);
}

/// Shared Producer Warp 1 async `tmap_dq` TMA ReduceAdd loop (`1` whole tile or `2` 128-col halves).
fn emit_hfa3_tma_dq_warp(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    lay: HopperFa3SmemLayout,
    walk_order: TileWalkOrder,
    halves: &[(u32, u32, Option<u32>, u32, &str)],
) {
    body.push("L_HFA3_TMA_DQ:".into());
    if halves.is_empty() {
        body.extend(["L_HFA3_PEXIT:".into(), "ret;".into()]);
        return;
    }
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_HFA3_PEXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_HFA3_TDQ_DONE;".into(),
        "mov.u64 %rd_tmap_dq, tmap_dq;".into(),
        "cvta.param.u64 %rd_tmap_dq, %rd_tmap_dq;".into(),
        format!("add.u32 %r_dq_buf, %r_smem32, {};", lay.dq_buf_off),
        "mov.u32 %r_kidx, 0;".into(),
        "L_HFA3_TDQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_HFA3_TDQ_DONE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    let bq = spec.block_q;
    if halves.len() > 1 {
        emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    }
    for &(full_bar, empty_bar, col_off, cols, tag) in halves {
        tc::emit_mbar_wait_off(body, &format!("L_HFA3_TDQ_{tag}"), "%p_done", "%r_smem32", full_bar, "%r_bar", "%r_par", Scope::Cta);
        if halves.len() == 1 {
            emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        }
        let col_reg = col_off.map(|c| {
            body.push(format!("mov.u32 %r_dq_col_off, {c};"));
            "%r_dq_col_off"
        });
        emit_tma_tile_atoms_offset(
            body, MmaDType::Tf32, SwizzleMode::B128, cols, (bq, bq, bq),
            "%r_dq_buf", "%rd_tmap_dq", col_reg, "%r_tma_col",
            surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"), TmaCopy::ReduceAdd,
        );
        body.extend([
            "cp.async.bulk.commit_group;".into(),
            "cp.async.bulk.wait_group.read 0;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {empty_bar}];"),
        ]);
    }
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_HFA3_TDQ_LOOP;".into(),
        "L_HFA3_TDQ_DONE:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {HFA3_DQ_DONE_BAR}];"),
        "L_HFA3_PEXIT:".into(),
        "ret;".into(),
    ]);
}

/// Shared consumer WG entry (`setmaxnreg 232`, `wg_idx`, `wrow`, `group`, `col_lane`, `local_k`).
fn emit_hfa3_cons_entry(body: &mut Vec<String>) {
    body.extend([
        "L_HFA3_CONS:".into(),
        "setmaxnreg.inc.sync.aligned.u32 232;".into(),
        "sub.u32 %r_wg_idx, %r_wg, 1;".into(),
        "and.b32 %r_wrow, %r_warp, 3;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_k, %r_wrow, 16, %r_group;".into(),
    ]);
}

/// Builds the FA3-matched Hopper (`sm_90a`) backward kernel (`D ∈ {64, 128}`, BF16, B128, `384t`).
pub(super) fn build_hopper_fa3_bwd_kernel(spec: &AttentionCodegenSpec, eff_stages: u32) -> PtxKernel {
    let head_cols = spec.head_cols();
    let block_q = spec.block_q;
    let lay = verify_hopper_fa3_tiled_layout(head_cols, block_q, eff_stages, spec.target_sm);
    let walk_order = TileWalkOrder::of(spec);
    let causal_remap = can_causal_bwd_grid_remap(spec);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let s_regs = (block_q / 8) * 4;
    let dkv_regs = head_cols / 2;
    let p_words = block_q / 4;

    let (km_lbo, km_sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
    let km_desc_hi = format!("{:#018x}", encode_smem_matrix_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128));
    let (mn64_lbo, mn64_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64);
    let mn64_desc_hi = format!("{:#018x}", encode_smem_matrix_desc(0, mn64_lbo, mn64_sbo, 0, SwizzleMode::B128));
    let dq_atom = cute::MmaAtom::wgmma(cute::MmaOperandType::Bf16, 64, 16);

    let mut body: Vec<String> = Vec::with_capacity(512);
    let mut mbar_inits = vec![
        (HFA3_KV_BAR, 1u32),
        (HFA3_DQ_SMEM_FULL_BAR, 8),
        (HFA3_DQ_SMEM_EMPTY_BAR, 1),
        (HFA3_DQ_DONE_BAR, 1),
        (HFA3_STATS_FULL_OFF, 1),
        (HFA3_STATS_FULL_OFF + 8, 1),
        (HFA3_STATS_EMPTY_OFF, 8),
        (HFA3_STATS_EMPTY_OFF + 8, 8),
    ];
    for st in 0..eff_stages {
        mbar_inits.push((HFA3_Q_FULL_OFF + st * 8, 1));
        mbar_inits.push((HFA3_Q_EMPTY_OFF + st * 8, 8));
    }
    emit_hfa3_prologue(&mut body, spec, causal_remap, 128, &mbar_inits);

    let raw_kv_half = 64 * head_cols * 2;
    emit_hfa3_load_warp(&mut body, spec, lay, eff_stages, walk_order, 2);
    emit_hfa3_tma_dq_warp(
        &mut body, spec, lay, walk_order,
        &[(HFA3_DQ_SMEM_FULL_BAR, HFA3_DQ_SMEM_EMPTY_BAR, None, head_cols, "F")],
    );
    emit_hfa3_stats_warp(&mut body, spec, lay, walk_order);

    // ---- Consumers: WG 1 (`K[0..64)`) & WG 2 (`K[64..128)`), 232 regs ----
    let ds_half_bytes = block_q * 128;
    emit_hfa3_cons_entry(&mut body);
    body.extend([
        "mad.lo.u32 %r_kv_wg_base, %r_wg_idx, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_tok0, %r_kv_wg_base, %r_local_k;".into(),
        "add.u32 %r_kv_tok1, %r_kv_tok0, 8;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_wg_idx, {raw_kv_half}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.k_off),
        format!("mad.lo.u32 %r_v_addr, %r_wg_idx, {raw_kv_half}, %r_smem32;"),
        format!("add.u32 %r_v_addr, %r_v_addr, {};", lay.v_off),
        format!("add.u32 %r_dq_buf, %r_smem32, {};", lay.dq_buf_off),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        if head_cols == 128 {
            "mad.lo.u32 %r_k_dq0, %r_wg_idx, 8192, %r_smem32;".into()
        } else {
            "mov.u32 %r_k_dq0, %r_smem32;".into()
        },
        format!("add.u32 %r_k_dq0, %r_k_dq0, {};", lay.k_off),
        format!("add.u32 %r_k_dq1, %r_k_dq0, {raw_kv_half};"),
        if block_q == 128 {
            "mad.lo.u32 %r_local_q, %r_wg_idx, 64, %r_local_k;".into()
        } else {
            "mov.u32 %r_local_q, %r_local_k;".into()
        },
    ]);
    emit_hfa3_stm_base(&mut body);
    for i in 0..dkv_regs {
        body.push(format!("mov.f32 %f_dk{i}, 0f00000000;"));
        body.push(format!("mov.f32 %f_dv{i}, 0f00000000;"));
    }
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 1));
        }
    }
    body.extend([
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_HFA3_EPILOGUE;".into(),
    ]);
    tc::emit_mbar_wait_off(&mut body, "L_HFA3_W_CONS_KV", "%p_done", "%r_smem32", HFA3_KV_BAR, "%r_bar", "0", Scope::Cta);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_HFA3_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_HFA3_EPILOGUE;".into(),
    ]);
    emit_hfa3_loop_head(&mut body, spec, lay, walk_order, "CONS", 1, |body| {
        emit_hfa3_ss_st(body, head_cols, block_q, &km_desc_hi, "%r_k_addr", "%r_q_addr", "%f_s");
        emit_hfa3_ss_st(body, head_cols, block_q, &km_desc_hi, "%r_v_addr", "%r_do_addr", "%f_dp");
    });
    emit_hfa3_phase1(&mut body, spec, ex2, "%r_kv_wg_base");
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (head_cols, block_q), SwizzleMode::B128, "%r_do_addr", "%r_p", "%f_dv", true);
    cute::emit_wgmma_wait(&mut body, 1);
    body.extend([
        format!("mad.lo.u32 %r_ds_slot, %r_st_stage, {}, %r_smem32;", lay.ds_bytes),
        format!("add.u32 %r_ds_slot, %r_ds_slot, {};", lay.ds_off),
        format!("mad.lo.u32 %r_ds_wg, %r_wg_idx, {ds_half_bytes}, %r_ds_slot;"),
    ]);
    emit_hfa3_phase2(&mut body, spec, Some("%r_ds_wg"));
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (head_cols, block_q), SwizzleMode::B128, "%r_q_addr", "%r_ds", "%f_dk", true);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "barrier.sync 1, 256;".into(),
        if block_q == 128 {
            "mad.lo.u32 %r_ds_a0, %r_wg_idx, 8192, %r_ds_slot;".into()
        } else {
            "mov.u32 %r_ds_a0, %r_ds_slot;".into()
        },
        format!("add.u32 %r_ds_a1, %r_ds_a0, {ds_half_bytes};"),
    ]);
    // Disjoint 64-row × 64-col SS `dQ` (`M=64, N=64, K=128`).
    cute::emit_wgmma_fence(&mut body);
    for half in 0..2u32 {
        let (ds_r, k_r) = if half == 0 { ("%r_ds_a0", "%r_k_dq0") } else { ("%r_ds_a1", "%r_k_dq1") };
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..4u32 {
            let (a_off, b_off) = (s * 32, s * 2048);
            attn::emit_smem_desc_step(&mut body, ("%rd_desc_a", &km_desc_hi), (ds_r, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
            attn::emit_smem_desc_step(&mut body, ("%rd_desc_b", &mn64_desc_hi), (k_r, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(a_off);
            prev_b = Some(b_off);
            cute::emit_wgmma_atom(
                &mut body, dq_atom, MmaDType::Bf16,
                cute::WgmmaA::SmemDesc("%rd_desc_a"), "%rd_desc_b", "%f_dq", 0, half > 0 || s > 0, false, true,
            );
        }
    }
    cute::emit_wgmma_commit(&mut body);
    cute::emit_wgmma_wait(&mut body, 1);
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_HFA3_REL_DONE;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_Q_EMPTY_OFF};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "mad.lo.u32 %r_bar, %r_st_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_EMPTY_OFF};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "L_HFA3_REL_DONE:".into(),
    ]);
    cute::emit_wgmma_wait(&mut body, 0);
    if spec.most_tiles() > 1 {
        body.extend([
            "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
            "@%p_done bra L_HFA3_DQ_GO;".into(),
            "sub.u32 %r_step_a, %r_kidx, 1;".into(),
            "and.b32 %r_step_a, %r_step_a, 1;".into(),
        ]);
        tc::emit_mbar_wait_off(&mut body, "L_HFA3_W_CONS_DQE", "%p_done", "%r_smem32", HFA3_DQ_SMEM_EMPTY_BAR, "%r_bar", "%r_step_a", Scope::Cta);
        body.push("L_HFA3_DQ_GO:".into());
    }
    body.push("fence.proxy.async.shared::cta;".into());
    if head_cols == 128 {
        body.extend(["setp.eq.u32 %p_done, %r_wg_idx, 0;".into(), "@!%p_done bra L_HFA3_DQ_WG2;".into()]);
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 64, 0, 64, 0, false, false);
        body.extend(["bra L_HFA3_DQ_STAGED;".into(), "L_HFA3_DQ_WG2:".into()]);
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 64, 64, 64, 0, false, false);
        body.push("L_HFA3_DQ_STAGED:".into());
    } else {
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 128, 0, 64, 0, false, false);
    }
    body.push("fence.proxy.async.shared::cta;".into());
    tc::emit_mbar_arrive_warp(&mut body, "%p_l0", "%r_smem32", HFA3_DQ_SMEM_FULL_BAR);
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(&mut body, eff_stages, "%r_stage", "%r_par");
    body.push("bra L_HFA3_LOOP;".into());

    body.push("L_HFA3_EPILOGUE:".into());
    tc::emit_mbar_wait_off(&mut body, "L_HFA3_W_EP_DQ", "%p_done", "%r_smem32", HFA3_DQ_DONE_BAR, "%r_bar", "0", Scope::Cta);
    emit_gradient_bases(&mut body, spec);
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.extend(["setp.eq.u32 %p_done, %r_tiles, 0;".into(), "@%p_done bra L_HFA3_EXIT;".into()]);
    }
    emit_two_row_matrix_write_regs(
        &mut body, spec, Side::Key, (spec.head_dim, 0, head_cols / 8),
        "%rd_dk_base", ("%r_bid_kv", "%r_kv_head"), ("%r_seq_kv", "%r_kv_tok0"),
        |i| format!("%f_dk{i}"), atomic_dkv, "L_HFA3_DK",
    );
    emit_two_row_matrix_write_regs(
        &mut body, spec, Side::Key, (spec.value_dim, 0, head_cols / 8),
        "%rd_dv_base", ("%r_bid_kv", "%r_kv_head"), ("%r_seq_kv", "%r_kv_tok0"),
        |i| format!("%f_dv{i}"), atomic_dkv, "L_HFA3_DV",
    );
    body.push("L_HFA3_EXIT:".into());
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 256;"));

    hopper_fa3_ptx_kernel(spec, causal_remap, true, (dkv_regs, 0, s_regs, 32, p_words), body)
}

/// Builds the Hopper (`sm_90a`) `D=256` (`64Q × 64K`, `stages = 2`, `384t`) 5-MMA single-pass
/// (`adds_dq = true`) or 4-MMA two-pass `dKV` (`adds_dq = false`) backward kernel:
/// - WG 1 (`232r`): `S^T = K @ Q^T` -> `P^T` -> FP32 `p_f32_buf` -> RS `dV` (`2×N=128`) -> SS `dQ[0..128]`.
/// - WG 2 (`232r`): `dP^T = V @ dO^T` -> loads FP32 `p_f32_buf` -> `dS^T` -> `dS` -> RS `dK` (`2×N=128`) -> SS `dQ[128..256]`.
pub(super) fn build_hopper_fa3_d256_bwd_kernel(spec: &AttentionCodegenSpec) -> PtxKernel {
    let adds_dq = walk_adds_dq(spec);
    let lay = verify_hopper_fa3_d256_tiled_layout(adds_dq, spec.target_sm);
    let walk_order = TileWalkOrder::of(spec);
    let causal_remap = can_causal_bwd_grid_remap(spec);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let (km_lbo, km_sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
    let km_desc_hi = format!("{:#018x}", encode_smem_matrix_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128));
    let (mn64_lbo, mn64_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64);
    let mn64_desc_hi = format!("{:#018x}", encode_smem_matrix_desc(0, mn64_lbo, mn64_sbo, 0, SwizzleMode::B128));
    let dq128_atom = cute::MmaAtom::wgmma(cute::MmaOperandType::Bf16, 128, 16);

    let emit_ss_dq_128 = |body: &mut Vec<String>, k_reg: &str| {
        cute::emit_wgmma_fence(body);
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..4u32 {
            let (a_off, b_off) = (s * 32, s * 2048);
            attn::emit_smem_desc_step(body, ("%rd_desc_a", &km_desc_hi), ("%r_ds_wg", a_off, prev_a), ("%r_step_a", "%rd_tmp"));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &mn64_desc_hi), (k_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(a_off);
            prev_b = Some(b_off);
            cute::emit_wgmma_atom(
                body, dq128_atom, MmaDType::Bf16,
                cute::WgmmaA::SmemDesc("%rd_desc_a"), "%rd_desc_b", "%f_dq", 0, s > 0, false, true,
            );
        }
        cute::emit_wgmma_commit(body);
    };
    let emit_p_f32_io = |body: &mut Vec<String>, is_store: bool| {
        for g in 0..8u32 {
            let r0 = g * 4;
            if g == 0 {
                body.push("add.u32 %r_p_off, %r_dq_buf, %r_pf_rel;".into());
            } else {
                body.extend([
                    format!("xor.b32 %r_step_a, %r_pf_rel, {};", g * 32),
                    "add.u32 %r_p_off, %r_dq_buf, %r_step_a;".into(),
                ]);
            }
            if is_store {
                body.extend([
                    format!("st.shared.v2.f32 [%r_p_off], {{%f_s{r0}, %f_s{}}};", r0 + 1),
                    format!("st.shared.v2.f32 [%r_p_off + 2048], {{%f_s{}, %f_s{}}};", r0 + 2, r0 + 3),
                ]);
            } else {
                body.extend([
                    format!("ld.shared.v2.f32 {{%f_s{r0}, %f_s{}}}, [%r_p_off];", r0 + 1),
                    format!("ld.shared.v2.f32 {{%f_s{}, %f_s{}}}, [%r_p_off + 2048];", r0 + 2, r0 + 3),
                ]);
            }
        }
    };
    let emit_release_q_stats = |body: &mut Vec<String>, tag: &str| {
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            format!("@!%p_l0 bra L_H256_REL_{tag};"),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {HFA3_Q_EMPTY_OFF};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            "mad.lo.u32 %r_bar, %r_st_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_EMPTY_OFF};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            format!("L_H256_REL_{tag}:"),
        ]);
    };

    let mut body: Vec<String> = Vec::with_capacity(640);
    let mut mbar_inits = vec![
        (HFA3_KV_BAR, 1u32),
        (HFA3_STATS_FULL_OFF, 1),
        (HFA3_STATS_FULL_OFF + 8, 1),
        (HFA3_STATS_EMPTY_OFF, 8),
        (HFA3_STATS_EMPTY_OFF + 8, 8),
        (HFA3_Q_FULL_OFF, 1),
        (HFA3_Q_FULL_OFF + 8, 1),
        (HFA3_Q_EMPTY_OFF, 8),
        (HFA3_Q_EMPTY_OFF + 8, 8),
    ];
    if adds_dq {
        mbar_inits.extend([
            (HFA3_DQ_SMEM_FULL_BAR, 4),
            (HFA3_DQ_SMEM_EMPTY_BAR, 1),
            (HFA3_DQ_H1_FULL_BAR, 4),
            (HFA3_DQ_H1_EMPTY_BAR, 1),
            (HFA3_DQ_DONE_BAR, 1),
        ]);
    }
    emit_hfa3_prologue(&mut body, spec, causal_remap, 64, &mbar_inits);

    emit_hfa3_load_warp(&mut body, spec, lay, 2, walk_order, 1);
    let tdq_halves: &[(u32, u32, Option<u32>, u32, &str)] = if adds_dq {
        &[
            (HFA3_DQ_SMEM_FULL_BAR, HFA3_DQ_SMEM_EMPTY_BAR, Some(0), 128, "H0"),
            (HFA3_DQ_H1_FULL_BAR, HFA3_DQ_H1_EMPTY_BAR, Some(128), 128, "H1"),
        ]
    } else {
        &[]
    };
    emit_hfa3_tma_dq_warp(&mut body, spec, lay, walk_order, tdq_halves);
    emit_hfa3_stats_warp(&mut body, spec, lay, walk_order);

    // ---- Consumers: WG 1 (dV + S^T/P^T + dQ_lo) & WG 2 (dK + dP^T/dS^T + dQ_hi), 232 regs ----
    emit_hfa3_cons_entry(&mut body);
    body.extend([
        "mov.u32 %r_local_q, %r_local_k;".into(),
        "add.u32 %r_kv_tok0, %r_kv_base, %r_local_k;".into(),
        "add.u32 %r_kv_tok1, %r_kv_tok0, 8;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
        format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
        format!("add.u32 %r_dq_buf, %r_smem32, {};", lay.dq_buf_off),
        format!("add.u32 %r_ds_wg, %r_smem32, {};", lay.ds_off),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        // Bank-conflict-free FP32 `p_f32_buf[64, 64]` XOR lane offset:
        // `(local_k << 8) | (((local_k & 7) << 5) ^ (col_lane << 3))` (row +8 shares `(local_k & 7)` -> +2048 B).
        "shl.b32 %r_pf_rel, %r_local_k, 8;".into(),
        "and.b32 %r_step_a, %r_local_k, 7;".into(),
        "shl.b32 %r_step_a, %r_step_a, 5;".into(),
        "shl.b32 %r_step_b, %r_col_lane, 3;".into(),
        "or.b32 %r_step_a, %r_step_a, %r_step_b;".into(),
        "or.b32 %r_pf_rel, %r_pf_rel, %r_step_a;".into(),
    ]);
    emit_hfa3_stm_base(&mut body);
    for i in 0..64u32 {
        body.push(format!("mov.f32 %f_dv{i}, 0f00000000;"));
        body.push(format!("mov.f32 %f_dvh{i}, 0f00000000;"));
    }
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 1));
        }
    }
    body.extend([
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_H256_EPILOGUE;".into(),
    ]);
    tc::emit_mbar_wait_off(&mut body, "L_H256_W_KV", "%p_done", "%r_smem32", HFA3_KV_BAR, "%r_bar", "0", Scope::Cta);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "setp.eq.u32 %p_wg2, %r_wg_idx, 1;".into(),
        "@%p_wg2 bra L_H256_WG2_LOOP;".into(),
    ]);

    // ---- WG 1 Loop: S^T -> P^T -> p_f32_buf -> RS dV (2×N=128) -> SS dQ[0..128] -> Phase A stage ----
    body.extend([
        "L_H256_WG1_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_H256_EPILOGUE;".into(),
    ]);
    emit_hfa3_loop_head(&mut body, spec, lay, walk_order, "W1", 0, |body| {
        body.push("add.u32 %r_do_hi, %r_do_addr, 16384;".into());
        emit_hfa3_ss_st(body, 256, 64, &km_desc_hi, "%r_k_addr", "%r_q_addr", "%f_s");
    });
    emit_hfa3_phase1(&mut body, spec, ex2, "%r_kv_base");
    if adds_dq && spec.most_tiles() > 1 {
        body.extend([
            "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
            "@%p_done bra L_H256_W1_SLAB_OK;".into(),
            "sub.u32 %r_step_a, %r_kidx, 1;".into(),
            "and.b32 %r_step_a, %r_step_a, 1;".into(),
        ]);
        tc::emit_mbar_wait_off(&mut body, "L_H256_W1_DQ1E", "%p_done", "%r_smem32", HFA3_DQ_H1_EMPTY_BAR, "%r_bar", "%r_step_a", Scope::Cta);
        body.extend(["fence.proxy.async.shared::cta;".into(), "L_H256_W1_SLAB_OK:".into()]);
    }
    emit_p_f32_io(&mut body, true);
    body.push("barrier.sync 2, 256;".into());
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (128, 64), SwizzleMode::B128, "%r_do_addr", "%r_p", "%f_dv", true);
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (128, 64), SwizzleMode::B128, "%r_do_hi", "%r_p", "%f_dvh", true);
    if adds_dq {
        body.push("barrier.sync 1, 256;".into());
        emit_ss_dq_128(&mut body, "%r_k_addr");
        cute::emit_wgmma_wait(&mut body, 1);
        emit_release_q_stats(&mut body, "W1");
        cute::emit_wgmma_wait(&mut body, 0);
        body.extend(["barrier.sync 3, 256;".into(), "fence.proxy.async.shared::cta;".into()]);
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 64, 0, 128, 0, false, false);
        body.push("fence.proxy.async.shared::cta;".into());
        tc::emit_mbar_arrive_warp(&mut body, "%p_l0", "%r_smem32", HFA3_DQ_SMEM_FULL_BAR);
    } else {
        cute::emit_wgmma_wait(&mut body, 0);
        emit_release_q_stats(&mut body, "W1");
        body.push("barrier.sync 3, 256;".into());
    }
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(&mut body, 2, "%r_stage", "%r_par");
    body.push("bra L_H256_WG1_LOOP;".into());

    // ---- WG 2 Loop: dP^T -> loads p_f32_buf -> dS^T -> dS -> RS dK (2×N=128) -> SS dQ[128..256] -> Phase B ----
    body.extend([
        "L_H256_WG2_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_H256_EPILOGUE;".into(),
    ]);
    emit_hfa3_loop_head(&mut body, spec, lay, walk_order, "W2", 0, |body| {
        body.push("add.u32 %r_q_hi, %r_q_addr, 16384;".into());
        emit_hfa3_ss_st(body, 256, 64, &km_desc_hi, "%r_v_addr", "%r_do_addr", "%f_dp");
    });
    body.push("barrier.sync 2, 256;".into());
    if spec.surface.output_only {
        emit_hfa3_whole_tile_pred(&mut body, spec, "%r_kv_base");
    }
    emit_p_f32_io(&mut body, false);
    emit_hfa3_phase2(&mut body, spec, adds_dq.then_some("%r_ds_wg"));
    if adds_dq {
        body.extend(["fence.proxy.async.shared::cta;".into(), "barrier.sync 1, 256;".into()]);
    }
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (128, 64), SwizzleMode::B128, "%r_q_addr", "%r_ds", "%f_dv", true);
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (128, 64), SwizzleMode::B128, "%r_q_hi", "%r_ds", "%f_dvh", true);
    if adds_dq {
        body.push("add.u32 %r_k_hi, %r_k_addr, 16384;".into());
        emit_ss_dq_128(&mut body, "%r_k_hi");
        cute::emit_wgmma_wait(&mut body, 1);
        emit_release_q_stats(&mut body, "W2");
        cute::emit_wgmma_wait(&mut body, 0);
        body.extend(["barrier.sync 3, 256;".into(), "and.b32 %r_step_a, %r_kidx, 1;".into()]);
        tc::emit_mbar_wait_off(&mut body, "L_H256_W2_DQ0E", "%p_done", "%r_smem32", HFA3_DQ_SMEM_EMPTY_BAR, "%r_bar", "%r_step_a", Scope::Cta);
        body.push("fence.proxy.async.shared::cta;".into());
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 64, 0, 128, 0, false, false);
        body.push("fence.proxy.async.shared::cta;".into());
        tc::emit_mbar_arrive_warp(&mut body, "%p_l0", "%r_smem32", HFA3_DQ_H1_FULL_BAR);
    } else {
        cute::emit_wgmma_wait(&mut body, 0);
        emit_release_q_stats(&mut body, "W2");
        body.push("barrier.sync 3, 256;".into());
    }
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(&mut body, 2, "%r_stage", "%r_par");
    body.push("bra L_H256_WG2_LOOP;".into());

    // ---- Epilogue: WG 1 stores stationary dV[0..256], WG 2 stores stationary dK[0..256] ----
    body.push("L_H256_EPILOGUE:".into());
    if adds_dq {
        tc::emit_mbar_wait_off(&mut body, "L_H256_W_EP_DQ", "%p_done", "%r_smem32", HFA3_DQ_DONE_BAR, "%r_bar", "0", Scope::Cta);
    }
    emit_gradient_bases(&mut body, spec);
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.extend(["setp.eq.u32 %p_done, %r_tiles, 0;".into(), "@%p_done bra L_H256_EXIT;".into()]);
    }
    body.extend([
        "setp.eq.u32 %p_wg2, %r_wg_idx, 1;".into(),
        "@%p_wg2 bra L_H256_EP_DK;".into(),
    ]);
    emit_two_row_matrix_write_regs(
        &mut body, spec, Side::Key, (256, 0, 16),
        "%rd_dv_base", ("%r_bid_kv", "%r_kv_head"), ("%r_seq_kv", "%r_kv_tok0"),
        |i| format!("%f_dv{i}"), atomic_dkv, "L_H256_DV0",
    );
    emit_two_row_matrix_write_regs(
        &mut body, spec, Side::Key, (256, 128, 16),
        "%rd_dv_base", ("%r_bid_kv", "%r_kv_head"), ("%r_seq_kv", "%r_kv_tok0"),
        |i| format!("%f_dvh{i}"), atomic_dkv, "L_H256_DV1",
    );
    body.extend(["bra L_H256_EXIT;".into(), "L_H256_EP_DK:".into()]);
    emit_two_row_matrix_write_regs(
        &mut body, spec, Side::Key, (256, 0, 16),
        "%rd_dk_base", ("%r_bid_kv", "%r_kv_head"), ("%r_seq_kv", "%r_kv_tok0"),
        |i| format!("%f_dv{i}"), atomic_dkv, "L_H256_DK0",
    );
    emit_two_row_matrix_write_regs(
        &mut body, spec, Side::Key, (256, 128, 16),
        "%rd_dk_base", ("%r_bid_kv", "%r_kv_head"), ("%r_seq_kv", "%r_kv_tok0"),
        |i| format!("%f_dvh{i}"), atomic_dkv, "L_H256_DK1",
    );
    body.push("L_H256_EXIT:".into());
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 256;"));

    hopper_fa3_ptx_kernel(spec, causal_remap, adds_dq, (0, 64, 32, if adds_dq { 64 } else { 0 }, 16), body)
}

fn hopper_fa3_ptx_kernel(
    spec: &AttentionCodegenSpec,
    causal_remap: bool,
    tma_dq: bool,
    (dkv_regs, dvh_regs, s_regs, dq_regs, p_words): (u32, u32, u32, u32, u32),
    body: Vec<String>,
) -> PtxKernel {
    let mut preds = vec![
        "%p_l0", "%p_w0", "%p_prod", "%p_done", "%p_in_q", "%p_in_row",
        "%p_whole", "%p_mask", "%p_m2", "%p_dq_odd", "%p_wrap", "%p_cyc", "%p_wg2",
    ];
    if spec.surface.output_only {
        preds.push("%p_kv_le1");
    }
    let mut u32s = vec![
        "%r_tid", "%r_wg", "%r_wg_idx", "%r_warp", "%r_wrow", "%r_lane", "%r_group", "%r_col_lane",
        "%r_smem32", "%r_seq_q", "%r_seq_kv", "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh",
        "%r_kv_base", "%r_kv_hi", "%r_kv_wg_base", "%r_local_k", "%r_local_q", "%r_kv_tok0",
        "%r_kv_tok1", "%r_q", "%r_q0", "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok",
        "%r_cyc_off", "%r_cyc_tmp", "%r_tiles", "%r_kidx", "%r_stage", "%r_par", "%r_parity",
        "%r_st_stage", "%r_st_par", "%r_bar", "%r_k_addr", "%r_k_hi", "%r_v_addr", "%r_q_addr",
        "%r_q_hi", "%r_do_addr", "%r_do_hi", "%r_st_addr", "%r_ds_slot", "%r_ds_wg", "%r_ds_a0",
        "%r_ds_a1", "%r_k_dq0", "%r_k_dq1", "%r_dq_buf", "%r_dq_col_off", "%r_tma_col", "%r_pf_rel",
        "%r_stm_q", "%r_stm_k", "%r_stm_base", "%r_q_col_off", "%r_p_off", "%r_step_a", "%r_step_b",
        "%r_dq_line0", "%r_dq_l0", "%r_dq_y", "%r_dq_y1", "%r_dq_at", "%r_col_base", "%r_row_cur",
        "%r_col_cur",
    ];
    if spec.surface.output_only
        && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2)
    {
        u32s.push("%r_sg_cut");
    }
    let mut reg_decls = surface::surface_registers(spec, &[]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::bank(PtxType::B32, "%r_p", p_words),
        PtxRegDecl::bank(PtxType::B32, "%r_ds", p_words),
        bwd_tma_u64_regs(&["%rd_tmap_dq", "%rd_desc_a", "%rd_desc_b", "%rd_out"]),
        PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_dp", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_st_lse", spec.block_q / 32),
        PtxRegDecl::bank(PtxType::F32, "%f_st_d", spec.block_q / 32),
        PtxRegDecl::named(PtxType::F32, &[
            "%f_scale", "%f_scale_ln", "%f_l0", "%f_l1", "%f_lt0", "%f_lt1",
            "%f_dq_s0", "%f_dq_s1", "%f_dq_add0", "%f_dq_add1", "%f_ds_scale",
        ]),
    ]);
    if dkv_regs > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_dk", dkv_regs));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_dv", dkv_regs));
    }
    if dvh_regs > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_dv", dvh_regs));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_dvh", dvh_regs));
    }
    if dq_regs > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_dq", dq_regs));
    }
    if spec.keeps_tail() {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_st_lt", spec.block_q / 32));
    }
    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, tma_dq),
        directives: KernelDirectives {
            reqntid: Some([384, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls,
        body: body.into(),
    }
}
