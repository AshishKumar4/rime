//! FA3-matched `TiledProgram` + `rime-cute` Hopper (`sm_90a`) Backward (`D ∈ {64, 128}`, BF16, B128):
//! - 384 threads (`3` WGs, `setmaxnreg` `32 / 232 / 232`):
//!   - WG 0: Warp 0 TMA loader (`K`/`V` stationary + `Q`/`dO` ring), Warp 1 async `tmap_dq` `ReduceAdd`,
//!     Warp 2 dedicated 2-stage `LSE`/`D`/`lse_tail` stager.
//!   - WG 1 (`K[0..64)`) & WG 2 (`K[64..128)`): compute `S^T = K @ Q^T` & `dP^T = V @ dO^T`, keep `P^T`
//!     and `dS^T` register-resident for RS `dV = P^T_reg @ dO` and RS `dK = dS^T_reg @ Q` (zero `P` SMEM!),
//!     transpose `dS^T -> dS` via `cute::emit_stmatrix(m8n8.x4.trans)` into double-buffered `dS` SMEM,
//!     and compute disjoint halves of `dQ` (`[0..64)` vs `[64..128)` cols at `D=128`; rows at `D=64`)
//!     with zero partial-`dQ` merge and zero SMEM bank conflicts (`emit_hopper_b128_dq_stage_slice`).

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
const HFA3_Q_FULL_OFF: u32 = 64;      // up to 3 stages (64, 72, 80)
const HFA3_Q_EMPTY_OFF: u32 = 88;     // up to 3 stages (88, 96, 104)
const HFA3_SLOTS_OFF: u32 = 112;      // 12 warps x 8 B = 96 B -> [112..208)
const HFA3_STATS_OFF: u32 = 256;      // 2 x (3 * block_q * 4 B)

#[derive(Debug, Clone, Copy)]
struct HopperFa3SmemLayout {
    hdr_bytes: u32,
    k_off: u32,
    v_off: u32,
    q_slots_off: u32,
    ds_off: u32,
    dq_buf_off: u32,
    q_tile_bytes: u32,
    stage_stride: u32,
    ds_bytes: u32,
    stats_stage_bytes: u32,
    eff_stages: u32,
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

/// Whether `spec` runs the FA3-matched `S^T`/`dP^T` RS `dV`/`dK` + disjoint-`dQ` Hopper backward path.
/// Returns `Some(eff_stages)` (`2` or `3`) fitting inside `allocated_smem`.
pub(super) fn hopper_fa3_bwd_for(spec: &AttentionCodegenSpec, allocated_smem: u32) -> Option<u32> {
    let Ok((family, _)) = spec.tile_family() else {
        return None;
    };
    let (d, dv, bq, bkv) = (spec.head_cols(), spec.value_cols(), spec.block_q, spec.block_kv);
    let geom_ok = bkv == 128 && ((d == 128 && dv == 128 && bq == 64) || (d == 64 && dv == 64 && bq == 128));
    if !matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        || spec.walks_keys()
        || !geom_ok
        || spec.head_dim != d
        || spec.value_dim != dv
        || !matches!(spec.dtype, MmaDType::Bf16)
        || !matches!(spec.swizzle, SwizzleMode::B128)
        || spec.stages < 2
        || spec.packed_heads != 1
        || !spec.makes_key_grads()
        || !walk_adds_dq(spec)
        || spec.surface.delta
        || spec.surface.split_grads
        || spec.surface.bias_grads
        || spec.surface.bias.is_some()
        || spec.surface.dropout.is_some()
        || spec.surface.spans.is_some()
        || spec.surface.fill
        || spec.softcap
        || spec.surface.deterministic
        || spec.surface.rope_pullback.is_some()
        || spec.surface.sinks.is_some()
        || !hopper_reduces_dq_spec(spec)
    {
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

/// Formally verifies the FA3 Hopper backward physical SMEM layout & deferred `tmap_dq` `ReduceAdd`
/// lifecycle through `TiledProgram::prepare_access`.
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

    let r_ld = b.role(RoleKind::Producer, 32, Some(32));
    let r_tdq = b.role(RoleKind::Producer, 32, Some(32));
    let r_st = b.role(RoleKind::Producer, 32, Some(32));
    let _r_idle = b.role(RoleKind::Producer, 32, Some(32));
    let r_wg1 = b.role(RoleKind::Consumer, 128, Some(232));
    let _r_wg2 = b.role(RoleKind::Consumer, 128, Some(232));

    let b_q_full = b.bar(Scope::Cta, 1, true);
    let b_q_empty = b.bar(Scope::Cta, 1, false);
    let b_dq_full = b.bar(Scope::Cta, 1, false);
    let b_dq_empty = b.bar(Scope::Cta, 1, false);
    let r_q = b.ring(eff_stages, stage_stride, b_q_full, b_q_empty, r_ld, r_wg1);

    b.init_all_bars(r_ld);
    b.generic_store(hdr_s, r_st);
    b.proxy_fence(r_st);
    b.tma_load(k_g, k_s, None, kv_bytes, r_ld);
    b.tma_load(v_g, v_s, None, kv_bytes, r_ld);
    b.loop_start(r_wg1, 2);
    b.ring_acquire(r_q, true, r_ld);
    b.bar_arrive(b_q_full, r_ld, Scope::Cta, stage_stride);
    b.tma_load(q_g, qdo_s, Some(r_q), q_tile_bytes, r_ld);
    b.tma_load(do_g, qdo_s, Some(r_q), q_tile_bytes, r_ld);
    b.ring_release(r_q, true, r_ld);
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
        hdr_bytes: hdr_bytes as u32,
        k_off: slab.offset(SmemRegion::View(k_s)),
        v_off: slab.offset(SmemRegion::View(v_s)),
        q_slots_off: slab.offset(SmemRegion::Ring(r_q)),
        ds_off: slab.offset(SmemRegion::View(ds_s)),
        dq_buf_off: slab.offset(SmemRegion::View(dq_s)),
        q_tile_bytes: q_tile_bytes as u32,
        stage_stride: stage_stride as u32,
        ds_bytes: ds_bytes as u32,
        stats_stage_bytes: 3 * block_q * 4,
        eff_stages,
    }
}

/// Emits Warp 2's `block_q`-row statistics load (`LSE`, `D`, optional `lse_tail`, all negated) into
/// `HFA3_STATS_OFF + stage * stats_stage_bytes`.
fn emit_hfa3_stats_load(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    lay: HopperFa3SmemLayout,
    stage_reg: &str,
    tag: &str,
) {
    let bq = spec.block_q;
    let chunks = bq / 32; // 2 for block_q=64, 4 for block_q=128
    let vec_bytes = bq * 4;
    body.extend([
        format!("mad.lo.u32 %r_st_addr, {stage_reg}, {}, %r_smem32;", lay.stats_stage_bytes),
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
        body.push(format!("@!%p_in_q bra L_HFA3_STSK_{tag}_{c};"));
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
        body.push(format!("L_HFA3_STSK_{tag}_{c}:"));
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
}

/// Builds the FA3-matched Hopper (`sm_90a`) backward kernel (`D ∈ {64, 128}`, BF16, B128, `384t`).
pub(super) fn build_hopper_fa3_bwd_kernel(
    spec: &AttentionCodegenSpec,
    eff_stages: u32,
) -> PtxKernel {
    let head_cols = spec.head_cols();
    let block_q = spec.block_q;
    let lay = verify_hopper_fa3_tiled_layout(head_cols, block_q, eff_stages, spec.target_sm);
    let _ = lay.hdr_bytes;
    let walk_order = TileWalkOrder::of(spec);
    let causal_remap = can_causal_bwd_grid_remap(spec);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let vec_bytes = block_q * 4;
    let s_groups = block_q / 8;
    let s_regs = s_groups * 4;
    let dkv_regs = head_cols / 2;
    let p_words = block_q / 4; // 16 for bq=64, 32 for bq=128

    let wait_cta = |body: &mut Vec<String>, bar_reg: &str, par: &str, tag: &str| {
        tc::emit_mbar_wait(body, &format!("L_HFA3_W_{tag}"), "%p_done", bar_reg, par, Scope::Cta);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, tag: &str| {
        tc::emit_mbar_wait_off(body, &format!("L_HFA3_W_{tag}"), "%p_done", "%r_smem32", off, "%r_bar", par, Scope::Cta);
    };

    // WGMMA descriptors & `rime-cute` atoms.
    let (km_lbo, km_sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
    let km_desc_hi = format!("{:#018x}", encode_smem_matrix_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128));
    let (mn64_lbo, mn64_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64);
    let mn64_desc_hi = format!("{:#018x}", encode_smem_matrix_desc(0, mn64_lbo, mn64_sbo, 0, SwizzleMode::B128));
    let sq_atom = cute::MmaAtom::wgmma(cute::MmaOperandType::Bf16, block_q, 16);
    let dq_atom = cute::MmaAtom::wgmma(cute::MmaOperandType::Bf16, 64, 16);

    let emit_ss_st = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, acc_prefix: &str| {
        cute::emit_wgmma_fence(body);
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..(head_cols / 16) {
            let a_off = tma_atom_subtile_offset(64, 128, 32, s);
            let b_off = tma_atom_subtile_offset(block_q, 128, 32, s);
            attn::emit_smem_desc_step(body, ("%rd_desc_a", &km_desc_hi), (a_reg, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &km_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(a_off);
            prev_b = Some(b_off);
            cute::emit_wgmma_atom(
                body, sq_atom, MmaDType::Bf16,
                cute::WgmmaA::SmemDesc("%rd_desc_a"), "%rd_desc_b", acc_prefix, 0, s > 0, false, false,
            );
        }
        cute::emit_wgmma_commit(body);
    };
    // Disjoint 64-row × 64-col SS `dQ` (`M=64, N=64, K=128`): 4 steps on `(ds0, k0)` + 4 steps on `(ds1, k1)`.
    let emit_ss_dq = |body: &mut Vec<String>| {
        cute::emit_wgmma_fence(body);
        for half in 0..2u32 {
            let (ds_r, k_r) = if half == 0 { ("%r_ds_a0", "%r_k_dq0") } else { ("%r_ds_a1", "%r_k_dq1") };
            let (mut prev_a, mut prev_b) = (None, None);
            for s in 0..4u32 {
                let a_off = s * 32;
                let b_off = s * 2048;
                attn::emit_smem_desc_step(body, ("%rd_desc_a", &km_desc_hi), (ds_r, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
                attn::emit_smem_desc_step(body, ("%rd_desc_b", &mn64_desc_hi), (k_r, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
                prev_a = Some(a_off);
                prev_b = Some(b_off);
                cute::emit_wgmma_atom(
                    body, dq_atom, MmaDType::Bf16,
                    cute::WgmmaA::SmemDesc("%rd_desc_a"), "%rd_desc_b", "%f_dq", 0, half > 0 || s > 0, false, true,
                );
            }
        }
        cute::emit_wgmma_commit(body);
    };

    let mut body: Vec<String> = Vec::with_capacity(512);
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
    if causal_remap {
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, false, "%r_bid_kv_blk", bwd_causal_l2_band(spec, 1));
    } else {
        body.push(format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')));
    }
    body.push("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, 128;".into());
    if causal_remap {
        surface::emit_backward_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_backward_heads(&mut body, spec);
    }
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
    tc::emit_mbar_init_table(&mut body, "%p_w0", "%r_smem32", &mbar_inits);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
    ]);
    emit_tile_count(&mut body, spec, 384, HFA3_SLOTS_OFF);

    // Role split: WG 0 (`setmaxnreg.dec 32`: Warp 0 Load, Warp 1 TMA dQ, Warp 2 Stats) vs WG 1/2 (`setmaxnreg.inc 232`).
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

    // ---- Producer Warp 0: TMA Load K_lo/K_hi/V_lo/V_hi once -> `eff_stages`-deep Q+dO ring ----
    let raw_kv_half = 64 * head_cols * 2;
    let kv_tx = 4 * raw_kv_half;
    body.extend([
        "L_HFA3_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_HFA3_PEXIT;".into(),
    ]);
    emit_elected_tma_issue(&mut body, "%p_done", "L_HFA3_KV_LD", true, |body| {
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        body.extend([
            format!("add.u32 %r_bar, %r_smem32, {HFA3_KV_BAR};"),
            format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
            format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
            "add.u32 %r_kv_hi, %r_kv_base, 64;".into(),
        ]);
        emit_tma_expect_tx(body, "%r_bar", kv_tx, false);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
        body.extend([
            format!("add.u32 %r_k_addr, %r_k_addr, {raw_kv_half};"),
            format!("add.u32 %r_v_addr, %r_v_addr, {raw_kv_half};"),
        ]);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_hi", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_hi", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
    });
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
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_QE");
        body.push("L_HFA3_LD_GO:".into());
    }
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
    emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_stage, {}, %r_smem32;", lay.stage_stride),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", lay.q_tile_bytes),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_Q_FULL_OFF};"),
    ]);
    emit_tma_expect_tx(&mut body, "%r_bar", lay.stage_stride, false);
    emit_tma_tile_atoms_copy(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, block_q),
        ("%r_q_addr", "%rd_tmap_q"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::Load("%r_bar"),
    );
    emit_tma_tile_atoms_copy(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, block_q),
        ("%r_do_addr", "%rd_tmap_do"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::Load("%r_bar"),
    );
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(&mut body, eff_stages, "%r_stage", "%r_par");
    body.push("bra L_HFA3_LD_LOOP;".into());

    // ---- Producer Warp 1: Async `tmap_dq` TMA ReduceAdd ----
    body.extend([
        "L_HFA3_TMA_DQ:".into(),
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
    wait_off(&mut body, HFA3_DQ_SMEM_FULL_BAR, "%r_par", "TDQ_F");
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Tf32, SwizzleMode::B128, head_cols, (block_q, block_q, block_q),
        "%r_dq_buf", "%rd_tmap_dq", None, "",
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"), TmaCopy::ReduceAdd,
    );
    body.extend([
        "cp.async.bulk.commit_group;".into(),
        "cp.async.bulk.wait_group.read 0;".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {HFA3_DQ_SMEM_EMPTY_BAR}];"),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_HFA3_TDQ_LOOP;".into(),
        "L_HFA3_TDQ_DONE:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {HFA3_DQ_DONE_BAR}];"),
        "L_HFA3_PEXIT:".into(),
        "ret;".into(),
    ]);

    // ---- Producer Warp 2: Dedicated 2-stage `LSE` / `D` / `lse_tail` Stats Stager ----
    body.extend([
        "L_HFA3_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_HFA3_PEXIT;".into(),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "ld.param.u64 %rd_lse_tail, [ptr_lse_tail];".into(),
            "cvta.to.global.u64 %rd_lse_tail, %rd_lse_tail;".into(),
        ]);
    }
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
        wait_cta(&mut body, "%r_bar", "%r_par", "ST_E");
        body.push("L_HFA3_ST_GO:".into());
    }
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_hfa3_stats_load(&mut body, spec, lay, "%r_stage", "LP");
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_FULL_OFF};"),
        "bar.warp.sync 0xffffffff;".into(),
        "@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_HFA3_ST_LOOP;".into(),
    ]);

    // ---- Consumers: WG 1 (`wg_idx = 0`, `K[0..64)`) & WG 2 (`wg_idx = 1`, `K[64..128)`), 232 regs ----
    let ds_half_bytes = block_q * 128;
    body.extend([
        "L_HFA3_CONS:".into(),
        "setmaxnreg.inc.sync.aligned.u32 232;".into(),
        "sub.u32 %r_wg_idx, %r_wg, 1;".into(),
        "and.b32 %r_wrow, %r_warp, 3;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_k, %r_wrow, 16, %r_group;".into(),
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
        // `dQ` operand bases (disjoint half per WG: cols `0..64` vs `64..128` at D=128; rows `0..64` vs `64..128` at D=64).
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
        // Precompute `stmatrix.m8n8.x4.trans` lane offset inside one `block_q × 64` B128 box (`128 B`/row):
        // `local_q_row = ((lane >> 4) << 3) | (lane & 7)`, `local_k_byte = (wrow << 5) | (((lane >> 3) & 1) << 4)`.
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
    wait_off(&mut body, HFA3_KV_BAR, "0", "CONS_KV");
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_HFA3_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_HFA3_EPILOGUE;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_Q_FULL_OFF};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_par", "CONS_QF");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_stage, {}, %r_smem32;", lay.stage_stride),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", lay.q_tile_bytes),
    ]);
    // 1. Issue `S^T = K_wg @ Q^T` and `dP^T = V_wg @ dO^T` back-to-back.
    emit_ss_st(&mut body, "%r_k_addr", "%r_q_addr", "%f_s");
    emit_ss_st(&mut body, "%r_v_addr", "%r_do_addr", "%f_dp");
    // 2. Wait `S^T` (`wait_group 1`, overlapping `dP^T`!) + 2-stage stats.
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        "and.b32 %r_st_stage, %r_kidx, 1;".into(),
        "shr.u32 %r_st_par, %r_kidx, 1;".into(),
        "and.b32 %r_st_par, %r_st_par, 1;".into(),
        "mad.lo.u32 %r_bar, %r_st_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {HFA3_STATS_FULL_OFF};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_st_par", "CONS_ST");
    cute::emit_wgmma_wait(&mut body, 1);
    body.extend([
        format!("mad.lo.u32 %r_st_addr, %r_st_stage, {}, %r_smem32;", lay.stats_stage_bytes),
        format!("add.u32 %r_st_addr, %r_st_addr, {HFA3_STATS_OFF};"),
        "add.u32 %r_st_addr, %r_st_addr, %r_q_col_off;".into(),
    ]);

    // 3. Phase 1 (`S^T -> P^T`): whole-tile fast path vs masked path, packing `%r_p{0..p_words}` directly in regs.
    let emit_phase1_body = |body: &mut Vec<String>, masked: bool| {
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
    // Whole-tile unmasked check (`k_max < seq_kv && q_max < seq_q && causal/window bounds`).
    body.extend([
        "add.u32 %r_step_a, %r_kv_wg_base, 63;".into(),
        "setp.lt.u32 %p_whole, %r_step_a, %r_seq_kv;".into(),
        format!("add.u32 %r_step_b, %r_q, {};", block_q - 1),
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
                format!("add.u32 %r_step_a, %r_kv_wg_base, {window_size};"),
                "setp.lt.u32 %p_m2, %r_step_b, %r_step_a;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
            ]);
        }
    }
    body.push("@!%p_whole bra L_HFA3_P1_MASK;".into());
    emit_phase1_body(&mut body, false);
    body.extend(["bra L_HFA3_P1_PACK;".into(), "L_HFA3_P1_MASK:".into()]);
    emit_phase1_body(&mut body, true);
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

    // 4. Issue RS `dV_wg += P^T_reg @ dO[stage]` immediately (overlaps with `dP^T` finishing + Phase 2!).
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (head_cols, block_q), SwizzleMode::B128, "%r_do_addr", "%r_p", "%f_dv", true);
    // 5. Wait `dP^T` (`wait_group 1`, leaving `dV_wg` running in Tensor Cores!).
    cute::emit_wgmma_wait(&mut body, 1);

    // 6. Phase 2 (`dP^T -> dS^T` -> pack `%r_ds` -> `stmatrix.m8n8.x4.trans` into double-buffered `dS` SMEM).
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
    body.extend([
        format!("mad.lo.u32 %r_ds_slot, %r_st_stage, {}, %r_smem32;", lay.ds_bytes),
        format!("add.u32 %r_ds_slot, %r_ds_slot, {};", lay.ds_off),
        format!("mad.lo.u32 %r_ds_wg, %r_wg_idx, {ds_half_bytes}, %r_ds_slot;"),
    ]);
    for qb in 0..(block_q / 16) {
        let (r0, r1) = (qb * 8, qb * 8 + 4);
        let d0 = qb * 4;
        let (s0, s1, s2, s3) = (format!("%r_ds{d0}"), format!("%r_ds{}", d0 + 1), format!("%r_ds{}", d0 + 2), format!("%r_ds{}", d0 + 3));
        body.extend([
            format!("cvt.rn.bf16x2.f32 {s0}, %f_dp{}, %f_dp{r0};", r0 + 1),
            format!("cvt.rn.bf16x2.f32 {s1}, %f_dp{}, %f_dp{};", r0 + 3, r0 + 2),
            format!("cvt.rn.bf16x2.f32 {s2}, %f_dp{}, %f_dp{r1};", r1 + 1),
            format!("cvt.rn.bf16x2.f32 {s3}, %f_dp{}, %f_dp{};", r1 + 3, r1 + 2),
        ]);
        if qb == 0 {
            body.push("add.u32 %r_p_off, %r_ds_wg, %r_stm_base;".into());
        } else {
            body.extend([
                format!("add.u32 %r_p_off, %r_stm_base, {};", qb * 2048),
                "add.u32 %r_p_off, %r_ds_wg, %r_p_off;".into(),
            ]);
        }
        cute::emit_stmatrix(
            &mut body,
            CopyAtom::StMatrix { matrices: 4, transpose: true },
            "%r_p_off",
            &[&s0, &s1, &s2, &s3],
        );
    }

    // 7. Issue RS `dK_wg += dS^T_reg @ Q[stage]` (overlaps with `dS` sync & `dQ`!).
    emit_hopper_wgmma_rs(&mut body, MmaDType::Bf16, (head_cols, block_q), SwizzleMode::B128, "%r_q_addr", "%r_ds", "%f_dk", true);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "barrier.sync 1, 256;".into(),
    ]);

    // 8. Issue disjoint SS `dQ_half = dS @ K` (`64×64` per WG — ZERO partial-`dQ` merge!).
    if block_q == 128 {
        body.push("mad.lo.u32 %r_ds_a0, %r_wg_idx, 8192, %r_ds_slot;".into());
    } else {
        body.push("mov.u32 %r_ds_a0, %r_ds_slot;".into());
    }
    body.push(format!("add.u32 %r_ds_a1, %r_ds_a0, {ds_half_bytes};"));
    emit_ss_dq(&mut body);

    // 9. Wait `dV` + `dK` (`wait_group 1`, leaving `dQ_half` running!) -> release `Q+dO` & `stats` early!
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

    // 10. Wait `dQ_half` (`wait_group 0`), wait previous `dq_smem_empty`, stage disjoint half (0 bank conflicts!), signal Warp 1!
    cute::emit_wgmma_wait(&mut body, 0);
    if spec.most_tiles() > 1 {
        body.extend([
            "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
            "@%p_done bra L_HFA3_DQ_GO;".into(),
            "sub.u32 %r_step_a, %r_kidx, 1;".into(),
            "and.b32 %r_step_a, %r_step_a, 1;".into(),
        ]);
        wait_off(&mut body, HFA3_DQ_SMEM_EMPTY_BAR, "%r_step_a", "CONS_DQE");
        body.push("L_HFA3_DQ_GO:".into());
    }
    body.push("fence.proxy.async.shared::cta;".into());
    if head_cols == 128 {
        body.extend([
            "setp.eq.u32 %p_done, %r_wg_idx, 0;".into(),
            "@!%p_done bra L_HFA3_DQ_WG2;".into(),
        ]);
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 64, 0, 64, 0, false, false);
        body.extend(["bra L_HFA3_DQ_STAGED;".into(), "L_HFA3_DQ_WG2:".into()]);
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 64, 64, 64, 0, false, false);
        body.push("L_HFA3_DQ_STAGED:".into());
    } else {
        // `D=64, block_q=128`: WG1 owns rows `0..64`, WG2 owns rows `64..128` (`%r_local_q` already includes WG offset!).
        tc::emit_hopper_b128_dq_stage_slice(&mut body, "%f_dq", "%r_dq_buf", 128, 0, 64, 0, false, false);
    }
    body.push("fence.proxy.async.shared::cta;".into());
    tc::emit_mbar_arrive_warp(&mut body, "%p_l0", "%r_smem32", HFA3_DQ_SMEM_FULL_BAR);
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(&mut body, eff_stages, "%r_stage", "%r_par");
    body.push("bra L_HFA3_LOOP;".into());

    // ---- Epilogue: wait Warp 1 `dq_done`, store stationary `dK`/`dV` (zero merge!) ----
    body.push("L_HFA3_EPILOGUE:".into());
    wait_off(&mut body, HFA3_DQ_DONE_BAR, "0", "EP_DQ");
    emit_gradient_bases(&mut body, spec);
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.extend([
            "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
            "@%p_done bra L_HFA3_EXIT;".into(),
        ]);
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

    let mut preds = vec![
        "%p_l0", "%p_w0", "%p_prod", "%p_done", "%p_in_q", "%p_in_row",
        "%p_whole", "%p_mask", "%p_m2", "%p_dq_odd", "%p_wrap", "%p_cyc",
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
        "%r_st_stage", "%r_st_par", "%r_bar", "%r_k_addr", "%r_v_addr", "%r_q_addr", "%r_do_addr",
        "%r_st_addr", "%r_ds_slot", "%r_ds_wg", "%r_ds_a0", "%r_ds_a1", "%r_k_dq0", "%r_k_dq1",
        "%r_dq_buf", "%r_stm_q", "%r_stm_k", "%r_stm_base", "%r_q_col_off", "%r_p_off",
        "%r_step_a", "%r_step_b", "%r_dq_line0", "%r_dq_l0", "%r_dq_y", "%r_dq_y1", "%r_dq_at",
        "%r_col_base", "%r_row_cur", "%r_col_cur",
    ];
    if spec.surface.output_only && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2) {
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
        PtxRegDecl::bank(PtxType::F32, "%f_dk", dkv_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_dv", dkv_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_dp", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_dq", 32),
        PtxRegDecl::bank(PtxType::F32, "%f_st_lse", block_q / 32),
        PtxRegDecl::bank(PtxType::F32, "%f_st_d", block_q / 32),
        PtxRegDecl::named(PtxType::F32, &[
            "%f_scale", "%f_scale_ln", "%f_l0", "%f_l1", "%f_lt0", "%f_lt1",
            "%f_dq_s0", "%f_dq_s1", "%f_dq_add0", "%f_dq_add1", "%f_ds_scale",
        ]),
    ]);
    if spec.keeps_tail() {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_st_lt", block_q / 32));
    }
    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, false),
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
