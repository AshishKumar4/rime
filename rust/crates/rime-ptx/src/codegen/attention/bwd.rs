//! Hardware-exact KV-stationary FlashAttention Backward (`dQ`, `dK`, `dV`) direct PTX emitter
//! across ALL NVIDIA GPU generations (`sm_80`/`sm_86`/`sm_89`, `sm_90a`, `sm_100a`/`sm_103a`, `sm_120a`).
//!
//! Algorithm (exact FlashAttention-2/3/4 KV-stationary single-kernel backward):
//! - Grid: `(%ctaid.x = kv_block_id, %ctaid.y = bid_kv, 1)`.
//! - Loads stationary `K[bid_kv, kv_base.., 0..D]` and `V[bid_kv, kv_base.., 0..D]` ONCE into SMEM.
//! - Holds `dK[block_kv, D]` and `dV[block_kv, D]` stationary in TMEM (Blackwell DC) or registers
//!   (Hopper WGMMA / Ampere-Ada-SM120 `mma.sync`) across ALL `gqa_ratio` query heads and Q blocks.
//! - For each `g in 0..gqa_ratio` (`bid_bh = bid_kv * gqa_ratio + g`) and unmasked Q block:
//!   1. `S  = Q @ K^T` (`[block_q, block_kv]`)
//!   2. Score/prob pass: `s_eff = softcap(S * scale_log2e)`, apply mask (`Full`/`Causal`/`SlidingWindow`),
//!      `P = mask ? ex2(s_eff - LSE[q]) : 0`, `P_scaled = P * dcap * (scale_log2e * ln(2))`;
//!      stage `P` -> `smem_p` and `P_scaled` -> `smem_ds` (swizzled).
//!   3. `dP = dO @ V^T` (`[block_q, block_kv]`)
//!   4. `dS = P_scaled * (dP - D_row[q])`; overwrite `smem_ds` (swizzled).
//!   5. `dV += P^T @ dO` (`[block_kv, D]`, MN-major × MN-major into stationary `dV`).
//!   6. `dK += dS^T @ Q` (`[block_kv, D]`, MN-major × MN-major into stationary `dK`).
//!   7. `dQ_tile = dS @ K` (`[block_q, D]`, K-major × MN-major) -> `red.global.add.f32` into `ptr_dq`.
//! - Epilogue: stores stationary `dK` and `dV` ONCE directly to `ptr_dk` and `ptr_dv` (zero atomics).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero stubs, zero forward-code fallback.

use crate::codegen::attention::{
    AttentionCodegenSpec, AttentionMask, attention_params, effective_local_swizzle,
    emit_score_mask_pred,
};
use crate::codegen::ir::{
    KernelDirectives, MmaDType, PtxKernel, PtxRegDecl, PtxType, SwizzleMode, align_up,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_idesc_major,
    encode_tcgen05_smem_desc, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::tma::{
    emit_smem_ld_addr, emit_tma_3d_atoms as emit_tma_3d_tile_atoms, tma_atom_bytes,
    tma_atom_subtile_offset,
};

const LN2_F32_HEX: &str = "0f3F317218";

/// Emits Q-block loop bounds `%r_q` and `%r_q_end` (exact dual of `emit_kv_loop_bounds`, skipping
/// Q tiles that cannot attend to `[%r_kv_base, %r_kv_base + block_kv)`).
fn emit_q_loop_bounds(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.push("mov.u32 %r_q, 0;".into());
    body.push("mov.u32 %r_q_end, %r_seq_q;".into());
    match spec.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            // Only q_tok >= kv_base can attend to this KV block; round down to block_q.
            let mask_align = !(spec.block_q - 1);
            if spec.block_q.is_power_of_two() {
                body.push(format!("and.b32 %r_q, %r_kv_base, {mask_align};"));
            } else {
                body.push(format!("div.u32 %r_q, %r_kv_base, {};", spec.block_q));
                body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.block_q));
            }
        }
        AttentionMask::SlidingWindow { window_size } => {
            let mask_align = !(spec.block_q - 1);
            if spec.block_q.is_power_of_two() {
                body.push(format!("and.b32 %r_q, %r_kv_base, {mask_align};"));
            } else {
                body.push(format!("div.u32 %r_q, %r_kv_base, {};", spec.block_q));
                body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.block_q));
            }
            // Max q_tok that can attend to kv_base + block_kv - 1 is kv_base + block_kv + window_size - 2.
            if let Some(span) = spec
                .block_kv
                .checked_add(window_size)
                .and_then(|v| v.checked_sub(1))
            {
                body.push(format!("add.u32 %r_q_lim, %r_kv_base, {span};"));
                body.push("setp.lt.u32 %p_m2, %r_q_lim, %r_kv_base;".into());
                body.push("@!%p_m2 min.u32 %r_q_end, %r_q_end, %r_q_lim;".into());
            }
        }
    }
}

/// Emits swizzled 8-element row chunk store of `%f_v0..%f_v7` into SMEM (`dst_base_reg`, row `row_reg`,
/// column `col_base` inside `[rows, block_kv]`) matching `spec.dtype` and `p_swizzle`.
#[allow(clippy::too_many_arguments)]
fn emit_store_8_elems_swizzled(
    body: &mut Vec<String>,
    dtype: MmaDType,
    p_swizzle: SwizzleMode,
    rows: u32,
    block_kv: u32,
    dst_base_reg: &str,
    row_reg: &str,
    col_base: u32,
    val_prefix: &str,
    pred: Option<&str>,
) {
    let pfx = pred.map_or_else(String::new, |p| format!("@{p} "));
    let p_atom_bytes = tma_atom_bytes(dtype, p_swizzle, block_kv).max(16);
    let p_swz_mask = p_swizzle.tma_xor_mask();
    let elem_bytes = (dtype.element_bits() / 8).max(1);
    let col_bytes = col_base * elem_bytes;
    let atom_idx = col_bytes / p_atom_bytes;
    let in_atom_bytes = col_bytes % p_atom_bytes;
    let atom_base_off = atom_idx * rows * p_atom_bytes;
    body.push(format!(
        "mad.lo.u32 %r_p_off, {row_reg}, {p_atom_bytes}, {in_atom_bytes};"
    ));
    if p_swz_mask != 0 {
        body.push("shr.u32 %r_swz, %r_p_off, 3;".into());
        body.push(format!("and.b32 %r_swz, %r_swz, {p_swz_mask};"));
        body.push("xor.b32 %r_p_off, %r_p_off, %r_swz;".into());
    }
    if atom_base_off > 0 {
        body.push(format!("add.u32 %r_p_off, %r_p_off, {atom_base_off};"));
    }
    body.push(format!("add.u32 %r_p_off, %r_p_off, {dst_base_reg};"));
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 => {
            let cvt = if matches!(dtype, MmaDType::F16) {
                "cvt.rn.f16x2.f32"
            } else {
                "cvt.rn.bf16x2.f32"
            };
            for pair in 0..4u32 {
                let lo = pair * 2;
                let hi = lo + 1;
                body.push(format!("{cvt} %r_p{pair}, {val_prefix}{hi}, {val_prefix}{lo};"));
            }
            body.push(format!(
                "{pfx}st.shared.v4.b32 [%r_p_off], {{%r_p0, %r_p1, %r_p2, %r_p3}};"
            ));
        }
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
            let cvt = if matches!(dtype, MmaDType::F8E5M2) {
                "cvt.rn.satfinite.e5m2x2.f32"
            } else {
                "cvt.rn.satfinite.e4m3x2.f32"
            };
            for pair in 0..4u32 {
                let lo = pair * 2;
                let hi = lo + 1;
                body.push(format!("{cvt} %h_p{pair}, {val_prefix}{hi}, {val_prefix}{lo};"));
            }
            body.push(format!(
                "{pfx}st.shared.v4.b16 [%r_p_off], {{%h_p0, %h_p1, %h_p2, %h_p3}};"
            ));
        }
        MmaDType::Tf32 => {
            body.push(format!(
                "{pfx}st.shared.v4.f32 [%r_p_off], {{{val_prefix}0, {val_prefix}1, {val_prefix}2, {val_prefix}3}};"
            ));
            let col4_bytes = (col_base + 4) * elem_bytes;
            let atom4_idx = col4_bytes / p_atom_bytes;
            let in_atom4_bytes = col4_bytes % p_atom_bytes;
            let atom4_base = atom4_idx * rows * p_atom_bytes;
            body.push(format!(
                "mad.lo.u32 %r_p_off, {row_reg}, {p_atom_bytes}, {in_atom4_bytes};"
            ));
            if p_swz_mask != 0 {
                body.push("shr.u32 %r_swz, %r_p_off, 3;".into());
                body.push(format!("and.b32 %r_swz, %r_swz, {p_swz_mask};"));
                body.push("xor.b32 %r_p_off, %r_p_off, %r_swz;".into());
            }
            if atom4_base > 0 {
                body.push(format!("add.u32 %r_p_off, %r_p_off, {atom4_base};"));
            }
            body.push(format!("add.u32 %r_p_off, %r_p_off, {dst_base_reg};"));
            body.push(format!(
                "{pfx}st.shared.v4.f32 [%r_p_off], {{{val_prefix}4, {val_prefix}5, {val_prefix}6, {val_prefix}7}};"
            ));
        }
        MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("FP4 attention rejected in to_isa_request"),
    }
}

/// Emits swizzled 8-element row chunk load from SMEM into `%f_p0..%f_p7` (`f32`), matching
/// `emit_store_8_elems_swizzled` bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn emit_load_8_elems_swizzled(
    body: &mut Vec<String>,
    dtype: MmaDType,
    p_swizzle: SwizzleMode,
    rows: u32,
    block_kv: u32,
    src_base_reg: &str,
    row_reg: &str,
    col_base: u32,
    dst_prefix: &str,
    pred: Option<&str>,
) {
    let pfx = pred.map_or_else(String::new, |p| format!("@{p} "));
    let p_atom_bytes = tma_atom_bytes(dtype, p_swizzle, block_kv).max(16);
    let p_swz_mask = p_swizzle.tma_xor_mask();
    let elem_bytes = (dtype.element_bits() / 8).max(1);
    let col_bytes = col_base * elem_bytes;
    let atom_idx = col_bytes / p_atom_bytes;
    let in_atom_bytes = col_bytes % p_atom_bytes;
    let atom_base_off = atom_idx * rows * p_atom_bytes;
    body.push(format!(
        "mad.lo.u32 %r_p_off, {row_reg}, {p_atom_bytes}, {in_atom_bytes};"
    ));
    if p_swz_mask != 0 {
        body.push("shr.u32 %r_swz, %r_p_off, 3;".into());
        body.push(format!("and.b32 %r_swz, %r_swz, {p_swz_mask};"));
        body.push("xor.b32 %r_p_off, %r_p_off, %r_swz;".into());
    }
    if atom_base_off > 0 {
        body.push(format!("add.u32 %r_p_off, %r_p_off, {atom_base_off};"));
    }
    body.push(format!("add.u32 %r_p_off, %r_p_off, {src_base_reg};"));
    match dtype {
        MmaDType::Bf16 => {
            body.push(format!(
                "{pfx}ld.shared.v4.b32 {{%r_p0, %r_p1, %r_p2, %r_p3}}, [%r_p_off];"
            ));
            for pair in 0..4u32 {
                let lo = pair * 2;
                let hi = lo + 1;
                body.push(format!("shl.b32 %r_cvt, %r_p{pair}, 16;"));
                body.push(format!("mov.b32 {dst_prefix}{lo}, %r_cvt;"));
                body.push(format!("and.b32 %r_cvt, %r_p{pair}, 0xFFFF0000;"));
                body.push(format!("mov.b32 {dst_prefix}{hi}, %r_cvt;"));
            }
        }
        MmaDType::F16 => {
            body.push(format!(
                "{pfx}ld.shared.v4.b32 {{%r_p0, %r_p1, %r_p2, %r_p3}}, [%r_p_off];"
            ));
            for pair in 0..4u32 {
                let lo = pair * 2;
                let hi = lo + 1;
                body.push(format!("mov.b32 {{%h_p0, %h_p1}}, %r_p{pair};"));
                body.push(format!("cvt.f32.f16 {dst_prefix}{lo}, %h_p0;"));
                body.push(format!("cvt.f32.f16 {dst_prefix}{hi}, %h_p1;"));
            }
        }
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
            let cvt = if matches!(dtype, MmaDType::F8E5M2) {
                "cvt.rn.f16x2.e5m2x2"
            } else {
                "cvt.rn.f16x2.e4m3x2"
            };
            body.push(format!(
                "{pfx}ld.shared.v4.b16 {{%h_p0, %h_p1, %h_p2, %h_p3}}, [%r_p_off];"
            ));
            for pair in 0..4u32 {
                let lo = pair * 2;
                let hi = lo + 1;
                body.push(format!("{cvt} %r_cvt, %h_p{pair};"));
                body.push("mov.b32 {%h_u0, %h_u1}, %r_cvt;".into());
                body.push(format!("cvt.f32.f16 {dst_prefix}{lo}, %h_u0;"));
                body.push(format!("cvt.f32.f16 {dst_prefix}{hi}, %h_u1;"));
            }
        }
        MmaDType::Tf32 => {
            body.push(format!(
                "{pfx}ld.shared.v4.f32 {{{dst_prefix}0, {dst_prefix}1, {dst_prefix}2, {dst_prefix}3}}, [%r_p_off];"
            ));
            let col4_bytes = (col_base + 4) * elem_bytes;
            let atom4_idx = col4_bytes / p_atom_bytes;
            let in_atom4_bytes = col4_bytes % p_atom_bytes;
            let atom4_base = atom4_idx * rows * p_atom_bytes;
            body.push(format!(
                "mad.lo.u32 %r_p_off, {row_reg}, {p_atom_bytes}, {in_atom4_bytes};"
            ));
            if p_swz_mask != 0 {
                body.push("shr.u32 %r_swz, %r_p_off, 3;".into());
                body.push(format!("and.b32 %r_swz, %r_swz, {p_swz_mask};"));
                body.push("xor.b32 %r_p_off, %r_p_off, %r_swz;".into());
            }
            if atom4_base > 0 {
                body.push(format!("add.u32 %r_p_off, %r_p_off, {atom4_base};"));
            }
            body.push(format!("add.u32 %r_p_off, %r_p_off, {src_base_reg};"));
            body.push(format!(
                "{pfx}ld.shared.v4.f32 {{{dst_prefix}4, {dst_prefix}5, {dst_prefix}6, {dst_prefix}7}}, [%r_p_off];"
            ));
        }
        MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("FP4 attention rejected in to_isa_request"),
    }
}

/// Issues one complete Blackwell `tcgen05.mma.cta_group::1` contraction loop + `tcgen05.commit`
/// onto `bar_off` without waiting (allowing independent MMAs on disjoint TMEM columns to pipeline).
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_gemm_issue(
    body: &mut Vec<String>,
    dtype: MmaDType,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    a_swizzle: SwizzleMode,
    b_swizzle: SwizzleMode,
    a_base_reg: &str,
    b_base_reg: &str,
    tmem_dst_reg: &str,
    acc_pred: &str,
    bar_off: u32,
) {
    let tk = dtype.tcgen05_k();
    let kind = dtype.tcgen05_kind();
    let steps = (k_dim / tk).max(1);
    let sub_k_bytes = dtype.checked_tile_bytes(tk).unwrap_or(32);

    let (a_lbo, a_sbo) = if a_mn_major {
        swizzle_mn_major_lbo_sbo(a_swizzle, k_dim)
    } else {
        swizzle_lbo_sbo(a_swizzle)
    };
    let (b_lbo, b_sbo) = if b_mn_major {
        swizzle_mn_major_lbo_sbo(b_swizzle, k_dim)
    } else {
        swizzle_lbo_sbo(b_swizzle)
    };
    let a_desc_base = encode_tcgen05_smem_desc(0, a_lbo, a_sbo, 0, a_swizzle);
    let b_desc_base = encode_tcgen05_smem_desc(0, b_lbo, b_sbo, 0, b_swizzle);
    let a_atom_bytes = tma_atom_bytes(dtype, a_swizzle, if a_mn_major { m_rows } else { k_dim });
    let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, if b_mn_major { n_cols } else { k_dim });
    let idesc = encode_tcgen05_idesc_major(dtype, m_rows, n_cols, a_mn_major, b_mn_major);

    body.push(format!("mov.u32 %r_idesc, {idesc:#010x};"));
    for s in 0..steps {
        let a_off = if a_mn_major {
            s * tk * a_atom_bytes
        } else {
            tma_atom_subtile_offset(m_rows, a_atom_bytes, sub_k_bytes, s)
        };
        let b_off = if b_mn_major {
            s * tk * b_atom_bytes
        } else {
            tma_atom_subtile_offset(n_cols, b_atom_bytes, sub_k_bytes, s)
        };
        let acc = if s == 0 { acc_pred } else { "%p_acc_one" };
    body.extend([
        format!("add.u32 %r_step_a, {a_base_reg}, {a_off};"),
        format!("add.u32 %r_step_b, {b_base_reg}, {b_off};"),
    ]);
    super::emit_smem_desc_addr(body, "%rd_desc_a", &format!("{a_desc_base:#018x}"), "%r_step_a", "%rd_tmp");
    super::emit_smem_desc_addr(body, "%rd_desc_b", &format!("{b_desc_base:#018x}"), "%r_step_b", "%rd_tmp");
    body.push(format!(
        "@%p_w0 tcgen05.mma.cta_group::1.{kind} [{tmem_dst_reg}], %rd_desc_a, %rd_desc_b, %r_idesc, {acc};"
    ));
    }
    body.push(format!(
        "@%p_w0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_smem32 + {bar_off}];"
    ));
}

/// Spins on `bar_off` for `phase_reg` parity completion, optionally toggling `phase_reg`.
fn emit_mbarrier_wait_phase(
    body: &mut Vec<String>,
    bar_off: u32,
    phase_reg: &str,
    toggle_phase: bool,
    tag: &str,
) {
    body.extend([
        format!("L_WAIT_{tag}:"),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {bar_off}], {phase_reg};"),
        format!("@!%p_done bra L_WAIT_{tag};"),
        // The products read shared memory that later steps rewrite with ordinary stores.
        "fence.proxy.async.shared::cta;".into(),
    ]);
    if toggle_phase {
        body.push(format!("xor.b32 {phase_reg}, {phase_reg}, 1;"));
    }
}

/// Emits one complete Blackwell `tcgen05.mma.cta_group::1` contraction loop + mbarrier commit/wait.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_gemm(
    body: &mut Vec<String>,
    dtype: MmaDType,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    a_swizzle: SwizzleMode,
    b_swizzle: SwizzleMode,
    a_base_reg: &str,
    b_base_reg: &str,
    tmem_dst_reg: &str,
    acc_pred: &str,
    bar_off: u32,
    tag: &str,
) {
    emit_tcgen05_gemm_issue(
        body,
        dtype,
        m_rows,
        n_cols,
        k_dim,
        a_mn_major,
        b_mn_major,
        a_swizzle,
        b_swizzle,
        a_base_reg,
        b_base_reg,
        tmem_dst_reg,
        acc_pred,
        bar_off,
    );
    emit_mbarrier_wait_phase(body, bar_off, "%r_mma_phase", true, tag);
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) KV-stationary FlashAttention-4 Backward (`dQ`, `dK`, `dV`).
///
/// TMEM layout (`2 * head_dim + max(block_kv, head_dim)` columns):
/// - `[0 .. head_dim)`: stationary `dK[block_kv, head_dim]`
/// - `[head_dim .. 2 * head_dim)`: stationary `dV[block_kv, head_dim]`
/// - `[2 * head_dim ..)`: scratch reused sequentially for `S`, `dP`, and `dQ_tile`
pub(super) fn build_blackwell_tcgen05_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    let raw_kv_tile = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_dim)
        .unwrap_or(0);
    let kv_tile_aligned = align_up(raw_kv_tile, 1024);
    let raw_q_tile = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_dim)
        .unwrap_or(0);
    let q_tile_aligned = align_up(raw_q_tile, 1024);
    let p_bytes = align_up(
        spec.dtype
            .checked_tile_bytes(spec.block_q * spec.block_kv)
            .unwrap_or(0),
        1024,
    );
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, spec.head_dim, spec.swizzle);

    // SMEM layout: [barriers + tmem_slot (1024B) | K | V | Q | dO | P | dS]
    let kv_bar_off = 0u32;
    let q_bar_off = 8u32;
    let mma_bar_off = 16u32;
    let tmem_slot_off = 32u32;
    let dq_bar_off = 40u32;
    let dv_bar_off = 48u32;
    let dk_bar_off = 56u32;
    let k_off = 1024u32;
    let v_off = k_off + kv_tile_aligned;
    let q_off = v_off + kv_tile_aligned;
    let do_off = q_off + q_tile_aligned;
    let p_off = do_off + q_tile_aligned;
    let ds_off = p_off + p_bytes;

    let kv_tx_bytes = raw_kv_tile * 2;
    let q_tx_bytes = raw_q_tile * 2;
    let s_col_chunks = (spec.block_kv / 8).max(1);
    let d_col_chunks = (spec.head_dim / 8).max(1);
    let dv_tmem_off = spec.head_dim;
    let scratch_tmem_off = spec.head_dim * 2;

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bid_kv_blk, %ctaid.x;".into(),
        "mov.u32 %r_bid_kv, %ctaid.y;".into(),
        format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        "mov.u64 %rd_tmap_q, tmap_q;".into(),
        "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
        "mov.u64 %rd_tmap_do, tmap_do;".into(),
        "cvta.param.u64 %rd_tmap_do, %rd_tmap_do;".into(),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
        "ld.param.u64 %rd_dq_base, [ptr_dq];".into(),
        "cvta.to.global.u64 %rd_dq_base, %rd_dq_base;".into(),
        "ld.param.u64 %rd_dk_base, [ptr_dk];".into(),
        "cvta.to.global.u64 %rd_dk_base, %rd_dk_base;".into(),
        "ld.param.u64 %rd_dv_base, [ptr_dv];".into(),
        "cvta.to.global.u64 %rd_dv_base, %rd_dv_base;".into(),
    ]);
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
        body.push("rcp.approx.ftz.f32 %f_inv_cap, %f_cap;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
        format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
        format!("add.u32 %r_do_addr, %r_smem32, {do_off};"),
        format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
        format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {kv_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {q_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {mma_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dq_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dv_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dk_bar_off}], 1;"),
        "@!%p_alloc bra L_BWD_AFTER_ALLOC;".into(),
        format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_smem32 + {tmem_slot_off}], {tmem_columns};"),
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into(),
        "L_BWD_AFTER_ALLOC:".into(),
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {tmem_slot_off}];"),
        format!("add.u32 %r_tmem_dv, %r_tmem_dk, {dv_tmem_off};"),
        format!("add.u32 %r_tmem_scr, %r_tmem_dk, {scratch_tmem_off};"),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        "add.u32 %r_tmem_dv_row, %r_tmem_row, %r_tmem_dv;".into(),
        "add.u32 %r_tmem_scr_row, %r_tmem_row, %r_tmem_scr;".into(),
    ]);
    emit_tcgen05_local_row_map(
        &mut body,
        spec.block_q,
        "%r_tid",
        "%r_warp",
        "%r_local_q",
        "%p_active_q",
        "%r_lane",
    );
    emit_tcgen05_local_row_map(
        &mut body,
        spec.block_kv,
        "%r_tid",
        "%r_warp",
        "%r_local_kv",
        "%p_active_kv",
        "%r_lane",
    );
    body.extend([
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
        // Load stationary K and V once via TMA.
        format!("@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {kv_bar_off}], {kv_tx_bytes};"),
    ]);
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_kv,
        "%r_k_addr",
        "%rd_tmap_k",
        "%r_kv_base",
        "%r_bid_kv",
        &format!("%r_smem32 + {kv_bar_off}"),
    );
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_kv,
        "%r_v_addr",
        "%rd_tmap_v",
        "%r_kv_base",
        "%r_bid_kv",
        &format!("%r_smem32 + {kv_bar_off}"),
    );
    body.extend([
        "L_WAIT_KV_INIT:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {kv_bar_off}], 0;"),
        "@!%p_done bra L_WAIT_KV_INIT;".into(),
        "mov.u32 %r_q_phase, 0;".into(),
        "mov.u32 %r_mma_phase, 0;".into(),
        "mov.u32 %r_iter_phase, 0;".into(),
        "mov.u32 %r_g, 0;".into(),
        "L_GQA_LOOP:".into(),
        format!("setp.ge.u32 %p_gqa_end, %r_g, {};", spec.gqa_ratio),
        "@%p_gqa_end bra L_BWD_EPILOGUE;".into(),
        format!("mad.lo.u32 %r_bid_bh, %r_bid_kv, {}, %r_g;", spec.gqa_ratio),
    ]);
    emit_q_loop_bounds(&mut body, spec);
    body.extend([
        "L_Q_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_q, %r_q_end;".into(),
        "@%p_q_end bra L_GQA_NEXT;".into(),
        format!("@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {q_bar_off}], {q_tx_bytes};"),
    ]);
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_q,
        "%r_q_addr",
        "%rd_tmap_q",
        "%r_q",
        "%r_bid_bh",
        &format!("%r_smem32 + {q_bar_off}"),
    );
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_q,
        "%r_do_addr",
        "%rd_tmap_do",
        "%r_q",
        "%r_bid_bh",
        &format!("%r_smem32 + {q_bar_off}"),
    );
    body.extend([
        "L_WAIT_Q_TILE:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {q_bar_off}], %r_q_phase;"),
        "@!%p_done bra L_WAIT_Q_TILE;".into(),
        "xor.b32 %r_q_phase, %r_q_phase, 1;".into(),
        "add.u32 %r_q_tok, %r_q, %r_local_q;".into(),
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "mov.f32 %f_lse, 0f00000000;".into(),
        "mov.f32 %f_drow, 0f00000000;".into(),
        "and.pred %p_load_q, %p_active_q, %p_in_q;".into(),
        "@!%p_load_q bra L_SKIP_LSE_DROW;".into(),
        "mul.wide.u32 %rd_off, %r_bid_bh, %r_seq_q;".into(),
        "cvt.u64.u32 %rd_tmp, %r_q_tok;".into(),
        "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
        "shl.b64 %rd_off, %rd_off, 2;".into(),
        "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
        "ld.global.f32 %f_lse, [%rd_ptr];".into(),
        "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
        "ld.global.f32 %f_drow, [%rd_ptr];".into(),
        "L_SKIP_LSE_DROW:".into(),
    ]);

    // Step 1: S = Q @ K^T -> TMEM scratch [0..block_kv)
    emit_tcgen05_gemm(
        &mut body,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        false,
        false,
        d_swizzle,
        d_swizzle,
        "%r_q_addr",
        "%r_k_addr",
        "%r_tmem_scr",
        "%p_acc_zero",
        mma_bar_off,
        "S",
    );
    body.push("tcgen05.fence::after_thread_sync;".into());
    // Step 2: compute P and P_scaled = P * dcap * scale_ln; store P -> smem_p, P_scaled -> smem_ds.
    for chunk in 0..s_col_chunks {
        let col_base = chunk * 8;
        body.extend([
            format!("add.u32 %r_tmem_col, %r_tmem_scr_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
        ]);
        for c in 0..8u32 {
            let col = col_base + c;
            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
            body.push(format!("mul.f32 %f_s{c}, %f_s{c}, %f_scale;"));
            if spec.softcap {
                body.push(format!("mul.f32 %f_sc_z, %f_s{c}, %f_inv_cap;"));
                super::emit_softcap_from_z_f32(
                    &mut body,
                    "%f_sc_z",
                    &format!("%f_s{c}"),
                    "%f_cap",
                    Some("%f_dcap"),
                    false,
                );
            }
            emit_score_mask_pred(&mut body, spec, "%r_q_tok", "%r_kv_tok");
            body.push(format!("sub.f32 %f_p{c}, %f_s{c}, %f_lse;"));
            body.push(format!("ex2.approx.f32 %f_p{c}, %f_p{c};"));
            body.push(format!("selp.f32 %f_p{c}, %f_p{c}, 0f00000000, %p_mask;"));
            if spec.softcap {
                body.push(format!("mul.f32 %f_s{c}, %f_p{c}, %f_dcap;"));
                body.push(format!("mul.f32 %f_s{c}, %f_s{c}, %f_scale_ln;"));
            } else {
                body.push(format!("mul.f32 %f_s{c}, %f_p{c}, %f_scale_ln;"));
            }
            body.push(format!("selp.f32 %f_s{c}, %f_s{c}, 0f00000000, %p_mask;"));
        }
        emit_store_8_elems_swizzled(
            &mut body,
            spec.dtype,
            p_swizzle,
            spec.block_q,
            spec.block_kv,
            "%r_p_addr",
            "%r_local_q",
            col_base,
            "%f_p",
            Some("%p_active_q"),
        );
        emit_store_8_elems_swizzled(
            &mut body,
            spec.dtype,
            p_swizzle,
            spec.block_q,
            spec.block_kv,
            "%r_ds_addr",
            "%r_local_q",
            col_base,
            "%f_s",
            Some("%p_active_q"),
        );
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);

    // Step 3: dP = dO @ V^T -> TMEM scratch [0..block_kv)
    emit_tcgen05_gemm(
        &mut body,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        false,
        false,
        d_swizzle,
        d_swizzle,
        "%r_do_addr",
        "%r_v_addr",
        "%r_tmem_scr",
        "%p_acc_zero",
        mma_bar_off,
        "DP",
    );
    body.push("tcgen05.fence::after_thread_sync;".into());
    // Step 4: dS = P_scaled * (dP - D_row) -> overwrite smem_ds (swizzled).
    for chunk in 0..s_col_chunks {
        let col_base = chunk * 8;
        emit_load_8_elems_swizzled(
            &mut body,
            spec.dtype,
            p_swizzle,
            spec.block_q,
            spec.block_kv,
            "%r_ds_addr",
            "%r_local_q",
            col_base,
            "%f_p",
            Some("%p_active_q"),
        );
        body.extend([
            format!("add.u32 %r_tmem_col, %r_tmem_scr_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
        ]);
        for c in 0..8u32 {
            body.push(format!("setp.eq.f32 %p_m2, %f_p{c}, 0f00000000;"));
            body.push(format!("sub.f32 %f_s{c}, %f_s{c}, %f_drow;"));
            body.push(format!("mul.f32 %f_s{c}, %f_p{c}, %f_s{c};"));
            body.push(format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"));
        }
        emit_store_8_elems_swizzled(
            &mut body,
            spec.dtype,
            p_swizzle,
            spec.block_q,
            spec.block_kv,
            "%r_ds_addr",
            "%r_local_q",
            col_base,
            "%f_s",
            Some("%p_active_q"),
        );
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);

    // Steps 5–7 write disjoint TMEM slices (`tmem_scr`, `tmem_dv`, `tmem_dk`) from read-only SMEM
    // (`dS`, `K`, `P`, `dO`, `Q`) and commit to dedicated mbarriers (`dq_bar`, `dv_bar`, `dk_bar`)
    // so (a) no mbarrier is ever reused before a full-CTA `bar.sync 0` and (b) issuing `dQ` first
    // overlaps `dQ`'s global atomic-add epilogue with `tcgen05` executing `dV` and `dK`.
    emit_tcgen05_gemm_issue(
        &mut body,
        spec.dtype,
        spec.block_q,
        spec.head_dim,
        spec.block_kv,
        false,
        true,
        p_swizzle,
        d_swizzle,
        "%r_ds_addr",
        "%r_k_addr",
        "%r_tmem_scr",
        "%p_acc_zero",
        dq_bar_off,
    );
    emit_tcgen05_gemm_issue(
        &mut body,
        spec.dtype,
        spec.block_kv,
        spec.head_dim,
        spec.block_q,
        true,
        true,
        p_swizzle,
        d_swizzle,
        "%r_p_addr",
        "%r_do_addr",
        "%r_tmem_dv",
        "%p_acc_kv",
        dv_bar_off,
    );
    emit_tcgen05_gemm_issue(
        &mut body,
        spec.dtype,
        spec.block_kv,
        spec.head_dim,
        spec.block_q,
        true,
        true,
        p_swizzle,
        d_swizzle,
        "%r_ds_addr",
        "%r_q_addr",
        "%r_tmem_dk",
        "%p_acc_kv",
        dk_bar_off,
    );
    body.push("setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into());
    emit_mbarrier_wait_phase(&mut body, dq_bar_off, "%r_iter_phase", false, "DQ");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "mul.wide.u32 %rd_off, %r_bid_bh, %r_seq_q;".into(),
        "cvt.u64.u32 %rd_tmp, %r_q_tok;".into(),
        "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.head_dim * 4),
        "add.u64 %rd_ptr, %rd_dq_base, %rd_off;".into(),
    ]);
    for chunk in 0..d_col_chunks {
        let col_base = chunk * 8;
        body.extend([
            format!("add.u32 %r_tmem_col, %r_tmem_scr_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
        ]);
        for c in 0..8u32 {
            let byte_off = (col_base + c) * 4;
            body.push(format!(
                "@%p_load_q red.global.add.f32 [%rd_ptr + {byte_off}], %f_s{c};"
            ));
        }
    }
    emit_mbarrier_wait_phase(&mut body, dv_bar_off, "%r_iter_phase", false, "DV");
    emit_mbarrier_wait_phase(&mut body, dk_bar_off, "%r_iter_phase", true, "DK");
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("add.u32 %r_q, %r_q, {};", spec.block_q),
        "bra L_Q_LOOP;".into(),
        "L_GQA_NEXT:".into(),
        "add.u32 %r_g, %r_g, 1;".into(),
        "bra L_GQA_LOOP;".into(),
        // Epilogue: store stationary dK and dV once directly to ptr_dk and ptr_dv.
        "L_BWD_EPILOGUE:".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "add.u32 %r_kv_tok, %r_kv_base, %r_local_kv;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "and.pred %p_in_kv, %p_in_kv, %p_active_kv;".into(),
        "mul.wide.u32 %rd_off, %r_bid_kv, %r_seq_kv;".into(),
        "cvt.u64.u32 %rd_tmp, %r_kv_tok;".into(),
        "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.head_dim * 4),
        "add.u64 %rd_dk_ptr, %rd_dk_base, %rd_off;".into(),
        "add.u64 %rd_dv_ptr, %rd_dv_base, %rd_off;".into(),
    ]);
    for c in 0..8u32 {
        body.push(format!("mov.f32 %f_s{c}, 0f00000000;"));
        body.push(format!("mov.f32 %f_p{c}, 0f00000000;"));
    }
    for chunk in 0..d_col_chunks {
        let col_base = chunk * 8;
        body.extend([
            format!("@!%p_acc_kv bra L_STORE_DKV_{chunk};"),
            format!("add.u32 %r_tmem_col, %r_tmem_dk_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7}, [%r_tmem_col];".into(),
            format!("add.u32 %r_tmem_col, %r_tmem_dv_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_p0, %f_p1, %f_p2, %f_p3, %f_p4, %f_p5, %f_p6, %f_p7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
            format!("L_STORE_DKV_{chunk}:"),
        ]);
        for c in 0..8u32 {
            let byte_off = (col_base + c) * 4;
            body.push(format!("@%p_in_kv st.global.f32 [%rd_dk_ptr + {byte_off}], %f_s{c};"));
            body.push(format!("@%p_in_kv st.global.f32 [%rd_dv_ptr + {byte_off}], %f_p{c};"));
        }
    }
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "@!%p_alloc bra L_BWD_EXIT;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_dk, {tmem_columns};"),
        "L_BWD_EXIT:".into(),
    ]);
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_alloc",
                    "%p_done",
                    "%p_active_q",
                    "%p_active_kv",
                    "%p_acc_zero",
                    "%p_acc_one",
                    "%p_acc_kv",
                    "%p_gqa_end",
                    "%p_q_end",
                    "%p_in_q",
                    "%p_in_kv",
                    "%p_load_q",
                    "%p_mask",
                    "%p_m2",
                ],
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_tmem_dk", "%r_tmem_dv", "%r_tmem_scr", "%r_idesc"],
            ),
            PtxRegDecl::bank(PtxType::B16, "%h_p", 4),
            PtxRegDecl::named(PtxType::B16, &["%h_u0", "%h_u1"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_local_q",
                    "%r_local_kv",
                    "%r_bid_kv_blk",
                    "%r_bid_kv",
                    "%r_bid_bh",
                    "%r_g",
                    "%r_kv_base",
                    "%r_kv_tok",
                    "%r_warp",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_q",
                    "%r_q_end",
                    "%r_q_lim",
                    "%r_q_tok",
                    "%r_win_hi",
                    "%r_smem32",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_q_addr",
                    "%r_do_addr",
                    "%r_p_addr",
                    "%r_ds_addr",
                    "%r_tmem_row",
                    "%r_tmem_dk_row",
                    "%r_tmem_dv_row",
                    "%r_tmem_scr_row",
                    "%r_tmem_col",
                    "%r_q_phase",
                    "%r_mma_phase",
                    "%r_iter_phase",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_p_off",
                    "%r_swz",
                    "%r_cvt",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_tmap_do",
                    "%rd_lse_base",
                    "%rd_drow_base",
                    "%rd_dq_base",
                    "%rd_dk_base",
                    "%rd_dv_base",
                    "%rd_tmp",
                    "%rd_off",
                    "%rd_ptr",
                    "%rd_dk_ptr",
                    "%rd_dv_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_p", 8),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_scale_ln",
                    "%f_cap",
                    "%f_inv_cap",
                    "%f_sc_z",
                    "%f_sc_e",
                    "%f_sc_den",
                    "%f_lse",
                    "%f_drow",
                    "%f_tmp",
                    "%f_t",
                    "%f_dcap",
                ],
            ),
        ],
        body: body.into(),
    }
}

/// Emits swizzled 2-row (`row0 = %r_local_q`, `row1 = %r_local_q + 8`) BF16/F16 SMEM pair store
/// from Table-139 4-lane fragment registers (`%f_v{r0..r0+3}` for every 8-col group `g in 0..s_groups`).
#[allow(clippy::too_many_arguments)]
fn emit_two_row_fragment_store_smem(
    body: &mut Vec<String>,
    dtype: MmaDType,
    uses_tma: bool,
    swizzle: SwizzleMode,
    rows: u32,
    block_kv: u32,
    s_groups: u32,
    dst_base_reg: &str,
    val_prefix: &str,
) {
    let pack_op = match dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    let row_bytes = dtype.checked_tile_bytes(block_kv).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, block_kv);
    body.push("shl.b32 %r_col_b, %r_col_lane, 2;".into()); // col_lane * 2 elems * 2B = col_lane * 4B
    for g in 0..s_groups {
        let byte_col = g * 16; // 8 BF16/F16 elems = 16 bytes
        let r0 = g * 4;
        for (row_reg, lo, hi) in [
            ("%r_local_q", r0, r0 + 1),
            ("%r_local_q1", r0 + 2, r0 + 3),
        ] {
            body.push(format!("{pack_op} %r_pack, {val_prefix}{hi}, {val_prefix}{lo};"));
            emit_smem_ld_addr(
                body,
                "%r_p_off",
                dst_base_reg,
                row_reg,
                "%r_col_b",
                rows,
                row_bytes,
                atom_bytes,
                byte_col,
                uses_tma,
                swizzle,
                "%r_swz",
            );
            body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
        }
    }
}

/// Shared 2-row backward softmax + softcap derivative + mask + `P`/`dS` SMEM staging for Hopper
/// WGMMA (`sm_90a`) and Ampere/Ada/SM120 `mma.sync` (identical Table-139 4-lane fragment layout).
fn emit_two_row_bwd_p_and_ds_stage(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    uses_tma: bool,
    p_swizzle: SwizzleMode,
    s_groups: u32,
) {
    body.push("shl.b32 %r_kv_col, %r_col_lane, 1;".into());
    for g in 0..s_groups {
        let base_col = g * 8;
        let r0 = g * 4;
        for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
            let col_off = base_col + col_delta;
            body.push("add.u32 %r_kv_tok, %r_kv_base, %r_kv_col;".into());
            if col_off > 0 {
                body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
            }
            for (q_reg, idx, lse_reg, drow_reg) in [
                ("%r_q_tok", top_r, "%f_lse0", "%f_drow0"),
                ("%r_q_tok1", bot_r, "%f_lse1", "%f_drow1"),
            ] {
                body.push(format!("mul.f32 %f_s{idx}, %f_s{idx}, %f_scale;"));
                if spec.softcap {
                    body.push(format!("mul.f32 %f_sc_z, %f_s{idx}, %f_inv_cap;"));
                    super::emit_softcap_from_z_f32(
                        body,
                        "%f_sc_z",
                        &format!("%f_s{idx}"),
                        "%f_cap",
                        Some("%f_dcap"),
                        false,
                    );
                }
                emit_score_mask_pred(body, spec, q_reg, "%r_kv_tok");
                body.push(format!("sub.f32 %f_p_val, %f_s{idx}, {lse_reg};"));
                body.push("ex2.approx.f32 %f_p_val, %f_p_val;".into());
                body.push("selp.f32 %f_p_val, %f_p_val, 0f00000000, %p_mask;".into());
                body.push(format!("sub.f32 %f_ds_val, %f_dp{idx}, {drow_reg};"));
                body.push("mul.f32 %f_ds_val, %f_p_val, %f_ds_val;".into());
                if spec.softcap {
                    body.push("mul.f32 %f_ds_val, %f_ds_val, %f_dcap;".into());
                }
                body.push("mul.f32 %f_ds_val, %f_ds_val, %f_scale_ln;".into());
                body.push("selp.f32 %f_ds_val, %f_ds_val, 0f00000000, %p_mask;".into());
                body.push(format!("mov.f32 %f_s{idx}, %f_p_val;"));
                body.push(format!("mov.f32 %f_dp{idx}, %f_ds_val;"));
            }
        }
    }
    emit_two_row_fragment_store_smem(
        body,
        spec.dtype,
        uses_tma,
        p_swizzle,
        spec.block_q,
        spec.block_kv,
        s_groups,
        "%r_p_addr",
        "%f_s",
    );
    emit_two_row_fragment_store_smem(
        body,
        spec.dtype,
        uses_tma,
        p_swizzle,
        spec.block_q,
        spec.block_kv,
        s_groups,
        "%r_ds_addr",
        "%f_dp",
    );
    if uses_tma {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());
}

/// Emits Table-139 2-row global store or atomic-add (`is_atomic`) of `[rows, head_dim]` registers.
#[allow(clippy::too_many_arguments)]
fn emit_two_row_matrix_write(
    body: &mut Vec<String>,
    head_dim: u32,
    d_groups: u32,
    base_ptr_reg: &str,
    bh_reg: &str,
    seq_reg: &str,
    row0_tok_reg: &str,
    reg_prefix: &str,
    is_atomic: bool,
    lbl_prefix: &str,
) {
    let op = if is_atomic {
        "red.global.add.f32"
    } else {
        "st.global.f32"
    };
    body.extend([
        format!("mul.wide.u32 %rd_bh_off, {bh_reg}, {seq_reg};"),
        format!("mul.lo.u64 %rd_bh_off, %rd_bh_off, {};", head_dim * 4),
        format!("add.u64 %rd_out, {base_ptr_reg}, %rd_bh_off;"),
        "shl.b32 %r_col_base, %r_col_lane, 1;".into(),
    ]);
    for g in 0..d_groups {
        let c_base = g * 8;
        let r0 = g * 4;
        for (dr, r_even, r_odd) in [(0u32, r0, r0 + 1), (8u32, r0 + 2, r0 + 3)] {
            let lbl = format!("{lbl_prefix}_{g}_{dr}");
            body.extend([
                format!("add.u32 %r_row_cur, {row0_tok_reg}, {dr};"),
                format!("setp.lt.u32 %p_in_row, %r_row_cur, {seq_reg};"),
                format!("@!%p_in_row bra {lbl};"),
                format!("mul.wide.u32 %rd_off, %r_row_cur, {head_dim};"),
                format!("add.u32 %r_col_cur, %r_col_base, {c_base};"),
                "cvt.u64.u32 %rd_tmp, %r_col_cur;".into(),
                "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
                "shl.b64 %rd_off, %rd_off, 2;".into(),
                "add.u64 %rd_ptr, %rd_out, %rd_off;".into(),
                format!("{op} [%rd_ptr], {reg_prefix}{r_even};"),
                format!("{op} [%rd_ptr + 4], {reg_prefix}{r_odd};"),
                format!("{lbl}:"),
            ]);
        }
    }
}

/// Emits one complete Hopper SS `wgmma.mma_async` contraction across `k_dim` into `reg_list`.
#[allow(clippy::too_many_arguments)]
fn emit_hopper_wgmma_ss(
    body: &mut Vec<String>,
    dtype: MmaDType,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    a_swizzle: SwizzleMode,
    b_swizzle: SwizzleMode,
    a_base_reg: &str,
    b_base_reg: &str,
    reg_list: &str,
    accumulate: bool,
) {
    let wk = dtype.wgmma_k();
    let steps = (k_dim / wk).max(1);
    let dt = dtype.ptx_elem();
    let sub_k_bytes = dtype.checked_tile_bytes(wk).unwrap_or(32);
    let (a_lbo, a_sbo) = if a_mn_major {
        swizzle_mn_major_lbo_sbo(a_swizzle, k_dim)
    } else {
        swizzle_lbo_sbo(a_swizzle)
    };
    let (b_lbo, b_sbo) = if b_mn_major {
        swizzle_mn_major_lbo_sbo(b_swizzle, k_dim)
    } else {
        swizzle_lbo_sbo(b_swizzle)
    };
    let a_desc_base = encode_smem_matrix_desc(0, a_lbo, a_sbo, 0, a_swizzle);
    let b_desc_base = encode_smem_matrix_desc(0, b_lbo, b_sbo, 0, b_swizzle);
    let a_atom_bytes = tma_atom_bytes(dtype, a_swizzle, if a_mn_major { m_rows } else { k_dim });
    let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, if b_mn_major { n_cols } else { k_dim });
    let ta = u8::from(a_mn_major);
    let tb = u8::from(b_mn_major);

    body.push("wgmma.fence.sync.aligned;".into());
    for s in 0..steps {
        let a_off = if a_mn_major {
            s * wk * a_atom_bytes
        } else {
            tma_atom_subtile_offset(m_rows, a_atom_bytes, sub_k_bytes, s)
        };
        let b_off = if b_mn_major {
            s * wk * b_atom_bytes
        } else {
            tma_atom_subtile_offset(n_cols, b_atom_bytes, sub_k_bytes, s)
        };
        let scale_d = u8::from(accumulate || s > 0);
    body.extend([
        format!("add.u32 %r_step_a, {a_base_reg}, {a_off};"),
        format!("add.u32 %r_step_b, {b_base_reg}, {b_off};"),
    ]);
    super::emit_smem_desc_addr(body, "%rd_desc_a", &format!("{a_desc_base:#018x}"), "%r_step_a", "%rd_tmp");
    super::emit_smem_desc_addr(body, "%rd_desc_b", &format!("{b_desc_base:#018x}"), "%r_step_b", "%rd_tmp");
    body.push(format!(
        "wgmma.mma_async.sync.aligned.m64n{n_cols}k{wk}.f32.{dt}.{dt} {{{reg_list}}}, %rd_desc_a, %rd_desc_b, {scale_d}, 1, 1, {ta}, {tb};"
    ));
    }
    body.push("wgmma.commit_group.sync.aligned;".into());
    body.push("wgmma.wait_group.sync.aligned 0;".into());
}

/// Hopper (`sm_90a`) KV-stationary FlashAttention-3 Backward (`dQ`, `dK`, `dV`) via TMA + SS WGMMA.
/// Uses 128 threads (1 consumer warpgroup owning all 64 rows of `K`/`V` and `Q`/`dO` tiles) so
/// every WGMMA (`Q@K^T`, `dO@V^T`, `P^T@dO`, `dS^T@Q`, `dS@K`) runs with full 64-row coverage.
pub(super) fn build_hopper_wgmma_attn_bwd_kernel(spec: &AttentionCodegenSpec) -> PtxKernel {
    let raw_kv_tile = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_dim)
        .unwrap_or(0);
    let kv_tile_aligned = align_up(raw_kv_tile, 1024);
    let raw_q_tile = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_dim)
        .unwrap_or(0);
    let q_tile_aligned = align_up(raw_q_tile, 1024);
    let p_bytes = align_up(
        spec.dtype
            .checked_tile_bytes(spec.block_q * spec.block_kv)
            .unwrap_or(0),
        1024,
    );
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, spec.head_dim, spec.swizzle);

    let kv_bar_off = 0u32;
    let q_bar_off = 8u32;
    let k_off = 1024u32;
    let v_off = k_off + kv_tile_aligned;
    let q_off = v_off + kv_tile_aligned;
    let do_off = q_off + q_tile_aligned;
    let p_off = do_off + q_tile_aligned;
    let ds_off = p_off + p_bytes;

    let kv_tx_bytes = raw_kv_tile * 2;
    let q_tx_bytes = raw_q_tile * 2;
    let s_groups = (spec.block_kv / 8).max(2);
    let s_regs = s_groups * 4;
    let d_groups = (spec.head_dim / 8).max(2);
    let d_regs = d_groups * 4;
    let s_reg_list = (0..s_regs)
        .map(|i| format!("%f_s{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let dp_reg_list = (0..s_regs)
        .map(|i| format!("%f_dp{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let dk_reg_list = (0..d_regs)
        .map(|i| format!("%f_dk{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let dv_reg_list = (0..d_regs)
        .map(|i| format!("%f_dv{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let dq_reg_list = (0..d_regs)
        .map(|i| format!("%f_dq{i}"))
        .collect::<Vec<_>>()
        .join(", ");

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bid_kv_blk, %ctaid.x;".into(),
        "mov.u32 %r_bid_kv, %ctaid.y;".into(),
        format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_q, %r_warp, 16, %r_group;".into(),
        "add.u32 %r_local_q1, %r_local_q, 8;".into(),
        "add.u32 %r_kv_row0, %r_kv_base, %r_local_q;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        "mov.u64 %rd_tmap_q, tmap_q;".into(),
        "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
        "mov.u64 %rd_tmap_do, tmap_do;".into(),
        "cvta.param.u64 %rd_tmap_do, %rd_tmap_do;".into(),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
        "ld.param.u64 %rd_dq_base, [ptr_dq];".into(),
        "cvta.to.global.u64 %rd_dq_base, %rd_dq_base;".into(),
        "ld.param.u64 %rd_dk_base, [ptr_dk];".into(),
        "cvta.to.global.u64 %rd_dk_base, %rd_dk_base;".into(),
        "ld.param.u64 %rd_dv_base, [ptr_dv];".into(),
        "cvta.to.global.u64 %rd_dv_base, %rd_dv_base;".into(),
    ]);
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
        body.push("rcp.approx.ftz.f32 %f_inv_cap, %f_cap;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
        format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
        format!("add.u32 %r_do_addr, %r_smem32, {do_off};"),
        format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
        format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {kv_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {q_bar_off}], 1;"),
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
    ]);
    for i in 0..d_regs {
        body.push(format!("mov.f32 %f_dk{i}, 0f00000000;"));
        body.push(format!("mov.f32 %f_dv{i}, 0f00000000;"));
    }
    body.push(format!(
        "@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {kv_bar_off}], {kv_tx_bytes};"
    ));
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_kv,
        "%r_k_addr",
        "%rd_tmap_k",
        "%r_kv_base",
        "%r_bid_kv",
        &format!("%r_smem32 + {kv_bar_off}"),
    );
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_kv,
        "%r_v_addr",
        "%rd_tmap_v",
        "%r_kv_base",
        "%r_bid_kv",
        &format!("%r_smem32 + {kv_bar_off}"),
    );
    body.extend([
        "L_WAIT_KV_INIT:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {kv_bar_off}], 0;"),
        "@!%p_done bra L_WAIT_KV_INIT;".into(),
        "mov.u32 %r_q_phase, 0;".into(),
        "mov.u32 %r_g, 0;".into(),
        "L_GQA_LOOP:".into(),
        format!("setp.ge.u32 %p_gqa_end, %r_g, {};", spec.gqa_ratio),
        "@%p_gqa_end bra L_BWD_EPILOGUE;".into(),
        format!("mad.lo.u32 %r_bid_bh, %r_bid_kv, {}, %r_g;", spec.gqa_ratio),
    ]);
    emit_q_loop_bounds(&mut body, spec);
    body.extend([
        "L_Q_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_q, %r_q_end;".into(),
        "@%p_q_end bra L_GQA_NEXT;".into(),
        format!("@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {q_bar_off}], {q_tx_bytes};"),
    ]);
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_q,
        "%r_q_addr",
        "%rd_tmap_q",
        "%r_q",
        "%r_bid_bh",
        &format!("%r_smem32 + {q_bar_off}"),
    );
    emit_tma_3d_tile_atoms(
        &mut body,
        spec.dtype,
        d_swizzle,
        spec.head_dim,
        spec.block_q,
        "%r_do_addr",
        "%rd_tmap_do",
        "%r_q",
        "%r_bid_bh",
        &format!("%r_smem32 + {q_bar_off}"),
    );
    body.extend([
        "L_WAIT_Q_TILE:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {q_bar_off}], %r_q_phase;"),
        "@!%p_done bra L_WAIT_Q_TILE;".into(),
        "xor.b32 %r_q_phase, %r_q_phase, 1;".into(),
        "add.u32 %r_q_tok, %r_q, %r_local_q;".into(),
        "add.u32 %r_q_tok1, %r_q_tok, 8;".into(),
    ]);
    for (q_tok, lse_r, drow_r, lbl) in [
        ("%r_q_tok", "%f_lse0", "%f_drow0", "L_SKIP_LD0"),
        ("%r_q_tok1", "%f_lse1", "%f_drow1", "L_SKIP_LD1"),
    ] {
        body.extend([
            format!("mov.f32 {lse_r}, 0f00000000;"),
            format!("mov.f32 {drow_r}, 0f00000000;"),
            format!("setp.lt.u32 %p_in_row, {q_tok}, %r_seq_q;"),
            format!("@!%p_in_row bra {lbl};"),
            "mul.wide.u32 %rd_off, %r_bid_bh, %r_seq_q;".into(),
            format!("cvt.u64.u32 %rd_tmp, {q_tok};"),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
            "shl.b64 %rd_off, %rd_off, 2;".into(),
            "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
            format!("ld.global.f32 {lse_r}, [%rd_ptr];"),
            "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
            format!("ld.global.f32 {drow_r}, [%rd_ptr];"),
            format!("{lbl}:"),
        ]);
    }

    // 1. S = Q @ K^T  and  2. dP = dO @ V^T
    emit_hopper_wgmma_ss(
        &mut body,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        false,
        false,
        d_swizzle,
        d_swizzle,
        "%r_q_addr",
        "%r_k_addr",
        &s_reg_list,
        false,
    );
    emit_hopper_wgmma_ss(
        &mut body,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        false,
        false,
        d_swizzle,
        d_swizzle,
        "%r_do_addr",
        "%r_v_addr",
        &dp_reg_list,
        false,
    );
    // 3. Softmax + softcap deriv + mask -> stage P & dS to SMEM
    emit_two_row_bwd_p_and_ds_stage(&mut body, spec, true, p_swizzle, s_groups);
    // 4. dV += P^T @ dO  and  5. dK += dS^T @ Q (MN-major × MN-major into stationary regs)
    emit_hopper_wgmma_ss(
        &mut body,
        spec.dtype,
        spec.block_kv,
        spec.head_dim,
        spec.block_q,
        true,
        true,
        p_swizzle,
        d_swizzle,
        "%r_p_addr",
        "%r_do_addr",
        &dv_reg_list,
        true,
    );
    emit_hopper_wgmma_ss(
        &mut body,
        spec.dtype,
        spec.block_kv,
        spec.head_dim,
        spec.block_q,
        true,
        true,
        p_swizzle,
        d_swizzle,
        "%r_ds_addr",
        "%r_q_addr",
        &dk_reg_list,
        true,
    );
    // 6. dQ_tile = dS @ K (K-major × MN-major) -> atomic add into ptr_dq
    emit_hopper_wgmma_ss(
        &mut body,
        spec.dtype,
        spec.block_q,
        spec.head_dim,
        spec.block_kv,
        false,
        true,
        p_swizzle,
        d_swizzle,
        "%r_ds_addr",
        "%r_k_addr",
        &dq_reg_list,
        false,
    );
    emit_two_row_matrix_write(
        &mut body,
        spec.head_dim,
        d_groups,
        "%rd_dq_base",
        "%r_bid_bh",
        "%r_seq_q",
        "%r_q_tok",
        "%f_dq",
        true,
        "L_HP_DQ",
    );
    body.extend([
        "bar.sync 0;".into(),
        format!("add.u32 %r_q, %r_q, {};", spec.block_q),
        "bra L_Q_LOOP;".into(),
        "L_GQA_NEXT:".into(),
        "add.u32 %r_g, %r_g, 1;".into(),
        "bra L_GQA_LOOP;".into(),
        "L_BWD_EPILOGUE:".into(),
    ]);
    emit_two_row_matrix_write(
        &mut body,
        spec.head_dim,
        d_groups,
        "%rd_dk_base",
        "%r_bid_kv",
        "%r_seq_kv",
        "%r_kv_row0",
        "%f_dk",
        false,
        "L_HP_DK",
    );
    emit_two_row_matrix_write(
        &mut body,
        spec.head_dim,
        d_groups,
        "%rd_dv_base",
        "%r_bid_kv",
        "%r_seq_kv",
        "%r_kv_row0",
        "%f_dv",
        false,
        "L_HP_DV",
    );
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true),
        directives: KernelDirectives {
            reqntid: Some([128, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_done",
                    "%p_gqa_end",
                    "%p_q_end",
                    "%p_in_row",
                    "%p_mask",
                    "%p_m2",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_local_q",
                    "%r_local_kv",
                    "%r_bid_kv_blk",
                    "%r_bid_kv",
                    "%r_bid_bh",
                    "%r_g",
                    "%r_kv_base",
                    "%r_kv_row0",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_col_base",
                    "%r_col_cur",
                    "%r_col_b",
                    "%r_row_cur",
                    "%r_local_q1",
                    "%r_q",
                    "%r_q_end",
                    "%r_q_lim",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_win_hi",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_smem32",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_q_addr",
                    "%r_do_addr",
                    "%r_p_addr",
                    "%r_ds_addr",
                    "%r_q_phase",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_p_off",
                    "%r_swz",
                ],
            ),
            PtxRegDecl::named(PtxType::B32, &["%r_pack"]),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_tmap_do",
                    "%rd_lse_base",
                    "%rd_drow_base",
                    "%rd_dq_base",
                    "%rd_dk_base",
                    "%rd_dv_base",
                    "%rd_desc_a",
                    "%rd_desc_b",
                    "%rd_tmp",
                    "%rd_bh_off",
                    "%rd_off",
                    "%rd_ptr",
                    "%rd_out",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dk", d_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dv", d_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dq", d_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_scale_ln",
                    "%f_cap",
                    "%f_inv_cap",
                    "%f_sc_z",
                    "%f_sc_e",
                    "%f_sc_den",
                    "%f_lse0",
                    "%f_lse1",
                    "%f_drow0",
                    "%f_drow1",
                    "%f_tmp",
                    "%f_t",
                    "%f_dcap",
                    "%f_p_val",
                    "%f_ds_val",
                ],
            ),
        ],
        body: body.into(),
    }
}

/// Emits one complete 4-warp `mma.sync.aligned.m16n8k16` contraction from SMEM (`[m_rows, k_dim]`
/// K-major or `[k_dim, m_rows]` MN-major A; `[n_cols, k_dim]` K-major or `[k_dim, n_cols]` MN-major B).
#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_gemm(
    body: &mut Vec<String>,
    dtype: MmaDType,
    uses_tma: bool,
    a_swizzle: SwizzleMode,
    b_swizzle: SwizzleMode,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    a_base_reg: &str,
    b_base_reg: &str,
    acc_prefix: &str,
    zero_acc: bool,
) {
    let mk = dtype.mma_sync_k(); // 16 for BF16/F16
    let k_steps = (k_dim / mk).max(1);
    let n_groups = (n_cols / 8).max(1);
    let acc_regs = n_groups * 4;
    if zero_acc {
        for i in 0..acc_regs {
            body.push(format!("mov.f32 {acc_prefix}{i}, 0f00000000;"));
        }
    }
    let (a_tile_rows, a_inner_elems) = if a_mn_major { (k_dim, m_rows) } else { (m_rows, k_dim) };
    let (b_tile_rows, b_inner_elems) = if b_mn_major { (k_dim, n_cols) } else { (n_cols, k_dim) };
    let a_row_bytes = dtype.checked_tile_bytes(a_inner_elems).unwrap_or(0);
    let b_row_bytes = dtype.checked_tile_bytes(b_inner_elems).unwrap_or(0);
    let a_atom_bytes = tma_atom_bytes(dtype, a_swizzle, a_inner_elems);
    let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, b_inner_elems);
    let ld_a = if a_mn_major {
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
    } else {
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    };
    let ld_b = if b_mn_major {
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"
    } else {
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16"
    };

    for ks in 0..k_steps {
        let k_elem_off = ks * 16;
        let k_byte_off = k_elem_off * 2;
        if a_mn_major {
            // A^T[m, k] stored in SMEM as [k_dim, m_rows]:
            // ldmatrix.x4.trans reads 4 8x8 sub-matrices: rows = k + (lane & 7) + ((lane & 16)>>1),
            // cols = warp*16 + ((lane & 8) ? 8 : 0).
            body.push(format!("add.u32 %r_row_ld, %r_lm_b_row, {k_elem_off};"));
            body.push("shl.b32 %r_col_ld, %r_warp, 5;".into()); // warp * 16 elems * 2B
            body.push("add.u32 %r_col_ld, %r_col_ld, %r_lm_col8_b;".into());
            let split_atoms = uses_tma && a_atom_bytes > 0 && a_atom_bytes < a_row_bytes;
            if split_atoms {
                if a_atom_bytes.is_power_of_two() {
                    let sh = a_atom_bytes.trailing_zeros();
                    let mask = a_atom_bytes - 1;
                    body.push(format!("shr.u32 %r_atom, %r_col_ld, {sh};"));
                    body.push(format!("and.b32 %r_col_ld, %r_col_ld, {mask};"));
                } else {
                    body.push(format!("div.u32 %r_atom, %r_col_ld, {a_atom_bytes};"));
                    body.push(format!("rem.u32 %r_col_ld, %r_col_ld, {a_atom_bytes};"));
                }
            }
            emit_smem_ld_addr(
                body,
                "%r_ld_a",
                a_base_reg,
                "%r_row_ld",
                "%r_col_ld",
                a_tile_rows,
                a_row_bytes,
                a_atom_bytes,
                0,
                uses_tma,
                a_swizzle,
                "%r_swz",
            );
            if split_atoms {
                body.push(format!(
                    "mad.lo.u32 %r_ld_a, %r_atom, {}, %r_ld_a;",
                    a_tile_rows * a_atom_bytes
                ));
            }
        } else {
            // K-major A[m_rows, k_dim]
            emit_smem_ld_addr(
                body,
                "%r_ld_a",
                a_base_reg,
                "%r_warp_arow",
                "%r_lm_acol",
                a_tile_rows,
                a_row_bytes,
                a_atom_bytes,
                k_byte_off,
                uses_tma,
                a_swizzle,
                "%r_swz",
            );
        }
        body.push(format!("{ld_a} {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%r_ld_a];"));
        for ng in 0..n_groups {
            let n_elem_off = ng * 8;
            let n_byte_off = n_elem_off * 2;
            if b_mn_major {
                // MN-major B[k_dim, n_cols]: ldmatrix.x2.trans rows = k + (lane & 15), col = ng * 16B.
                body.push(format!("add.u32 %r_row_ld, %r_lm_b_krow, {k_elem_off};"));
                emit_smem_ld_addr(
                    body,
                    "%r_ld_b",
                    b_base_reg,
                    "%r_row_ld",
                    "%r_zero",
                    b_tile_rows,
                    b_row_bytes,
                    b_atom_bytes,
                    n_byte_off,
                    uses_tma,
                    b_swizzle,
                    "%r_swz",
                );
            } else {
                // K-major B[n_cols, k_dim]
                body.push(format!("add.u32 %r_row_ld, %r_lm_n_row, {n_elem_off};"));
                emit_smem_ld_addr(
                    body,
                    "%r_ld_b",
                    b_base_reg,
                    "%r_row_ld",
                    "%r_lm_bcol",
                    b_tile_rows,
                    b_row_bytes,
                    b_atom_bytes,
                    k_byte_off,
                    uses_tma,
                    b_swizzle,
                    "%r_swz",
                );
            }
            body.push(format!("{ld_b} {{%r_b0, %r_b1}}, [%r_ld_b];"));
            let r0 = ng * 4;
            let acc_quad = format!(
                "{{{acc_prefix}{r0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}",
                r0 + 1,
                r0 + 2,
                r0 + 3
            );
            body.push(dtype.mma_sync_instruction(
                &acc_quad,
                "{%r_a0, %r_a1, %r_a2, %r_a3}",
                "{%r_b0, %r_b1}",
                &acc_quad,
                "%r_zero",
                "%r_zero",
            ));
        }
    }
}

/// Emits 16-byte `cp.async.cg` load of `[rows, head_dim]` BF16/F16 from global pointer `src_base_reg`
/// into SMEM `dst_base_reg` for Ampere/Ada (`!uses_tma`).
#[allow(clippy::too_many_arguments)]
fn emit_cp_async_tile(
    body: &mut Vec<String>,
    row_bytes: u32,
    tile_bytes: u32,
    threads_per_block: u32,
    src_base_reg: &str,
    bh_reg: &str,
    seq_reg: &str,
    row_start_reg: &str,
    dst_base_reg: &str,
    tag: &str,
) {
    let vec_stride = threads_per_block * 16;
    let n_vecs = tile_bytes.div_ceil(vec_stride).max(1);
    for v in 0..n_vecs {
        let off = v * vec_stride;
        if off == 0 {
            body.push("mov.u32 %r_off, %r_tid16;".into());
        } else {
            body.push(format!("add.u32 %r_off, %r_tid16, {off};"));
        }
        body.push(format!("setp.lt.u32 %p_v, %r_off, {tile_bytes};"));
        body.push(format!("@!%p_v bra L_SKIP_{tag}_{v};"));
        let shift = row_bytes.trailing_zeros();
        if row_bytes.is_power_of_two() {
            let mask = row_bytes - 1;
            body.push(format!("shr.u32 %r_lr, %r_off, {shift};"));
            body.push(format!("and.b32 %r_lc, %r_off, {mask};"));
        } else {
            body.push(format!("div.u32 %r_lr, %r_off, {row_bytes};"));
            body.push(format!("rem.u32 %r_lc, %r_off, {row_bytes};"));
        }
        body.push(format!("add.u32 %r_gr, {row_start_reg}, %r_lr;"));
        body.push(format!("setp.lt.u32 %p_in, %r_gr, {seq_reg};"));
        body.push("selp.u32 %r_gr, %r_gr, 0, %p_in;".into());
        body.push(format!("mul.wide.u32 %rd_off, {bh_reg}, {seq_reg};"));
        body.push("cvt.u64.u32 %rd_tmp, %r_gr;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {row_bytes};"));
        body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
        body.push(format!("add.u64 %rd_ptr, {src_base_reg}, %rd_off;"));
        body.push(format!("add.u32 %r_sptr, {dst_base_reg}, %r_off;"));
        body.push("selp.u32 %r_src_sz, 16, 0, %p_in;".into());
        body.push("cp.async.cg.shared.global [%r_sptr], [%rd_ptr], 16, %r_src_sz;".into());
        body.push(format!("L_SKIP_{tag}_{v}:"));
    }
}

/// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) and Blackwell Consumer (`sm_120a`) KV-stationary
/// FlashAttention-2 Backward (`dQ`, `dK`, `dV`) using `mma.sync.aligned.m16n8k16` + `ldmatrix`.
pub(super) fn build_mma_sync_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    threads_per_block: u32,
    uses_tma: bool,
) -> PtxKernel {
    let raw_kv_tile = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_dim)
        .unwrap_or(0);
    let kv_tile_aligned = align_up(raw_kv_tile, 1024);
    let raw_q_tile = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_dim)
        .unwrap_or(0);
    let q_tile_aligned = align_up(raw_q_tile, 1024);
    let p_bytes = align_up(
        spec.dtype
            .checked_tile_bytes(spec.block_q * spec.block_kv)
            .unwrap_or(0),
        1024,
    );
    let row_bytes = spec.dtype.checked_tile_bytes(spec.head_dim).unwrap_or(0);
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, spec.head_dim, spec.swizzle);

    let kv_bar_off = 0u32;
    let q_bar_off = 8u32;
    let k_off = 1024u32;
    let v_off = k_off + kv_tile_aligned;
    let q_off = v_off + kv_tile_aligned;
    let do_off = q_off + q_tile_aligned;
    let p_off = do_off + q_tile_aligned;
    let ds_off = p_off + p_bytes;

    let kv_tx_bytes = raw_kv_tile * 2;
    let q_tx_bytes = raw_q_tile * 2;
    let s_groups = (spec.block_kv / 8).max(2);
    let s_regs = s_groups * 4;
    let d_groups = (spec.head_dim / 8).max(2);
    let d_regs = d_groups * 4;

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_zero, 0;".into(),
        "shl.b32 %r_tid16, %r_tid, 4;".into(),
        "mov.u32 %r_bid_kv_blk, %ctaid.x;".into(),
        "mov.u32 %r_bid_kv, %ctaid.y;".into(),
        format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_q, %r_warp, 16, %r_group;".into(),
        "add.u32 %r_local_q1, %r_local_q, 8;".into(),
        "add.u32 %r_kv_row0, %r_kv_base, %r_local_q;".into(),
        // ldmatrix lane offsets:
        // - K-major A x4: row = warp*16 + (lane & 15), col = (lane & 16) ? 16B : 0B
        "and.b32 %r_lm_arow, %r_lane, 15;".into(),
        "mad.lo.u32 %r_warp_arow, %r_warp, 16, %r_lm_arow;".into(),
        "and.b32 %r_lm_acol, %r_lane, 16;".into(),
        // - K-major B x2: row = lane & 7, col = ((lane >> 3) & 1) * 16B
        "and.b32 %r_lm_n_row, %r_lane, 7;".into(),
        "shr.u32 %r_lm_bcol, %r_lane, 3;".into(),
        "and.b32 %r_lm_bcol, %r_lm_bcol, 1;".into(),
        "shl.b32 %r_lm_bcol, %r_lm_bcol, 4;".into(),
        // - MN-major A x4.trans: row_in_k = (lane & 7) + ((lane & 16) >> 1), col8_b = ((lane >> 3) & 1) * 16B
        "and.b32 %r_lm_b_row, %r_lane, 7;".into(),
        "and.b32 %r_lm_hi, %r_lane, 16;".into(),
        "shr.u32 %r_lm_hi, %r_lm_hi, 1;".into(),
        "add.u32 %r_lm_b_row, %r_lm_b_row, %r_lm_hi;".into(),
        "mov.u32 %r_lm_col8_b, %r_lm_bcol;".into(),
        // - MN-major B x2.trans: row_in_k = lane & 15
        "mov.u32 %r_lm_b_krow, %r_lm_arow;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
        "ld.param.u64 %rd_dq_base, [ptr_dq];".into(),
        "cvta.to.global.u64 %rd_dq_base, %rd_dq_base;".into(),
        "ld.param.u64 %rd_dk_base, [ptr_dk];".into(),
        "cvta.to.global.u64 %rd_dk_base, %rd_dk_base;".into(),
        "ld.param.u64 %rd_dv_base, [ptr_dv];".into(),
        "cvta.to.global.u64 %rd_dv_base, %rd_dv_base;".into(),
    ]);
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
        body.push("rcp.approx.ftz.f32 %f_inv_cap, %f_cap;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
        format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
        format!("add.u32 %r_do_addr, %r_smem32, {do_off};"),
        format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
        format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"),
    ]);
    for i in 0..d_regs {
        body.push(format!("mov.f32 %f_dk{i}, 0f00000000;"));
        body.push(format!("mov.f32 %f_dv{i}, 0f00000000;"));
    }
    if uses_tma {
        body.extend([
            "mov.u64 %rd_tmap_q, tmap_q;".into(),
            "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
            "mov.u64 %rd_tmap_k, tmap_k;".into(),
            "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
            "mov.u64 %rd_tmap_v, tmap_v;".into(),
            "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
            "mov.u64 %rd_tmap_do, tmap_do;".into(),
            "cvta.param.u64 %rd_tmap_do, %rd_tmap_do;".into(),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {kv_bar_off}], 1;"),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {q_bar_off}], 1;"),
            "fence.proxy.async.shared::cta;".into(),
            "bar.sync 0;".into(),
            format!("@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {kv_bar_off}], {kv_tx_bytes};"),
        ]);
        emit_tma_3d_tile_atoms(
            &mut body,
            spec.dtype,
            d_swizzle,
            spec.head_dim,
            spec.block_kv,
            "%r_k_addr",
            "%rd_tmap_k",
            "%r_kv_base",
            "%r_bid_kv",
            &format!("%r_smem32 + {kv_bar_off}"),
        );
        emit_tma_3d_tile_atoms(
            &mut body,
            spec.dtype,
            d_swizzle,
            spec.head_dim,
            spec.block_kv,
            "%r_v_addr",
            "%rd_tmap_v",
            "%r_kv_base",
            "%r_bid_kv",
            &format!("%r_smem32 + {kv_bar_off}"),
        );
        body.extend([
            "L_WAIT_KV_INIT:".into(),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {kv_bar_off}], 0;"),
            "@!%p_done bra L_WAIT_KV_INIT;".into(),
            "mov.u32 %r_q_phase, 0;".into(),
        ]);
    } else {
        body.extend([
            "ld.param.u64 %rd_q_base, [ptr_q];".into(),
            "cvta.to.global.u64 %rd_q_base, %rd_q_base;".into(),
            "ld.param.u64 %rd_k_base, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k_base, %rd_k_base;".into(),
            "ld.param.u64 %rd_v_base, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v_base, %rd_v_base;".into(),
            "ld.param.u64 %rd_do_base, [ptr_do];".into(),
            "cvta.to.global.u64 %rd_do_base, %rd_do_base;".into(),
        ]);
        emit_cp_async_tile(
            &mut body,
            row_bytes,
            raw_kv_tile,
            threads_per_block,
            "%rd_k_base",
            "%r_bid_kv",
            "%r_seq_kv",
            "%r_kv_base",
            "%r_k_addr",
            "K",
        );
        emit_cp_async_tile(
            &mut body,
            row_bytes,
            raw_kv_tile,
            threads_per_block,
            "%rd_v_base",
            "%r_bid_kv",
            "%r_seq_kv",
            "%r_kv_base",
            "%r_v_addr",
            "V",
        );
        body.extend([
            "cp.async.commit_group;".into(),
            "cp.async.wait_group 0;".into(),
            "bar.sync 0;".into(),
        ]);
    }

    body.extend([
        "mov.u32 %r_g, 0;".into(),
        "L_GQA_LOOP:".into(),
        format!("setp.ge.u32 %p_gqa_end, %r_g, {};", spec.gqa_ratio),
        "@%p_gqa_end bra L_BWD_EPILOGUE;".into(),
        format!("mad.lo.u32 %r_bid_bh, %r_bid_kv, {}, %r_g;", spec.gqa_ratio),
    ]);
    emit_q_loop_bounds(&mut body, spec);
    body.extend([
        "L_Q_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_q, %r_q_end;".into(),
        "@%p_q_end bra L_GQA_NEXT;".into(),
    ]);
    if uses_tma {
        body.push(format!(
            "@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {q_bar_off}], {q_tx_bytes};"
        ));
        emit_tma_3d_tile_atoms(
            &mut body,
            spec.dtype,
            d_swizzle,
            spec.head_dim,
            spec.block_q,
            "%r_q_addr",
            "%rd_tmap_q",
            "%r_q",
            "%r_bid_bh",
            &format!("%r_smem32 + {q_bar_off}"),
        );
        emit_tma_3d_tile_atoms(
            &mut body,
            spec.dtype,
            d_swizzle,
            spec.head_dim,
            spec.block_q,
            "%r_do_addr",
            "%rd_tmap_do",
            "%r_q",
            "%r_bid_bh",
            &format!("%r_smem32 + {q_bar_off}"),
        );
        body.extend([
            "L_WAIT_Q_TILE:".into(),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {q_bar_off}], %r_q_phase;"),
            "@!%p_done bra L_WAIT_Q_TILE;".into(),
            "xor.b32 %r_q_phase, %r_q_phase, 1;".into(),
        ]);
    } else {
        emit_cp_async_tile(
            &mut body,
            row_bytes,
            raw_q_tile,
            threads_per_block,
            "%rd_q_base",
            "%r_bid_bh",
            "%r_seq_q",
            "%r_q",
            "%r_q_addr",
            "Q",
        );
        emit_cp_async_tile(
            &mut body,
            row_bytes,
            raw_q_tile,
            threads_per_block,
            "%rd_do_base",
            "%r_bid_bh",
            "%r_seq_q",
            "%r_q",
            "%r_do_addr",
            "DO",
        );
        body.extend([
            "cp.async.commit_group;".into(),
            "cp.async.wait_group 0;".into(),
            "bar.sync 0;".into(),
        ]);
    }

    body.extend([
        "add.u32 %r_q_tok, %r_q, %r_local_q;".into(),
        "add.u32 %r_q_tok1, %r_q_tok, 8;".into(),
    ]);
    for (q_tok, lse_r, drow_r, lbl) in [
        ("%r_q_tok", "%f_lse0", "%f_drow0", "L_SKIP_LD0"),
        ("%r_q_tok1", "%f_lse1", "%f_drow1", "L_SKIP_LD1"),
    ] {
        body.extend([
            format!("mov.f32 {lse_r}, 0f00000000;"),
            format!("mov.f32 {drow_r}, 0f00000000;"),
            format!("setp.lt.u32 %p_in_row, {q_tok}, %r_seq_q;"),
            format!("@!%p_in_row bra {lbl};"),
            "mul.wide.u32 %rd_off, %r_bid_bh, %r_seq_q;".into(),
            format!("cvt.u64.u32 %rd_tmp, {q_tok};"),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
            "shl.b64 %rd_off, %rd_off, 2;".into(),
            "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
            format!("ld.global.f32 {lse_r}, [%rd_ptr];"),
            "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
            format!("ld.global.f32 {drow_r}, [%rd_ptr];"),
            format!("{lbl}:"),
        ]);
    }

    // 1. S = Q @ K^T  and  2. dP = dO @ V^T
    emit_mma_sync_gemm(
        &mut body,
        spec.dtype,
        uses_tma,
        d_swizzle,
        d_swizzle,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        false,
        false,
        "%r_q_addr",
        "%r_k_addr",
        "%f_s",
        true,
    );
    emit_mma_sync_gemm(
        &mut body,
        spec.dtype,
        uses_tma,
        d_swizzle,
        d_swizzle,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        false,
        false,
        "%r_do_addr",
        "%r_v_addr",
        "%f_dp",
        true,
    );
    // 3. Softmax + softcap deriv + mask -> stage P & dS to SMEM
    emit_two_row_bwd_p_and_ds_stage(&mut body, spec, uses_tma, p_swizzle, s_groups);
    // 4. dV += P^T @ dO  and  5. dK += dS^T @ Q
    emit_mma_sync_gemm(
        &mut body,
        spec.dtype,
        uses_tma,
        p_swizzle,
        d_swizzle,
        spec.block_kv,
        spec.head_dim,
        spec.block_q,
        true,
        true,
        "%r_p_addr",
        "%r_do_addr",
        "%f_dv",
        false,
    );
    emit_mma_sync_gemm(
        &mut body,
        spec.dtype,
        uses_tma,
        p_swizzle,
        d_swizzle,
        spec.block_kv,
        spec.head_dim,
        spec.block_q,
        true,
        true,
        "%r_ds_addr",
        "%r_q_addr",
        "%f_dk",
        false,
    );
    // 6. dQ_tile = dS @ K -> atomic add into ptr_dq
    emit_mma_sync_gemm(
        &mut body,
        spec.dtype,
        uses_tma,
        p_swizzle,
        d_swizzle,
        spec.block_q,
        spec.head_dim,
        spec.block_kv,
        false,
        true,
        "%r_ds_addr",
        "%r_k_addr",
        "%f_dq",
        true,
    );
    emit_two_row_matrix_write(
        &mut body,
        spec.head_dim,
        d_groups,
        "%rd_dq_base",
        "%r_bid_bh",
        "%r_seq_q",
        "%r_q_tok",
        "%f_dq",
        true,
        "L_MS_DQ",
    );
    if uses_tma {
        // TMA may refill Q only after these loads: they went through the other proxy.
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.extend([
        "bar.sync 0;".into(),
        format!("add.u32 %r_q, %r_q, {};", spec.block_q),
        "bra L_Q_LOOP;".into(),
        "L_GQA_NEXT:".into(),
        "add.u32 %r_g, %r_g, 1;".into(),
        "bra L_GQA_LOOP;".into(),
        "L_BWD_EPILOGUE:".into(),
    ]);
    emit_two_row_matrix_write(
        &mut body,
        spec.head_dim,
        d_groups,
        "%rd_dk_base",
        "%r_bid_kv",
        "%r_seq_kv",
        "%r_kv_row0",
        "%f_dk",
        false,
        "L_MS_DK",
    );
    emit_two_row_matrix_write(
        &mut body,
        spec.head_dim,
        d_groups,
        "%rd_dv_base",
        "%r_bid_kv",
        "%r_seq_kv",
        "%r_kv_row0",
        "%f_dv",
        false,
        "L_MS_DV",
    );
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, uses_tma),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_done",
                    "%p_gqa_end",
                    "%p_q_end",
                    "%p_in_row",
                    "%p_mask",
                    "%p_m2",
                    "%p_v",
                    "%p_in",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_zero",
                    "%r_tid16",
                    "%r_bid_kv_blk",
                    "%r_bid_kv",
                    "%r_bid_bh",
                    "%r_g",
                    "%r_kv_base",
                    "%r_kv_row0",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_lane",
                    "%r_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_col_base",
                    "%r_col_cur",
                    "%r_col_b",
                    "%r_row_cur",
                    "%r_local_q",
                    "%r_local_q1",
                    "%r_lm_arow",
                    "%r_warp_arow",
                    "%r_lm_acol",
                    "%r_lm_n_row",
                    "%r_lm_bcol",
                    "%r_lm_b_row",
                    "%r_lm_hi",
                    "%r_lm_col8_b",
                    "%r_lm_b_krow",
                    "%r_row_ld",
                    "%r_col_ld",
                    "%r_atom",
                    "%r_ld_a",
                    "%r_ld_b",
                    "%r_q",
                    "%r_q_end",
                    "%r_q_lim",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_win_hi",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_smem32",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_q_addr",
                    "%r_do_addr",
                    "%r_p_addr",
                    "%r_ds_addr",
                    "%r_q_phase",
                    "%r_p_off",
                    "%r_swz",
                    "%r_off",
                    "%r_lr",
                    "%r_lc",
                    "%r_gr",
                    "%r_sptr",
                    "%r_src_sz",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_pack", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1"],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_tmap_do",
                    "%rd_q_base",
                    "%rd_k_base",
                    "%rd_v_base",
                    "%rd_do_base",
                    "%rd_lse_base",
                    "%rd_drow_base",
                    "%rd_dq_base",
                    "%rd_dk_base",
                    "%rd_dv_base",
                    "%rd_tmp",
                    "%rd_bh_off",
                    "%rd_off",
                    "%rd_ptr",
                    "%rd_out",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dk", d_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dv", d_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_dq", d_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_scale_ln",
                    "%f_cap",
                    "%f_inv_cap",
                    "%f_sc_z",
                    "%f_sc_e",
                    "%f_sc_den",
                    "%f_lse0",
                    "%f_lse1",
                    "%f_drow0",
                    "%f_drow1",
                    "%f_tmp",
                    "%f_t",
                    "%f_dcap",
                    "%f_p_val",
                    "%f_ds_val",
                ],
            ),
        ],
        body: body.into(),
    }
}
