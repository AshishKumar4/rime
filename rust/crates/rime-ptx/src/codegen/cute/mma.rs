//! CuTe [`TiledMma`] PTX lowering across all three NVIDIA tensor-core generations:
//! - Blackwell (`sm_100a`/`sm_103a`): `tcgen05.mma` (SS & TS, 1-CTA & 2-CTA, unscaled &
//!   block-scaled `1X`/`2X`/`4X`/`K96 block16`, `.collector::a::*`) + `tcgen05.commit`.
//! - Hopper (`sm_90a`): `wgmma.mma_async` (SS & RS, disjoint accumulator prefixes, arbitrary
//!   `m64n{8..256}k{16,32}`) + `wgmma.{fence,commit_group,wait_group}`.
//! - Ampere/Ada/SM120 (`sm_80`/`sm_86`/`sm_89`/`sm_120a`): `mma.sync.aligned.m16n8k{8,16,32,64}`
//!   (unscaled & SM120 block-scaled `mxf8f6f4`/`mxf4`/`mxf4nvf4`), warp-tile iteration, and
//!   fragment/ldmatrix coordinate derivation.

pub use rime_cute::{DerivedTile, MmaAtom, MmaAtomKind, MmaOperandType, TiledMma};

pub use crate::codegen::inst::{Tcgen05Collector, Tcgen05Kind};
use crate::codegen::ir::{
    MmaDType, encode_tcgen05_idesc_major, encode_tcgen05_idesc_scaled,
    encode_tcgen05_idesc_scaled_k96,
};

/// Maps `rime_ptx`'s [`MmaDType`] to `rime_cute`'s verified [`MmaOperandType`].
#[inline]
pub const fn mma_operand_type(dtype: MmaDType) -> MmaOperandType {
    match dtype {
        MmaDType::Bf16 => MmaOperandType::Bf16,
        MmaDType::F16 => MmaOperandType::F16,
        MmaDType::Tf32 => MmaOperandType::Tf32,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => MmaOperandType::Fp8,
        MmaDType::NvFp4 => MmaOperandType::NvFp4,
        MmaDType::MxFp4 => MmaOperandType::MxFp4,
    }
}

/// Left operand of a Blackwell `tcgen05.mma`: shared-memory descriptor (SS-form) or `.b32`
/// tensor-memory column address register (TS-form, e.g. packed `P`/`P^T`/`dS^T` in attention).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tcgen05A<'a> {
    SmemDesc(&'a str),
    TmemAddr(&'a str),
}

/// Concrete register operands and modifiers for one Blackwell [`emit_tcgen05_mma`] issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tcgen05Operands<'a> {
    /// Optional predicate guard (e.g. `Some("%p_mma")` for elected-leader predication).
    pub pred: Option<&'a str>,
    /// Accumulator destination TMEM address register (emitted inside `[...]`).
    pub d_tmem: &'a str,
    /// Left operand `A` (SS shared-memory descriptor or TS TMEM address).
    pub a: Tcgen05A<'a>,
    /// Right operand `B` 64-bit shared-memory matrix descriptor register.
    pub b_desc: &'a str,
    /// 32-bit instruction descriptor register (`%r_idesc`).
    pub idesc_reg: &'a str,
    /// Accumulate predicate register (`%p_acc` / `%p_acc_zero` / `%p_acc_one` / `%p_acc_kv`).
    pub acc_pred: &'a str,
    /// Scale-factor TMEM address registers `(sfa_tmem, sfb_tmem)` when `kind.is_block_scaled()`.
    pub scale_tmem: Option<(&'a str, &'a str)>,
    /// Exact `tcgen05.mma` product kind (`kind::f16`, `kind::tf32`, `kind::f8f6f4`, or block-scaled).
    pub kind: Tcgen05Kind,
    /// Optional SMEM A-collector lifecycle hint (`.collector::a::{fill,use,lastuse,discard}`).
    /// Only legal when `a` is `Tcgen05A::SmemDesc`.
    pub collector: Option<Tcgen05Collector>,
}

/// Derives the canonical 32-bit Blackwell `tcgen05.mma` instruction descriptor (`idesc`) from a
/// verified [`MmaAtom`] + operand majors, delegating to `ir.rs`'s Lean-verified encoders.
///
/// Pass `k96_ids = Some((id_a, id_b))` for Blackwell Ultra (`sm_103a`) K=96 `block16` NVFP4.
pub const fn tcgen05_idesc(
    atom: MmaAtom,
    dtype: MmaDType,
    a_mn_major: bool,
    b_mn_major: bool,
    k96_ids: Option<(u32, u32)>,
) -> u32 {
    if let Some((id_a, id_b)) = k96_ids {
        return encode_tcgen05_idesc_scaled_k96(atom.m, atom.n, id_a, id_b);
    }
    match atom.kind {
        MmaAtomKind::Tcgen05 { block_scaled: true, .. } => {
            encode_tcgen05_idesc_scaled(dtype, atom.m, atom.n, a_mn_major, b_mn_major)
        }
        _ => encode_tcgen05_idesc_major(dtype, atom.m, atom.n, a_mn_major, b_mn_major),
    }
}

/// Emits one Blackwell `tcgen05.mma` instruction lowered directly from [`TiledMma`] + [`Tcgen05Operands`].
pub fn emit_tcgen05_mma(body: &mut Vec<String>, tiled: TiledMma, ops: Tcgen05Operands<'_>) {
    let MmaAtomKind::Tcgen05 { cta_group, block_scaled } = tiled.atom.kind else {
        panic!("emit_tcgen05_mma requires MmaAtomKind::Tcgen05, got {:?}", tiled.atom.kind);
    };
    debug_assert_eq!(
        block_scaled,
        ops.kind.is_block_scaled(),
        "TiledMma block_scaled flag must match Tcgen05Kind"
    );
    let mut op = format!("tcgen05.mma.cta_group::{cta_group}.{}", ops.kind.text());
    if let Some(col) = ops.collector {
        assert!(
            matches!(ops.a, Tcgen05A::SmemDesc(_)),
            "tcgen05.mma .collector::a::* requires A in shared memory"
        );
        op.push('.');
        op.push_str(col.text());
    }
    let prefix = match ops.pred {
        Some(p) => format!("@{p} "),
        None => String::new(),
    };
    let a_expr = match ops.a {
        Tcgen05A::SmemDesc(desc) => desc.to_string(),
        Tcgen05A::TmemAddr(tmem) => format!("[{tmem}]"),
    };
    if let Some((sfa, sfb)) = ops.scale_tmem {
        debug_assert!(ops.kind.is_block_scaled(), "scale_tmem supplied for unscaled tcgen05.mma");
        body.push(format!(
            "{prefix}{op} [{}], {a_expr}, {}, {}, [{sfa}], [{sfb}], {};",
            ops.d_tmem, ops.b_desc, ops.idesc_reg, ops.acc_pred
        ));
    } else {
        debug_assert!(!ops.kind.is_block_scaled(), "block-scaled tcgen05.mma requires scale_tmem");
        body.push(format!(
            "{prefix}{op} [{}], {a_expr}, {}, {}, {};",
            ops.d_tmem, ops.b_desc, ops.idesc_reg, ops.acc_pred
        ));
    }
}

/// Emits the allocation of a CTA's `columns` of tensor memory by the warp whose lanes hold `warp`, the first column's
/// address stored at `slot`, and the permit given back; the other warps go on at `label`.
///
/// The two CTAs of a pair (`cta_group` 2) tell each other of their halves inside `tcgen05.alloc`. What is told to one
/// that does not run yet is lost, and it then waits for it for good, so every thread of the pair meets at the
/// cluster's barrier first.
pub fn emit_tmem_alloc(body: &mut Vec<String>, cta_group: u32, warp: &str, label: &str, slot: &str, columns: u32) {
    debug_assert!(matches!(cta_group, 1 | 2));
    if cta_group == 2 {
        super::sync::emit_cluster_barrier(body);
    }
    body.extend([
        format!("@!{warp} bra {label};"),
        format!("tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32 [{slot}], {columns};"),
        format!("tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned;"),
        format!("{label}:"),
    ]);
}

/// Emits one Blackwell `tcgen05.commit` arrival onto `mbar_addr` (1-CTA or 2-CTA, with optional
/// cluster multicast mask register such as `%rh_mcast`).
pub fn emit_tcgen05_commit(
    body: &mut Vec<String>,
    cta_group: u8,
    pred: Option<&str>,
    mbar_addr: &str,
    mcast_mask: Option<&str>,
) {
    debug_assert!(matches!(cta_group, 1 | 2));
    let prefix = match pred {
        Some(p) => format!("@{p} "),
        None => String::new(),
    };
    if let Some(mask) = mcast_mask {
        body.push(format!(
            "{prefix}tcgen05.commit.cta_group::{cta_group}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [{mbar_addr}], {mask};"
        ));
    } else {
        body.push(format!(
            "{prefix}tcgen05.commit.cta_group::{cta_group}.mbarrier::arrive::one.shared::cluster.b64 [{mbar_addr}];"
        ));
    }
}

/// Left operand of a Hopper `wgmma.mma_async`: shared-memory matrix descriptor (SS-form) or 4
/// `.b32` per-lane registers (RS-form, e.g. `P @ V` and `dS @ K` in FlashAttention).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgmmaA<'a> {
    SmemDesc(&'a str),
    Regs([&'a str; 4]),
}

/// Number of per-lane FP32 accumulator registers owned by one Hopper `m64n{n}k{k}` [`MmaAtom`].
#[inline]
pub const fn wgmma_accum_regs(atom: MmaAtom) -> u32 {
    debug_assert!(matches!(atom.kind, MmaAtomKind::Wgmma));
    (atom.n / 8) * 4
}

/// Emits `wgmma.fence.sync.aligned;`.
#[inline]
pub fn emit_wgmma_fence(body: &mut Vec<String>) {
    body.push("wgmma.fence.sync.aligned;".into());
}

/// Emits `wgmma.commit_group.sync.aligned;`.
#[inline]
pub fn emit_wgmma_commit(body: &mut Vec<String>) {
    body.push("wgmma.commit_group.sync.aligned;".into());
}

/// Emits `wgmma.wait_group.sync.aligned {pending_groups};`.
#[inline]
pub fn emit_wgmma_wait(body: &mut Vec<String>, pending_groups: u32) {
    body.push(format!("wgmma.wait_group.sync.aligned {pending_groups};"));
}

/// Emits one Hopper `wgmma.mma_async.sync.aligned.m64n{n}k{k}` instruction (SS or RS) into
/// `acc_prefix{acc_offset..acc_offset + wgmma_accum_regs(atom)}`, supporting disjoint accumulator
/// bank prefixes to prevent `C7511` register-aliasing serialization.
#[allow(clippy::too_many_arguments)]
pub fn emit_wgmma_atom(
    body: &mut Vec<String>,
    atom: MmaAtom,
    dtype: MmaDType,
    a: WgmmaA<'_>,
    b_desc: &str,
    acc_prefix: &str,
    acc_offset: u32,
    scale_d: bool,
    a_trans: bool,
    b_trans: bool,
) {
    debug_assert!(matches!(atom.kind, MmaAtomKind::Wgmma) && atom.m == 64);
    let n_regs = wgmma_accum_regs(atom);
    let acc_tuple = (0..n_regs)
        .map(|i| format!("{acc_prefix}{}", acc_offset + i))
        .collect::<Vec<_>>()
        .join(", ");
    let dt = dtype.ptx_elem();
    let sd = u8::from(scale_d);
    let a_expr = match a {
        WgmmaA::SmemDesc(desc) => desc.to_string(),
        WgmmaA::Regs([r0, r1, r2, r3]) => format!("{{{r0}, {r1}, {r2}, {r3}}}"),
    };
    let is_16bit = matches!(dtype, MmaDType::Bf16 | MmaDType::F16);
    let flags = match (is_16bit, a) {
        (true, WgmmaA::SmemDesc(_)) => format!("{sd}, 1, 1, {}, {}", u8::from(a_trans), u8::from(b_trans)),
        (true, WgmmaA::Regs(_)) => format!("{sd}, 1, 1, {}", u8::from(b_trans)),
        (false, _) => format!("{sd}, 1, 1"),
    };
    body.push(format!(
        "wgmma.mma_async.sync.aligned.m64n{}k{}.f32.{dt}.{dt} {{{acc_tuple}}}, {a_expr}, {b_desc}, {flags};",
        atom.n, atom.k
    ));
}

/// Optional SM120 block-scale operands for [`emit_mma_sync_atom`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmaSyncScale<'a> {
    None,
    /// SM120 `m16n8k32` `mxf8f6f4` (`scale_vec::1X`) or `m16n8k64` `mxf4`/`mxf4nvf4` (`2X`/`4X`).
    BlockScaled { sfa: &'a str, sfb: &'a str },
}

/// Emits one warp-synchronous `mma.sync.aligned.m16n8k{8,16,32,64}` instruction covering
/// TF32, BF16, F16, FP8 (unscaled & SM120 `mxf8f6f4` `1X`), MXFP4 (`2X`), and NVFP4 (`4X`).
pub fn emit_mma_sync_atom(
    body: &mut Vec<String>,
    dtype: MmaDType,
    d: &[&str; 4],
    a: &[&str; 4],
    b: &[&str; 2],
    c: &[&str; 4],
    scale: MmaSyncScale<'_>,
) {
    let d_list = format!("{{{}, {}, {}, {}}}", d[0], d[1], d[2], d[3]);
    let a_list = format!("{{{}, {}, {}, {}}}", a[0], a[1], a[2], a[3]);
    let b_list = format!("{{{}, {}}}", b[0], b[1]);
    let c_list = format!("{{{}, {}, {}, {}}}", c[0], c[1], c[2], c[3]);
    match (dtype, scale) {
        (MmaDType::F8E4M3 | MmaDType::F8E5M2, MmaSyncScale::BlockScaled { sfa, sfb }) => {
            let dt = dtype.ptx_elem();
            body.push(format!(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{dt}.{dt}.f32.ue8m0 {d_list}, {a_list}, {b_list}, {c_list}, {sfa}, {{0, 0}}, {sfb}, {{0, 0}};"
            ));
        }
        (MmaDType::NvFp4 | MmaDType::MxFp4, MmaSyncScale::BlockScaled { sfa, sfb }) => {
            body.push(dtype.mma_sync_instruction(&d_list, &a_list, &b_list, &c_list, sfa, sfb));
        }
        _ => {
            body.push(dtype.mma_sync_instruction(&d_list, &a_list, &b_list, &c_list, "", ""));
        }
    }
}

/// Emits a warp's `(val_m, val_n)` grid of `mma.sync.aligned` atoms lowered directly from
/// [`TiledMma`], addressing accumulators `{acc_prefix}{acc_offset + (mi * n_reps + ni) * 4 + 0..4}`.
#[allow(clippy::too_many_arguments)]
pub fn emit_mma_sync_warp_tile<'a>(
    body: &mut Vec<String>,
    tiled: TiledMma,
    dtype: MmaDType,
    acc_prefix: &str,
    acc_offset: u32,
    mut a_for_m: impl FnMut(u32) -> [&'a str; 4],
    mut b_for_n: impl FnMut(u32) -> [&'a str; 2],
    mut scale_for_mn: impl FnMut(u32, u32) -> MmaSyncScale<'a>,
) {
    debug_assert!(matches!(tiled.atom.kind, MmaAtomKind::MmaSync));
    let m_reps = tiled.val_reps[0];
    let n_reps = tiled.val_reps[1];
    for mi in 0..m_reps {
        let a = a_for_m(mi);
        for ni in 0..n_reps {
            let b = b_for_n(ni);
            let base = acc_offset + (mi * n_reps + ni) * 4;
            emit_fragment_product(body, dtype, (acc_prefix, base), a, b, scale_for_mn(mi, ni));
        }
    }
}

/// Schedule the next A/B fragment before the current MMA, without
/// overwriting a live A bank at an N-panel boundary.
pub(crate) fn emit_fragment_pipeline(
    body: &mut Vec<String>,
    tile: TiledMma,
    panel: std::num::NonZeroU32,
    load: impl Fn(&mut Vec<String>, rime_schedule::tile_graph::FragmentStep),
    issue: impl Fn(&mut Vec<String>, rime_schedule::tile_graph::FragmentStep),
) {
    let mut steps = rime_schedule::tile_graph::product_fragments(tile, panel).peekable();
    if let Some(&first) = steps.peek() {
        load(body, first);
    }
    while let Some(step) = steps.next() {
        if let Some(&next) = steps.peek() {
            load(body, next);
        }
        issue(body, step);
    }
}

pub(crate) fn emit_fragment_product(
    body: &mut Vec<String>,
    dtype: MmaDType,
    (prefix, offset): (&str, u32),
    a: [&str; 4],
    b: [&str; 2],
    scale: MmaSyncScale<'_>,
) {
    let names: [String; 4] = std::array::from_fn(|i| format!("{prefix}{}", offset + i as u32));
    let acc = names.each_ref().map(String::as_str);
    emit_mma_sync_atom(body, dtype, &acc, &a, &b, &acc, scale);
}

/// Destination registers populated by [`emit_mma_sync_coords`].
#[derive(Debug, Clone, Copy)]
pub struct MmaSyncCoordRegs<'a> {
    /// Warp grid coordinates `(warp_m_idx, warp_n_idx)` (optional when 1D warp grid).
    pub warp_mn: Option<(&'a str, &'a str)>,
    /// Accumulator fragment group (`lane / 4`), lane-in-group (`lane & 3`), and column pair (`(lane & 3) * 2`).
    pub grp: &'a str,
    pub clane: &'a str,
    pub c2: &'a str,
    /// Warp's two accumulator rows (`warp_m_idx * 16 + grp`, `row0 + 8`).
    pub row0: &'a str,
    pub row1: &'a str,
    /// Standard `ldmatrix.m8n8` lane coordinates `(arow, acol, brow, bcol, atrow, atcol)`.
    pub ldmatrix: Option<[&'a str; 6]>,
}

/// Derives warp grid, `m16n8` fragment row/column, and `ldmatrix.m8n8` lane coordinates once.
pub fn emit_mma_sync_coords(
    body: &mut Vec<String>,
    lane_reg: &str,
    warp_reg: &str,
    warps_n: u32,
    dst: MmaSyncCoordRegs<'_>,
) {
    let wm_reg = if let Some((wm, wn)) = dst.warp_mn {
        if warps_n <= 1 {
            body.push(format!("mov.u32 {wm}, {warp_reg};"));
            body.push(format!("mov.u32 {wn}, 0;"));
        } else if warps_n.is_power_of_two() {
            body.push(format!("shr.u32 {wm}, {warp_reg}, {};", warps_n.trailing_zeros()));
            body.push(format!("and.b32 {wn}, {warp_reg}, {};", warps_n - 1));
        } else {
            body.push(format!("div.u32 {wm}, {warp_reg}, {warps_n};"));
            body.push(format!("rem.u32 {wn}, {warp_reg}, {warps_n};"));
        }
        wm
    } else {
        warp_reg
    };
    body.push(format!("shr.u32 {}, {lane_reg}, 2;", dst.grp));
    body.push(format!("and.b32 {}, {lane_reg}, 3;", dst.clane));
    body.push(format!("shl.b32 {}, {}, 1;", dst.c2, dst.clane));
    body.push(format!("mad.lo.u32 {}, {wm_reg}, 16, {};", dst.row0, dst.grp));
    body.push(format!("add.u32 {}, {}, 8;", dst.row1, dst.row0));
    if let Some([arow, acol, brow, bcol, atrow, atcol]) = dst.ldmatrix {
        body.push(format!("and.b32 {arow}, {lane_reg}, 15;"));
        body.push(format!("and.b32 {acol}, {lane_reg}, 16;"));
        body.push(format!("and.b32 {brow}, {lane_reg}, 7;"));
        body.push(format!("and.b32 {bcol}, {lane_reg}, 8;"));
        body.push(format!("shl.b32 {bcol}, {bcol}, 1;"));
        body.push(format!("shr.u32 {atrow}, {lane_reg}, 1;"));
        body.push(format!("and.b32 {atrow}, {atrow}, 8;"));
        body.push(format!("or.b32 {atrow}, {atrow}, {brow};"));
        body.push(format!("mov.u32 {atcol}, {bcol};"));
    }
}
