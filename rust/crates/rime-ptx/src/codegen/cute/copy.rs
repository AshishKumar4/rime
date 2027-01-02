//! CuTe [`TiledCopy`] / [`CopyAtom`] PTX lowering across TMA (2D/3D/4D Load, Gather4, Store,
//! ReduceAdd, 1-CTA/2-CTA/multicast), `ldmatrix`/`stmatrix`, `cp.async` (with optional zfill),
//! vectorized global/shared loads & stores, and Blackwell `tcgen05.{ld,st,cp}` + Layout D/F/A/B
//! TMEM row mapping.

pub use rime_cute::{CopyAtom, CopyScope, CopySpace, TiledCopy, TmaDataType, TmaSwizzle};

pub use crate::codegen::inst::Tcgen05LdShape;
use crate::codegen::inst::{ScalarOp as Alu, immediate as imm};
use crate::codegen::inst::{Addr, EmitPtx, PtxInst as Inst, PtxStmt as Stmt, register};
pub use crate::codegen::ir::emit_tcgen05_local_row_map as emit_tcgen05_row_map;
pub use crate::codegen::tma::{
    TileRows, TmaCopy, emit_elected_tma_issue, emit_tma_expect_tx, emit_tma_expect_tx_expr,
    emit_tma_tile_atoms_offset,
};

use super::layout::{ComposedLayout, emit_composed_addr};

/// Cluster scope and multicast mode for [`TmaCopyMode::Load`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmaClusterMode<'a> {
    /// Standard single-CTA load completing a `shared::cta` mbarrier.
    Local,
    /// Cluster multicast load completing `shared::cluster` mbarriers matching `mask`.
    Multicast(&'a str),
    /// Blackwell `cta_group::2` direct-arrive load completing partner-leader `shared::cluster` mbarrier.
    Paired2Cta,
    /// Blackwell 4-CTA `2x2` `cta_group::2` peer-sliced multicast load with cluster `mask`.
    Paired2CtaMulticast(&'a str),
}

/// Direction and hardware operation mode for [`emit_tma_copy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmaCopyMode<'a> {
    /// Global -> Shared TMA bulk tensor tile load.
    Load { bar: &'a str, cluster: TmaClusterMode<'a> },
    /// Blackwell 2D TMA `tile::gather4` load (`cta_group` in `{1, 2}`, `coords` = `[col, y0, y1, y2, y3]`).
    Gather4 { bar: &'a str, cta_group: u8 },
    /// Shared -> Global TMA bulk tensor store (`bulk_group`).
    Store,
    /// Shared -> Global TMA F32 bulk tensor reduce-add (`add.tile.bulk_group`).
    ReduceAdd,
}

/// Emits one TMA bulk tensor instruction (`2d`/`3d`/`4d`) covering Load, Gather4, Store, and ReduceAdd.
pub fn emit_tma_copy(
    body: &mut impl EmitPtx,
    rank: u8,
    mode: TmaCopyMode<'_>,
    smem_addr: impl Into<Addr>,
    tmap: &str,
    coords: &[&str],
) {
    let shared = smem_addr.into();
    let map = tmap.into();
    let coords = coords.iter().copied().map(register).collect::<Vec<_>>();
    debug_assert_eq!(usize::from(rank), if matches!(mode, TmaCopyMode::Gather4 { .. }) { 2 } else { coords.len() });
    body.emit(Stmt::instruction(match mode {
        TmaCopyMode::Load { bar, cluster } => {
            let peers = match cluster {
                TmaClusterMode::Multicast(mask) | TmaClusterMode::Paired2CtaMulticast(mask) => Some(register(mask)),
                _ => None,
            };
            let cta_group_2 = matches!(cluster, TmaClusterMode::Paired2Cta | TmaClusterMode::Paired2CtaMulticast(_));
            Inst::TmaLoad { dst: shared, map, coords, bar: bar.into(), peers, cta_group_2, gather4: false }
        }
        TmaCopyMode::Gather4 { bar, cta_group } => {
            debug_assert_eq!(coords.len(), 5);
            Inst::TmaLoad { dst: shared, map, coords, bar: bar.into(), peers: None, cta_group_2: cta_group == 2, gather4: true }
        }
        TmaCopyMode::Store => Inst::TmaStore { map, coords, src: shared },
        TmaCopyMode::ReduceAdd => Inst::TmaReduceAdd { map, coords, src: shared },
    }));
}

/// Emits one `ldmatrix.sync.aligned.m8n8.x{1,2,4}[.trans].shared.b16` lowered from [`CopyAtom::LdMatrix`].
pub fn emit_ldmatrix(body: &mut impl EmitPtx, atom: CopyAtom, dst: &[&str], smem_addr: &str) {
    let CopyAtom::LdMatrix { matrices, transpose } = atom else {
        panic!("emit_ldmatrix requires CopyAtom::LdMatrix, got {atom:?}");
    };
    debug_assert!(matches!(matrices, 1 | 2 | 4) && dst.len() == usize::from(matrices));
    body.emit(Stmt::instruction(Inst::LdMatrix {
        trans: transpose, addr: smem_addr.into(),
        dst: dst.iter().copied().map(Into::into).collect(),
    }));
}

/// Emits one `stmatrix.sync.aligned.m8n8.x{1,2,4}[.trans].shared.b16` lowered from [`CopyAtom::StMatrix`].
pub fn emit_stmatrix(body: &mut impl EmitPtx, atom: CopyAtom, smem_addr: &str, src: &[&str]) {
    let CopyAtom::StMatrix { matrices, transpose } = atom else {
        panic!("emit_stmatrix requires CopyAtom::StMatrix, got {atom:?}");
    };
    debug_assert!(matches!(matrices, 1 | 2 | 4) && src.len() == usize::from(matrices));
    body.emit(Stmt::instruction(Inst::StMatrix {
        trans: transpose, addr: smem_addr.into(),
        src: src.iter().copied().map(Into::into).collect(),
    }));
}

/// Emits one `cp.async.{ca,cg}.shared.global` lowered from [`CopyAtom::CpAsync`], with optional
/// zero-fill `src_size` register/immediate for masked or out-of-bounds tail rows.
pub fn emit_cp_async(
    body: &mut impl EmitPtx,
    atom: CopyAtom,
    smem_addr: impl Into<Addr>,
    gmem_addr: &str,
    src_size: Option<&str>,
) {
    let CopyAtom::CpAsync { bytes, cache_global } = atom else {
        panic!("emit_cp_async requires CopyAtom::CpAsync, got {atom:?}");
    };
    debug_assert!(matches!(bytes, 4 | 8 | 16) && (!cache_global || bytes == 16));
    body.emit(Stmt::instruction(Inst::CpAsync {
        dst: smem_addr.into(), src: gmem_addr.into(),
        bytes: bytes.into(), cache_global, src_bytes: src_size.map(register),
    }));
}

/// Emits `cp.async.commit_group;`.
#[inline]
pub fn emit_cp_async_commit(body: &mut impl EmitPtx) {
    body.emit(Stmt::instruction(Inst::CpAsyncCommit));
}

/// Emits `cp.async.wait_group {pending};`.
#[inline]
pub fn emit_cp_async_wait(body: &mut impl EmitPtx, pending: u32) {
    body.emit(Stmt::instruction(Inst::CpAsyncWait { pending }));
}

/// Emits a vectorized (`v4.b32`/`v2.b32`/`b32`) global load lowered from [`CopyAtom::LdgVec`].
pub fn emit_vec_global_load(
    body: &mut impl EmitPtx,
    atom: CopyAtom,
    dst: &[&str],
    gmem_addr: &str,
    pred: Option<&str>,
) {
    let CopyAtom::LdgVec { bytes } = atom else {
        panic!("emit_vec_global_load requires CopyAtom::LdgVec, got {atom:?}");
    };
    debug_assert_eq!(usize::from(bytes), dst.len() * 4);
    body.emit(Stmt::Op {
        guard: pred.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }),
        inst: Inst::Load {
            space: crate::codegen::inst::Space::Global,
            ty: crate::codegen::ir::PtxType::B32,
            addr: gmem_addr.into(),
            dst: dst.iter().copied().map(Into::into).collect(),
        },
    });
}

/// Emits a vectorized (`v4.b32`/`v2.b32`/`b32`) global store lowered from [`CopyAtom::StgVec`].
pub fn emit_vec_global_store(
    body: &mut impl EmitPtx,
    atom: CopyAtom,
    gmem_addr: &str,
    src: &[&str],
    pred: Option<&str>,
) {
    let CopyAtom::StgVec { bytes } = atom else {
        panic!("emit_vec_global_store requires CopyAtom::StgVec, got {atom:?}");
    };
    debug_assert_eq!(usize::from(bytes), src.len() * 4);
    body.emit(Stmt::Op {
        guard: pred.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }),
        inst: Inst::Store {
            space: crate::codegen::inst::Space::Global,
            ty: crate::codegen::ir::PtxType::B32,
            addr: gmem_addr.into(),
            src: src.iter().copied().map(register).collect(),
        },
    });
}

/// Emits a 16-byte swizzled shared-memory `ld.shared.v4.b32` or `st.shared.v4.b32` addressed
/// directly through [`ComposedLayout`] (`emit_composed_addr`).
#[allow(clippy::too_many_arguments)]
pub fn emit_swizzled_smem_v4(
    body: &mut impl EmitPtx,
    load: bool,
    composed: &ComposedLayout,
    (dst_addr, base): (&str, &str),
    (row, col_bytes, tmp_a, tmp_b): (&str, &str, &str, &str),
    regs: [&str; 4],
    pred: Option<&str>,
) {
    emit_composed_addr(body, composed, (dst_addr, base), (register(row), col_bytes, tmp_a, tmp_b));
    let addr = dst_addr.into();
    let ty = crate::codegen::ir::PtxType::B32;
    let space = crate::codegen::inst::Space::Shared;
    let inst = if load {
        Inst::Load { space, ty, addr, dst: regs.map(Into::into).to_vec() }
    } else {
        Inst::Store { space, ty, addr, src: regs.map(register).to_vec() }
    };
    body.emit(Stmt::Op {
        guard: pred.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }), inst,
    });
}

pub(crate) fn emit_word_vectors(body: &mut impl crate::codegen::inst::EmitPtx, space: crate::codegen::inst::Space, base: &str, regs: &[String], ty: crate::codegen::ir::PtxType, store: bool) {
    let mut at = 0;
    while at < regs.len() {
        let left = regs.len() - at;
        // Each native access is one, two or four 32-bit lanes.
        let n = if left >= 4 { 4 } else if left >= 2 { 2 } else { 1 };
        let addr = (base, at as u32 * 4).into();
        let values = &regs[at..at + n];
        body.emit(Stmt::instruction(if store {
            Inst::Store { space, ty, addr, src: values.iter().map(|name| register(name)).collect() }
        } else {
            Inst::Load { space, ty, addr, dst: values.iter().cloned().map(Into::into).collect() }
        }));
        at += n;
    }
}

/// Store a contiguous FP32 fragment, optionally using a global reduction.
pub(crate) fn store_fragment(
    body: &mut impl EmitPtx, (base, offset): (&str, u32), (bank, first): (&str, u32),
    predicate: Option<&str>, add: bool,
) {
    let addr = (base, offset).into();
    let src = (first..first + 4).map(|lane| crate::codegen::inst::Operand::Reg(format!("{bank}{lane}").into())).collect();
    let inst = if add {
        Inst::RedGlobal { op: crate::codegen::inst::RedOp::AddF32, addr, src }
    } else {
        Inst::Store { space: crate::codegen::inst::Space::Global, ty: crate::codegen::ir::PtxType::F32, addr, src }
    };
    body.emit(Stmt::Op {
        guard: predicate.map(|pred| crate::codegen::inst::Guard { pred: pred.into(), negated: false }),
        inst,
    });
}

/// Emits one Blackwell `tcgen05.ld.sync.aligned.{32x32b,16x256b}.x{rep}.b32` WITHOUT waiting so
/// double-buffered TMEM drains can overlap; pair with [`emit_tcgen05_wait_ld`].
pub fn emit_tcgen05_ld(
    body: &mut impl EmitPtx,
    shape: Tcgen05LdShape,
    dst_regs: &[&str],
    tmem_col_reg: &str,
) {
    let per = shape.regs_per_rep();
    assert!(!dst_regs.is_empty() && dst_regs.len().is_multiple_of(per));
    let rep = dst_regs.len() / per;
    assert!(
        rep.is_power_of_two() && rep <= shape.max_rep(),
        "illegal tcgen05.ld.{}.x{rep} (max x{})",
        shape.text(),
        shape.max_rep()
    );
    body.emit(Stmt::instruction(Inst::Tcgen05Ld {
        shape, addr: Addr { base: register(tmem_col_reg), offset: 0 },
        dst: dst_regs.iter().copied().map(Into::into).collect(),
    }));
}

/// Emits one Blackwell `tcgen05.st.sync.aligned.{32x32b,16x256b}.x{rep}.b32` WITHOUT waiting;
/// pair with [`emit_tcgen05_wait_st`].
pub fn emit_tcgen05_st(
    body: &mut impl EmitPtx,
    shape: Tcgen05LdShape,
    tmem_col_reg: &str,
    src_regs: &[&str],
) {
    let per = shape.regs_per_rep();
    assert!(!src_regs.is_empty() && src_regs.len().is_multiple_of(per));
    let rep = src_regs.len() / per;
    assert!(
        rep.is_power_of_two() && rep <= shape.max_rep(),
        "illegal tcgen05.st.{}.x{rep} (max x{})",
        shape.text(),
        shape.max_rep()
    );
    body.emit(Stmt::instruction(Inst::Tcgen05St {
        shape, addr: Addr { base: register(tmem_col_reg), offset: 0 },
        src: src_regs.iter().copied().map(Into::into).collect(),
    }));
}

/// Emits `tcgen05.wait::ld.sync.aligned;`.
#[inline]
pub fn emit_tcgen05_wait_ld(body: &mut impl EmitPtx) {
    body.emit(Stmt::instruction(Inst::Tcgen05Wait { store: false }));
}

/// Emits `tcgen05.wait::st.sync.aligned;`.
#[inline]
pub fn emit_tcgen05_wait_st(body: &mut impl EmitPtx) {
    body.emit(Stmt::instruction(Inst::Tcgen05Wait { store: true }));
}

/// Emits one Blackwell `tcgen05.cp.cta_group::{1,2}.32x128b.warpx4` for 512 B block-scale panels.
pub fn emit_tcgen05_cp_32x128b(
    body: &mut impl EmitPtx,
    cta_group: u8,
    tmem_col_reg: &str,
    smem_desc_reg: &str,
) {
    debug_assert!(matches!(cta_group, 1 | 2));
    body.emit(Stmt::instruction(Inst::Tcgen05Cp {
        group: cta_group.into(), dst: Addr { base: register(tmem_col_reg), offset: 0 }, src: smem_desc_reg.into(),
    }));
}

/// Swizzled intra-row byte offset for a 32-row warp-local FP32 staging tile (`row_bytes % 128 == 0`,
/// `col_bytes % 16 == 0`). XORing bit 7 (`128B` chunk parity) into bit 4 (`16B` bank-group LSB)
/// makes both 1-row/lane `st.shared.v4.f32` writes and 8-col/lane (`32B` stride) `ld.shared.v4.f32`
/// reads strictly bank-conflict-free across `D ∈ {64, 128, 192, 256}` with zero padding bytes.
#[inline]
pub const fn warp_transpose_f32_col_swz(col_bytes: u32) -> u32 {
    col_bytes ^ (((col_bytes >> 7) & 1) << 4)
}

/// Emits the relative SMEM byte offset `dst = row * row_bytes + (col_bytes ^ (((row & 7) ^ ((col_bytes >> 7) & 1)) << 4))`
/// matching [`warp_transpose_f32_col_swz`] for dynamic `(row, col_bytes)` warp-coalesced reads.
pub fn emit_warp_transpose_f32_smem_off(
    body: &mut impl EmitPtx,
    dst: &str,
    (row, col_bytes): (&str, &str),
    row_bytes: u32,
    (tmp_a, tmp_b): (&str, &str),
) {
    debug_assert!(row_bytes >= 128 && row_bytes.is_multiple_of(128));
    use crate::codegen::inst::{ScalarOp as S, immediate as n, register as r};
    body.emit_all([
        Stmt::scalar(S::AndB32, tmp_a, [r(row), n(7)]),
        Stmt::scalar(S::ShrU32, tmp_b, [r(col_bytes), n(7)]),
        Stmt::scalar(S::AndB32, tmp_b, [r(tmp_b), n(1)]),
        Stmt::scalar(S::XorB32, tmp_a, [r(tmp_a), r(tmp_b)]),
        Stmt::scalar(S::ShlB32, tmp_a, [r(tmp_a), n(4)]),
        Stmt::scalar(S::XorB32, tmp_a, [r(col_bytes), r(tmp_a)]),
        Stmt::scalar(S::MadLoU32, dst, [r(row), n(row_bytes.into()), r(tmp_a)]),
    ]);
}

/// A partial bank uses the largest complete power-of-two transfer.
fn panel_width(remaining: u32, bank: u32) -> u32 {
    1 << remaining.min(bank).min(32).ilog2()
}

pub(crate) fn emit_tmem_row_at(body: &mut impl EmitPtx, dst: &str, col: u32, add_wg_off: bool) {
    body.emit_all([
        Stmt::scalar(Alu::AddU32, dst, [register("%r_tmem_row"), register("%r_tmem")]),
        Stmt::scalar(Alu::AddU32, dst, [register(dst), imm(col as u64)]),
    ]);
    if add_wg_off {
        body.emit(Stmt::scalar(Alu::AddU32, dst, [register(dst), register("%r_wg_q_off")]));
    }
}

/// Issues back-to-back `tcgen05.ld.sync.aligned.32x32b.x{32,16,8,4}.b32` loads of `count` FP32
/// columns (multiple of 4) into `{bank}{bank_off}..{bank}{bank_off + count - 1}` without waiting.
pub(crate) fn emit_tmem_ld_issue_at(
    body: &mut impl EmitPtx,
    tmem_row: &str,
    col_base: u32,
    count: u32,
    (bank, bank_off): (&str, u32),
) {
    let mut off = 0u32;
    while off < count {
        let step = panel_width(count - off, 32);
        let regs: Vec<String> = (0..step).map(|i| format!("{bank}{}", bank_off + off + i)).collect();
        let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
        body.emit(Stmt::scalar(Alu::AddU32, "%r_tmem_col", [register(tmem_row), imm((col_base + off) as u64)]));
        emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &reg_refs, "%r_tmem_col");
        off += step;
    }
}

/// Issues one `tcgen05.st.sync.aligned.32x32b.x{count}.b32` store of `{bank}0..{count-1}` to `tmem_row + col_base`.
pub(crate) fn emit_tmem_st_at(body: &mut impl EmitPtx, tmem_row: &str, col_base: u32, count: u32, bank: &str) {
    let regs: Vec<String> = (0..count).map(|i| format!("{bank}{i}")).collect();
    let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
    body.emit(Stmt::scalar(Alu::AddU32, "%r_tmem_col", [register(tmem_row), imm(col_base as u64)]));
    emit_tcgen05_st(body, Tcgen05LdShape::S32x32b, "%r_tmem_col", &reg_refs);
}

/// Generic 2-bank double-buffered TMEM drain over arbitrary chunk descriptors `chunks`:
/// overlaps `issue_chunk(i + 1)` into `banks[(i + 1) % 2]` with `emit_chunk(i)` on `banks[i % 2]`,
/// issues both final chunks before one `tcgen05.wait::ld`, and returns the index right after that
/// final wait (before the final 1–2 chunks' stores) so TMEM release satisfies `ReleaseBeforeStore`.
/// When `acc_pred` is `Some(acc)` and `!acc`, skips all TMEM loads, converges before `drained` so
/// barriers/dealloc stay uniform, then runs `emit_zero` after `drained`.
pub(crate) fn emit_tmem_double_buf_drain_chunks<C, B: EmitPtx>(
    body: &mut B,
    chunks: &[C],
    banks: [(&str, u32); 2],
    (acc_pred, tag): (Option<&str>, &str),
    mut issue_chunk: impl FnMut(&mut B, &C, (&str, u32)),
    mut emit_chunk: impl FnMut(&mut B, &C, (&str, u32), u32),
    mut emit_zero: impl FnMut(&mut B, &str),
) -> Option<usize> {
    if chunks.is_empty() {
        return None;
    }
    if let Some(acc) = acc_pred {
        body.emit(Stmt::guarded(acc, true, Inst::Bra { target: format!("L_TMEM_SKIP_LD_{tag}") }));
    }
    let double = chunks.len() >= 2;
    if double {
        issue_chunk(body, &chunks[0], banks[0]);
        for i in 0..chunks.len() - 2 {
            emit_tcgen05_wait_ld(body);
            issue_chunk(body, &chunks[i + 1], banks[(i + 1) % 2]);
            emit_chunk(body, &chunks[i], banks[i % 2], i as u32);
        }
        let last = chunks.len() - 1;
        issue_chunk(body, &chunks[last], banks[last % 2]);
        emit_tcgen05_wait_ld(body);
    } else {
        issue_chunk(body, &chunks[0], banks[0]);
        emit_tcgen05_wait_ld(body);
    }
    if acc_pred.is_some() {
        body.emit(Stmt::Label(format!("L_TMEM_SKIP_LD_{tag}")));
    }
    let drained = body.position();
    let done_lbl = format!("L_TMEM_DONE_{tag}");
    if let Some(acc) = acc_pred {
        body.emit(Stmt::guarded(acc, true, Inst::Bra { target: format!("L_TMEM_ZERO_{tag}") }));
    }
    if double {
        let penult = chunks.len() - 2;
        let last = chunks.len() - 1;
        emit_chunk(body, &chunks[penult], banks[penult % 2], penult as u32);
        emit_chunk(body, &chunks[last], banks[last % 2], last as u32);
    } else {
        emit_chunk(body, &chunks[0], banks[0], 0);
    }
    if acc_pred.is_some() {
        body.emit(Stmt::instruction(Inst::Bra { target: done_lbl.to_string() }));
        body.emit(Stmt::Label(format!("L_TMEM_ZERO_{tag}")));
        emit_zero(body, &done_lbl);
        body.emit(Stmt::Label(done_lbl.to_string()));
    }
    Some(drained)
}

pub(crate) fn emit_tmem_double_buf_drain<B: EmitPtx>(
    body: &mut B,
    tmem_row: &str,
    (from, to, max_step): (u32, u32, u32),
    banks: [(&str, u32); 2],
    (acc_pred, tag): (Option<&str>, &str),
    mut emit_chunk: impl FnMut(&mut B, u32, u32, (&str, u32), u32),
    emit_zero: impl FnMut(&mut B, &str),
) -> Option<usize> {
    let mut chunks = Vec::new();
    let mut col = from;
    while col < to {
        let rem = to - col;
        let step = panel_width(rem, max_step);
        chunks.push((col, step));
        col += step;
    }
    emit_tmem_double_buf_drain_chunks(
        body,
        &chunks,
        banks,
        (acc_pred, tag),
        |b, &(col, step), bank| emit_tmem_ld_issue_at(b, tmem_row, col, step, bank),
        |b, &(col, step), bank, i| emit_chunk(b, col, step, bank, i),
        emit_zero,
    )
}

/// Two adjacent elements per word in a warpgroup register fragment.
pub(crate) fn emit_pack_bf16_quads(body: &mut impl EmitPtx, columns: u32, src: &str, dst: &str) {
    for p in 0..columns / 4 {
        body.emit(Stmt::scalar(Alu::CvtBf16x2F32, &format!("{dst}{p}"), [
            register(&format!("{src}{}", p * 2 + 1)), register(&format!("{src}{}", p * 2)),
        ]));
    }
}
