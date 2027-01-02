//! CuTe [`TiledCopy`] / [`CopyAtom`] PTX lowering across TMA (2D/3D/4D Load, Gather4, Store,
//! ReduceAdd, 1-CTA/2-CTA/multicast), `ldmatrix`/`stmatrix`, `cp.async` (with optional zfill),
//! vectorized global/shared loads & stores, and Blackwell `tcgen05.{ld,st,cp}` + Layout D/F/A/B
//! TMEM row mapping.

pub use rime_cute::{CopyAtom, CopyScope, CopySpace, TiledCopy, TmaDataType, TmaSwizzle};

pub use crate::codegen::inst::Tcgen05LdShape;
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
    emit_composed_addr(body, composed, (dst_addr, base), (row, col_bytes, tmp_a, tmp_b));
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
