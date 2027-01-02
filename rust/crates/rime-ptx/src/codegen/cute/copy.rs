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

impl<'a> TmaClusterMode<'a> {
    /// Returns `(scope_modifiers, optional_mask_tail)` matching PTX ISA 8.x/9.x TMA syntax.
    pub fn scope_tail(self) -> (&'static str, String) {
        match self {
            Self::Local => ("shared::cta.global.tile.mbarrier::complete_tx::bytes", String::new()),
            Self::Multicast(mask) => (
                "shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster",
                format!(", {mask}"),
            ),
            Self::Paired2Cta => (
                "cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes",
                String::new(),
            ),
            Self::Paired2CtaMulticast(mask) => (
                "cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster",
                format!(", {mask}"),
            ),
        }
    }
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
    body: &mut Vec<String>,
    rank: u8,
    mode: TmaCopyMode<'_>,
    smem_addr: &str,
    tmap: &str,
    coords: &[&str],
) {
    debug_assert!(matches!(rank, 1..=5));
    let coord_list = coords.join(", ");
    match mode {
        TmaCopyMode::Load { bar, cluster } => {
            debug_assert_eq!(coords.len(), usize::from(rank));
            let (scope, tail) = cluster.scope_tail();
            body.push(format!(
                "cp.async.bulk.tensor.{rank}d.{scope} [{smem_addr}], [{tmap}, {{{coord_list}}}], [{bar}]{tail};"
            ));
        }
        TmaCopyMode::Gather4 { bar, cta_group } => {
            debug_assert_eq!(rank, 2);
            debug_assert_eq!(coords.len(), 5, "gather4 takes [col, y0, y1, y2, y3]");
            let scope = if cta_group == 2 {
                "shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2"
            } else {
                "shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
            };
            body.push(format!(
                "cp.async.bulk.tensor.2d.{scope} [{smem_addr}], [{tmap}, {{{coord_list}}}], [{bar}];"
            ));
        }
        TmaCopyMode::Store => {
            debug_assert_eq!(coords.len(), usize::from(rank));
            body.push(format!(
                "cp.async.bulk.tensor.{rank}d.global.shared::cta.bulk_group [{tmap}, {{{coord_list}}}], [{smem_addr}];"
            ));
        }
        TmaCopyMode::ReduceAdd => {
            debug_assert_eq!(coords.len(), usize::from(rank));
            body.push(format!(
                "cp.reduce.async.bulk.tensor.{rank}d.global.shared::cta.add.tile.bulk_group [{tmap}, {{{coord_list}}}], [{smem_addr}];"
            ));
        }
    }
}

/// Emits one `ldmatrix.sync.aligned.m8n8.x{1,2,4}[.trans].shared.b16` lowered from [`CopyAtom::LdMatrix`].
pub fn emit_ldmatrix(body: &mut Vec<String>, atom: CopyAtom, dst: &[&str], smem_addr: &str) {
    let CopyAtom::LdMatrix { matrices, transpose } = atom else {
        panic!("emit_ldmatrix requires CopyAtom::LdMatrix, got {atom:?}");
    };
    debug_assert!(matches!(matrices, 1 | 2 | 4) && dst.len() == usize::from(matrices));
    let trans = if transpose { ".trans" } else { "" };
    body.push(format!(
        "ldmatrix.sync.aligned.m8n8.x{matrices}{trans}.shared.b16 {{{}}}, [{smem_addr}];",
        dst.join(", ")
    ));
}

/// Emits one `stmatrix.sync.aligned.m8n8.x{1,2,4}[.trans].shared.b16` lowered from [`CopyAtom::StMatrix`].
pub fn emit_stmatrix(body: &mut Vec<String>, atom: CopyAtom, smem_addr: &str, src: &[&str]) {
    let CopyAtom::StMatrix { matrices, transpose } = atom else {
        panic!("emit_stmatrix requires CopyAtom::StMatrix, got {atom:?}");
    };
    debug_assert!(matches!(matrices, 1 | 2 | 4) && src.len() == usize::from(matrices));
    let trans = if transpose { ".trans" } else { "" };
    body.push(format!(
        "stmatrix.sync.aligned.m8n8.x{matrices}{trans}.shared.b16 [{smem_addr}], {{{}}};",
        src.join(", ")
    ));
}

/// Emits one `cp.async.{ca,cg}.shared.global` lowered from [`CopyAtom::CpAsync`], with optional
/// zero-fill `src_size` register/immediate for masked or out-of-bounds tail rows.
pub fn emit_cp_async(
    body: &mut Vec<String>,
    atom: CopyAtom,
    smem_addr: &str,
    gmem_addr: &str,
    src_size: Option<&str>,
) {
    let CopyAtom::CpAsync { bytes, cache_global } = atom else {
        panic!("emit_cp_async requires CopyAtom::CpAsync, got {atom:?}");
    };
    debug_assert!(matches!(bytes, 4 | 8 | 16) && (!cache_global || bytes == 16));
    let cache = if cache_global { "cg" } else { "ca" };
    match src_size {
        Some(sz) => body.push(format!(
            "cp.async.{cache}.shared.global [{smem_addr}], [{gmem_addr}], {bytes}, {sz};"
        )),
        None => body.push(format!(
            "cp.async.{cache}.shared.global [{smem_addr}], [{gmem_addr}], {bytes};"
        )),
    }
}

/// Emits `cp.async.commit_group;`.
#[inline]
pub fn emit_cp_async_commit(body: &mut Vec<String>) {
    body.emit(Stmt::instruction(Inst::CpAsyncCommit));
}

/// Emits `cp.async.wait_group {pending};`.
#[inline]
pub fn emit_cp_async_wait(body: &mut Vec<String>, pending: u32) {
    body.emit(Stmt::instruction(Inst::CpAsyncWait { pending }));
}

/// Emits a vectorized (`v4.b32`/`v2.b32`/`b32`) global load lowered from [`CopyAtom::LdgVec`].
pub fn emit_vec_global_load(
    body: &mut Vec<String>,
    atom: CopyAtom,
    dst: &[&str],
    gmem_addr: &str,
    pred: Option<&str>,
) {
    let CopyAtom::LdgVec { bytes } = atom else {
        panic!("emit_vec_global_load requires CopyAtom::LdgVec, got {atom:?}");
    };
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    match bytes {
        16 => {
            debug_assert_eq!(dst.len(), 4);
            body.push(format!("{prefix}ld.global.v4.b32 {{{}}}, [{gmem_addr}];", dst.join(", ")));
        }
        8 => {
            debug_assert_eq!(dst.len(), 2);
            body.push(format!("{prefix}ld.global.v2.b32 {{{}}}, [{gmem_addr}];", dst.join(", ")));
        }
        4 => {
            debug_assert_eq!(dst.len(), 1);
            body.push(format!("{prefix}ld.global.b32 {}, [{gmem_addr}];", dst[0]));
        }
        other => panic!("unsupported LdgVec width {other}"),
    }
}

/// Emits a vectorized (`v4.b32`/`v2.b32`/`b32`) global store lowered from [`CopyAtom::StgVec`].
pub fn emit_vec_global_store(
    body: &mut Vec<String>,
    atom: CopyAtom,
    gmem_addr: &str,
    src: &[&str],
    pred: Option<&str>,
) {
    let CopyAtom::StgVec { bytes } = atom else {
        panic!("emit_vec_global_store requires CopyAtom::StgVec, got {atom:?}");
    };
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    match bytes {
        16 => {
            debug_assert_eq!(src.len(), 4);
            body.push(format!("{prefix}st.global.v4.b32 [{gmem_addr}], {{{}}};", src.join(", ")));
        }
        8 => {
            debug_assert_eq!(src.len(), 2);
            body.push(format!("{prefix}st.global.v2.b32 [{gmem_addr}], {{{}}};", src.join(", ")));
        }
        4 => {
            debug_assert_eq!(src.len(), 1);
            body.push(format!("{prefix}st.global.b32 [{gmem_addr}], {};", src[0]));
        }
        other => panic!("unsupported StgVec width {other}"),
    }
}

/// Emits a 16-byte swizzled shared-memory `ld.shared.v4.b32` or `st.shared.v4.b32` addressed
/// directly through [`ComposedLayout`] (`emit_composed_addr`).
#[allow(clippy::too_many_arguments)]
pub fn emit_swizzled_smem_v4(
    body: &mut Vec<String>,
    load: bool,
    composed: &ComposedLayout,
    (dst_addr, base): (&str, &str),
    (row, col_bytes, tmp_a, tmp_b): (&str, &str, &str, &str),
    regs: [&str; 4],
    pred: Option<&str>,
) {
    emit_composed_addr(body, composed, (dst_addr, base), (row, col_bytes, tmp_a, tmp_b));
    let prefix = pred.map_or_else(String::new, |p| format!("@{p} "));
    let reg_list = regs.join(", ");
    if load {
        body.push(format!("{prefix}ld.shared.v4.b32 {{{reg_list}}}, [{dst_addr}];"));
    } else {
        body.push(format!("{prefix}st.shared.v4.b32 [{dst_addr}], {{{reg_list}}};"));
    }
}

/// Emits one Blackwell `tcgen05.ld.sync.aligned.{32x32b,16x256b}.x{rep}.b32` WITHOUT waiting so
/// double-buffered TMEM drains can overlap; pair with [`emit_tcgen05_wait_ld`].
pub fn emit_tcgen05_ld(
    body: &mut Vec<String>,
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
    body: &mut Vec<String>,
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
pub fn emit_tcgen05_wait_ld(body: &mut Vec<String>) {
    body.emit(Stmt::instruction(Inst::Tcgen05Wait { store: false }));
}

/// Emits `tcgen05.wait::st.sync.aligned;`.
#[inline]
pub fn emit_tcgen05_wait_st(body: &mut Vec<String>) {
    body.emit(Stmt::instruction(Inst::Tcgen05Wait { store: true }));
}

/// Emits one Blackwell `tcgen05.cp.cta_group::{1,2}.32x128b.warpx4` for 512 B block-scale panels.
pub fn emit_tcgen05_cp_32x128b(
    body: &mut Vec<String>,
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
    body: &mut Vec<String>,
    dst: &str,
    (row, col_bytes): (&str, &str),
    row_bytes: u32,
    (tmp_a, tmp_b): (&str, &str),
) {
    debug_assert!(row_bytes >= 128 && row_bytes.is_multiple_of(128));
    body.extend([
        format!("and.b32 {tmp_a}, {row}, 7;"),
        format!("shr.u32 {tmp_b}, {col_bytes}, 7;"),
        format!("and.b32 {tmp_b}, {tmp_b}, 1;"),
        format!("xor.b32 {tmp_a}, {tmp_a}, {tmp_b};"),
        format!("shl.b32 {tmp_a}, {tmp_a}, 4;"),
        format!("xor.b32 {tmp_a}, {col_bytes}, {tmp_a};"),
        format!("mad.lo.u32 {dst}, {row}, {row_bytes}, {tmp_a};"),
    ]);
}
