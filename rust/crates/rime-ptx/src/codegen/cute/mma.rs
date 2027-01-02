//! CuTe [`TiledMma`] PTX lowering across all three NVIDIA tensor-core generations:
//! - Blackwell (`sm_100a`/`sm_103a`): `tcgen05.mma` (SS & TS, 1-CTA & 2-CTA, unscaled &
//!   block-scaled `1X`/`2X`/`4X`/`K96 block16`, `.collector::a::*`) + `tcgen05.commit`.
//! - Hopper (`sm_90a`): `wgmma.mma_async` (SS & RS, disjoint accumulator prefixes, arbitrary
//!   `m64n{8..256}k{16,32}`) + `wgmma.{fence,commit_group,wait_group}`.
//! - Ampere/Ada/SM120 (`sm_80`/`sm_86`/`sm_89`/`sm_120a`): `mma.sync.aligned.m16n8k{8,16,32,64}`
//!   (unscaled & SM120 block-scaled `mxf8f6f4`/`mxf4`/`mxf4nvf4`), warp-tile iteration, and
//!   fragment/ldmatrix coordinate derivation.

use crate::codegen::inst::{ScalarOp as Alu, register as vreg_op, immediate as imm};
pub use rime_cute::{DerivedTile, MmaAtom, MmaAtomKind, MmaOperandType, TiledMma};

pub use crate::codegen::inst::{Tcgen05Collector, Tcgen05Kind};
use crate::codegen::inst::{
    Addr, EmitPtx, Guard, MmaSyncKind, PtxInst as Inst, PtxStmt as Stmt,
    Tcgen05A as TensorOperand, WgmmaA as WarpOperand, immediate, register,
};
use crate::codegen::ir::{
    MmaDType, encode_tcgen05_idesc_major, encode_tcgen05_idesc_scaled,
    encode_tcgen05_idesc_scaled_k96,
};

/// Emits the rounding of fp32 operand registers `regs`, which only the tensor cores read after it, to their nearest TF32
/// in place, as XLA's TF32 products round their operands (`cvt.rna`: ties away from zero): half a TF32 unit onto the
/// bits, which a carry takes into the exponent, before the tensor cores drop the 13 bits past TF32's 10, truncating
/// toward zero. A NaN keeps its bits, where the carry could make an infinity of it, or of NVIDIA's canonical
/// `0x7fffffff` a zero; an infinity's 13 bits are zero.
pub(crate) fn emit_tf32_nearest(body: &mut impl EmitPtx, regs: &[&str]) {
    for reg in regs {
        body.emit(Stmt::scalar(Alu::SetpNanF32, "%p_tf_nan", [vreg_op(reg), vreg_op(reg)]));
        body.emit(Stmt::guarded("%p_tf_nan", true, Inst::Scalar { op: Alu::AddU32, dst: (*reg).into(), srcs: vec![vreg_op(reg), imm(4096)] }));
    }
}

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

/// Issue one tensor-core atom. Repetition belongs to the product walk.
pub fn emit_tcgen05_mma(body: &mut impl EmitPtx, atom: MmaAtom, ops: Tcgen05Operands<'_>) {
    let MmaAtomKind::Tcgen05 { cta_group, block_scaled } = atom.kind else {
        panic!("emit_tcgen05_mma requires MmaAtomKind::Tcgen05, got {:?}", atom.kind);
    };
    debug_assert_eq!(
        block_scaled,
        ops.kind.is_block_scaled(),
        "MMA block_scaled flag must match Tcgen05Kind"
    );
    let address = |reg| Addr { base: register(reg), offset: 0 };
    let a = match ops.a {
        Tcgen05A::SmemDesc(desc) => TensorOperand::Desc(desc.into()),
        Tcgen05A::TmemAddr(tmem) => TensorOperand::Tmem(address(tmem)),
    };
    body.emit(Stmt::Op {
        guard: ops.pred.map(|pred| Guard { pred: pred.into(), negated: false }),
        inst: Inst::Tcgen05Mma {
            group: cta_group.into(), kind: ops.kind, collector: ops.collector,
            dst: address(ops.d_tmem), a, b: ops.b_desc.into(), idesc: ops.idesc_reg.into(),
            scales: ops.scale_tmem.map(|(x, y)| Box::new([address(x), address(y)])),
            accumulate: register(ops.acc_pred),
        },
    });
}

/// Emits the allocation of a CTA's `columns` of tensor memory by the warp whose lanes hold `warp`, the first column's
/// address stored at `slot`, and the permit given back; the other warps go on at `label`.
///
/// The two CTAs of a pair (`cta_group` 2) tell each other of their halves inside `tcgen05.alloc`. What is told to one
/// that does not run yet is lost, and it then waits for it for good, so every thread of the pair meets at the
/// cluster's barrier first.
pub fn emit_tmem_alloc(body: &mut impl EmitPtx, cta_group: u32, warp: &str, label: &str, slot: impl Into<Addr>, columns: u32) {
    debug_assert!(matches!(cta_group, 1 | 2));
    if cta_group == 2 {
        super::sync::emit_cluster_barrier(body);
    }
    body.emit_all([
        Stmt::guarded(warp, true, Inst::Bra { target: label.into() }),
        Stmt::instruction(Inst::Tcgen05Alloc { group: cta_group, dst: slot.into(), columns }),
        Stmt::instruction(Inst::Tcgen05Relinquish { group: cta_group }),
        Stmt::Label(label.into()),
    ]);
}

/// Emits one Blackwell `tcgen05.commit` arrival onto `mbar_addr` (1-CTA or 2-CTA, with optional
/// cluster multicast mask register such as `%rh_mcast`).
pub fn emit_tcgen05_commit(
    body: &mut impl EmitPtx,
    cta_group: u8,
    pred: Option<&str>,
    mbar_addr: impl Into<Addr>,
    mcast_mask: Option<&str>,
) {
    debug_assert!(matches!(cta_group, 1 | 2));
    body.emit(Stmt::Op {
        guard: pred.map(|pred| Guard { pred: pred.into(), negated: false }),
        inst: Inst::Tcgen05Commit { group: cta_group.into(), bar: mbar_addr.into(), peers: mcast_mask.map(register) },
    });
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
pub fn emit_wgmma_fence(body: &mut impl EmitPtx) {
    body.emit(Stmt::instruction(Inst::WgmmaFence));
}

/// Emits `wgmma.commit_group.sync.aligned;`.
#[inline]
pub fn emit_wgmma_commit(body: &mut impl EmitPtx) {
    body.emit(Stmt::instruction(Inst::WgmmaCommit));
}

/// Emits `wgmma.wait_group.sync.aligned {pending_groups};`.
#[inline]
pub fn emit_wgmma_wait(body: &mut impl EmitPtx, pending_groups: u32) {
    body.emit(Stmt::instruction(Inst::WgmmaWait { pending: pending_groups }));
}

/// Emits one Hopper `wgmma.mma_async.sync.aligned.m64n{n}k{k}` instruction (SS or RS) into
/// `acc_prefix{acc_offset..acc_offset + wgmma_accum_regs(atom)}`, supporting disjoint accumulator
/// bank prefixes to prevent `C7511` register-aliasing serialization.
#[allow(clippy::too_many_arguments)]
pub fn emit_wgmma_atom(
    body: &mut impl EmitPtx,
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
    let acc = (0..wgmma_accum_regs(atom))
        .map(|i| format!("{acc_prefix}{}", acc_offset + i).as_str().into()).collect();
    let mut flags = vec![immediate(scale_d.into()), immediate(1), immediate(1)];
    let a = match a {
        WgmmaA::SmemDesc(desc) => WarpOperand::Desc(desc.into()),
        WgmmaA::Regs(regs) => WarpOperand::Regs(regs.map(Into::into).to_vec()),
    };
    if matches!(dtype, MmaDType::Bf16 | MmaDType::F16) {
        if matches!(a, WarpOperand::Desc(_)) { flags.push(immediate(a_trans.into())); }
        flags.push(immediate(b_trans.into()));
    }
    body.emit(Stmt::instruction(Inst::WgmmaMma {
        n: atom.n, k: atom.k, a_elem: dtype.element(), b_elem: dtype.element(),
        acc, a, b: b_desc.into(), flags,
    }));
}

/// Physical packing of one staged matrix. A core matrix has eight
/// 16-byte rows. TMA panels use their actual swizzle atom width.
#[derive(Clone, Copy)]
pub(crate) enum Packing {
    Core,
    ContiguousK(u32),
    ContiguousOuter(u32),
}

impl Packing {
    pub(crate) fn offset(self, rows: u32, step: u32, atom: MmaAtom) -> u32 {
        let bytes = atom.k * atom.operand_type.elem_bits().bits() / 8;
        let (pitch, width) = match self {
            Self::Core => (8, 16),
            Self::ContiguousK(width) => (rows, width),
            Self::ContiguousOuter(width) => return step * atom.k * width,
        };
        crate::codegen::tma::tma_atom_subtile_offset(pitch, width, bytes, step)
    }
}

/// A staged matrix as viewed by a contraction. The backing tile can be
/// taller than the current slice or start inside a swizzle atom.
#[derive(Clone, Copy)]
pub(crate) struct MatrixPanel<'a> {
    pub origin: (&'a str, u32),
    pub rows: u32,
    pub atom_bytes: u32,
    pub mn_major: bool,
    pub template: u64,
    /// Descriptor, address scratch and scratch for the packed descriptor.
    pub registers: (&'a str, &'a str, &'a str),
}

impl<'a> MatrixPanel<'a> {
    pub(crate) fn step(
        self, body: &mut impl EmitPtx, atom: MmaAtom, k: u32, first: u32, extra: u32,
    ) -> &'a str {
        let packing = if self.mn_major {
            Packing::ContiguousOuter(self.atom_bytes)
        } else {
            Packing::ContiguousK(self.atom_bytes)
        };
        let offset = |step| self.origin.1 + packing.offset(self.rows, step, atom);
        let (desc, address, packed) = self.registers;
        crate::codegen::ir::emit_smem_desc_step(
            body, (desc, self.template),
            (self.origin.0, offset(k) + extra, (k > first).then(|| offset(k - 1))), (address, packed),
        );
        desc
    }
}

/// Issue one physical K slice per atom in a staged two-matrix product.
pub(crate) fn emit_tmem_contraction(
    body: &mut impl EmitPtx, (atom, kind, k): (MmaAtom, Tcgen05Kind, u32),
    [a, b]: [MatrixPanel<'_>; 2], (d_tmem, idesc_reg): (&str, &str), [first, rest]: [&str; 2],
) {
    for step in 0..k / atom.k {
        let lhs = a.step(body, atom, step, 0, 0);
        let rhs = b.step(body, atom, step, 0, 0);
        emit_tcgen05_mma(body, atom, Tcgen05Operands {
            pred: None, d_tmem, a: Tcgen05A::SmemDesc(lhs), b_desc: rhs, idesc_reg,
            acc_pred: if step == 0 { first } else { rest }, scale_tmem: None, kind, collector: None,
        });
    }
}

#[derive(Clone, Copy)]
pub(crate) enum WarpgroupLeft<'a> {
    Shared(MatrixPanel<'a>, Option<u32>),
    Registers(&'a str),
}

/// Lower the register and shared-memory operand paths through the same
/// issue sequence. The accumulator offset selects the live slice when
/// several products use disjoint ranges of one bank.
#[derive(Clone, Copy)]
pub(crate) struct WarpgroupProduct<'a> {
    pub dtype: MmaDType,
    pub atom: MmaAtom,
    pub output: (&'a str, u32),
    pub accumulate: bool,
}

impl WarpgroupProduct<'_> {
    pub(crate) fn issue(
        self, body: &mut impl EmitPtx, step: u32, lhs: WgmmaA<'_>, rhs: &str, major: [bool; 2],
    ) {
        emit_wgmma_atom(
            body, self.atom, self.dtype, lhs, rhs, self.output.0, self.output.1,
            self.accumulate || step != 0, major[0], major[1],
        );
    }

    pub(crate) fn issue_registers(self, body: &mut impl EmitPtx, step: u32, prefix: &str, rhs: &str, mn: bool) {
        let regs: [String; 4] = std::array::from_fn(|i| format!("{prefix}{}", step * 4 + i as u32));
        self.issue(body, step, WgmmaA::Regs(regs.each_ref().map(String::as_str)), rhs, [false, mn]);
    }

    /// The two halves of a split left operand share one right fragment.
    /// Restore the first descriptor before continuing the monotone walk.
    pub(crate) fn staged(
        self, body: &mut impl EmitPtx, k: u32, lhs: WarpgroupLeft<'_>, rhs: MatrixPanel<'_>,
    ) {
        let tile = TiledMma { atom: self.atom, atom_grid: [1; 3], val_reps: [1, 1, k / self.atom.k] };
        for fragment in rime_schedule::tile_graph::product_fragments(tile, std::num::NonZeroU32::MIN) {
            let step = fragment.k;
            match lhs {
                WarpgroupLeft::Shared(a, split) => {
                    let major = [a.mn_major, rhs.mn_major];
                    if let Some(delta) = split {
                        let b = rhs.step(body, self.atom, step, 0, 0);
                        let desc = a.step(body, self.atom, step, 0, delta);
                        self.issue(body, step, WgmmaA::SmemDesc(desc), b, major);
                        body.emit(Stmt::scalar(Alu::SubU64, desc, [register(desc), immediate((delta >> 4).into())]));
                        Self { accumulate: true, ..self }.issue(body, step, WgmmaA::SmemDesc(desc), b, major);
                    } else {
                        let desc = a.step(body, self.atom, step, 0, 0);
                        let b = rhs.step(body, self.atom, step, 0, 0);
                        self.issue(body, step, WgmmaA::SmemDesc(desc), b, major);
                    }
                }
                WarpgroupLeft::Registers(prefix) => {
                    let b = rhs.step(body, self.atom, step, 0, 0);
                    self.issue_registers(body, step, prefix, b, rhs.mn_major);
                }
            }
        }
        emit_wgmma_commit(body);
    }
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
    body: &mut impl EmitPtx,
    dtype: MmaDType,
    d: &[&str; 4],
    a: &[&str; 4],
    b: &[&str; 2],
    c: &[&str; 4],
    scale: MmaSyncScale<'_>,
) {
    let (kind, scales) = match scale {
        MmaSyncScale::None => (None, None),
        MmaSyncScale::BlockScaled { sfa, sfb } => {
            let kind = match dtype {
                MmaDType::NvFp4 => MmaSyncKind::Mxf4Nvf4,
                MmaDType::MxFp4 => MmaSyncKind::Mxf4,
                _ => MmaSyncKind::Mxf8f6f4,
            };
            let pairs = [sfa, sfb].map(|name| (register(name), vec![immediate(0), immediate(0)]));
            (Some(kind), Some(Box::new(pairs)))
        }
    };
    body.emit(Stmt::instruction(Inst::MmaSync {
        k: dtype.mma_sync_k(), kind, a_elem: dtype.element(), b_elem: dtype.element(),
        d: d.map(Into::into).to_vec(), a: a.map(Into::into).to_vec(),
        b: b.map(Into::into).to_vec(), c: c.map(Into::into).to_vec(), scales,
    }));
}

/// Emits a warp's `(val_m, val_n)` grid of `mma.sync.aligned` atoms lowered directly from
/// [`TiledMma`], addressing accumulators `{acc_prefix}{acc_offset + (mi * n_reps + ni) * 4 + 0..4}`.
#[allow(clippy::too_many_arguments)]
pub fn emit_mma_sync_warp_tile<'a>(
    body: &mut impl crate::codegen::inst::EmitPtx,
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
pub(crate) fn emit_fragment_pipeline<B: EmitPtx>(
    body: &mut B,
    tile: TiledMma,
    panel: std::num::NonZeroU32,
    load: impl Fn(&mut B, rime_schedule::tile_graph::FragmentStep),
    issue: impl Fn(&mut B, rime_schedule::tile_graph::FragmentStep),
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
    body: &mut impl EmitPtx,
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

/// Pipeline pairs of eight-column products. One transposed load feeds
/// all resident left fragments before its register bank is recycled.
pub(crate) fn paired_columns(
    body: &mut Vec<crate::codegen::inst::PtxStmt>, dtype: MmaDType, pairs: u32,
    fragments: &[(&str, [&str; 4])],
    load: impl Fn(&mut Vec<crate::codegen::inst::PtxStmt>, u32, usize),
) {
    load(body, 0, 0);
    for p in 0..pairs {
        let current = p as usize & 1;
        if p + 1 < pairs { load(body, p + 1, current ^ 1); }
        let bank = if current == 0 {
            [["%r_b0", "%r_b1"], ["%r_b2", "%r_b3"]]
        } else {
            [["%r_b4", "%r_b5"], ["%r_b6", "%r_b7"]]
        };
        for (j, rhs) in bank.into_iter().enumerate() {
            for &(out, lhs) in fragments {
                emit_fragment_product(body, dtype, (out, p * 8 + j as u32 * 4), lhs, rhs, MmaSyncScale::None);
            }
        }
    }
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
    body: &mut impl EmitPtx,
    lane_reg: &str,
    warp_reg: &str,
    warps_n: u32,
    dst: MmaSyncCoordRegs<'_>,
) {
    let wm_reg = if let Some((wm, wn)) = dst.warp_mn {
        if warps_n <= 1 {
            body.emit(Stmt::scalar(Alu::MovU32, wm, [vreg_op(warp_reg)]));
            body.emit(Stmt::scalar(Alu::MovU32, wn, [imm(0)]));
        } else if warps_n.is_power_of_two() {
            body.emit(Stmt::scalar(Alu::ShrU32, wm, [vreg_op(warp_reg), imm(warps_n.trailing_zeros().into())]));
            body.emit(Stmt::scalar(Alu::AndB32, wn, [vreg_op(warp_reg), imm((warps_n - 1).into())]));
        } else {
            body.emit(Stmt::scalar(Alu::DivU32, wm, [vreg_op(warp_reg), imm(warps_n.into())]));
            body.emit(Stmt::scalar(Alu::RemU32, wn, [vreg_op(warp_reg), imm(warps_n.into())]));
        }
        wm
    } else {
        warp_reg
    };
    body.emit_all([
        Stmt::scalar(Alu::ShrU32, dst.grp, [vreg_op(lane_reg), imm(2)]),
        Stmt::scalar(Alu::AndB32, dst.clane, [vreg_op(lane_reg), imm(3)]),
        Stmt::scalar(Alu::ShlB32, dst.c2, [vreg_op(dst.clane), imm(1)]),
        Stmt::scalar(Alu::MadLoU32, dst.row0, [vreg_op(wm_reg), imm(16), vreg_op(dst.grp)]),
        Stmt::scalar(Alu::AddU32, dst.row1, [vreg_op(dst.row0), imm(8)]),
    ]);
    if let Some([arow, acol, brow, bcol, atrow, atcol]) = dst.ldmatrix {
        body.emit_all([
            Stmt::scalar(Alu::AndB32, arow, [vreg_op(lane_reg), imm(15)]),
            Stmt::scalar(Alu::AndB32, acol, [vreg_op(lane_reg), imm(16)]),
            Stmt::scalar(Alu::AndB32, brow, [vreg_op(lane_reg), imm(7)]),
            Stmt::scalar(Alu::AndB32, bcol, [vreg_op(lane_reg), imm(8)]),
            Stmt::scalar(Alu::ShlB32, bcol, [vreg_op(bcol), imm(1)]),
            Stmt::scalar(Alu::ShrU32, atrow, [vreg_op(lane_reg), imm(1)]),
            Stmt::scalar(Alu::AndB32, atrow, [vreg_op(atrow), imm(8)]),
            Stmt::scalar(Alu::OrB32, atrow, [vreg_op(atrow), vreg_op(brow)]),
            Stmt::scalar(Alu::MovU32, atcol, [vreg_op(bcol)]),
        ]);
    }
}
