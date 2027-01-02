//! Swizzled core-matrix shared-memory layouts, 1-CTA & 2-CTA (`cta_group::2`) SS/TS Blackwell
//! `tcgen05` & Hopper `wgmma` tensor products, loop-carried in-place accumulation, deferred waits,
//! and vectorized TMEM drains (`tcgen05.ld.x{32,64}` + `ReleaseBeforeStore`).

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use super::{
    BTreeMap, BTreeSet, BufferId, DrainMode, KernelSchedule, MemorySpace, PtxRegDecl, PtxType,
    RoleCtx, ScalarDType, ScheduleLowerError, ScheduleOp, Scope, TensorView,
    TileOpAttachment, TmemPlan, TmemSlice, ViewStorage, emit_cluster_barrier,
    emit_fence_mbarrier_init_cluster, emit_mbar_arrive, emit_mbar_init, emit_mbar_try_wait_spin,
    emit_proxy_fence, emit_role_local_tid, emit_role_sync, emit_tmem_sync_barrier, is_col_major_2d,
};
use crate::codegen::cute::{
    CopyAtom, MmaAtom, MmaAtomKind, MmaSyncScale, SwizzleMode, Tcgen05A, Tcgen05Kind,
    Tcgen05LdShape, Tcgen05Operands, TiledMma, WgmmaA, emit_ldmatrix,
    emit_smem_desc_base, emit_smem_desc_u32_step, emit_tcgen05_commit, emit_tcgen05_ld, emit_tcgen05_mma,
    emit_tcgen05_wait_ld, emit_wgmma_commit, emit_wgmma_fence, emit_wgmma_wait,
    encode_smem_matrix_desc, encode_tcgen05_smem_desc, mma_operand_type, smem_desc_template,
    swizzle_mn_major_lbo_sbo, tcgen05_idesc, wgmma_accum_regs,
};
use crate::codegen::ir::{
    MmaDType, encode_tcgen05_smem_desc_b128_atom32b, swizzle_mn_major_b128_atom32b_lbo_sbo,
};
use crate::codegen::tma::emit_swizzle;

pub(super) type StoreWgmmaRowPairsFn<'a> =
    &'a dyn Fn(&mut Vec<Line>, u32, u32, &[(String, String)]) -> Result<(), ScheduleLowerError>;

use crate::codegen::cute::mma::Packing;

/// One product in a rotating stage. The caller owns the slot's lifetime,
/// including any wait deferred to overlap the following step.
pub(crate) struct WarpgroupStage {
    product: crate::codegen::cute::mma::WarpgroupProduct<'static>,
    major: [bool; 2],
    templates: (u64, u64),
    offsets: Vec<(u32, u32)>,
}

impl WarpgroupStage {
    pub(crate) fn plan(
        dtype: MmaDType, [m, n, k]: [u32; 3], threads: u32,
        packing: [Packing; 2], templates: (u64, u64), second: u32,
    ) -> Result<Self, ScheduleLowerError> {
        let [am, bm] = packing.map(|p| matches!(p, Packing::ContiguousOuter(_)));
        let stage = StagedSum::plan("stage", [m, n], n, &[(k, [am, !bm])], dtype, threads)?;
        let term = stage.products[0];
        let atom = MmaAtom::wgmma(mma_operand_type(dtype), term.n, dtype.wgmma_k());
        let offsets = (0..term.k / atom.k).map(|step| {
            (packing[0].offset(term.m, step, atom), second + packing[1].offset(term.n, step, atom))
        }).collect();
        Ok(Self {
            product: crate::codegen::cute::mma::WarpgroupProduct { dtype, atom, output: ("%f", 0), accumulate: true },
            major: [term.options.transpose_lhs, !term.options.transpose_rhs], templates, offsets,
        })
    }

    pub(crate) fn emit<B: ins::EmitPtx>(&self, body: &mut B, base: &str, extra: Option<&str>) {
        emit_smem_desc_u32_step(body, base, extra, self.templates, &self.offsets, |body, i, a, b| {
            self.product.issue(body, i, WgmmaA::SmemDesc(a), b, self.major);
        });
    }
}

/// A sum bound to already staged operands. The grid's N tiles are
/// unrolled within one resident work item. The final tile may be shorter.
pub(crate) struct StagedSum {
    pub products: Vec<rime_schedule::tile_graph::ProductTile>,
    extent: u32,
    step: u32,
    count: u32,
}

impl StagedSum {
    pub(crate) fn plan(
        name: &str, shape: [u32; 2], panel: u32, terms: &[(u32, [bool; 2])],
        dtype: MmaDType, threads: u32,
    ) -> Result<Self, ScheduleLowerError> {
        let program = rime_schedule::tile_graph::build_tiled_product_sum(
            name, shape, panel, terms, dtype.scalar_type(), MemorySpace::Smem, threads,
        )?;
        rime_schedule::ir::validate_schedule_op_contracts_with_attachments(&program.schedule, &program.op_attachments)
            .map_err(ScheduleLowerError::OpContract)?;
        let first = program.products().next().ok_or_else(|| ScheduleLowerError::Emit("missing product".into()))?;
        let products: Vec<_> = program.product_sum(first.op).collect();
        if products.len() != terms.len() {
            return Err(ScheduleLowerError::Emit("product sum has an intervening write".into()));
        }
        let output = program.schedule.views.iter().find(|v| v.is_output)
            .and_then(|v| program.tile_maps.iter().find(|t| t.view_id == v.id))
            .ok_or_else(|| ScheduleLowerError::Emit("missing product output map".into()))?;
        let extent = u32::try_from(output.global_shape[1])
            .map_err(|_| ScheduleLowerError::Emit("product output exceeds u32".into()))?;
        Ok(Self { products, extent, step: first.n, count: program.schedule.grid[0] })
    }

    pub(crate) fn panels(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.count).map(|tile| {
            let start = tile * self.step;
            (start, self.step.min(self.extent - start))
        })
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const fn widest_swizzle(bytes: u32) -> (SwizzleMode, u32) {
    if bytes.is_multiple_of(128) {
        (SwizzleMode::B128, 128)
    } else if bytes.is_multiple_of(64) {
        (SwizzleMode::B64, 64)
    } else if bytes.is_multiple_of(32) {
        (SwizzleMode::B32, 32)
    } else {
        (SwizzleMode::None, 16)
    }
}

pub(super) fn contiguous_panels_bytes(
    view: &TensorView,
    mapping: Option<&super::ViewTileMap>,
    panel_bytes: u32,
) -> bool {
    let eb = u32::from(super::scalar_elem_bytes(view.dtype));
    if eb == 0 || !panel_bytes.is_multiple_of(eb) {
        return false;
    }
    let elems = u64::from(panel_bytes / eb);
    let Some(axis) = view.shape.len().checked_sub(1) else { return false };
    if elems == 1 {
        return true;
    }
    view.major_to_minor.iter().copied().eq(0..view.shape.len() as u32)
        && view.shape[axis].is_multiple_of(elems)
        && mapping.is_none_or(|tm| {
            tm.global_shape[axis].is_multiple_of(elems)
                && tm.mappings.iter().all(|m| m.axis != axis || m.step.is_multiple_of(elems))
        })
}

pub(super) fn contiguous_panels(view: &TensorView, mapping: Option<&super::ViewTileMap>) -> bool {
    contiguous_panels_bytes(view, mapping, 16)
}

/// Hardware-swizzled (`B128`/`B64`/`B32`) or unswizzled 16B-panel shared-memory core matrix.
/// Both WGMMA/`tcgen05` descriptor strides and every producer/consumer byte address derive from
/// this single layout so TMA/`cp.async` staging, warp MMA, and async tensor ops agree bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Matrix {
    rows: u32,
    row_bytes: u32,
    elem_bytes: u32,
    pub(super) swizzle: SwizzleMode,
    atom_bytes: u32,
    /// True for Blackwell `tcgen05` MN-major TF32 (`B128_ATOM32B`, PTX ISA §9.7.18.10.1).
    atom32b: bool,
}

impl Matrix {
    fn of(v: &TensorView, align_cap: u32, atom32b: bool) -> Self {
        let row = usize::from(is_col_major_2d(v));
        let rows = v.shape[row] as u32;
        let elem_bytes = v.dtype.byte_size_of(1).max(1) as u32;
        let row_bytes = v.shape[1 - row] as u32 * elem_bytes;
        let (swizzle, atom_bytes) = if atom32b {
            (SwizzleMode::B128, 128)
        } else if rows >= 8 && rows.is_multiple_of(8) {
            widest_swizzle(gcd_u32(row_bytes, align_cap))
        } else {
            (SwizzleMode::None, 16)
        };
        Self { rows, row_bytes, elem_bytes, swizzle, atom_bytes, atom32b }
    }

    pub(super) fn panel(self) -> (u32, rime_cute::Swizzle) {
        let transform = if self.atom32b { rime_cute::Swizzle::B128_ATOM32B } else { self.swizzle.swizzle() };
        (self.atom_bytes, transform)
    }

    /// 128B shared-memory alignment matching `.extern .shared .align 128` so post-base XOR
    /// swizzling stays inside every aligned 128B line and matches `base_offset = 0` descriptors
    /// at any 128B-aligned `%r_smem` base (including nonzero bases).
    pub(super) const fn required_align(self) -> u32 {
        match self.swizzle {
            SwizzleMode::None => 16,
            SwizzleMode::B32 | SwizzleMode::B64 | SwizzleMode::B128 => 128,
        }
    }

    fn descriptor(self, mn_major: bool, tensor_memory: bool) -> u64 {
        debug_assert!(
            !self.atom32b || (tensor_memory && mn_major),
            "B128_ATOM32B is only legal for MN-major tcgen05 operands"
        );
        if self.atom32b && tensor_memory && mn_major {
            let (leading, stride) = swizzle_mn_major_b128_atom32b_lbo_sbo(self.rows);
            return encode_tcgen05_smem_desc_b128_atom32b(0, leading, stride, 0);
        }
        if self.swizzle != SwizzleMode::None {
            return smem_desc_template(self.swizzle, self.rows, mn_major, tensor_memory);
        }
        let (block, panel) = swizzle_mn_major_lbo_sbo(SwizzleMode::None, self.rows);
        let (leading, stride) = if mn_major { (block, panel) } else { (panel, block) };
        if tensor_memory {
            encode_tcgen05_smem_desc(0, leading, stride, 0, SwizzleMode::None)
        } else {
            encode_smem_matrix_desc(0, leading, stride, 0, SwizzleMode::None)
        }
    }

    fn offset(self, mn_major: bool, outer: u32, k: u32) -> u32 {
        let (row, col) = if mn_major { (k, outer) } else { (outer, k) };
        let col_bytes = col * self.elem_bytes;
        let atom = col_bytes / self.atom_bytes;
        let in_atom = col_bytes % self.atom_bytes;
        (atom * self.rows + row) * self.atom_bytes + in_atom
    }

    /// Maps a tile-local byte offset in `reg` onto its final shared-memory address
    /// (`base_reg + base [+ extra_reg] + packed_offset`, then XOR-swizzled on the full SMEM
    /// address so `base_offset = 0` descriptors and `ldmatrix` match hardware swizzling at any
    /// 128B-aligned base, including dynamic `RingCycle` stage offsets).
    pub(super) fn pack_addr_with_base(
        self,
        body: &mut Vec<Line>,
        reg: &str,
        base: u32,
        base_reg: &str,
        extra_reg: Option<&str>,
    ) {
        if self.row_bytes != self.atom_bytes {
            if self.row_bytes.is_power_of_two() {
                let rsh = self.row_bytes.trailing_zeros();
                body.emit(Line::scalar(Alu::ShrU32, "%r_mrow", [vreg_op(reg), imm(rsh as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_mpanel", [vreg_op(reg), imm((self.row_bytes - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_mrow", [vreg_op(reg), imm(self.row_bytes as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_mpanel", [vreg_op(reg), imm(self.row_bytes as u64)]));
            }
            let ash = self.atom_bytes.trailing_zeros();
            body.emit(Line::scalar(Alu::AndB32, reg, [vreg_op("%r_mpanel"), imm((self.atom_bytes - 1) as u64)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_mpanel", [vreg_op("%r_mpanel"), imm(ash as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_mrow", [vreg_op("%r_mpanel"), imm(self.rows as u64), vreg_op("%r_mrow")]));
            body.emit(Line::scalar(Alu::MadLoU32, reg, [vreg_op("%r_mrow"), imm(self.atom_bytes as u64), vreg_op(reg)]));
        }
        if base != 0 {
            body.emit(Line::scalar(Alu::AddU32, reg, [vreg_op(reg), imm(base as u64)]));
        }
        if let Some(dr) = extra_reg {
            body.emit(Line::scalar(Alu::AddU32, reg, [vreg_op(reg), vreg_op(dr)]));
        }
        body.emit(Line::scalar(Alu::AddU32, reg, [vreg_op(reg), vreg_op(base_reg)]));
        if self.atom32b {
            emit_swizzle(body, reg, "%r_mpanel", rime_cute::Swizzle::B128_ATOM32B);
            return;
        }
        let xor_mask = self.swizzle.tma_xor_mask();
        if xor_mask != 0 {
            body.emit(Line::scalar(Alu::ShrU32, "%r_mpanel", [vreg_op(reg), imm(3)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_mpanel", [vreg_op("%r_mpanel"), ins::Operand::Imm(ins::Imm::Hex(xor_mask.into()))]));
            body.emit(Line::scalar(Alu::XorB32, reg, [vreg_op(reg), vreg_op("%r_mpanel")]));
        }
    }

    pub(super) fn pack_addr_with_reg(
        self,
        body: &mut Vec<Line>,
        reg: &str,
        base: u32,
        dyn_reg: Option<&str>,
    ) {
        self.pack_addr_with_base(body, reg, base, "%r_smem", dyn_reg);
    }
}

fn emit_pair_smem_addr_lo(body: &mut Vec<Line>, storage: ViewStorage, base: u32, dyn_reg: Option<&str>) {
    body.emit(Line::scalar(Alu::MulLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(2)]));
    if let Some(matrix) = storage.matrix() {
        matrix.pack_addr_with_reg(body, "%r_saddr", base, dyn_reg);
    } else {
        if base != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(base as u64)]));
        }
        if let Some(dr) = dyn_reg {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op(dr)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_smem")]));
    }
}

fn emit_pair_smem_addr_hi(
    body: &mut Vec<Line>,
    storage: ViewStorage,
    base: u32,
    dyn_reg: Option<&str>,
    row_bytes: u32,
) {
    match storage.matrix() {
        Some(matrix) if matrix.swizzle != SwizzleMode::None => {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(2), imm(row_bytes as u64)]));
            matrix.pack_addr_with_reg(body, "%r_saddr", base, dyn_reg);
        }
        Some(_) => body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(16)])),
        None => body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(row_bytes as u64)])),
    }
}

// A tile may also feed a warp-level product. Use the same physical layout for
// both paths, including the swizzled address of the second element in a transposed pair.
pub(super) fn emit_pair(
    body: &mut Vec<Line>,
    storage: ViewStorage,
    base: u32,
    dyn_reg: Option<&str>,
    packed: bool,
    row_bytes: u32,
    dst: &str,
) {
    emit_pair_smem_addr_lo(body, storage, base, dyn_reg);
    if packed {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec![dst.into()], addr: ins::Addr::from("%r_saddr") }));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h_lo".into()], addr: ins::Addr::from("%r_saddr") }));
        emit_pair_smem_addr_hi(body, storage, base, dyn_reg, row_bytes);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h_hi".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::instruction(Typed::Pack { wide: false, dst: dst.into(), srcs: vec!["%h_lo".into(), "%h_hi".into()] }));
    }
}

/// Mirror of [`emit_pair`] for column-major packed 16-bit (`BF16`/`F16`) SMEM stores from a
/// 32-bit TMEM `tcgen05.ld` word (`lo` at `(row, 2*col)`, `hi` at `(row, 2*col + 1)`).
pub(super) fn emit_pair_store(
    body: &mut Vec<Line>,
    storage: ViewStorage,
    base: u32,
    dyn_reg: Option<&str>,
    row_bytes: u32,
    src: &str,
) {
    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_lo".into(), "%h_hi".into()], src: src.into() }));
    emit_pair_smem_addr_lo(body, storage, base, dyn_reg);
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h_lo")], addr: ins::Addr::from("%r_saddr") }));
    emit_pair_smem_addr_hi(body, storage, base, dyn_reg, row_bytes);
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h_hi")], addr: ins::Addr::from("%r_saddr") }));
}

impl ViewStorage {
    pub(super) fn matrix(self) -> Option<Matrix> {
        match self {
            Self::Smem { matrix, .. } => matrix,
            _ => None,
        }
    }

    /// An unmapped AsyncCopy is a physical byte interval, even when its two
    /// views have different major orders. A split fill's offset lies inside
    /// that interval, before panel/swizzle packing, while the slot base lies outside.
    pub(super) fn copy_address(
        self,
        body: &mut Vec<Line>,
        base: u32,
        offset: u32,
        index: &str,
        dyn_reg: Option<&str>,
    ) {
        if let Some(matrix) = self.matrix() {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(index), imm(offset as u64)]));
            matrix.pack_addr_with_reg(body, "%r_saddr", base, dyn_reg);
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem"), imm((base + offset) as u64)]));
            if let Some(dr) = dyn_reg {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op(dr)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op(index)]));
        }
    }

    pub(super) fn smem_base(self, ring: Option<u32>) -> u32 {
        let Self::Smem { offset, .. } = self else { unreachable!() };
        ring.unwrap_or(offset)
    }
}

/// Fused in-place K-loop accumulation (`GenericStore(state) + LoopStart + Product(partial) +
/// ScanStep(state, partial, out) + LoopEnd [+ direct AsyncCopy(state -> gmem)]`), keeping the
/// running accumulator strictly in Blackwell TMEM or Hopper WGMMA registers across all K-tiles.
#[derive(Clone, Copy, Debug)]
pub(super) struct FusedKLoop {
    pub(super) init_op: usize,
    pub(super) loop_start_op: usize,
    pub(super) product_op: usize,
    pub(super) scan_op: usize,
    pub(super) loop_end_op: usize,
    pub(super) direct_copy_op: Option<usize>,
    pub(super) state_view: BufferId,
    pub(super) drain_dst_view: BufferId,
}

#[derive(Default)]
pub(super) struct Products {
    pub(super) by_op: BTreeMap<usize, Product>,
    pub(super) scratch_columns: u32,
    pub(super) uses_tcgen: bool,
    pub(super) uses_cta_group_2: bool,
    pub(super) uses_ts_tmem: bool,
    /// True when a `cta_group == 2` paired MMA executes inside a partial role and needs a
    /// role-scoped pair-ready mbarrier (`%r_tcpeer`) before leader issue.
    pub(super) uses_partial_pair_sync: bool,
    /// Thread ID (`span.start`) of the consumer role issuing `tcgen05` products (`0` for uniform).
    pub(super) tcgen_issuer_tid: u32,
    pub(super) max_tmem_drain_regs: u32,
    /// Dedicated SMEM staging buffer size (bytes) required for `DrainMode::ReleaseBeforeStore`
    /// on wide TMEM slices (`n_cols > 128`) so TMEM is always released before destination stores.
    pub(super) rbs_smem_stage_bytes: BTreeMap<usize, u32>,
    /// `LoopStart` op index -> product op indices whose WGMMA `%f_wg*` / `%f_rv*` banks must be
    /// zeroed once before entering the loop (both `FusedKLoop` and explicit in-place `ProductAccum`).
    pub(super) pre_zero_loops: BTreeMap<usize, Vec<usize>>,
    /// `LoopStart` op index -> deferred SS `tcgen05` product op indices whose `emit_tmem_role_sync`
    /// is hoisted once before loop entry (PTX ISA §9.7.16.4: consecutive elected-lane `tcgen05.mma`
    /// ops with no intervening `tcgen05.{ld,st}` need zero intra-loop barriers).
    pub(super) pre_loop_tmem_sync: BTreeMap<usize, Vec<usize>>,
    /// Per-`BufferId` register-resident WGMMA FP32 accumulator banks (`MemorySpace::Reg` `acc`).
    pub(super) reg_f32_banks: BTreeMap<BufferId, u32>,
    /// Per-`BufferId` register-resident RS WGMMA packed `B32` operand banks (`MemorySpace::Reg` `lhs`).
    pub(super) reg_b32_banks: BTreeMap<BufferId, u32>,
    pub(super) matrices: BTreeMap<BufferId, Matrix>,
    /// Second SMEM layout (`B128_ATOM32B`) materialized for views that are used as BOTH standard
    /// swizzle (K-major / non-TF32) and MN-major TF32 `tcgen05` operands (e.g. row-major `X @ X`).
    pub(super) atom32b_shadow_mats: BTreeMap<BufferId, Matrix>,
    pub(super) fused_loops: Vec<FusedKLoop>,
    pub(super) reg_drain_copies: BTreeMap<usize, (usize, BufferId)>,
    pub(super) elided_smem_views: BTreeSet<BufferId>,
    pub(super) skipped_ops: BTreeSet<usize>,
}

pub(super) struct Product {
    pub(super) atom: MmaAtom,
    dtype: MmaDType,
    pub(super) cta_group: u8,
    pub(super) m: u32,
    k: u32,
    pub(super) n: u32,
    a_smem: Option<Matrix>,
    /// Packed `.b32` register bank prefix (`%r_rv{lhs}_`) for Hopper RS-form WGMMA (`MemorySpace::Reg` `lhs`).
    pub(super) a_reg_bank: Option<String>,
    /// Per-`BufferId` FP32 register accumulator bank prefix (`%f_rv{acc}_`) for multi-accumulator Hopper Reg WGMMA.
    pub(super) acc_reg_bank: Option<String>,
    /// Per-K-step physical TMEM start column for Blackwell TS-form (`lhs` in TMEM), resolved
    /// through `TmemSlice::physical_col` to preserve gapped half-K layouts (`P^T: 0,8,16,24,64..`).
    pub(super) a_tmem_cols: Option<Vec<u32>>,
    b: Matrix,
    pub(super) tmem_dst: Option<u32>,
    /// Enclosing loop depth when a non-accumulating TMEM product alternates across 2 ping-pong
    /// 64-column score/dP turn slots (`tmem_dst + (lp{depth} & 1) * 64`).
    pub(super) dyn_tmem_turn_depth: Option<u8>,
    /// True when `acc` lives in `MemorySpace::Reg` (explicit register accumulator drained by a
    /// subsequent `AsyncCopy(reg -> gmem)` after loop exit / order barriers).
    pub(super) reg_dst: bool,
    /// Enclosing loop depth when hardware TMEM/WGMMA holds the running accumulator natively.
    pub(super) native_accum_depth: Option<usize>,
    /// True when an earlier `Product` in the same loop already initialized/accumulated `acc`, so
    /// this `Product` always accumulates (`%p_acc = true`) even on iteration 0.
    always_accum: bool,
    /// Enclosing loop depth when accumulation must read-modify-write `acc` on `lp{depth} > 0`.
    pub(super) store_accum_depth: Option<usize>,
    /// True when Hopper WGMMA or Ampere/Ada/SM120 `mma.sync` keeps its register bank live across
    /// loop iterations (zeroed before `LoopStart` via `pre_zero_loops`).
    pub(super) wgmma_in_place_accum: bool,
    /// 2D warp grid `(warps_m, warps_n)` for hardware `ldmatrix.x4`/`x2` + register-tiled `mma.sync`.
    pub(super) ms_grid: Option<(u32, u32)>,
    pub(super) defer_wait: bool,
    /// True when `emit_tmem_role_sync` is hoisted once before the enclosing K-loop (`pre_loop_tmem_sync`).
    pub(super) hoist_tmem_sync: bool,
    multiple_products: bool,
    /// Optional single-WG restriction inside a multi-WG role (`TileOpAttachment::SubWg`).
    pub(super) sub_wg: Option<u8>,
    /// True when a multi-WG role (`groups > 1`) partitions `N` across WGs (`m == 64`).
    n_split_across_groups: bool,
    /// True when LHS/RHS reads from the per-view materialized `B128_ATOM32B` shadow SMEM buffer.
    pub(super) a_atom32b_shadow: bool,
    pub(super) b_atom32b_shadow: bool,
}

/// Chooses a balanced 2D `(warps_m, warps_n)` warp grid for register-tiled `ldmatrix` + `mma.sync`
/// (`m16n8k16`) capping per-warp FP32 accumulators at 64 registers so Ampere/Ada/SM120 stay spill-free.
fn choose_mma_sync_warp_grid(num_warps: u32, m: u32, n: u32) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    for wm in 1..=num_warps {
        if !num_warps.is_multiple_of(wm) {
            continue;
        }
        let wn = num_warps / wm;
        if !m.is_multiple_of(wm * 16) || !n.is_multiple_of(wn * 8) {
            continue;
        }
        let m_atoms = m / (wm * 16);
        let n_atoms = n / (wn * 8);
        if m_atoms * n_atoms * 4 > 64 {
            continue;
        }
        if best.is_none_or(|(bwm, bwn)| wm.abs_diff(wn) < bwm.abs_diff(bwn)) {
            best = Some((wm, wn));
        }
    }
    best
}

/// Typed direct-operand read/write check for a [`ScheduleOp`].
pub(super) fn op_touches_view(op: &ScheduleOp, vid: BufferId) -> (bool, bool) {
    match op {
        ScheduleOp::AsyncCopy { src, dst, .. } => (*src == vid, *dst == vid),
        ScheduleOp::GenericStore { dst, .. } => (false, *dst == vid),
        ScheduleOp::Product { lhs, rhs, acc, .. } => (*lhs == vid || *rhs == vid, *acc == vid),
        ScheduleOp::Reduce { src, dst, .. } => (*src == vid, *dst == vid),
        ScheduleOp::ScanStep { state, input, output, .. } => {
            (*state == vid || *input == vid, *state == vid || *output == vid)
        }
        ScheduleOp::Elementwise { inputs, output, .. } => (inputs.contains(&vid), *output == vid),
        _ => (false, false),
    }
}

/// Typed read/write check for auxiliary views referenced by a [`TileOpAttachment`].
pub(super) fn attachment_touches(att: &TileOpAttachment, vid: BufferId) -> (bool, bool) {
    let Some(att) = att.unwrap_wrappers() else {
        return (false, false);
    };
    match att {
        TileOpAttachment::Reduce(kind) => {
            let (mut r, mut w) = (false, false);
            let _ = kind.visit_auxiliary_views(|v, is_read| -> Result<(), ()> {
                if v == vid {
                    if is_read {
                        r = true;
                    } else {
                        w = true;
                    }
                }
                Ok(())
            });
            (r, w)
        }
        TileOpAttachment::RowProgram { outputs, .. } => {
            (false, outputs.iter().any(|&(v, _)| v == vid))
        }
        TileOpAttachment::RowReduceProgram { pre_side_views, post_side_views, outputs, .. } => (
            pre_side_views.contains(&vid) || post_side_views.contains(&vid),
            outputs.contains(&vid),
        ),
        TileOpAttachment::RowPersistentReduce {
            pass1_side_views,
            pass2_side_views,
            single_reg_pass2_side_views,
            outputs,
            ..
        } => (
            pass1_side_views.contains(&vid)
                || pass2_side_views.contains(&vid)
                || single_reg_pass2_side_views.contains(&vid),
            outputs.iter().any(|&(v, _)| v == vid),
        ),
        _ => (false, false),
    }
}

/// Max columns loaded per `tcgen05.ld` iteration for non-`ReleaseBeforeStore` TMEM drains:
/// 16 columns (4 `v4.f32` quads / 2 16B BF16 octs) saturates 128-bit store width while keeping
/// register usage spill-free on `ptxas 13.4` inside complex loops.
const NON_RBS_TMEM_DRAIN_CHUNK: u32 = 16;

/// Optimal power-of-two `tcgen05.ld.sync.aligned.32x32b.x{rep}` chunk width for `n_cols` columns.
pub(crate) const fn tmem_drain_chunk(n_cols: u32, max_chunk: u32) -> u32 {
    let mut c = max_chunk;
    while c > 1 {
        if n_cols.is_multiple_of(c) {
            return c;
        }
        c /= 2;
    }
    1
}

/// A tcgen05 instruction owns at most 256 columns, in eight-column
/// increments per CTA. Each final instruction owns exactly its tail.
pub(crate) fn tcgen_n_atoms(n: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..n).step_by(256).map(move |col| (col, (n - col).min(256)))
}

/// Contiguous split-B TMEM drain segments `(tmem_col_offset, out_col_base, seg_width)` for
/// multi-atom paired `cta_group::2` wide-N (`N ∈ {384, 512}`) explicit TMEM accumulators:
/// each atom `(col_off, atom_w)` stores CTA-0 half `col_off/2..` in TMEM `col_off..col_off+atom_w/2`
/// and CTA-1 half `n/2 + col_off/2..` in TMEM `col_off+atom_w/2..col_off+atom_w`.
pub(crate) fn tcgen_split_b_drain_segments(n: u32) -> Vec<(u32, u32, u32)> {
    let mut segs = Vec::new();
    for (col_off, atom_w) in tcgen_n_atoms(n) {
        let half_w = atom_w / 2;
        segs.push((col_off, col_off / 2, half_w));
        segs.push((col_off + half_w, n / 2 + col_off / 2, half_w));
    }
    segs
}

/// Shared TMEM drain geometry and contiguous `(tmem_col_offset, out_col_base, seg_width)` segment
/// mapping used across Copy, TMA, and Hook TMEM drains (including Layout B, Layout F, and paired
/// 2-CTA wide-N `N ∈ {384, 512}` split-B column permutation).
pub(super) fn tmem_drain_layout_segments(
    cta_group: u8,
    rows: u32,
    n_cols: u32,
    has_gaps: bool,
) -> (Option<u32>, bool, Vec<(u32, u32, u32)>) {
    let (drain_n, layout_b_delta, layout_f) = paired_tmem_drain_geometry(cta_group, rows, n_cols);
    let segments = if cta_group == 2 && layout_b_delta.is_none() && n_cols > 256 && !has_gaps {
        tcgen_split_b_drain_segments(n_cols)
    } else {
        vec![(0, 0, drain_n)]
    };
    (layout_b_delta, layout_f, segments)
}

/// Greedy power-of-two decomposition of `n_cols` into `tcgen05.ld.x{64,32,16,8,4,2,1}` chunks
/// for full-tile register-buffered `DrainMode::ReleaseBeforeStore`.
fn release_before_store_chunks(mut rem: u32) -> Vec<(u32, u32)> {
    let mut chunks = Vec::new();
    let mut off = 0u32;
    for width in [64u32, 32, 16, 8, 4, 2, 1] {
        while rem >= width {
            chunks.push((off, width));
            off += width;
            rem -= width;
        }
    }
    chunks
}

fn record_tmem_drain_budget(
    op_idx: usize,
    n_cols: u32,
    is_rbs: bool,
    fragmented: bool,
    max_tmem_drain_regs: &mut u32,
    rbs_smem_stage_bytes: &mut BTreeMap<usize, u32>,
) {
    if is_rbs && n_cols > 128 {
        let stage_bytes = n_cols.saturating_mul(128).saturating_mul(4);
        rbs_smem_stage_bytes.insert(op_idx, stage_bytes);
        let need = if !fragmented {
            tmem_drain_chunk(n_cols, 64).max(if n_cols.is_multiple_of(4) { 4 } else { 1 })
        } else if n_cols.is_multiple_of(4) {
            4
        } else {
            1
        };
        *max_tmem_drain_regs = (*max_tmem_drain_regs).max(need);
    } else if is_rbs {
        *max_tmem_drain_regs = (*max_tmem_drain_regs).max(n_cols);
    } else if !fragmented {
        let need = tmem_drain_chunk(n_cols, NON_RBS_TMEM_DRAIN_CHUNK);
        *max_tmem_drain_regs = (*max_tmem_drain_regs).max(need);
    }
}

impl Products {
    pub(super) fn plan(
        program: &rime_schedule::tile_graph::TiledProgram,
        path: Option<super::ProductPath>,
        role_of: impl Fn(u32) -> RoleCtx,
        views: &BTreeMap<BufferId, &TensorView>,
        tmem: &TmemPlan,
    ) -> Self {
        struct Cand {
            idx: usize,
            lhs: BufferId,
            rhs: BufferId,
            atom: MmaAtom,
            dtype: MmaDType,
            cta_group: u8,
            m: u32,
            k: u32,
            n: u32,
            a_is_reg: bool,
            acc_reg_id: Option<BufferId>,
            sub_wg: Option<u8>,
            n_split_across_groups: bool,
            a_tmem_cols: Option<Vec<u32>>,
            tmem_dst: Option<u32>,
            ms_grid: Option<(u32, u32)>,
            accumulate_after_first: bool,
            defer_wait: bool,
            a_align_cap: u32,
            b_align_cap: u32,
            a_needs_atom32b: bool,
            b_needs_atom32b: bool,
        }

        let (schedule, attachments) = (&program.schedule, &program.op_attachments);
        let mut op_loop_info: Vec<Option<(usize, usize)>> = vec![None; schedule.ops.len()];
        let mut loop_product_count: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        let mut loop_end_of: BTreeMap<usize, usize> = BTreeMap::new();
        {
            let mut lstack: Vec<(usize, usize)> = Vec::new();
            for (i, op) in schedule.ops.iter().enumerate() {
                match *op {
                    ScheduleOp::LoopStart { .. } => {
                        let d = lstack.len();
                        lstack.push((d, i));
                    }
                    ScheduleOp::LoopEnd { .. } => {
                        if let Some((_, ls)) = lstack.pop() {
                            loop_end_of.insert(ls, i);
                        }
                    }
                    _ => {
                        if let Some(&top) = lstack.last() {
                            op_loop_info[i] = Some(top);
                            if let ScheduleOp::Product { role, .. } = *op {
                                for &(_, ls) in &lstack {
                                    *loop_product_count.entry((ls, role)).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        let tma_ring_views: std::collections::BTreeSet<BufferId> = schedule
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| match *op {
                ScheduleOp::AsyncCopy { dst, ring: Some(_), .. }
                    if matches!(
                        attachments.get(&i).and_then(TileOpAttachment::unwrap_wrappers),
                        Some(TileOpAttachment::TmaTransfer { .. })
                    ) =>
                {
                    Some(dst)
                }
                _ => None,
            })
            .collect();
        let reg_tma_drain_views: std::collections::BTreeSet<BufferId> = schedule
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| match *op {
                ScheduleOp::AsyncCopy { src, ring: None, .. }
                    if views.get(&src).is_some_and(|v| v.space == MemorySpace::Reg)
                        && matches!(
                            attachments.get(&i).and_then(TileOpAttachment::unwrap_wrappers),
                            Some(TileOpAttachment::TmaTransfer { .. })
                        ) =>
                {
                    Some(src)
                }
                _ => None,
            })
            .collect();
        let mut cands = Vec::new();
        let mut result = Self::default();

        for (idx, op) in schedule.ops.iter().enumerate() {
            if let ScheduleOp::Reduce { src, dst, .. } = *op
                && views[&dst].space == MemorySpace::Reg
                && let Some(&source_words) = result.reg_f32_banks.get(&src)
            {
                if views[&dst].dtype == ScalarDType::F32 {
                    result.reg_f32_banks.insert(dst, source_words);
                }
                // A transpose into a 16-bit matrix consumes the packed
                // form of this same fragment, two elements per word.
                result.reg_b32_banks.insert(dst, source_words / 2);
            }
            let Some(rime_schedule::tile_graph::ProductTile {
                lhs, rhs, acc, m, n, k, role, cta_group, options, ..
            }) = program.product(idx) else { continue };
            let rime_schedule::tile_graph::ProductOptions {
                transpose_lhs: tl, transpose_rhs: tr,
                accumulate_after_first: acc_after_first, defer_wait,
            } = options;
            let ctx = role_of(role);
            let (a, b, out) = (views[&lhs], views[&rhs], views[&acc]);
            let has_accum = matches!(
                attachments.get(&idx).and_then(TileOpAttachment::unwrap_wrappers),
                Some(TileOpAttachment::ProductAccum { .. })
            );
            let allow_tf32 = schedule.precision != rime_schedule::ir::PrecisionMode::Accurate
                && (out.space != MemorySpace::Smem || has_accum);
            let dtype = match (a.dtype, b.dtype) {
                (ScalarDType::Bf16, ScalarDType::Bf16) => MmaDType::Bf16,
                (ScalarDType::F16, ScalarDType::F16) => MmaDType::F16,
                (ScalarDType::F32, ScalarDType::F32) if allow_tf32 => MmaDType::Tf32,
                (ScalarDType::F8E4M3, ScalarDType::F8E4M3) => MmaDType::F8E4M3,
                (ScalarDType::F8E5M2, ScalarDType::F8E5M2) => MmaDType::F8E5M2,
                _ => continue,
            };
            let min_k = if matches!(dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
                32
            } else if matches!(dtype, MmaDType::Tf32) {
                8
            } else {
                16
            };
            if b.space != MemorySpace::Smem
                || out.dtype != ScalarDType::F32
                || !k.is_multiple_of(min_k)
                || !n.is_multiple_of(8)
            {
                continue;
            }
            let a_is_tmem = a.space == MemorySpace::Tmem;
            let a_is_reg = a.space == MemorySpace::Reg;
            if !a_is_tmem && !a_is_reg && a.space != MemorySpace::Smem {
                continue;
            }
            let a_mn = is_col_major_2d(a) ^ tl;
            let b_mn = !(is_col_major_2d(b) ^ tr);

            let operand = mma_operand_type(dtype);
            let mut tmem_dst = None;
            let mut a_tmem_cols: Option<Vec<u32>> = None;
            let mut ms_grid = None;
            let mut acc_reg_id = None;
            let sub_wg = attachments.get(&idx).and_then(TileOpAttachment::sub_wg);
            let mut n_split_across_groups = false;

            let tmem_mma_only = out.space == MemorySpace::Tmem && defer_wait;
            let paired_tma_ws = cta_group == 2
                && ctx.is_partial()
                && (ctx.span.start.is_multiple_of(128)
                    || (tmem_mma_only && ctx.span.start.is_multiple_of(32)))
                && (a_is_tmem || tma_ring_views.contains(&lhs))
                && tma_ring_views.contains(&rhs);
            let mut a_needs_atom32b = false;
            let mut b_needs_atom32b = false;
            let atom = if path.is_some_and(super::ProductPath::warpgroup)
                && cta_group == 1
                && !a_is_tmem
                && (!a_is_reg || !a_mn)
                && !(matches!(dtype, MmaDType::Tf32 | MmaDType::F8E4M3 | MmaDType::F8E5M2)
                    && (a_mn || b_mn))
                && m.is_multiple_of(64)
                && ctx.span.start.is_multiple_of(128)
                && ctx.span.threads.is_multiple_of(128)
            {
                let groups = if sub_wg.is_some() { 1 } else { ctx.span.threads / 128 };
                if a_is_reg && m != groups * 64 {
                    continue;
                }
                n_split_across_groups = groups > 1 && m == 64 && n.is_multiple_of(groups * 8);
                let eff_n = if n_split_across_groups { n / groups } else { n };
                let m_tiles_per_wg = if sub_wg.is_some() {
                    m / 64
                } else if n_split_across_groups {
                    1
                } else {
                    (m / 64).div_ceil(groups)
                };
                let width = (1..=(eff_n / 8).min(256 / 8))
                    .rev()
                    .map(|v| v * 8)
                    .find(|&w| eff_n.is_multiple_of(w))
                    .unwrap();
                let use_per_view_reg_bank = out.space == MemorySpace::Reg
                    && !reg_tma_drain_views.contains(&acc)
                    && (a_is_reg
                        || sub_wg.is_some()
                        || n_split_across_groups
                        || m_tiles_per_wg > 1
                        || eff_n > width
                        || !acc_after_first
                        || op_loop_info[idx].is_some_and(|(_, ls)| {
                            loop_product_count.get(&(ls, role)).copied().unwrap_or(0) > 1
                        }));
                if use_per_view_reg_bank {
                    acc_reg_id = Some(acc);
                    let entry = result.reg_f32_banks.entry(acc).or_insert(0);
                    *entry = (*entry).max(m_tiles_per_wg * (eff_n / 2));
                }
                if a_is_reg {
                    let entry = result.reg_b32_banks.entry(lhs).or_insert(0);
                    *entry = (*entry).max((k / 16) * 4);
                }
                MmaAtom::wgmma(operand, width, dtype.wgmma_k())
            } else if path.is_some_and(super::ProductPath::uses_tmem)
                && !a_is_reg
                && out.space != MemorySpace::Reg
                && (!result.uses_tcgen || result.tcgen_issuer_tid == ctx.span.start)
                && ((ctx.span.threads == 128
                    && ctx.span.start.is_multiple_of(128)
                    && (!ctx.is_partial() || cta_group == 1 || paired_tma_ws || tmem.slices.contains_key(&idx)))
                    || (ctx.span.threads >= 32
                        && ctx.span.threads.is_multiple_of(32)
                        && ctx.span.start.is_multiple_of(32)
                        && (tmem_mma_only || (ctx.span.threads == 32 && tmem.slices.contains_key(&idx)))))
                && (m == 128 || m == 64)
                && cta_group == schedule.cta_group
            {
                let paired = cta_group == 2;
                let layout_b = paired && m == 64;
                let rhs_n_axis = usize::from(!tr);
                let rhs_split_ok = !paired
                    || (n.is_multiple_of(16) && b.shape[rhs_n_axis] == u64::from(n / 2));
                if !rhs_split_ok {
                    continue;
                }
                // PTX ISA §9.7.18.10.1 requires `B128_ATOM32B` (32-elem / 128B atoms) for MN-major TF32,
                // which is illegal for K-major operands. Views used in both orientations (including
                // self-products like row-major TF32 `X @ X`) materialize a second `B128_ATOM32B` SMEM
                // layout below so they stay on `tcgen05` without corrupting standard-swizzle uses.
                if matches!(dtype, MmaDType::Tf32) {
                    if a_mn && (a_is_tmem || tma_ring_views.contains(&lhs) || !m.is_multiple_of(32)) {
                        continue;
                    }
                    let bn_local = if paired { n / 2 } else { n };
                    if b_mn && (tma_ring_views.contains(&rhs) || !bn_local.is_multiple_of(32)) {
                        continue;
                    }
                    a_needs_atom32b = a_mn;
                    b_needs_atom32b = b_mn;
                }
                if !n.is_multiple_of(8 * u32::from(cta_group)) {
                    continue;
                }
                let width = n.min(256);
                let atom_k = dtype.tcgen05_k();
                if a_is_tmem {
                    if a_mn || layout_b || m == 64 {
                        continue;
                    }
                    let Some(lhs_slice) = tmem.lhs_slices.get(&idx) else { continue };
                    let k_cols_step = atom_k / 2;
                    let mut cols = Vec::with_capacity((k / atom_k) as usize);
                    let mut atoms_ok = true;
                    for i in 0..(k / atom_k) {
                        let c0 = i * k_cols_step;
                        let p0 = lhs_slice.physical_col(c0);
                        if (1..k_cols_step).any(|j| lhs_slice.physical_col(c0 + j) != p0 + j) {
                            atoms_ok = false;
                            break;
                        }
                        cols.push(p0);
                    }
                    if !atoms_ok {
                        continue;
                    }
                    a_tmem_cols = Some(cols);
                }
                if let Some(slice) = tmem.slices.get(&idx) {
                    // Layout B keeps both column halves within one atom.
                    if !slice.gaps.is_empty() || (layout_b && width != n) {
                        continue;
                    }
                    tmem_dst = Some(slice.start);
                } else if tmem.columns == 0 {
                    let scratch_w = if layout_b { width / 2 } else { width };
                    result.scratch_columns = result.scratch_columns.max(scratch_w);
                } else {
                    continue;
                }
                result.uses_tcgen = true;
                result.tcgen_issuer_tid = role_of(role).span.start;
                if paired {
                    result.uses_cta_group_2 = true;
                    if ctx.is_partial()
                        && !(ctx.span.threads == 32 && defer_wait && tmem_dst.is_some())
                    {
                        result.uses_partial_pair_sync = true;
                    }
                }
                if a_is_tmem {
                    result.uses_ts_tmem = true;
                }
                let atom_m = if paired { m * 2 } else { m };
                MmaAtom::tcgen05(operand, cta_group, atom_m, width, atom_k, false)
            } else if path.is_some() && cta_group == 1
                && !a_is_tmem
                && !a_is_reg
                && sub_wg.is_none()
                && matches!(dtype, MmaDType::Bf16 | MmaDType::F16)
                && m >= 16
                && m.is_multiple_of(16)
                && n >= 8
                && n.is_multiple_of(8)
                && k >= 16
                && k.is_multiple_of(16)
                && ctx.span.start.is_multiple_of(32)
                && ctx.span.threads >= 32
                && ctx.span.threads.is_multiple_of(32)
                && let Some(grid) = choose_mma_sync_warp_grid(ctx.span.threads / 32, m, n)
            {
                ms_grid = Some(grid);
                MmaAtom::mma_sync(operand)
            } else {
                continue;
            };

            // For multi-atom MN-major stepping, keep every tile step swizzle-atom aligned so
            // descriptor `base_offset` stays 0 across every subtile (`MmaSync` computes swizzled
            // `ldmatrix` addresses per lane and always accepts full 128B swizzle).
            let elem_b = if matches!(dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2) {
                1u32
            } else if matches!(dtype, MmaDType::Tf32) {
                4u32
            } else {
                2u32
            };
            let is_ms = matches!(atom.kind, MmaAtomKind::MmaSync);
            let a_align_cap = if !is_ms && a_mn && m > atom.m { atom.m * elem_b } else { 128 };
            let last_atom = (n - 1) % atom.n + 1;
            let b_step_n = last_atom / u32::from(cta_group);
            let b_align_cap = if !is_ms && b_mn && n > atom.n { b_step_n * elem_b } else { 128 };

            cands.push(Cand {
                idx,
                lhs,
                rhs,
                atom,
                dtype,
                cta_group,
                m,
                k,
                n,
                a_is_reg,
                acc_reg_id,
                sub_wg,
                n_split_across_groups,
                a_tmem_cols,
                tmem_dst,
                ms_grid,
                accumulate_after_first: acc_after_first,
                defer_wait,
                a_align_cap,
                b_align_cap,
                a_needs_atom32b,
                b_needs_atom32b,
            });
        }

        // Resolve `B128_ATOM32B` vs standard-swizzle layout conflicts (including single-view TF32
        // self-products `X @ X` and cross-product reuse): keep the primary view in standard swizzle
        // and materialize a second `B128_ATOM32B` shadow SMEM layout for conflicting MN-major uses.
        let mut req_atom32b: BTreeSet<BufferId> = BTreeSet::new();
        let mut req_std_swiz: BTreeSet<BufferId> = BTreeSet::new();
        for c in &cands {
            if c.a_tmem_cols.is_none() && !c.a_is_reg {
                if c.a_needs_atom32b {
                    req_atom32b.insert(c.lhs);
                } else {
                    req_std_swiz.insert(c.lhs);
                }
            }
            if c.b_needs_atom32b {
                req_atom32b.insert(c.rhs);
            } else {
                req_std_swiz.insert(c.rhs);
            }
        }
        let conflicted_atom32b: BTreeSet<BufferId> =
            req_atom32b.intersection(&req_std_swiz).copied().collect();
        let mut view_align_cap: BTreeMap<BufferId, u32> = BTreeMap::new();
        let mut view_atom32b: BTreeSet<BufferId> = BTreeSet::new();
        for c in &cands {
            if c.a_tmem_cols.is_none() && !c.a_is_reg {
                let cap = view_align_cap.entry(c.lhs).or_insert(128);
                *cap = gcd_u32(*cap, c.a_align_cap);
                if c.a_needs_atom32b && !conflicted_atom32b.contains(&c.lhs) {
                    view_atom32b.insert(c.lhs);
                }
            }
            let cap = view_align_cap.entry(c.rhs).or_insert(128);
            *cap = gcd_u32(*cap, c.b_align_cap);
            if c.b_needs_atom32b && !conflicted_atom32b.contains(&c.rhs) {
                view_atom32b.insert(c.rhs);
            }
        }

        // A declared swizzle also binds a standalone tensor panel.
        // Its ordinary copies, TMA descriptors and tensor instructions
        // all read the same resolved layout, even without a product.
        for (&idx, att) in attachments {
            if let Some(TileOpAttachment::FragmentCopy {
                map: rime_schedule::tile_graph::FragmentMap::Identity
                    | rime_schedule::tile_graph::FragmentMap::SplitRows { .. }, ..
            }) = att.unwrap_wrappers()
                && let ScheduleOp::AsyncCopy { src, dst, .. } = schedule.ops[idx]
                && (views[&src].space == MemorySpace::Tmem || views[&dst].space == MemorySpace::Tmem)
            {
                for vid in [src, dst].into_iter().chain(att.second_panel()) {
                    let view = views[&vid];
                    if view.space == MemorySpace::Smem && view.swizzle != SwizzleMode::None {
                        view_align_cap.entry(vid).or_insert(view.swizzle.bytes());
                    }
                }
            }
        }
        for (&vid, &cap) in &view_align_cap {
            result.matrices.insert(vid, Matrix::of(views[&vid], cap, view_atom32b.contains(&vid)));
            if conflicted_atom32b.contains(&vid) {
                result.atom32b_shadow_mats.insert(vid, Matrix::of(views[&vid], cap, true));
            }
        }

        for c in cands {
            let _ = (c.a_align_cap, c.b_align_cap);
            let a_atom32b_shadow =
                c.a_tmem_cols.is_none() && !c.a_is_reg && c.a_needs_atom32b && conflicted_atom32b.contains(&c.lhs);
            let b_atom32b_shadow = c.b_needs_atom32b && conflicted_atom32b.contains(&c.rhs);
            let a_smem = (c.a_tmem_cols.is_none() && !c.a_is_reg).then(|| {
                if a_atom32b_shadow {
                    result.atom32b_shadow_mats[&c.lhs]
                } else {
                    result.matrices[&c.lhs]
                }
            });
            let a_reg_bank = c.a_is_reg.then(|| format!("%r_rv{}_", c.lhs));
            let acc_reg_bank = c.acc_reg_id.map(|id| format!("%f_rv{id}_"));
            let b_mat = if b_atom32b_shadow {
                result.atom32b_shadow_mats[&c.rhs]
            } else {
                result.matrices[&c.rhs]
            };
            if matches!(c.atom.kind, MmaAtomKind::Tcgen05 { .. }) && c.tmem_dst.is_none() {
                let drain_w = if c.cta_group == 2 && (c.m == 64 || c.atom.n < c.n) {
                    c.atom.n / 2
                } else {
                    c.atom.n
                };
                let chunk = tmem_drain_chunk(drain_w, NON_RBS_TMEM_DRAIN_CHUNK);
                result.max_tmem_drain_regs = result.max_tmem_drain_regs.max(chunk);
            }
            let (native_accum_depth, always_accum, store_accum_depth, wgmma_in_place_accum) =
                if c.accumulate_after_first {
                    if let Some((depth, ls)) = op_loop_info[c.idx] {
                        let ScheduleOp::Product { acc, .. } = schedule.ops[c.idx] else {
                            unreachable!()
                        };
                        let prior_acc_writer = (ls + 1..c.idx).any(|j| {
                            matches!(schedule.ops[j], ScheduleOp::Product { acc: pa, .. } if pa == acc)
                        });
                        let exclusive = loop_product_count
                            .get(&(ls, schedule.ops[c.idx].role()))
                            .copied()
                            .unwrap_or(0)
                            == 1
                            || c.acc_reg_id.is_some();
                        let acc_untouched_in_loop = |ls: usize| {
                            let le = loop_end_of.get(&ls).copied().unwrap_or(schedule.ops.len());
                            (ls + 1..le).all(|j| {
                                j == c.idx
                                    || (c.sub_wg.is_some()
                                        && attachments
                                            .get(&j)
                                            .and_then(TileOpAttachment::sub_wg)
                                            .is_some_and(|w| Some(w) != c.sub_wg))
                                    || (!op_touches_view(&schedule.ops[j], acc).1
                                        && !attachments
                                            .get(&j)
                                            .is_some_and(|a| attachment_touches(a, acc).1))
                            })
                        };
                        match c.atom.kind {
                            MmaAtomKind::Tcgen05 { .. } if c.tmem_dst.is_some() => {
                                (Some(depth), prior_acc_writer, None, false)
                            }
                            MmaAtomKind::Wgmma
                                if exclusive
                                    && (c.acc_reg_id.is_some()
                                        || (c.atom.n == c.n
                                            && c.sub_wg.is_none()
                                            && !c.n_split_across_groups
                                            && c.m / c.atom.m
                                                <= role_of(schedule.ops[c.idx].role()).span.threads / 128))
                                    && acc_untouched_in_loop(ls) =>
                            {
                                let pz = result.pre_zero_loops.entry(ls).or_default();
                                let already_zeroed = c.acc_reg_id.is_some_and(|acc_id| {
                                    pz.iter().any(|&prev_idx| {
                                        matches!(schedule.ops[prev_idx], ScheduleOp::Product { acc: pa, .. } if pa == acc_id)
                                    })
                                });
                                if !already_zeroed {
                                    pz.push(c.idx);
                                }
                                (Some(depth), prior_acc_writer, None, true)
                            }
                            MmaAtomKind::MmaSync
                                if exclusive
                                    && c.ms_grid.is_some()
                                    && acc_untouched_in_loop(ls) =>
                            {
                                result.pre_zero_loops.entry(ls).or_default().push(c.idx);
                                (Some(depth), false, None, true)
                            }
                            _ => (None, false, Some(depth), false),
                        }
                    } else {
                        (None, false, None, false)
                    }
                } else {
                    (None, false, None, false)
                };
            let ScheduleOp::Product { acc: prod_acc, role: prod_role, .. } = schedule.ops[c.idx] else {
                unreachable!()
            };
            let reg_dst = views[&prod_acc].space == MemorySpace::Reg;
            if reg_dst && !wgmma_in_place_accum && acc_reg_bank.is_none() {
                continue;
            }
            if reg_dst {
                for (copy_idx, op) in schedule.ops.iter().enumerate() {
                    let (src, dst, c_role) = match op {
                        ScheduleOp::AsyncCopy { src, dst, ring: None, role, .. } => (*src, *dst, *role),
                        ScheduleOp::Elementwise { inputs, output, role, .. }
                            if !inputs.is_empty() && matches!(attachments.get(&copy_idx)
                                .and_then(TileOpAttachment::unwrap_wrappers), Some(TileOpAttachment::Hook { .. })) =>
                        {
                            (inputs[0], *output, *role)
                        }
                        _ => continue,
                    };
                    if src == prod_acc
                        && c_role == prod_role
                        && (c.sub_wg.is_none()
                            || attachments.get(&copy_idx).and_then(TileOpAttachment::sub_wg) == c.sub_wg)
                    {
                        result.reg_drain_copies.insert(copy_idx, (c.idx, dst));
                    }
                }
            }
            let dyn_tmem_turn_depth = if c.tmem_dst.is_some()
                && native_accum_depth.is_none()
                && !always_accum
                && let Some((depth, ls)) = op_loop_info[c.idx]
                && matches!(
                    attachments.get(&ls).and_then(TileOpAttachment::unwrap_wrappers),
                    Some(TileOpAttachment::LoopDomain(d)) if d.ping_pong_wgs
                )
            {
                u8::try_from(depth).ok()
            } else {
                None
            };
            result.by_op.insert(
                c.idx,
                Product {
                    atom: c.atom,
                    dtype: c.dtype,
                    cta_group: c.cta_group,
                    m: c.m,
                    k: c.k,
                    n: c.n,
                    a_smem,
                    a_reg_bank,
                    acc_reg_bank,
                    a_tmem_cols: c.a_tmem_cols,
                    b: b_mat,
                    tmem_dst: c.tmem_dst,
                    dyn_tmem_turn_depth,
                    reg_dst,
                    native_accum_depth,
                    always_accum,
                    store_accum_depth,
                    wgmma_in_place_accum,
                    ms_grid: c.ms_grid,
                    defer_wait: c.defer_wait && !matches!(c.atom.kind, MmaAtomKind::MmaSync),
                    hoist_tmem_sync: false,
                    multiple_products: op_loop_info[c.idx].is_some_and(|(_, ls)| {
                        loop_product_count[&(ls, prod_role)] > 1
                    }),
                    sub_wg: c.sub_wg,
                    n_split_across_groups: c.n_split_across_groups,
                    a_atom32b_shadow,
                    b_atom32b_shadow,
                },
            );
        }

        // Size vectorized TMEM drain registers (and SMEM staging for `ReleaseBeforeStore` when
        // `n_cols > 128`) for explicit `AsyncCopy(Tmem -> Smem/Gmem)` and `Elementwise(Hook)` TMEM drains.
        for (op_idx, op) in schedule.ops.iter().enumerate() {
            let op_att = attachments.get(&op_idx).and_then(TileOpAttachment::unwrap_wrappers);
            let tmem_src = match op {
                ScheduleOp::AsyncCopy { src, .. }
                    if views[src].space == MemorySpace::Tmem && views[src].dtype == ScalarDType::F32 =>
                {
                    Some(*src)
                }
                ScheduleOp::Elementwise { inputs, .. }
                    if matches!(op_att, Some(TileOpAttachment::Hook { .. }))
                        && inputs
                            .first()
                            .is_some_and(|id| views[id].space == MemorySpace::Tmem && views[id].dtype == ScalarDType::F32) =>
                {
                    inputs.first().copied()
                }
                _ => None,
            };
            if let Some(src) = tmem_src
                && let Some(slice) = tmem.slices.get(&op_idx)
            {
                let n_cols = views[&src].shape.get(1).copied().unwrap_or(1) as u32;
                let is_rbs = matches!(
                    op_att,
                    Some(TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore))
                );
                record_tmem_drain_budget(
                    op_idx,
                    n_cols,
                    is_rbs,
                    !slice.gaps.is_empty(),
                    &mut result.max_tmem_drain_regs,
                    &mut result.rbs_smem_stage_bytes,
                );
            }
        }

        result.detect_fused_k_loops(schedule, attachments, &role_of, views);

        // Hoist `emit_tmem_role_sync` out of inner SS `tcgen05` K-loops when no other op in that
        // loop accesses TMEM (avoiding 128-thread `barrier.sync` stalls on every K-step).
        let mut loop_stack: Vec<usize> = Vec::new();
        let mut inner_loops: Vec<(usize, usize)> = Vec::new();
        for (i, op) in schedule.ops.iter().enumerate() {
            match op {
                ScheduleOp::LoopStart { .. } => loop_stack.push(i),
                ScheduleOp::LoopEnd { .. } => {
                    if let Some(start) = loop_stack.pop()
                        && !schedule.ops[start + 1..i]
                            .iter()
                            .any(|o| matches!(o, ScheduleOp::LoopStart { .. } | ScheduleOp::LoopEnd { .. }))
                    {
                        inner_loops.push((start, i));
                    }
                }
                _ => {}
            }
        }
        let op_touches_tmem = |j: usize| -> bool {
            let op = &schedule.ops[j];
            let att = attachments.get(&j);
            views.iter().any(|(&vid, v)| {
                v.space == MemorySpace::Tmem
                    && (op_touches_view(op, vid) != (false, false)
                        || att.is_some_and(|a| attachment_touches(a, vid) != (false, false)))
            })
        };
        for (l_start, l_end) in inner_loops {
            let tmem_ops: Vec<usize> = (l_start + 1..l_end).filter(|&j| op_touches_tmem(j)).collect();
            if !tmem_ops.is_empty()
                && tmem_ops.iter().all(|&p_idx| {
                    result.by_op.get(&p_idx).is_some_and(|prod| {
                        prod.defer_wait
                            && prod.native_accum_depth.is_some()
                            && prod.a_tmem_cols.is_none()
                            && matches!(prod.atom.kind, MmaAtomKind::Tcgen05 { .. })
                    })
                })
            {
                for &p_idx in &tmem_ops {
                    result.by_op.get_mut(&p_idx).unwrap().hoist_tmem_sync = true;
                }
                result.pre_loop_tmem_sync.entry(l_start).or_default().push(tmem_ops[0]);
            }
        }
        result
    }

    /// Whether `op_idx` is a fused Blackwell `tcgen05` K-loop's direct GMEM drain copy.
    pub(super) fn is_fused_tcgen_direct_copy(&self, op_idx: usize) -> bool {
        self.fused_loops.iter().any(|fl| {
            fl.direct_copy_op == Some(op_idx)
                && self
                    .by_op
                    .get(&fl.product_op)
                    .is_some_and(|p| matches!(p.atom.kind, MmaAtomKind::Tcgen05 { .. }))
        })
    }

    pub(super) fn matrix_alignment(&self, vid: BufferId) -> u32 {
        self.matrices.get(&vid).map_or(16, |m| m.required_align())
    }

    /// Detects `(GenericStore(state), LoopStart, ..., Product(partial), ScanStep(state, partial, out), LoopEnd)`
    /// patterns (e.g. `build_tiled_gemm_program`, `build_tiled_grouped_gemm_program`) and fuses
    /// accumulation in-place inside TMEM / `%f_wg*` registers across the entire K-loop, eliding
    /// per-K-tile SMEM drains, the scalar `ScanStep` loop, and dead SMEM intermediates.
    fn detect_fused_k_loops(
        &mut self,
        schedule: &KernelSchedule,
        attachments: &BTreeMap<usize, TileOpAttachment>,
        role_of: &impl Fn(u32) -> RoleCtx,
        views: &BTreeMap<BufferId, &TensorView>,
    ) {
        let ops = &schedule.ops;
        let mut loop_pairs: Vec<(usize, usize, u64, u32)> = Vec::new();
        let mut stack: Vec<(usize, u64, u32)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            match *op {
                ScheduleOp::LoopStart { trip_count_hint, role } => {
                    stack.push((i, trip_count_hint, role));
                }
                ScheduleOp::LoopEnd { .. } => {
                    if let Some((start, trips, role)) = stack.pop()
                        && stack.is_empty()
                    {
                        loop_pairs.push((start, i, trips, role));
                    }
                }
                _ => {}
            }
        }

        let mut planned_loops = Vec::new();
        for (l_start, l_end, trips, l_role) in loop_pairs {
            if trips == 0 {
                continue;
            }
            // Only fuse single-level loops with no nested LoopStart inside.
            if ops[l_start + 1..l_end]
                .iter()
                .any(|op| matches!(op, ScheduleOp::LoopStart { .. } | ScheduleOp::LoopEnd { .. }))
            {
                continue;
            }
            // Locate exactly one `(Product, ScanStep)` pair inside the loop.
            let mut found: Option<(usize, usize, BufferId, BufferId, BufferId)> = None;
            for p_idx in l_start + 1..l_end {
                let ScheduleOp::Product { acc: partial, role: p_role, .. } = ops[p_idx] else {
                    continue;
                };
                let s_idx = p_idx + 1;
                if s_idx >= l_end {
                    continue;
                }
                let ScheduleOp::ScanStep { state, input, output, role: s_role } = ops[s_idx] else {
                    continue;
                };
                if input != partial || p_role != l_role || s_role != l_role {
                    continue;
                }
                let Some(prod) = self.by_op.get(&p_idx) else { continue };
                let ctx = role_of(p_role);
                let fits_in_place = prod.tmem_dst.is_none()
                    && (prod.atom.n == prod.n || matches!(prod.atom.kind, MmaAtomKind::MmaSync))
                    && prod.native_accum_depth.is_none()
                    && prod.store_accum_depth.is_none()
                    && match prod.atom.kind {
                        MmaAtomKind::Tcgen05 { .. } => true,
                        MmaAtomKind::Wgmma => {
                            prod.sub_wg.is_none()
                                && !prod.n_split_across_groups
                                && prod.m / prod.atom.m <= ctx.span.threads / 128
                        }
                        MmaAtomKind::MmaSync => prod.ms_grid.is_some(),
                    };
                if !fits_in_place {
                    continue;
                }
                // Exclusive accumulator ownership: no other Product may share this loop's
                // scratch TMEM or Hopper WGMMA register bank.
                if (l_start + 1..l_end).any(|k| k != p_idx && matches!(ops[k], ScheduleOp::Product { .. })) {
                    continue;
                }
                let partial_v = views[&partial];
                let st_v = views[&state];
                let out_v = views[&output];
                if partial_v.space != MemorySpace::Smem
                    || partial_v.is_output
                    || st_v.space != MemorySpace::Smem
                    || st_v.dtype != ScalarDType::F32
                    || is_col_major_2d(st_v)
                    || out_v.space != MemorySpace::Smem
                    || out_v.is_output
                    || st_v.shape != [u64::from(prod.m), u64::from(prod.n)]
                {
                    continue;
                }
                found = Some((p_idx, s_idx, partial, state, output));
                break;
            }
            let Some((p_idx, s_idx, partial, state, output)) = found else { continue };
            // Verify `partial` and `output` are strictly dead outside `(p_idx, s_idx)`, and
            // `state` is initialized once by `GenericStore` before `l_start` and untouched inside
            // (including typed auxiliary views in `TileOpAttachment::Reduce` such as OnlineSoftmax `acc_view`).
            let mut init_op: Option<usize> = None;
            let mut state_readers_after: Vec<usize> = Vec::new();
            let mut valid = true;
            for (i, op) in ops.iter().enumerate() {
                if i == p_idx || i == s_idx {
                    continue;
                }
                let att = attachments.get(&i);
                let (pr, pw) = op_touches_view(op, partial);
                let (apr, apw) = att.map_or((false, false), |a| attachment_touches(a, partial));
                let (or, ow) = op_touches_view(op, output);
                let (aor, aow) = att.map_or((false, false), |a| attachment_touches(a, output));
                if pr || pw || apr || apw || or || ow || aor || aow {
                    valid = false;
                    break;
                }
                let (sr0, sw0) = op_touches_view(op, state);
                let (asr, asw) = att.map_or((false, false), |a| attachment_touches(a, state));
                let sr = sr0 || asr;
                let sw = sw0 || asw;
                if i < l_start {
                    if sr {
                        valid = false;
                        break;
                    }
                    if sw {
                        if init_op.is_none()
                            && !asw
                            && matches!(op, ScheduleOp::GenericStore { dst, .. } if *dst == state)
                        {
                            init_op = Some(i);
                        } else {
                            valid = false;
                            break;
                        }
                    }
                } else if i <= l_end {
                    if sr || sw {
                        valid = false;
                        break;
                    }
                } else {
                    if sw {
                        valid = false;
                        break;
                    }
                    if sr {
                        state_readers_after.push(i);
                    }
                }
            }
            let Some(init_op) = init_op else { continue };
            if !valid {
                continue;
            }

            // If the sole post-loop consumer of `state` is an exact full-tile unringed
            // `AsyncCopy(state -> Gmem)` with matching dtype/shape/row-major layout, no alias,
            // and no intervening read/write/control op on `dst`, drain directly to `dst` and
            // elide SMEM `state` completely.
            let st_v = views[&state];
            let mut direct_copy_op = None;
            let mut drain_dst_view = state;
            if state_readers_after.len() == 1 {
                let c_idx = state_readers_after[0];
                if let ScheduleOp::AsyncCopy { src, dst, ring: None, bytes, role: c_role, .. } = ops[c_idx]
                    && src == state
                    && c_role == l_role
                    && bytes == views[&dst].bytes()
                    && views[&dst].space == MemorySpace::Gmem
                    && views[&dst].is_output
                    && matches!(views[&dst].dtype, ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16)
                    && views[&dst].shape == st_v.shape
                    && views[&dst].major_to_minor == st_v.major_to_minor
                    && views[&dst].aliased_input.is_none()
                    && ops[l_end + 1..c_idx].iter().enumerate().all(|(off, op)| {
                        let j = l_end + 1 + off;
                        let (dr, dw) = op_touches_view(op, dst);
                        let (adr, adw) = attachments
                            .get(&j)
                            .map_or((false, false), |a| attachment_touches(a, dst));
                        !dr && !dw
                            && !adr
                            && !adw
                            && !matches!(
                                op,
                                ScheduleOp::MaskedStart { .. }
                                    | ScheduleOp::MaskedEnd { .. }
                                    | ScheduleOp::LoopStart { .. }
                                    | ScheduleOp::LoopEnd { .. }
                            )
                    })
                {
                    direct_copy_op = Some(c_idx);
                    drain_dst_view = dst;
                }
            }

            planned_loops.push(FusedKLoop {
                init_op,
                loop_start_op: l_start,
                product_op: p_idx,
                scan_op: s_idx,
                loop_end_op: l_end,
                direct_copy_op,
                state_view: state,
                drain_dst_view,
            });
            self.elided_smem_views.insert(partial);
            self.elided_smem_views.insert(output);
            if direct_copy_op.is_some() {
                self.elided_smem_views.insert(state);
            }
        }

        for fl in &planned_loops {
            if let Some(prod) = self.by_op.get_mut(&fl.product_op) {
                prod.native_accum_depth = Some(0);
                prod.wgmma_in_place_accum =
                    matches!(prod.atom.kind, MmaAtomKind::Wgmma | MmaAtomKind::MmaSync);
                prod.defer_wait = !matches!(prod.atom.kind, MmaAtomKind::MmaSync);
                if prod.wgmma_in_place_accum {
                    self.pre_zero_loops.entry(fl.loop_start_op).or_default().push(fl.product_op);
                }
            }
            self.skipped_ops.insert(fl.init_op);
            self.skipped_ops.insert(fl.scan_op);
            if let Some(c_idx) = fl.direct_copy_op
                && let Some(prod) = self.by_op.get(&fl.product_op)
                && matches!(prod.atom.kind, MmaAtomKind::Tcgen05 { .. })
            {
                let drain_w = if prod.cta_group == 2 && prod.m == 64 { prod.n / 2 } else { prod.n };
                let is_rbs = matches!(
                    attachments.get(&c_idx),
                    Some(TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore))
                );
                record_tmem_drain_budget(
                    c_idx,
                    drain_w,
                    is_rbs,
                    false,
                    &mut self.max_tmem_drain_regs,
                    &mut self.rbs_smem_stage_bytes,
                );
            }
        }
        self.fused_loops = planned_loops;
    }

    pub(super) fn registers(&self, regs: &mut Vec<PtxRegDecl>) {
        if !self.matrices.is_empty() {
            regs.push(PtxRegDecl::named(PtxType::U32, &["%r_mrow", "%r_mpanel"]));
        }
        if self.by_op.is_empty() && self.max_tmem_drain_regs == 0 {
            return;
        }
        if !self.by_op.is_empty() {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_da_base", "%r_db_base", "%r_da", "%r_db"],
            ));
            // Descriptor and TMEM operands have bit types in the tensor instruction ABI.
            regs.push(PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]));
            let widths: BTreeSet<_> = self
                .by_op
                .values()
                .filter(|p| matches!(p.atom.kind, MmaAtomKind::Wgmma) && p.acc_reg_bank.is_none())
                .map(|p| p.atom.n)
                .collect();
            let has_any_wgmma = self.by_op.values().any(|p| matches!(p.atom.kind, MmaAtomKind::Wgmma));
            if has_any_wgmma {
                regs.push(PtxRegDecl::named(PtxType::U32, &["%r_wg", "%r_wrow", "%r_wcol"]));
            }
            for n in widths {
                regs.push(PtxRegDecl::bank(PtxType::F32, format!("%f_wg{n}_"), n / 2));
            }
            for (&vid, &cnt) in &self.reg_f32_banks {
                regs.push(PtxRegDecl::bank(PtxType::F32, format!("%f_rv{vid}_"), cnt));
            }
            for (&vid, &cnt) in &self.reg_b32_banks {
                regs.push(PtxRegDecl::bank(PtxType::B32, format!("%r_rv{vid}_"), cnt));
            }
            let (mut ms_a_max, mut ms_b_max, mut ms_acc_max, mut ms_dbuf) = (0u32, 0u32, 0u32, false);
            for p in self.by_op.values() {
                if let Some((wm, wn)) = p.ms_grid {
                    let ma = p.m / (wm * 16);
                    let na = p.n / (wn * 8);
                    ms_a_max = ms_a_max.max(ma * 4);
                    ms_b_max = ms_b_max.max(na * 2);
                    ms_acc_max = ms_acc_max.max(ma * na * 4);
                    if p.k > 16 {
                        ms_dbuf = true;
                    }
                }
            }
            if ms_acc_max > 0 {
                regs.push(PtxRegDecl::named(
                    PtxType::U32,
                    &["%r_ms_w", "%r_ms_ln", "%r_ms_wm", "%r_ms_wn", "%r_ms_addr"],
                ));
                regs.push(PtxRegDecl::bank(PtxType::B32, "%r_msa0_", ms_a_max));
                regs.push(PtxRegDecl::bank(PtxType::B32, "%r_msb0_", ms_b_max));
                if ms_dbuf {
                    regs.push(PtxRegDecl::bank(PtxType::B32, "%r_msa1_", ms_a_max));
                    regs.push(PtxRegDecl::bank(PtxType::B32, "%r_msb1_", ms_b_max));
                }
                regs.push(PtxRegDecl::bank(PtxType::F32, "%f_ms_", ms_acc_max));
            }
            if self.uses_tcgen {
                regs.push(PtxRegDecl::named(PtxType::U32, &["%r_tcbar", "%r_tcpar"]));
                regs.push(PtxRegDecl::named(PtxType::B32, &["%r_tcd", "%r_idesc"]));
                regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_mma", "%p_acc", "%p_tcwait"]));
            }
            if self.uses_ts_tmem {
                regs.push(PtxRegDecl::named(PtxType::B32, &["%r_tca"]));
            }
            if self.uses_cta_group_2 {
                regs.push(PtxRegDecl::named(
                    PtxType::U32,
                    &["%r_crank", "%r_cpeer", "%r_clrank", "%r_cmask"],
                ));
                regs.push(PtxRegDecl::named(PtxType::U16, &["%rh_mcast"]));
                regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_leader"]));
            }
            if self.uses_partial_pair_sync {
                regs.push(PtxRegDecl::named(PtxType::U32, &["%r_tcpeer", "%r_tcpeer_p"]));
                regs.push(PtxRegDecl::named(PtxType::U64, &["%rd_tcpeer"]));
            }
        }
        if self.max_tmem_drain_regs > 1 {
            regs.push(PtxRegDecl::bank(PtxType::F32, "%f_tld", self.max_tmem_drain_regs));
        }
        if self.uses_tcgen || self.max_tmem_drain_regs > 0 || !self.rbs_smem_stage_bytes.is_empty() {
            regs.push(PtxRegDecl::named(PtxType::U32, &["%r_tcidx"]));
        }
    }

    pub(super) fn init_tcgen(&self, body: &mut Vec<Line>, cell: u32, defer_cluster_sync: bool) {
        if !self.uses_tcgen {
            return;
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_tcbar", [vreg_op("%r_smem"), imm(cell as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_tcpar", [imm(0)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_r0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_tcwait", [vreg_op("%r_tid"), imm(self.tcgen_issuer_tid as u64)]));
        if self.uses_cta_group_2 {
            body.emit(Line::scalar(Alu::MovU32, "%r_crank", [ins::Operand::Special(ins::SpecialReg::ClusterCtaRank)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_cpeer", [vreg_op("%r_crank"), imm(1)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_clrank", [vreg_op("%r_crank"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFE))]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_leader", [vreg_op("%r_cpeer"), imm(0)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_cmask", [imm(3)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_cmask", [vreg_op("%r_cmask"), vreg_op("%r_clrank")]));
            body.emit(Line::scalar(Alu::CvtU16U32, "%rh_mcast", [vreg_op("%r_cmask")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_mma", [vreg_op("%p_tcwait"), vreg_op("%p_leader")]));
            emit_mbar_init(body, "%r_tcbar", 1, Some(("%p_r0", false)));
            if self.uses_partial_pair_sync {
                body.emit(Line::scalar(Alu::AddU32, "%r_tcpeer", [vreg_op("%r_tcbar"), imm(8)]));
                body.emit(Line::scalar(Alu::MovU32, "%r_tcpeer_p", [imm(0)]));
                emit_mbar_init(body, "%r_tcpeer", 2, Some(("%p_r0", false)));
            }
            if !defer_cluster_sync {
                emit_fence_mbarrier_init_cluster(body);
                crate::codegen::inst::EmitPtx::emit(body, crate::codegen::inst::PtxStmt::instruction(crate::codegen::inst::PtxInst::ProxyFence { cluster: false }));
                emit_cluster_barrier(body);
            }
        } else {
            body.emit(Line::scalar(Alu::MovPred, "%p_mma", [vreg_op("%p_tcwait")]));
            emit_mbar_init(body, "%r_tcbar", 1, Some(("%p_r0", false)));
            crate::codegen::inst::EmitPtx::emit(body, crate::codegen::inst::PtxStmt::instruction(crate::codegen::inst::PtxInst::ProxyFence { cluster: false }));
        }
    }
}

/// Role-scoped peer-ready handshake for partial-role `cta_group == 2` paired MMA: both CTAs'
/// active role fence generic SMEM/STTM writes to async/tcgen proxies, synchronize locally, and
/// arrive on the pair leader's `%r_tcpeer` mbarrier (count 2) so rank 0 never issues paired MMA
/// before rank 1 finishes its SMEM/STTM operand staging.
fn emit_partial_pair_ready_sync(
    body: &mut Vec<Line>,
    ctx: RoleCtx,
    tag: &str,
) -> Result<(), ScheduleLowerError> {
    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
    emit_tmem_role_sync(body, 2, ctx)?;
    let l_peer = format!("L_PREADY_PEER_{tag}");
    let l_wait = format!("L_PREADY_WAIT_{tag}");
    let l_done = format!("L_PREADY_DONE_{tag}");
    body.emit(Line::guarded("%p_tcwait", true, Typed::Bra { target: l_done.to_string() }));
    body.emit(Line::guarded("%p_leader", true, Typed::Bra { target: l_peer.to_string() }));
    emit_mbar_arrive(body, "%r_tcpeer", Scope::Cta, None, None)
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
    emit_mbar_try_wait_spin(body, &l_wait, "%p_done", "%r_tcpeer", "%r_tcpeer_p", Scope::Cluster)
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
    body.emit(Line::scalar(Alu::XorB32, "%r_tcpeer_p", [vreg_op("%r_tcpeer_p"), imm(1)]));
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
    body.emit(Line::instruction(Typed::Bra { target: l_done.to_string() }));
    body.emit(Line::Label(l_peer.to_string()));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tcpeer", [vreg_op("%r_tcpeer")]));
    body.emit(Line::instruction(Typed::MapaCluster { dst: "%rd_tcpeer".into(), addr: vreg_op("%rd_tcpeer"), cta: vreg_op("%r_clrank"), bits64: true }));
    emit_mbar_arrive(body, "%rd_tcpeer", Scope::Cluster, None, None)
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
    body.emit(Line::Label(l_done.to_string()));
    Ok(())
}

/// Role-scoped TMEM synchronization barrier: uses named `emit_role_sync` (warp sync for 32t
/// sub-roles, counted `barrier.sync` for 128t WGs) inside ANY partial role — avoiding CTA-wide
/// `bar.sync 0` or cluster-wide barriers inside a detached 32t MMA issuer or 128t consumer WG.
pub(super) fn emit_tmem_role_sync(
    body: &mut Vec<Line>,
    cta_group: u8,
    ctx: RoleCtx,
) -> Result<(), ScheduleLowerError> {
    if ctx.is_partial() {
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
        emit_role_sync(body, ctx)?;
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
    } else {
        emit_tmem_sync_barrier(body, cta_group);
    }
    Ok(())
}

/// Callback emitting one 16-byte vectorized `st.{global,shared}.v4.f32` store for 4 FP32 columns.
pub(super) type StoreQuadFn<'a> =
    &'a dyn Fn(&mut Vec<Line>, [&str; 4], u32) -> Result<(), ScheduleLowerError>;

/// Callback emitting one 16-byte vectorized `st.global.v4.b32` store for 8 16-bit columns.
pub(super) type StoreOctFn<'a> =
    &'a dyn Fn(&mut Vec<Line>, [&str; 8], u32) -> Result<(), ScheduleLowerError>;

/// Single owner for paired Layout B (`cta_group == 2, rows == 64`) and Layout F
/// (`cta_group == 1, rows == 64`) TMEM drain geometry: returns `(drain_cols, layout_b_half1_delta, layout_f)`.
const fn paired_tmem_drain_geometry(
    cta_group: u8,
    rows: u32,
    n_cols: u32,
) -> (u32, Option<u32>, bool) {
    if cta_group == 2 && rows == 64 {
        (n_cols / 2, Some(n_cols / 2), false)
    } else if cta_group == 1 && rows == 64 {
        (n_cols, None, true)
    } else {
        (n_cols, None, false)
    }
}

fn emit_tmem_drain_base(body: &mut Vec<Line>, tmem_turn_reg: Option<&str>, tmem_start: u32) {
    body.emit(Line::scalar(Alu::ShrU32, "%r_row", [vreg_op("%r_i"), imm(5)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_row"), imm(21)]));
    body.emit(Line::scalar(Alu::OrB32, "%r_off", [vreg_op("%r_off"), vreg_op("%r_tmem")]));
    if let Some(tr) = tmem_turn_reg {
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), vreg_op(tr)]));
    }
    if tmem_start != 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), imm(tmem_start as u64)]));
    }
}

fn emit_tmem_drain_row(body: &mut Vec<Line>, layout_f: bool, is_layout_b: bool) {
    if layout_f {
        // Layout F (`cta_group == 1, M == 64`): warps 0..3 lanes 0..15 hold rows `warp*16 + lane`.
        body.emit(Line::scalar(Alu::ShrU32, "%r_row", [vreg_op("%r_i"), imm(5)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_row", [vreg_op("%r_row"), imm(4)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_i"), imm(15)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_tmp")]));
    } else if is_layout_b {
        body.emit(Line::scalar(Alu::AndB32, "%r_row", [vreg_op("%r_i"), imm(63)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_row", [vreg_op("%r_i")]));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tmem_drain_vec(
    body: &mut Vec<Line>,
    tag: &str,
    cta_group: u8,
    ctx: RoleCtx,
    col_base: u32,
    n_cols: u32,
    tmem_col_offset: u32,
    tmem_turn_reg: Option<&str>,
    layout_b_half1_delta: Option<u32>,
    layout_f: bool,
    slice: Option<&TmemSlice>,
    release_before_store: bool,
    rbs_smem_off: Option<u32>,
    rbs_segments: Option<&[(u32, u32, u32)]>,
    store_scalar: impl Fn(&mut Vec<Line>, &str, u32) -> Result<(), ScheduleLowerError>,
    store_quad: Option<StoreQuadFn<'_>>,
    store_oct: Option<StoreOctFn<'_>>,
) -> Result<Option<usize>, ScheduleLowerError> {
    emit_role_local_tid(body, ctx.span, "%r_i");

    if release_before_store && n_cols > 128 {
        let stage_off = rbs_smem_off.ok_or_else(|| {
            ScheduleLowerError::UnsupportedFeature(format!(
                "ReleaseBeforeStore for {n_cols} columns requires SMEM staging buffer"
            ))
        })?;
        // Phase 1: Drain TMEM into dedicated SMEM staging buffer before releasing TMEM.
        if let Some(s) = slice
            && !s.gaps.is_empty()
        {
            s.emit_base(body, ctx.span);
            body.emit(Line::scalar(Alu::MovU32, "%r_col", [imm(0)]));
            body.emit(Line::Label(format!("L_TDR1_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_col"), imm(n_cols as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_TDR1E_{tag}") }));
            s.emit_address(body);
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &["%f_acc"], "%r_idx");
            emit_tcgen05_wait_ld(body);
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(n_cols as u64), vreg_op("%r_col")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_saddr", [vreg_op("%r_saddr"), imm(2)]));
            if stage_off != 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(stage_off as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_smem")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_acc")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_TDR1_{tag}") }));
            body.emit(Line::Label(format!("L_TDR1E_{tag}")));
        } else {
            let tmem_start = slice.map_or(tmem_col_offset, |s| s.start + tmem_col_offset);
            emit_tmem_drain_base(body, tmem_turn_reg, tmem_start);
            let chunk = tmem_drain_chunk(n_cols, 64);
            let reg_names: Vec<String> = (0..chunk)
                .map(|j| if chunk == 1 { "%f_acc".into() } else { format!("%f_tld{j}") })
                .collect();
            let refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
            body.emit(Line::scalar(Alu::MovU32, "%r_tcidx", [imm(0)]));
            body.emit(Line::Label(format!("L_TDR1_{tag}")));
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), vreg_op("%r_tcidx")]));
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_idx");
            emit_tcgen05_wait_ld(body);
            let mut j = 0u32;
            while j < chunk {
                if j == 0 {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(n_cols as u64), vreg_op("%r_tcidx")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_tcidx"), imm(j as u64)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(n_cols as u64), vreg_op("%r_col")]));
                }
                body.emit(Line::scalar(Alu::ShlB32, "%r_saddr", [vreg_op("%r_saddr"), imm(2)]));
                if stage_off != 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(stage_off as u64)]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_smem")]));
                if j + 4 <= chunk && n_cols.is_multiple_of(4) {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(refs[j as usize]), vreg_op(refs[(j + 1) as usize]), vreg_op(refs[(j + 2) as usize]), vreg_op(refs[(j + 3) as usize])], addr: ins::Addr::from("%r_saddr") }));
                    j += 4;
                } else {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(refs[j as usize])], addr: ins::Addr::from("%r_saddr") }));
                    j += 1;
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_tcidx", [vreg_op("%r_tcidx"), imm(chunk as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_tcidx"), imm(n_cols as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_TDR1_{tag}") }));
        }
        // Phase 2: Release TMEM strictly BEFORE any destination store.
        emit_tmem_role_sync(body, cta_group, ctx)?;
        // Phase 3: Drain staged SMEM into destination using shared Layout F / Layout B / split-B geometry.
        emit_tmem_drain_row(body, layout_f, layout_b_half1_delta.is_some());
        let skip_lf = layout_f.then(|| format!("L_TDR2_LF_{tag}"));
        if let Some(ref lbl) = skip_lf {
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_i"), imm(31)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tmp"), imm(16)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: lbl.to_string() }));
        }
        let default_seg = [(0u32, col_base, n_cols)];
        let drain_segs = rbs_segments.unwrap_or(&default_seg);
        for (si, &(src_col_off, dst_col_base, seg_w)) in drain_segs.iter().enumerate() {
            let seg_lbl = if drain_segs.len() == 1 {
                format!("L_TDR2_{tag}")
            } else {
                format!("L_TDR2_{tag}_S{si}")
            };
            body.emit(Line::scalar(Alu::MovU32, "%r_tcidx", [imm(0)]));
            body.emit(Line::Label(seg_lbl.to_string()));
            if src_col_off == 0 {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(n_cols as u64), vreg_op("%r_tcidx")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_tcidx"), imm(src_col_off as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(n_cols as u64), vreg_op("%r_col")]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_saddr", [vreg_op("%r_saddr"), imm(2)]));
            if stage_off != 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(stage_off as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_smem")]));
            let emit_rbs_col = |body: &mut Vec<Line>| emit_tmem_tcidx_col(body, layout_b_half1_delta, dst_col_base);
            if let Some(quad_fn) = store_quad
                && seg_w.is_multiple_of(4)
                && n_cols.is_multiple_of(4)
                && src_col_off.is_multiple_of(4)
            {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tld0".into(), "%f_tld1".into(), "%f_tld2".into(), "%f_tld3".into()], addr: ins::Addr::from("%r_saddr") }));
                emit_rbs_col(body);
                quad_fn(body, ["%f_tld0", "%f_tld1", "%f_tld2", "%f_tld3"], 0)?;
                body.emit(Line::scalar(Alu::AddU32, "%r_tcidx", [vreg_op("%r_tcidx"), imm(4)]));
            } else {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_acc".into()], addr: ins::Addr::from("%r_saddr") }));
                emit_rbs_col(body);
                store_scalar(body, "%f_acc", 0)?;
                body.emit(Line::scalar(Alu::AddU32, "%r_tcidx", [vreg_op("%r_tcidx"), imm(1)]));
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_tcidx"), imm(seg_w as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: seg_lbl.to_string() }));
        }
        if let Some(lbl) = skip_lf {
            body.emit(Line::Label(lbl.to_string()));
        }
        return Ok(None);
    }

    let emit_col_reg = |body: &mut Vec<Line>, c: u32| {
        if let Some(delta) = layout_b_half1_delta {
            body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_i"), imm(6)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_tmp"), imm(delta as u64), imm((col_base + c) as u64)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_col", [imm((col_base + c) as u64)]));
        }
    };
    let emit_drain_tld_regs = |body: &mut Vec<Line>| -> Result<(), ScheduleLowerError> {
        let mut c = 0u32;
        if let Some(oct_fn) = store_oct {
            while c + 8 <= n_cols {
                emit_col_reg(body, c);
                let regs: [String; 8] = std::array::from_fn(|k| format!("%f_tld{}", c + k as u32));
                let refs: [&str; 8] = std::array::from_fn(|k| regs[k].as_str());
                oct_fn(body, refs, 0)?;
                c += 8;
            }
        }
        if let Some(quad_fn) = store_quad {
            while c + 4 <= n_cols {
                emit_col_reg(body, c);
                let r0 = format!("%f_tld{c}");
                let r1 = format!("%f_tld{}", c + 1);
                let r2 = format!("%f_tld{}", c + 2);
                let r3 = format!("%f_tld{}", c + 3);
                quad_fn(body, [&r0, &r1, &r2, &r3], 0)?;
                c += 4;
            }
        }
        while c < n_cols {
            emit_col_reg(body, c);
            let reg = if n_cols == 1 { "%f_acc".to_owned() } else { format!("%f_tld{c}") };
            store_scalar(body, &reg, 0)?;
            c += 1;
        }
        Ok(())
    };

    if let Some(s) = slice.filter(|s| !s.gaps.is_empty()) {
        s.emit_base(body, ctx.span);
        if release_before_store {
            // Load ALL fragmented columns into registers FIRST, release TMEM, THEN store.
            for c in 0..n_cols {
                body.emit(Line::scalar(Alu::MovU32, "%r_col", [imm(c as u64)]));
                s.emit_address(body);
                let reg = if n_cols == 1 { "%f_acc".into() } else { format!("%f_tld{c}") };
                emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &[reg.as_str()], "%r_idx");
            }
            emit_tcgen05_wait_ld(body);
            emit_tmem_role_sync(body, cta_group, ctx)?;
            body.emit(Line::scalar(Alu::MovU32, "%r_row", [vreg_op("%r_i")]));
            emit_drain_tld_regs(body)?;
            return Ok(None);
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_col", [imm(0)]));
        body.emit(Line::Label(format!("L_TD_{tag}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_col"), imm(n_cols as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_TDE_{tag}") }));
        s.emit_address(body);
        emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &["%f_acc"], "%r_idx");
        emit_tcgen05_wait_ld(body);
        store_scalar(body, "%f_acc", 0)?;
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_TD_{tag}") }));
        body.emit(Line::Label(format!("L_TDE_{tag}")));
        return Ok(None);
    }

    let tmem_start = slice.map_or(tmem_col_offset, |s| s.start + tmem_col_offset);
    emit_tmem_drain_base(body, tmem_turn_reg, tmem_start);
    emit_tmem_drain_row(body, layout_f, layout_b_half1_delta.is_some());

    if release_before_store && n_cols <= 128 {
        let chunks = release_before_store_chunks(n_cols);
        for &(off, width) in &chunks {
            if off == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_idx", [vreg_op("%r_off")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), imm(off as u64)]));
            }
            let reg_names: Vec<String> = (off..off + width)
                .map(|r| if n_cols == 1 { "%f_acc".into() } else { format!("%f_tld{r}") })
                .collect();
            let refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_idx");
        }
        emit_tcgen05_wait_ld(body);
        emit_tmem_role_sync(body, cta_group, ctx)?;
        let skip_lf = layout_f.then(|| format!("L_TD_LF_RBS_{tag}"));
        if let Some(ref lbl) = skip_lf {
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_i"), imm(31)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tmp"), imm(16)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: lbl.to_string() }));
        }
        emit_drain_tld_regs(body)?;
        if let Some(lbl) = skip_lf {
            body.emit(Line::Label(lbl.to_string()));
        }
        return Ok(None);
    }

    let mut last_wait_pos: Option<usize> = None;
    let chunk = tmem_drain_chunk(n_cols, if release_before_store { 64 } else { NON_RBS_TMEM_DRAIN_CHUNK });
    if chunk == 1 {
        body.emit(Line::scalar(Alu::MovU32, "%r_tcidx", [imm(0)]));
        if n_cols > 1 {
            body.emit(Line::Label(format!("L_TD_{tag}")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), vreg_op("%r_tcidx")]));
        emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &["%f_acc"], "%r_idx");
        emit_tcgen05_wait_ld(body);
        if n_cols == 1 && !release_before_store {
            last_wait_pos = Some(body.len());
        }
        emit_tmem_tcidx_col(body, layout_b_half1_delta, col_base);
        let skip_lf = layout_f.then(|| format!("L_TD_LF_C1_{tag}"));
        if let Some(ref lbl) = skip_lf {
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_i"), imm(31)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tmp"), imm(16)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: lbl.to_string() }));
        }
        store_scalar(body, "%f_acc", 0)?;
        if let Some(lbl) = skip_lf {
            body.emit(Line::Label(lbl.to_string()));
        }
        if n_cols > 1 {
            body.emit(Line::scalar(Alu::AddU32, "%r_tcidx", [vreg_op("%r_tcidx"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_tcidx"), imm(n_cols as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_TD_{tag}") }));
        }
    } else {
        let reg_names: Vec<String> = (0..chunk).map(|j| format!("%f_tld{j}")).collect();
        let refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
        let emit_stores_for = |body: &mut Vec<Line>, static_base: Option<u32>| -> Result<(), ScheduleLowerError> {
            let skip_lf = layout_f.then(|| format!("L_TD_LF_{tag}_{}", body.len()));
            if let Some(ref lbl) = skip_lf {
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_i"), imm(31)]));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tmp"), imm(16)]));
                body.emit(Line::guarded("%p_done", false, Typed::Bra { target: lbl.to_string() }));
            }
            let emit_col = |body: &mut Vec<Line>, off: u32| {
                if let Some(delta) = layout_b_half1_delta {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_i"), imm(6)]));
                    if let Some(sb) = static_base {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_tmp"), imm(delta as u64), imm((sb + off) as u64)]));
                    } else {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_tmp"), imm(delta as u64), vreg_op("%r_tcidx")]));
                        if off != 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), imm(off as u64)]));
                        }
                    }
                } else if let Some(sb) = static_base {
                    body.emit(Line::scalar(Alu::MovU32, "%r_col", [imm((sb + off) as u64)]));
                } else if off == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_col", [vreg_op("%r_tcidx")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_tcidx"), imm(off as u64)]));
                }
            };
            let mut j = 0u32;
            if let Some(oct_fn) = store_oct {
                while j + 8 <= chunk {
                    emit_col(body, col_base + j);
                    oct_fn(
                        body,
                        [
                            refs[j as usize],
                            refs[j as usize + 1],
                            refs[j as usize + 2],
                            refs[j as usize + 3],
                            refs[j as usize + 4],
                            refs[j as usize + 5],
                            refs[j as usize + 6],
                            refs[j as usize + 7],
                        ],
                        0,
                    )?;
                    j += 8;
                }
            }
            if let Some(quad_fn) = store_quad {
                while j + 4 <= chunk {
                    emit_col(body, col_base + j);
                    quad_fn(
                        body,
                        [refs[j as usize], refs[j as usize + 1], refs[j as usize + 2], refs[j as usize + 3]],
                        0,
                    )?;
                    j += 4;
                }
            }
            while j < chunk {
                emit_col(body, col_base + j);
                store_scalar(body, refs[j as usize], 0)?;
                j += 1;
            }
            if let Some(lbl) = skip_lf {
                body.emit(Line::Label(lbl.to_string()));
            }
            Ok(())
        };
        let loop_end = n_cols - chunk;
        if loop_end > chunk {
            body.emit(Line::scalar(Alu::MovU32, "%r_tcidx", [imm(0)]));
            body.emit(Line::Label(format!("L_TD_{tag}")));
            body.emit(Line::instruction(Typed::NoUnroll));
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), vreg_op("%r_tcidx")]));
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_idx");
            emit_tcgen05_wait_ld(body);
            emit_stores_for(body, None)?;
            body.emit(Line::scalar(Alu::AddU32, "%r_tcidx", [vreg_op("%r_tcidx"), imm(chunk as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_tcidx"), imm(loop_end as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_TD_{tag}") }));
        } else if loop_end == chunk {
            body.emit(Line::scalar(Alu::MovU32, "%r_idx", [vreg_op("%r_off")]));
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_idx");
            emit_tcgen05_wait_ld(body);
            emit_stores_for(body, Some(0))?;
        }
        // Peel the final chunk straight-line outside the loop so callers can splice TMEM release /
        // dealloc immediately after the final `tcgen05.wait::ld` and before the final stores
        // (`OverlapRule::ReleaseBeforeStore`), with zero extra SMEM staging.
        if loop_end == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_idx", [vreg_op("%r_off")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), imm(loop_end as u64)]));
        }
        emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &refs, "%r_idx");
        emit_tcgen05_wait_ld(body);
        if !release_before_store {
            last_wait_pos = Some(body.len());
        }
        emit_stores_for(body, Some(loop_end))?;
    }
    if release_before_store {
        emit_tmem_role_sync(body, cta_group, ctx)?;
    }
    Ok(last_wait_pos)
}

pub(super) struct TmemDrainSegmentsSpec<'a> {
    pub(super) tag: &'a str,
    pub(super) cta_group: u8,
    pub(super) ctx: RoleCtx,
    pub(super) n_cols: u32,
    pub(super) tmem_turn_reg: Option<&'a str>,
    pub(super) layout_b_delta: Option<u32>,
    pub(super) layout_f: bool,
    pub(super) slice: &'a TmemSlice,
    pub(super) segments: &'a [(u32, u32, u32)],
    pub(super) release_before_store: bool,
    pub(super) rbs_smem_off: Option<u32>,
}

impl<'a> TmemDrainSegmentsSpec<'a> {
    pub(super) fn new(
        tag: &'a str,
        (cta_group, n_cols): (u8, u32),
        ctx: RoleCtx,
        tmem_turn_reg: Option<&'a str>,
        (layout_b_delta, layout_f): (Option<u32>, bool),
        slice: &'a TmemSlice,
        segments: &'a [(u32, u32, u32)],
    ) -> Self {
        Self {
            tag,
            cta_group,
            ctx,
            n_cols,
            tmem_turn_reg,
            layout_b_delta,
            layout_f,
            slice,
            segments,
            release_before_store: false,
            rbs_smem_off: None,
        }
    }

    pub(super) fn with_rbs(mut self, release_before_store: bool, rbs_smem_off: Option<u32>) -> Self {
        self.release_before_store = release_before_store;
        self.rbs_smem_off = rbs_smem_off;
        self
    }
}

/// Emits a full TMEM drain across precomputed `(tmem_col_offset, out_col_base, seg_width)`
/// segments (shared by Copy and Hook drains, handling paired wide RBS and split-B reordering).
pub(super) fn emit_tmem_drain_segments(
    body: &mut Vec<Line>,
    spec: TmemDrainSegmentsSpec<'_>,
    store_scalar: impl Fn(&mut Vec<Line>, &str, u32) -> Result<(), ScheduleLowerError>,
    store_quad: Option<StoreQuadFn<'_>>,
    store_oct: Option<StoreOctFn<'_>>,
) -> Result<Option<usize>, ScheduleLowerError> {
    if spec.segments.len() > 1 && spec.release_before_store {
        return emit_tmem_drain_vec(
            body,
            spec.tag,
            spec.cta_group,
            spec.ctx,
            0,
            spec.n_cols,
            0,
            spec.tmem_turn_reg,
            None,
            false,
            Some(spec.slice),
            true,
            spec.rbs_smem_off,
            Some(spec.segments),
            store_scalar,
            store_quad,
            store_oct,
        );
    }
    let mut drain_wait = None;
    let multi_seg = spec.segments.len() > 1;
    for (si, &(tmem_off, out_col, seg_w)) in spec.segments.iter().enumerate() {
        let seg_tag = if multi_seg {
            format!("{}_S{si}", spec.tag)
        } else {
            spec.tag.to_owned()
        };
        drain_wait = emit_tmem_drain_vec(
            body,
            &seg_tag,
            spec.cta_group,
            spec.ctx,
            out_col,
            seg_w,
            tmem_off,
            spec.tmem_turn_reg,
            spec.layout_b_delta,
            spec.layout_f,
            Some(spec.slice),
            spec.release_before_store,
            spec.release_before_store.then_some(spec.rbs_smem_off).flatten(),
            None,
            &store_scalar,
            store_quad,
            store_oct,
        )?;
    }
    Ok(drain_wait)
}

/// Emits an explicit Blackwell `tcgen05.commit` onto `%r_bar` on the same elected MMA issuer lane
/// (`%p_mma`), supporting local (`cta_group=1`), paired 2-CTA (`cta_group=2` -> `%rh_mcast`), or
/// explicit cluster multicast bitmask (`multicast_mask != 0`).
fn emit_tmem_tcidx_col(body: &mut Vec<Line>, layout_b_half1_delta: Option<u32>, col_base: u32) {
    if let Some(delta) = layout_b_half1_delta {
        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_i"), imm(6)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_tmp"), imm(delta as u64), vreg_op("%r_tcidx")]));
        if col_base != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), imm(col_base as u64)]));
        }
    } else if col_base == 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_col", [vreg_op("%r_tcidx")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_tcidx"), imm(col_base as u64)]));
    }
}

pub(super) fn emit_tcgen_commit_bar(
    body: &mut Vec<Line>,
    cta_group: u8,
    tag: &str,
    multicast_mask: u16,
) {
    let done = format!("L_TCCOM_{tag}");
    body.emit(Line::guarded("%p_mma", true, Typed::Bra { target: done.to_string() }));
    if multicast_mask != 0 {
        body.emit(Line::scalar(Alu::MovU16, "%rh_tmamc", [imm(multicast_mask as u64)]));
        emit_tcgen05_commit(body, cta_group, None, "%r_bar", Some("%rh_tmamc"));
    } else {
        let mcast = (cta_group == 2).then_some("%rh_mcast");
        emit_tcgen05_commit(body, cta_group, None, "%r_bar", mcast);
    }
    body.emit(Line::Label(done.to_string()));
}

/// Emits an asynchronous Blackwell `tcgen05.commit` directly onto `%r_bar` (for example a ring's
/// `empty_barrier`), plus a peer-cluster arrival onto `issuer`'s `empty_barrier` when the ring
/// carries multicast TMA loads (`mcast_issuer == Some(issuer)`), so pipelined K-loops release
/// SMEM stages across all cluster recipients without stalling on `mbarrier.try_wait`.
pub(super) fn emit_tcgen_empty_commit(
    body: &mut Vec<Line>,
    cta_group: u8,
    tag: &str,
    mcast_issuer: Option<u32>,
    fixed_mcast_mask: Option<u16>,
) {
    let done = format!("L_TCEMPTY_{tag}");
    body.emit(Line::guarded("%p_mma", true, Typed::Bra { target: done.to_string() }));
    if let Some(mask) = fixed_mcast_mask {
        body.emit(Line::scalar(Alu::MovU16, "%rh_tmamc", [imm(mask as u64)]));
        emit_tcgen05_commit(body, cta_group, None, "%r_bar", Some("%rh_tmamc"));
    } else if let Some(issuer) = mcast_issuer {
        // Single multicast `tcgen05.commit` with `(1 << rank) | (1 << issuer)` credits both this
        // CTA's local `empty_barrier` and the multicast issuer's `empty_barrier` in one instruction
        // (on `rank == issuer`, the mask reduces to `1 << issuer`, crediting once).
        let issuer_bit = 1u32 << issuer;
        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [ins::Operand::Special(ins::SpecialReg::ClusterCtaRank)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [imm(1), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), imm(issuer_bit as u64)]));
        body.emit(Line::scalar(Alu::CvtU16U32, "%rh_tmamc", [vreg_op("%r_tmp")]));
        emit_tcgen05_commit(body, cta_group, None, "%r_bar", Some("%rh_tmamc"));
    } else {
        let mcast = (cta_group == 2).then_some("%rh_mcast");
        emit_tcgen05_commit(body, cta_group, None, "%r_bar", mcast);
    }
    body.emit(Line::Label(done.to_string()));
}

/// Flushes a deferred Blackwell `tcgen05` completion wait (optionally emitting one `tcgen05.commit`
/// onto `%r_tcbar` first, then `mbarrier.try_wait` + proxy fence + parity flip + TMEM barrier).
pub(super) fn emit_tcgen_wait_flush(
    body: &mut Vec<Line>,
    cta_group: u8,
    ctx: RoleCtx,
    tag: &str,
    commit_first: bool,
) -> Result<(), ScheduleLowerError> {
    if commit_first {
        let mcast = (cta_group == 2).then_some("%rh_mcast");
        let com_done = format!("L_MMA_COM_{tag}");
        body.emit(Line::guarded("%p_mma", true, Typed::Bra { target: com_done.to_string() }));
        emit_tcgen05_commit(body, cta_group, None, "%r_tcbar", mcast);
        body.emit(Line::Label(com_done.to_string()));
    }
    body.emit(Line::guarded("%p_tcwait", true, Typed::Bra { target: format!("L_MMA_WAIT_{tag}") }));
    let wait_scope = if cta_group == 2 { Scope::Cluster } else { Scope::Cta };
    emit_mbar_try_wait_spin(
        body,
        &format!("L_MMA_POLL_{tag}"),
        "%p_wait",
        "%r_tcbar",
        "%r_tcpar",
        wait_scope,
    )
    .map_err(ScheduleLowerError::Emit)?;
    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta).map_err(ScheduleLowerError::Emit)?;
    body.emit(Line::scalar(Alu::XorB32, "%r_tcpar", [vreg_op("%r_tcpar"), imm(1)]));
    body.emit(Line::Label(format!("L_MMA_WAIT_{tag}")));
    emit_tmem_role_sync(body, cta_group, ctx)?;
    Ok(())
}

/// Flushes deferred Hopper WGMMA group(s) down to `pending` remaining in flight (`0` = drain all).
/// Async-proxy-only TMA rings pass `proxy_fence = false` because `wgmma.wait_group` already
/// orders async-proxy SMEM reads before subsequent TMA refills.
pub(super) fn emit_wgmma_wait_flush(
    body: &mut Vec<Line>,
    pending: u32,
    proxy_fence: bool,
) -> Result<(), ScheduleLowerError> {
    emit_wgmma_wait(body, pending);
    if proxy_fence {
        emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta).map_err(ScheduleLowerError::Emit)?;
    }
    Ok(())
}

fn emit_wgmma_lane_coords(body: &mut Vec<Line>) {
    body.emit(Line::scalar(Alu::AndB32, "%r_wrow", [vreg_op("%r_i"), imm(127)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_wrow"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_wrow", [vreg_op("%r_wrow"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wrow", [vreg_op("%r_wrow"), imm(2)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_wrow", [vreg_op("%r_tmp"), imm(16), vreg_op("%r_wrow")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_wcol", [vreg_op("%r_i"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_wcol", [vreg_op("%r_wcol"), imm(1)]));
}

#[derive(Clone, Copy, Debug)]
struct WgmmaSlice {
    wg: Option<u32>,
    row: u32,
    col: u32,
    acc_off: u32,
}

fn emit_wgmma_wg_groups(
    body: &mut Vec<Line>,
    slices: &[WgmmaSlice],
    done_prefix: &str,
    mut emit_group: impl FnMut(&mut Vec<Line>, usize, &[WgmmaSlice]) -> Result<(), ScheduleLowerError>,
) -> Result<(), ScheduleLowerError> {
    let mut si = 0usize;
    while si < slices.len() {
        let guard_wg = slices[si].wg;
        let group_end = slices[si..]
            .iter()
            .position(|s| s.wg != guard_wg)
            .map_or(slices.len(), |off| si + off);
        if let Some(wg) = guard_wg {
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_wg"), imm(wg as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("{done_prefix}_{si}") }));
        }
        emit_group(body, si, &slices[si..group_end])?;
        if guard_wg.is_some() {
            body.emit(Line::Label(format!("{done_prefix}_{si}")));
        }
        si = group_end;
    }
    Ok(())
}

impl Product {
    /// Complete `(wg, row, col, acc_off)` geometry shared identically by Hopper WGMMA pre-zero,
    /// issue, wait, and drain across single-WG, cooperative 2-WG, `SubWg`, `n_split_across_groups`,
    /// multi-M-tile, and multi-N-atom configurations.
    fn wgmma_slices(&self, ctx: RoleCtx) -> Vec<WgmmaSlice> {
        let groups = ctx.span.threads / self.atom.threads();
        let keep_in_rv_bank = self.acc_reg_bank.is_some();
        let mut slices = Vec::new();
        if let Some(wg) = self.sub_wg {
            let wg = u32::from(wg);
            for mt in 0..self.m / self.atom.m {
                for col in (0..self.n).step_by(self.atom.n as usize) {
                    let acc_off = if keep_in_rv_bank { (mt * self.n + col) / 2 } else { 0 };
                    slices.push(WgmmaSlice { wg: Some(wg), row: mt * self.atom.m, col, acc_off });
                }
            }
        } else if self.n_split_across_groups {
            let n_per_wg = self.n / groups;
            for wg_g in 0..groups {
                for sub_col in (0..n_per_wg).step_by(self.atom.n as usize) {
                    let acc_off = if keep_in_rv_bank { sub_col / 2 } else { 0 };
                    slices.push(WgmmaSlice {
                        wg: Some(wg_g),
                        row: 0,
                        col: wg_g * n_per_wg + sub_col,
                        acc_off,
                    });
                }
            }
        } else {
            for tile in 0..self.m / self.atom.m {
                let wg = (groups > 1).then_some(tile % groups);
                let local_mt = tile / groups;
                for col in (0..self.n).step_by(self.atom.n as usize) {
                    let acc_off = if keep_in_rv_bank { (local_mt * self.n + col) / 2 } else { 0 };
                    slices.push(WgmmaSlice { wg, row: tile * self.atom.m, col, acc_off });
                }
            }
        }
        slices
    }

    fn wgmma_bank_regs(&self, ctx: RoleCtx) -> u32 {
        let groups = if self.sub_wg.is_some() { 1 } else { ctx.span.threads / self.atom.threads() };
        let eff_n = if self.n_split_across_groups { self.n / groups } else { self.n };
        let m_tiles_per_wg = if self.sub_wg.is_some() {
            self.m / self.atom.m
        } else if self.n_split_across_groups {
            1
        } else {
            (self.m / self.atom.m).div_ceil(groups)
        };
        m_tiles_per_wg * (eff_n / 2)
    }

    /// Zeroes Hopper WGMMA `%f_wg*` / `%f_rv*` or Ampere/Ada/SM120 `mma.sync` `%f_ms_*` accumulator
    /// registers once before a fused K-loop.
    pub(super) fn emit_pre_loop_zero(&self, body: &mut Vec<Line>, ctx: RoleCtx) {
        if matches!(self.atom.kind, MmaAtomKind::Wgmma) {
            let (bank, total_regs) = match self.acc_reg_bank {
                Some(ref rb) => (rb.clone(), self.wgmma_bank_regs(ctx)),
                None => (format!("%f_wg{}_", self.atom.n), wgmma_accum_regs(self.atom)),
            };
            for reg in 0..total_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("{bank}{reg}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        } else if let Some((wm, wn)) = self.ms_grid {
            let acc_regs = (self.m / (wm * 16)) * (self.n / (wn * 8)) * 4;
            for reg in 0..acc_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_ms_{reg}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        }
    }

    fn emit_mma_sync_warp_grid(body: &mut Vec<Line>, ctx: RoleCtx, wn: u32, warp_m: u32, warp_n: u32) {
        emit_role_local_tid(body, ctx.span, "%r_i");
        body.emit(Line::scalar(Alu::ShrU32, "%r_ms_w", [vreg_op("%r_i"), imm(5)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_ms_ln", [vreg_op("%r_i"), imm(31)]));
        if wn == 1 {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_wm", [vreg_op("%r_ms_w"), imm(warp_m as u64)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_ms_wn", [imm(0)]));
        } else if wn.is_power_of_two() {
            body.emit(Line::scalar(Alu::ShrU32, "%r_ms_wm", [vreg_op("%r_ms_w"), imm(wn.trailing_zeros() as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_ms_wn", [vreg_op("%r_ms_w"), imm((wn - 1) as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_wm", [vreg_op("%r_ms_wm"), imm(warp_m as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_wn", [vreg_op("%r_ms_wn"), imm(warp_n as u64)]));
        } else {
            body.emit(Line::scalar(Alu::DivU32, "%r_ms_wm", [vreg_op("%r_ms_w"), imm(wn as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_ms_wn", [vreg_op("%r_ms_w"), imm(wn as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_wm", [vreg_op("%r_ms_wm"), imm(warp_m as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_wn", [vreg_op("%r_ms_wn"), imm(warp_n as u64)]));
        }
    }

    fn shared_left(&self) -> Result<Matrix, ScheduleLowerError> {
        self.a_smem.ok_or_else(|| ScheduleLowerError::Emit("missing shared left operand".into()))
    }

    fn emit_mma_sync_drain(
        &self,
        body: &mut Vec<Line>,
        ctx: RoleCtx,
        store: impl Fn(&mut Vec<Line>, &str, Option<&str>) -> Result<(), ScheduleLowerError>,
    ) -> Result<(), ScheduleLowerError> {
        let (wm, wn) = self.ms_grid.ok_or_else(|| ScheduleLowerError::Emit("missing warp grid".into()))?;
        let m_atoms = self.m / (wm * 16);
        let n_atoms = self.n / (wn * 8);
        let warp_m = m_atoms * 16;
        let warp_n = n_atoms * 8;
        Self::emit_mma_sync_warp_grid(body, ctx, wn, warp_m, warp_n);
        // Accumulator lane mapping for `mma.sync.m16n8`: grp = ln >> 2, c2 = (ln & 3) << 1.
        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ms_wm", [vreg_op("%r_ms_wm"), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(3)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ms_wn", [vreg_op("%r_ms_wn"), vreg_op("%r_tmp")]));
        for mi in 0..m_atoms {
            for ni in 0..n_atoms {
                let base = (mi * n_atoms + ni) * 4;
                for (di, (dr, dc)) in [(0u32, 0u32), (0, 1), (8, 0), (8, 1)].into_iter().enumerate() {
                    let r_off = mi * 16 + dr;
                    let c_off = ni * 8 + dc;
                    if r_off == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_row", [vreg_op("%r_ms_wm")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_ms_wm"), imm(r_off as u64)]));
                    }
                    if c_off == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_col", [vreg_op("%r_ms_wn")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_ms_wn"), imm(c_off as u64)]));
                    }
                    store(body, &format!("%f_ms_{}", base + di as u32), None)?;
                }
            }
        }
        Ok(())
    }

    /// Emits post-loop drain for a fused in-place K-loop (`FusedKLoop`) once after `LoopEnd`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_fused_drain(
        &self,
        body: &mut Vec<Line>,
        op_idx: usize,
        ctx: RoleCtx,
        release_before_store: bool,
        rbs_smem_off: Option<u32>,
        store: impl Fn(&mut Vec<Line>, &str, Option<&str>) -> Result<(), ScheduleLowerError>,
        store_quad: Option<StoreQuadFn<'_>>,
        store_wgmma_row_pairs: Option<StoreWgmmaRowPairsFn<'_>>,
    ) -> Result<Option<usize>, ScheduleLowerError> {
        if matches!(self.atom.kind, MmaAtomKind::Tcgen05 { .. }) {
            let (drain_w, layout_b_delta, layout_f) =
                paired_tmem_drain_geometry(self.cta_group, self.m, self.n);
            let wait_pos = emit_tmem_drain_vec(
                body,
                &format!("FUSED_{op_idx}"),
                self.cta_group,
                ctx,
                0,
                drain_w,
                0,
                None,
                layout_b_delta,
                layout_f,
                None,
                release_before_store,
                rbs_smem_off,
                None,
                |b, reg, _| store(b, reg, None),
                store_quad,
                None,
            )?;
            if !release_before_store {
                emit_tmem_role_sync(body, self.cta_group, ctx)?;
            }
            Ok(wait_pos)
        } else if matches!(self.atom.kind, MmaAtomKind::MmaSync) {
            self.emit_mma_sync_drain(body, ctx, store)?;
            Ok(None)
        } else {
            let n = self.atom.n;
            let bank = self.acc_reg_bank.clone().unwrap_or_else(|| format!("%f_wg{n}_"));
            emit_role_local_tid(body, ctx.span, "%r_i");
            body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_i"), imm(7)]));
            emit_wgmma_lane_coords(body);
            let slices = self.wgmma_slices(ctx);
            emit_wgmma_wg_groups(body, &slices, &format!("L_WGF_DONE_{op_idx}"), |body, _, grp| {
                for s in grp {
                    if let Some(row_pairs_fn) = store_wgmma_row_pairs {
                        let n_groups = wgmma_accum_regs(self.atom) / 4;
                        for half in 0..2u32 {
                            let pairs: Vec<(String, String)> = (0..n_groups)
                                .map(|g| {
                                    (
                                        format!("{bank}{}", s.acc_off + 4 * g + half * 2),
                                        format!("{bank}{}", s.acc_off + 4 * g + half * 2 + 1),
                                    )
                                })
                                .collect();
                            row_pairs_fn(body, s.row + half * 8, s.col, &pairs)?;
                        }
                    } else {
                        for reg in 0..wgmma_accum_regs(self.atom) {
                            let r = s.row + 8 * (reg / 2 % 2);
                            let c = s.col + reg % 2 + 8 * (reg / 4);
                            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_wrow"), imm(r as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_wcol"), imm(c as u64)]));
                            store(body, &format!("{bank}{}", s.acc_off + reg), None)?;
                        }
                    }
                }
                Ok(())
            })?;
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit(
        &self,
        body: &mut Vec<Line>,
        op_idx: usize,
        ctx: RoleCtx,
        (a_base, b_base): (u32, u32),
        (smem_base_reg, a_extra_reg): (&str, Option<&str>),
        (am, bm): (bool, bool),
        in_fused_loop: bool,
        final_iter_drain: Option<(usize, u64)>,
        tmem_turn_reg: Option<&str>,
        store: impl Fn(&mut Vec<Line>, &str, Option<&str>) -> Result<(), ScheduleLowerError>,
        store_quad: Option<StoreQuadFn<'_>>,
    ) -> Result<(), ScheduleLowerError> {
        let tc = matches!(self.atom.kind, MmaAtomKind::Tcgen05 { .. });
        let b_desc = self.b.descriptor(bm, tc);
        let a_desc = self.a_smem.map_or(0, |a| a.descriptor(am, tc));
        let b_col_div = u32::from(self.cta_group);

        if matches!(self.atom.kind, MmaAtomKind::MmaSync) {
            let (wm, wn) = self.ms_grid.ok_or_else(|| ScheduleLowerError::Emit("missing warp grid".into()))?;
            let a_mat = self.shared_left()?;
            let b_mat = self.b;
            let m_atoms = self.m / (wm * 16);
            let n_atoms = self.n / (wn * 8);
            let warp_m = m_atoms * 16;
            let warp_n = n_atoms * 8;
            let acc_regs = m_atoms * n_atoms * 4;
            let k_subtiles = self.k / 16;

            Self::emit_mma_sync_warp_grid(body, ctx, wn, warp_m, warp_n);
            if !in_fused_loop && !self.wgmma_in_place_accum {
                for reg in 0..acc_regs {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_ms_{reg}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
            }
            let emit_load_ks = |body: &mut Vec<Line>, ks: u32, buf: u32| {
                let k_off = ks * 16;
                for mi in 0..m_atoms {
                    if !am {
                        // A is K-major `[M, K]`: row = wm + mi*16 + (ln & 15), col_bytes = (k_off + (ln>>4)*8)*2
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(15)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_wm"), vreg_op("%r_tmp")]));
                        if mi > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm((mi * 16) as u64)]));
                        }
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm(a_mat.row_bytes as u64)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(16)]));
                        if k_off > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm((k_off * 2) as u64)]));
                        }
                        body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), vreg_op("%r_tmp")]));
                    } else {
                        // A is M-major `[K, M]` (.trans): k_row = k_off + ((ln>>1)&8) | (ln&7), m_col_bytes = (wm + mi*16 + (ln&8))*2
                        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(1)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(8)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_ms_addr", [vreg_op("%r_ms_ln"), imm(7)]));
                        body.emit(Line::scalar(Alu::OrB32, "%r_ms_addr", [vreg_op("%r_ms_addr"), vreg_op("%r_tmp")]));
                        if k_off > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm(k_off as u64)]));
                        }
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm(a_mat.row_bytes as u64)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(8)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_ms_wm"), vreg_op("%r_tmp")]));
                        if mi > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm((mi * 16) as u64)]));
                        }
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), vreg_op("%r_tmp")]));
                    }
                    a_mat.pack_addr_with_base(body, "%r_ms_addr", a_base, smem_base_reg, a_extra_reg);
                    let r0 = format!("%r_msa{buf}_{}", mi * 4);
                    let r1 = format!("%r_msa{buf}_{}", mi * 4 + 1);
                    let r2 = format!("%r_msa{buf}_{}", mi * 4 + 2);
                    let r3 = format!("%r_msa{buf}_{}", mi * 4 + 3);
                    emit_ldmatrix(
                        body,
                        CopyAtom::LdMatrix { matrices: 4, transpose: am },
                        &[r0.as_str(), r1.as_str(), r2.as_str(), r3.as_str()],
                        "%r_ms_addr",
                    );
                }
                for ni in 0..n_atoms {
                    if !bm {
                        // B is K-major `[N, K]`: row = wn + ni*8 + (ln & 7), col_bytes = (k_off + ((ln>>3)&1)*8)*2
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(7)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_wn"), vreg_op("%r_tmp")]));
                        if ni > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm((ni * 8) as u64)]));
                        }
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm(b_mat.row_bytes as u64)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ms_ln"), imm(8)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                        if k_off > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm((k_off * 2) as u64)]));
                        }
                        body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), vreg_op("%r_tmp")]));
                    } else {
                        // B is N-major `[K, N]` (.trans): k_row = k_off + (ln & 15), n_col_bytes = (wn + ni*8)*2
                        body.emit(Line::scalar(Alu::AndB32, "%r_ms_addr", [vreg_op("%r_ms_ln"), imm(15)]));
                        if k_off > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm(k_off as u64)]));
                        }
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), imm(b_mat.row_bytes as u64)]));
                        if ni > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_ms_wn"), imm((ni * 8) as u64)]));
                            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                        } else {
                            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_ms_wn"), imm(1)]));
                        }
                        body.emit(Line::scalar(Alu::AddU32, "%r_ms_addr", [vreg_op("%r_ms_addr"), vreg_op("%r_tmp")]));
                    }
                    b_mat.pack_addr_with_base(body, "%r_ms_addr", b_base, smem_base_reg, None);
                    let r0 = format!("%r_msb{buf}_{}", ni * 2);
                    let r1 = format!("%r_msb{buf}_{}", ni * 2 + 1);
                    emit_ldmatrix(
                        body,
                        CopyAtom::LdMatrix { matrices: 2, transpose: bm },
                        &[r0.as_str(), r1.as_str()],
                        "%r_ms_addr",
                    );
                }
            };

            let tile = TiledMma::new(self.atom, [wm, wn, 1], [m_atoms, n_atoms, k_subtiles])
                .ok_or_else(|| ScheduleLowerError::Emit("empty warp product".into()))?;
            crate::codegen::cute::mma::emit_fragment_pipeline(
                body, tile, std::num::NonZeroU32::new(n_atoms)
                    .ok_or_else(|| ScheduleLowerError::Emit("empty matrix panel".into()))?,
                |body, step| emit_load_ks(body, step.k, step.a_bank as u32),
                |body, step| {
                    let a: Vec<String> = (0..m_atoms * 4).map(|i| format!("%r_msa{}_{i}", step.a_bank)).collect();
                    let b: Vec<String> = (0..n_atoms * 2).map(|i| format!("%r_msb{}_{i}", step.b_bank)).collect();
                    crate::codegen::cute::emit_mma_sync_warp_tile(
                        body, tile, self.dtype, "%f_ms_", 0,
                        |mi| std::array::from_fn(|i| a[mi as usize * 4 + i].as_str()),
                        |ni| std::array::from_fn(|i| b[ni as usize * 2 + i].as_str()),
                        |_, _| MmaSyncScale::None,
                    );
                },
            );
            if !in_fused_loop && !self.reg_dst {
                if let Some((d, trips)) = final_iter_drain {
                    body.emit(Line::scalar(Alu::SetpNeU64, "%p_done", [vreg_op(&format!("%rd_lp{d}")), imm(trips - 1)]));
                    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_PDR_SKIP_{op_idx}") }));
                }
                self.emit_mma_sync_drain(body, ctx, store)?;
                if final_iter_drain.is_some() {
                    body.emit(Line::Label(format!("L_PDR_SKIP_{op_idx}")));
                }
            }
            return Ok(());
        }

        if tc {
            let tc_kind = match self.dtype {
                MmaDType::F8E4M3 | MmaDType::F8E5M2 => Tcgen05Kind::F8f6f4,
                MmaDType::Tf32 => Tcgen05Kind::Tf32,
                _ => Tcgen05Kind::F16,
            };
            let n_atoms: Vec<_> = tcgen_n_atoms(self.n).collect();
            let defer_here = self.defer_wait && (self.tmem_dst.is_some() || in_fused_loop);
            let mcast = (self.cta_group == 2).then_some("%rh_mcast");
            let tcgen_sub_spec = |column: u32, atom_n: u32| {
                let atom = MmaAtom::tcgen05(
                    mma_operand_type(self.dtype), self.cta_group,
                    self.atom.m, atom_n, self.atom.k, false,
                );
                let idesc = tcgen05_idesc(atom, self.dtype, am, bm, None);
                (atom, idesc, self.tmem_dst.map_or(0, |start| start + column))
            };
            let emit_tcgen_tcd = |body: &mut Vec<Line>, base_col: u32| {
                if let Some(depth) = self.dyn_tmem_turn_depth {
                    body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op(&format!("%rd_lp{depth}"))]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_tcd", [vreg_op("%r_tmp"), imm(64), vreg_op("%r_tmem")]));
                    if base_col != 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_tcd", [vreg_op("%r_tcd"), imm(base_col as u64)]));
                    }
                } else if let Some(tr) = tmem_turn_reg {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tcd", [vreg_op("%r_tmem"), vreg_op(tr)]));
                    if base_col != 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_tcd", [vreg_op("%r_tcd"), imm(base_col as u64)]));
                    }
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tcd", [vreg_op("%r_tmem"), imm(base_col as u64)]));
                }
            };
            let emit_tcgen_ss_mma = |body: &mut Vec<Line>, tiled: MmaAtom, a: &str, b: &str| {
                emit_tcgen05_mma(
                    body,
                    tiled,
                    Tcgen05Operands {
                        pred: None,
                        d_tmem: "%r_tcd",
                        a: Tcgen05A::SmemDesc(a),
                        b_desc: b,
                        idesc_reg: "%r_idesc",
                        acc_pred: "%p_acc",
                        scale_tmem: None,
                        kind: tc_kind,
                        collector: None,
                    },
                );
            };
            let emit_tcgen_col_issue = |body: &mut Vec<Line>, column: u32, atom_n: u32| -> Result<(), ScheduleLowerError> {
                let (tiled, idesc, base_col) = tcgen_sub_spec(column, atom_n);
                body.emit(Line::scalar(Alu::MovU32, "%r_idesc", [imm(idesc as u64)]));
                let b_col = column / b_col_div;
                emit_tcgen_tcd(body, base_col);
                if self.always_accum {
                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_smem"), vreg_op("%r_smem")]));
                } else if let Some(depth) = self.native_accum_depth {
                    body.emit(Line::scalar(Alu::SetpNeU64, "%p_acc", [vreg_op(&format!("%rd_lp{depth}")), imm(0)]));
                } else {
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc", [vreg_op("%r_smem"), vreg_op("%r_smem")]));
                }
                if let Some(ref a_tmem_cols) = self.a_tmem_cols {
                    let b_offs: Vec<(u32, u32)> = (0..self.k)
                        .step_by(self.atom.k as usize)
                        .map(|k| (0u32, b_base + self.b.offset(bm, b_col, k)))
                        .collect();
                    emit_smem_desc_u32_step(body, smem_base_reg, None, (0, b_desc), &b_offs, |body, i, _, b| {
                        if i == 1 {
                            body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_smem"), vreg_op("%r_smem")]));
                        }
                        let a_col = a_tmem_cols[i as usize];
                        body.emit(Line::scalar(Alu::AddU32, "%r_tca", [vreg_op("%r_tmem"), imm(a_col as u64)]));
                        emit_tcgen05_mma(
                            body,
                            tiled,
                            Tcgen05Operands {
                                pred: None,
                                d_tmem: "%r_tcd",
                                a: Tcgen05A::TmemAddr("%r_tca"),
                                b_desc: b,
                                idesc_reg: "%r_idesc",
                                acc_pred: "%p_acc",
                                scale_tmem: None,
                                kind: tc_kind,
                                collector: None,
                            },
                        );
                    });
                } else {
                    let a_mat = self.shared_left()?;
                    let offs: Vec<(u32, u32)> = (0..self.k)
                        .step_by(self.atom.k as usize)
                        .map(|k| (a_base + a_mat.offset(am, 0, k), b_base + self.b.offset(bm, b_col, k)))
                        .collect();
                    // Repeated shared-input projections otherwise keep
                    // both descriptor words for every K step and every
                    // destination live at once. A constant step needs
                    // just one pair, independent of the number of outputs.
                    if self.hoist_tmem_sync && self.multiple_products
                        && let &[(a0, b0), (a1, b1), ..] = offs.as_slice()
                        && a1 >= a0 && b1 >= b0
                        && offs.windows(2).all(|p| p[1].0 == p[0].0 + (a1 - a0)
                            && p[1].1 == p[0].1 + (b1 - b0))
                    {
                        let loop_label = format!("L_PANEL_{op_idx}_{column}");
                        emit_smem_desc_base(body, "%rd_da", "%r_da_base", smem_base_reg, a_extra_reg, a0, a_desc);
                        emit_smem_desc_base(body, "%rd_db", "%r_db_base", smem_base_reg, None, b0, b_desc);
                        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(offs.len() as u64)]));
                        body.emit(Line::Label(loop_label.to_string()));
                        body.emit(Line::instruction(Typed::NoUnroll));
                        emit_tcgen_ss_mma(body, tiled, "%rd_da", "%rd_db");
                        body.emit_all([
                            Line::scalar(Alu::AddU64, "%rd_da", [vreg_op("%rd_da"), imm(((a1 - a0) / 16) as u64)]),
                            Line::scalar(Alu::AddU64, "%rd_db", [vreg_op("%rd_db"), imm(((b1 - b0) / 16) as u64)]),
                            Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_smem"), vreg_op("%r_smem")]),
                            Line::scalar(Alu::SubU32, "%r_k", [vreg_op("%r_k"), imm(1)]),
                            Line::scalar(Alu::SetpNeU32, "%p_kdone", [vreg_op("%r_k"), imm(0)]),
                            Line::guarded("%p_kdone", false, Typed::Bra { target: loop_label.to_string() }),
                        ]);
                        return Ok(());
                    }
                    emit_smem_desc_u32_step(body, smem_base_reg, a_extra_reg, (a_desc, b_desc), &offs, |body, i, a, b| {
                        if i == 1 {
                            body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_smem"), vreg_op("%r_smem")]));
                        }
                        emit_tcgen_ss_mma(body, tiled, a, b);
                    });
                }
                Ok(())
            };

            if defer_here {
                // Deferred TMEM product: defer `tcgen05.commit` until either an explicit
                // `TcgenCommit` barrier arrival, an async ring `empty_barrier` release, or the
                // single final `%r_tcbar` flush, eliminating intra-loop MMA-on-MMA stalls while
                // covering ALL N atoms (including unequal `256 + 128` wide-N) with one commit.
                if !self.hoist_tmem_sync {
                    let detached_2cta_issuer = self.cta_group == 2
                        && ctx.is_partial()
                        && ctx.span.threads == 32
                        && self.tmem_dst.is_some();
                    if self.cta_group == 2 && ctx.is_partial() && !detached_2cta_issuer {
                        emit_partial_pair_ready_sync(body, ctx, &format!("{op_idx}"))?;
                    } else if !detached_2cta_issuer {
                        if self.cta_group == 2 {
                            emit_cluster_barrier(body);
                        }
                        if self.tmem_dst.is_some() || self.native_accum_depth.is_some() {
                            emit_tmem_role_sync(body, self.cta_group, ctx)?;
                        } else {
                            body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
                        }
                    }
                }
                let issue_done_lbl = format!("L_MMA_ISSUE_DONE_{op_idx}");
                body.emit(Line::guarded("%p_mma", true, Typed::Bra { target: issue_done_lbl.to_string() }));
                if n_atoms.len() > 1 && self.a_tmem_cols.is_none() {
                    // Interleave K-subtiles outside N-atoms so Blackwell's A-collector buffer
                    // (`AFill -> AUse* -> ALastUse`) reuses each SMEM K-subtile of A across all
                    // N-atoms, halving A SMEM read bandwidth on wide-N `256×384` and `256×512`.
                    let a_mat = self.shared_left()?;
                    let n_cnt = n_atoms.len();
                    let k_steps: Vec<u32> = (0..self.k).step_by(self.atom.k as usize).collect();
                    let mut offs = Vec::with_capacity(k_steps.len() * n_cnt);
                    for &k in &k_steps {
                        let a_off = a_base + a_mat.offset(am, 0, k);
                        for &(column, _) in &n_atoms {
                            let b_col = column / b_col_div;
                            offs.push((a_off, b_base + self.b.offset(bm, b_col, k)));
                        }
                    }
                    let atom_specs: Vec<(MmaAtom, u32, u32)> = n_atoms
                        .iter()
                        .map(|&(column, atom_n)| tcgen_sub_spec(column, atom_n))
                        .collect();
                    let mut last_idesc: Option<u32> = None;
                    if let Some(depth) = self.native_accum_depth {
                        body.emit(Line::scalar(Alu::SetpNeU64, "%p_acc", [vreg_op(&format!("%rd_lp{depth}")), imm(0)]));
                    } else {
                        body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
                    }
                    emit_smem_desc_u32_step(
                        body,
                        smem_base_reg,
                        a_extra_reg,
                        (a_desc, b_desc),
                        &offs,
                        |body, step_i, a, b| {
                            let k_i = (step_i as usize) / n_cnt;
                            let ai = (step_i as usize) % n_cnt;
                            if ai == 0 && k_i == 1 {
                                body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
                            }
                            let (tiled, idesc, tmem_col) = atom_specs[ai];
                            if last_idesc != Some(idesc) {
                                body.emit(Line::scalar(Alu::MovU32, "%r_idesc", [imm(idesc as u64)]));
                                last_idesc = Some(idesc);
                            }
                            emit_tcgen_tcd(body, tmem_col);
                            emit_tcgen_ss_mma(body, tiled, a, b);
                        },
                    );
                } else {
                    for &(column, atom_n) in &n_atoms {
                        emit_tcgen_col_issue(body, column, atom_n)?;
                    }
                }
                body.emit(Line::Label(issue_done_lbl.to_string()));
            } else {
                for &(column, atom_n) in &n_atoms {
                    let tag = format!("{op_idx}_{column}");
                    if self.cta_group == 2 && ctx.is_partial() {
                        emit_partial_pair_ready_sync(body, ctx, &tag)?;
                    } else {
                        if self.cta_group == 2 {
                            emit_cluster_barrier(body);
                        }
                        if self.tmem_dst.is_some() || self.native_accum_depth.is_some() {
                            emit_tmem_role_sync(body, self.cta_group, ctx)?;
                        } else {
                            body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
                        }
                    }
                    let issue_done_lbl = format!("L_MMA_ISSUE_DONE_{tag}");
                    body.emit(Line::guarded("%p_mma", true, Typed::Bra { target: issue_done_lbl.to_string() }));
                    emit_tcgen_col_issue(body, column, atom_n)?;
                    emit_tcgen05_commit(body, self.cta_group, None, "%r_tcbar", mcast);
                    body.emit(Line::Label(issue_done_lbl.to_string()));
                    emit_tcgen_wait_flush(body, self.cta_group, ctx, &tag, false)?;
                    if self.tmem_dst.is_none() && !in_fused_loop {
                        let half_w = atom_n / 2;
                        let layout_f = self.cta_group == 1 && self.m == 64;
                        let emit_sub_drain =
                            |body: &mut Vec<Line>, sub_tag: &str, c_base: u32, w: u32, tmem_off: u32, delta: Option<u32>| {
                                emit_tmem_drain_vec(
                                    body,
                                    sub_tag,
                                    self.cta_group,
                                    ctx,
                                    c_base,
                                    w,
                                    tmem_off,
                                    None,
                                    delta,
                                    layout_f,
                                    None,
                                    false,
                                    None,
                                    None,
                                    |b, reg, _| store(b, reg, None),
                                    store_quad,
                                    None,
                                )
                                .map(|_| ())
                            };
                        if self.cta_group == 2 && self.m == 64 {
                            emit_sub_drain(body, &tag, column / 2, half_w, 0, Some(self.n / 2))?;
                        } else if self.cta_group == 2 && atom_n < self.n {
                            emit_sub_drain(body, &format!("{tag}_h0"), column / 2, half_w, 0, None)?;
                            emit_sub_drain(body, &format!("{tag}_h1"), self.n / 2 + column / 2, half_w, half_w, None)?;
                        } else {
                            emit_sub_drain(body, &tag, column, atom_n, 0, None)?;
                        }
                        emit_tmem_role_sync(body, self.cta_group, ctx)?;
                    }
                }
            }
            return Ok(());
        }

        let skip_wg_drain = in_fused_loop || self.reg_dst;
        let keep_in_rv_bank = self.acc_reg_bank.is_some();
        let groups = ctx.span.threads / self.atom.threads();
        let split_b = (self.n_split_across_groups && skip_wg_drain && self.sub_wg.is_none()
            && self.a_reg_bank.is_none()).then(|| {
            let width = self.n / groups;
            let stride = self.b.offset(bm, width, 0) - self.b.offset(bm, 0, 0);
            (1..groups).all(|wg| (0..self.k).step_by(self.atom.k as usize).all(|k| {
                self.b.offset(bm, wg * width, k) == self.b.offset(bm, 0, k) + wg * stride
            })).then_some(stride)
        }).flatten();
        // A and B share the descriptor base. Move it to the current
        // column partition and subtract that same delta on A.
        let (smem_base_reg, a_extra_reg) = if let Some(stride) = split_b {
            emit_role_local_tid(body, ctx.span, "%r_i");
            body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_i"), imm(7)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_row", [vreg_op("%r_wg"), imm(stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op(smem_base_reg), vreg_op("%r_row")]));
            body.emit(Line::scalar(Alu::SubU32, "%r_row", [a_extra_reg.map_or(imm(0), vreg_op), vreg_op("%r_row")]));
            ("%r_col", Some("%r_row"))
        } else {
            (smem_base_reg, a_extra_reg)
        };
        let emit_wgmma_kloop = |body: &mut Vec<Line>,
                                row: u32,
                                b_col: u32,
                                bank: &str,
                                acc_off: u32,
                                a_ex: Option<&str>| -> Result<(), ScheduleLowerError> {
            emit_wgmma_fence(body);
            let product = crate::codegen::cute::mma::WarpgroupProduct {
                dtype: self.dtype, atom: self.atom, output: (bank, acc_off), accumulate: self.wgmma_in_place_accum,
            };
            if let Some(ref a_reg_bank) = self.a_reg_bank {
                let b_offs: Vec<(u32, u32)> = (0..self.k)
                    .step_by(self.atom.k as usize)
                    .map(|k| (0u32, b_base + self.b.offset(bm, b_col, k)))
                    .collect();
                emit_smem_desc_u32_step(body, smem_base_reg, None, (0, b_desc), &b_offs, |body, i, _, b| {
                    product.issue_registers(body, i, a_reg_bank, b, bm);
                });
            } else {
                let a_mat = self.shared_left()?;
                let offs: Vec<(u32, u32)> = (0..self.k)
                    .step_by(self.atom.k as usize)
                    .map(|k| (a_base + a_mat.offset(am, row, k), b_base + self.b.offset(bm, b_col, k)))
                    .collect();
                emit_smem_desc_u32_step(body, smem_base_reg, a_ex, (a_desc, b_desc), &offs, |body, i, a, b| {
                    product.issue(body, i, WgmmaA::SmemDesc(a), b, [am, bm]);
                });
            }
            emit_wgmma_commit(body);
            Ok(())
        };

        let bank = self
            .acc_reg_bank
            .clone()
            .unwrap_or_else(|| format!("%f_wg{}_", self.atom.n));

        if split_b.is_some() || (self.sub_wg.is_none()
            && !self.n_split_across_groups
            && self.a_reg_bank.is_some()
            && keep_in_rv_bank
            && self.m == groups * self.atom.m)
        {
            let width = if split_b.is_some() { self.n / groups } else { self.n };
            for column in (0..width).step_by(self.atom.n as usize) {
                emit_wgmma_kloop(body, 0, column / b_col_div, &bank, column / 2, a_extra_reg)?;
                if !self.defer_wait {
                    emit_wgmma_wait(body, 0);
                    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                        .map_err(ScheduleLowerError::Emit)?;
                }
            }
            return Ok(());
        }

        let uniform_wg_stride = (self.sub_wg.is_none()
            && !self.n_split_across_groups
            && skip_wg_drain
            && groups == 2
            && self.m == 2 * self.atom.m)
            .then(|| {
                let a_mat = self.a_smem?;
                let stride = a_mat.offset(am, self.atom.m, 0).checked_sub(a_mat.offset(am, 0, 0))?;
                (0..self.k)
                    .step_by(self.atom.k as usize)
                    .all(|k| a_mat.offset(am, self.atom.m, k) == a_mat.offset(am, 0, k) + stride)
                    .then_some(stride)
            })
            .flatten();
        if let Some(stride) = uniform_wg_stride {
            // Branchless 2-WG cooperative WGMMA: fold `%r_wg * stride` into A's SMEM base so
            // both warpgroups execute ONE compact WGMMA body without duplicating instructions.
            emit_role_local_tid(body, ctx.span, "%r_i");
            body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_i"), imm(7)]));
            if let Some(ex) = a_extra_reg {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_wg"), imm(stride as u64), vreg_op(ex)]));
            } else {
                body.emit(Line::scalar(Alu::MulLoU32, "%r_row", [vreg_op("%r_wg"), imm(stride as u64)]));
            }
            for column in (0..self.n).step_by(self.atom.n as usize) {
                let acc_off = if keep_in_rv_bank { column / 2 } else { 0 };
                emit_wgmma_kloop(body, 0, column / b_col_div, &bank, acc_off, Some("%r_row"))?;
                if !self.defer_wait {
                    emit_wgmma_wait(body, 0);
                    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                        .map_err(ScheduleLowerError::Emit)?;
                }
            }
            return Ok(());
        }

        let slices = self.wgmma_slices(ctx);
        emit_role_local_tid(body, ctx.span, "%r_i");
        body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_i"), imm(7)]));
        if !skip_wg_drain {
            emit_wgmma_lane_coords(body);
        }
        emit_wgmma_wg_groups(body, &slices, &format!("L_WG_DONE_{op_idx}"), |body, si, grp| {
            for (k_i, s) in grp.iter().enumerate() {
                emit_wgmma_kloop(body, s.row, s.col / b_col_div, &bank, s.acc_off, a_extra_reg)?;
                if !self.defer_wait {
                    emit_wgmma_wait(body, 0);
                    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                        .map_err(ScheduleLowerError::Emit)?;
                }
                if !skip_wg_drain {
                    if self.defer_wait {
                        emit_wgmma_wait(body, 0);
                        emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                            .map_err(ScheduleLowerError::Emit)?;
                    }
                    if let Some((d, trips)) = final_iter_drain {
                        body.emit(Line::scalar(Alu::SetpNeU64, "%p_done", [vreg_op(&format!("%rd_lp{d}")), imm(trips - 1)]));
                        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_WG_SKIP_DR_{op_idx}_{si}_{k_i}") }));
                    }
                    for reg in 0..wgmma_accum_regs(self.atom) {
                        let r = s.row + 8 * (reg / 2 % 2);
                        let c = s.col + reg % 2 + 8 * (reg / 4);
                        body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_wrow"), imm(r as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_wcol"), imm(c as u64)]));
                        store(body, &format!("{bank}{}", s.acc_off + reg), None)?;
                    }
                    if final_iter_drain.is_some() {
                        body.emit(Line::Label(format!("L_WG_SKIP_DR_{op_idx}_{si}_{k_i}")));
                    }
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_columns_round_trip_through_each_instruction_tail() {
        let facts = crate::codegen::legalize::NvidiaTargetFacts::for_sm(rime_facts::TargetSm::Sm103a).unwrap();
        for n in (16..=facts.max_tmem_columns).step_by(16) {
            let mut physical = Vec::new();
            for (offset, width) in tcgen_n_atoms(n) {
                assert!(width.is_multiple_of(16) && width <= 256);
                for peer in [0, 1] {
                    let base = (peer * n + offset) / 2;
                    physical.extend(base..base + width / 2);
                }
            }
            assert_eq!(physical.len(), n as usize);
            let (_, _, segments) = tmem_drain_layout_segments(2, 128, n, false);
            let mut result = vec![None; n as usize];
            for (src, dst, len) in segments {
                for col in 0..len {
                    let slot = &mut result[(dst + col) as usize];
                    assert!(slot.replace(physical[(src + col) as usize]).is_none());
                }
            }
            assert!(result.into_iter().eq((0..n).map(Some)));
        }
    }
}
