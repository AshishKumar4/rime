//! Shared-memory core matrices for asynchronous tensor products. A producer and
//! every consumer of its tile use the same address map, including split ring fills.

use super::{
    BTreeMap, BTreeSet, BufferId, KernelSchedule, MemorySpace, PtxRegDecl, PtxType, RoleCtx,
    ScalarDType, ScheduleLowerError, ScheduleOp, Scope, TargetSm, TensorView, TmemPlan,
    ViewStorage, emit_mbar_init, emit_mbar_try_wait_spin, emit_proxy_fence,
    emit_role_local_tid, emit_tmem_sync_barrier, is_col_major_2d, supports_tmem_ops,
};
use crate::codegen::cute::{
    MmaAtom, MmaAtomKind, SwizzleMode, Tcgen05A, Tcgen05Kind, Tcgen05LdShape, Tcgen05Operands,
    TiledMma, WgmmaA, emit_smem_desc_u32_step, emit_tcgen05_commit, emit_tcgen05_ld,
    emit_tcgen05_mma, emit_tcgen05_wait_ld, emit_wgmma_atom, emit_wgmma_commit,
    emit_wgmma_fence, emit_wgmma_wait, encode_smem_matrix_desc, encode_tcgen05_smem_desc,
    mma_operand_type, swizzle_mn_major_lbo_sbo, tcgen05_idesc, wgmma_accum_regs,
};
use crate::codegen::ir::MmaDType;

pub(super) fn contiguous_panels(view: &TensorView, mapping: Option<&super::ViewTileMap>) -> bool {
    let Some(axis) = view.shape.len().checked_sub(1) else { return false };
    view.major_to_minor.iter().copied().eq(0..view.shape.len() as u32)
        && view.shape[axis].is_multiple_of(8)
        && mapping.is_none_or(|tm| {
            tm.global_shape[axis].is_multiple_of(8)
                && tm.mappings.iter().all(|m| m.axis != axis || m.step.is_multiple_of(8))
        })
}

/// One contiguous 16-byte segment per physical row, then the next panel.
/// Both the descriptor strides and the producer's byte address derive from this pitch.
#[derive(Clone, Copy, Debug)]
pub(super) struct Matrix {
    rows: u32,
    row_bytes: u32,
}

impl Matrix {
    fn of(v: &TensorView) -> Self {
        let row = usize::from(is_col_major_2d(v));
        Self { rows: v.shape[row] as u32, row_bytes: v.shape[1 - row] as u32 * 2 }
    }

    fn descriptor(self, mn_major: bool, tensor_memory: bool) -> u64 {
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
        (col / 8 * self.rows + row) * 16
    }

    pub(super) fn pack(self, body: &mut Vec<String>, reg: &str) {
        if self.row_bytes == 16 {
            return;
        }
        body.push(format!("div.u32 %r_mrow, {reg}, {};", self.row_bytes));
        body.push(format!("rem.u32 %r_mpanel, {reg}, {};", self.row_bytes));
        body.push("shr.u32 %r_mpanel, %r_mpanel, 4;".into());
        body.push(format!("and.b32 {reg}, {reg}, 15;"));
        body.push(format!("mad.lo.u32 %r_mrow, %r_mpanel, {}, %r_mrow;", self.rows));
        body.push(format!("mad.lo.u32 {reg}, %r_mrow, 16, {reg};"));
    }
}

// A tile may also feed a warp-level product. Use the same physical layout for
// both paths, including the stride between packed values in a transposed pair.
pub(super) fn emit_pair(
    body: &mut Vec<String>,
    storage: ViewStorage,
    base: u32,
    packed: bool,
    row_bytes: u32,
    dst: &str,
) {
    body.push("mul.lo.u32 %r_saddr, %r_idx, 2;".into());
    if let Some(matrix) = storage.matrix() {
        matrix.pack(body, "%r_saddr");
    }
    if base != 0 {
        body.push(format!("add.u32 %r_saddr, %r_saddr, {base};"));
    }
    body.push("add.u32 %r_saddr, %r_saddr, %r_smem;".into());
    if packed {
        body.push(format!("ld.shared.b32 {dst}, [%r_saddr];"));
    } else {
        let step = if storage.matrix().is_some() { 16 } else { row_bytes };
        body.push("ld.shared.b16 %h_lo, [%r_saddr];".into());
        body.push(format!("add.u32 %r_saddr, %r_saddr, {step};"));
        body.push("ld.shared.b16 %h_hi, [%r_saddr];".into());
        body.push(format!("mov.b32 {dst}, {{%h_lo, %h_hi}};"));
    }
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
    /// that interval, before panel packing, while the slot base lies outside.
    pub(super) fn copy_address(self, body: &mut Vec<String>, base: u32, offset: u32, index: &str) {
        if let Some(matrix) = self.matrix() {
            body.push(format!("add.u32 %r_saddr, {index}, {offset};"));
            matrix.pack(body, "%r_saddr");
            body.push(format!("add.u32 %r_saddr, %r_saddr, {base};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_smem;".into());
        } else {
            body.push(format!("add.u32 %r_saddr, %r_smem, {};", base + offset));
            body.push(format!("add.u32 %r_saddr, %r_saddr, {index};"));
        }
    }

    pub(super) fn smem_base(self, ring: Option<u32>) -> u32 {
        let Self::Smem { offset, .. } = self else { unreachable!() };
        ring.unwrap_or(offset)
    }
}

#[derive(Default)]
pub(super) struct Products {
    pub(super) by_op: BTreeMap<usize, Product>,
    pub(super) scratch_columns: u32,
    pub(super) uses_tcgen: bool,
}

pub(super) struct Product {
    atom: MmaAtom,
    dtype: MmaDType,
    m: u32,
    k: u32,
    n: u32,
    a: Matrix,
    b: Matrix,
    tmem_dst: Option<u32>,
}

impl Products {
    pub(super) fn plan(
        schedule: &KernelSchedule,
        target: TargetSm,
        role_of: impl Fn(u32) -> RoleCtx,
        views: &BTreeMap<BufferId, &TensorView>,
        storage: &mut BTreeMap<BufferId, ViewStorage>,
        tmem: &TmemPlan,
    ) -> Self {
        let mut result = Self::default();
        for (idx, op) in schedule.ops.iter().enumerate() {
            let ScheduleOp::Product { lhs, rhs, acc, m, n, k, role, cta_group: 1 } = *op else {
                continue;
            };
            let ctx = role_of(role);
            let (a, b, out) = (views[&lhs], views[&rhs], views[&acc]);
            let dtype = match (a.dtype, b.dtype) {
                (ScalarDType::Bf16, ScalarDType::Bf16) => MmaDType::Bf16,
                (ScalarDType::F16, ScalarDType::F16) => MmaDType::F16,
                _ => continue,
            };
            if a.space != MemorySpace::Smem || b.space != MemorySpace::Smem
                || out.dtype != ScalarDType::F32 || !k.is_multiple_of(16)
                || !n.is_multiple_of(8)
            {
                continue;
            }
            // PTX encodes n8..n256. Repeat whole atoms for wider products.
            let width = (1..=(n / 8).min(256 / 8))
                .rev().map(|v| v * 8).find(|&width| n.is_multiple_of(width)).unwrap();
            let operand = mma_operand_type(dtype);
            let mut tmem_dst = None;
            let atom = if target == TargetSm::Sm90a
                && m.is_multiple_of(64) && ctx.span.start.is_multiple_of(128)
                && ctx.span.threads.is_multiple_of(128)
            {
                MmaAtom::wgmma(operand, width, dtype.wgmma_k())
            } else if supports_tmem_ops(target) && !ctx.is_partial()
                && ctx.span.threads == 128 && m == 128 && schedule.cta_group == 1
            {
                if let Some(slice) = tmem.slices.get(&idx) {
                    if !slice.gaps.is_empty() {
                        continue;
                    }
                    tmem_dst = Some(slice.start);
                } else if tmem.columns == 0 {
                    result.scratch_columns = result.scratch_columns.max(width);
                } else {
                    continue;
                }
                result.uses_tcgen = true;
                MmaAtom::tcgen05(operand, 1, m, width, dtype.tcgen05_k(), false)
            } else {
                continue;
            };
            let mut matrix = |v: &TensorView| {
                let layout = Matrix::of(v);
                let Some(ViewStorage::Smem { matrix, .. }) = storage.get_mut(&v.id) else { unreachable!() };
                *matrix = Some(layout);
                layout
            };
            result.by_op.insert(idx, Product {
                atom, dtype, m, k, n, a: matrix(a), b: matrix(b), tmem_dst,
            });
        }
        result
    }

    pub(super) fn registers(&self, regs: &mut Vec<PtxRegDecl>) {
        if self.by_op.is_empty() {
            return;
        }
        regs.push(PtxRegDecl::named(PtxType::U32, &[
            "%r_mrow", "%r_mpanel", "%r_da_base", "%r_db_base", "%r_da", "%r_db",
        ]));
        // Descriptor and TMEM operands have bit types in the tensor instruction ABI.
        regs.push(PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]));
        let widths: BTreeSet<_> = self.by_op.values()
            .filter(|p| matches!(p.atom.kind, MmaAtomKind::Wgmma))
            .map(|p| p.atom.n).collect();
        if !widths.is_empty() {
            regs.push(PtxRegDecl::named(PtxType::U32, &["%r_wg", "%r_wrow", "%r_wcol"]));
        }
        for n in widths {
            regs.push(PtxRegDecl::bank(PtxType::F32, format!("%f_wg{n}_"), n / 2));
        }
        if self.uses_tcgen {
            regs.push(PtxRegDecl::named(PtxType::U32, &["%r_tcbar", "%r_tcpar"]));
            regs.push(PtxRegDecl::named(PtxType::B32, &["%r_tcd", "%r_idesc"]));
            regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_mma", "%p_acc"]));
        }
    }

    pub(super) fn init_tcgen(&self, body: &mut Vec<String>, cell: u32) {
        if self.uses_tcgen {
            body.push(format!("add.u32 %r_tcbar, %r_smem, {cell};"));
            body.push("mov.u32 %r_tcpar, 0;".into());
            body.push("setp.eq.u32 %p_mma, %r_tid, 0;".into());
            emit_mbar_init(body, "%r_tcbar", "1", Some("%p_mma"));
            emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta).expect("publish completion barrier");
        }
    }
}

impl Product {
    pub(super) fn emit(
        &self,
        body: &mut Vec<String>,
        op_idx: usize,
        ctx: RoleCtx,
        (a_base, b_base): (u32, u32),
        (am, bm): (bool, bool),
        store: impl Fn(&mut Vec<String>, &str, Option<&str>) -> Result<(), ScheduleLowerError>,
    ) -> Result<(), ScheduleLowerError> {
        let tc = matches!(self.atom.kind, MmaAtomKind::Tcgen05 { .. });
        let templates = (self.a.descriptor(am, tc), self.b.descriptor(bm, tc));
        for column in (0..self.n).step_by(self.atom.n as usize) {
            let op_idx = format!("{op_idx}_{column}");
            let offsets = |row| (0..self.k).step_by(self.atom.k as usize)
                .map(|k| (a_base + self.a.offset(am, row, k), b_base + self.b.offset(bm, column, k)))
                .collect::<Vec<_>>();
            if tc {
                let tiled = TiledMma::new(self.atom, [1; 3], [1, 1, self.k / self.atom.k])
                    .expect("whole K atoms");
                let idesc = tcgen05_idesc(self.atom, self.dtype, am, bm, None);
                body.push(format!("mov.u32 %r_idesc, {idesc};"));
                body.push(format!("add.u32 %r_tcd, %r_tmem, {};", self.tmem_dst.map_or(0, |start| start + column)));
                if self.tmem_dst.is_some() {
                    // A prior drain may still be loading the same columns in another warp.
                    emit_tmem_sync_barrier(body, 1);
                } else {
                    body.push("tcgen05.fence::after_thread_sync;".into());
                }
                body.push(format!("@!%p_mma bra L_MMA_WAIT_{op_idx};"));
                body.push("setp.ne.u32 %p_acc, %r_tid, 0;".into());
                emit_smem_desc_u32_step(body, "%r_smem", None, templates, &offsets(0), |body, i, a, b| {
                    if i == 1 {
                        body.push("setp.eq.u32 %p_acc, %r_tid, 0;".into());
                    }
                    emit_tcgen05_mma(body, tiled, Tcgen05Operands {
                        pred: None, d_tmem: "%r_tcd", a: Tcgen05A::SmemDesc(a), b_desc: b,
                        idesc_reg: "%r_idesc", acc_pred: "%p_acc", scale_tmem: None,
                        kind: Tcgen05Kind::F16, collector: None,
                    });
                });
                emit_tcgen05_commit(body, 1, None, "%r_tcbar", None);
                // Only the issuer advances parity. A second arrival could otherwise
                // flip the phase again before a slower warp observed the first one.
                emit_mbar_try_wait_spin(
                    body, &format!("L_MMA_POLL_{op_idx}"), "%p_wait", "%r_tcbar", "%r_tcpar", Scope::Cta,
                ).map_err(ScheduleLowerError::Emit)?;
                emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta).map_err(ScheduleLowerError::Emit)?;
                body.push("xor.b32 %r_tcpar, %r_tcpar, 1;".into());
                body.push(format!("L_MMA_WAIT_{op_idx}:"));
                emit_tmem_sync_barrier(body, 1);
                if self.tmem_dst.is_none() {
                    body.push("shr.u32 %r_row, %r_tid, 5;".into());
                    body.push("shl.b32 %r_off, %r_row, 21;".into());
                    body.push("or.b32 %r_off, %r_off, %r_tcd;".into());
                    body.push("mov.u32 %r_row, %r_tid;".into());
                    body.push(format!("mov.u32 %r_col, {column};"));
                    body.push(format!("L_MMA_DRAIN_{op_idx}:"));
                    body.push(format!("sub.u32 %r_idx, %r_col, {column};"));
                    body.push("add.u32 %r_idx, %r_off, %r_idx;".into());
                    emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &["%f_acc"], "%r_idx");
                    emit_tcgen05_wait_ld(body);
                    store(body, "%f_acc", None)?;
                    body.push("add.u32 %r_col, %r_col, 1;".into());
                    body.push(format!("setp.lt.u32 %p_done, %r_col, {};", column + self.atom.n));
                    body.push(format!("@%p_done bra L_MMA_DRAIN_{op_idx};"));
                    emit_tmem_sync_barrier(body, 1);
                }
            } else {
                let n = self.atom.n;
                let bank = format!("%f_wg{n}_");
                emit_role_local_tid(body, ctx.span, "%r_i");
                body.push("shr.u32 %r_wg, %r_i, 7;".into());
                body.push("and.b32 %r_wrow, %r_i, 127;".into());
                body.push("shr.u32 %r_tmp, %r_wrow, 5;".into());
                body.push("and.b32 %r_wrow, %r_wrow, 31;".into());
                body.push("shr.u32 %r_wrow, %r_wrow, 2;".into());
                body.push("mad.lo.u32 %r_wrow, %r_tmp, 16, %r_wrow;".into());
                body.push("and.b32 %r_wcol, %r_i, 3;".into());
                body.push("shl.b32 %r_wcol, %r_wcol, 1;".into());
                let groups = ctx.span.threads / self.atom.threads();
                for tile in 0..self.m / self.atom.m {
                    let row = tile * self.atom.m;
                    if groups != 1 {
                        body.push(format!("setp.ne.u32 %p_done, %r_wg, {};", tile % groups));
                        body.push(format!("@%p_done bra L_WG_DONE_{op_idx}_{tile};"));
                    }
                    emit_wgmma_fence(body);
                    emit_smem_desc_u32_step(body, "%r_smem", None, templates, &offsets(row), |body, i, a, b| {
                        emit_wgmma_atom(body, self.atom, self.dtype, WgmmaA::SmemDesc(a), b, &bank, 0, i != 0, am, bm);
                    });
                    emit_wgmma_commit(body);
                    emit_wgmma_wait(body, 0);
                    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta).map_err(ScheduleLowerError::Emit)?;
                    for reg in 0..wgmma_accum_regs(self.atom) {
                        let r = row + 8 * (reg / 2 % 2);
                        let c = column + reg % 2 + 8 * (reg / 4);
                        body.push(format!("add.u32 %r_row, %r_wrow, {r};"));
                        body.push(format!("add.u32 %r_col, %r_wcol, {c};"));
                        store(body, &format!("{bank}{reg}"), None)?;
                    }
                    if groups != 1 {
                        body.push(format!("L_WG_DONE_{op_idx}_{tile}:"));
                    }
                }
            }
        }
        Ok(())
    }
}
