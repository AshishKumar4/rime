//! Tensor-coordinate projection and physical fragment operations.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_cute::CopyAtom;
use rime_schedule::ir::{BufferId, MemorySpace, RoleKind, TensorView};
use rime_schedule::tile_graph::{FragmentMap, LoopDomain, TileMask};

use super::builder as tb;
use super::tma_ring::{
    RingBinding, RingCursorSpec, TmaViewPlan, emit_ring_cursor as emit_ring_cursor_spec,
    emit_ring_stage_offset,
};
use super::{RoleCtx, ScheduleLowerError, TensorWindow, TmemSlice};
use crate::codegen::cute;
use crate::codegen::ir::{MmaDType, PtxRegDecl};
use crate::codegen::tma::{TmaCopy, emit_elected_tma_issue, emit_tma_tile_atoms_rolled};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FragmentSource {
    Shared { barrier: usize, threads: u32 },
    Tensor { column: u32, group: u8, depth: Option<usize> },
    Registers(BufferId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LaneLayout {
    Row,
    Columns,
    PairedColumns,
    PairedRows,
    RegisterPairs { split: bool },
    Interleaved,
}

/// Concrete operands of schedule effects, fixed by placement before
/// producing the instruction stream. A drain can release a panel after
/// the last read and before its independent stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Site {
    Grid,
    Lanes { role: u32, layout: LaneLayout },
    Group,
    BatchOrigin,
    MaskAddress,
    RowMask(usize),
    Column { op: usize, column: u32 },
    Interleave(usize),
    Store { op: usize, view: BufferId, source: FragmentSource },
}

#[derive(Default)]
pub(crate) struct Effects {
    pub registers: Vec<PtxRegDecl>,
    blocks: std::collections::BTreeMap<Site, (Vec<crate::codegen::inst::PtxStmt>, Option<usize>)>,
}

impl Effects {
    pub(crate) fn bind(
        &mut self, site: Site, ops: Vec<Line>, release: Option<usize>,
    ) -> Result<(), ScheduleLowerError> {
        if release.is_some_and(|point| point > ops.len()) {
            return Err(ScheduleLowerError::Emit(format!("release outside {site:?}")));
        }
        if self.blocks.insert(site, (ops, release)).is_some() {
            return Err(ScheduleLowerError::Emit(format!("repeated binding for {site:?}")));
        }
        Ok(())
    }

    pub(super) fn apply(&self, body: &mut Vec<Line>, site: Site) -> Result<Option<usize>, ScheduleLowerError> {
        let (ops, release) = self.blocks.get(&site)
            .ok_or_else(|| ScheduleLowerError::Emit(format!("missing binding for {site:?}")))?;
        let start = body.len();
        body.extend_from_slice(ops);
        Ok(release.map(|i| start + i))
    }
}

pub(crate) fn lane_layout(
    program: &rime_schedule::tile_graph::TiledProgram,
    op: usize,
    views: &std::collections::BTreeMap<BufferId, &TensorView>,
    inside_loop: bool,
) -> Option<LaneLayout> {
    use rime_schedule::ir::ScheduleOp;
    use rime_schedule::tile_graph::{ReduceKind, TileOpAttachment};
    match (program.op_attachment(op), &program.schedule.ops[op]) {
        (Some(TileOpAttachment::Reduce(kind @ (ReduceKind::Normalize { .. } | ReduceKind::SoftmaxPullback { .. }))),
            ScheduleOp::Reduce { src, axis, .. }) => Some(if *axis == 1 {
                LaneLayout::Row
            } else if kind.probability_store().is_some_and(|s| s.tmem.is_none()) {
                LaneLayout::PairedColumns
            } else if views[src].space == MemorySpace::Reg {
                LaneLayout::RegisterPairs { split: views[src].shape[0] == 64 }
            } else {
                LaneLayout::Columns
            }),
        (Some(TileOpAttachment::FragmentCopy { map, .. }), ScheduleOp::AsyncCopy { src, dst, .. }) =>
            match (views[src].space, views[dst].space, map) {
                (MemorySpace::Gmem, _, FragmentMap::InterleaveRows { .. }) => Some(LaneLayout::Interleaved),
                (MemorySpace::Tmem, MemorySpace::Gmem, _) if program.schedule.cta_group == 2 && inside_loop =>
                    Some(LaneLayout::PairedRows),
                _ => None,
            },
        _ => None,
    }
}

pub(super) struct Projected<'a> {
    pub tile: rime_schedule::tile_graph::TileProjection,
    pub effects: &'a Effects,
}

impl std::ops::Deref for Projected<'_> {
    type Target = rime_schedule::tile_graph::TileProjection;
    fn deref(&self) -> &Self::Target { &self.tile }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Placement {
    pub smem_bytes: u32,
    pub smem: std::collections::BTreeMap<BufferId, u32>,
    pub tmem: std::collections::BTreeMap<usize, u32>,
    pub issuer: u32,
}

fn emit_window(
    body: &mut Vec<Line>,
    (name, window, view): (&str, TensorWindow, &TmaViewPlan),
    copy: TmaCopy<'_>,
    dtype: MmaDType,
    layout: rime_cute::BoxLayout,
) {
    use crate::codegen::tma::TileRows;
    use rime_cute::Partition;
    tb::emit_load_tma_map(body, "%rd_tma_tmp", name);
    let origin = match window.rows {
        TileRows::Heads { row, .. } | TileRows::Tokens { row, .. } | TileRows::Pages { row, .. } => row,
    };
    let col = if window.partition == Some(Partition::Columns) {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_window_col", [vreg_op("%r_rank"), imm(view.inner_elems as u64)]));
        Some(("%r_window_col", "%r_tma_col"))
    } else if window.offset[1] != 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_window_col", [imm(window.offset[1] as u64)]));
        Some(("%r_window_col", "%r_tma_col"))
    } else {
        None
    };
    for panel in 0..layout.panels {
        let offset = window.offset[0] + panel * layout.rows;
        let mut row = origin;
        if offset != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_window_row", [vreg_op(&row), imm(offset as u64)]));
            row = "%r_window_row";
        }
        if window.partition == Some(Partition::Rows) {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_window_row", [vreg_op("%r_rank"), imm(layout.rows as u64), vreg_op(&row)]));
            row = "%r_window_row";
        }
        let at = match window.rows {
            TileRows::Heads { bh, .. } => TileRows::Heads { row, bh },
            TileRows::Tokens { head, batch, .. } => TileRows::Tokens { row, head, batch },
            TileRows::Pages { page, head, .. } => TileRows::Pages { row, page, head },
        };
        let dst = if panel == 0 {
            "%r_tma_dst"
        } else {
            let bytes = panel * layout.pitch * view.atom_bytes;
            body.emit(Line::scalar(Alu::AddU32, "%r_window_dst", [vreg_op("%r_tma_dst"), imm(bytes as u64)]));
            "%r_window_dst"
        };
        emit_tma_tile_atoms_rolled(
            body, (dtype, view.swizzle), (view.inner_elems, view.outer_rows, layout.rows, layout.box_rows),
            (dst, "%rd_tma_tmp"), col, at, copy,
        );
    }
}

pub(super) fn box_layout(window: TensorWindow, view: &TmaViewPlan) -> Result<rime_cute::BoxLayout, ScheduleLowerError> {
    let height = window.box_rows.unwrap_or(view.outer_rows);
    // A packed descriptor advances in physical tokens. Its destination
    // advances in logical rows within the same swizzle atom.
    rime_cute::BoxLayout::project(view.outer_rows, height, window.packed, window.packed > 1)
        .ok_or_else(|| ScheduleLowerError::Emit(format!("invalid window {window:?} for {view:?}")))
}

pub(super) fn emit_window_load(
    body: &mut Vec<Line>,
    role: RoleCtx,
    op: usize,
    binding: (&str, TensorWindow, &TmaViewPlan),
    (base, stride, offset, bar, slot, stages, depth): (u32, u32, u32, u32, u32, u32, Option<u8>),
) -> Result<(), ScheduleLowerError> {
    let (_, window, view) = binding;
    let layout = box_layout(window, view)?;
    if let Some(depth) = depth {
        emit_ring_cursor(body, depth, slot, stages, 0, 0);
        body.emit_all([
            Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_rslot"), imm(stride as u64), imm((base + offset) as u64)]),
            Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_tma_dst"), vreg_op("%r_smem")]),
        ]);
        emit_rslot_bar_addr(body, bar);
    } else {
        body.emit_all([
            Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm((base + slot * stride + offset) as u64)]),
            Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem"), imm((bar + slot * 8) as u64)]),
        ]);
    }
    let dtype = match view.data_type {
        crate::codegen::tma::TmaDataType::BFloat16 => MmaDType::Bf16,
        crate::codegen::tma::TmaDataType::Float16 => MmaDType::F16,
        crate::codegen::tma::TmaDataType::Float32 => MmaDType::Tf32,
        dt => return Err(ScheduleLowerError::UnsupportedFeature(format!("window load dtype {dt:?}"))),
    };
    emit_elected_tma_issue(body, "%p_tma", &format!("L_WINDOW_{op}"), role.span.threads == 32, |b| {
        let copy = if window.partition.is_some() {
            super::tma_ring::direct_completion_to_leader(b);
            TmaCopy::PairedLoad("%r_bar")
        } else {
            TmaCopy::Load("%r_bar")
        };
        emit_window(b, binding, copy, dtype, layout);
    });
    Ok(())
}

pub(super) fn emit_window_reduce_panel(
    body: &mut Vec<Line>,
    role: RoleCtx,
    op: usize,
    binding: (&str, TensorWindow, &TmaViewPlan),
    (src, defer): (u32, bool),
) -> Result<(), ScheduleLowerError> {
    let layout = box_layout(binding.1, binding.2)?;
    body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm(src as u64)]));
    emit_elected_tma_issue(body, "%p_tma", &format!("L_WINDOW_{op}"), role.span.threads == 32, |b| {
        emit_window(b, binding, TmaCopy::ReduceAdd, MmaDType::Tf32, layout);
        b.emit(Line::instruction(Typed::BulkCommit));
        if !defer {
            b.emit(Line::instruction(Typed::BulkWait { read: true, pending: 0 }));
        }
    });
    Ok(())
}

pub(super) fn emit_ring_cursor(
    body: &mut Vec<Line>,
    loop_depth: u8,
    offset: u32,
    stages: u32,
    phase_xor: u32,
    sub_lap: u32,
) {
    emit_ring_cursor_spec(
        body,
        RingCursorSpec {
            loop_depth,
            offset,
            stages,
            phase_xor,
            sub_lap,
            outer_k_tiles: 0,
            tracked_cursor: None,
        },
    );
}

fn emit_rslot_bar_addr(body: &mut Vec<Line>, bar_off: u32) {
    body.emit_all([
        Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_rslot"), imm(8), imm(bar_off as u64)]),
        Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), vreg_op("%r_smem")]),
    ]);
}

fn emit_rslot_bar_wait(body: &mut Vec<Line>, bar_off: u32, label: &str) {
    emit_rslot_bar_addr(body, bar_off);
    tb::emit_mbar_wait(body, label, "%p_wait", "%r_bar", crate::codegen::inst::register("%r_rpar"), false);
}

fn emit_rslot_bar_arrive(body: &mut Vec<Line>, bar_off: u32, done_lbl: &str) {
    body.emit_all([
        Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::guarded("%p_l0", true, Typed::Bra { target: done_lbl.to_string() }),
    ]);
    emit_rslot_bar_addr(body, bar_off);
    body.emit_all([
        Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }),
        Line::Label(done_lbl.to_string()),
    ]);
}

fn emit_walk_origin(body: &mut impl crate::codegen::inst::EmitPtx, depth: impl std::fmt::Display, stagger: bool) {
    let index = format!("%rd_lp{depth}");
    body.emit(if stagger {
        Line::scalar(Alu::CvtU64U32, &index, [vreg_op("%r_turn")])
    } else {
        Line::scalar(Alu::MovU64, &index, [imm(0)])
    });
}

fn emit_rslot_u32_addr(body: &mut Vec<Line>) {
    body.emit_all([
        Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op("%r_rslot"), imm(2)]),
        Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_step_a"), vreg_op("%r_smem")]),
    ]);
}

pub(super) fn emit_ring_or_static_smem_addr(
    body: &mut Vec<Line>,
    dst_reg: &str,
    static_off: u32,
    rb: Option<RingBinding>,
) {
    if let Some(binding) = rb
        && binding.dyn_cycle.is_some()
    {
        emit_ring_stage_offset(body, binding, "%r_rstage");
        body.emit_all([
            Line::scalar(Alu::AddU32, dst_reg, [vreg_op("%r_rstage"), imm(binding.static_off as u64)]),
            Line::scalar(Alu::AddU32, dst_reg, [vreg_op(dst_reg), vreg_op("%r_smem")]),
        ]);
    } else {
        let eff = rb.map_or(static_off, |b| b.static_off);
        body.emit(Line::scalar(Alu::AddU32, dst_reg, [vreg_op("%r_smem"), imm(eff as u64)]));
    }
}

pub(crate) fn emit_tmem_row_at(body: &mut impl crate::codegen::inst::EmitPtx, dst: &str, col: u32, add_wg_off: bool) {
    body.emit_all([
        Line::scalar(Alu::AddU32, dst, [vreg_op("%r_tmem_row"), vreg_op("%r_tmem")]),
        Line::scalar(Alu::AddU32, dst, [vreg_op(dst), imm(col as u64)]),
    ]);
    if add_wg_off {
        body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), vreg_op("%r_wg_q_off")]));
    }
}

fn emit_wait_act_empty(
    body: &mut Vec<Line>,
    aux: SparseIndexRing,
    depth: u8,
    skip_lbl: &str,
    wait_lbl: &str,
) {
    body.emit_all([
        Line::scalar(Alu::SetpLtU64, "%p_rskip", [vreg_op(&format!("%rd_lp{depth}")), imm(aux.stages as u64)]),
        Line::guarded("%p_rskip", false, Typed::Bra { target: skip_lbl.to_string() }),
    ]);
    emit_ring_cursor(body, depth, 0, aux.stages, 0, 1);
    emit_rslot_bar_wait(body, aux.act_empty_off, wait_lbl);
    body.emit(Line::Label(skip_lbl.to_string()));
}

fn emit_wait_act_full_kidx(
    body: &mut Vec<Line>,
    aux: SparseIndexRing,
    depth: u8,
    offset_one: bool,
    wait_lbl: &str,
    kidx_reg: &str,
) {
    emit_ring_cursor(body, depth, u32::from(offset_one), aux.stages, 0, 0);
    emit_rslot_bar_wait(body, aux.act_full_off, wait_lbl);
    emit_rslot_u32_addr(body);
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec![kidx_reg.into()], addr: ins::Addr { base: vreg_op("%r_step_a"), offset: (aux.stage_kidx_off) as i64 } }));
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexSlots {
    pub(crate) stage_kv_off: u32,
    pub(crate) s_kv_off: u32,
    pub(crate) slots_off: u32,
}

impl IndexSlots {
    pub(crate) const fn at(base_off: u32) -> Self {
        Self { stage_kv_off: base_off, s_kv_off: base_off + 12, slots_off: base_off + 16 }
    }

}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseIndexRing {
    pub(crate) act_full_off: u32,
    pub(crate) act_empty_off: u32,
    pub(crate) stage_kidx_off: u32,
    pub(crate) q_bits_off: u32,
    pub(crate) stages: u32,
    pub(crate) tile_tokens: u32,
}

impl SparseIndexRing {
    pub(super) fn initialize(self, body: &mut Vec<Line>, readers: u32) {
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_r0", [vreg_op("%r_tid"), imm(0)]),
            Line::guarded("%p_r0", true, Typed::Bra { target: "L_INDEX_INIT_DONE".into() }),
            Line::scalar(Alu::NotPred, "%p_r1", [vreg_op("%p_leader")]),
        ]);
        for st in 0..self.stages {
            body.emit_all([
                Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (self.act_full_off + 8 * st) as i64 }, arrivals: imm(1) }),
                Line::guarded("%p_leader", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (self.act_empty_off + 8 * st) as i64 }, arrivals: imm((readers + 1) as u64) }),
                Line::guarded("%p_r1", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (self.act_empty_off + 8 * st) as i64 }, arrivals: imm(readers as u64) }),
            ]);
        }
        body.emit_all([
            Line::Label("L_INDEX_INIT_DONE".into()),
            Line::instruction(Typed::ProxyFence { cluster: false }),
            Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }),
        ]);
    }

    pub(crate) fn at(base_off: u32, threads: u32, stages: u32, tile_tokens: u32) -> Self {
        let slots_end = base_off + crate::codegen::ir::align_up(16 + 8 * (threads / 32), 16);
        let act_full_off = slots_end;
        let act_empty_off = act_full_off + stages * 8;
        let stage_kidx_off = act_empty_off + stages * 8;
        let q_bits_off = crate::codegen::ir::align_up(stage_kidx_off + stages * 4, 8);
        Self { act_full_off, act_empty_off, stage_kidx_off, q_bits_off, stages, tile_tokens }
    }

    pub(crate) fn required_bytes(threads: u32, stages: u32, tile_tokens: u32) -> u32 {
        let s = Self::at(0, threads, stages, tile_tokens);
        crate::codegen::ir::align_up(s.q_bits_off + stages * tile_tokens * 8, 16)
    }
}

fn emit_tile_bit_test(body: &mut Vec<Line>, spec: &Projected<'_>, kv_reg: &str) {
    let tokens = spec.tile_rows / spec.packed;
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_bt_any", [imm(0)]),
        Line::scalar(Alu::ShrU32, "%r_bt_w0", [vreg_op(kv_reg), imm(5)]),
        Line::scalar(Alu::MulWideU32, "%rd_bt_wstride", [vreg_op("%r_seq_q"), imm(4)]),
    ]);
    for qi in 0..tokens.div_ceil(32) {
        let base_q = qi * 32;
        body.emit(Line::scalar(Alu::AddU32, "%r_bt_q", [vreg_op("%r_q"), vreg_op("%r_lane")]));
        if base_q > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_bt_q", [vreg_op("%r_bt_q"), imm(base_q as u64)]));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_bt_qok", [vreg_op("%r_bt_q"), vreg_op("%r_seq_q")]));
        if (qi + 1) * 32 > tokens {
            body.emit_all([
                Line::scalar(Alu::SetpLtU32, "%p_bt", [vreg_op("%r_lane"), imm((tokens - base_q) as u64)]),
                Line::scalar(Alu::AndPred, "%p_bt_qok", [vreg_op("%p_bt_qok"), vreg_op("%p_bt")]),
            ]);
        }
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_bt_ptr", [vreg_op("%r_bt_w0"), vreg_op("%r_seq_q")]),
            Line::scalar(Alu::CvtU64U32, "%rd_bt_tmp", [vreg_op("%r_bt_q")]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), vreg_op("%rd_bt_tmp")]),
            Line::scalar(Alu::ShlB64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), imm(2)]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), vreg_op("%rd_sf_bits")]),
        ]);
        for w in 0..2u32 {
            body.emit_all([
                Line::scalar(Alu::AddU32, "%r_bt_t", [vreg_op("%r_bt_w0"), imm(w as u64)]),
                Line::scalar(Alu::SetpLtU32, "%p_bt_ld", [vreg_op("%r_bt_t"), vreg_op("%r_sf_words")]),
                Line::scalar(Alu::AndPred, "%p_bt_ld", [vreg_op("%p_bt_ld"), vreg_op("%p_bt_qok")]),
                Line::scalar(Alu::MovU32, "%r_bt_v", [imm(0)]),
                Line::guarded("%p_bt_ld", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bt_v".into()], addr: ins::Addr::from("%rd_bt_ptr") }),
                Line::scalar(Alu::OrB32, "%r_bt_any", [vreg_op("%r_bt_any"), vreg_op("%r_bt_v")]),
            ]);
            if w == 0 {
                body.emit(Line::scalar(Alu::AddU64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), vreg_op("%rd_bt_wstride")]));
            }
        }
    }
    body.emit_all([
        Line::scalar(Alu::SetpNeU32, "%p_bt", [vreg_op("%r_bt_any"), imm(0)]),
        Line::instruction(Typed::VoteBallot { dst: "%r_bt_bal".into(), pred: "%p_bt".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::scalar(Alu::SetpNeU32, "%p_bt", [vreg_op("%r_bt_bal"), imm(0)]),
    ]);
}

fn scan_batch(spec: &Projected<'_>) -> u32 {
    let tile_tokens = spec.tile_rows / spec.packed;
    if spec.group == 1 && tile_tokens < 32 && 32u32.is_multiple_of(tile_tokens) {
        32 / tile_tokens
    } else {
        1
    }
}

fn row_origin(
    body: &mut Vec<Line>, spec: &Projected<'_>, dom: LoopDomain,
) -> Result<(), ScheduleLowerError> {
    let index = if spec.group > 1 {
        super::order::emit_grouped_ordinal(body, "%r_kidx", "%r_bid_bh", "%r_q");
        "%r_q"
    } else {
        "%r_kidx"
    };
    super::order::emit_row_origin(body, dom.walk_order, spec.tile_rows / spec.packed, index, "%r_q");
    spec.effects.apply(body, Site::Group)?;
    Ok(())
}

fn emit_sparse_scan_start(
    body: &mut Vec<Line>,
    dom: LoopDomain,
    spec: &Projected<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) -> Result<(), ScheduleLowerError> {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
    let emit_scan_bits_lane = |body: &mut Vec<Line>, qi: u32| {
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_q_tok"), imm(4)]),
            Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_start"), vreg_op("%rd_sf")]),
            Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bt_lo".into()], addr: ins::Addr::from("%rd_sf_ptr") }),
            Line::scalar(Alu::MaxS32, "%r_bt_lo", [vreg_op("%r_bt_lo"), imm(0)]),
            Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_end"), vreg_op("%rd_sf")]),
            Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bt_hi".into()], addr: ins::Addr::from("%rd_sf_ptr") }),
            Line::scalar(Alu::MaxS32, "%r_bt_hi", [vreg_op("%r_bt_hi"), imm(0)]),
            Line::scalar(Alu::MinU32, "%r_bt_hi", [vreg_op("%r_bt_hi"), vreg_op("%r_seq_kv")]),
        ]);
        match spec.mask {
            TileMask::Full => {}
            TileMask::LowerTriangle => body.emit_all([
                Line::scalar(Alu::AddU32, "%r_step_b", [vreg_op("%r_q_tok"), imm(1)]),
                Line::scalar(Alu::MinU32, "%r_bt_hi", [vreg_op("%r_bt_hi"), vreg_op("%r_step_b")]),
            ]),
            TileMask::LowerBand { width: window_size } => body.emit_all([
                Line::scalar(Alu::AddU32, "%r_step_b", [vreg_op("%r_q_tok"), imm(1)]),
                Line::scalar(Alu::MinU32, "%r_bt_hi", [vreg_op("%r_bt_hi"), vreg_op("%r_step_b")]),
                Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_step_b"), imm(window_size as u64)]),
                Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_step_b"), imm(window_size as u64)]),
                Line::scalar(Alu::SelpU32, "%r_step_a", [imm(0), vreg_op("%r_step_a"), vreg_op("%p_m2")]),
                Line::scalar(Alu::MaxU32, "%r_bt_lo", [vreg_op("%r_bt_lo"), vreg_op("%r_step_a")]),
            ]),
        }
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_bt_ptr", [vreg_op("%r_bt_w0"), vreg_op("%r_seq_q")]),
            Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_q_tok")]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), vreg_op("%rd_sf")]),
            Line::scalar(Alu::ShlB64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), imm(2)]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [vreg_op("%rd_sf_bits"), vreg_op("%rd_bt_ptr")]),
        ]);
        for w in 0..4u32 {
            let (k0_off, k1_off) = (w * 32, (w + 1) * 32);
            body.emit(if k0_off == 0 {
                Line::scalar(Alu::MovU32, "%r_vm_lo", [vreg_op("%r_kv_base")])
            } else {
                Line::scalar(Alu::AddU32, "%r_vm_lo", [vreg_op("%r_kv_base"), imm(k0_off.into())])
            });
            body.emit_all([
                Line::scalar(Alu::AddU32, "%r_vm_hi", [vreg_op("%r_kv_base"), imm(k1_off as u64)]),
                Line::scalar(Alu::MaxU32, "%r_step_a", [vreg_op("%r_bt_lo"), vreg_op("%r_vm_lo")]),
                Line::scalar(Alu::MinU32, "%r_step_b", [vreg_op("%r_bt_hi"), vreg_op("%r_vm_hi")]),
                Line::scalar(Alu::SetpLtU32, "%p_mask", [vreg_op("%r_step_a"), vreg_op("%r_step_b")]),
                Line::scalar(Alu::SubU32, "%r_vm_t", [vreg_op("%r_step_b"), vreg_op("%r_step_a")]),
                Line::scalar(Alu::SelpU32, "%r_vm_t", [vreg_op("%r_vm_t"), imm(1), vreg_op("%p_mask")]),
                Line::scalar(Alu::SubU32, "%r_vm_t", [imm(32), vreg_op("%r_vm_t")]),
                Line::scalar(Alu::ShrU32, "%r_bt_rm", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF)), vreg_op("%r_vm_t")]),
                Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_step_a"), vreg_op("%r_vm_lo")]),
                Line::scalar(Alu::SelpU32, "%r_step_a", [vreg_op("%r_step_a"), imm(0), vreg_op("%p_mask")]),
                Line::scalar(Alu::ShlB32, "%r_bt_rm", [vreg_op("%r_bt_rm"), vreg_op("%r_step_a")]),
                Line::scalar(Alu::SelpU32, "%r_bt_rm", [vreg_op("%r_bt_rm"), imm(0), vreg_op("%p_mask")]),
                Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_bt_w0"), imm(w as u64)]),
                Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_step_a"), vreg_op("%r_sf_words")]),
                Line::scalar(Alu::AndPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
                Line::scalar(Alu::MovU32, "%r_bt_bw", [imm(0)]),
                Line::guarded("%p_m2", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bt_bw".into()], addr: ins::Addr::from("%rd_bt_ptr") }),
                Line::scalar(Alu::AndB32, "%r_bt_bw", [vreg_op("%r_bt_bw"), vreg_op("%r_bt_rm")]),
                Line::scalar(Alu::OrB32, "%r_bt_any", [vreg_op("%r_bt_any"), vreg_op("%r_bt_bw")]),
            ]);
            body.emit(Line::guarded("%p_leader", w >= 2, Typed::Scalar {
                op: Alu::MovU32, dst: format!("%r_bt_s{qi}_{}", w & 1).into(), srcs: vec![vreg_op("%r_bt_bw")],
            }));
            if w < 3 {
                body.emit_all([
                    Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_seq_q"), imm(4)]),
                    Line::scalar(Alu::AddU64, "%rd_bt_ptr", [vreg_op("%rd_bt_ptr"), vreg_op("%rd_sf")]),
                ]);
            }
        }
    };
    body.emit_all([
        Line::scalar(Alu::MovU64, &format!("%rd_lp{depth}"), [imm(0)]),
        Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]),
        Line::scalar(Alu::ShrU32, "%r_bt_w0", [vreg_op("%r_kv_base"), imm(5)]),
        Line::Label(format!("L_LP_{loop_id}")),
        Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_kidx"), vreg_op("%r_tiles")]),
        Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
    ]);
    spec.effects.apply(body, Site::MaskAddress)?;
    body.emit(Line::Label(format!("L_SPARSE_FSCAN_{loop_id}")));
    if batch > 1 {
        body.emit_all([
            Line::scalar(Alu::MadLoU32, "%r_q", [vreg_op("%r_kidx"), imm(tile_tokens as u64), vreg_op("%r_q0")]),
            Line::scalar(Alu::MovU32, "%r_bt_any", [imm(0)]),
            Line::scalar(Alu::MovU32, "%r_bt_s0_0", [imm(0)]),
            Line::scalar(Alu::MovU32, "%r_bt_s0_1", [imm(0)]),
            Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_lane")]),
            Line::scalar(Alu::SetpLtU32, "%p_in_q", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]),
            Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_tiles"), vreg_op("%r_kidx")]),
            Line::scalar(Alu::MulLoU32, "%r_step_a", [vreg_op("%r_step_a"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [vreg_op("%r_lane"), vreg_op("%r_step_a")]),
            Line::scalar(Alu::AndPred, "%p_in_q", [vreg_op("%p_in_q"), vreg_op("%p_bt_ok")]),
            Line::guarded("%p_in_q", true, Typed::Bra { target: format!("L_SPARSE_SCSK_{loop_id}_0") }),
        ]);
        emit_scan_bits_lane(body, 0);
        body.emit(Line::Label(format!("L_SPARSE_SCSK_{loop_id}_0")));
    } else {
        row_origin(body, spec, dom)?;
        body.emit(Line::scalar(Alu::MovU32, "%r_bt_any", [imm(0)]));
        for qi in 0..q_iters {
            let off_q = qi * 32;
            body.emit_all([
                Line::scalar(Alu::MovU32, &format!("%r_bt_s{qi}_0"), [imm(0)]),
                Line::scalar(Alu::MovU32, &format!("%r_bt_s{qi}_1"), [imm(0)]),
                Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_lane"), imm(off_q as u64)]),
                Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_step_a")]),
                Line::scalar(Alu::SetpLtU32, "%p_in_q", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]),
            ]);
            if tile_tokens < (qi + 1) * 32 {
                body.emit_all([
                    Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [vreg_op("%r_step_a"), imm(tile_tokens as u64)]),
                    Line::scalar(Alu::AndPred, "%p_in_q", [vreg_op("%p_in_q"), vreg_op("%p_bt_ok")]),
                ]);
            }
            body.emit(Line::guarded("%p_in_q", true, Typed::Bra { target: format!("L_SPARSE_SCSK_{loop_id}_{qi}") }));
            emit_scan_bits_lane(body, qi);
            body.emit(Line::Label(format!("L_SPARSE_SCSK_{loop_id}_{qi}")));
        }
    }
    body.emit_all([
        Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_bt_any"), imm(0)]),
        Line::instruction(Typed::VoteBallot { dst: "%r_bt_any".into(), pred: "%p_done".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_bt_any"), imm(0)]),
        Line::guarded("%p_done", true, Typed::Bra { target: format!("L_SPARSE_HIT_{loop_id}") }),
        Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(batch as u64)]),
        Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_kidx"), vreg_op("%r_tiles")]),
        Line::guarded("%p_done", false, Typed::Bra { target: format!("L_SPARSE_FSCAN_{loop_id}") }),
        Line::instruction(Typed::Bra { target: format!("L_LPE_{loop_id}") }),
        Line::Label(format!("L_SPARSE_HIT_{loop_id}")),
    ]);
    if batch > 1 {
        let sub_mask = (1u32 << tile_tokens) - 1;
        spec.effects.apply(body, Site::BatchOrigin)?;
        body.emit_all([
            Line::scalar(Alu::MovU32, "%r_bt_lo", [imm(0)]),
            Line::Label(format!("L_SPARSE_SUB_{loop_id}")),
            Line::scalar(Alu::AndB32, "%r_step_a", [vreg_op("%r_bt_any"), imm(sub_mask as u64)]),
            Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_step_a"), imm(0)]),
            Line::guarded("%p_done", false, Typed::Bra { target: format!("L_SPARSE_SUB_SK_{loop_id}") }),
        ]);
    }
    if spec.max_tiles > aux.stages {
        emit_wait_act_empty(body, aux, depth as u8, &format!("L_SPARSE_AE_GO_{loop_id}"), &format!("L_SPARSE_AE_W_{loop_id}"));
    }
    Ok(())
}

pub(super) fn emit_sparse_publish(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    aux: SparseIndexRing,
    op_idx: usize,
    depth: u8,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    emit_ring_cursor(body, depth, 0, aux.stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.emit_all([
        Line::guarded("%p_l0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_kidx")], addr: ins::Addr { base: vreg_op("%r_step_a"), offset: (aux.stage_kidx_off) as i64 } }),
        Line::scalar(Alu::MadLoU32, "%r_qb_addr", [vreg_op("%r_rslot"), imm((tile_tokens * 8) as u64), vreg_op("%r_smem")]),
        Line::scalar(Alu::AddU32, "%r_qb_addr", [vreg_op("%r_qb_addr"), imm(aux.q_bits_off as u64)]),
    ]);
    if batch > 1 {
        body.emit_all([
            Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_lane"), vreg_op("%r_bt_lo")]),
            Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [vreg_op("%r_step_a"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::SelpU32, "%r_step_a", [vreg_op("%r_step_a"), imm(0), vreg_op("%p_bt_ok")]),
            Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op("%r_step_a"), imm(3)]),
            Line::scalar(Alu::AddU32, "%r_qb_addr", [vreg_op("%r_qb_addr"), vreg_op("%r_step_a")]),
            Line::guarded("%p_bt_ok", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_bt_s0_0"), vreg_op("%r_bt_s0_1")], addr: ins::Addr::from("%r_qb_addr") }),
        ]);
    } else {
        body.emit_all([
            Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op("%r_lane"), imm(3)]),
            Line::scalar(Alu::AddU32, "%r_qb_addr", [vreg_op("%r_qb_addr"), vreg_op("%r_step_a")]),
        ]);
        for qi in 0..tile_tokens.div_ceil(32) {
            let off_q = qi * 32;
            if tile_tokens < (qi + 1) * 32 {
                body.emit_all([
                    Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_lane"), imm(off_q as u64)]),
                    Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [vreg_op("%r_step_a"), imm(tile_tokens as u64)]),
                    Line::guarded("%p_bt_ok", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op(&format!("%r_bt_s{qi}_0")), vreg_op(&format!("%r_bt_s{qi}_1"))], addr: ins::Addr { base: vreg_op("%r_qb_addr"), offset: (off_q * 8) as i64 } }),
                ]);
            } else {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op(&format!("%r_bt_s{qi}_0")), vreg_op(&format!("%r_bt_s{qi}_1"))], addr: ins::Addr { base: vreg_op("%r_qb_addr"), offset: (off_q * 8) as i64 } }));
            }
        }
    }
    emit_rslot_bar_arrive(body, aux.act_full_off, &format!("L_SPARSE_AF_D_{op_idx}"));
}

fn emit_sparse_scan_end(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_lp{depth}"), [vreg_op(&format!("%rd_lp{depth}")), imm(1)]));
    if batch > 1 {
        body.emit(Line::Label(format!("L_SPARSE_SUB_SK_{loop_id}")));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]));
    if batch > 1 {
        body.emit_all([
            Line::scalar(Alu::AddU32, "%r_q", [vreg_op("%r_q"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::AddU32, "%r_bt_lo", [vreg_op("%r_bt_lo"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::ShrU32, "%r_bt_any", [vreg_op("%r_bt_any"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_bt_lo"), imm(32)]),
            Line::guarded("%p_done", false, Typed::Bra { target: format!("L_SPARSE_SUB_{loop_id}") }),
        ]);
    }
    body.emit_all([
        Line::instruction(Typed::Bra { target: format!("L_LP_{loop_id}") }),
        Line::Label(format!("L_LPE_{loop_id}")),
    ]);
    for s_idx in 0..2u32 {
        if spec.max_tiles.saturating_add(s_idx) >= aux.stages {
            emit_wait_act_empty(body, aux, depth as u8, &format!("L_SPARSE_SENT_{loop_id}_{s_idx}"), &format!("L_SPARSE_SAE_{loop_id}_{s_idx}"));
        }
        emit_ring_cursor(body, depth as u8, 0, aux.stages, 0, 0);
        emit_rslot_u32_addr(body);
        body.emit_all([
            Line::scalar(Alu::MovU32, "%r_step_b", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_l0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_step_b")], addr: ins::Addr { base: vreg_op("%r_step_a"), offset: (aux.stage_kidx_off) as i64 } }),
        ]);
        emit_rslot_bar_arrive(body, aux.act_full_off, &format!("L_SPARSE_SENTD_{loop_id}_{s_idx}"));
        if s_idx == 0 {
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_lp{depth}"), [vreg_op(&format!("%rd_lp{depth}")), imm(1)]));
        }
    }
}

pub(crate) fn emit_sparse_mma_probe(
    body: &mut Vec<Line>,
    aux: SparseIndexRing,
    depth: u8,
    offset_one: bool,
    on_end_lbl: &str,
    tag: &str,
) {
    emit_wait_act_full_kidx(body, aux, depth, offset_one, &format!("L_SPARSE_MAF_{tag}"), "%r_step_b");
    if offset_one {
        body.emit_all([
            Line::scalar(Alu::SetpNeU32, "%p_has_next", [vreg_op("%r_step_b"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_has_next", true, Typed::Bra { target: on_end_lbl.to_string() }),
        ]);
    } else {
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_step_b"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_done", false, Typed::Bra { target: on_end_lbl.to_string() }),
        ]);
    }
    emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_MAE_{tag}"));
}

pub(super) fn emit_loop_start(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    dom: LoopDomain,
    (role_kind, role_threads, is_sparse_scanner): (RoleKind, u32, bool),
    sparse_aux: Option<SparseIndexRing>,
    (loop_id, depth): (usize, u32),
) -> Result<(), ScheduleLowerError> {
    if dom.ping_pong_wgs && dom.sparse.is_some() {
        let aux = sparse_aux.ok_or_else(|| ScheduleLowerError::Emit("missing sparse index ring".into()))?;
        if is_sparse_scanner {
            return emit_sparse_scan_start(body, dom, spec, aux, loop_id, depth);
        }
        let is_comp = role_kind == RoleKind::Consumer && role_threads == 256;
        emit_walk_origin(body, depth, is_comp);
        body.emit(Line::Label(format!("L_LP_{loop_id}")));
        emit_wait_act_full_kidx(body, aux, depth as u8, false, &format!("L_SPARSE_{}_{loop_id}", if is_comp { "CAF" } else { "PAF" }), "%r_kidx");
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_kidx"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
        ]);
        if is_comp {
            let half_tokens = aux.tile_tokens / 2;
            let head_mask = if spec.packed == 32 { 0xFFFF_FFFFu32 } else { (1u32 << spec.packed) - 1 };
            body.emit_all([
                Line::scalar(Alu::MadLoU32, "%r_qb_addr", [vreg_op("%r_rslot"), imm((aux.tile_tokens * 8) as u64), vreg_op("%r_smem")]),
                Line::scalar(Alu::AddU32, "%r_qb_addr", [vreg_op("%r_qb_addr"), imm(aux.q_bits_off as u64)]),
                Line::scalar(Alu::MadLoU32, "%r_qb_addr", [vreg_op("%r_half"), imm((half_tokens * 8) as u64), vreg_op("%r_qb_addr")]),
                Line::scalar(Alu::AddU32, "%r_qb_addr", [vreg_op("%r_qb_addr"), vreg_op("%r_kv_woff")]),
                Line::scalar(Alu::MovU32, "%r_vm0", [imm(0)]),
            ]);
            if half_tokens <= 8 {
                for t in 0..half_tokens {
                    body.emit_all([
                        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_vm_t".into()], addr: ins::Addr { base: vreg_op("%r_qb_addr"), offset: (t * 8) as i64 } }),
                        Line::scalar(Alu::AndB32, "%r_vm_t", [vreg_op("%r_vm_t"), vreg_op("%r_kv_bit")]),
                        Line::scalar(Alu::SetpNeU32, "%p_mask", [vreg_op("%r_vm_t"), imm(0)]),
                        Line::guarded("%p_mask", false, Typed::Scalar { op: Alu::OrB32, dst: "%r_vm0".into(), srcs: vec![vreg_op("%r_vm0"), imm((head_mask << (t * spec.packed)) as u64)] }),
                    ]);
                }
            } else {
                let l_sv = format!("L_SPARSE_SV_{loop_id}");
                body.emit_all([
                    Line::scalar(Alu::MovU32, "%r_vm_lo", [imm(0)]),
                    Line::scalar(Alu::MovU32, "%r_vm_hi", [imm(head_mask as u64)]),
                    Line::Label(l_sv.to_string()),
                    Line::instruction(Typed::NoUnroll),
                    Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_vm_t".into()], addr: ins::Addr::from("%r_qb_addr") }),
                    Line::scalar(Alu::AndB32, "%r_vm_t", [vreg_op("%r_vm_t"), vreg_op("%r_kv_bit")]),
                    Line::scalar(Alu::SetpNeU32, "%p_mask", [vreg_op("%r_vm_t"), imm(0)]),
                    Line::guarded("%p_mask", false, Typed::Scalar { op: Alu::OrB32, dst: "%r_vm0".into(), srcs: vec![vreg_op("%r_vm0"), vreg_op("%r_vm_hi")] }),
                    Line::scalar(Alu::AddU32, "%r_qb_addr", [vreg_op("%r_qb_addr"), imm(8)]),
                    Line::scalar(Alu::ShlB32, "%r_vm_hi", [vreg_op("%r_vm_hi"), imm(spec.packed as u64)]),
                    Line::scalar(Alu::AddU32, "%r_vm_lo", [vreg_op("%r_vm_lo"), imm(1)]),
                    Line::scalar(Alu::SetpLtU32, "%p_mask", [vreg_op("%r_vm_lo"), imm(half_tokens as u64)]),
                    Line::guarded("%p_mask", false, Typed::Bra { target: l_sv.to_string() }),
                ]);
            }
            body.emit_all([
                Line::scalar(Alu::SelpU32, "%r_vm0", [vreg_op("%r_vm0"), imm(0), vreg_op("%p_in_kv")]),
                Line::scalar(Alu::SetpEqU32, "%p_vm", [vreg_op("%r_vm0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
                Line::instruction(Typed::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
                Line::scalar(Alu::SetpEqU32, "%p_vm", [vreg_op("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            ]);
            emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_CAE_{loop_id}"));
        } else {
            emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_PAE_{loop_id}"));
            row_origin(body, spec, dom)?;
        }
        return Ok(());
    }
    emit_walk_origin(body, depth, dom.ping_pong_wgs && role_kind == RoleKind::Consumer && role_threads == 256);
    if dom.sparse.is_some() {
        if role_kind == RoleKind::Producer {
            body.emit_all([
                Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]),
                Line::Label(format!("L_LP_{loop_id}")),
                Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_kidx"), vreg_op("%r_tiles")]),
                Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
                Line::scalar(Alu::MadLoU32, "%r_kv_base", [vreg_op("%r_kidx"), imm(dom.tile_step as u64), vreg_op("%r_q0")]),
            ]);
            emit_tile_bit_test(body, spec, "%r_kv_base");
            body.emit(Line::guarded("%p_bt", true, Typed::Bra { target: format!("L_LP_CONT_{loop_id}") }));
        } else {
            body.emit(Line::Label(format!("L_LP_{loop_id}")));
        }
        return Ok(());
    }
    body.emit_all([
        Line::Label(format!("L_LP_{loop_id}")),
        Line::scalar(Alu::CvtU32U64, "%r_kidx", [vreg_op(&format!("%rd_lp{depth}"))]),
        Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_kidx"), vreg_op("%r_tiles")]),
        Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
    ]);
    if spec.walk_columns {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kv_base", [vreg_op("%r_kidx"), imm(dom.tile_step as u64), vreg_op("%r_q0")]));
    } else {
        row_origin(body, spec, dom)?;
    }
    Ok(())
}

pub(super) fn emit_loop_end(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    dom: LoopDomain,
    (role_kind, role_threads, is_sparse_scanner): (RoleKind, u32, bool),
    sparse_aux: Option<SparseIndexRing>,
    (loop_id, depth): (usize, u32),
    sparse_prod_sentinel: Option<(u32, u32, u32, u32)>,
) -> Result<(), ScheduleLowerError> {
    if dom.ping_pong_wgs && dom.sparse.is_some() && is_sparse_scanner {
        emit_sparse_scan_end(body, spec, sparse_aux.ok_or_else(|| ScheduleLowerError::Emit("missing sparse index ring".into()))?, loop_id, depth);
        return Ok(());
    }
    let step = if dom.ping_pong_wgs && role_kind == RoleKind::Consumer && role_threads == 256 { 2 } else { 1 };
    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_lp{depth}"), [vreg_op(&format!("%rd_lp{depth}")), imm(step as u64)]));
    if !dom.ping_pong_wgs && dom.sparse.is_some() && role_kind == RoleKind::Producer {
        body.emit_all([
            Line::Label(format!("L_LP_CONT_{loop_id}")),
            Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]),
        ]);
    }
    body.emit_all([
        Line::instruction(Typed::Bra { target: format!("L_LP_{loop_id}") }),
        Line::Label(format!("L_LPE_{loop_id}")),
    ]);
    if !dom.ping_pong_wgs
        && dom.sparse.is_some()
        && role_kind == RoleKind::Producer
        && let Some((stages, k_full_off, k_empty_off, aux_off)) = sparse_prod_sentinel
    {
        let aux = IndexSlots::at(aux_off);
        let (l_sent_go, l_sent_done) = (format!("L_SENT_GO_{loop_id}"), format!("L_SENT_DONE_{loop_id}"));
        if spec.max_tiles >= stages {
            body.emit_all([
                Line::scalar(Alu::SetpLtU64, "%p_rskip", [vreg_op(&format!("%rd_lp{depth}")), imm(stages as u64)]),
                Line::guarded("%p_rskip", false, Typed::Bra { target: l_sent_go.to_string() }),
            ]);
            emit_ring_cursor(body, depth as u8, 0, stages, 0, 1);
            emit_rslot_bar_wait(body, k_empty_off, &format!("L_SENT_W_{loop_id}"));
            body.emit(Line::Label(l_sent_go.to_string()));
        }
        emit_ring_cursor(body, depth as u8, 0, stages, 0, 0);
        body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: l_sent_done.to_string() }));
        emit_rslot_u32_addr(body);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))], addr: ins::Addr { base: vreg_op("%r_step_a"), offset: (aux.stage_kv_off) as i64 } }));
        emit_rslot_bar_addr(body, k_full_off);
        body.emit_all([
            Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }),
            Line::Label(l_sent_done.to_string()),
        ]);
    }
    Ok(())
}

pub(crate) fn emit_index_publish(body: &mut Vec<Line>, depth: u8, stages: u32, aux_off: u32) {
    let aux = IndexSlots::at(aux_off);
    emit_ring_cursor(body, depth, 0, stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.emit_all([
        Line::guarded("%p_l0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_kv_base")], addr: ins::Addr { base: vreg_op("%r_step_a"), offset: (aux.stage_kv_off) as i64 } }),
        Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
    ]);
}

pub(crate) fn emit_index_handoff(
    body: &mut Vec<Line>,
    (op_idx, loop_id, depth, stages): (usize, usize, u8, u32),
    aux_off: u32,
    (s_full_off, dp_full_off): (u32, u32),
) {
    let aux = IndexSlots::at(aux_off);
    let l_go = format!("L_SP_MMA_GO_{op_idx}");
    emit_ring_cursor(body, depth, 0, stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_kv_base".into()], addr: ins::Addr { base: vreg_op("%r_step_a"), offset: (aux.stage_kv_off) as i64 } }),
        Line::guarded("%p_mma", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_kv_base")], addr: ins::Addr { base: vreg_op("%r_smem"), offset: (aux.s_kv_off) as i64 } }),
        Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::guarded("%p_mma", false, Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: vreg_op("%r_smem"), offset: s_full_off as i64 }, expect_tx: None }),
        Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_kv_base"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        Line::guarded("%p_done", true, Typed::Bra { target: l_go.to_string() }),
        Line::guarded("%p_mma", false, Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: vreg_op("%r_smem"), offset: s_full_off as i64 }, expect_tx: None }),
        Line::guarded("%p_mma", false, Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: vreg_op("%r_smem"), offset: dp_full_off as i64 }, expect_tx: None }),
        Line::instruction(Typed::Bra { target: format!("L_LPE_{loop_id}") }),
        Line::Label(l_go.to_string()),
    ]);
}

pub(crate) fn emit_index_test(body: &mut Vec<Line>, loop_id: usize, aux_off: u32) {
    let aux = IndexSlots::at(aux_off);
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_kv_base".into()], addr: ins::Addr { base: vreg_op("%r_smem"), offset: (aux.s_kv_off) as i64 } }),
        Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_kv_base"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
    ]);
}

/// Issues back-to-back `tcgen05.ld.sync.aligned.32x32b.x{32,16,8,4}.b32` loads of `count` FP32
/// columns (multiple of 4) into `{bank}{bank_off}..{bank}{bank_off + count - 1}` without waiting.
pub(crate) fn emit_tmem_ld_issue_at(
    body: &mut impl crate::codegen::inst::EmitPtx,
    tmem_row: &str,
    col_base: u32,
    count: u32,
    (bank, bank_off): (&str, u32),
) {
    let mut off = 0u32;
    while off < count {
        let step = if count - off >= 32 {
            32
        } else if count - off >= 16 {
            16
        } else if count - off >= 8 {
            8
        } else {
            4
        };
        let regs: Vec<String> = (0..step).map(|i| format!("{bank}{}", bank_off + off + i)).collect();
        let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
        body.emit(Line::scalar(Alu::AddU32, "%r_tmem_col", [vreg_op(tmem_row), imm((col_base + off) as u64)]));
        cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &reg_refs, "%r_tmem_col");
        off += step;
    }
}

/// Issues one `tcgen05.st.sync.aligned.32x32b.x{count}.b32` store of `{bank}0..{count-1}` to `tmem_row + col_base`.
pub(crate) fn emit_tmem_st_at(body: &mut impl crate::codegen::inst::EmitPtx, tmem_row: &str, col_base: u32, count: u32, bank: &str) {
    let regs: Vec<String> = (0..count).map(|i| format!("{bank}{i}")).collect();
    let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
    body.emit(Line::scalar(Alu::AddU32, "%r_tmem_col", [vreg_op(tmem_row), imm(col_base as u64)]));
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &reg_refs);
}

/// Generic 2-bank double-buffered TMEM drain over arbitrary chunk descriptors `chunks`:
/// overlaps `issue_chunk(i + 1)` into `banks[(i + 1) % 2]` with `emit_chunk(i)` on `banks[i % 2]`,
/// issues both final chunks before one `tcgen05.wait::ld`, and returns the index right after that
/// final wait (before the final 1–2 chunks' stores) so TMEM release satisfies `ReleaseBeforeStore`.
/// When `acc_pred` is `Some(acc)` and `!acc`, skips all TMEM loads, converges before `drained` so
/// barriers/dealloc stay uniform, then runs `emit_zero` after `drained`.
pub(crate) fn emit_tmem_double_buf_drain_chunks<C, B: crate::codegen::inst::EmitPtx>(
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
        body.emit(Line::guarded(&acc, true, Typed::Bra { target: format!("L_TMEM_SKIP_LD_{tag}") }));
    }
    let double = chunks.len() >= 2;
    if double {
        issue_chunk(body, &chunks[0], banks[0]);
        for i in 0..chunks.len() - 2 {
            cute::emit_tcgen05_wait_ld(body);
            issue_chunk(body, &chunks[i + 1], banks[(i + 1) % 2]);
            emit_chunk(body, &chunks[i], banks[i % 2], i as u32);
        }
        let last = chunks.len() - 1;
        issue_chunk(body, &chunks[last], banks[last % 2]);
        cute::emit_tcgen05_wait_ld(body);
    } else {
        issue_chunk(body, &chunks[0], banks[0]);
        cute::emit_tcgen05_wait_ld(body);
    }
    if acc_pred.is_some() {
        body.emit(Line::Label(format!("L_TMEM_SKIP_LD_{tag}")));
    }
    let drained = body.position();
    let done_lbl = format!("L_TMEM_DONE_{tag}");
    if let Some(acc) = acc_pred {
        body.emit(Line::guarded(&acc, true, Typed::Bra { target: format!("L_TMEM_ZERO_{tag}") }));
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
        body.emit(Line::instruction(Typed::Bra { target: done_lbl.to_string() }));
        body.emit(Line::Label(format!("L_TMEM_ZERO_{tag}")));
        emit_zero(body, &done_lbl);
        body.emit(Line::Label(done_lbl.to_string()));
    }
    Some(drained)
}

pub(crate) fn emit_tmem_double_buf_drain<B: crate::codegen::inst::EmitPtx>(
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
        let step = if rem >= 32 && max_step >= 32 {
            32
        } else if rem >= 16 && max_step >= 16 {
            16
        } else if rem >= 8 && max_step >= 8 {
            8
        } else {
            4
        };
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

pub(crate) fn emit_warp_all_visible(body: &mut impl crate::codegen::inst::EmitPtx) {
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_vm_t", [vreg_op("%r_vm0"), vreg_op("%r_vm1")]),
        Line::scalar(Alu::SetpEqU32, "%p_vm", [vreg_op("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        Line::instruction(Typed::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::scalar(Alu::SetpEqU32, "%p_vm", [vreg_op("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
    ]);
}

/// Normalizes absent LSE (`-inf`, from a fully masked row or all-`-inf` additive bias) once at load to `+inf` so
/// `s - lse` yields `-inf` (`ex2 = 0`) rather than `(-inf) - (-inf) = NaN`.
pub(crate) fn emit_normalize_lse(body: &mut impl crate::codegen::inst::EmitPtx, lse_reg: &str, pred: &str) {
    body.emit_all([
        Line::scalar(Alu::SetpEqF32, pred, [vreg_op(lse_reg), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]),
        Line::guarded(pred, false, Typed::Scalar { op: Alu::NegF32, dst: lse_reg.into(), srcs: vec![vreg_op(lse_reg)] }),
    ]);
}

pub(crate) fn lanes_of_four(bank: &str, first: u32) -> String {
    let lanes: Vec<String> = (first..first + 4).map(|i| format!("{bank}{i}")).collect();
    format!("{{{}}}", lanes.join(", "))
}

pub(crate) fn emit_softcap_from_z_f32(
    body: &mut impl crate::codegen::inst::EmitPtx,
    z_reg: &str,
    score_out_reg: &str,
    cap_log2e_reg: &str,
    dcap_out_reg: Option<&str>,
    exact: bool,
) {
    if !exact {
        body.emit(Line::scalar(Alu::TanhF32, "%f_t", [vreg_op(z_reg)]));
        // Rounded on its own (`.rn`), so that no subtraction of the LSE fuses into it.
        body.emit(Line::scalar(Alu::MulRnF32, score_out_reg, [vreg_op("%f_t"), vreg_op(cap_log2e_reg)]));
        if let Some(dcap) = dcap_out_reg {
            body.emit(Line::scalar(Alu::AbsF32, "%f_tmp", [vreg_op(z_reg)]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xc038aa3b))])); // -2 * log2(e)
            body.emit(Line::scalar(Alu::Ex2FtzF32, "%f_sc_e", [vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_sc_den", [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))])); // 1 + e ∈ [1, 2]
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [vreg_op("%f_sc_den")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [vreg_op(&dcap), vreg_op("%f_tmp")]));
        }
    } else {
        let c1 = ((-1.0_f64 / 3.0_f64) as f32).to_bits();
        let c2 = ((2.0_f64 / 15.0_f64) as f32).to_bits();
        let c3 = ((-17.0_f64 / 315.0_f64) as f32).to_bits();
        let c4 = ((62.0_f64 / 2835.0_f64) as f32).to_bits();
        let c5 = ((-1382.0_f64 / 155925.0_f64) as f32).to_bits();
        body.emit(Line::scalar(Alu::AbsF32, "%f_tmp", [vreg_op(z_reg)]));
        body.emit(Line::scalar(Alu::MulF32, "%f_sc_e", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xc038aa3b))])); // -2 * log2(e) * |z|
        body.emit(Line::scalar(Alu::Ex2F32, "%f_sc_e", [vreg_op("%f_sc_e")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sc_den", [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))])); // 1 + e ∈ [1, 2]
        body.emit(Line::scalar(Alu::DivF32, "%f_sc_den", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sc_den")])); // 1 / (1 + e)
        if let Some(dcap) = dcap_out_reg {
            body.emit(Line::scalar(Alu::MulF32, "%f_t", [vreg_op("%f_sc_den"), vreg_op("%f_sc_den")]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [vreg_op("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [vreg_op(&dcap), vreg_op("%f_t")]));
        }
        body.emit(Line::scalar(Alu::SubF32, "%f_sc_e", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sc_e")])); // 1 - e
        body.emit(Line::scalar(Alu::MulF32, "%f_t", [vreg_op("%f_sc_e"), vreg_op("%f_sc_den")])); // exp-branch tanh(|z|)
        // Small-|z| (< 0.375) odd Taylor polynomial: a + a^3 * P(a^2), avoiding 1 - e cancellation.
        let coeff = |bits| ins::Operand::Imm(ins::Imm::F32(bits));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_sc_e", [vreg_op("%f_tmp"), vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::FmaF32, "%f_sc_den", [vreg_op("%f_sc_e"), coeff(c5), coeff(c4)]));
        for c in [c3, c2, c1] {
            body.emit(Line::scalar(Alu::FmaF32, "%f_sc_den", [vreg_op("%f_sc_den"), vreg_op("%f_sc_e"), coeff(c)]));
        }
        body.emit_all([
            Line::scalar(Alu::MulRnF32, "%f_sc_e", [vreg_op("%f_tmp"), vreg_op("%f_sc_e")]),
            Line::scalar(Alu::FmaF32, "%f_sc_den", [vreg_op("%f_sc_e"), vreg_op("%f_sc_den"), vreg_op("%f_tmp")]),
            Line::scalar(Alu::SetpLtF32, "%p_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x3ec00000))]),
            Line::scalar(Alu::SelpF32, "%f_t", [vreg_op("%f_sc_den"), vreg_op("%f_t"), vreg_op("%p_tmp")]),
            Line::scalar(Alu::SetpLtF32, "%p_tmp", [vreg_op(z_reg), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
            Line::scalar(Alu::NegF32, "%f_tmp", [vreg_op("%f_t")]),
            Line::scalar(Alu::SelpF32, "%f_t", [vreg_op("%f_tmp"), vreg_op("%f_t"), vreg_op("%p_tmp")]),
            Line::scalar(Alu::MulRnF32, score_out_reg, [vreg_op("%f_t"), vreg_op(cap_log2e_reg)]),
        ]);
    }
}

pub(crate) fn emit_stats_row_offset(body: &mut impl crate::codegen::inst::EmitPtx, (bh, tok): (&str, &str), tmp: &str) {
    body.emit_all([
        Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(&bh), vreg_op("%r_seq_q")]),
        Line::scalar(Alu::CvtU64U32, tmp, [vreg_op(&tok)]),
        Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op(tmp)]),
        Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]),
    ]);
}

/// Move one tensor row per lane. SMEM panel pitch follows the view's
/// swizzle span. Each TMEM instruction stops at the next physical gap.
pub(super) fn emit_tensor_panel(
    body: &mut Vec<Line>, (view, matrix): (&TensorView, Option<super::product::Matrix>), slice: &TmemSlice,
    (offset, second, ring): (u32, Option<u32>, Option<RingBinding>),
    span: super::RoleSpan, stage: bool, registers: &mut u32,
) -> Result<(), ScheduleLowerError> {
    let [rows, _] = view.shape[..] else {
        return Err(ScheduleLowerError::Emit("tensor panels require a matrix".into()));
    };
    let rows = rows as u32;
    let row_bytes = (view.bytes() / u64::from(rows)) as u32;
    let (pitch, swizzle) = matrix.map_or((row_bytes, rime_cute::Swizzle::NONE), |m| m.panel());
    let ring_step = ring.and_then(|b| b.dyn_cycle).map_or(0, |(_, _, bytes, _, _)| bytes);
    let address_bits = pitch | offset | second.unwrap_or(0) | ring_step;
    if rows * (1 + u32::from(second.is_some())) != span.threads || span.threads != 128
        || !row_bytes.is_multiple_of(pitch) || !address_bits.is_multiple_of(4)
    {
        return Err(ScheduleLowerError::Emit("tensor panel shape does not cover one warpgroup".into()));
    }
    super::emit_role_local_tid(body, span, "%r_i");
    slice.emit_base(body, span);
    if let Some(other) = second {
        body.emit_all([
            Line::instruction(Typed::ProxyFence { cluster: false }),
            Line::scalar(Alu::SetpGeU32, "%p_tchk", [vreg_op("%r_i"), imm(rows as u64)]),
            Line::scalar(Alu::SelpU32, "%r_saddr", [imm(other as u64), imm(offset as u64), vreg_op("%p_tchk")]),
            Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_smem")]),
            Line::guarded("%p_tchk", false, Typed::Scalar { op: Alu::SubU32, dst: "%r_i".into(), srcs: vec![vreg_op("%r_i"), imm(rows as u64)] }),
        ]);
    } else {
        emit_ring_or_static_smem_addr(body, "%r_saddr", offset, ring);
    }
    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(pitch as u64), vreg_op("%r_saddr")]));
    let mask = ((1u32 << swizzle.bits()) - 1) << swizzle.base();
    body.emit(Line::scalar(Alu::ShrU32, "%r_col", [vreg_op("%r_saddr"), imm(swizzle.shift() as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_col", [vreg_op("%r_col"), imm(mask as u64)]));
    let mut word = 0;
    while word < row_bytes / 4 {
        let pos = word * 4;
        let atom = pos / pitch;
        let in_atom = pos % pitch;
        let physical = slice.physical_col(word);
        let mut count = 1;
        while count < 32 && (count * 8 <= pitch - in_atom)
            && slice.physical_col(word + count * 2 - 1) == physical + count * 2 - 1
        {
            count *= 2;
        }
        *registers = (*registers).max(count);
        let regs: Vec<_> = (0..count).map(|i| format!("%b_tst{i}")).collect();
        let values: Vec<_> = regs.iter().map(String::as_str).collect();
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), imm((physical - slice.start) as u64)]));
        if !stage {
            cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &values, "%r_idx");
            cute::emit_tcgen05_wait_ld(body);
        }
        // A short physical run can leave the following vector at a
        // non-vector boundary, even when both row origins are aligned.
        let alignment = 1 << (address_bits | in_atom).trailing_zeros();
        let vector = count.min(4).min(alignment / 4);
        for i in (0..count).step_by(vector as usize) {
            let off = in_atom + i * 4;
            body.emit_all([
                Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_col"), imm(off as u64)]),
                Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_saddr"), vreg_op("%r_tmp")]),
            ]);
            let addr = ("%r_tmp", atom * pitch * rows).into();
            let data = &values[i as usize..(i + vector) as usize];
            let space = ins::Space::Shared;
            let ty = PtxTy::B32;
            body.emit(Line::instruction(if stage {
                Typed::Load { space, ty, addr, dst: data.iter().copied().map(Into::into).collect() }
            } else {
                Typed::Store { space, ty, addr, src: data.iter().copied().map(vreg_op).collect() }
            }));
        }
        if stage {
            cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_idx", &values);
            cute::emit_tcgen05_wait_st(body);
        }
        word += count;
    }
    Ok(())
}

/// The four m8n8 matrices issued by a warp transpose into two
/// eight-row strips. Compute their lane address from the role's local
/// warp and the SMEM destination's shape.
pub(super) fn emit_transpose(
    body: &mut Vec<Line>, src: &TensorView, (offset, ring): (u32, Option<RingBinding>),
    role: RoleCtx, sub_wg: Option<u8>,
) {
    let groups = if sub_wg.is_some() { 1 } else { role.span.threads / 128 };
    let columns = if src.shape[0] == 64 { groups } else { 1 };
    let width = src.shape[1] as u32 / columns;
    let bank = format!("%r_rv{}_", src.id);
    if src.dtype == rime_schedule::ir::ScalarDType::F32 {
        super::softmax::emit_pack_bf16_quads(body, width, &format!("%f_rv{}_", src.id), &bank);
    }
    emit_ring_or_static_smem_addr(body, "%r_saddr", offset, ring);
    super::emit_role_local_tid(body, role.span, "%r_i");
    if groups > 1 {
        body.emit_all([
            Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_i"), imm(7)]),
            Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_tmp"), imm((width * 128) as u64), vreg_op("%r_saddr")]),
        ]);
    }
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_i"), imm(7)]),
        Line::scalar(Alu::AndB32, "%r_row", [vreg_op("%r_i"), imm(16)]),
        Line::scalar(Alu::ShrU32, "%r_row", [vreg_op("%r_row"), imm(1)]),
        Line::scalar(Alu::OrB32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_tmp")]),
        Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(4)]),
        Line::scalar(Alu::AndB32, "%r_col", [vreg_op("%r_i"), imm(8)]),
        Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_col"), imm(1)]),
        Line::scalar(Alu::AndB32, "%r_off", [vreg_op("%r_i"), imm(96)]),
        Line::scalar(Alu::OrB32, "%r_col", [vreg_op("%r_col"), vreg_op("%r_off")]),
        Line::scalar(Alu::XorB32, "%r_col", [vreg_op("%r_col"), vreg_op("%r_tmp")]),
        Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_row"), imm(128), vreg_op("%r_col")]),
        Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_saddr"), vreg_op("%r_off")]),
    ]);
    for strip in 0..width / 16 {
        let regs: [String; 4] = std::array::from_fn(|k| format!("{bank}{}", strip * 4 + k as u32));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_off"), imm((strip * 16 * 128) as u64)]));
        cute::emit_stmatrix(body, CopyAtom::StMatrix { matrices: 4, transpose: true }, "%r_tmp", &[&regs[0], &regs[1], &regs[2], &regs[3]]);
    }
}

pub(super) fn emit_copy(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    (map, op_idx, role_ctx, sub_wg): (FragmentMap, usize, RoleCtx, Option<u8>),
    (src_v, dst_v, cta_group): (&TensorView, &TensorView, u8),
    (src_smem_off, dst_smem_off, dst_ring): (Option<u32>, Option<u32>, Option<RingBinding>),
    (tmem_slice, loop_depth_for_acc): (Option<&TmemSlice>, Option<usize>),
) -> Result<Option<usize>, ScheduleLowerError> {
    use MemorySpace::{Gmem, Smem, Reg, Tmem};
    let head_cols = u32::try_from(*src_v.shape.last()
        .ok_or_else(|| ScheduleLowerError::Emit("missing fragment axis".into()))?)
        .map_err(|_| ScheduleLowerError::Emit("fragment axis exceeds PTX address width".into()))?;
    let req_tmem = |msg: &str| tmem_slice.map(|s| s.start).ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    let req_off = |off: Option<u32>, msg: &str| off.ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    match (src_v.space, dst_v.space, map) {
        (Tmem, Smem, FragmentMap::RowXor) => {
            let src_col = req_tmem("fragment requires TMEM src slice")?;
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            body.emit(match loop_depth_for_acc {
                Some(d) => Line::scalar(Alu::SetpNeU64, "%p_acc_dq", [vreg_op(&format!("%rd_lp{d}")), imm(0)]),
                None => Line::scalar(Alu::SetpEqU32, "%p_acc_dq", [vreg_op("%r_tid"), vreg_op("%r_tid")]),
            });
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            emit_tmem_row_at(body, "%r_tmem_dq_row", src_col, false);
            body.emit_all([
                Line::scalar(Alu::AddU32, "%r_go_stage", [vreg_op("%r_smem"), imm(dst_off as u64)]),
                Line::scalar(Alu::MadLoU32, "%r_go_row0", [vreg_op("%r_local_q"), imm((4 * head_cols) as u64), vreg_op("%r_go_stage")]),
                Line::scalar(Alu::AndB32, "%r_swz", [vreg_op("%r_local_q"), imm(7)]),
                Line::scalar(Alu::ShlB32, "%r_swz", [vreg_op("%r_swz"), imm(4)]),
            ]);
            let _ = emit_tmem_double_buf_drain(
                body, "%r_tmem_dq_row", (0, head_cols, 32), [("%f_s", 0), ("%f_dp", 0)], (Some("%p_acc_dq"), &format!("TDQ_EP_{op_idx}")),
                |b, col_base, step, (bank, off), _| {
                    for c in (0..step).step_by(4) {
                        b.emit_all([
                            Line::scalar(Alu::XorB32, "%r_go_t", [vreg_op("%r_swz"), imm((4 * (col_base + c)).into())]),
                            Line::scalar(Alu::AddU32, "%r_go_t", [vreg_op("%r_go_row0"), vreg_op("%r_go_t")]),
                            Line::instruction(Typed::Store {
                                space: ins::Space::Shared, ty: PtxTy::F32, addr: "%r_go_t".into(),
                                src: (0..4).map(|i| ins::Operand::Reg(format!("{bank}{}", off + c + i).into())).collect(),
                            }),
                        ]);
                    }
                },
                |b, _| {
                    for c in 0..4 {
                        b.emit(Line::scalar(Alu::MovF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0))]));
                    }
                    for col in (0..head_cols).step_by(4) {
                        b.emit_all([
                            Line::scalar(Alu::XorB32, "%r_go_t", [vreg_op("%r_swz"), imm((4 * col) as u64)]),
                            Line::scalar(Alu::AddU32, "%r_go_t", [vreg_op("%r_go_row0"), vreg_op("%r_go_t")]),
                            Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_s0"), vreg_op("%f_s1"), vreg_op("%f_s2"), vreg_op("%f_s3")], addr: ins::Addr::from("%r_go_t") }),
                        ]);
                    }
                },
            );
        }
        (Smem, Gmem, _) => {
            let src_off = req_off(src_smem_off, "fragment requires SMEM src offset")?;
            body.emit(Line::scalar(Alu::AddU32, "%r_go_stage", [vreg_op("%r_smem"), imm(src_off as u64)]));
            let source = FragmentSource::Shared { barrier: role_ctx.idx + 1, threads: role_ctx.span.threads };
            return spec.effects.apply(body, Site::Store { op: op_idx, view: dst_v.id, source });
        }
        (Gmem, Smem, FragmentMap::InterleaveRows { offset: q_row_offset }) => {
            emit_ring_or_static_smem_addr(body, "%r_st_addr", dst_smem_off.unwrap_or(0), dst_ring);
            if q_row_offset != 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_q_half", [vreg_op("%r_q"), imm(q_row_offset as u64)]));
            }
            spec.effects.apply(body, Site::Interleave(op_idx))?;
        }
        (Gmem, Smem, FragmentMap::Negate { normalize_infinity }) => {
            let base_reg = format!("%rd_input{}", src_v.id);
            let chunks = src_v.shape[0] as u32 / 32;
            for chunk in 0..chunks {
                body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_lane")]));
                if chunk > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q_tok"), imm((chunk * 32) as u64)]));
                }
                body.emit_all([
                    Line::scalar(Alu::SetpLtU32, "%p_in_q", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]),
                    Line::scalar(Alu::MovF32, &format!("%f_st_v{chunk}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                    Line::guarded("%p_in_q", true, Typed::Bra { target: format!("L_ST_{op_idx}_SK_{chunk}") }),
                ]);
                emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
                body.emit_all([
                    Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&base_reg), vreg_op("%rd_off")]),
                    Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_st_v{chunk}").into()], addr: ins::Addr::from("%rd_ptr") }),
                    Line::Label(format!("L_ST_{op_idx}_SK_{chunk}")),
                ]);
            }
            for chunk in 0..chunks {
                if normalize_infinity {
                    emit_normalize_lse(body, &format!("%f_st_v{chunk}"), "%p_m2");
                }
                body.emit(Line::scalar(Alu::NegF32, &format!("%f_st_v{chunk}"), [vreg_op(&format!("%f_st_v{chunk}"))]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op("%r_lane"), imm(2)]));
            emit_ring_or_static_smem_addr(body, "%r_st_addr", dst_smem_off.unwrap_or(0), dst_ring);
            body.emit(Line::scalar(Alu::AddU32, "%r_st_addr", [vreg_op("%r_st_addr"), vreg_op("%r_step_a")]));
            for chunk in 0..chunks {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_st_v{chunk}"))], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (chunk * 128) as i64 } }));
            }
        }
        (Tmem, Gmem, _) => {
            let column = req_tmem("missing global drain source")?;
            let source = FragmentSource::Tensor { column, group: cta_group, depth: loop_depth_for_acc };
            return spec.effects.apply(body, Site::Store { op: op_idx, view: dst_v.id, source });
        }
        (Reg, Smem, FragmentMap::Identity) => {
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            let src_bank = format!("%f_rv{}_", src_v.id);
            let (dst_rows, dst_cols) = (dst_v.shape[0] as u32, dst_v.shape[1] as u32);
            body.emit_all([
                Line::instruction(Typed::ProxyFence { cluster: false }),
                Line::scalar(Alu::AddU32, "%r_dq_addr", [vreg_op("%r_smem"), imm(dst_off as u64)]),
            ]);
            let groups = if sub_wg.is_none() && dst_rows == 64 { role_ctx.span.threads / 128 } else { 1 };
            let width = dst_cols / groups;
            if groups > 1 {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_dq_addr", [vreg_op("%r_wg_idx"), imm((width * dst_rows * 4) as u64), vreg_op("%r_dq_addr")]));
            }
            tb::emit_panel_slice(body, (&src_bank, "%r_dq_addr"), (dst_rows, 0, width, 0),
                (128, crate::codegen::ir::SwizzleMode::B128), (false, false));
        }
        (Reg, Gmem, _) => return spec.effects.apply(body, Site::Store {
            op: op_idx, view: dst_v.id, source: FragmentSource::Registers(src_v.id),
        }),
        _ => return Err(ScheduleLowerError::Emit(format!("invalid fragment transfer {map:?}"))),
    }
    Ok(None)
}
