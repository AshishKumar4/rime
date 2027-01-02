//! Tensor-coordinate projection and physical fragment operations.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as reg, immediate as imm, EmitPtx as _};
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
    Origin,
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
        &mut self, site: Site, lines: Vec<String>, release: Option<usize>,
    ) -> Result<(), ScheduleLowerError> {
        use crate::codegen::inst::parse_ptx_body;
        let (before, after) = lines.split_at_checked(release.unwrap_or(lines.len()))
            .ok_or_else(|| ScheduleLowerError::Emit(format!("release outside {site:?}")))?;
        let mut ops = parse_ptx_body(before).map_err(ScheduleLowerError::Emit)?;
        let release = release.map(|_| ops.len());
        ops.extend(parse_ptx_body(after).map_err(ScheduleLowerError::Emit)?);
        if self.blocks.insert(site, (ops, release)).is_some() {
            return Err(ScheduleLowerError::Emit(format!("repeated binding for {site:?}")));
        }
        Ok(())
    }

    pub(super) fn apply(&self, body: &mut Vec<String>, site: Site) -> Result<Option<usize>, ScheduleLowerError> {
        let (ops, release) = self.blocks.get(&site)
            .ok_or_else(|| ScheduleLowerError::Emit(format!("missing binding for {site:?}")))?;
        let start = body.len();
        body.extend(ops.iter().map(ToString::to_string));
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
    body: &mut Vec<String>,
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
        body.push(format!("mul.lo.u32 %r_window_col, %r_rank, {};", view.inner_elems));
        Some(("%r_window_col", "%r_tma_col"))
    } else if window.offset[1] != 0 {
        body.push(format!("mov.u32 %r_window_col, {};", window.offset[1]));
        Some(("%r_window_col", "%r_tma_col"))
    } else {
        None
    };
    for panel in 0..layout.panels {
        let offset = window.offset[0] + panel * layout.rows;
        let mut row = origin;
        if offset != 0 {
            body.push(format!("add.u32 %r_window_row, {row}, {offset};"));
            row = "%r_window_row";
        }
        if window.partition == Some(Partition::Rows) {
            body.push(format!("mad.lo.u32 %r_window_row, %r_rank, {}, {row};", layout.rows));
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
            body.push(format!("add.u32 %r_window_dst, %r_tma_dst, {bytes};"));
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
    body: &mut Vec<String>,
    role: RoleCtx,
    op: usize,
    binding: (&str, TensorWindow, &TmaViewPlan),
    (base, stride, offset, bar, slot, stages, depth): (u32, u32, u32, u32, u32, u32, Option<u8>),
) -> Result<(), ScheduleLowerError> {
    let (_, window, view) = binding;
    let layout = box_layout(window, view)?;
    if let Some(depth) = depth {
        emit_ring_cursor(body, depth, slot, stages, 0, 0);
        body.extend([
            format!("mad.lo.u32 %r_tma_dst, %r_rslot, {stride}, {};", base + offset),
            "add.u32 %r_tma_dst, %r_tma_dst, %r_smem;".into(),
        ]);
        emit_rslot_bar_addr(body, bar);
    } else {
        body.emit_all([
            Line::scalar(Alu::AddU32, "%r_tma_dst", [reg("%r_smem"), imm((base + slot * stride + offset) as u64)]),
            Line::scalar(Alu::AddU32, "%r_bar", [reg("%r_smem"), imm((bar + slot * 8) as u64)]),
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
    body: &mut Vec<String>,
    role: RoleCtx,
    op: usize,
    binding: (&str, TensorWindow, &TmaViewPlan),
    (src, defer): (u32, bool),
) -> Result<(), ScheduleLowerError> {
    let layout = box_layout(binding.1, binding.2)?;
    body.push(format!("add.u32 %r_tma_dst, %r_smem, {src};"));
    emit_elected_tma_issue(body, "%p_tma", &format!("L_WINDOW_{op}"), role.span.threads == 32, |b| {
        emit_window(b, binding, TmaCopy::ReduceAdd, MmaDType::Tf32, layout);
        b.push("cp.async.bulk.commit_group;".into());
        if !defer {
            b.push("cp.async.bulk.wait_group.read 0;".into());
        }
    });
    Ok(())
}

pub(super) fn emit_ring_cursor(
    body: &mut Vec<String>,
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

fn emit_rslot_bar_addr(body: &mut Vec<String>, bar_off: u32) {
    body.extend([
        format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_off};"),
        "add.u32 %r_bar, %r_bar, %r_smem;".into(),
    ]);
}

fn emit_rslot_bar_wait(body: &mut Vec<String>, bar_off: u32, label: &str) {
    emit_rslot_bar_addr(body, bar_off);
    tb::emit_mbar_wait(body, label, "%p_wait", "%r_bar", crate::codegen::inst::register("%r_rpar"), false);
}

fn emit_rslot_bar_arrive(body: &mut Vec<String>, bar_off: u32, done_lbl: &str) {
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

fn emit_rslot_u32_addr(body: &mut Vec<String>) {
    body.emit_all([
        Line::scalar(Alu::ShlB32, "%r_step_a", [reg("%r_rslot"), imm(2)]),
        Line::scalar(Alu::AddU32, "%r_step_a", [reg("%r_step_a"), reg("%r_smem")]),
    ]);
}

pub(super) fn emit_ring_or_static_smem_addr(
    body: &mut Vec<String>,
    dst_reg: &str,
    static_off: u32,
    rb: Option<RingBinding>,
) {
    if let Some(binding) = rb
        && binding.dyn_cycle.is_some()
    {
        emit_ring_stage_offset(body, binding, "%r_rstage");
        body.extend([
            format!("add.u32 {dst_reg}, %r_rstage, {};", binding.static_off),
            format!("add.u32 {dst_reg}, {dst_reg}, %r_smem;"),
        ]);
    } else {
        let eff = rb.map_or(static_off, |b| b.static_off);
        body.push(format!("add.u32 {dst_reg}, %r_smem, {eff};"));
    }
}

pub(crate) fn emit_tmem_row_at(body: &mut Vec<String>, dst: &str, col: u32, add_wg_off: bool) {
    body.extend([format!("add.u32 {dst}, %r_tmem_row, %r_tmem;"), format!("add.u32 {dst}, {dst}, {col};")]);
    if add_wg_off {
        body.emit(Line::scalar(Alu::AddU32, dst, [reg(dst), reg("%r_wg_q_off")]));
    }
}

fn emit_wait_act_empty(
    body: &mut Vec<String>,
    aux: SparseIndexRing,
    depth: u8,
    skip_lbl: &str,
    wait_lbl: &str,
) {
    body.extend([
        format!("setp.lt.u64 %p_rskip, %rd_lp{depth}, {};", aux.stages),
        format!("@%p_rskip bra {skip_lbl};"),
    ]);
    emit_ring_cursor(body, depth, 0, aux.stages, 0, 1);
    emit_rslot_bar_wait(body, aux.act_empty_off, wait_lbl);
    body.emit(Line::Label(skip_lbl.to_string()));
}

fn emit_wait_act_full_kidx(
    body: &mut Vec<String>,
    aux: SparseIndexRing,
    depth: u8,
    offset_one: bool,
    wait_lbl: &str,
    kidx_reg: &str,
) {
    emit_ring_cursor(body, depth, u32::from(offset_one), aux.stages, 0, 0);
    emit_rslot_bar_wait(body, aux.act_full_off, wait_lbl);
    emit_rslot_u32_addr(body);
    body.push(format!("ld.shared.u32 {kidx_reg}, [%r_step_a + {}];", aux.stage_kidx_off));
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
    pub(super) fn initialize(self, body: &mut Vec<String>, readers: u32) {
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_r0", [reg("%r_tid"), imm(0)]),
            Line::guarded("%p_r0", true, Typed::Bra { target: "L_INDEX_INIT_DONE".into() }),
            Line::scalar(Alu::NotPred, "%p_r1", [reg("%p_leader")]),
        ]);
        for st in 0..self.stages {
            body.extend([
                format!("mbarrier.init.shared::cta.b64 [%r_smem + {}], 1;", self.act_full_off + 8 * st),
                format!("@%p_leader mbarrier.init.shared::cta.b64 [%r_smem + {}], {};", self.act_empty_off + 8 * st, readers + 1),
                format!("@%p_r1 mbarrier.init.shared::cta.b64 [%r_smem + {}], {readers};", self.act_empty_off + 8 * st),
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

fn emit_tile_bit_test(body: &mut Vec<String>, spec: &Projected<'_>, kv_reg: &str) {
    let tokens = spec.tile_rows / spec.packed;
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_bt_any", [imm(0)]),
        Line::scalar(Alu::ShrU32, "%r_bt_w0", [reg(kv_reg), imm(5)]),
        Line::scalar(Alu::MulWideU32, "%rd_bt_wstride", [reg("%r_seq_q"), imm(4)]),
    ]);
    for qi in 0..tokens.div_ceil(32) {
        let base_q = qi * 32;
        body.emit(Line::scalar(Alu::AddU32, "%r_bt_q", [reg("%r_q"), reg("%r_lane")]));
        if base_q > 0 {
            body.push(format!("add.u32 %r_bt_q, %r_bt_q, {base_q};"));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_bt_qok", [reg("%r_bt_q"), reg("%r_seq_q")]));
        if (qi + 1) * 32 > tokens {
            body.emit_all([
                Line::scalar(Alu::SetpLtU32, "%p_bt", [reg("%r_lane"), imm((tokens - base_q) as u64)]),
                Line::scalar(Alu::AndPred, "%p_bt_qok", [reg("%p_bt_qok"), reg("%p_bt")]),
            ]);
        }
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_bt_ptr", [reg("%r_bt_w0"), reg("%r_seq_q")]),
            Line::scalar(Alu::CvtU64U32, "%rd_bt_tmp", [reg("%r_bt_q")]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), reg("%rd_bt_tmp")]),
            Line::scalar(Alu::ShlB64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), imm(2)]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), reg("%rd_sf_bits")]),
        ]);
        for w in 0..2u32 {
            body.extend([
                if w == 0 { "mov.u32 %r_bt_t, %r_bt_w0;".into() } else { "add.u32 %r_bt_t, %r_bt_w0, 1;".into() },
                "setp.lt.u32 %p_bt_ld, %r_bt_t, %r_sf_words;".into(),
                "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
                "mov.u32 %r_bt_v, 0;".into(),
                "@%p_bt_ld ld.global.u32 %r_bt_v, [%rd_bt_ptr];".into(),
                "or.b32 %r_bt_any, %r_bt_any, %r_bt_v;".into(),
            ]);
            if w == 0 {
                body.emit(Line::scalar(Alu::AddU64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), reg("%rd_bt_wstride")]));
            }
        }
    }
    body.emit_all([
        Line::scalar(Alu::SetpNeU32, "%p_bt", [reg("%r_bt_any"), imm(0)]),
        Line::instruction(Typed::VoteBallot { dst: "%r_bt_bal".into(), pred: "%p_bt".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::scalar(Alu::SetpNeU32, "%p_bt", [reg("%r_bt_bal"), imm(0)]),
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

fn emit_sparse_scan_start(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) -> Result<(), ScheduleLowerError> {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
    let emit_scan_bits_lane = |body: &mut Vec<String>, qi: u32| {
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_sf", [reg("%r_q_tok"), imm(4)]),
            Line::scalar(Alu::AddU64, "%rd_sf_ptr", [reg("%rd_sf_start"), reg("%rd_sf")]),
            Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bt_lo".into()], addr: ins::Addr::from("%rd_sf_ptr") }),
            Line::scalar(Alu::MaxS32, "%r_bt_lo", [reg("%r_bt_lo"), imm(0)]),
            Line::scalar(Alu::AddU64, "%rd_sf_ptr", [reg("%rd_sf_end"), reg("%rd_sf")]),
            Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bt_hi".into()], addr: ins::Addr::from("%rd_sf_ptr") }),
            Line::scalar(Alu::MaxS32, "%r_bt_hi", [reg("%r_bt_hi"), imm(0)]),
            Line::scalar(Alu::MinU32, "%r_bt_hi", [reg("%r_bt_hi"), reg("%r_seq_kv")]),
        ]);
        match spec.mask {
            TileMask::Full => {}
            TileMask::LowerTriangle => body.emit_all([
                Line::scalar(Alu::AddU32, "%r_step_b", [reg("%r_q_tok"), imm(1)]),
                Line::scalar(Alu::MinU32, "%r_bt_hi", [reg("%r_bt_hi"), reg("%r_step_b")]),
            ]),
            TileMask::LowerBand { width: window_size } => body.extend([
                "add.u32 %r_step_b, %r_q_tok, 1;".into(),
                "min.u32 %r_bt_hi, %r_bt_hi, %r_step_b;".into(),
                format!("sub.u32 %r_step_a, %r_step_b, {window_size};"),
                format!("setp.lt.u32 %p_m2, %r_step_b, {window_size};"),
                "selp.u32 %r_step_a, 0, %r_step_a, %p_m2;".into(),
                "max.u32 %r_bt_lo, %r_bt_lo, %r_step_a;".into(),
            ]),
        }
        body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_bt_ptr", [reg("%r_bt_w0"), reg("%r_seq_q")]),
            Line::scalar(Alu::CvtU64U32, "%rd_sf", [reg("%r_q_tok")]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), reg("%rd_sf")]),
            Line::scalar(Alu::ShlB64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), imm(2)]),
            Line::scalar(Alu::AddU64, "%rd_bt_ptr", [reg("%rd_sf_bits"), reg("%rd_bt_ptr")]),
        ]);
        for w in 0..4u32 {
            let (k0_off, k1_off) = (w * 32, (w + 1) * 32);
            body.push(if k0_off == 0 {
                "mov.u32 %r_vm_lo, %r_kv_base;".into()
            } else {
                format!("add.u32 %r_vm_lo, %r_kv_base, {k0_off};")
            });
            body.extend([
                format!("add.u32 %r_vm_hi, %r_kv_base, {k1_off};"),
                "max.u32 %r_step_a, %r_bt_lo, %r_vm_lo;".into(),
                "min.u32 %r_step_b, %r_bt_hi, %r_vm_hi;".into(),
                "setp.lt.u32 %p_mask, %r_step_a, %r_step_b;".into(),
                "sub.u32 %r_vm_t, %r_step_b, %r_step_a;".into(),
                "selp.u32 %r_vm_t, %r_vm_t, 1, %p_mask;".into(),
                "sub.u32 %r_vm_t, 32, %r_vm_t;".into(),
                "shr.u32 %r_bt_rm, 0xFFFFFFFF, %r_vm_t;".into(),
                "sub.u32 %r_step_a, %r_step_a, %r_vm_lo;".into(),
                "selp.u32 %r_step_a, %r_step_a, 0, %p_mask;".into(),
                "shl.b32 %r_bt_rm, %r_bt_rm, %r_step_a;".into(),
                "selp.u32 %r_bt_rm, %r_bt_rm, 0, %p_mask;".into(),
                format!("add.u32 %r_step_a, %r_bt_w0, {w};"),
                "setp.lt.u32 %p_m2, %r_step_a, %r_sf_words;".into(),
                "and.pred %p_m2, %p_m2, %p_mask;".into(),
                "mov.u32 %r_bt_bw, 0;".into(),
                "@%p_m2 ld.global.u32 %r_bt_bw, [%rd_bt_ptr];".into(),
                "and.b32 %r_bt_bw, %r_bt_bw, %r_bt_rm;".into(),
                "or.b32 %r_bt_any, %r_bt_any, %r_bt_bw;".into(),
                format!("@{} mov.u32 %r_bt_s{qi}_{}, %r_bt_bw;", if w < 2 { "%p_leader" } else { "!%p_leader" }, w & 1),
            ]);
            if w < 3 {
                body.emit_all([
                    Line::scalar(Alu::MulWideU32, "%rd_sf", [reg("%r_seq_q"), imm(4)]),
                    Line::scalar(Alu::AddU64, "%rd_bt_ptr", [reg("%rd_bt_ptr"), reg("%rd_sf")]),
                ]);
            }
        }
    };
    body.emit_all([
        Line::scalar(Alu::MovU64, &format!("%rd_lp{depth}"), [imm(0)]),
        Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]),
        Line::scalar(Alu::ShrU32, "%r_bt_w0", [reg("%r_kv_base"), imm(5)]),
        Line::Label(format!("L_LP_{loop_id}")),
        Line::scalar(Alu::SetpGeU32, "%p_done", [reg("%r_kidx"), reg("%r_tiles")]),
        Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
    ]);
    spec.effects.apply(body, Site::MaskAddress)?;
    body.emit(Line::Label(format!("L_SPARSE_FSCAN_{loop_id}")));
    if batch > 1 {
        body.emit_all([
            Line::scalar(Alu::MadLoU32, "%r_q", [reg("%r_kidx"), imm(tile_tokens as u64), reg("%r_q0")]),
            Line::scalar(Alu::MovU32, "%r_bt_any", [imm(0)]),
            Line::scalar(Alu::MovU32, "%r_bt_s0_0", [imm(0)]),
            Line::scalar(Alu::MovU32, "%r_bt_s0_1", [imm(0)]),
            Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q"), reg("%r_lane")]),
            Line::scalar(Alu::SetpLtU32, "%p_in_q", [reg("%r_q_tok"), reg("%r_seq_q")]),
            Line::scalar(Alu::SubU32, "%r_step_a", [reg("%r_tiles"), reg("%r_kidx")]),
            Line::scalar(Alu::MulLoU32, "%r_step_a", [reg("%r_step_a"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [reg("%r_lane"), reg("%r_step_a")]),
            Line::scalar(Alu::AndPred, "%p_in_q", [reg("%p_in_q"), reg("%p_bt_ok")]),
            Line::guarded("%p_in_q", true, Typed::Bra { target: format!("L_SPARSE_SCSK_{loop_id}_0") }),
        ]);
        emit_scan_bits_lane(body, 0);
        body.emit(Line::Label(format!("L_SPARSE_SCSK_{loop_id}_0")));
    } else {
        spec.effects.apply(body, Site::Origin)?;
        body.emit(Line::scalar(Alu::MovU32, "%r_bt_any", [imm(0)]));
        for qi in 0..q_iters {
            let off_q = qi * 32;
            body.extend([
                format!("mov.u32 %r_bt_s{qi}_0, 0;"),
                format!("mov.u32 %r_bt_s{qi}_1, 0;"),
                if off_q == 0 { "mov.u32 %r_step_a, %r_lane;".into() } else { format!("add.u32 %r_step_a, %r_lane, {off_q};") },
                "add.u32 %r_q_tok, %r_q, %r_step_a;".into(),
                "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            ]);
            if tile_tokens < (qi + 1) * 32 {
                body.emit_all([
                    Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [reg("%r_step_a"), imm(tile_tokens as u64)]),
                    Line::scalar(Alu::AndPred, "%p_in_q", [reg("%p_in_q"), reg("%p_bt_ok")]),
                ]);
            }
            body.emit(Line::guarded("%p_in_q", true, Typed::Bra { target: format!("L_SPARSE_SCSK_{loop_id}_{qi}") }));
            emit_scan_bits_lane(body, qi);
            body.emit(Line::Label(format!("L_SPARSE_SCSK_{loop_id}_{qi}")));
        }
    }
    body.extend([
        "setp.ne.u32 %p_done, %r_bt_any, 0;".into(),
        "vote.sync.ballot.b32 %r_bt_any, %p_done, 0xffffffff;".into(),
        "setp.eq.u32 %p_done, %r_bt_any, 0;".into(),
        format!("@!%p_done bra L_SPARSE_HIT_{loop_id};"),
        format!("add.u32 %r_kidx, %r_kidx, {batch};"),
        "setp.lt.u32 %p_done, %r_kidx, %r_tiles;".into(),
        format!("@%p_done bra L_SPARSE_FSCAN_{loop_id};"),
        format!("bra L_LPE_{loop_id};"),
        format!("L_SPARSE_HIT_{loop_id}:"),
    ]);
    if batch > 1 {
        let sub_mask = (1u32 << tile_tokens) - 1;
        spec.effects.apply(body, Site::BatchOrigin)?;
        body.extend([
            "mov.u32 %r_bt_lo, 0;".into(),
            format!("L_SPARSE_SUB_{loop_id}:"),
            format!("and.b32 %r_step_a, %r_bt_any, 0x{sub_mask:X};"),
            "setp.eq.u32 %p_done, %r_step_a, 0;".into(),
            format!("@%p_done bra L_SPARSE_SUB_SK_{loop_id};"),
        ]);
    }
    if spec.max_tiles > aux.stages {
        emit_wait_act_empty(body, aux, depth as u8, &format!("L_SPARSE_AE_GO_{loop_id}"), &format!("L_SPARSE_AE_W_{loop_id}"));
    }
    Ok(())
}

pub(super) fn emit_sparse_publish(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
    aux: SparseIndexRing,
    op_idx: usize,
    depth: u8,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    emit_ring_cursor(body, depth, 0, aux.stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.extend([
        format!("@%p_l0 st.shared.u32 [%r_step_a + {}], %r_kidx;", aux.stage_kidx_off),
        format!("mad.lo.u32 %r_qb_addr, %r_rslot, {}, %r_smem;", tile_tokens * 8),
        format!("add.u32 %r_qb_addr, %r_qb_addr, {};", aux.q_bits_off),
    ]);
    if batch > 1 {
        body.emit_all([
            Line::scalar(Alu::SubU32, "%r_step_a", [reg("%r_lane"), reg("%r_bt_lo")]),
            Line::scalar(Alu::SetpLtU32, "%p_bt_ok", [reg("%r_step_a"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::SelpU32, "%r_step_a", [reg("%r_step_a"), imm(0), reg("%p_bt_ok")]),
            Line::scalar(Alu::ShlB32, "%r_step_a", [reg("%r_step_a"), imm(3)]),
            Line::scalar(Alu::AddU32, "%r_qb_addr", [reg("%r_qb_addr"), reg("%r_step_a")]),
            Line::guarded("%p_bt_ok", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![reg("%r_bt_s0_0"), reg("%r_bt_s0_1")], addr: ins::Addr::from("%r_qb_addr") }),
        ]);
    } else {
        body.emit_all([
            Line::scalar(Alu::ShlB32, "%r_step_a", [reg("%r_lane"), imm(3)]),
            Line::scalar(Alu::AddU32, "%r_qb_addr", [reg("%r_qb_addr"), reg("%r_step_a")]),
        ]);
        for qi in 0..tile_tokens.div_ceil(32) {
            let off_q = qi * 32;
            if tile_tokens < (qi + 1) * 32 {
                body.extend([
                    format!("add.u32 %r_step_a, %r_lane, {off_q};"),
                    format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
                    format!("@%p_bt_ok st.shared.v2.u32 [%r_qb_addr + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};", off_q * 8),
                ]);
            } else {
                body.push(format!("st.shared.v2.u32 [%r_qb_addr + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};", off_q * 8));
            }
        }
    }
    emit_rslot_bar_arrive(body, aux.act_full_off, &format!("L_SPARSE_AF_D_{op_idx}"));
}

fn emit_sparse_scan_end(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    body.emit(Line::scalar(Alu::AddU64, &format!("%rd_lp{depth}"), [reg(&format!("%rd_lp{depth}")), imm(1)]));
    if batch > 1 {
        body.emit(Line::Label(format!("L_SPARSE_SUB_SK_{loop_id}")));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [reg("%r_kidx"), imm(1)]));
    if batch > 1 {
        body.emit_all([
            Line::scalar(Alu::AddU32, "%r_q", [reg("%r_q"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::AddU32, "%r_bt_lo", [reg("%r_bt_lo"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::ShrU32, "%r_bt_any", [reg("%r_bt_any"), imm(tile_tokens as u64)]),
            Line::scalar(Alu::SetpLtU32, "%p_done", [reg("%r_bt_lo"), imm(32)]),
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
        body.extend([
            "mov.u32 %r_step_b, 0xFFFFFFFF;".into(),
            format!("@%p_l0 st.shared.u32 [%r_step_a + {}], %r_step_b;", aux.stage_kidx_off),
        ]);
        emit_rslot_bar_arrive(body, aux.act_full_off, &format!("L_SPARSE_SENTD_{loop_id}_{s_idx}"));
        if s_idx == 0 {
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_lp{depth}"), [reg(&format!("%rd_lp{depth}")), imm(1)]));
        }
    }
}

pub(crate) fn emit_sparse_mma_probe(
    body: &mut Vec<String>,
    aux: SparseIndexRing,
    depth: u8,
    offset_one: bool,
    on_end_lbl: &str,
    tag: &str,
) {
    emit_wait_act_full_kidx(body, aux, depth, offset_one, &format!("L_SPARSE_MAF_{tag}"), "%r_step_b");
    if offset_one {
        body.emit_all([
            Line::scalar(Alu::SetpNeU32, "%p_has_next", [reg("%r_step_b"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_has_next", true, Typed::Bra { target: on_end_lbl.to_string() }),
        ]);
    } else {
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_done", [reg("%r_step_b"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_done", false, Typed::Bra { target: on_end_lbl.to_string() }),
        ]);
    }
    emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_MAE_{tag}"));
}

pub(super) fn emit_loop_start(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
    dom: LoopDomain,
    (role_kind, role_threads, is_sparse_scanner): (RoleKind, u32, bool),
    sparse_aux: Option<SparseIndexRing>,
    (loop_id, depth): (usize, u32),
) -> Result<(), ScheduleLowerError> {
    if dom.ping_pong_wgs && dom.sparse.is_some() {
        let aux = sparse_aux.ok_or_else(|| ScheduleLowerError::Emit("missing sparse index ring".into()))?;
        if is_sparse_scanner {
            return emit_sparse_scan_start(body, spec, aux, loop_id, depth);
        }
        let is_comp = role_kind == RoleKind::Consumer && role_threads == 256;
        body.extend([
            if is_comp { format!("cvt.u64.u32 %rd_lp{depth}, %r_turn;") } else { format!("mov.u64 %rd_lp{depth}, 0;") },
            format!("L_LP_{loop_id}:"),
        ]);
        emit_wait_act_full_kidx(body, aux, depth as u8, false, &format!("L_SPARSE_{}_{loop_id}", if is_comp { "CAF" } else { "PAF" }), "%r_kidx");
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_done", [reg("%r_kidx"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
        ]);
        if is_comp {
            let half_tokens = aux.tile_tokens / 2;
            let head_mask = if spec.packed == 32 { 0xFFFF_FFFFu32 } else { (1u32 << spec.packed) - 1 };
            body.extend([
                format!("mad.lo.u32 %r_qb_addr, %r_rslot, {}, %r_smem;", aux.tile_tokens * 8),
                format!("add.u32 %r_qb_addr, %r_qb_addr, {};", aux.q_bits_off),
                format!("mad.lo.u32 %r_qb_addr, %r_half, {}, %r_qb_addr;", half_tokens * 8),
                "add.u32 %r_qb_addr, %r_qb_addr, %r_kv_woff;".into(),
                "mov.u32 %r_vm0, 0;".into(),
            ]);
            if half_tokens <= 8 {
                for t in 0..half_tokens {
                    body.extend([
                        format!("ld.shared.u32 %r_vm_t, [%r_qb_addr + {}];", t * 8),
                        "and.b32 %r_vm_t, %r_vm_t, %r_kv_bit;".into(),
                        "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                        format!("@%p_mask or.b32 %r_vm0, %r_vm0, 0x{:08X};", head_mask << (t * spec.packed)),
                    ]);
                }
            } else {
                let l_sv = format!("L_SPARSE_SV_{loop_id}");
                body.extend([
                    "mov.u32 %r_vm_lo, 0;".into(),
                    format!("mov.u32 %r_vm_hi, 0x{head_mask:08X};"),
                    format!("{l_sv}:"),
                    ".pragma \"nounroll\";".into(),
                    "ld.shared.u32 %r_vm_t, [%r_qb_addr];".into(),
                    "and.b32 %r_vm_t, %r_vm_t, %r_kv_bit;".into(),
                    "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                    "@%p_mask or.b32 %r_vm0, %r_vm0, %r_vm_hi;".into(),
                    "add.u32 %r_qb_addr, %r_qb_addr, 8;".into(),
                    format!("shl.b32 %r_vm_hi, %r_vm_hi, {};", spec.packed),
                    "add.u32 %r_vm_lo, %r_vm_lo, 1;".into(),
                    format!("setp.lt.u32 %p_mask, %r_vm_lo, {half_tokens};"),
                    format!("@%p_mask bra {l_sv};"),
                ]);
            }
            body.emit_all([
                Line::scalar(Alu::SelpU32, "%r_vm0", [reg("%r_vm0"), imm(0), reg("%p_in_kv")]),
                Line::scalar(Alu::SetpEqU32, "%p_vm", [reg("%r_vm0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
                Line::instruction(Typed::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
                Line::scalar(Alu::SetpEqU32, "%p_vm", [reg("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            ]);
            emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_CAE_{loop_id}"));
        } else {
            emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_PAE_{loop_id}"));
            spec.effects.apply(body, Site::Origin)?;
        }
        return Ok(());
    }
    body.push(if dom.ping_pong_wgs && role_kind == RoleKind::Consumer && role_threads == 256 {
        format!("cvt.u64.u32 %rd_lp{depth}, %r_turn;")
    } else {
        format!("mov.u64 %rd_lp{depth}, 0;")
    });
    if dom.sparse.is_some() {
        if role_kind == RoleKind::Producer {
            body.extend([
                "mov.u32 %r_kidx, 0;".into(),
                format!("L_LP_{loop_id}:"),
                "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
                format!("@%p_done bra L_LPE_{loop_id};"),
                format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", dom.tile_step),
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
        Line::scalar(Alu::CvtU32U64, "%r_kidx", [reg(&format!("%rd_lp{depth}"))]),
        Line::scalar(Alu::SetpGeU32, "%p_done", [reg("%r_kidx"), reg("%r_tiles")]),
        Line::guarded("%p_done", false, Typed::Bra { target: format!("L_LPE_{loop_id}") }),
    ]);
    if spec.walk_columns {
        body.push(format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", dom.tile_step));
    } else {
        spec.effects.apply(body, Site::Origin)?;
    }
    Ok(())
}

pub(super) fn emit_loop_end(
    body: &mut Vec<String>,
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
    body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, {step};"));
    if !dom.ping_pong_wgs && dom.sparse.is_some() && role_kind == RoleKind::Producer {
        body.emit_all([
            Line::Label(format!("L_LP_CONT_{loop_id}")),
            Line::scalar(Alu::AddU32, "%r_kidx", [reg("%r_kidx"), imm(1)]),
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
                Line::scalar(Alu::SetpLtU64, "%p_rskip", [reg(&format!("%rd_lp{depth}")), imm(stages as u64)]),
                Line::guarded("%p_rskip", false, Typed::Bra { target: l_sent_go.to_string() }),
            ]);
            emit_ring_cursor(body, depth as u8, 0, stages, 0, 1);
            emit_rslot_bar_wait(body, k_empty_off, &format!("L_SENT_W_{loop_id}"));
            body.emit(Line::Label(l_sent_go.to_string()));
        }
        emit_ring_cursor(body, depth as u8, 0, stages, 0, 0);
        body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: l_sent_done.to_string() }));
        emit_rslot_u32_addr(body);
        body.push(format!("st.shared.u32 [%r_step_a + {}], 0xFFFFFFFF;", aux.stage_kv_off));
        emit_rslot_bar_addr(body, k_full_off);
        body.emit_all([
            Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }),
            Line::Label(l_sent_done.to_string()),
        ]);
    }
    Ok(())
}

pub(crate) fn emit_index_publish(body: &mut Vec<String>, depth: u8, stages: u32, aux_off: u32) {
    let aux = IndexSlots::at(aux_off);
    emit_ring_cursor(body, depth, 0, stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.extend([
        format!("@%p_l0 st.shared.u32 [%r_step_a + {}], %r_kv_base;", aux.stage_kv_off),
        "bar.warp.sync 0xffffffff;".into(),
    ]);
}

pub(crate) fn emit_index_handoff(
    body: &mut Vec<String>,
    (op_idx, loop_id, depth, stages): (usize, usize, u8, u32),
    aux_off: u32,
    (s_full_off, dp_full_off): (u32, u32),
) {
    let aux = IndexSlots::at(aux_off);
    let l_go = format!("L_SP_MMA_GO_{op_idx}");
    emit_ring_cursor(body, depth, 0, stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.extend([
        format!("ld.shared.u32 %r_kv_base, [%r_step_a + {}];", aux.stage_kv_off),
        format!("@%p_mma st.shared.u32 [%r_smem + {}], %r_kv_base;", aux.s_kv_off),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_mma mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {s_full_off}];"),
        "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
        format!("@!%p_done bra {l_go};"),
        format!("@%p_mma mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {s_full_off}];"),
        format!("@%p_mma mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {dp_full_off}];"),
        format!("bra L_LPE_{loop_id};"),
        format!("{l_go}:"),
    ]);
}

pub(crate) fn emit_index_test(body: &mut Vec<String>, loop_id: usize, aux_off: u32) {
    let aux = IndexSlots::at(aux_off);
    body.extend([
        format!("ld.shared.u32 %r_kv_base, [%r_smem + {}];", aux.s_kv_off),
        "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
        format!("@%p_done bra L_LPE_{loop_id};"),
    ]);
}

/// Issues back-to-back `tcgen05.ld.sync.aligned.32x32b.x{32,16,8,4}.b32` loads of `count` FP32
/// columns (multiple of 4) into `{bank}{bank_off}..{bank}{bank_off + count - 1}` without waiting.
pub(crate) fn emit_tmem_ld_issue_at(
    body: &mut Vec<String>,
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
        body.push(format!("add.u32 %r_tmem_col, {tmem_row}, {};", col_base + off));
        cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &reg_refs, "%r_tmem_col");
        off += step;
    }
}

/// Issues one `tcgen05.st.sync.aligned.32x32b.x{count}.b32` store of `{bank}0..{count-1}` to `tmem_row + col_base`.
pub(crate) fn emit_tmem_st_at(body: &mut Vec<String>, tmem_row: &str, col_base: u32, count: u32, bank: &str) {
    let regs: Vec<String> = (0..count).map(|i| format!("{bank}{i}")).collect();
    let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
    body.push(format!("add.u32 %r_tmem_col, {tmem_row}, {col_base};"));
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &reg_refs);
}

/// Generic 2-bank double-buffered TMEM drain over arbitrary chunk descriptors `chunks`:
/// overlaps `issue_chunk(i + 1)` into `banks[(i + 1) % 2]` with `emit_chunk(i)` on `banks[i % 2]`,
/// issues both final chunks before one `tcgen05.wait::ld`, and returns the index right after that
/// final wait (before the final 1–2 chunks' stores) so TMEM release satisfies `ReleaseBeforeStore`.
/// When `acc_pred` is `Some(acc)` and `!acc`, skips all TMEM loads, converges before `drained` so
/// barriers/dealloc stay uniform, then runs `emit_zero` after `drained`.
pub(crate) fn emit_tmem_double_buf_drain_chunks<C>(
    body: &mut Vec<String>,
    chunks: &[C],
    banks: [(&str, u32); 2],
    (acc_pred, tag): (Option<&str>, &str),
    mut issue_chunk: impl FnMut(&mut Vec<String>, &C, (&str, u32)),
    mut emit_chunk: impl FnMut(&mut Vec<String>, &C, (&str, u32), u32),
    mut emit_zero: impl FnMut(&mut Vec<String>, &str),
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
    let drained = body.len();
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

pub(crate) fn emit_tmem_double_buf_drain(
    body: &mut Vec<String>,
    tmem_row: &str,
    (from, to, max_step): (u32, u32, u32),
    banks: [(&str, u32); 2],
    (acc_pred, tag): (Option<&str>, &str),
    mut emit_chunk: impl FnMut(&mut Vec<String>, u32, u32, (&str, u32), u32),
    emit_zero: impl FnMut(&mut Vec<String>, &str),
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

pub(crate) fn emit_warp_all_visible(body: &mut Vec<String>) {
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_vm_t", [reg("%r_vm0"), reg("%r_vm1")]),
        Line::scalar(Alu::SetpEqU32, "%p_vm", [reg("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        Line::instruction(Typed::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
        Line::scalar(Alu::SetpEqU32, "%p_vm", [reg("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
    ]);
}

/// Normalizes absent LSE (`-inf`, from a fully masked row or all-`-inf` additive bias) once at load to `+inf` so
/// `s - lse` yields `-inf` (`ex2 = 0`) rather than `(-inf) - (-inf) = NaN`.
pub(crate) fn emit_normalize_lse(body: &mut Vec<String>, lse_reg: &str, pred: &str) {
    body.emit_all([
        Line::scalar(Alu::SetpEqF32, pred, [reg(lse_reg), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]),
        Line::guarded(pred, false, Typed::Scalar { op: Alu::NegF32, dst: lse_reg.into(), srcs: vec![reg(lse_reg)] }),
    ]);
}

pub(crate) fn lanes_of_four(bank: &str, first: u32) -> String {
    let lanes: Vec<String> = (first..first + 4).map(|i| format!("{bank}{i}")).collect();
    format!("{{{}}}", lanes.join(", "))
}

pub(crate) fn emit_softcap_from_z_f32(
    body: &mut Vec<String>,
    z_reg: &str,
    score_out_reg: &str,
    cap_log2e_reg: &str,
    dcap_out_reg: Option<&str>,
    exact: bool,
) {
    if !exact {
        body.emit(Line::scalar(Alu::TanhF32, "%f_t", [reg(z_reg)]));
        // Rounded on its own (`.rn`), so that no subtraction of the LSE fuses into it.
        body.emit(Line::scalar(Alu::MulRnF32, score_out_reg, [reg("%f_t"), reg(cap_log2e_reg)]));
        if let Some(dcap) = dcap_out_reg {
            body.emit(Line::scalar(Alu::AbsF32, "%f_tmp", [reg(z_reg)]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [reg("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xc038aa3b))])); // -2 * log2(e)
            body.emit(Line::scalar(Alu::Ex2FtzF32, "%f_sc_e", [reg("%f_tmp")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_sc_den", [reg("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))])); // 1 + e ∈ [1, 2]
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [reg("%f_sc_den")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [reg("%f_tmp"), reg("%f_tmp")]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [reg("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [reg(&dcap), reg("%f_tmp")]));
        }
    } else {
        let c1 = ((-1.0_f64 / 3.0_f64) as f32).to_bits();
        let c2 = ((2.0_f64 / 15.0_f64) as f32).to_bits();
        let c3 = ((-17.0_f64 / 315.0_f64) as f32).to_bits();
        let c4 = ((62.0_f64 / 2835.0_f64) as f32).to_bits();
        let c5 = ((-1382.0_f64 / 155925.0_f64) as f32).to_bits();
        body.emit(Line::scalar(Alu::AbsF32, "%f_tmp", [reg(z_reg)]));
        body.emit(Line::scalar(Alu::MulF32, "%f_sc_e", [reg("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xc038aa3b))])); // -2 * log2(e) * |z|
        body.emit(Line::scalar(Alu::Ex2F32, "%f_sc_e", [reg("%f_sc_e")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sc_den", [reg("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))])); // 1 + e ∈ [1, 2]
        body.emit(Line::scalar(Alu::DivF32, "%f_sc_den", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), reg("%f_sc_den")])); // 1 / (1 + e)
        if let Some(dcap) = dcap_out_reg {
            body.emit(Line::scalar(Alu::MulF32, "%f_t", [reg("%f_sc_den"), reg("%f_sc_den")]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [reg("%f_sc_e"), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
            body.emit(Line::scalar(Alu::MulF32, &dcap, [reg(&dcap), reg("%f_t")]));
        }
        body.emit(Line::scalar(Alu::SubF32, "%f_sc_e", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), reg("%f_sc_e")])); // 1 - e
        body.emit(Line::scalar(Alu::MulF32, "%f_t", [reg("%f_sc_e"), reg("%f_sc_den")])); // exp-branch tanh(|z|)
        // Small-|z| (< 0.375) odd Taylor polynomial: a + a^3 * P(a^2), avoiding 1 - e cancellation.
        body.extend([
            "mul.rn.f32 %f_sc_e, %f_tmp, %f_tmp;".into(),
            format!("fma.rn.f32 %f_sc_den, %f_sc_e, 0f{c5:08X}, 0f{c4:08X};"),
            format!("fma.rn.f32 %f_sc_den, %f_sc_den, %f_sc_e, 0f{c3:08X};"),
            format!("fma.rn.f32 %f_sc_den, %f_sc_den, %f_sc_e, 0f{c2:08X};"),
            format!("fma.rn.f32 %f_sc_den, %f_sc_den, %f_sc_e, 0f{c1:08X};"),
            "mul.rn.f32 %f_sc_e, %f_tmp, %f_sc_e;".into(),
            "fma.rn.f32 %f_sc_den, %f_sc_e, %f_sc_den, %f_tmp;".into(),
            "setp.lt.f32 %p_tmp, %f_tmp, 0f3ec00000;".into(),
            "selp.f32 %f_t, %f_sc_den, %f_t, %p_tmp;".into(),
            format!("setp.lt.f32 %p_tmp, {z_reg}, 0f00000000;"),
            "neg.f32 %f_tmp, %f_t;".into(),
            "selp.f32 %f_t, %f_tmp, %f_t, %p_tmp;".into(),
            format!("mul.rn.f32 {score_out_reg}, %f_t, {cap_log2e_reg};"),
        ]);
    }
}

pub(crate) fn emit_stats_row_offset(body: &mut Vec<String>, (bh, tok): (&str, &str), tmp: &str) {
    body.extend([
        format!("mul.wide.u32 %rd_off, {bh}, %r_seq_q;"),
        format!("cvt.u64.u32 {tmp}, {tok};"),
        format!("add.u64 %rd_off, %rd_off, {tmp};"),
        "shl.b64 %rd_off, %rd_off, 2;".into(),
    ]);
}

/// Move one tensor row per lane. SMEM panel pitch follows the view's
/// swizzle span. Each TMEM instruction stops at the next physical gap.
pub(super) fn emit_tensor_panel(
    body: &mut Vec<String>, (view, matrix): (&TensorView, Option<super::product::Matrix>), slice: &TmemSlice,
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
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            format!("setp.ge.u32 %p_tchk, %r_i, {rows};"),
            format!("selp.u32 %r_saddr, {other}, {offset}, %p_tchk;"),
            "add.u32 %r_saddr, %r_saddr, %r_smem;".into(),
            format!("@%p_tchk sub.u32 %r_i, %r_i, {rows};"),
        ]);
    } else {
        emit_ring_or_static_smem_addr(body, "%r_saddr", offset, ring);
    }
    body.push(format!("mad.lo.u32 %r_saddr, %r_i, {pitch}, %r_saddr;"));
    let mask = ((1u32 << swizzle.bits()) - 1) << swizzle.base();
    body.push(format!("shr.u32 %r_col, %r_saddr, {};", swizzle.shift()));
    body.push(format!("and.b32 %r_col, %r_col, {mask};"));
    let op = if stage { "ld" } else { "st" };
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
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [reg("%r_off"), imm((physical - slice.start) as u64)]));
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
            body.extend([
                format!("xor.b32 %r_tmp, %r_col, {off};"),
                "add.u32 %r_tmp, %r_saddr, %r_tmp;".into(),
            ]);
            let at = if atom == 0 { "[%r_tmp]".into() } else { format!("[%r_tmp + {}]", atom * pitch * rows) };
            let (ty, data) = if vector == 1 {
                ("b32".into(), regs[i as usize].clone())
            } else {
                (format!("v{vector}.b32"), format!("{{{}}}", values[i as usize..(i+vector) as usize].join(", ")))
            };
            let (dst, src) = if stage { (data, at) } else { (at, data) };
            body.push(format!("{op}.shared.{ty} {dst}, {src};"));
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
    body: &mut Vec<String>, src: &TensorView, (offset, ring): (u32, Option<RingBinding>),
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
            Line::scalar(Alu::ShrU32, "%r_tmp", [reg("%r_i"), imm(7)]),
            Line::scalar(Alu::MadLoU32, "%r_saddr", [reg("%r_tmp"), imm((width * 128) as u64), reg("%r_saddr")]),
        ]);
    }
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_tmp", [reg("%r_i"), imm(7)]),
        Line::scalar(Alu::AndB32, "%r_row", [reg("%r_i"), imm(16)]),
        Line::scalar(Alu::ShrU32, "%r_row", [reg("%r_row"), imm(1)]),
        Line::scalar(Alu::OrB32, "%r_row", [reg("%r_row"), reg("%r_tmp")]),
        Line::scalar(Alu::ShlB32, "%r_tmp", [reg("%r_tmp"), imm(4)]),
        Line::scalar(Alu::AndB32, "%r_col", [reg("%r_i"), imm(8)]),
        Line::scalar(Alu::ShlB32, "%r_col", [reg("%r_col"), imm(1)]),
        Line::scalar(Alu::AndB32, "%r_off", [reg("%r_i"), imm(96)]),
        Line::scalar(Alu::OrB32, "%r_col", [reg("%r_col"), reg("%r_off")]),
        Line::scalar(Alu::XorB32, "%r_col", [reg("%r_col"), reg("%r_tmp")]),
        Line::scalar(Alu::MadLoU32, "%r_off", [reg("%r_row"), imm(128), reg("%r_col")]),
        Line::scalar(Alu::AddU32, "%r_off", [reg("%r_saddr"), reg("%r_off")]),
    ]);
    for strip in 0..width / 16 {
        let regs: [String; 4] = std::array::from_fn(|k| format!("{bank}{}", strip * 4 + k as u32));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [reg("%r_off"), imm((strip * 16 * 128) as u64)]));
        cute::emit_stmatrix(body, CopyAtom::StMatrix { matrices: 4, transpose: true }, "%r_tmp", &[&regs[0], &regs[1], &regs[2], &regs[3]]);
    }
}

pub(super) fn emit_copy(
    body: &mut Vec<String>,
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
            body.push(match loop_depth_for_acc {
                Some(d) => format!("setp.ne.u64 %p_acc_dq, %rd_lp{d}, 0;"),
                None => "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
            });
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            emit_tmem_row_at(body, "%r_tmem_dq_row", src_col, false);
            body.extend([
                format!("add.u32 %r_go_stage, %r_smem, {dst_off};"),
                format!("mad.lo.u32 %r_go_row0, %r_local_q, {}, %r_go_stage;", 4 * head_cols),
                "and.b32 %r_swz, %r_local_q, 7;".into(),
                "shl.b32 %r_swz, %r_swz, 4;".into(),
            ]);
            let _ = emit_tmem_double_buf_drain(
                body, "%r_tmem_dq_row", (0, head_cols, 32), [("%f_s", 0), ("%f_dp", 0)], (Some("%p_acc_dq"), &format!("TDQ_EP_{op_idx}")),
                |b, col_base, step, (bank, off), _| {
                    for c in (0..step).step_by(4) {
                        b.extend([
                            format!("xor.b32 %r_go_t, %r_swz, {};", 4 * (col_base + c)),
                            "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                            format!("st.shared.v4.f32 [%r_go_t], {};", lanes_of_four(bank, off + c)),
                        ]);
                    }
                },
                |b, _| {
                    b.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
                    for col in (0..head_cols).step_by(4) {
                        b.extend([
                            format!("xor.b32 %r_go_t, %r_swz, {};", 4 * col),
                            "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                            "st.shared.v4.f32 [%r_go_t], {%f_s0, %f_s1, %f_s2, %f_s3};".into(),
                        ]);
                    }
                },
            );
        }
        (Smem, Gmem, _) => {
            let src_off = req_off(src_smem_off, "fragment requires SMEM src offset")?;
            body.push(format!("add.u32 %r_go_stage, %r_smem, {src_off};"));
            let source = FragmentSource::Shared { barrier: role_ctx.idx + 1, threads: role_ctx.span.threads };
            return spec.effects.apply(body, Site::Store { op: op_idx, view: dst_v.id, source });
        }
        (Gmem, Smem, FragmentMap::InterleaveRows { offset: q_row_offset }) => {
            emit_ring_or_static_smem_addr(body, "%r_st_addr", dst_smem_off.unwrap_or(0), dst_ring);
            if q_row_offset != 0 {
                body.push(format!("add.u32 %r_q_half, %r_q, {q_row_offset};"));
            }
            spec.effects.apply(body, Site::Interleave(op_idx))?;
        }
        (Gmem, Smem, FragmentMap::Negate { normalize_infinity }) => {
            let base_reg = format!("%rd_input{}", src_v.id);
            let chunks = src_v.shape[0] as u32 / 32;
            for chunk in 0..chunks {
                body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q"), reg("%r_lane")]));
                if chunk > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q_tok"), imm((chunk * 32) as u64)]));
                }
                body.emit_all([
                    Line::scalar(Alu::SetpLtU32, "%p_in_q", [reg("%r_q_tok"), reg("%r_seq_q")]),
                    Line::scalar(Alu::MovF32, &format!("%f_st_v{chunk}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                    Line::guarded("%p_in_q", true, Typed::Bra { target: format!("L_ST_{op_idx}_SK_{chunk}") }),
                ]);
                emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
                body.extend([
                    format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"),
                    format!("ld.global.f32 %f_st_v{chunk}, [%rd_ptr];"),
                    format!("L_ST_{op_idx}_SK_{chunk}:"),
                ]);
            }
            for chunk in 0..chunks {
                if normalize_infinity {
                    emit_normalize_lse(body, &format!("%f_st_v{chunk}"), "%p_m2");
                }
                body.emit(Line::scalar(Alu::NegF32, &format!("%f_st_v{chunk}"), [reg(&format!("%f_st_v{chunk}"))]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_step_a", [reg("%r_lane"), imm(2)]));
            emit_ring_or_static_smem_addr(body, "%r_st_addr", dst_smem_off.unwrap_or(0), dst_ring);
            body.emit(Line::scalar(Alu::AddU32, "%r_st_addr", [reg("%r_st_addr"), reg("%r_step_a")]));
            for chunk in 0..chunks {
                body.push(format!("st.shared.f32 [%r_st_addr + {}], %f_st_v{chunk};", chunk * 128));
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
            body.extend(["fence.proxy.async.shared::cta;".into(), format!("add.u32 %r_dq_addr, %r_smem, {dst_off};")]);
            let groups = if sub_wg.is_none() && dst_rows == 64 { role_ctx.span.threads / 128 } else { 1 };
            let width = dst_cols / groups;
            if groups > 1 {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_dq_addr", [reg("%r_wg_idx"), imm((width * dst_rows * 4) as u64), reg("%r_dq_addr")]));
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
