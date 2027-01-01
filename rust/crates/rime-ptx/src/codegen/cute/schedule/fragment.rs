//! Tensor-coordinate projection and physical fragment operations.

use rime_cute::CopyAtom;
use rime_schedule::ir::{BufferId, MemorySpace, RoleKind, Scope, TensorView};
use rime_schedule::tile_graph::{FragmentMap, LoopDomain, LoopWalkOrder, TileMask};

use super::builder as tb;
use super::tma_ring::{
    RingBinding, RingCursorSpec, TmaViewPlan, emit_ring_cursor as emit_ring_cursor_spec,
    emit_ring_stage_offset,
};
use super::{RoleCtx, ScheduleLowerError, TensorWindow, TmemSlice};
use crate::codegen::cute;
use crate::codegen::ir::{MmaDType, PtxRegDecl};
use crate::codegen::tma::{TmaCopy, emit_elected_tma_issue, emit_tma_tile_atoms_rolled};

/// The launch surface supplies external index arithmetic, masks and nonlinear
/// boundary values. Fragment placement, issue, ordering and completion are
/// determined by the schedule, independently of the launch ABI.
pub(crate) trait Coordinates {
    fn origin(&self, body: &mut Vec<String>, order: LoopWalkOrder);
    fn mask_addresses(&self, body: &mut Vec<String>);
    fn row_mask(&self, body: &mut Vec<String>, scratch: u32, op: usize);
    fn column_predicate(&self, body: &mut Vec<String>, col: u32, reg: &str) -> &'static str;
    fn interleave(&self, body: &mut Vec<String>, row: &str, op: usize);
    fn store(&self, body: &mut Vec<String>, dst: BufferId, src: FragmentSource, op: usize);
    fn grid(&self, body: &mut Vec<String>, threads: u32, scratch: u32, group: u8, issuer: u32);
    fn lanes(&self, body: &mut Vec<String>, layout: LaneLayout, first: u32, peer: Option<u32>, sparse: bool);
    fn registers(&self, regs: &mut Vec<PtxRegDecl>, layouts: &[LaneLayout], sparse: bool);
}

#[derive(Clone, Copy)]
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
    SharedPanel,
}

pub(crate) struct Domain<'a> {
    pub coordinates: &'a dyn Coordinates,
    pub mask: TileMask,
    pub tile_rows: u32,
    pub packed: u32,
    pub group: u32,
    pub group_stride: u32,
    pub partitions: u32,
    pub inner_count: u32,
    pub indexed: bool,
    pub walk_columns: bool,
    pub max_tiles: u32,
    pub uses_pdl: bool,
    pub accurate: bool,
    pub output_only: bool,
    pub softcap: bool,
    pub exact_softcap: bool,
    pub residual: bool,
    pub fast_mask: bool,
    pub sparse_mask: bool,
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
            let bytes = panel * layout.pitch * view.atom_bytes * view.num_atoms;
            body.push(format!("add.u32 %r_window_dst, %r_tma_dst, {bytes};"));
            "%r_window_dst"
        };
        emit_tma_tile_atoms_rolled(
            body, (dtype, view.swizzle), (view.inner_elems, layout.pitch, layout.rows, layout.box_rows),
            (dst, "%rd_tma_tmp"), col, at, copy,
        );
    }
}

fn box_layout(window: TensorWindow, view: &TmaViewPlan) -> Result<rime_cute::BoxLayout, ScheduleLowerError> {
    let height = window.box_rows.unwrap_or(view.outer_rows);
    rime_cute::BoxLayout::project(view.outer_rows, height, window.packed,
        window.panel_major)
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
        body.extend([
            format!("add.u32 %r_tma_dst, %r_smem, {};", base + slot * stride + offset),
            format!("add.u32 %r_bar, %r_smem, {};", bar + slot * 8),
        ]);
    }
    let dtype = match view.data_type {
        crate::codegen::tma::TmaDataType::BFloat16 => MmaDType::Bf16,
        crate::codegen::tma::TmaDataType::Float16 => MmaDType::F16,
        crate::codegen::tma::TmaDataType::Float32 => MmaDType::Tf32,
        dt => return Err(ScheduleLowerError::UnsupportedFeature(format!("window load dtype {dt:?}"))),
    };
    let copy = if window.partition.is_some() { TmaCopy::PairedLoad("%r_bar") } else { TmaCopy::Load("%r_bar") };
    emit_elected_tma_issue(body, "%p_tma", &format!("L_WINDOW_{op}"), role.span.threads == 32,
        |b| emit_window(b, binding, copy, dtype, layout));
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

pub(super) fn emit_rslot_bar_wait(body: &mut Vec<String>, bar_off: u32, label: &str, scope: Scope) {
    emit_rslot_bar_addr(body, bar_off);
    tb::emit_mbar_wait(body, label, "%p_wait", "%r_bar", "%r_rpar", scope);
}

fn emit_rslot_bar_arrive(body: &mut Vec<String>, bar_off: u32, done_lbl: &str) {
    body.extend(["bar.warp.sync 0xffffffff;".into(), format!("@!%p_l0 bra {done_lbl};")]);
    emit_rslot_bar_addr(body, bar_off);
    body.extend([
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        format!("{done_lbl}:"),
    ]);
}

fn emit_rslot_u32_addr(body: &mut Vec<String>) {
    body.extend(["shl.b32 %r_step_a, %r_rslot, 2;".into(), "add.u32 %r_step_a, %r_step_a, %r_smem;".into()]);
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
        body.push(format!("add.u32 {dst}, {dst}, %r_wg_q_off;"));
    }
}

pub(super) fn emit_tmem_st_p32(
    body: &mut Vec<String>,
    src_col: u32,
    dst_col: u32,
    src_row: &str,
    add_wg_off: bool,
    p32_ref: &[&str],
) {
    if dst_col != src_col {
        emit_tmem_row_at(body, "%r_tmem_col", dst_col, add_wg_off);
        cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", p32_ref);
    } else {
        cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, src_row, p32_ref);
    }
    cute::emit_tcgen05_wait_st(body);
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
    emit_rslot_bar_wait(body, aux.act_empty_off, wait_lbl, Scope::Cta);
    body.push(format!("{skip_lbl}:"));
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
    emit_rslot_bar_wait(body, aux.act_full_off, wait_lbl, Scope::Cta);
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
        body.extend([
            "setp.eq.u32 %p_r0, %r_tid, 0;".into(),
            "@!%p_r0 bra L_INDEX_INIT_DONE;".into(),
            "not.pred %p_r1, %p_leader;".into(),
        ]);
        for st in 0..self.stages {
            body.extend([
                format!("mbarrier.init.shared::cta.b64 [%r_smem + {}], 1;", self.act_full_off + 8 * st),
                format!("@%p_leader mbarrier.init.shared::cta.b64 [%r_smem + {}], {};", self.act_empty_off + 8 * st, readers + 1),
                format!("@%p_r1 mbarrier.init.shared::cta.b64 [%r_smem + {}], {readers};", self.act_empty_off + 8 * st),
            ]);
        }
        body.extend([
            "L_INDEX_INIT_DONE:".into(),
            "fence.proxy.async.shared::cta;".into(),
            "bar.sync 0;".into(),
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

pub(crate) fn emit_tile_bit_test(body: &mut Vec<String>, spec: &Domain<'_>, kv_reg: &str) {
    let tokens = spec.tile_rows / spec.packed;
    body.extend([
        "mov.u32 %r_bt_any, 0;".into(),
        format!("shr.u32 %r_bt_w0, {kv_reg}, 5;"),
        "mul.wide.u32 %rd_bt_wstride, %r_seq_q, 4;".into(),
    ]);
    for qi in 0..tokens.div_ceil(32) {
        let base_q = qi * 32;
        body.push("add.u32 %r_bt_q, %r_q, %r_lane;".into());
        if base_q > 0 {
            body.push(format!("add.u32 %r_bt_q, %r_bt_q, {base_q};"));
        }
        body.push("setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into());
        if (qi + 1) * 32 > tokens {
            body.extend([
                format!("setp.lt.u32 %p_bt, %r_lane, {};", tokens - base_q),
                "and.pred %p_bt_qok, %p_bt_qok, %p_bt;".into(),
            ]);
        }
        body.extend([
            "mul.wide.u32 %rd_bt_ptr, %r_bt_w0, %r_seq_q;".into(),
            "cvt.u64.u32 %rd_bt_tmp, %r_bt_q;".into(),
            "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_tmp;".into(),
            "shl.b64 %rd_bt_ptr, %rd_bt_ptr, 2;".into(),
            "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_sf_bits;".into(),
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
                body.push("add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_wstride;".into());
            }
        }
    }
    body.extend([
        "setp.ne.u32 %p_bt, %r_bt_any, 0;".into(),
        "vote.sync.ballot.b32 %r_bt_bal, %p_bt, 0xffffffff;".into(),
        "setp.ne.u32 %p_bt, %r_bt_bal, 0;".into(),
    ]);
}

fn scan_batch(spec: &Domain<'_>) -> u32 {
    let tile_tokens = spec.tile_rows / spec.packed;
    if spec.group == 1 && tile_tokens < 32 && 32u32.is_multiple_of(tile_tokens) {
        32 / tile_tokens
    } else {
        1
    }
}

fn emit_sparse_scan_start(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    dom: LoopDomain,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
    let walk_order = dom.walk_order;
    let emit_scan_bits_lane = |body: &mut Vec<String>, qi: u32| {
        body.extend([
            "mul.wide.u32 %rd_sf, %r_q_tok, 4;".into(),
            "add.u64 %rd_sf_ptr, %rd_sf_start, %rd_sf;".into(),
            "ld.global.u32 %r_bt_lo, [%rd_sf_ptr];".into(),
            "max.s32 %r_bt_lo, %r_bt_lo, 0;".into(),
            "add.u64 %rd_sf_ptr, %rd_sf_end, %rd_sf;".into(),
            "ld.global.u32 %r_bt_hi, [%rd_sf_ptr];".into(),
            "max.s32 %r_bt_hi, %r_bt_hi, 0;".into(),
            "min.u32 %r_bt_hi, %r_bt_hi, %r_seq_kv;".into(),
        ]);
        match spec.mask {
            TileMask::Full => {}
            TileMask::Causal => body.extend([
                "add.u32 %r_step_b, %r_q_tok, 1;".into(),
                "min.u32 %r_bt_hi, %r_bt_hi, %r_step_b;".into(),
            ]),
            TileMask::SlidingWindow { window_size } => body.extend([
                "add.u32 %r_step_b, %r_q_tok, 1;".into(),
                "min.u32 %r_bt_hi, %r_bt_hi, %r_step_b;".into(),
                format!("sub.u32 %r_step_a, %r_step_b, {window_size};"),
                format!("setp.lt.u32 %p_m2, %r_step_b, {window_size};"),
                "selp.u32 %r_step_a, 0, %r_step_a, %p_m2;".into(),
                "max.u32 %r_bt_lo, %r_bt_lo, %r_step_a;".into(),
            ]),
        }
        body.extend([
            "mul.wide.u32 %rd_bt_ptr, %r_bt_w0, %r_seq_q;".into(),
            "cvt.u64.u32 %rd_sf, %r_q_tok;".into(),
            "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_sf;".into(),
            "shl.b64 %rd_bt_ptr, %rd_bt_ptr, 2;".into(),
            "add.u64 %rd_bt_ptr, %rd_sf_bits, %rd_bt_ptr;".into(),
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
                body.extend(["mul.wide.u32 %rd_sf, %r_seq_q, 4;".into(), "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_sf;".into()]);
            }
        }
    };
    body.extend([
        format!("mov.u64 %rd_lp{depth}, 0;"),
        "mov.u32 %r_kidx, 0;".into(),
        "shr.u32 %r_bt_w0, %r_kv_base, 5;".into(),
        format!("L_LP_{loop_id}:"),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        format!("@%p_done bra L_LPE_{loop_id};"),
    ]);
    spec.coordinates.mask_addresses(body);
    body.push(format!("L_SPARSE_FSCAN_{loop_id}:"));
    if batch > 1 {
        body.extend([
            format!("mad.lo.u32 %r_q, %r_kidx, {tile_tokens}, %r_q0;"),
            "mov.u32 %r_bt_any, 0;".into(),
            "mov.u32 %r_bt_s0_0, 0;".into(),
            "mov.u32 %r_bt_s0_1, 0;".into(),
            "add.u32 %r_q_tok, %r_q, %r_lane;".into(),
            "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            "sub.u32 %r_step_a, %r_tiles, %r_kidx;".into(),
            format!("mul.lo.u32 %r_step_a, %r_step_a, {tile_tokens};"),
            "setp.lt.u32 %p_bt_ok, %r_lane, %r_step_a;".into(),
            "and.pred %p_in_q, %p_in_q, %p_bt_ok;".into(),
            format!("@!%p_in_q bra L_SPARSE_SCSK_{loop_id}_0;"),
        ]);
        emit_scan_bits_lane(body, 0);
        body.push(format!("L_SPARSE_SCSK_{loop_id}_0:"));
    } else {
        spec.coordinates.origin(body, walk_order);
        body.push("mov.u32 %r_bt_any, 0;".into());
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
                body.extend([
                    format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
                    "and.pred %p_in_q, %p_in_q, %p_bt_ok;".into(),
                ]);
            }
            body.push(format!("@!%p_in_q bra L_SPARSE_SCSK_{loop_id}_{qi};"));
            emit_scan_bits_lane(body, qi);
            body.push(format!("L_SPARSE_SCSK_{loop_id}_{qi}:"));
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
        if spec.packed > 1 {
            body.extend([
                format!("mul.lo.u32 %r_q_head, %r_kv_head, {};", spec.group_stride),
                format!("mad.lo.u32 %r_bid_bh, %r_batch, {}, %r_q_head;", spec.inner_count),
            ]);
        } else {
            let kv_base = if spec.partitions > 1 { "%r_bid_dkv" } else { "%r_bid_kv" };
            body.push(format!("mov.u32 %r_bid_bh, {kv_base};"));
            if spec.indexed {
                body.extend([
                    format!("mul.lo.u32 %r_q_head, %r_batch, {};", spec.inner_count),
                    "sub.u32 %r_q_head, %r_bid_bh, %r_q_head;".into(),
                ]);
            }
        }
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
}

pub(crate) fn emit_sparse_publish(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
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
        body.extend([
            "sub.u32 %r_step_a, %r_lane, %r_bt_lo;".into(),
            format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
            "selp.u32 %r_step_a, %r_step_a, 0, %p_bt_ok;".into(),
            "shl.b32 %r_step_a, %r_step_a, 3;".into(),
            "add.u32 %r_qb_addr, %r_qb_addr, %r_step_a;".into(),
            "@%p_bt_ok st.shared.v2.u32 [%r_qb_addr], {%r_bt_s0_0, %r_bt_s0_1};".into(),
        ]);
    } else {
        body.extend(["shl.b32 %r_step_a, %r_lane, 3;".into(), "add.u32 %r_qb_addr, %r_qb_addr, %r_step_a;".into()]);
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
    spec: &Domain<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"));
    if batch > 1 {
        body.push(format!("L_SPARSE_SUB_SK_{loop_id}:"));
    }
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    if batch > 1 {
        body.extend([
            format!("add.u32 %r_q, %r_q, {tile_tokens};"),
            format!("add.u32 %r_bt_lo, %r_bt_lo, {tile_tokens};"),
            format!("shr.u32 %r_bt_any, %r_bt_any, {tile_tokens};"),
            "setp.lt.u32 %p_done, %r_bt_lo, 32;".into(),
            format!("@%p_done bra L_SPARSE_SUB_{loop_id};"),
        ]);
    }
    body.extend([format!("bra L_LP_{loop_id};"), format!("L_LPE_{loop_id}:")]);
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
            body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"));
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
        body.extend([
            "setp.ne.u32 %p_has_next, %r_step_b, 0xFFFFFFFF;".into(),
            format!("@!%p_has_next bra {on_end_lbl};"),
        ]);
    } else {
        body.extend([
            "setp.eq.u32 %p_done, %r_step_b, 0xFFFFFFFF;".into(),
            format!("@%p_done bra {on_end_lbl};"),
        ]);
    }
    emit_rslot_bar_addr(body, aux.act_empty_off);
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
}

pub(crate) fn emit_loop_start(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    dom: LoopDomain,
    (role_kind, role_threads, is_sparse_scanner): (RoleKind, u32, bool),
    sparse_aux: Option<SparseIndexRing>,
    (loop_id, depth): (usize, u32),
) {
    let walk_order = dom.walk_order;
    if dom.ping_pong_wgs && dom.sparse.is_some() {
        let aux = sparse_aux.expect("ping_pong_wgs + sparse_bits requires SparseIndexRing");
        if is_sparse_scanner {
            emit_sparse_scan_start(body, spec, dom, aux, loop_id, depth);
            return;
        }
        let is_comp = role_kind == RoleKind::Consumer && role_threads == 256;
        body.extend([
            if is_comp { format!("cvt.u64.u32 %rd_lp{depth}, %r_turn;") } else { format!("mov.u64 %rd_lp{depth}, 0;") },
            format!("L_LP_{loop_id}:"),
        ]);
        emit_wait_act_full_kidx(body, aux, depth as u8, false, &format!("L_SPARSE_{}_{loop_id}", if is_comp { "CAF" } else { "PAF" }), "%r_kidx");
        body.extend(["setp.eq.u32 %p_done, %r_kidx, 0xFFFFFFFF;".into(), format!("@%p_done bra L_LPE_{loop_id};")]);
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
            body.extend([
                "selp.u32 %r_vm0, %r_vm0, 0, %p_in_kv;".into(),
                "setp.eq.u32 %p_vm, %r_vm0, 0xFFFFFFFF;".into(),
                "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
                "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
            ]);
            emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_CAE_{loop_id}"));
        } else {
            emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_PAE_{loop_id}"));
            spec.coordinates.origin(body, walk_order);
        }
        return;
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
            body.push(format!("@!%p_bt bra L_LP_CONT_{loop_id};"));
        } else {
            body.push(format!("L_LP_{loop_id}:"));
        }
        return;
    }
    body.extend([
        format!("L_LP_{loop_id}:"),
        format!("cvt.u32.u64 %r_kidx, %rd_lp{depth};"),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        format!("@%p_done bra L_LPE_{loop_id};"),
    ]);
    if spec.walk_columns {
        body.push(format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", dom.tile_step));
    } else {
        spec.coordinates.origin(body, walk_order);
    }
}

pub(crate) fn emit_loop_end(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    dom: LoopDomain,
    (role_kind, role_threads, is_sparse_scanner): (RoleKind, u32, bool),
    sparse_aux: Option<SparseIndexRing>,
    (loop_id, depth): (usize, u32),
    sparse_prod_sentinel: Option<(u32, u32, u32, u32)>,
) {
    if dom.ping_pong_wgs && dom.sparse.is_some() && is_sparse_scanner {
        emit_sparse_scan_end(body, spec, sparse_aux.expect("SparseIndexRing"), loop_id, depth);
        return;
    }
    let step = if dom.ping_pong_wgs && role_kind == RoleKind::Consumer && role_threads == 256 { 2 } else { 1 };
    body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, {step};"));
    if !dom.ping_pong_wgs && dom.sparse.is_some() && role_kind == RoleKind::Producer {
        body.extend([format!("L_LP_CONT_{loop_id}:"), "add.u32 %r_kidx, %r_kidx, 1;".into()]);
    }
    body.extend([format!("bra L_LP_{loop_id};"), format!("L_LPE_{loop_id}:")]);
    if !dom.ping_pong_wgs
        && dom.sparse.is_some()
        && role_kind == RoleKind::Producer
        && let Some((stages, k_full_off, k_empty_off, aux_off)) = sparse_prod_sentinel
    {
        let aux = IndexSlots::at(aux_off);
        let (l_sent_go, l_sent_done) = (format!("L_SENT_GO_{loop_id}"), format!("L_SENT_DONE_{loop_id}"));
        if spec.max_tiles >= stages {
            body.extend([format!("setp.lt.u64 %p_rskip, %rd_lp{depth}, {stages};"), format!("@%p_rskip bra {l_sent_go};")]);
            emit_ring_cursor(body, depth as u8, 0, stages, 0, 1);
            emit_rslot_bar_wait(body, k_empty_off, &format!("L_SENT_W_{loop_id}"), Scope::Cta);
            body.push(format!("{l_sent_go}:"));
        }
        emit_ring_cursor(body, depth as u8, 0, stages, 0, 0);
        body.push(format!("@!%p_l0 bra {l_sent_done};"));
        emit_rslot_u32_addr(body);
        body.push(format!("st.shared.u32 [%r_step_a + {}], 0xFFFFFFFF;", aux.stage_kv_off));
        emit_rslot_bar_addr(body, k_full_off);
        body.extend([
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            format!("{l_sent_done}:"),
        ]);
    }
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tmem_double_buf_drain_chunks<C>(
    body: &mut Vec<String>,
    chunks: &[C],
    banks: [(&str, u32); 2],
    acc_pred: Option<&str>,
    tag: &str,
    mut issue_chunk: impl FnMut(&mut Vec<String>, &C, (&str, u32)),
    mut emit_chunk: impl FnMut(&mut Vec<String>, &C, (&str, u32), u32),
    mut emit_zero: impl FnMut(&mut Vec<String>, &str),
) -> Option<usize> {
    if chunks.is_empty() {
        return None;
    }
    if let Some(acc) = acc_pred {
        body.push(format!("@!{acc} bra L_TMEM_SKIP_LD_{tag};"));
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
        body.push(format!("L_TMEM_SKIP_LD_{tag}:"));
    }
    let drained = body.len();
    let done_lbl = format!("L_TMEM_DONE_{tag}");
    if let Some(acc) = acc_pred {
        body.push(format!("@!{acc} bra L_TMEM_ZERO_{tag};"));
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
        body.push(format!("bra {done_lbl};"));
        body.push(format!("L_TMEM_ZERO_{tag}:"));
        emit_zero(body, &done_lbl);
        body.push(format!("{done_lbl}:"));
    }
    Some(drained)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tmem_double_buf_drain(
    body: &mut Vec<String>,
    tmem_row: &str,
    (from, to, max_step): (u32, u32, u32),
    banks: [(&str, u32); 2],
    acc_pred: Option<&str>,
    tag: &str,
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
        acc_pred,
        tag,
        |b, &(col, step), bank| emit_tmem_ld_issue_at(b, tmem_row, col, step, bank),
        |b, &(col, step), bank, i| emit_chunk(b, col, step, bank, i),
        emit_zero,
    )
}

pub(crate) fn emit_warp_all_visible(body: &mut Vec<String>) {
    body.extend([
        "and.b32 %r_vm_t, %r_vm0, %r_vm1;".into(),
        "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
        "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
        "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
    ]);
}

pub(crate) fn emit_64bit_range_mask(body: &mut Vec<String>, in_pred: &str, base_reg: &str) {
    body.extend([
        "setp.lt.u32 %p_vm, %r_vm_lo, %r_vm_hi;".into(),
        format!("and.pred %p_vm, %p_vm, {in_pred};"),
        "sub.u32 %r_vm_t, %r_vm_hi, %r_vm_lo;".into(),
        format!("sub.u32 %r_vm_lo, %r_vm_lo, {base_reg};"),
        "sub.u32 %r_vm_hi, 64, %r_vm_t;".into(),
        "shr.u64 %rd_vm, 0xFFFFFFFFFFFFFFFF, %r_vm_hi;".into(),
        "shl.b64 %rd_vm, %rd_vm, %r_vm_lo;".into(),
        "selp.b64 %rd_vm, %rd_vm, 0, %p_vm;".into(),
        "cvt.u32.u64 %r_vm0, %rd_vm;".into(),
        "shr.u64 %rd_vm, %rd_vm, 32;".into(),
        "cvt.u32.u64 %r_vm1, %rd_vm;".into(),
    ]);
}

/// Normalizes absent LSE (`-inf`, from a fully masked row or all-`-inf` additive bias) once at load to `+inf` so
/// `s - lse` yields `-inf` (`ex2 = 0`) rather than `(-inf) - (-inf) = NaN` (P0-1).
pub(crate) fn emit_normalize_lse(body: &mut Vec<String>, lse_reg: &str, pred: &str) {
    body.extend([
        format!("setp.eq.f32 {pred}, {lse_reg}, 0fFF800000;"),
        format!("@{pred} neg.f32 {lse_reg}, {lse_reg};"),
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
        body.push(format!("tanh.approx.f32 %f_t, {z_reg};"));
        // Rounded on its own (`.rn`), so that no subtraction of the LSE fuses into it.
        body.push(format!("mul.rn.f32 {score_out_reg}, %f_t, {cap_log2e_reg};"));
        if let Some(dcap) = dcap_out_reg {
            body.push(format!("abs.f32 %f_tmp, {z_reg};"));
            body.push("mul.f32 %f_tmp, %f_tmp, 0fc038aa3b;".into()); // -2 * log2(e)
            body.push("ex2.approx.ftz.f32 %f_sc_e, %f_tmp;".into());
            body.push("add.f32 %f_sc_den, %f_sc_e, 0f3f800000;".into()); // 1 + e ∈ [1, 2]
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_sc_den;".into());
            body.push("mul.f32 %f_tmp, %f_tmp, %f_tmp;".into());
            body.push(format!("mul.f32 {dcap}, %f_sc_e, 0f40800000;"));
            body.push(format!("mul.f32 {dcap}, {dcap}, %f_tmp;"));
        }
    } else {
        let c1 = ((-1.0_f64 / 3.0_f64) as f32).to_bits();
        let c2 = ((2.0_f64 / 15.0_f64) as f32).to_bits();
        let c3 = ((-17.0_f64 / 315.0_f64) as f32).to_bits();
        let c4 = ((62.0_f64 / 2835.0_f64) as f32).to_bits();
        let c5 = ((-1382.0_f64 / 155925.0_f64) as f32).to_bits();
        body.push(format!("abs.f32 %f_tmp, {z_reg};"));
        body.push("mul.f32 %f_sc_e, %f_tmp, 0fc038aa3b;".into()); // -2 * log2(e) * |z|
        body.push("ex2.approx.f32 %f_sc_e, %f_sc_e;".into());
        body.push("add.f32 %f_sc_den, %f_sc_e, 0f3f800000;".into()); // 1 + e ∈ [1, 2]
        body.push("div.rn.f32 %f_sc_den, 0f3f800000, %f_sc_den;".into()); // 1 / (1 + e)
        if let Some(dcap) = dcap_out_reg {
            body.push("mul.f32 %f_t, %f_sc_den, %f_sc_den;".into());
            body.push(format!("mul.f32 {dcap}, %f_sc_e, 0f40800000;"));
            body.push(format!("mul.f32 {dcap}, {dcap}, %f_t;"));
        }
        body.push("sub.f32 %f_sc_e, 0f3f800000, %f_sc_e;".into()); // 1 - e
        body.push("mul.f32 %f_t, %f_sc_e, %f_sc_den;".into()); // exp-branch tanh(|z|)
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

pub(super) fn emit_copy(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    (map, op_idx, role_ctx, sub_wg): (FragmentMap, usize, RoleCtx, Option<u8>),
    (src_v, dst_v, cta_group): (&TensorView, &TensorView, u8),
    (src_smem_off, dst_smem_off, dst_ring, panel1_smem_off): (
        Option<u32>, Option<u32>, Option<RingBinding>, Option<u32>,
    ),
    (tmem_slice, loop_depth_for_acc): (Option<&TmemSlice>, Option<usize>),
) -> Result<(), ScheduleLowerError> {
    use MemorySpace::{Gmem, Smem, Reg, Tmem};
    let head_cols = *src_v.shape.last().expect("fragment has an axis") as u32;
    let req_tmem = |msg: &str| tmem_slice.map(|s| s.start).ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    let req_off = |off: Option<u32>, msg: &str| off.ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    match (src_v.space, dst_v.space, map) {
        (Smem, Tmem, _) => {
            let src_off = req_off(src_smem_off, "fragment requires SMEM src offset")?;
            let dst_col = req_tmem("fragment requires TMEM dst slice")?;
            let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
            let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
            body.extend([
                "mad.lo.u32 %r_do_addr, %r_local_q, 128, %r_smem;".into(),
                format!("add.u32 %r_do_addr, %r_do_addr, {src_off};"),
                "and.b32 %r_swz, %r_local_q, 7;".into(),
                "shl.b32 %r_swz, %r_swz, 4;".into(),
            ]);
            emit_tmem_row_at(body, "%r_tmem_do_row", dst_col, false);
            for atom in 0..(head_cols / 64) {
                if atom > 0 {
                    cute::emit_tcgen05_wait_st(body);
                }
                tb::emit_b128_smem_v4_row_io(body, ("%r_do_addr", "%r_swz", "%r_step_a", "%r_p_off"), atom * 16_384, ("%r_p", 0), ("b32", true));
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_do_row, {};", atom * 32));
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
            }
            cute::emit_tcgen05_wait_st(body);
        }
        (Tmem, Smem, FragmentMap::RowXor) => {
            let src_col = req_tmem("fragment requires TMEM src slice")?;
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            body.push(match loop_depth_for_acc {
                Some(d) => format!("setp.ne.u64 %p_acc_dq, %rd_lp{d}, 0;"),
                None => "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
            });
            body.push("fence.proxy.async.shared::cta;".into());
            emit_tmem_row_at(body, "%r_tmem_dq_row", src_col, false);
            body.extend([
                format!("add.u32 %r_go_stage, %r_smem, {dst_off};"),
                format!("mad.lo.u32 %r_go_row0, %r_local_q, {}, %r_go_stage;", 4 * head_cols),
                "and.b32 %r_swz, %r_local_q, 7;".into(),
                "shl.b32 %r_swz, %r_swz, 4;".into(),
            ]);
            let _ = emit_tmem_double_buf_drain(
                body, "%r_tmem_dq_row", (0, head_cols, 32), [("%f_s", 0), ("%f_dp", 0)], Some("%p_acc_dq"), &format!("TDQ_EP_{op_idx}"),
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
            spec.coordinates.store(body, dst_v.id, source, op_idx);
        }
        (Gmem, Smem, FragmentMap::InterleaveRows { offset: q_row_offset }) => {
            emit_ring_or_static_smem_addr(body, "%r_st_addr", dst_smem_off.unwrap_or(0), dst_ring);
            let q_reg = if q_row_offset == 0 {
                "%r_q"
            } else {
                body.push(format!("add.u32 %r_q_half, %r_q, {q_row_offset};"));
                "%r_q_half"
            };
            spec.coordinates.interleave(body, q_reg, op_idx);
        }
        (Gmem, Smem, FragmentMap::Negate { normalize_infinity }) => {
            let base_reg = format!("%rd_input{}", src_v.id);
            let chunks = src_v.shape[0] as u32 / 32;
            for chunk in 0..chunks {
                body.push("add.u32 %r_q_tok, %r_q, %r_lane;".into());
                if chunk > 0 {
                    body.push(format!("add.u32 %r_q_tok, %r_q_tok, {};", chunk * 32));
                }
                body.extend([
                    "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
                    format!("mov.f32 %f_st_v{chunk}, 0f00000000;"),
                    format!("@!%p_in_q bra L_ST_{op_idx}_SK_{chunk};"),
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
                body.push(format!("neg.f32 %f_st_v{chunk}, %f_st_v{chunk};"));
            }
            body.push("shl.b32 %r_step_a, %r_lane, 2;".into());
            emit_ring_or_static_smem_addr(body, "%r_st_addr", dst_smem_off.unwrap_or(0), dst_ring);
            body.push("add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into());
            for chunk in 0..chunks {
                body.push(format!("st.shared.f32 [%r_st_addr + {}], %f_st_v{chunk};", chunk * 128));
            }
        }
        (Tmem, Smem, FragmentMap::Identity) => {
            let src_col = req_tmem("fragment requires TMEM src slice")?;
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
            let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
            emit_tmem_row_at(body, "%r_tmem_dp_row", src_col, false);
            body.extend(["mad.lo.u32 %r_ds_addr, %r_sm_tid, 128, %r_smem;".into(), format!("add.u32 %r_ds_addr, %r_ds_addr, {dst_off};")]);
            for (tmem_off, smem_off) in [(0u32, 0u32), (64, 16_384)] {
                let row_r = if tmem_off == 0 {
                    "%r_tmem_dp_row"
                } else {
                    body.push(format!("add.u32 %r_tmem_col, %r_tmem_dp_row, {tmem_off};"));
                    "%r_tmem_col"
                };
                cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, row_r);
                cute::emit_tcgen05_wait_ld(body);
                tb::emit_b128_smem_v4_row_io(body, ("%r_ds_addr", "%r_row_swz", "%r_swz", "%r_p_off"), smem_off, ("%r_p", 0), ("b32", false));
            }
        }
        (Tmem, Smem, FragmentMap::SplitRows { .. }) => {
            let src_col = req_tmem("fragment requires TMEM src slice")?;
            let p0_off = req_off(dst_smem_off, "fragment requires SMEM panel0 dst offset")?;
            let p1_off = req_off(panel1_smem_off, "fragment requires SMEM panel1 dst offset")?;
            let f_s64: Vec<String> = (0..64u32).map(|i| format!("%f_s{i}")).collect();
            let f_s64_ref: Vec<&str> = f_s64.iter().map(String::as_str).collect();
            body.push("fence.proxy.async.shared::cta;".into());
            emit_tmem_row_at(body, "%r_tmem_dp_row", src_col, false);
            body.extend([
                "and.b32 %r_step_a, %r_sm_tid, 63;".into(),
                "shr.u32 %r_step_b, %r_sm_tid, 6;".into(),
                format!("mad.lo.u32 %r_dq_addr, %r_step_b, {}, %r_smem;", p1_off.saturating_sub(p0_off)),
                format!("add.u32 %r_dq_addr, %r_dq_addr, {p0_off};"),
                "mad.lo.u32 %r_dq_addr, %r_step_a, 128, %r_dq_addr;".into(),
            ]);
            for half in 0..if head_cols == 128 { 2u32 } else { 1u32 } {
                let row_r = if half == 0 {
                    "%r_tmem_dp_row"
                } else {
                    body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
                    "%r_tmem_col"
                };
                cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, row_r);
                cute::emit_tcgen05_wait_ld(body);
                tb::emit_b128_smem_v4_row_io(body, ("%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off"), half * 16_384, ("%f_s", 0), ("f32", false));
                tb::emit_b128_smem_v4_row_io(body, ("%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off"), half * 16_384 + 8_192, ("%f_s", 32), ("f32", false));
            }
        }
        (Tmem, Gmem, _) => {
            let column = req_tmem("missing global drain source")?;
            spec.coordinates.store(body, dst_v.id, FragmentSource::Tensor { column, group: cta_group, depth: loop_depth_for_acc }, op_idx);
        }
        (Reg, Smem, FragmentMap::Transpose) => {
            let block_q = spec.tile_rows;
            let src_bank = format!("%r_rv{}_", src_v.id);
            emit_ring_or_static_smem_addr(body, "%r_ds_addr", dst_smem_off.unwrap_or(0), dst_ring);
            if role_ctx.span.threads == 256 && sub_wg.is_none() {
                body.push(format!("mad.lo.u32 %r_ds_addr, %r_wg_idx, {}, %r_ds_addr;", block_q * 128));
            }
            for qb in 0..(block_q / 16) {
                let d0 = qb * 4;
                let regs: [String; 4] = std::array::from_fn(|k| format!("{src_bank}{}", d0 + k as u32));
                if qb == 0 {
                    body.push("add.u32 %r_p_off, %r_ds_addr, %r_stm_base;".into());
                } else {
                    body.extend([format!("add.u32 %r_p_off, %r_stm_base, {};", qb * 2048), "add.u32 %r_p_off, %r_ds_addr, %r_p_off;".into()]);
                }
                cute::emit_stmatrix(body, CopyAtom::StMatrix { matrices: 4, transpose: true }, "%r_p_off", &[&regs[0], &regs[1], &regs[2], &regs[3]]);
            }
        }
        (Reg, Smem, FragmentMap::Identity) => {
            let dst_off = req_off(dst_smem_off, "fragment requires SMEM dst offset")?;
            let src_bank = format!("%f_rv{}_", src_v.id);
            let (dst_rows, dst_cols) = (dst_v.shape[0] as u32, dst_v.shape[1] as u32);
            body.extend(["fence.proxy.async.shared::cta;".into(), format!("add.u32 %r_dq_addr, %r_smem, {dst_off};")]);
            if sub_wg.is_none() && dst_rows == 64 && dst_cols == 128 && role_ctx.span.threads == 256 {
                let (l_wg2, l_done) = (format!("L_HDQ_WG2_{op_idx}"), format!("L_HDQ_DONE_{op_idx}"));
                body.extend(["setp.eq.u32 %p_done, %r_wg_idx, 0;".into(), format!("@!%p_done bra {l_wg2};")]);
                tb::emit_b128_panel_slice(body, (&src_bank, "%r_dq_addr"), (64, 0, 64, 0), (false, false));
                body.extend([format!("bra {l_done};"), format!("{l_wg2}:")]);
                tb::emit_b128_panel_slice(body, (&src_bank, "%r_dq_addr"), (64, 64, 64, 0), (false, false));
                body.push(format!("{l_done}:"));
            } else {
                tb::emit_b128_panel_slice(body, (&src_bank, "%r_dq_addr"), (dst_rows, 0, dst_cols, 0), (false, false));
            }
        }
        (Reg, Smem, FragmentMap::RowXor) | (Smem, Reg, FragmentMap::RowXor) => {
            let is_load = src_v.space == Smem;
            let smem_off = req_off(if is_load { src_smem_off } else { dst_smem_off }, "P32 SMEM XOR copy requires SMEM offset")?;
            let bank = format!("%f_rv{}_", if is_load { dst_v.id } else { src_v.id });
            body.push(format!("add.u32 %r_dq_addr, %r_smem, {smem_off};"));
            for g in 0..8u32 {
                let r0 = g * 4;
                if g == 0 {
                    body.push("add.u32 %r_p_off, %r_dq_addr, %r_pf_rel;".into());
                } else {
                    body.extend([format!("xor.b32 %r_step_a, %r_pf_rel, {};", g * 32), "add.u32 %r_p_off, %r_dq_addr, %r_step_a;".into()]);
                }
                if is_load {
                    body.extend([
                        format!("ld.shared.v2.f32 {{{bank}{r0}, {bank}{}}}, [%r_p_off];", r0 + 1),
                        format!("ld.shared.v2.f32 {{{bank}{}, {bank}{}}}, [%r_p_off + 2048];", r0 + 2, r0 + 3),
                    ]);
                } else {
                    body.extend([
                        format!("st.shared.v2.f32 [%r_p_off], {{{bank}{r0}, {bank}{}}};", r0 + 1),
                        format!("st.shared.v2.f32 [%r_p_off + 2048], {{{bank}{}, {bank}{}}};", r0 + 2, r0 + 3),
                    ]);
                }
            }
        }
        (Reg, Gmem, _) => spec.coordinates.store(body, dst_v.id, FragmentSource::Registers(src_v.id), op_idx),
        _ => return Err(ScheduleLowerError::Emit(format!("invalid fragment transfer {map:?}"))),
    }
    Ok(())
}

