//! Physical CTA order and logical tile ownership. The launch and a
//! replay gate issue the same projection before touching tile storage.
use super::{ScheduleLowerError, builder::{Walk, Reduction}};
use super::tma_ring::{emit_slot_cursor, emit_rslot_bar_addr, emit_rslot_bar_wait, emit_rslot_bar_arrive};
use crate::codegen::inst as ins;
use rime_schedule::ir::RoleKind;
use rime_schedule::tile_graph::{LoopDomain, TileMask};
use crate::codegen::inst::{Addr, Axis, Operand, PtxInst, PtxStmt, ScalarOp as S, Space, SpecialReg, EmitPtx, immediate as n, register as r};
use crate::codegen::ir::{PtxRegDecl, PtxType};
use rime_schedule::tile_graph::{GridAxis, LoopWalkOrder};

pub(crate) use crate::codegen::inst::TileOrder;

/// Map a grouped physical tile and a group-local index to a flat row
/// and, if addressed separately, its within-batch coordinate.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupIndex {
    pub width: u32,
    pub groups: u32,
    pub batch_stride: u32,
    pub packed: bool,
    pub split: bool,
    pub separate: bool,
}

impl GroupIndex {
    pub(crate) fn emit(
        self, body: &mut impl EmitPtx, g: Operand, (bh, head): (&str, &str),
    ) {
        let group = self.groups;
        let kv_base = if self.split { "%r_bid_dkv" } else { "%r_bid_kv" };
        if group == 1 {
            if self.packed {
                body.emit(PtxStmt::scalar(S::MulLoU32, head, [r("%r_kv_head"), n(self.width.into())]));
                body.emit(PtxStmt::scalar(S::MadLoU32, bh, [r("%r_batch"), n(self.batch_stride.into()), r(head)]));
                return;
            }
            body.emit(PtxStmt::scalar(S::MovU32, bh, [r(kv_base)]));
        } else {
            body.emit(PtxStmt::scalar(S::MadLoU32, bh, [r(kv_base), n(group.into()), g]));
        }
        if self.separate {
            body.emit(PtxStmt::scalar(S::MulLoU32, head, [r("%r_batch"), n(self.batch_stride.into())]));
            body.emit(PtxStmt::scalar(S::SubU32, head, [r(bh), r(head)]));
        }
    }
}

pub(crate) fn bitmap_base(body: &mut impl EmitPtx, (pointer, stride): (&str, &str)) {
    // A row's words (`key_words`: `bits.shape[1]`). A batch row's, `words * Sq`,
    // pass 2^32 at long sequences: the offset is worked in 64 bits.
    body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Param, ty: PtxType::U32, dst: vec!["%r_sf_words".into()], addr: ins::Addr { base: ins::Operand::Symbol(stride.into()), offset: 0 } }));
    body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Param, ty: PtxType::U64, dst: vec!["%rd_sf_bits".into()], addr: ins::Addr { base: ins::Operand::Symbol(pointer.into()), offset: 0 } }));
    body.emit(PtxStmt::scalar(S::CvtaGlobalU64, "%rd_sf_bits", [r("%rd_sf_bits")]));
    body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_sf", [r("%r_sf_words"), r("%r_seq_q")]));
    body.emit(PtxStmt::scalar(S::CvtU64U32, "%rd_sf_ptr", [r("%r_batch")]));
    body.emit(PtxStmt::scalar(S::MulLoU64, "%rd_sf", [r("%rd_sf"), r("%rd_sf_ptr")]));
    body.emit(PtxStmt::scalar(S::ShlB64, "%rd_sf", [r("%rd_sf"), n(2)]));
    body.emit(PtxStmt::scalar(S::AddU64, "%rd_sf_bits", [r("%rd_sf_bits"), r("%rd_sf")]));
}

/// Translate a loop ordinal to the physical row origin. Only the
/// origin is permuted. Slot selection stays on the logical ordinal.
pub(crate) fn emit_row_origin(
    body: &mut impl EmitPtx, order: LoopWalkOrder, step: u32, ordinal: &str, dst: &str,
) {
    let tile = match order {
        LoopWalkOrder::Forward => ordinal,
        LoopWalkOrder::CyclicFull => {
            body.emit_all([
                PtxStmt::scalar(S::AddU32, dst, [r(ordinal), r("%r_cyc_off")]),
                PtxStmt::scalar(S::SetpGeU32, "%p_cyc", [r(dst), r("%r_q_tiles")]),
                PtxStmt::scalar(S::SubU32, "%r_cyc_tmp", [r(dst), r("%r_q_tiles")]),
                PtxStmt::scalar(S::SelpU32, dst, [r("%r_cyc_tmp"), r(dst), r("%p_cyc")]),
            ]);
            dst
        }
        LoopWalkOrder::ReverseCausal => {
            body.emit_all([
                PtxStmt::scalar(S::SubU32, dst, [r("%r_q_tiles"), r(ordinal)]),
                PtxStmt::scalar(S::SubU32, dst, [r(dst), n(1)]),
            ]);
            dst
        }
    };
    body.emit(PtxStmt::scalar(S::MadLoU32, dst, [r(tile), n(step.into()), r("%r_q0")]));
}

pub(crate) fn emit_grouped_ordinal(
    body: &mut impl EmitPtx, tile: &str, group: &str, within: &str,
) {
    body.emit_all([
        PtxStmt::scalar(S::DivU32, group, [r(tile), r("%r_q_tiles")]),
        PtxStmt::scalar(S::MulLoU32, within, [r(group), r("%r_q_tiles")]),
        PtxStmt::scalar(S::SubU32, within, [r(tile), r(within)]),
    ]);
}

impl TileOrder {
    pub(crate) fn emit(self, body: &mut impl EmitPtx, dst: &str, loaded: Option<&str>) {
        match self {
            Self::Banded { peers, copies, reverse, band } => {
                let band = band.map(|(param, rows, group, minimum)| {
                    let reg = loaded.unwrap_or_else(|| {
                        body.emit(PtxStmt::instruction(PtxInst::Load { space: Space::Param, ty: PtxType::U32, dst: vec!["%r_work_extent".into()], addr: Addr { base: Operand::Symbol(param.into()), offset: 0 } }));
                        "%r_work_extent"
                    });
                    (reg, rows, group, minimum)
                });
                emit_causal_tile_outer_remap_banded(body, peers, copies, reverse, dst, band);
            }
            Self::Plane(plane) => emit_support_plane(body, plane, dst),
            Self::Linear { axis, peers, reverse, .. } => {
                let name = Axis::ALL[axis.index()];
                body.emit(PtxStmt::scalar(S::MovU32, dst, [Operand::Special(SpecialReg::Ctaid(name))]));
                if reverse {
                    body.emit_all([
                        PtxStmt::scalar(S::MovU32, "%r_q_last", [Operand::Special(SpecialReg::Nctaid(name))]),
                        PtxStmt::scalar(S::SubU32, "%r_q_last", [r("%r_q_last"), n(1)]),
                        PtxStmt::scalar(S::SubU32, dst, [r("%r_q_last"), r(dst)]),
                    ]);
                }
                if peers > 1 { emit_divide(body, dst, dst, peers); }
            }
        }
    }

    pub(super) fn ordinal(self, body: &mut impl EmitPtx, axis: GridAxis) {
        let dst = "%r_work_worker";
        if let Self::Linear { axis: ordered, .. } = self && axis != ordered {
            let name = Axis::ALL[axis.index()];
            body.emit(PtxStmt::scalar(S::MovU32, dst, [Operand::Special(SpecialReg::Ctaid(name))]));
            return;
        }
        self.emit(body, dst, None);
        match self {
            Self::Linear { copies, .. } | Self::Banded { copies, .. } if
                (axis == GridAxis::X || matches!(self, Self::Linear { .. })) && copies > 1 =>
                emit_divide(body, dst, dst, copies),
            Self::Linear { .. } => {}
            _ => match axis {
                GridAxis::X => {}
                GridAxis::Y => body.emit(PtxStmt::scalar(S::MovU32, dst, [r("%r_cg_y")])),
                GridAxis::Z => body.emit(PtxStmt::scalar(S::MovU32, dst, [r("%r_cg_z")])),
            },
        }
    }
}

/// `dst = src / by` for a constant `by`.
pub(crate) fn emit_divide(body: &mut impl EmitPtx, dst: &str, src: &str, by: u32) {
    if by == 1 {
        body.emit(PtxStmt::scalar(S::MovU32, dst, [r(src)]));
    } else if by.is_power_of_two() {
        body.emit(PtxStmt::scalar(S::ShrU32, dst, [r(src), n((by.trailing_zeros()) as u64)]));
    } else {
        body.emit(PtxStmt::scalar(S::DivU32, dst, [r(src), n(by as u64)]));
    }
}

/// `(q, rem) = (src / by, src % by)` for a constant `by > 0` (`q` and `r` must be distinct; either may alias `src`).
pub(crate) fn emit_div_rem_const(body: &mut impl EmitPtx, (q, rem): (&str, &str), src: &str, by: u32) {
    debug_assert_ne!(q, rem, "quotient and remainder must be distinct registers");
    debug_assert!(by > 0, "divisor must be positive");
    if by == 1 {
        if q != src {
            body.emit(PtxStmt::scalar(S::MovU32, q, [r(src)]));
        }
        body.emit(PtxStmt::scalar(S::MovU32, rem, [n(0)]));
    } else if by.is_power_of_two() {
        let shift = by.trailing_zeros();
        let mask = by - 1;
        if q == src {
            body.emit_all([PtxStmt::scalar(S::AndB32, rem, [r(src), n(mask as u64)]), PtxStmt::scalar(S::ShrU32, q, [r(src), n(shift as u64)])]);
        } else {
            body.emit_all([PtxStmt::scalar(S::ShrU32, q, [r(src), n(shift as u64)]), PtxStmt::scalar(S::AndB32, rem, [r(src), n(mask as u64)])]);
        }
    } else if q == src {
        body.emit_all([PtxStmt::scalar(S::RemU32, rem, [r(src), n(by as u64)]), PtxStmt::scalar(S::DivU32, q, [r(src), n(by as u64)])]);
    } else {
        body.emit_all([PtxStmt::scalar(S::DivU32, q, [r(src), n(by as u64)]), PtxStmt::scalar(S::RemU32, rem, [r(src), n(by as u64)])]);
    }
}

/// Registers used by [`emit_causal_tile_outer_remap_banded`].
pub(crate) fn causal_grid_remap_registers(active: bool) -> Vec<PtxRegDecl> {
    if active {
        vec![
            PtxRegDecl::named(
                PtxType::U32,
                &["%r_cg_y", "%r_cg_z", "%r_cg_t0", "%r_cg_t1", "%r_cg_t2", "%r_cg_t3", "%r_cg_t4"],
            ),
            PtxRegDecl::named(PtxType::Pred, &["%p_cg"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_cg_index", "%rd_cg_copies", "%rd_cg_tile"]),
        ]
    } else {
        Vec::new()
    }
}

/// Lower the same plane as SupportPlane::project. The flattened
/// coordinate can exceed u32 even though each launch axis fits.
pub(crate) fn emit_support_plane(
    body: &mut impl EmitPtx, plane: rime_schedule::tile_graph::SupportPlane, dst: &str,
) {
    body.emit_all([
        PtxStmt::scalar(S::MovU32, "%r_cg_y", [Operand::Special(SpecialReg::Ctaid(Axis::Y))]),
        PtxStmt::scalar(S::MovU32, "%r_cg_t0", [Operand::Special(SpecialReg::Nctaid(Axis::X))]),
        PtxStmt::scalar(S::MovU32, "%r_cg_t1", [Operand::Special(SpecialReg::Ctaid(Axis::X))]),
        PtxStmt::scalar(S::MovU32, "%r_cg_t2", [Operand::Special(SpecialReg::Ctaid(Axis::Z))]),
        PtxStmt::scalar(S::MovU32, "%r_cg_t3", [Operand::Special(SpecialReg::Nctaid(Axis::Z))]),
    ]);
    if plane.peers > 1 {
        emit_divide(body, "%r_cg_t0", "%r_cg_t0", plane.peers);
        emit_divide(body, "%r_cg_t1", "%r_cg_t1", plane.peers);
    }
    body.emit_all([
        PtxStmt::scalar(S::CvtU64U32, "%rd_cg_index", [r("%r_cg_t1")]),
        PtxStmt::scalar(S::MadWideU32, "%rd_cg_index", [r("%r_cg_t2"), r("%r_cg_t0"), r("%rd_cg_index")]),
        PtxStmt::scalar(S::CvtU64U32, "%rd_cg_copies", [r("%r_cg_t3")]),
        PtxStmt::scalar(S::DivU64, "%rd_cg_tile", [r("%rd_cg_index"), r("%rd_cg_copies")]),
        PtxStmt::scalar(S::CvtU32U64, dst, [r("%rd_cg_tile")]),
        PtxStmt::scalar(S::MulLoU32, "%r_cg_t2", [r(dst), r("%r_cg_t3")]),
        PtxStmt::scalar(S::CvtU32U64, "%r_cg_z", [r("%rd_cg_index")]),
        PtxStmt::scalar(S::SubU32, "%r_cg_z", [r("%r_cg_z"), r("%r_cg_t2")]),
    ]);
    if plane.longest_first {
        body.emit(PtxStmt::scalar(S::SubU32, "%r_cg_t0", [r("%r_cg_t0"), n(1)]));
        body.emit(PtxStmt::scalar(S::SubU32, dst, [r("%r_cg_t0"), r(dst)]));
    }
}

/// Bijectively remaps CUDA's 3D CTA/cluster launch order (`x` innermost, then `y`, then `z`) so the
/// causal tile axis `x` (grouped by `group_x ∈ {1, 2}` to keep cluster/split pairs identical, with
/// `inner_x >= 1` head-group tiles folded innermost alongside `(y, z)` when `packed_heads > 1`) becomes
/// outermost (reversed when `reverse_x` for forward/`BackwardDq`, ascending otherwise for KV-stationary
/// backward), while `(y, z, inner_x)` become innermost (maximizing L2 sharing and eliminating causal
/// wave-tail starvation with zero ABI change).
///
/// Optionally partitions `(y, z, inner_x)` copies into balanced L2-bounded head bands
/// (`l2_band = Some((seq_reg, max_rows, copies_per_kv, min_band_ctas))`) using runtime `seq_reg`
/// (`%r_seq_kv` for forward/`BackwardDq`, `%r_seq_q` for KV-stationary backward) so concurrent tiles
/// within each band keep their shared working set L2-resident while keeping every band at or above
/// `min_band_ctas` logical tiles when `min_band_ctas > 0` (`[q+1, ..., q]` balanced division).
///
/// Outputs logical tile index (`tile * inner_x + group`) into `dst_x` and logical `(y, z)` into `(%r_cg_y, %r_cg_z)`.
pub(crate) fn emit_causal_tile_outer_remap_banded(
    body: &mut impl EmitPtx,
    group_x: u32,
    inner_x: u32,
    reverse_x: bool,
    dst_x: &str,
    l2_band: Option<(&str, u32, u32, u32)>,
) {
    debug_assert!(group_x == 1 || group_x == 2);
    debug_assert!(inner_x >= 1);
    debug_assert!(group_x == 1 || inner_x == 1);
    body.emit(PtxStmt::scalar(S::MovU32, "%r_cg_t0", [Operand::Special(SpecialReg::Nctaid(Axis::X))]));
    if group_x == 2 {
        body.emit(PtxStmt::scalar(S::ShrU32, "%r_cg_t0", [r("%r_cg_t0"), n(1)]));
    }
    body.emit_all([
        PtxStmt::scalar(S::MovU32, "%r_cg_y", [Operand::Special(SpecialReg::Nctaid(Axis::Y))]),
        PtxStmt::scalar(S::MovU32, "%r_cg_z", [Operand::Special(SpecialReg::Nctaid(Axis::Z))]),
        PtxStmt::scalar(S::MovU32, "%r_cg_t1", [Operand::Special(SpecialReg::Ctaid(Axis::Z))]),
        PtxStmt::scalar(S::MovU32, dst_x, [Operand::Special(SpecialReg::Ctaid(Axis::Y))]),
        PtxStmt::scalar(S::MadLoU32, "%r_cg_t1", [r("%r_cg_t1"), r("%r_cg_y"), r(dst_x)]),
        PtxStmt::scalar(S::MovU32, dst_x, [Operand::Special(SpecialReg::Ctaid(Axis::X))]),
    ]);
    if group_x == 2 {
        body.emit(PtxStmt::scalar(S::ShrU32, dst_x, [r(dst_x), n(1)]));
    }
    body.emit(PtxStmt::scalar(S::MadLoU32, "%r_cg_t1", [r("%r_cg_t1"), r("%r_cg_t0"), r(dst_x)]));
    if inner_x > 1 {
        emit_divide(body, "%r_cg_t0", "%r_cg_t0", inner_x);
    }
    body.emit(PtxStmt::scalar(S::MulLoU32, dst_x, [r("%r_cg_y"), r("%r_cg_z")]));
    if inner_x > 1 {
        body.emit(PtxStmt::scalar(S::MulLoU32, dst_x, [r(dst_x), n(inner_x as u64)]));
    }
    if let Some((seq_reg, max_rows, copies_per_kv, min_band_ctas)) = l2_band {
        let cpk = copies_per_kv.max(1);
        if cpk == 1 {
            body.emit(PtxStmt::scalar(S::MovU32, "%r_cg_y", [r(dst_x)]));
        } else {
            body.emit(PtxStmt::scalar(S::AddU32, "%r_cg_y", [r(dst_x), n((cpk - 1) as u64)]));
            emit_divide(body, "%r_cg_y", "%r_cg_y", cpk);
        }
        body.emit_all([
            PtxStmt::scalar(S::MaxU32, "%r_cg_t3", [r(seq_reg), n(1)]),
            PtxStmt::scalar(S::MovU32, "%r_cg_t2", [n((max_rows.max(1)) as u64)]),
            PtxStmt::scalar(S::DivU32, "%r_cg_t2", [r("%r_cg_t2"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::MaxU32, "%r_cg_t2", [r("%r_cg_t2"), n(1)]),
        ]);
        if min_band_ctas > 0 {
            if cpk == 1 {
                body.emit_all([
                    PtxStmt::scalar(S::AddU32, "%r_cg_t4", [r("%r_cg_t0"), n((min_band_ctas - 1) as u64)]),
                    PtxStmt::scalar(S::DivU32, "%r_cg_t4", [r("%r_cg_t4"), r("%r_cg_t0")]),
                ]);
            } else {
                body.emit_all([
                    PtxStmt::scalar(S::MulLoU32, "%r_cg_t3", [r("%r_cg_t0"), n(cpk as u64)]),
                    PtxStmt::scalar(S::AddU32, "%r_cg_t4", [r("%r_cg_t3"), n((min_band_ctas - 1) as u64)]),
                    PtxStmt::scalar(S::DivU32, "%r_cg_t4", [r("%r_cg_t4"), r("%r_cg_t3")]),
                ]);
            }
            body.emit_all([
                PtxStmt::scalar(S::MinU32, "%r_cg_t4", [r("%r_cg_t4"), r("%r_cg_y")]),
                PtxStmt::scalar(S::MaxU32, "%r_cg_t2", [r("%r_cg_t2"), r("%r_cg_t4")]),
            ]);
        }
        body.emit_all([
            PtxStmt::scalar(S::MinU32, "%r_cg_t2", [r("%r_cg_t2"), r("%r_cg_y")]),
            PtxStmt::scalar(S::AddU32, "%r_cg_t3", [r("%r_cg_y"), r("%r_cg_t2")]),
            PtxStmt::scalar(S::SubU32, "%r_cg_t3", [r("%r_cg_t3"), n(1)]),
            PtxStmt::scalar(S::DivU32, "%r_cg_t3", [r("%r_cg_t3"), r("%r_cg_t2")]),
        ]);
        if min_band_ctas > 0 {
            body.emit_all([
                PtxStmt::scalar(S::DivU32, "%r_cg_t4", [r("%r_cg_y"), r("%r_cg_t4")]),
                PtxStmt::scalar(S::MinU32, "%r_cg_t3", [r("%r_cg_t3"), r("%r_cg_t4")]),
            ]);
        }
        body.emit_all([
            PtxStmt::scalar(S::DivU32, "%r_cg_t2", [r("%r_cg_y"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::MulLoU32, "%r_cg_t4", [r("%r_cg_t2"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::SubU32, "%r_cg_t4", [r("%r_cg_y"), r("%r_cg_t4")]),
            PtxStmt::scalar(S::AddU32, "%r_cg_t3", [r("%r_cg_t2"), n(1)]),
        ]);
        if cpk > 1 {
            body.emit_all([
                PtxStmt::scalar(S::MulLoU32, "%r_cg_t2", [r("%r_cg_t2"), n(cpk as u64)]),
                PtxStmt::scalar(S::MulLoU32, "%r_cg_t3", [r("%r_cg_t3"), n(cpk as u64)]),
            ]);
        }
        body.emit_all([
            PtxStmt::scalar(S::MulLoU32, "%r_cg_y", [r("%r_cg_t3"), r("%r_cg_t0")]),
            PtxStmt::scalar(S::MulLoU32, "%r_cg_y", [r("%r_cg_y"), r("%r_cg_t4")]),
            PtxStmt::scalar(S::SetpLtU32, "%p_cg", [r("%r_cg_t1"), r("%r_cg_y")]),
            PtxStmt::guarded("%p_cg", true, PtxInst::Scalar { op: S::SubU32, dst: "%r_cg_t1".into(), srcs: vec![r("%r_cg_t1"), r("%r_cg_y")] }),
            PtxStmt::scalar(S::MulLoU32, "%r_cg_t4", [r("%r_cg_t4"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::SelpU32, "%r_cg_t4", [n(0), r("%r_cg_t4"), r("%p_cg")]),
            PtxStmt::scalar(S::SelpU32, "%r_cg_t2", [r("%r_cg_t3"), r("%r_cg_t2"), r("%p_cg")]),
            PtxStmt::scalar(S::MulLoU32, "%r_cg_t3", [r("%r_cg_t2"), r("%r_cg_t0")]),
            PtxStmt::scalar(S::DivU32, "%r_cg_y", [r("%r_cg_t1"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::MulLoU32, "%r_cg_t3", [r("%r_cg_y"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::SubU32, "%r_cg_t1", [r("%r_cg_t1"), r("%r_cg_t3")]),
            PtxStmt::scalar(S::MadLoU32, "%r_cg_t3", [r("%r_cg_y"), r("%r_cg_t2"), r("%r_cg_t4")]),
            PtxStmt::scalar(S::SubU32, dst_x, [r(dst_x), r("%r_cg_t3")]),
            PtxStmt::scalar(S::MinU32, dst_x, [r(dst_x), r("%r_cg_t2")]),
            PtxStmt::scalar(S::DivU32, "%r_cg_y", [r("%r_cg_t1"), r(dst_x)]),
            PtxStmt::scalar(S::MulLoU32, dst_x, [r("%r_cg_y"), r(dst_x)]),
            PtxStmt::scalar(S::SubU32, "%r_cg_t1", [r("%r_cg_t1"), r(dst_x)]),
            PtxStmt::scalar(S::AddU32, "%r_cg_t1", [r("%r_cg_t1"), r("%r_cg_t3")]),
        ]);
    } else {
        body.emit_all([
            PtxStmt::scalar(S::DivU32, "%r_cg_y", [r("%r_cg_t1"), r(dst_x)]),
            PtxStmt::scalar(S::MulLoU32, dst_x, [r("%r_cg_y"), r(dst_x)]),
            PtxStmt::scalar(S::SubU32, "%r_cg_t1", [r("%r_cg_t1"), r(dst_x)]),
        ]);
    }
    if reverse_x {
        body.emit_all([
            PtxStmt::scalar(S::SubU32, "%r_cg_t0", [r("%r_cg_t0"), n(1)]),
            PtxStmt::scalar(S::SubU32, dst_x, [r("%r_cg_t0"), r("%r_cg_y")]),
        ]);
    } else {
        body.emit(PtxStmt::scalar(S::MovU32, dst_x, [r("%r_cg_y")]));
    }
    if inner_x > 1 {
        emit_div_rem_const(body, ("%r_cg_t1", "%r_cg_t0"), "%r_cg_t1", inner_x);
        body.emit(PtxStmt::scalar(S::MadLoU32, dst_x, [r(dst_x), n(inner_x as u64), r("%r_cg_t0")]));
    }
    body.emit_all([
        PtxStmt::scalar(S::DivU32, "%r_cg_y", [r("%r_cg_t1"), r("%r_cg_z")]),
        PtxStmt::scalar(S::MulLoU32, "%r_cg_t0", [r("%r_cg_y"), r("%r_cg_z")]),
        PtxStmt::scalar(S::SubU32, "%r_cg_z", [r("%r_cg_t1"), r("%r_cg_t0")]),
    ]);
}

fn emit_walk_origin(body: &mut impl EmitPtx, depth: impl std::fmt::Display, stagger: bool) {
    let index = format!("%rd_lp{depth}");
    body.emit(if stagger {
        PtxStmt::scalar(S::CvtU64U32, &index, [r("%r_turn")])
    } else {
        PtxStmt::scalar(S::MovU64, &index, [n(0)])
    });
}

fn emit_rslot_u32_addr(body: &mut Vec<PtxStmt>) {
    body.emit(PtxStmt::scalar(S::ShlB32, "%r_step_a", [r("%r_rslot"), n(2)]));
    body.emit(PtxStmt::scalar(S::AddU32, "%r_step_a", [r("%r_step_a"), r("%r_smem")]));
}

fn emit_wait_act_empty(
    body: &mut Vec<PtxStmt>,
    aux: SparseIndexRing,
    depth: u8,
    skip_lbl: &str,
    wait_lbl: &str,
) {
    body.emit(PtxStmt::scalar(S::SetpLtU64, "%p_rskip", [r(&format!("%rd_lp{depth}")), n(aux.stages as u64)]));
    body.emit(PtxStmt::guarded("%p_rskip", false, PtxInst::Bra { target: skip_lbl.to_string() }));
    emit_slot_cursor(body, depth, 0, aux.stages, 0, 1);
    emit_rslot_bar_wait(body, aux.act_empty_off, wait_lbl);
    body.emit(PtxStmt::Label(skip_lbl.to_string()));
}

fn emit_wait_act_full_kidx(
    body: &mut Vec<PtxStmt>,
    aux: SparseIndexRing,
    depth: u8,
    offset_one: bool,
    wait_lbl: &str,
    kidx_reg: &str,
) {
    emit_slot_cursor(body, depth, u32::from(offset_one), aux.stages, 0, 0);
    emit_rslot_bar_wait(body, aux.act_full_off, wait_lbl);
    emit_rslot_u32_addr(body);
    body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Shared, ty: PtxType::U32, dst: vec![kidx_reg.into()], addr: ins::Addr { base: r("%r_step_a"), offset: (aux.stage_kidx_off) as i64 } }));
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
    pub(super) fn initialize(self, body: &mut Vec<PtxStmt>, readers: u32) {
        body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_r0", [r("%r_tid"), n(0)]));
        body.emit(PtxStmt::guarded("%p_r0", true, PtxInst::Bra { target: "L_INDEX_INIT_DONE".into() }));
        body.emit(PtxStmt::scalar(S::NotPred, "%p_r1", [r("%p_leader")]));
        for st in 0..self.stages {
            body.emit(PtxStmt::instruction(PtxInst::MbarInit { addr: ins::Addr { base: r("%r_smem"), offset: (self.act_full_off + 8 * st) as i64 }, arrivals: n(1) }));
            body.emit(PtxStmt::guarded("%p_leader", false, PtxInst::MbarInit { addr: ins::Addr { base: r("%r_smem"), offset: (self.act_empty_off + 8 * st) as i64 }, arrivals: n((readers + 1) as u64) }));
            body.emit(PtxStmt::guarded("%p_r1", false, PtxInst::MbarInit { addr: ins::Addr { base: r("%r_smem"), offset: (self.act_empty_off + 8 * st) as i64 }, arrivals: n(readers as u64) }));
        }
        body.emit(PtxStmt::Label("L_INDEX_INIT_DONE".into()));
        body.emit(PtxStmt::instruction(PtxInst::ProxyFence { cluster: false }));
        body.emit(PtxStmt::instruction(PtxInst::BarSync { id: 0, threads: None, aligned: true }));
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

fn emit_tile_bit_test(body: &mut Vec<PtxStmt>, spec: &Walk<'_>, kv_reg: &str) {
    let tokens = spec.axes.tile_rows / spec.axes.packed;
    body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_any", [n(0)]));
    body.emit(PtxStmt::scalar(S::ShrU32, "%r_bt_w0", [r(kv_reg), n(5)]));
    body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_bt_wstride", [r("%r_seq_q"), n(4)]));
    for qi in 0..tokens.div_ceil(32) {
        let base_q = qi * 32;
        body.emit(PtxStmt::scalar(S::AddU32, "%r_bt_q", [r("%r_q"), r("%r_lane")]));
        if base_q > 0 {
            body.emit(PtxStmt::scalar(S::AddU32, "%r_bt_q", [r("%r_bt_q"), n(base_q as u64)]));
        }
        body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt_qok", [r("%r_bt_q"), r("%r_seq_q")]));
        if (qi + 1) * 32 > tokens {
            body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt", [r("%r_lane"), n((tokens - base_q) as u64)]));
            body.emit(PtxStmt::scalar(S::AndPred, "%p_bt_qok", [r("%p_bt_qok"), r("%p_bt")]));
        }
        body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_bt_ptr", [r("%r_bt_w0"), r("%r_seq_q")]));
        body.emit(PtxStmt::scalar(S::CvtU64U32, "%rd_bt_tmp", [r("%r_bt_q")]));
        body.emit(PtxStmt::scalar(S::AddU64, "%rd_bt_ptr", [r("%rd_bt_ptr"), r("%rd_bt_tmp")]));
        body.emit(PtxStmt::scalar(S::ShlB64, "%rd_bt_ptr", [r("%rd_bt_ptr"), n(2)]));
        body.emit(PtxStmt::scalar(S::AddU64, "%rd_bt_ptr", [r("%rd_bt_ptr"), r("%rd_sf_bits")]));
        for w in 0..2u32 {
            body.emit(PtxStmt::scalar(S::AddU32, "%r_bt_t", [r("%r_bt_w0"), n(w as u64)]));
            body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt_ld", [r("%r_bt_t"), r("%r_sf_words")]));
            body.emit(PtxStmt::scalar(S::AndPred, "%p_bt_ld", [r("%p_bt_ld"), r("%p_bt_qok")]));
            body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_v", [n(0)]));
            body.emit(PtxStmt::guarded("%p_bt_ld", false, PtxInst::Load { space: ins::Space::Global, ty: PtxType::U32, dst: vec!["%r_bt_v".into()], addr: ins::Addr::from("%rd_bt_ptr") }));
            body.emit(PtxStmt::scalar(S::OrB32, "%r_bt_any", [r("%r_bt_any"), r("%r_bt_v")]));
            if w == 0 {
                body.emit(PtxStmt::scalar(S::AddU64, "%rd_bt_ptr", [r("%rd_bt_ptr"), r("%rd_bt_wstride")]));
            }
        }
    }
    body.emit(PtxStmt::scalar(S::SetpNeU32, "%p_bt", [r("%r_bt_any"), n(0)]));
    body.emit(PtxStmt::instruction(PtxInst::VoteBallot { dst: "%r_bt_bal".into(), pred: "%p_bt".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(PtxStmt::scalar(S::SetpNeU32, "%p_bt", [r("%r_bt_bal"), n(0)]));
}

fn scan_batch(spec: &Walk<'_>) -> u32 {
    let tile_tokens = spec.axes.tile_rows / spec.axes.packed;
    if spec.axes.group == 1 && tile_tokens < 32 && 32u32.is_multiple_of(tile_tokens) {
        32 / tile_tokens
    } else {
        1
    }
}

fn row_origin(
    body: &mut Vec<PtxStmt>, spec: &Walk<'_>, dom: LoopDomain,
) -> Result<(), ScheduleLowerError> {
    let index = if spec.axes.group > 1 {
        emit_grouped_ordinal(body, "%r_kidx", "%r_bid_bh", "%r_q");
        "%r_q"
    } else {
        "%r_kidx"
    };
    emit_row_origin(body, dom.walk_order, spec.axes.tile_rows / spec.axes.packed, index, "%r_q");
    spec.group_index.emit(body, r("%r_bid_bh"), ("%r_bid_bh", "%r_q_head"));
    Ok(())
}

fn emit_sparse_scan_start(
    body: &mut Vec<PtxStmt>,
    dom: LoopDomain,
    spec: &Walk<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) -> Result<(), ScheduleLowerError> {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
    let emit_scan_bits_lane = |body: &mut Vec<PtxStmt>, qi: u32| {
        body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_sf", [r("%r_q_tok"), n(4)]));
        body.emit(PtxStmt::scalar(S::AddU64, "%rd_sf_ptr", [r("%rd_sf_start"), r("%rd_sf")]));
        body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Global, ty: PtxType::U32, dst: vec!["%r_bt_lo".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        body.emit(PtxStmt::scalar(S::MaxS32, "%r_bt_lo", [r("%r_bt_lo"), n(0)]));
        body.emit(PtxStmt::scalar(S::AddU64, "%rd_sf_ptr", [r("%rd_sf_end"), r("%rd_sf")]));
        body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Global, ty: PtxType::U32, dst: vec!["%r_bt_hi".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        body.emit(PtxStmt::scalar(S::MaxS32, "%r_bt_hi", [r("%r_bt_hi"), n(0)]));
        body.emit(PtxStmt::scalar(S::MinU32, "%r_bt_hi", [r("%r_bt_hi"), r("%r_seq_kv")]));
        match spec.axes.mask {
            TileMask::Full => {}
            TileMask::LowerTriangle => body.emit_all([
                PtxStmt::scalar(S::AddU32, "%r_step_b", [r("%r_q_tok"), n(1)]),
                PtxStmt::scalar(S::MinU32, "%r_bt_hi", [r("%r_bt_hi"), r("%r_step_b")]),
            ]),
            TileMask::LowerBand { width: window_size } => body.emit_all([
                PtxStmt::scalar(S::AddU32, "%r_step_b", [r("%r_q_tok"), n(1)]),
                PtxStmt::scalar(S::MinU32, "%r_bt_hi", [r("%r_bt_hi"), r("%r_step_b")]),
                PtxStmt::scalar(S::SubU32, "%r_step_a", [r("%r_step_b"), n(window_size as u64)]),
                PtxStmt::scalar(S::SetpLtU32, "%p_m2", [r("%r_step_b"), n(window_size as u64)]),
                PtxStmt::scalar(S::SelpU32, "%r_step_a", [n(0), r("%r_step_a"), r("%p_m2")]),
                PtxStmt::scalar(S::MaxU32, "%r_bt_lo", [r("%r_bt_lo"), r("%r_step_a")]),
            ]),
        }
        body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_bt_ptr", [r("%r_bt_w0"), r("%r_seq_q")]));
        body.emit(PtxStmt::scalar(S::CvtU64U32, "%rd_sf", [r("%r_q_tok")]));
        body.emit(PtxStmt::scalar(S::AddU64, "%rd_bt_ptr", [r("%rd_bt_ptr"), r("%rd_sf")]));
        body.emit(PtxStmt::scalar(S::ShlB64, "%rd_bt_ptr", [r("%rd_bt_ptr"), n(2)]));
        body.emit(PtxStmt::scalar(S::AddU64, "%rd_bt_ptr", [r("%rd_sf_bits"), r("%rd_bt_ptr")]));
        for w in 0..4u32 {
            let (k0_off, k1_off) = (w * 32, (w + 1) * 32);
            body.emit(if k0_off == 0 {
                PtxStmt::scalar(S::MovU32, "%r_vm_lo", [r("%r_kv_base")])
            } else {
                PtxStmt::scalar(S::AddU32, "%r_vm_lo", [r("%r_kv_base"), n(k0_off.into())])
            });
            body.emit(PtxStmt::scalar(S::AddU32, "%r_vm_hi", [r("%r_kv_base"), n(k1_off as u64)]));
            body.emit(PtxStmt::scalar(S::MaxU32, "%r_step_a", [r("%r_bt_lo"), r("%r_vm_lo")]));
            body.emit(PtxStmt::scalar(S::MinU32, "%r_step_b", [r("%r_bt_hi"), r("%r_vm_hi")]));
            body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_mask", [r("%r_step_a"), r("%r_step_b")]));
            body.emit(PtxStmt::scalar(S::SubU32, "%r_vm_t", [r("%r_step_b"), r("%r_step_a")]));
            body.emit(PtxStmt::scalar(S::SelpU32, "%r_vm_t", [r("%r_vm_t"), n(1), r("%p_mask")]));
            body.emit(PtxStmt::scalar(S::SubU32, "%r_vm_t", [n(32), r("%r_vm_t")]));
            body.emit(PtxStmt::scalar(S::ShrU32, "%r_bt_rm", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF)), r("%r_vm_t")]));
            body.emit(PtxStmt::scalar(S::SubU32, "%r_step_a", [r("%r_step_a"), r("%r_vm_lo")]));
            body.emit(PtxStmt::scalar(S::SelpU32, "%r_step_a", [r("%r_step_a"), n(0), r("%p_mask")]));
            body.emit(PtxStmt::scalar(S::ShlB32, "%r_bt_rm", [r("%r_bt_rm"), r("%r_step_a")]));
            body.emit(PtxStmt::scalar(S::SelpU32, "%r_bt_rm", [r("%r_bt_rm"), n(0), r("%p_mask")]));
            body.emit(PtxStmt::scalar(S::AddU32, "%r_step_a", [r("%r_bt_w0"), n(w as u64)]));
            body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_m2", [r("%r_step_a"), r("%r_sf_words")]));
            body.emit(PtxStmt::scalar(S::AndPred, "%p_m2", [r("%p_m2"), r("%p_mask")]));
            body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_bw", [n(0)]));
            body.emit(PtxStmt::guarded("%p_m2", false, PtxInst::Load { space: ins::Space::Global, ty: PtxType::U32, dst: vec!["%r_bt_bw".into()], addr: ins::Addr::from("%rd_bt_ptr") }));
            body.emit(PtxStmt::scalar(S::AndB32, "%r_bt_bw", [r("%r_bt_bw"), r("%r_bt_rm")]));
            body.emit(PtxStmt::scalar(S::OrB32, "%r_bt_any", [r("%r_bt_any"), r("%r_bt_bw")]));
            body.emit(PtxStmt::guarded("%p_leader", w >= 2, PtxInst::Scalar {
                op: S::MovU32, dst: format!("%r_bt_s{qi}_{}", w & 1).into(), srcs: vec![r("%r_bt_bw")],
            }));
            if w < 3 {
                body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_sf", [r("%r_seq_q"), n(4)]));
                body.emit(PtxStmt::scalar(S::AddU64, "%rd_bt_ptr", [r("%rd_bt_ptr"), r("%rd_sf")]));
            }
        }
    };
    body.emit(PtxStmt::scalar(S::MovU64, &format!("%rd_lp{depth}"), [n(0)]));
    body.emit(PtxStmt::scalar(S::MovU32, "%r_kidx", [n(0)]));
    body.emit(PtxStmt::scalar(S::ShrU32, "%r_bt_w0", [r("%r_kv_base"), n(5)]));
    body.emit(PtxStmt::Label(format!("L_LP_{loop_id}")));
    body.emit(PtxStmt::scalar(S::SetpGeU32, "%p_done", [r("%r_kidx"), r("%r_tiles")]));
    body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
    bitmap_base(body, spec.bitmap.ok_or_else(|| ScheduleLowerError::Emit("sparse traversal needs a bitmap".into()))?);
    body.emit(PtxStmt::Label(format!("L_SPARSE_FSCAN_{loop_id}")));
    if batch > 1 {
        body.emit(PtxStmt::scalar(S::MadLoU32, "%r_q", [r("%r_kidx"), n(tile_tokens as u64), r("%r_q0")]));
        body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_any", [n(0)]));
        body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_s0_0", [n(0)]));
        body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_s0_1", [n(0)]));
        body.emit(PtxStmt::scalar(S::AddU32, "%r_q_tok", [r("%r_q"), r("%r_lane")]));
        body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_in_q", [r("%r_q_tok"), r("%r_seq_q")]));
        body.emit(PtxStmt::scalar(S::SubU32, "%r_step_a", [r("%r_tiles"), r("%r_kidx")]));
        body.emit(PtxStmt::scalar(S::MulLoU32, "%r_step_a", [r("%r_step_a"), n(tile_tokens as u64)]));
        body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt_ok", [r("%r_lane"), r("%r_step_a")]));
        body.emit(PtxStmt::scalar(S::AndPred, "%p_in_q", [r("%p_in_q"), r("%p_bt_ok")]));
        body.emit(PtxStmt::guarded("%p_in_q", true, PtxInst::Bra { target: format!("L_SPARSE_SCSK_{loop_id}_0") }));
        emit_scan_bits_lane(body, 0);
        body.emit(PtxStmt::Label(format!("L_SPARSE_SCSK_{loop_id}_0")));
    } else {
        row_origin(body, spec, dom)?;
        body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_any", [n(0)]));
        for qi in 0..q_iters {
            let off_q = qi * 32;
            body.emit(PtxStmt::scalar(S::MovU32, &format!("%r_bt_s{qi}_0"), [n(0)]));
            body.emit(PtxStmt::scalar(S::MovU32, &format!("%r_bt_s{qi}_1"), [n(0)]));
            body.emit(PtxStmt::scalar(S::AddU32, "%r_step_a", [r("%r_lane"), n(off_q as u64)]));
            body.emit(PtxStmt::scalar(S::AddU32, "%r_q_tok", [r("%r_q"), r("%r_step_a")]));
            body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_in_q", [r("%r_q_tok"), r("%r_seq_q")]));
            if tile_tokens < (qi + 1) * 32 {
                body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt_ok", [r("%r_step_a"), n(tile_tokens as u64)]));
                body.emit(PtxStmt::scalar(S::AndPred, "%p_in_q", [r("%p_in_q"), r("%p_bt_ok")]));
            }
            body.emit(PtxStmt::guarded("%p_in_q", true, PtxInst::Bra { target: format!("L_SPARSE_SCSK_{loop_id}_{qi}") }));
            emit_scan_bits_lane(body, qi);
            body.emit(PtxStmt::Label(format!("L_SPARSE_SCSK_{loop_id}_{qi}")));
        }
    }
    body.emit(PtxStmt::scalar(S::SetpNeU32, "%p_done", [r("%r_bt_any"), n(0)]));
    body.emit(PtxStmt::instruction(PtxInst::VoteBallot { dst: "%r_bt_any".into(), pred: "%p_done".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_done", [r("%r_bt_any"), n(0)]));
    body.emit(PtxStmt::guarded("%p_done", true, PtxInst::Bra { target: format!("L_SPARSE_HIT_{loop_id}") }));
    body.emit(PtxStmt::scalar(S::AddU32, "%r_kidx", [r("%r_kidx"), n(batch as u64)]));
    body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_done", [r("%r_kidx"), r("%r_tiles")]));
    body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_SPARSE_FSCAN_{loop_id}") }));
    body.emit(PtxStmt::instruction(PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
    body.emit(PtxStmt::Label(format!("L_SPARSE_HIT_{loop_id}")));
    if batch > 1 {
        let sub_mask = (1u32 << tile_tokens) - 1;
        spec.group_index.emit(body, n(0), ("%r_bid_bh", "%r_q_head"));
        body.emit(PtxStmt::scalar(S::MovU32, "%r_bt_lo", [n(0)]));
        body.emit(PtxStmt::Label(format!("L_SPARSE_SUB_{loop_id}")));
        body.emit(PtxStmt::scalar(S::AndB32, "%r_step_a", [r("%r_bt_any"), n(sub_mask as u64)]));
        body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_done", [r("%r_step_a"), n(0)]));
        body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_SPARSE_SUB_SK_{loop_id}") }));
    }
    if spec.axes.max_tiles > aux.stages {
        emit_wait_act_empty(body, aux, depth as u8, &format!("L_SPARSE_AE_GO_{loop_id}"), &format!("L_SPARSE_AE_W_{loop_id}"));
    }
    Ok(())
}

pub(super) fn emit_sparse_publish(
    body: &mut Vec<PtxStmt>,
    spec: &Walk<'_>,
    aux: SparseIndexRing,
    op_idx: usize,
    depth: u8,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    emit_slot_cursor(body, depth, 0, aux.stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.emit(PtxStmt::guarded("%p_l0", false, PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r("%r_kidx")], addr: ins::Addr { base: r("%r_step_a"), offset: (aux.stage_kidx_off) as i64 } }));
    body.emit(PtxStmt::scalar(S::MadLoU32, "%r_qb_addr", [r("%r_rslot"), n((tile_tokens * 8) as u64), r("%r_smem")]));
    body.emit(PtxStmt::scalar(S::AddU32, "%r_qb_addr", [r("%r_qb_addr"), n(aux.q_bits_off as u64)]));
    if batch > 1 {
        body.emit(PtxStmt::scalar(S::SubU32, "%r_step_a", [r("%r_lane"), r("%r_bt_lo")]));
        body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt_ok", [r("%r_step_a"), n(tile_tokens as u64)]));
        body.emit(PtxStmt::scalar(S::SelpU32, "%r_step_a", [r("%r_step_a"), n(0), r("%p_bt_ok")]));
        body.emit(PtxStmt::scalar(S::ShlB32, "%r_step_a", [r("%r_step_a"), n(3)]));
        body.emit(PtxStmt::scalar(S::AddU32, "%r_qb_addr", [r("%r_qb_addr"), r("%r_step_a")]));
        body.emit(PtxStmt::guarded("%p_bt_ok", false, PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r("%r_bt_s0_0"), r("%r_bt_s0_1")], addr: ins::Addr::from("%r_qb_addr") }));
    } else {
        body.emit(PtxStmt::scalar(S::ShlB32, "%r_step_a", [r("%r_lane"), n(3)]));
        body.emit(PtxStmt::scalar(S::AddU32, "%r_qb_addr", [r("%r_qb_addr"), r("%r_step_a")]));
        for qi in 0..tile_tokens.div_ceil(32) {
            let off_q = qi * 32;
            if tile_tokens < (qi + 1) * 32 {
                body.emit(PtxStmt::scalar(S::AddU32, "%r_step_a", [r("%r_lane"), n(off_q as u64)]));
                body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_bt_ok", [r("%r_step_a"), n(tile_tokens as u64)]));
                body.emit(PtxStmt::guarded("%p_bt_ok", false, PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r(&format!("%r_bt_s{qi}_0")), r(&format!("%r_bt_s{qi}_1"))], addr: ins::Addr { base: r("%r_qb_addr"), offset: (off_q * 8) as i64 } }));
            } else {
                body.emit(PtxStmt::instruction(PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r(&format!("%r_bt_s{qi}_0")), r(&format!("%r_bt_s{qi}_1"))], addr: ins::Addr { base: r("%r_qb_addr"), offset: (off_q * 8) as i64 } }));
            }
        }
    }
    emit_rslot_bar_arrive(body, aux.act_full_off, &format!("L_SPARSE_AF_D_{op_idx}"));
}

fn emit_sparse_scan_end(
    body: &mut Vec<PtxStmt>,
    spec: &Walk<'_>,
    aux: SparseIndexRing,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = scan_batch(spec);
    body.emit(PtxStmt::scalar(S::AddU64, &format!("%rd_lp{depth}"), [r(&format!("%rd_lp{depth}")), n(1)]));
    if batch > 1 {
        body.emit(PtxStmt::Label(format!("L_SPARSE_SUB_SK_{loop_id}")));
    }
    body.emit(PtxStmt::scalar(S::AddU32, "%r_kidx", [r("%r_kidx"), n(1)]));
    if batch > 1 {
        body.emit(PtxStmt::scalar(S::AddU32, "%r_q", [r("%r_q"), n(tile_tokens as u64)]));
        body.emit(PtxStmt::scalar(S::AddU32, "%r_bt_lo", [r("%r_bt_lo"), n(tile_tokens as u64)]));
        body.emit(PtxStmt::scalar(S::ShrU32, "%r_bt_any", [r("%r_bt_any"), n(tile_tokens as u64)]));
        body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_done", [r("%r_bt_lo"), n(32)]));
        body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_SPARSE_SUB_{loop_id}") }));
    }
    body.emit(PtxStmt::instruction(PtxInst::Bra { target: format!("L_LP_{loop_id}") }));
    body.emit(PtxStmt::Label(format!("L_LPE_{loop_id}")));
    for s_idx in 0..2u32 {
        if spec.axes.max_tiles.saturating_add(s_idx) >= aux.stages {
            emit_wait_act_empty(body, aux, depth as u8, &format!("L_SPARSE_SENT_{loop_id}_{s_idx}"), &format!("L_SPARSE_SAE_{loop_id}_{s_idx}"));
        }
        emit_slot_cursor(body, depth as u8, 0, aux.stages, 0, 0);
        emit_rslot_u32_addr(body);
        body.emit(PtxStmt::scalar(S::MovU32, "%r_step_b", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(PtxStmt::guarded("%p_l0", false, PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r("%r_step_b")], addr: ins::Addr { base: r("%r_step_a"), offset: (aux.stage_kidx_off) as i64 } }));
        emit_rslot_bar_arrive(body, aux.act_full_off, &format!("L_SPARSE_SENTD_{loop_id}_{s_idx}"));
        if s_idx == 0 {
            body.emit(PtxStmt::scalar(S::AddU64, &format!("%rd_lp{depth}"), [r(&format!("%rd_lp{depth}")), n(1)]));
        }
    }
}

pub(crate) fn emit_sparse_mma_probe(
    body: &mut Vec<PtxStmt>,
    aux: SparseIndexRing,
    depth: u8,
    offset_one: bool,
    on_end_lbl: &str,
    tag: &str,
) {
    emit_wait_act_full_kidx(body, aux, depth, offset_one, &format!("L_SPARSE_MAF_{tag}"), "%r_step_b");
    if offset_one {
        body.emit(PtxStmt::scalar(S::SetpNeU32, "%p_has_next", [r("%r_step_b"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(PtxStmt::guarded("%p_has_next", true, PtxInst::Bra { target: on_end_lbl.to_string() }));
    } else {
        body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_done", [r("%r_step_b"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: on_end_lbl.to_string() }));
    }
    emit_rslot_bar_arrive(body, aux.act_empty_off, &format!("L_SPARSE_MAE_{tag}"));
}

pub(super) fn emit_loop_start(
    body: &mut Vec<PtxStmt>,
    spec: &Walk<'_>,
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
        body.emit(PtxStmt::Label(format!("L_LP_{loop_id}")));
        emit_wait_act_full_kidx(body, aux, depth as u8, false, &format!("L_SPARSE_{}_{loop_id}", if is_comp { "CAF" } else { "PAF" }), "%r_kidx");
        body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_done", [r("%r_kidx"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
        if is_comp {
            let half_tokens = aux.tile_tokens / 2;
            let head_mask = if spec.axes.packed == 32 { 0xFFFF_FFFFu32 } else { (1u32 << spec.axes.packed) - 1 };
            body.emit(PtxStmt::scalar(S::MadLoU32, "%r_qb_addr", [r("%r_rslot"), n((aux.tile_tokens * 8) as u64), r("%r_smem")]));
            body.emit(PtxStmt::scalar(S::AddU32, "%r_qb_addr", [r("%r_qb_addr"), n(aux.q_bits_off as u64)]));
            body.emit(PtxStmt::scalar(S::MadLoU32, "%r_qb_addr", [r("%r_half"), n((half_tokens * 8) as u64), r("%r_qb_addr")]));
            body.emit(PtxStmt::scalar(S::AddU32, "%r_qb_addr", [r("%r_qb_addr"), r("%r_kv_woff")]));
            body.emit(PtxStmt::scalar(S::MovU32, "%r_vm0", [n(0)]));
            if half_tokens <= 8 {
                for t in 0..half_tokens {
                    body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Shared, ty: PtxType::U32, dst: vec!["%r_vm_t".into()], addr: ins::Addr { base: r("%r_qb_addr"), offset: (t * 8) as i64 } }));
                    body.emit(PtxStmt::scalar(S::AndB32, "%r_vm_t", [r("%r_vm_t"), r("%r_kv_bit")]));
                    body.emit(PtxStmt::scalar(S::SetpNeU32, "%p_mask", [r("%r_vm_t"), n(0)]));
                    body.emit(PtxStmt::guarded("%p_mask", false, PtxInst::Scalar { op: S::OrB32, dst: "%r_vm0".into(), srcs: vec![r("%r_vm0"), n((head_mask << (t * spec.axes.packed)) as u64)] }));
                }
            } else {
                let l_sv = format!("L_SPARSE_SV_{loop_id}");
                body.emit(PtxStmt::scalar(S::MovU32, "%r_vm_lo", [n(0)]));
                body.emit(PtxStmt::scalar(S::MovU32, "%r_vm_hi", [n(head_mask as u64)]));
                body.emit(PtxStmt::Label(l_sv.to_string()));
                body.emit(PtxStmt::instruction(PtxInst::NoUnroll));
                body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Shared, ty: PtxType::U32, dst: vec!["%r_vm_t".into()], addr: ins::Addr::from("%r_qb_addr") }));
                body.emit(PtxStmt::scalar(S::AndB32, "%r_vm_t", [r("%r_vm_t"), r("%r_kv_bit")]));
                body.emit(PtxStmt::scalar(S::SetpNeU32, "%p_mask", [r("%r_vm_t"), n(0)]));
                body.emit(PtxStmt::guarded("%p_mask", false, PtxInst::Scalar { op: S::OrB32, dst: "%r_vm0".into(), srcs: vec![r("%r_vm0"), r("%r_vm_hi")] }));
                body.emit(PtxStmt::scalar(S::AddU32, "%r_qb_addr", [r("%r_qb_addr"), n(8)]));
                body.emit(PtxStmt::scalar(S::ShlB32, "%r_vm_hi", [r("%r_vm_hi"), n(spec.axes.packed as u64)]));
                body.emit(PtxStmt::scalar(S::AddU32, "%r_vm_lo", [r("%r_vm_lo"), n(1)]));
                body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_mask", [r("%r_vm_lo"), n(half_tokens as u64)]));
                body.emit(PtxStmt::guarded("%p_mask", false, PtxInst::Bra { target: l_sv.to_string() }));
            }
            body.emit(PtxStmt::scalar(S::SelpU32, "%r_vm0", [r("%r_vm0"), n(0), r("%p_in_kv")]));
            body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_vm", [r("%r_vm0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            body.emit(PtxStmt::instruction(PtxInst::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_vm", [r("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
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
            body.emit(PtxStmt::scalar(S::MovU32, "%r_kidx", [n(0)]));
            body.emit(PtxStmt::Label(format!("L_LP_{loop_id}")));
            body.emit(PtxStmt::scalar(S::SetpGeU32, "%p_done", [r("%r_kidx"), r("%r_tiles")]));
            body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
            body.emit(PtxStmt::scalar(S::MadLoU32, "%r_kv_base", [r("%r_kidx"), n(dom.tile_step as u64), r("%r_q0")]));
            emit_tile_bit_test(body, spec, "%r_kv_base");
            body.emit(PtxStmt::guarded("%p_bt", true, PtxInst::Bra { target: format!("L_LP_CONT_{loop_id}") }));
        } else {
            body.emit(PtxStmt::Label(format!("L_LP_{loop_id}")));
        }
        return Ok(());
    }
    body.emit(PtxStmt::Label(format!("L_LP_{loop_id}")));
    body.emit(PtxStmt::scalar(S::CvtU32U64, "%r_kidx", [r(&format!("%rd_lp{depth}"))]));
    body.emit(PtxStmt::scalar(S::SetpGeU32, "%p_done", [r("%r_kidx"), r("%r_tiles")]));
    body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
    if spec.axes.walk_columns {
        body.emit(PtxStmt::scalar(S::MadLoU32, "%r_kv_base", [r("%r_kidx"), n(dom.tile_step as u64), r("%r_q0")]));
    } else {
        row_origin(body, spec, dom)?;
    }
    Ok(())
}

pub(super) fn emit_loop_end(
    body: &mut Vec<PtxStmt>,
    spec: &Walk<'_>,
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
    body.emit(PtxStmt::scalar(S::AddU64, &format!("%rd_lp{depth}"), [r(&format!("%rd_lp{depth}")), n(step as u64)]));
    if !dom.ping_pong_wgs && dom.sparse.is_some() && role_kind == RoleKind::Producer {
        body.emit(PtxStmt::Label(format!("L_LP_CONT_{loop_id}")));
        body.emit(PtxStmt::scalar(S::AddU32, "%r_kidx", [r("%r_kidx"), n(1)]));
    }
    body.emit(PtxStmt::instruction(PtxInst::Bra { target: format!("L_LP_{loop_id}") }));
    body.emit(PtxStmt::Label(format!("L_LPE_{loop_id}")));
    if !dom.ping_pong_wgs
        && dom.sparse.is_some()
        && role_kind == RoleKind::Producer
        && let Some((stages, k_full_off, k_empty_off, aux_off)) = sparse_prod_sentinel
    {
        let aux = IndexSlots::at(aux_off);
        let (l_sent_go, l_sent_done) = (format!("L_SENT_GO_{loop_id}"), format!("L_SENT_DONE_{loop_id}"));
        if spec.axes.max_tiles >= stages {
            body.emit(PtxStmt::scalar(S::SetpLtU64, "%p_rskip", [r(&format!("%rd_lp{depth}")), n(stages as u64)]));
            body.emit(PtxStmt::guarded("%p_rskip", false, PtxInst::Bra { target: l_sent_go.to_string() }));
            emit_slot_cursor(body, depth as u8, 0, stages, 0, 1);
            emit_rslot_bar_wait(body, k_empty_off, &format!("L_SENT_W_{loop_id}"));
            body.emit(PtxStmt::Label(l_sent_go.to_string()));
        }
        emit_slot_cursor(body, depth as u8, 0, stages, 0, 0);
        body.emit(PtxStmt::guarded("%p_l0", true, PtxInst::Bra { target: l_sent_done.to_string() }));
        emit_rslot_u32_addr(body);
        body.emit(PtxStmt::instruction(PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))], addr: ins::Addr { base: r("%r_step_a"), offset: (aux.stage_kv_off) as i64 } }));
        emit_rslot_bar_addr(body, k_full_off);
        body.emit(PtxStmt::instruction(PtxInst::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
        body.emit(PtxStmt::Label(l_sent_done.to_string()));
    }
    Ok(())
}

pub(crate) fn emit_index_publish(body: &mut Vec<PtxStmt>, depth: u8, stages: u32, aux_off: u32) {
    let aux = IndexSlots::at(aux_off);
    emit_slot_cursor(body, depth, 0, stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.emit(PtxStmt::guarded("%p_l0", false, PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r("%r_kv_base")], addr: ins::Addr { base: r("%r_step_a"), offset: (aux.stage_kv_off) as i64 } }));
    body.emit(PtxStmt::instruction(PtxInst::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
}

pub(crate) fn emit_index_handoff(
    body: &mut Vec<PtxStmt>,
    (op_idx, loop_id, depth, stages): (usize, usize, u8, u32),
    aux_off: u32,
    (s_full_off, dp_full_off): (u32, u32),
) {
    let aux = IndexSlots::at(aux_off);
    let l_go = format!("L_SP_MMA_GO_{op_idx}");
    emit_slot_cursor(body, depth, 0, stages, 0, 0);
    emit_rslot_u32_addr(body);
    body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Shared, ty: PtxType::U32, dst: vec!["%r_kv_base".into()], addr: ins::Addr { base: r("%r_step_a"), offset: (aux.stage_kv_off) as i64 } }));
    body.emit(PtxStmt::guarded("%p_mma", false, PtxInst::Store { space: ins::Space::Shared, ty: PtxType::U32, src: vec![r("%r_kv_base")], addr: ins::Addr { base: r("%r_smem"), offset: (aux.s_kv_off) as i64 } }));
    body.emit(PtxStmt::instruction(PtxInst::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(PtxStmt::guarded("%p_mma", false, PtxInst::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: r("%r_smem"), offset: s_full_off as i64 }, expect_tx: None }));
    body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_done", [r("%r_kv_base"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    body.emit(PtxStmt::guarded("%p_done", true, PtxInst::Bra { target: l_go.to_string() }));
    body.emit(PtxStmt::guarded("%p_mma", false, PtxInst::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: r("%r_smem"), offset: s_full_off as i64 }, expect_tx: None }));
    body.emit(PtxStmt::guarded("%p_mma", false, PtxInst::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: r("%r_smem"), offset: dp_full_off as i64 }, expect_tx: None }));
    body.emit(PtxStmt::instruction(PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
    body.emit(PtxStmt::Label(l_go.to_string()));
}

pub(crate) fn emit_index_test(body: &mut Vec<PtxStmt>, loop_id: usize, aux_off: u32) {
    let aux = IndexSlots::at(aux_off);
    body.emit(PtxStmt::instruction(PtxInst::Load { space: ins::Space::Shared, ty: PtxType::U32, dst: vec!["%r_kv_base".into()], addr: ins::Addr { base: r("%r_smem"), offset: (aux.s_kv_off) as i64 } }));
    body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_done", [r("%r_kv_base"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    body.emit(PtxStmt::guarded("%p_done", false, PtxInst::Bra { target: format!("L_LPE_{loop_id}") }));
}

pub(crate) fn emit_warp_all_visible(body: &mut impl EmitPtx) {
    body.emit(PtxStmt::scalar(S::AndB32, "%r_vm_t", [r("%r_vm0"), r("%r_vm1")]));
    body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_vm", [r("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    body.emit(PtxStmt::instruction(PtxInst::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_vm", [r("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
}

pub(crate) fn emit_stats_row_offset(body: &mut impl EmitPtx, (bh, tok): (&str, &str), tmp: &str) {
    body.emit(PtxStmt::scalar(S::MulWideU32, "%rd_off", [r(bh), r("%r_seq_q")]));
    body.emit(PtxStmt::scalar(S::CvtU64U32, tmp, [r(tok)]));
    body.emit(PtxStmt::scalar(S::AddU64, "%rd_off", [r("%rd_off"), r(tmp)]));
    body.emit(PtxStmt::scalar(S::ShlB64, "%rd_off", [r("%rd_off"), n(2)]));
}
pub(super) fn emit_column_mask(body: &mut Vec<PtxStmt>, spec: &Reduction<'_>, base: &str, width: u32) {
    body.emit(if spec.axes.mask == TileMask::Full {
        PtxStmt::scalar(S::MovU32, "%r_vm_lo", [r(base)])
    } else {
        PtxStmt::scalar(S::MaxU32, "%r_vm_lo", [r(base), r("%r_kv_tok")])
    });
    body.emit(PtxStmt::scalar(S::AddU32, "%r_vm_hi", [r(base), n(width.into())]));
    body.emit(PtxStmt::scalar(S::MinU32, "%r_vm_hi", [r("%r_vm_hi"), r("%r_seq_q")]));
    if let TileMask::LowerBand { width } = spec.axes.mask {
        body.emit(PtxStmt::scalar(S::AddU32, "%r_vm_t", [r("%r_kv_tok"), n(width as u64)]));
        body.emit(PtxStmt::scalar(S::MinU32, "%r_vm_hi", [r("%r_vm_hi"), r("%r_vm_t")]));
    }
    body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_vm", [r("%r_vm_lo"), r("%r_vm_hi")]));
    body.emit(PtxStmt::scalar(S::AndPred, "%p_vm", [r("%p_vm"), r("%p_in_kv")]));
    body.emit(PtxStmt::scalar(S::SubU32, "%r_vm_t", [r("%r_vm_hi"), r("%r_vm_lo")]));
    body.emit(PtxStmt::scalar(S::SubU32, "%r_vm_lo", [r("%r_vm_lo"), r(base)]));
    body.emit(PtxStmt::scalar(S::SubU32, "%r_vm_hi", [n(width as u64), r("%r_vm_t")]));
    let (mask, ones, shr, shl, select) = if width == 32 {
        ("%r_vm0", u64::from(u32::MAX), S::ShrU32, S::ShlB32, S::SelpB32)
    } else {
        ("%rd_vm", u64::MAX, S::ShrU64, S::ShlB64, S::SelpB64)
    };
    body.emit(PtxStmt::scalar(shr, mask, [ins::Operand::Imm(ins::Imm::Hex(ones)), r("%r_vm_hi")]));
    body.emit(PtxStmt::scalar(shl, mask, [r(mask), r("%r_vm_lo")]));
    body.emit(PtxStmt::scalar(select, mask, [r(mask), n(0), r("%p_vm")]));
    if width == 32 {
        body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_vm", [r("%r_vm0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(PtxStmt::instruction(PtxInst::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(PtxStmt::scalar(S::SetpEqU32, "%p_vm", [r("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    } else {
        body.emit(PtxStmt::instruction(PtxInst::Unpack { wide: true, dst: vec!["%r_vm0".into(), "%r_vm1".into()], src: "%rd_vm".into() }));
        emit_warp_all_visible(body);
    }
    if spec.transform.zero_singleton {
        body.emit(PtxStmt::scalar(S::SetpLeU32, "%p_kv_le1", [r("%r_seq_kv"), n(1)]));
        match spec.axes.mask {
            TileMask::Full => body.emit_all([
                PtxStmt::scalar(S::MovPred, "%p_any_sg", [r("%p_kv_le1")]),
                PtxStmt::scalar(S::NotPred, "%p_m2", [r("%p_any_sg")]),
                PtxStmt::scalar(S::AndPred, "%p_vm", [r("%p_vm"), r("%p_m2")]),
            ]),
            TileMask::LowerTriangle => body.emit_all([
                PtxStmt::scalar(S::SetpEqU32, "%p_any_sg", [r(base), n(0)]),
                PtxStmt::scalar(S::OrPred, "%p_any_sg", [r("%p_any_sg"), r("%p_kv_le1")]),
                PtxStmt::scalar(S::NotPred, "%p_m2", [r("%p_any_sg")]),
                PtxStmt::scalar(S::AndPred, "%p_vm", [r("%p_vm"), r("%p_m2")]),
            ]),
            TileMask::LowerBand { width: 1 } => {
                body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_vm", [r("%r_tid"), n(0)]));
            }
            TileMask::LowerBand { .. } => body.emit_all([
                PtxStmt::scalar(S::SetpEqU32, "%p_any_sg", [r(base), n(0)]),
                PtxStmt::scalar(S::OrPred, "%p_any_sg", [r("%p_any_sg"), r("%p_kv_le1")]),
                PtxStmt::scalar(S::AddU32, "%r_vm_t", [r(base), n((width - 1) as u64)]),
                PtxStmt::scalar(S::SetpGeU32, "%p_m2", [r("%r_vm_t"), r("%r_sg_cut")]),
                PtxStmt::scalar(S::OrPred, "%p_any_sg", [r("%p_any_sg"), r("%p_m2")]),
                PtxStmt::scalar(S::NotPred, "%p_m2", [r("%p_any_sg")]),
                PtxStmt::scalar(S::AndPred, "%p_vm", [r("%p_vm"), r("%p_m2")]),
            ]),
        }
    }
}

pub(super) fn emit_whole_tile_pred(body: &mut Vec<PtxStmt>, spec: &Reduction<'_>) {
    body.emit(PtxStmt::scalar(S::AddU32, "%r_step_a", [r("%r_kv_wg_base"), n(63)]));
    body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_whole", [r("%r_step_a"), r("%r_seq_kv")]));
    body.emit(PtxStmt::scalar(S::AddU32, "%r_step_b", [r("%r_q"), n((spec.axes.tile_rows - 1) as u64)]));
    body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_m2", [r("%r_step_b"), r("%r_seq_q")]));
    body.emit(PtxStmt::scalar(S::AndPred, "%p_whole", [r("%p_whole"), r("%p_m2")]));
    match spec.axes.mask {
        TileMask::Full => {}
        TileMask::LowerTriangle => body.emit_all([
            PtxStmt::scalar(S::SetpLeU32, "%p_m2", [r("%r_step_a"), r("%r_q")]),
            PtxStmt::scalar(S::AndPred, "%p_whole", [r("%p_whole"), r("%p_m2")]),
        ]),
        TileMask::LowerBand { width: window_size } => body.emit_all([
            PtxStmt::scalar(S::SetpLeU32, "%p_m2", [r("%r_step_a"), r("%r_q")]),
            PtxStmt::scalar(S::AndPred, "%p_whole", [r("%p_whole"), r("%p_m2")]),
            PtxStmt::scalar(S::AddU32, "%r_step_a", [r("%r_kv_wg_base"), n(window_size as u64)]),
            PtxStmt::scalar(S::SetpLtU32, "%p_m2", [r("%r_step_b"), r("%r_step_a")]),
            PtxStmt::scalar(S::AndPred, "%p_whole", [r("%p_whole"), r("%p_m2")]),
        ]),
    }
}
