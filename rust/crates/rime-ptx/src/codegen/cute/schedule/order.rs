//! Physical CTA order and logical tile ownership. The launch and a
//! replay gate issue the same projection before touching tile storage.
use crate::codegen::inst::{Addr, Axis, Operand, PtxInst, PtxStmt, ScalarOp as S, Space, SpecialReg, EmitPtx, immediate as n, register as r};
use crate::codegen::ir::{PtxRegDecl, PtxType};
use rime_schedule::tile_graph::{GridAxis, LoopWalkOrder};

pub(crate) use crate::codegen::inst::TileOrder;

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
