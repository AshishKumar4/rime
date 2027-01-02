//! Physical CTA order and logical tile ownership. The launch and a
//! replay gate issue the same projection before touching tile storage.
use crate::codegen::ir::{PtxRegDecl, PtxType};
use rime_schedule::tile_graph::{GridAxis, SupportPlane};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum TileOrder {
    Banded {
        peers: u32,
        copies: u32,
        reverse: bool,
        /// Scalar extent parameter, resident rows, copies per head, minimum band.
        band: Option<(&'static str, u32, u32, u32)>,
    },
    Plane(SupportPlane),
    Linear { axis: GridAxis, peers: u32, copies: u32, reverse: bool },
}

impl TileOrder {
    pub(crate) fn emit(self, body: &mut Vec<String>, dst: &str, loaded: Option<&str>) {
        match self {
            Self::Banded { peers, copies, reverse, band } => {
                let band = band.map(|(param, rows, group, minimum)| {
                    let reg = loaded.unwrap_or_else(|| {
                        body.push(format!("ld.param.u32 %r_work_extent, [{param}];"));
                        "%r_work_extent"
                    });
                    (reg, rows, group, minimum)
                });
                emit_causal_tile_outer_remap_banded(body, peers, copies, reverse, dst, band);
            }
            Self::Plane(plane) => emit_support_plane(body, plane, dst),
            Self::Linear { axis, peers, reverse, .. } => {
                let name = ["x", "y", "z"][axis.index()];
                body.push(format!("mov.u32 {dst}, %ctaid.{name};"));
                if reverse {
                    body.extend([
                        format!("mov.u32 %r_q_last, %nctaid.{name};"),
                        "sub.u32 %r_q_last, %r_q_last, 1;".into(),
                        format!("sub.u32 {dst}, %r_q_last, {dst};"),
                    ]);
                }
                if peers > 1 { emit_divide(body, dst, dst, peers); }
            }
        }
    }

    pub(super) fn ordinal(self, body: &mut Vec<String>, axis: GridAxis) {
        let dst = "%r_work_worker";
        match (self, axis) {
            (Self::Linear { .. }, GridAxis::Y | GridAxis::Z) => {
                let name = if axis == GridAxis::Y { "y" } else { "z" };
                body.push(format!("mov.u32 {dst}, %ctaid.{name};"));
            }
            _ => {
                self.emit(body, dst, None);
                match axis {
                    GridAxis::X => {
                        if let Self::Banded { copies, .. } | Self::Linear { copies, .. } = self
                            && copies > 1
                        {
                            emit_divide(body, dst, dst, copies);
                        }
                    }
                    GridAxis::Y => body.push(format!("mov.u32 {dst}, %r_cg_y;")),
                    GridAxis::Z => body.push(format!("mov.u32 {dst}, %r_cg_z;")),
                }
            }
        }
    }
}

/// `dst = src / by` for a constant `by`.
pub(crate) fn emit_divide(body: &mut Vec<String>, dst: &str, src: &str, by: u32) {
    if by == 1 {
        body.push(format!("mov.u32 {dst}, {src};"));
    } else if by.is_power_of_two() {
        body.push(format!("shr.u32 {dst}, {src}, {};", by.trailing_zeros()));
    } else {
        body.push(format!("div.u32 {dst}, {src}, {by};"));
    }
}

/// `(q, r) = (src / by, src % by)` for a constant `by > 0` (`q` and `r` must be distinct; either may alias `src`).
pub(crate) fn emit_div_rem_const(body: &mut Vec<String>, (q, r): (&str, &str), src: &str, by: u32) {
    debug_assert_ne!(q, r, "quotient and remainder must be distinct registers");
    debug_assert!(by > 0, "divisor must be positive");
    if by == 1 {
        if q != src {
            body.push(format!("mov.u32 {q}, {src};"));
        }
        body.push(format!("mov.u32 {r}, 0;"));
    } else if by.is_power_of_two() {
        let shift = by.trailing_zeros();
        let mask = by - 1;
        if q == src {
            body.extend([format!("and.b32 {r}, {src}, {mask};"), format!("shr.u32 {q}, {src}, {shift};")]);
        } else {
            body.extend([format!("shr.u32 {q}, {src}, {shift};"), format!("and.b32 {r}, {src}, {mask};")]);
        }
    } else if q == src {
        body.extend([format!("rem.u32 {r}, {src}, {by};"), format!("div.u32 {q}, {src}, {by};")]);
    } else {
        body.extend([format!("div.u32 {q}, {src}, {by};"), format!("rem.u32 {r}, {src}, {by};")]);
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
    body: &mut Vec<String>, plane: rime_schedule::tile_graph::SupportPlane, dst: &str,
) {
    body.extend([
        "mov.u32 %r_cg_y, %ctaid.y;".into(),
        "mov.u32 %r_cg_t0, %nctaid.x;".into(),
        "mov.u32 %r_cg_t1, %ctaid.x;".into(),
        "mov.u32 %r_cg_t2, %ctaid.z;".into(),
        "mov.u32 %r_cg_t3, %nctaid.z;".into(),
    ]);
    if plane.peers > 1 {
        emit_divide(body, "%r_cg_t0", "%r_cg_t0", plane.peers);
        emit_divide(body, "%r_cg_t1", "%r_cg_t1", plane.peers);
    }
    body.extend([
        "cvt.u64.u32 %rd_cg_index, %r_cg_t1;".into(),
        "mad.wide.u32 %rd_cg_index, %r_cg_t2, %r_cg_t0, %rd_cg_index;".into(),
        "cvt.u64.u32 %rd_cg_copies, %r_cg_t3;".into(),
        "div.u64 %rd_cg_tile, %rd_cg_index, %rd_cg_copies;".into(),
        format!("cvt.u32.u64 {dst}, %rd_cg_tile;"),
        format!("mul.lo.u32 %r_cg_t2, {dst}, %r_cg_t3;"),
        "cvt.u32.u64 %r_cg_z, %rd_cg_index;".into(),
        "sub.u32 %r_cg_z, %r_cg_z, %r_cg_t2;".into(),
    ]);
    if plane.longest_first {
        body.push("sub.u32 %r_cg_t0, %r_cg_t0, 1;".into());
        body.push(format!("sub.u32 {dst}, %r_cg_t0, {dst};"));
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
    body: &mut Vec<String>,
    group_x: u32,
    inner_x: u32,
    reverse_x: bool,
    dst_x: &str,
    l2_band: Option<(&str, u32, u32, u32)>,
) {
    debug_assert!(group_x == 1 || group_x == 2);
    debug_assert!(inner_x >= 1);
    debug_assert!(group_x == 1 || inner_x == 1);
    body.push("mov.u32 %r_cg_t0, %nctaid.x;".into());
    if group_x == 2 {
        body.push("shr.u32 %r_cg_t0, %r_cg_t0, 1;".into());
    }
    body.extend([
        "mov.u32 %r_cg_y, %nctaid.y;".into(),
        "mov.u32 %r_cg_z, %nctaid.z;".into(),
        "mov.u32 %r_cg_t1, %ctaid.z;".into(),
        format!("mov.u32 {dst_x}, %ctaid.y;"),
        format!("mad.lo.u32 %r_cg_t1, %r_cg_t1, %r_cg_y, {dst_x};"),
        format!("mov.u32 {dst_x}, %ctaid.x;"),
    ]);
    if group_x == 2 {
        body.push(format!("shr.u32 {dst_x}, {dst_x}, 1;"));
    }
    body.push(format!("mad.lo.u32 %r_cg_t1, %r_cg_t1, %r_cg_t0, {dst_x};"));
    if inner_x > 1 {
        emit_divide(body, "%r_cg_t0", "%r_cg_t0", inner_x);
    }
    body.push(format!("mul.lo.u32 {dst_x}, %r_cg_y, %r_cg_z;"));
    if inner_x > 1 {
        body.push(format!("mul.lo.u32 {dst_x}, {dst_x}, {inner_x};"));
    }
    if let Some((seq_reg, max_rows, copies_per_kv, min_band_ctas)) = l2_band {
        let cpk = copies_per_kv.max(1);
        if cpk == 1 {
            body.push(format!("mov.u32 %r_cg_y, {dst_x};"));
        } else {
            body.push(format!("add.u32 %r_cg_y, {dst_x}, {};", cpk - 1));
            emit_divide(body, "%r_cg_y", "%r_cg_y", cpk);
        }
        body.extend([
            format!("max.u32 %r_cg_t3, {seq_reg}, 1;"),
            format!("mov.u32 %r_cg_t2, {};", max_rows.max(1)),
            "div.u32 %r_cg_t2, %r_cg_t2, %r_cg_t3;".into(),
            "max.u32 %r_cg_t2, %r_cg_t2, 1;".into(),
        ]);
        if min_band_ctas > 0 {
            if cpk == 1 {
                body.extend([
                    format!("add.u32 %r_cg_t4, %r_cg_t0, {};", min_band_ctas - 1),
                    "div.u32 %r_cg_t4, %r_cg_t4, %r_cg_t0;".into(),
                ]);
            } else {
                body.extend([
                    format!("mul.lo.u32 %r_cg_t3, %r_cg_t0, {cpk};"),
                    format!("add.u32 %r_cg_t4, %r_cg_t3, {};", min_band_ctas - 1),
                    "div.u32 %r_cg_t4, %r_cg_t4, %r_cg_t3;".into(),
                ]);
            }
            body.extend([
                "min.u32 %r_cg_t4, %r_cg_t4, %r_cg_y;".into(),
                "max.u32 %r_cg_t2, %r_cg_t2, %r_cg_t4;".into(),
            ]);
        }
        body.extend([
            "min.u32 %r_cg_t2, %r_cg_t2, %r_cg_y;".into(),
            "add.u32 %r_cg_t3, %r_cg_y, %r_cg_t2;".into(),
            "sub.u32 %r_cg_t3, %r_cg_t3, 1;".into(),
            "div.u32 %r_cg_t3, %r_cg_t3, %r_cg_t2;".into(),
        ]);
        if min_band_ctas > 0 {
            body.extend([
                "div.u32 %r_cg_t4, %r_cg_y, %r_cg_t4;".into(),
                "min.u32 %r_cg_t3, %r_cg_t3, %r_cg_t4;".into(),
            ]);
        }
        body.extend([
            "div.u32 %r_cg_t2, %r_cg_y, %r_cg_t3;".into(),
            "mul.lo.u32 %r_cg_t4, %r_cg_t2, %r_cg_t3;".into(),
            "sub.u32 %r_cg_t4, %r_cg_y, %r_cg_t4;".into(),
            "add.u32 %r_cg_t3, %r_cg_t2, 1;".into(),
        ]);
        if cpk > 1 {
            body.extend([
                format!("mul.lo.u32 %r_cg_t2, %r_cg_t2, {cpk};"),
                format!("mul.lo.u32 %r_cg_t3, %r_cg_t3, {cpk};"),
            ]);
        }
        body.extend([
            "mul.lo.u32 %r_cg_y, %r_cg_t3, %r_cg_t0;".into(),
            "mul.lo.u32 %r_cg_y, %r_cg_y, %r_cg_t4;".into(),
            "setp.lt.u32 %p_cg, %r_cg_t1, %r_cg_y;".into(),
            "@!%p_cg sub.u32 %r_cg_t1, %r_cg_t1, %r_cg_y;".into(),
            "mul.lo.u32 %r_cg_t4, %r_cg_t4, %r_cg_t3;".into(),
            "selp.u32 %r_cg_t4, 0, %r_cg_t4, %p_cg;".into(),
            "selp.u32 %r_cg_t2, %r_cg_t3, %r_cg_t2, %p_cg;".into(),
            "mul.lo.u32 %r_cg_t3, %r_cg_t2, %r_cg_t0;".into(),
            "div.u32 %r_cg_y, %r_cg_t1, %r_cg_t3;".into(),
            "mul.lo.u32 %r_cg_t3, %r_cg_y, %r_cg_t3;".into(),
            "sub.u32 %r_cg_t1, %r_cg_t1, %r_cg_t3;".into(),
            "mad.lo.u32 %r_cg_t3, %r_cg_y, %r_cg_t2, %r_cg_t4;".into(),
            format!("sub.u32 {dst_x}, {dst_x}, %r_cg_t3;"),
            format!("min.u32 {dst_x}, {dst_x}, %r_cg_t2;"),
            format!("div.u32 %r_cg_y, %r_cg_t1, {dst_x};"),
            format!("mul.lo.u32 {dst_x}, %r_cg_y, {dst_x};"),
            format!("sub.u32 %r_cg_t1, %r_cg_t1, {dst_x};"),
            "add.u32 %r_cg_t1, %r_cg_t1, %r_cg_t3;".into(),
        ]);
    } else {
        body.extend([
            format!("div.u32 %r_cg_y, %r_cg_t1, {dst_x};"),
            format!("mul.lo.u32 {dst_x}, %r_cg_y, {dst_x};"),
            format!("sub.u32 %r_cg_t1, %r_cg_t1, {dst_x};"),
        ]);
    }
    if reverse_x {
        body.extend([
            "sub.u32 %r_cg_t0, %r_cg_t0, 1;".into(),
            format!("sub.u32 {dst_x}, %r_cg_t0, %r_cg_y;"),
        ]);
    } else {
        body.push(format!("mov.u32 {dst_x}, %r_cg_y;"));
    }
    if inner_x > 1 {
        emit_div_rem_const(body, ("%r_cg_t1", "%r_cg_t0"), "%r_cg_t1", inner_x);
        body.push(format!("mad.lo.u32 {dst_x}, {dst_x}, {inner_x}, %r_cg_t0;"));
    }
    body.extend([
        "div.u32 %r_cg_y, %r_cg_t1, %r_cg_z;".into(),
        "mul.lo.u32 %r_cg_t0, %r_cg_y, %r_cg_z;".into(),
        "sub.u32 %r_cg_z, %r_cg_t1, %r_cg_t0;".into(),
    ]);
}
