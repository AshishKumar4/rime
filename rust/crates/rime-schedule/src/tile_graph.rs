//! Device-agnostic Tile-Graph & Grid-Mapping IR layered cleanly over the Aeneas-verified
//! [`KernelSchedule`] core.
//!
//! Enables ONE shared multi-CTA / multi-program tiled producer-consumer pipeline representation
//! across NVIDIA (`rime-ptx::codegen::cute::schedule::NvidiaPtxLowerer`) and Google Cloud TPU
//! (`rime-mosaic-tpu::MosaicTpuLowerer`) covering GEMM, Attention, Rows, and Recurrence:
//! - [`GridRemap`]: bijective L2-banded swizzle (`SwizzleGroup`) & load-balanced causal attention
//!   (`CausalBandPartition`) grid remaps.
//! - [`ViewTileMap`]: explicit global-tensor -> tile-window linear index maps over grid axes and
//!   loop nesting depths, mechanically proving disjoint output tile ownership across CTAs/programs
//!   (unless explicitly reduced via [`DrainMode::ReduceAdd`]) and checking tile-origin bounds.
//! - [`TileOpAttachment`]: typed per-op semantic enrichments (`ReduceKind::{Sum, Max, OnlineSoftmax}`,
//!   `DrainMode::{Store, ReduceAdd, ReleaseBeforeStore}`, and `Hook` expression programs).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufferId, KernelSchedule, MemorySpace, ScheduleOp};

/// Logical 3D launch grid axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GridAxis {
    X = 0,
    Y = 1,
    Z = 2,
}

impl GridAxis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Bijective logical grid-coordinate remap preserving one-to-one CTA/program tile coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridRemap {
    /// Identity `(bx, by, bz) = (raw_x, raw_y, raw_z)`.
    #[default]
    Identity,
    /// L2-banded 2D tile swizzle grouping `group_x` consecutive X tiles along Y (`group_x >= 1`),
    /// sharing LHS/RHS/KV tiles in L2 across adjacent CTAs.
    SwizzleGroup { group_x: u32 },
    /// Load-balanced causal attention partition: groups `group_x` query tiles along Y and
    /// optionally reverses X (`longest_first`) so heavy bottom-row causal tiles launch first.
    CausalBandPartition { group_x: u32, longest_first: bool },
}

impl GridRemap {
    /// Evaluates the exact bijection `(raw_x, raw_y, raw_z) -> (logical_x, logical_y, logical_z)`
    /// over `grid = [gx, gy, gz]`.
    pub fn eval(self, grid: [u32; 3], raw: [u32; 3]) -> [u32; 3] {
        let [gx, gy, _gz] = grid;
        let [rx, ry, rz] = raw;
        match self {
            Self::Identity => [rx, ry, rz],
            Self::SwizzleGroup { group_x } => {
                let (lx, ly) = swizzle_2d(gx, gy, group_x.max(1), rx, ry);
                [lx, ly, rz]
            }
            Self::CausalBandPartition {
                group_x,
                longest_first,
            } => {
                let (sx, sy) = swizzle_2d(gx, gy, group_x.max(1), rx, ry);
                let lx = if longest_first && gx > 0 {
                    gx - 1 - sx
                } else {
                    sx
                };
                [lx, sy, rz]
            }
        }
    }
}

fn swizzle_2d(gx: u32, gy: u32, group_x: u32, rx: u32, ry: u32) -> (u32, u32) {
    if gx <= 1 || gy <= 1 || group_x <= 1 {
        return (rx, ry);
    }
    let linear = ry.saturating_mul(gx).saturating_add(rx);
    let panel_tiles = group_x.saturating_mul(gy);
    let panel = linear / panel_tiles;
    let rem = linear % panel_tiles;
    let panel_x0 = panel.saturating_mul(group_x);
    let panel_w = (gx.saturating_sub(panel_x0)).min(group_x).max(1);
    let ly = rem / panel_w;
    let lx = panel_x0 + (rem % panel_w);
    (lx, ly)
}

/// Source coordinate driving a [`TileDimMap`] offset along a backing tensor axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TileIndexSource {
    /// Logical grid coordinate `(bx, by, bz)` after [`GridRemap`].
    Grid(GridAxis),
    /// Loop induction variable at nesting depth `depth` (`0` = outermost loop).
    Loop(u32),
}

/// Linear tile-window mapping along one axis of a backing global (`Gmem` / `HBM`) tensor:
/// `origin[axis] += index(source) * step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileDimMap {
    pub axis: usize,
    pub source: TileIndexSource,
    pub step: u64,
}

/// Full global tensor shape + tile-window index mapping for one GMEM/HBM [`TensorView`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewTileMap {
    pub view_id: BufferId,
    /// Full backing global tensor shape (`global_shape.len() == view.shape.len()`).
    pub global_shape: Vec<u64>,
    /// Tile window index terms summing to each axis's starting coordinate.
    pub mappings: Vec<TileDimMap>,
}

/// Reduction semantics attached to a [`ScheduleOp::Reduce`] inside a [`TiledProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReduceKind {
    #[default]
    Sum,
    Max,
    /// Fused FlashAttention-style online softmax tile step anchored on
    /// `ScheduleOp::Reduce { src: scores [M, N], dst: max_view [M], axis: 1 }`:
    /// updates running row max (`dst` `[M]`, initialized to `-inf` on first tile or previous max)
    /// and row sum (`sum_view` `[M]`), rescales optional `acc_view` (`[M, Dv]`) by
    /// `exp2(m_old - m_new)`, and writes `P = exp2(scores * scale_log2 - m_new)` into `p_view`
    /// (`[M, N]`).
    OnlineSoftmax {
        p_view: BufferId,
        sum_view: BufferId,
        acc_view: Option<BufferId>,
        /// Log2-domain score scale stored as IEEE-754 `f32::to_bits()`.
        scale_log2_bits: u32,
    },
}

/// Global-memory drain semantics for output stores / async copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DrainMode {
    /// Normal disjoint per-CTA / per-program tile store (requires proven disjoint output mapping).
    #[default]
    Store,
    /// Cross-CTA / cross-program atomic accumulation (`atom.global.add.f32` / split-K / `dQ`).
    ReduceAdd,
    /// Double-buffered TMEM/reg drain releasing stage before writing global memory.
    ReleaseBeforeStore,
}

/// Typed per-op semantic enrichment layered onto `KernelSchedule.ops[op_idx]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileOpAttachment {
    /// Override reduction semantics on `ScheduleOp::Reduce` (`Sum`, `Max`, or `OnlineSoftmax`).
    Reduce(ReduceKind),
    /// Override drain semantics on `AsyncCopy`, `Product`, `Reduce`, `ScanStep`, or `Elementwise`.
    Drain(DrainMode),
    /// Attach a canonical `rime_ptx::codegen::hooks::Program` expression to `ScheduleOp::Elementwise`.
    Hook { program_canonical: String },
}

/// Complete device-agnostic tiled kernel program consumed by BOTH [`NvidiaPtxLowerer`] and
/// [`MosaicTpuLowerer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledProgram {
    pub schedule: KernelSchedule,
    pub grid_remap: GridRemap,
    pub tile_maps: Vec<ViewTileMap>,
    pub op_attachments: BTreeMap<usize, TileOpAttachment>,
}

impl TiledProgram {
    /// Wraps a plain single-tile [`KernelSchedule`] with identity remap and no tile maps or
    /// attachments so single-tile and multi-tile lowering share ONE unified pipeline.
    pub fn single_tile(schedule: KernelSchedule) -> Self {
        Self {
            schedule,
            grid_remap: GridRemap::Identity,
            tile_maps: Vec::new(),
            op_attachments: BTreeMap::new(),
        }
    }

    /// Validates loop/mask structural balance and prunes statically dead zero-trip loop bodies
    /// while remapping `op_attachments` to the surviving op indices.
    pub fn normalize_zero_trip_loops(
        &self,
    ) -> Result<std::borrow::Cow<'_, Self>, crate::verify::VerifyFailure> {
        let active_sched = self.schedule.normalize_zero_trip_loops()?;
        if matches!(active_sched, std::borrow::Cow::Borrowed(_)) {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let mut remapped_attachments = BTreeMap::new();
        let mut dead_depth = 0usize;
        let mut new_idx = 0usize;
        for (old_idx, op) in self.schedule.ops.iter().enumerate() {
            if dead_depth > 0 {
                match op {
                    ScheduleOp::LoopStart { .. } => dead_depth += 1,
                    ScheduleOp::LoopEnd { .. } => dead_depth -= 1,
                    _ => {}
                }
                continue;
            }
            if matches!(op, ScheduleOp::LoopStart { trip_count_hint: 0, .. }) {
                dead_depth = 1;
                continue;
            }
            if let Some(att) = self.op_attachments.get(&old_idx) {
                remapped_attachments.insert(new_idx, att.clone());
            }
            new_idx += 1;
        }
        Ok(std::borrow::Cow::Owned(Self {
            schedule: active_sched.into_owned(),
            grid_remap: self.grid_remap,
            tile_maps: self.tile_maps.clone(),
            op_attachments: remapped_attachments,
        }))
    }
}

/// Structured validation error for [`validate_tiled_program`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TiledProgramError {
    #[error("invalid grid remap parameter: {0}")]
    InvalidGridRemap(String),
    #[error("duplicate tile map for view {0}")]
    DuplicateTileMap(BufferId),
    #[error("tile map references unknown or non-GMEM view {0}")]
    InvalidTileMapView(BufferId),
    #[error("tile map for view {view} shape rank/extent invalid: {detail}")]
    InvalidGlobalShape { view: BufferId, detail: String },
    #[error("tile map for view {view} references invalid axis or loop depth: {detail}")]
    InvalidTileDimMap { view: BufferId, detail: String },
    #[error("tile origin for view {view} axis {axis} reaches {max_origin} >= global {global_dim}")]
    OutOfBoundsTileOrigin {
        view: BufferId,
        axis: usize,
        max_origin: u64,
        global_dim: u64,
    },
    #[error("output view {view} overlaps across grid axis {grid_axis:?} without DrainMode::ReduceAdd")]
    OverlappingOutputTiles {
        view: BufferId,
        grid_axis: GridAxis,
    },
    #[error("op attachment at index {op_idx} incompatible with op: {detail}")]
    InvalidAttachment { op_idx: usize, detail: String },
    #[error("role {role} reg_target={regs} invalid (must be 24..=256 and multiple of 8)")]
    InvalidRoleRegTarget { role: u32, regs: u32 },
}

/// Certified tile-window summary returned by [`validate_tiled_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledProgramReport {
    /// Global backing shape for every GMEM view (from `tile_maps` or view tile shape if unmapped).
    pub global_shapes: BTreeMap<BufferId, Vec<u64>>,
    /// Views whose tiles can partially overhang `global_shape` on edge CTAs/iterations (need bounds).
    pub views_needing_tail_bounds: BTreeSet<BufferId>,
    /// Output views explicitly accumulated across CTAs/programs via [`DrainMode::ReduceAdd`].
    pub reduce_add_outputs: BTreeSet<BufferId>,
    /// Maximum loop nesting depth present in the active schedule.
    pub max_loop_depth: usize,
    /// Per-depth maximum loop trip count (`depth -> max_trips`).
    pub loop_max_trips: Vec<u64>,
}

/// Validates grid remap, per-view global tile maps, tail bounds, disjoint multi-CTA/program output
/// ownership, role `reg_target` legality, and per-op attachments on `prog`. Shared by BOTH NVIDIA
/// (`rime-ptx`) and TPU (`rime-mosaic-tpu`) lowerers.
pub fn validate_tiled_program(prog: &TiledProgram) -> Result<TiledProgramReport, TiledProgramError> {
    let sched = &prog.schedule;
    match prog.grid_remap {
        GridRemap::Identity => {}
        GridRemap::SwizzleGroup { group_x }
        | GridRemap::CausalBandPartition { group_x, .. } => {
            if group_x == 0 {
                return Err(TiledProgramError::InvalidGridRemap(
                    "group_x must be >= 1".into(),
                ));
            }
        }
    }

    for r in &sched.roles {
        if let Some(regs) = r.reg_target
            && (!(24..=256).contains(&regs) || !regs.is_multiple_of(8))
        {
            return Err(TiledProgramError::InvalidRoleRegTarget { role: r.id, regs });
        }
    }

    // Collect maximum loop depth and maximum trip count at each nesting depth.
    let mut loop_max_trips: Vec<u64> = Vec::new();
    let mut cur_depth = 0usize;
    for op in &sched.ops {
        match op {
            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                if cur_depth == loop_max_trips.len() {
                    loop_max_trips.push(*trip_count_hint);
                } else {
                    loop_max_trips[cur_depth] = loop_max_trips[cur_depth].max(*trip_count_hint);
                }
                cur_depth += 1;
            }
            ScheduleOp::LoopEnd { .. } => {
                cur_depth = cur_depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    let max_loop_depth = loop_max_trips.len();

    // Validate op attachments & identify `ReduceAdd`-accumulated output views.
    let mut reduce_add_outputs: BTreeSet<BufferId> = BTreeSet::new();
    let mut non_reduce_add_outputs: BTreeSet<BufferId> = BTreeSet::new();
    for (op_idx, att) in &prog.op_attachments {
        let Some(op) = sched.ops.get(*op_idx) else {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx: *op_idx,
                detail: "op index out of range".into(),
            });
        };
        match att {
            TileOpAttachment::Reduce(kind) => {
                let ScheduleOp::Reduce { src, dst, axis, .. } = *op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "Reduce attachment requires ScheduleOp::Reduce".into(),
                    });
                };
                if let ReduceKind::OnlineSoftmax {
                    p_view,
                    sum_view,
                    acc_view,
                    scale_log2_bits,
                } = *kind
                {
                    if !f32::from_bits(scale_log2_bits).is_finite() {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "OnlineSoftmax scale_log2 must be finite".into(),
                        });
                    }
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("OnlineSoftmax unknown scores view {src}"),
                        });
                    };
                    if sv.shape.len() != 2 || axis != 1 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "OnlineSoftmax requires 2D scores [M, N] reduced along axis 1".into(),
                        });
                    }
                    let (m, n) = (sv.shape[0], sv.shape[1]);
                    let Some(pv) = sched.views.iter().find(|v| v.id == p_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("OnlineSoftmax unknown p_view {p_view}"),
                        });
                    };
                    let Some(lv) = sched.views.iter().find(|v| v.id == sum_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("OnlineSoftmax unknown sum_view {sum_view}"),
                        });
                    };
                    let Some(mv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("OnlineSoftmax unknown max dst view {dst}"),
                        });
                    };
                    if pv.shape != [m, n] || lv.shape != [m] || mv.shape != [m] {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!(
                                "OnlineSoftmax shapes incompatible: S=[{m},{n}] P={:?} max={:?} sum={:?}",
                                pv.shape, mv.shape, lv.shape
                            ),
                        });
                    }
                    if let Some(av_id) = acc_view {
                        let Some(av) = sched.views.iter().find(|v| v.id == av_id) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("OnlineSoftmax unknown acc_view {av_id}"),
                            });
                        };
                        if av.shape.len() != 2 || av.shape[0] != m {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("OnlineSoftmax acc_view {av_id} shape {:?} must be [{m}, Dv]", av.shape),
                            });
                        }
                    }
                    let mut uniq = BTreeSet::new();
                    for vid in [src, dst, p_view, sum_view].into_iter().chain(acc_view) {
                        if !uniq.insert(vid) {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("OnlineSoftmax aliases view {vid} across roles"),
                            });
                        }
                    }
                }
            }
            TileOpAttachment::Drain(mode) => {
                let dst = match op {
                    ScheduleOp::AsyncCopy { dst, .. }
                    | ScheduleOp::Reduce { dst, .. } => *dst,
                    ScheduleOp::Product { acc, .. } => *acc,
                    ScheduleOp::ScanStep { output, .. }
                    | ScheduleOp::Elementwise { output, .. } => *output,
                    ScheduleOp::GenericStore { dst, .. } if *mode != DrainMode::ReduceAdd => *dst,
                    _ => {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "Drain attachment incompatible with op".into(),
                        });
                    }
                };
                if *mode == DrainMode::ReduceAdd {
                    let Some(dv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("ReduceAdd unknown view {dst}"),
                        });
                    };
                    if dv.space != MemorySpace::Gmem || !dv.is_output || dv.dtype != crate::ir::ScalarDType::F32 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!(
                                "DrainMode::ReduceAdd requires GMEM F32 output view, got view {dst} ({:?}, output={}, {:?})",
                                dv.space, dv.is_output, dv.dtype
                            ),
                        });
                    }
                    reduce_add_outputs.insert(dst);
                }
            }
            TileOpAttachment::Hook { program_canonical } => {
                if !matches!(op, ScheduleOp::Elementwise { .. }) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "Hook attachment requires ScheduleOp::Elementwise".into(),
                    });
                }
                if program_canonical.trim().is_empty() {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "Hook program string is empty".into(),
                    });
                }
            }
        }
    }

    for (op_idx, op) in sched.ops.iter().enumerate() {
        let dst_opt = match op {
            ScheduleOp::AsyncCopy { dst, .. }
            | ScheduleOp::GenericStore { dst, .. }
            | ScheduleOp::Reduce { dst, .. } => Some(*dst),
            ScheduleOp::Product { acc, .. } => Some(*acc),
            ScheduleOp::ScanStep { output, .. } | ScheduleOp::Elementwise { output, .. } => {
                Some(*output)
            }
            _ => None,
        };
        if let Some(dst) = dst_opt
            && !matches!(
                prog.op_attachments.get(&op_idx),
                Some(TileOpAttachment::Drain(DrainMode::ReduceAdd))
            )
        {
            non_reduce_add_outputs.insert(dst);
        }
    }

    // Validate tile maps & compute global shapes + tail-bounds requirements.
    let mut map_by_view: BTreeMap<BufferId, &ViewTileMap> = BTreeMap::new();
    for tm in &prog.tile_maps {
        if map_by_view.insert(tm.view_id, tm).is_some() {
            return Err(TiledProgramError::DuplicateTileMap(tm.view_id));
        }
        let Some(v) = sched.views.iter().find(|v| v.id == tm.view_id) else {
            return Err(TiledProgramError::InvalidTileMapView(tm.view_id));
        };
        if v.space != MemorySpace::Gmem {
            return Err(TiledProgramError::InvalidTileMapView(tm.view_id));
        }
        if tm.global_shape.len() != v.shape.len() {
            return Err(TiledProgramError::InvalidGlobalShape {
                view: tm.view_id,
                detail: format!(
                    "global rank {} != tile rank {}",
                    tm.global_shape.len(),
                    v.shape.len()
                ),
            });
        }
        for (a, (&gd, &td)) in tm.global_shape.iter().zip(&v.shape).enumerate() {
            if gd == 0 || gd < td {
                return Err(TiledProgramError::InvalidGlobalShape {
                    view: tm.view_id,
                    detail: format!("axis {a}: global {gd} < tile {td}"),
                });
            }
        }
        for m in &tm.mappings {
            if m.axis >= v.shape.len() || m.step == 0 {
                return Err(TiledProgramError::InvalidTileDimMap {
                    view: tm.view_id,
                    detail: format!("axis={} step={} invalid for rank {}", m.axis, m.step, v.shape.len()),
                });
            }
            if let TileIndexSource::Loop(d) = m.source
                && (d as usize) >= max_loop_depth
            {
                return Err(TiledProgramError::InvalidTileDimMap {
                    view: tm.view_id,
                    detail: format!("loop depth {d} >= max_loop_depth {max_loop_depth}"),
                });
            }
        }
    }

    // Verify every op referencing a loop-indexed `ViewTileMap` executes inside loops covering all
    // referenced depths, and record per-(view, depth) maximum observed trip counts.
    let mut loop_stack: Vec<u64> = Vec::new();
    let mut view_loop_trips: BTreeMap<(BufferId, u32), u64> = BTreeMap::new();
    for (op_idx, op) in sched.ops.iter().enumerate() {
        match op {
            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                loop_stack.push(*trip_count_hint);
                continue;
            }
            ScheduleOp::LoopEnd { .. } => {
                loop_stack.pop();
                continue;
            }
            _ => {}
        }
        let mut refs: Vec<BufferId> = Vec::new();
        match op {
            ScheduleOp::AsyncCopy { src, dst, .. } => refs.extend([*src, *dst]),
            ScheduleOp::GenericStore { dst, .. } => refs.push(*dst),
            ScheduleOp::Product { lhs, rhs, acc, .. } => refs.extend([*lhs, *rhs, *acc]),
            ScheduleOp::Reduce { src, dst, .. } => {
                refs.extend([*src, *dst]);
                if let Some(TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
                    p_view,
                    sum_view,
                    acc_view,
                    ..
                })) = prog.op_attachments.get(&op_idx)
                {
                    refs.extend([*p_view, *sum_view]);
                    if let Some(av) = acc_view {
                        refs.push(*av);
                    }
                }
            }
            ScheduleOp::ScanStep { state, input, output, .. } => refs.extend([*state, *input, *output]),
            ScheduleOp::Elementwise { inputs, output, .. } => {
                refs.extend(inputs.iter().copied());
                refs.push(*output);
            }
            _ => {}
        }
        for vid in refs {
            if let Some(tm) = map_by_view.get(&vid) {
                for m in &tm.mappings {
                    if let TileIndexSource::Loop(d) = m.source {
                        let Some(&trips) = loop_stack.get(d as usize) else {
                            return Err(TiledProgramError::InvalidTileDimMap {
                                view: vid,
                                detail: format!(
                                    "op {op_idx} accesses loop-depth {d} mapped view {vid} outside enclosing loop (active depth {})",
                                    loop_stack.len()
                                ),
                            });
                        };
                        let e = view_loop_trips.entry((vid, d)).or_insert(0);
                        *e = (*e).max(trips);
                    }
                }
            }
        }
    }

    let mut global_shapes = BTreeMap::new();
    let mut views_needing_tail_bounds = BTreeSet::new();
    for v in &sched.views {
        if v.space != MemorySpace::Gmem {
            continue;
        }
        if let Some(tm) = map_by_view.get(&v.id) {
            global_shapes.insert(v.id, tm.global_shape.clone());
            // Check per-axis maximum tile origin and tail overhang.
            for axis in 0..v.shape.len() {
                let mut max_origin = 0u64;
                for m in tm.mappings.iter().filter(|m| m.axis == axis) {
                    let extent = match m.source {
                        TileIndexSource::Grid(ga) => u64::from(sched.grid[ga.index()]),
                        TileIndexSource::Loop(d) => view_loop_trips
                            .get(&(v.id, d))
                            .copied()
                            .unwrap_or(loop_max_trips[d as usize]),
                    };
                    let max_idx = extent.saturating_sub(1);
                    max_origin = max_origin
                        .checked_add(max_idx.checked_mul(m.step).ok_or_else(|| {
                            TiledProgramError::InvalidTileDimMap {
                                view: v.id,
                                detail: "tile origin overflows u64".into(),
                            }
                        })?)
                        .ok_or_else(|| TiledProgramError::InvalidTileDimMap {
                            view: v.id,
                            detail: "tile origin sum overflows u64".into(),
                        })?;
                }
                let gdim = tm.global_shape[axis];
                if max_origin >= gdim {
                    return Err(TiledProgramError::OutOfBoundsTileOrigin {
                        view: v.id,
                        axis,
                        max_origin,
                        global_dim: gdim,
                    });
                }
                if max_origin.saturating_add(v.shape[axis]) > gdim {
                    views_needing_tail_bounds.insert(v.id);
                }
            }
        } else {
            global_shapes.insert(v.id, v.shape.clone());
        }
    }

    // Prove multi-CTA / multi-program output write disjointness: every GMEM output written via
    // normal `DrainMode::Store` MUST partition across EVERY grid axis with `grid[ga] > 1` with
    // non-overlapping tile steps.
    let active_grid_axes: Vec<GridAxis> = GridAxis::ALL
        .into_iter()
        .filter(|&ga| sched.grid[ga.index()] > 1)
        .collect();
    if !active_grid_axes.is_empty() {
        for v in sched
            .views
            .iter()
            .filter(|v| v.space == MemorySpace::Gmem && v.is_output)
        {
            if reduce_add_outputs.contains(&v.id) && !non_reduce_add_outputs.contains(&v.id) {
                continue;
            }
            let Some(tm) = map_by_view.get(&v.id) else {
                return Err(TiledProgramError::OverlappingOutputTiles {
                    view: v.id,
                    grid_axis: active_grid_axes[0],
                });
            };
            // Group grid-sourced mappings by backing tensor axis and verify disjoint non-overlapping
            // stride hierarchy: sorted by `step`, `step_0 >= tile_shape[axis]` and each subsequent
            // `step_{i+1} >= grid[ga_i] * step_i`.
            let mut covered_axes = BTreeSet::new();
            let mut by_tensor_axis: BTreeMap<usize, Vec<(GridAxis, u64)>> = BTreeMap::new();
            for m in &tm.mappings {
                if let TileIndexSource::Grid(ga) = m.source
                    && sched.grid[ga.index()] > 1
                {
                    by_tensor_axis.entry(m.axis).or_default().push((ga, m.step));
                }
            }
            for (tensor_axis, mut terms) in by_tensor_axis {
                terms.sort_by_key(|&(_, step)| step);
                let mut required_step = v.shape[tensor_axis];
                for (ga, step) in terms {
                    if step < required_step {
                        return Err(TiledProgramError::OverlappingOutputTiles {
                            view: v.id,
                            grid_axis: ga,
                        });
                    }
                    covered_axes.insert(ga);
                    required_step = step.saturating_mul(u64::from(sched.grid[ga.index()]));
                }
            }
            for &ga in &active_grid_axes {
                if !covered_axes.contains(&ga) {
                    return Err(TiledProgramError::OverlappingOutputTiles {
                        view: v.id,
                        grid_axis: ga,
                    });
                }
            }
        }
    }

    Ok(TiledProgramReport {
        global_shapes,
        views_needing_tail_bounds,
        reduce_add_outputs,
        max_loop_depth,
        loop_max_trips,
    })
}

/// Builds a complete device-agnostic tiled GEMM `C[M, N] = A[M, K] @ B[K, N]` [`TiledProgram`]
/// targeting EITHER NVIDIA (`stage_space = MemorySpace::Smem`) OR TPU (`stage_space = MemorySpace::Vmem`)
/// with exact multi-CTA / multi-program tiling, `K`-loop staging & `ScanStep` accumulation,
/// [`GridRemap`], and optional `split_k > 1` [`DrainMode::ReduceAdd`].
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_gemm_program(
    name: impl Into<String>,
    (m, n, k): (u64, u64, u64),
    (tile_m, tile_n, tile_k): (u32, u32, u32),
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    grid_remap: GridRemap,
    split_k: u32,
) -> Result<TiledProgram, TiledProgramError> {
    use crate::ir::{
        BarrierSpec, KernelFamily, LaunchVariant, PrecisionMode, RoleKind, RoleSpec, ScalarDType,
        Scope, TensorView,
    };
    let split_k = split_k.max(1);
    let (tm64, tn64, tk64) = (u64::from(tile_m), u64::from(tile_n), u64::from(tile_k));
    if m == 0 || n == 0 || k == 0 || tm64 == 0 || tn64 == 0 || tk64 == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "GEMM dimensions and tile sizes must be positive".into(),
        });
    }
    let total_k_tiles = k.div_ceil(tk64);
    if !total_k_tiles.is_multiple_of(u64::from(split_k)) {
        return Err(TiledProgramError::InvalidGridRemap(format!(
            "split_k={split_k} must evenly divide K_tiles={total_k_tiles}"
        )));
    }
    let k_tiles_per_split = total_k_tiles / u64::from(split_k);
    let gx = u32::try_from(m.div_ceil(tm64)).map_err(|_| {
        TiledProgramError::InvalidGlobalShape {
            view: 2,
            detail: "grid X overflows u32".into(),
        }
    })?;
    let gy = u32::try_from(n.div_ceil(tn64)).map_err(|_| {
        TiledProgramError::InvalidGlobalShape {
            view: 2,
            detail: "grid Y overflows u32".into(),
        }
    })?;
    let a_bytes = dtype.byte_size_of(tm64 * tk64);
    let b_bytes = dtype.byte_size_of(tk64 * tn64);
    let c_bytes = ScalarDType::F32.byte_size_of(tm64 * tn64);

    // Views:
    // 0: Gmem A tile [tm, tk] (mapped to global [M, K])
    // 1: Gmem B tile [tk, tn] (mapped to global [K, N])
    // 2: Gmem C tile [tm, tn] (mapped to global [M, N], F32 output)
    // 3: on-chip A tile [tm, tk]
    // 4: on-chip B tile [tk, tn]
    // 5: on-chip partial product [tm, tn] (F32)
    // 6: on-chip running accumulator [tm, tn] (F32)
    // 7: on-chip scan output [tm, tn] (F32)
    let views = vec![
        TensorView::row_major(0, dtype, vec![tm64, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, dtype, vec![tk64, tn64], &["k", "n"], MemorySpace::Gmem, false),
        TensorView::row_major(2, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], MemorySpace::Gmem, true),
        TensorView::row_major(3, dtype, vec![tm64, tk64], &["m", "k"], stage_space, false),
        TensorView::row_major(4, dtype, vec![tk64, tn64], &["k", "n"], stage_space, false),
        TensorView::row_major(5, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], stage_space, false),
        TensorView::row_major(6, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], stage_space, false),
        TensorView::row_major(7, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], stage_space, false),
    ];
    let mut ops = vec![
        ScheduleOp::GenericStore { dst: 6, space: stage_space, role: 0 },
    ];
    if stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    ops.extend([
        ScheduleOp::LoopStart { trip_count_hint: k_tiles_per_split, role: 0 },
        ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 },
        ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 },
        ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: tile_m, n: tile_n, k: tile_k, cta_group: 1, role: 0 },
        ScheduleOp::ScanStep { state: 6, input: 5, output: 7, role: 0 },
        ScheduleOp::LoopEnd { role: 0 },
        ScheduleOp::AsyncCopy { src: 6, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 0, multicast_mask: 0 },
    ]);
    let drain_op_idx = ops.len() - 1;

    let mut a_maps = vec![
        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
    ];
    let mut b_maps = vec![
        TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 },
        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
    ];
    if split_k > 1 {
        let split_k_step = k_tiles_per_split * tk64;
        a_maps.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Z), step: split_k_step });
        b_maps.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: split_k_step });
    }
    let tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: vec![m, k], mappings: a_maps },
        ViewTileMap { view_id: 1, global_shape: vec![k, n], mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![m, n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ];
    let mut op_attachments = BTreeMap::new();
    if split_k > 1 {
        op_attachments.insert(drain_op_idx, TileOpAttachment::Drain(DrainMode::ReduceAdd));
    }
    let schedule = KernelSchedule {
        name: name.into(),
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: [gx, gy, split_k],
        block: [block_threads, 1, 1],
        cluster: [1, 1, 1],
        cta_group: 1,
        roles: vec![RoleSpec {
            id: 0,
            kind: RoleKind::Uniform,
            threads: block_threads,
            reg_target: None,
        }],
        views,
        barriers: vec![BarrierSpec {
            id: 0,
            scope: Scope::Cta,
            expected_arrivals: 1,
            track_tx_bytes: false,
        }],
        rings: vec![],
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap,
        tile_maps,
        op_attachments,
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Builds a complete device-agnostic FlashAttention-2 forward loop [`TiledProgram`] (`Q @ K^T ->
/// OnlineSoftmax(scale_log2, rescale acc) -> P @ V -> ScanStep acc += PV -> drain O_unnorm, M, L`)
/// targeting EITHER NVIDIA (`stage_space = MemorySpace::Smem`) OR TPU (`stage_space = MemorySpace::Vmem`)
/// with [`GridRemap::CausalBandPartition`] and a multi-tile KV loop.
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_flash_attention_program(
    name: impl Into<String>,
    (seq_q, seq_kv, head_dim): (u64, u64, u64),
    (tile_q, tile_kv): (u32, u32),
    io_dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    grid_remap: GridRemap,
    scale_log2: f32,
) -> Result<TiledProgram, TiledProgramError> {
    use crate::ir::{
        KernelFamily, LaunchVariant, PrecisionMode, RoleKind, RoleSpec, ScalarDType, TensorView,
    };
    let (tq64, tkv64) = (u64::from(tile_q), u64::from(tile_kv));
    let d32 = u32::try_from(head_dim).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "head_dim overflows u32".into(),
    })?;
    if seq_q == 0 || seq_kv == 0 || head_dim == 0 || tq64 == 0 || tkv64 == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "attention dimensions and tiles must be positive".into(),
        });
    }
    let gx = u32::try_from(seq_q.div_ceil(tq64)).map_err(|_| {
        TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "seq_q grid overflows u32".into(),
        }
    })?;
    let kv_tiles = seq_kv.div_ceil(tkv64);
    let q_bytes = io_dtype.byte_size_of(tq64 * head_dim);
    let kt_bytes = io_dtype.byte_size_of(head_dim * tkv64);
    let v_bytes = io_dtype.byte_size_of(tkv64 * head_dim);
    let o_bytes = ScalarDType::F32.byte_size_of(tq64 * head_dim);
    let stat_bytes = ScalarDType::F32.byte_size_of(tq64);

    let mut op_attachments = BTreeMap::new();
    op_attachments.insert(
        5,
        TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
            p_view: 11,
            sum_view: 12,
            acc_view: Some(13),
            scale_log2_bits: scale_log2.to_bits(),
        }),
    );
    let prog = TiledProgram {
        schedule: KernelSchedule {
            name: name.into(),
            family: KernelFamily::Attention,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [gx, 1, 1],
            block: [block_threads, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec {
                id: 0,
                kind: RoleKind::Uniform,
                threads: block_threads,
                reg_target: None,
            }],
            views: vec![
                TensorView::row_major(0, io_dtype, vec![tq64, head_dim], &["q", "d"], MemorySpace::Gmem, false),
                TensorView::row_major(1, io_dtype, vec![head_dim, tkv64], &["d", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(2, io_dtype, vec![tkv64, head_dim], &["k", "v"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![tq64, head_dim], &["q", "v"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![tq64], &["q"], MemorySpace::Gmem, true),
                TensorView::row_major(5, ScalarDType::F32, vec![tq64], &["q"], MemorySpace::Gmem, true),
                TensorView::row_major(6, io_dtype, vec![tq64, head_dim], &["q", "d"], stage_space, false),
                TensorView::row_major(7, io_dtype, vec![head_dim, tkv64], &["d", "k"], stage_space, false),
                TensorView::row_major(8, io_dtype, vec![tkv64, head_dim], &["k", "v"], stage_space, false),
                TensorView::row_major(9, ScalarDType::F32, vec![tq64, tkv64], &["q", "k"], stage_space, false),
                TensorView::row_major(10, ScalarDType::F32, vec![tq64], &["q"], stage_space, false),
                TensorView::row_major(11, io_dtype, vec![tq64, tkv64], &["q", "k"], stage_space, false),
                TensorView::row_major(12, ScalarDType::F32, vec![tq64], &["q"], stage_space, false),
                TensorView::row_major(13, ScalarDType::F32, vec![tq64, head_dim], &["q", "v"], stage_space, false),
                TensorView::row_major(14, ScalarDType::F32, vec![tq64, head_dim], &["q", "v"], stage_space, false),
                TensorView::row_major(15, ScalarDType::F32, vec![tq64, head_dim], &["q", "v"], stage_space, false),
            ],
            barriers: vec![],
            rings: vec![],
            ops: vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 6, ring: None, slot: 0, bytes: q_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::LoopStart { trip_count_hint: kv_tiles, role: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 7, ring: None, slot: 0, bytes: kt_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 8, ring: None, slot: 0, bytes: v_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::Product { lhs: 6, rhs: 7, acc: 9, m: tile_q, n: tile_kv, k: d32, cta_group: 1, role: 0 },
                ScheduleOp::Reduce { src: 9, dst: 10, axis: 1, role: 0 },
                ScheduleOp::Product { lhs: 11, rhs: 8, acc: 14, m: tile_q, n: d32, k: tile_kv, cta_group: 1, role: 0 },
                ScheduleOp::ScanStep { state: 13, input: 14, output: 15, role: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::AsyncCopy { src: 13, dst: 3, ring: None, slot: 0, bytes: o_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 10, dst: 4, ring: None, slot: 0, bytes: stat_bytes, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 12, dst: 5, ring: None, slot: 0, bytes: stat_bytes, role: 0, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        },
        grid_remap,
        tile_maps: vec![
            ViewTileMap { view_id: 0, global_shape: vec![seq_q, head_dim], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
            ViewTileMap { view_id: 1, global_shape: vec![head_dim, seq_kv], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tkv64 }] },
            ViewTileMap { view_id: 2, global_shape: vec![seq_kv, head_dim], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tkv64 }] },
            ViewTileMap { view_id: 3, global_shape: vec![seq_q, head_dim], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
            ViewTileMap { view_id: 4, global_shape: vec![seq_q], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
            ViewTileMap { view_id: 5, global_shape: vec![seq_q], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
        ],
        op_attachments,
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Unified device-agnostic tiled pipeline lowering contract implemented by BOTH `rime-ptx`
/// (NVIDIA PTX) and `rime-mosaic-tpu` (OpenXLA Mosaic TPU MLIR).
pub trait TiledScheduleLowerer {
    type Target;
    type Artifact;
    type Error;

    fn lower_tiled(
        &self,
        program: &TiledProgram,
        target: &Self::Target,
    ) -> Result<Self::Artifact, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        BarrierSpec, KernelFamily, LaunchVariant, PrecisionMode, RoleKind, RoleSpec, ScalarDType,
        Scope, TensorView,
    };

    #[test]
    fn grid_remaps_are_exact_bijections_across_irregular_grids() {
        for grid in [[1, 1, 1], [5, 3, 1], [7, 4, 2], [4, 4, 1]] {
            let total = (grid[0] * grid[1] * grid[2]) as usize;
            for remap in [
                GridRemap::Identity,
                GridRemap::SwizzleGroup { group_x: 2 },
                GridRemap::SwizzleGroup { group_x: 4 },
                GridRemap::CausalBandPartition { group_x: 2, longest_first: true },
                GridRemap::CausalBandPartition { group_x: 3, longest_first: false },
            ] {
                let mut seen = BTreeSet::new();
                for z in 0..grid[2] {
                    for y in 0..grid[1] {
                        for x in 0..grid[0] {
                            let [lx, ly, lz] = remap.eval(grid, [x, y, z]);
                            assert!(lx < grid[0] && ly < grid[1] && lz < grid[2]);
                            assert!(seen.insert([lx, ly, lz]), "collision under {remap:?}");
                        }
                    }
                }
                assert_eq!(seen.len(), total);
            }
        }
    }

    #[test]
    fn validates_disjoint_multi_cta_outputs_tail_bounds_and_reduce_add() {
        let sched = KernelSchedule {
            name: "tiled_gemm_2x3".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [2, 3, 1],
            block: [32, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: 32, reg_target: Some(64) }],
            views: vec![
                TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::F32, vec![8, 4], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![4, 4], &["m", "n"], MemorySpace::Gmem, true),
            ],
            barriers: vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }],
            rings: vec![],
            ops: vec![ScheduleOp::Product {
                lhs: 0, rhs: 1, acc: 2, m: 4, n: 4, k: 8, cta_group: 1, role: 0,
            }],
            requires_gradient_barrier: false,
        };

        // Valid disjoint 2x3 tiling with odd tail M=7 (tile M=4 -> CTA 1 overhangs [4..8) > 7).
        let prog = TiledProgram {
            schedule: sched.clone(),
            grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
            tile_maps: vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![7, 8],
                    mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 }],
                },
                ViewTileMap {
                    view_id: 1,
                    global_shape: vec![8, 12],
                    mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 4 }],
                },
                ViewTileMap {
                    view_id: 2,
                    global_shape: vec![7, 12],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 4 },
                    ],
                },
            ],
            op_attachments: BTreeMap::new(),
        };
        let rep = validate_tiled_program(&prog).expect("valid disjoint tiled GEMM");
        assert!(rep.views_needing_tail_bounds.contains(&0));
        assert!(rep.views_needing_tail_bounds.contains(&2));
        assert!(!rep.views_needing_tail_bounds.contains(&1));

        // Missing Grid(Y) mapping on output view 2 must fail with OverlappingOutputTiles(Y).
        let mut bad_overlap = prog.clone();
        bad_overlap.tile_maps[2].mappings.pop();
        assert_eq!(
            validate_tiled_program(&bad_overlap),
            Err(TiledProgramError::OverlappingOutputTiles {
                view: 2,
                grid_axis: GridAxis::Y,
            })
        );

        // Attaching DrainMode::ReduceAdd to op 0 explicitly admits overlapping output writes.
        let mut split_k = bad_overlap;
        split_k.op_attachments.insert(0, TileOpAttachment::Drain(DrainMode::ReduceAdd));
        let rep_sk = validate_tiled_program(&split_k).expect("ReduceAdd admits overlapping grid writes");
        assert!(rep_sk.reduce_add_outputs.contains(&2));

        // Step smaller than tile extent overlaps adjacent CTAs and is rejected.
        let mut bad_step = prog.clone();
        bad_step.tile_maps[2].mappings[0].step = 2;
        assert_eq!(
            validate_tiled_program(&bad_step),
            Err(TiledProgramError::OverlappingOutputTiles {
                view: 2,
                grid_axis: GridAxis::X,
            })
        );

        // Invalid reg_target (not multiple of 8) is rejected.
        let mut bad_regs = prog;
        bad_regs.schedule.roles[0].reg_target = Some(60);
        assert_eq!(
            validate_tiled_program(&bad_regs),
            Err(TiledProgramError::InvalidRoleRegTarget { role: 0, regs: 60 })
        );
    }
}
