//! Device-agnostic batched multi-head/GQA chunked recurrence (`GDN`, `KDA`, `SSD` forward &
//! backward with optional fused `QkNormRope` prologue & `GatedRmsNorm` epilogue + 2-stage VMEM
//! DMA double-buffering) and dynamic ragged grouped MoE GEMM (`GMM` / `TGMM`) [`TiledProgram`]
//! builders.

use std::collections::BTreeMap;

use crate::ir::{
    BarrierSpec, BufferId, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, PrecisionMode,
    RingSpec, RoleKind, RoleSpec, ScalarDType, ScheduleOp, Scope,
};
use crate::tile_graph::{
    ChunkDecayMode, DrainMode, ElementwiseBinOp, GateActivation, GridAxis, GridRemap, ReduceKind,
    TileDimMap, TileIndexSource, TileOpAttachment, TileViews, TiledProgram, TiledProgramError,
    ViewTileMap, tiled_program, validate_tiled_program,
};

/// Log-decay layout for batched chunked recurrences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecayAxis {
    /// Ungated linear / delta recurrence (no decay tensor).
    None,
    /// Scalar log-decay per head: `[B, Hv, T]` (or `[B, T, Hv]` when `bthd = true`), used by GDN & SSD.
    PerHead,
    /// Per-key-dimension vector log-decay: `[B, Hv, T, Dk]` (or `[B, T, Hv, Dk]` when `bthd = true`), used by KDA.
    PerKeyDim,
}

/// Optional fused gated RMSNorm epilogue (`Y = (O * rsqrt(mean(O^2) + eps) * weight?) * act(z)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatedRmsNormConfig {
    pub eps_bits: u32,
    pub activation: GateActivation,
    pub has_weight: bool,
}

/// Optional fused Q/K normalization + RoPE prologue applied directly on staged `[C, Dk]` tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QkNormRopeConfig {
    pub eps_bits: u32,
    /// `true` = L2-norm (`rsqrt(sum(x^2) + eps)`, Qwen3.5 GDN); `false` = RMSNorm (`rsqrt(mean(x^2) + eps)`).
    pub l2_norm: bool,
    pub has_rope: bool,
}

/// Complete configuration for batched multi-head / GQA chunked GDN, KDA, and SSD recurrences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchedChunkRecurrenceConfig {
    pub batch: u64,
    pub num_k_heads: u64,
    pub num_v_heads: u64,
    pub seq_len: u64,
    pub key_dim: u64,
    pub value_dim: u64,
    /// Chunk size (`0` requests target-derived planning in `rime-mosaic-tpu`).
    pub chunk_size: u32,
    pub io_dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub decay: DecayAxis,
    /// `true` = GDN / KDA delta rule with WY transform `(I + A)^{-1}`; `false` = SSD / linear gated recurrence.
    pub delta_rule: bool,
    /// `false` = TPU HBM-aligned `[B, H, T, D]`; `true` = `[B, T, H, D]`.
    pub bthd: bool,
    pub scale_bits: u32,
    /// `true` = decay exponent base 2 (`exp2`); `false` = natural log (`exp`).
    pub base2: bool,
    /// `true` = `g` input is already chunk-local inclusive cumsum; `false` = kernel computes cumsum in VMEM.
    pub input_is_cumsum: bool,
    /// Write gate `beta` (`[B, Hv, T]` / `[B, T, Hv]`, F32). Required when `delta_rule = true`.
    pub has_beta: bool,
    pub has_initial_state: bool,
    pub emit_chunk_states: bool,
    /// Optional packed-document reset flags `starts [B, T]` (`I32`, nonzero starts a new document).
    pub has_starts: bool,
    /// Optional fused `GatedRmsNorm` epilogue on forward output (reads `z` and optional `weight`).
    pub epilogue_norm: Option<GatedRmsNormConfig>,
    /// Optional fused Q/K norm + RoPE prologue on forward `Q, K`.
    pub prologue_qknorm_rope: Option<QkNormRopeConfig>,
    /// On-chip DMA ring stage count (`1` = unringed; `2` = 2-stage software-pipelined ping-pong).
    pub ring_stages: u32,
}

impl BatchedChunkRecurrenceConfig {
    fn validate(&self) -> Result<(u64, u32, u32, u32, u64, u32), TiledProgramError> {
        let invalid = |detail: String| TiledProgramError::InvalidGlobalShape { view: 0, detail };
        if self.batch == 0
            || self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.seq_len == 0
            || self.key_dim == 0
            || self.value_dim == 0
            || self.chunk_size == 0
        {
            return Err(invalid(
                "batched chunk recurrence requires positive batch, heads, seq_len, key_dim, value_dim, and chunk_size".into(),
            ));
        }
        if !self.num_v_heads.is_multiple_of(self.num_k_heads) {
            return Err(invalid(format!(
                "num_v_heads ({}) must be a multiple of num_k_heads ({})",
                self.num_v_heads, self.num_k_heads
            )));
        }
        let c64 = u64::from(self.chunk_size);
        if self.delta_rule && (self.chunk_size < 2 || !self.chunk_size.is_power_of_two()) {
            return Err(invalid(format!(
                "delta_rule requires power-of-two chunk_size >= 2, got {}",
                self.chunk_size
            )));
        }
        if self.delta_rule && !self.has_beta {
            return Err(invalid("delta_rule requires has_beta = true".into()));
        }
        if !f32::from_bits(self.scale_bits).is_finite() {
            return Err(invalid("scale must be finite".into()));
        }
        if let Some(ep) = self.epilogue_norm {
            let eps = f32::from_bits(ep.eps_bits);
            if !eps.is_finite() || eps < 0.0 {
                return Err(invalid("epilogue_norm eps must be finite >= 0".into()));
            }
        }
        if let Some(pr) = self.prologue_qknorm_rope {
            let eps = f32::from_bits(pr.eps_bits);
            if !eps.is_finite() || eps < 0.0 {
                return Err(invalid("prologue_qknorm_rope eps must be finite >= 0".into()));
            }
            if pr.has_rope && !self.key_dim.is_multiple_of(2) {
                return Err(invalid(format!(
                    "prologue_qknorm_rope RoPE requires even key_dim, got {}",
                    self.key_dim
                )));
            }
        }
        let gqa_group = u32::try_from(self.num_v_heads / self.num_k_heads)
            .map_err(|_| invalid("GQA group overflows u32".into()))?;
        let dk32 = u32::try_from(self.key_dim).map_err(|_| invalid("key_dim overflows u32".into()))?;
        let dv32 = u32::try_from(self.value_dim).map_err(|_| invalid("value_dim overflows u32".into()))?;
        let num_chunks = self.seq_len.div_ceil(c64);
        let grid_b = u32::try_from(self.batch).map_err(|_| invalid("batch overflows u32".into()))?;
        let _ = grid_b;
        Ok((c64, dk32, dv32, gqa_group, num_chunks, self.chunk_size))
    }
}

fn head_source(is_k_head: bool, gqa_group: u32) -> TileIndexSource {
    if is_k_head && gqa_group > 1 {
        TileIndexSource::GridDiv { axis: GridAxis::Y, div: gqa_group }
    } else {
        TileIndexSource::Grid(GridAxis::Y)
    }
}

#[allow(clippy::too_many_arguments)]
fn add_4d_seq_view(
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
    dtype: ScalarDType,
    batch: u64,
    heads: u64,
    seq_len: u64,
    dim: u64,
    c64: u64,
    bthd: bool,
    is_k_head: bool,
    gqa_group: u32,
    loop_src: TileIndexSource,
    is_output: bool,
) -> BufferId {
    let (tile_shape, gshape, names, b_ax, h_ax, t_ax) = if bthd {
        (vec![1, c64, 1, dim], vec![batch, seq_len, heads, dim], ["b", "t", "h", "d"], 0usize, 2usize, 1usize)
    } else {
        (vec![1, 1, c64, dim], vec![batch, heads, seq_len, dim], ["b", "h", "t", "d"], 0usize, 1usize, 2usize)
    };
    let id = views.add(dtype, tile_shape, &names, MemorySpace::Gmem, is_output);
    let mut mappings = Vec::with_capacity(3);
    if batch > 1 {
        mappings.push(TileDimMap { axis: b_ax, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    if heads > 1 {
        mappings.push(TileDimMap { axis: h_ax, source: head_source(is_k_head, gqa_group), step: 1 });
    }
    mappings.push(TileDimMap { axis: t_ax, source: loop_src, step: c64 });
    tile_maps.push(ViewTileMap { view_id: id, global_shape: gshape, mappings });
    id
}

#[allow(clippy::too_many_arguments)]
fn add_3d_seq_view(
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
    dtype: ScalarDType,
    batch: u64,
    heads: u64,
    seq_len: u64,
    c64: u64,
    bthd: bool,
    loop_src: TileIndexSource,
    is_output: bool,
) -> BufferId {
    let (tile_shape, gshape, names, b_ax, h_ax, t_ax) = if bthd {
        (vec![1, c64, 1], vec![batch, seq_len, heads], ["b", "t", "h"], 0usize, 2usize, 1usize)
    } else {
        (vec![1, 1, c64], vec![batch, heads, seq_len], ["b", "h", "t"], 0usize, 1usize, 2usize)
    };
    let id = views.add(dtype, tile_shape, &names, MemorySpace::Gmem, is_output);
    let mut mappings = Vec::with_capacity(3);
    if batch > 1 {
        mappings.push(TileDimMap { axis: b_ax, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    if heads > 1 {
        mappings.push(TileDimMap { axis: h_ax, source: TileIndexSource::Grid(GridAxis::Y), step: 1 });
    }
    mappings.push(TileDimMap { axis: t_ax, source: loop_src, step: c64 });
    tile_maps.push(ViewTileMap { view_id: id, global_shape: gshape, mappings });
    id
}

#[allow(clippy::too_many_arguments)]
fn add_4d_state_view(
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
    dtype: ScalarDType,
    batch: u64,
    heads: u64,
    dk: u64,
    dv: u64,
    is_output: bool,
) -> BufferId {
    let id = views.add(dtype, vec![1, 1, dk, dv], &["b", "h", "dk", "dv"], MemorySpace::Gmem, is_output);
    let mut mappings = Vec::with_capacity(2);
    if batch > 1 {
        mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    if heads > 1 {
        mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 1 });
    }
    tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, heads, dk, dv], mappings });
    id
}

#[allow(clippy::too_many_arguments)]
fn add_4d_chunk_tape_view(
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
    dtype: ScalarDType,
    batch: u64,
    heads: u64,
    num_chunks: u64,
    dk: u64,
    dv: u64,
    loop_src: TileIndexSource,
    is_output: bool,
) -> Result<BufferId, TiledProgramError> {
    let tape_rows = num_chunks.checked_mul(dk).ok_or_else(|| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "H_chunks tape rows overflow u64".into(),
    })?;
    let id = views.add(dtype, vec![1, 1, dk, dv], &["b", "h", "cdk", "dv"], MemorySpace::Gmem, is_output);
    let mut mappings = Vec::with_capacity(3);
    if batch > 1 {
        mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    if heads > 1 {
        mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 1 });
    }
    mappings.push(TileDimMap { axis: 2, source: loop_src, step: dk });
    tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, heads, tape_rows, dv], mappings });
    Ok(id)
}

fn add_2d_starts_view(
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
    batch: u64,
    seq_len: u64,
    c64: u64,
    loop_src: TileIndexSource,
) -> BufferId {
    let id = views.add(ScalarDType::I32, vec![1, c64], &["b", "t"], MemorySpace::Gmem, false);
    let mut mappings = Vec::with_capacity(2);
    if batch > 1 {
        mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    mappings.push(TileDimMap { axis: 1, source: loop_src, step: c64 });
    tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, seq_len], mappings });
    id
}

fn add_3d_rope_view(
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
    batch: u64,
    seq_len: u64,
    half_d: u64,
    c64: u64,
    loop_src: TileIndexSource,
) -> BufferId {
    let id = views.add(ScalarDType::F32, vec![1, c64, half_d], &["b", "t", "dh"], MemorySpace::Gmem, false);
    let mut mappings = Vec::with_capacity(2);
    if batch > 1 {
        mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    mappings.push(TileDimMap { axis: 1, source: loop_src, step: c64 });
    tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, seq_len, half_d], mappings });
    id
}

fn push_copy(ops: &mut Vec<ScheduleOp>, views: &TileViews, src: BufferId, dst: BufferId) {
    let bytes = views.0[src as usize].bytes();
    ops.push(ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role: 0, multicast_mask: 0 });
}

fn push_reduce(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    src: BufferId,
    dst: BufferId,
    axis: u32,
    kind: ReduceKind,
) {
    atts.insert(ops.len(), TileOpAttachment::Reduce(kind));
    ops.push(ScheduleOp::Reduce { src, dst, axis, role: 0 });
}

fn push_product(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    lhs: BufferId,
    rhs: BufferId,
    acc: BufferId,
    (m, n, k): (u32, u32, u32),
    (tl, tr): (bool, bool),
) {
    if tl || tr {
        atts.insert(ops.len(), TileOpAttachment::Product { transpose_lhs: tl, transpose_rhs: tr });
    }
    ops.push(ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group: 1, role: 0 });
}

fn push_binop(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    a: BufferId,
    b: BufferId,
    out: BufferId,
    op: ElementwiseBinOp,
) {
    if op != ElementwiseBinOp::Add {
        atts.insert(ops.len(), TileOpAttachment::ElementwiseOp(op));
    }
    ops.push(ScheduleOp::elementwise(vec![a, b], out, 0));
}

struct StagedRingBuilder {
    barriers: Vec<BarrierSpec>,
    rings: Vec<RingSpec>,
    ring_pairs: Vec<(u32, u32, BufferId, BufferId, u64)>,
}

impl StagedRingBuilder {
    fn new() -> Self {
        Self { barriers: Vec::new(), rings: Vec::new(), ring_pairs: Vec::new() }
    }

    fn add_ring(&mut self, views: &TileViews, src: BufferId, dst: BufferId, stages: u32) {
        let rid = self.rings.len() as u32;
        let fb = self.barriers.len() as u32;
        let eb = fb + 1;
        let bytes = views.0[src as usize].bytes();
        self.barriers.push(BarrierSpec { id: fb, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true });
        self.barriers.push(BarrierSpec { id: eb, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
        self.rings.push(RingSpec {
            id: rid,
            space: views.0[dst as usize].space,
            stages,
            bytes_per_stage: bytes,
            full_barrier: fb,
            empty_barrier: eb,
            producer_role: 0,
            consumer_role: 0,
        });
        self.ring_pairs.push((rid, fb, src, dst, bytes));
    }

    fn emit_inits(&self, ops: &mut Vec<ScheduleOp>) {
        for b in &self.barriers {
            ops.push(ScheduleOp::BarrierInit { barrier: b.id, role: 0 });
        }
    }

    fn emit_loop_loads(&self, ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>) {
        for &(rid, fb, src, dst, bytes) in &self.ring_pairs {
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::RingAcquire { ring: rid, slot: 0, phase: 0, for_producer: true, role: 0 });
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::BarrierArrive { barrier: fb, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: bytes, masked_drain: false });
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::AsyncCopy { src, dst, ring: Some(rid), slot: 0, bytes, role: 0, multicast_mask: 0 });
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::RingRelease { ring: rid, slot: 0, for_producer: true, role: 0 });
        }
        for &(rid, fb, _, _, _) in &self.ring_pairs {
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::BarrierWait { barrier: fb, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::RingAcquire { ring: rid, slot: 0, phase: 0, for_producer: false, role: 0 });
        }
    }

    fn emit_loop_releases(&self, ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>) {
        for &(rid, _, _, _, _) in &self.ring_pairs {
            atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
            ops.push(ScheduleOp::RingRelease { ring: rid, slot: 0, for_producer: false, role: 0 });
        }
    }
}

/// Builds a fused, single-kernel batched multi-head / GQA chunked recurrence forward
/// [`TiledProgram`] covering GDN (`DecayAxis::PerHead`, `delta_rule = true`), KDA
/// (`DecayAxis::PerKeyDim`, `delta_rule = true`), and SSD (`delta_rule = false`), with optional
/// fused `QkNormRope` prologue, optional fused `GatedRmsNorm` epilogue, optional packed-document
/// `starts`, and 2-stage VMEM DMA double-buffering (`ring_stages == 2`).
///
/// GMEM input order: `[Q, K, V, g?, beta?, H_0?, starts?, z?, norm_weight?, cos?, sin?]`.
/// GMEM output order: `[O_or_Y, H_final, H_chunks?]`.
pub fn build_tiled_batched_chunk_recurrence_fwd(
    name: impl Into<String>,
    cfg: BatchedChunkRecurrenceConfig,
    stage_space: MemorySpace,
    block_threads: u32,
) -> Result<TiledProgram, TiledProgramError> {
    let (c64, dk32, dv32, gqa_group, num_chunks, c32) = cfg.validate()?;
    if cfg.epilogue_norm.is_some() || cfg.prologue_qknorm_rope.is_some() {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "build_tiled_batched_chunk_recurrence_bwd does not yet support fused epilogue_norm or prologue_qknorm_rope backward adjoints (pass None)".into(),
        });
    }
    let (b, hk, hv, t, dk, dv) = (
        cfg.batch, cfg.num_k_heads, cfg.num_v_heads, cfg.seq_len, cfg.key_dim, cfg.value_dim,
    );
    let gx = u32::try_from(b).map_err(|_| TiledProgramError::InvalidGlobalShape { view: 0, detail: "batch > u32".into() })?;
    let gy = u32::try_from(hv).map_err(|_| TiledProgramError::InvalidGlobalShape { view: 0, detail: "heads > u32".into() })?;
    let lp0 = TileIndexSource::Loop(0);
    let one_bits = 1.0f32.to_bits();

    let mut views = TileViews::default();
    let mut tile_maps = Vec::new();

    // GMEM inputs
    let q_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lp0, false);
    let k_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lp0, false);
    let v_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lp0, false);
    let g_g = match cfg.decay {
        DecayAxis::None => None,
        DecayAxis::PerHead => Some(add_3d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, c64, cfg.bthd, lp0, false)),
        DecayAxis::PerKeyDim => Some(add_4d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, dk, c64, cfg.bthd, false, 1, lp0, false)),
    };
    let beta_g = cfg.has_beta.then(|| {
        add_3d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, c64, cfg.bthd, lp0, false)
    });
    let h0_g = cfg.has_initial_state.then(|| add_4d_state_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, dk, dv, false));
    let starts_g = cfg.has_starts.then(|| add_2d_starts_view(&mut views, &mut tile_maps, b, t, c64, lp0));
    let z_g = cfg.epilogue_norm.map(|_| {
        add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lp0, false)
    });
    let nw_g = cfg.epilogue_norm.filter(|e| e.has_weight).map(|_| {
        views.add(ScalarDType::F32, vec![dv], &["dv"], MemorySpace::Gmem, false)
    });
    let (cos_g, sin_g) = if cfg.prologue_qknorm_rope.is_some_and(|p| p.has_rope) {
        let half = dk / 2;
        (
            Some(add_3d_rope_view(&mut views, &mut tile_maps, b, t, half, c64, lp0)),
            Some(add_3d_rope_view(&mut views, &mut tile_maps, b, t, half, c64, lp0)),
        )
    } else {
        (None, None)
    };

    // GMEM outputs
    let o_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.out_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lp0, true);
    let h_g = add_4d_state_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, dk, dv, true);
    let hc_g = if cfg.emit_chunk_states {
        Some(add_4d_chunk_tape_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, num_chunks, dk, dv, lp0, true)?)
    } else {
        None
    };

    // Staged VMEM/SMEM views
    let q_in_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let k_in_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let v_s = views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let g_in_s = match cfg.decay {
        DecayAxis::None => None,
        DecayAxis::PerHead => Some(views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false)),
        DecayAxis::PerKeyDim => Some(views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false)),
    };
    let g_cum_s = if g_in_s.is_some() && !cfg.input_is_cumsum {
        match cfg.decay {
            DecayAxis::PerHead => Some(views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false)),
            DecayAxis::PerKeyDim => Some(views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false)),
            DecayAxis::None => None,
        }
    } else {
        g_in_s
    };
    let beta_s = cfg.has_beta.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false));
    let starts_s = cfg.has_starts.then(|| views.add(ScalarDType::I32, vec![c64], &["c"], stage_space, false));
    let z_s = cfg.epilogue_norm.map(|_| views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false));
    let nw_s = nw_g.map(|_| views.add(ScalarDType::F32, vec![dv], &["dv"], stage_space, false));
    let cos_s = cos_g.map(|_| views.add(ScalarDType::F32, vec![c64, dk / 2], &["c", "dh"], stage_space, false));
    let sin_s = sin_g.map(|_| views.add(ScalarDType::F32, vec![c64, dk / 2], &["c", "dh"], stage_space, false));

    let (q_s, k_s) = if cfg.prologue_qknorm_rope.is_some() {
        (
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false),
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false),
        )
    } else {
        (q_in_s, k_in_s)
    };

    let h_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let h_cast_s = views.add(cfg.io_dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let h_dec_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);

    // Optional delta-rule WY staging views
    let wy = if cfg.delta_rule {
        Some((
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // k_beta_s
            views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false), // v_beta_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // a_raw_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // a_dec_s
            views.add(cfg.io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false), // t_inv_s
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // k_g_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // w_f32_s
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // w_s
            views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false), // u_s
            views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false), // wh_s
            views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false), // v_new_s
        ))
    } else {
        None
    };
    let ssd_v_scaled_s = (!cfg.delta_rule && cfg.has_beta)
        .then(|| views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false));

    let q_dec_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let o_inter_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let s_raw_s = (cfg.decay != DecayAxis::PerKeyDim)
        .then(|| views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false));
    let s_dec_s = views.add(cfg.io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false);
    let o_intra_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let o_f32_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let o_out_s = if cfg.epilogue_norm.is_some() || cfg.out_dtype != ScalarDType::F32 {
        views.add(cfg.out_dtype, vec![c64, dv], &["c", "dv"], stage_space, false)
    } else {
        o_f32_s
    };
    let k_dec_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);

    // Enable 2-stage VMEM DMA double-buffering on full-chunk multi-chunk loops when requested.
    let use_rings = cfg.ring_stages >= 2
        && num_chunks >= 2
        && t.is_multiple_of(c64)
        && stage_space == MemorySpace::Vmem;
    let mut rb = StagedRingBuilder::new();
    if use_rings {
        rb.add_ring(&views, q_g, q_in_s, cfg.ring_stages);
        rb.add_ring(&views, k_g, k_in_s, cfg.ring_stages);
        rb.add_ring(&views, v_g, v_s, cfg.ring_stages);
        if let (Some(gg), Some(gs)) = (g_g, g_in_s) {
            rb.add_ring(&views, gg, gs, cfg.ring_stages);
        }
        if let (Some(bg), Some(bs)) = (beta_g, beta_s) {
            rb.add_ring(&views, bg, bs, cfg.ring_stages);
        }
        if let (Some(zg), Some(zs)) = (z_g, z_s) {
            rb.add_ring(&views, zg, zs, cfg.ring_stages);
        }
        if let (Some(sg), Some(ss)) = (starts_g, starts_s) {
            rb.add_ring(&views, sg, ss, cfg.ring_stages);
        }
        if let (Some(cg), Some(cs)) = (cos_g, cos_s) {
            rb.add_ring(&views, cg, cs, cfg.ring_stages);
        }
        if let (Some(sg), Some(ss)) = (sin_g, sin_s) {
            rb.add_ring(&views, sg, ss, cfg.ring_stages);
        }
    }

    let mut ops = Vec::new();
    let mut atts = BTreeMap::new();
    rb.emit_inits(&mut ops);
    if let (Some(nwg), Some(nws)) = (nw_g, nw_s) {
        push_copy(&mut ops, &views, nwg, nws);
    }
    if let Some(h0) = h0_g {
        push_copy(&mut ops, &views, h0, h_s);
    } else {
        ops.push(ScheduleOp::GenericStore { dst: h_s, space: stage_space, role: 0 });
        if stage_space == MemorySpace::Smem {
            ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        }
    }

    ops.push(ScheduleOp::LoopStart { trip_count_hint: num_chunks, role: 0 });
    if use_rings {
        rb.emit_loop_loads(&mut ops, &mut atts);
    } else {
        push_copy(&mut ops, &views, q_g, q_in_s);
        push_copy(&mut ops, &views, k_g, k_in_s);
        push_copy(&mut ops, &views, v_g, v_s);
        if let (Some(gg), Some(gs)) = (g_g, g_in_s) {
            push_copy(&mut ops, &views, gg, gs);
        }
        if let (Some(bg), Some(bs)) = (beta_g, beta_s) {
            push_copy(&mut ops, &views, bg, bs);
        }
        if let (Some(zg), Some(zs)) = (z_g, z_s) {
            push_copy(&mut ops, &views, zg, zs);
        }
        if let (Some(sg), Some(ss)) = (starts_g, starts_s) {
            push_copy(&mut ops, &views, sg, ss);
        }
        if let (Some(cg), Some(cs)) = (cos_g, cos_s) {
            push_copy(&mut ops, &views, cg, cs);
        }
        if let (Some(sg), Some(ss)) = (sin_g, sin_s) {
            push_copy(&mut ops, &views, sg, ss);
        }
    }

    // Optional fused Q/K norm + RoPE prologue
    if let Some(pr) = cfg.prologue_qknorm_rope {
        let kind = ReduceKind::QkNormRope {
            cos_view: cos_s,
            sin_view: sin_s,
            eps_bits: pr.eps_bits,
            l2_norm: pr.l2_norm,
        };
        push_reduce(&mut ops, &mut atts, q_in_s, q_s, 1, kind);
        push_reduce(&mut ops, &mut atts, k_in_s, k_s, 1, kind);
    }

    // Optional intra-chunk cumulative decay prefix sum
    if let (Some(gin), Some(gcum)) = (g_in_s, g_cum_s)
        && gin != gcum
    {
        push_reduce(
            &mut ops,
            &mut atts,
            gin,
            gcum,
            0,
            ReduceKind::ChunkCumsum { starts_view: starts_s, base2: cfg.base2, reverse: false },
        );
    }

    // Cast & optionally snapshot entering chunk state H_c
    ops.push(ScheduleOp::elementwise(vec![h_s], h_cast_s, 0));
    if let Some(hcg) = hc_g {
        push_copy(&mut ops, &views, h_cast_s, hcg);
    }

    // Delta rule WY transform or SSD beta scaling -> v_eff_s
    let v_eff_s = if let Some((
        k_beta_s, v_beta_s, a_raw_s, a_dec_s, t_inv_s, k_g_s, w_f32_s, w_s, u_s, wh_s, v_new_s,
    )) = wy
    {
        push_reduce(
            &mut ops, &mut atts, k_s, k_beta_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        push_reduce(
            &mut ops, &mut atts, v_s, v_beta_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        if cfg.decay == DecayAxis::PerKeyDim {
            push_reduce(
                &mut ops, &mut atts, k_beta_s, a_dec_s, 1,
                ReduceKind::PerKeyIntraScores {
                    k_view: k_s,
                    g_view: g_cum_s.expect("PerKeyDim g"),
                    beta_view: None,
                    starts_view: starts_s,
                    scale_bits: one_bits,
                    strict: true,
                    base2: cfg.base2,
                },
            );
        } else {
            push_product(&mut ops, &mut atts, k_beta_s, k_s, a_raw_s, (c32, c32, dk32), (false, true));
            push_reduce(
                &mut ops, &mut atts, a_raw_s, a_dec_s, 1,
                ReduceKind::ChunkDecay {
                    g_view: g_cum_s,
                    starts_view: starts_s,
                    scale_bits: one_bits,
                    mode: ChunkDecayMode::StrictCausalIntra,
                    base2: cfg.base2,
                },
            );
        }
        push_reduce(&mut ops, &mut atts, a_dec_s, t_inv_s, 1, ReduceKind::UnitLowerTriSolve);
        push_reduce(
            &mut ops, &mut atts, k_beta_s, k_g_s, 1,
            ReduceKind::ChunkDecay {
                g_view: g_cum_s,
                starts_view: starts_s,
                scale_bits: one_bits,
                mode: ChunkDecayMode::RowForward,
                base2: cfg.base2,
            },
        );
        push_product(&mut ops, &mut atts, t_inv_s, k_g_s, w_f32_s, (c32, dk32, c32), (false, false));
        ops.push(ScheduleOp::elementwise(vec![w_f32_s], w_s, 0));
        push_product(&mut ops, &mut atts, t_inv_s, v_beta_s, u_s, (c32, dv32, c32), (false, false));
        push_product(&mut ops, &mut atts, w_s, h_cast_s, wh_s, (c32, dv32, dk32), (false, false));
        push_binop(&mut ops, &mut atts, u_s, wh_s, v_new_s, ElementwiseBinOp::Sub);
        v_new_s
    } else if let Some(vs_scaled) = ssd_v_scaled_s {
        push_reduce(
            &mut ops, &mut atts, v_s, vs_scaled, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        vs_scaled
    } else {
        v_s
    };

    // Output O = (Q * scale * exp(g)) @ H_c + S @ V_eff
    push_reduce(
        &mut ops, &mut atts, q_s, q_dec_s, 1,
        ReduceKind::ChunkDecay {
            g_view: g_cum_s,
            starts_view: starts_s,
            scale_bits: cfg.scale_bits,
            mode: ChunkDecayMode::RowForward,
            base2: cfg.base2,
        },
    );
    push_product(&mut ops, &mut atts, q_dec_s, h_cast_s, o_inter_s, (c32, dv32, dk32), (false, false));
    if cfg.decay == DecayAxis::PerKeyDim {
        push_reduce(
            &mut ops, &mut atts, q_s, s_dec_s, 1,
            ReduceKind::PerKeyIntraScores {
                k_view: k_s,
                g_view: g_cum_s.expect("PerKeyDim g"),
                beta_view: None,
                starts_view: starts_s,
                scale_bits: cfg.scale_bits,
                strict: false,
                base2: cfg.base2,
            },
        );
    } else {
        let sraw = s_raw_s.expect("PerHead/None s_raw");
        push_product(&mut ops, &mut atts, q_s, k_s, sraw, (c32, c32, dk32), (false, true));
        push_reduce(
            &mut ops, &mut atts, sraw, s_dec_s, 1,
            ReduceKind::ChunkDecay {
                g_view: g_cum_s,
                starts_view: starts_s,
                scale_bits: cfg.scale_bits,
                mode: ChunkDecayMode::CausalIntra,
                base2: cfg.base2,
            },
        );
    }
    push_product(&mut ops, &mut atts, s_dec_s, v_eff_s, o_intra_s, (c32, dv32, c32), (false, false));
    push_binop(&mut ops, &mut atts, o_inter_s, o_intra_s, o_f32_s, ElementwiseBinOp::Add);
    if let Some(ep) = cfg.epilogue_norm {
        push_reduce(
            &mut ops, &mut atts, o_f32_s, o_out_s, 1,
            ReduceKind::GatedRmsNorm {
                gate_view: z_s.expect("z_s"),
                weight_view: nw_s,
                inv_view: None,
                eps_bits: ep.eps_bits,
                activation: ep.activation,
            },
        );
    } else if o_out_s != o_f32_s {
        ops.push(ScheduleOp::elementwise(vec![o_f32_s], o_out_s, 0));
    }
    push_copy(&mut ops, &views, o_out_s, o_g);

    // State carry update H = exp(g_last) * H + (K * exp(g_last - g))^T @ V_eff
    push_reduce(
        &mut ops, &mut atts, k_s, k_dec_s, 1,
        ReduceKind::ChunkDecay {
            g_view: g_cum_s,
            starts_view: starts_s,
            scale_bits: one_bits,
            mode: ChunkDecayMode::RowToTerminal,
            base2: cfg.base2,
        },
    );
    push_product(&mut ops, &mut atts, k_dec_s, v_eff_s, dh_s, (dk32, dv32, c32), (true, false));
    push_reduce(
        &mut ops, &mut atts, h_s, h_dec_s, 1,
        ReduceKind::ChunkDecay {
            g_view: g_cum_s,
            starts_view: starts_s,
            scale_bits: one_bits,
            mode: ChunkDecayMode::TileTerminal,
            base2: cfg.base2,
        },
    );
    push_binop(&mut ops, &mut atts, h_dec_s, dh_s, h_s, ElementwiseBinOp::Add);
    if use_rings {
        rb.emit_loop_releases(&mut ops, &mut atts);
    }
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    push_copy(&mut ops, &views, h_s, h_g);

    let prog = TiledProgram {
        schedule: KernelSchedule {
            name: name.into(),
            family: KernelFamily::Recurrence,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [gx, gy, 1],
            block: [block_threads, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: block_threads, reg_target: None }],
            views: views.0,
            barriers: rb.barriers,
            rings: rb.rings,
            ops,
            requires_gradient_barrier: false,
        },
        grid_remap: GridRemap::Identity,
        tile_maps,
        op_attachments: atts,
        physical_layout: None,
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Builds a fused, single-kernel batched multi-head / GQA chunked recurrence backward
/// [`TiledProgram`] walking chunks in reverse (`TileIndexSource::LoopReverse(0)`), carrying
/// `dH [Dk, Dv]` in VMEM, recomputing `(T, W, U, V_new)` on-chip from `H_chunks`, and emitting
/// exact `(dQ, dK, dV, dH_0, dg?, dbeta?)` (using `DrainMode::ReduceAdd` on `dQ`/`dK` when
/// `num_v_heads > num_k_heads` GQA).
///
/// GMEM input order: `[Q, K, V, dO, H_chunks, dH_final, g?, beta?, starts?]`.
/// GMEM output order: `[dQ, dK, dV, dH_0, dg?, dbeta?]`.
pub fn build_tiled_batched_chunk_recurrence_bwd(
    name: impl Into<String>,
    cfg: BatchedChunkRecurrenceConfig,
    stage_space: MemorySpace,
    block_threads: u32,
) -> Result<TiledProgram, TiledProgramError> {
    let (c64, dk32, dv32, gqa_group, num_chunks, c32) = cfg.validate()?;
    if cfg.epilogue_norm.is_some() || cfg.prologue_qknorm_rope.is_some() {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "build_tiled_batched_chunk_recurrence_bwd does not yet support fused epilogue_norm or prologue_qknorm_rope backward adjoints (pass None)".into(),
        });
    }
    let (b, hk, hv, t, dk, dv) = (
        cfg.batch, cfg.num_k_heads, cfg.num_v_heads, cfg.seq_len, cfg.key_dim, cfg.value_dim,
    );
    let gx = u32::try_from(b).map_err(|_| TiledProgramError::InvalidGlobalShape { view: 0, detail: "batch > u32".into() })?;
    let gy = u32::try_from(hv).map_err(|_| TiledProgramError::InvalidGlobalShape { view: 0, detail: "heads > u32".into() })?;
    let lpr = TileIndexSource::LoopReverse(0);
    let one_bits = 1.0f32.to_bits();
    let neg_one_bits = (-1.0f32).to_bits();

    let mut views = TileViews::default();
    let mut tile_maps = Vec::new();

    // GMEM inputs
    let q_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lpr, false);
    let k_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lpr, false);
    let v_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lpr, false);
    let do_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lpr, false);
    let hc_g = add_4d_chunk_tape_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, num_chunks, dk, dv, lpr, false)?;
    let dhf_g = add_4d_state_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, dk, dv, false);
    let g_g = match cfg.decay {
        DecayAxis::None => None,
        DecayAxis::PerHead => Some(add_3d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, c64, cfg.bthd, lpr, false)),
        DecayAxis::PerKeyDim => Some(add_4d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, dk, c64, cfg.bthd, false, 1, lpr, false)),
    };
    let beta_g = cfg.has_beta.then(|| {
        add_3d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, c64, cfg.bthd, lpr, false)
    });
    let starts_g = cfg.has_starts.then(|| add_2d_starts_view(&mut views, &mut tile_maps, b, t, c64, lpr));

    // GMEM outputs
    let dq_g = add_4d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lpr, true);
    let dk_g = add_4d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lpr, true);
    let dv_g = add_4d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, dv, c64, cfg.bthd, false, 1, lpr, true);
    let dh0_g = add_4d_state_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, dk, dv, true);
    let dg_g = match cfg.decay {
        DecayAxis::None => None,
        DecayAxis::PerHead => Some(add_3d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, c64, cfg.bthd, lpr, true)),
        DecayAxis::PerKeyDim => Some(add_4d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, dk, c64, cfg.bthd, false, 1, lpr, true)),
    };
    let dbeta_g = cfg.has_beta.then(|| {
        add_3d_seq_view(&mut views, &mut tile_maps, ScalarDType::F32, b, hv, t, c64, cfg.bthd, lpr, true)
    });

    // Staged views
    let q_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let k_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let v_s = views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let do_s = views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let hc_s = views.add(cfg.io_dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let g_in_s = match cfg.decay {
        DecayAxis::None => None,
        DecayAxis::PerHead => Some(views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false)),
        DecayAxis::PerKeyDim => Some(views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false)),
    };
    let g_cum_s = if g_in_s.is_some() && !cfg.input_is_cumsum {
        match cfg.decay {
            DecayAxis::PerHead => Some(views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false)),
            DecayAxis::PerKeyDim => Some(views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false)),
            DecayAxis::None => None,
        }
    } else {
        g_in_s
    };
    let beta_s = cfg.has_beta.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false));
    let starts_s = cfg.has_starts.then(|| views.add(ScalarDType::I32, vec![c64], &["c"], stage_space, false));

    let dh_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_cast_s = views.add(cfg.io_dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_carry_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_qdo_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_out_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);

    let wy = if cfg.delta_rule {
        Some((
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // k_beta_s
            views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false), // v_beta_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // a_raw_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // a_dec_s
            views.add(cfg.io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false), // t_inv_s
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // k_g_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // w_f32_s
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // w_s
            views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false), // u_f32_s
            views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false), // u_s
            views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false), // wh_s
            views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false), // v_new_s
            // Backward WY scratch
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dw_pos_s = dV_new @ H_c^T
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // dw_cast_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dkg_s = T^T @ dW
            views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false), // dkg_cast_s
            views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false), // dvb_s = T^T @ dV_new
            views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false), // dvb_cast_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // da1_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // da2_s
            views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false), // da_sum_s
            views.add(cfg.io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false), // da_dec_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dkb_a_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dk_a_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dkg_dec_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dkb_tot_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dk_beta_scaled_s
            views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false), // dk_wy_s
            views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false), // dh_wy_s = W^T @ dV_new
        ))
    } else {
        None
    };
    let ssd_v_scaled_s = (!cfg.delta_rule && cfg.has_beta)
        .then(|| views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false));

    let q_dec_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let k_dec_s = views.add(cfg.io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let s_raw_s = (cfg.decay != DecayAxis::PerKeyDim)
        .then(|| views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false));
    let s_dec_s = views.add(cfg.io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false);
    let dv_intra_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dv_inter_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dv_new_f32_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dv_new_cast_s = views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dv_out_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);

    let dm_raw_s = views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false);
    let ds_dec_s = (cfg.decay != DecayAxis::PerKeyDim)
        .then(|| views.add(cfg.io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false));
    let dq_raw_inter_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dq_inter_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dq_intra_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dq_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);

    let dk_raw_inter_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_inter_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_intra_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_base_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_final_s = if cfg.delta_rule {
        views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false)
    } else {
        dk_base_s
    };

    let dg_shape = match cfg.decay {
        DecayAxis::None => None,
        DecayAxis::PerHead => Some((vec![c64], &["c"][..], false)),
        DecayAxis::PerKeyDim => Some((vec![c64, dk], &["c", "dk"][..], true)),
    };
    let dg_cum_s = dg_shape.as_ref().map(|(sh, nm, _)| views.add(ScalarDType::F32, sh.clone(), nm, stage_space, false));
    let dg_term_s = dg_shape.as_ref().map(|(sh, nm, _)| views.add(ScalarDType::F32, sh.clone(), nm, stage_space, false));
    let dg_out_s = if let Some((sh, nm, _)) = &dg_shape {
        if !cfg.input_is_cumsum || cfg.base2 {
            Some(views.add(ScalarDType::F32, sh.clone(), nm, stage_space, false))
        } else {
            dg_term_s
        }
    } else {
        None
    };
    let h_dec_s = (cfg.decay != DecayAxis::None)
        .then(|| views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false));
    let dbeta_s = cfg.has_beta.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false));

    let use_rings = cfg.ring_stages >= 2
        && num_chunks >= 2
        && t.is_multiple_of(c64)
        && stage_space == MemorySpace::Vmem;
    let mut rb = StagedRingBuilder::new();
    if use_rings {
        rb.add_ring(&views, q_g, q_s, cfg.ring_stages);
        rb.add_ring(&views, k_g, k_s, cfg.ring_stages);
        rb.add_ring(&views, v_g, v_s, cfg.ring_stages);
        rb.add_ring(&views, do_g, do_s, cfg.ring_stages);
        rb.add_ring(&views, hc_g, hc_s, cfg.ring_stages);
        if let (Some(gg), Some(gs)) = (g_g, g_in_s) {
            rb.add_ring(&views, gg, gs, cfg.ring_stages);
        }
        if let (Some(bg), Some(bs)) = (beta_g, beta_s) {
            rb.add_ring(&views, bg, bs, cfg.ring_stages);
        }
        if let (Some(sg), Some(ss)) = (starts_g, starts_s) {
            rb.add_ring(&views, sg, ss, cfg.ring_stages);
        }
    }

    let mut ops = Vec::new();
    let mut atts = BTreeMap::new();
    rb.emit_inits(&mut ops);
    push_copy(&mut ops, &views, dhf_g, dh_s);

    ops.push(ScheduleOp::LoopStart { trip_count_hint: num_chunks, role: 0 });
    if use_rings {
        rb.emit_loop_loads(&mut ops, &mut atts);
    } else {
        push_copy(&mut ops, &views, q_g, q_s);
        push_copy(&mut ops, &views, k_g, k_s);
        push_copy(&mut ops, &views, v_g, v_s);
        push_copy(&mut ops, &views, do_g, do_s);
        push_copy(&mut ops, &views, hc_g, hc_s);
        if let (Some(gg), Some(gs)) = (g_g, g_in_s) {
            push_copy(&mut ops, &views, gg, gs);
        }
        if let (Some(bg), Some(bs)) = (beta_g, beta_s) {
            push_copy(&mut ops, &views, bg, bs);
        }
        if let (Some(sg), Some(ss)) = (starts_g, starts_s) {
            push_copy(&mut ops, &views, sg, ss);
        }
    }

    if let (Some(gin), Some(gcum)) = (g_in_s, g_cum_s)
        && gin != gcum
    {
        push_reduce(
            &mut ops, &mut atts, gin, gcum, 0,
            ReduceKind::ChunkCumsum { starts_view: starts_s, base2: cfg.base2, reverse: false },
        );
    }
    ops.push(ScheduleOp::elementwise(vec![dh_s], dh_cast_s, 0));

    // Recompute V_eff (and WY T, W, U when delta_rule) in VMEM
    let v_eff_s = if let Some((
        k_beta_s, v_beta_s, a_raw_s, a_dec_s, t_inv_s, k_g_s, w_f32_s, w_s, u_f32_s, u_s, wh_s, v_new_s,
        ..,
    )) = wy
    {
        push_reduce(
            &mut ops, &mut atts, k_s, k_beta_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        push_reduce(
            &mut ops, &mut atts, v_s, v_beta_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        if cfg.decay == DecayAxis::PerKeyDim {
            push_reduce(
                &mut ops, &mut atts, k_beta_s, a_dec_s, 1,
                ReduceKind::PerKeyIntraScores {
                    k_view: k_s,
                    g_view: g_cum_s.expect("PerKeyDim g"),
                    beta_view: None,
                    starts_view: starts_s,
                    scale_bits: one_bits,
                    strict: true,
                    base2: cfg.base2,
                },
            );
        } else {
            push_product(&mut ops, &mut atts, k_beta_s, k_s, a_raw_s, (c32, c32, dk32), (false, true));
            push_reduce(
                &mut ops, &mut atts, a_raw_s, a_dec_s, 1,
                ReduceKind::ChunkDecay {
                    g_view: g_cum_s,
                    starts_view: starts_s,
                    scale_bits: one_bits,
                    mode: ChunkDecayMode::StrictCausalIntra,
                    base2: cfg.base2,
                },
            );
        }
        push_reduce(&mut ops, &mut atts, a_dec_s, t_inv_s, 1, ReduceKind::UnitLowerTriSolve);
        push_reduce(
            &mut ops, &mut atts, k_beta_s, k_g_s, 1,
            ReduceKind::ChunkDecay {
                g_view: g_cum_s,
                starts_view: starts_s,
                scale_bits: one_bits,
                mode: ChunkDecayMode::RowForward,
                base2: cfg.base2,
            },
        );
        push_product(&mut ops, &mut atts, t_inv_s, k_g_s, w_f32_s, (c32, dk32, c32), (false, false));
        ops.push(ScheduleOp::elementwise(vec![w_f32_s], w_s, 0));
        push_product(&mut ops, &mut atts, t_inv_s, v_beta_s, u_f32_s, (c32, dv32, c32), (false, false));
        ops.push(ScheduleOp::elementwise(vec![u_f32_s], u_s, 0));
        push_product(&mut ops, &mut atts, w_s, hc_s, wh_s, (c32, dv32, dk32), (false, false));
        push_binop(&mut ops, &mut atts, u_f32_s, wh_s, v_new_s, ElementwiseBinOp::Sub);
        v_new_s
    } else if let Some(vs_scaled) = ssd_v_scaled_s {
        push_reduce(
            &mut ops, &mut atts, v_s, vs_scaled, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        vs_scaled
    } else {
        v_s
    };

    // Recompute S, Q_dec, K_dec
    push_reduce(
        &mut ops, &mut atts, q_s, q_dec_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::RowForward, base2: cfg.base2 },
    );
    push_reduce(
        &mut ops, &mut atts, k_s, k_dec_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: one_bits, mode: ChunkDecayMode::RowToTerminal, base2: cfg.base2 },
    );
    if cfg.decay == DecayAxis::PerKeyDim {
        push_reduce(
            &mut ops, &mut atts, q_s, s_dec_s, 1,
            ReduceKind::PerKeyIntraScores {
                k_view: k_s,
                g_view: g_cum_s.expect("PerKeyDim g"),
                beta_view: None,
                starts_view: starts_s,
                scale_bits: cfg.scale_bits,
                strict: false,
                base2: cfg.base2,
            },
        );
    } else {
        let sraw = s_raw_s.expect("s_raw");
        push_product(&mut ops, &mut atts, q_s, k_s, sraw, (c32, c32, dk32), (false, true));
        push_reduce(
            &mut ops, &mut atts, sraw, s_dec_s, 1,
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::CausalIntra, base2: cfg.base2 },
        );
    }

    // dV_new = S^T @ dO + K_dec @ dH_next
    push_product(&mut ops, &mut atts, s_dec_s, do_s, dv_intra_s, (c32, dv32, c32), (true, false));
    push_product(&mut ops, &mut atts, k_dec_s, dh_cast_s, dv_inter_s, (c32, dv32, dk32), (false, false));
    push_binop(&mut ops, &mut atts, dv_intra_s, dv_inter_s, dv_new_f32_s, ElementwiseBinOp::Add);
    ops.push(ScheduleOp::elementwise(vec![dv_new_f32_s], dv_new_cast_s, 0));

    // dQ & dK (inter + intra)
    push_product(&mut ops, &mut atts, do_s, hc_s, dq_raw_inter_s, (c32, dk32, dv32), (false, true));
    push_reduce(
        &mut ops, &mut atts, dq_raw_inter_s, dq_inter_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::RowForward, base2: cfg.base2 },
    );
    push_product(&mut ops, &mut atts, do_s, v_eff_s, dm_raw_s, (c32, c32, dv32), (false, true));
    if cfg.decay == DecayAxis::PerKeyDim {
        push_reduce(
            &mut ops, &mut atts, dm_raw_s, dq_intra_s, 1,
            ReduceKind::PerKeyIntraGrad {
                q_view: q_s,
                k_view: k_s,
                g_view: g_cum_s.expect("PerKeyDim g"),
                beta_view: None,
                starts_view: starts_s,
                dk_view: dk_intra_s,
                scale_bits: cfg.scale_bits,
                strict: false,
                base2: cfg.base2,
            },
        );
    } else {
        let dsd = ds_dec_s.expect("ds_dec");
        push_reduce(
            &mut ops, &mut atts, dm_raw_s, dsd, 1,
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::CausalIntra, base2: cfg.base2 },
        );
        push_product(&mut ops, &mut atts, dsd, k_s, dq_intra_s, (c32, dk32, c32), (false, false));
        push_product(&mut ops, &mut atts, dsd, q_s, dk_intra_s, (c32, dk32, c32), (true, false));
    }
    push_binop(&mut ops, &mut atts, dq_inter_s, dq_intra_s, dq_s, ElementwiseBinOp::Add);
    if gqa_group > 1 {
        atts.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReduceAdd));
    }
    push_copy(&mut ops, &views, dq_s, dq_g);

    push_product(&mut ops, &mut atts, v_eff_s, dh_cast_s, dk_raw_inter_s, (c32, dk32, dv32), (false, true));
    push_reduce(
        &mut ops, &mut atts, dk_raw_inter_s, dk_inter_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: one_bits, mode: ChunkDecayMode::RowToTerminal, base2: cfg.base2 },
    );
    push_binop(&mut ops, &mut atts, dk_inter_s, dk_intra_s, dk_base_s, ElementwiseBinOp::Add);

    // Base decay gradient from Q_inter, S (Q_intra/K_intra), K_inter
    let per_col = cfg.decay == DecayAxis::PerKeyDim;
    if let Some(dgc) = dg_cum_s {
        push_reduce(&mut ops, &mut atts, dq_s, dgc, 1, ReduceKind::RowDotSum { rhs_view: q_s, scale_bits: one_bits, add_to_dst: false, per_col });
        push_reduce(&mut ops, &mut atts, dk_base_s, dgc, 1, ReduceKind::RowDotSum { rhs_view: k_s, scale_bits: neg_one_bits, add_to_dst: true, per_col });
    }

    // Carry dH_from_out = exp(g_last) * dH_next + Q_dec^T @ dO
    push_reduce(
        &mut ops, &mut atts, dh_s, dh_carry_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: one_bits, mode: ChunkDecayMode::TileTerminal, base2: cfg.base2 },
    );
    push_product(&mut ops, &mut atts, q_dec_s, do_s, dh_qdo_s, (dk32, dv32, c32), (true, false));
    push_binop(&mut ops, &mut atts, dh_carry_s, dh_qdo_s, dh_out_s, ElementwiseBinOp::Add);

    if let (Some(hds), Some(dgc), Some(dgt)) = (h_dec_s, dg_cum_s, dg_term_s) {
        push_reduce(
            &mut ops, &mut atts, hc_s, hds, 1,
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: one_bits, mode: ChunkDecayMode::TileTerminal, base2: cfg.base2 },
        );
        push_reduce(
            &mut ops, &mut atts, dgc, dgt, 0,
            ReduceKind::TerminalGradAccum { k_view: k_s, dk_inter_view: dk_inter_s, h_dec_view: hds, dh_next_view: dh_s, starts_view: starts_s },
        );
    }

    // Delta-rule WY backward OR SSD beta backward
    if let Some((
        k_beta_s, _v_beta_s, _a_raw_s, _a_dec_s, t_inv_s, k_g_s, _w_f32_s, w_s, _u_f32_s, u_s, _wh_s, _v_new_s,
        dw_pos_s, dw_cast_s, dkg_s, dkg_cast_s, dvb_s, dvb_cast_s, da1_s, da2_s, da_sum_s, da_dec_s,
        dkb_a_s, dk_a_s, dkg_dec_s, dkb_tot_s, dk_beta_scaled_s, dk_wy_s, dh_wy_s,
    )) = wy
    {
        // dW = -(dV_new @ H_c^T); track dw_pos = +dV_new @ H_c^T, then dK_g = -(T^T @ dw_pos)
        // and dA = -(dK_g @ W^T + dV_beta @ U^T) = +((T^T @ dw_pos) @ W^T) - dV_beta @ U^T.
        push_product(&mut ops, &mut atts, dv_new_cast_s, hc_s, dw_pos_s, (c32, dk32, dv32), (false, true));
        ops.push(ScheduleOp::elementwise(vec![dw_pos_s], dw_cast_s, 0));
        push_product(&mut ops, &mut atts, t_inv_s, dw_cast_s, dkg_s, (c32, dk32, c32), (true, false));
        ops.push(ScheduleOp::elementwise(vec![dkg_s], dkg_cast_s, 0));
        push_product(&mut ops, &mut atts, t_inv_s, dv_new_cast_s, dvb_s, (c32, dv32, c32), (true, false));
        ops.push(ScheduleOp::elementwise(vec![dvb_s], dvb_cast_s, 0));

        // dA_raw = dkg_pos @ W^T - dvb @ U^T (exact because dkg_actual = -dkg_pos!)
        push_product(&mut ops, &mut atts, dkg_cast_s, w_s, da1_s, (c32, c32, dk32), (false, true));
        push_product(&mut ops, &mut atts, dvb_cast_s, u_s, da2_s, (c32, c32, dv32), (false, true));
        push_binop(&mut ops, &mut atts, da1_s, da2_s, da_sum_s, ElementwiseBinOp::Sub);

        if cfg.decay == DecayAxis::PerKeyDim {
            push_reduce(
                &mut ops, &mut atts, da_sum_s, dkb_a_s, 1,
                ReduceKind::PerKeyIntraGrad {
                    q_view: k_beta_s,
                    k_view: k_s,
                    g_view: g_cum_s.expect("PerKeyDim g"),
                    beta_view: None,
                    starts_view: starts_s,
                    dk_view: dk_a_s,
                    scale_bits: one_bits,
                    strict: true,
                    base2: cfg.base2,
                },
            );
        } else {
            push_reduce(
                &mut ops, &mut atts, da_sum_s, da_dec_s, 1,
                ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: one_bits, mode: ChunkDecayMode::StrictCausalIntra, base2: cfg.base2 },
            );
            push_product(&mut ops, &mut atts, da_dec_s, k_s, dkb_a_s, (c32, dk32, c32), (false, false));
            push_product(&mut ops, &mut atts, da_dec_s, k_beta_s, dk_a_s, (c32, dk32, c32), (true, false));
        }

        // dK_beta = -dkg_pos * exp(g) + dkb_a; dK = dk_base + dk_a + dK_beta * beta
        push_reduce(
            &mut ops, &mut atts, dkg_s, dkg_dec_s, 1,
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, scale_bits: neg_one_bits, mode: ChunkDecayMode::RowForward, base2: cfg.base2 },
        );
        push_binop(&mut ops, &mut atts, dkg_dec_s, dkb_a_s, dkb_tot_s, ElementwiseBinOp::Add);
        push_reduce(
            &mut ops, &mut atts, dkb_tot_s, dk_beta_scaled_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        push_binop(&mut ops, &mut atts, dk_a_s, dk_beta_scaled_s, dk_wy_s, ElementwiseBinOp::Add);
        push_binop(&mut ops, &mut atts, dk_base_s, dk_wy_s, dk_final_s, ElementwiseBinOp::Add);

        // dV = dvb * beta; dbeta = sum_d(dkb_tot * K) + sum_d(dvb * V)
        push_reduce(
            &mut ops, &mut atts, dvb_s, dv_out_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        if let Some(dbs) = dbeta_s {
            push_reduce(&mut ops, &mut atts, dkb_tot_s, dbs, 1, ReduceKind::RowDotSum { rhs_view: k_s, scale_bits: one_bits, add_to_dst: false, per_col: false });
            push_reduce(&mut ops, &mut atts, dvb_s, dbs, 1, ReduceKind::RowDotSum { rhs_view: v_s, scale_bits: one_bits, add_to_dst: true, per_col: false });
        }
        // dg from WY: -dkg_pos * K_g + dkb_a * K_beta - dk_a * K
        if let Some(dgt) = dg_term_s {
            push_reduce(&mut ops, &mut atts, dkg_s, dgt, 1, ReduceKind::RowDotSum { rhs_view: k_g_s, scale_bits: neg_one_bits, add_to_dst: true, per_col });
            push_reduce(&mut ops, &mut atts, dkb_a_s, dgt, 1, ReduceKind::RowDotSum { rhs_view: k_beta_s, scale_bits: one_bits, add_to_dst: true, per_col });
            push_reduce(&mut ops, &mut atts, dk_a_s, dgt, 1, ReduceKind::RowDotSum { rhs_view: k_s, scale_bits: neg_one_bits, add_to_dst: true, per_col });
        }
        // dH_in = dH_out - W^T @ dV_new
        push_product(&mut ops, &mut atts, w_s, dv_new_cast_s, dh_wy_s, (dk32, dv32, c32), (true, false));
        push_binop(&mut ops, &mut atts, dh_out_s, dh_wy_s, dh_s, ElementwiseBinOp::Sub);
    } else {
        if let Some(dbs) = dbeta_s {
            push_reduce(
                &mut ops, &mut atts, dv_new_f32_s, dv_out_s, 1,
                ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
            );
            push_reduce(&mut ops, &mut atts, dv_new_f32_s, dbs, 1, ReduceKind::RowDotSum { rhs_view: v_s, scale_bits: one_bits, add_to_dst: false, per_col: false });
        } else {
            ops.push(ScheduleOp::elementwise(vec![dv_new_f32_s], dv_out_s, 0));
        }
        ops.push(ScheduleOp::elementwise(vec![dh_out_s], dh_s, 0));
    }

    if gqa_group > 1 {
        atts.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReduceAdd));
    }
    push_copy(&mut ops, &views, dk_final_s, dk_g);
    push_copy(&mut ops, &views, dv_out_s, dv_g);
    if let (Some(dgt), Some(dgo), Some(dgg)) = (dg_term_s, dg_out_s, dg_g) {
        if !cfg.input_is_cumsum {
            // `dgt` is already dL/d(g_cum_nat). For raw natural-log decay `g_raw`, forward
            // `exp2(cumsum(g_raw) * log2(e)) == exp(cumsum(g_raw))`, so the backward adjoint is an
            // UNSCALED reverse suffix sum (`base2: false`; `ln(2) * log2(e) == 1`).
            push_reduce(
                &mut ops, &mut atts, dgt, dgo, 0,
                ReduceKind::ChunkCumsum { starts_view: starts_s, base2: false, reverse: true },
            );
        } else if cfg.base2 {
            // Caller passed already-cumulative base-2 `g_cum_b2`, where forward uses `2^(g_cum_b2)`:
            // `d(2^u)/du = ln(2) * 2^u`, so scale `dL/d(g_cum_nat)` by `LN_2` once.
            let axis = usize::from(per_col);
            push_reduce(
                &mut ops, &mut atts, dgt, dgo, axis,
                ReduceKind::ChunkDecay {
                    g_view: None,
                    starts_view: None,
                    scale_bits: std::f32::consts::LN_2.to_bits(),
                    mode: ChunkDecayMode::RowScale,
                    base2: false,
                },
            );
        }
        push_copy(&mut ops, &views, dgo, dgg);
    }
    if let (Some(dbs), Some(dbg)) = (dbeta_s, dbeta_g) {
        push_copy(&mut ops, &views, dbs, dbg);
    }
    if use_rings {
        rb.emit_loop_releases(&mut ops, &mut atts);
    }
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    push_copy(&mut ops, &views, dh_s, dh0_g);

    let prog = TiledProgram {
        schedule: KernelSchedule {
            name: name.into(),
            family: KernelFamily::Recurrence,
            variant: LaunchVariant::Backward,
            precision: PrecisionMode::FastDefault,
            grid: [gx, gy, 1],
            block: [block_threads, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads: block_threads, reg_target: None }],
            views: views.0,
            barriers: rb.barriers,
            rings: rb.rings,
            ops,
            requires_gradient_barrier: false,
        },
        grid_remap: GridRemap::Identity,
        tile_maps,
        op_attachments: atts,
        physical_layout: None,
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Configuration for dynamic ragged grouped MoE GEMM (`GMM` & `TGMM`) with per-expert
/// `group_sizes [E]` (`I32`) offsets and optional fused canonical `Hook` epilogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaggedGroupedGemmConfig {
    pub num_experts: u32,
    pub total_tokens: u64,
    pub k: u64,
    pub n: u64,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub io_dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    /// `false` = `GMM` (`C[M, N] = A[M, K] @ B[E, K, N]`); `true` = `TGMM` (`dB[E, K, N] = A[M, K]^T @ dY[M, N]`).
    pub is_tgmm: bool,
    /// For `GMM`, `B` has layout `[E, N, K]` instead of `[E, K, N]`; for `TGMM`, `dB` has layout `[E, N, K]`.
    pub transpose_b: bool,
    pub epilogue_hook: Option<String>,
    pub hook_sides: Vec<(ScalarDType, Vec<u64>)>,
}

/// Builds a dynamic ragged grouped MoE GEMM (`GMM` / `TGMM`) [`TiledProgram`] lowering natively
/// to Mosaic TPU MLIR (`moe_emit.rs`) with `<smem>` `group_sizes` prefix offsets, zero-expert
/// skip, binary-decomposed exact tail DMA, 2-stage VMEM double buffering, and optional fused Hook.
///
/// GMEM input order: `[A, B_or_dY, group_sizes, hook_sides...]`.
/// GMEM output order: `[C_or_dB]`.
pub fn build_tiled_ragged_grouped_gemm_program(
    name: impl Into<String>,
    cfg: RaggedGroupedGemmConfig,
    block_threads: u32,
) -> Result<TiledProgram, TiledProgramError> {
    let invalid = |detail: String| TiledProgramError::InvalidGlobalShape { view: 0, detail };
    if cfg.num_experts == 0
        || cfg.total_tokens == 0
        || cfg.k == 0
        || cfg.n == 0
        || cfg.tile_m == 0
        || cfg.tile_n == 0
        || cfg.tile_k == 0
        || block_threads == 0
    {
        return Err(invalid(
            "RaggedGroupedGemm requires positive experts, tokens, k, n, tiles, and block_threads".into(),
        ));
    }
    let e64 = u64::from(cfg.num_experts);
    let mut views = TileViews::default();
    let a_g = views.add(cfg.io_dtype, vec![cfg.total_tokens, cfg.k], &["m", "k"], MemorySpace::Gmem, false);
    let b_g = if cfg.is_tgmm {
        views.add(cfg.io_dtype, vec![cfg.total_tokens, cfg.n], &["m", "n"], MemorySpace::Gmem, false)
    } else if cfg.transpose_b {
        views.add(cfg.io_dtype, vec![e64, cfg.n, cfg.k], &["e", "n", "k"], MemorySpace::Gmem, false)
    } else {
        views.add(cfg.io_dtype, vec![e64, cfg.k, cfg.n], &["e", "k", "n"], MemorySpace::Gmem, false)
    };
    let gs_g = views.add(ScalarDType::I32, vec![e64], &["e"], MemorySpace::Gmem, false);
    let mut inputs = vec![a_g, b_g, gs_g];
    for (dt, sh) in &cfg.hook_sides {
        let names = vec!["d"; sh.len()];
        inputs.push(views.add(*dt, sh.clone(), &names, MemorySpace::Gmem, false));
    }
    let (tm64, tn64, tk64) = (u64::from(cfg.tile_m), u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let _ = tm64;
    let grid = if cfg.is_tgmm {
        let gk = u32::try_from(cfg.k.div_ceil(tk64))
            .map_err(|_| invalid("K grid overflows u32".into()))?;
        let gn = u32::try_from(cfg.n.div_ceil(tn64))
            .map_err(|_| invalid("N grid overflows u32".into()))?;
        [cfg.num_experts, gk, gn]
    } else {
        let gn = u32::try_from(cfg.n.div_ceil(tn64))
            .map_err(|_| invalid("N grid overflows u32".into()))?;
        [gn, 1, 1]
    };
    let mut tile_maps = Vec::with_capacity(1);
    let out_g = if cfg.is_tgmm {
        let (tile_sh, global_sh, nm) = if cfg.transpose_b {
            (vec![1, tn64, tk64], vec![e64, cfg.n, cfg.k], ["e", "n", "k"])
        } else {
            (vec![1, tk64, tn64], vec![e64, cfg.k, cfg.n], ["e", "k", "n"])
        };
        let id = views.add(cfg.out_dtype, tile_sh, &nm, MemorySpace::Gmem, true);
        let mut mappings = Vec::new();
        if grid[0] > 1 {
            mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
        }
        if cfg.transpose_b {
            if grid[2] > 1 {
                mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Z), step: tn64 });
            }
            if grid[1] > 1 {
                mappings.push(TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tk64 });
            }
        } else {
            if grid[1] > 1 {
                mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tk64 });
            }
            if grid[2] > 1 {
                mappings.push(TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Z), step: tn64 });
            }
        }
        tile_maps.push(ViewTileMap { view_id: id, global_shape: global_sh, mappings });
        id
    } else {
        let id = views.add(cfg.out_dtype, vec![cfg.total_tokens, tn64], &["m", "n"], MemorySpace::Gmem, true);
        let mut mappings = Vec::new();
        if grid[0] > 1 {
            mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tn64 });
        }
        tile_maps.push(ViewTileMap {
            view_id: id,
            global_shape: vec![cfg.total_tokens, cfg.n],
            mappings,
        });
        id
    };
    let ops = vec![ScheduleOp::elementwise(inputs, out_g, 0)];
    let mut atts = BTreeMap::new();
    atts.insert(
        0,
        TileOpAttachment::RaggedGroupedGemm {
            group_sizes_view: gs_g,
            is_tgmm: cfg.is_tgmm,
            transpose_b: cfg.transpose_b,
            tile_m: cfg.tile_m,
            tile_n: cfg.tile_n,
            tile_k: cfg.tile_k,
            epilogue_hook: cfg.epilogue_hook,
        },
    );
    tiled_program(
        name,
        (KernelFamily::Gemm, if cfg.is_tgmm { LaunchVariant::Backward } else { LaunchVariant::Main }),
        grid,
        block_threads,
        views.0,
        ops,
        GridRemap::Identity,
        tile_maps,
        atts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_chunk_bwd_decay_grad_scaling_and_fused_bwd_guard() {
        let base_cfg = BatchedChunkRecurrenceConfig {
            batch: 1,
            num_k_heads: 1,
            num_v_heads: 1,
            seq_len: 16,
            chunk_size: 16,
            key_dim: 8,
            value_dim: 8,
            io_dtype: ScalarDType::F32,
            out_dtype: ScalarDType::F32,
            decay: DecayAxis::PerHead,
            delta_rule: false,
            bthd: false,
            scale_bits: 1.0f32.to_bits(),
            base2: true,
            input_is_cumsum: false,
            has_beta: false,
            has_initial_state: false,
            emit_chunk_states: false,
            has_starts: false,
            epilogue_norm: None,
            prologue_qknorm_rope: None,
            ring_stages: 1,
        };

        // 1. Raw decay + base2=true: backward reverse cumsum must be UNSCALED (`base2: false`)
        //    so `dL/dg_raw` equals finite-difference truth (never inflated by `LOG2_E = 1.4427x`).
        let raw_b2 = build_tiled_batched_chunk_recurrence_bwd("bwd_raw_b2", base_cfg, MemorySpace::Vmem, 1).unwrap();
        let rev_cs: Vec<_> = raw_b2.op_attachments.values().filter_map(|a| match a {
            TileOpAttachment::Reduce(ReduceKind::ChunkCumsum { base2, reverse: true, .. }) => Some(*base2),
            _ => None,
        }).collect();
        assert_eq!(rev_cs, vec![false], "raw decay backward reverse cumsum must have base2=false (unscaled)");

        // 2. Pre-cumulated base-2 decay (`input_is_cumsum=true, base2=true`): must scale `dg` by `LN_2` once.
        for decay in [DecayAxis::PerHead, DecayAxis::PerKeyDim] {
            let cum_b2 = build_tiled_batched_chunk_recurrence_bwd(
                "bwd_cum_b2",
                BatchedChunkRecurrenceConfig { decay, input_is_cumsum: true, base2: true, ..base_cfg },
                MemorySpace::Vmem,
                1,
            ).unwrap();
            assert!(
                cum_b2.op_attachments.values().any(|a| matches!(
                    a,
                    TileOpAttachment::Reduce(ReduceKind::ChunkDecay {
                        g_view: None,
                        starts_view: None,
                        scale_bits,
                        mode: ChunkDecayMode::RowScale,
                        base2: false,
                    }) if *scale_bits == std::f32::consts::LN_2.to_bits()
                )),
                "pre-cumulated base2=true backward ({decay:?}) must scale dg by LN_2"
            );
        }

        // 3. Finite-difference f64 reference check proving exact chain-rule factors:
        //    - raw `g_raw` with forward `exp2(cumsum(g_raw) * LOG2_E)` -> unscaled reverse cumsum (`1.0`);
        //    - pre-cumulated `g_b2` with forward `exp2(g_b2)` -> `LN_2 * dL/d(g_cum_nat)`.
        let q = [0.4f64, -0.3, 0.7, 0.2];
        let k = [0.5f64, 0.6, -0.2, 0.8];
        let v = [1.0f64, -0.5, 0.3, 0.9];
        let d_out = [0.2f64, -0.4, 0.6, 0.5];
        let g_raw = [-0.2f64, -0.3, -0.1, -0.25];
        let loss_raw = |gr: &[f64; 4]| -> f64 {
            let mut gc = [0.0f64; 4];
            let mut s = 0.0;
            for i in 0..4 {
                s += gr[i];
                gc[i] = s * std::f64::consts::LOG2_E;
            }
            let mut tot = 0.0;
            for i in 0..4 {
                for j in 0..=i {
                    tot += d_out[i] * q[i] * k[j] * v[j] * (gc[i] - gc[j]).exp2();
                }
            }
            tot
        };
        let mut dgc_nat = [0.0f64; 4];
        let mut g_nat = [0.0f64; 4];
        let mut s = 0.0;
        for i in 0..4 {
            s += g_raw[i];
            g_nat[i] = s;
        }
        for i in 0..4 {
            for j in 0..=i {
                let term = d_out[i] * q[i] * k[j] * v[j] * (g_nat[i] - g_nat[j]).exp();
                dgc_nat[i] += term;
                dgc_nat[j] -= term;
            }
        }
        let eps = 1e-6;
        for i in 0..4 {
            let mut gp = g_raw;
            let mut gm = g_raw;
            gp[i] += eps;
            gm[i] -= eps;
            let fd = (loss_raw(&gp) - loss_raw(&gm)) / (2.0 * eps);
            let rev_unscaled: f64 = dgc_nat[i..].iter().sum();
            assert!((rev_unscaled - fd).abs() < 1e-9, "raw decay grad[{i}]: got {rev_unscaled} vs fd {fd}");
        }
        let g_b2 = [g_nat[0] * std::f64::consts::LOG2_E, g_nat[1] * std::f64::consts::LOG2_E, g_nat[2] * std::f64::consts::LOG2_E, g_nat[3] * std::f64::consts::LOG2_E];
        let loss_b2 = |gb: &[f64; 4]| -> f64 {
            let mut tot = 0.0;
            for i in 0..4 {
                for j in 0..=i {
                    tot += d_out[i] * q[i] * k[j] * v[j] * (gb[i] - gb[j]).exp2();
                }
            }
            tot
        };
        for i in 0..4 {
            let mut gp = g_b2;
            let mut gm = g_b2;
            gp[i] += eps;
            gm[i] -= eps;
            let fd = (loss_b2(&gp) - loss_b2(&gm)) / (2.0 * eps);
            let analytic = dgc_nat[i] * std::f64::consts::LN_2;
            assert!((analytic - fd).abs() < 1e-9, "pre-cumulated base2 grad[{i}]: got {analytic} vs fd {fd}");
        }

        // 4. Fused prologue/epilogue backward options must be explicitly rejected (never silently dropped).
        let bad_ep = BatchedChunkRecurrenceConfig {
            epilogue_norm: Some(GatedRmsNormConfig { eps_bits: 1e-6f32.to_bits(), activation: GateActivation::Silu, has_weight: true }),
            ..base_cfg
        };
        assert!(build_tiled_batched_chunk_recurrence_bwd("bad_ep", bad_ep, MemorySpace::Vmem, 1).is_err());
        let bad_pr = BatchedChunkRecurrenceConfig {
            prologue_qknorm_rope: Some(QkNormRopeConfig { eps_bits: 1e-6f32.to_bits(), l2_norm: true, has_rope: true }),
            ..base_cfg
        };
        assert!(build_tiled_batched_chunk_recurrence_bwd("bad_pr", bad_pr, MemorySpace::Vmem, 1).is_err());
    }
}
