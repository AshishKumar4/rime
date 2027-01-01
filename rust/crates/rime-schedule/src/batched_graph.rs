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
    ViewTileMap, push_copy, tiled_program, validate_tiled_program,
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
        if self.ring_stages > 2 {
            return Err(invalid(format!(
                "batched chunk recurrence supports ring_stages in 0..=2, got {}",
                self.ring_stages
            )));
        }
        let grid_b = u32::try_from(self.batch).map_err(|_| invalid("batch overflows u32".into()))?;
        let _ = grid_b;
        Ok((c64, dk32, dv32, gqa_group, num_chunks, self.chunk_size))
    }
}

type RecurrenceRingSetup = (bool, Option<(BufferId, usize)>, StagedRingBuilder);

fn resolve_recurrence_rings_and_bounds(
    cfg: &BatchedChunkRecurrenceConfig,
    num_chunks: u64,
    c64: u64,
    stage_space: MemorySpace,
    q_g: BufferId,
) -> Result<RecurrenceRingSetup, TiledProgramError> {
    let use_rings = if cfg.ring_stages <= 1 {
        false
    } else if stage_space != MemorySpace::Vmem || num_chunks < 2 || !cfg.seq_len.is_multiple_of(c64) {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: format!(
                "pinned ring_stages={} requires Vmem staging, >=2 chunks, and seq_len ({}) divisible by chunk_size ({c64})",
                cfg.ring_stages, cfg.seq_len
            ),
        });
    } else {
        true
    };
    let seq_bounds_from = (!cfg.seq_len.is_multiple_of(c64)).then_some((q_g, if cfg.bthd { 1 } else { 2 }));
    Ok((use_rings, seq_bounds_from, StagedRingBuilder::new()))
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

/// Shared staged `(g_in_s, g_cum_s, beta_s, starts_s)` views for chunked recurrence fwd & bwd.
fn alloc_decay_staged_views(
    views: &mut TileViews,
    cfg: &BatchedChunkRecurrenceConfig,
    c64: u64,
    dk: u64,
    stage_space: MemorySpace,
) -> (Option<BufferId>, Option<BufferId>, Option<BufferId>, Option<BufferId>) {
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
    (g_in_s, g_cum_s, beta_s, starts_s)
}

struct WyForwardViews {
    k_beta: BufferId,
    v_beta: BufferId,
    a_raw: BufferId,
    a_dec: BufferId,
    t_inv: BufferId,
    k_g: BufferId,
    w_f32: BufferId,
    w: BufferId,
    u_f32: BufferId,
    u_cast: Option<BufferId>,
    wh: BufferId,
    v_new: BufferId,
}

fn alloc_wy_forward_views(
    views: &mut TileViews,
    io_dtype: ScalarDType,
    c64: u64,
    dk: u64,
    dv: u64,
    stage_space: MemorySpace,
    need_u_cast: bool,
) -> WyForwardViews {
    WyForwardViews {
        k_beta: views.add(io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false),
        v_beta: views.add(io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false),
        a_raw: views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false),
        a_dec: views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false),
        t_inv: views.add(io_dtype, vec![c64, c64], &["c", "c2"], stage_space, false),
        k_g: views.add(io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false),
        w_f32: views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false),
        w: views.add(io_dtype, vec![c64, dk], &["c", "dk"], stage_space, false),
        u_f32: views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false),
        u_cast: need_u_cast.then(|| views.add(io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false)),
        wh: views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false),
        v_new: views.add(io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false),
    }
}

/// Emits shared forward WY transform (`T = (I + strict_tril(A))^{-1}`, `W`, `U`, `V_new = U - W @ H_c`)
/// or SSD `beta` value scaling, returning `v_eff_s`. Shared by both forward and backward recompute
/// so the two paths share one exact mathematical definition.
#[allow(clippy::too_many_arguments)]
fn emit_wy_or_ssd_v_eff(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    cfg: &BatchedChunkRecurrenceConfig,
    (c32, dk32, dv32): (u32, u32, u32),
    (k_s, v_s, h_state_s): (BufferId, BufferId, BufferId),
    (g_cum_s, beta_s, starts_s): (Option<BufferId>, Option<BufferId>, Option<BufferId>),
    seq_bounds_from: Option<(BufferId, usize)>,
    wy_fwd: Option<&WyForwardViews>,
    ssd_v_scaled_s: Option<BufferId>,
) -> BufferId {
    let one_bits = 1.0f32.to_bits();
    if let Some(wf) = wy_fwd {
        push_reduce(
            ops, atts, k_s, wf.k_beta, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        push_reduce(
            ops, atts, v_s, wf.v_beta, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        if cfg.decay == DecayAxis::PerKeyDim {
            push_reduce(
                ops, atts, wf.k_beta, wf.a_dec, 1,
                ReduceKind::PerKeyIntraScores {
                    k_view: k_s,
                    g_view: g_cum_s.expect("PerKeyDim g"),
                    beta_view: None,
                    starts_view: starts_s,
                    seq_bounds_from,
                    scale_bits: one_bits,
                    strict: true,
                    base2: cfg.base2,
                },
            );
        } else {
            push_product(ops, atts, wf.k_beta, k_s, wf.a_raw, (c32, c32, dk32), (false, true));
            push_reduce(
                ops, atts, wf.a_raw, wf.a_dec, 1,
                ReduceKind::ChunkDecay {
                    g_view: g_cum_s,
                    starts_view: starts_s,
                    seq_bounds_from,
                    scale_bits: one_bits,
                    mode: ChunkDecayMode::StrictCausalIntra,
                    base2: cfg.base2,
                },
            );
        }
        push_reduce(ops, atts, wf.a_dec, wf.t_inv, 1, ReduceKind::UnitLowerTriSolve);
        push_reduce(
            ops, atts, wf.k_beta, wf.k_g, 1,
            ReduceKind::ChunkDecay {
                g_view: g_cum_s,
                starts_view: starts_s,
                seq_bounds_from,
                scale_bits: one_bits,
                mode: ChunkDecayMode::RowForward,
                base2: cfg.base2,
            },
        );
        push_product(ops, atts, wf.t_inv, wf.k_g, wf.w_f32, (c32, dk32, c32), (false, false));
        ops.push(ScheduleOp::elementwise(vec![wf.w_f32], wf.w, 0));
        push_product(ops, atts, wf.t_inv, wf.v_beta, wf.u_f32, (c32, dv32, c32), (false, false));
        if let Some(uc) = wf.u_cast {
            ops.push(ScheduleOp::elementwise(vec![wf.u_f32], uc, 0));
        }
        push_product(ops, atts, wf.w, h_state_s, wf.wh, (c32, dv32, dk32), (false, false));
        push_binop(ops, atts, wf.u_f32, wf.wh, wf.v_new, ElementwiseBinOp::Sub);
        wf.v_new
    } else if let Some(vs_scaled) = ssd_v_scaled_s {
        push_reduce(
            ops, atts, v_s, vs_scaled, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        vs_scaled
    } else {
        v_s
    }
}

/// Emits shared intra-chunk decayed attention score matrix `S [C, C]` (`PerKeyDim` or `PerHead`/`None`).
#[allow(clippy::too_many_arguments)]
fn emit_intra_scores(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    cfg: &BatchedChunkRecurrenceConfig,
    (c32, dk32): (u32, u32),
    (q_s, k_s, s_raw_s, s_dec_s): (BufferId, BufferId, Option<BufferId>, BufferId),
    (g_cum_s, starts_s): (Option<BufferId>, Option<BufferId>),
    seq_bounds_from: Option<(BufferId, usize)>,
) {
    if cfg.decay == DecayAxis::PerKeyDim {
        push_reduce(
            ops, atts, q_s, s_dec_s, 1,
            ReduceKind::PerKeyIntraScores {
                k_view: k_s,
                g_view: g_cum_s.expect("PerKeyDim g"),
                beta_view: None,
                starts_view: starts_s,
                seq_bounds_from,
                scale_bits: cfg.scale_bits,
                strict: false,
                base2: cfg.base2,
            },
        );
    } else {
        let sraw = s_raw_s.expect("PerHead/None s_raw");
        push_product(ops, atts, q_s, k_s, sraw, (c32, c32, dk32), (false, true));
        push_reduce(
            ops, atts, sraw, s_dec_s, 1,
            ReduceKind::ChunkDecay {
                g_view: g_cum_s,
                starts_view: starts_s,
                seq_bounds_from,
                scale_bits: cfg.scale_bits,
                mode: ChunkDecayMode::CausalIntra,
                base2: cfg.base2,
            },
        );
    }
}

/// Finalizes and validates a batched chunked recurrence [`TiledProgram`].
#[allow(clippy::too_many_arguments)]
fn finish_recurrence_program(
    name: impl Into<String>,
    variant: LaunchVariant,
    grid: [u32; 3],
    block_threads: u32,
    views: TileViews,
    rb: StagedRingBuilder,
    ops: Vec<ScheduleOp>,
    tile_maps: Vec<ViewTileMap>,
    atts: BTreeMap<usize, TileOpAttachment>,
) -> Result<TiledProgram, TiledProgramError> {
    let prog = TiledProgram {
        schedule: KernelSchedule {
            name: name.into(),
            family: KernelFamily::Recurrence,
            variant,
            precision: PrecisionMode::FastDefault,
            grid,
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
        shared_backing: BTreeMap::new(),
        physical_layout: None,
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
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
    let (g_in_s, g_cum_s, beta_s, starts_s) =
        alloc_decay_staged_views(&mut views, &cfg, c64, dk, stage_space);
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
    let wy = cfg.delta_rule.then(|| alloc_wy_forward_views(&mut views, cfg.io_dtype, c64, dk, dv, stage_space, false));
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

    let (use_rings, seq_bounds_from, mut rb) =
        resolve_recurrence_rings_and_bounds(&cfg, num_chunks, c64, stage_space, q_g)?;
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
        // Keep rank-2 `[B, T]` `starts` on non-ring path when `B > 1` so TPU sublane-aligned
        // batch slicing applies cleanly without ring-slice rank mismatch.
        if b == 1
            && let (Some(sg), Some(ss)) = (starts_g, starts_s)
        {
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
        if b > 1
            && let (Some(sg), Some(ss)) = (starts_g, starts_s)
        {
            push_copy(&mut ops, &views, sg, ss);
        }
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
    let v_eff_s = emit_wy_or_ssd_v_eff(
        &mut ops, &mut atts, &cfg, (c32, dk32, dv32), (k_s, v_s, h_cast_s),
        (g_cum_s, beta_s, starts_s), seq_bounds_from, wy.as_ref(), ssd_v_scaled_s,
    );

    // Output O = (Q * scale * exp(g)) @ H_c + S @ V_eff
    push_reduce(
        &mut ops, &mut atts, q_s, q_dec_s, 1,
        ReduceKind::ChunkDecay {
            g_view: g_cum_s,
            starts_view: starts_s,
            seq_bounds_from,
            scale_bits: cfg.scale_bits,
            mode: ChunkDecayMode::RowForward,
            base2: cfg.base2,
        },
    );
    push_product(&mut ops, &mut atts, q_dec_s, h_cast_s, o_inter_s, (c32, dv32, dk32), (false, false));
    emit_intra_scores(&mut ops, &mut atts, &cfg, (c32, dk32), (q_s, k_s, s_raw_s, s_dec_s), (g_cum_s, starts_s), seq_bounds_from);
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
            seq_bounds_from,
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
            seq_bounds_from,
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

    finish_recurrence_program(name, LaunchVariant::Main, [gx, gy, 1], block_threads, views, rb, ops, tile_maps, atts)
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

    // GMEM inputs: `dO` matches forward `O`'s `cfg.out_dtype` ABI.
    let q_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lpr, false);
    let k_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hk, t, dk, c64, cfg.bthd, true, gqa_group, lpr, false);
    let v_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.io_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lpr, false);
    let do_g = add_4d_seq_view(&mut views, &mut tile_maps, cfg.out_dtype, b, hv, t, dv, c64, cfg.bthd, false, 1, lpr, false);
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
    let do_s = views.add(cfg.out_dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let do_io_s = if cfg.out_dtype != cfg.io_dtype {
        views.add(cfg.io_dtype, vec![c64, dv], &["c", "dv"], stage_space, false)
    } else {
        do_s
    };
    let hc_s = views.add(cfg.io_dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let (g_in_s, g_cum_s, beta_s, starts_s) =
        alloc_decay_staged_views(&mut views, &cfg, c64, dk, stage_space);

    let dh_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_cast_s = views.add(cfg.io_dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_carry_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_qdo_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_out_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);

    let wy_fwd = cfg.delta_rule.then(|| alloc_wy_forward_views(&mut views, cfg.io_dtype, c64, dk, dv, stage_space, true));
    let wy_bwd = cfg.delta_rule.then(|| {
        let mut add = |dt, r, c, nr, nc| views.add(dt, vec![r, c], &[nr, nc], stage_space, false);
        let (f, i) = (ScalarDType::F32, cfg.io_dtype);
        (
            add(f, c64, dk, "c", "dk"), add(i, c64, dk, "c", "dk"), // dw_pos_s, dw_cast_s
            add(f, c64, dk, "c", "dk"), add(i, c64, dk, "c", "dk"), // dkg_s, dkg_cast_s
            add(f, c64, dv, "c", "dv"), add(i, c64, dv, "c", "dv"), // dvb_s, dvb_cast_s
            add(f, c64, c64, "c", "c2"), add(f, c64, c64, "c", "c2"),
            add(f, c64, c64, "c", "c2"), add(i, c64, c64, "c", "c2"), // da1..da_dec
            add(f, c64, dk, "c", "dk"), add(f, c64, dk, "c", "dk"), add(f, c64, dk, "c", "dk"),
            add(f, c64, dk, "c", "dk"), add(f, c64, dk, "c", "dk"), add(f, c64, dk, "c", "dk"),
            add(f, dk, dv, "dk", "dv"), // dh_wy_s
        )
    });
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
    let [dq_raw_inter_s, dq_inter_s, dq_intra_s, dq_s, dk_raw_inter_s, dk_inter_s, dk_intra_s, dk_base_s] =
        std::array::from_fn(|_| views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false));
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

    let (use_rings, seq_bounds_from, mut rb) =
        resolve_recurrence_rings_and_bounds(&cfg, num_chunks, c64, stage_space, q_g)?;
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
        if b == 1
            && let (Some(sg), Some(ss)) = (starts_g, starts_s)
        {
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
        if b > 1
            && let (Some(sg), Some(ss)) = (starts_g, starts_s)
        {
            push_copy(&mut ops, &views, sg, ss);
        }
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
    if do_io_s != do_s {
        ops.push(ScheduleOp::elementwise(vec![do_s], do_io_s, 0));
    }

    // Recompute V_eff (and WY T, W, U when delta_rule) in VMEM via shared forward WY builder.
    let v_eff_s = emit_wy_or_ssd_v_eff(
        &mut ops, &mut atts, &cfg, (c32, dk32, dv32), (k_s, v_s, hc_s),
        (g_cum_s, beta_s, starts_s), seq_bounds_from, wy_fwd.as_ref(), ssd_v_scaled_s,
    );

    // Recompute S, Q_dec, K_dec
    push_reduce(
        &mut ops, &mut atts, q_s, q_dec_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::RowForward, base2: cfg.base2 },
    );
    push_reduce(
        &mut ops, &mut atts, k_s, k_dec_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowToTerminal, base2: cfg.base2 },
    );
    emit_intra_scores(&mut ops, &mut atts, &cfg, (c32, dk32), (q_s, k_s, s_raw_s, s_dec_s), (g_cum_s, starts_s), seq_bounds_from);

    // dV_new = S^T @ dO + K_dec @ dH_next
    push_product(&mut ops, &mut atts, s_dec_s, do_io_s, dv_intra_s, (c32, dv32, c32), (true, false));
    push_product(&mut ops, &mut atts, k_dec_s, dh_cast_s, dv_inter_s, (c32, dv32, dk32), (false, false));
    push_binop(&mut ops, &mut atts, dv_intra_s, dv_inter_s, dv_new_f32_s, ElementwiseBinOp::Add);
    ops.push(ScheduleOp::elementwise(vec![dv_new_f32_s], dv_new_cast_s, 0));

    // dQ & dK (inter + intra)
    push_product(&mut ops, &mut atts, do_io_s, hc_s, dq_raw_inter_s, (c32, dk32, dv32), (false, true));
    push_reduce(
        &mut ops, &mut atts, dq_raw_inter_s, dq_inter_s, 1,
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::RowForward, base2: cfg.base2 },
    );
    push_product(&mut ops, &mut atts, do_io_s, v_eff_s, dm_raw_s, (c32, c32, dv32), (false, true));
    if cfg.decay == DecayAxis::PerKeyDim {
        push_reduce(
            &mut ops, &mut atts, dm_raw_s, dq_intra_s, 1,
            ReduceKind::PerKeyIntraGrad {
                q_view: q_s,
                k_view: k_s,
                g_view: g_cum_s.expect("PerKeyDim g"),
                beta_view: None,
                starts_view: starts_s,
                seq_bounds_from,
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
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: cfg.scale_bits, mode: ChunkDecayMode::CausalIntra, base2: cfg.base2 },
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
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowToTerminal, base2: cfg.base2 },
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
        ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::TileTerminal, base2: cfg.base2 },
    );
    push_product(&mut ops, &mut atts, q_dec_s, do_io_s, dh_qdo_s, (dk32, dv32, c32), (true, false));
    push_binop(&mut ops, &mut atts, dh_carry_s, dh_qdo_s, dh_out_s, ElementwiseBinOp::Add);

    if let (Some(hds), Some(dgc), Some(dgt)) = (h_dec_s, dg_cum_s, dg_term_s) {
        push_reduce(
            &mut ops, &mut atts, hc_s, hds, 1,
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::TileTerminal, base2: cfg.base2 },
        );
        push_reduce(
            &mut ops, &mut atts, dgc, dgt, 0,
            ReduceKind::TerminalGradAccum { k_view: k_s, dk_inter_view: dk_inter_s, h_dec_view: hds, dh_next_view: dh_s, starts_view: starts_s, seq_bounds_from },
        );
    }

    // Delta-rule WY backward OR SSD beta backward
    if let (
        Some(wf),
        Some((
            dw_pos_s, dw_cast_s, dkg_s, dkg_cast_s, dvb_s, dvb_cast_s, da1_s, da2_s, da_sum_s, da_dec_s,
            dkb_a_s, dk_a_s, dkg_dec_s, dkb_tot_s, dk_beta_scaled_s, dk_wy_s, dh_wy_s,
        )),
    ) = (wy_fwd.as_ref(), wy_bwd)
    {
        let (k_beta_s, t_inv_s, k_g_s, w_s, u_s) = (wf.k_beta, wf.t_inv, wf.k_g, wf.w, wf.u_cast.expect("u_cast"));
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
                    seq_bounds_from,
                    dk_view: dk_a_s,
                    scale_bits: one_bits,
                    strict: true,
                    base2: cfg.base2,
                },
            );
        } else {
            push_reduce(
                &mut ops, &mut atts, da_sum_s, da_dec_s, 1,
                ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::StrictCausalIntra, base2: cfg.base2 },
            );
            push_product(&mut ops, &mut atts, da_dec_s, k_s, dkb_a_s, (c32, dk32, c32), (false, false));
            push_product(&mut ops, &mut atts, da_dec_s, k_beta_s, dk_a_s, (c32, dk32, c32), (true, false));
        }

        // dK_beta = -dkg_pos * exp(g) + dkb_a; dK = dk_base + dk_a + dK_beta * beta
        push_reduce(
            &mut ops, &mut atts, dkg_s, dkg_dec_s, 1,
            ReduceKind::ChunkDecay { g_view: g_cum_s, starts_view: starts_s, seq_bounds_from, scale_bits: neg_one_bits, mode: ChunkDecayMode::RowForward, base2: cfg.base2 },
        );
        push_binop(&mut ops, &mut atts, dkg_dec_s, dkb_a_s, dkb_tot_s, ElementwiseBinOp::Add);
        push_reduce(
            &mut ops, &mut atts, dkb_tot_s, dk_beta_scaled_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
        );
        push_binop(&mut ops, &mut atts, dk_a_s, dk_beta_scaled_s, dk_wy_s, ElementwiseBinOp::Add);
        push_binop(&mut ops, &mut atts, dk_base_s, dk_wy_s, dk_final_s, ElementwiseBinOp::Add);

        // dV = dvb * beta; dbeta = sum_d(dkb_tot * K) + sum_d(dvb * V)
        push_reduce(
            &mut ops, &mut atts, dvb_s, dv_out_s, 1,
            ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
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
                ReduceKind::ChunkDecay { g_view: beta_s, starts_view: None, seq_bounds_from, scale_bits: one_bits, mode: ChunkDecayMode::RowScale, base2: false },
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
            let axis = u32::from(per_col);
            push_reduce(
                &mut ops, &mut atts, dgt, dgo, axis,
                ReduceKind::ChunkDecay {
                    g_view: None,
                    starts_view: None,
                    seq_bounds_from: None,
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

    finish_recurrence_program(name, LaunchVariant::Backward, [gx, gy, 1], block_threads, views, rb, ops, tile_maps, atts)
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
    if let Some(ref canon) = cfg.epilogue_hook {
        let hprog = crate::hook_ir::Program::parse(canon)
            .map_err(|e| invalid(format!("invalid RaggedGroupedGemm epilogue_hook: {e}")))?;
        if hprog.lanes() != 1 || hprog.outputs().len() != 1 || hprog.outputs()[0].summed.is_some() {
            return Err(invalid(
                "RaggedGroupedGemm epilogue_hook requires 1 lane and 1 unsummarized output".into(),
            ));
        }
        if cfg.hook_sides.len() != hprog.sides().len() {
            return Err(invalid(format!(
                "RaggedGroupedGemm hook_sides len {} != epilogue_hook declared sides {}",
                cfg.hook_sides.len(),
                hprog.sides().len()
            )));
        }
    } else if !cfg.hook_sides.is_empty() {
        return Err(invalid("RaggedGroupedGemm hook_sides require epilogue_hook".into()));
    }
    for (dt, sh) in &cfg.hook_sides {
        let names = vec!["d"; sh.len()];
        inputs.push(views.add(*dt, sh.clone(), &names, MemorySpace::Gmem, false));
    }
    let (tm64, tn64, tk64) = (u64::from(cfg.tile_m), u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let grid = if cfg.is_tgmm {
        let gk = u32::try_from(cfg.k.div_ceil(tk64))
            .map_err(|_| invalid("K grid overflows u32".into()))?;
        let gn = u32::try_from(cfg.n.div_ceil(tn64))
            .map_err(|_| invalid("N grid overflows u32".into()))?;
        [cfg.num_experts, gk, gn]
    } else {
        let gm = u32::try_from(cfg.total_tokens.div_ceil(tm64))
            .map_err(|_| invalid("M grid overflows u32".into()))?;
        let gn = u32::try_from(cfg.n.div_ceil(tn64))
            .map_err(|_| invalid("N grid overflows u32".into()))?;
        [gm, gn, 1]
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
        let id = views.add(cfg.out_dtype, vec![tm64, tn64], &["m", "n"], MemorySpace::Gmem, true);
        let mut mappings = Vec::new();
        if grid[0] > 1 {
            mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 });
        }
        if grid[1] > 1 {
            mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 });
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
    use crate::ir::TensorView;

    /// Executes an actual emitted chunked-recurrence [`TiledProgram`] (`build_tiled_batched_chunk_recurrence_{fwd,bwd}`)
    /// op-by-op in f64 (matching `mlir.rs` / `recurrence_emit.rs` exact ragged-tail zero-padding,
    /// dynamic `last_live` terminal extraction, and pre-`exp` cross-document gating) so backward
    /// gradients are verified directly against finite differences of the executed forward program.
    fn eval_recurrence_tiled_program(
        prog: &TiledProgram,
        input_bufs: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let sched = &prog.schedule;
        let views: BTreeMap<BufferId, &TensorView> = sched.views.iter().map(|v| (v.id, v)).collect();
        let tmaps: BTreeMap<BufferId, &ViewTileMap> =
            prog.tile_maps.iter().map(|m| (m.view_id, m)).collect();
        let gshape_of = |vid: BufferId| -> Vec<usize> {
            tmaps
                .get(&vid)
                .map(|m| m.global_shape.iter().map(|&d| d as usize).collect())
                .unwrap_or_else(|| views[&vid].shape.iter().map(|&d| d as usize).collect())
        };
        let numel = |sh: &[usize]| -> usize { sh.iter().product::<usize>().max(1) };

        let mut gmem: BTreeMap<BufferId, Vec<f64>> = BTreeMap::new();
        let mut in_idx = 0usize;
        let mut out_ids = Vec::new();
        for v in &sched.views {
            if v.space == MemorySpace::Gmem {
                let gsh = gshape_of(v.id);
                if v.is_output {
                    gmem.insert(v.id, vec![0.0; numel(&gsh)]);
                    out_ids.push(v.id);
                } else {
                    assert_eq!(
                        input_bufs[in_idx].len(),
                        numel(&gsh),
                        "input {in_idx} (view {}) len mismatch for {:?}",
                        v.id,
                        gsh
                    );
                    gmem.insert(v.id, input_bufs[in_idx].clone());
                    in_idx += 1;
                }
            }
        }
        assert_eq!(in_idx, input_bufs.len(), "input count mismatch");

        let strides = |sh: &[usize]| -> Vec<usize> {
            let mut st = vec![1usize; sh.len()];
            for i in (0..sh.len().saturating_sub(1)).rev() {
                st[i] = st[i + 1] * sh[i + 1];
            }
            st
        };
        let origins_for = |vid: BufferId, grid: [usize; 3], loops: &[(usize, usize)]| -> Vec<usize> {
            let rank = views[&vid].shape.len();
            let mut offs = vec![0usize; rank];
            if let Some(tm) = tmaps.get(&vid) {
                for m in &tm.mappings {
                    let v = match m.source {
                        TileIndexSource::Grid(ga) => grid[ga.index()],
                        TileIndexSource::GridDiv { axis: ga, div } => grid[ga.index()] / div as usize,
                        TileIndexSource::GridMod { axis: ga, modulus } => grid[ga.index()] % modulus as usize,
                        TileIndexSource::Const => 1,
                        TileIndexSource::Loop(d) => loops[d as usize].0,
                        TileIndexSource::LoopReverse(d) => {
                            let (iv, trips) = loops[d as usize];
                            trips - 1 - iv
                        }
                    };
                    offs[m.axis] += v * m.step as usize;
                }
            }
            offs
        };
        let valid_rows_of = |seq_bounds_from: Option<(BufferId, usize)>,
                             tile_c: usize,
                             grid: [usize; 3],
                             loops: &[(usize, usize)]|
         -> usize {
            let Some((bv, axis)) = seq_bounds_from else {
                return tile_c;
            };
            let gdim = gshape_of(bv)[axis];
            let orig = origins_for(bv, grid, loops)[axis];
            gdim.saturating_sub(orig).min(tile_c)
        };
        let doc_ids_of = |starts_view: Option<BufferId>, c: usize, locals: &BTreeMap<BufferId, Vec<f64>>| -> Option<Vec<i64>> {
            let sv = starts_view?;
            let st = &locals[&sv];
            let mut d = vec![0i64; c];
            let mut acc = 0i64;
            for i in 0..c {
                if st[i] != 0.0 {
                    acc += 1;
                }
                d[i] = acc;
            }
            Some(d)
        };
        let apply_exp = |x: f64, base2: bool| if base2 { x.exp2() } else { x.exp() };

        for gz in 0..sched.grid[2] as usize {
            for gy in 0..sched.grid[1] as usize {
                for gx in 0..sched.grid[0] as usize {
                    let grid = [gx, gy, gz];
                    let mut locals: BTreeMap<BufferId, Vec<f64>> = BTreeMap::new();
                    for v in &sched.views {
                        if v.space != MemorySpace::Gmem {
                            let sh: Vec<usize> = v.shape.iter().map(|&d| d as usize).collect();
                            locals.insert(v.id, vec![0.0; numel(&sh)]);
                        }
                    }
                    let mut loops: Vec<(usize, usize)> = Vec::new();
                    let mut loop_starts: Vec<usize> = Vec::new();
                    let mut pc = 0usize;
                    while pc < sched.ops.len() {
                        let att = prog.op_attachments.get(&pc);
                        match &sched.ops[pc] {
                            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                                let trips = *trip_count_hint as usize;
                                if trips == 0 {
                                    let mut depth = 1usize;
                                    pc += 1;
                                    while depth > 0 {
                                        match sched.ops[pc] {
                                            ScheduleOp::LoopStart { .. } => depth += 1,
                                            ScheduleOp::LoopEnd { .. } => depth -= 1,
                                            _ => {}
                                        }
                                        pc += 1;
                                    }
                                    continue;
                                }
                                loops.push((0, trips));
                                loop_starts.push(pc);
                            }
                            ScheduleOp::LoopEnd { .. } => {
                                let (iv, trips) = loops.last_mut().unwrap();
                                *iv += 1;
                                if *iv < *trips {
                                    pc = *loop_starts.last().unwrap() + 1;
                                    continue;
                                }
                                loops.pop();
                                loop_starts.pop();
                            }
                            ScheduleOp::GenericStore { dst, .. } => {
                                locals.get_mut(dst).unwrap().fill(0.0);
                            }
                            ScheduleOp::AsyncCopy { src, dst, .. } => {
                                let sv = views[src];
                                let dv = views[dst];
                                let visit_gflat = |gmem_id: BufferId, f: &mut dyn FnMut(usize, usize)| {
                                    let gsh = gshape_of(gmem_id);
                                    let gst = strides(&gsh);
                                    let tsh: Vec<usize> = views[&gmem_id].shape.iter().map(|&d| d as usize).collect();
                                    let tst = strides(&tsh);
                                    let offs = origins_for(gmem_id, grid, &loops);
                                    for flat in 0..numel(&tsh) {
                                        let mut rem = flat;
                                        let mut gflat = 0usize;
                                        let mut in_b = true;
                                        for ax in 0..tsh.len() {
                                            let coord = rem / tst[ax];
                                            rem %= tst[ax];
                                            let gc = offs[ax] + coord;
                                            if gc >= gsh[ax] {
                                                in_b = false;
                                                break;
                                            }
                                            gflat += gc * gst[ax];
                                        }
                                        if in_b {
                                            f(flat, gflat);
                                        }
                                    }
                                };
                                if sv.space == MemorySpace::Gmem && dv.space != MemorySpace::Gmem {
                                    let n = numel(&sv.shape.iter().map(|&d| d as usize).collect::<Vec<_>>());
                                    let mut out = vec![0.0; n];
                                    let src_buf = &gmem[src];
                                    visit_gflat(*src, &mut |flat, gflat| out[flat] = src_buf[gflat]);
                                    locals.insert(*dst, out);
                                } else if sv.space != MemorySpace::Gmem && dv.space == MemorySpace::Gmem {
                                    let radd = matches!(att, Some(TileOpAttachment::Drain(DrainMode::ReduceAdd)));
                                    let src_buf = &locals[src];
                                    let dst_buf = gmem.get_mut(dst).unwrap();
                                    visit_gflat(*dst, &mut |flat, gflat| {
                                        if radd { dst_buf[gflat] += src_buf[flat]; } else { dst_buf[gflat] = src_buf[flat]; }
                                    });
                                } else {
                                    let v = locals[src].clone();
                                    locals.insert(*dst, v);
                                }
                            }
                            ScheduleOp::Product { lhs, rhs, acc, m, n, k, .. } => {
                                let (tl, tr) = match att {
                                    Some(TileOpAttachment::Product { transpose_lhs, transpose_rhs }) => {
                                        (*transpose_lhs, *transpose_rhs)
                                    }
                                    _ => (false, false),
                                };
                                let (m, n, k) = (*m as usize, *n as usize, *k as usize);
                                let a = &locals[lhs];
                                let b = &locals[rhs];
                                let mut out = vec![0.0; m * n];
                                for r in 0..m {
                                    for c in 0..n {
                                        let mut s = 0.0;
                                        for kk in 0..k {
                                            let av = if tl { a[kk * m + r] } else { a[r * k + kk] };
                                            let bv = if tr { b[c * k + kk] } else { b[kk * n + c] };
                                            s += av * bv;
                                        }
                                        out[r * n + c] = s;
                                    }
                                }
                                locals.insert(*acc, out);
                            }
                            ScheduleOp::Elementwise { inputs, output, .. } => {
                                let out = match att {
                                    None if inputs.len() == 1 => locals[&inputs[0]].clone(),
                                    None => locals[&inputs[0]]
                                        .iter()
                                        .zip(&locals[&inputs[1]])
                                        .map(|(&x, &y)| x + y)
                                        .collect(),
                                    Some(TileOpAttachment::ElementwiseOp(op)) => {
                                        let a = &locals[&inputs[0]];
                                        let b = &locals[&inputs[1]];
                                        a.iter()
                                            .zip(b)
                                            .map(|(&x, &y)| match op {
                                                ElementwiseBinOp::Add => x + y,
                                                ElementwiseBinOp::Sub => x - y,
                                                ElementwiseBinOp::Mul => x * y,
                                            })
                                            .collect()
                                    }
                                    other => panic!("unexpected Elementwise attachment {other:?}"),
                                };
                                locals.insert(*output, out);
                            }
                            ScheduleOp::Reduce { src, dst, .. } => {
                                let Some(TileOpAttachment::Reduce(kind)) = att else {
                                    panic!("Reduce missing attachment at op {pc}");
                                };
                                let sv = views[src];
                                let dv = views[dst];
                                match kind {
                                    ReduceKind::ChunkCumsum { starts_view, base2, reverse } => {
                                        let c = sv.shape[0] as usize;
                                        let cols = if sv.shape.len() == 2 { sv.shape[1] as usize } else { 1 };
                                        let inp = &locals[src];
                                        let starts = starts_view.map(|id| locals[&id].clone());
                                        let scale = if *base2 { std::f64::consts::LOG2_E } else { 1.0 };
                                        let mut out = vec![0.0; c * cols];
                                        for col in 0..cols {
                                            let mut acc = 0.0;
                                            if *reverse {
                                                for r in (0..c).rev() {
                                                    acc += inp[r * cols + col] * scale;
                                                    out[r * cols + col] = acc;
                                                    if starts.as_ref().is_some_and(|st| st[r] != 0.0) {
                                                        acc = 0.0;
                                                    }
                                                }
                                            } else {
                                                for r in 0..c {
                                                    if starts.as_ref().is_some_and(|st| st[r] != 0.0) {
                                                        acc = 0.0;
                                                    }
                                                    acc += inp[r * cols + col] * scale;
                                                    out[r * cols + col] = acc;
                                                }
                                            }
                                        }
                                        locals.insert(*dst, out);
                                    }
                                    ReduceKind::ChunkDecay {
                                        g_view,
                                        starts_view,
                                        seq_bounds_from,
                                        scale_bits,
                                        mode,
                                        base2,
                                    } => {
                                        let sc = f32::from_bits(*scale_bits) as f64;
                                        let sbuf = &locals[src];
                                        if *mode == ChunkDecayMode::RowScale && g_view.is_none() && starts_view.is_none() {
                                            let out: Vec<f64> = sbuf.iter().map(|&x| x * sc).collect();
                                            locals.insert(*dst, out);
                                        } else {
                                            let (m, n) = (sv.shape[0] as usize, sv.shape[1] as usize);
                                            let vr = valid_rows_of(*seq_bounds_from, m, grid, &loops);
                                            let last_live = vr.saturating_sub(1);
                                            let doc = doc_ids_of(*starts_view, m, &locals);
                                            let mut out = vec![0.0; m * n];
                                            match mode {
                                                ChunkDecayMode::CausalIntra | ChunkDecayMode::StrictCausalIntra => {
                                                    let strict = *mode == ChunkDecayMode::StrictCausalIntra;
                                                    let g = g_view.map(|id| &locals[&id]);
                                                    for r in 0..m {
                                                        for c in 0..m {
                                                            let ok = r < vr
                                                                && (if strict { c < r } else { c <= r })
                                                                && doc.as_ref().is_none_or(|d| d[r] == d[c]);
                                                            if ok {
                                                                let dec = g.map_or(1.0, |gv| apply_exp(gv[r] - gv[c], *base2));
                                                                out[r * m + c] = sbuf[r * m + c] * sc * dec;
                                                            }
                                                        }
                                                    }
                                                }
                                                ChunkDecayMode::RowScale => {
                                                    let b = g_view.map(|id| &locals[&id]);
                                                    for r in 0..m {
                                                        let bv = b.map_or(1.0, |bv| bv[r]);
                                                        for c in 0..n {
                                                            out[r * n + c] = sbuf[r * n + c] * sc * bv;
                                                        }
                                                    }
                                                }
                                                ChunkDecayMode::RowForward => {
                                                    let g = g_view.map(|id| (views[&id], &locals[&id]));
                                                    for r in 0..m {
                                                        let live_doc = doc.as_ref().is_none_or(|d| d[r] == 0);
                                                        for c in 0..n {
                                                            let dec = match g {
                                                                Some((gv, gb)) if gv.shape.len() == 1 => apply_exp(gb[r], *base2),
                                                                Some((_, gb)) => apply_exp(gb[r * n + c], *base2),
                                                                None => 1.0,
                                                            };
                                                            out[r * n + c] = if live_doc { sbuf[r * n + c] * sc * dec } else { 0.0 };
                                                        }
                                                    }
                                                }
                                                ChunkDecayMode::RowToTerminal => {
                                                    let g = g_view.map(|id| (views[&id], &locals[&id]));
                                                    for r in 0..m {
                                                        let live = r < vr
                                                            && doc.as_ref().is_none_or(|d| d[r] == d[last_live]);
                                                        for c in 0..n {
                                                            if live {
                                                                let dec = match g {
                                                                    Some((gv, gb)) if gv.shape.len() == 1 => {
                                                                        apply_exp(gb[last_live] - gb[r], *base2)
                                                                    }
                                                                    Some((_, gb)) => {
                                                                        apply_exp(gb[last_live * n + c] - gb[r * n + c], *base2)
                                                                    }
                                                                    None => 1.0,
                                                                };
                                                                out[r * n + c] = sbuf[r * n + c] * sc * dec;
                                                            }
                                                        }
                                                    }
                                                }
                                                ChunkDecayMode::TileTerminal => {
                                                    let g = g_view.map(|id| (views[&id], &locals[&id]));
                                                    let g_rows = g
                                                        .map(|(gv, _)| gv.shape[0] as usize)
                                                        .or_else(|| starts_view.map(|id| views[&id].shape[0] as usize))
                                                        .unwrap_or(m);
                                                    let vr_g = valid_rows_of(*seq_bounds_from, g_rows, grid, &loops);
                                                    let ll_g = vr_g.saturating_sub(1);
                                                    let doc_g = doc_ids_of(*starts_view, g_rows, &locals);
                                                    let same_doc = doc_g.as_ref().is_none_or(|d| d[ll_g] == 0);
                                                    for r in 0..m {
                                                        for c in 0..n {
                                                            if same_doc {
                                                                let dec = match g {
                                                                    Some((gv, gb)) if gv.shape.len() == 1 => apply_exp(gb[ll_g], *base2),
                                                                    Some((_, gb)) => apply_exp(gb[ll_g * m + r], *base2),
                                                                    None => 1.0,
                                                                };
                                                                out[r * n + c] = sbuf[r * n + c] * sc * dec;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            locals.insert(*dst, out);
                                        }
                                    }
                                    ReduceKind::UnitLowerTriSolve => {
                                        let c = sv.shape[0] as usize;
                                        let a = &locals[src];
                                        let mut t = vec![0.0; c * c];
                                        for i in 0..c {
                                            t[i * c + i] = 1.0;
                                            for j in 0..i {
                                                let mut s = 0.0;
                                                for k in j..i {
                                                    s -= a[i * c + k] * t[k * c + j];
                                                }
                                                t[i * c + j] = s;
                                            }
                                        }
                                        locals.insert(*dst, t);
                                    }
                                    ReduceKind::RowDotSum { rhs_view, scale_bits, add_to_dst, per_col } => {
                                        let (m, n) = (sv.shape[0] as usize, sv.shape[1] as usize);
                                        let sc = f32::from_bits(*scale_bits) as f64;
                                        let a = &locals[src];
                                        let b = &locals[rhs_view];
                                        let mut out = if *add_to_dst {
                                            locals[dst].clone()
                                        } else {
                                            vec![0.0; if *per_col { m * n } else { m }]
                                        };
                                        for r in 0..m {
                                            if *per_col {
                                                for c in 0..n {
                                                    out[r * n + c] += a[r * n + c] * b[r * n + c] * sc;
                                                }
                                            } else {
                                                let mut s = 0.0;
                                                for c in 0..n {
                                                    s += a[r * n + c] * b[r * n + c];
                                                }
                                                out[r] += s * sc;
                                            }
                                        }
                                        locals.insert(*dst, out);
                                    }
                                    ReduceKind::TerminalGradAccum {
                                        k_view,
                                        dk_inter_view,
                                        h_dec_view,
                                        dh_next_view,
                                        starts_view,
                                        seq_bounds_from,
                                    } => {
                                        let (c, dk) = (views[k_view].shape[0] as usize, views[k_view].shape[1] as usize);
                                        let dv_dim = views[h_dec_view].shape[1] as usize;
                                        let per_col = dv.shape.len() == 2;
                                        let vr = valid_rows_of(*seq_bounds_from, c, grid, &loops);
                                        let last_live = vr.saturating_sub(1);
                                        let doc = doc_ids_of(*starts_view, c, &locals);
                                        let k = &locals[k_view];
                                        let dki = &locals[dk_inter_view];
                                        let hdec = &locals[h_dec_view];
                                        let dhn = &locals[dh_next_view];
                                        let mut out = locals[src].clone();
                                        let same_doc_term = doc.as_ref().is_none_or(|d| d[last_live] == 0);
                                        if per_col {
                                            for d in 0..dk {
                                                let mut term = 0.0;
                                                if same_doc_term {
                                                    for v in 0..dv_dim {
                                                        term += hdec[d * dv_dim + v] * dhn[d * dv_dim + v];
                                                    }
                                                }
                                                for r in 0..vr {
                                                    if doc.as_ref().is_none_or(|dd| dd[r] == dd[last_live]) {
                                                        term += dki[r * dk + d] * k[r * dk + d];
                                                    }
                                                }
                                                out[last_live * dk + d] += term;
                                            }
                                        } else {
                                            let mut term = 0.0;
                                            if same_doc_term {
                                                for idx in 0..dk * dv_dim {
                                                    term += hdec[idx] * dhn[idx];
                                                }
                                            }
                                            for r in 0..vr {
                                                if doc.as_ref().is_none_or(|dd| dd[r] == dd[last_live]) {
                                                    for d in 0..dk {
                                                        term += dki[r * dk + d] * k[r * dk + d];
                                                    }
                                                }
                                            }
                                            out[last_live] += term;
                                        }
                                        locals.insert(*dst, out);
                                    }
                                    ReduceKind::PerKeyIntraScores {
                                        k_view,
                                        g_view,
                                        beta_view,
                                        starts_view,
                                        seq_bounds_from,
                                        scale_bits,
                                        strict,
                                        base2,
                                    } => {
                                        let (c, dk) = (sv.shape[0] as usize, sv.shape[1] as usize);
                                        let vr = valid_rows_of(*seq_bounds_from, c, grid, &loops);
                                        let sc = f32::from_bits(*scale_bits) as f64;
                                        let q = &locals[src];
                                        let k = &locals[k_view];
                                        let g = &locals[g_view];
                                        let beta = beta_view.map(|id| &locals[&id]);
                                        let raw_doc = doc_ids_of(*starts_view, c, &locals);
                                        let doc: Option<Vec<i64>> = if raw_doc.is_some() || vr < c {
                                            let base = raw_doc.unwrap_or_else(|| vec![0i64; c]);
                                            Some((0..c).map(|r| if r < vr { base[r] } else { -1 }).collect())
                                        } else {
                                            None
                                        };
                                        // Mirror `recurrence_emit.rs` exact B=min(16,C) sub-chunk anchored
                                        // evaluation (pre-exp doc gating) in f32 precision to catch any
                                        // overflow/NaN (`exp(+95) -> inf -> 0*inf = NaN`)!
                                        let b = 16.min(c);
                                        let nb = c / b;
                                        let mut out = vec![0.0; c * c];
                                        for a in 0..nb {
                                            for j in 0..=a {
                                                if a > j {
                                                    let p = a * b;
                                                    for r in 0..b {
                                                        let gi = p + r;
                                                        let bf = beta.map_or(1.0, |bv| bv[gi]);
                                                        for cc in 0..b {
                                                            let gj = j * b + cc;
                                                            let mut dot = 0.0f64;
                                                            for d in 0..dk {
                                                                let ok_q = doc.as_ref().is_none_or(|dd| dd[gi] == dd[p]);
                                                                let ok_k = doc.as_ref().is_none_or(|dd| dd[gj] == dd[p]);
                                                                let dq = if ok_q { g[gi * dk + d] - g[p * dk + d] } else { 0.0 };
                                                                let dkv = if ok_k { g[p * dk + d] - g[gj * dk + d] } else { 0.0 };
                                                                let eq = apply_exp(dq, *base2);
                                                                let ek = apply_exp(dkv, *base2);
                                                                assert!((eq as f32).is_finite() && (ek as f32).is_finite(), "PerKeyIntraScores f32 exp overflow at ({gi},{gj},{d})");
                                                                let qd = if ok_q { q[gi * dk + d] * sc * bf * eq } else { 0.0 };
                                                                let kd = if ok_k { k[gj * dk + d] * ek } else { 0.0 };
                                                                assert!(qd.is_finite() && kd.is_finite(), "PerKeyIntraScores non-finite qd/kd at ({gi},{gj},{d})");
                                                                dot += qd * kd;
                                                            }
                                                            out[gi * c + gj] = dot;
                                                        }
                                                    }
                                                } else {
                                                    let p = a * b;
                                                    for r in 0..b {
                                                        let gi = p + r;
                                                        let bf = beta.map_or(1.0, |bv| bv[gi]);
                                                        for cc in 0..b {
                                                            let gj = p + cc;
                                                            let ok = (if *strict { cc < r } else { cc <= r })
                                                                && doc.as_ref().is_none_or(|dd| dd[gi] == dd[gj]);
                                                            let mut dot = 0.0;
                                                            for d in 0..dk {
                                                                let diff = if ok { g[gi * dk + d] - g[gj * dk + d] } else { 0.0 };
                                                                let eg = apply_exp(diff, *base2);
                                                                assert!((eg as f32).is_finite(), "PerKeyIntraScores diag f32 exp overflow at ({gi},{gj},{d})");
                                                                let term = if ok { q[gi * dk + d] * sc * bf * k[gj * dk + d] * eg } else { 0.0 };
                                                                assert!(term.is_finite(), "PerKeyIntraScores diag non-finite at ({gi},{gj},{d})");
                                                                dot += term;
                                                            }
                                                            out[gi * c + gj] = dot;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        locals.insert(*dst, out);
                                    }
                                    ReduceKind::PerKeyIntraGrad {
                                        dk_view, q_view, k_view, g_view, beta_view, starts_view,
                                        seq_bounds_from, scale_bits, strict, base2,
                                    } => {
                                        let (c, dk) = (dv.shape[0] as usize, dv.shape[1] as usize);
                                        let vr = valid_rows_of(*seq_bounds_from, c, grid, &loops);
                                        let (sc, ds, q, k, g) = (
                                            f32::from_bits(*scale_bits) as f64,
                                            &locals[src], &locals[q_view], &locals[k_view], &locals[g_view],
                                        );
                                        let raw_doc = doc_ids_of(*starts_view, c, &locals);
                                        let doc: Option<Vec<i64>> = if raw_doc.is_some() || vr < c {
                                            let base = raw_doc.unwrap_or_else(|| vec![0i64; c]);
                                            Some((0..c).map(|r| if r < vr { base[r] } else { -1 }).collect())
                                        } else {
                                            None
                                        };
                                        let (beta, b) = (beta_view.map(|id| &locals[&id]), 16.min(c));
                                        let nb = c / b;
                                        let mut dq = vec![0.0; c * dk];
                                        let mut dko = vec![0.0; c * dk];
                                        for a in 0..nb {
                                            for j in 0..=a {
                                                let p = a * b;
                                                for r in 0..b {
                                                    let gi = p + r;
                                                    let bf = beta.map_or(1.0, |bv| bv[gi]);
                                                    for cc in 0..b {
                                                        let gj = j * b + cc;
                                                        let ok = if a > j {
                                                            doc.as_ref().is_none_or(|dd| dd[gi] == dd[p] && dd[gj] == dd[p])
                                                        } else {
                                                            (if *strict { cc < r } else { cc <= r })
                                                                && doc.as_ref().is_none_or(|dd| dd[gi] == dd[gj])
                                                        };
                                                        let dsv = if ok { ds[gi * c + gj] * sc * bf } else { 0.0 };
                                                        for d in 0..dk {
                                                            let diff = if ok { g[gi * dk + d] - g[gj * dk + d] } else { 0.0 };
                                                            let eg = apply_exp(diff, *base2);
                                                            assert!((eg as f32).is_finite(), "PerKeyIntraGrad f32 exp overflow at ({gi},{gj},{d})");
                                                            if ok {
                                                                dq[gi * dk + d] += dsv * k[gj * dk + d] * eg;
                                                                dko[gj * dk + d] += dsv * q[gi * dk + d] * eg;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        locals.insert(*dst, dq);
                                        locals.insert(*dk_view, dko);
                                    }
                                    other => panic!("unexpected ReduceKind {other:?} in recurrence IR executor"),
                                }
                            }
                            _ => {}
                        }
                        pc += 1;
                    }
                }
            }
        }
        out_ids.into_iter().map(|id| gmem.remove(&id).unwrap()).collect()
    }

    #[test]
    fn batched_chunk_ir_execution_fd_ragged_kda_and_contracts() {
        let base_cfg = BatchedChunkRecurrenceConfig {
            batch: 1,
            num_k_heads: 1,
            num_v_heads: 1,
            seq_len: 16,
            chunk_size: 8,
            key_dim: 4,
            value_dim: 4,
            io_dtype: ScalarDType::F32,
            out_dtype: ScalarDType::F32,
            decay: DecayAxis::PerHead,
            delta_rule: false,
            bthd: false,
            scale_bits: 0.5f32.to_bits(),
            base2: true,
            input_is_cumsum: false,
            has_beta: false,
            has_initial_state: false,
            emit_chunk_states: true,
            has_starts: false,
            epilogue_norm: None,
            prologue_qknorm_rope: None,
            ring_stages: 1,
        };

        // 1. Execute ACTUAL emitted fwd + bwd TiledPrograms across SSD, GDN, and KDA in both
        //    raw-decay (`base2=true`) and pre-cumulated (`input_is_cumsum=true, base2=true`) modes,
        //    verifying exact `dL/dg` parity against central finite differences of executed fwd!
        for (decay, delta_rule, has_beta, input_is_cumsum) in [
            (DecayAxis::PerHead, false, false, false), // SSD raw base2
            (DecayAxis::PerHead, false, false, true),  // SSD pre-cum base2
            (DecayAxis::PerHead, true, true, false),   // GDN raw base2
            (DecayAxis::PerKeyDim, true, true, false), // KDA raw base2
            (DecayAxis::PerKeyDim, true, true, true),  // KDA pre-cum base2
        ] {
            let cfg = BatchedChunkRecurrenceConfig {
                decay,
                delta_rule,
                has_beta,
                input_is_cumsum,
                ..base_cfg
            };
            let fwd = build_tiled_batched_chunk_recurrence_fwd("ir_fwd", cfg, MemorySpace::Vmem, 1).unwrap();
            let bwd = build_tiled_batched_chunk_recurrence_bwd("ir_bwd", cfg, MemorySpace::Vmem, 1).unwrap();
            let t = cfg.seq_len as usize;
            let c = cfg.chunk_size as usize;
            let (dk, dv) = (cfg.key_dim as usize, cfg.value_dim as usize);
            let q: Vec<f64> = (0..t * dk).map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) * 0.12).collect();
            let k: Vec<f64> = (0..t * dk).map(|i| (((i * 5 + 1) % 9) as f64 - 4.0) * 0.11).collect();
            let v: Vec<f64> = (0..t * dv).map(|i| (((i * 3 + 2) % 13) as f64 - 6.0) * 0.1).collect();
            let g_cols = if decay == DecayAxis::PerKeyDim { dk } else { 1 };
            let mut g = vec![0.0; t * g_cols];
            for ch in 0..(t / c) {
                for col in 0..g_cols {
                    let mut acc = 0.0;
                    for r in 0..c {
                        let raw = -0.05 - (((ch * 13 + r * 7 + col * 3) % 5) as f64) * 0.04;
                        if input_is_cumsum {
                            acc += raw * std::f64::consts::LOG2_E;
                            g[(ch * c + r) * g_cols + col] = acc;
                        } else {
                            g[(ch * c + r) * g_cols + col] = raw;
                        }
                    }
                }
            }
            let beta: Vec<f64> = (0..t).map(|i| 0.2 + ((i % 5) as f64) * 0.08).collect();
            let d_out: Vec<f64> = (0..t * dv).map(|i| (((i * 11 + 5) % 7) as f64 - 3.0) * 0.15).collect();
            let d_ht: Vec<f64> = (0..dk * dv).map(|i| (((i * 3 + 1) % 5) as f64 - 2.0) * 0.2).collect();

            let run_fwd = |g_in: &[f64]| -> Vec<Vec<f64>> {
                let mut ins = vec![q.clone(), k.clone(), v.clone(), g_in.to_vec()];
                if has_beta {
                    ins.push(beta.clone());
                }
                eval_recurrence_tiled_program(&fwd, &ins)
            };
            let fwd_outs = run_fwd(&g);
            let h_chunks = &fwd_outs[2];
            let mut bwd_ins = vec![q.clone(), k.clone(), v.clone(), d_out.clone(), h_chunks.clone(), d_ht.clone(), g.clone()];
            if has_beta {
                bwd_ins.push(beta.clone());
            }
            let bwd_outs = eval_recurrence_tiled_program(&bwd, &bwd_ins);
            let dg = &bwd_outs[4];
            let loss_of = |g_in: &[f64]| -> f64 {
                let outs = run_fwd(g_in);
                let lo: f64 = outs[0].iter().zip(&d_out).map(|(a, b)| a * b).sum();
                let lh: f64 = outs[1].iter().zip(&d_ht).map(|(a, b)| a * b).sum();
                lo + lh
            };
            let eps = 1e-6;
            for idx in 0..g.len() {
                let mut gp = g.clone();
                let mut gm = g.clone();
                gp[idx] += eps;
                gm[idx] -= eps;
                let fd = (loss_of(&gp) - loss_of(&gm)) / (2.0 * eps);
                assert!(
                    (dg[idx] - fd).abs() < 1e-5,
                    "IR FD mismatch ({decay:?} delta={delta_rule} cum={input_is_cumsum}) dg[{idx}]: got {} vs fd {fd}",
                    dg[idx]
                );
            }
        }

        // 2. Ragged pre-cumulated `T=192, C=128` SSD (`H0=1, K=0, g2=-1` at last live token of
        //    each chunk): executed IR must yield `H_final == 0.25` (NOT 0.5) and exact terminal
        //    `dg[191]` (NOT 0.0)!
        {
            let rcfg = BatchedChunkRecurrenceConfig {
                seq_len: 192,
                chunk_size: 128,
                key_dim: 2,
                value_dim: 2,
                decay: DecayAxis::PerHead,
                delta_rule: false,
                base2: true,
                input_is_cumsum: true,
                has_beta: false,
                has_initial_state: true,
                emit_chunk_states: true,
                ..base_cfg
            };
            let rfwd = build_tiled_batched_chunk_recurrence_fwd("rag_fwd", rcfg, MemorySpace::Vmem, 1).unwrap();
            let rbwd = build_tiled_batched_chunk_recurrence_bwd("rag_bwd", rcfg, MemorySpace::Vmem, 1).unwrap();
            let q = vec![0.0; 192 * 2];
            let k = vec![0.0; 192 * 2];
            let v = vec![0.0; 192 * 2];
            let mut g = vec![-0.5; 192];
            g[127] = -1.0; // chunk 0 last live token
            g[191] = -1.0; // chunk 1 ragged last live token (index 63 inside 128-row chunk!)
            let h0 = vec![1.0; 4];
            let outs = eval_recurrence_tiled_program(&rfwd, &[q.clone(), k.clone(), v.clone(), g.clone(), h0.clone()]);
            for (i, &hv) in outs[1].iter().enumerate() {
                assert!((hv - 0.25).abs() < 1e-12, "ragged T=192 C=128 H_final[{i}]: got {hv}, want 0.25");
            }
            let d_out = vec![0.0; 192 * 2];
            let d_ht = vec![1.0; 4];
            let bouts = eval_recurrence_tiled_program(
                &rbwd,
                &[q.clone(), k.clone(), v.clone(), d_out, outs[2].clone(), d_ht, g.clone()],
            );
            // Loss = sum(H_final) = 4 * 2^(g[127] + g[191]) -> dL/dg[191] = 4 * 0.25 * ln(2) = ln(2).
            assert!(
                (bouts[4][191] - std::f64::consts::LN_2).abs() < 1e-6,
                "ragged terminal dg[191]: got {}, want ln(2)={}",
                bouts[4][191],
                std::f64::consts::LN_2
            );
        }

        // 3. Packed KDA `C=128` (`first 96 raw g=-1.0`, `starts[96]=1`): cross-doc pairs must be
        //    gated BEFORE `exp` so ZERO `exp(+95) -> inf -> 0*inf = NaN` occurs in fwd or bwd!
        {
            let kcfg = BatchedChunkRecurrenceConfig {
                seq_len: 128,
                chunk_size: 128,
                key_dim: 4,
                value_dim: 4,
                decay: DecayAxis::PerKeyDim,
                delta_rule: true,
                base2: false,
                input_is_cumsum: false,
                has_beta: true,
                has_starts: true,
                has_initial_state: false,
                emit_chunk_states: true,
                ..base_cfg
            };
            let kfwd = build_tiled_batched_chunk_recurrence_fwd("pk_kda_fwd", kcfg, MemorySpace::Vmem, 1).unwrap();
            let kbwd = build_tiled_batched_chunk_recurrence_bwd("pk_kda_bwd", kcfg, MemorySpace::Vmem, 1).unwrap();
            let q: Vec<f64> = (0..128 * 4).map(|i| (((i * 3 + 1) % 7) as f64 - 3.0) * 0.1).collect();
            let k: Vec<f64> = (0..128 * 4).map(|i| (((i * 5 + 2) % 9) as f64 - 4.0) * 0.1).collect();
            let v: Vec<f64> = (0..128 * 4).map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) * 0.1).collect();
            let mut g = vec![-0.1; 128 * 4];
            for r in 0..96 {
                for d in 0..4 {
                    g[r * 4 + d] = -1.0; // accumulates to -96 before doc boundary at token 96!
                }
            }
            let beta = vec![0.25; 128];
            let mut starts = vec![0.0; 128];
            starts[96] = 1.0;
            let kouts = eval_recurrence_tiled_program(
                &kfwd,
                &[q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(), starts.clone()],
            );
            assert!(kouts[0].iter().all(|x| x.is_finite()), "packed KDA fwd O contains NaN/inf");
            assert!(kouts[1].iter().all(|x| x.is_finite()), "packed KDA fwd H_final contains NaN/inf");
            let d_out = vec![0.1; 128 * 4];
            let d_ht = vec![0.1; 16];
            let kbouts = eval_recurrence_tiled_program(
                &kbwd,
                &[q, k, v, d_out, kouts[2].clone(), d_ht, g, beta, starts],
            );
            for (oi, buf) in kbouts.iter().enumerate() {
                assert!(buf.iter().all(|x| x.is_finite()), "packed KDA bwd output {oi} contains NaN/inf");
            }
        }

        // 3b. No-decay `T=224, C=128, Dk=64, starts[96]=1, H0=1, K=0`: `TileTerminal` must use
        //     sequence `chunk_len = 128` (from `starts_view`), NEVER state rows `Dk = 64`, so the
        //     reset at token 96 clears `H` and `H_final == 0.0`!
        {
            let nd_cfg = BatchedChunkRecurrenceConfig {
                seq_len: 224, chunk_size: 128, key_dim: 64, value_dim: 4,
                decay: DecayAxis::None, delta_rule: false, has_beta: false,
                has_initial_state: true, has_starts: true, emit_chunk_states: false, ..base_cfg
            };
            let nd_fwd = build_tiled_batched_chunk_recurrence_fwd("nd_rst_fwd", nd_cfg, MemorySpace::Vmem, 1).unwrap();
            let mut starts = vec![0.0; 224];
            starts[96] = 1.0;
            let outs = eval_recurrence_tiled_program(
                &nd_fwd,
                &[vec![0.0; 224 * 64], vec![0.0; 224 * 64], vec![0.0; 224 * 4], vec![1.0; 64 * 4], starts],
            );
            assert!(outs[1].iter().all(|&h| h == 0.0), "no-decay starts[96]=1 must reset H_final to 0");
        }

        // 3c. Ragged pre-cumulated KDA `T=224, C=128, input_is_cumsum=true, base2=false,
        //     g[i] = -(i % 128 + 1)`: padded anchor `p=96` (rows 96..128) must be gated before
        //     `exp` so zero `exp(+96) -> inf -> 0*inf = NaN` occurs in fwd or bwd!
        {
            let rk_cfg = BatchedChunkRecurrenceConfig {
                seq_len: 224, chunk_size: 128, key_dim: 4, value_dim: 4,
                decay: DecayAxis::PerKeyDim, delta_rule: true, base2: false,
                input_is_cumsum: true, has_beta: true, has_starts: false,
                has_initial_state: false, emit_chunk_states: true, ..base_cfg
            };
            let rk_fwd = build_tiled_batched_chunk_recurrence_fwd("rk_kda_f", rk_cfg, MemorySpace::Vmem, 1).unwrap();
            let rk_bwd = build_tiled_batched_chunk_recurrence_bwd("rk_kda_b", rk_cfg, MemorySpace::Vmem, 1).unwrap();
            let q = vec![0.1; 224 * 4];
            let k = vec![0.1; 224 * 4];
            let v = vec![0.1; 224 * 4];
            let mut g = vec![0.0; 224 * 4];
            for i in 0..224 {
                let gv = -((i % 128 + 1) as f64);
                for d in 0..4 {
                    g[i * 4 + d] = gv;
                }
            }
            let beta = vec![0.25; 224];
            let outs = eval_recurrence_tiled_program(&rk_fwd, &[q.clone(), k.clone(), v.clone(), g.clone(), beta.clone()]);
            assert!(outs[0].iter().all(|x| x.is_finite()), "ragged cum KDA fwd O non-finite");
            let bouts = eval_recurrence_tiled_program(
                &rk_bwd,
                &[q, k, v, vec![0.1; 224 * 4], outs[2].clone(), vec![0.1; 16], g, beta],
            );
            for (oi, buf) in bouts.iter().enumerate() {
                assert!(buf.iter().all(|x| x.is_finite()), "ragged cum KDA bwd output {oi} non-finite");
            }
        }

        // 4. Mixed `io_dtype=BF16` + `out_dtype=F32` backward `dO` ABI must take `F32` (matching `O`).
        let mixed_cfg = BatchedChunkRecurrenceConfig {
            io_dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::F32,
            ..base_cfg
        };
        let mixed_bwd = build_tiled_batched_chunk_recurrence_bwd("mixed_bwd", mixed_cfg, MemorySpace::Vmem, 1).unwrap();
        let gmem_ins: Vec<_> = mixed_bwd
            .schedule
            .views
            .iter()
            .filter(|v| v.space == MemorySpace::Gmem && !v.is_output)
            .collect();
        assert_eq!(gmem_ins[0].dtype, ScalarDType::Bf16, "q must be BF16");
        assert_eq!(gmem_ins[3].dtype, ScalarDType::F32, "dO must match out_dtype=F32");

        // 5. Explicit rejections: fused bwd options, unsupported ring_stages > 2, pinned ring_stages=2
        //    on ragged tail, MoE output_summed hook, and mismatched MoE hook_sides.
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
        let bad_rs3 = BatchedChunkRecurrenceConfig { ring_stages: 3, ..base_cfg };
        assert!(build_tiled_batched_chunk_recurrence_fwd("bad_rs3", bad_rs3, MemorySpace::Vmem, 1).is_err());
        let bad_rag_rs2 = BatchedChunkRecurrenceConfig { seq_len: 192, chunk_size: 128, ring_stages: 2, ..base_cfg };
        assert!(build_tiled_batched_chunk_recurrence_fwd("bad_rag_rs2", bad_rag_rs2, MemorySpace::Vmem, 1).is_err());

        let mut hb_sum = crate::hook_ir::Builder::new(1);
        let l0 = hb_sum.lane(0).unwrap();
        hb_sum.output(l0, crate::hook_ir::Dtype::Bf16).unwrap();
        hb_sum.output_summed(l0, 1).unwrap();
        let sum_canon = hb_sum.finish().unwrap().canonical();
        let bad_moe_sum = RaggedGroupedGemmConfig {
            num_experts: 2, total_tokens: 128, k: 128, n: 128, tile_m: 128, tile_n: 128, tile_k: 128,
            io_dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16, is_tgmm: false, transpose_b: false,
            epilogue_hook: Some(sum_canon), hook_sides: Vec::new(),
        };
        assert!(build_tiled_ragged_grouped_gemm_program("bad_sum", bad_moe_sum, 1).is_err());

        let mut hb_side = crate::hook_ir::Builder::new(1);
        let l0 = hb_side.lane(0).unwrap();
        let s0 = hb_side.side(crate::hook_ir::Dtype::F32, crate::hook_ir::Index::COL).unwrap();
        let add = hb_side.binary(crate::hook_ir::Binary::Add, l0, s0).unwrap();
        hb_side.output(add, crate::hook_ir::Dtype::Bf16).unwrap();
        let side_canon = hb_side.finish().unwrap().canonical();
        let bad_moe_sides = RaggedGroupedGemmConfig {
            num_experts: 2, total_tokens: 128, k: 128, n: 128, tile_m: 128, tile_n: 128, tile_k: 128,
            io_dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16, is_tgmm: false, transpose_b: false,
            epilogue_hook: Some(side_canon), hook_sides: Vec::new(),
        };
        assert!(build_tiled_ragged_grouped_gemm_program("bad_sides", bad_moe_sides, 1).is_err());
    }
}
