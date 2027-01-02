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

use crate::ir::{
    BufferId, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, ScalarDType, ScheduleOp,
    Scope, TensorView,
};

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

/// Transpose tiles and the flattened (head, split) coordinate
/// independently in each batch. Peers stay adjacent within a tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SupportPlane {
    pub peers: u32,
    pub longest_first: bool,
}

impl SupportPlane {
    /// Decode a physical CTA into (batch, head, split, tile, peer).
    pub fn project(self, grid: [u32; 3], raw: [u32; 3], splits: u32) -> Option<[u32; 5]> {
        let [width, batches, copies] = grid;
        let [x, batch, z] = raw;
        if x >= width || batch >= batches || z >= copies || self.peers == 0 || splits == 0
            || !width.is_multiple_of(self.peers) || !copies.is_multiple_of(splits)
        {
            return None;
        }
        let tiles = width / self.peers;
        let linear = u64::from(z) * u64::from(tiles) + u64::from(x / self.peers);
        let tile = (linear / u64::from(copies)) as u32;
        let copy = (linear % u64::from(copies)) as u32;
        let tile = if self.longest_first { tiles - 1 - tile } else { tile };
        Some([batch, copy / splits, copy % splits, tile, x % self.peers])
    }
}

impl GridRemap {
    pub const fn support_plane(peers: u32, longest_first: bool) -> SupportPlane {
        SupportPlane { peers, longest_first }
    }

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
    let gx64 = u64::from(gx);
    let gy64 = u64::from(gy);
    let grp64 = u64::from(group_x);
    let linear = u64::from(ry) * gx64 + u64::from(rx);
    let panel_tiles = grp64 * gy64;
    let panel = linear / panel_tiles;
    let rem = linear % panel_tiles;
    let panel_x0 = panel * grp64;
    let panel_w = gx64.saturating_sub(panel_x0).min(grp64).max(1);
    let ly = (rem / panel_w) as u32;
    let lx = (panel_x0 + (rem % panel_w)) as u32;
    (lx, ly)
}

/// A register fragment remains live until the last consumer of its K slice.
/// A is reused across all N panels. B can rotate sooner, at every panel.
/// The final partial panel issues exactly the atoms it owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentStep {
    pub k: u32,
    pub first_n: u32,
    pub count: u32,
    pub a_bank: usize,
    pub b_bank: usize,
}

pub fn product_fragments(tile: rime_cute::TiledMma, panel: std::num::NonZeroU32) -> impl Iterator<Item = FragmentStep> {
    let [_, n, k] = tile.val_reps;
    let panel = panel.get();
    (0..k).flat_map(move |step| {
        (0..n).step_by(panel as usize).map(move |first_n| (step, first_n))
    }).enumerate().map(move |(i, (step, first_n))| FragmentStep {
        k: step, first_n, count: (n - first_n).min(panel),
        a_bank: (step & 1) as usize, b_bank: i & 1,
    })
}

/// Source coordinate driving a [`TileDimMap`] offset along a backing tensor axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TileIndexSource {
    /// Logical grid coordinate `(bx, by, bz)` after [`GridRemap`].
    Grid(GridAxis),
    /// Integer-divided logical grid coordinate `grid[axis] / div` (`div >= 1`), e.g. GQA
    /// `kv_head = q_head / gqa_group`.
    GridDiv { axis: GridAxis, div: u32 },
    /// Modulo logical grid coordinate `grid[axis] % modulus` (`modulus >= 2`), e.g. 2-CTA
    /// cluster peer rank `bx % 2` selecting CTA 0 vs CTA 1 split-B halves across multi-pair grids.
    GridMod { axis: GridAxis, modulus: u32 },
    /// Constant tile-origin offset `step` along the axis (e.g. second alternating 64-row warpgroup
    /// in Hopper 128-row ping-pong at `Grid(X) * 128 + Const * 64`).
    Const,
    /// Loop induction variable at nesting depth `depth` (`0` = outermost loop).
    Loop(u32),
    /// Reversed loop induction variable `trips - 1 - iv` at nesting depth `depth` (reverse scans / BPTT).
    LoopReverse(u32),
}

impl TileIndexSource {
    /// Returns the loop depth for [`Self::Loop`] or [`Self::LoopReverse`], or `None` for grid axes.
    pub const fn loop_depth(self) -> Option<u32> {
        match self {
            Self::Grid(_) | Self::GridDiv { .. } | Self::GridMod { .. } | Self::Const => None,
            Self::Loop(d) | Self::LoopReverse(d) => Some(d),
        }
    }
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

/// Optional logit softcap, causal/window bounds, ragged query bounds, segment IDs (with doc-0
/// exclusion), and per-batch `q_start` offset shared by `OnlineSoftmax` and `SoftmaxPullback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AttentionScoreConfig {
    /// Optional logit softcap (`> 0.0` finite; `0` = disabled): `cap * tanh(scale * QK^T / cap)`
    /// applied AFTER scale and BEFORE additive bias and masking.
    pub softcap_bits: u32,
    /// Enforce causal masking `k <= q_start[b] + q`.
    pub causal: bool,
    /// Optional sliding window left bound: keep `q_pos - k <= window_left` (`w - 1`).
    pub window_left: Option<i32>,
    /// Optional sliding window right bound: keep `k - q_pos <= window_right` (`0` if causal, else `w - 1`).
    pub window_right: Option<i32>,
    /// Optional `(gmem_view_id, axis)` providing global query row origin & bound `Sq`.
    pub q_bounds_from: Option<(BufferId, usize)>,
    /// Optional staged `[tile_q]` i32 query segment IDs (`doc == 0` sees nothing, sink included).
    pub q_seg_view: Option<BufferId>,
    /// Optional staged `[tile_kv]` i32 key/value segment IDs (`doc == 0` never visible).
    pub kv_seg_view: Option<BufferId>,
    /// Optional staged `[1]` i32 per-batch `q_start[b]` offset.
    pub q_start_view: Option<BufferId>,
    /// Optional `[tile_q]` F32 LSE compensation tail (`lse_tail`) for exact backward softmax.
    pub lse_tail_view: Option<BufferId>,
}

impl AttentionScoreConfig {
    fn auxiliary_views(self) -> impl Iterator<Item = BufferId> {
        [self.q_seg_view, self.kv_seg_view, self.q_start_view, self.lse_tail_view].into_iter().flatten()
    }

    pub const fn is_default(&self) -> bool {
        self.softcap_bits == 0
            && !self.causal
            && self.window_left.is_none()
            && self.window_right.is_none()
            && self.q_bounds_from.is_none()
            && self.q_seg_view.is_none()
            && self.kv_seg_view.is_none()
            && self.q_start_view.is_none()
            && self.lse_tail_view.is_none()
    }
}

/// A base-2 log normalizer and the optional residual discarded when it was rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogNormalizer {
    pub value: BufferId,
    pub residual: Option<BufferId>,
}

/// Save reconstructed probabilities for another consumer. Paired row
/// partitions may also publish the transposed gradient to a peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProbabilityStore {
    pub view: BufferId,
    pub tmem: Option<TmemSlicePlacement>,
    pub peer: Option<BufferId>,
    pub turn: FragmentTurn,
}

/// A pullback can reuse a live probability fragment or compute it from
/// logits and the same normalizer used by a stand-alone normalization.
/// With saved probabilities the primary reduction input is dP. Otherwise
/// that input supplies logits and `gradient` supplies dP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbabilityInput {
    Saved(BufferId),
    Recompute {
        gradient: BufferId,
        stats: LogNormalizer,
        scores: Option<ScoreTransform>,
        save: Option<ProbabilityStore>,
    },
}

/// Reduction semantics attached to a [`ScheduleOp::Reduce`] inside a [`TiledProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReduceKind {
    #[default]
    Sum,
    Max,
    OnlineSoftmax {
        p_view: BufferId,
        sum_view: BufferId,
        acc_view: Option<BufferId>,
        mask_view: Option<BufferId>,
        bias_view: Option<BufferId>,
        scale_bits: u32,
        kv_bounds_from: Option<(BufferId, usize)>,
        score_cfg: AttentionScoreConfig,
    },
    /// Base-2 normalization and its pullback. The reduction axis identifies the
    /// varying dimension of the logits, the other dimension indexes statistics.
    Normalize { stats: LogNormalizer, dst_tmem_slice: Option<TmemSlicePlacement> },
    SoftmaxPullback {
        probability: ProbabilityInput,
        output: PullbackOutput,
        dst_tmem_slice: Option<TmemSlicePlacement>,
    },
    /// Post-KV-loop FlashAttention forward finalization anchored on
    /// `ScheduleOp::Reduce { src: acc_unnorm [M, Dv], dst: o_norm [M, Dv], axis: 1 }`:
    /// folds optional finite `sinks_view` (`[1]` per-head or `[M]` per-query) strictly on rows that
    /// saw at least one visible key (`l_keys > 0`), normalizes `O = acc * alpha / l_final`, and
    /// writes `LSE = m_final + ln(l_final)` (`lse_log2 == false`) or `m_final * log2(e) + log2(l_final)`
    /// (`lse_log2 == true`), with `O = 0, LSE = -inf` on rows seeing no key or doc-0.
    FlashSoftmaxFinalize {
        max_view: BufferId,
        sum_view: BufferId,
        stats: LogNormalizer,
        sinks_view: Option<BufferId>,
        q_bounds_from: Option<(BufferId, usize)>,
        lse_log2: bool,
    },
    /// Between Pass 1 and Pass 2 in FlashAttention backward, anchored on
    /// `ScheduleOp::Reduce { src: d_acc [M], dst: vis_total [M], axis: 0 }`:
    /// folds optional finite `sinks_view` (`[1]` or `[M]`) into `vis_total = vis_keys + sink_ok`
    /// (so 1 key + 1 sink never fires the singleton shortcut) and emits `dSinks = -P_sink * D`
    /// (strictly `0.0` on empty/doc-0/OOB-q rows and non-finite sinks; reduced across live `q` into
    /// `[1]` for per-head sinks or stored per-row `[M]` for per-query sinks).
    SinkPullback {
        lse_view: BufferId,
        vis_view: BufferId,
        sinks_view: Option<BufferId>,
        dsinks_view: Option<BufferId>,
        q_bounds_from: Option<(BufferId, usize)>,
        lse_log2: bool,
    },
    RmsNorm {
        weight_view: Option<BufferId>,
        inv_view: Option<BufferId>,
        eps_bits: u32,
    },
    RmsNormBwd {
        x_view: BufferId,
        inv_view: BufferId,
        weight_view: Option<BufferId>,
        dw_view: Option<BufferId>,
    },
    ChunkDecay {
        g_view: Option<BufferId>,
        /// Optional staged `[C]` I32 packed-document start flags (`starts[i] != 0` resets state &
        /// breaks cross-document intra-chunk visibility).
        starts_view: Option<BufferId>,
        /// Optional `(gmem_view_id, seq_axis)` tracking live chunk length `min(C, T - chunk_start)`
        /// on ragged final chunks (`T % C != 0`), so terminal decay reads `g[last_live]` rather
        /// than zero-padded `g[C - 1]`.
        seq_bounds_from: Option<(BufferId, usize)>,
        scale_bits: u32,
        mode: ChunkDecayMode,
        /// `false` = natural-log `exp(g)` (generic tiled recurrence), `true` = base-2 `2^g`
        /// matching production `rime.recurrence_chunk_o` (`schema.rs`).
        base2: bool,
    },
    /// Intra-chunk inclusive prefix sum (`reverse = false`) or reverse suffix sum (`reverse = true`,
    /// backward adjoint of inclusive prefix sum) along axis 0 of `[C]` (`PerHead`) or `[C, Dk]`
    /// (`PerKeyDim`), resetting across document boundaries when `starts_view` (`[C]` I32) is set.
    ChunkCumsum {
        starts_view: Option<BufferId>,
        /// `true` scales by `log2(e)` (forward) or matches base-2 cumsum adjoint (reverse).
        base2: bool,
        reverse: bool,
    },
    /// Exact unit lower-triangular inversion `dst = (I + strict_tril(src))^{-1}` on square
    /// `[C, C]` (`C` power of two `>= 2`) via unconditionally well-conditioned block-Schur doubling.
    UnitLowerTriSolve,
    /// Per-key-dim (KDA) intra-chunk attention / WY score matrix `dst[i, j]`:
    /// `scale * (beta[i]?) * sum_d src[i, d] * k[j, d] * exp(g[i, d] - g[j, d])` for `j < i`
    /// (`strict = true`) or `j <= i` (`strict = false`), respecting optional `starts_view` boundaries.
    PerKeyIntraScores {
        k_view: BufferId,
        g_view: BufferId,
        beta_view: Option<BufferId>,
        starts_view: Option<BufferId>,
        seq_bounds_from: Option<(BufferId, usize)>,
        scale_bits: u32,
        strict: bool,
        base2: bool,
    },
    /// Reverse-mode adjoint of [`Self::PerKeyIntraScores`]: given upstream `src = dS_raw [C, C]`,
    /// computes `dst = dQ_intra [C, Dk]` and auxiliary write `dk_view = dK_intra [C, Dk]`.
    PerKeyIntraGrad {
        q_view: BufferId,
        k_view: BufferId,
        g_view: BufferId,
        beta_view: Option<BufferId>,
        starts_view: Option<BufferId>,
        seq_bounds_from: Option<(BufferId, usize)>,
        dk_view: BufferId,
        scale_bits: u32,
        strict: bool,
        base2: bool,
    },
    /// Row-wise inner product / elementwise product accumulation:
    /// - `per_col = false`: `dst[i] (+)= scale * sum_j (src[i, j] * rhs[i, j])` (`[R, C] -> [R]`)
    /// - `per_col = true`:  `dst[i, j] (+)= scale * (src[i, j] * rhs[i, j])` (`[R, C] -> [R, C]`)
    RowDotSum {
        rhs_view: BufferId,
        scale_bits: u32,
        add_to_dst: bool,
        per_col: bool,
    },
    /// Adds terminal-row (`last_live`, or `C - 1` on full chunks) decay gradients from `K * dK_inter`
    /// (summed across chunk rows) and `H_dec * dH_next` (summed across state columns) onto `src -> dst`.
    TerminalGradAccum {
        k_view: BufferId,
        dk_inter_view: BufferId,
        h_dec_view: BufferId,
        dh_next_view: BufferId,
        starts_view: Option<BufferId>,
        seq_bounds_from: Option<(BufferId, usize)>,
    },
    /// Fused gated RMSNorm epilogue (`Y = (X * rsqrt(mean(X^2) + eps) * weight?) * act(gate)`).
    GatedRmsNorm {
        gate_view: BufferId,
        weight_view: Option<BufferId>,
        inv_view: Option<BufferId>,
        eps_bits: u32,
        activation: GateActivation,
    },
    /// Fused Q/K normalization (`l2_norm`: `rsqrt(sum(x^2) + eps)` else RMSNorm) + optional
    /// NeoX half-split RoPE rotation `(cos_view, sin_view)` on staged `[C, D]` tiles.
    QkNormRope {
        cos_view: Option<BufferId>,
        sin_view: Option<BufferId>,
        eps_bits: u32,
        l2_norm: bool,
    },
}

/// A score tile can be transformed before normalization. Visibility is
/// produced with the row dot product and consumed by the gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScoreTransform {
    pub mask_view: Option<BufferId>,
    pub bias_view: Option<BufferId>,
    pub vis_view: Option<BufferId>,
    pub scale_bits: u32,
    pub kv_bounds_from: Option<(BufferId, usize)>,
    pub score_cfg: AttentionScoreConfig,
    pub lse_log2: bool,
}

/// The row statistic D = sum(P * dP), or P * (dP - D).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PullbackOutput {
    Dot,
    Gradient {
        d_view: BufferId,
        d_out_view: Option<BufferId>,
        dbias_view: Option<BufferId>,
    },
}

impl PullbackOutput {
    pub fn gradient(d_view: BufferId) -> Self {
        Self::Gradient { d_view, d_out_view: None, dbias_view: None }
    }
}

impl ScoreTransform {
    pub fn pullback(
        self, gradient: BufferId, lse: BufferId, output: PullbackOutput, save: Option<BufferId>,
    ) -> ReduceKind {
        ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute {
                gradient, stats: LogNormalizer { value: lse, residual: self.score_cfg.lse_tail_view },
                scores: Some(self),
                save: save.map(|view| ProbabilityStore { view, tmem: None, peer: None, turn: FragmentTurn::Fixed(0) }),
            },
            output, dst_tmem_slice: None,
        }
    }
}

/// A pullback whose scores are transformed by the generic tile
/// program. Ports consumed identically by tensor and scalar backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecomputedPullback {
    pub gradient: BufferId,
    pub stats: LogNormalizer,
    pub save: Option<ProbabilityStore>,
    pub scores: ScoreTransform,
    pub output: PullbackOutput,
}

impl ReduceKind {
    pub fn recomputed(self) -> Option<RecomputedPullback> {
        match self {
            Self::SoftmaxPullback {
                probability: ProbabilityInput::Recompute { gradient, stats, save, scores: Some(scores) },
                output, ..
            } => Some(RecomputedPullback { gradient, stats, save, scores, output }),
            _ => None,
        }
    }

    pub fn probability_store(self) -> Option<ProbabilityStore> {
        match self {
            Self::SoftmaxPullback { probability: ProbabilityInput::Recompute { save, .. }, .. } => save,
            _ => None,
        }
    }

    pub fn normalizer(self) -> Option<LogNormalizer> {
        match self {
            Self::Normalize { stats, .. }
            | Self::SoftmaxPullback { probability: ProbabilityInput::Recompute { stats, .. }, .. } => Some(stats),
            _ => None,
        }
    }

    pub fn probability_operand(self) -> Option<BufferId> {
        match self {
            Self::SoftmaxPullback { probability: ProbabilityInput::Saved(view), .. }
            | Self::SoftmaxPullback { probability: ProbabilityInput::Recompute { gradient: view, .. }, .. } => Some(view),
            _ => None,
        }
    }

    pub fn pullback_writes(self) -> impl Iterator<Item = BufferId> {
        let store = self.probability_store();
        let extra = match self {
            Self::SoftmaxPullback {
                output: PullbackOutput::Dot,
                probability: ProbabilityInput::Recompute { scores: Some(scores), .. }, ..
            } => [scores.vis_view, None],
            Self::SoftmaxPullback { output: PullbackOutput::Gradient { d_out_view, dbias_view, .. }, .. } =>
                [d_out_view, dbias_view],
            _ => [None, None],
        };
        [store.map(|s| s.view), store.and_then(|s| s.peer)].into_iter().chain(extra).flatten()
    }

    pub fn visit_auxiliary_views<E>(
        self,
        mut visit: impl FnMut(BufferId, bool) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut read = |v| visit(v, true);
        match self {
            Self::Sum | Self::Max => {}
            Self::OnlineSoftmax { p_view, sum_view, acc_view, mask_view, bias_view, score_cfg, .. } => {
                read(sum_view)?;
                for id in acc_view
                    .into_iter()
                    .chain(mask_view)
                    .chain(bias_view)
                    .chain(score_cfg.auxiliary_views())
                {
                    read(id)?;
                }
                visit(p_view, false)?;
            }
            Self::Normalize { .. } | Self::SoftmaxPullback { .. } => {
                if let Some(view) = self.probability_operand() {
                    read(view)?;
                }
                if let Some(stats) = self.normalizer() {
                    read(stats.value)?;
                    if let Some(tail) = stats.residual { read(tail)?; }
                }
                if let Self::SoftmaxPullback { probability, output, .. } = self {
                    if let PullbackOutput::Gradient { d_view, .. } = output {
                        read(d_view)?;
                    }
                    if let ProbabilityInput::Recompute { scores: Some(scores), .. } = probability {
                        let cfg = scores.score_cfg;
                        for id in [scores.mask_view, scores.bias_view, cfg.q_seg_view, cfg.kv_seg_view, cfg.q_start_view]
                            .into_iter().flatten()
                        {
                            read(id)?;
                        }
                        if output != PullbackOutput::Dot && let Some(id) = scores.vis_view {
                            read(id)?;
                        }
                    }
                    for id in self.pullback_writes() {
                        visit(id, false)?;
                    }
                }
            }
            Self::FlashSoftmaxFinalize { max_view, sum_view, stats, sinks_view, .. } => {
                for id in [max_view, sum_view].into_iter().chain(sinks_view) {
                    read(id)?;
                }
                visit(stats.value, false)?;
                if let Some(id) = stats.residual { visit(id, false)?; }
            }
            Self::SinkPullback { lse_view, vis_view, sinks_view, dsinks_view, .. } => {
                for id in [lse_view, vis_view].into_iter().chain(sinks_view) {
                    read(id)?;
                }
                if let Some(id) = dsinks_view {
                    visit(id, false)?;
                }
            }
            Self::RmsNorm { weight_view, inv_view, .. } => {
                if let Some(id) = weight_view {
                    read(id)?;
                }
                if let Some(id) = inv_view {
                    visit(id, false)?;
                }
            }
            Self::RmsNormBwd { x_view, inv_view, weight_view, dw_view } => {
                for id in [x_view, inv_view].into_iter().chain(weight_view) {
                    read(id)?;
                }
                if let Some(id) = dw_view {
                    visit(id, false)?;
                }
            }
            Self::ChunkDecay { g_view, starts_view, .. } => {
                for id in g_view.into_iter().chain(starts_view) {
                    read(id)?;
                }
            }
            Self::ChunkCumsum { starts_view, .. } => {
                if let Some(id) = starts_view {
                    read(id)?;
                }
            }
            Self::UnitLowerTriSolve => {}
            Self::PerKeyIntraScores { k_view, g_view, beta_view, starts_view, .. } => {
                for id in [k_view, g_view]
                    .into_iter()
                    .chain(beta_view)
                    .chain(starts_view)
                {
                    read(id)?;
                }
            }
            Self::PerKeyIntraGrad { q_view, k_view, g_view, beta_view, starts_view, dk_view, .. } => {
                for id in [q_view, k_view, g_view]
                    .into_iter()
                    .chain(beta_view)
                    .chain(starts_view)
                {
                    read(id)?;
                }
                visit(dk_view, false)?;
            }
            Self::RowDotSum { rhs_view, .. } => read(rhs_view)?,
            Self::TerminalGradAccum { k_view, dk_inter_view, h_dec_view, dh_next_view, starts_view, .. } => {
                for id in [k_view, dk_inter_view, h_dec_view, dh_next_view]
                    .into_iter()
                    .chain(starts_view)
                {
                    read(id)?;
                }
            }
            Self::GatedRmsNorm { gate_view, weight_view, inv_view, .. } => {
                read(gate_view)?;
                if let Some(id) = weight_view {
                    read(id)?;
                }
                if let Some(id) = inv_view {
                    visit(id, false)?;
                }
            }
            Self::QkNormRope { cos_view, sin_view, .. } => {
                for id in cos_view.into_iter().chain(sin_view) {
                    read(id)?;
                }
            }
        }
        Ok(())
    }
}

/// Gate activation for [`ReduceKind::GatedRmsNorm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

/// Pointwise binary operator override for [`TileOpAttachment::ElementwiseOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementwiseBinOp {
    Add,
    Sub,
    Mul,
}

/// Decay / causal masking mode for [`ReduceKind::ChunkDecay`] in chunked linear & gated recurrences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkDecayMode {
    /// `dst[i, j] = (j <= i) ? src[i, j] * scale * exp(g[i] - g[j]) : 0.0` on `[C, C]`.
    CausalIntra,
    /// `dst[i, j] = (j < i) ? src[i, j] * scale * exp(g[i] - g[j]) : 0.0` on `[C, C]`.
    StrictCausalIntra,
    /// `dst[i, d] = src[i, d] * scale * exp(g[i])` (1D `g`) or `exp(g[i, d])` (2D `g`) on `[C, D]`.
    RowForward,
    /// `dst[i, d] = src[i, d] * scale * g[i]` (plain row scaling without `exp`, e.g. write gate `beta`).
    RowScale,
    /// `dst[j, d] = src[j, d] * scale * exp(g[C - 1] - g[j])` (1D or 2D `g`) on `[C, D]`.
    RowToTerminal,
    /// `dst[r, c] = src[r, c] * scale * exp(g[C - 1])` (1D `g`) or `exp(g[C - 1, r])` (2D `g`) on `[Dk, Dv]`.
    TileTerminal,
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
    /// One triangle owns both destinations. Accumulation reads each destination's own prior value.
    SymmetricMirror { acc_in: Option<BufferId> },
}

/// Logical per-output layout & reduction mode for [`TileOpAttachment::RowProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowOutputKind {
    /// `[R, C]` elementwise output (consumes 1 program output).
    Row,
    /// `[R, parts * C]` packed elementwise output (`parts >= 1`, consumes `parts` program outputs).
    Parted { parts: u16 },
    /// `[R, count]` per-row FP32 CTA-reduced output (`count >= 1`, consumes `count` program outputs).
    RowSums { count: u16 },
    /// Rank-1 `[R]` scalar per-row FP32 CTA-reduced output (consumes 1 program output).
    RowSumScalar,
    /// Persistent per-CTA `[G, C]` FP32 column-partial sum output (`dim 0` constrained to
    /// `MultipleOf(period)` on the first `ColPartial`, `EqRetDim` on subsequent ones).
    ColPartial { period: u32 },
}

/// Reduction / normalization kernel mode for [`TileOpAttachment::RowReduceProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowReduceMode {
    Sum,
    Max,
    Mean,
    RmsNorm { eps_bits: u32 },
    LayerNorm { eps_bits: u32 },
    Softmax,
}

/// Rank-1 `[R]` F32 statistic outputs emitted by [`TileOpAttachment::RowReduceProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RowReduceStats {
    #[default]
    None,
    /// One `[R]` F32 stat: `msq` (RmsNorm/LayerNorm), `sum` (Softmax), or `red0` (Sum/Max/Mean).
    Primary,
    /// Two `[R]` F32 stats for LayerNorm: `mean` then `msq` (`var + eps`).
    MeanAndMsq,
    /// One `[R]` F32 stat: `inv_std` (for stats-only RMSNorm).
    InvStd,
    /// Two `[R]` F32 stats: `inv_std` then `msq` (for stats-only RMSNorm with `emit_msq`).
    InvStdAndMsq,
}

impl RowReduceStats {
    pub const fn count(self) -> usize {
        match self {
            Self::None => 0,
            Self::Primary | Self::InvStd => 1,
            Self::MeanAndMsq | Self::InvStdAndMsq => 2,
        }
    }
}

/// Dimensional layout of a kernel GMEM input view in [`RowReduceProgramConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowInputAxis {
    /// C contiguous elements for each of the `parts` independently indexed streams.
    Parted { parts: u16 },
    Elem2D,
    Col1D,
    Row1D,
}

pub use crate::physical_layout::{
    PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember, TmemColumnLayout,
    TmemSlicePlacement,
};

/// Region of an indexed tile participating in a row reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileMask {
    Full,
    LowerTriangle,
    LowerBand { width: u32 },
}

/// Iteration walk order for [`LoopDomain`] attached to `ScheduleOp::LoopStart`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopWalkOrder {
    Forward,
    CyclicFull,
    ReverseCausal,
}

/// Physical indices for an iteration. Several lanes may refer to one
/// element, and several logical groups may share one operand slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IterationAxes {
    pub tile_rows: u32,
    pub packed: u32,
    pub group: u32,
    pub walk_columns: bool,
    pub max_tiles: u32,
    pub mask: TileMask,
}

/// Staging of a streamed contraction. A pass can revisit the same
/// logical range. Peer blocks partition inputs along matrix axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamWindow {
    pub stages: u32,
    pub passes: u32,
    pub peers: u32,
    pub resident_rows: u32,
    pub reuse_right_panel: bool,
}

/// Runtime-parametric loop iteration domain attached to `ScheduleOp::LoopStart`.
/// Separates accepted iteration `ordinal` (ring slot, parity, first-accum predicate) from
/// physical token `origin` (masking, RoPE, stats, TMA coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopDomain {
    pub axes: IterationAxes,
    pub stream: Option<StreamWindow>,
    pub walk_order: LoopWalkOrder,
    pub tile_step: u32,
    /// True when trip count and origins derive from runtime sequence/mask bounds.
    pub runtime_bounded: bool,
    /// Empty physical tiles do not advance the accepted ordinal.
    pub sparse: Option<SparseTraversal>,
    /// True when a 2-WG (256-thread) consumer role ping-pongs even/odd accepted tiles across
    /// `WG0` (`lp % 2 == 0`) and `WG1` (`lp % 2 == 1`) with 1-tile-ahead score lookahead.
    pub ping_pong_wgs: bool,
}

/// A fragment can be placed statically or alternate by accepted loop ordinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FragmentTurn {
    Fixed(u8),
    Alternating,
}

/// The endpoints supply the memory spaces, scalar types, swizzles and fragment extent.
/// Only the non-identity coordinate/value transformation belongs to the edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FragmentMap {
    Identity,
    Transpose,
    RowXor,
    SplitRows { second: BufferId },
    InterleaveRows { offset: u32 },
    Negate { normalize_infinity: bool },
}

/// Sparse traversal publishes accepted physical coordinates through the named ring.
/// A handoff through the compute issuer needs both completion tokens on the empty path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SparseTraversal {
    pub ring: crate::ir::RingId,
    pub completion: Option<[crate::ir::BarrierId; 2]>,
}

/// Physical scale order selected by the consumer of a block-scaled tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleLayout {
    Linear,
    Tile128x4,
}

impl ScaleLayout {
    pub const ROWS: u32 = 128;
    pub const BLOCKS: u32 = 4;
    pub const LINES: u32 = 32;
    pub const LINE_BYTES: u32 = Self::ROWS / Self::LINES * Self::BLOCKS;

    pub const fn tiled_shape(rows: u64, blocks: u64) -> [u64; 4] {
        [rows.div_ceil(Self::ROWS as u64), blocks.div_ceil(Self::BLOCKS as u64),
         Self::LINES as u64, Self::LINE_BYTES as u64]
    }
}

/// Typed per-op semantic enrichment layered onto `KernelSchedule.ops[op_idx]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileOpAttachment {
    /// Override reduction semantics on `ScheduleOp::Reduce`.
    Reduce(ReduceKind),
    /// Override operand transpose flags on `ScheduleOp::Product` (`lhs^T` and/or `rhs^T`).
    Product { transpose_lhs: bool, transpose_rhs: bool },
    /// Extended `ScheduleOp::Product` options supporting loop-carried in-place TMEM/register
    /// accumulation (`accumulate_after_first`: clear on `lp0 == 0`, accumulate on `lp0 > 0`) and
    /// deferred MMA completion wait (`defer_wait`: wait flushed before drain/loop exit/release).
    ProductAccum {
        transpose_lhs: bool,
        transpose_rhs: bool,
        accumulate_after_first: bool,
        defer_wait: bool,
    },
    /// Attaches a rolling multi-stage ring cursor (`slot = lp % stages`, parity flipping on wrap)
    /// driven by enclosing loop depth `loop_depth` onto a `RingAcquire`/`RingRelease`/`AsyncCopy`/
    /// `BarrierArrive`/`BarrierWait` op without unrolling the loop.
    RingCycle { loop_depth: u8 },
    /// Requests native hardware TMA (`cp.async.bulk.tensor.{2d,3d,4d}`) on `ScheduleOp::AsyncCopy`,
    /// binding the GMEM operand as a `FormalParamRole::TmaInput`/`TmaOutput` descriptor with
    /// derived `FormalTmaExpectation` swizzle matching its SMEM consumer, optionally cycling across
    /// ring stages via `ring_cycle_depth` (`Some(depth)`).
    /// When `defer_wait = true` on an `Smem -> Gmem` store/reduce, emits `cp.async.bulk.commit_group`
    /// without waiting so multiple independent panels overlap until retired by [`Self::TmaBulkWait`].
    TmaTransfer {
        ring_cycle_depth: Option<u8>,
        drain: DrainMode,
        defer_wait: bool,
    },
    /// Typed TMA bulk-group wait attached to `ScheduleOp::ProxyFence`: executes
    /// `cp.async.bulk.wait_group.read {read_remaining};` on the same issuing elected lane as
    /// preceding deferred [`Self::TmaTransfer`] bulk stores/reductions, releasing completed source
    /// SMEM panels in FIFO order (`3, 2, 1, 0`).
    TmaBulkWait { read_remaining: u8 },
    /// Lowers `ScheduleOp::BarrierArrive` via Blackwell `tcgen05.commit` on the same elected MMA
    /// issuer lane (optionally cluster-multicast for `cta_group == 2` or `multicast_mask != 0`)
    /// instead of emitting a duplicate ordinary `mbarrier.arrive`.
    TcgenCommit {
        /// `0` = inherit kernel `cta_group`, else explicit `1` or `2`.
        cta_group: u8,
        /// Optional explicit cluster multicast bitmask (`0` = local or pair mask when `cta_group == 2`).
        multicast_mask: u16,
    },
    /// Explicit physical TMEM sub-column slice placement and layout (`Contiguous` or
    /// `GappedHalfK`) attached to TMEM `AsyncCopy` (`src` = drain, `dst` = stage) or `Product`
    /// (`src` = TS-A TMEM `lhs`, `dst` = TMEM `acc`, optional `product_flags` = `(tl, tr, acc_after_first, defer_wait)`).
    TmemSliceSpec {
        src: Option<TmemSlicePlacement>,
        dst: Option<TmemSlicePlacement>,
        product_flags: Option<(bool, bool, bool, bool)>,
    },
    /// Override drain semantics on `AsyncCopy`, `Product`, `Reduce`, `ScanStep`, or `Elementwise`.
    Drain(DrainMode),
    /// Attach a canonical `rime_ptx::codegen::hooks::Program` expression to `ScheduleOp::Elementwise`.
    Hook { program_canonical: String },
    /// Row-wise masking on `ScheduleOp::Elementwise { inputs: [data, row_mask], output }`:
    /// for each row `r` of a rank-2 `[R, C]` tile `data` where `row_mask[r] == 0` (`I32[R]`),
    /// writes exact zero; otherwise preserves `data[r, c]`. Used to sanitize doc-0 padding rows
    /// in staged buffers before contractions so `NaN` payloads cannot poison live rows via `0 * NaN`.
    ZeroMaskedRows,
    /// [slot, column] values and one I32 destination per slot. The
    /// token result has independent capacity and is initialized to zero.
    IndexedAdd { divisor: u32 },
    /// One scale per contiguous row block and one E4M3 byte per value.
    BlockQuantize { scales: BufferId, block: u32, layout: ScaleLayout },
    /// Override binary operator (`Add`/`Sub`/`Mul`) on `ScheduleOp::Elementwise`.
    ElementwiseOp(ElementwiseBinOp),
    /// Dynamic ragged grouped MoE GEMM (`GMM` / `TGMM`) lowered over contiguous packed token
    /// activations with per-expert `group_sizes [E]` (`I32`) offsets and optional fused Hook epilogue.
    RaggedGroupedGemm {
        group_sizes_view: BufferId,
        is_tgmm: bool,
        transpose_b: bool,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        epilogue_hook: Option<String>,
    },
    /// Unified row-wise `[R, C]` element program attached to `ScheduleOp::Elementwise`, carrying
    /// a canonical `hooks::Program`, typed per-output layout/reduction kinds, `accurate` / `uses_pdl`
    /// flags, target `min_cta_per_sm` occupancy hint, and symbolic `row_width_hint`.
    RowProgram {
        program_canonical: String,
        outputs: Vec<(BufferId, RowOutputKind)>,
        accurate: bool,
        uses_pdl: bool,
        min_cta_per_sm: u32,
        row_width_hint: u32,
    },
    /// Unified multi-pass row-wise `[R, C]` pre-program -> row reduction/normalization ->
    /// post-program attached to `ScheduleOp::Elementwise` (`rime.row_chain` reduction modes).
    RowReduceProgram {
        pre_program: String,
        /// Maps each side of `pre_program` to an input view in `ScheduleOp::Elementwise::inputs`.
        pre_side_views: Vec<BufferId>,
        post_program: String,
        /// Maps each side of `post_program` to an input view in `ScheduleOp::Elementwise::inputs`.
        post_side_views: Vec<BufferId>,
        reduce: RowReduceMode,
        /// Maps each auxiliary output view to `(is_post, prog_out_idx)`.
        aux_sources: Vec<(bool, u16)>,
        /// Optional SMEM single-load staging capacity in FP32 elements (`0` = stream only).
        stage_cap_elems: u32,
        /// All output GMEM views (`[primary_out?, aux0.., stat_outs.., fp8_scale?]`).
        outputs: Vec<BufferId>,
        /// When true, appends a runtime `p_eps: F32` scalar parameter instead of baking `eps_bits`.
        runtime_eps: bool,
        /// Rank-1 `[R]` F32 row statistics emitted after row outputs.
        stat_outputs: RowReduceStats,
        /// When true, assigns one 32-lane warp per row (`grid.x = ceil(R / warps_per_block)`),
        /// using warp-only shuffle reductions with zero SMEM and zero CTA barriers.
        warp_per_row: bool,
        /// Optional rank-1 `[R]` F32 input view supplying the Pass-1 reduction sum directly.
        precomputed_sum_view: Option<BufferId>,
        /// When true, runs an FP8 E4M3 absmax + quantize Pass 2 writing `outputs[0]` (`F8E4M3Fn`)
        /// and trailing `[R]` F32 absmax scale output.
        fp8_scale_output: bool,
        accurate: bool,
        uses_pdl: bool,
        min_cta_per_sm: u32,
        row_width_hint: u32,
    },
    /// Unified persistent grid-stride 1- or 2-pass row-reduction + column-partial program
    /// Pass 2 reads every sum (the first two lane slots are reserved for statistics), then
    /// the column count and its reciprocal, then any carried values in the register pass.
    /// (`pass1_program` -> `num_row_reds` sum reductions -> `pass2_program` / optional
    /// `single_reg_pass2_program`) supporting arbitrary `RowOutputKind` outputs including
    /// persistent per-CTA `ColPartial { period }` accumulators in registers, SMEM, or GMEM.
    RowPersistentReduce {
        pass1_program: String,
        pass1_side_views: Vec<BufferId>,
        pass2_program: String,
        pass2_side_views: Vec<BufferId>,
        single_reg_pass2_program: String,
        single_reg_pass2_side_views: Vec<BufferId>,
        num_row_reds: u8,
        carried_count: u8,
        outputs: Vec<(BufferId, RowOutputKind)>,
        stage_smem_bytes: u32,
        warp_per_row: bool,
        single_reg_eligible: bool,
        single_reg_col_align: u32,
        wpr_multi_elems: u8,
        accurate: bool,
        uses_pdl: bool,
        min_cta_per_sm: u32,
        row_width_hint: u32,
    },
    /// Marks a GMEM `AsyncCopy` or `Elementwise` op whose tile origin may exceed `global_shape`
    /// on non-participating grid coordinates (e.g. cluster-padded grid dims or narrower outputs):
    /// the backend MUST predicate OOB tiles and enforce per-element bounds (`views_needing_tail_bounds`).
    PredicatedOob,
    /// Persistent multi-wave outer loop (`depth == 0`) mapping physical CTA workers
    /// `0 .. grid[0] / unit_ctas` across `tiles_m * tiles_n` logical output tiles using exact
    /// 2D L2-swizzled paneling (`group_x`), setting `%r_bx = tile_m * unit_ctas + peer_rank` and
    /// `%r_by = tile_n` each wave and continuously advancing enclosed `RingCycle` cursors
    /// (`global_step = wave * k_tiles + inner_k`) without draining rings or reallocating TMEM.
    PersistentTileLoop {
        tiles_m: u32,
        tiles_n: u32,
        group_x: u32,
        unit_ctas: u32,
        k_tiles: u64,
    },
    /// Runtime-parametric loop iteration domain attached to `ScheduleOp::LoopStart`.
    LoopDomain(LoopDomain),
    FragmentCopy {
        map: FragmentMap,
        tmem_slice: Option<TmemSlicePlacement>,
    },
    /// Loop-carried reuse barrier wait (`ord >= 1`) hoisted to execute immediately before the
    /// enclosing role's operation that writes `before_view` (preserving overlap across iterations).
    LoopReuseWait {
        loop_depth: u8,
        before_view: BufferId,
    },
    /// Restricts execution of an op inside a multi-warpgroup role (`threads >= 256`) to a single
    /// 128-thread warpgroup index (`wg`), optionally wrapping another [`TileOpAttachment`].
    SubWg {
        wg: u8,
        inner: Option<Box<TileOpAttachment>>,
    },
    /// Binds one logical GMEM `alias` view onto a canonical `backing` GMEM view's ABI parameter
    /// and TMA descriptor (allowing multiple tiled windows over one tensor, e.g. Hopper 2-WG
    /// ping-pong `WG0 [0..64)` + `WG1 [64..128)` sharing one `A` and one `C`), optionally
    /// wrapping another [`TileOpAttachment`].
    SharedBacking {
        alias: BufferId,
        backing: BufferId,
        inner: Option<Box<TileOpAttachment>>,
    },
}

/// Operand orientation and the lifetime of the accumulator. This is the
/// semantic part of a product, independent of its scratch placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProductOptions {
    pub transpose_lhs: bool,
    pub transpose_rhs: bool,
    pub accumulate_after_first: bool,
    pub defer_wait: bool,
}

impl ProductOptions {
    pub fn from_attachment(attachment: Option<&TileOpAttachment>) -> Self {
        match attachment.and_then(TileOpAttachment::unwrap_wrappers) {
            Some(TileOpAttachment::Product { transpose_lhs, transpose_rhs }) => Self {
                transpose_lhs: *transpose_lhs, transpose_rhs: *transpose_rhs, ..Self::default()
            },
            Some(TileOpAttachment::ProductAccum {
                transpose_lhs, transpose_rhs, accumulate_after_first, defer_wait,
            } | TileOpAttachment::TmemSliceSpec {
                product_flags: Some((transpose_lhs, transpose_rhs, accumulate_after_first, defer_wait)), ..
            }) => Self {
                transpose_lhs: *transpose_lhs, transpose_rhs: *transpose_rhs,
                accumulate_after_first: *accumulate_after_first, defer_wait: *defer_wait,
            },
            _ => Self::default(),
        }
    }
}

/// A product and its exact position in the schedule. The consumer can
/// resolve dependencies by view identity even when the shapes coincide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProductTile {
    pub op: usize,
    pub lhs: BufferId,
    pub rhs: BufferId,
    pub acc: BufferId,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub role: crate::ir::RoleId,
    pub cta_group: u8,
    pub options: ProductOptions,
}

impl TileOpAttachment {
    /// A split transfer initializes two disjoint SMEM backing regions.
    pub fn second_panel(&self) -> Option<BufferId> {
        match self.unwrap_wrappers()? {
            Self::FragmentCopy { map: FragmentMap::SplitRows { second }, .. } => Some(*second),
            _ => None,
        }
    }

    /// Returns the optional warpgroup index restricting this op inside a multi-WG role.
    pub fn sub_wg(&self) -> Option<u8> {
        match self {
            Self::SubWg { wg, .. } => Some(*wg),
            Self::SharedBacking { inner: Some(i), .. } => i.sub_wg(),
            _ => None,
        }
    }

    /// Unwraps [`Self::SubWg`] and [`Self::SharedBacking`] wrappers to the underlying semantic
    /// attachment (`None` for a bare wrapper).
    pub fn unwrap_wrappers(&self) -> Option<&Self> {
        match self {
            Self::SubWg { inner, .. } | Self::SharedBacking { inner, .. } => {
                inner.as_deref().and_then(Self::unwrap_wrappers)
            }
            other => Some(other),
        }
    }

    /// Visits all `(alias, backing)` GMEM view-sharing bindings wrapped in this attachment.
    pub fn visit_shared_backing(&self, mut f: impl FnMut(BufferId, BufferId)) {
        let mut cur = Some(self);
        while let Some(att) = cur {
            match att {
                Self::SharedBacking { alias, backing, inner } => {
                    f(*alias, *backing);
                    cur = inner.as_deref();
                }
                Self::SubWg { inner, .. } => cur = inner.as_deref(),
                _ => break,
            }
        }
    }
}

pub use crate::work_domain::{PersistentGrid, TileWorkItem, WorkDomain, WorkPartitionMode, persistent_work_candidates};

/// Complete device-agnostic tiled kernel program consumed by BOTH [`NvidiaPtxLowerer`] and
/// [`MosaicTpuLowerer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledProgram {
    pub schedule: KernelSchedule,
    pub grid_remap: GridRemap,
    pub tile_maps: Vec<ViewTileMap>,
    pub op_attachments: BTreeMap<usize, TileOpAttachment>,
    /// Optional explicit physical shared-memory overlay layout, resolved and lifetime-checked into
    /// [`crate::ir::ScheduleAccessPlan`] without modifying Aeneas-verified `KernelSchedule`.
    pub physical_layout: Option<PhysicalSmemLayout>,
}

impl TiledProgram {
    pub fn product_options(&self, op: usize) -> ProductOptions {
        ProductOptions::from_attachment(self.op_attachments.get(&op))
    }

    pub fn product(&self, op: usize) -> Option<ProductTile> {
        let ScheduleOp::Product { lhs, rhs, acc, m, n, k, role, cta_group } = *self.schedule.ops.get(op)? else {
            return None;
        };
        Some(ProductTile { op, lhs, rhs, acc, m, n, k, role, cta_group, options: self.product_options(op) })
    }

    pub fn products(&self) -> impl DoubleEndedIterator<Item = ProductTile> + '_ {
        (0..self.schedule.ops.len()).filter_map(|op| self.product(op))
    }

    /// Match a score product, normalization and output product by data
    /// dependencies, including the rescaled running accumulator. An
    /// unrelated product can be interleaved anywhere in this sequence.
    pub fn online_products(&self) -> impl Iterator<Item = [ProductTile; 2]> + '_ {
        self.schedule.ops.iter().enumerate().filter_map(|(i, op)| {
            let ScheduleOp::Reduce { src, axis: 1, .. } = op else { return None };
            let TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
                p_view, acc_view: Some(state), ..
            }) = self.op_attachment(i)? else { return None };
            let writes = |at, view| {
                let mut written = false;
                self.visit_writes(at, |v, _| written |= v == view);
                written
            };
            let logits = self.product((0..i).rev().find(|&at| writes(at, *src))?)?;
            let weighted = (i + 1..self.schedule.ops.len())
                .take_while(|&at| !writes(at, *p_view) && !writes(at, *state))
                .filter_map(|at| self.product(at)).find(|p| p.lhs == *p_view)?;
            let consume = (weighted.op + 1..self.schedule.ops.len())
                .find(|&at| writes(at, *state) || writes(at, weighted.acc))?;
            let carries = matches!(self.schedule.ops[consume],
                ScheduleOp::ScanStep { input, state: dst, .. } if input == weighted.acc && dst == *state);
            (carries && logits.m == weighted.m && logits.n == weighted.k).then_some([logits, weighted])
        })
    }

    /// Consecutive products folded into a single accumulator by scan
    /// edges. The first term initializes the accumulator. A new producer
    /// of the state or any other operation terminates the fused range.
    pub fn product_sum(&self, first: usize) -> impl Iterator<Item = ProductTile> + '_ {
        let mut state = None;
        let mut index = first;
        std::iter::from_fn(move || {
            let term = self.product(index)?;
            if let Some((acc, m, n, role)) = state {
                let ScheduleOp::ScanStep { state, input, output, .. } = *self.schedule.ops.get(index + 1)? else {
                    return None;
                };
                if acc != state || state != output || term.acc != input || (term.m, term.n, term.role) != (m, n, role) {
                    return None;
                }
                index += 2;
            } else {
                state = Some((term.acc, term.m, term.n, term.role));
                index += 1;
            }
            Some(term)
        })
    }

    /// Wraps a plain single-tile [`KernelSchedule`] with identity remap and no tile maps or
    /// attachments so single-tile and multi-tile lowering share ONE unified pipeline.
    pub fn single_tile(schedule: KernelSchedule) -> Self {
        Self {
            schedule,
            grid_remap: GridRemap::Identity,
            tile_maps: Vec::new(),
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        }
    }

    /// Attaches an explicit lifetime-checked [`PhysicalSmemLayout`] to this program.
    pub fn with_physical_layout(mut self, layout: PhysicalSmemLayout) -> Self {
        self.physical_layout = Some(layout);
        self
    }

    /// Binds GMEM `alias` view onto canonical `backing` GMEM view's ABI slot / TMA descriptor
    /// without altering `TiledProgram`'s public struct fields.
    pub fn with_shared_backing(mut self, alias: BufferId, backing: BufferId) -> Self {
        let anchor = self
            .schedule
            .ops
            .iter()
            .position(|op| match op {
                ScheduleOp::AsyncCopy { src, dst, .. } => *src == alias || *dst == alias,
                ScheduleOp::GenericStore { dst, .. } => *dst == alias,
                ScheduleOp::Reduce { src, dst, .. } => *src == alias || *dst == alias,
                ScheduleOp::Product { lhs, rhs, acc, .. } => {
                    *lhs == alias || *rhs == alias || *acc == alias
                }
                ScheduleOp::ScanStep { state, input, output, .. } => {
                    *state == alias || *input == alias || *output == alias
                }
                ScheduleOp::Elementwise { inputs, output, .. } => {
                    *output == alias || inputs.contains(&alias)
                }
                _ => false,
            })
            .unwrap_or(0);
        let prev = self.op_attachments.remove(&anchor).map(Box::new);
        self.op_attachments.insert(
            anchor,
            TileOpAttachment::SharedBacking { alias, backing, inner: prev },
        );
        self
    }

    /// Returns the optional warpgroup index restricting `ops[idx]` inside a multi-WG role.
    pub fn op_sub_wg(&self, idx: usize) -> Option<u8> {
        self.op_attachments.get(&idx).and_then(TileOpAttachment::sub_wg)
    }

    /// Returns the semantic attachment on `ops[idx]`, unwrapping [`TileOpAttachment::SubWg`] and
    /// [`TileOpAttachment::SharedBacking`].
    pub fn op_attachment(&self, idx: usize) -> Option<&TileOpAttachment> {
        self.op_attachments.get(&idx).and_then(TileOpAttachment::unwrap_wrappers)
    }

    /// Collects all validated `(alias_view -> backing_view)` GMEM view-sharing bindings declared
    /// via [`TileOpAttachment::SharedBacking`], rejecting conflicting bindings for the same alias.
    pub fn shared_backing_map(&self) -> Result<BTreeMap<BufferId, BufferId>, TiledProgramError> {
        let mut out = BTreeMap::new();
        let mut conflict: Option<(BufferId, BufferId, BufferId)> = None;
        for att in self.op_attachments.values() {
            att.visit_shared_backing(|alias, backing| {
                if let Some(&prev) = out.get(&alias) {
                    if prev != backing {
                        conflict = Some((alias, prev, backing));
                    }
                } else {
                    out.insert(alias, backing);
                }
            });
        }
        if let Some((alias, prev, backing)) = conflict {
            return Err(TiledProgramError::InvalidAlias {
                output: alias,
                input: backing,
                detail: format!("conflicting shared_backing for view {alias}: {prev} vs {backing}"),
            });
        }
        Ok(out)
    }

    // A reduction can expose more than its named destination. Track all writes
    // for output ownership, including scan carry and auxiliary statistics.
    pub fn visit_writes(&self, idx: usize, mut write: impl FnMut(BufferId, DrainMode)) {
        let attachment = self.op_attachment(idx);
        let mode = match attachment {
            Some(TileOpAttachment::Drain(mode)) | Some(TileOpAttachment::TmaTransfer { drain: mode, .. }) => *mode,
            _ => DrainMode::Store,
        };
        match self.schedule.ops[idx] {
            ScheduleOp::GenericStore { dst, .. } | ScheduleOp::AsyncCopy { dst, .. } => {
                write(dst, mode);
                if let Some(second) = attachment.and_then(TileOpAttachment::second_panel) {
                    write(second, mode);
                }
            }
            ScheduleOp::Product { acc, .. } => write(acc, mode),
            ScheduleOp::Elementwise { output, .. } => match attachment {
                Some(TileOpAttachment::IndexedAdd { .. }) => write(output, DrainMode::ReduceAdd),
                Some(TileOpAttachment::BlockQuantize { scales, .. }) => {
                    write(output, mode);
                    write(*scales, mode);
                }
                Some(TileOpAttachment::RowProgram { outputs, .. })
                | Some(TileOpAttachment::RowPersistentReduce { outputs, .. }) => {
                    for &(oid, _) in outputs {
                        write(oid, mode);
                    }
                }
                Some(TileOpAttachment::RowReduceProgram { outputs, .. }) => {
                    for &oid in outputs {
                        write(oid, mode);
                    }
                }
                _ => write(output, mode),
            },
            ScheduleOp::ScanStep { state, output, .. } => {
                write(state, DrainMode::Store);
                write(output, mode);
            }
            ScheduleOp::Reduce { dst, .. } => {
                write(dst, mode);
                if let Some(TileOpAttachment::Reduce(kind)) = attachment {
                    let mut aux = |id| write(id, DrainMode::Store);
                    match *kind {
                        ReduceKind::OnlineSoftmax { p_view, sum_view, acc_view, .. } => {
                            [p_view, sum_view].into_iter().chain(acc_view).for_each(aux);
                        }
                        ReduceKind::FlashSoftmaxFinalize { stats, .. } => {
                            aux(stats.value);
                            stats.residual.into_iter().for_each(aux);
                        }
                        ReduceKind::SinkPullback { dsinks_view, .. } => dsinks_view.into_iter().for_each(aux),
                        ReduceKind::RmsNorm { inv_view, .. }
                        | ReduceKind::GatedRmsNorm { inv_view, .. } => inv_view.into_iter().for_each(aux),
                        ReduceKind::RmsNormBwd { dw_view, .. } => dw_view.into_iter().for_each(aux),
                        ReduceKind::PerKeyIntraGrad { dk_view, .. } => aux(dk_view),
                        ReduceKind::SoftmaxPullback { .. } => kind.pullback_writes().for_each(aux),
                        ReduceKind::Sum
                        | ReduceKind::Max
                        | ReduceKind::Normalize { .. }
                        | ReduceKind::ChunkDecay { .. }
                        | ReduceKind::ChunkCumsum { .. }
                        | ReduceKind::UnitLowerTriSolve
                        | ReduceKind::PerKeyIntraScores { .. }
                        | ReduceKind::RowDotSum { .. }
                        | ReduceKind::TerminalGradAccum { .. }
                        | ReduceKind::QkNormRope { .. } => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Move a pointwise epilogue onto a staged output's final store. Side operands
    /// refer to existing input views in program order. A collective reduction must
    /// finish across CTAs before any nonlinear epilogue can be applied.
    pub fn with_output_hook(
        mut self,
        output: BufferId,
        sides: &[BufferId],
        program_canonical: String,
    ) -> Result<Self, TiledProgramError> {
        let Some(view) = self.schedule.views.iter().find(|view| view.id == output
            && view.space == MemorySpace::Gmem && view.is_output)
        else {
            return Err(TiledProgramError::InvalidTileMapView(output));
        };
        let mut writers = crate::ir::collect_live_op_indices(&self.schedule.ops)
            .into_iter().filter(|&idx| {
                let mut writes = false;
                self.visit_writes(idx, |id, _| writes |= id == output);
                writes
            });
        let op_idx = writers.next().ok_or(TiledProgramError::InvalidTileMapView(output))?;
        let (src, role) = match self.schedule.ops[op_idx] {
            ScheduleOp::AsyncCopy { src, role, bytes, ring: None, multicast_mask: 0, .. }
                if bytes == view.bytes() && writers.next().is_none()
                    && matches!(self.op_attachments.get(&op_idx),
                        None | Some(TileOpAttachment::Drain(DrainMode::Store))) => (src, role),
            _ => return Err(TiledProgramError::InvalidAttachment {
                op_idx,
                detail: "output hook needs one disjoint full-tile store".into(),
            }),
        };
        let mut inputs = vec![src];
        inputs.extend_from_slice(sides);
        self.schedule.ops[op_idx] = ScheduleOp::elementwise(inputs, output, role);
        self.op_attachments.insert(op_idx, TileOpAttachment::Hook { program_canonical });
        validate_tiled_program(&self)?;
        Ok(self)
    }

    /// Make outer-held ring inputs which become loop state use one stable address.
    /// The preheader copy reads the slot while it is owned, then writes the same
    /// view's base. Later laps see the preceding lap's writes. Revalidate the
    /// resulting operations so every backend sees the same offsets and lifetimes.
    pub fn prepare_access<E>(
        active: &mut std::borrow::Cow<'_, Self>,
        caps: crate::ir::TargetCapabilities,
        verify_error: fn(crate::verify::VerifyFailure) -> E,
        contract_error: fn(crate::ir::ScheduleContractError) -> E,
    ) -> Result<(crate::verify::VerifiedReport, crate::ir::ScheduleAccessPlan), E> {
        let verify = |program: &Self| {
            // Keep Aeneas-extracted `verify_schedule` intact while separating logical vs physical
            // SMEM accounting when an explicit lifetime-checked `PhysicalSmemLayout` is attached:
            // preserve every per-ring and per-view target limit, check the resolved physical extent
            // against `caps.max_smem_bytes`, and report that exact physical extent downstream.
            let (mut report, plan) = if let Some(ref phys) = program.physical_layout {
                for r in &program.schedule.rings {
                    if r.space == MemorySpace::Smem {
                        let rb = r
                            .bytes_per_stage
                            .checked_mul(u64::from(r.stages))
                            .ok_or_else(|| verify_error(crate::verify::VerifyFailure::SmemExceedsTarget))?;
                        if rb > caps.max_smem_bytes {
                            return Err(verify_error(crate::verify::VerifyFailure::SmemExceedsTarget));
                        }
                    }
                }
                for v in &program.schedule.views {
                    if v.space == MemorySpace::Smem {
                        let vb = v
                            .checked_bytes()
                            .ok_or_else(|| verify_error(crate::verify::VerifyFailure::SmemExceedsTarget))?;
                        if vb > caps.max_smem_bytes {
                            return Err(verify_error(crate::verify::VerifyFailure::SmemExceedsTarget));
                        }
                    }
                }
                let logical_smem = program
                    .schedule
                    .checked_total_smem_bytes()
                    .ok_or_else(|| verify_error(crate::verify::VerifyFailure::SmemExceedsTarget))?;
                let verify_caps = crate::ir::TargetCapabilities {
                    max_smem_bytes: logical_smem.max(caps.max_smem_bytes),
                    ..caps
                };
                let rep = crate::verify::verify_schedule(&program.schedule, verify_caps)
                    .map_err(verify_error)?;
                let plan = crate::ir::validate_schedule_op_contracts_with_attachments_and_layout(
                    &program.schedule,
                    &program.op_attachments,
                    Some(phys),
                    Some(caps),
                )
                .map_err(contract_error)?;
                (rep, plan)
            } else {
                let rep = crate::verify::verify_schedule(&program.schedule, caps)
                    .map_err(verify_error)?;
                let plan = crate::ir::validate_schedule_op_contracts_with_attachments(
                    &program.schedule,
                    &program.op_attachments,
                )
                .map_err(contract_error)?;
                (rep, plan)
            };
            if let Some(phys_bytes) = plan.physical_smem_bytes {
                if phys_bytes > caps.max_smem_bytes {
                    return Err(verify_error(crate::verify::VerifyFailure::SmemExceedsTarget));
                }
                report.smem_bytes = phys_bytes;
            }
            Ok::<_, E>((report, plan))
        };
        let (report, mut plan) = verify(active)?;
        if plan.loop_inputs.is_empty() {
            return Ok((report, plan));
        }
        let program = active.to_mut();
        // Keep invalid attachment indices invalid when the operation count grows.
        let ops = &mut program.schedule.ops;
        let original = std::mem::take(ops);
        let mut attachments = std::mem::take(&mut program.op_attachments);
        let mut dirty = false;
        for (idx, op) in original.into_iter().enumerate() {
            if let Some(copies) = plan.loop_inputs.remove(&idx) {
                if dirty {
                    ops.push(ScheduleOp::ProxyFence {
                        space: MemorySpace::Smem, scope: Scope::Cta, role: op.role(),
                    });
                    dirty = false;
                }
                ops.extend(copies);
            }
            match op {
                ScheduleOp::GenericStore { space: MemorySpace::Smem, .. } => dirty = true,
                ScheduleOp::ProxyFence { space: MemorySpace::Smem, .. } => dirty = false,
                _ => {}
            }
            if let Some(att) = attachments.remove(&idx) {
                program.op_attachments.insert(ops.len(), att);
            }
            ops.push(op);
        }
        if !attachments.is_empty() {
            return Err(contract_error(crate::ir::ScheduleContractError::ShapeMismatch {
                op: "attachment", detail: "op index outside program".into(),
            }));
        }
        verify(program)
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
        let live_indices = crate::ir::collect_live_op_indices(&self.schedule.ops);
        let live_set: BTreeSet<usize> = live_indices.iter().copied().collect();
        for (new_idx, old_idx) in live_indices.into_iter().enumerate() {
            if let Some(att) = self.op_attachments.get(&old_idx) {
                remapped_attachments.insert(new_idx, att.clone());
            }
        }
        // Preserve view-level `SharedBacking` declarations even if their anchor op lived inside a
        // stripped zero-trip loop.
        if !active_sched.ops.is_empty() {
            for (&old_idx, att) in &self.op_attachments {
                if !live_set.contains(&old_idx) {
                    att.visit_shared_backing(|alias, backing| {
                        let prev = remapped_attachments.remove(&0).map(Box::new);
                        remapped_attachments.insert(
                            0,
                            TileOpAttachment::SharedBacking { alias, backing, inner: prev },
                        );
                    });
                }
            }
        }
        Ok(std::borrow::Cow::Owned(Self {
            schedule: active_sched.into_owned(),
            grid_remap: self.grid_remap,
            tile_maps: self.tile_maps.clone(),
            op_attachments: remapped_attachments,
            physical_layout: self.physical_layout.clone(),
        }))
    }
}

/// Structured validation error for [`validate_tiled_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TiledProgramError {
    InvalidGridRemap(String),
    DuplicateTileMap(BufferId),
    InvalidTileMapView(BufferId),
    InvalidGlobalShape { view: BufferId, detail: String },
    InvalidTileDimMap { view: BufferId, detail: String },
    OutOfBoundsTileOrigin {
        view: BufferId,
        axis: usize,
        max_origin: u64,
        global_dim: u64,
    },
    OverlappingOutputTiles {
        view: BufferId,
        grid_axis: GridAxis,
    },
    IncompleteOutputCoverage {
        view: BufferId,
        axis: usize,
        detail: String,
    },
    InvalidAttachment { op_idx: usize, detail: String },
    InvalidAlias { output: BufferId, input: BufferId, detail: String },
    InvalidRoleRegTarget { role: u32, regs: u32 },
}

impl std::fmt::Display for TiledProgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidGridRemap(s) => write!(f, "invalid grid remap parameter: {s}"),
            Self::DuplicateTileMap(v) => write!(f, "duplicate tile map for view {v}"),
            Self::InvalidTileMapView(v) => {
                write!(f, "tile map references unknown or non-GMEM view {v}")
            }
            Self::InvalidGlobalShape { view, detail } => {
                write!(f, "tile map for view {view} shape rank/extent invalid: {detail}")
            }
            Self::InvalidTileDimMap { view, detail } => {
                write!(f, "tile map for view {view} references invalid axis or loop depth: {detail}")
            }
            Self::OutOfBoundsTileOrigin { view, axis, max_origin, global_dim } => {
                write!(
                    f,
                    "tile origin for view {view} axis {axis} reaches {max_origin} >= global {global_dim}"
                )
            }
            Self::OverlappingOutputTiles { view, grid_axis } => {
                write!(
                    f,
                    "output view {view} overlaps across grid axis {grid_axis:?} without DrainMode::ReduceAdd"
                )
            }
            Self::IncompleteOutputCoverage { view, axis, detail } => {
                write!(
                    f,
                    "fresh output view {view} axis {axis} has incomplete write coverage: {detail}"
                )
            }
            Self::InvalidAttachment { op_idx, detail } => {
                write!(f, "op attachment at index {op_idx} incompatible with op: {detail}")
            }
            Self::InvalidAlias { output, input, detail } => {
                write!(f, "aliased output view {output} -> input {input} invalid: {detail}")
            }
            Self::InvalidRoleRegTarget { role, regs } => {
                write!(f, "role {role} reg_target={regs} invalid (must be 24..=256 and multiple of 8)")
            }
        }
    }
}

impl std::error::Error for TiledProgramError {}

/// Two largest distinct origin bounds across every normalized use
/// of an axis. A single origin can be nonzero, e.g. a constant slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileOrigins {
    pub last: u64,
    pub previous: Option<u64>,
}

impl TileOrigins {
    fn include(&mut self, mut value: u64) {
        if value > self.last {
            std::mem::swap(&mut value, &mut self.last);
        }
        if value < self.last && self.previous.is_none_or(|prior| value > prior) {
            self.previous = Some(value);
        }
    }
}

/// Certified tile-window summary returned by [`validate_tiled_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledProgramReport {
    /// Checked capacity and worker geometry of the outer tile loop.
    pub persistent: Option<PersistentGrid>,
    /// Global backing shape for every GMEM view (from `tile_maps` or view tile shape if unmapped).
    pub global_shapes: BTreeMap<BufferId, Vec<u64>>,
    pub origins: BTreeMap<(BufferId, usize), TileOrigins>,
    /// Views whose tiles can partially overhang `global_shape` on edge CTAs/iterations (need bounds).
    pub views_needing_tail_bounds: BTreeSet<BufferId>,
    /// Output views explicitly accumulated across CTAs/programs via [`DrainMode::ReduceAdd`].
    pub reduce_add_outputs: BTreeSet<BufferId>,
    /// Maximum loop nesting depth present in the active schedule.
    pub max_loop_depth: usize,
    /// Per-depth maximum loop trip count (`depth -> max_trips`).
    pub loop_max_trips: Vec<u64>,
}

fn validate_gmem_bound_axis(
    sched: &KernelSchedule,
    op_idx: usize,
    vid: BufferId,
    axis: usize,
    want_tile_dim: u64,
    label: &str,
) -> Result<(), TiledProgramError> {
    let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
        return Err(TiledProgramError::InvalidAttachment {
            op_idx,
            detail: format!("{label} unknown view {vid}"),
        });
    };
    if v.space != MemorySpace::Gmem || axis >= v.shape.len() || v.shape[axis] != want_tile_dim {
        return Err(TiledProgramError::InvalidAttachment {
            op_idx,
            detail: format!(
                "{label} ({vid}, {axis}) must name a GMEM view axis of tile dim {want_tile_dim}"
            ),
        });
    }
    Ok(())
}

fn validate_attention_score_cfg(
    sched: &KernelSchedule,
    op_idx: usize,
    cfg: AttentionScoreConfig,
    m: u64,
    n: u64,
    tag: &str,
) -> Result<(), TiledProgramError> {
    if cfg.softcap_bits != 0 {
        let cap = f32::from_bits(cfg.softcap_bits);
        if !cap.is_finite() || cap <= 0.0 {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx,
                detail: format!("{tag} softcap must be finite and > 0"),
            });
        }
    }
    if let Some(wl) = cfg.window_left
        && wl < 0
    {
        return Err(TiledProgramError::InvalidAttachment {
            op_idx,
            detail: format!("{tag} window_left {wl} must be >= 0"),
        });
    }
    if let Some(wr) = cfg.window_right
        && wr < 0
    {
        return Err(TiledProgramError::InvalidAttachment {
            op_idx,
            detail: format!("{tag} window_right {wr} must be >= 0"),
        });
    }
    if let Some((qv, qa)) = cfg.q_bounds_from {
        validate_gmem_bound_axis(sched, op_idx, qv, qa, m, &format!("{tag} q_bounds_from"))?;
    }
    if cfg.q_seg_view.is_some() != cfg.kv_seg_view.is_some() {
        return Err(TiledProgramError::InvalidAttachment {
            op_idx,
            detail: format!("{tag} requires both q_seg_view and kv_seg_view when using segment IDs"),
        });
    }
    for (opt_v, want, label) in [
        (cfg.q_seg_view, vec![m], "q_seg_view"),
        (cfg.kv_seg_view, vec![n], "kv_seg_view"),
        (cfg.q_start_view, vec![1], "q_start_view"),
    ] {
        if let Some(vid) = opt_v {
            let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                return Err(TiledProgramError::InvalidAttachment {
                    op_idx,
                    detail: format!("{tag} unknown {label} {vid}"),
                });
            };
            if v.shape != want || v.dtype != ScalarDType::I32 {
                return Err(TiledProgramError::InvalidAttachment {
                    op_idx,
                    detail: format!("{tag} {label} {vid} must be I32 {want:?}"),
                });
            }
        }
    }
    if let Some(vid) = cfg.lse_tail_view {
        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx,
                detail: format!("{tag} unknown lse_tail_view {vid}"),
            });
        };
        if v.shape != [m] || v.dtype != ScalarDType::F32 {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx,
                detail: format!("{tag} lse_tail_view {vid} must be F32 [{m}]"),
            });
        }
    }
    Ok(())
}

/// Validates grid remap, per-view global tile maps, tail bounds, disjoint multi-CTA/program output
/// ownership, role `reg_target` legality, and per-op attachments on `prog`. Shared by BOTH NVIDIA
/// (`rime-ptx`) and TPU (`rime-mosaic-tpu`) lowerers.
pub fn validate_tiled_program(prog: &TiledProgram) -> Result<TiledProgramReport, TiledProgramError> {
    validate_tiled_program_with_access_plan(prog, None)
}

pub(crate) fn validate_row_transfer(
    att: &TileOpAttachment, op: &ScheduleOp, views: &[TensorView],
) -> Result<(), &'static str> {
    let ScheduleOp::Elementwise { inputs, output, .. } = op else { return Err("expected an elementwise transfer") };
    let view = |id| views.iter().find(|v| v.id == id).ok_or("unknown transfer view");
    let src = view(*inputs.first().ok_or("missing transfer input")?)?;
    let dst = view(*output)?;
    let [rows, cols] = src.shape[..] else { return Err("row transfer expects a matrix") };
    if !matches!(src.dtype, ScalarDType::Bf16 | ScalarDType::F16 | ScalarDType::F32)
        || !dst.is_output || dst.space != MemorySpace::Gmem
    {
        return Err("row transfer requires floating values and a global destination");
    }
    match att {
        TileOpAttachment::IndexedAdd { divisor } => {
            if *divisor == 0 { return Err("route IDs need a positive divisor"); }
            let [_, index] = inputs[..] else { return Err("indexed reduction expects values and token IDs") };
            let ids = view(index)?;
            if ids.dtype != ScalarDType::I32 || ids.shape != [rows] || dst.dtype != ScalarDType::F32
                || !matches!(dst.shape.as_slice(), [_, n] if *n == cols)
            {
                return Err("expected I32[slots] indices and F32[tokens, columns] result");
            }
        }
        TileOpAttachment::BlockQuantize { scales, block, layout } => {
            let scale = view(*scales)?;
            if *block == 0 || inputs.len() != 1 || dst.dtype != ScalarDType::F8E4M3 || dst.shape != src.shape
                || !scale.is_output || scale.space != MemorySpace::Gmem
            {
                return Err("quantization needs a nonempty block, matching E4M3 result and scale output");
            }
            let blocks = cols.div_ceil(u64::from(*block));
            let valid = match layout {
                ScaleLayout::Linear => scale.shape == [rows, blocks]
                    && matches!(scale.dtype, ScalarDType::F32 | ScalarDType::I8),
                ScaleLayout::Tile128x4 => scale.shape == ScaleLayout::tiled_shape(rows, blocks)
                    && scale.dtype == ScalarDType::I8,
            };
            if !valid { return Err("block scale storage does not match the consumer layout"); }
        }
        _ => return Err("expected a row transfer"),
    }
    Ok(())
}

/// Shared structural validator for [`TileOpAttachment::ZeroMaskedRows`] used by both
/// `ir.rs::verify_op_contracts` and `tile_graph.rs::validate_tiled_program_with_access_plan`.
pub(crate) fn validate_zero_masked_rows_views(
    inputs: &[BufferId],
    output: BufferId,
    views: &[TensorView],
) -> Result<(), &'static str> {
    if inputs.len() != 2 {
        return Err("ZeroMaskedRows requires [data, row_mask] inputs");
    }
    let find = |id| views.iter().find(|v| v.id == id);
    let (Some(dv), Some(mv), Some(ov)) = (find(inputs[0]), find(inputs[1]), find(output)) else {
        return Err("ZeroMaskedRows references unknown view");
    };
    if dv.rank() != 2 || ov.shape != dv.shape || ov.dtype != dv.dtype {
        return Err("ZeroMaskedRows requires rank-2 data matching output shape and dtype");
    }
    if mv.shape != [dv.shape[0]] || mv.dtype != crate::ir::ScalarDType::I32 {
        return Err("ZeroMaskedRows requires I32[rows] mask input");
    }
    Ok(())
}

fn validate_seq_bounds_from(
    sched: &KernelSchedule,
    op_idx: usize,
    seq_bounds_from: Option<(BufferId, usize)>,
    label: &str,
) -> Result<(), TiledProgramError> {
    if let Some((bv, ba)) = seq_bounds_from {
        let Some(bview) = sched.views.iter().find(|v| v.id == bv) else {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx,
                detail: format!("{label} unknown seq_bounds_from view {bv}"),
            });
        };
        if ba >= bview.rank() {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx,
                detail: format!("{label} seq_bounds_from axis {ba} out of range for rank {}", bview.rank()),
            });
        }
    }
    Ok(())
}

/// Validates `prog` reusing `access_plan`'s verified `consumer_ring_bindings` directly when
/// available so ring-slot provenance shares one single source of truth with `ir.rs`.
pub fn validate_tiled_program_with_access_plan(
    prog: &TiledProgram,
    access_plan: Option<&crate::ir::ScheduleAccessPlan>,
) -> Result<TiledProgramReport, TiledProgramError> {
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
    let mut persistent = None;
    let mut loop_max_trips: Vec<u64> = Vec::new();
    let mut cur_depth = 0usize;
    let mut op_loop_depth = Vec::with_capacity(sched.ops.len());
    for op in &sched.ops {
        match op {
            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                op_loop_depth.push(cur_depth);
                if cur_depth == loop_max_trips.len() {
                    loop_max_trips.push(*trip_count_hint);
                } else {
                    loop_max_trips[cur_depth] = loop_max_trips[cur_depth].max(*trip_count_hint);
                }
                cur_depth += 1;
            }
            ScheduleOp::LoopEnd { .. } => {
                cur_depth = cur_depth.saturating_sub(1);
                op_loop_depth.push(cur_depth);
            }
            _ => {
                op_loop_depth.push(cur_depth);
            }
        }
    }
    let max_loop_depth = loop_max_trips.len();

    // Validate op attachments & identify `ReduceAdd`-accumulated output views.
    let mut reduce_add_outputs: BTreeSet<BufferId> = BTreeSet::new();
    let mut non_reduce_add_outputs: BTreeSet<BufferId> = BTreeSet::new();
    for (op_idx, raw_att) in &prog.op_attachments {
        let Some(op) = sched.ops.get(*op_idx) else {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx: *op_idx,
                detail: "op index out of range".into(),
            });
        };
        if let Some(wg) = raw_att.sub_wg() {
            let role_threads = sched
                .roles
                .iter()
                .find(|r| r.id == op.role())
                .map_or(sched.block[0], |r| r.threads);
            if !role_threads.is_multiple_of(128) || u32::from(wg) >= role_threads / 128 {
                return Err(TiledProgramError::InvalidAttachment {
                    op_idx: *op_idx,
                    detail: format!(
                        "SubWg wg={wg} out of range for role {} with {role_threads} threads",
                        op.role()
                    ),
                });
            }
        }
        let mut sub_wg_count = 0usize;
        let mut cur_w = Some(raw_att);
        while let Some(w) = cur_w {
            match w {
                TileOpAttachment::SubWg { inner, .. } => {
                    sub_wg_count += 1;
                    cur_w = inner.as_deref();
                }
                TileOpAttachment::SharedBacking { inner, .. } => {
                    cur_w = inner.as_deref();
                }
                _ => break,
            }
        }
        if sub_wg_count > 1 {
            return Err(TiledProgramError::InvalidAttachment {
                op_idx: *op_idx,
                detail: "nested SubWg attachments are not allowed".into(),
            });
        }
        let Some(att) = raw_att.unwrap_wrappers() else {
            continue;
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
                    mask_view,
                    bias_view,
                    scale_bits,
                    kv_bounds_from,
                    score_cfg,
                } = *kind
                {
                    if let Some((kv_vid, kv_axis)) = kv_bounds_from {
                        let Some(kv_v) = sched.views.iter().find(|v| v.id == kv_vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("OnlineSoftmax unknown kv_bounds_from view {kv_vid}"),
                            });
                        };
                        if kv_v.space != MemorySpace::Gmem || kv_axis >= kv_v.shape.len() {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!(
                                    "OnlineSoftmax kv_bounds_from ({kv_vid}, {kv_axis}) must name a valid GMEM view axis"
                                ),
                            });
                        }
                    }
                    if !f32::from_bits(scale_bits).is_finite() {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "OnlineSoftmax scale must be finite".into(),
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
                    validate_attention_score_cfg(sched, *op_idx, score_cfg, m, n, "OnlineSoftmax")?;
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
                    for (opt_id, label) in [(mask_view, "mask_view"), (bias_view, "bias_view")] {
                        if let Some(oid) = opt_id {
                            let Some(ov) = sched.views.iter().find(|v| v.id == oid) else {
                                return Err(TiledProgramError::InvalidAttachment {
                                    op_idx: *op_idx,
                                    detail: format!("OnlineSoftmax unknown {label} {oid}"),
                                });
                            };
                            if ov.shape != [m, n] {
                                return Err(TiledProgramError::InvalidAttachment {
                                    op_idx: *op_idx,
                                    detail: format!("OnlineSoftmax {label} {oid} shape {:?} != [{m}, {n}]", ov.shape),
                                });
                            }
                        }
                    }
                    let mut uniq = BTreeSet::new();
                    for vid in [src, dst, p_view, sum_view]
                        .into_iter()
                        .chain(acc_view)
                        .chain(mask_view)
                        .chain(bias_view)
                        .chain(score_cfg.q_seg_view)
                        .chain(score_cfg.kv_seg_view)
                        .chain(score_cfg.q_start_view)
                    {
                        if !uniq.insert(vid) {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("OnlineSoftmax aliases view {vid} across roles"),
                            });
                        }
                    }
                } else if let ReduceKind::SoftmaxPullback {
                    probability: ProbabilityInput::Recompute {
                        gradient: dp_view, stats, save,
                        scores: Some(ScoreTransform {
                            mask_view, bias_view, vis_view, scale_bits, kv_bounds_from, score_cfg, ..
                        }),
                    }, output, dst_tmem_slice,
                } = *kind {
                    let tag = "SoftmaxPullback";
                    if stats.residual != score_cfg.lse_tail_view || dst_tmem_slice.is_some()
                        || save.is_some_and(|s| s.tmem.is_some() || s.peer.is_some() || s.turn != FragmentTurn::Fixed(0))
                        || (output == PullbackOutput::Dot) == save.is_some()
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx, detail: "inconsistent score statistics or probability destination".into(),
                        });
                    }
                    if axis != 1 || !f32::from_bits(scale_bits).is_finite() {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("{tag} requires axis == 1 and finite scale"),
                        });
                    }
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("{tag} unknown src {src}"),
                        });
                    };
                    if sv.shape.len() != 2 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("{tag} requires 2D scores view [M, N]"),
                        });
                    }
                    let (m, n) = (sv.shape[0], sv.shape[1]);
                    validate_attention_score_cfg(sched, *op_idx, score_cfg, m, n, tag)?;
                    let check_shape = |vid: BufferId, want: &[u64], label: &str| {
                        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("{tag} unknown {label} {vid}"),
                            });
                        };
                        if v.shape != want {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("{tag} {label} {vid} shape {:?} != {want:?}", v.shape),
                            });
                        }
                        Ok(())
                    };
                    check_shape(dp_view, &[m, n], "dp_view")?;
                    check_shape(stats.value, &[m], "lse_view")?;
                    if let PullbackOutput::Gradient { d_view, d_out_view, dbias_view } = output {
                        check_shape(d_view, &[m], "d_view")?;
                        if let Some(store) = save { check_shape(store.view, &[m, n], "p_view")?; }
                        if let Some(id) = dbias_view { check_shape(id, &[m, n], "dbias_view")?; }
                        check_shape(dst, &[m, n], "dst")?;
                        if let Some(dov) = d_out_view {
                            check_shape(dov, &[m], "d_out_view")?;
                        }
                    } else {
                        check_shape(dst, &[m], "dst")?;
                    }
                    if let Some(mv) = mask_view {
                        check_shape(mv, &[m, n], "mask_view")?;
                    }
                    if let Some(bv) = bias_view {
                        check_shape(bv, &[m, n], "bias_view")?;
                    }
                    if let Some(vv) = vis_view {
                        check_shape(vv, &[m], "vis_view")?;
                    }
                    if let Some((kv_vid, kv_axis)) = kv_bounds_from {
                        let Some(kv_v) = sched.views.iter().find(|v| v.id == kv_vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("{tag} kv_bounds_from unknown view {kv_vid}"),
                            });
                        };
                        if kv_v.space != MemorySpace::Gmem
                            || kv_axis >= kv_v.shape.len()
                            || kv_v.shape[kv_axis] != n
                        {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("{tag} kv_bounds_from mismatch"),
                            });
                        }
                    }
                } else if matches!(kind, ReduceKind::Normalize { .. } | ReduceKind::SoftmaxPullback { .. }) {
                    let bad = |detail| TiledProgramError::InvalidAttachment { op_idx: *op_idx, detail };
                    let view = |id| sched.views.iter().find(|v| v.id == id)
                        .ok_or_else(|| bad(format!("missing softmax fragment {id}")));
                    let shape = &view(src)?.shape;
                    let row_major = matches!(kind, ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Recompute { save: None, .. }, .. });
                    let expected_axis = u32::from(row_major);
                    if axis != expected_axis || shape.len() != 2 {
                        return Err(bad(format!("invalid softmax fragment shape {shape:?} or reduction axis {axis}")));
                    }
                    let stat = shape[1 - axis as usize];
                    let matrix = |id| -> Result<(), TiledProgramError> {
                        if &view(id)?.shape != shape {
                            return Err(bad(format!("softmax fragment {id} must match {shape:?}")));
                        }
                        Ok(())
                    };
                    matrix(dst)?;
                    if let Some(view) = kind.probability_operand() { matrix(view)?; }
                    if let Some(store) = kind.probability_store() {
                        matrix(store.view)?;
                        if let Some(peer) = store.peer {
                            let v = view(peer)?;
                            if !matches!(store.turn, FragmentTurn::Fixed(i) if i < sched.cta_group)
                                || v.space != MemorySpace::Smem || v.shape != [shape[0] * u64::from(sched.cta_group), shape[1]] {
                                return Err(bad(format!("invalid peer projection {peer}")));
                            }
                        }
                    }
                    let stats = kind.normalizer();
                    let (lse, tail) = (stats.map(|s| s.value), stats.and_then(|s| s.residual));
                    let delta = match *kind {
                        ReduceKind::SoftmaxPullback { output: PullbackOutput::Gradient {
                            d_view, dbias_view: None, d_out_view: None,
                        }, .. } => Some(d_view),
                        ReduceKind::Normalize { .. } => None,
                        _ => return Err(bad("fragment needs a row dot input and a single gradient output".into())),
                    };
                    // A row-interleaved statistics panel contains the value,
                    // dot product and residual in three adjacent ranges.
                    // All references to that panel share one storage ID.
                    let packed = lse.is_some() && lse == delta;
                    if packed && tail.is_some() && tail != lse {
                        return Err(bad("an interleaved residual must belong to the statistics panel".into()));
                    }
                    for id in [lse, delta, tail].into_iter().flatten() {
                        let v = view(id)?;
                        if v.dtype != ScalarDType::F32 || v.shape != [if packed { stat * 3 } else { stat }] {
                            return Err(bad(format!("statistics {id} do not cover fragment {shape:?}")));
                        }
                    }
                } else if let ReduceKind::FlashSoftmaxFinalize {
                    max_view,
                    sum_view,
                    stats,
                    sinks_view,
                    q_bounds_from,
                    ..
                } = *kind
                {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("FlashSoftmaxFinalize unknown src {src}"),
                        });
                    };
                    let Some(dv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("FlashSoftmaxFinalize unknown dst {dst}"),
                        });
                    };
                    if axis != 1 || sv.shape.len() != 2 || dv.shape != sv.shape {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "FlashSoftmaxFinalize requires axis == 1 and matching 2D [M, D] src/dst".into(),
                        });
                    }
                    let m = sv.shape[0];
                    for (vid, label) in [(max_view, "max_view"), (sum_view, "sum_view"), (stats.value, "lse_view")]
                        .into_iter().chain(stats.residual.map(|id| (id, "lse_tail")))
                    {
                        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("FlashSoftmaxFinalize unknown {label} {vid}"),
                            });
                        };
                        if v.shape != [m] || v.dtype != ScalarDType::F32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("FlashSoftmaxFinalize {label} {vid} must be F32 [{m}]"),
                            });
                        }
                    }
                    if let Some(sk) = sinks_view {
                        let Some(v) = sched.views.iter().find(|v| v.id == sk) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("FlashSoftmaxFinalize unknown sinks_view {sk}"),
                            });
                        };
                        if (v.shape != [1] && v.shape != [m]) || v.dtype != ScalarDType::F32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("FlashSoftmaxFinalize sinks_view {sk} must be F32 [1] or [{m}]"),
                            });
                        }
                    }
                    if let Some((qv, qa)) = q_bounds_from {
                        validate_gmem_bound_axis(sched, *op_idx, qv, qa, m, "FlashSoftmaxFinalize q_bounds_from")?;
                    }
                } else if let ReduceKind::SinkPullback {
                    lse_view,
                    vis_view,
                    sinks_view,
                    dsinks_view,
                    q_bounds_from,
                    ..
                } = *kind
                {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("SinkPullback unknown src {src}"),
                        });
                    };
                    let Some(dv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("SinkPullback unknown dst {dst}"),
                        });
                    };
                    if axis != 0 || sv.shape.len() != 1 || dv.shape != sv.shape
                        || sv.dtype != ScalarDType::F32 || dv.dtype != ScalarDType::F32
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "SinkPullback requires axis == 0 and matching F32 [M] src/dst".into(),
                        });
                    }
                    let m = sv.shape[0];
                    for (vid, label) in [(lse_view, "lse_view"), (vis_view, "vis_view")] {
                        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("SinkPullback unknown {label} {vid}"),
                            });
                        };
                        if v.shape != [m] || v.dtype != ScalarDType::F32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("SinkPullback {label} {vid} must be F32 [{m}]"),
                            });
                        }
                    }
                    let sink_shape = if let Some(sk) = sinks_view {
                        let Some(v) = sched.views.iter().find(|v| v.id == sk) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("SinkPullback unknown sinks_view {sk}"),
                            });
                        };
                        if (v.shape != [1] && v.shape != [m]) || v.dtype != ScalarDType::F32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("SinkPullback sinks_view {sk} must be F32 [1] or [{m}]"),
                            });
                        }
                        Some(v.shape.clone())
                    } else {
                        None
                    };
                    if let Some(dsk) = dsinks_view {
                        let Some(want) = sink_shape.as_deref() else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "SinkPullback dsinks_view requires sinks_view".into(),
                            });
                        };
                        let Some(v) = sched.views.iter().find(|v| v.id == dsk) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("SinkPullback unknown dsinks_view {dsk}"),
                            });
                        };
                        if v.shape != want || v.dtype != ScalarDType::F32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("SinkPullback dsinks_view {dsk} must be F32 {want:?}"),
                            });
                        }
                    }
                    if let Some((qv, qa)) = q_bounds_from {
                        validate_gmem_bound_axis(sched, *op_idx, qv, qa, m, "SinkPullback q_bounds_from")?;
                    }
                } else if let ReduceKind::RmsNorm {
                    weight_view,
                    inv_view,
                    eps_bits,
                } = *kind
                {
                    let eps = f32::from_bits(eps_bits);
                    if axis != 1 || !eps.is_finite() || eps < 0.0 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "RmsNorm requires axis == 1 and finite eps >= 0".into(),
                        });
                    }
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RmsNorm unknown src {src}"),
                        });
                    };
                    if sv.shape.len() != 2 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "RmsNorm requires 2D input view [M, K]".into(),
                        });
                    }
                    let (m, k) = (sv.shape[0], sv.shape[1]);
                    if let Some(wv_id) = weight_view {
                        let Some(wv) = sched.views.iter().find(|v| v.id == wv_id) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("RmsNorm unknown weight_view {wv_id}"),
                            });
                        };
                        if wv.shape != [k] {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("RmsNorm weight_view {wv_id} shape {:?} != [{k}]", wv.shape),
                            });
                        }
                    }
                    if let Some(iv_id) = inv_view {
                        let Some(iv) = sched.views.iter().find(|v| v.id == iv_id) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("RmsNorm unknown inv_view {iv_id}"),
                            });
                        };
                        if iv.shape != [m] {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("RmsNorm inv_view {iv_id} shape {:?} != [{m}]", iv.shape),
                            });
                        }
                    }
                } else if let ReduceKind::RmsNormBwd {
                    x_view,
                    inv_view,
                    weight_view,
                    dw_view,
                } = *kind
                {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RmsNormBwd unknown src {src}"),
                        });
                    };
                    if axis != 1 || sv.shape.len() != 2 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "RmsNormBwd requires axis == 1 and 2D dY [M, K]".into(),
                        });
                    }
                    let (m, k) = (sv.shape[0], sv.shape[1]);
                    let check_v = |vid: BufferId, want: &[u64], label: &str| {
                        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("RmsNormBwd unknown {label} {vid}"),
                            });
                        };
                        if v.shape != want {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("RmsNormBwd {label} {vid} shape {:?} != {want:?}", v.shape),
                            });
                        }
                        Ok(())
                    };
                    check_v(x_view, &[m, k], "x_view")?;
                    check_v(inv_view, &[m], "inv_view")?;
                    if let Some(wv) = weight_view {
                        check_v(wv, &[k], "weight_view")?;
                    }
                    if let Some(dw) = dw_view {
                        check_v(dw, &[k], "dw_view")?;
                    }
                } else if let ReduceKind::ChunkDecay {
                    g_view,
                    starts_view,
                    seq_bounds_from,
                    scale_bits,
                    mode,
                    base2: _,
                } = *kind
                {
                    validate_seq_bounds_from(sched, *op_idx, seq_bounds_from, "ChunkDecay")?;
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("ChunkDecay unknown src {src}"),
                        });
                    };
                    let scalar_only_row_scale = mode == ChunkDecayMode::RowScale
                        && g_view.is_none()
                        && starts_view.is_none()
                        && sv.shape.len() == 1;
                    if !f32::from_bits(scale_bits).is_finite()
                        || (sv.shape.len() != 2 && !scalar_only_row_scale)
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "ChunkDecay requires finite scale and 2D src view (or 1D for scalar-only RowScale)".into(),
                        });
                    }
                    if matches!(mode, ChunkDecayMode::CausalIntra | ChunkDecayMode::StrictCausalIntra)
                        && sv.shape[0] != sv.shape[1]
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("ChunkDecay::{mode:?} requires square [C, C], got {:?}", sv.shape),
                        });
                    }
                    if let Some(gv_id) = g_view {
                        let Some(gv) = sched.views.iter().find(|v| v.id == gv_id) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("ChunkDecay unknown g_view {gv_id}"),
                            });
                        };
                        let g_1d = gv.shape.len() == 1 && gv.shape[0] > 0;
                        let g_2d = gv.shape.len() == 2 && gv.shape[0] > 0 && gv.shape[1] > 0;
                        if !g_1d && !g_2d {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("ChunkDecay g_view {gv_id} must be non-empty 1D [C] or 2D [C, D]"),
                            });
                        }
                        if g_2d
                            && matches!(
                                mode,
                                ChunkDecayMode::CausalIntra
                                    | ChunkDecayMode::StrictCausalIntra
                                    | ChunkDecayMode::RowScale
                            )
                        {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("ChunkDecay::{mode:?} requires 1D g_view [C], got {:?}", gv.shape),
                            });
                        }
                        if mode == ChunkDecayMode::TileTerminal {
                            if g_2d && gv.shape[1] != sv.shape[0] {
                                return Err(TiledProgramError::InvalidAttachment {
                                    op_idx: *op_idx,
                                    detail: format!(
                                        "ChunkDecay::TileTerminal 2D g_view cols {} != src rows {}",
                                        gv.shape[1], sv.shape[0]
                                    ),
                                });
                            }
                        } else if gv.shape[0] != sv.shape[0] || (g_2d && gv.shape[1] != sv.shape[1]) {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!(
                                    "ChunkDecay g_view shape {:?} mismatches src {:?}",
                                    gv.shape, sv.shape
                                ),
                            });
                        }
                    }
                    if let Some(st_id) = starts_view {
                        let Some(stv) = sched.views.iter().find(|v| v.id == st_id) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("ChunkDecay unknown starts_view {st_id}"),
                            });
                        };
                        if stv.shape.len() != 1 || stv.shape[0] == 0 || stv.dtype != ScalarDType::I32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "ChunkDecay starts_view must be non-empty 1D I32 [C]".into(),
                            });
                        }
                        if mode != ChunkDecayMode::TileTerminal && stv.shape[0] != sv.shape[0] {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("ChunkDecay starts_view len {} != src rows {}", stv.shape[0], sv.shape[0]),
                            });
                        }
                    }
                } else if let ReduceKind::ChunkCumsum { starts_view, .. } = *kind {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("ChunkCumsum unknown src {src}"),
                        });
                    };
                    if axis != 0 || !matches!(sv.shape.len(), 1 | 2) || sv.shape[0] == 0 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "ChunkCumsum requires axis == 0 and non-empty 1D [C] or 2D [C, D]".into(),
                        });
                    }
                    if let Some(st_id) = starts_view {
                        let Some(stv) = sched.views.iter().find(|v| v.id == st_id) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("ChunkCumsum unknown starts_view {st_id}"),
                            });
                        };
                        if stv.shape != [sv.shape[0]] || stv.dtype != ScalarDType::I32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "ChunkCumsum starts_view must be I32 [C]".into(),
                            });
                        }
                    }
                } else if matches!(kind, ReduceKind::UnitLowerTriSolve) {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("UnitLowerTriSolve unknown src {src}"),
                        });
                    };
                    if sv.shape.len() != 2
                        || sv.shape[0] != sv.shape[1]
                        || sv.shape[0] < 2
                        || !sv.shape[0].is_power_of_two()
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!(
                                "UnitLowerTriSolve requires square power-of-two [C, C] (C >= 2), got {:?}",
                                sv.shape
                            ),
                        });
                    }
                } else if let ReduceKind::PerKeyIntraScores {
                    k_view,
                    g_view,
                    beta_view,
                    starts_view,
                    scale_bits,
                    ..
                } = *kind
                {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("PerKeyIntraScores unknown src {src}"),
                        });
                    };
                    let Some(dv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("PerKeyIntraScores unknown dst {dst}"),
                        });
                    };
                    if !f32::from_bits(scale_bits).is_finite()
                        || sv.shape.len() != 2
                        || dv.shape != [sv.shape[0], sv.shape[0]]
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "PerKeyIntraScores requires finite scale, 2D [C, Dk] src, and [C, C] dst".into(),
                        });
                    }
                    let (c, dk) = (sv.shape[0], sv.shape[1]);
                    for (vid, want, lbl) in [(k_view, vec![c, dk], "k_view"), (g_view, vec![c, dk], "g_view")] {
                        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraScores unknown {lbl} {vid}"),
                            });
                        };
                        if v.shape != want {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraScores {lbl} shape {:?} != {want:?}", v.shape),
                            });
                        }
                    }
                    if let Some(bv) = beta_view {
                        let Some(v) = sched.views.iter().find(|v| v.id == bv) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraScores unknown beta_view {bv}"),
                            });
                        };
                        if v.shape != [c] {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraScores beta_view shape {:?} != [{c}]", v.shape),
                            });
                        }
                    }
                    if let Some(stv) = starts_view {
                        let Some(v) = sched.views.iter().find(|v| v.id == stv) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraScores unknown starts_view {stv}"),
                            });
                        };
                        if v.shape != [c] || v.dtype != ScalarDType::I32 {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "PerKeyIntraScores starts_view must be I32 [C]".into(),
                            });
                        }
                    }
                    if let ReduceKind::PerKeyIntraScores { seq_bounds_from, .. } = *kind {
                        validate_seq_bounds_from(sched, *op_idx, seq_bounds_from, "PerKeyIntraScores")?;
                    }
                } else if let ReduceKind::PerKeyIntraGrad {
                    q_view,
                    k_view,
                    g_view,
                    beta_view,
                    starts_view,
                    seq_bounds_from,
                    dk_view,
                    scale_bits,
                    ..
                } = *kind
                {
                    validate_seq_bounds_from(sched, *op_idx, seq_bounds_from, "PerKeyIntraGrad")?;
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("PerKeyIntraGrad unknown src {src}"),
                        });
                    };
                    let Some(dv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("PerKeyIntraGrad unknown dst {dst}"),
                        });
                    };
                    if !f32::from_bits(scale_bits).is_finite()
                        || sv.shape.len() != 2
                        || sv.shape[0] != sv.shape[1]
                        || dv.shape.len() != 2
                        || dv.shape[0] != sv.shape[0]
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "PerKeyIntraGrad requires [C, C] src and [C, Dk] dst".into(),
                        });
                    }
                    let (c, dk) = (dv.shape[0], dv.shape[1]);
                    for (vid, lbl) in [(q_view, "q_view"), (k_view, "k_view"), (g_view, "g_view"), (dk_view, "dk_view")] {
                        let Some(v) = sched.views.iter().find(|v| v.id == vid) else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraGrad unknown {lbl} {vid}"),
                            });
                        };
                        if v.shape != [c, dk] {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("PerKeyIntraGrad {lbl} shape {:?} != [{c}, {dk}]", v.shape),
                            });
                        }
                    }
                    if let Some(bv) = beta_view
                        && sched.views.iter().find(|v| v.id == bv).is_none_or(|v| v.shape != [c])
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "PerKeyIntraGrad beta_view must be [C]".into(),
                        });
                    }
                    if let Some(stv) = starts_view
                        && sched.views.iter().find(|v| v.id == stv).is_none_or(|v| v.shape != [c] || v.dtype != ScalarDType::I32)
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "PerKeyIntraGrad starts_view must be I32 [C]".into(),
                        });
                    }
                } else if let ReduceKind::RowDotSum { rhs_view, scale_bits, per_col, .. } = *kind {
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowDotSum unknown src {src}"),
                        });
                    };
                    let Some(rv) = sched.views.iter().find(|v| v.id == rhs_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowDotSum unknown rhs_view {rhs_view}"),
                        });
                    };
                    let Some(dv) = sched.views.iter().find(|v| v.id == dst) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowDotSum unknown dst {dst}"),
                        });
                    };
                    if !f32::from_bits(scale_bits).is_finite() || sv.shape.len() != 2 || rv.shape != sv.shape {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "RowDotSum requires finite scale and matching 2D src/rhs".into(),
                        });
                    }
                    let want = if per_col { sv.shape.as_slice() } else { &sv.shape[..1] };
                    if dv.shape != want {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowDotSum dst shape {:?} != {want:?}", dv.shape),
                        });
                    }
                } else if let ReduceKind::TerminalGradAccum {
                    k_view,
                    dk_inter_view,
                    h_dec_view,
                    dh_next_view,
                    starts_view,
                    seq_bounds_from,
                } = *kind
                {
                    validate_seq_bounds_from(sched, *op_idx, seq_bounds_from, "TerminalGradAccum")?;
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("TerminalGradAccum unknown src {src}"),
                        });
                    };
                    let Some(kv) = sched.views.iter().find(|v| v.id == k_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("TerminalGradAccum unknown k_view {k_view}"),
                        });
                    };
                    let Some(dkv) = sched.views.iter().find(|v| v.id == dk_inter_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("TerminalGradAccum unknown dk_inter_view {dk_inter_view}"),
                        });
                    };
                    let Some(hv) = sched.views.iter().find(|v| v.id == h_dec_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("TerminalGradAccum unknown h_dec_view {h_dec_view}"),
                        });
                    };
                    let Some(dhv) = sched.views.iter().find(|v| v.id == dh_next_view) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("TerminalGradAccum unknown dh_next_view {dh_next_view}"),
                        });
                    };
                    if kv.shape.len() != 2
                        || dkv.shape != kv.shape
                        || hv.shape.len() != 2
                        || dhv.shape != hv.shape
                        || hv.shape[0] != kv.shape[1]
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "TerminalGradAccum requires K/dK_inter [C, Dk] and H_dec/dH_next [Dk, Dv]".into(),
                        });
                    }
                    let (c, dk) = (kv.shape[0], kv.shape[1]);
                    if sv.shape != [c] && sv.shape != [c, dk] {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("TerminalGradAccum src shape {:?} must be [{c}] or [{c}, {dk}]", sv.shape),
                        });
                    }
                    if let Some(stv) = starts_view
                        && sched.views.iter().find(|v| v.id == stv).is_none_or(|v| v.shape != [c] || v.dtype != ScalarDType::I32)
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "TerminalGradAccum starts_view must be I32 [C]".into(),
                        });
                    }
                } else if let ReduceKind::GatedRmsNorm {
                    gate_view,
                    weight_view,
                    inv_view,
                    eps_bits,
                    ..
                } = *kind
                {
                    let eps = f32::from_bits(eps_bits);
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("GatedRmsNorm unknown src {src}"),
                        });
                    };
                    if axis != 1 || !eps.is_finite() || eps < 0.0 || sv.shape.len() != 2 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "GatedRmsNorm requires axis == 1, finite eps >= 0, and 2D [M, K] src".into(),
                        });
                    }
                    let (m, k) = (sv.shape[0], sv.shape[1]);
                    if sched.views.iter().find(|v| v.id == gate_view).is_none_or(|v| v.shape != [m, k]) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("GatedRmsNorm gate_view {gate_view} must match [{m}, {k}]"),
                        });
                    }
                    if let Some(wv) = weight_view
                        && sched.views.iter().find(|v| v.id == wv).is_none_or(|v| v.shape != [k])
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("GatedRmsNorm weight_view {wv} must be [{k}]"),
                        });
                    }
                    if let Some(iv) = inv_view
                        && sched.views.iter().find(|v| v.id == iv).is_none_or(|v| v.shape != [m])
                    {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("GatedRmsNorm inv_view {iv} must be [{m}]"),
                        });
                    }
                } else if let ReduceKind::QkNormRope { cos_view, sin_view, eps_bits, .. } = *kind {
                    let eps = f32::from_bits(eps_bits);
                    let Some(sv) = sched.views.iter().find(|v| v.id == src) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("QkNormRope unknown src {src}"),
                        });
                    };
                    if axis != 1 || !eps.is_finite() || eps < 0.0 || sv.shape.len() != 2 {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "QkNormRope requires axis == 1, finite eps >= 0, and 2D [C, D] src".into(),
                        });
                    }
                    if cos_view.is_some() != sin_view.is_some() {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "QkNormRope requires both cos_view and sin_view or neither".into(),
                        });
                    }
                    if let (Some(cv), Some(snv)) = (cos_view, sin_view) {
                        let (c, d) = (sv.shape[0], sv.shape[1]);
                        if !d.is_multiple_of(2) {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("QkNormRope RoPE requires even head dim D, got {d}"),
                            });
                        }
                        let half = d / 2;
                        for (vid, lbl) in [(cv, "cos_view"), (snv, "sin_view")] {
                            if sched.views.iter().find(|v| v.id == vid).is_none_or(|v| v.shape != [c, half]) {
                                return Err(TiledProgramError::InvalidAttachment {
                                    op_idx: *op_idx,
                                    detail: format!("QkNormRope {lbl} {vid} must be [{c}, {half}]"),
                                });
                            }
                        }
                    }
                }
            }
            TileOpAttachment::Product { .. } | TileOpAttachment::ProductAccum { .. } => {
                if !matches!(op, ScheduleOp::Product { .. }) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "Product attachment requires ScheduleOp::Product".into(),
                    });
                }
            }
            TileOpAttachment::RingCycle { loop_depth } => {
                let valid_op = matches!(
                    op,
                    ScheduleOp::RingAcquire { .. }
                        | ScheduleOp::RingRelease { .. }
                        | ScheduleOp::AsyncCopy { ring: Some(_), .. }
                        | ScheduleOp::BarrierArrive { .. }
                        | ScheduleOp::BarrierWait { .. }
                );
                if !valid_op {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RingCycle attachment requires RingAcquire/RingRelease/ring AsyncCopy/Barrier op".into(),
                    });
                }
                if usize::from(*loop_depth) >= op_loop_depth[*op_idx] {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!(
                            "RingCycle loop_depth {loop_depth} requires enclosing loop depth > {loop_depth} (got {})",
                            op_loop_depth[*op_idx]
                        ),
                    });
                }
            }
            TileOpAttachment::TmaTransfer { ring_cycle_depth, drain, defer_wait } => {
                let ScheduleOp::AsyncCopy { src, dst, ring, .. } = *op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "TmaTransfer attachment requires ScheduleOp::AsyncCopy".into(),
                    });
                };
                if let Some(d) = *ring_cycle_depth
                    && (ring.is_none() || usize::from(d) >= op_loop_depth[*op_idx])
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!(
                            "TmaTransfer ring_cycle_depth {d} requires ring copy inside enclosing loop depth > {d}"
                        ),
                    });
                }
                let (Some(sv), Some(dv)) = (
                    sched.views.iter().find(|v| v.id == src),
                    sched.views.iter().find(|v| v.id == dst),
                ) else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "TmaTransfer references unknown view".into(),
                    });
                };
                match (sv.space, dv.space) {
                    (MemorySpace::Gmem, MemorySpace::Smem) => {
                        if *defer_wait {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "TmaTransfer defer_wait applies only to SMEM->GMEM bulk store/reduce".into(),
                            });
                        }
                        if *drain != DrainMode::Store {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "TmaTransfer GMEM->SMEM load requires DrainMode::Store".into(),
                            });
                        }
                        let Some(rid) = ring else {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "TmaTransfer GMEM->SMEM load requires a ring with track_tx_bytes barrier".into(),
                            });
                        };
                        let ok_bar = sched.rings.iter().find(|r| r.id == rid).is_some_and(|r| {
                            sched.barriers.iter().any(|b| b.id == r.full_barrier && b.track_tx_bytes)
                        });
                        if !ok_bar {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("TmaTransfer ring {rid} full_barrier must have track_tx_bytes=true"),
                            });
                        }
                    }
                    (MemorySpace::Smem | MemorySpace::Tmem | MemorySpace::Reg, MemorySpace::Gmem) => {
                        if ring.is_some() || !matches!(drain, DrainMode::Store | DrainMode::ReduceAdd) {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "TmaTransfer SMEM/TMEM/Reg->GMEM store requires ring=None and Store|ReduceAdd".into(),
                            });
                        }
                        if *drain == DrainMode::ReduceAdd {
                            if !dv.is_output || dv.dtype != crate::ir::ScalarDType::F32 {
                                return Err(TiledProgramError::InvalidAttachment {
                                    op_idx: *op_idx,
                                    detail: format!("TmaTransfer ReduceAdd requires GMEM F32 output view {dst}"),
                                });
                            }
                            reduce_add_outputs.insert(dst);
                        }
                    }
                    _ => {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "TmaTransfer requires GMEM<->SMEM copy".into(),
                        });
                    }
                }
            }
            TileOpAttachment::TmaBulkWait { .. } => {
                if !matches!(op, ScheduleOp::ProxyFence { space: MemorySpace::Smem, .. }) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "TmaBulkWait attachment requires ScheduleOp::ProxyFence { space: Smem, .. }".into(),
                    });
                }
            }
            TileOpAttachment::TcgenCommit { cta_group, .. } => {
                if !matches!(op, ScheduleOp::BarrierArrive { tx_bytes: 0, .. }) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "TcgenCommit attachment requires ScheduleOp::BarrierArrive with tx_bytes=0".into(),
                    });
                }
                if *cta_group > 2 {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!("TcgenCommit cta_group={cta_group} must be 0, 1, or 2"),
                    });
                }
            }
            TileOpAttachment::TmemSliceSpec { src, dst, product_flags } => {
                if src.is_none() && dst.is_none() {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "TmemSliceSpec requires at least one of src or dst placement".into(),
                    });
                }
                match *op {
                    ScheduleOp::AsyncCopy { src: s_vid, dst: d_vid, .. } => {
                        if product_flags.is_some() {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: "TmemSliceSpec product_flags applies only to ScheduleOp::Product".into(),
                            });
                        }
                        if src.is_some()
                            && !sched.views.iter().any(|v| v.id == s_vid && v.space == MemorySpace::Tmem)
                        {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("TmemSliceSpec src placement requires Tmem view, got view {s_vid}"),
                            });
                        }
                        if dst.is_some()
                            && !sched.views.iter().any(|v| v.id == d_vid && v.space == MemorySpace::Tmem)
                        {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("TmemSliceSpec dst placement requires Tmem view, got view {d_vid}"),
                            });
                        }
                    }
                    ScheduleOp::Product { lhs, acc, .. } => {
                        if src.is_some()
                            && !sched.views.iter().any(|v| v.id == lhs && v.space == MemorySpace::Tmem)
                        {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("TmemSliceSpec src placement requires Tmem lhs view, got view {lhs}"),
                            });
                        }
                        if dst.is_some()
                            && !sched.views.iter().any(|v| v.id == acc && v.space == MemorySpace::Tmem)
                        {
                            return Err(TiledProgramError::InvalidAttachment {
                                op_idx: *op_idx,
                                detail: format!("TmemSliceSpec dst placement requires Tmem acc view, got view {acc}"),
                            });
                        }
                    }
                    _ => {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: "TmemSliceSpec requires ScheduleOp::AsyncCopy or ScheduleOp::Product".into(),
                        });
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
                } else if let DrainMode::SymmetricMirror { acc_in } = *mode {
                    let invalid = || TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "mirrored drain requires a square mapped output and matching accumulator".into(),
                    };
                    let output = sched.views.iter().find(|v| v.id == dst).ok_or_else(invalid)?;
                    let map = prog.tile_maps.iter().find(|m| m.view_id == dst).ok_or_else(invalid)?;
                    let rank = output.rank();
                    if !matches!(op, ScheduleOp::AsyncCopy { ring: None, .. } | ScheduleOp::Elementwise { .. })
                        || output.space != MemorySpace::Gmem || !output.is_output
                        || !matches!(rank, 2 | 3) || map.global_shape.len() != rank
                        || (rank == 3 && output.shape[0] != 1)
                        || output.shape[rank - 1] != output.shape[rank - 2]
                        || map.global_shape[rank - 1] != map.global_shape[rank - 2]
                        || !output.major_to_minor.iter().copied().eq(0..rank as u32)
                        || sched.grid[0] != sched.grid[1]
                        || acc_in.is_some_and(|id| !sched.views.iter().any(|v| {
                            v.id == id && v.space == MemorySpace::Gmem && !v.is_output
                                && v.dtype == output.dtype && v.shape == output.shape
                                && v.major_to_minor == output.major_to_minor
                                && prog.tile_maps.iter().any(|m| m.view_id == id && m.global_shape == map.global_shape && m.mappings == map.mappings)
                        }))
                    {
                        return Err(invalid());
                    }
                }
            }
            TileOpAttachment::Hook { program_canonical } => {
                if !matches!(op, ScheduleOp::Elementwise { .. }) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "Hook attachment requires ScheduleOp::Elementwise".into(),
                    });
                }
                if let Err(e) = crate::hook_ir::Program::parse(program_canonical) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!("invalid canonical hook program: {e}"),
                    });
                }
            }
            TileOpAttachment::IndexedAdd { .. } | TileOpAttachment::BlockQuantize { .. } => {
                validate_row_transfer(att, op, &sched.views).map_err(|detail| TiledProgramError::InvalidAttachment {
                    op_idx: *op_idx, detail: detail.into(),
                })?;
                if matches!(att, TileOpAttachment::IndexedAdd { .. })
                    && let ScheduleOp::Elementwise { output, .. } = op
                {
                    reduce_add_outputs.insert(*output);
                    if prog.tile_maps.iter().any(|m| m.view_id == *output && m.mappings.iter().any(|d| d.axis == 0)) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx, detail: "indexed destination rows must cover the token domain".into(),
                        });
                    }
                }
            }
            TileOpAttachment::ZeroMaskedRows => {
                let ScheduleOp::Elementwise { inputs, output, .. } = op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "ZeroMaskedRows attachment requires ScheduleOp::Elementwise".into(),
                    });
                };
                if let Err(detail) = validate_zero_masked_rows_views(inputs, *output, &sched.views) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: detail.into(),
                    });
                }
            }
            TileOpAttachment::ElementwiseOp(_) => {
                let ScheduleOp::Elementwise { inputs, .. } = op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "ElementwiseOp attachment requires ScheduleOp::Elementwise".into(),
                    });
                };
                if inputs.len() != 2 {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!("ElementwiseOp requires exactly 2 inputs, got {}", inputs.len()),
                    });
                }
            }
            TileOpAttachment::RaggedGroupedGemm {
                group_sizes_view,
                is_tgmm,
                transpose_b,
                tile_m,
                tile_n,
                tile_k,
                epilogue_hook,
            } => {
                let ScheduleOp::Elementwise { inputs, output, .. } = op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm attachment requires ScheduleOp::Elementwise".into(),
                    });
                };
                if inputs.len() < 3 || inputs[2] != *group_sizes_view {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm requires inputs [lhs, rhs, group_sizes, sides...]".into(),
                    });
                }
                if *tile_m == 0 || *tile_n == 0 || *tile_k == 0 {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm requires positive (tile_m, tile_n, tile_k)".into(),
                    });
                }
                let find = |id: BufferId| sched.views.iter().find(|v| v.id == id);
                let (Some(av), Some(bv), Some(gsv), Some(ov)) =
                    (find(inputs[0]), find(inputs[1]), find(*group_sizes_view), find(*output))
                else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm references unknown view".into(),
                    });
                };
                if av.space != MemorySpace::Gmem
                    || bv.space != MemorySpace::Gmem
                    || gsv.space != MemorySpace::Gmem
                    || ov.space != MemorySpace::Gmem
                    || !ov.is_output
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm requires GMEM inputs and GMEM output".into(),
                    });
                }
                if gsv.shape.len() != 1 || gsv.shape[0] == 0 || gsv.dtype != ScalarDType::I32 {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm group_sizes_view must be 1D I32 [E]".into(),
                    });
                }
                let e = gsv.shape[0];
                let o_shape = prog
                    .tile_maps
                    .iter()
                    .find(|tm| tm.view_id == *output)
                    .map_or(ov.shape.as_slice(), |tm| tm.global_shape.as_slice());
                if *is_tgmm {
                    let ok = av.shape.len() == 2
                        && bv.shape.len() == 2
                        && av.shape[0] == bv.shape[0]
                        && o_shape.len() == 3
                        && o_shape[0] == e
                        && if *transpose_b {
                            o_shape[1] == bv.shape[1] && o_shape[2] == av.shape[1]
                        } else {
                            o_shape[1] == av.shape[1] && o_shape[2] == bv.shape[1]
                        };
                    if !ok {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!(
                                "RaggedGroupedGemm TGMM shape mismatch A={:?} dY={:?} E={e} dB={o_shape:?} transpose_b={transpose_b}",
                                av.shape, bv.shape
                            ),
                        });
                    }
                } else {
                    let (k_dim, n_dim) = if *transpose_b { (2usize, 1usize) } else { (1usize, 2usize) };
                    let ok = av.shape.len() == 2
                        && bv.shape.len() == 3
                        && bv.shape[0] == e
                        && bv.shape[k_dim] == av.shape[1]
                        && o_shape == [av.shape[0], bv.shape[n_dim]];
                    if !ok {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!(
                                "RaggedGroupedGemm GMM shape mismatch A={:?} B={:?} E={e} C={o_shape:?} transpose_b={transpose_b}",
                                av.shape, bv.shape
                            ),
                        });
                    }
                }
                if let Some(h) = epilogue_hook
                    && h.trim().is_empty()
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RaggedGroupedGemm epilogue_hook cannot be empty".into(),
                    });
                }
            }
            TileOpAttachment::RowProgram {
                program_canonical,
                outputs,
                min_cta_per_sm,
                ..
            } => {
                let ScheduleOp::Elementwise { output, .. } = *op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowProgram attachment requires ScheduleOp::Elementwise".into(),
                    });
                };
                if program_canonical.trim().is_empty() || outputs.is_empty() || *min_cta_per_sm == 0 {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowProgram requires non-empty program, outputs, and min_cta_per_sm >= 1".into(),
                    });
                }
                if outputs[0].0 != output {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!("RowProgram outputs[0] ({}) must match Elementwise output ({output})", outputs[0].0),
                    });
                }
                let mut seen_outs = BTreeSet::new();
                for &(oid, kind) in outputs {
                    if !seen_outs.insert(oid) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowProgram duplicates output view {oid}"),
                        });
                    }
                    let Some(ov) = sched.views.iter().find(|v| v.id == oid) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowProgram unknown output view {oid}"),
                        });
                    };
                    if ov.space != MemorySpace::Gmem || !ov.is_output {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowProgram output view {oid} must be a GMEM output"),
                        });
                    }
                    if matches!(
                        kind,
                        RowOutputKind::Parted { parts: 0 }
                            | RowOutputKind::RowSums { count: 0 }
                            | RowOutputKind::ColPartial { .. }
                    ) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowProgram output view {oid} has invalid kind"),
                        });
                    }
                }
            }
            TileOpAttachment::RowPersistentReduce {
                pass1_program,
                pass1_side_views,
                pass2_program,
                pass2_side_views,
                single_reg_pass2_program,
                single_reg_pass2_side_views,
                num_row_reds,
                outputs,
                min_cta_per_sm,
                ..
            } => {
                let ScheduleOp::Elementwise { inputs, output, .. } = op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowPersistentReduce attachment requires ScheduleOp::Elementwise".into(),
                    });
                };
                if pass2_program.trim().is_empty()
                    || (*num_row_reds > 0 && pass1_program.trim().is_empty())
                    || (*num_row_reds == 0 && !pass1_program.trim().is_empty())
                    || outputs.is_empty()
                    || *min_cta_per_sm == 0
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowPersistentReduce requires valid pass1/pass2 programs, outputs, and min_cta_per_sm >= 1".into(),
                    });
                }
                if single_reg_pass2_program.trim().is_empty() && !single_reg_pass2_side_views.is_empty() {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowPersistentReduce single_reg_pass2_side_views requires single_reg_pass2_program".into(),
                    });
                }
                for &sv in pass1_side_views
                    .iter()
                    .chain(pass2_side_views.iter())
                    .chain(single_reg_pass2_side_views.iter())
                {
                    if !inputs.contains(&sv) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowPersistentReduce side view {sv} not in Elementwise inputs"),
                        });
                    }
                }
                if outputs[0].0 != *output {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!(
                            "RowPersistentReduce outputs[0] ({}) must match Elementwise output ({output})",
                            outputs[0].0
                        ),
                    });
                }
                let mut seen_outs = BTreeSet::new();
                for &(oid, kind) in outputs {
                    if !seen_outs.insert(oid) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowPersistentReduce duplicates output view {oid}"),
                        });
                    }
                    let Some(ov) = sched.views.iter().find(|v| v.id == oid) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowPersistentReduce unknown output view {oid}"),
                        });
                    };
                    if ov.space != MemorySpace::Gmem || !ov.is_output {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowPersistentReduce output view {oid} must be a GMEM output"),
                        });
                    }
                    if matches!(
                        kind,
                        RowOutputKind::Parted { parts: 0 }
                            | RowOutputKind::RowSums { count: 0 }
                            | RowOutputKind::ColPartial { period: 0 }
                    ) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowPersistentReduce output view {oid} requires positive parts/count/period"),
                        });
                    }
                }
            }
            TileOpAttachment::RowReduceProgram {
                pre_program,
                pre_side_views,
                post_program,
                post_side_views,
                aux_sources,
                outputs,
                stat_outputs,
                precomputed_sum_view,
                fp8_scale_output,
                min_cta_per_sm,
                ..
            } => {
                let ScheduleOp::Elementwise { inputs, output, .. } = op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowReduceProgram attachment requires ScheduleOp::Elementwise".into(),
                    });
                };
                let stats_only = post_program.trim().is_empty();
                if pre_program.trim().is_empty()
                    || outputs.is_empty()
                    || *min_cta_per_sm == 0
                    || (stats_only
                        && (!matches!(stat_outputs, RowReduceStats::InvStd | RowReduceStats::InvStdAndMsq)
                            || *fp8_scale_output
                            || !post_side_views.is_empty()
                            || aux_sources.iter().any(|&(is_post, _)| is_post)))
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowReduceProgram requires valid pre/post programs, outputs, and min_cta_per_sm >= 1".into(),
                    });
                }
                for &sv in pre_side_views
                    .iter()
                    .chain(post_side_views.iter())
                    .chain(precomputed_sum_view.iter())
                {
                    if !inputs.contains(&sv) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowReduceProgram side view {sv} not in Elementwise inputs"),
                        });
                    }
                }
                if outputs[0] != *output {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!("RowReduceProgram outputs[0] ({}) must match Elementwise output ({output})", outputs[0]),
                    });
                }
                let expected_outs = usize::from(!stats_only)
                    + aux_sources.len()
                    + stat_outputs.count()
                    + usize::from(*fp8_scale_output);
                if expected_outs != outputs.len() {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "RowReduceProgram output count mismatch against aux/stat/scale outputs".into(),
                    });
                }
                let mut seen_outs = BTreeSet::new();
                for &oid in outputs {
                    if !seen_outs.insert(oid) {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowReduceProgram duplicates output view {oid}"),
                        });
                    }
                    let Some(ov) = sched.views.iter().find(|v| v.id == oid) else {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowReduceProgram unknown output view {oid}"),
                        });
                    };
                    if ov.space != MemorySpace::Gmem || !ov.is_output {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx: *op_idx,
                            detail: format!("RowReduceProgram output view {oid} must be a GMEM output"),
                        });
                    }
                }
            }
            TileOpAttachment::PredicatedOob => {
                if !matches!(
                    op,
                    ScheduleOp::AsyncCopy { .. } | ScheduleOp::Elementwise { .. }
                ) {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "PredicatedOob attachment requires AsyncCopy or Elementwise".into(),
                    });
                }
            }
            TileOpAttachment::PersistentTileLoop {
                tiles_m,
                tiles_n,
                group_x,
                unit_ctas,
                k_tiles,
            } => {
                let ScheduleOp::LoopStart { trip_count_hint, .. } = *op else {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "PersistentTileLoop requires ScheduleOp::LoopStart".into(),
                    });
                };
                let layout = PersistentGrid::new(
                    *op_idx, [*tiles_m, *tiles_n], *group_x, *k_tiles, sched.grid, sched.cluster, *unit_ctas,
                ).map_err(|message| TiledProgramError::InvalidAttachment {
                    op_idx: *op_idx, detail: message.into(),
                })?;
                if trip_count_hint != layout.domain.prefix_waves(0) || persistent.replace(layout).is_some() {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx, detail: "one persistent loop must cover the logical domain exactly".into(),
                    });
                }
            }
            TileOpAttachment::LoopDomain(dom) => {
                if !matches!(op, ScheduleOp::LoopStart { .. }) || dom.tile_step == 0 {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: "LoopDomain attachment requires ScheduleOp::LoopStart with tile_step > 0".into(),
                    });
                }
                if let Some(window) = dom.stream
                    && (window.stages == 0 || window.passes == 0 || window.peers == 0 || window.resident_rows == 0)
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx, detail: "an active stream needs stages, passes, peers and resident rows".into(),
                    });
                }
                let coords = dom.axes;
                if coords.group == 0 || coords.packed == 0 || coords.tile_rows == 0
                    || !coords.tile_rows.is_multiple_of(coords.packed)
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx, detail: "packed coordinates must partition the row tile".into(),
                    });
                }
                if let Some(sparse) = dom.sparse
                    && (!sched.rings.iter().any(|r| r.id == sparse.ring)
                        || dom.ping_pong_wgs == sparse.completion.is_some()
                        || sparse.completion.is_some_and(|ids| ids[0] == ids[1]
                            || ids.iter().any(|id| !sched.barriers.iter().any(|b| b.id == *id))))
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx, detail: "sparse loop ring or completion does not match traversal".into(),
                    });
                }
            }
            TileOpAttachment::FragmentCopy { map, tmem_slice } => {
                use MemorySpace::{Gmem, Reg, Smem, Tmem};
                let invalid = || TiledProgramError::InvalidAttachment {
                    op_idx: *op_idx, detail: format!("invalid fragment transfer for {map:?}"),
                };
                let ScheduleOp::AsyncCopy { src, dst, .. } = *op else { return Err(invalid()) };
                let view = |id| sched.views.iter().find(|v| v.id == id).ok_or_else(invalid);
                let (s, d) = (view(src)?, view(dst)?);
                let valid = match (s.space, d.space, map) {
                    (Tmem, Smem, FragmentMap::SplitRows { second }) => {
                        let panel = view(*second)?;
                        panel.id != dst && panel.space == Smem && panel.shape == d.shape
                            && panel.dtype == d.dtype && panel.swizzle == d.swizzle
                            && panel.major_to_minor == d.major_to_minor
                            && matches!(s.shape.as_slice(), [128, width] if d.shape == [64, *width])
                            && (s.dtype == d.dtype || [s.dtype, d.dtype].iter().all(|dt| {
                                matches!(dt, ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16)
                            }))
                    }
                    (Gmem, Smem, FragmentMap::Negate { .. } | FragmentMap::InterleaveRows { .. }) =>
                        s.dtype == ScalarDType::F32 && d.dtype == ScalarDType::F32,
                    (Reg, Smem, FragmentMap::Transpose) => {
                        matches!(s.dtype, ScalarDType::Bf16 | ScalarDType::F32)
                            && d.dtype == ScalarDType::Bf16
                            && s.shape.len() == 2 && d.shape == [s.shape[1], s.shape[0]]
                    }
                    (Reg | Tmem, Gmem, FragmentMap::Identity)
                    | (Smem, Gmem, FragmentMap::RowXor) => d.is_output,
                    (Smem, Tmem, FragmentMap::Identity)
                    | (Reg | Tmem, Smem, FragmentMap::Identity)
                    | (Tmem, Smem, FragmentMap::RowXor) => s.dtype == d.dtype,
                    _ => false,
                };
                if !valid || tmem_slice.is_some() != (s.space == Tmem || d.space == Tmem) {
                    return Err(invalid());
                }
            }
            TileOpAttachment::LoopReuseWait { loop_depth, before_view } => {
                if !matches!(op, ScheduleOp::BarrierWait { slot: 0, .. })
                    || !sched.views.iter().any(|v| v.id == *before_view)
                {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!(
                            "LoopReuseWait requires ScheduleOp::BarrierWait with slot == 0 and valid before_view {before_view}"
                        ),
                    });
                }
                let mut depth = 0usize;
                for prev in &sched.ops[..*op_idx] {
                    match prev {
                        ScheduleOp::LoopStart { .. } => depth += 1,
                        ScheduleOp::LoopEnd { .. } => depth = depth.saturating_sub(1),
                        _ => {}
                    }
                }
                if usize::from(*loop_depth) >= depth {
                    return Err(TiledProgramError::InvalidAttachment {
                        op_idx: *op_idx,
                        detail: format!(
                            "LoopReuseWait loop_depth {loop_depth} exceeds enclosing loop depth {depth}"
                        ),
                    });
                }
            }
            TileOpAttachment::SubWg { .. } | TileOpAttachment::SharedBacking { .. } => {
                unreachable!("unwrapped above")
            }
        }
    }

    let shared_backing = prog.shared_backing_map()?;
    let eff_grid = persistent.map_or(sched.grid, PersistentGrid::logical_grid);

    for idx in 0..sched.ops.len() {
        prog.visit_writes(idx, |id, mode| {
            if mode != DrainMode::ReduceAdd {
                non_reduce_add_outputs.insert(id);
            }
        });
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
        for (a, &gd) in tm.global_shape.iter().enumerate() {
            if gd == 0 {
                return Err(TiledProgramError::InvalidGlobalShape {
                    view: tm.view_id,
                    detail: format!("axis {a}: global extent must be positive"),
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
            if matches!(m.source, TileIndexSource::GridDiv { div: 0, .. }) {
                return Err(TiledProgramError::InvalidTileDimMap {
                    view: tm.view_id,
                    detail: "GridDiv divisor must be >= 1".into(),
                });
            }
            if matches!(m.source, TileIndexSource::GridMod { modulus, .. } if modulus < 2) {
                return Err(TiledProgramError::InvalidTileDimMap {
                    view: tm.view_id,
                    detail: "GridMod modulus must be >= 2".into(),
                });
            }
            if let Some(d) = m.source.loop_depth()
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
    // referenced depths, and record enclosing trip-count tuples for ALL accesses, ALL non-ReduceAdd
    // writes (for disjointness), and UNCONDITIONAL non-ReduceAdd writes (for fresh-output coverage).
    let mut loop_stack: Vec<u64> = Vec::new();
    let mut masked_depth: usize = 0;
    let mut view_access_trips: BTreeMap<BufferId, BTreeSet<Vec<u64>>> = BTreeMap::new();
    let mut view_all_write_trips: BTreeMap<BufferId, BTreeSet<Vec<u64>>> = BTreeMap::new();
    let mut view_uncond_write_trips: BTreeMap<BufferId, BTreeSet<Vec<u64>>> = BTreeMap::new();
    let mut read_gmem_views: BTreeSet<BufferId> = BTreeSet::new();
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
            ScheduleOp::MaskedStart { .. } => {
                masked_depth += 1;
                continue;
            }
            ScheduleOp::MaskedEnd { .. } => {
                masked_depth = masked_depth.saturating_sub(1);
                continue;
            }
            _ => {}
        }
        let mut refs: Vec<BufferId> = Vec::new();
        let mut reads: Vec<BufferId> = Vec::new();
        match op {
            ScheduleOp::AsyncCopy { src, dst, .. } => {
                refs.extend([*src, *dst]);
                reads.push(*src);
            }
            ScheduleOp::GenericStore { dst, .. } => refs.push(*dst),
            ScheduleOp::Product { lhs, rhs, acc, .. } => {
                refs.extend([*lhs, *rhs, *acc]);
                reads.extend([*lhs, *rhs]);
            }
            ScheduleOp::Reduce { src, dst, .. } => {
                refs.extend([*src, *dst]);
                reads.push(*src);
                if let Some(TileOpAttachment::Reduce(kind)) = prog.op_attachment(op_idx) {
                    kind.visit_auxiliary_views(|id, is_read| {
                        refs.push(id);
                        if is_read {
                            reads.push(id);
                        }
                        Ok::<_, TiledProgramError>(())
                    })?;
                    if matches!(kind, ReduceKind::OnlineSoftmax { .. }) {
                        reads.push(*dst);
                    }
                    if let ReduceKind::OnlineSoftmax { kv_bounds_from, score_cfg, .. }
                        | ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Recompute {
                            scores: Some(ScoreTransform { kv_bounds_from, score_cfg, .. }), ..
                        }, .. } = kind
                    {
                        if let Some((id, _)) = *kv_bounds_from {
                            refs.push(id);
                        }
                        if let Some((id, _)) = score_cfg.q_bounds_from {
                            refs.push(id);
                        }
                    }
                    if let ReduceKind::FlashSoftmaxFinalize { q_bounds_from: Some((id, _)), .. }
                        | ReduceKind::SinkPullback { q_bounds_from: Some((id, _)), .. } = *kind
                    {
                        refs.push(id);
                    }
                }
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                refs.extend([*state, *input, *output]);
                reads.extend([*state, *input]);
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                refs.extend(inputs.iter().copied());
                reads.extend(inputs.iter().copied());
                refs.push(*output);
                match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::BlockQuantize { scales, .. }) => refs.push(*scales),
                    Some(TileOpAttachment::RowProgram { outputs, .. })
                    | Some(TileOpAttachment::RowPersistentReduce { outputs, .. }) => {
                        for &(oid, _) in outputs {
                            if oid != *output {
                                refs.push(oid);
                            }
                        }
                    }
                    Some(TileOpAttachment::RowReduceProgram { outputs, .. }) => {
                        for &oid in outputs {
                            if oid != *output {
                                refs.push(oid);
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        if let Some(TileOpAttachment::Drain(DrainMode::SymmetricMirror { acc_in: Some(id) })) = prog.op_attachment(op_idx) {
            refs.push(*id);
            reads.push(*id);
        }
        prog.visit_writes(op_idx, |vid, mode| {
            if mode != DrainMode::ReduceAdd && !loop_stack.contains(&0) {
                view_all_write_trips
                    .entry(vid)
                    .or_default()
                    .insert(loop_stack.clone());
                if masked_depth == 0 {
                    view_uncond_write_trips
                        .entry(vid)
                        .or_default()
                        .insert(loop_stack.clone());
                }
            }
        });
        read_gmem_views.extend(reads);
        for vid in refs {
            if let Some(tm) = map_by_view.get(&vid) {
                for m in &tm.mappings {
                    if let Some(d) = m.source.loop_depth()
                        && (d as usize) >= loop_stack.len()
                    {
                        return Err(TiledProgramError::InvalidTileDimMap {
                            view: vid,
                            detail: format!(
                                "op {op_idx} accesses loop-depth {d} mapped view {vid} outside enclosing loop (active depth {})",
                                loop_stack.len()
                            ),
                        });
                    }
                }
                view_access_trips
                    .entry(vid)
                    .or_default()
                    .insert(loop_stack.clone());
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum NormIndexSource {
        Grid(GridAxis),
        GridDiv(GridAxis, u32),
        GridMod(GridAxis, u32),
        LoopFwd(u32),
        LoopRev(u32),
    }

    type NormAxisTerms = (u64, Vec<(NormIndexSource, u64, u64)>);

    // Normalize per-axis `(Grid, GridDiv, GridMod, Loop, LoopReverse)` mappings for one concrete enclosing
    // loop trip tuple into `(const_off, active_terms)` using exact signed net steps:
    // `iv*fwd + (T-1-iv)*rev = min(fwd,rev)*(T-1) + net_iv*|fwd-rev|`.
    let normalize_axis =
        |tm: &ViewTileMap, axis: usize, trips: &[u64]| -> Result<NormAxisTerms, TiledProgramError> {
            let mut grid_steps: BTreeMap<GridAxis, u64> = BTreeMap::new();
            let mut grid_div_steps: BTreeMap<(GridAxis, u32), u64> = BTreeMap::new();
            let mut grid_mod_steps: BTreeMap<(GridAxis, u32), u64> = BTreeMap::new();
            let mut loop_steps: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
            let mut const_off = 0u64;
            for m in tm.mappings.iter().filter(|m| m.axis == axis) {
                match m.source {
                    TileIndexSource::Grid(ga) | TileIndexSource::GridDiv { axis: ga, div: 1 } => {
                        let e = grid_steps.entry(ga).or_insert(0);
                        *e = e.checked_add(m.step).ok_or_else(|| TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "combined grid tile step overflows u64".into(),
                        })?;
                    }
                    TileIndexSource::GridDiv { axis: ga, div } => {
                        let e = grid_div_steps.entry((ga, div)).or_insert(0);
                        *e = e.checked_add(m.step).ok_or_else(|| TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "combined GridDiv tile step overflows u64".into(),
                        })?;
                    }
                    TileIndexSource::GridMod { axis: ga, modulus } => {
                        let e = grid_mod_steps.entry((ga, modulus)).or_insert(0);
                        *e = e.checked_add(m.step).ok_or_else(|| TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "combined GridMod tile step overflows u64".into(),
                        })?;
                    }
                    TileIndexSource::Const => {
                        const_off = const_off.checked_add(m.step).ok_or_else(|| {
                            TiledProgramError::InvalidTileDimMap {
                                view: tm.view_id,
                                detail: "combined Const tile offset overflows u64".into(),
                            }
                        })?;
                    }
                    TileIndexSource::Loop(d) => {
                        let e = loop_steps.entry(d).or_insert((0, 0));
                        e.0 = e.0.checked_add(m.step).ok_or_else(|| TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "combined loop tile step overflows u64".into(),
                        })?;
                    }
                    TileIndexSource::LoopReverse(d) => {
                        let e = loop_steps.entry(d).or_insert((0, 0));
                        e.1 = e.1.checked_add(m.step).ok_or_else(|| TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "combined reverse loop tile step overflows u64".into(),
                        })?;
                    }
                }
            }
            let mut terms: Vec<(NormIndexSource, u64, u64)> = Vec::new();
            for (ga, step) in grid_steps {
                let extent = u64::from(eff_grid[ga.index()]);
                if extent > 1 && step > 0 {
                    terms.push((NormIndexSource::Grid(ga), extent, step));
                }
            }
            for ((ga, div), step) in grid_div_steps {
                let extent = u64::from(eff_grid[ga.index()]);
                let div_extent = extent.saturating_sub(1) / u64::from(div) + 1;
                if div_extent > 1 && step > 0 {
                    terms.push((NormIndexSource::GridDiv(ga, div), div_extent, step));
                }
            }
            for ((ga, modulus), step) in grid_mod_steps {
                let extent = u64::from(eff_grid[ga.index()]).min(u64::from(modulus));
                if extent > 1 && step > 0 {
                    terms.push((NormIndexSource::GridMod(ga, modulus), extent, step));
                }
            }
            for (d, (fwd, rev)) in loop_steps {
                let extent = trips
                    .get(d as usize)
                    .copied()
                    .unwrap_or(loop_max_trips[d as usize]);
                let max_idx = extent.saturating_sub(1);
                let min_s = fwd.min(rev);
                if min_s > 0 && max_idx > 0 {
                    let c = max_idx.checked_mul(min_s).ok_or_else(|| {
                        TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "normalized loop constant offset overflows u64".into(),
                        }
                    })?;
                    const_off = const_off.checked_add(c).ok_or_else(|| {
                        TiledProgramError::InvalidTileDimMap {
                            view: tm.view_id,
                            detail: "normalized constant offset sum overflows u64".into(),
                        }
                    })?;
                }
                let net_s = fwd.abs_diff(rev);
                if extent > 1 && net_s > 0 {
                    let src = if fwd >= rev {
                        NormIndexSource::LoopFwd(d)
                    } else {
                        NormIndexSource::LoopRev(d)
                    };
                    terms.push((src, extent, net_s));
                }
            }
            Ok((const_off, terms))
        };

    let mut predicated_oob_views = BTreeSet::new();
    let mut unpredicated_gmem_views = BTreeSet::new();
    let mut mask_depth = 0u32;
    for (op_idx, op) in sched.ops.iter().enumerate() {
        match op {
            ScheduleOp::MaskedStart { .. } => {
                mask_depth = mask_depth.saturating_add(1);
                continue;
            }
            ScheduleOp::MaskedEnd { .. } => {
                mask_depth = mask_depth.saturating_sub(1);
                continue;
            }
            _ => {}
        }
        let op_att = prog.op_attachment(op_idx);
        let is_pred = mask_depth > 0
            || matches!(
                op_att,
                Some(
                    TileOpAttachment::PredicatedOob
                        | TileOpAttachment::TmaTransfer { .. }
                        | TileOpAttachment::Hook { .. }
                        | TileOpAttachment::BlockQuantize { .. }
                        | TileOpAttachment::IndexedAdd { .. }
                )
            );
        let mut mark = |vid: BufferId, is_write: bool| {
            let allow_pred = is_pred
                && (!is_write
                    || sched.cluster[0] > 1
                    || !matches!(op_att, Some(TileOpAttachment::TmaTransfer { .. })));
            if sched.views.iter().any(|v| v.id == vid && v.space == MemorySpace::Gmem) {
                if allow_pred {
                    predicated_oob_views.insert(vid);
                } else {
                    unpredicated_gmem_views.insert(vid);
                }
            }
        };
        match op {
            ScheduleOp::AsyncCopy { src, dst, .. } => {
                mark(*src, false);
                mark(*dst, true);
            }
            ScheduleOp::Elementwise { inputs, .. } => {
                for &i in inputs {
                    mark(i, false);
                }
                prog.visit_writes(op_idx, |id, _| mark(id, true));
            }
            ScheduleOp::GenericStore { dst, .. } => mark(*dst, true),
            ScheduleOp::Reduce { src, dst, .. } => {
                mark(*src, false);
                mark(*dst, true);
            }
            ScheduleOp::Product { lhs, rhs, acc, .. } => {
                mark(*lhs, false);
                mark(*rhs, false);
                mark(*acc, true);
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                mark(*state, true);
                mark(*input, false);
                mark(*output, true);
            }
            _ => {}
        }
    }
    predicated_oob_views.retain(|v| !unpredicated_gmem_views.contains(v));

    let mut global_shapes = BTreeMap::new();
    let mut origins = BTreeMap::new();
    let mut views_needing_tail_bounds = BTreeSet::new();
    let mut norm_view_tuples: BTreeMap<BufferId, BTreeSet<Vec<NormAxisTerms>>> = BTreeMap::new();
    for v in &sched.views {
        if v.space != MemorySpace::Gmem {
            continue;
        }
        if let Some(tm) = map_by_view.get(&v.id) {
            global_shapes.insert(v.id, tm.global_shape.clone());
            let observed: Vec<Vec<u64>> = view_access_trips
                .get(&v.id)
                .filter(|s| !s.is_empty())
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_else(|| vec![loop_max_trips.clone()]);
            let mut tuple_set: BTreeSet<Vec<NormAxisTerms>> = BTreeSet::new();
            for trips in &observed {
                let mut axes_norm = Vec::with_capacity(v.shape.len());
                // Check per-axis exact normalized maximum tile origin and tail overhang for this trip tuple.
                for axis in 0..v.shape.len() {
                    let (const_off, terms) = normalize_axis(tm, axis, trips)?;
                    let mut max_origin = const_off;
                    for &(_, extent, step) in &terms {
                        let max_idx = extent.saturating_sub(1);
                        max_origin = max_origin
                            .checked_add(max_idx.checked_mul(step).ok_or_else(|| {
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
                    let bounds = origins.entry((v.id, axis)).or_insert(TileOrigins {
                        last: max_origin, previous: None,
                    });
                    bounds.include(max_origin);
                    if let Some(step) = terms.iter().map(|&(_, _, step)| step).min() {
                        bounds.include(max_origin - step);
                    }
                    let gdim = tm.global_shape[axis];
                    if max_origin >= gdim {
                        if predicated_oob_views.contains(&v.id) {
                            views_needing_tail_bounds.insert(v.id);
                        } else {
                            return Err(TiledProgramError::OutOfBoundsTileOrigin {
                                view: v.id,
                                axis,
                                max_origin,
                                global_dim: gdim,
                            });
                        }
                    }
                    if max_origin.saturating_add(v.shape[axis]) > gdim {
                        views_needing_tail_bounds.insert(v.id);
                    }
                    axes_norm.push((const_off, terms));
                }
                tuple_set.insert(axes_norm);
            }
            norm_view_tuples.insert(v.id, tuple_set);
        } else {
            global_shapes.insert(v.id, v.shape.clone());
        }
    }

    for (&alias_id, &backing_id) in &shared_backing {
        if alias_id == backing_id || shared_backing.contains_key(&backing_id) {
            return Err(TiledProgramError::InvalidAlias {
                output: alias_id,
                input: backing_id,
                detail: "shared_backing must map an alias view directly to a distinct canonical backing view".into(),
            });
        }
        let (Some(av), Some(bv)) = (
            sched.views.iter().find(|v| v.id == alias_id),
            sched.views.iter().find(|v| v.id == backing_id),
        ) else {
            return Err(TiledProgramError::InvalidAlias {
                output: alias_id,
                input: backing_id,
                detail: "shared_backing references unknown view".into(),
            });
        };
        if av.space != MemorySpace::Gmem
            || bv.space != MemorySpace::Gmem
            || av.dtype != bv.dtype
            || av.is_output != bv.is_output
            || av.major_to_minor != bv.major_to_minor
            || global_shapes.get(&alias_id) != global_shapes.get(&backing_id)
        {
            return Err(TiledProgramError::InvalidAlias {
                output: alias_id,
                input: backing_id,
                detail: "shared_backing views must both be GMEM with identical dtype, direction, layout, and global_shape".into(),
            });
        }
        if av.is_output && av.shape != bv.shape {
            return Err(TiledProgramError::InvalidAlias {
                output: alias_id,
                input: backing_id,
                detail: "shared_backing output views must share matching tile shape".into(),
            });
        }
    }

    provenance::validate_reduction_gmem_provenance(
        prog,
        &map_by_view,
        &views_needing_tail_bounds,
        access_plan.map(|p| &p.consumer_ring_bindings),
    )?;

    // Prove BOTH multi-CTA / multi-program output write disjointness AND fresh-output full domain
    // coverage (`[0..global_shape[axis])` with zero leading offset, zero stride gaps, and zero
    // unwritten tail) from ONE normalized write map per GMEM output view.
    let active_grid_axes: Vec<GridAxis> = GridAxis::ALL
        .into_iter()
        .filter(|&ga| eff_grid[ga.index()] > 1)
        .collect();
    let normalize_trips_set = |tm: &ViewTileMap,
                               trips_set: &BTreeSet<Vec<u64>>|
     -> Result<BTreeSet<Vec<NormAxisTerms>>, TiledProgramError> {
        let mut out = BTreeSet::new();
        for trips in trips_set {
            let mut axes_norm = Vec::with_capacity(tm.global_shape.len());
            for axis in 0..tm.global_shape.len() {
                axes_norm.push(normalize_axis(tm, axis, trips)?);
            }
            out.insert(axes_norm);
        }
        Ok(out)
    };
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum AxisSourceKey {
        Grid(GridAxis),
        Loop(u32),
    }
    let collapse_axis_factors = |terms: &[(NormIndexSource, u64, u64)],
                                 include_loops: bool|
     -> Vec<(u64, u64)> {
        let mut by_grid: BTreeMap<GridAxis, Vec<(u64, u64)>> = BTreeMap::new();
        let mut factors: Vec<(u64, u64)> = Vec::new();
        for &(src, ext, step) in terms {
            match src {
                NormIndexSource::Grid(ga) => by_grid.entry(ga).or_default().push((1, step)),
                NormIndexSource::GridDiv(ga, div) => {
                    by_grid.entry(ga).or_default().push((u64::from(div), step));
                }
                NormIndexSource::GridMod(_, _) => {
                    factors.push((step, ext.saturating_sub(1).saturating_mul(step)));
                }
                NormIndexSource::LoopFwd(_) | NormIndexSource::LoopRev(_) => {
                    if include_loops {
                        factors.push((step, ext.saturating_sub(1).saturating_mul(step)));
                    }
                }
            }
        }
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            a
        };
        for (ga, entries) in by_grid {
            let gext = u64::from(eff_grid[ga.index()]);
            let max_idx = gext.saturating_sub(1);
            let max_val = entries.iter().fold(0u64, |acc, &(div, step)| {
                acc.saturating_add((max_idx / div).saturating_mul(step))
            });
            // All terms sharing one `GridAxis` move in lockstep with `x in 0..gext`: the jump at
            // `x -> x + 1` sums every term whose divisor divides `x + 1`. Track reachable LCMs
            // `< gext` -> max step sum, merging duplicate states at each divisor.
            let mut lcm_sums: BTreeMap<u64, u64> = BTreeMap::new();
            lcm_sums.insert(1, 0);
            for &(div, step) in &entries {
                if div >= gext {
                    continue;
                }
                let updates: Vec<(u64, u64)> = lcm_sums
                    .iter()
                    .filter_map(|(&cur_lcm, &cur_sum)| {
                        let g = gcd(cur_lcm, div);
                        let next_lcm = (cur_lcm / g).checked_mul(div)?;
                        (next_lcm < gext).then_some((next_lcm, cur_sum.saturating_add(step)))
                    })
                    .collect();
                for (next_lcm, next_sum) in updates {
                    let slot = lcm_sums.entry(next_lcm).or_insert(0);
                    *slot = (*slot).max(next_sum);
                }
            }
            let max_jump = lcm_sums.values().copied().max().unwrap_or(0);
            factors.push((max_jump, max_val));
        }
        factors.sort_by_key(|&(max_jump, _)| max_jump);
        factors
    };
    let check_axis_single_tuple_coverage = |view_id: BufferId,
                                            axis: usize,
                                            tile_w: u64,
                                            gdim: u64,
                                            (const_off, terms): &NormAxisTerms|
     -> Result<(), TiledProgramError> {
        if *const_off > 0 {
            return Err(TiledProgramError::IncompleteOutputCoverage {
                view: view_id,
                axis,
                detail: format!("leading region [0..{const_off}) unwritten"),
            });
        }
        let mut span = tile_w;
        for (max_jump, max_val) in collapse_axis_factors(terms, true) {
            if max_jump > span {
                return Err(TiledProgramError::IncompleteOutputCoverage {
                    view: view_id,
                    axis,
                    detail: format!("gap [{span}..{max_jump}) unwritten (stride {max_jump} > span {span})"),
                });
            }
            span = span.saturating_add(max_val);
        }
        if span < gdim {
            return Err(TiledProgramError::IncompleteOutputCoverage {
                view: view_id,
                axis,
                detail: format!("trailing region [{span}..{gdim}) unwritten"),
            });
        }
        Ok(())
    };

    for v in sched
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Gmem && v.is_output && !shared_backing.contains_key(&v.id))
    {
        let members: Vec<&TensorView> = std::iter::once(v)
            .chain(
                sched
                    .views
                    .iter()
                    .filter(|u| shared_backing.get(&u.id) == Some(&v.id)),
            )
            .collect();
        if members.iter().all(|m| {
            reduce_add_outputs.contains(&m.id)
                && !non_reduce_add_outputs.contains(&m.id)
                && !read_gmem_views.contains(&m.id)
        }) {
            continue;
        }
        let is_fresh = v.aliased_input.is_none();
        let Some(tm) = map_by_view.get(&v.id).copied() else {
            if !active_grid_axes.is_empty() {
                return Err(TiledProgramError::OverlappingOutputTiles {
                    view: v.id,
                    grid_axis: active_grid_axes[0],
                });
            }
            if is_fresh
                && members.iter().all(|m| {
                    view_uncond_write_trips
                        .get(&m.id)
                        .is_none_or(|s| s.is_empty())
                })
            {
                return Err(TiledProgramError::IncompleteOutputCoverage {
                    view: v.id,
                    axis: 0,
                    detail: "fresh output has no unconditional write".into(),
                });
            }
            continue;
        };

        // Build normalized write tuple sets from ONE write-side source of truth across all
        // sibling windows sharing this canonical backing output tensor.
        let mut all_write_tuples = BTreeSet::new();
        let mut uncond_write_tuples = BTreeSet::new();
        let mut sibling_write_tuples: Vec<BTreeSet<Vec<NormAxisTerms>>> = Vec::with_capacity(members.len());
        for m in &members {
            let Some(mtm) = map_by_view.get(&m.id).copied() else {
                return Err(TiledProgramError::OverlappingOutputTiles {
                    view: m.id,
                    grid_axis: active_grid_axes.first().copied().unwrap_or(GridAxis::X),
                });
            };
            let m_all = match view_all_write_trips.get(&m.id) {
                Some(ts) if !ts.is_empty() => normalize_trips_set(mtm, ts)?,
                _ => norm_view_tuples.get(&m.id).cloned().unwrap_or_default(),
            };
            let m_uncond = match view_uncond_write_trips.get(&m.id) {
                Some(ts) if !ts.is_empty() => normalize_trips_set(mtm, ts)?,
                _ => BTreeSet::new(),
            };
            all_write_tuples.extend(m_all.iter().cloned());
            uncond_write_tuples.extend(m_uncond);
            sibling_write_tuples.push(m_all);
        }
        // When multiple sibling views share one backing output tensor, prove they occupy
        // strictly disjoint CTA-local intervals on at least one axis.
        if sibling_write_tuples.len() > 1 {
            let sibling_axis_disjoint = (0..v.shape.len()).any(|ax| {
                let mut intervals: Vec<(u64, u64)> = Vec::new();
                for s_set in &sibling_write_tuples {
                    if s_set.is_empty() {
                        return false;
                    }
                    for t in s_set {
                        let lo = t[ax].0;
                        let mut span = v.shape[ax];
                        for &(src, ext, step) in &t[ax].1 {
                            if matches!(src, NormIndexSource::LoopFwd(_) | NormIndexSource::LoopRev(_)) {
                                span = span.saturating_add((ext - 1).saturating_mul(step));
                            }
                        }
                        intervals.push((lo, lo.saturating_add(span)));
                    }
                }
                intervals.sort_unstable();
                intervals.windows(2).all(|w| w[0].1 <= w[1].0)
            });
            if !sibling_axis_disjoint {
                return Err(TiledProgramError::OverlappingOutputTiles {
                    view: v.id,
                    grid_axis: active_grid_axes.first().copied().unwrap_or(GridAxis::X),
                });
            }
        }

        // 1. Multi-CTA disjointness over ALL writes (including masked writes).
        if !active_grid_axes.is_empty() {
            if all_write_tuples.is_empty() {
                return Err(TiledProgramError::OverlappingOutputTiles {
                    view: v.id,
                    grid_axis: active_grid_axes[0],
                });
            }
            let mut covered_axes = BTreeSet::new();
            for tensor_axis in 0..v.shape.len() {
                let first_tuple = all_write_tuples.iter().next().expect("non-empty write tuples");
                let grid_terms: Vec<(GridAxis, u64, u64)> = first_tuple[tensor_axis]
                    .1
                    .iter()
                    .filter_map(|&(src, ext, step)| match src {
                        NormIndexSource::Grid(ga) => Some((ga, ext, step)),
                        NormIndexSource::GridDiv(_, _)
                        | NormIndexSource::GridMod(_, _)
                        | NormIndexSource::LoopFwd(_)
                        | NormIndexSource::LoopRev(_) => None,
                    })
                    .collect();
                let Some(&(first_grid_axis, _, _)) = grid_terms.first() else {
                    continue;
                };
                let min_const = all_write_tuples
                    .iter()
                    .map(|t| t[tensor_axis].0)
                    .min()
                    .unwrap_or(0);
                let max_const = all_write_tuples
                    .iter()
                    .map(|t| t[tensor_axis].0)
                    .max()
                    .unwrap_or(0);
                let mut loop_dir: BTreeMap<u32, bool> = BTreeMap::new();
                let mut loop_consistent = min_const == max_const;
                let mut max_loop_ext: BTreeMap<(NormIndexSource, u64), u64> = BTreeMap::new();
                for t in &all_write_tuples {
                    for &(src, ext, step) in &t[tensor_axis].1 {
                        match src {
                            NormIndexSource::Grid(_) => {}
                            NormIndexSource::GridDiv(_, _) | NormIndexSource::GridMod(_, _) => {
                                let e = max_loop_ext.entry((src, step)).or_insert(0);
                                *e = (*e).max(ext);
                            }
                            NormIndexSource::LoopFwd(d) => {
                                if let Some(&prev) = loop_dir.get(&d)
                                    && !prev
                                {
                                    loop_consistent = false;
                                }
                                loop_dir.insert(d, true);
                                let e = max_loop_ext.entry((src, step)).or_insert(0);
                                *e = (*e).max(ext);
                            }
                            NormIndexSource::LoopRev(d) => {
                                if let Some(&prev) = loop_dir.get(&d)
                                    && prev
                                {
                                    loop_consistent = false;
                                }
                                loop_dir.insert(d, false);
                                let e = max_loop_ext.entry((src, step)).or_insert(0);
                                *e = (*e).max(ext);
                            }
                        }
                    }
                }
                if loop_consistent {
                    let mut terms: Vec<(NormIndexSource, u64, u64)> = grid_terms
                        .iter()
                        .map(|&(ga, ext, step)| (NormIndexSource::Grid(ga), ext, step))
                        .chain(
                            max_loop_ext
                                .into_iter()
                                .map(|((src, step), ext)| (src, ext, step)),
                        )
                        .collect();
                    terms.sort_by_key(|&(src, _, step)| {
                        (step, !matches!(src, NormIndexSource::Grid(_)))
                    });
                    let mut span = v.shape[tensor_axis];
                    let mut seen_grid: Option<GridAxis> = None;
                    for (src, extent, step) in terms {
                        match src {
                            NormIndexSource::Grid(ga) => {
                                if step < span {
                                    return Err(TiledProgramError::OverlappingOutputTiles {
                                        view: v.id,
                                        grid_axis: ga,
                                    });
                                }
                                covered_axes.insert(ga);
                                seen_grid = Some(ga);
                            }
                            NormIndexSource::GridDiv(_, _)
                            | NormIndexSource::GridMod(_, _)
                            | NormIndexSource::LoopFwd(_)
                            | NormIndexSource::LoopRev(_) => {
                                if step < span && seen_grid.is_some() {
                                    return Err(TiledProgramError::OverlappingOutputTiles {
                                        view: v.id,
                                        grid_axis: seen_grid.unwrap_or(first_grid_axis),
                                    });
                                }
                            }
                        }
                        span = (extent - 1)
                            .saturating_mul(step)
                            .saturating_add(span);
                    }
                } else {
                    let mut max_end = min_const.saturating_add(v.shape[tensor_axis]);
                    for t in &all_write_tuples {
                        let mut end = t[tensor_axis].0.saturating_add(v.shape[tensor_axis]);
                        for &(src, ext, step) in &t[tensor_axis].1 {
                            if !matches!(src, NormIndexSource::Grid(_)) {
                                end = end.saturating_add((ext - 1).saturating_mul(step));
                            }
                        }
                        max_end = max_end.max(end);
                    }
                    let mut span = max_end.saturating_sub(min_const);
                    let mut gterms = grid_terms;
                    gterms.sort_by_key(|&(_, _, step)| step);
                    for (ga, extent, step) in gterms {
                        if step < span {
                            return Err(TiledProgramError::OverlappingOutputTiles {
                                view: v.id,
                                grid_axis: ga,
                            });
                        }
                        covered_axes.insert(ga);
                        span = (extent - 1)
                            .saturating_mul(step)
                            .saturating_add(span);
                    }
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

        // 2. Fresh-output full coverage over UNCONDITIONAL writes (even on 1-CTA grids).
        if is_fresh {
            if uncond_write_tuples.is_empty() {
                return Err(TiledProgramError::IncompleteOutputCoverage {
                    view: v.id,
                    axis: 0,
                    detail: "fresh output has no unconditional write".into(),
                });
            }
            // Reject coupled index sources shared across any two translated axes (even when an
            // axis has `tile >= global`, because a non-zero step shifts its covered window across
            // iterations — e.g. tile `[1, 2]` into `[2, 2]` with `Loop(0)` step 1 on both axes
            // leaves `(1, 0)` unwritten).
            let mut tiled_sources: BTreeMap<AxisSourceKey, usize> = BTreeMap::new();
            for tensor_axis in 0..v.shape.len() {
                let any_translated = uncond_write_tuples
                    .iter()
                    .any(|t| t[tensor_axis].0 > 0 || !t[tensor_axis].1.is_empty());
                if !any_translated && v.shape[tensor_axis] >= tm.global_shape[tensor_axis] {
                    continue;
                }
                let mut axis_keys = BTreeSet::new();
                for t in &uncond_write_tuples {
                    for &(src, _, _) in &t[tensor_axis].1 {
                        let key = match src {
                            NormIndexSource::Grid(ga)
                            | NormIndexSource::GridDiv(ga, _)
                            | NormIndexSource::GridMod(ga, _) => {
                                AxisSourceKey::Grid(ga)
                            }
                            NormIndexSource::LoopFwd(d) | NormIndexSource::LoopRev(d) => {
                                AxisSourceKey::Loop(d)
                            }
                        };
                        axis_keys.insert(key);
                    }
                }
                for key in axis_keys {
                    if let Some(&prev_axis) = tiled_sources.get(&key)
                        && prev_axis != tensor_axis
                    {
                        return Err(TiledProgramError::IncompleteOutputCoverage {
                            view: v.id,
                            axis: tensor_axis,
                            detail: format!(
                                "index source {key:?} coupled across translated axes {prev_axis} and {tensor_axis}"
                            ),
                        });
                    }
                    tiled_sources.insert(key, tensor_axis);
                }
            }

            // If multiple write tuples vary on >=2 axes simultaneously, Cartesian projection is
            // unsound unless at least one single write tuple covers all axes on its own.
            let varying_axes = (0..v.shape.len())
                .filter(|&a| {
                    uncond_write_tuples
                        .iter()
                        .map(|t| &t[a])
                        .collect::<BTreeSet<_>>()
                        .len()
                        > 1
                })
                .count();
            if varying_axes >= 2 {
                let any_full_tuple = uncond_write_tuples.iter().any(|t| {
                    (0..v.shape.len()).all(|a| {
                        check_axis_single_tuple_coverage(
                            v.id,
                            a,
                            v.shape[a],
                            tm.global_shape[a],
                            &t[a],
                        )
                        .is_ok()
                    })
                });
                if !any_full_tuple {
                    return Err(TiledProgramError::IncompleteOutputCoverage {
                        view: v.id,
                        axis: 0,
                        detail: "multi-loop writes vary across multiple axes without full box coverage".into(),
                    });
                }
                continue;
            }

            for tensor_axis in 0..v.shape.len() {
                let tile_w = v.shape[tensor_axis];
                let gdim = tm.global_shape[tensor_axis];
                if uncond_write_tuples.len() == 1 {
                    let only = uncond_write_tuples.iter().next().expect("single write tuple");
                    check_axis_single_tuple_coverage(v.id, tensor_axis, tile_w, gdim, &only[tensor_axis])?;
                    continue;
                }
                // Multiple sibling-loop write tuples varying on at most this one axis: compute
                // exact per-tuple CTA-local interval `[lo_t, hi_t)`, merge to one contiguous
                // `[0, cta_hi)`, then apply the shared correlated grid factors with zero gap.
                let first_tuple = uncond_write_tuples.iter().next().expect("non-empty write tuples");
                let grid_factors = collapse_axis_factors(&first_tuple[tensor_axis].1, false);
                let mut local_intervals: Vec<(u64, u64)> = Vec::with_capacity(uncond_write_tuples.len());
                for t in &uncond_write_tuples {
                    let lo = t[tensor_axis].0;
                    let mut lterms: Vec<(u64, u64)> = t[tensor_axis]
                        .1
                        .iter()
                        .filter_map(|&(src, ext, step)| match src {
                            NormIndexSource::Grid(_)
                            | NormIndexSource::GridDiv(_, _)
                            | NormIndexSource::GridMod(_, _) => None,
                            NormIndexSource::LoopFwd(_) | NormIndexSource::LoopRev(_) => Some((ext, step)),
                        })
                        .collect();
                    lterms.sort_by_key(|&(_, step)| step);
                    let mut lspan = tile_w;
                    for (ext, step) in lterms {
                        if step > lspan {
                            return Err(TiledProgramError::IncompleteOutputCoverage {
                                view: v.id,
                                axis: tensor_axis,
                                detail: format!(
                                    "loop gap [{}..{}) unwritten inside sibling write",
                                    lo.saturating_add(lspan),
                                    lo.saturating_add(step)
                                ),
                            });
                        }
                        lspan = (ext - 1).saturating_mul(step).saturating_add(lspan);
                    }
                    local_intervals.push((lo, lo.saturating_add(lspan)));
                }
                local_intervals.sort_unstable();
                let mut merged: Vec<(u64, u64)> = Vec::new();
                for (lo, hi) in local_intervals {
                    if let Some(last) = merged.last_mut()
                        && lo <= last.1
                    {
                        last.1 = last.1.max(hi);
                    } else {
                        merged.push((lo, hi));
                    }
                }
                if merged.len() != 1 || merged[0].0 > 0 {
                    return Err(TiledProgramError::IncompleteOutputCoverage {
                        view: v.id,
                        axis: tensor_axis,
                        detail: format!("CTA-local write union {merged:?} does not contiguously start at 0"),
                    });
                }
                let mut span = merged[0].1;
                for (max_jump, max_val) in grid_factors {
                    if max_jump > span {
                        return Err(TiledProgramError::IncompleteOutputCoverage {
                            view: v.id,
                            axis: tensor_axis,
                            detail: format!("gap [{span}..{max_jump}) unwritten (grid stride {max_jump} > span {span})"),
                        });
                    }
                    span = span.saturating_add(max_val);
                }
                if span < gdim {
                    return Err(TiledProgramError::IncompleteOutputCoverage {
                        view: v.id,
                        axis: tensor_axis,
                        detail: format!("trailing region [{span}..{gdim}) unwritten"),
                    });
                }
            }
        }
    }

    // Validate aliased GMEM output views:
    // 1. Disallow aliasing a live input into a zeroed `DrainMode::ReduceAdd` output.
    // 2. Require identical backing global shape, layout (`major_to_minor`), and dtype.
    // 3. On multi-CTA grids (`active_grid_axes` non-empty), require identical normalized tile
    //    mapping tuple sets across every observed enclosing loop tuple so each CTA reads and
    //    writes strictly its own disjoint partition of the shared backing buffer.
    let canonical_norm_set = |vid: BufferId, rank: usize| -> BTreeSet<Vec<NormAxisTerms>> {
        norm_view_tuples.get(&vid).cloned().unwrap_or_else(|| {
            let mut s = BTreeSet::new();
            s.insert(vec![(0, Vec::new()); rank]);
            s
        })
    };
    for out_v in sched
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Gmem && v.is_output)
    {
        let Some(in_id) = out_v.aliased_input else {
            continue;
        };
        if reduce_add_outputs.contains(&out_v.id) {
            return Err(TiledProgramError::InvalidAlias {
                output: out_v.id,
                input: in_id,
                detail: "cannot alias live input into zeroed DrainMode::ReduceAdd output".into(),
            });
        }
        let Some(in_v) = sched.views.iter().find(|v| v.id == in_id) else {
            return Err(TiledProgramError::InvalidAlias {
                output: out_v.id,
                input: in_id,
                detail: "unknown aliased input view".into(),
            });
        };
        let out_gshape = &global_shapes[&out_v.id];
        let in_gshape = global_shapes.get(&in_id).unwrap_or(&in_v.shape);
        if in_v.space != MemorySpace::Gmem
            || in_v.dtype != out_v.dtype
            || in_v.major_to_minor != out_v.major_to_minor
            || in_gshape != out_gshape
        {
            return Err(TiledProgramError::InvalidAlias {
                output: out_v.id,
                input: in_id,
                detail: format!(
                    "backing shape/layout/dtype mismatch: out={out_gshape:?}/{:?}/{:?} vs in={in_gshape:?}/{:?}/{:?}",
                    out_v.major_to_minor, out_v.dtype, in_v.major_to_minor, in_v.dtype
                ),
            });
        }
        if !active_grid_axes.is_empty()
            && (in_v.shape != out_v.shape
                || canonical_norm_set(out_v.id, out_v.shape.len())
                    != canonical_norm_set(in_id, in_v.shape.len()))
        {
            return Err(TiledProgramError::InvalidAlias {
                output: out_v.id,
                input: in_id,
                detail: "multi-CTA aliased GMEM input and output must share identical tile shape and index mappings".into(),
            });
        }
    }

    Ok(TiledProgramReport {
        global_shapes, origins, persistent,
        views_needing_tail_bounds,
        reduce_add_outputs,
        max_loop_depth,
        loop_max_trips,
    })
}

// All single-role builders use the same validation and grid conventions. Synchronization
// for implicit shared-memory hazards belongs to the backend. No named mbarrier is needed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tiled_program(
    name: impl Into<String>,
    kernel: (KernelFamily, LaunchVariant),
    grid: [u32; 3],
    block_threads: u32,
    views: Vec<TensorView>,
    ops: Vec<ScheduleOp>,
    grid_remap: GridRemap,
    tile_maps: Vec<ViewTileMap>,
    op_attachments: BTreeMap<usize, TileOpAttachment>,
) -> Result<TiledProgram, TiledProgramError> {
    let prog = TiledProgram {
        schedule: KernelSchedule::uniform_single_role(
            name, kernel.0, kernel.1, grid, block_threads, views, ops,
        ),
        grid_remap,
        tile_maps,
        op_attachments,
        physical_layout: None,
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

#[derive(Default)]
pub(crate) struct TileViews(pub(crate) Vec<TensorView>);

impl TileViews {
    pub(crate) fn add(
        &mut self,
        dtype: ScalarDType,
        shape: Vec<u64>,
        names: &[&str],
        space: MemorySpace,
        is_output: bool,
    ) -> BufferId {
        let id = self.0.len() as BufferId;
        self.0.push(TensorView::row_major(id, dtype, shape, names, space, is_output));
        id
    }
}

/// A sum of matrix products over independent reduction dimensions.
/// Inputs appear as alternating left/right pairs. All pairs are staged
/// before the first product so independent transfers can overlap. Each
/// output panel has a single owner, including a partial last panel.
pub fn build_tiled_product_sum(
    name: impl Into<String>, [m, n]: [u32; 2], panel: u32, terms: &[(u32, [bool; 2])],
    dtype: ScalarDType, stage_space: MemorySpace, block_threads: u32,
) -> Result<TiledProgram, TiledProgramError> {
    if m == 0 || n == 0 || panel == 0 || terms.is_empty() || terms.iter().any(|(k, _)| *k == 0) {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0, detail: "a product sum needs positive matrix and panel dimensions".into(),
        });
    }
    let (rows, cols, stride) = (u64::from(m), u64::from(n), u64::from(panel));
    let mut views = TileViews::default();
    let mut ops = Vec::new();
    let mut maps = Vec::new();
    let mut products = Vec::with_capacity(terms.len());
    let column = |axis| TileDimMap { axis, source: TileIndexSource::Grid(GridAxis::X), step: stride };
    for &(k, [tl, tr]) in terms {
        let depth = u64::from(k);
        let a = if tl { [depth, rows] } else { [rows, depth] };
        let b = if tr { [stride, depth] } else { [depth, stride] };
        let mut stage = |shape: [u64; 2], axes: [&str; 2], axis: Option<usize>| {
            let src = views.add(dtype, shape.to_vec(), &axes, MemorySpace::Gmem, false);
            let dst = views.add(dtype, shape.to_vec(), &axes, stage_space, false);
            let mut global = shape.to_vec();
            if let Some(i) = axis { global[i] = cols; }
            maps.push(ViewTileMap { view_id: src, global_shape: global, mappings: axis.into_iter().map(column).collect() });
            push_copy(&mut ops, &views, src, dst);
            dst
        };
        let lhs = stage(a, if tl { ["k", "m"] } else { ["m", "k"] }, None);
        let rhs = stage(b, if tr { ["n", "k"] } else { ["k", "n"] }, Some(usize::from(!tr)));
        products.push((lhs, rhs, k, tl, tr));
    }
    let mut attachments = BTreeMap::new();
    let make_acc = |views: &mut TileViews, space, output| {
        views.add(ScalarDType::F32, vec![rows, stride], &["m", "n"], space, output)
    };
    let state = make_acc(&mut views, stage_space, false);
    for (term, (lhs, rhs, k, transpose_lhs, transpose_rhs)) in products.into_iter().enumerate() {
        let acc = if term == 0 { state } else { make_acc(&mut views, stage_space, false) };
        attachments.insert(ops.len(), TileOpAttachment::Product { transpose_lhs, transpose_rhs });
        ops.push(ScheduleOp::Product { lhs, rhs, acc, m, n: panel, k, cta_group: 1, role: 0 });
        if term != 0 {
            ops.push(ScheduleOp::ScanStep { state, input: acc, output: state, role: 0 });
        }
    }
    let out = make_acc(&mut views, MemorySpace::Gmem, true);
    maps.push(ViewTileMap { view_id: out, global_shape: vec![rows, cols], mappings: vec![column(1)] });
    push_copy(&mut ops, &views, state, out);
    tiled_program(
        name, (KernelFamily::Gemm, LaunchVariant::Main), [n.div_ceil(panel), 1, 1],
        block_threads, views.0, ops, GridRemap::Identity, maps, attachments,
    )
}

fn row_grid(rows: u64, tile_rows: u64) -> Result<u32, TiledProgramError> {
    u32::try_from(rows.div_ceil(tile_rows)).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "grid X overflows u32".into(),
    })
}

struct ChunkGrid {
    c64: u64,
    views: TileViews,
    inputs: [BufferId; 3],
    dk32: u32,
    dv32: u32,
    num_chunks: u64,
    h_chunks_rows: u64,
}

impl ChunkGrid {
    fn new(
        (seq_len, dk, dv): (u64, u64, u64),
        chunk_size: u32,
        dtype: ScalarDType,
        scale: f32,
    ) -> Result<Self, TiledProgramError> {
        let chunk = u64::from(chunk_size);
        let invalid = |detail: &str| TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: detail.into(),
        };
        if seq_len == 0 || dk == 0 || dv == 0 || chunk == 0
            || !seq_len.is_multiple_of(chunk) || !scale.is_finite()
        {
            return Err(invalid("chunk recurrence requires positive dimensions, whole chunks and finite scale"));
        }
        let num_chunks = seq_len / chunk;
        let mut views = TileViews::default();
        let mut input = |width, axis| views.add(dtype, vec![chunk, width], &["c", axis], MemorySpace::Gmem, false);
        let inputs = [input(dk, "dk"), input(dk, "dk"), input(dv, "dv")];
        Ok(Self {
            c64: chunk,
            views,
            inputs,
            dk32: u32::try_from(dk).map_err(|_| invalid("dk overflows u32"))?,
            dv32: u32::try_from(dv).map_err(|_| invalid("dv overflows u32"))?,
            num_chunks,
            h_chunks_rows: num_chunks.checked_mul(dk).ok_or_else(|| invalid("chunk tape overflows u64"))?,
        })
    }
}

fn push_decay(
    ops: &mut Vec<ScheduleOp>,
    attachments: &mut BTreeMap<usize, TileOpAttachment>,
    src: BufferId,
    dst: BufferId,
    g_view: Option<BufferId>,
    scale_bits: u32,
    mode: ChunkDecayMode,
) {
    attachments.insert(
        ops.len(),
        TileOpAttachment::Reduce(ReduceKind::ChunkDecay {
            g_view,
            starts_view: None,
            seq_bounds_from: None,
            scale_bits,
            mode,
            base2: false,
        }),
    );
    ops.push(ScheduleOp::Reduce { src, dst, axis: 1, role: 0 });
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
    if split_k == 0 {
        return Err(TiledProgramError::InvalidGridRemap("split_k must be positive".into()));
    }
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
    tiled_program(
        name, (KernelFamily::Gemm, LaunchVariant::Main), [gx, gy, split_k],
        block_threads, views, ops, grid_remap, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic FlashAttention backward [`TiledProgram`] lowering identically
/// to BOTH NVIDIA PTX (`MemorySpace::Smem`) and Google Cloud TPU Mosaic MLIR (`MemorySpace::Vmem`).
///
/// Mathematical guarantees:
/// - Computes `D_i = sum_k P_ik * dP_ik` **directly in FP32** across all KV tiles in Pass 1 (never
///   `rowsum(bf16(o) * do)`), guaranteeing bit-exact zero `dQ` on single-key / document-start rows
///   and avoiding BF16 near-cancellation blowup.
/// - Forces `P_ij = 0.0` and `dS_ij = 0.0` on masked, out-of-bounds, and non-finite-LSE rows so
///   padding, `segment_ids`, causal masks, and separable additive bias remain strictly finite in
///   `dQ`, `dK`, `dV`, and `D`.
///
/// GMEM operand order: `[Q, K, V, dO, LSE, mask?, bias?]`.
/// GMEM output order: `[dQ, dK, dV, D]` (all F32; `dQ`/`D` disjoint `Store`, `dK`/`dV` `ReduceAdd`).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_flash_attention_bwd_program(
    name: impl Into<String>,
    (seq_q, seq_kv, head_dim): (u64, u64, u64),
    (tile_q, tile_kv): (u32, u32),
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    grid_remap: GridRemap,
    scale: f32,
    has_mask: bool,
    has_bias: bool,
) -> Result<TiledProgram, TiledProgramError> {
    let (tq64, tk64, d64) = (u64::from(tile_q), u64::from(tile_kv), head_dim);
    let d32 = u32::try_from(head_dim).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "head_dim overflows u32".into(),
    })?;
    if seq_q == 0 || seq_kv == 0 || d64 == 0 || tq64 == 0 || tk64 == 0 || !scale.is_finite() {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "FlashAttention backward dimensions, tiles, and scale must be positive/finite".into(),
        });
    }
    let gx = row_grid(seq_q, tq64)?;
    let kv_tiles = seq_kv.div_ceil(tk64);

    let mut views = TileViews::default();
    let mut tile_maps = Vec::new();

    // GMEM inputs: Q, K, V, dO, LSE, optional mask, optional bias
    let q_g = views.add(dtype, vec![tq64, d64], &["q", "d"], MemorySpace::Gmem, false);
    let k_g = views.add(dtype, vec![tk64, d64], &["k", "d"], MemorySpace::Gmem, false);
    let v_g = views.add(dtype, vec![tk64, d64], &["k", "d"], MemorySpace::Gmem, false);
    let do_g = views.add(dtype, vec![tq64, d64], &["q", "d"], MemorySpace::Gmem, false);
    let lse_g = views.add(ScalarDType::F32, vec![tq64], &["q"], MemorySpace::Gmem, false);
    let mask_g = has_mask.then(|| views.add(ScalarDType::F32, vec![tq64, tk64], &["q", "k"], MemorySpace::Gmem, false));
    let bias_g = has_bias.then(|| views.add(ScalarDType::F32, vec![tq64, tk64], &["q", "k"], MemorySpace::Gmem, false));

    // GMEM outputs: dQ, dK, dV, D
    let dq_g = views.add(ScalarDType::F32, vec![tq64, d64], &["q", "d"], MemorySpace::Gmem, true);
    let dk_g = views.add(ScalarDType::F32, vec![tk64, d64], &["k", "d"], MemorySpace::Gmem, true);
    let dv_g = views.add(ScalarDType::F32, vec![tk64, d64], &["k", "d"], MemorySpace::Gmem, true);
    let d_g = views.add(ScalarDType::F32, vec![tq64], &["q"], MemorySpace::Gmem, true);

    // On-chip staged tiles
    let q_s = views.add(dtype, vec![tq64, d64], &["q", "d"], stage_space, false);
    let do_s = views.add(dtype, vec![tq64, d64], &["q", "d"], stage_space, false);
    let lse_s = views.add(ScalarDType::F32, vec![tq64], &["q"], stage_space, false);
    let k_s = views.add(dtype, vec![tk64, d64], &["k", "d"], stage_space, false);
    let v_s = views.add(dtype, vec![tk64, d64], &["k", "d"], stage_space, false);
    let mask_s = has_mask.then(|| views.add(ScalarDType::F32, vec![tq64, tk64], &["q", "k"], stage_space, false));
    let bias_s = has_bias.then(|| views.add(ScalarDType::F32, vec![tq64, tk64], &["q", "k"], stage_space, false));
    let s_s = views.add(ScalarDType::F32, vec![tq64, tk64], &["q", "k"], stage_space, false);
    let dp_s = views.add(ScalarDType::F32, vec![tq64, tk64], &["q", "k"], stage_space, false);
    let mut row_stat = || views.add(ScalarDType::F32, vec![tq64], &["q"], stage_space, false);
    let [d_tile_s, d_acc_s, d_out_s] = std::array::from_fn(|_| row_stat());
    let [d_final_acc_s, d_final_out_s] = std::array::from_fn(|_| row_stat());
    let [vis_tile_s, vis_acc_s, vis_out_s] = std::array::from_fn(|_| row_stat());
    let p_s = views.add(dtype, vec![tq64, tk64], &["q", "k"], stage_space, false);
    let ds_s = views.add(dtype, vec![tq64, tk64], &["q", "k"], stage_space, false);
    let dq_tile_s = views.add(ScalarDType::F32, vec![tq64, d64], &["q", "d"], stage_space, false);
    let dq_acc_s = views.add(ScalarDType::F32, vec![tq64, d64], &["q", "d"], stage_space, false);
    let dq_out_s = views.add(ScalarDType::F32, vec![tq64, d64], &["q", "d"], stage_space, false);
    let dk_tile_s = views.add(ScalarDType::F32, vec![tk64, d64], &["k", "d"], stage_space, false);
    let dv_tile_s = views.add(ScalarDType::F32, vec![tk64, d64], &["k", "d"], stage_space, false);

    for (vid, gshape, maps) in [
        (q_g, vec![seq_q, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }]),
        (k_g, vec![seq_kv, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 }]),
        (v_g, vec![seq_kv, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 }]),
        (do_g, vec![seq_q, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }]),
        (lse_g, vec![seq_q], vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }]),
        (dq_g, vec![seq_q, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }]),
        (dk_g, vec![seq_kv, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 }]),
        (dv_g, vec![seq_kv, d64], vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 }]),
        (d_g, vec![seq_q], vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }]),
    ] {
        tile_maps.push(ViewTileMap { view_id: vid, global_shape: gshape, mappings: maps });
    }
    for opt_id in [mask_g, bias_g].into_iter().flatten() {
        tile_maps.push(ViewTileMap {
            view_id: opt_id,
            global_shape: vec![seq_q, seq_kv],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
            ],
        });
    }

    let q_bytes = dtype.byte_size_of(tq64 * d64);
    let k_bytes = dtype.byte_size_of(tk64 * d64);
    let lse_bytes = ScalarDType::F32.byte_size_of(tq64);
    let qk_f32_bytes = ScalarDType::F32.byte_size_of(tq64 * tk64);
    let dq_f32_bytes = ScalarDType::F32.byte_size_of(tq64 * d64);
    let dk_f32_bytes = ScalarDType::F32.byte_size_of(tk64 * d64);
    let scale_bits = scale.to_bits();

    let mut ops: Vec<ScheduleOp> = Vec::new();
    let mut op_attachments: BTreeMap<usize, TileOpAttachment> = BTreeMap::new();

    ops.push(ScheduleOp::GenericStore { dst: d_acc_s, space: stage_space, role: 0 });
    ops.push(ScheduleOp::GenericStore { dst: d_final_acc_s, space: stage_space, role: 0 });
    ops.push(ScheduleOp::GenericStore { dst: vis_acc_s, space: stage_space, role: 0 });
    ops.push(ScheduleOp::GenericStore { dst: dq_acc_s, space: stage_space, role: 0 });
    if stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    ops.push(ScheduleOp::AsyncCopy { src: q_g, dst: q_s, ring: None, slot: 0, bytes: q_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: do_g, dst: do_s, ring: None, slot: 0, bytes: q_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: lse_g, dst: lse_s, ring: None, slot: 0, bytes: lse_bytes, role: 0, multicast_mask: 0 });

    let emit_kv_stage_and_scores = |ops: &mut Vec<ScheduleOp>,
                                    atts: &mut BTreeMap<usize, TileOpAttachment>| {
        ops.push(ScheduleOp::LoopStart { trip_count_hint: kv_tiles, role: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: k_g, dst: k_s, ring: None, slot: 0, bytes: k_bytes, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: v_g, dst: v_s, ring: None, slot: 0, bytes: k_bytes, role: 0, multicast_mask: 0 });
        if let (Some(mg), Some(ms)) = (mask_g, mask_s) {
            ops.push(ScheduleOp::AsyncCopy { src: mg, dst: ms, ring: None, slot: 0, bytes: qk_f32_bytes, role: 0, multicast_mask: 0 });
        }
        if let (Some(bg), Some(bs)) = (bias_g, bias_s) {
            ops.push(ScheduleOp::AsyncCopy { src: bg, dst: bs, ring: None, slot: 0, bytes: qk_f32_bytes, role: 0, multicast_mask: 0 });
        }
        let s_idx = ops.len();
        ops.push(ScheduleOp::Product { lhs: q_s, rhs: k_s, acc: s_s, m: tile_q, n: tile_kv, k: d32, cta_group: 1, role: 0 });
        atts.insert(s_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        let dp_idx = ops.len();
        ops.push(ScheduleOp::Product { lhs: do_s, rhs: v_s, acc: dp_s, m: tile_q, n: tile_kv, k: d32, cta_group: 1, role: 0 });
        atts.insert(dp_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    };

    // Pass 1: accumulate exact FP32 `D_i = sum_k P_ik * dP_ik` across all KV tiles.
    emit_kv_stage_and_scores(&mut ops, &mut op_attachments);
    let acc_d_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: s_s, dst: d_tile_s, axis: 1, role: 0 });
    op_attachments.insert(
        acc_d_idx,
        TileOpAttachment::Reduce(ScoreTransform {
            mask_view: mask_s,
            bias_view: bias_s,
            vis_view: Some(vis_tile_s),
            scale_bits,
            kv_bounds_from: Some((k_g, 0)),
            score_cfg: AttentionScoreConfig::default(),
            lse_log2: false,
        }.pullback(dp_s, lse_s, PullbackOutput::Dot, None)),
    );
    ops.push(ScheduleOp::ScanStep { state: d_acc_s, input: d_tile_s, output: d_out_s, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: vis_acc_s, input: vis_tile_s, output: vis_out_s, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    // Pass 2: emit exact singleton-adjusted `P`, consistent `D`, `dS = P * (dP - D) * scale`, `dQ`, `dK`, and `dV`.
    emit_kv_stage_and_scores(&mut ops, &mut op_attachments);
    let grad_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: s_s, dst: ds_s, axis: 1, role: 0 });
    op_attachments.insert(
        grad_idx,
        TileOpAttachment::Reduce(ScoreTransform {
            mask_view: mask_s,
            bias_view: bias_s,
            vis_view: Some(vis_acc_s),
            scale_bits,
            kv_bounds_from: Some((k_g, 0)),
            score_cfg: AttentionScoreConfig::default(),
            lse_log2: false,
        }.pullback(dp_s, lse_s, PullbackOutput::Gradient { d_view: d_acc_s, d_out_view: Some(d_tile_s), dbias_view: None }, Some(p_s))),
    );
    ops.push(ScheduleOp::ScanStep { state: d_final_acc_s, input: d_tile_s, output: d_final_out_s, role: 0 });
    ops.push(ScheduleOp::Product { lhs: ds_s, rhs: k_s, acc: dq_tile_s, m: tile_q, n: d32, k: tile_kv, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: dq_acc_s, input: dq_tile_s, output: dq_out_s, role: 0 });
    for (lhs, rhs, acc, dst) in [
        (ds_s, q_s, dk_tile_s, dk_g),
        (p_s, do_s, dv_tile_s, dv_g),
    ] {
        op_attachments.insert(ops.len(), TileOpAttachment::Product {
            transpose_lhs: true, transpose_rhs: false,
        });
        ops.push(ScheduleOp::Product {
            lhs, rhs, acc, m: tile_kv, n: d32, k: tile_q, cta_group: 1, role: 0,
        });
        op_attachments.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReduceAdd));
        ops.push(ScheduleOp::AsyncCopy {
            src: acc, dst, ring: None, slot: 0, bytes: dk_f32_bytes, role: 0, multicast_mask: 0,
        });
    }
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: dq_acc_s, dst: dq_g, ring: None, slot: 0, bytes: dq_f32_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: d_final_acc_s, dst: d_g, ring: None, slot: 0, bytes: lse_bytes, role: 0, multicast_mask: 0 });

    tiled_program(
        name, (KernelFamily::Attention, LaunchVariant::Backward), [gx, 1, 1],
        block_threads, views.0, ops, grid_remap, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic tiled RMSNorm (`Y = (X + residual?) * rsqrt(mean(X^2) + eps) * W?`)
/// [`TiledProgram`] lowering identically to BOTH NVIDIA PTX (`MemorySpace::Smem`) and Google Cloud
/// TPU Mosaic MLIR (`MemorySpace::Vmem`).
///
/// GMEM operand order: `[X, weight?, residual?]`.
/// GMEM output order: `[Y, inv_rms?]`.
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_row_norm_program(
    name: impl Into<String>,
    (rows, cols): (u64, u64),
    tile_rows: u32,
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    eps: f32,
    has_weight: bool,
    has_residual: bool,
    emit_inv_rms: bool,
) -> Result<TiledProgram, TiledProgramError> {
    let tr64 = u64::from(tile_rows);
    if rows == 0 || cols == 0 || tr64 == 0 || !eps.is_finite() || eps < 0.0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "RMSNorm rows, cols, tile_rows must be positive and eps >= 0 finite".into(),
        });
    }
    let gx = row_grid(rows, tr64)?;
    let mut views = TileViews::default();
    let mut tile_maps = Vec::new();

    let x_g = views.add(dtype, vec![tr64, cols], &["r", "c"], MemorySpace::Gmem, false);
    let w_g = has_weight.then(|| views.add(dtype, vec![cols], &["c"], MemorySpace::Gmem, false));
    let res_g = has_residual.then(|| views.add(dtype, vec![tr64, cols], &["r", "c"], MemorySpace::Gmem, false));
    let y_g = views.add(dtype, vec![tr64, cols], &["r", "c"], MemorySpace::Gmem, true);
    let inv_g = emit_inv_rms.then(|| views.add(ScalarDType::F32, vec![tr64], &["r"], MemorySpace::Gmem, true));

    let x_s = views.add(dtype, vec![tr64, cols], &["r", "c"], stage_space, false);
    let w_s = has_weight.then(|| views.add(dtype, vec![cols], &["c"], stage_space, false));
    let res_s = has_residual.then(|| views.add(dtype, vec![tr64, cols], &["r", "c"], stage_space, false));
    let sum_s = has_residual.then(|| views.add(dtype, vec![tr64, cols], &["r", "c"], stage_space, false));
    let y_s = views.add(dtype, vec![tr64, cols], &["r", "c"], stage_space, false);
    let inv_s = emit_inv_rms.then(|| views.add(ScalarDType::F32, vec![tr64], &["r"], stage_space, false));

    for vid in [x_g, y_g].into_iter().chain(res_g) {
        tile_maps.push(ViewTileMap {
            view_id: vid,
            global_shape: vec![rows, cols],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tr64 }],
        });
    }
    if let Some(ig) = inv_g {
        tile_maps.push(ViewTileMap {
            view_id: ig,
            global_shape: vec![rows],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tr64 }],
        });
    }

    let tile_bytes = dtype.byte_size_of(tr64 * cols);
    let w_bytes = dtype.byte_size_of(cols);
    let inv_bytes = ScalarDType::F32.byte_size_of(tr64);
    let mut ops = vec![ScheduleOp::AsyncCopy {
        src: x_g,
        dst: x_s,
        ring: None,
        slot: 0,
        bytes: tile_bytes,
        role: 0,
        multicast_mask: 0,
    }];
    if let (Some(wg), Some(ws)) = (w_g, w_s) {
        ops.push(ScheduleOp::AsyncCopy { src: wg, dst: ws, ring: None, slot: 0, bytes: w_bytes, role: 0, multicast_mask: 0 });
    }
    let norm_src = if let (Some(rg), Some(rs), Some(ss)) = (res_g, res_s, sum_s) {
        ops.push(ScheduleOp::AsyncCopy { src: rg, dst: rs, ring: None, slot: 0, bytes: tile_bytes, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::elementwise(vec![x_s, rs], ss, 0));
        ss
    } else {
        x_s
    };
    let mut op_attachments = BTreeMap::new();
    let norm_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: norm_src, dst: y_s, axis: 1, role: 0 });
    op_attachments.insert(
        norm_idx,
        TileOpAttachment::Reduce(ReduceKind::RmsNorm {
            weight_view: w_s,
            inv_view: inv_s,
            eps_bits: eps.to_bits(),
        }),
    );
    ops.push(ScheduleOp::AsyncCopy { src: y_s, dst: y_g, ring: None, slot: 0, bytes: tile_bytes, role: 0, multicast_mask: 0 });
    if let (Some(is), Some(ig)) = (inv_s, inv_g) {
        ops.push(ScheduleOp::AsyncCopy { src: is, dst: ig, ring: None, slot: 0, bytes: inv_bytes, role: 0, multicast_mask: 0 });
    }

    tiled_program(
        name, (KernelFamily::Reduction, LaunchVariant::Main), [gx, 1, 1],
        block_threads, views.0, ops, GridRemap::Identity, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic FlashAttention-2 forward loop [`TiledProgram`] (`Q @ K^T ->
/// OnlineSoftmax(scale, rescale acc) -> P @ V -> ScanStep acc += PV -> drain O_unnorm, M, L`)
/// targeting EITHER NVIDIA (`stage_space = MemorySpace::Smem`) OR TPU (`stage_space = MemorySpace::Vmem`)
/// with [`GridRemap::CausalBandPartition`] and a multi-tile KV loop.
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_flash_attention_program(
    name: impl Into<String>,
    dims: (u64, u64, u64),
    tiles: (u32, u32),
    io_dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    grid_remap: GridRemap,
    scale: f32,
) -> Result<TiledProgram, TiledProgramError> {
    build_tiled_flash_attention_masked_program(
        name,
        dims,
        tiles,
        io_dtype,
        stage_space,
        block_threads,
        grid_remap,
        scale,
        false,
        false,
    )
}

/// Builds a device-agnostic FlashAttention-2 forward loop [`TiledProgram`] with optional explicit
/// boolean `mask` (`> 0` visible; NO finite `-0.7 * f32max` floor added to logits) and additive
/// `bias` (natural-log units matching backward `SoftmaxPullback`, exact all the way down to
/// `-f32::MAX` while excluding `-inf` scores), handling all-masked tiles without NaN on BOTH
/// NVIDIA PTX (`Smem`) and Google Cloud TPU Mosaic MLIR (`Vmem`).
///
/// GMEM operand order: `[Q, K^T, V, mask?, bias?]`.
/// GMEM output order: `[O_unnorm, M, L]` (natural-log `M`, so `lse = M + ln(L)`).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_flash_attention_masked_program(
    name: impl Into<String>,
    (seq_q, seq_kv, head_dim): (u64, u64, u64),
    (tile_q, tile_kv): (u32, u32),
    io_dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    grid_remap: GridRemap,
    scale: f32,
    has_mask: bool,
    has_bias: bool,
) -> Result<TiledProgram, TiledProgramError> {
    build_tiled_online_product(
        name, [seq_q, seq_kv, head_dim, head_dim], [tile_q, tile_kv], io_dtype,
        stage_space, block_threads, grid_remap, scale, [has_mask, has_bias],
    )
}

/// A tiled online reduction contracts a pair of matrices into scores
/// and consumes the normalized weights with a third operand. The output
/// width belongs to the latter and is independent of the first K axis.
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_online_product(
    name: impl Into<String>,
    [seq_q, seq_kv, head_dim, value_dim]: [u64; 4],
    [tile_q, tile_kv]: [u32; 2],
    io_dtype: ScalarDType, stage_space: MemorySpace, block_threads: u32,
    grid_remap: GridRemap, scale: f32, [has_mask, has_bias]: [bool; 2],
) -> Result<TiledProgram, TiledProgramError> {
    let value_cols = u32::try_from(value_dim).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 2, detail: "the value width overflows u32".into(),
    })?;
    let (tq64, tkv64) = (u64::from(tile_q), u64::from(tile_kv));
    let d32 = u32::try_from(head_dim).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "head_dim overflows u32".into(),
    })?;
    if seq_q == 0 || seq_kv == 0 || head_dim == 0 || value_dim == 0 || tq64 == 0 || tkv64 == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "attention dimensions and tiles must be positive".into(),
        });
    }
    let gx = row_grid(seq_q, tq64)?;
    let kv_tiles = seq_kv.div_ceil(tkv64);
    let q_bytes = io_dtype.byte_size_of(tq64 * head_dim);
    let kt_bytes = io_dtype.byte_size_of(head_dim * tkv64);
    let v_bytes = io_dtype.byte_size_of(tkv64 * value_dim);
    let qk_f32_bytes = ScalarDType::F32.byte_size_of(tq64 * tkv64);
    let o_bytes = ScalarDType::F32.byte_size_of(tq64 * value_dim);
    let stat_bytes = ScalarDType::F32.byte_size_of(tq64);

    let mut views = vec![
        TensorView::row_major(0, io_dtype, vec![tq64, head_dim], &["q", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(1, io_dtype, vec![head_dim, tkv64], &["d", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(2, io_dtype, vec![tkv64, value_dim], &["k", "v"], MemorySpace::Gmem, false),
        TensorView::row_major(3, ScalarDType::F32, vec![tq64, value_dim], &["q", "v"], MemorySpace::Gmem, true),
        TensorView::row_major(4, ScalarDType::F32, vec![tq64], &["q"], MemorySpace::Gmem, true),
        TensorView::row_major(5, ScalarDType::F32, vec![tq64], &["q"], MemorySpace::Gmem, true),
        TensorView::row_major(6, io_dtype, vec![tq64, head_dim], &["q", "d"], stage_space, false),
        TensorView::row_major(7, io_dtype, vec![head_dim, tkv64], &["d", "k"], stage_space, false),
        TensorView::row_major(8, io_dtype, vec![tkv64, value_dim], &["k", "v"], stage_space, false),
        TensorView::row_major(9, ScalarDType::F32, vec![tq64, tkv64], &["q", "k"], stage_space, false),
        TensorView::row_major(10, ScalarDType::F32, vec![tq64], &["q"], stage_space, false),
        TensorView::row_major(11, io_dtype, vec![tq64, tkv64], &["q", "k"], stage_space, false),
        TensorView::row_major(12, ScalarDType::F32, vec![tq64], &["q"], stage_space, false),
        TensorView::row_major(13, ScalarDType::F32, vec![tq64, value_dim], &["q", "v"], stage_space, false),
        TensorView::row_major(14, ScalarDType::F32, vec![tq64, value_dim], &["q", "v"], stage_space, false),
        TensorView::row_major(15, ScalarDType::F32, vec![tq64, value_dim], &["q", "v"], stage_space, false),
    ];
    let mut tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: vec![seq_q, head_dim], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
        ViewTileMap { view_id: 1, global_shape: vec![head_dim, seq_kv], mappings: vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tkv64 }] },
        ViewTileMap { view_id: 2, global_shape: vec![seq_kv, value_dim], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tkv64 }] },
        ViewTileMap { view_id: 3, global_shape: vec![seq_q, value_dim], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
        ViewTileMap { view_id: 4, global_shape: vec![seq_q], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
        ViewTileMap { view_id: 5, global_shape: vec![seq_q], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 }] },
    ];
    let mut push_qk_aux = |enabled: bool| -> Option<(BufferId, BufferId)> {
        if !enabled {
            return None;
        }
        let g = views.len() as BufferId;
        views.push(TensorView::row_major(g, ScalarDType::F32, vec![tq64, tkv64], &["q", "k"], MemorySpace::Gmem, false));
        let s = views.len() as BufferId;
        views.push(TensorView::row_major(s, ScalarDType::F32, vec![tq64, tkv64], &["q", "k"], stage_space, false));
        tile_maps.push(ViewTileMap {
            view_id: g,
            global_shape: vec![seq_q, seq_kv],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tq64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tkv64 },
            ],
        });
        Some((g, s))
    };
    let mask_pair = push_qk_aux(has_mask);
    let bias_pair = push_qk_aux(has_bias);

    let mut ops = vec![
        ScheduleOp::AsyncCopy { src: 0, dst: 6, ring: None, slot: 0, bytes: q_bytes, role: 0, multicast_mask: 0 },
        ScheduleOp::LoopStart { trip_count_hint: kv_tiles, role: 0 },
        ScheduleOp::AsyncCopy { src: 1, dst: 7, ring: None, slot: 0, bytes: kt_bytes, role: 0, multicast_mask: 0 },
        ScheduleOp::AsyncCopy { src: 2, dst: 8, ring: None, slot: 0, bytes: v_bytes, role: 0, multicast_mask: 0 },
    ];
    if let Some((mg, ms)) = mask_pair {
        ops.push(ScheduleOp::AsyncCopy { src: mg, dst: ms, ring: None, slot: 0, bytes: qk_f32_bytes, role: 0, multicast_mask: 0 });
    }
    if let Some((bg, bs)) = bias_pair {
        ops.push(ScheduleOp::AsyncCopy { src: bg, dst: bs, ring: None, slot: 0, bytes: qk_f32_bytes, role: 0, multicast_mask: 0 });
    }
    ops.push(ScheduleOp::Product { lhs: 6, rhs: 7, acc: 9, m: tile_q, n: tile_kv, k: d32, cta_group: 1, role: 0 });
    let sm_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: 9, dst: 10, axis: 1, role: 0 });
    ops.push(ScheduleOp::Product { lhs: 11, rhs: 8, acc: 14, m: tile_q, n: value_cols, k: tile_kv, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: 13, input: 14, output: 15, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 13, dst: 3, ring: None, slot: 0, bytes: o_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 10, dst: 4, ring: None, slot: 0, bytes: stat_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 12, dst: 5, ring: None, slot: 0, bytes: stat_bytes, role: 0, multicast_mask: 0 });

    let mut op_attachments = BTreeMap::new();
    op_attachments.insert(
        sm_idx,
        TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
            p_view: 11,
            sum_view: 12,
            acc_view: Some(13),
            mask_view: mask_pair.map(|(_, s)| s),
            bias_view: bias_pair.map(|(_, s)| s),
            scale_bits: scale.to_bits(),
            kv_bounds_from: Some((1, 1)),
            score_cfg: AttentionScoreConfig::default(),
        }),
    );
    tiled_program(
        name, (KernelFamily::Attention, LaunchVariant::Main), [gx, 1, 1],
        block_threads, views, ops, grid_remap, tile_maps, op_attachments,
    )
}

/// Attention sink layout for [`build_tiled_bhsd_flash_attention_fwd`] and
/// [`build_tiled_bhsd_flash_attention_bwd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SinksKind {
    #[default]
    None,
    /// Per-head `[Hq]` F32 sinks.
    PerHead,
    /// Per-query-per-head `[B, Hq, Sq]` F32 sinks (contiguous along `Sq`, matching `LSE`).
    PerQuery,
}

/// Full 12-point BHSD FlashAttention specification for device-agnostic tiled forward & backward
/// builders (GQA, scale, softcap, broadcast additive bias + `dBias`, per-head or `[B, Hq, Sq]`
/// sinks + `dSinks`, causal + per-batch `q_start [B]`, Dew sliding windows, `q_seg`/`kv_seg`
/// segment IDs with doc-0 exclusion, optional dense `Bool`/`I8`/`F32` mask, ragged `Sq`/`Skv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttentionConfig {
    pub batch: u64,
    pub num_q_heads: u64,
    pub num_kv_heads: u64,
    pub seq_q: u64,
    pub seq_kv: u64,
    pub head_dim: u64,
    pub tile_q: u32,
    pub tile_kv: u32,
    pub io_dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub scale_bits: u32,
    pub softcap_bits: u32,
    pub causal: bool,
    pub window_left: Option<i32>,
    pub window_right: Option<i32>,
    pub bias: Option<(u64, u64, ScalarDType)>,
    pub mask: Option<(u64, u64, ScalarDType)>,
    pub sinks: SinksKind,
    pub has_segment_ids: bool,
    pub has_q_start: bool,
    /// `false` = natural-log LSE (`m + ln(l)`); `true` = base-2 LSE (`m * log2(e) + log2(l)`).
    pub lse_log2: bool,
}

struct BhsdFlashCommon {
    grid: [u32; 3],
    tq64: u64,
    tk64: u64,
    d64: u64,
    d32: u32,
    kv_tiles: u64,
    gqa_group: u32,
}

impl FlashAttentionConfig {
    fn validate_common(&self) -> Result<BhsdFlashCommon, TiledProgramError> {
        let invalid = |detail: &str| TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: detail.into(),
        };
        let (tq64, tk64, d64) = (u64::from(self.tile_q), u64::from(self.tile_kv), self.head_dim);
        if self.batch == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.seq_q == 0
            || self.seq_kv == 0
            || d64 == 0
            || tq64 == 0
            || tk64 == 0
        {
            return Err(invalid("BHSD FlashAttention dimensions and tile sizes must be positive"));
        }
        if !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err(invalid("num_q_heads must be a multiple of num_kv_heads"));
        }
        if !f32::from_bits(self.scale_bits).is_finite() {
            return Err(invalid("scale must be finite"));
        }
        if self.softcap_bits != 0 {
            let cap = f32::from_bits(self.softcap_bits);
            if !cap.is_finite() || cap <= 0.0 {
                return Err(invalid("softcap must be finite and > 0"));
            }
        }
        if let Some((bb, bh, _)) = self.bias
            && ((bb != 1 && bb != self.batch) || (bh != 1 && bh != self.num_q_heads))
        {
            return Err(invalid("bias batch/heads must be 1 or match B/Hq"));
        }
        if let Some((mb, mh, mdt)) = self.mask {
            if (mb != 1 && mb != self.batch) || (mh != 1 && mh != self.num_q_heads) {
                return Err(invalid("mask batch/heads must be 1 or match B/Hq"));
            }
            if !matches!(mdt, ScalarDType::Bool | ScalarDType::I8 | ScalarDType::F32) {
                return Err(invalid("mask dtype must be Bool, I8, or F32"));
            }
        }
        let gx = row_grid(self.seq_q, tq64)?;
        let gy = u32::try_from(self.num_q_heads).map_err(|_| invalid("num_q_heads overflows u32"))?;
        let gz = u32::try_from(self.batch).map_err(|_| invalid("batch overflows u32"))?;
        let d32 = u32::try_from(d64).map_err(|_| invalid("head_dim overflows u32"))?;
        let gqa_group = u32::try_from(self.num_q_heads / self.num_kv_heads)
            .map_err(|_| invalid("gqa_group overflows u32"))?;
        Ok(BhsdFlashCommon {
            grid: [gx, gy, gz],
            tq64,
            tk64,
            d64,
            d32,
            kv_tiles: self.seq_kv.div_ceil(tk64),
            gqa_group,
        })
    }
}

fn bhsd_q_maps(b: u64, hq: u64, tq64: u64) -> Vec<TileDimMap> {
    let mut m = Vec::with_capacity(3);
    if b > 1 {
        m.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
    }
    if hq > 1 {
        m.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 1 });
    }
    m.push(TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: tq64 });
    m
}

fn bhsd_kv_maps(b: u64, hkv: u64, gqa_group: u32, tk64: u64) -> Vec<TileDimMap> {
    let mut m = Vec::with_capacity(3);
    if b > 1 {
        m.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
    }
    if hkv > 1 {
        let src = if gqa_group > 1 {
            TileIndexSource::GridDiv { axis: GridAxis::Y, div: gqa_group }
        } else {
            TileIndexSource::Grid(GridAxis::Y)
        };
        m.push(TileDimMap { axis: 1, source: src, step: 1 });
    }
    m.push(TileDimMap { axis: 2, source: TileIndexSource::Loop(0), step: tk64 });
    m
}

fn bhsd_4d_score_maps(bb: u64, bh: u64, b: u64, hq: u64, tq64: u64, tk64: u64) -> Vec<TileDimMap> {
    let mut m = Vec::with_capacity(4);
    if bb == b && b > 1 {
        m.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
    }
    if bh == hq && hq > 1 {
        m.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 1 });
    }
    m.push(TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: tq64 });
    m.push(TileDimMap { axis: 3, source: TileIndexSource::Loop(0), step: tk64 });
    m
}

struct BhsdAuxViews {
    bias_g: Option<BufferId>,
    mask_g: Option<BufferId>,
    sinks_g: Option<BufferId>,
    q_seg_g: Option<BufferId>,
    kv_seg_g: Option<BufferId>,
    q_start_g: Option<BufferId>,
    bias_s: Option<BufferId>,
    mask_s: Option<BufferId>,
    sinks_s: Option<BufferId>,
    q_seg_s: Option<BufferId>,
    kv_seg_s: Option<BufferId>,
    q_start_s: Option<BufferId>,
}

struct BhsdAuxGmemIds {
    bias: Option<BufferId>,
    mask: Option<BufferId>,
    sinks: Option<BufferId>,
    q_seg: Option<BufferId>,
    kv_seg: Option<BufferId>,
    q_start: Option<BufferId>,
}

struct BhsdFlashBuildInit {
    c: BhsdFlashCommon,
    views: TileViews,
    tile_maps: Vec<ViewTileMap>,
    q_g: BufferId,
    k_g: BufferId,
    v_g: BufferId,
}

fn init_bhsd_flash_build(cfg: &FlashAttentionConfig) -> Result<BhsdFlashBuildInit, TiledProgramError> {
    let c = cfg.validate_common()?;
    let mut views = TileViews::default();
    let mut tile_maps = Vec::new();
    let q_g = views.add(cfg.io_dtype, vec![1, 1, c.tq64, c.d64], &["b", "h", "q", "d"], MemorySpace::Gmem, false);
    let k_g = views.add(cfg.io_dtype, vec![1, 1, c.tk64, c.d64], &["b", "h", "k", "d"], MemorySpace::Gmem, false);
    let v_g = views.add(cfg.io_dtype, vec![1, 1, c.tk64, c.d64], &["b", "h", "k", "d"], MemorySpace::Gmem, false);
    tile_maps.push(ViewTileMap { view_id: q_g, global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q, c.d64], mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64) });
    tile_maps.push(ViewTileMap { view_id: k_g, global_shape: vec![cfg.batch, cfg.num_kv_heads, cfg.seq_kv, c.d64], mappings: bhsd_kv_maps(cfg.batch, cfg.num_kv_heads, c.gqa_group, c.tk64) });
    tile_maps.push(ViewTileMap { view_id: v_g, global_shape: vec![cfg.batch, cfg.num_kv_heads, cfg.seq_kv, c.d64], mappings: bhsd_kv_maps(cfg.batch, cfg.num_kv_heads, c.gqa_group, c.tk64) });
    Ok(BhsdFlashBuildInit { c, views, tile_maps, q_g, k_g, v_g })
}

fn add_bhsd_aux_gmem_views(
    cfg: &FlashAttentionConfig,
    c: &BhsdFlashCommon,
    views: &mut TileViews,
    tile_maps: &mut Vec<ViewTileMap>,
) -> BhsdAuxGmemIds {
    let bias_g = cfg.bias.map(|(bb, bh, bdt)| {
        let id = views.add(bdt, vec![1, 1, c.tq64, c.tk64], &["b", "h", "q", "k"], MemorySpace::Gmem, false);
        tile_maps.push(ViewTileMap {
            view_id: id,
            global_shape: vec![bb, bh, cfg.seq_q, cfg.seq_kv],
            mappings: bhsd_4d_score_maps(bb, bh, cfg.batch, cfg.num_q_heads, c.tq64, c.tk64),
        });
        id
    });
    let mask_g = cfg.mask.map(|(mb, mh, mdt)| {
        let id = views.add(mdt, vec![1, 1, c.tq64, c.tk64], &["b", "h", "q", "k"], MemorySpace::Gmem, false);
        tile_maps.push(ViewTileMap {
            view_id: id,
            global_shape: vec![mb, mh, cfg.seq_q, cfg.seq_kv],
            mappings: bhsd_4d_score_maps(mb, mh, cfg.batch, cfg.num_q_heads, c.tq64, c.tk64),
        });
        id
    });
    let sinks_g = match cfg.sinks {
        SinksKind::None => None,
        SinksKind::PerHead => {
            let id = views.add(ScalarDType::F32, vec![1], &["h"], MemorySpace::Gmem, false);
            let maps = if cfg.num_q_heads > 1 {
                vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: 1 }]
            } else {
                vec![]
            };
            tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![cfg.num_q_heads], mappings: maps });
            Some(id)
        }
        SinksKind::PerQuery => {
            let id = views.add(ScalarDType::F32, vec![1, 1, c.tq64], &["b", "h", "q"], MemorySpace::Gmem, false);
            tile_maps.push(ViewTileMap {
                view_id: id,
                global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q],
                mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64),
            });
            Some(id)
        }
    };
    let (q_seg_g, kv_seg_g) = if cfg.has_segment_ids {
        let qsg = views.add(ScalarDType::I32, vec![1, c.tq64], &["b", "q"], MemorySpace::Gmem, false);
        let mut qsm = Vec::with_capacity(2);
        if cfg.batch > 1 {
            qsm.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
        }
        qsm.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: c.tq64 });
        tile_maps.push(ViewTileMap { view_id: qsg, global_shape: vec![cfg.batch, cfg.seq_q], mappings: qsm });

        let kvsg = views.add(ScalarDType::I32, vec![1, c.tk64], &["b", "k"], MemorySpace::Gmem, false);
        let mut kvsm = Vec::with_capacity(2);
        if cfg.batch > 1 {
            kvsm.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
        }
        kvsm.push(TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: c.tk64 });
        tile_maps.push(ViewTileMap { view_id: kvsg, global_shape: vec![cfg.batch, cfg.seq_kv], mappings: kvsm });
        (Some(qsg), Some(kvsg))
    } else {
        (None, None)
    };
    let q_start_g = cfg.has_q_start.then(|| {
        let id = views.add(ScalarDType::I32, vec![1], &["b"], MemorySpace::Gmem, false);
        let maps = if cfg.batch > 1 {
            vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 }]
        } else {
            vec![]
        };
        tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![cfg.batch], mappings: maps });
        id
    });
    BhsdAuxGmemIds {
        bias: bias_g,
        mask: mask_g,
        sinks: sinks_g,
        q_seg: q_seg_g,
        kv_seg: kv_seg_g,
        q_start: q_start_g,
    }
}

fn add_bhsd_aux_staged_views(
    cfg: &FlashAttentionConfig,
    c: &BhsdFlashCommon,
    stage_space: MemorySpace,
    views: &mut TileViews,
    gmem: BhsdAuxGmemIds,
) -> BhsdAuxViews {
    let BhsdAuxGmemIds {
        bias: bias_g,
        mask: mask_g,
        sinks: sinks_g,
        q_seg: q_seg_g,
        kv_seg: kv_seg_g,
        q_start: q_start_g,
    } = gmem;
    let bias_s = cfg.bias.map(|(_, _, bdt)| views.add(bdt, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false));
    let mask_s = cfg.mask.map(|(_, _, mdt)| views.add(mdt, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false));
    let sinks_s = match cfg.sinks {
        SinksKind::None => None,
        SinksKind::PerHead => Some(views.add(ScalarDType::F32, vec![1], &["h"], stage_space, false)),
        SinksKind::PerQuery => Some(views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false)),
    };
    let q_seg_s = cfg.has_segment_ids.then(|| views.add(ScalarDType::I32, vec![c.tq64], &["q"], stage_space, false));
    let kv_seg_s = cfg.has_segment_ids.then(|| views.add(ScalarDType::I32, vec![c.tk64], &["k"], stage_space, false));
    let q_start_s = cfg.has_q_start.then(|| views.add(ScalarDType::I32, vec![1], &["b"], stage_space, false));
    BhsdAuxViews { bias_g, mask_g, sinks_g, q_seg_g, kv_seg_g, q_start_g, bias_s, mask_s, sinks_s, q_seg_s, kv_seg_s, q_start_s }
}

pub(crate) fn push_copy(ops: &mut Vec<ScheduleOp>, views: &TileViews, src: BufferId, dst: BufferId) {
    let bytes = views.0[src as usize].bytes();
    ops.push(ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role: 0, multicast_mask: 0 });
}

fn push_bhsd_prolog_aux_and_score_cfg(
    cfg: &FlashAttentionConfig,
    q_g: BufferId,
    aux: &BhsdAuxViews,
    views: &TileViews,
    ops: &mut Vec<ScheduleOp>,
) -> AttentionScoreConfig {
    for pair in [(aux.sinks_g, aux.sinks_s), (aux.q_seg_g, aux.q_seg_s), (aux.q_start_g, aux.q_start_s)] {
        if let (Some(g), Some(s)) = pair {
            push_copy(ops, views, g, s);
        }
    }
    AttentionScoreConfig {
        softcap_bits: cfg.softcap_bits,
        causal: cfg.causal,
        window_left: cfg.window_left,
        window_right: cfg.window_right,
        q_bounds_from: Some((q_g, 2)),
        q_seg_view: aux.q_seg_s,
        kv_seg_view: aux.kv_seg_s,
        q_start_view: aux.q_start_s,
        lse_tail_view: None,
    }
}

fn push_zero_masked_rows(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    data: BufferId,
    mask: BufferId,
) {
    atts.insert(ops.len(), TileOpAttachment::ZeroMaskedRows);
    ops.push(ScheduleOp::elementwise(vec![data, mask], data, 0));
}

#[allow(clippy::too_many_arguments)]
fn push_bhsd_kv_copies(
    k_g: BufferId,
    k_s: BufferId,
    v_g: BufferId,
    v_s: BufferId,
    stage_space: MemorySpace,
    aux: &BhsdAuxViews,
    views: &TileViews,
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
) {
    push_copy(ops, views, k_g, k_s);
    push_copy(ops, views, v_g, v_s);
    for pair in [(aux.bias_g, aux.bias_s), (aux.mask_g, aux.mask_s), (aux.kv_seg_g, aux.kv_seg_s)] {
        if let (Some(g), Some(s)) = pair {
            push_copy(ops, views, g, s);
        }
    }
    if let Some(kv_seg_s) = aux.kv_seg_s {
        push_zero_masked_rows(ops, atts, k_s, kv_seg_s);
        push_zero_masked_rows(ops, atts, v_s, kv_seg_s);
        if stage_space == MemorySpace::Smem {
            ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        }
    }
}

pub(crate) fn rhs_tile_and_global_shape(
    transpose_b: bool,
    tk: u64,
    tn: u64,
    k: u64,
    n: u64,
) -> (Vec<u64>, Vec<u64>) {
    if transpose_b {
        (vec![tn, tk], vec![n, k])
    } else {
        (vec![tk, tn], vec![k, n])
    }
}

/// Builds a warp-specialized, multi-stage rolling TMA + `RingCycle` + `ProductAccum(defer_wait)`
/// GEMM [`TiledProgram`] (`C[M,N] = A[M,K] @ B[K,N]`):
/// - Role 0 (`128t`, `setmaxnreg.dec 40`): TMA producer cycling `stages` SMEM slots via `RingCycle`
///   with `TmaTransfer` loads (`FormalParamRole::TmaInput` + derived `FormalTmaExpectation` swizzle).
/// - Role 1 (`128t`, `setmaxnreg.inc 256`): Tensor-core consumer cycling the same `stages` ring,
///   accumulating in-place across all K tiles in Blackwell TMEM (`use_tmem=true`, drained via
///   `ReleaseBeforeStore`) or Hopper WGMMA registers (`use_tmem=false`).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_pipelined_gemm_program(
    name: impl Into<String>,
    (m, n, k): (u64, u64, u64),
    (tile_m, tile_n, tile_k): (u32, u32, u32),
    io_dtype: crate::ir::ScalarDType,
    stages: u32,
    use_tmem: bool,
    transpose_b: bool,
    grid_remap: GridRemap,
) -> Result<TiledProgram, TiledProgramError> {
    let (tm64, tn64, tk64) = (u64::from(tile_m), u64::from(tile_n), u64::from(tile_k));
    if m == 0 || n == 0 || k == 0 || tm64 == 0 || tn64 == 0 || tk64 == 0 || stages == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "pipelined GEMM dimensions, tiles, and stages must be positive".into(),
        });
    }
    let gx = row_grid(m, tm64)?;
    let gy = row_grid(n, tn64)?;
    let k_tiles = k.div_ceil(tk64);
    let a_bytes = io_dtype.byte_size_of(tm64 * tk64);
    let b_bytes = io_dtype.byte_size_of(tk64 * tn64);
    let stage_bytes = a_bytes.next_multiple_of(128) + b_bytes.next_multiple_of(128);
    let c_bytes = ScalarDType::F32.byte_size_of(tm64 * tn64);
    let (b_shape, b_gshape) = rhs_tile_and_global_shape(transpose_b, tk64, tn64, k, n);

    let mut views = vec![
        TensorView::row_major(0, io_dtype, vec![tm64, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, io_dtype, b_shape.clone(), &["k", "n"], MemorySpace::Gmem, false),
        TensorView::row_major(2, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], MemorySpace::Gmem, true),
        TensorView::row_major(3, io_dtype, vec![tm64, tk64], &["m", "k"], MemorySpace::Smem, false),
        TensorView::row_major(4, io_dtype, b_shape, &["k", "n"], MemorySpace::Smem, false),
    ];
    let acc_space = if use_tmem { MemorySpace::Tmem } else { MemorySpace::Smem };
    let acc_id = 5u32;
    views.push(TensorView::row_major(acc_id, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], acc_space, false));

    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    if use_tmem {
        let tmem_cols = crate::plan::checked_tmem_alloc_ncols(tile_n)
            .map_err(|e| TiledProgramError::InvalidGridRemap(e.into()))?;
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 });
    }
    let mut atts = BTreeMap::new();
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
        ops.push(op);
    };
    push_cycled(&mut ops, &mut atts, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut atts, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: a_bytes + b_bytes, masked_drain: false });
    atts.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    atts.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
    push_cycled(&mut ops, &mut atts, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });

    push_cycled(&mut ops, &mut atts, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut atts, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    atts.insert(ops.len(), TileOpAttachment::ProductAccum {
        transpose_lhs: false,
        transpose_rhs: transpose_b,
        accumulate_after_first: true,
        defer_wait: true,
    });
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: acc_id, m: tile_m, n: tile_n, k: tile_k, cta_group: 1, role: 1 });
    push_cycled(&mut ops, &mut atts, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut atts, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut atts, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    if use_tmem {
        atts.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
    }
    ops.push(ScheduleOp::AsyncCopy { src: acc_id, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 1, multicast_mask: 0 });
    if use_tmem {
        let tmem_cols = crate::plan::checked_tmem_alloc_ncols(tile_n)
            .map_err(|e| TiledProgramError::InvalidGridRemap(e.into()))?;
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 });
    }

    let sched = KernelSchedule {
        name: name.into(),
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: crate::ir::PrecisionMode::FastDefault,
        grid: [gx, gy, 1],
        block: [256, 1, 1],
        cluster: [1, 1, 1],
        cta_group: 1,
        roles: vec![
            crate::ir::RoleSpec { id: 0, kind: crate::ir::RoleKind::Producer, threads: 128, reg_target: Some(40) },
            crate::ir::RoleSpec { id: 1, kind: crate::ir::RoleKind::Consumer, threads: 128, reg_target: Some(256) },
        ],
        views,
        barriers: vec![
            crate::ir::BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
            crate::ir::BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        ],
        rings: vec![crate::ir::RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages,
            bytes_per_stage: stage_bytes,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: 0,
            consumer_role: 1,
        }],
        ops,
        requires_gradient_barrier: false,
    };
    let tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![m, k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
            ],
        },
        ViewTileMap {
            view_id: 1,
            global_shape: b_gshape,
            mappings: vec![
                TileDimMap { axis: usize::from(transpose_b), source: TileIndexSource::Loop(0), step: tk64 },
                TileDimMap { axis: usize::from(!transpose_b), source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![m, n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ];
    let prog = TiledProgram { schedule: sched, grid_remap, tile_maps, op_attachments: atts, physical_layout: None };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Builds a full 12-point BHSD FlashAttention forward [`TiledProgram`] (`[B, Hq, Sq, D]` `Q`,
/// `[B, Hkv, Skv, D]` non-transposed `K`/`V` with GQA, scale, softcap, broadcast bias, optional
/// `Bool`/`I8`/`F32` dense mask, per-head `[Hq]` or per-query `[B, Hq, Sq]` sinks, causal +
/// `q_start [B]`, sliding window, `q_seg`/`kv_seg` with doc-0 exclusion, ragged `Sq`/`Skv`,
/// normalized `O` + `LSE`, empty rows -> `O=0, LSE=-inf`).
///
/// GMEM input order: `[Q, K, V, bias?, mask?, sinks?, q_seg?, kv_seg?, q_start?]`.
/// GMEM output order: `[O, LSE]`.
pub fn build_tiled_bhsd_flash_attention_fwd(
    name: impl Into<String>, cfg: FlashAttentionConfig, stage_space: MemorySpace,
    block_threads: u32, grid_remap: GridRemap,
) -> Result<TiledProgram, TiledProgramError> {
    let BhsdFlashBuildInit { c, mut views, mut tile_maps, q_g, k_g, v_g } = init_bhsd_flash_build(&cfg)?;
    let aux_g = add_bhsd_aux_gmem_views(&cfg, &c, &mut views, &mut tile_maps);

    let o_g = views.add(cfg.out_dtype, vec![1, 1, c.tq64, c.d64], &["b", "h", "q", "d"], MemorySpace::Gmem, true);
    let lse_g = views.add(ScalarDType::F32, vec![1, 1, c.tq64], &["b", "h", "q"], MemorySpace::Gmem, true);
    tile_maps.push(ViewTileMap { view_id: o_g, global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q, c.d64], mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64) });
    tile_maps.push(ViewTileMap { view_id: lse_g, global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q], mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64) });

    let q_s = views.add(cfg.io_dtype, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let k_s = views.add(cfg.io_dtype, vec![c.tk64, c.d64], &["k", "d"], stage_space, false);
    let v_s = views.add(cfg.io_dtype, vec![c.tk64, c.d64], &["k", "d"], stage_space, false);
    let aux = add_bhsd_aux_staged_views(&cfg, &c, stage_space, &mut views, aux_g);
    let s_s = views.add(ScalarDType::F32, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false);
    let m_s = views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false);
    let l_s = views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false);
    let p_s = views.add(cfg.io_dtype, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false);
    let acc_s = views.add(ScalarDType::F32, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let pv_s = views.add(ScalarDType::F32, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let o_s = views.add(cfg.out_dtype, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let lse_s = views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false);

    let mut ops = vec![
        ScheduleOp::GenericStore { dst: acc_s, space: stage_space, role: 0 },
        ScheduleOp::GenericStore { dst: m_s, space: stage_space, role: 0 },
        ScheduleOp::GenericStore { dst: l_s, space: stage_space, role: 0 },
    ];
    if stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    push_copy(&mut ops, &views, q_g, q_s);
    let mut op_attachments = BTreeMap::new();
    let score_cfg = push_bhsd_prolog_aux_and_score_cfg(&cfg, q_g, &aux, &views, &mut ops);
    if let Some(q_seg_s) = aux.q_seg_s {
        push_zero_masked_rows(&mut ops, &mut op_attachments, q_s, q_seg_s);
        if stage_space == MemorySpace::Smem {
            ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        }
    }

    ops.push(ScheduleOp::LoopStart { trip_count_hint: c.kv_tiles, role: 0 });
    push_bhsd_kv_copies(k_g, k_s, v_g, v_s, stage_space, &aux, &views, &mut ops, &mut op_attachments);
    let qk_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: q_s, rhs: k_s, acc: s_s, m: cfg.tile_q, n: cfg.tile_kv, k: c.d32, cta_group: 1, role: 0 });
    op_attachments.insert(qk_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    let sm_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: s_s, dst: m_s, axis: 1, role: 0 });
    op_attachments.insert(
        sm_idx,
        TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
            p_view: p_s,
            sum_view: l_s,
            acc_view: Some(acc_s),
            mask_view: aux.mask_s,
            bias_view: aux.bias_s,
            scale_bits: cfg.scale_bits,
            kv_bounds_from: Some((k_g, 2)),
            score_cfg,
        }),
    );
    ops.push(ScheduleOp::Product { lhs: p_s, rhs: v_s, acc: pv_s, m: cfg.tile_q, n: c.d32, k: cfg.tile_kv, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: acc_s, input: pv_s, output: acc_s, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    let fin_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: acc_s, dst: o_s, axis: 1, role: 0 });
    op_attachments.insert(
        fin_idx,
        TileOpAttachment::Reduce(ReduceKind::FlashSoftmaxFinalize {
            max_view: m_s,
            sum_view: l_s,
            stats: LogNormalizer { value: lse_s, residual: None },
            sinks_view: aux.sinks_s,
            q_bounds_from: Some((q_g, 2)),
            lse_log2: cfg.lse_log2,
        }),
    );
    push_copy(&mut ops, &views, o_s, o_g);
    push_copy(&mut ops, &views, lse_s, lse_g);

    tiled_program(
        name, (KernelFamily::Attention, LaunchVariant::Main), c.grid,
        block_threads, views.0, ops, grid_remap, tile_maps, op_attachments,
    )
}

/// Builds a full 12-point BHSD FlashAttention backward [`TiledProgram`] matching
/// [`build_tiled_bhsd_flash_attention_fwd`] (exact FP32 `D = sum_k P * dP`, GQA `dK`/`dV` group
/// summation, broadcast-summed `dBias`, softcap derivative, per-head or `[B, Hq, Sq]` `dSinks`,
/// causal + `q_start`, sliding window, `q_seg`/`kv_seg` doc-0 exclusion, ragged `Sq`/`Skv`,
/// exact zero gradients with no NaN on empty/doc-0 rows).
///
/// GMEM input order: `[Q, K, V, dO, LSE, bias?, mask?, sinks?, q_seg?, kv_seg?, q_start?]`.
/// GMEM output order: `[dQ, dK, dV, dBias?, dSinks?]` (all F32).
pub fn build_tiled_bhsd_flash_attention_bwd(
    name: impl Into<String>, cfg: FlashAttentionConfig, stage_space: MemorySpace,
    block_threads: u32, grid_remap: GridRemap,
) -> Result<TiledProgram, TiledProgramError> {
    let BhsdFlashBuildInit { c, mut views, mut tile_maps, q_g, k_g, v_g } = init_bhsd_flash_build(&cfg)?;
    let do_g = views.add(cfg.io_dtype, vec![1, 1, c.tq64, c.d64], &["b", "h", "q", "d"], MemorySpace::Gmem, false);
    let lse_g = views.add(ScalarDType::F32, vec![1, 1, c.tq64], &["b", "h", "q"], MemorySpace::Gmem, false);
    tile_maps.push(ViewTileMap { view_id: do_g, global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q, c.d64], mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64) });
    tile_maps.push(ViewTileMap { view_id: lse_g, global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q], mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64) });
    let aux_g = add_bhsd_aux_gmem_views(&cfg, &c, &mut views, &mut tile_maps);

    let dq_g = views.add(ScalarDType::F32, vec![1, 1, c.tq64, c.d64], &["b", "h", "q", "d"], MemorySpace::Gmem, true);
    let dk_g = views.add(ScalarDType::F32, vec![1, 1, c.tk64, c.d64], &["b", "h", "k", "d"], MemorySpace::Gmem, true);
    let dv_g = views.add(ScalarDType::F32, vec![1, 1, c.tk64, c.d64], &["b", "h", "k", "d"], MemorySpace::Gmem, true);
    tile_maps.push(ViewTileMap { view_id: dq_g, global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q, c.d64], mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64) });
    tile_maps.push(ViewTileMap { view_id: dk_g, global_shape: vec![cfg.batch, cfg.num_kv_heads, cfg.seq_kv, c.d64], mappings: bhsd_kv_maps(cfg.batch, cfg.num_kv_heads, c.gqa_group, c.tk64) });
    tile_maps.push(ViewTileMap { view_id: dv_g, global_shape: vec![cfg.batch, cfg.num_kv_heads, cfg.seq_kv, c.d64], mappings: bhsd_kv_maps(cfg.batch, cfg.num_kv_heads, c.gqa_group, c.tk64) });

    let (dbias_g, dbias_reduce_add) = match cfg.bias {
        Some((bb, bh, _)) => {
            let id = views.add(ScalarDType::F32, vec![1, 1, c.tq64, c.tk64], &["b", "h", "q", "k"], MemorySpace::Gmem, true);
            tile_maps.push(ViewTileMap {
                view_id: id,
                global_shape: vec![bb, bh, cfg.seq_q, cfg.seq_kv],
                mappings: bhsd_4d_score_maps(bb, bh, cfg.batch, cfg.num_q_heads, c.tq64, c.tk64),
            });
            (Some(id), bb < cfg.batch || bh < cfg.num_q_heads)
        }
        None => (None, false),
    };
    let (dsinks_g, dsinks_reduce_add) = match cfg.sinks {
        SinksKind::None => (None, false),
        SinksKind::PerHead => {
            let id = views.add(ScalarDType::F32, vec![1], &["h"], MemorySpace::Gmem, true);
            let maps = if cfg.num_q_heads > 1 {
                vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: 1 }]
            } else {
                vec![]
            };
            tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![cfg.num_q_heads], mappings: maps });
            (Some(id), true)
        }
        SinksKind::PerQuery => {
            let id = views.add(ScalarDType::F32, vec![1, 1, c.tq64], &["b", "h", "q"], MemorySpace::Gmem, true);
            tile_maps.push(ViewTileMap {
                view_id: id,
                global_shape: vec![cfg.batch, cfg.num_q_heads, cfg.seq_q],
                mappings: bhsd_q_maps(cfg.batch, cfg.num_q_heads, c.tq64),
            });
            (Some(id), false)
        }
    };

    let q_s = views.add(cfg.io_dtype, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let do_s = views.add(cfg.io_dtype, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let lse_s = views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false);
    let k_s = views.add(cfg.io_dtype, vec![c.tk64, c.d64], &["k", "d"], stage_space, false);
    let v_s = views.add(cfg.io_dtype, vec![c.tk64, c.d64], &["k", "d"], stage_space, false);
    let aux = add_bhsd_aux_staged_views(&cfg, &c, stage_space, &mut views, aux_g);
    let s_s = views.add(ScalarDType::F32, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false);
    let dp_s = views.add(ScalarDType::F32, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false);
    let mut row_stat = || views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false);
    let [d_tile_s, d_acc_s, d_out_s] = std::array::from_fn(|_| row_stat());
    let [vis_tile_s, vis_acc_s, vis_out_s] = std::array::from_fn(|_| row_stat());
    let vis_total_s = (cfg.sinks != SinksKind::None).then(&mut row_stat);
    let p_s = views.add(cfg.io_dtype, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false);
    let ds_s = views.add(cfg.io_dtype, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false);
    let dbias_s = dbias_g.map(|_| views.add(ScalarDType::F32, vec![c.tq64, c.tk64], &["q", "k"], stage_space, false));
    let dsinks_s = match cfg.sinks {
        SinksKind::None => None,
        SinksKind::PerHead => Some(views.add(ScalarDType::F32, vec![1], &["h"], stage_space, false)),
        SinksKind::PerQuery => Some(views.add(ScalarDType::F32, vec![c.tq64], &["q"], stage_space, false)),
    };
    let dq_tile_s = views.add(ScalarDType::F32, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let dq_acc_s = views.add(ScalarDType::F32, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let dq_out_s = views.add(ScalarDType::F32, vec![c.tq64, c.d64], &["q", "d"], stage_space, false);
    let dk_tile_s = views.add(ScalarDType::F32, vec![c.tk64, c.d64], &["k", "d"], stage_space, false);
    let dv_tile_s = views.add(ScalarDType::F32, vec![c.tk64, c.d64], &["k", "d"], stage_space, false);

    let mut ops = vec![
        ScheduleOp::GenericStore { dst: d_acc_s, space: stage_space, role: 0 },
        ScheduleOp::GenericStore { dst: vis_acc_s, space: stage_space, role: 0 },
        ScheduleOp::GenericStore { dst: dq_acc_s, space: stage_space, role: 0 },
    ];
    if stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    push_copy(&mut ops, &views, q_g, q_s);
    push_copy(&mut ops, &views, do_g, do_s);
    push_copy(&mut ops, &views, lse_g, lse_s);
    let mut op_attachments = BTreeMap::new();
    let score_cfg = push_bhsd_prolog_aux_and_score_cfg(&cfg, q_g, &aux, &views, &mut ops);
    if let Some(q_seg_s) = aux.q_seg_s {
        push_zero_masked_rows(&mut ops, &mut op_attachments, q_s, q_seg_s);
        push_zero_masked_rows(&mut ops, &mut op_attachments, do_s, q_seg_s);
        if stage_space == MemorySpace::Smem {
            ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        }
    }

    let emit_kv_scores = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>| {
        ops.push(ScheduleOp::LoopStart { trip_count_hint: c.kv_tiles, role: 0 });
        push_bhsd_kv_copies(k_g, k_s, v_g, v_s, stage_space, &aux, &views, ops, atts);
        atts.insert(ops.len(), TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        ops.push(ScheduleOp::Product { lhs: q_s, rhs: k_s, acc: s_s, m: cfg.tile_q, n: cfg.tile_kv, k: c.d32, cta_group: 1, role: 0 });
        atts.insert(ops.len(), TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        ops.push(ScheduleOp::Product { lhs: do_s, rhs: v_s, acc: dp_s, m: cfg.tile_q, n: cfg.tile_kv, k: c.d32, cta_group: 1, role: 0 });
    };

    // Pass 1: accumulate exact FP32 D_i = sum_k P_ik * dP_ik and visible key counts.
    emit_kv_scores(&mut ops, &mut op_attachments);
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::Reduce(ScoreTransform {
            mask_view: aux.mask_s,
            bias_view: aux.bias_s,
            vis_view: Some(vis_tile_s),
            scale_bits: cfg.scale_bits,
            kv_bounds_from: Some((k_g, 2)),
            score_cfg,
            lse_log2: cfg.lse_log2,
        }.pullback(dp_s, lse_s, PullbackOutput::Dot, None)),
    );
    ops.push(ScheduleOp::Reduce { src: s_s, dst: d_tile_s, axis: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: d_acc_s, input: d_tile_s, output: d_out_s, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: vis_acc_s, input: vis_tile_s, output: vis_out_s, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    // Optional sink backward + total visible count (so 1 key + 1 finite sink never hits singleton).
    let pass2_vis_view = if let Some(vt_s) = vis_total_s {
        op_attachments.insert(
            ops.len(),
            TileOpAttachment::Reduce(ReduceKind::SinkPullback {
                lse_view: lse_s,
                vis_view: vis_acc_s,
                sinks_view: aux.sinks_s,
                dsinks_view: dsinks_s,
                q_bounds_from: Some((q_g, 2)),
                lse_log2: cfg.lse_log2,
            }),
        );
        ops.push(ScheduleOp::Reduce { src: d_acc_s, dst: vt_s, axis: 0, role: 0 });
        if let (Some(dss), Some(dsg)) = (dsinks_s, dsinks_g) {
            if dsinks_reduce_add {
                op_attachments.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReduceAdd));
            }
            push_copy(&mut ops, &views, dss, dsg);
        }
        vt_s
    } else {
        vis_acc_s
    };

    // Pass 2: emit P, dS, dBias?, dQ, dK, dV.
    emit_kv_scores(&mut ops, &mut op_attachments);
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::Reduce(ScoreTransform {
            mask_view: aux.mask_s,
            bias_view: aux.bias_s,
            vis_view: Some(pass2_vis_view),
            scale_bits: cfg.scale_bits,
            kv_bounds_from: Some((k_g, 2)),
            score_cfg,
            lse_log2: cfg.lse_log2,
        }.pullback(dp_s, lse_s, PullbackOutput::Gradient { d_view: d_acc_s, d_out_view: None, dbias_view: dbias_s }, Some(p_s))),
    );
    ops.push(ScheduleOp::Reduce { src: s_s, dst: ds_s, axis: 1, role: 0 });
    if let (Some(dbs), Some(dbg)) = (dbias_s, dbias_g) {
        if dbias_reduce_add {
            op_attachments.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReduceAdd));
        }
        push_copy(&mut ops, &views, dbs, dbg);
    }
    ops.push(ScheduleOp::Product { lhs: ds_s, rhs: k_s, acc: dq_tile_s, m: cfg.tile_q, n: c.d32, k: cfg.tile_kv, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: dq_acc_s, input: dq_tile_s, output: dq_out_s, role: 0 });
    for (lhs, rhs, acc, dst) in [
        (ds_s, q_s, dk_tile_s, dk_g),
        (p_s, do_s, dv_tile_s, dv_g),
    ] {
        op_attachments.insert(ops.len(), TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
        ops.push(ScheduleOp::Product { lhs, rhs, acc, m: cfg.tile_kv, n: c.d32, k: cfg.tile_q, cta_group: 1, role: 0 });
        op_attachments.insert(ops.len(), TileOpAttachment::Drain(DrainMode::ReduceAdd));
        push_copy(&mut ops, &views, acc, dst);
    }
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    push_copy(&mut ops, &views, dq_acc_s, dq_g);

    tiled_program(
        name, (KernelFamily::Attention, LaunchVariant::Backward), c.grid,
        block_threads, views.0, ops, grid_remap, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic tiled RMSNorm backward [`TiledProgram`] lowering identically
/// to BOTH NVIDIA PTX (`MemorySpace::Smem`) and Google Cloud TPU Mosaic MLIR (`MemorySpace::Vmem`).
///
/// GMEM operand order: `[X, dY, inv_rms, weight?]`.
/// GMEM output order: `[dX, dW?]` (`dX` disjoint `Store`, `dW` F32 `ReduceAdd` across row tiles).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_row_norm_bwd_program(
    name: impl Into<String>,
    (rows, cols): (u64, u64),
    tile_rows: u32,
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    has_weight: bool,
) -> Result<TiledProgram, TiledProgramError> {
    let tr64 = u64::from(tile_rows);
    if rows == 0 || cols == 0 || tr64 == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "RMSNorm backward rows, cols, tile_rows must be positive".into(),
        });
    }
    let gx = row_grid(rows, tr64)?;
    let mut views = TileViews::default();
    let mut tile_maps = Vec::new();

    let x_g = views.add(dtype, vec![tr64, cols], &["r", "c"], MemorySpace::Gmem, false);
    let dy_g = views.add(dtype, vec![tr64, cols], &["r", "c"], MemorySpace::Gmem, false);
    let inv_g = views.add(ScalarDType::F32, vec![tr64], &["r"], MemorySpace::Gmem, false);
    let w_g = has_weight.then(|| views.add(dtype, vec![cols], &["c"], MemorySpace::Gmem, false));
    let dx_g = views.add(ScalarDType::F32, vec![tr64, cols], &["r", "c"], MemorySpace::Gmem, true);
    let dw_g = has_weight.then(|| views.add(ScalarDType::F32, vec![cols], &["c"], MemorySpace::Gmem, true));

    let x_s = views.add(dtype, vec![tr64, cols], &["r", "c"], stage_space, false);
    let dy_s = views.add(dtype, vec![tr64, cols], &["r", "c"], stage_space, false);
    let inv_s = views.add(ScalarDType::F32, vec![tr64], &["r"], stage_space, false);
    let w_s = has_weight.then(|| views.add(dtype, vec![cols], &["c"], stage_space, false));
    let dx_s = views.add(ScalarDType::F32, vec![tr64, cols], &["r", "c"], stage_space, false);
    let dw_s = has_weight.then(|| views.add(ScalarDType::F32, vec![cols], &["c"], stage_space, false));

    for vid in [x_g, dy_g, dx_g] {
        tile_maps.push(ViewTileMap {
            view_id: vid,
            global_shape: vec![rows, cols],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tr64 }],
        });
    }
    tile_maps.push(ViewTileMap {
        view_id: inv_g,
        global_shape: vec![rows],
        mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tr64 }],
    });

    let tile_bytes = dtype.byte_size_of(tr64 * cols);
    let dx_bytes = ScalarDType::F32.byte_size_of(tr64 * cols);
    let inv_bytes = ScalarDType::F32.byte_size_of(tr64);
    let w_bytes = dtype.byte_size_of(cols);
    let dw_bytes = ScalarDType::F32.byte_size_of(cols);

    let mut ops = vec![
        ScheduleOp::AsyncCopy { src: x_g, dst: x_s, ring: None, slot: 0, bytes: tile_bytes, role: 0, multicast_mask: 0 },
        ScheduleOp::AsyncCopy { src: dy_g, dst: dy_s, ring: None, slot: 0, bytes: tile_bytes, role: 0, multicast_mask: 0 },
        ScheduleOp::AsyncCopy { src: inv_g, dst: inv_s, ring: None, slot: 0, bytes: inv_bytes, role: 0, multicast_mask: 0 },
    ];
    if let (Some(wg), Some(ws)) = (w_g, w_s) {
        ops.push(ScheduleOp::AsyncCopy { src: wg, dst: ws, ring: None, slot: 0, bytes: w_bytes, role: 0, multicast_mask: 0 });
    }
    let mut op_attachments = BTreeMap::new();
    let bwd_idx = ops.len();
    ops.push(ScheduleOp::Reduce { src: dy_s, dst: dx_s, axis: 1, role: 0 });
    op_attachments.insert(
        bwd_idx,
        TileOpAttachment::Reduce(ReduceKind::RmsNormBwd {
            x_view: x_s,
            inv_view: inv_s,
            weight_view: w_s,
            dw_view: dw_s,
        }),
    );
    ops.push(ScheduleOp::AsyncCopy { src: dx_s, dst: dx_g, ring: None, slot: 0, bytes: dx_bytes, role: 0, multicast_mask: 0 });
    if let (Some(dws), Some(dwg)) = (dw_s, dw_g) {
        let dw_dr = ops.len();
        ops.push(ScheduleOp::AsyncCopy { src: dws, dst: dwg, ring: None, slot: 0, bytes: dw_bytes, role: 0, multicast_mask: 0 });
        op_attachments.insert(dw_dr, TileOpAttachment::Drain(DrainMode::ReduceAdd));
    }

    tiled_program(
        name, (KernelFamily::Reduction, LaunchVariant::Backward), [gx, 1, 1],
        block_threads, views.0, ops, GridRemap::Identity, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic chunked linear / gated state recurrence forward
/// [`TiledProgram`] (`H_{t+1} = exp(g_t) * H_t + K_t^T @ V_t`, `O_t = Q_t @ H_t + (Q_t @ K_t^T * decay) @ V_t`)
/// lowering identically to BOTH NVIDIA PTX (`MemorySpace::Smem`) and Google Cloud TPU Mosaic MLIR
/// (`MemorySpace::Vmem`).
///
/// GMEM operand order: `[Q, K, V, g_cum?]` (`g_cum [seq_len]` F32 cumulative log-decay per chunk).
/// GMEM output order: `[O, H_final]` (F32).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_chunk_recurrence_fwd_program(
    name: impl Into<String>,
    dims: (u64, u64, u64),
    chunk_size: u32,
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    scale: f32,
    gated: bool,
) -> Result<TiledProgram, TiledProgramError> {
    build_tiled_chunk_recurrence_fwd_with_options(
        name,
        dims,
        chunk_size,
        dtype,
        stage_space,
        block_threads,
        scale,
        gated,
        false,
        false,
    )
}

/// Builds a device-agnostic chunked linear / gated state recurrence forward [`TiledProgram`]
/// with optional initial state `H_0` (`has_initial_state`) and chunk-entry state tape `H_chunks`
/// (`emit_chunk_states`, storing `h_cast_s` per chunk as `[num_chunks * dk, dv]` in `dtype` for
/// direct consumption by [`build_tiled_chunk_recurrence_bwd_program`]).
///
/// GMEM operand order: `[Q, K, V, g_cum?, H_0?]`.
/// GMEM output order: `[O, H_final, H_chunks?]`.
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_chunk_recurrence_fwd_with_options(
    name: impl Into<String>,
    (seq_len, dk, dv): (u64, u64, u64),
    chunk_size: u32,
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    scale: f32,
    gated: bool,
    has_initial_state: bool,
    emit_chunk_states: bool,
) -> Result<TiledProgram, TiledProgramError> {
    let ChunkGrid {
        c64, dk32, dv32, num_chunks, h_chunks_rows, mut views, inputs: [q_g, k_g, v_g],
    } = ChunkGrid::new((seq_len, dk, dv), chunk_size, dtype, scale)?;
    let mut tile_maps = Vec::new();
    let g_g = gated.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], MemorySpace::Gmem, false));
    let h0_g = has_initial_state.then(|| views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], MemorySpace::Gmem, false));
    let o_g = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], MemorySpace::Gmem, true);
    let h_g = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], MemorySpace::Gmem, true);
    let hc_g = emit_chunk_states.then(|| views.add(dtype, vec![dk, dv], &["dk", "dv"], MemorySpace::Gmem, true));

    let q_s = views.add(dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let k_s = views.add(dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let v_s = views.add(dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let g_s = gated.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false));
    let h_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let h_dec_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let h_cast_s = views.add(dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let o_inter_raw_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let o_inter_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let s_raw_s = views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false);
    let s_dec_s = views.add(dtype, vec![c64, c64], &["c", "c2"], stage_space, false);
    let o_intra_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let o_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let k_dec_s = views.add(dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dh_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);

    for (vid, cols) in [(q_g, dk), (k_g, dk), (v_g, dv), (o_g, dv)] {
        tile_maps.push(ViewTileMap {
            view_id: vid,
            global_shape: vec![seq_len, cols],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: c64 }],
        });
    }
    if let Some(gg) = g_g {
        tile_maps.push(ViewTileMap {
            view_id: gg,
            global_shape: vec![seq_len],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: c64 }],
        });
    }
    if let Some(hcg) = hc_g {
        tile_maps.push(ViewTileMap {
            view_id: hcg,
            global_shape: vec![h_chunks_rows, dv],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: dk }],
        });
    }

    let qk_bytes = dtype.byte_size_of(c64 * dk);
    let v_bytes = dtype.byte_size_of(c64 * dv);
    let g_bytes = ScalarDType::F32.byte_size_of(c64);
    let o_bytes = ScalarDType::F32.byte_size_of(c64 * dv);
    let h_bytes = ScalarDType::F32.byte_size_of(dk * dv);
    let hc_bytes = dtype.byte_size_of(dk * dv);
    let one_bits = 1.0f32.to_bits();

    let mut ops: Vec<ScheduleOp> = if let Some(h0) = h0_g {
        vec![ScheduleOp::AsyncCopy {
            src: h0,
            dst: h_s,
            ring: None,
            slot: 0,
            bytes: h_bytes,
            role: 0,
            multicast_mask: 0,
        }]
    } else {
        let mut init_ops = vec![ScheduleOp::GenericStore { dst: h_s, space: stage_space, role: 0 }];
        if stage_space == MemorySpace::Smem {
            init_ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        }
        init_ops
    };
    let mut op_attachments: BTreeMap<usize, TileOpAttachment> = BTreeMap::new();

    ops.push(ScheduleOp::LoopStart { trip_count_hint: num_chunks, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: q_g, dst: q_s, ring: None, slot: 0, bytes: qk_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: k_g, dst: k_s, ring: None, slot: 0, bytes: qk_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: v_g, dst: v_s, ring: None, slot: 0, bytes: v_bytes, role: 0, multicast_mask: 0 });
    if let (Some(gg), Some(gs)) = (g_g, g_s) {
        ops.push(ScheduleOp::AsyncCopy { src: gg, dst: gs, ring: None, slot: 0, bytes: g_bytes, role: 0, multicast_mask: 0 });
    }
    ops.push(ScheduleOp::elementwise(vec![h_s], h_cast_s, 0));
    if let Some(hcg) = hc_g {
        ops.push(ScheduleOp::AsyncCopy {
            src: h_cast_s,
            dst: hcg,
            ring: None,
            slot: 0,
            bytes: hc_bytes,
            role: 0,
            multicast_mask: 0,
        });
    }
    ops.push(ScheduleOp::Product { lhs: q_s, rhs: h_cast_s, acc: o_inter_raw_s, m: chunk_size, n: dv32, k: dk32, cta_group: 1, role: 0 });
    push_decay(&mut ops, &mut op_attachments, o_inter_raw_s, o_inter_s, g_s, scale.to_bits(), ChunkDecayMode::RowForward);
    let qk_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: q_s, rhs: k_s, acc: s_raw_s, m: chunk_size, n: chunk_size, k: dk32, cta_group: 1, role: 0 });
    op_attachments.insert(qk_mm, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    push_decay(&mut ops, &mut op_attachments, s_raw_s, s_dec_s, g_s, scale.to_bits(), ChunkDecayMode::CausalIntra);
    ops.push(ScheduleOp::Product { lhs: s_dec_s, rhs: v_s, acc: o_intra_s, m: chunk_size, n: dv32, k: chunk_size, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::elementwise(vec![o_inter_s, o_intra_s], o_s, 0));
    ops.push(ScheduleOp::AsyncCopy { src: o_s, dst: o_g, ring: None, slot: 0, bytes: o_bytes, role: 0, multicast_mask: 0 });
    push_decay(&mut ops, &mut op_attachments, k_s, k_dec_s, g_s, one_bits, ChunkDecayMode::RowToTerminal);
    let dh_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: k_dec_s, rhs: v_s, acc: dh_s, m: dk32, n: dv32, k: chunk_size, cta_group: 1, role: 0 });
    op_attachments.insert(dh_mm, TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
    push_decay(&mut ops, &mut op_attachments, h_s, h_dec_s, g_s, one_bits, ChunkDecayMode::TileTerminal);
    ops.push(ScheduleOp::elementwise(vec![h_dec_s, dh_s], h_s, 0));
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: h_s, dst: h_g, ring: None, slot: 0, bytes: h_bytes, role: 0, multicast_mask: 0 });

    tiled_program(
        name, (KernelFamily::Recurrence, LaunchVariant::Main), [1, 1, 1],
        block_threads, views.0, ops, GridRemap::Identity, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic chunked linear / gated state recurrence backward
/// [`TiledProgram`] running in reverse chunk order (`TileIndexSource::LoopReverse(0)`) to emit
/// exact `dQ`, `dK`, `dV`, and initial-state gradient `dH_0` on BOTH NVIDIA PTX (`Smem`) and
/// Google Cloud TPU Mosaic MLIR (`Vmem`).
///
/// GMEM operand order: `[Q, K, V, dO, H_chunks, dH_final, g_cum?]`, where `H_chunks` packs the
/// `num_chunks` chunk-entry states as `[num_chunks * dk, dv]`.
/// GMEM output order: `[dQ, dK, dV, dH_0]` (F32).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_chunk_recurrence_bwd_program(
    name: impl Into<String>,
    dims: (u64, u64, u64),
    chunk_size: u32,
    dtype: ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    scale: f32,
    gated: bool,
) -> Result<TiledProgram, TiledProgramError> {
    let (seq_len, dk, dv) = dims;
    let ChunkGrid {
        c64, dk32, dv32, num_chunks, h_chunks_rows, mut views, inputs: [q_g, k_g, v_g],
    } = ChunkGrid::new((seq_len, dk, dv), chunk_size, dtype, scale)?;
    let mut tile_maps = Vec::new();
    let do_g = views.add(dtype, vec![c64, dv], &["c", "dv"], MemorySpace::Gmem, false);
    let hc_g = views.add(dtype, vec![dk, dv], &["dk", "dv"], MemorySpace::Gmem, false);
    let dhf_g = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], MemorySpace::Gmem, false);
    let g_g = gated.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], MemorySpace::Gmem, false));

    // GMEM outputs
    let dq_g = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], MemorySpace::Gmem, true);
    let dk_g = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], MemorySpace::Gmem, true);
    let dv_g = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], MemorySpace::Gmem, true);
    let dh0_g = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], MemorySpace::Gmem, true);

    // On-chip staged views
    let q_s = views.add(dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let k_s = views.add(dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let v_s = views.add(dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let do_s = views.add(dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let hc_s = views.add(dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let g_s = gated.then(|| views.add(ScalarDType::F32, vec![c64], &["c"], stage_space, false));
    let dh_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_cast_s = views.add(dtype, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let do_inter_s = views.add(dtype, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dq_inter_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dm_raw_s = views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false);
    let ds_s = views.add(dtype, vec![c64, c64], &["c", "c2"], stage_space, false);
    let dq_intra_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dq_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_intra_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_tilde_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_inter_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dk_s = views.add(ScalarDType::F32, vec![c64, dk], &["c", "dk"], stage_space, false);
    let s_raw_s = views.add(ScalarDType::F32, vec![c64, c64], &["c", "c2"], stage_space, false);
    let m_s = views.add(dtype, vec![c64, c64], &["c", "c2"], stage_space, false);
    let dv_intra_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let k_dec_s = views.add(dtype, vec![c64, dk], &["c", "dk"], stage_space, false);
    let dv_inter_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dv_s = views.add(ScalarDType::F32, vec![c64, dv], &["c", "dv"], stage_space, false);
    let dh_carry_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);
    let dh_out_s = views.add(ScalarDType::F32, vec![dk, dv], &["dk", "dv"], stage_space, false);

    for (vid, cols) in [
        (q_g, dk),
        (k_g, dk),
        (v_g, dv),
        (do_g, dv),
        (dq_g, dk),
        (dk_g, dk),
        (dv_g, dv),
    ] {
        tile_maps.push(ViewTileMap {
            view_id: vid,
            global_shape: vec![seq_len, cols],
            mappings: vec![TileDimMap {
                axis: 0,
                source: TileIndexSource::LoopReverse(0),
                step: c64,
            }],
        });
    }
    tile_maps.push(ViewTileMap {
        view_id: hc_g,
        global_shape: vec![h_chunks_rows, dv],
        mappings: vec![TileDimMap {
            axis: 0,
            source: TileIndexSource::LoopReverse(0),
            step: dk,
        }],
    });
    if let Some(gg) = g_g {
        tile_maps.push(ViewTileMap {
            view_id: gg,
            global_shape: vec![seq_len],
            mappings: vec![TileDimMap {
                axis: 0,
                source: TileIndexSource::LoopReverse(0),
                step: c64,
            }],
        });
    }

    let qk_bytes = dtype.byte_size_of(c64 * dk);
    let v_bytes = dtype.byte_size_of(c64 * dv);
    let hc_bytes = dtype.byte_size_of(dk * dv);
    let dh_bytes = ScalarDType::F32.byte_size_of(dk * dv);
    let g_bytes = ScalarDType::F32.byte_size_of(c64);
    let dq_bytes = ScalarDType::F32.byte_size_of(c64 * dk);
    let dv_bytes = ScalarDType::F32.byte_size_of(c64 * dv);
    let one_bits = 1.0f32.to_bits();
    let scale_bits = scale.to_bits();

    let mut ops = vec![ScheduleOp::AsyncCopy {
        src: dhf_g,
        dst: dh_s,
        ring: None,
        slot: 0,
        bytes: dh_bytes,
        role: 0,
        multicast_mask: 0,
    }];
    let mut op_attachments: BTreeMap<usize, TileOpAttachment> = BTreeMap::new();

    ops.push(ScheduleOp::LoopStart { trip_count_hint: num_chunks, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: q_g, dst: q_s, ring: None, slot: 0, bytes: qk_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: k_g, dst: k_s, ring: None, slot: 0, bytes: qk_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: v_g, dst: v_s, ring: None, slot: 0, bytes: v_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: do_g, dst: do_s, ring: None, slot: 0, bytes: v_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: hc_g, dst: hc_s, ring: None, slot: 0, bytes: hc_bytes, role: 0, multicast_mask: 0 });
    if let (Some(gg), Some(gs)) = (g_g, g_s) {
        ops.push(ScheduleOp::AsyncCopy { src: gg, dst: gs, ring: None, slot: 0, bytes: g_bytes, role: 0, multicast_mask: 0 });
    }
    ops.push(ScheduleOp::elementwise(vec![dh_s], dh_cast_s, 0));

    // dQ = (scale * exp(g) * dO) @ H_c^T + CausalIntra(dO @ V^T) @ K
    push_decay(&mut ops, &mut op_attachments, do_s, do_inter_s, g_s, scale_bits, ChunkDecayMode::RowForward);
    let dqi_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: do_inter_s, rhs: hc_s, acc: dq_inter_s, m: chunk_size, n: dk32, k: dv32, cta_group: 1, role: 0 });
    op_attachments.insert(dqi_mm, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    let dm_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: do_s, rhs: v_s, acc: dm_raw_s, m: chunk_size, n: chunk_size, k: dv32, cta_group: 1, role: 0 });
    op_attachments.insert(dm_mm, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    push_decay(&mut ops, &mut op_attachments, dm_raw_s, ds_s, g_s, scale_bits, ChunkDecayMode::CausalIntra);
    ops.push(ScheduleOp::Product { lhs: ds_s, rhs: k_s, acc: dq_intra_s, m: chunk_size, n: dk32, k: chunk_size, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::elementwise(vec![dq_inter_s, dq_intra_s], dq_s, 0));
    ops.push(ScheduleOp::AsyncCopy { src: dq_s, dst: dq_g, ring: None, slot: 0, bytes: dq_bytes, role: 0, multicast_mask: 0 });

    // dK = RowToTerminal(V @ dH^T) + dS^T @ Q
    let dki_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: ds_s, rhs: q_s, acc: dk_intra_s, m: chunk_size, n: dk32, k: chunk_size, cta_group: 1, role: 0 });
    op_attachments.insert(dki_mm, TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
    let dkt_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: v_s, rhs: dh_cast_s, acc: dk_tilde_s, m: chunk_size, n: dk32, k: dv32, cta_group: 1, role: 0 });
    op_attachments.insert(dkt_mm, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    push_decay(&mut ops, &mut op_attachments, dk_tilde_s, dk_inter_s, g_s, one_bits, ChunkDecayMode::RowToTerminal);
    ops.push(ScheduleOp::elementwise(vec![dk_inter_s, dk_intra_s], dk_s, 0));
    ops.push(ScheduleOp::AsyncCopy { src: dk_s, dst: dk_g, ring: None, slot: 0, bytes: dq_bytes, role: 0, multicast_mask: 0 });

    // dV = RowToTerminal(K) @ dH + CausalIntra(Q @ K^T)^T @ dO
    let qk_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: q_s, rhs: k_s, acc: s_raw_s, m: chunk_size, n: chunk_size, k: dk32, cta_group: 1, role: 0 });
    op_attachments.insert(qk_mm, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    push_decay(&mut ops, &mut op_attachments, s_raw_s, m_s, g_s, scale_bits, ChunkDecayMode::CausalIntra);
    let dvi_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: m_s, rhs: do_s, acc: dv_intra_s, m: chunk_size, n: dv32, k: chunk_size, cta_group: 1, role: 0 });
    op_attachments.insert(dvi_mm, TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
    push_decay(&mut ops, &mut op_attachments, k_s, k_dec_s, g_s, one_bits, ChunkDecayMode::RowToTerminal);
    ops.push(ScheduleOp::Product { lhs: k_dec_s, rhs: dh_cast_s, acc: dv_inter_s, m: chunk_size, n: dv32, k: dk32, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::elementwise(vec![dv_inter_s, dv_intra_s], dv_s, 0));
    ops.push(ScheduleOp::AsyncCopy { src: dv_s, dst: dv_g, ring: None, slot: 0, bytes: dv_bytes, role: 0, multicast_mask: 0 });

    // dH_c = exp(g[C-1]) * dH_{c+1} + Q^T @ (scale * exp(g) * dO)
    push_decay(&mut ops, &mut op_attachments, dh_s, dh_carry_s, g_s, one_bits, ChunkDecayMode::TileTerminal);
    let dho_mm = ops.len();
    ops.push(ScheduleOp::Product { lhs: q_s, rhs: do_inter_s, acc: dh_out_s, m: dk32, n: dv32, k: chunk_size, cta_group: 1, role: 0 });
    op_attachments.insert(dho_mm, TileOpAttachment::Product { transpose_lhs: true, transpose_rhs: false });
    ops.push(ScheduleOp::elementwise(vec![dh_carry_s, dh_out_s], dh_s, 0));
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: dh_s, dst: dh0_g, ring: None, slot: 0, bytes: dh_bytes, role: 0, multicast_mask: 0 });

    tiled_program(
        name, (KernelFamily::Recurrence, LaunchVariant::Backward), [1, 1, 1],
        block_threads, views.0, ops, GridRemap::Identity, tile_maps, op_attachments,
    )
}

/// Builds a complete device-agnostic multi-expert MoE grouped GEMM [`TiledProgram`] executing
/// `E` experts across `GridAxis::Z` with true 3D expert-local global backing shapes
/// (`A [E, M, K]`, `B [E, K, N]` or `[E, N, K]` when `transpose_b = true`, `C [E, M, N]`) so
/// arbitrary irregular `(M, N, K)` tails never bleed across experts, with optional L2-swizzled
/// `(X, Y)` grid remap, lowering identically to BOTH NVIDIA PTX (`Smem`, hardware `mma.sync` for
/// BF16/F16 tiles) and Google Cloud TPU Mosaic MLIR (`Vmem`, regular tile-divisible shapes).
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_grouped_gemm_program(
    name: impl Into<String>,
    (experts, m, n, k): (u32, u64, u64, u64),
    (tile_m, tile_n, tile_k): (u32, u32, u32),
    dtype: crate::ir::ScalarDType,
    stage_space: MemorySpace,
    block_threads: u32,
    grid_remap: GridRemap,
    transpose_b: bool,
) -> Result<TiledProgram, TiledProgramError> {
    let (tm64, tn64, tk64) = (u64::from(tile_m), u64::from(tile_n), u64::from(tile_k));
    if experts == 0 || m == 0 || n == 0 || k == 0 || tm64 == 0 || tn64 == 0 || tk64 == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "GroupedGemm requires positive experts, (M, N, K), and tile dimensions".into(),
        });
    }
    let gx = u32::try_from(m.div_ceil(tm64)).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "grid X overflows u32".into(),
    })?;
    let gy = u32::try_from(n.div_ceil(tn64)).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "grid Y overflows u32".into(),
    })?;
    let k_tiles = k.div_ceil(tk64);
    let e64 = u64::from(experts);
    let (b_gmem_tile, b_smem_tile, b_gnames, b_snames, b_gshape, b_maps) = if transpose_b {
        (
            vec![1, tn64, tk64],
            vec![tn64, tk64],
            ["e", "n", "k"],
            ["n", "k"],
            vec![e64, n, k],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
                TileDimMap { axis: 2, source: TileIndexSource::Loop(0), step: tk64 },
            ],
        )
    } else {
        (
            vec![1, tk64, tn64],
            vec![tk64, tn64],
            ["e", "k", "n"],
            ["k", "n"],
            vec![e64, k, n],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    };

    let views = vec![
        TensorView::row_major(0, dtype, vec![1, tm64, tk64], &["e", "m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, dtype, b_gmem_tile, &b_gnames, MemorySpace::Gmem, false),
        TensorView::row_major(2, ScalarDType::F32, vec![1, tm64, tn64], &["e", "m", "n"], MemorySpace::Gmem, true),
        TensorView::row_major(3, dtype, vec![tm64, tk64], &["m", "k"], stage_space, false),
        TensorView::row_major(4, dtype, b_smem_tile, &b_snames, stage_space, false),
        TensorView::row_major(5, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], stage_space, false),
        TensorView::row_major(6, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], stage_space, false),
        TensorView::row_major(7, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], stage_space, false),
    ];
    let tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![e64, m, k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 2, source: TileIndexSource::Loop(0), step: tk64 },
            ],
        },
        ViewTileMap {
            view_id: 1,
            global_shape: b_gshape,
            mappings: b_maps,
        },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![e64, m, n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ];

    let a_bytes = dtype.byte_size_of(tm64 * tk64);
    let b_bytes = dtype.byte_size_of(tk64 * tn64);
    let c_bytes = ScalarDType::F32.byte_size_of(tm64 * tn64);
    let mut ops = vec![ScheduleOp::GenericStore { dst: 5, space: stage_space, role: 0 }];
    if stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
    let prod_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: 6, m: tile_m, n: tile_n, k: tile_k, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: 5, input: 6, output: 7, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 0, multicast_mask: 0 });

    let mut op_attachments = BTreeMap::new();
    if transpose_b {
        op_attachments.insert(
            prod_idx,
            TileOpAttachment::Product {
                transpose_lhs: false,
                transpose_rhs: true,
            },
        );
    }
    tiled_program(
        name, (KernelFamily::Gemm, LaunchVariant::Main), [gx, gy, experts],
        block_threads, views, ops, grid_remap, tile_maps, op_attachments,
    )
}

/// Builds a device-agnostic row-wise `[R, C]` element-program [`TiledProgram`] (`rime.row_map`,
/// `SwiGLU`, pointwise `rime.row_chain`) lowered through `cute/schedule/rows.rs`.
///
/// The emitted kernel is shape-polymorphic in `(p_rows, p_cols)` at launch; `row_width_hint`
/// guides vector/register budgeting, and `smem_bytes` reserves batched `RowSums` CTA scratch in
/// `MemorySpace::Smem` so `verify_schedule` enforces exact SMEM bounds.
#[allow(clippy::too_many_arguments)]
pub fn build_tiled_row_program(
    name: impl Into<String>,
    variant: LaunchVariant,
    block_threads: u32,
    min_cta_per_sm: u32,
    row_width_hint: u32,
    accurate: bool,
    uses_pdl: bool,
    program_canonical: String,
    input_dtypes: &[ScalarDType],
    outputs: &[(ScalarDType, RowOutputKind)],
    smem_bytes: u32,
) -> Result<TiledProgram, TiledProgramError> {
    if input_dtypes.is_empty() || outputs.is_empty() || block_threads == 0 || min_cta_per_sm == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "RowProgram requires non-empty inputs/outputs and positive threads/min_cta".into(),
        });
    }
    let cols = u64::from(row_width_hint.max(1));
    let mut views = TileViews::default();
    let mut input_ids = Vec::with_capacity(input_dtypes.len());
    for &dt in input_dtypes {
        input_ids.push(views.add(dt, vec![1, cols], &["r", "c"], MemorySpace::Gmem, false));
    }
    let mut out_bindings = Vec::with_capacity(outputs.len());
    for &(dt, kind) in outputs {
        let (shape, names): (Vec<u64>, &[&str]) = match kind {
            RowOutputKind::Row => (vec![1, cols], &["r", "c"]),
            RowOutputKind::Parted { parts } => (vec![1, cols.saturating_mul(u64::from(parts.max(1)))], &["r", "c"]),
            RowOutputKind::RowSums { count } => (vec![1, u64::from(count.max(1))], &["r", "c"]),
            RowOutputKind::RowSumScalar => (vec![1], &["r"]),
            RowOutputKind::ColPartial { .. } => {
                return Err(TiledProgramError::InvalidGlobalShape {
                    view: 0,
                    detail: "RowProgram does not support ColPartial outputs".into(),
                });
            }
        };
        let oid = views.add(dt, shape, names, MemorySpace::Gmem, true);
        out_bindings.push((oid, kind));
    }
    if smem_bytes > 0 {
        let words = u64::from(smem_bytes.div_ceil(4));
        views.add(ScalarDType::U32, vec![words], &["s"], MemorySpace::Smem, false);
    }
    let ops = vec![ScheduleOp::elementwise(input_ids, out_bindings[0].0, 0)];
    let mut op_attachments = BTreeMap::new();
    op_attachments.insert(
        0,
        TileOpAttachment::RowProgram {
            program_canonical,
            outputs: out_bindings,
            accurate,
            uses_pdl,
            min_cta_per_sm,
            row_width_hint,
        },
    );
    tiled_program(
        name,
        (KernelFamily::Reduction, variant),
        [1, 1, 1],
        block_threads,
        views.0,
        ops,
        GridRemap::Identity,
        Vec::new(),
        op_attachments,
    )
}

/// Configuration for [`build_tiled_row_reduce_program`].
#[derive(Debug, Clone)]
pub struct RowReduceProgramConfig {
    pub name: String,
    pub variant: LaunchVariant,
    pub block_threads: u32,
    pub min_cta_per_sm: u32,
    pub row_width_hint: u32,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub reduce: RowReduceMode,
    pub pre_program: String,
    pub pre_side_indices: Vec<usize>,
    pub post_program: String,
    pub post_side_indices: Vec<usize>,
    /// `(dtype, layout)` per kernel GMEM input view in exact ABI order.
    pub inputs: Vec<(ScalarDType, RowInputAxis)>,
    /// Output GMEM view dtypes in exact ABI order (`[primary_out?, aux0.., stat_outs.., fp8_scale?]`).
    pub output_dtypes: Vec<ScalarDType>,
    /// Maps each auxiliary row output to `(is_post, prog_out_idx)`.
    pub aux_sources: Vec<(bool, u16)>,
    pub stage_cap_elems: u32,
    pub smem_bytes: u32,
    pub runtime_eps: bool,
    pub stat_outputs: RowReduceStats,
    pub warp_per_row: bool,
    pub precomputed_sum_index: Option<usize>,
    pub fp8_scale_output: bool,
}

fn row_inputs(views: &mut TileViews, inputs: &[(ScalarDType, RowInputAxis)], cols: u64) -> Vec<BufferId> {
    inputs.iter().map(|&(dt, axis)| match axis {
        RowInputAxis::Col1D => views.add(dt, vec![cols], &["c"], MemorySpace::Gmem, false),
        RowInputAxis::Row1D => views.add(dt, vec![1], &["r"], MemorySpace::Gmem, false),
        RowInputAxis::Elem2D => views.add(dt, vec![1, cols], &["r", "c"], MemorySpace::Gmem, false),
        RowInputAxis::Parted { parts } => views.add(dt, vec![1, parts.into(), cols], &["r", "p", "c"], MemorySpace::Gmem, false),
    }).collect()
}

fn row_side_views(inputs: &[BufferId], indices: &[usize]) -> Result<Vec<BufferId>, TiledProgramError> {
    indices.iter().map(|&idx| inputs.get(idx).copied().ok_or_else(|| TiledProgramError::InvalidGlobalShape {
        view: 0, detail: format!("row program side index {idx} out of range"),
    })).collect()
}

fn finish_row_program(
    name: String, variant: LaunchVariant, threads: u32, mut views: TileViews, smem: u32,
    (inputs, output): (Vec<BufferId>, BufferId), attachment: TileOpAttachment,
) -> Result<TiledProgram, TiledProgramError> {
    if smem > 0 {
        views.add(ScalarDType::U32, vec![smem.div_ceil(4).into()], &["s"], MemorySpace::Smem, false);
    }
    tiled_program(name, (KernelFamily::Reduction, variant), [1; 3], threads, views.0,
        vec![ScheduleOp::elementwise(inputs, output, 0)], GridRemap::Identity, vec![], BTreeMap::from([(0, attachment)]))
}

/// Builds a device-agnostic multi-pass row-reduction [`TiledProgram`] (`pre_program` ->
/// `RowReduceMode` -> `post_program`) lowered through `cute/schedule/rows.rs`.
pub fn build_tiled_row_reduce_program(
    cfg: RowReduceProgramConfig,
) -> Result<TiledProgram, TiledProgramError> {
    let stats_only = cfg.post_program.trim().is_empty();
    let row_out_count = usize::from(!stats_only) + cfg.aux_sources.len();
    let expected_outs =
        row_out_count + cfg.stat_outputs.count() + usize::from(cfg.fp8_scale_output);
    if cfg.inputs.is_empty()
        || cfg.output_dtypes.is_empty()
        || expected_outs != cfg.output_dtypes.len()
        || cfg.block_threads == 0
        || cfg.min_cta_per_sm == 0
    {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "RowReduceProgram requires non-empty inputs/outputs, matching aux/stat/scale counts, and positive threads/min_cta".into(),
        });
    }
    let cols = u64::from(cfg.row_width_hint.max(1));
    let mut views = TileViews::default();
    let input_ids = row_inputs(&mut views, &cfg.inputs, cols);
    let pre_side_views = row_side_views(&input_ids, &cfg.pre_side_indices)?;
    let post_side_views = row_side_views(&input_ids, &cfg.post_side_indices)?;
    let precomputed_sum_view = match cfg.precomputed_sum_index {
        Some(idx) => Some(*input_ids.get(idx).ok_or_else(|| TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: format!("RowReduceProgram precomputed_sum index {idx} out of range"),
        })?),
        None => None,
    };
    let mut out_ids = Vec::with_capacity(cfg.output_dtypes.len());
    for (i, &dt) in cfg.output_dtypes.iter().enumerate() {
        if i < row_out_count {
            out_ids.push(views.add(dt, vec![1, cols], &["r", "c"], MemorySpace::Gmem, true));
        } else {
            out_ids.push(views.add(dt, vec![1], &["r"], MemorySpace::Gmem, true));
        }
    }
    finish_row_program(cfg.name, cfg.variant, cfg.block_threads, views, cfg.smem_bytes,
        (input_ids, out_ids[0]),
        TileOpAttachment::RowReduceProgram {
            pre_program: cfg.pre_program,
            pre_side_views,
            post_program: cfg.post_program,
            post_side_views,
            reduce: cfg.reduce,
            aux_sources: cfg.aux_sources,
            stage_cap_elems: cfg.stage_cap_elems,
            outputs: out_ids,
            runtime_eps: cfg.runtime_eps,
            stat_outputs: cfg.stat_outputs,
            warp_per_row: cfg.warp_per_row,
            precomputed_sum_view,
            fp8_scale_output: cfg.fp8_scale_output,
            accurate: cfg.accurate,
            uses_pdl: cfg.uses_pdl,
            min_cta_per_sm: cfg.min_cta_per_sm,
            row_width_hint: cfg.row_width_hint,
        },
    )
}

/// Configuration for [`build_tiled_row_persistent_reduce_program`].
#[derive(Debug, Clone)]
pub struct RowPersistentReduceConfig {
    pub name: String,
    pub variant: LaunchVariant,
    pub block_threads: u32,
    pub min_cta_per_sm: u32,
    pub row_width_hint: u32,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub pass1_program: String,
    pub pass1_side_indices: Vec<usize>,
    pub pass2_program: String,
    pub pass2_side_indices: Vec<usize>,
    pub single_reg_pass2_program: String,
    pub single_reg_pass2_side_indices: Vec<usize>,
    pub num_row_reds: u8,
    pub carried_count: u8,
    /// `(dtype, layout)` per kernel GMEM input view in exact ABI order.
    pub inputs: Vec<(ScalarDType, RowInputAxis)>,
    /// `(dtype, kind)` per kernel GMEM output view in exact ABI order.
    pub outputs: Vec<(ScalarDType, RowOutputKind)>,
    pub stage_smem_bytes: u32,
    pub smem_bytes: u32,
    pub warp_per_row: bool,
    pub single_reg_eligible: bool,
    pub single_reg_col_align: u32,
    pub wpr_multi_elems: u8,
}

/// Builds a device-agnostic persistent row-reduction + column-partial [`TiledProgram`] lowered
/// through `cute/schedule/rows.rs`.
pub fn build_tiled_row_persistent_reduce_program(
    cfg: RowPersistentReduceConfig,
) -> Result<TiledProgram, TiledProgramError> {
    if cfg.inputs.is_empty()
        || cfg.outputs.is_empty()
        || cfg.pass2_program.trim().is_empty()
        || cfg.block_threads == 0
        || cfg.min_cta_per_sm == 0
    {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "RowPersistentReduce requires non-empty inputs/outputs, pass2_program, and positive threads/min_cta".into(),
        });
    }
    let cols = u64::from(cfg.row_width_hint.max(1));
    let mut views = TileViews::default();
    let input_ids = row_inputs(&mut views, &cfg.inputs, cols);
    let pass1_side_views = row_side_views(&input_ids, &cfg.pass1_side_indices)?;
    let pass2_side_views = row_side_views(&input_ids, &cfg.pass2_side_indices)?;
    let single_reg_pass2_side_views = row_side_views(&input_ids, &cfg.single_reg_pass2_side_indices)?;
    let mut out_bindings = Vec::with_capacity(cfg.outputs.len());
    for &(dt, kind) in &cfg.outputs {
        let (shape, names): (Vec<u64>, &[&str]) = match kind {
            RowOutputKind::Row | RowOutputKind::ColPartial { .. } => (vec![1, cols], &["r", "c"]),
            RowOutputKind::Parted { parts } => {
                (vec![1, cols.saturating_mul(u64::from(parts.max(1)))], &["r", "c"])
            }
            RowOutputKind::RowSums { count } => (vec![1, u64::from(count.max(1))], &["r", "c"]),
            RowOutputKind::RowSumScalar => (vec![1], &["r"]),
        };
        let oid = views.add(dt, shape, names, MemorySpace::Gmem, true);
        out_bindings.push((oid, kind));
    }
    finish_row_program(cfg.name, cfg.variant, cfg.block_threads, views, cfg.smem_bytes,
        (input_ids, out_bindings[0].0),
        TileOpAttachment::RowPersistentReduce {
            pass1_program: cfg.pass1_program,
            pass1_side_views,
            pass2_program: cfg.pass2_program,
            pass2_side_views,
            single_reg_pass2_program: cfg.single_reg_pass2_program,
            single_reg_pass2_side_views,
            num_row_reds: cfg.num_row_reds,
            carried_count: cfg.carried_count,
            outputs: out_bindings,
            stage_smem_bytes: cfg.stage_smem_bytes,
            warp_per_row: cfg.warp_per_row,
            single_reg_eligible: cfg.single_reg_eligible,
            single_reg_col_align: cfg.single_reg_col_align,
            wpr_multi_elems: cfg.wpr_multi_elems,
            accurate: cfg.accurate,
            uses_pdl: cfg.uses_pdl,
            min_cta_per_sm: cfg.min_cta_per_sm,
            row_width_hint: cfg.row_width_hint,
        },
    )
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

/// Flow-sensitive, ring-slot-aware reaching-GMEM provenance validator for whole-row reductions
/// (`RmsNorm`, `RmsNormBwd`) and gated `ChunkDecay` (`g[C-1]`).
mod provenance {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{ReduceKind, TileOpAttachment, TiledProgram, TiledProgramError, ViewTileMap};
    use crate::ir::{BufferId, MemorySpace, ScheduleOp};

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum ProvLoc {
        Base(BufferId),
        RingSlot(u32, u32, BufferId),
        Consumer(BufferId),
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    struct BlockSummary {
        entries: BTreeMap<ProvLoc, (BTreeSet<BufferId>, BTreeSet<ProvLoc>)>,
    }

    impl BlockSummary {
        fn eval_loc(&self, loc: ProvLoc) -> (BTreeSet<BufferId>, BTreeSet<ProvLoc>) {
            if let Some((g, f)) = self.entries.get(&loc) {
                (g.clone(), f.clone())
            } else {
                let mut f = BTreeSet::new();
                f.insert(loc);
                (BTreeSet::new(), f)
            }
        }

        fn set_strong(
            &mut self,
            loc: ProvLoc,
            mut fresh: BTreeSet<BufferId>,
            flow: BTreeSet<ProvLoc>,
            gmem_self: Option<BufferId>,
        ) {
            if let Some(gid) = gmem_self {
                fresh.insert(gid);
            }
            self.entries.insert(loc, (fresh, flow));
        }

        fn union_write(
            &mut self,
            loc: ProvLoc,
            fresh: BTreeSet<BufferId>,
            flow: BTreeSet<ProvLoc>,
            gmem_self: Option<BufferId>,
        ) {
            let (mut cur_g, mut cur_f) = self.eval_loc(loc);
            cur_g.extend(fresh);
            cur_f.extend(flow);
            if let Some(gid) = gmem_self {
                cur_g.insert(gid);
            }
            self.entries.insert(loc, (cur_g, cur_f));
        }

        fn compose(after: &Self, before: &Self) -> Self {
            let mut out = before.entries.clone();
            for (&loc, (fresh_a, flow_a)) in &after.entries {
                let mut fresh = fresh_a.clone();
                let mut flow = BTreeSet::new();
                for &f in flow_a {
                    let (gb, fb) = before.eval_loc(f);
                    fresh.extend(gb);
                    flow.extend(fb);
                }
                out.insert(loc, (fresh, flow));
            }
            Self { entries: out }
        }

        fn pow(&self, mut exp: u64) -> Self {
            if exp == 0 {
                return Self::default();
            }
            let mut res = Self::default();
            let mut base = self.clone();
            while exp > 0 {
                if exp & 1 == 1 {
                    res = Self::compose(&base, &res);
                }
                exp >>= 1;
                if exp > 0 {
                    let sq = Self::compose(&base, &base);
                    if sq == base {
                        res = Self::compose(&base, &res);
                        break;
                    }
                    base = sq;
                }
            }
            res
        }

        fn apply(
            &self,
            state: &BTreeMap<ProvLoc, BTreeSet<BufferId>>,
        ) -> BTreeMap<ProvLoc, BTreeSet<BufferId>> {
            let mut out = state.clone();
            for (&loc, (fresh, flow)) in &self.entries {
                let mut vals = fresh.clone();
                for f in flow {
                    if let Some(s) = state.get(f) {
                        vals.extend(s.iter().copied());
                    }
                }
                out.insert(loc, vals);
            }
            out
        }
    }

    #[derive(Clone, Default)]
    struct RingTracker {
        active_cons: BTreeMap<BufferId, (u32, u32)>,
        ring_fills: BTreeMap<(u32, u32), BTreeSet<BufferId>>,
        ready_slots: BTreeMap<(u32, u32), BTreeSet<BufferId>>,
    }

    impl RingTracker {
        fn read_loc(&self, vid: BufferId) -> ProvLoc {
            if self.active_cons.contains_key(&vid) {
                ProvLoc::Consumer(vid)
            } else {
                ProvLoc::Base(vid)
            }
        }
    }

    pub(super) fn validate_reduction_gmem_provenance(
        prog: &TiledProgram,
        map_by_view: &BTreeMap<BufferId, &ViewTileMap>,
        views_needing_tail_bounds: &BTreeSet<BufferId>,
        consumer_ring_bindings: Option<&BTreeMap<usize, BTreeMap<BufferId, u64>>>,
    ) -> Result<(), TiledProgramError> {
        let has_checked = prog.op_attachments.values().any(|att| {
            matches!(
                att,
                TileOpAttachment::Reduce(
                    ReduceKind::RmsNorm { .. }
                        | ReduceKind::RmsNormBwd { .. }
                        | ReduceKind::ChunkDecay { g_view: Some(_), .. }
                )
            )
        });
        if !has_checked {
            return Ok(());
        }

        let sched = &prog.schedule;
        let gmem_views: BTreeSet<BufferId> = sched
            .views
            .iter()
            .filter(|v| v.space == MemorySpace::Gmem)
            .map(|v| v.id)
            .collect();
        let view_bytes_by_id: BTreeMap<BufferId, u64> =
            sched.views.iter().map(|v| (v.id, v.bytes())).collect();
        let mut all_ring_slot_views: BTreeMap<(u32, u32), BTreeSet<BufferId>> = BTreeMap::new();
        let mut loop_end_for: BTreeMap<usize, usize> = BTreeMap::new();
        let mut lp_open: Vec<usize> = Vec::new();
        for (idx, op) in sched.ops.iter().enumerate() {
            match op {
                ScheduleOp::LoopStart { .. } => lp_open.push(idx),
                ScheduleOp::LoopEnd { .. } => {
                    if let Some(s) = lp_open.pop() {
                        loop_end_for.insert(s, idx);
                    }
                }
                ScheduleOp::AsyncCopy { dst, ring: Some(rid), slot, .. } => {
                    all_ring_slot_views.entry((*rid, *slot)).or_default().insert(*dst);
                }
                _ => {}
            }
        }

        let apply_op = |op_idx: usize, sum: &mut BlockSummary, rt: &mut RingTracker| {
            let gself = |vid: BufferId| gmem_views.contains(&vid).then_some(vid);
            match &sched.ops[op_idx] {
                ScheduleOp::RingAcquire { ring, slot, for_producer, .. } => {
                    if *for_producer {
                        rt.ready_slots.remove(&(*ring, *slot));
                        rt.ring_fills.insert((*ring, *slot), BTreeSet::new());
                        if let Some(vids) = all_ring_slot_views.get(&(*ring, *slot)) {
                            for &vid in vids {
                                sum.set_strong(
                                    ProvLoc::RingSlot(*ring, *slot, vid),
                                    BTreeSet::new(),
                                    BTreeSet::new(),
                                    None,
                                );
                            }
                        }
                    } else {
                        let bound_vids: Vec<BufferId> = if let Some(plan_binds) = consumer_ring_bindings {
                            plan_binds
                                .get(&op_idx)
                                .map(|m| m.keys().copied().collect())
                                .unwrap_or_default()
                        } else {
                            rt.ready_slots
                                .get(&(*ring, *slot))
                                .map(|s| s.iter().copied().collect())
                                .unwrap_or_default()
                        };
                        for vid in bound_vids {
                            let (g, f) = sum.eval_loc(ProvLoc::RingSlot(*ring, *slot, vid));
                            sum.set_strong(ProvLoc::Consumer(vid), g, f, None);
                            rt.active_cons.insert(vid, (*ring, *slot));
                        }
                    }
                }
                ScheduleOp::RingRelease { ring, slot, for_producer, .. } => {
                    if *for_producer {
                        if let Some(filled) = rt.ring_fills.remove(&(*ring, *slot))
                            && !filled.is_empty()
                        {
                            rt.ready_slots.insert((*ring, *slot), filled);
                        }
                    } else {
                        rt.active_cons.retain(|_, &mut (r, s)| !(r == *ring && s == *slot));
                    }
                }
                ScheduleOp::AsyncCopy { src, dst, ring, slot, bytes, .. } => {
                    let (g, f) = sum.eval_loc(rt.read_loc(*src));
                    if let Some(rid) = ring {
                        rt.ring_fills.entry((*rid, *slot)).or_default().insert(*dst);
                        sum.union_write(ProvLoc::RingSlot(*rid, *slot, *dst), g, f, None);
                    } else {
                        rt.active_cons.remove(dst);
                        if view_bytes_by_id.get(dst).copied() == Some(*bytes) {
                            sum.set_strong(ProvLoc::Base(*dst), g, f, gself(*dst));
                        } else {
                            sum.union_write(ProvLoc::Base(*dst), g, f, gself(*dst));
                        }
                    }
                }
                ScheduleOp::Elementwise { inputs, output, .. } => {
                    let mut g = BTreeSet::new();
                    let mut f = BTreeSet::new();
                    for &inp in inputs {
                        let (gi, fi) = sum.eval_loc(rt.read_loc(inp));
                        g.extend(gi);
                        f.extend(fi);
                    }
                    rt.active_cons.remove(output);
                    sum.set_strong(ProvLoc::Base(*output), g, f, gself(*output));
                }
                ScheduleOp::ScanStep { state: st_id, input, output, .. } => {
                    let st_loc = rt.read_loc(*st_id);
                    let (mut g, mut f) = sum.eval_loc(st_loc);
                    let (gi, fi) = sum.eval_loc(rt.read_loc(*input));
                    g.extend(gi);
                    f.extend(fi);
                    let st_self = matches!(st_loc, ProvLoc::Base(_))
                        .then(|| gself(*st_id))
                        .flatten();
                    sum.set_strong(st_loc, g.clone(), f.clone(), st_self);
                    rt.active_cons.remove(output);
                    sum.set_strong(ProvLoc::Base(*output), g, f, gself(*output));
                }
                ScheduleOp::GenericStore { dst, .. } => {
                    rt.active_cons.remove(dst);
                    sum.set_strong(ProvLoc::Base(*dst), BTreeSet::new(), BTreeSet::new(), gself(*dst));
                }
                ScheduleOp::Product { acc, .. } => {
                    rt.active_cons.remove(acc);
                    sum.set_strong(ProvLoc::Base(*acc), BTreeSet::new(), BTreeSet::new(), gself(*acc));
                }
                ScheduleOp::Reduce { dst, .. } => {
                    rt.active_cons.remove(dst);
                    sum.set_strong(ProvLoc::Base(*dst), BTreeSet::new(), BTreeSet::new(), gself(*dst));
                    if let Some(TileOpAttachment::Reduce(kind)) = prog.op_attachment(op_idx) {
                        match *kind {
                            ReduceKind::OnlineSoftmax { p_view, sum_view, .. } => {
                                rt.active_cons.remove(&p_view);
                                rt.active_cons.remove(&sum_view);
                                sum.set_strong(ProvLoc::Base(p_view), BTreeSet::new(), BTreeSet::new(), gself(p_view));
                                sum.set_strong(ProvLoc::Base(sum_view), BTreeSet::new(), BTreeSet::new(), gself(sum_view));
                            }
                            ReduceKind::SoftmaxPullback { .. } => {
                                for id in kind.pullback_writes() {
                                    rt.active_cons.remove(&id);
                                    sum.set_strong(ProvLoc::Base(id), BTreeSet::new(), BTreeSet::new(), gself(id));
                                }
                            }
                            ReduceKind::RmsNorm { inv_view: Some(iv), .. }
                            | ReduceKind::RmsNormBwd { dw_view: Some(iv), .. } => {
                                rt.active_cons.remove(&iv);
                                sum.set_strong(ProvLoc::Base(iv), BTreeSet::new(), BTreeSet::new(), gself(iv));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        };

        // Pass 1 (bottom-up, O(ops)): build loop body & exact `trips`-power summaries.
        let mut loop_body_sum: BTreeMap<usize, BlockSummary> = BTreeMap::new();
        let mut loop_exit_sum: BTreeMap<usize, BlockSummary> = BTreeMap::new();
        type LoopEntry = (usize, u64, RingTracker);
        let mut stack_sum: Vec<(Option<LoopEntry>, BlockSummary)> = vec![(None, BlockSummary::default())];
        let mut rt_pass1 = RingTracker::default();
        for (idx, op) in sched.ops.iter().enumerate() {
            match op {
                ScheduleOp::LoopStart { trip_count_hint, .. } => {
                    stack_sum.push((Some((idx, *trip_count_hint, rt_pass1.clone())), BlockSummary::default()));
                }
                ScheduleOp::LoopEnd { .. } => {
                    if let Some((Some((start_idx, trips, saved_rt)), body_s)) = stack_sum.pop() {
                        if trips == 0 {
                            rt_pass1 = saved_rt;
                        }
                        let exit_s = body_s.pow(trips);
                        loop_body_sum.insert(start_idx, body_s);
                        if let Some((_, parent_s)) = stack_sum.last_mut() {
                            *parent_s = BlockSummary::compose(&exit_s, parent_s);
                        }
                        loop_exit_sum.insert(start_idx, exit_s);
                    }
                }
                _ => {
                    if let Some((_, cur_s)) = stack_sum.last_mut() {
                        apply_op(idx, cur_s, &mut rt_pass1);
                    }
                }
            }
        }

        let check_full_axis1 = |op_idx: usize,
                                vid: BufferId,
                                label: &str,
                                rt: &RingTracker,
                                state: &BTreeMap<ProvLoc, BTreeSet<BufferId>>|
         -> Result<(), TiledProgramError> {
            let Some(vv) = sched.views.iter().find(|v| v.id == vid) else {
                return Ok(());
            };
            let Some(g_ids) = state.get(&rt.read_loc(vid)) else {
                return Ok(());
            };
            for &g_id in g_ids {
                if let Some(tm) = map_by_view.get(&g_id) {
                    let bad = if tm.global_shape.len() == 2 {
                        tm.global_shape[1] != vv.shape[1] || tm.mappings.iter().any(|m| m.axis == 1)
                    } else {
                        views_needing_tail_bounds.contains(&g_id)
                    };
                    if bad {
                        return Err(TiledProgramError::InvalidAttachment {
                            op_idx,
                            detail: format!(
                                "{label} view {vid} (backed by GMEM {g_id}) requires full unsplit reduction axis 1"
                            ),
                        });
                    }
                }
            }
            Ok(())
        };

        // Pass 2 (top-down, O(ops)): check each reduction against its exact reaching state.
        let mut state: BTreeMap<ProvLoc, BTreeSet<BufferId>> = BTreeMap::new();
        for &gid in &gmem_views {
            state.entry(ProvLoc::Base(gid)).or_default().insert(gid);
        }
        let mut rt = RingTracker::default();
        let mut exit_state_stack: Vec<BTreeMap<ProvLoc, BTreeSet<BufferId>>> = Vec::new();
        let mut idx = 0usize;
        while idx < sched.ops.len() {
            match &sched.ops[idx] {
                ScheduleOp::LoopStart { trip_count_hint, .. } => {
                    let Some(&close_idx) = loop_end_for.get(&idx) else {
                        idx += 1;
                        continue;
                    };
                    if *trip_count_hint == 0 {
                        idx = close_idx + 1;
                        continue;
                    }
                    let exit_st = loop_exit_sum
                        .get(&idx)
                        .map(|s| s.apply(&state))
                        .unwrap_or_else(|| state.clone());
                    exit_state_stack.push(exit_st);
                    if *trip_count_hint >= 2
                        && let Some(body_s) = loop_body_sum.get(&idx)
                    {
                        for _ in 1..*trip_count_hint {
                            let next = body_s.apply(&state);
                            let mut grew = false;
                            for (k, vs) in next {
                                let e = state.entry(k).or_default();
                                let prev = e.len();
                                e.extend(vs);
                                if e.len() != prev {
                                    grew = true;
                                }
                            }
                            if !grew {
                                break;
                            }
                        }
                    }
                    idx += 1;
                }
                ScheduleOp::LoopEnd { .. } => {
                    if let Some(exit_st) = exit_state_stack.pop() {
                        state = exit_st;
                    }
                    idx += 1;
                }
                _ => {
                    if let ScheduleOp::Reduce { src, .. } = sched.ops[idx]
                        && let Some(att) = prog.op_attachments.get(&idx)
                    {
                        match att {
                            TileOpAttachment::Reduce(ReduceKind::RmsNorm { .. }) => {
                                check_full_axis1(idx, src, "RmsNorm", &rt, &state)?;
                            }
                            TileOpAttachment::Reduce(ReduceKind::RmsNormBwd { x_view, .. }) => {
                                check_full_axis1(idx, src, "RmsNormBwd", &rt, &state)?;
                                check_full_axis1(idx, *x_view, "RmsNormBwd", &rt, &state)?;
                            }
                            TileOpAttachment::Reduce(ReduceKind::ChunkDecay {
                                g_view: Some(gv_id),
                                seq_bounds_from: None,
                                ..
                            }) => {
                                if let Some(g_ids) = state.get(&rt.read_loc(*gv_id)) {
                                    for &g_id in g_ids {
                                        if views_needing_tail_bounds.contains(&g_id) {
                                            return Err(TiledProgramError::InvalidAttachment {
                                                op_idx: idx,
                                                detail: format!(
                                                    "ChunkDecay g_view {gv_id} (backed by GMEM {g_id}) cannot have tail overhang"
                                                ),
                                            });
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut single = BlockSummary::default();
                    apply_op(idx, &mut single, &mut rt);
                    state = single.apply(&state);
                    idx += 1;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        BarrierSpec, KernelFamily, LaunchVariant, PrecisionMode, RoleKind, RoleSpec, ScalarDType,
        Scope, TensorView,
    };

    #[test]
    fn online_products_follow_values_and_stop_at_overwrites() {
        let mut p = build_tiled_online_product(
            "rectangular", [32, 63, 16, 48], [32, 32], ScalarDType::Bf16,
            MemorySpace::Smem, 128, GridRemap::Identity, 0.5, [true, false],
        ).unwrap();
        let [score, value] = p.online_products().next().unwrap();
        assert_eq!([score.m, score.n, score.k], [32, 32, 16]);
        assert_eq!([value.m, value.n, value.k], [32, 48, 32]);
        p.schedule.ops.insert(value.op, ScheduleOp::GenericStore {
            dst: value.lhs, space: MemorySpace::Smem, role: value.role,
        });
        assert!(p.online_products().next().is_none());
    }

    #[test]
    fn fragments_cover_each_k_and_n_atom_once_without_clobbering_live_inputs() {
        use rime_cute::{MmaAtom, MmaOperandType, TiledMma};
        let atom = MmaAtom::mma_sync(MmaOperandType::Bf16);
        for (n, k, width) in [(1, 3, 2), (5, 4, 2), (6, 3, 3), (8, 2, 8)] {
            let tile = TiledMma::new(atom, [4, 1, 1], [1, n, k]).unwrap();
            let mut counts = vec![0u32; (n * k) as usize];
            let mut prior: Option<FragmentStep> = None;
            for step in product_fragments(tile, std::num::NonZeroU32::new(width).unwrap()) {
                if let Some(prev) = prior {
                    assert_eq!(prev.a_bank == step.a_bank, prev.k == step.k);
                    assert_ne!(prev.b_bank, step.b_bank);
                }
                assert!(step.count <= width && step.first_n + step.count <= n);
                for col in step.first_n..step.first_n + step.count {
                    counts[(step.k * n + col) as usize] += 1;
                }
                prior = Some(step);
            }
            assert!(counts.into_iter().all(|count| count == 1));
        }
    }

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
        // Large grid whose `ry * gx` exceeds `u32::MAX` (`131072 * 32768 = 2^32`) must not wrap
        // or saturate: raw `(0, 32768)` maps cleanly inside the second half of the grid, not `(0, 0)`.
        let big = [131_072u32, 32_769, 1];
        let remap = GridRemap::SwizzleGroup { group_x: 2 };
        let mapped = remap.eval(big, [0, 32_768, 0]);
        assert_ne!(mapped, [0, 0, 0]);
        assert!(mapped[0] < big[0] && mapped[1] < big[1]);
        assert_eq!(remap.eval(big, [0, 0, 0]), [0, 0, 0]);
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
            physical_layout: None,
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

        // Mixed grid+loop output ownership:
        // - Collision: tile [4], global [12], grid.x=2, loop depth 0 trips=2, X*4 + Loop(0)*4
        //   collides on [4..8) between (CTA 0, iter 1) and (CTA 1, iter 0) -> rejected.
        // - Legal interleaved: tile [4], global [16], X*4 + Loop(0)*8 -> CTA 0 writes [0..4),[8..12)
        //   and CTA 1 writes [4..8),[12..16) -> admitted.
        // - Legal contiguous panels: tile [4], global [16], Loop(0)*4 + X*8 -> admitted.
        // - Loop-mapped view accessed outside its loop -> rejected.
        let make_loop_out = |global: u64, x_step: u64, l_step: u64| TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "mixed_grid_loop_out",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [2, 1, 1],
                32,
                vec![TensorView::row_major(0, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, true)],
                vec![
                    ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                    ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Gmem, role: 0 },
                    ScheduleOp::LoopEnd { role: 0 },
                ],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![ViewTileMap {
                view_id: 0,
                global_shape: vec![global],
                mappings: vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: x_step },
                    TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: l_step },
                ],
            }],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        assert_eq!(
            validate_tiled_program(&make_loop_out(12, 4, 4)),
            Err(TiledProgramError::OverlappingOutputTiles {
                view: 0,
                grid_axis: GridAxis::X,
            })
        );
        assert_eq!(
            validate_tiled_program(&make_loop_out(14, 4, 6)),
            Err(TiledProgramError::OverlappingOutputTiles {
                view: 0,
                grid_axis: GridAxis::X,
            })
        );
        validate_tiled_program(&make_loop_out(16, 4, 8)).expect("legal interleaved grid*4 + loop*8");
        validate_tiled_program(&make_loop_out(16, 8, 4)).expect("legal contiguous loop*4 + grid*8");

        let mut outside_loop = make_loop_out(16, 4, 8);
        outside_loop.schedule.ops.push(ScheduleOp::GenericStore {
            dst: 0,
            space: MemorySpace::Gmem,
            role: 0,
        });
        assert!(matches!(
            validate_tiled_program(&outside_loop),
            Err(TiledProgramError::InvalidTileDimMap { view: 0, .. })
        ));

        // Aliased GMEM validation:
        // 1. grid.x=2 elementwise donating input [4] (global [8], NO X term) to output mapped X*4
        //    must be rejected so CTA 0 cannot overwrite CTA 1's input.
        // 2. Legal in-place grid.x=2 elementwise where both share X*4 passes.
        // 3. Aliasing a live input into a zeroed ReduceAdd output is rejected.
        let make_aliased = |input_mapped_x: bool, reduce_add: bool| {
            let mut out_v = TensorView::row_major(1, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, true);
            out_v.aliased_input = Some(0);
            let mut att = BTreeMap::new();
            if reduce_add {
                att.insert(0, TileOpAttachment::Drain(DrainMode::ReduceAdd));
            }
            TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "aliased_ew",
                    KernelFamily::Reduction,
                    LaunchVariant::Main,
                    [2, 1, 1],
                    32,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, false),
                        out_v,
                    ],
                    vec![ScheduleOp::elementwise(vec![0], 1, 0)],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap {
                        view_id: 0,
                        global_shape: vec![8],
                        mappings: if input_mapped_x {
                            vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 }]
                        } else {
                            vec![]
                        },
                    },
                    ViewTileMap {
                        view_id: 1,
                        global_shape: vec![8],
                        mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 4 }],
                    },
                ],
                op_attachments: att,
                physical_layout: None,
            }
        };
        assert!(matches!(
            validate_tiled_program(&make_aliased(false, false)),
            Err(TiledProgramError::InvalidAlias { output: 1, input: 0, .. })
        ));
        assert!(matches!(
            validate_tiled_program(&make_aliased(true, true)),
            Err(TiledProgramError::InvalidAlias { output: 1, input: 0, .. })
        ));
        validate_tiled_program(&make_aliased(true, false)).expect("disjoint in-place alias valid");

        // Multi-CTA split-K ReduceAdd output C read by Elementwise(inputs=[C]) -> disjoint D[split]
        // within the same launch must be rejected (cross-CTA partial-reduction read hazard).
        let mut sk_read = build_tiled_gemm_program(
            "splitk_read_hazard",
            (8, 8, 16),
            (4, 4, 8),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::Identity,
            2,
        )
        .expect("split-K base valid");
        let d_id = sk_read.schedule.views.len() as BufferId;
        sk_read.schedule.views.push(TensorView::row_major(
            d_id,
            ScalarDType::F32,
            vec![4, 4, 1],
            &["m", "n", "s"],
            MemorySpace::Gmem,
            true,
        ));
        sk_read.tile_maps.push(ViewTileMap {
            view_id: d_id,
            global_shape: vec![8, 8, 2],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: 4 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 4 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
            ],
        });
        sk_read.schedule.ops.push(ScheduleOp::elementwise(vec![2], d_id, 0));
        assert!(matches!(
            validate_tiled_program(&sk_read),
            Err(TiledProgramError::OverlappingOutputTiles { view: 2, grid_axis: GridAxis::Z })
        ));

        // Positive single-tile overhang (`0 < gd < td`, `max_origin == 0`) is valid and marks
        // `views_needing_tail_bounds`; zero global extent and multi-CTA `max_origin >= gd` fail.
        let single_overhang = build_tiled_gemm_program(
            "single_tile_overhang",
            (3, 4, 4),
            (4, 4, 4),
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            GridRemap::Identity,
            1,
        )
        .expect("single-tile positive overhang valid");
        let rep_oh = validate_tiled_program(&single_overhang).expect("validate single overhang");
        assert!(rep_oh.views_needing_tail_bounds.contains(&0));
        assert!(rep_oh.views_needing_tail_bounds.contains(&2));
        assert!(!rep_oh.views_needing_tail_bounds.contains(&1));

        let mut bad_zero_gdim = single_overhang.clone();
        bad_zero_gdim.tile_maps[0].global_shape[0] = 0;
        assert!(matches!(
            validate_tiled_program(&bad_zero_gdim),
            Err(TiledProgramError::InvalidGlobalShape { view: 0, .. })
        ));

        let mut bad_oob_origin = single_overhang;
        bad_oob_origin.schedule.grid[0] = 2;
        assert!(matches!(
            validate_tiled_program(&bad_oob_origin),
            Err(TiledProgramError::OutOfBoundsTileOrigin { view: 0, axis: 0, max_origin: 4, global_dim: 3 })
        ));

        // Staged overhanging backing GMEM must be caught through AsyncCopy/Elementwise for BOTH
        // ChunkDecay (`g_g` shortened 8 -> 7) and RmsNorm/RmsNormBwd (width shortened 8 -> 7).
        let mut bad_rec_g = build_tiled_chunk_recurrence_fwd_program(
            "bad_staged_g_tail",
            (8, 4, 4),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            0.5,
            true,
        )
        .expect("base recurrence valid");
        let g_tm = bad_rec_g
            .tile_maps
            .iter_mut()
            .find(|tm| tm.global_shape.len() == 1)
            .expect("g_g tile map");
        g_tm.global_shape[0] = 7;
        assert!(matches!(
            validate_tiled_program(&bad_rec_g),
            Err(TiledProgramError::InvalidAttachment { .. })
        ));

        let mut bad_rn_col = build_tiled_row_norm_program(
            "bad_staged_rn_col_tail", (7, 8), 4, ScalarDType::F32,
            MemorySpace::Smem, 32, 1e-5, true, true, true,
        ).expect("base rmsnorm valid");
        bad_rn_col.tile_maps[0].global_shape[1] = 7;
        assert!(matches!(
            validate_tiled_program(&bad_rn_col),
            Err(TiledProgramError::InvalidAttachment { .. })
        ));

        let mut bad_rnb_col = build_tiled_row_norm_bwd_program(
            "bad_staged_rnb_col_tail",
            (7, 8),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            true,
        )
        .expect("base rmsnorm bwd valid");
        bad_rnb_col.tile_maps[1].global_shape[1] = 7;
        assert!(matches!(
            validate_tiled_program(&bad_rnb_col),
            Err(TiledProgramError::InvalidAttachment { .. })
        ));

        // Positive scratch-reuse witness: valid 8-wide RMSNorm using `x_s`, followed AFTER the
        // reduction by reusing `x_s` to stage a 7-wide overhanging GMEM tensor MUST pass because
        // future writes do not flow backwards to earlier reductions.
        let mut reuse_ok = build_tiled_row_norm_program(
            "ok_scratch_reuse_after_rms",
            (4, 8),
            4,
            ScalarDType::F32,
            MemorySpace::Smem,
            32,
            1e-5,
            false,
            false,
            false,
        )
        .expect("base 4x8 rmsnorm valid");
        let tail_in_id = reuse_ok.schedule.views.len() as BufferId;
        reuse_ok.schedule.views.push(TensorView::row_major(
            tail_in_id,
            ScalarDType::F32,
            vec![4, 8],
            &["r", "c"],
            MemorySpace::Gmem,
            false,
        ));
        reuse_ok.tile_maps.push(ViewTileMap {
            view_id: tail_in_id,
            global_shape: vec![4, 7],
            mappings: vec![],
        });
        // View 2 is `x_s` in `build_tiled_row_norm_program(has_weight=false, has_residual=false, emit_inv=false)`.
        reuse_ok.schedule.ops.push(ScheduleOp::AsyncCopy {
            src: tail_in_id,
            dst: 2,
            ring: None,
            slot: 0,
            bytes: 4 * 8 * 4,
            role: 0,
            multicast_mask: 0,
        });
        validate_tiled_program(&reuse_ok).expect("future scratch reuse must not poison earlier RmsNorm");

        // Negative mapped-short-GMEM-intermediate witness: copying full 4x8 GMEM data into a
        // mapped short [4, 7] GMEM intermediate, then staging into `x_s` for RmsNorm MUST preserve
        // the intermediate GMEM view's own identity and reject its short tail on reload.
        let mut short_mid_att = BTreeMap::new();
        short_mid_att.insert(
            2,
            TileOpAttachment::Reduce(ReduceKind::RmsNorm {
                weight_view: None,
                inv_view: None,
                eps_bits: 1e-5f32.to_bits(),
            }),
        );
        let bad_mapped_mid = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "bad_mapped_short_gmem_mid",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [1, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, true),
                    TensorView::row_major(2, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Smem, false),
                    TensorView::row_major(3, ScalarDType::F32, vec![4, 8], &["r", "c"], MemorySpace::Gmem, true),
                ],
                vec![
                    ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 4 * 8 * 4, role: 0, multicast_mask: 0 },
                    ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 4 * 8 * 4, role: 0, multicast_mask: 0 },
                    ScheduleOp::Reduce { src: 2, dst: 3, axis: 1, role: 0 },
                ],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap { view_id: 0, global_shape: vec![4, 8], mappings: vec![] },
                ViewTileMap { view_id: 1, global_shape: vec![4, 7], mappings: vec![] },
                ViewTileMap { view_id: 3, global_shape: vec![4, 8], mappings: vec![] },
            ],
            op_attachments: short_mid_att,
            physical_layout: None,
        };
        assert!(matches!(
            validate_tiled_program(&bad_mapped_mid),
            Err(TiledProgramError::InvalidAttachment { op_idx: 2, .. })
        ));

        // Exact loop trip count witness: full load of `x_s` BEFORE loop, then `RmsNorm(x_s)`
        // followed by overwriting `x_s` with a 7-wide tail inside `Loop(trips)`:
        // `Loop(1)` has NO backedge -> MUST pass; `Loop(2)` feeds iteration 0's tail back to
        // iteration 1's `RmsNorm` -> MUST fail!
        let make_loop_reuse = |trips: u64| {
            let mut p = reuse_ok.clone();
            let tail_copy = p.schedule.ops.pop().unwrap();
            let drain_y = p.schedule.ops.pop().unwrap();
            let rms_op = p.schedule.ops.pop().unwrap();
            // ops[0] is still full `AsyncCopy(0 -> 2)` outside the loop.
            p.schedule.ops.push(ScheduleOp::LoopStart { trip_count_hint: trips, role: 0 });
            let new_rms_idx = p.schedule.ops.len();
            p.schedule.ops.push(rms_op);
            p.schedule.ops.push(drain_y);
            p.schedule.ops.push(tail_copy);
            p.schedule.ops.push(ScheduleOp::LoopEnd { role: 0 });
            let rms_att = p.op_attachments.remove(&1).unwrap();
            p.op_attachments.insert(new_rms_idx, rms_att);
            p
        };
        validate_tiled_program(&make_loop_reuse(1)).expect("Loop(1) has no backedge -> must pass");
        assert!(matches!(
            validate_tiled_program(&make_loop_reuse(2)),
            Err(TiledProgramError::InvalidAttachment { .. })
        ));

        // Legal 2-slot ring provenance witness (with full BarrierArrive/BarrierWait protocol):
        // stage BOTH slots into view 2 before consuming slot 0 (slot 0 = full 8-wide for RmsNorm,
        // slot 1 = short 7-wide for Elementwise). Verified through verify_schedule +
        // validate_schedule_op_contracts_with_attachments + validate_tiled_program_with_access_plan.
        let make_ring_prov = |rms_on_slot1: bool| {
            let mut att = BTreeMap::new();
            let same_tile = |id, space, output| {
                TensorView::row_major(id, ScalarDType::F32, vec![4, 8], &["r", "c"], space, output)
            };
            let views = vec![
                same_tile(0, MemorySpace::Gmem, false),
                same_tile(1, MemorySpace::Gmem, false),
                same_tile(2, MemorySpace::Smem, false),
                same_tile(3, MemorySpace::Gmem, true),
                same_tile(4, MemorySpace::Gmem, true),
            ];
            let ring = crate::ir::RingSpec {
                id: 0, space: MemorySpace::Smem, stages: 2, bytes_per_stage: views[2].bytes(),
                full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 0,
            };
            let mut ops: Vec<_> = [ring.full_barrier, ring.empty_barrier].into_iter()
                .map(|barrier| ScheduleOp::BarrierInit { barrier, role: 0 }).collect();
            for slot in 0..ring.stages {
                ops.extend([
                    ScheduleOp::RingAcquire { ring: ring.id, slot, phase: 0, for_producer: true, role: 0 },
                    ScheduleOp::BarrierArrive {
                        barrier: ring.full_barrier, role: 0, scope: Scope::Cta, slot,
                        tx_bytes: ring.bytes_per_stage, masked_drain: false,
                    },
                    ScheduleOp::AsyncCopy {
                        src: slot, dst: 2, ring: Some(ring.id), slot,
                        bytes: ring.bytes_per_stage, role: 0, multicast_mask: 0,
                    },
                    ScheduleOp::RingRelease { ring: ring.id, slot, for_producer: true, role: 0 },
                ]);
            }
            for slot in 0..ring.stages {
                ops.extend([
                    ScheduleOp::BarrierWait { barrier: ring.full_barrier, role: 0, scope: Scope::Cta, slot, phase: 0 },
                    ScheduleOp::RingAcquire { ring: ring.id, slot, phase: 0, for_producer: false, role: 0 },
                ]);
                let dst = 3 + slot;
                if slot == u32::from(rms_on_slot1) {
                    att.insert(ops.len(), TileOpAttachment::Reduce(ReduceKind::RmsNorm {
                        weight_view: None, inv_view: None, eps_bits: 1e-5f32.to_bits(),
                    }));
                    ops.push(ScheduleOp::Reduce { src: 2, dst, axis: 1, role: 0 });
                } else {
                    ops.push(ScheduleOp::elementwise(vec![2], dst, 0));
                }
                ops.push(ScheduleOp::RingRelease { ring: ring.id, slot, for_producer: false, role: 0 });
            }
            let mut ring_sched = KernelSchedule::uniform_single_role(
                "ring_slot_provenance", KernelFamily::Reduction, LaunchVariant::Main,
                [1, 1, 1], 32, views, ops,
            );
            ring_sched.barriers = vec![
                BarrierSpec { id: ring.full_barrier, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: ring.empty_barrier, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            ring_sched.rings.push(ring);
            TiledProgram {
                schedule: ring_sched,
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![4, 8], mappings: vec![] },
                    ViewTileMap { view_id: 1, global_shape: vec![4, 7], mappings: vec![] },
                    ViewTileMap { view_id: 3, global_shape: vec![4, 8], mappings: vec![] },
                    ViewTileMap { view_id: 4, global_shape: vec![4, 8], mappings: vec![] },
                ],
                op_attachments: att,
                physical_layout: None,
            }
        };
        let caps_test = crate::ir::TargetCapabilities::from_target_spec(
            &rime_facts::catalog::target_for_sm(rime_facts::TargetSm::Sm103a).expect("sm103a spec"),
        );
        let ring_ok = make_ring_prov(false);
        crate::verify::verify_schedule(&ring_ok.schedule, caps_test).expect("legal ring passes verify_schedule");
        let ap_ok = crate::ir::validate_schedule_op_contracts_with_attachments(
            &ring_ok.schedule,
            &ring_ok.op_attachments,
        )
        .expect("legal ring passes op contracts");
        validate_tiled_program_with_access_plan(&ring_ok, Some(&ap_ok))
            .expect("slot 0 full 8-wide RmsNorm must pass despite slot 1 short tail");
        let ring_bad = make_ring_prov(true);
        crate::verify::verify_schedule(&ring_bad.schedule, caps_test).expect("bad-slot ring is protocol-legal");
        let ap_bad = crate::ir::validate_schedule_op_contracts_with_attachments(
            &ring_bad.schedule,
            &ring_bad.op_attachments,
        )
        .expect("bad-slot ring passes op contracts");
        assert!(matches!(
            validate_tiled_program_with_access_plan(&ring_bad, Some(&ap_bad)),
            Err(TiledProgramError::InvalidAttachment { .. })
        ));

        // Legal ring ScanStep witness: short 7-wide Base(view 2) followed by a full 8-wide ring
        // ScanStep on ring-bound view 2, then RingRelease restoring short Base(view 2) -> RmsNorm
        // on view 2 MUST still detect the short Base(view 2) and fail!
        let mut scan_ring_prog = make_ring_prov(false);
        scan_ring_prog.op_attachments.clear();
        let mut sr_ops = vec![
            ScheduleOp::BarrierInit { barrier: 0, role: 0 },
            ScheduleOp::BarrierInit { barrier: 1, role: 0 },
            ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 4 * 8 * 4, role: 0, multicast_mask: 0 },
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 4 * 8 * 4, masked_drain: false },
            ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: Some(0), slot: 0, bytes: 4 * 8 * 4, role: 0, multicast_mask: 0 },
            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
            ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
            ScheduleOp::ScanStep { state: 2, input: 0, output: 3, role: 0 },
            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
        ];
        let sr_rms_idx = sr_ops.len();
        sr_ops.push(ScheduleOp::Reduce { src: 2, dst: 4, axis: 1, role: 0 });
        scan_ring_prog.schedule.ops = sr_ops;
        scan_ring_prog.op_attachments.insert(
            sr_rms_idx,
            TileOpAttachment::Reduce(ReduceKind::RmsNorm {
                weight_view: None,
                inv_view: None,
                eps_bits: 1e-5f32.to_bits(),
            }),
        );
        crate::verify::verify_schedule(&scan_ring_prog.schedule, caps_test).expect("ring scan schedule legal");
        let ap_sr = crate::ir::validate_schedule_op_contracts_with_attachments(
            &scan_ring_prog.schedule,
            &scan_ring_prog.op_attachments,
        )
        .expect("ring scan passes op contracts");
        assert!(matches!(
            validate_tiled_program_with_access_plan(&scan_ring_prog, Some(&ap_sr)),
            Err(TiledProgramError::InvalidAttachment { op_idx, .. }) if op_idx == sr_rms_idx
        ));

        // Normalized mixed Loop/LoopReverse bounds + ownership + alias witnesses, plus
        // irregular 3D MoE GroupedGemm and composed Recurrence fwd (H_0 + H_chunks) -> bwd.
        let make_mixed_loop_prog = |grid_step: u64, out_rev_step: u64, global_dim: u64, alias_in: bool| {
            let mut out_v = TensorView::row_major(1, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, true);
            if alias_in {
                out_v.aliased_input = Some(0);
            }
            let in_maps = vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: grid_step },
                TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 4 },
            ];
            let mut out_maps = vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: grid_step },
                TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 8 },
            ];
            if out_rev_step > 0 {
                out_maps.push(TileDimMap { axis: 0, source: TileIndexSource::LoopReverse(0), step: out_rev_step });
            }
            TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "mixed_fwd_rev_norm",
                    KernelFamily::Reduction,
                    LaunchVariant::Main,
                    [2, 1, 1],
                    32,
                    vec![
                        TensorView::row_major(0, ScalarDType::F32, vec![4], &["n"], MemorySpace::Gmem, false),
                        out_v,
                    ],
                    vec![
                        ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                        ScheduleOp::elementwise(vec![0], 1, 0),
                        ScheduleOp::LoopEnd { role: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![
                    ViewTileMap { view_id: 0, global_shape: vec![global_dim], mappings: in_maps },
                    ViewTileMap { view_id: 1, global_shape: vec![global_dim], mappings: out_maps },
                ],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            }
        };
        // Non-colliding unequal steps (8 fwd + 4 rev, 2 trips -> origins 4, 8; CTA1 -> 12, 16):
        // - Fresh output (`alias_in=false`) leaves leading `[0..4)` unwritten -> MUST fail `IncompleteOutputCoverage`.
        // - Aliased output (`alias_in=true`) with matching input map keeps `[0..4)` defined and
        //   passes with exact `max_origin = 16` (no false tail overhang on global_dim=20).
        assert!(matches!(
            validate_tiled_program(&make_mixed_loop_prog(8, 4, 20, false)),
            Err(TiledProgramError::IncompleteOutputCoverage { view: 1, axis: 0, .. })
        ));
        let mut mixed_aliased_ok = make_mixed_loop_prog(8, 4, 20, true);
        mixed_aliased_ok.tile_maps[0].mappings = mixed_aliased_ok.tile_maps[1].mappings.clone();
        let mixed_ok = validate_tiled_program(&mixed_aliased_ok)
            .expect("non-colliding aliased mixed 8/4 loop steps must pass");
        assert!(!mixed_ok.views_needing_tail_bounds.contains(&1));

        // Fresh-output full-coverage rejection witnesses:
        // 1. Two 128-row stores at stride 256 into a fresh 384-row output leave rows 128..255 undefined.
        // 2. Single-CTA 128-row store into a fresh 384-row output leaves rows 128..383 undefined.
        // 3. Coupled diagonal `Grid(X)*8` on both axes of fresh `[16, 16]` leaves off-diagonals undefined.
        // 4. Multi-axis sibling loops covering `[0,16)x[0,8)` and `[0,8)x[0,16)` leave `[8,16)x[8,16)` undefined.
        // 5. Masked-only write to a fresh output is rejected by BOTH `ir.rs` and `tile_graph.rs`.
        {
            let make_rn = |name: &str, rows: u64| {
                build_tiled_row_norm_program(
                    name, (rows, 64), 128, ScalarDType::Bf16, MemorySpace::Smem, 128, 1e-5, false, false, false,
                )
            };
            let mut gap_prog = make_rn("fresh_output_gap_256_in_384", 384).expect("valid 3x128 row norm");
            // Drop grid from 3 -> 2 and widen Y store stride to 256 (writes [0..128) and [256..384)).
            gap_prog.schedule.grid = [2, 1, 1];
            gap_prog.tile_maps[0].mappings[0].step = 256;
            gap_prog.tile_maps[1].mappings[0].step = 256;
            assert!(matches!(
                validate_tiled_program(&gap_prog),
                Err(TiledProgramError::IncompleteOutputCoverage { view: 1, axis: 0, .. })
            ));
            // 1-CTA partial store (writes only [0..128) of 384 rows).
            let mut single_cta_partial = gap_prog.clone();
            single_cta_partial.schedule.grid = [1, 1, 1];
            single_cta_partial.tile_maps[0].mappings.clear();
            single_cta_partial.tile_maps[1].mappings.clear();
            assert!(matches!(
                validate_tiled_program(&single_cta_partial),
                Err(TiledProgramError::IncompleteOutputCoverage { view: 1, axis: 0, .. })
            ));
            // Valid ragged 192 rows in two 128-row tiles at stride 128 MUST pass.
            let ragged_ok = make_rn("fresh_output_ragged_192_in_128s", 192)
                .expect("192 rows in 128-row tiles covers [0..192)");
            assert!(
                validate_tiled_program(&ragged_ok)
                    .expect("ragged full coverage validates")
                    .views_needing_tail_bounds
                    .contains(&1)
            );
            // Coupled diagonal source on fresh `[16, 16]`.
            let diag_prog = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "coupled_diag_output",
                    KernelFamily::Reduction,
                    LaunchVariant::Main,
                    [2, 1, 1],
                    32,
                    vec![TensorView::row_major(0, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true)],
                    vec![ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Gmem, role: 0 }],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![ViewTileMap {
                    view_id: 0,
                    global_shape: vec![16, 16],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 8 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: 8 },
                    ],
                }],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            assert!(matches!(
                validate_tiled_program(&diag_prog),
                Err(TiledProgramError::IncompleteOutputCoverage { view: 0, axis: 1, .. })
            ));
            // 2D quadrant hole: sibling loops `(2,1)` and `(1,2)` leave `[8,16)x[8,16)` unwritten.
            let hole_2d = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "quadrant_hole_2d",
                    KernelFamily::Reduction,
                    LaunchVariant::Main,
                    [1, 1, 1],
                    32,
                    vec![TensorView::row_major(0, ScalarDType::F32, vec![8, 8], &["r", "c"], MemorySpace::Gmem, true)],
                    vec![
                        ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                        ScheduleOp::LoopStart { trip_count_hint: 1, role: 0 },
                        ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Gmem, role: 0 },
                        ScheduleOp::LoopEnd { role: 0 },
                        ScheduleOp::LoopEnd { role: 0 },
                        ScheduleOp::LoopStart { trip_count_hint: 1, role: 0 },
                        ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                        ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Gmem, role: 0 },
                        ScheduleOp::LoopEnd { role: 0 },
                        ScheduleOp::LoopEnd { role: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: vec![ViewTileMap {
                    view_id: 0,
                    global_shape: vec![16, 16],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 8 },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(1), step: 8 },
                    ],
                }],
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            assert!(matches!(
                validate_tiled_program(&hole_2d),
                Err(TiledProgramError::IncompleteOutputCoverage { view: 0, .. })
            ));
            // Masked-only write to a fresh output fails BOTH `ir.rs` and `tile_graph.rs`.
            let masked_only = TiledProgram {
                schedule: KernelSchedule::uniform_single_role(
                    "masked_only_fresh_output",
                    KernelFamily::Reduction,
                    LaunchVariant::Main,
                    [1, 1, 1],
                    32,
                    vec![TensorView::row_major(0, ScalarDType::F32, vec![8], &["n"], MemorySpace::Gmem, true)],
                    vec![
                        ScheduleOp::MaskedStart { role: 0 },
                        ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Gmem, role: 0 },
                        ScheduleOp::MaskedEnd { role: 0 },
                    ],
                ),
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: BTreeMap::new(),
                physical_layout: None,
            };
            assert_eq!(
                crate::ir::validate_schedule_op_contracts(&masked_only.schedule),
                Err(crate::ir::ScheduleContractError::UnwrittenOutput { view: 0 })
            );
            assert!(matches!(
                validate_tiled_program(&masked_only),
                Err(TiledProgramError::IncompleteOutputCoverage { view: 0, .. })
            ));
        }
        // Colliding grid step 4 with net loop step 4 (CTA0 writes 4,8; CTA1 writes 8,12) fails.
        assert!(matches!(
            validate_tiled_program(&make_mixed_loop_prog(4, 4, 20, false)),
            Err(TiledProgramError::OverlappingOutputTiles { view: 1, grid_axis: GridAxis::X })
        ));
        // Constant-offset mismatch on aliased input/output (`Loop*4` vs `Loop*8+LoopRev*4` -> const_off 0 vs 4) fails.
        assert!(matches!(
            validate_tiled_program(&make_mixed_loop_prog(8, 4, 20, true)),
            Err(TiledProgramError::InvalidAlias { output: 1, input: 0, .. })
        ));
        // Sibling-loop varying-const_off collision: adding a sibling `Loop(0, T=1)` storing view 1
        // makes CTA1 T=1 write `[8,12)` colliding with CTA0 T=2 i=1 `[8,12)` -> MUST reject;
        // widening Grid(X) step to 12 (`global=24`) cleanly separates `[0,12)` vs `[12,24)`!
        let push_sib_t1 = |p: &mut TiledProgram, out: BufferId| {
            p.schedule.ops.extend([
                ScheduleOp::LoopStart { trip_count_hint: 1, role: 0 },
                ScheduleOp::elementwise(vec![0], out, 0),
                ScheduleOp::LoopEnd { role: 0 },
            ]);
        };
        let mut sibling_collide = make_mixed_loop_prog(8, 4, 20, false);
        push_sib_t1(&mut sibling_collide, 1);
        assert!(matches!(
            validate_tiled_program(&sibling_collide),
            Err(TiledProgramError::OverlappingOutputTiles { view: 1, grid_axis: GridAxis::X })
        ));
        let mut sibling_disjoint = make_mixed_loop_prog(12, 4, 24, false);
        push_sib_t1(&mut sibling_disjoint, 1);
        validate_tiled_program(&sibling_disjoint)
            .expect("sibling T=1+T=2 loops with grid_step=12 must partition [0,12) and [12,24)");
        // Sibling-loop alias mismatch: view 0 accessed in T=1 + T=2, aliased output 1 written only
        // in T=2 -> different normalized tuple sets MUST fail `InvalidAlias`.
        let mut sibling_alias_bad = make_mixed_loop_prog(12, 4, 24, true);
        sibling_alias_bad.tile_maps[0] = ViewTileMap {
            view_id: 0,
            global_shape: vec![24],
            mappings: sibling_alias_bad.tile_maps[1].mappings.clone(),
        };
        sibling_alias_bad.schedule.views.push(TensorView::row_major(
            2, ScalarDType::F32, vec![4], &["n"], MemorySpace::Smem, false,
        ));
        push_sib_t1(&mut sibling_alias_bad, 2);
        assert!(matches!(
            validate_tiled_program(&sibling_alias_bad),
            Err(TiledProgramError::InvalidAlias { output: 1, input: 0, .. })
        ));

        let gmm_reg = build_tiled_grouped_gemm_program(
            "grouped_gemm_valid",
            (3, 32, 32, 32),
            (16, 16, 16),
            ScalarDType::Bf16,
            MemorySpace::Smem,
            64,
            GridRemap::SwizzleGroup { group_x: 2 },
            true,
        )
        .expect("GroupedGemm regular valid");
        assert_eq!(gmm_reg.schedule.grid, [2, 2, 3]);
        for tb in [false, true] {
            let gmm_irr = build_tiled_grouped_gemm_program(
                "grouped_gemm_irregular",
                (3, 13, 13, 19),
                (16, 16, 16),
                ScalarDType::Bf16,
                MemorySpace::Smem,
                64,
                GridRemap::Identity,
                tb,
            )
            .expect("irregular 3D GroupedGemm must build with expert-local bounds");
            let rep = validate_tiled_program(&gmm_irr).expect("irregular 3D GroupedGemm validates");
            assert_eq!(gmm_irr.schedule.grid, [1, 1, 3]);
            assert!(rep.views_needing_tail_bounds.contains(&0));
            assert!(rep.views_needing_tail_bounds.contains(&1));
            assert!(rep.views_needing_tail_bounds.contains(&2));
        }

        let rec_fwd_tape = build_tiled_chunk_recurrence_fwd_with_options(
            "rec_fwd_with_h0_and_tape",
            (8, 4, 4),
            4,
            ScalarDType::Bf16,
            MemorySpace::Smem,
            32,
            0.5,
            true,
            true,
            true,
        )
        .expect("composed ChunkRecurrence fwd with H_0 and H_chunks tape valid");
        assert_eq!(rec_fwd_tape.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem && v.is_output).count(), 3);
        let rec_bwd = build_tiled_chunk_recurrence_bwd_program(
            "rec_bwd_valid",
            (8, 4, 4),
            4,
            ScalarDType::Bf16,
            MemorySpace::Smem,
            32,
            0.5,
            true,
        )
        .expect("ChunkRecurrenceBwd valid");
        assert_eq!(rec_bwd.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem && v.is_output).count(), 4);

        // Coupled translated axis where `tile >= global` on axis 1 (`tile=[1,2]`, `global=[2,2]`,
        // `Loop(0)` step 1 on both axes -> origins `(0,0),(1,1)` leave `(1,0)` unwritten) MUST fail.
        let coupled_full_tile = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "coupled_translated_full_axis",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [1, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![1, 2], &["r", "c"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![1, 2], &["r", "c"], MemorySpace::Gmem, true),
                ],
                vec![
                    ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                    ScheduleOp::elementwise(vec![0], 1, 0),
                    ScheduleOp::LoopEnd { role: 0 },
                ],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![2, 2],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 1 },
                    ],
                },
                ViewTileMap {
                    view_id: 1,
                    global_shape: vec![2, 2],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: 1 },
                    ],
                },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        assert!(matches!(
            validate_tiled_program(&coupled_full_tile),
            Err(TiledProgramError::IncompleteOutputCoverage { view: 1, axis: 1, .. })
        ));

        // Correlated `Grid(X)` + `GridDiv(X, 2)` on ONE axis (`tile=[1]`, `global=[8]`, `grid X=4`,
        // steps 1 and 4 -> writes only `{0, 1, 6, 7}`, leaving `{2..=5}` unwritten) MUST fail
        // coverage in both the single-write and sibling-write paths.
        let correlated_grid_div = |sibling: bool| TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                if sibling { "correlated_grid_div_sibling" } else { "correlated_grid_div_single" },
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [4, 1, 1],
                32,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![1], &["r"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![1], &["r"], MemorySpace::Gmem, true),
                ],
                if sibling {
                    vec![
                        ScheduleOp::LoopStart { trip_count_hint: 1, role: 0 },
                        ScheduleOp::elementwise(vec![0], 1, 0),
                        ScheduleOp::LoopEnd { role: 0 },
                        ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                        ScheduleOp::elementwise(vec![0], 1, 0),
                        ScheduleOp::LoopEnd { role: 0 },
                    ]
                } else {
                    vec![ScheduleOp::elementwise(vec![0], 1, 0)]
                },
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap {
                    view_id: 0,
                    global_shape: vec![if sibling { 16 } else { 8 }],
                    mappings: vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: if sibling { 2 } else { 1 } },
                        TileDimMap { axis: 0, source: TileIndexSource::GridDiv { axis: GridAxis::X, div: 2 }, step: if sibling { 8 } else { 4 } },
                    ],
                },
                ViewTileMap {
                    view_id: 1,
                    global_shape: vec![if sibling { 16 } else { 8 }],
                    mappings: if sibling {
                        vec![
                            TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 2 },
                            TileDimMap { axis: 0, source: TileIndexSource::GridDiv { axis: GridAxis::X, div: 2 }, step: 8 },
                            TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: 1 },
                        ]
                    } else {
                        vec![
                            TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 1 },
                            TileDimMap { axis: 0, source: TileIndexSource::GridDiv { axis: GridAxis::X, div: 2 }, step: 4 },
                        ]
                    },
                },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        assert!(matches!(
            validate_tiled_program(&correlated_grid_div(false)),
            Err(TiledProgramError::IncompleteOutputCoverage { view: 1, axis: 0, .. })
        ));
        assert!(matches!(
            validate_tiled_program(&correlated_grid_div(true)),
            Err(TiledProgramError::IncompleteOutputCoverage { view: 1, axis: 0, .. })
        ));
    }

    #[test]
    fn zero_masked_rows_contract_and_bhsd_doc0_sanitization() {
        let mk_zmr = |data_shape: Vec<u64>, mask_dtype: ScalarDType, mask_shape: Vec<u64>| {
            let ddims = vec!["d"; data_shape.len()];
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, data_shape.clone(), &ddims, MemorySpace::Gmem, false),
                TensorView::row_major(1, mask_dtype, mask_shape.clone(), &["r"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, data_shape.clone(), &ddims, MemorySpace::Smem, false),
                TensorView::row_major(3, mask_dtype, mask_shape, &["r"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::Bf16, data_shape, &ddims, MemorySpace::Gmem, true),
            ];
            let ops = vec![
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: None, slot: 0, bytes: views[0].bytes(), role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: None, slot: 0, bytes: views[1].bytes(), role: 0, multicast_mask: 0 },
                ScheduleOp::elementwise(vec![2, 3], 2, 0),
                ScheduleOp::AsyncCopy { src: 2, dst: 4, ring: None, slot: 0, bytes: views[2].bytes(), role: 0, multicast_mask: 0 },
            ];
            let mut prog = TiledProgram::single_tile(KernelSchedule::uniform_single_role(
                "zmr_contract", KernelFamily::Attention, LaunchVariant::Main, [1; 3], 32, views, ops,
            ));
            prog.op_attachments.insert(2, TileOpAttachment::ZeroMaskedRows);
            prog
        };
        validate_tiled_program(&mk_zmr(vec![8, 16], ScalarDType::I32, vec![8]))
            .expect("valid I32[R] ZeroMaskedRows passes validation");
        assert!(matches!(
            validate_tiled_program(&mk_zmr(vec![8, 16], ScalarDType::F32, vec![8])),
            Err(TiledProgramError::InvalidAttachment { op_idx: 2, .. })
        ));
        assert!(matches!(
            validate_tiled_program(&mk_zmr(vec![8, 16], ScalarDType::I32, vec![4])),
            Err(TiledProgramError::InvalidAttachment { op_idx: 2, .. })
        ));
        let mut wrong_op = mk_zmr(vec![8, 16], ScalarDType::I32, vec![8]);
        wrong_op.op_attachments.remove(&2);
        wrong_op.op_attachments.insert(0, TileOpAttachment::ZeroMaskedRows);
        assert!(matches!(
            validate_tiled_program(&wrong_op),
            Err(TiledProgramError::InvalidAttachment { op_idx: 0, .. })
        ));

        let cfg = FlashAttentionConfig {
            batch: 1, num_q_heads: 2, num_kv_heads: 2, seq_q: 128, seq_kv: 256, head_dim: 64,
            tile_q: 128, tile_kv: 64, io_dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16,
            scale_bits: 0.125f32.to_bits(), softcap_bits: 0, causal: false,
            window_left: None, window_right: None, bias: None, mask: None,
            sinks: SinksKind::None, has_segment_ids: true, has_q_start: false, lse_log2: false,
        };
        let fwd = build_tiled_bhsd_flash_attention_fwd("bhsd_seg_fwd", cfg, MemorySpace::Vmem, 1, GridRemap::Identity).unwrap();
        let bwd = build_tiled_bhsd_flash_attention_bwd("bhsd_seg_bwd", cfg, MemorySpace::Vmem, 1, GridRemap::Identity).unwrap();
        // Verify dataflow invariant independently of attachment counts: every staged Q/dO/K/V view
        // copied from GMEM is sanitized by `ZeroMaskedRows` with its exact matching mask (`q_seg_s`
        // for Q/dO, `kv_seg_s` for K/V) after every reload and before every `Product` that reads it.
        let verify_bhsd_dataflow = |prog: &TiledProgram, q_inputs: &[u32], kv_inputs: &[u32], q_seg_g: u32, kv_seg_g: u32, tag: &str| {
            let mut staged_of_gmem: BTreeMap<u32, u32> = BTreeMap::new();
            for op in &prog.schedule.ops {
                if let ScheduleOp::AsyncCopy { src, dst, .. } = *op
                    && prog.schedule.views.iter().any(|v| v.id == src && v.space == MemorySpace::Gmem && !v.is_output)
                {
                    staged_of_gmem.insert(src, dst);
                }
            }
            let q_seg_s = staged_of_gmem[&q_seg_g];
            let kv_seg_s = staged_of_gmem[&kv_seg_g];
            let mut expected_mask: BTreeMap<u32, u32> = BTreeMap::new();
            for &g in q_inputs {
                expected_mask.insert(staged_of_gmem[&g], q_seg_s);
            }
            for &g in kv_inputs {
                expected_mask.insert(staged_of_gmem[&g], kv_seg_s);
            }
            let mut clean: BTreeSet<u32> = BTreeSet::new();
            let mut checked: BTreeSet<u32> = BTreeSet::new();
            for (idx, op) in prog.schedule.ops.iter().enumerate() {
                match op {
                    ScheduleOp::AsyncCopy { dst, .. } => {
                        clean.remove(dst);
                    }
                    ScheduleOp::Elementwise { inputs, output, .. }
                        if prog.op_attachments.get(&idx) == Some(&TileOpAttachment::ZeroMaskedRows) =>
                    {
                        if let Some(&want_mask) = expected_mask.get(output)
                            && inputs[0] == *output
                            && inputs[1] == want_mask
                        {
                            clean.insert(*output);
                        }
                    }
                    ScheduleOp::Product { lhs, rhs, .. } => {
                        for v in [*lhs, *rhs] {
                            if expected_mask.contains_key(&v) {
                                assert!(clean.contains(&v), "{tag}: Product op {idx} consumes unsanitized view {v}");
                                checked.insert(v);
                            }
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(checked, expected_mask.keys().copied().collect(), "{tag}: all staged Q/dO/K/V must feed Products cleanly");
        };
        verify_bhsd_dataflow(&fwd, &[0], &[1, 2], 3, 4, "bhsd_seg_fwd");
        verify_bhsd_dataflow(&bwd, &[0, 3], &[1, 2], 5, 6, "bhsd_seg_bwd");

        let no_seg_cfg = FlashAttentionConfig { has_segment_ids: false, ..cfg };
        let fwd_plain = build_tiled_bhsd_flash_attention_fwd("bhsd_plain_fwd", no_seg_cfg, MemorySpace::Vmem, 1, GridRemap::Identity).unwrap();
        assert!(!fwd_plain.op_attachments.values().any(|a| *a == TileOpAttachment::ZeroMaskedRows));
    }

    #[test]
    fn persistent_work_partition_balances_final_wave_and_isolates_split_scratch() {
        let cands = persistent_work_candidates(1, 352, 64, 74, 4);
        assert!(cands.contains(&WorkPartitionMode::DataParallel));
        assert!(cands.contains(&WorkPartitionMode::BalancedTail {
            full_wave_tiles: 296,
            tail_tiles: 56,
            split_workers: 74,
        }));
        assert!(cands.contains(&WorkPartitionMode::BalancedTail {
            full_wave_tiles: 222,
            tail_tiles: 130,
            split_workers: 74,
        }));

        let dp = WorkDomain::new(1, 352, 64, 74, WorkPartitionMode::DataParallel).unwrap();
        assert_eq!(dp.longest_worker_steps(), 5 * 64);
        assert_eq!(dp.partial_slots(), 0);

        let bt = WorkDomain::new(
            1,
            352,
            64,
            74,
            WorkPartitionMode::BalancedTail {
                full_wave_tiles: 296,
                tail_tiles: 56,
                split_workers: 74,
            },
        )
        .unwrap();
        assert_eq!(bt.longest_worker_steps(), 4 * 64 + 49);
        assert_eq!(bt.partial_slots(), 56 + 74 - 1);

        let skinny = persistent_work_candidates(1, 16, 96, 74, 8);
        assert!(skinny.contains(&WorkPartitionMode::EqualSplitK { splits: 4 }));
        let sk = WorkDomain::new(1, 16, 96, 74, WorkPartitionMode::EqualSplitK { splits: 4 }).unwrap();
        assert_eq!(sk.partial_slots(), 64);
        assert_eq!(sk.longest_worker_steps(), 24);

        // Uncapped EqualSplitK: high-SM / deep-K skinny shapes are bounded purely by hardware
        // workers and k_steps/min_k, never by a static cap of 16.
        let deep_skinny = persistent_work_candidates(1, 2, 128, 128, 2);
        assert!(deep_skinny.contains(&WorkPartitionMode::EqualSplitK { splits: 32 }));
        assert!(deep_skinny.contains(&WorkPartitionMode::EqualSplitK { splits: 64 }));

        let uneven = WorkDomain::new(3, 17, 39, 7, WorkPartitionMode::EqualSplitK { splits: 5 }).unwrap();
        for domain in [dp, bt, sk, uneven] {
            for active in [0, 1, 15, 73, 74, 75, 300, domain.tiles()] {
                use crate::dynamic_work::{DynamicWorkHeader, WorkLaunch, WorkSource};
                let mut header = DynamicWorkHeader::new();
                header.stage_tiles_capacity = 2;
                let replay = domain.replay(WorkLaunch::tiles(WorkSource::Stage(1)), &header, &[], &[0, active], &[]).unwrap();
                let mut coverage = BTreeMap::new();
                let mut slots = BTreeSet::new();
                let mut longest = 0;
                for worker in 0..replay.workers() {
                    let mut count = 0u64;
                    for item in (0..).map_while(|wave| replay.item(worker, wave)) {
                        assert!(item.k_count > 0);
                        count += u64::from(item.k_count);
                        if let Some(address) = item.partial_slot {
                            assert!(address < replay.partial_slots() && slots.insert(address));
                        }
                        coverage.entry((item.group, item.logical_tile)).or_insert_with(Vec::new).push(item);
                    }
                    longest = longest.max(count);
                }
                assert_eq!(longest, replay.longest_worker_steps());
                assert_eq!(coverage.len(), replay.tiles() as usize);
                for items in coverage.values_mut() {
                    items.sort_by_key(|s| s.k_start);
                    let sources: Vec<_> = items.iter().filter_map(|item| item.partial_slot).collect();
                    let consumed: Vec<_> = items.iter().filter_map(|item| item.reduction_slots()).flatten().collect();
                    assert_eq!(sources, consumed);
                    let mut cursor = 0;
                    for (i, item) in items.iter().enumerate() {
                        assert_eq!(item.k_start, cursor);
                        assert_eq!(item.contributor_slot, i as u32);
                        assert_eq!(item.total_contributors as usize, items.len());
                        assert_eq!(item.owns_epilogue(), i + 1 == items.len());
                        assert_eq!(item.partial_slot.is_some(), items.len() > 1);
                        cursor += item.k_count;
                    }
                    assert_eq!(cursor, replay.steps());
                }
            }
        }
    }

    #[test]
    fn pullback_waits_for_secondary_tensor_reads_and_writes() {
        use crate::ir::{ScheduleContractError, validate_schedule_op_contracts_with_attachments_and_layout};
        use MemorySpace::{Smem, Tmem};
        use ScalarDType::{Bf16, F32};
        let verify = |pending_gradient, wait_first, probability_base| {
            let tile = |id, dtype, space| TensorView::row_major(id, dtype, vec![128, 128], &["m", "n"], space, false);
            let views = vec![
                tile(0, Bf16, Smem), tile(1, F32, Smem),
                TensorView::row_major(2, F32, vec![128], &["m"], Smem, false),
                tile(3, Bf16, Tmem), tile(4, F32, Tmem), tile(5, F32, Tmem),
                tile(6, F32, Tmem), tile(7, Bf16, Tmem), tile(8, Bf16, Tmem),
            ];
            let slice = |physical_base, logical_columns| TmemSlicePlacement {
                alloc_id: 0, physical_base, logical_columns, layout: TmemColumnLayout::Contiguous,
            };
            let mut ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 512, cta_group: 1, role: 0 },
            ];
            for dst in 0..3 {
                ops.push(ScheduleOp::GenericStore { dst, space: Smem, role: 0 });
            }
            let mut atts = BTreeMap::new();
            for (src, dst, base, cols) in [(0, 3, 0, 64), (1, 4, 128, 128), (1, 5, 256, 128)] {
                if pending_gradient && dst == 5 {
                    continue;
                }
                atts.insert(ops.len(), TileOpAttachment::TmemSliceSpec {
                    src: None, dst: Some(slice(base, cols)), product_flags: None,
                });
                ops.push(ScheduleOp::AsyncCopy {
                    src, dst, ring: None, slot: 0, bytes: views[dst as usize].bytes(), role: 0, multicast_mask: 0,
                });
            }
            let (acc, base) = if pending_gradient { (5, 256) } else { (6, 384) };
            atts.insert(ops.len(), TileOpAttachment::TmemSliceSpec {
                src: Some(slice(0, 64)), dst: Some(slice(base, 128)), product_flags: Some((false, false, false, true)),
            });
            ops.push(ScheduleOp::Product { lhs: 3, rhs: 0, acc, m: 128, n: 128, k: 128, cta_group: 1, role: 0 });
            atts.insert(ops.len(), TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 });
            ops.push(ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
            let wait = ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 };
            if wait_first {
                ops.push(wait.clone());
            }
            atts.insert(ops.len(), TileOpAttachment::Reduce(ReduceKind::SoftmaxPullback {
                probability: ProbabilityInput::Recompute {
                    scores: None, gradient: 5, stats: LogNormalizer { value: 2, residual: None },
                    save: Some(ProbabilityStore { view: 7, tmem: Some(slice(probability_base, 64)), peer: None, turn: FragmentTurn::Fixed(0) }),
                },
                output: PullbackOutput::gradient(2), dst_tmem_slice: Some(TmemSlicePlacement {
                    layout: TmemColumnLayout::GappedHalfK { half_cols: 32, stride: 64 }, ..slice(128, 64)
                }),
            }));
            ops.push(ScheduleOp::Reduce { src: 4, dst: 8, axis: 0, role: 0 });
            if !wait_first {
                ops.push(wait);
            }
            ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: 512, cta_group: 1, role: 0 });
            let mut schedule = KernelSchedule::uniform_single_role(
                "pullback_completion", KernelFamily::Gemm, LaunchVariant::Backward, [1; 3], 128, views, ops,
            );
            schedule.barriers.push(BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
            validate_schedule_op_contracts_with_attachments_and_layout(&schedule, &atts, None, None)
        };
        for (pending_gradient, probability_base) in [(true, 64), (false, 0)] {
            verify(pending_gradient, true, probability_base).unwrap();
            assert!(matches!(verify(pending_gradient, false, probability_base),
                Err(ScheduleContractError::TmemLifetimeError { .. })));
        }
        // Disjoint storage is available even before the TS reader retires.
        verify(false, false, 64).unwrap();
        assert!(matches!(verify(true, true, 288), Err(ScheduleContractError::TmemLifetimeError { .. })));
    }

    #[test]
    fn physical_layout_sub_wg_retirement_loop_end_tmem_and_reuse_wait_validation() {
        use crate::ir::{RingSpec, validate_schedule_op_contracts_with_attachments_and_layout};
        use crate::physical_layout::{
            PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember,
            TmemColumnLayout, TmemSlicePlacement,
        };
        let check_phys = |p: &TiledProgram| {
            validate_schedule_op_contracts_with_attachments_and_layout(
                &p.schedule,
                &p.op_attachments,
                p.physical_layout.as_ref(),
                None,
            )
        };

        // 1. SubWg WGMMA retirement: WG0 reading its own reg_acc must NOT retire WG1's deferred
        //    WGMMA on an overlapping SMEM slab.
        let mk_swg_prog = |include_wg1_drain: bool| {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Reg, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![64, 64], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let mut ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::GenericStore { dst: 1, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::Product { lhs: 0, rhs: 1, acc: 2, m: 64, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::Product { lhs: 0, rhs: 1, acc: 2, m: 64, n: 64, k: 64, cta_group: 1, role: 0 },
                ScheduleOp::AsyncCopy { src: 2, dst: 4, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
            ];
            let mut atts = BTreeMap::from([
                (3, TileOpAttachment::SubWg {
                    wg: 0,
                    inner: Some(Box::new(TileOpAttachment::ProductAccum {
                        transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true,
                    })),
                }),
                (4, TileOpAttachment::SubWg {
                    wg: 1,
                    inner: Some(Box::new(TileOpAttachment::ProductAccum {
                        transpose_lhs: false, transpose_rhs: false, accumulate_after_first: false, defer_wait: true,
                    })),
                }),
                (5, TileOpAttachment::SubWg { wg: 0, inner: None }),
            ]);
            if include_wg1_drain {
                let d_idx = ops.len();
                ops.push(ScheduleOp::AsyncCopy { src: 2, dst: 4, ring: None, slot: 0, bytes: 16384, role: 0, multicast_mask: 0 });
                atts.insert(d_idx, TileOpAttachment::SubWg { wg: 1, inner: None });
            }
            ops.push(ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
            ops.push(ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
            // Cross-role overwrite of overlapping view 3 (aliases view 0) tests whether WG1's MMA retired!
            ops.push(ScheduleOp::GenericStore { dst: 3, space: MemorySpace::Smem, role: 1 });
            let mut sched = KernelSchedule::uniform_single_role(
                "swg_retire", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 288, views, ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 256, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Producer, threads: 32, reg_target: None },
            ];
            sched.barriers = vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }];
            let layout = PhysicalSmemLayout {
                slabs: vec![SmemOverlaySlab {
                    name: "s0".into(),
                    align_bytes: 128,
                    members: vec![
                        SmemSlabMember { region: SmemRegion::View(0), byte_offset: 0, extent: 8192 },
                        SmemSlabMember { region: SmemRegion::View(3), byte_offset: 0, extent: 8192 },
                    ],
                }],
                compact_tail_packing: false,
            };
            TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: atts,
                physical_layout: Some(layout),
            }
        };
        let swg_bad = mk_swg_prog(false);
        assert!(
            check_phys(&swg_bad).is_err(),
            "WG0 drain must NOT retire WG1's uncommitted deferred WGMMA"
        );
        let swg_good = mk_swg_prog(true);
        check_phys(&swg_good)
            .expect("once both WG0 and WG1 drain their reg_acc, overlapping slab write succeeds");

        // 2. Blackwell LoopEnd TMEM retention: after SMEM ring empty_barrier handoff, LoopEnd
        //    must retain uncommitted TMEM MMA so post-loop TcgenCommit succeeds AND omitting
        //    TcgenCommit is still caught as a TMEM race.
        let mk_loop_tmem = |with_post_commit: bool| {
            let views = vec![
                TensorView::row_major(0, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::Bf16, vec![128, 64], &["m", "k"], MemorySpace::Smem, false),
                TensorView::row_major(3, ScalarDType::Bf16, vec![64, 64], &["k", "n"], MemorySpace::Smem, false),
                TensorView::row_major(4, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Tmem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 64], &["m", "n"], MemorySpace::Gmem, true),
            ];
            let mut ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::BarrierInit { barrier: 2, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, for_producer: true, phase: 0, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 2, ring: Some(0), slot: 0, bytes: 16384, role: 0, multicast_mask: 0 },
                ScheduleOp::AsyncCopy { src: 1, dst: 3, ring: Some(0), slot: 0, bytes: 8192, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 24576, masked_drain: false },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, for_producer: false, phase: 0, role: 1 },
                ScheduleOp::Product { lhs: 2, rhs: 3, acc: 4, m: 128, n: 64, k: 64, cta_group: 1, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
                ScheduleOp::LoopEnd { role: 1 },
            ];
            let tmem_sl = TmemSlicePlacement {
                alloc_id: 0, physical_base: 0, logical_columns: 64, layout: TmemColumnLayout::Contiguous,
            };
            let mut atts = BTreeMap::from([
                (12, TileOpAttachment::TmemSliceSpec {
                    src: None, dst: Some(tmem_sl), product_flags: Some((false, false, true, true)),
                }),
            ]);
            if with_post_commit {
                let c_idx = ops.len();
                ops.push(ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
                ops.push(ScheduleOp::BarrierWait { barrier: 2, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
                atts.insert(c_idx, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 });
            }
            let d_idx = ops.len();
            ops.push(ScheduleOp::AsyncCopy { src: 4, dst: 5, ring: None, slot: 0, bytes: 32768, role: 0, multicast_mask: 0 });
            ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: 64, cta_group: 1, role: 0 });
            atts.insert(d_idx, TileOpAttachment::TmemSliceSpec { src: Some(tmem_sl), dst: None, product_flags: None });
            let mut sched = KernelSchedule::uniform_single_role(
                "loop_end_tmem_ret", KernelFamily::Gemm, LaunchVariant::Main, [1, 1, 1], 160, views, ops,
            );
            sched.roles = vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: None },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: None },
            ];
            sched.barriers = vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
                BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            ];
            sched.rings = vec![RingSpec {
                id: 0, stages: 1, bytes_per_stage: 24576, space: MemorySpace::Smem,
                full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 1,
            }];
            TiledProgram {
                schedule: sched,
                grid_remap: GridRemap::Identity,
                tile_maps: Vec::new(),
                op_attachments: atts,
                physical_layout: None,
            }
        };
        let lt_good = mk_loop_tmem(true);
        check_phys(&lt_good)
            .expect("post-LoopEnd TcgenCommit after empty_barrier ring handoff must be accepted");
        let lt_bad = mk_loop_tmem(false);
        assert!(
            check_phys(&lt_bad).is_err(),
            "omitting post-LoopEnd TcgenCommit before cross-role TMEM drain must be rejected"
        );

        // 3. LoopReuseWait must reject non-zero slot and out-of-range loop_depth.
        let rw_views = vec![
            TensorView::row_major(0, ScalarDType::F32, vec![32], &["i"], MemorySpace::Smem, false),
            TensorView::row_major(1, ScalarDType::F32, vec![32], &["i"], MemorySpace::Gmem, true),
        ];
        let mut rw_sched = KernelSchedule::uniform_single_role(
            "bad_reuse_wait", KernelFamily::Reduction, LaunchVariant::Main, [1, 1, 1], 32, rw_views,
            vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 },
                ScheduleOp::GenericStore { dst: 0, space: MemorySpace::Smem, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 0, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 128, role: 0, multicast_mask: 0 },
            ],
        );
        rw_sched.barriers = vec![BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false }];
        let bad_slot = TiledProgram {
            schedule: rw_sched.clone(),
            grid_remap: GridRemap::Identity,
            tile_maps: Vec::new(),
            op_attachments: BTreeMap::from([(4, TileOpAttachment::LoopReuseWait { loop_depth: 0, before_view: 0 })]),
            physical_layout: None,
        };
        assert!(validate_tiled_program(&bad_slot).is_err(), "LoopReuseWait with slot != 0 must be rejected");
        if let ScheduleOp::BarrierArrive { slot, .. } = &mut rw_sched.ops[3] { *slot = 0; }
        if let ScheduleOp::BarrierWait { slot, .. } = &mut rw_sched.ops[4] { *slot = 0; }
        let bad_depth = TiledProgram {
            schedule: rw_sched,
            grid_remap: GridRemap::Identity,
            tile_maps: Vec::new(),
            op_attachments: BTreeMap::from([(4, TileOpAttachment::LoopReuseWait { loop_depth: 1, before_view: 0 })]),
            physical_layout: None,
        };
        assert!(validate_tiled_program(&bad_depth).is_err(), "LoopReuseWait with loop_depth >= enclosing must be rejected");
    }
}
