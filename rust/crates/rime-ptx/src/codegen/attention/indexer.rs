//! Lightning indexer scores on GPU (`rime.indexer_scores`): `scale * sum_{h=0..H-1} relu(query[:, :, h] @ keys^T)`
//! `[B, S, chunk]` in FP32 from 16-bit (`bf16`/`f16`) queries `[B, S, H, D]` and dense `[B, T, D]` or paged
//! `(pool [P, page_size, D], table [B, max_pages])` keys, `#![forbid(unsafe_code)]`.
//!
//! Keeps all head agreements in FP32 accumulators (never materializing `[B, S, H, chunk]` in HBM), ranks all
//! hardware-feasible K-resident and 2-stage streaming layouts across native Blackwell `tcgen05.mma.cta_group::1`
//! (3-way overlapped 96-thread `cp.async.cg` producer || 1-warp MMA || 128-thread double-buffered TMEM consumer),
//! Hopper warp-specialized `wgmma.mma_async` SS (`setmaxnreg`, 128-thread producer WG || 1–2 consumer WGs), and
//! universal `mma.sync.aligned.m16n8k16` (including head-packed `S == 1` decode), falls back to exact zero-padded
//! `u16` staging for arbitrary unaligned `D >= 1`, propagates NaNs through `max.NaN.f32` ReLU while masking invalid
//! keys to exact `0.0`, and fast-skips key blocks past `live[b]`.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use std::num::NonZeroU32;

use rime_cute::SmemStorage;
use rime_facts::TargetSm;
use rime_facts::work::{Chain, PricedTarget, launch_seconds};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule,
    derive_expected_head_tma_spec, dtype_bit,
};
use crate::codegen::attention::decode::{PlannedAttentionKernel, legalize_attention_request};
use crate::codegen::attention::plan::{AttentionLaunchPlan, AttentionPlanError, CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cost;
use crate::codegen::cute;
use crate::codegen::cute::schedule::builder::{KernelAbiBuilder, buf_spec_slice};
use crate::codegen::gemm::derive_gemm_swizzle;
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxKernel, PtxRegDecl, PtxType, SwizzleMode,
    align_up, checked_align_up, emit_tcgen05_local_row_map, hopper_setmaxnreg_budgets,
};
use crate::codegen::legalize::{IsaRequest, ProductPath, NvidiaTargetFacts};
use crate::codegen::ratchet::Emitter;
use crate::codegen::tma::{
    BufferDType, TileRows, TmaCopy, emit_tma_swizzle, emit_tma_tile_atoms_offset, tma_atom_bytes,
};

/// Paged key pool geometry for [`IndexerScoresSpec`].
///
/// Entry `e` owns the run of `per` cache slots ending at `owning = e * per + (per - 1)`,
/// stored at `pool[table[batch, owning / size], (owning % size) / per]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexerPages {
    pub num_pages: u32,
    /// Entries stored per page (`pool.shape[1]`), at least `ceil(size / per)`.
    pub page_size: u32,
    pub max_pages: u32,
    /// Slots per entry (`>= 1`).
    pub per: u32,
    /// Slots per page (`>= 1`).
    pub size: u32,
    pub table_kind: IndexerIntKind,
}

/// Signedness of optional 32-bit integer control operands (`live`, `offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexerIntKind {
    S32,
    U32,
}

impl IndexerIntKind {
    const fn dtype_bit(self) -> u16 {
        match self {
            Self::S32 => dtype_bit(BufferDType::S32),
            Self::U32 => dtype_bit(BufferDType::U32),
        }
    }

    const fn widen_to_s64(self) -> Alu {
        match self {
            Self::S32 => Alu::CvtS64S32,
            Self::U32 => Alu::CvtU64U32,
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::S32 => "s",
            Self::U32 => "u",
        }
    }
}

/// Optional key-origin offset operand: `[1]` broadcast across rows or `[B]` per-row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexerOffset {
    pub kind: IndexerIntKind,
    pub per_row: bool,
}

impl IndexerOffset {
    pub const fn broadcast(kind: IndexerIntKind) -> Self {
        Self { kind, per_row: false }
    }

    pub const fn per_row(kind: IndexerIntKind) -> Self {
        Self { kind, per_row: true }
    }
}

/// Complete specification of a `rime.indexer_scores` kernel launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexerScoresSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub rows: u32,
    pub queries: u32,
    pub heads: u32,
    pub width: u32,
    pub total_keys: u32,
    pub chunk: u32,
    pub paged: Option<IndexerPages>,
    pub live: Option<IndexerIntKind>,
    pub offset: Option<IndexerOffset>,
    pub uses_pdl: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GridAxisX {
    /// `[k_tiles, q_tiles, rows]` (`k_tiles <= X`, `q_tiles <= YZ`, `rows <= YZ`).
    Keys,
    /// `[q_tiles, k_tiles, rows]` (`q_tiles <= X`, `k_tiles <= YZ`, `rows <= YZ`).
    Queries,
    /// `[rows, q_tiles, k_tiles]` (`rows <= X`, `q_tiles <= YZ`, `k_tiles <= YZ`).
    Batch,
}

/// Tensor-core / MMA backend selected by hardware cost ranking for `rime.indexer_scores`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexerBackend {
    MmaSync,
    HopperWgmma,
    BlackwellTcgen05,
}

/// Ranked layout choice carried from Stage 4 planning into emission so compilation validates
/// and emits directly without repeating candidate search or CM02 cost scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexerSelectedLayout {
    pub backend: IndexerBackend,
    pub block_m: u32,
    pub block_k: u32,
    pub k_chunk: u32,
    pub k_resident: bool,
}

impl IndexerBackend {
    const fn isa_family(self) -> ProductPath {
        match self {
            Self::MmaSync => ProductPath::MmaSync(false),
            Self::HopperWgmma => ProductPath::Wgmma,
            Self::BlackwellTcgen05 => ProductPath::Tcgen05,
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::MmaSync => "ms",
            Self::HopperWgmma => "wg",
            Self::BlackwellTcgen05 => "tc5",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct IndexerLayout {
    backend: IndexerBackend,
    pack_heads: bool,
    block_m: u32,
    block_k: u32,
    d_pad: u32,
    k_chunk: u32,
    k_resident: bool,
    swizzle: SwizzleMode,
    atom_bytes: u32,
    h_step: u32,
    head_iters: u32,
    n_warps: u32,
    threads: u32,
    m_tiles: u32,
    n_tiles: u32,
    tmem_columns: u32,
    s_slots: u32,
    q_stages: u32,
    stride_bytes: u32,
    k_stage_bytes: u32,
    q_stage_bytes: u32,
    k_full_off: u32,
    q_full_off: u32,
    q_empty_off: u32,
    s_full_off: u32,
    s_empty_off: u32,
    tmem_slot_off: u32,
    k_off: u32,
    q_off: u32,
    valid_off: u32,
    meta0_off: u32,
    meta1_off: u32,
    smem_bytes: u32,
    grid_axis_x: GridAxisX,
    grid: [u32; 3],
}

fn select_grid(rows: u32, q_tiles: u32, k_tiles: u32) -> Result<(GridAxisX, [u32; 3]), AttentionPlanError> {
    if k_tiles <= CUDA_MAX_GRID_X && q_tiles <= CUDA_MAX_GRID_YZ && rows <= CUDA_MAX_GRID_YZ {
        Ok((GridAxisX::Keys, [k_tiles, q_tiles, rows]))
    } else if q_tiles <= CUDA_MAX_GRID_X && k_tiles <= CUDA_MAX_GRID_YZ && rows <= CUDA_MAX_GRID_YZ {
        Ok((GridAxisX::Queries, [q_tiles, k_tiles, rows]))
    } else if rows <= CUDA_MAX_GRID_X && q_tiles <= CUDA_MAX_GRID_YZ && k_tiles <= CUDA_MAX_GRID_YZ {
        Ok((GridAxisX::Batch, [rows, q_tiles, k_tiles]))
    } else {
        Err(AttentionPlanError::InvalidDimensions)
    }
}

/// Columns in one tcgen05.ld packet. The consumer overlaps the next packet
/// with summation of the previous one, so the two register banks are disjoint.
const SCORE_PACKET: u32 = 16;
const SCORE_BUFFER_WORDS: u32 = 2 * SCORE_PACKET;

fn indexer_registers(lay: IndexerLayout, facts: &NvidiaTargetFacts) -> (u32, u32) {
    use rime_facts::catalog::SETMAXNREG;
    // One quantum for global pointers above the control baseline. Each live
    // score column also needs a partial sum for the entire head walk.
    let control = SETMAXNREG.lowest + SETMAXNREG.step;
    let working = control + i64::from(SCORE_BUFFER_WORDS);
    let ceiling = SETMAXNREG.below(facts.thread_registers.into());
    let consumer = ceiling.min(SETMAXNREG.below(working + i64::from(lay.block_k)));
    // Two resident blocks, each with one producer and one consumer warpgroup.
    let pool = i64::from(facts.block_registers / lay.threads);
    let producer = SETMAXNREG.below(working.min(pool - consumer)).max(SETMAXNREG.lowest);
    (producer as u32, consumer as u32)
}

impl IndexerScoresSpec {impl IndexerScoresSpec {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        target_sm: TargetSm,
        dtype: MmaDType,
        (rows, queries, heads, width): (u32, u32, u32, u32),
        (total_keys, chunk): (u32, u32),
        paged: Option<IndexerPages>,
        (live, offset, uses_pdl): (Option<IndexerIntKind>, Option<IndexerOffset>, bool),
    ) -> Self {
        Self { target_sm, dtype, rows, queries, heads, width, total_keys, chunk, paged, live, offset, uses_pdl }
    }

    const fn m_ladder(self, backend: IndexerBackend, pack_heads: bool) -> &'static [u32] {
        match backend {
            IndexerBackend::MmaSync => {
                if pack_heads || self.queries <= 16 {
                    &[16]
                } else if self.queries <= 32 {
                    &[32, 16]
                } else {
                    &[64, 32, 16]
                }
            }
            IndexerBackend::HopperWgmma | IndexerBackend::BlackwellTcgen05 => {
                if pack_heads {
                    &[]
                } else if self.queries > 64 {
                    &[128, 64]
                } else {
                    &[64]
                }
            }
        }
    }

    fn try_layout_candidate(
        self,
        backend: IndexerBackend,
        (pack_heads, h_step, head_iters): (bool, u32, u32),
        (block_m, block_k, k_chunk, k_resident, d_pad): (u32, u32, u32, bool, u32),
    ) -> Result<IndexerLayout, AttentionPlanError> {
        if !matches!(block_k, 64 | 128)
            || k_chunk == 0
            || !k_chunk.is_multiple_of(16)
            || !self.m_ladder(backend, pack_heads).contains(&block_m)
        {
            return Err(AttentionPlanError::TileUnsupportedOnFamily);
        }
        let q_tiles = if pack_heads { 1 } else { self.queries.div_ceil(block_m) };
        let k_tiles = self.chunk.div_ceil(block_k);
        let (grid_axis_x, grid) = select_grid(self.rows, q_tiles, k_tiles)?;
        let k_stages = if k_resident { 1u32 } else { 2u32 };
        let q_stages = if !k_resident || head_iters > 1 { 2u32 } else { 1u32 };

        let base = IndexerLayout {
            backend, pack_heads, block_m, block_k, d_pad, k_chunk, k_resident,
            swizzle: SwizzleMode::None, atom_bytes: 0, h_step, head_iters,
            n_warps: 1, threads: 0, m_tiles: 0, n_tiles: 0, tmem_columns: 0, s_slots: 1, q_stages,
            stride_bytes: 0, k_stage_bytes: 0, q_stage_bytes: 0,
            k_full_off: 0, q_full_off: 0, q_empty_off: 0, s_full_off: 0, s_empty_off: 0, tmem_slot_off: 0,
            k_off: 0, q_off: 0, valid_off: 0, meta0_off: 0, meta1_off: 0, smem_bytes: 0,
            grid_axis_x, grid,
        };
        match backend {
            IndexerBackend::MmaSync => {
                let (m_warps, n_warps) = match (block_m, block_k) {
                    (16, 64 | 128) => (1u32, 4u32),
                    (32 | 64, 128) => (2u32, 4u32),
                    (32 | 64, 64) => (2u32, 2u32),
                    _ => return Err(AttentionPlanError::TileUnsupportedOnFamily),
                };
                let threads = m_warps * n_warps * 32;
                let m_tiles = (block_m / m_warps) / 16;
                let n_tiles = (block_k / n_warps) / 8;
                // Odd multiple of 16 bytes (`+8` 16-bit elements = `+16 B`) avoids bank conflicts on `ldmatrix` and `cp.async.cg`.
                let stride_bytes = k_chunk
                    .checked_add(8)
                    .and_then(|e| e.checked_mul(2))
                    .ok_or(AttentionPlanError::SmemBudgetExceeded)?;
                let k_stage_bytes = block_k
                    .checked_mul(stride_bytes)
                    .and_then(|b| checked_align_up(b, 16))
                    .ok_or(AttentionPlanError::SmemBudgetExceeded)?;
                let q_stage_bytes = block_m
                    .checked_mul(stride_bytes)
                    .and_then(|b| checked_align_up(b, 16))
                    .ok_or(AttentionPlanError::SmemBudgetExceeded)?;
                let mut sm = SmemStorage::new(16).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let k_off = sm.tile(k_stages, k_stage_bytes, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let q_off = sm.tile(q_stages, q_stage_bytes, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let valid_off = sm.tile(block_k, 4, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let meta0_off = sm.tile(block_k, 4, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let meta1_off = if self.paged.is_some() {
                    sm.tile(block_k, 4, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?
                } else {
                    meta0_off
                };
                Ok(IndexerLayout {
                    n_warps, threads, m_tiles, n_tiles, stride_bytes, k_stage_bytes, q_stage_bytes,
                    k_off, q_off, valid_off, meta0_off, meta1_off, smem_bytes: sm.bytes(), ..base
                })
            }
            IndexerBackend::HopperWgmma | IndexerBackend::BlackwellTcgen05 => {
                let swizzle = derive_gemm_swizzle(backend.isa_family(), self.dtype, k_chunk);
                let atom_bytes = tma_atom_bytes(self.dtype, swizzle, k_chunk);
                let row_bytes = k_chunk.checked_mul(2).ok_or(AttentionPlanError::SmemBudgetExceeded)?;
                if atom_bytes < 16 || !row_bytes.is_multiple_of(atom_bytes) {
                    return Err(AttentionPlanError::TileUnsupportedOnFamily);
                }
                let threads = match backend {
                    IndexerBackend::HopperWgmma => 128 * (1 + block_m / 64),
                    IndexerBackend::BlackwellTcgen05 => 256,
                    IndexerBackend::MmaSync => unreachable!(),
                };
                let s_slots = if backend == IndexerBackend::BlackwellTcgen05 && head_iters > 1 { 2u32 } else { 1u32 };
                let tmem_columns = if backend == IndexerBackend::BlackwellTcgen05 {
                    (s_slots * block_k).next_power_of_two().max(32)
                } else {
                    0
                };
                // Header `[0 .. hdr_end)`: 8-byte aligned mbarriers, optional 4-byte TMEM base slot, and
                // 16-byte aligned `valid`/`meta0`/`meta1` arrays; tiles start at 1024-byte aligned offsets.
                let k_full_slots = if k_resident { 1 } else { q_stages };
                let k_full_off = 0u32;
                let q_full_off = 8 * k_full_slots;
                let q_empty_off = q_full_off + 8 * q_stages;
                let s_full_off = q_empty_off + 8 * q_stages;
                let s_empty_off = s_full_off + 8 * s_slots;
                let tmem_slot_off = s_empty_off + 8 * s_slots;
                let valid_off = align_up(tmem_slot_off + 4, 16);
                let meta0_off = valid_off + block_k * 4;
                let meta1_off = if self.paged.is_some() { meta0_off + block_k * 4 } else { meta0_off };
                let hdr_bytes = align_up(meta1_off + block_k * 4, 1024);
                let k_stage_bytes = block_k
                    .checked_mul(row_bytes)
                    .and_then(|b| checked_align_up(b, 1024))
                    .ok_or(AttentionPlanError::SmemBudgetExceeded)?;
                let q_stage_bytes = block_m
                    .checked_mul(row_bytes)
                    .and_then(|b| checked_align_up(b, 1024))
                    .ok_or(AttentionPlanError::SmemBudgetExceeded)?;
                let mut sm = SmemStorage::new(1024).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let _ = sm.tile(1, hdr_bytes, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let k_off = sm.tile(k_stages, k_stage_bytes, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                let q_off = sm.tile(q_stages, q_stage_bytes, 1).map_err(|_| AttentionPlanError::SmemBudgetExceeded)?;
                Ok(IndexerLayout {
                    swizzle, atom_bytes, threads, tmem_columns, s_slots, stride_bytes: row_bytes,
                    k_stage_bytes, q_stage_bytes, k_full_off, q_full_off, q_empty_off, s_full_off, s_empty_off,
                    tmem_slot_off, k_off, q_off, valid_off, meta0_off, meta1_off, smem_bytes: sm.bytes(), ..base
                })
            }
        }
    }

    fn validate_dimensions(self) -> Result<(u32, bool, u32, u32), AttentionPlanError> {
        if !matches!(self.dtype, MmaDType::Bf16 | MmaDType::F16) {
            return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
        }
        if self.rows == 0
            || self.queries == 0
            || self.heads == 0
            || self.width == 0
            || self.total_keys == 0
            || self.chunk == 0
        {
            return Err(AttentionPlanError::InvalidDimensions);
        }
        if let Some(p) = self.paged {
            let capacity = u64::from(p.max_pages)
                .saturating_mul(u64::from(p.size))
                .checked_div(u64::from(p.per))
                .unwrap_or(0);
            if p.num_pages == 0
                || p.page_size == 0
                || p.max_pages == 0
                || p.per == 0
                || p.size == 0
                || p.size.div_ceil(p.per) > p.page_size
                || u64::from(self.total_keys) > capacity
            {
                return Err(AttentionPlanError::InvalidDimensions);
            }
        }
        let d_pad_16 = align_up(self.width, 16);
        if d_pad_16 == 0 || d_pad_16 < self.width {
            return Err(AttentionPlanError::InvalidDimensions);
        }
        let pack_heads = self.queries == 1 && self.heads > 1;
        let h_step = if pack_heads { 16u32 } else { 1u32 };
        let head_iters = self.heads.div_ceil(h_step);
        Ok((d_pad_16, pack_heads, h_step, head_iters))
    }

    fn validate_selected_layout(
        self,
        facts: NvidiaTargetFacts,
        sel: IndexerSelectedLayout,
    ) -> Result<IndexerLayout, AttentionPlanError> {
        let (d_pad_16, pack_heads, h_step, head_iters) = self.validate_dimensions()?;
        match sel.backend {
            IndexerBackend::MmaSync => {}
            IndexerBackend::HopperWgmma if facts.family == ProductPath::Wgmma => {}
            IndexerBackend::BlackwellTcgen05 if facts.family == ProductPath::Tcgen05 => {}
            _ => return Err(AttentionPlanError::TileUnsupportedOnFamily),
        }
        let d_pad = if sel.k_resident {
            if sel.k_chunk != d_pad_16 {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
            d_pad_16
        } else {
            let d_pad_64 = align_up(self.width, 64);
            if sel.k_chunk != 64 || d_pad_64 < 128 || d_pad_64 < self.width {
                return Err(AttentionPlanError::TileUnsupportedOnFamily);
            }
            d_pad_64
        };
        let lay = self.try_layout_candidate(
            sel.backend,
            (pack_heads, h_step, head_iters),
            (sel.block_m, sel.block_k, sel.k_chunk, sel.k_resident, d_pad),
        )?;
        if lay.smem_bytes > facts.max_smem_bytes
            || lay.tmem_columns > facts.max_tmem_columns
            || lay.threads > facts.max_threads_per_block
        {
            return Err(AttentionPlanError::SmemBudgetExceeded);
        }
        Ok(lay)
    }

    fn layout(self, facts: NvidiaTargetFacts) -> Result<IndexerLayout, AttentionPlanError> {
        self.layout_with_seconds(facts).map(|(lay, _)| lay)
    }

    fn layout_with_seconds(self, facts: NvidiaTargetFacts) -> Result<(IndexerLayout, Option<f64>), AttentionPlanError> {
        let (d_pad_16, pack_heads, h_step, head_iters) = self.validate_dimensions()?;
        let m_ladder = self.m_ladder(IndexerBackend::MmaSync, pack_heads);
        let d_pad_64 = align_up(self.width, 64);
        // Generate all K-resident and 2-stage 64-col streaming candidates across `MmaSync` and the
        // target's native `wgmma`/`tcgen05` tensor-core backend, filter by hardware SMEM/TMEM/thread
        // limits, and rank feasible layouts by target residency, throughput, and reuse.
        let mut candidates: Vec<(IndexerBackend, u32, u32, u32, bool, u32)> = Vec::new();
        for &bk in &[128u32, 64] {
            for &bm in m_ladder {
                candidates.push((IndexerBackend::MmaSync, bm, bk, d_pad_16, true, d_pad_16));
            }
        }
        if d_pad_64 >= 128 && d_pad_64 >= self.width {
            for &bk in &[128u32, 64] {
                for &bm in m_ladder {
                    candidates.push((IndexerBackend::MmaSync, bm, bk, 64, false, d_pad_64));
                }
            }
        }
        let native_backend = match facts.family {
            ProductPath::Tcgen05 if !pack_heads => Some(IndexerBackend::BlackwellTcgen05),
            ProductPath::Wgmma if !pack_heads => Some(IndexerBackend::HopperWgmma),
            _ => None,
        };
        if let Some(nb) = native_backend {
            let native_m = self.m_ladder(nb, pack_heads);
            for &bk in &[128u32, 64] {
                for &bm in native_m {
                    candidates.push((nb, bm, bk, d_pad_16, true, d_pad_16));
                }
            }
            if d_pad_64 >= 128 && d_pad_64 >= self.width {
                for &bk in &[128u32, 64] {
                    for &bm in native_m {
                        candidates.push((nb, bm, bk, 64, false, d_pad_64));
                    }
                }
            }
        }
        let mut feasible: Vec<IndexerLayout> = Vec::new();
        let mut last_err = AttentionPlanError::SmemBudgetExceeded;
        for (backend, bm, bk, kc, kr, dp) in candidates {
            match self.try_layout_candidate(backend, (pack_heads, h_step, head_iters), (bm, bk, kc, kr, dp)) {
                Ok(lay)
                    if lay.smem_bytes <= facts.max_smem_bytes
                        && lay.tmem_columns <= facts.max_tmem_columns
                        && lay.threads <= facts.max_threads_per_block =>
                {
                    feasible.push(lay);
                }
                Ok(_) => last_err = AttentionPlanError::SmemBudgetExceeded,
                Err(e) => last_err = e,
            }
        }
        if feasible.is_empty() {
            return Err(last_err);
        }
        let priced = cost::priced_target(&facts).ok();
        feasible
            .into_iter()
            .map(|lay| {
                let secs = priced
                    .as_deref()
                    .and_then(|p| indexer_layout_seconds(self, lay, &facts, p));
                (lay, secs)
            })
            .min_by(|(a, sa), (b, sb)| {
                sa.unwrap_or(f64::INFINITY)
                    .total_cmp(&sb.unwrap_or(f64::INFINITY))
                    .then_with(|| (b.backend != IndexerBackend::MmaSync).cmp(&(a.backend != IndexerBackend::MmaSync)))
                    .then_with(|| b.k_resident.cmp(&a.k_resident))
                    .then_with(|| b.block_k.cmp(&a.block_k))
                    .then_with(|| b.block_m.cmp(&a.block_m))
                    .then_with(|| a.smem_bytes.cmp(&b.smem_bytes))
            })
            .ok_or(last_err)
    }
}

fn indexer_layout_seconds(
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    facts: &NvidiaTargetFacts,
    priced: &PricedTarget,
) -> Option<f64> {
    let programs_u64 = u64::from(lay.grid[0])
        .saturating_mul(u64::from(lay.grid[1]))
        .saturating_mul(u64::from(lay.grid[2]))
        .max(1);
    let programs = programs_u64.min(i64::MAX as u64) as i64;
    let p = programs as f64;
    let bm = f64::from(lay.block_m);
    let bk = f64::from(lay.block_k);
    let dp = f64::from(lay.d_pad);
    let h_iters = f64::from(lay.head_iters);
    let d_chunks = if lay.k_resident { 1.0 } else { f64::from(lay.d_pad / lay.k_chunk) };
    let elem = 2.0f64;
    let vec8 = spec.width.is_multiple_of(8);

    // Hardware tensor-core throughput scaling relative to target peak (`products_of`):
    // - Blackwell `tcgen05` executes on a 128-lane TMEM datapath (`M=64` pays 2x issue cycles/MAC);
    //   warp-level `mma.sync` reaches ~0.25x of Blackwell `tcgen05` peak and ~0.5x of Hopper `wgmma` peak.
    let mma_scale = match (lay.backend, facts.family) {
        (IndexerBackend::BlackwellTcgen05, _) if lay.block_m < 128 => 2.0,
        (IndexerBackend::MmaSync, ProductPath::Tcgen05) => 4.0,
        (IndexerBackend::MmaSync, ProductPath::Wgmma) => 2.0,
        _ => 1.0,
    };
    let mma_flops = 2.0 * mma_scale * p * h_iters * bm * bk * dp;
    let mut work = cost::products_of(spec.dtype, mma_flops)?;
    let out_rows_cta = if lay.pack_heads { 1.0 } else { bm };
    let pdl_bar = if spec.uses_pdl { 1.0 } else { 0.0 };
    let loop_barriers = match lay.backend {
        IndexerBackend::MmaSync => {
            pdl_bar
                + if lay.k_resident {
                    if lay.head_iters == 1 { 2.0 } else { 2.0 * h_iters + 1.0 }
                } else {
                    1.0 + h_iters * (2.0 * d_chunks) + if lay.head_iters > 1 { h_iters } else { 0.0 }
                }
        }
        IndexerBackend::HopperWgmma | IndexerBackend::BlackwellTcgen05 => {
            pdl_bar + 1.0 + h_iters * d_chunks
        }
    };
    work.operations = 2.0 * p * h_iters * bm * bk + 2.0 * p * out_rows_cta * bk;
    work.control = p * loop_barriers * f64::from(lay.threads);
    if lay.pack_heads {
        work.shuffles = 3.0 * p * f64::from(lay.n_tiles * 2) * f64::from(lay.threads);
    }
    let q_total =
        f64::from(spec.rows) * f64::from(spec.queries) * f64::from(spec.heads) * f64::from(spec.width) * elem;
    let k_total = f64::from(spec.rows) * f64::from(spec.total_keys.min(spec.chunk)) * f64::from(spec.width) * elem;
    let out_total = f64::from(spec.rows) * f64::from(spec.queries) * f64::from(spec.chunk) * 4.0;
    let table_total = if spec.paged.is_some() {
        f64::from(spec.rows) * f64::from(spec.total_keys.min(spec.chunk)) * 4.0
    } else {
        0.0
    };
    work.device_bytes = q_total + k_total + out_total + table_total;

    let q_tiles = f64::from(if lay.pack_heads { 1 } else { spec.queries.div_ceil(lay.block_m) });
    let k_tiles = f64::from(spec.chunk.div_ceil(lay.block_k));
    let k_l2 = k_total * q_tiles * if lay.k_resident { 1.0 } else { h_iters };
    let q_l2 = q_total * k_tiles;
    let meta_l2 = table_total * q_tiles;
    work.l2_bytes = k_l2 + q_l2 + out_total + meta_l2;
    let staged_smem = p * (bk * dp * elem * if lay.k_resident { 1.0 } else { h_iters } + h_iters * bm * dp * elem);
    let mma_smem_reads = match lay.backend {
        IndexerBackend::MmaSync => {
            let n_warps = f64::from(lay.n_warps);
            let m_warps = f64::from((lay.threads / 32) / lay.n_warps);
            let m_tiles = f64::from(lay.m_tiles);
            p * h_iters * (n_warps * bm + m_warps * m_tiles * bk) * dp * elem
        }
        IndexerBackend::HopperWgmma => {
            let consumers = f64::from(lay.block_m / 64);
            p * h_iters * (bm + consumers * bk) * dp * elem
        }
        IndexerBackend::BlackwellTcgen05 => p * h_iters * (bm + bk) * dp * elem,
    };
    work.shared_bytes = staged_smem + mma_smem_reads;
    work.kernels = 1.0;

    let two_stages = const { NonZeroU32::new(2).unwrap() };
    let k_cta_read = (k_l2 / p) / if lay.k_resident { 1.0 } else { h_iters };
    let q_cta_read = (q_l2 / p) / h_iters;
    let (chain_base_products, chain_base_cols, chain_mma_products, chain_mma_cols) = match lay.backend {
        IndexerBackend::MmaSync => {
            let mma_steps = h_iters * (dp / 16.0);
            (0.0, 0.0, mma_steps, mma_steps * 8.0)
        }
        IndexerBackend::HopperWgmma | IndexerBackend::BlackwellTcgen05 => {
            let steps = h_iters * d_chunks;
            (steps, steps * bk, 0.0, 0.0)
        }
    };
    let chain = if !vec8 {
        let (whole_copies, whole_copy_bytes) = if lay.k_resident {
            let stages = if lay.head_iters == 1 { 1.0 } else { 1.0 + h_iters };
            (stages, k_cta_read + h_iters * q_cta_read)
        } else {
            (h_iters * d_chunks, h_iters * (k_cta_read + q_cta_read))
        };
        Chain {
            products: chain_base_products,
            columns: chain_base_cols,
            mma_products: chain_mma_products,
            mma_columns: chain_mma_cols,
            barriers: loop_barriers,
            whole_copies,
            whole_copy_bytes,
            stores: 1.0,
            store_bytes: out_rows_cta * bk * 4.0,
            stages: NonZeroU32::MIN,
            ..Chain::default()
        }
    } else if lay.k_resident {
        if lay.head_iters > 1 {
            Chain {
                products: chain_base_products,
                columns: chain_base_cols,
                mma_products: chain_mma_products,
                mma_columns: chain_mma_cols,
                barriers: loop_barriers,
                whole_copies: 1.0,
                whole_copy_bytes: k_cta_read,
                copies: h_iters,
                copy_bytes: h_iters * q_cta_read,
                stores: 1.0,
                store_bytes: out_rows_cta * bk * 4.0,
                stages: two_stages,
                ..Chain::default()
            }
        } else {
            Chain {
                products: chain_base_products,
                columns: chain_base_cols,
                mma_products: chain_mma_products,
                mma_columns: chain_mma_cols,
                barriers: loop_barriers,
                whole_copies: 1.0,
                whole_copy_bytes: k_cta_read + q_cta_read,
                stores: 1.0,
                store_bytes: out_rows_cta * bk * 4.0,
                stages: NonZeroU32::MIN,
                ..Chain::default()
            }
        }
    } else {
        let steps = h_iters * d_chunks;
        let step_bytes = (k_cta_read + q_cta_read) / d_chunks;
        Chain {
            products: chain_base_products,
            columns: chain_base_cols,
            mma_products: chain_mma_products,
            mma_columns: chain_mma_cols,
            barriers: loop_barriers,
            copies: steps,
            copy_bytes: steps * step_bytes,
            stores: 1.0,
            store_bytes: out_rows_cta * bk * 4.0,
            stages: two_stages,
            ..Chain::default()
        }
    };
    work.chains = vec![chain];

    let resident = indexer_cta_resident(lay, facts);
    let warps = f64::from(lay.threads) / 32.0;
    let sec = launch_seconds(&work, programs, priced, i64::from(resident), warps, None);
    sec.is_finite().then_some(sec)
}

/// Single owner for CTA residency (`1..=resident_blocks`) shared between hardware cost ranking
/// (`indexer_layout_seconds`) and emitted `.minnctapersm` directives across all backends.
fn indexer_cta_resident(lay: IndexerLayout, facts: &NvidiaTargetFacts) -> u32 {
    let cta_regs: u64 = match lay.backend {
        IndexerBackend::MmaSync => {
            let dot_regs = lay.m_tiles * lay.n_tiles * 4;
            let sum_regs = if lay.pack_heads { lay.n_tiles * 2 } else { dot_regs };
            let base_regs = if lay.k_resident && lay.head_iters == 1 {
                16
            } else if lay.m_tiles > 1 {
                30
            } else {
                24
            };
            let live_regs = (base_regs + dot_regs + sum_regs).min(facts.thread_registers);
            u64::from(lay.threads).saturating_mul(u64::from(live_regs))
        }
        IndexerBackend::HopperWgmma => cost::hopper_setmaxnreg_cta_regs(1 + lay.block_m / 64),
        IndexerBackend::BlackwellTcgen05 => {
            let (prod_r, cons_r) = indexer_registers(lay, facts);
            128u64 * (u64::from(prod_r) + u64::from(cons_r))
        }
    };
    let by_regs = u64::from(facts.block_registers)
        .checked_div(cta_regs)
        .map_or(u32::MAX, |v| v.min(u64::from(u32::MAX)) as u32);
    cost::attention_cta_resident(lay.threads, lay.smem_bytes, lay.tmem_columns, facts)
        .min(facts.resident_blocks)
        .min(by_regs)
        .max(1)
}

fn fixed_buffer(mask: u16, dims: &[u32]) -> FormalBufferSpec {
    let cs: Vec<DimConstraint> = dims.iter().map(|&d| DimConstraint::Fixed(d.into())).collect();
    buf_spec_slice(mask, &cs)
}

fn backend_facts(facts: NvidiaTargetFacts, backend: IndexerBackend) -> NvidiaTargetFacts {
    NvidiaTargetFacts { family: backend.isa_family(), ..facts }
}

fn buffer_dtype(dtype: MmaDType) -> BufferDType {
    match dtype {
        MmaDType::Bf16 => BufferDType::Bf16,
        _ => BufferDType::F16,
    }
}

impl IndexerLayout {
    const fn selection(self) -> IndexerSelectedLayout {
        IndexerSelectedLayout {
            backend: self.backend,
            block_m: self.block_m,
            block_k: self.block_k,
            k_chunk: self.k_chunk,
            k_resident: self.k_resident,
        }
    }
}

/// Ranked `rime.indexer_scores` plan together with its chosen layout and hardware cost quote.
pub struct PlannedIndexerSelection {
    pub planned: PlannedAttentionKernel,
    pub selection: IndexerSelectedLayout,
    pub seconds: Option<f64>,
}

/// Plans `spec` on `facts` and returns the legalized launch plan, ranked layout choice, and
/// hardware cost-model runtime quote so Stage 4 carries the winner directly into
/// [`emit_indexer_scores_ptx_for_selection`].
pub fn plan_indexer_scores_with_selection(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedIndexerSelection, AttentionPlanError> {
    let (lay, seconds) = spec.layout_with_seconds(facts)?;
    let planned = plan_indexer_scores_for_layout(spec, facts, lay)?;
    Ok(PlannedIndexerSelection { planned, selection: lay.selection(), seconds })
}

/// Plans `spec` on `facts` without emitting PTX.
pub fn plan_indexer_scores_with_facts(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    plan_indexer_scores_with_selection(spec, facts).map(|res| res.planned)
}

const fn uses_q_tma(spec: IndexerScoresSpec, lay: IndexerLayout) -> bool {
    !matches!(lay.backend, IndexerBackend::MmaSync) && spec.width.is_multiple_of(8)
}

fn plan_indexer_scores_for_layout(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
    lay: IndexerLayout,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let in_mask = dtype_bit(buffer_dtype(spec.dtype));
    let q_tma = uses_q_tma(spec, lay);
    let mut abi = KernelAbiBuilder::new(8);
    let q_spec = fixed_buffer(in_mask, &[spec.rows, spec.queries, spec.heads, spec.width]);
    if q_tma {
        let tma = derive_expected_head_tma_spec(0, lay.block_m, lay.k_chunk, spec.dtype, lay.swizzle)
            .map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
        abi.push_tma_param("tmap_q", FormalParamRole::TmaInput(0), tma);
        abi.arg_specs.push(q_spec);
    } else {
        abi.push_device_arg("p_q", q_spec);
    }
    if let Some(p) = spec.paged {
        abi.push_device_arg("p_k", fixed_buffer(in_mask, &[p.num_pages, p.page_size, spec.width]));
        abi.push_device_arg("p_table", fixed_buffer(p.table_kind.dtype_bit(), &[spec.rows, p.max_pages]));
    } else {
        abi.push_device_arg("p_k", fixed_buffer(in_mask, &[spec.rows, spec.total_keys, spec.width]));
    }
    if let Some(kind) = spec.live {
        abi.push_device_arg("p_live", fixed_buffer(kind.dtype_bit(), &[spec.rows]));
    }
    if let Some(off) = spec.offset {
        abi.push_device_arg("p_offset", fixed_buffer(off.kind.dtype_bit(), &[if off.per_row { spec.rows } else { 1 }]));
    }
    abi.push_ret("p_out", fixed_buffer(dtype_bit(BufferDType::F32), &[spec.rows, spec.queries, spec.chunk]));
    abi.push_scalar_f32("scale", ScalarParamRule::Any);
    let (params, formal_abi) = abi.finish((lay.threads, 1, lay.grid.map(GridDimRule::Fixed), lay.smem_bytes), false, Vec::new());
    let (tile_m, tile_n, tile_k) = match lay.backend {
        IndexerBackend::MmaSync => (16, 8, 16),
        IndexerBackend::HopperWgmma => (64, lay.block_k, 16),
        IndexerBackend::BlackwellTcgen05 => (lay.block_m, lay.block_k, 16),
    };
    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.dtype,
        tile_m,
        tile_n,
        tile_k,
        stages: lay.q_stages,
        smem_bytes: lay.smem_bytes,
        tmem_columns: lay.tmem_columns,
        threads_per_block: lay.threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: q_tma,
        uses_mma: true,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: spec.uses_pdl,
    };
    let eff_facts = backend_facts(facts, lay.backend);
    let isa_plan = legalize_attention_request(legalize_req, eff_facts)?;
    let launch_plan = AttentionLaunchPlan {
        family: lay.backend.isa_family(),
        block_q: lay.block_m,
        block_kv: lay.block_k,
        head_dim: spec.width,
        value_dim: 0,
        gqa_ratio: 1,
        gqa_packed_q: lay.pack_heads,
        gqa_group_tile: if lay.pack_heads { spec.heads.min(16) } else { 1 },
        uses_tensor_core: true,
        stages: lay.q_stages,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: lay.threads,
        smem_bytes: lay.smem_bytes,
        tmem_columns: lay.tmem_columns,
        kv_splits: 1,
        page_size: spec.paged.map_or(0, |p| p.page_size),
        swizzle: lay.swizzle,
    };
    let kernel_name = format!(
        "rime_indexer_scores_{}_{}_{}b_{}s_{}h_{}d_{}t_{}c{}{}{}",
        lay.backend.tag(),
        if spec.dtype == MmaDType::Bf16 { "bf16" } else { "f16" },
        spec.rows,
        spec.queries,
        spec.heads,
        spec.width,
        spec.total_keys,
        spec.chunk,
        spec.paged.map_or(String::new(), |p| format!("_pg{}_{}p{}s", p.table_kind.tag(), p.per, p.size)),
        spec.live.map_or(String::new(), |k| format!("_lv{}", k.tag())),
        spec.offset.map_or(String::new(), |o| format!("_off{}{}", o.kind.tag(), if o.per_row { "r" } else { "" })),
    );
    Ok(PlannedAttentionKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan,
        tmem_columns: lay.tmem_columns,
        threads_per_block: lay.threads,
        formal_abi,
        kernel_name,
        params,
    })
}

fn emit_div_rem_const(body: &mut Vec<Line>, dst_q: &str, dst_r: &str, src: &str, denom: u32) {
    if denom == 1 {
        body.emit(Line::scalar(Alu::MovU32, dst_q, [vreg_op(src)]));
        body.emit(Line::scalar(Alu::MovU32, dst_r, [imm(0)]));
    } else if denom.is_power_of_two() {
        let sh = denom.trailing_zeros();
        body.emit(Line::scalar(Alu::ShrU32, dst_q, [vreg_op(src), imm(sh as u64)]));
        body.emit(Line::scalar(Alu::AndB32, dst_r, [vreg_op(src), imm((denom - 1) as u64)]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, dst_q, [vreg_op(src), imm(denom as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, dst_r, [vreg_op(dst_q), imm(denom as u64)]));
        body.emit(Line::scalar(Alu::SubU32, dst_r, [vreg_op(src), vreg_op(dst_r)]));
    }
}

/// Shared tiled SMEM staging loop (`cp.async.cg` 16 B DMA when `width % 8 == 0`, else `u16` fallback).
/// Supports both linear bank-padded `MmaSync` layout (`swizzled == false`) and atom-major 1024-aligned
/// TMA-swizzled layout (`swizzled == true`) for Hopper `wgmma` and Blackwell `tcgen05`.
#[allow(clippy::too_many_arguments)]
fn emit_stage_tile(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    (tid_reg, n_threads): (&str, u32),
    rows_n: u32,
    smem_base_reg: &str,
    base_ptr: &str,
    d_base: Option<&str>,
    prefix: &str,
    emit_row_ok: impl FnOnce(&mut Vec<Line>),
    emit_row_idx: impl FnOnce(&mut Vec<Line>),
) {
    let vec8 = spec.width.is_multiple_of(8);
    let swizzled = lay.backend != IndexerBackend::MmaSync;
    let cols_per_row = if vec8 { lay.k_chunk / 8 } else { lay.k_chunk };
    let total = rows_n * cols_per_row;
    let elem_bytes = if vec8 { 16u32 } else { 2u32 };
    let needs_loop = total > n_threads;
    let store_lbl = format!("L_{prefix}_ST");
    body.emit(Line::scalar(Alu::MovU32, "%r_idx", [vreg_op(tid_reg)]));
    if needs_loop {
        body.emit(Line::Label(format!("L_{prefix}")));
    }
    if !total.is_multiple_of(n_threads) {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_idx"), imm(total as u64)]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{prefix}_DONE") }));
    }
    emit_div_rem_const(body, "%r_r", "%r_c", "%r_idx", cols_per_row);
    emit_row_ok(body);
    if vec8 {
        body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_c"), imm(3)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_col", [vreg_op("%r_c")]));
    }
    if let Some(db) = d_base {
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), vreg_op(db)]));
    }
    if lay.d_pad > spec.width {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_col", [vreg_op("%r_col"), imm(spec.width as u64)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_ok", [vreg_op("%p_ok"), vreg_op("%p_col")]));
    }
    if vec8 {
        body.emit(Line::scalar(Alu::MovU64, "%rd_ptr", [vreg_op(base_ptr)]));
    } else {
        body.emit(Line::scalar(Alu::MovU16, "%h_v", [imm(0)]));
    }
    body.emit(Line::guarded("%p_ok", true, Typed::Bra { target: store_lbl.to_string() }));
    emit_row_idx(body);
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row64", [vreg_op("%rd_row64"), imm(spec.width as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_col")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_row64", [vreg_op("%rd_row64"), imm(1)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base_ptr), vreg_op("%rd_row64")]));
    if !vec8 {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec!["%h_v".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::Label(store_lbl.to_string()));
    if swizzled {
        // Atom-major layout matching `tma_atom_subtile_offset` + `emit_tma_swizzle` on 1024-aligned bases:
        // `offset = (col_byte / atom_bytes) * rows_n * atom_bytes + swizzle(row * atom_bytes + col_byte % atom_bytes)`.
        let col_shift = if vec8 { 4 } else { 1 };
        body.emit(Line::scalar(Alu::ShlB32, "%r_sm_r", [vreg_op("%r_c"), imm(col_shift as u64)]));
        emit_div_rem_const(body, "%r_atom", "%r_in_at", "%r_sm_r", lay.atom_bytes);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_smem", [vreg_op("%r_r"), imm(lay.atom_bytes.into()), vreg_op("%r_in_at")]));
        emit_tma_swizzle(body, "%r_smem", "%r_swz", lay.swizzle);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_smem", [vreg_op("%r_atom"), imm((rows_n * lay.atom_bytes) as u64), vreg_op("%r_smem")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), vreg_op(smem_base_reg)]));
    } else {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_smem", [vreg_op("%r_r"), imm(lay.stride_bytes.into()), vreg_op(smem_base_reg)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_smem", [vreg_op("%r_c"), imm(elem_bytes as u64), vreg_op("%r_smem")]));
    }
    if vec8 {
        body.emit(Line::scalar(Alu::SelpU32, "%r_src", [imm(16), imm(0), vreg_op("%p_ok")]));
        cute::emit_cp_async(body, cute::CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_smem", "%rd_ptr", Some("%r_src"));
    } else {
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U16, src: vec![vreg_op("%h_v")], addr: ins::Addr::from("%r_smem") }));
    }
    if !total.is_multiple_of(n_threads) {
        body.emit(Line::Label(format!("L_{prefix}_DONE")));
    }
    if needs_loop {
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_idx"), imm(n_threads as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_idx"), imm(total as u64)]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: format!("L_{prefix}") }));
    }
}

/// Sets CTA-uniform predicate `pred` to `((ptr_u64 & (align - 1)) == 0)`.
fn emit_ptr_aligned_pred(body: &mut Vec<Line>, ptr_u64: &str, align: u32, pred: &str, tmp_u32: &str) {
    body.emit(Line::scalar(Alu::CvtU32U64, tmp_u32, [vreg_op(ptr_u64)]));
    body.emit(Line::scalar(Alu::AndB32, tmp_u32, [vreg_op(tmp_u32), imm((align - 1) as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, pred, [vreg_op(tmp_u32), imm(0)]));
}

/// Emits `st.global.v{2,4}.f32` when CTA-uniform `align_pred` holds, else scalar `st.global.f32`s.
fn emit_aligned_f32_store(body: &mut Vec<Line>, ptr: &str, byte_off: u32, vals: &[&str], align_pred: &str) {
    body.emit(Line::guarded(align_pred, false, Typed::write(ins::Space::Global, PtxTy::F32, (ptr, byte_off), vals)));
    for (lane, value) in vals.iter().enumerate() {
        let addr = (ptr, byte_off + lane as u32 * 4);
        body.emit(Line::guarded(align_pred, true, Typed::write(ins::Space::Global, PtxTy::F32, addr, &[*value])));
    }
}

/// Computes the 64-bit global output element pointer `%rd_ptr` for `out[batch, row, lk]`
/// (omitting the row add when `row_reg` is `None`, i.e. `queries == 1`).
fn emit_out_addr(body: &mut Vec<Line>, queries: u32, chunk: u32, row_reg: Option<&str>, lk_reg: &str) {
    if let Some(row) = row_reg {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_batch"), imm(queries as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(row)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_row64", [vreg_op("%rd_row64"), imm(chunk as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_batch"), imm(chunk as u64)]));
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(lk_reg)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_row64", [vreg_op("%rd_row64"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out"), vreg_op("%rd_row64")]));
}

/// Emits Table-139 column-group stores for one output row whose 64-bit base pointer for
/// column `%r_k0 + %r_col` is already in `%rd_ptr`, vectorizing adjacent column pairs
/// (`ld.shared.v2.u32` + `st.global.v2.f32` guarded by CTA-uniform `%p_align`) when `spec.chunk` is even.
#[allow(clippy::too_many_arguments)]
fn emit_indexer_table139_row_stores(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    smem_base: Option<&str>,
    groups: u32,
    reg_base: impl Fn(u32) -> u32,
    tag: &str,
) {
    let vec2_out = spec.chunk.is_multiple_of(2);
    for g in 0..groups {
        let base_s = reg_base(g);
        let col_off = g * 8;
        if vec2_out {
            body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_col"), imm(col_off as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_c")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_out", [vreg_op("%r_lk"), imm(spec.chunk as u64)]));
            body.emit(Line::guarded("%p_out", true, Typed::Bra { target: format!("L_ST2_{tag}_{g}") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_smem", [vreg_op("%r_c"), imm(2)]));
            if let Some(sb) = smem_base {
                body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), vreg_op(sb)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), imm(lay.valid_off.into())]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_v0".into(), "%r_v1".into()], addr: ins::Addr::from("%r_smem") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_ok", [vreg_op("%r_v0"), imm(0)]));
            body.emit(Line::scalar(Alu::MulF32, "%f_out", [vreg_op(&format!("%f_s{base_s}")), vreg_op("%f_scale")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_out", [vreg_op("%f_out"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_ok")]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_ok", [vreg_op("%r_v1"), imm(0)]));
            body.emit(Line::scalar(Alu::MulF32, "%f_out1", [vreg_op(&format!("%f_s{}", base_s + 1)), vreg_op("%f_scale")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_out1", [vreg_op("%f_out1"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_ok")]));
            emit_aligned_f32_store(body, "%rd_ptr", col_off * 4, &["%f_out", "%f_out1"], "%p_align");
            body.emit(Line::Label(format!("L_ST2_{tag}_{g}")));
        } else {
            for c_off in 0..2u32 {
                let s = base_s + c_off;
                body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_col"), imm((col_off + c_off) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_c")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_out", [vreg_op("%r_lk"), imm(spec.chunk as u64)]));
                body.emit(Line::guarded("%p_out", true, Typed::Bra { target: format!("L_ST1_{tag}_{g}_{c_off}") }));
                body.emit(Line::scalar(Alu::ShlB32, "%r_smem", [vreg_op("%r_c"), imm(2)]));
                if let Some(sb) = smem_base {
                    body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), vreg_op(sb)]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), imm(lay.valid_off.into())]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_valid".into()], addr: ins::Addr::from("%r_smem") }));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_ok", [vreg_op("%r_valid"), imm(0)]));
                body.emit(Line::scalar(Alu::MulF32, "%f_out", [vreg_op(&format!("%f_s{s}")), vreg_op("%f_scale")]));
                body.emit(Line::scalar(Alu::SelpF32, "%f_out", [vreg_op("%f_out"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_ok")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_out")], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: ((col_off + c_off) * 4) as i64 } }));
                body.emit(Line::Label(format!("L_ST1_{tag}_{g}_{c_off}")));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_stage_k(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    tid_cfg: (&str, u32),
    k_base_reg: &str,
    smem_base: Option<&str>,
    d_base: Option<&str>,
    tag: &str,
) {
    let smem_add = |body: &mut Vec<Line>, off: u32| {
        let base = if let Some(sb) = smem_base {
            body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_sm_r"), vreg_op(sb)]));
            "%r_smem"
        } else { "%r_sm_r" };
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op(base), imm(off.into())]));
    };
    emit_stage_tile(
        body,
        spec,
        lay,
        tid_cfg,
        lay.block_k,
        k_base_reg,
        "%rd_k",
        d_base,
        &format!("SK_{tag}"),
        |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_sm_r", [vreg_op("%r_r"), imm(2)]));
            smem_add(body, lay.valid_off);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_valid".into()], addr: ins::Addr::from("%r_smem") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_ok", [vreg_op("%r_valid"), imm(0)]));
        },
        |body| {
            if let Some(p) = spec.paged {
                smem_add(body, lay.meta0_off);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_pg".into()], addr: ins::Addr::from("%r_smem") }));
                smem_add(body, lay.meta1_off);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_ipg".into()], addr: ins::Addr::from("%r_smem") }));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_pg"), imm(p.page_size as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_ipg")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
            } else {
                smem_add(body, lay.meta0_off);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_k".into()], addr: ins::Addr::from("%r_smem") }));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_batch"), imm(spec.total_keys as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_k")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_stage_q(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    tid_cfg: (&str, u32),
    q_base_reg: &str,
    h_reg: &str,
    d_base: Option<&str>,
    tag: &str,
) {
    emit_stage_tile(
        body,
        spec,
        lay,
        tid_cfg,
        lay.block_m,
        q_base_reg,
        "%rd_q",
        d_base,
        &format!("SQ_{tag}"),
        |body| {
            if lay.pack_heads {
                body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op(h_reg), vreg_op("%r_r")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_ok", [vreg_op("%r_row"), imm(spec.heads as u64)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_s0"), vreg_op("%r_r")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_ok", [vreg_op("%r_row"), imm(spec.queries as u64)]));
            }
        },
        |body| {
            if lay.pack_heads {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_batch"), imm(spec.heads as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_row")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
            } else {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_batch"), imm(spec.queries as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_row")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_row64", [vreg_op("%rd_row64"), imm(spec.heads as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(h_reg)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
            }
        },
    );
}

/// Shared prologue across all three backends: PDL wait, CTA/grid decoding, parameter loads,
/// optional `live` early-skip jump to `zero_lbl`, and SMEM `valid`/`meta0`/`meta1` population.
fn emit_indexer_prologue(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    smem_base: Option<&str>,
    zero_lbl: &str,
) {
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_lane"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_t4", [vreg_op("%r_lane"), imm(3)]));
    match lay.grid_axis_x {
        GridAxisX::Keys => body.emit_all([
            Line::scalar(Alu::MovU32, "%r_kblk", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
            Line::scalar(Alu::MovU32, "%r_qblk", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]),
            Line::scalar(Alu::MovU32, "%r_batch", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]),
        ]),
        GridAxisX::Queries => body.emit_all([
            Line::scalar(Alu::MovU32, "%r_qblk", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
            Line::scalar(Alu::MovU32, "%r_kblk", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]),
            Line::scalar(Alu::MovU32, "%r_batch", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]),
        ]),
        GridAxisX::Batch => body.emit_all([
            Line::scalar(Alu::MovU32, "%r_batch", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
            Line::scalar(Alu::MovU32, "%r_qblk", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]),
            Line::scalar(Alu::MovU32, "%r_kblk", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]),
        ]),
    }
    if lay.pack_heads {
        body.emit(Line::scalar(Alu::MovU32, "%r_s0", [imm(0)]));
    } else {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_s0", [vreg_op("%r_qblk"), imm(lay.block_m.into())]));
    }
    body.emit(Line::scalar(Alu::MulLoU32, "%r_k0", [vreg_op("%r_kblk"), imm(lay.block_k.into())]));
    if uses_q_tma(spec, lay) {
        body.emit(Line::scalar(Alu::MovU64, "%rd_q", [ins::Operand::Symbol("tmap_q".into())]));
        body.emit(Line::scalar(Alu::CvtaParamU64, "%rd_q", [vreg_op("%rd_q")]));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_q".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_q".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_q", [vreg_op("%rd_q")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_k".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_k".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_k", [vreg_op("%rd_k")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_out".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_out", [vreg_op("%rd_out")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_scale".into()], addr: ins::Addr { base: ins::Operand::Symbol("scale".into()), offset: 0 } }));
    if spec.paged.is_some() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_tbl".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_table".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_tbl", [vreg_op("%rd_tbl")]));
    }
    if let Some(off) = spec.offset {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_off_p".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_offset".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_off_p", [vreg_op("%rd_off_p")]));
        if off.per_row {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_batch"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_off_p", [vreg_op("%rd_off_p"), vreg_op("%rd_tmp")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_off".into()], addr: ins::Addr::from("%rd_off_p") }));
        body.emit(Line::scalar(off.kind.widen_to_s64(), "%rd_off64", [vreg_op("%r_off")]));
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_off64", [imm(0)]));
    }
    if let Some(live_kind) = spec.live {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_live".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_live".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_live", [vreg_op("%rd_live")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_batch"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_live"), vreg_op("%rd_tmp")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_live".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(live_kind.widen_to_s64(), "%rd_live64", [vreg_op("%r_live")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_k0")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_base64", [vreg_op("%rd_off64"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::SetpGeS64, "%p_skip", [vreg_op("%rd_base64"), vreg_op("%rd_live64")]));
        body.emit(Line::guarded("%p_skip", false, Typed::Bra { target: zero_lbl.to_string() }));
    }
    if let Some(sb) = smem_base {
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, sb, [vreg_op("%rd_smem")]));
    }

    // Populate per-key validity and dense key index / paged `(page, in_page)` metadata in SMEM once.
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(lay.block_k.into())]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_META_DONE".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_ok", [vreg_op("%r_lk"), imm(spec.chunk as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_lk")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_key64", [vreg_op("%rd_off64"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::SetpGeS64, "%p_col", [vreg_op("%rd_key64"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_ok", [vreg_op("%p_ok"), vreg_op("%p_col")]));
    body.emit(Line::scalar(Alu::SetpLtS64, "%p_col", [vreg_op("%rd_key64"), imm(spec.total_keys as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_ok", [vreg_op("%p_ok"), vreg_op("%p_col")]));
    if spec.live.is_some() {
        body.emit(Line::scalar(Alu::SetpLtS64, "%p_col", [vreg_op("%rd_key64"), vreg_op("%rd_live64")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_ok", [vreg_op("%p_ok"), vreg_op("%p_col")]));
    }
    body.emit(Line::scalar(Alu::ShlB32, "%r_sm_r", [vreg_op("%r_tid"), imm(2)]));
    if let Some(sb) = smem_base {
        body.emit(Line::scalar(Alu::AddU32, "%r_sm_r", [vreg_op("%r_sm_r"), vreg_op(sb)]));
    }
    if let Some(p) = spec.paged {
        body.emit(Line::scalar(Alu::MovU32, "%r_pg", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_ipg", [imm(0)]));
        body.emit(Line::guarded("%p_ok", true, Typed::Bra { target: "L_META_ST".into() }));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_k", [vreg_op("%rd_key64")]));
        if p.size.is_multiple_of(p.per) {
            emit_div_rem_const(body, "%r_col", "%r_ipg", "%r_k", p.size / p.per);
        } else {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_k"), imm(p.per as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tmp"), imm((p.per - 1) as u64)]));
            if p.size.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU64, "%rd_row64", [vreg_op("%rd_tmp"), imm(p.size.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB64, "%rd_tmp", [vreg_op("%rd_tmp"), imm((p.size - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU64, "%rd_row64", [vreg_op("%rd_tmp"), imm(p.size as u64)]));
                body.emit(Line::scalar(Alu::RemU64, "%rd_tmp", [vreg_op("%rd_tmp"), imm(p.size as u64)]));
            }
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_row64")]));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_ipg", [vreg_op("%rd_tmp")]));
            let (op, v) = if p.per.is_power_of_two() { (Alu::ShrU32, p.per.trailing_zeros()) } else { (Alu::DivU32, p.per) };
            body.emit(Line::scalar(op, "%r_ipg", [vreg_op("%r_ipg"), imm(v.into())]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row64", [vreg_op("%r_batch"), imm(p.max_pages as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_col")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_row64", [vreg_op("%rd_row64"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tbl"), vreg_op("%rd_row64")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_pg".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(p.table_kind.widen_to_s64(), "%rd_tmp", [vreg_op("%r_pg")]));
        body.emit(Line::scalar(Alu::SetpGeS64, "%p_pg", [vreg_op("%rd_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_ok", [vreg_op("%p_ok"), vreg_op("%p_pg")]));
        body.emit(Line::scalar(Alu::SetpLtS64, "%p_pg", [vreg_op("%rd_tmp"), imm(p.num_pages as u64)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_ok", [vreg_op("%p_ok"), vreg_op("%p_pg")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_pg", [vreg_op("%r_pg"), imm(0), vreg_op("%p_ok")]));
        body.emit(Line::Label("L_META_ST".into()));
        body.emit(Line::scalar(Alu::SelpU32, "%r_valid", [imm(1), imm(0), vreg_op("%p_ok")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.valid_off.into())]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_valid")], addr: ins::Addr::from("%r_smem") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.meta0_off.into())]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_pg")], addr: ins::Addr::from("%r_smem") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.meta1_off.into())]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_ipg")], addr: ins::Addr::from("%r_smem") }));
    } else {
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_k", [vreg_op("%rd_key64")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_k", [vreg_op("%r_k"), imm(0), vreg_op("%p_ok")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_valid", [imm(1), imm(0), vreg_op("%p_ok")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.valid_off.into())]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_valid")], addr: ins::Addr::from("%r_smem") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.meta0_off.into())]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_k")], addr: ins::Addr::from("%r_smem") }));
    }
    body.emit(Line::Label("L_META_DONE".into()));
}

/// Shared early-exit zeroing block for `live`-skipped key blocks (always converged across `lay.threads`),
/// vectorizing to 16B `st.global.v4.f32` (`STG.E.128`) whenever `spec.chunk` is a multiple of 4.
fn emit_indexer_zero_out(body: &mut Vec<Line>, spec: IndexerScoresSpec, lay: IndexerLayout, exit_lbl: &str) {
    let out_rows = if lay.pack_heads { 1 } else { lay.block_m };
    let vec4 = spec.chunk.is_multiple_of(4);
    let cols_per_row = if vec4 { lay.block_k / 4 } else { lay.block_k };
    let z_total = out_rows * cols_per_row;
    let z_loop = z_total > lay.threads;
    body.emit(Line::Label("L_ZERO_OUT".into()));
    body.emit(Line::scalar(Alu::MovF32, "%f_out", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if vec4 {
        emit_ptr_aligned_pred(body, "%rd_out", 16, "%p_align", "%r_idx");
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_idx", [vreg_op("%r_tid")]));
    if z_loop {
        body.emit(Line::Label("L_Z_LOOP".into()));
    }
    if !z_total.is_multiple_of(lay.threads) {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_idx"), imm(z_total as u64)]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_Z_NEXT".into() }));
    }
    emit_div_rem_const(body, "%r_r", "%r_c", "%r_idx", cols_per_row);
    body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_s0"), vreg_op("%r_r")]));
    if vec4 {
        body.emit(Line::scalar(Alu::ShlB32, "%r_c", [vreg_op("%r_c"), imm(2)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_c")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_row", [vreg_op("%r_row"), imm(spec.queries as u64)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_out", [vreg_op("%r_lk"), imm(spec.chunk as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_out", [vreg_op("%p_out"), vreg_op("%p_row")]));
    body.emit(Line::guarded("%p_out", true, Typed::Bra { target: "L_Z_NEXT".into() }));
    emit_out_addr(body, spec.queries, spec.chunk, Some("%r_row"), "%r_lk");
    if vec4 {
        emit_aligned_f32_store(body, "%rd_ptr", 0, &["%f_out"; 4], "%p_align");
    } else {
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_out")], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::Label("L_Z_NEXT".into()));
    if z_loop {
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_idx"), imm(lay.threads as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_idx"), imm(z_total as u64)]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: "L_Z_LOOP".into() }));
    }
    body.emit(Line::Label(exit_lbl.to_string()));
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));
}

/// Shared conditional `cp.async.wait_group` (`1` when `%p_pf` issued a prefetch group, else `0`)
/// lowered cleanly through `codegen::cute` across K-resident and streaming `mma.sync` indexer loops.
fn emit_indexer_prefetch_wait(body: &mut Vec<Line>, vec8: bool, has_pf: bool, tag: &str) {
    if !vec8 {
        return;
    }
    if has_pf {
        body.emit(Line::guarded("%p_pf", true, Typed::Bra { target: format!("L_IDX_W0_{tag}") }));
        cute::emit_cp_async_wait(body, 1);
        body.emit(Line::instruction(Typed::Bra { target: format!("L_IDX_WD_{tag}") }));
        body.emit(Line::Label(format!("L_IDX_W0_{tag}")));
        cute::emit_cp_async_wait(body, 0);
        body.emit(Line::Label(format!("L_IDX_WD_{tag}")));
    } else {
        cute::emit_cp_async_wait(body, 0);
    }
}

fn emit_ws_q_empty(
    body: &mut Vec<Line>,
    lay: IndexerLayout,
    q_refills: bool,
    idx_reg: &str,
    limit: u32,
    skip_lbl: &str,
    tcgen05_commit: bool,
) {
    if q_refills {
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op(idx_reg), imm(lay.q_stages.into())]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf", [vreg_op("%r_tmp"), imm(limit as u64)]));
        body.emit(Line::guarded("%p_pf", true, Typed::Bra { target: skip_lbl.to_string() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_empty_off.into())]));
        if tcgen05_commit {
            cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
        } else {
            body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
        }
        body.emit(Line::Label(skip_lbl.to_string()));
    }
}

fn emit_mbar_wait(body: &mut Vec<Line>, parity: ins::Operand, tag: &str) {
    crate::codegen::cute::schedule::builder::emit_mbar_wait(
        body, &format!("L_WAIT_{tag}"), "%p_wait", "%r_bar", parity, false,
    );
}

/// Shared warp-specialized producer body for Hopper `wgmma` (`128` producer threads) and Blackwell
/// `tcgen05` (`96` producer threads). When `width % 8 == 0`, streams 4D `Q[B, S, H, D]` via hardware TMA
/// (`cp.async.bulk.tensor.4d`) overlapped with `cp.async.cg` `K` staging; falls back to zero-padded `u16`
/// generic staging for unaligned widths (`gemm/ring.rs` proxy protocol).
fn emit_ws_producer(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    (ptid_reg, prod_threads): (&str, u32),
    exit_lbl: &str,
) {
    let (q_tma, vec8, q_refills, _, _, _, _) = ws_indexer_flags(spec, lay, prod_threads);
    let tid_cfg = (ptid_reg, prod_threads);
    let q_tx_bytes = lay.block_m * lay.k_chunk * 2;

    let arrive_full = |body: &mut Vec<Line>, bar: &str| {
        if vec8 {
            body.emit(Line::instruction(Typed::CpAsyncMbarArrive { addr: bar.into(), noinc: true }));
        } else {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: vreg_op(bar), offset: 0 }, expect_tx: None }));
        }
    };
    let emit_tma_q = |body: &mut Vec<Line>, dst: &str, bar: &str, d_base: Option<&str>| {
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr { base: vreg_op(bar), offset: 0 }, expect_tx: Some(imm(q_tx_bytes as u64)) }));
        emit_tma_tile_atoms_offset(
            body,
            spec.dtype,
            lay.swizzle,
            lay.k_chunk,
            (lay.block_m, lay.block_m, lay.block_m),
            dst,
            "%rd_q",
            d_base,
            "%r_tma_col",
            TileRows::Tokens { head: "%r_h", row: "%r_s0", batch: "%r_batch" },
            TmaCopy::Load(bar),
        );
    };

    let emit_prod_q_wait = |body: &mut Vec<Line>, idx_reg: &str, go_lbl: &str, tag: &str, fence: bool| {
        if q_refills {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf", [vreg_op(idx_reg), imm(lay.q_stages.into())]));
            body.emit(Line::guarded("%p_pf", false, Typed::Bra { target: go_lbl.to_string() }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_empty_off.into())]));
            body.emit(Line::scalar(Alu::XorB32, "%r_epar", [vreg_op("%r_phase"), imm(1)]));
            emit_mbar_wait(body, vreg_op("%r_epar"), tag);
            if fence {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::Label(go_lbl.to_string()));
        }
    };
    let emit_prod_h_tail = |body: &mut Vec<Line>| {
        body.emit(Line::scalar(Alu::AddU32, "%r_h", [vreg_op("%r_h"), imm(1)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_pf", [vreg_op("%r_stage"), imm(0)]));
        body.emit(Line::guarded("%p_pf", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_phase".into(), srcs: vec![vreg_op("%r_phase"), imm(1)] }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_h"), imm(lay.head_iters.into())]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: "L_PROD_H".into() }));
        body.emit(Line::instruction(Typed::Bra { target: exit_lbl.to_string() }));
    };

    if q_tma && lay.k_resident {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_p0", [vreg_op(ptid_reg), imm(0)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_smem32"), imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_smem32"), imm(lay.q_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: "L_PQ0_SKIP".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem32"), imm(lay.q_full_off.into())]));
        emit_tma_q(body, "%r_qbase", "%r_bar", None);
        body.emit(Line::Label("L_PQ0_SKIP".into()));
        emit_stage_k(body, spec, lay, tid_cfg, "%r_kbase", Some("%r_smem32"), None, "PK");
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem32"), imm(lay.k_full_off.into())]));
        arrive_full(body, "%r_bar");
        if lay.head_iters == 1 {
            body.emit(Line::instruction(Typed::Bra { target: exit_lbl.to_string() }));
            return;
        }
        body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: exit_lbl.to_string() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(1)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(1)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_phase", [imm(0)]));
        body.emit(Line::Label("L_PROD_H".into()));
        emit_prod_q_wait(body, "%r_h", "L_PROD_Q_GO", "PROD_QE", false);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_qbase"), imm(lay.q_off.into())]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_full_off.into())]));
        emit_tma_q(body, "%r_qbase", "%r_bar", None);
        emit_prod_h_tail(body);
        return;
    }

    if lay.k_resident && lay.head_iters == 1 {
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_smem32"), imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_smem32"), imm(lay.q_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        emit_stage_k(body, spec, lay, tid_cfg, "%r_kbase", Some("%r_smem32"), None, "P0");
        emit_stage_q(body, spec, lay, tid_cfg, "%r_qbase", "%r_h", None, "P0");
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem32"), imm(lay.q_full_off.into())]));
        arrive_full(body, "%r_bar");
        body.emit(Line::instruction(Typed::Bra { target: exit_lbl.to_string() }));
    } else if lay.k_resident {
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_smem32"), imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_phase", [imm(0)]));
        emit_stage_k(body, spec, lay, tid_cfg, "%r_kbase", Some("%r_smem32"), None, "PK");
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem32"), imm(lay.k_full_off.into())]));
        arrive_full(body, "%r_bar");
        body.emit(Line::Label("L_PROD_H".into()));
        emit_prod_q_wait(body, "%r_h", "L_PROD_Q_GO", "PROD_QE", true);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_qbase"), imm(lay.q_off.into())]));
        emit_stage_q(body, spec, lay, tid_cfg, "%r_qbase", "%r_h", None, "PQ");
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_full_off.into())]));
        arrive_full(body, "%r_bar");
        emit_prod_h_tail(body);
    } else {
        if q_tma {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_p0", [vreg_op(ptid_reg), imm(0)]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_step", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_phase", [imm(0)]));
        body.emit(Line::Label("L_PROD_H".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_d0", [imm(0)]));
        body.emit(Line::Label("L_PROD_D".into()));
        emit_prod_q_wait(body, "%r_step", "L_PROD_D_GO", "PROD_DE", true);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kbase", [vreg_op("%r_stage"), imm(lay.k_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_kbase"), imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_qbase"), imm(lay.q_off.into())]));
        if q_tma {
            body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: "L_PQ_D_SKIP".into() }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_full_off.into())]));
            emit_tma_q(body, "%r_qbase", "%r_bar", Some("%r_d0"));
            body.emit(Line::Label("L_PQ_D_SKIP".into()));
            emit_stage_k(body, spec, lay, tid_cfg, "%r_kbase", Some("%r_smem32"), Some("%r_d0"), "PD");
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.k_full_off.into())]));
            arrive_full(body, "%r_bar");
        } else {
            emit_stage_k(body, spec, lay, tid_cfg, "%r_kbase", Some("%r_smem32"), Some("%r_d0"), "PD");
            emit_stage_q(body, spec, lay, tid_cfg, "%r_qbase", "%r_h", Some("%r_d0"), "PD");
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_full_off.into())]));
            arrive_full(body, "%r_bar");
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_step", [vreg_op("%r_step"), imm(1)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_pf", [vreg_op("%r_stage"), imm(0)]));
        body.emit(Line::guarded("%p_pf", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_phase".into(), srcs: vec![vreg_op("%r_phase"), imm(1)] }));
        body.emit(Line::scalar(Alu::AddU32, "%r_d0", [vreg_op("%r_d0"), imm(lay.k_chunk.into())]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_d0"), imm(lay.d_pad.into())]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: "L_PROD_D".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_h", [vreg_op("%r_h"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_h"), imm(lay.head_iters.into())]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: "L_PROD_H".into() }));
        body.emit(Line::instruction(Typed::Bra { target: exit_lbl.to_string() }));
    }
}

fn emit_mma_chunk(
    body: &mut Vec<Line>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    q_base_reg: &str,
    k_base_reg: &str,
) {
    let k_steps = lay.k_chunk / 16;
    for ks in 0..k_steps {
        let k_byte_off = ks * 32;
        for mt in 0..lay.m_tiles {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sm_r", [vreg_op("%r_mw"), imm((lay.m_tiles * 16) as u64), imm((mt * 16) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sm_r", [vreg_op("%r_sm_r"), vreg_op("%r_lm_ar")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.stride_bytes.into()), vreg_op(q_base_reg)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), imm(k_byte_off as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), vreg_op("%r_lm_ac")]));
            cute::emit_ldmatrix(
                body,
                cute::CopyAtom::LdMatrix { matrices: 4, transpose: false },
                &["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                "%r_smem",
            );
            for nt in 0..lay.n_tiles {
                let d0 = (mt * lay.n_tiles + nt) * 4;
                let ds = [format!("%f_d{d0}"), format!("%f_d{}", d0 + 1), format!("%f_d{}", d0 + 2), format!("%f_d{}", d0 + 3)];
                let d_refs = [ds[0].as_str(), ds[1].as_str(), ds[2].as_str(), ds[3].as_str()];
                body.emit(Line::scalar(Alu::MadLoU32, "%r_sm_r", [vreg_op("%r_nw"), imm((lay.n_tiles * 8) as u64), imm((nt * 8) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_sm_r", [vreg_op("%r_sm_r"), vreg_op("%r_lm_br")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_smem", [vreg_op("%r_sm_r"), imm(lay.stride_bytes.into()), vreg_op(k_base_reg)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), imm(k_byte_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_smem", [vreg_op("%r_smem"), vreg_op("%r_lm_bc")]));
                cute::emit_ldmatrix(
                    body,
                    cute::CopyAtom::LdMatrix { matrices: 2, transpose: false },
                    &["%r_b0", "%r_b1"],
                    "%r_smem",
                );
                cute::emit_mma_sync_atom(
                    body,
                    spec.dtype,
                    &d_refs,
                    &["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                    &["%r_b0", "%r_b1"],
                    &d_refs,
                    cute::MmaSyncScale::None,
                );
            }
        }
    }
}

fn emit_ws_mbar_init(
    body: &mut Vec<Line>,
    lay: IndexerLayout,
    (need_k_full, k_stream_bar, q_refills): (bool, bool, bool),
    (prod_threads, q_full_arrivals, q_empty_arrivals): (u32, u32, u32),
) {
    if need_k_full {
        body.emit(Line::guarded("%p_w0", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.k_full_off) as i64 }, arrivals: imm(prod_threads as u64) }));
    } else if k_stream_bar {
        for st in 0..lay.q_stages {
            body.emit(Line::guarded("%p_w0", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.k_full_off + 8 * st) as i64 }, arrivals: imm(prod_threads as u64) }));
        }
    }
    for st in 0..lay.q_stages {
        body.emit(Line::guarded("%p_w0", false, Typed::MbarInit { addr: ("%r_smem32", lay.q_full_off + 8 * st).into(), arrivals: imm(q_full_arrivals.into()) }));
        if q_refills {
            body.emit(Line::guarded("%p_w0", false, Typed::MbarInit { addr: ("%r_smem32", lay.q_empty_off + 8 * st).into(), arrivals: imm(q_empty_arrivals.into()) }));
        }
    }
}

fn finish_ws_indexer_kernel(
    lay: IndexerLayout,
    facts: &NvidiaTargetFacts,
    planned: &PlannedAttentionKernel,
    vec8: bool,
    mut reg_decls: Vec<PtxRegDecl>,
    body: Vec<Line>,
) -> PtxKernel {
    if !vec8 {
        reg_decls.push(PtxRegDecl::named(PtxType::U16, &["%h_v"]));
    }
    block_kernel(
        planned.kernel_name.clone(), planned.params.clone(), [lay.threads, 1, 1],
        (Some(indexer_cta_resident(lay, facts)), None), Some("smem".into()),
        reg_decls, body.into(),
    )
}

/// Shared warp-specialized indexer pipeline flags (`q_tma`, `vec8`, `q_refills`, `need_k_full`,
/// `k_stream_bar`, `q_full_arrivals`, `total_steps`) shared by Blackwell `tcgen05` and Hopper `wgmma` emitters.
fn ws_indexer_flags(spec: IndexerScoresSpec, lay: IndexerLayout, prod_threads: u32) -> (bool, bool, bool, bool, bool, u32, u32) {
    let q_tma = uses_q_tma(spec, lay);
    let vec8 = spec.width.is_multiple_of(8);
    let d_chunks = if lay.k_resident { 1u32 } else { lay.d_pad / lay.k_chunk };
    let total_steps = lay.head_iters * d_chunks;
    let q_refills = total_steps > lay.q_stages;
    let need_k_full = lay.k_resident && (q_tma || lay.head_iters > 1);
    let k_stream_bar = q_tma && !lay.k_resident;
    let q_full_arrivals = if q_tma { 1u32 } else { prod_threads };
    (q_tma, vec8, q_refills, need_k_full, k_stream_bar, q_full_arrivals, total_steps)
}

/// Shared K-resident / streaming-D stage-wait + MMA + empty-release loop for warp-specialized
/// Blackwell `tcgen05` and Hopper `wgmma` indexer kernels.
fn emit_ws_indexer_mma_loop(
    body: &mut Vec<Line>,
    lay: IndexerLayout,
    (q_tma, q_refills, need_k_full, k_stream_bar, total_steps, is_blackwell): (bool, bool, bool, bool, u32, bool),
    pfx: &str,
    mut before_head: impl FnMut(&mut Vec<Line>),
    mut emit_mma: impl FnMut(&mut Vec<Line>, bool),
    mut after_head: impl FnMut(&mut Vec<Line>),
) {
    let emit_stage_flip = |body: &mut Vec<Line>| {
        body.emit(Line::scalar(Alu::XorB32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_pf", [vreg_op("%r_stage"), imm(0)]));
        body.emit(Line::guarded("%p_pf", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_phase".into(), srcs: vec![vreg_op("%r_phase"), imm(1)] }));
    };
    if need_k_full {
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem32"), imm(lay.k_full_off.into())]));
        emit_mbar_wait(body, imm(0), &format!("{pfx}_K"));
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    }
    if lay.k_resident {
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_smem32"), imm(lay.k_off.into())]));
        body.emit(Line::Label(format!("L_{pfx}_H")));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_full_off.into())]));
        emit_mbar_wait(body, vreg_op("%r_phase"), &format!("{pfx}_Q"));
        if !q_tma {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        }
        before_head(body);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_qbase"), imm(lay.q_off.into())]));
        emit_mma(body, true);
        if is_blackwell {
            after_head(body);
            emit_ws_q_empty(body, lay, q_refills, "%r_h", lay.head_iters, &format!("L_{pfx}_Q_KEPT"), true);
        } else {
            emit_ws_q_empty(body, lay, q_refills, "%r_h", lay.head_iters, &format!("L_{pfx}_Q_KEPT"), false);
            after_head(body);
        }
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_step", [imm(0)]));
        body.emit(Line::Label(format!("L_{pfx}_H")));
        before_head(body);
        body.emit(Line::scalar(Alu::MovU32, "%r_d0", [imm(0)]));
        body.emit(Line::Label(format!("L_{pfx}_D")));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.q_full_off.into())]));
        emit_mbar_wait(body, vreg_op("%r_phase"), &format!("{pfx}_D"));
        if k_stream_bar {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_stage"), imm(8), vreg_op("%r_smem32")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.k_full_off.into())]));
            emit_mbar_wait(body, vreg_op("%r_phase"), &format!("{pfx}_DK"));
        }
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kbase", [vreg_op("%r_stage"), imm(lay.k_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_kbase"), imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qbase", [vreg_op("%r_qbase"), imm(lay.q_off.into())]));
        emit_mma(body, false);
        emit_ws_q_empty(body, lay, q_refills, "%r_step", total_steps, &format!("L_{pfx}_D_KEPT"), is_blackwell);
        body.emit(Line::scalar(Alu::AddU32, "%r_step", [vreg_op("%r_step"), imm(1)]));
        emit_stage_flip(body);
        body.emit(Line::scalar(Alu::AddU32, "%r_d0", [vreg_op("%r_d0"), imm(lay.k_chunk.into())]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_d0"), imm(lay.d_pad.into())]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: format!("L_{pfx}_D") }));
        after_head(body);
    }
    if lay.head_iters > 1 {
        body.emit(Line::scalar(Alu::AddU32, "%r_h", [vreg_op("%r_h"), imm(1)]));
        if lay.k_resident {
            emit_stage_flip(body);
        }
        if is_blackwell {
            body.emit(Line::scalar(Alu::XorB32, "%r_sb", [vreg_op("%r_sb"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_pf", [vreg_op("%r_sb"), imm(0)]));
            body.emit(Line::guarded("%p_pf", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_spar".into(), srcs: vec![vreg_op("%r_spar"), imm(1)] }));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_h"), imm(lay.head_iters.into())]));
        body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: format!("L_{pfx}_H") }));
    }
}

/// Unified warp-specialized indexer emitter for Blackwell `tcgen05` (`is_blackwell = true`) and
/// Hopper `wgmma` SS (`is_blackwell = false`).
fn build_ws_indexer_kernel(
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    facts: &NvidiaTargetFacts,
    planned: &PlannedAttentionKernel,
    is_blackwell: bool,
) -> Result<PtxKernel, AttentionPlanError> {
    let prod_threads = if is_blackwell { 96u32 } else { 128u32 };
    let (q_tma, vec8, q_refills, need_k_full, k_stream_bar, q_full_arrivals, total_steps) =
        ws_indexer_flags(spec, lay, prod_threads);
    let consumers = if is_blackwell { 1 } else { lay.block_m / 64 };
    let (prod_dec, cons_inc) = if is_blackwell {
        indexer_registers(lay, facts)
    } else {
        hopper_setmaxnreg_budgets(1 + consumers, 1)
    };
    let s_refills = is_blackwell && lay.head_iters > lay.s_slots;
    use crate::codegen::cute::mma::{MatrixPanel, WarpgroupLeft, WarpgroupProduct};
    let desc_hi = cute::smem_desc_template(lay.swizzle, 0, false, is_blackwell);
    let q_panel = MatrixPanel {
        origin: (if is_blackwell { "%r_qbase" } else { "%r_step_a" }, 0), rows: lay.block_m,
        atom_bytes: lay.atom_bytes, mn_major: false, template: desc_hi,
        registers: ("%rd_desc_a", "%r_step_a", "%rd_tmp"),
    };
    let k_panel = MatrixPanel {
        origin: ("%r_kbase", 0), rows: lay.block_k, atom_bytes: lay.atom_bytes,
        mn_major: false, template: desc_hi, registers: ("%rd_desc_b", "%r_step_b", "%rd_tmp"),
    };

    let mut body: Vec<Line> = Vec::with_capacity(768);
    emit_indexer_prologue(&mut body, spec, lay, Some("%r_smem32"), "L_ZERO_OUT");
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_tid"), imm(0)]));
    if is_blackwell {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_alloc", [vreg_op("%r_tid"), imm(32)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_lane"), imm(0)]));
    } else {
        body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_tid"), imm(7)]));
    }
    emit_ws_mbar_init(
        &mut body,
        lay,
        (need_k_full, k_stream_bar, q_refills),
        (prod_threads, q_full_arrivals, if is_blackwell { 1 } else { 128 * consumers }),
    );
    if is_blackwell {
        for sl in 0..lay.s_slots {
            body.emit(Line::guarded("%p_w0", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.s_full_off + 8 * sl) as i64 }, arrivals: imm(1) }));
            if s_refills {
                body.emit(Line::guarded("%p_w0", false, Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.s_empty_off + 8 * sl) as i64 }, arrivals: imm(4) }));
            }
        }
        cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_AFTER_ALLOC", ("%r_smem32", lay.tmem_slot_off), lay.tmem_columns);
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmem".into()], addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.tmem_slot_off) as i64 } }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_role", [vreg_op("%r_warp"), imm(4)]));
        body.emit(Line::guarded("%p_role", false, Typed::Bra { target: "L_CONS".into() }));
        body.emit(Line::instruction(Typed::SetMaxNReg { raise: false, count: prod_dec }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_role", [vreg_op("%r_warp"), imm(7)]));
        body.emit(Line::guarded("%p_role", false, Typed::Bra { target: "L_MMA".into() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_ptid", [vreg_op("%r_tid"), imm(128)]));
        emit_ws_producer(&mut body, spec, lay, ("%r_ptid", prod_threads), "L_ROLE_EXIT");
    } else {
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_role", [vreg_op("%r_wg"), imm(0)]));
        body.emit(Line::guarded("%p_role", true, Typed::Bra { target: "L_CONS".into() }));
        body.emit(Line::instruction(Typed::SetMaxNReg { raise: false, count: prod_dec }));
        emit_ws_producer(&mut body, spec, lay, ("%r_tid", prod_threads), "L_ROLE_EXIT");
        body.emit(Line::Label("L_ROLE_EXIT".into()));
        body.emit(Line::instruction(Typed::Ret));
    }

    let loop_flags = (q_tma, q_refills, need_k_full, k_stream_bar, total_steps, is_blackwell);
    let mut s_regs = 0u32;
    if is_blackwell {
        let mma = cute::MmaAtom::tcgen05(cute::mma_operand_type(spec.dtype), 1, lay.block_m, lay.block_k, 16, false);
        let idesc = cute::tcgen05_idesc(mma, spec.dtype, false, false, None);
        body.emit(Line::Label("L_MMA".into()));
        body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: "L_ROLE_EXIT".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_idesc", [imm(idesc.into())]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc_zero", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc_one", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_phase", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_sb", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_spar", [imm(0)]));
        emit_ws_indexer_mma_loop(
            &mut body,
            lay,
            loop_flags,
            "MMA",
            |body| {
                if s_refills {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf", [vreg_op("%r_h"), imm(lay.s_slots.into())]));
                    body.emit(Line::guarded("%p_pf", false, Typed::Bra { target: "L_MMA_S_GO".into() }));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_sb"), imm(8), vreg_op("%r_smem32")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.s_empty_off.into())]));
                    body.emit(Line::scalar(Alu::XorB32, "%r_epar", [vreg_op("%r_spar"), imm(1)]));
                    emit_mbar_wait(body, vreg_op("%r_epar"), "MMA_SE");
                    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
                    body.emit(Line::Label("L_MMA_S_GO".into()));
                }
                body.emit(Line::scalar(Alu::MadLoU32, "%r_mma_out", [vreg_op("%r_sb"), imm(lay.block_k.into()), vreg_op("%r_tmem")]));
            },
            |body, is_k_res| {
                let acc_first = if is_k_res {
                    "%p_acc_zero"
                } else {
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc_d", [vreg_op("%r_d0"), imm(0)]));
                    "%p_acc_d"
                };
                cute::mma::emit_tmem_contraction(
                    body, (mma, cute::Tcgen05Kind::F16, lay.k_chunk), [q_panel, k_panel],
                    ("%r_mma_out", "%r_idesc"), [acc_first, "%p_acc_one"],
                );
            },
            |body| {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_sb"), imm(8), vreg_op("%r_smem32")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.s_full_off.into())]));
                cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
            },
        );
        body.emit(Line::Label("L_ROLE_EXIT".into()));
        body.emit(Line::instruction(Typed::Ret));
        body.emit(Line::Label("L_CONS".into()));
        body.emit(Line::instruction(Typed::SetMaxNReg { raise: true, count: cons_inc }));
        emit_tcgen05_local_row_map(&mut body, lay.block_m, "%r_tid", "%r_warp", "%r_local_row", "%p_active_row", "%r_tmp");
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmem_row", [vreg_op("%r_warp"), imm(21)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmem_row", [vreg_op("%r_tmem_row"), vreg_op("%r_tmem")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_sb", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_spar", [imm(0)]));
        for c in 0..lay.block_k {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        let score_words: Vec<_> = (0..SCORE_BUFFER_WORDS).map(|i| format!("%f_d{i}")).collect();
        let words: Vec<_> = score_words.iter().map(String::as_str).collect();
        let packet = |chunk: u32| {
            let first = (chunk * SCORE_PACKET % SCORE_BUFFER_WORDS) as usize;
            &words[first..first + SCORE_PACKET as usize]
        };
        let chunks = lay.block_k / SCORE_PACKET;
        body.emit(Line::Label("L_CONS_H".into()));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_sb"), imm(8), vreg_op("%r_smem32")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.s_full_off.into())]));
        emit_mbar_wait(&mut body, vreg_op("%r_spar"), "CONS_S");
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_scol", [vreg_op("%r_sb"), imm(lay.block_k.into()), vreg_op("%r_tmem_row")]));
        cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, packet(0), "%r_scol");
        for ch in 0..chunks {
            let base = ch * SCORE_PACKET;
            cute::emit_tcgen05_wait_ld(&mut body);
            if ch + 1 < chunks {
                body.emit(Line::scalar(Alu::AddU32, "%r_tmem_col", [vreg_op("%r_scol"), imm(((ch + 1) * SCORE_PACKET).into())]));
                cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, packet(ch + 1), "%r_tmem_col");
            }
            for &word in packet(ch) {
                body.emit(Line::scalar(Alu::MaxNanF32, word, [vreg_op(word), ins::Operand::Imm(ins::Imm::F32(0))]));
            }
            for (i, &word) in packet(ch).iter().enumerate() {
                let sum = format!("%f_s{}", base + i as u32);
                body.emit(Line::scalar(Alu::AddF32, &sum, [vreg_op(&sum), vreg_op(word)]));
            }
        }
        if s_refills {
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_h"), imm(lay.s_slots.into())]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf", [vreg_op("%r_tmp"), imm(lay.head_iters.into())]));
            body.emit(Line::guarded("%p_pf", true, Typed::Bra { target: "L_CONS_S_KEPT".into() }));
            body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
            body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_sb"), imm(8), vreg_op("%r_smem32")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), imm(lay.s_empty_off.into())]));
            body.emit(Line::guarded("%p_l0", false, Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
            body.emit(Line::Label("L_CONS_S_KEPT".into()));
        }
        if lay.head_iters > 1 {
            body.emit(Line::scalar(Alu::AddU32, "%r_h", [vreg_op("%r_h"), imm(1)]));
            body.emit(Line::scalar(Alu::XorB32, "%r_sb", [vreg_op("%r_sb"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_pf", [vreg_op("%r_sb"), imm(0)]));
            body.emit(Line::guarded("%p_pf", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_spar".into(), srcs: vec![vreg_op("%r_spar"), imm(1)] }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_h"), imm(lay.head_iters.into())]));
            body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: "L_CONS_H".into() }));
        }
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 1, threads: Some(128), aligned: false }));
        body.emit(Line::guarded("%p_alloc", true, Typed::Bra { target: "L_TMEM_FREED".into() }));
        cute::sync::emit_tmem_dealloc(&mut body, 1, "%r_tmem", lay.tmem_columns, None);
        body.emit(Line::Label("L_TMEM_FREED".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_s0"), vreg_op("%r_local_row")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_row", [vreg_op("%r_row"), imm(spec.queries as u64)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_row", [vreg_op("%p_row"), vreg_op("%p_active_row")]));
        body.emit(Line::guarded("%p_row", true, Typed::Bra { target: "L_CONS_EXIT".into() }));
        emit_out_addr(&mut body, spec.queries, spec.chunk, Some("%r_row"), "%r_k0");
        if spec.chunk.is_multiple_of(4) {
            emit_ptr_aligned_pred(&mut body, "%rd_out", 16, "%p_align", "%r_lk");
            for q4 in 0..(lay.block_k / 4) {
                let c0 = q4 * 4;
                body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), imm(c0 as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_out", [vreg_op("%r_lk"), imm(spec.chunk as u64)]));
                body.emit(Line::guarded("%p_out", true, Typed::Bra { target: format!("L_ST4_{q4}") }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_v0".into(), "%r_v1".into(), "%r_v2".into(), "%r_v3".into()], addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.valid_off + c0 * 4) as i64 } }));
                for (j, vr) in ["%r_v0", "%r_v1", "%r_v2", "%r_v3"].into_iter().enumerate() {
                    let s = c0 + j as u32;
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_ok", [vreg_op(vr), imm(0)]));
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_s{s}"), [vreg_op(&format!("%f_s{s}")), vreg_op("%f_scale")]));
                    body.emit(Line::scalar(Alu::SelpF32, &format!("%f_s{s}"), [vreg_op(&format!("%f_s{s}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_ok")]));
                }
                let vals: [String; 4] = std::array::from_fn(|j| format!("%f_s{}", c0 + j as u32));
                emit_aligned_f32_store(&mut body, "%rd_ptr", c0 * 4, &[&vals[0], &vals[1], &vals[2], &vals[3]], "%p_align");
                body.emit(Line::Label(format!("L_ST4_{q4}")));
            }
        } else {
            for c in 0..lay.block_k {
                body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), imm(c as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_out", [vreg_op("%r_lk"), imm(spec.chunk as u64)]));
                body.emit(Line::guarded("%p_out", true, Typed::Bra { target: format!("L_ST1_{c}") }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_valid".into()], addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (lay.valid_off + c * 4) as i64 } }));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_ok", [vreg_op("%r_valid"), imm(0)]));
                body.emit(Line::scalar(Alu::MulF32, "%f_out", [vreg_op(&format!("%f_s{c}")), vreg_op("%f_scale")]));
                body.emit(Line::scalar(Alu::SelpF32, "%f_out", [vreg_op("%f_out"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_ok")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_out")], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: (c * 4) as i64 } }));
                body.emit(Line::Label(format!("L_ST1_{c}")));
            }
        }
        body.emit(Line::Label("L_CONS_EXIT".into()));
    } else {
        let s_groups = lay.block_k / 8;
        s_regs = s_groups * 4;
        let wg_atom = cute::MmaAtom::wgmma(cute::mma_operand_type(spec.dtype), lay.block_k, 16);
        body.emit(Line::Label("L_CONS".into()));
        body.emit(Line::instruction(Typed::SetMaxNReg { raise: true, count: cons_inc }));
        body.emit(Line::scalar(Alu::SubU32, "%r_cwg", [vreg_op("%r_wg"), imm(1)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_ctid", [vreg_op("%r_tid"), imm(127)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_cwarp", [vreg_op("%r_ctid"), imm(5)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_q_wg_off", [vreg_op("%r_cwg"), imm((64 * lay.atom_bytes) as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_phase", [imm(0)]));
        for i in 0..s_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        emit_ws_indexer_mma_loop(
            &mut body,
            lay,
            loop_flags,
            "CONS",
            |body| {
                if !lay.k_resident {
                    for i in 0..s_regs {
                        body.emit(Line::scalar(Alu::MovF32, &format!("%f_d{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    }
                }
            },
            |body, zero_first| {
                cute::emit_wgmma_fence(body);
                body.emit(Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_qbase"), vreg_op("%r_q_wg_off")]));
                WarpgroupProduct {
                    dtype: spec.dtype, atom: wg_atom, output: ("%f_d", 0), accumulate: !zero_first,
                }.staged(body, lay.k_chunk, WarpgroupLeft::Shared(q_panel, None), k_panel);
                cute::emit_wgmma_wait(body, 0);
            },
            |body| {
                for i in 0..s_regs {
                    body.emit(Line::scalar(Alu::MaxNanF32, &format!("%f_d{i}"), [vreg_op(&format!("%f_d{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
                for i in 0..s_regs {
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_s{i}"), [vreg_op(&format!("%f_s{i}")), vreg_op(&format!("%f_d{i}"))]));
                }
            },
        );
        body.emit(Line::scalar(Alu::MadLoU32, "%r_row0", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_s0")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_row0", [vreg_op("%r_cwarp"), imm(16), vreg_op("%r_row0")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_row0", [vreg_op("%r_row0"), vreg_op("%r_grp")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_t4"), imm(1)]));
        if spec.chunk.is_multiple_of(2) {
            emit_ptr_aligned_pred(&mut body, "%rd_out", 8, "%p_align", "%r_lk");
        }
        for r_half in 0..2u32 {
            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row0"), imm((r_half * 8) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_row", [vreg_op("%r_row"), imm(spec.queries as u64)]));
            body.emit(Line::guarded("%p_row", true, Typed::Bra { target: format!("L_HR_DONE_{r_half}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_col")]));
            emit_out_addr(&mut body, spec.queries, spec.chunk, Some("%r_row"), "%r_lk");
            emit_indexer_table139_row_stores(&mut body, spec, lay, Some("%r_smem32"), s_groups, |g| g * 4 + r_half * 2, &format!("H_{r_half}"));
            body.emit(Line::Label(format!("L_HR_DONE_{r_half}")));
        }
    }
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 1, threads: Some(128 * consumers), aligned: false }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));
    if spec.live.is_some() {
        emit_indexer_zero_out(&mut body, spec, lay, "L_EARLY_EXIT");
    }

    let mut preds = vec!["%p_skip", "%p_in", "%p_ok", "%p_row", "%p_col", "%p_pg", "%p_out", "%p_align", "%p_loop", "%p_pf", "%p_w0", "%p_p0", "%p_role", "%p_wait"];
    let mut u32s = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_grp", "%r_t4", "%r_batch", "%r_qblk", "%r_kblk",
        "%r_s0", "%r_k0", "%r_off", "%r_live", "%r_idx", "%r_r", "%r_c", "%r_k", "%r_col", "%r_pg", "%r_ipg",
        "%r_h", "%r_d0", "%r_step", "%r_stage", "%r_phase", "%r_epar", "%r_kbase", "%r_qbase",
        "%r_src", "%r_smem", "%r_smem32", "%r_sm_r", "%r_atom", "%r_in_at", "%r_swz", "%r_valid",
        "%r_row", "%r_lk", "%r_bar", "%r_tmp", "%r_step_a", "%r_step_b", "%r_tma_col", "%r_v0", "%r_v1",
    ];
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_smem", "%rd_q", "%rd_k", "%rd_tbl", "%rd_live", "%rd_off_p", "%rd_out", "%rd_ptr", "%rd_tmp", "%rd_off64", "%rd_live64", "%rd_key64", "%rd_base64", "%rd_row64"]),
    ];
    if is_blackwell {
        preds.extend(["%p_alloc", "%p_l0", "%p_acc_zero", "%p_acc_one", "%p_acc_d", "%p_active_row"]);
        u32s.extend(["%r_ptid", "%r_sb", "%r_spar", "%r_local_row", "%r_tmem_row", "%r_scol", "%r_tmem_col", "%r_v2", "%r_v3"]);
        reg_decls.extend([
            PtxRegDecl::named(PtxType::B32, &["%r_tmem", "%r_idesc", "%r_mma_out"]),
            PtxRegDecl::bank(PtxType::F32, "%f_d", SCORE_BUFFER_WORDS),
            PtxRegDecl::bank(PtxType::F32, "%f_s", lay.block_k),
            PtxRegDecl::named(PtxType::F32, &["%f_scale", "%f_out"]),
        ]);
    } else {
        u32s.extend(["%r_wg", "%r_cwg", "%r_ctid", "%r_cwarp", "%r_q_wg_off", "%r_row0"]);
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_d", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_scale", "%f_out", "%f_out1"]),
        ]);
    }
    reg_decls.extend([PtxRegDecl::named(PtxType::Pred, &preds), PtxRegDecl::named(PtxType::U32, &u32s)]);
    Ok(finish_ws_indexer_kernel(lay, facts, planned, vec8, reg_decls, body))
}

/// Emits and certifies PTX for `spec` on `facts` by ranking candidates and emitting the winner.
pub fn emit_indexer_scores_ptx_with_facts(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let lay = spec.layout(facts)?;
    emit_indexer_scores_ptx_for_layout(spec, facts, lay)
}

/// Validates a pre-ranked [`IndexerSelectedLayout`] against hardware `facts` and emits certified PTX
/// directly without re-running candidate search or CM02 cost ranking.
pub fn emit_indexer_scores_ptx_for_selection(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
    selection: IndexerSelectedLayout,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let lay = spec.validate_selected_layout(facts, selection)?;
    emit_indexer_scores_ptx_for_layout(spec, facts, lay)
}

fn emit_indexer_scores_ptx_for_layout(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
    lay: IndexerLayout,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_indexer_scores_for_layout(spec, facts, lay)?;
    let eff_facts = backend_facts(facts, lay.backend);
    if !matches!(lay.backend, IndexerBackend::MmaSync) {
        let is_bw = matches!(lay.backend, IndexerBackend::BlackwellTcgen05);
        let kernel = build_ws_indexer_kernel(spec, lay, &eff_facts, &planned, is_bw)?;
        return certify_kernel(
            Emitter::AttentionForward,
            eff_facts,
            planned.isa_plan,
            if is_bw { lay.tmem_columns } else { 0 },
            kernel,
            planned.formal_abi,
        );
    }

    let vec8 = spec.width.is_multiple_of(8);
    let dot_regs = lay.m_tiles * lay.n_tiles * 4;
    let sum_regs = if lay.pack_heads { lay.n_tiles * 2 } else { dot_regs };
    let tid_cfg = ("%r_tid", lay.threads);

    let mut body: Vec<Line> = Vec::with_capacity(640);
    emit_indexer_prologue(&mut body, spec, lay, None, "L_ZERO_OUT");
    body.emit(Line::scalar(Alu::AndB32, "%r_lm_ar", [vreg_op("%r_lane"), imm(15)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_lm_ac", [vreg_op("%r_lane"), imm(4)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_lm_ac", [vreg_op("%r_lm_ac"), imm(4)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lm_br", [vreg_op("%r_lane"), imm(7)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_lm_bc", [vreg_op("%r_lane"), imm(3)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lm_bc", [vreg_op("%r_lm_bc"), imm(1)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_lm_bc", [vreg_op("%r_lm_bc"), imm(4)]));
    emit_div_rem_const(&mut body, "%r_mw", "%r_nw", "%r_warp", lay.n_warps);
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    for i in 0..sum_regs {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }

    let emit_relu_accum = |body: &mut Vec<Line>| {
        if lay.pack_heads {
            for nt in 0..lay.n_tiles {
                let d = nt * 4;
                let s = nt * 2;
                for j in 0..4 {
                    body.emit(Line::scalar(Alu::MaxNanF32, &format!("%f_d{}", d + j), [vreg_op(&format!("%f_d{}", d + j)), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
                body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(&format!("%f_d{d}")), vreg_op(&format!("%f_d{}", d + 2))]));
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_s{s}"), [vreg_op(&format!("%f_s{s}")), vreg_op("%f_tmp")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(&format!("%f_d{}", d + 1)), vreg_op(&format!("%f_d{}", d + 3))]));
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_s{}", s + 1), [vreg_op(&format!("%f_s{}", s + 1)), vreg_op("%f_tmp")]));
            }
        } else {
            for i in 0..dot_regs {
                body.emit(Line::scalar(Alu::MaxNanF32, &format!("%f_d{i}"), [vreg_op(&format!("%f_d{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_s{i}"), [vreg_op(&format!("%f_s{i}")), vreg_op(&format!("%f_d{i}"))]));
            }
        }
    };

    if lay.k_resident && lay.head_iters == 1 {
        body.emit(Line::scalar(Alu::MovU32, "%r_kbase", [imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_qbase", [imm(lay.q_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        emit_stage_k(&mut body, spec, lay, tid_cfg, "%r_kbase", None, None, "S0");
        emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase", "%r_h", None, "S0");
        if vec8 {
            cute::emit_cp_async_commit(&mut body);
            cute::emit_cp_async_wait(&mut body, 0);
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        for i in 0..dot_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_d{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        emit_mma_chunk(&mut body, spec, lay, "%r_qbase", "%r_kbase");
        emit_relu_accum(&mut body);
    } else if lay.k_resident {
        body.emit(Line::scalar(Alu::MovU32, "%r_kbase", [imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_qbase", [imm(lay.q_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        emit_stage_k(&mut body, spec, lay, tid_cfg, "%r_kbase", None, None, "K0");
        emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase", "%r_h", None, "P0");
        if vec8 {
            cute::emit_cp_async_commit(&mut body);
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_h_pf", [imm(lay.h_step.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_qbase_pf", [imm((lay.q_off + lay.q_stage_bytes) as u64)]));
        emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase_pf", "%r_h_pf", None, "P1");
        if vec8 {
            cute::emit_cp_async_commit(&mut body);
            cute::emit_cp_async_wait(&mut body, 1);
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::Label("L_HEAD_LOOP".into()));
        for i in 0..dot_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_d{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        emit_mma_chunk(&mut body, spec, lay, "%r_qbase", "%r_kbase");
        emit_relu_accum(&mut body);
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        if lay.head_iters > 2 {
            body.emit(Line::scalar(Alu::AddU32, "%r_h_pf", [vreg_op("%r_h"), imm((2 * lay.h_step) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf", [vreg_op("%r_h_pf"), imm(spec.heads as u64)]));
            body.emit(Line::guarded("%p_pf", true, Typed::Bra { target: "L_NO_HPF".into() }));
            emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase", "%r_h_pf", None, "PF");
            if vec8 {
                cute::emit_cp_async_commit(&mut body);
            }
            body.emit(Line::Label("L_NO_HPF".into()));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_h", [vreg_op("%r_h"), imm(lay.h_step.into())]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_h"), imm(spec.heads as u64)]));
        body.emit(Line::guarded("%p_loop", true, Typed::Bra { target: "L_HEAD_DONE".into() }));
        body.emit(Line::scalar(Alu::XorB32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), imm(lay.q_off.into())]));
        emit_indexer_prefetch_wait(&mut body, vec8, lay.head_iters > 2, "H");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::Bra { target: "L_HEAD_LOOP".into() }));
        body.emit(Line::Label("L_HEAD_DONE".into()));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [imm(0)]));
        if lay.head_iters > 1 {
            body.emit(Line::Label("L_HEAD_LOOP".into()));
        }
        for i in 0..dot_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_d{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_d0", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_kbase", [imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_qbase", [imm(lay.q_off.into())]));
        emit_stage_k(&mut body, spec, lay, tid_cfg, "%r_kbase", None, Some("%r_d0"), "D0");
        emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase", "%r_h", Some("%r_d0"), "D0");
        if vec8 {
            cute::emit_cp_async_commit(&mut body);
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_d_pf", [imm(lay.k_chunk.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_kbase_pf", [imm((lay.k_off + lay.k_stage_bytes) as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_qbase_pf", [imm((lay.q_off + lay.q_stage_bytes) as u64)]));
        emit_stage_k(&mut body, spec, lay, tid_cfg, "%r_kbase_pf", None, Some("%r_d_pf"), "D1");
        emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase_pf", "%r_h", Some("%r_d_pf"), "D1");
        if vec8 {
            cute::emit_cp_async_commit(&mut body);
            cute::emit_cp_async_wait(&mut body, 1);
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::Label("L_D_LOOP".into()));
        emit_mma_chunk(&mut body, spec, lay, "%r_qbase", "%r_kbase");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        if lay.d_pad > 2 * lay.k_chunk {
            body.emit(Line::scalar(Alu::AddU32, "%r_d_pf", [vreg_op("%r_d0"), imm((2 * lay.k_chunk) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf", [vreg_op("%r_d_pf"), imm(lay.d_pad.into())]));
            body.emit(Line::guarded("%p_pf", true, Typed::Bra { target: "L_NO_DPF".into() }));
            emit_stage_k(&mut body, spec, lay, tid_cfg, "%r_kbase", None, Some("%r_d_pf"), "DPF");
            emit_stage_q(&mut body, spec, lay, tid_cfg, "%r_qbase", "%r_h", Some("%r_d_pf"), "DPF");
            if vec8 {
                cute::emit_cp_async_commit(&mut body);
            }
            body.emit(Line::Label("L_NO_DPF".into()));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_d0", [vreg_op("%r_d0"), imm(lay.k_chunk.into())]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_d0"), imm(lay.d_pad.into())]));
        body.emit(Line::guarded("%p_loop", true, Typed::Bra { target: "L_D_DONE".into() }));
        body.emit(Line::scalar(Alu::XorB32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kbase", [vreg_op("%r_stage"), imm(lay.k_stage_bytes.into()), imm(lay.k_off.into())]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qbase", [vreg_op("%r_stage"), imm(lay.q_stage_bytes.into()), imm(lay.q_off.into())]));
        emit_indexer_prefetch_wait(&mut body, vec8, lay.d_pad > 2 * lay.k_chunk, "D");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::Bra { target: "L_D_LOOP".into() }));
        body.emit(Line::Label("L_D_DONE".into()));
        emit_relu_accum(&mut body);
        if lay.head_iters > 1 {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::AddU32, "%r_h", [vreg_op("%r_h"), imm(lay.h_step.into())]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_loop", [vreg_op("%r_h"), imm(spec.heads as u64)]));
            body.emit(Line::guarded("%p_loop", false, Typed::Bra { target: "L_HEAD_LOOP".into() }));
        }
    }

    body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_t4"), imm(1)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_nw"), imm((lay.n_tiles * 8) as u64), vreg_op("%r_col")]));
    if spec.chunk.is_multiple_of(2) {
        emit_ptr_aligned_pred(&mut body, "%rd_out", 8, "%p_align", "%r_lk");
    }
    if lay.pack_heads {
        for s in 0..sum_regs {
            for delta in [16u32, 8, 4] {
                body.emit(Line::scalar(Alu::MovB32, "%r_shfl", [vreg_op(&format!("%f_s{s}"))]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_shfl".into(), src: "%r_shfl".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_tmp", [vreg_op("%r_shfl")]));
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_s{s}"), [vreg_op(&format!("%f_s{s}")), vreg_op("%f_tmp")]));
            }
        }
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_out", [vreg_op("%r_grp"), imm(0)]));
        body.emit(Line::guarded("%p_out", false, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_col")]));
        emit_out_addr(&mut body, 1, spec.chunk, None, "%r_lk");
        emit_indexer_table139_row_stores(&mut body, spec, lay, None, lay.n_tiles, |nt| nt * 2, "P");
    } else {
        for mt in 0..lay.m_tiles {
            for r_half in 0..2u32 {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_mw"), imm((lay.m_tiles * 16) as u64), imm((mt * 16 + r_half * 8) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_grp")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_s0")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_row", [vreg_op("%r_row"), imm(spec.queries as u64)]));
                body.emit(Line::guarded("%p_row", true, Typed::Bra { target: format!("L_MR_DONE_{mt}_{r_half}") }));
                body.emit(Line::scalar(Alu::AddU32, "%r_lk", [vreg_op("%r_k0"), vreg_op("%r_col")]));
                emit_out_addr(&mut body, spec.queries, spec.chunk, Some("%r_row"), "%r_lk");
                emit_indexer_table139_row_stores(
                    &mut body,
                    spec,
                    lay,
                    None,
                    lay.n_tiles,
                    |nt| (mt * lay.n_tiles + nt) * 4 + r_half * 2,
                    &format!("G_{mt}_{r_half}"),
                );
                body.emit(Line::Label(format!("L_MR_DONE_{mt}_{r_half}")));
            }
        }
    }
    if spec.live.is_some() {
        body.emit(Line::instruction(Typed::Bra { target: "L_EXIT".into() }));
        emit_indexer_zero_out(&mut body, spec, lay, "L_EXIT");
    } else {
        body.emit(Line::Label("L_EXIT".into()));
        if spec.uses_pdl {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::instruction(Typed::LaunchDependents));
        }
        body.emit(Line::instruction(Typed::Ret));
    }

    let mut f32_regs: Vec<String> = vec!["%f_scale".into(), "%f_tmp".into(), "%f_out".into(), "%f_out1".into()];
    f32_regs.extend((0..dot_regs).map(|i| format!("%f_d{i}")));
    f32_regs.extend((0..sum_regs).map(|i| format!("%f_s{i}")));
    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_skip", "%p_in", "%p_ok", "%p_row", "%p_col", "%p_pg", "%p_out", "%p_align", "%p_loop", "%p_pf"],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_tid", "%r_warp", "%r_lane", "%r_mw", "%r_nw", "%r_grp", "%r_t4", "%r_batch", "%r_qblk",
                "%r_kblk", "%r_s0", "%r_k0", "%r_off", "%r_live", "%r_idx", "%r_r", "%r_c", "%r_k", "%r_col", "%r_pg",
                "%r_ipg", "%r_h", "%r_h_pf", "%r_d0", "%r_d_pf", "%r_stage", "%r_kbase", "%r_qbase", "%r_kbase_pf",
                "%r_qbase_pf", "%r_src", "%r_smem", "%r_sm_r", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1",
                "%r_shfl", "%r_valid", "%r_v0", "%r_v1", "%r_row", "%r_lk", "%r_lm_ar", "%r_lm_ac", "%r_lm_br", "%r_lm_bc",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B64,
            &[
                "%rd_q", "%rd_k", "%rd_tbl", "%rd_live", "%rd_off_p", "%rd_out", "%rd_ptr", "%rd_tmp", "%rd_off64",
                "%rd_live64", "%rd_key64", "%rd_base64", "%rd_row64",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_regs },
    ];
    if !vec8 {
        reg_decls.push(PtxRegDecl::named(PtxType::U16, &["%h_v"]));
    }
    let kernel = block_kernel(
        planned.kernel_name, planned.params, [lay.threads, 1, 1],
        (None, None), Some("smem".into()),
        reg_decls, body.into(),
    );
    certify_kernel(Emitter::AttentionForward, eff_facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::numbers::{self, Argument, TensorMap};
    use crate::codegen::semantics::{self, BF16, F16, F32, Rounding, Swizzle};
    use crate::codegen::tma::TmaSwizzle;

    fn q_arg(emitted: &GeneratedKernel, spec: IndexerScoresSpec) -> (&'static str, Argument) {
        if let Some(exp) = emitted.formal_abi.tma_expectations.first() {
            let swizzle = match exp.swizzle {
                TmaSwizzle::None => Swizzle::None,
                TmaSwizzle::B32 => Swizzle::B32,
                TmaSwizzle::B64 => Swizzle::B64,
                TmaSwizzle::B128 => Swizzle::B128,
                other => panic!("unexpected TMA swizzle {other:?}"),
            };
            let s0 = u64::from(spec.width) * 2;
            let s1 = s0 * u64::from(spec.heads);
            let s2 = s1 * u64::from(spec.queries);
            (
                "tmap_q",
                Argument::Map(TensorMap {
                    buffer: 0,
                    rank: 4,
                    global_dims: [spec.width, spec.heads, spec.queries, spec.rows],
                    box_dims: [exp.box_dim[0], exp.box_dim[1], exp.box_dim[2], exp.box_dim[3]],
                    strides_bytes: [s0, s1, s2],
                    element_bytes: 2,
                    data_type: exp.data_type,
                    writable: false,
                    swizzle,
                }),
            )
        } else {
            ("p_q", Argument::Buffer { buffer: 0, first: 0 })
        }
    }

    fn to_narrow_bytes(vals: &[f32], dtype: MmaDType) -> (Vec<u8>, Vec<f64>) {
        let fmt = if dtype == MmaDType::Bf16 { BF16 } else { F16 };
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        let mut rounded = Vec::with_capacity(vals.len());
        for &v in vals {
            let bits = semantics::convert(F32, fmt, Rounding::Nearest, false, u64::from(v.to_bits())) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
            let back = semantics::convert(fmt, F32, Rounding::Nearest, false, u64::from(bits)) as u32;
            rounded.push(f64::from(f32::from_bits(back)));
        }
        (bytes, rounded)
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn indexer_scores_dense_paged_decode_unaligned_and_streaming_match_f64() {
        let sel_of = |backend, block_m, block_k, k_chunk| {
            Some(IndexerSelectedLayout { backend, block_m, block_k, k_chunk, k_resident: true })
        };
        let cases = [
            // Dense BF16 prefill with live skip + chunk < total_keys + per-row offsets (incl. negative & live skip).
            ("dense_bf16_live_off", TargetSm::Sm100a, MmaDType::Bf16, 3u32, 20u32, 4u32, 32u32, 160u32, 140u32, None, true, &[-2i32, 12, 155][..], sel_of(IndexerBackend::MmaSync, 32, 64, 32)),
            // Native Blackwell `tcgen05` K-resident (`S=72`, `H=4`, `D=128`, B128 atom-major swizzle, live + per-row offsets).
            ("tc5_bf16_kres_d128_h4", TargetSm::Sm103a, MmaDType::Bf16, 3, 72, 4, 128, 160, 140, None, true, &[-1, 6, 155], sel_of(IndexerBackend::BlackwellTcgen05, 128, 128, 128)),
            // Native Blackwell `tcgen05` single-head (`H=1`, `D=64`, chunk not multiple of 4 -> scalar epilogue).
            ("tc5_f16_kres_d64_h1", TargetSm::Sm100a, MmaDType::F16, 1, 64, 1, 64, 70, 67, None, false, &[], None),
            // Native Blackwell `tcgen05` 2-stage streaming (`D=528`, TMA Q + paged pool, per-row offsets).
            ("tc5_bf16_stream_d528_pg", TargetSm::Sm103a, MmaDType::Bf16, 2, 64, 3, 528, 80, 72, Some((2u32, 16u32)), true, &[4, 18], None),
            // Native Blackwell `tcgen05` unaligned width (`D=20`, non-TMA zero-padded `u16` staging).
            ("tc5_bf16_unaligned_d20", TargetSm::Sm103a, MmaDType::Bf16, 1, 64, 2, 20, 40, 40, None, false, &[], None),
            // Native Hopper `wgmma` K-resident (`S=72`, `H=4`, `D=128`, 2 consumer WGs, paged pool, per-row offsets).
            ("wgmma_bf16_kres_d128_pg", TargetSm::Sm90a, MmaDType::Bf16, 2, 72, 4, 128, 144, 136, Some((4, 32)), true, &[4, 18], sel_of(IndexerBackend::HopperWgmma, 128, 128, 128)),
            // Native Hopper `wgmma` single-head + streaming (`D=528`, `H=2`).
            ("wgmma_f16_stream_d528_h2", TargetSm::Sm90a, MmaDType::F16, 1, 64, 2, 528, 70, 68, None, false, &[], None),
            // Head-packed F16 decode (S=1, H=6 <= 16) over paged pool (`size % per == 0`, per=2, size=32 -> 16 entries/page), per-row offsets.
            ("decode_f16_paged_h6", TargetSm::Sm90a, MmaDType::F16, 3, 1, 6, 32, 72, 64, Some((2u32, 32u32)), true, &[-2, 4, 70], sel_of(IndexerBackend::MmaSync, 16, 64, 32)),
            // Head-packed BF16 decode with H=20 (> 16, 2-stage Q ring) + boundary-split pow2 page (`per=6, size=16`, 3 entries/page) + unaligned D=20.
            ("decode_bf16_h20_d20_split_pow2", TargetSm::Sm80, MmaDType::Bf16, 1, 1, 20, 20, 48, 40, Some((6, 16)), false, &[], None),
            // Boundary-split non-pow2 page (`per=4, size=15`, 4 entries/page -> exercises 64-bit `div.u64`/`rem.u64` + `shr.u32`), broadcast offset.
            ("decode_bf16_split_nonpow2", TargetSm::Sm100a, MmaDType::Bf16, 2, 1, 4, 32, 30, 30, Some((4, 15)), true, &[3], None),
            // QSA `D=320, H=16` on `Sm103a`: K-resident beats streaming with no artificial width cap.
            ("qsa_bf16_d320_h16", TargetSm::Sm103a, MmaDType::Bf16, 1, 2, 16, 320, 16, 16, None, false, &[], None),
            // Hardware SMEM exhaustion on `Sm89` (`101,376 B`, `D=528`): falls back to 2-stage streaming cleanly.
            ("stream_bf16_d528_l4", TargetSm::Sm89, MmaDType::Bf16, 1, 4, 2, 528, 66, 66, None, false, &[], None),
            // Dense S32 negative broadcast offset (`offset=-1, chunk=2`): column 0 must score exact 0.0, column 1 reads key 0.
            ("dense_bf16_neg_off", TargetSm::Sm100a, MmaDType::Bf16, 1, 2, 2, 16, 4, 2, None, false, &[-1], None),
            // Odd-chunk `MmaSync` with live-skipped row (exercises scalar zero-out and scalar Table-139 epilogue).
            ("dense_bf16_odd_chunk", TargetSm::Sm80, MmaDType::Bf16, 2, 16, 2, 16, 20, 15, None, true, &[0, 18], None),
        ];
        for &(tag, sm, dtype, rows, queries, heads, width, total_keys, chunk, page_cfg, has_live, offsets, explicit_sel) in &cases {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let paged = page_cfg.map(|(per, size)| {
                let page_size = size.div_ceil(per);
                let max_pages = (total_keys * per).div_ceil(size);
                IndexerPages { num_pages: rows * max_pages + 1, page_size, max_pages, per, size, table_kind: IndexerIntKind::S32 }
            });
            let offset_spec = match offsets.len() {
                0 => None,
                1 => Some(IndexerOffset::broadcast(IndexerIntKind::S32)),
                n if n == rows as usize => Some(IndexerOffset::per_row(IndexerIntKind::S32)),
                n => panic!("{tag}: unexpected offsets len {n} for rows={rows}"),
            };
            let spec = IndexerScoresSpec::new(
                sm,
                dtype,
                (rows, queries, heads, width),
                (total_keys, chunk),
                paged,
                (has_live.then_some(IndexerIntKind::S32), offset_spec, false),
            );
            let emitted = emit_indexer_scores_ptx_with_facts(spec, facts)
                .unwrap_or_else(|e| panic!("{tag}: {e:?}"));
            assert_eq!(
                emitted.formal_abi.starts.rets[0], 4,
                "{tag}: F32 output must accept 4-byte-aligned views"
            );

            let q_raw: Vec<f32> = (0..(rows * queries * heads * width) as usize)
                .map(|i| (((i * 29 + 3) % 19) as f32 - 9.0) * 0.125)
                .collect();
            let (q_bytes, q64) = to_narrow_bytes(&q_raw, dtype);
            let scale = 0.25f32;
            let live: Vec<i32> = (0..rows as usize)
                .map(|b| if b == 0 { 10 } else { (total_keys - 5) as i32 })
                .collect();

            let mut buffers = vec![q_bytes];
            let mut args: Vec<(&str, Argument)> = vec![q_arg(&emitted, spec)];
            let k64: Vec<f64>;
            if let Some(p) = paged {
                let pool_raw: Vec<f32> = (0..(p.num_pages * p.page_size * width) as usize)
                    .map(|i| (((i * 19 + 7) % 17) as f32 - 8.0) * 0.125)
                    .collect();
                let (pool_bytes, pool64) = to_narrow_bytes(&pool_raw, dtype);
                let mut table = vec![0i32; (rows * p.max_pages) as usize];
                for b in 0..rows as usize {
                    for c in 0..p.max_pages as usize {
                        table[b * p.max_pages as usize + c] =
                            ((b * p.max_pages as usize + (p.max_pages as usize - 1 - c)) as i32) + 1;
                    }
                }
                let mut dense_k64 = vec![0.0f64; (rows * total_keys * width) as usize];
                for b in 0..rows as usize {
                    for t in 0..total_keys as usize {
                        let owning = t * p.per as usize + p.per as usize - 1;
                        let col = owning / p.size as usize;
                        let ipg = (owning % p.size as usize) / p.per as usize;
                        let pg = table[b * p.max_pages as usize + col] as usize;
                        for d in 0..width as usize {
                            dense_k64[(b * total_keys as usize + t) * width as usize + d] =
                                pool64[(pg * p.page_size as usize + ipg) * width as usize + d];
                        }
                    }
                }
                k64 = dense_k64;
                args.push(("p_k", Argument::Buffer { buffer: buffers.len(), first: 0 }));
                buffers.push(pool_bytes);
                args.push(("p_table", Argument::Buffer { buffer: buffers.len(), first: 0 }));
                buffers.push(i32_bytes(&table));
            } else {
                let k_raw: Vec<f32> = (0..(rows * total_keys * width) as usize)
                    .map(|i| (((i * 17 + 7) % 15) as f32 - 7.0) * 0.125)
                    .collect();
                let (k_bytes, dk64) = to_narrow_bytes(&k_raw, dtype);
                k64 = dk64;
                args.push(("p_k", Argument::Buffer { buffer: buffers.len(), first: 0 }));
                buffers.push(k_bytes);
            }
            if has_live {
                args.push(("p_live", Argument::Buffer { buffer: buffers.len(), first: 0 }));
                buffers.push(i32_bytes(&live));
            }
            if !offsets.is_empty() {
                args.push(("p_offset", Argument::Buffer { buffer: buffers.len(), first: 0 }));
                buffers.push(i32_bytes(offsets));
            }
            let out_idx = buffers.len();
            let out_bytes = (rows * queries * chunk * 4) as usize;
            let sel_emitted = explicit_sel.map(|sel| {
                let sk = emit_indexer_scores_ptx_for_selection(spec, facts, sel)
                    .unwrap_or_else(|e| panic!("{tag} ({sel:?}): {e:?}"));
                assert_eq!(
                    sk.formal_abi.starts.rets[0], 4,
                    "{tag} ({sel:?}): F32 output must accept 4-byte-aligned views"
                );
                sk
            });
            let mut runs: Vec<(&GeneratedKernel, usize)> = vec![(&emitted, 0)];
            if let Some(ref sk) = sel_emitted {
                runs.push((sk, 4));
                runs.push((sk, 8));
            }
            for (run_kernel, first) in runs {
                let mut run_args = args.clone();
                run_args[0] = q_arg(run_kernel, spec);
                let mut run_bufs = buffers.clone();
                run_args.push(("p_out", Argument::Buffer { buffer: out_idx, first }));
                run_bufs.push(vec![0xabu8; first + out_bytes]);
                run_args.push(("scale", Argument::Word(u64::from(scale.to_bits()))));

                let outcome = numbers::launch(run_kernel, &run_args, run_bufs)
                    .unwrap_or_else(|e| panic!("{tag} (first={first}): {e}"));
                assert!(
                    outcome.buffers[out_idx][..first].iter().all(|&b| b == 0xab),
                    "{tag} (first={first}): leading {first} sentinel bytes must stay untouched"
                );
                let got: Vec<f32> = outcome.buffers[out_idx][first..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();

                for b in 0..rows as usize {
                    let row_off = match offsets.len() {
                        0 => 0i64,
                        1 => i64::from(offsets[0]),
                        _ => i64::from(offsets[b]),
                    };
                    for s in 0..queries as usize {
                        for lk in 0..chunk as usize {
                            let key = row_off + lk as i64;
                            let within = key >= 0
                                && key < i64::from(total_keys)
                                && (!has_live || key < i64::from(live[b]));
                            let mut acc = 0.0f64;
                            if within {
                                let ku = key as usize;
                                for h in 0..heads as usize {
                                    let mut dot = 0.0f64;
                                    for d in 0..width as usize {
                                        let qv = q64[(((b * queries as usize + s) * heads as usize + h) * width as usize) + d];
                                        let kv = k64[(b * total_keys as usize + ku) * width as usize + d];
                                        dot += qv * kv;
                                    }
                                    if dot > 0.0 {
                                        acc += dot;
                                    }
                                }
                                acc *= f64::from(scale);
                            }
                            let actual = got[(b * queries as usize + s) * chunk as usize + lk];
                            if !within {
                                assert_eq!(
                                    actual, 0.0,
                                    "{tag} (first={first}): out-of-bounds b={b} s={s} lk={lk} must be exact 0.0"
                                );
                            } else {
                                let err = (f64::from(actual) - acc).abs();
                                assert!(
                                    err <= 1e-4 * acc.abs().max(1.0),
                                    "{tag} (first={first}): b={b} s={s} lk={lk} got {actual} want {acc}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Native backend selection: saturated QSA `S=32768, H=8, K=8192, D=128` selects `BlackwellTcgen05Tmem`
        // (`128x128`) on `Sm100a`/`Sm103a` and `HopperWgmmaTma` (`128x128`) on `Sm90a`.
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (sm, facts, want_fam, want_min_ctas) in [
            (TargetSm::Sm90a, sm90, ProductPath::Wgmma, 1u32),
            (TargetSm::Sm100a, sm100, ProductPath::Tcgen05, 2u32),
            (TargetSm::Sm103a, sm103, ProductPath::Tcgen05, 2u32),
        ] {
            let qsa_long = IndexerScoresSpec::new(sm, MmaDType::Bf16, (1, 32_768, 8, 128), (8_192, 8_192), None, (None, None, false));
            let lay = qsa_long.layout(facts).unwrap();
            let lp = plan_indexer_scores_with_facts(qsa_long, facts).unwrap().launch_plan;
            assert_eq!(lp.family, want_fam, "{sm}: expected {want_fam:?}, got {lp:?}");
            assert_eq!((lp.block_q, lp.block_kv), (128, 128), "{sm}: expected 128x128, got {lp:?}");
            assert_eq!(indexer_cta_resident(lay, &facts), want_min_ctas, "{sm}: pricing residency mismatch");
            let em = emit_indexer_scores_ptx_with_facts(qsa_long, facts).unwrap();
            assert_eq!(
                em.module.kernels[0].directives.minnctapersm,
                Some(want_min_ctas),
                "{sm}: emitted .minnctapersm must match derived residency"
            );
        }
        // Tighter supplied `smem_per_sm` drops both pricing residency and `.minnctapersm` together.
        let tight_sm103 = NvidiaTargetFacts { smem_per_sm: 150 * 1024, ..sm103 };
        let qsa_tight = IndexerScoresSpec::new(TargetSm::Sm103a, MmaDType::Bf16, (1, 32_768, 8, 128), (8_192, 8_192), None, (None, None, false));
        let tight_lay = qsa_tight.layout(tight_sm103).unwrap();
        let tight_em = emit_indexer_scores_ptx_with_facts(qsa_tight, tight_sm103).unwrap();
        assert_eq!(indexer_cta_resident(tight_lay, &tight_sm103), 1);
        assert_eq!(tight_em.module.kernels[0].directives.minnctapersm, Some(1));
        // Hopper `M=64` (`128*(40+256) = 37,888` regs/CTA) also stays `.minnctapersm 1`.
        let h100_m64 = IndexerScoresSpec::new(TargetSm::Sm90a, MmaDType::Bf16, (1, 64, 8, 128), (1_024, 1_024), None, (None, None, false));
        let h100_m64_em = emit_indexer_scores_ptx_with_facts(h100_m64, sm90).unwrap();
        assert_eq!(h100_m64_em.module.kernels[0].directives.minnctapersm, Some(1));

        // Behavioral high-bit U32 (`offset=0xffff_ffff` must NOT wrap to -1; `live=0xffff_ffff` must NOT skip)
        // and out-of-range page IDs (`-1` and `num_pages` must mask to exact 0.0 without OOB reads).
        let (q_bytes, q64) = to_narrow_bytes(&[1.0f32; 16], MmaDType::Bf16);
        let (_, k64) = to_narrow_bytes(&[2.0f32; 32], MmaDType::Bf16);
        let u32_off_spec = IndexerScoresSpec::new(
            TargetSm::Sm100a,
            MmaDType::Bf16,
            (2, 1, 1, 16),
            (2, 2),
            None,
            (Some(IndexerIntKind::U32), Some(IndexerOffset::per_row(IndexerIntKind::U32)), false),
        );
        let u32_em = emit_indexer_scores_ptx_with_facts(u32_off_spec, sm100).unwrap();
        let (q2_bytes, _) = to_narrow_bytes(&[1.0f32; 32], MmaDType::Bf16);
        let (k2_bytes, _) = to_narrow_bytes(&[2.0f32; 64], MmaDType::Bf16);
        let u32_args = [
            q_arg(&u32_em, u32_off_spec),
            ("p_k", Argument::Buffer { buffer: 1, first: 0 }),
            ("p_live", Argument::Buffer { buffer: 2, first: 0 }),
            ("p_offset", Argument::Buffer { buffer: 3, first: 0 }),
            ("p_out", Argument::Buffer { buffer: 4, first: 0 }),
            ("scale", Argument::Word(u64::from(1.0f32.to_bits()))),
        ];
        let mut live_u32 = Vec::with_capacity(8);
        live_u32.extend_from_slice(&u32::MAX.to_le_bytes());
        live_u32.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut off_u32 = Vec::with_capacity(8);
        off_u32.extend_from_slice(&0u32.to_le_bytes());
        off_u32.extend_from_slice(&u32::MAX.to_le_bytes());
        let u32_res = numbers::launch(
            &u32_em,
            &u32_args,
            vec![q2_bytes, k2_bytes, live_u32, off_u32, vec![0xabu8; 16]],
        )
        .unwrap();
        let u32_got: Vec<f32> = u32_res.buffers[4].as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
        let dot_want: f32 = (0..16).map(|d| (q64[d] * k64[d]) as f32).sum();
        assert_eq!(u32_got, vec![dot_want, dot_want, 0.0, 0.0], "per-row U32 live/offset=0xffffffff must keep row 0 and mask row 1");

        let (pool_bytes, _) = to_narrow_bytes(&[2.0f32; 4 * 16], MmaDType::Bf16);
        for table_kind in [IndexerIntKind::S32, IndexerIntKind::U32] {
            let pg_spec = IndexerScoresSpec::new(
                TargetSm::Sm100a,
                MmaDType::Bf16,
                (1, 1, 1, 16),
                (12, 12),
                Some(IndexerPages { num_pages: 1, page_size: 4, max_pages: 3, per: 1, size: 4, table_kind }),
                (Some(table_kind), Some(IndexerOffset::broadcast(table_kind)), false),
            );
            let pg_em = emit_indexer_scores_ptx_with_facts(pg_spec, sm100).unwrap();
            let pg_args = [
                q_arg(&pg_em, pg_spec),
                ("p_k", Argument::Buffer { buffer: 1, first: 0 }),
                ("p_table", Argument::Buffer { buffer: 2, first: 0 }),
                ("p_live", Argument::Buffer { buffer: 3, first: 0 }),
                ("p_offset", Argument::Buffer { buffer: 4, first: 0 }),
                ("p_out", Argument::Buffer { buffer: 5, first: 0 }),
                ("scale", Argument::Word(u64::from(1.0f32.to_bits()))),
            ];
            let pg_out = numbers::launch(
                &pg_em,
                &pg_args,
                vec![
                    q_bytes.clone(),
                    pool_bytes.clone(),
                    i32_bytes(&[-1, 0, 1]),
                    i32_bytes(&[12]),
                    i32_bytes(&[0]),
                    vec![0xabu8; 12 * 4],
                ],
            )
            .unwrap();
            let pg_got: Vec<f32> = pg_out.buffers[5].as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
            assert_eq!(&pg_got[0..4], &[0.0; 4], "{table_kind:?}: 0xffffffff/-1 page id must score 0.0");
            assert_eq!(&pg_got[4..8], &[dot_want; 4], "{table_kind:?}: valid page 0 must compute exact score");
            assert_eq!(&pg_got[8..12], &[0.0; 4], "{table_kind:?}: page id == num_pages must score 0.0");
        }

        // NaN propagation through `max.NaN.f32` ReLU on `pack_heads`, `mma.sync`, `wgmma`, and `tcgen05` paths,
        // while masked/out-of-bounds positions (`offset=-1` col 0 and `>= live` cols) remain exact 0.0.
        for &(sm, facts, queries, heads) in &[
            (TargetSm::Sm100a, sm100, 1u32, 4u32),
            (TargetSm::Sm100a, sm100, 2, 2),
            (TargetSm::Sm103a, sm103, 64, 2),
            (TargetSm::Sm90a, sm90, 64, 2),
        ] {
            let mut q_vals = vec![1.0f32; (queries * heads * 16) as usize];
            q_vals[0] = f32::NAN;
            let (q_nan_bytes, _) = to_narrow_bytes(&q_vals, MmaDType::Bf16);
            let (k_fin_bytes, _) = to_narrow_bytes(&[1.0f32; 4 * 16], MmaDType::Bf16);
            let nan_spec = IndexerScoresSpec::new(
                sm,
                MmaDType::Bf16,
                (1, queries, heads, 16),
                (4, 4),
                None,
                (Some(IndexerIntKind::S32), Some(IndexerOffset::broadcast(IndexerIntKind::S32)), false),
            );
            let nan_em = emit_indexer_scores_ptx_with_facts(nan_spec, facts).unwrap();
            let nan_args = [
                q_arg(&nan_em, nan_spec),
                ("p_k", Argument::Buffer { buffer: 1, first: 0 }),
                ("p_live", Argument::Buffer { buffer: 2, first: 0 }),
                ("p_offset", Argument::Buffer { buffer: 3, first: 0 }),
                ("p_out", Argument::Buffer { buffer: 4, first: 0 }),
                ("scale", Argument::Word(u64::from(1.0f32.to_bits()))),
            ];
            let nan_out = numbers::launch(
                &nan_em,
                &nan_args,
                vec![
                    q_nan_bytes,
                    k_fin_bytes,
                    i32_bytes(&[2]),
                    i32_bytes(&[-1]),
                    vec![0xabu8; (queries * 4 * 4) as usize],
                ],
            )
            .unwrap();
            let got: Vec<f32> = nan_out.buffers[4].as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
            assert_eq!(got[0], 0.0, "{sm} S={queries} H={heads}: negative absolute key must mask to exact 0.0");
            assert!(got[1].is_nan() && got[2].is_nan(), "{sm} S={queries} H={heads}: valid keys must propagate NaN through ReLU: {:?}", &got[..4]);
            assert_eq!(got[3], 0.0, "{sm} S={queries} H={heads}: past-live key must mask to exact 0.0");
        }

        // Layout ranking checks (no artificial width caps): QSA `D=320, H=16` competes K-resident on `Sm103a`,
        // while `D=528` on `Sm89` (`101,376 B`) selects 2-stage streaming purely from hardware SMEM exhaustion.
        for queries in [1u32, 16, 64] {
            let qsa_spec = IndexerScoresSpec::new(
                TargetSm::Sm103a,
                MmaDType::Bf16,
                (2, queries, 16, 320),
                (1024, 1024),
                None,
                (None, None, false),
            );
            let lay = qsa_spec.layout(sm103).expect("Sm103a D=320 H=16 must plan");
            assert!(lay.k_resident, "Sm103a D=320 H=16 S={queries} must select K-resident (smem={})", lay.smem_bytes);
            assert!(lay.smem_bytes <= sm103.max_smem_bytes);
        }
        let sm89 = NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap();
        let stream_spec = IndexerScoresSpec::new(
            TargetSm::Sm89,
            MmaDType::Bf16,
            (1, 4, 2, 528),
            (66, 66),
            None,
            (None, None, false),
        );
        let stream_lay = stream_spec.layout(sm89).expect("Sm89 D=528 must fall back to streaming");
        assert!(!stream_lay.k_resident && stream_lay.smem_bytes <= sm89.max_smem_bytes);

        for paged in [None, Some(IndexerPages { num_pages: 8, page_size: 16, max_pages: 4, per: 1, size: 16, table_kind: IndexerIntKind::S32 })] {
            let low_smem = IndexerScoresSpec::new(
                TargetSm::Sm89,
                MmaDType::Bf16,
                (1, 64, 2, 256),
                (64, 64),
                paged,
                (None, None, false),
            );
            let planned = plan_indexer_scores_with_facts(low_smem, sm89).expect("L4 D=256 must fit <= 101376 B");
            assert!(planned.formal_abi.smem_bytes <= sm89.max_smem_bytes);
            assert!(emit_indexer_scores_ptx_with_facts(low_smem, sm89).is_ok());
        }
        let big_b = IndexerScoresSpec::new(
            TargetSm::Sm100a,
            MmaDType::Bf16,
            (65_536, 1, 1, 16),
            (1, 1),
            None,
            (None, None, false),
        );
        let big_plan = plan_indexer_scores_with_facts(big_b, sm100).expect("B=65536 must be accepted via BatchFirst");
        assert_eq!(big_plan.formal_abi.grid_rules, [GridDimRule::Fixed(65_536), GridDimRule::Fixed(1), GridDimRule::Fixed(1)]);
        assert!(emit_indexer_scores_ptx_with_facts(big_b, sm100).is_ok());

        let big_q = IndexerScoresSpec::new(
            TargetSm::Sm100a,
            MmaDType::Bf16,
            (1, 9_000_000, 1, 16),
            (16, 16),
            None,
            (None, None, false),
        );
        let qfirst_plan = plan_indexer_scores_with_facts(big_q, sm100).expect("q_tiles>65535 must use QFirst");
        let q_tiles = 9_000_000u32.div_ceil(qfirst_plan.launch_plan.block_q);
        assert!(q_tiles > CUDA_MAX_GRID_YZ, "q_tiles={q_tiles} must exceed 65535 to exercise GridAxisX::Queries");
        assert_eq!(
            qfirst_plan.formal_abi.grid_rules,
            [GridDimRule::Fixed(q_tiles), GridDimRule::Fixed(1), GridDimRule::Fixed(1)]
        );
        assert!(emit_indexer_scores_ptx_with_facts(big_q, sm100).is_ok());
    }
}
