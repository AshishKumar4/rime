//! Lightning indexer scores on GPU (`rime.indexer_scores`): `scale * sum_{h=0..H-1} relu(query[:, :, h] @ keys^T)`
//! `[B, S, chunk]` in FP32 from 16-bit (`bf16`/`f16`) queries `[B, S, H, D]` and dense `[B, T, D]` or paged
//! `(pool [P, page_size, D], table [B, max_pages])` keys, `#![forbid(unsafe_code)]`.
//!
//! Keeps all head agreements in FP32 accumulators (never materializing `[B, S, H, chunk]` in HBM), ranks all
//! hardware-feasible K-resident and 2-stage streaming `(K, Q)` `cp.async.cg` + `mma.sync.aligned.m16n8k16` layouts
//! by target residency and reuse, falls back to exact zero-padded `u16` staging for arbitrary unaligned `D >= 1`,
//! packs up to 16 heads into `M = 16` on single-token decode (`S == 1`), propagates NaNs through `max.NaN.f32` ReLU,
//! and fast-skips key blocks past `live[b]`.

use std::num::NonZeroU32;

use rime_cute::SmemStorage;
use rime_facts::TargetSm;
use rime_facts::work::{Chain, PricedTarget, launch_seconds};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::attention::decode::{PlannedAttentionKernel, legalize_attention_request};
use crate::codegen::attention::plan::{AttentionLaunchPlan, AttentionPlanError, CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cost;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, SwizzleMode,
    align_up,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::ratchet::Emitter;
use crate::codegen::tma::BufferDType;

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

    const fn widen_to_s64(self) -> &'static str {
        match self {
            Self::S32 => "cvt.s64.s32",
            Self::U32 => "cvt.u64.u32",
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::S32 => "s",
            Self::U32 => "u",
        }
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
    pub offset: Option<IndexerIntKind>,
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

#[derive(Debug, Clone, Copy)]
struct IndexerLayout {
    pack_heads: bool,
    block_m: u32,
    block_k: u32,
    d_pad: u32,
    k_chunk: u32,
    k_resident: bool,
    h_step: u32,
    head_iters: u32,
    n_warps: u32,
    threads: u32,
    m_tiles: u32,
    n_tiles: u32,
    stride_bytes: u32,
    k_stage_bytes: u32,
    q_stage_bytes: u32,
    k_off: u32,
    q_off: u32,
    valid_off: u32,
    meta0_off: u32,
    meta1_off: u32,
    smem_bytes: u32,
    grid_axis_x: GridAxisX,
    grid: [u32; 3],
}

impl IndexerScoresSpec {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        target_sm: TargetSm,
        dtype: MmaDType,
        (rows, queries, heads, width): (u32, u32, u32, u32),
        (total_keys, chunk): (u32, u32),
        paged: Option<IndexerPages>,
        (live, offset, uses_pdl): (Option<IndexerIntKind>, Option<IndexerIntKind>, bool),
    ) -> Self {
        Self { target_sm, dtype, rows, queries, heads, width, total_keys, chunk, paged, live, offset, uses_pdl }
    }

    fn try_layout_candidate(
        self,
        (pack_heads, h_step, head_iters): (bool, u32, u32),
        (block_m, block_k, k_chunk, k_resident, d_pad): (u32, u32, u32, bool, u32),
    ) -> Result<IndexerLayout, AttentionPlanError> {
        let (m_warps, n_warps) = match (block_m, block_k) {
            (16, _) => (1u32, 4u32),
            (_, 128) => (2u32, 4u32),
            (_, 64) => (2u32, 2u32),
            _ => return Err(AttentionPlanError::TileUnsupportedOnFamily),
        };
        let threads = m_warps * n_warps * 32;
        let m_tiles = (block_m / m_warps) / 16;
        let n_tiles = (block_k / n_warps) / 8;
        // Odd multiple of 16 bytes (`+8` 16-bit elements = `+16 B`) avoids bank conflicts on `ldmatrix` and `cp.async.cg`.
        let stride_bytes = (k_chunk + 8) * 2;
        let k_stage_bytes = align_up(block_k * stride_bytes, 16);
        let q_stage_bytes = align_up(block_m * stride_bytes, 16);
        let k_stages = if k_resident { 1u32 } else { 2u32 };
        let q_stages = if !k_resident || head_iters > 1 { 2u32 } else { 1u32 };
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
        let smem_bytes = sm.bytes();
        let q_tiles = if pack_heads { 1 } else { self.queries.div_ceil(block_m) };
        let k_tiles = self.chunk.div_ceil(block_k);
        let (grid_axis_x, grid) = if k_tiles <= CUDA_MAX_GRID_X
            && q_tiles <= CUDA_MAX_GRID_YZ
            && self.rows <= CUDA_MAX_GRID_YZ
        {
            (GridAxisX::Keys, [k_tiles, q_tiles, self.rows])
        } else if q_tiles <= CUDA_MAX_GRID_X
            && k_tiles <= CUDA_MAX_GRID_YZ
            && self.rows <= CUDA_MAX_GRID_YZ
        {
            (GridAxisX::Queries, [q_tiles, k_tiles, self.rows])
        } else if self.rows <= CUDA_MAX_GRID_X
            && q_tiles <= CUDA_MAX_GRID_YZ
            && k_tiles <= CUDA_MAX_GRID_YZ
        {
            (GridAxisX::Batch, [self.rows, q_tiles, k_tiles])
        } else {
            return Err(AttentionPlanError::InvalidDimensions);
        };
        Ok(IndexerLayout {
            pack_heads,
            block_m,
            block_k,
            d_pad,
            k_chunk,
            k_resident,
            h_step,
            head_iters,
            n_warps,
            threads,
            m_tiles,
            n_tiles,
            stride_bytes,
            k_stage_bytes,
            q_stage_bytes,
            k_off,
            q_off,
            valid_off,
            meta0_off,
            meta1_off,
            smem_bytes,
            grid_axis_x,
            grid,
        })
    }

    fn layout(self, facts: NvidiaTargetFacts) -> Result<IndexerLayout, AttentionPlanError> {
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
        let pref_m = if pack_heads || self.queries <= 16 {
            16u32
        } else if self.queries <= 32 {
            32u32
        } else {
            64u32
        };
        let m_ladder: &[u32] = match pref_m {
            64 => &[64, 32, 16],
            32 => &[32, 16],
            _ => &[16],
        };
        // Generate all K-resident and 2-stage 64-col streaming candidates with no width cap, filter by
        // hardware SMEM and thread limits, and rank feasible layouts by target residency and reuse.
        let mut candidates: Vec<(u32, u32, u32, bool, u32)> = Vec::new();
        for &bk in &[128u32, 64] {
            for &bm in m_ladder {
                candidates.push((bm, bk, d_pad_16, true, d_pad_16));
            }
        }
        let d_pad_64 = align_up(self.width, 64);
        if d_pad_64 >= 128 && d_pad_64 >= self.width {
            for &bk in &[128u32, 64] {
                for &bm in m_ladder {
                    candidates.push((bm, bk, 64, false, d_pad_64));
                }
            }
        }
        let mut feasible: Vec<IndexerLayout> = Vec::new();
        let mut last_err = AttentionPlanError::SmemBudgetExceeded;
        for cand in candidates {
            match self.try_layout_candidate((pack_heads, h_step, head_iters), cand) {
                Ok(lay) if lay.smem_bytes <= facts.max_smem_bytes && lay.threads <= facts.max_threads_per_block => {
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
                    .and_then(|p| indexer_layout_seconds(self, lay, &facts, p))
                    .unwrap_or(f64::INFINITY);
                (lay, secs)
            })
            .min_by(|(a, sa), (b, sb)| {
                sa.total_cmp(sb)
                    .then_with(|| b.k_resident.cmp(&a.k_resident))
                    .then_with(|| b.block_k.cmp(&a.block_k))
                    .then_with(|| b.block_m.cmp(&a.block_m))
                    .then_with(|| a.smem_bytes.cmp(&b.smem_bytes))
            })
            .map(|(lay, _)| lay)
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
    let n_warps = f64::from(lay.n_warps);
    let m_warps = f64::from((lay.threads / 32) / lay.n_warps);
    let elem = 2.0f64;
    let vec8 = spec.width.is_multiple_of(8);

    let mma_flops = 2.0 * p * h_iters * bm * bk * dp;
    let mut work = cost::products_of(spec.dtype, mma_flops)?;
    let out_rows_cta = if lay.pack_heads { 1.0 } else { bm };
    let pdl_bar = if spec.uses_pdl { 1.0 } else { 0.0 };
    // Exact `bar.sync 0` count along the emitted CTA path: metadata + priming/reuse/advance + optional PDL exit.
    let loop_barriers = pdl_bar
        + if lay.k_resident {
            if lay.head_iters == 1 { 2.0 } else { 2.0 * h_iters + 1.0 }
        } else {
            1.0 + h_iters * (2.0 * d_chunks) + if lay.head_iters > 1 { h_iters } else { 0.0 }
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

    // L2 reads only occur for in-bounds `(queries, heads, width)` and `(total_keys.min(chunk), width)` lanes
    // (out-of-bounds lanes zero-fill in SMEM without issuing global reads), while SMEM writes cover full padded
    // tiles and `emit_mma_chunk` reloads K fragments `m_tiles` times per warp across its `mt` outer loop.
    let q_tiles = f64::from(if lay.pack_heads { 1 } else { spec.queries.div_ceil(lay.block_m) });
    let k_tiles = f64::from(spec.chunk.div_ceil(lay.block_k));
    let k_l2 = k_total * q_tiles * if lay.k_resident { 1.0 } else { h_iters };
    let q_l2 = q_total * k_tiles;
    let meta_l2 = table_total * q_tiles;
    work.l2_bytes = k_l2 + q_l2 + out_total + meta_l2;
    let staged_smem = p * (bk * dp * elem * if lay.k_resident { 1.0 } else { h_iters } + h_iters * bm * dp * elem);
    let m_tiles = f64::from(lay.m_tiles);
    work.shared_bytes = staged_smem + p * h_iters * (n_warps * bm + m_warps * m_tiles * bk) * dp * elem;
    work.kernels = 1.0;

    let mma_steps = h_iters * (dp / 16.0);
    let two_stages = const { NonZeroU32::new(2).unwrap() };
    let k_cta_read = (k_l2 / p) / if lay.k_resident { 1.0 } else { h_iters };
    let q_cta_read = (q_l2 / p) / h_iters;
    let chain = if !vec8 {
        // Unaligned widths stage with synchronous scalar `ld.global.u16` + `st.shared.u16` (no async copy ring).
        let (whole_copies, whole_copy_bytes) = if lay.k_resident {
            let stages = if lay.head_iters == 1 { 1.0 } else { 1.0 + h_iters };
            (stages, k_cta_read + h_iters * q_cta_read)
        } else {
            (h_iters * d_chunks, h_iters * (k_cta_read + q_cta_read))
        };
        Chain {
            mma_products: mma_steps,
            mma_columns: mma_steps * 8.0,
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
                mma_products: mma_steps,
                mma_columns: mma_steps * 8.0,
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
                mma_products: mma_steps,
                mma_columns: mma_steps * 8.0,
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
            mma_products: mma_steps,
            mma_columns: mma_steps * 8.0,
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

    let dot_regs = lay.m_tiles * lay.n_tiles * 4;
    let sum_regs = if lay.pack_heads { lay.n_tiles * 2 } else { dot_regs };
    // Calibrated against ptxas cubin register counts: 16 base regs for single-pass K-resident,
    // 24 for single-M-tile rings, and 30 for multi-M-tile (`block_m = 64`) loops.
    let base_regs = if lay.k_resident && lay.head_iters == 1 {
        16
    } else if lay.m_tiles > 1 {
        30
    } else {
        24
    };
    let live_regs = (base_regs + dot_regs + sum_regs).min(facts.thread_registers);
    let cta_regs = u64::from(lay.threads).saturating_mul(u64::from(live_regs));
    let by_regs = u64::from(facts.block_registers)
        .checked_div(cta_regs)
        .map_or(u32::MAX, |v| v.min(u64::from(u32::MAX)) as u32);
    let resident = cost::attention_cta_resident(lay.threads, lay.smem_bytes, 0, facts)
        .min(facts.resident_blocks)
        .min(by_regs)
        .max(1);
    let warps = f64::from(lay.threads) / 32.0;
    let sec = launch_seconds(&work, programs, priced, i64::from(resident), warps, None);
    sec.is_finite().then_some(sec)
}

fn fixed_buffer(mask: u16, dims: &[u32]) -> FormalBufferSpec {
    let mut all = [DimConstraint::AnyPos; 5];
    dims.iter().zip(&mut all).for_each(|(d, at)| *at = DimConstraint::Fixed((*d).into()));
    FormalBufferSpec { dtype_mask: mask, rank: Some(dims.len() as u8), dims: all, same_dtype_as_arg: None }
}

fn mma_sync_facts(facts: NvidiaTargetFacts) -> NvidiaTargetFacts {
    NvidiaTargetFacts { family: NvidiaIsaFamily::AmpereAdaMmaSync, ..facts }
}

fn buffer_dtype(dtype: MmaDType) -> BufferDType {
    match dtype {
        MmaDType::Bf16 => BufferDType::Bf16,
        _ => BufferDType::F16,
    }
}

/// Plans `spec` on `facts` without emitting PTX.
pub fn plan_indexer_scores_with_facts(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let lay = spec.layout(facts)?;
    plan_indexer_scores_for_layout(spec, facts, lay)
}

fn plan_indexer_scores_for_layout(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
    lay: IndexerLayout,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let in_mask = dtype_bit(buffer_dtype(spec.dtype));
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut operands: Vec<(&str, FormalBufferSpec)> =
        vec![("p_q", fixed_buffer(in_mask, &[spec.rows, spec.queries, spec.heads, spec.width]))];
    if let Some(p) = spec.paged {
        operands.push(("p_k", fixed_buffer(in_mask, &[p.num_pages, p.page_size, spec.width])));
        operands.push(("p_table", fixed_buffer(p.table_kind.dtype_bit(), &[spec.rows, p.max_pages])));
    } else {
        operands.push(("p_k", fixed_buffer(in_mask, &[spec.rows, spec.total_keys, spec.width])));
    }
    if let Some(kind) = spec.live {
        operands.push(("p_live", fixed_buffer(kind.dtype_bit(), &[spec.rows])));
    }
    if let Some(kind) = spec.offset {
        operands.push(("p_offset", fixed_buffer(kind.dtype_bit(), &[1])));
    }
    let mut params: Vec<PtxParam> = operands.iter().map(|(n, _)| pointer(n)).collect();
    params.push(pointer("p_out"));
    params.push(PtxParam { name: "scale".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    let mut param_roles: Vec<FormalParamRole> = (0..operands.len() as u8).map(FormalParamRole::DeviceArg).collect();
    param_roles.push(FormalParamRole::DeviceRet(0));
    param_roles.push(FormalParamRole::ScalarF32);
    let formal_abi = FormalKernelAbi {
        scalar_rules: vec![ScalarParamRule::Any; param_roles.len()],
        param_roles,
        arg_specs: operands.into_iter().map(|(_, s)| s).collect(),
        ret_specs: vec![fixed_buffer(dtype_bit(BufferDType::F32), &[spec.rows, spec.queries, spec.chunk])],
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [lay.threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: lay.grid.map(GridDimRule::Fixed),
        smem_bytes: lay.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0; 32],
    };
    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: if !lay.k_resident || lay.head_iters > 1 { 2 } else { 1 },
        smem_bytes: lay.smem_bytes,
        tmem_columns: 0,
        threads_per_block: lay.threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: true,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: spec.uses_pdl,
    };
    let isa_plan = legalize_attention_request(legalize_req, mma_sync_facts(facts))?;
    let launch_plan = AttentionLaunchPlan {
        family: NvidiaIsaFamily::AmpereAdaMmaSync,
        block_q: lay.block_m,
        block_kv: lay.block_k,
        head_dim: spec.width,
        value_dim: 0,
        gqa_ratio: 1,
        gqa_packed_q: lay.pack_heads,
        gqa_group_tile: if lay.pack_heads { spec.heads.min(16) } else { 1 },
        uses_tensor_core: true,
        stages: legalize_req.stages,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: lay.threads,
        smem_bytes: lay.smem_bytes,
        tmem_columns: 0,
        kv_splits: 1,
        page_size: spec.paged.map_or(0, |p| p.page_size),
        swizzle: SwizzleMode::None,
    };
    let kernel_name = format!(
        "rime_indexer_scores_{}_{}b_{}s_{}h_{}d_{}t_{}c{}{}{}",
        if spec.dtype == MmaDType::Bf16 { "bf16" } else { "f16" },
        spec.rows,
        spec.queries,
        spec.heads,
        spec.width,
        spec.total_keys,
        spec.chunk,
        spec.paged.map_or(String::new(), |p| format!("_pg{}_{}p{}s", p.table_kind.tag(), p.per, p.size)),
        spec.live.map_or(String::new(), |k| format!("_lv{}", k.tag())),
        spec.offset.map_or(String::new(), |k| format!("_off{}", k.tag())),
    );
    Ok(PlannedAttentionKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan,
        tmem_columns: 0,
        threads_per_block: lay.threads,
        formal_abi,
        kernel_name,
        params,
    })
}

fn emit_div_rem_const(body: &mut Vec<String>, dst_q: &str, dst_r: &str, src: &str, denom: u32) {
    if denom == 1 {
        body.push(format!("mov.u32 {dst_q}, {src};"));
        body.push(format!("mov.u32 {dst_r}, 0;"));
    } else if denom.is_power_of_two() {
        let sh = denom.trailing_zeros();
        body.push(format!("shr.u32 {dst_q}, {src}, {sh};"));
        body.push(format!("and.b32 {dst_r}, {src}, {};", denom - 1));
    } else {
        body.push(format!("div.u32 {dst_q}, {src}, {denom};"));
        body.push(format!("mul.lo.u32 {dst_r}, {dst_q}, {denom};"));
        body.push(format!("sub.u32 {dst_r}, {src}, {dst_r};"));
    }
}

/// Shared tiled SMEM staging loop (`cp.async.cg` 16 B DMA when `width % 8 == 0`, else `u16` fallback).
/// `emit_row_ok` sets `%p_ok` for row `%r_r`; `emit_row_idx` computes the 64-bit row index `%rd_row64`.
#[allow(clippy::too_many_arguments)]
fn emit_stage_tile(
    body: &mut Vec<String>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    rows_n: u32,
    smem_base_reg: &str,
    base_ptr: &str,
    d_base: Option<&str>,
    prefix: &str,
    emit_row_ok: impl FnOnce(&mut Vec<String>),
    emit_row_idx: impl FnOnce(&mut Vec<String>),
) {
    let vec8 = spec.width.is_multiple_of(8);
    let cols_per_row = if vec8 { lay.k_chunk / 8 } else { lay.k_chunk };
    let total = rows_n * cols_per_row;
    let elem_bytes = if vec8 { 16u32 } else { 2u32 };
    let needs_loop = total > lay.threads;
    let store_lbl = format!("L_{prefix}_ST");
    body.push("mov.u32 %r_idx, %r_tid;".into());
    if needs_loop {
        body.push(format!("L_{prefix}:"));
    }
    if !total.is_multiple_of(lay.threads) {
        body.push(format!("setp.lt.u32 %p_in, %r_idx, {total};"));
        body.push(format!("@!%p_in bra L_{prefix}_DONE;"));
    }
    emit_div_rem_const(body, "%r_r", "%r_c", "%r_idx", cols_per_row);
    emit_row_ok(body);
    if vec8 {
        body.push("shl.b32 %r_col, %r_c, 3;".into());
    } else {
        body.push("mov.u32 %r_col, %r_c;".into());
    }
    if let Some(db) = d_base {
        body.push(format!("add.u32 %r_col, %r_col, {db};"));
    }
    if lay.d_pad > spec.width {
        body.extend([
            format!("setp.lt.u32 %p_col, %r_col, {};", spec.width),
            "and.pred %p_ok, %p_ok, %p_col;".into(),
        ]);
    }
    if vec8 {
        body.push(format!("mov.u64 %rd_ptr, {base_ptr};"));
    } else {
        body.push("mov.u16 %h_v, 0;".into());
    }
    body.push(format!("@!%p_ok bra {store_lbl};"));
    emit_row_idx(body);
    body.extend([
        format!("mul.lo.u64 %rd_row64, %rd_row64, {};", spec.width),
        "cvt.u64.u32 %rd_tmp, %r_col;".into(),
        "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
        "shl.b64 %rd_row64, %rd_row64, 1;".into(),
        format!("add.u64 %rd_ptr, {base_ptr}, %rd_row64;"),
    ]);
    if vec8 {
        body.extend([
            format!("{store_lbl}:"),
            format!("mad.lo.u32 %r_smem, %r_r, {}, {smem_base_reg};", lay.stride_bytes),
            "mad.lo.u32 %r_smem, %r_c, 16, %r_smem;".into(),
            "selp.u32 %r_src, 16, 0, %p_ok;".into(),
            "cp.async.cg.shared.global [%r_smem], [%rd_ptr], 16, %r_src;".into(),
        ]);
    } else {
        body.extend([
            "ld.global.u16 %h_v, [%rd_ptr];".into(),
            format!("{store_lbl}:"),
            format!("mad.lo.u32 %r_smem, %r_r, {}, {smem_base_reg};", lay.stride_bytes),
            format!("mad.lo.u32 %r_smem, %r_c, {elem_bytes}, %r_smem;"),
            "st.shared.u16 [%r_smem], %h_v;".into(),
        ]);
    }
    if !total.is_multiple_of(lay.threads) {
        body.push(format!("L_{prefix}_DONE:"));
    }
    if needs_loop {
        body.extend([
            format!("add.u32 %r_idx, %r_idx, {};", lay.threads),
            format!("setp.lt.u32 %p_loop, %r_idx, {total};"),
            format!("@%p_loop bra L_{prefix};"),
        ]);
    }
}

fn emit_out_store(body: &mut Vec<String>, queries: u32, chunk: u32, val: &str) {
    body.extend([
        format!("mul.wide.u32 %rd_row64, %r_batch, {queries};"),
        "cvt.u64.u32 %rd_tmp, %r_row;".into(),
        "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_row64, %rd_row64, {chunk};"),
        "cvt.u64.u32 %rd_tmp, %r_lk;".into(),
        "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
        "shl.b64 %rd_row64, %rd_row64, 2;".into(),
        "add.u64 %rd_ptr, %rd_out, %rd_row64;".into(),
        format!("st.global.f32 [%rd_ptr], {val};"),
    ]);
}

fn emit_stage_k(
    body: &mut Vec<String>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    k_base_reg: &str,
    d_base: Option<&str>,
    tag: &str,
) {
    emit_stage_tile(
        body,
        spec,
        lay,
        lay.block_k,
        k_base_reg,
        "%rd_k",
        d_base,
        &format!("SK_{tag}"),
        |b| {
            b.extend([
                "shl.b32 %r_sm_r, %r_r, 2;".into(),
                format!("add.u32 %r_smem, %r_sm_r, {};", lay.valid_off),
                "ld.shared.u32 %r_valid, [%r_smem];".into(),
                "setp.ne.u32 %p_ok, %r_valid, 0;".into(),
            ]);
        },
        |b| {
            if let Some(p) = spec.paged {
                b.extend([
                    format!("add.u32 %r_smem, %r_sm_r, {};", lay.meta0_off),
                    "ld.shared.u32 %r_pg, [%r_smem];".into(),
                    format!("add.u32 %r_smem, %r_sm_r, {};", lay.meta1_off),
                    "ld.shared.u32 %r_ipg, [%r_smem];".into(),
                    format!("mul.wide.u32 %rd_row64, %r_pg, {};", p.page_size),
                    "cvt.u64.u32 %rd_tmp, %r_ipg;".into(),
                    "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
                ]);
            } else {
                b.extend([
                    format!("add.u32 %r_smem, %r_sm_r, {};", lay.meta0_off),
                    "ld.shared.u32 %r_k, [%r_smem];".into(),
                    format!("mul.wide.u32 %rd_row64, %r_batch, {};", spec.total_keys),
                    "cvt.u64.u32 %rd_tmp, %r_k;".into(),
                    "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
                ]);
            }
        },
    );
}

fn emit_stage_q(
    body: &mut Vec<String>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    q_base_reg: &str,
    h_reg: &str,
    d_base: Option<&str>,
    tag: &str,
) {
    emit_stage_tile(
        body,
        spec,
        lay,
        lay.block_m,
        q_base_reg,
        "%rd_q",
        d_base,
        &format!("SQ_{tag}"),
        |b| {
            if lay.pack_heads {
                b.extend([
                    format!("add.u32 %r_row, {h_reg}, %r_r;"),
                    format!("setp.lt.u32 %p_ok, %r_row, {};", spec.heads),
                ]);
            } else {
                b.extend([
                    "add.u32 %r_row, %r_s0, %r_r;".into(),
                    format!("setp.lt.u32 %p_ok, %r_row, {};", spec.queries),
                ]);
            }
        },
        |b| {
            if lay.pack_heads {
                b.extend([
                    format!("mul.wide.u32 %rd_row64, %r_batch, {};", spec.heads),
                    "cvt.u64.u32 %rd_tmp, %r_row;".into(),
                    "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
                ]);
            } else {
                b.extend([
                    format!("mul.wide.u32 %rd_row64, %r_batch, {};", spec.queries),
                    "cvt.u64.u32 %rd_tmp, %r_row;".into(),
                    "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
                    format!("mul.lo.u64 %rd_row64, %rd_row64, {};", spec.heads),
                    format!("cvt.u64.u32 %rd_tmp, {h_reg};"),
                    "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
                ]);
            }
        },
    );
}

fn emit_mma_chunk(
    body: &mut Vec<String>,
    spec: IndexerScoresSpec,
    lay: IndexerLayout,
    q_base_reg: &str,
    k_base_reg: &str,
) {
    let mma_ty = if spec.dtype == MmaDType::Bf16 { "bf16" } else { "f16" };
    let k_steps = lay.k_chunk / 16;
    for ks in 0..k_steps {
        let k_byte_off = ks * 32;
        for mt in 0..lay.m_tiles {
            body.extend([
                format!("mad.lo.u32 %r_sm_r, %r_mw, {}, {};", lay.m_tiles * 16, mt * 16),
                "add.u32 %r_sm_r, %r_sm_r, %r_lm_ar;".into(),
                format!("mad.lo.u32 %r_smem, %r_sm_r, {}, {q_base_reg};", lay.stride_bytes),
                format!("add.u32 %r_smem, %r_smem, {k_byte_off};"),
                "add.u32 %r_smem, %r_smem, %r_lm_ac;".into(),
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_smem];".into(),
            ]);
            for nt in 0..lay.n_tiles {
                let d0 = (mt * lay.n_tiles + nt) * 4;
                body.extend([
                    format!("mad.lo.u32 %r_sm_r, %r_nw, {}, {};", lay.n_tiles * 8, nt * 8),
                    "add.u32 %r_sm_r, %r_sm_r, %r_lm_br;".into(),
                    format!("mad.lo.u32 %r_smem, %r_sm_r, {}, {k_base_reg};", lay.stride_bytes),
                    format!("add.u32 %r_smem, %r_smem, {k_byte_off};"),
                    "add.u32 %r_smem, %r_smem, %r_lm_bc;".into(),
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_b0, %r_b1}, [%r_smem];".into(),
                    format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.{mma_ty}.{mma_ty}.f32 \
                         {{%f_d{d0}, %f_d{}, %f_d{}, %f_d{}}}, \
                         {{%r_a0, %r_a1, %r_a2, %r_a3}}, \
                         {{%r_b0, %r_b1}}, \
                         {{%f_d{d0}, %f_d{}, %f_d{}, %f_d{}}};",
                        d0 + 1,
                        d0 + 2,
                        d0 + 3,
                        d0 + 1,
                        d0 + 2,
                        d0 + 3,
                    ),
                ]);
            }
        }
    }
}

/// Emits and certifies PTX for `spec` on `facts`.
pub fn emit_indexer_scores_ptx_with_facts(
    spec: IndexerScoresSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let lay = spec.layout(facts)?;
    let planned = plan_indexer_scores_for_layout(spec, facts, lay)?;
    let vec8 = spec.width.is_multiple_of(8);
    let dot_regs = lay.m_tiles * lay.n_tiles * 4;
    let sum_regs = if lay.pack_heads { lay.n_tiles * 2 } else { dot_regs };

    let mut body: Vec<String> = Vec::with_capacity(640);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_grp, %r_lane, 2;".into(),
        "and.b32 %r_t4, %r_lane, 3;".into(),
        "and.b32 %r_lm_ar, %r_lane, 15;".into(),
        "shr.u32 %r_lm_ac, %r_lane, 4;".into(),
        "shl.b32 %r_lm_ac, %r_lm_ac, 4;".into(),
        "and.b32 %r_lm_br, %r_lane, 7;".into(),
        "shr.u32 %r_lm_bc, %r_lane, 3;".into(),
        "and.b32 %r_lm_bc, %r_lm_bc, 1;".into(),
        "shl.b32 %r_lm_bc, %r_lm_bc, 4;".into(),
    ]);
    match lay.grid_axis_x {
        GridAxisX::Keys => body.extend([
            "mov.u32 %r_kblk, %ctaid.x;".into(),
            "mov.u32 %r_qblk, %ctaid.y;".into(),
            "mov.u32 %r_batch, %ctaid.z;".into(),
        ]),
        GridAxisX::Queries => body.extend([
            "mov.u32 %r_qblk, %ctaid.x;".into(),
            "mov.u32 %r_kblk, %ctaid.y;".into(),
            "mov.u32 %r_batch, %ctaid.z;".into(),
        ]),
        GridAxisX::Batch => body.extend([
            "mov.u32 %r_batch, %ctaid.x;".into(),
            "mov.u32 %r_qblk, %ctaid.y;".into(),
            "mov.u32 %r_kblk, %ctaid.z;".into(),
        ]),
    }
    emit_div_rem_const(&mut body, "%r_mw", "%r_nw", "%r_warp", lay.n_warps);
    if lay.pack_heads {
        body.push("mov.u32 %r_s0, 0;".into());
    } else {
        body.push(format!("mul.lo.u32 %r_s0, %r_qblk, {};", lay.block_m));
    }
    body.extend([
        format!("mul.lo.u32 %r_k0, %r_kblk, {};", lay.block_k),
        "ld.param.u64 %rd_q, [p_q];".into(),
        "cvta.to.global.u64 %rd_q, %rd_q;".into(),
        "ld.param.u64 %rd_k, [p_k];".into(),
        "cvta.to.global.u64 %rd_k, %rd_k;".into(),
        "ld.param.u64 %rd_out, [p_out];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "ld.param.f32 %f_scale, [scale];".into(),
    ]);
    if spec.paged.is_some() {
        body.extend([
            "ld.param.u64 %rd_tbl, [p_table];".into(),
            "cvta.to.global.u64 %rd_tbl, %rd_tbl;".into(),
        ]);
    }
    if let Some(off_kind) = spec.offset {
        body.extend([
            "ld.param.u64 %rd_off_p, [p_offset];".into(),
            "cvta.to.global.u64 %rd_off_p, %rd_off_p;".into(),
            "ld.global.u32 %r_off, [%rd_off_p];".into(),
            format!("{} %rd_off64, %r_off;", off_kind.widen_to_s64()),
        ]);
    } else {
        body.push("mov.u64 %rd_off64, 0;".into());
    }
    if let Some(live_kind) = spec.live {
        body.extend([
            "ld.param.u64 %rd_live, [p_live];".into(),
            "cvta.to.global.u64 %rd_live, %rd_live;".into(),
            "mul.wide.u32 %rd_tmp, %r_batch, 4;".into(),
            "add.u64 %rd_ptr, %rd_live, %rd_tmp;".into(),
            "ld.global.u32 %r_live, [%rd_ptr];".into(),
            format!("{} %rd_live64, %r_live;", live_kind.widen_to_s64()),
            "cvt.u64.u32 %rd_tmp, %r_k0;".into(),
            "add.u64 %rd_base64, %rd_off64, %rd_tmp;".into(),
            "setp.ge.s64 %p_skip, %rd_base64, %rd_live64;".into(),
            "@%p_skip bra L_ZERO_OUT;".into(),
        ]);
    }

    // Populate per-key validity and dense key index / paged `(page, in_page)` metadata in SMEM once.
    body.extend([
        format!("setp.lt.u32 %p_in, %r_tid, {};", lay.block_k),
        "@!%p_in bra L_META_DONE;".into(),
        "add.u32 %r_lk, %r_k0, %r_tid;".into(),
        format!("setp.lt.u32 %p_ok, %r_lk, {};", spec.chunk),
        "cvt.u64.u32 %rd_tmp, %r_lk;".into(),
        "add.u64 %rd_key64, %rd_off64, %rd_tmp;".into(),
        "setp.ge.s64 %p_col, %rd_key64, 0;".into(),
        "and.pred %p_ok, %p_ok, %p_col;".into(),
        format!("setp.lt.s64 %p_col, %rd_key64, {};", spec.total_keys),
        "and.pred %p_ok, %p_ok, %p_col;".into(),
    ]);
    if spec.live.is_some() {
        body.extend([
            "setp.lt.s64 %p_col, %rd_key64, %rd_live64;".into(),
            "and.pred %p_ok, %p_ok, %p_col;".into(),
        ]);
    }
    body.push("shl.b32 %r_sm_r, %r_tid, 2;".into());
    if let Some(p) = spec.paged {
        body.extend([
            "mov.u32 %r_pg, 0;".into(),
            "mov.u32 %r_ipg, 0;".into(),
            "@!%p_ok bra L_META_ST;".into(),
            "cvt.u32.u64 %r_k, %rd_key64;".into(),
        ]);
        if p.size.is_multiple_of(p.per) {
            emit_div_rem_const(&mut body, "%r_col", "%r_ipg", "%r_k", p.size / p.per);
        } else {
            // Owning slot `e * per + (per - 1)` computed in 64 bits (overflow-free for all u32 `e`, `per`).
            body.extend([
                format!("mul.wide.u32 %rd_tmp, %r_k, {};", p.per),
                format!("add.u64 %rd_tmp, %rd_tmp, {};", p.per - 1),
            ]);
            if p.size.is_power_of_two() {
                body.extend([
                    format!("shr.u64 %rd_row64, %rd_tmp, {};", p.size.trailing_zeros()),
                    format!("and.b64 %rd_tmp, %rd_tmp, {};", p.size - 1),
                ]);
            } else {
                body.extend([
                    format!("div.u64 %rd_row64, %rd_tmp, {};", p.size),
                    format!("rem.u64 %rd_tmp, %rd_tmp, {};", p.size),
                ]);
            }
            body.extend([
                "cvt.u32.u64 %r_col, %rd_row64;".into(),
                "cvt.u32.u64 %r_ipg, %rd_tmp;".into(),
                if p.per.is_power_of_two() {
                    format!("shr.u32 %r_ipg, %r_ipg, {};", p.per.trailing_zeros())
                } else {
                    format!("div.u32 %r_ipg, %r_ipg, {};", p.per)
                },
            ]);
        }
        body.extend([
            format!("mul.wide.u32 %rd_row64, %r_batch, {};", p.max_pages),
            "cvt.u64.u32 %rd_tmp, %r_col;".into(),
            "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
            "shl.b64 %rd_row64, %rd_row64, 2;".into(),
            "add.u64 %rd_ptr, %rd_tbl, %rd_row64;".into(),
            "ld.global.u32 %r_pg, [%rd_ptr];".into(),
            format!("{} %rd_tmp, %r_pg;", p.table_kind.widen_to_s64()),
            "setp.ge.s64 %p_pg, %rd_tmp, 0;".into(),
            "and.pred %p_ok, %p_ok, %p_pg;".into(),
            format!("setp.lt.s64 %p_pg, %rd_tmp, {};", p.num_pages),
            "and.pred %p_ok, %p_ok, %p_pg;".into(),
            "selp.u32 %r_pg, %r_pg, 0, %p_ok;".into(),
            "L_META_ST:".into(),
            "selp.u32 %r_valid, 1, 0, %p_ok;".into(),
            format!("add.u32 %r_smem, %r_sm_r, {};", lay.valid_off),
            "st.shared.u32 [%r_smem], %r_valid;".into(),
            format!("add.u32 %r_smem, %r_sm_r, {};", lay.meta0_off),
            "st.shared.u32 [%r_smem], %r_pg;".into(),
            format!("add.u32 %r_smem, %r_sm_r, {};", lay.meta1_off),
            "st.shared.u32 [%r_smem], %r_ipg;".into(),
        ]);
    } else {
        body.extend([
            "cvt.u32.u64 %r_k, %rd_key64;".into(),
            "selp.u32 %r_k, %r_k, 0, %p_ok;".into(),
            "selp.u32 %r_valid, 1, 0, %p_ok;".into(),
            format!("add.u32 %r_smem, %r_sm_r, {};", lay.valid_off),
            "st.shared.u32 [%r_smem], %r_valid;".into(),
            format!("add.u32 %r_smem, %r_sm_r, {};", lay.meta0_off),
            "st.shared.u32 [%r_smem], %r_k;".into(),
        ]);
    }
    body.extend(["L_META_DONE:".into(), "bar.sync 0;".into()]);

    for i in 0..sum_regs {
        body.push(format!("mov.f32 %f_s{i}, 0f00000000;"));
    }

    let emit_relu_accum = |body: &mut Vec<String>| {
        if lay.pack_heads {
            for nt in 0..lay.n_tiles {
                let d = nt * 4;
                let s = nt * 2;
                for j in 0..4 {
                    body.push(format!("max.NaN.f32 %f_d{}, %f_d{}, 0f00000000;", d + j, d + j));
                }
                body.extend([
                    format!("add.f32 %f_tmp, %f_d{d}, %f_d{};", d + 2),
                    format!("add.f32 %f_s{s}, %f_s{s}, %f_tmp;"),
                    format!("add.f32 %f_tmp, %f_d{}, %f_d{};", d + 1, d + 3),
                    format!("add.f32 %f_s{}, %f_s{}, %f_tmp;", s + 1, s + 1),
                ]);
            }
        } else {
            for i in 0..dot_regs {
                body.extend([
                    format!("max.NaN.f32 %f_d{i}, %f_d{i}, 0f00000000;"),
                    format!("add.f32 %f_s{i}, %f_s{i}, %f_d{i};"),
                ]);
            }
        }
    };

    if lay.k_resident && lay.head_iters == 1 {
        body.extend([
            format!("mov.u32 %r_kbase, {};", lay.k_off),
            format!("mov.u32 %r_qbase, {};", lay.q_off),
            "mov.u32 %r_h, 0;".into(),
        ]);
        emit_stage_k(&mut body, spec, lay, "%r_kbase", None, "S0");
        emit_stage_q(&mut body, spec, lay, "%r_qbase", "%r_h", None, "S0");
        if vec8 {
            body.extend(["cp.async.commit_group;".into(), "cp.async.wait_group 0;".into()]);
        }
        body.push("bar.sync 0;".into());
        for i in 0..dot_regs {
            body.push(format!("mov.f32 %f_d{i}, 0f00000000;"));
        }
        emit_mma_chunk(&mut body, spec, lay, "%r_qbase", "%r_kbase");
        emit_relu_accum(&mut body);
    } else if lay.k_resident {
        // 2-stage double-buffered `Q` ring over resident `K`: prefetch head `h + 1` in flight during MMA of head `h`.
        body.extend([
            format!("mov.u32 %r_kbase, {};", lay.k_off),
            format!("mov.u32 %r_qbase, {};", lay.q_off),
            "mov.u32 %r_h, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
        ]);
        emit_stage_k(&mut body, spec, lay, "%r_kbase", None, "K0");
        emit_stage_q(&mut body, spec, lay, "%r_qbase", "%r_h", None, "P0");
        if vec8 {
            body.push("cp.async.commit_group;".into());
        }
        body.extend([
            format!("mov.u32 %r_h_pf, {};", lay.h_step),
            format!("mov.u32 %r_qbase_pf, {};", lay.q_off + lay.q_stage_bytes),
        ]);
        emit_stage_q(&mut body, spec, lay, "%r_qbase_pf", "%r_h_pf", None, "P1");
        if vec8 {
            body.extend(["cp.async.commit_group;".into(), "cp.async.wait_group 1;".into()]);
        }
        body.extend(["bar.sync 0;".into(), "L_HEAD_LOOP:".into()]);
        for i in 0..dot_regs {
            body.push(format!("mov.f32 %f_d{i}, 0f00000000;"));
        }
        emit_mma_chunk(&mut body, spec, lay, "%r_qbase", "%r_kbase");
        emit_relu_accum(&mut body);
        body.push("bar.sync 0;".into());
        if lay.head_iters > 2 {
            body.extend([
                format!("add.u32 %r_h_pf, %r_h, {};", 2 * lay.h_step),
                format!("setp.lt.u32 %p_pf, %r_h_pf, {};", spec.heads),
                "@!%p_pf bra L_NO_HPF;".into(),
            ]);
            emit_stage_q(&mut body, spec, lay, "%r_qbase", "%r_h_pf", None, "PF");
            if vec8 {
                body.push("cp.async.commit_group;".into());
            }
            body.push("L_NO_HPF:".into());
        }
        body.extend([
            format!("add.u32 %r_h, %r_h, {};", lay.h_step),
            format!("setp.lt.u32 %p_loop, %r_h, {};", spec.heads),
            "@!%p_loop bra L_HEAD_DONE;".into(),
            "xor.b32 %r_stage, %r_stage, 1;".into(),
            format!("mad.lo.u32 %r_qbase, %r_stage, {}, {};", lay.q_stage_bytes, lay.q_off),
        ]);
        if vec8 {
            if lay.head_iters > 2 {
                body.extend([
                    "@%p_pf cp.async.wait_group 1;".into(),
                    "@!%p_pf cp.async.wait_group 0;".into(),
                ]);
            } else {
                body.push("cp.async.wait_group 0;".into());
            }
        }
        body.extend(["bar.sync 0;".into(), "bra L_HEAD_LOOP;".into(), "L_HEAD_DONE:".into()]);
    } else {
        // 2-stage double-buffered `(K, Q)` `D`-chunk ring (64 cols/stage) per head when streaming wins or fits SMEM.
        body.push("mov.u32 %r_h, 0;".into());
        if lay.head_iters > 1 {
            body.push("L_HEAD_LOOP:".into());
        }
        for i in 0..dot_regs {
            body.push(format!("mov.f32 %f_d{i}, 0f00000000;"));
        }
        body.extend([
            "mov.u32 %r_d0, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            format!("mov.u32 %r_kbase, {};", lay.k_off),
            format!("mov.u32 %r_qbase, {};", lay.q_off),
        ]);
        emit_stage_k(&mut body, spec, lay, "%r_kbase", Some("%r_d0"), "D0");
        emit_stage_q(&mut body, spec, lay, "%r_qbase", "%r_h", Some("%r_d0"), "D0");
        if vec8 {
            body.push("cp.async.commit_group;".into());
        }
        body.extend([
            format!("mov.u32 %r_d_pf, {};", lay.k_chunk),
            format!("mov.u32 %r_kbase_pf, {};", lay.k_off + lay.k_stage_bytes),
            format!("mov.u32 %r_qbase_pf, {};", lay.q_off + lay.q_stage_bytes),
        ]);
        emit_stage_k(&mut body, spec, lay, "%r_kbase_pf", Some("%r_d_pf"), "D1");
        emit_stage_q(&mut body, spec, lay, "%r_qbase_pf", "%r_h", Some("%r_d_pf"), "D1");
        if vec8 {
            body.extend(["cp.async.commit_group;".into(), "cp.async.wait_group 1;".into()]);
        }
        body.extend(["bar.sync 0;".into(), "L_D_LOOP:".into()]);
        emit_mma_chunk(&mut body, spec, lay, "%r_qbase", "%r_kbase");
        body.push("bar.sync 0;".into());
        if lay.d_pad > 2 * lay.k_chunk {
            body.extend([
                format!("add.u32 %r_d_pf, %r_d0, {};", 2 * lay.k_chunk),
                format!("setp.lt.u32 %p_pf, %r_d_pf, {};", lay.d_pad),
                "@!%p_pf bra L_NO_DPF;".into(),
            ]);
            emit_stage_k(&mut body, spec, lay, "%r_kbase", Some("%r_d_pf"), "DPF");
            emit_stage_q(&mut body, spec, lay, "%r_qbase", "%r_h", Some("%r_d_pf"), "DPF");
            if vec8 {
                body.push("cp.async.commit_group;".into());
            }
            body.push("L_NO_DPF:".into());
        }
        body.extend([
            format!("add.u32 %r_d0, %r_d0, {};", lay.k_chunk),
            format!("setp.lt.u32 %p_loop, %r_d0, {};", lay.d_pad),
            "@!%p_loop bra L_D_DONE;".into(),
            "xor.b32 %r_stage, %r_stage, 1;".into(),
            format!("mad.lo.u32 %r_kbase, %r_stage, {}, {};", lay.k_stage_bytes, lay.k_off),
            format!("mad.lo.u32 %r_qbase, %r_stage, {}, {};", lay.q_stage_bytes, lay.q_off),
        ]);
        if vec8 {
            if lay.d_pad > 2 * lay.k_chunk {
                body.extend([
                    "@%p_pf cp.async.wait_group 1;".into(),
                    "@!%p_pf cp.async.wait_group 0;".into(),
                ]);
            } else {
                body.push("cp.async.wait_group 0;".into());
            }
        }
        body.extend(["bar.sync 0;".into(), "bra L_D_LOOP;".into(), "L_D_DONE:".into()]);
        emit_relu_accum(&mut body);
        if lay.head_iters > 1 {
            body.extend([
                "bar.sync 0;".into(),
                format!("add.u32 %r_h, %r_h, {};", lay.h_step),
                format!("setp.lt.u32 %p_loop, %r_h, {};", spec.heads),
                "@%p_loop bra L_HEAD_LOOP;".into(),
            ]);
        }
    }

    // Epilogue: scale, mask invalid keys to exact `0.0`, and store `[B, S, chunk]` FP32.
    if lay.pack_heads {
        for s in 0..sum_regs {
            for delta in [16u32, 8, 4] {
                body.extend([
                    format!("mov.b32 %r_shfl, %f_s{s};"),
                    format!("shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"),
                    "mov.b32 %f_tmp, %r_shfl;".into(),
                    format!("add.f32 %f_s{s}, %f_s{s}, %f_tmp;"),
                ]);
            }
        }
        body.extend(["setp.ne.u32 %p_out, %r_grp, 0;".into(), "@%p_out bra L_EXIT;".into()]);
        for nt in 0..lay.n_tiles {
            for c_off in 0..2u32 {
                let s = nt * 2 + c_off;
                let tag = format!("P_{nt}_{c_off}");
                body.extend([
                    format!("mad.lo.u32 %r_c, %r_nw, {}, {};", lay.n_tiles * 8, nt * 8 + c_off),
                    "shl.b32 %r_col, %r_t4, 1;".into(),
                    "add.u32 %r_c, %r_c, %r_col;".into(),
                    "add.u32 %r_lk, %r_k0, %r_c;".into(),
                    format!("setp.lt.u32 %p_out, %r_lk, {};", spec.chunk),
                    format!("@!%p_out bra L_ST_{tag};"),
                    "shl.b32 %r_smem, %r_c, 2;".into(),
                    format!("add.u32 %r_smem, %r_smem, {};", lay.valid_off),
                    "ld.shared.u32 %r_valid, [%r_smem];".into(),
                    "setp.ne.u32 %p_ok, %r_valid, 0;".into(),
                    format!("mul.f32 %f_out, %f_s{s}, %f_scale;"),
                    "selp.f32 %f_out, %f_out, 0f00000000, %p_ok;".into(),
                    format!("mul.wide.u32 %rd_row64, %r_batch, {};", spec.chunk),
                    "cvt.u64.u32 %rd_tmp, %r_lk;".into(),
                    "add.u64 %rd_row64, %rd_row64, %rd_tmp;".into(),
                    "shl.b64 %rd_row64, %rd_row64, 2;".into(),
                    "add.u64 %rd_ptr, %rd_out, %rd_row64;".into(),
                    "st.global.f32 [%rd_ptr], %f_out;".into(),
                    format!("L_ST_{tag}:"),
                ]);
            }
        }
    } else {
        for mt in 0..lay.m_tiles {
            for nt in 0..lay.n_tiles {
                let base_s = (mt * lay.n_tiles + nt) * 4;
                for r_half in 0..2u32 {
                    for c_off in 0..2u32 {
                        let s = base_s + r_half * 2 + c_off;
                        let tag = format!("G_{mt}_{nt}_{r_half}_{c_off}");
                        body.extend([
                            format!("mad.lo.u32 %r_row, %r_mw, {}, {};", lay.m_tiles * 16, mt * 16 + r_half * 8),
                            "add.u32 %r_row, %r_row, %r_grp;".into(),
                            "add.u32 %r_row, %r_row, %r_s0;".into(),
                            format!("mad.lo.u32 %r_c, %r_nw, {}, {};", lay.n_tiles * 8, nt * 8 + c_off),
                            "shl.b32 %r_col, %r_t4, 1;".into(),
                            "add.u32 %r_c, %r_c, %r_col;".into(),
                            "add.u32 %r_lk, %r_k0, %r_c;".into(),
                            format!("setp.lt.u32 %p_row, %r_row, {};", spec.queries),
                            format!("setp.lt.u32 %p_out, %r_lk, {};", spec.chunk),
                            "and.pred %p_out, %p_out, %p_row;".into(),
                            format!("@!%p_out bra L_ST_{tag};"),
                            "shl.b32 %r_smem, %r_c, 2;".into(),
                            format!("add.u32 %r_smem, %r_smem, {};", lay.valid_off),
                            "ld.shared.u32 %r_valid, [%r_smem];".into(),
                            "setp.ne.u32 %p_ok, %r_valid, 0;".into(),
                            format!("mul.f32 %f_out, %f_s{s}, %f_scale;"),
                            "selp.f32 %f_out, %f_out, 0f00000000, %p_ok;".into(),
                        ]);
                        emit_out_store(&mut body, spec.queries, spec.chunk, "%f_out");
                        body.push(format!("L_ST_{tag}:"));
                    }
                }
            }
        }
    }
    if spec.live.is_some() {
        let out_rows = if lay.pack_heads { 1 } else { lay.block_m };
        let z_total = out_rows * lay.block_k;
        let z_loop = z_total > lay.threads;
        body.extend(["bra L_EXIT;".into(), "L_ZERO_OUT:".into(), "mov.u32 %r_idx, %r_tid;".into()]);
        if z_loop {
            body.push("L_Z_LOOP:".into());
        }
        if !z_total.is_multiple_of(lay.threads) {
            body.extend([format!("setp.lt.u32 %p_in, %r_idx, {z_total};"), "@!%p_in bra L_Z_NEXT;".into()]);
        }
        emit_div_rem_const(&mut body, "%r_r", "%r_c", "%r_idx", lay.block_k);
        body.extend([
            "add.u32 %r_row, %r_s0, %r_r;".into(),
            "add.u32 %r_lk, %r_k0, %r_c;".into(),
            format!("setp.lt.u32 %p_row, %r_row, {};", spec.queries),
            format!("setp.lt.u32 %p_out, %r_lk, {};", spec.chunk),
            "and.pred %p_out, %p_out, %p_row;".into(),
            "@!%p_out bra L_Z_NEXT;".into(),
        ]);
        emit_out_store(&mut body, spec.queries, spec.chunk, "0f00000000");
        body.push("L_Z_NEXT:".into());
        if z_loop {
            body.extend([
                format!("add.u32 %r_idx, %r_idx, {};", lay.threads),
                format!("setp.lt.u32 %p_loop, %r_idx, {z_total};"),
                "@%p_loop bra L_Z_LOOP;".into(),
            ]);
        }
    }
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.extend(["bar.sync 0;".into(), "griddepcontrol.launch_dependents;".into()]);
    }
    body.push("ret;".into());

    let mut f32_regs: Vec<String> = vec!["%f_scale".into(), "%f_tmp".into(), "%f_out".into()];
    f32_regs.extend((0..dot_regs).map(|i| format!("%f_d{i}")));
    f32_regs.extend((0..sum_regs).map(|i| format!("%f_s{i}")));
    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_skip", "%p_in", "%p_ok", "%p_row", "%p_col", "%p_pg", "%p_out", "%p_loop", "%p_pf"],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_tid", "%r_warp", "%r_lane", "%r_mw", "%r_nw", "%r_grp", "%r_t4", "%r_batch", "%r_qblk",
                "%r_kblk", "%r_s0", "%r_k0", "%r_off", "%r_live", "%r_idx", "%r_r", "%r_c", "%r_k", "%r_col", "%r_pg",
                "%r_ipg", "%r_h", "%r_h_pf", "%r_d0", "%r_d_pf", "%r_stage", "%r_kbase", "%r_qbase", "%r_kbase_pf",
                "%r_qbase_pf", "%r_src", "%r_smem", "%r_sm_r", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1",
                "%r_shfl", "%r_valid", "%r_row", "%r_lk", "%r_lm_ar", "%r_lm_ac", "%r_lm_br", "%r_lm_bc",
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
    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([lay.threads, 1, 1]),
            maxntid: None,
            minnctapersm: None,
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem".into()),
        reg_decls,
        body: body.into(),
    };
    certify_kernel(
        Emitter::AttentionForward,
        mma_sync_facts(facts),
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::numbers::{self, Argument};
    use crate::codegen::semantics::{self, BF16, F16, F32, Rounding};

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
        let cases = [
            // Dense BF16 prefill with live skip + non-zero offset + chunk < total_keys (2-stage Q cp.async ring).
            ("dense_bf16_live_off", TargetSm::Sm100a, MmaDType::Bf16, 2u32, 20u32, 4u32, 32u32, 160u32, 140u32, None, true, 12i32),
            // Head-packed F16 decode (S=1, H=6 <= 16) over paged pool (`size % per == 0`, per=2, size=32 -> 16 entries/page).
            ("decode_f16_paged_h6", TargetSm::Sm90a, MmaDType::F16, 2, 1, 6, 32, 72, 64, Some((2u32, 32u32)), true, 4),
            // Head-packed BF16 decode with H=20 (> 16, 2-stage Q ring) + boundary-split pow2 page (`per=6, size=16`, 3 entries/page) + unaligned D=20.
            ("decode_bf16_h20_d20_split_pow2", TargetSm::Sm80, MmaDType::Bf16, 1, 1, 20, 20, 48, 40, Some((6, 16)), false, 0),
            // Boundary-split non-pow2 page (`per=4, size=15`, 4 entries/page -> exercises 64-bit `div.u64`/`rem.u64` + `shr.u32`).
            ("decode_bf16_split_nonpow2", TargetSm::Sm100a, MmaDType::Bf16, 2, 1, 4, 32, 30, 30, Some((4, 15)), true, 3),
            // QSA `D=320, H=16` on `Sm103a`: K-resident beats streaming with no artificial width cap.
            ("qsa_bf16_d320_h16", TargetSm::Sm103a, MmaDType::Bf16, 1, 2, 16, 320, 16, 16, None, false, 0),
            // Hardware SMEM exhaustion on `Sm89` (`101,376 B`, `D=528`): falls back to 2-stage streaming cleanly.
            ("stream_bf16_d528_l4", TargetSm::Sm89, MmaDType::Bf16, 1, 4, 2, 528, 66, 66, None, false, 0),
            // Dense S32 negative offset (`offset=-1, chunk=2`): column 0 must score exact 0.0, column 1 reads key 0.
            ("dense_bf16_neg_off", TargetSm::Sm100a, MmaDType::Bf16, 1, 2, 2, 16, 4, 2, None, false, -1),
        ];
        for &(tag, sm, dtype, rows, queries, heads, width, total_keys, chunk, page_cfg, has_live, offset) in &cases {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let paged = page_cfg.map(|(per, size)| {
                let page_size = size.div_ceil(per);
                let max_pages = (total_keys * per).div_ceil(size);
                IndexerPages { num_pages: rows * max_pages + 1, page_size, max_pages, per, size, table_kind: IndexerIntKind::S32 }
            });
            let spec = IndexerScoresSpec::new(
                sm,
                dtype,
                (rows, queries, heads, width),
                (total_keys, chunk),
                paged,
                (has_live.then_some(IndexerIntKind::S32), (offset != 0).then_some(IndexerIntKind::S32), false),
            );
            let emitted = emit_indexer_scores_ptx_with_facts(spec, facts)
                .unwrap_or_else(|e| panic!("{tag}: {e:?}"));

            let q_raw: Vec<f32> = (0..(rows * queries * heads * width) as usize)
                .map(|i| (((i * 29 + 3) % 19) as f32 - 9.0) * 0.125)
                .collect();
            let (q_bytes, q64) = to_narrow_bytes(&q_raw, dtype);
            let scale = 0.25f32;
            let live: Vec<i32> = (0..rows as usize)
                .map(|b| if b == 0 { 10 } else { (total_keys - 5) as i32 })
                .collect();

            let mut buffers = vec![q_bytes];
            let mut args: Vec<(&str, Argument)> = vec![("p_q", Argument::Buffer { buffer: 0, first: 0 })];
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
            if offset != 0 {
                args.push(("p_offset", Argument::Buffer { buffer: buffers.len(), first: 0 }));
                buffers.push(i32_bytes(&[offset]));
            }
            let out_idx = buffers.len();
            args.push(("p_out", Argument::Buffer { buffer: out_idx, first: 0 }));
            buffers.push(vec![0xabu8; (rows * queries * chunk * 4) as usize]);
            args.push(("scale", Argument::Word(u64::from(scale.to_bits()))));

            let outcome = numbers::launch(&emitted, &args, buffers).unwrap_or_else(|e| panic!("{tag}: {e}"));
            let got: Vec<f32> =
                outcome.buffers[out_idx].as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();

            for b in 0..rows as usize {
                for s in 0..queries as usize {
                    for lk in 0..chunk as usize {
                        let key = i64::from(offset) + lk as i64;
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
                            assert_eq!(actual, 0.0, "{tag}: out-of-bounds b={b} s={s} lk={lk} must be exact 0.0");
                        } else {
                            let err = (f64::from(actual) - acc).abs();
                            assert!(err <= 1e-4 * acc.abs().max(1.0), "{tag}: b={b} s={s} lk={lk} got {actual} want {acc}");
                        }
                    }
                }
            }
        }

        // Behavioral high-bit U32 (`offset=0xffff_ffff` must NOT wrap to -1; `live=0xffff_ffff` must NOT skip)
        // and out-of-range page IDs (`-1` and `num_pages` must mask to exact 0.0 without OOB reads).
        let sm100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let (q_bytes, q64) = to_narrow_bytes(&[1.0f32; 16], MmaDType::Bf16);
        let (k_bytes, k64) = to_narrow_bytes(&[2.0f32; 32], MmaDType::Bf16);
        let u32_off_spec = IndexerScoresSpec::new(
            TargetSm::Sm100a,
            MmaDType::Bf16,
            (1, 1, 1, 16),
            (2, 2),
            None,
            (Some(IndexerIntKind::U32), Some(IndexerIntKind::U32), false),
        );
        let u32_em = emit_indexer_scores_ptx_with_facts(u32_off_spec, sm100).unwrap();
        let u32_run = |live_w: u32, off_w: u32| -> Vec<f32> {
            let args = [
                ("p_q", Argument::Buffer { buffer: 0, first: 0 }),
                ("p_k", Argument::Buffer { buffer: 1, first: 0 }),
                ("p_live", Argument::Buffer { buffer: 2, first: 0 }),
                ("p_offset", Argument::Buffer { buffer: 3, first: 0 }),
                ("p_out", Argument::Buffer { buffer: 4, first: 0 }),
                ("scale", Argument::Word(u64::from(1.0f32.to_bits()))),
            ];
            let res = numbers::launch(
                &u32_em,
                &args,
                vec![
                    q_bytes.clone(),
                    k_bytes.clone(),
                    live_w.to_le_bytes().to_vec(),
                    off_w.to_le_bytes().to_vec(),
                    vec![0xabu8; 8],
                ],
            )
            .unwrap();
            res.buffers[4].as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect()
        };
        assert_eq!(u32_run(u32::MAX, u32::MAX), vec![0.0, 0.0], "U32 offset=0xffffffff must not wrap to key 0");
        let dot_want: f32 = (0..16).map(|d| (q64[d] * k64[d]) as f32).sum();
        assert_eq!(u32_run(u32::MAX, 0), vec![dot_want, dot_want], "U32 live=0xffffffff must keep all keys");

        // Invalid page IDs (`-1` for S32, `u32::MAX` for U32, and `num_pages`) alongside valid page `0`,
        // including single-row `(table, live, offset)` audit certification.
        let (pool_bytes, _) = to_narrow_bytes(&[2.0f32; 4 * 16], MmaDType::Bf16);
        for table_kind in [IndexerIntKind::S32, IndexerIntKind::U32] {
            let pg_spec = IndexerScoresSpec::new(
                TargetSm::Sm100a,
                MmaDType::Bf16,
                (1, 1, 1, 16),
                (12, 12),
                Some(IndexerPages { num_pages: 1, page_size: 4, max_pages: 3, per: 1, size: 4, table_kind }),
                (Some(table_kind), Some(table_kind), false),
            );
            let pg_em = emit_indexer_scores_ptx_with_facts(pg_spec, sm100).unwrap();
            let pg_args = [
                ("p_q", Argument::Buffer { buffer: 0, first: 0 }),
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

        // NaN propagation through `max.NaN.f32` ReLU on both `pack_heads` (`S=1, H=4`) and regular (`S=2, H=2`) paths,
        // while masked/out-of-bounds positions (`offset=-1` col 0 and `>= live` cols) remain exact 0.0.
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (queries, heads) in [(1u32, 4u32), (2u32, 2u32)] {
            let mut q_vals = vec![1.0f32; (queries * heads * 16) as usize];
            q_vals[0] = f32::NAN;
            let (q_nan_bytes, _) = to_narrow_bytes(&q_vals, MmaDType::Bf16);
            let (k_fin_bytes, _) = to_narrow_bytes(&[1.0f32; 4 * 16], MmaDType::Bf16);
            let nan_spec = IndexerScoresSpec::new(
                TargetSm::Sm100a,
                MmaDType::Bf16,
                (1, queries, heads, 16),
                (4, 4),
                None,
                (Some(IndexerIntKind::S32), Some(IndexerIntKind::S32), false),
            );
            let nan_em = emit_indexer_scores_ptx_with_facts(nan_spec, sm100).unwrap();
            let nan_args = [
                ("p_q", Argument::Buffer { buffer: 0, first: 0 }),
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
            // Row 0 has NaN in head 0; offset=-1, live=2 -> col 0 (key -1) == 0.0, cols 1..3 (keys 0, 1) == NaN, col 3 (key 2 >= live) == 0.0.
            assert_eq!(got[0], 0.0, "S={queries} H={heads}: negative absolute key must mask to exact 0.0");
            assert!(got[1].is_nan() && got[2].is_nan(), "S={queries} H={heads}: valid keys must propagate NaN through ReLU: {got:?}");
            assert_eq!(got[3], 0.0, "S={queries} H={heads}: past-live key must mask to exact 0.0");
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

        // Low-SMEM A10/L4 (`101,376 B`) with `S=64, H=2, D=256` (dense and paged) adapts tile to fit SMEM;
        // oversized axes (> 65,535) select QFirst (`q_tiles=70,313`) or BatchFirst (`B=65,536`) 3D grids cleanly.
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
            (1, 4_500_000, 1, 16),
            (16, 16),
            None,
            (None, None, false),
        );
        let qfirst_plan = plan_indexer_scores_with_facts(big_q, sm100).expect("q_tiles>65535 must use QFirst");
        let q_tiles = 4_500_000u32.div_ceil(qfirst_plan.launch_plan.block_q);
        assert!(q_tiles > CUDA_MAX_GRID_YZ, "q_tiles={q_tiles} must exceed 65535 to exercise GridAxisX::Queries");
        assert_eq!(
            qfirst_plan.formal_abi.grid_rules,
            [GridDimRule::Fixed(q_tiles), GridDimRule::Fixed(1), GridDimRule::Fixed(1)]
        );
        assert!(emit_indexer_scores_ptx_with_facts(big_q, sm100).is_ok());
    }
}
