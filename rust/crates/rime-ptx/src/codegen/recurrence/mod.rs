//! Unified All-NVIDIA direct PTX Recurrence code generator (`rime-ptx::codegen::recurrence`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) lowering ONE legalized `RecurrenceCodegenSpec`
//! through `legalize_nvidia_request` across ALL NVIDIA GPU families (`sm_100a`/`sm_103a`,
//! `sm_90a`, `sm_120a`, `sm_80`/`sm_86`/`sm_89`).
//!
//! Architectural invariants:
//! - Preserves Recurrence's own chunked sequential-carry & triangular-solve schedule (same
//!   vocabulary as GEMM and Attention, NOT one shared mainloop):
//!   1. `IntraChunkSolve`: full-tile `K @ K^T` (`[C, Dk] @ [Dk, C]`) -> scatter all strictly
//!      lower-triangular decayed entries `A[r, c] = (c < r) ? S[r, c] * exp2(g_r - g_c) * beta_r : 0`
//!      into SMEM (for `PerKeyDim`, evaluates exact FP32 relative-exponent Gram entries
//!      `sum_d K[r, d] * K[c, d] * exp2(g[r, d] - g[c, d])` directly in SMEM with zero `exp2(-g)`
//!      overflow) -> full parallel forward substitution `(I + A)^-1` -> full `C x C` store to `ptr_out`.
//!   2. `InterChunkState`: full-tile `(K * exp2(g_end - g))^T @ V_new` (`[Dk, C] @ [C, Bv]`,
//!      MN-major `K` & `V_new`) updating persistent full-tile `[Dk, Bv]` FP32 carried state
//!      `H = H * exp2(g_end) + K_dec^T @ V_new` across chunks `0..num_chunks` (matching the exact
//!      WY chunkwise equation differentiated by `chunk_bwd.rs`) and persisting every
//!      `(bh, chunk, row, col)` exit-state snapshot to `ptr_out`.
//!   3. `ChunkOutput`: full-tile `Q @ H` (`[C, Dk] @ [Dk, Bv]`) scaled by `exp2(g)` (in-SMEM per
//!      key dim for `PerKeyDim`, or post-MMA per row for `PerHead`) and written across all `C x Bv`
//!      output entries to `ptr_out`.
//! - Supports per-head decay (GDN / Mamba-2 SSD), per-key-dim decay (KDA), and zero decay.
//! - Every variant passes `legalize_nvidia_request` with derived SMEM, TMEM, and thread budgets.

pub mod chunk_bwd;
pub mod chunk_fwd;
pub mod conv1d;
pub mod gates;
mod gram;
mod heads;
mod inverse;
mod lanes;
pub mod plan;
pub mod step;
pub mod walk;

pub use chunk_bwd::{
    ChunkReadout, ChunkRecurrenceBwdSpec, ChunkSlots, emit_recurrence_chunk_bwd_dq_dh_ptx,
    emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts, emit_recurrence_chunk_bwd_wy_key_ptx,
    emit_recurrence_chunk_bwd_wy_key_ptx_with_facts, plan_recurrence_chunk_bwd_dq_dh_with_facts,
    plan_recurrence_chunk_bwd_wy_key_with_facts,
};
/// The tokens of a chunk (`heads::CHUNK`) and the words of a chunk's entry in a packed row's chunk table
/// (`S32 [B, NC, 4]`, `heads::TABLE_WORDS`): its first token, its tokens and the 64-bit mask of the documents
/// starting at its rows.
pub use heads::{CHUNK as RECURRENCE_CHUNK, TABLE_WORDS as CHUNK_TABLE_WORDS};
pub use conv1d::{
    ConvLayout, ConvPiece, DepthwiseConv1dSpec, derive_conv1d_layout, emit_depthwise_conv1d_bwd_ptx,
    emit_depthwise_conv1d_bwd_ptx_with_facts, emit_depthwise_conv1d_fwd_ptx,
    emit_depthwise_conv1d_fwd_ptx_with_facts, plan_depthwise_conv1d_bwd_with_facts,
    plan_depthwise_conv1d_fwd_with_facts,
};
pub use plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, ChunkBwdSmemLayout, ChunkedRecurrenceConfig,
    ChunkedRecurrenceResources,
    RecurrenceKernelKind, RecurrenceLaunchPlan, RecurrencePlanError, RecurrencePlanRequest,
    compute_step_smem, derive_chunk_bwd_smem_layout, derive_chunked_recurrence_resources,
    derive_chunked_swizzle, derive_chunked_v_swizzle, derive_recurrence_plan, tma_outer_box_dim,
    tma_row_swizzle_ok, validate_chunked_recurrence_tiles, validate_conv1d_spec,
};
pub use step::{
    RecurrenceStepSpec, emit_recurrence_bwd_ptx, emit_recurrence_bwd_ptx_with_facts,
    emit_recurrence_step_pool_ptx, emit_recurrence_step_pool_ptx_with_facts,
    emit_recurrence_step_ptx, emit_recurrence_step_ptx_with_facts,
    plan_recurrence_bwd_with_facts, plan_recurrence_step_pool_with_facts,
    plan_recurrence_step_staged_with_facts, plan_recurrence_step_with_facts,
};

use rime_cute::LayoutError;
use rime_facts::TargetSm;

use chunk_bwd::{CopyOrder, Tail, emit_copy_rows};
use crate::codegen::abi::FormalKernelAbi;
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::prefetch::{Copies, StepRing, emit_shared_ring, with_ring_registers};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, align_up, emit_smem_desc_addr,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_idesc_major,
    encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{
    IsaLegalityError, IsaRequest, LegalizedIsaPlan, NvidiaIsaFamily, NvidiaTargetFacts,
    isa_family_for, legalize_nvidia_request_with_facts,
};
use crate::codegen::tma::{
    check_tma_swizzle_row, emit_smem_ld_addr, emit_tma_tile_atoms, emit_tma_swizzle, target_supports_tma, TileRows,
    tma_atom_bytes, tma_atom_subtile_offset,
};

impl From<LayoutError> for RecurrencePlanError {
    fn from(error: LayoutError) -> Self {
        match error {
            LayoutError::Overflow => Self::SmemBudgetExceeded,
            _ => Self::InvalidDimensions,
        }
    }
}

/// A single product writes dW directly to the tokens. The physical WY tile
/// only needs a dW accumulator where more than one product contributes.
fn wy_tile(req: RecurrencePlanRequest, key_dim: u32, values: u32) -> RecurrencePlanRequest {
    RecurrencePlanRequest {
        key_dim,
        requested_value_block: values,
        delta_rule: req.delta_rule && values != req.value_dim,
        ..req
    }
}

/// The facts a sequential state walk (`ChunkState`'s and `ChunkBwdDqDh`'s) plans its products on. Each chunk's first
/// product reads the state the chunk before accumulated (`W H`; `K dH`) as its `B` operand, which `tcgen05.mma`
/// takes from shared memory alone while it accumulates in tensor memory (PTX ISA, `tcgen05.mma`): on a `tcgen05`
/// part every chunk carries the state from tensor memory through registers into shared memory before its first
/// product, on the walk's serial path. Warp tensor cores (`mma.sync`, its tiles still loaded by TMA: the consumer
/// family's, which every Blackwell part runs, `family_runs_on`) multiply the state where they accumulate it, in
/// registers: a B300's walks of 32768 tokens took a third and nearly half less. The transposed walk, its state
/// `tcgen05`'s `A` operand read from tensor memory, would keep it there; the planner prices neither yet, as the
/// catalog pins no B200 or B300 product, MMA or tensor-memory clocks (row 20742), which the walk's family takes
/// once it has them (row 20743).
pub(super) fn walk_facts(facts: NvidiaTargetFacts) -> Result<NvidiaTargetFacts, RecurrencePlanError> {
    match facts.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            facts.running(NvidiaIsaFamily::BlackwellConsumerMmaTma).map_err(RecurrencePlanError::Legalize)
        }
        _ => Ok(facts),
    }
}

/// Compare the serial work of one walk with the throughput bound from
/// total work across the chip. Every CTA reloads the head's keys, even
/// when its state occupies only a stripe of the values.
struct StateGrid {
    waves: u64,
    active: u64,
    work: u128,
}

fn state_grid(
    facts: NvidiaTargetFacts, threads: u32, smem: u32, tmem: u32,
    blocks: u64, dk: u32, bv: u32,
) -> Option<StateGrid> {
    let mut resident = (facts.resident_threads / threads).min(facts.max_smem_bytes / smem);
    if let Some(tiles) = facts.max_tmem_columns.checked_div(tmem) {
        resident = resident.min(tiles);
    }
    let sms = u64::from(facts.multiprocessors);
    let slots = std::num::NonZeroU64::new(sms * u64::from(resident))?;
    let waves = blocks.div_ceil(slots.get());
    let width = u128::from(dk) + u128::from(bv);
    let work = (u128::from(waves) * width).max((u128::from(blocks) * width).div_ceil(u128::from(sms)));
    let active = (blocks / sms).clamp(1, u64::from(resident));
    Some(StateGrid { waves, active, work })
}

/// Select a certified physical tile. Independent columns of a state
/// gradient may occupy separate SMs. A WY key CTA can iterate over
/// equal stripes of one head, keeping the score gradient. The request
/// retains the logical width for global strides.
pub fn select_recurrence_tile(
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<RecurrenceLaunchPlan, RecurrencePlanError> {
    if req.kind == RecurrenceKernelKind::ChunkBwdWyKey {
        let stripe = |width| {
            if req.delta_rule && req.requested_value_block == 0 && req.value_dim != 0
                && let Ok(full) = derive_recurrence_plan(wy_tile(req, width, req.value_dim), facts)
            {
                return Ok(full);
            }
            derive_recurrence_plan(wy_tile(req, width, req.requested_value_block), facts)
        };
        match stripe(req.key_dim) {
            Err(RecurrencePlanError::SmemBudgetExceeded) => {}
            full => return full,
        }
        for n in (1..req.key_dim / 16).rev() {
            let width = n * 16;
            if req.key_dim.is_multiple_of(width) && let Ok(plan) = stripe(width) {
                return Ok(plan);
            }
        }
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let first = derive_recurrence_plan(req, facts)?;
    if req.kind != RecurrenceKernelKind::ChunkBwdDqDh || req.requested_value_block != 0 {
        return Ok(first);
    }
    let heads = u64::from(req.batch) * u64::from(req.num_heads);
    let alternatives = chunk_fwd::value_blocks(req)
        .filter(|&bv| bv != first.value_block)
        .filter_map(|bv| {
            derive_recurrence_plan(RecurrencePlanRequest { requested_value_block: bv, ..req }, facts).ok()
        });
    std::iter::once(first).chain(alternatives).filter_map(|plan| {
        let bv = plan.value_block;
        let blocks = heads * u64::from(req.value_dim / bv);
        let grid = state_grid(facts, plan.threads_per_block, plan.smem_bytes, plan.tmem_columns, blocks, req.key_dim, bv)?;
        Some((grid.work, plan))
    }).min_by_key(|&(cost, plan)| (cost, std::cmp::Reverse(plan.value_block)))
        .map(|(_, plan)| plan)
        .ok_or(RecurrencePlanError::SmemBudgetExceeded)
}

/// Chunkwise recurrence stage lowered to its own specialized kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecurrenceStage {
    /// Chunk-local `(I + A)^-1` triangular solve + weighted `w`, `u`.
    IntraChunkSolve,
    /// Ordered sequential carry across chunks updating `[Dk, Bv]` FP32 memory state `H`.
    InterChunkState,
    /// Parallel per-chunk output `Q_c @ H_c` scaled by chunk decay.
    ChunkOutput,
}

/// Decay parameterization matching Dew's `recurrence.Hooks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecayKind {
    None,
    PerHead,
    PerKeyDim,
}

/// Emission-free ISA plan, launch geometry, and formal launch ABI shared by Stage 4 recurrence
/// plan-only admission and compile-time PTX emission.
#[derive(Debug, Clone)]
pub struct PlannedRecurrenceKernel {
    pub target_sm: TargetSm,
    pub isa_plan: LegalizedIsaPlan,
    pub launch_plan: Option<RecurrenceLaunchPlan>,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub formal_abi: FormalKernelAbi,
    pub(crate) kernel_name: String,
    pub(crate) params: Vec<PtxParam>,
}

/// Legalizes a Stage 4 recurrence ISA request against caller-supplied `facts`, enforcing
/// `facts.target_sm == req.target_sm`.
pub(crate) fn legalize_recurrence_request(
    req: IsaRequest,
    facts: NvidiaTargetFacts,
) -> Result<LegalizedIsaPlan, RecurrencePlanError> {
    if facts.target_sm != req.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    legalize_nvidia_request_with_facts(req, facts).map_err(RecurrencePlanError::Legalize)
}

/// Certifies an assembled recurrence kernel body using the [`PlannedRecurrenceKernel`] produced
/// by its corresponding `plan_*_with_facts` planner.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_planned_recurrence_kernel(
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    planned: PlannedRecurrenceKernel,
    min_cta_per_sm: u32,
    extern_shared_sym: Option<String>,
    reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    if facts.target_sm != planned.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily.into());
    }
    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([planned.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(min_cta_per_sm),
            reqnctapercluster: None,
        },
        extern_shared_sym,
        reg_decls,
        body: body.into(),
    };
    certify_kernel(
        emitter,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

/// Unified Recurrence lowering specification shared across ALL NVIDIA generations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurrenceCodegenSpec {
    pub symbol: String,
    pub target_sm: TargetSm,
    pub stage: RecurrenceStage,
    pub decay: DecayKind,
    pub delta_rule: bool,
    pub dtype: MmaDType,
    pub chunk_size: u32,
    pub key_dim: u32,
    pub value_block: u32,
    pub stages: u32,
    pub uses_pdl: bool,
    pub swizzle: SwizzleMode,
}

impl RecurrenceCodegenSpec {
    /// Derives the hardware-legal TMA swizzle for the V/H operand (`tmap_v`), preserving
    /// `self.swizzle` when legal for `self.value_block` and otherwise deriving `value_block`'s
    /// own widest legal swizzle.
    pub fn v_swizzle(&self, family: NvidiaIsaFamily) -> SwizzleMode {
        derive_chunked_v_swizzle(family, self.dtype, self.value_block, self.swizzle)
    }

    /// Derives exact SMEM, TMEM, and thread budgets from `(target_sm, stage, chunk_size, key_dim, value_block)`
    /// via the shared Aeneas-verified `plan::derive_chunked_recurrence_resources` single source of truth.
    pub fn to_isa_request(&self) -> Result<(IsaRequest, u32, u32, u32, bool), IsaLegalityError> {
        let family = isa_family_for(self.target_sm)?;
        let uses_tma = target_supports_tma(self.target_sm);
        if uses_tma {
            let v_outer = match self.stage {
                RecurrenceStage::ChunkOutput => self.key_dim,
                RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => {
                    self.chunk_size
                }
            };
            if tma_outer_box_dim(self.chunk_size) == 0 || tma_outer_box_dim(v_outer) == 0 {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.chunk_size,
                    tile_n: self.value_block,
                    tile_k: self.key_dim,
                });
            }
            check_tma_swizzle_row(self.target_sm, self.dtype, self.key_dim, self.swizzle)?;
            check_tma_swizzle_row(
                self.target_sm,
                self.dtype,
                self.value_block,
                self.v_swizzle(family),
            )?;
        }
        let cfg = ChunkedRecurrenceConfig {
            family,
            stage: self.stage,
            decay: self.decay,
            dtype: self.dtype,
            chunk_size: self.chunk_size,
            key_dim: self.key_dim,
            value_block: self.value_block,
            stages: self.stages,
        };
        let res = derive_chunked_recurrence_resources(cfg).map_err(|err| match err {
            RecurrencePlanError::UnsupportedDTypeOnTarget => {
                IsaLegalityError::UnsupportedDTypeForTarget
            }
            RecurrencePlanError::SmemBudgetExceeded | RecurrencePlanError::TmemBudgetExceeded => {
                IsaLegalityError::ArithmeticOverflow
            }
            RecurrencePlanError::Legalize(e) => e,
            _ => {
                let (tile_m, tile_n, tile_k) = match self.stage {
                    RecurrenceStage::IntraChunkSolve => {
                        (self.chunk_size, self.chunk_size, self.key_dim)
                    }
                    RecurrenceStage::InterChunkState => {
                        (self.key_dim, self.value_block, self.chunk_size)
                    }
                    RecurrenceStage::ChunkOutput => {
                        (self.chunk_size, self.value_block, self.key_dim)
                    }
                };
                IsaLegalityError::TileAlignmentInvalid {
                    tile_m,
                    tile_n,
                    tile_k,
                }
            }
        })?;

        let req = IsaRequest {
            target_sm: self.target_sm,
            mma_dtype: self.dtype,
            tile_m: res.tile_m,
            tile_n: res.tile_n,
            tile_k: res.tile_k,
            stages: self.stages,
            smem_bytes: res.smem_bytes,
            tmem_columns: res.tmem_columns,
            threads_per_block: res.threads_per_block,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_tma,
            uses_mma: !res.direct_pkd_gram,
            uses_cta_group_2: false,
            uses_clc: false,
            uses_pdl: self.uses_pdl,
        };
        Ok((
            req,
            res.smem_bytes,
            res.tmem_columns,
            res.threads_per_block,
            uses_tma,
        ))
    }
}

/// Plans a chunked recurrence kernel against caller-supplied `facts` without emitting PTX or
/// running `audit_protocol`.
pub fn plan_recurrence_with_facts(
    spec: &RecurrenceCodegenSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, EmitError<RecurrencePlanError>> {
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily.into());
    }
    let (req, smem_bytes, tmem_columns, threads_per_block, uses_tma) =
        spec.to_isa_request().map_err(RecurrencePlanError::Legalize)?;
    let isa_plan = legalize_recurrence_request(req, facts)?;
    let formal_abi = build_recurrence_formal_abi(
        spec,
        isa_plan.family,
        smem_bytes,
        threads_per_block,
        uses_tma,
    )
    .map_err(EmitError::<RecurrencePlanError>::Internal)?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: None,
        tmem_columns,
        threads_per_block,
        formal_abi,
        kernel_name: spec.symbol.clone(),
        params: Vec::new(),
    })
}

/// Legalizes `spec` through `legalize_nvidia_request_with_facts` and emits native Recurrence PTX.
pub fn emit_recurrence_ptx(
    spec: &RecurrenceCodegenSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_ptx_with_facts(spec, facts)
}

/// Emits Recurrence PTX planned for the device `facts` describe.
pub fn emit_recurrence_ptx_with_facts(
    spec: &RecurrenceCodegenSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let planned = plan_recurrence_with_facts(spec, facts)?;

    let mut kernel = match planned.isa_plan.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_blackwell_tcgen05_rec_kernel(spec, planned.tmem_columns, planned.threads_per_block)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            build_hopper_wgmma_rec_kernel(spec, planned.threads_per_block)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            build_mma_sync_rec_kernel(spec, planned.threads_per_block, true)
        }
        NvidiaIsaFamily::AmpereAdaMmaSync => {
            build_mma_sync_rec_kernel(spec, planned.threads_per_block, false)
        }
    };

    if spec.stage == RecurrenceStage::IntraChunkSolve {
        kernel.reg_decls.extend(inverse::registers(spec.chunk_size));
    }
    certify_kernel(
        Emitter::Recurrence,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

fn build_recurrence_formal_abi(
    spec: &RecurrenceCodegenSpec,
    family: NvidiaIsaFamily,
    smem_bytes: u32,
    threads_per_block: u32,
    uses_tma: bool,
) -> Result<crate::codegen::abi::FormalKernelAbi, String> {
    use crate::codegen::abi::{
        DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
        ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
    };
    use crate::codegen::tma::BufferDType;

    let in_mask = mma_dtype_mask(spec.dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let csize = spec.chunk_size;
    // A sequence's chunks, its last a tail of fewer tokens where `C` does not divide them.
    let num_chunks_dim = DimConstraint::CeilDivArgDim {
        arg: 0,
        dim: 1,
        div: csize as u16,
    };
    let k_spec = FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: [d_any, d_any, DimConstraint::LogicalFixed(spec.key_dim.into()), d_any, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let v_seq_dim = match spec.stage {
        // Each chunk's state, `Dk` rows a chunk.
        RecurrenceStage::ChunkOutput => DimConstraint::CeilDivMulArgDim {
            arg: 0,
            dim: 1,
            div: csize as u16,
            mul: spec.key_dim as u16,
        },
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => {
            DimConstraint::EqArgDim { arg: 0, dim: 1 }
        }
    };
    let v_spec = FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, v_seq_dim, DimConstraint::LogicalFixed(spec.value_block.into()), d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) };
    let g_spec = match spec.decay {
        DecayKind::PerHead => FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, num_chunks_dim, DimConstraint::Fixed(csize.into()), d_any, DimConstraint::AnyPos], same_dtype_as_arg: None },
        DecayKind::PerKeyDim => FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, num_chunks_dim, DimConstraint::Fixed(csize.into()), DimConstraint::Fixed(spec.key_dim.into()), DimConstraint::AnyPos], same_dtype_as_arg: None },
        DecayKind::None => FormalBufferSpec { dtype_mask: f32_mask, rank: None, dims: [d_any, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None },
    };
    let mut arg_specs = vec![k_spec, v_spec, g_spec];
    let mut param_roles = if uses_tma {
        vec![FormalParamRole::TmaInput(0), FormalParamRole::TmaInput(1)]
    } else {
        vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)]
    };
    param_roles.extend([
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
    ]);
    let mut scalar_rules = vec![
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ];
    if spec.delta_rule {
        param_roles.push(FormalParamRole::DeviceArg(3));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, num_chunks_dim, DimConstraint::Fixed(csize.into()), d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let (out_d2, out_d3) = match spec.stage {
        RecurrenceStage::IntraChunkSolve => (csize, csize),
        RecurrenceStage::InterChunkState => (spec.key_dim, spec.value_block),
        RecurrenceStage::ChunkOutput => (csize, spec.value_block),
    };
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(4),
        dims: [
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            num_chunks_dim,
            DimConstraint::Fixed(out_d2.into()),
            DimConstraint::Fixed(out_d3.into()),
            d_any,
        ],
        same_dtype_as_arg: None,
    }];

    let v_swz = spec.v_swizzle(family);
    let tma_expectations = if uses_tma {
        let v_outer = match spec.stage {
            RecurrenceStage::ChunkOutput => spec.key_dim,
            RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => spec.chunk_size,
        };
        let k_outer_box = tma_outer_box_dim(spec.chunk_size);
        let v_outer_box = tma_outer_box_dim(v_outer);
        vec![
            derive_expected_tma_spec(0, 3, k_outer_box, spec.key_dim, spec.dtype, spec.swizzle)?,
            derive_expected_tma_spec(1, 3, v_outer_box, spec.value_block, spec.dtype, v_swz)?,
        ]
    } else {
        Vec::new()
    };

    let grid_x = match spec.stage {
        RecurrenceStage::InterChunkState => GridDimRule::Fixed(1),
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::ChunkOutput => {
            GridDimRule::CeilDivArgDim {
                arg: 0,
                dim: 1,
                div: csize * spec.stages,
                mul: 1,
            }
        }
    };

    Ok(FormalKernelAbi { param_roles,
    scalar_rules,
    tma_expectations,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads_per_block, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        grid_x,
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes,
    subbyte_fp4: spec.dtype.is_block_scaled_fp4(),
    starts: Default::default(), ptx_blake3: [0u8; 32], })
}

fn recurrence_params(spec: &RecurrenceCodegenSpec, uses_tma: bool) -> Vec<PtxParam> {
    let mut params = if uses_tma {
        vec![
            PtxParam { name: "tmap_k".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "tmap_v".into(), kind: PtxParamKind::TensorMap },
        ]
    } else {
        vec![
            PtxParam { name: "ptr_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "ptr_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        ]
    };
    params.extend([
        PtxParam { name: "ptr_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "ptr_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "seq_len".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    if spec.delta_rule {
        params.push(PtxParam { name: "ptr_beta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    params
}

/// Loads `exp2(g)` into `decay_dst` and optional `beta` into `beta_dst` for `(bh, chunk, tok_reg, key_row_reg)`.
/// - `PerHead`: `ptr_g[bh, chunk, tok_reg]`
/// - `PerKeyDim`: `ptr_g[bh, chunk, tok_reg, key_row_reg]` (only valid where `row` indexes `key_dim`,
///   i.e., `InterChunkState`; for `IntraChunkSolve`/`ChunkOutput`, per-key-dim decay is pre-applied
///   to `K`/`Q` before contraction so no scalar post-multiplier is loaded here).
/// - `delta_rule`: `ptr_beta[bh, chunk, tok_reg]`
#[allow(clippy::too_many_arguments)]
fn emit_load_row_decay_and_beta(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    tok_reg: &str,
    key_row_reg: &str,
    decay_dst: &str,
    beta_dst: &str,
    load_decay: bool,
    load_beta: bool,
) {
    if load_decay && !matches!(spec.decay, DecayKind::None) {
        body.push("mul.lo.u32 %r_g_tok, %r_chunk, %r_csize;".into());
        body.push(format!("add.u32 %r_g_tok, %r_g_tok, {tok_reg};"));
        body.push("mul.wide.u32 %rd_off, %r_bh, %r_nchunks;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.chunk_size));
        body.push("cvt.u64.u32 %rd_tmp, %r_g_tok;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
        if matches!(spec.decay, DecayKind::PerKeyDim) {
            body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.key_dim));
            body.push(format!("cvt.u64.u32 %rd_tmp, {key_row_reg};"));
            body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
        }
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_g, [%rd_ptr];".into());
        body.push(format!("ex2.approx.f32 {decay_dst}, %f_g;"));
    }
    if load_beta && spec.delta_rule {
        body.push("mul.lo.u32 %r_g_tok, %r_chunk, %r_csize;".into());
        body.push(format!("add.u32 %r_g_tok, %r_g_tok, {tok_reg};"));
        body.push("mul.wide.u32 %rd_off, %r_bh, %r_nchunks;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.chunk_size));
        body.push("cvt.u64.u32 %rd_tmp, %r_g_tok;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
        body.push(format!("ld.global.f32 {beta_dst}, [%rd_ptr];"));
    }
}

/// Whether a recurrence `(stage, decay)` uses exact FP32 relative-exponent evaluation
/// `exp2(g[r,d] - g[c,d])` directly in SMEM (scalar FP32 Gram arithmetic, no tensor-core MMA).
pub const fn recurrence_stage_uses_direct_pkd_intra_gram(
    stage: RecurrenceStage,
    decay: DecayKind,
) -> bool {
    matches!(stage, RecurrenceStage::IntraChunkSolve) && matches!(decay, DecayKind::PerKeyDim)
}

/// Whether `IntraChunkSolve` uses exact FP32 relative-exponent evaluation `exp2(g[r,d] - g[c,d])`
/// directly in SMEM (avoiding `exp2(-g)` overflow in narrowed FP16/BF16/FP8 `K` tiles).
const fn uses_direct_pkd_intra_gram(spec: &RecurrenceCodegenSpec) -> bool {
    recurrence_stage_uses_direct_pkd_intra_gram(spec.stage, spec.decay)
}

/// Computes the SMEM byte address of element pair `(row_reg, pc_reg)` inside `%r_k_addr`
/// (`[chunk_size, key_dim]`, swizzled when `uses_tma` else row-major) into `dst_addr_reg`.
#[allow(clippy::too_many_arguments)]
fn emit_smem_k_pair_addr(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    uses_tma: bool,
    row_reg: &str,
    pc_reg: &str,
    dst_addr_reg: &str,
) {
    let pairs_per_row = spec.key_dim / 2;
    let pair_bytes = spec.dtype.checked_tile_bytes(2).unwrap_or(4);
    let row_bytes = spec.dtype.checked_tile_bytes(spec.key_dim).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.key_dim);
    if !uses_tma {
        body.push(format!("mad.lo.u32 %r_pkd_off, {row_reg}, {pairs_per_row}, {pc_reg};"));
        body.push(format!("mul.lo.u32 %r_pkd_off, %r_pkd_off, {pair_bytes};"));
    } else {
        body.push(format!("mul.lo.u32 %r_pkd_cb, {pc_reg}, {pair_bytes};"));
        if atom_bytes < row_bytes {
            if atom_bytes.is_power_of_two() {
                let sh = atom_bytes.trailing_zeros();
                let mask = atom_bytes - 1;
                body.push(format!("shr.u32 %r_pkd_atom, %r_pkd_cb, {sh};"));
                body.push(format!("and.b32 %r_pkd_in, %r_pkd_cb, {mask};"));
            } else {
                body.push(format!("div.u32 %r_pkd_atom, %r_pkd_cb, {atom_bytes};"));
                body.push(format!("rem.u32 %r_pkd_in, %r_pkd_cb, {atom_bytes};"));
            }
            body.push(format!("mad.lo.u32 %r_pkd_off, {row_reg}, {atom_bytes}, %r_pkd_in;"));
            emit_tma_swizzle(body, "%r_pkd_off", "%r_pkd_swz", spec.swizzle);
            body.push(format!(
                "mad.lo.u32 %r_pkd_off, %r_pkd_atom, {}, %r_pkd_off;",
                spec.chunk_size * atom_bytes
            ));
        } else {
            body.push(format!("mad.lo.u32 %r_pkd_off, {row_reg}, {atom_bytes}, %r_pkd_cb;"));
            emit_tma_swizzle(body, "%r_pkd_off", "%r_pkd_swz", spec.swizzle);
        }
    }
    body.push(format!("add.u32 {dst_addr_reg}, %r_k_addr, %r_pkd_off;"));
}

/// Loads one element pair from SMEM `[addr_reg]` and unpacks it to two FP32 registers `(dst0, dst1)`.
fn emit_smem_k_pair_unpack_f32(
    body: &mut Vec<String>,
    dtype: MmaDType,
    addr_reg: &str,
    dst0: &str,
    dst1: &str,
) {
    match dtype {
        MmaDType::Bf16 => body.extend([
            format!("ld.shared.b32 %r_pkd_w, [{addr_reg}];"),
            "shl.b32 %r_pkd_t, %r_pkd_w, 16;".into(),
            format!("mov.b32 {dst0}, %r_pkd_t;"),
            "and.b32 %r_pkd_t, %r_pkd_w, 0xFFFF0000;".into(),
            format!("mov.b32 {dst1}, %r_pkd_t;"),
        ]),
        MmaDType::F16 => body.extend([
            format!("ld.shared.b32 %r_pkd_w, [{addr_reg}];"),
            "mov.b32 {%h_pkd0, %h_pkd1}, %r_pkd_w;".into(),
            format!("cvt.f32.f16 {dst0}, %h_pkd0;"),
            format!("cvt.f32.f16 {dst1}, %h_pkd1;"),
        ]),
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
            let unpack = if matches!(dtype, MmaDType::F8E5M2) {
                "cvt.rn.f16x2.e5m2x2"
            } else {
                "cvt.rn.f16x2.e4m3x2"
            };
            body.extend([
                format!("ld.shared.b16 %h_pkd0, [{addr_reg}];"),
                format!("{unpack} %r_pkd_w, %h_pkd0;"),
                "mov.b32 {%h_pkd0, %h_pkd1}, %r_pkd_w;".into(),
                format!("cvt.f32.f16 {dst0}, %h_pkd0;"),
                format!("cvt.f32.f16 {dst1}, %h_pkd1;"),
            ]);
        }
        MmaDType::Tf32 => body.push(format!("ld.shared.v2.f32 {{{dst0}, {dst1}}}, [{addr_reg}];")),
        MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
    }
}

/// Cooperatively applies exact chunk decay to the SMEM `K`/`Q` tile in-place (`%r_k_addr`):
/// - `ChunkOutput` + `PerKeyDim`: `Q[r, d] *= exp2(g[bh, chunk, r, d])` (`g <= 0` -> `(0, 1]`)
/// - `InterChunkState` + `PerHead`: `K[r, d] *= exp2(g[bh, chunk, C-1] - g[bh, chunk, r])` (`<= 0`)
/// - `InterChunkState` + `PerKeyDim`: `K[r, d] *= exp2(g[bh, chunk, C-1, d] - g[bh, chunk, r, d])`
///
/// MUST be reached by ALL `active_threads` participating in `bar_stmt`.
#[allow(clippy::too_many_arguments)]
fn emit_apply_chunk_smem_decay(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    uses_tma: bool,
    needs_proxy_fence: bool,
    tid_reg: &str,
    active_threads: u32,
    bar_stmt: &str,
    tag: &str,
) {
    let is_inter = matches!(spec.stage, RecurrenceStage::InterChunkState);
    let is_out_pkd = matches!(spec.stage, RecurrenceStage::ChunkOutput)
        && matches!(spec.decay, DecayKind::PerKeyDim);
    let is_inter_dec = is_inter && !matches!(spec.decay, DecayKind::None);
    if !is_out_pkd && !is_inter_dec {
        return;
    }
    let pairs_per_row = spec.key_dim / 2;
    let total_pairs = spec.chunk_size * pairs_per_row;
    let is_per_head = matches!(spec.decay, DecayKind::PerHead);
    let chunk_g_bytes = if is_per_head {
        u64::from(spec.chunk_size) * 4
    } else {
        u64::from(spec.chunk_size) * u64::from(spec.key_dim) * 4
    };

    body.extend([
        "mul.wide.u32 %rd_g_chunk, %r_bh, %r_nchunks;".into(),
        "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
        "add.u64 %rd_g_chunk, %rd_g_chunk, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_g_chunk, %rd_g_chunk, {chunk_g_bytes};"),
        "add.u64 %rd_g_chunk, %rd_g, %rd_g_chunk;".into(),
    ]);
    if is_per_head {
        body.extend([
            format!("add.u64 %rd_pkd_g, %rd_g_chunk, {};", (spec.chunk_size - 1) * 4),
            "ld.global.f32 %f_g1, [%rd_pkd_g];".into(),
        ]);
    }
    body.extend([
        format!("mov.u32 %r_pkd_idx, {tid_reg};"),
        format!("L_{tag}_PKD_LOOP:"),
        format!("setp.ge.u32 %p_pkd_done, %r_pkd_idx, {total_pairs};"),
        format!("@%p_pkd_done bra L_{tag}_PKD_DONE;"),
    ]);
    if pairs_per_row.is_power_of_two() {
        let sh = pairs_per_row.trailing_zeros();
        let mask = pairs_per_row - 1;
        body.push(format!("shr.u32 %r_pkd_row, %r_pkd_idx, {sh};"));
        body.push(format!("and.b32 %r_pkd_pc, %r_pkd_idx, {mask};"));
    } else {
        body.push(format!("div.u32 %r_pkd_row, %r_pkd_idx, {pairs_per_row};"));
        body.push(format!("rem.u32 %r_pkd_pc, %r_pkd_idx, {pairs_per_row};"));
    }
    emit_smem_k_pair_addr(body, spec, uses_tma, "%r_pkd_row", "%r_pkd_pc", "%r_pkd_src");
    emit_smem_k_pair_unpack_f32(body, spec.dtype, "%r_pkd_src", "%f_x0", "%f_x1");
    if is_per_head {
        // `InterChunkState` + `PerHead`: scale `K[row, :]` by `exp2(g_end - g_row)`.
        body.extend([
            "shl.b32 %r_pkd_g_off, %r_pkd_row, 2;".into(),
            "cvt.u64.u32 %rd_tmp, %r_pkd_g_off;".into(),
            "add.u64 %rd_pkd_g, %rd_g_chunk, %rd_tmp;".into(),
            "ld.global.f32 %f_g0, [%rd_pkd_g];".into(),
            "sub.f32 %f_d0, %f_g1, %f_g0;".into(),
            "ex2.approx.f32 %f_d0, %f_d0;".into(),
            "mov.f32 %f_d1, %f_d0;".into(),
        ]);
    } else if is_inter {
        // `InterChunkState` + `PerKeyDim`: scale `K[row, d]` by `exp2(g_end[d] - g[row, d])`.
        let last_row_pairs = (spec.chunk_size - 1) * pairs_per_row;
        body.extend([
            "shl.b32 %r_pkd_g_off, %r_pkd_idx, 3;".into(),
            "cvt.u64.u32 %rd_tmp, %r_pkd_g_off;".into(),
            "add.u64 %rd_pkd_g, %rd_g_chunk, %rd_tmp;".into(),
            "ld.global.v2.f32 {%f_g0, %f_g1}, [%rd_pkd_g];".into(),
            format!("add.u32 %r_pkd_g_off, %r_pkd_pc, {last_row_pairs};"),
            "shl.b32 %r_pkd_g_off, %r_pkd_g_off, 3;".into(),
            "cvt.u64.u32 %rd_tmp, %r_pkd_g_off;".into(),
            "add.u64 %rd_pkd_g, %rd_g_chunk, %rd_tmp;".into(),
            "ld.global.v2.f32 {%f_d0, %f_d1}, [%rd_pkd_g];".into(),
            "sub.f32 %f_g0, %f_d0, %f_g0;".into(),
            "sub.f32 %f_g1, %f_d1, %f_g1;".into(),
            "ex2.approx.f32 %f_d0, %f_g0;".into(),
            "ex2.approx.f32 %f_d1, %f_g1;".into(),
        ]);
    } else {
        // `ChunkOutput` + `PerKeyDim`: scale `Q[row, d]` by `exp2(g[row, d])`.
        body.extend([
            "shl.b32 %r_pkd_g_off, %r_pkd_idx, 3;".into(),
            "cvt.u64.u32 %rd_tmp, %r_pkd_g_off;".into(),
            "add.u64 %rd_pkd_g, %rd_g_chunk, %rd_tmp;".into(),
            "ld.global.v2.f32 {%f_g0, %f_g1}, [%rd_pkd_g];".into(),
            "ex2.approx.f32 %f_d0, %f_g0;".into(),
            "ex2.approx.f32 %f_d1, %f_g1;".into(),
        ]);
    }
    body.extend([
        "mul.f32 %f_y0, %f_x0, %f_d0;".into(),
        "mul.f32 %f_y1, %f_x1, %f_d1;".into(),
    ]);
    match spec.dtype {
        MmaDType::Bf16 => body.extend([
            "cvt.rn.bf16x2.f32 %r_pkd_w, %f_y1, %f_y0;".into(),
            "st.shared.b32 [%r_pkd_src], %r_pkd_w;".into(),
        ]),
        MmaDType::F16 => body.extend([
            "cvt.rn.f16x2.f32 %r_pkd_w, %f_y1, %f_y0;".into(),
            "st.shared.b32 [%r_pkd_src], %r_pkd_w;".into(),
        ]),
        MmaDType::F8E4M3 => body.extend([
            "cvt.rn.satfinite.e4m3x2.f32 %h_pkd0, %f_y1, %f_y0;".into(),
            "st.shared.b16 [%r_pkd_src], %h_pkd0;".into(),
        ]),
        MmaDType::F8E5M2 => body.extend([
            "cvt.rn.satfinite.e5m2x2.f32 %h_pkd0, %f_y1, %f_y0;".into(),
            "st.shared.b16 [%r_pkd_src], %h_pkd0;".into(),
        ]),
        MmaDType::Tf32 => body.push("st.shared.v2.f32 [%r_pkd_src], {%f_y0, %f_y1};".into()),
        MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
    }
    body.extend([
        format!("add.u32 %r_pkd_idx, %r_pkd_idx, {active_threads};"),
        format!("bra L_{tag}_PKD_LOOP;"),
        format!("L_{tag}_PKD_DONE:"),
    ]);
    if needs_proxy_fence {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push(bar_stmt.to_string());
}

/// Evaluates the strictly lower-triangular `IntraChunkSolve` Gram matrix for `DecayKind::PerKeyDim`
/// directly in FP32 using exact relative exponents:
///   `A[r, c] = (r > c) ? beta[r] * sum_d K[r, d] * K[c, d] * exp2(g[r, d] - g[c, d]) : 0`
/// writing all `C x C` FP32 entries into SMEM `smem_tri_off`. Because `g[r, d] - g[c, d] <= 0` for
/// cumulative log2 decays (`r > c`), intermediate exponents remain bounded in `(0, 1]` and never
/// overflow FP16/BF16/FP8 (eliminating `exp2(-g)` entirely).
#[allow(clippy::too_many_arguments)]
fn emit_per_key_dim_intra_gram_to_smem(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    uses_tma: bool,
    smem_tri_off: u32,
    tid_reg: &str,
    active_threads: u32,
    tag: &str,
) {
    let csize = spec.chunk_size;
    let total_elems = csize * csize;
    let pairs_per_row = spec.key_dim / 2;
    let chunk_g_bytes = u64::from(csize) * u64::from(spec.key_dim) * 4;

    body.extend([
        format!("add.u32 %r_tri_base, %r_smem32, {smem_tri_off};"),
        "mul.wide.u32 %rd_g_chunk, %r_bh, %r_nchunks;".into(),
        "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
        "add.u64 %rd_g_chunk, %rd_g_chunk, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_g_chunk, %rd_g_chunk, {chunk_g_bytes};"),
        "add.u64 %rd_g_chunk, %rd_g, %rd_g_chunk;".into(),
        format!("mov.u32 %r_pkd_idx, {tid_reg};"),
        format!("L_{tag}_PKD_GRAM_LOOP:"),
        format!("setp.ge.u32 %p_pkd_done, %r_pkd_idx, {total_elems};"),
        format!("@%p_pkd_done bra L_{tag}_PKD_GRAM_DONE;"),
    ]);
    if csize.is_power_of_two() {
        let sh = csize.trailing_zeros();
        let mask = csize - 1;
        body.push(format!("shr.u32 %r_pkd_row, %r_pkd_idx, {sh};"));
        body.push(format!("and.b32 %r_tri_c, %r_pkd_idx, {mask};"));
    } else {
        body.push(format!("div.u32 %r_pkd_row, %r_pkd_idx, {csize};"));
        body.push(format!("rem.u32 %r_tri_c, %r_pkd_idx, {csize};"));
    }
    body.extend([
        "shl.b32 %r_tri_idx, %r_pkd_idx, 2;".into(),
        "add.u32 %r_tri_ptr, %r_tri_base, %r_tri_idx;".into(),
        "setp.gt.u32 %p_strict_lt, %r_pkd_row, %r_tri_c;".into(),
        format!("@%p_strict_lt bra L_{tag}_PKD_GRAM_LOWER;"),
        "mov.f32 %f_a, 0f00000000;".into(),
        "st.shared.f32 [%r_tri_ptr], %f_a;".into(),
        format!("bra L_{tag}_PKD_GRAM_NEXT;"),
        format!("L_{tag}_PKD_GRAM_LOWER:"),
        "mov.f32 %f_a, 0f00000000;".into(),
        "mov.u32 %r_pkd_pc, 0;".into(),
        format!("L_{tag}_PKD_GRAM_D:"),
        format!("setp.ge.u32 %p_j_end, %r_pkd_pc, {pairs_per_row};"),
        format!("@%p_j_end bra L_{tag}_PKD_GRAM_D_DONE;"),
    ]);
    emit_smem_k_pair_addr(body, spec, uses_tma, "%r_pkd_row", "%r_pkd_pc", "%r_pkd_src");
    emit_smem_k_pair_unpack_f32(body, spec.dtype, "%r_pkd_src", "%f_x0", "%f_x1");
    emit_smem_k_pair_addr(body, spec, uses_tma, "%r_tri_c", "%r_pkd_pc", "%r_pkd_dst");
    emit_smem_k_pair_unpack_f32(body, spec.dtype, "%r_pkd_dst", "%f_y0", "%f_y1");
    body.extend([
        format!("mad.lo.u32 %r_pkd_g_off, %r_pkd_row, {pairs_per_row}, %r_pkd_pc;"),
        "shl.b32 %r_pkd_g_off, %r_pkd_g_off, 3;".into(),
        "cvt.u64.u32 %rd_tmp, %r_pkd_g_off;".into(),
        "add.u64 %rd_pkd_g, %rd_g_chunk, %rd_tmp;".into(),
        "ld.global.v2.f32 {%f_g0, %f_g1}, [%rd_pkd_g];".into(),
        format!("mad.lo.u32 %r_pkd_g_off, %r_tri_c, {pairs_per_row}, %r_pkd_pc;"),
        "shl.b32 %r_pkd_g_off, %r_pkd_g_off, 3;".into(),
        "cvt.u64.u32 %rd_tmp, %r_pkd_g_off;".into(),
        "add.u64 %rd_pkd_g, %rd_g_chunk, %rd_tmp;".into(),
        "ld.global.v2.f32 {%f_d0, %f_d1}, [%rd_pkd_g];".into(),
        "sub.f32 %f_g0, %f_g0, %f_d0;".into(),
        "sub.f32 %f_g1, %f_g1, %f_d1;".into(),
        "ex2.approx.f32 %f_g0, %f_g0;".into(),
        "ex2.approx.f32 %f_g1, %f_g1;".into(),
        "mul.f32 %f_x0, %f_x0, %f_y0;".into(),
        "mul.f32 %f_x1, %f_x1, %f_y1;".into(),
        "fma.rn.f32 %f_a, %f_x0, %f_g0, %f_a;".into(),
        "fma.rn.f32 %f_a, %f_x1, %f_g1, %f_a;".into(),
        "add.u32 %r_pkd_pc, %r_pkd_pc, 1;".into(),
        format!("bra L_{tag}_PKD_GRAM_D;"),
        format!("L_{tag}_PKD_GRAM_D_DONE:"),
    ]);
    if spec.delta_rule {
        emit_load_row_decay_and_beta(
            body,
            spec,
            "%r_pkd_row",
            "%r_pkd_row",
            "%f_decay0",
            "%f_beta0",
            false,
            true,
        );
        body.push("mul.f32 %f_a, %f_a, %f_beta0;".into());
    }
    body.extend([
        "st.shared.f32 [%r_tri_ptr], %f_a;".into(),
        format!("L_{tag}_PKD_GRAM_NEXT:"),
        format!("add.u32 %r_pkd_idx, %r_pkd_idx, {active_threads};"),
        format!("bra L_{tag}_PKD_GRAM_LOOP;"),
        format!("L_{tag}_PKD_GRAM_DONE:"),
    ]);
}

/// Cooperatively caches `g[bh, chunk, 0..chunk_size]` into SMEM at `smem_g_off` so `IntraChunkSolve`
/// can evaluate exact causal relative decay `exp2(g[r] - g[c])` with zero redundant global reads.
/// MUST be reached by ALL `active_threads` participating in `bar_stmt`.
fn emit_load_chunk_per_head_g_to_smem(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    smem_g_off: u32,
    tid_reg: &str,
    active_threads: u32,
    bar_stmt: &str,
    tag: &str,
) {
    if !matches!(spec.stage, RecurrenceStage::IntraChunkSolve)
        || !matches!(spec.decay, DecayKind::PerHead)
    {
        return;
    }
    let csize = spec.chunk_size;
    body.extend([
        format!("add.u32 %r_g_smem, %r_smem32, {smem_g_off};"),
        "mul.wide.u32 %rd_off, %r_bh, %r_nchunks;".into(),
        "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
        "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_off, %rd_off, {};", csize * 4),
        "add.u64 %rd_ptr, %rd_g, %rd_off;".into(),
        format!("mov.u32 %r_g_tok, {tid_reg};"),
        format!("L_{tag}_LOAD_G:"),
        format!("setp.ge.u32 %p_tri_end, %r_g_tok, {csize};"),
        format!("@%p_tri_end bra L_{tag}_LOAD_G_DONE;"),
        "shl.b32 %r_tri_idx, %r_g_tok, 2;".into(),
        "cvt.u64.u32 %rd_tmp, %r_tri_idx;".into(),
        "add.u64 %rd_row_off, %rd_ptr, %rd_tmp;".into(),
        "ld.global.f32 %f_g, [%rd_row_off];".into(),
        "add.u32 %r_tri_ptr, %r_g_smem, %r_tri_idx;".into(),
        "st.shared.f32 [%r_tri_ptr], %f_g;".into(),
        format!("add.u32 %r_g_tok, %r_g_tok, {active_threads};"),
        format!("bra L_{tag}_LOAD_G;"),
        format!("L_{tag}_LOAD_G_DONE:"),
        bar_stmt.to_string(),
    ]);
}

/// All consumers invert the chunk's Gram matrix together, then write contiguous vectors to the
/// chunk's fp32 result. The next chunk shares this tile, so release it only after the final load.
fn emit_intra_tri_solve_and_store(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    smem_tri_off: u32,
    tid: &str,
    active_threads: u32,
    bar: &str,
) {
    let c = spec.chunk_size;
    body.push(format!("add.u32 %r_tri_base, %r_smem32, {smem_tri_off};"));
    inverse::emit(body, c, "%r_tri_base", tid, bar);
    let bytes = c * c * 4;
    body.extend([
        "mul.wide.u32 %rd_chunk_base, %r_bh, %r_nchunks;".into(),
        "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
        "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_chunk_base, %rd_chunk_base, {bytes};"),
        "add.u64 %rd_chunk_base, %rd_out, %rd_chunk_base;".into(),
        format!("shl.b32 %r_tri_idx, {tid}, 4;"),
        "L_TRI_OUT:".into(),
        "add.u32 %r_tri_ptr, %r_tri_base, %r_tri_idx;".into(),
        "ld.shared.v4.f32 {%f_tcol0, %f_tcol1, %f_tcol2, %f_tcol3}, [%r_tri_ptr];".into(),
        "cvt.u64.u32 %rd_tmp, %r_tri_idx;".into(),
        "add.u64 %rd_ptr, %rd_chunk_base, %rd_tmp;".into(),
        "st.global.v4.f32 [%rd_ptr], {%f_tcol0, %f_tcol1, %f_tcol2, %f_tcol3};".into(),
        format!("add.u32 %r_tri_idx, %r_tri_idx, {};", active_threads * 16),
        format!("setp.lt.u32 %p_tri_end, %r_tri_idx, {bytes};"),
        "@%p_tri_end bra L_TRI_OUT;".into(),
        bar.into(),
    ]);
}

/// Shared Table-139 2-row full-tile stage scatter/update/store for both Hopper `wgmma` and
/// Ampere/Ada/SM120 `mma.sync` (`%f_acc[0..4*n_groups]`, persistent `%f_h[0..4*n_groups]` for
/// `InterChunkState`, `row0 = %r_row0`, `row1 = %r_row1`, `col_base = %r_col_base`).
fn emit_table139_stage_scatter_or_store(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    smem_tri_off: u32,
    smem_g_off: u32,
    out_rows: u32,
    out_cols: u32,
    n_groups: u32,
) {
    let tok_last = spec.chunk_size - 1;
    let total_bytes = out_rows * out_cols * 4;
    match spec.stage {
        RecurrenceStage::IntraChunkSolve => {
            // Load optional row0/row1 beta and per-head log2-decay `g_r` from SMEM, then scatter
            // strictly lower-triangular `S[r, c] * exp2(g_r - g_c) * beta_r` into SMEM `tri`.
            emit_load_row_decay_and_beta(body, spec, "%r_row0", "%r_row0", "%f_decay0", "%f_beta0", false, true);
            emit_load_row_decay_and_beta(body, spec, "%r_row1", "%r_row1", "%f_decay1", "%f_beta1", false, true);
            if matches!(spec.decay, DecayKind::PerHead) {
                body.extend([
                    format!("add.u32 %r_g_smem, %r_smem32, {smem_g_off};"),
                    "shl.b32 %r_tri_idx, %r_row0, 2;".into(),
                    "add.u32 %r_tri_ptr, %r_g_smem, %r_tri_idx;".into(),
                    "ld.shared.f32 %f_decay0, [%r_tri_ptr];".into(),
                    "shl.b32 %r_tri_idx, %r_row1, 2;".into(),
                    "add.u32 %r_tri_ptr, %r_g_smem, %r_tri_idx;".into(),
                    "ld.shared.f32 %f_decay1, [%r_tri_ptr];".into(),
                ]);
            }
            body.push(format!("add.u32 %r_tri_base, %r_smem32, {smem_tri_off};"));
            for g in 0..n_groups {
                let c_base = g * 8;
                let r0 = g * 4;
                for (row_reg, g_row_reg, beta_r, f_even, f_odd) in [
                    ("%r_row0", "%f_decay0", "%f_beta0", r0, r0 + 1),
                    ("%r_row1", "%f_decay1", "%f_beta1", r0 + 2, r0 + 3),
                ] {
                    for (dc, f_idx) in [(0u32, f_even), (1u32, f_odd)] {
                        let col_add = c_base + dc;
                        body.push(format!("add.u32 %r_col_cur, %r_col_base, {col_add};"));
                        body.push(format!("mov.f32 %f_a, %f_acc{f_idx};"));
                        if matches!(spec.decay, DecayKind::PerHead) {
                            body.extend([
                                "shl.b32 %r_tri_idx, %r_col_cur, 2;".into(),
                                "add.u32 %r_tri_ptr, %r_g_smem, %r_tri_idx;".into(),
                                "ld.shared.f32 %f_g, [%r_tri_ptr];".into(),
                                format!("sub.f32 %f_g, {g_row_reg}, %f_g;"),
                                "ex2.approx.f32 %f_g, %f_g;".into(),
                                "mul.f32 %f_a, %f_a, %f_g;".into(),
                            ]);
                        }
                        if spec.delta_rule {
                            body.push(format!("mul.f32 %f_a, %f_a, {beta_r};"));
                        }
                        body.push(format!("setp.lt.u32 %p_strict_lt, %r_col_cur, {row_reg};"));
                        body.push("selp.f32 %f_a, %f_a, 0f00000000, %p_strict_lt;".into());
                        body.push(format!(
                            "mad.lo.u32 %r_tri_idx, {row_reg}, {}, %r_col_cur;",
                            spec.chunk_size
                        ));
                        body.push("shl.b32 %r_tri_idx, %r_tri_idx, 2;".into());
                        body.push("add.u32 %r_tri_ptr, %r_tri_base, %r_tri_idx;".into());
                        body.push("st.shared.f32 [%r_tri_ptr], %f_a;".into());
                    }
                }
            }
        }
        RecurrenceStage::InterChunkState => {
            body.push(format!("mov.u32 %r_tok_last, {tok_last};"));
            emit_load_row_decay_and_beta(body, spec, "%r_tok_last", "%r_row0", "%f_decay0", "%f_beta0", true, false);
            emit_load_row_decay_and_beta(body, spec, "%r_tok_last", "%r_row1", "%f_decay1", "%f_beta1", true, false);
            body.extend([
                "mul.wide.u32 %rd_chunk_base, %r_bh, %r_nchunks;".into(),
                "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
                "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_tmp;".into(),
                format!("mul.lo.u64 %rd_chunk_base, %rd_chunk_base, {total_bytes};"),
                "add.u64 %rd_o_chunk, %rd_out, %rd_chunk_base;".into(),
            ]);
            for (row_reg, decay_r, row_pair) in [
                ("%r_row0", "%f_decay0", 0u32),
                ("%r_row1", "%f_decay1", 2u32),
            ] {
                body.extend([
                    format!("mul.wide.u32 %rd_row_off, {row_reg}, {out_cols};"),
                    "cvt.u64.u32 %rd_tmp, %r_col_base;".into(),
                    "add.u64 %rd_row_off, %rd_row_off, %rd_tmp;".into(),
                    "shl.b64 %rd_row_off, %rd_row_off, 2;".into(),
                    "add.u64 %rd_ptr_o, %rd_o_chunk, %rd_row_off;".into(),
                ]);
                for g in 0..n_groups {
                    let f_even = g * 4 + row_pair;
                    let f_odd = f_even + 1;
                    let byte_off = g * 32;
                    for (sub_off, idx) in [(byte_off, f_even), (byte_off + 4, f_odd)] {
                        if !matches!(spec.decay, DecayKind::None) {
                            body.push(format!("mul.f32 %f_h{idx}, %f_h{idx}, {decay_r};"));
                        }
                        // Exact chunkwise WY update: `H_{c+1} = exp2(g_end)*H_c + K_dec^T @ V_new`
                        // (`beta_t` is already absorbed per-token inside `V_new = U - W @ H_c`).
                        body.push(format!("add.f32 %f_h{idx}, %f_h{idx}, %f_acc{idx};"));
                        body.push(format!("st.global.f32 [%rd_ptr_o + {sub_off}], %f_h{idx};"));
                    }
                }
            }
        }
        RecurrenceStage::ChunkOutput => {
            let apply_per_head = matches!(spec.decay, DecayKind::PerHead);
            emit_load_row_decay_and_beta(body, spec, "%r_row0", "%r_row0", "%f_decay0", "%f_beta0", apply_per_head, false);
            emit_load_row_decay_and_beta(body, spec, "%r_row1", "%r_row1", "%f_decay1", "%f_beta1", apply_per_head, false);
            body.extend([
                "mul.wide.u32 %rd_chunk_base, %r_bh, %r_nchunks;".into(),
                "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
                "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_tmp;".into(),
                format!("mul.lo.u64 %rd_chunk_base, %rd_chunk_base, {total_bytes};"),
                "add.u64 %rd_o_chunk, %rd_out, %rd_chunk_base;".into(),
            ]);
            for (row_reg, decay_r, row_pair) in [
                ("%r_row0", "%f_decay0", 0u32),
                ("%r_row1", "%f_decay1", 2u32),
            ] {
                body.extend([
                    format!("mul.wide.u32 %rd_row_off, {row_reg}, {out_cols};"),
                    "cvt.u64.u32 %rd_tmp, %r_col_base;".into(),
                    "add.u64 %rd_row_off, %rd_row_off, %rd_tmp;".into(),
                    "shl.b64 %rd_row_off, %rd_row_off, 2;".into(),
                    "add.u64 %rd_ptr_o, %rd_o_chunk, %rd_row_off;".into(),
                ]);
                for g in 0..n_groups {
                    let f_even = g * 4 + row_pair;
                    let f_odd = f_even + 1;
                    let byte_off = g * 32;
                    for (sub_off, idx) in [(byte_off, f_even), (byte_off + 4, f_odd)] {
                        if apply_per_head {
                            body.push(format!("mul.f32 %f_out, %f_acc{idx}, {decay_r};"));
                            body.push(format!("st.global.f32 [%rd_ptr_o + {sub_off}], %f_out;"));
                        } else {
                            body.push(format!("st.global.f32 [%rd_ptr_o + {sub_off}], %f_acc{idx};"));
                        }
                    }
                }
            }
        }
    }
}

/// Emits per-stage ring advance with wrap-only phase toggle.
fn emit_rec_ring_advance(body: &mut Vec<String>, stages: u32, tag: &str) {
    if stages == 1 {
        body.push("xor.b32 %r_phase, %r_phase, 1;".into());
    } else {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push(format!("@!%p_wrap bra L_{tag}_NO_WRAP;"));
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("xor.b32 %r_phase, %r_phase, 1;".into());
        body.push(format!("L_{tag}_NO_WRAP:"));
    }
}

/// Rows and columns of the second tile a chunk loads beside its `[chunk_size, key_dim]` keys, if its stage
/// has one.
fn chunk_values_tile(spec: &RecurrenceCodegenSpec) -> Option<(u32, u32)> {
    match spec.stage {
        RecurrenceStage::IntraChunkSolve => None,
        RecurrenceStage::InterChunkState => Some((spec.chunk_size, spec.value_block)),
        RecurrenceStage::ChunkOutput => Some((spec.key_dim, spec.value_block)),
    }
}

/// Loads chunk number `chunk` into stage `%r_sbase` with TMA from thread 0, completing `%r_bar`.
fn emit_chunk_tma(
    body: &mut Vec<String>,
    spec: &RecurrenceCodegenSpec,
    family: NvidiaIsaFamily,
    chunk: &str,
) {
    let tile_bytes = |rows: u32, cols: u32| spec.dtype.checked_tile_bytes(rows * cols).unwrap_or(0);
    let keys = tile_bytes(spec.chunk_size, spec.key_dim);
    let values = chunk_values_tile(spec);
    let bytes = keys + values.map_or(0, |(rows, cols)| tile_bytes(rows, cols));
    body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], {bytes};"));
    body.push(format!("mul.lo.u32 %r_load_row, {chunk}, {};", spec.chunk_size));
    emit_tma_tile_atoms(
        body,
        spec.dtype,
        spec.swizzle,
        spec.key_dim,
        spec.chunk_size,
        "%r_sbase",
        "%rd_tmap_k",
        TileRows::Heads { row: "%r_load_row", bh: "%r_bh" },
        "%r_bar",
    );
    if let Some((rows, cols)) = values {
        body.push(format!("add.u32 %r_load_v, %r_sbase, {keys};"));
        body.push(format!("mul.lo.u32 %r_load_row, {chunk}, {rows};"));
        emit_tma_tile_atoms(
            body,
            spec.dtype,
            spec.v_swizzle(family),
            cols,
            rows,
            "%r_load_v",
            "%rd_tmap_v",
            TileRows::Heads { row: "%r_load_row", bh: "%r_bh" },
            "%r_bar",
        );
    }
}

/// A kernel's registers and those of its ring of chunks.
fn with_chunk_ring(mut registers: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
    registers.extend([
        PtxRegDecl::named(PtxType::Pred, &["%p_t0", "%p_kdone", "%p_wait", "%p_wrap"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_ring",
                "%r_kidx",
                "%r_stage",
                "%r_par",
                "%r_boff",
                "%r_sbase",
                "%r_load_row",
                "%r_load_v",
                "%r_tma_row",
            ],
        ),
    ]);
    with_ring_registers(registers)
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) full-tile `tcgen05` + TMEM + TMA recurrence kernel.
fn build_blackwell_tcgen05_rec_kernel(
    spec: &RecurrenceCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    let k_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.chunk_size * spec.key_dim)
        .unwrap_or(0);
    let b_rows = match spec.stage {
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => spec.chunk_size,
        RecurrenceStage::ChunkOutput => spec.key_dim,
    };
    let b_cols = match spec.stage {
        RecurrenceStage::IntraChunkSolve => spec.key_dim,
        RecurrenceStage::InterChunkState | RecurrenceStage::ChunkOutput => spec.value_block,
    };
    let b_tile_bytes = spec
        .dtype
        .checked_tile_bytes(b_rows * b_cols)
        .unwrap_or(0);
    let loads_b = !matches!(spec.stage, RecurrenceStage::IntraChunkSolve);
    let direct_pkd = uses_direct_pkd_intra_gram(spec);
    let stage_bytes = if loads_b {
        k_tile_bytes + b_tile_bytes
    } else {
        k_tile_bytes
    };
    let stage_stride = align_up(stage_bytes, 1024);
    let header_bytes = align_up(spec.stages * 16 + 80, 1024);
    let smem_tri_off = header_bytes + stage_stride * spec.stages;
    let smem_g_off = smem_tri_off + align_up(spec.chunk_size * spec.chunk_size * 4, 1024);
    let mma_bar_off = spec.stages * 8;
    let tmem_slot_off = align_up(mma_bar_off + 16, 64);

    let tc_kind = spec.dtype.tcgen05_kind();
    let tc_k = spec.dtype.tcgen05_k();
    let (mma_m, mma_n, mma_k, a_mn_major, b_mn_major) = match spec.stage {
        RecurrenceStage::IntraChunkSolve => (spec.chunk_size, spec.chunk_size, spec.key_dim, false, false),
        RecurrenceStage::InterChunkState => (spec.key_dim, spec.value_block, spec.chunk_size, true, true),
        RecurrenceStage::ChunkOutput => (spec.chunk_size, spec.value_block, spec.key_dim, false, true),
    };
    let k_steps = (mma_k / tc_k).max(1);
    let idesc = encode_tcgen05_idesc_major(spec.dtype, mma_m, mma_n, a_mn_major, b_mn_major);
    let v_swz = spec.v_swizzle(NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let b_swz = if loads_b { v_swz } else { spec.swizzle };
    let (lbo_k, sbo_k) = swizzle_lbo_sbo(spec.swizzle);
    let (lbo_a, sbo_a) = if a_mn_major {
        swizzle_mn_major_lbo_sbo(spec.swizzle, spec.chunk_size)
    } else {
        (lbo_k, sbo_k)
    };
    let (lbo_b, sbo_b) = if b_mn_major {
        swizzle_mn_major_lbo_sbo(b_swz, b_rows)
    } else {
        swizzle_lbo_sbo(b_swz)
    };
    let desc_a_hi = encode_tcgen05_smem_desc(0, lbo_a, sbo_a, 0, spec.swizzle);
    let desc_b_hi = encode_tcgen05_smem_desc(0, lbo_b, sbo_b, 0, b_swz);
    let col_chunks = (mma_n / 8).max(1);
    let h_tmem_off = spec.value_block;
    let total_out_bytes = mma_m * mma_n * 4;

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "mov.u32 %r_bh, %ctaid.y;".into(),
        format!("mov.u32 %r_csize, {};", spec.chunk_size),
        "ld.param.u32 %r_seq, [seq_len];".into(),
        // `ceil(T / C)` as `1 + (T - 1) / C`, which no sequence of a u32's tokens wraps.
        "sub.u32 %r_nchunks, %r_seq, 1;".into(),
        format!("div.u32 %r_nchunks, %r_nchunks, {};", spec.chunk_size),
        "add.u32 %r_nchunks, %r_nchunks, 1;".into(),
        "ld.param.u64 %rd_g, [ptr_g];".into(),
        "cvta.to.global.u64 %rd_g, %rd_g;".into(),
        "ld.param.u64 %rd_out, [ptr_out];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
    ]);
    if spec.delta_rule {
        body.push("ld.param.u64 %rd_beta, [ptr_beta];".into());
        body.push("cvta.to.global.u64 %rd_beta, %rd_beta;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
    ]);
    for s in 0..spec.stages {
        let off = s * 8;
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], 1;"
        ));
    }
    if direct_pkd {
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            "bar.sync 0;".into(),
        ]);
    } else {
        body.extend([
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {mma_bar_off}], 1;"),
            "setp.lt.u32 %p_alloc, %r_tid, 32;".into(),
            "@!%p_alloc bra L_REC_AFTER_ALLOC;".into(),
            format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_smem32 + {tmem_slot_off}], {tmem_columns};"),
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into(),
            "L_REC_AFTER_ALLOC:".into(),
            "fence.proxy.async.shared::cta;".into(),
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.sync 0;".into(),
            "tcgen05.fence::after_thread_sync;".into(),
            format!("ld.shared.u32 %r_tmem, [%r_smem32 + {tmem_slot_off}];"),
            "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
            "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into(),
        ]);
        emit_tcgen05_local_row_map(
            &mut body,
            mma_m,
            "%r_tid",
            "%r_warp",
            "%r_local_m",
            "%p_active_warp",
            "%r_lane",
        );
        if let Some(unit_sf) = spec.dtype.unit_scale_word() {
            let sf_base = match spec.stage {
                RecurrenceStage::IntraChunkSolve => spec.chunk_size,
                RecurrenceStage::InterChunkState => spec.value_block * 2,
                RecurrenceStage::ChunkOutput => spec.value_block,
            };
            let sfa_off = sf_base;
            let sfb_off = sf_base + 4;
            body.extend([
                format!("add.u32 %r_tmem_sfa, %r_tmem, {sfa_off};"),
                format!("add.u32 %r_tmem_sfb, %r_tmem, {sfb_off};"),
                format!("mov.b32 %r_sf_val, 0x{unit_sf:08X};"),
                format!("add.u32 %r_sf_col, %r_tmem_row, {sfa_off};"),
                "tcgen05.st.sync.aligned.32x32b.x4.b32 [%r_sf_col], {%r_sf_val, %r_sf_val, %r_sf_val, %r_sf_val};".into(),
                format!("add.u32 %r_sf_col, %r_tmem_row, {sfb_off};"),
                "tcgen05.st.sync.aligned.32x32b.x4.b32 [%r_sf_col], {%r_sf_val, %r_sf_val, %r_sf_val, %r_sf_val};".into(),
                "tcgen05.wait::st.sync.aligned;".into(),
                "tcgen05.fence::before_thread_sync;".into(),
                "bar.sync 0;".into(),
                "tcgen05.fence::after_thread_sync;".into(),
            ]);
        }
    }
    let grid_parallel = !matches!(spec.stage, RecurrenceStage::InterChunkState);
    if grid_parallel {
        body.extend([
            "mov.u32 %r_chunk_base, %ctaid.x;".into(),
            format!("mul.lo.u32 %r_chunk_base, %r_chunk_base, {};", spec.stages),
            "setp.ge.u32 %p_done, %r_chunk_base, %r_nchunks;".into(),
            "sub.u32 %r_chunk_cnt, %r_nchunks, %r_chunk_base;".into(),
            format!("min.u32 %r_chunk_cnt, %r_chunk_cnt, {};", spec.stages),
            "selp.u32 %r_chunk_cnt, 0, %r_chunk_cnt, %p_done;".into(),
        ]);
    } else {
        body.extend([
            "mov.u32 %r_chunk_base, 0;".into(),
            "mov.u32 %r_chunk_cnt, %r_nchunks;".into(),
        ]);
    }
    body.extend([
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "mov.u32 %r_mma_phase, 0;".into(),
        "mov.pred %p_t0, %p_w0;".into(),
        format!("add.u32 %r_ring, %r_smem32, {header_bytes};"),
    ]);
    let ring = StepRing {
        stages: spec.stages,
        stage_stride,
        steps: "%r_chunk_cnt",
        smem: "%r_ring",
        refills: !grid_parallel,
    };
    let load = |body: &mut Vec<String>, chunk: &str, _: &str| {
        if grid_parallel {
            body.push(format!("add.u32 %r_load_chunk, %r_chunk_base, {chunk};"));
            emit_chunk_tma(body, spec, NvidiaIsaFamily::BlackwellTcgen05Tmem, "%r_load_chunk");
        } else {
            emit_chunk_tma(body, spec, NvidiaIsaFamily::BlackwellTcgen05Tmem, chunk);
        }
    };
    // The results of the last columns are stored once the tensor memory they came from is free.
    let last_chunk = col_chunks - 1;
    let store_columns = |body: &mut Vec<String>, chunk: u32| {
        let bank = match spec.stage {
            RecurrenceStage::IntraChunkSolve => return,
            RecurrenceStage::InterChunkState => "%f_h",
            RecurrenceStage::ChunkOutput => "%f_m",
        };
        for c in [0u32, 4] {
            let byte_off = (chunk * 8 + c) * 4;
            body.push(format!(
                "@%p_active_warp st.global.v4.f32 [%rd_ptr_o + {byte_off}], {{{bank}{c}, {bank}{}, {bank}{}, {bank}{}}};",
                c + 1,
                c + 2,
                c + 3
            ));
        }
    };
    let step = |body: &mut Vec<String>| {
        if !direct_pkd {
            body.push("tcgen05.fence::after_thread_sync;".into());
        }
        if grid_parallel {
            body.push("add.u32 %r_chunk, %r_chunk_base, %r_kidx;".into());
        } else {
            body.push("mov.u32 %r_chunk, %r_kidx;".into());
        }
        body.extend([
            "mov.u32 %r_k_addr, %r_sbase;".into(),
            format!("add.u32 %r_v_addr, %r_sbase, {k_tile_bytes};"),
        ]);
        if direct_pkd {
            emit_per_key_dim_intra_gram_to_smem(
                body,
                spec,
                true,
                smem_tri_off,
                "%r_tid",
                threads_per_block,
                "BW",
            );
        } else {
            emit_apply_chunk_smem_decay(
                body,
                spec,
                true,
                true,
                "%r_tid",
                threads_per_block,
                "bar.sync 0;",
                "BW",
            );
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let b_base_reg = if loads_b { "%r_v_addr" } else { "%r_k_addr" };
            let tc_k_bytes = spec.dtype.checked_tile_bytes(tc_k).unwrap_or(16);
            let k_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.key_dim);
            let b_atom_bytes = if loads_b {
                tma_atom_bytes(spec.dtype, v_swz, spec.value_block)
            } else {
                k_atom_bytes
            };
            for step in 0..k_steps {
                let a_off = if a_mn_major {
                    step * tc_k * k_atom_bytes
                } else {
                    tma_atom_subtile_offset(spec.chunk_size, k_atom_bytes, tc_k_bytes, step)
                };
                let b_off = if b_mn_major {
                    step * tc_k * b_atom_bytes
                } else {
                    tma_atom_subtile_offset(b_rows, b_atom_bytes, tc_k_bytes, step)
                };
                let acc_pred = if step == 0 { "%p_acc_zero" } else { "%p_acc_one" };
                body.extend([
                    format!("add.u32 %r_step_a, %r_k_addr, {a_off};"),
                    format!("add.u32 %r_step_b, {b_base_reg}, {b_off};"),
                ]);
                emit_smem_desc_addr(body, "%rd_da", &format!("{desc_a_hi}"), "%r_step_a", "%rd_tmp");
                emit_smem_desc_addr(body, "%rd_db", &format!("{desc_b_hi}"), "%r_step_b", "%rd_tmp");
                body.push(if spec.dtype.is_block_scaled_fp4() {
                    format!("@%p_w0 tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], {acc_pred};")
                } else {
                    format!("@%p_w0 tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem], %rd_da, %rd_db, %r_idesc, {acc_pred};")
                });
            }
            body.extend([
                format!("@%p_w0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_smem32 + {mma_bar_off}];"),
                "L_WAIT_MMA:".into(),
                format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_smem32 + {mma_bar_off}], %r_mma_phase;"),
                "@!%p_arr bra L_WAIT_MMA;".into(),
                "xor.b32 %r_mma_phase, %r_mma_phase, 1;".into(),
                "tcgen05.fence::after_thread_sync;".into(),
            ]);

            emit_load_chunk_per_head_g_to_smem(body, spec, smem_g_off, "%r_tid", threads_per_block, "bar.sync 0;", "BW");
            // Full-tile stage post-processing over ALL `mma_m x mma_n` TMEM outputs; all 4 warps run
            // `.sync.aligned` TMEM IO warp-convergently while predicating row loads/stores on `%p_active_warp`.
            match spec.stage {
                RecurrenceStage::IntraChunkSolve => {
                    // All 128 threads hold valid `%r_local_m in 0..mma_m`; stay warp-convergent across decay/beta loads.
                    emit_load_row_decay_and_beta(body, spec, "%r_local_m", "%r_local_m", "%f_decay0", "%f_beta0", false, true);
                    if matches!(spec.decay, DecayKind::PerHead) {
                        body.extend([
                            format!("add.u32 %r_g_smem, %r_smem32, {smem_g_off};"),
                            "shl.b32 %r_tri_idx, %r_local_m, 2;".into(),
                            "add.u32 %r_tri_ptr, %r_g_smem, %r_tri_idx;".into(),
                            "ld.shared.f32 %f_decay0, [%r_tri_ptr];".into(),
                        ]);
                    }
                    body.push(format!("add.u32 %r_tri_base, %r_smem32, {smem_tri_off};"));
                    for chunk in 0..col_chunks {
                        let col_base = chunk * 8;
                        body.extend([
                            format!("add.u32 %r_tmem_col, %r_tmem_row, {col_base};"),
                            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_m0, %f_m1, %f_m2, %f_m3, %f_m4, %f_m5, %f_m6, %f_m7}, [%r_tmem_col];".into(),
                            "tcgen05.wait::ld.sync.aligned;".into(),
                        ]);
                        for c in 0..8u32 {
                            let col_idx = col_base + c;
                            if matches!(spec.decay, DecayKind::PerHead) {
                                let g_col_off = col_idx * 4;
                                body.extend([
                                    format!("add.u32 %r_tri_ptr, %r_g_smem, {g_col_off};"),
                                    "ld.shared.f32 %f_g, [%r_tri_ptr];".into(),
                                    "sub.f32 %f_g, %f_decay0, %f_g;".into(),
                                    "ex2.approx.f32 %f_g, %f_g;".into(),
                                    format!("mul.f32 %f_m{c}, %f_m{c}, %f_g;"),
                                ]);
                            }
                            if spec.delta_rule {
                                body.push(format!("mul.f32 %f_m{c}, %f_m{c}, %f_beta0;"));
                            }
                            body.push(format!("setp.gt.u32 %p_strict_lt, %r_local_m, {col_idx};"));
                            body.push(format!("selp.f32 %f_m{c}, %f_m{c}, 0f00000000, %p_strict_lt;"));
                        }
                        body.extend([
                            format!("mad.lo.u32 %r_tri_idx, %r_local_m, {}, {col_base};", spec.chunk_size),
                            "shl.b32 %r_tri_idx, %r_tri_idx, 2;".into(),
                            "add.u32 %r_tri_ptr, %r_tri_base, %r_tri_idx;".into(),
                            "@%p_active_warp st.shared.v4.f32 [%r_tri_ptr], {%f_m0, %f_m1, %f_m2, %f_m3};".into(),
                            "@%p_active_warp st.shared.v4.f32 [%r_tri_ptr + 16], {%f_m4, %f_m5, %f_m6, %f_m7};".into(),
                        ]);
                    }
                }
                RecurrenceStage::InterChunkState => {
                    // Keep all lanes warp-convergent across decay/beta loads (`%r_local_m` is always in `0..mma_m`).
                    // On chunk 0 (`%p_first_chunk`, CTA-uniform), `H` starts at 0 so we initialize `H` directly
                    // from `delta_H` without a separate TMEM zero-fill prologue or redundant `H` load.
                    body.push(format!("mov.u32 %r_tok_last, {};", spec.chunk_size - 1));
                    emit_load_row_decay_and_beta(body, spec, "%r_tok_last", "%r_local_m", "%f_decay0", "%f_beta0", true, false);
                    body.extend([
                        "setp.eq.u32 %p_first_chunk, %r_chunk, 0;".into(),
                        "mul.wide.u32 %rd_chunk_base, %r_bh, %r_nchunks;".into(),
                        "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
                        "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_tmp;".into(),
                        format!("mul.lo.u64 %rd_chunk_base, %rd_chunk_base, {total_out_bytes};"),
                        format!("mul.wide.u32 %rd_row_off, %r_local_m, {};", mma_n * 4),
                        "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_row_off;".into(),
                        "add.u64 %rd_ptr_o, %rd_out, %rd_chunk_base;".into(),
                    ]);
                    for chunk in 0..col_chunks {
                        let col_base = chunk * 8;
                        let h_col = h_tmem_off + col_base;
                        body.extend([
                            format!("add.u32 %r_tmem_col, %r_tmem_row, {col_base};"),
                            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_m0, %f_m1, %f_m2, %f_m3, %f_m4, %f_m5, %f_m6, %f_m7}, [%r_tmem_col];".into(),
                            "tcgen05.wait::ld.sync.aligned;".into(),
                            format!("add.u32 %r_tmem_col, %r_tmem_row, {h_col};"),
                            format!("@%p_first_chunk bra L_BW_H_INIT_{chunk};"),
                            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_h0, %f_h1, %f_h2, %f_h3, %f_h4, %f_h5, %f_h6, %f_h7}, [%r_tmem_col];".into(),
                            "tcgen05.wait::ld.sync.aligned;".into(),
                        ]);
                        for c in 0..8u32 {
                            if !matches!(spec.decay, DecayKind::None) {
                                body.push(format!("mul.f32 %f_h{c}, %f_h{c}, %f_decay0;"));
                            }
                            body.push(format!("add.f32 %f_h{c}, %f_h{c}, %f_m{c};"));
                        }
                        body.push(format!("bra L_BW_H_STORE_{chunk};"));
                        body.push(format!("L_BW_H_INIT_{chunk}:"));
                        for c in 0..8u32 {
                            body.push(format!("mov.f32 %f_h{c}, %f_m{c};"));
                        }
                        body.extend([
                            format!("L_BW_H_STORE_{chunk}:"),
                            "tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tmem_col], {%f_h0, %f_h1, %f_h2, %f_h3, %f_h4, %f_h5, %f_h6, %f_h7};".into(),
                            "tcgen05.wait::st.sync.aligned;".into(),
                        ]);
                        if chunk < last_chunk {
                            store_columns(body, chunk);
                        }
                    }
                }
                RecurrenceStage::ChunkOutput => {
                    let apply_per_head = matches!(spec.decay, DecayKind::PerHead);
                    emit_load_row_decay_and_beta(body, spec, "%r_local_m", "%r_local_m", "%f_decay0", "%f_beta0", apply_per_head, false);
                    body.extend([
                        "mul.wide.u32 %rd_chunk_base, %r_bh, %r_nchunks;".into(),
                        "cvt.u64.u32 %rd_tmp, %r_chunk;".into(),
                        "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_tmp;".into(),
                        format!("mul.lo.u64 %rd_chunk_base, %rd_chunk_base, {total_out_bytes};"),
                        format!("mul.wide.u32 %rd_row_off, %r_local_m, {};", mma_n * 4),
                        "add.u64 %rd_chunk_base, %rd_chunk_base, %rd_row_off;".into(),
                        "add.u64 %rd_ptr_o, %rd_out, %rd_chunk_base;".into(),
                    ]);
                    for chunk in 0..col_chunks {
                        let col_base = chunk * 8;
                        body.extend([
                            format!("add.u32 %r_tmem_col, %r_tmem_row, {col_base};"),
                            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_m0, %f_m1, %f_m2, %f_m3, %f_m4, %f_m5, %f_m6, %f_m7}, [%r_tmem_col];".into(),
                            "tcgen05.wait::ld.sync.aligned;".into(),
                        ]);
                        if apply_per_head {
                            for c in 0..8u32 {
                                body.push(format!("mul.f32 %f_m{c}, %f_m{c}, %f_decay0;"));
                            }
                        }
                        if chunk < last_chunk {
                            store_columns(body, chunk);
                        }
                    }
                }
            }
        }
        if matches!(spec.stage, RecurrenceStage::IntraChunkSolve) {
            emit_intra_tri_solve_and_store(body, spec, smem_tri_off, "%r_tid", threads_per_block, "bar.sync 0;");
        }
        if !direct_pkd {
            body.push("tcgen05.fence::before_thread_sync;".into());
        }
    };
    let store = |body: &mut Vec<String>| {
        if !direct_pkd {
            store_columns(body, last_chunk);
        }
    };
    let copies = Copies::Tma { bars: "%r_smem32", bar: "%r_bar" };
    emit_shared_ring(&mut body, ring, copies, "L_CHUNK_EXIT", &load, &step, &store);
    body.push("L_CHUNK_EXIT:".into());
    if !direct_pkd {
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.sync 0;".into(),
            "@!%p_alloc bra L_REC_EXIT;".into(),
            "tcgen05.fence::after_thread_sync;".into(),
            format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem, {tmem_columns};"),
            "L_REC_EXIT:".into(),
        ]);
    }
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: recurrence_params(spec, true),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_chunk_ring(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_alloc",
                    "%p_active_warp",
                    "%p_arr",
                    "%p_acc_zero",
                    "%p_acc_one",
                    "%p_strict_lt",
                    "%p_tri_end",
                    "%p_j_end",
                    "%p_first_chunk",
                    "%p_pkd_done",
                    "%p_done",
                ],
            ),
            PtxRegDecl::named(PtxType::B16, &["%h_pkd0", "%h_pkd1"]),
            PtxRegDecl::named(
                PtxType::B32,
                &[
                    "%r_sf_val",
                    "%r_tmem",
                    "%r_tmem_sfa",
                    "%r_tmem_sfb",
                    "%r_idesc",
                    "%r_pkd_w",
                    "%r_pkd_t",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_warp",
                    "%r_lane",
                    "%r_local_m",
                    "%r_bh",
                    "%r_csize",
                    "%r_nchunks",
                    "%r_seq",
                    "%r_chunk_base",
                    "%r_chunk_cnt",
                    "%r_load_chunk",
                    "%r_smem32",
                    "%r_tmem_row",
                    "%r_tmem_col",
                    "%r_sf_col",
                    "%r_chunk",
                    "%r_tok_last",
                    "%r_mma_phase",
                    "%r_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_g_tok",
                    "%r_g_smem",
                    "%r_tri_base",
                    "%r_tri_idx",
                    "%r_tri_ptr",
                    "%r_tri_c",
                    "%r_pkd_idx",
                    "%r_pkd_row",
                    "%r_pkd_pc",
                    "%r_pkd_cb",
                    "%r_pkd_atom",
                    "%r_pkd_in",
                    "%r_pkd_off",
                    "%r_pkd_swz",
                    "%r_pkd_src",
                    "%r_pkd_dst",
                    "%r_pkd_g_off",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_g",
                    "%rd_g_chunk",
                    "%rd_pkd_g",
                    "%rd_beta",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_tmp",
                    "%rd_off",
                    "%rd_row_off",
                    "%rd_chunk_base",
                    "%rd_ptr",
                    "%rd_ptr_o",
                    "%rd_out",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_m", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_h", 8),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_g",
                    "%f_decay0",
                    "%f_beta0",
                    "%f_a",
                    "%f_out",
                    "%f_x0",
                    "%f_x1",
                    "%f_g0",
                    "%f_g1",
                    "%f_d0",
                    "%f_d1",
                    "%f_y0",
                    "%f_y1",
                ],
            ),
        ]),
        body: body.into(),
    }
}

/// Hopper (`sm_90a`) warp-specialized `setmaxnreg` + TMA ring + full-tile `wgmma` recurrence kernel.
fn build_hopper_wgmma_rec_kernel(spec: &RecurrenceCodegenSpec, threads_per_block: u32) -> PtxKernel {
    let k_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.chunk_size * spec.key_dim)
        .unwrap_or(0);
    let b_rows = match spec.stage {
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => spec.chunk_size,
        RecurrenceStage::ChunkOutput => spec.key_dim,
    };
    let b_cols = match spec.stage {
        RecurrenceStage::IntraChunkSolve => spec.key_dim,
        RecurrenceStage::InterChunkState | RecurrenceStage::ChunkOutput => spec.value_block,
    };
    let b_tile_bytes = spec
        .dtype
        .checked_tile_bytes(b_rows * b_cols)
        .unwrap_or(0);
    let loads_b = !matches!(spec.stage, RecurrenceStage::IntraChunkSolve);
    let direct_pkd = uses_direct_pkd_intra_gram(spec);
    let tx_bytes = if loads_b {
        k_tile_bytes + b_tile_bytes
    } else {
        k_tile_bytes
    };
    let stage_stride = align_up(tx_bytes, 1024);
    let header_bytes = align_up(spec.stages * 16 + 80, 1024);
    let empty_bar_base = spec.stages * 8;
    let smem_tri_off = header_bytes + stage_stride * spec.stages;
    let smem_g_off = smem_tri_off + align_up(spec.chunk_size * spec.chunk_size * 4, 1024);
    let dtype_ptx = spec.dtype.ptx_elem();
    let wk = spec.dtype.wgmma_k();
    let (mma_m, mma_n, mma_k, a_mn_major, b_mn_major) = match spec.stage {
        RecurrenceStage::IntraChunkSolve => (spec.chunk_size, spec.chunk_size, spec.key_dim, false, false),
        RecurrenceStage::InterChunkState => (spec.key_dim, spec.value_block, spec.chunk_size, true, true),
        RecurrenceStage::ChunkOutput => (spec.chunk_size, spec.value_block, spec.key_dim, false, true),
    };
    let v_swz = spec.v_swizzle(NvidiaIsaFamily::HopperWgmmaTma);
    let b_swz = if loads_b { v_swz } else { spec.swizzle };
    let (lbo_k, sbo_k) = swizzle_lbo_sbo(spec.swizzle);
    let (lbo_a, sbo_a) = if a_mn_major {
        swizzle_mn_major_lbo_sbo(spec.swizzle, spec.chunk_size)
    } else {
        (lbo_k, sbo_k)
    };
    let (lbo_b, sbo_b) = if b_mn_major {
        swizzle_mn_major_lbo_sbo(b_swz, b_rows)
    } else {
        swizzle_lbo_sbo(b_swz)
    };
    let desc_a_base = encode_smem_matrix_desc(0, lbo_a, sbo_a, 0, spec.swizzle);
    let desc_b_base = encode_smem_matrix_desc(0, lbo_b, sbo_b, 0, b_swz);
    let n_groups = (mma_n / 8).max(1);
    let acc_regs = n_groups * 4;
    let h_regs = if matches!(spec.stage, RecurrenceStage::InterChunkState) {
        acc_regs
    } else {
        1
    };
    let acc_list = (0..acc_regs)
        .map(|i| format!("%f_acc{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let k_steps = (mma_k / wk).max(1);
    let ta = u32::from(a_mn_major);
    let tb = u32::from(b_mn_major);
    let wgmma_tail_zero = match spec.dtype {
        MmaDType::Bf16 | MmaDType::F16 => format!("0, 1, 1, {ta}, {tb};"),
        _ => "0, 1, 1;".into(),
    };
    let wgmma_tail_acc = match spec.dtype {
        MmaDType::Bf16 | MmaDType::F16 => format!("1, 1, 1, {ta}, {tb};"),
        _ => "1, 1, 1;".into(),
    };

    // The consumer warpgroups past the producer's: a chunk's state holds one m64 product of its key rows each
    // (`derive_chunked_recurrence_resources`), every other stage one; each reads the ring's stages.
    let cons_threads = threads_per_block - 128;
    let cons_bar = format!("bar.sync 1, {cons_threads};");
    let row_tiles = cons_threads / 128;
    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bh, %ctaid.y;".into(),
        format!("mov.u32 %r_csize, {};", spec.chunk_size),
        "shr.u32 %r_wg, %r_tid, 7;".into(),
        "sub.u32 %r_cons_tid, %r_tid, 128;".into(),
        "shr.u32 %r_cons_warp, %r_cons_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "shl.b32 %r_col_base, %r_col_lane, 1;".into(),
        "mad.lo.u32 %r_row0, %r_cons_warp, 16, %r_group;".into(),
        "add.u32 %r_row1, %r_row0, 8;".into(),
        "ld.param.u32 %r_seq, [seq_len];".into(),
        // `ceil(T / C)` as `1 + (T - 1) / C`, which no sequence of a u32's tokens wraps.
        "sub.u32 %r_nchunks, %r_seq, 1;".into(),
        format!("div.u32 %r_nchunks, %r_nchunks, {};", spec.chunk_size),
        "add.u32 %r_nchunks, %r_nchunks, 1;".into(),
        "ld.param.u64 %rd_g, [ptr_g];".into(),
        "cvta.to.global.u64 %rd_g, %rd_g;".into(),
        "ld.param.u64 %rd_out, [ptr_out];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
    ]);
    if spec.delta_rule {
        body.push("ld.param.u64 %rd_beta, [ptr_beta];".into());
        body.push("cvta.to.global.u64 %rd_beta, %rd_beta;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
    ]);
    let grid_parallel = !matches!(spec.stage, RecurrenceStage::InterChunkState);
    if grid_parallel {
        body.extend([
            "mov.u32 %r_chunk_base, %ctaid.x;".into(),
            format!("mul.lo.u32 %r_chunk_base, %r_chunk_base, {};", spec.stages),
            format!("add.u32 %r_chunk_end, %r_chunk_base, {};", spec.stages),
            "min.u32 %r_chunk_end, %r_chunk_end, %r_nchunks;".into(),
        ]);
    } else {
        body.extend([
            "mov.u32 %r_chunk_base, 0;".into(),
            "mov.u32 %r_chunk_end, %r_nchunks;".into(),
        ]);
    }
    for s in 0..spec.stages {
        let full_off = s * 8;
        let empty_off = empty_bar_base + s * 8;
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {full_off}], 1;"
        ));
        if !grid_parallel {
            body.push(format!(
                "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {empty_off}], {cons_threads};"
            ));
        }
    }
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets((threads_per_block / 128).max(2), 1);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
        "setp.eq.u32 %p_prod, %r_wg, 0;".into(),
        "@!%p_prod bra L_H_REC_CONSUMER;".into(),
        // Producer warpgroup (`wg == 0`): shed registers (`setmaxnreg.dec`), immediately retire all
        // non-issuer threads (`tid != 0`) so delayed producer warps cannot deadlock on recycled
        // `empty_bar` parity, then let thread 0 drive the `stages`-deep TMA ring.
        format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"),
        "setp.lt.u32 %p_prod, %r_tid, 32;".into(),
        "@!%p_prod bra L_H_PROD_EXIT;".into(),
        "elect.sync _|%p_prod, 0xffffffff;".into(),
        "@!%p_prod bra L_H_PROD_EXIT;".into(),
        "mov.u32 %r_chunk, %r_chunk_base;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_phase, 0;".into(),
        "L_H_PROD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_chunk, %r_chunk_end;".into(),
        "@%p_done bra L_H_PROD_EXIT;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
    ]);
    if !grid_parallel {
        body.extend([
            format!("add.u32 %r_empty_bar, %r_bar, {empty_bar_base};"),
            format!("setp.lt.u32 %p_prefill, %r_chunk, {};", spec.stages),
            "@%p_prefill bra L_H_PROD_ISSUE;".into(),
            "L_H_SPIN_EMPTY:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_empty_bar], %r_phase;".into(),
            "@!%p_arr bra L_H_SPIN_EMPTY;".into(),
            "L_H_PROD_ISSUE:".into(),
        ]);
    }
    body.extend([
        "mul.lo.u32 %r_chunk_row, %r_chunk, %r_csize;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_stage, {stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {header_bytes};"),
        format!("add.u32 %r_v_addr, %r_k_addr, {k_tile_bytes};"),
        format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], {tx_bytes};"),
    ]);
    emit_tma_tile_atoms(
        &mut body,
        spec.dtype,
        spec.swizzle,
        spec.key_dim,
        spec.chunk_size,
        "%r_k_addr",
        "%rd_tmap_k",
        TileRows::Heads { row: "%r_chunk_row", bh: "%r_bh" },
        "%r_bar",
    );
    if loads_b {
        let b_row_coord = if matches!(spec.stage, RecurrenceStage::ChunkOutput) {
            body.push(format!("mul.lo.u32 %r_b_row, %r_chunk, {};", spec.key_dim));
            "%r_b_row"
        } else {
            "%r_chunk_row"
        };
        emit_tma_tile_atoms(
            &mut body,
            spec.dtype,
            v_swz,
            spec.value_block,
            b_rows,
            "%r_v_addr",
            "%rd_tmap_v",
            TileRows::Heads { row: b_row_coord, bh: "%r_bh" },
            "%r_bar",
        );
    }
    body.push("L_H_PROD_NEXT:".into());
    if !grid_parallel {
        if spec.stages == 1 {
            body.extend([
                "setp.ge.u32 %p_not_pre, %r_chunk, 1;".into(),
                "@%p_not_pre xor.b32 %r_phase, %r_phase, 1;".into(),
            ]);
        } else {
            body.extend([
                "add.u32 %r_stage, %r_stage, 1;".into(),
                format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
                "@%p_wrap mov.u32 %r_stage, 0;".into(),
                format!("setp.ge.u32 %p_not_pre, %r_chunk, {};", spec.stages),
                "and.pred %p_flip, %p_wrap, %p_not_pre;".into(),
                "@%p_flip xor.b32 %r_phase, %r_phase, 1;".into(),
            ]);
        }
    } else if spec.stages > 1 {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
    }
    body.extend([
        "add.u32 %r_chunk, %r_chunk, 1;".into(),
        "bra L_H_PROD_LOOP;".into(),
        "L_H_PROD_EXIT:".into(),
        "ret;".into(),
        // Consumer warpgroup (`wg == 1`): claim derived launch-pool registers (`setmaxnreg.inc`),
        // run full-tile WGMMA, release TMA stage via `empty_bar`, and perform consumer-local epilogue/tri-solve.
        "L_H_REC_CONSUMER:".into(),
        format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"),
    ]);
    if matches!(spec.stage, RecurrenceStage::InterChunkState) {
        for i in 0..acc_regs {
            body.push(format!("mov.f32 %f_h{i}, 0f00000000;"));
        }
    }
    for i in 0..acc_regs {
        body.push(format!("mov.f32 %f_acc{i}, 0f00000000;"));
    }
    body.extend([
        "mov.u32 %r_chunk, %r_chunk_base;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_phase, 0;".into(),
        "L_H_CHUNK_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_chunk, %r_chunk_end;".into(),
        "@%p_done bra L_H_CHUNK_EXIT;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_stage, {stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {header_bytes};"),
        format!("add.u32 %r_v_addr, %r_k_addr, {k_tile_bytes};"),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
    ]);
    if !grid_parallel {
        body.push(format!("add.u32 %r_empty_bar, %r_bar, {empty_bar_base};"));
    }
    body.extend([
        "L_H_WAIT:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_bar], %r_phase;".into(),
        "@!%p_arr bra L_H_WAIT;".into(),
    ]);
    if direct_pkd {
        emit_per_key_dim_intra_gram_to_smem(
            &mut body,
            spec,
            true,
            smem_tri_off,
            "%r_cons_tid",
            cons_threads,
            "H",
        );
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            cons_bar.clone(),
        ]);
        if !grid_parallel {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into());
        }
    } else {
        emit_load_chunk_per_head_g_to_smem(
            &mut body,
            spec,
            smem_g_off,
            "%r_cons_tid",
            cons_threads,
            &cons_bar,
            "H",
        );
        emit_apply_chunk_smem_decay(
            &mut body,
            spec,
            true,
            true,
            "%r_cons_tid",
            cons_threads,
            &cons_bar,
            "H",
        );
        if row_tiles > 1 {
            // This warpgroup's key rows, 64 from its index's: their K columns' TMA atoms, each `C` rows deep.
            let tile_bytes = spec.dtype.checked_tile_bytes(64).unwrap_or(128) * spec.chunk_size;
            body.extend([
                "shr.u32 %r_a_rows, %r_cons_tid, 7;".into(),
                format!("mul.lo.u32 %r_a_rows, %r_a_rows, {tile_bytes};"),
            ]);
        }
        body.push("wgmma.fence.sync.aligned;".into());
        let b_base_reg = if loads_b { "%r_v_addr" } else { "%r_k_addr" };
        let wk_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
        let k_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.key_dim);
        let b_atom_bytes = if loads_b {
            tma_atom_bytes(spec.dtype, v_swz, spec.value_block)
        } else {
            k_atom_bytes
        };
        for step in 0..k_steps {
            let a_off = if a_mn_major {
                step * wk * k_atom_bytes
            } else {
                tma_atom_subtile_offset(spec.chunk_size, k_atom_bytes, wk_bytes, step)
            };
            let b_off = if b_mn_major {
                step * wk * b_atom_bytes
            } else {
                tma_atom_subtile_offset(b_rows, b_atom_bytes, wk_bytes, step)
            };
            let tail = if step == 0 {
                &wgmma_tail_zero
            } else {
                &wgmma_tail_acc
            };
            body.extend([
                format!("add.u32 %r_step_a, %r_k_addr, {a_off};"),
                format!("add.u32 %r_step_b, {b_base_reg}, {b_off};"),
            ]);
            if row_tiles > 1 {
                body.push("add.u32 %r_step_a, %r_step_a, %r_a_rows;".into());
            }
            emit_smem_desc_addr(&mut body, "%rd_da", &format!("{desc_a_base}"), "%r_step_a", "%rd_tmp");
            emit_smem_desc_addr(&mut body, "%rd_db", &format!("{desc_b_base}"), "%r_step_b", "%rd_tmp");
            body.push(format!(
                "wgmma.mma_async.sync.aligned.m64n{mma_n}k{wk}.f32.{dtype_ptx}.{dtype_ptx} {{{acc_list}}}, %rd_da, %rd_db, {tail}"
            ));
        }
        body.extend([
            "wgmma.commit_group.sync.aligned;".into(),
            "wgmma.wait_group.sync.aligned 0;".into(),
        ]);
        if !grid_parallel {
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into());
        }
        // Consumer-only full-tile Table-139 scatter (IntraChunkSolve) or state update/store (InterChunkState/ChunkOutput).
        emit_table139_stage_scatter_or_store(&mut body, spec, smem_tri_off, smem_g_off, mma_m, mma_n, n_groups);
    }
    if matches!(spec.stage, RecurrenceStage::IntraChunkSolve) {
        emit_intra_tri_solve_and_store(
            &mut body,
            spec,
            smem_tri_off,
            "%r_cons_tid",
            cons_threads,
            &cons_bar,
        );
    }
    body.push("add.u32 %r_chunk, %r_chunk, 1;".into());
    emit_rec_ring_advance(&mut body, spec.stages, "H");
    body.extend([
        "bra L_H_CHUNK_LOOP;".into(),
        "L_H_CHUNK_EXIT:".into(),
    ]);
    if spec.uses_pdl {
        body.push(cons_bar.clone());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: recurrence_params(spec, true),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_prod",
                    "%p_done",
                    "%p_arr",
                    "%p_prefill",
                    "%p_not_pre",
                    "%p_flip",
                    "%p_wrap",
                    "%p_strict_lt",
                    "%p_tri_end",
                    "%p_j_end",
                    "%p_first_chunk",
                    "%p_pkd_done",
                ],
            ),
            PtxRegDecl::named(PtxType::B16, &["%h_pkd0", "%h_pkd1"]),
            PtxRegDecl::named(PtxType::B32, &["%r_pkd_w", "%r_pkd_t"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_bh",
                    "%r_csize",
                    "%r_wg",
                    "%r_cons_tid",
                    "%r_cons_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_col_base",
                    "%r_col_cur",
                    "%r_row0",
                    "%r_row1",
                    "%r_nchunks",
                    "%r_seq",
                    "%r_chunk_base",
                    "%r_chunk_end",
                    "%r_smem32",
                    "%r_chunk",
                    "%r_chunk_row",
                    "%r_b_row",
                    "%r_tma_row",
                    "%r_tok_last",
                    "%r_stage",
                    "%r_phase",
                    "%r_bar",
                    "%r_empty_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_a_rows",
                    "%r_g_tok",
                    "%r_g_smem",
                    "%r_tri_base",
                    "%r_tri_idx",
                    "%r_tri_ptr",
                    "%r_tri_c",
                    "%r_pkd_idx",
                    "%r_pkd_row",
                    "%r_pkd_pc",
                    "%r_pkd_cb",
                    "%r_pkd_atom",
                    "%r_pkd_in",
                    "%r_pkd_off",
                    "%r_pkd_swz",
                    "%r_pkd_src",
                    "%r_pkd_dst",
                    "%r_pkd_g_off",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_g",
                    "%rd_g_chunk",
                    "%rd_pkd_g",
                    "%rd_beta",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_da",
                    "%rd_db",
                    "%rd_tmp",
                    "%rd_off",
                    "%rd_row_off",
                    "%rd_chunk_base",
                    "%rd_o_chunk",
                    "%rd_ptr",
                    "%rd_ptr_o",
                    "%rd_out",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_acc", acc_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_h", h_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_g",
                    "%f_decay0",
                    "%f_decay1",
                    "%f_beta0",
                    "%f_beta1",
                    "%f_a",
                    "%f_out",
                    "%f_x0",
                    "%f_x1",
                    "%f_g0",
                    "%f_g1",
                    "%f_d0",
                    "%f_d1",
                    "%f_y0",
                    "%f_y1",
                ],
            ),
        ],
        body: body.into(),
    }
}

/// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) and Consumer Blackwell (`sm_120a`) full-tile `mma.sync` recurrence.
fn build_mma_sync_rec_kernel(
    spec: &RecurrenceCodegenSpec,
    threads_per_block: u32,
    uses_tma: bool,
) -> PtxKernel {
    let k_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.chunk_size * spec.key_dim)
        .unwrap_or(0);
    let b_rows = match spec.stage {
        RecurrenceStage::IntraChunkSolve | RecurrenceStage::InterChunkState => spec.chunk_size,
        RecurrenceStage::ChunkOutput => spec.key_dim,
    };
    let b_cols = match spec.stage {
        RecurrenceStage::IntraChunkSolve => spec.key_dim,
        RecurrenceStage::InterChunkState | RecurrenceStage::ChunkOutput => spec.value_block,
    };
    let b_tile_bytes = spec
        .dtype
        .checked_tile_bytes(b_rows * b_cols)
        .unwrap_or(0);
    let k_row_bytes = spec.dtype.checked_tile_bytes(spec.key_dim).unwrap_or(0);
    let b_row_bytes = spec.dtype.checked_tile_bytes(b_cols).unwrap_or(0);
    let loads_b = !matches!(spec.stage, RecurrenceStage::IntraChunkSolve);
    // The chunk output's values are each chunk's state, rows of keys rather than of tokens.
    let values_are_states = matches!(spec.stage, RecurrenceStage::ChunkOutput);
    let direct_pkd = uses_direct_pkd_intra_gram(spec);
    let stage_bytes = if loads_b {
        k_tile_bytes + b_tile_bytes
    } else {
        k_tile_bytes
    };
    let stage_stride = align_up(stage_bytes, 1024);
    let header_bytes = align_up(spec.stages * 16 + 80, 1024);
    let smem_tri_off = header_bytes + stage_stride * spec.stages;
    let smem_g_off = smem_tri_off + align_up(spec.chunk_size * spec.chunk_size * 4, 1024);
    let mk = spec.dtype.mma_sync_k();
    let (mma_m, mma_n, mma_k, a_mn_major, b_mn_major) = match spec.stage {
        RecurrenceStage::IntraChunkSolve => (spec.chunk_size, spec.chunk_size, spec.key_dim, false, false),
        RecurrenceStage::InterChunkState => (spec.key_dim, spec.value_block, spec.chunk_size, true, true),
        RecurrenceStage::ChunkOutput => (spec.chunk_size, spec.value_block, spec.key_dim, false, true),
    };
    let k_steps = (mma_k / mk).max(1);
    let n_groups = (mma_n / 8).max(1);
    let acc_regs = n_groups * 4;
    let h_regs = if matches!(spec.stage, RecurrenceStage::InterChunkState) {
        acc_regs
    } else {
        1
    };

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bh, %ctaid.y;".into(),
        format!("mov.u32 %r_csize, {};", spec.chunk_size),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "shl.b32 %r_col_base, %r_col_lane, 1;".into(),
        "mad.lo.u32 %r_row0, %r_warp, 16, %r_group;".into(),
        "add.u32 %r_row1, %r_row0, 8;".into(),
        "ld.param.u32 %r_seq, [seq_len];".into(),
        // `ceil(T / C)` as `1 + (T - 1) / C`, which no sequence of a u32's tokens wraps.
        "sub.u32 %r_nchunks, %r_seq, 1;".into(),
        format!("div.u32 %r_nchunks, %r_nchunks, {};", spec.chunk_size),
        "add.u32 %r_nchunks, %r_nchunks, 1;".into(),
        "ld.param.u64 %rd_g, [ptr_g];".into(),
        "cvta.to.global.u64 %rd_g, %rd_g;".into(),
        "ld.param.u64 %rd_out, [ptr_out];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_ring, %r_smem32, {header_bytes};"),
    ]);
    if matches!(spec.stage, RecurrenceStage::InterChunkState) {
        for i in 0..acc_regs {
            body.push(format!("mov.f32 %f_h{i}, 0f00000000;"));
        }
    }
    if spec.delta_rule {
        body.push("ld.param.u64 %rd_beta, [ptr_beta];".into());
        body.push("cvta.to.global.u64 %rd_beta, %rd_beta;".into());
    }
    if uses_tma {
        body.extend([
            "mov.u64 %rd_tmap_k, tmap_k;".into(),
            "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
            "mov.u64 %rd_tmap_v, tmap_v;".into(),
            "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
            "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        ]);
        for s in 0..spec.stages {
            let off = s * 8;
            body.push(format!(
                "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], 1;"
            ));
        }
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            "bar.sync 0;".into(),
            "mov.pred %p_t0, %p_w0;".into(),
        ]);
    } else {
        body.extend([
            "ld.param.u64 %rd_k, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k, %rd_k;".into(),
            "ld.param.u64 %rd_v, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v, %rd_v;".into(),
            // A head's tokens `[T, Dk]` and values `[T, Bv]`, or its chunks' states `[NC * Dk, Bv]`.
            "mul.wide.u32 %rd_bh_k, %r_bh, %r_seq;".into(),
            format!("mul.lo.u64 %rd_bh_k, %rd_bh_k, {k_row_bytes};"),
            "add.u64 %rd_k, %rd_k, %rd_bh_k;".into(),
        ]);
        body.push(if values_are_states {
            "mul.wide.u32 %rd_bh_v, %r_bh, %r_nchunks;".into()
        } else {
            "mul.wide.u32 %rd_bh_v, %r_bh, %r_seq;".into()
        });
        body.extend([
            format!("mul.lo.u64 %rd_bh_v, %rd_bh_v, {};", if values_are_states { b_tile_bytes } else { b_row_bytes }),
            "add.u64 %rd_v, %rd_v, %rd_bh_v;".into(),
        ]);
    }
    let family = if uses_tma {
        NvidiaIsaFamily::BlackwellConsumerMmaTma
    } else {
        NvidiaIsaFamily::AmpereAdaMmaSync
    };
    let v_swz = spec.v_swizzle(family);
    let b_swz = if loads_b { v_swz } else { spec.swizzle };
    let grid_parallel = !matches!(spec.stage, RecurrenceStage::InterChunkState);
    if grid_parallel {
        body.extend([
            "mov.u32 %r_chunk_base, %ctaid.x;".into(),
            format!("mul.lo.u32 %r_chunk_base, %r_chunk_base, {};", spec.stages),
            "setp.ge.u32 %p_done, %r_chunk_base, %r_nchunks;".into(),
            "sub.u32 %r_chunk_cnt, %r_nchunks, %r_chunk_base;".into(),
            format!("min.u32 %r_chunk_cnt, %r_chunk_cnt, {};", spec.stages),
            "selp.u32 %r_chunk_cnt, 0, %r_chunk_cnt, %p_done;".into(),
        ]);
    } else {
        body.extend([
            "mov.u32 %r_chunk_base, 0;".into(),
            "mov.u32 %r_chunk_cnt, %r_nchunks;".into(),
        ]);
    }
    let ring = StepRing {
        stages: spec.stages,
        stage_stride,
        steps: "%r_chunk_cnt",
        smem: "%r_ring",
        refills: !grid_parallel,
    };
    let copies = if uses_tma {
        Copies::Tma { bars: "%r_smem32", bar: "%r_bar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    let load = |body: &mut Vec<String>, chunk: &str, suffix: &str| {
        let actual_chunk = if grid_parallel {
            body.push(format!("add.u32 %r_load_chunk, %r_chunk_base, {chunk};"));
            "%r_load_chunk"
        } else {
            chunk
        };
        if uses_tma {
            emit_chunk_tma(body, spec, family, actual_chunk);
            return;
        }
        // The chunk's tokens, fewer than `C` in a tail, whose rows past them copy as zeros.
        body.push(format!("mul.lo.u32 %r_valid_ld, {actual_chunk}, {};", spec.chunk_size));
        body.push("sub.u32 %r_valid_ld, %r_seq, %r_valid_ld;".into());
        body.push(format!("add.u32 %r_load_v, %r_sbase, {k_tile_bytes};"));
        body.push(format!("mul.wide.u32 %rd_off, {actual_chunk}, {k_tile_bytes};"));
        body.push("add.u64 %rd_ck, %rd_k, %rd_off;".into());
        emit_copy_rows(
            body, "%rd_ck", "%r_sbase", spec.chunk_size, k_row_bytes, k_row_bytes, u64::from(k_row_bytes), CopyOrder::Linear,
            Tail::Zeros("%r_valid_ld"), threads_per_block, &format!("RK_{suffix}"),
        );
        if loads_b {
            body.push(format!("mul.wide.u32 %rd_off, {actual_chunk}, {b_tile_bytes};"));
            body.push("add.u64 %rd_cv, %rd_v, %rd_off;".into());
            let tail = if values_are_states { Tail::Whole } else { Tail::Zeros("%r_valid_ld") };
            emit_copy_rows(
                body, "%rd_cv", "%r_load_v", b_rows, b_row_bytes, b_row_bytes, u64::from(b_row_bytes), CopyOrder::Linear, tail,
                threads_per_block, &format!("RV_{suffix}"),
            );
        }
    };
    let step = |body: &mut Vec<String>| {
        if grid_parallel {
            body.push("add.u32 %r_chunk, %r_chunk_base, %r_kidx;".into());
        } else {
            body.push("mov.u32 %r_chunk, %r_kidx;".into());
        }
        body.extend([
            "mov.u32 %r_k_addr, %r_sbase;".into(),
            format!("add.u32 %r_v_addr, %r_sbase, {k_tile_bytes};"),
        ]);
        if direct_pkd {
            emit_per_key_dim_intra_gram_to_smem(
                body,
                spec,
                uses_tma,
                smem_tri_off,
                "%r_tid",
                threads_per_block,
                "MMA",
            );
        } else {
            emit_apply_chunk_smem_decay(
                body,
                spec,
                uses_tma,
                false,
                "%r_tid",
                threads_per_block,
                "bar.sync 0;",
                "MMA",
            );
            let mma_op = |d0: &str, d1: &str, d2: &str, d3: &str| {
                spec.dtype.mma_sync_instruction(
                    &format!("{{{d0}, {d1}, {d2}, {d3}}}"),
                    "{%r_a0, %r_a1, %r_a2, %r_a3}",
                    "{%r_b0, %r_b1}",
                    &format!("{{{d0}, {d1}, {d2}, {d3}}}"),
                    "%r_sfa",
                    "%r_sfb",
                )
            };
            let b_base_reg = if loads_b { "%r_v_addr" } else { "%r_k_addr" };
            let b_row_stride = if loads_b { b_row_bytes } else { k_row_bytes };
            body.extend([
                // Bit-exact `ldmatrix` lane offsets:
                // - K-major A (`x4`): row = `warp*16 + (lane & 15)`, col_bytes = `(lane & 16)`
                // - MN-major A (`x4.trans`): row = `step*16 + ((lane & 7) + ((lane & 16) >> 1))`, col_bytes = `warp*32 + (lane & 8)*2`
                // - K-major B (`x2`): row = `g*8 + (lane & 7)`, col_bytes = `(lane & 8) << 1`
                // - MN-major B (`x2.trans`): row = `step*16 + (lane & 15)`, col_bytes = `g * 16`
                "and.b32 %r_lm_arow, %r_lane, 15;".into(),
                "and.b32 %r_lm_acol, %r_lane, 16;".into(),
                "and.b32 %r_lm_brow, %r_lane, 7;".into(),
                "and.b32 %r_lm_bcol, %r_lane, 8;".into(),
                "shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into(),
                "mad.lo.u32 %r_wrow, %r_warp, 16, %r_lm_arow;".into(),
                // For MN-major A `ldmatrix.m8n8.x4.trans`: sub-matrices 0,1 share rows 0..7 across cols [0,16),
                // sub-matrices 2,3 share rows 8..15 across cols [0,16): `trow = (lane & 7) + ((lane & 16) >> 1)`,
                // `tcol = warp*32 + ((lane & 8) << 1)`.
                "shr.u32 %r_at_hi, %r_lm_acol, 1;".into(),
                "add.u32 %r_lm_atrow, %r_lm_brow, %r_at_hi;".into(),
                "mad.lo.u32 %r_lm_atcol, %r_warp, 32, %r_lm_bcol;".into(),
            ]);
            for i in 0..acc_regs {
                body.push(format!("mov.f32 %f_acc{i}, 0f00000000;"));
            }
            let mk_bytes = spec.dtype.checked_tile_bytes(mk).unwrap_or(32);
            let n8_bytes = spec.dtype.checked_tile_bytes(8).unwrap_or(16);
            let k_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.key_dim);
            let b_atom_bytes = if loads_b {
                tma_atom_bytes(spec.dtype, v_swz, spec.value_block)
            } else {
                k_atom_bytes
            };
            for step in 0..k_steps {
                let k_byte = step * mk_bytes;
                let k_row_base = step * mk;
                if a_mn_major {
                    if k_row_base == 0 {
                        body.push("mov.u32 %r_a_row, %r_lm_atrow;".into());
                    } else {
                        body.push(format!("add.u32 %r_a_row, %r_lm_atrow, {k_row_base};"));
                    }
                    let split_atoms = uses_tma && k_atom_bytes > 0 && k_atom_bytes < k_row_bytes;
                    let col_reg = if split_atoms {
                        if k_atom_bytes.is_power_of_two() {
                            let sh = k_atom_bytes.trailing_zeros();
                            let mask = k_atom_bytes - 1;
                            body.push(format!("shr.u32 %r_atom, %r_lm_atcol, {sh};"));
                            body.push(format!("and.b32 %r_col_cur, %r_lm_atcol, {mask};"));
                        } else {
                            body.push(format!("div.u32 %r_atom, %r_lm_atcol, {k_atom_bytes};"));
                            body.push(format!("rem.u32 %r_col_cur, %r_lm_atcol, {k_atom_bytes};"));
                        }
                        "%r_col_cur"
                    } else {
                        "%r_lm_atcol"
                    };
                    emit_smem_ld_addr(
                        body,
                        "%r_ld_a",
                        "%r_k_addr",
                        "%r_a_row",
                        col_reg,
                        spec.chunk_size,
                        k_row_bytes,
                        k_atom_bytes,
                        0,
                        uses_tma,
                        spec.swizzle,
                        "%r_swz",
                    );
                    if split_atoms {
                        body.push(format!(
                            "mad.lo.u32 %r_ld_a, %r_atom, {}, %r_ld_a;",
                            spec.chunk_size * k_atom_bytes
                        ));
                    }
                    body.push("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld_a];".into());
                } else {
                    emit_smem_ld_addr(
                        body,
                        "%r_ld_a",
                        "%r_k_addr",
                        "%r_wrow",
                        "%r_lm_acol",
                        spec.chunk_size,
                        k_row_bytes,
                        k_atom_bytes,
                        k_byte,
                        uses_tma,
                        spec.swizzle,
                        "%r_swz",
                    );
                    body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld_a];".into());
                }
                for g in 0..n_groups {
                    let d0 = format!("%f_acc{}", g * 4);
                    let d1 = format!("%f_acc{}", g * 4 + 1);
                    let d2 = format!("%f_acc{}", g * 4 + 2);
                    let d3 = format!("%f_acc{}", g * 4 + 3);
                    if b_mn_major {
                        if k_row_base == 0 {
                            body.push("mov.u32 %r_b_ldrow, %r_lm_arow;".into());
                        } else {
                            body.push(format!("add.u32 %r_b_ldrow, %r_lm_arow, {k_row_base};"));
                        }
                        emit_smem_ld_addr(
                            body,
                            "%r_ld_b",
                            b_base_reg,
                            "%r_b_ldrow",
                            "0",
                            b_rows,
                            b_row_stride,
                            b_atom_bytes,
                            g * n8_bytes,
                            uses_tma,
                            b_swz,
                            "%r_swz",
                        );
                        body.push("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r_b0, %r_b1}, [%r_ld_b];".into());
                    } else {
                        let b_row_off = g * 8;
                        if b_row_off == 0 {
                            body.push("mov.u32 %r_b_ldrow, %r_lm_brow;".into());
                        } else {
                            body.push(format!("add.u32 %r_b_ldrow, %r_lm_brow, {b_row_off};"));
                        }
                        emit_smem_ld_addr(
                            body,
                            "%r_ld_b",
                            b_base_reg,
                            "%r_b_ldrow",
                            "%r_lm_bcol",
                            b_rows,
                            b_row_stride,
                            b_atom_bytes,
                            k_byte,
                            uses_tma,
                            b_swz,
                            "%r_swz",
                        );
                        body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_b0, %r_b1}, [%r_ld_b];".into());
                    }
                    body.push(mma_op(&d0, &d1, &d2, &d3));
                }
            }
            emit_load_chunk_per_head_g_to_smem(body, spec, smem_g_off, "%r_tid", threads_per_block, "bar.sync 0;", "MMA");
            emit_table139_stage_scatter_or_store(body, spec, smem_tri_off, smem_g_off, mma_m, mma_n, n_groups);
        }
        if matches!(spec.stage, RecurrenceStage::IntraChunkSolve) {
            emit_intra_tri_solve_and_store(body, spec, smem_tri_off, "%r_tid", threads_per_block, "bar.sync 0;");
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_MMA_CHUNK_EXIT", &load, &step, &|_| {});
    body.push("L_MMA_CHUNK_EXIT:".into());
    if !uses_tma {
        body.push("cp.async.wait_group 0;".into());
    }
    body.push("bar.sync 0;".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: recurrence_params(spec, uses_tma),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_chunk_ring(vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_cp_done",
                    "%p_cp_row",
                    "%p_strict_lt",
                    "%p_tri_end",
                    "%p_j_end",
                    "%p_first_chunk",
                    "%p_pkd_done",
                    "%p_done",
                    "%p_in",
                ],
            ),
            PtxRegDecl::named(PtxType::B16, &["%h_pkd0", "%h_pkd1"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_col_base",
                    "%r_col_cur",
                    "%r_row0",
                    "%r_row1",
                    "%r_bh",
                    "%r_csize",
                    "%r_nchunks",
                    "%r_seq",
                    "%r_chunk_base",
                    "%r_chunk_cnt",
                    "%r_load_chunk",
                    "%r_smem32",
                    "%r_chunk",
                    "%r_tok_last",
                    "%r_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_cp",
                    "%r_valid_ld",
                    "%r_lr",
                    "%r_lcb",
                    "%r_src_sz",
                    "%r_idx",
                    "%r_saddr",
                    "%r_lm_arow",
                    "%r_lm_acol",
                    "%r_lm_brow",
                    "%r_lm_bcol",
                    "%r_at_hi",
                    "%r_lm_atrow",
                    "%r_lm_atcol",
                    "%r_wrow",
                    "%r_a_row",
                    "%r_b_ldrow",
                    "%r_ld_a",
                    "%r_ld_b",
                    "%r_atom",
                    "%r_swz",
                    "%r_g_tok",
                    "%r_g_smem",
                    "%r_tri_base",
                    "%r_tri_idx",
                    "%r_tri_ptr",
                    "%r_tri_c",
                    "%r_pkd_idx",
                    "%r_pkd_row",
                    "%r_pkd_pc",
                    "%r_pkd_cb",
                    "%r_pkd_atom",
                    "%r_pkd_in",
                    "%r_pkd_off",
                    "%r_pkd_swz",
                    "%r_pkd_src",
                    "%r_pkd_dst",
                    "%r_pkd_g_off",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &[
                    "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_pkd_w", "%r_pkd_t",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_g",
                    "%rd_g_chunk",
                    "%rd_pkd_g",
                    "%rd_beta",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_k",
                    "%rd_v",
                    "%rd_bh_k",
                    "%rd_bh_v",
                    "%rd_ck",
                    "%rd_cv",
                    "%rd_tmp",
                    "%rd_off",
                    "%rd_row_off",
                    "%rd_chunk_base",
                    "%rd_o_chunk",
                    "%rd_ptr",
                    "%rd_ptr_o",
                    "%rd_out",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_acc", acc_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_h", h_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_g",
                    "%f_decay0",
                    "%f_decay1",
                    "%f_beta0",
                    "%f_beta1",
                    "%f_a",
                    "%f_out",
                    "%f_x0",
                    "%f_x1",
                    "%f_g0",
                    "%f_g1",
                    "%f_d0",
                    "%f_d1",
                    "%f_y0",
                    "%f_y1",
                ],
            ),
        ]),
        body: body.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};
    use crate::codegen::legalize::NvidiaTargetFacts;
    use crate::codegen::ir::audit_kernel_ir;

    fn operations(kernel: &GeneratedKernel) -> impl Iterator<Item = &PtxInst> {
        kernel.module.kernels.iter().flat_map(|k| k.body.stmts().unwrap()).filter_map(|stmt| match stmt {
            PtxStmt::Op { inst, .. } => Some(inst),
            _ => None,
        })
    }

    /// A forward's exit states (`H_{c+1}` at chunk `c`, `InterChunkState`'s tape of one head's `chunks`, each
    /// `state_bytes`) as the chunks' entering states the backward reads (`H_c` at chunk `c`, `ChunkFwdH`'s), chunk
    /// 0's the zero initial state.
    fn entering_states(exits: &[u8], chunks: usize, state_bytes: usize) -> Vec<u8> {
        let mut entering = vec![0u8; exits.len()];
        entering[state_bytes..].copy_from_slice(&exits[..(chunks - 1) * state_bytes]);
        entering
    }

    #[test]
    fn emits_and_audits_recurrence_stages_across_all_nvidia_families() {
        use RecurrenceStage::{ChunkOutput, InterChunkState, IntraChunkSolve};
        let cases = [
            (TargetSm::Sm100a, IntraChunkSolve, DecayKind::PerHead, true, true),
            (TargetSm::Sm100a, IntraChunkSolve, DecayKind::PerKeyDim, true, true),
            (TargetSm::Sm103a, InterChunkState, DecayKind::PerHead, true, true),
            (TargetSm::Sm90a, ChunkOutput, DecayKind::PerHead, false, false),
            (TargetSm::Sm90a, IntraChunkSolve, DecayKind::PerKeyDim, true, false),
            (TargetSm::Sm120a, InterChunkState, DecayKind::None, true, false),
            (TargetSm::Sm80, InterChunkState, DecayKind::PerHead, true, false),
        ];
        for (sm, stage, decay, delta_rule, pdl) in cases {
            let spec = RecurrenceCodegenSpec {
                symbol: format!("rime_rec_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                stage,
                decay,
                delta_rule,
                dtype: if matches!(decay, DecayKind::PerKeyDim)
                    && matches!(stage, RecurrenceStage::IntraChunkSolve)
                {
                    MmaDType::F16
                } else {
                    MmaDType::Bf16
                },
                chunk_size: 64,
                key_dim: 64,
                value_block: 64,
                stages: 2,
                uses_pdl: pdl,
                swizzle: SwizzleMode::B128,
            };
            let generated = emit_recurrence_ptx(&spec).unwrap();
            for k in &generated.module.kernels {
                audit_kernel_ir(k).unwrap();
            }
            let planned = plan_recurrence_with_facts(&spec, NvidiaTargetFacts::for_sm(sm).unwrap()).unwrap();
            assert_planned_matches_emitted(&spec.symbol, &planned, &generated);
        }
    }

    #[test]
    fn stage4_recurrence_planner_step_bwd_and_conv1d_emit_cleanly() {
        use crate::codegen::reduction::ReductionIoDType;

        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let step_req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStep,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerKeyDim,
            delta_rule: true,
            batch: 2,
            seq_len: 1,
            num_heads: 16,
            key_dim: 128,
            value_dim: 128,
            conv_width: 0,
            has_skip: true,
            has_state_in: true,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: true,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        let p_step = derive_recurrence_plan(step_req, b300).unwrap();
        assert_eq!(p_step.threads_per_block, 128);
        assert!(p_step.smem_bytes <= b300.max_smem_bytes);

        // No arbitrary 512 cap on step/bwd: Dk=768, Dv=768 fits SMEM cleanly.
        let wide_step = derive_recurrence_plan(
            RecurrencePlanRequest {
                key_dim: 768,
                value_dim: 768,
                ..step_req
            },
            b300,
        )
        .unwrap();
        assert!(wide_step.smem_bytes <= b300.max_smem_bytes);

        // Reject dropped/invalid configs explicitly (and accept arbitrary long-tap conv1d W=31 + bwd d_final_state).
        assert_eq!(
            derive_recurrence_plan(RecurrencePlanRequest { seq_len: 2, ..step_req }, b300).unwrap_err(),
            RecurrencePlanError::InvalidDimensions
        );
        assert_eq!(validate_conv1d_spec(31, 2560, false, b300).unwrap(), 256);
        assert_eq!(
            validate_conv1d_spec(0, 2560, false, b300).unwrap_err(),
            RecurrencePlanError::InvalidConvWidth
        );
        let conv_base = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::DepthwiseConv1dFwd,
            dtype: MmaDType::Bf16,
            decay: DecayKind::None,
            delta_rule: false,
            batch: 2,
            seq_len: 256,
            num_heads: 1,
            key_dim: 1,
            value_dim: 2560,
            conv_width: 4,
            has_skip: false,
            has_state_in: true,
            has_state_out: true,
            has_silu: true,
            has_bias: true,
            accurate: false,
            uses_pdl: true,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        assert_eq!(
            derive_recurrence_plan(RecurrencePlanRequest { conv_width: 1, ..conv_base }, b300).unwrap_err(),
            RecurrencePlanError::InvalidConvWidth
        );
        let conv31_bwd = derive_recurrence_plan(
            RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
                conv_width: 31,
                has_state_out: true,
                ..conv_base
            },
            b300,
        )
        .unwrap();
        assert_eq!(conv31_bwd.conv_width, 31);
        assert_eq!(
            derive_recurrence_plan(
                RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::RecurrentBackward,
                    seq_len: 64,
                    has_state_in: false,
                    ..step_req
                },
                b300
            )
            .unwrap_err(),
            RecurrencePlanError::TileUnsupportedOnFamily
        );
        for bad_chunk in [
            RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkState,
                seq_len: 2048,
                has_skip: false,
                has_state_in: true,
                has_state_out: false,
                ..step_req
            },
            RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkState,
                seq_len: 2048,
                has_skip: false,
                has_state_in: false,
                has_state_out: true,
                ..step_req
            },
            RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkState,
                seq_len: 2048,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                accurate: true,
                ..step_req
            },
            RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkIntra,
                dtype: MmaDType::F8E4M3,
                seq_len: 2048,
                key_dim: 48,
                value_dim: 128,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                ..step_req
            },
        ] {
            assert_eq!(
                derive_recurrence_plan(bad_chunk, b300).unwrap_err(),
                RecurrencePlanError::TileUnsupportedOnFamily
            );
        }
        // Explicit legal non-power-of-two chunk C=96 (SM103a ChunkState 64x64x96, 50,176 B)
        // is accepted by the shared planner without an artificial 16/32/64/128 whitelist.
        let c96_plan = derive_recurrence_plan(
            RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkState,
                dtype: MmaDType::Bf16,
                decay: DecayKind::PerHead,
                delta_rule: false,
                batch: 4,
                seq_len: 192,
                num_heads: 1,
                key_dim: 64,
                value_dim: 64,
                conv_width: 0,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                has_silu: false,
                has_bias: false,
                accurate: false,
                uses_pdl: false,
                requested_chunk_size: 96,
                requested_value_block: 64,
            },
            b300,
        )
        .expect("SM103a ChunkState C=96 must succeed in shared planner");
        assert_eq!(
            (
                c96_plan.chunk_size,
                c96_plan.value_block,
                c96_plan.stages,
                c96_plan.smem_bytes,
                c96_plan.tmem_columns,
                c96_plan.swizzle,
                c96_plan.k_outer_box,
            ),
            (96, 64, 2, 50_176, 128, SwizzleMode::B128, 96)
        );
        assert_eq!(
            emit_recurrence_step_ptx(RecurrenceStepSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::F32,
                req: step_req, // dtype=Bf16 != F32
                has_active: false,
            })
            .unwrap_err(),
            RecurrencePlanError::UnsupportedDTypeOnTarget.into()
        );

        // Shared single-source-of-truth plan -> emit -> FULL FormalKernelAbi launch validation
        // across SMs, T=192 -> C=64 and tails of T=101 and T=37 (its last chunk masked), asymmetric K/V TMA
        // swizzles (Dk=128, Dv=32 and Dk=128, Dv=8 -> v_swizzle=None), and non-pow2 value_block=96 on Hopper.
        for (sm, kind, stage, seq_len, dk, dv, exp_c, exp_vb, exp_kswz, exp_vswz) in [
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, RecurrenceStage::IntraChunkSolve, 2048u32, 128u32, 128u32, 64u32, 128u32, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, RecurrenceStage::IntraChunkSolve, 192, 128, 128, 64, 128, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkOutput, RecurrenceStage::ChunkOutput, 101, 128, 128, 64, 128, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm90a, RecurrenceKernelKind::ChunkState, RecurrenceStage::InterChunkState, 101, 64, 64, 64, 64, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm80, RecurrenceKernelKind::ChunkOutput, RecurrenceStage::ChunkOutput, 37, 64, 64, 64, 64, SwizzleMode::None, SwizzleMode::None),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, RecurrenceStage::IntraChunkSolve, 2048, 128, 32, 64, 32, SwizzleMode::B128, SwizzleMode::B64),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkState, RecurrenceStage::InterChunkState, 2048, 128, 8, 64, 8, SwizzleMode::B128, SwizzleMode::None),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkOutput, RecurrenceStage::ChunkOutput, 64, 384, 64, 64, 64, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm100a, RecurrenceKernelKind::ChunkState, RecurrenceStage::InterChunkState, 2048, 128, 128, 64, 128, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm90a, RecurrenceKernelKind::ChunkState, RecurrenceStage::InterChunkState, 2048, 64, 96, 64, 96, SwizzleMode::B128, SwizzleMode::B64),
            (TargetSm::Sm89, RecurrenceKernelKind::ChunkOutput, RecurrenceStage::ChunkOutput, 2048, 64, 64, 64, 64, SwizzleMode::None, SwizzleMode::None),
            (TargetSm::Sm80, RecurrenceKernelKind::ChunkIntra, RecurrenceStage::IntraChunkSolve, 2048, 64, 64, 64, 64, SwizzleMode::None, SwizzleMode::None),
            (TargetSm::Sm120a, RecurrenceKernelKind::ChunkOutput, RecurrenceStage::ChunkOutput, 2048, 64, 64, 64, 64, SwizzleMode::B128, SwizzleMode::B128),
        ] {
            let f = NvidiaTargetFacts::for_sm(sm).unwrap();
            let pdl = !matches!(sm, TargetSm::Sm80 | TargetSm::Sm89);
            let p = derive_recurrence_plan(
                RecurrencePlanRequest {
                    kind,
                    seq_len,
                    key_dim: dk,
                    value_dim: dv,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: false,
                    uses_pdl: pdl,
                    ..step_req
                },
                f,
            )
            .unwrap();
            assert_eq!(p.chunk_size, exp_c);
            assert_eq!(p.value_block, exp_vb);
            assert_eq!(p.swizzle, exp_kswz);
            assert_eq!(p.v_swizzle, exp_vswz);
            assert_eq!(dv % p.value_block, 0);
            let emitted = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: format!("rec_rt_{}_{}_{}_{}", sm.ptx_arch_name().unwrap(), kind.tag(), seq_len, dv),
                target_sm: sm,
                stage,
                decay: DecayKind::PerKeyDim,
                delta_rule: true,
                dtype: MmaDType::Bf16,
                chunk_size: p.chunk_size,
                key_dim: p.key_dim,
                value_block: p.value_block,
                stages: p.stages,
                uses_pdl: pdl,
                swizzle: p.swizzle,
            })
            .unwrap();
            assert_eq!(emitted.smem_bytes, p.smem_bytes);
            assert_eq!(emitted.tmem_columns, p.tmem_columns);
            assert_eq!(emitted.threads_per_block, p.threads_per_block);

            // Exercise full ABI + TMA descriptor acceptance on the EXACT requested shape!
            let bh = u64::from(step_req.batch) * u64::from(step_req.num_heads);
            let nchunks = u64::from(seq_len.div_ceil(p.chunk_size));
            let v_seq = if matches!(stage, RecurrenceStage::ChunkOutput) {
                nchunks * u64::from(p.key_dim)
            } else {
                u64::from(seq_len)
            };
            let (out_d2, out_d3) = match stage {
                RecurrenceStage::IntraChunkSolve => (u64::from(p.chunk_size), u64::from(p.chunk_size)),
                RecurrenceStage::InterChunkState => (u64::from(p.key_dim), u64::from(p.value_block)),
                RecurrenceStage::ChunkOutput => (u64::from(p.chunk_size), u64::from(p.value_block)),
            };
            let arg_contracts = [
                crate::codegen::tma::BufferContract {
                    dtype: crate::codegen::tma::BufferDType::Bf16,
                    rank: 3,
                    dims: [bh, u64::from(seq_len), u64::from(p.key_dim), 1, 1],
                },
                crate::codegen::tma::BufferContract {
                    dtype: crate::codegen::tma::BufferDType::Bf16,
                    rank: 3,
                    dims: [bh, v_seq, u64::from(p.value_block), 1, 1],
                },
                crate::codegen::tma::BufferContract {
                    dtype: crate::codegen::tma::BufferDType::F32,
                    rank: 4,
                    dims: [bh, nchunks, u64::from(p.chunk_size), u64::from(p.key_dim), 1],
                },
                crate::codegen::tma::BufferContract {
                    dtype: crate::codegen::tma::BufferDType::F32,
                    rank: 3,
                    dims: [bh, nchunks, u64::from(p.chunk_size), 1, 1],
                },
            ];
            let ret_contracts = [crate::codegen::tma::BufferContract {
                dtype: crate::codegen::tma::BufferDType::F32,
                rank: 4,
                dims: [bh, nchunks, out_d2, out_d3, 1],
            }];
            let bindings = if emitted.uses_tma {
                let k_tma = crate::codegen::tma::derive_tma_3d_plan_with_swizzle(
                    [bh, u64::from(seq_len), u64::from(p.key_dim)],
                    [p.k_outer_box, p.key_dim],
                    crate::codegen::tma::TmaDataType::BFloat16,
                    sm,
                    Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(p.swizzle)),
                )
                .unwrap()
                .spec;
                let v_tma = crate::codegen::tma::derive_tma_3d_plan_with_swizzle(
                    [bh, v_seq, u64::from(p.value_block)],
                    [p.v_outer_box, p.value_block],
                    crate::codegen::tma::TmaDataType::BFloat16,
                    sm,
                    Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(p.v_swizzle)),
                )
                .unwrap()
                .spec;
                vec![
                    crate::codegen::tma::KernelParamBinding::TmaInput { arg_index: 0, spec: k_tma },
                    crate::codegen::tma::KernelParamBinding::TmaInput { arg_index: 1, spec: v_tma },
                    crate::codegen::tma::KernelParamBinding::DeviceArg(2),
                    crate::codegen::tma::KernelParamBinding::DeviceRet(0),
                    crate::codegen::tma::KernelParamBinding::ScalarU32(seq_len),
                    crate::codegen::tma::KernelParamBinding::DeviceArg(3),
                ]
            } else {
                vec![
                    crate::codegen::tma::KernelParamBinding::DeviceArg(0),
                    crate::codegen::tma::KernelParamBinding::DeviceArg(1),
                    crate::codegen::tma::KernelParamBinding::DeviceArg(2),
                    crate::codegen::tma::KernelParamBinding::DeviceRet(0),
                    crate::codegen::tma::KernelParamBinding::ScalarU32(seq_len),
                    crate::codegen::tma::KernelParamBinding::DeviceArg(3),
                ]
            };
            let grid_x = match stage {
                RecurrenceStage::InterChunkState => 1,
                RecurrenceStage::IntraChunkSolve | RecurrenceStage::ChunkOutput => {
                    (nchunks as u32).div_ceil(p.stages)
                }
            };
            crate::codegen::abi::validate_stage4_launch_against_abi(
                &emitted.formal_abi,
                &bindings,
                sm,
                &arg_contracts,
                &ret_contracts,
                [grid_x, bh as u32, 1],
                [emitted.threads_per_block, 1, 1],
                [1, 1, 1],
                emitted.smem_bytes,
                None,
            )
            .unwrap();
        }

        for sm in [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let pdl = !matches!(sm, TargetSm::Sm80 | TargetSm::Sm89);
            for (decay, delta) in [
                (DecayKind::PerHead, true),
                (DecayKind::PerKeyDim, true),
                (DecayKind::PerHead, false),
            ] {
                let g = emit_recurrence_step_ptx(RecurrenceStepSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    req: RecurrencePlanRequest {
                        decay,
                        delta_rule: delta,
                        uses_pdl: pdl,
                        ..step_req
                    },
                    has_active: false,
                })
                .unwrap();
                assert_eq!(
                    g.formal_abi.arg_specs[0].dims[1],
                    crate::codegen::abi::DimConstraint::Fixed(16)
                );
                assert_eq!(
                    g.formal_abi.arg_specs[0].dims[2],
                    crate::codegen::abi::DimConstraint::Fixed(128)
                );
                assert_eq!(g.formal_abi.ret_specs.len(), 2);
            }

            let stateless = emit_recurrence_step_ptx(RecurrenceStepSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: RecurrencePlanRequest {
                    has_state_in: false,
                    has_state_out: false,
                    uses_pdl: pdl,
                    ..step_req
                },
                has_active: false,
            })
            .unwrap();
            assert_eq!(stateless.formal_abi.ret_specs.len(), 1);
            assert!(stateless.formal_abi.arg_specs.iter().all(|arg| arg.rank != Some(4)));

            let bwd = emit_recurrence_bwd_ptx(RecurrenceStepSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::RecurrentBackward,
                    seq_len: 64,
                    has_skip: true,
                    has_state_out: true,
                    uses_pdl: pdl,
                    ..step_req
                },
                has_active: false,
            })
            .unwrap();
            assert_eq!(
                bwd.formal_abi.arg_specs[4].dims[2],
                crate::codegen::abi::DimConstraint::Fixed(128 * 128)
            );
            assert_eq!(bwd.formal_abi.ret_specs.len(), 7); // dQ, dK, dV, dH0, dG, dBeta, dSkip

            let cf = emit_depthwise_conv1d_fwd_ptx(DepthwiseConv1dSpec::whole(sm, ReductionIoDType::Bf16, RecurrencePlanRequest {
                    uses_pdl: pdl,
                    ..conv_base
                }))
            .unwrap();
            assert_eq!(cf.formal_abi.ret_specs.len(), 2);

            let cb_spec = DepthwiseConv1dSpec::whole(sm, ReductionIoDType::Bf16, RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
                has_state_out: false,
                uses_pdl: pdl,
                ..conv_base
            });
            let cb = emit_depthwise_conv1d_bwd_ptx(cb_spec.clone()).unwrap();
            assert_eq!(cb.formal_abi.ret_specs.len(), 2); // dx, d_state_in
            let cb_sums =
                conv1d::emit_depthwise_conv1d_bwd_sums_ptx_with_facts(cb_spec, NvidiaTargetFacts::for_sm(sm).unwrap()).unwrap();
            assert_eq!(cb_sums.formal_abi.ret_specs.len(), 2); // dw, dbias
            for kernel in [&cb, &cb_sums] {
                assert!(!operations(kernel).any(|op| matches!(op, PtxInst::RedGlobal { .. }
                    | PtxInst::AtomGlobalAddU32 { .. } | PtxInst::AtomGlobalCas { .. })));
            }
        }
    }

    /// End-to-end multi-thread PTX behavioral witness for Stage 4 recurrence step & backward
    /// (multi-batch/multi-head delta-rule `PerKeyDim` with `has_skip` + nonzero `p_dh_final`
    /// checking `y`, `H_T`, `dQ`, `dK`, `dV`, `dG`, `d_beta`, `dH0`, `d_skip`; stateless step)
    /// plus zero-atomic single-pass register-shift causal depthwise conv1d fwd/bwd (+ SiLU +
    /// streaming `state_in`/`state_out`/`d_state_in` at both `T < W-1` and `T > W-1`) against
    /// exact f64 forward & central finite-difference gradients.
    #[test]
    fn behavioral_witness_recurrence_step_bwd_and_conv1d_vs_f64() {
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, f32_bytes, read_f32s, run_ptx_grid,
        };

        // 1. Multi-batch/multi-head (`B=2, H=2 => BH=4`) delta-rule PerKeyDim 3-step rollout +
        // exact reverse backward with `has_skip=true` and nonzero `p_dh_final` vs f64 finite-diff.
        let batch = 2usize;
        let heads = 2usize;
        let bh = batch * heads;
        let dk = 6usize;
        let dv = 5usize;
        let steps = 3usize;
        let base_step_req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStep,
            dtype: MmaDType::Tf32,
            decay: DecayKind::PerKeyDim,
            delta_rule: true,
            batch: batch as u32,
            seq_len: 1,
            num_heads: heads as u32,
            key_dim: dk as u32,
            value_dim: dv as u32,
            conv_width: 0,
            has_skip: true,
            has_state_in: true,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate: true,
            uses_pdl: false,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        let step_k = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            req: base_step_req,
            has_active: false,
        })
        .unwrap();
        let bwd_k = emit_recurrence_bwd_ptx(RecurrenceStepSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentBackward,
                seq_len: steps as u32,
                ..base_step_req
            },
            has_active: false,
        })
        .unwrap();

        let qs: Vec<f32> = (0..bh * steps * dk).map(|i| ((i as f32) * 0.29).sin() * 0.45).collect();
        let ks: Vec<f32> = (0..bh * steps * dk).map(|i| ((i as f32) * 0.37 + 0.2).cos() * 0.35).collect();
        let vs: Vec<f32> = (0..bh * steps * dv).map(|i| ((i as f32) * 0.41 - 0.1).sin() * 0.65).collect();
        let gs: Vec<f32> = (0..bh * steps * dk).map(|i| -0.15 - 0.07 * ((i % 5) as f32)).collect();
        let betas: Vec<f32> = (0..bh * steps).map(|i| 0.2 + 0.12 * ((i % 4) as f32)).collect();
        let skips: Vec<f32> = vec![0.45, -0.30];
        let h0: Vec<f32> = (0..bh * dk * dv).map(|i| ((i as f32) * 0.17).cos() * 0.25).collect();
        let d_o: Vec<f32> = (0..bh * steps * dv).map(|i| ((i as f32) * 0.51 + 0.3).sin() * 0.55).collect();
        let dh_final: Vec<f32> = (0..bh * dk * dv).map(|i| ((i as f32) * 0.23 - 0.4).cos() * 0.3).collect();

        // Roll out forward step-by-step across all `bh` lanes, collecting `h_prev_all[bh, t, dk*dv]`.
        let mut h_cur = h0.clone();
        let mut h_prev_all = vec![0.0f32; bh * steps * dk * dv];
        let mut ys_got = vec![0.0f32; bh * steps * dv];
        for t in 0..steps {
            let mut q_t = Vec::with_capacity(bh * dk);
            let mut k_t = Vec::with_capacity(bh * dk);
            let mut v_t = Vec::with_capacity(bh * dv);
            let mut g_t = Vec::with_capacity(bh * dk);
            let mut b_t = Vec::with_capacity(bh);
            for lane in 0..bh {
                let dst = (lane * steps + t) * dk * dv;
                h_prev_all[dst..dst + dk * dv].copy_from_slice(&h_cur[lane * dk * dv..(lane + 1) * dk * dv]);
                let qoff = (lane * steps + t) * dk;
                q_t.extend_from_slice(&qs[qoff..qoff + dk]);
                k_t.extend_from_slice(&ks[qoff..qoff + dk]);
                g_t.extend_from_slice(&gs[qoff..qoff + dk]);
                let voff = (lane * steps + t) * dv;
                v_t.extend_from_slice(&vs[voff..voff + dv]);
                b_t.push(betas[lane * steps + t]);
            }
            let res = run_ptx_grid(
                &step_k.ptx_text,
                [bh as u32, 1],
                step_k.threads_per_block,
                step_k.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_state_in", ParamVal::Buf(3)),
                    ("p_g", ParamVal::Buf(4)),
                    ("p_beta", ParamVal::Buf(5)),
                    ("p_skip", ParamVal::Buf(6)),
                    ("p_out", ParamVal::Buf(7)),
                    ("p_state_out", ParamVal::Buf(8)),
                    ("p_batch", ParamVal::U32(batch as u32)),
                ],
                vec![
                    f32_bytes(&q_t),
                    f32_bytes(&k_t),
                    f32_bytes(&v_t),
                    f32_bytes(&h_cur),
                    f32_bytes(&g_t),
                    f32_bytes(&b_t),
                    f32_bytes(&skips),
                    vec![0u8; bh * dv * 4],
                    vec![0u8; bh * dk * dv * 4],
                ],
            );
            let y_t = read_f32s(&res.buffers[7]);
            for lane in 0..bh {
                let dst = (lane * steps + t) * dv;
                ys_got[dst..dst + dv].copy_from_slice(&y_t[lane * dv..(lane + 1) * dv]);
            }
            h_cur = read_f32s(&res.buffers[8]);
        }

        let bwd_res = run_ptx_grid(
            &bwd_k.ptx_text,
            [bh as u32, 1],
            bwd_k.threads_per_block,
            bwd_k.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_do", ParamVal::Buf(3)),
                ("p_h_states", ParamVal::Buf(4)),
                ("p_dh_final", ParamVal::Buf(5)),
                ("p_g", ParamVal::Buf(6)),
                ("p_beta", ParamVal::Buf(7)),
                ("p_skip", ParamVal::Buf(8)),
                ("p_dq", ParamVal::Buf(9)),
                ("p_dk", ParamVal::Buf(10)),
                ("p_dv", ParamVal::Buf(11)),
                ("p_dh", ParamVal::Buf(12)),
                ("p_dg", ParamVal::Buf(13)),
                ("p_dbeta", ParamVal::Buf(14)),
                ("p_dskip", ParamVal::Buf(15)),
                ("p_bh", ParamVal::U32(bh as u32)),
                ("p_seq", ParamVal::U32(steps as u32)),
            ],
            vec![
                f32_bytes(&qs),
                f32_bytes(&ks),
                f32_bytes(&vs),
                f32_bytes(&d_o),
                f32_bytes(&h_prev_all),
                f32_bytes(&dh_final),
                f32_bytes(&gs),
                f32_bytes(&betas),
                f32_bytes(&skips),
                vec![0u8; bh * steps * dk * 4],
                vec![0u8; bh * steps * dk * 4],
                vec![0u8; bh * steps * dv * 4],
                vec![0u8; bh * dk * dv * 4],
                vec![0u8; bh * steps * dk * 4],
                vec![0u8; bh * steps * 4],
                vec![0u8; bh * 4],
            ],
        );

        let delta_loss_f64 = |qf: &[f64], kf: &[f64], vf: &[f64], gf: &[f64], bf: &[f64], skf: &[f64], h0f: &[f64]| -> (Vec<f64>, Vec<f64>, f64) {
            let mut h_all = h0f.to_vec();
            let mut ys = vec![0.0f64; bh * steps * dv];
            let mut loss = 0.0f64;
            for lane in 0..bh {
                let h_idx = lane % heads;
                let sk = skf[h_idx];
                let h_base = lane * dk * dv;
                for t in 0..steps {
                    let mut h_dec = vec![0.0f64; dk * dv];
                    for i in 0..dk {
                        let dec = gf[(lane * steps + t) * dk + i].exp2();
                        for j in 0..dv {
                            h_dec[i * dv + j] = h_all[h_base + i * dv + j] * dec;
                        }
                    }
                    for j in 0..dv {
                        let mut vhat = 0.0f64;
                        for i in 0..dk {
                            vhat += kf[(lane * steps + t) * dk + i] * h_dec[i * dv + j];
                        }
                        let v_val = vf[(lane * steps + t) * dv + j];
                        let u = bf[lane * steps + t] * (v_val - vhat);
                        let mut y = sk * v_val;
                        for i in 0..dk {
                            let hn = h_dec[i * dv + j] + kf[(lane * steps + t) * dk + i] * u;
                            h_all[h_base + i * dv + j] = hn;
                            y += qf[(lane * steps + t) * dk + i] * hn;
                        }
                        let y_pos = (lane * steps + t) * dv + j;
                        ys[y_pos] = y;
                        loss += y * (d_o[y_pos] as f64);
                    }
                }
            }
            for (h_val, &dhf_val) in h_all.iter().zip(&dh_final) {
                loss += h_val * (dhf_val as f64);
            }
            (ys, h_all, loss)
        };

        let qf: Vec<f64> = qs.iter().map(|&x| x as f64).collect();
        let kf: Vec<f64> = ks.iter().map(|&x| x as f64).collect();
        let vf: Vec<f64> = vs.iter().map(|&x| x as f64).collect();
        let gf: Vec<f64> = gs.iter().map(|&x| x as f64).collect();
        let bf: Vec<f64> = betas.iter().map(|&x| x as f64).collect();
        let skf: Vec<f64> = skips.iter().map(|&x| x as f64).collect();
        let h0f: Vec<f64> = h0.iter().map(|&x| x as f64).collect();
        let (ys_ref, ht_ref, _) = delta_loss_f64(&qf, &kf, &vf, &gf, &bf, &skf, &h0f);
        for (i, (&g, &r)) in ys_got.iter().zip(&ys_ref).enumerate() {
            assert!(((g as f64) - r).abs() < 2e-4, "delta step y[{i}]={g}, ref={r}");
        }
        for (i, (&g, &r)) in h_cur.iter().zip(&ht_ref).enumerate() {
            assert!(((g as f64) - r).abs() < 2e-4, "delta step H_T[{i}]={g}, ref={r}");
        }

        let got_dq = read_f32s(&bwd_res.buffers[9]);
        let got_dk = read_f32s(&bwd_res.buffers[10]);
        let got_dv = read_f32s(&bwd_res.buffers[11]);
        let got_dh0 = read_f32s(&bwd_res.buffers[12]);
        let got_dg = read_f32s(&bwd_res.buffers[13]);
        let got_db = read_f32s(&bwd_res.buffers[14]);
        let got_dskip = read_f32s(&bwd_res.buffers[15]);
        let eps = 1e-6f64;
        for h_idx in 0..heads {
            let mut sp = skf.clone();
            let mut sm = skf.clone();
            sp[h_idx] += eps;
            sm[h_idx] -= eps;
            let fd = (delta_loss_f64(&qf, &kf, &vf, &gf, &bf, &sp, &h0f).2
                - delta_loss_f64(&qf, &kf, &vf, &gf, &bf, &sm, &h0f).2)
                / (2.0 * eps);
            let got_sum: f64 = (0..batch).map(|b| got_dskip[b * heads + h_idx] as f64).sum();
            assert!((got_sum - fd).abs() < 5e-4, "dSkip[{h_idx}]={got_sum}, fd={fd}");
        }
        for idx in [0usize, 4, 7, 11] {
            let mut bp = bf.clone(); let mut bm = bf.clone(); bp[idx] += eps; bm[idx] -= eps;
            let fd = (delta_loss_f64(&qf, &kf, &vf, &gf, &bp, &skf, &h0f).2
                - delta_loss_f64(&qf, &kf, &vf, &gf, &bm, &skf, &h0f).2) / (2.0 * eps);
            assert!(((got_db[idx] as f64) - fd).abs() < 5e-4, "dBeta[{idx}]={}, fd={fd}", got_db[idx]);
        }
        for i in [0usize, 11, 37, 71] {
            let mut qp = qf.clone(); let mut qm = qf.clone(); qp[i] += eps; qm[i] -= eps;
            let fdq = (delta_loss_f64(&qp, &kf, &vf, &gf, &bf, &skf, &h0f).2 - delta_loss_f64(&qm, &kf, &vf, &gf, &bf, &skf, &h0f).2) / (2.0 * eps);
            assert!(((got_dq[i] as f64) - fdq).abs() < 5e-4, "dQ[{i}]={}, fd={fdq}", got_dq[i]);
            let mut kp = kf.clone(); let mut km = kf.clone(); kp[i] += eps; km[i] -= eps;
            let fdk = (delta_loss_f64(&qf, &kp, &vf, &gf, &bf, &skf, &h0f).2 - delta_loss_f64(&qf, &km, &vf, &gf, &bf, &skf, &h0f).2) / (2.0 * eps);
            assert!(((got_dk[i] as f64) - fdk).abs() < 5e-4, "dK[{i}]={}, fd={fdk}", got_dk[i]);
            let mut gp = gf.clone(); let mut gm = gf.clone(); gp[i] += eps; gm[i] -= eps;
            let fdg = (delta_loss_f64(&qf, &kf, &vf, &gp, &bf, &skf, &h0f).2 - delta_loss_f64(&qf, &kf, &vf, &gm, &bf, &skf, &h0f).2) / (2.0 * eps);
            assert!(((got_dg[i] as f64) - fdg).abs() < 5e-4, "dG[{i}]={}, fd={fdg}", got_dg[i]);
        }
        for i in [0usize, 9, 27, 59] {
            let mut vp = vf.clone(); let mut vm = vf.clone(); vp[i] += eps; vm[i] -= eps;
            let fdv = (delta_loss_f64(&qf, &kf, &vp, &gf, &bf, &skf, &h0f).2 - delta_loss_f64(&qf, &kf, &vm, &gf, &bf, &skf, &h0f).2) / (2.0 * eps);
            assert!(((got_dv[i] as f64) - fdv).abs() < 5e-4, "dV[{i}]={}, fd={fdv}", got_dv[i]);
        }
        for i in [0usize, 17, 63, 119] {
            let mut hp = h0f.clone(); let mut hm = h0f.clone(); hp[i] += eps; hm[i] -= eps;
            let fdh = (delta_loss_f64(&qf, &kf, &vf, &gf, &bf, &skf, &hp).2 - delta_loss_f64(&qf, &kf, &vf, &gf, &bf, &skf, &hm).2) / (2.0 * eps);
            assert!(((got_dh0[i] as f64) - fdh).abs() < 5e-4, "dH0[{i}]={}, fd={fdh}", got_dh0[i]);
        }

        // 2. Stateless `RecurrentStep` (`has_state_in=false, has_state_out=false`).
        let stateless_k = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            req: RecurrencePlanRequest {
                has_state_in: false,
                has_state_out: false,
                ..base_step_req
            },
            has_active: false,
        })
        .unwrap();
        let q0 = &qs[..bh * dk];
        let k0 = &ks[..bh * dk];
        let v0 = &vs[..bh * dv];
        let g0 = &gs[..bh * dk];
        let b0 = &betas[..bh];
        let sl_res = run_ptx_grid(
            &stateless_k.ptx_text,
            [bh as u32, 1],
            stateless_k.threads_per_block,
            stateless_k.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_g", ParamVal::Buf(3)),
                ("p_beta", ParamVal::Buf(4)),
                ("p_skip", ParamVal::Buf(5)),
                ("p_out", ParamVal::Buf(6)),
                ("p_batch", ParamVal::U32(batch as u32)),
            ],
            vec![
                f32_bytes(q0),
                f32_bytes(k0),
                f32_bytes(v0),
                f32_bytes(g0),
                f32_bytes(b0),
                f32_bytes(&skips),
                vec![0u8; bh * dv * 4],
            ],
        );
        let sl_y = read_f32s(&sl_res.buffers[6]);
        for lane in 0..bh {
            let dot_qk: f64 = (0..dk).map(|i| (q0[lane * dk + i] as f64) * (k0[lane * dk + i] as f64)).sum();
            let sk = skips[lane % heads] as f64;
            let bt = b0[lane] as f64;
            for j in 0..dv {
                let v = v0[lane * dv + j] as f64;
                let expect = (dot_qk * bt + sk) * v;
                assert!(((sl_y[lane * dv + j] as f64) - expect).abs() < 2e-4);
            }
        }

        // 2b. Masked `RecurrentStep` (`has_active=true`): active row updates state & output,
        //     inactive row zeroes output & preserves state bit-for-bit BOTH out-of-place AND
        //     in-place aliased (`p_state_in == p_state_out`, zero state reads/writes).
        {
            let act_k = emit_recurrence_step_ptx(RecurrenceStepSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::F32,
                req: base_step_req,
                has_active: true,
            })
            .unwrap();
            // batch=2, heads=2 -> lanes 0,1 active (b=0), lanes 2,3 inactive (b=1).
            let active_mask = vec![1u8, 0u8];
            let init_state: Vec<f32> = (0..bh * dk * dv).map(|i| ((i as f32) * 0.13 - 0.3).sin()).collect();
            let oop_res = run_ptx_grid(
                &act_k.ptx_text,
                [bh as u32, 1],
                act_k.threads_per_block,
                act_k.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_state_in", ParamVal::Buf(3)),
                    ("p_g", ParamVal::Buf(4)),
                    ("p_beta", ParamVal::Buf(5)),
                    ("p_skip", ParamVal::Buf(6)),
                    ("p_active", ParamVal::Buf(7)),
                    ("p_out", ParamVal::Buf(8)),
                    ("p_state_out", ParamVal::Buf(9)),
                    ("p_batch", ParamVal::U32(batch as u32)),
                ],
                vec![
                    f32_bytes(q0),
                    f32_bytes(k0),
                    f32_bytes(v0),
                    f32_bytes(&init_state),
                    f32_bytes(g0),
                    f32_bytes(b0),
                    f32_bytes(&skips),
                    active_mask.clone(),
                    vec![0x7fu8; bh * dv * 4], // poison output to verify inactive zero-fill
                    vec![0x7fu8; bh * dk * dv * 4],
                ],
            );
            let inp_res = run_ptx_grid(
                &act_k.ptx_text,
                [bh as u32, 1],
                act_k.threads_per_block,
                act_k.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_state_in", ParamVal::Buf(3)),
                    ("p_g", ParamVal::Buf(4)),
                    ("p_beta", ParamVal::Buf(5)),
                    ("p_skip", ParamVal::Buf(6)),
                    ("p_active", ParamVal::Buf(7)),
                    ("p_out", ParamVal::Buf(8)),
                    ("p_state_out", ParamVal::Buf(3)), // exact in-place alias!
                    ("p_batch", ParamVal::U32(batch as u32)),
                ],
                vec![
                    f32_bytes(q0),
                    f32_bytes(k0),
                    f32_bytes(v0),
                    f32_bytes(&init_state),
                    f32_bytes(g0),
                    f32_bytes(b0),
                    f32_bytes(&skips),
                    active_mask,
                    vec![0x7fu8; bh * dv * 4],
                ],
            );
            let oop_y = read_f32s(&oop_res.buffers[8]);
            let oop_s = read_f32s(&oop_res.buffers[9]);
            let inp_y = read_f32s(&inp_res.buffers[8]);
            let inp_s = read_f32s(&inp_res.buffers[3]);
            assert_eq!(oop_y, inp_y, "in-place and out-of-place masked step outputs must match bit-for-bit");
            assert_eq!(oop_s, inp_s, "in-place and out-of-place masked step states must match bit-for-bit");
            // Inactive batch row (b=1 -> lanes heads..2*heads) must zero output and preserve state exactly.
            for lane in heads..bh {
                for j in 0..dv {
                    assert_eq!(oop_y[lane * dv + j].to_bits(), 0u32, "inactive output must be 0.0");
                }
                for idx in 0..dk * dv {
                    assert_eq!(
                        oop_s[lane * dk * dv + idx].to_bits(),
                        init_state[lane * dk * dv + idx].to_bits(),
                        "inactive state must be preserved bit-for-bit"
                    );
                }
            }
            // Active batch row (b=0 -> lanes 0..heads) must have updated state away from init_state.
            assert_ne!(&oop_s[..dk * dv], &init_state[..dk * dv]);
        }

        // 3. Zero-atomic Causal Depthwise Conv1D Fwd & Bwd:
        //    (a) Exact boundary-state cotangent witness (`W=4, T=2, dy=0, d_final_state=[1,2,3]` ->
        //        `d_state_in=[0,0,1], dx=[2,3]`), and
        //    (b) Finite-difference verification of `(dx, dw, dbias, d_state_in)` with BOTH nonzero
        //        `dy` and nonzero `d_final_state` across BOTH the held walk (`W=4`, `T=2 < 3` and
        //        `T=5 > 3`) AND the streamed walk (`W=31`, `T=5 < 30` and `T=35 > 30`).
        {
            let bwd_only_sout = DepthwiseConv1dSpec::whole(TargetSm::Sm100a, ReductionIoDType::F32, RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
                    dtype: MmaDType::Tf32,
                    decay: DecayKind::None,
                    delta_rule: false,
                    batch: 1,
                    seq_len: 2,
                    num_heads: 1,
                    key_dim: 1,
                    value_dim: 1,
                    conv_width: 4,
                    has_skip: false,
                    has_state_in: true,
                    has_state_out: true,
                    has_silu: false,
                    has_bias: false,
                    accurate: true,
                    uses_pdl: false,
                    requested_chunk_size: 0,
                    requested_value_block: 0,
                });
            let (boundary, _) = conv1d::run_conv_backward(
                &bwd_only_sout,
                NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap(),
                vec![
                    ("p_x", f32_bytes(&[4.0, 5.0])),
                    ("p_w", f32_bytes(&[0.5, -0.25, 0.75, 1.0])),
                    ("p_dy0", f32_bytes(&[0.0, 0.0])),
                    ("p_state_in", f32_bytes(&[1.0, 2.0, 3.0])),
                    ("p_dstate_out", f32_bytes(&[1.0, 2.0, 3.0])),
                ],
            );
            assert_eq!(boundary[0], vec![2.0, 3.0]);
            assert_eq!(boundary[1], vec![0.0, 0.0, 1.0]);
        }

        for (w_len, seq_t, b_dim, c_dim) in [
            (4usize, 2usize, batch, 5usize),
            (4, 5, batch, 5),
            (31, 5, 1, 2),
            (31, 35, 1, 2),
        ] {
            let s_len = w_len - 1;
            let cw: Vec<f32> = (0..c_dim * w_len).map(|i| ((i as f32) * 0.43 + 0.1).cos() * 0.2).collect();
            let cbias: Vec<f32> = (0..c_dim).map(|i| (i as f32) * 0.1 - 0.2).collect();
            let s_init: Vec<f32> = (0..b_dim * s_len * c_dim).map(|i| ((i as f32) * 0.23).sin() * 0.4).collect();
            let ds_out: Vec<f32> = (0..b_dim * s_len * c_dim).map(|i| ((i as f32) * 0.37 + 0.2).cos() * 0.5).collect();
            let wf: Vec<f64> = cw.iter().map(|&v| v as f64).collect();
            let cbf: Vec<f64> = cbias.iter().map(|&v| v as f64).collect();
            let sif: Vec<f64> = s_init.iter().map(|&v| v as f64).collect();

            let conv_req = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dFwd,
                dtype: MmaDType::Tf32,
                decay: DecayKind::None,
                delta_rule: false,
                batch: b_dim as u32,
                seq_len: seq_t as u32,
                num_heads: 1,
                key_dim: 1,
                value_dim: c_dim as u32,
                conv_width: w_len as u32,
                has_skip: false,
                has_state_in: true,
                has_state_out: true,
                has_silu: true,
                has_bias: true,
                accurate: true,
                uses_pdl: false,
                requested_chunk_size: 0,
                requested_value_block: 0,
            };
            let cf_k = emit_depthwise_conv1d_fwd_ptx(DepthwiseConv1dSpec::whole(TargetSm::Sm100a, ReductionIoDType::F32, conv_req))
            .unwrap();
            let cb_k = DepthwiseConv1dSpec::whole(TargetSm::Sm100a, ReductionIoDType::F32, RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
                has_state_out: true,
                ..conv_req
            });

            let cx_in: Vec<f32> = (0..b_dim * seq_t * c_dim).map(|i| ((i as f32) * 0.31).sin()).collect();
            let cdy: Vec<f32> = (0..b_dim * seq_t * c_dim).map(|i| ((i as f32) * 0.57).cos() * 0.7).collect();
            let xf: Vec<f64> = cx_in.iter().map(|&v| v as f64).collect();

            let crate::codegen::abi::GridDimRule::CeilDivArgDim { div, mul, .. } = cf_k.formal_abi.grid_rules[1] else {
                panic!("a conv's programs are its spans' channel blocks");
            };
            let fwd_res = run_ptx_grid(
                &cf_k.ptx_text,
                [b_dim as u32, (seq_t as u32).div_ceil(div) * mul],
                cf_k.threads_per_block,
                cf_k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_bias", ParamVal::Buf(2)),
                    ("p_state_in", ParamVal::Buf(3)),
                    ("p_out0", ParamVal::Buf(4)),
                    ("p_state_out", ParamVal::Buf(5)),
                    ("p_batch", ParamVal::U32(b_dim as u32)),
                    ("p_seq", ParamVal::U32(seq_t as u32)),
                    ("p_channels", ParamVal::U32(c_dim as u32)),
                ],
                vec![
                    f32_bytes(&cx_in),
                    f32_bytes(&cw),
                    f32_bytes(&cbias),
                    f32_bytes(&s_init),
                    vec![0u8; b_dim * seq_t * c_dim * 4],
                    vec![0u8; b_dim * s_len * c_dim * 4],
                ],
            );
            let got_out = read_f32s(&fwd_res.buffers[4]);
            let got_sout = read_f32s(&fwd_res.buffers[5]);

            let conv_fwd_and_loss = |xv: &[f64], wv: &[f64], bv: &[f64], siv: &[f64]| -> (Vec<f64>, Vec<f64>, f64) {
                let mut outs = vec![0.0f64; b_dim * seq_t * c_dim];
                let mut souts = vec![0.0f64; b_dim * s_len * c_dim];
                let mut loss = 0.0f64;
                for b in 0..b_dim {
                    for c in 0..c_dim {
                        let pad = |pos: isize| -> f64 {
                            if pos < 0 {
                                siv[(b * s_len + (pos + s_len as isize) as usize) * c_dim + c]
                            } else {
                                xv[(b * seq_t + pos as usize) * c_dim + c]
                            }
                        };
                        for t in 0..seq_t {
                            let mut pre = bv[c];
                            for k in 0..w_len {
                                let pos = t as isize - (s_len - k) as isize;
                                pre += pad(pos) * wv[c * w_len + k];
                            }
                            let y = pre / (1.0 + (-pre).exp());
                            let idx = (b * seq_t + t) * c_dim + c;
                            outs[idx] = y;
                            loss += y * (cdy[idx] as f64);
                        }
                        for s in 0..s_len {
                            let pos = seq_t as isize - s_len as isize + s as isize;
                            let val = pad(pos);
                            let sidx = (b * s_len + s) * c_dim + c;
                            souts[sidx] = val;
                            loss += val * (ds_out[sidx] as f64);
                        }
                    }
                }
                (outs, souts, loss)
            };
            let (ref_out, ref_sout, _) = conv_fwd_and_loss(&xf, &wf, &cbf, &sif);
            for (i, (&g, &r)) in got_out.iter().zip(&ref_out).enumerate() {
                assert!(((g as f64) - r).abs() < 2e-4, "conv W={w_len} T={seq_t} out[{i}]={g}, ref={r}");
            }
            for (i, (&g, &r)) in got_sout.iter().zip(&ref_sout).enumerate() {
                assert!(((g as f64) - r).abs() < 1e-6, "conv W={w_len} T={seq_t} sout[{i}]={g}, ref={r}");
            }

            let ([got_dx, got_dsin, got_dw, got_dbias], cb_layout) = conv1d::run_conv_backward(
                &cb_k,
                NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap(),
                vec![
                    ("p_x", f32_bytes(&cx_in)),
                    ("p_w", f32_bytes(&cw)),
                    ("p_dy0", f32_bytes(&cdy)),
                    ("p_bias", f32_bytes(&cbias)),
                    ("p_state_in", f32_bytes(&s_init)),
                    ("p_dstate_out", f32_bytes(&ds_out)),
                ],
            );
            assert_eq!(cb_layout.streamed, w_len == 31, "a 31-tap filter streams: {cb_layout:?}");
            for (i, &g) in got_dx.iter().enumerate() {
                let mut xp = xf.clone(); let mut xm = xf.clone(); xp[i] += eps; xm[i] -= eps;
                let fd = (conv_fwd_and_loss(&xp, &wf, &cbf, &sif).2 - conv_fwd_and_loss(&xm, &wf, &cbf, &sif).2) / (2.0 * eps);
                assert!(((g as f64) - fd).abs() < 5e-4, "conv W={w_len} T={seq_t} dx[{i}]={g}, fd={fd}");
            }
            for (i, &g) in got_dw.iter().enumerate() {
                let mut wp = wf.clone(); let mut wm = wf.clone(); wp[i] += eps; wm[i] -= eps;
                let fd = (conv_fwd_and_loss(&xf, &wp, &cbf, &sif).2 - conv_fwd_and_loss(&xf, &wm, &cbf, &sif).2) / (2.0 * eps);
                assert!(((g as f64) - fd).abs() < 5e-4, "conv W={w_len} T={seq_t} dw[{i}]={g}, fd={fd}");
            }
            for (i, &g) in got_dbias.iter().enumerate() {
                let mut bp = cbf.clone(); let mut bm = cbf.clone(); bp[i] += eps; bm[i] -= eps;
                let fd = (conv_fwd_and_loss(&xf, &wf, &bp, &sif).2 - conv_fwd_and_loss(&xf, &wf, &bm, &sif).2) / (2.0 * eps);
                assert!(((g as f64) - fd).abs() < 5e-4, "conv W={w_len} T={seq_t} dbias[{i}]={g}, fd={fd}");
            }
            for (i, &g) in got_dsin.iter().enumerate() {
                let mut sp = sif.clone(); let mut sm = sif.clone(); sp[i] += eps; sm[i] -= eps;
                let fd = (conv_fwd_and_loss(&xf, &wf, &cbf, &sp).2 - conv_fwd_and_loss(&xf, &wf, &cbf, &sm).2) / (2.0 * eps);
                assert!(((g as f64) - fd).abs() < 5e-4, "conv W={w_len} T={seq_t} d_state_in[{i}]={g}, fd={fd}");
            }
        }
    }

    #[test]
    fn behavioral_witness_stage4_theme8_step_pool_and_chunk_bwd_vq_held_sum_vs_f64() {
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, f32_bytes, read_bf16s, read_f32s, run_ptx_grid,
        };

        let rbf16 = |x: f32| -> f32 {
            let b = x.to_bits();
            let round = ((b >> 16) & 1) + 0x7FFF;
            f32::from_bits(b.wrapping_add(round) & 0xFFFF_0000)
        };
        let s32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        // 1. Forked / checkpointed `RecurrentStepPool` across two value stripes:
        //    `slots = 4`, `B = 4`, `H = 2`, `Dk = 8`, `Dv = 48`, delta-rule + PerKeyDim + skip.
        //    - b=0: fork slot 0 -> slot 1 (slot 0 must stay untouched!)
        //    - b=1: fork slot 0 -> slot 2 (shared prefix parent -> two independent child slots!)
        //    - b=2: zero-init `src=-1` -> slot 3
        //    - b=3: read-only `src=0`, `dst=-1` (no state writeback!)
        let (b_sz, n_slots, h_cnt, dk, dv) = (4usize, 4usize, 2usize, 8usize, 48usize);
        let q: Vec<f32> = (0..b_sz * h_cnt * dk).map(|i| (((i * 7 + 1) % 11) as f32 - 5.0) * 0.1).collect();
        let k: Vec<f32> = (0..b_sz * h_cnt * dk).map(|i| (((i * 5 + 3) % 13) as f32 - 6.0) * 0.1).collect();
        let v: Vec<f32> = (0..b_sz * h_cnt * dv).map(|i| (((i * 3 + 5) % 9) as f32 - 4.0) * 0.15).collect();
        let g: Vec<f32> = (0..b_sz * h_cnt * dk).map(|i| -0.05 * ((i % 9) as f32 + 1.0)).collect();
        let beta: Vec<f32> = (0..b_sz * h_cnt).map(|i| 0.25 + 0.1 * ((i % 4) as f32)).collect();
        let skip: Vec<f32> = vec![0.35, -0.2];
        let mut pool_in: Vec<f32> = (0..n_slots * h_cnt * dk * dv)
            .map(|i| (((i * 11 + 2) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let pool_orig = pool_in.clone();
        let src_slots = vec![0i32, 0, -1, 0];
        let dst_slots = vec![1i32, 2, 3, -1];

        let pool_k = emit_recurrence_step_pool_ptx(RecurrenceStepSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentStepPool,
                dtype: MmaDType::Tf32,
                decay: DecayKind::PerKeyDim,
                delta_rule: true,
                batch: b_sz as u32,
                seq_len: 1,
                num_heads: h_cnt as u32,
                key_dim: dk as u32,
                value_dim: dv as u32,
                conv_width: 0,
                has_skip: true,
                has_state_in: true,
                has_state_out: true,
                has_silu: false,
                has_bias: false,
                accurate: true,
                uses_pdl: false,
                requested_chunk_size: 0,
                requested_value_block: 0,
            },
            has_active: false,
        })
        .unwrap();
        assert!(operations(&pool_k).any(|op| matches!(op,
            PtxInst::Load { space: Space::Global, ty: PtxType::F32, dst, .. } if dst.len() == 4)));
        assert!(operations(&pool_k).any(|op| matches!(op,
            PtxInst::Store { space: Space::Global, ty: PtxType::F32, src, .. } if src.len() == 4)));

        // Enforce strictly disjoint snapshot-safe pool buffers at the ABI boundary:
        // aliasing `(arg3 -> ret1)` MUST be rejected, disjoint `[]` accepted on `grid = [H, 2, 1]`.
        {
            use crate::codegen::abi::validate_stage4_launch_against_abi;
            use crate::codegen::tma::{BufferContract, BufferDType as Bt, KernelParamBinding as Kpb};
            let bc = |dtype: Bt, dims: &[u64]| -> BufferContract {
                let mut arr = [1u64; 5];
                for (i, &v) in dims.iter().enumerate() {
                    arr[i] = v;
                }
                BufferContract { dtype, rank: dims.len() as u8, dims: arr }
            };
            let p_args = vec![
                bc(Bt::F32, &[b_sz as u64, h_cnt as u64, dk as u64]),
                bc(Bt::F32, &[b_sz as u64, h_cnt as u64, dk as u64]),
                bc(Bt::F32, &[b_sz as u64, h_cnt as u64, dv as u64]),
                bc(Bt::F32, &[n_slots as u64, h_cnt as u64, dk as u64, dv as u64]),
                bc(Bt::S32, &[b_sz as u64]),
                bc(Bt::S32, &[b_sz as u64]),
                bc(Bt::F32, &[b_sz as u64, h_cnt as u64, dk as u64]),
                bc(Bt::F32, &[b_sz as u64, h_cnt as u64]),
                bc(Bt::F32, &[h_cnt as u64]),
            ];
            let p_rets = vec![
                bc(Bt::F32, &[b_sz as u64, h_cnt as u64, dv as u64]),
                bc(Bt::F32, &[n_slots as u64, h_cnt as u64, dk as u64, dv as u64]),
            ];
            let p_bind = vec![
                Kpb::DeviceArg(0), Kpb::DeviceArg(1), Kpb::DeviceArg(2), Kpb::DeviceArg(3),
                Kpb::DeviceArg(4), Kpb::DeviceArg(5), Kpb::DeviceArg(6), Kpb::DeviceArg(7),
                Kpb::DeviceArg(8), Kpb::DeviceRet(0), Kpb::DeviceRet(1),
                Kpb::ScalarU32(b_sz as u32), Kpb::ScalarU32(n_slots as u32),
            ];
            assert!(
                validate_stage4_launch_against_abi(
                    &pool_k.formal_abi, &p_bind, TargetSm::Sm103a, &p_args, &p_rets,
                    [h_cnt as u32, 2, 1], [128, 1, 1], [1, 1, 1],
                    pool_k.smem_bytes, Some(&[(3, 1)]),
                )
                .is_err(),
                "RecurrentStepPool must reject aliased pool buffers to guarantee snapshot safety"
            );
            assert!(
                validate_stage4_launch_against_abi(
                    &pool_k.formal_abi, &p_bind, TargetSm::Sm103a, &p_args, &p_rets,
                    [h_cnt as u32, 2, 1], [128, 1, 1], [1, 1, 1],
                    pool_k.smem_bytes, Some(&[]),
                )
                .is_ok(),
                "RecurrentStepPool must accept disjoint out-of-place state pool buffers"
            );
        }
        let pool_res = run_ptx_grid(
            &pool_k.ptx_text,
            [h_cnt as u32, 2],
            pool_k.threads_per_block,
            pool_k.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_state_in", ParamVal::Buf(3)),
                ("p_src_slots", ParamVal::Buf(4)),
                ("p_dst_slots", ParamVal::Buf(5)),
                ("p_g", ParamVal::Buf(6)),
                ("p_beta", ParamVal::Buf(7)),
                ("p_skip", ParamVal::Buf(8)),
                ("p_out", ParamVal::Buf(9)),
                ("p_state_out", ParamVal::Buf(10)), // strictly disjoint output pool!
                ("p_batch", ParamVal::U32(b_sz as u32)),
                ("p_num_slots", ParamVal::U32(n_slots as u32)),
            ],
            vec![
                f32_bytes(&q),
                f32_bytes(&k),
                f32_bytes(&v),
                f32_bytes(&pool_in),
                s32_bytes(&src_slots),
                s32_bytes(&dst_slots),
                f32_bytes(&g),
                f32_bytes(&beta),
                f32_bytes(&skip),
                vec![0u8; b_sz * h_cnt * dv * 4],
                vec![0xDEu8; n_slots * h_cnt * dk * dv * 4], // poisoned disjoint output!
            ],
        );
        let got_y = read_f32s(&pool_res.buffers[9]);
        let got_pool = read_f32s(&pool_res.buffers[10]);
        assert_eq!(read_f32s(&pool_res.buffers[3]), pool_orig, "input snapshot must stay unmodified");
        // Untouched parent slot 0 was preserved verbatim into disjoint `p_state_out`!
        let slot_elems = h_cnt * dk * dv;
        assert_eq!(&got_pool[0..slot_elems], &pool_orig[0..slot_elems], "fork parent slot 0 must stay untouched out of place");
        // Verify exact f64 outputs & forked/zero-init slots 1, 2, 3.
        for b in 0..b_sz {
            for h in 0..h_cnt {
                let bh = b * h_cnt + h;
                let ss = src_slots[b];
                let ds = dst_slots[b];
                let mut h_new = vec![0.0f64; dk * dv];
                for j in 0..dv {
                    let mut vhat = 0.0f64;
                    if ss >= 0 {
                        for i in 0..dk {
                            let d = (g[bh * dk + i] as f64).exp2();
                            let h0 = pool_orig[((ss as usize) * h_cnt + h) * dk * dv + i * dv + j] as f64;
                            vhat += (k[bh * dk + i] as f64) * h0 * d;
                        }
                    }
                    let dv_eff = (beta[bh] as f64) * ((v[bh * dv + j] as f64) - vhat);
                    let mut yv = (skip[h] as f64) * (v[bh * dv + j] as f64);
                    for i in 0..dk {
                        let d = (g[bh * dk + i] as f64).exp2();
                        let h0 = if ss >= 0 {
                            pool_orig[((ss as usize) * h_cnt + h) * dk * dv + i * dv + j] as f64
                        } else {
                            0.0
                        };
                        let hn = h0 * d + (k[bh * dk + i] as f64) * dv_eff;
                        h_new[i * dv + j] = hn;
                        yv += (q[bh * dk + i] as f64) * hn;
                    }
                    assert!(
                        ((got_y[bh * dv + j] as f64) - yv).abs() < 1e-4,
                        "StepPool y[{b},{h},{j}] got={} exp={yv}",
                        got_y[bh * dv + j]
                    );
                }
                if ds >= 0 {
                    for idx in 0..dk * dv {
                        let got = got_pool[((ds as usize) * h_cnt + h) * dk * dv + idx] as f64;
                        assert!(
                            (got - h_new[idx]).abs() < 1e-4,
                            "StepPool slot {ds} h={h} idx={idx} got={got} exp={}",
                            h_new[idx]
                        );
                    }
                }
            }
        }
        // Snapshot-safety witnesses on ACTUAL emitted PTX:
        // (a) Parent advances in slot 0 while child forks from slot 0 into slot 1 (`src=[0,0], dst=[0,1]`):
        //     linear decay-free q=k=1, initial H0=1, v=[1,0] -> parent gets 2, child MUST read 1 (NOT 2)!
        // (b) Simultaneous swap (`src=[0,1], dst=[1,0]`): slot 0 and slot 1 swap cleanly from snapshot!
        {
            let snap_k = emit_recurrence_step_pool_ptx(RecurrenceStepSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::F32,
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::RecurrentStepPool,
                    dtype: MmaDType::Tf32,
                    decay: DecayKind::None,
                    delta_rule: false,
                    batch: 2,
                    seq_len: 1,
                    num_heads: 1,
                    key_dim: 1,
                    value_dim: 4,
                    conv_width: 0,
                    has_skip: false,
                    has_state_in: true,
                    has_state_out: true,
                    has_silu: false,
                    has_bias: false,
                    accurate: true,
                    uses_pdl: false,
                    requested_chunk_size: 0,
                    requested_value_block: 0,
                },
                has_active: false,
            })
            .unwrap();
            let fork_res = run_ptx_grid(
                &snap_k.ptx_text,
                [1, 1],
                snap_k.threads_per_block,
                snap_k.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_state_in", ParamVal::Buf(3)),
                    ("p_src_slots", ParamVal::Buf(4)),
                    ("p_dst_slots", ParamVal::Buf(5)),
                    ("p_out", ParamVal::Buf(6)),
                    ("p_state_out", ParamVal::Buf(7)),
                    ("p_batch", ParamVal::U32(2)),
                    ("p_num_slots", ParamVal::U32(2)),
                ],
                vec![
                    f32_bytes(&[1.0, 1.0]),
                    f32_bytes(&[1.0, 1.0]),
                    f32_bytes(&[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
                    f32_bytes(&[1.0, 1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 9.0]),
                    s32_bytes(&[0, 0]),
                    s32_bytes(&[0, 1]),
                    vec![0u8; 2 * 4 * 4],
                    vec![0u8; 2 * 4 * 4],
                ],
            );
            let fork_y = read_f32s(&fork_res.buffers[6]);
            let fork_s = read_f32s(&fork_res.buffers[7]);
            assert_eq!(&fork_y[0..4], &[2.0, 2.0, 2.0, 2.0], "parent advances 1 -> 2");
            assert_eq!(&fork_y[4..8], &[1.0, 1.0, 1.0, 1.0], "child forks snapshot 1 (NOT 2!)");
            assert_eq!(&fork_s[0..4], &[2.0, 2.0, 2.0, 2.0]);
            assert_eq!(&fork_s[4..8], &[1.0, 1.0, 1.0, 1.0]);

            let swap_res = run_ptx_grid(
                &snap_k.ptx_text,
                [1, 1],
                snap_k.threads_per_block,
                snap_k.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_state_in", ParamVal::Buf(3)),
                    ("p_src_slots", ParamVal::Buf(4)),
                    ("p_dst_slots", ParamVal::Buf(5)),
                    ("p_out", ParamVal::Buf(6)),
                    ("p_state_out", ParamVal::Buf(7)),
                    ("p_batch", ParamVal::U32(2)),
                    ("p_num_slots", ParamVal::U32(2)),
                ],
                vec![
                    f32_bytes(&[1.0, 1.0]),
                    f32_bytes(&[1.0, 1.0]),
                    f32_bytes(&[0.0; 8]),
                    f32_bytes(&[3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0, 7.0]),
                    s32_bytes(&[0, 1]),
                    s32_bytes(&[1, 0]),
                    vec![0u8; 2 * 4 * 4],
                    vec![0u8; 2 * 4 * 4],
                ],
            );
            let swap_s = read_f32s(&swap_res.buffers[7]);
            assert_eq!(&swap_s[0..4], &[7.0, 7.0, 7.0, 7.0], "swap slot 0 gets old slot 1");
            assert_eq!(&swap_s[4..8], &[3.0, 3.0, 3.0, 3.0], "swap slot 1 gets old slot 0");
        }
        let _ = &mut pool_in;

        // 2. End-to-end `ChunkBwdDqDh` + `ChunkBwdWyKey` (`vq` held-sum streaming 2 tiles: `Dv = 32, vq = 16`,
        //    `C = 64`, `Dk = 16`, delta rule + a head's decay) on every tensor-core backend (`Sm103a`, `Sm90a`,
        //    `Sm80`) against each value head's exact f64 VJP: `[1, T, H, D]` operands of four value heads over two
        //    key heads, interleaved and each head's values its own, a nonzero entering state, and `T = 100`: a whole
        //    chunk and a tail, then a packed row's chunk table of documents starting at tokens 40 and 90 (each a chunk
        //    of its own, its state entering as zero, the state before it taking none of its gradient) and an entry
        //    past the row's last chunk of no tokens at the row's end (`[T, 0, 0, 0]`), its slice of the dH tape zero;
        //    then those documents forked (`ChunkSlots`): each entering a slot of a table of memories, two given and
        //    two held, each slot's gradient the sum of its documents' and a held slot's its leaver's final's; then each
        //    also adding an entry write to the memory it enters (`ChunkSlots::entries`), its gradient the memory's.
        let (hv_n, hk_n, c_sz, dk_c, dv_c, vq_c) = (4usize, 2usize, 64usize, 16usize, 32usize, 16usize);
        let group = hv_n / hk_n;
        let t_sz = 100usize;
        // Each layout's name, its chunks' first tokens and tokens, whether each starts a document, its table's
        // chunks (none without a table), and a forked call's forks (each chunk's slot entered and held slot left,
        // none unforked) over its table of `given` and `held` memories.
        struct Layout {
            name: &'static str,
            spans: &'static [(usize, usize)],
            resets: &'static [bool],
            table_chunks: usize,
            forks: &'static [(i32, i32)],
            given: usize,
            held: usize,
            entries: bool,
        }
        let packed: &[(usize, usize)] = &[(0, 40), (40, 50), (90, 10)];
        let layouts = [
            Layout { name: "tokens in turn", spans: &[(0, 64), (64, 36)], resets: &[false, false], table_chunks: 0,
                     forks: &[], given: 0, held: 0, entries: false },
            Layout { name: "packed documents", spans: packed, resets: &[false, true, true], table_chunks: 4,
                     forks: &[], given: 0, held: 0, entries: false },
            // The first document enters the second given memory and leaves its final in the first held, which the
            // second and the third enter; the second leaves its final in the second held, which none enters; the
            // first given none enters.
            Layout { name: "forked documents", spans: packed, resets: &[true, true, true], table_chunks: 4,
                     forks: &[(2, 1), (3, 2), (3, 0)], given: 2, held: 2, entries: false },
            Layout { name: "forked documents with entries", spans: packed, resets: &[true, true, true],
                     table_chunks: 4, forks: &[(2, 1), (3, 2), (3, 0)], given: 2, held: 2, entries: true },
        ];
        // Each document's entry write where a layout's documents add one, `[D, Hv, Dk, Dv]` of the row, a document a
        // chunk.
        let entry_writes: Vec<f32> =
            (0..3 * hv_n * dk_c * dv_c).map(|i| (((i * 29 + 11) % 13) as f32 - 6.0) * 0.02).collect();
        // An element's place: the queries' and keys' (a key head's), `W`'s and the key gradients' (a value head's),
        // the values' (a value head's), a decay's and a state's.
        let kx = |t: usize, h: usize, d: usize| (t * hk_n + h) * dk_c + d;
        let wx = |t: usize, h: usize, d: usize| (t * hv_n + h) * dk_c + d;
        let vx = |t: usize, h: usize, v: usize| (t * hv_n + h) * dv_c + v;
        let gx = |t: usize, h: usize| t * hv_n + h;
        let sx = |h: usize, d: usize, v: usize| (h * dk_c + d) * dv_c + v;
        let cq: Vec<f32> = (0..t_sz * hk_n * dk_c).map(|i| rbf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.08)).collect();
        let ck: Vec<f32> = (0..t_sz * hk_n * dk_c).map(|i| rbf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.07)).collect();
        let cw: Vec<f32> = (0..t_sz * hv_n * dk_c).map(|i| rbf16((((i * 13 + 2) % 9) as f32 - 4.0) * 0.05)).collect();
        let cu: Vec<f32> = (0..t_sz * hv_n * dv_c).map(|i| rbf16((((i * 3 + 5) % 11) as f32 - 5.0) * 0.09)).collect();
        let cdo: Vec<f32> = (0..t_sz * hv_n * dv_c).map(|i| rbf16((((i * 11 + 4) % 13) as f32 - 6.0) * 0.08)).collect();
        let h0_init: Vec<f32> = (0..hv_n * dk_c * dv_c).map(|i| (((i * 19 + 5) % 11) as f32 - 5.0) * 0.03).collect();
        let dhf_init: Vec<f32> = (0..hv_n * dk_c * dv_c)
            .map(|i| (((i * 17 + 3) % 13) as f32 - 6.0) * 0.04)
            .collect();
        // A forked call's given memories, `[S', Hv, Dk, Dv]` of the row.
        let given_init: Vec<f32> =
            (0..2 * hv_n * dk_c * dv_c).map(|i| (((i * 23 + 7) % 13) as f32 - 6.0) * 0.03).collect();
        for Layout { name: layout, spans, resets, table_chunks, forks, given, held, entries } in layouts {
            let nc = if table_chunks == 0 { spans.len() } else { table_chunks };
            let forked = !forks.is_empty();
            let documents = if entries { forks.len() } else { 0 };
            let frames = super::heads::SlotFrames::new(nc * hv_n, if entries { dk_c } else { 0 });
            // The forks table, `[1, NC, 2]` words: each chunk's slot entered and held slot left, then none; with
            // entries a third, the document whose entry write the chunk adds (each forked chunk a document's).
            let fork_bytes: Vec<u8> = (0..table_chunks)
                .flat_map(|ch| {
                    let (load, store) = forks.get(ch).copied().unwrap_or((-1, 0));
                    let document = if ch < forks.len() { ch as i32 } else { -1 };
                    [load, store, document].into_iter().take(if entries { 3 } else { 2 })
                })
                .flat_map(i32::to_le_bytes)
                .collect();
            let entry_at = |ch: usize, h: usize| (ch * hv_n + h) * dk_c * dv_c;
            // The table, `[1, NC, 4]` words: each chunk's first token, tokens and the documents starting at its rows
            // (its first row's alone, each document a chunk of its own), then none.
            let entry = |ch: usize| match spans.get(ch) {
                Some(&(first, n)) => [first as i32, n as i32, i32::from(resets[ch]), 0],
                None => [t_sz as i32, 0, 0, 0],
            };
            let table: Vec<i32> = (0..table_chunks).flat_map(entry).collect();
            let table_bytes: Vec<u8> = table.iter().flat_map(|x| x.to_le_bytes()).collect();
            // A launch's parameters, with the table (its buffer `at`) where the layout has one.
            let tabled = |mut params: Vec<(&'static str, ParamVal)>, at: usize| {
                if table_chunks > 0 {
                    params.push(("p_chunks", ParamVal::Buf(at)));
                }
                params
            };
            // A chunk's state's place, each value head's chunks in turn.
            let cx = |h: usize, ch: usize, d: usize, v: usize| ((h * nc + ch) * dk_c + d) * dv_c + v;
            // Each value head's own decay, cumulative from its chunk's first token.
            let mut cg = vec![0.0f32; t_sz * hv_n];
            for &(first, n) in spans {
                for r in 0..n {
                    for h in 0..hv_n {
                        cg[gx(first + r, h)] = -0.02 * ((r + 1) as f32) * ((h + 1) as f32);
                    }
                }
            }
            // A chunk's operand rows at a value head, zero past its tokens; its decay past its last token its last
            // one's.
            let row = |of: &[f32], at: usize, ch: usize, r: usize| if r < spans[ch].1 { of[at] as f64 } else { 0.0 };
            let g = |ch: usize, r: usize, h: usize| cg[gx(spans[ch].0 + r.min(spans[ch].1 - 1), h)] as f64;

            // Exact f64 chunked forward: each chunk's entering state (`ChunkFwdH`'s tape, the first chunk's the
            // entering state, a document's first chunk's zero) and `V_new`.
            let mut h_chunks_f32 = vec![0.0f32; hv_n * nc * dk_c * dv_c];
            let mut v_new_bf16 = vec![0.0f32; t_sz * hv_n * dv_c];
            for h in 0..hv_n {
                let hk = h / group;
                let mut h_cur: Vec<f64> = (0..dk_c * dv_c).map(|i| h0_init[h * dk_c * dv_c + i] as f64).collect();
                let mut stored = vec![vec![0.0f64; dk_c * dv_c]; held];
                for ch in 0..spans.len() {
                    let t0 = spans[ch].0;
                    match forks.get(ch) {
                        // A forked document enters its slot: zero, a given memory or an earlier one's final.
                        Some(&(load, _)) if load >= 0 => {
                            let load = load as usize;
                            h_cur = match load {
                                0 => vec![0.0; dk_c * dv_c],
                                _ if load <= given => given_init[((load - 1) * hv_n + h) * dk_c * dv_c..]
                                    [..dk_c * dv_c]
                                    .iter()
                                    .map(|&x| f64::from(x))
                                    .collect(),
                                _ => stored[load - 1 - given].clone(),
                            };
                            if entries {
                                frames.apply(ch * hv_n + h, &mut h_cur, dv_c, false);
                                let at = entry_at(ch, h);
                                h_cur.iter_mut().zip(&entry_writes[at..]).for_each(|(x, &e)| *x += f64::from(e));
                            }
                        }
                        Some(_) => {}
                        None if resets[ch] => h_cur = vec![0.0; dk_c * dv_c],
                        None => {}
                    }
                    for d in 0..dk_c {
                        for v in 0..dv_c {
                            h_chunks_f32[cx(h, ch, d, v)] = h_cur[d * dv_c + v] as f32;
                        }
                    }
                    let g_end = g(ch, c_sz - 1, h);
                    let mut vnew_c = vec![0.0f64; c_sz * dv_c];
                    for r in 0..spans[ch].1 {
                        for v in 0..dv_c {
                            let wh: f64 = (0..dk_c)
                                .map(|d| (cw[wx(t0 + r, h, d)] as f64) * (h_chunks_f32[cx(h, ch, d, v)] as f64))
                                .sum();
                            let vn = rbf16(((cu[vx(t0 + r, h, v)] as f64) - wh) as f32);
                            v_new_bf16[vx(t0 + r, h, v)] = vn;
                            vnew_c[r * dv_c + v] = vn as f64;
                        }
                    }
                    h_cur = (0..dk_c * dv_c)
                        .map(|at| {
                            let (d, v) = (at / dv_c, at % dv_c);
                            (h_chunks_f32[cx(h, ch, d, v)] as f64) * g_end.exp2()
                                + (0..c_sz)
                                    .map(|r| {
                                        row(&ck, kx(t0 + r, hk, d), ch, r) * (g_end - g(ch, r, h)).exp2()
                                            * vnew_c[r * dv_c + v]
                                    })
                                    .sum::<f64>()
                        })
                        .collect();
                    if let Some(&(_, store)) = forks.get(ch).filter(|&&(_, store)| store > 0) {
                        stored[store as usize - 1] = h_cur.clone();
                    }
                }
            }

            // Exact f64 backward reference, each value head's (the chunked equations with `H_chunks` and `V_new`).
            let mut ref_dh0 = vec![0.0f64; hv_n * dk_c * dv_c];
            // A forked call's slots' gradients, `[S' + H, Hv, Dk, Dv]`: the given memories', then the held ones'.
            let mut ref_dslots = vec![0.0f64; (given + held) * hv_n * dk_c * dv_c];
            // Each document's entry write's gradient, the memory's it entered, `[D, Hv, Dk, Dv]`.
            let mut ref_dentries = vec![0.0f64; documents * hv_n * dk_c * dv_c];
            let slot_at = |slot: usize, h: usize| (slot * hv_n + h) * dk_c * dv_c;
            let mut ref_dhc = vec![0.0f64; hv_n * nc * dk_c * dv_c];
            let mut ref_dv_new = vec![0.0f64; t_sz * hv_n * dv_c];
            let [mut ref_dq, mut ref_dk, mut ref_dw] = [(); 3].map(|()| vec![0.0f64; t_sz * hv_n * dk_c]);
            let mut ref_dg = vec![0.0f64; t_sz * hv_n];
            let ln2 = std::f64::consts::LN_2;
            for h in 0..hv_n {
                let hk = h / group;
                let q = |ch: usize, r: usize, d: usize| row(&cq, kx(spans[ch].0 + r, hk, d), ch, r);
                let k = |ch: usize, r: usize, d: usize| row(&ck, kx(spans[ch].0 + r, hk, d), ch, r);
                let w = |ch: usize, r: usize, d: usize| row(&cw, wx(spans[ch].0 + r, h, d), ch, r);
                let dout = |ch: usize, r: usize, v: usize| row(&cdo, vx(spans[ch].0 + r, h, v), ch, r);
                let vnew = |ch: usize, r: usize, v: usize| row(&v_new_bf16, vx(spans[ch].0 + r, h, v), ch, r);
                let entry = |ch: usize, d: usize, v: usize| h_chunks_f32[cx(h, ch, d, v)] as f64;
                let mut dh_exit: Vec<f64> = (0..dk_c * dv_c).map(|i| dhf_init[h * dk_c * dv_c + i] as f64).collect();
                for ch in (0..spans.len()).rev() {
                    let (t0, n) = spans[ch];
                    if let Some(&(_, store)) = forks.get(ch).filter(|&&(_, store)| store > 0) {
                        // A storing document's final: its gradient the held slot's, every document entering it
                        // walked.
                        let at = slot_at(given + store as usize - 1, h);
                        dh_exit.iter_mut().zip(&ref_dslots[at..at + dk_c * dv_c]).for_each(|(x, s)| *x += s);
                    }
                    ref_dhc[(h * nc + ch) * dk_c * dv_c..][..dk_c * dv_c].copy_from_slice(&dh_exit);
                    let g_end = g(ch, c_sz - 1, h);
                    let decayed = |i: usize, j: usize| (g(ch, i, h) - g(ch, j, h)).exp2();
                    let s_mat: Vec<f64> = (0..c_sz * c_sz)
                        .map(|at| {
                            let (i, j) = (at / c_sz, at % c_sz);
                            let dot: f64 = (0..dk_c).map(|d| q(ch, i, d) * k(ch, j, d)).sum();
                            if j > i { 0.0 } else { dot * decayed(i, j) }
                        })
                        .collect();
                    let mut dv_new_c = vec![0.0f64; c_sz * dv_c];
                    for j in 0..n {
                        for v in 0..dv_c {
                            let within: f64 = (j..c_sz).map(|i| s_mat[i * c_sz + j] * dout(ch, i, v)).sum();
                            let through: f64 = (0..dk_c)
                                .map(|d| k(ch, j, d) * (g_end - g(ch, j, h)).exp2() * dh_exit[d * dv_c + v])
                                .sum();
                            dv_new_c[j * dv_c + v] = within + through;
                            ref_dv_new[vx(t0 + j, h, v)] = within + through;
                        }
                    }
                    let ds_mat: Vec<f64> = (0..c_sz * c_sz)
                        .map(|at| {
                            let (i, j) = (at / c_sz, at % c_sz);
                            let dot: f64 = (0..dv_c).map(|v| dout(ch, i, v) * vnew(ch, j, v)).sum();
                            if j > i { 0.0 } else { dot * decayed(i, j) }
                        })
                        .collect();
                    let mut dk_inter = vec![0.0f64; c_sz * dk_c];
                    let [mut dq_c, mut dk_c_rows] = [(); 2].map(|()| vec![0.0f64; c_sz * dk_c]);
                    for i in 0..n {
                        for d in 0..dk_c {
                            let mut dqi: f64 = (0..dv_c).map(|v| dout(ch, i, v) * entry(ch, d, v)).sum::<f64>()
                                * g(ch, i, h).exp2();
                            let mut dki: f64 = (0..dv_c).map(|v| vnew(ch, i, v) * dh_exit[d * dv_c + v]).sum::<f64>()
                                * (g_end - g(ch, i, h)).exp2();
                            let dwi: f64 = -(0..dv_c).map(|v| dv_new_c[i * dv_c + v] * entry(ch, d, v)).sum::<f64>();
                            dk_inter[i * dk_c + d] = dki;
                            dqi += (0..=i).map(|j| ds_mat[i * c_sz + j] * k(ch, j, d)).sum::<f64>();
                            dki += (i..c_sz).map(|r| ds_mat[r * c_sz + i] * q(ch, r, d)).sum::<f64>();
                            dq_c[i * dk_c + d] = dqi;
                            dk_c_rows[i * dk_c + d] = dki;
                            ref_dq[wx(t0 + i, h, d)] = dqi;
                            ref_dk[wx(t0 + i, h, d)] = dki;
                            ref_dw[wx(t0 + i, h, d)] = dwi;
                        }
                    }
                    let dg_state: f64 = (0..dk_c)
                        .map(|d| {
                            (0..dv_c).map(|v| entry(ch, d, v) * dh_exit[d * dv_c + v]).sum::<f64>() * g_end.exp2()
                                + (0..c_sz).map(|r| k(ch, r, d) * dk_inter[r * dk_c + d]).sum::<f64>()
                        })
                        .sum();
                    for i in 0..n {
                        let terms: f64 = (0..dk_c)
                            .map(|d| q(ch, i, d) * dq_c[i * dk_c + d] - k(ch, i, d) * dk_c_rows[i * dk_c + d])
                            .sum();
                        ref_dg[gx(t0 + i, h)] = ln2 * (terms + if i + 1 == n { dg_state } else { 0.0 });
                    }
                    dh_exit = (0..dk_c * dv_c)
                        .map(|at| {
                            let (d, v) = (at / dv_c, at % dv_c);
                            dh_exit[at] * g_end.exp2()
                                + (0..c_sz)
                                    .map(|r| q(ch, r, d) * g(ch, r, h).exp2() * dout(ch, r, v)
                                        - w(ch, r, d) * dv_new_c[r * dv_c + v])
                                    .sum::<f64>()
                        })
                        .collect();
                    match forks.get(ch) {
                        // A forked document's slot takes the gradient of the state it entered.
                        Some(&(load, _)) if load >= 0 => {
                            if entries {
                                ref_dentries[entry_at(ch, h)..][..dk_c * dv_c].copy_from_slice(&dh_exit);
                                frames.apply(ch * hv_n + h, &mut dh_exit, dv_c, true);
                            }
                            if load > 0 {
                                let at = slot_at(load as usize - 1, h);
                                ref_dslots[at..at + dk_c * dv_c].iter_mut().zip(&dh_exit).for_each(|(s, x)| *s += x);
                            }
                            dh_exit = vec![0.0; dk_c * dv_c];
                        }
                        Some(_) => {}
                        // The chunk's state entered as zero: the state before it takes none of its gradient.
                        None if resets[ch] => dh_exit = vec![0.0; dk_c * dv_c],
                        None => {}
                    }
                }
                for d in 0..dk_c {
                    for v in 0..dv_c {
                        ref_dh0[sx(h, d, v)] = dh_exit[d * dv_c + v];
                    }
                }
            }

            let near = |what: &str, got: &[f32], want: &[f64], bound: f64| {
                assert_eq!(got.len(), want.len(), "{what}");
                for (i, (got, want)) in got.iter().zip(want).enumerate() {
                    assert!(((*got as f64) - want).abs() < bound, "{what}[{i}] got={got} exp={want}");
                }
            };
            for sm in [TargetSm::Sm103a, TargetSm::Sm90a, TargetSm::Sm80] {
                let dqdh_req = RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkBwdDqDh,
                    dtype: MmaDType::Bf16,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    batch: 1,
                    seq_len: t_sz as u32,
                    num_heads: hv_n as u32,
                    key_dim: dk_c as u32,
                    value_dim: dv_c as u32,
                    conv_width: 0,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: true,
                    has_silu: false,
                    has_bias: false,
                    accurate: true,
                    uses_pdl: false,
                    requested_chunk_size: c_sz as u32,
                    requested_value_block: vq_c as u32,
                };
                let k1 = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: hk_n as u32,
                    requested_chunks: table_chunks as u32,
                    reads: false,
                    slots: ChunkSlots { entries: documents as u32, turns: frames.pairs as u32,
                                        ..ChunkSlots::of(given as u32, held as u32) },
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: dqdh_req,
                })
                .unwrap();
                // The entering state's gradient, a forked call's given memories' (each slot's block over 7.0,
                // which its walk zeroes before its documents add to it), and the held ones' after.
                let entering = if forked { given } else { 1 };
                let mut params = tabled(vec![
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_do", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_g", ParamVal::Buf(4)),
                    ("p_dh_final", ParamVal::Buf(5)),
                    ("p_dh_chunks", ParamVal::Buf(6)),
                    ("p_dh0", ParamVal::Buf(7)),
                    ("p_dv_new", ParamVal::Buf(8)),
                    ("p_batch", ParamVal::U32(1)),
                    ("p_seq", ParamVal::U32(t_sz as u32)),
                ], 9);
                let mut buffers = vec![
                    bf16_bytes(&cq),
                    bf16_bytes(&ck),
                    bf16_bytes(&cdo),
                    bf16_bytes(&cw),
                    f32_bytes(&cg),
                    f32_bytes(&dhf_init),
                    f32_bytes(&vec![7.0; hv_n * nc * dk_c * dv_c]),
                    f32_bytes(&vec![7.0; entering * hv_n * dk_c * dv_c]),
                    vec![0u8; t_sz * hv_n * dv_c * 2],
                    table_bytes.clone(),
                ];
                if forked {
                    params.extend([("p_forks", ParamVal::Buf(10)), ("p_dheld", ParamVal::Buf(11))]);
                    buffers.extend([fork_bytes.clone(), f32_bytes(&vec![7.0; held * hv_n * dk_c * dv_c])]);
                }
                if entries {
                    params.push(("p_dentries", ParamVal::Buf(12)));
                    buffers.push(f32_bytes(&vec![7.0; documents * hv_n * dk_c * dv_c]));
                    params.push(("p_turns", ParamVal::Buf(13)));
                    buffers.push(f32_bytes(&frames.data));
                }
                let r1 = run_ptx_grid(
                    &k1.ptx_text,
                    [hv_n as u32, (dv_c / vq_c) as u32],
                    k1.threads_per_block,
                    k1.smem_bytes,
                    &params,
                    buffers,
                );
                if forked {
                    let (given_part, held_part) = ref_dslots.split_at(given * hv_n * dk_c * dv_c);
                    near(&format!("ChunkBwdDqDh ({sm:?}, {layout}) dGiven"), &read_f32s(&r1.buffers[7]), given_part,
                         2e-2);
                    near(&format!("ChunkBwdDqDh ({sm:?}, {layout}) dHeld"), &read_f32s(&r1.buffers[11]), held_part,
                         2e-2);
                    if entries {
                        near(&format!("ChunkBwdDqDh ({sm:?}, {layout}) dEntries"), &read_f32s(&r1.buffers[12]),
                             &ref_dentries, 2e-2);
                    }
                } else {
                    near(&format!("ChunkBwdDqDh ({sm:?}, {layout}) dH0"), &read_f32s(&r1.buffers[7]), &ref_dh0, 2e-2);
                }
                // Each chunk's exiting gradient on the tape, a table's entry past the row's last zero over 7.0.
                near(&format!("ChunkBwdDqDh ({sm:?}, {layout}) dH_c"), &read_f32s(&r1.buffers[6]), &ref_dhc, 2e-2);
                let dv_new = read_bf16s(&r1.buffers[8]);
                near(&format!("ChunkBwdDqDh ({sm:?}, {layout}) dV_new"), &dv_new, &ref_dv_new, 2e-2);

                let k2 = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: hk_n as u32,
                    requested_chunks: table_chunks as u32,
                    reads: false,
                    slots: ChunkSlots::NONE,
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkBwdWyKey,
                        has_state_out: false,
                        ..dqdh_req
                    },
                })
                .unwrap();
                let r2 = run_ptx_grid(
                    &k2.ptx_text,
                    [nc as u32, hv_n as u32],
                    k2.threads_per_block,
                    k2.smem_bytes,
                    &tabled(vec![
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_v_new", ParamVal::Buf(2)),
                        ("p_do", ParamVal::Buf(3)),
                        ("p_h_chunks", ParamVal::Buf(4)),
                        ("p_dh_chunks", ParamVal::Buf(5)),
                        ("p_dv_new", ParamVal::Buf(6)),
                        ("p_g", ParamVal::Buf(7)),
                        ("p_dq", ParamVal::Buf(8)),
                        ("p_dk", ParamVal::Buf(9)),
                        ("p_dw", ParamVal::Buf(10)),
                        ("p_dg", ParamVal::Buf(11)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq", ParamVal::U32(t_sz as u32)),
                    ], 12),
                    vec![
                        bf16_bytes(&cq),
                        bf16_bytes(&ck),
                        bf16_bytes(&v_new_bf16),
                        bf16_bytes(&cdo),
                        f32_bytes(&h_chunks_f32),
                        r1.buffers[6].clone(),
                        r1.buffers[8].clone(),
                        f32_bytes(&cg),
                        vec![0u8; t_sz * hv_n * dk_c * 2],
                        vec![0u8; t_sz * hv_n * dk_c * 2],
                        vec![0u8; t_sz * hv_n * dk_c * 2],
                        vec![0u8; t_sz * hv_n * 4],
                        table_bytes.clone(),
                    ],
                );
                near(&format!("ChunkBwdWyKey ({sm:?}, {layout}) dQ"), &read_bf16s(&r2.buffers[8]), &ref_dq, 2e-2);
                near(&format!("ChunkBwdWyKey ({sm:?}, {layout}) dK"), &read_bf16s(&r2.buffers[9]), &ref_dk, 2e-2);
                near(&format!("ChunkBwdWyKey ({sm:?}, {layout}) dW"), &read_bf16s(&r2.buffers[10]), &ref_dw, 2e-2);
                near(&format!("ChunkBwdWyKey ({sm:?}, {layout}) dG"), &read_f32s(&r2.buffers[11]), &ref_dg, 3e-2);
            }
        }

        // 3. Real producer->consumer coherent training test:
        //    (a) Unpinned `derive_recurrence_plan` on `sm_103a BF16 T=256 Dk=Dv=64` selects
        //        identical `chunk_size = 64` across ALL 5 stages (and explicit `C=128` still works).
        //    (b) Actual forward `emit_recurrence_ptx(InterChunkState)` output tape plugs DIRECTLY
        //        into `ChunkBwdDqDh` + `ChunkBwdWyKey` across 2 chunks (`T=128, C=64, Dk=Dv=64`):
        //        chunk 0 (`K[0,0]=V[0,0]=dO[0,0]=1`) yields `dQ[0,0] = 1.0` (zero double count!)
        //        and chunk 1 propagates non-zero entry state `H_1 = H_out[0]` accurately!
        {
            let f103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let train_base = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkState,
                dtype: MmaDType::Bf16,
                decay: DecayKind::None,
                delta_rule: false,
                batch: 1,
                seq_len: 256,
                num_heads: 1,
                key_dim: 64,
                value_dim: 64,
                conv_width: 0,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                has_silu: false,
                has_bias: false,
                accurate: false,
                uses_pdl: false,
                requested_chunk_size: 0,
                requested_value_block: 0,
            };
            for kind in [
                RecurrenceKernelKind::ChunkIntra,
                RecurrenceKernelKind::ChunkState,
                RecurrenceKernelKind::ChunkOutput,
                RecurrenceKernelKind::ChunkBwdDqDh,
                RecurrenceKernelKind::ChunkBwdWyKey,
            ] {
                let p = derive_recurrence_plan(RecurrencePlanRequest { kind, ..train_base }, f103).unwrap();
                assert_eq!(p.chunk_size, 64, "unpinned {kind:?} must select coherent C=64");
            }
            // Explicit `requested_chunk_size = 128` remains supported for forward inference.
            let p128 = derive_recurrence_plan(
                RecurrencePlanRequest { requested_chunk_size: 128, ..train_base },
                f103,
            )
            .unwrap();
            assert_eq!(p128.chunk_size, 128);

            // Live producer (`InterChunkState` on `Sm80`, 2 chunks `T=128, Dk=Dv=64`, linear no-decay):
            let (nc_e, c_e, d_e) = (2usize, 64usize, 64usize);
            let t_e = nc_e * c_e;
            let mut q_e = vec![0.0f32; t_e * d_e];
            let mut k_e = vec![0.0f32; t_e * d_e];
            let mut v_e = vec![0.0f32; t_e * d_e];
            let mut do_e = vec![0.0f32; t_e * d_e];
            // Chunk 0 token 0 unit impulse + chunk 1 token 64 impulse so both c=0 and c=1 are active!
            q_e[0] = 0.5;
            k_e[0] = 1.0;
            v_e[0] = 1.0;
            do_e[0] = 1.0;
            q_e[c_e * d_e] = 0.25;
            k_e[c_e * d_e] = 0.5;
            v_e[c_e * d_e] = 2.0;
            do_e[c_e * d_e] = 3.0;

            let fwd_k = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: "rec_e2e_fwd_state".into(),
                target_sm: TargetSm::Sm80,
                stage: RecurrenceStage::InterChunkState,
                decay: DecayKind::None,
                delta_rule: false,
                dtype: MmaDType::Bf16,
                chunk_size: c_e as u32,
                key_dim: d_e as u32,
                value_block: d_e as u32,
                stages: 2,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            })
            .unwrap();
            let fwd_res = run_ptx_grid(
                &fwd_k.ptx_text,
                [1, 1],
                fwd_k.threads_per_block,
                fwd_k.smem_bytes,
                &[
                    ("ptr_k", ParamVal::Buf(0)),
                    ("ptr_v", ParamVal::Buf(1)),
                    ("ptr_g", ParamVal::Buf(2)),
                    ("ptr_out", ParamVal::Buf(3)),
                    ("seq_len", ParamVal::U32(t_e as u32)),
                ],
                vec![
                    bf16_bytes(&k_e),
                    bf16_bytes(&v_e),
                    vec![0u8; t_e * 4],
                    vec![0u8; nc_e * d_e * d_e * 4],
                ],
            );
            let h_tape = read_f32s(&fwd_res.buffers[3]);
            // Verify forward producer stored post-update exit states: H_1[0,0]=1.0, H_2[0,0]=2.0.
            assert!((h_tape[0] - 1.0).abs() < 1e-3, "H_1[0,0]={}", h_tape[0]);
            assert!((h_tape[d_e * d_e] - 2.0).abs() < 1e-3, "H_2[0,0]={}", h_tape[d_e * d_e]);

            let bwd_req = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkBwdDqDh,
                dtype: MmaDType::Bf16,
                decay: DecayKind::None,
                delta_rule: false,
                batch: 1,
                seq_len: t_e as u32,
                num_heads: 1,
                key_dim: d_e as u32,
                value_dim: d_e as u32,
                conv_width: 0,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                has_silu: false,
                has_bias: false,
                accurate: true,
                uses_pdl: false,
                requested_chunk_size: 0,
                requested_value_block: 0,
            };
            for bwd_sm in [TargetSm::Sm80, TargetSm::Sm103a] {
                let k_dqdh = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                    target_sm: bwd_sm,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: 0,
                    requested_chunks: 0,
                    reads: false,
                    slots: ChunkSlots::NONE,
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: bwd_req,
                })
                .unwrap();
                let r_dqdh = run_ptx_grid(
                    &k_dqdh.ptx_text,
                    [1, 1],
                    k_dqdh.threads_per_block,
                    k_dqdh.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_do", ParamVal::Buf(2)),
                        ("p_dh_chunks", ParamVal::Buf(3)),
                        ("p_dh0", ParamVal::Buf(4)),
                        ("p_dv_new", ParamVal::Buf(5)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq", ParamVal::U32(t_e as u32)),
                    ],
                    vec![
                        bf16_bytes(&q_e),
                        bf16_bytes(&k_e),
                        bf16_bytes(&do_e),
                        vec![0u8; nc_e * d_e * d_e * 4],
                        vec![0u8; d_e * d_e * 4],
                        vec![0u8; t_e * d_e * 2],
                    ],
                );
                let k_wy = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
                    target_sm: bwd_sm,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: 0,
                    requested_chunks: 0,
                    reads: false,
                    slots: ChunkSlots::NONE,
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: RecurrencePlanRequest { kind: RecurrenceKernelKind::ChunkBwdWyKey, ..bwd_req },
                })
                .unwrap();
                let r_wy = run_ptx_grid(
                    &k_wy.ptx_text,
                    [nc_e as u32, 1],
                    k_wy.threads_per_block,
                    k_wy.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_v_new", ParamVal::Buf(2)),
                        ("p_do", ParamVal::Buf(3)),
                        ("p_h_chunks", ParamVal::Buf(4)),
                        ("p_dh_chunks", ParamVal::Buf(5)),
                        ("p_dq", ParamVal::Buf(6)),
                        ("p_dk", ParamVal::Buf(7)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq", ParamVal::U32(t_e as u32)),
                    ],
                    vec![
                        bf16_bytes(&q_e),
                        bf16_bytes(&k_e),
                        bf16_bytes(&v_e),
                        bf16_bytes(&do_e),
                        // The forward's exit tape as the chunks' entering states the backward reads.
                        entering_states(&fwd_res.buffers[3], nc_e, d_e * d_e * 4),
                        r_dqdh.buffers[3].clone(),
                        vec![0u8; t_e * d_e * 2],
                        vec![0u8; t_e * d_e * 2],
                    ],
                );
                let dq_e = read_bf16s(&r_wy.buffers[6]);
                let dk_e = read_bf16s(&r_wy.buffers[7]);
                // Chunk 0 token 0: H_0 = 0, S[0,0] = Q[0,0]*K[0,0], dS[0,0] = dO[0,0]*V[0,0] = 1 ->
                // dQ[0,0] = dS[0,0]*K[0,0] = 1.0 (NOT 2.0!).
                // dK[0,0] = dS[0,0]*Q[0,0] + V[0,0]*dH_1[0,0] = 0.5 + 1.0*(0.25*3.0) = 1.25.
                // Chunk 1 token 64: entry H_1[0,0]=1.0, dO[64,0]=3.0, V[64,0]=2.0, K[64,0]=0.5 ->
                // dQ[64,0] = dO[64,0]*H_1[0,0] + (dO[64,0]*V[64,0])*K[64,0] = 3.0 + 6.0*0.5 = 6.0.
                // dK[64,0] = (dO[64,0]*V[64,0])*Q[64,0] = 6.0*0.25 = 1.5.
                assert!((dq_e[0] - 1.0).abs() < 1e-2, "e2e ({bwd_sm:?}) c0 dQ[0,0]={} want 1.0", dq_e[0]);
                assert!((dk_e[0] - 1.25).abs() < 1e-2, "e2e ({bwd_sm:?}) c0 dK[0,0]={} want 1.25", dk_e[0]);
                assert!((dq_e[c_e * d_e] - 6.0).abs() < 2e-2, "e2e ({bwd_sm:?}) c1 dQ[64,0]={} want 6.0", dq_e[c_e * d_e]);
                assert!((dk_e[c_e * d_e] - 1.5).abs() < 1e-2, "e2e ({bwd_sm:?}) c1 dK[64,0]={} want 1.5", dk_e[c_e * d_e]);
            }

            // 3b. Weighted producer (`InterChunkState` PerHead decay + delta_rule WY + PerKeyDim 2-chunk)
            //     with terminal cotangent `dH_final` directly cross-checked against actual producer FD:
            //     (i) Linear `PerHead`, C=Dk=Dv=64, K[0,0]=V[0,0]=dH_final[0,0]=1, dO=0, H0=0,
            //         g[0]=0, g[63]=-1 -> producer H_1[0,0]=0.5 AND backward dV_new[0,0]=0.5!
            //     (ii) `delta_rule=true`, no decay, beta[63]=0.5 -> producer H_1[0,0]=1.0 (WY V_new
            //         already absorbs beta_t!) AND backward dV_new[0,0]=1.0!
            //     (iii) `PerKeyDim`, 2 chunks with terminal `dH_final`: actual producer exit state
            //         matches `ChunkBwdDqDh` `dV_new` across both chunks!
            let mut k1 = vec![0.0f32; c_e * d_e];
            let mut v1 = vec![0.0f32; c_e * d_e];
            let mut dhf1 = vec![0.0f32; d_e * d_e];
            k1[0] = 1.0;
            v1[0] = 1.0;
            dhf1[0] = 1.0;
            let mut g_ph = vec![0.0f32; c_e];
            g_ph[c_e - 1] = -1.0;

            let fwd_ph = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: "rec_e2e_fwd_ph".into(),
                target_sm: TargetSm::Sm80,
                stage: RecurrenceStage::InterChunkState,
                decay: DecayKind::PerHead,
                delta_rule: false,
                dtype: MmaDType::Bf16,
                chunk_size: c_e as u32,
                key_dim: d_e as u32,
                value_block: d_e as u32,
                stages: 2,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            })
            .unwrap();
            let run_fwd_ph = |v_buf: &[f32]| -> f32 {
                let res = run_ptx_grid(
                    &fwd_ph.ptx_text,
                    [1, 1],
                    fwd_ph.threads_per_block,
                    fwd_ph.smem_bytes,
                    &[
                        ("ptr_k", ParamVal::Buf(0)),
                        ("ptr_v", ParamVal::Buf(1)),
                        ("ptr_g", ParamVal::Buf(2)),
                        ("ptr_out", ParamVal::Buf(3)),
                        ("seq_len", ParamVal::U32(c_e as u32)),
                    ],
                    vec![
                        bf16_bytes(&k1),
                        bf16_bytes(v_buf),
                        f32_bytes(&g_ph),
                        vec![0u8; d_e * d_e * 4],
                    ],
                );
                read_f32s(&res.buffers[3])[0]
            };
            let h1_ph = run_fwd_ph(&v1);
            let mut v1_p = v1.clone();
            v1_p[0] = 1.5;
            let mut v1_m = v1.clone();
            v1_m[0] = 0.5;
            let fd_dv_ph = run_fwd_ph(&v1_p) - run_fwd_ph(&v1_m);
            let bwd_ph_req = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkBwdDqDh,
                decay: DecayKind::PerHead,
                seq_len: c_e as u32,
                has_state_out: true,
                ..bwd_req
            };
            let k_dqdh_ph = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                target_sm: TargetSm::Sm80,
                io_dtype: ReductionIoDType::Bf16,
                requested_key_heads: 0,
                requested_chunks: 0,
                reads: false,
                slots: ChunkSlots::NONE,
                gated: false,
                readout: ChunkReadout::After,
                token_tape: false,
                score_tape: false,
                wide: false,
                own: false,
                req: bwd_ph_req,
            })
            .unwrap();
            let r_dqdh_ph = run_ptx_grid(
                &k_dqdh_ph.ptx_text,
                [1, 1],
                k_dqdh_ph.threads_per_block,
                k_dqdh_ph.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_do", ParamVal::Buf(2)),
                    ("p_dh_final", ParamVal::Buf(3)),
                    ("p_g", ParamVal::Buf(4)),
                    ("p_dh_chunks", ParamVal::Buf(5)),
                    ("p_dh0", ParamVal::Buf(6)),
                    ("p_dv_new", ParamVal::Buf(7)),
                    ("p_batch", ParamVal::U32(1)),
                    ("p_seq", ParamVal::U32(c_e as u32)),
                ],
                vec![
                    vec![0u8; c_e * d_e * 2],
                    bf16_bytes(&k1),
                    vec![0u8; c_e * d_e * 2],
                    f32_bytes(&dhf1),
                    f32_bytes(&g_ph),
                    vec![0u8; d_e * d_e * 4],
                    vec![0u8; d_e * d_e * 4],
                    vec![0u8; c_e * d_e * 2],
                ],
            );
            let dv_ph = read_bf16s(&r_dqdh_ph.buffers[7])[0];
            assert!((h1_ph - 0.5).abs() < 1e-2, "PerHead producer H_1[0,0]={h1_ph} want 0.5");
            assert!((fd_dv_ph - 0.5).abs() < 1e-2, "PerHead producer FD dH/dV={fd_dv_ph} want 0.5");
            assert!((dv_ph - fd_dv_ph).abs() < 1e-2, "PerHead bwd dV_new[0,0]={dv_ph} != producer FD {fd_dv_ph}");

            let beta_half = vec![0.5f32; c_e];
            let fwd_dr = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: "rec_e2e_fwd_dr".into(),
                target_sm: TargetSm::Sm80,
                stage: RecurrenceStage::InterChunkState,
                decay: DecayKind::None,
                delta_rule: true,
                dtype: MmaDType::Bf16,
                chunk_size: c_e as u32,
                key_dim: d_e as u32,
                value_block: d_e as u32,
                stages: 2,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            })
            .unwrap();
            let r_fwd_dr = run_ptx_grid(
                &fwd_dr.ptx_text,
                [1, 1],
                fwd_dr.threads_per_block,
                fwd_dr.smem_bytes,
                &[
                    ("ptr_k", ParamVal::Buf(0)),
                    ("ptr_v", ParamVal::Buf(1)),
                    ("ptr_g", ParamVal::Buf(2)),
                    ("ptr_out", ParamVal::Buf(3)),
                    ("seq_len", ParamVal::U32(c_e as u32)),
                    ("ptr_beta", ParamVal::Buf(4)),
                ],
                vec![
                    bf16_bytes(&k1),
                    bf16_bytes(&v1),
                    vec![0u8; c_e * 4],
                    vec![0u8; d_e * d_e * 4],
                    f32_bytes(&beta_half),
                ],
            );
            let h1_dr = read_f32s(&r_fwd_dr.buffers[3])[0];
            for bwd_sm in [TargetSm::Sm80, TargetSm::Sm103a] {
                let k_dqdh_dr = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                    target_sm: bwd_sm,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: 0,
                    requested_chunks: 0,
                    reads: false,
                    slots: ChunkSlots::NONE,
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkBwdDqDh,
                        decay: DecayKind::None,
                        delta_rule: true,
                        seq_len: c_e as u32,
                        has_state_out: true,
                        ..bwd_req
                    },
                })
                .unwrap();
                let r_dqdh_dr = run_ptx_grid(
                    &k_dqdh_dr.ptx_text,
                    [1, 1],
                    k_dqdh_dr.threads_per_block,
                    k_dqdh_dr.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_w", ParamVal::Buf(2)),
                        ("p_do", ParamVal::Buf(3)),
                        ("p_dh_final", ParamVal::Buf(4)),
                        ("p_dh_chunks", ParamVal::Buf(5)),
                        ("p_dh0", ParamVal::Buf(6)),
                        ("p_dv_new", ParamVal::Buf(7)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq", ParamVal::U32(c_e as u32)),
                    ],
                    vec![
                        vec![0u8; c_e * d_e * 2],
                        bf16_bytes(&k1),
                        vec![0u8; c_e * d_e * 2],
                        vec![0u8; c_e * d_e * 2],
                        f32_bytes(&dhf1),
                        vec![0u8; d_e * d_e * 4],
                        vec![0u8; d_e * d_e * 4],
                        vec![0u8; c_e * d_e * 2],
                    ],
                );
                let dv_dr = read_bf16s(&r_dqdh_dr.buffers[7])[0];
                assert!((h1_dr - 1.0).abs() < 1e-2, "delta_rule WY ({bwd_sm:?}) producer H_1[0,0]={h1_dr} want 1.0");
                assert!((dv_dr - h1_dr).abs() < 1e-2, "delta_rule WY ({bwd_sm:?}) bwd dV_new[0,0]={dv_dr} != producer {h1_dr}");
            }

            // PerKeyDim 2-chunk producer -> backward with terminal cotangent dH_final:
            // g_c0[0,0]=0, g_c0[63,0]=-1 -> H_1[0,0] = 0.5; g_c1[63,0]=-2 -> H_2[0,0] = 0.125;
            // dH_final[0,0]=1 -> dH_1[0,0]=0.25 -> dV_new[0,0] = 0.25 * exp2(-1) = 0.125!
            let mut g_pkd2 = vec![0.0f32; t_e * d_e];
            g_pkd2[(c_e - 1) * d_e] = -1.0;
            g_pkd2[(t_e - 1) * d_e] = -2.0;
            let mut k2 = vec![0.0f32; t_e * d_e];
            let mut v2 = vec![0.0f32; t_e * d_e];
            k2[0] = 1.0;
            v2[0] = 1.0;
            let fwd_pkd = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: "rec_e2e_fwd_pkd".into(),
                target_sm: TargetSm::Sm80,
                stage: RecurrenceStage::InterChunkState,
                decay: DecayKind::PerKeyDim,
                delta_rule: false,
                dtype: MmaDType::Bf16,
                chunk_size: c_e as u32,
                key_dim: d_e as u32,
                value_block: d_e as u32,
                stages: 2,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            })
            .unwrap();
            let r_fwd_pkd = run_ptx_grid(
                &fwd_pkd.ptx_text,
                [1, 1],
                fwd_pkd.threads_per_block,
                fwd_pkd.smem_bytes,
                &[
                    ("ptr_k", ParamVal::Buf(0)),
                    ("ptr_v", ParamVal::Buf(1)),
                    ("ptr_g", ParamVal::Buf(2)),
                    ("ptr_out", ParamVal::Buf(3)),
                    ("seq_len", ParamVal::U32(t_e as u32)),
                ],
                vec![
                    bf16_bytes(&k2),
                    bf16_bytes(&v2),
                    f32_bytes(&g_pkd2),
                    vec![0u8; nc_e * d_e * d_e * 4],
                ],
            );
            let h_pkd_tape = read_f32s(&r_fwd_pkd.buffers[3]);
            assert!((h_pkd_tape[0] - 0.5).abs() < 1e-2, "PKD H_1[0,0]={}", h_pkd_tape[0]);
            assert!((h_pkd_tape[d_e * d_e] - 0.125).abs() < 1e-2, "PKD H_2[0,0]={}", h_pkd_tape[d_e * d_e]);
            let k_dqdh_pkd = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                target_sm: TargetSm::Sm80,
                io_dtype: ReductionIoDType::Bf16,
                requested_key_heads: 0,
                requested_chunks: 0,
                reads: false,
                slots: ChunkSlots::NONE,
                gated: false,
                readout: ChunkReadout::After,
                token_tape: false,
                score_tape: false,
                wide: false,
                own: false,
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkBwdDqDh,
                    decay: DecayKind::PerKeyDim,
                    has_state_out: true,
                    ..bwd_req
                },
            })
            .unwrap();
            let r_dqdh_pkd = run_ptx_grid(
                &k_dqdh_pkd.ptx_text,
                [1, 1],
                k_dqdh_pkd.threads_per_block,
                k_dqdh_pkd.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_do", ParamVal::Buf(2)),
                    ("p_dh_final", ParamVal::Buf(3)),
                    ("p_g", ParamVal::Buf(4)),
                    ("p_dh_chunks", ParamVal::Buf(5)),
                    ("p_dh0", ParamVal::Buf(6)),
                    ("p_dv_new", ParamVal::Buf(7)),
                    ("p_batch", ParamVal::U32(1)),
                    ("p_seq", ParamVal::U32(t_e as u32)),
                ],
                vec![
                    vec![0u8; t_e * d_e * 2],
                    bf16_bytes(&k2),
                    vec![0u8; t_e * d_e * 2],
                    f32_bytes(&dhf1),
                    f32_bytes(&g_pkd2),
                    vec![0u8; nc_e * d_e * d_e * 4],
                    vec![0u8; d_e * d_e * 4],
                    vec![0u8; t_e * d_e * 2],
                ],
            );
            let dv_pkd = read_bf16s(&r_dqdh_pkd.buffers[7])[0];
            assert!(
                (dv_pkd - h_pkd_tape[d_e * d_e]).abs() < 1e-2,
                "PKD 2-chunk terminal dV_new[0,0]={dv_pkd} != producer H_2[0,0]={}",
                h_pkd_tape[d_e * d_e]
            );
        }

        // 4. Wide-`dk = 256` `ChunkBwdWyKey` (`PerHead` decay, `Sm103a`, tight `max_tmem_columns = 64`):
        //    proves (a) live slice TMEM fits 64 columns even for `dk = 256`, and (b) 2-chunk
        //    `dG_state[0..256]` (non-zero on chunk 1 via exit tape `h_exit[0]`) never overlaps `smem_g`.
        {
            let (nc_w, dk_w, dv_w, c_w) = (2usize, 256usize, 16usize, 64usize);
            let t_w = nc_w * c_w;
            let q_raw: Vec<f32> = (0..t_w * dk_w).map(|i| ((i * 7 + 3) % 13) as f32 * 0.01 - 0.06).collect();
            let k_raw: Vec<f32> = (0..t_w * dk_w).map(|i| ((i * 5 + 1) % 11) as f32 * 0.01 - 0.05).collect();
            let vn_raw: Vec<f32> = (0..t_w * dv_w).map(|i| ((i * 3 + 2) % 9) as f32 * 0.02 - 0.08).collect();
            let do_raw: Vec<f32> = (0..t_w * dv_w).map(|i| ((i * 11 + 5) % 15) as f32 * 0.015 - 0.1).collect();
            let q_w = read_bf16s(&bf16_bytes(&q_raw));
            let k_w = read_bf16s(&bf16_bytes(&k_raw));
            let vn_w = read_bf16s(&bf16_bytes(&vn_raw));
            let do_w = read_bf16s(&bf16_bytes(&do_raw));
            let h_exit_w: Vec<f32> = (0..nc_w * dk_w * dv_w).map(|i| ((i * 13 + 7) % 17) as f32 * 0.01 - 0.08).collect();
            let dhc_w: Vec<f32> = (0..nc_w * dk_w * dv_w).map(|i| ((i * 9 + 4) % 19) as f32 * 0.01 - 0.09).collect();
            let g_w: Vec<f32> = (0..t_w).map(|t| -0.02 * (((t % c_w) + 1) as f32)).collect();
            // Compute exact f64 `ref_dg_w` for chunk 1 (uses entry state `H_1 = h_exit_w[0]`!).
            let ch = 1usize;
            let t0 = ch * c_w;
            let g_end = g_w[t0 + c_w - 1] as f64;
            let mut ref_dg_end = 0.0f64;
            let mut ds_w = vec![0.0f64; c_w * c_w];
            for i in 0..c_w {
                for j in 0..=i {
                    let mut dot = 0.0f64;
                    for v in 0..dv_w {
                        dot += (do_w[(t0 + i) * dv_w + v] as f64) * (vn_w[(t0 + j) * dv_w + v] as f64);
                    }
                    ds_w[i * c_w + j] = dot * ((g_w[t0 + i] as f64) - (g_w[t0 + j] as f64)).exp2();
                }
            }
            let mut ref_dq_w = vec![0.0f64; c_w * dk_w];
            let mut ref_dk_w = vec![0.0f64; c_w * dk_w];
            let mut dk_int_w = vec![0.0f64; c_w * dk_w];
            for i in 0..c_w {
                for d in 0..dk_w {
                    let mut dqi = 0.0f64;
                    let mut dki = 0.0f64;
                    for v in 0..dv_w {
                        dqi += (do_w[(t0 + i) * dv_w + v] as f64) * (h_exit_w[d * dv_w + v] as f64);
                        dki += (vn_w[(t0 + i) * dv_w + v] as f64) * (dhc_w[ch * dk_w * dv_w + d * dv_w + v] as f64);
                    }
                    dqi *= (g_w[t0 + i] as f64).exp2();
                    dki *= (g_end - (g_w[t0 + i] as f64)).exp2();
                    dk_int_w[i * dk_w + d] = dki;
                    for j in 0..=i {
                        dqi += ds_w[i * c_w + j] * (k_w[(t0 + j) * dk_w + d] as f64);
                    }
                    for r in i..c_w {
                        dki += ds_w[r * c_w + i] * (q_w[(t0 + r) * dk_w + d] as f64);
                    }
                    ref_dq_w[i * dk_w + d] = dqi;
                    ref_dk_w[i * dk_w + d] = dki;
                }
            }
            for d in 0..dk_w {
                for v in 0..dv_w {
                    ref_dg_end += (h_exit_w[d * dv_w + v] as f64) * (dhc_w[ch * dk_w * dv_w + d * dv_w + v] as f64) * g_end.exp2();
                }
                for r in 0..c_w {
                    ref_dg_end += (k_w[(t0 + r) * dk_w + d] as f64) * dk_int_w[r * dk_w + d];
                }
            }
            let mut ref_dg_w = vec![0.0f64; c_w];
            for i in 0..c_w {
                let mut s = 0.0f64;
                for d in 0..dk_w {
                    s += (q_w[(t0 + i) * dk_w + d] as f64) * ref_dq_w[i * dk_w + d]
                        - (k_w[(t0 + i) * dk_w + d] as f64) * ref_dk_w[i * dk_w + d];
                }
                if i == c_w - 1 {
                    s += ref_dg_end;
                }
                ref_dg_w[i] = std::f64::consts::LN_2 * s;
            }
            let tight_tmem = NvidiaTargetFacts {
                max_tmem_columns: 64,
                ..NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap()
            };
            let kw = emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(
                ChunkRecurrenceBwdSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: 0,
                    requested_chunks: 0,
                    reads: false,
                    slots: ChunkSlots::NONE,
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkBwdWyKey,
                        dtype: MmaDType::Bf16,
                        decay: DecayKind::PerHead,
                        delta_rule: false,
                        batch: 1,
                        seq_len: t_w as u32,
                        num_heads: 1,
                        key_dim: dk_w as u32,
                        value_dim: dv_w as u32,
                        conv_width: 0,
                        has_skip: false,
                        has_state_in: false,
                        has_state_out: false,
                        has_silu: false,
                        has_bias: false,
                        accurate: true,
                        uses_pdl: false,
                        requested_chunk_size: c_w as u32,
                        requested_value_block: dv_w as u32,
                    },
                },
                tight_tmem,
            )
            .unwrap();
            assert_eq!(kw.tmem_columns, 64, "dk=256 WY-key slices fit 64 TMEM columns");
            let rw = run_ptx_grid(
                &kw.ptx_text,
                [nc_w as u32, 1],
                kw.threads_per_block,
                kw.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v_new", ParamVal::Buf(2)),
                    ("p_do", ParamVal::Buf(3)),
                    ("p_h_chunks", ParamVal::Buf(4)),
                    ("p_dh_chunks", ParamVal::Buf(5)),
                    ("p_g", ParamVal::Buf(6)),
                    ("p_dq", ParamVal::Buf(7)),
                    ("p_dk", ParamVal::Buf(8)),
                    ("p_dg", ParamVal::Buf(9)),
                    ("p_batch", ParamVal::U32(1)),
                    ("p_seq", ParamVal::U32(t_w as u32)),
                ],
                vec![
                    bf16_bytes(&q_w),
                    bf16_bytes(&k_w),
                    bf16_bytes(&vn_w),
                    bf16_bytes(&do_w),
                    entering_states(&f32_bytes(&h_exit_w), nc_w, dk_w * dv_w * 4),
                    f32_bytes(&dhc_w),
                    f32_bytes(&g_w),
                    vec![0u8; t_w * dk_w * 2],
                    vec![0u8; t_w * dk_w * 2],
                    vec![0u8; t_w * 4],
                ],
            );
            let got_dg_w = read_f32s(&rw.buffers[9]);
            for i in 0..c_w {
                assert!(
                    ((got_dg_w[t0 + i] as f64) - ref_dg_w[i]).abs() < 4e-2,
                    "ChunkBwdWyKey dk=256 c1 dG[{i}] got={} exp={}",
                    got_dg_w[t0 + i],
                    ref_dg_w[i]
                );
            }
        }
    }

    #[test]
    fn behavioral_witness_fp4_3d_tma_physical_byte_step_in_upper_half() {
        use crate::codegen::machine::launch::{ParamVal, read_f32s, run_ptx_grid};

        // sm_103a IntraChunkSolve NvFp4 C=128, Dk=512 (256 packed bytes/row), value_block=128,
        // B128 swizzle (128 bytes/atom -> 2 atoms across the row: byte 0 and byte 128, NOT 256!).
        let spec = RecurrenceCodegenSpec {
            symbol: "test_intra_fp4_dk512".into(),
            target_sm: TargetSm::Sm103a,
            stage: RecurrenceStage::IntraChunkSolve,
            decay: DecayKind::None,
            delta_rule: false,
            dtype: MmaDType::NvFp4,
            chunk_size: 128,
            key_dim: 512,
            value_block: 128,
            stages: 2,
            uses_pdl: false,
            swizzle: SwizzleMode::B128,
        };
        let kern = emit_recurrence_ptx(&spec).unwrap();
        assert_eq!(kern.formal_abi.tma_expectations[0].box_dim[0], 128);

        // Place nonzero FP4 value 1.0 (nibble 0x2) ONLY in the second 128-byte atom (byte 128,
        // logical k=256) at rows 3 and 5: strict-lower Gram A[5, 3] = 1.0 -> (I + A)^-1 [5, 3] = -1.0.
        let mut k_packed = vec![0u8; 128 * 256];
        k_packed[3 * 256 + 128] = 0x02;
        k_packed[5 * 256 + 128] = 0x02;
        let res = run_ptx_grid(
            &kern.ptx_text,
            [1, 1],
            kern.threads_per_block,
            kern.smem_bytes,
            &[
                (
                    "tmap_k",
                    ParamVal::Tma3d {
                        buf: 0,
                        batches: 1,
                        rows: 128,
                        cols: 256,
                        box_rows: 128,
                        box_cols: 128,
                        elem_bytes: 1,
                    },
                ),
                ("tmap_v", ParamVal::U32(0)),
                ("ptr_g", ParamVal::Buf(1)),
                ("ptr_out", ParamVal::Buf(2)),
                ("seq_len", ParamVal::U32(128)),
            ],
            vec![k_packed, vec![0u8; 128 * 4], vec![0u8; 128 * 128 * 4]],
        );
        let out = read_f32s(&res.buffers[2]);
        assert!(
            (out[5 * 128 + 3] - (-1.0)).abs() < 1e-4,
            "upper-half FP4 3D TMA Gram term missing: got L[5,3]={}",
            out[5 * 128 + 3]
        );
    }

    #[test]
    fn a_chunked_backward_over_a_tail_is_its_zero_padded_sequences_on_every_family() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, read_bf16s, read_f32s, run_ptx_grid};
        use crate::codegen::reduction::ReductionIoDType;

        // A sequence of 101 tokens, a chunk of 64 and a tail of 37: both backward kernels over it give, on its
        // tokens, the bits they give over the same sequence padded to 128 with zero queries, keys, WY rows and
        // cotangents and its last exponent held on; its last token's decay gradient is the padded run's over
        // that token and the rows past it, which hold its exponent.
        let (dk, dv, c, t, padded) = (64usize, 64usize, 64usize, 101usize, 128usize);
        let value = |i: usize, salt: usize| ((i * 7 + salt * 13) % 9) as f32 / 8.0 - 0.5;
        let rows = |n: usize, width: usize, salt: usize, live: usize| -> Vec<f32> {
            (0..n * width).map(|i| if i / width < live { value(i, salt) } else { 0.0 }).collect()
        };
        // The chunk's cumulative base-2 log decay of a head, its tokens past the sequence's last holding it.
        let exponents = |n: usize| -> Vec<f32> {
            (0..n).map(|i| -(((i.min(t - 1) % c) + 1) as f32) / 64.0).collect()
        };
        let chunks = padded / c;
        let states: Vec<f32> = (0..chunks * dk * dv).map(|i| value(i, 5) / 4.0).collect();
        let final_cotangent: Vec<f32> = (0..dk * dv).map(|i| value(i, 6)).collect();
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let run = |n: usize| {
                let req = RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkBwdDqDh,
                    dtype: MmaDType::Bf16,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    batch: 1,
                    seq_len: n as u32,
                    num_heads: 1,
                    key_dim: dk as u32,
                    value_dim: dv as u32,
                    conv_width: 0,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: true,
                    has_silu: false,
                    has_bias: false,
                    accurate: true,
                    uses_pdl: false,
                    requested_chunk_size: c as u32,
                    requested_value_block: dv as u32,
                };
                let (q, k, w, dout, v_new) = (rows(n, dk, 1, t), rows(n, dk, 2, t), rows(n, dk, 3, t),
                                              rows(n, dv, 4, t), rows(n, dv, 7, t));
                let g = exponents(n);
                let spec = |kind| ChunkRecurrenceBwdSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    requested_key_heads: 0,
                    requested_chunks: 0,
                    reads: false,
                    slots: ChunkSlots::NONE,
                    gated: false,
                    readout: ChunkReadout::After,
                    token_tape: false,
                    score_tape: false,
                    wide: false,
                    own: false,
                    req: RecurrencePlanRequest { kind, has_state_out: kind == RecurrenceKernelKind::ChunkBwdDqDh, ..req },
                };
                let first = emit_recurrence_chunk_bwd_dq_dh_ptx(spec(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
                let carried = run_ptx_grid(
                    &first.ptx_text,
                    [1, 1],
                    first.threads_per_block,
                    first.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_do", ParamVal::Buf(2)),
                        ("p_w", ParamVal::Buf(3)),
                        ("p_g", ParamVal::Buf(4)),
                        ("p_dh_final", ParamVal::Buf(5)),
                        ("p_dh_chunks", ParamVal::Buf(6)),
                        ("p_dh0", ParamVal::Buf(7)),
                        ("p_dv_new", ParamVal::Buf(8)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq", ParamVal::U32(n as u32)),
                    ],
                    vec![
                        bf16_bytes(&q),
                        bf16_bytes(&k),
                        bf16_bytes(&dout),
                        bf16_bytes(&w),
                        f32_bytes(&g),
                        f32_bytes(&final_cotangent),
                        vec![0u8; chunks * dk * dv * 4],
                        vec![0u8; dk * dv * 4],
                        vec![0u8; n * dv * 2],
                    ],
                );
                let second = emit_recurrence_chunk_bwd_wy_key_ptx(spec(RecurrenceKernelKind::ChunkBwdWyKey)).unwrap();
                let pulled = run_ptx_grid(
                    &second.ptx_text,
                    [chunks as u32, 1],
                    second.threads_per_block,
                    second.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_v_new", ParamVal::Buf(2)),
                        ("p_do", ParamVal::Buf(3)),
                        ("p_h_chunks", ParamVal::Buf(4)),
                        ("p_dh_chunks", ParamVal::Buf(5)),
                        ("p_dv_new", ParamVal::Buf(6)),
                        ("p_g", ParamVal::Buf(7)),
                        ("p_dq", ParamVal::Buf(8)),
                        ("p_dk", ParamVal::Buf(9)),
                        ("p_dw", ParamVal::Buf(10)),
                        ("p_dg", ParamVal::Buf(11)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq", ParamVal::U32(n as u32)),
                    ],
                    vec![
                        bf16_bytes(&q),
                        bf16_bytes(&k),
                        bf16_bytes(&v_new),
                        bf16_bytes(&dout),
                        f32_bytes(&states),
                        carried.buffers[6].clone(),
                        carried.buffers[8].clone(),
                        f32_bytes(&g),
                        vec![0u8; n * dk * 2],
                        vec![0u8; n * dk * 2],
                        vec![0u8; n * dk * 2],
                        vec![0u8; n * 4],
                    ],
                );
                (carried, pulled)
            };
            let ((tail_carry, tail_pull), (pad_carry, pad_pull)) = (run(t), run(padded));
            for (label, buffer) in [("dH_chunks", 6usize), ("dH_0", 7)] {
                assert_eq!(read_f32s(&tail_carry.buffers[buffer]), read_f32s(&pad_carry.buffers[buffer]),
                           "{sm:?} {label}");
            }
            assert_eq!(read_bf16s(&tail_carry.buffers[8]), read_bf16s(&pad_carry.buffers[8])[..t * dv], "{sm:?} dV_new");
            for (label, buffer) in [("dQ", 8usize), ("dK", 9), ("dW", 10)] {
                assert_eq!(read_bf16s(&tail_pull.buffers[buffer]), read_bf16s(&pad_pull.buffers[buffer])[..t * dk],
                           "{sm:?} {label}");
            }
            let (tail_dg, pad_dg) = (read_f32s(&tail_pull.buffers[11]), read_f32s(&pad_pull.buffers[11]));
            assert_eq!(tail_dg[..t - 1], pad_dg[..t - 1], "{sm:?} dG");
            let held: f64 = pad_dg[t - 1..].iter().map(|&x| f64::from(x)).sum();
            assert!((f64::from(tail_dg[t - 1]) - held).abs() <= 1e-4 * held.abs().max(1.0),
                    "{sm:?} dG of the last token {} against the padded rows' {held}", tail_dg[t - 1]);
        }
    }

    #[test]
    fn chunk_state_holds_key_rows_past_one_product_on_every_family() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_f32s, run_ptx_grid};

        // A chunk's state of 128 key rows: two m64 products on Hopper, a consumer warpgroup's each, and
        // eight m16 warps under `mma.sync`, where one m64 product refused them. Over two chunks of 64
        // tokens each chunk's stored state is `H_{c+1} = H_c + K_c^T V_c`, exact: every operand a
        // multiple of 1/8 that bf16 holds and every partial sum float32's.
        let (c, dk, dv, chunks) = (64usize, 128usize, 64usize, 2usize);
        let t = c * chunks;
        let k: Vec<f32> = (0..t * dk).map(|i| ((i / dk * 31 + i % dk * 17) % 9) as f32 / 8.0 - 0.5).collect();
        let v: Vec<f32> = (0..t * dv).map(|i| ((i / dv * 13 + i % dv * 7) % 7) as f32 / 4.0 - 0.75).collect();
        let mut want = vec![0.0f64; chunks * dk * dv];
        for ch in 0..chunks {
            for d in 0..dk {
                for e in 0..dv {
                    want[(ch * dk + d) * dv + e] =
                        (0..(ch + 1) * c).map(|s| f64::from(k[s * dk + d]) * f64::from(v[s * dv + e])).sum();
                }
            }
        }
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm120a] {
            let tma = !matches!(sm, TargetSm::Sm80);
            let kern = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: format!("rec_state_dk128_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                stage: RecurrenceStage::InterChunkState,
                decay: DecayKind::None,
                delta_rule: false,
                dtype: MmaDType::Bf16,
                chunk_size: c as u32,
                key_dim: dk as u32,
                value_block: dv as u32,
                stages: 2,
                uses_pdl: false,
                swizzle: if tma { SwizzleMode::B128 } else { SwizzleMode::None },
            })
            .unwrap_or_else(|err| panic!("{sm:?}: a chunk's state of 128 key rows must emit: {err:?}"));
            let map = |buf: usize, cols: usize| ParamVal::Tma3d {
                buf,
                batches: 1,
                rows: t as u32,
                cols: cols as u32,
                box_rows: c as u32,
                box_cols: 64,
                elem_bytes: 2,
            };
            let (keys, values) = if tma {
                (("tmap_k", map(0, dk)), ("tmap_v", map(1, dv)))
            } else {
                (("ptr_k", ParamVal::Buf(0)), ("ptr_v", ParamVal::Buf(1)))
            };
            let res = run_ptx_grid(
                &kern.ptx_text,
                [1, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    keys,
                    values,
                    ("ptr_g", ParamVal::Buf(2)),
                    ("ptr_out", ParamVal::Buf(3)),
                    ("seq_len", ParamVal::U32(t as u32)),
                ],
                vec![bf16_bytes(&k), bf16_bytes(&v), vec![0u8; t * dk * 4], vec![0u8; chunks * dk * dv * 4]],
            );
            let got = read_f32s(&res.buffers[3]);
            for (index, (&held, &exact)) in got.iter().zip(&want).enumerate() {
                assert_eq!(f64::from(held), exact, "{sm:?}: H[{index}] (chunk {}, key {}, value {})",
                           index / (dk * dv), index / dv % dk, index % dv);
            }
        }
    }

    #[test]
    fn a_chunked_forward_over_a_tail_is_its_zero_padded_sequence_on_every_family() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, read_f32s, run_ptx_grid};

        // A sequence of 101 tokens, a chunk of 64 and a tail of 37: each forward phase over its tokens gives the
        // bits it gives over the same sequence padded to 128 with zero keys and values, its exponents and write
        // gates `[NC, C]` the caller's either way (the last exponent held on, no write past the last token) and
        // the chunk output's states one of `Dk` rows a chunk.
        let (dk, dv, t, padded) = (64usize, 64usize, 101usize, 128usize);
        let value = |i: usize, salt: usize| ((i * 7 + salt * 13) % 9) as f32 / 8.0 - 0.5;
        let rows = |n: usize, width: usize, salt: usize| -> Vec<f32> {
            (0..n * width).map(|i| if i / width < t { value(i, salt) } else { 0.0 }).collect()
        };
        let gates: Vec<f32> = (0..padded).map(|i| if i < t { value(i, 3) + 0.5 } else { 0.0 }).collect();
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let tma = !matches!(sm, TargetSm::Sm80);
            use RecurrenceStage::{ChunkOutput, InterChunkState, IntraChunkSolve};
            let wide = (sm == TargetSm::Sm103a).then_some((IntraChunkSolve, 128));
            for (stage, c) in [(IntraChunkSolve, 64), (InterChunkState, 64), (ChunkOutput, 64)].into_iter().chain(wide) {
                let chunks = padded / c;
                let exponents: Vec<f32> = (0..padded).map(|i| -(((i.min(t - 1) % c) + 1) as f32) / 64.0).collect();
                let states: Vec<f32> = (0..chunks * dk * dv).map(|i| value(i, 4) / 4.0).collect();
                let keys: Vec<f32> = rows(padded, dk, 1).into_iter().map(|x| x * 0.25).collect();
                let kern = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                    symbol: format!("rec_tail_{stage:?}_{}", sm.ptx_arch_name().unwrap()),
                    target_sm: sm,
                    stage,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    dtype: MmaDType::Bf16,
                    chunk_size: c as u32,
                    key_dim: dk as u32,
                    value_block: dv as u32,
                    stages: 2,
                    uses_pdl: false,
                    swizzle: if tma { SwizzleMode::B128 } else { SwizzleMode::None },
                })
                .unwrap_or_else(|err| panic!("{sm:?} {stage:?}: a chunked phase over a tail must emit: {err:?}"));
                let states_read = matches!(stage, RecurrenceStage::ChunkOutput);
                let (out_rows, out_cols) = match stage {
                    RecurrenceStage::IntraChunkSolve => (c, c),
                    RecurrenceStage::InterChunkState => (dk, dv),
                    RecurrenceStage::ChunkOutput => (c, dv),
                };
                let run = |n: usize| {
                    let (values, value_rows, value_box) = if states_read {
                        (states.clone(), chunks * dk, dk)
                    } else {
                        (rows(n, dv, 2), n, c)
                    };
                    let map = |buf: usize, height: usize, box_rows: usize| ParamVal::Tma3d {
                        buf,
                        batches: 1,
                        rows: height as u32,
                        cols: 64,
                        box_rows: box_rows as u32,
                        box_cols: 64,
                        elem_bytes: 2,
                    };
                    let (keys_param, values_param) = if tma {
                        (("tmap_k", map(0, n, c)), ("tmap_v", map(1, value_rows, value_box)))
                    } else {
                        (("ptr_k", ParamVal::Buf(0)), ("ptr_v", ParamVal::Buf(1)))
                    };
                    let grid_x = if matches!(stage, RecurrenceStage::InterChunkState) { 1 } else { n.div_ceil(2 * c) };
                    let res = run_ptx_grid(
                        &kern.ptx_text,
                        [grid_x as u32, 1],
                        kern.threads_per_block,
                        kern.smem_bytes,
                        &[
                            keys_param,
                            values_param,
                            ("ptr_g", ParamVal::Buf(2)),
                            ("ptr_out", ParamVal::Buf(3)),
                            ("seq_len", ParamVal::U32(n as u32)),
                            ("ptr_beta", ParamVal::Buf(4)),
                        ],
                        vec![
                            bf16_bytes(&keys[..n * dk]),
                            bf16_bytes(&values),
                            f32_bytes(&exponents),
                            vec![0u8; chunks * out_rows * out_cols * 4],
                            f32_bytes(&gates),
                        ],
                    );
                    read_f32s(&res.buffers[3])
                };
                let (tail, whole) = (run(t), run(padded));
                let first = tail.iter().zip(&whole).position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(first, None, "{sm:?} {stage:?}: the first output whose bits differ");
                if stage == IntraChunkSolve {
                    // Check (I + A) T = I directly, including the unit diagonal of the padded rows.
                    for (chunk, inverse) in tail.chunks_exact(c * c).enumerate() {
                        let key = |r: usize| &keys[(chunk * c + r) * dk..][..dk];
                        for i in 0..c {
                            let row = chunk * c + i;
                            let gram: Vec<f64> = (0..i).map(|k| {
                                let dot = key(i).iter().zip(key(k)).map(|(&a, &b)| f64::from(a * b)).sum::<f64>();
                                let decay = f64::from(exponents[row] - exponents[chunk * c + k]).exp2();
                                dot * f64::from(gates[row]) * decay
                            }).collect();
                            for j in 0..c {
                                let product = gram.iter().enumerate().fold(f64::from(inverse[i * c + j]),
                                    |sum, (k, a)| sum + a * f64::from(inverse[k * c + j]));
                                let want = if i == j { 1.0 } else { 0.0 };
                                assert!((product - want).abs() < 1e-5, "{sm:?} C={c} [{chunk},{i},{j}] {product}");
                            }
                        }
                    }
                }
            }
        }
    }

    fn assert_planned_matches_emitted(
        label: &str,
        planned: &PlannedRecurrenceKernel,
        emitted: &GeneratedKernel,
    ) {
        assert_eq!(planned.isa_plan, emitted.plan, "{label} isa_plan mismatch");
        assert_eq!(
            planned.threads_per_block, emitted.threads_per_block,
            "{label} threads_per_block mismatch"
        );
        assert_eq!(
            planned.tmem_columns, emitted.tmem_columns,
            "{label} tmem_columns mismatch"
        );
        let mut norm_emitted_abi = emitted.formal_abi.clone();
        norm_emitted_abi.ptx_blake3 = [0u8; 32];
        norm_emitted_abi.starts = Default::default();
        assert_eq!(
            planned.formal_abi, norm_emitted_abi,
            "{label} formal_abi mismatch between emission-free plan and emitted kernel"
        );
    }

    #[test]
    fn planned_recurrence_matches_emitted_abi_and_ptx_version_across_all_emitters() {
        use crate::codegen::recurrence::step::{ConvChannelOrder, RecurrenceStagedStepSpec};
        use crate::codegen::reduction::ReductionIoDType;

        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();

        for stage in [
            RecurrenceStage::IntraChunkSolve,
            RecurrenceStage::InterChunkState,
            RecurrenceStage::ChunkOutput,
        ] {
            let spec = RecurrenceCodegenSpec {
                symbol: format!("rec_{stage:?}"),
                target_sm: sm,
                stage,
                decay: DecayKind::PerHead,
                delta_rule: true,
                dtype: MmaDType::Bf16,
                chunk_size: 64,
                key_dim: 64,
                value_block: 64,
                stages: 2,
                uses_pdl: false,
                swizzle: SwizzleMode::B128,
            };
            let planned = plan_recurrence_with_facts(&spec, facts).unwrap();
            let emitted = emit_recurrence_ptx_with_facts(&spec, facts).unwrap();
            assert_planned_matches_emitted(&format!("chunked_{stage:?}"), &planned, &emitted);
        }

        let base_step_req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStep,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerHead,
            delta_rule: true,
            batch: 4,
            seq_len: 1,
            num_heads: 4,
            key_dim: 64,
            value_dim: 64,
            conv_width: 0,
            has_skip: true,
            has_state_in: true,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: false,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        for has_active in [false, true] {
            let spec = RecurrenceStepSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: base_step_req,
                has_active,
            };
            let planned = plan_recurrence_step_with_facts(spec, facts).unwrap();
            let emitted = emit_recurrence_step_ptx_with_facts(spec, facts).unwrap();
            assert_planned_matches_emitted(
                &format!("step_act_{has_active}"),
                &planned,
                &emitted,
            );
        }

        let pool_spec = RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentStepPool,
                ..base_step_req
            },
            has_active: false,
        };
        assert_planned_matches_emitted(
            "step_pool",
            &plan_recurrence_step_pool_with_facts(pool_spec, facts).unwrap(),
            &emit_recurrence_step_pool_ptx_with_facts(pool_spec, facts).unwrap(),
        );

        let staged_spec = RecurrenceStagedStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            state_dtype: ReductionIoDType::F32,
            hist_dtype: ReductionIoDType::Bf16,
            taps_dtype: ReductionIoDType::F32,
            cbias_dtype: ReductionIoDType::F32,
            out_weight_dtype: ReductionIoDType::F32,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentStepStaged,
                seq_len: 4,
                conv_width: 4,
                has_bias: true,
                ..base_step_req
            },
            key_heads: 2,
            conv_order: ConvChannelOrder::Qkv,
            has_active: true,
            qk_l2norm: true,
            q_scale_bits: 0.5f32.to_bits(),
            has_gated_rmsnorm: true,
            gate_first: false,
            norm_eps_bits: 1e-6f32.to_bits(),
            norm_round_in: false,
            stochastic_bf16_state: false,
            last_only: false,
            has_output: true,
            out_dtype: ReductionIoDType::Bf16,
            has_write_gate: false,
            readout: crate::codegen::recurrence::step::StagedReadout::After,
            has_own: false,
            gate_activation: crate::codegen::rows::plan::GateActivation::Silu,
            norm_rounded: false,
            gates: crate::codegen::recurrence::gates::StepGates::Given,
        };
        assert_planned_matches_emitted(
            "step_staged",
            &plan_recurrence_step_staged_with_facts(staged_spec, facts).unwrap(),
            &crate::codegen::recurrence::step::emit_recurrence_step_staged_ptx_with_facts(
                staged_spec,
                facts,
            )
            .unwrap(),
        );

        let bwd_spec = RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentBackward,
                seq_len: 16,
                ..base_step_req
            },
            has_active: false,
        };
        assert_planned_matches_emitted(
            "rec_bwd",
            &plan_recurrence_bwd_with_facts(bwd_spec, facts).unwrap(),
            &emit_recurrence_bwd_ptx_with_facts(bwd_spec, facts).unwrap(),
        );

        for kind in [
            RecurrenceKernelKind::ChunkBwdDqDh,
            RecurrenceKernelKind::ChunkBwdWyKey,
        ] {
            let spec = ChunkRecurrenceBwdSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                requested_key_heads: 0,
                requested_chunks: 0,
                reads: false,
                slots: ChunkSlots::NONE,
                gated: false,
                readout: ChunkReadout::After,
                token_tape: false,
                score_tape: false,
                wide: false,
                own: false,
                req: RecurrencePlanRequest {
                    kind,
                    seq_len: 128,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: matches!(kind, RecurrenceKernelKind::ChunkBwdDqDh),
                    ..base_step_req
                },
            };
            let (planned, emitted) = match kind {
                RecurrenceKernelKind::ChunkBwdDqDh => (
                    plan_recurrence_chunk_bwd_dq_dh_with_facts(spec, facts).unwrap(),
                    emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(spec, facts).unwrap(),
                ),
                _ => (
                    plan_recurrence_chunk_bwd_wy_key_with_facts(spec, facts).unwrap(),
                    emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(spec, facts).unwrap(),
                ),
            };
            assert_planned_matches_emitted(&format!("{kind:?}"), &planned, &emitted);
        }

        for kind in [
            RecurrenceKernelKind::DepthwiseConv1dFwd,
            RecurrenceKernelKind::DepthwiseConv1dBwd,
        ] {
            let spec = DepthwiseConv1dSpec::whole(
                sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
                    kind,
                    dtype: MmaDType::Bf16,
                    decay: DecayKind::None,
                    delta_rule: false,
                    batch: 2,
                    seq_len: 32,
                    num_heads: 1,
                    key_dim: 1,
                    value_dim: 64,
                    conv_width: 4,
                    has_skip: false,
                    has_state_in: true,
                    has_state_out: true,
                    has_silu: true,
                    has_bias: true,
                    accurate: false,
                    uses_pdl: false,
                    requested_chunk_size: 0,
                    requested_value_block: 0,
                },
            );
            let (planned, emitted) = match kind {
                RecurrenceKernelKind::DepthwiseConv1dFwd => (
                    plan_depthwise_conv1d_fwd_with_facts(spec.clone(), facts).unwrap(),
                    emit_depthwise_conv1d_fwd_ptx_with_facts(spec, facts).unwrap(),
                ),
                _ => (
                    plan_depthwise_conv1d_bwd_with_facts(spec.clone(), facts).unwrap(),
                    emit_depthwise_conv1d_bwd_ptx_with_facts(spec, facts).unwrap(),
                ),
            };
            assert_planned_matches_emitted(&format!("{kind:?}"), &planned, &emitted);
        }
    }

    #[test]
    fn recurrence_with_facts_rejects_mismatched_target_sm_and_preserves_narrowed_smem() {
        use crate::codegen::reduction::ReductionIoDType;

        let sm80_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let sm103_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        let chunked_spec = RecurrenceCodegenSpec {
            symbol: "rec_mismatch".into(),
            target_sm: TargetSm::Sm80,
            stage: RecurrenceStage::InterChunkState,
            decay: DecayKind::PerHead,
            delta_rule: true,
            dtype: MmaDType::Bf16,
            chunk_size: 64,
            key_dim: 64,
            value_block: 64,
            stages: 2,
            uses_pdl: false,
            swizzle: SwizzleMode::B128,
        };
        assert!(plan_recurrence_with_facts(&chunked_spec, sm103_facts).is_err());
        assert!(emit_recurrence_ptx_with_facts(&chunked_spec, sm103_facts).is_err());

        let ok_chunked = plan_recurrence_with_facts(&chunked_spec, sm80_facts).unwrap();
        let mut tight_sm80 = sm80_facts;
        tight_sm80.max_smem_bytes = ok_chunked.formal_abi.smem_bytes.saturating_sub(16);
        assert!(plan_recurrence_with_facts(&chunked_spec, tight_sm80).is_err());
        assert!(emit_recurrence_ptx_with_facts(&chunked_spec, tight_sm80).is_err());

        let step_spec = RecurrenceStepSpec {
            target_sm: TargetSm::Sm80,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentStep,
                dtype: MmaDType::Bf16,
                decay: DecayKind::PerHead,
                delta_rule: true,
                batch: 2,
                seq_len: 1,
                num_heads: 4,
                key_dim: 64,
                value_dim: 64,
                conv_width: 0,
                has_skip: false,
                has_state_in: true,
                has_state_out: true,
                has_silu: false,
                has_bias: false,
                accurate: false,
                uses_pdl: false,
                requested_chunk_size: 0,
                requested_value_block: 0,
            },
            has_active: false,
        };
        assert!(plan_recurrence_step_with_facts(step_spec, sm103_facts).is_err());
        let ok_step = plan_recurrence_step_with_facts(step_spec, sm80_facts).unwrap();
        let mut tight_step_sm80 = sm80_facts;
        tight_step_sm80.max_smem_bytes = ok_step.formal_abi.smem_bytes.saturating_sub(16);
        assert!(plan_recurrence_step_with_facts(step_spec, tight_step_sm80).is_err());
        assert!(emit_recurrence_step_ptx_with_facts(step_spec, tight_step_sm80).is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::codegen::legalize::{
        kani_any_nvidia_target_and_facts, legalize_nvidia_request_with_facts,
    };

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_recurrence_spec_to_isa_request_and_legalizer_no_panic_or_overflow() {
        let (target_sm, dtype, swizzle, facts) = kani_any_nvidia_target_and_facts();
        let stage = match kani::any::<u8>() % 3 {
            0 => RecurrenceStage::IntraChunkSolve,
            1 => RecurrenceStage::InterChunkState,
            _ => RecurrenceStage::ChunkOutput,
        };
        let decay = match kani::any::<u8>() % 3 {
            0 => DecayKind::None,
            1 => DecayKind::PerHead,
            _ => DecayKind::PerKeyDim,
        };
        let spec = RecurrenceCodegenSpec {
            symbol: String::new(),
            target_sm,
            stage,
            decay,
            delta_rule: kani::any(),
            dtype,
            chunk_size: kani::any(),
            key_dim: kani::any(),
            value_block: kani::any(),
            stages: kani::any(),
            uses_pdl: kani::any(),
            swizzle,
        };
        let legalized = spec
            .to_isa_request()
            .and_then(|(req, smem, tmem, threads, _)| {
                legalize_nvidia_request_with_facts(req, facts)
                    .map(|plan| (plan, smem, tmem, threads))
            });
        if let Ok((plan, smem, tmem, threads)) = legalized {
            assert!(smem <= plan.max_smem_bytes);
            assert!(tmem <= plan.max_tmem_columns);
            assert!(threads.is_multiple_of(32) && threads <= facts.max_threads_per_block);
            if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                && !uses_direct_pkd_intra_gram(&spec)
            {
                assert!(tmem >= 32 && tmem.is_power_of_two());
            } else {
                assert_eq!(tmem, 0);
                if matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma)
                    && matches!(stage, RecurrenceStage::InterChunkState)
                {
                    assert!(spec.value_block <= 128);
                }
            }
        } else if target_sm == TargetSm::Sm100a
            && stage == RecurrenceStage::InterChunkState
            && dtype == MmaDType::Bf16
            && spec.chunk_size == 64
            && spec.key_dim == 64
            && spec.value_block == 64
            && spec.stages == 2
            && spec.uses_pdl
            && swizzle == SwizzleMode::B128
        {
            panic!("valid Blackwell BF16 InterChunkState recurrence spec must legalize (non-vacuity witness)");
        }
    }
}
