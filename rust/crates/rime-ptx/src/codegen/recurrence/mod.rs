//! All-NVIDIA direct PTX recurrence code generators (`rime-ptx::codegen::recurrence`), pure safe Rust
//! (`#![forbid(unsafe_code)]`): the chunked launches of the delta and linear rules (`chunk_fwd`, `chunk_bwd`: the WY
//! form and its backward, the state walk and its adjoint, the output and the WY-key backward), the recurrent step
//! and its backward (`step`), the depthwise convolution (`conv1d`) and the channel walk (`walk`), each planned
//! (`plan`) and legalized per NVIDIA family with derived SMEM, TMEM and thread budgets.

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
pub use chunk_fwd::CHUNK_DIM_QUANTUM;
pub use heads::{CHUNK as RECURRENCE_CHUNK, TABLE_WORDS as CHUNK_TABLE_WORDS};
pub use conv1d::{
    ConvLayout, ConvPiece, DepthwiseConv1dSpec, derive_conv1d_layout,
    emit_depthwise_conv1d_bwd_ptx, emit_depthwise_conv1d_bwd_ptx_with_facts,
    emit_depthwise_conv1d_fwd_ptx, emit_depthwise_conv1d_fwd_ptx_with_facts,
    plan_depthwise_conv1d_bwd_with_facts, plan_depthwise_conv1d_fwd_with_facts,
};
pub use plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, ChunkBwdSmemLayout, ChunkedRecurrenceConfig,
    ChunkedRecurrenceResources, ChunkedSmemLayout, StepSmemLayout,
    RecurrenceKernelKind, RecurrenceLaunchPlan, RecurrencePlanError, RecurrencePlanRequest,
    chunk_values_tile, derive_chunk_bwd_smem_layout, derive_chunked_recurrence_resources,
    derive_chunked_smem_layout, derive_step_smem_layout,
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

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole,
    FormalScratchSpec, FormalTmaExpectation, GridDimRule, ScalarParamRule,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl,
    PtxType,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::legalize::{
    IsaRequest, LegalizedIsaPlan, NvidiaIsaFamily, NvidiaTargetFacts, legalize_nvidia_request_with_facts,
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

/// Maps `BlackwellTcgen05Tmem` chunked launches onto `BlackwellConsumerMmaTma` (`mma.sync` with TMA)
/// so 64-row chunk products accumulate directly in warp registers without TMEM round-trips.
pub(super) fn chunk_facts(facts: NvidiaTargetFacts) -> Result<NvidiaTargetFacts, RecurrencePlanError> {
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
    blocks: u64, (dk, bv, min_stacked_bv): (u32, u32, u32),
) -> Option<StateGrid> {
    // Derive exact SM residency across threads, SMEM (with reserved CTA bytes), block slots,
    // TMEM columns, and estimated per-CTA register file footprint (`dk * bv / threads` state
    // accumulators + key/address scalars, rounded to hardware 8-register warp granularity).
    let est_regs = (dk.saturating_mul(bv) / threads.max(1))
        .saturating_add(dk / 2)
        .saturating_add(48)
        .min(facts.thread_registers);
    let alloc_regs = crate::codegen::rows::quantize::row_alloc_regs_per_thread(est_regs).max(8);
    let mut resident = crate::codegen::rows::primitives::row_target_min_cta_per_sm(
        threads, smem, alloc_regs, 0, facts,
    );
    if let Some(tiles) = facts.max_tmem_columns.checked_div(tmem) {
        resident = resident.min(tiles);
    }
    let sms = u64::from(facts.multiprocessors);
    let slots = std::num::NonZeroU64::new(sms * u64::from(resident))?;
    let waves = blocks.div_ceil(slots.get());
    // Measured B300/B200/H100 chunked-state calibration: per-CTA state MMA scales with `bv`
    // beside L2-cached key/TMA/barrier overhead (`dk / 3`), and co-resident CTAs overlap memory/
    // barrier latency (`(2 + c)/3` per wave), while stacking narrower than `min_stacked_bv`
    // (32 on Blackwell/Ampere, 64 on Hopper WGMMA) multiplies key reloads without raising SM throughput.
    let per_sm = blocks.div_ceil(sms * waves).min(u64::from(resident));
    let eff_bv = if per_sm > 1 { bv.max(min_stacked_bv) } else { bv };
    let work = u128::from(waves) * u128::from(2 + per_sm) * (u128::from(dk / 3) + u128::from(eff_bv));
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
    // A chunked launch's plan is its emitter's: the forward launches' own planners, and the backward walks' on the
    // facts every chunked launch takes (`chunk_facts`).
    let forward = |plan: fn(ChunkRecurrenceBwdSpec, NvidiaTargetFacts) -> Result<PlannedRecurrenceKernel, RecurrencePlanError>| {
        let io_dtype = match req.dtype {
            MmaDType::Bf16 => ReductionIoDType::Bf16,
            MmaDType::F16 => ReductionIoDType::F16,
            MmaDType::Tf32 => ReductionIoDType::F32,
            _ => return Err(RecurrencePlanError::UnsupportedDTypeOnTarget),
        };
        let spec = ChunkRecurrenceBwdSpec::plain(facts.target_sm, io_dtype, req);
        plan(spec, facts)?.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)
    };
    match req.kind {
        RecurrenceKernelKind::ChunkIntra => return forward(chunk_fwd::plan_recurrence_chunk_fwd_wu_with_facts),
        RecurrenceKernelKind::ChunkState => return forward(chunk_fwd::plan_recurrence_chunk_fwd_h_with_facts),
        RecurrenceKernelKind::ChunkOutput => return forward(chunk_fwd::plan_recurrence_chunk_fwd_o_with_facts),
        _ => {}
    }
    let backward = matches!(req.kind, RecurrenceKernelKind::ChunkBwdDqDh | RecurrenceKernelKind::ChunkBwdWyKey);
    let facts = if backward { chunk_facts(facts)? } else { facts };
    if req.kind == RecurrenceKernelKind::ChunkBwdWyKey {
        let try_tile = |width, vb| {
            let striped = width < req.key_dim;
            let plan = plan::plan_chunk_bwd_wy_key(wy_tile(req, width, vb), facts, striped)?;
            if !chunk_bwd::wy_key_fits_registers(facts, req, width, plan.value_block, striped) {
                return Err(RecurrencePlanError::SmemBudgetExceeded);
            }
            Ok(plan)
        };
        let widths = |vb| {
            match try_tile(req.key_dim, vb) {
                Err(RecurrencePlanError::SmemBudgetExceeded) => {}
                Ok(full) => {
                    // On Hopper BF16 keywise decay (`wy_copies_ahead = false`), striping `Dk > 64`
                    // to `width = 64` doubles CTA/SM occupancy (`145 KiB -> 96 KiB <= half_smem`)
                    // and frees 8 KiB each in `sa_off` and `sb_off` for zero-extra-SMEM pipelined
                    // `wgmma.m64n16k16` off-diagonal `gram::pull`.
                    let half_smem = (facts.smem_per_sm / 2).saturating_sub(facts.reserved_smem_per_cta);
                    if facts.family == NvidiaIsaFamily::HopperWgmmaTma
                        && req.decay == DecayKind::PerKeyDim
                        && req.dtype == MmaDType::Bf16
                        && req.key_dim > RECURRENCE_CHUNK
                        && req.key_dim.is_multiple_of(RECURRENCE_CHUNK)
                        && full.smem_bytes > half_smem
                        && let Ok(striped) = try_tile(RECURRENCE_CHUNK, vb)
                        && striped.smem_bytes <= half_smem
                    {
                        return Ok(striped);
                    }
                    return Ok(full);
                }
                err => return err,
            }
            for n in (1..req.key_dim / 16).rev() {
                let width = n * 16;
                if req.key_dim.is_multiple_of(width) && let Ok(plan) = try_tile(width, vb) {
                    return Ok(plan);
                }
            }
            Err(RecurrencePlanError::SmemBudgetExceeded)
        };
        if req.requested_value_block != 0 {
            return widths(req.requested_value_block);
        }
        let mut first_err = None;
        let candidates = [
            if req.delta_rule { req.value_dim } else { 0 },
            128,
            req.value_dim,
            64,
            32,
            16,
        ];
        for (idx, &vb) in candidates.iter().enumerate() {
            if vb == 0 || candidates[..idx].contains(&vb) {
                continue;
            }
            match widths(vb) {
                Ok(plan) => return Ok(plan),
                Err(RecurrencePlanError::SmemBudgetExceeded) => {
                    first_err = Some(RecurrencePlanError::SmemBudgetExceeded);
                }
                Err(RecurrencePlanError::TileUnsupportedOnFamily) => {
                    first_err.get_or_insert(RecurrencePlanError::TileUnsupportedOnFamily);
                }
                Err(other) => return Err(other),
            }
        }
        return Err(first_err.unwrap_or(RecurrencePlanError::SmemBudgetExceeded));
    }
    if req.kind == RecurrenceKernelKind::ChunkBwdDqDh {
        return chunk_bwd::select_dq_dh_tile(None, req, facts).map(|(plan, _, _)| plan);
    }
    derive_recurrence_plan(req, facts)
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

/// Decay parameterization for chunked and stepped recurrences.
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

/// Ergonomic builder for recurrence `FormalKernelAbi` + `Vec<PtxParam>` shared across `step`,
/// `chunk_fwd`, `chunk_bwd`, `conv1d`, and `walk` planners.
#[derive(Default)]
pub(crate) struct RecurrenceAbiBuilder {
    pub(crate) params: Vec<PtxParam>,
    pub(crate) arg_specs: Vec<FormalBufferSpec>,
    pub(crate) ret_specs: Vec<FormalBufferSpec>,
    pub(crate) scratch_specs: Vec<FormalScratchSpec>,
    pub(crate) param_roles: Vec<FormalParamRole>,
    pub(crate) scalar_rules: Vec<ScalarParamRule>,
    pub(crate) allowed_aliases: Vec<AliasRule>,
    pub(crate) tma_expectations: Vec<FormalTmaExpectation>,
}

impl RecurrenceAbiBuilder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn buf_spec(
        dtype_mask: u16,
        dims: &[DimConstraint],
        same_dtype_as_arg: Option<u8>,
    ) -> FormalBufferSpec {
        let mut arr = [DimConstraint::AnyPos; 5];
        for (slot, &d) in arr.iter_mut().zip(dims.iter()) {
            *slot = d;
        }
        FormalBufferSpec {
            dtype_mask,
            rank: Some(dims.len() as u8),
            dims: arr,
            same_dtype_as_arg,
        }
    }

    pub(crate) fn arg_spec(&mut self, name: impl Into<String>, spec: FormalBufferSpec) -> u8 {
        let idx = self.arg_specs.len() as u8;
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        self.param_roles.push(FormalParamRole::DeviceArg(idx));
        self.scalar_rules.push(ScalarParamRule::Any);
        self.arg_specs.push(spec);
        idx
    }

    pub(crate) fn arg(
        &mut self,
        name: impl Into<String>,
        dtype_mask: u16,
        dims: &[DimConstraint],
        same_dtype_as_arg: Option<u8>,
    ) -> u8 {
        self.arg_spec(name, Self::buf_spec(dtype_mask, dims, same_dtype_as_arg))
    }

    pub(crate) fn ret_spec(&mut self, name: impl Into<String>, spec: FormalBufferSpec) -> u8 {
        let idx = self.ret_specs.len() as u8;
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        self.param_roles.push(FormalParamRole::DeviceRet(idx));
        self.scalar_rules.push(ScalarParamRule::Any);
        self.ret_specs.push(spec);
        idx
    }

    pub(crate) fn ret(
        &mut self,
        name: impl Into<String>,
        dtype_mask: u16,
        dims: &[DimConstraint],
        same_dtype_as_arg: Option<u8>,
    ) -> u8 {
        self.ret_spec(name, Self::buf_spec(dtype_mask, dims, same_dtype_as_arg))
    }

    pub(crate) fn scratch(&mut self, name: impl Into<String>, spec: FormalScratchSpec) -> u8 {
        let idx = self.scratch_specs.len() as u8;
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        self.param_roles.push(FormalParamRole::Scratch(idx));
        self.scalar_rules.push(ScalarParamRule::Any);
        self.scratch_specs.push(spec);
        idx
    }

    pub(crate) fn u32_param(&mut self, name: impl Into<String>, rule: ScalarParamRule) {
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        self.param_roles.push(FormalParamRole::ScalarU32);
        self.scalar_rules.push(rule);
    }

    pub(crate) fn alias(&mut self, arg_index: u8, ret_index: u8, required: bool) {
        self.allowed_aliases.push(AliasRule { arg_index, ret_index, required });
    }

    pub(crate) fn build_abi(
        self,
        threads: u32,
        grid_rules: [GridDimRule; 3],
        smem_bytes: u32,
    ) -> (Vec<PtxParam>, FormalKernelAbi) {
        let abi = FormalKernelAbi {
            param_roles: self.param_roles,
            scalar_rules: self.scalar_rules,
            arg_specs: self.arg_specs,
            ret_specs: self.ret_specs,
            scratch_specs: self.scratch_specs,
            allowed_aliases: self.allowed_aliases,
            zeroed_ret_indices: Vec::new(),
            required_block: [threads, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules,
            smem_bytes,
            subbyte_fp4: false,
            tma_expectations: self.tma_expectations,
            starts: Default::default(),
            ptx_blake3: [0u8; 32],
        };
        (self.params, abi)
    }

    pub(crate) fn finish_scalar(
        self,
        (target_sm, mma_dtype, threads, smem_bytes, uses_pdl): (TargetSm, MmaDType, u32, u32, bool),
        grid_rules: [GridDimRule; 3],
        kernel_name: String,
        launch_plan: Option<RecurrenceLaunchPlan>,
        facts: NvidiaTargetFacts,
    ) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
        let (params, formal_abi) = self.build_abi(threads, grid_rules, smem_bytes);
        let isa_plan = legalize_recurrence_request(
            IsaRequest {
                target_sm,
                mma_dtype,
                tile_m: 16,
                tile_n: 8,
                tile_k: 16,
                stages: 1,
                smem_bytes,
                tmem_columns: 0,
                threads_per_block: threads,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_tma: false,
                uses_mma: false,
                uses_cta_group_2: false,
                uses_clc: false,
                uses_pdl,
            },
            facts,
        )?;
        Ok(PlannedRecurrenceKernel {
            target_sm,
            isa_plan,
            launch_plan,
            tmem_columns: 0,
            threads_per_block: threads,
            formal_abi,
            kernel_name,
            params,
        })
    }
}

/// Loads each `(reg, param)` device pointer via `ld.param.u64` + `cvta.to.global.u64`.
pub(crate) fn emit_load_global_ptrs(body: &mut Vec<String>, pairs: &[(&str, &str)]) {
    for &(reg, param) in pairs {
        body.push(format!("ld.param.u64 {reg}, [{param}];"));
        body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
    }
}

/// Emits a standard recurrence exit label with optional PDL dependent launch and `ret;`.
pub(crate) fn emit_pdl_exit(body: &mut Vec<String>, uses_pdl: bool) {
    body.push("L_EXIT:".into());
    if uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
}

/// Emits a strided `for (idx = init; idx < limit; idx += step)` loop.
pub(crate) fn emit_strided_u32_loop(
    body: &mut Vec<String>,
    (idx, init, limit, step): (&str, &str, u32, u32),
    (lbl, end_lbl, pred): (&str, &str, &str),
    emit_body: impl FnOnce(&mut Vec<String>),
) {
    body.push(format!("mov.u32 {idx}, {init};"));
    body.push(format!("{lbl}:"));
    body.push(format!("setp.ge.u32 {pred}, {idx}, {limit};"));
    body.push(format!("@{pred} bra {end_lbl};"));
    emit_body(body);
    body.push(format!("add.u32 {idx}, {idx}, {step};"));
    body.push(format!("bra {lbl};"));
    body.push(format!("{end_lbl}:"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};
    use crate::codegen::ir::{PtxType, SwizzleMode};
    use crate::codegen::legalize::NvidiaTargetFacts;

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

        // The chunked plans across SMs, T=192 -> C=64 and tails of T=101 and T=37 (its last chunk masked),
        // asymmetric K/V TMA swizzles (Dk=128, Dv=32 and Dk=128, Dv=8 -> v_swizzle=None), and non-pow2
        // value_block=96 on Hopper.
        for (sm, kind, seq_len, dk, dv, exp_c, exp_vb, exp_kswz, exp_vswz) in [
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, 2048u32, 128u32, 128u32, 64u32, 128u32, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, 192, 128, 128, 64, 128, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkOutput, 101, 128, 128, 64, 128, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm90a, RecurrenceKernelKind::ChunkState, 101, 64, 64, 64, 64, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm80, RecurrenceKernelKind::ChunkOutput, 37, 64, 64, 64, 64, SwizzleMode::None, SwizzleMode::None),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, 2048, 128, 32, 64, 32, SwizzleMode::B128, SwizzleMode::B64),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkState, 2048, 128, 8, 64, 8, SwizzleMode::B128, SwizzleMode::None),
            (TargetSm::Sm103a, RecurrenceKernelKind::ChunkOutput, 64, 384, 64, 64, 64, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm100a, RecurrenceKernelKind::ChunkState, 2048, 128, 128, 64, 128, SwizzleMode::B128, SwizzleMode::B128),
            (TargetSm::Sm90a, RecurrenceKernelKind::ChunkState, 2048, 64, 96, 64, 96, SwizzleMode::B128, SwizzleMode::B64),
            (TargetSm::Sm89, RecurrenceKernelKind::ChunkOutput, 2048, 64, 64, 64, 64, SwizzleMode::None, SwizzleMode::None),
            (TargetSm::Sm80, RecurrenceKernelKind::ChunkIntra, 2048, 64, 64, 64, 64, SwizzleMode::None, SwizzleMode::None),
            (TargetSm::Sm120a, RecurrenceKernelKind::ChunkOutput, 2048, 64, 64, 64, 64, SwizzleMode::B128, SwizzleMode::B128),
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
            let (ys, h_all, _, loss) = eval_recurrence_loss_f64(
                bh, heads, steps, dk, dv, DecayKind::PerKeyDim, true,
                qf, kf, vf, gf, bf, skf, h0f, &d_o, &dh_final,
            );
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
            req: test_f32_step_plan_req(
                RecurrenceKernelKind::RecurrentStepPool,
                DecayKind::PerKeyDim,
                true,
                b_sz as u32,
                1,
                h_cnt as u32,
                dk as u32,
                dv as u32,
                true,
                true,
            ),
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
                req: test_f32_step_plan_req(
                    RecurrenceKernelKind::RecurrentStepPool,
                    DecayKind::None,
                    false,
                    2,
                    1,
                    1,
                    1,
                    4,
                    false,
                    true,
                ),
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
                let dqdh_spec = ChunkRecurrenceBwdSpec {
                    requested_key_heads: hk_n as u32,
                    requested_chunks: table_chunks as u32,
                    slots: ChunkSlots { entries: documents as u32, turns: frames.pairs as u32,
                                        ..ChunkSlots::of(given as u32, held as u32) },
                    ..ChunkRecurrenceBwdSpec::plain(sm, ReductionIoDType::Bf16, dqdh_req)
                };
                let k1 = emit_recurrence_chunk_bwd_dq_dh_ptx(dqdh_spec).unwrap();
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
                let wide_init = (!forked && table_chunks == 0).then(|| {
                    let mut wide_buffers = buffers.clone();
                    wide_buffers[8] = vec![0u8; t_sz * hv_n * dv_c * 4];
                    wide_buffers
                });
                let g1 = if matches!(k1.formal_abi.grid_rules[0], crate::codegen::abi::GridDimRule::Fixed(_)) {
                    [(dv_c / vq_c) as u32, hv_n as u32]
                } else {
                    [hv_n as u32, (dv_c / vq_c) as u32]
                };
                let r1 = run_ptx_grid(
                    &k1.ptx_text,
                    g1,
                    k1.threads_per_block,
                    k1.smem_bytes,
                    &crate::codegen::machine::launch::bind_head_tma_params(&k1, &params),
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
                if let Some(wide_buffers) = wide_init {
                    // Wide fp32 `dV_new` under `delta_rule=true` preserves the staged signed bf16 SMEM copy
                    // consumed by `dH_c -= W^T @ dV_new` (`dH_c`/`dH0` bit-identical) while returning unrounded fp32.
                    let k1_wide = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                        wide: true,
                        ..dqdh_spec
                    })
                    .unwrap();
                    let g1_wide = if matches!(k1_wide.formal_abi.grid_rules[0], crate::codegen::abi::GridDimRule::Fixed(_)) {
                        [(dv_c / vq_c) as u32, hv_n as u32]
                    } else {
                        [hv_n as u32, (dv_c / vq_c) as u32]
                    };
                    let r1_wide = run_ptx_grid(
                        &k1_wide.ptx_text,
                        g1_wide,
                        k1_wide.threads_per_block,
                        k1_wide.smem_bytes,
                        &crate::codegen::machine::launch::bind_head_tma_params(&k1_wide, &params),
                        wide_buffers,
                    );
                    assert_eq!(r1_wide.buffers[6], r1.buffers[6], "ChunkBwdDqDh wide ({sm:?}, {layout}) dH_c");
                    assert_eq!(r1_wide.buffers[7], r1.buffers[7], "ChunkBwdDqDh wide ({sm:?}, {layout}) dH0");
                    let dv_wide = read_f32s(&r1_wide.buffers[8]);
                    near(&format!("ChunkBwdDqDh wide ({sm:?}, {layout}) dV_new"), &dv_wide, &ref_dv_new, 2e-2);
                    for (i, (&w, &n)) in dv_wide.iter().zip(&dv_new).enumerate() {
                        assert_eq!(rbf16(w), n, "ChunkBwdDqDh wide ({sm:?}, {layout}) dV_new[{i}] bf16 round mismatch");
                    }
                    assert!(
                        dv_wide.iter().zip(&dv_new).any(|(w, n)| (w - n).abs() > 1e-6),
                        "ChunkBwdDqDh wide ({sm:?}, {layout}) must preserve sub-bf16 precision in dV_new",
                    );
                }

                let k2 = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
                    requested_key_heads: hk_n as u32,
                    requested_chunks: table_chunks as u32,
                    ..ChunkRecurrenceBwdSpec::plain(
                        sm,
                        ReductionIoDType::Bf16,
                        RecurrencePlanRequest {
                            kind: RecurrenceKernelKind::ChunkBwdWyKey,
                            has_state_out: false,
                            ..dqdh_req
                        },
                    )
                })
                .unwrap();
                let k2_params = tabled(vec![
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
                ], 12);
                let r2 = run_ptx_grid(
                    &k2.ptx_text,
                    [nc as u32, hv_n as u32],
                    k2.threads_per_block,
                    k2.smem_bytes,
                    &crate::codegen::machine::launch::bind_head_tma_params(&k2, &k2_params),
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

        // 3. Unpinned `derive_recurrence_plan` on `sm_103a BF16 T=256 Dk=Dv=64` selects identical
        //    `chunk_size = 64` across ALL 5 stages (and explicit `C=128` still works).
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
        }

        // 4. Wide-`dk = 256` `ChunkBwdWyKey` (`PerHead` decay, `Sm103a`, on warp tensor cores): proves (a) it
        //    takes no tensor memory even for `dk = 256`, and (b) 2-chunk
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
            let kw = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec::plain(
                TargetSm::Sm103a,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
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
            ))
            .unwrap();
            // A tcgen05 part's chunked launches take warp tensor cores (`chunk_facts`), no tensor memory.
            assert_eq!(kw.tmem_columns, 0);
            let kw_params = [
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
            ];
            let rw = run_ptx_grid(
                &kw.ptx_text,
                [nc_w as u32, 1],
                kw.threads_per_block,
                kw.smem_bytes,
                &crate::codegen::machine::launch::bind_head_tma_params(&kw, &kw_params),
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
                let spec = |kind| {
                    ChunkRecurrenceBwdSpec::plain(
                        sm,
                        ReductionIoDType::Bf16,
                        RecurrencePlanRequest { kind, has_state_out: kind == RecurrenceKernelKind::ChunkBwdDqDh, ..req },
                    )
                };
                let first = emit_recurrence_chunk_bwd_dq_dh_ptx(spec(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
                let first_params = [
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
                ];
                let carried = run_ptx_grid(
                    &first.ptx_text,
                    [1, 1],
                    first.threads_per_block,
                    first.smem_bytes,
                    &crate::codegen::machine::launch::bind_head_tma_params(&first, &first_params),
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
                let second_params = [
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
                ];
                let pulled = run_ptx_grid(
                    &second.ptx_text,
                    [chunks as u32, 1],
                    second.threads_per_block,
                    second.smem_bytes,
                    &crate::codegen::machine::launch::bind_head_tma_params(&second, &second_params),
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
            let spec = ChunkRecurrenceBwdSpec::plain(
                sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
                    kind,
                    seq_len: 128,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: matches!(kind, RecurrenceKernelKind::ChunkBwdDqDh),
                    ..base_step_req
                },
            );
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
    fn recurrence_step_with_facts_rejects_mismatched_target_sm_and_preserves_narrowed_smem() {
        use crate::codegen::reduction::ReductionIoDType;

        let sm80_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let sm103_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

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

    /// A WY/key launch over one value block of its keys whole lays its state over its retired scores, its inputs
    /// staged as it needs them; in key stripes it keeps its scores and, on warp tensor cores, reserves tiles for
    /// its queries, keys and output adjoint, which it copies ahead (`plan::wy_copies_ahead`). A Hopper launch
    /// (its warpgroup's accumulators) and a launch streaming its values in blocks keep the compact layout, its
    /// stages taking those inputs in turn, so the reservation never costs a CTA a share of the SM it would not
    /// use.
    #[test]
    fn a_wy_key_launch_reserves_its_copies_tiles_only_where_it_copies_ahead() {
        use crate::codegen::reduction::ReductionIoDType;

        let launch = |sm: TargetSm, decay: DecayKind, key_dim: u32, value_dim: u32, value_block: u32| {
            let req = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkBwdWyKey,
                dtype: MmaDType::Bf16,
                decay,
                delta_rule: true,
                batch: 1,
                seq_len: 128,
                num_heads: 2,
                key_dim,
                value_dim,
                conv_width: 0,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                has_silu: false,
                has_bias: false,
                accurate: false,
                uses_pdl: false,
                requested_chunk_size: 64,
                requested_value_block: value_block,
            };
            let spec = ChunkRecurrenceBwdSpec::plain(sm, ReductionIoDType::Bf16, req);
            let facts = chunk_facts(NvidiaTargetFacts::for_sm(sm).unwrap()).unwrap();
            // The stripe and value block its launch plans (`plan_chunk_bwd_wy_key_internal`'s).
            let planned = select_recurrence_tile(req, facts).unwrap();
            let (c, stripe, vq) = (64, planned.key_dim, planned.value_block);
            let striped = stripe < key_dim;
            let layout =
                plan::resident_backward_tiles_mode(wy_tile(req, stripe, vq), facts, true, c, vq, striped).unwrap();
            let emitted = emit_recurrence_chunk_bwd_wy_key_ptx(spec).unwrap();
            assert_eq!(emitted.smem_bytes, planned.smem_bytes, "{sm:?} Dk {key_dim} Dv {value_dim} vb {value_block}");
            let has_cp_async_16 = crate::codegen::machine::launch::parse_ptx_kernel_body(&emitted.ptx_text)
                .expect("parsed emitted PTX")
                .stmts
                .iter()
                .any(|stmt| matches!(
                    stmt,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::CpAsync { bytes: 16, .. },
                        ..
                    }
                ));
            // Striped, its state over its scores (the scores' tile after the state's), its inputs' own tiles,
            // and its copies ahead.
            (striped, layout.ds_off > layout.sb_off, layout.k_off > layout.q_off, has_cp_async_16)
        };
        let head = DecayKind::PerHead;
        // A B300's single value block of its keys whole lays its state over its scores:
        // Dk=64 leaves no free upper dK half for `dO` (no `overlay_async`), while Dk=128 Dv=128
        // pipelines all five 16 KiB loads via `overlay_async` `cp.async.cg` with zero extra SMEM.
        assert_eq!(launch(TargetSm::Sm103a, head, 64, 128, 128), (false, true, false, false));
        assert_eq!(launch(TargetSm::Sm103a, head, 128, 128, 128), (false, true, false, true));
        // B300 Dk=Dv=128 GDN occupancy tiers: `cfwd_o` `DisjointH` fits 3 CTAs/SM (`<= 76,800 B`),
        // `cfwd_wu` `v_overlaps_a` fits 5 CTAs/SM (`<= 45,670 B`), and single-CTA/SM walk rings
        // (`B=1, Hv=32` -> 128 CTAs on 160 SMs) promote `cfwd_h` to 4 stages and `cbwd_dqdh` to 3.
        {
            let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let mk_b300_req = |kind, heads, seq| RecurrencePlanRequest {
                kind, dtype: MmaDType::Bf16, decay: head, delta_rule: true, batch: 1, seq_len: seq,
                num_heads: heads, key_dim: 128, value_dim: 128, conv_width: 0, has_skip: false,
                has_silu: false, has_bias: false, has_state_in: false, has_state_out: false,
                accurate: false, uses_pdl: false, requested_chunk_size: 64, requested_value_block: 0,
            };
            let o_spec = ChunkRecurrenceBwdSpec {
                token_tape: true,
                ..ChunkRecurrenceBwdSpec::plain(TargetSm::Sm103a, ReductionIoDType::Bf16, mk_b300_req(RecurrenceKernelKind::ChunkOutput, 32, 4096))
            };
            let o_plan = chunk_fwd::plan_recurrence_chunk_fwd_o_with_facts(o_spec, sm103).unwrap();
            assert!(o_plan.formal_abi.smem_bytes <= 76_800, "cfwd_o DisjointH must fit 3 CTAs/SM on B300: {}", o_plan.formal_abi.smem_bytes);
            let wu_spec = ChunkRecurrenceBwdSpec::plain(TargetSm::Sm103a, ReductionIoDType::Bf16, mk_b300_req(RecurrenceKernelKind::ChunkIntra, 32, 4096));
            let wu_plan = chunk_fwd::plan_recurrence_chunk_fwd_wu_with_facts(wu_spec, sm103).unwrap();
            assert!(wu_plan.formal_abi.smem_bytes <= 45_670, "cfwd_wu v_overlaps_a must fit 5 CTAs/SM on B300: {}", wu_plan.formal_abi.smem_bytes);
            let h_spec = ChunkRecurrenceBwdSpec {
                token_tape: true,
                ..ChunkRecurrenceBwdSpec::plain(TargetSm::Sm103a, ReductionIoDType::Bf16, mk_b300_req(RecurrenceKernelKind::ChunkState, 32, 4096))
            };
            let h_plan = chunk_fwd::plan_recurrence_chunk_fwd_h_with_facts(h_spec, sm103).unwrap();
            assert!(h_plan.launch_plan.unwrap().stages >= 4, "cfwd_h single-CTA/SM walk should promote to 4 stages: {:?}", h_plan.launch_plan);
            let dq_spec = ChunkRecurrenceBwdSpec {
                token_tape: true,
                ..ChunkRecurrenceBwdSpec::plain(TargetSm::Sm103a, ReductionIoDType::Bf16, mk_b300_req(RecurrenceKernelKind::ChunkBwdDqDh, 32, 4096))
            };
            let dq_plan = plan_recurrence_chunk_bwd_dq_dh_with_facts(dq_spec, sm103).unwrap();
            assert!(dq_plan.launch_plan.unwrap().stages >= 3, "cbwd_dqdh single-CTA/SM walk should promote to 3 stages: {:?}", dq_plan.launch_plan);
        }
        // Keys in stripes keep their scores and copy ahead into tiles of their own: a B300's of a keywise decay,
        // whose whole keys' layout exceeds its shared memory, an A100's, and an A10's (`Dv=16` double-buffers `(Q, K)`).
        assert_eq!(launch(TargetSm::Sm103a, DecayKind::PerKeyDim, 256, 128, 128), (true, false, true, true));
        assert_eq!(launch(TargetSm::Sm80, head, 256, 64, 64), (true, false, true, true));
        assert_eq!(launch(TargetSm::Sm86, head, 256, 16, 16), (true, false, true, true));
        // A Hopper launch and a B300 launch streaming two value blocks reserve none and copy nothing ahead.
        assert_eq!(launch(TargetSm::Sm90a, head, 64, 128, 128), (false, true, false, false));
        assert_eq!(launch(TargetSm::Sm103a, head, 64, 256, 128), (false, false, false, false));

        // Tight SMEM between unpadded (128B-aligned) and padded (1024B Hopper swizzle-aligned)
        // budgets must NOT silently emit an unaligned Hopper `ChunkBwdWyKey` layout: whole-key
        // planning refuses (forcing either a smaller 1024B-aligned key stripe or `SmemBudgetExceeded`
        // when at minimum `key_dim = 16`).
        let mk_bwd_req = |kind, decay, seq_len, key_dim, value_dim, requested_value_block| RecurrencePlanRequest {
            kind, dtype: MmaDType::Bf16, decay, delta_rule: true, batch: 1, seq_len, num_heads: 2,
            key_dim, value_dim, conv_width: 0, has_skip: false, has_silu: false, has_bias: false,
            has_state_in: false, has_state_out: false, accurate: false, uses_pdl: false,
            requested_chunk_size: 64, requested_value_block,
        };
        {
            let sm90 = chunk_facts(NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap()).unwrap();
            let req = mk_bwd_req(RecurrenceKernelKind::ChunkBwdWyKey, DecayKind::PerHead, 64, 64, 128, 128);
            let full_plan = plan::derive_recurrence_plan(req, sm90).unwrap();
            assert!(full_plan.smem_bytes.is_multiple_of(1024));
            let tight = NvidiaTargetFacts { max_smem_bytes: full_plan.smem_bytes - 128, ..sm90 };
            assert!(
                plan::derive_recurrence_plan(req, tight).is_err(),
                "tight SMEM below Hopper 1024B-aligned layout must refuse whole-key plan"
            );
            let striped = select_recurrence_tile(req, tight).unwrap();
            assert!(striped.key_dim < req.key_dim && striped.smem_bytes.is_multiple_of(1024) && striped.smem_bytes <= tight.max_smem_bytes);

            let min_req = RecurrencePlanRequest { key_dim: 16, ..req };
            let min_plan = select_recurrence_tile(min_req, sm90).unwrap();
            assert!(min_plan.smem_bytes.is_multiple_of(1024));
            let min_tight = NvidiaTargetFacts { max_smem_bytes: min_plan.smem_bytes - 128, ..sm90 };
            assert!(
                select_recurrence_tile(min_req, min_tight).is_err(),
                "tight SMEM at minimum key_dim=16 must refuse instead of dropping Hopper 1024B alignment"
            );
        }

        // `select_recurrence_tile` and `plan_recurrence_chunk_bwd_dq_dh_with_facts` share one
        // promoted layout (both `PerKeyDim` staged `W` and `PerHead` BF16 split `dO` tiles),
        // `batch * heads > 65535` keeps `heads` on grid.x (within `CUDA_MAX_GRID_X`), and
        // `v_fastest` lifts `dv / bv` to `CUDA_MAX_GRID_X` with 64-bit head/state strides.
        {
            let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
            let base_req = mk_bwd_req(RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerKeyDim, 128, 64, 64, 32);
            let base_spec = |req: RecurrencePlanRequest| {
                ChunkRecurrenceBwdSpec::plain(TargetSm::Sm90a, ReductionIoDType::Bf16, req)
            };
            for decay in [DecayKind::PerKeyDim, DecayKind::PerHead] {
                let req = RecurrencePlanRequest { decay, ..base_req };
                let selected = select_recurrence_tile(req, sm90).unwrap();
                let planned = plan_recurrence_chunk_bwd_dq_dh_with_facts(base_spec(req), sm90).unwrap();
                assert_eq!(selected.smem_bytes, planned.formal_abi.smem_bytes, "{decay:?}");
            }

            let huge_bh = RecurrencePlanRequest { batch: 65_536, num_heads: 2, ..base_req };
            let huge_bh_planned = plan_recurrence_chunk_bwd_dq_dh_with_facts(base_spec(huge_bh), sm90).unwrap();
            assert_eq!(huge_bh_planned.formal_abi.grid_rules[1], crate::codegen::abi::GridDimRule::Fixed(2));

            let wide_v = RecurrencePlanRequest {
                decay: DecayKind::PerHead,
                batch: 1,
                num_heads: 1,
                key_dim: 16,
                value_dim: 1_048_576,
                requested_value_block: 16,
                ..base_req
            };
            let wide_v_planned = plan_recurrence_chunk_bwd_dq_dh_with_facts(base_spec(wide_v), sm90).unwrap();
            assert_eq!(wide_v_planned.formal_abi.grid_rules[0], crate::codegen::abi::GridDimRule::Fixed(65_536));

            let wide_stride = RecurrencePlanRequest {
                decay: DecayKind::PerHead,
                batch: 1,
                num_heads: 2,
                key_dim: 256,
                value_dim: 4_194_304,
                requested_value_block: 64,
                ..base_req
            };
            let wide_wy = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkBwdWyKey,
                ..wide_stride
            };
            // Both `ChunkBwdDqDh` and `ChunkBwdWyKey` at `Dk=256, Dv=4_194_304` (4 GiB/head FP32
            // state) must emit `MulLoU64` with `1u64 << 32` (never wrapping `u32`), and executing
            // the shared 64-bit address helpers (`emit_heads`, `emit_wide_index_bytes`, and both
            // branches of `emit_block_offset` with element indices exceeding `u32::MAX`) must
            // produce exact >4 GiB byte offsets into a tiny output buffer.
            let dqdh_wide = emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(base_spec(wide_stride), sm90).unwrap();
            let dqdh_parsed = crate::codegen::machine::launch::parse_ptx_kernel_body(&dqdh_wide.ptx_text).unwrap();
            let (_, _, wy_body) = chunk_bwd::build_chunk_bwd_wy_key_body(base_spec(wide_wy), sm90).unwrap();
            let wy_refs: Vec<&str> = wy_body.iter().map(String::as_str).collect();
            let wy_stmts = crate::codegen::inst::parse_ptx_body(&wy_refs).unwrap();
            let check_wide_muls = |stmts: &[crate::codegen::inst::PtxStmt], want: u64, min_count: usize| {
                let hits = stmts
                    .iter()
                    .filter(|s| matches!(
                        s,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::Scalar {
                                op: crate::codegen::inst::ScalarOp::MulLoU64,
                                srcs,
                                ..
                            },
                            ..
                        } if matches!(
                            srcs.get(1),
                            Some(crate::codegen::inst::Operand::Imm(crate::codegen::inst::Imm::Dec(v))) if *v == want
                        )
                    ))
                    .count();
                assert!(hits >= min_count, "expected >= {min_count} u64 multiplies by {want}, got {hits}");
            };
            let head_bytes = heads::state_head_bytes(wide_stride.key_dim, wide_stride.value_dim, 4);
            assert_eq!(head_bytes, 1u64 << 32);
            check_wide_muls(&dqdh_parsed.stmts, head_bytes, 2);
            check_wide_muls(&wy_stmts, head_bytes, 1);

            let (mid_dv, wide_dv) = (1u32 << 29, 1u32 << 30);
            let mut probe = vec![
                ".version 8.0".to_string(),
                ".target sm_90a".to_string(),
                ".address_size 64".to_string(),
                ".visible .entry probe_wide(.param .u64 p_out)".to_string(),
                "{".to_string(),
                ".reg .u32 %r_b, %r_h, %r_hk, %r_bh, %r_lr, %r_lc, %r_stripe;".to_string(),
                ".reg .u64 %rd_out, %rd_tmp, %rd_ptr, %rd_off_mid, %rd_off_wide, %rd_head, %rd_state, %rd_stripe;".to_string(),
                "ld.param.u64 %rd_out, [p_out];".to_string(),
                "cvta.to.global.u64 %rd_out, %rd_out;".to_string(),
                "mov.u32 %r_bh, 3;".to_string(),
                "mov.u32 %r_lr, 255;".to_string(),
                "mov.u32 %r_lc, 128;".to_string(),
                "mov.u32 %r_stripe, 128;".to_string(),
                "mov.u64 %rd_head, 0;".to_string(),
            ];
            heads::emit_heads(&mut probe, base_spec(wide_stride), &[("%rd_head", "%r_h", u64::from(wide_stride.value_dim) * 2)]);
            heads::emit_wide_index_bytes(&mut probe, "%rd_state", "%r_bh", head_bytes);
            heads::emit_wide_index_bytes(&mut probe, "%rd_stripe", "%r_stripe", u64::from(wide_stride.value_dim) * 4);
            heads::emit_block_offset(&mut probe, "%rd_off_mid", "%rd_ptr", "%r_lr", mid_dv, "%r_lc", 4);
            heads::emit_block_offset(&mut probe, "%rd_off_wide", "%rd_ptr", "%r_lr", wide_dv, "%r_lc", 4);
            probe.extend([
                "st.global.u64 [%rd_out], %rd_head;".to_string(),
                "st.global.u64 [%rd_out + 8], %rd_state;".to_string(),
                "st.global.u64 [%rd_out + 16], %rd_stripe;".to_string(),
                "st.global.u64 [%rd_out + 24], %rd_off_mid;".to_string(),
                "st.global.u64 [%rd_out + 32], %rd_off_wide;".to_string(),
                "ret;".to_string(),
                "}".to_string(),
            ]);
            let ran = crate::codegen::machine::launch::run_ptx_grid(
                &probe.join("\n"),
                [1, 1],
                1,
                0,
                &[("p_out", crate::codegen::machine::launch::ParamVal::Buf(0))],
                vec![vec![0u8; 40]],
            );
            let got: Vec<u64> = ran.buffers[0]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            assert_eq!(got, vec![
                u64::from(wide_stride.value_dim) * 2,
                3 * head_bytes,
                128 * u64::from(wide_stride.value_dim) * 4,
                (255u64 * u64::from(mid_dv) + 128u64) * 4,
                (255u64 * u64::from(wide_dv) + 128u64) * 4,
            ]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_recurrence_loss_f64(
        bh: usize,
        heads: usize,
        steps: usize,
        dk: usize,
        dv: usize,
        decay: DecayKind,
        delta_rule: bool,
        qf: &[f64],
        kf: &[f64],
        vf: &[f64],
        gf: &[f64],
        bf: &[f64],
        skf: &[f64],
        h0f: &[f64],
        d_o: &[f32],
        dh_final: &[f32],
    ) -> (Vec<f64>, Vec<f64>, Vec<f32>, f64) {
        let mut h_all = h0f.to_vec();
        let mut ys = vec![0.0f64; bh * steps * dv];
        let mut h_prev = vec![0.0f32; bh * steps * dk * dv];
        let mut loss = 0.0f64;
        for lane in 0..bh {
            let sk = skf[lane % heads];
            let hb = lane * dk * dv;
            for t in 0..steps {
                let slot = (lane * steps + t) * dk * dv;
                for idx in 0..dk * dv {
                    h_prev[slot + idx] = h_all[hb + idx] as f32;
                }
                let mut h_dec = vec![0.0f64; dk * dv];
                for i in 0..dk {
                    let dec = match decay {
                        DecayKind::None => 1.0,
                        DecayKind::PerHead => gf[lane * steps + t].exp2(),
                        DecayKind::PerKeyDim => gf[(lane * steps + t) * dk + i].exp2(),
                    };
                    for j in 0..dv {
                        h_dec[i * dv + j] = h_all[hb + i * dv + j] * dec;
                    }
                }
                for j in 0..dv {
                    let v_val = vf[(lane * steps + t) * dv + j];
                    let u = if delta_rule {
                        let mut vhat = 0.0f64;
                        for i in 0..dk {
                            vhat += kf[(lane * steps + t) * dk + i] * h_dec[i * dv + j];
                        }
                        bf[lane * steps + t] * (v_val - vhat)
                    } else {
                        v_val
                    };
                    let mut y = sk * v_val;
                    for i in 0..dk {
                        let hn = h_dec[i * dv + j] + kf[(lane * steps + t) * dk + i] * u;
                        h_all[hb + i * dv + j] = hn;
                        y += qf[(lane * steps + t) * dk + i] * hn;
                    }
                    let y_pos = (lane * steps + t) * dv + j;
                    ys[y_pos] = y;
                    loss += y * f64::from(d_o[y_pos]);
                }
            }
        }
        for (hv, &dhf) in h_all.iter().zip(dh_final) {
            loss += hv * f64::from(dhf);
        }
        (ys, h_all, h_prev, loss)
    }

    const TEST_STEP_REQ_BASE: RecurrencePlanRequest = RecurrencePlanRequest {
        kind: RecurrenceKernelKind::RecurrentStep,
        dtype: MmaDType::Tf32,
        decay: DecayKind::PerHead,
        delta_rule: false,
        batch: 1, seq_len: 1, num_heads: 1, key_dim: 1, value_dim: 1,
        conv_width: 0,
        has_skip: false, has_state_in: true, has_state_out: false,
        has_silu: false, has_bias: false, accurate: true, uses_pdl: false,
        requested_chunk_size: 0, requested_value_block: 0,
    };

    #[allow(clippy::too_many_arguments)]
    fn test_f32_step_plan_req(
        kind: RecurrenceKernelKind,
        decay: DecayKind,
        delta_rule: bool,
        batch: u32,
        seq_len: u32,
        num_heads: u32,
        key_dim: u32,
        value_dim: u32,
        has_skip: bool,
        has_state_out: bool,
    ) -> RecurrencePlanRequest {
        RecurrencePlanRequest {
            kind,
            decay,
            delta_rule,
            batch,
            seq_len,
            num_heads,
            key_dim,
            value_dim,
            has_skip,
            has_state_out,
            ..TEST_STEP_REQ_BASE
        }
    }

    #[test]
    fn behavioral_witness_recurrence_bwd_vec4_unroll_and_alignment() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};
        use crate::codegen::reduction::ReductionIoDType;

        // Cover vectorized 4-wide global/SMEM backward sweeps, 4x column-dot unrolling
        // (delta-rule `PerKeyDim`, linear `PerHead` decay writes, `dv == 1` coalesced v4 store),
        // unaligned `do_off` (`dk=5, dv=4`), `L_ZDH` `v4.f32` init/copy, and bit-exact aligned
        // vs `+4`-shifted global fallback parity against f64 central finite differences.
        let (batch, heads, steps) = (1usize, 2usize, 3usize);
        let bh = batch * heads;
        let run_case = |dk: usize, dv: usize, decay: DecayKind, delta_rule: bool, has_state_out: bool| {
            let bwd_k = emit_recurrence_bwd_ptx(RecurrenceStepSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::F32,
                req: test_f32_step_plan_req(
                    RecurrenceKernelKind::RecurrentBackward,
                    decay,
                    delta_rule,
                    batch as u32,
                    steps as u32,
                    heads as u32,
                    dk as u32,
                    dv as u32,
                    true,
                    has_state_out,
                ),
                has_active: false,
            })
            .unwrap();

            let qs: Vec<f32> = (0..bh * steps * dk).map(|i| ((i as f32) * 0.23 + 0.1).sin() * 0.4).collect();
            let ks: Vec<f32> = (0..bh * steps * dk).map(|i| ((i as f32) * 0.31 - 0.2).cos() * 0.35).collect();
            let vs: Vec<f32> = (0..bh * steps * dv).map(|i| ((i as f32) * 0.37 + 0.3).sin() * 0.5).collect();
            let g_len = if matches!(decay, DecayKind::PerKeyDim) { bh * steps * dk } else { bh * steps };
            let gs: Vec<f32> = (0..g_len).map(|i| -0.18 - 0.05 * ((i % 7) as f32)).collect();
            let betas: Vec<f32> = (0..bh * steps).map(|i| 0.25 + 0.11 * ((i % 5) as f32)).collect();
            let skips: Vec<f32> = vec![0.35, -0.25];
            let h0: Vec<f32> = (0..bh * dk * dv).map(|i| ((i as f32) * 0.19).cos() * 0.2).collect();
            let d_o: Vec<f32> = (0..bh * steps * dv).map(|i| ((i as f32) * 0.43 - 0.1).sin() * 0.45).collect();
            let dh_final: Vec<f32> = if has_state_out {
                (0..bh * dk * dv).map(|i| ((i as f32) * 0.27 + 0.4).cos() * 0.3).collect()
            } else {
                vec![0.0; bh * dk * dv]
            };

            let eval_loss = |qf: &[f64], kf: &[f64], vf: &[f64], gf: &[f64], bf: &[f64], skf: &[f64], h0f: &[f64]| {
                let (_, _, h_prev, loss) = eval_recurrence_loss_f64(
                    bh, heads, steps, dk, dv, decay, delta_rule,
                    qf, kf, vf, gf, bf, skf, h0f, &d_o, &dh_final,
                );
                (h_prev, loss)
            };

            let qf: Vec<f64> = qs.iter().map(|&x| f64::from(x)).collect();
            let kf: Vec<f64> = ks.iter().map(|&x| f64::from(x)).collect();
            let vf: Vec<f64> = vs.iter().map(|&x| f64::from(x)).collect();
            let gf: Vec<f64> = gs.iter().map(|&x| f64::from(x)).collect();
            let bf: Vec<f64> = betas.iter().map(|&x| f64::from(x)).collect();
            let skf: Vec<f64> = skips.iter().map(|&x| f64::from(x)).collect();
            let h0f: Vec<f64> = h0.iter().map(|&x| f64::from(x)).collect();
            let (h_prev_all, _) = eval_loss(&qf, &kf, &vf, &gf, &bf, &skf, &h0f);

            let exec = |pad: usize| -> Vec<Vec<f32>> {
                let mut params: Vec<(&str, ParamVal)> = Vec::new();
                let mut bufs: Vec<Vec<u8>> = Vec::new();
                let mut push_in = |name: &'static str, data: &[f32], shift: usize| {
                    let idx = bufs.len();
                    let mut bytes = vec![0u8; shift];
                    bytes.extend_from_slice(&f32_bytes(data));
                    bufs.push(bytes);
                    params.push((name, if shift > 0 { ParamVal::BufFrom(idx, shift) } else { ParamVal::Buf(idx) }));
                };
                push_in("p_q", &qs, 0);
                push_in("p_k", &ks, 0);
                push_in("p_v", &vs, 0);
                push_in("p_do", &d_o, 0);
                push_in("p_h_states", &h_prev_all, pad);
                if has_state_out {
                    push_in("p_dh_final", &dh_final, pad);
                }
                if !matches!(decay, DecayKind::None) {
                    push_in("p_g", &gs, 0);
                }
                if delta_rule {
                    push_in("p_beta", &betas, 0);
                }
                push_in("p_skip", &skips, 0);

                let mut out_slots: Vec<(usize, usize)> = Vec::new();
                let mut push_out = |name: &'static str, len: usize, shift: usize| {
                    let idx = bufs.len();
                    bufs.push(vec![0u8; shift + len * 4]);
                    params.push((name, if shift > 0 { ParamVal::BufFrom(idx, shift) } else { ParamVal::Buf(idx) }));
                    out_slots.push((idx, shift));
                };
                push_out("p_dq", bh * steps * dk, 0);
                push_out("p_dk", bh * steps * dk, 0);
                push_out("p_dv", bh * steps * dv, 0);
                push_out("p_dh", bh * dk * dv, pad);
                if !matches!(decay, DecayKind::None) {
                    push_out("p_dg", g_len, 0);
                }
                if delta_rule {
                    push_out("p_dbeta", bh * steps, 0);
                }
                push_out("p_dskip", bh, 0);
                params.push(("p_bh", ParamVal::U32(bh as u32)));
                params.push(("p_seq", ParamVal::U32(steps as u32)));

                let res = run_ptx_grid(&bwd_k.ptx_text, [bh as u32, 1], bwd_k.threads_per_block, bwd_k.smem_bytes, &params, bufs);
                out_slots.into_iter().map(|(idx, shift)| read_f32s(&res.buffers[idx][shift..])).collect()
            };

            let aligned = exec(0);
            let shifted = exec(4);
            for (k, (a, s)) in aligned.iter().zip(&shifted).enumerate() {
                assert_eq!(a.len(), s.len());
                for (i, (&av, &sv)) in a.iter().zip(s).enumerate() {
                    assert_eq!(
                        av.to_bits(),
                        sv.to_bits(),
                        "dk={dk} dv={dv} delta={delta_rule} out[{k}][{i}] aligned={av} != shifted={sv}"
                    );
                }
            }

            let eps = 1e-6f64;
            let (got_dq, got_dk, got_dv, got_dh0, got_dg) = (&aligned[0], &aligned[1], &aligned[2], &aligned[3], &aligned[4]);
            let check_fd = |name: &str, got: &[f32], indices: &[usize], f: &dyn Fn(usize, f64) -> f64| {
                for &idx in indices {
                    let fd = (f(idx, eps) - f(idx, -eps)) / (2.0 * eps);
                    assert!(
                        (f64::from(got[idx]) - fd).abs() < 5e-4,
                        "dk={dk} dv={dv} delta={delta_rule} {name}[{idx}]={} fd={fd}",
                        got[idx]
                    );
                }
            };
            let bump = |base: &[f64], idx: usize, d: f64| {
                let mut v = base.to_vec();
                v[idx] += d;
                v
            };
            check_fd("dQ", got_dq, &[0, dk - 1, bh * steps * dk - 1], &|i, d| eval_loss(&bump(&qf, i, d), &kf, &vf, &gf, &bf, &skf, &h0f).1);
            check_fd("dK", got_dk, &[0, dk - 1, bh * steps * dk - 1], &|i, d| eval_loss(&qf, &bump(&kf, i, d), &vf, &gf, &bf, &skf, &h0f).1);
            check_fd("dV", got_dv, &[0, dv - 1, bh * steps * dv - 1], &|i, d| eval_loss(&qf, &kf, &bump(&vf, i, d), &gf, &bf, &skf, &h0f).1);
            check_fd("dG", got_dg, &[0, g_len - 1], &|i, d| eval_loss(&qf, &kf, &vf, &bump(&gf, i, d), &bf, &skf, &h0f).1);
            check_fd("dH0", got_dh0, &[0, dv - 1, bh * dk * dv - 1], &|i, d| eval_loss(&qf, &kf, &vf, &gf, &bf, &skf, &bump(&h0f, i, d)).1);
            if delta_rule {
                check_fd("dBeta", &aligned[5], &[0, bh * steps - 1], &|i, d| eval_loss(&qf, &kf, &vf, &gf, &bump(&bf, i, d), &skf, &h0f).1);
            }
            let got_dskip = aligned.last().unwrap();
            assert_eq!(got_dskip.len(), heads);
            for (h_idx, &got) in got_dskip.iter().enumerate() {
                let fd = (eval_loss(&qf, &kf, &vf, &gf, &bf, &bump(&skf, h_idx, eps), &h0f).1
                    - eval_loss(&qf, &kf, &vf, &gf, &bf, &bump(&skf, h_idx, -eps), &h0f).1)
                    / (2.0 * eps);
                assert!((f64::from(got) - fd).abs() < 5e-4, "dSkip[{h_idx}]={got} fd={fd}");
            }
        };

        run_case(8, 8, DecayKind::PerKeyDim, true, true);
        run_case(8, 8, DecayKind::PerKeyDim, false, false);
        run_case(8, 8, DecayKind::PerHead, false, false);
        run_case(5, 4, DecayKind::PerKeyDim, true, false);
        run_case(4, 1, DecayKind::PerHead, false, false);
    }
}
