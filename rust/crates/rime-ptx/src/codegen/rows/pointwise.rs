//! Stage 4 Pointwise, SwiGLU (apart & zero-copy packed), LoopRes+/mHC stream norms & mixes,
//! register/SMEM-checkpointed Sinkhorn, and LoopRes+ MixedSources depth-read PTX emitters.

use rime_schedule::ir::LaunchVariant;
use rime_schedule::tile_graph::{RowOutputKind, TiledProgram, build_tiled_row_program};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    emit_tiled_row_program_kernel, hook_dtype_to_scalar, io_to_hook_dtype, plan_tiled_row_program,
};
use crate::codegen::hooks::emit::col_vector_sides;
use crate::codegen::hooks::{
    Axis, Binary, Builder, Compare, Dtype, Extent, HookError, Index, Logic, Program, Unary, Value,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    CollapsedHookOut, CollapsedHooks, OUTPUT_REG, RowAbiTables, RowHookRole, RowHookSite,
    check_param_budget, declare_collapsed_cotangent_outputs, declare_formed_sides_anchoring_cols,
    declare_sides, emit_load_output_ptrs, emit_load_side_ptrs, emit_pack_hook_out_elem,
    emit_program_at, emit_program_preloaded_at, emit_scalar_store_packed_b32,
    emit_store_parted_output, emit_store_row_output, emit_store_rowsum_output, emit_vec_store_b32,
    hook_out_io_dtype, hooks_symbol_tag_with_epilogue, validate_collapsed_hooks,
};
use crate::codegen::rows::plan::{
    MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec, RowLaunchPlan,
    RowSpecError, SinkhornPlan, SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec,
    validate_mhc_collapsed_spec, validate_mhc_stream_mix_spec, validate_mixed_sources_spec,
    validate_sinkhorn_spec, validate_swiglu_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, RESULTS, ReduceOp, emit_b32_global_store_from_f32,
    emit_block_reduce_f32, emit_block_reduce_f32_batch, emit_or_aligned_ptr, emit_pack_b32_pair,
    emit_results_store, emit_round_to_io_f32, emit_row_exit, emit_scalar_load_to_f32,
    emit_scalar_store_from_f32, emit_smem_scalar_load_to_f32, emit_smem_scalar_store_from_f32,
    emit_unpack_b32_pair, emit_v2_global_load_to_f32, emit_v2_global_store_from_f32,
    emit_v4_global_load_to_f32, emit_v4_global_store_from_f32, emit_v4_smem_load_to_f32,
    emit_v4_smem_store_from_f32, emit_vec_global_load_matching, emit_vec_global_store_matching,
    finalize_planned_row_kernel,
    finalize_planned_row_kernel_turning, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
    results_per_store, row_legalize_dtype, row_target_min_cta_per_sm,
};

/// Hardware-derived zero-spill register target for register-tiled `MhcStreamMix` (`S <= 4`):
/// - Forward 16-bit branch on 2048-thread datacenter SMs (`sm_80..sm_103a`) fits in `64` regs
///   (`4` CTAs/SM = 50% occ at 256t).
/// - Backward with `F32` branch carries 8 FP32 branch + 8 FP32 `dbranch` values (`96` regs).
/// - Backward 16-bit branch, `F32`-branch forward, and 1536-thread SMs (`sm_86`/`sm_89`/`sm_120a`,
///   where `3` CTAs/SM at 256t already hits 50% occ) target `80` regs (`3` CTAs/SM).
pub(crate) fn mhc_stream_mix_target_regs(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> u32 {
    if opts.emit_param_grads {
        if matches!(spec.kind, StreamMixKind::MemoryBlend) && spec.streams >= 4 {
            144
        } else if matches!(spec.kind, StreamMixKind::MemoryBlend)
            || spec.branch_dtype == ReductionIoDType::F32
        {
            128
        } else {
            96
        }
    } else if !spec.backward
        && spec.branch_dtype != ReductionIoDType::F32
        && facts.resident_threads >= 2048
    {
        64
    } else if spec.backward && spec.branch_dtype == ReductionIoDType::F32 {
        96
    } else {
        80
    }
}

/// Bank-conflict-free SMEM row stride for the `[S, S]` mixing matrix (and `pg_in_smem` `[S, S]`
/// gradient accumulator): pads even `S > 4` to an odd stride (`S + 1`, `gcd(stride, 32) == 1`)
/// whenever column-strided transpose or tiled param-grad accesses are active, while keeping
/// `S <= 4` and default broadcast-only kernels bit-identical.
pub(crate) const fn mhc_mix_smem_stride(streams: u32, opts: MhcStreamMixOptions) -> u32 {
    if streams > 4 && streams.is_multiple_of(2) && (opts.transpose_mix || opts.emit_param_grads) {
        streams + 1
    } else {
        streams
    }
}

/// Unified launch, SMEM layout, and register-budget plan for `MhcStreamMix`, shared between
/// `pointwise.rs` (planning + PTX emission) and `cost.rs` (occupancy + work pricing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MhcStreamMixLaunch {
    pub plan: RowLaunchPlan,
    /// Bank-conflict-free row stride in FP32 elements for SMEM `mix` and `pg_in_smem` `dmix`.
    pub mix_stride: u32,
    pub red_off: u32,
    /// Byte offset of the staged `[2*S + 1, k_stride]` FP32 tile (`S > 4 && emit_param_grads`).
    pub tile_off: u32,
    /// Number of columns staged per CTA tile for `S > 4 && emit_param_grads` (`0` otherwise).
    pub k_tile: u32,
    /// Odd bank-conflict-free row stride (`k_tile | 1`) in FP32 elements for staged `dout`/`lanes`.
    pub k_stride: u32,
    pub live_regs: u32,
}

/// Derives the complete `MhcStreamMix` launch plan (unpinned warp selection when
/// `threads_per_block == 0`, full SMEM layout including padded mix/grad/tile scratch, live-register
/// target, and occupancy-accurate `min_cta_per_sm`) from hardware `facts`.
pub(crate) fn plan_mhc_stream_mix_launch(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<MhcStreamMixLaunch, RowSpecError> {
    if (opts.emit_squares && spec.backward) || (opts.emit_param_grads && !spec.backward) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let s_cnt = spec.streams;
    let mix_stride = mhc_mix_smem_stride(s_cnt, opts);
    let mix_elems = s_cnt
        .checked_mul(mix_stride)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    let stage_smem_bytes = mix_elems
        .checked_add(s_cnt)
        .and_then(|f| f.checked_mul(4))
        .and_then(|b| crate::codegen::ir::checked_align_up(b, 128))
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    let vec_elems = mhc_stream_mix_vec_elems_with_options(spec, opts);
    let try_tpb = |tpb: u32| -> Result<MhcStreamMixLaunch, RowSpecError> {
        let mut plan = validate_mhc_stream_mix_spec(
            MhcStreamMixSpec { threads_per_block: tpb, ..spec },
            facts,
        )?;
        if stage_smem_bytes > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        plan.stage_smem_bytes = stage_smem_bytes;
        let live_regs = if s_cnt <= 4 && vec_elems > 1 && plan.threads_per_block <= 512 {
            mhc_stream_mix_target_regs(spec, opts, facts)
        } else if s_cnt <= 4 {
            if opts.emit_param_grads {
                mhc_stream_mix_target_regs(spec, opts, facts)
            } else {
                s_cnt * 4 + 36
            }
        } else if opts.emit_param_grads {
            72
        } else if s_cnt <= 8 {
            s_cnt * 4 + 32
        } else {
            40
        };
        let red_off = crate::codegen::ir::checked_align_up(plan.stage_smem_bytes, 16)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        let (total_smem, tile_off, k_tile, k_stride) = if opts.emit_squares {
            let total = red_off
                .checked_add(plan.reduce_scratch_bytes)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            if total > facts.max_smem_bytes {
                return Err(RowSpecError::SmemBudgetInsufficient);
            }
            (total, 0, 0, 0)
        } else if opts.emit_param_grads && s_cnt <= 4 {
            let grad_count = s_cnt
                .checked_mul(s_cnt)
                .and_then(|ss| ss.checked_add(s_cnt))
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            let red_bytes = plan
                .warps_per_block
                .checked_mul(grad_count)
                .and_then(|n| n.checked_mul(4))
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            let total = red_off
                .checked_add(red_bytes)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            if total > facts.max_smem_bytes {
                return Err(RowSpecError::SmemBudgetInsufficient);
            }
            (total, 0, 0, 0)
        } else if opts.emit_param_grads {
            let grad_smem_elems = mix_elems
                .checked_add(s_cnt)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            let grad_bytes = grad_smem_elems
                .checked_mul(4)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            let grad_end = red_off
                .checked_add(grad_bytes)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            let tile_off = crate::codegen::ir::checked_align_up(grad_end, 16)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?;
            // Pad staged `dout` and `lanes` rows to an odd stride (`k | 1`, gcd(stride, 32) == 1)
            // so concurrent warp reads across distinct streams hit 32 distinct SMEM banks.
            let fit_smem = |k: u32| -> Option<(u32, u32)> {
                if k > plan.threads_per_block {
                    return None;
                }
                let k_stride = k | 1;
                let tile_bytes = s_cnt
                    .checked_mul(2)?
                    .checked_mul(k_stride)?
                    .checked_add(k)?
                    .checked_mul(4)?;
                let total = tile_off.checked_add(tile_bytes)?;
                (total <= facts.max_smem_bytes).then_some((total, k_stride))
            };
            let (chosen_k, chosen_stride, chosen_smem) = if let Some((smem_32, st_32)) = fit_smem(32) {
                let cta_32 = row_target_min_cta_per_sm(
                    plan.threads_per_block,
                    smem_32,
                    live_regs,
                    1,
                    facts,
                );
                if let Some((smem_64, st_64)) = fit_smem(64)
                    && row_target_min_cta_per_sm(
                        plan.threads_per_block,
                        smem_64,
                        live_regs,
                        1,
                        facts,
                    ) >= cta_32
                {
                    (64, st_64, smem_64)
                } else {
                    (32, st_32, smem_32)
                }
            } else {
                [16u32, 8, 4, 2, 1]
                    .into_iter()
                    .find_map(|k| fit_smem(k).map(|(smem, st)| (k, st, smem)))
                    .ok_or(RowSpecError::SmemBudgetInsufficient)?
            };
            (chosen_smem, tile_off, chosen_k, chosen_stride)
        } else {
            (plan.stage_smem_bytes, 0, 0, 0)
        };
        plan.total_smem_bytes = total_smem;
        let max_resident = row_target_min_cta_per_sm(
            plan.threads_per_block,
            total_smem,
            live_regs,
            1,
            facts,
        );
        if vec_elems > 1 && s_cnt <= 4 && plan.threads_per_block <= 512 {
            plan.min_cta_per_sm = max_resident;
        } else {
            plan.min_cta_per_sm = plan.min_cta_per_sm.min(max_resident);
        }
        Ok(MhcStreamMixLaunch { plan, mix_stride, red_off, tile_off, k_tile, k_stride, live_regs })
    };
    if spec.threads_per_block != 0 {
        return try_tpb(spec.threads_per_block);
    }
    let mut last_err = RowSpecError::SmemBudgetInsufficient;
    for tpb in [128u32, 64, 32] {
        match try_tpb(tpb) {
            Ok(launch) => return Ok(launch),
            Err(RowSpecError::SmemBudgetInsufficient) => last_err = RowSpecError::SmemBudgetInsufficient,
            Err(e) => return Err(e),
        }
    }
    Err(last_err)
}
use crate::codegen::tma::BufferDType;

/// Builds the canonical `hooks::Program` for SwiGLU (apart or zero-copy packed `[R, 2*H]`, forward
/// or backward, mixed or uniform IO dtypes, fast or range-protected accurate `twice_scaled`).
fn swiglu_hooks_program(spec: SwigluSpec) -> Result<Program, HookError> {
    let gate_dt = io_to_hook_dtype(spec.io_dtype);
    let up_dt = io_to_hook_dtype(spec.up_dtype);
    let out_dt = io_to_hook_dtype(spec.out_dtype());
    let packed = matches!(spec.layout, SwigluLayout::Packed);
    let mixed = spec.is_mixed();
    let mut b = Builder::new(0);
    let (g, u) = if packed {
        let s0 = b.declare(gate_dt, Index { group: false, row: Axis::EACH, col: Axis::Parts(2) })?;
        (b.entry(s0, 0)?, b.entry(s0, 1)?)
    } else {
        let g = b.side(gate_dt, Index::ELEMENT)?;
        let u = b.side(up_dt, Index::ELEMENT)?;
        (g, u)
    };
    if !spec.backward {
        let act_f32 = b.unary(Unary::Silu, g)?;
        let act = if gate_dt == Dtype::F32 { act_f32 } else { b.round(gate_dt, act_f32)? };
        let y = b.binary(Binary::Mul, act, u)?;
        b.output(y, out_dt)?;
        return b.finish();
    }
    let dy = b.side(out_dt, Index::ELEMENT)?;
    let zero = b.constant(0.0)?;
    let one = b.constant(1.0)?;
    let neg_inf = b.constant(f32::NEG_INFINITY)?;
    let pos_inf = b.constant(f32::INFINITY)?;
    let is_ninf = b.compare(Compare::Eq, g, neg_inf)?;
    let is_pinf = b.compare(Compare::Eq, g, pos_inf)?;
    let sig = b.unary(Unary::Sigmoid, g)?;
    let act_raw = b.binary(Binary::Mul, g, sig)?;
    let act_f32 = b.select(is_ninf, zero, act_raw)?;
    let slope = if spec.accurate {
        // Accurate `s(x) * (1 + x * s(-x))` with `±inf` guards preventing `inf * 0` NaN.
        let neg_g = b.unary(Unary::Neg, g)?;
        let sig_neg = b.unary(Unary::Sigmoid, neg_g)?;
        let x_sn_raw = b.binary(Binary::Mul, g, sig_neg)?;
        let x_sn = b.select(is_pinf, zero, x_sn_raw)?;
        let term = b.binary(Binary::Add, one, x_sn)?;
        let raw_slope = b.binary(Binary::Mul, sig, term)?;
        b.select(is_ninf, zero, raw_slope)?
    } else {
        let one_m_sig = b.binary(Binary::Sub, one, sig)?;
        let x_oms = b.binary(Binary::Mul, g, one_m_sig)?;
        let term = b.binary(Binary::Add, one, x_oms)?;
        let raw_slope = b.binary(Binary::Mul, sig, term)?;
        let no_ninf = b.select(is_ninf, zero, raw_slope)?;
        b.select(is_pinf, one, no_ninf)?
    };
    let dgate = if spec.accurate {
        // Range-protected `twice_scaled(dy, up, slope)` avoiding both overflow and subnormal underflow.
        let tiny = b.constant_bits(0x0080_0000)?;
        let is_normal = |b: &mut Builder, v: Value| -> Result<Value, HookError> {
            let av = b.unary(Unary::Abs, v)?;
            let lt_inf = b.compare(Compare::Lt, av, pos_inf)?;
            let ge_tiny = b.compare(Compare::Ge, av, tiny)?;
            b.logic(Logic::And, lt_inf, ge_tiny)
        };
        let dy_u = b.binary(Binary::Mul, dy, u)?;
        let dy_eq0 = b.compare(Compare::Eq, dy, zero)?;
        let dy_u_norm = is_normal(&mut b, dy_u)?;
        let keep = b.logic(Logic::Or, dy_u_norm, dy_eq0)?;
        let first_rhs = b.select(keep, u, slope)?;
        let once = b.binary(Binary::Mul, dy, first_rhs)?;
        let scales = b.binary(Binary::Mul, u, slope)?;
        let once_norm = is_normal(&mut b, once)?;
        let once_bad = b.not(once_norm)?;
        let dy_nz = b.not(dy_eq0)?;
        let u_eq0 = b.compare(Compare::Eq, u, zero)?;
        let sc_norm = is_normal(&mut b, scales)?;
        let sc_ok = b.logic(Logic::Or, sc_norm, u_eq0)?;
        let j0 = b.logic(Logic::And, once_bad, dy_nz)?;
        let join = b.logic(Logic::And, j0, sc_ok)?;
        let lhs = b.select(join, dy, once)?;
        let rhs_nojoin = b.select(keep, slope, u)?;
        let rhs = b.select(join, scales, rhs_nojoin)?;
        b.binary(Binary::Mul, lhs, rhs)?
    } else {
        let dy_u = b.binary(Binary::Mul, dy, u)?;
        b.binary(Binary::Mul, dy_u, slope)?
    };
    let act_for_du = if mixed && gate_dt != Dtype::F32 {
        b.round(gate_dt, act_f32)?
    } else {
        act_f32
    };
    let dup = b.binary(Binary::Mul, dy, act_for_du)?;
    b.output(dgate, gate_dt)?;
    b.output(dup, up_dt)?;
    b.finish()
}

fn build_swiglu_tiled_program(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    crate::codegen::cute::schedule::rows::check_row_facts(spec.target_sm, facts)?;
    let plan = validate_swiglu_spec(spec, facts)?;
    let program = swiglu_hooks_program(spec).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let packed = matches!(spec.layout, SwigluLayout::Packed);
    let stride = plan.threads_per_block;
    let dtype_tag = if spec.is_mixed() {
        format!("{}_{}", spec.io_dtype.tag(), spec.up_dtype.tag())
    } else {
        spec.io_dtype.tag().to_string()
    };
    let spec_key = format!(
        "rime_rows_swiglu_{}_{}_{}_t{stride}_{}{}_{}",
        if packed { "packed" } else { "apart" },
        if spec.backward { "bwd" } else { "fwd" },
        dtype_tag,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_swiglu_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            dtype_tag
        ),
        &spec_key,
    );
    let input_dtypes: Vec<_> = program
        .sides()
        .iter()
        .map(|s| hook_dtype_to_scalar(s.dtype))
        .collect();
    let gate_s = hook_dtype_to_scalar(io_to_hook_dtype(spec.io_dtype));
    let up_s = hook_dtype_to_scalar(io_to_hook_dtype(spec.up_dtype));
    let out_s = hook_dtype_to_scalar(io_to_hook_dtype(spec.out_dtype()));
    let outputs = match (packed, spec.backward) {
        (false, false) | (true, false) => vec![(out_s, RowOutputKind::Row)],
        (false, true) => vec![(gate_s, RowOutputKind::Row), (up_s, RowOutputKind::Row)],
        (true, true) => vec![(gate_s, RowOutputKind::Parted { parts: 2 })],
    };
    let variant = if spec.backward { LaunchVariant::Backward } else { LaunchVariant::Main };
    build_tiled_row_program(
        kernel_name, variant, stride, plan.min_cta_per_sm, spec.row_width_hint,
        spec.accurate, spec.uses_pdl, program.canonical(), &input_dtypes, &outputs, 0,
    )
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Emits vectorized Stage 4 SwiGLU kernel through the unified `TiledProgram` row lowerer.
pub fn emit_swiglu_ptx(spec: SwigluSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_swiglu_ptx_with_facts(spec, facts)
}

/// Plans a Stage 4 SwiGLU kernel without emitting PTX or auditing.
pub fn plan_swiglu_with_facts(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_swiglu_tiled_program(spec, facts)?;
    plan_tiled_row_program(&tiled, facts)
}

pub fn emit_swiglu_ptx_with_facts(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_swiglu_tiled_program(spec, facts)?;
    emit_tiled_row_program_kernel(&tiled, Emitter::Swiglu, facts)
}

/// Emits fused LoopRes+/mHC collapsed-stream RMSNorm kernel (forward or backward):
/// collapses `S` streams `[R, S*D]` with per-row weights `pre[R, S]` into `read[R, D]` and
/// normalizes in one pass (SMEM-staged `read`); backward computes `dstreams`, `dpre`, and
/// persistent `dw_partials` in one pass.
pub fn emit_mhc_collapsed_norm_ptx(
    spec: MhcCollapsedNormSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_collapsed_norm_ptx_with_facts(spec, facts)
}

/// Mixed-dtype and norm-order options extending [`MhcCollapsedNormSpec`] without changing its
/// Aeneas-extracted hardware plan struct (`out_dtype` for `y`/`dy`, `weight_dtype` for `w`,
/// `weight_first`, and `inverse_rounded`, matching [`super::norm::RowNormOperands`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MhcCollapsedOptions {
    /// Forward `y` / backward `dy` storage dtype (`None` defaults to `spec.io_dtype`).
    pub out_dtype: Option<ReductionIoDType>,
    /// Norm weight `w` storage dtype (`None` defaults to `spec.io_dtype`).
    pub weight_dtype: Option<ReductionIoDType>,
    /// Multiply `read * w` before `* inv` when `!after_cast`.
    pub weight_first: bool,
    /// Round `inv` (and backward direct/correction terms) to `out_dtype`.
    pub inverse_rounded: bool,
}

impl MhcCollapsedOptions {
    pub const fn out_dtype(self, spec: MhcCollapsedNormSpec) -> ReductionIoDType {
        match self.out_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }

    pub const fn weight_dtype(self, spec: MhcCollapsedNormSpec) -> ReductionIoDType {
        match self.weight_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }
}

/// Shared layout decision: elements processed per thread per vector step in `MhcCollapsedNorm`.
pub(crate) const fn mhc_collapsed_vec_elems(spec: MhcCollapsedNormSpec) -> u32 {
    if spec.backward {
        if spec.streams > 8 {
            1
        } else if spec.streams > 4 {
            4
        } else {
            16 / spec.io_dtype.element_bytes()
        }
    } else {
        16 / spec.io_dtype.element_bytes()
    }
}

/// Shared layout decision: elements processed per thread per vector step in `MhcStreamMix`.
pub(crate) const fn mhc_stream_mix_vec_elems(spec: MhcStreamMixSpec) -> u32 {
    if spec.streams <= 4 {
        16 / spec.io_dtype.element_bytes()
    } else if spec.streams <= 8 {
        4
    } else {
        1
    }
}

/// Shared layout decision including [`MhcStreamMixOptions`]: `emit_param_grads` keeps `S <= 4`
/// (`<= 20` FP32 accumulators) on the register-tiled vector path and uses the warp-shuffle SMEM
/// accumulator path for `S > 4` without register spilling.
pub(crate) const fn mhc_stream_mix_vec_elems_with_options(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
) -> u32 {
    if opts.emit_param_grads && spec.streams > 4 {
        1
    } else {
        mhc_stream_mix_vec_elems(spec)
    }
}

/// Single source of truth for `MhcCollapsedNorm` pre-epilogue value (`y_pre`) shared across
/// forward/backward vector and scalar paths so `weight_first` rounding agrees bit-for-bit.
fn emit_mhc_preact_f32(
    body: &mut Vec<String>,
    dst: &str,
    read_reg: &str,
    w_reg: Option<&str>,
    opts: MhcCollapsedOptions,
    spec: MhcCollapsedNormSpec,
    has_epilogue: bool,
) {
    let out_dtype = opts.out_dtype(spec);
    if let Some(wr) = w_reg {
        if opts.weight_first && !spec.after_cast {
            body.push(format!("mul.f32 {dst}, {read_reg}, {wr};"));
            body.push(format!("mul.f32 {dst}, {dst}, %f_mult;"));
        } else {
            body.push(format!("mul.f32 {dst}, {read_reg}, %f_mult;"));
            if spec.after_cast {
                emit_round_to_io_f32(body, dst, out_dtype);
            }
            body.push(format!("mul.f32 {dst}, {dst}, {wr};"));
        }
    } else {
        body.push(format!("mul.f32 {dst}, {read_reg}, %f_mult;"));
        if spec.after_cast && !has_epilogue {
            emit_round_to_io_f32(body, dst, out_dtype);
        }
    }
}

fn plan_mhc_collapsed_norm_inner(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, u32, u32, u32, PlannedRowKernel), RowSpecError> {
    let mut plan = validate_mhc_collapsed_spec(spec, facts)?;
    let s_cnt = spec.streams;
    validate_collapsed_hooks(hooks, s_cnt, spec.backward, facts)?;
    let s_u16 = u16::try_from(s_cnt).map_err(|_| RowSpecError::InvalidStreamCount)?;
    let has_bwd_hooks = spec.backward && (hooks.formed.is_some() || hooks.cotangent.is_some());
    if has_bwd_hooks {
        let num_rowsums = hooks.cotangent.map_or(0u32, |(_, outs)| {
            outs.iter()
                .filter(|o| matches!(o, CollapsedHookOut::RowSums(_)))
                .count() as u32
        });
        let extra_regs = (2u32 + num_rowsums)
            .checked_mul(s_cnt)
            .and_then(|v| v.checked_add(48))
            .ok_or(RowSpecError::InvalidStreamCount)?;
        if extra_regs > facts.thread_registers {
            return Err(RowSpecError::InvalidStreamCount);
        }
        // Vectorized backward (`S <= 8`) with `formed`/`cotangent` hooks holds `S` stream vectors +
        // hook/reduction live state; derive auto-thread cap and `min_cta_per_sm` directly from
        // `facts.block_registers` so `sm_80..sm_120a` stay zero-spill (e.g. `256t` 4-stream needs
        // `min_cta_per_sm = 1` for a 255-reg budget instead of `2` CTAs -> 128-reg spill on sm_80).
        let vec_bwd_regs = if s_cnt <= 8 {
            96u32.saturating_add(s_cnt.saturating_mul(24)).min(facts.thread_registers)
        } else {
            extra_regs
        };
        if spec.threads_per_block == 0
            && facts.block_registers / plan.threads_per_block.max(1) < vec_bwd_regs
        {
            let max_threads = ((facts.block_registers / vec_bwd_regs.max(1)) / 32 * 32).max(32);
            plan = validate_mhc_collapsed_spec(
                MhcCollapsedNormSpec { threads_per_block: max_threads, ..spec },
                facts,
            )?;
        }
        if plan.min_cta_per_sm > 1
            && facts.block_registers / plan.threads_per_block.saturating_mul(2).max(1) < vec_bwd_regs
        {
            plan.min_cta_per_sm = 1;
        }
    }

    let out_dtype = opts.out_dtype(spec);
    let weight_dtype = opts.weight_dtype(spec);
    let pre_smem_off = plan.reduce_scratch_bytes;
    let pre_smem_bytes = align_up(s_cnt * 4, 128);
    let stage_off = pre_smem_off + pre_smem_bytes;
    let stage_cap = plan.stage_smem_bytes.saturating_sub(pre_smem_bytes);
    let final_smem = plan.total_smem_bytes;

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(out_dtype));
    let weight_mask = dtype_bit(io_to_buffer_dtype(weight_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;

    let mut params = Vec::new();
    let mut arg_specs = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut ret_specs = Vec::new();

    let (rows_ext, cols_ext, io_anchor_arg): (Extent, Extent, Option<u8>) = if let Some(formed) = hooks.formed {
        params.push(PtxParam { name: "p_pre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        let r_ext = Extent::of(0, 0);
        if spec.backward {
            params.push(PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(1));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: out_mask,
                rank: Some(2),
                dims: [r_ext.whole(), d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            let anchor = (out_dtype == spec.io_dtype).then_some(1);
            (r_ext, Extent::of(1, 1), anchor)
        } else if spec.has_weight {
            params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(1));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: weight_mask,
                rank: Some(1),
                dims: [d_any, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            let anchor = (weight_dtype == spec.io_dtype).then_some(1);
            (r_ext, Extent::of(1, 0), anchor)
        } else {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            let c_ext = declare_formed_sides_anchoring_cols(
                &mut tables,
                formed,
                r_ext,
            )?;
            (r_ext, c_ext, None)
        }
    } else {
        params.push(PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        params.push(PtxParam { name: "p_pre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(1));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        (Extent::of(0, 0), Extent::divided(0, 1, s_u16), Some(0))
    };

    let eq_r = rows_ext.whole();
    let eq_c = cols_ext.whole();
    let eq_sd = cols_ext.parts(s_u16).ok_or(RowSpecError::InvalidStreamCount)?;
    let out_same = (out_dtype == spec.io_dtype).then_some(io_anchor_arg).flatten();
    let w_same = (weight_dtype == spec.io_dtype).then_some(io_anchor_arg).flatten();

    if spec.backward {
        if hooks.formed.is_none() {
            params.push(PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: out_same });
        }
        params.push(PtxParam { name: "p_msq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });

        if spec.has_weight {
            params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: weight_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: w_same });
        }
        if spec.has_read_cotangent {
            params.push(PtxParam { name: "p_dread".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: io_anchor_arg });
        }
    } else if spec.has_weight && hooks.formed.is_none() {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: weight_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: w_same });
    }

    // Declare formed-input side operands if not already declared as the forward column anchor.
    if let Some(fp) = hooks.formed
        && (spec.backward || spec.has_weight)
    {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, fp, RowHookRole::Formed, rows_ext, cols_ext)?;
    }
    if let Some((cot_prog, _)) = hooks.cotangent {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, cot_prog, RowHookRole::Cotangent, rows_ext, cols_ext)?;
    }
    if let Some(ep) = hooks.epilogue {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, ep, RowHookRole::Epilogue, rows_ext, cols_ext)?;
    }

    let mut dw_ret_idx: Option<u8> = None;
    if spec.backward {
        if hooks.cotangent.is_none() {
            params.push(PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: io_anchor_arg });
        }
        params.push(PtxParam { name: "p_dpre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None });

        if spec.has_weight {
            let idx = ret_specs.len() as u8;
            dw_ret_idx = Some(idx);
            params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(idx));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, eq_c, d_any, d_any, d_any], same_dtype_as_arg: None });
        }
        if let Some((_, outs)) = hooks.cotangent {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_collapsed_cotangent_outputs(&mut tables, outs, s_cnt, rows_ext, cols_ext)?;
        }
        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim },
            if cols_ext.div == 1 {
                ScalarParamRule::EqArgDim { arg: cols_ext.arg, dim: cols_ext.dim }
            } else {
                ScalarParamRule::EqArgDiv { arg: cols_ext.arg, dim: cols_ext.dim, div: u32::from(cols_ext.div) }
            },
        ]);
    } else {
        params.push(PtxParam { name: "p_y".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: out_same });

        params.push(PtxParam { name: "p_read".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: io_anchor_arg });

        params.push(PtxParam { name: "p_msq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(2));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });

        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32, FormalParamRole::ScalarF32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim },
            if cols_ext.div == 1 {
                ScalarParamRule::EqArgDim { arg: cols_ext.arg, dim: cols_ext.dim }
            } else {
                ScalarParamRule::EqArgDiv { arg: cols_ext.arg, dim: cols_ext.dim, div: u32::from(cols_ext.div) }
            },
            ScalarParamRule::Any,
        ]);
    }
    check_param_budget(params.len())?;

    let grid0 = match dw_ret_idx {
        Some(ret_idx) => GridDimRule::EqRetDim { ret: ret_idx, dim: 0 },
        None => GridDimRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim },
    };
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: final_smem,
    });
    let legalize_dtype = row_legalize_dtype(
        spec.io_dtype,
        &[out_dtype, if spec.has_weight { weight_dtype } else { spec.io_dtype }],
    );
    let planned = plan_row_kernel(
        spec.target_sm,
        legalize_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, pre_smem_off, stage_off, stage_cap, planned))
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel without emitting PTX or auditing.
pub fn plan_mhc_collapsed_norm_with_facts(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_collapsed_norm_with_options(spec, MhcCollapsedOptions::default(), CollapsedHooks::default(), facts)
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel with optional `formed` prologue and/or
/// `cotangent` consumer hook without emitting PTX or auditing.
pub fn plan_mhc_collapsed_norm_hooked(
    spec: MhcCollapsedNormSpec,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_collapsed_norm_with_options(spec, MhcCollapsedOptions::default(), hooks, facts)
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel with mixed dtypes, norm-order flags, and hooks.
pub fn plan_mhc_collapsed_norm_with_options(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_collapsed_norm_inner(spec, opts, hooks, facts).map(|(_, _, _, _, planned)| planned)
}

pub fn emit_mhc_collapsed_norm_ptx_with_facts(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mhc_collapsed_norm_ptx_with_options(spec, MhcCollapsedOptions::default(), CollapsedHooks::default(), facts)
}

/// Emits a certified Stage 4 collapsed-stream RMSNorm kernel with optional `formed` input prologue
/// (`lanes == 0`, `outputs == streams`, omitting `p_streams`) and/or backward `cotangent` consumer
/// hook (`lanes == streams`, omitting `p_dstreams` and writing declared `Row`/`Parted`/`RowSums`
/// outputs).
pub fn emit_mhc_collapsed_norm_ptx_hooked(
    spec: MhcCollapsedNormSpec,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mhc_collapsed_norm_ptx_with_options(spec, MhcCollapsedOptions::default(), hooks, facts)
}

/// Emits a certified Stage 4 collapsed-stream RMSNorm kernel with mixed `out_dtype`/`weight_dtype`,
/// `weight_first`/`inverse_rounded`, and optional `formed`/`cotangent`/`epilogue` hooks.
pub fn emit_mhc_collapsed_norm_ptx_with_options(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, pre_smem_off, stage_off, stage_cap, planned) =
        plan_mhc_collapsed_norm_inner(spec, opts, hooks, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let out_dtype = opts.out_dtype(spec);
    let weight_dtype = opts.weight_dtype(spec);
    let elem_bytes = spec.io_dtype.element_bytes();
    let out_bytes = out_dtype.element_bytes();
    let w_bytes = weight_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;
    let cot_outs_slice = hooks.cotangent.map_or(&[][..], |(_, outs)| outs);
    let hook_tag = hooks_symbol_tag_with_epilogue(
        hooks.formed,
        hooks.cotangent.map(|(p, _)| p),
        hooks.epilogue,
        cot_outs_slice,
    );
    let mut opt_tag = String::new();
    if out_dtype != spec.io_dtype {
        opt_tag.push_str("_oy_");
        opt_tag.push_str(out_dtype.tag());
    }
    if spec.has_weight && weight_dtype != spec.io_dtype {
        opt_tag.push_str("_ow_");
        opt_tag.push_str(weight_dtype.tag());
    }
    if opts.inverse_rounded {
        opt_tag.push_str("_ir1");
    }
    if opts.weight_first {
        opt_tag.push_str("_wf1");
    }

    let spec_key = format!(
        "rime_rows_mhc_collapsed_{}_{}_s{}_w{}_off{}_ac{}_dr{}_t{}_{}{}{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        s_cnt,
        u8::from(spec.has_weight),
        u8::from(spec.weight_offset),
        u8::from(spec.after_cast),
        u8::from(spec.backward && spec.has_read_cotangent),
        stride,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        opt_tag,
        hook_tag,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_mhc_collapsed_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 LoopRes+/mHC collapsed-stream RMSNorm".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if hooks.formed.is_none() {
        body.push("ld.param.u64 %rd_st, [p_streams]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    }
    body.push("ld.param.u64 %rd_pre, [p_pre]; cvta.to.global.u64 %rd_pre, %rd_pre;".into());
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if spec.backward {
        body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
        body.push("ld.param.u64 %rd_msq, [p_msq]; cvta.to.global.u64 %rd_msq, %rd_msq;".into());
        if spec.has_read_cotangent {
            body.push("ld.param.u64 %rd_dread, [p_dread]; cvta.to.global.u64 %rd_dread, %rd_dread;".into());
        }
        if hooks.cotangent.is_none() {
            body.push("ld.param.u64 %rd_dst, [p_dstreams]; cvta.to.global.u64 %rd_dst, %rd_dst;".into());
        }
        body.push("ld.param.u64 %rd_dpre, [p_dpre]; cvta.to.global.u64 %rd_dpre, %rd_dpre;".into());
        if spec.has_weight {
            body.push("ld.param.u64 %rd_dw, [p_dw]; cvta.to.global.u64 %rd_dw, %rd_dw;".into());
        }
    } else {
        body.push("ld.param.u64 %rd_y, [p_y]; cvta.to.global.u64 %rd_y, %rd_y;".into());
        body.push("ld.param.u64 %rd_read, [p_read]; cvta.to.global.u64 %rd_read, %rd_read;".into());
        body.push("ld.param.u64 %rd_msq, [p_msq]; cvta.to.global.u64 %rd_msq, %rd_msq;".into());
        body.push("ld.param.f32 %f_eps, [p_eps];".into());
    }
    if let Some(fp) = hooks.formed {
        emit_load_side_ptrs(&mut body, fp.sides().len(), RowHookRole::Formed);
    }
    if let Some((cot_prog, outs)) = hooks.cotangent {
        emit_load_side_ptrs(&mut body, cot_prog.sides().len(), RowHookRole::Cotangent);
        emit_load_output_ptrs(&mut body, outs.len());
    }
    if let Some(ep) = hooks.epilogue {
        emit_load_side_ptrs(&mut body, ep.sides().len(), RowHookRole::Epilogue);
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_pre_base, %r_smem_base, {pre_smem_off};"));
    body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));

    let emit_collapse_col = |body: &mut Vec<String>, tag: &str, save_streams: bool| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("mov.f32 %f_val, 0f00000000;".into());
        if let Some(fp) = hooks.formed {
            let formed_regs = emit_program_at(
                body,
                fp,
                RowHookRole::Formed,
                &[],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            for (s, (s_reg, out_spec)) in formed_regs.iter().zip(fp.outputs()).enumerate() {
                crate::codegen::hooks::emit::emit_round(body, out_spec.dtype, s_reg, "%f_sv");
                if save_streams {
                    body.push(format!("mov.f32 %f_hsv{s}, %f_sv;"));
                }
                body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
                body.push("fma.rn.f32 %f_val, %f_ps, %f_sv, %f_val;".into());
            }
        } else if save_streams {
            for s in 0..s_cnt {
                body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
                if s == 0 {
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s};"));
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                }
                emit_scalar_load_to_f32(body, "%f_sv", "%rd_ptr", spec.io_dtype);
                body.push(format!("mov.f32 %f_hsv{s}, %f_sv;"));
                body.push("fma.rn.f32 %f_val, %f_ps, %f_sv, %f_val;".into());
            }
        } else {
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_{tag}_s:"));
            body.push(format!("setp.ge.u32 %p_sdone, %r_s, {s_cnt}; @%p_sdone bra L_{tag}_se;"));
            body.push("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_sv", "%rd_ptr", spec.io_dtype);
            body.push("fma.rn.f32 %f_val, %f_ps, %f_sv, %f_val;".into());
            body.push("add.u32 %r_s, %r_s, 1;".into());
            body.push(format!("bra L_{tag}_s;"));
            body.push(format!("L_{tag}_se:"));
        }
        emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
    };

    let vlen = (16 / elem_bytes) as usize;
    let col_shift = if elem_bytes == 4 { 2u32 } else { 1u32 };
    let vstride_bytes = stride * 16;
    let x_vec = ["%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7"];
    let t_vec = ["%f_t0", "%f_t1", "%f_t2", "%f_t3", "%f_t4", "%f_t5", "%f_t6", "%f_t7"];
    let dy_vec = ["%f_dy0", "%f_dy1", "%f_dy2", "%f_dy3", "%f_dy4", "%f_dy5", "%f_dy6", "%f_dy7"];
    let w_vec = ["%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7"];
    let dw_vec = ["%f_dw0", "%f_dw1", "%f_dw2", "%f_dw3", "%f_dw4", "%f_dw5", "%f_dw6", "%f_dw7"];
    let vlen_bwd = mhc_collapsed_vec_elems(spec) as usize;
    let vec_bwd_fast = spec.backward && vlen_bwd > 1;
    let vec_align = |elems: usize, bytes: u32| ((elems as u32) * bytes).min(16);
    // Derive per-output vectorized store groups from the launch's actual register budget. Each
    // slot drains every `drain_elems = min(16 / bytes, vlen_bwd)` elements (`<= 4` packed `.b32`
    // words, so widening `F32` outputs drain in 2 x 128-bit groups at half the register footprint).
    #[derive(Clone, Copy)]
    struct CotVecOut {
        slot_base: usize,
        dt: ReductionIoDType,
        drain_elems: u32,
        count: usize,
    }
    let num_rowsums = cot_outs_slice
        .iter()
        .filter(|o| matches!(o, CollapsedHookOut::RowSums(_)))
        .count() as u32;
    let mut cot_vec_plan: Vec<Option<CotVecOut>> = vec![None; cot_outs_slice.len()];
    let mut cot_vec_slots: Vec<(ReductionIoDType, u32)> = Vec::new();
    if vec_bwd_fast && hooks.cotangent.is_some() {
        let reg_budget = facts
            .block_registers
            .checked_div(plan.threads_per_block.saturating_mul(plan.min_cta_per_sm.max(1)))
            .map_or(facts.thread_registers, |b| b.min(facts.thread_registers));
        let live_base = 96u32
            .saturating_add(vlen_bwd as u32)
            .saturating_add((3u32 + num_rowsums).saturating_mul(s_cnt));
        let mut avail_regs = reg_budget.saturating_sub(live_base);
        for (out_idx, out) in cot_outs_slice.iter().enumerate() {
            let (d, count) = match *out {
                CollapsedHookOut::Row(d) => (d, 1usize),
                CollapsedHookOut::Parted(d) => (d, s_cnt as usize),
                CollapsedHookOut::RowSums(_) => continue,
            };
            let Some(dt) = hook_out_io_dtype(d) else { continue };
            let drain_elems = (16 / dt.element_bytes()).min(vlen_bwd as u32);
            let bytes = drain_elems * dt.element_bytes();
            if !matches!(bytes, 8 | 16) || !(vlen_bwd as u32).is_multiple_of(drain_elems) {
                continue;
            }
            let words = bytes / 4;
            let need_regs = (count as u32).saturating_mul(words + u32::from(dt != ReductionIoDType::F32));
            if need_regs > avail_regs {
                continue;
            }
            let slot_base = cot_vec_slots.len();
            cot_vec_slots.extend(std::iter::repeat_n((dt, words), count));
            cot_vec_plan[out_idx] = Some(CotVecOut { slot_base, dt, drain_elems, count });
            avail_regs -= need_regs;
        }
    }
    let has_cot_vec = !cot_vec_slots.is_empty();
    let emit_vec_formed_collapse =
        |body: &mut Vec<String>, fp: &crate::codegen::hooks::Program, dst_x: &[&str], save_streams: bool, tag: &str| {
            let vec_sides = col_vector_sides(fp, dst_x.len() as u32);
            let site = RowHookSite::standard(RowHookRole::Formed, "%r_hcol", spec.accurate);
            body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
            for (i, &xr) in dst_x.iter().enumerate() {
                if i > 0 {
                    body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                }
                let formed_regs = emit_program_preloaded_at(body, fp, site, &[], &vec_sides, i as u32, tag);
                for (s, (s_reg, out_spec)) in formed_regs.iter().zip(fp.outputs()).enumerate() {
                    let dst_reg = if save_streams { format!("%f_sv{s}_{i}") } else { "%f_sv".to_owned() };
                    crate::codegen::hooks::emit::emit_round(body, out_spec.dtype, s_reg, &dst_reg);
                    body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                    body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
                    body.push(format!("fma.rn.f32 {xr}, %f_ps, {dst_reg}, {xr};"));
                }
            }
        };

    if !spec.backward {
        body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        if stage_cap > 0 {
            let max_staged_cols = stage_cap / elem_bytes;
            body.push(format!("setp.le.u32 %p_smem, %r_cols, {max_staged_cols};"));
        } else {
            body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
        }
        // Collaboratively cache row's pre[row, 0..S] in SMEM (works for any S within SMEM budget).
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_pre, %rd_tmp;", s_cnt * 4));
        body.push("mov.u32 %r_s, %r_tid;".into());
        body.push(format!("L_pre_lp: setp.ge.u32 %p_inw, %r_s, {s_cnt}; @%p_inw bra L_pre_done;"));
        body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
        body.push("ld.global.f32 %f_ps, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ps;".into());
        body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_pre_lp;"));
        body.push("L_pre_done: bar.sync 0;".into());

        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_out_row_off, %rd_row_el, {out_bytes};"));
        if hooks.formed.is_none() {
            body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
            body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
        }
        body.push("add.u64 %rd_y_row, %rd_y, %rd_out_row_off;".into());
        body.push("add.u64 %rd_read_row, %rd_read, %rd_row_off;".into());

        // Check per-pointer vector access alignment (`(vlen * op_bytes).min(16)` per
        // `emit_vec_global_{load,store}_matching`), including `%rd_d_bytes` even with `formed`
        // so raw, `formed`, and mixed-width epilogue variants share identical reduction grouping.
        body.push("or.b64 %rd_or_ptrs, %rd_read_row, %rd_d_bytes;".into());
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_y_row", vec_align(vlen, out_bytes));
        if hooks.formed.is_none() {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_st_row", vec_align(vlen, elem_bytes));
        }
        if spec.has_weight {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w", vec_align(vlen, w_bytes));
        }
        body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
        body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
        body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
        body.push("and.b32 %r_vbytes, %r_row_bytes, 0xfffffff0;".into());
        body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
        body.push(format!("shr.u32 %r_vcol, %r_vbytes, {col_shift};"));

        // Pass 1: collapse streams -> write read, stage in SMEM, accumulate sumsq.
        // Vectorized `vlen` bulk loop runs for BOTH raw `streams` and `formed=` prologues.
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_cf_p1_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cf_p1_ve;".into());
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        for &xr in &x_vec[..vlen] {
            body.push(format!("mov.f32 {xr}, 0f00000000;"));
        }
        if let Some(fp) = hooks.formed {
            emit_vec_formed_collapse(&mut body, fp, &x_vec[..vlen], false, "MCF");
        } else if s_cnt <= 8 {
            for s in 0..s_cnt {
                body.push(format!("add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps, [%r_saddr];", s * 4));
                if s == 0 {
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s};"));
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                }
                emit_v4_global_load_to_f32(&mut body, &t_vec[..vlen], "%rd_ptr", spec.io_dtype);
                for i in 0..vlen {
                    body.push(format!("fma.rn.f32 {}, %f_ps, {}, {};", x_vec[i], t_vec[i], x_vec[i]));
                }
            }
        } else {
            body.push("mov.u32 %r_s, 0;".into());
            body.push("L_cf1v_s:".into());
            body.push(format!("setp.ge.u32 %p_sdone, %r_s, {s_cnt}; @%p_sdone bra L_cf1v_se;"));
            body.push("shl.b32 %r_saddr, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_saddr; ld.shared.f32 %f_ps, [%r_saddr];".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_v4_global_load_to_f32(&mut body, &t_vec[..vlen], "%rd_ptr", spec.io_dtype);
            for i in 0..vlen {
                body.push(format!("fma.rn.f32 {}, %f_ps, {}, {};", x_vec[i], t_vec[i], x_vec[i]));
            }
            body.push("add.u32 %r_s, %r_s, 1; bra L_cf1v_s; L_cf1v_se:".into());
        }
        for &xr in &x_vec[..vlen] {
            emit_round_to_io_f32(&mut body, xr, spec.io_dtype);
        }
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &x_vec[..vlen], spec.io_dtype);
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf1v_nos;".into());
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &x_vec[..vlen], spec.io_dtype);
            body.push("L_cf1v_nos:".into());
        }
        for &xr in &x_vec[..vlen] {
            body.push(format!("fma.rn.f32 %f_acc0, {xr}, {xr}, %f_acc0;"));
        }
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_cf_p1_vec; L_cf_p1_ve:"));
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_cf_p1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cf_p1e;".into());
        emit_collapse_col(&mut body, "cf1", false);
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.io_dtype);
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf_nos;".into());
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_store_from_f32(&mut body, "%r_saddr", "%f_val", spec.io_dtype);
            body.push("L_cf_nos:".into());
        }
        body.push("fma.rn.f32 %f_acc0, %f_val, %f_val, %f_acc0;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cf_p1;"));
        body.push("L_cf_p1e:".into());

        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "cf_sq");
        if spec.accurate {
            body.push("div.rn.f32 %f_msq, %f_sum0, %f_cols; add.f32 %f_msq, %f_msq, %f_eps;".into());
            body.push("sqrt.rn.f32 %f_std, %f_msq; div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
            body.push("fma.rn.f32 %f_msq, %f_sum0, %f_inv_cols, %f_eps;".into());
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
        body.push("mov.f32 %f_mult, %f_inv;".into());
        if opts.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_mult", out_dtype);
        }
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cf_p2s;".into());
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_msq, %rd_ptr;".into());
        body.push("st.global.f32 [%rd_ptr], %f_msq;".into());
        body.push("L_cf_p2s:".into());
        // Pass 2 vectorized bulk (all dtype pairs and optional epilogue hook).
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_cf_p2_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cf_p2_ve;".into());
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf2v_g;".into());
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            emit_v4_smem_load_to_f32(&mut body, &x_vec[..vlen], "%r_saddr", spec.io_dtype);
            body.push("bra L_cf2v_l; L_cf2v_g:".into());
        }
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(&mut body, &x_vec[..vlen], "%rd_ptr", spec.io_dtype);
        if stage_cap > 0 {
            body.push("L_cf2v_l:".into());
        }
        if spec.has_weight {
            emit_vec_global_load_matching(
                &mut body,
                &w_vec[..vlen],
                "%rd_w",
                "%rd_coff",
                "%rd_ptr",
                spec.io_dtype,
                weight_dtype,
            );
            for i in 0..vlen {
                if spec.weight_offset {
                    body.push(format!("add.f32 {}, {}, 0f3f800000;", w_vec[i], w_vec[i]));
                    emit_round_to_io_f32(&mut body, w_vec[i], weight_dtype);
                }
                emit_mhc_preact_f32(
                    &mut body,
                    x_vec[i],
                    x_vec[i],
                    Some(w_vec[i]),
                    opts,
                    spec,
                    hooks.epilogue.is_some(),
                );
            }
        } else {
            for &xr in &x_vec[..vlen] {
                emit_mhc_preact_f32(
                    &mut body,
                    xr,
                    xr,
                    None,
                    opts,
                    spec,
                    hooks.epilogue.is_some(),
                );
            }
        }
        if let Some(ep) = hooks.epilogue {
            let ep_vec_sides = col_vector_sides(ep, vlen as u32);
            let ep_site = RowHookSite::standard(RowHookRole::Epilogue, "%r_hcol", spec.accurate);
            body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
            for (i, &xr) in x_vec[..vlen].iter().enumerate() {
                if i > 0 {
                    body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                }
                let outs = emit_program_preloaded_at(&mut body, ep, ep_site, &[xr], &ep_vec_sides, i as u32, "MCEF");
                if let Some(out_reg) = outs.first() {
                    body.push(format!("mov.f32 {xr}, {out_reg};"));
                }
            }
        }
        emit_vec_global_store_matching(
            &mut body,
            "%rd_y_row",
            "%rd_coff",
            "%rd_optr",
            &x_vec[..vlen],
            spec.io_dtype,
            out_dtype,
        );
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_cf_p2_vec; L_cf_p2_ve:"));
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_cf_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf2_g;".into());
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_load_to_f32(&mut body, "%f_val", "%r_saddr", spec.io_dtype);
            body.push("bra L_cf2_l; L_cf2_g:".into());
        }
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        if stage_cap > 0 {
            body.push("L_cf2_l:".into());
        }
        if spec.has_weight {
            if w_bytes == elem_bytes {
                body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {w_bytes}; add.u64 %rd_ptr, %rd_w, %rd_tmp;"));
            }
            emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", weight_dtype);
            if spec.weight_offset {
                body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                emit_round_to_io_f32(&mut body, "%f_w", weight_dtype);
            }
            emit_mhc_preact_f32(
                &mut body,
                "%f_val",
                "%f_val",
                Some("%f_w"),
                opts,
                spec,
                hooks.epilogue.is_some(),
            );
        } else {
            emit_mhc_preact_f32(
                &mut body,
                "%f_val",
                "%f_val",
                None,
                opts,
                spec,
                hooks.epilogue.is_some(),
            );
        }
        if let Some(ep) = hooks.epilogue {
            let outs = emit_program_at(
                &mut body,
                ep,
                RowHookRole::Epilogue,
                &["%f_val"],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            if let Some(out_reg) = outs.first() {
                body.push(format!("mov.f32 %f_val, {out_reg};"));
            }
        }
        if out_bytes == elem_bytes {
            body.push("add.u64 %rd_ptr, %rd_y_row, %rd_coff;".into());
        } else {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {out_bytes}; add.u64 %rd_ptr, %rd_y_row, %rd_tmp;"));
        }
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", out_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cf_p2;"));
    } else {
        // Shared backward per-column term computation (Pass 1, hooked Pass 2, and unhooked Pass 2):
        // expects `%f_val` = collapsed read, `%rd_coff = %r_col * elem_bytes`, `%f_mult`.
        // Leaves `%f_dy` (post-epilogue), `%f_xhat` (post-after_cast), `%f_w`, and `%f_m = %f_dy * %f_w`.
        let bwd_ep_vec_sides = hooks.epilogue.map_or_else(Vec::new, |ep| col_vector_sides(ep, vlen_bwd as u32));
        let emit_mhc_epilogue_deriv =
            |body: &mut Vec<String>, advance_col: bool, col_reg: &str, xr: &str, dyr: &str, wr: &str,
             vec: Option<(u32, &str)>| {
                if let Some(ep) = hooks.epilogue {
                    if advance_col {
                        body.push(format!("add.u32 {col_reg}, {col_reg}, 1;"));
                    }
                    emit_mhc_preact_f32(
                        body,
                        "%f_ypre",
                        xr,
                        spec.has_weight.then_some(wr),
                        opts,
                        spec,
                        true,
                    );
                    let site = RowHookSite::standard(RowHookRole::Epilogue, col_reg, spec.accurate);
                    let outs = match vec {
                        Some((elem_idx, tag)) => emit_program_preloaded_at(
                            body, ep, site, &["%f_ypre"], &bwd_ep_vec_sides, elem_idx, tag,
                        ),
                        None => emit_program_at(
                            body, ep, RowHookRole::Epilogue, &["%f_ypre"],
                            "%r_row", col_reg, "%r_rows", "%r_cols", spec.accurate,
                        ),
                    };
                    if let Some(slope_reg) = outs.first() {
                        body.push(format!("mul.f32 {dyr}, {dyr}, {slope_reg};"));
                    }
                }
            };
        let emit_cb_bwd_col_terms = |body: &mut Vec<String>| {
            if out_bytes == elem_bytes {
                body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {out_bytes}; add.u64 %rd_ptr, %rd_dy_row, %rd_tmp;"));
            }
            emit_scalar_load_to_f32(body, "%f_dy", "%rd_ptr", out_dtype);
            if spec.has_weight {
                if w_bytes == elem_bytes {
                    body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {w_bytes}; add.u64 %rd_ptr, %rd_w, %rd_tmp;"));
                }
                emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr", weight_dtype);
                if spec.weight_offset {
                    body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                    emit_round_to_io_f32(body, "%f_w", weight_dtype);
                }
            }
            body.push("mul.f32 %f_xhat, %f_val, %f_mult;".into());
            if spec.after_cast {
                emit_round_to_io_f32(body, "%f_xhat", out_dtype);
            }
            emit_mhc_epilogue_deriv(body, false, "%r_col", "%f_val", "%f_dy", "%f_w", None);
            if spec.has_weight {
                body.push("mul.f32 %f_m, %f_dy, %f_w;".into());
            } else {
                body.push("mov.f32 %f_m, %f_dy;".into());
            }
        };
        let emit_cb_dx = |body: &mut Vec<String>| {
            if opts.inverse_rounded {
                body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                emit_round_to_io_f32(body, "%f_dx", out_dtype);
                body.push("add.f32 %f_std, %f_val, %f_val;".into());
                body.push("mul.f32 %f_std, %f_std, %f_corr;".into());
                emit_round_to_io_f32(body, "%f_std", out_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            } else {
                body.push("mul.f32 %f_dx, %f_m, %f_mult; add.f32 %f_std, %f_val, %f_val; fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;".into());
            }
            if spec.has_read_cotangent {
                body.push("add.u64 %rd_ptr, %rd_dread_row, %rd_coff;".into());
                emit_scalar_load_to_f32(body, "%f_std", "%rd_ptr", spec.io_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            }
        };

        // Backward persistent loop (over CTA's strided rows when weighted, else 1 row/CTA).
        body.push("mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ncta, %nctaid.x;".into());
        if !spec.accurate {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
        }
        if spec.has_weight {
            body.push("mul.wide.u32 %rd_ptr, %r_cta, %r_cols; shl.b64 %rd_ptr, %rd_ptr, 2;".into());
            body.push("add.u64 %rd_dw_row, %rd_dw, %rd_ptr;".into());
            body.push("mov.f32 %f_std, 0f00000000; mov.u32 %r_col, %r_tid;".into());
            body.push("L_cb_z: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_ze;".into());
            body.push("mul.wide.u32 %rd_coff, %r_col, 4; add.u64 %rd_ptr, %rd_dw_row, %rd_coff;".into());
            body.push("st.global.f32 [%rd_ptr], %f_std;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_z; L_cb_ze:"));
        }
        body.push("mov.u32 %r_row, %r_cta;".into());
        body.push("L_cb_row: setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_pre, %rd_tmp;", s_cnt * 4));
        body.push("mov.u32 %r_s, %r_tid;".into());
        body.push(format!("L_cb_pre_lp: setp.ge.u32 %p_inw, %r_s, {s_cnt}; @%p_inw bra L_cb_pre;"));
        body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
        body.push("ld.global.f32 %f_ps, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ps;".into());
        body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_cb_pre_lp;"));
        body.push("L_cb_pre: bar.sync 0;".into());

        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_out_row_off, %rd_row_el, {out_bytes};"));
        if hooks.formed.is_none() || hooks.cotangent.is_none() {
            body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
        }
        if hooks.formed.is_none() {
            body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
        }
        if hooks.cotangent.is_none() {
            body.push("add.u64 %rd_dst_row, %rd_dst, %rd_st_off;".into());
        }
        body.push("add.u64 %rd_dy_row, %rd_dy, %rd_out_row_off;".into());
        if spec.has_read_cotangent {
            body.push("add.u64 %rd_dread_row, %rd_dread, %rd_row_off;".into());
        }
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_msq, %rd_ptr;".into());
        body.push("ld.global.f32 %f_msq, [%rd_ptr];".into());
        if spec.accurate {
            body.push("sqrt.rn.f32 %f_std, %f_msq; div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
        body.push("mov.f32 %f_mult, %f_inv;".into());
        if opts.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_mult", out_dtype);
        }

        // Shared vectorized load of one tile (collapse S streams into `x_vec`, round, load `dy`,
        // optional `w` + offset, optional hook column) used by both Pass 1 and Pass 2.
        #[derive(Clone, Copy)]
        enum MhcBwdStreamDst<'a> {
            Scratch(&'a [&'a str]),
            KeepPerStream,
        }
        let emit_vec_bwd_tile_load = |body: &mut Vec<String>, stream_dst: MhcBwdStreamDst<'_>| {
            body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
            for &xr in &x_vec[..vlen_bwd] {
                body.push(format!("mov.f32 {xr}, 0f00000000;"));
            }
            if let Some(fp) = hooks.formed {
                let save = matches!(stream_dst, MhcBwdStreamDst::KeepPerStream);
                emit_vec_formed_collapse(body, fp, &x_vec[..vlen_bwd], save, if save { "MCB2" } else { "MCB1" });
            } else {
                for s in 0..s_cnt {
                    body.push(format!(
                        "add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps, [%r_saddr];",
                        s * 4
                    ));
                    if s == 0 {
                        body.push("mov.u64 %rd_ptr, %rd_st_row;".into());
                    } else {
                        body.push(format!(
                            "mul.lo.u64 %rd_s_off, %rd_d_bytes, {s}; add.u64 %rd_ptr, %rd_st_row, %rd_s_off;"
                        ));
                    }
                    let owned_names: Vec<String>;
                    let owned_refs: Vec<&str>;
                    let dst_regs: &[&str] = match stream_dst {
                        MhcBwdStreamDst::Scratch(regs) => regs,
                        MhcBwdStreamDst::KeepPerStream => {
                            owned_names = (0..vlen_bwd).map(|i| format!("%f_sv{s}_{i}")).collect();
                            owned_refs = owned_names.iter().map(String::as_str).collect();
                            &owned_refs
                        }
                    };
                    emit_vec_global_load_matching(
                        body,
                        dst_regs,
                        "%rd_ptr",
                        "%rd_coff",
                        "%rd_ptr2",
                        spec.io_dtype,
                        spec.io_dtype,
                    );
                    for i in 0..vlen_bwd {
                        body.push(format!("fma.rn.f32 {}, %f_ps, {}, {};", x_vec[i], dst_regs[i], x_vec[i]));
                    }
                }
            }
            for &xr in &x_vec[..vlen_bwd] {
                emit_round_to_io_f32(body, xr, spec.io_dtype);
            }
            emit_vec_global_load_matching(
                body,
                &dy_vec[..vlen_bwd],
                "%rd_dy_row",
                "%rd_coff",
                "%rd_ptr2",
                spec.io_dtype,
                out_dtype,
            );
            if spec.has_weight {
                emit_vec_global_load_matching(
                    body,
                    &w_vec[..vlen_bwd],
                    "%rd_w",
                    "%rd_coff",
                    "%rd_ptr2",
                    spec.io_dtype,
                    weight_dtype,
                );
                if spec.weight_offset {
                    for &wr in &w_vec[..vlen_bwd] {
                        body.push(format!("add.f32 {wr}, {wr}, 0f3f800000;"));
                        emit_round_to_io_f32(body, wr, weight_dtype);
                    }
                }
            }
            if hooks.epilogue.is_some() {
                body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
            }
        };

        // Pass 1: collapse & reduce sum(dy * w * read * inv) (or rounded dy * w * read for inverse_rounded).
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        if vec_bwd_fast {
            let vbwd_bytes = (vlen_bwd as u32) * elem_bytes;
            let vbwd_shift = if vbwd_bytes == 16 { 4u32 } else { 3u32 };
            let vbwd_mask = !(vbwd_bytes - 1);
            let vbwd_stride_bytes = stride * vbwd_bytes;
            let io_align = vec_align(vlen_bwd, elem_bytes);
            body.push("mov.u64 %rd_or_ptrs, 0;".into());
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_d_bytes", io_align);
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dy_row", vec_align(vlen_bwd, out_bytes));
            if hooks.formed.is_none() {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_st_row", io_align);
            }
            if hooks.cotangent.is_none() {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dst_row", io_align);
            }
            if spec.has_weight {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w", vec_align(vlen_bwd, w_bytes));
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dw_row", vec_align(vlen_bwd, 4));
            }
            if spec.has_read_cotangent {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dread_row", io_align);
            }
            body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
            body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
            body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
            body.push(format!("and.b32 %r_vbytes, %r_row_bytes, 0x{vbwd_mask:08x};"));
            body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
            body.push(format!("shr.u32 %r_vcol, %r_vbytes, {col_shift};"));

            body.push(format!("shl.b32 %r_soff, %r_tid, {vbwd_shift};"));
            body.push("L_cb_p1_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cb_p1_ve;".into());
            emit_vec_bwd_tile_load(&mut body, MhcBwdStreamDst::Scratch(&t_vec[..vlen_bwd]));
            for i in 0..vlen_bwd {
                let xr = x_vec[i];
                let dyr = dy_vec[i];
                let wr = w_vec[i];
                emit_mhc_epilogue_deriv(&mut body, i > 0, "%r_hcol", xr, dyr, wr, Some((i as u32, "MCE1")));
                if spec.has_weight {
                    body.push(format!("mul.f32 %f_m, {dyr}, {wr};"));
                } else {
                    body.push(format!("mov.f32 %f_m, {dyr};"));
                }
                if opts.inverse_rounded {
                    body.push(format!("mul.f32 %f_corr, %f_m, {xr};"));
                    emit_round_to_io_f32(&mut body, "%f_corr", out_dtype);
                    body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
                } else {
                    body.push(format!("mul.f32 %f_std, {xr}, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_std, %f_acc0;"));
                }
            }
            body.push(format!("add.u32 %r_soff, %r_soff, {vbwd_stride_bytes}; bra L_cb_p1_vec; L_cb_p1_ve:"));
            body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        } else {
            body.push("mov.u32 %r_col, %r_tid;".into());
        }
        body.push("L_cb_p1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p1e;".into());
        emit_collapse_col(&mut body, "cb1", false);
        emit_cb_bwd_col_terms(&mut body);
        if opts.inverse_rounded {
            body.push("mul.f32 %f_corr, %f_m, %f_val;".into());
            emit_round_to_io_f32(&mut body, "%f_corr", out_dtype);
            body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
        } else {
            body.push("mul.f32 %f_std, %f_val, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_std, %f_acc0;".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p1; L_cb_p1e:"));
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "cb_sq");
        if opts.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_sum0", out_dtype);
            if spec.accurate {
                body.push("div.rn.f32 %f_slope, %f_inv, %f_msq; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_slope, %f_msq; mul.f32 %f_slope, %f_inv, %f_slope; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
            }
        } else if spec.accurate {
            body.push("div.rn.f32 %f_corr, 0fbf000000, %f_msq; mul.f32 %f_corr, %f_sum0, %f_corr; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_corr, %f_msq; mul.f32 %f_corr, %f_corr, 0fbf000000; mul.f32 %f_corr, %f_sum0, %f_corr; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
        }

        if vec_bwd_fast || hooks.formed.is_some() || hooks.cotangent.is_some() {
            // Single-pass Pass 2 over all S streams simultaneously: vectorized `vlen_bwd` bulk
            // for `S <= 8` (both unhooked and `formed`/`cotangent` hooked) + single-pass scalar tail.
            for s in 0..s_cnt {
                body.push(format!("mov.f32 %f_hdp{s}, 0f00000000;"));
            }
            for rs in 0..(num_rowsums * s_cnt) as usize {
                body.push(format!("mov.f32 %f_hrs{rs}, 0f00000000;"));
            }

            let cot_vec_sides = hooks.cotangent.map_or_else(Vec::new, |(p, _)| col_vector_sides(p, vlen_bwd as u32));
            let emit_cot_step = |body: &mut Vec<String>, col_reg: &str, dx_reg: &str, vec: Option<(u32, &str)>| {
                let Some((cot_prog, outs)) = hooks.cotangent else {
                    return;
                };
                let mut lane_names = Vec::with_capacity(s_cnt as usize);
                for s in 0..s_cnt {
                    let ps_reg = if vec.is_some() {
                        format!("%f_hsv{s}")
                    } else {
                        body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                        body.push("ld.shared.f32 %f_ps_out, [%r_saddr];".into());
                        "%f_ps_out".to_owned()
                    };
                    let reg = format!("%f_hcs{s}");
                    body.push(format!("mul.f32 {reg}, {ps_reg}, {dx_reg};"));
                    emit_round_to_io_f32(body, &reg, spec.io_dtype);
                    lane_names.push(reg);
                }
                let lane_refs: Vec<&str> = lane_names.iter().map(String::as_str).collect();
                let site = RowHookSite::standard(RowHookRole::Cotangent, col_reg, spec.accurate);
                let cot_regs = match vec {
                    Some((elem_idx, tag)) => emit_program_preloaded_at(
                        body, cot_prog, site, &lane_refs, &cot_vec_sides, elem_idx, tag,
                    ),
                    None => emit_program_at(
                        body, cot_prog, RowHookRole::Cotangent, &lane_refs,
                        "%r_row", col_reg, "%r_rows", "%r_cols", spec.accurate,
                    ),
                };
                let mut k = 0usize;
                let mut rs_idx = 0usize;
                for (out_idx, out) in outs.iter().enumerate() {
                    let plan_out = vec.and_then(|(elem_idx, _)| cot_vec_plan[out_idx].map(|v| (elem_idx, v)));
                    match *out {
                        CollapsedHookOut::Row(dt) => {
                            if let Some((elem_idx, vo)) = plan_out {
                                emit_pack_hook_out_elem(body, vo.slot_base, vo.dt, elem_idx % vo.drain_elems, &cot_regs[k]);
                            } else {
                                emit_store_row_output(body, out_idx, &cot_regs[k], dt, "%r_row", col_reg, "%r_cols");
                            }
                            k += 1;
                        }
                        CollapsedHookOut::Parted(dt) => {
                            for s in 0..s_cnt {
                                if let Some((elem_idx, vo)) = plan_out {
                                    emit_pack_hook_out_elem(
                                        body,
                                        vo.slot_base + s as usize,
                                        vo.dt,
                                        elem_idx % vo.drain_elems,
                                        &cot_regs[k + s as usize],
                                    );
                                } else {
                                    emit_store_parted_output(
                                        body, out_idx, &cot_regs[k + s as usize], dt, "%r_row", s, s_cnt, col_reg, "%r_cols",
                                    );
                                }
                            }
                            k += s_cnt as usize;
                        }
                        CollapsedHookOut::RowSums(_) => {
                            for s in 0..s_cnt {
                                let slot = rs_idx * s_cnt as usize + s as usize;
                                body.push(format!(
                                    "add.f32 %f_hrs{slot}, %f_hrs{slot}, {};",
                                    cot_regs[k + s as usize]
                                ));
                            }
                            rs_idx += 1;
                            k += s_cnt as usize;
                        }
                    }
                }
            };

            if vec_bwd_fast {
                // Keep cotangent output pointer alignment decoupled from `%p_vec` so Pass-1/Pass-2
                // reduction grouping never changes when an output buffer is misaligned.
                if has_cot_vec {
                    body.push("mov.u64 %rd_or_ptrs, 0;".into());
                    for (out_idx, out) in cot_outs_slice.iter().enumerate() {
                        let Some(vo) = cot_vec_plan[out_idx] else { continue };
                        let eb = vo.dt.element_bytes();
                        let al = vo.drain_elems * eb;
                        let row_stride = match *out {
                            CollapsedHookOut::Row(_) => eb,
                            CollapsedHookOut::Parted(_) => s_cnt * eb,
                            CollapsedHookOut::RowSums(_) => unreachable!(),
                        };
                        body.push(format!(
                            "mul.lo.u64 %rd_tmp, %rd_row_el, {row_stride}; add.u64 %rd_tmp, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                        ));
                        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_tmp", al);
                        if matches!(*out, CollapsedHookOut::Parted(_)) && s_cnt > 1 {
                            body.push(format!("mul.wide.u32 %rd_tmp, %r_cols, {eb};"));
                            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_tmp", al);
                        }
                    }
                    body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
                    body.push("setp.eq.u32 %p_cot_vec, %r_align, 0;".into());
                }
                let vbwd_bytes = (vlen_bwd as u32) * elem_bytes;
                let vbwd_shift = if vbwd_bytes == 16 { 4u32 } else { 3u32 };
                let vbwd_stride_bytes = stride * vbwd_bytes;
                body.push(format!("shl.b32 %r_soff, %r_tid, {vbwd_shift};"));
                body.push("L_cb_p2_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cb_p2_ve;".into());
                emit_vec_bwd_tile_load(&mut body, MhcBwdStreamDst::KeepPerStream);
                for i in 0..vlen_bwd {
                    let xr = x_vec[i];
                    let dyr = dy_vec[i];
                    let wr = w_vec[i];
                    let dxr = t_vec[i];
                    body.push(format!("mul.f32 %f_xhat, {xr}, %f_mult;"));
                    if spec.after_cast {
                        emit_round_to_io_f32(&mut body, "%f_xhat", out_dtype);
                    }
                    emit_mhc_epilogue_deriv(&mut body, i > 0, "%r_hcol", xr, dyr, wr, Some((i as u32, "MCE2")));
                    if spec.has_weight {
                        body.push(format!("mul.f32 %f_m, {dyr}, {wr};"));
                        body.push(format!("mul.f32 {}, {dyr}, %f_xhat;", dw_vec[i]));
                    } else {
                        body.push(format!("mov.f32 %f_m, {dyr};"));
                    }
                    if opts.inverse_rounded {
                        body.push(format!("mul.f32 {dxr}, %f_m, %f_mult;"));
                        emit_round_to_io_f32(&mut body, dxr, out_dtype);
                        body.push(format!("add.f32 %f_std, {xr}, {xr}; mul.f32 %f_std, %f_std, %f_corr;"));
                        emit_round_to_io_f32(&mut body, "%f_std", out_dtype);
                        body.push(format!("add.f32 {dxr}, {dxr}, %f_std;"));
                    } else {
                        body.push(format!("mul.f32 {dxr}, %f_m, %f_mult; add.f32 %f_std, {xr}, {xr}; fma.rn.f32 {dxr}, %f_std, %f_corr, {dxr};"));
                    }
                }
                if spec.has_read_cotangent {
                    emit_vec_global_load_matching(
                        &mut body,
                        &x_vec[..vlen_bwd],
                        "%rd_dread_row",
                        "%rd_coff",
                        "%rd_ptr2",
                        spec.io_dtype,
                        spec.io_dtype,
                    );
                    for i in 0..vlen_bwd {
                        body.push(format!("add.f32 {}, {}, {};", t_vec[i], t_vec[i], x_vec[i]));
                    }
                }
                if spec.has_weight {
                    emit_vec_global_load_matching(
                        &mut body,
                        &x_vec[..vlen_bwd],
                        "%rd_dw_row",
                        "%rd_coff",
                        "%rd_ptr2",
                        spec.io_dtype,
                        ReductionIoDType::F32,
                    );
                    for i in 0..vlen_bwd {
                        body.push(format!("add.f32 {}, {}, {};", x_vec[i], x_vec[i], dw_vec[i]));
                    }
                    emit_vec_global_store_matching(
                        &mut body,
                        "%rd_dw_row",
                        "%rd_coff",
                        "%rd_optr",
                        &x_vec[..vlen_bwd],
                        spec.io_dtype,
                        ReductionIoDType::F32,
                    );
                }
                if hooks.cotangent.is_some() {
                    // Finish all `%f_sv{s}_{i}` reads before invoking the cotangent program so
                    // per-stream registers do not overlap with hook temporaries, and hoist per-stream
                    // `pre_base` weights into `%f_hsv{s}` once per vector step.
                    for s in 0..s_cnt {
                        body.push(format!(
                            "add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_hsv{s}, [%r_saddr];",
                            s * 4
                        ));
                        for (i, &dxr) in t_vec[..vlen_bwd].iter().enumerate() {
                            body.push(format!("fma.rn.f32 %f_hdp{s}, %f_sv{s}_{i}, {dxr}, %f_hdp{s};"));
                        }
                    }
                    body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
                    for (i, &dxr) in t_vec[..vlen_bwd].iter().enumerate() {
                        if i > 0 {
                            body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                        }
                        emit_cot_step(&mut body, "%r_hcol", dxr, Some((i as u32, "MCC")));
                        if has_cot_vec {
                            let step = (i as u32) + 1;
                            for (out_idx, out) in cot_outs_slice.iter().enumerate() {
                                let Some(vo) = cot_vec_plan[out_idx] else { continue };
                                if !step.is_multiple_of(vo.drain_elems) {
                                    continue;
                                }
                                let eb = vo.dt.element_bytes();
                                body.push(format!(
                                    "sub.u32 %r_cvt, %r_hcol, {}; cvt.u64.u32 %rd_optr, %r_cvt;",
                                    vo.drain_elems - 1
                                ));
                                match *out {
                                    CollapsedHookOut::Row(_) => {
                                        body.push(format!(
                                            "add.u64 %rd_tmp, %rd_row_el, %rd_optr; mul.lo.u64 %rd_tmp, %rd_tmp, {eb}; add.u64 %rd_ptr, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                                        ));
                                    }
                                    CollapsedHookOut::Parted(_) => {
                                        body.push(format!(
                                            "mul.lo.u64 %rd_tmp, %rd_row_el, {s_cnt}; add.u64 %rd_tmp, %rd_tmp, %rd_optr; mul.lo.u64 %rd_tmp, %rd_tmp, {eb}; add.u64 %rd_ptr, {OUTPUT_REG}{out_idx}, %rd_tmp;"
                                        ));
                                        if s_cnt > 1 {
                                            body.push(format!("mul.wide.u32 %rd_s_off, %r_cols, {eb};"));
                                        }
                                    }
                                    CollapsedHookOut::RowSums(_) => unreachable!(),
                                }
                                let emit_drain = |body: &mut Vec<String>, vec_store: bool| {
                                    for s in 0..vo.count {
                                        if s > 0 {
                                            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_s_off;".into());
                                        }
                                        let pfx = format!("%r_ho{}_", vo.slot_base + s);
                                        if vec_store {
                                            emit_vec_store_b32(body, "%rd_ptr", &pfx, vo.drain_elems, vo.dt);
                                        } else {
                                            emit_scalar_store_packed_b32(body, "%rd_ptr", &pfx, vo.drain_elems, vo.dt);
                                        }
                                    }
                                };
                                let lbl_sc = format!("L_cot_sc_{out_idx}_{i}");
                                let lbl_dn = format!("L_cot_dn_{out_idx}_{i}");
                                body.push(format!("@!%p_cot_vec bra {lbl_sc};"));
                                emit_drain(&mut body, true);
                                body.push(format!("bra {lbl_dn}; {lbl_sc}:"));
                                emit_drain(&mut body, false);
                                body.push(format!("{lbl_dn}:"));
                            }
                        }
                    }
                } else {
                    for s in 0..s_cnt {
                        body.push(format!("add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps_out, [%r_saddr];", s * 4));
                        for i in 0..vlen_bwd {
                            body.push(format!("fma.rn.f32 %f_hdp{s}, %f_sv{s}_{i}, {}, %f_hdp{s};", t_vec[i]));
                            body.push(format!("mul.f32 {}, %f_ps_out, {};", dw_vec[i], t_vec[i]));
                        }
                        if s == 0 {
                            body.push("mov.u64 %rd_ptr, %rd_dst_row;".into());
                        } else {
                            body.push(format!("mul.lo.u64 %rd_s_off, %rd_d_bytes, {s}; add.u64 %rd_ptr, %rd_dst_row, %rd_s_off;"));
                        }
                        emit_vec_global_store_matching(
                            &mut body,
                            "%rd_ptr",
                            "%rd_coff",
                            "%rd_optr",
                            &dw_vec[..vlen_bwd],
                            spec.io_dtype,
                            spec.io_dtype,
                        );
                    }
                }
                body.push(format!("add.u32 %r_soff, %r_soff, {vbwd_stride_bytes}; bra L_cb_p2_vec; L_cb_p2_ve:"));
                body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
            } else {
                body.push("mov.u32 %r_col, %r_tid;".into());
            }

            // Single-pass scalar tail (and `S > 8` hooked full row).
            body.push("L_cb_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p2e;".into());
            emit_collapse_col(&mut body, "cb2", true);
            emit_cb_bwd_col_terms(&mut body);
            emit_cb_dx(&mut body);
            if spec.has_weight {
                body.push("mul.f32 %f_std, %f_dy, %f_xhat;".into());
                body.push("mul.wide.u32 %rd_tmp, %r_col, 4; add.u64 %rd_ptr, %rd_dw_row, %rd_tmp;".into());
                body.push("ld.global.f32 %f_w, [%rd_ptr]; add.f32 %f_w, %f_w, %f_std; st.global.f32 [%rd_ptr], %f_w;".into());
            }
            for s in 0..s_cnt {
                body.push(format!("fma.rn.f32 %f_hdp{s}, %f_hsv{s}, %f_dx, %f_hdp{s};"));
            }
            if hooks.cotangent.is_some() {
                emit_cot_step(&mut body, "%r_col", "%f_dx", None);
            } else {
                for s in 0..s_cnt {
                    body.push(format!("add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps_out, [%r_saddr];", s * 4));
                    body.push("mul.f32 %f_std, %f_ps_out, %f_dx;".into());
                    if s == 0 {
                        body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_coff;".into());
                    } else {
                        body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s};"));
                        body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                    }
                    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_std", spec.io_dtype);
                }
            }
            body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p2; L_cb_p2e:"));

            // Batch `dpre[0..S]` and any `RowSums` CTA reductions into existing
            // `reduce_scratch_bytes` (zero extra SMEM, 4x-8x fewer `bar.sync 0`s on 4-stream mHC).
            let mut red_regs: Vec<String> = (0..s_cnt).map(|s| format!("%f_hdp{s}")).collect();
            let mut rs_idx = 0usize;
            for out in cot_outs_slice {
                if matches!(*out, CollapsedHookOut::RowSums(_)) {
                    for s in 0..s_cnt {
                        red_regs.push(format!("%f_hrs{}", rs_idx * s_cnt as usize + s as usize));
                    }
                    rs_idx += 1;
                }
            }
            let max_batch = (plan.reduce_scratch_bytes / (plan.warps_per_block * 4).max(1)).max(1) as usize;
            let total_chunks = red_regs.len().div_ceil(max_batch);
            for (c_idx, chunk) in red_regs.chunks(max_batch).enumerate() {
                let pairs: Vec<(&str, &str)> = chunk.iter().map(|r| (r.as_str(), r.as_str())).collect();
                emit_block_reduce_f32_batch(
                    &mut body,
                    &pairs,
                    ReduceOp::Sum,
                    plan.warps_per_block,
                    0,
                    &format!("cb_r{c_idx}"),
                    c_idx + 1 < total_chunks,
                );
            }
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cb_row_next;".into());
            // Vectorize thread-0 `dpre[0..S]` and `RowSums[0..S]` stores (`F32`/`BF16`/`F16`/`FP8`
            // via `v4`/`v2`/`b32`/`b16` with alignment-safe scalar fallback) so `S * eb >= 16` drains
            // stay coalesced (`CoalescedStores`) and issue 4x-16x fewer global stores.
            #[derive(Clone, Copy)]
            enum RowSumStoreDt {
                Io(ReductionIoDType),
                Fp8E4m3,
                Fp8E5m2,
            }
            impl RowSumStoreDt {
                const fn element_bytes(self) -> u32 {
                    match self {
                        Self::Io(dt) => dt.element_bytes(),
                        Self::Fp8E4m3 | Self::Fp8E5m2 => 1,
                    }
                }
            }
            let emit_fp8_scalar = |body: &mut Vec<String>, ptr: &str, reg: &str, is_e5m2: bool| {
                if is_e5m2 {
                    crate::codegen::hooks::emit::emit_e5m2_nonsat_byte(body, reg, "%r_cvt");
                } else {
                    body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h0, {reg}, {reg};"));
                    body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0; and.b32 %r_cvt, %r_cvt, 255;".into());
                }
                body.push(format!("st.global.u8 [{ptr}], %r_cvt;"));
            };
            let emit_fp8_pack_word = |body: &mut Vec<String>, dst_b32: &str, chunk: &[&str], is_e5m2: bool| {
                if is_e5m2 {
                    crate::codegen::hooks::emit::emit_e5m2_nonsat_word(
                        body,
                        [chunk[0], chunk[1], chunk[2], chunk[3]],
                        dst_b32,
                    );
                } else {
                    body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h0, {}, {};", chunk[1], chunk[0]));
                    body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h1, {}, {};", chunk[3], chunk[2]));
                    body.push(format!("mov.b32 {dst_b32}, {{%h0, %h1}};"));
                }
            };
            let emit_coalesced_row_stores = |body: &mut Vec<String>, regs: &[String], dt: RowSumStoreDt, tag: &str| {
                let eb = dt.element_bytes();
                let total_bytes = (regs.len() as u32) * eb;
                let req_align = if total_bytes >= 16 {
                    16u32
                } else if total_bytes >= 8 {
                    8
                } else if total_bytes >= 4 {
                    4
                } else if total_bytes >= 2 && eb == 1 {
                    2
                } else {
                    1
                };
                let emit_one_scalar = |body: &mut Vec<String>, ptr: &str, r: &str| match dt {
                    RowSumStoreDt::Io(io_dt) => emit_scalar_store_from_f32(body, ptr, r, io_dt),
                    RowSumStoreDt::Fp8E4m3 => emit_fp8_scalar(body, ptr, r, false),
                    RowSumStoreDt::Fp8E5m2 => emit_fp8_scalar(body, ptr, r, true),
                };
                if req_align <= 1 {
                    if let Some(r0) = regs.first() {
                        emit_one_scalar(body, "%rd_ptr", r0);
                    }
                    return;
                }
                let refs: Vec<&str> = regs.iter().map(String::as_str).collect();
                body.push(format!(
                    "cvt.u32.u64 %r_align, %rd_ptr; and.b32 %r_align, %r_align, {}; setp.eq.u32 %p_done, %r_align, 0; @!%p_done bra L_{tag}_sc;",
                    req_align - 1
                ));
                let mut idx = 0usize;
                let mut off = 0u32;
                while idx < refs.len() {
                    let ptr = if off == 0 {
                        "%rd_ptr"
                    } else {
                        body.push(format!("add.u64 %rd_ptr2, %rd_ptr, {off};"));
                        "%rd_ptr2"
                    };
                    let rem_bytes = ((refs.len() - idx) as u32) * eb;
                    match dt {
                        RowSumStoreDt::Io(io_dt) => {
                            if rem_bytes >= 16 {
                                let k = (16 / eb) as usize;
                                emit_v4_global_store_from_f32(body, ptr, &refs[idx..idx + k], io_dt);
                                idx += k;
                                off += 16;
                            } else if rem_bytes >= 8 {
                                let k = (8 / eb) as usize;
                                emit_v2_global_store_from_f32(body, ptr, &refs[idx..idx + k], io_dt);
                                idx += k;
                                off += 8;
                            } else if rem_bytes >= 4 && eb == 2 {
                                emit_b32_global_store_from_f32(body, ptr, &refs[idx..idx + 2], io_dt);
                                idx += 2;
                                off += 4;
                            } else {
                                emit_scalar_store_from_f32(body, ptr, refs[idx], io_dt);
                                idx += 1;
                                off += eb;
                            }
                        }
                        RowSumStoreDt::Fp8E4m3 | RowSumStoreDt::Fp8E5m2 => {
                            let is_e5m2 = matches!(dt, RowSumStoreDt::Fp8E5m2);
                            if rem_bytes >= 16 {
                                for w in 0..4usize {
                                    emit_fp8_pack_word(body, &format!("%b_vp{w}"), &refs[idx + w * 4..idx + w * 4 + 4], is_e5m2);
                                }
                                body.push(format!("st.global.v4.b32 [{ptr}], {{%b_vp0, %b_vp1, %b_vp2, %b_vp3}};"));
                                idx += 16;
                                off += 16;
                            } else if rem_bytes >= 8 {
                                for w in 0..2usize {
                                    emit_fp8_pack_word(body, &format!("%b_vp{w}"), &refs[idx + w * 4..idx + w * 4 + 4], is_e5m2);
                                }
                                body.push(format!("st.global.v2.b32 [{ptr}], {{%b_vp0, %b_vp1}};"));
                                idx += 8;
                                off += 8;
                            } else if rem_bytes >= 4 {
                                emit_fp8_pack_word(body, "%b_vp0", &refs[idx..idx + 4], is_e5m2);
                                body.push(format!("st.global.b32 [{ptr}], %b_vp0;"));
                                idx += 4;
                                off += 4;
                            } else if rem_bytes >= 2 {
                                if is_e5m2 {
                                    crate::codegen::hooks::emit::emit_e5m2_nonsat_half(body, refs[idx], refs[idx + 1], "%h0");
                                } else {
                                    body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h0, {}, {};", refs[idx + 1], refs[idx]));
                                }
                                body.push(format!("st.global.b16 [{ptr}], %h0;"));
                                idx += 2;
                                off += 2;
                            } else {
                                emit_fp8_scalar(body, ptr, refs[idx], is_e5m2);
                                idx += 1;
                                off += 1;
                            }
                        }
                    }
                }
                body.push(format!("bra L_{tag}_dn; L_{tag}_sc:"));
                emit_unaligned_row_stores(body, &refs, "%rd_ptr2", eb, |b, p, r| emit_one_scalar(b, p, r));
                body.push(format!("L_{tag}_dn:"));
            };
            body.push(format!("mul.wide.u32 %rd_ptr, %r_row, {}; add.u64 %rd_ptr, %rd_dpre, %rd_ptr;", s_cnt * 4));
            let dpre_regs: Vec<String> = (0..s_cnt).map(|s| format!("%f_hdp{s}")).collect();
            emit_coalesced_row_stores(&mut body, &dpre_regs, RowSumStoreDt::Io(ReductionIoDType::F32), "cb_dp");
            let mut rs_idx = 0usize;
            for (out_idx, out) in cot_outs_slice.iter().enumerate() {
                if let CollapsedHookOut::RowSums(dt) = *out {
                    let store_dt = if let Some(io_dt) = hook_out_io_dtype(dt) {
                        Some(RowSumStoreDt::Io(io_dt))
                    } else if dt == crate::codegen::hooks::Dtype::F8E4M3 {
                        Some(RowSumStoreDt::Fp8E4m3)
                    } else if dt == crate::codegen::hooks::Dtype::F8E5M2 {
                        Some(RowSumStoreDt::Fp8E5m2)
                    } else {
                        None
                    };
                    if let Some(sdt) = store_dt {
                        let eb = sdt.element_bytes();
                        body.push(format!(
                            "mul.wide.u32 %rd_ptr, %r_row, {}; add.u64 %rd_ptr, {OUTPUT_REG}{out_idx}, %rd_ptr;",
                            s_cnt * eb
                        ));
                        let rs_regs: Vec<String> = (0..s_cnt)
                            .map(|s| format!("%f_hrs{}", rs_idx * s_cnt as usize + s as usize))
                            .collect();
                        emit_coalesced_row_stores(&mut body, &rs_regs, sdt, &format!("cb_rs_{out_idx}"));
                    } else {
                        for s in 0..s_cnt {
                            let slot = rs_idx * s_cnt as usize + s as usize;
                            emit_store_rowsum_output(&mut body, out_idx, &format!("%f_hrs{slot}"), dt, "%r_row", s, s_cnt);
                        }
                    }
                    rs_idx += 1;
                }
            }
        } else {
            // General fallback for unhooked S > 8: compute dx_read, accumulate dw, store dstreams,
            // and reduce dpre per stream without register pressure growth.
            body.push("mov.u32 %r_s_out, 0;".into());
            body.push("L_cb_s_outer:".into());
            body.push(format!("setp.ge.u32 %p_sdone, %r_s_out, {s_cnt}; @%p_sdone bra L_cb_row_next;"));
            body.push("shl.b32 %r_soff, %r_s_out, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_ps_out, [%r_saddr];".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_s_out; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
            body.push("mov.f32 %f_acc0, 0f00000000; mov.u32 %r_col, %r_tid;".into());
            body.push("L_cb_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p2e;".into());
            emit_collapse_col(&mut body, "cb2", false);
            emit_cb_bwd_col_terms(&mut body);
            emit_cb_dx(&mut body);
            // Accumulate dw once (on s_out == 0).
            if spec.has_weight {
                body.push("setp.ne.u32 %p_t0, %r_s_out, 0; @%p_t0 bra L_cb_nodw;".into());
                body.push("mul.f32 %f_std, %f_dy, %f_xhat;".into());
                body.push("mul.wide.u32 %rd_tmp, %r_col, 4; add.u64 %rd_ptr, %rd_dw_row, %rd_tmp;".into());
                body.push("ld.global.f32 %f_w, [%rd_ptr]; add.f32 %f_w, %f_w, %f_std; st.global.f32 [%rd_ptr], %f_w;".into());
                body.push("L_cb_nodw:".into());
            }
            // Store dstreams[row, s_out * D + col] = pre[s_out] * dx_read & accumulate dpre[s_out].
            body.push("mul.f32 %f_std, %f_ps_out, %f_dx;".into());
            body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_std", spec.io_dtype);
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_sv", "%rd_ptr", spec.io_dtype);
            body.push("fma.rn.f32 %f_acc0, %f_sv, %f_dx, %f_acc0;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p2; L_cb_p2e:"));

            emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum1", ReduceOp::Sum, plan.warps_per_block, 0, "cb_dp");
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cb_sn;".into());
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_dpre, %rd_tmp;", s_cnt * 4));
            body.push("mul.wide.u32 %rd_ptr, %r_s_out, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
            body.push("st.global.f32 [%rd_ptr], %f_sum1;".into());
            body.push("L_cb_sn: add.u32 %r_s_out, %r_s_out, 1; bra L_cb_s_outer;".into());
        }
        // Order SMEM reads of `pre_base` before persistent next-row overwrite (including 1-warp CTAs).
        let reuse_bar = if plan.warps_per_block > 1 {
            "bar.sync 0;"
        } else {
            "bar.warp.sync 0xffffffff;"
        };
        body.push(format!("L_cb_row_next: {reuse_bar} add.u32 %r_row, %r_row, %r_ncta; bra L_cb_row;"));
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_eps", "%f_cols", "%f_inv_cols", "%f_acc0", "%f_val", "%f_ps", "%f_ps_out",
                "%f_sv", "%f_sum0", "%f_sum1", "%f_msq", "%f_std", "%f_inv", "%f_mult", "%f_w",
                "%f_dy", "%f_m", "%f_xhat", "%f_ypre", "%f_slope", "%f_corr", "%f_dx", "%f_shfl",
                "%f_wacc",
                "%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7",
                "%f_t0", "%f_t1", "%f_t2", "%f_t3", "%f_t4", "%f_t5", "%f_t6", "%f_t7",
                "%f_dy0", "%f_dy1", "%f_dy2", "%f_dy3", "%f_dy4", "%f_dy5", "%f_dy6", "%f_dy7",
                "%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7",
                "%f_dw0", "%f_dw1", "%f_dw2", "%f_dw3", "%f_dw4", "%f_dw5", "%f_dw6", "%f_dw7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_cta", "%r_ncta", "%r_tid", "%r_lane", "%r_warp",
                "%r_smem_base", "%r_pre_base", "%r_stage_base", "%r_soff", "%r_saddr", "%r_col",
                "%r_row_bytes", "%r_s", "%r_s_out", "%r_cvt", "%r_vbytes", "%r_vcol", "%r_align",
                "%r_hcol",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_st", "%rd_pre", "%rd_w", "%rd_y", "%rd_read", "%rd_msq", "%rd_dy", "%rd_dread",
                "%rd_dst", "%rd_dpre", "%rd_dw", "%rd_smem_tmp", "%rd_d_bytes", "%rd_row_el",
                "%rd_row_off", "%rd_out_row_off", "%rd_st_off", "%rd_st_row", "%rd_y_row",
                "%rd_read_row", "%rd_dst_row", "%rd_dy_row", "%rd_dread_row", "%rd_dw_row",
                "%rd_coff", "%rd_s_off", "%rd_tmp", "%rd_ptr", "%rd_ptr2", "%rd_optr", "%rd_or_ptrs",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &["%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_sdone", "%p_smem", "%p_lane0", "%p_w0", "%p_inw", "%p_t0",
                "%p_vec", "%p_cot_vec",
            ],
        ),
    ];
    if vec_bwd_fast || (spec.backward && (hooks.formed.is_some() || hooks.cotangent.is_some())) {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hsv", s_cnt));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hdp", s_cnt));
        if vec_bwd_fast {
            for s in 0..s_cnt {
                reg_decls.push(PtxRegDecl::bank(PtxType::F32, format!("%f_sv{s}_"), vlen_bwd as u32));
            }
        }
        if hooks.cotangent.is_some() {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hcs", s_cnt));
            if num_rowsums > 0 {
                reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hrs", num_rowsums * s_cnt));
            }
            if has_cot_vec {
                for (slot_idx, &(_, words)) in cot_vec_slots.iter().enumerate() {
                    reg_decls.push(PtxRegDecl::bank(PtxType::B32, format!("%r_ho{slot_idx}_"), words));
                }
                if cot_vec_slots.iter().any(|&(dt, _)| dt != ReductionIoDType::F32) {
                    reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_ho_ev", cot_vec_slots.len() as u32));
                }
            }
        }
    }

    finalize_planned_row_kernel(
        Emitter::MhcCollapsedNorm,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
    )
}

/// Emits fused multi-stream mixing / cross-pass memory blend kernel (forward or backward):
/// Extended options for Stage 4 `mhc_stream_mix` without altering Aeneas-extracted
/// [`MhcStreamMixSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MhcStreamMixOptions {
    /// On forward (`!spec.backward`), also emit per-row FP32 sum of squares
    /// `p_squares [R] = sum_{s, c} f32(round_io(out[r, s, c]))^2` in the same pass
    /// (fuses hyper-connection write + next-site `stream_mixes` RMS statistics).
    pub emit_squares: bool,
    /// Interpret `p_mix` (and `p_dmix` when `emit_param_grads = true`) in transposed `[from, to]`
    /// layout (`p_mix[j * S + i] == M[i, j]`, matching mHC `comb[j, k]`), eliminating explicit
    /// `[..., S, S]` transposes around `rime.mhc_stream_mix`.
    pub transpose_mix: bool,
    /// On backward (`spec.backward`), also consume forward `p_lanes [R, S*D]` and
    /// `p_branch [R, D]` and emit fused per-row FP32 `p_dmix [R, S*S]` and `p_drate [R, S]`
    /// in the same single HBM pass (cutting separate `dcomb`/`dpost` launches and re-reads).
    pub emit_param_grads: bool,
}

/// Emits fused multi-stream mixing / memory blend kernel:
/// caches `[S, S]` mixing matrix and `[S]` rate vector in SMEM once per row, then streams
/// all `S` lanes in a single pass with zero intermediate stream materialization.
pub fn emit_mhc_stream_mix_ptx(spec: MhcStreamMixSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_stream_mix_ptx_with_options(spec, MhcStreamMixOptions::default(), facts)
}

fn plan_mhc_stream_mix_inner(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<(MhcStreamMixLaunch, PlannedRowKernel), RowSpecError> {
    let launch = plan_mhc_stream_mix_launch(spec, opts, facts)?;
    let plan = launch.plan;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let smem_bytes = plan.total_smem_bytes;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let branch_mask = dtype_bit(io_to_buffer_dtype(spec.branch_dtype));
    let branch_same = (spec.branch_dtype == spec.io_dtype).then_some(0);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: s_cnt as u16 };

    let (params, arg_specs, ret_specs, param_roles, scalar_rules) = if !spec.backward {
        let mut params = vec![
            PtxParam { name: "p_lanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        ];
        let mut ret_specs = vec![FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_sd, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        }];
        let mut param_roles = vec![
            FormalParamRole::DeviceArg(0),
            FormalParamRole::DeviceArg(1),
            FormalParamRole::DeviceArg(2),
            FormalParamRole::DeviceArg(3),
            FormalParamRole::DeviceRet(0),
        ];
        let mut scalar_rules = vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
        ];
        if opts.emit_squares {
            params.push(PtxParam { name: "p_squares".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(1),
                dims: [eq_r, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceRet(1));
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
        ]);
        (
            params,
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: branch_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: branch_same },
            ],
            ret_specs,
            param_roles,
            scalar_rules,
        )
    } else if !opts.emit_param_grads {
        (
            vec![
                PtxParam { name: "p_dout".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dlanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dbranch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: branch_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: branch_same },
            ],
            vec![
                FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceArg(2),
                FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1),
                FormalParamRole::ScalarU32, FormalParamRole::ScalarU32,
            ],
            vec![
                ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
            ],
        )
    } else {
        (
            vec![
                PtxParam { name: "p_dout".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_lanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dlanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dbranch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dmix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_drate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: branch_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: branch_same },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: branch_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: Some(4) },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
            ],
            vec![
                FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceArg(2),
                FormalParamRole::DeviceArg(3), FormalParamRole::DeviceArg(4),
                FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1),
                FormalParamRole::DeviceRet(2), FormalParamRole::DeviceRet(3),
                FormalParamRole::ScalarU32, FormalParamRole::ScalarU32,
            ],
            vec![
                ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
            ],
        )
    };

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
    });
    let legalize_dtype = row_legalize_dtype(spec.io_dtype, &[spec.branch_dtype]);
    let planned = plan_row_kernel(
        spec.target_sm,
        legalize_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((launch, planned))
}

/// Plans a Stage 4 multi-stream mix / memory blend kernel without emitting PTX or auditing.
pub fn plan_mhc_stream_mix_with_facts(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_stream_mix_with_options(spec, MhcStreamMixOptions::default(), facts)
}

/// Plans a Stage 4 multi-stream mix / memory blend kernel with extended options (`emit_squares`).
pub fn plan_mhc_stream_mix_with_options(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_stream_mix_inner(spec, opts, facts).map(|(_, planned)| planned)
}

pub fn emit_mhc_stream_mix_ptx_with_facts(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mhc_stream_mix_ptx_with_options(spec, MhcStreamMixOptions::default(), facts)
}

pub fn emit_mhc_stream_mix_ptx_with_options(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (launch, planned) = plan_mhc_stream_mix_inner(spec, opts, facts)?;
    let plan = launch.plan;
    let red_off = launch.red_off;
    let tile_off = launch.tile_off;
    let k_tile = launch.k_tile;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let br_elem_bytes = spec.branch_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
    let br_tag = if spec.branch_dtype != spec.io_dtype {
        format!("_br_{}", spec.branch_dtype.tag())
    } else {
        String::new()
    };
    let sq_tag = if opts.emit_squares { "_sq" } else { "" };
    let tm_tag = if opts.transpose_mix { "_tm" } else { "" };
    let pg_tag = if k_tile > 0 {
        format!("_pg_k{k_tile}")
    } else if opts.emit_param_grads {
        "_pg".to_owned()
    } else {
        String::new()
    };
    let spec_key = format!(
        "rime_rows_{}_{}_{}{}_s{}_t{stride}{}{}{}{}_{}",
        if is_blend { "memblend" } else { "mhcmix" },
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        br_tag,
        s_cnt,
        sq_tag,
        tm_tag,
        pg_tag,
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_{}_{}_{}",
            if is_blend { "memblend" } else { "mhcmix" },
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let pg_in_regs = opts.emit_param_grads && s_cnt <= 4;
    let pg_in_smem = opts.emit_param_grads && s_cnt > 4;
    let mix_stride = launch.mix_stride;
    let mix_elems = s_cnt * mix_stride;
    let grad_count = ss + s_cnt;
    let grad_smem_elems = mix_elems + s_cnt;

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 fused multi-stream mixing / memory blend".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if !spec.backward {
        body.push("ld.param.u64 %rd_in, [p_lanes]; cvta.to.global.u64 %rd_in, %rd_in;".into());
        body.push("ld.param.u64 %rd_mix, [p_mix]; cvta.to.global.u64 %rd_mix, %rd_mix;".into());
        body.push("ld.param.u64 %rd_rate, [p_rate]; cvta.to.global.u64 %rd_rate, %rd_rate;".into());
        body.push("ld.param.u64 %rd_br, [p_branch]; cvta.to.global.u64 %rd_br, %rd_br;".into());
        body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
        if opts.emit_squares {
            body.push("ld.param.u64 %rd_sq, [p_squares]; cvta.to.global.u64 %rd_sq, %rd_sq;".into());
        }
    } else {
        body.push("ld.param.u64 %rd_in, [p_dout]; cvta.to.global.u64 %rd_in, %rd_in;".into());
        body.push("ld.param.u64 %rd_mix, [p_mix]; cvta.to.global.u64 %rd_mix, %rd_mix;".into());
        body.push("ld.param.u64 %rd_rate, [p_rate]; cvta.to.global.u64 %rd_rate, %rd_rate;".into());
        if opts.emit_param_grads {
            body.push("ld.param.u64 %rd_lanes, [p_lanes]; cvta.to.global.u64 %rd_lanes, %rd_lanes;".into());
            body.push("ld.param.u64 %rd_fwd_br, [p_branch]; cvta.to.global.u64 %rd_fwd_br, %rd_fwd_br;".into());
        }
        body.push("ld.param.u64 %rd_out, [p_dlanes]; cvta.to.global.u64 %rd_out, %rd_out;".into());
        body.push("ld.param.u64 %rd_br, [p_dbranch]; cvta.to.global.u64 %rd_br, %rd_br;".into());
        if opts.emit_param_grads {
            body.push("ld.param.u64 %rd_dmix, [p_dmix]; cvta.to.global.u64 %rd_dmix, %rd_dmix;".into());
            body.push("ld.param.u64 %rd_drate, [p_drate]; cvta.to.global.u64 %rd_drate, %rd_drate;".into());
        }
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    if opts.emit_squares || pg_in_regs {
        body.push("and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    }
    if opts.emit_squares {
        body.push("mov.f32 %f_sq, 0f00000000;".into());
    }
    if pg_in_regs {
        for idx in 0..ss {
            body.push(format!("mov.f32 %f_dm{idx}, 0f00000000;"));
        }
        for i in 0..s_cnt {
            body.push(format!("mov.f32 %f_dr{i}, 0f00000000;"));
        }
    }
    body.push("mov.u64 %rd_smem_tmp, smem_mix; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_rate_base, %r_smem_base, {};", mix_elems * 4));

    // Collaboratively load row's M[S*S] and rate[S] into SMEM using bank-conflict-free `mix_stride`
    // (transposing on load when `transpose_mix`).
    body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_mix, %rd_tmp;", ss * 4));
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_lm: setp.ge.u32 %p_done, %r_i, {ss}; @%p_done bra L_lme;"));
    body.push("mul.wide.u32 %rd_ptr, %r_i, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
    body.push("ld.global.f32 %f_m, [%rd_ptr];".into());
    if opts.transpose_mix {
        body.push(format!("div.u32 %r_j, %r_i, {s_cnt}; rem.u32 %r_off, %r_i, {s_cnt};"));
        body.push(format!("mad.lo.u32 %r_off, %r_off, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
    } else if mix_stride != s_cnt {
        body.push(format!("div.u32 %r_j, %r_i, {s_cnt}; rem.u32 %r_off, %r_i, {s_cnt};"));
        body.push(format!("mad.lo.u32 %r_off, %r_j, {mix_stride}, %r_off; shl.b32 %r_off, %r_off, 2;"));
    } else {
        body.push("shl.b32 %r_off, %r_i, 2;".into());
    }
    body.push("add.u32 %r_saddr, %r_smem_base, %r_off; st.shared.f32 [%r_saddr], %f_m;".into());
    body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_lm; L_lme:"));
    body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_rate, %rd_tmp;", s_cnt * 4));
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_lr: setp.ge.u32 %p_done, %r_i, {s_cnt}; @%p_done bra L_lre;"));
    body.push("mul.wide.u32 %rd_ptr, %r_i, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
    body.push("ld.global.f32 %f_r, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; st.shared.f32 [%r_saddr], %f_r;".into());
    body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_lr; L_lre: bar.sync 0;"));

    body.push("cvt.u64.u32 %rd_cols, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_br_row_off, %rd_row_el, {br_elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_st_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_st_off;".into());
    body.push("add.u64 %rd_br_row, %rd_br, %rd_br_row_off;".into());
    if opts.emit_param_grads {
        body.push("add.u64 %rd_lanes_row, %rd_lanes, %rd_st_off;".into());
        body.push("add.u64 %rd_fwd_br_row, %rd_fwd_br, %rd_br_row_off;".into());
    }

    let col_done_lbl = if opts.emit_squares || opts.emit_param_grads { "L_col_end" } else { "L_exit" };
    // Register-tiled coalesced vector fast path (`S <= 8`, or `S <= 4` with `emit_param_grads`,
    // `cols % vec_elems == 0`, per-pointer aligned): loads each input stream ONCE into registers
    // (`v4.b32` = 8 BF16/F16 elems for `S <= 4`, `v4.f32` / `v2.b32` = 4 elems for F32 or
    // `5 <= S <= 8`), computes all `S` output vectors from registers, and emits `S` coalesced
    // vector stores (eliminating S-fold global re-reads).
    let raw_vec = mhc_stream_mix_vec_elems_with_options(spec, opts);
    let vec_elems: u32 = if raw_vec > 1 { raw_vec } else { 0 };
    let emit_vec_store = |body: &mut Vec<String>, ptr: &str, srcs: &[String], dt: ReductionIoDType| {
        let refs: Vec<&str> = srcs.iter().map(String::as_str).collect();
        match (srcs.len(), dt) {
            (8, ReductionIoDType::Bf16 | ReductionIoDType::F16)
            | (4, ReductionIoDType::F32) => emit_v4_global_store_from_f32(body, ptr, &refs, dt),
            (8, ReductionIoDType::F32) => {
                emit_v4_global_store_from_f32(body, ptr, &refs[0..4], dt);
                body.push(format!("add.u64 %rd_vptr, {ptr}, 16;"));
                emit_v4_global_store_from_f32(body, "%rd_vptr", &refs[4..8], dt);
            }
            (4, ReductionIoDType::Bf16 | ReductionIoDType::F16) => {
                emit_v2_global_store_from_f32(body, ptr, &refs, dt);
            }
            _ => unreachable!(),
        }
    };
    let out_regs: Vec<String> = (0..(vec_elems as usize)).map(|k| format!("%f_vo{k}")).collect();
    let io_align = (vec_elems * elem_bytes).min(16);
    let io_words = if vec_elems > 0 { (vec_elems * elem_bytes) / 4 } else { 0 };
    let br_words = if vec_elems > 0 { (vec_elems * br_elem_bytes) / 4 } else { 0 };
    if vec_elems > 0 {
        let emit_raw_ld = |body: &mut Vec<String>, pfx: &str, ptr: &str, words: u32| match words {
            8 => {
                body.push(format!("ld.global.v4.b32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [{ptr}];"));
                body.push(format!("add.u64 %rd_vptr, {ptr}, 16;"));
                body.push(format!("ld.global.v4.b32 {{{pfx}4, {pfx}5, {pfx}6, {pfx}7}}, [%rd_vptr];"));
            }
            4 => body.push(format!("ld.global.v4.b32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [{ptr}];")),
            2 => body.push(format!("ld.global.v2.b32 {{{pfx}0, {pfx}1}}, [{ptr}];")),
            other => unreachable!("unsupported mhc_stream_mix vector word count: {other}"),
        };
        let emit_raw_st = |body: &mut Vec<String>, ptr: &str, pfx: &str, words: u32| match words {
            8 => {
                body.push(format!("st.global.v4.b32 [{ptr}], {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}};"));
                body.push(format!("add.u64 %rd_vptr, {ptr}, 16;"));
                body.push(format!("st.global.v4.b32 [%rd_vptr], {{{pfx}4, {pfx}5, {pfx}6, {pfx}7}};"));
            }
            4 => body.push(format!("st.global.v4.b32 [{ptr}], {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}};")),
            2 => body.push(format!("st.global.v2.b32 [{ptr}], {{{pfx}0, {pfx}1}};")),
            other => unreachable!("unsupported mhc_stream_mix vector word count: {other}"),
        };
        let br_align = (vec_elems * br_elem_bytes).min(16);
        body.push("mov.u64 %rd_al, 0;".into());
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_in_row", io_align);
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_out_row", io_align);
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_br_row", br_align);
        if opts.emit_param_grads {
            emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_lanes_row", io_align);
            emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_fwd_br_row", br_align);
        }
        body.push("cvt.u32.u64 %r_vtmp, %rd_al; and.b32 %r_vtmp, %r_vtmp, 15;".into());
        body.push(format!("and.b32 %r_off, %r_cols, {}; or.b32 %r_vtmp, %r_vtmp, %r_off;", vec_elems - 1));
        body.push("setp.eq.u32 %p_vec, %r_vtmp, 0; @!%p_vec bra L_col_scalar;".into());
        body.push(format!("mul.wide.u32 %rd_col, %r_tid, {vec_elems};"));
        body.push(format!("L_vcol: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra {col_done_lbl};"));
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_br_coff, %rd_col, {br_elem_bytes};"));
        // Load all `S` input streams ONCE into packed `.b32` registers (`16` regs for `S=4` BF16
        // instead of `32` unpacked F32 regs), transform pair-by-pair in place, then emit `S`
        // coalesced vector stores.
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
        for s in 0..s_cnt {
            if s > 0 {
                body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
            }
            emit_raw_ld(&mut body, &format!("%b_vs{s}_"), "%rd_ptr", io_words);
        }
        if !spec.backward {
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_raw_ld(&mut body, "%b_vbr", "%rd_ptr", br_words);
            for p in 0..(vec_elems / 2) {
                for s in 0..s_cnt {
                    emit_unpack_b32_pair(
                        &mut body,
                        &format!("%b_vs{s}_"),
                        &format!("%f_s{s}_0"),
                        &format!("%f_s{s}_1"),
                        p,
                        spec.io_dtype,
                    );
                }
                emit_unpack_b32_pair(&mut body, "%b_vbr", "%f_br0", "%f_br1", p, spec.branch_dtype);
                for i in 0..s_cnt {
                    body.push("mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000;".into());
                    for j in 0..s_cnt {
                        let m_off = (i * mix_stride + j) * 4;
                        body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {m_off}];"));
                        body.push(format!("fma.rn.f32 %f_o0, %f_m, %f_s{j}_0, %f_o0;"));
                        body.push(format!("fma.rn.f32 %f_o1, %f_m, %f_s{j}_1, %f_o1;"));
                    }
                    body.push(format!("ld.shared.f32 %f_r, [%r_rate_base + {}];", i * 4));
                    if is_blend {
                        body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
                        body.push("mul.f32 %f_o0, %f_omr, %f_o0; mul.f32 %f_o1, %f_omr, %f_o1;".into());
                    }
                    body.push("fma.rn.f32 %f_o0, %f_r, %f_br0, %f_o0; fma.rn.f32 %f_o1, %f_r, %f_br1, %f_o1;".into());
                    emit_pack_b32_pair(&mut body, "%f_o0", "%f_o1", &format!("%b_vs{i}_"), p, spec.io_dtype);
                }
            }
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
            for i in 0..s_cnt {
                if i > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                if opts.emit_squares {
                    // Preserve exact stream-outer / lane-inner FP32 sum order over rounded outputs.
                    for p in 0..(vec_elems / 2) {
                        emit_unpack_b32_pair(&mut body, &format!("%b_vs{i}_"), "%f_o0", "%f_o1", p, spec.io_dtype);
                        body.push("fma.rn.f32 %f_sq, %f_o0, %f_o0, %f_sq; fma.rn.f32 %f_sq, %f_o1, %f_o1, %f_sq;".into());
                    }
                }
                emit_raw_st(&mut body, "%rd_ptr", &format!("%b_vs{i}_"), io_words);
            }
        } else {
            // Backward: dbranch = sum_i rate[i] * dout[i]; dlanes[j] = sum_i M[i,j] * (1-r[i] if blend) * dout[i].
            // When `emit_param_grads`, also load forward `lanes` and `branch` once and accumulate
            // per-row FP32 `dmix` and `drate` in the exact same single HBM pass.
            if opts.emit_param_grads {
                body.push("add.u64 %rd_ptr, %rd_lanes_row, %rd_coff;".into());
                for s in 0..s_cnt {
                    if s > 0 {
                        body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                    }
                    emit_raw_ld(&mut body, &format!("%b_vl{s}_"), "%rd_ptr", io_words);
                }
                body.push("add.u64 %rd_ptr, %rd_fwd_br_row, %rd_br_coff;".into());
                emit_raw_ld(&mut body, "%b_vbr", "%rd_ptr", br_words);
            }
            for p in 0..(vec_elems / 2) {
                for i in 0..s_cnt {
                    emit_unpack_b32_pair(
                        &mut body,
                        &format!("%b_vs{i}_"),
                        &format!("%f_s{i}_0"),
                        &format!("%f_s{i}_1"),
                        p,
                        spec.io_dtype,
                    );
                }
                if opts.emit_param_grads {
                    emit_unpack_b32_pair(&mut body, "%b_vbr", "%f_br0", "%f_br1", p, spec.branch_dtype);
                    if is_blend {
                        for i in 0..s_cnt {
                            body.push(format!("mov.f32 %f_mx{i}_0, 0f00000000; mov.f32 %f_mx{i}_1, 0f00000000;"));
                        }
                    }
                    for j in 0..s_cnt {
                        emit_unpack_b32_pair(
                            &mut body,
                            &format!("%b_vl{j}_"),
                            "%f_l0",
                            "%f_l1",
                            p,
                            spec.io_dtype,
                        );
                        for i in 0..s_cnt {
                            let idx = i * s_cnt + j;
                            body.push(format!("fma.rn.f32 %f_dm{idx}, %f_s{i}_0, %f_l0, %f_dm{idx};"));
                            body.push(format!("fma.rn.f32 %f_dm{idx}, %f_s{i}_1, %f_l1, %f_dm{idx};"));
                            if is_blend {
                                body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {}];", (i * mix_stride + j) * 4));
                                body.push(format!("fma.rn.f32 %f_mx{i}_0, %f_m, %f_l0, %f_mx{i}_0;"));
                                body.push(format!("fma.rn.f32 %f_mx{i}_1, %f_m, %f_l1, %f_mx{i}_1;"));
                            }
                        }
                    }
                    for i in 0..s_cnt {
                        let (r0, r1) = if is_blend {
                            body.push(format!("sub.f32 %f_o0, %f_br0, %f_mx{i}_0; sub.f32 %f_o1, %f_br1, %f_mx{i}_1;"));
                            ("%f_o0", "%f_o1")
                        } else {
                            ("%f_br0", "%f_br1")
                        };
                        body.push(format!("fma.rn.f32 %f_dr{i}, %f_s{i}_0, {r0}, %f_dr{i};"));
                        body.push(format!("fma.rn.f32 %f_dr{i}, %f_s{i}_1, {r1}, %f_dr{i};"));
                    }
                }
                body.push("mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000;".into());
                for i in 0..s_cnt {
                    body.push(format!("ld.shared.f32 %f_r, [%r_rate_base + {}];", i * 4));
                    body.push(format!("fma.rn.f32 %f_o0, %f_r, %f_s{i}_0, %f_o0;"));
                    body.push(format!("fma.rn.f32 %f_o1, %f_r, %f_s{i}_1, %f_o1;"));
                    if is_blend {
                        body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
                        body.push(format!("mul.f32 %f_s{i}_0, %f_omr, %f_s{i}_0; mul.f32 %f_s{i}_1, %f_omr, %f_s{i}_1;"));
                    }
                }
                emit_pack_b32_pair(&mut body, "%f_o0", "%f_o1", "%b_vbr", p, spec.branch_dtype);
                for j in 0..s_cnt {
                    body.push("mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000;".into());
                    for i in 0..s_cnt {
                        let m_off = (i * mix_stride + j) * 4;
                        body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {m_off}];"));
                        body.push(format!("fma.rn.f32 %f_o0, %f_m, %f_s{i}_0, %f_o0;"));
                        body.push(format!("fma.rn.f32 %f_o1, %f_m, %f_s{i}_1, %f_o1;"));
                    }
                    emit_pack_b32_pair(&mut body, "%f_o0", "%f_o1", &format!("%b_vs{j}_"), p, spec.io_dtype);
                }
            }
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_raw_st(&mut body, "%rd_ptr", "%b_vbr", br_words);
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
            for j in 0..s_cnt {
                if j > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                emit_raw_st(&mut body, "%rd_ptr", &format!("%b_vs{j}_"), io_words);
            }
        }
        body.push(format!("add.u64 %rd_col, %rd_col, {}; bra L_vcol;", u64::from(stride) * u64::from(vec_elems)));
        body.push("L_col_scalar:".into());
    }
    let emit_fwd_stream_elem = |body: &mut Vec<String>, col_reg: &str, load_br: bool, tag: &str| {
        body.push(format!("mul.lo.u64 %rd_coff, {col_reg}, {elem_bytes};"));
        if load_br {
            body.push(format!("mul.lo.u64 %rd_br_coff, {col_reg}, {br_elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_scalar_load_to_f32(body, "%f_br", "%rd_ptr", spec.branch_dtype);
        }
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_j, 0;".into());
        body.push(format!("L_fj_{tag}: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra L_fje_{tag};"));
        body.push(format!("mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
        body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc;".into());
        body.push(format!("add.u32 %r_j, %r_j, 1; bra L_fj_{tag}; L_fje_{tag}:"));
        if is_blend {
            body.push("mul.f32 %f_acc, %f_omr, %f_acc;".into());
        }
        body.push("fma.rn.f32 %f_acc, %f_r, %f_br, %f_acc;".into());
        if opts.emit_squares {
            // Round to `io_dtype` first so squares match reading back the written streams bit-for-bit.
            emit_round_to_io_f32(body, "%f_acc", spec.io_dtype);
            body.push("fma.rn.f32 %f_sq, %f_acc, %f_acc, %f_sq;".into());
        }
    };
    if !spec.backward && opts.emit_squares && vec_elems > 0 {
        // Chunked 64-bit scalar fallback preserving exact `L_vcol` per-thread column grouping and
        // stream-outer / lane-inner `emit_squares` FP32 order, while coalescing aligned full-chunk
        // output stores via `emit_vec_store` (`coalesced-stores` certified).
        body.push(format!("mul.wide.u32 %rd_col, %r_tid, {vec_elems};"));
        body.push(format!("L_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra {col_done_lbl};"));
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_fi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_col_n;"));
        body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
        if is_blend {
            body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
        }
        for (k, out_r) in out_regs.iter().enumerate() {
            if k == 0 {
                body.push("mov.u64 %rd_c, %rd_col;".into());
            } else {
                body.push(format!("add.u64 %rd_c, %rd_col, {k}; setp.ge.u64 %p_kd, %rd_c, %rd_cols; @%p_kd bra L_fk_end;"));
            }
            emit_fwd_stream_elem(&mut body, "%rd_c", true, &format!("k{k}"));
            body.push(format!("mov.f32 {out_r}, %f_acc;"));
        }
        body.push("L_fk_end:".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        body.push(format!("add.u64 %rd_c, %rd_col, {vec_elems}; setp.le.u64 %p_kd, %rd_c, %rd_cols;"));
        body.push(format!("cvt.u32.u64 %r_vtmp, %rd_ptr; and.b32 %r_vtmp, %r_vtmp, {};", io_align - 1));
        body.push("setp.eq.u32 %p_jd, %r_vtmp, 0; and.pred %p_kd, %p_kd, %p_jd; @!%p_kd bra L_fs_sc;".into());
        emit_vec_store(&mut body, "%rd_ptr", &out_regs, spec.io_dtype);
        body.push("bra L_fi_n; L_fs_sc:".into());
        let half = (vec_elems as usize) / 2;
        let half_bytes = (half as u32) * elem_bytes;
        for h in 0..2usize {
            let base = h * half;
            if h == 1 {
                body.push(format!("add.u64 %rd_c, %rd_col, {base}; setp.ge.u64 %p_kd, %rd_c, %rd_cols; @%p_kd bra L_fi_n;"));
            }
            let hptr = if h == 0 {
                "%rd_ptr"
            } else {
                body.push(format!("add.u64 %rd_vptr, %rd_ptr, {};", (base as u32) * elem_bytes));
                "%rd_vptr"
            };
            let hregs: Vec<&str> = out_regs[base..base + half].iter().map(String::as_str).collect();
            body.push(format!("add.u64 %rd_c, %rd_col, {}; setp.le.u64 %p_kd, %rd_c, %rd_cols;", base + half));
            body.push(format!("cvt.u32.u64 %r_vtmp, {hptr}; and.b32 %r_vtmp, %r_vtmp, {};", half_bytes - 1));
            body.push(format!("setp.eq.u32 %p_jd, %r_vtmp, 0; and.pred %p_kd, %p_kd, %p_jd; @!%p_kd bra L_fs_h{h}_sc;"));
            if half_bytes == 8 {
                emit_v2_global_store_from_f32(&mut body, hptr, &hregs, spec.io_dtype);
            } else {
                emit_b32_global_store_from_f32(&mut body, hptr, &hregs, spec.io_dtype);
            }
            body.push(format!("bra L_fs_h{h}_done; L_fs_h{h}_sc:"));
            for (j, out_r) in hregs.iter().enumerate() {
                let k = base + j;
                if k == 0 {
                    emit_scalar_store_from_f32(&mut body, "%rd_ptr", out_r, spec.io_dtype);
                } else {
                    body.push(format!("add.u64 %rd_c, %rd_col, {k}; setp.ge.u64 %p_kd, %rd_c, %rd_cols; @%p_kd bra L_fi_n;"));
                    body.push(format!("add.u64 %rd_vptr, %rd_ptr, {};", (k as u32) * elem_bytes));
                    emit_scalar_store_from_f32(&mut body, "%rd_vptr", out_r, spec.io_dtype);
                }
            }
            body.push(format!("L_fs_h{h}_done:"));
        }
        body.push("L_fi_n: add.u32 %r_i, %r_i, 1; bra L_fi;".into());
        body.push(format!("L_col_n: add.u64 %rd_col, %rd_col, {}; bra L_col;", u64::from(stride) * u64::from(vec_elems)));
    } else {
        // Warp-coalesced 64-bit scalar fallback (backward, or forward without vector-matched squares).
        if !pg_in_smem {
            body.push("cvt.u64.u32 %rd_col, %r_tid;".into());
            body.push(format!("L_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra {col_done_lbl};"));
            body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
            body.push(format!("mul.lo.u64 %rd_br_coff, %rd_col, {br_elem_bytes};"));
        }
        if !spec.backward {
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_br", "%rd_ptr", spec.branch_dtype);
            body.push("mov.u32 %r_i, 0;".into());
            body.push(format!("L_fi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_col_n;"));
            body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
            if is_blend {
                body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
            }
            emit_fwd_stream_elem(&mut body, "%rd_col", false, "sc");
            body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
            body.push("add.u32 %r_i, %r_i, 1; bra L_fi;".into());
        } else if pg_in_regs {
            // Scalar fallback (`S <= 4`, `emit_param_grads = true`): register-accumulates `dmix`
            // and `drate` into the exact same `%f_dm*`/`%f_dr*` bank reduced at `L_col_end`.
            body.push("add.u64 %rd_ptr, %rd_fwd_br_row, %rd_br_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_br", "%rd_ptr", spec.branch_dtype);
            body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
            for i in 0..s_cnt {
                if i > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                emit_scalar_load_to_f32(&mut body, &format!("%f_s{i}_0"), "%rd_ptr", spec.io_dtype);
            }
            if is_blend {
                for i in 0..s_cnt {
                    body.push(format!("mov.f32 %f_mx{i}_0, 0f00000000;"));
                }
            }
            body.push("add.u64 %rd_ptr, %rd_lanes_row, %rd_coff;".into());
            for j in 0..s_cnt {
                if j > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                emit_scalar_load_to_f32(&mut body, "%f_l0", "%rd_ptr", spec.io_dtype);
                for i in 0..s_cnt {
                    let idx = i * s_cnt + j;
                    body.push(format!("fma.rn.f32 %f_dm{idx}, %f_s{i}_0, %f_l0, %f_dm{idx};"));
                    if is_blend {
                        body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {}];", (i * mix_stride + j) * 4));
                        body.push(format!("fma.rn.f32 %f_mx{i}_0, %f_m, %f_l0, %f_mx{i}_0;"));
                    }
                }
            }
            for i in 0..s_cnt {
                let term = if is_blend {
                    body.push(format!("sub.f32 %f_acc, %f_br, %f_mx{i}_0;"));
                    "%f_acc"
                } else {
                    "%f_br"
                };
                body.push(format!("fma.rn.f32 %f_dr{i}, %f_s{i}_0, {term}, %f_dr{i};"));
            }
            body.push("mov.f32 %f_acc, 0f00000000;".into());
            for i in 0..s_cnt {
                body.push(format!("ld.shared.f32 %f_r, [%r_rate_base + {}];", i * 4));
                body.push(format!("fma.rn.f32 %f_acc, %f_r, %f_s{i}_0, %f_acc;"));
                if is_blend {
                    body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
                    body.push(format!("mul.f32 %f_s{i}_0, %f_omr, %f_s{i}_0;"));
                }
            }
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.branch_dtype);
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
            for j in 0..s_cnt {
                if j > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                for i in 0..s_cnt {
                    body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {}];", (i * mix_stride + j) * 4));
                    body.push(format!("fma.rn.f32 %f_acc, %f_m, %f_s{i}_0, %f_acc;"));
                }
                emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
            }
        } else {
            let emit_scalar_bwd_io = |body: &mut Vec<String>, done_lbl: &str| {
                body.push("mov.f32 %f_br, 0f00000000; mov.u32 %r_i, 0;".into());
                body.push(format!("L_bbr: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_bbre;"));
                body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
                body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
                body.push("fma.rn.f32 %f_br, %f_r, %f_v, %f_br;".into());
                body.push("add.u32 %r_i, %r_i, 1; bra L_bbr; L_bbre:".into());
                body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_br", spec.branch_dtype);

                body.push("mov.u32 %r_j, 0;".into());
                body.push(format!("L_bj: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra {done_lbl};"));
                body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_i, 0;".into());
                body.push(format!("L_bi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_bie;"));
                body.push(format!("mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
                body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
                body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
                if is_blend {
                    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
                    body.push("sub.f32 %f_omr, 0f3f800000, %f_r; mul.f32 %f_v, %f_omr, %f_v;".into());
                }
                body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc;".into());
                body.push("add.u32 %r_i, %r_i, 1; bra L_bi; L_bie:".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
                body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_acc", spec.io_dtype);
                body.push("add.u32 %r_j, %r_j, 1; bra L_bj;".into());
            };
            if pg_in_smem {
                // Single-read column-tiled `S > 4` `emit_param_grads = true` path:
                // stages each `k_tile`-wide column slice of `dout[S]`, `lanes[S]`, and `fwd_br`
                // ONCE into bank-conflict-free odd-stride (`k_stride = k_tile | 1`) SMEM, then
                // computes `dbranch`, `dlanes`, and CTA-wide `smem_grad[S*S+S]` directly from SMEM.
                let k_stride = launch.k_stride;
                let dout_off = tile_off;
                let lanes_off = tile_off + s_cnt * k_stride * 4;
                let br_off = lanes_off + s_cnt * k_stride * 4;
                let k_shift = k_tile.trailing_zeros();
                let k_mask = k_tile - 1;
                let sk_elems = s_cnt * k_tile;
                let k_row_bytes = k_stride * 4;

                body.push("mov.u32 %r_k, %r_tid;".into());
                body.push(format!("L_pg_z: setp.ge.u32 %p_done, %r_k, {grad_smem_elems}; @%p_done bra L_pg_z_done;"));
                body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_smem_base, %r_off;".into());
                body.push(format!("st.shared.f32 [%r_saddr + {red_off}], 0f00000000;"));
                body.push(format!("add.u32 %r_k, %r_k, {stride}; bra L_pg_z; L_pg_z_done:"));

                body.push("mov.u64 %rd_col_base, 0;".into());
                body.push("L_pg_col: setp.ge.u64 %p_done, %rd_col_base, %rd_cols; @%p_done bra L_col_end;".into());
                body.push("sub.u64 %rd_tmp, %rd_cols, %rd_col_base;".into());
                body.push(format!("setp.gt.u64 %p_in, %rd_tmp, {k_tile}; @%p_in mov.u64 %rd_tmp, {k_tile};"));
                body.push(format!("cvt.u32.u64 %r_tlen, %rd_tmp; min.u32 %r_tlen, %r_tlen, {k_tile};"));

                // Phase 1: Cooperative single global load of `dout[S][tlen]`, `lanes[S][tlen]`, `fwd_br[tlen]`.
                body.push("mov.u32 %r_k, %r_tid;".into());
                body.push(format!("L_pg_st: setp.ge.u32 %p_done, %r_k, {sk_elems}; @%p_done bra L_pg_ste;"));
                body.push(format!("shr.u32 %r_i, %r_k, {k_shift}; and.b32 %r_t, %r_k, {k_mask};"));
                body.push("setp.ge.u32 %p_in, %r_t, %r_tlen; @%p_in bra L_pg_stn;".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_t; add.u64 %rd_col, %rd_col_base, %rd_tmp;".into());
                body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
                body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
                body.push(format!("mad.lo.u32 %r_off, %r_i, {k_stride}, %r_t; shl.b32 %r_off, %r_off, 2;"));
                body.push("add.u32 %r_saddr, %r_smem_base, %r_off;".into());
                body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
                body.push(format!("st.shared.f32 [%r_saddr + {dout_off}], %f_v;"));
                body.push("add.u64 %rd_ptr, %rd_lanes_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
                body.push(format!("st.shared.f32 [%r_saddr + {lanes_off}], %f_v;"));
                body.push(format!("L_pg_stn: add.u32 %r_k, %r_k, {stride}; bra L_pg_st; L_pg_ste:"));

                body.push("mov.u32 %r_t, %r_tid;".into());
                body.push("L_pg_sbr: setp.ge.u32 %p_done, %r_t, %r_tlen; @%p_done bra L_pg_sbre;".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_t; add.u64 %rd_col, %rd_col_base, %rd_tmp;".into());
                body.push(format!("mul.lo.u64 %rd_br_coff, %rd_col, {br_elem_bytes};"));
                body.push("add.u64 %rd_ptr, %rd_fwd_br_row, %rd_br_coff;".into());
                emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.branch_dtype);
                body.push("shl.b32 %r_off, %r_t, 2; add.u32 %r_saddr, %r_smem_base, %r_off;".into());
                body.push(format!("st.shared.f32 [%r_saddr + {br_off}], %f_v;"));
                body.push(format!("add.u32 %r_t, %r_t, {stride}; bra L_pg_sbr; L_pg_sbre: bar.sync 0;"));

                // Phase 2a: Compute and store `dbranch` and `dlanes` purely from SMEM.
                body.push("mov.u32 %r_t, %r_tid;".into());
                body.push("L_pg_dbr: setp.ge.u32 %p_done, %r_t, %r_tlen; @%p_done bra L_pg_dbre;".into());
                body.push("mov.f32 %f_br, 0f00000000; mov.u32 %r_i, 0;".into());
                body.push(format!("L_pg_dbri: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_pg_dbrie;"));
                body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
                body.push(format!("mad.lo.u32 %r_off, %r_i, {k_stride}, %r_t; shl.b32 %r_off, %r_off, 2;"));
                body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_v, [%r_saddr + {dout_off}];"));
                body.push("fma.rn.f32 %f_br, %f_r, %f_v, %f_br; add.u32 %r_i, %r_i, 1; bra L_pg_dbri; L_pg_dbrie:".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_t; add.u64 %rd_col, %rd_col_base, %rd_tmp;".into());
                body.push(format!("mul.lo.u64 %rd_br_coff, %rd_col, {br_elem_bytes};"));
                body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
                emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_br", spec.branch_dtype);
                body.push(format!("add.u32 %r_t, %r_t, {stride}; bra L_pg_dbr; L_pg_dbre:"));

                body.push("mov.u32 %r_k, %r_tid;".into());
                body.push(format!("L_pg_din: setp.ge.u32 %p_done, %r_k, {sk_elems}; @%p_done bra L_pg_dine;"));
                body.push(format!("shr.u32 %r_j, %r_k, {k_shift}; and.b32 %r_t, %r_k, {k_mask};"));
                body.push("setp.ge.u32 %p_in, %r_t, %r_tlen; @%p_in bra L_pg_dinn;".into());
                body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_i, 0;".into());
                body.push(format!("L_pg_dini: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_pg_dinie;"));
                body.push(format!("mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
                body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
                body.push(format!("mad.lo.u32 %r_off, %r_i, {k_stride}, %r_t; shl.b32 %r_off, %r_off, 2;"));
                body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_v, [%r_saddr + {dout_off}];"));
                if is_blend {
                    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
                    body.push("sub.f32 %f_omr, 0f3f800000, %f_r; mul.f32 %f_v, %f_omr, %f_v;".into());
                }
                body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc; add.u32 %r_i, %r_i, 1; bra L_pg_dini; L_pg_dinie:".into());
                body.push("cvt.u64.u32 %rd_tmp, %r_t; add.u64 %rd_col, %rd_col_base, %rd_tmp;".into());
                body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
                body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
                body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
                body.push(format!("L_pg_dinn: add.u32 %r_k, %r_k, {stride}; bra L_pg_din; L_pg_dine:"));

                // Phase 2b: Accumulate CTA-wide `smem_grad` (`dmix[i * mix_stride + j]` + `drate[mix_elems + i]`)
                // across `0..%r_tlen` from SMEM with zero bank conflicts.
                body.push("mov.u32 %r_k, %r_tid;".into());
                body.push(format!("L_pg_grad: setp.ge.u32 %p_done, %r_k, {grad_count}; @%p_done bra L_pg_grade;"));
                body.push(format!("setp.lt.u32 %p_id, %r_k, {ss}; @!%p_id bra L_pg_gdr;"));
                body.push(format!("div.u32 %r_i, %r_k, {s_cnt}; rem.u32 %r_j, %r_k, {s_cnt};"));
                body.push(format!("mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
                body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_acc, [%r_saddr + {red_off}];"));
                body.push(format!("mul.lo.u32 %r_off, %r_i, {k_row_bytes}; add.u32 %r_drow, %r_smem_base, %r_off; add.u32 %r_drow, %r_drow, {dout_off};"));
                body.push(format!("mul.lo.u32 %r_off, %r_j, {k_row_bytes}; add.u32 %r_lrow, %r_smem_base, %r_off; add.u32 %r_lrow, %r_lrow, {lanes_off};"));
                body.push("mov.u32 %r_t, 0;".into());
                body.push("L_pg_dmt: setp.ge.u32 %p_kd, %r_t, %r_tlen; @%p_kd bra L_pg_dms;".into());
                body.push("ld.shared.f32 %f_v, [%r_drow]; ld.shared.f32 %f_br, [%r_lrow];".into());
                body.push("fma.rn.f32 %f_acc, %f_v, %f_br, %f_acc;".into());
                body.push("add.u32 %r_drow, %r_drow, 4; add.u32 %r_lrow, %r_lrow, 4; add.u32 %r_t, %r_t, 1; bra L_pg_dmt;".into());
                body.push(format!("L_pg_dms: mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
                body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; st.shared.f32 [%r_saddr + {red_off}], %f_acc; bra L_pg_gn;"));
                body.push(format!("L_pg_gdr: sub.u32 %r_i, %r_k, {ss};"));
                body.push(format!("add.u32 %r_off, %r_i, {mix_elems}; shl.b32 %r_off, %r_off, 2;"));
                body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_acc, [%r_saddr + {red_off}];"));
                body.push(format!("mul.lo.u32 %r_off, %r_i, {k_row_bytes}; add.u32 %r_drow, %r_smem_base, %r_off; add.u32 %r_drow, %r_drow, {dout_off};"));
                body.push(format!("add.u32 %r_lrow, %r_smem_base, {br_off}; mov.u32 %r_t, 0;"));
                body.push("L_pg_drt: setp.ge.u32 %p_kd, %r_t, %r_tlen; @%p_kd bra L_pg_drs;".into());
                body.push("ld.shared.f32 %f_v, [%r_drow]; ld.shared.f32 %f_br, [%r_lrow];".into());
                if is_blend {
                    body.push("mov.f32 %f_mx, 0f00000000; mov.u32 %r_j, 0;".into());
                    body.push(format!("L_pg_mx: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra L_pg_mxe;"));
                    body.push(format!("mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j; shl.b32 %r_off, %r_off, 2;"));
                    body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
                    body.push(format!("mad.lo.u32 %r_off, %r_j, {k_stride}, %r_t; shl.b32 %r_off, %r_off, 2;"));
                    body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_r, [%r_saddr + {lanes_off}];"));
                    body.push("fma.rn.f32 %f_mx, %f_m, %f_r, %f_mx; add.u32 %r_j, %r_j, 1; bra L_pg_mx; L_pg_mxe:".into());
                    body.push("sub.f32 %f_br, %f_br, %f_mx;".into());
                }
                body.push("fma.rn.f32 %f_acc, %f_v, %f_br, %f_acc;".into());
                body.push("add.u32 %r_drow, %r_drow, 4; add.u32 %r_lrow, %r_lrow, 4; add.u32 %r_t, %r_t, 1; bra L_pg_drt;".into());
                body.push(format!("L_pg_drs: add.u32 %r_off, %r_i, {mix_elems}; shl.b32 %r_off, %r_off, 2;"));
                body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; st.shared.f32 [%r_saddr + {red_off}], %f_acc;"));
                body.push(format!("L_pg_gn: add.u32 %r_k, %r_k, {stride}; bra L_pg_grad; L_pg_grade: bar.sync 0;"));
                body.push(format!("add.u64 %rd_col_base, %rd_col_base, {k_tile}; bra L_pg_col;"));
            } else {
                emit_scalar_bwd_io(&mut body, "L_col_n");
            }
        }
        if !pg_in_smem {
            body.push(format!("L_col_n: add.u64 %rd_col, %rd_col, {stride}; bra L_col;"));
        }
    }
    if opts.emit_squares {
        body.push("L_col_end:".into());
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_sq_tot", ReduceOp::Sum, plan.warps_per_block, red_off, "mm_sq");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_exit;".into());
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_sq, %rd_ptr; st.global.f32 [%rd_ptr], %f_sq_tot;".into());
    } else if pg_in_regs {
        body.push("L_col_end:".into());
        let reg_names: Vec<String> = (0..ss)
            .map(|idx| format!("%f_dm{idx}"))
            .chain((0..s_cnt).map(|i| format!("%f_dr{i}")))
            .collect();
        let pairs: Vec<(&str, &str)> = reg_names.iter().map(|s| (s.as_str(), s.as_str())).collect();
        emit_block_reduce_f32_batch(
            &mut body,
            &pairs,
            ReduceOp::Sum,
            plan.warps_per_block,
            red_off,
            "mm_pg",
            false,
        );
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_exit;".into());
        // Apply `(1 - r_i)` scaling for `MemoryBlend` and gather `dmix`/`drate` in contiguous
        // output order so thread 0 drains them via aligned 128-bit `v4.f32` / 64-bit `v2.f32`
        // stores (`CoalescedStores`-clean) with an element-aligned scalar fallback.
        if is_blend {
            for i in 0..s_cnt {
                body.push(format!("ld.shared.f32 %f_r, [%r_rate_base + {}]; sub.f32 %f_omr, 0f3f800000, %f_r;", i * 4));
                for j in 0..s_cnt {
                    let idx = i * s_cnt + j;
                    body.push(format!("mul.f32 %f_dm{idx}, %f_dm{idx}, %f_omr;"));
                }
            }
        }
        let dmix_ordered: Vec<String> = (0..s_cnt)
            .flat_map(|r| {
                (0..s_cnt).map(move |c| {
                    let src_idx = if opts.transpose_mix { c * s_cnt + r } else { r * s_cnt + c };
                    format!("%f_dm{src_idx}")
                })
            })
            .collect();
        let drate_ordered: Vec<String> = (0..s_cnt).map(|i| format!("%f_dr{i}")).collect();
        let emit_f32_row_drain = |body: &mut Vec<String>, regs: &[String], tag: &str| {
            let refs: Vec<&str> = regs.iter().map(String::as_str).collect();
            let total_bytes = (refs.len() as u32) * 4;
            if total_bytes < 8 {
                if let Some(&r0) = refs.first() {
                    body.push(format!("st.global.f32 [%rd_ptr], {r0};"));
                }
                return;
            }
            let req_align = if total_bytes >= 16 { 16u32 } else { 8u32 };
            body.push(format!(
                "cvt.u32.u64 %r_vtmp, %rd_ptr; and.b32 %r_vtmp, %r_vtmp, {}; setp.eq.u32 %p_done, %r_vtmp, 0; @!%p_done bra L_{tag}_sc;",
                req_align - 1
            ));
            let mut idx = 0usize;
            let mut off = 0u32;
            while idx < refs.len() {
                let ptr = if off == 0 {
                    "%rd_ptr"
                } else {
                    body.push(format!("add.u64 %rd_tmp, %rd_ptr, {off};"));
                    "%rd_tmp"
                };
                let rem = refs.len() - idx;
                if rem >= 4 {
                    emit_v4_global_store_from_f32(body, ptr, &refs[idx..idx + 4], ReductionIoDType::F32);
                    idx += 4;
                    off += 16;
                } else if rem >= 2 {
                    emit_v2_global_store_from_f32(body, ptr, &refs[idx..idx + 2], ReductionIoDType::F32);
                    idx += 2;
                    off += 8;
                } else {
                    body.push(format!("st.global.f32 [{ptr}], {};", refs[idx]));
                    idx += 1;
                    off += 4;
                }
            }
            body.push(format!("bra L_{tag}_dn; L_{tag}_sc:"));
            emit_unaligned_row_stores(body, &refs, "%rd_tmp", 4, |b, p, r| {
                b.push(format!("st.global.f32 [{p}], {r};"));
            });
            body.push(format!("L_{tag}_dn:"));
        };
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_ptr, %rd_dmix, %rd_tmp;", ss * 4));
        emit_f32_row_drain(&mut body, &dmix_ordered, "mm_dm");
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_ptr, %rd_drate, %rd_tmp;", s_cnt * 4));
        emit_f32_row_drain(&mut body, &drate_ordered, "mm_dr");
    } else if pg_in_smem {
        // Coalesced final drain of `p_dmix[row, 0..ss]` and `p_drate[row, 0..s_cnt]` directly from
        // CTA-wide `smem_grad[0..grad_count]` (synchronized by `L_pg_grade`'s `bar.sync 0`).
        body.push("L_col_end:".into());
        body.push("mov.u32 %r_k, %r_tid;".into());
        body.push(format!("L_pg_dm_out: setp.ge.u32 %p_done, %r_k, {ss}; @%p_done bra L_pg_dm_done;"));
        body.push(format!("div.u32 %r_i, %r_k, {s_cnt}; rem.u32 %r_j, %r_k, {s_cnt};"));
        if opts.transpose_mix {
            body.push(format!("mad.lo.u32 %r_off, %r_j, {mix_stride}, %r_i;"));
        } else {
            body.push(format!("mad.lo.u32 %r_off, %r_i, {mix_stride}, %r_j;"));
        }
        body.push("shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_smem_base, %r_off;".into());
        body.push(format!("ld.shared.f32 %f_acc, [%r_saddr + {red_off}];"));
        if is_blend {
            let rate_idx = if opts.transpose_mix { "%r_j" } else { "%r_i" };
            body.push(format!("shl.b32 %r_off, {rate_idx}, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];"));
            body.push("sub.f32 %f_omr, 0f3f800000, %f_r; mul.f32 %f_acc, %f_acc, %f_omr;".into());
        }
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_ptr, %rd_dmix, %rd_tmp;", ss * 4));
        body.push("mul.wide.u32 %rd_tmp, %r_k, 4; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
        body.push("st.global.f32 [%rd_ptr], %f_acc;".into());
        body.push(format!("add.u32 %r_k, %r_k, {stride}; bra L_pg_dm_out; L_pg_dm_done:"));
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push(format!("L_pg_dr_out: setp.ge.u32 %p_done, %r_i, {s_cnt}; @%p_done bra L_exit;"));
        body.push(format!("add.u32 %r_off, %r_i, {mix_elems}; shl.b32 %r_off, %r_off, 2;"));
        body.push(format!("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_acc, [%r_saddr + {red_off}];"));
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_ptr, %rd_drate, %rd_tmp;", s_cnt * 4));
        body.push("mul.wide.u32 %rd_tmp, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
        body.push("st.global.f32 [%rd_ptr], %f_acc;".into());
        body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_pg_dr_out;"));
    }
    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_m", "%f_r", "%f_omr", "%f_br", "%f_v", "%f_acc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_smem_base", "%r_rate_base", "%r_i", "%r_j", "%r_off", "%r_vtmp", "%r_saddr", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_mix", "%rd_rate", "%rd_br", "%rd_out", "%rd_smem_tmp", "%rd_cols", "%rd_d_bytes", "%rd_row_el", "%rd_row_off", "%rd_br_row_off", "%rd_st_off", "%rd_in_row", "%rd_out_row", "%rd_br_row", "%rd_al", "%rd_col", "%rd_c", "%rd_coff", "%rd_br_coff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_id", "%p_jd", "%p_kd"]),
    ];
    if vec_elems > 0 {
        let mut vf32 = vec!["%f_o0".to_string(), "%f_o1".to_string()];
        if !spec.backward || opts.emit_param_grads {
            vf32.push("%f_br0".into());
            vf32.push("%f_br1".into());
        }
        if !spec.backward && opts.emit_squares {
            for k in 0..vec_elems {
                vf32.push(format!("%f_vo{k}"));
            }
        }
        if pg_in_regs {
            vf32.push("%f_l0".into());
            vf32.push("%f_l1".into());
            if is_blend {
                for i in 0..s_cnt {
                    vf32.push(format!("%f_mx{i}_0"));
                    vf32.push(format!("%f_mx{i}_1"));
                }
            }
        }
        for s in 0..s_cnt {
            vf32.push(format!("%f_s{s}_0"));
            vf32.push(format!("%f_s{s}_1"));
        }
        let vrefs: Vec<&str> = vf32.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &vrefs));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_vptr"]));
        let mut vb32: Vec<String> = vec!["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"]
            .into_iter()
            .map(String::from)
            .collect();
        for s in 0..s_cnt {
            for w in 0..io_words {
                vb32.push(format!("%b_vs{s}_{w}"));
            }
        }
        if pg_in_regs {
            for s in 0..s_cnt {
                for w in 0..io_words {
                    vb32.push(format!("%b_vl{s}_{w}"));
                }
            }
        }
        for w in 0..br_words {
            vb32.push(format!("%b_vbr{w}"));
        }
        let vb32_refs: Vec<&str> = vb32.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &vb32_refs));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_vec"]));
    }
    if opts.emit_squares {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_sq", "%f_sq_tot", "%f_shfl", "%f_wacc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_lane", "%r_warp", "%r_soff"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_sq"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_cvt"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_lane0", "%p_w0", "%p_inw", "%p_t0"]));
    } else if opts.emit_param_grads {
        let mut pg_u64 = vec!["%rd_lanes", "%rd_lanes_row", "%rd_fwd_br", "%rd_fwd_br_row", "%rd_dmix", "%rd_drate"];
        if pg_in_regs {
            let mut pg_f32: Vec<String> = vec!["%f_shfl".into(), "%f_wacc".into()];
            for idx in 0..ss {
                pg_f32.push(format!("%f_dm{idx}"));
            }
            for i in 0..s_cnt {
                pg_f32.push(format!("%f_dr{i}"));
            }
            let pg_f32_refs: Vec<&str> = pg_f32.iter().map(String::as_str).collect();
            reg_decls.push(PtxRegDecl::named(PtxType::F32, &pg_f32_refs));
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_lane", "%r_warp", "%r_soff"]));
            reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_cvt"]));
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_lane0", "%p_w0", "%p_inw", "%p_t0"]));
        } else {
            if is_blend {
                reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_mx"]));
            }
            reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_k", "%r_t", "%r_tlen", "%r_drow", "%r_lrow"]));
            pg_u64.push("%rd_col_base");
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_in"]));
        }
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &pg_u64));
    } else if vec_elems > 0 {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_cvt"]));
    }

    finalize_planned_row_kernel(
        Emitter::MhcStreamMix,
        facts,
        planned,
        kernel_name,
        Some("smem_mix".into()),
        reg_decls,
        body,
    )
}

/// Extended options for Stage 4 Sinkhorn kernels without altering Aeneas-extracted [`SinkhornSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SinkhornOptions {
    /// Emit transposed `[H, H]^T` output on forward (`out[c, r] = P[r, c]`) and accept transposed
    /// cotangents `(dP)^T` on backward, eliminating trailing `[..., H, H]` transposes around
    /// `rime.sinkhorn`.
    pub transpose_output: bool,
}

/// Emits fused softmax + alternating Sinkhorn normalization kernel (1 matrix/thread, `[M, H*H]`).
/// Consumes `validate_sinkhorn_spec`'s exact SMEM workspace and checkpoint plan (`kept_checkpoints`,
/// `checkpoint_every`, `per_thread_floats`, `smem_bytes`) so backward saves real SMEM checkpoints
/// and replays at most `checkpoint_every - 1` rounds per backward step with zero register spills.
pub fn emit_sinkhorn_ptx(spec: SinkhornSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_sinkhorn_ptx_with_options(spec, SinkhornOptions::default(), facts)
}

fn plan_sinkhorn_inner(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<(SinkhornPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_sinkhorn_spec(spec, facts)?;
    let threads = plan.threads_per_block;
    let smem_bytes = plan.smem_bytes;
    let hh = spec.dim * spec.dim;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let fix_hh = DimConstraint::Fixed(hh.into());

    let (params, arg_specs, ret_specs, param_roles, scalar_rules) = if !spec.backward {
        (
            vec![
                PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: None }],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarF32],
            vec![ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::Any],
        )
    } else {
        (
            vec![
                PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_cot".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarF32],
            vec![ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::Any],
        )
    };

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads,
        grid_rules: [GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: threads, mul: 1 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
    });
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        threads,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Element-aligned scalar fallback store loop for small row-summary drains (`%rd_ptr` base).
fn emit_unaligned_row_stores(
    body: &mut Vec<String>,
    refs: &[&str],
    scratch_ptr: &str,
    elem_bytes: u32,
    mut emit_one: impl FnMut(&mut Vec<String>, &str, &str),
) {
    for (i, &r) in refs.iter().enumerate() {
        let ptr = if i == 0 {
            "%rd_ptr"
        } else {
            body.push(format!("add.u64 {scratch_ptr}, %rd_ptr, {};", (i as u32) * elem_bytes));
            scratch_ptr
        };
        emit_one(body, ptr, r);
    }
}

/// Plans a Stage 4 Sinkhorn kernel without emitting PTX or auditing.
pub fn plan_sinkhorn_with_facts(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_sinkhorn_with_options(spec, SinkhornOptions::default(), facts)
}

/// Plans a Stage 4 Sinkhorn kernel with extended options (`transpose_output`).
pub fn plan_sinkhorn_with_options(
    spec: SinkhornSpec,
    _opts: SinkhornOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_sinkhorn_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_sinkhorn_ptx_with_facts(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_sinkhorn_ptx_with_options(spec, SinkhornOptions::default(), facts)
}

pub fn emit_sinkhorn_ptx_with_options(
    spec: SinkhornSpec,
    opts: SinkhornOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_sinkhorn_inner(spec, facts)?;
    let threads = plan.threads_per_block;
    let kept = plan.kept_checkpoints;
    let every = plan.checkpoint_every;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let h = spec.dim;
    let hh = h * h;

    let spec_key = format!(
        "rime_rows_sinkhorn_{}_{}_h{}_i{}_c{}_t{threads}_reg{}_{}{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        h,
        spec.iters,
        every,
        u8::from(plan.working_in_regs),
        if spec.accurate { "acc" } else { "fast" },
        if opts.transpose_output { "_to" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_sinkhorn_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(512);
    let uses_smem = plan.smem_bytes > 0;
    body.push(if plan.working_in_regs {
        "// Stage 4 fused softmax + Sinkhorn (1 matrix/thread, register-resident)".into()
    } else {
        "// Stage 4 fused softmax + Sinkhorn (1 matrix/thread, SMEM-backed zero-spill)".into()
    });
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_in, [p_logits]; cvta.to.global.u64 %rd_in, %rd_in;".into());
    if spec.backward {
        body.push("ld.param.u64 %rd_cot, [p_cot]; cvta.to.global.u64 %rd_cot, %rd_cot;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.f32 %f_eps, [p_eps];".into());
    body.push("mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x;".into());
    body.push(format!("mad.lo.u32 %r_m, %r_cta, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_m, %r_rows; @%p_oob bra L_exit;".into());
    let t_stride = threads * 4;
    if uses_smem {
        // Structure-of-Arrays SMEM layout (`[slot][tid]`): lanes `0..31` hit banks `0..31` with
        // zero bank conflicts instead of `per_thread_floats * 4` AoS 16/32-way conflicts.
        body.push("mov.u64 %rd_smem_tmp, smem_sk; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        body.push("shl.b32 %r_off, %r_tid, 2; add.u32 %r_base, %r_smem_base, %r_off;".into());
    }
    body.push(format!("mul.wide.u32 %rd_row_off, %r_m, {};", hh * elem_bytes));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_row_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
    if spec.backward {
        body.push("add.u64 %rd_cot_row, %rd_cot, %rd_row_off;".into());
    }

    let mat_bytes = hh * t_stride;
    let h_bytes = h * t_stride;
    let ex2_inst = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let emit_div = |body: &mut Vec<String>, dst: &str, num: &str, den: &str| {
        if spec.accurate {
            body.push(format!("div.rn.f32 {dst}, {num}, {den};"));
        } else {
            body.push(format!("rcp.approx.ftz.f32 %f_rcp, {den}; mul.f32 {dst}, {num}, %f_rcp;"));
        }
    };

    if plan.working_in_regs {
        // Unrolled register-resident path: holds working matrices directly in FP32 registers
        // (0 B SMEM on forward, SMEM used strictly for backward checkpoints when `kept > 0`).
        let emit_load_reg_mat = |body: &mut Vec<String>, row_ptr: &str, bank: &str, transposed: bool| {
            let v4_elems = 16 / elem_bytes;
            let map_idx = |lin: u32| if transposed { (lin % h) * h + (lin / h) } else { lin };
            if (hh * elem_bytes).is_multiple_of(16) && hh.is_multiple_of(v4_elems) {
                let mut idx = 0u32;
                while idx < hh {
                    let byte_off = idx * elem_bytes;
                    if byte_off == 0 {
                        body.push(format!("mov.u64 %rd_ptr, {row_ptr};"));
                    } else {
                        body.push(format!("add.u64 %rd_ptr, {row_ptr}, {byte_off};"));
                    }
                    let regs: Vec<String> = (0..v4_elems).map(|k| format!("{bank}{}", map_idx(idx + k))).collect();
                    let refs: Vec<&str> = regs.iter().map(String::as_str).collect();
                    emit_v4_global_load_to_f32(body, &refs, "%rd_ptr", spec.io_dtype);
                    idx += v4_elems;
                }
            } else {
                for idx in 0..hh {
                    let byte_off = idx * elem_bytes;
                    if byte_off == 0 {
                        body.push(format!("mov.u64 %rd_ptr, {row_ptr};"));
                    } else {
                        body.push(format!("add.u64 %rd_ptr, {row_ptr}, {byte_off};"));
                    }
                    emit_scalar_load_to_f32(body, &format!("{bank}{}", map_idx(idx)), "%rd_ptr", spec.io_dtype);
                }
            }
        };

        let emit_store_reg_mat = |body: &mut Vec<String>, bank: &str, transposed: bool| {
            let lanes = results_per_store(hh, spec.io_dtype);
            let map_idx = |lin: u32| if transposed { (lin % h) * h + (lin / h) } else { lin };
            let mut idx = 0u32;
            while idx < hh {
                for k in 0..lanes {
                    body.push(format!("mov.f32 %f_w{k}, {bank}{};", map_idx(idx + k)));
                }
                let byte_off = idx * elem_bytes;
                if byte_off == 0 {
                    body.push("mov.u64 %rd_ptr, %rd_out_row;".into());
                } else {
                    body.push(format!("add.u64 %rd_ptr, %rd_out_row, {byte_off};"));
                }
                emit_results_store(body, "%rd_ptr", lanes, spec.io_dtype);
                idx += lanes;
            }
        };

        let emit_reg_norm_lines = |body: &mut Vec<String>, src: &str, dst: &str, sums: Option<&str>, by_col: bool| {
            for i in 0..h {
                body.push("mov.f32 %f_sum, %f_eps;".into());
                for j in 0..h {
                    let idx = if by_col { j * h + i } else { i * h + j };
                    body.push(format!("add.f32 %f_sum, %f_sum, {src}{idx};"));
                }
                if let Some(sb) = sums {
                    body.push(format!("mov.f32 {sb}{i}, %f_sum;"));
                }
                if !spec.accurate {
                    body.push("rcp.approx.ftz.f32 %f_rcp, %f_sum;".into());
                }
                for j in 0..h {
                    let idx = if by_col { j * h + i } else { i * h + j };
                    if spec.accurate {
                        body.push(format!("div.rn.f32 {dst}{idx}, {src}{idx}, %f_sum;"));
                    } else {
                        body.push(format!("mul.f32 {dst}{idx}, {src}{idx}, %f_rcp;"));
                    }
                }
            }
        };

        // Load logits once into `%f_rp` (backward) or `%f_rs` (forward) and compute row-wise softmax.
        let sm_bank = if spec.backward { "%f_rp" } else { "%f_rs" };
        emit_load_reg_mat(&mut body, "%rd_in_row", sm_bank, false);
        for r in 0..h {
            body.push(format!("mov.f32 %f_max, {sm_bank}{};", r * h));
            for c in 1..h {
                body.push(format!("max.f32 %f_max, %f_max, {sm_bank}{};", r * h + c));
            }
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            for c in 0..h {
                let idx = r * h + c;
                body.push(format!(
                    "sub.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_max; mul.f32 {sm_bank}{idx}, {sm_bank}{idx}, 0f3fb8aa3b; {ex2_inst} {sm_bank}{idx}, {sm_bank}{idx}; add.f32 %f_sum, %f_sum, {sm_bank}{idx};"
                ));
            }
            if !spec.accurate {
                body.push("rcp.approx.ftz.f32 %f_rcp, %f_sum;".into());
            }
            for c in 0..h {
                let idx = r * h + c;
                if spec.accurate {
                    body.push(format!("div.rn.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_sum;"));
                    if !spec.backward {
                        body.push(format!("add.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_eps;"));
                    }
                } else if !spec.backward {
                    body.push(format!("fma.rn.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_rcp, %f_eps;"));
                } else {
                    body.push(format!("mul.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_rcp;"));
                }
            }
        }

        if !spec.backward {
            emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
            if spec.iters > 1 {
                body.push("mov.u32 %r_it, 1;".into());
                body.push(format!("L_fit: setp.ge.u32 %p_d0, %r_it, {}; @%p_d0 bra L_fite;", spec.iters));
                emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                body.push("add.u32 %r_it, %r_it, 1; bra L_fit; L_fite:".into());
            }
            emit_store_reg_mat(&mut body, "%f_rs", opts.transpose_output);
        } else {
            // Backward with all 5 working matrices + line sums in registers; checkpoints (if any) at `%r_base`.
            emit_load_reg_mat(&mut body, "%rd_cot_row", "%f_rct", opts.transpose_output);

            let emit_reg_pull_line = |body: &mut Vec<String>, found: &str, sums: &str, by_col: bool| {
                for i in 0..h {
                    body.push("mov.f32 %f_sum, 0f00000000;".into());
                    for j in 0..h {
                        let idx = if by_col { j * h + i } else { i * h + j };
                        body.push(format!("fma.rn.f32 %f_sum, %f_rct{idx}, {found}{idx}, %f_sum;"));
                    }
                    if !spec.accurate {
                        body.push(format!("rcp.approx.ftz.f32 %f_rcp, {sums}{i};"));
                    }
                    for j in 0..h {
                        let idx = if by_col { j * h + i } else { i * h + j };
                        body.push(format!("sub.f32 %f_rct{idx}, %f_rct{idx}, %f_sum;"));
                        if spec.accurate {
                            body.push(format!("div.rn.f32 %f_rct{idx}, %f_rct{idx}, {sums}{i};"));
                        } else {
                            body.push(format!("mul.f32 %f_rct{idx}, %f_rct{idx}, %f_rcp;"));
                        }
                    }
                }
            };

            let emit_save_ckpt = |body: &mut Vec<String>, addr_reg: &str| {
                for idx in 0..hh {
                    body.push(format!("st.shared.f32 [{addr_reg} + {}], %f_rs{idx};", idx * t_stride));
                }
            };
            let emit_load_ckpt = |body: &mut Vec<String>, addr_reg: &str| {
                for idx in 0..hh {
                    body.push(format!("ld.shared.f32 %f_rs{idx}, [{addr_reg} + {}];", idx * t_stride));
                }
            };

            if spec.iters > 1 {
                if kept > 0 {
                    for idx in 0..hh {
                        body.push(format!("add.f32 %f_rs{idx}, %f_rp{idx}, %f_eps;"));
                    }
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                    emit_save_ckpt(&mut body, "%r_base");
                    if kept > 1 {
                        body.push("mov.u32 %r_c, 1;".into());
                        body.push(format!("L_ck_fwd: setp.ge.u32 %p_d0, %r_c, {kept}; @%p_d0 bra L_ck_fwde;"));
                        body.push("mov.u32 %r_it, 0;".into());
                        body.push(format!("L_ck_adv: setp.ge.u32 %p_d0, %r_it, {every}; @%p_d0 bra L_ck_adve;"));
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                        body.push("add.u32 %r_it, %r_it, 1; bra L_ck_adv; L_ck_adve:".into());
                        body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_base;"));
                        emit_save_ckpt(&mut body, "%r_ck_src");
                        body.push("add.u32 %r_c, %r_c, 1; bra L_ck_fwd; L_ck_fwde:".into());
                    }

                    body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                    body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                    body.push("sub.u32 %r_r0, %r_round, 1;".into());
                    if every == 1 {
                        body.push("mov.u32 %r_c, %r_r0; mov.u32 %r_rem, 0;".into());
                    } else {
                        body.push(format!("div.u32 %r_c, %r_r0, {every}; rem.u32 %r_rem, %r_r0, {every};"));
                    }
                    body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_base;"));
                    emit_load_ckpt(&mut body, "%r_ck_src");
                    if every > 1 {
                        body.push("mov.u32 %r_it, 0;".into());
                        body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_rem; @%p_d0 bra L_rpe;".into());
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                        body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                    }
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rrw", Some("%f_rsr"), false);
                    emit_reg_norm_lines(&mut body, "%f_rrw", "%f_rcn", Some("%f_rsc"), true);
                    emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);
                    emit_reg_pull_line(&mut body, "%f_rrw", "%f_rsr", false);
                    body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
                } else {
                    body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                    body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                    for idx in 0..hh {
                        body.push(format!("add.f32 %f_rs{idx}, %f_rp{idx}, %f_eps;"));
                    }
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                    body.push("mov.u32 %r_it, 1;".into());
                    body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_round; @%p_d0 bra L_rpe;".into());
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                    body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rrw", Some("%f_rsr"), false);
                    emit_reg_norm_lines(&mut body, "%f_rrw", "%f_rcn", Some("%f_rsc"), true);
                    emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);
                    emit_reg_pull_line(&mut body, "%f_rrw", "%f_rsr", false);
                    body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
                }
            }
            for idx in 0..hh {
                body.push(format!("add.f32 %f_rs{idx}, %f_rp{idx}, %f_eps;"));
            }
            emit_reg_norm_lines(&mut body, "%f_rs", "%f_rcn", Some("%f_rsc"), true);
            emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);

            // Pull back through initial row softmax (`p * (dp - sum(dp * p))`).
            for r in 0..h {
                body.push("mov.f32 %f_sum, 0f00000000;".into());
                for c in 0..h {
                    let idx = r * h + c;
                    body.push(format!("fma.rn.f32 %f_sum, %f_rct{idx}, %f_rp{idx}, %f_sum;"));
                }
                for c in 0..h {
                    let idx = r * h + c;
                    body.push(format!("sub.f32 %f_rct{idx}, %f_rct{idx}, %f_sum; mul.f32 %f_rct{idx}, %f_rp{idx}, %f_rct{idx};"));
                }
            }
            emit_store_reg_mat(&mut body, "%f_rct", false);
        }
    } else {
    // Helper: normalize matrix at `src_base` -> `dst_base` along columns (`by_col=true`) or rows,
    // optionally saving line sums to `sums_base`.
    let emit_norm_lines = |body: &mut Vec<String>, src_base: &str, dst_base: &str, sums_base: Option<&str>, by_col: bool, tag: &str| {
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_{tag}_o: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_{tag}_oe;"));
        body.push("mov.f32 %f_sum, %f_eps; mov.u32 %r_j, 0;".into());
        body.push(format!("L_{tag}_s: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_se;"));
        if by_col {
            body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
        }
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, {src_base}, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        body.push("add.f32 %f_sum, %f_sum, %f_v; add.u32 %r_j, %r_j, 1;".into());
        body.push(format!("bra L_{tag}_s; L_{tag}_se:"));
        if let Some(sb) = sums_base {
            body.push(format!("mul.lo.u32 %r_off, %r_i, {t_stride}; add.u32 %r_saddr, {sb}, %r_off; st.shared.f32 [%r_saddr], %f_sum;"));
        }
        if !spec.accurate {
            body.push("rcp.approx.ftz.f32 %f_rcp, %f_sum;".into());
        }
        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_{tag}_w: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_we;"));
        if by_col {
            body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
        }
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, {src_base}, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        if spec.accurate {
            body.push("div.rn.f32 %f_v, %f_v, %f_sum;".into());
        } else {
            body.push("mul.f32 %f_v, %f_v, %f_rcp;".into());
        }
        body.push(format!("add.u32 %r_saddr, {dst_base}, %r_off; st.shared.f32 [%r_saddr], %f_v;"));
        body.push("add.u32 %r_j, %r_j, 1;".into());
        body.push(format!("bra L_{tag}_w; L_{tag}_we: add.u32 %r_i, %r_i, 1; bra L_{tag}_o; L_{tag}_oe:"));
    };

    // Row-wise softmax of input logits -> slot 0 (`%r_base`).
    body.push("mov.u32 %r_i, 0;".into());
    body.push(format!("L_sm_r: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_sm_re;"));
    body.push("mov.f32 %f_max, 0fff800000; mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_m: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_me;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.wide.u32 %rd_coff, %r_idx, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push("max.f32 %f_max, %f_max, %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_m; L_sm_me:".into());
    body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_e: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_ee;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.wide.u32 %rd_coff, %r_idx, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push(format!("sub.f32 %f_v, %f_v, %f_max; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2_inst} %f_v, %f_v;"));
    body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; st.shared.f32 [%r_saddr], %f_v;"));
    body.push("add.f32 %f_sum, %f_sum, %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_e; L_sm_ee:".into());
    body.push("mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_n: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_ne;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off;"));
    body.push("ld.shared.f32 %f_v, [%r_saddr];".into());
    emit_div(&mut body, "%f_v", "%f_v", "%f_sum");
    if !spec.backward {
        body.push("add.f32 %f_v, %f_v, %f_eps;".into());
    }
    body.push("st.shared.f32 [%r_saddr], %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_n; L_sm_ne:".into());
    body.push("add.u32 %r_i, %r_i, 1; bra L_sm_r; L_sm_re:".into());

    // Writes the matrix at `matrix` to global output (optionally transposed) and leaves.
    let write_matrix = |body: &mut Vec<String>, matrix: &str, transposed: bool| {
        let lanes = results_per_store(hh, spec.io_dtype);
        body.push("mov.u32 %r_idx, 0;".into());
        body.push(format!("L_fw: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_exit;"));
        if !transposed {
            body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, {matrix}, %r_off;"));
            for i in 0..lanes {
                body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", i * t_stride));
            }
        } else {
            let h_pow2 = h.is_power_of_two();
            let h_sh = h.trailing_zeros();
            let h_mk = h - 1;
            for i in 0..lanes {
                if i == 0 {
                    body.push("mov.u32 %r_c, %r_idx;".into());
                } else {
                    body.push(format!("add.u32 %r_c, %r_idx, {i};"));
                }
                if h_pow2 {
                    body.push(format!("shr.u32 %r_i, %r_c, {h_sh}; and.b32 %r_j, %r_c, {h_mk};"));
                } else {
                    body.push(format!("div.u32 %r_i, %r_c, {h}; rem.u32 %r_j, %r_c, {h};"));
                }
                body.push(format!("mad.lo.u32 %r_c, %r_j, {h}, %r_i;"));
                body.push(format!("mul.lo.u32 %r_off, %r_c, {t_stride}; add.u32 %r_saddr, {matrix}, %r_off;"));
                body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr];"));
            }
        }
        body.push(format!("mul.wide.u32 %rd_coff, %r_idx, {elem_bytes}; add.u64 %rd_ptr, %rd_out_row, %rd_coff;"));
        emit_results_store(body, "%rd_ptr", lanes, spec.io_dtype);
        body.push(format!("add.u32 %r_idx, %r_idx, {lanes}; bra L_fw;"));
    };
    if !spec.backward {
        // First column normalization, then `iters - 1` rounds of row + column normalization.
        emit_norm_lines(&mut body, "%r_base", "%r_base", None, true, "f_c0");
        if spec.iters > 1 {
            body.push("mov.u32 %r_it, 1;".into());
            body.push(format!("L_fit: setp.ge.u32 %p_d0, %r_it, {}; @%p_d0 bra L_fite;", spec.iters));
            emit_norm_lines(&mut body, "%r_base", "%r_base", None, false, "f_rn");
            emit_norm_lines(&mut body, "%r_base", "%r_base", None, true, "f_cn");
            body.push("add.u32 %r_it, %r_it, 1; bra L_fit; L_fite:".into());
        }
        write_matrix(&mut body, "%r_base", opts.transpose_output);
    } else {
        // Backward: slots: 0=softmax, 1=state, 2=rowed, 3=col_norm, 4=cot, + sums_r/sums_c + kept checkpoints.
        body.push(format!("add.u32 %r_b_st, %r_base, {};", mat_bytes));
        body.push(format!("add.u32 %r_b_rw, %r_base, {};", 2 * mat_bytes));
        body.push(format!("add.u32 %r_b_cn, %r_base, {};", 3 * mat_bytes));
        body.push(format!("add.u32 %r_b_ct, %r_base, {};", 4 * mat_bytes));
        body.push(format!("add.u32 %r_b_sr, %r_base, {};", 5 * mat_bytes));
        body.push(format!("add.u32 %r_b_sc, %r_b_sr, {h_bytes};"));
        body.push(format!("add.u32 %r_b_ck, %r_b_sc, {h_bytes};"));

        // Load incoming cotangent into slot 4 (`%r_b_ct`), transposing on load without div/rem when `transpose_output`.
        if opts.transpose_output {
            body.push("mov.u32 %r_i, 0; mov.u64 %rd_ptr, %rd_cot_row;".into());
            body.push(format!("L_bc_l: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_bc_le;"));
            body.push(format!("mul.lo.u32 %r_saddr, %r_i, {t_stride}; add.u32 %r_saddr, %r_b_ct, %r_saddr;"));
            body.push("mov.u32 %r_j, 0;".into());
            body.push(format!("L_bc_c: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bc_ce;"));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.push("st.shared.f32 [%r_saddr], %f_v;".into());
            body.push(format!("add.u64 %rd_ptr, %rd_ptr, {elem_bytes}; add.u32 %r_saddr, %r_saddr, {}; add.u32 %r_j, %r_j, 1; bra L_bc_c;", h * t_stride));
            body.push("L_bc_ce: add.u32 %r_i, %r_i, 1; bra L_bc_l; L_bc_le:".into());
        } else {
            body.push("mov.u32 %r_idx, 0;".into());
            body.push(format!("L_bc_l: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_bc_le;"));
            body.push(format!("mul.wide.u32 %rd_coff, %r_idx, {elem_bytes}; add.u64 %rd_ptr, %rd_cot_row, %rd_coff;"));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride};"));
            body.push("add.u32 %r_saddr, %r_b_ct, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
            body.push("add.u32 %r_idx, %r_idx, 1; bra L_bc_l; L_bc_le:".into());
        }

        // Helper: pull cotangent in `%r_b_ct` back through one line normalization (`found`, `sums`).
        let emit_pull_line = |body: &mut Vec<String>, found_base: &str, sums_base: &str, by_col: bool, tag: &str| {
            body.push("mov.u32 %r_i, 0;".into());
            body.push(format!("L_{tag}_o: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_{tag}_oe;"));
            body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
            body.push(format!("L_{tag}_d: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_de;"));
            if by_col {
                body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
            } else {
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
            }
            body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
            body.push(format!("add.u32 %r_saddr, {found_base}, %r_off; ld.shared.f32 %f_f, [%r_saddr];"));
            body.push("fma.rn.f32 %f_sum, %f_v, %f_f, %f_sum; add.u32 %r_j, %r_j, 1;".into());
            body.push(format!("bra L_{tag}_d; L_{tag}_de:"));
            body.push(format!("mul.lo.u32 %r_off, %r_i, {t_stride}; add.u32 %r_saddr, {sums_base}, %r_off; ld.shared.f32 %f_den, [%r_saddr];"));
            body.push("mov.u32 %r_j, 0;".into());
            body.push(format!("L_{tag}_u: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_ue;"));
            if by_col {
                body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
            } else {
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
            }
            body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
            body.push("sub.f32 %f_v, %f_v, %f_sum;".into());
            emit_div(body, "%f_v", "%f_v", "%f_den");
            body.push("st.shared.f32 [%r_saddr], %f_v; add.u32 %r_j, %r_j, 1;".into());
            body.push(format!("bra L_{tag}_u; L_{tag}_ue: add.u32 %r_i, %r_i, 1; bra L_{tag}_o; L_{tag}_oe:"));
        };

        // Recompute & pull back rounds `iters - 1` down to `1` using real SMEM checkpoints.
        if spec.iters > 1 {
            if kept > 0 {
                // One-time forward checkpoint save: slot `c` holds state `S_{c * every}` entering
                // round `c * every + 1` (slot 0 = `col_norm(softmax + eps)`).
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_cp_init: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cp_inite;"));
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
                body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp_init; L_cp_inite:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "ck_c0");
                // Save checkpoint 0 (`S_0`).
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_sv0: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_sv0e;"));
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_st, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
                body.push("add.u32 %r_saddr, %r_b_ck, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_sv0; L_sv0e:".into());
                if kept > 1 {
                    body.push("mov.u32 %r_c, 1;".into());
                    body.push(format!("L_ck_fwd: setp.ge.u32 %p_d0, %r_c, {kept}; @%p_d0 bra L_ck_fwde;"));
                    body.push("mov.u32 %r_it, 0;".into());
                    body.push(format!("L_ck_adv: setp.ge.u32 %p_d0, %r_it, {every}; @%p_d0 bra L_ck_adve;"));
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, false, "ck_r");
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "ck_c");
                    body.push("add.u32 %r_it, %r_it, 1; bra L_ck_adv; L_ck_adve:".into());
                    body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_b_ck;"));
                    body.push("mov.u32 %r_idx, 0;".into());
                    body.push(format!("L_svk: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_svke;"));
                    body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_st, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
                    body.push("add.u32 %r_saddr, %r_ck_src, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                    body.push("add.u32 %r_idx, %r_idx, 1; bra L_svk; L_svke:".into());
                    body.push("add.u32 %r_c, %r_c, 1; bra L_ck_fwd; L_ck_fwde:".into());
                }

                // Backward sweep: reload nearest checkpoint `c = (round - 1) / every` and replay only `(round - 1) % every` rounds.
                body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                body.push("sub.u32 %r_r0, %r_round, 1;".into());
                if every == 1 {
                    body.push("mov.u32 %r_c, %r_r0; mov.u32 %r_rem, 0;".into());
                } else {
                    body.push(format!("div.u32 %r_c, %r_r0, {every}; rem.u32 %r_rem, %r_r0, {every};"));
                }
                body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_b_ck;"));
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_cp: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cpe;"));
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_ck_src, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
                body.push("add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp; L_cpe:".into());
                if every > 1 {
                    body.push("mov.u32 %r_it, 0;".into());
                    body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_rem; @%p_d0 bra L_rpe;".into());
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, false, "rp_r");
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "rp_c");
                    body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                }
                // Forward this round capturing rowed + col_norm + sums.
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_rw", Some("%r_b_sr"), false, "br_r");
                emit_norm_lines(&mut body, "%r_b_rw", "%r_b_cn", Some("%r_b_sc"), true, "br_c");
                // Pull cotangent back through col norm then row norm.
                emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "bp_c");
                emit_pull_line(&mut body, "%r_b_rw", "%r_b_sr", false, "bp_r");
                body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
            } else {
                // Zero-checkpoint fallback when SMEM holds only the 5 working matrices.
                body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_cp: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cpe;"));
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
                body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp; L_cpe:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "rp_c0");
                body.push("mov.u32 %r_it, 1;".into());
                body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_round; @%p_d0 bra L_rpe;".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, false, "rp_r");
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "rp_c");
                body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_rw", Some("%r_b_sr"), false, "br_r");
                emit_norm_lines(&mut body, "%r_b_rw", "%r_b_cn", Some("%r_b_sc"), true, "br_c");
                emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "bp_c");
                emit_pull_line(&mut body, "%r_b_rw", "%r_b_sr", false, "bp_r");
                body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
            }
        }
        // Pull back through initial column normalization (`softmax + eps`).
        body.push("mov.u32 %r_idx, 0;".into());
        body.push(format!("L_cp0: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cp0e;"));
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp0; L_cp0e:".into());
        emit_norm_lines(&mut body, "%r_b_st", "%r_b_cn", Some("%r_b_sc"), true, "b0_c");
        emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "b0_p");

        // Pull back through initial row softmax (`p * (dp - sum(dp * p))`) and store to global output.
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_bsm: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_bsme;"));
        body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
        body.push(format!("L_bsd: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bsde;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.lo.u32 %r_off, %r_idx, {t_stride};"));
        body.push("add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_f, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_sum, %f_v, %f_f, %f_sum; add.u32 %r_j, %r_j, 1; bra L_bsd; L_bsde:".into());
        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_bsw: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bswe;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.lo.u32 %r_off, %r_idx, {t_stride};"));
        body.push("add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_f, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("sub.f32 %f_v, %f_v, %f_sum; mul.f32 %f_v, %f_f, %f_v; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_j, %r_j, 1; bra L_bsw; L_bswe: add.u32 %r_i, %r_i, 1; bra L_bsm; L_bsme:".into());
        write_matrix(&mut body, "%r_b_ct", false);
    }
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_eps", "%f_v", "%f_f", "%f_max", "%f_sum", "%f_den", "%f_rcp"]),
        PtxRegDecl::named(PtxType::F32, &RESULTS),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_tid", "%r_cta", "%r_m", "%r_smem_base", "%r_base", "%r_b_st", "%r_b_rw", "%r_b_cn", "%r_b_ct", "%r_b_sr", "%r_b_sc", "%r_b_ck", "%r_c", "%r_r0", "%r_rem", "%r_ck_src", "%r_i", "%r_j", "%r_idx", "%r_off", "%r_saddr", "%r_it", "%r_round", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_cot", "%rd_out", "%rd_smem_tmp", "%rd_row_off", "%rd_in_row", "%rd_cot_row", "%rd_out_row", "%rd_coff", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_d0", "%p_d1"]),
    ];
    if plan.working_in_regs {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rs", hh));
        if spec.backward {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rp", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rrw", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rcn", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rct", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rsr", h));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rsc", h));
        }
    }

    // Sinkhorn iterates `spec.iters` times in registers or shared memory without walking
    // new global memory words; state its loop-turn bound so small-matrix launches (e.g.
    // `dim = 1, iters = 20`) pass the protocol auditor's runaway-step budget.
    let sinkhorn_turns = {
        let iters = u64::from(spec.iters);
        let dim = u64::from(h);
        let dim2 = dim * dim;
        let per_step = if plan.working_in_regs { 1 } else { 6 * dim2 + 2 * dim };
        let steps = if !spec.backward {
            iters
        } else if kept > 0 {
            let k = u64::from(kept);
            let e = u64::from(every).max(1);
            k * e + iters * (e + 2)
        } else {
            iters * (iters + 2)
        };
        steps
            .saturating_mul(per_step)
            .saturating_add(if plan.working_in_regs { 0 } else { 8 * dim2 })
    };

    finalize_planned_row_kernel_turning(
        Emitter::Sinkhorn,
        facts,
        planned,
        kernel_name,
        uses_smem.then(|| "smem_sk".into()),
        reg_decls,
        body,
        sinkhorn_turns,
    )
}

/// Extended options for Stage 4 `mixed_sources` forward and backward kernels without altering
/// Aeneas-extracted [`MixedSourcesSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MixedSourcesOptions {
    /// Emit the analytical backward cotangent kernel (`d_sources`, `d_query`, `d_starts_row`, plus
    /// optional `d_bias`, `d_known`, `d_state`, `d_anchor`, and `d_weights`).
    pub backward: bool,
    /// Last source `s = N - 1` is a `Partial(state, anchor)` formed on the fly as
    /// `round_io(state - anchor)`. `p_sources` holds the `N - 1` explicit sources (omitted when
    /// `N == 1`), and `p_state [R, D]` + `p_anchor [R, D]` (`io_dtype`) are passed as inputs.
    pub last_partial: bool,
    /// Forward: also emit the start-weighed stream `sum_s starts[s] * v_s` (`io_dtype` when
    /// `shifted`, else `f32`, `[R, D]`). Backward: accept its cotangent `d_stream` in that dtype.
    pub emit_stream: bool,
    /// When `> 0`, `p_query` (`[r, D]`), optional `p_bias` (`[r, n * D]`), and optional `p_known`
    /// (`[r, n]`) are compact `r = table_rows` knot tables mixed per row by `p_weights`
    /// (`[R_w, r]` f32, where `R_w` divides `R`), skipping zero knots (`w[k] == 0.0`) so `[R, D]`
    /// / `[R, n * D]` tables are never materialized in device memory. In backward, persistent CTAs
    /// accumulate deterministic partials `p_dquery [G, r, D]` and optional `p_dbias [G, r, n * D]`
    /// (zero atomics), plus per-row `p_dstarts [R, n]`, optional `p_dknown [R, n]` (`d_score`),
    /// and optional `p_dweights [R, r]` (computed over all `r` knots including zero knots).
    pub table_rows: u32,
    /// When `backward && table_rows > 0`, also emit per-row `p_dweights [R, r]` (`f32`) summing
    /// query, bias, and known contributions over ALL `r` knots (including zero knots).
    pub want_dweights: bool,
}

impl MixedSourcesOptions {
    pub const fn is_table_folded(self) -> bool {
        self.table_rows > 0
    }
}

#[derive(Debug, Clone, Copy)]
struct MixedSourcesSmemLayout {
    shares_off: u32,
    w_off: u32,
    dw_off: u32,
    dw_k_tile: u32,
    q_stage_off: u32,
    q_stage_cols: u32,
    pass1_batch: u32,
    red_slots: u32,
}

const fn mixed_sources_pass1_accs(spec: MixedSourcesSpec, opts: MixedSourcesOptions) -> u32 {
    if !opts.backward {
        2
    } else {
        3 + matches!(spec.kind, MixedSourcesKind::Anchored) as u32 + opts.emit_stream as u32
    }
}

/// Conservative per-thread register estimate for [`emit_mixed_sources_ptx_with_options`],
/// shared by layout/occupancy validation and CM02 row thread selection.
pub(crate) const fn mixed_sources_est_regs(opts: MixedSourcesOptions) -> u32 {
    if opts.backward && opts.is_table_folded() {
        136
    } else if opts.backward {
        80
    } else {
        56
    }
}

fn validate_mixed_sources_layout(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, MixedSourcesSmemLayout), RowSpecError> {
    if opts.want_dweights && (!opts.backward || opts.table_rows == 0) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut plan = validate_mixed_sources_spec(spec, facts)?;
    // Use `est_regs` strictly for multi-CTA occupancy (`fits_two`) and cost-model ranking, never
    // to reject legal explicit `threads_per_block` launches that fit within hardware register limits.
    let est_regs = mixed_sources_est_regs(opts);
    // Keep exact `2` (fwd) / `8` (bwd) slots matching `rows/plan.rs`: slot 0 holds `scores -> shares`
    // in place, slot 1 caches `p_starts`, and backward `d_score` reuses retired `dsh` (slot 4).
    let src_slots: u32 = if opts.backward { 8 } else { 2 };
    let m_acc = mixed_sources_pass1_accs(spec, opts);
    let warp_bytes = plan.warps_per_block.saturating_mul(4).max(4);
    let target_cta = if plan.threads_per_block <= 512
        && plan.threads_per_block * 2 <= facts.resident_threads
        && est_regs <= facts.block_registers / (plan.threads_per_block * 2)
    {
        2u32
    } else {
        1u32
    };
    // Derive Pass-1 source chunk size from the hardware register budget that preserves target SM
    // occupancy (at least 25% of `resident_threads` whenever `est_regs` allows it, matching
    // `GatherRow`), balanced evenly across `ceil(sources / cap)` chunks with zero static cap.
    let max_cta_by_est = (facts.block_registers
        / plan.threads_per_block.saturating_mul(est_regs).max(1))
    .max(1);
    let target_res_threads = plan
        .threads_per_block
        .saturating_mul(target_cta)
        .max(
            (facts.resident_threads / 4)
                .min(plan.threads_per_block.saturating_mul(max_cta_by_est)),
        )
        .max(1);
    let reg_budget = (facts.block_registers / target_res_threads).min(facts.thread_registers);
    let reg_headroom = reg_budget.saturating_sub(8);
    let per_extra_src_regs = m_acc + u32::from(opts.backward);
    let max_by_regs = 1u32.saturating_add(reg_headroom.saturating_sub(est_regs) / per_extra_src_regs);
    let cap = max_by_regs.min(spec.sources).max(1);
    let chunks = spec.sources.div_ceil(cap);
    let pass1_batch = spec.sources.div_ceil(chunks);

    // Reserve `head` alignment (128 B) plus the minimum 1-tile `dweights` buffer (`threads * 4`)
    // and preserve `half_cap` 2-CTA occupancy before growing reduction scratch; when SMEM is
    // tight, fall back to the largest affordable `red_slots` and chunk `emit_block_reduce_f32_batch`.
    let src_table_bytes = spec.sources.saturating_mul(src_slots).saturating_mul(4);
    let r_bytes = if opts.is_table_folded() {
        opts.table_rows.saturating_mul(4)
    } else {
        0
    };
    let head_tail_bytes = src_table_bytes.saturating_add(r_bytes);
    let min_dw_bytes = if opts.want_dweights {
        plan.threads_per_block.saturating_mul(4)
    } else {
        0
    };
    let half_cap = facts.max_smem_bytes / 2;
    let base_head = plan
        .reduce_scratch_bytes
        .checked_add(head_tail_bytes)
        .map(|v| align_up(v, 128));
    let smem_cap = match base_head.and_then(|v| v.checked_add(min_dw_bytes)) {
        Some(v) if v <= half_cap => half_cap,
        _ => facts.max_smem_bytes,
    };
    let max_head = smem_cap.saturating_sub(min_dw_bytes) & !127;
    let avail_red = max_head.saturating_sub(head_tail_bytes);
    let want_red = pass1_batch.saturating_mul(m_acc).saturating_mul(warp_bytes);
    let red_bytes = if avail_red >= plan.reduce_scratch_bytes {
        plan.reduce_scratch_bytes
            .max((want_red.min(avail_red) / warp_bytes) * warp_bytes)
    } else {
        plan.reduce_scratch_bytes
    };
    let red_slots = (red_bytes / warp_bytes).max(1);
    plan.reduce_scratch_bytes = red_bytes;
    let mut head = rime_cute::SmemStorage::new(1).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    head.tile(1, red_bytes, 1)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let shares_off = head
        .tile(spec.sources, src_slots, 4)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    if !opts.is_table_folded() {
        let mut aligned =
            rime_cute::SmemStorage::new(128).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
        aligned
            .overlay(head)
            .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
        let total = aligned.bytes();
        if total > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        plan.stage_smem_bytes = total - shares_off;
        plan.total_smem_bytes = total;
        let fits_two = total <= facts.max_smem_bytes / 2
            && plan.threads_per_block <= 512
            && plan.threads_per_block * 2 <= facts.resident_threads
            && est_regs <= facts.block_registers / (plan.threads_per_block * 2);
        plan.min_cta_per_sm = if fits_two { 2 } else { 1 };
        return Ok((
            plan,
            MixedSourcesSmemLayout {
                shares_off,
                w_off: 0,
                dw_off: 0,
                dw_k_tile: 0,
                q_stage_off: 0,
                q_stage_cols: 0,
                pass1_batch,
                red_slots,
            },
        ));
    }

    let r = opts.table_rows;
    let w_off = head
        .tile(r, 1, 4)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let mut smem =
        rime_cute::SmemStorage::new(128).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    smem.overlay(head)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let after_w = smem.bytes();
    if after_w > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }

    let half_cap = facts.max_smem_bytes / 2;
    let (dw_off, dw_k_tile) = if opts.want_dweights {
        let per_k_bytes = plan
            .threads_per_block
            .checked_mul(4)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        let half_k = half_cap.saturating_sub(after_w) / per_k_bytes;
        let full_k = facts.max_smem_bytes.saturating_sub(after_w) / per_k_bytes;
        let k_tile = if half_k >= r {
            r
        } else if half_k >= 8 {
            half_k.min(r)
        } else {
            full_k.min(r)
        };
        if k_tile == 0 {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        let off = smem
            .tile(k_tile, plan.threads_per_block, 4)
            .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
        if smem.bytes() > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        (off, k_tile)
    } else {
        (after_w, 0)
    };

    let after_dw = smem.bytes();
    let (q_stage_off, q_stage_cols) = if spec.row_width_hint > 0 {
        let cap = if after_dw <= half_cap {
            half_cap
        } else {
            facts.max_smem_bytes
        };
        let mut with_q = smem;
        if let Ok(off) = with_q.tile(1, spec.row_width_hint, 4)
            && with_q.bytes() <= cap
        {
            smem = with_q;
            (off, spec.row_width_hint)
        } else {
            (after_dw, 0)
        }
    } else {
        (after_dw, 0)
    };
    let total = smem.bytes();
    if total > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    plan.stage_smem_bytes = total - shares_off;
    plan.total_smem_bytes = total;
    let fits_two = total <= half_cap
        && plan.threads_per_block <= 512
        && plan.threads_per_block * 2 <= facts.resident_threads
        && est_regs <= facts.block_registers / (plan.threads_per_block * 2);
    plan.min_cta_per_sm = if fits_two { 2 } else { 1 };
    Ok((
        plan,
        MixedSourcesSmemLayout {
            shares_off,
            w_off,
            dw_off,
            dw_k_tile,
            q_stage_off,
            q_stage_cols,
            pass1_batch,
            red_slots,
        },
    ))
}

/// Validates [`MixedSourcesSpec`] together with [`MixedSourcesOptions`] (sizing backward and
/// table-folded SMEM buffers).
pub(crate) fn validate_mixed_sources_plan_with_options(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<RowLaunchPlan, RowSpecError> {
    validate_mixed_sources_layout(spec, opts, facts).map(|(plan, _)| plan)
}

/// Emits fused LoopRes+ multi-source depth read (`anchored` or `mixture`):
/// computes per-source squares and query dots in Pass 1, exact RMS-scaled softmax / anchored
/// `n * softmax` shares in SMEM, and weighted departure (+ optional shifted state add) in Pass 2.
pub fn emit_mixed_sources_ptx(spec: MixedSourcesSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mixed_sources_ptx_with_options(spec, MixedSourcesOptions::default(), facts)
}

fn plan_mixed_sources_inner(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, MixedSourcesSmemLayout, PlannedRowKernel), RowSpecError> {
    let (plan, layout) = validate_mixed_sources_layout(spec, opts, facts)?;
    let n_src = spec.sources;
    let explicit_n = if opts.last_partial { n_src - 1 } else { n_src };
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let table_folded = opts.is_table_folded();
    let r = opts.table_rows;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;

    // Identify which device arg carries `[R, ...]` and `[..., D]` (handles `explicit_n == 0`
    // together with `table_folded`, where `p_weights` is `[R_w, r]` and `p_query` is `[r, D]`,
    // so `p_state [R, D]` is the canonical row/col carrier).
    let weights_arg: Option<u8> = if table_folded {
        Some(u8::from(explicit_n > 0))
    } else {
        None
    };
    let row_dim_arg: u8 = if explicit_n > 0 || !table_folded {
        0
    } else {
        3 + u8::from(is_anchored) + u8::from(spec.has_known) + u8::from(spec.has_valid)
    };
    let eq_r = DimConstraint::EqArgDim { arg: row_dim_arg, dim: 0 };
    let (cols_dim, nd_dim, p_cols_rule) = if explicit_n > 0 {
        let exp_u16 = u16::try_from(explicit_n).map_err(|_| RowSpecError::InvalidStreamCount)?;
        let n_u16 = u16::try_from(n_src).map_err(|_| RowSpecError::InvalidStreamCount)?;
        (
            DimConstraint::DivArgDim { arg: 0, dim: 1, div: exp_u16 },
            if explicit_n == n_src {
                DimConstraint::EqArgDim { arg: 0, dim: 1 }
            } else {
                DimConstraint::MulDivArgDim { arg: 0, dim: 1, mul: n_u16, div: exp_u16 }
            },
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: explicit_n },
        )
    } else {
        // `last_partial && sources == 1`: `p_query` (non-folded) or `p_state` (folded) is `[R, D]`.
        (
            DimConstraint::EqArgDim { arg: row_dim_arg, dim: 1 },
            DimConstraint::EqArgDim { arg: row_dim_arg, dim: 1 },
            ScalarParamRule::EqArgDim { arg: row_dim_arg, dim: 1 },
        )
    };
    let same_src_dtype = (explicit_n > 0).then_some(0);
    let r_row_constraint = match weights_arg {
        Some(wa) => DimConstraint::MultipleOfArgDim { arg: wa, dim: 0 },
        None => d_any,
    };

    let mut params = Vec::new();
    let mut arg_specs = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    if explicit_n > 0 {
        params.push(PtxParam { name: "p_sources".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [r_row_constraint, DimConstraint::MultipleOf(explicit_n), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    if table_folded {
        params.push(PtxParam { name: "p_weights".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::Fixed(r.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    params.push(PtxParam { name: "p_query".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    scalar_rules.push(ScalarParamRule::Any);
    arg_specs.push(FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: if table_folded {
            [DimConstraint::Fixed(r.into()), cols_dim, d_any, d_any, d_any]
        } else if explicit_n > 0 {
            [eq_r, cols_dim, d_any, d_any, d_any]
        } else {
            [d_any, d_any, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    });
    params.push(PtxParam { name: "p_starts".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    scalar_rules.push(ScalarParamRule::Any);
    arg_specs.push(FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(1),
        dims: [DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    });

    if is_anchored {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [
                if table_folded { DimConstraint::Fixed(r.into()) } else { eq_r },
                nd_dim,
                d_any,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
    }
    if spec.has_known {
        params.push(PtxParam { name: "p_known".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [
                if table_folded { DimConstraint::Fixed(r.into()) } else { eq_r },
                DimConstraint::Fixed(n_src.into()),
                d_any,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
    }
    if spec.has_valid {
        params.push(PtxParam { name: "p_valid".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    let has_state = spec.shifted || opts.last_partial;
    let state_arg_idx = has_state.then_some(arg_specs.len() as u8);
    if has_state {
        let state_is_carrier = explicit_n == 0 && table_folded;
        params.push(PtxParam { name: "p_state".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: if state_is_carrier {
                [r_row_constraint, d_any, d_any, d_any, d_any]
            } else {
                [eq_r, cols_dim, d_any, d_any, d_any]
            },
            same_dtype_as_arg: same_src_dtype,
        });
    }
    if opts.last_partial {
        params.push(PtxParam { name: "p_anchor".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, cols_dim, d_any, d_any, d_any],
            same_dtype_as_arg: same_src_dtype.or(state_arg_idx),
        });
    }

    let io_same = same_src_dtype.or(state_arg_idx);
    let mut ret_specs = Vec::new();
    let mut dq_ret_idx = 0u8;
    if !opts.backward {
        let out_mask = if spec.shifted { io_mask } else { f32_mask };
        params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, cols_dim, d_any, d_any, d_any],
            same_dtype_as_arg: if spec.shifted { io_same } else { None },
        });
        if opts.emit_stream {
            params.push(PtxParam { name: "p_stream_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: out_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: if spec.shifted { io_same } else { None },
            });
        }
    } else {
        // Backward cotangent inputs.
        let dout_mask = if spec.shifted { io_mask } else { f32_mask };
        params.push(PtxParam { name: "p_dout".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: dout_mask,
            rank: Some(2),
            dims: [eq_r, cols_dim, d_any, d_any, d_any],
            same_dtype_as_arg: if spec.shifted { io_same } else { None },
        });
        if opts.emit_stream {
            params.push(PtxParam { name: "p_dstream".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: dout_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: if spec.shifted { io_same } else { None },
            });
        }
        // Backward cotangent outputs.
        if explicit_n > 0 {
            params.push(PtxParam { name: "p_dsources".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::EqArgDim { arg: 0, dim: 1 }, d_any, d_any, d_any],
                same_dtype_as_arg: Some(0),
            });
        }
        dq_ret_idx = ret_specs.len() as u8;
        params.push(PtxParam { name: "p_dquery".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(dq_ret_idx));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(if table_folded {
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [d_any, DimConstraint::Fixed(r.into()), cols_dim, d_any, d_any],
                same_dtype_as_arg: None,
            }
        } else {
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            }
        });
        params.push(PtxParam { name: "p_dstarts".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        if is_anchored {
            params.push(PtxParam { name: "p_dbias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(if table_folded {
                FormalBufferSpec {
                    dtype_mask: f32_mask,
                    rank: Some(3),
                    dims: [
                        DimConstraint::EqRetDim { ret: dq_ret_idx, dim: 0 },
                        DimConstraint::Fixed(r.into()),
                        nd_dim,
                        d_any,
                        d_any,
                    ],
                    same_dtype_as_arg: None,
                }
            } else {
                FormalBufferSpec {
                    dtype_mask: f32_mask,
                    rank: Some(2),
                    dims: [eq_r, nd_dim, d_any, d_any, d_any],
                    same_dtype_as_arg: None,
                }
            });
        }
        if spec.has_known {
            params.push(PtxParam { name: "p_dknown".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        if has_state {
            params.push(PtxParam { name: "p_dstate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: io_same,
            });
        }
        if opts.last_partial {
            params.push(PtxParam { name: "p_danchor".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: io_same,
            });
        }
        if opts.want_dweights {
            params.push(PtxParam { name: "p_dweights".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(r.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: row_dim_arg, dim: 0 },
        p_cols_rule,
    ]);
    if let Some(wa) = weights_arg {
        params.push(PtxParam { name: "p_weight_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: wa, dim: 0 });
    }
    params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    param_roles.push(FormalParamRole::ScalarF32);
    scalar_rules.push(ScalarParamRule::Any);

    let grid_x = if opts.backward && table_folded {
        GridDimRule::EqRetDim { ret: dq_ret_idx, dim: 0 }
    } else {
        GridDimRule::EqArgDim { arg: row_dim_arg, dim: 0 }
    };

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [grid_x, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
    });
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, layout, planned))
}

/// Plans a Stage 4 LoopRes+ multi-source depth read kernel without emitting PTX or auditing.
pub fn plan_mixed_sources_with_facts(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mixed_sources_with_options(spec, MixedSourcesOptions::default(), facts)
}

/// Plans a Stage 4 LoopRes+ multi-source depth read (forward/backward, optional `Partial(state, anchor)`,
/// optional start-weighed stream output/cotangent, optional table-folded query/bias/known) without emitting PTX.
pub fn plan_mixed_sources_with_options(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mixed_sources_inner(spec, opts, facts).map(|(_, _, planned)| planned)
}

pub fn emit_mixed_sources_ptx_with_facts(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mixed_sources_ptx_with_options(spec, MixedSourcesOptions::default(), facts)
}

/// Emits a certified Stage 4 LoopRes+ multi-source depth read kernel (forward or backward, with
/// optional `Partial(state, anchor)` last source, optional start-weighed stream output/cotangent,
/// and optional table-folded query/bias/known with sparse non-zero knot skipping).
pub fn emit_mixed_sources_ptx_with_options(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, layout, planned) = plan_mixed_sources_inner(spec, opts, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let n_src = spec.sources;
    let explicit_n = if opts.last_partial { n_src - 1 } else { n_src };
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let has_state = spec.shifted || opts.last_partial;
    let table_folded = opts.is_table_folded();
    let r = opts.table_rows;
    let persistent = opts.backward && table_folded;
    let shares_smem_off = layout.shares_off;

    let mut ext = String::new();
    if opts.backward {
        ext.push_str("_bwd");
    }
    if opts.last_partial {
        ext.push_str("_part");
    }
    if opts.emit_stream {
        ext.push_str("_str");
    }
    if table_folded {
        ext.push_str(&format!("_tbl{r}"));
    }
    if opts.want_dweights {
        ext.push_str("_dw");
    }
    let spec_key = format!(
        "rime_rows_mixed_sources_{}_{}_n{}_sc{}_k{}_v{}_sh{}_t{}_qs{}_dwk{}_{}{}{}_{}",
        if is_anchored { "anchored" } else { "mixture" },
        spec.io_dtype.tag(),
        n_src,
        u8::from(spec.scaled),
        u8::from(spec.has_known),
        u8::from(spec.has_valid),
        u8::from(spec.shifted),
        stride,
        layout.q_stage_cols,
        layout.dw_k_tile,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        ext,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_mixed_sources_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    const V_VEC: [&str; 4] = ["%f_vv0", "%f_vv1", "%f_vv2", "%f_vv3"];
    const Q_VEC: [&str; 4] = ["%f_vq0", "%f_vq1", "%f_vq2", "%f_vq3"];
    const T_VEC: [&str; 4] = ["%f_vt0", "%f_vt1", "%f_vt2", "%f_vt3"];
    const A0_VEC: [&str; 4] = ["%f_va0", "%f_va1", "%f_va2", "%f_va3"];
    const A1_VEC: [&str; 4] = ["%f_vb0", "%f_vb1", "%f_vb2", "%f_vb3"];
    const BS_VEC: [&str; 4] = ["%f_vs0", "%f_vs1", "%f_vs2", "%f_vs3"];
    const DQ_VEC: [&str; 4] = ["%f_vd0", "%f_vd1", "%f_vd2", "%f_vd3"];
    let out_dt = if spec.shifted { spec.io_dtype } else { ReductionIoDType::F32 };
    let io_align = 4 * elem_bytes;
    let out_align = 4 * out_dt.element_bytes();
    let vstride_cols = u64::from(stride) * 4;
    if layout.q_stage_cols > 0 {
        debug_assert_eq!(layout.q_stage_off % 16, 0);
    }

    let emit_load_4 = |body: &mut Vec<String>, dsts: &[&str; 4], ptr: &str, dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v4_global_load_to_f32(body, dsts, ptr, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_v2_global_load_to_f32(body, dsts, ptr, dt),
    };
    let emit_store_4 = |body: &mut Vec<String>, ptr: &str, srcs: &[&str; 4], dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v4_global_store_from_f32(body, ptr, srcs, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_v2_global_store_from_f32(body, ptr, srcs, dt),
    };
    // Shared 4-lane global load/store: `vec_mode=true` emits coalesced `v4.f32`/`v2.b32`;
    // `vec_mode=false` populates the exact same 4-lane registers via `%p_l0..3`-guarded scalar
    // ops (preserving `ptr` in `%rd_ptr` using `%rd_ptr2` for lane offsets) so every reduction
    // and `d_weights` accumulation executes in identical FP32 order across both paths.
    let emit_load_4_mode = |body: &mut Vec<String>,
                            dsts: &[&str; 4],
                            ptr: &str,
                            dt: ReductionIoDType,
                            vec_mode: bool,
                            tag: &str| {
        if vec_mode {
            emit_load_4(body, dsts, ptr, dt);
        } else {
            let eb = dt.element_bytes();
            for (e, &dst) in dsts.iter().enumerate() {
                body.push(format!("mov.f32 {dst}, 0f00000000;"));
                body.push(format!("@!%p_l{e} bra L_{tag}_l{e};"));
                if e == 0 {
                    emit_scalar_load_to_f32(body, dst, ptr, dt);
                } else {
                    body.push(format!("add.u64 %rd_ptr2, {ptr}, {};", (e as u32) * eb));
                    emit_scalar_load_to_f32(body, dst, "%rd_ptr2", dt);
                }
                body.push(format!("L_{tag}_l{e}:"));
            }
        }
    };
    let emit_store_2 = |body: &mut Vec<String>, ptr: &str, srcs: &[&str; 2], dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v2_global_store_from_f32(body, ptr, srcs, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_b32_global_store_from_f32(body, ptr, srcs, dt),
    };
    let emit_store_4_mode = |body: &mut Vec<String>,
                             ptr: &str,
                             srcs: &[&str; 4],
                             dt: ReductionIoDType,
                             vec_mode: bool,
                             tag: &str| {
        if vec_mode {
            emit_store_4(body, ptr, srcs, dt);
        } else {
            // Coalesce any aligned live 4-lane (`v4.f32`/`v2.b32`) or 2-lane (`v2.f32`/`b32`)
            // stores before falling back to scalar stores for odd/unaligned lanes (`coalesced-stores`).
            let eb = dt.element_bytes();
            body.push(format!("cvt.u32.u64 %r_off, {ptr};"));
            body.push(format!("and.b32 %r_align, %r_off, {};", eb * 4 - 1));
            body.push("setp.eq.u32 %p_nz, %r_align, 0; and.pred %p_nz, %p_nz, %p_l3;".into());
            body.push(format!("@!%p_nz bra L_{tag}_h0;"));
            emit_store_4(body, ptr, srcs, dt);
            body.push(format!("bra L_{tag}_sd;"));
            for half in 0..2usize {
                let lane0 = half * 2;
                let lane1 = lane0 + 1;
                body.push(format!("L_{tag}_h{half}:"));
                if half == 1 {
                    body.push(format!("@!%p_l2 bra L_{tag}_sd;"));
                }
                body.push(format!("and.b32 %r_align, %r_off, {};", eb * 2 - 1));
                body.push(format!("setp.eq.u32 %p_nz, %r_align, 0; and.pred %p_nz, %p_nz, %p_l{lane1};"));
                body.push(format!("@!%p_nz bra L_{tag}_sc{half};"));
                let hptr = if half == 0 {
                    ptr
                } else {
                    body.push(format!("add.u64 %rd_ptr2, {ptr}, {};", (lane0 as u32) * eb));
                    "%rd_ptr2"
                };
                emit_store_2(body, hptr, &[srcs[lane0], srcs[lane1]], dt);
                body.push(format!("bra L_{tag}_d{half}; L_{tag}_sc{half}:"));
                for e in [lane0, lane1] {
                    body.push(format!("@!%p_l{e} bra L_{tag}_s{e};"));
                    if e == 0 {
                        emit_scalar_store_from_f32(body, ptr, srcs[e], dt);
                    } else {
                        body.push(format!("add.u64 %rd_ptr2, {ptr}, {};", (e as u32) * eb));
                        emit_scalar_store_from_f32(body, "%rd_ptr2", srcs[e], dt);
                    }
                    body.push(format!("L_{tag}_s{e}:"));
                }
                body.push(format!("L_{tag}_d{half}:"));
            }
            body.push(format!("L_{tag}_sd:"));
        }
    };
    let emit_lane_preds = |body: &mut Vec<String>| {
        for e in 0..4u64 {
            body.push(format!("add.u64 %rd_tmp, %rd_col64, {e}; setp.lt.u64 %p_l{e}, %rd_tmp, %rd_cols64;"));
        }
    };

    let mut body = Vec::with_capacity(960);
    body.push("// Stage 4 LoopRes+ fused multi-source depth read".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    // Keep only inner-loop base pointers in registers; phase-local pointers are loaded from
    // constant-cache parameter memory on demand to avoid register pressure across persistent rows.
    body.push("ld.param.u64 %rd_q, [p_query]; cvta.to.global.u64 %rd_q, %rd_q;".into());
    if is_anchored {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols]; ld.param.f32 %f_eps, [p_eps];".into());
    if table_folded {
        body.push("ld.param.u32 %r_wrows, [p_weight_rows];".into());
    }
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_ms; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    // Slot 0 holds `scores` -> `shares` in place; slot 1 caches `p_starts[0..n_src]` once per CTA;
    // backward slots 2..7 hold `inv`, `dot`, `dsh` (retired into `d_score`), `dv` (`d_starts_row`), `al`, `bt`.
    body.push(format!("add.u32 %r_sc_base, %r_smem_base, {shares_smem_off};"));
    body.push("mov.u32 %r_sh_base, %r_sc_base;".into());
    body.push(format!("add.u32 %r_st_base, %r_sc_base, {};", n_src * 4));
    if opts.backward {
        body.push(format!("add.u32 %r_inv_base, %r_sc_base, {};", 2 * n_src * 4));
        body.push(format!("add.u32 %r_dot_base, %r_sc_base, {};", 3 * n_src * 4));
        body.push(format!("add.u32 %r_dsh_base, %r_sc_base, {};", 4 * n_src * 4));
        body.push(format!("add.u32 %r_dv_base, %r_sc_base, {};", 5 * n_src * 4));
        body.push(format!("add.u32 %r_al_base, %r_sc_base, {};", 6 * n_src * 4));
        body.push(format!("add.u32 %r_bt_base, %r_sc_base, {};", 7 * n_src * 4));
    }
    if table_folded {
        body.push(format!("add.u32 %r_w_base, %r_smem_base, {};", layout.w_off));
        if opts.want_dweights {
            body.push(format!("add.u32 %r_dw_base, %r_smem_base, {};", layout.dw_off));
        }
        if layout.q_stage_cols > 0 {
            body.push(format!("add.u32 %r_q_base, %r_smem_base, {};", layout.q_stage_off));
        }
    }
    // Stage `p_starts[0..n_src]` into SMEM once per CTA, eliminating `n_src * cols` global reloads.
    body.push("ld.param.u64 %rd_base, [p_starts]; cvta.to.global.u64 %rd_base, %rd_base;".into());
    body.push("mov.u32 %r_s, %r_tid;".into());
    body.push(format!("L_st_ld: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_st_sync;"));
    body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_st_ld; L_st_sync: bar.sync 0;"));

    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    if spec.scaled {
        if spec.accurate {
            body.push("sqrt.rn.f32 %f_tmp, %f_cols; div.rn.f32 %f_fac, 0f3f800000, %f_tmp;".into());
        } else {
            body.push("rsqrt.approx.ftz.f32 %f_fac, %f_cols;".into());
        }
    } else {
        body.push("mov.f32 %f_fac, 0f3f800000;".into());
    }
    body.push("cvt.u64.u32 %rd_cols64, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_df_bytes, %r_cols, 4;".into());

    // CTA-uniform `vlen = 4` alignment guard checked once against `%rd_df_bytes` (enforcing
    // `cols % 4 == 0` so every row/source stride preserves alignment) and every active tensor base.
    body.push("or.b64 %rd_or_ptrs, %rd_df_bytes, %rd_q;".into());
    if is_anchored {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_bias", 16);
    }
    let or_param_ptr = |body: &mut Vec<String>, param: &str, align: u32| {
        body.push(format!("ld.param.u64 %rd_base, [{param}]; cvta.to.global.u64 %rd_base, %rd_base;"));
        emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_base", align);
    };
    if explicit_n > 0 {
        or_param_ptr(&mut body, "p_sources", io_align);
    }
    if has_state {
        or_param_ptr(&mut body, "p_state", io_align);
    }
    if opts.last_partial {
        or_param_ptr(&mut body, "p_anchor", io_align);
    }
    if !opts.backward {
        or_param_ptr(&mut body, "p_out", out_align);
        if opts.emit_stream {
            or_param_ptr(&mut body, "p_stream_out", out_align);
        }
    } else {
        or_param_ptr(&mut body, "p_dout", out_align);
        if opts.emit_stream {
            or_param_ptr(&mut body, "p_dstream", out_align);
        }
        if explicit_n > 0 {
            or_param_ptr(&mut body, "p_dsources", io_align);
        }
        or_param_ptr(&mut body, "p_dquery", 16);
        if is_anchored {
            or_param_ptr(&mut body, "p_dbias", 16);
        }
        if has_state {
            or_param_ptr(&mut body, "p_dstate", io_align);
        }
        if opts.last_partial {
            or_param_ptr(&mut body, "p_danchor", io_align);
        }
    }
    body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15; setp.eq.u32 %p_vec, %r_align, 0;".into());

    if persistent {
        // Persistent CTAs zero their own `[r, D]` and `[r, n * D]` partial slices before looping
        // rows so even CTAs with `ctaid.x >= rows` leave clean deterministic zeros.
        let emit_zero_f32_slice = |body: &mut Vec<String>, tag: &str, base_reg: &str, elems_reg: &str| {
            body.push("mov.f32 %f_tmp, 0f00000000;".into());
            body.push(format!("@!%p_vec bra L_{tag}_s;"));
            body.push("mul.wide.u32 %rd_zi, %r_tid, 4;".into());
            body.push(format!("L_{tag}_v: setp.ge.u64 %p_done, %rd_zi, {elems_reg}; @%p_done bra L_{tag}_e;"));
            body.push(format!("shl.b64 %rd_tmp, %rd_zi, 2; add.u64 %rd_ptr, {base_reg}, %rd_tmp;"));
            body.push("st.global.v4.f32 [%rd_ptr], {%f_tmp, %f_tmp, %f_tmp, %f_tmp};".into());
            body.push(format!("add.u64 %rd_zi, %rd_zi, {vstride_cols}; bra L_{tag}_v;"));
            body.push(format!("L_{tag}_s: cvt.u64.u32 %rd_zi, %r_tid;"));
            body.push(format!("L_{tag}: setp.ge.u64 %p_done, %rd_zi, {elems_reg}; @%p_done bra L_{tag}_e;"));
            body.push(format!("shl.b64 %rd_tmp, %rd_zi, 2; add.u64 %rd_ptr, {base_reg}, %rd_tmp; st.global.f32 [%rd_ptr], %f_tmp;"));
            body.push(format!("add.u64 %rd_zi, %rd_zi, {stride}; bra L_{tag}; L_{tag}_e:"));
        };
        body.push("mov.u32 %r_cta, %ctaid.x; mov.u32 %r_nctas, %nctaid.x;".into());
        body.push(format!("mul.wide.u32 %rd_qtbl_el, %r_cols, {r};"));
        body.push("shl.b64 %rd_qtbl_bytes, %rd_qtbl_el, 2;".into());
        body.push("ld.param.u64 %rd_base, [p_dquery]; cvta.to.global.u64 %rd_base, %rd_base;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_cta; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_qtbl_bytes; add.u64 %rd_dq_cta, %rd_base, %rd_tmp;".into());
        emit_zero_f32_slice(&mut body, "zq", "%rd_dq_cta", "%rd_qtbl_el");
        if is_anchored {
            body.push(format!("mul.lo.u64 %rd_btbl_el, %rd_qtbl_el, {n_src};"));
            body.push("shl.b64 %rd_btbl_bytes, %rd_btbl_el, 2;".into());
            body.push("ld.param.u64 %rd_base, [p_dbias]; cvta.to.global.u64 %rd_base, %rd_base;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_cta; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_btbl_bytes; add.u64 %rd_db_cta, %rd_base, %rd_tmp;".into());
            emit_zero_f32_slice(&mut body, "zb", "%rd_db_cta", "%rd_btbl_el");
        }
        body.push("bar.sync 0;".into());
    }
    if table_folded {
        body.push("setp.eq.u32 %p_oob, %r_wrows, 0; @%p_oob bra L_exit;".into());
        body.push("setp.gt.u32 %p_oob, %r_wrows, %r_rows; @%p_oob bra L_exit;".into());
        body.push("div.u32 %r_per, %r_rows, %r_wrows;".into());
        body.push("setp.eq.u32 %p_oob, %r_per, 0; @%p_oob bra L_exit;".into());
    }
    if persistent {
        body.push("cvt.u64.u32 %rd_row64, %r_cta; cvt.u64.u32 %rd_rows64, %r_rows; cvt.u64.u32 %rd_nctas64, %r_nctas;".into());
        body.push("L_row_loop: setp.ge.u64 %p_oob, %rd_row64, %rd_rows64; @%p_oob bra L_exit;".into());
        body.push("cvt.u32.u64 %r_row, %rd_row64;".into());
    } else {
        body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    }

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2;".into());
    if explicit_n > 0 {
        body.push(format!("mul.lo.u64 %rd_src_off, %rd_row_off, {explicit_n};"));
        body.push("ld.param.u64 %rd_base, [p_sources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_src_row, %rd_base, %rd_src_off;".into());
    }
    if !table_folded {
        body.push("add.u64 %rd_q_row, %rd_q, %rd_row_f_off;".into());
        if is_anchored {
            body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_f_off, {n_src}; add.u64 %rd_bias_row, %rd_bias, %rd_tmp;"));
        }
    }
    if has_state {
        body.push("ld.param.u64 %rd_base, [p_state]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_state_row, %rd_base, %rd_row_off;".into());
    }
    if opts.last_partial {
        body.push("ld.param.u64 %rd_base, [p_anchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_anch_row, %rd_base, %rd_row_off;".into());
    }
    if !opts.backward {
        let out_row_off = if spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
        body.push(format!("ld.param.u64 %rd_base, [p_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_out_row, %rd_base, {out_row_off};"));
        if opts.emit_stream {
            body.push(format!("ld.param.u64 %rd_base, [p_stream_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_strout_row, %rd_base, {out_row_off};"));
        }
    } else {
        let dout_row_off = if spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
        body.push(format!("ld.param.u64 %rd_base, [p_dout]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dout_row, %rd_base, {dout_row_off};"));
        if opts.emit_stream {
            body.push(format!("ld.param.u64 %rd_base, [p_dstream]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dstr_row, %rd_base, {dout_row_off};"));
        }
    }

    // Table-folded setup: collaboratively load `p_weights[w_row, 0..r]` into affine SMEM
    // `%r_w_base[k]` (so every SMEM access is data-independent affine while zero knots are skipped
    // uniformly across the CTA before any global table access), and optionally stage `q[0..cols]`.
    let emit_table_fold_4 = |body: &mut Vec<String>,
                             tag: &str,
                             tbl_base: &str,
                             dsts: &[&str; 4],
                             by_source: bool,
                             vec_mode: bool| {
        for &dr in dsts {
            body.push(format!("mov.f32 {dr}, 0f00000000;"));
        }
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}_f4l: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_{tag}_f4dn;"));
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; ld.shared.f32 %f_kw, [%r_saddr];".into());
        body.push(format!("setp.eq.f32 %p_nz, %f_kw, 0f00000000; @%p_nz bra L_{tag}_f4sk;"));
        if by_source {
            body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; cvt.u64.u32 %rd_tmp, %r_ks; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;"));
        } else {
            body.push("cvt.u64.u32 %rd_tmp, %r_k; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        }
        body.push(format!("add.u64 %rd_ptr, {tbl_base}, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_f4"));
        for (&dr, &tr) in dsts.iter().zip(&T_VEC) {
            body.push(format!("fma.rn.f32 {dr}, %f_kw, {tr}, {dr};"));
        }
        body.push(format!("L_{tag}_f4sk: add.u32 %r_k, %r_k, 1; bra L_{tag}_f4l; L_{tag}_f4dn:"));
    };
    let emit_inline_fold_q_4 = |body: &mut Vec<String>, tag: &str, vec_mode: bool| {
        emit_table_fold_4(body, &format!("{tag}_q"), "%rd_q", &Q_VEC, false, vec_mode);
    };
    if table_folded {
        body.push("div.u32 %r_wrow, %r_row, %r_per;".into());
        body.push(format!("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_wrow, {}; add.u64 %rd_base, %rd_base, %rd_tmp;", r * 4));
        body.push("mov.u32 %r_k, %r_tid;".into());
        body.push(format!("L_w_load: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_w_sync;"));
        body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_kw, [%rd_ptr];".into());
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; st.shared.f32 [%r_saddr], %f_kw;".into());
        body.push(format!("add.u32 %r_k, %r_k, {stride}; bra L_w_load;"));
        body.push("L_w_sync: bar.sync 0;".into());
        if layout.q_stage_cols > 0 {
            body.push(format!("setp.le.u32 %p_stq, %r_cols, {}; @!%p_stq bra L_qst_sync;", layout.q_stage_cols));
            body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
            body.push("@!%p_vec bra L_qst_s;".into());
            for vec_mode in [true, false] {
                let m = if vec_mode { "v" } else { "s" };
                body.push(format!("L_qst_{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_qst_sync;"));
                if !vec_mode {
                    emit_lane_preds(&mut body);
                }
                body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
                emit_inline_fold_q_4(&mut body, &format!("qst_{m}"), vec_mode);
                body.push("cvt.u32.u64 %r_off, %rd_fcoff; add.u32 %r_saddr, %r_q_base, %r_off;".into());
                if vec_mode {
                    emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &Q_VEC, ReductionIoDType::F32);
                } else {
                    for (e, &qr) in Q_VEC.iter().enumerate() {
                        body.push(format!("@%p_l{e} st.shared.f32 [%r_saddr + {}], {qr};", e * 4));
                    }
                }
                body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_qst_{m};"));
            }
            body.push("L_qst_sync: bar.sync 0;".into());
        }
    }

    let emit_load_q_4 = |body: &mut Vec<String>, tag: &str, vec_mode: bool| {
        if !table_folded {
            body.push("add.u64 %rd_ptr, %rd_q_row, %rd_fcoff;".into());
            emit_load_4_mode(body, &Q_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_q"));
        } else if layout.q_stage_cols > 0 {
            body.push(format!("@!%p_stq bra L_{tag}_q4inl;"));
            body.push("cvt.u32.u64 %r_off, %rd_fcoff; add.u32 %r_saddr, %r_q_base, %r_off;".into());
            if vec_mode {
                emit_v4_smem_load_to_f32(body, &Q_VEC, "%r_saddr", ReductionIoDType::F32);
            } else {
                for (e, &qr) in Q_VEC.iter().enumerate() {
                    body.push(format!("mov.f32 {qr}, 0f00000000; @%p_l{e} ld.shared.f32 {qr}, [%r_saddr + {}];", e * 4));
                }
            }
            body.push(format!("bra L_{tag}_q4done; L_{tag}_q4inl:"));
            emit_inline_fold_q_4(body, tag, vec_mode);
            body.push(format!("L_{tag}_q4done:"));
        } else {
            emit_inline_fold_q_4(body, tag, vec_mode);
        }
    };

    let emit_load_bias_4 = |body: &mut Vec<String>, dsts: &[&str; 4], tag: &str, vec_mode: bool| {
        if !table_folded {
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_bias_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
            emit_load_4_mode(body, dsts, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_b"));
        } else {
            emit_table_fold_4(body, &format!("{tag}_b"), "%rd_bias", dsts, true, vec_mode);
        }
    };

    // Helper: load source `%r_s` into 4-lane `V_VEC`, forming `Partial(state, anchor)` on the fly
    // for `s == n_src - 1` when `opts.last_partial` is set.
    let emit_load_source_4 = |body: &mut Vec<String>, tag: &str, vec_mode: bool| {
        let emit_part_4 = |body: &mut Vec<String>| {
            body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_st"));
            body.push("add.u64 %rd_ptr, %rd_anch_row, %rd_coff;".into());
            emit_load_4_mode(body, &T_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_an"));
            for (&vr, &tr) in V_VEC.iter().zip(&T_VEC) {
                body.push(format!("sub.f32 {vr}, {vr}, {tr};"));
                emit_round_to_io_f32(body, vr, spec.io_dtype);
            }
        };
        if !opts.last_partial {
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_src_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_src"));
        } else if explicit_n == 0 {
            emit_part_4(body);
        } else {
            body.push(format!("setp.eq.u32 %p_last, %r_s, {}; @%p_last bra L_{tag}_vpart;", n_src - 1));
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_src_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_src"));
            body.push(format!("bra L_{tag}_vdone; L_{tag}_vpart:"));
            emit_part_4(body);
            body.push(format!("L_{tag}_vdone:"));
        }
    };

    // Pass 1: chunk sources in register-budgeted groups of `pass1_batch` (`<= 4`) so `query`,
    // `dout`, and `dstream` are loaded once per chunk (up to 4x less HBM traffic) and all
    // `pass1_batch * m_acc` scalars reduce via a single-barrier `emit_block_reduce_f32_batch`.
    let pass1_batch = layout.pass1_batch;
    let m_acc = mixed_sources_pass1_accs(spec, opts);
    let idx_dv: Option<u32> = opts.backward.then_some(2);
    let idx_dsh: Option<u32> = (opts.backward && is_anchored).then_some(3);
    let idx_dsd: Option<u32> = (opts.backward && opts.emit_stream).then_some(if is_anchored { 4 } else { 3 });
    let pa_reg = |b: u32, m: u32| format!("%f_pa{}", b * m_acc + m);
    let multi_chunks = n_src > pass1_batch;
    let exact_chunks = n_src.is_multiple_of(pass1_batch);
    body.push("mov.u32 %r_sbase, 0;".into());
    if multi_chunks {
        body.push(format!("L_ms_p1: setp.ge.u32 %p_sd, %r_sbase, {n_src}; @%p_sd bra L_ms_sh;"));
    }
    for b in 0..pass1_batch {
        for m in 0..m_acc {
            body.push(format!("mov.f32 {}, 0f00000000;", pa_reg(b, m)));
        }
        if opts.backward {
            if b == 0 {
                body.push("mov.u32 %r_s, %r_sbase;".into());
            } else {
                body.push(format!("add.u32 %r_s, %r_sbase, {b};"));
            }
            if b > 0 && !exact_chunks {
                body.push(format!("setp.lt.u32 %p_sd, %r_s, {n_src}; selp.u32 %r_s, %r_s, 0, %p_sd;"));
            }
            body.push(format!(
                "shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_pom{b}, [%r_saddr];"
            ));
        }
    }
    body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
    body.push("@!%p_vec bra L_ms_c1s;".into());
    for vec_mode in [true, false] {
        let m = if vec_mode { "v" } else { "s" };
        let tag = format!("p1_{m}");
        body.push(format!("L_ms_c1{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_ms_c1e;"));
        if !vec_mode {
            emit_lane_preds(&mut body);
        }
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
        body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
        emit_load_q_4(&mut body, &tag, vec_mode);
        if opts.backward {
            let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
            body.push(format!("add.u64 %rd_ptr, %rd_dout_row, {do_off};"));
            emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("{tag}_do"));
            if opts.emit_stream {
                body.push(format!("add.u64 %rd_ptr, %rd_dstr_row, {do_off};"));
                emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", out_dt, vec_mode, &format!("{tag}_ds"));
            }
        }
        for b in 0..pass1_batch {
            if b == 0 {
                body.push("mov.u32 %r_s, %r_sbase;".into());
            } else {
                body.push(format!("add.u32 %r_s, %r_sbase, {b};"));
                if !exact_chunks {
                    body.push(format!("setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_c1{m}_b{b}e;"));
                }
            }
            let btag = format!("{tag}_b{b}");
            emit_load_source_4(&mut body, &btag, vec_mode);
            if opts.backward && is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &btag, vec_mode);
            }
            let a_sq = pa_reg(b, 0);
            let a_dot = pa_reg(b, 1);
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                let vr = V_VEC[e];
                let qr = Q_VEC[e];
                body.push(format!("{pfx}fma.rn.f32 {a_sq}, {vr}, {vr}, {a_sq}; {pfx}fma.rn.f32 {a_dot}, {vr}, {qr}, {a_dot};"));
                if let Some(idv) = idx_dv {
                    let a_dv = pa_reg(b, idv);
                    let dor = A0_VEC[e];
                    body.push(format!("{pfx}mul.f32 %f_tmp, {dor}, {vr}; {pfx}add.f32 {a_dv}, {a_dv}, %f_tmp;"));
                }
                if let Some(idsh) = idx_dsh {
                    let a_dsh = pa_reg(b, idsh);
                    let bsr = BS_VEC[e];
                    body.push(format!("{pfx}add.f32 %f_bs, %f_pom{b}, {bsr}; {pfx}fma.rn.f32 {a_dsh}, %f_tmp, %f_bs, {a_dsh};"));
                }
                if let Some(idsd) = idx_dsd {
                    let a_dsd = pa_reg(b, idsd);
                    let dsr = A1_VEC[e];
                    body.push(format!("{pfx}fma.rn.f32 {a_dsd}, {dsr}, {vr}, {a_dsd};"));
                }
            }
            if b > 0 && !exact_chunks {
                body.push(format!("L_ms_c1{m}_b{b}e:"));
            }
        }
        body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_ms_c1{m};"));
    }
    body.push("L_ms_c1e:".into());
    let all_pa: Vec<String> = (0..pass1_batch * m_acc).map(|i| format!("%f_pa{i}")).collect();
    let red_chunk = layout.red_slots as usize;
    let red_chunks = all_pa.len().div_ceil(red_chunk);
    for (ci, chunk) in all_pa.chunks(red_chunk).enumerate() {
        let pairs: Vec<(&str, &str)> = chunk.iter().map(|r| (r.as_str(), r.as_str())).collect();
        emit_block_reduce_f32_batch(
            &mut body,
            &pairs,
            ReduceOp::Sum,
            plan.warps_per_block,
            0,
            &format!("ms_p1_{ci}"),
            ci + 1 < red_chunks,
        );
    }
    body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_sn;".into());
    for b in 0..pass1_batch {
        if b == 0 {
            body.push("mov.u32 %r_s, %r_sbase;".into());
        } else {
            body.push(format!("add.u32 %r_s, %r_sbase, {b};"));
            if !exact_chunks {
                body.push(format!("setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_sn;"));
            }
        }
        let r_sq = pa_reg(b, 0);
        let r_dot = pa_reg(b, 1);
        if spec.accurate {
            body.push(format!("div.rn.f32 %f_tmp, {r_sq}, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_inv, 0f3f800000, %f_tmp;"));
        } else {
            body.push(format!("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, {r_sq}, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_inv, %f_tmp;"));
        }
        body.push(format!("mul.f32 %f_sc, {r_dot}, %f_inv; mul.f32 %f_sc, %f_sc, %f_fac;"));
        if spec.has_known {
            body.push("ld.param.u64 %rd_base, [p_known]; cvta.to.global.u64 %rd_base, %rd_base;".into());
            if !table_folded {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_base, %rd_tmp;", n_src * 4));
                body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
                body.push("ld.global.f32 %f_tmp, [%rd_ptr]; add.f32 %f_sc, %f_sc, %f_tmp;".into());
            } else {
                body.push("mov.u32 %r_k, 0;".into());
                body.push(format!("L_kn_l_{b}: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_kn_e_{b};"));
                body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; ld.shared.f32 %f_kw, [%r_saddr];".into());
                body.push(format!("setp.eq.f32 %p_nz, %f_kw, 0f00000000; @%p_nz bra L_kn_sk_{b};"));
                body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; mul.wide.u32 %rd_ptr, %r_ks, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr;"));
                body.push(format!("ld.global.f32 %f_tmp, [%rd_ptr]; fma.rn.f32 %f_sc, %f_kw, %f_tmp, %f_sc; L_kn_sk_{b}: add.u32 %r_k, %r_k, 1; bra L_kn_l_{b}; L_kn_e_{b}:"));
            }
        }
        if spec.has_valid {
            body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_sc, %f_sc, 0fff800000, %p_vld;".into());
        }
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; st.shared.f32 [%r_saddr], %f_sc;".into());
        if opts.backward {
            let r_dv = pa_reg(b, idx_dv.unwrap());
            let r_dsh = idx_dsh.map_or_else(|| r_dv.clone(), |i| pa_reg(b, i));
            body.push("add.u32 %r_saddr, %r_inv_base, %r_off; st.shared.f32 [%r_saddr], %f_inv;".into());
            body.push(format!("add.u32 %r_saddr, %r_dot_base, %r_off; st.shared.f32 [%r_saddr], {r_dot};"));
            body.push(format!("add.u32 %r_saddr, %r_dv_base, %r_off; st.shared.f32 [%r_saddr], {r_dv};"));
            body.push(format!("add.u32 %r_saddr, %r_dsh_base, %r_off; st.shared.f32 [%r_saddr], {r_dsh};"));
            if let Some(idsd) = idx_dsd {
                let r_dsd = pa_reg(b, idsd);
                body.push(format!("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], {r_dsd};"));
            }
        }
    }
    body.push("L_ms_sn:".into());
    if multi_chunks {
        if plan.warps_per_block > 1 {
            body.push("bar.sync 0;".into());
        }
        body.push(format!("add.u32 %r_sbase, %r_sbase, {pass1_batch}; bra L_ms_p1;"));
    }

    // Thread 0 computes softmax / anchored `n_valid * softmax` shares into `%r_sh_base[0..N]`
    // (and backward softmax VJP + d_known + d_starts_row + alpha/beta into SMEM).
    body.push("L_ms_sh: bar.sync 0; setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_p2;".into());
    body.push("mov.f32 %f_max, 0fff800000; mov.u32 %r_s, 0;".into());
    body.push(format!("L_shm: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shme;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    body.push("max.f32 %f_max, %f_max, %f_sc; add.u32 %r_s, %r_s, 1; bra L_shm; L_shme:".into());
    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    body.push("mov.f32 %f_sum, 0f00000000; mov.f32 %f_vcnt, 0f00000000; mov.u32 %r_s, 0;".into());
    body.push(format!("L_she: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shee;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    body.push(format!("sub.f32 %f_sc, %f_sc, %f_max; mul.f32 %f_sc, %f_sc, 0f3fb8aa3b; {ex2} %f_sc, %f_sc;"));
    body.push("add.u32 %r_saddr, %r_sh_base, %r_off; st.shared.f32 [%r_saddr], %f_sc; add.f32 %f_sum, %f_sum, %f_sc;".into());
    if is_anchored {
        if spec.has_valid {
            body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_tmp, 0f3f800000, 0f00000000, %p_vld; add.f32 %f_vcnt, %f_vcnt, %f_tmp;".into());
        } else {
            body.push("add.f32 %f_vcnt, %f_vcnt, 0f3f800000;".into());
        }
    }
    body.push("add.u32 %r_s, %r_s, 1; bra L_she; L_shee:".into());
    if is_anchored {
        // Dew `mixed_sources.py:992`: preserve exact unit shares at equal scores (`total == count`)
        // so fast reciprocal rounding cannot create non-zero departure.
        body.push("setp.eq.f32 %p_vld, %f_sum, %f_vcnt;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_scale, %f_vcnt, %f_sum;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_sum; mul.f32 %f_scale, %f_vcnt, %f_tmp;".into());
        }
        body.push("selp.f32 %f_scale, 0f3f800000, %f_scale, %p_vld;".into());
    } else if spec.accurate {
        body.push("div.rn.f32 %f_scale, 0f3f800000, %f_sum;".into());
    } else {
        body.push("rcp.approx.ftz.f32 %f_scale, %f_sum;".into());
    }
    body.push("mov.u32 %r_s, 0;".into());
    body.push(format!("L_shn: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shne;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    body.push("mul.f32 %f_sc, %f_sc, %f_scale;".into());
    body.push("st.shared.f32 [%r_saddr], %f_sc; add.u32 %r_s, %r_s, 1; bra L_shn; L_shne:".into());

    if opts.backward {
        // bar = sum_s share_s * dsh_s (/ vcnt if anchored)
        body.push("mov.f32 %f_bar, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push(format!("L_bbar: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_bbare;"));
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsh, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_bar, %f_sc, %f_dsh, %f_bar; add.u32 %r_s, %r_s, 1; bra L_bbar; L_bbare:".into());
        if is_anchored {
            if spec.accurate {
                body.push("div.rn.f32 %f_bar, %f_bar, %f_vcnt;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_tmp, %f_vcnt; mul.f32 %f_bar, %f_bar, %f_tmp;".into());
            }
        }
        // Per-source d_score, d_known, d_starts_row, alpha, beta (staged in dead SMEM slots so
        // Pass 2 writes `p_dstarts` / `p_dknown` coalesced across threads after `L_ms_p2`).
        body.push("mov.u32 %r_s, 0;".into());
        body.push(format!("L_bprep: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_p2;"));
        body.push("shl.b32 %r_off, %r_s, 2;".into());
        body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsh, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dv_base, %r_off; ld.shared.f32 %f_dv, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_inv_base, %r_off; ld.shared.f32 %f_inv, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dot_base, %r_off; ld.shared.f32 %f_dot, [%r_saddr];".into());
        // d_score_s = share_s * (dsh_s - bar)
        body.push("sub.f32 %f_tmp, %f_dsh, %f_bar; mul.f32 %f_dsc, %f_sc, %f_tmp;".into());
        if spec.has_known {
            // Reuse retired `dsh` slot in SMEM (`%r_dsh_base`) for coalesced `p_dknown` write and
            // `d_weights += d_score @ known.T` without clobbering live `shares` in slot 0.
            body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; st.shared.f32 [%r_saddr], %f_dsc;".into());
        }
        // d_starts_row[r, s] staged into dead `dv` slot in SMEM after `%f_dv` was read above.
        if is_anchored {
            body.push("sub.f32 %f_tmp, %f_sc, 0f3f800000; mul.f32 %f_tmp, %f_tmp, %f_dv;".into());
        } else {
            body.push("neg.f32 %f_tmp, %f_dv;".into());
        }
        if opts.emit_stream {
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_dsd, [%r_saddr]; add.f32 %f_tmp, %f_tmp, %f_dsd;".into());
        }
        body.push("add.u32 %r_saddr, %r_dv_base, %r_off; st.shared.f32 [%r_saddr], %f_tmp;".into());
        // alpha_s = d_score_s * fac * inv_s; beta_s = -(alpha_s * dot_s * inv_s^2) / cols
        body.push("mul.f32 %f_al, %f_dsc, %f_fac; mul.f32 %f_al, %f_al, %f_inv;".into());
        body.push("add.u32 %r_saddr, %r_al_base, %r_off; st.shared.f32 [%r_saddr], %f_al;".into());
        body.push("mul.f32 %f_bt, %f_al, %f_dot; mul.f32 %f_bt, %f_bt, %f_inv; mul.f32 %f_bt, %f_bt, %f_inv;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_bt, %f_bt, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; mul.f32 %f_bt, %f_bt, %f_tmp;".into());
        }
        body.push("neg.f32 %f_bt, %f_bt;".into());
        body.push("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], %f_bt;".into());
        body.push("add.u32 %r_s, %r_s, 1; bra L_bprep;".into());
    }

    // Pass 2: forward combination OR backward per-column cotangents (+ sparse table partials & d_weights).
    body.push("L_ms_p2: bar.sync 0;".into());
    if opts.backward {
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_dstarts]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dst_row, %rd_base, %rd_tmp;", n_src * 4));
        if spec.has_known {
            body.push("ld.param.u64 %rd_base, [p_dknown]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dkn_row, %rd_base, %rd_tmp;".into());
        }
        body.push("mov.u32 %r_s, %r_tid;".into());
        body.push(format!("L_bst: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_bste;"));
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_dv_base, %r_off; ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_dst_row, %rd_ptr; st.global.f32 [%rd_ptr], %f_tmp;".into());
        if spec.has_known {
            body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsc, [%r_saddr];".into());
            body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_dkn_row, %rd_ptr; st.global.f32 [%rd_ptr], %f_dsc;".into());
        }
        body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_bst; L_bste:"));
        if explicit_n > 0 {
            body.push("ld.param.u64 %rd_base, [p_dsources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dsrc_row, %rd_base, %rd_src_off;".into());
        }
        if !table_folded {
            body.push("ld.param.u64 %rd_base, [p_dquery]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dq_row, %rd_base, %rd_row_f_off;".into());
            if is_anchored {
                body.push(format!("ld.param.u64 %rd_base, [p_dbias]; cvta.to.global.u64 %rd_base, %rd_base; mul.lo.u64 %rd_tmp, %rd_row_f_off, {n_src}; add.u64 %rd_dbias_row, %rd_base, %rd_tmp;"));
            }
        }
        if has_state {
            body.push("ld.param.u64 %rd_base, [p_dstate]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dstate_row, %rd_base, %rd_row_off;".into());
        }
        if opts.last_partial {
            body.push("ld.param.u64 %rd_base, [p_danchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_danch_row, %rd_base, %rd_row_off;".into());
        }
    }
    if opts.want_dweights {
        let k_tile = layout.dw_k_tile;
        body.push(format!("mul.lo.u32 %r_dw_tbase, %r_tid, {}; add.u32 %r_dw_tbase, %r_dw_base, %r_dw_tbase;", k_tile * 4));
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_dwz0: setp.ge.u32 %p_jd, %r_k, {k_tile}; @%p_jd bra L_dwz0e;"));
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_dw_tbase, %r_off; st.shared.f32 [%r_saddr], 0f00000000;".into());
        body.push("add.u32 %r_k, %r_k, 1; bra L_dwz0; L_dwz0e:".into());
    }
    // Pass 2: shared 4-lane forward combination OR backward per-column cotangents (+ sparse table
    // partials & `d_weights`), run with coalesced vector I/O when `%p_vec` holds and `%p_l0..3`-guarded
    // scalar I/O otherwise so every output and `d_weights` reduction is bit-exact across alignment.
    let emit_dw_accum_4 = |body: &mut Vec<String>,
                           tag: &str,
                           tbl_base: &str,
                           k0_reg: Option<&str>,
                           len_expr: &str,
                           vals: &[&str; 4],
                           by_source: bool,
                           vec_mode: bool| {
        let idx_reg = if k0_reg.is_some() { "%r_j" } else { "%r_k" };
        body.push(format!("mov.u32 {idx_reg}, 0;"));
        body.push(format!("L_{tag}_dw4: setp.ge.u32 %p_jd, {idx_reg}, {len_expr}; @%p_jd bra L_{tag}_dw4e;"));
        if let Some(k0) = k0_reg {
            body.push(format!("add.u32 %r_k, {k0}, %r_j;"));
        }
        if by_source {
            body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; cvt.u64.u32 %rd_tmp, %r_ks; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;"));
        } else {
            body.push("cvt.u64.u32 %rd_tmp, %r_k; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        }
        body.push(format!("add.u64 %rd_ptr, {tbl_base}, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_dw"));
        body.push(format!("shl.b32 %r_off, {idx_reg}, 2; add.u32 %r_saddr, %r_dw_tbase, %r_off; ld.shared.f32 %f_kw, [%r_saddr];"));
        for (e, (&vr, &tr)) in vals.iter().zip(&T_VEC).enumerate() {
            let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
            body.push(format!("{pfx}fma.rn.f32 %f_kw, {vr}, {tr}, %f_kw;"));
        }
        body.push("st.shared.f32 [%r_saddr], %f_kw;".into());
        body.push(format!("add.u32 {idx_reg}, {idx_reg}, 1; bra L_{tag}_dw4; L_{tag}_dw4e:"));
    };
    let emit_sparse_accum_4 = |body: &mut Vec<String>,
                               tag: &str,
                               cta_base: &str,
                               tbl_base: &str,
                               vals: &[&str; 4],
                               by_source: bool,
                               vec_mode: bool| {
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}_sp4: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_{tag}_sp4e;"));
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; ld.shared.f32 %f_kw, [%r_saddr];".into());
        body.push(format!("setp.eq.f32 %p_nz, %f_kw, 0f00000000; @%p_nz bra L_{tag}_sp4k;"));
        if by_source {
            body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; cvt.u64.u32 %rd_tmp, %r_ks; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;"));
        } else {
            body.push("cvt.u64.u32 %rd_tmp, %r_k; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        }
        body.push(format!("add.u64 %rd_ptr, {cta_base}, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_spl"));
        for (&tr, &vr) in T_VEC.iter().zip(vals) {
            body.push(format!("fma.rn.f32 {tr}, %f_kw, {vr}, {tr};"));
        }
        emit_store_4_mode(body, "%rd_ptr", &T_VEC, ReductionIoDType::F32, vec_mode, &format!("{tag}_sps"));
        body.push(format!("L_{tag}_sp4k: add.u32 %r_k, %r_k, 1; bra L_{tag}_sp4; L_{tag}_sp4e:"));
        if opts.want_dweights {
            let k_tile = layout.dw_k_tile.to_string();
            emit_dw_accum_4(body, tag, tbl_base, None, &k_tile, vals, by_source, vec_mode);
        }
    };

    body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
    body.push("@!%p_vec bra L_ms_c2s;".into());
    for vec_mode in [true, false] {
        let m = if vec_mode { "v" } else { "s" };
        body.push(format!("L_ms_c2{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_ms_c2e;"));
        if !vec_mode {
            emit_lane_preds(&mut body);
        }
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
        body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
        if !opts.backward {
            for &ar in &A0_VEC {
                body.push(format!("mov.f32 {ar}, 0f00000000;"));
            }
            if opts.emit_stream {
                for &ar in &A1_VEC {
                    body.push(format!("mov.f32 {ar}, 0f00000000;"));
                }
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_ms_s2{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_s2{m}e;"));
            body.push("shl.b32 %r_off, %r_s, 2;".into());
            body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            emit_load_source_4(&mut body, &format!("p2_{m}"), vec_mode);
            if is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &format!("f2_{m}"), vec_mode);
                for e in 0..4usize {
                    body.push(format!(
                        "add.f32 %f_tmp, %f_om, {}; mul.f32 %f_tmp, %f_sc, %f_tmp; sub.f32 %f_tmp, %f_tmp, %f_om; fma.rn.f32 {}, %f_tmp, {}, {};",
                        BS_VEC[e], A0_VEC[e], V_VEC[e], A0_VEC[e]
                    ));
                }
            } else {
                body.push("sub.f32 %f_sc, %f_sc, %f_om;".into());
                for (&ar, &vr) in A0_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {ar}, %f_sc, {vr}, {ar};"));
                }
            }
            if opts.emit_stream {
                for (&ar, &vr) in A1_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {ar}, %f_om, {vr}, {ar};"));
                }
            }
            body.push(format!("add.u32 %r_s, %r_s, 1; bra L_ms_s2{m}; L_ms_s2{m}e:"));
            if spec.shifted {
                body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
                emit_load_4_mode(&mut body, &T_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("f2st_{m}"));
                for (&ar, &tr) in A0_VEC.iter().zip(&T_VEC) {
                    body.push(format!("add.f32 {ar}, {ar}, {tr};"));
                }
                body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
            } else {
                body.push("add.u64 %rd_ptr, %rd_out_row, %rd_fcoff;".into());
            }
            emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, out_dt, vec_mode, &format!("f2out_{m}"));
            if opts.emit_stream {
                let strout_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
                body.push(format!("add.u64 %rd_ptr, %rd_strout_row, {strout_off};"));
                emit_store_4_mode(&mut body, "%rd_ptr", &A1_VEC, out_dt, vec_mode, &format!("f2str_{m}"));
            }
        } else {
            let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
            body.push(format!("add.u64 %rd_ptr, %rd_dout_row, {do_off};"));
            emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("b2do_{m}"));
            emit_load_q_4(&mut body, &format!("b2_{m}"), vec_mode);
            if opts.emit_stream {
                body.push(format!("add.u64 %rd_ptr, %rd_dstr_row, {do_off};"));
                emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", out_dt, vec_mode, &format!("b2ds_{m}"));
            }
            for &dr in &DQ_VEC {
                body.push(format!("mov.f32 {dr}, 0f00000000;"));
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_ms_b2{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_b2{m}e;"));
            body.push("shl.b32 %r_off, %r_s, 2;".into());
            body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_al, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_bt, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            emit_load_source_4(&mut body, &format!("b2_{m}"), vec_mode);
            if is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &format!("b2_{m}"), vec_mode);
                for e in 0..4usize {
                    let bsr = BS_VEC[e];
                    body.push(format!("add.f32 %f_tmp, %f_om, {bsr}; mul.f32 %f_tmp, %f_sc, %f_tmp; sub.f32 %f_tmp, %f_tmp, %f_om; mul.f32 {bsr}, {}, %f_tmp;", A0_VEC[e]));
                }
            } else {
                body.push("sub.f32 %f_tmp, %f_sc, %f_om;".into());
                for (&bsr, &dor) in BS_VEC.iter().zip(&A0_VEC) {
                    body.push(format!("mul.f32 {bsr}, {dor}, %f_tmp;"));
                }
            }
            for e in 0..4usize {
                let bsr = BS_VEC[e];
                body.push(format!("fma.rn.f32 {bsr}, %f_al, {}, {bsr}; fma.rn.f32 {bsr}, %f_bt, {}, {bsr};", Q_VEC[e], V_VEC[e]));
                if opts.emit_stream {
                    body.push(format!("fma.rn.f32 {bsr}, {}, %f_om, {bsr};", A1_VEC[e]));
                }
                body.push(format!("fma.rn.f32 {}, %f_al, {}, {};", DQ_VEC[e], V_VEC[e], DQ_VEC[e]));
            }
            let emit_store_dv_part_4 = |body: &mut Vec<String>| {
                if spec.shifted {
                    for e in 0..4usize {
                        body.push(format!("add.f32 {}, {}, {};", T_VEC[e], A0_VEC[e], BS_VEC[e]));
                    }
                    body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                    emit_store_4_mode(body, "%rd_ptr", &T_VEC, spec.io_dtype, vec_mode, &format!("b2pst_{m}"));
                } else {
                    body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                    emit_store_4_mode(body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2pst_{m}"));
                }
                for (&tr, &bsr) in T_VEC.iter().zip(&BS_VEC) {
                    body.push(format!("neg.f32 {tr}, {bsr};"));
                }
                body.push("add.u64 %rd_ptr, %rd_danch_row, %rd_coff;".into());
                emit_store_4_mode(body, "%rd_ptr", &T_VEC, spec.io_dtype, vec_mode, &format!("b2pan_{m}"));
            };
            if !opts.last_partial {
                body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
                body.push("add.u64 %rd_ptr, %rd_dsrc_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2src_{m}"));
            } else if explicit_n == 0 {
                emit_store_dv_part_4(&mut body);
            } else {
                body.push(format!("setp.eq.u32 %p_last, %r_s, {}; @%p_last bra L_b2{m}_st_part;", n_src - 1));
                body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
                body.push("add.u64 %rd_ptr, %rd_dsrc_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2src_{m}"));
                body.push(format!("bra L_b2{m}_st_done; L_b2{m}_st_part:"));
                emit_store_dv_part_4(&mut body);
                body.push(format!("L_b2{m}_st_done:"));
            }
            if is_anchored {
                // `BS_VEC` (`dv`) is dead after storing; reuse it for `d_bias_row = d_out * share_s * v_s`.
                for e in 0..4usize {
                    body.push(format!("mul.f32 {}, {}, %f_sc; mul.f32 {}, {}, {};", BS_VEC[e], A0_VEC[e], BS_VEC[e], BS_VEC[e], V_VEC[e]));
                }
                if !table_folded {
                    body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
                    body.push("add.u64 %rd_ptr, %rd_dbias_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
                    emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, ReductionIoDType::F32, vec_mode, &format!("b2db_{m}"));
                } else {
                    emit_sparse_accum_4(&mut body, &format!("db_{m}"), "%rd_db_cta", "%rd_bias", &BS_VEC, true, vec_mode);
                }
            }
            body.push(format!("add.u32 %r_s, %r_s, 1; bra L_ms_b2{m}; L_ms_b2{m}e:"));
            if spec.shifted && !opts.last_partial {
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, spec.io_dtype, vec_mode, &format!("b2dst_{m}"));
            }
            if !table_folded {
                body.push("add.u64 %rd_ptr, %rd_dq_row, %rd_fcoff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &DQ_VEC, ReductionIoDType::F32, vec_mode, &format!("b2dq_{m}"));
            } else {
                emit_sparse_accum_4(&mut body, &format!("dq_{m}"), "%rd_dq_cta", "%rd_q", &DQ_VEC, false, vec_mode);
            }
        }
        body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_ms_c2{m};"));
    }
    body.push("L_ms_c2e:".into());

    if opts.want_dweights {
        let k_tile = layout.dw_k_tile;
        // Reduce `smem_dw[0..stride, k]` across threads for tile `[0, k_tile)`, add `d_score @ known.T`, store.
        let emit_reduce_dw_tile = |body: &mut Vec<String>, tag: &str, k0_reg: &str, len_reg: &str| {
            body.push("bar.sync 0;".into());
            body.push("mov.u32 %r_j, %r_tid;".into());
            body.push(format!("L_{tag}_rk: setp.ge.u32 %p_jd, %r_j, {len_reg}; @%p_jd bra L_{tag}_rke;"));
            body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_t, 0;".into());
            body.push(format!("L_{tag}_rt: setp.ge.u32 %p_done, %r_t, {stride}; @%p_done bra L_{tag}_rte;"));
            body.push(format!("mad.lo.u32 %r_off, %r_t, {k_tile}, %r_j; shl.b32 %r_off, %r_off, 2;"));
            body.push("add.u32 %r_saddr, %r_dw_base, %r_off; ld.shared.f32 %f_tmp, [%r_saddr]; add.f32 %f_sum, %f_sum, %f_tmp;".into());
            body.push(format!("add.u32 %r_t, %r_t, 1; bra L_{tag}_rt; L_{tag}_rte:"));
            body.push(format!("add.u32 %r_k, {k0_reg}, %r_j;"));
            if spec.has_known {
                body.push("ld.param.u64 %rd_base, [p_known]; cvta.to.global.u64 %rd_base, %rd_base;".into());
                body.push("mov.u32 %r_s, 0;".into());
                body.push(format!("L_{tag}_rkn: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_{tag}_rkne;"));
                body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsc, [%r_saddr];".into());
                body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; mul.wide.u32 %rd_ptr, %r_ks, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr;"));
                body.push("ld.global.f32 %f_tmp, [%rd_ptr]; fma.rn.f32 %f_sum, %f_dsc, %f_tmp, %f_sum;".into());
                body.push(format!("add.u32 %r_s, %r_s, 1; bra L_{tag}_rkn; L_{tag}_rkne:"));
            }
            body.push(format!("ld.param.u64 %rd_base, [p_dweights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_base, %rd_base, %rd_tmp;", r * 4));
            body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; st.global.f32 [%rd_ptr], %f_sum;".into());
            body.push(format!("add.u32 %r_j, %r_j, {stride}; bra L_{tag}_rk; L_{tag}_rke:"));
        };
        body.push(format!("mov.u32 %r_k0, 0; mov.u32 %r_klen, {k_tile};"));
        emit_reduce_dw_tile(&mut body, "dw0", "%r_k0", "%r_klen");
        if k_tile < r {
            body.push(format!("mov.u32 %r_k0, {k_tile};"));
            body.push(format!("L_dwt_loop: setp.ge.u32 %p_oob, %r_k0, {r}; @%p_oob bra L_dwt_end;"));
            body.push(format!("sub.u32 %r_klen, {r}, %r_k0; min.u32 %r_klen, %r_klen, {k_tile};"));
            body.push("bar.sync 0; mov.u32 %r_j, 0;".into());
            body.push("L_dwzt: setp.ge.u32 %p_jd, %r_j, %r_klen; @%p_jd bra L_dwzte;".into());
            body.push("shl.b32 %r_off, %r_j, 2; add.u32 %r_saddr, %r_dw_tbase, %r_off; st.shared.f32 [%r_saddr], 0f00000000;".into());
            body.push("add.u32 %r_j, %r_j, 1; bra L_dwzt; L_dwzte:".into());
            body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
            body.push("@!%p_vec bra L_dwt_cs;".into());
            for vec_mode in [true, false] {
                let m = if vec_mode { "v" } else { "s" };
                body.push(format!("L_dwt_c{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_dwt_ce;"));
                if !vec_mode {
                    emit_lane_preds(&mut body);
                }
                body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
                body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
                if is_anchored {
                    let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
                    body.push(format!("add.u64 %rd_ptr, %rd_dout_row, {do_off};"));
                    emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("dwt_do_{m}"));
                }
                for &dr in &DQ_VEC {
                    body.push(format!("mov.f32 {dr}, 0f00000000;"));
                }
                body.push("mov.u32 %r_s, 0;".into());
                body.push(format!("L_dwt_s{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_dwt_s{m}e;"));
                body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_al, [%r_saddr];".into());
                emit_load_source_4(&mut body, &format!("dwt_{m}"), vec_mode);
                for (&dr, &vr) in DQ_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {dr}, %f_al, {vr}, {dr};"));
                }
                if is_anchored {
                    body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
                    for e in 0..4usize {
                        body.push(format!("mul.f32 {}, {}, %f_sc; mul.f32 {}, {}, {};", BS_VEC[e], A0_VEC[e], BS_VEC[e], BS_VEC[e], V_VEC[e]));
                    }
                    emit_dw_accum_4(&mut body, &format!("dwt_b_{m}"), "%rd_bias", Some("%r_k0"), "%r_klen", &BS_VEC, true, vec_mode);
                }
                body.push(format!("add.u32 %r_s, %r_s, 1; bra L_dwt_s{m}; L_dwt_s{m}e:"));
                emit_dw_accum_4(&mut body, &format!("dwt_q_{m}"), "%rd_q", Some("%r_k0"), "%r_klen", &DQ_VEC, false, vec_mode);
                body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_dwt_c{m};"));
            }
            body.push("L_dwt_ce:".into());
            emit_reduce_dw_tile(&mut body, "dwt", "%r_k0", "%r_klen");
            body.push(format!("add.u32 %r_k0, %r_k0, {k_tile}; bra L_dwt_loop; L_dwt_end:"));
        }
    }

    if persistent {
        body.push("bar.sync 0;".into());
        body.push("add.u64 %rd_row64, %rd_row64, %rd_nctas64; bra L_row_loop;".into());
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_eps", "%f_cols", "%f_fac", "%f_bs", "%f_dot", "%f_dv", "%f_dsh", "%f_dsd",
                "%f_inv", "%f_sc", "%f_scale", "%f_tmp", "%f_max", "%f_sum", "%f_vcnt", "%f_om",
                "%f_bar", "%f_dsc", "%f_al", "%f_bt", "%f_kw", "%f_shfl", "%f_wacc",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &V_VEC),
        PtxRegDecl::named(PtxType::F32, &Q_VEC),
        PtxRegDecl::named(PtxType::F32, &T_VEC),
        PtxRegDecl::named(PtxType::F32, &A0_VEC),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_wrows", "%r_per", "%r_wrow", "%r_cta", "%r_nctas",
                "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base",
                "%r_sc_base", "%r_sh_base", "%r_st_base", "%r_inv_base", "%r_dot_base", "%r_dsh_base",
                "%r_dv_base", "%r_al_base", "%r_bt_base", "%r_w_base",
                "%r_q_base", "%r_dw_base", "%r_dw_tbase",
                "%r_s", "%r_sbase", "%r_j", "%r_k", "%r_k0", "%r_klen", "%r_ks", "%r_t",
                "%r_off", "%r_soff", "%r_saddr", "%r_cvt", "%r_align",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_base", "%rd_q", "%rd_bias", "%rd_smem_tmp",
                "%rd_cols64", "%rd_col64", "%rd_row64", "%rd_rows64", "%rd_nctas64",
                "%rd_d_bytes", "%rd_df_bytes", "%rd_row_el", "%rd_row_off", "%rd_row_f_off",
                "%rd_src_off", "%rd_src_row", "%rd_q_row", "%rd_bias_row", "%rd_state_row",
                "%rd_anch_row", "%rd_out_row", "%rd_strout_row", "%rd_dout_row", "%rd_dstr_row",
                "%rd_dsrc_row", "%rd_dq_row", "%rd_dst_row", "%rd_dbias_row", "%rd_dkn_row",
                "%rd_dstate_row", "%rd_danch_row", "%rd_dq_cta", "%rd_db_cta",
                "%rd_qtbl_el", "%rd_qtbl_bytes", "%rd_btbl_el", "%rd_btbl_bytes", "%rd_zi",
                "%rd_s_off", "%rd_coff", "%rd_fcoff", "%rd_tmp", "%rd_ptr", "%rd_ptr2", "%rd_or_ptrs",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_cvt"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_sd", "%p_done", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_vld",
                "%p_last", "%p_jd", "%p_nz", "%p_stq", "%p_vec", "%p_l0", "%p_l1", "%p_l2", "%p_l3",
            ],
        ),
    ];
    if opts.emit_stream {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &A1_VEC));
    }
    if opts.backward || is_anchored {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &BS_VEC));
    }
    if opts.backward {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &DQ_VEC));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_pom", pass1_batch));
    }
    reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_pa", pass1_batch * m_acc));

    finalize_planned_row_kernel(
        Emitter::MixedSources,
        facts,
        planned,
        kernel_name,
        Some("smem_ms".into()),
        reg_decls,
        body,
    )
}
