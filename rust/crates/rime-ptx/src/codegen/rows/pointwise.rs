//! Stage 4 Pointwise, SwiGLU (apart & zero-copy packed), LoopRes+/mHC stream norms & mixes,
//! register/SMEM-checkpointed Sinkhorn, and LoopRes+ MixedSources depth-read PTX emitters.

use crate::codegen::cute::schedule::builder::{emit_load_global_ptr, emit_load_global_ptrs};
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_schedule::ir::{LaunchVariant, ScalarDType};
use rime_schedule::tile_graph::{
    RowInputAxis, RowOutputKind, RowPersistentReduceConfig, RowReduceMode,
    RowReduceStats, TiledProgram, build_tiled_row_persistent_reduce_program,
    build_tiled_row_program,
};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    emit_tiled_row_persistent_reduce_kernel, emit_tiled_row_program_kernel,
    emit_tiled_row_reduce_program_kernel, hook_dtype_to_scalar, io_to_hook_dtype,
    plan_tiled_row_persistent_reduce_program, plan_tiled_row_program,
    plan_tiled_row_reduce_program,
};
use crate::codegen::hooks::{
    Axis, Binary, Builder, Compare, Dtype, HookError, Index, Logic, Program, Unary, Value,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    CollapsedHookOut, CollapsedHooks, hooks_symbol_tag_with_epilogue, validate_collapsed_hooks,
};
use crate::codegen::rows::plan::{
    MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec, RowLaunchPlan,
    RowSpecError, SinkhornPlan, SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec,
    validate_mhc_collapsed_spec, validate_mhc_stream_mix_spec, validate_mixed_sources_spec,
    validate_sinkhorn_spec, validate_swiglu_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, RESULTS, ReduceOp, emit_b32_global_store_from_f32,
    emit_block_reduce_f32, emit_block_reduce_f32_batch, emit_or_aligned_ptr, emit_results_store,
    emit_round_to_io_f32, emit_row_exit, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_v2_global_load_to_f32, emit_v2_global_store_from_f32, emit_v4_global_load_to_f32,
    emit_v4_global_store_from_f32, emit_v4_smem_load_to_f32, emit_v4_smem_store_from_f32,
    emit_shifted_exp, finalize_planned_row_kernel_turning, io_to_buffer_dtype,
    plain_row_abi, plan_row_kernel, results_per_store, row_legalize_dtype,
    row_target_min_cta_per_sm,
};
use crate::codegen::rows::row_map::{
    RowMapOut, row_map_price_opts, row_map_smem_bytes, row_map_vec_width_and_regs,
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

/// Hoist the mixing matrix only if its live slots fit the register budget
/// with two independent sets of resident row workers. Parameter gradients
/// also hold a row sum per matrix/rate entry and both input vectors.
fn mhc_stream_mix_uses_tiled(
    spec: MhcStreamMixSpec, opts: MhcStreamMixOptions, facts: NvidiaTargetFacts,
) -> bool {
    let streams = u64::from(spec.streams);
    let entries = streams * (streams + 1);
    let budget = facts.thread_registers.div_ceil(2)
        .saturating_sub(crate::codegen::rows::plan::ROW_CONTROL_REGISTERS);
    let accumulators = if opts.emit_param_grads { entries.saturating_add(2 * streams) } else { 0 };
    streams > 0 && entries.saturating_add(accumulators) <= u64::from(budget)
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
    let use_tiled = mhc_stream_mix_uses_tiled(spec, opts, facts);
    let mix_stride = mhc_mix_smem_stride(s_cnt, opts);
    let mix_elems = s_cnt
        .checked_mul(mix_stride)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    let stage_smem_bytes = if use_tiled {
        0
    } else {
        mix_elems
            .checked_add(s_cnt)
            .and_then(|f| f.checked_mul(4))
            .and_then(|b| crate::codegen::ir::checked_align_up(b, 128))
            .ok_or(RowSpecError::SmemBudgetInsufficient)?
    };
    let tiled_program_info = if use_tiled {
        let (prog, outs) = mhc_stream_mix_hooks_program(spec, opts)
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        let price = row_map_price_opts(&prog, &outs);
        let rowsums: usize = outs.iter().filter_map(|o| o.row_sum_count().map(|(c, _)| usize::from(c))).sum();
        Some((price, rowsums))
    } else {
        None
    };
    let try_tpb = |tpb: u32| -> Result<MhcStreamMixLaunch, RowSpecError> {
        let mut plan = validate_mhc_stream_mix_spec(
            MhcStreamMixSpec { threads_per_block: tpb, ..spec },
            facts,
        )?;
        if stage_smem_bytes > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        plan.stage_smem_bytes = stage_smem_bytes;
        if let Some((price, total_rowsums)) = tiled_program_info {
            let total_smem =
                row_map_smem_bytes(total_rowsums, plan.warps_per_block, facts.max_smem_bytes)?;
            let (_, est_regs) = row_map_vec_width_and_regs(price, plan.threads_per_block, facts);
            let live_regs = est_regs.max(mhc_stream_mix_target_regs(spec, opts, facts));
            plan.total_smem_bytes = total_smem;
            plan.min_cta_per_sm =
                row_target_min_cta_per_sm(plan.threads_per_block, total_smem, live_regs, 1, facts);
            return Ok(MhcStreamMixLaunch {
                plan,
                mix_stride,
                red_off: 0,
                tile_off: 0,
                k_tile: 0,
                k_stride: 0,
                live_regs,
            });
        }
        let live_regs = if opts.emit_param_grads { 72 } else { 40 };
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
        plan.min_cta_per_sm = plan.min_cta_per_sm.min(max_resident);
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

fn stream_weights(b: &mut Builder, count: u16) -> Result<Vec<Value>, HookError> {
    if count == 1 {
        // A singleton stream still has a [rows, 1] table.
        let index = Index { group: false, row: Axis::Member { span: 1, at: 0, count }, col: Axis::Broadcast };
        return Ok(vec![b.side(Dtype::F32, index)?]);
    }
    let side = b.declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slots(count) })?;
    (0..count).map(|entry| b.entry(side, entry)).collect()
}

fn mhc_collapsed_kernel_name(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    stride: u32,
) -> String {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let out_dtype = opts.out_dtype(spec);
    let weight_dtype = opts.weight_dtype(spec);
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
        spec.streams,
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
    crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_mhc_collapsed_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    )
}

fn build_mhc_collapsed_fwd_tiled_program(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    crate::codegen::cute::schedule::rows::check_row_facts(spec.target_sm, facts)?;
    let plan = validate_mhc_collapsed_spec(spec, facts)?;
    let s_cnt = spec.streams;
    validate_collapsed_hooks(hooks, s_cnt, false, facts)?;
    let s_u16 = u16::try_from(s_cnt).map_err(|_| RowSpecError::InvalidStreamCount)?;
    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let out_dt = io_to_hook_dtype(opts.out_dtype(spec));
    let w_dt = io_to_hook_dtype(opts.weight_dtype(spec));

    // Build pre_prog (0 lanes): collapses S raw or formed streams using per-row `pre[R, S]`
    // (hoisted in registers via `held_over`, zero `p_pre` SMEM) and writes `read[R, C]` as aux 1.
    let mut pre_b = Builder::new(0);
    let mut post_b = Builder::new(4);
    let mut inputs: Vec<(rime_schedule::ir::ScalarDType, RowInputAxis)> = Vec::new();
    let mut pre_side_indices = Vec::new();
    let mut post_side_indices = Vec::new();

    let (stream_vals, pre_vals): (Vec<Value>, Vec<Value>) = if let Some(fp) = hooks.formed {
        let pres = stream_weights(&mut pre_b, s_u16).map_err(|_| RowSpecError::InvalidChainConfig)?;
        inputs.push((rime_schedule::ir::ScalarDType::F32, RowInputAxis::Elem2D));
        pre_side_indices.push(0);
        if spec.has_weight {
            inputs.push((hook_dtype_to_scalar(w_dt), RowInputAxis::Col1D));
            post_side_indices.push(1);
        }
        let mut fp_sides: Vec<(u8, Option<u16>)> = Vec::with_capacity(fp.sides().len());
        for side in fp.sides() {
            let sid = pre_b
                .declare(side.dtype, side.index)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
            fp_sides.push((sid, None));
            pre_side_indices.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
        let raw_outs = pre_b
            .inline_program(fp, &[], &fp_sides)
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        let mut rounded = Vec::with_capacity(raw_outs.len());
        for (v, out_spec) in raw_outs.into_iter().zip(fp.outputs()) {
            let rv = if out_spec.dtype == Dtype::F32 {
                v
            } else {
                pre_b
                    .round(out_spec.dtype, v)
                    .map_err(|_| RowSpecError::InvalidChainConfig)?
            };
            rounded.push(rv);
        }
        (rounded, pres)
    } else {
        let st_idx = if s_u16 > 1 {
            Index { group: false, row: Axis::EACH, col: Axis::Parts(s_u16) }
        } else {
            Index::ELEMENT
        };
        let s_st = pre_b
            .declare(io_dt, st_idx)
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        let pres = stream_weights(&mut pre_b, s_u16).map_err(|_| RowSpecError::InvalidChainConfig)?;
        inputs.push((hook_dtype_to_scalar(io_dt), crate::codegen::cute::schedule::rows::hook_side_input_axis(st_idx)));
        inputs.push((rime_schedule::ir::ScalarDType::F32, RowInputAxis::Elem2D));
        pre_side_indices.extend([0, 1]);
        if spec.has_weight {
            post_side_indices.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(w_dt), RowInputAxis::Col1D));
        }
        let sts: Vec<Value> = if s_u16 > 1 {
            (0..s_u16)
                .map(|i| pre_b.entry(s_st, i))
                .collect::<Result<_, _>>()
                .map_err(|_| RowSpecError::InvalidChainConfig)?
        } else {
            vec![pre_b.read(s_st).map_err(|_| RowSpecError::InvalidChainConfig)?]
        };
        (sts, pres)
    };
    let mut read_acc = pre_b
        .binary(Binary::Mul, pre_vals[0], stream_vals[0])
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    for i in 1..stream_vals.len() {
        let prod = pre_b
            .binary(Binary::Mul, pre_vals[i], stream_vals[i])
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        read_acc = pre_b
            .binary(Binary::Add, read_acc, prod)
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
    }
    let read_val = if io_dt == Dtype::F32 {
        read_acc
    } else {
        pre_b
            .round(io_dt, read_acc)
            .map_err(|_| RowSpecError::InvalidChainConfig)?
    };
    pre_b
        .output(read_val, Dtype::F32)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    pre_b
        .output(read_val, io_dt)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let pre_prog = pre_b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?;

    // Build post_prog (4 lanes: lane 1 = read, lane 3 = inv_std).
    let read_lane = post_b.lane(1).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let inv_lane = post_b.lane(3).map_err(|_| RowSpecError::InvalidChainConfig)?;
    let mult = if opts.inverse_rounded && out_dt != Dtype::F32 {
        post_b
            .round(out_dt, inv_lane)
            .map_err(|_| RowSpecError::InvalidChainConfig)?
    } else {
        inv_lane
    };
    let w_val = if spec.has_weight {
        let w = post_b
            .side(w_dt, Index::COL)
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        if spec.weight_offset {
            let one = post_b.constant(1.0).map_err(|_| RowSpecError::InvalidChainConfig)?;
            let wp1 = post_b
                .binary(Binary::Add, w, one)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
            Some(if w_dt == Dtype::F32 {
                wp1
            } else {
                post_b
                    .round(w_dt, wp1)
                    .map_err(|_| RowSpecError::InvalidChainConfig)?
            })
        } else {
            Some(w)
        }
    } else {
        None
    };
    let y_pre = if let Some(w) = w_val {
        if opts.weight_first && !spec.after_cast {
            let rw = post_b
                .binary(Binary::Mul, read_lane, w)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
            post_b
                .binary(Binary::Mul, rw, mult)
                .map_err(|_| RowSpecError::InvalidChainConfig)?
        } else {
            let mut xhat = post_b
                .binary(Binary::Mul, read_lane, mult)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
            if spec.after_cast && out_dt != Dtype::F32 {
                xhat = post_b
                    .round(out_dt, xhat)
                    .map_err(|_| RowSpecError::InvalidChainConfig)?;
            }
            post_b
                .binary(Binary::Mul, xhat, w)
                .map_err(|_| RowSpecError::InvalidChainConfig)?
        }
    } else {
        let mut y0 = post_b
            .binary(Binary::Mul, read_lane, mult)
            .map_err(|_| RowSpecError::InvalidChainConfig)?;
        if spec.after_cast && hooks.epilogue.is_none() && out_dt != Dtype::F32 {
            y0 = post_b
                .round(out_dt, y0)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
        }
        y0
    };
    let y_out = if let Some(ep) = hooks.epilogue {
        let mut ep_sides: Vec<(u8, Option<u16>)> = Vec::with_capacity(ep.sides().len());
        for side in ep.sides() {
            let sid = post_b
                .declare(side.dtype, side.index)
                .map_err(|_| RowSpecError::InvalidChainConfig)?;
            ep_sides.push((sid, None));
            post_side_indices.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
        post_b
            .inline_program(ep, &[y_pre], &ep_sides)
            .map_err(|_| RowSpecError::InvalidChainConfig)?[0]
    } else {
        y_pre
    };
    post_b
        .output(y_out, out_dt)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let post_prog = post_b.finish().map_err(|_| RowSpecError::InvalidChainConfig)?;

    let reduce_scratch_bytes = (plan.warps_per_block * 8).next_multiple_of(128);
    let base_vlen = 16 / spec.io_dtype.element_bytes();
    let vlen = if crate::codegen::hooks::emit::col_vector_entries(&pre_prog, base_vlen).len() > 4
        && base_vlen > 4
    {
        4
    } else {
        base_vlen
    };
    let fits_single_reg = spec.row_width_hint > 0
        && spec.row_width_hint <= plan.threads_per_block * vlen
        && spec.row_width_hint.is_multiple_of(vlen);
    let smem_cap = crate::codegen::rows::plan::cta_smem_cap(facts, plan.min_cta_per_sm)
        .unwrap_or(plan.total_smem_bytes);
    let max_stage_elems = smem_cap.saturating_sub(reduce_scratch_bytes) / 4;
    let stage_cap_elems = if fits_single_reg {
        0
    } else if spec.row_width_hint > 0 && spec.row_width_hint <= max_stage_elems {
        spec.row_width_hint
    } else {
        plan.total_smem_bytes.saturating_sub(reduce_scratch_bytes) / 4
    };
    let smem_bytes = reduce_scratch_bytes + stage_cap_elems * 4;
    let name = mhc_collapsed_kernel_name(spec, opts, hooks, plan.threads_per_block);

    crate::codegen::cute::schedule::rows::row_reduction(
        plan, (name, spec.row_width_hint, spec.accurate, spec.uses_pdl), RowReduceMode::RmsNorm { eps_bits: 0 },
        [(pre_prog.canonical(), pre_side_indices), (post_prog.canonical(), post_side_indices)],
        (inputs, vec![hook_dtype_to_scalar(out_dt), hook_dtype_to_scalar(io_dt), rime_schedule::ir::ScalarDType::F32], vec![(false, 1)]),
        (stage_cap_elems, smem_bytes, false), (true, RowReduceStats::Primary, None, false),
    )
}

fn build_mhc_collapsed_bwd_tiled_program(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    crate::codegen::cute::schedule::rows::check_row_facts(spec.target_sm, facts)?;
    let mut plan = validate_mhc_collapsed_spec(spec, facts)?;
    let s_cnt = spec.streams;
    validate_collapsed_hooks(hooks, s_cnt, true, facts)?;
    let s_u16 = u16::try_from(s_cnt).map_err(|_| RowSpecError::InvalidStreamCount)?;
    let has_bwd_hooks = hooks.formed.is_some() || hooks.cotangent.is_some();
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

    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let out_dt = io_to_hook_dtype(opts.out_dtype(spec));
    let w_dt = io_to_hook_dtype(opts.weight_dtype(spec));
    let round_if = |b: &mut Builder, dt: Dtype, v: Value| -> Result<Value, HookError> {
        if dt == Dtype::F32 { Ok(v) } else { b.round(dt, v) }
    };
    let st_idx = if s_u16 > 1 {
        Index { group: false, row: Axis::EACH, col: Axis::Parts(s_u16) }
    } else {
        Index::ELEMENT
    };

    // Declare kernel GMEM inputs in exact backward MhcCollapsedNorm ABI order:
    // - without formed: `[streams, pre, dy, msq, (w), (dread), (cot_sides...), (ep_sides...)]`
    // - with formed:    `[pre, dy, msq, (w), (dread), (formed_sides...), (cot_sides...), (ep_sides...)]`
    let mut inputs: Vec<(ScalarDType, RowInputAxis)> = Vec::new();
    let streams_arg = hooks.formed.is_none().then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(io_dt), crate::codegen::cute::schedule::rows::hook_side_input_axis(st_idx)));
        idx
    });
    let pre_arg = inputs.len();
    inputs.push((ScalarDType::F32, RowInputAxis::Elem2D));
    let dy_arg = inputs.len();
    inputs.push((hook_dtype_to_scalar(out_dt), RowInputAxis::Elem2D));
    let msq_arg = inputs.len();
    inputs.push((ScalarDType::F32, RowInputAxis::Row1D));
    let w_arg = spec.has_weight.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(w_dt), RowInputAxis::Col1D));
        idx
    });
    let dread_arg = spec.has_read_cotangent.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(io_dt), RowInputAxis::Elem2D));
        idx
    });
    let mut formed_side_args = Vec::new();
    if let Some(fp) = hooks.formed {
        for side in fp.sides() {
            formed_side_args.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
    }
    let mut cot_side_args = Vec::new();
    if let Some((cp, _)) = hooks.cotangent {
        for side in cp.sides() {
            cot_side_args.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
    }
    let mut ep_side_args = Vec::new();
    if let Some(ep) = hooks.epilogue {
        for side in ep.sides() {
            ep_side_args.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
    }

    // Declare outputs in exact backward MhcCollapsedNorm ABI order:
    // `[(dstreams if !cot), dpre, (dw if has_weight), (cot_outs...)]`.
    let parted_kind = if s_u16 > 1 { RowOutputKind::Parted { parts: s_u16 } } else { RowOutputKind::Row };
    let mut outputs: Vec<(ScalarDType, RowOutputKind)> = Vec::new();
    if hooks.cotangent.is_none() {
        outputs.push((hook_dtype_to_scalar(io_dt), parted_kind));
    }
    outputs.push((ScalarDType::F32, RowOutputKind::RowSums { count: s_u16 }));
    if spec.has_weight {
        outputs.push((ScalarDType::F32, RowOutputKind::ColPartial { period: 1 }));
    }
    if let Some((_, outs)) = hooks.cotangent {
        for &o in outs {
            let (dt, kind) = match o {
                CollapsedHookOut::Row(d) => (d, RowOutputKind::Row),
                CollapsedHookOut::Parted(d) => (d, parted_kind),
                CollapsedHookOut::RowSums(d) => (d, RowOutputKind::RowSums { count: s_u16 }),
            };
            outputs.push((hook_dtype_to_scalar(dt), kind));
        }
    }

    struct MhcColTerms {
        streams: Vec<Value>,
        pres: Vec<Value>,
        val: Value,
        dy: Value,
        xhat: Value,
        m: Value,
        msq: Value,
        inv: Value,
        mult: Value,
    }
    let build_terms = |b: &mut Builder, sides: &mut Vec<usize>| -> Result<MhcColTerms, HookError> {
        sides.push(msq_arg);
        let msq = b.side(Dtype::F32, Index::ROW)?;
        let inv = b.unary(Unary::Rsqrt, msq)?;
        let mult = if opts.inverse_rounded { round_if(b, out_dt, inv)? } else { inv };

        sides.push(pre_arg);
        let pres = stream_weights(b, s_u16)?;
        let streams: Vec<Value> = if let Some(fp) = hooks.formed {
            let mut fp_sides = Vec::with_capacity(fp.sides().len());
            for (side, &arg_idx) in fp.sides().iter().zip(&formed_side_args) {
                let sid = b.declare(side.dtype, side.index)?;
                sides.push(arg_idx);
                fp_sides.push((sid, None));
            }
            let raw = b.inline_program(fp, &[], &fp_sides)?;
            raw.into_iter()
                .zip(fp.outputs())
                .map(|(v, o)| round_if(b, o.dtype, v))
                .collect::<Result<_, _>>()?
        } else {
            sides.push(streams_arg.ok_or(HookError::NoOutput)?);
            let s_st = b.declare(io_dt, st_idx)?;
            if s_u16 > 1 {
                (0..s_u16).map(|i| b.entry(s_st, i)).collect::<Result<_, _>>()?
            } else {
                vec![b.read(s_st)?]
            }
        };
        let mut acc = b.binary(Binary::Mul, pres[0], streams[0])?;
        for i in 1..streams.len() {
            let prod = b.binary(Binary::Mul, pres[i], streams[i])?;
            acc = b.binary(Binary::Add, acc, prod)?;
        }
        let val = round_if(b, io_dt, acc)?;

        sides.push(dy_arg);
        let mut dy = b.side(out_dt, Index::ELEMENT)?;
        let w_opt = if let Some(wi) = w_arg {
            sides.push(wi);
            let mut w = b.side(w_dt, Index::COL)?;
            if spec.weight_offset {
                let one = b.constant(1.0)?;
                let wp1 = b.binary(Binary::Add, w, one)?;
                w = round_if(b, w_dt, wp1)?;
            }
            Some(w)
        } else {
            None
        };
        let mut xhat = b.binary(Binary::Mul, val, mult)?;
        if spec.after_cast {
            xhat = round_if(b, out_dt, xhat)?;
        }
        if let Some(ep) = hooks.epilogue {
            let ypre = if let Some(w) = w_opt {
                if opts.weight_first && !spec.after_cast {
                    let rw = b.binary(Binary::Mul, val, w)?;
                    b.binary(Binary::Mul, rw, mult)?
                } else {
                    b.binary(Binary::Mul, xhat, w)?
                }
            } else {
                b.binary(Binary::Mul, val, mult)?
            };
            let mut ep_sides = Vec::with_capacity(ep.sides().len());
            for (side, &arg_idx) in ep.sides().iter().zip(&ep_side_args) {
                let sid = b.declare(side.dtype, side.index)?;
                sides.push(arg_idx);
                ep_sides.push((sid, None));
            }
            let slope = b.inline_program(ep, &[ypre], &ep_sides)?[0];
            dy = b.binary(Binary::Mul, dy, slope)?;
        }
        let m = if let Some(w) = w_opt { b.binary(Binary::Mul, dy, w)? } else { dy };
        Ok(MhcColTerms { streams, pres, val, dy, xhat, m, msq, inv, mult })
    };

    let mut pass1_side_indices = Vec::new();
    let pass1_program = (|| -> Result<Program, HookError> {
        let mut b = Builder::new(2);
        let t = build_terms(&mut b, &mut pass1_side_indices)?;
        let r0 = if opts.inverse_rounded {
            let mv = b.binary(Binary::Mul, t.m, t.val)?;
            round_if(&mut b, out_dt, mv)?
        } else {
            let vi = b.binary(Binary::Mul, t.val, t.inv)?;
            b.binary(Binary::Mul, t.m, vi)?
        };
        b.output(r0, Dtype::F32)?;
        b.finish_projected(&mut pass1_side_indices)
    })()
    .map_err(|_| RowSpecError::InvalidChainConfig)?
    .canonical();

    let mut pass2_side_indices = Vec::new();
    let pass2_program = (|| -> Result<Program, HookError> {
        let mut b = Builder::new(4);
        let sum0 = b.lane(0)?;
        let cols = b.lane(2)?;
        let inv_cols = b.lane(3)?;
        let t = build_terms(&mut b, &mut pass2_side_indices)?;
        let neg_half = b.constant(-0.5)?;
        let s0 = if opts.inverse_rounded { round_if(&mut b, out_dt, sum0)? } else { sum0 };
        let slope = if opts.inverse_rounded {
            let q = if spec.accurate {
                b.binary(Binary::Div, t.inv, t.msq)?
            } else {
                let r = b.unary(Unary::Recip, t.msq)?;
                b.binary(Binary::Mul, t.inv, r)?
            };
            b.binary(Binary::Mul, q, neg_half)?
        } else if spec.accurate {
            b.binary(Binary::Div, neg_half, t.msq)?
        } else {
            let r = b.unary(Unary::Recip, t.msq)?;
            b.binary(Binary::Mul, r, neg_half)?
        };
        let prod = b.binary(Binary::Mul, s0, slope)?;
        let corr = if spec.accurate {
            b.binary(Binary::Div, prod, cols)?
        } else {
            b.binary(Binary::Mul, prod, inv_cols)?
        };
        let two_val = b.binary(Binary::Add, t.val, t.val)?;
        let mut dx = if opts.inverse_rounded {
            let dx0 = b.binary(Binary::Mul, t.m, t.mult)?;
            let dx0 = round_if(&mut b, out_dt, dx0)?;
            let c0 = b.binary(Binary::Mul, two_val, corr)?;
            let c0 = round_if(&mut b, out_dt, c0)?;
            b.binary(Binary::Add, dx0, c0)?
        } else {
            let dx0 = b.binary(Binary::Mul, t.m, t.mult)?;
            let c0 = b.binary(Binary::Mul, two_val, corr)?;
            b.binary(Binary::Add, dx0, c0)?
        };
        if let Some(dri) = dread_arg {
            pass2_side_indices.push(dri);
            let dr = b.side(io_dt, Index::ELEMENT)?;
            dx = b.binary(Binary::Add, dx, dr)?;
        }
        if hooks.cotangent.is_none() {
            for &ps in &t.pres {
                let ds = b.binary(Binary::Mul, ps, dx)?;
                b.output(ds, io_dt)?;
            }
        }
        for &sv in &t.streams {
            let dp = b.binary(Binary::Mul, sv, dx)?;
            b.output(dp, Dtype::F32)?;
        }
        if spec.has_weight {
            let dw = b.binary(Binary::Mul, t.dy, t.xhat)?;
            b.output(dw, Dtype::F32)?;
        }
        if let Some((cp, _)) = hooks.cotangent {
            let mut lanes = Vec::with_capacity(t.pres.len());
            for &ps in &t.pres {
                let ds = b.binary(Binary::Mul, ps, dx)?;
                lanes.push(round_if(&mut b, io_dt, ds)?);
            }
            let mut cp_sides = Vec::with_capacity(cp.sides().len());
            for (side, &arg_idx) in cp.sides().iter().zip(&cot_side_args) {
                let sid = b.declare(side.dtype, side.index)?;
                pass2_side_indices.push(arg_idx);
                cp_sides.push((sid, None));
            }
            let couts = b.inline_program(cp, &lanes, &cp_sides)?;
            for (v, o) in couts.into_iter().zip(cp.outputs()) {
                b.output(v, o.dtype)?;
            }
        }
        b.finish_projected(&mut pass2_side_indices)
    })()
    .map_err(|_| RowSpecError::InvalidChainConfig)?
    .canonical();

    let warps = plan.warps_per_block;
    let reduce_scratch_bytes = if warps > 1 { (warps * 8).next_multiple_of(128) } else { 0 };
    let smem_cap = crate::codegen::rows::plan::cta_smem_cap(facts, plan.min_cta_per_sm)
        .unwrap_or(reduce_scratch_bytes);
    let stage_smem_bytes = if spec.has_weight
        && spec.row_width_hint > 0
        && spec.row_width_hint.saturating_mul(4) <= smem_cap.saturating_sub(reduce_scratch_bytes)
    {
        spec.row_width_hint.saturating_mul(4)
    } else {
        0
    };
    let eff_reduce = super::hooked::persistent_reduce_scratch(warps, false, true, stage_smem_bytes);
    let smem_bytes = eff_reduce + stage_smem_bytes;
    let name = mhc_collapsed_kernel_name(spec, opts, hooks, plan.threads_per_block);

    build_tiled_row_persistent_reduce_program(RowPersistentReduceConfig {
        name,
        variant: LaunchVariant::Backward,
        block_threads: plan.threads_per_block,
        min_cta_per_sm: plan.min_cta_per_sm,
        row_width_hint: spec.row_width_hint,
        accurate: spec.accurate,
        uses_pdl: spec.uses_pdl,
        pass1_program,
        pass1_side_indices,
        pass2_program,
        pass2_side_indices,
        single_reg_pass2_program: String::new(),
        single_reg_pass2_side_indices: Vec::new(),
        num_row_reds: 1,
        carried_count: 0,
        inputs,
        outputs,
        stage_smem_bytes,
        smem_bytes,
        warp_per_row: false,
        single_reg_eligible: false,
        single_reg_col_align: 1,
        wpr_multi_elems: 0,
    })
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel with mixed dtypes, norm-order flags, and hooks.
pub fn plan_mhc_collapsed_norm_with_options(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    if spec.backward {
        let tiled = build_mhc_collapsed_bwd_tiled_program(spec, opts, hooks, facts)?;
        return plan_tiled_row_persistent_reduce_program(&tiled, facts);
    }
    let tiled = build_mhc_collapsed_fwd_tiled_program(spec, opts, hooks, facts)?;
    plan_tiled_row_reduce_program(&tiled, facts)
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
/// `weight_first`/`inverse_rounded`, and optional `formed`/`cotangent`/`epilogue` hooks, lowered
/// directly through `TiledProgram` (`RowReduceProgram` / `RowPersistentReduce`).
pub fn emit_mhc_collapsed_norm_ptx_with_options(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    if spec.backward {
        let tiled = build_mhc_collapsed_bwd_tiled_program(spec, opts, hooks, facts)?;
        return emit_tiled_row_persistent_reduce_kernel(&tiled, Emitter::MhcCollapsedNorm, facts);
    }
    let tiled = build_mhc_collapsed_fwd_tiled_program(spec, opts, hooks, facts)?;
    emit_tiled_row_reduce_program_kernel(&tiled, Emitter::MhcCollapsedNorm, facts)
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
    let extent = formal_abi.arg_specs.len() + formal_abi.ret_specs.len();
    let planned = plan_row_kernel(
        spec.target_sm, legalize_dtype, plan.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )?;
    Ok((launch, planned))
}

/// Builds the canonical `hooks::Program` and output descriptors for `MhcStreamMix` (`S >= 2`,
/// forward/backward, `MhcResidualMix`/`MemoryBlend`, `transpose_mix`, `emit_squares`, and
/// `emit_param_grads`). Per-row `mix` (`Axis::Slots(S*S)`) and `rate` (`Axis::Slots(S)`) are
/// hoisted once per row into registers by `cute/schedule/rows.rs` (`held_over`) with zero SMEM.
fn mhc_stream_mix_hooks_program(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
) -> Result<(Program, Vec<RowMapOut>), HookError> {
    let s = u16::try_from(spec.streams).map_err(|_| HookError::TooLarge)?;
    let ss = s.checked_mul(s).ok_or(HookError::TooLarge)?;
    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let br_dt = io_to_hook_dtype(spec.branch_dtype);
    let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
    let mut b = Builder::new(0);
    let parted_idx = if s > 1 {
        Index { group: false, row: Axis::EACH, col: Axis::Parts(s) }
    } else {
        Index::ELEMENT
    };
    let read_part = |b: &mut Builder, side: u8, i: u16| -> Result<Value, HookError> {
        if s > 1 { b.entry(side, i) } else { b.read(side) }
    };
    let s_in = b.declare(io_dt, parted_idx)?;
    let s_mix = b.declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slots(ss) })?;
    let s_rate = b.declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slots(s) })?;
    let rates: Vec<Value> = (0..s).map(|i| b.entry(s_rate, i)).collect::<Result<_, _>>()?;
    let omrs: Vec<Value> = if is_blend {
        let one = b.constant(1.0)?;
        rates.iter().map(|&r| b.binary(Binary::Sub, one, r)).collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let mut mix = Vec::with_capacity(usize::from(ss));
    for i in 0..s {
        for j in 0..s {
            let slot = if opts.transpose_mix { j * s + i } else { i * s + j };
            mix.push(b.entry(s_mix, slot)?);
        }
    }
    let mat = |i: u16, j: u16| mix[usize::from(i * s + j)];
    let parted_out = if s > 1 {
        RowMapOut::Parted { parts: s, dtype: io_dt }
    } else {
        RowMapOut::Row(io_dt)
    };
    let mut outs = Vec::with_capacity(4);
    if !spec.backward {
        let br = b.side(br_dt, Index::ELEMENT)?;
        let lanes: Vec<Value> = (0..s).map(|j| read_part(&mut b, s_in, j)).collect::<Result<_, _>>()?;
        let mut y_vals = Vec::with_capacity(usize::from(s));
        for i in 0..s {
            let mut acc = b.binary(Binary::Mul, mat(i, 0), lanes[0])?;
            for j in 1..s {
                let prod = b.binary(Binary::Mul, mat(i, j), lanes[usize::from(j)])?;
                acc = b.binary(Binary::Add, acc, prod)?;
            }
            if is_blend {
                acc = b.binary(Binary::Mul, omrs[usize::from(i)], acc)?;
            }
            let br_term = b.binary(Binary::Mul, rates[usize::from(i)], br)?;
            let y_i = b.binary(Binary::Add, acc, br_term)?;
            b.output(y_i, io_dt)?;
            y_vals.push(y_i);
        }
        outs.push(parted_out);
        if opts.emit_squares {
            let mut sq_sum: Option<Value> = None;
            for &y_i in &y_vals {
                let yr = if io_dt == Dtype::F32 { y_i } else { b.round(io_dt, y_i)? };
                let sq = b.binary(Binary::Mul, yr, yr)?;
                sq_sum = Some(match sq_sum {
                    None => sq,
                    Some(prev) => b.binary(Binary::Add, prev, sq)?,
                });
            }
            b.output(sq_sum.ok_or(HookError::NoOutput)?, Dtype::F32)?;
            outs.push(RowMapOut::RowSumScalar(Dtype::F32));
        }
        return Ok((b.finish()?, outs));
    }

    let fwd_pair = if opts.emit_param_grads {
        let s_lanes = b.declare(io_dt, parted_idx)?;
        let br = b.side(br_dt, Index::ELEMENT)?;
        let lanes: Vec<Value> = (0..s).map(|j| read_part(&mut b, s_lanes, j)).collect::<Result<_, _>>()?;
        Some((lanes, br))
    } else {
        None
    };
    let douts: Vec<Value> = (0..s).map(|i| read_part(&mut b, s_in, i)).collect::<Result<_, _>>()?;
    let eff_douts: Vec<Value> = if is_blend {
        (0..s)
            .map(|i| b.binary(Binary::Mul, omrs[usize::from(i)], douts[usize::from(i)]))
            .collect::<Result<_, _>>()?
    } else {
        douts.clone()
    };
    for j in 0..s {
        let mut dl = b.binary(Binary::Mul, mat(0, j), eff_douts[0])?;
        for i in 1..s {
            let prod = b.binary(Binary::Mul, mat(i, j), eff_douts[usize::from(i)])?;
            dl = b.binary(Binary::Add, dl, prod)?;
        }
        b.output(dl, io_dt)?;
    }
    outs.push(parted_out);
    let mut dbr = b.binary(Binary::Mul, rates[0], douts[0])?;
    for i in 1..s {
        let prod = b.binary(Binary::Mul, rates[usize::from(i)], douts[usize::from(i)])?;
        dbr = b.binary(Binary::Add, dbr, prod)?;
    }
    b.output(dbr, br_dt)?;
    outs.push(RowMapOut::Row(br_dt));
    if let Some((lanes, fwd_br)) = fwd_pair {
        for r in 0..s {
            for c in 0..s {
                let (i, j) = if opts.transpose_mix { (c, r) } else { (r, c) };
                let dm = b.binary(Binary::Mul, eff_douts[usize::from(i)], lanes[usize::from(j)])?;
                b.output(dm, Dtype::F32)?;
            }
        }
        outs.push(RowMapOut::RowSums { count: ss, dtype: Dtype::F32 });
        for i in 0..s {
            let rhs = if is_blend {
                let mut mx = b.binary(Binary::Mul, mat(i, 0), lanes[0])?;
                for j in 1..s {
                    let prod = b.binary(Binary::Mul, mat(i, j), lanes[usize::from(j)])?;
                    mx = b.binary(Binary::Add, mx, prod)?;
                }
                b.binary(Binary::Sub, fwd_br, mx)?
            } else {
                fwd_br
            };
            let dr = b.binary(Binary::Mul, douts[usize::from(i)], rhs)?;
            b.output(dr, Dtype::F32)?;
        }
        outs.push(RowMapOut::RowSums { count: s, dtype: Dtype::F32 });
    }
    Ok((b.finish()?, outs))
}

fn mhc_stream_mix_kernel_name(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    stride: u32,
    k_tile: u32,
) -> String {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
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
        spec.streams,
        sq_tag,
        tm_tag,
        pg_tag,
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_{}_{}_{}",
            if is_blend { "memblend" } else { "mhcmix" },
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    )
}

fn build_mhc_stream_mix_tiled_program(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    crate::codegen::cute::schedule::rows::check_row_facts(spec.target_sm, facts)?;
    let launch = plan_mhc_stream_mix_launch(spec, opts, facts)?;
    let plan = launch.plan;
    let (program, outs) = mhc_stream_mix_hooks_program(spec, opts)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let kernel_name = mhc_stream_mix_kernel_name(spec, opts, plan.threads_per_block, 0);
    let input_dtypes: Vec<_> = program.sides().iter().map(|s| hook_dtype_to_scalar(s.dtype)).collect();
    let out_specs: Vec<_> = outs
        .iter()
        .map(|&o| (hook_dtype_to_scalar(o.dtype()), crate::codegen::cute::schedule::rows::row_map_out_to_kind(o)))
        .collect();
    let variant = if spec.backward { LaunchVariant::Backward } else { LaunchVariant::Main };
    build_tiled_row_program(
        kernel_name,
        variant,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.row_width_hint,
        false,
        spec.uses_pdl,
        program.canonical(),
        &input_dtypes,
        &out_specs,
        plan.total_smem_bytes,
    )
    .map_err(|_| RowSpecError::InvalidChainConfig)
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
    if mhc_stream_mix_uses_tiled(spec, opts, facts) {
        let tiled = build_mhc_stream_mix_tiled_program(spec, opts, facts)?;
        return plan_tiled_row_program(&tiled, facts);
    }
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
    if mhc_stream_mix_uses_tiled(spec, opts, facts) {
        let tiled = build_mhc_stream_mix_tiled_program(spec, opts, facts)?;
        return emit_tiled_row_program_kernel(&tiled, Emitter::MhcStreamMix, facts);
    }
    let (launch, planned) = plan_mhc_stream_mix_inner(spec, opts, facts)?;
    let plan = launch.plan;
    let red_off = launch.red_off;
    let tile_off = launch.tile_off;
    let k_tile = launch.k_tile;
    let elem_bytes = spec.io_dtype.element_bytes();
    let br_elem_bytes = spec.branch_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
    let kernel_name = mhc_stream_mix_kernel_name(spec, opts, stride, k_tile);
    let emit_mix_term = |body: &mut Vec<Line>| {
        if is_blend {
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_rate_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SubF32, "%f_omr", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_r")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op("%f_omr"), vreg_op("%f_v")]));
        }
        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_m"), vreg_op("%f_v"), vreg_op("%f_acc")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
    };

    let pg_in_smem = opts.emit_param_grads;
    let mix_stride = launch.mix_stride;
    let mix_elems = s_cnt * mix_stride;
    let grad_count = ss + s_cnt;
    let grad_smem_elems = mix_elems + s_cnt;

    let mut body = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if !spec.backward {
        emit_load_global_ptrs(&mut body, &[
            ("%rd_in", "p_lanes"),
            ("%rd_mix", "p_mix"),
            ("%rd_rate", "p_rate"),
            ("%rd_br", "p_branch"),
            ("%rd_out", "p_out"),
        ]);
        if opts.emit_squares {
            emit_load_global_ptr(&mut body, "%rd_sq", "p_squares");
        }
    } else {
        emit_load_global_ptrs(&mut body, &[
            ("%rd_in", "p_dout"),
            ("%rd_mix", "p_mix"),
            ("%rd_rate", "p_rate"),
        ]);
        if opts.emit_param_grads {
            emit_load_global_ptrs(&mut body, &[
                ("%rd_lanes", "p_lanes"),
                ("%rd_fwd_br", "p_branch"),
            ]);
        }
        emit_load_global_ptrs(&mut body, &[
            ("%rd_out", "p_dlanes"),
            ("%rd_br", "p_dbranch"),
        ]);
        if opts.emit_param_grads {
            emit_load_global_ptrs(&mut body, &[
                ("%rd_dmix", "p_dmix"),
                ("%rd_drate", "p_drate"),
            ]);
        }
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    super::primitives::emit_row_coordinates(&mut body);
    if opts.emit_squares {
        body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::MovF32, "%f_sq", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_mix".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_rate_base", [vreg_op("%r_smem_base"), imm((mix_elems * 4) as u64)]));

    // Collaboratively load row's M[S*S] and rate[S] into SMEM using bank-conflict-free `mix_stride`
    // (transposing on load when `transpose_mix`).
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((ss * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_mix"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_lm".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(ss as u64)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_lme".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_i"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tmp"), vreg_op("%rd_ptr")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_m".into()], addr: ins::Addr::from("%rd_ptr") }));
    if opts.transpose_mix {
        body.emit(Line::scalar(Alu::DivU32, "%r_j", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_off", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_off"), imm(mix_stride as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
    } else if mix_stride != s_cnt {
        body.emit(Line::scalar(Alu::DivU32, "%r_j", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_off", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_j"), imm(mix_stride as u64), vreg_op("%r_off")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
    } else {
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_i"), imm(2)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_m")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(stride as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_lm".into() }));
    body.emit(Line::Label("L_lme".into()));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((s_cnt * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_rate"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_lr".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(s_cnt as u64)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_lre".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_i"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tmp"), vreg_op("%rd_ptr")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_i"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_rate_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_r")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(stride as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_lr".into() }));
    body.emit(Line::Label("L_lre".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_cols", [vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_d_bytes", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row_off", [vreg_op("%rd_row_el"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_br_row_off", [vreg_op("%rd_row_el"), imm(br_elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_st_off", [vreg_op("%rd_row_off"), imm(s_cnt as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_in_row", [vreg_op("%rd_in"), vreg_op("%rd_st_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_out_row", [vreg_op("%rd_out"), vreg_op("%rd_st_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_br_row", [vreg_op("%rd_br"), vreg_op("%rd_br_row_off")]));
    if opts.emit_param_grads {
        body.emit(Line::scalar(Alu::AddU64, "%rd_lanes_row", [vreg_op("%rd_lanes"), vreg_op("%rd_st_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_fwd_br_row", [vreg_op("%rd_fwd_br"), vreg_op("%rd_br_row_off")]));
    }

    let col_done_lbl = if opts.emit_squares || opts.emit_param_grads { "L_col_end" } else { "L_exit" };
    if !pg_in_smem {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_col", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_col".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: col_done_lbl.to_string() }));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_coff", [vreg_op("%rd_col"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_br_coff", [vreg_op("%rd_col"), imm(br_elem_bytes as u64)]));
    }
    if !spec.backward {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_br_row"), vreg_op("%rd_br_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_br", "%rd_ptr", spec.branch_dtype);
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label("L_fi".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_id", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_id", false, Typed::Bra { target: "L_col_n".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_i"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_rate_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr::from("%r_saddr") }));
        if is_blend {
            body.emit(Line::scalar(Alu::SubF32, "%f_omr", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_r")]));
        }
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label("L_fj".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_j"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: "L_fje".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_m".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_m"), vreg_op("%f_v"), vreg_op("%f_acc")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_fj".into() }));
        body.emit(Line::Label("L_fje".into()));
        if is_blend {
            body.emit(Line::scalar(Alu::MulF32, "%f_acc", [vreg_op("%f_omr"), vreg_op("%f_acc")]));
        }
        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_r"), vreg_op("%f_br"), vreg_op("%f_acc")]));
        if opts.emit_squares {
            emit_round_to_io_f32(&mut body, "%f_acc", spec.io_dtype);
            body.emit(Line::scalar(Alu::FmaF32, "%f_sq", [vreg_op("%f_acc"), vreg_op("%f_acc"), vreg_op("%f_sq")]));
        }
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_i")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_fi".into() }));
    } else if pg_in_smem {
        // Single-read column-tiled `S > 4` / `S == 1` `emit_param_grads = true` path:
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

        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_z".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), imm(grad_smem_elems as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_z_done".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_z".into() }));
        body.emit(Line::Label("L_pg_z_done".into()));

        body.emit(Line::scalar(Alu::MovU64, "%rd_col_base", [imm(0)]));
        body.emit(Line::Label("L_pg_col".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col_base"), vreg_op("%rd_cols")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_col_end".into() }));
        body.emit(Line::scalar(Alu::SubU64, "%rd_tmp", [vreg_op("%rd_cols"), vreg_op("%rd_col_base")]));
        body.emit(Line::scalar(Alu::SetpGtU64, "%p_in", [vreg_op("%rd_tmp"), imm(k_tile as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MovU64, dst: "%rd_tmp".into(), srcs: vec![imm(k_tile as u64)] }));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tlen", [vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_tlen", [vreg_op("%r_tlen"), imm(k_tile as u64)]));

        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_st".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), imm(sk_elems as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_ste".into() }));
        body.emit(Line::scalar(Alu::ShrU32, "%r_i", [vreg_op("%r_k"), imm(k_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_t", [vreg_op("%r_k"), imm(k_mask as u64)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_t"), vreg_op("%r_tlen")]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_pg_stn".into() }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col_base"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_coff", [vreg_op("%rd_col"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_i")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(k_stride as u64), vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (dout_off) as i64 } }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_lanes_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (lanes_off) as i64 } }));
        body.emit(Line::Label("L_pg_stn".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_st".into() }));
        body.emit(Line::Label("L_pg_ste".into()));

        body.emit(Line::scalar(Alu::MovU32, "%r_t", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_sbr".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_t"), vreg_op("%r_tlen")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_sbre".into() }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col_base"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_br_coff", [vreg_op("%rd_col"), imm(br_elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_fwd_br_row"), vreg_op("%rd_br_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.branch_dtype);
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_t"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (br_off) as i64 } }));
        body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_sbr".into() }));
        body.emit(Line::Label("L_pg_sbre".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        body.emit(Line::scalar(Alu::MovU32, "%r_t", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_dbr".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_t"), vreg_op("%r_tlen")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_dbre".into() }));
        body.emit(Line::scalar(Alu::MovF32, "%f_br", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label("L_pg_dbri".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_id", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_id", false, Typed::Bra { target: "L_pg_dbrie".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_i"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_rate_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(k_stride as u64), vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (dout_off) as i64 } }));
        body.emit(Line::scalar(Alu::FmaF32, "%f_br", [vreg_op("%f_r"), vreg_op("%f_v"), vreg_op("%f_br")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_dbri".into() }));
        body.emit(Line::Label("L_pg_dbrie".into()));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col_base"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_br_coff", [vreg_op("%rd_col"), imm(br_elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_br_row"), vreg_op("%rd_br_coff")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_br", spec.branch_dtype);
        body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_dbr".into() }));
        body.emit(Line::Label("L_pg_dbre".into()));

        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_din".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), imm(sk_elems as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_dine".into() }));
        body.emit(Line::scalar(Alu::ShrU32, "%r_j", [vreg_op("%r_k"), imm(k_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_t", [vreg_op("%r_k"), imm(k_mask as u64)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_t"), vreg_op("%r_tlen")]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_pg_dinn".into() }));
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label("L_pg_dini".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_id", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_id", false, Typed::Bra { target: "L_pg_dinie".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_m".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(k_stride as u64), vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (dout_off) as i64 } }));
        emit_mix_term(&mut body);
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_dini".into() }));
        body.emit(Line::Label("L_pg_dinie".into()));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col_base"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_coff", [vreg_op("%rd_col"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.emit(Line::Label("L_pg_dinn".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_din".into() }));
        body.emit(Line::Label("L_pg_dine".into()));

        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_grad".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), imm(grad_count as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_grade".into() }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_id", [vreg_op("%r_k"), imm(ss as u64)]));
        body.emit(Line::guarded("%p_id", true, Typed::Bra { target: "L_pg_gdr".into() }));
        body.emit(Line::scalar(Alu::DivU32, "%r_i", [vreg_op("%r_k"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_j", [vreg_op("%r_k"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_acc".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_i"), imm(k_row_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_drow", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_drow", [vreg_op("%r_drow"), imm(dout_off as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_j"), imm(k_row_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lrow", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lrow", [vreg_op("%r_lrow"), imm(lanes_off as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_t", [imm(0)]));
        body.emit(Line::Label("L_pg_dmt".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kd", [vreg_op("%r_t"), vreg_op("%r_tlen")]));
        body.emit(Line::guarded("%p_kd", false, Typed::Bra { target: "L_pg_dms".into() }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_drow") }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_br".into()], addr: ins::Addr::from("%r_lrow") }));
        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_v"), vreg_op("%f_br"), vreg_op("%f_acc")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_drow", [vreg_op("%r_drow"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lrow", [vreg_op("%r_lrow"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_dmt".into() }));
        body.emit(Line::Label("L_pg_dms".into()));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_acc")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_gn".into() }));
        body.emit(Line::Label("L_pg_gdr".into()));
        body.emit(Line::scalar(Alu::SubU32, "%r_i", [vreg_op("%r_k"), imm(ss as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_i"), imm(mix_elems as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_acc".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_i"), imm(k_row_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_drow", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_drow", [vreg_op("%r_drow"), imm(dout_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lrow", [vreg_op("%r_smem_base"), imm(br_off as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_t", [imm(0)]));
        body.emit(Line::Label("L_pg_drt".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kd", [vreg_op("%r_t"), vreg_op("%r_tlen")]));
        body.emit(Line::guarded("%p_kd", false, Typed::Bra { target: "L_pg_drs".into() }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_drow") }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_br".into()], addr: ins::Addr::from("%r_lrow") }));
        if is_blend {
            body.emit(Line::scalar(Alu::MovF32, "%f_mx", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::Label("L_pg_mx".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_j"), imm(s_cnt as u64)]));
            body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: "L_pg_mxe".into() }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_m".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_j"), imm(k_stride as u64), vreg_op("%r_t")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (lanes_off) as i64 } }));
            body.emit(Line::scalar(Alu::FmaF32, "%f_mx", [vreg_op("%f_m"), vreg_op("%f_r"), vreg_op("%f_mx")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_pg_mx".into() }));
            body.emit(Line::Label("L_pg_mxe".into()));
            body.emit(Line::scalar(Alu::SubF32, "%f_br", [vreg_op("%f_br"), vreg_op("%f_mx")]));
        }
        body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_v"), vreg_op("%f_br"), vreg_op("%f_acc")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_drow", [vreg_op("%r_drow"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lrow", [vreg_op("%r_lrow"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_drt".into() }));
        body.emit(Line::Label("L_pg_drs".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_i"), imm(mix_elems as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_acc")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        body.emit(Line::Label("L_pg_gn".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_grad".into() }));
        body.emit(Line::Label("L_pg_grade".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col_base", [vreg_op("%rd_col_base"), imm(k_tile as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_col".into() }));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_br", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label("L_bbr".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_id", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_id", false, Typed::Bra { target: "L_bbre".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_i"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_rate_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_i")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.emit(Line::scalar(Alu::FmaF32, "%f_br", [vreg_op("%f_r"), vreg_op("%f_v"), vreg_op("%f_br")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bbr".into() }));
        body.emit(Line::Label("L_bbre".into()));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_br_row"), vreg_op("%rd_br_coff")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_br", spec.branch_dtype);

        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label("L_bj".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_j"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: "L_col_n".into() }));
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label("L_bi".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_id", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_id", false, Typed::Bra { target: "L_bie".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_m".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_i")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        emit_mix_term(&mut body);
        body.emit(Line::instruction(Typed::Bra { target: "L_bi".into() }));
        body.emit(Line::Label("L_bie".into()));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bj".into() }));
    }
    if !pg_in_smem {
        body.emit(Line::Label("L_col_n".into()));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_col".into() }));
    }
    if opts.emit_squares {
        body.emit(Line::Label("L_col_end".into()));
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_sq_tot", ReduceOp::Sum, plan.warps_per_block, red_off, "mm_sq");
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_row"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sq"), vreg_op("%rd_ptr")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_sq_tot")], addr: ins::Addr::from("%rd_ptr") }));
    } else if pg_in_smem {
        body.emit(Line::Label("L_col_end".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_dm_out".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_k"), imm(ss as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_pg_dm_done".into() }));
        body.emit(Line::scalar(Alu::DivU32, "%r_i", [vreg_op("%r_k"), imm(s_cnt as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_j", [vreg_op("%r_k"), imm(s_cnt as u64)]));
        if opts.transpose_mix {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_j"), imm(mix_stride as u64), vreg_op("%r_i")]));
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_i"), imm(mix_stride as u64), vreg_op("%r_j")]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_acc".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        if is_blend {
            let rate_idx = if opts.transpose_mix { "%r_j" } else { "%r_i" };
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op(&rate_idx), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_rate_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SubF32, "%f_omr", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_r")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_omr")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((ss * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dmix"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_k"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_tmp")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_acc")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_dm_out".into() }));
        body.emit(Line::Label("L_pg_dm_done".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_pg_dr_out".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(s_cnt as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_i"), imm(mix_elems as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_acc".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (red_off) as i64 } }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((s_cnt * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_drate"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_tmp")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_acc")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_pg_dr_out".into() }));
    }
    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_m", "%f_r", "%f_omr", "%f_br", "%f_v", "%f_acc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_smem_base", "%r_rate_base", "%r_i", "%r_j", "%r_off", "%r_saddr", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_mix", "%rd_rate", "%rd_br", "%rd_out", "%rd_smem_tmp", "%rd_cols", "%rd_d_bytes", "%rd_row_el", "%rd_row_off", "%rd_br_row_off", "%rd_st_off", "%rd_in_row", "%rd_out_row", "%rd_br_row", "%rd_col", "%rd_coff", "%rd_br_coff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_id", "%p_jd", "%p_kd"]),
    ];
    if opts.emit_squares {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_sq", "%f_sq_tot", "%f_shfl", "%f_wacc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_lane", "%r_warp", "%r_soff"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_sq"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_lane0", "%p_w0", "%p_inw", "%p_t0"]));
    } else if pg_in_smem {
        if is_blend {
            reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_mx"]));
        }
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_k", "%r_t", "%r_tlen", "%r_drow", "%r_lrow"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_in"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_lanes", "%rd_lanes_row", "%rd_fwd_br", "%rd_fwd_br_row", "%rd_dmix", "%rd_drate", "%rd_col_base"]));
    }

    finalize_planned_row_kernel_turning(
        Emitter::MhcStreamMix,
        facts,
        planned,
        kernel_name,
        Some("smem_mix".into()),
        reg_decls,
        body,
        0,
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
    let extent = formal_abi.arg_specs.len() + formal_abi.ret_specs.len();
    let planned = plan_row_kernel(
        spec.target_sm, spec.io_dtype, plan.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )?;
    Ok((plan, planned))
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

/// A reverse iteration starts with the closest checkpoint, or the initial
/// normalized matrix if none are resident. Only the missing rounds replay.
/// Register and shared-memory tiles use the same iteration and checkpoint
/// coordinates. The supplied operations select the physical storage.
fn emit_reverse_sweep(
    body: &mut Vec<Line>, (rounds, kept, every): (u32, u32, u32),
    (base, matrix_bytes): (&str, u32),
    seed: impl Fn(&mut Vec<Line>),
    transfer: impl Fn(&mut Vec<Line>, &str, bool),
    normalize: impl Fn(&mut Vec<Line>, bool),
    pull: impl Fn(&mut Vec<Line>),
) {
    if rounds <= 1 { return; }
    let checkpoint = |body: &mut Vec<Line>| {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_ck_src", [vreg_op("%r_c"), imm(matrix_bytes.into()), vreg_op(base)]));
    };
    let advance = |body: &mut Vec<Line>, start: u64, limit: ins::Operand, saving: bool| {
        let tag = if saving { "L_ck_adv" } else { "L_rp" };
        let exit = format!("{tag}e");
        body.emit(Line::scalar(Alu::MovU32, "%r_it", [imm(start)]));
        body.emit(Line::Label(tag.into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_it"), limit]));
        body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: exit.clone() }));
        normalize(body, saving);
        body.emit(Line::scalar(Alu::AddU32, "%r_it", [vreg_op("%r_it"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: tag.into() }));
        body.emit(Line::Label(exit));
    };
    if kept > 0 {
        seed(body);
        transfer(body, base, true);
        if kept > 1 {
            body.emit(Line::scalar(Alu::MovU32, "%r_c", [imm(1)]));
            body.emit(Line::Label("L_ck_fwd".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_c"), imm(kept.into())]));
            body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_ck_fwde".into() }));
            advance(body, 0, imm(every.into()), true);
            checkpoint(body);
            transfer(body, "%r_ck_src", true);
            body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_ck_fwd".into() }));
            body.emit(Line::Label("L_ck_fwde".into()));
        }
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_round", [imm((rounds - 1).into())]));
    body.emit(Line::Label("L_br".into()));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_d0", [vreg_op("%r_round"), imm(0)]));
    body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_bre".into() }));
    if kept > 0 {
        body.emit(Line::scalar(Alu::SubU32, "%r_r0", [vreg_op("%r_round"), imm(1)]));
        crate::codegen::cute::schedule::order::emit_div_rem_const(body, ("%r_c", "%r_rem"), "%r_r0", every);
        checkpoint(body);
        transfer(body, "%r_ck_src", false);
        if every > 1 { advance(body, 0, vreg_op("%r_rem"), false); }
    } else {
        seed(body);
        advance(body, 1, vreg_op("%r_round"), false);
    }
    pull(body);
    body.emit(Line::scalar(Alu::SubU32, "%r_round", [vreg_op("%r_round"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_br".into() }));
    body.emit(Line::Label("L_bre".into()));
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
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptr(&mut body, "%rd_in", "p_logits");
    if spec.backward {
        emit_load_global_ptr(&mut body, "%rd_cot", "p_cot");
    }
    emit_load_global_ptr(&mut body, "%rd_out", "p_out");
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_eps".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_eps".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cta", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_m", [vreg_op("%r_cta"), imm(threads as u64), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_m"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    let t_stride = threads * 4;
    if uses_smem {
        // Structure-of-Arrays SMEM layout (`[slot][tid]`): lanes `0..31` hit banks `0..31` with
        // zero bank conflicts instead of `per_thread_floats * 4` AoS 16/32-way conflicts.
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_sk".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_tid"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_base", [vreg_op("%r_smem_base"), vreg_op("%r_off")]));
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_off", [vreg_op("%r_m"), imm((hh * elem_bytes) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_in_row", [vreg_op("%rd_in"), vreg_op("%rd_row_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_out_row", [vreg_op("%rd_out"), vreg_op("%rd_row_off")]));
    if spec.backward {
        body.emit(Line::scalar(Alu::AddU64, "%rd_cot_row", [vreg_op("%rd_cot"), vreg_op("%rd_row_off")]));
    }

    let mat_bytes = hh * t_stride;
    let h_bytes = h * t_stride;
    let ex2 = Alu::ex2(spec.accurate);
    let emit_div = |body: &mut Vec<Line>, dst: &str, num: &str, den: &str| {
        if spec.accurate {
            body.emit(Line::scalar(Alu::DivF32, dst, [vreg_op(num), vreg_op(den)]));
        } else {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_rcp", [vreg_op(den)]));
            body.emit(Line::scalar(Alu::MulF32, dst, [vreg_op(num), vreg_op("%f_rcp")]));
        }
    };

    if plan.working_in_regs {
        // Unrolled register-resident path: holds working matrices directly in FP32 registers
        // (0 B SMEM on forward, SMEM used strictly for backward checkpoints when `kept > 0`).
        let emit_load_reg_mat = |body: &mut Vec<Line>, row_ptr: &str, bank: &str, transposed: bool| {
            let v4_elems = 16 / elem_bytes;
            let map_idx = |lin: u32| if transposed { (lin % h) * h + (lin / h) } else { lin };
            if (hh * elem_bytes).is_multiple_of(16) && hh.is_multiple_of(v4_elems) {
                let mut idx = 0u32;
                while idx < hh {
                    let byte_off = idx * elem_bytes;
                    if byte_off == 0 {
                        body.emit(Line::scalar(Alu::MovU64, "%rd_ptr", [vreg_op(row_ptr)]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row_ptr), imm(byte_off as u64)]));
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
                        body.emit(Line::scalar(Alu::MovU64, "%rd_ptr", [vreg_op(row_ptr)]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row_ptr), imm(byte_off as u64)]));
                    }
                    emit_scalar_load_to_f32(body, &format!("{bank}{}", map_idx(idx)), "%rd_ptr", spec.io_dtype);
                }
            }
        };

        let emit_store_reg_mat = |body: &mut Vec<Line>, bank: &str, transposed: bool| {
            let lanes = results_per_store(hh, spec.io_dtype);
            let map_idx = |lin: u32| if transposed { (lin % h) * h + (lin / h) } else { lin };
            let mut idx = 0u32;
            while idx < hh {
                for k in 0..lanes {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_w{k}"), [vreg_op(&format!("{bank}{}", map_idx(idx + k)))]));
                }
                let byte_off = idx * elem_bytes;
                if byte_off == 0 {
                    body.emit(Line::scalar(Alu::MovU64, "%rd_ptr", [vreg_op("%rd_out_row")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), imm(byte_off as u64)]));
                }
                emit_results_store(body, "%rd_ptr", lanes, spec.io_dtype);
                idx += lanes;
            }
        };

        let emit_reg_norm_lines = |body: &mut Vec<Line>, src: &str, dst: &str, sums: Option<&str>, by_col: bool| {
            for i in 0..h {
                body.emit(Line::scalar(Alu::MovF32, "%f_sum", [vreg_op("%f_eps")]));
                for j in 0..h {
                    let idx = if by_col { j * h + i } else { i * h + j };
                    body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op(&format!("{src}{idx}"))]));
                }
                if let Some(sb) = sums {
                    body.emit(Line::scalar(Alu::MovF32, &format!("{sb}{i}"), [vreg_op("%f_sum")]));
                }
                if !spec.accurate {
                    body.emit(Line::scalar(Alu::RcpFtzF32, "%f_rcp", [vreg_op("%f_sum")]));
                }
                for j in 0..h {
                    let idx = if by_col { j * h + i } else { i * h + j };
                    if spec.accurate {
                        body.emit(Line::scalar(Alu::DivF32, &format!("{dst}{idx}"), [vreg_op(&format!("{src}{idx}")), vreg_op("%f_sum")]));
                    } else {
                        body.emit(Line::scalar(Alu::MulF32, &format!("{dst}{idx}"), [vreg_op(&format!("{src}{idx}")), vreg_op("%f_rcp")]));
                    }
                }
            }
        };

        // Load logits once into `%f_rp` (backward) or `%f_rs` (forward) and compute row-wise softmax.
        let sm_bank = if spec.backward { "%f_rp" } else { "%f_rs" };
        emit_load_reg_mat(&mut body, "%rd_in_row", sm_bank, false);
        for r in 0..h {
            body.emit(Line::scalar(Alu::MovF32, "%f_max", [vreg_op(&format!("{sm_bank}{}", r * h))]));
            for c in 1..h {
                body.emit(Line::scalar(Alu::MaxF32, "%f_max", [vreg_op("%f_max"), vreg_op(&format!("{sm_bank}{}", r * h + c))]));
            }
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            for c in 0..h {
                let idx = r * h + c;
                let score = format!("{sm_bank}{idx}");
                emit_shifted_exp(&mut body, ex2, &score, &score, "%f_max", &score);
                body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op(&score)]));
            }
            if !spec.accurate {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_rcp", [vreg_op("%f_sum")]));
            }
            for c in 0..h {
                let idx = r * h + c;
                if spec.accurate {
                    body.emit(Line::scalar(Alu::DivF32, &format!("{sm_bank}{idx}"), [vreg_op(&format!("{sm_bank}{idx}")), vreg_op("%f_sum")]));
                    if !spec.backward {
                        body.emit(Line::scalar(Alu::AddF32, &format!("{sm_bank}{idx}"), [vreg_op(&format!("{sm_bank}{idx}")), vreg_op("%f_eps")]));
                    }
                } else if !spec.backward {
                    body.emit(Line::scalar(Alu::FmaF32, &format!("{sm_bank}{idx}"), [vreg_op(&format!("{sm_bank}{idx}")), vreg_op("%f_rcp"), vreg_op("%f_eps")]));
                } else {
                    body.emit(Line::scalar(Alu::MulF32, &format!("{sm_bank}{idx}"), [vreg_op(&format!("{sm_bank}{idx}")), vreg_op("%f_rcp")]));
                }
            }
        }

        if !spec.backward {
            emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
            if spec.iters > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_it", [imm(1)]));
                body.emit(Line::Label("L_fit".into()));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_it"), imm(spec.iters as u64)]));
                body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_fite".into() }));
                emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                body.emit(Line::scalar(Alu::AddU32, "%r_it", [vreg_op("%r_it"), imm(1)]));
                body.emit(Line::instruction(Typed::Bra { target: "L_fit".into() }));
                body.emit(Line::Label("L_fite".into()));
            }
            emit_store_reg_mat(&mut body, "%f_rs", opts.transpose_output);
        } else {
            // Backward with all 5 working matrices + line sums in registers; checkpoints (if any) at `%r_base`.
            emit_load_reg_mat(&mut body, "%rd_cot_row", "%f_rct", opts.transpose_output);

            let emit_reg_pull_line = |body: &mut Vec<Line>, found: &str, sums: &str, by_col: bool| {
                for i in 0..h {
                    body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    for j in 0..h {
                        let idx = if by_col { j * h + i } else { i * h + j };
                        body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op(&format!("%f_rct{idx}")), vreg_op(&format!("{found}{idx}")), vreg_op("%f_sum")]));
                    }
                    if !spec.accurate {
                        body.emit(Line::scalar(Alu::RcpFtzF32, "%f_rcp", [vreg_op(&format!("{sums}{i}"))]));
                    }
                    for j in 0..h {
                        let idx = if by_col { j * h + i } else { i * h + j };
                        body.emit(Line::scalar(Alu::SubF32, &format!("%f_rct{idx}"), [vreg_op(&format!("%f_rct{idx}")), vreg_op("%f_sum")]));
                        if spec.accurate {
                            body.emit(Line::scalar(Alu::DivF32, &format!("%f_rct{idx}"), [vreg_op(&format!("%f_rct{idx}")), vreg_op(&format!("{sums}{i}"))]));
                        } else {
                            body.emit(Line::scalar(Alu::MulF32, &format!("%f_rct{idx}"), [vreg_op(&format!("%f_rct{idx}")), vreg_op("%f_rcp")]));
                        }
                    }
                }
            };

            emit_reverse_sweep(
                &mut body, (spec.iters, kept, every), ("%r_base", mat_bytes),
                |body| {
                    for idx in 0..hh {
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{idx}"), [vreg_op(&format!("%f_rp{idx}")), vreg_op("%f_eps")]));
                    }
                    emit_reg_norm_lines(body, "%f_rs", "%f_rs", None, true);
                },
                |body, addr, save| {
                    for idx in 0..hh {
                        let value = format!("%f_rs{idx}");
                        let addr = ins::Addr::from((addr, idx * t_stride));
                        body.emit(Line::instruction(if save {
                            Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&value)], addr }
                        } else {
                            Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![value.into()], addr }
                        }));
                    }
                },
                |body, _| {
                    for columns in [false, true] {
                        emit_reg_norm_lines(body, "%f_rs", "%f_rs", None, columns);
                    }
                },
                |body| {
                    emit_reg_norm_lines(body, "%f_rs", "%f_rrw", Some("%f_rsr"), false);
                    emit_reg_norm_lines(body, "%f_rrw", "%f_rcn", Some("%f_rsc"), true);
                    emit_reg_pull_line(body, "%f_rcn", "%f_rsc", true);
                    emit_reg_pull_line(body, "%f_rrw", "%f_rsr", false);
                },
            );
            for idx in 0..hh {
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_rs{idx}"), [vreg_op(&format!("%f_rp{idx}")), vreg_op("%f_eps")]));
            }
            emit_reg_norm_lines(&mut body, "%f_rs", "%f_rcn", Some("%f_rsc"), true);
            emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);

            // Pull back through initial row softmax (`p * (dp - sum(dp * p))`).
            for r in 0..h {
                body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                for c in 0..h {
                    let idx = r * h + c;
                    body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op(&format!("%f_rct{idx}")), vreg_op(&format!("%f_rp{idx}")), vreg_op("%f_sum")]));
                }
                for c in 0..h {
                    let idx = r * h + c;
                    body.emit(Line::scalar(Alu::SubF32, &format!("%f_rct{idx}"), [vreg_op(&format!("%f_rct{idx}")), vreg_op("%f_sum")]));
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_rct{idx}"), [vreg_op(&format!("%f_rp{idx}")), vreg_op(&format!("%f_rct{idx}"))]));
                }
            }
            emit_store_reg_mat(&mut body, "%f_rct", false);
        }
    } else {
    // Helper: normalize matrix at `src_base` -> `dst_base` along columns (`by_col=true`) or rows,
    // optionally saving line sums to `sums_base`.
    let emit_norm_lines = |body: &mut Vec<Line>, src_base: &str, dst_base: &str, sums_base: Option<&str>, by_col: bool, tag: &str| {
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_o")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_i"), imm(h as u64)]));
        body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: format!("L_{tag}_oe") }));
        body.emit(Line::scalar(Alu::MovF32, "%f_sum", [vreg_op("%f_eps")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_s")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
        body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: format!("L_{tag}_se") }));
        if by_col {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_j"), imm(h as u64), vreg_op("%r_i")]));
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
        }
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(src_base), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_v")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_s") }));
        body.emit(Line::Label(format!("L_{tag}_se")));
        if let Some(sb) = sums_base {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_i"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&sb), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%r_saddr") }));
        }
        if !spec.accurate {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_rcp", [vreg_op("%f_sum")]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_w")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
        body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: format!("L_{tag}_we") }));
        if by_col {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_j"), imm(h as u64), vreg_op("%r_i")]));
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
        }
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(src_base), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
        if spec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_sum")]));
        } else {
            body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_rcp")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(dst_base), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_w") }));
        body.emit(Line::Label(format!("L_{tag}_we")));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_o") }));
        body.emit(Line::Label(format!("L_{tag}_oe")));
    };

    // Row-wise softmax of input logits -> slot 0 (`%r_base`).
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
    body.emit(Line::Label("L_sm_r".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_i"), imm(h as u64)]));
    body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_sm_re".into() }));
    body.emit(Line::scalar(Alu::MovF32, "%f_max", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
    body.emit(Line::Label("L_sm_m".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
    body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: "L_sm_me".into() }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_idx"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_coff")]));
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.emit(Line::scalar(Alu::MaxF32, "%f_max", [vreg_op("%f_max"), vreg_op("%f_v")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_sm_m".into() }));
    body.emit(Line::Label("L_sm_me".into()));
    body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
    body.emit(Line::Label("L_sm_e".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
    body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: "L_sm_ee".into() }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_idx"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_coff")]));
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    emit_shifted_exp(&mut body, ex2, "%f_v", "%f_v", "%f_max", "%f_v");
    body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_v")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_sm_e".into() }));
    body.emit(Line::Label("L_sm_ee".into()));
    body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
    body.emit(Line::Label("L_sm_n".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
    body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: "L_sm_ne".into() }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
    emit_div(&mut body, "%f_v", "%f_v", "%f_sum");
    if !spec.backward {
        body.emit(Line::scalar(Alu::AddF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_eps")]));
    }
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_sm_n".into() }));
    body.emit(Line::Label("L_sm_ne".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_sm_r".into() }));
    body.emit(Line::Label("L_sm_re".into()));

    // Writes the matrix at `matrix` to global output (optionally transposed) and leaves.
    let write_matrix = |body: &mut Vec<Line>, matrix: &str, transposed: bool| {
        let lanes = results_per_store(hh, spec.io_dtype);
        body.emit(Line::scalar(Alu::MovU32, "%r_idx", [imm(0)]));
        body.emit(Line::Label("L_fw".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_idx"), imm(hh as u64)]));
        body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_exit".into() }));
        if !transposed {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(matrix), vreg_op("%r_off")]));
            for i in 0..lanes {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_w{i}").into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (i * t_stride) as i64 } }));
            }
        } else {
            let h_pow2 = h.is_power_of_two();
            let h_sh = h.trailing_zeros();
            let h_mk = h - 1;
            for i in 0..lanes {
                if i == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_c", [vreg_op("%r_idx")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_idx"), imm(i as u64)]));
                }
                if h_pow2 {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_i", [vreg_op("%r_c"), imm(h_sh as u64)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_j", [vreg_op("%r_c"), imm(h_mk as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::DivU32, "%r_i", [vreg_op("%r_c"), imm(h as u64)]));
                    body.emit(Line::scalar(Alu::RemU32, "%r_j", [vreg_op("%r_c"), imm(h as u64)]));
                }
                body.emit(Line::scalar(Alu::MadLoU32, "%r_c", [vreg_op("%r_j"), imm(h as u64), vreg_op("%r_i")]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_c"), imm(t_stride as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(matrix), vreg_op("%r_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_w{i}").into()], addr: ins::Addr::from("%r_saddr") }));
            }
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_idx"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_coff")]));
        emit_results_store(body, "%rd_ptr", lanes, spec.io_dtype);
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_idx"), imm(lanes as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_fw".into() }));
    };
    if !spec.backward {
        // First column normalization, then `iters - 1` rounds of row + column normalization.
        emit_norm_lines(&mut body, "%r_base", "%r_base", None, true, "f_c0");
        if spec.iters > 1 {
            body.emit(Line::scalar(Alu::MovU32, "%r_it", [imm(1)]));
            body.emit(Line::Label("L_fit".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_it"), imm(spec.iters as u64)]));
            body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_fite".into() }));
            emit_norm_lines(&mut body, "%r_base", "%r_base", None, false, "f_rn");
            emit_norm_lines(&mut body, "%r_base", "%r_base", None, true, "f_cn");
            body.emit(Line::scalar(Alu::AddU32, "%r_it", [vreg_op("%r_it"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_fit".into() }));
            body.emit(Line::Label("L_fite".into()));
        }
        write_matrix(&mut body, "%r_base", opts.transpose_output);
    } else {
        // Backward: slots: 0=softmax, 1=state, 2=rowed, 3=col_norm, 4=cot, + sums_r/sums_c + kept checkpoints.
        body.emit(Line::scalar(Alu::AddU32, "%r_b_st", [vreg_op("%r_base"), imm(mat_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_b_rw", [vreg_op("%r_base"), imm((2 * mat_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_b_cn", [vreg_op("%r_base"), imm((3 * mat_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_b_ct", [vreg_op("%r_base"), imm((4 * mat_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_b_sr", [vreg_op("%r_base"), imm((5 * mat_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_b_sc", [vreg_op("%r_b_sr"), imm(h_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_b_ck", [vreg_op("%r_b_sc"), imm(h_bytes as u64)]));

        // Load incoming cotangent into slot 4 (`%r_b_ct`), transposing on load without div/rem when `transpose_output`.
        if opts.transpose_output {
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
            body.emit(Line::scalar(Alu::MovU64, "%rd_ptr", [vreg_op("%rd_cot_row")]));
            body.emit(Line::Label("L_bc_l".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_i"), imm(h as u64)]));
            body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_bc_le".into() }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_saddr", [vreg_op("%r_i"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_ct"), vreg_op("%r_saddr")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::Label("L_bc_c".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
            body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: "L_bc_ce".into() }));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm((h * t_stride) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_bc_c".into() }));
            body.emit(Line::Label("L_bc_ce".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_bc_l".into() }));
            body.emit(Line::Label("L_bc_le".into()));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_idx", [imm(0)]));
            body.emit(Line::Label("L_bc_l".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_idx"), imm(hh as u64)]));
            body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_bc_le".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_idx"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cot_row"), vreg_op("%rd_coff")]));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_ct"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_idx"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_bc_l".into() }));
            body.emit(Line::Label("L_bc_le".into()));
        }

        // Helper: pull cotangent in `%r_b_ct` back through one line normalization (`found`, `sums`).
        let emit_pull_line = |body: &mut Vec<Line>, found_base: &str, sums_base: &str, by_col: bool, tag: &str| {
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
            body.emit(Line::Label(format!("L_{tag}_o")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_i"), imm(h as u64)]));
            body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: format!("L_{tag}_oe") }));
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::Label(format!("L_{tag}_d")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
            body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: format!("L_{tag}_de") }));
            if by_col {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_j"), imm(h as u64), vreg_op("%r_i")]));
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
            }
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_ct"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(found_base), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_f".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op("%f_v"), vreg_op("%f_f"), vreg_op("%f_sum")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_d") }));
            body.emit(Line::Label(format!("L_{tag}_de")));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_i"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(sums_base), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_den".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::Label(format!("L_{tag}_u")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
            body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: format!("L_{tag}_ue") }));
            if by_col {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_j"), imm(h as u64), vreg_op("%r_i")]));
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
            }
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_ct"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SubF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_sum")]));
            emit_div(body, "%f_v", "%f_v", "%f_den");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_u") }));
            body.emit(Line::Label(format!("L_{tag}_ue")));
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_o") }));
            body.emit(Line::Label(format!("L_{tag}_oe")));
        };

        let copy_matrix = |body: &mut Vec<Line>, src: &str, dst: &str, add_eps: bool, tag: &str| {
            body.emit(Line::scalar(Alu::MovU32, "%r_idx", [imm(0)]));
            body.emit(Line::Label(tag.into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_idx"), imm(hh.into())]));
            body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: format!("{tag}e") }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride.into())]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(src), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: "%r_saddr".into() }));
            if add_eps { body.emit(Line::scalar(Alu::AddF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_eps")])); }
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(dst), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: "%r_saddr".into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_idx"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: tag.into() }));
            body.emit(Line::Label(format!("{tag}e")));
        };
        emit_reverse_sweep(
            &mut body, (spec.iters, kept, every), ("%r_b_ck", mat_bytes),
            |body| {
                copy_matrix(body, "%r_base", "%r_b_st", true, "L_cp_init");
                emit_norm_lines(body, "%r_b_st", "%r_b_st", None, true, "ck_c0");
            },
            |body, addr, save| {
                if save {
                    let label = format!("L_svk_{}", body.len());
                    copy_matrix(body, "%r_b_st", addr, false, &label);
                } else {
                    copy_matrix(body, addr, "%r_b_st", false, "L_cp");
                }
            },
            |body, saving| {
                emit_norm_lines(body, "%r_b_st", "%r_b_st", None, false, if saving { "ck_r" } else { "rp_r" });
                emit_norm_lines(body, "%r_b_st", "%r_b_st", None, true, if saving { "ck_c" } else { "rp_c" });
            },
            |body| {
                emit_norm_lines(body, "%r_b_st", "%r_b_rw", Some("%r_b_sr"), false, "br_r");
                emit_norm_lines(body, "%r_b_rw", "%r_b_cn", Some("%r_b_sc"), true, "br_c");
                emit_pull_line(body, "%r_b_cn", "%r_b_sc", true, "bp_c");
                emit_pull_line(body, "%r_b_rw", "%r_b_sr", false, "bp_r");
            },
        );
        copy_matrix(&mut body, "%r_base", "%r_b_st", true, "L_cp0");
        emit_norm_lines(&mut body, "%r_b_st", "%r_b_cn", Some("%r_b_sc"), true, "b0_c");
        emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "b0_p");

        // Pull back through initial row softmax (`p * (dp - sum(dp * p))`) and store to global output.
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
        body.emit(Line::Label("L_bsm".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d0", [vreg_op("%r_i"), imm(h as u64)]));
        body.emit(Line::guarded("%p_d0", false, Typed::Bra { target: "L_bsme".into() }));
        body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label("L_bsd".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
        body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: "L_bsde".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_ct"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_f".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op("%f_v"), vreg_op("%f_f"), vreg_op("%f_sum")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bsd".into() }));
        body.emit(Line::Label("L_bsde".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label("L_bsw".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d1", [vreg_op("%r_j"), imm(h as u64)]));
        body.emit(Line::guarded("%p_d1", false, Typed::Bra { target: "L_bswe".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_i"), imm(h as u64), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_idx"), imm(t_stride as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_f".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_ct"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SubF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_sum")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op("%f_f"), vreg_op("%f_v")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bsw".into() }));
        body.emit(Line::Label("L_bswe".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bsm".into() }));
        body.emit(Line::Label("L_bsme".into()));
        write_matrix(&mut body, "%r_b_ct", false);
    }
    }

    body.emit(Line::Label("L_exit".into()));
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));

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
    // One vector remains live for the state carried by a shifted row.
    // A split final source reads a second vector only when the state is
    // already live. Account for the byte width of each register transfer.
    let replay_inputs = u32::from(spec.shifted) + u32::from(opts.last_partial);
    let lanes = 16 / spec.io_dtype.element_bytes();
    let live_bytes = replay_inputs * lanes * spec.io_dtype.element_bytes();
    let est_regs = mixed_sources_est_regs(opts) + live_bytes.div_ceil(4);
    // Keep exact `2` (fwd) / `8` (bwd) slots matching `rows/plan.rs`: slot 0 holds `scores -> shares`
    // in place, slot 1 caches `p_starts`, and backward `d_score` reuses retired `dsh` (slot 4).
    let src_slots: u32 = if opts.backward { 8 } else { 2 };
    let m_acc = mixed_sources_pass1_accs(spec, opts);
    let warp_bytes = plan.warps_per_block.saturating_mul(4).max(4);
    let target_cta = if facts.resident_blocks >= 2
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
    let reg_headroom = reg_budget.saturating_sub(2 * std::mem::size_of::<u64>() as u32 / 4);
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
    let half_cap = (facts.smem_per_sm / 2).saturating_sub(facts.reserved_smem_per_cta)
        .min(facts.max_smem_bytes);
    let occupancy = |bytes| if bytes <= half_cap { target_cta } else { 1 };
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
        plan.min_cta_per_sm = occupancy(total);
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
    plan.min_cta_per_sm = occupancy(total);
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

    let extent = params.len();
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
        spec.target_sm, spec.io_dtype, plan.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        if opts.backward && table_folded {
            super::primitives::RowDomain::Partitions {
                operand: extent, rows: ScalarParamRule::EqArgDim { arg: row_dim_arg, dim: 0 }, result: dq_ret_idx,
            }
        } else {
            super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X }
        },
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

    let emit_load_4 = |body: &mut Vec<Line>, dsts: &[&str; 4], ptr: &str, dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v4_global_load_to_f32(body, dsts, ptr, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_v2_global_load_to_f32(body, dsts, ptr, dt),
    };
    let emit_store_4 = |body: &mut Vec<Line>, ptr: &str, srcs: &[&str; 4], dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v4_global_store_from_f32(body, ptr, srcs, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_v2_global_store_from_f32(body, ptr, srcs, dt),
    };
    // Shared 4-lane global load/store: `vec_mode=true` emits coalesced `v4.f32`/`v2.b32`;
    // `vec_mode=false` populates the exact same 4-lane registers via `%p_l0..3`-guarded scalar
    // ops (preserving `ptr` in `%rd_ptr` using `%rd_ptr2` for lane offsets) so every reduction
    // and `d_weights` accumulation executes in identical FP32 order across both paths.
    let emit_load_4_mode = |body: &mut Vec<Line>,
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
                body.emit(Line::scalar(Alu::MovF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::guarded(&format!("%p_l{e}"), true, Typed::Bra { target: format!("L_{tag}_l{e}") }));
                if e == 0 {
                    emit_scalar_load_to_f32(body, dst, ptr, dt);
                } else {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr2", [vreg_op(ptr), imm(((e as u32) * eb) as u64)]));
                    emit_scalar_load_to_f32(body, dst, "%rd_ptr2", dt);
                }
                body.emit(Line::Label(format!("L_{tag}_l{e}")));
            }
        }
    };
    let emit_store_2 = |body: &mut Vec<Line>, ptr: &str, srcs: &[&str; 2], dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v2_global_store_from_f32(body, ptr, srcs, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_b32_global_store_from_f32(body, ptr, srcs, dt),
    };
    let emit_store_4_mode = |body: &mut Vec<Line>,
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
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_off", [vreg_op(ptr)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_align", [vreg_op("%r_off"), imm((eb * 4 - 1) as u64)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_nz", [vreg_op("%r_align"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_nz", [vreg_op("%p_nz"), vreg_op("%p_l3")]));
            body.emit(Line::guarded("%p_nz", true, Typed::Bra { target: format!("L_{tag}_h0") }));
            emit_store_4(body, ptr, srcs, dt);
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_sd") }));
            for half in 0..2usize {
                let lane0 = half * 2;
                let lane1 = lane0 + 1;
                body.emit(Line::Label(format!("L_{tag}_h{half}")));
                if half == 1 {
                    body.emit(Line::guarded("%p_l2", true, Typed::Bra { target: format!("L_{tag}_sd") }));
                }
                body.emit(Line::scalar(Alu::AndB32, "%r_align", [vreg_op("%r_off"), imm((eb * 2 - 1) as u64)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_nz", [vreg_op("%r_align"), imm(0)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_nz", [vreg_op("%p_nz"), vreg_op(&format!("%p_l{lane1}"))]));
                body.emit(Line::guarded("%p_nz", true, Typed::Bra { target: format!("L_{tag}_sc{half}") }));
                let hptr = if half == 0 {
                    ptr
                } else {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr2", [vreg_op(ptr), imm(((lane0 as u32) * eb) as u64)]));
                    "%rd_ptr2"
                };
                emit_store_2(body, hptr, &[srcs[lane0], srcs[lane1]], dt);
                body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_d{half}") }));
                body.emit(Line::Label(format!("L_{tag}_sc{half}")));
                for e in [lane0, lane1] {
                    body.emit(Line::guarded(&format!("%p_l{e}"), true, Typed::Bra { target: format!("L_{tag}_s{e}") }));
                    if e == 0 {
                        emit_scalar_store_from_f32(body, ptr, srcs[e], dt);
                    } else {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr2", [vreg_op(ptr), imm(((e as u32) * eb) as u64)]));
                        emit_scalar_store_from_f32(body, "%rd_ptr2", srcs[e], dt);
                    }
                    body.emit(Line::Label(format!("L_{tag}_s{e}")));
                }
                body.emit(Line::Label(format!("L_{tag}_d{half}")));
            }
            body.emit(Line::Label(format!("L_{tag}_sd")));
        }
    };
    let emit_lane_preds = |body: &mut Vec<Line>| {
        for e in 0..4u64 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_col64"), imm(e)]));
            body.emit(Line::scalar(Alu::SetpLtU64, &format!("%p_l{e}"), [vreg_op("%rd_tmp"), vreg_op("%rd_cols64")]));
        }
    };

    let mut body = Vec::with_capacity(960);
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    // Keep only inner-loop base pointers in registers; phase-local pointers are loaded from
    // constant-cache parameter memory on demand to avoid register pressure across persistent rows.
    emit_load_global_ptr(&mut body, "%rd_q", "p_query");
    if is_anchored {
        emit_load_global_ptr(&mut body, "%rd_bias", "p_bias");
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_eps".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_eps".into()), offset: 0 } }));
    if table_folded {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_wrows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_weight_rows".into()), offset: 0 } }));
    }
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_cols"), imm(0)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_ms".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
    // Slot 0 holds `scores` -> `shares` in place; slot 1 caches `p_starts[0..n_src]` once per CTA;
    // backward slots 2..7 hold `inv`, `dot`, `dsh` (retired into `d_score`), `dv` (`d_starts_row`), `al`, `bt`.
    body.emit(Line::scalar(Alu::AddU32, "%r_sc_base", [vreg_op("%r_smem_base"), imm(shares_smem_off as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sh_base", [vreg_op("%r_sc_base")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_st_base", [vreg_op("%r_sc_base"), imm((n_src * 4) as u64)]));
    if opts.backward {
        body.emit(Line::scalar(Alu::AddU32, "%r_inv_base", [vreg_op("%r_sc_base"), imm((2 * n_src * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dot_base", [vreg_op("%r_sc_base"), imm((3 * n_src * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dsh_base", [vreg_op("%r_sc_base"), imm((4 * n_src * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dv_base", [vreg_op("%r_sc_base"), imm((5 * n_src * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_al_base", [vreg_op("%r_sc_base"), imm((6 * n_src * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bt_base", [vreg_op("%r_sc_base"), imm((7 * n_src * 4) as u64)]));
    }
    if table_folded {
        body.emit(Line::scalar(Alu::AddU32, "%r_w_base", [vreg_op("%r_smem_base"), imm(layout.w_off as u64)]));
        if opts.want_dweights {
            body.emit(Line::scalar(Alu::AddU32, "%r_dw_base", [vreg_op("%r_smem_base"), imm(layout.dw_off as u64)]));
        }
        if layout.q_stage_cols > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_q_base", [vreg_op("%r_smem_base"), imm(layout.q_stage_off as u64)]));
        }
    }
    // Stage `p_starts[0..n_src]` into SMEM once per CTA, eliminating `n_src * cols` global reloads.
    emit_load_global_ptr(&mut body, "%rd_base", "p_starts");
    body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_st_ld".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
    body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_st_sync".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_s"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_st_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(stride as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_st_ld".into() }));
    body.emit(Line::Label("L_st_sync".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    body.emit(Line::scalar(Alu::CvtF32U32, "%f_cols", [vreg_op("%r_cols")]));
    if spec.scaled {
        if spec.accurate {
            body.emit(Line::scalar(Alu::SqrtF32, "%f_tmp", [vreg_op("%f_cols")]));
            body.emit(Line::scalar(Alu::DivF32, "%f_fac", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_tmp")]));
        } else {
            body.emit(Line::scalar(Alu::RsqrtFtzF32, "%f_fac", [vreg_op("%f_cols")]));
        }
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_fac", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_cols64", [vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_d_bytes", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_df_bytes", [vreg_op("%r_cols"), imm(4)]));

    // CTA-uniform `vlen = 4` alignment guard checked once against `%rd_df_bytes` (enforcing
    // `cols % 4 == 0` so every row/source stride preserves alignment) and every active tensor base.
    body.emit(Line::scalar(Alu::OrB64, "%rd_or_ptrs", [vreg_op("%rd_df_bytes"), vreg_op("%rd_q")]));
    if is_anchored {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_bias", 16);
    }
    let or_param_ptr = |body: &mut Vec<Line>, param: &str, align: u32| {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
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
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_align", [vreg_op("%rd_or_ptrs")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_align", [vreg_op("%r_align"), imm(15)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_vec", [vreg_op("%r_align"), imm(0)]));

    if persistent {
        // Persistent CTAs zero their own `[r, D]` and `[r, n * D]` partial slices before looping
        // rows so even CTAs with `ctaid.x >= rows` leave clean deterministic zeros.
        let emit_zero_f32_slice = |body: &mut Vec<Line>, tag: &str, base_reg: &str, elems_reg: &str| {
            body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: format!("L_{tag}_s") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_zi", [vreg_op("%r_tid"), imm(4)]));
            body.emit(Line::Label(format!("L_{tag}_v")));
            body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_zi"), vreg_op(elems_reg)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_e") }));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_tmp", [vreg_op("%rd_zi"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base_reg), vreg_op("%rd_tmp")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp"), vreg_op("%f_tmp"), vreg_op("%f_tmp"), vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_zi", [vreg_op("%rd_zi"), imm(vstride_cols as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_v") }));
            body.emit(Line::Label(format!("L_{tag}_s")));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_zi", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_zi"), vreg_op(elems_reg)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_e") }));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_tmp", [vreg_op("%rd_zi"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base_reg), vreg_op("%rd_tmp")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_zi", [vreg_op("%rd_zi"), imm(stride as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}") }));
            body.emit(Line::Label(format!("L_{tag}_e")));
        };
        body.emit(Line::scalar(Alu::MovU32, "%r_cta", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_nctas", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_qtbl_el", [vreg_op("%r_cols"), imm(r as u64)]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_qtbl_bytes", [vreg_op("%rd_qtbl_el"), imm(2)]));
        emit_load_global_ptr(&mut body, "%rd_base", "p_dquery");
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_cta")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_qtbl_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dq_cta", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
        emit_zero_f32_slice(&mut body, "zq", "%rd_dq_cta", "%rd_qtbl_el");
        if is_anchored {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_btbl_el", [vreg_op("%rd_qtbl_el"), imm(n_src as u64)]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_btbl_bytes", [vreg_op("%rd_btbl_el"), imm(2)]));
            emit_load_global_ptr(&mut body, "%rd_base", "p_dbias");
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_cta")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_btbl_bytes")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_db_cta", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
            emit_zero_f32_slice(&mut body, "zb", "%rd_db_cta", "%rd_btbl_el");
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    if table_folded {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_wrows"), imm(0)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_oob", [vreg_op("%r_wrows"), vreg_op("%r_rows")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::DivU32, "%r_per", [vreg_op("%r_rows"), vreg_op("%r_wrows")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_per"), imm(0)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    }
    if persistent {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_row64", [vreg_op("%r_cta")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_rows64", [vreg_op("%r_rows")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_nctas64", [vreg_op("%r_nctas")]));
        body.emit(Line::Label("L_row_loop".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_oob", [vreg_op("%rd_row64"), vreg_op("%rd_rows64")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_row", [vreg_op("%rd_row64")]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    }

    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row_off", [vreg_op("%rd_row_el"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_row_f_off", [vreg_op("%rd_row_el"), imm(2)]));
    if explicit_n > 0 {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_src_off", [vreg_op("%rd_row_off"), imm(explicit_n as u64)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_sources".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_src_row", [vreg_op("%rd_base"), vreg_op("%rd_src_off")]));
    }
    if !table_folded {
        body.emit(Line::scalar(Alu::AddU64, "%rd_q_row", [vreg_op("%rd_q"), vreg_op("%rd_row_f_off")]));
        if is_anchored {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_row_f_off"), imm(n_src as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_bias_row", [vreg_op("%rd_bias"), vreg_op("%rd_tmp")]));
        }
    }
    if has_state {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_state".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_state_row", [vreg_op("%rd_base"), vreg_op("%rd_row_off")]));
    }
    if opts.last_partial {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_anchor".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_anch_row", [vreg_op("%rd_base"), vreg_op("%rd_row_off")]));
    }
    if !opts.backward {
        let out_row_off = if spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_out_row", [vreg_op("%rd_base"), vreg_op(out_row_off)]));
        if opts.emit_stream {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_stream_out".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_strout_row", [vreg_op("%rd_base"), vreg_op(out_row_off)]));
        }
    } else {
        let dout_row_off = if spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dout".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dout_row", [vreg_op("%rd_base"), vreg_op(dout_row_off)]));
        if opts.emit_stream {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dstream".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dstr_row", [vreg_op("%rd_base"), vreg_op(dout_row_off)]));
        }
    }

    // Table-folded setup: collaboratively load `p_weights[w_row, 0..r]` into affine SMEM
    // `%r_w_base[k]` (so every SMEM access is data-independent affine while zero knots are skipped
    // uniformly across the CTA before any global table access), and optionally stage `q[0..cols]`.
    let emit_table_fold_4 = |body: &mut Vec<Line>,
                             tag: &str,
                             tbl_base: &str,
                             dsts: &[&str; 4],
                             by_source: bool,
                             vec_mode: bool| {
        for &dr in dsts {
            body.emit(Line::scalar(Alu::MovF32, dr, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_f4l")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_k"), imm(r as u64)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: format!("L_{tag}_f4dn") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_w_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kw".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpEqF32, "%p_nz", [vreg_op("%f_kw"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_nz", false, Typed::Bra { target: format!("L_{tag}_f4sk") }));
        if by_source {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_ks", [vreg_op("%r_k"), imm(n_src as u64), vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_ks")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_k")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(tbl_base), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_fcoff")]));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_f4"));
        for (&dr, &tr) in dsts.iter().zip(&T_VEC) {
            body.emit(Line::scalar(Alu::FmaF32, &dr, [vreg_op("%f_kw"), vreg_op(tr), vreg_op(&dr)]));
        }
        body.emit(Line::Label(format!("L_{tag}_f4sk")));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_f4l") }));
        body.emit(Line::Label(format!("L_{tag}_f4dn")));
    };
    let emit_inline_fold_q_4 = |body: &mut Vec<Line>, tag: &str, vec_mode: bool| {
        emit_table_fold_4(body, &format!("{tag}_q"), "%rd_q", &Q_VEC, false, vec_mode);
    };
    if table_folded {
        body.emit(Line::scalar(Alu::DivU32, "%r_wrow", [vreg_op("%r_row"), vreg_op("%r_per")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_weights".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_wrow"), imm((r * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_base", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_w_load".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_k"), imm(r as u64)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: "L_w_sync".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_k"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_kw".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_w_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_kw")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_w_load".into() }));
        body.emit(Line::Label("L_w_sync".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        if layout.q_stage_cols > 0 {
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_stq", [vreg_op("%r_cols"), imm(layout.q_stage_cols as u64)]));
            body.emit(Line::guarded("%p_stq", true, Typed::Bra { target: "L_qst_sync".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_col64", [vreg_op("%r_tid"), imm(4)]));
            body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_qst_s".into() }));
            for vec_mode in [true, false] {
                let m = if vec_mode { "v" } else { "s" };
                body.emit(Line::Label(format!("L_qst_{m}")));
                body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col64"), vreg_op("%rd_cols64")]));
                body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_qst_sync".into() }));
                if !vec_mode {
                    emit_lane_preds(&mut body);
                }
                body.emit(Line::scalar(Alu::ShlB64, "%rd_fcoff", [vreg_op("%rd_col64"), imm(2)]));
                emit_inline_fold_q_4(&mut body, &format!("qst_{m}"), vec_mode);
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_off", [vreg_op("%rd_fcoff")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_off")]));
                if vec_mode {
                    emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &Q_VEC, ReductionIoDType::F32);
                } else {
                    for (e, &qr) in Q_VEC.iter().enumerate() {
                        body.emit(Line::guarded(&format!("%p_l{e}"), false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&qr)], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (e * 4) as i64 } }));
                    }
                }
                body.emit(Line::scalar(Alu::AddU64, "%rd_col64", [vreg_op("%rd_col64"), imm(vstride_cols as u64)]));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_qst_{m}") }));
            }
            body.emit(Line::Label("L_qst_sync".into()));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
    }

    let emit_load_q_4 = |body: &mut Vec<Line>, tag: &str, vec_mode: bool| {
        if !table_folded {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_q_row"), vreg_op("%rd_fcoff")]));
            emit_load_4_mode(body, &Q_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_q"));
        } else if layout.q_stage_cols > 0 {
            body.emit(Line::guarded("%p_stq", true, Typed::Bra { target: format!("L_{tag}_q4inl") }));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_off", [vreg_op("%rd_fcoff")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_off")]));
            if vec_mode {
                emit_v4_smem_load_to_f32(body, &Q_VEC, "%r_saddr", ReductionIoDType::F32);
            } else {
                for (e, &qr) in Q_VEC.iter().enumerate() {
                    body.emit(Line::scalar(Alu::MovF32, qr, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    body.emit(Line::guarded(&format!("%p_l{e}"), false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![qr.to_string().into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (e * 4) as i64 } }));
                }
            }
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_q4done") }));
            body.emit(Line::Label(format!("L_{tag}_q4inl")));
            emit_inline_fold_q_4(body, tag, vec_mode);
            body.emit(Line::Label(format!("L_{tag}_q4done")));
        } else {
            emit_inline_fold_q_4(body, tag, vec_mode);
        }
    };

    let emit_load_bias_4 = |body: &mut Vec<Line>, dsts: &[&str; 4], tag: &str, vec_mode: bool| {
        if !table_folded {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_bias_row"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_fcoff")]));
            emit_load_4_mode(body, dsts, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_b"));
        } else {
            emit_table_fold_4(body, &format!("{tag}_b"), "%rd_bias", dsts, true, vec_mode);
        }
    };

    // Helper: load source `%r_s` into 4-lane `V_VEC`, forming `Partial(state, anchor)` on the fly
    // for `s == n_src - 1` when `opts.last_partial` is set.
    let emit_load_source_4 = |body: &mut Vec<Line>, tag: &str, vec_mode: bool| {
        let emit_part_4 = |body: &mut Vec<Line>| {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_state_row"), vreg_op("%rd_coff")]));
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_st"));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_anch_row"), vreg_op("%rd_coff")]));
            emit_load_4_mode(body, &T_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_an"));
            for (&vr, &tr) in V_VEC.iter().zip(&T_VEC) {
                body.emit(Line::scalar(Alu::SubF32, &vr, [vreg_op(&vr), vreg_op(tr)]));
                emit_round_to_io_f32(body, vr, spec.io_dtype);
            }
        };
        if !opts.last_partial {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_s_off", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_src_row"), vreg_op("%rd_s_off")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_src"));
        } else if explicit_n == 0 {
            emit_part_4(body);
        } else {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_last", [vreg_op("%r_s"), imm((n_src - 1) as u64)]));
            body.emit(Line::guarded("%p_last", false, Typed::Bra { target: format!("L_{tag}_vpart") }));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_s_off", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_src_row"), vreg_op("%rd_s_off")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_src"));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_vdone") }));
            body.emit(Line::Label(format!("L_{tag}_vpart")));
            emit_part_4(body);
            body.emit(Line::Label(format!("L_{tag}_vdone")));
        }
    };

    // Pass 1: chunk sources in register-budgeted groups of `pass1_batch` so `query`,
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
    body.emit(Line::scalar(Alu::MovU32, "%r_sbase", [imm(0)]));
    if multi_chunks {
        body.emit(Line::Label("L_ms_p1".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_sbase"), imm(n_src as u64)]));
        body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_ms_sh".into() }));
    }
    for b in 0..pass1_batch {
        for m in 0..m_acc {
            body.emit(Line::scalar(Alu::MovF32, &pa_reg(b, m), [ins::Operand::Imm(ins::Imm::F32(0))]));
        }
        if opts.backward {
            if b == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_sbase")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_sbase"), imm(b as u64)]));
            }
            if b > 0 && !exact_chunks {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_s", [vreg_op("%r_s"), imm(0), vreg_op("%p_sd")]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_st_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_pom{b}").into()], addr: ins::Addr::from("%r_saddr") }));
        }
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_col64", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_ms_c1s".into() }));
    for vec_mode in [true, false] {
        let m = if vec_mode { "v" } else { "s" };
        let tag = format!("p1_{m}");
        body.emit(Line::Label(format!("L_ms_c1{m}")));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col64"), vreg_op("%rd_cols64")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ms_c1e".into() }));
        if !vec_mode {
            emit_lane_preds(&mut body);
        }
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_coff", [vreg_op("%rd_col64"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_fcoff", [vreg_op("%rd_col64"), imm(2)]));
        emit_load_q_4(&mut body, &tag, vec_mode);
        if opts.backward {
            let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dout_row"), vreg_op(do_off)]));
            emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("{tag}_do"));
            if opts.emit_stream {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dstr_row"), vreg_op(do_off)]));
                emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", out_dt, vec_mode, &format!("{tag}_ds"));
            }
        }
        for b in 0..pass1_batch {
            if b == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_sbase")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_sbase"), imm(b as u64)]));
                if !exact_chunks {
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
                    body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: format!("L_ms_c1{m}_b{b}e") }));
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
                let guard = (!vec_mode).then(|| ins::Guard { pred: format!("%p_l{e}").into(), negated: false });
                let vr = V_VEC[e];
                let qr = Q_VEC[e];
                body.emit_all([
                    Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::FmaF32, dst: a_sq.to_string().into(), srcs: vec![vreg_op(&vr), vreg_op(&vr), vreg_op(&a_sq)] } },
                    Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::FmaF32, dst: a_dot.to_string().into(), srcs: vec![vreg_op(&vr), vreg_op(&qr), vreg_op(&a_dot)] } },
                ]);
                if let Some(idv) = idx_dv {
                    let a_dv = pa_reg(b, idv);
                    let dor = A0_VEC[e];
                    body.emit_all([
                        Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::MulF32, dst: "%f_tmp".into(), srcs: vec![vreg_op(&dor), vreg_op(&vr)] } },
                        Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::AddF32, dst: a_dv.to_string().into(), srcs: vec![vreg_op(&a_dv), vreg_op("%f_tmp")] } },
                    ]);
                }
                if let Some(idsh) = idx_dsh {
                    let a_dsh = pa_reg(b, idsh);
                    let bsr = BS_VEC[e];
                    body.emit_all([
                        Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::AddF32, dst: "%f_bs".into(), srcs: vec![vreg_op(&format!("%f_pom{b}")), vreg_op(&bsr)] } },
                        Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::FmaF32, dst: a_dsh.to_string().into(), srcs: vec![vreg_op("%f_tmp"), vreg_op("%f_bs"), vreg_op(&a_dsh)] } },
                    ]);
                }
                if let Some(idsd) = idx_dsd {
                    let a_dsd = pa_reg(b, idsd);
                    let dsr = A1_VEC[e];
                    body.emit(Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::FmaF32, dst: a_dsd.to_string().into(), srcs: vec![vreg_op(&dsr), vreg_op(&vr), vreg_op(&a_dsd)] } });
                }
            }
            if b > 0 && !exact_chunks {
                body.emit(Line::Label(format!("L_ms_c1{m}_b{b}e")));
            }
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_col64", [vreg_op("%rd_col64"), imm(vstride_cols as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_ms_c1{m}") }));
    }
    body.emit(Line::Label("L_ms_c1e".into()));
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
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_ms_sn".into() }));
    for b in 0..pass1_batch {
        if b == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_sbase")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_sbase"), imm(b as u64)]));
            if !exact_chunks {
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
                body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_ms_sn".into() }));
            }
        }
        let r_sq = pa_reg(b, 0);
        let r_dot = pa_reg(b, 1);
        if spec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_tmp", [vreg_op(&r_sq), vreg_op("%f_cols")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_eps")]));
            body.emit(Line::scalar(Alu::SqrtF32, "%f_tmp", [vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::DivF32, "%f_inv", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_tmp")]));
        } else {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [vreg_op("%f_cols")]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_tmp", [vreg_op(&r_sq), vreg_op("%f_tmp"), vreg_op("%f_eps")]));
            body.emit(Line::scalar(Alu::RsqrtFtzF32, "%f_inv", [vreg_op("%f_tmp")]));
        }
        body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op(&r_dot), vreg_op("%f_inv")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), vreg_op("%f_fac")]));
        if spec.has_known {
            emit_load_global_ptr(&mut body, "%rd_base", "p_known");
            if !table_folded {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((n_src * 4) as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_s"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tmp"), vreg_op("%rd_ptr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::AddF32, "%f_sc", [vreg_op("%f_sc"), vreg_op("%f_tmp")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
                body.emit(Line::Label(format!("L_kn_l_{b}")));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_k"), imm(r as u64)]));
                body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: format!("L_kn_e_{b}") }));
                body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_k"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_w_base"), vreg_op("%r_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kw".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::SetpEqF32, "%p_nz", [vreg_op("%f_kw"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::guarded("%p_nz", false, Typed::Bra { target: format!("L_kn_sk_{b}") }));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_ks", [vreg_op("%r_k"), imm(n_src as u64), vreg_op("%r_s")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_ks"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::FmaF32, "%f_sc", [vreg_op("%f_kw"), vreg_op("%f_tmp"), vreg_op("%f_sc")]));
                body.emit(Line::Label(format!("L_kn_sk_{b}")));
                body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_kn_l_{b}") }));
                body.emit(Line::Label(format!("L_kn_e_{b}")));
            }
        }
        if spec.has_valid {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_valid".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_s"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::SetpGtF32, "%p_vld", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_vld")]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sc_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sc")], addr: ins::Addr::from("%r_saddr") }));
        if let Some(idv) = idx_dv {
            let r_dv = pa_reg(b, idv);
            let r_dsh = idx_dsh.map_or_else(|| r_dv.clone(), |i| pa_reg(b, i));
            let mut store = |base, value: &str| {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(base), vreg_op("%r_off")]));
                body.emit(Line::instruction(Typed::Store {
                    space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(value)], addr: "%r_saddr".into(),
                }));
            };
            store("%r_inv_base", "%f_inv");
            store("%r_dot_base", &r_dot);
            store("%r_dv_base", &r_dv);
            store("%r_dsh_base", &r_dsh);
            if let Some(idsd) = idx_dsd { store("%r_bt_base", &pa_reg(b, idsd)); }
        }
    }
    body.emit(Line::Label("L_ms_sn".into()));
    if multi_chunks {
        if plan.warps_per_block > 1 {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_sbase", [vreg_op("%r_sbase"), imm(pass1_batch as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_ms_p1".into() }));
    }

    // Thread 0 computes softmax / anchored `n_valid * softmax` shares into `%r_sh_base[0..N]`
    // (and backward softmax VJP + d_known + d_starts_row + alpha/beta into SMEM).
    body.emit(Line::Label("L_ms_sh".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_ms_p2".into() }));
    body.emit(Line::scalar(Alu::MovF32, "%f_max", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
    body.emit(Line::Label("L_shm".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
    body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_shme".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sc_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::MaxF32, "%f_max", [vreg_op("%f_max"), vreg_op("%f_sc")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_shm".into() }));
    body.emit(Line::Label("L_shme".into()));
    let ex2 = Alu::ex2(spec.accurate);
    body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_vcnt", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
    body.emit(Line::Label("L_she".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
    body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_shee".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sc_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
    emit_shifted_exp(&mut body, ex2, "%f_sc", "%f_sc", "%f_max", "%f_sc");
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sc")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_sc")]));
    if is_anchored {
        if spec.has_valid {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_valid".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_s"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::SetpGtF32, "%p_vld", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_vld")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_vcnt", [vreg_op("%f_vcnt"), vreg_op("%f_tmp")]));
        } else {
            body.emit(Line::scalar(Alu::AddF32, "%f_vcnt", [vreg_op("%f_vcnt"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_she".into() }));
    body.emit(Line::Label("L_shee".into()));
    if is_anchored {
        // Preserve exact unit shares at equal scores (`total == count`)
        // so fast reciprocal rounding cannot create non-zero departure.
        body.emit(Line::scalar(Alu::SetpEqF32, "%p_vld", [vreg_op("%f_sum"), vreg_op("%f_vcnt")]));
        if spec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_scale", [vreg_op("%f_vcnt"), vreg_op("%f_sum")]));
        } else {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [vreg_op("%f_sum")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_scale", [vreg_op("%f_vcnt"), vreg_op("%f_tmp")]));
        }
        body.emit(Line::scalar(Alu::SelpF32, "%f_scale", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_scale"), vreg_op("%p_vld")]));
    } else if spec.accurate {
        body.emit(Line::scalar(Alu::DivF32, "%f_scale", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sum")]));
    } else {
        body.emit(Line::scalar(Alu::RcpFtzF32, "%f_scale", [vreg_op("%f_sum")]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
    body.emit(Line::Label("L_shn".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
    body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_shne".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), vreg_op("%f_scale")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sc")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_shn".into() }));
    body.emit(Line::Label("L_shne".into()));

    if opts.backward {
        // bar = sum_s share_s * dsh_s (/ vcnt if anchored)
        body.emit(Line::scalar(Alu::MovF32, "%f_bar", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
        body.emit(Line::Label("L_bbar".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
        body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_bbare".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dsh_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dsh".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::FmaF32, "%f_bar", [vreg_op("%f_sc"), vreg_op("%f_dsh"), vreg_op("%f_bar")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bbar".into() }));
        body.emit(Line::Label("L_bbare".into()));
        if is_anchored {
            if spec.accurate {
                body.emit(Line::scalar(Alu::DivF32, "%f_bar", [vreg_op("%f_bar"), vreg_op("%f_vcnt")]));
            } else {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [vreg_op("%f_vcnt")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_bar", [vreg_op("%f_bar"), vreg_op("%f_tmp")]));
            }
        }
        // Per-source d_score, d_known, d_starts_row, alpha, beta (staged in dead SMEM slots so
        // Pass 2 writes `p_dstarts` / `p_dknown` coalesced across threads after `L_ms_p2`).
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
        body.emit(Line::Label("L_bprep".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
        body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_ms_p2".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dsh_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dsh".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dv_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dv".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_inv_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_inv".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dot_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dot".into()], addr: ins::Addr::from("%r_saddr") }));
        // d_score_s = share_s * (dsh_s - bar)
        body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_dsh"), vreg_op("%f_bar")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_dsc", [vreg_op("%f_sc"), vreg_op("%f_tmp")]));
        if spec.has_known {
            // Reuse retired `dsh` slot in SMEM (`%r_dsh_base`) for coalesced `p_dknown` write and
            // `d_weights += d_score @ known.T` without clobbering live `shares` in slot 0.
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dsh_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dsc")], addr: ins::Addr::from("%r_saddr") }));
        }
        // d_starts_row[r, s] staged into dead `dv` slot in SMEM after `%f_dv` was read above.
        if is_anchored {
            body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_dv")]));
        } else {
            body.emit(Line::scalar(Alu::NegF32, "%f_tmp", [vreg_op("%f_dv")]));
        }
        if opts.emit_stream {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_bt_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dsd".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_dsd")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dv_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        // alpha_s = d_score_s * fac * inv_s; beta_s = -(alpha_s * dot_s * inv_s^2) / cols
        body.emit(Line::scalar(Alu::MulF32, "%f_al", [vreg_op("%f_dsc"), vreg_op("%f_fac")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_al", [vreg_op("%f_al"), vreg_op("%f_inv")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_al_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_al")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MulF32, "%f_bt", [vreg_op("%f_al"), vreg_op("%f_dot")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_bt", [vreg_op("%f_bt"), vreg_op("%f_inv")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_bt", [vreg_op("%f_bt"), vreg_op("%f_inv")]));
        if spec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_bt", [vreg_op("%f_bt"), vreg_op("%f_cols")]));
        } else {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_tmp", [vreg_op("%f_cols")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_bt", [vreg_op("%f_bt"), vreg_op("%f_tmp")]));
        }
        body.emit(Line::scalar(Alu::NegF32, "%f_bt", [vreg_op("%f_bt")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_bt_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_bt")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bprep".into() }));
    }

    // Pass 2: forward combination OR backward per-column cotangents (+ sparse table partials & d_weights).
    body.emit(Line::Label("L_ms_p2".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    if opts.backward {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((n_src * 4) as u64)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dstarts".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dst_row", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
        if spec.has_known {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dknown".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dkn_row", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_bst".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
        body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: "L_bste".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dv_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_s"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dst_row"), vreg_op("%rd_ptr")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
        if spec.has_known {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dsh_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dsc".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_s"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dkn_row"), vreg_op("%rd_ptr")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dsc")], addr: ins::Addr::from("%rd_ptr") }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_bst".into() }));
        body.emit(Line::Label("L_bste".into()));
        if explicit_n > 0 {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dsources".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dsrc_row", [vreg_op("%rd_base"), vreg_op("%rd_src_off")]));
        }
        if !table_folded {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dquery".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dq_row", [vreg_op("%rd_base"), vreg_op("%rd_row_f_off")]));
            if is_anchored {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dbias".into()), offset: 0 } }));
                body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_row_f_off"), imm(n_src as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_dbias_row", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
            }
        }
        if has_state {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dstate".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dstate_row", [vreg_op("%rd_base"), vreg_op("%rd_row_off")]));
        }
        if opts.last_partial {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_danchor".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_danch_row", [vreg_op("%rd_base"), vreg_op("%rd_row_off")]));
        }
    }
    if opts.want_dweights {
        let k_tile = layout.dw_k_tile;
        body.emit(Line::scalar(Alu::MulLoU32, "%r_dw_tbase", [vreg_op("%r_tid"), imm((k_tile * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dw_tbase", [vreg_op("%r_dw_base"), vreg_op("%r_dw_tbase")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label("L_dwz0".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_k"), imm(k_tile as u64)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: "L_dwz0e".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dw_tbase"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_dwz0".into() }));
        body.emit(Line::Label("L_dwz0e".into()));
    }
    // Pass 2: shared 4-lane forward combination OR backward per-column cotangents (+ sparse table
    // partials & `d_weights`), run with coalesced vector I/O when `%p_vec` holds and `%p_l0..3`-guarded
    // scalar I/O otherwise so every output and `d_weights` reduction is bit-exact across alignment.
    let emit_dw_accum_4 = |body: &mut Vec<Line>,
                           tag: &str,
                           tbl_base: &str,
                           k0_reg: Option<&str>,
                           len_expr: &str,
                           vals: &[&str; 4],
                           by_source: bool,
                           vec_mode: bool| {
        let idx_reg = if k0_reg.is_some() { "%r_j" } else { "%r_k" };
        body.emit(Line::scalar(Alu::MovU32, idx_reg, [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_dw4")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op(idx_reg), vreg_op(len_expr)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: format!("L_{tag}_dw4e") }));
        if let Some(k0) = k0_reg {
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op(k0), vreg_op("%r_j")]));
        }
        if by_source {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_ks", [vreg_op("%r_k"), imm(n_src as u64), vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_ks")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_k")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(tbl_base), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_fcoff")]));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_dw"));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op(idx_reg), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dw_tbase"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kw".into()], addr: ins::Addr::from("%r_saddr") }));
        for (e, (&vr, &tr)) in vals.iter().zip(&T_VEC).enumerate() {
            let guard = (!vec_mode).then(|| ins::Guard { pred: format!("%p_l{e}").into(), negated: false });
            body.emit(Line::Op { guard: guard.clone(), inst: Typed::Scalar { op: Alu::FmaF32, dst: "%f_kw".into(), srcs: vec![vreg_op(&vr), vreg_op(tr), vreg_op("%f_kw")] } });
        }
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_kw")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, idx_reg, [vreg_op(idx_reg), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_dw4") }));
        body.emit(Line::Label(format!("L_{tag}_dw4e")));
    };
    let emit_sparse_accum_4 = |body: &mut Vec<Line>,
                               tag: &str,
                               cta_base: &str,
                               tbl_base: &str,
                               vals: &[&str; 4],
                               by_source: bool,
                               vec_mode: bool| {
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}_sp4")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_k"), imm(r as u64)]));
        body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: format!("L_{tag}_sp4e") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_w_base"), vreg_op("%r_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kw".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpEqF32, "%p_nz", [vreg_op("%f_kw"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_nz", false, Typed::Bra { target: format!("L_{tag}_sp4k") }));
        if by_source {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_ks", [vreg_op("%r_k"), imm(n_src as u64), vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_ks")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_k")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(cta_base), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_fcoff")]));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_spl"));
        for (&tr, &vr) in T_VEC.iter().zip(vals) {
            body.emit(Line::scalar(Alu::FmaF32, tr, [vreg_op("%f_kw"), vreg_op(&vr), vreg_op(tr)]));
        }
        emit_store_4_mode(body, "%rd_ptr", &T_VEC, ReductionIoDType::F32, vec_mode, &format!("{tag}_sps"));
        body.emit(Line::Label(format!("L_{tag}_sp4k")));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_sp4") }));
        body.emit(Line::Label(format!("L_{tag}_sp4e")));
        if opts.want_dweights {
            let k_tile = layout.dw_k_tile.to_string();
            emit_dw_accum_4(body, tag, tbl_base, None, &k_tile, vals, by_source, vec_mode);
        }
    };

    body.emit(Line::scalar(Alu::MulWideU32, "%rd_col64", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_ms_c2s".into() }));
    for vec_mode in [true, false] {
        let m = if vec_mode { "v" } else { "s" };
        body.emit(Line::Label(format!("L_ms_c2{m}")));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col64"), vreg_op("%rd_cols64")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ms_c2e".into() }));
        if !vec_mode {
            emit_lane_preds(&mut body);
        }
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_coff", [vreg_op("%rd_col64"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_fcoff", [vreg_op("%rd_col64"), imm(2)]));
        if !opts.backward {
            for &ar in &A0_VEC {
                body.emit(Line::scalar(Alu::MovF32, ar, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            if opts.emit_stream {
                for &ar in &A1_VEC {
                    body.emit(Line::scalar(Alu::MovF32, ar, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
            }
            body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
            body.emit(Line::Label(format!("L_ms_s2{m}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
            body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: format!("L_ms_s2{m}e") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_st_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_om".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_load_source_4(&mut body, &format!("p2_{m}"), vec_mode);
            if is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &format!("f2_{m}"), vec_mode);
                for e in 0..4usize {
                    body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_om"), vreg_op(&BS_VEC[e])]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_sc"), vreg_op("%f_tmp")]));
                    body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_om")]));
                    body.emit(Line::scalar(Alu::FmaF32, &A0_VEC[e], [vreg_op("%f_tmp"), vreg_op(&V_VEC[e]), vreg_op(&A0_VEC[e])]));
                }
            } else {
                body.emit(Line::scalar(Alu::SubF32, "%f_sc", [vreg_op("%f_sc"), vreg_op("%f_om")]));
                for (&ar, &vr) in A0_VEC.iter().zip(&V_VEC) {
                    body.emit(Line::scalar(Alu::FmaF32, &ar, [vreg_op("%f_sc"), vreg_op(&vr), vreg_op(&ar)]));
                }
            }
            if opts.emit_stream {
                for (&ar, &vr) in A1_VEC.iter().zip(&V_VEC) {
                    body.emit(Line::scalar(Alu::FmaF32, &ar, [vreg_op("%f_om"), vreg_op(&vr), vreg_op(&ar)]));
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_ms_s2{m}") }));
            body.emit(Line::Label(format!("L_ms_s2{m}e")));
            if spec.shifted {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_state_row"), vreg_op("%rd_coff")]));
                emit_load_4_mode(&mut body, &T_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("f2st_{m}"));
                for (&ar, &tr) in A0_VEC.iter().zip(&T_VEC) {
                    body.emit(Line::scalar(Alu::AddF32, &ar, [vreg_op(&ar), vreg_op(tr)]));
                }
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_coff")]));
            } else {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_fcoff")]));
            }
            emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, out_dt, vec_mode, &format!("f2out_{m}"));
            if opts.emit_stream {
                let strout_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_strout_row"), vreg_op(strout_off)]));
                emit_store_4_mode(&mut body, "%rd_ptr", &A1_VEC, out_dt, vec_mode, &format!("f2str_{m}"));
            }
        } else {
            let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dout_row"), vreg_op(do_off)]));
            emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("b2do_{m}"));
            emit_load_q_4(&mut body, &format!("b2_{m}"), vec_mode);
            if opts.emit_stream {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dstr_row"), vreg_op(do_off)]));
                emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", out_dt, vec_mode, &format!("b2ds_{m}"));
            }
            for &dr in &DQ_VEC {
                body.emit(Line::scalar(Alu::MovF32, dr, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
            body.emit(Line::Label(format!("L_ms_b2{m}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
            body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: format!("L_ms_b2{m}e") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_al_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_al".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_bt_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_bt".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_st_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_om".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_load_source_4(&mut body, &format!("b2_{m}"), vec_mode);
            if is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &format!("b2_{m}"), vec_mode);
                for e in 0..4usize {
                    let bsr = BS_VEC[e];
                    body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_om"), vreg_op(&bsr)]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_sc"), vreg_op("%f_tmp")]));
                    body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_om")]));
                    body.emit(Line::scalar(Alu::MulF32, &bsr, [vreg_op(&A0_VEC[e]), vreg_op("%f_tmp")]));
                }
            } else {
                body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_sc"), vreg_op("%f_om")]));
                for (&bsr, &dor) in BS_VEC.iter().zip(&A0_VEC) {
                    body.emit(Line::scalar(Alu::MulF32, &bsr, [vreg_op(&dor), vreg_op("%f_tmp")]));
                }
            }
            for e in 0..4usize {
                let bsr = BS_VEC[e];
                body.emit(Line::scalar(Alu::FmaF32, &bsr, [vreg_op("%f_al"), vreg_op(&Q_VEC[e]), vreg_op(&bsr)]));
                body.emit(Line::scalar(Alu::FmaF32, &bsr, [vreg_op("%f_bt"), vreg_op(&V_VEC[e]), vreg_op(&bsr)]));
                if opts.emit_stream {
                    body.emit(Line::scalar(Alu::FmaF32, &bsr, [vreg_op(&A1_VEC[e]), vreg_op("%f_om"), vreg_op(&bsr)]));
                }
                body.emit(Line::scalar(Alu::FmaF32, &DQ_VEC[e], [vreg_op("%f_al"), vreg_op(&V_VEC[e]), vreg_op(&DQ_VEC[e])]));
            }
            let emit_store_dv_part_4 = |body: &mut Vec<Line>| {
                if spec.shifted {
                    for e in 0..4usize {
                        body.emit(Line::scalar(Alu::AddF32, &T_VEC[e], [vreg_op(&A0_VEC[e]), vreg_op(&BS_VEC[e])]));
                    }
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dstate_row"), vreg_op("%rd_coff")]));
                    emit_store_4_mode(body, "%rd_ptr", &T_VEC, spec.io_dtype, vec_mode, &format!("b2pst_{m}"));
                } else {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dstate_row"), vreg_op("%rd_coff")]));
                    emit_store_4_mode(body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2pst_{m}"));
                }
                for (&tr, &bsr) in T_VEC.iter().zip(&BS_VEC) {
                    body.emit(Line::scalar(Alu::NegF32, tr, [vreg_op(&bsr)]));
                }
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_danch_row"), vreg_op("%rd_coff")]));
                emit_store_4_mode(body, "%rd_ptr", &T_VEC, spec.io_dtype, vec_mode, &format!("b2pan_{m}"));
            };
            if !opts.last_partial {
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_s")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_s_off", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dsrc_row"), vreg_op("%rd_s_off")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
                emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2src_{m}"));
            } else if explicit_n == 0 {
                emit_store_dv_part_4(&mut body);
            } else {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_last", [vreg_op("%r_s"), imm((n_src - 1) as u64)]));
                body.emit(Line::guarded("%p_last", false, Typed::Bra { target: format!("L_b2{m}_st_part") }));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_s")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_s_off", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dsrc_row"), vreg_op("%rd_s_off")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_coff")]));
                emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2src_{m}"));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_b2{m}_st_done") }));
                body.emit(Line::Label(format!("L_b2{m}_st_part")));
                emit_store_dv_part_4(&mut body);
                body.emit(Line::Label(format!("L_b2{m}_st_done")));
            }
            if is_anchored {
                // `BS_VEC` (`dv`) is dead after storing; reuse it for `d_bias_row = d_out * share_s * v_s`.
                for e in 0..4usize {
                    body.emit(Line::scalar(Alu::MulF32, &BS_VEC[e], [vreg_op(&A0_VEC[e]), vreg_op("%f_sc")]));
                    body.emit(Line::scalar(Alu::MulF32, &BS_VEC[e], [vreg_op(&BS_VEC[e]), vreg_op(&V_VEC[e])]));
                }
                if !table_folded {
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_s")]));
                    body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_df_bytes")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dbias_row"), vreg_op("%rd_tmp")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_fcoff")]));
                    emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, ReductionIoDType::F32, vec_mode, &format!("b2db_{m}"));
                } else {
                    emit_sparse_accum_4(&mut body, &format!("db_{m}"), "%rd_db_cta", "%rd_bias", &BS_VEC, true, vec_mode);
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_ms_b2{m}") }));
            body.emit(Line::Label(format!("L_ms_b2{m}e")));
            if spec.shifted && !opts.last_partial {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dstate_row"), vreg_op("%rd_coff")]));
                emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, spec.io_dtype, vec_mode, &format!("b2dst_{m}"));
            }
            if !table_folded {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dq_row"), vreg_op("%rd_fcoff")]));
                emit_store_4_mode(&mut body, "%rd_ptr", &DQ_VEC, ReductionIoDType::F32, vec_mode, &format!("b2dq_{m}"));
            } else {
                emit_sparse_accum_4(&mut body, &format!("dq_{m}"), "%rd_dq_cta", "%rd_q", &DQ_VEC, false, vec_mode);
            }
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_col64", [vreg_op("%rd_col64"), imm(vstride_cols as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_ms_c2{m}") }));
    }
    body.emit(Line::Label("L_ms_c2e".into()));

    if opts.want_dweights {
        let k_tile = layout.dw_k_tile;
        // Reduce `smem_dw[0..stride, k]` across threads for tile `[0, k_tile)`, add `d_score @ known.T`, store.
        let emit_reduce_dw_tile = |body: &mut Vec<Line>, tag: &str, k0_reg: &str, len_reg: &str| {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_{tag}_rk")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_j"), vreg_op(len_reg)]));
            body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: format!("L_{tag}_rke") }));
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_t", [imm(0)]));
            body.emit(Line::Label(format!("L_{tag}_rt")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_t"), imm(stride as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_rte") }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_t"), imm(k_tile as u64), vreg_op("%r_j")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dw_base"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_rt") }));
            body.emit(Line::Label(format!("L_{tag}_rte")));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op(k0_reg), vreg_op("%r_j")]));
            if spec.has_known {
                emit_load_global_ptr(body, "%rd_base", "p_known");
                body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
                body.emit(Line::Label(format!("L_{tag}_rkn")));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
                body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: format!("L_{tag}_rkne") }));
                body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dsh_base"), vreg_op("%r_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dsc".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_ks", [vreg_op("%r_k"), imm(n_src as u64), vreg_op("%r_s")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_ks"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op("%f_dsc"), vreg_op("%f_tmp"), vreg_op("%f_sum")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_rkn") }));
                body.emit(Line::Label(format!("L_{tag}_rkne")));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dweights".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_base", [vreg_op("%rd_base")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_row"), imm((r * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_base", [vreg_op("%rd_base"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_k"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_base"), vreg_op("%rd_ptr")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(stride as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_rk") }));
            body.emit(Line::Label(format!("L_{tag}_rke")));
        };
        body.emit(Line::scalar(Alu::MovU32, "%r_k0", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_klen", [imm(k_tile as u64)]));
        emit_reduce_dw_tile(&mut body, "dw0", "%r_k0", "%r_klen");
        if k_tile < r {
            body.emit(Line::scalar(Alu::MovU32, "%r_k0", [imm(k_tile as u64)]));
            body.emit(Line::Label("L_dwt_loop".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_k0"), imm(r as u64)]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_dwt_end".into() }));
            body.emit(Line::scalar(Alu::SubU32, "%r_klen", [imm(r as u64), vreg_op("%r_k0")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_klen", [vreg_op("%r_klen"), imm(k_tile as u64)]));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::Label("L_dwzt".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_jd", [vreg_op("%r_j"), vreg_op("%r_klen")]));
            body.emit(Line::guarded("%p_jd", false, Typed::Bra { target: "L_dwzte".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_j"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dw_tbase"), vreg_op("%r_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_dwzt".into() }));
            body.emit(Line::Label("L_dwzte".into()));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_col64", [vreg_op("%r_tid"), imm(4)]));
            body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_dwt_cs".into() }));
            for vec_mode in [true, false] {
                let m = if vec_mode { "v" } else { "s" };
                body.emit(Line::Label(format!("L_dwt_c{m}")));
                body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col64"), vreg_op("%rd_cols64")]));
                body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_dwt_ce".into() }));
                if !vec_mode {
                    emit_lane_preds(&mut body);
                }
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_coff", [vreg_op("%rd_col64"), imm(elem_bytes as u64)]));
                body.emit(Line::scalar(Alu::ShlB64, "%rd_fcoff", [vreg_op("%rd_col64"), imm(2)]));
                if is_anchored {
                    let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dout_row"), vreg_op(do_off)]));
                    emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("dwt_do_{m}"));
                }
                for &dr in &DQ_VEC {
                    body.emit(Line::scalar(Alu::MovF32, dr, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
                body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
                body.emit(Line::Label(format!("L_dwt_s{m}")));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_sd", [vreg_op("%r_s"), imm(n_src as u64)]));
                body.emit(Line::guarded("%p_sd", false, Typed::Bra { target: format!("L_dwt_s{m}e") }));
                body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_s"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_al_base"), vreg_op("%r_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_al".into()], addr: ins::Addr::from("%r_saddr") }));
                emit_load_source_4(&mut body, &format!("dwt_{m}"), vec_mode);
                for (&dr, &vr) in DQ_VEC.iter().zip(&V_VEC) {
                    body.emit(Line::scalar(Alu::FmaF32, &dr, [vreg_op("%f_al"), vreg_op(&vr), vreg_op(&dr)]));
                }
                if is_anchored {
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_sh_base"), vreg_op("%r_off")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sc".into()], addr: ins::Addr::from("%r_saddr") }));
                    for e in 0..4usize {
                        body.emit(Line::scalar(Alu::MulF32, &BS_VEC[e], [vreg_op(&A0_VEC[e]), vreg_op("%f_sc")]));
                        body.emit(Line::scalar(Alu::MulF32, &BS_VEC[e], [vreg_op(&BS_VEC[e]), vreg_op(&V_VEC[e])]));
                    }
                    emit_dw_accum_4(&mut body, &format!("dwt_b_{m}"), "%rd_bias", Some("%r_k0"), "%r_klen", &BS_VEC, true, vec_mode);
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_dwt_s{m}") }));
                body.emit(Line::Label(format!("L_dwt_s{m}e")));
                emit_dw_accum_4(&mut body, &format!("dwt_q_{m}"), "%rd_q", Some("%r_k0"), "%r_klen", &DQ_VEC, false, vec_mode);
                body.emit(Line::scalar(Alu::AddU64, "%rd_col64", [vreg_op("%rd_col64"), imm(vstride_cols as u64)]));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_dwt_c{m}") }));
            }
            body.emit(Line::Label("L_dwt_ce".into()));
            emit_reduce_dw_tile(&mut body, "dwt", "%r_k0", "%r_klen");
            body.emit(Line::scalar(Alu::AddU32, "%r_k0", [vreg_op("%r_k0"), imm(k_tile as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_dwt_loop".into() }));
            body.emit(Line::Label("L_dwt_end".into()));
        }
    }

    if persistent {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_row64", [vreg_op("%rd_row64"), vreg_op("%rd_nctas64")]));
        body.emit(Line::instruction(Typed::Bra { target: "L_row_loop".into() }));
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

    finalize_planned_row_kernel_turning(
        Emitter::MixedSources,
        facts,
        planned,
        kernel_name,
        Some("smem_ms".into()),
        reg_decls,
        body,
        0,
    )
}
