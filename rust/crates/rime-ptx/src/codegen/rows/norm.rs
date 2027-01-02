//! Unified Stage 4 Row Normalization emitter (Forward & Backward, `sm_80` through `sm_120a`),
//! lowered directly through `TiledProgram` (`RowReduceProgram` / `RowPersistentReduce`).

use super::hooked::{persistent_reduce_scratch, warp_partial_bytes, warp_row_elements};
use rime_schedule::ir::{LaunchVariant, ScalarDType};
use rime_schedule::tile_graph::{
    RowInputAxis, RowOutputKind, RowPersistentReduceConfig, RowReduceMode,
    RowReduceStats, TiledProgram, build_tiled_row_persistent_reduce_program,

};

use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    check_row_facts, emit_tiled_row_persistent_reduce_kernel, emit_tiled_row_reduce_program_kernel,
    hook_dtype_to_scalar, io_to_hook_dtype, plan_tiled_row_persistent_reduce_program,
    plan_tiled_row_reduce_program,
};
use crate::codegen::hooks::{
    Axis, Binary, Builder, Compare, Dtype as HookDtype, HookError, Index, Kind, Program, Unary,
    Value,
};
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{hooks_symbol_tag, validate_row_program};
use crate::codegen::rows::plan::{
    GateActivation, ResidualMode, RowCacheTier, RowLaunchPlan, RowNormEpilogue, RowNormKind,
    RowNormSpec, RowSpecError, validate_row_norm_spec,
};
use crate::codegen::rows::primitives::{PlannedRowKernel, row_target_min_cta_per_sm};

/// Register target for streaming RMSNorm backward launches (`!single_reg`, `!warp_per_row`).
pub(crate) const ROW_NORM_BWD_STREAMING_TARGET_REGS: u32 = 64;

/// Whether a backward row-norm plan targets the 64-reg streaming RMSNorm occupancy cap
/// (shared between [`derive_row_norm_bwd_plan`] and `codegen::cost`).
pub(crate) const fn row_norm_bwd_uses_streaming_reg_target(
    spec: RowNormSpec,
    opts: RowNormPriceOpts,
    single_reg_eligible: bool,
    warp_per_row: bool,
    threads: u32,
) -> bool {
    !single_reg_eligible
        && !warp_per_row
        && !opts.has_cotangent_hook
        && !opts.has_epilogue_hook
        && !spec.gate_form.is_gated()
        && matches!(spec.kind, RowNormKind::RmsNorm)
        && threads <= 256
}

/// Copyable operand-width and supplied-total modifiers for [`RowNormSpec`] used by cost pricing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RowNormPriceOpts {
    pub out_dtype: Option<ReductionIoDType>,
    pub weight_dtype: Option<ReductionIoDType>,
    pub gate_dtype: Option<ReductionIoDType>,
    pub branch_dtype: Option<ReductionIoDType>,
    pub has_total: bool,
    pub emit_msq: bool,
    pub has_epilogue_hook: bool,
    pub has_cotangent_hook: bool,
    pub omit_dx: bool,
    /// Number of vectorized standard IO-dtype outputs (`1` or `2`) when `cotangent_hook` is eligible
    /// for WPR and single-register backward paths; `0` otherwise.
    pub cotangent_vec_outs: u8,
    pub cotangent_out_bytes_per_elem: u32,
    pub cotangent_side_bytes: u64,
    pub cotangent_narrow_convs_per_elem: u32,
}

/// Unified backward row-norm geometry, WPR, and single-register eligibility shared across pricing,
/// ABI planning, and PTX emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowNormBwdPlan {
    pub launch: RowLaunchPlan,
    /// `Some(elems)` (`elems ∈ {1, 2, 4, 8}`, `fast_cols = 32 * elems`) when the kernel emits the
    /// multi-warp warp-per-row persistent path (`warps > 1`, zero `bar.sync` in the row loop,
    /// one-shot warp-to-CTA SMEM flush at exit, full dynamic width support for any `cols >= 1`).
    pub wpr_multi_elems: Option<u32>,
    /// `true` when single-warp (`warps == 1`) or multi-warp WPR warp-only reduction applies at `cols == hint`.
    pub warp_per_row: bool,
    pub single_reg_eligible: bool,
    pub single_reg_col_align: u32,
}

impl RowNormBwdPlan {
    /// Whether the register-resident single-read backward fast path activates at runtime width `cols`.
    pub const fn single_reg_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        if !self.single_reg_eligible || cols == 0 {
            return false;
        }
        if self.warp_per_row {
            cols == spec.row_width_hint
        } else {
            let io_vlen = 16 / spec.io_dtype.element_bytes();
            cols <= self.launch.threads_per_block * io_vlen
                && cols.is_multiple_of(self.single_reg_col_align)
        }
    }

    /// Whether general-path persistent `dw`/`db` partial accumulators fit in SMEM at width `cols`
    /// (matching `norm.rs`'s `%p_smem` predicate for both multi-warp WPR and general backward).
    pub const fn partial_smem_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        let partial_rows = (spec.has_weight as u64) + (spec.has_bias as u64);
        if partial_rows == 0 || self.launch.stage_smem_bytes == 0 || self.single_reg_at_cols(spec, cols) {
            return false;
        }
        if self.wpr_multi_elems.is_some() {
            cols <= spec.row_width_hint
        } else {
            partial_rows * (cols as u64) * 4 <= (self.launch.stage_smem_bytes as u64)
        }
    }
}

/// Unified forward row-norm launch geometry, SMEM staging, and fast-path eligibility shared across
/// pricing (`codegen::cost`), ABI planning, and PTX emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowNormFwdPlan {
    pub launch: RowLaunchPlan,
    pub warp_per_row: bool,
    pub single_reg_eligible: bool,
    pub single_reg_col_align: u32,
}

impl RowNormFwdPlan {
    /// Per-lane element count (`1, 2, 4, 8`) for the register-resident warp-per-row fast path.
    pub const fn warp_per_row_fast_elems(self, spec: RowNormSpec) -> Option<u32> {
        if !self.warp_per_row || !spec.row_width_hint.is_multiple_of(32) {
            return None;
        }
        match spec.row_width_hint / 32 {
            e @ (1 | 2 | 4 | 8) => Some(e),
            _ => None,
        }
    }

    /// Whether the single-register multi-warp fast path activates at runtime for width `cols`.
    pub const fn single_reg_at_cols(self, cols: u32) -> bool {
        self.single_reg_eligible
            && cols > 0
            && cols <= self.launch.threads_per_block * self.launch.vec_elems
            && cols.is_multiple_of(self.single_reg_col_align)
    }

    /// Whether forward execution keeps the row in registers (either warp-per-row fast path or
    /// multi-warp single-register fast path), eliminating all post-Pass-1 row rereads.
    pub const fn reg_resident_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        if self.warp_per_row {
            self.warp_per_row_fast_elems(spec).is_some() && cols == spec.row_width_hint
        } else {
            self.single_reg_at_cols(cols)
        }
    }

    /// Whether a runtime width `cols` stages the row in SMEM (matching `norm.rs`'s `%p_smem` check),
    /// as opposed to warp-per-row, single-register, or streaming global reread.
    pub const fn smem_staged_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        if self.warp_per_row || self.single_reg_at_cols(cols) || self.launch.stage_smem_bytes == 0 {
            return false;
        }
        let stage_elem_bytes = if spec.gate_form.is_gate_first() {
            4u32
        } else {
            spec.io_dtype.element_bytes()
        };
        (cols as u64) * (stage_elem_bytes as u64) <= (self.launch.stage_smem_bytes as u64)
    }
}

/// Column alignment required for vectorized single-register fast paths (`16 / io_bytes`: `4` for
/// F32, `8` for BF16/F16). Mixed-width 2B operands under F32 IO use 8-byte `v2.b32` ops whose row
/// strides (`cols * 2`) are already 8-byte aligned whenever `cols % 4 == 0`.
const fn norm_single_reg_col_align(spec: RowNormSpec) -> u32 {
    16 / spec.io_dtype.element_bytes()
}

/// Whether a forward row-norm launch uses the zero-SMEM multi-row warp-per-row fast path.
pub const fn row_norm_fwd_warp_per_row(spec: RowNormSpec, opts: RowNormPriceOpts) -> bool {
    let row_bytes = (spec.row_width_hint as u64) * (spec.io_dtype.element_bytes() as u64);
    spec.row_width_hint > 0
        && row_bytes <= 512
        && !opts.has_total
        && matches!(spec.epilogue, RowNormEpilogue::Plain | RowNormEpilogue::StatsOnly)
}

/// Derives single-register multi-warp CTA occupancy cap bounded by registers, thread share,
/// per-CTA SMEM reservation, and resident block slots (shared between forward and backward).
const fn norm_single_reg_min_cta(
    threads: u32,
    total_smem_bytes: u32,
    reg_budget: u32,
    high_occ: bool,
    cur_min_cta: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    let raw = row_target_min_cta_per_sm(threads, total_smem_bytes, reg_budget, cur_min_cta, facts);
    let occ_cap = if high_occ {
        (facts.resident_threads * 3 / 4) / threads
    } else {
        (facts.resident_threads / 2) / threads
    };
    let capped = if raw < occ_cap { raw } else { occ_cap };
    if capped > cur_min_cta { capped } else { cur_min_cta }
}

/// Single source of truth for forward row-norm launch geometry, SMEM staging, and single-register
/// fast-path eligibility shared across pricing (`codegen::cost`), ABI planning, and PTX emission.
pub const fn derive_row_norm_fwd_plan(
    spec: RowNormSpec,
    opts: RowNormPriceOpts,
    facts: NvidiaTargetFacts,
) -> Result<RowNormFwdPlan, RowSpecError> {
    if opts.omit_dx {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let launch = match validate_row_norm_spec(spec, facts) {
        Ok(p) => p,
        Err(e) => return Err(e),
    };
    let warp_per_row = row_norm_fwd_warp_per_row(spec, opts);
    let single_reg_col_align = norm_single_reg_col_align(spec);
    let hint_fits_single = spec.row_width_hint == 0
        || spec.row_width_hint <= launch.threads_per_block * launch.vec_elems;
    let single_reg_eligible = !warp_per_row
        && hint_fits_single
        && !opts.has_total
        && !matches!(
            spec.epilogue,
            RowNormEpilogue::StatsOnly | RowNormEpilogue::RowQuantizeFp8E4M3
        )
        && !(spec.accurate && matches!(spec.kind, RowNormKind::LayerNorm));
    let mut plan = RowNormFwdPlan {
        launch,
        warp_per_row,
        single_reg_eligible,
        single_reg_col_align,
    };
    let single_reg = plan.single_reg_at_cols(spec.row_width_hint);
    if warp_per_row {
        // Multi-row-per-CTA warp-resident path: one warp owns one row with zero SMEM and zero CTA barriers.
        plan.launch.reduce_scratch_bytes = 0;
        plan.launch.stage_smem_bytes = 0;
        plan.launch.total_smem_bytes = 0;
        plan.launch.cache_tier = RowCacheTier::Streaming;
        plan.launch.min_cta_per_sm = if plan.launch.threads_per_block <= 512
            && plan.launch.threads_per_block * 2 <= facts.resident_threads
            && !(opts.has_epilogue_hook && plan.launch.threads_per_block >= 512)
        {
            2u32
        } else {
            1u32
        };
    } else if opts.has_total || single_reg {
        // Supplied `total` or eligible single-register multi-warp forward needs no row staging SMEM.
        plan.launch.stage_smem_bytes = 0;
        plan.launch.total_smem_bytes = plan.launch.reduce_scratch_bytes;
        plan.launch.cache_tier = RowCacheTier::Streaming;
        if single_reg && plan.launch.threads_per_block >= 128 && plan.launch.threads_per_block <= 512 {
            let plain_rms = matches!(spec.kind, RowNormKind::RmsNorm)
                && !opts.has_epilogue_hook
                && !spec.gate_form.is_gated()
                && !spec.has_bias
                && !spec.accurate;
            let reg_budget = if plain_rms { 48u32 } else { 64u32 };
            let high_occ = plain_rms || (!opts.has_epilogue_hook && !spec.gate_form.is_gated());
            plan.launch.min_cta_per_sm = norm_single_reg_min_cta(
                plan.launch.threads_per_block,
                plan.launch.total_smem_bytes,
                reg_budget,
                high_occ,
                plan.launch.min_cta_per_sm,
                facts,
            );
        }
    }
    Ok(plan)
}

/// Single source of truth for backward row-norm launch geometry, SMEM staging, and WPR eligibility
/// shared across pricing (`codegen::cost`), ABI planning, and PTX emission.
pub const fn derive_row_norm_bwd_plan(
    spec: RowNormSpec,
    opts: RowNormPriceOpts,
    facts: NvidiaTargetFacts,
) -> Result<RowNormBwdPlan, RowSpecError> {
    if matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3) {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if opts.omit_dx && !opts.has_cotangent_hook {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let base_plan = match validate_row_norm_spec(spec, facts) {
        Ok(p) => p,
        Err(e) => return Err(e),
    };
    let partial_rows = (spec.has_weight as u32) + (spec.has_bias as u32);
    let cot_vec_ok = !opts.has_cotangent_hook || opts.cotangent_vec_outs > 0;
    let elems_opt = if !matches!(spec.epilogue, RowNormEpilogue::StatsOnly)
        && !opts.has_epilogue_hook
        && cot_vec_ok
    {
        warp_row_elements(spec.row_width_hint)
    } else {
        None
    };
    let wpr_multi_candidate =
        partial_rows > 0 && elems_opt.is_some() && base_plan.warps_per_block > 1;
    let staged_rows = if wpr_multi_candidate {
        partial_rows * base_plan.warps_per_block
    } else {
        partial_rows
    };
    let mut launch = match crate::codegen::rows::plan::derive_row_launch_plan(
        crate::codegen::reduction::ReductionIoDType::F32,
        spec.row_width_hint,
        staged_rows,
        spec.gate_form.is_gated(),
        base_plan.threads_per_block,
        facts,
    ) {
        Ok(p) => p,
        Err(e) => return Err(e),
    };
    let need_smem = warp_partial_bytes(launch.warps_per_block, spec.row_width_hint, partial_rows);
    let wpr_multi_elems = if wpr_multi_candidate && (launch.stage_smem_bytes as u64) >= need_smem {
        elems_opt
    } else {
        None
    };
    let warp_per_row = wpr_multi_elems.is_some()
        || (elems_opt.is_some() && launch.warps_per_block == 1);
    let io_vlen = 16 / spec.io_dtype.element_bytes();
    let hint_fits_single = warp_per_row
        || spec.row_width_hint == 0
        || spec.row_width_hint <= launch.threads_per_block * io_vlen;
    let single_reg_eligible = !matches!(spec.epilogue, RowNormEpilogue::StatsOnly)
        && !opts.has_epilogue_hook
        && cot_vec_ok
        && hint_fits_single;
    // Multi-output cotangent hooks hold an extra vector output bank (`%f_hko`) alongside the
    // single-register/vectorized backward accumulators, exceeding the 64-reg/thread ceiling forced
    // by `minnctapersm = 2` at 512+ threads/CTA.
    if opts.has_cotangent_hook && opts.cotangent_vec_outs != 1 && launch.threads_per_block >= 512 {
        launch.min_cta_per_sm = 1;
    } else if row_norm_bwd_uses_streaming_reg_target(
        spec,
        opts,
        single_reg_eligible,
        warp_per_row,
        launch.threads_per_block,
    ) {
        // Streaming RMSNorm backward without the dead `single_reg` branch needs <= 64 regs/thread;
        // guide `ptxas` toward balanced 50%+ occupancy (e.g. 16 CTAs/SM at 64t on sm_80/90a/103a).
        launch.min_cta_per_sm = row_target_min_cta_per_sm(
            launch.threads_per_block,
            launch.total_smem_bytes,
            ROW_NORM_BWD_STREAMING_TARGET_REGS,
            launch.min_cta_per_sm,
            facts,
        );
    }
    let single_reg_col_align = norm_single_reg_col_align(spec);
    let mut plan = RowNormBwdPlan {
        launch,
        wpr_multi_elems,
        warp_per_row,
        single_reg_eligible,
        single_reg_col_align,
    };
    if wpr_multi_elems.is_none()
        && matches!(spec.kind, RowNormKind::RmsNorm)
        && !spec.gate_form.is_gated()
        && !spec.has_bias
        && plan.launch.threads_per_block >= 128
        && plan.single_reg_at_cols(spec, spec.row_width_hint)
        && !(opts.has_cotangent_hook
            && opts.cotangent_vec_outs != 1
            && plan.launch.threads_per_block >= 512)
    {
        let plain_bwd = !opts.has_cotangent_hook
            && !spec.has_bias
            && !spec.accurate
            && !spec.has_stream_cotangent
            && matches!(spec.residual, ResidualMode::None);
        let reg_budget = if opts.has_cotangent_hook {
            96
        } else if plain_bwd {
            48
        } else {
            80
        };
        plan.launch.min_cta_per_sm = norm_single_reg_min_cta(
            plan.launch.threads_per_block,
            plan.launch.total_smem_bytes,
            reg_budget,
            plain_bwd,
            plan.launch.min_cta_per_sm,
            facts,
        );
    }
    Ok(plan)
}

impl RowNormPriceOpts {
    pub const fn out_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        match self.out_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }

    pub const fn weight_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        match self.weight_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }

    pub const fn gate_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        match self.gate_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }

    pub const fn branch_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        match self.branch_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }
}

/// Per-operand storage dtypes, optional pre-computed sum-of-squares total, and element-program
/// hooks extending [`RowNormSpec`] without altering its Aeneas-extracted hardware plan struct.
#[derive(Debug, Clone, Copy, Default)]
pub struct RowNormOperands<'a> {
    /// Forward `y` / backward `dy` storage dtype (`None` defaults to `spec.io_dtype`).
    pub out_dtype: Option<ReductionIoDType>,
    /// Weight (`scale`) & bias storage dtype (`None` defaults to `spec.io_dtype`).
    pub weight_dtype: Option<ReductionIoDType>,
    /// Gate (`gate` & `dgate`) storage dtype (`None` defaults to `spec.io_dtype`).
    pub gate_dtype: Option<ReductionIoDType>,
    /// Residual branch (`branch`) storage dtype (`None` defaults to `spec.io_dtype`).
    pub branch_dtype: Option<ReductionIoDType>,
    /// Forward only: caller supplies pre-computed per-row `sum(x^2)` (`f32[R]`), skipping Pass 1.
    pub has_total: bool,
    /// Forward stats-only RMSNorm only: also write `msq = mean(x^2) + eps` to `p_stat1`
    /// alongside `inv_rms` in `p_stat0` so split consumers and escaped residuals preserve exact
    /// `msq` semantics and tuple arity.
    pub emit_msq: bool,
    /// Backward full RMSNorm only: `p_stat0` holds forward `inv_rms = rsqrt(msq)` (e.g. from
    /// `row_norm_fwd(epilogue="stats_only")`) instead of `msq`, skipping `rsqrt`/`rcp`.
    pub stat_is_inv: bool,
    /// Forward activation epilogue (`1`-lane `y_pre -> y`) or backward epilogue derivative
    /// (`1`-lane `y_pre -> f'(y_pre)` multiplied into `dy`).
    pub epilogue_hook: Option<&'a Program>,
    /// Backward only: post-`dx` element program absorbing residual cotangent sums (`hook=`).
    pub cotangent_hook: Option<&'a Program>,
    /// Backward with `cotangent_hook` only: omit `p_dx` from the kernel ABI and skip writing `dx`
    /// when `dx` is consumed strictly inside `cotangent_hook`.
    pub omit_dx: bool,
}

/// Storage of the incoming gradient, independent of post-dx consumers.
/// A sum reads the second tensor immediately after dy. Its two values
/// are widened before addition and rounded once to the dy ABI dtype.
#[derive(Debug, Clone, Copy)]
pub struct RowNormBackward<'a> {
    pub operands: RowNormOperands<'a>,
    pub dy2: Option<ReductionIoDType>,
}

impl<'a> From<RowNormOperands<'a>> for RowNormBackward<'a> {
    fn from(operands: RowNormOperands<'a>) -> Self {
        Self { operands, dy2: None }
    }
}

/// Returns the standard IO dtypes (`F32`/`Bf16`/`F16`) of every output of `cotangent_hook`, or
/// `None` when absent or any output uses a non-standard dtype (e.g. FP8).
fn cotangent_io_dtypes(prog: Option<&Program>) -> Option<Vec<ReductionIoDType>> {
    prog?.outputs()
        .iter()
        .map(|o| match o.dtype {
            HookDtype::F32 => Some(ReductionIoDType::F32),
            HookDtype::Bf16 => Some(ReductionIoDType::Bf16),
            HookDtype::F16 => Some(ReductionIoDType::F16),
            _ => None,
        })
        .collect()
}

impl RowNormOperands<'_> {
    pub fn price_opts(self) -> RowNormPriceOpts {
        let cotangent_vec_outs = cotangent_io_dtypes(self.cotangent_hook)
            .and_then(|dts| (!dts.is_empty() && dts.len() <= 2).then_some(dts.len() as u8))
            .unwrap_or(0);
        RowNormPriceOpts {
            out_dtype: self.out_dtype,
            weight_dtype: self.weight_dtype,
            gate_dtype: self.gate_dtype,
            branch_dtype: self.branch_dtype,
            has_total: self.has_total,
            emit_msq: self.emit_msq,
            has_epilogue_hook: self.epilogue_hook.is_some(),
            has_cotangent_hook: self.cotangent_hook.is_some(),
            omit_dx: self.omit_dx,
            cotangent_vec_outs,
            cotangent_out_bytes_per_elem: 0,
            cotangent_side_bytes: 0,
            cotangent_narrow_convs_per_elem: 0,
        }
    }

    pub fn out_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        self.price_opts().out_dtype(spec)
    }

    pub fn weight_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        self.price_opts().weight_dtype(spec)
    }

    pub fn gate_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        self.price_opts().gate_dtype(spec)
    }

    pub fn branch_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        self.price_opts().branch_dtype(spec)
    }
}

fn validate_row_norm_operands(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    backward: bool,
    facts: NvidiaTargetFacts,
) -> Result<(), RowSpecError> {
    if ops.has_total
        && (backward
            || !matches!(spec.kind, RowNormKind::RmsNorm)
            || !matches!(spec.residual, ResidualMode::None)
            || spec.gate_form.is_gate_first()
            || !matches!(spec.epilogue, RowNormEpilogue::Plain))
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if ops.emit_msq
        && (backward
            || !matches!(spec.kind, RowNormKind::RmsNorm)
            || !matches!(spec.epilogue, RowNormEpilogue::StatsOnly))
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if ops.stat_is_inv
        && (!backward
            || !matches!(spec.kind, RowNormKind::RmsNorm)
            || matches!(spec.epilogue, RowNormEpilogue::StatsOnly))
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if let Some(ep) = ops.epilogue_hook {
        if !matches!(spec.epilogue, RowNormEpilogue::Plain) {
            return Err(RowSpecError::InvalidChainConfig);
        }
        validate_row_program(ep, 1, facts)?;
        if ep.outputs().len() != 1 || ep.outputs()[0].dtype.kind() != Kind::F32 {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    if let Some(cot) = ops.cotangent_hook {
        if !backward {
            return Err(RowSpecError::InvalidChainConfig);
        }
        validate_row_program(cot, 1, facts)?;
    }
    if ops.omit_dx && (!backward || ops.cotangent_hook.is_none()) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    Ok(())
}

fn norm_kernel_name(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    backward: bool,
    plan: RowLaunchPlan,
    single_reg_eligible: bool,
    warp_per_row_warps: Option<u32>,
) -> String {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let dir = if backward { "bwd" } else { "fwd" };
    let prec = if spec.accurate { "acc" } else { "fast" };
    let mut ext = String::new();
    let out_dt = ops.out_dtype(spec);
    let w_dt = ops.weight_dtype(spec);
    let g_dt = ops.gate_dtype(spec);
    let br_dt = ops.branch_dtype(spec);
    if out_dt != spec.io_dtype {
        ext.push_str("_oy_");
        ext.push_str(out_dt.tag());
    }
    if (spec.has_weight || spec.has_bias) && w_dt != spec.io_dtype {
        ext.push_str("_ow_");
        ext.push_str(w_dt.tag());
    }
    if spec.gate_form.is_gated() && g_dt != spec.io_dtype {
        ext.push_str("_og_");
        ext.push_str(g_dt.tag());
    }
    if !matches!(spec.residual, ResidualMode::None) && br_dt != spec.io_dtype {
        ext.push_str("_ob_");
        ext.push_str(br_dt.tag());
    }
    if ops.has_total {
        ext.push_str("_tot");
    }
    if ops.emit_msq {
        ext.push_str("_msq");
    }
    if ops.stat_is_inv {
        ext.push_str("_sinv");
    }
    if ops.omit_dx {
        ext.push_str("_nodx");
    }
    if let Some(warps) = warp_per_row_warps {
        ext.push_str(&format!("_wpr{warps}c{}", spec.row_width_hint));
    }
    ext.push_str(&format!(
        "_t{}_m{}_sm{}_sr{}",
        plan.threads_per_block,
        plan.min_cta_per_sm,
        plan.total_smem_bytes,
        u8::from(single_reg_eligible),
    ));
    ext.push_str(&hooks_symbol_tag(ops.epilogue_hook, ops.cotangent_hook, &[]));
    let spec_key = format!(
        "rime_rows_{}_{}_{}_{}_{}_{}_{}_{}_w{}_b{}_p{}_ig{}_off{}_ac{}_ir{}_wf{}_ds{}{}{}_{}",
        spec.kind.tag(),
        dir,
        spec.io_dtype.tag(),
        spec.residual.tag(),
        spec.gate_form.tag(),
        spec.gate_activation.tag(),
        spec.epilogue.tag(),
        prec,
        u8::from(spec.has_weight),
        u8::from(spec.has_bias),
        spec.weight_period,
        spec.inject_group_size,
        u8::from(spec.weight_offset),
        u8::from(spec.after_cast),
        u8::from(spec.inverse_rounded),
        u8::from(spec.weight_first),
        u8::from(backward && spec.has_stream_cotangent),
        if spec.uses_pdl { "_pdl" } else { "" },
        ext,
        arch,
    );
    crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_{}_{}_{}", spec.kind.tag(), dir, spec.io_dtype.tag()),
        &spec_key,
    )
}

/// Emits one complete certified Stage 4 forward row-norm kernel (RMSNorm / LayerNorm /
/// StreamRmsNorm / Injected mHC seam / GatedRMSNorm 4 forms / periodic QK-norm / FP8 quantize),
/// lowered directly through the unified `TiledProgram` (`RowReduceProgram`) compiler.
pub fn emit_row_norm_fwd_ptx(spec: RowNormSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_norm_fwd_ptx_with_operands(spec, RowNormOperands::default(), facts)
}

fn norm_affine_inputs(
    inputs: &mut Vec<(ScalarDType, RowInputAxis)>, spec: RowNormSpec, dtype: HookDtype, bias: bool,
) -> [Option<usize>; 2] {
    let axis = if spec.weight_period == 1 { RowInputAxis::Col1D } else { RowInputAxis::Elem2D };
    [spec.has_weight, bias].map(|enabled| enabled.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(dtype), axis));
        idx
    }))
}

fn build_row_norm_fwd_tiled_program(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    validate_row_norm_operands(spec, ops, false, facts)?;
    let fwd = derive_row_norm_fwd_plan(spec, ops.price_opts(), facts)?;
    let plan = fwd.launch;
    let warp_per_row = fwd.warp_per_row;
    let kernel_name = norm_kernel_name(
        spec,
        ops,
        false,
        plan,
        fwd.single_reg_eligible,
        warp_per_row.then_some(plan.warps_per_block),
    );
    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let out_dt = io_to_hook_dtype(ops.out_dtype(spec));
    let w_dt = io_to_hook_dtype(ops.weight_dtype(spec));
    let g_dt = io_to_hook_dtype(ops.gate_dtype(spec));
    let br_dt = io_to_hook_dtype(ops.branch_dtype(spec));
    let has_stream = !matches!(spec.residual, ResidualMode::None);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let is_gated = spec.gate_form.is_gated();
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let gate_unary = match spec.gate_activation {
        GateActivation::Silu => Unary::Silu,
        GateActivation::Sigmoid => Unary::Sigmoid,
    };
    let round_if = |b: &mut Builder, dt: HookDtype, v: Value| -> Result<Value, HookError> {
        if dt == HookDtype::F32 { Ok(v) } else { b.round(dt, v) }
    };

    // Declare kernel GMEM inputs in exact forward RowNorm ABI order:
    // `[x, (w), (b), (branch), (inject), (gate), (total), (epilogue_sides...)]`.
    let mut inputs: Vec<(ScalarDType, RowInputAxis)> = Vec::new();
    inputs.push((hook_dtype_to_scalar(io_dt), RowInputAxis::Elem2D));
    let [w_arg, b_arg] = norm_affine_inputs(&mut inputs, spec, w_dt, spec.has_bias);
    let branch_arg = has_stream.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(br_dt), RowInputAxis::Elem2D));
        idx
    });
    let inject_arg = has_inject.then(|| {
        let idx = inputs.len();
        inputs.push((ScalarDType::F32, RowInputAxis::Row1D));
        idx
    });
    let gate_arg = is_gated.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(g_dt), RowInputAxis::Elem2D));
        idx
    });
    let total_arg = ops.has_total.then(|| {
        let idx = inputs.len();
        inputs.push((ScalarDType::F32, RowInputAxis::Row1D));
        idx
    });

    // Build `pre_program` (lanes = 0): x (+ residual / injected stream) (+ gate_first).
    let (pre_prog, pre_side_indices) = (|| -> Result<_, HookError> {
        let mut b = Builder::new(0);
        let mut side_indices = vec![0usize];
        let mut val = b.side(io_dt, Index::ELEMENT)?;
        let mut stream_val = None;
        if let Some(br_idx) = branch_arg {
            let br_index = if has_inject && spec.inject_group_size > 1 {
                let grp = u16::try_from(spec.inject_group_size).map_err(|_| HookError::TooLarge)?;
                Index { group: false, row: Axis::Block(grp), col: Axis::EACH }
            } else {
                Index::ELEMENT
            };
            let mut res = b.side(br_dt, br_index)?;
            side_indices.push(br_idx);
            if let Some(inj_idx) = inject_arg {
                let inj = b.side(HookDtype::F32, Index::ROW)?;
                side_indices.push(inj_idx);
                let prod = b.binary(Binary::Mul, res, inj)?;
                res = round_if(&mut b, io_dt, prod)?;
            }
            let sum = b.binary(Binary::Add, val, res)?;
            val = round_if(&mut b, io_dt, sum)?;
            stream_val = Some(val);
        }
        if spec.gate_form.is_gate_first() {
            let g_idx = gate_arg.ok_or(HookError::NoOutput)?;
            let g = b.side(g_dt, Index::ELEMENT)?;
            side_indices.push(g_idx);
            let gact = b.unary(gate_unary, g)?;
            val = b.binary(Binary::Mul, val, gact)?;
        }
        b.output(val, HookDtype::F32)?;
        if let Some(sv) = stream_val {
            b.output(sv, io_dt)?;
        }
        Ok((b.finish()?, side_indices))
    })()
    .map_err(|_| RowSpecError::InvalidChainConfig)?;

    // Build `post_program` (lanes = 5: lane 1 = x, lane 3 = inv_std, lane 4 = mean; empty for StatsOnly).
    let mut post_side_indices = Vec::new();
    let post_program = if is_stats_only {
        String::new()
    } else {
        let prog = (|| -> Result<Program, HookError> {
            let mut b = Builder::new(5);
            let lane_x = b.lane(1)?;
            let lane_inv = b.lane(3)?;
            let lane_mean = b.lane(4)?;
            let centered = if is_ln {
                b.binary(Binary::Sub, lane_x, lane_mean)?
            } else {
                lane_x
            };
            let mult = if spec.inverse_rounded {
                round_if(&mut b, out_dt, lane_inv)?
            } else {
                lane_inv
            };
            let wb_index = if spec.weight_period == 1 {
                Index::COL
            } else {
                let p = u16::try_from(spec.weight_period).map_err(|_| HookError::TooLarge)?;
                Index { group: false, row: Axis::Periodic(p), col: Axis::EACH }
            };
            let w_val = if let Some(wi) = w_arg {
                let mut w = b.side(w_dt, wb_index)?;
                post_side_indices.push(wi);
                if spec.weight_offset {
                    let one = b.constant(1.0)?;
                    let wp1 = b.binary(Binary::Add, w, one)?;
                    w = round_if(&mut b, w_dt, wp1)?;
                }
                if spec.gate_form.is_rounded() {
                    w = round_if(&mut b, out_dt, w)?;
                }
                Some(w)
            } else {
                None
            };
            let mut cur = if spec.weight_first
                && spec.has_weight
                && !spec.after_cast
                && !spec.gate_form.is_rounded()
            {
                let w = w_val.ok_or(HookError::NoOutput)?;
                let m = b.binary(Binary::Mul, mult, w)?;
                b.binary(Binary::Mul, centered, m)?
            } else {
                let mut v = b.binary(Binary::Mul, centered, mult)?;
                if spec.has_weight && (spec.after_cast || spec.gate_form.is_rounded()) {
                    v = round_if(&mut b, out_dt, v)?;
                }
                if let Some(w) = w_val {
                    v = b.binary(Binary::Mul, v, w)?;
                }
                v
            };
            if let Some(bi) = b_arg {
                let bias = b.side(w_dt, wb_index)?;
                post_side_indices.push(bi);
                cur = b.binary(Binary::Add, cur, bias)?;
            }
            if is_gated && !spec.gate_form.is_gate_first() {
                let gi = gate_arg.ok_or(HookError::NoOutput)?;
                let g = b.side(g_dt, Index::ELEMENT)?;
                post_side_indices.push(gi);
                if spec.gate_form.is_rounded() {
                    cur = round_if(&mut b, out_dt, cur)?;
                }
                let gact = b.unary(gate_unary, g)?;
                cur = b.binary(Binary::Mul, cur, gact)?;
            }
            if let Some(ep) = ops.epilogue_hook {
                let mut ep_sides: Vec<(u8, Option<u16>)> = Vec::with_capacity(ep.sides().len());
                for side in ep.sides() {
                    let sid = b.declare(side.dtype, side.index)?;
                    ep_sides.push((sid, None));
                    post_side_indices.push(inputs.len());
                    inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
                }
                cur = b.inline_program(ep, &[cur], &ep_sides)?[0];
            }
            b.output(cur, if is_fp8 { HookDtype::F32 } else { out_dt })?;
            b.finish()
        })()
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
        prog.canonical()
    };

    let stat_outputs = if is_ln {
        RowReduceStats::MeanAndMsq
    } else if is_stats_only && ops.emit_msq {
        RowReduceStats::InvStdAndMsq
    } else if is_stats_only {
        RowReduceStats::InvStd
    } else {
        RowReduceStats::Primary
    };
    let mut output_dtypes: Vec<ScalarDType> = Vec::new();
    if !is_stats_only {
        output_dtypes.push(if is_fp8 {
            ScalarDType::F8E4M3
        } else {
            hook_dtype_to_scalar(out_dt)
        });
    }
    let mut aux_sources = Vec::new();
    if has_stream {
        output_dtypes.push(hook_dtype_to_scalar(io_dt));
        aux_sources.push((false, 1));
    }
    for _ in 0..stat_outputs.count() {
        output_dtypes.push(ScalarDType::F32);
    }
    if is_fp8 {
        output_dtypes.push(ScalarDType::F32);
    }

    let reduce_scratch_bytes = if warp_per_row {
        0
    } else {
        (plan.warps_per_block * 8).next_multiple_of(128)
    };
    let single_reg_now =
        fwd.single_reg_at_cols(spec.row_width_hint) && !is_stats_only && !is_fp8;
    let stage_cap_elems = if warp_per_row
        || ops.has_total
        || is_stats_only
        || single_reg_now
        || plan.stage_smem_bytes == 0
    {
        0
    } else {
        let max_by_hw = facts.max_smem_bytes.saturating_sub(reduce_scratch_bytes) / 4;
        let max_by_occ = crate::codegen::rows::plan::cta_smem_cap(facts, plan.min_cta_per_sm)
            .unwrap_or(facts.max_smem_bytes)
            .saturating_sub(reduce_scratch_bytes)
            / 4;
        let want = if spec.row_width_hint > 0 {
            spec.row_width_hint
        } else {
            plan.stage_smem_bytes / 4
        };
        want.min(max_by_occ).min(max_by_hw)
    };
    let smem_bytes = reduce_scratch_bytes + stage_cap_elems * 4;
    let reduce = if is_ln {
        RowReduceMode::LayerNorm { eps_bits: 0 }
    } else {
        RowReduceMode::RmsNorm { eps_bits: 0 }
    };

    crate::codegen::cute::schedule::rows::row_reduction(
        plan, (kernel_name, spec.row_width_hint, spec.accurate, spec.uses_pdl), reduce,
        [(pre_prog.canonical(), pre_side_indices), (post_program, post_side_indices)],
        (inputs, output_dtypes, aux_sources),
        (stage_cap_elems, smem_bytes, warp_per_row), (true, stat_outputs, total_arg, is_fp8),
    )
}

/// Plans a Stage 4 forward row-norm kernel (hardware plan + ISA legality + [`FormalKernelAbi`])
/// without emitting PTX or running protocol audit.
pub fn plan_row_norm_fwd_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_fwd_with_operands(spec, RowNormOperands::default(), facts)
}

/// Plans a Stage 4 forward row-norm kernel with explicit per-operand dtypes, optional pre-computed
/// sum-of-squares `total`, and optional activation `epilogue_hook`.
pub fn plan_row_norm_fwd_with_operands(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_row_norm_fwd_tiled_program(spec, ops, facts)?;
    plan_tiled_row_reduce_program(&tiled, facts)
}

pub fn emit_row_norm_fwd_ptx_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_row_norm_fwd_ptx_with_operands(spec, RowNormOperands::default(), facts)
}

/// Emits a certified Stage 4 forward row-norm kernel with explicit per-operand dtypes, optional
/// pre-computed sum-of-squares `total` (skipping Pass 1), and optional activation `epilogue_hook`,
/// lowered directly through the unified `TiledProgram` (`RowReduceProgram`) compiler.
pub fn emit_row_norm_fwd_ptx_with_operands(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_row_norm_fwd_tiled_program(spec, ops, facts)?;
    emit_tiled_row_reduce_program_kernel(&tiled, Emitter::RowNorm, facts)
}

/// Emits one complete certified Stage 4 persistent backward row-norm kernel (RMSNorm / LayerNorm /
/// StreamRmsNorm with fused `ds` add / Injected `dinject` row dot / GatedRMSNorm 4 forms /
/// periodic-weight `dw` & `db` persistent partial-row accumulation in SMEM or disjoint GMEM).
pub fn emit_row_norm_bwd_ptx(spec: RowNormSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_norm_bwd_ptx_with_facts(spec, facts)
}

fn build_gate_act_and_slope(
    b: &mut Builder,
    g: Value,
    act: GateActivation,
    accurate: bool,
) -> Result<(Value, Value), HookError> {
    let one = b.constant(1.0)?;
    match act {
        GateActivation::Sigmoid => {
            let sig = b.unary(Unary::Sigmoid, g)?;
            let slope = if accurate {
                let neg = b.unary(Unary::Neg, g)?;
                let sn = b.unary(Unary::Sigmoid, neg)?;
                b.binary(Binary::Mul, sig, sn)?
            } else {
                let oms = b.binary(Binary::Sub, one, sig)?;
                b.binary(Binary::Mul, sig, oms)?
            };
            Ok((sig, slope))
        }
        GateActivation::Silu => {
            let sig = b.unary(Unary::Sigmoid, g)?;
            let val = b.unary(Unary::Silu, g)?;
            let zero = b.constant(0.0)?;
            let pinf = b.constant(f32::INFINITY)?;
            let ninf = b.constant(f32::NEG_INFINITY)?;
            let is_pinf = b.compare(Compare::Eq, g, pinf)?;
            let is_ninf = b.compare(Compare::Eq, g, ninf)?;
            let slope = if accurate {
                let neg = b.unary(Unary::Neg, g)?;
                let sn0 = b.unary(Unary::Sigmoid, neg)?;
                let sn = b.select(is_pinf, zero, sn0)?;
                let xsn0 = b.binary(Binary::Mul, g, sn)?;
                let xsn = b.select(is_pinf, zero, xsn0)?;
                let inner = b.binary(Binary::Add, xsn, one)?;
                let s0 = b.binary(Binary::Mul, sig, inner)?;
                b.select(is_ninf, zero, s0)?
            } else {
                let oms = b.binary(Binary::Sub, one, sig)?;
                let xoms = b.binary(Binary::Mul, g, oms)?;
                let inner = b.binary(Binary::Add, xoms, one)?;
                let s0 = b.binary(Binary::Mul, sig, inner)?;
                let s1 = b.select(is_ninf, zero, s0)?;
                b.select(is_pinf, one, s1)?
            };
            Ok((val, slope))
        }
    }
}

fn build_row_norm_bwd_tiled_program(
    spec: RowNormSpec,
    RowNormBackward { operands: ops, dy2 }: RowNormBackward<'_>,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    validate_row_norm_operands(spec, ops, true, facts)?;
    let bwd = derive_row_norm_bwd_plan(spec, ops.price_opts(), facts)?;
    let bwd_plan = bwd.launch;
    let partial_rows = u32::from(spec.has_weight) + u32::from(spec.has_bias);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_gated = spec.gate_form.is_gated();
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let has_ds = spec.has_stream_cotangent;
    let has_ep_bias = spec.has_bias && ops.epilogue_hook.is_some();
    let emit_dx = !ops.omit_dx;
    let can_single_reg = bwd.single_reg_eligible;
    let wpr_multi_elems = bwd.wpr_multi_elems.unwrap_or(0) as u8;
    let mut kernel_name = norm_kernel_name(
        spec,
        ops,
        true,
        bwd_plan,
        can_single_reg,
        bwd.warp_per_row.then_some(bwd_plan.warps_per_block),
    );

    if let Some(dt) = dy2 {
        kernel_name.push_str(&format!("_dy2_{dt:?}"));
    }
    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let out_dt = io_to_hook_dtype(ops.out_dtype(spec));
    let w_dt = io_to_hook_dtype(ops.weight_dtype(spec));
    let g_dt = io_to_hook_dtype(ops.gate_dtype(spec));
    let br_dt = io_to_hook_dtype(ops.branch_dtype(spec));
    let wb_index = if spec.weight_period == 1 {
        Index::COL
    } else {
        let p = u16::try_from(spec.weight_period).map_err(|_| RowSpecError::InvalidChainConfig)?;
        Index { group: false, row: Axis::Periodic(p), col: Axis::EACH }
    };
    let br_index = if has_inject && spec.inject_group_size > 1 {
        let grp = u16::try_from(spec.inject_group_size).map_err(|_| RowSpecError::InvalidChainConfig)?;
        Index { group: false, row: Axis::Block(grp), col: Axis::EACH }
    } else {
        Index::ELEMENT
    };
    let round_if = |b: &mut Builder, dt: HookDtype, v: Value| -> Result<Value, HookError> {
        if dt == HookDtype::F32 { Ok(v) } else { b.round(dt, v) }
    };

    // Declare kernel GMEM inputs in exact backward RowNorm ABI order:
    // `[x, dy, (dy2), stat0, (stat1), (w), (b), (gate), (ds), (branch), (ep_sides...), (cot_sides...)]`.
    let mut inputs: Vec<(ScalarDType, RowInputAxis)> = Vec::new();
    let x_arg = 0usize;
    inputs.push((hook_dtype_to_scalar(io_dt), RowInputAxis::Elem2D));
    let dy_arg = inputs.len();
    if is_stats_only {
        inputs.push((ScalarDType::F32, RowInputAxis::Row1D));
    } else {
        inputs.push((hook_dtype_to_scalar(out_dt), RowInputAxis::Elem2D));
    }
    let dy2_arg = dy2.map(|dtype| {
        let arg = inputs.len();
        let side = io_to_hook_dtype(dtype);
        let axis = if is_stats_only { RowInputAxis::Row1D } else { RowInputAxis::Elem2D };
        inputs.push((hook_dtype_to_scalar(side), axis));
        (arg, side)
    });
    let read_cotangent = |b: &mut Builder, sides: &mut Vec<usize>| -> Result<Value, HookError> {
        let (storage, index) = if is_stats_only { (HookDtype::F32, Index::ROW) } else { (out_dt, Index::ELEMENT) };
        sides.push(dy_arg);
        let first = b.side(storage, index)?;
        if let Some((arg, dt)) = dy2_arg {
            sides.push(arg);
            let other = b.side(dt, index)?;
            let sum = b.binary(Binary::Add, first, other)?;
            round_if(b, storage, sum)
        } else {
            Ok(first)
        }
    };
    let stat0_arg = inputs.len();
    inputs.push((ScalarDType::F32, RowInputAxis::Row1D));
    let stat1_arg = is_ln.then(|| {
        let idx = inputs.len();
        inputs.push((ScalarDType::F32, RowInputAxis::Row1D));
        idx
    });
    let [w_arg, b_arg] = norm_affine_inputs(&mut inputs, spec, w_dt, has_ep_bias);
    let gate_arg = is_gated.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(g_dt), RowInputAxis::Elem2D));
        idx
    });
    let ds_arg = has_ds.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(io_dt), RowInputAxis::Elem2D));
        idx
    });
    let branch_arg = has_inject.then(|| {
        let idx = inputs.len();
        inputs.push((hook_dtype_to_scalar(br_dt), RowInputAxis::Elem2D));
        idx
    });
    let mut ep_side_arg_indices = Vec::new();
    if let Some(ep) = ops.epilogue_hook {
        for side in ep.sides() {
            ep_side_arg_indices.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
    }
    let mut cot_side_arg_indices = Vec::new();
    if let Some(cot) = ops.cotangent_hook {
        for side in cot.sides() {
            cot_side_arg_indices.push(inputs.len());
            inputs.push((hook_dtype_to_scalar(side.dtype), crate::codegen::cute::schedule::rows::hook_side_input_axis(side.index)));
        }
    }

    // Declare kernel GMEM outputs in exact backward RowNorm ABI order:
    // `[(dx), (dgate), (dinject), (dw), (db), (cot_outs...)]`.
    let mut outputs: Vec<(ScalarDType, RowOutputKind)> = Vec::new();
    if emit_dx {
        outputs.push((hook_dtype_to_scalar(io_dt), RowOutputKind::Row));
    }
    if is_gated {
        outputs.push((hook_dtype_to_scalar(g_dt), RowOutputKind::Row));
    }
    if has_inject {
        outputs.push((ScalarDType::F32, RowOutputKind::RowSumScalar));
    }
    if spec.has_weight {
        outputs.push((ScalarDType::F32, RowOutputKind::ColPartial { period: spec.weight_period }));
    }
    if spec.has_bias {
        outputs.push((ScalarDType::F32, RowOutputKind::ColPartial { period: spec.weight_period }));
    }
    if let Some(cot) = ops.cotangent_hook {
        for o in cot.outputs() {
            outputs.push((hook_dtype_to_scalar(o.dtype), RowOutputKind::Row));
        }
    }

    // Helper: read transformed weight (hoisted/vectorized across columns).
    let read_weight = |b: &mut Builder, sides: &mut Vec<usize>| -> Result<Option<Value>, HookError> {
        let Some(wi) = w_arg else { return Ok(None) };
        let mut w = b.side(w_dt, wb_index)?;
        sides.push(wi);
        if spec.weight_offset {
            let one = b.constant(1.0)?;
            let wp1 = b.binary(Binary::Add, w, one)?;
            w = round_if(b, w_dt, wp1)?;
        }
        if spec.gate_form.is_rounded() {
            w = round_if(b, out_dt, w)?;
        }
        Ok(Some(w))
    };

    // Helper: read saved stats (`mean`, `msq`, `inv`, `mult`) — column-invariant, hoisted per row.
    let read_stats = |b: &mut Builder, sides: &mut Vec<usize>, need_mean: bool| -> Result<(Option<Value>, Option<Value>, Value, Value), HookError> {
        let (mean, msq, inv) = if is_ln {
            let mean_v = if need_mean {
                sides.push(stat0_arg);
                Some(b.side(HookDtype::F32, Index::ROW)?)
            } else {
                None
            };
            sides.push(stat1_arg.expect("LN stat1"));
            let msq_v = b.side(HookDtype::F32, Index::ROW)?;
            let inv_v = b.unary(Unary::Rsqrt, msq_v)?;
            (mean_v, Some(msq_v), inv_v)
        } else if ops.stat_is_inv {
            sides.push(stat0_arg);
            let inv_v = b.side(HookDtype::F32, Index::ROW)?;
            (None, None, inv_v)
        } else {
            sides.push(stat0_arg);
            let msq_v = b.side(HookDtype::F32, Index::ROW)?;
            let inv_v = b.unary(Unary::Rsqrt, msq_v)?;
            (None, Some(msq_v), inv_v)
        };
        let mult = if spec.inverse_rounded { round_if(b, out_dt, inv)? } else { inv };
        Ok((mean, msq, inv, mult))
    };

    // Helper: compute full column terms (shared by Pass 1 and general Pass 2).
    struct ColTerms {
        val: Value,
        dy: Value,
        xhat: Value,
        xhat_raw: Value,
        m: Value,
        x_raw: Option<Value>,
        gate_val: Option<Value>,
        gact: Option<Value>,
        gslope: Option<Value>,
        dg_after: Option<Value>,
    }
    let build_col_terms = |b: &mut Builder,
                           sides: &mut Vec<usize>,
                           mean: Option<Value>,
                           inv: Value,
                           mult: Value|
     -> Result<ColTerms, HookError> {
        sides.push(x_arg);
        let mut val = b.side(io_dt, Index::ELEMENT)?;
        let mut dy = read_cotangent(b, sides)?;
        let w_opt = read_weight(b, sides)?;
        let mut x_raw = None;
        let mut gate_val = None;
        let mut gact = None;
        let mut gslope = None;
        if let Some(gi) = gate_arg {
            sides.push(gi);
            let g = b.side(g_dt, Index::ELEMENT)?;
            let (ga, gs) = build_gate_act_and_slope(b, g, spec.gate_activation, spec.accurate)?;
            gate_val = Some(g);
            gact = Some(ga);
            gslope = Some(gs);
            if spec.gate_form.is_gate_first() {
                x_raw = Some(val);
                val = b.binary(Binary::Mul, val, ga)?;
            }
        }
        if let Some(mn) = mean {
            val = b.binary(Binary::Sub, val, mn)?;
        }
        let xhat_raw = b.binary(Binary::Mul, val, inv)?;
        let mut xhat = if spec.inverse_rounded {
            b.binary(Binary::Mul, val, mult)?
        } else {
            xhat_raw
        };
        if spec.after_cast || spec.gate_form.is_rounded() {
            xhat = round_if(b, out_dt, xhat)?;
        }
        if let Some(ep) = ops.epilogue_hook {
            let mut ypre = if spec.weight_first
                && let Some(w) = w_opt
                && !spec.after_cast
                && !spec.gate_form.is_rounded()
            {
                let mw = b.binary(Binary::Mul, mult, w)?;
                b.binary(Binary::Mul, val, mw)?
            } else if let Some(w) = w_opt {
                b.binary(Binary::Mul, xhat, w)?
            } else if spec.inverse_rounded {
                b.binary(Binary::Mul, val, mult)?
            } else {
                xhat_raw
            };
            if let Some(bi) = b_arg {
                sides.push(bi);
                let bv = b.side(w_dt, wb_index)?;
                ypre = b.binary(Binary::Add, ypre, bv)?;
            }
            if is_gated && !spec.gate_form.is_gate_first() {
                if spec.gate_form.is_rounded() {
                    ypre = round_if(b, out_dt, ypre)?;
                }
                ypre = b.binary(Binary::Mul, ypre, gact.expect("gate act"))?;
            }
            let mut ep_sides = Vec::with_capacity(ep.sides().len());
            for (side, &arg_idx) in ep.sides().iter().zip(&ep_side_arg_indices) {
                let sid = b.declare(side.dtype, side.index)?;
                sides.push(arg_idx);
                ep_sides.push((sid, None));
            }
            let slope = b.inline_program(ep, &[ypre], &ep_sides)?[0];
            dy = b.binary(Binary::Mul, dy, slope)?;
        }
        let mut dg_after = None;
        if is_gated && !spec.gate_form.is_gate_first() {
            let mut ym = if let Some(w) = w_opt {
                b.binary(Binary::Mul, xhat, w)?
            } else {
                xhat
            };
            if spec.gate_form.is_rounded() {
                ym = round_if(b, out_dt, ym)?;
            }
            let dg0 = b.binary(Binary::Mul, dy, ym)?;
            dg_after = Some(b.binary(Binary::Mul, dg0, gslope.expect("gate slope"))?);
            dy = b.binary(Binary::Mul, dy, gact.expect("gate act"))?;
        }
        let m = if let Some(w) = w_opt {
            b.binary(Binary::Mul, dy, w)?
        } else {
            dy
        };
        Ok(ColTerms { val, dy, xhat, xhat_raw, m, x_raw, gate_val, gact, gslope, dg_after })
    };

    // Helper: compute `dx` from `(val, m, xhat_raw)` + row reduction stats (`sum0, sum1, cols, inv_cols`).
    let build_dx = |b: &mut Builder,
                    val: Value,
                    m: Value,
                    xhat_raw: Value,
                    msq: Option<Value>,
                    inv: Value,
                    mult: Value,
                    sum0: Value,
                    sum1: Value,
                    cols: Value,
                    inv_cols: Value|
     -> Result<Value, HookError> {
        let scale_by_cols = |b: &mut Builder, v: Value| -> Result<Value, HookError> {
            if spec.accurate {
                b.binary(Binary::Div, v, cols)
            } else {
                b.binary(Binary::Mul, v, inv_cols)
            }
        };
        if is_ln {
            let s0 = scale_by_cols(b, sum0)?;
            let s1 = scale_by_cols(b, sum1)?;
            let d0 = b.binary(Binary::Sub, m, s0)?;
            let t0 = b.binary(Binary::Mul, d0, mult)?;
            let t1 = b.binary(Binary::Mul, xhat_raw, s1)?;
            let nt1 = b.unary(Unary::Neg, t1)?;
            let t2 = b.binary(Binary::Mul, nt1, inv)?;
            b.binary(Binary::Add, t0, t2)
        } else {
            let separate_scale = spec.accurate || spec.inverse_rounded;
            let derivative = b.constant(if separate_scale { -0.5 } else { -1.0 })?;
            let s0 = if spec.inverse_rounded { round_if(b, out_dt, sum0)? } else { sum0 };
            let slope = if ops.stat_is_inv {
                let i2 = b.binary(Binary::Mul, inv, inv)?;
                let base = if spec.inverse_rounded {
                    b.binary(Binary::Mul, i2, inv)?
                } else {
                    i2
                };
                b.binary(Binary::Mul, base, derivative)?
            } else {
                let msq_v = msq.expect("msq");
                if spec.inverse_rounded {
                    let q = if spec.accurate {
                        b.binary(Binary::Div, inv, msq_v)?
                    } else {
                        let r = b.unary(Unary::Recip, msq_v)?;
                        b.binary(Binary::Mul, inv, r)?
                    };
                    b.binary(Binary::Mul, q, derivative)?
                } else if spec.accurate {
                    b.binary(Binary::Div, derivative, msq_v)?
                } else {
                    let r = b.unary(Unary::Recip, msq_v)?;
                    b.binary(Binary::Mul, r, derivative)?
                }
            };
            let prod = b.binary(Binary::Mul, s0, slope)?;
            let corr = scale_by_cols(b, prod)?;
            let numerator = if separate_scale { b.binary(Binary::Add, val, val)? } else { val };
            if spec.inverse_rounded {
                let dx0 = b.binary(Binary::Mul, m, mult)?;
                let dx0 = round_if(b, out_dt, dx0)?;
                let c0 = b.binary(Binary::Mul, numerator, corr)?;
                let c0 = round_if(b, out_dt, c0)?;
                b.binary(Binary::Add, dx0, c0)
            } else {
                let dx0 = b.binary(Binary::Mul, m, mult)?;
                let c0 = b.binary(Binary::Mul, numerator, corr)?;
                b.binary(Binary::Add, dx0, c0)
            }
        }
    };

    // Helper: emit trailing Pass 2 outputs (`dx`, `dgate`, `dinject`, `dw`, `db`, `cot_outs`) in exact ABI order.
    let emit_p2_outputs = |b: &mut Builder,
                           sides: &mut Vec<usize>,
                           mut dx: Value,
                           dg: Option<Value>,
                           dy: Option<Value>,
                           xhat: Option<Value>|
     -> Result<(), HookError> {
        if let Some(di) = ds_arg {
            sides.push(di);
            let ds = b.side(io_dt, Index::ELEMENT)?;
            dx = b.binary(Binary::Add, dx, ds)?;
        }
        let dinj = if let Some(bi) = branch_arg {
            sides.push(bi);
            let br = b.side(br_dt, br_index)?;
            Some(b.binary(Binary::Mul, dx, br)?)
        } else {
            None
        };
        if emit_dx {
            b.output(dx, io_dt)?;
        }
        if let Some(dg_v) = dg {
            b.output(dg_v, g_dt)?;
        }
        if let Some(di_v) = dinj {
            b.output(di_v, HookDtype::F32)?;
        }
        if spec.has_weight {
            let dw = b.binary(Binary::Mul, dy.expect("dy"), xhat.expect("xhat"))?;
            b.output(dw, HookDtype::F32)?;
        }
        if spec.has_bias {
            b.output(dy.expect("dy"), HookDtype::F32)?;
        }
        if let Some(cot) = ops.cotangent_hook {
            let dx_r = round_if(b, io_dt, dx)?;
            let mut cot_sides = Vec::with_capacity(cot.sides().len());
            for (side, &arg_idx) in cot.sides().iter().zip(&cot_side_arg_indices) {
                let sid = b.declare(side.dtype, side.index)?;
                sides.push(arg_idx);
                cot_sides.push((sid, None));
            }
            let cot_outs = b.inline_program(cot, &[dx_r], &cot_sides)?;
            for (v, o) in cot_outs.into_iter().zip(cot.outputs()) {
                b.output(v, o.dtype)?;
            }
        }
        Ok(())
    };

    let num_row_reds: u8 = if is_stats_only {
        0
    } else if is_ln {
        2
    } else {
        1
    };
    let carried_count: u8 = if !can_single_reg {
        0
    } else if is_gated && spec.gate_form.is_gate_first() {
        4
    } else if is_gated {
        3
    } else {
        2
    };

    // Build Pass 1 (`lanes = 2`: `[cols, inv_cols]`).
    let mut pass1_side_indices = Vec::new();
    let pass1_program = if num_row_reds == 0 {
        String::new()
    } else {
        let prog = (|| -> Result<Program, HookError> {
            let mut b = Builder::new(2);
            let (mean, _msq, inv, mult) = read_stats(&mut b, &mut pass1_side_indices, is_ln)?;
            let t = build_col_terms(&mut b, &mut pass1_side_indices, mean, inv, mult)?;
            if is_ln {
                let r1 = b.binary(Binary::Mul, t.m, t.xhat_raw)?;
                b.output(t.m, HookDtype::F32)?;
                b.output(r1, HookDtype::F32)?;
            } else if spec.inverse_rounded {
                let mv = b.binary(Binary::Mul, t.m, t.val)?;
                let r0 = round_if(&mut b, out_dt, mv)?;
                b.output(r0, HookDtype::F32)?;
            } else {
                let r0 = b.binary(Binary::Mul, t.m, t.xhat_raw)?;
                b.output(r0, HookDtype::F32)?;
            }
            if can_single_reg {
                b.output(t.val, HookDtype::F32)?;
                b.output(t.dy, HookDtype::F32)?;
                if is_gated && spec.gate_form.is_gate_first() {
                    b.output(t.x_raw.expect("gate_first x_raw"), HookDtype::F32)?;
                    b.output(t.gate_val.expect("gate_first gate"), HookDtype::F32)?;
                } else if is_gated {
                    b.output(t.dg_after.expect("gate_after dg"), HookDtype::F32)?;
                }
            }
            b.finish_projected(&mut pass1_side_indices)
        })()
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
        prog.canonical()
    };

    // Build general Pass 2 (`lanes = 4`: `[sum0, sum1, cols, inv_cols]`).
    let mut pass2_side_indices = Vec::new();
    let pass2_program = (|| -> Result<Program, HookError> {
        let mut b = Builder::new(4);
        let sum0 = b.lane(0)?;
        let sum1 = b.lane(1)?;
        let cols = b.lane(2)?;
        let inv_cols = b.lane(3)?;
        if is_stats_only {
            pass2_side_indices.push(stat0_arg);
            let inv = b.side(HookDtype::F32, Index::ROW)?;
            let dy = read_cotangent(&mut b, &mut pass2_side_indices)?;
            let i2 = b.binary(Binary::Mul, inv, inv)?;
            let i3 = b.binary(Binary::Mul, i2, inv)?;
            let m = if spec.accurate {
                b.binary(Binary::Div, i3, cols)?
            } else {
                b.binary(Binary::Mul, i3, inv_cols)?
            };
            let p = b.binary(Binary::Mul, m, dy)?;
            let corr = b.unary(Unary::Neg, p)?;
            pass2_side_indices.push(x_arg);
            let x = b.side(io_dt, Index::ELEMENT)?;
            let dx = b.binary(Binary::Mul, corr, x)?;
            emit_p2_outputs(&mut b, &mut pass2_side_indices, dx, None, None, None)?;
            return b.finish_projected(&mut pass2_side_indices);
        }
        let (mean, msq, inv, mult) = read_stats(&mut b, &mut pass2_side_indices, is_ln)?;
        let t = build_col_terms(&mut b, &mut pass2_side_indices, mean, inv, mult)?;
        let mut dx = build_dx(&mut b, t.val, t.m, t.xhat_raw, msq, inv, mult, sum0, sum1, cols, inv_cols)?;
        let dg = if is_gated && spec.gate_form.is_gate_first() {
            let dg0 = b.binary(Binary::Mul, dx, t.x_raw.expect("x_raw"))?;
            let dg_v = b.binary(Binary::Mul, dg0, t.gslope.expect("gslope"))?;
            dx = b.binary(Binary::Mul, dx, t.gact.expect("gact"))?;
            Some(dg_v)
        } else {
            t.dg_after
        };
        emit_p2_outputs(&mut b, &mut pass2_side_indices, dx, dg, Some(t.dy), Some(t.xhat))?;
        b.finish_projected(&mut pass2_side_indices)
    })()
    .map_err(|_| RowSpecError::InvalidChainConfig)?
    .canonical();

    // Build single-reg / WPR Pass 2 (`lanes = 4 + carried_count`: zero re-reads of x/dy/gate!).
    let mut single_reg_pass2_side_indices = Vec::new();
    let single_reg_pass2_program = if !can_single_reg {
        String::new()
    } else {
        let prog = (|| -> Result<Program, HookError> {
            let mut b = Builder::new(4 + carried_count);
            let sum0 = b.lane(0)?;
            let sum1 = b.lane(1)?;
            let cols = b.lane(2)?;
            let inv_cols = b.lane(3)?;
            let val = b.lane(4)?;
            let dy = b.lane(5)?;
            let (_mean, msq, inv, mult) = read_stats(&mut b, &mut single_reg_pass2_side_indices, false)?;
            let w_opt = read_weight(&mut b, &mut single_reg_pass2_side_indices)?;
            let m = if let Some(w) = w_opt { b.binary(Binary::Mul, dy, w)? } else { dy };
            let xhat_raw = b.binary(Binary::Mul, val, inv)?;
            let mut xhat = if spec.inverse_rounded {
                b.binary(Binary::Mul, val, mult)?
            } else {
                xhat_raw
            };
            if spec.after_cast || spec.gate_form.is_rounded() {
                xhat = round_if(&mut b, out_dt, xhat)?;
            }
            let mut dx = build_dx(&mut b, val, m, xhat_raw, msq, inv, mult, sum0, sum1, cols, inv_cols)?;
            let dg = if is_gated && spec.gate_form.is_gate_first() {
                let x_raw = b.lane(6)?;
                let g = b.lane(7)?;
                let (ga, gs) = build_gate_act_and_slope(&mut b, g, spec.gate_activation, spec.accurate)?;
                let dg0 = b.binary(Binary::Mul, dx, x_raw)?;
                let dg_v = b.binary(Binary::Mul, dg0, gs)?;
                dx = b.binary(Binary::Mul, dx, ga)?;
                Some(dg_v)
            } else if is_gated {
                Some(b.lane(6)?)
            } else {
                None
            };
            emit_p2_outputs(&mut b, &mut single_reg_pass2_side_indices, dx, dg, Some(dy), Some(xhat))?;
            b.finish_projected(&mut single_reg_pass2_side_indices)
        })()
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
        prog.canonical()
    };

    let warps = bwd_plan.warps_per_block;
    let stage_smem_bytes = if wpr_multi_elems > 0 {
        warp_partial_bytes(warps, spec.row_width_hint, partial_rows) as u32
    } else if bwd.warp_per_row && warps == 1 {
        0
    } else if partial_rows > 0 {
        bwd_plan.stage_smem_bytes
    } else {
        0
    };
    let reduce_scratch_bytes = persistent_reduce_scratch(
        warps, bwd.warp_per_row, num_row_reds > 0 || has_inject, stage_smem_bytes,
    );
    let smem_bytes = reduce_scratch_bytes + stage_smem_bytes;

    build_tiled_row_persistent_reduce_program(RowPersistentReduceConfig {
        name: kernel_name,
        variant: LaunchVariant::Backward,
        block_threads: bwd_plan.threads_per_block,
        min_cta_per_sm: bwd_plan.min_cta_per_sm,
        row_width_hint: spec.row_width_hint,
        accurate: spec.accurate,
        uses_pdl: spec.uses_pdl,
        pass1_program,
        pass1_side_indices,
        pass2_program,
        pass2_side_indices,
        single_reg_pass2_program,
        single_reg_pass2_side_indices,
        num_row_reds,
        carried_count,
        inputs,
        outputs,
        stage_smem_bytes,
        smem_bytes,
        warp_per_row: bwd.warp_per_row,
        single_reg_eligible: can_single_reg,
        single_reg_col_align: bwd.single_reg_col_align,
        wpr_multi_elems,
    })
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans a Stage 4 backward row-norm kernel (hardware plan + ISA legality + [`FormalKernelAbi`])
/// without emitting PTX or running protocol audit.
pub fn plan_row_norm_bwd_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_bwd_with_operands(spec, RowNormOperands::default(), facts)
}

/// Plans a Stage 4 backward row-norm kernel with an optional post-cotangent `codegen::hooks::Program`.
pub fn plan_row_norm_bwd_hooked(
    spec: RowNormSpec,
    cotangent: Option<&Program>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_bwd_with_operands(
        spec,
        RowNormOperands { cotangent_hook: cotangent, ..Default::default() },
        facts,
    )
}

/// Plans a Stage 4 backward row-norm kernel with explicit per-operand dtypes, optional epilogue
/// derivative hook, and optional post-`dx` cotangent hook.
pub fn plan_row_norm_bwd_with_operands<'a>(
    spec: RowNormSpec,
    ops: impl Into<RowNormBackward<'a>>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let tiled = build_row_norm_bwd_tiled_program(spec, ops.into(), facts)?;
    plan_tiled_row_persistent_reduce_program(&tiled, facts)
}

pub fn emit_row_norm_bwd_ptx_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_row_norm_bwd_ptx_with_operands(spec, RowNormOperands::default(), facts)
}

/// Emits a certified Stage 4 backward row-norm kernel with an optional post-cotangent consumer
/// `Program` (`lanes == 1`: rounded-then-widened `dx` after `ds` add; `p_dx` stored unchanged and
/// every `Program` output stored to an extra `[R, C]` result `p_hook_o0..`).
pub fn emit_row_norm_bwd_ptx_hooked(
    spec: RowNormSpec,
    cotangent: Option<&Program>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_row_norm_bwd_ptx_with_operands(
        spec,
        RowNormOperands { cotangent_hook: cotangent, ..Default::default() },
        facts,
    )
}

/// Emits a certified Stage 4 backward row-norm kernel with explicit per-operand dtypes, optional
/// 1-lane epilogue derivative `epilogue_hook` (`y_pre -> f'(y_pre)` multiplied into `dy`), and
/// optional post-`dx` `cotangent_hook`, lowered directly through `TiledProgram` (`RowPersistentReduce`).
pub fn emit_row_norm_bwd_ptx_with_operands<'a>(
    spec: RowNormSpec,
    ops: impl Into<RowNormBackward<'a>>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let tiled = build_row_norm_bwd_tiled_program(spec, ops.into(), facts)?;
    emit_tiled_row_persistent_reduce_kernel(&tiled, Emitter::RowNormBackward, facts)
}
