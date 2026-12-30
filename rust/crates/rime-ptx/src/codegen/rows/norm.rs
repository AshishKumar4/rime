//! Unified Stage 4 Row Normalization emitter (Forward & Backward, `sm_80` through `sm_120a`).
//!
//! Absorbs RMSNorm, LayerNorm, pre-norm residual seams (`stream_rms_norm` + grouped mHC injected
//! residual seams), all 4 Gated RMSNorm forms (`gate_after`/`gate_first` × `rounded`, `silu`/`sigmoid`),
//! periodic-weight QK-norm/stream-norm, and fused post-norm dynamic FP8 E4M3 quantization into
//! ONE vectorized, SMEM-staged, persistent-backward direct PTX emitter with zero static width caps.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::{Dtype as HookDtype, Extent, Kind, Program};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    RowAbiTables, RowHookRole, check_param_budget, declare_rms_cotangent_outputs, declare_sides,
    emit_load_output_ptrs, emit_load_side_ptrs, emit_program_at, emit_store_row_output,
    hooks_symbol_tag, validate_row_program,
};
use crate::codegen::rows::plan::{
    ResidualMode, RowCacheTier, RowLaunchPlan, RowNormEpilogue, RowNormKind, RowNormSpec,
    RowSpecError, validate_row_norm_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_b32_global_load_to_f32, emit_b32_global_store_from_f32,
    emit_block_reduce_f32, emit_gate_act_f32, emit_or_aligned_ptr, emit_pack_f32s_to_b32s,
    emit_round_to_io_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_smem_scalar_load_to_f32, emit_smem_scalar_store_from_f32, emit_unpack_b32s_to_f32s,
    emit_v2_global_load_to_f32, emit_v2_global_store_from_f32, emit_v4_global_load_to_f32,
    emit_v4_global_store_from_f32, emit_v4_smem_load_to_f32, emit_v4_smem_store_from_f32,
    emit_vec_global_load_matching, emit_vec_global_store_matching, emit_warp_reduce_f32,
    finalize_planned_row_kernel, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
    row_legalize_dtype,
};
use crate::codegen::tma::BufferDType;

/// Copyable operand-width and supplied-total modifiers for [`RowNormSpec`] used by cost pricing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RowNormPriceOpts {
    pub out_dtype: Option<ReductionIoDType>,
    pub weight_dtype: Option<ReductionIoDType>,
    pub gate_dtype: Option<ReductionIoDType>,
    pub branch_dtype: Option<ReductionIoDType>,
    pub has_total: bool,
    pub emit_msq: bool,
    pub has_dy_add: bool,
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

/// Unified backward row-norm geometry, WPR, and single/two-chunk register-resident eligibility
/// shared across pricing, ABI planning, and PTX emission.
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
    /// `true` when packed-BF16/F16 two-chunk register-resident persistent backward (`cols <= 2 * threads * vlen`)
    /// is emitted alongside single-chunk `single_reg`.
    pub two_chunk_reg_eligible: bool,
    pub single_reg_col_align: u32,
}

impl RowNormBwdPlan {
    /// Whether the single-chunk register-resident backward fast path activates at runtime width `cols`.
    pub const fn single_reg_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        if !self.single_reg_eligible || self.two_chunk_reg_eligible || cols == 0 {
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

    /// Whether the two-chunk packed-BF16/F16 register-resident persistent backward fast path
    /// activates at runtime width `cols` (`cols <= 2 * threads * vlen`).
    pub const fn two_chunk_reg_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        if !self.two_chunk_reg_eligible || cols == 0 {
            return false;
        }
        let io_vlen = 16 / spec.io_dtype.element_bytes();
        cols <= self.launch.threads_per_block * io_vlen * 2
            && cols.is_multiple_of(self.single_reg_col_align)
    }

    /// Whether backward execution keeps the row and persistent `dw` accumulators in registers
    /// (single-chunk, two-chunk, or WPR), eliminating Pass-2 HBM rereads and SMEM partial RMW.
    pub const fn reg_resident_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        self.single_reg_at_cols(spec, cols) || self.two_chunk_reg_at_cols(spec, cols)
    }

    /// Whether general-path persistent `dw`/`db` partial accumulators fit in SMEM at width `cols`
    /// (matching `norm.rs`'s `%p_smem` predicate for both multi-warp WPR and general backward).
    pub const fn partial_smem_at_cols(self, spec: RowNormSpec, cols: u32) -> bool {
        let partial_rows = (spec.has_weight as u64) + (spec.has_bias as u64);
        if partial_rows == 0 || self.launch.stage_smem_bytes == 0 || self.reg_resident_at_cols(spec, cols) {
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
    let single_reg_eligible = !warp_per_row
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
            let smem_cta = plan
                .launch
                .total_smem_bytes
                .saturating_add(facts.reserved_smem_per_cta);
            let max_by_smem = if smem_cta > 0 { facts.smem_per_sm / smem_cta } else { 32 };
            let max_by_regs = facts.block_registers / (plan.launch.threads_per_block * 64);
            let max_by_threads = (facts.resident_threads / 2) / plan.launch.threads_per_block;
            let mut target = if max_by_regs < max_by_threads { max_by_regs } else { max_by_threads };
            if max_by_smem < target {
                target = max_by_smem;
            }
            if facts.resident_blocks < target {
                target = facts.resident_blocks;
            }
            if target > plan.launch.min_cta_per_sm {
                plan.launch.min_cta_per_sm = target;
            }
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
        && spec.row_width_hint > 0
        && spec.row_width_hint.is_multiple_of(32)
    {
        let e = spec.row_width_hint / 32;
        if matches!(e, 1 | 2 | 4 | 8) { Some(e) } else { None }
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
    let need_smem = (partial_rows as u64)
        * (launch.warps_per_block as u64)
        * (spec.row_width_hint as u64)
        * 4;
    let wpr_multi_elems = if wpr_multi_candidate && (launch.stage_smem_bytes as u64) >= need_smem {
        elems_opt
    } else {
        None
    };
    let warp_per_row = wpr_multi_elems.is_some()
        || (elems_opt.is_some() && launch.warps_per_block == 1);
    let single_reg_eligible = !matches!(spec.epilogue, RowNormEpilogue::StatsOnly)
        && !opts.has_epilogue_hook
        && cot_vec_ok;
    // Multi-output cotangent hooks hold an extra vector output bank (`%f_hko`) alongside the
    // single-register/vectorized backward accumulators, exceeding the 64-reg/thread ceiling forced
    // by `minnctapersm = 2` at 512+ threads/CTA.
    if opts.has_cotangent_hook && opts.cotangent_vec_outs != 1 && launch.threads_per_block >= 512 {
        launch.min_cta_per_sm = 1;
    }
    let io_vlen = 16 / spec.io_dtype.element_bytes();
    let max_single_cols = launch.threads_per_block * io_vlen;
    let two_chunk_reg_eligible = single_reg_eligible
        && !opts.has_cotangent_hook
        && !warp_per_row
        && launch.warps_per_block > 1
        && matches!(spec.kind, RowNormKind::RmsNorm)
        && !spec.gate_form.is_gated()
        && !spec.has_bias
        && matches!(spec.io_dtype, ReductionIoDType::Bf16 | ReductionIoDType::F16)
        && matches!(opts.out_dtype(spec), ReductionIoDType::Bf16 | ReductionIoDType::F16)
        && spec.row_width_hint > max_single_cols
        && spec.row_width_hint <= max_single_cols * 2;
    let single_reg_col_align = norm_single_reg_col_align(spec);
    let mut plan = RowNormBwdPlan {
        launch,
        wpr_multi_elems,
        warp_per_row,
        single_reg_eligible,
        two_chunk_reg_eligible,
        single_reg_col_align,
    };
    let smem_cta = plan
        .launch
        .total_smem_bytes
        .saturating_add(facts.reserved_smem_per_cta);
    let max_by_smem = if smem_cta > 0 {
        facts.smem_per_sm / smem_cta
    } else {
        32
    };
    if wpr_multi_elems.is_none()
        && matches!(spec.kind, RowNormKind::RmsNorm)
        && !spec.gate_form.is_gated()
        && !spec.has_bias
        && plan.launch.threads_per_block >= 128
    {
        if plan.single_reg_at_cols(spec, spec.row_width_hint)
            && !(opts.has_cotangent_hook && opts.cotangent_vec_outs != 1 && plan.launch.threads_per_block >= 512)
        {
            let reg_budget = if opts.has_cotangent_hook { 96 } else { 64 };
            let max_by_regs = facts.block_registers / (plan.launch.threads_per_block * reg_budget);
            let max_by_threads = (facts.resident_threads / 2) / plan.launch.threads_per_block;
            let mut target = if max_by_regs < max_by_threads { max_by_regs } else { max_by_threads };
            if max_by_smem < target {
                target = max_by_smem;
            }
            if target > plan.launch.min_cta_per_sm {
                plan.launch.min_cta_per_sm = target;
            }
        } else if plan.two_chunk_reg_at_cols(spec, spec.row_width_hint) {
            let max_by_regs = facts.block_registers / (plan.launch.threads_per_block * 80);
            let max_by_threads = (facts.resident_threads * 3 / 8) / plan.launch.threads_per_block;
            let mut target = if max_by_regs < max_by_threads { max_by_regs } else { max_by_threads };
            if max_by_smem < target {
                target = max_by_smem;
            }
            if target > plan.launch.min_cta_per_sm {
                plan.launch.min_cta_per_sm = target;
            }
        }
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
    /// Backward non-stats-only only: absorb a second cotangent term `p_dy2` (`dy = round(dy + dy2)`).
    pub has_dy_add: bool,
    /// Forward activation epilogue (`1`-lane `y_pre -> y`) or backward epilogue derivative
    /// (`1`-lane `y_pre -> f'(y_pre)` multiplied into `dy`).
    pub epilogue_hook: Option<&'a Program>,
    /// Backward only: post-`dx` element program absorbing residual cotangent sums (`hook=`).
    pub cotangent_hook: Option<&'a Program>,
    /// Backward with `cotangent_hook` only: omit `p_dx` from the kernel ABI and skip writing `dx`
    /// when `dx` is consumed strictly inside `cotangent_hook`.
    pub omit_dx: bool,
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
            has_dy_add: self.has_dy_add,
            has_epilogue_hook: self.epilogue_hook.is_some(),
            has_cotangent_hook: self.cotangent_hook.is_some(),
            omit_dx: self.omit_dx,
            cotangent_vec_outs,
            cotangent_out_bytes_per_elem: 0,
            cotangent_side_bytes: 0,
            cotangent_narrow_convs_per_elem: 0,
        }
    }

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

    fn legalize_dtype(self, spec: RowNormSpec) -> ReductionIoDType {
        row_legalize_dtype(
            spec.io_dtype,
            &[
                self.out_dtype(spec),
                self.weight_dtype(spec),
                self.gate_dtype(spec),
                self.branch_dtype(spec),
            ],
        )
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
    if ops.has_dy_add && (!backward || matches!(spec.epilogue, RowNormEpilogue::StatsOnly)) {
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

fn emit_elems_global_load_to_f32(
    body: &mut Vec<String>,
    regs: &[&str],
    base_reg: &str,
    op_dtype: ReductionIoDType,
) {
    let elems = regs.len() as u32;
    let lane_bytes = elems * op_dtype.element_bytes();
    body.push(format!("mul.wide.u32 %rd_coff, %r_lane, {lane_bytes};"));
    body.push(format!("add.u64 %rd_ptr2, {base_reg}, %rd_coff;"));
    match (elems, op_dtype) {
        (1, _) => emit_scalar_load_to_f32(body, regs[0], "%rd_ptr2", op_dtype),
        (2, ReductionIoDType::F32) => emit_v2_global_load_to_f32(body, &regs[0..2], "%rd_ptr2", op_dtype),
        (2, _) => emit_b32_global_load_to_f32(body, &regs[0..2], "%rd_ptr2", op_dtype),
        (4, ReductionIoDType::F32) => emit_v4_global_load_to_f32(body, &regs[0..4], "%rd_ptr2", op_dtype),
        (4, _) => emit_v2_global_load_to_f32(body, &regs[0..4], "%rd_ptr2", op_dtype),
        (8, ReductionIoDType::F32) => {
            emit_v4_global_load_to_f32(body, &regs[0..4], "%rd_ptr2", op_dtype);
            body.push("add.u64 %rd_ptr2, %rd_ptr2, 16;".into());
            emit_v4_global_load_to_f32(body, &regs[4..8], "%rd_ptr2", op_dtype);
        }
        (8, _) => emit_v4_global_load_to_f32(body, &regs[0..8], "%rd_ptr2", op_dtype),
        _ => unreachable!("unsupported warp-per-row elements per lane: {elems}"),
    }
}

fn emit_elems_global_store_from_f32(
    body: &mut Vec<String>,
    base_reg: &str,
    regs: &[&str],
    op_dtype: ReductionIoDType,
) {
    let elems = regs.len() as u32;
    let lane_bytes = elems * op_dtype.element_bytes();
    body.push(format!("mul.wide.u32 %rd_coff, %r_lane, {lane_bytes};"));
    body.push(format!("add.u64 %rd_optr, {base_reg}, %rd_coff;"));
    match (elems, op_dtype) {
        (1, _) => emit_scalar_store_from_f32(body, "%rd_optr", regs[0], op_dtype),
        (2, ReductionIoDType::F32) => emit_v2_global_store_from_f32(body, "%rd_optr", &regs[0..2], op_dtype),
        (2, _) => emit_b32_global_store_from_f32(body, "%rd_optr", &regs[0..2], op_dtype),
        (4, ReductionIoDType::F32) => emit_v4_global_store_from_f32(body, "%rd_optr", &regs[0..4], op_dtype),
        (4, _) => emit_v2_global_store_from_f32(body, "%rd_optr", &regs[0..4], op_dtype),
        (8, ReductionIoDType::F32) => {
            emit_v4_global_store_from_f32(body, "%rd_optr", &regs[0..4], op_dtype);
            body.push("add.u64 %rd_optr, %rd_optr, 16;".into());
            emit_v4_global_store_from_f32(body, "%rd_optr", &regs[4..8], op_dtype);
        }
        (8, _) => emit_v4_global_store_from_f32(body, "%rd_optr", &regs[0..8], op_dtype),
        _ => unreachable!("unsupported warp-per-row elements per lane: {elems}"),
    }
}

const X_VEC_REGS: [&str; 8] = [
    "%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7",
];
const B_VEC_REGS: [&str; 8] = [
    "%f_b0", "%f_b1", "%f_b2", "%f_b3", "%f_b4", "%f_b5", "%f_b6", "%f_b7",
];
const G_VEC_REGS: [&str; 8] = [
    "%f_g0", "%f_g1", "%f_g2", "%f_g3", "%f_g4", "%f_g5", "%f_g6", "%f_g7",
];
const W_VEC_REGS: [&str; 8] = [
    "%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7",
];
const O_VEC_REGS: [&str; 8] = [
    "%f_o0", "%f_o1", "%f_o2", "%f_o3", "%f_o4", "%f_o5", "%f_o6", "%f_o7",
];
const DW_VEC_REGS: [&str; 8] = [
    "%f_dw0", "%f_dw1", "%f_dw2", "%f_dw3", "%f_dw4", "%f_dw5", "%f_dw6", "%f_dw7",
];
const W2_VEC_REGS: [&str; 8] = [
    "%f_w2_0", "%f_w2_1", "%f_w2_2", "%f_w2_3", "%f_w2_4", "%f_w2_5", "%f_w2_6", "%f_w2_7",
];
const DW2_VEC_REGS: [&str; 8] = [
    "%f_dw2_0", "%f_dw2_1", "%f_dw2_2", "%f_dw2_3", "%f_dw2_4", "%f_dw2_5", "%f_dw2_6", "%f_dw2_7",
];
const BX0_REGS: [&str; 4] = ["%b_x0", "%b_x1", "%b_x2", "%b_x3"];
const BX1_REGS: [&str; 4] = ["%b_x4", "%b_x5", "%b_x6", "%b_x7"];
const BDY0_REGS: [&str; 4] = ["%b_dy0", "%b_dy1", "%b_dy2", "%b_dy3"];
const BDY1_REGS: [&str; 4] = ["%b_dy4", "%b_dy5", "%b_dy6", "%b_dy7"];
const DB_VEC_REGS: [&str; 8] = [
    "%f_db0", "%f_db1", "%f_db2", "%f_db3", "%f_db4", "%f_db5", "%f_db6", "%f_db7",
];

fn norm_kernel_name(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    backward: bool,
    warp_per_row_warps: Option<u32>,
    threads: u32,
    min_cta: u32,
    two_chunk: bool,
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
    if ops.has_dy_add {
        ext.push_str("_dy2");
    }
    if ops.stat_is_inv {
        ext.push_str("_sinv");
    }
    if ops.omit_dx {
        ext.push_str("_nodx");
    }
    if let Some(warps) = warp_per_row_warps {
        ext.push_str(&format!("_wpr{warps}"));
    }
    if two_chunk {
        ext.push_str("_2c");
    }
    ext.push_str(&format!("_t{threads}_mc{min_cta}"));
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
    crate::codegen::ir::kernel_symbol_for(
        &format!("rime_rows_{}_{}_{}", spec.kind.tag(), dir, spec.io_dtype.tag()),
        &spec_key,
        spec.target_sm,
        !backward,
    )
}

fn common_norm_reg_decls() -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_eps", "%f_cols", "%f_inv_cols", "%f_acc0", "%f_acc1", "%f_acc2", "%f_val",
                "%f_res", "%f_inj", "%f_gate", "%f_gact", "%f_gslope", "%f_sig_tmp", "%f_one_m_sig",
                "%f_shfl", "%f_wacc", "%f_sum0", "%f_sum1", "%f_mean", "%f_ex2", "%f_neg_m",
                "%f_var", "%f_msq", "%f_std", "%f_inv", "%f_mult", "%f_w", "%f_b", "%f_dy",
                "%f_ds", "%f_dx", "%f_dg", "%f_xhat", "%f_xhat_raw", "%f_m", "%f_corr", "%f_slope", "%f_dw",
                "%f_db", "%f_absmax", "%f_aval", "%f_row_absmax", "%f_scale_val", "%f_qscale", "%f_ypre",
                "%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7",
                "%f_b0", "%f_b1", "%f_b2", "%f_b3", "%f_b4", "%f_b5", "%f_b6", "%f_b7",
                "%f_g0", "%f_g1", "%f_g2", "%f_g3", "%f_g4", "%f_g5", "%f_g6", "%f_g7",
                "%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7",
                "%f_o0", "%f_o1", "%f_o2", "%f_o3", "%f_o4", "%f_o5", "%f_o6", "%f_o7",
                "%f_dw0", "%f_dw1", "%f_dw2", "%f_dw3", "%f_dw4", "%f_dw5", "%f_dw6", "%f_dw7",
                "%f_db0", "%f_db1", "%f_db2", "%f_db3", "%f_db4", "%f_db5", "%f_db6", "%f_db7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_ncta", "%r_cta", "%r_res_id", "%r_b_row",
                "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_stage_base", "%r_db_stage_base",
                "%r_wpr_dw_base", "%r_wpr_db_base",
                "%r_soff", "%r_saddr", "%r_col", "%r_vcol", "%r_vbytes", "%r_row_bytes",
                "%r_align", "%r_cvt", "%r_hcol",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_y", "%rd_stream", "%rd_stat0", "%rd_stat1", "%rd_scale_out",
                "%rd_w", "%rd_b", "%rd_branch", "%rd_inject", "%rd_gate", "%rd_total", "%rd_dy", "%rd_dy2", "%rd_ds",
                "%rd_dx", "%rd_dgate", "%rd_dinject", "%rd_dw", "%rd_db", "%rd_smem_tmp",
                "%rd_row_el", "%rd_row_off", "%rd_x_row", "%rd_y_row", "%rd_stream_row",
                "%rd_branch_row", "%rd_gate_row", "%rd_w_row", "%rd_b_row", "%rd_dy_row", "%rd_dy2_row",
                "%rd_ds_row", "%rd_dx_row", "%rd_dgate_row", "%rd_dw_row", "%rd_db_row",
                "%rd_coff", "%rd_ptr", "%rd_ptr2", "%rd_optr", "%rd_stat_off", "%rd_or_ptrs",
                "%rd_row", "%rd_row_step", "%rd_rows",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_sig_zero",
                "%p_vec", "%p_smem", "%p_single", "%p_active",
            ],
        ),
    ]
}

fn emit_weight_transform(
    body: &mut Vec<String>,
    w_reg: &str,
    spec: RowNormSpec,
    weight_dtype: ReductionIoDType,
    out_dtype: ReductionIoDType,
) {
    if spec.weight_offset {
        body.push(format!("add.f32 {w_reg}, {w_reg}, 0f3f800000;"));
        emit_round_to_io_f32(body, w_reg, weight_dtype);
    }
    if spec.gate_form.is_rounded() {
        emit_round_to_io_f32(body, w_reg, out_dtype);
    }
}

/// Emits forward norm element computation into `val_reg` (given `x_reg`, optional `w_reg`,
/// optional `b_reg`, optional `g_reg`, `%f_mean`, `%f_mult`).
fn emit_fwd_norm_elem(
    body: &mut Vec<String>,
    val_reg: &str,
    w_reg: Option<&str>,
    b_reg: Option<&str>,
    g_reg: Option<&str>,
    spec: RowNormSpec,
    out_dtype: ReductionIoDType,
) {
    if matches!(spec.kind, RowNormKind::LayerNorm) {
        body.push(format!("sub.f32 {val_reg}, {val_reg}, %f_mean;"));
    }
    if spec.weight_first && spec.has_weight && !spec.after_cast && !spec.gate_form.is_rounded() {
        let w = w_reg.expect("has_weight");
        body.push(format!("mul.f32 %f_m, %f_mult, {w};"));
        body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_m;"));
    } else {
        body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_mult;"));
        // Dew `norm_swiglu.py:725-733` rounds `x * mult` before `* w` only when weighted.
        if spec.has_weight && (spec.after_cast || spec.gate_form.is_rounded()) {
            emit_round_to_io_f32(body, val_reg, out_dtype);
        }
        if let Some(w) = w_reg {
            body.push(format!("mul.f32 {val_reg}, {val_reg}, {w};"));
        }
    }
    if let Some(b) = b_reg {
        body.push(format!("add.f32 {val_reg}, {val_reg}, {b};"));
    }
    if spec.gate_form.is_gated() && !spec.gate_form.is_gate_first() {
        let g = g_reg.expect("gated");
        if spec.gate_form.is_rounded() {
            emit_round_to_io_f32(body, val_reg, out_dtype);
        }
        emit_gate_act_f32(body, g, "%f_gact", None, spec.gate_activation, spec.accurate);
        body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_gact;"));
    }
}

/// Emits one complete certified Stage 4 forward row-norm kernel (RMSNorm / LayerNorm /
/// StreamRmsNorm / Injected mHC seam / GatedRMSNorm 4 forms / periodic QK-norm / FP8 quantize).
pub fn emit_row_norm_fwd_ptx(spec: RowNormSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_norm_fwd_ptx_with_operands(spec, RowNormOperands::default(), facts)
}

fn emit_u32_div_or_rem_const(
    body: &mut Vec<String>,
    dst: &str,
    src: &str,
    divisor: u32,
    is_rem: bool,
) {
    if divisor.is_power_of_two() {
        if is_rem {
            body.push(format!("and.b32 {dst}, {src}, {};", divisor - 1));
        } else {
            body.push(format!("shr.u32 {dst}, {src}, {};", divisor.trailing_zeros()));
        }
    } else if is_rem {
        body.push(format!("rem.u32 {dst}, {src}, {divisor};"));
    } else {
        body.push(format!("div.u32 {dst}, {src}, {divisor};"));
    }
}

fn plan_row_norm_fwd_inner(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(RowNormFwdPlan, PlannedRowKernel), RowSpecError> {
    validate_row_norm_operands(spec, ops, false, facts)?;
    let fwd = derive_row_norm_fwd_plan(spec, ops.price_opts(), facts)?;
    let (params, formal_abi) = build_norm_fwd_abi_and_params(spec, ops, fwd.launch, fwd.warp_per_row)?;
    let planned = plan_row_kernel(
        spec.target_sm,
        ops.legalize_dtype(spec),
        fwd.launch.threads_per_block,
        fwd.launch.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((fwd, planned))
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
    plan_row_norm_fwd_inner(spec, ops, facts).map(|(_, planned)| planned)
}

pub fn emit_row_norm_fwd_ptx_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_row_norm_fwd_ptx_with_operands(spec, RowNormOperands::default(), facts)
}

/// Emits a certified Stage 4 forward row-norm kernel with explicit per-operand dtypes, optional
/// pre-computed sum-of-squares `total` (skipping Pass 1), and optional activation `epilogue_hook`.
pub fn emit_row_norm_fwd_ptx_with_operands(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (fwd, planned) = plan_row_norm_fwd_inner(spec, ops, facts)?;
    let plan = fwd.launch;
    let warp_per_row = fwd.warp_per_row;
    let kernel_name = norm_kernel_name(
        spec,
        ops,
        false,
        warp_per_row.then_some(plan.warps_per_block),
        plan.threads_per_block,
        plan.min_cta_per_sm,
        false,
    );
    let io_bytes = spec.io_dtype.element_bytes();
    let out_dtype = ops.out_dtype(spec);
    let weight_dtype = ops.weight_dtype(spec);
    let gate_dtype = ops.gate_dtype(spec);
    let branch_dtype = ops.branch_dtype(spec);
    let out_bytes = out_dtype.element_bytes();
    let w_bytes = weight_dtype.element_bytes();
    let g_bytes = gate_dtype.element_bytes();
    let br_bytes = branch_dtype.element_bytes();
    let vlen = plan.vec_elems as usize;
    let stride = plan.threads_per_block;
    let vstride_bytes = stride * 16;
    let has_stream = !matches!(spec.residual, ResidualMode::None);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let is_gated = spec.gate_form.is_gated();
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let stage_off = plan.reduce_scratch_bytes;
    let stage_cap = plan.stage_smem_bytes;
    // Gate-first stages unrounded FP32 (`x * act(gate)`) so staged and streaming passes agree bit-for-bit.
    let stage_dtype = if spec.gate_form.is_gate_first() {
        ReductionIoDType::F32
    } else {
        spec.io_dtype
    };
    let stage_elem_bytes = stage_dtype.element_bytes();
    let can_vec_p1 = !ops.has_total;
    let can_vec_p2 = !is_stats_only;

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 vectorized SMEM-staged row normalization (forward)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    if !is_stats_only {
        body.push("ld.param.u64 %rd_y, [p_y]; cvta.to.global.u64 %rd_y, %rd_y;".into());
    }
    if has_stream {
        body.push("ld.param.u64 %rd_stream, [p_stream]; cvta.to.global.u64 %rd_stream, %rd_stream;".into());
    }
    body.push("ld.param.u64 %rd_stat0, [p_stat0]; cvta.to.global.u64 %rd_stat0, %rd_stat0;".into());
    let has_stat1 = is_ln || (is_stats_only && ops.emit_msq);
    if has_stat1 {
        body.push("ld.param.u64 %rd_stat1, [p_stat1]; cvta.to.global.u64 %rd_stat1, %rd_stat1;".into());
    }
    if is_fp8 {
        body.push("ld.param.u64 %rd_scale_out, [p_scale_out]; cvta.to.global.u64 %rd_scale_out, %rd_scale_out;".into());
    }
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if spec.has_bias {
        body.push("ld.param.u64 %rd_b, [p_b]; cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if has_stream {
        body.push("ld.param.u64 %rd_branch, [p_branch]; cvta.to.global.u64 %rd_branch, %rd_branch;".into());
    }
    if has_inject {
        body.push("ld.param.u64 %rd_inject, [p_inject]; cvta.to.global.u64 %rd_inject, %rd_inject;".into());
    }
    if is_gated {
        body.push("ld.param.u64 %rd_gate, [p_gate]; cvta.to.global.u64 %rd_gate, %rd_gate;".into());
    }
    if ops.has_total {
        body.push("ld.param.u64 %rd_total, [p_total]; cvta.to.global.u64 %rd_total, %rd_total;".into());
    }
    if let Some(ep) = ops.epilogue_hook {
        emit_load_side_ptrs(&mut body, ep.sides().len(), RowHookRole::Formed);
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("ld.param.f32 %f_eps, [p_eps];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    if warp_per_row {
        if plan.warps_per_block == 1 {
            body.push("mov.u32 %r_row, %ctaid.x;".into());
        } else {
            body.push("mov.u32 %r_cta, %ctaid.x;".into());
            body.push(format!(
                "mad.lo.u32 %r_row, %r_cta, {}, %r_warp;",
                plan.warps_per_block
            ));
        }
        body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    } else {
        body.push("mov.u32 %r_row, %ctaid.x;".into());
        body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
        body.push("mov.u64 %rd_smem_tmp, smem_row;".into());
        body.push("cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));
    }

    // Row pointer arithmetic (each operand uses its own storage width).
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {io_bytes};"));
    body.push("add.u64 %rd_x_row, %rd_x, %rd_row_off;".into());
    if !is_stats_only && !is_fp8 {
        if out_bytes == io_bytes {
            body.push("add.u64 %rd_y_row, %rd_y, %rd_row_off;".into());
        } else {
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_el, {out_bytes};"));
            body.push("add.u64 %rd_y_row, %rd_y, %rd_ptr;".into());
        }
    } else if is_fp8 {
        body.push("add.u64 %rd_y_row, %rd_y, %rd_row_el;".into());
    }
    if has_stream {
        body.push("add.u64 %rd_stream_row, %rd_stream, %rd_row_off;".into());
        if has_inject {
            emit_u32_div_or_rem_const(&mut body, "%r_b_row", "%r_row", spec.inject_group_size, false);
            body.push("mul.wide.u32 %rd_ptr, %r_b_row, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {br_bytes};"));
            body.push("add.u64 %rd_branch_row, %rd_branch, %rd_ptr;".into());
            body.push("mul.wide.u32 %rd_ptr, %r_row, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_inject, %rd_ptr;".into());
            body.push("ld.global.f32 %f_inj, [%rd_ptr];".into());
        } else if br_bytes == io_bytes {
            body.push("add.u64 %rd_branch_row, %rd_branch, %rd_row_off;".into());
        } else {
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_el, {br_bytes};"));
            body.push("add.u64 %rd_branch_row, %rd_branch, %rd_ptr;".into());
        }
    }
    if is_gated {
        if g_bytes == io_bytes {
            body.push("add.u64 %rd_gate_row, %rd_gate, %rd_row_off;".into());
        } else {
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_el, {g_bytes};"));
            body.push("add.u64 %rd_gate_row, %rd_gate, %rd_ptr;".into());
        }
    }
    if spec.has_weight || spec.has_bias {
        if spec.weight_period == 1 {
            if spec.has_weight {
                body.push("mov.u64 %rd_w_row, %rd_w;".into());
            }
            if spec.has_bias {
                body.push("mov.u64 %rd_b_row, %rd_b;".into());
            }
        } else {
            emit_u32_div_or_rem_const(&mut body, "%r_res_id", "%r_row", spec.weight_period, true);
            body.push("mul.wide.u32 %rd_ptr, %r_res_id, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {w_bytes};"));
            if spec.has_weight {
                body.push("add.u64 %rd_w_row, %rd_w, %rd_ptr;".into());
            }
            if spec.has_bias {
                body.push("add.u64 %rd_b_row, %rd_b, %rd_ptr;".into());
            }
        }
    }

    // Helper: emit effective scalar load of x[col] (+ residual + gate_first) into %f_val, optionally staging.
    // On reread passes (`!write_stream_and_stage`), residual norms read the already-formed `%rd_stream_row`
    // directly (matching `emit_vec_load_and_norm`), avoiding a duplicate `%rd_branch_row` load and add.
    let emit_load_eff_scalar = |body: &mut Vec<String>, write_stream_and_stage: bool| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {io_bytes};"));
        if has_stream && !write_stream_and_stage {
            body.push("add.u64 %rd_ptr, %rd_stream_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
        } else {
            body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
            if has_stream {
                if br_bytes == io_bytes {
                    body.push("add.u64 %rd_ptr2, %rd_branch_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {br_bytes}; add.u64 %rd_ptr2, %rd_branch_row, %rd_ptr2;"));
                }
                emit_scalar_load_to_f32(body, "%f_res", "%rd_ptr2", branch_dtype);
                if has_inject {
                    body.push("mul.f32 %f_res, %f_res, %f_inj;".into());
                    emit_round_to_io_f32(body, "%f_res", spec.io_dtype);
                }
                body.push("add.f32 %f_val, %f_val, %f_res;".into());
                emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
                body.push("add.u64 %rd_ptr2, %rd_stream_row, %rd_coff;".into());
                emit_scalar_store_from_f32(body, "%rd_ptr2", "%f_val", spec.io_dtype);
            }
        }
        if spec.gate_form.is_gate_first() {
            if g_bytes == io_bytes {
                body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {g_bytes}; add.u64 %rd_ptr2, %rd_gate_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_gate", "%rd_ptr2", gate_dtype);
            emit_gate_act_f32(body, "%f_gate", "%f_gact", None, spec.gate_activation, spec.accurate);
            body.push("mul.f32 %f_val, %f_val, %f_gact;".into());
        }
        if write_stream_and_stage && stage_cap > 0 {
            body.push("@!%p_smem bra L_skip_st_sc;".into());
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {stage_elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_store_from_f32(body, "%r_saddr", "%f_val", stage_dtype);
            body.push("L_skip_st_sc:".into());
        }
    };

    let emit_fwd_stat_store = |body: &mut Vec<String>, pred_reg: &str, tid_reg: &str, skip_label: &str| {
        if !is_stats_only {
            body.push("mov.f32 %f_mult, %f_inv;".into());
            if spec.inverse_rounded {
                emit_round_to_io_f32(body, "%f_mult", out_dtype);
            }
        }
        body.push(format!("setp.eq.u32 {pred_reg}, {tid_reg}, 0; @!{pred_reg} bra {skip_label};"));
        body.push("mul.wide.u32 %rd_stat_off, %r_row, 4;".into());
        body.push("add.u64 %rd_optr, %rd_stat0, %rd_stat_off;".into());
        if is_ln {
            body.push("st.global.f32 [%rd_optr], %f_mean;".into());
            body.push("add.u64 %rd_optr, %rd_stat1, %rd_stat_off;".into());
            body.push("st.global.f32 [%rd_optr], %f_msq;".into());
        } else if is_stats_only && ops.emit_msq {
            body.push("st.global.f32 [%rd_optr], %f_inv;".into());
            body.push("add.u64 %rd_optr, %rd_stat1, %rd_stat_off;".into());
            body.push("st.global.f32 [%rd_optr], %f_msq;".into());
        } else if is_stats_only {
            body.push("st.global.f32 [%rd_optr], %f_inv;".into());
        } else {
            body.push("st.global.f32 [%rd_optr], %f_msq;".into());
        }
        body.push(format!("{skip_label}:"));
    };

    let emit_fwd_epilogue_hook_at = |body: &mut Vec<String>, col_reg: &str, val_reg: &str| {
        if let Some(ep) = ops.epilogue_hook {
            let outs = emit_program_at(
                body,
                ep,
                RowHookRole::Formed,
                &[val_reg],
                "%r_row",
                col_reg,
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            if let Some(res_reg) = outs.first() {
                body.push(format!("mov.f32 {val_reg}, {res_reg};"));
            }
        }
    };
    let emit_fwd_epilogue_hook_vec = |body: &mut Vec<String>, count: usize, hcol_init: String| {
        if ops.epilogue_hook.is_some() {
            body.push(hcol_init);
            for (i, &xr) in X_VEC_REGS[..count].iter().enumerate() {
                if i > 0 {
                    body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                }
                emit_fwd_epilogue_hook_at(body, "%r_hcol", xr);
            }
        }
    };

    if warp_per_row {
        body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());

        // Register-resident single-load fast path when `cols == row_width_hint` (32 * {1, 2, 4, 8})
        // and pointers are aligned, sharing ONE warp reduction + stat store with the general
        // warp-strided fallback so zero sync/shuffle instructions are duplicated.
        let fast_elems = fwd.warp_per_row_fast_elems(spec);
        if let Some(elems) = fast_elems {
            let elems_usize = elems as usize;
            let fast_cols = spec.row_width_hint;
            body.push("mov.u64 %rd_or_ptrs, 0;".into());
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_x_row", (elems * io_bytes).min(16));
            if !is_stats_only {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_y_row", (elems * out_bytes).min(16));
            }
            if has_stream {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_stream_row", (elems * io_bytes).min(16));
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_branch_row", (elems * br_bytes).min(16));
            }
            if is_gated {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_gate_row", (elems * g_bytes).min(16));
            }
            if spec.has_weight {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w_row", (elems * w_bytes).min(16));
            }
            if spec.has_bias {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_b_row", (elems * w_bytes).min(16));
            }
            body.push(format!("setp.eq.u32 %p_vec, %r_cols, {fast_cols};"));
            body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
            body.push("setp.eq.u32 %p_done, %r_align, 0; and.pred %p_vec, %p_vec, %p_done;".into());
            body.push("@!%p_vec bra L_wp1_stream;".into());

            // Pass 1 (fast register-resident): one coalesced warp load into X_VEC_REGS[..elems].
            emit_elems_global_load_to_f32(&mut body, &X_VEC_REGS[..elems_usize], "%rd_x_row", spec.io_dtype);
            if has_stream {
                emit_elems_global_load_to_f32(&mut body, &B_VEC_REGS[..elems_usize], "%rd_branch_row", branch_dtype);
                for i in 0..elems_usize {
                    if has_inject {
                        body.push(format!("mul.f32 {}, {}, %f_inj;", B_VEC_REGS[i], B_VEC_REGS[i]));
                        emit_round_to_io_f32(&mut body, B_VEC_REGS[i], spec.io_dtype);
                    }
                    body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], B_VEC_REGS[i]));
                    emit_round_to_io_f32(&mut body, X_VEC_REGS[i], spec.io_dtype);
                }
                emit_elems_global_store_from_f32(&mut body, "%rd_stream_row", &X_VEC_REGS[..elems_usize], spec.io_dtype);
            }
            if spec.gate_form.is_gate_first() {
                emit_elems_global_load_to_f32(&mut body, &G_VEC_REGS[..elems_usize], "%rd_gate_row", gate_dtype);
                for i in 0..elems_usize {
                    emit_gate_act_f32(&mut body, G_VEC_REGS[i], "%f_gact", None, spec.gate_activation, spec.accurate);
                    body.push(format!("mul.f32 {}, {}, %f_gact;", X_VEC_REGS[i], X_VEC_REGS[i]));
                }
            }
            body.push("mov.f32 %f_acc0, 0f00000000;".into());
            body.push("mov.f32 %f_acc1, 0f00000000;".into());
            for &xr in &X_VEC_REGS[..elems_usize] {
                if is_ln {
                    body.push(format!("add.f32 %f_acc0, %f_acc0, {xr};"));
                    if !spec.accurate {
                        body.push(format!("fma.rn.f32 %f_acc1, {xr}, {xr}, %f_acc1;"));
                    }
                } else {
                    body.push(format!("fma.rn.f32 %f_acc0, {xr}, {xr}, %f_acc0;"));
                }
            }
            body.push("bra L_wreduce;".into());
            body.push("L_wp1_stream:".into());
        }

        // Pass 1 (general warp-strided streaming fallback for any runtime `cols` or alignment).
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        body.push("mov.f32 %f_acc1, 0f00000000;".into());
        body.push("mov.u32 %r_col, %r_lane;".into());
        body.push("L_wp1:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_wreduce;".into());
        emit_load_eff_scalar(&mut body, true);
        if is_ln {
            body.push("add.f32 %f_acc0, %f_acc0, %f_val;".into());
            if !spec.accurate {
                body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
            }
        } else {
            body.push("fma.rn.f32 %f_acc0, %f_val, %f_val, %f_acc0;".into());
        }
        body.push("add.u32 %r_col, %r_col, 32;".into());
        body.push("bra L_wp1;".into());

        // Shared warp reduction & statistics computation (zero SMEM, zero CTA barriers).
        body.push("L_wreduce:".into());
        if is_ln {
            emit_warp_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum);
            if spec.accurate {
                body.push("div.rn.f32 %f_mean, %f_sum0, %f_cols;".into());
                body.push("mov.f32 %f_acc1, 0f00000000;".into());
                if let Some(elems) = fast_elems {
                    let elems_usize = elems as usize;
                    body.push("@!%p_vec bra L_wln_cvar_stream;".into());
                    for &xr in &X_VEC_REGS[..elems_usize] {
                        body.push(format!("sub.f32 %f_val, {xr}, %f_mean;"));
                        body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
                    }
                    body.push("bra L_wln_cvar_red;".into());
                    body.push("L_wln_cvar_stream:".into());
                }
                body.push("mov.u32 %r_col, %r_lane;".into());
                body.push("L_wln_cvar:".into());
                body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_wln_cvar_red;".into());
                emit_load_eff_scalar(&mut body, false);
                body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
                body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
                body.push("add.u32 %r_col, %r_col, 32;".into());
                body.push("bra L_wln_cvar;".into());
                body.push("L_wln_cvar_red:".into());
                emit_warp_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum);
                body.push("div.rn.f32 %f_var, %f_sum1, %f_cols;".into());
                body.push("add.f32 %f_msq, %f_var, %f_eps;".into());
                body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
            } else {
                emit_warp_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum);
                body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
                body.push("mul.f32 %f_mean, %f_sum0, %f_inv_cols;".into());
                body.push("mul.f32 %f_ex2, %f_sum1, %f_inv_cols;".into());
                body.push("neg.f32 %f_neg_m, %f_mean;".into());
                body.push("fma.rn.f32 %f_var, %f_neg_m, %f_mean, %f_ex2;".into());
                body.push("max.f32 %f_var, %f_var, 0f00000000;".into());
                body.push("add.f32 %f_msq, %f_var, %f_eps;".into());
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
            }
        } else {
            emit_warp_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum);
            if spec.accurate {
                body.push("div.rn.f32 %f_msq, %f_sum0, %f_cols;".into());
                body.push("add.f32 %f_msq, %f_msq, %f_eps;".into());
                body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
                body.push("fma.rn.f32 %f_msq, %f_sum0, %f_inv_cols, %f_eps;".into());
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
            }
        }
        emit_fwd_stat_store(&mut body, "%p_lane0", "%r_lane", "L_wafter_stat");

        if !is_stats_only {
            // Pass 2 (fast register-resident path, reusing X_VEC_REGS[..elems] directly from registers).
            if let Some(elems) = fast_elems {
                let elems_usize = elems as usize;
                body.push("@!%p_vec bra L_wp2_stream;".into());
                if spec.has_weight {
                    emit_elems_global_load_to_f32(&mut body, &W_VEC_REGS[..elems_usize], "%rd_w_row", weight_dtype);
                    for &wr in &W_VEC_REGS[..elems_usize] {
                        emit_weight_transform(&mut body, wr, spec, weight_dtype, out_dtype);
                    }
                }
                if spec.has_bias {
                    emit_elems_global_load_to_f32(&mut body, &B_VEC_REGS[..elems_usize], "%rd_b_row", weight_dtype);
                }
                if is_gated && !spec.gate_form.is_gate_first() {
                    emit_elems_global_load_to_f32(&mut body, &G_VEC_REGS[..elems_usize], "%rd_gate_row", gate_dtype);
                }
                for i in 0..elems_usize {
                    emit_fwd_norm_elem(
                        &mut body,
                        X_VEC_REGS[i],
                        if spec.has_weight { Some(W_VEC_REGS[i]) } else { None },
                        if spec.has_bias { Some(B_VEC_REGS[i]) } else { None },
                        if is_gated && !spec.gate_form.is_gate_first() { Some(G_VEC_REGS[i]) } else { None },
                        spec,
                        out_dtype,
                    );
                }
                emit_fwd_epilogue_hook_vec(
                    &mut body,
                    elems_usize,
                    format!("mul.lo.u32 %r_hcol, %r_lane, {elems_usize};"),
                );
                emit_elems_global_store_from_f32(&mut body, "%rd_y_row", &X_VEC_REGS[..elems_usize], out_dtype);
                body.push("bra L_exit;".into());
                body.push("L_wp2_stream:".into());
            }

            // Pass 2 (general warp-strided streaming fallback).
            body.push("mov.u32 %r_col, %r_lane;".into());
            body.push("L_wp2:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
            emit_load_eff_scalar(&mut body, false);
            if spec.has_weight {
                if w_bytes == io_bytes {
                    body.push("add.u64 %rd_ptr2, %rd_w_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {w_bytes}; add.u64 %rd_ptr2, %rd_w_row, %rd_ptr2;"));
                }
                emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr2", weight_dtype);
                emit_weight_transform(&mut body, "%f_w", spec, weight_dtype, out_dtype);
            }
            if spec.has_bias {
                if w_bytes == io_bytes {
                    body.push("add.u64 %rd_ptr2, %rd_b_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {w_bytes}; add.u64 %rd_ptr2, %rd_b_row, %rd_ptr2;"));
                }
                emit_scalar_load_to_f32(&mut body, "%f_b", "%rd_ptr2", weight_dtype);
            }
            if is_gated && !spec.gate_form.is_gate_first() {
                if g_bytes == io_bytes {
                    body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {g_bytes}; add.u64 %rd_ptr2, %rd_gate_row, %rd_ptr2;"));
                }
                emit_scalar_load_to_f32(&mut body, "%f_gate", "%rd_ptr2", gate_dtype);
            }
            emit_fwd_norm_elem(
                &mut body,
                "%f_val",
                if spec.has_weight { Some("%f_w") } else { None },
                if spec.has_bias { Some("%f_b") } else { None },
                if is_gated && !spec.gate_form.is_gate_first() { Some("%f_gate") } else { None },
                spec,
                out_dtype,
            );
            emit_fwd_epilogue_hook_at(&mut body, "%r_col", "%f_val");
            if out_bytes == io_bytes {
                body.push("add.u64 %rd_optr, %rd_y_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {out_bytes}; add.u64 %rd_optr, %rd_y_row, %rd_ptr2;"));
            }
            emit_scalar_store_from_f32(&mut body, "%rd_optr", "%f_val", out_dtype);
            body.push("add.u32 %r_col, %r_col, 32;".into());
            body.push("bra L_wp2;".into());
        }

        body.push("L_exit:".into());
        if spec.uses_pdl {
            body.push("bar.sync 0;".into());
            body.push("griddepcontrol.launch_dependents;".into());
        }
        body.push("ret;".into());

        return finalize_planned_row_kernel(
            Emitter::RowNorm,
            facts,
            planned,
            kernel_name,
            None,
            common_norm_reg_decls(),
            body,
        );
    }

    // Check per-pointer vector alignment across active row pointers + SMEM staging capacity.
    if can_vec_p1 || can_vec_p2 {
        let vlen_u32 = vlen as u32;
        body.push("mov.u64 %rd_or_ptrs, %rd_x_row;".into());
        if can_vec_p2 {
            let y_align = if is_fp8 { vlen_u32 } else { (vlen_u32 * out_bytes).min(16) };
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_y_row", y_align);
        }
        if has_stream && (can_vec_p1 || can_vec_p2) {
            body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_stream_row;".into());
        }
        if has_stream && can_vec_p1 {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_branch_row", (vlen_u32 * br_bytes).min(16));
        }
        if is_gated && ((spec.gate_form.is_gate_first() && can_vec_p1) || can_vec_p2) {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_gate_row", (vlen_u32 * g_bytes).min(16));
        }
        if spec.has_weight && can_vec_p2 {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w_row", (vlen_u32 * w_bytes).min(16));
        }
        if spec.has_bias && can_vec_p2 {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_b_row", (vlen_u32 * w_bytes).min(16));
        }
        body.push("cvt.u32.u64 %r_align, %rd_or_ptrs;".into());
        body.push("and.b32 %r_align, %r_align, 15;".into());
        body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
        body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {io_bytes};"));
        // Bulk vectorized byte limit = (row_bytes & !15) when 16B-aligned, else 0.
        body.push("and.b32 %r_vbytes, %r_row_bytes, 0xfffffff0;".into());
        body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
        body.push(format!("shr.u32 %r_vcol, %r_vbytes, {};", if io_bytes == 4 { 2 } else { 1 }));
    } else {
        body.push("mov.u32 %r_vbytes, 0; mov.u32 %r_vcol, 0;".into());
    }
    if stage_cap > 0 {
        let max_staged_cols = stage_cap / stage_elem_bytes;
        body.push(format!("setp.le.u32 %p_smem, %r_cols, {max_staged_cols};"));
    } else {
        body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
    }
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());

    let can_single_reg_fwd = fwd.single_reg_eligible;
    let emit_p1_vec_step = |body: &mut Vec<String>, stage_to_smem: bool| {
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
        if has_stream {
            emit_vec_global_load_matching(body, &B_VEC_REGS[..vlen], "%rd_branch_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, branch_dtype);
            for i in 0..vlen {
                if has_inject {
                    body.push(format!("mul.f32 {}, {}, %f_inj;", B_VEC_REGS[i], B_VEC_REGS[i]));
                    emit_round_to_io_f32(body, B_VEC_REGS[i], spec.io_dtype);
                }
                body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], B_VEC_REGS[i]));
                emit_round_to_io_f32(body, X_VEC_REGS[i], spec.io_dtype);
            }
            body.push("add.u64 %rd_ptr2, %rd_stream_row, %rd_coff;".into());
            emit_v4_global_store_from_f32(body, "%rd_ptr2", &X_VEC_REGS[..vlen], spec.io_dtype);
        }
        if spec.gate_form.is_gate_first() {
            emit_vec_global_load_matching(body, &G_VEC_REGS[..vlen], "%rd_gate_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, gate_dtype);
            for i in 0..vlen {
                emit_gate_act_f32(body, G_VEC_REGS[i], "%f_gact", None, spec.gate_activation, spec.accurate);
                body.push(format!("mul.f32 {}, {}, %f_gact;", X_VEC_REGS[i], X_VEC_REGS[i]));
            }
        }
        if stage_to_smem {
            body.push("@!%p_smem bra L_p1_skip_sv;".into());
            if stage_dtype == spec.io_dtype {
                body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
                emit_v4_smem_store_from_f32(body, "%r_saddr", &X_VEC_REGS[..vlen], stage_dtype);
            } else {
                body.push("shl.b32 %r_saddr, %r_soff, 1; add.u32 %r_saddr, %r_stage_base, %r_saddr;".into());
                emit_v4_smem_store_from_f32(body, "%r_saddr", &X_VEC_REGS[0..4], ReductionIoDType::F32);
                body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
                emit_v4_smem_store_from_f32(body, "%r_saddr", &X_VEC_REGS[4..8], ReductionIoDType::F32);
            }
            body.push("L_p1_skip_sv:".into());
        }
        for &xr in &X_VEC_REGS[..vlen] {
            if is_ln {
                body.push(format!("add.f32 %f_acc0, %f_acc0, {xr};"));
                if !spec.accurate {
                    body.push(format!("fma.rn.f32 %f_acc1, {xr}, {xr}, %f_acc1;"));
                }
            } else {
                body.push(format!("fma.rn.f32 %f_acc0, {xr}, {xr}, %f_acc0;"));
            }
        }
    };

    // Pass 1: either read caller-supplied per-row sum-of-squares `p_total` or reduce row in Pass 1.
    let slot_b = plan.warps_per_block * 4;
    let preload_single_w = can_single_reg_fwd && spec.has_weight && !is_stats_only && !is_fp8;
    let preload_single_b = can_single_reg_fwd && spec.has_bias && !has_stream && !is_stats_only && !is_fp8;
    if ops.has_total {
        body.push("mul.wide.u32 %rd_stat_off, %r_row, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_total, %rd_stat_off;".into());
        body.push("ld.global.f32 %f_sum0, [%rd_ptr];".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_msq, %f_sum0, %f_cols;".into());
            body.push("add.f32 %f_msq, %f_msq, %f_eps;".into());
            body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
            body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
            body.push("fma.rn.f32 %f_msq, %f_sum0, %f_inv_cols, %f_eps;".into());
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
    } else {
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        body.push("mov.f32 %f_acc1, 0f00000000;".into());
        if can_single_reg_fwd {
            // Single-register multi-warp fast path (`cols <= threads * vlen`, aligned 16B):
            // loads `x` once into `X_VEC_REGS[..vlen]` with zero SMEM staging and zero re-reads.
            let max_single_cols = stride * (vlen as u32);
            let col_align = fwd.single_reg_col_align;
            body.push(format!("setp.le.u32 %p_single, %r_cols, {max_single_cols};"));
            body.push("and.pred %p_single, %p_single, %p_vec;".into());
            body.push(format!(
                "and.b32 %r_align, %r_cols, {}; setp.eq.u32 %p_done, %r_align, 0; and.pred %p_single, %p_single, %p_done;",
                col_align - 1
            ));
            body.push("@!%p_single bra L_p1_general;".into());
            body.push("shl.b32 %r_soff, %r_tid, 4; cvt.u64.u32 %rd_coff, %r_soff;".into());
            body.push("setp.lt.u32 %p_active, %r_soff, %r_vbytes;".into());
            body.push("@!%p_active bra L_p1_tail_end;".into());
            emit_p1_vec_step(&mut body, false);
            // Overlap `w` (and `b`) L2/HBM reads with Pass 1's cross-warp block reduction.
            if preload_single_w {
                emit_vec_global_load_matching(&mut body, &W_VEC_REGS[..vlen], "%rd_w_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
            }
            if preload_single_b {
                emit_vec_global_load_matching(&mut body, &B_VEC_REGS[..vlen], "%rd_b_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
            }
            body.push("bra L_p1_tail_end;".into());
            body.push("L_p1_general:".into());
        }
        if can_vec_p1 {
            body.push("shl.b32 %r_soff, %r_tid, 4;".into());
            body.push("L_p1_vec:".into());
            body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_p1_vec_end;".into());
            body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
            emit_p1_vec_step(&mut body, stage_cap > 0);
            body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes};"));
            body.push("bra L_p1_vec;".into());
            body.push("L_p1_vec_end:".into());
            body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        } else {
            body.push("mov.u32 %r_col, %r_tid;".into());
        }

        // Scalar tail for non-power-of-2 / unaligned remainder (or full row when !can_vec_p1).
        body.push("L_p1_tail:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_p1_tail_end;".into());
        emit_load_eff_scalar(&mut body, true);
        if is_ln {
            body.push("add.f32 %f_acc0, %f_acc0, %f_val;".into());
            if !spec.accurate {
                body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
            }
        } else {
            body.push("fma.rn.f32 %f_acc0, %f_val, %f_val, %f_acc0;".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_p1_tail;".into());
        body.push("L_p1_tail_end:".into());

        // Block reduction & statistics computation.
        if is_ln {
            emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "ln_sum");
            if spec.accurate {
                body.push("div.rn.f32 %f_mean, %f_sum0, %f_cols;".into());
                body.push("mov.f32 %f_acc1, 0f00000000;".into());
                body.push("mov.u32 %r_col, %r_tid;".into());
                body.push("L_ln_cvar:".into());
                body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_ln_cvar_end;".into());
                if stage_cap > 0 {
                    body.push("@!%p_smem bra L_cvar_gmem;".into());
                    body.push(format!("mad.lo.u32 %r_saddr, %r_col, {stage_elem_bytes}, %r_stage_base;"));
                    emit_smem_scalar_load_to_f32(&mut body, "%f_val", "%r_saddr", stage_dtype);
                    body.push("bra L_cvar_loaded;".into());
                    body.push("L_cvar_gmem:".into());
                }
                emit_load_eff_scalar(&mut body, false);
                if stage_cap > 0 {
                    body.push("L_cvar_loaded:".into());
                }
                body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
                body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
                body.push(format!("add.u32 %r_col, %r_col, {stride};"));
                body.push("bra L_ln_cvar;".into());
                body.push("L_ln_cvar_end:".into());
                emit_block_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum, plan.warps_per_block, slot_b, "ln_var");
                body.push("div.rn.f32 %f_var, %f_sum1, %f_cols;".into());
                body.push("add.f32 %f_msq, %f_var, %f_eps;".into());
                body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
            } else {
                emit_block_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum, plan.warps_per_block, slot_b, "ln_sq");
                body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
                body.push("mul.f32 %f_mean, %f_sum0, %f_inv_cols;".into());
                body.push("mul.f32 %f_ex2, %f_sum1, %f_inv_cols;".into());
                body.push("neg.f32 %f_neg_m, %f_mean;".into());
                body.push("fma.rn.f32 %f_var, %f_neg_m, %f_mean, %f_ex2;".into());
                body.push("max.f32 %f_var, %f_var, 0f00000000;".into());
                body.push("add.f32 %f_msq, %f_var, %f_eps;".into());
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
            }
        } else {
            emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "rms_sq");
            if spec.accurate {
                body.push("div.rn.f32 %f_msq, %f_sum0, %f_cols;".into());
                body.push("add.f32 %f_msq, %f_msq, %f_eps;".into());
                body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
                body.push("fma.rn.f32 %f_msq, %f_sum0, %f_inv_cols, %f_eps;".into());
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
            }
        }
    }
    // Thread 0 stores saved statistics for backward.
    emit_fwd_stat_store(&mut body, "%p_t0", "%r_tid", "L_after_stat");

    // Optional FP8 dynamic absmax scale pass (reads SMEM when staged).
    let emit_scalar_norm_val = |body: &mut Vec<String>, tag: &str| {
        if stage_cap > 0 {
            body.push(format!("@!%p_smem bra L_{tag}_gmem;"));
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {stage_elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_load_to_f32(body, "%f_val", "%r_saddr", stage_dtype);
            body.push(format!("mul.wide.u32 %rd_coff, %r_col, {io_bytes};"));
            body.push(format!("bra L_{tag}_loaded;"));
            body.push(format!("L_{tag}_gmem:"));
        }
        emit_load_eff_scalar(body, false);
        if stage_cap > 0 {
            body.push(format!("L_{tag}_loaded:"));
        }
        if spec.has_weight {
            if w_bytes == io_bytes {
                body.push("add.u64 %rd_ptr2, %rd_w_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {w_bytes}; add.u64 %rd_ptr2, %rd_w_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr2", weight_dtype);
            emit_weight_transform(body, "%f_w", spec, weight_dtype, out_dtype);
        }
        if spec.has_bias {
            if w_bytes == io_bytes {
                body.push("add.u64 %rd_ptr2, %rd_b_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {w_bytes}; add.u64 %rd_ptr2, %rd_b_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_b", "%rd_ptr2", weight_dtype);
        }
        if is_gated && !spec.gate_form.is_gate_first() {
            if g_bytes == io_bytes {
                body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {g_bytes}; add.u64 %rd_ptr2, %rd_gate_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_gate", "%rd_ptr2", gate_dtype);
        }
        emit_fwd_norm_elem(
            body,
            "%f_val",
            if spec.has_weight { Some("%f_w") } else { None },
            if spec.has_bias { Some("%f_b") } else { None },
            if is_gated && !spec.gate_form.is_gate_first() { Some("%f_gate") } else { None },
            spec,
            out_dtype,
        );
        emit_fwd_epilogue_hook_at(body, "%r_col", "%f_val");
    };

    let col_shift = if io_bytes == 4 { 2u32 } else { 1u32 };
    let emit_vec_apply_norm = |body: &mut Vec<String>, preloaded_wb: bool| {
        if spec.has_weight {
            if !preloaded_wb || !preload_single_w {
                emit_vec_global_load_matching(body, &W_VEC_REGS[..vlen], "%rd_w_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
            }
            for &wr in &W_VEC_REGS[..vlen] {
                emit_weight_transform(body, wr, spec, weight_dtype, out_dtype);
            }
        }
        if spec.has_bias && (!preloaded_wb || !preload_single_b) {
            emit_vec_global_load_matching(body, &B_VEC_REGS[..vlen], "%rd_b_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
        }
        if is_gated && !spec.gate_form.is_gate_first() {
            emit_vec_global_load_matching(body, &G_VEC_REGS[..vlen], "%rd_gate_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, gate_dtype);
        }
        for i in 0..vlen {
            emit_fwd_norm_elem(
                body,
                X_VEC_REGS[i],
                if spec.has_weight { Some(W_VEC_REGS[i]) } else { None },
                if spec.has_bias { Some(B_VEC_REGS[i]) } else { None },
                if is_gated && !spec.gate_form.is_gate_first() { Some(G_VEC_REGS[i]) } else { None },
                spec,
                out_dtype,
            );
        }
        emit_fwd_epilogue_hook_vec(
            body,
            vlen,
            format!("cvt.u32.u64 %r_hcol, %rd_coff; shr.u32 %r_hcol, %r_hcol, {col_shift};"),
        );
    };

    let emit_vec_load_and_norm = |body: &mut Vec<String>, tag: &str| {
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        if stage_cap > 0 {
            body.push(format!("@!%p_smem bra L_{tag}_gmem;"));
            if stage_dtype == spec.io_dtype {
                body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
                emit_v4_smem_load_to_f32(body, &X_VEC_REGS[..vlen], "%r_saddr", stage_dtype);
            } else {
                body.push("shl.b32 %r_saddr, %r_soff, 1; add.u32 %r_saddr, %r_stage_base, %r_saddr;".into());
                emit_v4_smem_load_to_f32(body, &X_VEC_REGS[0..4], "%r_saddr", ReductionIoDType::F32);
                body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
                emit_v4_smem_load_to_f32(body, &X_VEC_REGS[4..8], "%r_saddr", ReductionIoDType::F32);
            }
            body.push(format!("bra L_{tag}_loaded;"));
            body.push(format!("L_{tag}_gmem:"));
        }
        if has_stream {
            body.push("add.u64 %rd_ptr, %rd_stream_row, %rd_coff;".into());
        } else {
            body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        }
        emit_v4_global_load_to_f32(body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
        if spec.gate_form.is_gate_first() {
            emit_vec_global_load_matching(body, &G_VEC_REGS[..vlen], "%rd_gate_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, gate_dtype);
            for i in 0..vlen {
                emit_gate_act_f32(body, G_VEC_REGS[i], "%f_gact", None, spec.gate_activation, spec.accurate);
                body.push(format!("mul.f32 {}, {}, %f_gact;", X_VEC_REGS[i], X_VEC_REGS[i]));
            }
        }
        if stage_cap > 0 {
            body.push(format!("L_{tag}_loaded:"));
        }
        emit_vec_apply_norm(body, false);
    };

    if is_stats_only {
        // Stats-only emits `inv_rms` (and `stream` when `has_stream`) with no Pass 2.
    } else if is_fp8 {
        body.push("mov.f32 %f_absmax, 0f00000000;".into());
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_fp8_abs_vec:".into());
        body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_fp8_abs_ve;".into());
        emit_vec_load_and_norm(&mut body, "fp8av");
        for &xr in &X_VEC_REGS[..vlen] {
            body.push(format!("abs.f32 %f_aval, {xr}; max.f32 %f_absmax, %f_absmax, %f_aval;"));
        }
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_fp8_abs_vec;"));
        body.push("L_fp8_abs_ve:".into());
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_fp8_abs:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_fp8_abs_end;".into());
        emit_scalar_norm_val(&mut body, "fp8a");
        body.push("abs.f32 %f_aval, %f_val;".into());
        body.push("max.f32 %f_absmax, %f_absmax, %f_aval;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_fp8_abs;".into());
        body.push("L_fp8_abs_end:".into());
        emit_block_reduce_f32(&mut body, "%f_absmax", "%f_row_absmax", ReduceOp::MaxNonNeg, plan.warps_per_block, 0, "fp8_max");
        body.push("max.f32 %f_row_absmax, %f_row_absmax, 0f2b8cbccc;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_scale_val, %f_row_absmax, 0f43e00000;".into());
            body.push("div.rn.f32 %f_qscale, 0f43e00000, %f_row_absmax;".into());
        } else {
            body.push("mul.f32 %f_scale_val, %f_row_absmax, 0f3b124925;".into());
            body.push("rcp.approx.ftz.f32 %f_qscale, %f_scale_val;".into());
        }
        body.push("@!%p_t0 bra L_fp8_store_loop;".into());
        body.push("add.u64 %rd_optr, %rd_scale_out, %rd_stat_off;".into());
        body.push("st.global.f32 [%rd_optr], %f_scale_val;".into());
        body.push("L_fp8_store_loop:".into());
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_fp8_out_vec:".into());
        body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_fp8_out_ve;".into());
        emit_vec_load_and_norm(&mut body, "fp8ov");
        for &xr in &X_VEC_REGS[..vlen] {
            body.push(format!("mul.f32 {xr}, {xr}, %f_qscale;"));
        }
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_x1, %f_x0;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h1, %f_x3, %f_x2;".into());
        body.push("mov.b32 %b_vp0, {%h0, %h1};".into());
        if vlen == 8 {
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_x5, %f_x4;".into());
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h1, %f_x7, %f_x6;".into());
            body.push("mov.b32 %b_vp1, {%h0, %h1};".into());
            body.push("shr.u64 %rd_ptr2, %rd_coff, 1; add.u64 %rd_optr, %rd_y_row, %rd_ptr2;".into());
            body.push("st.global.v2.b32 [%rd_optr], {%b_vp0, %b_vp1};".into());
        } else {
            body.push("shr.u64 %rd_ptr2, %rd_coff, 2; add.u64 %rd_optr, %rd_y_row, %rd_ptr2;".into());
            body.push("st.global.b32 [%rd_optr], %b_vp0;".into());
        }
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_fp8_out_vec;"));
        body.push("L_fp8_out_ve:".into());
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_fp8_out:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        emit_scalar_norm_val(&mut body, "fp8o");
        body.push("mul.f32 %f_val, %f_val, %f_qscale;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_val, %f_val;".into());
        body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
        body.push("cvt.u64.u32 %rd_ptr2, %r_col; add.u64 %rd_optr, %rd_y_row, %rd_ptr2;".into());
        body.push("st.global.u8 [%rd_optr], %r_cvt;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_fp8_out;".into());
    } else {
        if can_single_reg_fwd {
            body.push("@!%p_single bra L_p2_general;".into());
            body.push("@!%p_active bra L_exit;".into());
            emit_vec_apply_norm(&mut body, true);
            emit_vec_global_store_matching(&mut body, "%rd_y_row", "%rd_coff", "%rd_optr", &X_VEC_REGS[..vlen], spec.io_dtype, out_dtype);
            body.push("bra L_exit;".into());
            body.push("L_p2_general:".into());
        }
        if can_vec_p2 {
            // Pass 2 vectorized v4 bulk (reading SMEM when staged, else GMEM; supports all dtypes & hooks).
            body.push("shl.b32 %r_soff, %r_tid, 4;".into());
            body.push("L_p2_vec:".into());
            body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_p2_vec_end;".into());
            emit_vec_load_and_norm(&mut body, "p2v");
            emit_vec_global_store_matching(&mut body, "%rd_y_row", "%rd_coff", "%rd_optr", &X_VEC_REGS[..vlen], spec.io_dtype, out_dtype);
            body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes};"));
            body.push("bra L_p2_vec;".into());
            body.push("L_p2_vec_end:".into());
            body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        } else {
            body.push("mov.u32 %r_col, %r_tid;".into());
        }

        // Scalar tail (or full Pass 2 when !can_vec_p2, e.g. epilogue hook or narrower output dtype).
        body.push("L_p2_tail:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        emit_scalar_norm_val(&mut body, "p2t");
        if out_bytes == io_bytes {
            body.push("add.u64 %rd_optr, %rd_y_row, %rd_coff;".into());
        } else {
            body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {out_bytes}; add.u64 %rd_optr, %rd_y_row, %rd_ptr2;"));
        }
        emit_scalar_store_from_f32(&mut body, "%rd_optr", "%f_val", out_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_p2_tail;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    finalize_planned_row_kernel(
        Emitter::RowNorm,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        common_norm_reg_decls(),
        body,
    )
}

fn build_norm_fwd_abi_and_params(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    plan: RowLaunchPlan,
    warp_per_row: bool,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), RowSpecError> {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_dt = ops.out_dtype(spec);
    let weight_dt = ops.weight_dtype(spec);
    let gate_dt = ops.gate_dtype(spec);
    let branch_dt = ops.branch_dtype(spec);
    let out_mask = dtype_bit(io_to_buffer_dtype(out_dt));
    let weight_mask = dtype_bit(io_to_buffer_dtype(weight_dt));
    let gate_mask = dtype_bit(io_to_buffer_dtype(gate_dt));
    let branch_mask = dtype_bit(io_to_buffer_dtype(branch_dt));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let has_stream = !matches!(spec.residual, ResidualMode::None);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let is_gated = spec.gate_form.is_gated();
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);

    let mut params = vec![PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [d_any, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut ret_specs = Vec::new();
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];
    if !is_stats_only {
        params.push(PtxParam { name: "p_y".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: if is_fp8 { dtype_bit(BufferDType::F8E4M3Fn) } else { out_mask },
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: if !is_fp8 && out_dt == spec.io_dtype { Some(0) } else { None },
        });
    }

    if has_stream {
        params.push(PtxParam { name: "p_stream".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    params.push(PtxParam { name: "p_stat0".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
    scalar_rules.push(ScalarParamRule::Any);
    ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    if is_ln || (is_stats_only && ops.emit_msq) {
        params.push(PtxParam { name: "p_stat1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if is_fp8 {
        params.push(PtxParam { name: "p_scale_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let w_same = (weight_dt == spec.io_dtype).then_some(0);
    let wb_spec = if spec.weight_period == 1 {
        FormalBufferSpec { dtype_mask: weight_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: w_same }
    } else {
        FormalBufferSpec { dtype_mask: weight_mask, rank: Some(2), dims: [DimConstraint::Fixed(spec.weight_period.into()), eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: w_same }
    };
    if spec.has_weight {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(wb_spec);
    }
    if spec.has_bias {
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(wb_spec);
    }
    if has_stream {
        params.push(PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        let br_dim0 = if has_inject && spec.inject_group_size > 1 {
            DimConstraint::DivArgDim {
                arg: 0,
                dim: 0,
                div: spec.inject_group_size as u16,
            }
        } else {
            eq_r
        };
        arg_specs.push(FormalBufferSpec {
            dtype_mask: branch_mask,
            rank: Some(2),
            dims: [br_dim0, eq_c, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: (branch_dt == spec.io_dtype).then_some(0),
        });
    }
    if has_inject {
        params.push(PtxParam { name: "p_inject".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if is_gated {
        params.push(PtxParam { name: "p_gate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: gate_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: (gate_dt == spec.io_dtype).then_some(0),
        });
    }
    if ops.has_total {
        params.push(PtxParam { name: "p_total".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if let Some(ep) = ops.epilogue_hook {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, ep, RowHookRole::Formed, Extent::of(0, 0), Extent::of(0, 1))?;
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    check_param_budget(params.len())?;
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::Any,
    ]);

    let grid0 = if warp_per_row && plan.warps_per_block > 1 {
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: plan.warps_per_block, mul: 1 }
    } else {
        GridDimRule::EqArgDim { arg: 0, dim: 0 }
    };
    Ok((
        params,
        plain_row_abi(PlainRowAbi {
            param_roles, scalar_rules, arg_specs, ret_specs,
            threads_per_block: plan.threads_per_block,
            grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
            smem_bytes: plan.total_smem_bytes,
        }),
    ))
}

/// Emits one complete certified Stage 4 persistent backward row-norm kernel (RMSNorm / LayerNorm /
/// StreamRmsNorm with fused `ds` add / Injected `dinject` row dot / GatedRMSNorm 4 forms /
/// periodic-weight `dw` & `db` persistent partial-row accumulation in SMEM or disjoint GMEM).
pub fn emit_row_norm_bwd_ptx(spec: RowNormSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_norm_bwd_ptx_with_facts(spec, facts)
}

fn plan_row_norm_bwd_inner(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(RowNormBwdPlan, PlannedRowKernel), RowSpecError> {
    validate_row_norm_operands(spec, ops, true, facts)?;
    let bwd = derive_row_norm_bwd_plan(spec, ops.price_opts(), facts)?;
    let (params, formal_abi) = build_norm_bwd_abi_and_params(spec, ops, bwd.launch)?;
    let planned = plan_row_kernel(
        spec.target_sm,
        ops.legalize_dtype(spec),
        bwd.launch.threads_per_block,
        bwd.launch.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((bwd, planned))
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
pub fn plan_row_norm_bwd_with_operands(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_bwd_inner(spec, ops, facts).map(|(_, planned)| planned)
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
/// optional post-`dx` `cotangent_hook`.
pub fn emit_row_norm_bwd_ptx_with_operands(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (bwd, planned) = plan_row_norm_bwd_inner(spec, ops, facts)?;
    let bwd_plan = bwd.launch;
    let partial_rows = u32::from(spec.has_weight) + u32::from(spec.has_bias);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let can_single_reg = bwd.single_reg_eligible;
    let can_two_chunk_reg = bwd.two_chunk_reg_eligible;
    let wpr_bwd_multi = bwd.wpr_multi_elems.is_some();
    let has_dy_add = ops.has_dy_add;
    let kernel_name = norm_kernel_name(
        spec,
        ops,
        true,
        wpr_bwd_multi.then_some(bwd_plan.warps_per_block),
        bwd_plan.threads_per_block,
        bwd_plan.min_cta_per_sm,
        can_two_chunk_reg,
    );
    let io_bytes = spec.io_dtype.element_bytes();
    let out_dtype = ops.out_dtype(spec);
    let weight_dtype = ops.weight_dtype(spec);
    let gate_dtype = ops.gate_dtype(spec);
    let branch_dtype = ops.branch_dtype(spec);
    let out_bytes = out_dtype.element_bytes();
    let w_bytes = weight_dtype.element_bytes();
    let g_bytes = gate_dtype.element_bytes();
    let br_bytes = branch_dtype.element_bytes();
    let stride = bwd_plan.threads_per_block;
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_gated = spec.gate_form.is_gated();
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let has_ds = spec.has_stream_cotangent;
    let has_ep_bias = spec.has_bias && ops.epilogue_hook.is_some();
    let cotangent = ops.cotangent_hook;
    let emit_dx = !ops.omit_dx;
    let stage_off = bwd_plan.reduce_scratch_bytes;
    let stage_cap = bwd_plan.stage_smem_bytes;
    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 persistent row normalization backward (SMEM partial accumulation)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    body.push("ld.param.u64 %rd_stat0, [p_stat0]; cvta.to.global.u64 %rd_stat0, %rd_stat0;".into());
    if is_ln {
        body.push("ld.param.u64 %rd_stat1, [p_stat1]; cvta.to.global.u64 %rd_stat1, %rd_stat1;".into());
    }
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if has_ep_bias {
        body.push("ld.param.u64 %rd_b, [p_b]; cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if is_gated {
        body.push("ld.param.u64 %rd_gate, [p_gate]; cvta.to.global.u64 %rd_gate, %rd_gate;".into());
    }
    if has_ds {
        body.push("ld.param.u64 %rd_ds, [p_ds]; cvta.to.global.u64 %rd_ds, %rd_ds;".into());
    }
    if has_inject {
        body.push("ld.param.u64 %rd_branch, [p_branch]; cvta.to.global.u64 %rd_branch, %rd_branch;".into());
    }
    if has_dy_add {
        body.push("ld.param.u64 %rd_dy2, [p_dy2]; cvta.to.global.u64 %rd_dy2, %rd_dy2;".into());
    }
    if emit_dx {
        body.push("ld.param.u64 %rd_dx, [p_dx]; cvta.to.global.u64 %rd_dx, %rd_dx;".into());
    }
    if is_gated {
        body.push("ld.param.u64 %rd_dgate, [p_dgate]; cvta.to.global.u64 %rd_dgate, %rd_dgate;".into());
    }
    if has_inject {
        body.push("ld.param.u64 %rd_dinject, [p_dinject]; cvta.to.global.u64 %rd_dinject, %rd_dinject;".into());
    }
    if spec.has_weight {
        body.push("ld.param.u64 %rd_dw, [p_dw]; cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    }
    if spec.has_bias {
        body.push("ld.param.u64 %rd_db, [p_db]; cvta.to.global.u64 %rd_db, %rd_db;".into());
    }
    if let Some(ep) = ops.epilogue_hook {
        emit_load_side_ptrs(&mut body, ep.sides().len(), RowHookRole::Formed);
    }
    if let Some(prog) = cotangent {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Cotangent);
        emit_load_output_ptrs(&mut body, prog.outputs().len());
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());

    body.push("mov.u32 %r_cta, %ctaid.x;".into());
    body.push("mov.u32 %r_ncta, %nctaid.x;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_row;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    if !spec.accurate {
        body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
    }

    // Weight & bias row for this CTA's residue (`cta % period`).
    if spec.has_weight || has_ep_bias {
        if spec.weight_period == 1 {
            if spec.has_weight {
                body.push("mov.u64 %rd_w_row, %rd_w;".into());
            }
            if has_ep_bias {
                body.push("mov.u64 %rd_b_row, %rd_b;".into());
            }
        } else {
            emit_u32_div_or_rem_const(&mut body, "%r_res_id", "%r_cta", spec.weight_period, true);
            body.push("mul.wide.u32 %rd_ptr, %r_res_id, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {w_bytes};"));
            if spec.has_weight {
                body.push("add.u64 %rd_w_row, %rd_w, %rd_ptr;".into());
            }
            if has_ep_bias {
                body.push("add.u64 %rd_b_row, %rd_b, %rd_ptr;".into());
            }
        }
    }

    // Partial output pointers `[cta, cols]` fp32 + SMEM vs GMEM partial accumulator selection.
    if partial_rows > 0 {
        body.push("mul.wide.u32 %rd_ptr, %r_cta, %r_cols;".into());
        body.push("shl.b64 %rd_ptr, %rd_ptr, 2;".into());
        if spec.has_weight {
            body.push("add.u64 %rd_dw_row, %rd_dw, %rd_ptr;".into());
        }
        if spec.has_bias {
            body.push("add.u64 %rd_db_row, %rd_db, %rd_ptr;".into());
        }
        if !wpr_bwd_multi {
            if stage_cap > 0 {
                let max_staged_cols = stage_cap / (partial_rows * 4);
                body.push(format!("setp.le.u32 %p_smem, %r_cols, {max_staged_cols};"));
            } else {
                body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
            }
            if spec.has_weight && spec.has_bias {
                body.push("shl.b32 %r_soff, %r_cols, 2;".into());
                body.push("add.u32 %r_db_stage_base, %r_stage_base, %r_soff;".into());
            } else if spec.has_bias {
                body.push("mov.u32 %r_db_stage_base, %r_stage_base;".into());
            }
        }
    }

    let vlen = (16 / io_bytes) as usize;
    let col_shift = if io_bytes == 4 { 2u32 } else { 1u32 };
    let vstride_bytes = stride * 16;
    let cot_io_dtypes = cotangent_io_dtypes(cotangent);
    let can_vec_bwd_p2 = cotangent.is_none() || cot_io_dtypes.is_some();

    // Shared per-row pointer + saved-stat setup used by all backward paths.
    let emit_bwd_row_setup = |body: &mut Vec<String>| {
        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {io_bytes};"));
        body.push("add.u64 %rd_x_row, %rd_x, %rd_row_off;".into());
        if !is_stats_only {
            if out_bytes == io_bytes {
                body.push("add.u64 %rd_dy_row, %rd_dy, %rd_row_off;".into());
                if has_dy_add {
                    body.push("add.u64 %rd_dy2_row, %rd_dy2, %rd_row_off;".into());
                }
            } else {
                body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_el, {out_bytes};"));
                body.push("add.u64 %rd_dy_row, %rd_dy, %rd_ptr;".into());
                if has_dy_add {
                    body.push("add.u64 %rd_dy2_row, %rd_dy2, %rd_ptr;".into());
                }
            }
        }
        if emit_dx {
            body.push("add.u64 %rd_dx_row, %rd_dx, %rd_row_off;".into());
        }
        if is_gated {
            if g_bytes == io_bytes {
                body.push("add.u64 %rd_gate_row, %rd_gate, %rd_row_off;".into());
                body.push("add.u64 %rd_dgate_row, %rd_dgate, %rd_row_off;".into());
            } else {
                body.push(format!("mul.lo.u64 %rd_ptr, %rd_row_el, {g_bytes};"));
                body.push("add.u64 %rd_gate_row, %rd_gate, %rd_ptr;".into());
                body.push("add.u64 %rd_dgate_row, %rd_dgate, %rd_ptr;".into());
            }
        }
        if has_ds {
            body.push("add.u64 %rd_ds_row, %rd_ds, %rd_row_off;".into());
        }
        if has_inject {
            emit_u32_div_or_rem_const(body, "%r_b_row", "%r_row", spec.inject_group_size, false);
            body.push("mul.wide.u32 %rd_ptr, %r_b_row, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {br_bytes};"));
            body.push("add.u64 %rd_branch_row, %rd_branch, %rd_ptr;".into());
        }
        body.push("mul.wide.u32 %rd_stat_off, %r_row, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_stat0, %rd_stat_off;".into());
        if is_stats_only {
            body.push("ld.global.f32 %f_inv, [%rd_ptr];".into());
            body.push("add.u64 %rd_ptr, %rd_dy, %rd_stat_off;".into());
            body.push("ld.global.f32 %f_dy, [%rd_ptr];".into());
            body.push("mul.f32 %f_m, %f_inv, %f_inv;".into());
            body.push("mul.f32 %f_m, %f_m, %f_inv;".into());
            if spec.accurate {
                body.push("div.rn.f32 %f_m, %f_m, %f_cols;".into());
            } else {
                body.push("mul.f32 %f_m, %f_m, %f_inv_cols;".into());
            }
            body.push("mul.f32 %f_corr, %f_m, %f_dy;".into());
            body.push("neg.f32 %f_corr, %f_corr;".into());
        } else {
            if is_ln {
                body.push("ld.global.f32 %f_mean, [%rd_ptr];".into());
                body.push("add.u64 %rd_ptr, %rd_stat1, %rd_stat_off;".into());
                body.push("ld.global.f32 %f_msq, [%rd_ptr];".into());
            } else if ops.stat_is_inv {
                body.push("ld.global.f32 %f_inv, [%rd_ptr];".into());
                body.push("mov.f32 %f_mean, 0f00000000;".into());
            } else {
                body.push("ld.global.f32 %f_msq, [%rd_ptr];".into());
                body.push("mov.f32 %f_mean, 0f00000000;".into());
            }
            if !ops.stat_is_inv {
                if spec.accurate {
                    body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
                    body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
                } else {
                    body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
                }
            }
            body.push("mov.f32 %f_mult, %f_inv;".into());
            if spec.inverse_rounded {
                emit_round_to_io_f32(body, "%f_mult", out_dtype);
            }
        }
    };

    // Shared backward reduction & correction-factor computation (warp-only or full-CTA).
    let emit_bwd_reduce_stats = |body: &mut Vec<String>, warp_only: bool, tag: &str| {
        if warp_only {
            emit_warp_reduce_f32(body, "%f_acc0", "%f_sum0", ReduceOp::Sum);
        } else {
            emit_block_reduce_f32(body, "%f_acc0", "%f_sum0", ReduceOp::Sum, bwd_plan.warps_per_block, 0, &format!("{tag}_s0"));
        }
        if is_ln {
            if warp_only {
                emit_warp_reduce_f32(body, "%f_acc1", "%f_sum1", ReduceOp::Sum);
            } else {
                let slot_b = bwd_plan.warps_per_block * 4;
                emit_block_reduce_f32(body, "%f_acc1", "%f_sum1", ReduceOp::Sum, bwd_plan.warps_per_block, slot_b, &format!("{tag}_s1"));
            }
            if spec.accurate {
                body.push("div.rn.f32 %f_sum0, %f_sum0, %f_cols;".into());
                body.push("div.rn.f32 %f_sum1, %f_sum1, %f_cols;".into());
            } else {
                body.push("mul.f32 %f_sum0, %f_sum0, %f_inv_cols;".into());
                body.push("mul.f32 %f_sum1, %f_sum1, %f_inv_cols;".into());
            }
        } else if spec.inverse_rounded {
            emit_round_to_io_f32(body, "%f_sum0", out_dtype);
            if ops.stat_is_inv {
                body.push("mul.f32 %f_slope, %f_inv, %f_inv; mul.f32 %f_slope, %f_slope, %f_inv; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope;".into());
                if spec.accurate {
                    body.push("div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
                } else {
                    body.push("mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
                }
            } else if spec.accurate {
                body.push("div.rn.f32 %f_slope, %f_inv, %f_msq; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_slope, %f_msq; mul.f32 %f_slope, %f_inv, %f_slope; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
            }
        } else if ops.stat_is_inv {
            body.push("mul.f32 %f_slope, %f_inv, %f_inv; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
            body.push("mul.f32 %f_corr, %f_sum0, %f_slope;".into());
            if spec.accurate {
                body.push("div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
            } else {
                body.push("mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
            }
        } else if spec.accurate {
            body.push("div.rn.f32 %f_slope, 0fbf000000, %f_msq; mul.f32 %f_corr, %f_sum0, %f_slope; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_slope, %f_msq; mul.f32 %f_slope, %f_slope, 0fbf000000; mul.f32 %f_corr, %f_sum0, %f_slope; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
        }
    };

    // Shared per-pointer base alignment check used across WPR, single-warp, and multi-warp single-reg paths.
    let emit_bwd_or_base_ptrs = |body: &mut Vec<String>, count: u32| {
        body.push("mov.u64 %rd_or_ptrs, 0;".into());
        emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_x", (count * io_bytes).min(16));
        emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_dy", (count * out_bytes).min(16));
        if emit_dx {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_dx", (count * io_bytes).min(16));
        }
        if spec.has_weight {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_w_row", (count * w_bytes).min(16));
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_dw_row", (count * 4).min(16));
        }
        if spec.has_bias {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_db_row", (count * 4).min(16));
        }
        if is_gated {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_gate", (count * g_bytes).min(16));
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_dgate", (count * g_bytes).min(16));
        }
        if has_ds {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_ds", (count * io_bytes).min(16));
        }
        if has_inject {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_branch", (count * br_bytes).min(16));
        }
        if has_dy_add {
            emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_dy2", (count * out_bytes).min(16));
        }
        if let Some(ref dts) = cot_io_dtypes {
            for (idx, &dt) in dts.iter().enumerate() {
                emit_or_aligned_ptr(
                    body,
                    "%rd_or_ptrs",
                    &format!("%hko{idx}"),
                    (count * dt.element_bytes()).min(16),
                );
            }
        }
    };

    // Shared per-column scalar backward terms, Pass 1 accumulation, Pass 2 dx/dgate/hooks, and
    // partial dw/db accumulation used by both `wpr_bwd_multi` dynamic widths and the general tail.
    let emit_bwd_col_terms = |body: &mut Vec<String>| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {io_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
        if out_bytes == io_bytes {
            body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
        } else {
            body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {out_bytes}; add.u64 %rd_ptr, %rd_dy_row, %rd_ptr2;"));
        }
        emit_scalar_load_to_f32(body, "%f_dy", "%rd_ptr", out_dtype);
        if has_dy_add {
            if out_bytes == io_bytes {
                body.push("add.u64 %rd_ptr, %rd_dy2_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {out_bytes}; add.u64 %rd_ptr, %rd_dy2_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_std", "%rd_ptr", out_dtype);
            body.push("add.f32 %f_dy, %f_dy, %f_std;".into());
            emit_round_to_io_f32(body, "%f_dy", out_dtype);
        }
        if spec.has_weight {
            if w_bytes == io_bytes {
                body.push("add.u64 %rd_ptr, %rd_w_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {w_bytes}; add.u64 %rd_ptr, %rd_w_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr", weight_dtype);
            emit_weight_transform(body, "%f_w", spec, weight_dtype, out_dtype);
        } else {
            body.push("mov.f32 %f_w, 0f3f800000;".into());
        }
        if is_gated {
            if g_bytes == io_bytes {
                body.push("add.u64 %rd_ptr, %rd_gate_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {g_bytes}; add.u64 %rd_ptr, %rd_gate_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_gate", "%rd_ptr", gate_dtype);
            emit_gate_act_f32(body, "%f_gate", "%f_gact", Some("%f_gslope"), spec.gate_activation, spec.accurate);
            if spec.gate_form.is_gate_first() {
                body.push("mov.f32 %f_res, %f_val;".into());
                body.push("mul.f32 %f_val, %f_val, %f_gact;".into());
            }
        }
        if is_ln {
            body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
        }
        body.push("mul.f32 %f_xhat_raw, %f_val, %f_inv;".into());
        if spec.inverse_rounded {
            body.push("mul.f32 %f_xhat, %f_val, %f_mult;".into());
        } else {
            body.push("mov.f32 %f_xhat, %f_xhat_raw;".into());
        }
        if ops.epilogue_hook.is_some() && !spec.has_weight {
            body.push("mov.f32 %f_ypre, %f_xhat;".into());
        }
        if spec.after_cast || spec.gate_form.is_rounded() {
            emit_round_to_io_f32(body, "%f_xhat", out_dtype);
        }
        if let Some(ep) = ops.epilogue_hook {
            if spec.weight_first && spec.has_weight && !spec.after_cast && !spec.gate_form.is_rounded() {
                body.push("mul.f32 %f_ypre, %f_mult, %f_w;".into());
                body.push("mul.f32 %f_ypre, %f_val, %f_ypre;".into());
            } else if spec.has_weight {
                body.push("mul.f32 %f_ypre, %f_xhat, %f_w;".into());
            }
            if has_ep_bias {
                if w_bytes == io_bytes {
                    body.push("add.u64 %rd_ptr, %rd_b_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {w_bytes}; add.u64 %rd_ptr, %rd_b_row, %rd_ptr2;"));
                }
                emit_scalar_load_to_f32(body, "%f_b", "%rd_ptr", weight_dtype);
                body.push("add.f32 %f_ypre, %f_ypre, %f_b;".into());
            }
            if is_gated && !spec.gate_form.is_gate_first() {
                if spec.gate_form.is_rounded() {
                    emit_round_to_io_f32(body, "%f_ypre", out_dtype);
                }
                body.push("mul.f32 %f_ypre, %f_ypre, %f_gact;".into());
            }
            let outs = emit_program_at(
                body,
                ep,
                RowHookRole::Formed,
                &["%f_ypre"],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            if let Some(slope_reg) = outs.first() {
                body.push(format!("mul.f32 %f_dy, %f_dy, {slope_reg};"));
            }
        }
        if is_gated && !spec.gate_form.is_gate_first() {
            body.push("mul.f32 %f_m, %f_xhat, %f_w;".into());
            if spec.gate_form.is_rounded() {
                emit_round_to_io_f32(body, "%f_m", out_dtype);
            }
            body.push("mul.f32 %f_dg, %f_dy, %f_m;".into());
            body.push("mul.f32 %f_dg, %f_dg, %f_gslope;".into());
            body.push("mul.f32 %f_dy, %f_dy, %f_gact;".into());
        }
        body.push("mul.f32 %f_m, %f_dy, %f_w;".into());
    };
    let emit_bwd_scalar_p1_acc = |body: &mut Vec<String>| {
        if is_ln {
            body.push("add.f32 %f_acc0, %f_acc0, %f_m;".into());
            body.push("fma.rn.f32 %f_acc1, %f_m, %f_xhat_raw, %f_acc1;".into());
        } else if spec.inverse_rounded {
            body.push("mul.f32 %f_corr, %f_m, %f_val;".into());
            emit_round_to_io_f32(body, "%f_corr", out_dtype);
            body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
        } else {
            body.push("mul.f32 %f_corr, %f_val, %f_inv;".into());
            body.push("fma.rn.f32 %f_acc0, %f_m, %f_corr, %f_acc0;".into());
        }
    };
    let emit_bwd_scalar_p2_core = |body: &mut Vec<String>| {
        if is_stats_only {
            body.push(format!("mul.wide.u32 %rd_coff, %r_col, {io_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
            body.push("mul.f32 %f_dx, %f_corr, %f_val;".into());
        } else {
            emit_bwd_col_terms(body);
            if is_ln {
                body.push("sub.f32 %f_dx, %f_m, %f_sum0;".into());
                body.push("mul.f32 %f_dx, %f_dx, %f_mult;".into());
                body.push("mul.f32 %f_neg_m, %f_xhat_raw, %f_sum1;".into());
                body.push("neg.f32 %f_neg_m, %f_neg_m;".into());
                body.push("fma.rn.f32 %f_dx, %f_neg_m, %f_inv, %f_dx;".into());
            } else if spec.inverse_rounded {
                body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                emit_round_to_io_f32(body, "%f_dx", out_dtype);
                body.push("add.f32 %f_std, %f_val, %f_val;".into());
                body.push("mul.f32 %f_std, %f_std, %f_corr;".into());
                emit_round_to_io_f32(body, "%f_std", out_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            } else {
                body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                body.push("add.f32 %f_std, %f_val, %f_val;".into());
                body.push("fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;".into());
            }
        }
        if spec.gate_form.is_gate_first() {
            body.push("mul.f32 %f_dg, %f_dx, %f_res;".into());
            body.push("mul.f32 %f_dg, %f_dg, %f_gslope;".into());
            body.push("mul.f32 %f_dx, %f_dx, %f_gact;".into());
        }
        if has_ds {
            body.push("add.u64 %rd_ptr, %rd_ds_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_ds", "%rd_ptr", spec.io_dtype);
            body.push("add.f32 %f_dx, %f_dx, %f_ds;".into());
        }
        if has_inject {
            if br_bytes == io_bytes {
                body.push("add.u64 %rd_ptr, %rd_branch_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {br_bytes}; add.u64 %rd_ptr, %rd_branch_row, %rd_ptr2;"));
            }
            emit_scalar_load_to_f32(body, "%f_res", "%rd_ptr", branch_dtype);
            body.push("fma.rn.f32 %f_acc2, %f_dx, %f_res, %f_acc2;".into());
        }
        if emit_dx {
            body.push("add.u64 %rd_optr, %rd_dx_row, %rd_coff;".into());
            emit_scalar_store_from_f32(body, "%rd_optr", "%f_dx", spec.io_dtype);
        }
        if let Some(prog) = cotangent {
            body.push("mov.f32 %f_std, %f_dx;".into());
            emit_round_to_io_f32(body, "%f_std", spec.io_dtype);
            let outs = emit_program_at(
                body,
                prog,
                RowHookRole::Cotangent,
                &["%f_std"],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            for (idx, (out_reg, out_spec)) in outs.iter().zip(prog.outputs()).enumerate() {
                emit_store_row_output(
                    body,
                    idx,
                    out_reg,
                    out_spec.dtype,
                    "%r_row",
                    "%r_col",
                    "%r_cols",
                );
            }
        }
        if is_gated {
            if g_bytes == io_bytes {
                body.push("add.u64 %rd_optr, %rd_dgate_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_ptr2, %r_col, {g_bytes}; add.u64 %rd_optr, %rd_dgate_row, %rd_ptr2;"));
            }
            emit_scalar_store_from_f32(body, "%rd_optr", "%f_dg", gate_dtype);
        }
    };
    let emit_bwd_scalar_partial_acc =
        |body: &mut Vec<String>, dw_smem_base: &str, db_smem_base: &str, gmem_lbl: &str, done_lbl: &str| {
            if spec.has_weight {
                body.push("mul.f32 %f_dw, %f_dy, %f_xhat;".into());
            }
            if spec.has_bias {
                body.push("mov.f32 %f_db, %f_dy;".into());
            }
            if stage_cap > 0 {
                body.push(format!("@!%p_smem bra {gmem_lbl};"));
                body.push("shl.b32 %r_soff, %r_col, 2;".into());
                if spec.has_weight {
                    body.push(format!("add.u32 %r_saddr, {dw_smem_base}, %r_soff;"));
                    body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
                    body.push("add.f32 %f_std, %f_std, %f_dw;".into());
                    body.push("st.shared.f32 [%r_saddr], %f_std;".into());
                }
                if spec.has_bias {
                    body.push(format!("add.u32 %r_saddr, {db_smem_base}, %r_soff;"));
                    body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
                    body.push("add.f32 %f_std, %f_std, %f_db;".into());
                    body.push("st.shared.f32 [%r_saddr], %f_std;".into());
                }
                body.push(format!("bra {done_lbl};"));
                body.push(format!("{gmem_lbl}:"));
            }
            body.push("mul.wide.u32 %rd_ptr2, %r_col, 4;".into());
            if spec.has_weight {
                body.push("add.u64 %rd_optr, %rd_dw_row, %rd_ptr2;".into());
                body.push("ld.global.f32 %f_std, [%rd_optr];".into());
                body.push("add.f32 %f_std, %f_std, %f_dw;".into());
                body.push("st.global.f32 [%rd_optr], %f_std;".into());
            }
            if spec.has_bias {
                body.push("add.u64 %rd_optr, %rd_db_row, %rd_ptr2;".into());
                body.push("ld.global.f32 %f_std, [%rd_optr];".into());
                body.push("add.f32 %f_std, %f_std, %f_db;".into());
                body.push("st.global.f32 [%rd_optr], %f_std;".into());
            }
            body.push(format!("{done_lbl}:"));
        };

    // Single-read register-resident persistent backward fast path (zero re-reads of x/dy/w/gate
    // between Pass 1 & Pass 2, and register-resident persistent dw/db with zero SMEM traffic!):
    // - Tier A (`warps == 1` or multi-warp `wpr_bwd_multi`, `row_width_hint = 32 * {1,2,4,8}`):
    //   warp-per-row narrow norm bwd (zero `bar.sync` inside the row loop, warp-only butterfly reduce;
    //   when `warps > 1`, each warp owns an independent residue-preserving row stride and reduces its
    //   `dw`/`db` partials across warps once in SMEM at exit, while still handling any dynamic `cols >= 1`).
    // - Tier B (`warps > 1` non-wpr or non-hinted width): multi-warp single-chunk (`cols <= threads * vlen`).
    let fast_elems = (bwd.warp_per_row && bwd_plan.warps_per_block == 1)
        .then_some(spec.row_width_hint / 32);
    let emit_reg_pass1 = |body: &mut Vec<String>, count: usize| {
        for i in 0..count {
            let xr = X_VEC_REGS[i];
            let dyr = O_VEC_REGS[i];
            if is_gated {
                emit_gate_act_f32(body, G_VEC_REGS[i], "%f_gact", Some("%f_gslope"), spec.gate_activation, spec.accurate);
                if spec.gate_form.is_gate_first() {
                    body.push(format!("mov.f32 {}, {xr}; mul.f32 {xr}, {xr}, %f_gact;", B_VEC_REGS[i]));
                }
            }
            if is_ln {
                body.push(format!("sub.f32 {xr}, {xr}, %f_mean;"));
            }
            body.push(format!("mul.f32 %f_xhat_raw, {xr}, %f_inv;"));
            if is_gated && !spec.gate_form.is_gate_first() {
                if spec.inverse_rounded {
                    body.push(format!("mul.f32 %f_xhat, {xr}, %f_mult;"));
                } else {
                    body.push("mov.f32 %f_xhat, %f_xhat_raw;".into());
                }
                if spec.after_cast || spec.gate_form.is_rounded() {
                    emit_round_to_io_f32(body, "%f_xhat", out_dtype);
                }
                if spec.has_weight {
                    body.push(format!("mul.f32 %f_m, %f_xhat, {};", W_VEC_REGS[i]));
                } else {
                    body.push("mov.f32 %f_m, %f_xhat;".into());
                }
                if spec.gate_form.is_rounded() {
                    emit_round_to_io_f32(body, "%f_m", out_dtype);
                }
                body.push(format!("mul.f32 %f_dg, {dyr}, %f_m; mul.f32 {}, %f_dg, %f_gslope;", G_VEC_REGS[i]));
                body.push(format!("mul.f32 {dyr}, {dyr}, %f_gact;"));
            }
            if spec.has_weight {
                body.push(format!("mul.f32 %f_m, {dyr}, {};", W_VEC_REGS[i]));
            } else {
                body.push(format!("mov.f32 %f_m, {dyr};"));
            }
            if is_ln {
                body.push("add.f32 %f_acc0, %f_acc0, %f_m; fma.rn.f32 %f_acc1, %f_m, %f_xhat_raw, %f_acc1;".into());
            } else if spec.inverse_rounded {
                body.push(format!("mul.f32 %f_corr, %f_m, {xr};"));
                emit_round_to_io_f32(body, "%f_corr", out_dtype);
                body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
            } else {
                body.push("fma.rn.f32 %f_acc0, %f_m, %f_xhat_raw, %f_acc0;".into());
            }
        }
    };
    let emit_reg_pass2 = |body: &mut Vec<String>, count: usize| {
        for i in 0..count {
            let xr = X_VEC_REGS[i];
            let dyr = O_VEC_REGS[i];
            if spec.has_weight {
                body.push(format!("mul.f32 %f_m, {dyr}, {};", W_VEC_REGS[i]));
            } else {
                body.push(format!("mov.f32 %f_m, {dyr};"));
            }
            if is_ln || spec.has_weight {
                body.push(format!("mul.f32 %f_xhat_raw, {xr}, %f_inv;"));
            }
            if spec.has_weight {
                if spec.inverse_rounded {
                    body.push(format!("mul.f32 %f_xhat, {xr}, %f_mult;"));
                } else {
                    body.push("mov.f32 %f_xhat, %f_xhat_raw;".into());
                }
                if spec.after_cast || spec.gate_form.is_rounded() {
                    emit_round_to_io_f32(body, "%f_xhat", out_dtype);
                }
                body.push(format!("fma.rn.f32 {}, {dyr}, %f_xhat, {};", DW_VEC_REGS[i], DW_VEC_REGS[i]));
            }
            if spec.has_bias {
                body.push(format!("add.f32 {}, {}, {dyr};", DB_VEC_REGS[i], DB_VEC_REGS[i]));
            }
            if is_ln {
                body.push("sub.f32 %f_dx, %f_m, %f_sum0; mul.f32 %f_dx, %f_dx, %f_mult;".into());
                body.push("mul.f32 %f_neg_m, %f_xhat_raw, %f_sum1; neg.f32 %f_neg_m, %f_neg_m;".into());
                body.push("fma.rn.f32 %f_dx, %f_neg_m, %f_inv, %f_dx;".into());
            } else if spec.inverse_rounded {
                body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                emit_round_to_io_f32(body, "%f_dx", out_dtype);
                body.push(format!("add.f32 %f_std, {xr}, {xr}; mul.f32 %f_std, %f_std, %f_corr;"));
                emit_round_to_io_f32(body, "%f_std", out_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            } else {
                body.push(format!("mul.f32 %f_dx, %f_m, %f_mult; add.f32 %f_std, {xr}, {xr}; fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;"));
            }
            if spec.gate_form.is_gate_first() {
                emit_gate_act_f32(body, G_VEC_REGS[i], "%f_gact", Some("%f_gslope"), spec.gate_activation, spec.accurate);
                body.push(format!("mul.f32 %f_dg, %f_dx, {}; mul.f32 {}, %f_dg, %f_gslope;", B_VEC_REGS[i], G_VEC_REGS[i]));
                body.push("mul.f32 %f_dx, %f_dx, %f_gact;".into());
            }
            body.push(format!("mov.f32 {xr}, %f_dx;"));
        }
    };
    let emit_bwd_cotangent_vec =
        |body: &mut Vec<String>, count: usize, hcol_init: String, use_elems_store: bool| {
            if let (Some(prog), Some(dts)) = (cotangent, &cot_io_dtypes) {
                body.push(hcol_init);
                for (i, &xr) in X_VEC_REGS[..count].iter().enumerate() {
                    if i > 0 {
                        body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                    }
                    body.push(format!("mov.f32 %f_std, {xr};"));
                    emit_round_to_io_f32(body, "%f_std", spec.io_dtype);
                    let outs = emit_program_at(
                        body,
                        prog,
                        RowHookRole::Cotangent,
                        &["%f_std"],
                        "%r_row",
                        "%r_hcol",
                        "%r_rows",
                        "%r_cols",
                        spec.accurate,
                    );
                    // Reuse now-dead `X_VEC_REGS` in place for output 0 so single-output hooks
                    // (e.g. `dx + d_res`) add zero `%f_hko` vector register pressure.
                    for (idx, out_reg) in outs.iter().enumerate() {
                        if idx == 0 {
                            body.push(format!("mov.f32 {xr}, {out_reg};"));
                        } else {
                            body.push(format!("mov.f32 %f_hko{}, {out_reg};", (idx - 1) * count + i));
                        }
                    }
                }
                for (idx, &dt) in dts.iter().enumerate() {
                    body.push(format!(
                        "mul.lo.u64 %rd_ptr, %rd_row_el, {}; add.u64 %rd_ptr, %hko{idx}, %rd_ptr;",
                        dt.element_bytes()
                    ));
                    let extra_names: Vec<String>;
                    let refs: Vec<&str> = if idx == 0 {
                        X_VEC_REGS[..count].to_vec()
                    } else {
                        extra_names = (0..count)
                            .map(|i| format!("%f_hko{}", (idx - 1) * count + i))
                            .collect();
                        extra_names.iter().map(String::as_str).collect()
                    };
                    if use_elems_store {
                        emit_elems_global_store_from_f32(body, "%rd_ptr", &refs, dt);
                    } else {
                        emit_vec_global_store_matching(
                            body, "%rd_ptr", "%rd_coff", "%rd_optr", &refs, spec.io_dtype, dt,
                        );
                    }
                }
            }
        };
    let norm_bwd_reg_decls = |per_out: usize| {
        let mut reg_decls = common_norm_reg_decls();
        if let Some(ref dts) = cot_io_dtypes
            && dts.len() > 1
        {
            reg_decls.push(PtxRegDecl::bank(
                PtxType::F32,
                "%f_hko",
                ((dts.len() - 1) * per_out) as u32,
            ));
        }
        if can_two_chunk_reg {
            reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_two", "%p_active1"]));
            reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_coff1"]));
            reg_decls.push(PtxRegDecl::named(
                PtxType::B32,
                &[
                    "%b_x0", "%b_x1", "%b_x2", "%b_x3", "%b_x4", "%b_x5", "%b_x6", "%b_x7",
                    "%b_dy0", "%b_dy1", "%b_dy2", "%b_dy3", "%b_dy4", "%b_dy5", "%b_dy6", "%b_dy7",
                ],
            ));
            if spec.has_weight {
                reg_decls.push(PtxRegDecl::named(PtxType::F32, &W2_VEC_REGS));
                reg_decls.push(PtxRegDecl::named(PtxType::F32, &DW2_VEC_REGS));
            }
        }
        reg_decls
    };
    let emit_bwd_elems_tail = |body: &mut Vec<String>, elems_usize: usize| {
        if has_ds {
            emit_elems_global_load_to_f32(body, &B_VEC_REGS[..elems_usize], "%rd_ds_row", spec.io_dtype);
            for i in 0..elems_usize {
                body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], B_VEC_REGS[i]));
            }
        }
        if has_inject {
            emit_elems_global_load_to_f32(body, &B_VEC_REGS[..elems_usize], "%rd_branch_row", branch_dtype);
            for i in 0..elems_usize {
                body.push(format!("fma.rn.f32 %f_acc2, {}, {}, %f_acc2;", X_VEC_REGS[i], B_VEC_REGS[i]));
            }
        }
        if emit_dx {
            emit_elems_global_store_from_f32(body, "%rd_dx_row", &X_VEC_REGS[..elems_usize], spec.io_dtype);
        }
        emit_bwd_cotangent_vec(
            body,
            elems_usize,
            format!("mul.lo.u32 %r_hcol, %r_lane, {elems_usize};"),
            true,
        );
        if is_gated {
            emit_elems_global_store_from_f32(body, "%rd_dgate_row", &G_VEC_REGS[..elems_usize], gate_dtype);
        }
    };
    let emit_bwd_vec_ds_inj_dx = |body: &mut Vec<String>| {
        if has_ds {
            body.push("add.u64 %rd_ptr, %rd_ds_row, %rd_coff;".into());
            emit_v4_global_load_to_f32(body, &B_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
            for i in 0..vlen {
                body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], B_VEC_REGS[i]));
            }
        }
        if has_inject {
            emit_vec_global_load_matching(body, &B_VEC_REGS[..vlen], "%rd_branch_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, branch_dtype);
            for i in 0..vlen {
                body.push(format!("fma.rn.f32 %f_acc2, {}, {}, %f_acc2;", X_VEC_REGS[i], B_VEC_REGS[i]));
            }
        }
        if emit_dx {
            body.push("add.u64 %rd_optr, %rd_dx_row, %rd_coff;".into());
            emit_v4_global_store_from_f32(body, "%rd_optr", &X_VEC_REGS[..vlen], spec.io_dtype);
        }
        emit_bwd_cotangent_vec(
            body,
            vlen,
            format!("cvt.u32.u64 %r_hcol, %rd_coff; shr.u32 %r_hcol, %r_hcol, {col_shift};"),
            false,
        );
    };

    // Dedicated multi-warp warp-per-row persistent backward kernel supporting ALL dynamic `cols >= 1`:
    // - `%p_single` (`cols == fast_cols` & aligned): register-resident `w`/`dw`/`db`, vectorized I/O,
    //   zero `bar.sync` inside the row loop, one SMEM warp-reduce flush at exit.
    // - `%p_smem && !%p_single` (`cols <= fast_cols`): per-warp SMEM partial accumulators `[warp, col]`,
    //   zero `bar.sync` inside the row loop, reduced by warp 0 at the same single exit barrier.
    // - `!%p_smem` (`cols > fast_cols`): warp 0 walks `cta + k * ncta` accumulating into GMEM partials
    //   while other warps exit straight to the single exit barrier.
    // All row cursors widen to `u64` before adding `warp * ncta` / `warps * ncta` to prevent `u32` wrap.
    if let Some(elems) = bwd.wpr_multi_elems {
        let elems_usize = elems as usize;
        let fast_cols = spec.row_width_hint;
        let warps = bwd_plan.warps_per_block;
        let warp_bytes = fast_cols * 4;
        let lane_bytes = elems * 4;
        let emit_elems_smem_store_f32 = |body: &mut Vec<String>, regs: &[&str]| match regs.len() {
            1 => body.push(format!("st.shared.f32 [%r_saddr], {};", regs[0])),
            2 => body.push(format!("st.shared.v2.f32 [%r_saddr], {{{}, {}}};", regs[0], regs[1])),
            4 => emit_v4_smem_store_from_f32(body, "%r_saddr", &regs[0..4], ReductionIoDType::F32),
            8 => {
                emit_v4_smem_store_from_f32(body, "%r_saddr", &regs[0..4], ReductionIoDType::F32);
                body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
                emit_v4_smem_store_from_f32(body, "%r_saddr", &regs[4..8], ReductionIoDType::F32);
            }
            n => unreachable!("unsupported wpr bwd elements per lane: {n}"),
        };
        let emit_elems_smem_load_f32 = |body: &mut Vec<String>, regs: &[&str]| match regs.len() {
            1 => body.push(format!("ld.shared.f32 {}, [%r_saddr];", regs[0])),
            2 => body.push(format!("ld.shared.v2.f32 {{{}, {}}}, [%r_saddr];", regs[0], regs[1])),
            4 => emit_v4_smem_load_to_f32(body, &regs[0..4], "%r_saddr", ReductionIoDType::F32),
            8 => {
                emit_v4_smem_load_to_f32(body, &regs[0..4], "%r_saddr", ReductionIoDType::F32);
                body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
                emit_v4_smem_load_to_f32(body, &regs[4..8], "%r_saddr", ReductionIoDType::F32);
            }
            n => unreachable!("unsupported wpr bwd elements per lane: {n}"),
        };

        // Per-warp SMEM staging bases (`dw` and `db` occupy disjoint `warps * warp_bytes` slabs
        // so both share a single exit `bar.sync 0`).
        body.push(format!("setp.le.u32 %p_smem, %r_cols, {fast_cols};"));
        if spec.has_weight && spec.has_bias {
            body.push(format!("add.u32 %r_db_stage_base, %r_stage_base, {};", warps * warp_bytes));
        } else if spec.has_bias {
            body.push("mov.u32 %r_db_stage_base, %r_stage_base;".into());
        }
        if spec.has_weight {
            body.push(format!("mad.lo.u32 %r_wpr_dw_base, %r_warp, {warp_bytes}, %r_stage_base;"));
        }
        if spec.has_bias {
            body.push(format!("mad.lo.u32 %r_wpr_db_base, %r_warp, {warp_bytes}, %r_db_stage_base;"));
        }

        emit_bwd_or_base_ptrs(&mut body, elems);
        body.push(format!("setp.eq.u32 %p_single, %r_cols, {fast_cols};"));
        body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
        body.push("setp.eq.u32 %p_done, %r_align, 0; and.pred %p_single, %p_single, %p_done;".into());

        // Init: matched aligned fast path uses register accumulators; dynamic widths zero per-warp
        // SMEM (`%p_smem`) or warp-0 GMEM (`!%p_smem`). Each lane owns `col = lane + 32 * k` in both
        // zeroing and Pass 2 accumulation, so no intra-loop barrier is needed.
        // Remaining-count step avoids `u32` wrap on `col += 32` when `cols > u32::MAX - 32`.
        let emit_wpr_col_step = |body: &mut Vec<String>, loop_lbl: &str, done_lbl: &str| {
            body.push("sub.u32 %r_vcol, %r_cols, %r_col;".into());
            body.push(format!("setp.le.u32 %p_done, %r_vcol, 32; @%p_done bra {done_lbl};"));
            body.push(format!("add.u32 %r_col, %r_col, 32; bra {loop_lbl};"));
        };
        body.push("@!%p_single bra L_wpr_init_dyn;".into());
        if spec.has_weight {
            emit_elems_global_load_to_f32(&mut body, &W_VEC_REGS[..elems_usize], "%rd_w_row", weight_dtype);
            for &wr in &W_VEC_REGS[..elems_usize] {
                emit_weight_transform(&mut body, wr, spec, weight_dtype, out_dtype);
            }
            for &dwr in &DW_VEC_REGS[..elems_usize] {
                body.push(format!("mov.f32 {dwr}, 0f00000000;"));
            }
        }
        if spec.has_bias {
            for &dbr in &DB_VEC_REGS[..elems_usize] {
                body.push(format!("mov.f32 {dbr}, 0f00000000;"));
            }
        }
        body.push("bra L_wpr_init_done; L_wpr_init_dyn:".into());
        body.push("mov.f32 %f_std, 0f00000000;".into());
        body.push("@!%p_smem bra L_wpr_zero_gmem;".into());
        body.push("mov.u32 %r_col, %r_lane; L_wpr_zero_smem:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_wpr_init_done;".into());
        body.push("shl.b32 %r_soff, %r_col, 2;".into());
        if spec.has_weight {
            body.push("add.u32 %r_saddr, %r_wpr_dw_base, %r_soff; st.shared.f32 [%r_saddr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u32 %r_saddr, %r_wpr_db_base, %r_soff; st.shared.f32 [%r_saddr], %f_std;".into());
        }
        emit_wpr_col_step(&mut body, "L_wpr_zero_smem", "L_wpr_init_done");
        body.push("L_wpr_zero_gmem:".into());
        body.push("setp.eq.u32 %p_w0, %r_warp, 0; @!%p_w0 bra L_wpr_init_done;".into());
        body.push("mov.u32 %r_col, %r_lane; L_wpr_zero_gm_lp:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_wpr_init_done;".into());
        body.push("mul.wide.u32 %rd_coff, %r_col, 4;".into());
        if spec.has_weight {
            body.push("add.u64 %rd_optr, %rd_dw_row, %rd_coff; st.global.f32 [%rd_optr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u64 %rd_optr, %rd_db_row, %rd_coff; st.global.f32 [%rd_optr], %f_std;".into());
        }
        emit_wpr_col_step(&mut body, "L_wpr_zero_gm_lp", "L_wpr_init_done");
        body.push("L_wpr_init_done:".into());

        // Widened u64 persistent row cursor: avoids u32 wrap on large grids.
        body.push("cvt.u64.u32 %rd_rows, %r_rows; cvt.u64.u32 %rd_ptr, %r_cta;".into());
        body.push("mul.wide.u32 %rd_row, %r_warp, %r_ncta; add.u64 %rd_row, %rd_row, %rd_ptr;".into());
        body.push(format!("mul.wide.u32 %rd_row_step, %r_ncta, {warps};"));
        body.push("@%p_smem bra L_wpr_bwd_loop;".into());
        body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
        body.push("@%p_w0 mov.u64 %rd_row, %rd_ptr; @!%p_w0 mov.u64 %rd_row, %rd_rows;".into());
        body.push("cvt.u64.u32 %rd_row_step, %r_ncta;".into());

        body.push("L_wpr_bwd_loop:".into());
        body.push("setp.ge.u64 %p_oob, %rd_row, %rd_rows; @%p_oob bra L_wpr_bwd_flush;".into());
        body.push("cvt.u32.u64 %r_row, %rd_row;".into());
        emit_bwd_row_setup(&mut body);
        body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
        body.push("@!%p_single bra L_wpr_p1_sc_start;".into());
        emit_elems_global_load_to_f32(&mut body, &X_VEC_REGS[..elems_usize], "%rd_x_row", spec.io_dtype);
        emit_elems_global_load_to_f32(&mut body, &O_VEC_REGS[..elems_usize], "%rd_dy_row", out_dtype);
        if has_dy_add {
            emit_elems_global_load_to_f32(&mut body, &B_VEC_REGS[..elems_usize], "%rd_dy2_row", out_dtype);
            for i in 0..elems_usize {
                body.push(format!("add.f32 {}, {}, {};", O_VEC_REGS[i], O_VEC_REGS[i], B_VEC_REGS[i]));
                emit_round_to_io_f32(&mut body, O_VEC_REGS[i], out_dtype);
            }
        }
        if is_gated {
            emit_elems_global_load_to_f32(&mut body, &G_VEC_REGS[..elems_usize], "%rd_gate_row", gate_dtype);
        }
        emit_reg_pass1(&mut body, elems_usize);
        body.push("bra L_wpr_reduce; L_wpr_p1_sc_start:".into());
        body.push("mov.u32 %r_col, %r_lane; L_wpr_p1_sc:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_wpr_reduce;".into());
        emit_bwd_col_terms(&mut body);
        emit_bwd_scalar_p1_acc(&mut body);
        emit_wpr_col_step(&mut body, "L_wpr_p1_sc", "L_wpr_reduce");
        body.push("L_wpr_reduce:".into());
        emit_bwd_reduce_stats(&mut body, true, "wpr");

        body.push("mov.f32 %f_acc2, 0f00000000;".into());
        body.push("@!%p_single bra L_wpr_p2_sc_start;".into());
        emit_reg_pass2(&mut body, elems_usize);
        emit_bwd_elems_tail(&mut body, elems_usize);
        body.push("bra L_wpr_p2_done; L_wpr_p2_sc_start:".into());
        body.push("mov.u32 %r_col, %r_lane; L_wpr_p2_sc:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_wpr_p2_done;".into());
        emit_bwd_scalar_p2_core(&mut body);
        emit_bwd_scalar_partial_acc(
            &mut body,
            "%r_wpr_dw_base",
            "%r_wpr_db_base",
            "L_wpr_acc_gmem",
            "L_wpr_acc_done",
        );
        emit_wpr_col_step(&mut body, "L_wpr_p2_sc", "L_wpr_p2_done");
        body.push("L_wpr_p2_done:".into());

        if has_inject {
            emit_warp_reduce_f32(&mut body, "%f_acc2", "%f_sum0", ReduceOp::Sum);
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_wpr_after_dinj;".into());
            body.push("add.u64 %rd_optr, %rd_dinject, %rd_stat_off;".into());
            body.push("st.global.f32 [%rd_optr], %f_sum0;".into());
            body.push("L_wpr_after_dinj:".into());
        }
        body.push("add.u64 %rd_row, %rd_row, %rd_row_step; bra L_wpr_bwd_loop;".into());

        // Single exit barrier shared by all regimes and both dw/db partials.
        body.push("L_wpr_bwd_flush:".into());
        body.push("@!%p_single bra L_wpr_flush_sync;".into());
        body.push(format!("mul.lo.u32 %r_soff, %r_lane, {lane_bytes};"));
        if spec.has_weight {
            body.push("add.u32 %r_saddr, %r_wpr_dw_base, %r_soff;".into());
            emit_elems_smem_store_f32(&mut body, &DW_VEC_REGS[..elems_usize]);
        }
        if spec.has_bias {
            body.push("add.u32 %r_saddr, %r_wpr_db_base, %r_soff;".into());
            emit_elems_smem_store_f32(&mut body, &DB_VEC_REGS[..elems_usize]);
        }
        body.push("L_wpr_flush_sync:".into());
        body.push("bar.sync 0;".into());
        body.push("@!%p_smem bra L_exit;".into());
        body.push("setp.eq.u32 %p_w0, %r_warp, 0; @!%p_w0 bra L_exit;".into());
        body.push("@!%p_single bra L_wpr_flush_sc;".into());
        let emit_wpr_fast_reduce = |body: &mut Vec<String>, base_reg: &str, acc_regs: &[&str], out_ptr: &str| {
            for w in 1..warps {
                let w_off = w * warp_bytes;
                body.push(format!("add.u32 %r_saddr, {base_reg}, {w_off}; add.u32 %r_saddr, %r_saddr, %r_soff;"));
                emit_elems_smem_load_f32(body, &X_VEC_REGS[..elems_usize]);
                for i in 0..elems_usize {
                    body.push(format!("add.f32 {}, {}, {};", acc_regs[i], acc_regs[i], X_VEC_REGS[i]));
                }
            }
            emit_elems_global_store_from_f32(body, out_ptr, acc_regs, ReductionIoDType::F32);
        };
        if spec.has_weight {
            emit_wpr_fast_reduce(&mut body, "%r_stage_base", &DW_VEC_REGS[..elems_usize], "%rd_dw_row");
        }
        if spec.has_bias {
            emit_wpr_fast_reduce(&mut body, "%r_db_stage_base", &DB_VEC_REGS[..elems_usize], "%rd_db_row");
        }
        body.push("bra L_exit; L_wpr_flush_sc:".into());
        body.push("mov.u32 %r_col, %r_lane; L_wpr_flush_sc_lp:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push("shl.b32 %r_soff, %r_col, 2; mul.wide.u32 %rd_coff, %r_col, 4;".into());
        let emit_wpr_sc_reduce = |body: &mut Vec<String>, base_reg: &str, acc_reg: &str, out_ptr: &str| {
            body.push(format!("add.u32 %r_saddr, {base_reg}, %r_soff; ld.shared.f32 {acc_reg}, [%r_saddr];"));
            for w in 1..warps {
                let w_off = w * warp_bytes;
                body.push(format!("add.u32 %r_saddr, {base_reg}, {w_off}; add.u32 %r_saddr, %r_saddr, %r_soff;"));
                body.push(format!("ld.shared.f32 %f_std, [%r_saddr]; add.f32 {acc_reg}, {acc_reg}, %f_std;"));
            }
            body.push(format!("add.u64 %rd_optr, {out_ptr}, %rd_coff; st.global.f32 [%rd_optr], {acc_reg};"));
        };
        if spec.has_weight {
            emit_wpr_sc_reduce(&mut body, "%r_stage_base", "%f_dw", "%rd_dw_row");
        }
        if spec.has_bias {
            emit_wpr_sc_reduce(&mut body, "%r_db_stage_base", "%f_db", "%rd_db_row");
        }
        emit_wpr_col_step(&mut body, "L_wpr_flush_sc_lp", "L_exit");
        body.push("L_exit:".into());
        if spec.uses_pdl {
            body.push("bar.sync 0;".into());
            body.push("griddepcontrol.launch_dependents;".into());
        }
        body.push("ret;".into());
        return finalize_planned_row_kernel(
            Emitter::RowNormBackward,
            facts,
            planned,
            kernel_name,
            Some("smem_row".into()),
            norm_bwd_reg_decls(elems_usize),
            body,
        );
    }
    let use_shared_single_reg = can_single_reg && !can_two_chunk_reg;

    if can_two_chunk_reg {
        let max_two_cols = stride * (vlen as u32) * 2;
        let col_align = bwd.single_reg_col_align;
        emit_bwd_or_base_ptrs(&mut body, vlen as u32);
        body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
        body.push("setp.eq.u32 %p_two, %r_align, 0;".into());
        body.push(format!("setp.le.u32 %p_done, %r_cols, {max_two_cols}; and.pred %p_two, %p_two, %p_done;"));
        body.push(format!("and.b32 %r_align, %r_cols, {}; setp.eq.u32 %p_done, %r_align, 0; and.pred %p_two, %p_two, %p_done;", col_align - 1));
        body.push("@!%p_two bra L_init_general;".into());
        body.push(format!("mul.lo.u32 %r_vbytes, %r_cols, {io_bytes};"));
        body.push("shl.b32 %r_soff, %r_tid, 4; cvt.u64.u32 %rd_coff, %r_soff;".into());
        body.push("setp.lt.u32 %p_active, %r_soff, %r_vbytes;".into());
        body.push(format!("add.u32 %r_soff, %r_tid, {stride}; shl.b32 %r_soff, %r_soff, 4; cvt.u64.u32 %rd_coff1, %r_soff;"));
        body.push("setp.lt.u32 %p_active1, %r_soff, %r_vbytes;".into());
        if spec.has_weight {
            body.push("@!%p_active bra L_two_w0_skip;".into());
            emit_vec_global_load_matching(&mut body, &W_VEC_REGS[..vlen], "%rd_w_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
            for &wr in &W_VEC_REGS[..vlen] {
                emit_weight_transform(&mut body, wr, spec, weight_dtype, out_dtype);
            }
            body.push("L_two_w0_skip: @!%p_active1 bra L_two_w1_skip;".into());
            emit_vec_global_load_matching(&mut body, &W2_VEC_REGS[..vlen], "%rd_w_row", "%rd_coff1", "%rd_ptr2", spec.io_dtype, weight_dtype);
            for &wr in &W2_VEC_REGS[..vlen] {
                emit_weight_transform(&mut body, wr, spec, weight_dtype, out_dtype);
            }
            body.push("L_two_w1_skip:".into());
            for &dwr in &DW_VEC_REGS[..vlen] {
                body.push(format!("mov.f32 {dwr}, 0f00000000;"));
            }
            for &dwr in &DW2_VEC_REGS[..vlen] {
                body.push(format!("mov.f32 {dwr}, 0f00000000;"));
            }
        }
        body.push("bra L_init_done;".into());
        body.push("L_init_general:".into());
    } else if use_shared_single_reg {
        if let Some(elems) = fast_elems {
            let elems_usize = elems as usize;
            let fast_cols = spec.row_width_hint;
            emit_bwd_or_base_ptrs(&mut body, elems);
            body.push(format!("setp.eq.u32 %p_single, %r_cols, {fast_cols};"));
            body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
            body.push("setp.eq.u32 %p_done, %r_align, 0; and.pred %p_single, %p_single, %p_done;".into());
            body.push("@!%p_single bra L_init_general;".into());
            if spec.has_weight {
                emit_elems_global_load_to_f32(&mut body, &W_VEC_REGS[..elems_usize], "%rd_w_row", weight_dtype);
                for &wr in &W_VEC_REGS[..elems_usize] {
                    emit_weight_transform(&mut body, wr, spec, weight_dtype, out_dtype);
                }
                for &dwr in &DW_VEC_REGS[..elems_usize] {
                    body.push(format!("mov.f32 {dwr}, 0f00000000;"));
                }
            }
            if spec.has_bias {
                for &dbr in &DB_VEC_REGS[..elems_usize] {
                    body.push(format!("mov.f32 {dbr}, 0f00000000;"));
                }
            }
            body.push("bra L_init_done;".into());
        } else {
            let max_single_cols = stride * (vlen as u32);
            let col_align = bwd.single_reg_col_align;
            emit_bwd_or_base_ptrs(&mut body, vlen as u32);
            body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
            body.push("setp.eq.u32 %p_single, %r_align, 0;".into());
            body.push(format!("setp.le.u32 %p_done, %r_cols, {max_single_cols}; and.pred %p_single, %p_single, %p_done;"));
            body.push(format!("and.b32 %r_align, %r_cols, {}; setp.eq.u32 %p_done, %r_align, 0; and.pred %p_single, %p_single, %p_done;", col_align - 1));
            body.push("@!%p_single bra L_init_general;".into());

            body.push(format!("mul.lo.u32 %r_vbytes, %r_cols, {io_bytes};"));
            body.push("shl.b32 %r_soff, %r_tid, 4; cvt.u64.u32 %rd_coff, %r_soff;".into());
            body.push("setp.lt.u32 %p_active, %r_soff, %r_vbytes;".into());
            if spec.has_weight {
                body.push("@!%p_active bra L_sg_w_skip;".into());
                emit_vec_global_load_matching(&mut body, &W_VEC_REGS[..vlen], "%rd_w_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
                for &wr in &W_VEC_REGS[..vlen] {
                    emit_weight_transform(&mut body, wr, spec, weight_dtype, out_dtype);
                }
                body.push("L_sg_w_skip:".into());
                for &dwr in &DW_VEC_REGS[..vlen] {
                    body.push(format!("mov.f32 {dwr}, 0f00000000;"));
                }
            }
            if spec.has_bias {
                for &dbr in &DB_VEC_REGS[..vlen] {
                    body.push(format!("mov.f32 {dbr}, 0f00000000;"));
                }
            }
            body.push("bra L_init_done;".into());
        }
        body.push("L_init_general:".into());
    }

    // Zero partial accumulators (SMEM or disjoint GMEM row) for general vectorized/scalar path.
    if partial_rows > 0 {
        body.push("mov.f32 %f_std, 0f00000000;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_zero_part:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_zero_part_end;".into());
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_zero_gmem;".into());
            body.push("shl.b32 %r_soff, %r_col, 2;".into());
            if spec.has_weight {
                body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
                body.push("st.shared.f32 [%r_saddr], %f_std;".into());
            }
            if spec.has_bias {
                body.push("add.u32 %r_saddr, %r_db_stage_base, %r_soff;".into());
                body.push("st.shared.f32 [%r_saddr], %f_std;".into());
            }
            body.push("bra L_zero_next;".into());
            body.push("L_zero_gmem:".into());
        }
        body.push("mul.wide.u32 %rd_coff, %r_col, 4;".into());
        if spec.has_weight {
            body.push("add.u64 %rd_optr, %rd_dw_row, %rd_coff;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u64 %rd_optr, %rd_db_row, %rd_coff;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        body.push("L_zero_next:".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_zero_part;".into());
        body.push("L_zero_part_end:".into());
    }
    if use_shared_single_reg || can_two_chunk_reg {
        body.push("L_init_done:".into());
    }
    let bwd_sync = if bwd_plan.warps_per_block > 1 {
        "bar.sync 0;"
    } else {
        "bar.warp.sync 0xffffffff;"
    };
    if partial_rows > 0 {
        // Order scalar zeroing before vectorized RMW in BOTH SMEM and GMEM partial buffers.
        body.push(bwd_sync.into());
    }

    // Persistent row walk: row = cta; while row < rows; row += ncta.
    body.push("mov.u32 %r_row, %r_cta;".into());
    body.push("L_row_loop:".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_flush_partials;".into());
    emit_bwd_row_setup(&mut body);

    if use_shared_single_reg {
        body.push("@%p_single bra L_bwd_p1_reg;".into());
    } else if can_two_chunk_reg {
        body.push("@%p_two bra L_bwd_p1_two;".into());
    }

    // Per-row per-pointer vector alignment check for general bulk loops.
    let vlen_u32 = vlen as u32;
    if emit_dx {
        body.push("or.b64 %rd_or_ptrs, %rd_x_row, %rd_dx_row;".into());
    } else {
        body.push("mov.u64 %rd_or_ptrs, %rd_x_row;".into());
    }
    if !is_stats_only {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dy_row", (vlen_u32 * out_bytes).min(16));
        if has_dy_add {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dy2_row", (vlen_u32 * out_bytes).min(16));
        }
    }
    if spec.has_weight {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w_row", (vlen_u32 * w_bytes).min(16));
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_dw_row;".into());
    }
    if has_ep_bias {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_b_row", (vlen_u32 * w_bytes).min(16));
    }
    if spec.has_bias {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_db_row;".into());
    }
    if is_gated {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_gate_row", (vlen_u32 * g_bytes).min(16));
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dgate_row", (vlen_u32 * g_bytes).min(16));
    }
    if has_ds {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_ds_row;".into());
    }
    if has_inject {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_branch_row", (vlen_u32 * br_bytes).min(16));
    }
    if let Some(ref dts) = cot_io_dtypes {
        for (idx, &dt) in dts.iter().enumerate() {
            body.push(format!(
                "mul.lo.u64 %rd_ptr, %rd_row_el, {}; add.u64 %rd_ptr, %hko{idx}, %rd_ptr;",
                dt.element_bytes()
            ));
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_ptr", (vlen_u32 * dt.element_bytes()).min(16));
        }
    }
    body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
    body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
    if spec.has_weight && spec.has_bias {
        // Ensure `%r_db_stage_base = %r_stage_base + %r_cols * 4` stays 16B-aligned for SMEM v4.f32.
        body.push("and.b32 %r_align, %r_cols, 3; setp.eq.u32 %p_done, %r_align, 0; and.pred %p_vec, %p_vec, %p_done;".into());
    }
    body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {io_bytes};"));
    body.push("and.b32 %r_vbytes, %r_row_bytes, 0xfffffff0;".into());
    body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
    body.push(format!("shr.u32 %r_vcol, %r_vbytes, {col_shift};"));

    // Shared vectorized chunk load + per-lane backward setup used in Tier C Pass 1 and Pass 2.
    let emit_bwd_vec_chunk = |body: &mut Vec<String>, compute_dw: bool| {
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
        emit_vec_global_load_matching(body, &O_VEC_REGS[..vlen], "%rd_dy_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, out_dtype);
        if has_dy_add {
            emit_vec_global_load_matching(body, &B_VEC_REGS[..vlen], "%rd_dy2_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, out_dtype);
            for i in 0..vlen {
                body.push(format!("add.f32 {}, {}, {};", O_VEC_REGS[i], O_VEC_REGS[i], B_VEC_REGS[i]));
                emit_round_to_io_f32(body, O_VEC_REGS[i], out_dtype);
            }
        }
        if spec.has_weight {
            emit_vec_global_load_matching(body, &W_VEC_REGS[..vlen], "%rd_w_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
            for &wr in &W_VEC_REGS[..vlen] {
                emit_weight_transform(body, wr, spec, weight_dtype, out_dtype);
            }
        }
        if has_ep_bias {
            emit_vec_global_load_matching(body, &DB_VEC_REGS[..vlen], "%rd_b_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, weight_dtype);
        }
        if is_gated {
            emit_vec_global_load_matching(body, &G_VEC_REGS[..vlen], "%rd_gate_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, gate_dtype);
        }
        if ops.epilogue_hook.is_some() {
            body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
        }
        for i in 0..vlen {
            let xr = X_VEC_REGS[i];
            let dyr = O_VEC_REGS[i];
            if is_gated {
                emit_gate_act_f32(body, G_VEC_REGS[i], "%f_gact", Some("%f_gslope"), spec.gate_activation, spec.accurate);
                if spec.gate_form.is_gate_first() {
                    body.push(format!("mov.f32 {}, {xr}; mul.f32 {xr}, {xr}, %f_gact;", B_VEC_REGS[i]));
                }
            }
            if is_ln {
                body.push(format!("sub.f32 {xr}, {xr}, %f_mean;"));
            }
            body.push(format!("mul.f32 %f_xhat_raw, {xr}, %f_inv;"));
            if spec.inverse_rounded {
                body.push(format!("mul.f32 %f_xhat, {xr}, %f_mult;"));
            } else {
                body.push("mov.f32 %f_xhat, %f_xhat_raw;".into());
            }
            if ops.epilogue_hook.is_some() && !spec.has_weight {
                body.push("mov.f32 %f_ypre, %f_xhat;".into());
            }
            if spec.after_cast || spec.gate_form.is_rounded() {
                emit_round_to_io_f32(body, "%f_xhat", out_dtype);
            }
            if let Some(ep) = ops.epilogue_hook {
                if i > 0 {
                    body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                }
                if spec.weight_first && spec.has_weight && !spec.after_cast && !spec.gate_form.is_rounded() {
                    body.push(format!("mul.f32 %f_ypre, %f_mult, {}; mul.f32 %f_ypre, {xr}, %f_ypre;", W_VEC_REGS[i]));
                } else if spec.has_weight {
                    body.push(format!("mul.f32 %f_ypre, %f_xhat, {};", W_VEC_REGS[i]));
                }
                if has_ep_bias {
                    body.push(format!("add.f32 %f_ypre, %f_ypre, {};", DB_VEC_REGS[i]));
                }
                if is_gated && !spec.gate_form.is_gate_first() {
                    if spec.gate_form.is_rounded() {
                        emit_round_to_io_f32(body, "%f_ypre", out_dtype);
                    }
                    body.push("mul.f32 %f_ypre, %f_ypre, %f_gact;".into());
                }
                let outs = emit_program_at(
                    body,
                    ep,
                    RowHookRole::Formed,
                    &["%f_ypre"],
                    "%r_row",
                    "%r_hcol",
                    "%r_rows",
                    "%r_cols",
                    spec.accurate,
                );
                if let Some(slope_reg) = outs.first() {
                    body.push(format!("mul.f32 {dyr}, {dyr}, {slope_reg};"));
                }
            }
            if is_gated && !spec.gate_form.is_gate_first() {
                if spec.has_weight {
                    body.push(format!("mul.f32 %f_m, %f_xhat, {};", W_VEC_REGS[i]));
                } else {
                    body.push("mov.f32 %f_m, %f_xhat;".into());
                }
                if spec.gate_form.is_rounded() {
                    emit_round_to_io_f32(body, "%f_m", out_dtype);
                }
                body.push(format!("mul.f32 %f_dg, {dyr}, %f_m; mul.f32 {}, %f_dg, %f_gslope;", G_VEC_REGS[i]));
                body.push(format!("mul.f32 {dyr}, {dyr}, %f_gact;"));
            }
            if compute_dw && spec.has_weight {
                body.push(format!("mul.f32 {}, {dyr}, %f_xhat;", DW_VEC_REGS[i]));
            }
        }
    };

    if !is_stats_only {
        // Pass 1 (general v4 bulk + scalar tail).
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        body.push("mov.f32 %f_acc1, 0f00000000;".into());
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_bwd_p1_vec:".into());
        body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_bwd_p1_ve;".into());
        emit_bwd_vec_chunk(&mut body, false);
        for i in 0..vlen {
            let xr = X_VEC_REGS[i];
            let dyr = O_VEC_REGS[i];
            if spec.has_weight {
                body.push(format!("mul.f32 %f_m, {dyr}, {};", W_VEC_REGS[i]));
            } else {
                body.push(format!("mov.f32 %f_m, {dyr};"));
            }
            if is_ln {
                body.push(format!("mul.f32 %f_xhat_raw, {xr}, %f_inv; add.f32 %f_acc0, %f_acc0, %f_m; fma.rn.f32 %f_acc1, %f_m, %f_xhat_raw, %f_acc1;"));
            } else if spec.inverse_rounded {
                body.push(format!("mul.f32 %f_corr, %f_m, {xr};"));
                emit_round_to_io_f32(&mut body, "%f_corr", out_dtype);
                body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
            } else {
                body.push(format!("mul.f32 %f_corr, {xr}, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_corr, %f_acc0;"));
            }
        }
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_bwd_p1_vec;"));
        body.push("L_bwd_p1_ve:".into());
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_bwd_p1:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_bwd_p1_end;".into());
        emit_bwd_col_terms(&mut body);
        emit_bwd_scalar_p1_acc(&mut body);
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_bwd_p1;".into());
        body.push("L_bwd_p1_end:".into());
        if use_shared_single_reg {
            body.push("bra L_bwd_reduce;".into());
            body.push("L_bwd_p1_reg:".into());
            body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
            if let Some(elems) = fast_elems {
                let elems_usize = elems as usize;
                emit_elems_global_load_to_f32(&mut body, &X_VEC_REGS[..elems_usize], "%rd_x_row", spec.io_dtype);
                emit_elems_global_load_to_f32(&mut body, &O_VEC_REGS[..elems_usize], "%rd_dy_row", out_dtype);
                if has_dy_add {
                    emit_elems_global_load_to_f32(&mut body, &B_VEC_REGS[..elems_usize], "%rd_dy2_row", out_dtype);
                    for i in 0..elems_usize {
                        body.push(format!("add.f32 {}, {}, {};", O_VEC_REGS[i], O_VEC_REGS[i], B_VEC_REGS[i]));
                        emit_round_to_io_f32(&mut body, O_VEC_REGS[i], out_dtype);
                    }
                }
                if is_gated {
                    emit_elems_global_load_to_f32(&mut body, &G_VEC_REGS[..elems_usize], "%rd_gate_row", gate_dtype);
                }
                emit_reg_pass1(&mut body, elems_usize);
            } else {
                body.push("@!%p_active bra L_bwd_reduce;".into());
                body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
                emit_v4_global_load_to_f32(&mut body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
                emit_vec_global_load_matching(&mut body, &O_VEC_REGS[..vlen], "%rd_dy_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, out_dtype);
                if has_dy_add {
                    emit_vec_global_load_matching(&mut body, &B_VEC_REGS[..vlen], "%rd_dy2_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, out_dtype);
                    for i in 0..vlen {
                        body.push(format!("add.f32 {}, {}, {};", O_VEC_REGS[i], O_VEC_REGS[i], B_VEC_REGS[i]));
                        emit_round_to_io_f32(&mut body, O_VEC_REGS[i], out_dtype);
                    }
                }
                if is_gated {
                    emit_vec_global_load_matching(&mut body, &G_VEC_REGS[..vlen], "%rd_gate_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, gate_dtype);
                }
                emit_reg_pass1(&mut body, vlen);
            }
            body.push("L_bwd_reduce:".into());
        } else if can_two_chunk_reg {
            body.push("bra L_bwd_reduce;".into());
            body.push("L_bwd_p1_two:".into());
            body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
            let emit_two_p1 = |body: &mut Vec<String>,
                               coff_reg: &str,
                               active_pred: &str,
                               bx_regs: &[&str; 4],
                               bdy_regs: &[&str; 4],
                               w_regs: &[&str; 8],
                               skip_lbl: &str| {
                body.push(format!("@!{active_pred} bra {skip_lbl};"));
                body.push(format!("add.u64 %rd_ptr, %rd_x_row, {coff_reg};"));
                body.push(format!(
                    "ld.global.v4.b32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                    bx_regs[0], bx_regs[1], bx_regs[2], bx_regs[3]
                ));
                emit_unpack_b32s_to_f32s(body, bx_regs, &X_VEC_REGS[..8], spec.io_dtype);
                if has_dy_add {
                    body.push(format!("add.u64 %rd_ptr, %rd_dy_row, {coff_reg};"));
                    emit_v4_global_load_to_f32(body, &O_VEC_REGS[..8], "%rd_ptr", out_dtype);
                    body.push(format!("add.u64 %rd_ptr, %rd_dy2_row, {coff_reg};"));
                    emit_v4_global_load_to_f32(body, &B_VEC_REGS[..8], "%rd_ptr", out_dtype);
                    for i in 0..8 {
                        body.push(format!("add.f32 {}, {}, {};", O_VEC_REGS[i], O_VEC_REGS[i], B_VEC_REGS[i]));
                    }
                    emit_pack_f32s_to_b32s(body, bdy_regs, &O_VEC_REGS[..8], out_dtype);
                    emit_unpack_b32s_to_f32s(body, bdy_regs, &O_VEC_REGS[..8], out_dtype);
                } else {
                    body.push(format!("add.u64 %rd_ptr, %rd_dy_row, {coff_reg};"));
                    body.push(format!(
                        "ld.global.v4.b32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                        bdy_regs[0], bdy_regs[1], bdy_regs[2], bdy_regs[3]
                    ));
                    emit_unpack_b32s_to_f32s(body, bdy_regs, &O_VEC_REGS[..8], out_dtype);
                }
                for i in 0..8 {
                    let xr = X_VEC_REGS[i];
                    let dyr = O_VEC_REGS[i];
                    if spec.has_weight {
                        body.push(format!("mul.f32 %f_m, {dyr}, {};", w_regs[i]));
                    } else {
                        body.push(format!("mov.f32 %f_m, {dyr};"));
                    }
                    if spec.inverse_rounded {
                        body.push(format!("mul.f32 %f_corr, %f_m, {xr};"));
                        emit_round_to_io_f32(body, "%f_corr", out_dtype);
                        body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
                    } else {
                        body.push(format!("mul.f32 %f_xhat_raw, {xr}, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_xhat_raw, %f_acc0;"));
                    }
                }
                body.push(format!("{skip_lbl}:"));
            };
            emit_two_p1(&mut body, "%rd_coff", "%p_active", &BX0_REGS, &BDY0_REGS, &W_VEC_REGS, "L_two_p1_c1");
            emit_two_p1(&mut body, "%rd_coff1", "%p_active1", &BX1_REGS, &BDY1_REGS, &W2_VEC_REGS, "L_two_p1_done");
            body.push("L_bwd_reduce:".into());
        }
        emit_bwd_reduce_stats(&mut body, bwd_plan.warps_per_block == 1, "bwd");
    }

    // Pass 2: write dx (+ ds), dgate, dw/db partials, and dinject.
    body.push("mov.f32 %f_acc2, 0f00000000;".into());
    if use_shared_single_reg {
        body.push("@%p_single bra L_bwd_p2_reg;".into());
    } else if can_two_chunk_reg {
        body.push("@%p_two bra L_bwd_p2_two;".into());
    }
    if can_vec_bwd_p2 {
    body.push("shl.b32 %r_soff, %r_tid, 4;".into());
    body.push("L_bwd_p2_vec:".into());
    body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_bwd_p2_ve;".into());
    if is_stats_only {
        body.push("cvt.u64.u32 %rd_coff, %r_soff; add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(&mut body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
        for &xr in &X_VEC_REGS[..vlen] {
            body.push(format!("mul.f32 {xr}, %f_corr, {xr};"));
        }
    } else {
        emit_bwd_vec_chunk(&mut body, true);
        for i in 0..vlen {
            let xr = X_VEC_REGS[i];
            let dyr = O_VEC_REGS[i];
            if spec.has_weight {
                body.push(format!("mul.f32 %f_m, {dyr}, {};", W_VEC_REGS[i]));
            } else {
                body.push(format!("mov.f32 %f_m, {dyr};"));
            }
            if is_ln {
                body.push(format!("mul.f32 %f_xhat_raw, {xr}, %f_inv; sub.f32 %f_dx, %f_m, %f_sum0; mul.f32 %f_dx, %f_dx, %f_mult;"));
                body.push("mul.f32 %f_neg_m, %f_xhat_raw, %f_sum1; neg.f32 %f_neg_m, %f_neg_m; fma.rn.f32 %f_dx, %f_neg_m, %f_inv, %f_dx;".into());
            } else if spec.inverse_rounded {
                body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                emit_round_to_io_f32(&mut body, "%f_dx", out_dtype);
                body.push(format!("add.f32 %f_std, {xr}, {xr}; mul.f32 %f_std, %f_std, %f_corr;"));
                emit_round_to_io_f32(&mut body, "%f_std", out_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            } else {
                body.push(format!("mul.f32 %f_dx, %f_m, %f_mult; add.f32 %f_std, {xr}, {xr}; fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;"));
            }
            if spec.gate_form.is_gate_first() {
                emit_gate_act_f32(&mut body, G_VEC_REGS[i], "%f_gact", Some("%f_gslope"), spec.gate_activation, spec.accurate);
                body.push(format!("mul.f32 %f_dg, %f_dx, {}; mul.f32 {}, %f_dg, %f_gslope;", B_VEC_REGS[i], G_VEC_REGS[i]));
                body.push("mul.f32 %f_dx, %f_dx, %f_gact;".into());
            }
            body.push(format!("mov.f32 {xr}, %f_dx;"));
        }
    }
    emit_bwd_vec_ds_inj_dx(&mut body);
    if is_gated {
        emit_vec_global_store_matching(&mut body, "%rd_dgate_row", "%rd_coff", "%rd_optr", &G_VEC_REGS[..vlen], spec.io_dtype, gate_dtype);
    }
    if partial_rows > 0 {
        let emit_v4_smem_f32_acc = |body: &mut Vec<String>, base_reg: &str, inc_regs: &[&str]| {
            if io_bytes == 4 {
                body.push(format!("add.u32 %r_saddr, {base_reg}, %r_soff;"));
                emit_v4_smem_load_to_f32(body, &X_VEC_REGS[0..4], "%r_saddr", ReductionIoDType::F32);
                for i in 0..4 {
                    body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], inc_regs[i]));
                }
                emit_v4_smem_store_from_f32(body, "%r_saddr", &X_VEC_REGS[0..4], ReductionIoDType::F32);
            } else {
                body.push(format!("shl.b32 %r_saddr, %r_soff, 1; add.u32 %r_saddr, {base_reg}, %r_saddr;"));
                emit_v4_smem_load_to_f32(body, &X_VEC_REGS[0..4], "%r_saddr", ReductionIoDType::F32);
                for i in 0..4 {
                    body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], inc_regs[i]));
                }
                emit_v4_smem_store_from_f32(body, "%r_saddr", &X_VEC_REGS[0..4], ReductionIoDType::F32);
                body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
                emit_v4_smem_load_to_f32(body, &X_VEC_REGS[4..8], "%r_saddr", ReductionIoDType::F32);
                for i in 4..8 {
                    body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], inc_regs[i]));
                }
                emit_v4_smem_store_from_f32(body, "%r_saddr", &X_VEC_REGS[4..8], ReductionIoDType::F32);
            }
        };
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_accv_gmem;".into());
            if spec.has_weight {
                emit_v4_smem_f32_acc(&mut body, "%r_stage_base", &DW_VEC_REGS[..vlen]);
            }
            if spec.has_bias {
                emit_v4_smem_f32_acc(&mut body, "%r_db_stage_base", &O_VEC_REGS[..vlen]);
            }
            body.push("bra L_accv_done;".into());
            body.push("L_accv_gmem:".into());
        }
        if spec.has_weight {
            emit_vec_global_load_matching(&mut body, &X_VEC_REGS[..vlen], "%rd_dw_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, ReductionIoDType::F32);
            for i in 0..vlen {
                body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], DW_VEC_REGS[i]));
            }
            emit_vec_global_store_matching(&mut body, "%rd_dw_row", "%rd_coff", "%rd_optr", &X_VEC_REGS[..vlen], spec.io_dtype, ReductionIoDType::F32);
        }
        if spec.has_bias {
            emit_vec_global_load_matching(&mut body, &X_VEC_REGS[..vlen], "%rd_db_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, ReductionIoDType::F32);
            for i in 0..vlen {
                body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], O_VEC_REGS[i]));
            }
            emit_vec_global_store_matching(&mut body, "%rd_db_row", "%rd_coff", "%rd_optr", &X_VEC_REGS[..vlen], spec.io_dtype, ReductionIoDType::F32);
        }
        if stage_cap > 0 {
            body.push("L_accv_done:".into());
        }
    }
    body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_bwd_p2_vec;"));
    body.push("L_bwd_p2_ve:".into());
    body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
    } else {
        body.push("mov.u32 %r_col, %r_tid;".into());
    }
    body.push("L_bwd_p2:".into());
    body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_bwd_p2_end;".into());
    emit_bwd_scalar_p2_core(&mut body);
    if partial_rows > 0 {
        emit_bwd_scalar_partial_acc(
            &mut body,
            "%r_stage_base",
            "%r_db_stage_base",
            "L_acc_gmem",
            "L_acc_done",
        );
    }
    body.push(format!("add.u32 %r_col, %r_col, {stride};"));
    body.push("bra L_bwd_p2;".into());
    body.push("L_bwd_p2_end:".into());

    if use_shared_single_reg {
        body.push("bra L_bwd_p2_done;".into());
        body.push("L_bwd_p2_reg:".into());
        if let Some(elems) = fast_elems {
            let elems_usize = elems as usize;
            emit_reg_pass2(&mut body, elems_usize);
            emit_bwd_elems_tail(&mut body, elems_usize);
        } else {
            body.push("@!%p_active bra L_bwd_p2_done;".into());
            emit_reg_pass2(&mut body, vlen);
            emit_bwd_vec_ds_inj_dx(&mut body);
            if is_gated {
                emit_vec_global_store_matching(&mut body, "%rd_dgate_row", "%rd_coff", "%rd_optr", &G_VEC_REGS[..vlen], spec.io_dtype, gate_dtype);
            }
        }
        body.push("L_bwd_p2_done:".into());
    } else if can_two_chunk_reg {
        body.push("bra L_bwd_p2_done;".into());
        body.push("L_bwd_p2_two:".into());
        let emit_two_p2 = |body: &mut Vec<String>,
                           coff_reg: &str,
                           active_pred: &str,
                           bx_regs: &[&str; 4],
                           bdy_regs: &[&str; 4],
                           w_regs: &[&str; 8],
                           dw_regs: &[&str; 8],
                           skip_lbl: &str| {
            body.push(format!("@!{active_pred} bra {skip_lbl};"));
            emit_unpack_b32s_to_f32s(body, bx_regs, &X_VEC_REGS[..8], spec.io_dtype);
            emit_unpack_b32s_to_f32s(body, bdy_regs, &O_VEC_REGS[..8], out_dtype);
            for i in 0..8 {
                let xr = X_VEC_REGS[i];
                let dyr = O_VEC_REGS[i];
                if spec.has_weight {
                    body.push(format!("mul.f32 %f_m, {dyr}, {};", w_regs[i]));
                    if spec.inverse_rounded {
                        body.push(format!("mul.f32 %f_xhat, {xr}, %f_mult;"));
                    } else {
                        body.push(format!("mul.f32 %f_xhat, {xr}, %f_inv;"));
                    }
                    if spec.after_cast {
                        emit_round_to_io_f32(body, "%f_xhat", out_dtype);
                    }
                    body.push(format!("fma.rn.f32 {}, {dyr}, %f_xhat, {};", dw_regs[i], dw_regs[i]));
                } else {
                    body.push(format!("mov.f32 %f_m, {dyr};"));
                }
                if spec.inverse_rounded {
                    body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                    emit_round_to_io_f32(body, "%f_dx", out_dtype);
                    body.push(format!("add.f32 %f_std, {xr}, {xr}; mul.f32 %f_std, %f_std, %f_corr;"));
                    emit_round_to_io_f32(body, "%f_std", out_dtype);
                    body.push(format!("add.f32 {xr}, %f_dx, %f_std;"));
                } else {
                    body.push(format!("mul.f32 %f_dx, %f_m, %f_mult; add.f32 %f_std, {xr}, {xr}; fma.rn.f32 {xr}, %f_std, %f_corr, %f_dx;"));
                }
            }
            if has_ds {
                body.push(format!("add.u64 %rd_ptr, %rd_ds_row, {coff_reg};"));
                emit_v4_global_load_to_f32(body, &B_VEC_REGS[..8], "%rd_ptr", spec.io_dtype);
                for i in 0..8 {
                    body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], B_VEC_REGS[i]));
                }
            }
            if has_inject {
                emit_vec_global_load_matching(body, &B_VEC_REGS[..8], "%rd_branch_row", coff_reg, "%rd_ptr2", spec.io_dtype, branch_dtype);
                for i in 0..8 {
                    body.push(format!("fma.rn.f32 %f_acc2, {}, {}, %f_acc2;", X_VEC_REGS[i], B_VEC_REGS[i]));
                }
            }
            body.push(format!("add.u64 %rd_optr, %rd_dx_row, {coff_reg};"));
            emit_v4_global_store_from_f32(body, "%rd_optr", &X_VEC_REGS[..8], spec.io_dtype);
            body.push(format!("{skip_lbl}:"));
        };
        emit_two_p2(&mut body, "%rd_coff", "%p_active", &BX0_REGS, &BDY0_REGS, &W_VEC_REGS, &DW_VEC_REGS, "L_two_p2_c1");
        emit_two_p2(&mut body, "%rd_coff1", "%p_active1", &BX1_REGS, &BDY1_REGS, &W2_VEC_REGS, &DW2_VEC_REGS, "L_two_p2_done");
        body.push("L_bwd_p2_done:".into());
    }
    if partial_rows > 0 && (bwd_plan.warps_per_block == 1 || is_stats_only) {
        // Order vectorized/scalar partial writes across persistent rows in BOTH SMEM and GMEM.
        body.push(bwd_sync.into());
    }

    if has_inject {
        if bwd_plan.warps_per_block == 1 {
            emit_warp_reduce_f32(&mut body, "%f_acc2", "%f_sum0", ReduceOp::Sum);
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_after_dinj;".into());
        } else {
            emit_block_reduce_f32(&mut body, "%f_acc2", "%f_sum0", ReduceOp::Sum, bwd_plan.warps_per_block, 0, "bwd_inj");
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_after_dinj;".into());
        }
        body.push("add.u64 %rd_optr, %rd_dinject, %rd_stat_off;".into());
        body.push("st.global.f32 [%rd_optr], %f_sum0;".into());
        body.push("L_after_dinj:".into());
    }
    body.push("add.u32 %r_row, %r_row, %r_ncta;".into());
    body.push("bra L_row_loop;".into());

    // Flush persistent partial rows (from registers on `%p_single`, or from SMEM on general path).
    body.push("L_flush_partials:".into());
    if partial_rows > 0 && stage_cap > 0 {
        body.push(bwd_sync.into());
    }
    if use_shared_single_reg && partial_rows > 0 {
        body.push("@!%p_single bra L_flush_general;".into());
        if let Some(elems) = fast_elems {
            let elems_usize = elems as usize;
            if spec.has_weight {
                emit_elems_global_store_from_f32(&mut body, "%rd_dw_row", &DW_VEC_REGS[..elems_usize], ReductionIoDType::F32);
            }
            if spec.has_bias {
                emit_elems_global_store_from_f32(&mut body, "%rd_db_row", &DB_VEC_REGS[..elems_usize], ReductionIoDType::F32);
            }
        } else {
            body.push("@!%p_active bra L_exit;".into());
            if spec.has_weight {
                emit_vec_global_store_matching(&mut body, "%rd_dw_row", "%rd_coff", "%rd_optr", &DW_VEC_REGS[..vlen], spec.io_dtype, ReductionIoDType::F32);
            }
            if spec.has_bias {
                emit_vec_global_store_matching(&mut body, "%rd_db_row", "%rd_coff", "%rd_optr", &DB_VEC_REGS[..vlen], spec.io_dtype, ReductionIoDType::F32);
            }
        }
        body.push("bra L_exit;".into());
        body.push("L_flush_general:".into());
    } else if can_two_chunk_reg && spec.has_weight {
        body.push("@!%p_two bra L_flush_general;".into());
        body.push("@!%p_active bra L_two_fl_c1;".into());
        emit_vec_global_store_matching(&mut body, "%rd_dw_row", "%rd_coff", "%rd_optr", &DW_VEC_REGS[..vlen], spec.io_dtype, ReductionIoDType::F32);
        body.push("L_two_fl_c1: @!%p_active1 bra L_exit;".into());
        emit_vec_global_store_matching(&mut body, "%rd_dw_row", "%rd_coff1", "%rd_optr", &DW2_VEC_REGS[..vlen], spec.io_dtype, ReductionIoDType::F32);
        body.push("bra L_exit; L_flush_general:".into());
    }
    if partial_rows > 0 && stage_cap > 0 {
        body.push("@!%p_smem bra L_exit;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_flush_loop:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push("shl.b32 %r_soff, %r_col, 2;".into());
        body.push("mul.wide.u32 %rd_ptr2, %r_col, 4;".into());
        if spec.has_weight {
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
            body.push("add.u64 %rd_optr, %rd_dw_row, %rd_ptr2;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u32 %r_saddr, %r_db_stage_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
            body.push("add.u64 %rd_optr, %rd_db_row, %rd_ptr2;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_flush_loop;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let max_hko_per_out = fast_elems.map_or(vlen, |e| vlen.max(e as usize));
    finalize_planned_row_kernel(
        Emitter::RowNormBackward,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        norm_bwd_reg_decls(max_hko_per_out),
        body,
    )
}

fn build_norm_bwd_abi_and_params(
    spec: RowNormSpec,
    ops: RowNormOperands<'_>,
    plan: RowLaunchPlan,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), RowSpecError> {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_dt = ops.out_dtype(spec);
    let weight_dt = ops.weight_dtype(spec);
    let gate_dt = ops.gate_dtype(spec);
    let branch_dt = ops.branch_dtype(spec);
    let out_mask = dtype_bit(io_to_buffer_dtype(out_dt));
    let weight_mask = dtype_bit(io_to_buffer_dtype(weight_dt));
    let gate_mask = dtype_bit(io_to_buffer_dtype(gate_dt));
    let branch_mask = dtype_bit(io_to_buffer_dtype(branch_dt));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_gated = spec.gate_form.is_gated();
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let has_ds = spec.has_stream_cotangent;
    let has_ep_bias = spec.has_bias && ops.epilogue_hook.is_some();

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_stat0".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let dy_spec = if is_stats_only {
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_r, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        }
    } else {
        FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: (out_dt == spec.io_dtype).then_some(0),
        }
    };
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [d_any, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        dy_spec,
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_r, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if is_ln {
        params.push(PtxParam { name: "p_stat1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let w_same = (weight_dt == spec.io_dtype).then_some(0);
    let wb_spec = if spec.weight_period == 1 {
        FormalBufferSpec { dtype_mask: weight_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: w_same }
    } else {
        FormalBufferSpec { dtype_mask: weight_mask, rank: Some(2), dims: [DimConstraint::Fixed(spec.weight_period.into()), eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: w_same }
    };
    if spec.has_weight {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(wb_spec);
    }
    if has_ep_bias {
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(wb_spec);
    }
    if is_gated {
        params.push(PtxParam { name: "p_gate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: gate_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: (gate_dt == spec.io_dtype).then_some(0),
        });
    }
    if has_ds {
        params.push(PtxParam { name: "p_ds".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    if has_inject {
        params.push(PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        let br_dim0 = if spec.inject_group_size > 1 {
            DimConstraint::DivArgDim {
                arg: 0,
                dim: 0,
                div: spec.inject_group_size as u16,
            }
        } else {
            eq_r
        };
        arg_specs.push(FormalBufferSpec {
            dtype_mask: branch_mask,
            rank: Some(2),
            dims: [br_dim0, eq_c, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: (branch_dt == spec.io_dtype).then_some(0),
        });
    }
    if ops.has_dy_add {
        params.push(PtxParam { name: "p_dy2".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: (out_dt == spec.io_dtype).then_some(0),
        });
    }

    let mut ret_specs = Vec::new();
    if let Some(ep) = ops.epilogue_hook {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, ep, RowHookRole::Formed, Extent::of(0, 0), Extent::of(0, 1))?;
    }
    if let Some(prog) = ops.cotangent_hook {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, prog, RowHookRole::Cotangent, Extent::of(0, 0), Extent::of(0, 1))?;
    }

    if !ops.omit_dx {
        params.push(PtxParam { name: "p_dx".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        ret_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
    }

    if is_gated {
        params.push(PtxParam { name: "p_dgate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: gate_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: (gate_dt == spec.io_dtype).then_some(0),
        });
    }
    if has_inject {
        params.push(PtxParam { name: "p_dinject".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let mut partial_grid_ret: Option<u8> = None;
    if spec.has_weight {
        let idx = ret_specs.len() as u8;
        partial_grid_ret = Some(idx);
        params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [DimConstraint::MultipleOf(spec.weight_period), eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if spec.has_bias {
        let idx = ret_specs.len() as u8;
        let dim0 = match partial_grid_ret {
            Some(dw_idx) => DimConstraint::EqRetDim { ret: dw_idx, dim: 0 },
            None => {
                partial_grid_ret = Some(idx);
                DimConstraint::MultipleOf(spec.weight_period)
            }
        };
        params.push(PtxParam { name: "p_db".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [dim0, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if let Some(prog) = ops.cotangent_hook {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_rms_cotangent_outputs(&mut tables, prog, Extent::of(0, 0), Extent::of(0, 1))?;
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    check_param_budget(params.len())?;
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);
    let grid0 = match partial_grid_ret {
        Some(ret_idx) => GridDimRule::EqRetDim { ret: ret_idx, dim: 0 },
        None => GridDimRule::EqArgDim { arg: 0, dim: 0 },
    };

    Ok((
        params,
        plain_row_abi(PlainRowAbi {
            param_roles, scalar_rules, arg_specs, ret_specs,
            threads_per_block: plan.threads_per_block,
            grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
            smem_bytes: plan.total_smem_bytes,
        }),
    ))
}
