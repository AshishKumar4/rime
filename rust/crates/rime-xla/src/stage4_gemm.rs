//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 dense/persistent/CLC/ping-pong/block-scaled
//! GEMM (`rime.gemm`), MoE ragged grouped GEMM (`rime.grouped_gmm`, `rime.grouped_tgmm`),
//! skinny-M/routed Split-K GEMV (`rime.splitk_gemv`, `rime.splitk_gemv_merge`), and vocab-tiled
//! fused Linear-CE (`rime.linear_ce`, `rime.linear_ce_merge`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_facts::quote::PlanningContext;
use rime_ptx::codegen::abi::{AliasRule, FormalKernelAbi, FormalParamRole};
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::cost;
use rime_ptx::codegen::gemm::plan::{GemmLaunchPlan, GemmPlanError};
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest, GemmScaleMode, GroupedCall, GroupedGemmSpec, LinearCeSpec, PlannedGemmKernel,
    SplitKGemvSpec, SplitPair, Stage4GemmSpec, emit_grouped_gmm_ptx_called, emit_grouped_tgmm_pair,
    emit_grouped_tgmm_ptx_called, emit_linear_ce_fwd_ptx_with_facts, emit_linear_ce_merge_ptx_with_facts,
    emit_splitk_gemv_merge_ptx_with_facts, emit_splitk_gemv_ptx_hooked, emit_stage4_gemm_pair_for,
    emit_stage4_gemm_ptx_hooked, plan_grouped_gmm_called, plan_grouped_tgmm_called, plan_grouped_tgmm_pair,
    plan_linear_ce_fwd_with_facts, plan_linear_ce_merge_with_facts, plan_splitk_gemv_hooked,
    plan_splitk_gemv_merge_with_facts, plan_stage4_gemm_hooked, plan_stage4_gemm_pair_for, validate_gemm_round_pre_act,
};
use rime_ptx::codegen::gemm::hooked::{
    infer_output_dtype as infer_gemm_output_dtype, multiplied_as,
};
use rime_ptx::codegen::gemm::{Hooks, Packing, Plane, Read, Stored};
use rime_ptx::codegen::hooks::Program;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::KernelParamBinding;

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, Stage4LaunchInput, Stage4LaunchPlan, WireCodec, check_compile_target,
    check_plan_target, device_facts, emission_failure, emit_reason, finalize_stage4_compile,
    finalize_stage4_compile_launches, finalize_stage4_plan_abi, finalize_stage4_plan_launches,
    pack_flags_u8, positive_u32_dim, wire_dtype_to_buffer_dtype, wire_dtype_to_io_dtype,
    wire_dtype_to_mma_dtype, wire_enum, write_wire,
};
use crate::wire::{
    CompileKernelRequest, Dtype, OutputAlias, RegionPlanRequest, ScratchBufferSpec, ScratchZeroRegion,
};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Binary magic header for encoded Stage 4 GEMM / grouped-GEMM / GEMV / LinearCe plans (`"RXG4"`).
pub const MAGIC_STAGE4_GEMM_PLAN: &[u8; 4] = b"RXG4";

pub use crate::schema::{
    COMPOSITE_GROUPED_GMM, COMPOSITE_GROUPED_TGMM, COMPOSITE_LINEAR_CE, COMPOSITE_LINEAR_CE_MERGE,
    COMPOSITE_SPLITK_GEMV, COMPOSITE_SPLITK_GEMV_MERGE, COMPOSITE_STAGE4_GEMM,
};

/// Returns whether `composite_name` belongs to the Stage 4 GEMM / MoE / GEMV / LinearCe family.
pub fn is_stage4_gemm_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::Gemm)
}

wire_enum!(GemmKernelKind, "GemmKernelKind" => {
    0 => GemmKernelKind::Dense,
    1 => GemmKernelKind::GroupedGmm,
    2 => GemmKernelKind::GroupedTgmm,
    3 => GemmKernelKind::SplitKGemv,
    4 => GemmKernelKind::SplitKGemvMerge,
    5 => GemmKernelKind::LinearCe,
    6 => GemmKernelKind::LinearCeMerge,
});
wire_enum!(GemmOutputDType, "GemmOutputDType" => {
    0 => GemmOutputDType::F32,
    1 => GemmOutputDType::Bf16,
    2 => GemmOutputDType::F16,
    3 => GemmOutputDType::F8E4M3,
    4 => GemmOutputDType::MxFp8,
    5 => GemmOutputDType::NvFp4,
});
wire_enum!(GemmEpilogue, "GemmEpilogue" => {
    0 => GemmEpilogue::Plain,
    1 => GemmEpilogue::Bias,
    2 => GemmEpilogue::ResidualAdd,
    3 => GemmEpilogue::BiasResidualAdd,
    4 => GemmEpilogue::Silu,
    5 => GemmEpilogue::Gelu,
    6 => GemmEpilogue::ReluSq,
    7 => GemmEpilogue::SwigluPacked,
    8 => GemmEpilogue::GegluPacked,
});
wire_enum!(GemmScaleMode, "GemmScaleMode" => {
    0 => GemmScaleMode::None,
    1 => GemmScaleMode::StepScales1x128,
    2 => GemmScaleMode::BlockScaledMxFp8,
    3 => GemmScaleMode::BlockScaledNvFp4,
    4 => GemmScaleMode::WeightOnlyMxFp8,
    5 => GemmScaleMode::WeightOnlyNvFp4,
});
wire_enum!(GemmGatherMode, "GemmGatherMode" => {
    0 => GemmGatherMode::None,
    1 => GemmGatherMode::GatheredRows,
    2 => GemmGatherMode::GatheredSteps,
    3 => GemmGatherMode::GatheredBoth,
});

fn infer_output_dtype(
    results: &[crate::wire::TensorDesc],
    logical_n: u32,
    epilogue: GemmEpilogue,
) -> Option<GemmOutputDType> {
    let first = results.first()?;
    let primary = wire_dtype_to_buffer_dtype(first.dtype).ok()?;
    infer_gemm_output_dtype(primary, &first.dims, results.len(), logical_n, epilogue)
}

fn io_dtype_to_output_dtype(dt: ReductionIoDType) -> GemmOutputDType {
    match dt {
        ReductionIoDType::F32 => GemmOutputDType::F32,
        ReductionIoDType::Bf16 => GemmOutputDType::Bf16,
        ReductionIoDType::F16 => GemmOutputDType::F16,
    }
}

fn parse_io_dtype_str(s: &str) -> Result<ReductionIoDType, String> {
    match s {
        "bf16" | "bfloat16" => Ok(ReductionIoDType::Bf16),
        "f16" | "float16" => Ok(ReductionIoDType::F16),
        "f32" | "float32" => Ok(ReductionIoDType::F32),
        other => Err(format!("unsupported GEMV io_dtype {other:?}")),
    }
}

fn validate_out_tensor_scale(
    kind: GemmKernelKind,
    output_dtype: GemmOutputDType,
    scale_mode: GemmScaleMode,
    bits_opt: Option<u32>,
    has_out_tensor_scale_buf: bool,
) -> Result<(), String> {
    if has_out_tensor_scale_buf {
        if !(matches!(kind, GemmKernelKind::Dense)
            && matches!(output_dtype, GemmOutputDType::NvFp4))
        {
            return Err(
                "has_out_tensor_scale_buf is only valid for dense GEMM with nvfp4 output".into(),
            );
        }
        if bits_opt.is_some() {
            return Err(
                "out_tensor_scale static attribute and has_out_tensor_scale_buf are mutually exclusive"
                    .into(),
            );
        }
        return Ok(());
    }
    let needs_scale = (matches!(kind, GemmKernelKind::Dense)
        && matches!(output_dtype, GemmOutputDType::NvFp4))
        || (matches!(kind, GemmKernelKind::SplitKGemv)
            && matches!(scale_mode, GemmScaleMode::BlockScaledNvFp4));
    match (needs_scale, bits_opt) {
        (true, Some(bits)) => {
            let val = f32::from_bits(bits);
            if !val.is_finite() || val <= 0.0 {
                return Err(
                    "GEMM/GEMV NvFp4 tensor scale must be finite and strictly positive".into(),
                );
            }
            Ok(())
        }
        (true, None) => {
            Err("GEMM/GEMV NvFp4 requires explicit tensor_scale attribute".into())
        }
        (false, Some(_)) => Err(
            "tensor scale attribute is only valid for dense GEMM nvfp4 output or SplitKGemv nvfp4 weights"
                .into(),
        ),
        (false, None) => Ok(()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4GemmPlan {
    /// A live selector's chosen cluster. Offline requests derive this at emission.
    pub selected_cluster: Option<std::num::NonZeroU32>,
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    pub out_tensor_scale_bits: Option<u32>,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
    pub io_dtype: ReductionIoDType,
    pub round_pre_act: bool,
    pub round_logits: bool,
    pub emit_best: bool,
    pub keep_oob_logsumexp: bool,
    /// Whether a `LinearCe` forward also stores its logits (`LinearCeSpec::store_logits`), its composite's
    /// `store_logits` attribute.
    pub store_logits: bool,
    pub b_kn: bool,
    /// The buffers B lies in side by side (`Stage4GemmSpec::b_parts`), its composite's `b_parts` attribute: its
    /// operands B's parts in order, after A.
    pub b_parts: u8,
    pub epilogue_scales: GemmEpilogueScales,
    pub input_tiled_scales: bool,
    /// When `true` on block-scaled `GroupedGmm`, weight block scales (`p_sfb`/`p_sfb1`) use
    /// Blackwell 128×4 tiled rank-5 layout independently of flat rank-2 activation scales (`p_sfa`).
    pub b_tiled_scales: bool,
    /// The element programs a dense or grouped GEMM runs (`PlanHooks`).
    pub hooks: PlanHooks,
    /// Whether a grouped GEMM's matrices are a bank's from its operand `first` on (`GroupedCall::first`), its
    /// composite's `first` attribute.
    pub first: bool,
    /// Whether a grouped GEMM shares a single `[1, N, K]` / `[1, K, N]` matrix across `G > 1`
    /// logical groups (`GroupedCall::shared_matrix`), derived when `!first && W.dims[0] == 1 && G > 1`.
    pub shared_matrix: bool,
    /// Whether a grouped GEMM's rows lie where its last operand `scatter` says (`GroupedCall::scatter`), its
    /// composite's `scatter` attribute.
    pub scatter: bool,
    /// Whether a dense GEMM requires bit-exact deterministic accumulation (forbids unordered atomic
    /// split-K; routes split-K through ordered `[S, M, N]` partial-plane `SplitPair`).
    pub deterministic: bool,
    /// Whether `GroupedGmm` with `gather_mode=gathered_rows` and `prologue_a` indexes `prologue_a`
    /// side operands by routed slot `[0, M_out)` (`gather.dim[0]`) instead of source row `[0, M_src)`.
    pub routed_prologue_a: bool,
    /// When `true` on Blackwell TMA `GroupedGmm`, multiplies two half-depth pairs `(A0, W0)` and
    /// `(A1, W1)` into one accumulator (`A0 @ W0^T + A1 @ W1^T`).
    pub k_parted: bool,
}

/// A product after layout selection. The reference is a cost estimate for a
/// regular library GEMM, including any separate transforms. It cannot use the
/// learned residual of a native kernel or assume a copy instruction that the
/// actual leading dimension forbids.
#[derive(Clone, Copy)]
pub(crate) struct ProductSurface {
    pub dtype: MmaDType,
    pub output: GemmOutputDType,
    pub batch: u32,
    pub b_batch: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_km: bool,
    pub b_kn: bool,
    pub triangular: bool,
    pub epilogue: GemmEpilogue,
    pub accumulate: bool,
}

impl ProductSurface {
    /// Traffic of the actual launch, including repeated reads of a broadcast
    /// matrix, both drains of off-diagonal tiles, padding and partial sums.
    fn charge(
        self,
        plan: GemmLaunchPlan,
        facts: &NvidiaTargetFacts,
        side_bytes: f64,
        scratch: u64,
        native: bool,
    ) -> Result<f64, XlaError> {
        use rime_facts::gbdt::LaunchFeatureInput;
        use rime_facts::quote::{quote, pricing_sku};
        use rime_facts::work::{Work, launch_seconds};
        use rime_ptx::codegen::gemm::plan::gemm_row_stride_tma_aligned;
        let target = cost::priced_target(facts).map_err(|e| XlaError::Wire(format!("product rates: {e:?}")))?;
        let sm = target.spec();
        let bytes = f64::from(self.dtype.element_bits()) / 8.0;
        let rows = f64::from(self.m.div_ceil(plan.tile_m));
        let cols = f64::from(self.n.div_ceil(plan.tile_n));
        let tiles = if native && self.triangular { rows * (rows + 1.0) / 2.0 } else { rows * cols };
        let batch = f64::from(self.batch);
        let splits = f64::from(plan.splits);
        let products = batch * tiles;
        let groups = if plan.uses_cta_group_2 { 2.0 } else { 1.0 };
        let programs = products * groups * splits;
        let depth = f64::from(self.k.div_ceil(plan.tile_k)) * f64::from(plan.tile_k);
        let tm = f64::from(plan.tile_m);
        let tn = f64::from(plan.tile_n);
        let a = products * tm * depth * bytes;
        let b = products * tn * depth * bytes;
        let output = batch * f64::from(self.m) * f64::from(self.n)
            * f64::from(self.output.element_bytes());
        let left = batch * f64::from(self.m);
        let right = if self.triangular { 0.0 } else { f64::from(self.b_batch) * f64::from(self.n) };
        let inputs = (left + right) * f64::from(self.k) * bytes;
        let stride_a = if self.a_km { self.m } else { self.k };
        let stride_b = if self.b_kn { self.n } else { self.k };
        // Each software load must also stage its value. The vector size is
        // the largest legal common alignment of the row stride and 128 bits.
        let copy_ops = |amount: f64, stride: u32, tma: bool| {
            if tma && gemm_row_stride_tma_aligned(self.dtype, stride) {
                return 0.0;
            }
            let row_bits = u64::from(stride) * u64::from(self.dtype.element_bits());
            let vector_bits = 1u64 << row_bits.trailing_zeros().min(128u64.trailing_zeros());
            2.0 * amount * 8.0 / vector_bits as f64
        };
        let writes = if scratch > 0 { scratch as f64 } else { output };
        let work = Work {
            flops: 2.0 * products * tm * tn * depth,
            device_bytes: inputs + writes + side_bytes,
            l2_bytes: a + b + writes + side_bytes,
            compulsory_l2_bytes: inputs + writes + side_bytes,
            shared_bytes: 2.0 * (a + b),
            control: copy_ops(a, stride_a, plan.uses_tma) + copy_ops(b, stride_b, plan.b_uses_tma),
            kernels: 1.0,
            ..Work::default()
        };
        let warps = f64::from(plan.threads_per_block) / 32.0;
        let registers = rime_ptx::codegen::gemm::specialized::product_ring_registers(&plan, facts)
            .unwrap_or_else(|| cost::staged_product_registers(&plan, false));
        let live_regs = f64::from(registers) / f64::from(plan.threads_per_block);
        let slots = (facts.smem_per_sm / (plan.smem_bytes + facts.reserved_smem_per_cta))
            .min(facts.block_registers / registers)
            .min(facts.max_tmem_columns.checked_div(plan.tmem_columns).unwrap_or(facts.resident_blocks))
            .min(facts.resident_threads / plan.threads_per_block)
            .min(facts.resident_blocks)
            .max(1);
        let analytic = launch_seconds(&work, programs as i64, &target, i64::from(slots), warps, None);
        let sku = pricing_sku(facts.target_sm).ok_or_else(|| XlaError::Wire("missing product target".into()))?;
        let context = PlanningContext::current();
        let profile = context.profile().filter(|p| p.sku() == sku);
        let launch = LaunchFeatureInput {
            work, programs: programs as u64, resident: slots.into(), warps, live_regs,
            shared_bytes_cta: plan.smem_bytes.into(), wave_slots: None,
        };
        let mut price = if native {
            quote(sku, "gemm", &[launch], analytic).map_err(|e| XlaError::Wire(e.to_string()))?
        } else if let Some(p) = profile {
            rime_facts::quote::analytic_on_node(p, &[launch], analytic)
                .map_err(|e| XlaError::Wire(e.to_string()))?
        } else if let Some(part) = rime_facts::catalog::pinned_facts_for(sku) {
            let (floor, _) = rime_facts::gbdt::extract_residual_features_from_facts(
                part, &[launch], Some(analytic), None,
            ).map_err(|e| XlaError::Wire(e.to_string()))?;
            analytic.max(floor)
        } else {
            analytic
        };
        if scratch > 0 {
            price += Self::extra(facts, writes + output)?;
        }
        if let Some(ring) = facts.ring {
            let cycles = f64::from(ring.copy_latency_cycles);
            let hz = profile.map(|p| p.measured_clock_mhz() * 1e6)
                .or_else(|| sm.loaded_clock_hz()).ok_or_else(|| XlaError::Wire("missing product clock".into()))?;
            price += cycles / hz;
        }
        Ok(price)
    }

    fn extra(facts: &NvidiaTargetFacts, bytes: f64) -> Result<f64, XlaError> {
        let target = cost::priced_target(facts).map_err(|e| XlaError::Wire(format!("copy rates: {e:?}")))?;
        let rate = target.rates(true).device.ok_or_else(|| XlaError::Wire("missing copy rate".into()))?;
        let profile = rime_facts::quote::PlanningContext::current();
        let scale = profile.profile().filter(|p| rime_facts::quote::pricing_sku(facts.target_sm) == Some(p.sku()))
            .map_or(1.0, |p| p.dram_scale());
        Ok(cost::extra_kernel_launch_seconds(*facts) + rate.per(bytes) / scale)
    }

    /// Derive legal unhooked alternatives with the device's ordinary tile
    /// legalizer. Each copy and each intermediate lives in this comparison,
    /// including any K padding needed to turn a strided copy into a TMA.
    pub(crate) fn reference(
        self, facts: &NvidiaTargetFacts, side_bytes: f64, hooks: &PlanHooks,
    ) -> Result<Option<f64>, XlaError> {
        use rime_ptx::codegen::gemm::plan::{GemmReads, derive_gemm_plan_for_b};
        let mut best: Option<f64> = None;
        let width = f64::from(self.dtype.element_bits()) / 8.0;
        let packed_k = self.k.checked_next_multiple_of(128 / self.dtype.element_bits());
        let pad = packed_k.filter(|&p| p != self.k && (!self.a_km || !self.b_kn) && facts.supports_tma);
        let separate_epilogue = hooks.epilogue.is_some() || self.epilogue.is_gated_packed()
            || matches!(self.epilogue, GemmEpilogue::Silu | GemmEpilogue::ReluSq)
            || (self.accumulate && self.epilogue.has_residual());
        for depth in std::iter::once(self.k).chain(pad) {
            let mut extra = 0.0;
            let elements = |rows: u32, batch: u32| f64::from(rows) * f64::from(batch);
            // An unfused transform is a real launch. Price its pointwise
            // program, extra results and side reads where they are used.
            let mut product_sides = side_bytes;
            let mut transform = |rows: u32, cols: u32, batch: u32, program: Option<&Program>,
                                 read_bytes: f64, write_bytes: f64| {
                let op = cost::block_quantize_price_opts(program, rows, cols);
                let sides = op.prologue_side_bytes as f64 * f64::from(batch);
                product_sides = (product_sides - sides).max(0.0);
                let lanes = f64::from(rows) * f64::from(cols) * f64::from(batch);
                cost::raw_pointwise_seconds(cost::PointwiseWork {
                    io_bytes: (read_bytes + write_bytes + sides) as u64,
                    out_bytes: write_bytes as u64,
                    operations: lanes * (f64::from(op.prologue_fp_ops) + f64::from(op.prologue_int_ops)),
                    exponentials: lanes * f64::from(op.prologue_special_ops),
                    conversions: lanes * f64::from(op.prologue_convs),
                    ..Default::default()
                }, facts).map_err(|e| XlaError::Wire(format!("materialized transform: {e:?}")))
            };
            for (rows, count, hook) in [
                (self.m, self.batch, hooks.a.as_ref()),
                (self.n, if self.triangular { 0 } else { self.b_batch }, hooks.b.as_ref()),
            ] {
                if count > 0 && (hook.is_some() || depth != self.k) {
                    let size = elements(rows, count) * width;
                    extra += transform(rows, self.k, count, hook.map(|(_, prog)| prog),
                        size * f64::from(self.k), size * f64::from(depth))?;
                }
            }
            if separate_epilogue {
                let n_out = if self.epilogue.is_gated_packed() { self.n / 2 } else { self.n };
                let row_bytes = hooks.epilogue.as_ref().map_or(
                    f64::from(n_out) * f64::from(self.output.element_bytes()),
                    |program| program.outputs().iter().map(|out| cost::hook_output_row_bytes(out, n_out)).sum(),
                );
                let rows = elements(self.m, self.batch);
                extra += transform(self.m, n_out, self.batch, hooks.epilogue.as_ref(),
                    4.0 * rows * f64::from(self.n), rows * row_bytes)?;
            }
            let output_dtype = if separate_epilogue { GemmOutputDType::F32 } else { self.output };
            let surface = Self { k: depth, output: output_dtype, ..self };
            for persistent in [true, false] {
                let request = GemmPlanRequest {
                    kind: GemmKernelKind::Dense, dtype: self.dtype, output_dtype,
                    epilogue: GemmEpilogue::Plain, scale_mode: GemmScaleMode::None,
                    gather_mode: GemmGatherMode::None, m: self.m, n: self.n, k: depth, groups: 1,
                    accumulate: false, tiled_scales: false, persistent, uses_pdl: false, uses_clc: false,
                    accurate: false, requested_tile_m: 0, requested_tile_n: 0, requested_tile_k: 0,
                    requested_stages: 0, requested_splits: 1,
                };
                if let Ok(plan) = derive_gemm_plan_for_b(request, *facts, self.b_kn, GemmReads::NONE) {
                    let mut pending = vec![plan];
                    let mut seen = std::collections::BTreeSet::new();
                    while let Some(tile) = pending.pop() {
                        if !seen.insert((tile.tile_m, tile.tile_n)) {
                            continue;
                        }
                        let seconds = surface.charge(tile, facts, product_sides, 0, false)? + extra;
                        best = Some(best.map_or(seconds, |prev| prev.min(seconds)));
                        // A library can divide an underfilled grid into smaller
                        // blocks. Stop subdividing when a whole wave is active
                        // or no legal subdivision exists on this device.
                        let grid = u64::from(self.m.div_ceil(tile.tile_m))
                            * u64::from(self.n.div_ceil(tile.tile_n));
                        if grid >= u64::from(facts.multiprocessors.div_ceil(self.batch)) {
                            continue;
                        }
                        for (m, n) in [(tile.tile_m / 2, tile.tile_n), (tile.tile_m, tile.tile_n / 2)] {
                            let requested = GemmPlanRequest {
                                requested_tile_m: m, requested_tile_n: n, ..request
                            };
                            if let Ok(next) = derive_gemm_plan_for_b(requested, *facts, self.b_kn, GemmReads::NONE) {
                                pending.push(next);
                            }
                        }
                    }
                }
            }
        }
        Ok(best)
    }

    /// Compare only contracts a library GEMM expresses. Pinned launches and
    /// standalone calls have no choice to make. Admission always comes first.
    pub(crate) fn decide(
        self, req: &RegionPlanRequest, mut result: PlanResult,
        hooks: &PlanHooks, compare: bool, scratch: u64,
    ) -> Result<PlanResult, XlaError> {
        let Some(launch) = result.gemm_launch else { return Ok(result) };
        if !matches!(self.dtype, MmaDType::Bf16 | MmaDType::F16)
            || !matches!(self.output, GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32)
        {
            return Ok(result);
        }
        let target = check_plan_target(req).map_err(XlaError::Wire)?;
        let facts = device_facts(target, req.target.smem_per_block_optin, req.target.sm_count)
            .map_err(XlaError::Wire)?;
        let first_side = if self.triangular { 1 } else { 2 };
        let side_bytes = req.operands.iter().skip(first_side).map(|op| {
            op.dims.iter().map(|&dim| dim as f64).product::<f64>() * op.dtype.byte_width() as f64
        }).sum();
        let native = if result.gemm_price.is_some() {
            let Some(seconds) = result.gemm_seconds()? else { return Ok(result) };
            seconds
        } else {
            let seconds = self.charge(launch, &facts, side_bytes, scratch, true)?;
            result = result.with_seconds(Some(seconds));
            seconds
        };
        // An explicitly aliased result must overwrite its operand.
        // Inlining a portable decomposition cannot certify this promise.
        if compare && matches!(&result.outcome, PlanOutcome::Accepted(abi) if abi.output_aliases.is_empty())
            && let Some(reference) = self.reference(&facts, side_bytes, hooks)?
            && reference < native
        {
            return Ok(PlanResult::reference(format!(
                "{} product: library estimate {reference:e} s, native {native:e} s", req.composite_name
            )));
        }
        Ok(result)
    }
}

impl Stage4GemmPlan {
    fn plain_defaults(
        target_sm: TargetSm,
        req: GemmPlanRequest,
        max_smem_bytes: u32,
        sm_count: u32,
    ) -> Self {
        Self {
            selected_cluster: None,
            target_sm,
            req,
            out_tensor_scale_bits: None,
            max_smem_bytes,
            sm_count,
            io_dtype: ReductionIoDType::F32,
            round_pre_act: false,
            round_logits: false,
            emit_best: false,
            keep_oob_logsumexp: false,
            store_logits: false,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            b_tiled_scales: false,
            hooks: PlanHooks::default(),
            first: false,
            shared_matrix: false,
            scatter: false,
            deterministic: false,
            routed_prologue_a: false,
            k_parted: false,
        }
    }
}

/// The element programs a dense or grouped GEMM runs (`rime_ptx::codegen::gemm::Hooks`), each its composite's
/// attribute as `Program::canonical` text: `hook`, its epilogue's; `prologue_a` and `prologue_b`, an
/// operand's, which lies as that operand's own type (`gemm::Read`), or packed as `prologue_b_packing` says
/// (`packing_of`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanHooks {
    pub epilogue: Option<Program>,
    pub a: Option<(Stored, Program)>,
    pub b: Option<(Stored, Program)>,
}

/// How an operand read through a program lies, of wire type `dtype`: packed in 32-bit words as `packing` says,
/// or as its own type's elements.
fn stored_as(packing: Option<&str>, dtype: Dtype) -> Option<Stored> {
    match (packing, dtype) {
        (Some(text), Dtype::U32) => Packing::parse(text).map(Stored::Packed),
        (None, Dtype::S8) => Some(Stored::SignedI8),
        (None, dtype) => wire_dtype_to_mma_dtype(dtype).map(Stored::Elements),
        (Some(_), _) => None,
    }
}

/// A read operand's `Stored` on the wire: its tag, then its element type's, or its packing's counts.
impl WireCodec for Stored {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        match *self {
            Stored::Elements(dtype) => {
                out.push(0);
                write_wire(out, &dtype)?;
            }
            Stored::Packed(packing) => {
                out.push(1);
                write_wire(out, &packing.group)?;
                write_wire(out, &packing.words)?;
                out.push(packing.planes().count() as u8);
                for plane in packing.planes() {
                    write_wire(out, &plane.bits)?;
                    write_wire(out, &plane.words)?;
                    write_wire(out, &plane.offset)?;
                }
            }
            Stored::SignedI8 => out.push(2),
        }
        Ok(())
    }

    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        match cur.read_u8()? {
            0 => Ok(Stored::Elements(cur.read_wire()?)),
            1 => {
                let (group, words) = (cur.read_u32()?, cur.read_u32()?);
                let mut planes = [None, None];
                let count = usize::from(cur.read_u8()?);
                if count == 0 || count > planes.len() {
                    return Err(XlaError::Wire(format!("a packed GEMM operand of {count} streams")));
                }
                for plane in planes.iter_mut().take(count) {
                    *plane = Some(Plane { bits: cur.read_u8()?, words: cur.read_u16()?, offset: cur.read_u16()? });
                }
                Ok(Stored::Packed(Packing { group, words, planes }))
            }
            2 => Ok(Stored::SignedI8),
            tag => Err(XlaError::Wire(format!("unknown GEMM read operand tag {tag}"))),
        }
    }
}

impl PlanHooks {
    pub fn hooks(&self) -> Hooks<'_> {
        fn read(read: &Option<(Stored, Program)>) -> Option<Read<'_>> {
            read.as_ref().map(|(stored, program)| Read { stored: *stored, program })
        }
        Hooks { epilogue: self.epilogue.as_ref(), a: read(&self.a), b: read(&self.b) }
    }

    pub fn is_empty(&self) -> bool {
        self.epilogue.is_none() && self.a.is_none() && self.b.is_none()
    }
}

impl Stage4GemmPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.req.kind {
            GemmKernelKind::Dense => COMPOSITE_STAGE4_GEMM,
            GemmKernelKind::GroupedGmm => COMPOSITE_GROUPED_GMM,
            GemmKernelKind::GroupedTgmm => COMPOSITE_GROUPED_TGMM,
            GemmKernelKind::SplitKGemv => COMPOSITE_SPLITK_GEMV,
            GemmKernelKind::SplitKGemvMerge => COMPOSITE_SPLITK_GEMV_MERGE,
            GemmKernelKind::LinearCe => COMPOSITE_LINEAR_CE,
            GemmKernelKind::LinearCeMerge => COMPOSITE_LINEAR_CE_MERGE,
        }
    }

    /// Operand index of the `[G+1]` group-offsets tensor for grouped GEMMs (`None` for dense/other).
    pub const fn grouped_offsets_arg_index(&self) -> Option<u16> {
        match self.req.kind {
            GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => {
                Some(rime_ptx::codegen::gemm::grouped_offsets_arg_index(self.b_parts, self.k_parted))
            }
            _ => None,
        }
    }

    fn product_surface(&self, whole: bool) -> Option<ProductSurface> {
        let req = self.req;
        let tgmm = req.kind == GemmKernelKind::GroupedTgmm && whole && req.groups == 1;
        if !(req.kind.is_dense() || tgmm)
            || req.scale_mode != GemmScaleMode::None
            || req.gather_mode != GemmGatherMode::None
            || self.b_parts != 1 || self.k_parted || self.scatter || self.first
            || !req.persistent || req.uses_clc || req.uses_pdl
            || req.requested_tile_m != 0 || req.requested_tile_n != 0 || req.requested_tile_k != 0
            || req.requested_stages != 0 || req.requested_splits > 1
        {
            return None;
        }
        let (m, n, k) = if tgmm { (req.n, req.k, req.m) } else { (req.m, req.n, req.k) };
        Some(ProductSurface {
            dtype: req.dtype, output: req.output_dtype, batch: 1, b_batch: 1, m, n, k,
            a_km: tgmm, b_kn: tgmm || self.b_kn, triangular: false,
            epilogue: req.epilogue, accumulate: req.accumulate,
        })
    }

    /// Names every non-product fused capability this GEMM launch performs (epilogue activation/bias/
    /// residual/gate, operand/epilogue element programs, accumulation, grouped gather/scatter/first/
    /// shared-matrix/multi-part banks, block-quantized output, epilogue scales, or linear CE loss).
    pub(crate) fn fused_parts(&self) -> Vec<&'static str> {
        let mut parts = Vec::new();
        // A split GEMV's launch stores its partial sums: its epilogue is the merge's.
        let partial = matches!(self.req.kind, GemmKernelKind::SplitKGemv) && self.req.requested_splits > 1;
        if !partial && !matches!(self.req.epilogue, GemmEpilogue::Plain) {
            parts.push(self.req.epilogue.tag());
        }
        if self.hooks.a.is_some() {
            parts.push("hook_a");
        }
        if self.hooks.b.is_some() {
            parts.push("hook_b");
        }
        if self.hooks.epilogue.is_some() {
            parts.push("hook_epilogue");
        }
        if self.req.accumulate {
            parts.push("accumulate");
        }
        match self.req.gather_mode {
            GemmGatherMode::None => {}
            GemmGatherMode::GatheredRows => parts.push("gather_rows"),
            GemmGatherMode::GatheredSteps => parts.push("gather_steps"),
            GemmGatherMode::GatheredBoth => parts.push("gather_both"),
        }
        if self.scatter {
            parts.push("scatter");
        }
        if self.first {
            parts.push("first");
        }
        if self.shared_matrix {
            parts.push("shared_matrix");
        }
        if self.b_parts > 1 {
            parts.push("b_parts");
        }
        if self.req.output_dtype.is_block_quant() {
            parts.push("block_quant_out");
        }
        if self.epilogue_scales.any()
            || (self.req.output_dtype.is_block_quant() && self.out_tensor_scale_bits.is_some())
        {
            parts.push("epilogue_scales");
        }
        if matches!(self.req.kind, GemmKernelKind::LinearCe) {
            parts.push("linear_ce");
        }
        parts
    }

    fn validate_kind_fields(&self) -> Result<(), String> {
        if self.selected_cluster.is_some() && (
            !matches!(self.req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm)
            || self.req.requested_tile_m == 0 || self.req.requested_tile_n == 0
            || self.req.requested_tile_k == 0 || self.req.requested_stages == 0
            || (self.req.kind != GemmKernelKind::GroupedGmm && self.req.requested_splits == 0)
        ) {
            return Err("selected GEMM cluster requires a complete launch tile".into());
        }
        if self.first && !matches!(self.req.kind, GemmKernelKind::GroupedGmm) {
            return Err("a bank's first matrix is read by rime.grouped_gmm alone".into());
        }
        if self.shared_matrix
            && (!matches!(self.req.kind, GemmKernelKind::GroupedGmm)
                || self.first
                || self.req.groups <= 1)
        {
            return Err("shared_matrix is only valid for rime.grouped_gmm with G > 1 and without first".into());
        }
        if self.scatter && !matches!(self.req.kind, GemmKernelKind::GroupedGmm) {
            return Err("rows are scattered by rime.grouped_gmm alone".into());
        }
        if self.routed_prologue_a
            && (!matches!(self.req.kind, GemmKernelKind::GroupedGmm)
                || !matches!(self.req.gather_mode, GemmGatherMode::GatheredRows)
                || self.hooks.a.is_none())
        {
            return Err(
                "routed_prologue_a=true requires rime.grouped_gmm with gather_mode=gathered_rows and prologue_a"
                    .into(),
            );
        }
        if !matches!(self.b_parts, 1 | 2) {
            return Err(format!("Stage4GemmPlan b_parts={} must be 1 or 2", self.b_parts));
        }
        if self.b_parts != 1 && !matches!(self.req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm) {
            return Err("B lies in parts for rime.gemm and rime.grouped_gmm alone".into());
        }
        if self.deterministic && !matches!(self.req.kind, GemmKernelKind::Dense) {
            return Err("Stage4GemmPlan deterministic flag is only valid for dense GEMM".into());
        }
        if self.k_parted
            && (!matches!(self.req.kind, GemmKernelKind::GroupedGmm) || self.b_parts != 1)
        {
            return Err("Stage4GemmPlan k_parted is only valid for rime.grouped_gmm with b_parts=1".into());
        }
        let gemv_read = matches!(self.req.kind, GemmKernelKind::SplitKGemv)
            && self.hooks.epilogue.is_none()
            && self.hooks.a.is_none();
        if !self.hooks.is_empty()
            && !gemv_read
            && !matches!(
                self.req.kind,
                GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
            )
        {
            return Err(
                "a GEMM hook program runs in rime.gemm, rime.grouped_gmm, and rime.grouped_tgmm, and W's \
                 alone in rime.splitk_gemv"
                    .into(),
            );
        }
        validate_out_tensor_scale(
            self.req.kind,
            self.req.output_dtype,
            self.req.scale_mode,
            self.out_tensor_scale_bits,
            self.epilogue_scales.has_out_tensor_scale_buf,
        )?;
        let is_block_scaled_in = matches!(
            self.req.scale_mode,
            GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
        );
        // Input scales in tiles: block-scaled inputs', or a dense or grouped GEMM's B step scales one each 128
        // columns.
        let step_tiles = self.req.scale_mode.is_per_step()
            && matches!(self.req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm);
        if self.input_tiled_scales
            && !step_tiles
            && (!is_block_scaled_in
                || !matches!(
                    self.req.kind,
                    GemmKernelKind::Dense
                        | GemmKernelKind::GroupedGmm
                        | GemmKernelKind::GroupedTgmm
                ))
        {
            return Err(
                "input_tiled_scales=true requires block-scaled MXFP8/NVFP4 dense or grouped GEMM, or step scales"
                    .into(),
            );
        }
        if self.b_tiled_scales
            && (!is_block_scaled_in
                || !matches!(self.req.kind, GemmKernelKind::GroupedGmm)
                || self.input_tiled_scales)
        {
            return Err(
                "b_tiled_scales=true requires block-scaled GroupedGmm with flat activation scales"
                    .into(),
            );
        }
        match self.req.kind {
            GemmKernelKind::Dense => {
                if self.req.groups != 1 || !matches!(self.req.gather_mode, GemmGatherMode::None) {
                    return Err("dense GEMM requires groups == 1 and gather_mode == None".into());
                }
                if self.b_kn
                    && (self.req.dtype.is_block_scaled_fp4() || is_block_scaled_in)
                {
                    return Err(
                        "b_layout=kn does not support packed FP4 or block-scaled MXFP8/NVFP4 inputs (use K-minor B[N, K])"
                            .into(),
                    );
                }
                if !validate_gemm_round_pre_act(
                    self.req.epilogue,
                    self.req.output_dtype,
                    self.round_pre_act,
                ) {
                    return Err(
                        "dense GEMM round_pre_act requires swiglu_packed or geglu_packed epilogue with f32/bf16/f16 output"
                            .into(),
                    );
                }
                if self.round_logits
                    || self.emit_best
                    || self.store_logits
                    || self.keep_oob_logsumexp
                {
                    return Err("GEMM plan carries unsupported or GEMV/LinearCe-only fields".into());
                }
            }
            GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => {
                if self.req.groups == 0
                    || self.req.tiled_scales
                    || self.req.uses_clc
                    || !self.req.persistent
                    || self.req.output_dtype.is_block_quant()
                {
                    return Err("grouped GEMM plan carries unsupported dense-only fields".into());
                }
                if self.b_kn && (is_block_scaled_in || self.req.scale_mode.is_weight_only()) {
                    return Err(
                        "b_layout=kn does not support block-scaled or weight-only MXFP8/NVFP4 grouped inputs"
                            .into(),
                    );
                }
                if self.b_kn && self.req.dtype.is_block_scaled_fp4() {
                    return Err("b_layout=kn does not support packed FP4 inputs".into());
                }
                if matches!(self.req.kind, GemmKernelKind::GroupedTgmm)
                    && (!matches!(self.req.epilogue, GemmEpilogue::Plain)
                        || self.b_kn
                        || self.round_pre_act
                        || self.epilogue_scales.has_out_tensor_scale_buf
                        || (is_block_scaled_in
                            && !matches!(self.req.gather_mode, GemmGatherMode::None)))
                {
                    return Err(
                        "GroupedTgmm requires plain epilogue, default b_layout=nk, no round_pre_act, no out_tensor_scale_buf, and ungathered block-scaled inputs"
                            .into(),
                    );
                }
                if !validate_gemm_round_pre_act(
                    self.req.epilogue,
                    self.req.output_dtype,
                    self.round_pre_act,
                ) {
                    return Err(
                        "GroupedGmm round_pre_act requires swiglu_packed or geglu_packed epilogue with f32/bf16/f16 output"
                            .into(),
                    );
                }
                if (matches!(self.req.kind, GemmKernelKind::GroupedGmm)
                    && self.req.requested_splits != 0)
                    || self.round_logits
                    || self.emit_best
                    || self.store_logits
                    || self.keep_oob_logsumexp
                {
                    return Err("grouped GEMM plan carries unsupported or GEMV/LinearCe-only fields".into());
                }
            }
            GemmKernelKind::SplitKGemv | GemmKernelKind::SplitKGemvMerge => {
                if self.io_dtype.to_mma_dtype() != self.req.dtype {
                    return Err("SplitKGemv io_dtype disagrees with req.dtype".into());
                }
                let bad_scale = if matches!(self.req.kind, GemmKernelKind::SplitKGemv) {
                    matches!(self.req.scale_mode, GemmScaleMode::StepScales1x128)
                } else {
                    !matches!(self.req.scale_mode, GemmScaleMode::None)
                };
                if bad_scale
                    || self.req.tiled_scales
                    || self.req.persistent
                    || self.req.uses_clc
                    || self.req.requested_tile_m != 0
                    || self.req.requested_tile_n != 0
                    || self.req.requested_stages != 0
                {
                    return Err(
                        "SplitKGemv plan carries unsupported dense GEMM tiling/scale fields".into(),
                    );
                }
                if matches!(self.req.gather_mode, GemmGatherMode::GatheredSteps | GemmGatherMode::GatheredBoth)
                    || (matches!(self.req.gather_mode, GemmGatherMode::None)
                        && self.req.groups != 1)
                {
                    return Err("SplitKGemv plan has invalid gather_mode/groups combination".into());
                }
                if self.round_logits
                    || self.emit_best
                    || self.store_logits
                    || self.keep_oob_logsumexp
                    || self.b_kn
                    || self.epilogue_scales.any()
                {
                    return Err("SplitKGemv plan carries LinearCe/b_layout/epilogue-scale fields".into());
                }
                if self.round_pre_act && !self.req.epilogue.is_gated_packed() {
                    return Err(
                        "SplitKGemv round_pre_act requires swiglu_packed or geglu_packed epilogue"
                            .into(),
                    );
                }
                if matches!(self.req.kind, GemmKernelKind::SplitKGemv) {
                    if self.req.requested_splits == 0 {
                        return Err("SplitKGemv requested_splits must be at least 1".into());
                    }
                    if self.req.requested_splits > 1 {
                        if self.req.accumulate {
                            return Err(
                                "multi-split SplitKGemv does not accumulate; set accumulate on rime.splitk_gemv_merge"
                                    .into(),
                            );
                        }
                        if self.req.accurate {
                            return Err(
                                "multi-split SplitKGemv does not apply accurate activation; set accurate on rime.splitk_gemv_merge"
                                    .into(),
                            );
                        }
                        if self.round_pre_act {
                            return Err(
                                "multi-split SplitKGemv does not apply round_pre_act; set it on rime.splitk_gemv_merge"
                                    .into(),
                            );
                        }
                        if !matches!(
                            self.req.epilogue,
                            GemmEpilogue::Plain
                                | GemmEpilogue::SwigluPacked
                                | GemmEpilogue::GegluPacked
                        ) {
                            return Err(
                                "multi-split SplitKGemv only supports plain, swiglu_packed, or geglu_packed partials; apply other epilogues in rime.splitk_gemv_merge"
                                    .into(),
                            );
                        }
                    }
                } else {
                    if self.req.requested_splits < 2 {
                        return Err("SplitKGemvMerge requested_splits must be at least 2".into());
                    }
                    if self.req.requested_tile_k != 0 {
                        return Err("SplitKGemvMerge does not accept requested_tile_k".into());
                    }
                }
            }
            GemmKernelKind::LinearCe => {
                if !matches!(self.req.output_dtype, GemmOutputDType::F32)
                    || !matches!(self.req.epilogue, GemmEpilogue::Plain | GemmEpilogue::Bias)
                    || !matches!(self.req.scale_mode, GemmScaleMode::None)
                    || !matches!(self.req.gather_mode, GemmGatherMode::None)
                    || self.req.groups != 1
                    || self.req.accumulate
                    || self.req.tiled_scales
                    || self.req.persistent
                    || self.req.uses_clc
                    || self.round_pre_act
                    || self.req.requested_splits != 0
                    || self.keep_oob_logsumexp
                    || self.b_kn
                    || self.epilogue_scales.any()
                {
                    return Err("LinearCe plan carries unsupported fields".into());
                }
            }
            GemmKernelKind::LinearCeMerge => {
                if !matches!(self.req.dtype, MmaDType::Bf16)
                    || !matches!(self.req.output_dtype, GemmOutputDType::F32)
                    || !matches!(self.req.epilogue, GemmEpilogue::Plain)
                    || !matches!(self.req.scale_mode, GemmScaleMode::None)
                    || !matches!(self.req.gather_mode, GemmGatherMode::None)
                    || self.req.groups != 1
                    || self.req.accumulate
                    || self.req.tiled_scales
                    || self.req.persistent
                    || self.req.uses_clc
                    || self.req.requested_tile_m != 0
                    || self.req.requested_tile_n != 0
                    || self.req.requested_tile_k != 0
                    || self.req.requested_stages != 0
                    || self.round_pre_act
                    || self.req.requested_splits != 0
                    || self.round_logits
                    || self.store_logits
                    || self.b_kn
                    || self.epilogue_scales.any()
                {
                    return Err("LinearCeMerge plan carries unsupported fields".into());
                }
            }
        }
        Ok(())
    }

    fn grouped_options(&self) -> GroupedCall<'static> {
        GroupedCall {
            first: self.first,
            scatter: self.scatter,
            shared_matrix: self.shared_matrix,
            b_tiled_scales: self.b_tiled_scales,
            routed_prologue_a: self.routed_prologue_a,
            k_parted: self.k_parted,
            ..GroupedCall::default()
        }
    }

    fn to_spec_and_facts(&self) -> Result<(Stage4GemmKernelSpec<'_>, NvidiaTargetFacts), EmitError<String>> {
        let facts = device_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let spec = match self.req.kind {
            GemmKernelKind::Dense => Stage4GemmKernelSpec::Dense(
                Stage4GemmSpec {
                    target_sm: self.target_sm,
                    req: self.req,
                    b_kn: self.b_kn,
                    b_parts: self.b_parts,
                    epilogue_scales: self.epilogue_scales,
                    input_tiled_scales: self.input_tiled_scales,
                    round_pre_act: self.round_pre_act,
                },
                self.hooks.hooks(),
            ),
            GemmKernelKind::GroupedGmm => Stage4GemmKernelSpec::GroupedGmm(
                GroupedGemmSpec {
                    target_sm: self.target_sm,
                    req: self.req,
                    b_kn: self.b_kn,
                    b_parts: self.b_parts,
                    epilogue_scales: self.epilogue_scales,
                    input_tiled_scales: self.input_tiled_scales,
                    round_pre_act: self.round_pre_act,
                },
                GroupedCall { hooks: self.hooks.hooks(), ..self.grouped_options() },
            ),
            GemmKernelKind::GroupedTgmm => Stage4GemmKernelSpec::GroupedTgmm(
                GroupedGemmSpec {
                    target_sm: self.target_sm,
                    req: self.req,
                    b_kn: false,
                    b_parts: self.b_parts,
                    epilogue_scales: self.epilogue_scales,
                    input_tiled_scales: self.input_tiled_scales,
                    round_pre_act: false,
                },
                self.hooks.hooks(),
            ),
            GemmKernelKind::SplitKGemv => Stage4GemmKernelSpec::SplitKGemv(
                SplitKGemvSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: self.req,
                    round_pre_act: self.round_pre_act,
                },
                self.hooks.hooks(),
            ),
            GemmKernelKind::SplitKGemvMerge => {
                Stage4GemmKernelSpec::SplitKGemvMerge(SplitKGemvSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: self.req,
                    round_pre_act: self.round_pre_act,
                })
            }
            GemmKernelKind::LinearCe => Stage4GemmKernelSpec::LinearCe(LinearCeSpec {
                target_sm: self.target_sm,
                req: self.req,
                round_logits: self.round_logits,
                emit_best: self.emit_best,
                keep_oob_logsumexp: false,
                store_logits: self.store_logits,
            }),
            GemmKernelKind::LinearCeMerge => Stage4GemmKernelSpec::LinearCeMerge(LinearCeSpec {
                target_sm: self.target_sm,
                req: self.req,
                round_logits: false,
                emit_best: self.emit_best,
                keep_oob_logsumexp: self.keep_oob_logsumexp,
                store_logits: false,
            }),
        };
        Ok((spec, facts))
    }

    fn single_launch(&self) -> Result<(Stage4GemmKernelSpec<'_>, NvidiaTargetFacts), EmitError<String>> {
        let (mut spec, facts) = self.to_spec_and_facts()?;
        if self.deterministic && let Stage4GemmKernelSpec::Dense(s, _) = &mut spec {
            if s.req.requested_splits > 1 {
                return Err(emit_reason(EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily)));
            }
            s.req.requested_splits = 1;
        }
        Ok((spec, facts))
    }

    pub(crate) fn plan_kernel(&self) -> Result<PlannedGemmKernel, EmitError<String>> {
        PlanningContext::admission(self.selected_cluster).run(|| {
            let (spec, facts) = self.single_launch()?;
            let res = match spec {
                Stage4GemmKernelSpec::Dense(s, hooks) => {
                    plan_stage4_gemm_hooked(s, facts, hooks)
                }
                Stage4GemmKernelSpec::GroupedGmm(s, call) => plan_grouped_gmm_called(s, facts, call),
                Stage4GemmKernelSpec::GroupedTgmm(s, hooks) => plan_grouped_tgmm_called(s, facts, hooks),
                Stage4GemmKernelSpec::SplitKGemv(s, hooks) => {
                    plan_splitk_gemv_hooked(s, facts, hooks).map_err(EmitError::Plan)
                }
                Stage4GemmKernelSpec::SplitKGemvMerge(s) => {
                    plan_splitk_gemv_merge_with_facts(s, facts).map_err(EmitError::Plan)
                }
                Stage4GemmKernelSpec::LinearCe(s) => plan_linear_ce_fwd_with_facts(s, facts),
                Stage4GemmKernelSpec::LinearCeMerge(s) => {
                    plan_linear_ce_merge_with_facts(s, facts).map_err(EmitError::Plan)
                }
            };
            res.map_err(emit_reason)
        })
    }

    /// A dense or hooked TGMM split pair (`plan_stage4_gemm_pair` / `plan_grouped_tgmm_pair`): none for another kind,
    /// or a product planned whole.
    pub(crate) fn plan_pair(&self) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<String>> {
        PlanningContext::admission(self.selected_cluster).run(|| {
            match self.to_spec_and_facts()? {
                (Stage4GemmKernelSpec::Dense(s, hooks), facts) => {
                    plan_stage4_gemm_pair_for(s, facts, hooks, self.deterministic).map_err(emit_reason)
                }
                (Stage4GemmKernelSpec::GroupedTgmm(s, hooks), facts) => {
                    plan_grouped_tgmm_pair(s, facts, hooks).map_err(emit_reason)
                }
                _ => Ok(None),
            }
        })
    }

    /// The split pair `plan_pair` plans, emitted.
    fn emit_pair(&self) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<String>> {
        PlanningContext::replay_cluster(self.selected_cluster, || {
            match self.to_spec_and_facts()? {
                (Stage4GemmKernelSpec::Dense(s, hooks), facts) => {
                    emit_stage4_gemm_pair_for(s, facts, hooks, self.deterministic).map_err(emit_reason)
                }
                (Stage4GemmKernelSpec::GroupedTgmm(s, hooks), facts) => {
                    emit_grouped_tgmm_pair(s, facts, hooks).map_err(emit_reason)
                }
                _ => Ok(None),
            }
        })
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, EmitError<String>> {
        PlanningContext::replay_cluster(self.selected_cluster, || {
            let (spec, facts) = self.single_launch()?;
            let res = match spec {
                Stage4GemmKernelSpec::Dense(s, hooks) => {
                    emit_stage4_gemm_ptx_hooked(s, facts, hooks)
                }
                Stage4GemmKernelSpec::GroupedGmm(s, call) => emit_grouped_gmm_ptx_called(s, facts, call),
                Stage4GemmKernelSpec::GroupedTgmm(s, hooks) => emit_grouped_tgmm_ptx_called(s, facts, hooks),
                Stage4GemmKernelSpec::SplitKGemv(s, hooks) => emit_splitk_gemv_ptx_hooked(s, facts, hooks),
                Stage4GemmKernelSpec::SplitKGemvMerge(s) => {
                    emit_splitk_gemv_merge_ptx_with_facts(s, facts)
                }
                Stage4GemmKernelSpec::LinearCe(s) => emit_linear_ce_fwd_ptx_with_facts(s, facts),
                Stage4GemmKernelSpec::LinearCeMerge(s) => emit_linear_ce_merge_ptx_with_facts(s, facts),
            };
            res.map_err(emit_reason)
        })
    }

    fn encode_admitted(&self, kernel: &PlannedGemmKernel, mode: cost::PairMode) -> Result<Vec<u8>, XlaError> {
        if PlanningContext::cache_id() == 0
            || !matches!(self.req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm)
        {
            return self.encode();
        }
        let launch = kernel.launch_plan.ok_or_else(|| XlaError::Wire("missing admitted GEMM tile".into()))?;
        let mut selected = self.clone();
        // Pinning a split count bypasses automatic competition at replay.
        // Ordered partial planes use the existing deterministic dense ABI.
        if self.req.kind == GemmKernelKind::Dense && mode == cost::PairMode::Ordered {
            selected.deterministic = true;
        }
        selected.req.requested_tile_m = launch.tile_m;
        selected.req.requested_tile_n = launch.tile_n;
        selected.req.requested_tile_k = launch.tile_k;
        selected.req.requested_stages = launch.stages;
        if self.req.kind != GemmKernelKind::GroupedGmm {
            selected.req.requested_splits = launch.splits;
        }
        selected.selected_cluster = std::num::NonZeroU32::new(launch.cluster_ctas);
        selected.encode()
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate_kind_fields().map_err(XlaError::Wire)?;
        let mut out = Vec::with_capacity(104);
        out.extend_from_slice(MAGIC_STAGE4_GEMM_PLAN);
        write_wire(&mut out, &RIME_XLA_ABI_VERSION)?;
        write_wire(&mut out, &self.target_sm)?;
        write_wire(&mut out, &self.req.kind)?;
        write_wire(&mut out, &self.req.dtype)?;
        write_wire(&mut out, &self.req.output_dtype)?;
        write_wire(&mut out, &self.req.epilogue)?;
        write_wire(&mut out, &self.req.scale_mode)?;
        write_wire(&mut out, &self.req.gather_mode)?;
        write_wire(&mut out, &self.req.m)?;
        write_wire(&mut out, &self.req.n)?;
        write_wire(&mut out, &self.req.k)?;
        write_wire(&mut out, &self.req.groups)?;
        write_wire(&mut out, &self.req.accumulate)?;
        write_wire(&mut out, &self.req.tiled_scales)?;
        write_wire(&mut out, &self.req.persistent)?;
        write_wire(&mut out, &self.req.uses_pdl)?;
        write_wire(&mut out, &self.req.uses_clc)?;
        write_wire(&mut out, &self.req.accurate)?;
        write_wire(&mut out, &self.req.requested_tile_m)?;
        write_wire(&mut out, &self.req.requested_tile_n)?;
        write_wire(&mut out, &self.req.requested_tile_k)?;
        write_wire(&mut out, &self.req.requested_stages)?;
        write_wire(&mut out, &self.out_tensor_scale_bits)?;
        write_wire(&mut out, &self.max_smem_bytes)?;
        write_wire(&mut out, &self.sm_count)?;
        match self.req.kind {
            GemmKernelKind::SplitKGemv | GemmKernelKind::SplitKGemvMerge => {
                write_wire(&mut out, &self.io_dtype)?;
                write_wire(&mut out, &self.round_pre_act)?;
                write_wire(&mut out, &self.req.requested_splits)?;
            }
            GemmKernelKind::LinearCe | GemmKernelKind::LinearCeMerge => {
                write_wire(&mut out, &self.round_logits)?;
                // Its outputs past the summaries: bit 0 the best columns, bit 1 the logits.
                out.push(pack_flags_u8(&[self.emit_best, self.store_logits]));
            }
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => {}
        }
        let gemm_rpa = matches!(
            self.req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
        ) && self.round_pre_act;
        let gemm_splits = matches!(
            self.req.kind,
            GemmKernelKind::Dense | GemmKernelKind::GroupedTgmm
        ) && self.req.requested_splits != 0;
        let has_v016_ext = self.selected_cluster.is_some()
            || self.input_tiled_scales
            || gemm_rpa
            || gemm_splits
            || !self.hooks.is_empty()
            || self.first
            || self.shared_matrix
            || self.scatter
            || self.b_parts != 1
            || self.deterministic
            || self.b_tiled_scales
            || self.routed_prologue_a
            || self.k_parted;
        if self.b_kn || self.epilogue_scales.any() || self.keep_oob_logsumexp || has_v016_ext {
            write_wire(&mut out, &self.b_kn)?;
            out.push(self.epilogue_scales.to_mask());
            write_wire(&mut out, &self.keep_oob_logsumexp)?;
            if has_v016_ext {
                out.push(pack_flags_u8(&[
                    self.input_tiled_scales,
                    gemm_rpa,
                    gemm_splits,
                    self.hooks.epilogue.is_some(),
                    self.hooks.a.is_some(),
                    self.hooks.b.is_some(),
                    self.first,
                    self.scatter,
                ]));
                if gemm_splits {
                    write_wire(&mut out, &self.req.requested_splits)?;
                }
                // Each program as its canonical text, an operand's after the type it lies as.
                if let Some(program) = &self.hooks.epilogue {
                    write_wire(&mut out, program)?;
                }
                for (stored, program) in [&self.hooks.a, &self.hooks.b].into_iter().flatten() {
                    write_wire(&mut out, stored)?;
                    write_wire(&mut out, program)?;
                }
                // Trailing flags byte past the programs (bit 0: `deterministic`, bit 1: `b_parts == 2`,
                // bit 2: `shared_matrix`, bit 3: `b_tiled_scales`, bit 4: `routed_prologue_a`,
                // bit 5: `k_parted`, bit 6: selected cluster count follows), omitted when all are default (`0`).
                let tail_flags = u8::from(self.deterministic)
                    | if self.b_parts == 2 { 0x02 } else { 0 }
                    | if self.shared_matrix { 0x04 } else { 0 }
                    | if self.b_tiled_scales { 0x08 } else { 0 }
                    | if self.routed_prologue_a { 0x10 } else { 0 }
                    | if self.k_parted { 0x20 } else { 0 }
                    | if self.selected_cluster.is_some() { 0x40 } else { 0 };
                if tail_flags != 0 {
                    out.push(tail_flags);
                    if let Some(count) = self.selected_cluster {
                        write_wire(&mut out, &count.get())?;
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_GEMM_PLAN, "Stage4GemmPlan")?;
        let target_sm: TargetSm = cur.read_wire()?;
        let kind: GemmKernelKind = cur.read_wire()?;
        let dtype: MmaDType = cur.read_wire()?;
        let output_dtype: GemmOutputDType = cur.read_wire()?;
        let epilogue: GemmEpilogue = cur.read_wire()?;
        let scale_mode: GemmScaleMode = cur.read_wire()?;
        let gather_mode: GemmGatherMode = cur.read_wire()?;
        let m = cur.read_u32()?;
        let n = cur.read_u32()?;
        let k = cur.read_u32()?;
        let groups = cur.read_u32()?;
        let accumulate = cur.read_bool()?;
        let tiled_scales = cur.read_bool()?;
        let persistent = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let uses_clc = cur.read_bool()?;
        let accurate = cur.read_bool()?;
        let requested_tile_m = cur.read_u32()?;
        let requested_tile_n = cur.read_u32()?;
        let requested_tile_k = cur.read_u32()?;
        let requested_stages = cur.read_u32()?;
        let out_tensor_scale_bits: Option<u32> = cur.read_wire()?;
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        let (io_dtype, mut round_pre_act, mut requested_splits, round_logits, outputs) = match kind {
            GemmKernelKind::SplitKGemv | GemmKernelKind::SplitKGemvMerge => (
                cur.read_wire()?,
                cur.read_bool()?,
                cur.read_u32()?,
                false,
                0,
            ),
            GemmKernelKind::LinearCe | GemmKernelKind::LinearCeMerge => (
                ReductionIoDType::F32,
                false,
                0,
                cur.read_bool()?,
                cur.read_flags_u8(2, "Stage4GemmPlan LinearCe outputs")?,
            ),
            GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => {
                (ReductionIoDType::F32, false, 0, false, 0)
            }
        };
        let (emit_best, store_logits) = (outputs & 1 != 0, outputs & 2 != 0);
        let mut hooks = PlanHooks::default();
        let mut first = false;
        let mut shared_matrix = false;
        let mut scatter = false;
        let mut b_parts = 1;
        let mut deterministic = false;
        let mut b_tiled_scales = false;
        let mut routed_prologue_a = false;
        let mut k_parted = false;
        let mut selected_cluster = None;
        let (b_kn, epilogue_scales, keep_oob_logsumexp, input_tiled_scales) = if cur.remaining() > 0 {
            let b_kn = cur.read_bool()?;
            let scale_mask = cur.read_u8()?;
            let epilogue_scales = GemmEpilogueScales::from_mask(scale_mask).ok_or_else(|| {
                XlaError::Wire(format!(
                    "unknown Stage4GemmPlan epilogue_scales mask {scale_mask:#x}"
                ))
            })?;
            let keep_oob_logsumexp = cur.read_bool()?;
            let input_tiled_scales = if cur.remaining() > 0 {
                let flags = cur.read_u8()?;
                // A nonempty tail may follow without programs or split flags.
                if flags == 0 && cur.remaining() == 0 {
                    return Err(XlaError::Wire(format!(
                        "invalid Stage4GemmPlan v0.1.6 extension flags {flags:#x}"
                    )));
                }
                let gemm_rpa = (flags & 0x02) != 0;
                if gemm_rpa {
                    if !matches!(
                        kind,
                        GemmKernelKind::Dense
                            | GemmKernelKind::GroupedGmm
                            | GemmKernelKind::GroupedTgmm
                    ) {
                        return Err(XlaError::Wire(
                            "Stage4GemmPlan v0.1.6 gemm round_pre_act flag invalid for this kind"
                                .into(),
                        ));
                    }
                    round_pre_act = true;
                }
                if (flags & 0x04) != 0 {
                    if !matches!(kind, GemmKernelKind::Dense | GemmKernelKind::GroupedTgmm) {
                        return Err(XlaError::Wire(
                            "Stage4GemmPlan v0.1.6 gemm requested_splits flag invalid for this kind"
                                .into(),
                        ));
                    }
                    let rs = cur.read_u32()?;
                    if rs == 0 {
                        return Err(XlaError::Wire(
                            "non-canonical zero gemm requested_splits in v0.1.6 extension trailer"
                                .into(),
                        ));
                    }
                    requested_splits = rs;
                }
                if (flags & 0x08) != 0 {
                    hooks.epilogue = Some(cur.read_wire()?);
                }
                first = (flags & 0x40) != 0;
                scatter = (flags & 0x80) != 0;
                for (bit, read) in [(0x10, &mut hooks.a), (0x20, &mut hooks.b)] {
                    if (flags & bit) != 0 {
                        let stored = cur.read_wire()?;
                        *read = Some((stored, cur.read_wire()?));
                    }
                }
                if cur.remaining() > 0 {
                    let tail_flags = cur.read_u8()?;
                    if tail_flags == 0 || (tail_flags & !0x7F) != 0 {
                        return Err(XlaError::Wire(format!(
                            "non-canonical Stage4GemmPlan tail flags {tail_flags:#x}"
                        )));
                    }
                    deterministic = (tail_flags & 0x01) != 0;
                    if (tail_flags & 0x02) != 0 {
                        b_parts = 2;
                    }
                    shared_matrix = (tail_flags & 0x04) != 0;
                    b_tiled_scales = (tail_flags & 0x08) != 0;
                    routed_prologue_a = (tail_flags & 0x10) != 0;
                    k_parted = (tail_flags & 0x20) != 0;
                    if tail_flags & 0x40 != 0 {
                        selected_cluster = Some(std::num::NonZeroU32::new(cur.read_u32()?)
                            .ok_or_else(|| XlaError::Wire("empty selected cluster".into()))?);
                    }
                }
                (flags & 0x01) != 0
            } else {
                if !b_kn && !epilogue_scales.any() && !keep_oob_logsumexp {
                    return Err(XlaError::Wire(
                        "non-canonical all-default Stage4GemmPlan extension trailer".into(),
                    ));
                }
                false
            };
            (b_kn, epilogue_scales, keep_oob_logsumexp, input_tiled_scales)
        } else {
            (false, GemmEpilogueScales::default(), false, false)
        };
        cur.finish()?;
        let plan = Self {
            selected_cluster,
            target_sm,
            req: GemmPlanRequest {
                kind,
                dtype,
                output_dtype,
                epilogue,
                scale_mode,
                gather_mode,
                m,
                n,
                k,
                groups,
                accumulate,
                tiled_scales,
                persistent,
                uses_pdl,
                uses_clc,
                accurate,
                requested_tile_m,
                requested_tile_n,
                requested_tile_k,
                requested_stages,
                requested_splits,
            },
            out_tensor_scale_bits,
            max_smem_bytes,
            sm_count,
            io_dtype,
            round_pre_act,
            round_logits,
            emit_best,
            keep_oob_logsumexp,
            store_logits,
            b_kn,
            b_parts,
            deterministic,
            epilogue_scales,
            input_tiled_scales,
            b_tiled_scales,
            hooks,
            first,
            shared_matrix,
            scatter,
            routed_prologue_a,
            k_parted,
        };
        plan.validate_kind_fields().map_err(XlaError::Wire)?;
        Ok(plan)
    }
}

fn parse_gemv_gather_mode(
    attrs: &mut AttrMap<'_>,
    default_routed: bool,
) -> Result<Result<GemmGatherMode, String>, XlaError> {
    let gather_mode_attr = match attrs.take_str("gather_mode")? {
        Some(s) => match GemmGatherMode::from_str_name(s) {
            Ok(gm) => Some(gm),
            Err(reason) => return Ok(Err(reason)),
        },
        None => None,
    };
    let explicit_routed = attrs.take_opt_bool("routed")?;
    match (explicit_routed, gather_mode_attr) {
        (_, Some(mode @ (GemmGatherMode::GatheredSteps | GemmGatherMode::GatheredBoth))) => {
            Ok(Err(format!("SplitKGemv gathers its rows, not {mode:?}")))
        }
        (Some(false), Some(GemmGatherMode::GatheredRows)) => {
            Ok(Err("contradictory routed=false and gather_mode=gathered_rows".into()))
        }
        (Some(true), Some(GemmGatherMode::None)) => {
            Ok(Err("contradictory routed=true and gather_mode=none".into()))
        }
        (Some(true), _) | (_, Some(GemmGatherMode::GatheredRows)) => {
            Ok(Ok(GemmGatherMode::GatheredRows))
        }
        (Some(false), _) | (_, Some(GemmGatherMode::None)) => Ok(Ok(GemmGatherMode::None)),
        (None, None) => Ok(Ok(if default_routed {
            GemmGatherMode::GatheredRows
        } else {
            GemmGatherMode::None
        })),
    }
}

struct BuiltGemmPlan {
    plan: Stage4GemmPlan,
    explicit: bool,
    whole: bool,
    inplace_side: Option<u32>,
}

fn build_gemm_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
) -> Result<Result<BuiltGemmPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let kind = match req.composite_name.as_str() {
        COMPOSITE_STAGE4_GEMM => GemmKernelKind::Dense,
        COMPOSITE_GROUPED_GMM => GemmKernelKind::GroupedGmm,
        COMPOSITE_GROUPED_TGMM => GemmKernelKind::GroupedTgmm,
        COMPOSITE_SPLITK_GEMV => GemmKernelKind::SplitKGemv,
        COMPOSITE_SPLITK_GEMV_MERGE => GemmKernelKind::SplitKGemvMerge,
        COMPOSITE_LINEAR_CE => GemmKernelKind::LinearCe,
        COMPOSITE_LINEAR_CE_MERGE => GemmKernelKind::LinearCeMerge,
        other => {
            return Ok(Err(format!("unsupported Stage 4 GEMM composite {other:?}")));
        }
    };
    let min_ops = match kind {
        GemmKernelKind::SplitKGemvMerge => 1,
        GemmKernelKind::Dense | GemmKernelKind::SplitKGemv => 2,
        GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm | GemmKernelKind::LinearCe => 3,
        GemmKernelKind::LinearCeMerge => 5,
    };
    if req.operands.len() < min_ops || (!results_optional && req.results.is_empty()) {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!(
                "expected at least {min_ops} operands and 1 result, got ({}, {})",
                req.operands.len(),
                req.results.len()
            ),
        });
    }

    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let explicit = if matches!(kind, GemmKernelKind::Dense | GemmKernelKind::GroupedTgmm) {
        attrs.take_bool("explicit", false)?
    } else {
        false
    };
    let whole = if matches!(kind, GemmKernelKind::GroupedTgmm) {
        attrs.take_bool("whole", false)?
    } else {
        false
    };

    let mut inplace_side: Option<u32> = None;
    let plan = match kind {
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => {
            let accurate = attrs.take_bool("accurate", false)?;
            // The GEMM's element programs (`PlanHooks`), each read through its Builder.
            let mut programs = [None, None, None];
            for (program, name) in programs.iter_mut().zip(["hook", "prologue_a", "prologue_b"]) {
                *program = match attrs.take_str(name)? {
                    Some(text) => match Program::parse(text) {
                        Ok(parsed) => Some(parsed),
                        Err(error) => return Ok(Err(format!("unreadable GEMM {name} program: {error}"))),
                    },
                    None => None,
                };
            }
            let [epilogue, prologue_a, prologue_b] = programs;
            // A grouped GEMM's matrices as a bank's, from its last operand `first` on.
            let first = attrs.take_bool("first", false)?;
            if first && !matches!(kind, GemmKernelKind::GroupedGmm) {
                return Ok(Err("a bank's first matrix is read by rime.grouped_gmm alone".into()));
            }
            // A grouped GEMM's rows where its last operand `scatter` says.
            let scatter = attrs.take_bool("scatter", false)?;
            if scatter && !matches!(kind, GemmKernelKind::GroupedGmm) {
                return Ok(Err("rows are scattered by rime.grouped_gmm alone".into()));
            }
            let routed_prologue_a = if matches!(kind, GemmKernelKind::GroupedGmm) {
                attrs.take_bool("routed_prologue_a", false)?
            } else {
                false
            };
            let scale_mode = match attrs.take_str("scale_mode")? {
                Some(s) => match GemmScaleMode::from_str_name(s) {
                    Ok(sm) => sm,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmScaleMode::None,
            };
            let explicit_input_dtype = match attrs.take_str("input_dtype")? {
                Some("nvfp4") => Some(MmaDType::NvFp4),
                Some("mxfp4") => Some(MmaDType::MxFp4),
                Some(other) => {
                    return Ok(Err(format!("unsupported GEMM input_dtype {other:?}")));
                }
                None => None,
            };
            let dtype = match (req.operands[0].dtype, explicit_input_dtype, scale_mode) {
                (Dtype::U8 | Dtype::F4E2M1Fn, Some(fp4), _) => fp4,
                (Dtype::U8 | Dtype::F4E2M1Fn, None, GemmScaleMode::BlockScaledNvFp4) => {
                    MmaDType::NvFp4
                }
                (Dtype::F4E2M1Fn, None, GemmScaleMode::BlockScaledMxFp8) => MmaDType::MxFp4,
                (Dtype::F4E2M1Fn, None, _) => MmaDType::NvFp4,
                (op_dt, None, _) => match wire_dtype_to_mma_dtype(op_dt) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "unsupported GEMM operand dtype {op_dt:?}"
                        )));
                    }
                },
                (op_dt, Some(fp4), _) => {
                    return Ok(Err(format!(
                        "GEMM input_dtype {fp4:?} requires F4E2M1Fn or U8 packed operand, got {op_dt:?}"
                    )));
                }
            };
            // An operand read through a program lies as its own type, or packed in 32-bit words as its packing
            // says, and is multiplied as its program makes it.
            let mut reads = [None, None];
            let packings = [attrs.take_str("prologue_a_packing")?, attrs.take_str("prologue_b_packing")?];
            // A's rows are the product's own, never packed; a packing names how a read operand lies.
            if packings[0].is_some() {
                return Ok(Err("a GEMM's A is read as its own elements, never packed".into()));
            }
            if packings[1].is_some() && matches!(kind, GemmKernelKind::GroupedTgmm) {
                return Ok(Err("a grouped_tgmm operand is read as its own elements, never packed".into()));
            }
            for (at, ((read, program), packing)) in reads.iter_mut().zip([prologue_a, prologue_b]).zip(packings).enumerate() {
                let Some(program) = program else {
                    if packing.is_some() {
                        return Ok(Err("a GEMM operand's packing without the prologue that reads it".into()));
                    }
                    continue;
                };
                match (stored_as(packing, req.operands[at].dtype), multiplied_as(&program)) {
                    (Some(stored), Some(_)) => *read = Some((stored, program)),
                    _ => {
                        return Ok(Err(format!(
                            "a GEMM operand of {:?} (packed as {packing:?}) read through a program making {:?}",
                            req.operands[at].dtype,
                            program.outputs().first().map(|output| output.dtype),
                        )));
                    }
                }
            }
            let [read_a, read_b] = reads;
            let dtype = read_a.iter().chain(&read_b).find_map(|(_, program)| multiplied_as(program)).unwrap_or(dtype);
            let hooks = PlanHooks { epilogue, a: read_a, b: read_b };
            // The kernel's own results, an epilogue program's further outputs after them.
            let further = hooks.epilogue.as_ref().map_or(0, |program| program.outputs().len().saturating_sub(1));
            let own_results = if results_optional && req.results.is_empty() {
                &[][..]
            } else {
                let Some(own) = req.results.len().checked_sub(further).filter(|own| *own > 0).map(|own| &req.results[..own])
                else {
                    return Ok(Err(format!(
                        "a GEMM epilogue program making {further} further outputs beside {} results",
                        req.results.len()
                    )));
                };
                own
            };
            if matches!(kind, GemmKernelKind::GroupedTgmm)
                && dtype.is_block_scaled_fp4()
                && !matches!(
                    scale_mode,
                    GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
                )
            {
                return Ok(Err(
                    "rime.grouped_tgmm with FP4 inputs requires an explicit block-scaled scale_mode"
                        .into(),
                ));
            }
            let explicit_output_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match GemmOutputDType::from_str_name(s) {
                    Ok(dt) => Some(dt),
                    Err(reason) => return Ok(Err(reason)),
                },
                None => None,
            };
            let epilogue = match attrs.take_str("epilogue")? {
                Some(s) => match GemmEpilogue::from_str_name(s) {
                    Ok(ep) => ep,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmEpilogue::Plain,
            };
            let gather_mode = match attrs.take_str("gather_mode")? {
                Some(s) => match GemmGatherMode::from_str_name(s) {
                    Ok(gm) => gm,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmGatherMode::None,
            };
            let (accumulate, want_inplace) =
                attrs.take_accumulate_and_inplace(req.has_inplace_accumulator)?;
            inplace_side = attrs.take_opt_u32("inplace_side")?;
            if let Some(side) = inplace_side {
                if want_inplace {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "cannot combine inplace accumulator aliasing with inplace_side".into(),
                    });
                }
                let Some(prog) = hooks.epilogue.as_ref() else {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "inplace_side requires an epilogue hook program".into(),
                    });
                };
                if usize::try_from(side).ok().is_none_or(|idx| idx >= prog.sides().len()) {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: format!(
                            "inplace_side={side} out of range for epilogue hook with {} side(s)",
                            prog.sides().len()
                        ),
                    });
                }
            }
            let tiled_scales = attrs.take_bool("tiled_scales", false)?;
            let persistent = attrs.take_bool("persistent", true)?;
            let uses_clc = attrs.take_bool("uses_clc", false)?;
            let deterministic = if matches!(kind, GemmKernelKind::Dense) {
                attrs.take_bool("deterministic", false)?
            } else {
                false
            };
            let requested_tile_m = attrs.take_u32("requested_tile_m", 0)?;
            let requested_tile_n = attrs.take_u32("requested_tile_n", 0)?;
            let requested_tile_k = attrs.take_u32("requested_tile_k", 0)?;
            let requested_stages = attrs.take_u32("requested_stages", 0)?;
            let b_kn = match attrs.take_str("b_layout")? {
                None | Some("nk") => false,
                Some("kn") => {
                    if !matches!(kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm) {
                        return Ok(Err(
                            "b_layout=kn is only supported on rime.gemm and rime.grouped_gmm"
                                .into(),
                        ));
                    }
                    true
                }
                Some(other) => {
                    return Ok(Err(format!(
                        "unsupported GEMM b_layout {other:?} (expected \"nk\" or \"kn\")"
                    )));
                }
            };
            // B in parts side by side (`Stage4GemmPlan::b_parts`), each its own operand after A, alike: the
            // operands past them `past` on.
            let b_parts = match u8::try_from(attrs.take_u32("b_parts", 1)?) {
                Ok(1) => 1,
                Ok(2) if matches!(kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm) => 2,
                _ => return Ok(Err("b_parts is 1, or 2 halves of rime.gemm's or rime.grouped_gmm's gated B".into())),
            };
            let past = usize::from(b_parts) - 1;
            if b_parts == 2
                && req.operands.get(2).is_none_or(|part| {
                    part.dims != req.operands[1].dims || part.dtype != req.operands[1].dtype
                })
            {
                return Ok(Err("B's second part lies as its first, of its shape and type".into()));
            }
            let k_parts = if matches!(kind, GemmKernelKind::GroupedGmm) {
                match u8::try_from(attrs.take_u32("k_parts", 1)?) {
                    Ok(1) => 1u8,
                    Ok(2) => 2u8,
                    _ => return Ok(Err("k_parts on rime.grouped_gmm must be 1 or 2".into())),
                }
            } else {
                1u8
            };
            let k_parted = k_parts == 2;
            if k_parted {
                if b_parts != 1
                    || b_kn
                    || !matches!(gather_mode, GemmGatherMode::None)
                    || !matches!(epilogue, GemmEpilogue::Plain)
                    || !matches!(scale_mode, GemmScaleMode::None)
                    || accumulate
                    || !hooks.is_empty()
                {
                    return Ok(Err(
                        "k_parts=2 requires plain unscaled non-gathered nk rime.grouped_gmm with b_parts=1"
                            .into(),
                    ));
                }
                if req.operands.get(2).is_none_or(|a1| {
                    a1.dims != req.operands[0].dims || a1.dtype != req.operands[0].dtype
                }) || req.operands.get(3).is_none_or(|w1| {
                    w1.dims != req.operands[1].dims || w1.dtype != req.operands[1].dtype
                }) {
                    return Ok(Err(
                        "k_parts=2 requires operands[2]=a1 matching a and operands[3]=w1 matching w"
                            .into(),
                    ));
                }
            }
            let offsets_idx = usize::from(
                rime_ptx::codegen::gemm::grouped_offsets_arg_index(b_parts, k_parted),
            );

            let (m, n, k, groups) = match kind {
                GemmKernelKind::Dense => {
                    if req.operands[0].dims.len() != 2 || req.operands[1].dims.len() != 2 {
                        return Err(XlaError::InvalidContract {
                            composite: req.composite_name.clone(),
                            detail: "rime.gemm requires rank-2 operands A [M, K] and B [N, K] (or [K, N] for b_layout=kn)"
                                .into(),
                        });
                    }
                    let raw_k = if dtype.is_block_scaled_fp4()
                        && req.operands[0].dtype == Dtype::U8
                    {
                        match req.operands[0].dims[1].checked_mul(2) {
                            Some(v) => v,
                            None => {
                                return Ok(Err("rime.gemm logical FP4 K overflows u64".into()));
                            }
                        }
                    } else {
                        req.operands[0].dims[1]
                    };
                    // The product's columns: B's rows, its parts' side by side.
                    let b_n_raw = if b_kn {
                        req.operands[1].dims[1]
                    } else {
                        req.operands[1].dims[0]
                    } * u64::from(b_parts);
                    let (Ok(m), Ok(n), Ok(k)) = (
                        positive_u32_dim(req.operands[0].dims[0], "M"),
                        positive_u32_dim(b_n_raw, "N"),
                        positive_u32_dim(raw_k, "K"),
                    ) else {
                        return Ok(Err("rime.gemm dimensions exceed u32 or are zero".into()));
                    };
                    (m, n, k, 1)
                }
                GemmKernelKind::GroupedGmm => {
                    if req.operands[0].dims.len() != 2
                        || req.operands[1].dims.len() != 3
                        || req.operands.get(offsets_idx).is_none_or(|offsets| offsets.dims.len() != 1)
                    {
                        return Err(XlaError::InvalidContract {
                            composite: req.composite_name.clone(),
                            detail: "rime.grouped_gmm requires A [M_src, K], W [G, N, K] (or [G, K, N] for b_layout=kn), offsets [G+1]"
                                .into(),
                        });
                    }
                    let is_bs_in = matches!(
                        scale_mode,
                        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
                    );
                    let is_w_only = scale_mode.is_weight_only();
                    // The gather table after the offsets and the scales the mode reads: blockwise FP8's rows' and
                    // matrices' (`[K / 128, M_src]`, `[G, K / 128, N]`), block-scaled inputs' `(sfA, sfw0, [sfw1])`,
                    // or weight-only `(sfb0, [sfb1])` (`b_parts == 2` carries the second half's scales immediately
                    // after the first's).
                    let gather_op_idx = past + if is_bs_in {
                        5usize + past
                    } else if matches!(scale_mode, GemmScaleMode::StepScales1x128) {
                        5usize
                    } else if is_w_only {
                        4usize + past
                    } else {
                        3usize
                    };
                    let m_raw = if matches!(gather_mode, GemmGatherMode::GatheredRows) {
                        let Some(gather) = req.operands.get(gather_op_idx) else {
                            return Err(XlaError::InvalidContract {
                                composite: req.composite_name.clone(),
                                detail: format!(
                                    "rime.grouped_gmm gather_mode=gathered_rows requires operand {gather_op_idx} gather_indices"
                                ),
                            });
                        };
                        if gather.dims.len() != 1 {
                            return Err(XlaError::InvalidContract {
                                composite: req.composite_name.clone(),
                                detail: "rime.grouped_gmm gather_indices must be rank 1".into(),
                            });
                        }
                        gather.dims[0]
                    } else {
                        req.operands[0].dims[0]
                    };
                    let part_k = if dtype.is_block_scaled_fp4()
                        && req.operands[0].dtype == Dtype::U8
                    {
                        match req.operands[0].dims[1].checked_mul(2) {
                            Some(v) => v,
                            None => {
                                return Ok(Err(
                                    "rime.grouped_gmm logical FP4 K overflows u64".into(),
                                ));
                            }
                        }
                    } else {
                        req.operands[0].dims[1]
                    };
                    let raw_k = match part_k.checked_mul(u64::from(k_parts)) {
                        Some(v) => v,
                        None => {
                            return Ok(Err("rime.grouped_gmm k_parts K overflows u64".into()));
                        }
                    };
                    let w_n_raw = if b_kn {
                        req.operands[1].dims[2]
                    } else {
                        req.operands[1].dims[1]
                    } * u64::from(b_parts);
                    let offsets_g = req.operands[offsets_idx].dims[0].saturating_sub(1);
                    let shared_gmm = !first && req.operands[1].dims[0] == 1 && offsets_g > 1;
                    let (Ok(m), Ok(g), Ok(n), Ok(k)) = (
                        positive_u32_dim(m_raw, "M"),
                        // A bank's matrices from `first` on, or a single matrix shared across `G > 1`
                        // logical groups (`shared_matrix`): the call's groups are its offsets' (`GroupedCall`).
                        positive_u32_dim(
                            if first || shared_gmm { offsets_g } else { req.operands[1].dims[0] },
                            "G",
                        ),
                        positive_u32_dim(w_n_raw, "N"),
                        positive_u32_dim(raw_k, "K"),
                    ) else {
                        return Ok(Err(
                            "rime.grouped_gmm dimensions exceed u32 or are zero".into(),
                        ));
                    };
                    (m, n, k, g)
                }
                GemmKernelKind::GroupedTgmm => {
                    if req.operands[0].dims.len() != 2
                        || req.operands[1].dims.len() != 2
                        || req.operands[2].dims.len() != 1
                        || req.operands[2].dims[0] < 2
                    {
                        return Err(XlaError::InvalidContract {
                            composite: req.composite_name.clone(),
                            detail: "rime.grouped_tgmm requires rank-2 inputs and offsets [G+1>=2]"
                                .into(),
                        });
                    }
                    let is_bs_in = matches!(
                        scale_mode,
                        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
                    );
                    let g_raw = req.operands[2].dims[0] - 1;
                    let (m_raw, n_raw, k_raw) = if is_bs_in {
                        let raw_m = if dtype.is_block_scaled_fp4()
                            && req.operands[0].dtype == Dtype::U8
                        {
                            match req.operands[0].dims[1].checked_mul(2) {
                                Some(v) => v,
                                None => {
                                    return Ok(Err(
                                        "rime.grouped_tgmm logical FP4 M overflows u64".into(),
                                    ));
                                }
                            }
                        } else {
                            req.operands[0].dims[1]
                        };
                        (raw_m, req.operands[0].dims[0], req.operands[1].dims[0])
                    } else {
                        // The call's rows are its token table's where a table gathers dY's (right after the
                        // offsets: gathered rows read no scales), else dY's own.
                        let rows = if matches!(gather_mode, GemmGatherMode::GatheredRows | GemmGatherMode::GatheredBoth)
                        {
                            match req.operands.get(past + 3) {
                                Some(table) if table.dims.len() == 1 => table.dims[0],
                                _ => {
                                    return Err(XlaError::InvalidContract {
                                        composite: req.composite_name.clone(),
                                        detail: format!(
                                            "rime.grouped_tgmm gather_mode={gather_mode:?} requires operand {} its \
                                             token table, rank 1",
                                            past + 3
                                        ),
                                    });
                                }
                            }
                        } else {
                            req.operands[0].dims[0]
                        };
                        (rows, req.operands[0].dims[1], req.operands[1].dims[1])
                    };
                    let (Ok(m), Ok(n), Ok(k), Ok(g)) = (
                        positive_u32_dim(m_raw, "M"),
                        positive_u32_dim(n_raw, "N"),
                        positive_u32_dim(k_raw, "K"),
                        positive_u32_dim(g_raw, "G"),
                    ) else {
                        return Ok(Err(
                            "rime.grouped_tgmm dimensions exceed u32 or are zero".into(),
                        ));
                    };
                    (m, n, k, g)
                }
                _ => unreachable!(),
            };

            let output_dtype = match explicit_output_dtype {
                Some(dt) => dt,
                None if results_optional && own_results.is_empty() => match req.operands[0].dtype {
                    Dtype::Bf16 => GemmOutputDType::Bf16,
                    Dtype::F16 => GemmOutputDType::F16,
                    _ => GemmOutputDType::F32,
                },
                None => match infer_output_dtype(own_results, n, epilogue) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "cannot infer GEMM output_dtype from result[0]={:?} {:?} (results={}); specify output_dtype explicitly",
                            own_results[0].dtype,
                            own_results[0].dims,
                            own_results.len()
                        )));
                    }
                },
            };
            let has_a_tensor_scale = attrs.take_bool("has_a_tensor_scale", false)?;
            let has_b_tensor_scale = attrs.take_bool("has_b_tensor_scale", false)?;
            let has_b_column_scales = attrs.take_bool("has_b_column_scales", false)?;
            let has_out_tensor_scale_buf = attrs.take_bool("has_out_tensor_scale_buf", false)?;
            let epilogue_scales = GemmEpilogueScales {
                has_a_tensor_scale,
                has_b_tensor_scale,
                has_b_column_scales,
                has_out_tensor_scale_buf,
            };
            let is_bs_in = matches!(
                scale_mode,
                GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
            );
            let scale_op_idx = past + if matches!(kind, GemmKernelKind::Dense) { 2usize } else { 3usize };
            // A product's B step scales one each 128 columns (blockwise FP8's 128×128 weight blocks, read where
            // they lie) where their last axis holds N's 128s, not N; a kernel gradient's lie as its operands.
            let tiled_steps = matches!(scale_mode, GemmScaleMode::StepScales1x128)
                && matches!(kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm)
                && req.operands.get(scale_op_idx + 1).and_then(|scales| scales.dims.last()).is_some_and(
                    |&columns| columns != u64::from(n) && columns == u64::from(n).div_ceil(128),
                );
            let input_tiled_scales = tiled_steps
                || (is_bs_in && req.operands.get(scale_op_idx).is_some_and(|s| s.dims.len() == 4));
            let b_tiled_scales = !input_tiled_scales
                && is_bs_in
                && matches!(kind, GemmKernelKind::GroupedGmm)
                && req.operands.get(scale_op_idx + 1).is_some_and(|s| s.dims.len() == 5);
            let out_tiled_scales = if output_dtype.is_block_quant() {
                tiled_scales
            } else {
                if tiled_scales && !((input_tiled_scales || b_tiled_scales) && is_bs_in) {
                    return Ok(Err(
                        "tiled_scales=true requires either block-quantized output_dtype or tiled input scales"
                            .into(),
                    ));
                }
                false
            };
            let round_pre_act = attrs.take_bool("round_pre_act", false)?;
            let requested_splits = if matches!(
                kind,
                GemmKernelKind::Dense | GemmKernelKind::GroupedTgmm
            ) {
                attrs.take_u32("requested_splits", 0)?
            } else {
                0
            };
            let out_tensor_scale_bits = if matches!(kind, GemmKernelKind::Dense)
                && matches!(output_dtype, GemmOutputDType::NvFp4)
                && !has_out_tensor_scale_buf
            {
                Some(attrs.take_req_f32("out_tensor_scale")?.to_bits())
            } else {
                None
            };
            let shared_matrix = matches!(kind, GemmKernelKind::GroupedGmm)
                && !first
                && req.operands[1].dims[0] == 1
                && groups > 1;
            Stage4GemmPlan {
                selected_cluster: None,
                target_sm,
                req: GemmPlanRequest {
                    kind,
                    dtype,
                    output_dtype,
                    epilogue,
                    scale_mode,
                    gather_mode,
                    m,
                    n,
                    k,
                    groups,
                    accumulate,
                    tiled_scales: out_tiled_scales,
                    persistent,
                    uses_pdl,
                    uses_clc,
                    accurate,
                    requested_tile_m,
                    requested_tile_n,
                    requested_tile_k,
                    requested_stages,
                    requested_splits,
                },
                out_tensor_scale_bits,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
                io_dtype: ReductionIoDType::F32,
                round_pre_act,
                round_logits: false,
                emit_best: false,
                keep_oob_logsumexp: false,
                store_logits: false,
                b_kn,
                b_parts,
                epilogue_scales,
                input_tiled_scales,
                b_tiled_scales,
                hooks,
                first,
                shared_matrix,
                scatter,
                deterministic,
                routed_prologue_a,
                k_parted,
            }
        }
        GemmKernelKind::SplitKGemv => {
            let accurate = attrs.take_bool("accurate", false)?;
            let Some(io_dtype) = wire_dtype_to_io_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported SplitKGemv operand dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let scale_mode = match attrs.take_str("scale_mode")? {
                Some(s) => match GemmScaleMode::from_str_name(s) {
                    Ok(sm) => sm,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmScaleMode::None,
            };
            let w_tensor_scale_bits = if matches!(scale_mode, GemmScaleMode::BlockScaledNvFp4) {
                Some(attrs.take_req_f32("w_tensor_scale")?.to_bits())
            } else {
                None
            };
            let epilogue = match attrs.take_str("epilogue")? {
                Some(s) => match GemmEpilogue::from_str_name(s) {
                    Ok(ep) => ep,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmEpilogue::Plain,
            };
            let explicit_output_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match GemmOutputDType::from_str_name(s) {
                    Ok(dt) => Some(dt),
                    Err(reason) => return Ok(Err(reason)),
                },
                None => None,
            };
            let gather_mode = match parse_gemv_gather_mode(
                &mut attrs,
                req.operands[1].dims.len() == 3,
            )? {
                Ok(gm) => gm,
                Err(reason) => return Ok(Err(reason)),
            };
            let has_routes = matches!(gather_mode, GemmGatherMode::GatheredRows);
            let accumulate = attrs.take_bool("accumulate", req.has_inplace_accumulator)?;
            if req.has_inplace_accumulator && !accumulate {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "has_inplace_accumulator=true requires accumulate=true".into(),
                });
            }
            let round_pre_act = attrs.take_bool("round_pre_act", false)?;
            let req_splits_attr = attrs.take_u32("requested_splits", 0)?;
            let requested_tile_k = attrs.take_u32("requested_tile_k", 0)?;
            // W read through its program (`gemm::Read`), lying as its own type or packed as its packing says, its
            // elements made X's type.
            let packing = attrs.take_str("prologue_b_packing")?;
            let read_b = match attrs.take_str("prologue_b")? {
                None if packing.is_some() => {
                    return Ok(Err("a GEMV's W packing without the prologue that reads it".into()));
                }
                None => None,
                Some(text) => {
                    let program = match Program::parse(text) {
                        Ok(parsed) => parsed,
                        Err(error) => return Ok(Err(format!("unreadable GEMV prologue_b program: {error}"))),
                    };
                    match (stored_as(packing, req.operands[1].dtype), multiplied_as(&program)) {
                        (Some(stored), Some(dtype)) if dtype == io_dtype.to_mma_dtype() => Some((stored, program)),
                        _ => {
                            return Ok(Err(format!(
                                "a GEMV's W of {:?} (packed as {packing:?}) read through a program making {:?} for X \
                                 of {io_dtype:?}",
                                req.operands[1].dtype,
                                program.outputs().first().map(|output| output.dtype),
                            )));
                        }
                    }
                }
            };

            let (m, n, k, groups) = if has_routes {
                if req.operands.len() < 3
                    || req.operands[0].dims.len() != 2
                    || req.operands[1].dims.len() != 3
                    || req.operands[2].dims.len() != 1
                {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "routed rime.splitk_gemv requires X[M_src, K], W[G, N, K], routes[M_out]"
                            .into(),
                    });
                }
                let (Ok(m), Ok(g), Ok(n), Ok(k)) = (
                    positive_u32_dim(req.operands[2].dims[0], "M_out"),
                    positive_u32_dim(req.operands[1].dims[0], "G"),
                    positive_u32_dim(req.operands[1].dims[1], "N"),
                    positive_u32_dim(req.operands[0].dims[1], "K"),
                ) else {
                    return Ok(Err("rime.splitk_gemv dimensions exceed u32 or are zero".into()));
                };
                (m, n, k, g)
            } else {
                if req.operands[0].dims.len() != 2 || req.operands[1].dims.len() != 2 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "dense rime.splitk_gemv requires X[M, K] and W[N, K]".into(),
                    });
                }
                let (Ok(m), Ok(n), Ok(k)) = (
                    positive_u32_dim(req.operands[0].dims[0], "M"),
                    positive_u32_dim(req.operands[1].dims[0], "N"),
                    positive_u32_dim(req.operands[0].dims[1], "K"),
                ) else {
                    return Ok(Err("rime.splitk_gemv dimensions exceed u32 or are zero".into()));
                };
                (m, n, k, 1)
            };

            let (res_rank, inferred_splits) = if results_optional && req.results.is_empty() {
                let splits = req_splits_attr.max(1);
                let paired = epilogue.is_gated_packed();
                let rank = if splits == 1 { 2 } else if paired { 4 } else { 3 };
                (rank, splits)
            } else {
                let res_rank = req.results[0].dims.len();
                let paired = epilogue.is_gated_packed();
                let inferred_splits = match res_rank {
                    2 => 1,
                    3 if !paired => match positive_u32_dim(req.results[0].dims[1], "splits") {
                        Ok(s) if s >= 2 => s,
                        Ok(_) => {
                            return Ok(Err(
                                "rime.splitk_gemv rank-3 partials require splits >= 2 (use rank-2 for splits=1)"
                                    .into(),
                            ));
                        }
                        Err(reason) => return Ok(Err(reason)),
                    },
                    4 if paired => match positive_u32_dim(req.results[0].dims[1], "splits") {
                        Ok(s) if s >= 2 => s,
                        Ok(_) => {
                            return Ok(Err(
                                "rime.splitk_gemv rank-4 partials require splits >= 2 (use rank-2 for splits=1)"
                                    .into(),
                            ));
                        }
                        Err(reason) => return Ok(Err(reason)),
                    },
                    _ => {
                        return Ok(Err(format!(
                            "rime.splitk_gemv result rank {res_rank} incompatible with epilogue {epilogue:?}"
                        )));
                    }
                };
                (res_rank, inferred_splits)
            };
            if req_splits_attr > 0 && req_splits_attr != inferred_splits {
                return Ok(Err(format!(
                    "rime.splitk_gemv requested_splits={req_splits_attr} != result-implied splits ({inferred_splits})"
                )));
            }
            let requested_splits = inferred_splits;
            let output_dtype = match explicit_output_dtype {
                Some(dt) => dt,
                None if res_rank == 2 && !(results_optional && req.results.is_empty()) => {
                    match infer_output_dtype(&req.results, n, epilogue) {
                        Some(dt) => dt,
                        None => {
                            return Ok(Err(format!(
                                "cannot infer SplitKGemv output_dtype from result[0]={:?}",
                                req.results[0].dtype
                            )));
                        }
                    }
                }
                None => io_dtype_to_output_dtype(io_dtype),
            };
            Stage4GemmPlan {
                selected_cluster: None,
                out_tensor_scale_bits: w_tensor_scale_bits,
                io_dtype,
                round_pre_act,
                hooks: PlanHooks { epilogue: None, a: None, b: read_b },
                ..Stage4GemmPlan::plain_defaults(
                    target_sm,
                    GemmPlanRequest {
                        kind,
                        dtype: io_dtype.to_mma_dtype(),
                        output_dtype,
                        epilogue,
                        scale_mode,
                        gather_mode,
                        m,
                        n,
                        k,
                        groups,
                        accumulate,
                        tiled_scales: false,
                        persistent: false,
                        uses_pdl,
                        uses_clc: false,
                        accurate,
                        requested_tile_m: 0,
                        requested_tile_n: 0,
                        requested_tile_k,
                        requested_stages: 0,
                        requested_splits,
                    },
                    req.target.smem_per_block_optin,
                    req.target.sm_count,
                )
            }
        }
        GemmKernelKind::SplitKGemvMerge => {
            let accurate = attrs.take_bool("accurate", false)?;
            let epilogue = match attrs.take_str("epilogue")? {
                Some(s) => match GemmEpilogue::from_str_name(s) {
                    Ok(ep) => ep,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmEpilogue::Plain,
            };
            let paired = epilogue.is_gated_packed();
            let expected_rank = if paired { 4 } else { 3 };
            if req.operands[0].dtype != Dtype::F32 || req.operands[0].dims.len() != expected_rank {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "rime.splitk_gemv_merge requires rank-{expected_rank} F32 partials operand 0"
                    ),
                });
            }
            let (Ok(m), Ok(inferred_splits), Ok(out_n)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(req.operands[0].dims[1], "splits"),
                positive_u32_dim(req.operands[0].dims[if paired { 3 } else { 2 }], "out_n"),
            ) else {
                return Ok(Err("rime.splitk_gemv_merge dimensions exceed u32 or are zero".into()));
            };
            let Some(n) = (if paired { out_n.checked_mul(2) } else { Some(out_n) }) else {
                return Ok(Err("rime.splitk_gemv_merge logical N overflows u32".into()));
            };
            let req_splits_attr = attrs.take_u32("requested_splits", 0)?;
            if req_splits_attr > 0 && req_splits_attr != inferred_splits {
                return Ok(Err(format!(
                    "rime.splitk_gemv_merge requested_splits={req_splits_attr} != partials dim 1 ({inferred_splits})"
                )));
            }
            let explicit_output_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match GemmOutputDType::from_str_name(s) {
                    Ok(dt) => Some(dt),
                    Err(reason) => return Ok(Err(reason)),
                },
                None => None,
            };
            let output_dtype = match explicit_output_dtype {
                Some(dt) => dt,
                None if results_optional && req.results.is_empty() => GemmOutputDType::Bf16,
                None => match infer_output_dtype(&req.results, n, epilogue) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "cannot infer SplitKGemvMerge output_dtype from result[0]={:?}",
                            req.results[0].dtype
                        )));
                    }
                },
            };
            let io_dtype = match attrs.take_str("io_dtype")? {
                Some(s) => match parse_io_dtype_str(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => req
                    .results
                    .first()
                    .and_then(|r| wire_dtype_to_io_dtype(r.dtype))
                    .unwrap_or(ReductionIoDType::Bf16),
            };
            let gather_mode = match parse_gemv_gather_mode(&mut attrs, false)? {
                Ok(gm) => gm,
                Err(reason) => return Ok(Err(reason)),
            };
            let routed = matches!(gather_mode, GemmGatherMode::GatheredRows);
            let explicit_groups = attrs.take_u32("groups", 0)?;
            let groups = if routed {
                if epilogue.has_bias()
                    && req.operands.get(2).is_some_and(|b| b.dims.len() == 2)
                {
                    let bias_g = match positive_u32_dim(req.operands[2].dims[0], "G") {
                        Ok(g) => g,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    if explicit_groups > 0 && explicit_groups != bias_g {
                        return Ok(Err(format!(
                            "rime.splitk_gemv_merge groups={explicit_groups} != routed bias dim 0 ({bias_g})"
                        )));
                    }
                    bias_g
                } else if explicit_groups > 0 {
                    explicit_groups
                } else {
                    1
                }
            } else {
                if explicit_groups > 1 {
                    return Ok(Err(format!(
                        "non-routed rime.splitk_gemv_merge requires groups == 1, got {explicit_groups}"
                    )));
                }
                1
            };
            let accumulate = attrs.take_bool("accumulate", req.has_inplace_accumulator)?;
            if req.has_inplace_accumulator && !accumulate {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "has_inplace_accumulator=true requires accumulate=true".into(),
                });
            }
            let round_pre_act = attrs.take_bool("round_pre_act", false)?;
            Stage4GemmPlan {
                selected_cluster: None,
                io_dtype,
                round_pre_act,
                ..Stage4GemmPlan::plain_defaults(
                    target_sm,
                    GemmPlanRequest {
                        kind,
                        dtype: io_dtype.to_mma_dtype(),
                        output_dtype,
                        epilogue,
                        scale_mode: GemmScaleMode::None,
                        gather_mode,
                        m,
                        n,
                        k: 128,
                        groups,
                        accumulate,
                        tiled_scales: false,
                        persistent: false,
                        uses_pdl,
                        uses_clc: false,
                        accurate,
                        requested_tile_m: 0,
                        requested_tile_n: 0,
                        requested_tile_k: 0,
                        requested_stages: 0,
                        requested_splits: inferred_splits,
                    },
                    req.target.smem_per_block_optin,
                    req.target.sm_count,
                )
            }
        }
        GemmKernelKind::LinearCe => {
            if req.operands[0].dims.len() != 2
                || req.operands[1].dims.len() != 2
                || req.operands[2].dims.len() != 1
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.linear_ce requires X[M, K], W[V, K], targets[M]".into(),
                });
            }
            let Some(dtype) = wire_dtype_to_mma_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported LinearCe operand dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let has_bias = attrs.take_bool("has_bias", req.operands.len() == 4)?;
            let round_logits = attrs.take_bool("round_logits", false)?;
            let store_logits = attrs.take_bool("store_logits", false)?;
            let emit_best = attrs.take_bool(
                "emit_best",
                if results_optional && req.results.is_empty() {
                    req.operands.len() >= 6
                } else {
                    req.results.len() == 5 + usize::from(store_logits)
                },
            )?;
            let accurate = attrs.take_bool("accurate", false)?;
            let requested_tile_m = attrs.take_u32("requested_tile_m", 0)?;
            let requested_tile_n = attrs.take_u32("requested_tile_n", 0)?;
            let requested_tile_k = attrs.take_u32("requested_tile_k", 0)?;
            let requested_stages = attrs.take_u32("requested_stages", 0)?;
            let (Ok(m), Ok(v), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(req.operands[1].dims[0], "V"),
                positive_u32_dim(req.operands[0].dims[1], "K"),
            ) else {
                return Ok(Err("rime.linear_ce dimensions exceed u32 or are zero".into()));
            };
            Stage4GemmPlan {
                selected_cluster: None,
                round_logits,
                emit_best,
                store_logits,
                ..Stage4GemmPlan::plain_defaults(
                    target_sm,
                    GemmPlanRequest {
                        kind,
                        dtype,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: if has_bias {
                            GemmEpilogue::Bias
                        } else {
                            GemmEpilogue::Plain
                        },
                        scale_mode: GemmScaleMode::None,
                        gather_mode: GemmGatherMode::None,
                        m,
                        n: v,
                        k,
                        groups: 1,
                        accumulate: false,
                        tiled_scales: false,
                        persistent: false,
                        uses_pdl,
                        uses_clc: false,
                        accurate,
                        requested_tile_m,
                        requested_tile_n,
                        requested_tile_k,
                        requested_stages,
                        requested_splits: 0,
                    },
                    req.target.smem_per_block_optin,
                    req.target.sm_count,
                )
            }
        }
        GemmKernelKind::LinearCeMerge => {
            if req.operands[0].dims.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.linear_ce_merge requires rank-2 tile summaries [col_tiles, M]"
                        .into(),
                });
            }
            let vocab_size = attrs.take_req_u32("vocab_size")?;
            if vocab_size == 0 {
                return Ok(Err("rime.linear_ce_merge vocab_size must be positive".into()));
            }
            let emit_best = attrs.take_bool(
                "emit_best",
                if results_optional && req.results.is_empty() {
                    req.operands.len() >= 6
                } else {
                    req.results.len() == 5
                },
            )?;
            let keep_oob_logsumexp = attrs.take_bool("keep_oob_logsumexp", false)?;
            let accurate = attrs.take_bool("accurate", false)?;
            let Ok(m) = positive_u32_dim(req.operands[0].dims[1], "M") else {
                return Ok(Err("rime.linear_ce_merge M exceeds u32 or is zero".into()));
            };
            Stage4GemmPlan {
                selected_cluster: None,
                emit_best,
                keep_oob_logsumexp,
                ..Stage4GemmPlan::plain_defaults(
                    target_sm,
                    GemmPlanRequest {
                        kind,
                        dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::None,
                        gather_mode: GemmGatherMode::None,
                        m,
                        n: vocab_size,
                        k: 128,
                        groups: 1,
                        accumulate: false,
                        tiled_scales: false,
                        persistent: false,
                        uses_pdl,
                        uses_clc: false,
                        accurate,
                        requested_tile_m: 0,
                        requested_tile_n: 0,
                        requested_tile_k: 0,
                        requested_stages: 0,
                        requested_splits: 0,
                    },
                    req.target.smem_per_block_optin,
                    req.target.sm_count,
                )
            }
        }
    };

    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    if let Err(reason) = plan.validate_kind_fields() {
        return Ok(Err(reason));
    }
    Ok(Ok(BuiltGemmPlan { plan, explicit, whole, inplace_side }))
}

/// The kernel a plan asks for, a dense or grouped GEMM's with its element programs (`PlanHooks`) and, a grouped
/// one's, its bank and scatter (`GroupedCall`).
enum Stage4GemmKernelSpec<'a> {
    Dense(Stage4GemmSpec, Hooks<'a>),
    GroupedGmm(GroupedGemmSpec, GroupedCall<'a>),
    GroupedTgmm(GroupedGemmSpec, Hooks<'a>),
    SplitKGemv(SplitKGemvSpec, Hooks<'a>),
    SplitKGemvMerge(SplitKGemvSpec),
    LinearCe(LinearCeSpec),
    LinearCeMerge(LinearCeSpec),
}

/// Plans one Stage 4 GEMM (`rime.gemm`, `rime.grouped_gmm`, `rime.grouped_tgmm`) composite inside
/// XLA:GPU's HLO pass without emitting PTX or running `audit_protocol`.
pub fn plan_stage4_gemm_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_stage4_gemm_composite_detailed(req, false, true)?.outcome)
}

pub(crate) fn plan_stage4_gemm_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
    defer_to_xla_reference: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let BuiltGemmPlan { plan, explicit, whole, inplace_side } =
        match build_gemm_plan(req, target_sm, results_optional)? {
            Ok(p) => p,
            Err(reason) => return Ok(PlanResult::declined(reason)),
        };
    let planned = cost::with_product_call(plan.grouped_options(), plan.round_pre_act, || {
        let mut admitted = plan_gemm_launches(req, target_sm, plan, inplace_side, results_optional)?;
        // Keep the same live price for the library comparison, cache hits
        // and callers inspecting the result after the planning scope ends.
        if PlanningContext::cache_id() != 0 {
            admitted.timing = admitted.gemm_timing()?;
        }
        Ok::<_, XlaError>(admitted)
    })?;
    if defer_to_xla_reference && !explicit
        && let Some((plan, _)) = planned.gemm_price.as_deref()
        && let Some(surface) = plan.product_surface(whole)
    {
        let hooks = plan.hooks.clone();
        return surface.decide(req, planned, &hooks, true, 0);
    }
    Ok(planned)
}

/// The one launch of `plan` on `target_sm`, or its split pair, admitted against `req`'s own ABI and aliases.
fn plan_gemm_launches(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    plan: Stage4GemmPlan,
    inplace_side: Option<u32>,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let rejected = |reason: String| Ok(PlanResult::declined(format!("Stage 4 {} kernel rejected: {reason}", plan.composite_name())));
    let pair = match plan.plan_pair() {
        Ok(pair) => pair,
        Err(EmitError::Plan(reason)) => return rejected(reason),
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    };
    if let Some(pair) = pair {
        let output_aliases = match aliases_of(
            req,
            &plan,
            inplace_side,
            &pair.finish.formal_abi,
            Some(&pair.finish_operands),
            plan.composite_name(),
        ) {
            Ok(aliases) => aliases,
            Err(declined) => return Ok(PlanResult::declined(declined)),
        };
        let (scratch, launches) = pair_launches(&pair, pair.finish.formal_abi.ret_specs.len(), &plan);
        let plans: Vec<Stage4LaunchPlan<'_>> = [&pair.sums, &pair.finish]
            .into_iter()
            .zip(&launches)
            .map(|(kernel, launch)| Stage4LaunchPlan {
                formal_abi: &kernel.formal_abi,
                ptx_version: kernel.isa_plan.ptx_version,
                operand_indices: &launch.operands,
                result_indices: &launch.results,
                scratch_bindings: &[(0, 0)],
                free_scalars: launch.scale.as_slice(),
                zeroed_scratch_regions: &launch.zeroed,
            })
            .collect();
        let finalized = finalize_stage4_plan_launches(
            req,
            target_sm,
            output_aliases,
            scratch,
            &plans,
            plan.encode_admitted(&pair.sums, pair.pair_mode())?,
            b"rime.xla.plan.stage4_gemm.v1",
            plan.composite_name(),
            results_optional,
        )?;
        return Ok(finalized.with_product(&pair.sums, plan, pair.pair_mode()));
    }
    let planned = match plan.plan_kernel() {
        Ok(p) => p,
        Err(EmitError::Plan(reason)) => return rejected(reason),
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    };
    let output_aliases = match aliases_of(
        req,
        &plan,
        inplace_side,
        &planned.formal_abi,
        None,
        plan.composite_name(),
    ) {
        Ok(aliases) => aliases,
        Err(declined) => return Ok(PlanResult::declined(declined)),
    };
    let backend_config = plan.encode_admitted(&planned, cost::PairMode::Whole)?;
    let finalized = finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        output_aliases,
        plan.out_tensor_scale_bits.as_slice(),
        backend_config,
        b"rime.xla.plan.stage4_gemm.v1",
        plan.composite_name(),
        results_optional,
    )?;
    Ok(finalized.with_product(&planned, plan, rime_ptx::codegen::cost::PairMode::Whole))
}

impl PlanResult {
    fn with_product(
        mut self,
        kernel: &PlannedGemmKernel,
        plan: Stage4GemmPlan,
        mode: rime_ptx::codegen::cost::PairMode,
    ) -> Self {
        self = self.with_launch(kernel.launch_plan);
        if matches!(self.outcome, PlanOutcome::Accepted(_)) {
            self.gemm_price = Some(Box::new((plan, mode)));
        }
        self
    }

    /// Quote the admitted tile with its actual operand programs on demand, preserving its analytic
    /// launch time and structural schedule key for single-anchor delta comparisons.
    pub fn gemm_timing(&self) -> Result<Option<rime_ptx::codegen::cost::LaunchTiming>, XlaError> {
        let (Some(launch), Some(price)) = (&self.gemm_launch, &self.gemm_price) else {
            return Ok(None);
        };
        if let Some(timing) = self.timing {
            return Ok(Some(timing));
        }
        let (plan, mode) = &**price;
        let (_, facts) = plan.to_spec_and_facts().map_err(|e| emission_failure(plan.composite_name(), e))?;
        rime_ptx::codegen::cost::gemm_product_timing_for_layout(
            rime_ptx::codegen::cost::GemmQuotedLaunch {
                req: &plan.req,
                plan: launch,
                b_kn: plan.b_kn,
                hooks: plan.hooks.hooks(),
                mode: *mode,
            },
            &facts,
            plan.epilogue_scales,
            (plan.input_tiled_scales, plan.input_tiled_scales || plan.b_tiled_scales),
            plan.b_parts,
        )
        .map_err(|e| XlaError::Wire(format!("GEMM launch price: {e:?}")))
    }

    /// Quote the admitted tile with its actual operand programs on demand.
    /// No PTX emission, wire re-decode, or second search of the tile space is needed.
    pub fn gemm_seconds(&self) -> Result<Option<f64>, XlaError> {
        Ok(self.gemm_timing()?.map(rime_ptx::codegen::cost::LaunchTiming::calibrated_seconds))
    }
}

/// The aliases of a product's results to its operands that `abi` states, the ABI of the launch writing its results,
/// whose arguments are the product's first operands: each it requires, the accumulator's where the call updates
/// it in place, or the requested element-indexed epilogue hook side (`inplace_side`).
fn aliases_of(
    req: &RegionPlanRequest,
    plan: &Stage4GemmPlan,
    inplace_side: Option<u32>,
    abi: &FormalKernelAbi,
    operand_map: Option<&[u32]>,
    name: &str,
) -> Result<Vec<OutputAlias>, String> {
    let alias = |rule: &AliasRule| OutputAlias {
        result_index: u32::from(rule.ret_index),
        operand_index: operand_map
            .and_then(|map| map.get(usize::from(rule.arg_index)).copied())
            .unwrap_or_else(|| u32::from(rule.arg_index)),
    };
    let mut aliases: Vec<OutputAlias> = abi.allowed_aliases.iter().filter(|rule| rule.required).map(alias).collect();
    let want_acc_alias = req.has_inplace_accumulator
        || matches!(
            req.attrs.iter().find(|(k, _)| k == "inplace").map(|(_, v)| v),
            Some(crate::wire::AttrValue::Bool(true))
        );
    let conflicts_with_tma = |rule: &AliasRule| {
        (abi.param_roles.contains(&FormalParamRole::TmaOutput(rule.ret_index))
            && abi.param_roles.contains(&FormalParamRole::DeviceArg(rule.arg_index)))
            || (abi.param_roles.contains(&FormalParamRole::TmaInput(rule.arg_index))
                && abi.param_roles.contains(&FormalParamRole::DeviceRet(rule.ret_index)))
    };
    if want_acc_alias && !aliases.iter().any(|a| a.result_index == 0) {
        let Some(rule) = abi
            .allowed_aliases
            .iter()
            .find(|rule| rule.ret_index == 0 && !conflicts_with_tma(rule))
        else {
            return Err(format!("in-place accumulator aliasing unsupported for {name} with current launch plan"));
        };
        aliases.push(alias(rule));
    }
    if let Some(side) = inplace_side {
        if aliases.iter().any(|a| a.result_index == 0) {
            return Err(format!(
                "in-place epilogue side {side} conflicts with required output 0 alias for {name}"
            ));
        }
        let ep_sides = plan.hooks.epilogue.as_ref().map_or(0, |p| p.sides().len());
        let trailing = if operand_map.is_some() {
            0
        } else {
            plan.hooks.a.as_ref().map_or(0, |(_, p)| p.sides().len())
                + plan.hooks.b.as_ref().map_or(0, |(_, p)| p.sides().len())
                + usize::from(plan.first)
                + usize::from(plan.scatter)
        };
        let Some(target_arg) = abi
            .arg_specs
            .len()
            .checked_sub(ep_sides + trailing)
            .and_then(|base| base.checked_add(side as usize))
            .and_then(|idx| u16::try_from(idx).ok())
        else {
            return Err(format!("in-place epilogue side {side} out of range for {name}"));
        };
        let Some(rule) = abi
            .allowed_aliases
            .iter()
            .find(|rule| rule.ret_index == 0 && rule.arg_index == target_arg && !conflicts_with_tma(rule))
        else {
            return Err(format!(
                "in-place epilogue side {side} aliasing unsupported for {name} with current launch plan"
            ));
        };
        aliases.push(alias(rule));
    }
    Ok(aliases)
}

/// One launch of a split pair (`SplitPair`): its operands and results among the product's, the scratch it zeroes
/// first, and whether it waits on the launch before it (PDL).
struct PairLaunch {
    operands: Vec<u32>,
    results: Vec<u32>,
    zeroed: Vec<ScratchZeroRegion>,
    scale: Option<KernelParamBinding>,
    pdl: bool,
}

/// A split pair's scratch buffer, its FP32 sums, and its launches in order: the sums, into the buffer zeroed first and
/// waiting as the product's own kernel would (`uses_pdl`), then their finish, after the sums whole, writing every one
/// of the `results`.
fn pair_launches<K>(pair: &SplitPair<K>, results: usize, plan: &Stage4GemmPlan) -> (Vec<ScratchBufferSpec>, [PairLaunch; 2]) {
    let sums = ScratchBufferSpec { size_bytes: pair.scratch_bytes, align_bytes: 16 };
    let zeroed = if pair.zero_scratch {
        vec![ScratchZeroRegion { scratch_index: 0, offset_bytes: 0, size_bytes: pair.scratch_bytes }]
    } else {
        Vec::new()
    };
    let launches = [
        PairLaunch {
            operands: pair.sums_operands.clone(), results: Vec::new(), zeroed,
            scale: None, pdl: plan.req.uses_pdl,
        },
        PairLaunch {
            operands: pair.finish_operands.clone(),
            results: (0..results as u32).collect(),
            zeroed: Vec::new(),
            scale: plan.out_tensor_scale_bits.map(KernelParamBinding::ScalarF32Bits),
            pdl: false,
        },
    ];
    (vec![sums], launches)
}

/// What the kernel of a dense product does, as its launch plan has it ([`Stage4GemmPlan::dense_work`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmWork {
    /// Blocks of work of their own: its output's tiles times the splits of its depth. A persistent launch has more
    /// blocks than that, which then wait.
    pub blocks: u64,
    /// The processors of the device it is planned for.
    pub processors: u32,
    /// The bytes that loops folding each of its results read, each operand's element once for each result of its row
    /// or column: `2·m·n·k` elements.
    pub rereads: u64,
    pub target_sm: TargetSm,
}

impl Stage4GemmPlan {
    /// Work of an already selected dense launch. PJRT has its tile at
    /// admission and need not compare candidate products a second time.
    pub fn dense_work(&self, launch: rime_ptx::codegen::gemm::GemmLaunchPlan) -> GemmWork {
        let req = self.req;
        let rows = u64::from(req.m.div_ceil(launch.tile_m));
        let cols = u64::from(req.n.div_ceil(launch.tile_n));
        let products = u128::from(req.m) * u128::from(req.n) * u128::from(req.k);
        GemmWork {
            blocks: rows * cols * u64::from(launch.splits),
            processors: self.sm_count,
            rereads: u64::try_from(products * u128::from(req.dtype.element_bits()) / 4).unwrap_or(u64::MAX),
            target_sm: self.target_sm,
        }
    }
}

/// Compiles a planned Stage 4 GEMM / MoE grouped-GEMM `"__rime$kernel"` custom call after XLA
/// `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_gemm_kernel(
    req: &CompileKernelRequest,
) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4GemmPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    if let Some(pair) = plan.emit_pair().map_err(|err| emission_failure(plan.composite_name(), err))? {
        let (scratch, launches) = pair_launches(&pair, pair.finish.formal_abi.ret_specs.len(), &plan);
        let inputs = [pair.sums, pair.finish]
            .into_iter()
            .zip(launches)
            .map(|(emitted, launch)| Stage4LaunchInput {
                emitted,
                operand_indices: launch.operands,
                result_indices: launch.results,
                scratch_bindings: vec![(0, 0)],
                free_scalars: launch.scale.into_iter().collect(),
                zeroed_scratch_regions: launch.zeroed,
                use_pdl: launch.pdl,
            })
            .collect();
        return finalize_stage4_compile_launches(req, target_sm, scratch, inputs, plan.composite_name());
    }
    let emitted = plan
        .emit_kernel()
        .map_err(|err| emission_failure(plan.composite_name(), err))?;
    finalize_stage4_compile(
        req,
        target_sm,
        emitted,
        plan.out_tensor_scale_bits.as_slice(),
        plan.req.uses_pdl,
        plan.composite_name(),
    )
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test`;
// skip under Miri so `rime-xla` Miri UB checks focus on the `c_api`/`wire` boundary within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use rime_ptx::codegen::hooks::Dtype as HookDtype;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::row_major_layout;
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, KernelArgBinding,
        RegionPlanResponse, TensorDesc,
    };

    fn target(
        sm_major: u16,
        sm_minor: u16,
        accel: bool,
        smem: u32,
        sm_count: u32,
        ptx_min: u16,
    ) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: if accel {
                ArchSuffix::Accelerated
            } else {
                ArchSuffix::Base
            },
            sm_count,
            clock_mhz: 1980,
            smem_per_block_optin: smem,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: ptx_min,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64], with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if with_layout {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    fn plan_and_compile(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
    ) -> (RegionPlanResponse, crate::wire::KernelLaunchSpec) {
        let (plan, mut launches) =
            plan_and_compile_launches(composite, tgt, operands, results, attrs, has_inplace_accumulator);
        assert_eq!(launches.len(), 1);
        (plan, launches.remove(0))
    }

    fn plan_and_compile_standalone(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
    ) -> (RegionPlanResponse, crate::wire::KernelLaunchSpec) {
        let (plan, compiled) = plan_and_compile_emitted_mode(
            composite, tgt, operands, results, attrs, has_inplace_accumulator, true,
        );
        let mut launches = compiled.response.launches;
        assert_eq!(launches.len(), 1);
        (plan, launches.remove(0))
    }

    fn plan_and_compile_emitted(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
    ) -> (RegionPlanResponse, crate::compile::CompiledKernel) {
        plan_and_compile_emitted_mode(
            composite, tgt, operands, results, attrs, has_inplace_accumulator, false,
        )
    }

    fn plan_and_compile_emitted_mode(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
        standalone: bool,
    ) -> (RegionPlanResponse, crate::compile::CompiledKernel) {
        let plan_req = RegionPlanRequest {
            composite_name: composite.into(),
            composite_version: 1,
            target: tgt,
            operands: operands.clone(),
            results: results.clone(),
            attrs,
            has_inplace_accumulator,
        };
        let outcome = if standalone {
            crate::plan::plan_region_standalone(&plan_req).expect("plan_region_standalone")
        } else {
            plan_region(&plan_req).expect("plan_region")
        };
        let plan = match outcome {
            PlanOutcome::Accepted(plan) => plan,
            declined => panic!("{composite} must be accepted on {tgt:?}: {declined:?}"),
        };
        let comp_operands = operands
            .into_iter()
            .zip(plan.operand_layouts.iter())
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let comp_results = results
            .into_iter()
            .zip(plan.result_layouts.iter())
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let compiled = crate::compile::compile_kernel_with_abi(&CompileKernelRequest {
            target: tgt,
            backend_config: plan.backend_config.clone(),
            operands: comp_operands,
            results: comp_results,
            output_aliases: plan.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("compile_kernel_with_abi");
        assert_eq!(compiled.response.scratch_buffers, plan.scratch_buffers);
        (plan, compiled)
    }

    fn plan_and_compile_launches_standalone(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
    ) -> (RegionPlanResponse, Vec<crate::wire::KernelLaunchSpec>) {
        let (plan, compiled) = plan_and_compile_emitted_mode(
            composite, tgt, operands, results, attrs, has_inplace_accumulator, true,
        );
        (plan, compiled.response.launches)
    }

    fn plan_and_compile_launches(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
    ) -> (RegionPlanResponse, Vec<crate::wire::KernelLaunchSpec>) {
        let (plan, compiled) = plan_and_compile_emitted(
            composite,
            tgt,
            operands,
            results,
            attrs,
            has_inplace_accumulator,
        );
        (plan, compiled.response.launches)
    }

    /// A router's product, of 32 tokens' f32 rows into 16 experts with its weight `[K, N]`, is a few blocks' work on an
    /// H100, of which a persistent launch hands its other blocks none; loops folding its results read 4 MiB. A product of
    /// many rows and columns is many blocks'.
    #[test]
    fn a_routers_product_plans_one_blocks_work() {
        let h100 = target(9, 0, true, 232_448, 132, 6);
        let blocks = |rows: u64, columns: u64| {
            let request = RegionPlanRequest {
                composite_name: COMPOSITE_STAGE4_GEMM.into(),
                composite_version: 1,
                target: h100,
                operands: vec![tensor(Dtype::F32, &[rows, 1024], false), tensor(Dtype::F32, &[1024, columns], false)],
                results: vec![tensor(Dtype::F32, &[rows, columns], false)],
                attrs: vec![("b_layout".into(), AttrValue::Str("kn".into()))],
                has_inplace_accumulator: false,
            };
            let detailed = crate::plan::plan_region_with_output_dims(&request).expect("plan_region");
            let PlanOutcome::Accepted(plan) = detailed.outcome else {
                panic!("a router's product is planned")
            };
            let decoded = Stage4GemmPlan::decode(&plan.backend_config).expect("decoded plan");
            decoded.dense_work(detailed.gemm_launch.expect("launch plan"))
        };
        let router = blocks(32, 16);
        assert!(router.blocks < 132 && router.rereads == 2 * 32 * 16 * 1024 * 4, "{router:?}");
        assert!(blocks(4096, 4096).blocks > 132);
    }

    /// A kernel gradient's plan states the parts its launch splits its sums' rows into as the launch it compiles to
    /// splits them, on the device's own multiprocessors: an H100 SXM's 132 and a PCIe one's 114.
    #[test]
    fn a_kernel_gradients_plan_states_the_splits_its_launch_runs() {
        use crate::plan::plan_region_with_output_dims;

        for sm_count in [132u32, 114] {
            let h100 = target(9, 0, true, 232_448, sm_count, 6);
            let operands = vec![
                tensor(Dtype::Bf16, &[16_384, 128], false),
                tensor(Dtype::Bf16, &[16_384, 128], false),
                tensor(Dtype::S32, &[5], false),
            ];
            let results = vec![tensor(Dtype::F32, &[4, 128, 128], false)];
            let request = RegionPlanRequest {
                composite_name: COMPOSITE_GROUPED_TGMM.into(),
                composite_version: 1,
                target: h100,
                operands: operands.clone(),
                results: results.clone(),
                attrs: Vec::new(),
                has_inplace_accumulator: false,
            };
            let splits = plan_region_with_output_dims(&request).expect("plan_region").splits;
            let (plan_resp, compiled) =
                plan_and_compile_emitted(COMPOSITE_GROUPED_TGMM, h100, operands, results, Vec::new(), false);
            let dec = Stage4GemmPlan::decode(&plan_resp.backend_config).unwrap();
            let planned = dec.plan_kernel().unwrap().launch_plan.unwrap();
            assert_eq!(dec.sm_count, sm_count, "{sm_count} SMs");
            assert_eq!(splits, Some(planned.splits), "{sm_count} SMs");
            assert_eq!(compiled.response.launches[0].grid_dims[0], planned.active_ctas, "{sm_count} SMs");
            assert_eq!(
                compiled.response.launches[0].zeroed_output_indices.is_empty(),
                planned.splits == 1,
                "{sm_count} SMs"
            );
        }
    }

    #[test]
    fn blackwell_hooked_grouped_gates_mma_throughput_by_driver_ptx() {
        use rime_ptx::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index, Unary};

        let mut b = Builder::new(2);
        let (gate, up) = (b.lane(0).unwrap(), b.lane(1).unwrap());
        let gate = b.round(HookDtype::Bf16, gate).unwrap();
        let up = b.round(HookDtype::Bf16, up).unwrap();
        let act = b.unary(Unary::GeluTanh, gate).unwrap();
        let prod = b.binary(Binary::Mul, act, up).unwrap();
        let bias = b.side(HookDtype::F32, Index::COL).unwrap();
        let sum = b.binary(Binary::Add, prod, bias).unwrap();
        let half = b.constant(0.5).unwrap();
        let out = b.binary(Binary::Mul, sum, half).unwrap();
        b.output(out, HookDtype::Bf16).unwrap();
        b.output(sum, HookDtype::F32).unwrap();
        let hook = b.finish().unwrap().canonical();

        let hooked_ops = vec![
            tensor(Dtype::Bf16, &[128, 128], false),
            tensor(Dtype::Bf16, &[4, 256, 128], false),
            tensor(Dtype::S32, &[5], false),
            tensor(Dtype::F32, &[128], false),
        ];
        let hooked_res = vec![
            tensor(Dtype::Bf16, &[128, 128], false),
            tensor(Dtype::F32, &[128, 128], false),
        ];
        let hooked_attrs = vec![
            ("epilogue".into(), AttrValue::Str("geglu_packed".into())),
            ("hook".into(), AttrValue::Str(hook.clone())),
        ];
        for (sm_minor, driver_ptx, expect_pragma) in [
            (3u16, (8u16, 8u16), false),
            (3, (9, 4), true),
            (0, (9, 3), true),
        ] {
            let dev = DeviceTarget {
                driver_ptx_major: driver_ptx.0,
                driver_ptx_minor: driver_ptx.1,
                ..target(10, sm_minor, true, 232_448, 148, 8)
            };
            let (_, compiled) = plan_and_compile_emitted(
                COMPOSITE_GROUPED_GMM,
                dev,
                hooked_ops.clone(),
                hooked_res.clone(),
                hooked_attrs.clone(),
                false,
            );
            let crate::wire::CompiledKernelPayload::Ptx(ref ptx) = compiled.response.launches[0].payload else {
                panic!("expected PTX payload");
            };
            assert_eq!(ptx.contains("    .pragma \"mma_throughput\";\n"), expect_pragma, "sm10.{sm_minor} {driver_ptx:?}");
            assert_eq!(compiled.emitted[0].kernel.module.ptx_version == (9, 3), expect_pragma, "sm10.{sm_minor} {driver_ptx:?}");
        }
        // Negative scope witnesses on PTX 9.4: unhooked SwiGLU, hooked SwiGLU, scattered hooked
        // GeGLU, and block-scaled NVFP4 hooked SwiGLU must all stay plain (no extrapolation).
        let b300_94 = DeviceTarget {
            driver_ptx_major: 9,
            driver_ptx_minor: 4,
            ..target(10, 3, true, 232_448, 148, 8)
        };
        let neg_cases = [
            (
                "unhooked_swiglu",
                vec![
                    tensor(Dtype::Bf16, &[128, 128], false),
                    tensor(Dtype::Bf16, &[4, 256, 128], false),
                    tensor(Dtype::S32, &[5], false),
                ],
                vec![tensor(Dtype::Bf16, &[128, 128], false)],
                vec![("epilogue".into(), AttrValue::Str("swiglu_packed".into()))],
            ),
            (
                "hooked_swiglu",
                hooked_ops.clone(),
                hooked_res.clone(),
                vec![
                    ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                    ("hook".into(), AttrValue::Str(hook.clone())),
                ],
            ),
            (
                "hooked_geglu_scattered",
                vec![
                    tensor(Dtype::Bf16, &[128, 128], false),
                    tensor(Dtype::Bf16, &[4, 256, 128], false),
                    tensor(Dtype::S32, &[5], false),
                    tensor(Dtype::F32, &[128], false),
                    tensor(Dtype::S32, &[128], false),
                ],
                hooked_res.clone(),
                vec![
                    ("epilogue".into(), AttrValue::Str("geglu_packed".into())),
                    ("scatter".into(), AttrValue::Bool(true)),
                    ("hook".into(), AttrValue::Str(hook.clone())),
                ],
            ),
            (
                "hooked_nvfp4_block_scaled",
                vec![
                    tensor(Dtype::F4E2M1Fn, &[128, 128], false),
                    tensor(Dtype::F4E2M1Fn, &[4, 256, 128], false),
                    tensor(Dtype::S32, &[5], false),
                    tensor(Dtype::F8E4M3Fn, &[128, 8], false),
                    tensor(Dtype::F8E4M3Fn, &[4, 256, 8], false),
                    tensor(Dtype::F32, &[128], false),
                ],
                hooked_res.clone(),
                vec![
                    ("epilogue".into(), AttrValue::Str("geglu_packed".into())),
                    ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                    ("hook".into(), AttrValue::Str(hook)),
                ],
            ),
        ];
        for (name, ops, res, attrs) in neg_cases {
            let (_, compiled) = plan_and_compile_emitted(
                COMPOSITE_GROUPED_GMM,
                b300_94,
                ops,
                res,
                attrs,
                false,
            );
            let crate::wire::CompiledKernelPayload::Ptx(ref ptx) = compiled.response.launches[0].payload else {
                panic!("expected PTX payload for {name}");
            };
            assert!(!ptx.contains("mma_throughput"), "{name} must stay plain: {ptx}");
        }
    }

    /// A bf16 product of 64 rows by 2048 columns over a depth of 32768, accumulating into its output in place, is 16 tiles
    /// on a B300's 148 processors: it is planned as two launches (ordered partial-plane sums writing disjoint `[S, M, N]`
    /// FP32 planes with zero memset and zero atomics, then their finish reducing the planes and accumulating into the
    /// output in place). A product of 16384 rows fills the device in one launch.
    #[test]
    fn a_narrow_rime_gemm_splits_its_depth_through_sums_its_finish_takes() {
        let b300 = target(10, 3, true, 232_448, 148, 8);
        let accumulating = |rows: u64| {
            plan_and_compile_launches(
                COMPOSITE_STAGE4_GEMM,
                b300,
                vec![
                    tensor(Dtype::Bf16, &[rows, 32768], false),
                    tensor(Dtype::Bf16, &[2048, 32768], false),
                    tensor(Dtype::Bf16, &[rows, 2048], false),
                ],
                vec![tensor(Dtype::Bf16, &[rows, 2048], false)],
                vec![("accumulate".into(), AttrValue::Bool(true))],
                true,
            )
        };
        let (plan, launches) = accumulating(64);
        let plane_bytes = 64 * 2048 * 4;
        assert_eq!(plan.scratch_buffers.len(), 1);
        let splits = plan.scratch_buffers[0].size_bytes / plane_bytes;
        assert!(splits > 1 && plan.scratch_buffers[0].size_bytes == splits * plane_bytes);
        assert_eq!(plan.scratch_buffers[0].align_bytes, 16);
        assert_eq!(plan.output_aliases, vec![OutputAlias { result_index: 0, operand_index: 2 }]);
        let [sums, finish] = &launches[..] else { panic!("two launches: {launches:?}") };
        let scratch = KernelArgBinding::Scratch { index: 0, byte_offset: 0 };
        assert!(sums.zeroed_scratch_regions.is_empty(), "ordered partial planes require no scratch memset");
        assert!(sums.arg_bindings.contains(&scratch), "{:?}", sums.arg_bindings);
        assert!(!sums.arg_bindings.iter().any(|binding| matches!(binding, KernelArgBinding::Result(_) | KernelArgBinding::Operand(2))));
        assert!(finish.zeroed_scratch_regions.is_empty() && finish.arg_bindings.contains(&scratch));
        assert!(finish.arg_bindings.contains(&KernelArgBinding::Operand(2)) && finish.arg_bindings.contains(&KernelArgBinding::Result(0)));
        let detailed = crate::plan::plan_region_with_output_dims(&RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 32768], false),
                tensor(Dtype::Bf16, &[2048, 32768], false),
                tensor(Dtype::Bf16, &[64, 2048], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[64, 2048], false)],
            attrs: vec![("accumulate".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: true,
        }).unwrap();
        let work = Stage4GemmPlan::decode(&plan.backend_config)
            .unwrap()
            .dense_work(detailed.gemm_launch.unwrap());
        assert!(work.blocks > 16, "{work:?}");

        let (plan, launches) = accumulating(16384);
        assert!(plan.scratch_buffers.is_empty() && launches.len() == 1);
    }

    fn emitted_insts(compiled: &crate::compile::CompiledKernel) -> Vec<&rime_ptx::codegen::inst::PtxInst> {
        compiled
            .emitted
            .iter()
            .flat_map(|e| e.kernel.module.kernels.iter())
            .flat_map(|k| k.body.stmts().expect("typed PTX body").iter())
            .filter_map(|stmt| match stmt {
                rime_ptx::codegen::inst::PtxStmt::Op { inst, .. } => Some(inst),
                rime_ptx::codegen::inst::PtxStmt::Label(_) => None,
            })
            .collect()
    }

    #[test]
    fn rime_gemm_takes_f32_operands_in_tf32_with_b_either_way() {
        use rime_ptx::codegen::inst::{Elem, PtxInst, Tcgen05Kind};

        let b300 = target(10, 3, true, 232_448, 148, 8);
        let h100 = target(9, 0, true, 232_448, 132, 6);
        let a100 = target(8, 0, false, 166_912, 108, 4);
        for tgt in [b300, h100, a100] {
            for (b_dims, layout) in [([256u64, 128u64], "nk"), ([128, 256], "kn")] {
                let (plan, compiled) = plan_and_compile_emitted(
                    COMPOSITE_STAGE4_GEMM,
                    tgt,
                    vec![tensor(Dtype::F32, &[192, 128], false), tensor(Dtype::F32, &b_dims, false)],
                    vec![tensor(Dtype::F32, &[192, 256], false)],
                    vec![("b_layout".into(), AttrValue::Str(layout.into()))],
                    false,
                );
                let decoded = Stage4GemmPlan::decode(&plan.backend_config).unwrap();
                assert_eq!(decoded.req.dtype, MmaDType::Tf32, "{tgt:?} {layout}");
                assert_eq!(decoded.b_kn, layout == "kn", "{tgt:?} {layout}");
                let has_tf32_mma = emitted_insts(&compiled).into_iter().any(|inst| {
                    matches!(
                        inst,
                        PtxInst::MmaSync { a_elem: Elem::Tf32, b_elem: Elem::Tf32, .. }
                            | PtxInst::WgmmaMma { a_elem: Elem::Tf32, b_elem: Elem::Tf32, .. }
                            | PtxInst::Tcgen05Mma { kind: Tcgen05Kind::Tf32, .. }
                    )
                });
                assert!(has_tf32_mma, "{tgt:?} {layout} must emit typed TF32 tensor-core MMA");
            }
        }
    }

    #[test]
    fn a_gemm_composites_hook_program_binds_its_sides_and_further_outputs() {
        use rime_ptx::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index, Unary};

        // silu(acc + bias[col]) as the output, the biased sum in f32 a further output.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(HookDtype::F32, Index::COL).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let act = b.unary(Unary::Silu, sum).unwrap();
        b.output(act, HookDtype::Bf16).unwrap();
        b.output(sum, HookDtype::F32).unwrap();
        let text = b.finish().unwrap().canonical();
        let hook = vec![("hook".into(), AttrValue::Str(text.clone()))];
        let h100 = target(9, 0, true, 232_448, 132, 6);
        let b300 = target(10, 3, true, 232_448, 148, 8);
        for tgt in [h100, b300] {
            let (plan, compiled) = plan_and_compile(
                COMPOSITE_STAGE4_GEMM,
                tgt,
                vec![
                    tensor(Dtype::Bf16, &[256, 128], false),
                    tensor(Dtype::Bf16, &[512, 128], false),
                    tensor(Dtype::F32, &[512], false),
                ],
                vec![tensor(Dtype::Bf16, &[256, 512], false), tensor(Dtype::F32, &[256, 512], false)],
                hook.clone(),
                false,
            );
            let decoded = Stage4GemmPlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.hooks.epilogue.as_ref().map(|program| program.canonical()), Some(text.clone()));
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            assert!(compiled.arg_bindings.contains(&KernelArgBinding::Operand(2)));
            assert!(compiled.arg_bindings.contains(&KernelArgBinding::Result(1)));

            // Its rows where they lie, and scattered by its last operand.
            for scatter in [false, true] {
                let mut operands = vec![
                    tensor(Dtype::Bf16, &[256, 128], false),
                    tensor(Dtype::Bf16, &[4, 512, 128], false),
                    tensor(Dtype::S32, &[5], false),
                    tensor(Dtype::F32, &[512], false),
                ];
                let mut attrs = hook.clone();
                if scatter {
                    operands.push(tensor(Dtype::S32, &[256], false));
                    attrs.push(("scatter".into(), AttrValue::Bool(true)));
                }
                let (plan, grouped) = plan_and_compile(
                    COMPOSITE_GROUPED_GMM,
                    tgt,
                    operands,
                    vec![tensor(Dtype::Bf16, &[256, 512], false), tensor(Dtype::F32, &[256, 512], false)],
                    attrs,
                    false,
                );
                let decoded_g = Stage4GemmPlan::decode(&plan.backend_config).unwrap();
                assert_eq!(decoded_g.scatter, scatter);
                assert_eq!(decoded_g.hooks.epilogue.as_ref().map(|program| program.canonical()), Some(text.clone()));
                assert!(grouped.arg_bindings.contains(&KernelArgBinding::Operand(3)));
                assert_eq!(grouped.arg_bindings.contains(&KernelArgBinding::Operand(4)), scatter);
                assert!(grouped.arg_bindings.contains(&KernelArgBinding::Result(1)));
            }
        }
    }

    fn dense_residual_request(device: DeviceTarget, m: u64, n: u64, k: u64) -> RegionPlanRequest {
        RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: device,
            operands: vec![
                tensor(Dtype::Bf16, &[m, k], false),
                tensor(Dtype::Bf16, &[n, k], false),
                tensor(Dtype::Bf16, &[m, n], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[m, n], false)],
            attrs: vec![("epilogue".into(), AttrValue::Str("residual_add".into()))],
            has_inplace_accumulator: false,
        }
    }

    #[test]
    fn fused_unaligned_residual_competes_with_a_library_product() {
        let mut req = dense_residual_request(target(10, 3, true, 232_448, 148, 8), 4096, 4096, 260);
        let standalone = crate::plan::plan_region_standalone_with_output_dims(&req).unwrap();
        let launch = standalone.gemm_launch.unwrap();
        assert!(!launch.uses_tma && !launch.b_uses_tma);
        assert!(matches!(plan_region(&req).unwrap(), PlanOutcome::Reference(_)));
        req.attrs.push(("explicit".into(), AttrValue::Bool(true)));
        assert_eq!(plan_region(&req).unwrap(), standalone.outcome);
    }

    #[test]
    fn active_pricing_preserves_ordered_partial_planes() {
        use rime_facts::online_cal::NodeSiliconProfile;
        let b300 = target(10, 3, true, 232_448, 148, 8);
        let profile = PlanningContext::new(NodeSiliconProfile::catalog("b300").unwrap(), None);
        let operands = [vec![64, 32768], vec![2048, 32768], vec![64, 2048]];
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: operands.iter().map(|dims| tensor(Dtype::Bf16, dims, false)).collect(),
            results: vec![tensor(Dtype::Bf16, &operands[2], false)],
            attrs: vec![("accumulate".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: true,
        };
        let planned = profile.run(|| crate::plan::plan_region_standalone_with_output_dims(&req)).unwrap();
        let PlanOutcome::Accepted(plan) = planned.outcome else { panic!("expected a native split product") };
        let splits = planned.splits.unwrap();
        assert!(splits > 1);
        assert_eq!(plan.scratch_buffers[0].size_bytes, u64::from(splits) * 64 * 2048 * 4);
        let compiled = crate::compile::compile_kernel(&CompileKernelRequest {
            target: b300,
            backend_config: plan.backend_config,
            operands: operands.iter().map(|dims| tensor(Dtype::Bf16, dims, true)).collect(),
            results: vec![tensor(Dtype::Bf16, &operands[2], true)],
            output_aliases: plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        }).unwrap();
        assert_eq!(compiled.scratch_buffers, plan.scratch_buffers);
        assert_eq!(compiled.launches.len(), 2);
        assert!(compiled.launches.iter().all(|l| l.zeroed_scratch_regions.is_empty()));
    }

    #[test]
    fn compiling_an_offline_product_never_asks_the_callers_oracle() {
        use rime_facts::online_cal::NodeSiliconProfile;
        let mut req = dense_residual_request(target(9, 0, true, 232_448, 132, 6), 3840, 4096, 4096);
        req.attrs.push(("requested_splits".into(), AttrValue::I64(1)));
        let PlanOutcome::Accepted(plan) = crate::plan::plan_region_standalone(&req).unwrap() else {
            panic!("expected a product");
        };
        let finalize = |ts: Vec<TensorDesc>| ts.into_iter().map(|t| tensor(t.dtype, &t.dims, true)).collect();
        let request = CompileKernelRequest {
            target: req.target, backend_config: plan.backend_config, operands: finalize(req.operands),
            results: finalize(req.results), output_aliases: plan.output_aliases, ptxas_path: None, scratch_dir: None,
        };
        let scoped = PlanningContext::new(NodeSiliconProfile::catalog("h100").unwrap(), Some((
            std::num::NonZeroUsize::new(2).unwrap(),
            std::sync::Arc::new(|_| panic!("an offline plan must emit its original product")),
        )));
        let compiled = scoped.run(|| crate::compile::compile_kernel(&request)).unwrap();
        assert_eq!(compiled, crate::compile::compile_kernel(&request).unwrap());
    }

    #[test]
    fn grouped_measurements_distinguish_bank_and_scatter_variants() {
        use rime_facts::online_cal::{NodeSiliconProfile, OracleTiming};
        use std::sync::{Arc, Mutex};
        let seen = Arc::new(Mutex::new(Vec::new()));
        let captured = seen.clone();
        let scope = PlanningContext::new(NodeSiliconProfile::catalog("h100").unwrap(), Some((
            std::num::NonZeroUsize::new(2).unwrap(),
            Arc::new(move |choices| {
                let first = &choices[0];
                captured.lock().unwrap().push((first.tile.clone(), first.fingerprint.unwrap()));
                Ok(choices.iter().map(|_| Some(OracleTiming {
                    cycles: 19_800_000, sim_clock_mhz: 1980.0, log_sigma: 0.001,
                })).collect())
            }),
        )));
        for (banks, scatter) in [(4, false), (1, false), (4, true)] {
            let mut operands = vec![
                tensor(Dtype::Bf16, &[2048, 256], false),
                tensor(Dtype::Bf16, &[banks, 256, 256], false),
                tensor(Dtype::S32, &[5], false),
            ];
            if scatter { operands.push(tensor(Dtype::S32, &[2048], false)); }
            let request = RegionPlanRequest {
                composite_name: COMPOSITE_GROUPED_GMM.into(), composite_version: 1,
                target: target(9, 0, true, 232_448, 132, 6),
                operands, results: vec![tensor(Dtype::Bf16, &[2048, 256], false)],
                attrs: vec![("scatter".into(), AttrValue::Bool(scatter))],
                has_inplace_accumulator: false,
            };
            let planned = scope.run(|| crate::plan::plan_region_standalone_with_output_dims(&request)).unwrap();
            let PlanOutcome::Accepted(ref accepted) = planned.outcome else { panic!("{planned:?}") };
            let decoded = Stage4GemmPlan::decode(&accepted.backend_config).unwrap();
            assert_eq!((decoded.shared_matrix, decoded.scatter), (banks == 1, scatter));
            assert!((0.009..0.011).contains(&planned.plan_seconds().unwrap().unwrap()));
        }
        let keys = seen.lock().unwrap();
        assert_eq!(keys.len(), 3);
        assert!(keys.iter().all(|(tile, _)| *tile == keys[0].0));
        assert_eq!(keys.iter().map(|(_, key)| *key).collect::<std::collections::HashSet<_>>().len(), 3);
    }

    #[test]
    fn oracle_price_survives_the_library_decision() {
        use rime_facts::online_cal::{NodeSiliconProfile, OracleTiming};
        let mut req = dense_residual_request(target(9, 0, true, 232_448, 132, 6), 4096, 4096, 4096);
        req.attrs.push(("requested_splits".into(), AttrValue::I64(1)));
        let profile = NodeSiliconProfile::catalog("h100").unwrap();
        let clock = profile.spec_clock_mhz();
        let live = PlanningContext::new(profile.clone(), Some((
            std::num::NonZeroUsize::new(2).unwrap(),
            std::sync::Arc::new(move |choices| {
                assert!(choices.iter().all(|entry| entry.family == "gemm"));
                Ok([198_000_000, 99_000_000].map(|cycles| Some(OracleTiming {
                    cycles, sim_clock_mhz: clock, log_sigma: 0.001,
                })).to_vec())
            }),
        )));
        let native = || crate::plan::plan_region_standalone_with_output_dims(&req).unwrap();
        let cold = native().plan_seconds().unwrap().unwrap();
        let selected = live.run(native);
        let seconds = selected.plan_seconds().unwrap().unwrap();
        assert!((0.049..0.051).contains(&seconds), "selected {seconds}, cold {cold}");
        assert!(matches!(live.run(|| plan_region(&req)).unwrap(), PlanOutcome::Reference(_)));
        // A new context on the same device and the offline cache keep their own estimates.
        assert!(PlanningContext::new(profile, None).run(native).plan_seconds().unwrap().unwrap() < seconds);
        assert_eq!(native().plan_seconds().unwrap().unwrap(), cold);
    }

    #[test]
    fn oracle_can_reverse_the_split_k_decision() {
        use rime_facts::online_cal::{NodeSiliconProfile, OracleTiming};
        let mut req = dense_residual_request(target(10, 3, true, 232_448, 148, 8), 64, 2048, 32768);
        req.attrs = vec![("accumulate".into(), AttrValue::Bool(true))];
        req.has_inplace_accumulator = true;
        let plan = || crate::plan::plan_region_standalone_with_output_dims(&req).unwrap();
        let profile = NodeSiliconProfile::catalog("b300").unwrap();
        assert!(PlanningContext::new(profile.clone(), None).run(plan).splits.unwrap() > 1);
        let clock = profile.spec_clock_mhz();
        let observed = std::sync::Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new()));
        let seen = observed.clone();
        let live = PlanningContext::new(profile, Some((
            std::num::NonZeroUsize::new(2).unwrap(),
            std::sync::Arc::new(move |choices| Ok(choices.iter().map(|entry| {
                let split = entry.tile[4] > 1;
                seen.lock().unwrap().insert(split);
                Some(OracleTiming {
                    cycles: if split { 100_000_000 } else { 1_000_000 },
                    sim_clock_mhz: clock, log_sigma: 0.001,
                })
            }).collect())),
        )));
        let chosen = live.run(plan);
        assert_eq!(observed.lock().unwrap().len(), 2);
        assert_eq!(chosen.splits, Some(1));
        assert!((0.00045..0.00055).contains(&chosen.plan_seconds().unwrap().unwrap()));
    }

    #[test]
    fn chosen_launch_survives_emission_outside_its_node_scope() {
        use rime_facts::online_cal::{NodeSiliconProfile, OracleTiming};
        use std::sync::{Arc, Mutex};
        let mut req = dense_residual_request(target(9, 0, true, 232_448, 132, 6), 4096, 4096, 4096);
        req.attrs.push(("requested_splits".into(), AttrValue::I64(1)));
        let plan = || crate::plan::plan_region_standalone_with_output_dims(&req).unwrap();
        let offline = plan();
        let chosen = Arc::new(Mutex::new(Vec::new()));
        let result = chosen.clone();
        let oracle: Arc<rime_facts::quote::TimingOracle> = Arc::new(move |options| {
            assert_eq!(PlanningContext::cache_id(), 0);
            assert_eq!(options.len(), 2);
            assert_ne!(options[0].tile, options[1].tile);
            *result.lock().unwrap() = options[1].tile.clone();
            Ok([100_000_000, 100_000].map(|cycles| Some(OracleTiming {
                cycles, sim_clock_mhz: 1980.0, log_sigma: 0.01,
            })).to_vec())
        });
        let selected = PlanningContext::new(
            NodeSiliconProfile::catalog("h100").unwrap(),
            Some((std::num::NonZeroUsize::new(2).unwrap(), oracle)),
        ).run(plan);
        let PlanOutcome::Accepted(accepted) = selected.outcome else { panic!("selected plan declined") };
        let saved = Stage4GemmPlan::decode(&accepted.backend_config).unwrap();
        assert_eq!(saved.encode().unwrap(), accepted.backend_config);
        let tile = saved.plan_kernel().unwrap().launch_plan.unwrap();
        assert_eq!(Some(tile), selected.gemm_launch);
        assert_eq!(vec![tile.tile_m, tile.tile_n, tile.tile_k, tile.cluster_ctas, tile.splits, tile.stages],
                   *chosen.lock().unwrap());
        assert_eq!(plan(), offline);
    }

    #[test]
    fn stage4_dense_gemm_blackwell_hopper_ampere_tma_swiglu_mxfp8_nvfp4_and_accumulate() {
        let b300 = target(10, 3, true, 232_448, 148, 8);
        let h100 = target(9, 0, true, 232_448, 132, 6);
        let a100 = target(8, 0, false, 166_912, 108, 4);

        // 1. B300 BF16 dense persistent GEMM with 2D TMA descriptors for A and B.
        let (b300_plan, b300_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[512, 256], false),
                tensor(Dtype::Bf16, &[512, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[512, 512], false)],
            vec![("uses_pdl".into(), AttrValue::Bool(true))],
            false,
        );
        assert!(b300_plan.output_aliases.is_empty());
        assert!(b300_res.entry_symbol.starts_with("rime_gemm_bf16_"));
        assert_eq!(
            b300_res.tma_descriptors.iter().filter(|t| !t.is_result).count(),
            2,
            "symbol={} tmas={:?}",
            b300_res.entry_symbol,
            b300_res.tma_descriptors,
        );
        assert!(b300_res.tma_descriptors.iter().all(|t| t.rank == 2));
        assert!(b300_res.use_pdl);
        assert!(matches!(b300_res.payload, CompiledKernelPayload::Ptx(_)));
        // Full-SM-fill B300 dense BF16 selects a 32B-aligned tile and emits 2D TMA output store (`TmaOutput(0)`).
        let (_, b300_full) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[4096, 1024], false),
                tensor(Dtype::Bf16, &[4096, 1024], false),
            ],
            vec![tensor(Dtype::Bf16, &[4096, 4096], false)],
            vec![("uses_pdl".into(), AttrValue::Bool(true))],
            false,
        );
        assert_eq!(b300_full.tma_descriptors.len(), 3);
        assert!(!b300_full.tma_descriptors[0].is_result && !b300_full.tma_descriptors[1].is_result);
        assert!(b300_full.tma_descriptors[2].is_result);
        // Check the decision against the legal library layouts on every
        // target. This matrix contains winners on both sides.
        let (mut native_wins, mut library_wins) = (0, 0);
        let a10 = target(8, 6, false, 101_376, 72, 1);
        let b200 = target(10, 0, true, 232_448, 148, 8);
        for (label, dev, m, n, k) in [
            ("sm_80", a100, 256u64, 256u64, 512u64),
            ("sm_86", a10, 256, 256, 512),
            ("sm_100a", b200, 256, 256, 512),
            ("sm_103a_small", b300, 256, 256, 512),
            ("sm_103a_large", b300, 4096, 4096, 4096),
            ("sm_90a_skinny", h100, 128, 4096, 512),
            ("sm_90a_narrow_n_split_512", h100, 512, 512, 4096),
            ("sm_90a_narrow_n_split_1024", h100, 1024, 512, 4096),
            ("sm_90a_filled", h100, 4096, 4096, 4096),
            ("sm_90a_subwave_256_4096", h100, 256, 4096, 12288),
            ("sm_90a_subwave_256_12288", h100, 256, 12288, 4096),
            ("sm_90a_subwave_512", h100, 512, 4096, 4096),
            ("sm_90a_subwave_24576", h100, 256, 24576, 4096),
        ] {
            for (out_dt, out_tag, b_kn, splits) in [
                (Dtype::Bf16, "bf16", false, 0i64),
                (Dtype::Bf16, "bf16", true, 1),
                (Dtype::F32, "f32", false, 0),
            ] {
                let mut attrs = vec![
                    ("output_dtype".into(), AttrValue::Str(out_tag.into())),
                    ("b_layout".into(), AttrValue::Str(if b_kn { "kn" } else { "nk" }.into())),
                ];
                if splits > 0 {
                    attrs.push(("requested_splits".into(), AttrValue::I64(splits)));
                }
                let b_dims = if b_kn { [k, n] } else { [n, k] };
                let plain_req = RegionPlanRequest {
                    composite_name: COMPOSITE_STAGE4_GEMM.into(),
                    composite_version: 1,
                    target: dev,
                    operands: vec![
                        tensor(Dtype::Bf16, &[m, k], false),
                        tensor(Dtype::Bf16, &b_dims, false),
                    ],
                    results: vec![tensor(out_dt, &[m, n], false)],
                    attrs,
                    has_inplace_accumulator: false,
                };
                let native = crate::plan::plan_region_standalone_with_output_dims(&plain_req).unwrap();
                assert!(matches!(native.outcome, PlanOutcome::Accepted(_)));
                let (plan, _) = native.gemm_price.as_deref().unwrap();
                let prices = plan.product_surface(false).unwrap();
                let facts = device_facts(plan.target_sm, plan.max_smem_bytes, plan.sm_count).unwrap();
                let reference = prices.reference(&facts, 0.0, &plan.hooks).unwrap().unwrap();
                let runtime = native.gemm_seconds().unwrap().unwrap();
                assert!(reference > 0.0 && runtime > 0.0);
                let selected = plan_region(&plain_req).unwrap();
                if runtime <= reference {
                    assert_eq!(selected, native.outcome, "{label} out={out_tag} b_kn={b_kn} splits={splits}");
                    native_wins += 1;
                } else {
                    assert!(matches!(selected, PlanOutcome::Reference(_)),
                        "{label} out={out_tag} b_kn={b_kn} splits={splits}");
                    library_wins += 1;
                }
            }
        }
        assert!(library_wins > 0 && native_wins > 0);
        // Explicit `persistent=false` or `explicit=true` overrides deferral and stays on Rime.
        for (label, extra_attr) in [
            ("persistent=false", ("persistent", AttrValue::Bool(false))),
            ("explicit=true", ("explicit", AttrValue::Bool(true))),
        ] {
            let explicit_req = RegionPlanRequest {
                composite_name: COMPOSITE_STAGE4_GEMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &[256, 512], false),
                    tensor(Dtype::Bf16, &[256, 512], false),
                ],
                results: vec![tensor(Dtype::Bf16, &[256, 256], false)],
                attrs: vec![(extra_attr.0.into(), extra_attr.1)],
                has_inplace_accumulator: false,
            };
            assert!(
                matches!(plan_region(&explicit_req).unwrap(), PlanOutcome::Accepted(_)),
                "{label} must not be deferred on sm_103a",
            );
        }
        // A single whole TGMM competes as a transposed product only
        // when the caller has left selection open.
        for (whole_val, explicit_val) in [(false, false), (true, false), (true, true)] {
            let tgmm_req = RegionPlanRequest {
                composite_name: COMPOSITE_GROUPED_TGMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &[4096, 256], false),
                    tensor(Dtype::Bf16, &[4096, 256], false),
                    tensor(Dtype::S32, &[2], false),
                ],
                results: vec![tensor(Dtype::Bf16, &[1, 256, 256], false)],
                attrs: vec![
                    ("whole".into(), AttrValue::Bool(whole_val)),
                    ("explicit".into(), AttrValue::Bool(explicit_val)),
                ],
                has_inplace_accumulator: false,
            };
            let native = crate::plan::plan_region_standalone_with_output_dims(&tgmm_req).unwrap();
            let (plan, _) = native.gemm_price.as_deref().unwrap();
            let facts = device_facts(plan.target_sm, plan.max_smem_bytes, plan.sm_count).unwrap();
            let product = plan.product_surface(whole_val);
            assert_eq!(product.is_some(), whole_val);
            let reference = product.map(|p| p.reference(&facts, 8.0, &plan.hooks).unwrap().unwrap());
            let selected = plan_region(&tgmm_req).unwrap();
            if !explicit_val && reference.is_some_and(|seconds| seconds < native.gemm_seconds().unwrap().unwrap()) {
                assert!(matches!(selected, PlanOutcome::Reference(_)));
            } else {
                assert_eq!(selected, native.outcome);
            }
        }
        // Verify the 3 B300 TMA-count cases matching `ptxas_xla_cert`:
        // saturated KN unsplit (pinned tile_m=256) -> 3 TMA, 256^3 bias+residual -> 3 TMA
        // (BF16 B128 64-col TMA store epilogue), tiny 256^3 MXFP8 -> 2 TMA (and 128x64 pinned MXFP8 -> 3 TMA).
        let (_, kn_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![tensor(Dtype::Bf16, &[2048, 512], false), tensor(Dtype::Bf16, &[512, 2048], false)],
            vec![tensor(Dtype::Bf16, &[2048, 2048], false)],
            vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("b_layout".into(), AttrValue::Str("kn".into())),
                ("requested_tile_m".into(), AttrValue::I64(256)),
            ],
            false,
        );
        assert_eq!(kn_res.tma_descriptors.len(), 3);
        let (_, br_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::F32, &[256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 256], false)],
            vec![("epilogue".into(), AttrValue::Str("bias_residual_add".into()))],
            false,
        );
        assert_eq!(br_res.tma_descriptors.len(), 3);
        let mx_ops = vec![
            tensor(Dtype::F8E4M3Fn, &[256, 256], false),
            tensor(Dtype::F8E4M3Fn, &[256, 256], false),
            tensor(Dtype::U8, &[2, 2, 32, 16], false),
            tensor(Dtype::U8, &[2, 2, 32, 16], false),
        ];
        let mx_attrs = vec![
            ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
            ("tiled_scales".into(), AttrValue::Bool(true)),
        ];
        let (_, mx_auto) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM, b300, mx_ops.clone(), vec![tensor(Dtype::Bf16, &[256, 256], false)],
            mx_attrs.clone(), false,
        );
        assert_eq!(mx_auto.tma_descriptors.len(), 3);
        let mut mx_tma_attrs = mx_attrs;
        mx_tma_attrs.extend([("requested_tile_m".into(), AttrValue::I64(128)), ("requested_tile_n".into(), AttrValue::I64(64))]);
        let (_, mx_tma) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM, b300, mx_ops, vec![tensor(Dtype::Bf16, &[256, 256], false)],
            mx_tma_attrs, false,
        );
        assert_eq!(mx_tma.tma_descriptors.len(), 3);

        // 2. H100 BF16 SwiGLU packed epilogue (`[M, 2N] -> [M, N]`) with 2D TMA.
        let (h100_swiglu_plan, h100_swiglu) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            h100,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[512, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 256], false)],
            vec![("epilogue".into(), AttrValue::Str("swiglu".into()))],
            false,
        );
        let dec_h100_swiglu = Stage4GemmPlan::decode(&h100_swiglu_plan.backend_config).unwrap();
        assert_eq!(dec_h100_swiglu.req.epilogue, GemmEpilogue::SwigluPacked);
        assert!(h100_swiglu.entry_symbol.starts_with("rime_gemm_bf16_"));
        assert_ne!(h100_swiglu.entry_symbol, b300_res.entry_symbol);
        assert_eq!(h100_swiglu.tma_descriptors.len(), 3);
        assert!(h100_swiglu.tma_descriptors[2].is_result);

        // 3. A100 BF16 GEMM: compare in-place accumulation (`output_aliases = [ret 0 -> op 2]`)
        //    against out-of-place accumulation (`output_aliases = []`), both with zero TMA.
        let acc_ops = vec![
            tensor(Dtype::Bf16, &[256, 128], false),
            tensor(Dtype::Bf16, &[256, 128], false),
            tensor(Dtype::Bf16, &[256, 256], false),
        ];
        let acc_rets = vec![tensor(Dtype::Bf16, &[256, 256], false)];
        let (a100_in_plan, a100_in_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            a100,
            acc_ops.clone(),
            acc_rets.clone(),
            vec![("accumulate".into(), AttrValue::Bool(true))],
            true,
        );
        assert_eq!(
            a100_in_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }]
        );
        assert!(a100_in_res.tma_descriptors.is_empty());
        assert!(a100_in_res.arg_bindings.contains(&KernelArgBinding::Operand(2)));

        let (a100_out_plan, a100_out_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            a100,
            acc_ops,
            acc_rets,
            vec![("accumulate".into(), AttrValue::Bool(true))],
            false,
        );
        assert!(a100_out_plan.output_aliases.is_empty());
        assert!(a100_out_res.arg_bindings.contains(&KernelArgBinding::Operand(2)));

        // 4. Shared Stage 4 parser aliases (`scale_mode="step_scales"`, `output_dtype="float8_e4m3fn"`)
        //    match `rime-py/src/codegen_py.rs` on B300 FP8 GEMM.
        let (fp8_step_plan, fp8_step) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F32, &[2, 256], false),
                tensor(Dtype::F32, &[2, 256], false),
            ],
            vec![tensor(Dtype::F8E4M3Fn, &[256, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("step_scales".into())),
                ("output_dtype".into(), AttrValue::Str("float8_e4m3fn".into())),
            ],
            false,
        );
        let dec_fp8_step = Stage4GemmPlan::decode(&fp8_step_plan.backend_config).unwrap();
        assert_eq!(dec_fp8_step.req.scale_mode, GemmScaleMode::StepScales1x128);
        assert_eq!(dec_fp8_step.req.dtype, MmaDType::F8E4M3);
        assert_eq!(dec_fp8_step.req.output_dtype, GemmOutputDType::F8E4M3);
        assert!(fp8_step.entry_symbol.starts_with("rime_gemm_f8e4m3_"));

        // 5. B300 post-GEMM NVFP4 quantizing epilogue (2 results + explicit f32 `out_tensor_scale`).
        for splits in [1, 2] {
            let (_, launches) = plan_and_compile_launches(
                COMPOSITE_STAGE4_GEMM,
                b300,
                vec![
                    tensor(Dtype::Bf16, &[256, 256], false),
                    tensor(Dtype::Bf16, &[256, 256], false),
                ],
                vec![
                    tensor(Dtype::U8, &[256, 128], false),
                    tensor(Dtype::U8, &[256, 16], false),
                ],
                vec![
                    ("output_dtype".into(), AttrValue::Str("nvfp4".into())),
                    ("out_tensor_scale".into(), AttrValue::F64(1.5)),
                    ("requested_splits".into(), AttrValue::I64(splits)),
                ],
                false,
            );
            assert_eq!(launches.len(), splits as usize);
            let (quantize, sums) = launches.split_last().unwrap();
            let scale = KernelArgBinding::ScalarF32Bits(1.5f32.to_bits());
            assert!(sums.iter().all(|s| !s.arg_bindings.contains(&scale)));
            assert!(quantize.arg_bindings.contains(&KernelArgBinding::Result(1)));
            assert!(quantize.arg_bindings.contains(&scale));
        }

        // 6. Missing or non-positive `out_tensor_scale` on NVFP4 is rejected cleanly.
        let bad_scale = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            results: vec![
                tensor(Dtype::U8, &[256, 128], false),
                tensor(Dtype::U8, &[256, 16], false),
            ],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("nvfp4".into())),
                ("out_tensor_scale".into(), AttrValue::F64(0.0)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_scale).unwrap(), PlanOutcome::Declined(_)));
    }

    #[test]
    fn a_grouped_composite_of_blockwise_fp8_steps_binds_its_scales_on_hopper_and_blackwell() {
        // Row 19717 through XLA: `rime.grouped_gmm` of E4M3 rows a table gathers (`[384]` of 512) by a bank's
        // matrices from `first` (8 of 10), each 128-deep step scaled by its rows' (`[K / 128, M_src]`, operand 3)
        // and its matrix's columns' (`[bank, K / 128, N]`, operand 4), the table operand 5, `first` operand 6;
        // and `rime.grouped_tgmm`'s kernel gradient, its steps 128 rows (`[M / 128, N]`, `[M / 128, K]`).
        let h100 = target(9, 0, true, 232_448, 132, 8);
        let b300 = target(10, 3, true, 232_448, 148, 8);
        for tgt in [h100, b300] {
            let (_, gmm) = plan_and_compile(
                COMPOSITE_GROUPED_GMM,
                tgt,
                vec![
                    tensor(Dtype::F8E4M3Fn, &[512, 256], false),     // A [M_src, K]
                    tensor(Dtype::F8E4M3Fn, &[10, 256, 256], false), // W, a bank [10, N, K]
                    tensor(Dtype::S32, &[9], false),                 // offsets [G + 1]
                    tensor(Dtype::F32, &[2, 512], false),            // sfa [K / 128, M_src]
                    tensor(Dtype::F32, &[10, 2, 256], false),        // sfb [bank, K / 128, N]
                    tensor(Dtype::S32, &[384], false),               // gather_indices [M_out]
                    tensor(Dtype::S32, &[1], false),                 // first
                ],
                vec![tensor(Dtype::Bf16, &[384, 256], false)],
                vec![
                    ("scale_mode".into(), AttrValue::Str("step_scales".into())),
                    ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                    ("output_dtype".into(), AttrValue::Str("bfloat16".into())),
                    ("first".into(), AttrValue::Bool(true)),
                ],
                false,
            );
            for operand in 0..7 {
                let bound = gmm.arg_bindings.contains(&KernelArgBinding::Operand(operand))
                    || gmm.tma_descriptors.iter().any(|map| map.buffer_index == operand);
                assert!(bound, "{tgt:?}: operand {operand} unbound in {:?}", gmm.arg_bindings);
            }
        }
        let (_, tgmm) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            h100,
            vec![
                tensor(Dtype::F8E4M3Fn, &[1024, 128], false), // dY [M, N]
                tensor(Dtype::F8E4M3Fn, &[1024, 256], false), // X [M, K]
                tensor(Dtype::S32, &[5], false),              // offsets [G + 1]
                tensor(Dtype::F32, &[8, 128], false),         // sfa [M / 128, N]
                tensor(Dtype::F32, &[8, 256], false),         // sfb [M / 128, K]
            ],
            vec![tensor(Dtype::F32, &[4, 128, 256], false)],
            vec![("scale_mode".into(), AttrValue::Str("step_scales".into()))],
            false,
        );
        for operand in 3..5 {
            assert!(tgmm.arg_bindings.contains(&KernelArgBinding::Operand(operand)), "tgmm operand {operand} unbound");
        }

        // Shared-matrix `rime.grouped_gmm`: single `W [1, N, K]` / `[1, K, N]` shared across
        // `G = offsets.len() - 1 = 4` logical groups with compact `[G, N]` epilogue hook side.
        let a10 = target(8, 6, false, 101_376, 72, 1);
        let group_scale_hook = {
            use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
            let mut b = Builder::new(1);
            let acc = b.lane(0).unwrap();
            let gs = b.side(HookDtype::F32, Index { group: true, row: Axis::Broadcast, col: Axis::EACH }).unwrap();
            let y = b.binary(Binary::Mul, acc, gs).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        for tgt in [a10, h100, b300] {
            for b_kn in [false, true] {
                let w_dims = if b_kn { vec![1, 128, 64] } else { vec![1, 64, 128] };
                let (plan_resp, compiled) = plan_and_compile(
                    COMPOSITE_GROUPED_GMM,
                    tgt,
                    vec![
                        tensor(Dtype::Bf16, &[96, 128], false),
                        tensor(Dtype::Bf16, &w_dims, false),
                        tensor(Dtype::S32, &[5], false),
                        tensor(Dtype::F32, &[4, 64], false),
                    ],
                    vec![tensor(Dtype::Bf16, &[96, 64], false)],
                    vec![
                        ("b_layout".into(), AttrValue::Str(if b_kn { "kn" } else { "nk" }.into())),
                        ("output_dtype".into(), AttrValue::Str("bfloat16".into())),
                        ("hook".into(), AttrValue::Str(group_scale_hook.clone())),
                    ],
                    false,
                );
                let decoded = Stage4GemmPlan::decode(&plan_resp.backend_config).unwrap();
                assert!(decoded.shared_matrix && !decoded.first && decoded.req.groups == 4);
                assert_eq!(Stage4GemmPlan::decode(&decoded.encode().unwrap()).unwrap(), decoded);
                assert!(compiled.arg_bindings.contains(&KernelArgBinding::ScalarU32(4)));
                assert!(compiled.arg_bindings.contains(&KernelArgBinding::Operand(3)));
                // Mutually exclusive `first && shared_matrix` is rejected on decode/encode.
                let mut bad = decoded.clone();
                bad.first = true;
                assert!(bad.encode().is_err());
            }
        }

        // Plain `b_parts = 2` block-scaled NVFP4/MXFP8 `rime.grouped_gmm` (`w0, w1` + `sfw0, sfw1`
        // -> `[M, 2I]`) with `gathered_rows`, `first`, and `[M]`/`[G]`/`[G]`/`[2I]` epilogue hook.
        let split_hook = {
            use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
            let grp = Index { group: true, row: Axis::Broadcast, col: Axis::Broadcast };
            let mut b = Builder::new(1);
            let (acc, rs, ts0, ts1, sel) = (
                b.lane(0).unwrap(),
                b.side(HookDtype::F32, Index::ROW).unwrap(),
                b.side(HookDtype::F32, grp).unwrap(),
                b.side(HookDtype::F32, grp).unwrap(),
                b.side(HookDtype::F32, Index::COL).unwrap(),
            );
            let gts = b.binary(Binary::Add, ts0, ts1).unwrap();
            let row_gts = b.binary(Binary::Mul, rs, gts).unwrap();
            let sc = b.binary(Binary::Mul, row_gts, sel).unwrap();
            let y = b.binary(Binary::Mul, acc, sc).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        for (scale_mode, code_dt, sf_dt, k_codes, k_blks) in [
            ("nvfp4", Dtype::U8, Dtype::F8E4M3Fn, 256u64, 32u64),
            ("mxfp8", Dtype::F8E4M3Fn, Dtype::F8E8M0Fnu, 512u64, 16u64),
        ] {
            for m_out in [32u64, 1024u64] {
                let (plan_resp, compiled) = plan_and_compile(
                    COMPOSITE_GROUPED_GMM,
                    b300,
                    vec![
                        tensor(code_dt, &[m_out, k_codes], false),       // 0: A
                        tensor(code_dt, &[16, 128, k_codes], false),     // 1: w0 [E=16, I=128, K/div]
                        tensor(code_dt, &[16, 128, k_codes], false),     // 2: w1
                        tensor(Dtype::S32, &[9], false),                 // 3: offsets [G+1=9]
                        tensor(sf_dt, &[m_out, k_blks], false),          // 4: sfA
                        tensor(sf_dt, &[16, 128, k_blks], false),        // 5: sfw0
                        tensor(sf_dt, &[16, 128, k_blks], false),        // 6: sfw1
                        tensor(Dtype::S32, &[m_out], false),             // 7: gather
                        tensor(Dtype::F32, &[m_out], false),             // 8: row_scale[M]
                        tensor(Dtype::F32, &[8], false),                 // 9: ts_w0[G]
                        tensor(Dtype::F32, &[8], false),                 // 10: ts_w1[G]
                        tensor(Dtype::F32, &[256], false),               // 11: col_sel[2I]
                        tensor(Dtype::S32, &[1], false),                 // 12: first
                    ],
                    vec![tensor(Dtype::Bf16, &[m_out, 256], false)],
                    vec![
                        ("b_layout".into(), AttrValue::Str("nk".into())),
                        ("b_parts".into(), AttrValue::I64(2)),
                        ("scale_mode".into(), AttrValue::Str(scale_mode.into())),
                        ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                        ("output_dtype".into(), AttrValue::Str("bfloat16".into())),
                        ("hook".into(), AttrValue::Str(split_hook.clone())),
                        ("first".into(), AttrValue::Bool(true)),
                    ],
                    false,
                );
                let decoded = Stage4GemmPlan::decode(&plan_resp.backend_config).unwrap();
                assert_eq!((decoded.b_parts, decoded.req.n, decoded.req.groups, decoded.first), (2, 256, 8, true));
                assert_eq!(Stage4GemmPlan::decode(&decoded.encode().unwrap()).unwrap(), decoded);
                assert!(compiled.arg_bindings.contains(&KernelArgBinding::Operand(6)));
                assert!(compiled.arg_bindings.contains(&KernelArgBinding::Operand(11)));
                assert!(compiled.arg_bindings.contains(&KernelArgBinding::Operand(12)));
            }
        }
    }

    #[test]
    fn stage4_grouped_gmm_and_tgmm_roundtrip_with_gather_and_multi_split_sub_arg_dim() {
        let b300 = target(10, 3, true, 232_448, 148, 8);

        // 1. `rime.grouped_gmm` with `GatheredRows` + `Bias`.
        let (_, gmm) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[512, 256], false),    // A [M_src, K]
                tensor(Dtype::Bf16, &[8, 256, 256], false), // W [G, N, K]
                tensor(Dtype::S32, &[9], false),            // offsets [G + 1]
                tensor(Dtype::S32, &[384], false),          // gather_indices [M_out]
                tensor(Dtype::F32, &[8, 256], false),       // bias [G, N]
            ],
            vec![tensor(Dtype::Bf16, &[384, 256], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("epilogue".into(), AttrValue::Str("bias".into())),
            ],
            false,
        );
        assert!(gmm.entry_symbol.contains("rime_gmm_bf16"));
        // Upgraded Blackwell `gmm` (`GatheredRows`) loads A via 2D `tile::gather4` TMA and W[G, N, K] via rank-3 TMA!
        assert_eq!(gmm.tma_descriptors.len(), 2);
        assert_eq!(gmm.tma_descriptors[0].rank, 2);
        assert_eq!(gmm.tma_descriptors[0].buffer_index, 0);
        assert_eq!(gmm.tma_descriptors[1].rank, 3);
        assert_eq!(gmm.tma_descriptors[1].buffer_index, 1);
        assert!(gmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(8)));
        assert!(gmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(384)));

        // 2. `rime.grouped_tgmm` on B300 with `M_tok=16384, N=128, K=128, G=4` (`GatheredSteps`):
        //    v0.1.6 reduces Split-K partials in-kernel via `red.global.add.f32` directly into
        //    `dW[G, N, K]` (`[4, 128, 128]`):
        //    - F32 `!accumulate` -> a split for each step with `zeroed_ret_indices = [0]` and no aliases;
        //    - F32 `accumulate=true` (even with `has_inplace_accumulator=false`) -> the same splits with
        //      required in-place alias `ret 0 -> operand 4` and `zeroed_ret_indices = []`;
        //    - F32 `requested_splits=1` -> `sp1` deterministic overwrite (`zeroed_ret_indices = []`);
        //    - BF16 -> `sp1` overwrite directly into `[4, 128, 128]`.
        let tgmm_ops = vec![
            tensor(Dtype::Bf16, &[16_384, 128], false), // dY [M_tok, N]
            tensor(Dtype::Bf16, &[8_192, 128], false),  // X [M_src, K]
            tensor(Dtype::S32, &[5], false),            // offsets [G + 1] -> G = 4 via SubArgDim
            tensor(Dtype::S32, &[16_384], false),       // gather_indices [M_tok]
        ];
        let (tgmm_f32_plan, tgmm_f32) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            tgmm_ops.clone(),
            vec![tensor(Dtype::F32, &[4, 128, 128], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_steps".into())),
                ("requested_splits".into(), AttrValue::I64(32)),
            ],
            false,
        );
        let dec_tgmm_f32 = Stage4GemmPlan::decode(&tgmm_f32_plan.backend_config).unwrap();
        assert_eq!(dec_tgmm_f32.req.gather_mode, GemmGatherMode::GatheredSteps);
        assert_eq!(dec_tgmm_f32.req.output_dtype, GemmOutputDType::F32);
        assert_eq!(dec_tgmm_f32.plan_kernel().unwrap().launch_plan.unwrap().splits, 32);
        assert!(tgmm_f32.entry_symbol.starts_with("rime_tgmm_bf16_"));
        assert!(tgmm_f32_plan.output_aliases.is_empty());
        assert_eq!(tgmm_f32.zeroed_output_indices, vec![0]);
        assert!(tgmm_f32.arg_bindings.contains(&KernelArgBinding::ScalarU32(4)));
        assert!(tgmm_f32.arg_bindings.contains(&KernelArgBinding::ScalarU32(16_384)));
        assert!(tgmm_f32.arg_bindings.contains(&KernelArgBinding::ScalarU32(8_192)));

        let mut alias_ops = tgmm_ops.clone();
        alias_ops.push(tensor(Dtype::F32, &[4, 128, 128], false));
        let (tgmm_acc_plan, tgmm_acc) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            alias_ops,
            vec![tensor(Dtype::F32, &[4, 128, 128], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_steps".into())),
                ("accumulate".into(), AttrValue::Bool(true)),
                ("requested_splits".into(), AttrValue::I64(32)),
            ],
            false,
        );
        assert!(tgmm_acc.entry_symbol.starts_with("rime_tgmm_bf16_"));
        assert_eq!(
            tgmm_acc_plan.output_aliases,
            vec![OutputAlias { result_index: 0, operand_index: 4 }]
        );
        assert!(tgmm_acc.zeroed_output_indices.is_empty());

        let (tgmm_det_plan, tgmm_det) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            tgmm_ops.clone(),
            vec![tensor(Dtype::F32, &[4, 128, 128], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_steps".into())),
                ("requested_splits".into(), AttrValue::I64(1)),
            ],
            false,
        );
        let dec_tgmm_det = Stage4GemmPlan::decode(&tgmm_det_plan.backend_config).unwrap();
        assert_eq!(dec_tgmm_det.req.gather_mode, GemmGatherMode::GatheredSteps);
        assert_eq!(dec_tgmm_det.plan_kernel().unwrap().launch_plan.unwrap().splits, 1);
        assert!(tgmm_det.entry_symbol.starts_with("rime_tgmm_bf16_"));
        assert_ne!(tgmm_det.entry_symbol, tgmm_f32.entry_symbol);
        assert!(tgmm_det.zeroed_output_indices.is_empty());
        assert_eq!(dec_tgmm_det.encode().unwrap(), tgmm_det_plan.backend_config);

        // Its tokens gathered too (`gathered_both`, row 20075): the call's rows its token table's 16384 entries
        // into dY's own 6000 rows, X's steps by their own table into its 8192.
        let both_ops = vec![
            tensor(Dtype::Bf16, &[6_000, 128], false),  // dY's own rows [M_a, N]
            tensor(Dtype::Bf16, &[8_192, 128], false),  // X [M_src, K]
            tensor(Dtype::S32, &[5], false),            // offsets [G + 1]
            tensor(Dtype::S32, &[16_384], false),       // token table [M_tok]
            tensor(Dtype::S32, &[16_384], false),       // step table [M_tok]
        ];
        let (tgmm_both_plan, tgmm_both) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            both_ops,
            vec![tensor(Dtype::F32, &[4, 128, 128], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_both".into())),
                ("requested_splits".into(), AttrValue::I64(1)),
            ],
            false,
        );
        let dec_tgmm_both = Stage4GemmPlan::decode(&tgmm_both_plan.backend_config).unwrap();
        assert_eq!(dec_tgmm_both.req.gather_mode, GemmGatherMode::GatheredBoth);
        assert_eq!(dec_tgmm_both.plan_kernel().unwrap().launch_plan.unwrap().splits, 1);
        assert!(tgmm_both.entry_symbol.starts_with("rime_tgmm_bf16_"), "{}", tgmm_both.entry_symbol);
        assert_ne!(tgmm_both.entry_symbol, tgmm_det.entry_symbol);
        for rows in [16_384, 6_000, 8_192] {
            assert!(tgmm_both.arg_bindings.contains(&KernelArgBinding::ScalarU32(rows)), "{rows}");
        }

        // BF16 `requested_splits=1` -> single-launch `sp1` overwrite directly into `[4, 128, 128]`;
        // unpinned deep-M BF16 and explicit `requested_splits=4` compile as 2-launch `Sums + Finish`.
        let (tgmm_bf16_plan, tgmm_bf16) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            tgmm_ops.clone(),
            vec![tensor(Dtype::Bf16, &[4, 128, 128], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_steps".into())),
                ("requested_splits".into(), AttrValue::I64(1)),
            ],
            false,
        );
        let dec_tgmm_bf16 = Stage4GemmPlan::decode(&tgmm_bf16_plan.backend_config).unwrap();
        assert_eq!(dec_tgmm_bf16.req.output_dtype, GemmOutputDType::Bf16);
        assert_eq!(dec_tgmm_bf16.req.gather_mode, GemmGatherMode::GatheredSteps);
        assert_eq!(dec_tgmm_bf16.plan_kernel().unwrap().launch_plan.unwrap().splits, 1);
        assert!(tgmm_bf16.entry_symbol.starts_with("rime_tgmm_bf16_"));
        assert_ne!(tgmm_bf16.entry_symbol, tgmm_det.entry_symbol);
        assert!(tgmm_bf16.zeroed_output_indices.is_empty());

        let (_, tgmm_bf16_auto_launches) = plan_and_compile_launches(
            COMPOSITE_GROUPED_TGMM,
            b300,
            tgmm_ops.clone(),
            vec![tensor(Dtype::Bf16, &[4, 128, 128], false)],
            vec![("gather_mode".into(), AttrValue::Str("gathered_steps".into()))],
            false,
        );
        assert_eq!(tgmm_bf16_auto_launches.len(), 2);

        let (tgmm_bf16_sp4_plan, tgmm_bf16_sp4_launches) = plan_and_compile_launches(
            COMPOSITE_GROUPED_TGMM,
            b300,
            tgmm_ops.clone(),
            vec![tensor(Dtype::Bf16, &[4, 128, 128], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_steps".into())),
                ("requested_splits".into(), AttrValue::I64(4)),
            ],
            false,
        );
        let dec_tgmm_bf16_sp4 = Stage4GemmPlan::decode(&tgmm_bf16_sp4_plan.backend_config).unwrap();
        assert_eq!(dec_tgmm_bf16_sp4.req.output_dtype, GemmOutputDType::Bf16);
        assert_eq!(tgmm_bf16_sp4_launches.len(), 2, "multi-split BF16 TGMM compiles as Sums->Finish pair");
        assert!(tgmm_bf16_sp4_launches[0].entry_symbol.starts_with("rime_tgmm_bf16_"));
        assert!(tgmm_bf16_sp4_launches[1].entry_symbol.contains("finish"));

        // Skinny BLOCK_M=16 weight-only MXFP8 grouped_gmm (`scale_mode="mxfp8_w"`).
        let (wmx_plan, wmx) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[32, 256], false),
                tensor(Dtype::F8E4M3Fn, &[8, 256, 256], false),
                tensor(Dtype::S32, &[9], false),
                tensor(Dtype::U8, &[8, 256, 8], false),
                tensor(Dtype::S32, &[32], false),
            ],
            vec![tensor(Dtype::Bf16, &[32, 128], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8_w".into())),
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("round_pre_act".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let dec_wmx = Stage4GemmPlan::decode(&wmx_plan.backend_config).unwrap();
        let wmx_lp = dec_wmx.plan_kernel().unwrap().launch_plan.unwrap();
        assert_eq!(dec_wmx.req.scale_mode, GemmScaleMode::WeightOnlyMxFp8);
        assert_eq!(dec_wmx.req.gather_mode, GemmGatherMode::GatheredRows);
        assert_eq!(dec_wmx.req.epilogue, GemmEpilogue::SwigluPacked);
        assert!(dec_wmx.round_pre_act);
        assert_eq!((wmx_lp.tile_m, wmx_lp.tile_n, wmx_lp.tile_k), (16, 64, 128));
        assert!(wmx.entry_symbol.starts_with("rime_gmm_bf16_"));
        assert_eq!(dec_wmx.encode().unwrap(), wmx_plan.backend_config);

        // Skinny BLOCK_M=16 weight-only NVFP4 grouped_gmm (`scale_mode="nvfp4_w"`).
        let (wnv_plan, wnv) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[32, 256], false),
                tensor(Dtype::U8, &[8, 256, 128], false),
                tensor(Dtype::S32, &[9], false),
                tensor(Dtype::F8E4M3Fn, &[8, 256, 16], false),
                tensor(Dtype::S32, &[32], false),
            ],
            vec![tensor(Dtype::F32, &[32, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4_w".into())),
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("output_dtype".into(), AttrValue::Str("f32".into())),
            ],
            false,
        );
        let dec_wnv = Stage4GemmPlan::decode(&wnv_plan.backend_config).unwrap();
        let wnv_lp = dec_wnv.plan_kernel().unwrap().launch_plan.unwrap();
        assert_eq!(dec_wnv.req.scale_mode, GemmScaleMode::WeightOnlyNvFp4);
        assert_eq!(dec_wnv.req.gather_mode, GemmGatherMode::GatheredRows);
        assert_eq!(dec_wnv.req.epilogue, GemmEpilogue::Plain);
        assert_eq!(dec_wnv.req.output_dtype, GemmOutputDType::F32);
        assert_eq!((wnv_lp.tile_m, wnv_lp.tile_n, wnv_lp.tile_k), (16, 64, 128));
        assert!(wnv.entry_symbol.starts_with("rime_gmm_bf16_"));
        assert_ne!(wnv.entry_symbol, wmx.entry_symbol);
        assert_eq!(dec_wnv.encode().unwrap(), wnv_plan.backend_config);

        // Previously declined small-tile shapes (`2048x256x12 g=1`, `384x512x768 g=3`) are now
        // natively admitted with `[G, N, K]` F32 outputs via in-kernel Split-K reduction.
        for (m_tok, n_dim, k_dim, groups) in [(2048u64, 256u64, 12u64, 1u64), (384, 512, 768, 3)] {
            let (small_plan, small_tgmm) = plan_and_compile(
                COMPOSITE_GROUPED_TGMM,
                b300,
                vec![
                    tensor(Dtype::Bf16, &[m_tok, n_dim], false),
                    tensor(Dtype::Bf16, &[m_tok, k_dim], false),
                    tensor(Dtype::S32, &[groups + 1], false),
                ],
                vec![tensor(Dtype::F32, &[groups, n_dim, k_dim], false)],
                Vec::new(),
                false,
            );
            let dec_small = Stage4GemmPlan::decode(&small_plan.backend_config).unwrap();
            assert_eq!(dec_small.req.output_dtype, GemmOutputDType::F32);
            assert!(dec_small.plan_kernel().unwrap().launch_plan.unwrap().splits >= 1);
            assert!(small_tgmm.entry_symbol.starts_with("rime_tgmm_bf16_"));
        }

        // Reject legacy `[splits * G, N, K]` return shape `[32, 128, 128]`.
        let oversized = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_TGMM.into(),
            composite_version: 1,
            target: b300,
            operands: tgmm_ops,
            results: vec![tensor(Dtype::F32, &[32, 128, 128], false)],
            attrs: vec![("gather_mode".into(), AttrValue::Str("gathered_steps".into()))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&oversized).unwrap(), PlanOutcome::Declined(_)));

        // Raw U8 two-result pair disambiguates MXFP8 (`[M, N]`) vs packed NVFP4 (`[M, N/2]`),
        // declining cleanly on unrecognized widths rather than misclassifying MXFP8 as NVFP4.
        let (u8_mxfp8_plan, u8_mxfp8_launches) = plan_and_compile_launches(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            vec![
                tensor(Dtype::U8, &[256, 256], false),
                tensor(Dtype::U8, &[256, 8], false),
            ],
            Vec::new(),
            false,
        );
        assert!(!u8_mxfp8_launches.is_empty());
        assert_eq!(
            Stage4GemmPlan::decode(&u8_mxfp8_plan.backend_config)
                .unwrap()
                .req
                .output_dtype,
            GemmOutputDType::MxFp8
        );
        let bad_u8 = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            results: vec![
                tensor(Dtype::U8, &[256, 64], false),
                tensor(Dtype::U8, &[256, 8], false),
            ],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_u8).unwrap(), PlanOutcome::Declined(_)));
    }

    #[test]
    fn stage4_splitk_gemv_and_linear_ce_roundtrip() {
        let b300 = target(10, 3, true, 232_448, 148, 8);

        // 1. Dense Split-K GEMV (`splits=1` fused GeGLU + round_pre_act + PDL).
        let (gemv1_plan, gemv1) = plan_and_compile(
            COMPOSITE_SPLITK_GEMV,
            b300,
            vec![
                tensor(Dtype::Bf16, &[4, 1024], false),
                tensor(Dtype::Bf16, &[512, 1024], false),
            ],
            vec![tensor(Dtype::Bf16, &[4, 256], false)],
            vec![
                ("epilogue".into(), AttrValue::Str("geglu_packed".into())),
                ("round_pre_act".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert!(gemv1.use_pdl);
        // On the tensor cores: a gated pair's 32 output columns a block (64 of W's rows), its 4 rows one block of 16.
        assert_eq!(gemv1.grid_dims, [8, 1, 1]);
        assert_eq!(
            Stage4GemmPlan::decode(&gemv1_plan.backend_config)
                .unwrap()
                .encode()
                .unwrap(),
            gemv1_plan.backend_config
        );

        // 2. Routed Split-K GEMV (`splits=4`, SwiGLU) -> Split-K GEMV merge (`round_pre_act`).
        let (_, gemv4) = plan_and_compile(
            COMPOSITE_SPLITK_GEMV,
            b300,
            vec![
                tensor(Dtype::Bf16, &[4, 1024], false),
                tensor(Dtype::Bf16, &[8, 512, 1024], false),
                tensor(Dtype::S32, &[8], false),
            ],
            vec![tensor(Dtype::F32, &[8, 4, 2, 256], false)],
            vec![("epilogue".into(), AttrValue::Str("swiglu_packed".into()))],
            false,
        );
        assert_eq!(gemv4.grid_dims, [16, 8, 4]);
        let (merge_plan, gemv_merge) = plan_and_compile(
            COMPOSITE_SPLITK_GEMV_MERGE,
            b300,
            vec![tensor(Dtype::F32, &[8, 4, 2, 256], false)],
            vec![tensor(Dtype::Bf16, &[8, 256], false)],
            vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("routed".into(), AttrValue::Bool(true)),
                ("round_pre_act".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert!(gemv_merge.use_pdl);
        assert_eq!(
            Stage4GemmPlan::decode(&merge_plan.backend_config)
                .unwrap()
                .encode()
                .unwrap(),
            merge_plan.backend_config
        );

        // 3. Routed experts' W packed as ternary words (2 bits a depth, 256 depths in 16 words), read through its
        //    program times each expert row's scale (`prologue_b`, `prologue_b_packing`), the scales its last
        //    operand; the plan reads back as written.
        let ternary = {
            use rime_ptx::codegen::hooks::{Binary, Bits, Builder, Convert, Index, Kind};
            let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
            let code = b.lane(0).unwrap();
            let one = b.integer(1).unwrap();
            let high = b.bits(Bits::Shr, code, one).unwrap();
            let mixed = b.bits(Bits::Xor, code, high).unwrap();
            let nz = b.bits(Bits::And, mixed, one).unwrap();
            let neg = b.bits(Bits::And, high, nz).unwrap();
            let thirty_one = b.integer(31).unwrap();
            let sign = b.bits(Bits::Shl, neg, thirty_one).unwrap();
            let unit = b.integer(0x3F80_0000).unwrap();
            let magnitude = b.bits(Bits::Mul, nz, unit).unwrap();
            let bits = b.bits(Bits::Or, sign, magnitude).unwrap();
            let value = b.convert(Convert::FromBits, bits).unwrap();
            let scale = b.side(HookDtype::F32, Index { group: true, ..Index::ROW }).unwrap();
            let scaled = b.binary(Binary::Mul, value, scale).unwrap();
            b.output(scaled, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let read_attrs = vec![
            ("prologue_b".into(), AttrValue::Str(ternary.canonical())),
            ("prologue_b_packing".into(), AttrValue::Str("g256 w16 p2.16.0".into())),
        ];
        let (packed_plan, packed) = plan_and_compile(
            COMPOSITE_SPLITK_GEMV,
            b300,
            vec![
                tensor(Dtype::Bf16, &[4, 1024], false),
                tensor(Dtype::U32, &[8, 512, 64], false),
                tensor(Dtype::S32, &[8], false),
                tensor(Dtype::F32, &[8, 512], false),
            ],
            vec![tensor(Dtype::F32, &[8, 512], false)],
            read_attrs.clone(),
            false,
        );
        assert_eq!(packed.grid_dims, [32, 8, 1]);
        let decoded = Stage4GemmPlan::decode(&packed_plan.backend_config).unwrap();
        assert!(matches!(decoded.hooks.b, Some((Stored::Packed(_), _))));
        assert_eq!(decoded.encode().unwrap(), packed_plan.backend_config);
        // W's words over a K its group does not divide is declined, as XLA's own product then runs.
        let declined = plan_region(&RegionPlanRequest {
            composite_name: COMPOSITE_SPLITK_GEMV.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 1000], false),
                tensor(Dtype::U32, &[8, 512, 64], false),
                tensor(Dtype::S32, &[8], false),
                tensor(Dtype::F32, &[8, 512], false),
            ],
            results: vec![tensor(Dtype::F32, &[8, 512], false)],
            attrs: read_attrs,
            has_inplace_accumulator: false,
        })
        .unwrap();
        assert!(matches!(declined, PlanOutcome::Declined(_)), "{declined:?}");

        // 4. Vocab-tiled fused Linear-CE forward (B300 TMA + bias + round_logits + emit_best)
        //    chained into Linear-CE merge (`vocab_size = 4096` -> Fixed `p_v = 4096`).
        let (lce_plan, lce_compiled) = plan_and_compile_emitted(
            COMPOSITE_LINEAR_CE,
            b300,
            vec![
                tensor(Dtype::Bf16, &[128, 256], false),
                tensor(Dtype::Bf16, &[4096, 256], false),
                tensor(Dtype::S32, &[128], false),
                tensor(Dtype::F32, &[4096], false),
            ],
            vec![
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::S32, &[32, 128], false),
            ],
            vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("round_logits".into(), AttrValue::Bool(true)),
                ("emit_best".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let lce = &lce_compiled.response.launches[0];
        assert_eq!(lce.tma_descriptors.len(), 2);
        assert_eq!(
            Stage4GemmPlan::decode(&lce_plan.backend_config)
                .unwrap()
                .encode()
                .unwrap(),
            lce_plan.backend_config
        );

        let (lce_m_plan, lce_m_compiled) = plan_and_compile_emitted(
            COMPOSITE_LINEAR_CE_MERGE,
            b300,
            vec![
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::S32, &[32, 128], false),
                tensor(Dtype::S32, &[128], false),
            ],
            vec![
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::S32, &[128], false),
            ],
            vec![
                ("vocab_size".into(), AttrValue::I64(4096)),
                ("emit_best".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let lce_m = &lce_m_compiled.response.launches[0];
        assert!(lce_m.use_pdl);
        assert_eq!(lce_m.arg_bindings.last(), Some(&KernelArgBinding::ScalarU32(4096)));
        assert_eq!(
            Stage4GemmPlan::decode(&lce_m_plan.backend_config)
                .unwrap()
                .encode()
                .unwrap(),
            lce_m_plan.backend_config
        );

        // 4. Dense `SplitKGemv` (`splits=1`) in-place accumulation aliasing (`ret 0 -> op 2`)
        //    vs multi-split `SplitKGemv` rejecting `accumulate=true` / non-paired epilogue.
        let (gemv_acc_plan, gemv_acc) = plan_and_compile(
            COMPOSITE_SPLITK_GEMV,
            b300,
            vec![
                tensor(Dtype::Bf16, &[4, 1024], false),
                tensor(Dtype::Bf16, &[256, 1024], false),
                tensor(Dtype::Bf16, &[4, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[4, 256], false)],
            vec![("accumulate".into(), AttrValue::Bool(true))],
            true,
        );
        assert_eq!(
            gemv_acc_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }]
        );
        assert!(gemv_acc.arg_bindings.contains(&KernelArgBinding::Operand(2)));

        let bad_multi_acc = RegionPlanRequest {
            composite_name: COMPOSITE_SPLITK_GEMV.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 1024], false),
                tensor(Dtype::Bf16, &[256, 1024], false),
            ],
            results: vec![tensor(Dtype::F32, &[4, 4, 256], false)],
            attrs: vec![("accumulate".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_multi_acc).unwrap(), PlanOutcome::Declined(_)));

        // 5. Routed `SplitKGemvMerge` with `epilogue="bias"`, distinct `M=12` vs `G=8`, and
        //    in-place accumulate (`op 0=partials, op 1=routes, op 2=bias, op 3=acc_in -> alias
        //    ret 0 -> op 3`) binds `p_groups = ScalarU32(8)` directly from `bias.dims[0]`.
        let (rbias_plan, rbias) = plan_and_compile(
            COMPOSITE_SPLITK_GEMV_MERGE,
            b300,
            vec![
                tensor(Dtype::F32, &[12, 4, 256], false),
                tensor(Dtype::S32, &[12], false),
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::Bf16, &[12, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[12, 256], false)],
            vec![
                ("epilogue".into(), AttrValue::Str("bias".into())),
                ("routed".into(), AttrValue::Bool(true)),
                ("groups".into(), AttrValue::I64(8)),
                ("accumulate".into(), AttrValue::Bool(true)),
            ],
            true,
        );
        assert_eq!(
            rbias_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 3,
            }]
        );
        assert_eq!(
            rbias.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Operand(1),
                KernelArgBinding::Operand(2),
                KernelArgBinding::Operand(3),
                KernelArgBinding::Result(0),
                KernelArgBinding::ScalarU32(12),
                KernelArgBinding::ScalarU32(256),
                KernelArgBinding::ScalarU32(8),
            ]
        );

        // Non-multiple routed `routes[9]` on `X[4, 1024]` is rejected cleanly by
        // `DimConstraint::MultipleOfArgDim { arg: 0, dim: 0 }`.
        let bad_routes_mult = RegionPlanRequest {
            composite_name: COMPOSITE_SPLITK_GEMV.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 1024], false),
                tensor(Dtype::Bf16, &[8, 256, 1024], false),
                tensor(Dtype::S32, &[9], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[9, 256], false)],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_routes_mult).unwrap(), PlanOutcome::Declined(_)));

        // 6. Contract & wire rejections: contradictory routed/gather_mode, unpaired round_pre_act,
        //    zero vocab_size, and corrupted `RXG4` merge plan with requested_splits=0.
        let bad_contradict = RegionPlanRequest {
            composite_name: COMPOSITE_SPLITK_GEMV_MERGE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::F32, &[8, 4, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[8, 256], false)],
            attrs: vec![
                ("routed".into(), AttrValue::Bool(false)),
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_contradict).unwrap(), PlanOutcome::Declined(_)));

        let bad_rpa = RegionPlanRequest {
            composite_name: COMPOSITE_SPLITK_GEMV_MERGE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::F32, &[8, 4, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[8, 256], false)],
            attrs: vec![("round_pre_act".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_rpa).unwrap(), PlanOutcome::Declined(_)));

        let bad_vocab = RegionPlanRequest {
            composite_name: COMPOSITE_LINEAR_CE_MERGE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::S32, &[128], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
            ],
            attrs: vec![("vocab_size".into(), AttrValue::I64(0))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_vocab).unwrap(), PlanOutcome::Declined(_)));

        let mut bad_wire = merge_plan.backend_config.clone();
        let len = bad_wire.len();
        bad_wire[len - 4..].copy_from_slice(&0u32.to_le_bytes());
        assert!(Stage4GemmPlan::decode(&bad_wire).is_err());

        // 7. LinearCe & LinearCeMerge `accurate=true` disables FTZ in typed PTX instructions and
        //    round-trips through RXG4, plus strict RXG4 decode validation of unowned fields.
        use rime_ptx::codegen::inst::{PtxInst, ScalarOp};
        let has_op = |compiled: &crate::compile::CompiledKernel, want: ScalarOp| {
            emitted_insts(compiled)
                .into_iter()
                .any(|inst| matches!(inst, PtxInst::Scalar { op, .. } if *op == want))
        };
        let (lce_acc_plan, lce_acc_compiled) = plan_and_compile_emitted(
            COMPOSITE_LINEAR_CE,
            b300,
            vec![
                tensor(Dtype::Bf16, &[128, 256], false),
                tensor(Dtype::Bf16, &[4096, 256], false),
                tensor(Dtype::S32, &[128], false),
            ],
            vec![
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
            ],
            vec![("accurate".into(), AttrValue::Bool(true))],
            false,
        );
        assert!(has_op(&lce_compiled, ScalarOp::Ex2FtzF32), "default LinearCe uses fast FTZ ex2");
        assert!(
            has_op(&lce_acc_compiled, ScalarOp::Ex2F32) && !has_op(&lce_acc_compiled, ScalarOp::Ex2FtzF32),
            "accurate LinearCe must emit non-FTZ ex2 and zero FTZ ex2"
        );
        assert_ne!(lce_acc_plan.backend_config, lce_plan.backend_config);
        let decoded_lce_acc = Stage4GemmPlan::decode(&lce_acc_plan.backend_config).unwrap();
        assert!(decoded_lce_acc.req.accurate);
        assert_eq!(decoded_lce_acc.encode().unwrap(), lce_acc_plan.backend_config);

        let (lce_m_acc_plan, lce_m_acc_compiled) = plan_and_compile_emitted(
            COMPOSITE_LINEAR_CE_MERGE,
            b300,
            vec![
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::F32, &[32, 128], false),
                tensor(Dtype::S32, &[128], false),
            ],
            vec![
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
            ],
            vec![
                ("vocab_size".into(), AttrValue::I64(4096)),
                ("accurate".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert!(
            has_op(&lce_m_compiled, ScalarOp::Ex2FtzF32) && has_op(&lce_m_compiled, ScalarOp::Lg2FtzF32),
            "default LinearCeMerge uses fast FTZ ex2 and lg2"
        );
        assert!(
            has_op(&lce_m_acc_compiled, ScalarOp::Ex2F32)
                && !has_op(&lce_m_acc_compiled, ScalarOp::Ex2FtzF32)
                && has_op(&lce_m_acc_compiled, ScalarOp::Lg2F32)
                && !has_op(&lce_m_acc_compiled, ScalarOp::Lg2FtzF32),
            "accurate LinearCeMerge must emit both non-FTZ ex2 and non-FTZ lg2 with zero FTZ ops"
        );
        let decoded_lce_m_acc = Stage4GemmPlan::decode(&lce_m_acc_plan.backend_config).unwrap();
        assert!(decoded_lce_m_acc.req.accurate);
        assert_eq!(decoded_lce_m_acc.encode().unwrap(), lce_m_acc_plan.backend_config);

        let decoded_merge = Stage4GemmPlan::decode(&merge_plan.backend_config).unwrap();
        let mut bad_tm = decoded_merge.clone();
        bad_tm.req.requested_tile_m = 64;
        assert!(bad_tm.encode().is_err());

        let mut bad_stages = decoded_merge;
        bad_stages.req.requested_stages = 3;
        assert!(bad_stages.encode().is_err());

        let mut bad_lce_merge_bias = Stage4GemmPlan::decode(&lce_m_plan.backend_config).unwrap();
        bad_lce_merge_bias.req.epilogue = GemmEpilogue::Bias;
        assert!(bad_lce_merge_bias.encode().is_err());

        // `keep_oob_logsumexp=true` accepted on LinearCeMerge, rejected on LinearCe forward & Dense.
        let (lce_oob_plan, lce_oob) = plan_and_compile(
            COMPOSITE_LINEAR_CE_MERGE,
            b300,
            vec![
                tensor(Dtype::F32, &[16, 128], false),
                tensor(Dtype::F32, &[16, 128], false),
                tensor(Dtype::F32, &[16, 128], false),
                tensor(Dtype::F32, &[16, 128], false),
                tensor(Dtype::S32, &[128], false),
            ],
            vec![
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
                tensor(Dtype::F32, &[128], false),
            ],
            vec![
                ("vocab_size".into(), AttrValue::I64(2048)),
                ("keep_oob_logsumexp".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert_ne!(lce_oob.entry_symbol, lce_m.entry_symbol);
        let dec_oob = Stage4GemmPlan::decode(&lce_oob_plan.backend_config).unwrap();
        assert!(dec_oob.keep_oob_logsumexp);
        assert_eq!(dec_oob.encode().unwrap(), lce_oob_plan.backend_config);
        let mut bad_lce_fwd_oob = Stage4GemmPlan::decode(&lce_plan.backend_config).unwrap();
        bad_lce_fwd_oob.keep_oob_logsumexp = true;
        assert!(bad_lce_fwd_oob.encode().is_err());
        // Raw-wire rejection: v0.1.4 dense blob with keep_oob_logsumexp=1 trailer fails decode.
        let mut raw_lce_fwd_oob = lce_plan.backend_config.clone();
        raw_lce_fwd_oob.extend_from_slice(&[0u8, 0u8, 1u8]);
        assert!(Stage4GemmPlan::decode(&raw_lce_fwd_oob).is_err());
        // Non-canonical all-zero 3-byte trailer fails decode.
        let mut raw_zero_trailer = lce_plan.backend_config.clone();
        raw_zero_trailer.extend_from_slice(&[0u8, 0u8, 0u8]);
        assert!(Stage4GemmPlan::decode(&raw_zero_trailer).is_err());

        // `b_layout="kn"` (zero-copy N-minor `B[K, N]` / `W[G, K, N]`) on `rime.gemm` and
        // `rime.grouped_gmm`, including wire round-trip and negative rejections; a depth of four steps, taken whole.
        let (kn_plan, kn_comp) = plan_and_compile_standalone(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[512, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[512, 256], false)],
            vec![("b_layout".into(), AttrValue::Str("kn".into()))],
            false,
        );
        assert_eq!(kn_comp.tma_descriptors.len(), 3);
        assert!(kn_comp.tma_descriptors[2].is_result);
        let dec_kn = Stage4GemmPlan::decode(&kn_plan.backend_config).unwrap();
        assert!(dec_kn.b_kn && dec_kn.req.n == 256 && dec_kn.req.k == 256);
        assert_eq!(dec_kn.encode().unwrap(), kn_plan.backend_config);

        // v0.1.4 wire compatibility: default `b_kn=false`, `epilogue_scales=0`, `keep_oob=false`
        // omits the 3-byte trailer cleanly (exact v0.1.4 byte length).
        let (dense_v4_plan, _) = plan_and_compile_standalone(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[512, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[512, 256], false)],
            Vec::new(),
            false,
        );
        assert_eq!(kn_plan.backend_config.len(), dense_v4_plan.backend_config.len() + 3);
        let mut bad_dense_oob = Stage4GemmPlan::decode(&dense_v4_plan.backend_config).unwrap();
        bad_dense_oob.keep_oob_logsumexp = true;
        assert!(bad_dense_oob.encode().is_err());

        // Dense Split-K (`128x128x16384` on B300):
        // - explicit `requested_splits=4` and automatic non-deterministic `F32` use single-launch
        //   hardware TMA bulk atomic reduction (`zeroed_output_indices == [0]`);
        // - `deterministic=true` `F32` and automatic `Bf16` output use 2-launch zero-memset ordered
        //   `SplitPair` (`len() == 2`, `zeroed_scratch_regions.is_empty()`).
        let (_, splitk_atomic) = plan_and_compile_standalone(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[128, 16384], false),
                tensor(Dtype::Bf16, &[128, 16384], false),
            ],
            vec![tensor(Dtype::F32, &[128, 128], false)],
            vec![("requested_splits".into(), AttrValue::I64(4))],
            false,
        );
        assert_eq!(splitk_atomic.zeroed_output_indices, vec![0]);

        let (_, splitk_f32_auto) = plan_and_compile_standalone(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[128, 16384], false),
                tensor(Dtype::Bf16, &[128, 16384], false),
            ],
            vec![tensor(Dtype::F32, &[128, 128], false)],
            Vec::new(),
            false,
        );
        assert_eq!(splitk_f32_auto.zeroed_output_indices, vec![0]);

        for (out_dt, attrs) in [
            (Dtype::F32, vec![("deterministic".into(), AttrValue::Bool(true))]),
            (Dtype::Bf16, vec![("output_dtype".into(), AttrValue::Str("bf16".into()))]),
        ] {
            let (_, splitk_ord) = plan_and_compile_launches_standalone(
                COMPOSITE_STAGE4_GEMM,
                b300,
                vec![
                    tensor(Dtype::Bf16, &[128, 16384], false),
                    tensor(Dtype::Bf16, &[128, 16384], false),
                ],
                vec![tensor(out_dt, &[128, 128], false)],
                attrs,
                false,
            );
            assert_eq!(splitk_ord.len(), 2);
            assert!(splitk_ord[0].zeroed_scratch_regions.is_empty());
        }

        // TMA cannot load an N-minor B of 17 columns. It is staged beside A, which TMA loads:
        // with `uses_clc=true` (1 launch, no memset), without (`uses_clc=false`, non-det F32
        // split-K populating `zeroed_output_indices == [0]`), and with `deterministic=true`
        // (2-launch zero-memset ordered partial-plane `SplitPair`).
        let kn17_ops = vec![
            tensor(Dtype::Bf16, &[128, 16384], false),
            tensor(Dtype::Bf16, &[16384, 17], false),
        ];
        let kn17_out = vec![tensor(Dtype::F32, &[128, 17], false)];
        let kn17_attrs = |clc: bool| {
            vec![
                ("b_layout".into(), AttrValue::Str("kn".into())),
                ("uses_clc".into(), AttrValue::Bool(clc)),
            ]
        };
        for (uses_clc, zeroed) in [(true, vec![]), (false, vec![0])] {
            let (_, kn17) = plan_and_compile_standalone(
                COMPOSITE_STAGE4_GEMM,
                b300,
                kn17_ops.clone(),
                kn17_out.clone(),
                kn17_attrs(uses_clc),
                false,
            );
            assert_eq!(kn17.tma_descriptors.len(), 1);
            assert_eq!(kn17.zeroed_output_indices, zeroed);
        }

        let mut kn17_det_attrs = kn17_attrs(false);
        kn17_det_attrs.push(("deterministic".into(), AttrValue::Bool(true)));
        let (_, kn17_det) = plan_and_compile_launches_standalone(
            COMPOSITE_STAGE4_GEMM,
            b300,
            kn17_ops,
            kn17_out,
            kn17_det_attrs,
            false,
        );
        assert_eq!(kn17_det.len(), 2);
        assert_eq!(kn17_det[0].tma_descriptors.len(), 1);
        assert!(kn17_det[0].zeroed_scratch_regions.is_empty());

        // Packed FP4 KN (`input_dtype="nvfp4", scale_mode="none", b_layout="kn"`) is declined.
        let bad_fp4_kn = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::U8, &[128, 40], false),
                tensor(Dtype::U8, &[40, 64], false),
            ],
            results: vec![tensor(Dtype::F32, &[128, 64], false)],
            attrs: vec![
                ("input_dtype".into(), AttrValue::Str("nvfp4".into())),
                ("b_layout".into(), AttrValue::Str("kn".into())),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_fp4_kn).unwrap(), PlanOutcome::Declined(_)));
        let mut bad_fp4_kn_plan = dec_kn.clone();
        bad_fp4_kn_plan.req.dtype = MmaDType::NvFp4;
        assert!(bad_fp4_kn_plan.encode().is_err());

        let (gmm_kn_plan, gmm_kn_comp) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[256, 512], false),
                tensor(Dtype::Bf16, &[8, 512, 256], false),
                tensor(Dtype::S32, &[9], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 128], false)],
            vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("b_layout".into(), AttrValue::Str("kn".into())),
            ],
            false,
        );
        assert!(gmm_kn_comp.entry_symbol.starts_with("rime_gmm_bf16_"));
        assert_eq!(gmm_kn_comp.tma_descriptors.len(), 2);
        let dec_gkn = Stage4GemmPlan::decode(&gmm_kn_plan.backend_config).unwrap();
        assert!(dec_gkn.b_kn && dec_gkn.req.n == 256 && dec_gkn.req.k == 512);
        assert_eq!(dec_gkn.encode().unwrap(), gmm_kn_plan.backend_config);

        // Reject invalid `b_layout`, block-scaled `b_layout=kn`, and `b_kn` on non-GEMM/GMM wire.
        let bad_layout = build_gemm_plan(
            &RegionPlanRequest {
                composite_name: COMPOSITE_STAGE4_GEMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &[128, 128], false),
                    tensor(Dtype::Bf16, &[128, 128], false),
                ],
                results: vec![tensor(Dtype::Bf16, &[128, 128], false)],
                attrs: vec![("b_layout".into(), AttrValue::Str("nn".into()))],
                has_inplace_accumulator: false,
            },
            TargetSm::Sm103a,
            false,
        )
        .unwrap();
        assert!(bad_layout.is_err());

        let mut bad_bs_kn = dec_kn.clone();
        bad_bs_kn.req.scale_mode = GemmScaleMode::BlockScaledMxFp8;
        assert!(bad_bs_kn.encode().is_err());

        let mut bad_lce_kn = Stage4GemmPlan::decode(&lce_plan.backend_config).unwrap();
        bad_lce_kn.b_kn = true;
        assert!(bad_lce_kn.encode().is_err());

        // Traced device-buffer epilogue scales (`has_a_tensor_scale`, `has_b_tensor_scale`,
        // `has_b_column_scales`, `has_out_tensor_scale_buf`) on NVFP4-output `rime.gemm` + `rime.grouped_gmm`.
        let (sc_plan, sc_launches) = plan_and_compile_launches(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[256], false),
                tensor(Dtype::F32, &[1], false),
            ],
            vec![
                tensor(Dtype::U8, &[256, 64], false),
                tensor(Dtype::U8, &[256, 8], false),
            ],
            vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("output_dtype".into(), AttrValue::Str("nvfp4".into())),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
                ("has_out_tensor_scale_buf".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let (store, sums) = sc_launches.split_last().unwrap();
        for i in 2..6 {
            let scale = KernelArgBinding::Operand(i);
            assert!(store.arg_bindings.contains(&scale));
            assert!(sums.iter().all(|s| !s.arg_bindings.contains(&scale)));
        }
        assert!(store.arg_bindings.contains(&KernelArgBinding::Result(1)));
        let dec_sc = Stage4GemmPlan::decode(&sc_plan.backend_config).unwrap();
        assert_eq!(dec_sc.epilogue_scales.to_mask(), 0x0F);
        assert!(dec_sc.out_tensor_scale_bits.is_none());
        assert_eq!(dec_sc.encode().unwrap(), sc_plan.backend_config);

        // Mutually exclusive `out_tensor_scale` static attr + `has_out_tensor_scale_buf=true` rejected.
        let mut bad_both = dec_sc.clone();
        bad_both.out_tensor_scale_bits = Some(0.5f32.to_bits());
        assert!(bad_both.encode().is_err());

        // Grouped `gmm` with `b_layout="kn"` + traced device scales `[1], [1], [G, N]`.
        let (gsc_plan, gsc_comp) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[4, 256, 256], false),
                tensor(Dtype::S32, &[5], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[4, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 128], false)],
            vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("b_layout".into(), AttrValue::Str("kn".into())),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert!(gsc_comp.entry_symbol.starts_with("rime_gmm_bf16_"));
        assert_ne!(gsc_comp.entry_symbol, gmm_kn_comp.entry_symbol);
        let dec_gsc = Stage4GemmPlan::decode(&gsc_plan.backend_config).unwrap();
        assert_eq!(dec_gsc.epilogue_scales.to_mask(), 0x07);
        assert_eq!(dec_gsc.encode().unwrap(), gsc_plan.backend_config);

        // v0.1.6: Dense MXFP8 with rank-4 tiled input scales, GroupedGmm MXFP8/NVFP4 with rank-4/5
        // tiled input scales + epilogue scales, and GroupedTgmm MXFP8/NVFP4 with rank-4 tiled input scales.
        let (mx_ti_plan, mx_ti_comp) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::U8, &[2, 2, 32, 16], false),
                tensor(Dtype::U8, &[2, 2, 32, 16], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let dec_mx_ti = Stage4GemmPlan::decode(&mx_ti_plan.backend_config).unwrap();
        assert!(dec_mx_ti.input_tiled_scales && !dec_mx_ti.req.tiled_scales);
        assert_eq!(dec_mx_ti.encode().unwrap(), mx_ti_plan.backend_config);
        assert!(mx_ti_comp.entry_symbol.starts_with("rime_gemm_f8e4m3_"));

        let (gmm_mx_plan, gmm_mx_comp) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F8E4M3Fn, &[4, 256, 256], false),
                tensor(Dtype::S32, &[5], false),
                tensor(Dtype::U8, &[2, 2, 32, 16], false),
                tensor(Dtype::U8, &[4, 2, 2, 32, 16], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[4, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 128], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("round_pre_act".into(), AttrValue::Bool(true)),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let dec_gmm_mx = Stage4GemmPlan::decode(&gmm_mx_plan.backend_config).unwrap();
        assert!(
            dec_gmm_mx.input_tiled_scales
                && dec_gmm_mx.round_pre_act
                && dec_gmm_mx.epilogue_scales.to_mask() == 0x07
        );
        assert_eq!(dec_gmm_mx.encode().unwrap(), gmm_mx_plan.backend_config);
        assert!(gmm_mx_comp.entry_symbol.starts_with("rime_gmm_f8e4m3_"));

        // Dense `round_pre_act=true` on `swiglu_packed` + rejection on `plain`.
        let (rpa_plan, rpa_comp) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[128, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[128, 128], false)],
            vec![
                ("epilogue".into(), AttrValue::Str("swiglu_packed".into())),
                ("round_pre_act".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert!(rpa_comp.entry_symbol.starts_with("rime_gemm_bf16_"));
        let dec_rpa = Stage4GemmPlan::decode(&rpa_plan.backend_config).unwrap();
        assert!(dec_rpa.round_pre_act);
        assert_eq!(dec_rpa.encode().unwrap(), rpa_plan.backend_config);

        // Per-operand tiled weight scales (`b_tiled_scales`): rank-2 flat X_scales + rank-5 tiled
        // W_scales inferred automatically with zero new wire attrs, round-tripping cleanly (for
        // both `b_parts=1` and `b_parts=2`) and emitting 2D TMA X + 3D TMA W(s).
        let (bts_plan, bts_comp) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::U8, &[512, 1152], false),
                tensor(Dtype::U8, &[128, 2304, 1152], false),
                tensor(Dtype::S32, &[129], false),
                tensor(Dtype::F8E4M3Fn, &[512, 144], false),
                tensor(Dtype::F8E4M3Fn, &[128, 18, 36, 32, 16], false),
            ],
            vec![tensor(Dtype::Bf16, &[512, 2304], false)],
            vec![("scale_mode".into(), AttrValue::Str("nvfp4".into()))],
            false,
        );
        let dec_bts = Stage4GemmPlan::decode(&bts_plan.backend_config).unwrap();
        assert!(!dec_bts.input_tiled_scales && dec_bts.b_tiled_scales);
        assert_eq!(dec_bts.encode().unwrap(), bts_plan.backend_config);
        assert!(bts_comp.entry_symbol.starts_with("rime_gmm_nvfp4_"));
        assert_eq!(bts_comp.tma_descriptors.len(), 2, "ungathered NVFP4 W-as-A uses 2D TMA X + 3D TMA W");
        let (bts_p2_plan, bts_p2_comp) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::U8, &[512, 1024], false),
                tensor(Dtype::U8, &[128, 512, 1024], false),
                tensor(Dtype::U8, &[128, 512, 1024], false),
                tensor(Dtype::S32, &[129], false),
                tensor(Dtype::F8E4M3Fn, &[512, 128], false),
                tensor(Dtype::F8E4M3Fn, &[128, 4, 32, 32, 16], false),
                tensor(Dtype::F8E4M3Fn, &[128, 4, 32, 32, 16], false),
            ],
            vec![tensor(Dtype::Bf16, &[512, 1024], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("b_parts".into(), AttrValue::I64(2)),
            ],
            false,
        );
        let dec_bts_p2 = Stage4GemmPlan::decode(&bts_p2_plan.backend_config).unwrap();
        assert_eq!(dec_bts_p2.b_parts, 2);
        assert!(!dec_bts_p2.input_tiled_scales && dec_bts_p2.b_tiled_scales);
        assert_eq!(dec_bts_p2.encode().unwrap(), bts_p2_plan.backend_config);
        assert_eq!(bts_p2_comp.tma_descriptors.len(), 3, "ungathered b_parts=2 NVFP4 W-as-A uses 2D TMA X + 2x 3D TMA W");
        let bad_plain_rpa = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[128, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[128, 256], false)],
            attrs: vec![("round_pre_act".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_plain_rpa).unwrap(), PlanOutcome::Declined(_)));

        let (tgmm_nv_plan, tgmm_nv_comp) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            vec![
                tensor(Dtype::U8, &[256, 256], false),
                tensor(Dtype::U8, &[256, 256], false),
                tensor(Dtype::S32, &[5], false),
                tensor(Dtype::U8, &[2, 8, 32, 16], false),
                tensor(Dtype::U8, &[2, 8, 32, 16], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::F32, &[4, 256], false),
            ],
            vec![tensor(Dtype::F32, &[4, 256, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("has_a_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_tensor_scale".into(), AttrValue::Bool(true)),
                ("has_b_column_scales".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let dec_tgmm_nv = Stage4GemmPlan::decode(&tgmm_nv_plan.backend_config).unwrap();
        assert!(dec_tgmm_nv.input_tiled_scales && dec_tgmm_nv.req.m == 512);
        assert_eq!(dec_tgmm_nv.encode().unwrap(), tgmm_nv_plan.backend_config);
        assert!(tgmm_nv_comp.entry_symbol.starts_with("rime_tgmm_nvfp4_"));

        // Native F4E2M1Fn inputs + F8E4M3Fn scales (dense NVFP4) and native F8E8M0Fnu scales (MXFP8 + hook).
        let (nv_native_plan, nv_native_comp) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::F4E2M1Fn, &[256, 512], false),
                tensor(Dtype::F4E2M1Fn, &[256, 512], false),
                tensor(Dtype::F8E4M3Fn, &[2, 8, 32, 16], false),
                tensor(Dtype::F8E4M3Fn, &[2, 8, 32, 16], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        let dec_nv_native = Stage4GemmPlan::decode(&nv_native_plan.backend_config).unwrap();
        assert_eq!(dec_nv_native.req.k, 512);
        assert_eq!(nv_native_comp.tma_descriptors[0].element_byte_width, 1);
        assert_eq!(nv_native_comp.tma_descriptors[0].global_dims[0], 256);

        let (mx_native_plan, _) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F8E8M0Fnu, &[2, 2, 32, 16], false),
                tensor(Dtype::F8E8M0Fnu, &[2, 2, 32, 16], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("mxfp8".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert_eq!(
            Stage4GemmPlan::decode(&mx_native_plan.backend_config).unwrap().req.scale_mode,
            GemmScaleMode::BlockScaledMxFp8
        );

        let mut e8_hook = rime_ptx::codegen::hooks::Builder::new(1);
        let code = e8_hook.lane(0).unwrap();
        let sc = e8_hook
            .side(
                HookDtype::F8E8M0,
                rime_ptx::codegen::hooks::Index {
                    group: true,
                    row: rime_ptx::codegen::hooks::Axis::EACH,
                    col: rime_ptx::codegen::hooks::Axis::Block(32),
                },
            )
            .unwrap();
        let prod = e8_hook
            .binary(rime_ptx::codegen::hooks::Binary::Mul, code, sc)
            .unwrap();
        e8_hook.output(prod, HookDtype::Bf16).unwrap();
        let e8_prog = e8_hook.finish().unwrap().canonical();
        let (_, _) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[128, 256], false),
                tensor(Dtype::F8E4M3Fn, &[4, 256, 256], false),
                tensor(Dtype::S32, &[5], false),
                tensor(Dtype::F8E8M0Fnu, &[4, 256, 8], false),
            ],
            vec![tensor(Dtype::F32, &[128, 256], false)],
            vec![("prologue_b".into(), AttrValue::Str(e8_prog))],
            false,
        );
    }

    #[test]
    fn hooked_tgmm_honors_requested_splits_via_split_finish_pair() {
        let h100 = target(9, 0, true, 232_448, 132, 6);
        let b300 = target(10, 3, true, 228 * 1024, 160, 8);

        // Simple 1-lane epilogue hook scaling each element by 0.5 into bf16.
        let mut hb = rime_ptx::codegen::hooks::Builder::new(1);
        let lane0 = hb.lane(0).unwrap();
        let half = hb.constant(0.5).unwrap();
        let scaled = hb.binary(rime_ptx::codegen::hooks::Binary::Mul, lane0, half).unwrap();
        hb.output(scaled, HookDtype::Bf16).unwrap();
        let hook_prog = hb.finish().unwrap();
        let hook_text = hook_prog.canonical();

        // 1. Single-launch `plan_grouped_tgmm_called` MUST explicitly reject `requested_splits > 1`
        //    with a hook rather than silently overriding `requested_splits` to 1.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let tgmm_spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm90a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 4096,
                n: 256,
                k: 256,
                groups: 4,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 4,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let hooks = Hooks { epilogue: Some(&hook_prog), a: None, b: None };
        assert!(
            plan_grouped_tgmm_called(tgmm_spec, facts, hooks).is_err(),
            "single-launch hooked TGMM must reject explicit requested_splits=4"
        );
        let pair = emit_grouped_tgmm_pair(tgmm_spec, facts, hooks)
            .unwrap()
            .expect("hooked TGMM with requested_splits=4 must emit split pair");
        assert_eq!(pair.scratch_bytes, 4 * 256 * 256 * 4);
        assert_eq!(pair.sums.formal_abi.scratch_specs.len(), 1);
        assert_eq!(pair.finish.formal_abi.scratch_specs.len(), 1);

        // 2. End-to-end Stage 4 XLA plan + compile on H100 and B300 produces a 2-launch split pair
        //    with `splits == 4` and a zeroed FP32 scratch buffer.
        for dev in [h100, b300] {
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_GROUPED_TGMM.to_string(),
                composite_version: 1,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[4096, 256], false),
                    tensor(Dtype::Bf16, &[4096, 256], false),
                    tensor(Dtype::S32, &[5], false),
                ],
                results: vec![tensor(Dtype::Bf16, &[4, 256, 256], false)],
                attrs: vec![
                    ("hook".into(), AttrValue::Str(hook_text.clone())),
                    ("requested_splits".into(), AttrValue::I64(4)),
                ],
                has_inplace_accumulator: false,
            };
            let direct = plan_stage4_gemm_composite_detailed(&req, false, true).unwrap();
            assert_eq!(direct.splits, Some(4), "plan must report requested split count 4");
            let PlanOutcome::Accepted(plan_res) = plan_region(&req).unwrap() else {
                panic!("expected hooked TGMM with requested_splits=4 accepted on {dev:?}: {:?}", direct.outcome);
            };
            assert_eq!(plan_res.scratch_buffers.len(), 1);
            assert_eq!(plan_res.scratch_buffers[0].size_bytes, 4 * 256 * 256 * 4);
            let comp = compile_kernel(&CompileKernelRequest {
                backend_config: plan_res.backend_config,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[4096, 256], true),
                    tensor(Dtype::Bf16, &[4096, 256], true),
                    tensor(Dtype::S32, &[5], true),
                ],
                results: vec![tensor(Dtype::Bf16, &[4, 256, 256], true)],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("hooked TGMM split pair must compile");
            assert_eq!(comp.launches.len(), 2, "must emit sums + finish launches");
        }

        // 3. `prologue_a` (with split-K epilogue pair) and `prologue_b` on `rime.grouped_tgmm`
        //    plan, wire round-trip, and compile cleanly; `prologue_b_packing` declines.
        let pro_prog = {
            let mut pb = rime_ptx::codegen::hooks::Builder::new(1);
            let x = pb.lane(0).unwrap();
            let s = pb
                .side(
                    HookDtype::F32,
                    rime_ptx::codegen::hooks::Index {
                        group: false,
                        row: rime_ptx::codegen::hooks::Axis::EACH,
                        col: rime_ptx::codegen::hooks::Axis::Broadcast,
                    },
                )
                .unwrap();
            let y = pb.binary(rime_ptx::codegen::hooks::Binary::Mul, x, s).unwrap();
            pb.output(y, HookDtype::Bf16).unwrap();
            pb.finish().unwrap().canonical()
        };
        let pro_a_ops = vec![
            tensor(Dtype::Bf16, &[4096, 256], false),
            tensor(Dtype::Bf16, &[4096, 256], false),
            tensor(Dtype::S32, &[5], false),
            tensor(Dtype::F32, &[4096], false),
        ];
        let pro_a_req = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_TGMM.to_string(),
            composite_version: 1,
            target: b300,
            operands: pro_a_ops.clone(),
            results: vec![tensor(Dtype::Bf16, &[4, 256, 256], false)],
            attrs: vec![
                ("hook".into(), AttrValue::Str(hook_text.clone())),
                ("prologue_a".into(), AttrValue::Str(pro_prog.clone())),
                ("requested_splits".into(), AttrValue::I64(4)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(pro_a_plan) = plan_region(&pro_a_req).unwrap() else {
            panic!("expected grouped_tgmm with prologue_a + split-K epilogue hook accepted");
        };
        let pro_a_env = crate::stage4_bridge::decode_scratch_envelope(&pro_a_plan.backend_config)
            .unwrap()
            .expect("split-K hooked TGMM must wrap its plan in a scratch envelope");
        let pro_a_dec = Stage4GemmPlan::decode(pro_a_env.inner_config).unwrap();
        assert!(pro_a_dec.hooks.a.is_some() && pro_a_dec.hooks.epilogue.is_some());
        let pro_a_reencoded = crate::stage4_bridge::encode_scratch_envelope(
            &pro_a_env.scratch_buffers,
            &pro_a_dec.encode().unwrap(),
        )
        .unwrap();
        assert_eq!(pro_a_reencoded, pro_a_plan.backend_config);
        let pro_a_comp = compile_kernel(&CompileKernelRequest {
            backend_config: pro_a_plan.backend_config,
            target: b300,
            operands: pro_a_ops
                .iter()
                .map(|t| tensor(t.dtype, &t.dims, true))
                .collect(),
            results: vec![tensor(Dtype::Bf16, &[4, 256, 256], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("grouped_tgmm with prologue_a + split-K hook must compile");
        assert_eq!(pro_a_comp.launches.len(), 2);

        let pro_b_req = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_TGMM.to_string(),
            composite_version: 1,
            target: b300,
            operands: pro_a_ops.clone(),
            results: vec![tensor(Dtype::F32, &[4, 256, 256], false)],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("f32".into())),
                ("prologue_b".into(), AttrValue::Str(pro_prog.clone())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(pro_b_plan) = plan_region(&pro_b_req).unwrap() else {
            panic!("expected grouped_tgmm with prologue_b accepted");
        };
        let pro_b_dec = Stage4GemmPlan::decode(&pro_b_plan.backend_config).unwrap();
        assert_eq!(pro_b_dec.encode().unwrap(), pro_b_plan.backend_config);
        let mut bad_det = pro_b_dec.clone();
        bad_det.deterministic = true;
        assert!(bad_det.encode().is_err(), "non-dense deterministic=true must fail encode validation");
        let mut bad_bparts = pro_b_dec.clone();
        bad_bparts.b_parts = 3;
        assert!(bad_bparts.encode().is_err(), "b_parts=3 must fail encode validation even with extensions");
        let pro_b_comp = compile_kernel(&CompileKernelRequest {
            backend_config: pro_b_plan.backend_config,
            target: b300,
            operands: pro_a_ops
                .iter()
                .map(|t| tensor(t.dtype, &t.dims, true))
                .collect(),
            results: vec![tensor(Dtype::F32, &[4, 256, 256], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("grouped_tgmm with prologue_b must compile");
        assert_eq!(pro_b_comp.launches.len(), 1);

        let mut bad_pack = pro_b_req;
        bad_pack.attrs.push(("prologue_b_packing".into(), AttrValue::Str("int4:1".into())));
        assert!(matches!(plan_region(&bad_pack).unwrap(), PlanOutcome::Declined(_)));

        // Concrete scratch coverage on skinny B300 dense split-K (`M=1, N=1536, K=16384` -> 6144 B
        // FP32 scratch buffer): `red.global.add.v4.f32` must prove `end <= 6144 B` after col guard.
        let skinny_ops = vec![
            tensor(Dtype::Bf16, &[1, 16384], false),
            tensor(Dtype::Bf16, &[1536, 16384], false),
        ];
        let skinny_req = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.to_string(),
            composite_version: 1,
            target: b300,
            operands: skinny_ops.clone(),
            results: vec![tensor(Dtype::Bf16, &[1, 1536], false)],
            attrs: vec![],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(skinny_plan) = crate::plan::plan_region_standalone(&skinny_req).unwrap() else {
            panic!("expected skinny B300 dense split-K GEMM accepted standalone");
        };
        let skinny_comp = compile_kernel(&CompileKernelRequest {
            backend_config: skinny_plan.backend_config,
            target: b300,
            operands: skinny_ops
                .iter()
                .map(|t| tensor(t.dtype, &t.dims, true))
                .collect(),
            results: vec![tensor(Dtype::Bf16, &[1, 1536], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("skinny B300 dense split-K GEMM (6144 B scratch) must pass concrete scratch coverage");
        assert_eq!(skinny_comp.launches.len(), 2);

        // `routed_prologue_a=true` on `rime.grouped_gmm` with `gather_mode=gathered_rows`:
        // binds `prologue_a` side dim 0 to `gather.dim[0]` (`M_out = 64`), round-trips wire bit 0x10,
        // compiles cleanly, and rejects both `routed_prologue_a=false` with `[64]` side and invalid
        // `routed_prologue_a=true` without `gathered_rows` or `prologue_a`.
        let mut rpro_b = rime_ptx::codegen::hooks::Builder::new(1);
        let rpro_x = rpro_b.lane(0).unwrap();
        let rpro_s = rpro_b
            .side(
                rime_ptx::codegen::hooks::Dtype::F32,
                rime_ptx::codegen::hooks::Index::ROW,
            )
            .unwrap();
        let rpro_y = rpro_b
            .binary(rime_ptx::codegen::hooks::Binary::Mul, rpro_x, rpro_s)
            .unwrap();
        rpro_b
            .output(rpro_y, rime_ptx::codegen::hooks::Dtype::Bf16)
            .unwrap();
        let rpro_prog = rpro_b.finish().unwrap().canonical();

        let rpro_ops = vec![
            tensor(Dtype::Bf16, &[32, 128], false),
            tensor(Dtype::Bf16, &[4, 128, 128], false),
            tensor(Dtype::S32, &[5], false),
            tensor(Dtype::S32, &[64], false),
            tensor(Dtype::F32, &[64], false),
        ];
        let rpro_req = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_GMM.to_string(),
            composite_version: 1,
            target: b300,
            operands: rpro_ops.clone(),
            results: vec![tensor(Dtype::Bf16, &[64, 128], false)],
            attrs: vec![
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("prologue_a".into(), AttrValue::Str(rpro_prog.clone())),
                ("routed_prologue_a".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(rpro_plan) = plan_region(&rpro_req).unwrap() else {
            panic!("expected routed_prologue_a=true grouped_gmm accepted");
        };
        let rpro_dec = Stage4GemmPlan::decode(&rpro_plan.backend_config).unwrap();
        assert!(rpro_dec.routed_prologue_a);
        assert_eq!(rpro_dec.encode().unwrap(), rpro_plan.backend_config);
        let rpro_comp = compile_kernel(&CompileKernelRequest {
            backend_config: rpro_plan.backend_config,
            target: b300,
            operands: rpro_ops.iter().map(|t| tensor(t.dtype, &t.dims, true)).collect(),
            results: vec![tensor(Dtype::Bf16, &[64, 128], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("routed_prologue_a=true grouped_gmm must compile");
        assert_eq!(rpro_comp.launches.len(), 1);

        // Without `routed_prologue_a=true`, `[64]` side disagrees with `A.dim[0] == 32` and declines.
        let mut unrouted_req = rpro_req.clone();
        unrouted_req.attrs.pop();
        assert!(
            matches!(plan_region(&unrouted_req).unwrap(), PlanOutcome::Declined(_)),
            "routed_prologue_a=false must decline [64] side when A.dim[0]==32"
        );
        // `routed_prologue_a=true` without `gather_mode=gathered_rows` or without `prologue_a` declines.
        let mut bad_no_gather = rpro_req.clone();
        bad_no_gather.operands = vec![
            tensor(Dtype::Bf16, &[32, 128], false),
            tensor(Dtype::Bf16, &[4, 128, 128], false),
            tensor(Dtype::S32, &[5], false),
            tensor(Dtype::F32, &[32], false),
        ];
        bad_no_gather.results = vec![tensor(Dtype::Bf16, &[32, 128], false)];
        bad_no_gather.attrs = vec![
            ("prologue_a".into(), AttrValue::Str(rpro_prog)),
            ("routed_prologue_a".into(), AttrValue::Bool(true)),
        ];
        assert!(matches!(plan_region(&bad_no_gather).unwrap(), PlanOutcome::Declined(_)));
        let mut bad_no_pro = rpro_req;
        bad_no_pro.operands.pop();
        bad_no_pro.attrs = vec![
            ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
            ("routed_prologue_a".into(), AttrValue::Bool(true)),
        ];
        assert!(matches!(plan_region(&bad_no_pro).unwrap(), PlanOutcome::Declined(_)));
    }
    #[test]
    fn grouped_gmm_k_parts_2_roundtrips_and_compiles() {
        let b300 = target(10, 3, true, 232_448, 148, 8);
        // `k_parts=2` plain unscaled `nk` Blackwell `rime.grouped_gmm` `(a0, w0, a1, w1, offsets)`
        // round-trips wire tail_flags bit `0x20` (disjoint from `routed_prologue_a` `0x10`) and
        // compiles to a single 4-TMA kernel; invalid `k_parts=3` declines cleanly.
        let kp_req = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_GMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 128], false),
                tensor(Dtype::Bf16, &[4, 256, 128], false),
                tensor(Dtype::Bf16, &[256, 128], false),
                tensor(Dtype::Bf16, &[4, 256, 128], false),
                tensor(Dtype::S32, &[5], false),
            ],
            results: vec![tensor(Dtype::F32, &[256, 256], false)],
            attrs: vec![
                ("k_parts".into(), AttrValue::I64(2)),
                ("output_dtype".into(), AttrValue::Str("f32".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(kp_plan) = plan_region(&kp_req).unwrap() else {
            panic!("expected k_parts=2 Blackwell grouped_gmm accepted");
        };
        let kp_dec = Stage4GemmPlan::decode(&kp_plan.backend_config).unwrap();
        assert!(kp_dec.k_parted && !kp_dec.routed_prologue_a);
        assert_eq!(kp_dec.grouped_offsets_arg_index(), Some(4));
        assert_eq!(kp_dec.encode().unwrap(), kp_plan.backend_config);
        let kp_comp = compile_kernel(&CompileKernelRequest {
            backend_config: kp_plan.backend_config,
            target: b300,
            operands: kp_req.operands.iter().map(|t| tensor(t.dtype, &t.dims, true)).collect(),
            results: kp_req.results.iter().map(|t| tensor(t.dtype, &t.dims, true)).collect(),
            output_aliases: kp_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("k_parts=2 grouped_gmm must compile");
        assert_eq!(kp_comp.launches.len(), 1);
        assert_eq!(kp_comp.launches[0].tma_descriptors.len(), 4);

        // Packed `U8` FP4 (`input_dtype="nvfp4"`, `[128, 256]` = 512 logical elements per part)
        // and native `F4E2M1Fn` (`[128, 512]` per part) with `k_parts=2` must both decode total
        // logical `K = 1024`, bind `p_k = 1024`, and compile identically via `LogicalFixed(512)`.
        for (tag, in_dt, half_k, extra_attr) in [
            ("u8_packed_nvfp4", Dtype::U8, 256u64, Some(("input_dtype", "nvfp4"))),
            ("native_f4e2m1fn", Dtype::F4E2M1Fn, 512u64, None),
        ] {
            let mut attrs = vec![
                ("k_parts".into(), AttrValue::I64(2)),
                ("output_dtype".into(), AttrValue::Str("f32".into())),
            ];
            if let Some((k, v)) = extra_attr {
                attrs.push((k.into(), AttrValue::Str(v.into())));
            }
            let fp4_req = RegionPlanRequest {
                composite_name: COMPOSITE_GROUPED_GMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(in_dt, &[128, half_k], false),
                    tensor(in_dt, &[2, 128, half_k], false),
                    tensor(in_dt, &[128, half_k], false),
                    tensor(in_dt, &[2, 128, half_k], false),
                    tensor(Dtype::S32, &[3], false),
                ],
                results: vec![tensor(Dtype::F32, &[128, 128], false)],
                attrs,
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(fp4_plan) = plan_region(&fp4_req).unwrap() else {
                panic!("{tag}: expected k_parts=2 FP4 grouped_gmm accepted");
            };
            let fp4_dec = Stage4GemmPlan::decode(&fp4_plan.backend_config).unwrap();
            assert_eq!(fp4_dec.req.k, 1024, "{tag}: total logical K must be 1024, got {}", fp4_dec.req.k);
            assert_eq!(fp4_dec.grouped_offsets_arg_index(), Some(4));
            let fp4_comp = compile_kernel(&CompileKernelRequest {
                backend_config: fp4_plan.backend_config,
                target: b300,
                operands: fp4_req.operands.iter().map(|t| tensor(t.dtype, &t.dims, true)).collect(),
                results: fp4_req.results.iter().map(|t| tensor(t.dtype, &t.dims, true)).collect(),
                output_aliases: fp4_plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap_or_else(|e| panic!("{tag}: k_parts=2 FP4 grouped_gmm must compile: {e:?}"));
            assert_eq!(fp4_comp.launches[0].tma_descriptors.len(), 4);
            assert!(
                fp4_comp.launches[0]
                    .arg_bindings
                    .contains(&crate::wire::KernelArgBinding::ScalarU32(1024)),
                "{tag}: k_parts=2 FP4 launch must pass logical p_k=1024",
            );
        }

        let mut kp_bad = kp_req;
        kp_bad.attrs[0] = ("k_parts".into(), AttrValue::I64(3));
        assert!(matches!(plan_region(&kp_bad).unwrap(), PlanOutcome::Declined(_)));
    }
}
