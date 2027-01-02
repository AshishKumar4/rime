//! HLO composite region planner for `RimeFusionAndLoweringPass`.
//!
//! Decides whether a `stablehlo.composite` is lowered to `"__rime$kernel"` (with requested
//! `minor_to_major` layouts, `output_to_operand_aliasing`, and opaque canonical `backend_config`)
//! or declined cleanly so XLA's `CallInliner` inlines the composite's portable decomposition.

#![forbid(unsafe_code)]

#[cfg(not(miri))]
use std::sync::LazyLock;

use rime_facts::TargetSm;
#[cfg(not(miri))]
use rime_ptx::codegen::cache::Cache;

use crate::schema::{CompositeFamily, schema_for};
use crate::stage4_families::{plan_stage4_decode_qsa_detailed, plan_stage4_family_composite_detailed};
use crate::stage4_gemm::plan_stage4_gemm_composite_detailed;
use crate::stage4_gemm_ext::plan_stage4_gemm_ext_composite_detailed;
use crate::stage4_recurrence::plan_stage4_recurrence_composite_detailed;
use crate::stage4_rows::plan_rows_composite_detailed;
use crate::wire::{RegionPlanRequest, RegionPlanResponse};
use crate::XlaError;

/// Per-output dimension provenance derived directly from `FormalKernelAbi::ret_specs`, matching
/// Dew's `OUTPUT_DIMS` JSON structure (`[[[operand, axis], ...], [], null]` per output, `None` for
/// an unstated/unknown output).
pub type OutputDims = Vec<Option<Vec<Option<Vec<(usize, usize)>>>>>;

/// Serializes [`OutputDims`] to the exact compact JSON (`separators=(",", ":")`) expected by
/// Dew's `dew_output_dims` frontend attribute (`instrumentation.py` / `live_buffers._custom`).
pub fn output_dims_to_json(dims: &OutputDims) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    out.push('[');
    for (i, ret) in dims.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match ret {
            None => out.push_str("null"),
            Some(axes) => {
                out.push('[');
                for (j, axis) in axes.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    match axis {
                        None => out.push_str("null"),
                        Some(refs) => {
                            out.push('[');
                            for (k, (op, dim)) in refs.iter().enumerate() {
                                if k > 0 {
                                    out.push(',');
                                }
                                let _ = write!(out, "[{op},{dim}]");
                            }
                            out.push(']');
                        }
                    }
                }
                out.push(']');
            }
        }
    }
    out.push(']');
    out
}

/// Outcome of planning one `stablehlo.composite` call inside XLA:GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanOutcome {
    /// Accepted for lowering to `"__rime$kernel"`.
    Accepted(RegionPlanResponse),
    /// Not handled by Rime on this target/family/dtype; XLA leaves the `kCall` intact so
    /// `CallInliner` inlines its portable decomposition.
    Declined(String),
    /// Rime launches it, and leaves it to XLA's own kernel, the faster there: inlined as a declined one is, and no
    /// launch lost. Never a standalone plan's, whose host has no other kernel.
    Reference(String),
}

/// Planning outcome paired with `OUTPUT_DIMS` provenance derived from the planned
/// `FormalKernelAbi::ret_specs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanResult {
    pub outcome: PlanOutcome,
    pub output_dims: Option<OutputDims>,
    /// The parts a GEMM-family launch splits its sums' rows into, as its plan on the request's device facts resolves
    /// them (`GemmLaunchPlan::splits`): a kernel gradient's of several adds them in FP32 alone, so its caller asks
    /// for FP32 sums and rounds them once after. `None` where no GEMM is planned.
    pub splits: Option<u32>,
    /// The admitted product tile, or its sums' tile for a split pair.
    pub gemm_launch: Option<rime_ptx::codegen::gemm::GemmLaunchPlan>,
    /// The admitted GEMM plan and whether it launches as a split-K sums+finish pair,
    /// retained directly at planning time so `gemm_seconds` never re-decodes `backend_config`.
    pub(crate) gemm_price: Option<Box<(crate::stage4_gemm::Stage4GemmPlan, rime_ptx::codegen::cost::PairMode)>>,
    /// Hardware cost-model runtime timing for admitted non-GEMM plans.
    pub(crate) timing: Option<rime_ptx::codegen::cost::LaunchTiming>,
}

impl PlanResult {
    pub(crate) fn declined(reason: String) -> Self {
        Self::unlaunched(PlanOutcome::Declined(reason))
    }

    pub(crate) fn reference(reason: String) -> Self {
        Self::unlaunched(PlanOutcome::Reference(reason))
    }

    pub(crate) fn with_launch(
        mut self,
        launch: Option<rime_ptx::codegen::gemm::GemmLaunchPlan>,
    ) -> Self {
        if matches!(self.outcome, PlanOutcome::Accepted(_)) {
            self.gemm_launch = launch;
            self.splits = launch.map(|l| l.splits);
        }
        self
    }

    pub(crate) fn with_seconds(self, seconds: Option<f64>) -> Self {
        self.with_timing(seconds.and_then(rime_ptx::codegen::cost::LaunchTiming::calibrated_only))
    }

    pub(crate) fn with_timing(
        mut self,
        timing: Option<rime_ptx::codegen::cost::LaunchTiming>,
    ) -> Self {
        if matches!(self.outcome, PlanOutcome::Accepted(_)) {
            self.timing = timing;
        }
        self
    }

    /// Predicted [`rime_ptx::codegen::cost::LaunchTiming`] for an admitted composite from Rime's
    /// hardware cost model, or `None` when declined/reference (or when the target has no catalog pricing).
    pub fn plan_timing(&self) -> Result<Option<rime_ptx::codegen::cost::LaunchTiming>, XlaError> {
        if self.gemm_price.is_some() {
            return self.gemm_timing();
        }
        Ok(self.timing)
    }

    /// Predicted runtime in seconds for an admitted composite from Rime's hardware cost model,
    /// or `None` when declined/reference (or when the target has no catalog pricing).
    pub fn plan_seconds(&self) -> Result<Option<f64>, XlaError> {
        Ok(self.plan_timing()?.map(rime_ptx::codegen::cost::LaunchTiming::calibrated_seconds))
    }

    fn unlaunched(outcome: PlanOutcome) -> Self {
        Self {
            outcome,
            output_dims: None,
            splits: None,
            gemm_launch: None,
            gemm_price: None,
            timing: None,
        }
    }
}

#[cfg(not(miri))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PlanCacheKey {
    context: u64,
    digest: [u8; 32],
    results_optional: bool,
    defer_to_xla_reference: bool,
}

/// Admission keys retained per compiler, including downstream decisions.
pub const PLAN_CACHE_ENTRIES: usize = 2048;
#[cfg(not(miri))]
static PLAN_CACHE: LazyLock<Cache<PlanCacheKey, PlanResult, ()>> =
    LazyLock::new(|| Cache::with_capacity(PLAN_CACHE_ENTRIES));

fn dispatch_plan(
    req: &RegionPlanRequest,
    results_optional: bool,
    defer_to_xla_reference: bool,
) -> Result<PlanResult, XlaError> {
    #[cfg(not(miri))]
    {
        let digest = rime_canon::framing::blake3_domain(b"rime.xla.plan_req.v1", &req.encode()?);
        let context = rime_facts::quote::PlanningContext::cache_id();
        let key = PlanCacheKey { context, digest, results_optional, defer_to_xla_reference };
        PLAN_CACHE.get_or_try_build(key, || {
            dispatch_plan_uncached(req, results_optional, defer_to_xla_reference)
        })
    }
    #[cfg(miri)]
    dispatch_plan_uncached(req, results_optional, defer_to_xla_reference)
}

fn dispatch_plan_uncached(
    req: &RegionPlanRequest,
    results_optional: bool,
    defer_to_xla_reference: bool,
) -> Result<PlanResult, XlaError> {
    let Some(schema) = schema_for(&req.composite_name) else {
        return Ok(PlanResult::declined(format!(
            "unsupported composite family {:?}",
            req.composite_name
        )));
    };
    match schema.family {
        CompositeFamily::Rows => plan_rows_composite_detailed(req, results_optional),
        CompositeFamily::Reduction | CompositeFamily::AttentionPrefill => {
            plan_stage4_family_composite_detailed(req, results_optional)
        }
        CompositeFamily::AttentionDecodeQsa => {
            plan_stage4_decode_qsa_detailed(req, results_optional)
        }
        CompositeFamily::RecurrenceStep => {
            plan_stage4_recurrence_composite_detailed(req, results_optional)
        }
        CompositeFamily::Gemm => {
            plan_stage4_gemm_composite_detailed(req, results_optional, defer_to_xla_reference)
        }
        CompositeFamily::GemmExt => plan_stage4_gemm_ext_composite_detailed(req, results_optional, defer_to_xla_reference),
        CompositeFamily::ChannelWalk => {
            crate::stage4_walk::plan_stage4_walk_composite_detailed(req, results_optional)
        }
        CompositeFamily::BitPacking => crate::stage4_bits::plan_stage4_bits_composite_detailed(req, results_optional),
        CompositeFamily::IndexerScores => {
            crate::stage4_indexer::plan_stage4_indexer_composite_detailed(req, results_optional)
        }
        CompositeFamily::TiledFused => {
            crate::stage4_tiled_fused::plan_stage4_tiled_fused_detailed(req, results_optional)
        }
    }
}

/// Plans lowering of one `stablehlo.composite` request for XLA:GPU ([`PlanOutcome::Reference`] for plain dense BF16
/// products on architectures where XLA's native reference currently outruns Rime).
pub fn plan_region(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_region_with_output_dims(req)?.outcome)
}

/// Plans lowering of one `stablehlo.composite` request for XLA:GPU and returns `OUTPUT_DIMS`
/// provenance derived directly from its planned `FormalKernelAbi::ret_specs`.
pub fn plan_region_with_output_dims(req: &RegionPlanRequest) -> Result<PlanResult, XlaError> {
    dispatch_plan(req, false, true)
}

/// Plans lowering of one `stablehlo.composite` request for standalone Rime runtimes (`rime-pjrt`)
/// without deferring plain dense BF16 products to an external XLA reference.
pub fn plan_region_standalone(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_region_standalone_with_output_dims(req)?.outcome)
}

/// Standalone equivalent of [`plan_region_with_output_dims`] for `rime-pjrt`.
pub fn plan_region_standalone_with_output_dims(
    req: &RegionPlanRequest,
) -> Result<PlanResult, XlaError> {
    dispatch_plan(req, false, false)
}

/// Emission-free trace-time query deriving `OUTPUT_DIMS` provenance directly from the composite's
/// own Stage 4 planner (`FormalKernelAbi::ret_specs`). Admits plain dense products so trace-time
/// emission keeps `rime.gemm` composites eligible for post-emission XLA/Rime fusion; deferral of
/// unfused plain dense products happens in [`plan_region`]. When `req.results` is empty, validates
/// operands, attributes, and hardware legality without requiring concrete result descriptors;
/// returns `Ok(None)` when declined and `Err` on contract violations.
pub fn plan_composite_output_dims(req: &RegionPlanRequest) -> Result<Option<OutputDims>, XlaError> {
    Ok(dispatch_plan(req, req.results.is_empty(), false)?.output_dims)
}

/// Checks whether the reported driver PTX ISA meets `target`'s minimum requirement.
/// `(0, 0)` represents an unconstrained AOT compilation without a live driver probe.
pub const fn driver_ptx_supports_target(
    target: TargetSm,
    driver_ptx_major: u16,
    driver_ptx_minor: u16,
) -> bool {
    if driver_ptx_major == 0 && driver_ptx_minor == 0 {
        return true;
    }
    match target.min_ptx_isa() {
        None => true,
        Some((min_maj, min_min)) => {
            let dmaj = driver_ptx_major as u32;
            let dmin = driver_ptx_minor as u32;
            dmaj > min_maj || (dmaj == min_maj && dmin >= min_min)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage4_gemm::COMPOSITE_STAGE4_GEMM;
    use crate::wire::{AttrValue, DeviceTarget, Dtype, TensorDesc};

    fn b300_target(driver_ptx_major: u16, driver_ptx_minor: u16) -> DeviceTarget {
        DeviceTarget { sm_count: 160, driver_ptx_major, driver_ptx_minor, ..DeviceTarget::B300 }
    }

    #[test]
    fn declines_old_driver_ptx_isa_and_rejects_duplicate_attrs_or_bad_k() {
        let base_req = |driver_ptx: (u16, u16), k_b: u64, attrs: Vec<(String, AttrValue)>| {
            RegionPlanRequest {
                composite_name: COMPOSITE_STAGE4_GEMM.into(),
                composite_version: 1,
                target: b300_target(driver_ptx.0, driver_ptx.1),
                operands: vec![
                    TensorDesc {
                        dtype: Dtype::Bf16,
                        dims: vec![128, 128],
                        minor_to_major: Vec::new(),
                    },
                    TensorDesc {
                        dtype: Dtype::Bf16,
                        dims: vec![128, k_b],
                        minor_to_major: Vec::new(),
                    },
                ],
                results: vec![TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![128, 128],
                    minor_to_major: Vec::new(),
                }],
                attrs,
                has_inplace_accumulator: false,
            }
        };

        // sm_103a requires PTX 8.8 -> driver 8.5 declines cleanly.
        assert!(matches!(
            plan_region(&base_req((8, 5), 128, Vec::new())).unwrap(),
            PlanOutcome::Declined(_)
        ));
        // Unspecified driver (0, 0) for AOT compile succeeds on fused epilogues and standalone plans,
        // while plain unhooked dense BF16 on sm_103a defers to XLA's reference under `plan_region`.
        assert!(matches!(
            plan_region(&base_req((0, 0), 128, vec![("epilogue".into(), AttrValue::Str("relu_sq".into()))])).unwrap(),
            PlanOutcome::Accepted(_)
        ));
        assert!(matches!(
            plan_region(&base_req((0, 0), 128, Vec::new())).unwrap(),
            PlanOutcome::Reference(_)
        ));
        assert!(matches!(
            plan_region_standalone(&base_req((0, 0), 128, Vec::new())).unwrap(),
            PlanOutcome::Accepted(_)
        ));
        // Duplicate attribute rejected as contract violation.
        assert!(matches!(
            plan_region(&base_req(
                (8, 8),
                128,
                vec![
                    ("accurate".into(), AttrValue::Bool(false)),
                    ("accurate".into(), AttrValue::Bool(true)),
                ],
            )),
            Err(XlaError::InvalidContract { .. })
        ));
        // Contracting K mismatch rejected cleanly.
        assert!(matches!(
            plan_region(&base_req((8, 8), 64, Vec::new())),
            Ok(PlanOutcome::Declined(_)) | Err(XlaError::InvalidContract { .. })
        ));
        // Zero-sized outputs decline cleanly.
        let mut zero_m = base_req((8, 8), 128, Vec::new());
        zero_m.operands[0].dims = vec![0, 128];
        zero_m.results[0].dims = vec![0, 128];
        assert!(matches!(
            plan_region(&zero_m).unwrap(),
            PlanOutcome::Declined(_)
        ));
    }

    #[test]
    fn output_dims_derived_from_formal_abi_across_families_without_results() {
        let td = |dtype: Dtype, dims: &[u64]| TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: Vec::new(),
        };
        let req_no_res = |name: &str, operands: Vec<TensorDesc>, attrs: Vec<(&str, AttrValue)>| {
            RegionPlanRequest {
                composite_name: name.into(),
                composite_version: 1,
                target: b300_target(0, 0),
                operands,
                results: Vec::new(),
                attrs: attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
                has_inplace_accumulator: false,
            }
        };

        // 1. SwiGLU apart & packed: dim 0 scales with operand 0 axis 0 (rows).
        let swiglu_apart = plan_composite_output_dims(&req_no_res(
            "rime.swiglu",
            vec![td(Dtype::Bf16, &[64, 256]), td(Dtype::Bf16, &[64, 256])],
            vec![("layout", AttrValue::Str("apart".into())), ("backward", AttrValue::Bool(false))],
        ))
        .unwrap()
        .expect("swiglu apart admitted");
        assert_eq!(swiglu_apart, vec![Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])])]);
        assert_eq!(output_dims_to_json(&swiglu_apart), "[[[[0,0]],[[0,1]]]]");

        let swiglu_packed = plan_composite_output_dims(&req_no_res(
            "rime.swiglu",
            vec![td(Dtype::Bf16, &[64, 512])],
            vec![("layout", AttrValue::Str("packed".into())), ("backward", AttrValue::Bool(false))],
        ))
        .unwrap()
        .expect("swiglu packed admitted");
        assert_eq!(swiglu_packed, vec![Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])])]);

        // 2. RMSNorm / LayerNorm backward: dx scales with rows, while capped dw_partials &
        //    db_partials (MultipleOf / EqRetDim) read None (null) on dim 0 — never row-scaled.
        let ln_bwd = plan_composite_output_dims(&req_no_res(
            "rime.row_norm_bwd",
            vec![
                td(Dtype::Bf16, &[256, 512]),
                td(Dtype::Bf16, &[256, 512]),
                td(Dtype::F32, &[256]),
                td(Dtype::F32, &[256]),
                td(Dtype::Bf16, &[512]),
            ],
            vec![
                ("kind", AttrValue::Str("layernorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("has_bias", AttrValue::Bool(true)),
                ("eps", AttrValue::F64(1e-6)),
            ],
        ))
        .unwrap()
        .expect("layernorm bwd admitted");
        assert_eq!(
            ln_bwd,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]), // dx
                Some(vec![None, Some(vec![(0, 1)])]),               // dw_partials (group axis opaque)
                Some(vec![None, Some(vec![(0, 1)])]),               // db_partials (via EqRetDim)
            ]
        );

        // 3. mHC collapsed norm backward: dw_partials dim 0 is AnyPos -> None, never row-scaled.
        let mhc_bwd = plan_composite_output_dims(&req_no_res(
            "rime.mhc_collapsed_norm",
            vec![
                td(Dtype::Bf16, &[64, 512]),
                td(Dtype::F32, &[64, 4]),
                td(Dtype::Bf16, &[64, 128]),
                td(Dtype::F32, &[64]),
                td(Dtype::Bf16, &[128]),
            ],
            vec![
                ("streams", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(true)),
                ("has_weight", AttrValue::Bool(true)),
                ("eps", AttrValue::F64(1e-6)),
            ],
        ))
        .unwrap()
        .expect("mhc_collapsed_norm bwd admitted");
        assert_eq!(
            mhc_bwd,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]), // dstreams
                Some(vec![Some(vec![(0, 0)]), Some(vec![])]),       // dpre [R, Fixed(4)]
                Some(vec![None, Some(vec![(0, 1)])]),               // dw_partials
            ]
        );

        // 4. Attention backward: dQ (ret 0) is required-aliased to dq_init (arg 7, after the LSE, its tail and `D`), yet
        //    keeps its own ret_spec ([EqArgDim(0,0), EqArgDim(0,1), Fixed(head_dim)]).
        let attn_bwd = plan_composite_output_dims(&req_no_res(
            "rime.attention",
            vec![
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128, 64]),
            ],
            vec![
                ("direction", AttrValue::Str("backward".into())),
                ("mask", AttrValue::Str("causal".into())),
                ("scale", AttrValue::F64(0.125)),
            ],
        ))
        .unwrap()
        .expect("attention bwd admitted");
        assert_eq!(
            attn_bwd,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)]), Some(vec![])]),
                Some(vec![Some(vec![(1, 0)]), Some(vec![(1, 1)]), Some(vec![])]),
                Some(vec![Some(vec![(1, 0)]), Some(vec![(1, 1)]), Some(vec![])]),
            ]
        );

        // 5. Decode split-KV & merge: MulDivArgDim -> [[0,0]], Fixed(splits) -> [].
        let dec_split = plan_composite_output_dims(&req_no_res(
            "rime.attention_decode_split_kv",
            vec![
                td(Dtype::Bf16, &[2, 1, 8, 64]),
                td(Dtype::Bf16, &[2, 256, 2, 64]),
                td(Dtype::Bf16, &[2, 256, 2, 64]),
                td(Dtype::S32, &[2]),
            ],
            vec![
                ("mask", AttrValue::Str("full".into())),
                ("scale", AttrValue::F64(0.125)),
                ("requested_splits", AttrValue::I64(4)),
            ],
        ))
        .unwrap()
        .expect("decode split-kv admitted");
        assert_eq!(
            dec_split,
            vec![
                Some(vec![
                    Some(vec![(0, 0)]),
                    Some(vec![(0, 1)]),
                    Some(vec![]),
                    Some(vec![(2, 3)]),
                ]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)]), Some(vec![])]),
            ]
        );

        let dec_merge = plan_composite_output_dims(&req_no_res(
            "rime.attention_decode_merge",
            vec![td(Dtype::F32, &[16, 1, 4, 64]), td(Dtype::F32, &[16, 1, 4])],
            vec![],
        ))
        .unwrap()
        .expect("decode merge admitted");
        assert_eq!(
            dec_merge,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)]), Some(vec![(0, 3)])]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]),
            ]
        );

        // 6. Dense GEMM (nk and kn layouts) & staged recurrence (last_only false vs true).
        //    Trace-time composite metadata (`plan_composite_output_dims`) admits plain BF16 dense
        //    GEMMs so downstream fusion passes can join them, while post-fusion `plan_region`
        //    defers unfused plain BF16 dense GEMMs unless `explicit=true`.
        let gemm_nk = plan_composite_output_dims(&req_no_res(
            "rime.gemm",
            vec![td(Dtype::Bf16, &[128, 256]), td(Dtype::Bf16, &[512, 256])],
            vec![],
        ))
        .unwrap()
        .expect("gemm nk admitted at trace-time composite planning");
        assert_eq!(gemm_nk, vec![Some(vec![Some(vec![(0, 0)]), Some(vec![(1, 0)])])]);

        let gemm_kn = plan_composite_output_dims(&req_no_res(
            "rime.gemm",
            vec![td(Dtype::Bf16, &[128, 256]), td(Dtype::Bf16, &[256, 512])],
            vec![("b_layout", AttrValue::Str("kn".into()))],
        ))
        .unwrap()
        .expect("gemm kn admitted at trace-time composite planning");
        assert_eq!(gemm_kn, vec![Some(vec![Some(vec![(0, 0)]), Some(vec![(1, 1)])])]);

        let staged_last = plan_composite_output_dims(&req_no_res(
            "rime.recurrence_step_staged",
            vec![
                td(Dtype::Bf16, &[2, 4, 4, 64]),
                td(Dtype::Bf16, &[2, 4, 4, 64]),
                td(Dtype::Bf16, &[2, 4, 4, 64]),
                td(Dtype::F32, &[2, 4, 64, 64]),
                td(Dtype::F32, &[2, 4, 4]),
                td(Dtype::F32, &[2, 4, 4]),
            ],
            vec![
                ("decay", AttrValue::Str("per_head".into())),
                ("delta_rule", AttrValue::Bool(true)),
                ("last_only", AttrValue::Bool(true)),
            ],
        ))
        .unwrap()
        .expect("staged last_only admitted");
        assert_eq!(
            staged_last,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)]), Some(vec![]), Some(vec![])]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![]), Some(vec![]), Some(vec![])]),
            ]
        );

        // 7. Unknown composite declines cleanly to Ok(None); malformed attr errors.
        assert_eq!(
            plan_composite_output_dims(&req_no_res("rime.does_not_exist", vec![], vec![]))
                .unwrap(),
            None
        );
        assert!(matches!(
            plan_composite_output_dims(&req_no_res(
                "rime.swiglu",
                vec![td(Dtype::Bf16, &[64, 256])],
                vec![("layout", AttrValue::I64(42))],
            )),
            Err(XlaError::InvalidContract { .. })
        ));
    }
}
