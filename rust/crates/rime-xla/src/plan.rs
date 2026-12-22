//! HLO composite region planner for `RimeFusionAndLoweringPass`.
//!
//! Decides whether a `stablehlo.composite` is lowered to `"__rime$kernel"` (with requested
//! `minor_to_major` layouts, `output_to_operand_aliasing`, and opaque canonical `backend_config`)
//! or declined cleanly so XLA's `CallInliner` inlines the composite's portable decomposition.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;

use crate::stage4_families::{is_stage4_family_composite, plan_stage4_family_composite};
use crate::stage4_gemm::{is_stage4_gemm_composite, plan_stage4_gemm_composite};
use crate::stage4_gemm_ext::{is_stage4_gemm_ext_composite, plan_stage4_gemm_ext_composite};
use crate::stage4_rows::{is_rows_composite, plan_rows_composite};
use crate::wire::{RegionPlanRequest, RegionPlanResponse};
use crate::XlaError;

/// Outcome of planning one `stablehlo.composite` call inside XLA:GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanOutcome {
    /// Accepted for lowering to `"__rime$kernel"`.
    Accepted(RegionPlanResponse),
    /// Not handled by Rime on this target/family/dtype; XLA leaves the `kCall` intact so
    /// `CallInliner` inlines its portable decomposition.
    Declined(String),
}

/// Plans lowering of one `stablehlo.composite` request.
pub fn plan_region(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    match req.composite_name.as_str() {
        name if is_rows_composite(name) => plan_rows_composite(req),
        name if is_stage4_family_composite(name) => plan_stage4_family_composite(req),
        name if is_stage4_gemm_composite(name) => plan_stage4_gemm_composite(req),
        name if is_stage4_gemm_ext_composite(name) => plan_stage4_gemm_ext_composite(req),
        other => Ok(PlanOutcome::Declined(format!(
            "unsupported composite family {other:?}"
        ))),
    }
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
    use crate::wire::{ArchSuffix, AttrValue, DeviceTarget, Dtype, TensorDesc};

    fn b300_target(driver_ptx_major: u16, driver_ptx_minor: u16) -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 160,
            clock_mhz: 2032,
            smem_per_block_optin: 232_448,
            l2_bytes: 132_120_576,
            driver_ptx_major,
            driver_ptx_minor,
        }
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
        // Unspecified driver (0, 0) for AOT compile succeeds.
        assert!(matches!(
            plan_region(&base_req((0, 0), 128, Vec::new())).unwrap(),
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
}
