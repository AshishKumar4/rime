//! HLO composite region planner for `RimeFusionAndLoweringPass`.
//!
//! Decides whether a `stablehlo.composite` is lowered to `"__rime$kernel"` (with requested
//! `minor_to_major` layouts, `output_to_operand_aliasing`, and opaque canonical `backend_config`)
//! or declined cleanly so XLA's `CallInliner` inlines the composite's portable decomposition.

#![forbid(unsafe_code)]

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;

use crate::stage4_families::{is_stage4_family_composite, plan_stage4_family_composite};
use crate::stage4_gemm::{is_stage4_gemm_composite, plan_stage4_gemm_composite};
use crate::stage4_gemm_ext::{is_stage4_gemm_ext_composite, plan_stage4_gemm_ext_composite};
use crate::stage4_rows::{is_rows_composite, plan_rows_composite};
use crate::wire::{
    AccumulateMode, AttrValue, Dtype, KernelPlan, OutputAlias, RegionPlanRequest,
    RegionPlanResponse,
};
use crate::{RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

/// Composite name for the Vertical Slice #1 BF16 GEMM leaf.
pub const COMPOSITE_GEMM_BF16_LEAF: &str = "rime.gemm_bf16_leaf";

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
        COMPOSITE_GEMM_BF16_LEAF => plan_gemm_bf16_leaf(req),
        name if is_rows_composite(name) => plan_rows_composite(req),
        name if is_stage4_family_composite(name) => plan_stage4_family_composite(req),
        name if is_stage4_gemm_composite(name) => plan_stage4_gemm_composite(req),
        name if is_stage4_gemm_ext_composite(name) => plan_stage4_gemm_ext_composite(req),
        other => Ok(PlanOutcome::Declined(format!(
            "unsupported composite family {other:?}"
        ))),
    }
}

fn plan_gemm_bf16_leaf(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    if req.composite_version != 1 {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported {COMPOSITE_GEMM_BF16_LEAF} version {}",
            req.composite_version
        )));
    }

    let Some(target_sm) = req.target.to_target_sm() else {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        )));
    };
    if !supports_bf16_gemm_leaf(target_sm) {
        return Ok(PlanOutcome::Declined(format!(
            "target {target_sm} does not support bf16 GEMM leaf (requires sm_80+)"
        )));
    }
    if !driver_ptx_supports_target(
        target_sm,
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
    ) {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }

    let expected_operands = if req.has_inplace_accumulator { 3 } else { 2 };
    if req.operands.len() != expected_operands {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!(
                "expected {expected_operands} operands (has_inplace_accumulator={}), got {}",
                req.has_inplace_accumulator,
                req.operands.len()
            ),
        });
    }
    if req.results.len() != 1 {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!("expected 1 result, got {}", req.results.len()),
        });
    }

    if req.operands.iter().any(|t| t.dtype != Dtype::Bf16) || req.results[0].dtype != Dtype::Bf16 {
        return Ok(PlanOutcome::Declined(
            "non-bf16 operand or result dtype".into(),
        ));
    }

    for (idx, tensor) in req.operands.iter().enumerate() {
        if tensor.dims.len() != 2 {
            return Err(XlaError::InvalidContract {
                composite: req.composite_name.clone(),
                detail: format!("operand {idx} must be rank 2, got rank {}", tensor.dims.len()),
            });
        }
    }
    if req.results[0].dims.len() != 2 {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!(
                "result 0 must be rank 2, got rank {}",
                req.results[0].dims.len()
            ),
        });
    }

    let mut transpose_a: Option<bool> = None;
    let mut transpose_b: Option<bool> = None;
    for (key, value) in &req.attrs {
        match (key.as_str(), value) {
            ("transpose_a", AttrValue::Bool(v)) => {
                if transpose_a.replace(*v).is_some() {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "duplicate attribute \"transpose_a\"".into(),
                    });
                }
            }
            ("transpose_b", AttrValue::Bool(v)) => {
                if transpose_b.replace(*v).is_some() {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "duplicate attribute \"transpose_b\"".into(),
                    });
                }
            }
            ("transpose_a", _) | ("transpose_b", _) => {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!("attribute {key:?} must be boolean"),
                });
            }
            (unknown, _) => {
                return Ok(PlanOutcome::Declined(format!(
                    "unrecognized attribute {unknown:?}"
                )));
            }
        }
    }
    let transpose_a = transpose_a.unwrap_or(false);
    let transpose_b = transpose_b.unwrap_or(false);

    let (m_a, k_a) = if transpose_a {
        (req.operands[0].dims[1], req.operands[0].dims[0])
    } else {
        (req.operands[0].dims[0], req.operands[0].dims[1])
    };
    let (k_b, n_b) = if transpose_b {
        (req.operands[1].dims[1], req.operands[1].dims[0])
    } else {
        (req.operands[1].dims[0], req.operands[1].dims[1])
    };
    if k_a != k_b {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!("contracting dimension mismatch: lhs K={k_a} vs rhs K={k_b}"),
        });
    }
    let out_dims = &req.results[0].dims;
    if out_dims[0] != m_a || out_dims[1] != n_b {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!(
                "result shape {:?} does not match [{m_a}, {n_b}]",
                out_dims
            ),
        });
    }
    if req.has_inplace_accumulator && req.operands[2].dims != *out_dims {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!(
                "in-place accumulator shape {:?} does not match result shape {:?}",
                req.operands[2].dims, out_dims
            ),
        });
    }
    check_bf16_matrix_byte_bounds(m_a, n_b, k_a, &req.composite_name)?;
    if let Err(reason) = validated_gemm_leaf_grid_dims(m_a, n_b) {
        return Ok(PlanOutcome::Declined(reason));
    }

    let accumulate = if req.has_inplace_accumulator {
        AccumulateMode::ResidualBf16
    } else {
        AccumulateMode::None
    };
    let plan = KernelPlan::GemmBf16Leaf {
        m: m_a,
        n: n_b,
        k: k_a,
        transpose_a,
        transpose_b,
        accumulate,
    };
    let backend_config = plan.encode()?;

    // Request row-major `[1, 0]` for C (and aliased C_in), and preserve already-assigned legal
    // 2D layouts on A/B (defaulting to `[1, 0]`) so XLA inserts zero transpose copies.
    let mut operand_layouts = Vec::with_capacity(req.operands.len());
    for (idx, op) in req.operands.iter().take(2).enumerate() {
        match op.minor_to_major.as_slice() {
            [] => operand_layouts.push(vec![1, 0]),
            [1, 0] | [0, 1] => operand_layouts.push(op.minor_to_major.clone()),
            other => {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "operand {idx} has invalid 2D minor_to_major layout {other:?}"
                    ),
                });
            }
        }
    }
    if req.has_inplace_accumulator {
        match req.operands[2].minor_to_major.as_slice() {
            [] | [1, 0] | [0, 1] => operand_layouts.push(vec![1, 0]),
            other => {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "operand 2 (C_in) has invalid 2D minor_to_major layout {other:?}"
                    ),
                });
            }
        }
    }
    let result_layouts = vec![vec![1, 0]];
    let output_aliases = if req.has_inplace_accumulator {
        vec![OutputAlias {
            result_index: 0,
            operand_index: 2,
        }]
    } else {
        Vec::new()
    };

    let mut dw = DigestWriter::new(b"rime.xla.plan.v1");
    dw.write_u16(target_sm.as_u16());
    dw.write_str(RIME_XLA_CUSTOM_CALL_TARGET);
    dw.write_bytes(&backend_config);
    for l in &operand_layouts {
        dw.write_u32(l.len() as u32);
        for &a in l {
            dw.write_u32(a);
        }
    }
    for l in &result_layouts {
        dw.write_u32(l.len() as u32);
        for &a in l {
            dw.write_u32(a);
        }
    }
    for alias in &output_aliases {
        dw.write_u32(alias.result_index);
        dw.write_u32(alias.operand_index);
    }
    let (plan_digest, _) = dw.finalize();

    Ok(PlanOutcome::Accepted(RegionPlanResponse {
        plan_digest,
        custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.to_string(),
        operand_layouts,
        result_layouts,
        output_aliases,
        backend_config,
    }))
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

/// Pure checked grid derivation for non-empty `(m, n)` BF16 GEMM outputs.
pub const fn validated_gemm_leaf_grid_dims_opt(m: u64, n: u64) -> Option<[u32; 3]> {
    if m == 0 || n == 0 {
        return None;
    }
    Some(rime_ptx::leaf::gemm_leaf_grid_dims(m, n))
}

pub(crate) fn validated_gemm_leaf_grid_dims(m: u64, n: u64) -> Result<[u32; 3], String> {
    validated_gemm_leaf_grid_dims_opt(m, n).ok_or_else(|| {
        format!("bf16 GEMM leaf requires non-empty output dimensions (got M={m}, N={n})")
    })
}

/// Returns `true` iff a `rows x cols` BF16 matrix fits in `u64` bytes (`rows * cols * 2 <= u64::MAX`).
pub const fn bf16_tensor_bytes_fit(rows: u64, cols: u64) -> bool {
    match rows.checked_mul(cols) {
        Some(elems) => elems.checked_mul(2).is_some(),
        None => false,
    }
}

/// Identifies the first BF16 GEMM operand whose byte size (`rows * cols * 2`) overflows `u64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bf16MatrixOverflow {
    MatrixA,
    MatrixB,
    MatrixC,
}

/// Returns `None` iff all three BF16 GEMM operands `A(m,k)`, `B(k,n)`, `C(m,n)` fit in `u64`
/// bytes; otherwise returns the first overflowing operand.
pub const fn first_bf16_matrix_byte_overflow(
    m: u64,
    n: u64,
    k: u64,
) -> Option<Bf16MatrixOverflow> {
    if !bf16_tensor_bytes_fit(m, k) {
        return Some(Bf16MatrixOverflow::MatrixA);
    }
    if !bf16_tensor_bytes_fit(k, n) {
        return Some(Bf16MatrixOverflow::MatrixB);
    }
    if !bf16_tensor_bytes_fit(m, n) {
        return Some(Bf16MatrixOverflow::MatrixC);
    }
    None
}

pub(crate) fn check_bf16_matrix_byte_bounds(
    m: u64,
    n: u64,
    k: u64,
    composite: &str,
) -> Result<(), XlaError> {
    let Some(which) = first_bf16_matrix_byte_overflow(m, n, k) else {
        return Ok(());
    };
    let (label, rows, cols) = match which {
        Bf16MatrixOverflow::MatrixA => ("A", m, k),
        Bf16MatrixOverflow::MatrixB => ("B", k, n),
        Bf16MatrixOverflow::MatrixC => ("C", m, n),
    };
    Err(XlaError::InvalidContract {
        composite: composite.to_string(),
        detail: format!("bf16 operand {label} ({rows}x{cols}) byte size overflows u64"),
    })
}

pub const fn supports_bf16_gemm_leaf(target: TargetSm) -> bool {
    matches!(
        target,
        TargetSm::Sm80
            | TargetSm::Sm86
            | TargetSm::Sm87
            | TargetSm::Sm89
            | TargetSm::Sm90
            | TargetSm::Sm90a
            | TargetSm::Sm100
            | TargetSm::Sm100a
            | TargetSm::Sm103
            | TargetSm::Sm103a
            | TargetSm::Sm110
            | TargetSm::Sm110a
            | TargetSm::Sm120
            | TargetSm::Sm120a
            | TargetSm::Sm121
            | TargetSm::Sm121a
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{ArchSuffix, DeviceTarget, TensorDesc};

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
                composite_name: COMPOSITE_GEMM_BF16_LEAF.into(),
                composite_version: 1,
                target: b300_target(driver_ptx.0, driver_ptx.1),
                operands: vec![
                    TensorDesc {
                        dtype: Dtype::Bf16,
                        dims: vec![16, 19],
                        minor_to_major: Vec::new(),
                    },
                    TensorDesc {
                        dtype: Dtype::Bf16,
                        dims: vec![k_b, 32],
                        minor_to_major: Vec::new(),
                    },
                ],
                results: vec![TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![16, 32],
                    minor_to_major: Vec::new(),
                }],
                attrs,
                has_inplace_accumulator: false,
            }
        };

        // sm_103a requires PTX 8.8 -> driver 8.5 declines cleanly.
        assert!(matches!(
            plan_region(&base_req((8, 5), 19, Vec::new())).unwrap(),
            PlanOutcome::Declined(_)
        ));
        // Unspecified driver (0, 0) for AOT compile succeeds.
        assert!(matches!(
            plan_region(&base_req((0, 0), 19, Vec::new())).unwrap(),
            PlanOutcome::Accepted(_)
        ));
        // Duplicate attribute rejected as contract violation.
        assert!(matches!(
            plan_region(&base_req(
                (8, 8),
                19,
                vec![
                    ("transpose_a".into(), AttrValue::Bool(false)),
                    ("transpose_a".into(), AttrValue::Bool(true)),
                ],
            )),
            Err(XlaError::InvalidContract { .. })
        ));
        // Contracting K mismatch rejected as contract violation.
        assert!(matches!(
            plan_region(&base_req((8, 8), 20, Vec::new())),
            Err(XlaError::InvalidContract { .. })
        ));

        // Zero-sized outputs decline cleanly; M = 1,048,576 wraps via 2D grid-stride tiling.
        let mut zero_m = base_req((8, 8), 19, Vec::new());
        zero_m.operands[0].dims = vec![0, 19];
        zero_m.results[0].dims = vec![0, 32];
        assert!(matches!(
            plan_region(&zero_m).unwrap(),
            PlanOutcome::Declined(_)
        ));
        let mut huge_m = base_req((8, 8), 19, Vec::new());
        huge_m.operands[0].dims = vec![65_536 * 16, 19];
        huge_m.results[0].dims = vec![65_536 * 16, 32];
        assert!(matches!(
            plan_region(&huge_m).unwrap(),
            PlanOutcome::Accepted(_)
        ));
        assert_eq!(
            validated_gemm_leaf_grid_dims(65_536 * 16, 32).unwrap(),
            [2, rime_ptx::leaf::CUDA_MAX_GRID_Y, 1]
        );

        // Non-permutation minor_to_major rejected as contract violation.
        let mut bad_layout = base_req((8, 8), 19, Vec::new());
        bad_layout.operands[0].minor_to_major = vec![1, 1];
        assert!(matches!(
            plan_region(&bad_layout),
            Err(XlaError::InvalidContract { .. })
        ));
    }
}
