//! Equation and non-language proof transfer and refinement (`proofs::transfer`).

use super::{
    Apart, DtypeInfo, Magnitude, NOWHERE, NonLangProofOp, ProofError, RefineProofOp, UNIT, WHOLE,
    apart_bound_checked, concat_facts, count_log2_ceil, extremes_checked, held_apart, keeps_sign,
    nan_guard_apart, normalize_sign, pow2_f64, power_apart, shared_sign, side_matches,
    transcendental_apart, validate_sign, within, NOTHING,
};

fn is_bounded_op(name: &str) -> bool {
    matches!(name, "tanh" | "logistic" | "sin" | "cos" | "erf")
}

fn is_integral_op(name: &str) -> bool {
    matches!(name, "floor" | "ceil" | "round")
}

fn is_bitwise_op(name: &str) -> bool {
    matches!(name, "and" | "or" | "xor" | "not")
}

fn is_comparison_op(name: &str) -> bool {
    matches!(name, "lt" | "le" | "eq" | "ne" | "ge" | "gt")
}

fn is_apart_bounded_op(name: &str) -> bool {
    matches!(name, "div" | "sqrt" | "rsqrt" | "log" | "log2" | "pow")
}

fn keeps_magnitude_op(name: &str) -> bool {
    matches!(
        name,
        "neg"
            | "abs"
            | "broadcast_in_dim"
            | "reshape"
            | "transpose"
            | "squeeze"
            | "reduce_max"
            | "reduce_min"
            | "convert_element_type"
    )
}

fn keeps_sign_op(name: &str) -> bool {
    matches!(
        name,
        "broadcast_in_dim"
            | "reshape"
            | "transpose"
            | "squeeze"
            | "reduce_max"
            | "reduce_min"
            | "convert_element_type"
    )
}

/// Optional NaN-guard subtraction metadata for `select_n(ne(u - v, u - v), false_val, true_val)`.
#[derive(Debug, Clone, Copy)]
pub struct NanGuardContext {
    pub left_apart: Apart,
    pub left_bound: Option<Magnitude>,
    pub right_apart: Apart,
    pub right_bound: Option<Magnitude>,
    pub true_matches_sub_operand_or_sum: bool,
}

/// Native Rust non-language equation fact transfer (`Slice`, `DynamicSlice`, `StopGradient`,
/// `Concatenate`), taking a closed `NonLangProofOp` tag classified strictly by `jax.lax`
/// primitive identity (never by arbitrary string name).
pub fn transfer_nonlang_proof(
    op: NonLangProofOp,
    out_dtype: Option<DtypeInfo>,
    out_rank: usize,
    concat_dim: Option<usize>,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
) -> Result<(Option<Magnitude>, Apart), ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for operand in operands {
        validate_sign(operand.sign)?;
    }
    match op {
        NonLangProofOp::Slice | NonLangProofOp::DynamicSlice | NonLangProofOp::StopGradient => {
            if operands.is_empty() {
                return Err(ProofError::InvalidArity {
                    op: match op {
                        NonLangProofOp::Slice => "slice",
                        NonLangProofOp::DynamicSlice => "dynamic_slice",
                        NonLangProofOp::StopGradient => "stop_gradient",
                        NonLangProofOp::Concatenate => "concatenate",
                    },
                    expected: 1,
                    got: 0,
                });
            }
            Ok((bounds[0], operands[0]))
        }
        NonLangProofOp::Concatenate => {
            if out_dtype.is_none_or(|dt| dt.is_opaque()) {
                return Ok((None, NOWHERE));
            }
            let keep_unit = out_rank > 0 && concat_dim != Some(out_rank - 1);
            Ok(concat_facts(operands, bounds, out_dtype, keep_unit))
        }
    }
}

/// Complete native Rust equation proof transfer (`(bound, apart)`), replacing Python
/// `_prove_equation`, `_bounded`, `_real_bound`, `_apart`, and `_float_apart`.
#[allow(clippy::too_many_arguments)]
pub fn transfer_equation_proof(
    name: &str,
    out_dtype: DtypeInfo,
    src_dtype: Option<DtypeInfo>,
    any_complex_input: bool,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
    reduced_count: Option<u64>,
    int_power: Option<i64>,
    dot_contracted_len: Option<u64>,
    dot_slack: Option<i64>,
) -> Result<(Option<Magnitude>, Apart), ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for op in operands {
        validate_sign(op.sign)?;
    }
    if out_dtype.is_opaque() {
        return Ok((None, NOWHERE));
    }

    // 1. Magnitude bound (`_prove_equation`'s exp-of-nonpositive shortcut + `_bounded` + `_real_bound`).
    let exponentiated = matches!(name, "exp" | "exp2") && !operands.is_empty() && operands[0].sign < 0;
    let bound = if exponentiated {
        Some(UNIT + 1)
    } else if out_dtype.is_bool {
        Some(UNIT)
    } else {
        let real_bound = compute_real_bound(
            name,
            out_dtype,
            !any_complex_input,
            operands,
            bounds,
            reduced_count,
            int_power,
            dot_contracted_len,
            dot_slack,
        )?;
        if out_dtype.is_integer {
            let full = out_dtype.integer_range();
            let from_unsigned = src_dtype.is_some_and(|dt| dt.is_integer && !dt.is_signed);
            let wraps = !out_dtype.is_signed
                && (matches!(name, "neg" | "sub")
                    || (name == "convert_element_type" && !from_unsigned));
            if is_bitwise_op(name) || wraps {
                Some(full)
            } else {
                real_bound.map(|r| r.min(full))
            }
        } else {
            real_bound
        }
    };

    // 2. Apart fact (`_apart` + `_float_apart`).
    let proved = if !out_dtype.is_floating {
        let kept = keeps_sign_op(name)
            && !operands.is_empty()
            && (name != "convert_element_type"
                || src_dtype.is_some_and(|src| keeps_sign(&src, &out_dtype)))
            && !(name.starts_with("reduce_") && reduced_count.unwrap_or(0) < 1);
        let all_finite = operands.iter().all(|h| h.finite);
        let mut base = if kept { operands[0] } else { WHOLE };
        base.finite = all_finite;
        held_apart(base, Some(out_dtype))
    } else if operands.is_empty() {
        NOWHERE
    } else {
        let raw = compute_float_apart(
            name,
            out_dtype,
            src_dtype,
            operands,
            bounds,
            reduced_count,
            int_power,
        )?;
        let preserves_finiteness = matches!(
            name,
            "neg"
                | "abs"
                | "broadcast_in_dim"
                | "reshape"
                | "transpose"
                | "squeeze"
                | "reduce_max"
                | "reduce_min"
                | "max"
                | "min"
                | "clamp"
                | "select_n"
        ) || (name == "convert_element_type"
            && src_dtype.is_some_and(|src| {
                src.is_floating
                    && (src.maxexp < out_dtype.maxexp
                        || (src.maxexp == out_dtype.maxexp && src.nmant <= out_dtype.nmant))
            }));
        let finite = raw.finite && (within(bound, &out_dtype) || preserves_finiteness);
        let dyadic_scale = (name == "broadcast_in_dim" && operands[0].dyadic_scale)
            || (name == "select_n"
                && operands.len() > 1
                && operands[1..].iter().all(|h| h.dyadic_scale));
        let updated = Apart {
            number: raw.number || finite,
            finite,
            dyadic_scale,
            ..raw
        };
        held_apart(updated, Some(out_dtype))
    };

    Ok((if proved.finite { bound } else { None }, proved))
}

/// Deep equation proof refinement replacing Python `_deep_refine` + `_nan_guard_apart`,
/// dispatched on closed `RefineProofOp` tags classified by `jax.lax` primitive identity.
#[allow(clippy::too_many_arguments)]
pub fn refine_equation_proof(
    op: RefineProofOp,
    out_dtype: Option<DtypeInfo>,
    src_apart: Option<Apart>,
    select_false_apart: Option<Apart>,
    bound: Option<Magnitude>,
    mut proved: Apart,
    nan_guard: Option<NanGuardContext>,
    src_is_logistic: bool,
) -> (Option<Magnitude>, Apart) {
    if op == RefineProofOp::ConvertElementType
        && proved.finite
        && src_apart.is_some_and(|a| a.unit_norm)
        && out_dtype.is_some_and(|dt| dt.is_floating && dt.itemsize >= 2)
    {
        proved.unit_norm = true;
    }
    if op == RefineProofOp::SelectN
        && let (Some(false_apart), Some(ng)) = (select_false_apart, nan_guard)
        && let Some(guarded) = nan_guard_apart(
            ng.left_apart,
            ng.left_bound,
            ng.right_apart,
            ng.right_bound,
            false_apart,
            ng.true_matches_sub_operand_or_sum,
        )
    {
        proved = if out_dtype.is_some() {
            held_apart(guarded, out_dtype)
        } else {
            guarded
        };
    }
    if op == RefineProofOp::Log && src_is_logistic {
        proved.sign = -1;
    }
    (bound, proved)
}

#[allow(clippy::too_many_arguments)]
fn compute_real_bound(
    name: &str,
    out_dtype: DtypeInfo,
    is_real: bool,
    apart: &[Apart],
    operands: &[Option<Magnitude>],
    reduced_count: Option<u64>,
    int_power: Option<i64>,
    dot_contracted_len: Option<u64>,
    dot_slack: Option<i64>,
) -> Result<Option<Magnitude>, ProofError> {
    if is_bitwise_op(name) {
        return Ok(None);
    }
    if is_comparison_op(name) || matches!(name, "is_finite" | "sign") {
        return Ok(Some(UNIT));
    }
    if is_bounded_op(name) && is_real {
        return Ok(Some(UNIT + 1));
    }
    if is_apart_bounded_op(name)
        || (name == "integer_pow" && int_power.is_some_and(|p| p < 1))
    {
        return if is_real {
            apart_bound_checked(name, operands, apart, &out_dtype, int_power)
        } else {
            Ok(None)
        };
    }
    if name == "clamp" {
        if operands.len() != 3 {
            return Err(ProofError::InvalidArity {
                op: "clamp",
                expected: 3,
                got: operands.len(),
            });
        }
        return Ok(match (operands[0], operands[2]) {
            (Some(lo), Some(hi)) => Some(lo.max(hi)),
            _ => None,
        });
    }
    if name == "select_n" {
        if operands.len() < 2 {
            return Ok(None);
        }
        let cases = &operands[1..];
        let mut max_b: Option<Magnitude> = None;
        for &c in cases {
            let Some(v) = c else {
                return Ok(None);
            };
            max_b = Some(match max_b {
                Some(m) => m.max(v),
                None => v,
            });
        }
        return Ok(max_b);
    }
    if operands.is_empty() || operands.iter().any(Option::is_none) {
        return Ok(None);
    }
    let given: Vec<Magnitude> = operands.iter().filter_map(|&b| b).collect();
    match name {
        "add" | "sub" => {
            let m = given.iter().copied().max().unwrap_or(NOTHING);
            Ok(Some(m.saturating_add(1)))
        }
        "mul" => {
            if given.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "mul",
                    expected: 2,
                    got: given.len(),
                });
            }
            Ok(Some(given[0].saturating_add(given[1])))
        }
        "max" | "min" => {
            let losing: i8 = if name == "min" { 1 } else { -1 };
            let mut best = given.iter().copied().max().unwrap_or(NOTHING);
            if given.len() == 2 {
                for at in 0..2 {
                    if apart[at].sign == losing {
                        best = best.min(given[1 - at]);
                    }
                }
            }
            Ok(Some(best))
        }
        "reduce_max" | "reduce_min" => {
            if reduced_count.unwrap_or(0) < 1 {
                Ok(None)
            } else {
                Ok(Some(given[0]))
            }
        }
        n if keeps_magnitude_op(n) => Ok(Some(given[0])),
        n if is_integral_op(n) => Ok(Some(given[0].max(UNIT))),
        "square" => Ok(Some(given[0].saturating_mul(2))),
        "integer_pow" => {
            if let Some(p) = int_power
                && p >= 1
            {
                Ok(Some(p.saturating_mul(given[0])))
            } else {
                Ok(None)
            }
        }
        "exp" | "exp2" => {
            if given[0] <= 6 {
                let scale = if name == "exp" {
                    std::f64::consts::LOG2_E
                } else {
                    1.0
                };
                let exp_val = pow2_f64(given[0].clamp(-1074, 6) as i32) * scale;
                Ok(Some((exp_val.floor() as i64).saturating_add(1)))
            } else {
                Ok(None)
            }
        }
        "log1p" => {
            if side_matches(apart[0], Some(given[0]), 1) {
                Ok(Some(if given[0] == NOTHING {
                    NOTHING
                } else {
                    given[0].saturating_add(1)
                }))
            } else {
                Ok(None)
            }
        }
        "reduce_sum" => {
            let n = reduced_count.unwrap_or(1);
            Ok(Some(given[0].saturating_add(count_log2_ceil(n))))
        }
        "dot_general" => {
            if given.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "dot_general",
                    expected: 2,
                    got: given.len(),
                });
            }
            let (Some(clen), Some(slack)) = (dot_contracted_len, dot_slack) else {
                return Ok(None);
            };
            Ok(Some(
                given[0]
                    .saturating_add(given[1])
                    .saturating_add(count_log2_ceil(clen))
                    .saturating_add(slack),
            ))
        }
        _ => Ok(None),
    }
}

fn compute_float_apart(
    name: &str,
    out_dtype: DtypeInfo,
    src_dtype: Option<DtypeInfo>,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
    reduced_count: Option<u64>,
    int_power: Option<i64>,
) -> Result<Apart, ProofError> {
    let first = operands[0];
    let numbers = operands.iter().all(|h| h.number);
    let finite = operands.iter().all(|h| h.finite);
    let all_floors = operands.iter().all(|h| h.floor.is_some());
    match name {
        "add" | "sub" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: if name == "add" { "add" } else { "sub" },
                    expected: 2,
                    got: operands.len(),
                });
            }
            let shifted = if name == "add" {
                [operands[0], operands[1]]
            } else {
                let mut rhs = operands[1];
                rhs.sign = -normalize_sign(rhs.sign);
                [operands[0], rhs]
            };
            let sign = shared_sign(&shifted, &bounds[..2]);
            let floor = if sign != 0 {
                operands[..2].iter().filter_map(|h| h.floor).max()
            } else {
                None
            };
            Ok(Apart {
                floor,
                sign,
                number: numbers && (finite || sign != 0),
                finite,
                ..NOWHERE
            })
        }
        "mul" => {
            let floor = if all_floors {
                Some(
                    operands
                        .iter()
                        .filter_map(|h| h.floor)
                        .fold(0i64, i64::saturating_add),
                )
            } else {
                None
            };
            let sign = operands
                .iter()
                .fold(1i8, |acc, h| acc * normalize_sign(h.sign));
            Ok(Apart {
                floor,
                sign,
                number: numbers && (finite || all_floors),
                finite,
                ..NOWHERE
            })
        }
        "div" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "div",
                    expected: 2,
                    got: operands.len(),
                });
            }
            let (dividend, divisor) = (operands[0], operands[1]);
            let apart = divisor.floor.is_some();
            let floor = match (dividend.floor, bounds[1]) {
                (Some(f0), Some(b1)) if divisor.finite && b1 != NOTHING => {
                    Some(f0.saturating_sub(b1))
                }
                _ => None,
            };
            Ok(Apart {
                floor,
                sign: if apart {
                    normalize_sign(dividend.sign) * normalize_sign(divisor.sign)
                } else {
                    0
                },
                number: numbers
                    && (apart || dividend.floor.is_some())
                    && (dividend.finite || divisor.finite),
                finite: dividend.finite && divisor.number && apart,
                ..NOWHERE
            })
        }
        "pow" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "pow",
                    expected: 2,
                    got: operands.len(),
                });
            }
            let (base, exponent) = (operands[0], operands[1]);
            let held = base.positive() && base.finite && exponent.finite;
            Ok(Apart {
                floor: None,
                sign: if base.positive() { 1 } else { 0 },
                number: held,
                finite: held,
                ..NOWHERE
            })
        }
        "max" | "min" | "clamp" => extremes_checked(name, operands, bounds),
        "select_n" => {
            if operands.len() < 2 {
                return Err(ProofError::InvalidArity {
                    op: "select_n",
                    expected: 2,
                    got: operands.len(),
                });
            }
            let cases = &operands[1..];
            let case_bounds = &bounds[1..];
            let floor = if cases.iter().all(|h| h.floor.is_some()) {
                cases.iter().filter_map(|h| h.floor).min()
            } else {
                None
            };
            let mut nz_count = 0usize;
            let mut nz_found = 0usize;
            let mut nz_min: Option<Magnitude> = None;
            for (&h, &b) in cases.iter().zip(case_bounds.iter()) {
                if b != Some(NOTHING) {
                    nz_count += 1;
                    if let Some(f) = h.floor.or(h.nonzero_floor) {
                        nz_found += 1;
                        nz_min = Some(match nz_min {
                            Some(cur) => cur.min(f),
                            None => f,
                        });
                    }
                }
            }
            let nonzero_floor = if nz_found == nz_count { nz_min } else { None };
            Ok(Apart {
                floor,
                sign: shared_sign(cases, case_bounds),
                number: cases.iter().all(|h| h.number),
                finite: cases.iter().all(|h| h.finite),
                unit_norm: false,
                dyadic_scale: false,
                nonzero_floor,
            })
        }
        "neg" => Ok(Apart {
            sign: -normalize_sign(first.sign),
            ..first
        }),
        "sign" => Ok(Apart {
            floor: if first.floor.is_some() { Some(0) } else { None },
            sign: first.sign,
            number: first.number,
            finite: first.number,
            ..NOWHERE
        }),
        "abs" => Ok(Apart { sign: 1, ..first }),
        "square" => Ok(power_apart(2, first, bounds[0], &out_dtype)),
        "integer_pow" => {
            let p = int_power.ok_or(ProofError::InvalidDomain(
                "integer_pow requires int_power parameter",
            ))?;
            Ok(power_apart(p, first, bounds[0], &out_dtype))
        }
        "exp" | "exp2" | "sqrt" | "rsqrt" | "logistic" | "log" | "log2" | "log1p" => {
            Ok(transcendental_apart(name, first, bounds[0]))
        }
        "dot_general" => Ok(Apart {
            floor: None,
            sign: 0,
            number: false,
            finite,
            ..NOWHERE
        }),
        n if is_bounded_op(n) => {
            let held = if matches!(n, "tanh" | "erf") {
                first.number
            } else {
                first.finite
            };
            Ok(Apart {
                floor: None,
                sign: 0,
                number: held,
                finite: held,
                ..NOWHERE
            })
        }
        n if is_integral_op(n) => Ok(Apart {
            floor: None,
            sign: 0,
            number: first.number,
            finite: first.finite,
            ..NOWHERE
        }),
        n if keeps_sign_op(n) => {
            if n.starts_with("reduce_") && reduced_count.unwrap_or(0) < 1 {
                return Ok(NOWHERE);
            }
            if n == "convert_element_type"
                && !src_dtype.is_some_and(|src| keeps_sign(&src, &out_dtype))
            {
                return Ok(Apart {
                    floor: None,
                    sign: 0,
                    unit_norm: false,
                    ..first
                });
            }
            let src_floating = src_dtype.is_some_and(|src| src.is_floating);
            Ok(if src_floating {
                Apart {
                    unit_norm: false,
                    ..first
                }
            } else {
                Apart {
                    floor: None,
                    unit_norm: false,
                    ..first
                }
            })
        }
        "reduce_sum" => {
            if reduced_count.unwrap_or(0) < 1 {
                return Ok(WHOLE);
            }
            Ok(Apart {
                floor: if first.sign != 0 { first.floor } else { None },
                sign: first.sign,
                number: first.number && first.sign != 0,
                finite: first.finite,
                ..NOWHERE
            })
        }
        _ => Ok(NOWHERE),
    }
}
