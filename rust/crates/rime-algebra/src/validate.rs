//! Lean-proved solver-boundary validator adapter over [`kernel`].
//!
//! Every extracted `Term`, `Token`/`Affine`, and `Chunk` DAG passes through the Aeneas -> Lean 4
//! verified checking core in [`kernel`] (`check_layout`, `type_term_dag`, `sort_dag`). This module
//! contains only the thin contract builder mapping [`RegionPriceSpec`] onto [`kernel::TermContract`]
//! and closed primitive symbol conversions; zero duplicated shape, dtype, layout, or phase-scoping
//! logic lives here.

pub mod choice;
pub mod optimal;
pub mod search;
pub mod kernel;
pub mod replay;

use thiserror::Error;

pub use kernel::{
    Aval, BinaryPrim, CheckedDag, CheckedOp, ComparePrim, DotContract, DtypeInfo, DtypeKind, Fault,
    Language, NodeType, ParamContract, ParamPrim, ReducePrim, Rejected, ShapedPrim, Sides,
    TermContract, UnaryPrim, check_layout, sort_dag, type_term_dag,
};

use crate::pricing::{ParamPriceInfo, RegionPriceSpec, ShapedParamKind};

/// Error returned when an extracted DAG or frozen validation contract fails boundary verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ValidationError {
    #[error("extracted checked DAG rejected at node {node}: {fault:?}")]
    Kernel { node: usize, fault: Fault },
    #[error("invalid frozen validation contract: {0}")]
    InvalidContract(String),
}

impl From<Rejected> for ValidationError {
    fn from(rej: Rejected) -> Self {
        Self::Kernel {
            node: rej.node,
            fault: rej.fault,
        }
    }
}

/// Parses a `TermBinary` symbol (JAX binary primitive, contracted FMA alias, or `rescale`).
pub fn parse_binary_prim(sym: &str) -> Option<BinaryPrim> {
    match sym {
        "add" => Some(BinaryPrim::Add),
        "sub" => Some(BinaryPrim::Sub),
        "mul" => Some(BinaryPrim::Mul),
        "div" => Some(BinaryPrim::Div),
        "max" => Some(BinaryPrim::Max),
        "min" => Some(BinaryPrim::Min),
        "atan2" => Some(BinaryPrim::Atan2),
        "rem" => Some(BinaryPrim::Rem),
        "nextafter" => Some(BinaryPrim::Nextafter),
        "pow" => Some(BinaryPrim::Pow),
        "and" => Some(BinaryPrim::And),
        "or" => Some(BinaryPrim::Or),
        "xor" => Some(BinaryPrim::Xor),
        "fadd" => Some(BinaryPrim::Fadd),
        "fsub" => Some(BinaryPrim::Fsub),
        "fmul" => Some(BinaryPrim::Fmul),
        "rescale" => Some(BinaryPrim::Rescale),
        _ => None,
    }
}

/// Canonical string symbol for a [`BinaryPrim`].
pub const fn binary_prim_str(prim: BinaryPrim) -> &'static str {
    match prim {
        BinaryPrim::Add => "add",
        BinaryPrim::Sub => "sub",
        BinaryPrim::Mul => "mul",
        BinaryPrim::Div => "div",
        BinaryPrim::Max => "max",
        BinaryPrim::Min => "min",
        BinaryPrim::Atan2 => "atan2",
        BinaryPrim::Rem => "rem",
        BinaryPrim::Nextafter => "nextafter",
        BinaryPrim::Pow => "pow",
        BinaryPrim::And => "and",
        BinaryPrim::Or => "or",
        BinaryPrim::Xor => "xor",
        BinaryPrim::Fadd => "fadd",
        BinaryPrim::Fsub => "fsub",
        BinaryPrim::Fmul => "fmul",
        BinaryPrim::Rescale => "rescale",
    }
}

/// Parses a `TermCompare` symbol.
pub fn parse_compare_prim(sym: &str) -> Option<ComparePrim> {
    match sym {
        "lt" => Some(ComparePrim::Lt),
        "le" => Some(ComparePrim::Le),
        "eq" => Some(ComparePrim::Eq),
        "ne" => Some(ComparePrim::Ne),
        "ge" => Some(ComparePrim::Ge),
        "gt" => Some(ComparePrim::Gt),
        _ => None,
    }
}

/// Canonical string symbol for a [`ComparePrim`].
pub const fn compare_prim_str(prim: ComparePrim) -> &'static str {
    match prim {
        ComparePrim::Lt => "lt",
        ComparePrim::Le => "le",
        ComparePrim::Eq => "eq",
        ComparePrim::Ne => "ne",
        ComparePrim::Ge => "ge",
        ComparePrim::Gt => "gt",
    }
}

/// Parses a `TermUnary` symbol.
pub fn parse_unary_prim(sym: &str) -> Option<UnaryPrim> {
    match sym {
        "sign" => Some(UnaryPrim::Sign),
        "integer_pow" => Some(UnaryPrim::IntegerPow),
        "square" => Some(UnaryPrim::Square),
        "erf_inv" => Some(UnaryPrim::ErfInv),
        "is_finite" => Some(UnaryPrim::IsFinite),
        "optimization_barrier" => Some(UnaryPrim::OptimizationBarrier),
        "bitcast_convert_type" => Some(UnaryPrim::BitcastConvertType),
        "neg" => Some(UnaryPrim::Neg),
        "abs" => Some(UnaryPrim::Abs),
        "exp" => Some(UnaryPrim::Exp),
        "exp2" => Some(UnaryPrim::Exp2),
        "log" => Some(UnaryPrim::Log),
        "log2" => Some(UnaryPrim::Log2),
        "log1p" => Some(UnaryPrim::Log1p),
        "expm1" => Some(UnaryPrim::Expm1),
        "sqrt" => Some(UnaryPrim::Sqrt),
        "rsqrt" => Some(UnaryPrim::Rsqrt),
        "tanh" => Some(UnaryPrim::Tanh),
        "logistic" => Some(UnaryPrim::Logistic),
        "sin" => Some(UnaryPrim::Sin),
        "cos" => Some(UnaryPrim::Cos),
        "erf" => Some(UnaryPrim::Erf),
        "floor" => Some(UnaryPrim::Floor),
        "ceil" => Some(UnaryPrim::Ceil),
        "round" => Some(UnaryPrim::Round),
        "not" => Some(UnaryPrim::Not),
        _ => None,
    }
}

/// Canonical string symbol for a [`UnaryPrim`].
pub const fn unary_prim_str(prim: UnaryPrim) -> &'static str {
    match prim {
        UnaryPrim::Sign => "sign",
        UnaryPrim::IntegerPow => "integer_pow",
        UnaryPrim::Square => "square",
        UnaryPrim::ErfInv => "erf_inv",
        UnaryPrim::IsFinite => "is_finite",
        UnaryPrim::OptimizationBarrier => "optimization_barrier",
        UnaryPrim::BitcastConvertType => "bitcast_convert_type",
        UnaryPrim::Neg => "neg",
        UnaryPrim::Abs => "abs",
        UnaryPrim::Exp => "exp",
        UnaryPrim::Exp2 => "exp2",
        UnaryPrim::Log => "log",
        UnaryPrim::Log2 => "log2",
        UnaryPrim::Log1p => "log1p",
        UnaryPrim::Expm1 => "expm1",
        UnaryPrim::Sqrt => "sqrt",
        UnaryPrim::Rsqrt => "rsqrt",
        UnaryPrim::Tanh => "tanh",
        UnaryPrim::Logistic => "logistic",
        UnaryPrim::Sin => "sin",
        UnaryPrim::Cos => "cos",
        UnaryPrim::Erf => "erf",
        UnaryPrim::Floor => "floor",
        UnaryPrim::Ceil => "ceil",
        UnaryPrim::Round => "round",
        UnaryPrim::Not => "not",
    }
}

/// Parses a `TermShaped` symbol.
pub fn parse_shaped_prim(sym: &str) -> Option<ShapedPrim> {
    match sym {
        "broadcast_in_dim" => Some(ShapedPrim::BroadcastInDim),
        "reshape" => Some(ShapedPrim::Reshape),
        "transpose" => Some(ShapedPrim::Transpose),
        "squeeze" => Some(ShapedPrim::Squeeze),
        _ => None,
    }
}

/// Canonical string symbol for a [`ShapedPrim`].
pub const fn shaped_prim_str(prim: ShapedPrim) -> &'static str {
    match prim {
        ShapedPrim::BroadcastInDim => "broadcast_in_dim",
        ShapedPrim::Reshape => "reshape",
        ShapedPrim::Transpose => "transpose",
        ShapedPrim::Squeeze => "squeeze",
    }
}

/// Parses a `TermReduce` monoid symbol (`"sum"`, `"max"`, `"min"`).
pub fn parse_reduce_prim(monoid: &str) -> Option<ReducePrim> {
    match monoid {
        "sum" => Some(ReducePrim::Sum),
        "max" => Some(ReducePrim::Max),
        "min" => Some(ReducePrim::Min),
        _ => None,
    }
}

/// Canonical monoid string for a [`ReducePrim`].
pub const fn reduce_prim_str(prim: ReducePrim) -> &'static str {
    match prim {
        ReducePrim::Sum => "sum",
        ReducePrim::Max => "max",
        ReducePrim::Min => "min",
    }
}

/// Returns the canonical primitive or monoid symbol embedded inside a prim-bearing [`CheckedOp`],
/// or `None` for constructors without an embedded symbol.
pub const fn checked_op_prim_str(op: CheckedOp) -> Option<&'static str> {
    match op {
        CheckedOp::TermBinary(p) => Some(binary_prim_str(p)),
        CheckedOp::TermCompare(p) => Some(compare_prim_str(p)),
        CheckedOp::TermUnary(p) => Some(unary_prim_str(p)),
        CheckedOp::TermShaped(p) => Some(shaped_prim_str(p)),
        CheckedOp::TermReduce(p) => Some(reduce_prim_str(p)),
        _ => None,
    }
}

struct DtypeInterner {
    names: Vec<String>,
    infos: Vec<DtypeInfo>,
    bool_id: u32,
    float32_id: u32,
    float64_id: u32,
}

impl DtypeInterner {
    fn new() -> Self {
        let mut table = Self {
            names: Vec::new(),
            infos: Vec::new(),
            bool_id: 0,
            float32_id: 1,
            float64_id: 2,
        };
        table.bool_id = table.intern("bool");
        table.float32_id = table.intern("float32");
        table.float64_id = table.intern("float64");
        table
    }

    fn classify(&self, dt: &str) -> DtypeInfo {
        if dt.starts_with("prng_key") || dt.starts_with("key<") {
            return DtypeInfo {
                kind: DtypeKind::Extended,
                bits: 64,
                real: 0,
            };
        }
        if let Some(info) = rime_facts::op_work::DtypeInfo::from_name(dt) {
            let kind = if info.is_bool {
                DtypeKind::Bool
            } else if info.is_integer {
                if info.is_signed {
                    DtypeKind::Int
                } else {
                    DtypeKind::Uint
                }
            } else if info.is_floating {
                DtypeKind::Float
            } else if info.is_complex() {
                DtypeKind::Complex
            } else {
                DtypeKind::Opaque
            };
            let real = match dt {
                "complex64" => self.float32_id,
                "complex128" => self.float64_id,
                _ => 0,
            };
            return DtypeInfo {
                kind,
                bits: u32::from(info.bits),
                real,
            };
        }
        DtypeInfo {
            kind: DtypeKind::Opaque,
            bits: 0,
            real: 0,
        }
    }

    fn intern(&mut self, dt: &str) -> u32 {
        if let Some(idx) = self.names.iter().position(|n| n == dt) {
            return idx as u32;
        }
        let id = self.names.len() as u32;
        let info = self.classify(dt);
        self.names.push(dt.to_owned());
        self.infos.push(info);
        id
    }
}

fn unusable_param_contract() -> ParamContract {
    // `ParamPrim::Convert` with `out_dtype: None` is rejected by every constructor arm in
    // `kernel::term_node` (`convert_target` returns `None`, and no other op binds `Convert`).
    ParamContract {
        prim: ParamPrim::Convert,
        axes: Vec::new(),
        dims: Vec::new(),
        out_dtype: None,
        exponent: 0,
        dot: None,
    }
}

fn parse_registered_binary(sym: &str) -> Option<BinaryPrim> {
    let prim = parse_binary_prim(sym)?;
    match prim {
        BinaryPrim::Fadd | BinaryPrim::Fsub | BinaryPrim::Fmul | BinaryPrim::Rescale => None,
        other => Some(other),
    }
}

fn resolve_param_prim(p: &ParamPriceInfo) -> Option<ParamPrim> {
    if p.op_checked {
        let (kind, sym) = p.registered_op.as_ref()?;
        return match kind.as_str() {
            "binary" => {
                if sym == "add" && p.prim_name == "add_any" {
                    Some(ParamPrim::AddAny)
                } else {
                    parse_registered_binary(sym).map(ParamPrim::Binary)
                }
            }
            "comparison" => parse_compare_prim(sym).map(ParamPrim::Compare),
            "unary" => parse_unary_prim(sym).map(ParamPrim::Unary),
            "shape" => parse_shaped_prim(sym).map(ParamPrim::Shaped),
            "reduction" => parse_reduce_prim(sym).map(ParamPrim::Reduce),
            "cast" if sym == "convert_element_type" => Some(ParamPrim::Convert),
            "product" if sym == "dot_general" => Some(ParamPrim::Dot),
            _ => None,
        };
    }
    match p.prim_name.as_str() {
        "add_any" => Some(ParamPrim::AddAny),
        "convert_element_type" => Some(ParamPrim::Convert),
        "dot_general" => Some(ParamPrim::Dot),
        "reduce_sum" => Some(ParamPrim::Reduce(ReducePrim::Sum)),
        "reduce_max" => Some(ParamPrim::Reduce(ReducePrim::Max)),
        "reduce_min" => Some(ParamPrim::Reduce(ReducePrim::Min)),
        other => parse_shaped_prim(other)
            .map(ParamPrim::Shaped)
            .or_else(|| parse_registered_binary(other).map(ParamPrim::Binary))
            .or_else(|| parse_compare_prim(other).map(ParamPrim::Compare))
            .or_else(|| parse_unary_prim(other).map(ParamPrim::Unary)),
    }
}

fn build_param_contract(p: &ParamPriceInfo, dtypes: &mut DtypeInterner) -> ParamContract {
    let Some(prim) = resolve_param_prim(p) else {
        return unusable_param_contract();
    };
    let (axes, dims) = match prim {
        ParamPrim::Reduce(_) => (p.reduce_axes.clone(), Vec::new()),
        ParamPrim::Shaped(shaped) => {
            let expected_kind = match shaped {
                ShapedPrim::BroadcastInDim => ShapedParamKind::BroadcastInDim,
                ShapedPrim::Reshape => ShapedParamKind::Reshape,
                ShapedPrim::Transpose => ShapedParamKind::Transpose,
                ShapedPrim::Squeeze => ShapedParamKind::Squeeze,
            };
            if p.shaped_kind != expected_kind {
                return unusable_param_contract();
            }
            (p.shaped_axes.clone(), p.shaped_dims.clone())
        }
        _ => (Vec::new(), Vec::new()),
    };
    let out_dtype = match prim {
        ParamPrim::Convert
        | ParamPrim::Unary(UnaryPrim::BitcastConvertType)
        | ParamPrim::Binary(BinaryPrim::Mul) => {
            p.convert_new_dtype.as_deref().map(|dt| dtypes.intern(dt))
        }
        _ => None,
    };
    let exponent = match prim {
        ParamPrim::Unary(UnaryPrim::IntegerPow) => p.int_pow_exponent.unwrap_or(0),
        _ => 0,
    };
    let dot = match prim {
        ParamPrim::Dot => p.product.as_ref().map(|prod| DotContract {
            lhs_batch: prod.lhs_batch.clone(),
            rhs_batch: prod.rhs_batch.clone(),
            lhs_contracted: prod.lhs_contracted.clone(),
            rhs_contracted: prod.rhs_contracted.clone(),
            lhs_dtype: dtypes.intern(&prod.lhs_dtype),
            rhs_dtype: dtypes.intern(&prod.rhs_dtype),
            made_dtype: dtypes.intern(&prod.made_dtype),
        }),
        _ => None,
    };
    ParamContract {
        prim,
        axes,
        dims,
        out_dtype,
        exponent,
        dot,
    }
}

/// Expected root `(shape, dtype)` override passed to [`build_term_contract`] and
/// [`validate_checked_term_dag_with_spec`].
pub type ExpectedRootSpec = (Option<Vec<usize>>, Option<String>);

/// Builds a frozen [`kernel::TermContract`] directly from leaf, parameter, and literal tables
/// (shared by [`build_term_contract`] and target-independent equivalence checking).
#[allow(clippy::too_many_arguments)]
fn build_term_contract_parts(
    raw_leaves: &std::collections::BTreeMap<i64, crate::pricing::LeafPriceInfo>,
    raw_params: &[ParamPriceInfo],
    raw_lits: &[(Vec<usize>, String)],
    raw_states: &[(Vec<usize>, String)],
    rescaled_ops: &[String],
    expected_roots: Option<&[ExpectedRootSpec]>,
    trailing_roots: bool,
    markers: bool,
    allowed_state_sides: Option<&[u8]>,
) -> Result<TermContract, ValidationError> {
    let mut dtypes = DtypeInterner::new();

    let mut leaves = Vec::with_capacity(raw_leaves.len());
    for (expected_idx, (&leaf_idx, info)) in raw_leaves.iter().enumerate() {
        if leaf_idx != expected_idx as i64 {
            return Err(ValidationError::InvalidContract(format!(
                "non-dense leaf table: expected leaf index {expected_idx}, got {leaf_idx}"
            )));
        }
        let dtype = dtypes.intern(&info.dtype);
        leaves.push(Aval {
            dims: info.shape.clone(),
            dtype,
        });
    }

    let mut literals = Vec::with_capacity(raw_lits.len());
    for (shape, dt) in raw_lits {
        let dtype = dtypes.intern(dt);
        literals.push(Aval {
            dims: shape.clone(),
            dtype,
        });
    }

    let mut states = Vec::with_capacity(raw_states.len());
    for (shape, dt) in raw_states {
        let dtype = dtypes.intern(dt);
        states.push(Aval {
            dims: shape.clone(),
            dtype,
        });
    }

    let mut params = Vec::with_capacity(raw_params.len());
    for p in raw_params {
        params.push(build_param_contract(p, &mut dtypes));
    }

    let mut rescaled = Vec::with_capacity(rescaled_ops.len());
    for sym in rescaled_ops {
        match sym.as_str() {
            "exp" => rescaled.push(UnaryPrim::Exp),
            "exp2" => rescaled.push(UnaryPrim::Exp2),
            other => {
                return Err(ValidationError::InvalidContract(format!(
                    "unsupported rescaled exponential {other:?}"
                )));
            }
        }
    }

    let (roots, allow_trailing) = match expected_roots {
        Some(expected) => {
            let mut out = Vec::with_capacity(expected.len());
            for (idx, (sh_opt, dt_opt)) in expected.iter().enumerate() {
                let dims = sh_opt.clone().ok_or_else(|| {
                    ValidationError::InvalidContract(format!(
                        "missing shape on expected root {idx}"
                    ))
                })?;
                let dt = dt_opt.as_deref().ok_or_else(|| {
                    ValidationError::InvalidContract(format!(
                        "missing dtype on expected root {idx}"
                    ))
                })?;
                let dtype = dtypes.intern(dt);
                out.push(Aval { dims, dtype });
            }
            (out, trailing_roots)
        }
        None => (Vec::new(), true),
    };

    let root_sides = match allowed_state_sides {
        Some(masks) => {
            let mut out = Vec::with_capacity(masks.len());
            for (idx, &mask) in masks.iter().enumerate() {
                if (mask & !0b11) != 0 {
                    return Err(ValidationError::InvalidContract(format!(
                        "invalid state-side mask {mask:#x} at root {idx}"
                    )));
                }
                out.push(Sides {
                    first: (mask & 0b01) != 0,
                    second: (mask & 0b10) != 0,
                });
            }
            Some(out)
        }
        None => None,
    };

    Ok(TermContract {
        dtypes: dtypes.infos,
        bool_dtype: dtypes.bool_id,
        leaves,
        literals,
        states,
        params,
        roots,
        trailing_roots: allow_trailing,
        rescaled,
        markers,
        root_sides,
    })
}

/// Builds a frozen [`kernel::TermContract`] directly from [`RegionPriceSpec`].
pub fn build_term_contract(
    spec: &RegionPriceSpec,
    expected_root_override: Option<&[ExpectedRootSpec]>,
    trailing_roots: bool,
) -> Result<TermContract, ValidationError> {
    build_term_contract_parts(
        &spec.leaves,
        &spec.params,
        spec.literals.as_deref().unwrap_or(&[]),
        &spec.states,
        &spec.rescaled_ops,
        expected_root_override.or(spec.expected_roots.as_deref()),
        trailing_roots,
        spec.forbid_derivation_markers,
        spec.allowed_state_sides.as_deref(),
    )
}

/// Builds a target-independent frozen [`kernel::TermContract`] for equational-certificate replay
/// on recognition equivalence queries (`native_check_equivalences`).
pub fn build_term_contract_for_equivalence(
    leaves: &std::collections::BTreeMap<i64, crate::pricing::LeafPriceInfo>,
    params: &[ParamPriceInfo],
    literals: &[(Vec<usize>, String)],
) -> Result<TermContract, ValidationError> {
    build_term_contract_parts(leaves, params, literals, &[], &[], None, true, false, None)
}

/// Validates an extracted `Term` [`CheckedDag`] against `spec` using the Lean-proved
/// [`kernel::type_term_dag`] pass.
pub fn validate_checked_term_dag_with_spec(
    dag: &CheckedDag,
    spec: &RegionPriceSpec,
    expected_root_override: Option<&[ExpectedRootSpec]>,
    trailing_roots: bool,
) -> Result<Vec<NodeType>, ValidationError> {
    let contract = build_term_contract(spec, expected_root_override, trailing_roots)?;
    type_term_dag(dag, &contract).map_err(ValidationError::from)
}

/// Validates an extracted `Token`/`Affine` [`CheckedDag`] using the Lean-proved
/// [`kernel::sort_dag`] pass.
pub fn validate_checked_token_dag(dag: &CheckedDag) -> Result<Vec<NodeType>, ValidationError> {
    sort_dag(dag, Language::Token).map_err(ValidationError::from)
}

/// Validates an extracted `Chunk` [`CheckedDag`] using the Lean-proved [`kernel::sort_dag`] pass.
pub fn validate_checked_chunk_dag(dag: &CheckedDag) -> Result<Vec<NodeType>, ValidationError> {
    sort_dag(dag, Language::Chunk).map_err(ValidationError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use rime_facts::catalog::target_by_sku;
    use rime_facts::op_work::FormsTable;
    use rime_facts::work::PricedTarget;

    use crate::pricing::{LeafPriceInfo, PriceSchedule};

    fn test_spec(leaves: Vec<(Vec<usize>, &str)>, params: Vec<ParamPriceInfo>) -> RegionPriceSpec {
        let target_spec = target_by_sku("h100", "sm_90a").expect("h100");
        let mut leaf_map = BTreeMap::new();
        for (i, (shape, dt)) in leaves.into_iter().enumerate() {
            leaf_map.insert(
                i as i64,
                LeafPriceInfo {
                    shape,
                    dtype: dt.to_owned(),
                    itemsize_override: None,
                    outside_work: None,
                },
            );
        }
        RegionPriceSpec {
            target: PricedTarget::new(target_spec).expect("priced target"),
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves: leaf_map,
            params,
            literals: Some(Vec::new()),
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        }
    }

    fn make_dag(nodes: &[(CheckedOp, &[usize])], strings: &[&str]) -> CheckedDag {
        let mut ops = Vec::with_capacity(nodes.len());
        let mut child_indptr = Vec::with_capacity(nodes.len() + 1);
        let mut child_indices = Vec::new();
        child_indptr.push(0);
        for &(op, ch) in nodes {
            ops.push(op);
            child_indices.extend_from_slice(ch);
            child_indptr.push(child_indices.len());
        }
        let mut str_bytes = Vec::new();
        let mut str_indptr = vec![0];
        for s in strings {
            str_bytes.extend_from_slice(s.as_bytes());
            str_indptr.push(str_bytes.len());
        }
        CheckedDag {
            root: ops.len().saturating_sub(1),
            ops,
            child_indptr,
            child_indices,
            str_bytes,
            str_indptr,
        }
    }

    #[test]
    fn adapter_maps_add_any_pow_extended_eq_and_unusable_foreign_slot_through_kernel() {
        let params = vec![
            ParamPriceInfo {
                prim_name: "add_any".into(),
                registered_op: Some(("binary".into(), "add".into())),
                op_checked: true,
                reduce_axes: vec![],
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: vec![],
                shaped_axes: vec![],
            },
            ParamPriceInfo {
                prim_name: "pow".into(),
                registered_op: Some(("binary".into(), "pow".into())),
                op_checked: true,
                reduce_axes: vec![],
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: vec![],
                shaped_axes: vec![],
            },
            ParamPriceInfo {
                prim_name: "foreign_add".into(),
                registered_op: None,
                op_checked: true,
                reduce_axes: vec![],
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: vec![],
                shaped_axes: vec![],
            },
            ParamPriceInfo {
                prim_name: "eq".into(),
                registered_op: Some(("comparison".into(), "eq".into())),
                op_checked: true,
                reduce_axes: vec![],
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: vec![],
                shaped_axes: vec![],
            },
        ];
        let spec = test_spec(
            vec![
                (vec![4], "float32"),
                (vec![4], "int32"),
                (vec![1], "float32"),
                (vec![4], "prng_key:key<fry>"),
            ],
            params,
        );

        // Mixed-dtype pow(f32[4], i32[4]) -> f32[4] accepted.
        let pow_dag = make_dag(
            &[
                (CheckedOp::IntLit(0), &[]),
                (CheckedOp::TermLeaf, &[0]),
                (CheckedOp::IntLit(1), &[]),
                (CheckedOp::TermLeaf, &[2]),
                (CheckedOp::TermBinary(BinaryPrim::Pow), &[1, 3, 2]),
            ],
            &[],
        );
        assert!(
            validate_checked_term_dag_with_spec(
                &pow_dag,
                &spec,
                Some(&[(Some(vec![4]), Some("float32".into()))]),
                false
            )
            .is_ok()
        );

        // add_any rejects broadcasting ([4] vs [1]).
        let add_any_bcast = make_dag(
            &[
                (CheckedOp::IntLit(0), &[]),
                (CheckedOp::TermLeaf, &[0]),
                (CheckedOp::IntLit(2), &[]),
                (CheckedOp::TermLeaf, &[2]),
                (CheckedOp::TermBinary(BinaryPrim::Add), &[1, 3, 0]),
            ],
            &[],
        );
        assert_eq!(
            validate_checked_term_dag_with_spec(&add_any_bcast, &spec, None, false),
            Err(ValidationError::Kernel {
                node: 4,
                fault: Fault::Shape,
            })
        );

        // Unregistered foreign slot 2 rejected with Fault::Param.
        let foreign = make_dag(
            &[
                (CheckedOp::IntLit(0), &[]),
                (CheckedOp::TermLeaf, &[0]),
                (CheckedOp::IntLit(2), &[]),
                (CheckedOp::TermBinary(BinaryPrim::Add), &[1, 1, 2]),
            ],
            &[],
        );
        assert_eq!(
            validate_checked_term_dag_with_spec(&foreign, &spec, None, false),
            Err(ValidationError::Kernel {
                node: 3,
                fault: Fault::Param,
            })
        );

        // Extended PRNG key supports eq -> bool[4].
        let eq_key = make_dag(
            &[
                (CheckedOp::IntLit(3), &[]),
                (CheckedOp::TermLeaf, &[0]),
                (CheckedOp::TermCompare(ComparePrim::Eq), &[1, 1, 0]),
            ],
            &[],
        );
        assert!(
            validate_checked_term_dag_with_spec(
                &eq_key,
                &spec,
                Some(&[(Some(vec![4]), Some("bool".into()))]),
                false
            )
            .is_ok()
        );
    }

    #[test]
    fn token_and_chunk_validation_delegate_to_kernel_sort_dag() {
        let token_dag = make_dag(
            &[
                (CheckedOp::IntLit(0), &[]),
                (CheckedOp::IntLit(1), &[]),
                (CheckedOp::TokenState, &[]),
                (CheckedOp::TokenValue, &[0]),
                (CheckedOp::TokenZero, &[]),
                (CheckedOp::AffineDecayed, &[0, 1, 2, 3, 4]),
            ],
            &[],
        );
        assert!(validate_checked_token_dag(&token_dag).is_ok());
        assert_eq!(
            validate_checked_chunk_dag(&token_dag),
            Err(ValidationError::Kernel {
                node: 2,
                fault: Fault::Sort,
            })
        );

        let chunk_dag = make_dag(
            &[
                (CheckedOp::StrLit(0), &[]),
                (CheckedOp::ChunkToken, &[0]),
                (CheckedOp::ChunkPlain, &[1]),
            ],
            &["a"],
        );
        assert!(validate_checked_chunk_dag(&chunk_dag).is_ok());
        assert_eq!(
            validate_checked_token_dag(&chunk_dag),
            Err(ValidationError::Kernel {
                node: 0,
                fault: Fault::Sort,
            })
        );
    }
}
