//! Native Rust e-graph node pricing (`dew.algebra.cost` replacement).
//!
//! Computes every `Term` and `Chunk` node's exact `rime_facts::work::Work` and `MultiLevelCost`,
//! and a DAG's `ExactCost` from its nodes' work summed exactly
//! via `rime_facts::op_work::operation_work_rules` and `rime_facts::work::{FusedSchedule,
//! WalkSchedule}` over a single [`PricingNodeView`] / [`ChunkNodeView`] seam.

mod bounds;

pub use bounds::*;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rime_facts::FactsError;
use rime_facts::catalog::TargetSpec;
use rime_facts::exact::ExactSum;
use rime_facts::op_work::{
    DotArithmeticSpec, DtypeInfo, FormsTable, OpWorkRequest, dtype_itemsize, is_reduction_prim,
    operation_work_rules, product_mode_rules,
};
use rime_facts::work::{FusedSchedule, PricedTarget, Work, by_buffer_add, multiplied, parallel_chains};

use crate::engine::AlgebraError;
use crate::extract::{ExactCost, ExtractGraph, MultiLevelCost, prune_and_rank_acyclic};
use crate::rules::{CONTRACTED_MUL, bound_as};
use crate::validate::choice::{ChoiceProblem, check_choice};

/// Vector-lane byte width for a reduction's on-chip intermediate (`cost.LANE_BYTES`).
pub const LANE_BYTES: f64 = 4.0;

/// Special rescale marker emitted by template reduction derivations (`terms.RESCALE`).
pub const RESCALE_OP: &str = "rescale";

/// Rounding-risk surcharge for `stable` candidate proposals (`cost.RISK`).
pub fn stable_risk(op_name: &str) -> f64 {
    match op_name {
        "log" => 1.0,
        "sub" => 1e-3,
        _ => 0.0,
    }
}

/// On-chip bytes moved by a kernel result written once and read once (`cost.kept`).
pub const fn kept_bytes(elements: f64, itemsize: f64) -> f64 {
    2.0 * elements * itemsize
}

/// Matrix product geometry `[rows, depth] @ [depth, columns]` batched `count` times.
#[derive(Debug, Clone, Copy)]
pub struct ProductDims {
    pub rows: usize,
    pub depth: usize,
    pub columns: usize,
    pub count: usize,
}

/// Prices `dims.count` matrix products `[rows, depth] @ [depth, columns]` at `dtype` and
/// `precision` on `target` (`cost.product_work`).
pub fn product_work(
    dims: ProductDims,
    dtype: &str,
    precision_names: &[&str],
    asks_default: bool,
    dot_arith: Option<DotArithmeticSpec>,
    dot_tpu_preset: Option<&str>,
    target: &TargetSpec,
) -> Result<Work, String> {
    let ProductDims {
        rows,
        depth,
        columns,
        count,
    } = dims;
    let (field, passes) = product_mode_rules(
        target,
        dot_arith,
        dot_tpu_preset,
        dtype,
        dtype,
        precision_names,
        asks_default,
    )
    .map_err(|err| err.to_string())?;
    let itemsize = f64::from(
        dtype_itemsize(dtype)
            .ok_or_else(|| format!("unknown dtype {dtype:?} in product_work"))?,
    );
    let out_elems = rows
        .checked_mul(columns)
        .and_then(|v| v.checked_mul(count))
        .ok_or_else(|| "product_work element count overflow".to_string())?;
    let held = Work {
        kernels: count as f64,
        kept_bytes: kept_bytes(out_elems as f64, itemsize),
        ..Work::default()
    };
    let flops =
        2.0 * (rows as f64) * (depth as f64) * (columns as f64) * (count as f64) * (passes as f64);
    let mul_work = multiplied(field, flops).map_err(|err| err.to_string())?;
    held.add_parallel(&mul_work).map_err(|err| err.to_string())
}

/// Schedule family used to turn `Work` into `MultiLevelCost`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceSchedule {
    /// 2-level XLA fusion schedule (`cost.Fused`).
    Fused,
    /// 2-level template tile-walk schedule (`cost.Walk`).
    Walk,
    /// 4-level carried-state split schedule (`carry.Priced`: sequential Fused then parallel Fused).
    Carry,
}

/// Per-leaf metadata captured once from the region before saturation.
#[derive(Debug, Clone)]
pub struct LeafPriceInfo {
    pub shape: Vec<usize>,
    pub dtype: String,
    /// Explicit physical byte size per element for opaque/symbolic dtypes (`prng_key` -> 8/16,
    /// `float0` -> 0) so pricing never coerces unknown dtypes to 4 bytes.
    pub itemsize_override: Option<u8>,
    /// Optional precomputed work of an entrywise non-language equation represented by this leaf.
    pub outside_work: Option<Work>,
}

/// Product metadata for a `dot_general` parameter slot (`terms.Product`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProductParamInfo {
    pub lhs_contracted: Vec<usize>,
    pub rhs_contracted: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_dtype: String,
    pub rhs_dtype: String,
    pub made_dtype: String,
    pub dot_arith: Option<DotArithmeticSpec>,
    pub dot_tpu_preset: Option<String>,
    pub precision_names: Vec<String>,
    pub asks_default: bool,
}

/// Closed shape-op classification for `TermShaped` parameters (`broadcast_in_dim`, `transpose`,
/// `reshape`, `squeeze`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShapedParamKind {
    BroadcastInDim,
    Transpose,
    Reshape,
    Squeeze,
    #[default]
    Other,
}

/// Per-parameter metadata captured once from `Region.params`.
#[derive(Debug, Clone)]
pub struct ParamPriceInfo {
    pub prim_name: String,
    /// When `op_checked` is true, holds the `(kind, symbol_or_monoid)` frozen by Python object
    /// identity from `terms.OPERATIONS` (`None` = unregistered foreign primitive, rejected).
    /// When `op_checked` is false (synthetic Rust/test payloads), `validate` resolves `prim_name`
    /// strictly against the closed JAX primitive table.
    pub registered_op: Option<(String, String)>,
    pub op_checked: bool,
    pub reduce_axes: Vec<usize>,
    pub convert_new_dtype: Option<String>,
    pub reduce_precision_bits: Option<(u32, u32)>,
    pub int_pow_exponent: Option<i64>,
    pub product: Option<ProductParamInfo>,
    pub shaped_kind: ShapedParamKind,
    pub shaped_dims: Vec<usize>,
    pub shaped_axes: Vec<usize>,
}

/// Frozen `(shape, dtype)` expectation for one region output root.
pub type RootContractSpec = (Option<Vec<usize>>, Option<String>);

/// Region-scoped pricing inputs passed once from the caller (zero per-node FFI callbacks).
#[derive(Debug, Clone)]
pub struct RegionPriceSpec {
    pub target: PricedTarget,
    pub schedule: PriceSchedule,
    pub stable: bool,
    /// When true (`derive._priced`), unreduced derivation markers (`TermStepped`, `TermMerged`,
    /// `TermFinished`, `TermHeld`) carry `f64::INFINITY` extra cost so only rewritten language
    /// forms can be extracted.
    pub forbid_derivation_markers: bool,
    pub forms_table: FormsTable,
    pub leaves: BTreeMap<i64, LeafPriceInfo>,
    pub params: Vec<ParamPriceInfo>,
    /// Optional trusted `(shape, dtype)` table for `TermLiteral(i)` entries (`Region.literals`).
    /// `Some(vec![])` means the frozen region has zero literals (so any `TermLiteral` is rejected).
    pub literals: Option<Vec<(Vec<usize>, String)>>,
    /// Optional frozen ordered `(shape, dtype)` contract for the region's output root(s), captured
    /// from `Region` BEFORE `egglog` runs (never derived from `egglog`'s own fact tables).
    pub expected_roots: Option<Vec<RootContractSpec>>,
    /// Frozen `(shape, dtype)` table for `TermState(slot, side)` entries (empty outside derivation
    /// mode, so any `TermState` in an ordinary region is rejected).
    pub states: Vec<(Vec<usize>, String)>,
    /// Optional per-root allowed state-side bitmasks (`0b01` = side 0, `0b11` = sides 0 & 1) for
    /// derivation bundles matching `derive._assembled` phase policies.
    pub allowed_state_sides: Option<Vec<u8>>,
    /// Exponential symbols (`"exp"`, `"exp2"`) permitted to back `TermBinary(..., "rescale", ...)`
    /// in derivation mode when `declaration.rescale` is set (empty everywhere else).
    pub rescaled_ops: Vec<String>,
}

impl RegionPriceSpec {
    pub const fn num_levels(&self) -> usize {
        match self.schedule {
            PriceSchedule::Fused | PriceSchedule::Walk => 2,
            PriceSchedule::Carry => 4,
        }
    }

    /// Converts one node's `Work` + optional `extra` into the 2-level or 4-level `MultiLevelCost`
    /// matching `dew.algebra.cost.Seconds.levels()` and `dew.algebra.carry.Priced.levels()`.
    pub fn work_to_cost(&self, done: &Work, extra: f64, reads_state: bool) -> MultiLevelCost {
        match self.schedule {
            PriceSchedule::Fused => MultiLevelCost::from_fused(done, &self.target, extra),
            PriceSchedule::Walk => MultiLevelCost::from_walk(done, &self.target, extra),
            PriceSchedule::Carry => {
                let zero = MultiLevelCost::from_fused(&Work::default(), &self.target, 0.0);
                if reads_state {
                    let mut seq_work = done.clone();
                    if seq_work.span < 1.0 {
                        seq_work.span = 1.0;
                    }
                    let seq_cost = MultiLevelCost::from_fused(&seq_work, &self.target, extra);
                    seq_cost.concat(&zero)
                } else {
                    let par_cost = MultiLevelCost::from_fused(done, &self.target, extra);
                    zero.concat(&par_cost)
                }
            }
        }
    }

    /// Converts aggregated exact `(main_work, seq_work, main_extra, seq_extra)` into a DAG's
    /// `ExactCost`, dividing exact integer operation/byte/flop counts by hardware rates ONCE
    /// (matching `Seconds.__add__` with zero order-dependent per-node float rounding drift) and
    /// adding each part's extras' exact sum.
    pub fn summed_work_to_cost(
        &self,
        main_work: &Work,
        seq_work: &Work,
        main_extra: &ExactSum,
        seq_extra: &ExactSum,
    ) -> ExactCost {
        let fused = |work: &Work, extra: &ExactSum| {
            ExactCost::priced_whole(&MultiLevelCost::from_fused(work, &self.target, 0.0), extra)
        };
        match self.schedule {
            PriceSchedule::Fused => fused(main_work, main_extra),
            PriceSchedule::Walk => ExactCost::priced_whole(
                &MultiLevelCost::from_walk(main_work, &self.target, 0.0),
                main_extra,
            ),
            PriceSchedule::Carry => {
                let mut cost = fused(seq_work, seq_extra);
                cost.levels.extend(fused(main_work, main_extra).levels);
                cost
            }
        }
    }

    /// Validates that every leaf (without explicit `itemsize_override`) and every product
    /// parameter declares a known physical-width dtype, rejecting unknown dtypes loudly instead
    /// of silently pricing them as 4-byte `float32`.
    pub fn validate_dtypes(&self) -> Result<(), String> {
        for (&idx, info) in &self.leaves {
            if info.itemsize_override.is_none() && dtype_itemsize(&info.dtype).is_none() {
                return Err(format!(
                    "unknown dtype {:?} on leaf {idx} (provide explicit itemsize for opaque types)",
                    info.dtype
                ));
            }
        }
        for (idx, param) in self.params.iter().enumerate() {
            if let Some(ref prod) = param.product {
                for (role, dt) in [
                    ("lhs", prod.lhs_dtype.as_str()),
                    ("rhs", prod.rhs_dtype.as_str()),
                    ("made", prod.made_dtype.as_str()),
                ] {
                    if dtype_itemsize(dt).is_none() {
                        return Err(format!(
                            "unknown {role} dtype {dt:?} on dot_general parameter {idx}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Sums exact `Work` over unique `chosen_nodes` using `ExactWorkSum` (order-independent and
    /// exact) and divides by hardware rates ONCE.
    pub fn sum_nodes_to_cost(
        &self,
        node_works: &[(Work, bool, f64)],
        chosen_nodes: &[usize],
    ) -> Result<ExactCost, FactsError> {
        let carry_mode = self.schedule == PriceSchedule::Carry;
        let already_canonical = chosen_nodes.windows(2).all(|w| w[0] < w[1]);
        let mut owned_sorted: Vec<usize> = Vec::new();
        let canonical_nodes: &[usize] = if already_canonical {
            chosen_nodes
        } else {
            owned_sorted.extend_from_slice(chosen_nodes);
            owned_sorted.sort_unstable();
            owned_sorted.dedup();
            &owned_sorted
        };
        let mut main_acc = ExactWorkSum::default();
        let mut seq_acc = ExactWorkSum::default();
        for &nid in canonical_nodes {
            if let Some((done, reads_state, extra)) = node_works.get(nid) {
                if carry_mode && *reads_state {
                    let mut w = done.clone();
                    if w.span < 1.0 {
                        w.span = 1.0;
                    }
                    seq_acc.add(&w, *extra)?;
                } else {
                    main_acc.add(done, *extra)?;
                }
            }
        }
        let (main_work, main_extra) = main_acc.finish();
        let (seq_work, seq_extra) = seq_acc.finish();
        Ok(self.summed_work_to_cost(&main_work, &seq_work, &main_extra, &seq_extra))
    }
}

pub(super) fn broadcast_shapes(shapes: &[&[usize]]) -> Option<Vec<usize>> {
    let max_rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; max_rank];
    for shape in shapes {
        let offset = max_rank - shape.len();
        for (i, &dim) in shape.iter().enumerate() {
            let slot = &mut out[offset + i];
            if *slot == 1 {
                *slot = dim;
            } else if dim != 1 && dim != *slot {
                return None;
            }
        }
    }
    Some(out)
}

fn num_elements(shape: &[usize]) -> f64 {
    shape.iter().fold(1.0, |acc, &d| acc * (d as f64))
}

/// Read-only view of one e-graph constructor node and its pricing facts, shared between the
/// native `NativeEGraph` extractor and legacy serialized-graph callers (single pricing source of truth).
pub trait PricingNodeView {
    type ClassId: Copy;
    fn op_name(&self) -> &str;
    fn child_class(&self, idx: usize) -> Option<Self::ClassId>;
    fn child_int(&self, idx: usize) -> Option<i64>;
    fn child_str(&self, idx: usize) -> Option<&str>;
    fn class_shape(&self, cls: Self::ClassId) -> Option<&[usize]>;
    fn class_dtype(&self, cls: Self::ClassId) -> Option<&str>;
    fn param_dtype(&self, param_idx: i64) -> Option<&str>;
}

fn price_elementwise<V: PricingNodeView>(
    spec: &RegionPriceSpec,
    prim_name: &str,
    param_info: Option<&ParamPriceInfo>,
    operand_classes: &[V::ClassId],
    param_idx: Option<i64>,
    predicate: bool,
    view: &V,
) -> Work {
    let mut shapes: Vec<&[usize]> = Vec::with_capacity(operand_classes.len());
    for &cls in operand_classes {
        let Some(sh) = view.class_shape(cls) else {
            return Work::default();
        };
        shapes.push(sh);
    }
    let Some(made) = broadcast_shapes(&shapes) else {
        return Work::default();
    };
    let in_dts: Vec<Option<&str>> = operand_classes
        .iter()
        .map(|&cls| view.class_dtype(cls))
        .collect();
    let stated = param_idx.and_then(|idx| view.param_dtype(idx));
    let out_dt_opt: Option<&str> = if let Some(dt) = stated {
        Some(dt)
    } else if predicate {
        Some("bool")
    } else {
        let slice = if prim_name == "select_n" && in_dts.len() > 1 {
            &in_dts[1..]
        } else if prim_name == "clamp" && in_dts.len() > 1 {
            &in_dts[1..2]
        } else {
            &in_dts[..]
        };
        let first = slice.first().copied().flatten();
        if first.is_some() && slice.iter().all(|&d| d == first) {
            first
        } else {
            None
        }
    };

    let out_dt = out_dt_opt.unwrap_or("float32");
    let resolved_in_dts: Vec<&str> = in_dts.iter().map(|d| d.unwrap_or(out_dt)).collect();
    let in_elems: Vec<f64> = shapes.iter().map(|s| num_elements(s)).collect();
    let out_elems = [num_elements(&made)];
    let req = OpWorkRequest {
        prim_name,
        in_dtypes: &resolved_in_dts,
        in_elements: &in_elems,
        out_dtypes: &[out_dt],
        out_elements: &out_elems,
        forms_table: spec.forms_table,
        custom_form_override: None,
        fp32_override: Some(out_dt_opt == Some("float32")),
        reduce_precision_bits: param_info.and_then(|p| p.reduce_precision_bits),
        int_pow_exponent: param_info.and_then(|p| p.int_pow_exponent),
        convert_new_dtype: param_info.and_then(|p| p.convert_new_dtype.as_deref()),
        dot_contracted_elements: None,
        dot_arith: None,
        dot_tpu_preset: None,
        dot_precision_names: &[],
        dot_asks_default: true,
    };
    operation_work_rules(&req, spec.target.spec()).unwrap_or_default()
}

/// XLA `CublasPadForGemms` copy overhead (`dew.algebra.cost._cublas`) for non-multiple matrix
/// axes on CUDA targets (`int8` -> 4, `float16` -> 8 on sm70+, `bfloat16` -> 8 on sm80+).
fn cublas_padding_work(
    left: &[usize],
    right: &[usize],
    prod: &ProductParamInfo,
    target: &TargetSpec,
) -> Work {
    let Some(cap) = rime_facts::catalog::capability(&target.generation) else {
        return Work::default();
    };
    if prod.lhs_dtype != prod.rhs_dtype {
        return Work::default();
    }
    let multiple = match prod.lhs_dtype.as_str() {
        "int8" if cap >= (7, 0) => 4usize,
        "float16" if cap >= (7, 0) => 8usize,
        "bfloat16" if cap >= (8, 0) => 8usize,
        _ => return Work::default(),
    };
    let checked_prod = |iter: &mut dyn Iterator<Item = usize>| -> Option<usize> {
        let mut acc = 1usize;
        for d in iter {
            acc = acc.checked_mul(d)?;
        }
        Some(acc)
    };
    let Some(rows) = checked_prod(
        &mut left
            .iter()
            .enumerate()
            .filter(|(ax, _)| !prod.lhs_contracted.contains(ax) && !prod.lhs_batch.contains(ax))
            .map(|(_, &d)| d),
    ) else {
        return Work::default();
    };
    let Some(cols) = checked_prod(
        &mut right
            .iter()
            .enumerate()
            .filter(|(ax, _)| !prod.rhs_contracted.contains(ax) && !prod.rhs_batch.contains(ax))
            .map(|(_, &d)| d),
    ) else {
        return Work::default();
    };
    if rows == 1 || cols == 1 {
        return Work::default();
    }
    let Some(batched) = checked_prod(
        &mut prod
            .lhs_batch
            .iter()
            .filter_map(|&ax| left.get(ax).copied()),
    ) else {
        return Work::default();
    };
    let Some(depth) = checked_prod(
        &mut prod
            .lhs_contracted
            .iter()
            .filter_map(|&ax| left.get(ax).copied()),
    ) else {
        return Work::default();
    };
    let pad = |s: usize| s.div_ceil(multiple).saturating_mul(multiple);
    let Some(op_item_u32) = dtype_itemsize(&prod.lhs_dtype) else {
        return Work::default();
    };
    let Some(made_item_u32) = dtype_itemsize(&prod.made_dtype) else {
        return Work::default();
    };
    let op_item = f64::from(op_item_u32);
    let made_item = f64::from(made_item_u32);
    let mut copy_bytes = 0.0f64;
    let mut kernels = 0.0f64;
    for (a, b, item) in [
        (rows, depth, op_item),
        (depth, cols, op_item),
        (rows, cols, made_item),
    ] {
        let (pa, pb) = (pad(a), pad(b));
        if (pa, pb) != (a, b) {
            copy_bytes += (batched as f64) * (pa as f64) * (pb as f64) * item;
            kernels += 1.0;
        }
    }
    Work {
        device_bytes: 2.0 * copy_bytes,
        kernels,
        ..Work::default()
    }
}

fn price_reduce_work(
    prim_name: &str,
    operand_shape: &[usize],
    out_shape: &[usize],
    in_dt_opt: Option<&str>,
    forms_table: FormsTable,
    target: &TargetSpec,
) -> Result<Work, FactsError> {
    let out_dt = in_dt_opt.unwrap_or("float32");
    let in_elems = [num_elements(operand_shape)];
    let out_elems = [num_elements(out_shape)];
    let req = OpWorkRequest {
        prim_name,
        in_dtypes: &[out_dt],
        in_elements: &in_elems,
        out_dtypes: &[out_dt],
        out_elements: &out_elems,
        forms_table,
        custom_form_override: None,
        fp32_override: Some(in_dt_opt == Some("float32")),
        reduce_precision_bits: None,
        int_pow_exponent: None,
        convert_new_dtype: None,
        dot_contracted_elements: None,
        dot_arith: None,
        dot_tpu_preset: None,
        dot_precision_names: &[],
        dot_asks_default: true,
    };
    let mut work = operation_work_rules(&req, target)?;
    work.kernels += 1.0;
    work.kept_bytes += kept_bytes(out_elems[0], LANE_BYTES);
    Ok(work)
}

/// Prices a validated `dot_general` contraction using Lean-verified [`crate::validate::kernel::dot_shape`].
/// Returns `Ok(None)` when the batch/contracted axes are out of bounds, duplicated, or mismatched;
/// otherwise returns `Ok(Some((work, extra, out_shape)))`.
fn price_dot_work(
    left: &[usize],
    right: &[usize],
    prod: &ProductParamInfo,
    forms_table: FormsTable,
    target: &TargetSpec,
) -> Result<Option<(Work, f64, Vec<usize>)>, FactsError> {
    let Some(out_shape) = crate::validate::kernel::dot_shape(
        left,
        right,
        &prod.lhs_batch,
        &prod.rhs_batch,
        &prod.lhs_contracted,
        &prod.rhs_contracted,
    ) else {
        return Ok(None);
    };
    let contracted_elems = prod
        .lhs_contracted
        .iter()
        .fold(1.0, |acc, &ax| acc * (left[ax] as f64));
    let (Some(lhs_u32), Some(rhs_u32), Some(made_u32)) = (
        dtype_itemsize(&prod.lhs_dtype),
        dtype_itemsize(&prod.rhs_dtype),
        dtype_itemsize(&prod.made_dtype),
    ) else {
        return Ok(Some((Work::default(), f64::INFINITY, out_shape)));
    };
    let lhs_item = f64::from(lhs_u32);
    let rhs_item = f64::from(rhs_u32);
    let made_item = f64::from(made_u32);
    let read_bytes = num_elements(left) * lhs_item + num_elements(right) * rhs_item;
    let out_elems_val = num_elements(&out_shape);
    let prec_refs: Vec<&str> = prod.precision_names.iter().map(String::as_str).collect();
    let in_elems = [num_elements(left), num_elements(right)];
    let out_elems = [out_elems_val];
    let req = OpWorkRequest {
        prim_name: "dot_general",
        in_dtypes: &[&prod.lhs_dtype, &prod.rhs_dtype],
        in_elements: &in_elems,
        out_dtypes: &[&prod.made_dtype],
        out_elements: &out_elems,
        forms_table,
        custom_form_override: None,
        fp32_override: None,
        reduce_precision_bits: None,
        int_pow_exponent: None,
        convert_new_dtype: None,
        dot_contracted_elements: Some(contracted_elems),
        dot_arith: prod.dot_arith,
        dot_tpu_preset: prod.dot_tpu_preset.as_deref(),
        dot_precision_names: &prec_refs,
        dot_asks_default: prod.asks_default,
    };
    let mut work = operation_work_rules(&req, target)?;
    let pad_w = cublas_padding_work(left, right, prod, target);
    work = work.add_parallel(&pad_w)?;
    work.shared_bytes += read_bytes;
    work.kernels += 1.0;
    work.kept_bytes += kept_bytes(out_elems_val, made_item);
    Ok(Some((work, 0.0, out_shape)))
}

/// Single-source-of-truth `(Work, stable_risk_extra)` pricer over any [`PricingNodeView`].
pub fn node_work_and_extra_view<V: PricingNodeView>(
    view: &V,
    spec: &RegionPriceSpec,
) -> Result<(Work, f64), FactsError> {
    Ok(match view.op_name() {
        "TermLeaf" => {
            let Some(leaf_idx) = view.child_int(0) else {
                return Ok((Work::default(), 0.0));
            };
            let Some(info) = spec.leaves.get(&leaf_idx) else {
                return Ok((Work::default(), 0.0));
            };
            let itemsize = match info.itemsize_override {
                Some(b) => f64::from(b),
                None => match dtype_itemsize(&info.dtype) {
                    Some(b) => f64::from(b),
                    None => return Ok((Work::default(), f64::INFINITY)),
                },
            };
            let stored = num_elements(&info.shape) * itemsize;
            let mut work = Work {
                device_bytes: stored,
                kept_bytes: stored,
                ..Work::default()
            };
            if let Some(out_w) = &info.outside_work {
                work = work.add_parallel(out_w)?;
            }
            (work, 0.0)
        }
        "TermReduce" => {
            let Some(op_cls) = view.child_class(0) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let Some(operand_shape) = view.class_shape(op_cls) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let Some(p_idx) = view.child_int(3).and_then(|v| usize::try_from(v).ok()) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let Some(p_info) = spec.params.get(p_idx) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let unreduced: Vec<usize> = operand_shape
                .iter()
                .enumerate()
                .filter(|(ax, _)| !p_info.reduce_axes.contains(ax))
                .map(|(_, &sz)| sz)
                .collect();
            let work = price_reduce_work(
                &p_info.prim_name,
                operand_shape,
                &unreduced,
                view.class_dtype(op_cls),
                spec.forms_table,
                spec.target.spec(),
            )?;
            (work, 0.0)
        }
        "TermDot" => {
            let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(1)) else {
                return Ok((Work::default(), 0.0));
            };
            let (Some(left), Some(right)) = (view.class_shape(l_cls), view.class_shape(r_cls))
            else {
                return Ok((Work::default(), 0.0));
            };
            let Some(p_idx) = view.child_int(2).and_then(|v| usize::try_from(v).ok()) else {
                return Ok((Work::default(), 0.0));
            };
            let Some(prod) = spec.params.get(p_idx).and_then(|p| p.product.as_ref()) else {
                return Ok((Work::default(), 0.0));
            };
            match price_dot_work(left, right, prod, spec.forms_table, spec.target.spec())? {
                Some((w, ex, _)) => (w, ex),
                None => (Work::default(), f64::INFINITY),
            }
        }
        "TermBinary" => {
            let op_name = view.child_str(1).unwrap_or("");
            let extra = if spec.stable {
                stable_risk(bound_as(op_name))
            } else {
                0.0
            };
            if op_name == RESCALE_OP {
                let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(2)) else {
                    return Ok((Work::default(), extra));
                };
                let (Some(ls), Some(rs)) = (view.class_shape(l_cls), view.class_shape(r_cls))
                else {
                    return Ok((Work::default(), extra));
                };
                let work = broadcast_shapes(&[ls, rs])
                    .map(|sh| Work {
                        exponentials: num_elements(&sh),
                        ..Work::default()
                    })
                    .unwrap_or_default();
                return Ok((work, extra));
            }
            if op_name == CONTRACTED_MUL {
                return Ok((Work::default(), extra));
            }
            let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(2)) else {
                return Ok((Work::default(), extra));
            };
            let param_idx = view.child_int(3);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info.map(|p| p.prim_name.as_str()).unwrap_or(op_name);
            let work =
                price_elementwise(spec, prim, p_info, &[l_cls, r_cls], param_idx, false, view);
            (work, extra)
        }
        "TermCompare" => {
            let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(2)) else {
                return Ok((Work::default(), 0.0));
            };
            let op_name = view.child_str(1).unwrap_or("eq");
            let param_idx = view.child_int(3);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info.map(|p| p.prim_name.as_str()).unwrap_or(op_name);
            let work =
                price_elementwise(spec, prim, p_info, &[l_cls, r_cls], param_idx, true, view);
            (work, 0.0)
        }
        "TermUnary" => {
            let op_name = view.child_str(1).unwrap_or("");
            let extra = if spec.stable {
                stable_risk(op_name)
            } else {
                0.0
            };
            let Some(x_cls) = view.child_class(0) else {
                return Ok((Work::default(), extra));
            };
            let param_idx = view.child_int(2);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info.map(|p| p.prim_name.as_str()).unwrap_or(op_name);
            let work = price_elementwise(spec, prim, p_info, &[x_cls], param_idx, false, view);
            (work, extra)
        }
        "TermConvert" => {
            let Some(x_cls) = view.child_class(0) else {
                return Ok((Work::default(), 0.0));
            };
            let param_idx = view.child_int(1);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info
                .map(|p| p.prim_name.as_str())
                .unwrap_or("convert_element_type");
            let work = price_elementwise(spec, prim, p_info, &[x_cls], param_idx, false, view);
            (work, 0.0)
        }
        "TermSelect" => {
            let (Some(c0), Some(c1), Some(c2)) =
                (view.child_class(0), view.child_class(1), view.child_class(2))
            else {
                return Ok((Work::default(), 0.0));
            };
            let work =
                price_elementwise(spec, "select_n", None, &[c0, c1, c2], None, false, view);
            (work, 0.0)
        }
        "TermClamp" => {
            let (Some(c0), Some(c1), Some(c2)) =
                (view.child_class(0), view.child_class(1), view.child_class(2))
            else {
                return Ok((Work::default(), 0.0));
            };
            let work = price_elementwise(spec, "clamp", None, &[c0, c1, c2], None, false, view);
            (work, 0.0)
        }
        "TermStepped" | "TermMerged" | "TermFinished" | "TermHeld" => {
            let extra = if spec.forbid_derivation_markers {
                f64::INFINITY
            } else {
                0.0
            };
            (Work::default(), extra)
        }
        _ => (Work::default(), 0.0),
    })
}

/// Number of scalar `Work` counters + effective compulsory L2 + presence marker + `extra` summed through Lean-proved `validate::choice::check_choice`.
const WORK_CHOICE_SUM_WIDTH: usize = 29;

fn work_choice_sums(w: &Work, extra: f64) -> [f64; WORK_CHOICE_SUM_WIDTH] {
    let has_compulsory = if w.compulsory_l2_bytes > 0.0 { 1.0 } else { 0.0 };
    [
        w.flops,
        w.operations,
        w.exponentials,
        w.conversions,
        w.device_bytes,
        w.l2_bytes,
        w.shared_bytes,
        w.tf32_flops,
        w.fp8_flops,
        w.nvfp4_flops,
        w.nvfp4_k96_flops,
        w.kernels,
        w.kept_bytes,
        w.integer_operations,
        w.integer_multiply_adds,
        w.unpriced_operations,
        w.fused_multiply_adds,
        w.issue_excess,
        w.shuffles,
        w.global_reductions,
        w.partial_reductions,
        w.whole_reductions,
        w.pair_reductions,
        w.quad_reductions,
        w.bulk_reductions,
        w.control,
        w.compulsory_l2(),
        has_compulsory,
        extra,
    ]
}

fn work_from_choice_sums(sums: &[f64], span: f64) -> (Work, f64) {
    debug_assert_eq!(sums.len(), WORK_CHOICE_SUM_WIDTH);
    let compulsory_l2_bytes = if sums[27] > 0.0 { sums[26] } else { 0.0 };
    let work = Work {
        flops: sums[0],
        operations: sums[1],
        exponentials: sums[2],
        conversions: sums[3],
        device_bytes: sums[4],
        l2_bytes: sums[5],
        compulsory_l2_bytes,
        device_reads: Vec::new(),
        shared_bytes: sums[6],
        tf32_flops: sums[7],
        span,
        fp8_flops: sums[8],
        nvfp4_flops: sums[9],
        nvfp4_k96_flops: sums[10],
        kernels: sums[11],
        kept_bytes: sums[12],
        integer_operations: sums[13],
        integer_multiply_adds: sums[14],
        unpriced_operations: sums[15],
        fused_multiply_adds: sums[16],
        issue_excess: sums[17],
        shuffles: sums[18],
        global_reductions: sums[19],
        partial_reductions: sums[20],
        whole_reductions: sums[21],
        pair_reductions: sums[22],
        quad_reductions: sums[23],
        bulk_reductions: sums[24],
        control: sums[25],
        chains: Vec::new(),
    };
    (work, sums[28])
}

fn merge_nonscalar_work(dst: &mut Work, src: &Work) -> Result<(), FactsError> {
    if !src.device_reads.is_empty() {
        dst.device_reads = by_buffer_add(&dst.device_reads, &src.device_reads);
    }
    if !src.chains.is_empty() {
        dst.chains = parallel_chains(&dst.chains, &src.chains)?;
    }
    Ok(())
}

/// Builds a Lean-auditable [`ChoiceProblem`] for region extraction (27 scalar work sums + 1 span
/// max in `Fused`/`Walk`; 54 scalar sums + 2 span maxes in `Carry` mode).
pub fn build_region_choice_problem(
    graph: &ExtractGraph,
    node_works: &[(Work, bool, f64)],
    root_class: usize,
    carry_mode: bool,
    cuts: &[Vec<usize>],
) -> ChoiceProblem {
    let sum_width = if carry_mode {
        WORK_CHOICE_SUM_WIDTH * 2
    } else {
        WORK_CHOICE_SUM_WIDTH
    };
    let max_width = if carry_mode { 2 } else { 1 };
    let mut sums = Vec::with_capacity(graph.nodes().len());
    let mut maxes = Vec::with_capacity(graph.nodes().len());
    for nid in 0..graph.nodes().len() {
        let (done, reads_state, extra) = node_works
            .get(nid)
            .map(|(w, rs, ex)| (w, *rs, *ex))
            .unwrap_or_else(|| {
                static ZERO: Work = Work {
                    flops: 0.0,
                    operations: 0.0,
                    exponentials: 0.0,
                    conversions: 0.0,
                    device_bytes: 0.0,
                    l2_bytes: 0.0,
                    compulsory_l2_bytes: 0.0,
                    device_reads: Vec::new(),
                    shared_bytes: 0.0,
                    tf32_flops: 0.0,
                    span: 0.0,
                    fp8_flops: 0.0,
                    nvfp4_flops: 0.0,
                    nvfp4_k96_flops: 0.0,
                    kernels: 0.0,
                    kept_bytes: 0.0,
                    integer_operations: 0.0,
                    integer_multiply_adds: 0.0,
                    unpriced_operations: 0.0,
                    fused_multiply_adds: 0.0,
                    issue_excess: 0.0,
                    shuffles: 0.0,
                    global_reductions: 0.0,
                    partial_reductions: 0.0,
                    whole_reductions: 0.0,
                    pair_reductions: 0.0,
                    quad_reductions: 0.0,
                    bulk_reductions: 0.0,
                    control: 0.0,
                    chains: Vec::new(),
                };
                (&ZERO, false, 0.0)
            });
        let row = work_choice_sums(done, extra);
        if carry_mode {
            let mut full = vec![0.0; sum_width];
            if reads_state {
                full[WORK_CHOICE_SUM_WIDTH..].copy_from_slice(&row);
                maxes.push(vec![0.0, if done.span < 1.0 { 1.0 } else { done.span }]);
            } else {
                full[..WORK_CHOICE_SUM_WIDTH].copy_from_slice(&row);
                maxes.push(vec![done.span, 0.0]);
            }
            sums.push(full);
        } else {
            sums.push(row.to_vec());
            maxes.push(vec![done.span]);
        }
    }
    graph.build_choice_problem(vec![root_class], cuts, sum_width, sums, max_width, maxes)
}

/// Exact verified region choice result returned by [`check_region_choice_with_problem`]:
/// `(pruned_choices, main_work, seq_work, main_extra, seq_extra)`.
pub type CheckedRegionChoice = (BTreeMap<usize, usize>, Work, Work, ExactSum, ExactSum);

/// Validates a region extraction choice strictly through Lean-proved `validate::choice::check_choice`
/// (root coverage, owner match, closure, strict rank order, zero orphans, no-good/disabled cuts,
/// non-negative prices, and `ExactSum` aggregation) and reconstructs exact `(pruned, main_work,
/// seq_work, main_extra, seq_extra)` with unrounded `ExactSum` extras matching `ExactWorkSum`.
pub fn check_region_choice_with_problem(
    problem: &ChoiceProblem,
    graph: &ExtractGraph,
    node_works: &[(Work, bool, f64)],
    root_class: usize,
    carry_mode: bool,
    choices: &BTreeMap<usize, usize>,
) -> Result<CheckedRegionChoice, AlgebraError> {
    let (pruned, choice) = prune_and_rank_acyclic(graph, root_class, choices).ok_or_else(|| {
        AlgebraError::ExtractionFailed("extraction choice is cyclic or disconnected from root".into())
    })?;
    let price = check_choice(problem, &choice).map_err(|rej| {
        AlgebraError::ExtractionFailed(format!(
            "Lean choice checker rejected extraction at {} ({:?})",
            rej.at, rej.fault
        ))
    })?;
    let (mut main_work, _) =
        work_from_choice_sums(&price.sums[..WORK_CHOICE_SUM_WIDTH], price.maxes[0]);
    let (mut seq_work, _) = if carry_mode {
        work_from_choice_sums(&price.sums[WORK_CHOICE_SUM_WIDTH..], price.maxes[1])
    } else {
        (Work::default(), 0.0)
    };
    let mut main_extra = ExactSum::new();
    let mut seq_extra = ExactSum::new();
    let mut chosen_nodes: Vec<usize> = pruned.values().copied().collect();
    chosen_nodes.sort_unstable();
    chosen_nodes.dedup();
    for nid in chosen_nodes {
        if let Some((done, reads_state, extra)) = node_works.get(nid) {
            if carry_mode && *reads_state {
                merge_nonscalar_work(&mut seq_work, done)?;
                seq_extra.add(*extra);
            } else {
                merge_nonscalar_work(&mut main_work, done)?;
                main_extra.add(*extra);
            }
        }
    }
    Ok((pruned, main_work, seq_work, main_extra, seq_extra))
}

/// Builds a Lean-auditable [`ChoiceProblem`] for chunk extraction (27 scalar work sums + own span
/// non-negativity checked via `maxes`).
pub fn build_chunk_choice_problem(
    graph: &ExtractGraph,
    node_works: &[(Work, f64)],
    root_class: usize,
    cuts: &[Vec<usize>],
) -> ChoiceProblem {
    let mut sums = Vec::with_capacity(graph.nodes().len());
    let mut maxes = Vec::with_capacity(graph.nodes().len());
    for nid in 0..graph.nodes().len() {
        if let Some((done, extra)) = node_works.get(nid) {
            sums.push(work_choice_sums(done, *extra).to_vec());
            maxes.push(vec![done.span]);
        } else {
            sums.push(vec![0.0; WORK_CHOICE_SUM_WIDTH]);
            maxes.push(vec![0.0]);
        }
    }
    graph.build_choice_problem(vec![root_class], cuts, WORK_CHOICE_SUM_WIDTH, sums, 1, maxes)
}

/// Validates a chunk extraction choice strictly through Lean-proved `validate::choice::check_choice`
/// and computes the exact critical-path `span` in one bottom-up pass ordered by the Lean-verified
/// `Choice::rank` (guaranteed acyclic topological order), keeping `total_extra` as an exact
/// unrounded `ExactSum`.
pub fn check_chunk_choice_with_problem(
    problem: &ChoiceProblem,
    graph: &ExtractGraph,
    node_works: &[(Work, f64)],
    root_class: usize,
    choices: &BTreeMap<usize, usize>,
) -> Result<(BTreeMap<usize, usize>, Work, ExactSum), AlgebraError> {
    let (pruned, choice) = prune_and_rank_acyclic(graph, root_class, choices).ok_or_else(|| {
        AlgebraError::ExtractionFailed("chunk extraction choice is cyclic or disconnected from root".into())
    })?;
    let price = check_choice(problem, &choice).map_err(|rej| {
        AlgebraError::ExtractionFailed(format!(
            "Lean choice checker rejected chunk extraction at {} ({:?})",
            rej.at, rej.fault
        ))
    })?;
    let (mut total_work, _) = work_from_choice_sums(&price.sums, 0.0);
    // Compute critical-path span along the Lean-certified ascending `rank` order (`rank[child] < rank[parent]`).
    let mut ordered: Vec<(usize, usize, usize)> = pruned
        .iter()
        .map(|(&cls, &nid)| (choice.rank[cls], cls, nid))
        .collect();
    ordered.sort_unstable_by_key(|&(rank, _, _)| rank);
    let mut span_dp = vec![0.0f64; graph.num_classes()];
    for (_, cls, nid) in ordered {
        let own_span = node_works.get(nid).map_or(0.0, |(w, _)| w.span);
        let mut max_child = 0.0f64;
        for &ch_cls in &graph.nodes()[nid].unique_children {
            let s = span_dp[ch_cls];
            if s.is_nan() || s > max_child {
                max_child = s;
            }
        }
        span_dp[cls] = own_span + max_child;
    }
    total_work.span = span_dp[root_class];
    let mut total_extra = ExactSum::new();
    let mut chosen_nodes: Vec<usize> = pruned.values().copied().collect();
    chosen_nodes.sort_unstable();
    chosen_nodes.dedup();
    for nid in chosen_nodes {
        if let Some((done, extra)) = node_works.get(nid) {
            merge_nonscalar_work(&mut total_work, done)?;
            total_extra.add(*extra);
        }
    }
    Ok((pruned, total_work, total_extra))
}

/// Validates and aggregates exact deduplicated `Work` + `extra` (kept as exact unrounded
/// `ExactSum`) over the chosen DAG rooted at `root_class` strictly through Lean-proved
/// `validate::choice::check_choice`.
///
/// For `Fused` / `Walk`, returns `(total_work, Work::default(), total_extra, 0)`.
/// For `Carry`, returns `(parallel_work, sequential_work, par_extra, seq_extra)` where each
/// sequential node's span is clamped to at least 1.0 (matching `carry._carry_priced`).
pub fn sum_chosen_work(
    graph: &ExtractGraph,
    node_works: &[(Work, bool, f64)],
    chosen_by_class: &BTreeMap<usize, usize>,
    root_class: usize,
    carry_mode: bool,
) -> Result<(Work, Work, ExactSum, ExactSum), AlgebraError> {
    let problem = build_region_choice_problem(graph, node_works, root_class, carry_mode, &[]);
    let (_, main_work, seq_work, main_extra, seq_extra) = check_region_choice_with_problem(
        &problem,
        graph,
        node_works,
        root_class,
        carry_mode,
        chosen_by_class,
    )?;
    Ok((main_work, seq_work, main_extra, seq_extra))
}

/// A DAG's extras, its main and sequential sums together, rounded once: what a result reports.
pub fn reported_extra(main: &ExactSum, seq: &ExactSum) -> f64 {
    let mut both = *main;
    both.merge(seq);
    both.finish()
}

// ---------------------------------------------------------------------------
// Native contraction-as-sums layout planner (`engine.sums_plan` + `_sums_order`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum AxisTag {
    Batch(usize),
    LeftFree(usize),
    RightFree(usize),
    Contracted(usize),
}

/// Native contraction-as-sums layout plan (`engine.SumsPlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumsLayoutPlan {
    pub extent: Vec<usize>,
    pub axes: Vec<usize>,
    pub spreads: (Vec<usize>, Vec<usize>),
    pub laid: Option<(Vec<usize>, Vec<usize>)>,
}

fn topo_sums_order(left: &[AxisTag], right: &[AxisTag], made: &[AxisTag]) -> Option<Vec<AxisTag>> {
    let mut axes: Vec<AxisTag> = Vec::new();
    for seq in [made, left, right] {
        for &ax in seq {
            if !axes.contains(&ax) {
                axes.push(ax);
            }
        }
    }
    let n = axes.len();
    let mut later: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut waiting: Vec<usize> = vec![0; n];
    for seq in [left, right, made] {
        for win in seq.windows(2) {
            let u = axes.iter().position(|&a| a == win[0])?;
            let v = axes.iter().position(|&a| a == win[1])?;
            if later[u].insert(v) {
                waiting[v] += 1;
            }
        }
    }
    let mut ready: Vec<usize> = (0..n).filter(|&i| waiting[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(min_pos) = ready
        .iter()
        .enumerate()
        .min_by_key(|&(_, &node)| node)
        .map(|(p, _)| p)
    {
        let taken = ready.remove(min_pos);
        order.push(axes[taken]);
        for &next in &later[taken] {
            waiting[next] -= 1;
            if waiting[next] == 0 {
                ready.push(next);
            }
        }
    }
    if order.len() == n {
        Some(order)
    } else {
        None
    }
}

/// One pruned equation priced directly under XLA's fused schedule by [`price_fused_equations`].
///
/// `in_ids` and `out_ids` carry canonical SSA value/literal identities (1:1 with `in_shapes` and
/// `out_shapes`) so structurally identical language equations are deduplicated (priced once),
/// matching `terms.py` hash-consing and `NativeSession` e-graph sharing.
#[derive(Debug, Clone)]
pub struct FusedEquationSpec {
    pub prim_name: String,
    pub in_ids: Vec<i64>,
    pub out_ids: Vec<i64>,
    pub in_shapes: Vec<Vec<usize>>,
    pub in_dtypes: Vec<String>,
    pub out_shapes: Vec<Vec<usize>>,
    pub out_dtypes: Vec<String>,
    /// True for operations in the algebra's term language (binary, unary, comparison, cast,
    /// select, clamp, shape views, reductions, `dot_general`); false for opaque non-language
    /// equations whose outputs become region leaves (`terms.Opaque`).
    pub is_language: bool,
    /// When `is_language == false`, whether the opaque primitive is entrywise so its equation
    /// work is attached to each live output leaf (`build_region_price_payload`'s `outside_work`).
    pub is_entrywise: bool,
    /// Optional per-output liveness mask for multi-output opaque equations (`None` = all live;
    /// when `Some`, length must equal `out_shapes.len()`).
    pub live_outs: Option<Vec<bool>>,
    /// Optional explicit physical byte width per output for opaque dtypes (`key<...>`, `float0`).
    /// Must be empty or match `out_shapes.len()`.
    pub out_itemsizes: Vec<Option<u8>>,
    /// Reduced axes for language reductions (`Some(axes)` required for all `is_language`
    /// reductions, distinguishing valid empty `Some(vec![])` from omitted `None`; always validated
    /// against `reduce_shape` and included in semantic CSE identity).
    pub reduce_axes: Option<Vec<usize>>,
    /// Canonical parameter discriminator for parameter-bearing shape ops (`transpose` permutation,
    /// `broadcast_in_dim` dimensions, `squeeze` axes). Shape ops without `param_key` are never
    /// merged by CSE so distinct permutations/broadcasts cannot collide.
    pub param_key: Option<String>,
    pub fp32_override: Option<bool>,
    pub reduce_precision_bits: Option<(u32, u32)>,
    pub int_pow_exponent: Option<i64>,
    pub convert_new_dtype: Option<String>,
    pub product: Option<ProductParamInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FusedExprKey<'a> {
    prim_name: &'a str,
    canon_in_ids: Vec<i64>,
    in_shapes: &'a [Vec<usize>],
    in_dtypes: &'a [String],
    out_shapes: &'a [Vec<usize>],
    out_dtypes: &'a [String],
    reduce_axes: Option<&'a [usize]>,
    param_key: Option<&'a str>,
    fp32_override: Option<bool>,
    reduce_precision_bits: Option<(u32, u32)>,
    int_pow_exponent: Option<i64>,
    convert_new_dtype: Option<&'a str>,
    product: Option<&'a ProductParamInfo>,
}

fn price_equation_op_work(
    eq: &FusedEquationSpec,
    forms_table: FormsTable,
    target: &TargetSpec,
    default_from_outputs: bool,
) -> Result<Work, String> {
    let in_dt_refs: Vec<&str> = eq.in_dtypes.iter().map(String::as_str).collect();
    let out_dt_refs: Vec<&str> = eq.out_dtypes.iter().map(String::as_str).collect();
    let in_elems: Vec<f64> = eq.in_shapes.iter().map(|s| num_elements(s)).collect();
    let out_elems: Vec<f64> = eq.out_shapes.iter().map(|s| num_elements(s)).collect();
    let fp32_override = if default_from_outputs {
        eq.fp32_override.or_else(|| {
            Some(!out_dt_refs.is_empty() && out_dt_refs.iter().all(|&d| d == "float32"))
        })
    } else {
        eq.fp32_override
    };
    let convert_new_dtype = if default_from_outputs {
        eq.convert_new_dtype
            .as_deref()
            .or_else(|| eq.out_dtypes.first().map(String::as_str))
    } else {
        eq.convert_new_dtype.as_deref()
    };
    let req = OpWorkRequest {
        prim_name: &eq.prim_name,
        in_dtypes: &in_dt_refs,
        in_elements: &in_elems,
        out_dtypes: &out_dt_refs,
        out_elements: &out_elems,
        forms_table,
        custom_form_override: None,
        fp32_override,
        reduce_precision_bits: eq.reduce_precision_bits,
        int_pow_exponent: eq.int_pow_exponent,
        convert_new_dtype,
        dot_contracted_elements: None,
        dot_arith: None,
        dot_tpu_preset: None,
        dot_precision_names: &[],
        dot_asks_default: true,
    };
    operation_work_rules(&req, target).map_err(|e| e.to_string())
}

/// Prices a pruned equation sequence and its live input leaf byte footprints directly under XLA's
/// `FusedSchedule` on `target`, returning `(work, seconds, extra)` without building an e-graph.
///
/// Deduplicates structurally identical language equations by canonical semantic identity (matching
/// `terms.py` interning), validates all operand/output/mask/axis contracts via Lean-verified shape
/// rules, propagates all `operation_work_rules` errors, and applies the `min_kernels` launch floor.
pub fn price_fused_equations(
    equations: &[FusedEquationSpec],
    leaf_bytes: &[f64],
    target: &PricedTarget,
    min_kernels: f64,
    forms_table: FormsTable,
) -> Result<(Work, f64, f64), String> {
    if !min_kernels.is_finite() || min_kernels < 0.0 {
        return Err(format!(
            "min_kernels must be finite and non-negative, got {min_kernels}"
        ));
    }
    let mut acc = ExactWorkSum::default();
    for (idx, &bytes) in leaf_bytes.iter().enumerate() {
        if !bytes.is_finite() || bytes < 0.0 {
            return Err(format!(
                "leaf_bytes[{idx}] must be finite and non-negative, got {bytes}"
            ));
        }
        acc.add(
            &Work {
                device_bytes: bytes,
                kept_bytes: bytes,
                ..Work::default()
            },
            0.0,
        )
        .map_err(|e| e.to_string())?;
    }

    let mut canon_val: HashMap<i64, i64> = HashMap::new();
    let mut seen_expr: HashMap<FusedExprKey<'_>, &[i64]> = HashMap::new();

    for (eq_idx, eq) in equations.iter().enumerate() {
        if eq.in_shapes.len() != eq.in_dtypes.len() {
            return Err(format!(
                "equation {eq_idx} ({}) in_shapes/in_dtypes length mismatch ({} vs {})",
                eq.prim_name,
                eq.in_shapes.len(),
                eq.in_dtypes.len()
            ));
        }
        if eq.out_shapes.len() != eq.out_dtypes.len() {
            return Err(format!(
                "equation {eq_idx} ({}) out_shapes/out_dtypes length mismatch ({} vs {})",
                eq.prim_name,
                eq.out_shapes.len(),
                eq.out_dtypes.len()
            ));
        }
        if eq.in_ids.len() != eq.in_shapes.len() {
            return Err(format!(
                "equation {eq_idx} ({}) in_ids/in_shapes length mismatch ({} vs {})",
                eq.prim_name,
                eq.in_ids.len(),
                eq.in_shapes.len()
            ));
        }
        if eq.out_ids.len() != eq.out_shapes.len() {
            return Err(format!(
                "equation {eq_idx} ({}) out_ids/out_shapes length mismatch ({} vs {})",
                eq.prim_name,
                eq.out_ids.len(),
                eq.out_shapes.len()
            ));
        }
        if let Some(ref mask) = eq.live_outs
            && mask.len() != eq.out_shapes.len()
        {
            return Err(format!(
                "equation {eq_idx} ({}) live_outs length {} does not match out_shapes length {}",
                eq.prim_name,
                mask.len(),
                eq.out_shapes.len()
            ));
        }
        if !eq.out_itemsizes.is_empty() && eq.out_itemsizes.len() != eq.out_shapes.len() {
            return Err(format!(
                "equation {eq_idx} ({}) out_itemsizes length {} does not match out_shapes length {}",
                eq.prim_name,
                eq.out_itemsizes.len(),
                eq.out_shapes.len()
            ));
        }

        if !eq.is_language {
            for &oid in &eq.out_ids {
                canon_val.insert(oid, oid);
            }
            let entrywise_work = if eq.is_entrywise {
                Some(price_equation_op_work(eq, forms_table, target.spec(), false)?)
            } else {
                None
            };
            for (out_i, (sh, dt)) in eq.out_shapes.iter().zip(eq.out_dtypes.iter()).enumerate() {
                if let Some(ref mask) = eq.live_outs
                    && !mask[out_i]
                {
                    continue;
                }
                let itemsize_opt = eq
                    .out_itemsizes
                    .get(out_i)
                    .copied()
                    .flatten()
                    .map(f64::from)
                    .or_else(|| dtype_itemsize(dt).map(f64::from));
                let Some(itemsize) = itemsize_opt else {
                    acc.add(&Work::default(), f64::INFINITY)
                        .map_err(|e| e.to_string())?;
                    continue;
                };
                let stored = num_elements(sh) * itemsize;
                let mut w = Work {
                    device_bytes: stored,
                    kept_bytes: stored,
                    ..Work::default()
                };
                if let Some(ref ew) = entrywise_work {
                    w = w.add_parallel(ew).map_err(|e| e.to_string())?;
                }
                acc.add(&w, 0.0).map_err(|e| e.to_string())?;
            }
            continue;
        }

        // Validate mandatory structural discriminators and declared dot/reduction contracts BEFORE
        // CSE lookup so malformed duplicates never hit a prior entry and semantically distinct ops
        // (reductions on different axes, reshapes with `dimensions`, square transposes) never merge.
        let is_red = is_reduction_prim(&eq.prim_name);
        if is_red {
            let (Some(in_sh), Some(out_sh)) = (eq.in_shapes.first(), eq.out_shapes.first()) else {
                return Err(format!(
                    "reduction equation {eq_idx} ({}) missing input or output shape",
                    eq.prim_name
                ));
            };
            let Some(ref axes) = eq.reduce_axes else {
                return Err(format!(
                    "reduction equation {eq_idx} ({}) missing required 'reduce_axes'",
                    eq.prim_name
                ));
            };
            if crate::validate::kernel::reduce_shape(in_sh, axes).as_deref()
                != Some(out_sh.as_slice())
            {
                return Err(format!(
                    "reduction equation {eq_idx} ({}) reduce_axes {:?} disagrees with shapes {:?} -> {:?}",
                    eq.prim_name, axes, in_sh, out_sh
                ));
            }
        }
        let is_shape = matches!(
            eq.prim_name.as_str(),
            "broadcast_in_dim" | "reshape" | "transpose" | "squeeze"
        );

        // Semantic CSE matching `terms.py` hash-consing: canonicalize operands and deduplicate
        // identical language equations whose full semantic parameters are present. Because
        // `in_shapes`, `in_dtypes`, `out_shapes`, `out_dtypes`, and `product` are in the key,
        // malformed duplicates never collide with a valid prior entry.
        let canon_in_ids: Vec<i64> = eq
            .in_ids
            .iter()
            .map(|id| *canon_val.get(id).unwrap_or(id))
            .collect();
        let can_share = !eq.out_ids.is_empty() && (!is_shape || eq.param_key.is_some());
        if can_share {
            let expr_key = FusedExprKey {
                prim_name: &eq.prim_name,
                canon_in_ids,
                in_shapes: &eq.in_shapes,
                in_dtypes: &eq.in_dtypes,
                out_shapes: &eq.out_shapes,
                out_dtypes: &eq.out_dtypes,
                reduce_axes: eq.reduce_axes.as_deref(),
                param_key: eq.param_key.as_deref(),
                fp32_override: eq.fp32_override,
                reduce_precision_bits: eq.reduce_precision_bits,
                int_pow_exponent: eq.int_pow_exponent,
                convert_new_dtype: eq.convert_new_dtype.as_deref(),
                product: eq.product.as_ref(),
            };
            if let Some(prev_outs) = seen_expr.get(&expr_key) {
                for (&oid, &prev_oid) in eq.out_ids.iter().zip(prev_outs.iter()) {
                    canon_val.insert(oid, prev_oid);
                }
                continue;
            }
            for &oid in &eq.out_ids {
                canon_val.insert(oid, oid);
            }
            seen_expr.insert(expr_key, &eq.out_ids);
        } else {
            for &oid in &eq.out_ids {
                canon_val.insert(oid, oid);
            }
        }

        if is_shape {
            continue;
        }

        if is_red {
            let w = price_reduce_work(
                &eq.prim_name,
                &eq.in_shapes[0],
                &eq.out_shapes[0],
                eq.in_dtypes.first().map(String::as_str),
                forms_table,
                target.spec(),
            )
            .map_err(|e| e.to_string())?;
            acc.add(&w, 0.0).map_err(|e| e.to_string())?;
            continue;
        }

        if eq.prim_name == "dot_general" {
            let (Some(left), Some(right)) = (eq.in_shapes.first(), eq.in_shapes.get(1)) else {
                return Err(format!(
                    "dot_general equation {eq_idx} requires 2 input shapes"
                ));
            };
            let Some(ref prod) = eq.product else {
                return Err(format!(
                    "dot_general equation {eq_idx} missing 'product' metadata"
                ));
            };
            if eq.in_dtypes.len() != 2
                || eq.in_dtypes[0] != prod.lhs_dtype
                || eq.in_dtypes[1] != prod.rhs_dtype
            {
                return Err(format!(
                    "dot_general equation {eq_idx} in_dtypes {:?} disagrees with product ({:?}, {:?})",
                    eq.in_dtypes, prod.lhs_dtype, prod.rhs_dtype
                ));
            }
            if eq.out_dtypes.len() != 1 || eq.out_dtypes[0] != prod.made_dtype {
                return Err(format!(
                    "dot_general equation {eq_idx} out_dtypes {:?} disagrees with product made_dtype {:?}",
                    eq.out_dtypes, prod.made_dtype
                ));
            }
            let Some((w, extra, expected_out)) =
                price_dot_work(left, right, prod, forms_table, target.spec())
                    .map_err(|e| e.to_string())?
            else {
                return Err(format!(
                    "dot_general equation {eq_idx} has invalid batch/contracted axes for shapes {left:?} and {right:?}"
                ));
            };
            if eq.out_shapes.as_slice() != [expected_out.as_slice()] {
                return Err(format!(
                    "dot_general equation {eq_idx} out_shapes {:?} disagrees with dot_shape {:?}",
                    eq.out_shapes, expected_out
                ));
            }
            acc.add(&w, extra).map_err(|e| e.to_string())?;
            continue;
        }

        let w = price_equation_op_work(eq, forms_table, target.spec(), true)?;
        acc.add(&w, 0.0).map_err(|e| e.to_string())?;
    }

    let (mut work, extra_sum) = acc.finish();
    if min_kernels > 0.0 && work.kernels < min_kernels {
        work.kernels = min_kernels;
    }
    let extra = extra_sum.finish();
    let seconds = FusedSchedule { facts: target }.price(&work) + extra;
    Ok((work, seconds, extra))
}

#[inline]
const fn length_power(length: u64) -> u32 {
    if length <= 1 {
        0
    } else {
        64 - (length - 1).leading_zeros()
    }
}

/// Floating-point `(reach, minexp)` limits for `dtype_name`, matching `reach_of` and
/// `jnp.finfo(dtype).minexp`, or `None` for non-floating / opaque dtypes.
pub fn dtype_limits(dtype_name: &str) -> Option<(i64, i32)> {
    let info = DtypeInfo::from_name(dtype_name)?;
    Some((info.reach()?, info.minexp))
}

/// Reduction length facts `(sum_length_power, counting_sum)` matching `reduced` and
/// `counts_exactly`: `sum_length_power = ceil(log2(max(length, 1)))`, and `counting_sum` holds
/// iff `prim_name == "reduce_sum"`, the operand is a cast from `bool` to the same floating dtype
/// as the reduction output, and `2 * length <= 2^min(nmant + 1, maxexp - 1)`.
pub fn reduction_fact(
    prim_name: &str,
    out_dtype: Option<&str>,
    operand_dtype: Option<&str>,
    is_bool_cast: bool,
    length: u64,
) -> (u32, bool) {
    let power = length_power(length);
    let counting = if prim_name == "reduce_sum" && is_bool_cast {
        match (out_dtype, operand_dtype) {
            (Some(out_dt), Some(op_dt)) if out_dt == op_dt => {
                DtypeInfo::from_name(out_dt).is_some_and(|info| {
                    if !info.is_floating {
                        return false;
                    }
                    let limit_bits = (i32::from(info.nmant) + 1).min(info.maxexp - 1);
                    if limit_bits >= 65 {
                        true
                    } else if limit_bits <= 0 {
                        length == 0
                    } else {
                        u128::from(length) * 2 <= (1u128 << (limit_bits as u32))
                    }
                })
            }
            _ => false,
        }
    } else {
        false
    };
    (power, counting)
}

/// Contraction length facts `(contracted_length_power, exact_int8_product)` matching `contracted`.
pub fn contraction_fact(length: u64) -> (u32, bool) {
    (length_power(length), length > 0 && length <= 256)
}

/// Plans how a contraction (`lhs_contracted`, `rhs_contracted`, `lhs_batch`, `rhs_batch`) over
/// operands of shapes `left` and `right` executes as broadcast + multiply + `reduce_sum`.
pub fn plan_contraction_sums(
    lhs_contracted: &[usize],
    rhs_contracted: &[usize],
    lhs_batch: &[usize],
    rhs_batch: &[usize],
    left: &[usize],
    right: &[usize],
) -> Result<SumsLayoutPlan, String> {
    if lhs_contracted.len() != rhs_contracted.len() || lhs_batch.len() != rhs_batch.len() {
        return Err("mismatched contraction or batch dimension numbers".into());
    }
    let validate_side = |side_name: &str,
                         shape: &[usize],
                         contracted: &[usize],
                         batch: &[usize]|
     -> Result<(), String> {
        let mut seen = vec![false; shape.len()];
        for &ax in batch.iter().chain(contracted.iter()) {
            if ax >= shape.len() {
                return Err(format!(
                    "{side_name} axis {ax} out of bounds for rank {}",
                    shape.len()
                ));
            }
            if seen[ax] {
                return Err(format!("duplicate {side_name} axis {ax} in dimension_numbers"));
            }
            seen[ax] = true;
        }
        Ok(())
    };
    validate_side("lhs", left, lhs_contracted, lhs_batch)?;
    validate_side("rhs", right, rhs_contracted, rhs_batch)?;
    for (&lc, &rc) in lhs_contracted.iter().zip(rhs_contracted.iter()) {
        if left[lc] != right[rc] {
            return Err(format!(
                "contracted extent mismatch: lhs[{lc}]={} != rhs[{rc}]={}",
                left[lc], right[rc]
            ));
        }
    }
    for (&lb, &rb) in lhs_batch.iter().zip(rhs_batch.iter()) {
        if left[lb] != right[rb] {
            return Err(format!(
                "batch extent mismatch: lhs[{lb}]={} != rhs[{rb}]={}",
                left[lb], right[rb]
            ));
        }
    }
    let tag_side = |side: usize,
                    shape: &[usize],
                    contracted: &[usize],
                    batch: &[usize]|
     -> Vec<AxisTag> {
        let mut out = Vec::with_capacity(shape.len());
        for ax in 0..shape.len() {
            if let Some(bi) = batch.iter().position(|&b| b == ax) {
                out.push(AxisTag::Batch(bi));
            } else if let Some(ci) = contracted.iter().position(|&c| c == ax) {
                out.push(AxisTag::Contracted(ci));
            } else if side == 0 {
                out.push(AxisTag::LeftFree(ax));
            } else {
                out.push(AxisTag::RightFree(ax));
            }
        }
        out
    };
    let mut named0 = tag_side(0, left, lhs_contracted, lhs_batch);
    let mut named1 = tag_side(1, right, rhs_contracted, rhs_batch);

    let mut sizes: BTreeMap<AxisTag, usize> = BTreeMap::new();
    for (&tag, &ext) in named0.iter().zip(left.iter()) {
        sizes.insert(tag, ext);
    }
    for (&tag, &ext) in named1.iter().zip(right.iter()) {
        sizes.insert(tag, ext);
    }

    let mut made: Vec<AxisTag> = (0..lhs_batch.len()).map(AxisTag::Batch).collect();
    for &tag in &named0 {
        if matches!(tag, AxisTag::LeftFree(_)) {
            made.push(tag);
        }
    }
    for &tag in &named1 {
        if matches!(tag, AxisTag::RightFree(_)) {
            made.push(tag);
        }
    }

    let (order, laid) = if let Some(ord) = topo_sums_order(&named0, &named1, &made) {
        (ord, None)
    } else {
        let sort_side = |named: &[AxisTag]| -> Result<(Vec<AxisTag>, Vec<usize>), String> {
            let mut held = named.to_vec();
            held.sort();
            let mut perm = Vec::with_capacity(held.len());
            for t in &held {
                let pos = named
                    .iter()
                    .position(|x| x == t)
                    .ok_or_else(|| "internal sort_side tag mismatch".to_string())?;
                perm.push(pos);
            }
            Ok((held, perm))
        };
        let (held0, perm0) = sort_side(&named0)?;
        let (held1, perm1) = sort_side(&named1)?;
        let mut ord = made.clone();
        for &tag in &held0 {
            if matches!(tag, AxisTag::Contracted(_)) {
                ord.push(tag);
            }
        }
        named0 = held0;
        named1 = held1;
        (ord, Some((perm0, perm1)))
    };

    let map_spread = |named: &[AxisTag]| -> Result<Vec<usize>, String> {
        named
            .iter()
            .map(|t| {
                order
                    .iter()
                    .position(|x| x == t)
                    .ok_or_else(|| "internal contraction axis missing from order".to_string())
            })
            .collect()
    };
    let spread0 = map_spread(&named0)?;
    let spread1 = map_spread(&named1)?;
    let axes: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t, AxisTag::Contracted(_)))
        .map(|(i, _)| i)
        .collect();
    let extent: Vec<usize> = order
        .iter()
        .map(|t| {
            sizes
                .get(t)
                .copied()
                .ok_or_else(|| "internal contraction axis missing extent".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SumsLayoutPlan {
        extent,
        axes,
        spreads: (spread0, spread1),
        laid,
    })
}

// ---------------------------------------------------------------------------
// Native `Chunk` pricing & critical-path work (`dew.algebra.linear_scan`)
// ---------------------------------------------------------------------------

/// Pricing inputs for chunked linear-scan extraction (`linear_scan.derive`).
#[derive(Debug, Clone)]
pub struct ChunkPriceSpec {
    pub tokens: usize,
    pub keys: usize,
    pub values: usize,
    pub decay_keys: usize,
    pub apart: usize,
    pub across: bool,
    pub readout_stride: usize,
    pub target: PricedTarget,
    pub schedule: PriceSchedule,
    pub precision_names: Vec<String>,
    pub asks_default: bool,
    pub dot_arith: Option<DotArithmeticSpec>,
    pub dot_tpu_preset: Option<String>,
}

impl ChunkPriceSpec {
    /// Effective 2-level schedule used across chunk B&B, MILP, and reporting (`Carry` prices as `Fused`).
    pub const fn effective_schedule(&self) -> PriceSchedule {
        match self.schedule {
            PriceSchedule::Walk => PriceSchedule::Walk,
            PriceSchedule::Fused | PriceSchedule::Carry => PriceSchedule::Fused,
        }
    }

    /// Canonical 2-level cost for one chunk `Work` under `self.effective_schedule()`.
    pub fn work_to_cost(&self, work: &Work, extra: f64) -> MultiLevelCost {
        match self.effective_schedule() {
            PriceSchedule::Walk => MultiLevelCost::from_walk(work, &self.target, extra),
            PriceSchedule::Fused | PriceSchedule::Carry => {
                MultiLevelCost::from_fused(work, &self.target, extra)
            }
        }
    }

    fn chunk_product(
        &self,
        rows: usize,
        depth: usize,
        cols: usize,
        count: usize,
    ) -> Result<Work, AlgebraError> {
        let prec_refs: Vec<&str> = self.precision_names.iter().map(String::as_str).collect();
        product_work(
            ProductDims {
                rows,
                depth,
                columns: cols,
                count,
            },
            "float32",
            &prec_refs,
            self.asks_default,
            self.dot_arith,
            self.dot_tpu_preset.as_deref(),
            self.target.spec(),
        )
        .map_err(AlgebraError::Product)
    }
    /// Validates a Chunk DAG choice strictly through Lean-proved `validate::choice::check_choice`
    /// and prices the resulting work once against hardware rates, preserving `total_extra` as an
    /// exact unrounded `ExactSum`.
    pub fn check_dag_work_and_cost(
        &self,
        graph: &ExtractGraph,
        node_works: &[(Work, f64)],
        chosen_by_class: &BTreeMap<usize, usize>,
        root_class: usize,
    ) -> Result<(Work, ExactCost), AlgebraError> {
        let problem = build_chunk_choice_problem(graph, node_works, root_class, &[]);
        let (_, total_work, total_extra) =
            check_chunk_choice_with_problem(&problem, graph, node_works, root_class, chosen_by_class)?;
        let cost = ExactCost::priced_whole(&self.work_to_cost(&total_work, 0.0), &total_extra);
        Ok((total_work, cost))
    }

    /// Single canonical dependency-aware Chunk DAG pricer shared across greedy selection, exact
    /// B&B, MILP verification, and reported `critical_work`: sums non-span `Work` + `extra` via
    /// `ExactWorkSum` over unique reachable chosen nodes, computes `span` along the longest
    /// dependency chain from `root_class`, and prices the combined `Work` once against hardware
    /// rates.
    pub fn price_dag_work_and_cost(
        &self,
        graph: &ExtractGraph,
        node_works: &[(Work, f64)],
        chosen_by_class: &BTreeMap<usize, usize>,
        root_class: usize,
    ) -> Result<(Work, ExactCost), FactsError> {
        let (total_work, total_extra) =
            accumulate_chunk_dag_work(graph, node_works, chosen_by_class, root_class)?;
        let cost = ExactCost::priced_whole(&self.work_to_cost(&total_work, 0.0), &total_extra);
        Ok((total_work, cost))
    }
}

/// Read-only view of one `Chunk` e-graph node, shared between native and legacy extractors.
pub trait ChunkNodeView {
    fn op_name(&self) -> &str;
    fn child_shape(&self, idx: usize) -> (usize, usize);
    fn child_str(&self, idx: usize) -> Option<&str>;
    fn child_stateful(&self, idx: usize) -> bool;
}

/// Single-source-of-truth `Chunk` node pricer over any [`ChunkNodeView`].
pub fn chunk_node_work_and_extra_view<V: ChunkNodeView>(
    view: &V,
    spec: &ChunkPriceSpec,
) -> Result<(Work, f64), AlgebraError> {
    let c = spec.tokens as f64;
    let k = spec.keys as f64;
    let v = spec.values as f64;
    let d = spec.decay_keys as f64;
    let r = (spec.tokens / spec.readout_stride.max(1)) as f64;

    Ok(match view.op_name() {
        "ChunkSolve" => (Work::default(), f64::INFINITY),
        "ChunkSubstituted" => {
            if view.child_stateful(1) {
                return Ok((Work::default(), f64::INFINITY));
            }
            let (_, cols) = view.child_shape(1);
            let cols_f = cols as f64;
            (
                Work {
                    operations: 2.0 * c * c * cols_f,
                    span: 2.0 * c,
                    kept_bytes: c * kept_bytes(c * cols_f, LANE_BYTES),
                    ..Work::default()
                },
                0.0,
            )
        }
        "ChunkLoop" | "ChunkPlain" => {
            let corrected = view.op_name() == "ChunkLoop";
            let update_ops =
                k * v * (if corrected { 6.0 } else { 3.0 }) + if spec.across { k * v } else { 0.0 };
            let states = if spec.apart > 1 { 2.0 } else { 1.0 };
            (
                Work {
                    operations: c * update_ops + r * 2.0 * k * v,
                    exponentials: c * (d + if spec.across { v } else { 0.0 }),
                    span: 2.0 * c,
                    kept_bytes: kept_bytes(c * states * k * v, LANE_BYTES),
                    ..Work::default()
                },
                0.0,
            )
        }
        "ChunkPrefix" => (
            Work {
                operations: c * d,
                kernels: 1.0,
                kept_bytes: kept_bytes(c * d, LANE_BYTES),
                ..Work::default()
            },
            0.0,
        ),
        "ChunkAcrossPrefix" => (
            Work {
                operations: c * v,
                kernels: 1.0,
                kept_bytes: kept_bytes(c * v, LANE_BYTES),
                ..Work::default()
            },
            0.0,
        ),
        "ChunkDecay" | "ChunkAcross" => {
            let width = if view.op_name() == "ChunkDecay" { d } else { v };
            let part = view.child_str(0).unwrap_or("");
            if part.ends_with("_readout") {
                return Ok((Work::default(), 0.0));
            }
            let factors = match part {
                "entering" | "to_last" | "entering_before" => c * width,
                "whole" => width,
                "between" | "between_before" => c * c * width,
                _ => 0.0,
            };
            if part.ends_with("_before") {
                (
                    Work {
                        operations: factors,
                        kept_bytes: kept_bytes(factors, LANE_BYTES),
                        ..Work::default()
                    },
                    0.0,
                )
            } else {
                (
                    Work {
                        operations: factors,
                        exponentials: factors,
                        ..Work::default()
                    },
                    0.0,
                )
            }
        }
        "ChunkGram" => {
            let (rows, _) = view.child_shape(0);
            let (cols, _) = view.child_shape(1);
            if spec.decay_keys == 1 {
                let prod = spec.chunk_product(rows, spec.keys, cols, 1)?;
                let extra_ops = Work {
                    operations: 2.0 * (rows as f64) * (cols as f64),
                    ..Work::default()
                };
                (prod.add_parallel(&extra_ops)?, 0.0)
            } else {
                (
                    Work {
                        operations: 3.0 * (rows as f64) * (cols as f64) * k,
                        kernels: 1.0,
                        kept_bytes: kept_bytes((rows as f64) * (cols as f64), LANE_BYTES),
                        ..Work::default()
                    },
                    0.0,
                )
            }
        }
        "ChunkSpread" => {
            let reads = spec.chunk_product(spec.tokens, spec.values, spec.tokens, 1)?;
            let rest = if spec.decay_keys == 1 {
                spec.chunk_product(spec.tokens, spec.tokens, spec.keys, 1)?
            } else {
                Work {
                    operations: 3.0 * c * c * k,
                    kernels: 1.0,
                    kept_bytes: kept_bytes(c * k, LANE_BYTES),
                    ..Work::default()
                }
            };
            (reads.add_parallel(&rest)?, 0.0)
        }
        "ChunkApplied" => (spec.chunk_product(spec.tokens, spec.values, spec.keys, 1)?, 0.0),
        "ChunkWeighed" => (
            Work {
                operations: 3.0 * c * c * v,
                kernels: 1.0,
                kept_bytes: kept_bytes(c * v, LANE_BYTES),
                ..Work::default()
            },
            0.0,
        ),
        "ChunkColumns" | "ChunkDecayed" => (
            Work {
                operations: k * v,
                ..Work::default()
            },
            0.0,
        ),
        "ChunkDoubled" => {
            let levels = ((spec.tokens.max(2) as f64).log2().ceil() as usize).max(1);
            let prod = spec.chunk_product(spec.tokens, spec.tokens, spec.tokens, 2 * levels)?;
            let extra_ops = Work {
                operations: (levels as f64) * c * c,
                ..Work::default()
            };
            (prod.add_parallel(&extra_ops)?, 0.0)
        }
        "ChunkMatmul" => {
            let (l_rows, l_cols) = view.child_shape(0);
            let (_, r_cols) = view.child_shape(1);
            (spec.chunk_product(l_rows, l_cols, r_cols, 1)?, 0.0)
        }
        "ChunkWritten" => {
            let prod = spec.chunk_product(spec.keys, spec.tokens, spec.values, 1)?;
            let extra_ops = Work {
                operations: c * k,
                ..Work::default()
            };
            (prod.add_parallel(&extra_ops)?, 0.0)
        }
        "ChunkRows" | "ChunkTimes" | "ChunkPlus" | "ChunkMinus" => {
            let (rows, cols) = view.child_shape(0);
            (
                Work {
                    operations: (rows as f64) * (cols as f64),
                    ..Work::default()
                },
                0.0,
            )
        }
        _ => (Work::default(), 0.0),
    })
}

fn accumulate_chunk_dag_work(
    graph: &ExtractGraph,
    node_works: &[(Work, f64)],
    chosen_by_class: &BTreeMap<usize, usize>,
    root_class: usize,
) -> Result<(Work, ExactSum), FactsError> {
    let mut visited: BTreeMap<usize, f64> = BTreeMap::new();
    let mut reached_nodes = Vec::new();
    let mut stack: Vec<(usize, bool)> = vec![(root_class, false)];

    while let Some((cls, ready)) = stack.pop() {
        if visited.contains_key(&cls) {
            continue;
        }
        let Some(&nid) = chosen_by_class.get(&cls) else {
            continue;
        };
        let node = &graph.nodes()[nid];
        if ready {
            reached_nodes.push(nid);
            let own_span = node_works[nid].0.span;
            let mut max_child_span = 0.0f64;
            for &ch_cls in &node.unique_children {
                if let Some(&s) = visited.get(&ch_cls)
                    && (s.is_nan() || s > max_child_span)
                {
                    max_child_span = s;
                }
            }
            visited.insert(cls, own_span + max_child_span);
        } else {
            stack.push((cls, true));
            for &ch_cls in node.unique_children.iter().rev() {
                if !visited.contains_key(&ch_cls) {
                    stack.push((ch_cls, false));
                }
            }
        }
    }

    reached_nodes.sort_unstable();
    reached_nodes.dedup();
    let mut acc = ExactWorkSum::default();
    for nid in reached_nodes {
        let (own, extra) = &node_works[nid];
        let mut own_no_span = own.clone();
        own_no_span.span = 0.0;
        acc.add(&own_no_span, *extra)?;
    }

    let (mut total, total_extra) = acc.finish();
    total.span = visited.get(&root_class).copied().unwrap_or(0.0);
    Ok((total, total_extra))
}

/// Computes exact deduplicated work + critical-path `span` summed along longest chains
/// over an extracted `Chunk` DAG (`linear_scan._priced`) using `ExactWorkSum`.
pub fn chunk_critical_path_work(
    graph: &ExtractGraph,
    node_works: &[(Work, f64)],
    chosen_by_class: &BTreeMap<usize, usize>,
    root_class: usize,
) -> Result<Work, FactsError> {
    Ok(accumulate_chunk_dag_work(graph, node_works, chosen_by_class, root_class)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::driver::{NativeOracleConfig, native_saturate_and_extract_region_full};
    use crate::egraph::session::{TypedNodeDef, TypedRegionJob, TypedSeed};
    use crate::engine::DEFAULT_SATURATION;
    use crate::schema::{CtorId, FuncId, RelId};
    use crate::extract::{
        ExactExtraction, ExtractionResult, cmp_sums, extract_exact_dag_monotone_slice,
        extract_greedy_dag_with,
    };
    use crate::validate::CheckedOp;
    use rime_facts::catalog::target_by_sku;

    /// A chunk product a TPU precision prices fails on an unknown precision (it priced zero work).
    #[test]
    fn chunk_product_fails_on_an_unknown_tpu_precision() {
        let v5e = rime_facts::catalog::target_by_generation("v5e").unwrap();
        let mut cspec = ChunkPriceSpec {
            tokens: 8,
            keys: 8,
            values: 8,
            decay_keys: 1,
            apart: 1,
            across: false,
            readout_stride: 1,
            target: PricedTarget::new(v5e).unwrap(),
            schedule: PriceSchedule::Fused,
            precision_names: vec!["HIGHEST".into()],
            asks_default: false,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let priced = cspec.chunk_product(8, 8, 8, 1).unwrap();
        assert!(priced.flops > 0.0);
        cspec.precision_names = vec!["HIGHER_STILL".into()];
        assert!(matches!(cspec.chunk_product(8, 8, 8, 1), Err(AlgebraError::Product(_))));
    }

    #[test]
    fn prices_distributivity_on_real_h100_target_and_picks_factored_form() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();

        let mut leaves = BTreeMap::new();
        for idx in 0..3 {
            leaves.insert(
                idx,
                LeafPriceInfo {
                    shape: vec![1024, 1024],
                    dtype: "float32".to_string(),
                    itemsize_override: None,
                    outside_work: None,
                },
            );
        }
        let params = vec![
            ParamPriceInfo {
                prim_name: "mul".to_string(),
                registered_op: Some(("binary".to_string(), "mul".to_string())),
                op_checked: true,
                reduce_axes: Vec::new(),
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: Vec::new(),
                shaped_axes: Vec::new(),
            },
            ParamPriceInfo {
                prim_name: "add".to_string(),
                registered_op: Some(("binary".to_string(), "add".to_string())),
                op_checked: true,
                reduce_axes: Vec::new(),
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: Vec::new(),
                shaped_axes: Vec::new(),
            },
        ];

        let price_spec = RegionPriceSpec {
            target: h100,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves,
            params,
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };

        // Build `(a * x) + (a * y)` directly in the native typed e-graph.
        let i0 = 0usize;
        let i1 = 1usize;
        let i2 = 2usize;
        let i4 = 3usize;
        let i100 = 4usize;
        let s_mul = 5usize;
        let s_add = 6usize;
        let s_f32 = 7usize;
        let v_shape = 8usize;
        let n_a = 9usize;
        let n_x = 10usize;
        let n_y = 11usize;
        let n_ax = 12usize;
        let n_ay = 13usize;
        let n_root_expr = 14usize;
        let v_bundle = 15usize;
        let n_bundle = 16usize;

        let nodes = vec![
            TypedNodeDef::Int(0),
            TypedNodeDef::Int(1),
            TypedNodeDef::Int(2),
            TypedNodeDef::Int(4),
            TypedNodeDef::Int(100),
            TypedNodeDef::Str("mul".into()),
            TypedNodeDef::Str("add".into()),
            TypedNodeDef::Str("float32".into()),
            TypedNodeDef::IntVec(vec![1024, 1024]),
            TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![i0] },
            TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![i1] },
            TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![i2] },
            TypedNodeDef::Ctor { ctor: CtorId::TermBinary, children: vec![n_a, s_mul, n_x, i0] },
            TypedNodeDef::Ctor { ctor: CtorId::TermBinary, children: vec![n_a, s_mul, n_y, i0] },
            TypedNodeDef::Ctor { ctor: CtorId::TermBinary, children: vec![n_ax, s_add, n_ay, i1] },
            TypedNodeDef::TermVec(vec![n_root_expr]),
            TypedNodeDef::Ctor { ctor: CtorId::TermBundle, children: vec![v_bundle] },
        ];
        let mut seeds = vec![
            TypedSeed::Set { func: FuncId::Reach, args: vec![], val: i100 },
            TypedSeed::Fact { rel: RelId::Plain, args: vec![i0] },
            TypedSeed::Fact { rel: RelId::Plain, args: vec![i1] },
        ];
        for n in [n_a, n_x, n_y, n_ax, n_ay, n_root_expr] {
            seeds.push(TypedSeed::Set {
                func: FuncId::Shape,
                args: vec![n],
                val: v_shape,
            });
            seeds.push(TypedSeed::Set {
                func: FuncId::Dtype,
                args: vec![n],
                val: s_f32,
            });
            seeds.push(TypedSeed::Set {
                func: FuncId::Log2Bound,
                args: vec![n],
                val: i4,
            });
        }
        let job = TypedRegionJob {
            nodes,
            seeds,
            roots: vec![("main".into(), n_bundle)],
            equations: 3,
            depth: 2,
            admitted_rulesets: vec!["identities".into(), "linear".into()],
            saturation: DEFAULT_SATURATION,
        };
        let ext = native_saturate_and_extract_region_full(
            &job,
            &[],
            &price_spec,
            Some("main"),
            false,
            false,
            true,
            None,
            false,
            50_000,
            0,
            0,
            NativeOracleConfig::default(),
        )
        .expect("native exact extraction");
        // Three 1024x1024 float32 leaf reads (12 MiB) + 2 elementwise ops (factored a*(x+y))
        // must be strictly cheaper than 3 elementwise ops (a*x + a*y) and > 0 seconds!
        assert!(ext.total_cost.levels[0].valued() > 0.0);
        // Verify factored choice uses 2 TermBinary nodes instead of 3.
        let binary_count = ext
            .dag
            .ops
            .iter()
            .filter(|op| matches!(op, CheckedOp::TermBinary(_)))
            .count();
        assert_eq!(binary_count, 2);
    }

    /// A stable walk's exact extraction orders DAGs by their level values exactly, from the
    /// evaluator through the search's pruning and selection: `b` runs `a`'s operations and one
    /// tensor flop (a dearer second level, its first unmoved) and adds 1.001, where `a` and its `tail` add 1 and
    /// 0.001, exactly 1.0010000000000000000208.., above 1.001's 1.0009999999999998899... Rounded,
    /// the extras tie, so a search seeded with `a` would keep it on its cheaper second level.
    #[test]
    fn a_stable_walk_chooses_by_exact_level_values_where_rounded_extras_tie() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();
        let spec = RegionPriceSpec {
            target: h100,
            schedule: PriceSchedule::Walk,
            stable: true,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves: BTreeMap::new(),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        assert_eq!(1.0 + 1e-3, 1.001);
        let ran = Work {
            operations: 1e6,
            ..Work::default()
        };
        let works = vec![
            (ran.clone(), false, 1.0),
            (Work::default(), false, 1e-3),
            (
                Work {
                    flops: 1.0,
                    ..ran
                },
                false,
                1.001,
            ),
        ];
        let mut g = ExtractGraph::new(2, spec.num_levels());
        let node = |i: usize| spec.work_to_cost(&works[i].0, works[i].2, false);
        let a = g.add_node(0, "a", vec![1], node(0)).unwrap();
        let tail = g.add_node(1, "tail", vec![], node(1)).unwrap();
        let b = g.add_node(0, "b", vec![], node(2)).unwrap();
        let price = |nodes: &[usize]| spec.sum_nodes_to_cost(&works, nodes).unwrap();
        let (cost_a, cost_b) = (price(&[a, tail]), price(&[b]));
        assert_eq!(cost_b.cmp_exact(&cost_a), std::cmp::Ordering::Less);
        assert_eq!(cmp_sums(&cost_b.value_at(1), &cost_a.value_at(1)), std::cmp::Ordering::Greater);

        let greedy = extract_greedy_dag_with(&g, 0, price).unwrap();
        assert_eq!(greedy.chosen_nodes, vec![b]);
        let seeded_with_a = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, a), (1, tail)]),
            chosen_nodes: vec![a, tail],
            total_cost: cost_a,
        };
        let mut eval = RegionRawWorkEvaluator::new(&spec, &works);
        let can_prune = eval.can_prune();
        assert!(can_prune);
        let solved = extract_exact_dag_monotone_slice(
            &g,
            0,
            1000,
            can_prune,
            seeded_with_a,
            |_, nodes, len, out| eval.eval_into(&nodes[..len], out),
            |_, nodes| price(nodes),
        );
        let Some(ExactExtraction::Solved(best)) = solved else {
            panic!("expected a solved extraction");
        };
        assert_eq!(best.chosen_nodes, vec![b]);
        assert_eq!(best.total_cost, cost_b);
    }

    #[test]
    fn zero_alloc_region_and_chunk_evaluators_match_canonical_pricers_bit_for_bit() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();
        let w0 = Work {
            operations: 1_000_000.0,
            exponentials: 12_345.0,
            flops: 4_096.0,
            kept_bytes: 8_192.0,
            span: 12.0,
            kernels: 1.0,
            ..Work::default()
        };
        let w1 = Work {
            operations: 2_500_000.0,
            conversions: 512.0,
            integer_operations: 9_000.0,
            device_bytes: 16_384.0,
            span: 8.0,
            ..Work::default()
        };
        let region_works = vec![(w0.clone(), true, 1e-3), (w1.clone(), false, 0.0)];

        for sched in [PriceSchedule::Fused, PriceSchedule::Walk, PriceSchedule::Carry] {
            let spec = RegionPriceSpec {
                target: h100.clone(),
                schedule: sched,
                stable: false,
                forbid_derivation_markers: false,
                forms_table: FormsTable::None,
                leaves: BTreeMap::new(),
                params: Vec::new(),
                literals: None,
                expected_roots: None,
                states: Vec::new(),
                allowed_state_sides: None,
                rescaled_ops: Vec::new(),
            };
            let mut eval = RegionRawWorkEvaluator::new(&spec, &region_works);
            assert!(eval.can_prune());
            let mut out = vec![ExactSum::new(); spec.num_levels()];
            for subset in [&[0usize][..], &[1usize][..], &[0, 1][..], &[1, 0][..]] {
                eval.eval_into(subset, &mut out);
                let ref_cost = spec.sum_nodes_to_cost(&region_works, subset).unwrap();
                for (i, lvl) in ref_cost.levels.iter().enumerate() {
                    assert_eq!(
                        cmp_sums(&out[i], &lvl.value()),
                        std::cmp::Ordering::Equal,
                        "schedule={sched:?} subset={subset:?} level={i}"
                    );
                }
            }
        }

        // Chunk dependency-chain span: ChunkPlain (2*64 = 128) over ChunkSubstituted (2*64 = 128)
        // MUST sum spans along the chain to 256, matching ChunkPriceSpec::price_dag_work_and_cost!
        let cspec = ChunkPriceSpec {
            tokens: 64,
            keys: 64,
            values: 64,
            decay_keys: 1,
            apart: 1,
            across: false,
            readout_stride: 1,
            target: h100,
            schedule: PriceSchedule::Walk,
            precision_names: vec!["default".into()],
            asks_default: true,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let w_sub = Work {
            operations: 500_000.0,
            span: 128.0,
            ..Work::default()
        };
        let w_plain = Work {
            operations: 200_000.0,
            span: 128.0,
            ..Work::default()
        };
        let mut g = ExtractGraph::new(2, 2);
        let n_plain = g.add_node(0, "ChunkPlain", vec![1], MultiLevelCost::zero(2)).unwrap();
        let n_sub = g.add_node(1, "ChunkSubstituted", vec![], MultiLevelCost::zero(2)).unwrap();
        let cworks = vec![(w_plain, 0.0), (w_sub, 0.0)];

        let mut ceval = ChunkCriticalPathEvaluator::new(&g, &cspec, &cworks);
        assert!(ceval.can_prune());
        // Partial DAG (only root chosen) must be <= full DAG (subset monotonicity).
        let mut partial_vals = [ExactSum::new(); 2];
        ceval.eval_into(&[n_plain, crate::extract::UNCHOSEN], &[n_plain], 0, &mut partial_vals);
        let mut full_vals = [ExactSum::new(); 2];
        ceval.eval_into(&[n_plain, n_sub], &[n_plain, n_sub], 0, &mut full_vals);
        for (partial, full) in partial_vals.iter().zip(&full_vals) {
            assert_ne!(cmp_sums(partial, full), std::cmp::Ordering::Greater);
        }

        let mut map = BTreeMap::new();
        map.insert(0, n_plain);
        map.insert(1, n_sub);
        let (work, cost) = cspec.price_dag_work_and_cost(&g, &cworks, &map, 0).unwrap();
        assert_eq!(work.span, 256.0);
        assert_eq!(cmp_sums(&full_vals[0], &cost.value_at(0)), std::cmp::Ordering::Equal);
        assert_eq!(cmp_sums(&full_vals[1], &cost.value_at(1)), std::cmp::Ordering::Equal);
    }

    #[test]
    fn milp_lower_bound_coefficients_never_exceed_canonical_raw_work_cost() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();
        // Verify sound lower-bound property `L_lo(y) <= E_canon(y) / unit` including `1/10 + 2/10`
        // rounding cases across all three schedules.
        let wa = Work {
            operations: 1.0,
            exponentials: 3.0,
            device_bytes: 7.0,
            span: 11.0,
            kernels: 1.0,
            ..Work::default()
        };
        let wb = Work {
            operations: 2.0,
            exponentials: 5.0,
            device_bytes: 13.0,
            span: 19.0,
            kernels: 1.0,
            ..Work::default()
        };
        let works = vec![(wa, true, 0.1), (wb, false, 0.2)];
        for sched in [PriceSchedule::Fused, PriceSchedule::Walk, PriceSchedule::Carry] {
            let spec = RegionPriceSpec {
                target: h100.clone(),
                schedule: sched,
                stable: false,
                forbid_derivation_markers: false,
                forms_table: FormsTable::None,
                leaves: BTreeMap::new(),
                params: Vec::new(),
                literals: None,
                expected_roots: None,
                states: Vec::new(),
                allowed_state_sides: None,
                rescaled_ops: Vec::new(),
            };
            let canon = spec.sum_nodes_to_cost(&works, &[0, 1]).unwrap();
            for (depth, canon_level) in canon.levels.iter().enumerate() {
                let canon_v = canon_level.valued();
                let unit = if canon_v > 0.0 { canon_v } else { 1.0 };
                let (sa, pa, aa) =
                    raw_work_milp_level(&h100, sched, &works[0].0, works[0].1, works[0].2, depth, unit, true);
                let (sb, pb, ab) =
                    raw_work_milp_level(&h100, sched, &works[1].0, works[1].1, works[1].2, depth, unit, true);
                let mut best_piece = pa.max(pb);
                for (x, y) in sa.iter().zip(sb.iter()) {
                    let s = x + y;
                    if s > best_piece {
                        best_piece = s;
                    }
                }
                let milp_lo = best_piece + (aa + ab);
                let canon_scaled = canon_v / unit;
                assert!(
                    milp_lo <= canon_scaled,
                    "MILP lower bound exceeded canonical cost at sched={sched:?} depth={depth}: {milp_lo} > {canon_scaled}"
                );
                if canon_scaled > 0.0 {
                    assert!(
                        (canon_scaled - milp_lo) <= 1e-11 * canon_scaled.max(1.0),
                        "MILP lower bound unexpectedly loose at sched={sched:?} depth={depth}: gap={}",
                        canon_scaled - milp_lo
                    );
                }
            }
        }
    }

    #[test]
    fn lower_div_real_encloses_two_round_subnormal_underflow() {
        // Subnormal counterexample: `2^-1074 / 4.0` underflows to `0.0` in `rime_facts::work::units`
        // before scaling by `unit = 2^-10`, while combined `2^-1074 / (4.0 * 2^-10) = 2^-1066 > 0`.
        let tiny = f64::from_bits(1); // 2^-1074
        let rate = 4.0;
        let unit = 2.0_f64.powi(-10);
        assert_eq!(tiny / rate, 0.0);
        assert_eq!(lower_div_real(tiny, rate, unit), 0.0);
        // Also holds at the subnormal threshold itself (`MIN_POSITIVE / 2` underflows to subnormal).
        let sub = f64::MIN_POSITIVE * 0.5;
        assert_eq!(lower_div_real(sub, 1.0, unit), 0.0);
        // Step-1 overflow returns `0.0` (sound lower bound on both `+inf` and real quotient).
        assert_eq!(lower_div_real(f64::MAX, 1e-100, 1e-3), 0.0);
        // Step-2 overflow from finite normal step-1 returns `f64::MAX.next_down()`.
        assert_eq!(lower_div_real(1.0, 1.0, f64::from_bits(1)), f64::MAX.next_down());
        // Huge `rate * unit` overflow stays tight (`amount / rate` is finite normal).
        let tight = lower_div_real(1e300, 1e200, 1e200);
        assert!(tight > 9.999_999_999e-101 && tight < (1e300_f64 / 1e200_f64) / 1e200_f64);
        // Power-of-two rounding boundary where RNE rounds up by nearly 0.5 ULP at both divisions.
        let p2_a = 1.0 - f64::EPSILON * 0.5; // 1 - 2^-53
        let p2_lb = lower_div_real(p2_a, 1.0 - f64::EPSILON * 0.5, 1.0);
        assert!(p2_lb > 0.0 && p2_lb < 1.0);
        // Normal range remains tight (`<= canon_sec / unit` within 4 ULPs).
        let lb = lower_div_real(1e12, 1e15, 1e-3);
        assert!(lb > 0.999_999_999_999 && lb <= (1e12 / 1e15) / 1e-3);
    }

    #[test]
    fn lean_choice_checker_validates_region_and_chunk_choices_and_rejects_faults() {
        let mut g = ExtractGraph::new(3, 2);
        let n_root_ab = g.add_node(0, "root_ab", vec![1, 2], MultiLevelCost::zero(2)).unwrap();
        let n_root_a = g.add_node(0, "root_a", vec![1], MultiLevelCost::zero(2)).unwrap();
        let n_leaf1 = g.add_node(1, "leaf1", vec![], MultiLevelCost::zero(2)).unwrap();
        let n_leaf2 = g.add_node(2, "leaf2", vec![1], MultiLevelCost::zero(2)).unwrap();
        let n_cycle2 = g.add_node(2, "cycle2", vec![0], MultiLevelCost::zero(2)).unwrap();

        let works = vec![
            (Work { operations: 0.1, span: 2.0, ..Work::default() }, false, 0.25),
            (Work { operations: 0.7, span: 5.0, ..Work::default() }, true, 0.5),
            (Work { operations: 0.2, span: 3.0, ..Work::default() }, false, 0.0),
            (Work { operations: 0.3, span: 4.0, ..Work::default() }, true, 0.125),
            (Work { operations: 1.0, span: 1.0, ..Work::default() }, false, 0.0),
        ];

        // 1. Valid region choice with a no-good cut excluding `{n_root_ab, n_leaf2}`:
        let problem = build_region_choice_problem(&g, &works, 0, true, &[vec![n_root_ab, n_leaf2]]);
        let ok_choice = BTreeMap::from([(0, n_root_a), (1, n_leaf1)]);
        let (pruned, main_w, seq_w, main_ex, seq_ex) =
            check_region_choice_with_problem(&problem, &g, &works, 0, true, &ok_choice)
                .expect("valid carry choice");
        assert_eq!(pruned, ok_choice);
        assert_eq!(main_w.operations, 0.2);
        assert_eq!(main_w.span, 3.0);
        assert_eq!(main_ex.finish(), 0.0);
        assert_eq!(seq_w.operations, 0.7);
        assert_eq!(seq_w.span, 5.0);
        assert_eq!(seq_ex.finish(), 0.5);

        // 2. Violated no-good cut rejected by Lean `check_choice`.
        let cut_choice = BTreeMap::from([(0, n_root_ab), (1, n_leaf1), (2, n_leaf2)]);
        assert!(check_region_choice_with_problem(&problem, &g, &works, 0, true, &cut_choice).is_err());

        // 3. Cyclic choice rejected.
        let cyclic_choice = BTreeMap::from([(0, n_root_ab), (1, n_leaf1), (2, n_cycle2)]);
        assert!(check_region_choice_with_problem(&problem, &g, &works, 0, true, &cyclic_choice).is_err());

        // 4. Negative work counter rejected (`ChoiceFault::Price`).
        let mut neg_works = works.clone();
        neg_works[n_leaf1].0.operations = -1.0;
        let neg_problem = build_region_choice_problem(&g, &neg_works, 0, false, &[]);
        assert!(check_region_choice_with_problem(&neg_problem, &g, &neg_works, 0, false, &ok_choice).is_err());

        // 5. Chunk choice computes exact critical-path span along Lean-certified rank order:
        //    root(2) -> leaf2(4) -> leaf1(3) => critical path = 2 + 4 + 3 = 9.
        let cworks: Vec<(Work, f64)> = works.iter().map(|(w, _, ex)| (w.clone(), *ex)).collect();
        let cprob = build_chunk_choice_problem(&g, &cworks, 0, &[]);
        let (_, cwork, cextra) =
            check_chunk_choice_with_problem(&cprob, &g, &cworks, 0, &cut_choice)
                .expect("valid chunk choice");
        assert_eq!(cwork.span, 9.0);
        assert_eq!(cextra.finish(), 0.375);
        assert!((cwork.operations - 0.6).abs() < 1e-15);
    }

    #[test]
    fn price_fused_equations_and_region_facts_match_egraph_contract() {
        let h100 = rime_facts::catalog::target_by_generation("sm90").unwrap();
        let priced = PricedTarget::new(h100).unwrap();

        let make_eq = |prim: &str,
                       in_ids: Vec<i64>,
                       out_ids: Vec<i64>,
                       in_shapes: Vec<Vec<usize>>,
                       in_dtypes: Vec<&str>,
                       out_shapes: Vec<Vec<usize>>,
                       out_dtypes: Vec<&str>| FusedEquationSpec {
            prim_name: prim.into(),
            in_ids,
            out_ids,
            in_shapes,
            in_dtypes: in_dtypes.into_iter().map(str::to_owned).collect(),
            out_shapes,
            out_dtypes: out_dtypes.into_iter().map(str::to_owned).collect(),
            is_language: true,
            is_entrywise: false,
            live_outs: None,
            out_itemsizes: vec![],
            reduce_axes: None,
            param_key: None,
            fp32_override: None,
            reduce_precision_bits: None,
            int_pow_exponent: None,
            convert_new_dtype: None,
            product: None,
        };

        // 1. Elementwise-only program gets min_kernels=1.0 launch floor and leaf read bytes.
        let elem_eqs = vec![
            make_eq("add", vec![0, 1], vec![2], vec![vec![64, 128], vec![64, 128]], vec!["bfloat16", "bfloat16"], vec![vec![64, 128]], vec!["bfloat16"]),
            make_eq("broadcast_in_dim", vec![2], vec![3], vec![vec![64, 128]], vec!["bfloat16"], vec![vec![2, 64, 128]], vec!["bfloat16"]),
        ];
        let (w1, s1, ex1) =
            price_fused_equations(&elem_eqs, &[16384.0, 16384.0], &priced, 1.0, FormsTable::None)
                .unwrap();
        assert_eq!(w1.device_bytes, 32768.0);
        assert_eq!(w1.kept_bytes, 32768.0);
        assert_eq!(w1.operations, 8192.0);
        assert_eq!(w1.kernels, 1.0);
        assert_eq!(ex1, 0.0);
        assert_eq!(s1, FusedSchedule { facts: &priced }.price(&w1));

        let (w0, _, _) =
            price_fused_equations(&elem_eqs, &[16384.0, 16384.0], &priced, 0.0, FormsTable::None)
                .unwrap();
        assert_eq!(w0.kernels, 0.0);

        // 2. Semantic CSE deduplication: repeated identical reduce_sum(x) is 1 kernel (even through
        //    identical shape views), whereas equal-shaped distinct operands, distinct reduce_axes,
        //    distinct param_keys, or shape ops without param_key stay 2 kernels.
        let mut r_a = make_eq("reduce_sum", vec![0], vec![10], vec![vec![64, 64]], vec!["float32"], vec![vec![64]], vec!["float32"]);
        r_a.reduce_axes = Some(vec![1]);
        let mut r_dup = r_a.clone();
        r_dup.out_ids = vec![11];
        let (w_dup, _, _) = price_fused_equations(&[r_a.clone(), r_dup], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_dup.kernels, 1.0);
        assert_eq!(w_dup.operations, 64.0 * 64.0);

        let mut r_other_axis = r_a.clone();
        r_other_axis.out_ids = vec![11];
        r_other_axis.reduce_axes = Some(vec![0]);
        let (w_ax, _, _) = price_fused_equations(&[r_a.clone(), r_other_axis], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_ax.kernels, 2.0);

        // Valid empty reduce_axes (`Some(vec![])`) keeps shape unchanged; omitted `None` fails loudly.
        let mut r_empty = make_eq("reduce_sum", vec![0], vec![12], vec![vec![64, 64]], vec!["float32"], vec![vec![64, 64]], vec!["float32"]);
        r_empty.reduce_axes = Some(vec![]);
        assert_eq!(price_fused_equations(&[r_empty], &[], &priced, 1.0, FormsTable::None).unwrap().0.kernels, 1.0);
        let r_missing_axes = make_eq("reduce_sum", vec![0], vec![12], vec![vec![64, 64]], vec!["float32"], vec![vec![64]], vec!["float32"]);
        assert!(price_fused_equations(&[r_missing_axes], &[], &priced, 1.0, FormsTable::None).is_err());

        let mut r_distinct = r_a.clone();
        r_distinct.in_ids = vec![1];
        r_distinct.out_ids = vec![11];
        let (w_dist, _, _) = price_fused_equations(&[r_a, r_distinct], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_dist.kernels, 2.0);
        assert_eq!(w_dist.operations, 2.0 * 64.0 * 64.0);

        let mut t1 = make_eq("transpose", vec![0], vec![20], vec![vec![64, 64]], vec!["float32"], vec![vec![64, 64]], vec!["float32"]);
        t1.param_key = Some("1,0".into());
        let mut t2_same = t1.clone();
        t2_same.out_ids = vec![21];
        let mut rt1 = make_eq("reduce_sum", vec![20], vec![22], vec![vec![64, 64]], vec!["float32"], vec![vec![64]], vec!["float32"]);
        rt1.reduce_axes = Some(vec![1]);
        let mut rt2 = rt1.clone();
        rt2.in_ids = vec![21];
        rt2.out_ids = vec![23];
        let (w_tr_same, _, _) = price_fused_equations(&[t1.clone(), t2_same, rt1.clone(), rt2.clone()], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_tr_same.kernels, 1.0);
        let mut t2_diff = t1.clone();
        t2_diff.out_ids = vec![21];
        t2_diff.param_key = Some("0,1".into());
        let (w_tr_diff, _, _) = price_fused_equations(&[t1.clone(), t2_diff, rt1.clone(), rt2.clone()], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_tr_diff.kernels, 2.0);
        // Square transposes and reshapes with omitted `param_key` never falsely merge.
        let mut t1_nokey = t1;
        t1_nokey.param_key = None;
        let mut t2_nokey = t1_nokey.clone();
        t2_nokey.out_ids = vec![21];
        let (w_tr_nokey, _, _) = price_fused_equations(&[t1_nokey, t2_nokey, rt1.clone(), rt2.clone()], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_tr_nokey.kernels, 2.0);
        let rs1 = make_eq("reshape", vec![0], vec![20], vec![vec![2, 3]], vec!["float32"], vec![vec![3, 2]], vec!["float32"]);
        let rs2 = make_eq("reshape", vec![0], vec![21], vec![vec![2, 3]], vec!["float32"], vec![vec![3, 2]], vec!["float32"]);
        let mut rrs1 = make_eq("reduce_sum", vec![20], vec![22], vec![vec![3, 2]], vec!["float32"], vec![vec![3]], vec!["float32"]);
        rrs1.reduce_axes = Some(vec![1]);
        let mut rrs2 = rrs1.clone();
        rrs2.in_ids = vec![21];
        rrs2.out_ids = vec![23];
        let (w_rs_nokey, _, _) = price_fused_equations(&[rs1, rs2, rrs1, rrs2], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(w_rs_nokey.kernels, 2.0);

        // 3. Reduction + dot_general + opaque entrywise (reduce_precision) + opaque multi-out with dead slot.
        let dot_prod = ProductParamInfo {
            lhs_contracted: vec![1],
            rhs_contracted: vec![0],
            lhs_batch: vec![],
            rhs_batch: vec![],
            lhs_dtype: "bfloat16".into(),
            rhs_dtype: "bfloat16".into(),
            made_dtype: "float32".into(),
            dot_arith: None,
            dot_tpu_preset: None,
            precision_names: vec![],
            asks_default: true,
        };
        let mut red = make_eq("reduce_sum", vec![0], vec![10], vec![vec![64, 128]], vec!["float32"], vec![vec![64]], vec!["float32"]);
        red.reduce_axes = Some(vec![1]);
        let mut dot = make_eq("dot_general", vec![1, 2], vec![11], vec![vec![16, 32], vec![32, 64]], vec!["bfloat16", "bfloat16"], vec![vec![16, 64]], vec!["float32"]);
        dot.product = Some(dot_prod.clone());
        let mut rp = make_eq("reduce_precision", vec![10], vec![12], vec![vec![64]], vec!["float32"], vec![vec![64]], vec!["float32"]);
        rp.is_language = false;
        rp.is_entrywise = true;
        rp.live_outs = Some(vec![true]);
        rp.reduce_precision_bits = Some((8, 7));
        let mut sl = make_eq("slice", vec![12], vec![13, 14], vec![vec![64]], vec!["float32"], vec![vec![32], vec![32]], vec!["float32", "float32"]);
        sl.is_language = false;
        sl.live_outs = Some(vec![true, false]);

        let (wm, sm, exm) =
            price_fused_equations(&[red, dot.clone(), rp, sl.clone()], &[], &priced, 1.0, FormsTable::None).unwrap();
        assert_eq!(wm.kernels, 2.0); // 1 reduce + 1 dot, already >= min_kernels=1
        assert_eq!(wm.flops, 2.0 * 16.0 * 32.0 * 64.0);
        assert_eq!(wm.operations, 64.0 * 128.0);
        assert_eq!(wm.integer_operations, 64.0 * 8.0); // reduce_precision(f32 -> e8m7)
        assert_eq!(wm.device_bytes, 384.0);
        assert_eq!(wm.shared_bytes, (16.0 * 32.0 + 32.0 * 64.0) * 2.0);
        assert_eq!(exm, 0.0);
        assert_eq!(sm, FusedSchedule { facts: &priced }.price(&wm));

        // 4. Strict validation: short live_outs, invalid dot axes, declared shape/dtype mismatch,
        //    and unsupported F32 TPU precision all fail loudly.
        let mut bad_mask = sl;
        bad_mask.live_outs = Some(vec![true]);
        assert!(price_fused_equations(&[bad_mask], &[], &priced, 1.0, FormsTable::None).is_err());

        let mut bad_dot = dot.clone();
        bad_dot.product = Some(ProductParamInfo { lhs_contracted: vec![9], ..dot_prod.clone() });
        assert!(price_fused_equations(&[bad_dot], &[], &priced, 1.0, FormsTable::None).is_err());

        let mut bad_dot_shape = dot.clone();
        bad_dot_shape.out_shapes = vec![vec![16, 32]];
        assert!(price_fused_equations(&[bad_dot_shape], &[], &priced, 1.0, FormsTable::None).is_err());

        let mut bad_dot_dt = dot.clone();
        bad_dot_dt.in_dtypes = vec!["float32".into(), "bfloat16".into()];
        assert!(price_fused_equations(&[bad_dot_dt.clone()], &[], &priced, 1.0, FormsTable::None).is_err());
        // A malformed duplicate dot after a valid dot must still fail validation, not hit CSE.
        bad_dot_dt.out_ids = vec![99];
        assert!(price_fused_equations(&[dot, bad_dot_dt], &[], &priced, 1.0, FormsTable::None).is_err());

        let tpu = rime_facts::catalog::target_by_generation("v5e").unwrap();
        let priced_tpu = PricedTarget::new(tpu).unwrap();
        let mut bad_tpu_dot = make_eq("dot_general", vec![1, 2], vec![11], vec![vec![16, 32], vec![32, 64]], vec!["float32", "float32"], vec![vec![16, 64]], vec!["float32"]);
        bad_tpu_dot.product = Some(ProductParamInfo {
            lhs_dtype: "float32".into(),
            rhs_dtype: "float32".into(),
            made_dtype: "float32".into(),
            precision_names: vec!["BOGUS_TPU_PREC".into()],
            ..dot_prod
        });
        assert!(price_fused_equations(&[bad_tpu_dot], &[], &priced_tpu, 1.0, FormsTable::None).is_err());

        // 5. Algebraic region facts: dtype_limits, reduction_fact, contraction_fact.
        assert_eq!(dtype_limits("float32"), Some((127, -126)));
        assert_eq!(dtype_limits("bfloat16"), Some((127, -126)));
        assert_eq!(dtype_limits("float16"), Some((15, -14)));
        assert_eq!(dtype_limits("float64"), Some((1023, -1022)));
        assert_eq!(dtype_limits("float8_e4m3fn"), Some((8, -6)));
        assert_eq!(dtype_limits("float4_e2m1fn"), Some((2, 0)));
        assert_eq!(dtype_limits("int32"), None);
        assert_eq!(dtype_limits("bool"), None);
        assert_eq!(dtype_limits("key<fry>"), None);

        assert_eq!(reduction_fact("reduce_sum", Some("bfloat16"), Some("bfloat16"), true, 128), (7, true));
        assert_eq!(reduction_fact("reduce_sum", Some("bfloat16"), Some("bfloat16"), true, 129), (8, false));
        assert_eq!(reduction_fact("reduce_sum", Some("float16"), Some("float16"), true, 1024), (10, true));
        assert_eq!(reduction_fact("reduce_sum", Some("float16"), Some("float16"), true, 1025), (11, false));
        assert_eq!(reduction_fact("reduce_sum", Some("float32"), Some("float32"), true, 8_388_608), (23, true));
        assert_eq!(reduction_fact("reduce_sum", Some("float32"), Some("float32"), true, 8_388_609), (24, false));
        assert_eq!(reduction_fact("reduce_max", Some("float32"), Some("float32"), true, 16), (4, false));
        assert_eq!(reduction_fact("reduce_sum", Some("float32"), Some("bfloat16"), true, 16), (4, false));
        assert_eq!(reduction_fact("reduce_sum", Some("float32"), Some("float32"), false, 16), (4, false));
        assert_eq!(reduction_fact("reduce_sum", Some("float32"), Some("float32"), true, 0), (0, true));
        assert_eq!(reduction_fact("reduce_sum", Some("float32"), Some("float32"), true, 1), (0, true));

        assert_eq!(contraction_fact(0), (0, false));
        assert_eq!(contraction_fact(1), (0, true));
        assert_eq!(contraction_fact(256), (8, true));
        assert_eq!(contraction_fact(257), (9, false));

        // 6. Choice-sum encoding matches ScalarWorkSum bit-for-bit on compulsory_l2_bytes
        //    (no double-subtraction rounding error on `(1.0, 0.1)` and preserves explicit `(64, 64)`).
        let check_equiv = |items: &[(f64, f64)]| {
            let mut exact = bounds::ScalarWorkSum::default();
            let mut acc = [0.0f64; WORK_CHOICE_SUM_WIDTH];
            for &(l2, comp) in items {
                let w = Work { l2_bytes: l2, compulsory_l2_bytes: comp, ..Work::default() };
                exact.add(&w, 0.0);
                let row = work_choice_sums(&w, 0.0);
                for (a, r) in acc.iter_mut().zip(row) {
                    *a += r;
                }
            }
            let (got, _) = work_from_choice_sums(&acc, 0.0);
            let (want, _) = exact.finish();
            assert_eq!(got.l2_bytes.to_bits(), want.l2_bytes.to_bits());
            assert_eq!(got.compulsory_l2_bytes.to_bits(), want.compulsory_l2_bytes.to_bits());
        };
        check_equiv(&[(64.0, 64.0)]);
        check_equiv(&[(64.0, 0.0)]);
        check_equiv(&[(1.0, 0.1)]);
        check_equiv(&[(64.0, 0.0), (100.0, 40.0)]);
    }
}
