//! Sharding analysis and lowered attribute scaling for `Op::Composite` bodies.
//!
//! A composite stays whole under partitioning along dimensions whose elements its portable body
//! computes independently (`Role::Each`), including through `Op::While`, `Op::Case`, and
//! flattening/unflattening `Op::Reshape` factorizations. Explicit Stage 4 head-count attributes
//! (`heads`, `gqa_ratio`, `num_heads`, `key_heads`) are validated against global shapes before
//! scaling to per-rank local shapes so invalid user contracts are never silently repaired.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rime_xla::schema::{
    COMPOSITE_ATTENTION, COMPOSITE_ATTENTION_DECODE_DIRECT, COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
    COMPOSITE_RECURRENCE_BWD, COMPOSITE_RECURRENCE_STEP_STAGED,
};

use super::rules::{Dims, Role, Rule, rule};
use crate::Error;
use crate::program::{Body, Composite, Op, Program, Setting, Shape, Value};
use crate::sharding::Grid;

/// One `(value, dim)` place inside a composite definition.
type Place = (Value, usize);

/// A dimension of a value for each factor of an inner operation's rule.
type Places = BTreeMap<usize, Place>;

/// How a Stage 4 composite's explicit head-count attributes map onto its operand shapes.
#[derive(Clone, Copy)]
enum HeadLayout {
    /// Rank-4 `[B, S, H, D]` where query heads sit on axis 2 of operand 0 (`Q`), and (when
    /// `check_gqa`) key heads sit on axis 2 of operand 1 (`K`).
    Bshd { check_gqa: bool },
    /// Flattened `[B * H, ...]` on axis 0 of operand 0, with explicit head-count attribute
    /// `attr_name` (`"heads"` or `"num_heads"`), and optional `gqa_ratio` (`Q[0] / K[0]`).
    Flattened { attr_name: &'static str, check_gqa: bool },
    /// `rime.recurrence_step_staged`: `key_heads` sits on rank-4 axis 2 when `conv_width == 0`,
    /// or pins the packed conv channels when `conv_width > 0`.
    RecurrenceStaged { conv_width: u64, has_bias: bool },
}

fn attr_u64(composite: &Composite, name: &str) -> u64 {
    composite
        .attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            (key, Setting::Integer(n)) if key == name && *n > 0 => Some(*n as u64),
            _ => None,
        })
        .unwrap_or(0)
}

fn attr_bool(composite: &Composite, name: &str) -> bool {
    composite
        .attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            (key, Setting::Bool(b)) if key == name => Some(*b),
            _ => None,
        })
        .unwrap_or(false)
}

fn head_layout(composite: &Composite) -> Option<HeadLayout> {
    match composite.name.as_str() {
        COMPOSITE_ATTENTION => {
            let is_bshd = composite
                .attrs
                .iter()
                .any(|(k, v)| k == "layout" && matches!(v, Setting::Text(s) if s == "bshd"));
            Some(if is_bshd {
                HeadLayout::Bshd { check_gqa: true }
            } else {
                HeadLayout::Flattened { attr_name: "heads", check_gqa: true }
            })
        }
        // Decode kernels always take rank-4 BSHD queries regardless of omitted `layout`.
        COMPOSITE_ATTENTION_DECODE_DIRECT | COMPOSITE_ATTENTION_DECODE_SPLIT_KV => {
            Some(HeadLayout::Bshd { check_gqa: false })
        }
        COMPOSITE_RECURRENCE_BWD => {
            Some(HeadLayout::Flattened { attr_name: "num_heads", check_gqa: false })
        }
        COMPOSITE_RECURRENCE_STEP_STAGED => Some(HeadLayout::RecurrenceStaged {
            conv_width: attr_u64(composite, "conv_width"),
            has_bias: attr_bool(composite, "has_bias"),
        }),
        _ => None,
    }
}

/// Validates explicit Stage 4 head-count and GQA attributes on every reachable `Op::Composite`
/// (including nested composites) against its original global operand shapes before partitioning
/// or `take_apart` runs, so invalid global pins can never accidentally match a sharded local shape.
pub(super) fn validate_composite_contracts(program: &Program) -> Result<(), Error> {
    let mut open = vec![program.main().body];
    let mut seen = HashSet::new();
    while let Some(body_id) = open.pop() {
        if !seen.insert(body_id) {
            continue;
        }
        for node in &program.bodies[body_id].nodes {
            if let Op::Composite(composite) = &node.op {
                validate_composite_head_contract(composite, &node.operands, &program.values)?;
                open.push(program.functions[composite.function].body);
            }
            open.extend(node.op.bodies());
        }
    }
    Ok(())
}

fn validate_composite_head_contract(
    composite: &Composite,
    operands: &[Value],
    values: &[Shape],
) -> Result<(), Error> {
    let Some(layout) = head_layout(composite) else {
        return Ok(());
    };
    let dims = |at: usize| operands.get(at).map(|&v| values[v].dims.as_slice());
    match layout {
        HeadLayout::Bshd { check_gqa } => {
            let h = attr_u64(composite, "heads");
            if h > 0
                && let Some(oq) = dims(0)
                && oq.len() == 4
                && h != oq[2]
            {
                return Err(Error::invalid(format!(
                    "{} heads={h} does not match global query heads {}",
                    composite.name, oq[2]
                )));
            }
            let g = attr_u64(composite, "gqa_ratio");
            if check_gqa
                && g > 0
                && let (Some(oq), Some(ok)) = (dims(0), dims(1))
                && oq.len() == 4
                && ok.len() == 4
                && ok[2].checked_mul(g) != Some(oq[2])
            {
                return Err(Error::invalid(format!(
                    "{} gqa_ratio={g} disagrees with global Q/KV heads ({}/{})",
                    composite.name, oq[2], ok[2]
                )));
            }
        }
        HeadLayout::Flattened { attr_name, check_gqa } => {
            let h = attr_u64(composite, attr_name);
            if h > 0
                && let Some(oq) = dims(0)
                && !oq.is_empty()
            {
                if !oq[0].is_multiple_of(h) {
                    return Err(Error::invalid(format!(
                        "{} {attr_name}={h} does not divide global leading dim {}",
                        composite.name, oq[0]
                    )));
                }
                if composite.name == COMPOSITE_RECURRENCE_BWD
                    && attr_bool(composite, "has_skip")
                    && let Some(&skip) = operands.last()
                    && values[skip].dims.len() == 1
                    && values[skip].dims[0] != h
                {
                    return Err(Error::invalid(format!(
                        "{} num_heads={h} does not match skip dim {}",
                        composite.name, values[skip].dims[0]
                    )));
                }
            }
            let g = attr_u64(composite, "gqa_ratio");
            if check_gqa
                && g > 0
                && let (Some(oq), Some(ok)) = (dims(0), dims(1))
                && !oq.is_empty()
                && !ok.is_empty()
                && ok[0].checked_mul(g) != Some(oq[0])
            {
                return Err(Error::invalid(format!(
                    "{} gqa_ratio={g} disagrees with global Q/KV batch-heads ({}/{})",
                    composite.name, oq[0], ok[0]
                )));
            }
        }
        HeadLayout::RecurrenceStaged { conv_width: 0, .. } => {
            let kh = attr_u64(composite, "key_heads");
            if kh > 0
                && let Some(oq) = dims(0)
                && oq.len() == 4
                && kh != oq[2]
            {
                return Err(Error::invalid(format!(
                    "{} key_heads={kh} does not match global key heads {}",
                    composite.name, oq[2]
                )));
            }
        }
        HeadLayout::RecurrenceStaged { .. } => {}
    }
    Ok(())
}

/// The dimensions of a composite's operands and results that its definition computes each element
/// along by itself. Any other of them would take it apart.
pub(super) fn composite(out_rule: &mut Rule, program: &Program, composite: &Composite) {
    let body_id = program.functions[composite.function].body;
    let body = &program.bodies[body_id];
    let mut analysis = CompositeAnalysis {
        program,
        groups: Groups::default(),
        values: body.args.clone(),
        splits: Vec::new(),
        nested: Vec::new(),
    };
    analysis.visit_body(body_id);
    let derived_bh = analysis.resolve(composite, body);

    let mut factor_ids: BTreeMap<Place, Vec<usize>> = BTreeMap::new();
    let mut inside: HashMap<Value, Dims> = HashMap::new();
    let canonical_splits = analysis.canonical_splits();
    for &value in &analysis.values {
        let dims = &program.values[value].dims;
        let dim_factors = (0..dims.len())
            .map(|dim| {
                analysis
                    .expand((value, dim), &canonical_splits)
                    .into_iter()
                    .flat_map(|atom| {
                        factor_ids
                            .entry(atom)
                            .or_insert_with(|| match derived_bh {
                                Some((root, batch, heads)) if atom == root => vec![
                                    out_rule.factor(batch, Role::Each),
                                    out_rule.factor(heads, Role::Each),
                                ],
                                _ => {
                                    let size = program.values[atom.0].dims[atom.1];
                                    vec![out_rule.factor(size, Role::Each)]
                                }
                            })
                            .clone()
                    })
                    .collect()
            })
            .collect();
        inside.insert(value, dim_factors);
    }
    for (theirs, places) in analysis.nested {
        for (value, dims) in theirs {
            // A factor that is only in there (or was barred on the outside) is not divided.
            let here = |factor: &usize| {
                places.get(factor).and_then(|&(v, d)| inside.get(&v).map(|ds| ds[d].clone())).unwrap_or_default()
            };
            let dims = dims.iter().map(|factors| factors.iter().flat_map(here).collect()).collect();
            inside.insert(value, dims);
        }
    }
    out_rule.operands = body.args.iter().map(|value| inside[value].clone()).collect();
    out_rule.results = body.results.iter().map(|value| inside[value].clone()).collect();
    out_rule.inside = inside;
}

/// Scales explicit Stage 4 head-count attributes (`heads`, `gqa_ratio`, `num_heads`, `key_heads`)
/// to per-rank local dimensions ONLY when the original attribute matched the global operand shapes
/// AND partitioning actually changed the relevant head dimension(s).
#[allow(clippy::too_many_arguments)]
pub(super) fn scaled_composite_attrs(
    composite: &Composite,
    orig_body: &Body,
    orig_operands: &[Value],
    new_operands: &[Value],
    orig_values: &[Shape],
    new_values: &[Shape],
    inside: &HashMap<Value, Dims>,
    along: &[Vec<usize>],
    sizes: &[u64],
    grid: &Grid,
) -> Vec<(String, Setting)> {
    let mut attrs = composite.attrs.clone();
    let Some(layout) = head_layout(composite) else {
        return attrs;
    };
    let head_divisor = |pinned: u64| -> u64 {
        let Some(&orig_arg0) = orig_body.args.first() else {
            return 1;
        };
        let Some(&whole_bh) = orig_values[orig_arg0].dims.first() else {
            return 1;
        };
        let Some(factors) = inside.get(&orig_arg0).and_then(|d| d.first()) else {
            return 1;
        };
        let prod: u64 = factors.iter().filter_map(|&f| sizes.get(f).copied()).product();
        if prod != whole_bh {
            return 1;
        }
        let (mut acc_size, mut acc_div) = (1u64, 1u64);
        for &f in factors.iter().rev() {
            let Some(&sz) = sizes.get(f) else {
                return 1;
            };
            acc_size = acc_size.saturating_mul(sz);
            acc_div = acc_div.saturating_mul(grid.count(&along[f]));
            if acc_size == pinned {
                return acc_div;
            }
            if acc_size > pinned {
                return 1;
            }
        }
        1
    };
    let orig_dims = |at: usize| orig_operands.get(at).map(|&v| orig_values[v].dims.as_slice());
    let new_dims = |at: usize| new_operands.get(at).map(|&v| new_values[v].dims.as_slice());

    match layout {
        HeadLayout::Bshd { check_gqa } => {
            for (key, value) in &mut attrs {
                if key == "heads"
                    && let Setting::Integer(h) = value
                    && *h > 0
                    && let (Some(oq), Some(nq)) = (orig_dims(0), new_dims(0))
                    && oq.len() == 4
                    && nq.len() == 4
                    && *h as u64 == oq[2]
                    && nq[2] != oq[2]
                {
                    *h = nq[2] as i64;
                } else if check_gqa
                    && key == "gqa_ratio"
                    && let Setting::Integer(g) = value
                    && *g > 0
                    && let (Some(oq), Some(ok), Some(nq), Some(nk)) =
                        (orig_dims(0), orig_dims(1), new_dims(0), new_dims(1))
                    && oq.len() == 4
                    && ok.len() == 4
                    && nq.len() == 4
                    && nk.len() == 4
                    && ok[2].checked_mul(*g as u64) == Some(oq[2])
                    && (nq[2], nk[2]) != (oq[2], ok[2])
                    && nk[2] > 0
                    && nq[2].is_multiple_of(nk[2])
                {
                    *g = (nq[2] / nk[2]) as i64;
                }
            }
        }
        HeadLayout::Flattened { attr_name, check_gqa } => {
            let skip_ok = |h: u64| {
                if composite.name != COMPOSITE_RECURRENCE_BWD || !attr_bool(composite, "has_skip") {
                    return true;
                }
                orig_operands.last().is_some_and(|&v| orig_values[v].dims == [h])
            };
            for (key, value) in &mut attrs {
                if key == attr_name
                    && let Setting::Integer(h) = value
                    && *h > 0
                    && let Some(oq) = orig_dims(0)
                    && !oq.is_empty()
                    && oq[0].is_multiple_of(*h as u64)
                    && skip_ok(*h as u64)
                {
                    let div = head_divisor(*h as u64);
                    if div > 1 && (*h as u64).is_multiple_of(div) {
                        *h = (*h as u64 / div) as i64;
                    }
                } else if check_gqa
                    && key == "gqa_ratio"
                    && let Setting::Integer(g) = value
                    && *g > 0
                    && let (Some(oq), Some(ok), Some(nq), Some(nk)) =
                        (orig_dims(0), orig_dims(1), new_dims(0), new_dims(1))
                    && !oq.is_empty()
                    && !ok.is_empty()
                    && !nq.is_empty()
                    && !nk.is_empty()
                    && ok[0].checked_mul(*g as u64) == Some(oq[0])
                    && (nq[0], nk[0]) != (oq[0], ok[0])
                    && nk[0] > 0
                    && nq[0].is_multiple_of(nk[0])
                {
                    *g = (nq[0] / nk[0]) as i64;
                }
            }
        }
        HeadLayout::RecurrenceStaged { conv_width: 0, .. } => {
            if let (Some(oq), Some(nq)) = (orig_dims(0), new_dims(0))
                && oq.len() == 4
                && nq.len() == 4
                && nq[2] != oq[2]
            {
                for (key, value) in &mut attrs {
                    if key == "key_heads"
                        && let Setting::Integer(h) = value
                        && *h > 0
                        && *h as u64 == oq[2]
                    {
                        *h = nq[2] as i64;
                    }
                }
            }
        }
        HeadLayout::RecurrenceStaged { .. } => {}
    }
    attrs
}

struct CompositeAnalysis<'p> {
    program: &'p Program,
    groups: Groups,
    values: Vec<Value>,
    /// Exact flattening/splitting constraints where `whole` has exact product of `parts`
    /// (`parts.len() >= 2`, every part has `size > 1`, so `size(part) < size(whole)` strictly).
    splits: Vec<(Place, Vec<Place>)>,
    /// Nested composites' `Rule::inside` maps and where each of their factors lives here.
    nested: Vec<(HashMap<Value, Dims>, Places)>,
}

impl CompositeAnalysis<'_> {
    fn dim_size(&self, place: Place) -> u64 {
        self.program.values[place.0].dims[place.1]
    }

    fn bar_value(&mut self, value: Value) {
        for dim in 0..self.program.values[value].dims.len() {
            if self.program.values[value].dims[dim] > 1 {
                self.groups.bar((value, dim));
            }
        }
    }

    fn join_values(&mut self, a: Value, b: Value) {
        let rank = self.program.values[a].dims.len().min(self.program.values[b].dims.len());
        for dim in 0..rank {
            if self.program.values[a].dims[dim] > 1
                && self.program.values[b].dims[dim] == self.program.values[a].dims[dim]
            {
                self.groups.join((a, dim), (b, dim));
            }
        }
    }

    /// Bars every value touched by a `While` condition body so every rank evaluates the identical
    /// loop predicate, while leaving untouched state args free to shard through the loop body.
    fn bar_condition_body(&mut self, body_id: usize) {
        let body = &self.program.bodies[body_id];
        for node in &body.nodes {
            self.values.extend(&node.results);
            for &v in node.operands.iter().chain(&node.captures).chain(&node.results) {
                self.bar_value(v);
            }
            for inner in node.op.bodies() {
                self.values.extend(&self.program.bodies[inner].args);
                self.bar_condition_body(inner);
            }
        }
        for &v in &body.results {
            self.bar_value(v);
        }
    }

    fn visit_body(&mut self, body_id: usize) {
        let body = &self.program.bodies[body_id];
        for node in &body.nodes {
            self.values.extend(&node.results);
            match &node.op {
                Op::While { condition, body: turn } => {
                    let (cond, turn_body) = (&self.program.bodies[*condition], &self.program.bodies[*turn]);
                    self.values.extend(&cond.args);
                    self.values.extend(&turn_body.args);
                    for ((((op, &carg), &barg), &bres), &res) in node
                        .operands
                        .iter()
                        .zip(&cond.args)
                        .zip(&turn_body.args)
                        .zip(&turn_body.results)
                        .zip(&node.results)
                    {
                        self.join_values(*op, carg);
                        self.join_values(*op, barg);
                        self.join_values(*op, bres);
                        self.join_values(*op, res);
                    }
                    self.bar_condition_body(*condition);
                    self.visit_body(*turn);
                    continue;
                }
                Op::Case { bodies } => {
                    if let Some(&index) = node.operands.first() {
                        self.bar_value(index);
                    }
                    for &arm_id in bodies {
                        let arm = &self.program.bodies[arm_id];
                        self.values.extend(&arm.args);
                        for (&arm_res, &res) in arm.results.iter().zip(&node.results) {
                            self.join_values(arm_res, res);
                        }
                        self.visit_body(arm_id);
                    }
                    continue;
                }
                _ => {}
            }
            let own = rule(self.program, node);
            let known = node.op.bodies().is_empty() || matches!(node.op, Op::Reduce { .. } | Op::Sort { .. });
            for &value in &node.captures {
                self.bar_value(value);
            }
            if !known {
                for &value in node.operands.iter().chain(&node.results) {
                    self.bar_value(value);
                }
                continue;
            }
            let mut single_place = Places::new();
            let mut bad_factors = HashSet::new();
            // Pass 1: link all single-factor full-dimension places of `node`.
            for (value, dims) in node.operands.iter().chain(&node.results).zip(own.tensors()) {
                for (dim, factors) in dims.iter().enumerate() {
                    let place = (*value, dim);
                    let size = self.dim_size(place);
                    if size <= 1 {
                        continue;
                    }
                    if let [factor] = factors[..]
                        && own.factors[factor].size == size
                    {
                        let first = *single_place.entry(factor).or_insert(place);
                        self.groups.join(first, place);
                        // Where it is counted, a device would have to know its part.
                        let counted = matches!(node.op, Op::Iota { dim: along } if along == dim);
                        if own.factors[factor].role != Role::Each || counted {
                            bad_factors.insert(factor);
                            self.groups.bar(place);
                        }
                    }
                }
            }
            // Pass 2: record clean multi-factor splits (`Reshape` / nested composite), or bar BOTH
            // sides whenever any factor is non-`Each`, synthetic (cross-factoring reshape), or missing.
            for (value, dims) in node.operands.iter().chain(&node.results).zip(own.tensors()) {
                for (dim, factors) in dims.iter().enumerate() {
                    let place = (*value, dim);
                    let size = self.dim_size(place);
                    if size <= 1 {
                        continue;
                    }
                    if let [factor] = factors[..]
                        && own.factors[factor].size == size
                    {
                        continue;
                    }
                    if factors.is_empty() {
                        self.groups.bar(place);
                        continue;
                    }
                    let product: u64 = factors.iter().map(|&f| own.factors[f].size).product();
                    let splittable = product == size
                        && factors.iter().all(|&f| {
                            own.factors[f].role == Role::Each
                                && !bad_factors.contains(&f)
                                && single_place.contains_key(&f)
                        });
                    if splittable {
                        let parts = factors.iter().map(|&f| single_place[&f]).collect();
                        self.splits.push((place, parts));
                    } else {
                        self.groups.bar(place);
                        for &f in factors {
                            bad_factors.insert(f);
                            if let Some(&p) = single_place.get(&f) {
                                self.groups.bar(p);
                            }
                        }
                    }
                }
            }
            if !own.inside.is_empty() {
                self.nested.push((own.inside, single_place));
            }
        }
    }

    fn canonical_splits(&self) -> BTreeMap<Place, Vec<Place>> {
        let mut by_whole: BTreeMap<Place, Vec<Place>> = BTreeMap::new();
        for (whole, parts) in &self.splits {
            let w = self.groups.first(*whole);
            if self.groups.is_barred(w) {
                continue;
            }
            by_whole.entry(w).or_insert_with(|| parts.iter().map(|&p| self.groups.first(p)).collect());
        }
        by_whole
    }

    /// Expands `place` to its unbarred leading sequence of atomic group roots.
    /// Terminates without cycle tracking because every split strictly decreases `dim_size`
    /// and `Groups::join` only joins places of equal `dim_size`.
    fn expand(&self, place: Place, splits: &BTreeMap<Place, Vec<Place>>) -> Vec<Place> {
        let mut out = Vec::new();
        self.expand_into(place, splits, &mut out);
        out
    }

    fn expand_into(&self, place: Place, splits: &BTreeMap<Place, Vec<Place>>, out: &mut Vec<Place>) {
        if self.dim_size(place) <= 1 {
            return;
        }
        let root = self.groups.first(place);
        if self.groups.is_barred(root) {
            return;
        }
        if let Some(parts) = splits.get(&root) {
            for &part in parts {
                let pr = self.groups.first(part);
                if self.groups.is_barred(pr) {
                    break;
                }
                let before = out.len();
                self.expand_into(pr, splits, out);
                let prod: u64 = out[before..].iter().map(|&a| self.dim_size(a)).product();
                if prod < self.dim_size(pr) {
                    break;
                }
            }
        } else {
            out.push(root);
        }
    }

    /// Resolves split factorizations, barring propagation, duplicate factors per tensor, and
    /// explicit head-count attribute constraints to a fixed point.
    /// Returns an optional `(root, batch, heads)` derived factorization for an unsplit flattened
    /// `[B * H, ...]` head dimension when the composite body did not separate `B` and `H`.
    fn resolve(&mut self, composite: &Composite, body: &Body) -> Option<(Place, u64, u64)> {
        let layout = head_layout(composite);
        if let Some(HeadLayout::RecurrenceStaged { conv_width, has_bias }) = layout {
            let key_heads = attr_u64(composite, "key_heads");
            let state_idx = 3 + usize::from(has_bias);
            if conv_width > 0
                && key_heads > 0
                && let Some(&st) = body.args.get(state_idx)
                && self.program.values[st].dims.len() == 4
                && self.program.values[st].dims[1] > 1
            {
                self.groups.bar((st, 1));
            }
        }
        let pinned_bh = match layout {
            Some(HeadLayout::Flattened { attr_name, .. }) => {
                let h = attr_u64(composite, attr_name);
                (h > 0).then(|| body.args.first().map(|&arg0| (arg0, h))).flatten()
            }
            _ => None,
        };
        loop {
            let mut changed = false;
            let mut derived_bh: Option<(Place, u64, u64)> = None;
            // 1. Merge compatible splits on the same `whole` root, or bar conflicting ones.
            let mut by_whole: BTreeMap<Place, Vec<usize>> = BTreeMap::new();
            for (idx, (whole, _)) in self.splits.iter().enumerate() {
                by_whole.entry(self.groups.first(*whole)).or_default().push(idx);
            }
            for (&w, idxs) in &by_whole {
                let first_parts = self.splits[idxs[0]].1.clone();
                for &idx in &idxs[1..] {
                    let other_parts = self.splits[idx].1.clone();
                    let compatible = first_parts.len() == other_parts.len()
                        && first_parts
                            .iter()
                            .zip(&other_parts)
                            .all(|(&a, &b)| self.dim_size(a) == self.dim_size(b));
                    if compatible {
                        for (&a, &b) in first_parts.iter().zip(&other_parts) {
                            if self.groups.first(a) != self.groups.first(b) {
                                self.groups.join(a, b);
                                changed = true;
                            }
                        }
                    } else {
                        changed |= self.groups.bar_new(w);
                        for &p in first_parts.iter().chain(&other_parts) {
                            changed |= self.groups.bar_new(p);
                        }
                    }
                }
            }
            // 2. Barred `whole` bars every one of its `parts`.
            let splits_snapshot = self.splits.clone();
            for (whole, parts) in &splits_snapshot {
                if self.groups.is_barred(*whole) {
                    for &p in parts {
                        changed |= self.groups.bar_new(p);
                    }
                }
            }
            // 3. Mark any root that cannot be split to its full size (`partial`) and bar all
            //    subsequent parts after a barred/partial part so every surviving prefix is contiguous.
            let active = self.canonical_splits();
            let mut partial: BTreeSet<Place> = self.groups.barred.clone();
            loop {
                let before = partial.len();
                for (&w, parts) in &active {
                    if parts.iter().any(|&p| partial.contains(&self.groups.first(p))) {
                        partial.insert(w);
                    }
                }
                if partial.len() == before {
                    break;
                }
            }
            for (whole, parts) in &splits_snapshot {
                if self.groups.is_barred(parts[0]) {
                    changed |= self.groups.bar_new(*whole);
                }
                for (i, &p) in parts.iter().enumerate() {
                    let pr = self.groups.first(p);
                    if self.groups.is_barred(pr) || partial.contains(&pr) {
                        for &later in &parts[i + 1..] {
                            changed |= self.groups.bar_new(later);
                        }
                    }
                }
            }
            // 4. One atomic factor cannot appear twice on the same tensor.
            let active = self.canonical_splits();
            for &value in &self.values {
                let rank = self.program.values[value].dims.len();
                let mut seen = BTreeSet::new();
                for dim in 0..rank {
                    for atom in self.expand((value, dim), &active) {
                        if !seen.insert(atom) {
                            changed |= self.groups.bar_new(atom);
                        }
                    }
                }
            }
            // 5. Explicit flattened head-count attributes (`bhsd` `rime.attention` `heads`,
            //    `rime.recurrence_bwd` `num_heads`) require `[BH]` to stay compatible with `h`:
            //    - trailing factor suffix multiplies to `h` (from explicit `[B, H]` reshape),
            //    - batch-only surviving prefix dividing `BH / h` (`H` barred, `h` unchanged), or
            //    - unsplit `[BH]` with `BH > h && BH % h == 0` -> derive `[BH / h, h]` factors so
            //      DP shards `B` without `take_apart` and `head_divisor` tracks `H` exactly.
            if let Some((arg0, h)) = pinned_bh {
                let q0 = (arg0, 0);
                let atoms = self.expand(q0, &active);
                if !atoms.is_empty() {
                    let bh = self.dim_size(q0);
                    let prod: u64 = atoms.iter().map(|&a| self.dim_size(a)).product();
                    let trailing_matches_h = prod == bh && {
                        let mut acc = 1u64;
                        atoms.iter().rev().any(|&a| {
                            acc = acc.saturating_mul(self.dim_size(a));
                            acc == h
                        })
                    };
                    let batch_only = bh.is_multiple_of(h) && (bh / h).is_multiple_of(prod);
                    if trailing_matches_h || batch_only {
                        // Valid as factored.
                    } else if atoms.len() == 1 && prod == bh && bh > h && bh.is_multiple_of(h) {
                        derived_bh = Some((atoms[0], bh / h, h));
                    } else {
                        changed |= self.groups.bar_new(q0);
                    }
                }
            }
            if !changed {
                return derived_bh;
            }
        }
    }
}

/// Dimensions of values that go together, by the first of them.
#[derive(Default)]
struct Groups {
    before: BTreeMap<Place, Place>,
    /// The first of those that cannot be split.
    barred: BTreeSet<Place>,
}

impl Groups {
    fn first(&self, mut place: Place) -> Place {
        while let Some(before) = self.before.get(&place) {
            place = *before;
        }
        place
    }

    fn is_barred(&self, place: Place) -> bool {
        self.barred.contains(&self.first(place))
    }

    fn join(&mut self, a: Place, b: Place) {
        let (a, b) = (self.first(a), self.first(b));
        if a != b {
            self.before.insert(b, a);
            if self.barred.remove(&b) {
                self.barred.insert(a);
            }
        }
    }

    fn bar(&mut self, place: Place) {
        let first = self.first(place);
        self.barred.insert(first);
    }

    fn bar_new(&mut self, place: Place) -> bool {
        let first = self.first(place);
        self.barred.insert(first)
    }
}
