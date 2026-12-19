//! Native Rust `Reduction.lag` legality proof and axis-movement analyzer (`derive.py` cutover).
//!
//! Owns 100% of:
//! - Axis movement computation across broadcasts, transposes, squeezes, unit-axis reshapes,
//!   reductions, and tensor contractions (`axis_moves`),
//! - Walked maximum lagging cancellation proofs (`lag_cancels`), including empty-row guard
//!   recognition (`where(total == 0, 1, total)`), narrowing cast range proofs (`holds`, `weighed`),
//!   and per-axis exponential factor multiset equivalence (`scale`, `side`).
//!
//! Pure safe sequential Rust (`#![forbid(unsafe_code)]`, panic-free on untrusted PyO3 inputs).

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::proofs::DtypeInfo;

/// Validation error for malformed `LagGraph` or layout-move inputs from PyO3.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LagError {
    #[error("lag graph node index {index} out of bounds (len={len})")]
    NodeOutOfBounds { index: usize, len: usize },
    #[error("lag graph contains a cycle involving node {0}")]
    CycleDetected(usize),
    #[error("invalid lag parameter {0}")]
    InvalidLag(String),
    #[error("invalid axis move parameters: {0}")]
    InvalidAxisMove(String),
}

/// Validates that every axis in `axes` is strictly `< rank` and appears at most once.
fn validate_unique_axes(axes: &[usize], rank: usize, label: &str) -> Result<(), LagError> {
    let mut seen = vec![false; rank];
    for &ax in axes {
        if ax >= rank {
            return Err(LagError::InvalidAxisMove(format!(
                "{label} axis {ax} out of bounds for rank {rank}"
            )));
        }
        if seen[ax] {
            return Err(LagError::InvalidAxisMove(format!(
                "{label} contains duplicate axis {ax}"
            )));
        }
        seen[ax] = true;
    }
    Ok(())
}

/// Validates that `axes` contains no duplicate entries (when target rank is implicit).
fn validate_distinct_axes(axes: &[usize], label: &str) -> Result<(), LagError> {
    let mut seen = BTreeSet::new();
    for &ax in axes {
        if !seen.insert(ax) {
            return Err(LagError::InvalidAxisMove(format!(
                "{label} contains duplicate axis {ax}"
            )));
        }
    }
    Ok(())
}

/// Computes where each axis of each operand lies in the output (`derive._axis_moves` + `_moved`).
///
/// Returns `Ok(None)` for entrywise/unsupported ops or missing layout metadata, or
/// `Ok(Some(per_operand_moves))` where `moves[side][axis] = Some(out_axis) | None`.
#[allow(clippy::too_many_arguments)]
pub fn axis_moves(
    prim_name: &str,
    kind: Option<&str>,
    broadcast_dimensions: Option<&[usize]>,
    permutation: Option<&[usize]>,
    squeeze_dimensions: Option<&[usize]>,
    reshape_new_sizes: Option<&[usize]>,
    reshape_dimensions: Option<&[usize]>,
    reduce_axes: Option<&[usize]>,
    dot_lhs_contracted: Option<&[usize]>,
    dot_rhs_contracted: Option<&[usize]>,
    dot_lhs_batch: Option<&[usize]>,
    dot_rhs_batch: Option<&[usize]>,
    layout: Option<&[usize]>,
) -> Result<Option<Vec<Vec<Option<usize>>>>, LagError> {
    if prim_name == "broadcast_in_dim" {
        let dims = broadcast_dimensions
            .ok_or_else(|| LagError::InvalidAxisMove("broadcast_in_dim missing dimensions".into()))?;
        validate_distinct_axes(dims, "broadcast_in_dim")?;
        return Ok(Some(vec![dims.iter().copied().map(Some).collect()]));
    }
    if prim_name == "transpose" {
        let perm = permutation
            .ok_or_else(|| LagError::InvalidAxisMove("transpose missing permutation".into()))?;
        validate_unique_axes(perm, perm.len(), "transpose")?;
        let mut moves = Vec::with_capacity(perm.len());
        for axis in 0..perm.len() {
            let pos = perm.iter().position(|&p| p == axis).ok_or_else(|| {
                LagError::InvalidAxisMove(format!("transpose permutation missing axis {axis}"))
            })?;
            moves.push(Some(pos));
        }
        return Ok(Some(vec![moves]));
    }
    let Some(lay) = layout else {
        return Ok(None);
    };
    if prim_name == "squeeze" {
        let dropped = squeeze_dimensions
            .ok_or_else(|| LagError::InvalidAxisMove("squeeze missing dimensions".into()))?;
        validate_unique_axes(dropped, lay.len(), "squeeze")?;
        let mut moves = vec![None; lay.len()];
        let mut out_ax = 0usize;
        for (ax, slot) in moves.iter_mut().enumerate() {
            if !dropped.contains(&ax) {
                *slot = Some(out_ax);
                out_ax += 1;
            }
        }
        return Ok(Some(vec![moves]));
    }
    if prim_name == "reshape" {
        let after = reshape_new_sizes
            .ok_or_else(|| LagError::InvalidAxisMove("reshape missing new_sizes".into()))?;
        let default_order: Vec<usize> = (0..lay.len()).collect();
        let order = reshape_dimensions.unwrap_or(&default_order);
        if order.len() != lay.len() {
            return Err(LagError::InvalidAxisMove(format!(
                "reshape dimensions length {} != rank {}",
                order.len(),
                lay.len()
            )));
        }
        validate_unique_axes(order, lay.len(), "reshape")?;
        let source: Vec<usize> = order.iter().copied().filter(|&ax| lay[ax] != 1).collect();
        let target: Vec<usize> = after
            .iter()
            .enumerate()
            .filter_map(|(ax, &sz)| if sz != 1 { Some(ax) } else { None })
            .collect();
        let mut moves = vec![None; lay.len()];
        if source.len() == target.len()
            && source
                .iter()
                .zip(target.iter())
                .all(|(&s, &t)| lay[s] == after[t])
        {
            for (s, t) in source.into_iter().zip(target) {
                moves[s] = Some(t);
            }
        }
        return Ok(Some(vec![moves]));
    }
    if kind == Some("reduction") {
        let Some(&rank) = lay.first() else {
            return Ok(None);
        };
        let reduced = reduce_axes
            .ok_or_else(|| LagError::InvalidAxisMove("reduction missing axes".into()))?;
        validate_unique_axes(reduced, rank, "reduction")?;
        let mut moves = Vec::with_capacity(rank);
        for ax in 0..rank {
            if reduced.contains(&ax) {
                moves.push(None);
            } else {
                let shifted = ax - reduced.iter().filter(|&&o| o < ax).count();
                moves.push(Some(shifted));
            }
        }
        return Ok(Some(vec![moves]));
    }
    if kind == Some("product") {
        if lay.len() != 2 {
            return Err(LagError::InvalidAxisMove(format!(
                "product layout expects 2 operand ranks, got {}",
                lay.len()
            )));
        }
        let (Some(lc), Some(rc), Some(lb), Some(rb)) = (
            dot_lhs_contracted,
            dot_rhs_contracted,
            dot_lhs_batch,
            dot_rhs_batch,
        ) else {
            return Err(LagError::InvalidAxisMove(
                "product missing dimension_numbers".into(),
            ));
        };
        if lc.len() != rc.len() || lb.len() != rb.len() {
            return Err(LagError::InvalidAxisMove(
                "product contracted/batch axis counts mismatch between lhs and rhs".into(),
            ));
        }
        let contracted = [lc, rc];
        let batch = [lb, rb];
        for side in 0..2 {
            validate_unique_axes(contracted[side], lay[side], "product contracted")?;
            validate_unique_axes(batch[side], lay[side], "product batch")?;
            for &ax in contracted[side] {
                if batch[side].contains(&ax) {
                    return Err(LagError::InvalidAxisMove(format!(
                        "product axis {ax} appears in both contracted and batch dimensions"
                    )));
                }
            }
        }
        let mut free: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for side in 0..2 {
            for ax in 0..lay[side] {
                if !contracted[side].contains(&ax) && !batch[side].contains(&ax) {
                    free[side].push(ax);
                }
            }
        }
        let mut out = Vec::with_capacity(2);
        for side in 0..2 {
            let rank = lay[side];
            let free_offset = batch[side].len() + if side == 1 { free[0].len() } else { 0 };
            let mut side_moves = Vec::with_capacity(rank);
            for ax in 0..rank {
                if let Some(bpos) = batch[side].iter().position(|&b| b == ax) {
                    side_moves.push(Some(bpos));
                } else if contracted[side].contains(&ax) {
                    side_moves.push(None);
                } else {
                    let fpos = free[side].iter().position(|&f| f == ax).ok_or_else(|| {
                        LagError::InvalidAxisMove("internal free-axis lookup failure".into())
                    })?;
                    side_moves.push(Some(free_offset + fpos));
                }
            }
            out.push(side_moves);
        }
        return Ok(Some(out));
    }
    Ok(None)
}

/// One typed node in the lowered region DAG inspected by `lag_cancels`.
#[derive(Debug, Clone)]
pub struct LagNode {
    pub op: String,
    pub children: Vec<usize>,
    pub text_arg: Option<String>,
    pub int_arg: Option<i64>,
    pub int_vec_arg: Vec<usize>,
    pub shape: Vec<usize>,
    pub dtype: Option<String>,
}

/// Pre-extracted literal properties (`derive._Anchored.zero` and `positive`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LagLiteralInfo {
    /// True iff every entry of the literal is identically 0 (`not np.any(arr)`).
    pub all_zero: bool,
    /// Largest value if non-empty, all entries `> 0`, and all finite; else `None`.
    pub positive_max: Option<f64>,
}

/// Complete lowered region inputs for native Rust `Reduction.lag` cancellation verification.
#[derive(Debug, Clone)]
pub struct LagGraph {
    pub nodes: Vec<LagNode>,
    pub literals: Vec<LagLiteralInfo>,
    /// Precomputed axis moves per `region.params` index (`axis_moves`).
    pub param_moves: Vec<Option<Vec<Vec<Option<usize>>>>>,
    pub outputs: Vec<usize>,
    pub maxima: Vec<usize>,
    pub sums: Vec<usize>,
    pub lag: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PeelStep {
    Convert(i64),
    Shaped(String, i64),
}

/// Multiset of `(exp_node_id, placed_axes)` factors carried by a term (`collections.Counter`).
type ScaleMap = BTreeMap<(usize, Vec<Option<usize>>), usize>;

/// Checked multiset addition on factor multiplicities: fails closed (`None`) on `usize` overflow
/// so 64 shared squarings (`2^64`) can NEVER wrap around and alias multiplicity `0` or `1`.
fn scale_add(a: &ScaleMap, b: &ScaleMap) -> Option<ScaleMap> {
    let mut out = a.clone();
    for (k, &cnt) in b {
        if cnt > 0 {
            let slot = out.entry(k.clone()).or_insert(0);
            *slot = slot.checked_add(cnt)?;
        }
    }
    Some(out)
}

/// Composes `step_moves` (mapping operand axes -> outer axes) through `axes` (mapping outer axes
/// -> target axes), failing closed (`None`) whenever any destination axis index is out of range.
fn compose_axes(step_moves: &[Option<usize>], axes: &[Option<usize>]) -> Option<Vec<Option<usize>>> {
    let mut next_axes = Vec::with_capacity(step_moves.len());
    for &m in step_moves {
        let mapped = match m {
            None => None,
            Some(ax) => *axes.get(ax)?,
        };
        next_axes.push(mapped);
    }
    Some(next_axes)
}

fn placed(found: Option<ScaleMap>, axes: &[Option<usize>]) -> Option<ScaleMap> {
    let map = found?;
    let mut out = ScaleMap::new();
    for ((named, held), count) in map {
        if count == 0 {
            continue;
        }
        let next_axes = compose_axes(&held, axes)?;
        let slot = out.entry((named, next_axes)).or_insert(0);
        *slot = slot.checked_add(count)?;
    }
    Some(out)
}

struct Anchored<'a> {
    graph: &'a LagGraph,
    maxima: BTreeSet<usize>,
    sums: BTreeSet<usize>,
    /// Bottom-up iterative postorder reachability of `maxima` (zero recursion).
    reads_map: Vec<bool>,
    /// Bottom-up iterative postorder `laid_off` base node (zero recursion).
    laid_off_map: Vec<usize>,
    /// Bottom-up iterative postorder narrowing-cast eligibility (`holds`, zero recursion).
    holds_map: Vec<bool>,
    scales_cache: Vec<Option<Option<ScaleMap>>>,
}

impl<'a> Anchored<'a> {
    fn param_moves_of(graph: &LagGraph, param_idx: i64) -> Option<&[Vec<Option<usize>>]> {
        let idx = usize::try_from(param_idx).ok()?;
        graph.param_moves.get(idx)?.as_deref()
    }

    fn positive_literal_of(graph: &LagGraph, laid_off_map: &[usize], id: usize) -> Option<f64> {
        let base = laid_off_map[id];
        let node = &graph.nodes[base];
        if node.op != "TermLiteral" {
            return None;
        }
        node.int_arg
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|idx| graph.literals.get(idx))
            .and_then(|lit| lit.positive_max)
    }

    fn moved_with_holds(
        graph: &LagGraph,
        holds_map: &[bool],
        id: usize,
    ) -> Option<(usize, Option<Vec<Option<usize>>>)> {
        let node = &graph.nodes[id];
        if node.op == "TermConvert" {
            let &operand = node.children.first()?;
            let axes: Vec<Option<usize>> = (0..node.shape.len()).map(Some).collect();
            return Some((
                operand,
                if holds_map[id] { Some(axes) } else { None },
            ));
        }
        if node.op == "TermShaped" {
            let &operand = node.children.first()?;
            let p_idx = node.int_arg?;
            let before = &graph.nodes[operand].shape;
            let Some(moves_list) = Self::param_moves_of(graph, p_idx) else {
                return Some((operand, None));
            };
            let Some(moves) = moves_list.first() else {
                return Some((operand, None));
            };
            let out_rank = node.shape.len();
            if moves.len() != before.len()
                || moves
                    .iter()
                    .zip(before.iter())
                    .any(|(&to, &sz)| match to {
                        None => sz != 1,
                        Some(dst) => dst >= out_rank,
                    })
            {
                return Some((operand, None));
            }
            return Some((operand, Some(moves.clone())));
        }
        None
    }

    fn compute_holds_from_maps(
        graph: &LagGraph,
        laid_off_map: &[usize],
        weighed_map: &[Option<f64>],
        operand: usize,
        cast: usize,
    ) -> bool {
        let Some(target_dt) = graph.nodes[cast]
            .dtype
            .as_deref()
            .and_then(DtypeInfo::from_name)
        else {
            return false;
        };
        if !target_dt.is_floating {
            return false;
        }
        if let Some(src_dt) = graph.nodes[operand]
            .dtype
            .as_deref()
            .and_then(DtypeInfo::from_name)
            && src_dt.is_floating
            && let (Some(tmax), Some(smax)) = (target_dt.finfo_max(), src_dt.finfo_max())
            && tmax >= smax
        {
            return true;
        }
        let Some(powers) = weighed_map[laid_off_map[operand]] else {
            return false;
        };
        let Some(reach) = target_dt.reach() else {
            return false;
        };
        powers.is_finite()
            && powers <= 1e9
            && (powers.ceil() as i64).saturating_add(1) <= reach
    }

    fn compute_weighed_from_maps(
        graph: &LagGraph,
        maxima: &BTreeSet<usize>,
        laid_off_map: &[usize],
        holds_map: &[bool],
        id: usize,
    ) -> Option<f64> {
        let exp_node = &graph.nodes[id];
        if exp_node.op != "TermUnary" {
            return None;
        }
        let exp_name = exp_node.text_arg.as_deref()?;
        if !matches!(exp_name, "exp" | "exp2") {
            return None;
        }
        let mut argument = laid_off_map[*exp_node.children.first()?];
        let mut factor = 1.0f64;

        let arg_node = &graph.nodes[argument];
        if arg_node.op == "TermBinary"
            && arg_node.text_arg.as_deref() == Some("mul")
            && arg_node.children.len() == 2
        {
            let lhs = arg_node.children[0];
            let rhs = arg_node.children[1];
            if let Some(f) = Self::positive_literal_of(graph, laid_off_map, rhs) {
                factor = f;
                argument = laid_off_map[lhs];
            } else {
                factor = Self::positive_literal_of(graph, laid_off_map, lhs)?;
                argument = laid_off_map[rhs];
            }
        }

        let diff_node = &graph.nodes[argument];
        if diff_node.op != "TermBinary"
            || diff_node.text_arg.as_deref() != Some("sub")
            || diff_node.children.len() != 2
        {
            return None;
        }
        let value = diff_node.children[0];
        let mut anchor = diff_node.children[1];
        let mut axes: Vec<Option<usize>> = (0..graph.nodes[anchor].shape.len())
            .map(Some)
            .collect();
        let mut seen = BTreeSet::new();
        while seen.insert(anchor)
            && let Some((next_anchor, Some(step_moves))) =
                Self::moved_with_holds(graph, holds_map, anchor)
        {
            let next_axes = compose_axes(&step_moves, &axes)?;
            anchor = next_anchor;
            axes = next_axes;
        }

        let anc_node = &graph.nodes[anchor];
        if anc_node.op == "TermBinary"
            && anc_node.text_arg.as_deref() == Some("max")
            && anc_node.children.len() == 2
        {
            let lhs = anc_node.children[0];
            let rhs = anc_node.children[1];
            if graph.nodes[laid_off_map[rhs]].op == "TermLiteral" {
                anchor = lhs;
            } else if graph.nodes[laid_off_map[lhs]].op == "TermLiteral" {
                anchor = rhs;
            } else {
                return None;
            }
        }

        let red_node = &graph.nodes[anchor];
        if red_node.op != "TermReduce"
            || !maxima.contains(&anchor)
            || red_node.text_arg.as_deref() != Some("max")
            || red_node.children.first().copied() != Some(value)
        {
            return None;
        }
        let expected_axes: Vec<Option<usize>> = (0..graph.nodes[value].shape.len())
            .filter(|ax| !red_node.int_vec_arg.contains(ax))
            .map(Some)
            .collect();
        if axes != expected_axes {
            return None;
        }
        let units = if exp_name == "exp2" {
            1.0
        } else {
            std::f64::consts::LOG2_E
        };
        Some(graph.lag * factor * units)
    }

    fn new(graph: &'a LagGraph, postorder: &[usize]) -> Self {
        let n = graph.nodes.len();
        let maxima: BTreeSet<usize> = graph.maxima.iter().copied().collect();
        let sums: BTreeSet<usize> = graph.sums.iter().copied().collect();
        let mut reads_map = vec![false; n];
        let mut laid_off_map = vec![0usize; n];
        let mut holds_map = vec![false; n];
        let mut weighed_map: Vec<Option<f64>> = vec![None; n];
        // Every node's children (and peeled/anchor descendants) appear strictly earlier in
        // `postorder`, so `reads_map`, `laid_off_map`, `holds_map`, and `weighed_map` are all
        // evaluated in one strictly iterative bottom-up pass with zero native call-stack recursion.
        for &u in postorder {
            let node = &graph.nodes[u];
            reads_map[u] =
                maxima.contains(&u) || node.children.iter().any(|&ch| reads_map[ch]);
            laid_off_map[u] = if node.op == "TermConvert"
                && let (Some(&ch), Some(_)) = (node.children.first(), node.int_arg)
            {
                laid_off_map[ch]
            } else if node.op == "TermShaped"
                && let (Some(&ch), Some(_), Some(_)) =
                    (node.children.first(), &node.text_arg, node.int_arg)
            {
                laid_off_map[ch]
            } else {
                u
            };
            if node.op == "TermConvert"
                && let Some(&operand) = node.children.first()
            {
                holds_map[u] = Self::compute_holds_from_maps(
                    graph,
                    &laid_off_map,
                    &weighed_map,
                    operand,
                    u,
                );
            } else if node.op == "TermUnary"
                && matches!(node.text_arg.as_deref(), Some("exp" | "exp2"))
            {
                weighed_map[u] = Self::compute_weighed_from_maps(
                    graph,
                    &maxima,
                    &laid_off_map,
                    &holds_map,
                    u,
                );
            }
        }
        Self {
            graph,
            maxima,
            sums,
            reads_map,
            laid_off_map,
            holds_map,
            scales_cache: vec![None; n],
        }
    }

    fn peeled(&self, mut id: usize) -> (usize, Vec<PeelStep>) {
        let mut steps = Vec::new();
        let mut seen = BTreeSet::new();
        while seen.insert(id) {
            let node = &self.graph.nodes[id];
            if node.op == "TermConvert"
                && let (Some(&child), Some(p)) = (node.children.first(), node.int_arg)
            {
                steps.push(PeelStep::Convert(p));
                id = child;
            } else if node.op == "TermShaped"
                && let (Some(&child), Some(name), Some(p)) =
                    (node.children.first(), &node.text_arg, node.int_arg)
            {
                steps.push(PeelStep::Shaped(name.clone(), p));
                id = child;
            } else {
                break;
            }
        }
        (id, steps)
    }

    #[inline]
    fn laid_off(&self, id: usize) -> usize {
        self.laid_off_map[id]
    }

    #[inline]
    fn reads(&self, id: usize) -> bool {
        self.reads_map[id]
    }

    fn is_zero_literal(&self, id: usize) -> bool {
        let node = &self.graph.nodes[id];
        if node.op != "TermLiteral" {
            return false;
        }
        node.int_arg
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|idx| self.graph.literals.get(idx))
            .is_some_and(|lit| lit.all_zero)
    }

    fn param_moves(&self, param_idx: i64) -> Option<&[Vec<Option<usize>>]> {
        Self::param_moves_of(self.graph, param_idx)
    }

    fn moved(&self, id: usize) -> Option<(usize, Option<Vec<Option<usize>>>)> {
        Self::moved_with_holds(self.graph, &self.holds_map, id)
    }

    fn guarded_total(&self, id: usize) -> Option<usize> {
        let sel = &self.graph.nodes[id];
        if sel.op != "TermSelect" || sel.children.len() != 3 {
            return None;
        }
        let (cond_id, outer) = self.peeled(sel.children[0]);
        let cmp = &self.graph.nodes[cond_id];
        if cmp.op != "TermCompare" || cmp.children.len() != 2 {
            return None;
        }
        let otherwise = sel.children[1];
        let chosen = sel.children[2];
        let left = cmp.children[0];
        let right = cmp.children[1];
        let tested = if self.is_zero_literal(self.laid_off(left)) {
            right
        } else if self.is_zero_literal(self.laid_off(right)) {
            left
        } else {
            return None;
        };
        let (taken_lit, taken_tot) = match cmp.text_arg.as_deref() {
            Some("eq") => (chosen, otherwise),
            Some("ne") => (otherwise, chosen),
            _ => return None,
        };
        if self.graph.nodes[self.laid_off(taken_lit)].op != "TermLiteral" {
            return None;
        }
        let (total, laid) = self.peeled(taken_tot);
        let (held, inner) = self.peeled(tested);
        if !self.sums.contains(&total) || held != total {
            return None;
        }
        let mut combined = outer;
        combined.extend(inner);
        if laid != combined {
            return None;
        }
        let red = &self.graph.nodes[total];
        if red.op != "TermReduce" || red.text_arg.as_deref() != Some("sum") {
            return None;
        }
        let arg = *red.children.first()?;
        let exp = &self.graph.nodes[self.laid_off(arg)];
        if exp.op == "TermUnary" && matches!(exp.text_arg.as_deref(), Some("exp" | "exp2")) {
            Some(taken_tot)
        } else {
            None
        }
    }

    /// Iterative postorder scale evaluation over the validated acyclic DAG (zero call-stack recursion).
    fn scale(&mut self, root_id: usize) -> Option<ScaleMap> {
        if self.maxima.contains(&root_id) {
            return None;
        }
        if !self.reads(root_id) {
            return Some(ScaleMap::new());
        }
        if let Some(ref cached) = self.scales_cache[root_id] {
            return cached.clone();
        }
        let mut stack: Vec<(usize, bool)> = vec![(root_id, false)];
        while let Some((id, ready)) = stack.pop() {
            if self.maxima.contains(&id) || !self.reads(id) || self.scales_cache[id].is_some() {
                continue;
            }
            if ready {
                let computed = self.scaled_from_cache(id);
                self.scales_cache[id] = Some(computed);
            } else {
                stack.push((id, true));
                let children = &self.graph.nodes[id].children;
                for &ch in children.iter().rev() {
                    if !self.maxima.contains(&ch)
                        && self.reads(ch)
                        && self.scales_cache[ch].is_none()
                    {
                        stack.push((ch, false));
                    }
                }
            }
        }
        self.scales_cache[root_id].clone().flatten()
    }

    #[inline]
    fn scale_cached(&self, id: usize) -> Option<ScaleMap> {
        if self.maxima.contains(&id) {
            return None;
        }
        if !self.reads(id) {
            return Some(ScaleMap::new());
        }
        self.scales_cache[id].as_ref().and_then(Clone::clone)
    }

    fn scaled_from_cache(&self, id: usize) -> Option<ScaleMap> {
        if let Some((operand, moves_opt)) = self.moved(id) {
            let moves = moves_opt?;
            let inner = self.scale_cached(operand);
            return placed(inner, &moves);
        }
        let op = self.graph.nodes[id].op.as_str();
        match op {
            "TermUnary" => {
                let text = self.graph.nodes[id].text_arg.as_deref()?;
                let &arg = self.graph.nodes[id].children.first()?;
                if !matches!(text, "exp" | "exp2")
                    || self.graph.nodes[self.laid_off(arg)].op == "TermSelect"
                {
                    return None;
                }
                let rank = self.graph.nodes[id].shape.len();
                let mut map = ScaleMap::new();
                map.insert((id, (0..rank).map(Some).collect()), 1);
                Some(map)
            }
            "TermBinary" => {
                if self.graph.nodes[id].children.len() != 2 {
                    return None;
                }
                let lhs = self.graph.nodes[id].children[0];
                let rhs = self.graph.nodes[id].children[1];
                let bin_op = self.graph.nodes[id].text_arg.as_deref()?;
                let left = if self.reads(lhs)
                    && self.graph.nodes[lhs].shape != self.graph.nodes[id].shape
                {
                    None
                } else {
                    self.scale_cached(lhs)
                };
                let right = if self.reads(rhs)
                    && self.graph.nodes[rhs].shape != self.graph.nodes[id].shape
                {
                    None
                } else {
                    self.scale_cached(rhs)
                };
                let (l, r) = (left?, right?);
                match bin_op {
                    "mul" => scale_add(&l, &r),
                    "div" => {
                        if r.is_empty() {
                            Some(l)
                        } else {
                            None
                        }
                    }
                    "add" | "sub" => {
                        if l == r {
                            Some(l)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            "TermReduce" => {
                if self.graph.nodes[id].text_arg.as_deref() != Some("sum") {
                    return None;
                }
                let &arg = self.graph.nodes[id].children.first()?;
                let p_idx = self.graph.nodes[id].int_arg?;
                let moves = self.param_moves(p_idx)?.first()?;
                let inner = self.scale_cached(arg);
                placed(inner, moves)
            }
            "TermDot" => {
                if self.graph.nodes[id].children.len() != 2 {
                    return None;
                }
                let lhs = self.graph.nodes[id].children[0];
                let rhs = self.graph.nodes[id].children[1];
                let p_idx = self.graph.nodes[id].int_arg?;
                let moves = self.param_moves(p_idx)?;
                if moves.len() != 2 {
                    return None;
                }
                let l = placed(self.scale_cached(lhs), &moves[0])?;
                let r = placed(self.scale_cached(rhs), &moves[1])?;
                scale_add(&l, &r)
            }
            _ => None,
        }
    }

    fn side(&mut self, mut id: usize, denominator: bool) -> Option<ScaleMap> {
        let mut axes: Vec<Option<usize>> = (0..self.graph.nodes[id].shape.len())
            .map(Some)
            .collect();
        let mut seen = BTreeSet::new();
        let mut step = self.moved(id);
        while let Some((next_id, Some(step_moves))) = step {
            if !seen.insert(id) {
                return None;
            }
            axes = compose_axes(&step_moves, &axes)?;
            id = next_id;
            step = self.moved(id);
        }
        if step.is_some() {
            return None;
        }
        if !self.sums.contains(&id) {
            let total = if denominator {
                self.guarded_total(id)?
            } else {
                return None;
            };
            id = total;
        }
        let inner = self.scale(id);
        placed(inner, &axes)
    }

    fn cancels(&mut self, output: usize) -> bool {
        if !self.reads(output) {
            return true;
        }
        let base = self.laid_off(output);
        let node = &self.graph.nodes[base];
        if node.op != "TermBinary"
            || node.text_arg.as_deref() != Some("div")
            || node.children.len() != 2
        {
            return false;
        }
        let num_id = node.children[0];
        let den_id = node.children[1];
        let Some(numerator) = self.side(num_id, false) else {
            return false;
        };
        if numerator.is_empty() {
            return false;
        }
        let Some(denominator) = self.side(den_id, true) else {
            return false;
        };
        numerator == denominator
    }
}

/// Validates `graph` indices and strict DAG acyclicity, then proves whether lagging the walked
/// maxima by `graph.lag` cancels out of every region output (`derive._lag_cancels`).
pub fn lag_cancels(graph: &LagGraph) -> Result<bool, LagError> {
    if !graph.lag.is_finite() || graph.lag < 0.0 {
        return Err(LagError::InvalidLag(format!(
            "lag must be non-negative finite, got {}",
            graph.lag
        )));
    }
    let n = graph.nodes.len();
    for node in &graph.nodes {
        for &ch in &node.children {
            if ch >= n {
                return Err(LagError::NodeOutOfBounds { index: ch, len: n });
            }
        }
    }
    for &idx in graph
        .outputs
        .iter()
        .chain(graph.maxima.iter())
        .chain(graph.sums.iter())
    {
        if idx >= n {
            return Err(LagError::NodeOutOfBounds { index: idx, len: n });
        }
    }
    // Iterative 3-color DFS (`0` = unvisited, `1` = on stack, `2` = finished) guarantees strict
    // DAG acyclicity across ALL nodes AND records topological postorder for iterative `reads`.
    let mut color = vec![0u8; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        stack.push((start, 0));
        while let Some((u, next_idx)) = stack.pop() {
            let children = &graph.nodes[u].children;
            if next_idx < children.len() {
                stack.push((u, next_idx + 1));
                let ch = children[next_idx];
                match color[ch] {
                    1 => return Err(LagError::CycleDetected(ch)),
                    0 => {
                        color[ch] = 1;
                        stack.push((ch, 0));
                    }
                    _ => {}
                }
            } else {
                color[u] = 2;
                postorder.push(u);
            }
        }
    }
    let mut anchored = Anchored::new(graph, &postorder);
    for &out in &graph.outputs {
        if !anchored.cancels(out) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_softmax_graph(cast_den_to_f16: bool, guard_empty_row: bool, lag: f64) -> LagGraph {
        // 0: x [4, 8] f32
        // 1: m = reduce_max(x, axes=[1]) [4] f32 (param 0)
        // 2: m_b = broadcast(m) [4, 8] f32 (param 1)
        // 3: d = sub(x, m_b) [4, 8] f32
        // 4: e = exp(d) [4, 8] f32
        // 5: v = leaf [8, 4] f32
        // 6: num = dot(e, v) [4, 4] f32 (param 2, sum role)
        // 7: s = reduce_sum(e, axes=[1]) [4] f32 (param 0, sum role)
        // 8: s_used = s OR convert(s, f16) OR select(s == 0, 1, s)
        // 9: s_b = broadcast(s_used) [4, 4] f32 (param 1)
        // 10: out = div(num, s_b) [4, 4] f32
        let mut nodes = vec![
            LagNode {
                op: "TermLeaf".into(),
                children: vec![],
                text_arg: None,
                int_arg: Some(0),
                int_vec_arg: vec![],
                shape: vec![4, 8],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermReduce".into(),
                children: vec![0],
                text_arg: Some("max".into()),
                int_arg: Some(0),
                int_vec_arg: vec![1],
                shape: vec![4],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermShaped".into(),
                children: vec![1],
                text_arg: Some("broadcast_in_dim".into()),
                int_arg: Some(1),
                int_vec_arg: vec![],
                shape: vec![4, 8],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermBinary".into(),
                children: vec![0, 2],
                text_arg: Some("sub".into()),
                int_arg: None,
                int_vec_arg: vec![],
                shape: vec![4, 8],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermUnary".into(),
                children: vec![3],
                text_arg: Some("exp".into()),
                int_arg: None,
                int_vec_arg: vec![],
                shape: vec![4, 8],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermLeaf".into(),
                children: vec![],
                text_arg: None,
                int_arg: Some(1),
                int_vec_arg: vec![],
                shape: vec![8, 4],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermDot".into(),
                children: vec![4, 5],
                text_arg: None,
                int_arg: Some(2),
                int_vec_arg: vec![],
                shape: vec![4, 4],
                dtype: Some("float32".into()),
            },
            LagNode {
                op: "TermReduce".into(),
                children: vec![4],
                text_arg: Some("sum".into()),
                int_arg: Some(0),
                int_vec_arg: vec![1],
                shape: vec![4],
                dtype: Some("float32".into()),
            },
        ];

        let s_used = if cast_den_to_f16 {
            let id = nodes.len();
            nodes.push(LagNode {
                op: "TermConvert".into(),
                children: vec![7],
                text_arg: None,
                int_arg: Some(3),
                int_vec_arg: vec![],
                shape: vec![4],
                dtype: Some("float16".into()),
            });
            id
        } else if guard_empty_row {
            let zero_id = nodes.len();
            nodes.push(LagNode {
                op: "TermLiteral".into(),
                children: vec![],
                text_arg: None,
                int_arg: Some(0),
                int_vec_arg: vec![],
                shape: vec![],
                dtype: Some("float32".into()),
            });
            let one_id = nodes.len();
            nodes.push(LagNode {
                op: "TermLiteral".into(),
                children: vec![],
                text_arg: None,
                int_arg: Some(1),
                int_vec_arg: vec![],
                shape: vec![],
                dtype: Some("float32".into()),
            });
            let cmp_id = nodes.len();
            nodes.push(LagNode {
                op: "TermCompare".into(),
                children: vec![7, zero_id],
                text_arg: Some("eq".into()),
                int_arg: None,
                int_vec_arg: vec![],
                shape: vec![4],
                dtype: Some("bool".into()),
            });
            let sel_id = nodes.len();
            nodes.push(LagNode {
                op: "TermSelect".into(),
                children: vec![cmp_id, 7, one_id],
                text_arg: None,
                int_arg: None,
                int_vec_arg: vec![],
                shape: vec![4],
                dtype: Some("float32".into()),
            });
            sel_id
        } else {
            7
        };

        let s_b = nodes.len();
        nodes.push(LagNode {
            op: "TermShaped".into(),
            children: vec![s_used],
            text_arg: Some("broadcast_in_dim".into()),
            int_arg: Some(1),
            int_vec_arg: vec![],
            shape: vec![4, 4],
            dtype: Some("float32".into()),
        });
        let out_id = nodes.len();
        nodes.push(LagNode {
            op: "TermBinary".into(),
            children: vec![6, s_b],
            text_arg: Some("div".into()),
            int_arg: None,
            int_vec_arg: vec![],
            shape: vec![4, 4],
            dtype: Some("float32".into()),
        });

        let param_moves = vec![
            // param 0: reduce axis 1 on rank 2 -> [Some(0), None]
            Some(vec![vec![Some(0), None]]),
            // param 1: broadcast dim [0] -> [Some(0)]
            Some(vec![vec![Some(0)]]),
            // param 2: dot ([4, 8], [8, 4]) -> ([Some(0), None], [None, Some(1)])
            Some(vec![vec![Some(0), None], vec![None, Some(1)]]),
            // param 3: convert
            None,
        ];
        LagGraph {
            nodes,
            literals: vec![
                LagLiteralInfo {
                    all_zero: true,
                    positive_max: None,
                },
                LagLiteralInfo {
                    all_zero: false,
                    positive_max: Some(1.0),
                },
            ],
            param_moves,
            outputs: vec![out_id],
            maxima: vec![1],
            sums: vec![6, 7],
            lag,
        }
    }

    #[test]
    fn lag_cancels_accepts_softmax_and_guarded_empty_row_and_rejects_narrow_sum_cast() {
        assert!(lag_cancels(&mk_softmax_graph(false, false, 1.0)).unwrap());
        assert!(lag_cancels(&mk_softmax_graph(false, true, 1.0)).unwrap());
        // Narrowing cast of walked sum (`s.astype(float16)`) can overflow when anchor lags -> MUST refuse!
        assert!(!lag_cancels(&mk_softmax_graph(true, false, 1.0)).unwrap());

        // Returning the maximum directly MUST refuse.
        let mut leaky = mk_softmax_graph(false, false, 1.0);
        leaky.outputs.push(1);
        assert!(!lag_cancels(&leaky).unwrap());

        // Out-of-bounds indices and negative/NaN lag raise LagError loudly (zero panics).
        let mut bad = mk_softmax_graph(false, false, -1.0);
        assert!(lag_cancels(&bad).is_err());
        bad.lag = 1.0;
        bad.outputs.push(999);
        assert!(lag_cancels(&bad).is_err());
    }

    #[test]
    fn axis_moves_handles_layouts_reductions_and_products() {
        assert_eq!(
            axis_moves(
                "broadcast_in_dim",
                None,
                Some(&[0, 2]),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap(),
            Some(vec![vec![Some(0), Some(2)]])
        );
        assert_eq!(
            axis_moves(
                "dot_general",
                Some("product"),
                None,
                None,
                None,
                None,
                None,
                None,
                Some(&[1]),
                Some(&[0]),
                Some(&[]),
                Some(&[]),
                Some(&[2, 2]),
            )
            .unwrap(),
            Some(vec![vec![Some(0), None], vec![None, Some(1)]])
        );
        // Duplicate or out-of-range reduction / squeeze / transpose / product axes MUST error,
        // never underflow/panic or wrap silently!
        assert!(axis_moves(
            "reduce_sum",
            Some("reduction"),
            None,
            None,
            None,
            None,
            None,
            Some(&[0, 0]),
            None,
            None,
            None,
            None,
            Some(&[2]),
        )
        .is_err());
        assert!(axis_moves(
            "reduce_sum",
            Some("reduction"),
            None,
            None,
            None,
            None,
            None,
            Some(&[3]),
            None,
            None,
            None,
            None,
            Some(&[2]),
        )
        .is_err());
        assert!(axis_moves(
            "squeeze",
            None,
            None,
            None,
            Some(&[0, 0]),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&[1, 4]),
        )
        .is_err());
        assert!(axis_moves(
            "transpose",
            None,
            None,
            Some(&[0, 0]),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err());
        assert!(axis_moves(
            "dot_general",
            Some("product"),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&[0]),
            Some(&[0]),
            Some(&[0]),
            Some(&[0]),
            Some(&[2, 2]),
        )
        .is_err());
    }

    #[test]
    fn lag_cancels_rejects_cycles_and_out_of_range_axis_maps() {
        // Self-cycle unconnected to maxima MUST be rejected loudly by DAG acyclicity validation.
        let mut cyc = mk_softmax_graph(false, false, 1.0);
        let self_id = cyc.nodes.len();
        cyc.nodes.push(LagNode {
            op: "TermUnary".into(),
            children: vec![self_id],
            text_arg: Some("neg".into()),
            int_arg: None,
            int_vec_arg: vec![],
            shape: vec![4],
            dtype: Some("float32".into()),
        });
        assert!(matches!(lag_cancels(&cyc), Err(LagError::CycleDetected(id)) if id == self_id));

        // 2-cycle MUST also be rejected loudly.
        let mut cyc2 = mk_softmax_graph(false, false, 1.0);
        let a = cyc2.nodes.len();
        let b = a + 1;
        cyc2.nodes.push(LagNode {
            op: "TermUnary".into(),
            children: vec![b],
            text_arg: Some("neg".into()),
            int_arg: None,
            int_vec_arg: vec![],
            shape: vec![4],
            dtype: Some("float32".into()),
        });
        cyc2.nodes.push(LagNode {
            op: "TermUnary".into(),
            children: vec![a],
            text_arg: Some("neg".into()),
            int_arg: None,
            int_vec_arg: vec![],
            shape: vec![4],
            dtype: Some("float32".into()),
        });
        assert!(matches!(lag_cancels(&cyc2), Err(LagError::CycleDetected(_))));

        // Out-of-range axis map in `placed` MUST return `None` instead of treating it as reduced.
        let mut sm = ScaleMap::new();
        sm.insert((4, vec![Some(5)]), 1);
        assert!(placed(Some(sm), &[Some(0), None]).is_none());

        // Out-of-range destination axis in a composed `TermShaped` move MUST fail closed (`Ok(false)`).
        let mut bad_dst = mk_softmax_graph(false, false, 1.0);
        bad_dst.param_moves[1] = Some(vec![vec![Some(99)]]);
        assert!(!lag_cancels(&bad_dst).unwrap());

        // 64 shared squarings (`2^64` factor multiplicity) MUST fail closed instead of wrapping to 0/1!
        let mut sq = mk_softmax_graph(false, false, 1.0);
        let mut cur = 4usize; // exp(x - m)
        for _ in 0..64 {
            let next = sq.nodes.len();
            sq.nodes.push(LagNode {
                op: "TermBinary".into(),
                children: vec![cur, cur],
                text_arg: Some("mul".into()),
                int_arg: None,
                int_vec_arg: vec![],
                shape: vec![4, 8],
                dtype: Some("float32".into()),
            });
            cur = next;
        }
        // Multiply by `e` one more time so wrapping `2^64 -> 0` plus `1` would alias `e^1`!
        let wrapped = sq.nodes.len();
        sq.nodes.push(LagNode {
            op: "TermBinary".into(),
            children: vec![cur, 4],
            text_arg: Some("mul".into()),
            int_arg: None,
            int_vec_arg: vec![],
            shape: vec![4, 8],
            dtype: Some("float32".into()),
        });
        sq.nodes[6].children[0] = wrapped;
        assert!(!lag_cancels(&sq).unwrap());

        // Deep valid 20,000-node linear DAG MUST complete iteratively with zero stack overflow.
        let mut deep = mk_softmax_graph(false, false, 1.0);
        let one_node = deep.nodes.len();
        deep.nodes.push(LagNode {
            op: "TermLeaf".into(),
            children: vec![],
            text_arg: None,
            int_arg: None,
            int_vec_arg: vec![],
            shape: vec![4, 8],
            dtype: Some("float32".into()),
        });
        let mut chain = 4usize;
        for _ in 0..20_000 {
            let nxt = deep.nodes.len();
            deep.nodes.push(LagNode {
                op: "TermBinary".into(),
                children: vec![chain, one_node],
                text_arg: Some("mul".into()),
                int_arg: None,
                int_vec_arg: vec![],
                shape: vec![4, 8],
                dtype: Some("float32".into()),
            });
            chain = nxt;
        }
        deep.nodes[6].children[0] = chain;
        assert!(lag_cancels(&deep).unwrap());
    }

    #[test]
    fn lag_cancels_handles_deep_nested_narrowed_exp_chain_without_stack_overflow() {
        // Adversarial counterexample: deep acyclic chain of `fp32 exp(x - fp16_narrow(prev_exp))`
        // anchored at a base `max`. Previously `moved -> holds -> weighed -> moved` descended one
        // native call chain per level and exhausted the stack; iterative postorder evaluation MUST
        // complete even on a tiny 256 KiB thread stack at depth 10,000.
        let handle = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let mut nodes = vec![
                    // 0: x [4] f32
                    LagNode {
                        op: "TermLeaf".into(),
                        children: vec![],
                        text_arg: None,
                        int_arg: None,
                        int_vec_arg: vec![],
                        shape: vec![4],
                        dtype: Some("float32".into()),
                    },
                    // 1: m0 = max(x) [4] (degenerate 0-axis reduce / anchor at base)
                    LagNode {
                        op: "TermReduce".into(),
                        children: vec![0],
                        text_arg: Some("max".into()),
                        int_arg: Some(0),
                        int_vec_arg: vec![],
                        shape: vec![4],
                        dtype: Some("float32".into()),
                    },
                ];
                let mut prev = 1usize;
                for _ in 0..10_000 {
                    let sub_id = nodes.len();
                    nodes.push(LagNode {
                        op: "TermBinary".into(),
                        children: vec![0, prev],
                        text_arg: Some("sub".into()),
                        int_arg: None,
                        int_vec_arg: vec![],
                        shape: vec![4],
                        dtype: Some("float32".into()),
                    });
                    let exp_id = nodes.len();
                    nodes.push(LagNode {
                        op: "TermUnary".into(),
                        children: vec![sub_id],
                        text_arg: Some("exp".into()),
                        int_arg: None,
                        int_vec_arg: vec![],
                        shape: vec![4],
                        dtype: Some("float32".into()),
                    });
                    let narrow_id = nodes.len();
                    nodes.push(LagNode {
                        op: "TermConvert".into(),
                        children: vec![exp_id],
                        text_arg: None,
                        int_arg: Some(1),
                        int_vec_arg: vec![],
                        shape: vec![4],
                        dtype: Some("float16".into()),
                    });
                    prev = narrow_id;
                }
                let sum_id = nodes.len();
                nodes.push(LagNode {
                    op: "TermReduce".into(),
                    children: vec![prev],
                    text_arg: Some("sum".into()),
                    int_arg: Some(0),
                    int_vec_arg: vec![],
                    shape: vec![4],
                    dtype: Some("float32".into()),
                });
                let div_id = nodes.len();
                nodes.push(LagNode {
                    op: "TermBinary".into(),
                    children: vec![prev, sum_id],
                    text_arg: Some("div".into()),
                    int_arg: None,
                    int_vec_arg: vec![],
                    shape: vec![4],
                    dtype: Some("float32".into()),
                });
                let graph = LagGraph {
                    nodes,
                    literals: vec![],
                    param_moves: vec![Some(vec![vec![Some(0)]]), None],
                    outputs: vec![div_id],
                    maxima: vec![1],
                    sums: vec![sum_id],
                    lag: 1.0,
                };
                lag_cancels(&graph).unwrap()
            })
            .expect("spawn bounded-stack worker");
        let cancelled = handle
            .join()
            .expect("deep nested narrowed exp chain must not overflow 256 KiB stack");
        assert!(!cancelled);
    }
}
