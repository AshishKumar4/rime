//! Self-verifying collective reshard planner with ordered suffix-stack ownership semantics,
//! exact A* minimum-communication planning (including legal temporary placements and multi-axis
//! ordered suffixes), and unconditional symbolic mixed-radix shard-offset verification
//! (`rime_algebra::sharding::reshard`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use super::{DeviceMesh, ShardingError, ShardingSpec};

/// One explicit collective or local transition step emitted by [`plan_reshard`].
///
/// Every dimension-modifying op acts strictly on the **innermost (rightmost)** end of its
/// ordered dimension tuple so every shard stays contiguous and rank ownership never interleaves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectiveOp {
    /// Sum partial values across `axes` (ordered outermost-to-innermost of the appended suffix)
    /// and scatter contiguously onto the innermost end of `scatter_dim`.
    ReduceScatter {
        axes: Vec<String>,
        scatter_dim: usize,
        bytes_per_device: u64,
    },
    /// Sum partial values across `axes` to replicated form.
    AllReduce {
        axes: Vec<String>,
        bytes_per_device: u64,
    },
    /// Move the innermost axis(es) `axes` from `concat_dim` (gathering contiguously) to the
    /// innermost end of `split_dim` (splitting contiguously).
    AllToAll {
        axes: Vec<String>,
        concat_dim: usize,
        split_dim: usize,
        bytes_per_device: u64,
    },
    /// Gather the innermost axis(es) `axes` off the right end of `gather_dim`.
    AllGather {
        axes: Vec<String>,
        gather_dim: usize,
        bytes_per_device: u64,
    },
    /// Zero-communication contiguous local slice appending `axes` to the right end of `slice_dim`.
    LocalSlice {
        axes: Vec<String>,
        slice_dim: usize,
    },
    /// Zero-communication annotation marking replicated `axes` as `reduced` (or clearing it).
    MarkReduced {
        axes: Vec<String>,
        enabled: bool,
    },
}

impl CollectiveOp {
    pub fn bytes_per_device(&self) -> u64 {
        match self {
            Self::ReduceScatter {
                bytes_per_device, ..
            }
            | Self::AllReduce {
                bytes_per_device, ..
            }
            | Self::AllToAll {
                bytes_per_device, ..
            }
            | Self::AllGather {
                bytes_per_device, ..
            } => *bytes_per_device,
            Self::LocalSlice { .. } | Self::MarkReduced { .. } => 0,
        }
    }
}

/// Self-verified collective transition plan from `src` to `dst`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReshardPlan {
    pub ops: Vec<CollectiveOp>,
    pub total_comm_bytes_per_device: u64,
}

/// Length of the longest common ordered prefix of two dimension tuples.
fn common_prefix_len(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Whether `cur.dims[dim]` is an exact prefix of `target.dims[dim]` (zero mismatching suffix).
fn is_prefix_of_target(cur: &ShardingSpec, target: &ShardingSpec, dim: usize) -> bool {
    let c = &cur.dims[dim];
    let t = &target.dims[dim];
    c.len() <= t.len() && common_prefix_len(c, t) == c.len()
}

/// Next required axis to append to `cur.dims[dim]` when `cur.dims[dim]` is a strict prefix of
/// `target.dims[dim]`.
fn next_target_axis<'a>(cur: &ShardingSpec, target: &'a ShardingSpec, dim: usize) -> Option<&'a str> {
    let c = &cur.dims[dim];
    let t = &target.dims[dim];
    if c.len() < t.len() && common_prefix_len(c, t) == c.len() {
        Some(t[c.len()].as_str())
    } else {
        None
    }
}

/// Applies one [`CollectiveOp`] strictly enforcing ordered innermost-suffix stack legality.
fn apply_collective_ordered(
    mesh: &DeviceMesh,
    shape: &[u64],
    spec: &mut ShardingSpec,
    op: &CollectiveOp,
) -> Result<(), ShardingError> {
    match op {
        CollectiveOp::ReduceScatter {
            axes, scatter_dim, ..
        } => {
            for a in axes {
                if !spec.unreduced.remove(a) {
                    return Err(ShardingError::VerificationFailed(format!(
                        "ReduceScatter axis {a:?} was not unreduced"
                    )));
                }
                spec.dims[*scatter_dim].push(a.clone());
            }
        }
        CollectiveOp::AllReduce { axes, .. } => {
            for a in axes {
                if !spec.unreduced.remove(a) {
                    return Err(ShardingError::VerificationFailed(format!(
                        "AllReduce axis {a:?} was not unreduced"
                    )));
                }
            }
        }
        CollectiveOp::AllToAll {
            axes,
            concat_dim,
            split_dim,
            ..
        } => {
            if concat_dim == split_dim {
                return Err(ShardingError::VerificationFailed(
                    "AllToAll requires concat_dim != split_dim".into(),
                ));
            }
            // Must match the exact innermost suffix of `concat_dim`.
            let c_len = spec.dims[*concat_dim].len();
            if axes.is_empty() || c_len < axes.len() || spec.dims[*concat_dim][c_len - axes.len()..] != axes[..] {
                return Err(ShardingError::VerificationFailed(format!(
                    "AllToAll axes {axes:?} do not match innermost suffix of dim {concat_dim} ({:?})",
                    spec.dims[*concat_dim]
                )));
            }
            spec.dims[*concat_dim].truncate(c_len - axes.len());
            for a in axes {
                spec.dims[*split_dim].push(a.clone());
            }
        }
        CollectiveOp::AllGather {
            axes, gather_dim, ..
        } => {
            let g_len = spec.dims[*gather_dim].len();
            if axes.is_empty() || g_len < axes.len() || spec.dims[*gather_dim][g_len - axes.len()..] != axes[..] {
                return Err(ShardingError::VerificationFailed(format!(
                    "AllGather axes {axes:?} do not match innermost suffix of dim {gather_dim} ({:?})",
                    spec.dims[*gather_dim]
                )));
            }
            spec.dims[*gather_dim].truncate(g_len - axes.len());
        }
        CollectiveOp::LocalSlice { axes, slice_dim } => {
            if axes.is_empty() {
                return Err(ShardingError::VerificationFailed(
                    "LocalSlice axes must be non-empty".into(),
                ));
            }
            for a in axes {
                if spec.unreduced.contains(a) || spec.reduced.contains(a) {
                    return Err(ShardingError::VerificationFailed(format!(
                        "LocalSlice axis {a:?} must be replicated (not unreduced/reduced)"
                    )));
                }
                spec.dims[*slice_dim].push(a.clone());
            }
        }
        CollectiveOp::MarkReduced { axes, enabled } => {
            for a in axes {
                if *enabled {
                    spec.reduced.insert(a.clone());
                } else {
                    spec.reduced.remove(a);
                }
            }
        }
    }
    *spec = spec.canonical(mesh)?;
    spec.validate(mesh, shape)
}

/// Symbolic mixed-radix affine interval descriptor `lo(c) = sum (c[a] * stride), len = extent`
/// along one dimension. Verifies contiguous offset equivalence across ALL ranks for ANY mesh size
/// (no 256-device cap!) in `O(|ops| + rank * |axes|)` time.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SymbolicDimInterval {
    extent: u64,
    terms: Vec<(String, u64)>,
}

fn symbolic_intervals_for(
    mesh: &DeviceMesh,
    global_shape: &[u64],
    spec: &ShardingSpec,
) -> Result<Vec<SymbolicDimInterval>, ShardingError> {
    let mut out = Vec::with_capacity(global_shape.len());
    for (d, &dim_len) in global_shape.iter().enumerate() {
        let mut extent = dim_len;
        let mut terms = Vec::with_capacity(spec.dims[d].len());
        for a in &spec.dims[d] {
            let sz = u64::from(mesh.axis_size(a).ok_or_else(|| {
                ShardingError::VerificationFailed(format!("unknown axis {a:?}"))
            })?);
            if !extent.is_multiple_of(sz) {
                return Err(ShardingError::VerificationFailed(format!(
                    "dim {d} extent {extent} not divisible by axis {a:?}={sz}"
                )));
            }
            let piece = extent / sz;
            terms.push((a.clone(), piece));
            extent = piece;
        }
        out.push(SymbolicDimInterval { extent, terms });
    }
    Ok(out)
}

/// Unconditional symbolic mixed-radix verifier proving for every device coordinate `c` in any
/// mesh (including `> 256` devices) that every step splits/concatenates contiguously and the final
/// owned `[lo(c), hi(c))` formula matches `target` identically.
fn verify_symbolic_shard_offsets(
    mesh: &DeviceMesh,
    global_shape: &[u64],
    src: &ShardingSpec,
    target: &ShardingSpec,
    ops: &[CollectiveOp],
) -> Result<(), ShardingError> {
    let mut cur = symbolic_intervals_for(mesh, global_shape, src)?;
    let expected = symbolic_intervals_for(mesh, global_shape, target)?;

    let split_sym = |st: &mut [SymbolicDimInterval], dim: usize, axis: &str| -> Result<(), ShardingError> {
        let sz = u64::from(mesh.axis_size(axis).ok_or_else(|| {
            ShardingError::VerificationFailed(format!("unknown axis {axis:?}"))
        })?);
        if st[dim].terms.iter().any(|(a, _)| a == axis) {
            return Err(ShardingError::VerificationFailed(format!(
                "symbolic split duplicates axis {axis:?} on dim {dim}"
            )));
        }
        if !st[dim].extent.is_multiple_of(sz) {
            return Err(ShardingError::VerificationFailed(format!(
                "symbolic split on dim {dim} extent {} not divisible by {axis}={sz}",
                st[dim].extent
            )));
        }
        let piece = st[dim].extent / sz;
        st[dim].terms.push((axis.to_owned(), piece));
        st[dim].extent = piece;
        Ok(())
    };

    let concat_sym = |st: &mut [SymbolicDimInterval], dim: usize, axis: &str| -> Result<(), ShardingError> {
        let sz = u64::from(mesh.axis_size(axis).ok_or_else(|| {
            ShardingError::VerificationFailed(format!("unknown axis {axis:?}"))
        })?);
        let Some((last_ax, stride)) = st[dim].terms.pop() else {
            return Err(ShardingError::VerificationFailed(format!(
                "symbolic gather on unsharded dim {dim} for axis {axis:?}"
            )));
        };
        if last_ax != axis || stride != st[dim].extent {
            return Err(ShardingError::VerificationFailed(format!(
                "non-contiguous symbolic gather on dim {dim}: expected innermost ({axis:?}, {}), got ({last_ax:?}, {stride})",
                st[dim].extent
            )));
        }
        st[dim].extent = st[dim]
            .extent
            .checked_mul(sz)
            .ok_or_else(|| ShardingError::VerificationFailed("symbolic extent overflow".into()))?;
        Ok(())
    };

    for op in ops {
        match op {
            CollectiveOp::LocalSlice { axes, slice_dim }
            | CollectiveOp::ReduceScatter {
                axes,
                scatter_dim: slice_dim,
                ..
            } => {
                for a in axes {
                    split_sym(&mut cur, *slice_dim, a)?;
                }
            }
            CollectiveOp::AllGather { axes, gather_dim, .. } => {
                for a in axes.iter().rev() {
                    concat_sym(&mut cur, *gather_dim, a)?;
                }
            }
            CollectiveOp::AllToAll {
                axes,
                concat_dim,
                split_dim,
                ..
            } => {
                for a in axes.iter().rev() {
                    concat_sym(&mut cur, *concat_dim, a)?;
                }
                for a in axes {
                    split_sym(&mut cur, *split_dim, a)?;
                }
            }
            CollectiveOp::AllReduce { .. } | CollectiveOp::MarkReduced { .. } => {}
        }
    }

    if cur != expected {
        return Err(ShardingError::VerificationFailed(format!(
            "symbolic mixed-radix shard offsets {cur:?} != target {expected:?}"
        )));
    }
    Ok(())
}

/// Eagerly applies all legal zero-cost contiguous `LocalSlice` steps advancing any dim prefix
/// toward `target` (always strictly optimal: 0 bytes, shrinks `local_bytes` for all later ops).
fn apply_free_slices(
    mesh: &DeviceMesh,
    global_shape: &[u64],
    target: &ShardingSpec,
    cur: &mut ShardingSpec,
    ops: &mut Vec<CollectiveOp>,
) -> Result<(), ShardingError> {
    loop {
        let mut progressed = false;
        for d in 0..global_shape.len() {
            let Some(next_ax) = next_target_axis(cur, target, d) else {
                continue;
            };
            let is_free = !cur.unreduced.contains(next_ax)
                && !cur.reduced.contains(next_ax)
                && !cur.dims.iter().any(|dim_ax| dim_ax.iter().any(|x| x == next_ax));
            if !is_free {
                continue;
            }
            let ax_str = next_ax.to_owned();
            let mut test_cur = cur.clone();
            test_cur.dims[d].push(ax_str.clone());
            if test_cur.validate(mesh, global_shape).is_err() {
                continue;
            }
            let op = CollectiveOp::LocalSlice {
                axes: vec![ax_str],
                slice_dim: d,
            };
            apply_collective_ordered(mesh, global_shape, cur, &op)?;
            ops.push(op);
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    Ok(())
}

/// Sound admissible A* lower bound on remaining collective bytes from `cur` to `target`:
/// - Exact telescoping reduction bound `min_b * (P_U - 1)` across remaining unreduced axes `U`.
/// - Additive disjoint per-dimension clearing bound `sum_{d: mismatch} (min_b * (P_d - 1)) / P_d`.
fn admissible_lower_bound(
    mesh: &DeviceMesh,
    min_local_bytes: u128,
    cur: &ShardingSpec,
    target: &ShardingSpec,
) -> u128 {
    let mut p_u: u128 = 1;
    for ax in cur.unreduced.difference(&target.unreduced) {
        let sz = u128::from(mesh.axis_size(ax).unwrap_or(1));
        p_u = p_u.saturating_mul(sz);
    }
    let h_red = min_local_bytes.saturating_mul(p_u.saturating_sub(1));

    let mut h_move: u128 = 0;
    for (c_dim, t_dim) in cur.dims.iter().zip(target.dims.iter()) {
        let cp = common_prefix_len(c_dim, t_dim);
        if cp < c_dim.len() {
            let mut p_d: u128 = 1;
            for ax in &c_dim[cp..] {
                p_d = p_d.saturating_mul(u128::from(mesh.axis_size(ax).unwrap_or(1)));
            }
            if p_d > 1 {
                h_move = h_move.saturating_add(min_local_bytes.saturating_mul(p_d - 1) / p_d);
            }
        }
    }
    h_red.saturating_add(h_move)
}

/// Exact A* minimum-communication planner over canonical `(dims, unreduced)` sharding states with
/// ONE unified successor generator (covering ordered-suffix `ReduceScatter`, `AllToAll` including
/// multi-axis suffixes and legal temporary destinations, `AllGather`, `AllReduce`, and eager
/// zero-cost `LocalSlice` normalization).
fn plan_reshard_astar(
    mesh: &DeviceMesh,
    global_shape: &[u64],
    elem_bytes: u64,
    start: &ShardingSpec,
    target_no_reduced: &ShardingSpec,
) -> Result<(Vec<CollectiveOp>, u128), ShardingError> {
    type StateKey = (Vec<Vec<String>>, Vec<String>);
    let key_of = |s: &ShardingSpec| -> StateKey {
        (s.dims.clone(), s.unreduced.iter().cloned().collect())
    };

    let mut init = start.clone();
    let mut init_ops = Vec::new();
    apply_free_slices(mesh, global_shape, target_no_reduced, &mut init, &mut init_ops)?;
    let target_key = key_of(target_no_reduced);
    let init_key = key_of(&init);
    if init_key == target_key {
        return Ok((init_ops, 0));
    }

    // Exact minimum per-device bytes attainable using only axes relevant to `start` and `target`.
    let mut relevant: BTreeSet<&str> = BTreeSet::new();
    for dim in init.dims.iter().chain(target_no_reduced.dims.iter()) {
        for ax in dim {
            relevant.insert(ax.as_str());
        }
    }
    for ax in init
        .unreduced
        .iter()
        .chain(target_no_reduced.unreduced.iter())
    {
        relevant.insert(ax.as_str());
    }
    let mut p_max: u128 = 1;
    for ax in relevant {
        p_max = p_max.saturating_mul(u128::from(mesh.axis_size(ax).unwrap_or(1)));
    }
    let mut global_bytes: u128 = u128::from(elem_bytes);
    for &dim in global_shape {
        global_bytes = global_bytes
            .checked_mul(u128::from(dim))
            .ok_or_else(|| ShardingError::InvalidSpec("global tensor bytes overflow".into()))?;
    }
    let min_local_bytes = global_bytes / p_max.max(1);

    let init_h = admissible_lower_bound(mesh, min_local_bytes, &init, target_no_reduced);
    let mut states: Vec<ShardingSpec> = vec![init];
    let mut parent: Vec<(Option<usize>, Vec<CollectiveOp>)> = vec![(None, init_ops)];
    let mut best_cost: BTreeMap<StateKey, (u128, usize)> =
        BTreeMap::from([(init_key, (0u128, 0usize))]);
    // Min-heap ordered by `(f = g + h, g, op_count, state_id)`.
    let mut heap: BinaryHeap<Reverse<(u128, u128, usize, usize)>> = BinaryHeap::new();
    heap.push(Reverse((init_h, 0, 0, 0)));

    while let Some(Reverse((_, dist, step_len, id))) = heap.pop() {
        let cur = states[id].clone();
        let cur_key = key_of(&cur);
        if best_cost
            .get(&cur_key)
            .is_none_or(|&(d, l)| (d, l) < (dist, step_len))
        {
            continue;
        }
        if cur_key == target_key {
            let mut chain: Vec<Vec<CollectiveOp>> = Vec::new();
            let mut cursor = Some(id);
            while let Some(cid) = cursor {
                let (prev, ref step_ops) = parent[cid];
                chain.push(step_ops.clone());
                cursor = prev;
            }
            chain.reverse();
            let flat: Vec<CollectiveOp> = chain.into_iter().flatten().collect();
            return Ok((flat, dist));
        }

        let local_b = cur.local_bytes(mesh, global_shape, elem_bytes)?;
        let mut candidates: Vec<CollectiveOp> = Vec::new();
        let to_reduce: Vec<String> = cur
            .unreduced
            .difference(&target_no_reduced.unreduced)
            .cloned()
            .collect();

        // 1. Legal ordered-suffix `ReduceScatter(axes, d)` onto ANY dim `d`:
        //    - target-matching contiguous unreduced suffixes (single & multi-axis) when `d` is a
        //      prefix of `target.dims[d]`;
        //    - single-axis temporary scatters onto ANY dim `d` (including occupied non-prefix dims,
        //      validated by `apply_collective_ordered`).
        for d in 0..global_shape.len() {
            let mut first_target_ax: Option<&str> = None;
            if is_prefix_of_target(&cur, target_no_reduced, d) {
                let prefix_len = cur.dims[d].len();
                let rem = &target_no_reduced.dims[d][prefix_len..];
                let mut run = Vec::new();
                for ax in rem {
                    if !cur.unreduced.contains(ax) || target_no_reduced.unreduced.contains(ax) {
                        break;
                    }
                    if first_target_ax.is_none() {
                        first_target_ax = Some(ax.as_str());
                    }
                    run.push(ax.clone());
                    let p = mesh.axes_product(run.iter().map(String::as_str))?;
                    let comm = ((u128::from(local_b) * u128::from(p - 1)) / u128::from(p)) as u64;
                    candidates.push(CollectiveOp::ReduceScatter {
                        axes: run.clone(),
                        scatter_dim: d,
                        bytes_per_device: comm,
                    });
                }
            }
            for ax in &to_reduce {
                if Some(ax.as_str()) == first_target_ax {
                    continue;
                }
                let p = u64::from(mesh.axis_size(ax).unwrap_or(1));
                let comm = ((u128::from(local_b) * u128::from(p - 1)) / u128::from(p)) as u64;
                candidates.push(CollectiveOp::ReduceScatter {
                    axes: vec![ax.clone()],
                    scatter_dim: d,
                    bytes_per_device: comm,
                });
            }
        }

        // 2. Legal ordered-suffix `AllToAll(suffix, sd -> dd)` from every mismatching dim `sd`
        //    to EVERY dim `dd != sd` (including occupied non-prefix dims such as
        //    `P(x, y) -> P(None, (y, x)) -> P((y, x), None) -> P(y, x)`, validated by
        //    `apply_collective_ordered`).
        for sd in 0..global_shape.len() {
            let cp = common_prefix_len(&cur.dims[sd], &target_no_reduced.dims[sd]);
            let dim_len = cur.dims[sd].len();
            for start_idx in cp..dim_len {
                let suffix = &cur.dims[sd][start_idx..dim_len];
                let p = mesh.axes_product(suffix.iter().map(String::as_str))?;
                let comm = ((u128::from(local_b) * u128::from(p - 1)) / u128::from(p)) as u64;
                for dd in 0..global_shape.len() {
                    if dd == sd {
                        continue;
                    }
                    candidates.push(CollectiveOp::AllToAll {
                        axes: suffix.to_vec(),
                        concat_dim: sd,
                        split_dim: dd,
                        bytes_per_device: comm,
                    });
                }
            }
        }

        // 3. Legal ordered-suffix `AllGather(suffix, sd)` on every mismatching dim `sd`.
        for sd in 0..global_shape.len() {
            let cp = common_prefix_len(&cur.dims[sd], &target_no_reduced.dims[sd]);
            let dim_len = cur.dims[sd].len();
            for start_idx in cp..dim_len {
                let suffix = &cur.dims[sd][start_idx..dim_len];
                let p = mesh.axes_product(suffix.iter().map(String::as_str))?;
                if let Ok(comm) = u64::try_from(u128::from(local_b) * u128::from(p - 1)) {
                    candidates.push(CollectiveOp::AllGather {
                        axes: suffix.to_vec(),
                        gather_dim: sd,
                        bytes_per_device: comm,
                    });
                }
            }
        }

        // 4. Legal `AllReduce` on individual remaining unreduced axes and on the full set.
        if !to_reduce.is_empty() {
            let canon_all = mesh.canonical_axis_set(to_reduce)?;
            for ax in &canon_all {
                let p = u64::from(mesh.axis_size(ax).unwrap_or(1));
                let comm = ((2 * u128::from(local_b) * u128::from(p - 1)) / u128::from(p)) as u64;
                candidates.push(CollectiveOp::AllReduce {
                    axes: vec![ax.clone()],
                    bytes_per_device: comm,
                });
            }
            if canon_all.len() > 1 {
                let p = mesh.axes_product(canon_all.iter().map(String::as_str))?;
                let comm = ((2 * u128::from(local_b) * u128::from(p - 1)) / u128::from(p)) as u64;
                candidates.push(CollectiveOp::AllReduce {
                    axes: canon_all,
                    bytes_per_device: comm,
                });
            }
        }

        for op in candidates {
            let Some(next_dist) = dist.checked_add(u128::from(op.bytes_per_device())) else {
                continue;
            };
            let mut next_state = cur.clone();
            if apply_collective_ordered(mesh, global_shape, &mut next_state, &op).is_err() {
                continue;
            }
            let mut step_ops = vec![op];
            apply_free_slices(
                mesh,
                global_shape,
                target_no_reduced,
                &mut next_state,
                &mut step_ops,
            )?;
            let next_key = key_of(&next_state);
            let next_len = step_len + step_ops.len();
            let improve = match best_cost.get(&next_key) {
                None => true,
                Some(&(prev_d, prev_l)) => (next_dist, next_len) < (prev_d, prev_l),
            };
            if improve {
                let next_h =
                    admissible_lower_bound(mesh, min_local_bytes, &next_state, target_no_reduced);
                let next_f = next_dist.saturating_add(next_h);
                let next_id = states.len();
                states.push(next_state);
                parent.push((Some(id), step_ops));
                best_cost.insert(next_key, (next_dist, next_len));
                heap.push(Reverse((next_f, next_dist, next_len, next_id)));
            }
        }
    }

    Err(ShardingError::VerificationFailed(
        "exact reshard A* search found no legal transition sequence".into(),
    ))
}

/// Plans the minimum-communication legal ordered collective sequence transforming `src` into `dst`
/// on `mesh` via exact A* shortest-path search over legal ordered-suffix `ReduceScatter`,
/// `AllToAll` (including temporary placements and multi-axis suffixes), `AllGather`, `AllReduce`,
/// and zero-cost `LocalSlice` transitions, then verifies ordered suffix legality and unconditional
/// symbolic shard offsets.
pub fn plan_reshard(
    mesh: &DeviceMesh,
    global_shape: &[u64],
    elem_bytes: u64,
    src: &ShardingSpec,
    dst: &ShardingSpec,
) -> Result<ReshardPlan, ShardingError> {
    if elem_bytes == 0 {
        return Err(ShardingError::InvalidSpec("elem_bytes must be positive".into()));
    }
    src.validate(mesh, global_shape)?;
    dst.validate(mesh, global_shape)?;
    let orig_canon = src.canonical(mesh)?;
    let mut cur = orig_canon.clone();
    let target = dst.canonical(mesh)?;

    let introduced_unreduced: Vec<String> = target
        .unreduced
        .difference(&cur.unreduced)
        .cloned()
        .collect();
    if !introduced_unreduced.is_empty() {
        return Err(ShardingError::InvalidSpec(format!(
            "reshard cannot introduce unreduced axes {introduced_unreduced:?}"
        )));
    }

    let mut ops = Vec::new();
    let mut total_comm: u128 = 0;

    let emit = |cur: &mut ShardingSpec,
                ops: &mut Vec<CollectiveOp>,
                total_comm: &mut u128,
                op: CollectiveOp|
     -> Result<(), ShardingError> {
        *total_comm = total_comm
            .checked_add(u128::from(op.bytes_per_device()))
            .ok_or_else(|| ShardingError::InvalidSpec("total comm bytes overflow".into()))?;
        apply_collective_ordered(mesh, global_shape, cur, &op)?;
        ops.push(op);
        Ok(())
    };

    // 0. Clear obsolete `reduced` annotations first so those axes become immediately sliceable.
    let clear_reduced: Vec<String> = cur
        .reduced
        .difference(&target.reduced)
        .cloned()
        .collect();
    if !clear_reduced.is_empty() {
        emit(
            &mut cur,
            &mut ops,
            &mut total_comm,
            CollectiveOp::MarkReduced {
                axes: mesh.canonical_axis_set(clear_reduced)?,
                enabled: false,
            },
        )?;
    }

    // 1. Run exact A* shortest-path search over legal ordered-suffix collective transitions.
    let mut target_mid = target.clone();
    target_mid.reduced = cur.reduced.clone();
    let (mid_ops, mid_comm) =
        plan_reshard_astar(mesh, global_shape, elem_bytes, &cur, &target_mid)?;
    for op in mid_ops {
        apply_collective_ordered(mesh, global_shape, &mut cur, &op)?;
        ops.push(op);
    }
    total_comm = total_comm
        .checked_add(mid_comm)
        .ok_or_else(|| ShardingError::InvalidSpec("total comm bytes overflow".into()))?;

    // 2. Apply newly requested `reduced` annotations.
    let add_reduced: Vec<String> = target.reduced.difference(&cur.reduced).cloned().collect();
    if !add_reduced.is_empty() {
        emit(
            &mut cur,
            &mut ops,
            &mut total_comm,
            CollectiveOp::MarkReduced {
                axes: mesh.canonical_axis_set(add_reduced)?,
                enabled: true,
            },
        )?;
    }

    if cur != target {
        return Err(ShardingError::VerificationFailed(format!(
            "replayed sharding {cur:?} did not match target {target:?}"
        )));
    }

    // Unconditional symbolic mixed-radix offset verification for ANY mesh size.
    verify_symbolic_shard_offsets(mesh, global_shape, &orig_canon, &target, &ops)?;

    let total_comm_bytes_per_device = u64::try_from(total_comm)
        .map_err(|_| ShardingError::InvalidSpec("total comm bytes exceed u64::MAX".into()))?;
    Ok(ReshardPlan {
        ops,
        total_comm_bytes_per_device,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enumerate_coords(mesh: &DeviceMesh) -> Vec<BTreeMap<String, u64>> {
        let mut coords = vec![BTreeMap::new()];
        for (name, size) in mesh.axes() {
            let mut next = Vec::with_capacity(coords.len() * (*size as usize));
            for base in &coords {
                for r in 0..u64::from(*size) {
                    let mut c = base.clone();
                    c.insert(name.clone(), r);
                    next.push(c);
                }
            }
            coords = next;
        }
        coords
    }

    /// Differential per-rank concrete `[lo, hi)` interval replay oracle checking that every
    /// collective sequence accepted by `verify_symbolic_shard_offsets` produces exact per-device
    /// contiguous shard ranges matching `target.owned_range`.
    fn verify_concrete_shard_offsets(
        mesh: &DeviceMesh,
        global_shape: &[u64],
        src: &ShardingSpec,
        target: &ShardingSpec,
        ops: &[CollectiveOp],
    ) -> Result<(), ShardingError> {
        let coords = enumerate_coords(mesh);
        let rank = global_shape.len();
        let mut state: BTreeMap<BTreeMap<String, u64>, Vec<(u64, u64)>> = BTreeMap::new();
        for c in &coords {
            let mut ranges = Vec::with_capacity(rank);
            for d in 0..rank {
                ranges.push(src.owned_range(mesh, global_shape, d, c)?);
            }
            state.insert(c.clone(), ranges);
        }

        let split_dim_by_axis = |st: &mut BTreeMap<BTreeMap<String, u64>, Vec<(u64, u64)>>,
                                 dim: usize,
                                 axis: &str|
         -> Result<(), ShardingError> {
            let sz = u64::from(mesh.axis_size(axis).ok_or_else(|| {
                ShardingError::VerificationFailed(format!("unknown axis {axis:?}"))
            })?);
            for (c, ranges) in st.iter_mut() {
                let (lo, hi) = ranges[dim];
                let len = hi - lo;
                if !len.is_multiple_of(sz) {
                    return Err(ShardingError::VerificationFailed(format!(
                        "concrete split on dim {dim} len {len} not divisible by {axis}={sz}"
                    )));
                }
                let piece = len / sz;
                let r = c[axis];
                ranges[dim] = (lo + r * piece, lo + (r + 1) * piece);
            }
            Ok(())
        };

        let concat_dim_by_axis = |st: &mut BTreeMap<BTreeMap<String, u64>, Vec<(u64, u64)>>,
                                  dim: usize,
                                  axis: &str|
         -> Result<(), ShardingError> {
            let sz = u64::from(mesh.axis_size(axis).ok_or_else(|| {
                ShardingError::VerificationFailed(format!("unknown axis {axis:?}"))
            })?);
            let snapshot = st.clone();
            for (c, ranges) in st.iter_mut() {
                let mut probe = c.clone();
                probe.insert(axis.to_owned(), 0);
                let (lo0, mut prev_hi) = snapshot[&probe][dim];
                let piece0 = prev_hi - lo0;
                for r in 1..sz {
                    probe.insert(axis.to_owned(), r);
                    let (lo_r, hi_r) = snapshot[&probe][dim];
                    if lo_r != prev_hi || hi_r - lo_r != piece0 {
                        return Err(ShardingError::VerificationFailed(format!(
                            "non-contiguous gather along dim {dim} axis {axis:?}: [{lo0},{prev_hi}) vs [{lo_r},{hi_r})"
                        )));
                    }
                    prev_hi = hi_r;
                }
                ranges[dim] = (lo0, prev_hi);
            }
            Ok(())
        };

        for op in ops {
            match op {
                CollectiveOp::LocalSlice { axes, slice_dim }
                | CollectiveOp::ReduceScatter {
                    axes,
                    scatter_dim: slice_dim,
                    ..
                } => {
                    for a in axes {
                        split_dim_by_axis(&mut state, *slice_dim, a)?;
                    }
                }
                CollectiveOp::AllGather { axes, gather_dim, .. } => {
                    for a in axes.iter().rev() {
                        concat_dim_by_axis(&mut state, *gather_dim, a)?;
                    }
                }
                CollectiveOp::AllToAll {
                    axes,
                    concat_dim,
                    split_dim,
                    ..
                } => {
                    for a in axes.iter().rev() {
                        concat_dim_by_axis(&mut state, *concat_dim, a)?;
                    }
                    for a in axes {
                        split_dim_by_axis(&mut state, *split_dim, a)?;
                    }
                }
                CollectiveOp::AllReduce { .. } | CollectiveOp::MarkReduced { .. } => {}
            }
        }

        for c in &coords {
            let got = &state[c];
            for (d, &(lo, hi)) in got.iter().enumerate() {
                let expected = target.owned_range(mesh, global_shape, d, c)?;
                if (lo, hi) != expected {
                    return Err(ShardingError::VerificationFailed(format!(
                        "rank {c:?} dim {d} owns [{lo},{hi}), expected [{},{})",
                        expected.0, expected.1
                    )));
                }
            }
        }
        Ok(())
    }

    fn mk_spec(dims: &[&[&str]], unreduced: &[&str], reduced: &[&str]) -> ShardingSpec {
        ShardingSpec {
            dims: dims
                .iter()
                .map(|d| d.iter().map(|s| (*s).to_owned()).collect())
                .collect(),
            unreduced: unreduced.iter().map(|s| (*s).to_owned()).collect(),
            reduced: reduced.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    #[test]
    fn symbolic_verifier_matches_concrete_rank_replay_across_meshes() {
        let mesh = DeviceMesh::new(vec![
            ("dp".into(), 2),
            ("fsdp".into(), 2),
            ("tp".into(), 4),
        ])
        .unwrap();
        let cases: &[(&[u64], ShardingSpec, ShardingSpec)] = &[
            (
                &[32, 64],
                mk_spec(&[&["dp", "fsdp"], &["tp"]], &[], &[]),
                mk_spec(&[&["tp", "dp"], &["fsdp"]], &[], &[]),
            ),
            (
                &[32, 64],
                mk_spec(&[&["dp"], &[]], &["fsdp", "tp"], &[]),
                mk_spec(&[&["dp", "fsdp"], &["tp"]], &[], &[]),
            ),
            (
                &[32, 64, 16],
                mk_spec(&[&["dp"], &["fsdp"], &["tp"]], &[], &[]),
                mk_spec(&[&["tp"], &["dp"], &["fsdp"]], &[], &[]),
            ),
            (
                &[32, 64],
                mk_spec(&[&["dp", "tp"], &[]], &[], &["fsdp"]),
                mk_spec(&[&["fsdp"], &["dp"]], &[], &["tp"]),
            ),
        ];
        for (shape, src, dst) in cases {
            let plan = plan_reshard(&mesh, shape, 2, src, dst).expect("plan_reshard");
            let src_c = src.canonical(&mesh).unwrap();
            let dst_c = dst.canonical(&mesh).unwrap();
            verify_concrete_shard_offsets(&mesh, shape, &src_c, &dst_c, &plan.ops)
                .expect("concrete per-rank oracle agrees with symbolic verifier");
        }
    }
}
