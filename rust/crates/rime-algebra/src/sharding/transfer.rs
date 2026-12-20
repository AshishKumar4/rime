//! Explicit sharding transfer rules and bounds-proven singleton-group gather simplification
//! (`rime_algebra::sharding::transfer`), reusing `validate::kernel` shape rules as the single
//! source of truth.

use std::collections::BTreeSet;

use crate::validate::kernel::{broadcast_in_dim_shape, dot_shape, reduce_shape};

use super::{DeviceMesh, ShardingError, ShardingSpec};

fn to_usize_shape(shape: &[u64]) -> Result<Vec<usize>, ShardingError> {
    shape
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| ShardingError::InvalidPropagation(format!("dim {d} exceeds usize")))
        })
        .collect()
}

/// Batch and contracting dimension numbers for [`propagate_dot_general`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DotDims<'a> {
    pub lhs_batch: &'a [usize],
    pub rhs_batch: &'a [usize],
    pub lhs_contract: &'a [usize],
    pub rhs_contract: &'a [usize],
}

/// Propagates explicit sharding across an elementwise op (preserving exact ordered dim tuples).
///
/// Linear ops (`is_linear = true`, e.g. `add`, `sub`, `neg`) preserve matching `unreduced` axes;
/// nonlinear ops (`is_linear = false`, e.g. `mul`, `exp`, `silu`) reject any `unreduced` operand.
pub fn propagate_elementwise(
    mesh: &DeviceMesh,
    op_name: &str,
    is_linear: bool,
    operands: &[(&[u64], &ShardingSpec)],
) -> Result<ShardingSpec, ShardingError> {
    if operands.is_empty() {
        return Err(ShardingError::InvalidPropagation(format!(
            "{op_name} requires at least one operand"
        )));
    }
    let (shape0, spec0) = operands[0];
    spec0.validate(mesh, shape0)?;
    let canon0 = spec0.canonical(mesh)?;
    if !is_linear && !canon0.unreduced.is_empty() {
        return Err(ShardingError::NonlinearUnreduced {
            op: op_name.to_owned(),
            axes: canon0.unreduced.iter().cloned().collect(),
        });
    }
    let mut reduced = canon0.reduced.clone();
    for (idx, &(shape, spec)) in operands.iter().enumerate().skip(1) {
        if shape != shape0 {
            return Err(ShardingError::InvalidPropagation(format!(
                "{op_name} operand {idx} shape {shape:?} != {shape0:?}"
            )));
        }
        spec.validate(mesh, shape)?;
        let canon = spec.canonical(mesh)?;
        if !is_linear && !canon.unreduced.is_empty() {
            return Err(ShardingError::NonlinearUnreduced {
                op: op_name.to_owned(),
                axes: canon.unreduced.iter().cloned().collect(),
            });
        }
        if canon.dims != canon0.dims || canon.unreduced != canon0.unreduced {
            return Err(ShardingError::InvalidPropagation(format!(
                "{op_name} operand {idx} sharding {canon:?} conflicts with operand 0 {canon0:?}"
            )));
        }
        reduced = reduced.intersection(&canon.reduced).cloned().collect();
    }
    Ok(ShardingSpec {
        dims: canon0.dims,
        unreduced: canon0.unreduced,
        reduced,
    })
}

/// Propagates explicit sharding across `dot_general` without inserting hidden collectives.
///
/// Shape legality delegates to [`crate::validate::kernel::dot_shape`]. Contracting dims require
/// **exact ordered tuple equality** (`P((x, y)) != P((y, x))`) so oppositely ordered shards are
/// refused with [`ShardingError::ContractingMismatch`].
pub fn propagate_dot_general(
    mesh: &DeviceMesh,
    lhs_shape: &[u64],
    lhs: &ShardingSpec,
    rhs_shape: &[u64],
    rhs: &ShardingSpec,
    dims: DotDims<'_>,
) -> Result<(Vec<u64>, ShardingSpec), ShardingError> {
    lhs.validate(mesh, lhs_shape)?;
    rhs.validate(mesh, rhs_shape)?;
    let lc = lhs.canonical(mesh)?;
    let rc = rhs.canonical(mesh)?;
    let l_us = to_usize_shape(lhs_shape)?;
    let r_us = to_usize_shape(rhs_shape)?;
    let out_us = dot_shape(
        &l_us,
        &r_us,
        dims.lhs_batch,
        dims.rhs_batch,
        dims.lhs_contract,
        dims.rhs_contract,
    )
    .ok_or_else(|| ShardingError::InvalidPropagation("invalid dot_general shape/dimensions".into()))?;
    let out_shape: Vec<u64> = out_us.into_iter().map(|d| d as u64).collect();

    let mut lhs_used = BTreeSet::new();
    let mut rhs_used = BTreeSet::new();
    let mut out_dims: Vec<Vec<String>> = Vec::with_capacity(out_shape.len());
    let mut out_unreduced: BTreeSet<String> = BTreeSet::new();

    for (&ld, &rd) in dims.lhs_batch.iter().zip(dims.rhs_batch.iter()) {
        lhs_used.insert(ld);
        rhs_used.insert(rd);
        if lc.dims[ld] != rc.dims[rd] {
            return Err(ShardingError::InvalidPropagation(format!(
                "dot_general batch dim sharding mismatch: {:?} != {:?}",
                lc.dims[ld], rc.dims[rd]
            )));
        }
        out_dims.push(lc.dims[ld].clone());
    }

    for (&ld, &rd) in dims.lhs_contract.iter().zip(dims.rhs_contract.iter()) {
        lhs_used.insert(ld);
        rhs_used.insert(rd);
        if lc.dims[ld] != rc.dims[rd] {
            return Err(ShardingError::ContractingMismatch(format!(
                "lhs dim {ld} ({:?}) != rhs dim {rd} ({:?})",
                lc.dims[ld], rc.dims[rd]
            )));
        }
        for a in &lc.dims[ld] {
            out_unreduced.insert(a.clone());
        }
    }

    for (d, dim_axes) in lc.dims.iter().enumerate() {
        if !lhs_used.contains(&d) {
            out_dims.push(dim_axes.clone());
        }
    }
    for (d, dim_axes) in rc.dims.iter().enumerate() {
        if !rhs_used.contains(&d) {
            out_dims.push(dim_axes.clone());
        }
    }

    if !lc.unreduced.is_disjoint(&rc.unreduced) {
        return Err(ShardingError::NonlinearUnreduced {
            op: "dot_general".into(),
            axes: lc.unreduced.intersection(&rc.unreduced).cloned().collect(),
        });
    }
    out_unreduced.extend(lc.unreduced);
    out_unreduced.extend(rc.unreduced);

    let out = ShardingSpec {
        dims: out_dims,
        unreduced: out_unreduced,
        reduced: BTreeSet::new(),
    };
    out.validate(mesh, &out_shape)?;
    Ok((out_shape, out.canonical(mesh)?))
}

/// Propagates explicit sharding across `reduce_sum` using [`crate::validate::kernel::reduce_shape`].
pub fn propagate_reduce_sum(
    mesh: &DeviceMesh,
    shape: &[u64],
    spec: &ShardingSpec,
    reduce_dims: &[usize],
    keep_dims: bool,
) -> Result<(Vec<u64>, ShardingSpec), ShardingError> {
    spec.validate(mesh, shape)?;
    let canon = spec.canonical(mesh)?;
    let us_shape = to_usize_shape(shape)?;
    let reduced_out = reduce_shape(&us_shape, reduce_dims).ok_or_else(|| {
        ShardingError::InvalidPropagation(format!("invalid reduce_sum dimensions {reduce_dims:?}"))
    })?;
    let reduced_set: BTreeSet<usize> = reduce_dims.iter().copied().collect();

    let mut out_shape = Vec::with_capacity(if keep_dims { shape.len() } else { reduced_out.len() });
    let mut out_dims = Vec::with_capacity(out_shape.capacity());
    let mut out_unreduced = canon.unreduced;
    for (d, &sz) in shape.iter().enumerate() {
        if reduced_set.contains(&d) {
            for a in &canon.dims[d] {
                out_unreduced.insert(a.clone());
            }
            if keep_dims {
                out_shape.push(1);
                out_dims.push(Vec::new());
            }
        } else {
            out_shape.push(sz);
            out_dims.push(canon.dims[d].clone());
        }
    }
    let out = ShardingSpec {
        dims: out_dims,
        unreduced: out_unreduced,
        reduced: canon.reduced,
    };
    out.validate(mesh, &out_shape)?;
    Ok((out_shape, out.canonical(mesh)?))
}

/// Propagates explicit sharding across `broadcast_in_dim` using
/// [`crate::validate::kernel::broadcast_in_dim_shape`].
pub fn propagate_broadcast_in_dim(
    mesh: &DeviceMesh,
    in_shape: &[u64],
    spec: &ShardingSpec,
    out_shape: &[u64],
    broadcast_dims: &[usize],
) -> Result<ShardingSpec, ShardingError> {
    spec.validate(mesh, in_shape)?;
    let in_us = to_usize_shape(in_shape)?;
    let out_us = to_usize_shape(out_shape)?;
    broadcast_in_dim_shape(&in_us, &out_us, broadcast_dims).ok_or_else(|| {
        ShardingError::InvalidPropagation(format!(
            "invalid broadcast_in_dim {in_shape:?} -> {out_shape:?} along {broadcast_dims:?}"
        ))
    })?;
    let canon = spec.canonical(mesh)?;
    let mut out_dims = vec![Vec::new(); out_shape.len()];
    for (in_d, &out_d) in broadcast_dims.iter().enumerate() {
        if in_shape[in_d] == out_shape[out_d] {
            out_dims[out_d] = canon.dims[in_d].clone();
        }
    }
    let out = ShardingSpec {
        dims: out_dims,
        unreduced: canon.unreduced,
        reduced: canon.reduced,
    };
    out.validate(mesh, out_shape)?;
    out.canonical(mesh)
}

/// Proven out-of-bounds index semantics of a gather/take operation.
///
/// Only [`Self::PromiseInBounds`] and [`Self::Clamp`] guarantee that every gathered index on a
/// size-1 axis selects element `0`. [`Self::FillOutOfBounds`] (e.g. `jnp.take(..., mode='fill')`)
/// and [`Self::Unknown`] may substitute a fill value for out-of-range indices and MUST NOT
/// collapse to an unmasked broadcast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatherBoundsMode {
    PromiseInBounds,
    Clamp,
    FillOutOfBounds,
    Unknown,
}

/// Verified rewrite of a singleton-axis gather (`operand_shape[indexed_axis] == 1`) into a
/// zero-gather `broadcast_in_dim` over the index shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingletonGatherRewrite {
    pub out_shape: Vec<u64>,
    pub broadcast_dims: Vec<usize>,
    pub out_sharding: ShardingSpec,
}

/// Checks whether a take/gather along `indexed_axis` can soundly rewrite to `broadcast_in_dim`.
///
/// Requires `operand_shape[indexed_axis] == 1` AND `bounds_mode` in
/// `{GatherBoundsMode::PromiseInBounds, GatherBoundsMode::Clamp}` so fill-mode or unproven
/// out-of-bounds indices never silently change semantics.
pub fn simplify_singleton_group_gather(
    mesh: &DeviceMesh,
    operand_shape: &[u64],
    operand_sharding: &ShardingSpec,
    indexed_axis: usize,
    index_shape: &[u64],
    index_sharding: Option<&ShardingSpec>,
    bounds_mode: GatherBoundsMode,
) -> Result<Option<SingletonGatherRewrite>, ShardingError> {
    operand_sharding.validate(mesh, operand_shape)?;
    if let Some(idx_sh) = index_sharding {
        idx_sh.validate(mesh, index_shape)?;
        let idx_canon = idx_sh.canonical(mesh)?;
        if !idx_canon.unreduced.is_empty() {
            return Err(ShardingError::NonlinearUnreduced {
                op: "gather_indices".into(),
                axes: idx_canon.unreduced.into_iter().collect(),
            });
        }
    }
    if indexed_axis >= operand_shape.len() {
        return Err(ShardingError::InvalidPropagation(format!(
            "indexed_axis {indexed_axis} out of range for rank {}",
            operand_shape.len()
        )));
    }
    if operand_shape[indexed_axis] != 1 {
        return Ok(None);
    }
    match bounds_mode {
        GatherBoundsMode::PromiseInBounds | GatherBoundsMode::Clamp => {}
        GatherBoundsMode::FillOutOfBounds | GatherBoundsMode::Unknown => return Ok(None),
    }

    let canon = operand_sharding.canonical(mesh)?;
    let idx_dims: Vec<Vec<String>> = match index_sharding {
        Some(idx_sh) => idx_sh.canonical(mesh)?.dims,
        None => vec![Vec::new(); index_shape.len()],
    };
    // If index sharding reuses any mesh axis already bound on a surviving operand dimension,
    // unreduced set, or reduced set, a direct zero-collective broadcast cannot combine both.
    let mut op_axes: BTreeSet<&str> = BTreeSet::new();
    for (d, dim_ax) in canon.dims.iter().enumerate() {
        if d != indexed_axis {
            for a in dim_ax {
                op_axes.insert(a.as_str());
            }
        }
    }
    for a in &canon.unreduced {
        op_axes.insert(a.as_str());
    }
    for a in &canon.reduced {
        op_axes.insert(a.as_str());
    }
    if idx_dims
        .iter()
        .flatten()
        .any(|a| op_axes.contains(a.as_str()))
    {
        return Ok(None);
    }
    let mut squeezed_shape = Vec::with_capacity(operand_shape.len() - 1);
    let mut out_shape = Vec::with_capacity(operand_shape.len() - 1 + index_shape.len());
    let mut out_dims = Vec::with_capacity(operand_shape.len() - 1 + index_shape.len());
    let mut broadcast_dims = Vec::with_capacity(operand_shape.len() - 1);
    for (d, &sz) in operand_shape.iter().enumerate() {
        if d == indexed_axis {
            out_shape.extend_from_slice(index_shape);
            out_dims.extend(idx_dims.iter().cloned());
        } else {
            squeezed_shape.push(sz);
            broadcast_dims.push(out_shape.len());
            out_shape.push(sz);
            out_dims.push(canon.dims[d].clone());
        }
    }
    // Validate the resulting broadcast shape through `validate::kernel::broadcast_in_dim_shape`.
    let sq_us = to_usize_shape(&squeezed_shape)?;
    let out_us = to_usize_shape(&out_shape)?;
    broadcast_in_dim_shape(&sq_us, &out_us, &broadcast_dims).ok_or_else(|| {
        ShardingError::InvalidPropagation("singleton gather broadcast shape check failed".into())
    })?;

    let out_sharding = ShardingSpec {
        dims: out_dims,
        unreduced: canon.unreduced,
        reduced: canon.reduced,
    };
    out_sharding.validate(mesh, &out_shape)?;
    Ok(Some(SingletonGatherRewrite {
        out_shape,
        broadcast_dims,
        out_sharding: out_sharding.canonical(mesh)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::super::{CollectiveOp, DeviceMesh, ShardingError, ShardingSpec, plan_reshard};
    use super::*;

    fn spec(dims: &[&[&str]], unreduced: &[&str], reduced: &[&str]) -> ShardingSpec {
        ShardingSpec {
            dims: dims
                .iter()
                .map(|ax| ax.iter().map(|s| (*s).to_owned()).collect())
                .collect(),
            unreduced: unreduced.iter().map(|s| (*s).to_owned()).collect(),
            reduced: reduced.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    #[test]
    fn ordered_partition_tuples_preserve_ownership_and_forbid_interleaved_slice_then_gather() {
        let mesh = DeviceMesh::new(vec![("x".into(), 2), ("y".into(), 2)]).unwrap();

        // P((x, y)) -> P((y, x)) on [8]: coordinate (0, 1) changes from [2, 3) to [4, 5), so
        // plan_reshard MUST emit real collectives (never a no-op!) and verify every rank's offsets.
        let xy = spec(&[&["x", "y"]], &[], &[]);
        let yx = spec(&[&["y", "x"]], &[], &[]);
        let perm_plan = plan_reshard(&mesh, &[8], 2, &xy, &yx).unwrap();
        assert!(!perm_plan.ops.is_empty(), "P((x,y)) -> P((y,x)) cannot be a no-op");
        assert!(perm_plan.total_comm_bytes_per_device > 0);

        // Oppositely ordered contracting tuples on dot_general MUST be rejected as ContractingMismatch.
        assert!(matches!(
            propagate_dot_general(
                &mesh,
                &[8],
                &xy,
                &[8],
                &yx,
                DotDims {
                    lhs_batch: &[],
                    rhs_batch: &[],
                    lhs_contract: &[0],
                    rhs_contract: &[0],
                },
            ),
            Err(ShardingError::ContractingMismatch(_))
        ));

        // P(x) -> P(y) on [8]: MUST AllGather(x) BEFORE LocalSlice(y) so y=0 owns [0, 4) (NOT
        // interleaved [0,1,4,5]!). Concrete verifier also guarantees [lo, hi) exactness.
        let px = spec(&[&["x"]], &[], &[]);
        let py = spec(&[&["y"]], &[], &[]);
        let px_to_py = plan_reshard(&mesh, &[8], 2, &px, &py).unwrap();
        assert_eq!(
            px_to_py.ops,
            vec![
                CollectiveOp::AllGather {
                    axes: vec!["x".into()],
                    gather_dim: 0,
                    bytes_per_device: 8,
                },
                CollectiveOp::LocalSlice {
                    axes: vec!["y".into()],
                    slice_dim: 0,
                },
            ]
        );
    }

    #[test]
    fn independent_free_slice_runs_before_all_reduce_and_all_to_all_preserves_contiguity() {
        // Replicated [32, 128] BF16 partial over tp=2 going to P(dp, None) with dp=4:
        // LocalSlice(dp) runs FIRST, cutting AllReduce bytes 4x (2048 B vs 8192 B)!
        let mesh = DeviceMesh::new(vec![("dp".into(), 4), ("tp".into(), 2)]).unwrap();
        let src = spec(&[&[], &[]], &["tp"], &[]);
        let dst = spec(&[&["dp"], &[]], &[], &[]);
        let plan = plan_reshard(&mesh, &[32, 128], 2, &src, &dst).unwrap();
        assert_eq!(
            plan.ops,
            vec![
                CollectiveOp::LocalSlice {
                    axes: vec!["dp".into()],
                    slice_dim: 0,
                },
                CollectiveOp::AllReduce {
                    axes: vec!["tp".into()],
                    bytes_per_device: 2048,
                },
            ]
        );
        assert_eq!(plan.total_comm_bytes_per_device, 2048);

        // Ulysses sequence-parallel [4, 16, 8, 64] (fsdp, sp, None, None) -> (fsdp, None, sp, None)
        let sp_mesh = DeviceMesh::new(vec![("fsdp".into(), 2), ("sp".into(), 4)]).unwrap();
        let a2a = plan_reshard(
            &sp_mesh,
            &[4, 16, 8, 64],
            2,
            &spec(&[&["fsdp"], &["sp"], &[], &[]], &[], &[]),
            &spec(&[&["fsdp"], &[], &["sp"], &[]], &[], &[]),
        )
        .unwrap();
        assert_eq!(
            a2a.ops,
            vec![CollectiveOp::AllToAll {
                axes: vec!["sp".into()],
                concat_dim: 1,
                split_dim: 2,
                bytes_per_device: 6144,
            }]
        );

        // Tight [4, 4] swap ([fsdp], [sp]) -> ([sp], [fsdp]) with fsdp=4, sp=4:
        let tight = DeviceMesh::new(vec![("fsdp".into(), 4), ("sp".into(), 4)]).unwrap();
        let swap = plan_reshard(
            &tight,
            &[4, 4],
            2,
            &spec(&[&["fsdp"], &["sp"]], &[], &[]),
            &spec(&[&["sp"], &["fsdp"]], &[], &[]),
        )
        .unwrap();
        assert!(!swap.ops.is_empty());

        // Temporary ReduceScatter onto occupied dim 0 + multi-axis AllToAll:
        // x=2, y=2, [32, 128] BF16 P(x, None) unreduced={y} -> P(None, (x, y)):
        // ReduceScatter(y, 0) (2048 B -> P((x,y), None)) + AllToAll([x,y], 0->1) (1536 B)
        // = 3584 B (beating both 4096 B move-then-RS and 6144 B AllReduce!).
        let xy_mesh = DeviceMesh::new(vec![("x".into(), 2), ("y".into(), 2)]).unwrap();
        let unlock = plan_reshard(
            &xy_mesh,
            &[32, 128],
            2,
            &spec(&[&["x"], &[]], &["y"], &[]),
            &spec(&[&[], &["x", "y"]], &[], &[]),
        )
        .unwrap();
        assert_eq!(
            unlock.ops,
            vec![
                CollectiveOp::ReduceScatter {
                    axes: vec!["y".into()],
                    scatter_dim: 0,
                    bytes_per_device: 2048,
                },
                CollectiveOp::AllToAll {
                    axes: vec!["x".into(), "y".into()],
                    concat_dim: 0,
                    split_dim: 1,
                    bytes_per_device: 1536,
                },
            ]
        );
        assert_eq!(unlock.total_comm_bytes_per_device, 3584);

        // Shared AllToAll-before-peel: `P(x, None) unreduced={y} -> P(y, x)` moves `x` via
        // AllToAll(0->1) (2048 B) then ReduceScatter(y, 0) (2048 B) = 4096 B (vs 6144 B gather+slice!).
        let swap_rs = plan_reshard(
            &xy_mesh,
            &[32, 128],
            2,
            &spec(&[&["x"], &[]], &["y"], &[]),
            &spec(&[&["y"], &["x"]], &[], &[]),
        )
        .unwrap();
        assert_eq!(
            swap_rs.ops,
            vec![
                CollectiveOp::AllToAll {
                    axes: vec!["x".into()],
                    concat_dim: 0,
                    split_dim: 1,
                    bytes_per_device: 2048,
                },
                CollectiveOp::ReduceScatter {
                    axes: vec!["y".into()],
                    scatter_dim: 0,
                    bytes_per_device: 2048,
                },
            ]
        );
        assert_eq!(swap_rs.total_comm_bytes_per_device, 4096);

        // Ready ReduceScatter BEFORE independent AllToAll:
        // x=2, y=2, BF16 [32, 16, 8], P(x, None, None) unreduced={y} -> P(None, x, y):
        // Scattering y first (2048 B) halves local bytes before AllToAll(x, 0->1) (1024 B) = 3072 B!
        let indep_rs = plan_reshard(
            &xy_mesh,
            &[32, 16, 8],
            2,
            &spec(&[&["x"], &[], &[]], &["y"], &[]),
            &spec(&[&[], &["x"], &["y"]], &[], &[]),
        )
        .unwrap();
        assert_eq!(
            indep_rs.ops,
            vec![
                CollectiveOp::ReduceScatter {
                    axes: vec!["y".into()],
                    scatter_dim: 2,
                    bytes_per_device: 2048,
                },
                CollectiveOp::AllToAll {
                    axes: vec!["x".into()],
                    concat_dim: 0,
                    split_dim: 1,
                    bytes_per_device: 1024,
                },
            ]
        );
        assert_eq!(indep_rs.total_comm_bytes_per_device, 3072);

        // Exact Dijkstra beats fixed priorities:
        // (1) x=4, y=2, z=4, BF16 [32,128], P(None,None) unreduced={x,y} -> P(x,(y,z)):
        //     ReduceScatter(y,1) (4096) -> free LocalSlice(z,1) (0) -> ReduceScatter(x,0) (768) = 4864 B
        //     (beats ReduceScatter(x) first at 7168 B!).
        let xyz_mesh =
            DeviceMesh::new(vec![("x".into(), 4), ("y".into(), 2), ("z".into(), 4)]).unwrap();
        let xyz_plan = plan_reshard(
            &xyz_mesh,
            &[32, 128],
            2,
            &spec(&[&[], &[]], &["x", "y"], &[]),
            &spec(&[&["x"], &["y", "z"]], &[], &[]),
        )
        .unwrap();
        assert_eq!(xyz_plan.total_comm_bytes_per_device, 4864);

        // (2) x=2, y=2, BF16 [32,128], P((x,y),None) -> P(None,(x,y)):
        //     Single ordered-suffix AllToAll([x, y], 0 -> 1) = 1536 B (vs 4096 B peel+move!).
        let multi_a2a = plan_reshard(
            &xy_mesh,
            &[32, 128],
            2,
            &spec(&[&["x", "y"], &[]], &[], &[]),
            &spec(&[&[], &["x", "y"]], &[], &[]),
        )
        .unwrap();
        assert_eq!(
            multi_a2a.ops,
            vec![CollectiveOp::AllToAll {
                axes: vec!["x".into(), "y".into()],
                concat_dim: 0,
                split_dim: 1,
                bytes_per_device: 1536,
            }]
        );
        assert_eq!(multi_a2a.total_comm_bytes_per_device, 1536);

        // (3) 3D temporary-placement A*: BF16 [32,16,8], x=2, y=2, P(x,y,None) -> P(y,x,None):
        //     Three legal AllToAll moves via temporary dim 2 (x: 0->2, y: 1->0, x: 2->1) cost
        //     3072 B (beating 4096 B gather/move/slice!).
        let swap3d = plan_reshard(
            &xy_mesh,
            &[32, 16, 8],
            2,
            &spec(&[&["x"], &["y"], &[]], &[], &[]),
            &spec(&[&["y"], &["x"], &[]], &[], &[]),
        )
        .unwrap();
        assert_eq!(swap3d.total_comm_bytes_per_device, 3072);
        assert_eq!(swap3d.ops.len(), 3);
        assert!(swap3d
            .ops
            .iter()
            .all(|op| matches!(op, CollectiveOp::AllToAll { .. })));

        // (4) 2D tuple swap via temporary empty dim: BF16 [32,16], x=2, y=2,
        //     P((x,y),None) -> P((y,x),None): AllToAll([x,y], 0->1) (192) + AllToAll([y], 1->0)
        //     (128) + AllToAll([x], 1->0) (128) = 448 B (beating both 768 B gather-all and
        //     640 B gather+move!).
        let swap2d = plan_reshard(
            &xy_mesh,
            &[32, 16],
            2,
            &spec(&[&["x", "y"], &[]], &[], &[]),
            &spec(&[&["y", "x"], &[]], &[], &[]),
        )
        .unwrap();
        assert_eq!(swap2d.total_comm_bytes_per_device, 448);
        assert_eq!(swap2d.ops.len(), 3);
        assert!(swap2d
            .ops
            .iter()
            .all(|op| matches!(op, CollectiveOp::AllToAll { .. })));

        // (5) 2D occupied-dim temporary placement when NO dimension is empty:
        //     BF16 [32,128], x=2, y=2, P(x,y) -> P(y,x):
        //     AllToAll([x], 0->1) (1024 -> P(None,(y,x))) + AllToAll([y,x], 1->0) (1536 -> P((y,x),None))
        //     + AllToAll([x], 0->1) (1024 -> P(y,x)) = 3584 B (beating 4096 B gather/move/slice!).
        let swap2d_full = plan_reshard(
            &xy_mesh,
            &[32, 128],
            2,
            &spec(&[&["x"], &["y"]], &[], &[]),
            &spec(&[&["y"], &["x"]], &[], &[]),
        )
        .unwrap();
        assert_eq!(swap2d_full.total_comm_bytes_per_device, 3584);
        assert_eq!(swap2d_full.ops.len(), 3);
        assert!(swap2d_full
            .ops
            .iter()
            .all(|op| matches!(op, CollectiveOp::AllToAll { .. })));

        // Public `owned_range` boundary validation (rejects out-of-range dim, missing coord,
        // and coordinate >= axis size) + symbolic verification on > 256-device mesh (1024 GPUs).
        let px = spec(&[&["x"]], &[], &[]);
        let m2 = DeviceMesh::new(vec![("x".into(), 2)]).unwrap();
        assert!(px.owned_range(&m2, &[8], 1, &std::collections::BTreeMap::from([("x".into(), 0)])).is_err());
        assert!(px.owned_range(&m2, &[8], 0, &std::collections::BTreeMap::new()).is_err());
        assert!(px.owned_range(&m2, &[8], 0, &std::collections::BTreeMap::from([("x".into(), 2)])).is_err());
        assert_eq!(
            px.owned_range(&m2, &[8], 0, &std::collections::BTreeMap::from([("x".into(), 1)])).unwrap(),
            (4, 8)
        );
        let big_mesh = DeviceMesh::new(vec![("dp".into(), 64), ("tp".into(), 16)]).unwrap();
        let big_plan = plan_reshard(
            &big_mesh,
            &[1024, 1024],
            2,
            &spec(&[&["dp", "tp"], &[]], &[], &[]),
            &spec(&[&["tp", "dp"], &[]], &[], &[]),
        )
        .unwrap();
        assert!(!big_plan.ops.is_empty());
    }

    #[test]
    fn singleton_gather_requires_proven_in_bounds_or_clamped_semantics() {
        let mesh = DeviceMesh::new(vec![("fsdp".into(), 2), ("sp".into(), 4)]).unwrap();
        let op_sh = spec(&[&[], &["sp"], &[]], &[], &[]);
        let idx_sh = spec(&[&["fsdp"], &[]], &[], &[]);

        // Fill mode (jnp.take([[7]], [0, 1], axis=0, mode='fill', fill_value=0)) MUST NOT rewrite!
        assert!(
            simplify_singleton_group_gather(
                &mesh,
                &[1, 8, 64],
                &op_sh,
                0,
                &[4, 16],
                Some(&idx_sh),
                GatherBoundsMode::FillOutOfBounds,
            )
            .unwrap()
            .is_none()
        );
        assert!(
            simplify_singleton_group_gather(
                &mesh,
                &[1, 8, 64],
                &op_sh,
                0,
                &[4, 16],
                Some(&idx_sh),
                GatherBoundsMode::Unknown,
            )
            .unwrap()
            .is_none()
        );

        // Clamp and PromiseInBounds rewrite cleanly while preserving index sharding.
        for mode in [GatherBoundsMode::Clamp, GatherBoundsMode::PromiseInBounds] {
            let rw = simplify_singleton_group_gather(
                &mesh,
                &[1, 8, 64],
                &op_sh,
                0,
                &[4, 16],
                Some(&idx_sh),
                mode,
            )
            .unwrap()
            .expect("clamped/in-bounds singleton gather must simplify");
            assert_eq!(rw.out_shape, vec![4, 16, 8, 64]);
            assert_eq!(rw.broadcast_dims, vec![2, 3]);
            assert_eq!(rw.out_sharding, spec(&[&["fsdp"], &[], &["sp"], &[]], &[], &[]));
        }
    }
}
