//! PyO3 `abi3-py312` bindings for Stage 6 explicit sharding propagation, self-verified collective
//! transition planning, and singleton-group gather -> broadcast simplification
//! (`rime_algebra::sharding`).

use std::collections::BTreeSet;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rime_algebra::sharding::{
    CollectiveOp, DeviceMesh, DotDims, GatherBoundsMode, ShardingSpec, plan_reshard,
    propagate_broadcast_in_dim, propagate_dot_general, propagate_elementwise, propagate_reduce_sum,
    simplify_singleton_group_gather,
};

use crate::errors::val_err;

const ALLOWED_SPEC_KEYS: &[&str] = &["dims", "unreduced", "reduced"];

fn parse_spec(obj: &Bound<'_, PyAny>) -> PyResult<ShardingSpec> {
    let d = obj.downcast::<PyDict>()?;
    for (k, _) in d.iter() {
        let key: String = k.extract()?;
        if !ALLOWED_SPEC_KEYS.contains(&key.as_str()) {
            return Err(val_err(format!("unknown sharding spec key {key:?}")));
        }
    }
    let dims: Vec<Vec<String>> = d
        .get_item("dims")?
        .ok_or_else(|| val_err("sharding spec dict missing 'dims'"))?
        .extract()?;
    let unreduced: BTreeSet<String> = match d.get_item("unreduced")? {
        Some(v) if !v.is_none() => v.extract::<Vec<String>>()?.into_iter().collect(),
        _ => BTreeSet::new(),
    };
    let reduced: BTreeSet<String> = match d.get_item("reduced")? {
        Some(v) if !v.is_none() => v.extract::<Vec<String>>()?.into_iter().collect(),
        _ => BTreeSet::new(),
    };
    Ok(ShardingSpec {
        dims,
        unreduced,
        reduced,
    })
}

fn spec_to_py<'py>(py: Python<'py>, spec: &ShardingSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dims", spec.dims.clone())?;
    let unreduced: Vec<String> = spec.unreduced.iter().cloned().collect();
    let reduced: Vec<String> = spec.reduced.iter().cloned().collect();
    d.set_item("unreduced", unreduced)?;
    d.set_item("reduced", reduced)?;
    Ok(d)
}

#[pyfunction]
fn sharding_plan_reshard<'py>(
    py: Python<'py>,
    mesh_axes: Vec<(String, u32)>,
    global_shape: Vec<u64>,
    elem_bytes: u64,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let mesh = DeviceMesh::new(mesh_axes).map_err(val_err)?;
    let src_spec = parse_spec(src)?;
    let dst_spec = parse_spec(dst)?;
    let plan = plan_reshard(&mesh, &global_shape, elem_bytes, &src_spec, &dst_spec)
        .map_err(val_err)?;
    let ops = PyList::empty(py);
    for op in plan.ops {
        let entry = PyDict::new(py);
        match op {
            CollectiveOp::ReduceScatter {
                axes,
                scatter_dim,
                bytes_per_device,
            } => {
                entry.set_item("kind", "reduce_scatter")?;
                entry.set_item("axes", axes)?;
                entry.set_item("scatter_dim", scatter_dim)?;
                entry.set_item("bytes_per_device", bytes_per_device)?;
            }
            CollectiveOp::AllReduce {
                axes,
                bytes_per_device,
            } => {
                entry.set_item("kind", "all_reduce")?;
                entry.set_item("axes", axes)?;
                entry.set_item("bytes_per_device", bytes_per_device)?;
            }
            CollectiveOp::AllToAll {
                axes,
                concat_dim,
                split_dim,
                bytes_per_device,
            } => {
                entry.set_item("kind", "all_to_all")?;
                entry.set_item("axes", axes)?;
                entry.set_item("concat_dim", concat_dim)?;
                entry.set_item("split_dim", split_dim)?;
                entry.set_item("bytes_per_device", bytes_per_device)?;
            }
            CollectiveOp::AllGather {
                axes,
                gather_dim,
                bytes_per_device,
            } => {
                entry.set_item("kind", "all_gather")?;
                entry.set_item("axes", axes)?;
                entry.set_item("gather_dim", gather_dim)?;
                entry.set_item("bytes_per_device", bytes_per_device)?;
            }
            CollectiveOp::LocalSlice { axes, slice_dim } => {
                entry.set_item("kind", "local_slice")?;
                entry.set_item("axes", axes)?;
                entry.set_item("slice_dim", slice_dim)?;
                entry.set_item("bytes_per_device", 0u64)?;
            }
            CollectiveOp::MarkReduced { axes, enabled } => {
                entry.set_item("kind", "mark_reduced")?;
                entry.set_item("axes", axes)?;
                entry.set_item("enabled", enabled)?;
                entry.set_item("bytes_per_device", 0u64)?;
            }
        }
        ops.append(entry)?;
    }
    let out = PyDict::new(py);
    out.set_item("ops", ops)?;
    out.set_item("total_comm_bytes_per_device", plan.total_comm_bytes_per_device)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (mesh_axes, lhs_shape, lhs, rhs_shape, rhs, lhs_batch=vec![], rhs_batch=vec![], lhs_contract=vec![], rhs_contract=vec![]))]
#[allow(clippy::too_many_arguments)]
fn sharding_propagate_dot_general<'py>(
    py: Python<'py>,
    mesh_axes: Vec<(String, u32)>,
    lhs_shape: Vec<u64>,
    lhs: &Bound<'_, PyAny>,
    rhs_shape: Vec<u64>,
    rhs: &Bound<'_, PyAny>,
    lhs_batch: Vec<usize>,
    rhs_batch: Vec<usize>,
    lhs_contract: Vec<usize>,
    rhs_contract: Vec<usize>,
) -> PyResult<(Vec<u64>, Bound<'py, PyDict>)> {
    let mesh = DeviceMesh::new(mesh_axes).map_err(val_err)?;
    let lhs_spec = parse_spec(lhs)?;
    let rhs_spec = parse_spec(rhs)?;
    let (out_shape, out_spec) = propagate_dot_general(
        &mesh,
        &lhs_shape,
        &lhs_spec,
        &rhs_shape,
        &rhs_spec,
        DotDims {
            lhs_batch: &lhs_batch,
            rhs_batch: &rhs_batch,
            lhs_contract: &lhs_contract,
            rhs_contract: &rhs_contract,
        },
    )
    .map_err(val_err)?;
    Ok((out_shape, spec_to_py(py, &out_spec)?))
}

#[pyfunction]
fn sharding_propagate_elementwise<'py>(
    py: Python<'py>,
    mesh_axes: Vec<(String, u32)>,
    op_name: &str,
    is_linear: bool,
    operands: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let mesh = DeviceMesh::new(mesh_axes).map_err(val_err)?;
    let mut parsed: Vec<(Vec<u64>, ShardingSpec)> = Vec::new();
    for item in operands.try_iter()? {
        let item = item?;
        let mut elems = Vec::with_capacity(2);
        for e in item.try_iter()? {
            elems.push(e?);
        }
        if elems.len() != 2 {
            return Err(val_err(
                "elementwise operand entry must be (shape, sharding_spec)",
            ));
        }
        let shape: Vec<u64> = elems[0].extract()?;
        let spec = parse_spec(&elems[1])?;
        parsed.push((shape, spec));
    }
    let refs: Vec<(&[u64], &ShardingSpec)> =
        parsed.iter().map(|(sh, sp)| (sh.as_slice(), sp)).collect();
    let out_spec = propagate_elementwise(&mesh, op_name, is_linear, &refs).map_err(val_err)?;
    spec_to_py(py, &out_spec)
}

#[pyfunction]
#[pyo3(signature = (mesh_axes, shape, spec, reduce_dims, keep_dims=false))]
fn sharding_propagate_reduce_sum<'py>(
    py: Python<'py>,
    mesh_axes: Vec<(String, u32)>,
    shape: Vec<u64>,
    spec: &Bound<'_, PyAny>,
    reduce_dims: Vec<usize>,
    keep_dims: bool,
) -> PyResult<(Vec<u64>, Bound<'py, PyDict>)> {
    let mesh = DeviceMesh::new(mesh_axes).map_err(val_err)?;
    let parsed = parse_spec(spec)?;
    let (out_shape, out_spec) =
        propagate_reduce_sum(&mesh, &shape, &parsed, &reduce_dims, keep_dims).map_err(val_err)?;
    Ok((out_shape, spec_to_py(py, &out_spec)?))
}

#[pyfunction]
fn sharding_propagate_broadcast_in_dim<'py>(
    py: Python<'py>,
    mesh_axes: Vec<(String, u32)>,
    in_shape: Vec<u64>,
    spec: &Bound<'_, PyAny>,
    out_shape: Vec<u64>,
    broadcast_dims: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let mesh = DeviceMesh::new(mesh_axes).map_err(val_err)?;
    let parsed = parse_spec(spec)?;
    let out_spec =
        propagate_broadcast_in_dim(&mesh, &in_shape, &parsed, &out_shape, &broadcast_dims)
            .map_err(val_err)?;
    spec_to_py(py, &out_spec)
}

#[pyfunction]
#[pyo3(signature = (mesh_axes, operand_shape, operand_sharding, indexed_axis, index_shape, index_sharding=None, bounds_mode="unknown"))]
#[allow(clippy::too_many_arguments)]
fn sharding_simplify_singleton_gather<'py>(
    py: Python<'py>,
    mesh_axes: Vec<(String, u32)>,
    operand_shape: Vec<u64>,
    operand_sharding: &Bound<'_, PyAny>,
    indexed_axis: usize,
    index_shape: Vec<u64>,
    index_sharding: Option<&Bound<'_, PyAny>>,
    bounds_mode: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let mode = match bounds_mode {
        "promise_in_bounds" => GatherBoundsMode::PromiseInBounds,
        "clamp" => GatherBoundsMode::Clamp,
        "fill" | "fill_out_of_bounds" => GatherBoundsMode::FillOutOfBounds,
        "unknown" => GatherBoundsMode::Unknown,
        other => {
            return Err(val_err(format!(
                "unknown gather bounds_mode {other:?}; expected 'promise_in_bounds', 'clamp', 'fill', or 'unknown'"
            )));
        }
    };
    let mesh = DeviceMesh::new(mesh_axes).map_err(val_err)?;
    let op_spec = parse_spec(operand_sharding)?;
    let idx_spec = index_sharding.map(parse_spec).transpose()?;
    let Some(rw) = simplify_singleton_group_gather(
        &mesh,
        &operand_shape,
        &op_spec,
        indexed_axis,
        &index_shape,
        idx_spec.as_ref(),
        mode,
    )
    .map_err(val_err)?
    else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item("out_shape", rw.out_shape)?;
    d.set_item("broadcast_dims", rw.broadcast_dims)?;
    d.set_item("out_sharding", spec_to_py(py, &rw.out_sharding)?)?;
    Ok(Some(d))
}

pub(crate) fn register_sharding(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sharding_plan_reshard, m)?)?;
    m.add_function(wrap_pyfunction!(sharding_propagate_dot_general, m)?)?;
    m.add_function(wrap_pyfunction!(sharding_propagate_elementwise, m)?)?;
    m.add_function(wrap_pyfunction!(sharding_propagate_reduce_sum, m)?)?;
    m.add_function(wrap_pyfunction!(sharding_propagate_broadcast_in_dim, m)?)?;
    m.add_function(wrap_pyfunction!(sharding_simplify_singleton_gather, m)?)?;
    Ok(())
}
