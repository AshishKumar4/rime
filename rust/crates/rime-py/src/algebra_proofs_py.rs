//! PyO3 `abi3-py312` bindings for `rime_algebra::proofs` (`Apart`, `NormTrack`, `SoftmaxTrack`,
//! and range/sign/transfer proof analyzers).

use std::hash::{Hash, Hasher};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use rime_algebra::proofs::{
    self, Apart, DtypeInfo, Magnitude, NanGuardContext, NormTrack, SoftmaxTrack,
};

use crate::algebra_py::val_err;

fn parse_dtype(name: &str) -> PyResult<DtypeInfo> {
    DtypeInfo::from_name(name).ok_or_else(|| val_err(format!("unsupported dtype {name:?}")))
}

fn parse_opt_dtype(name: Option<&str>) -> PyResult<Option<DtypeInfo>> {
    match name {
        None => Ok(None),
        Some(n) => Ok(Some(parse_dtype(n)?)),
    }
}

#[pyclass(name = "Apart", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyApart {
    pub inner: Apart,
}

#[pymethods]
impl PyApart {
    #[new]
    #[pyo3(signature = (
        floor=None,
        sign=0,
        number=false,
        finite=false,
        unit_norm=false,
        dyadic_scale=false,
        nonzero_floor=None,
    ))]
    fn new(
        floor: Option<i64>,
        sign: i8,
        number: bool,
        finite: bool,
        unit_norm: bool,
        dyadic_scale: bool,
        nonzero_floor: Option<i64>,
    ) -> PyResult<Self> {
        let sign = proofs::validate_sign(sign).map_err(val_err)?;
        Ok(Self {
            inner: Apart {
                floor,
                sign,
                number,
                finite,
                unit_norm,
                dyadic_scale,
                nonzero_floor,
            },
        })
    }

    #[getter]
    fn floor(&self) -> Option<i64> {
        self.inner.floor
    }
    #[getter]
    fn sign(&self) -> i8 {
        self.inner.sign
    }
    #[getter]
    fn number(&self) -> bool {
        self.inner.number
    }
    #[getter]
    fn finite(&self) -> bool {
        self.inner.finite
    }
    #[getter]
    fn unit_norm(&self) -> bool {
        self.inner.unit_norm
    }
    #[getter]
    fn dyadic_scale(&self) -> bool {
        self.inner.dyadic_scale
    }
    #[getter]
    fn nonzero_floor(&self) -> Option<i64> {
        self.inner.nonzero_floor
    }

    #[getter]
    fn above(&self) -> Option<i64> {
        self.inner.above()
    }

    #[getter]
    fn positive(&self) -> bool {
        self.inner.positive()
    }

    #[pyo3(signature = (**kwargs))]
    fn _replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut next = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                match name.as_str() {
                    "floor" => next.floor = v.extract()?,
                    "sign" => {
                        let s: i8 = v.extract()?;
                        next.sign = proofs::validate_sign(s).map_err(val_err)?;
                    }
                    "number" => next.number = v.extract()?,
                    "finite" => next.finite = v.extract()?,
                    "unit_norm" => next.unit_norm = v.extract()?,
                    "dyadic_scale" => next.dyadic_scale = v.extract()?,
                    "nonzero_floor" => next.nonzero_floor = v.extract()?,
                    other => {
                        return Err(val_err(format!("Apart._replace got unknown field {other:?}")));
                    }
                }
            }
        }
        Ok(Self { inner: next })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyApart>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!(
            "Apart(floor={:?}, sign={}, number={}, finite={}, unit_norm={}, dyadic_scale={}, nonzero_floor={:?})",
            self.inner.floor,
            self.inner.sign,
            self.inner.number,
            self.inner.finite,
            self.inner.unit_norm,
            self.inner.dyadic_scale,
            self.inner.nonzero_floor
        )
    }
}

#[pyclass(name = "NormTrack", module = "_rime")]
pub struct PyNormTrack {
    inner: NormTrack,
}

#[pymethods]
impl PyNormTrack {
    #[new]
    fn new() -> Self {
        Self {
            inner: NormTrack::default(),
        }
    }

    fn record_lossless_cast(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_lossless_cast(src, out).map_err(val_err)
    }

    fn record_square(
        &mut self,
        src: usize,
        out: usize,
        minexp: i64,
        src_finite: bool,
    ) -> PyResult<()> {
        self.inner
            .record_square(src, out, minexp, src_finite)
            .map_err(val_err)
    }

    fn record_reduce_sum(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: Vec<usize>,
        out_minexp: i64,
    ) -> PyResult<()> {
        self.inner
            .record_reduce_sum(src, out, in_rank, &axes, out_minexp)
            .map_err(val_err)
    }

    #[pyo3(signature = (src, out, in_shape, out_shape, broadcast_dims=None))]
    fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: Vec<i64>,
        out_shape: Vec<i64>,
        broadcast_dims: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.inner
            .propagate_layout(
                src,
                out,
                &in_shape,
                &out_shape,
                broadcast_dims.as_deref(),
            )
            .map_err(val_err)
    }

    fn record_add_or_max(
        &mut self,
        is_max: bool,
        cand: usize,
        other_apart: PyRef<'_, PyApart>,
        out: usize,
    ) -> PyResult<()> {
        self.inner
            .record_add_or_max(is_max, cand, other_apart.inner, out)
            .map_err(val_err)
    }

    fn record_root(&mut self, is_rsqrt: bool, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_root(is_rsqrt, src, out).map_err(val_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_unit_scale(
        &self,
        is_mul: bool,
        scaled: usize,
        scaled_shape: Vec<i64>,
        scaled_finite: bool,
        divisor: usize,
        out_shape: Vec<i64>,
        out_dtype: &str,
    ) -> PyResult<Option<(Magnitude, PyApart)>> {
        let dt = parse_dtype(out_dtype)?;
        Ok(self
            .inner
            .check_unit_scale(
                is_mul,
                scaled,
                &scaled_shape,
                scaled_finite,
                divisor,
                &out_shape,
                dt,
            )
            .map(|(m, a)| (m, PyApart { inner: a })))
    }

    fn child(&self, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.child(&pairs).map_err(val_err)?,
        })
    }
}

#[pyclass(name = "SoftmaxTrack", module = "_rime")]
pub struct PySoftmaxTrack {
    inner: SoftmaxTrack,
}

#[pymethods]
impl PySoftmaxTrack {
    #[new]
    fn new() -> Self {
        Self {
            inner: SoftmaxTrack::default(),
        }
    }

    fn mark_neg_inf(&mut self, var: usize) -> PyResult<()> {
        self.inner.mark_neg_inf(var).map_err(val_err)
    }

    fn is_neg_inf(&self, var: usize) -> bool {
        self.inner.is_neg_inf(var)
    }

    fn mark_zero(&mut self, var: usize) -> PyResult<()> {
        self.inner.mark_zero(var).map_err(val_err)
    }

    fn is_zero(&self, var: usize) -> bool {
        self.inner.is_zero(var)
    }

    fn record_select_zero(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_select_zero(src, out).map_err(val_err)
    }

    fn passthrough(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.passthrough(src, out).map_err(val_err)
    }

    fn record_reduce_max(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: Vec<usize>,
    ) -> PyResult<()> {
        self.inner
            .record_reduce_max(src, out, in_rank, &axes)
            .map_err(val_err)
    }

    fn record_max_with_neg_inf(&mut self, cand: usize, out: usize) -> PyResult<()> {
        self.inner
            .record_max_with_neg_inf(cand, out)
            .map_err(val_err)
    }

    #[pyo3(signature = (src, out, in_shape, out_shape, broadcast_dims=None))]
    fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: Vec<i64>,
        out_shape: Vec<i64>,
        broadcast_dims: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.inner
            .propagate_layout(
                src,
                out,
                &in_shape,
                &out_shape,
                broadcast_dims.as_deref(),
            )
            .map_err(val_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_sub(
        &mut self,
        left: usize,
        left_shape: Vec<i64>,
        right: usize,
        out: usize,
        out_shape: Vec<i64>,
        out_dtype: &str,
        bound: Option<Magnitude>,
        proved: PyRef<'_, PyApart>,
    ) -> PyResult<(Option<Magnitude>, PyApart)> {
        let dt = parse_dtype(out_dtype)?;
        let (b, a) = self
            .inner
            .step_sub(
                left,
                &left_shape,
                right,
                out,
                &out_shape,
                dt,
                bound,
                proved.inner,
            )
            .map_err(val_err)?;
        Ok((b, PyApart { inner: a }))
    }

    fn record_exp(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_exp(src, out).map_err(val_err)
    }

    fn step_reduce_sum(
        &self,
        src: usize,
        axes: Vec<usize>,
        out_dtype: &str,
        bound: Option<Magnitude>,
        proved: PyRef<'_, PyApart>,
    ) -> PyResult<(Option<Magnitude>, PyApart)> {
        let dt = parse_dtype(out_dtype)?;
        let (b, a) = self
            .inner
            .step_reduce_sum(src, &axes, dt, bound, proved.inner);
        Ok((b, PyApart { inner: a }))
    }

    fn child(&self, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.child(&pairs).map_err(val_err)?,
        })
    }
}

#[pyfunction]
fn algebra_log2_ceil(value: f64) -> PyResult<Magnitude> {
    proofs::log2_ceil_checked(value).map_err(val_err)
}

#[pyfunction]
fn algebra_floor_log2(value: f64) -> PyResult<i64> {
    proofs::floor_log2_checked(value).map_err(val_err)
}

#[pyfunction]
fn algebra_count_log2_ceil(n: u64) -> i64 {
    proofs::count_log2_ceil(n)
}

#[pyfunction]
fn algebra_within(bound: Option<Magnitude>, dtype: &str) -> PyResult<bool> {
    let dt = parse_dtype(dtype)?;
    Ok(proofs::within(bound, &dt))
}

#[pyfunction]
#[pyo3(signature = (apart, dtype=None))]
fn algebra_held_apart(apart: PyRef<'_, PyApart>, dtype: Option<&str>) -> PyResult<PyApart> {
    let dt = parse_opt_dtype(dtype)?;
    Ok(PyApart {
        inner: proofs::held_apart(apart.inner, dt),
    })
}

#[pyfunction]
fn algebra_declared_interval_apart(low: f64, high: f64) -> PyApart {
    PyApart {
        inner: proofs::declared_interval_apart(low, high),
    }
}

#[pyfunction]
fn algebra_constant_float_apart(values: Vec<f64>, is_scalar_f32: bool) -> PyApart {
    PyApart {
        inner: proofs::constant_float_apart(&values, is_scalar_f32),
    }
}

#[pyfunction]
fn algebra_side_matches(
    held: PyRef<'_, PyApart>,
    bound: Option<Magnitude>,
    side: i8,
) -> bool {
    proofs::side_matches(held.inner, bound, side)
}

#[pyfunction]
fn algebra_shared_sign(
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
) -> PyResult<i8> {
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    proofs::shared_sign_checked(&ops, &bounds).map_err(val_err)
}

#[pyfunction]
fn algebra_keeps_sign(given: &str, made: &str) -> PyResult<bool> {
    let g = parse_dtype(given)?;
    let m = parse_dtype(made)?;
    Ok(proofs::keeps_sign(&g, &m))
}

#[pyfunction]
fn algebra_lossless_float_cast(given: &str, made: &str) -> PyResult<bool> {
    let g = parse_dtype(given)?;
    let m = parse_dtype(made)?;
    Ok(g.lossless_float_in(&m))
}

#[pyfunction]
fn algebra_extremes(
    name: &str,
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
) -> PyResult<PyApart> {
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let inner = proofs::extremes_checked(name, &ops, &bounds).map_err(val_err)?;
    Ok(PyApart { inner })
}

#[pyfunction]
fn algebra_transcendental_apart(
    name: &str,
    first: PyRef<'_, PyApart>,
    bound: Option<Magnitude>,
) -> PyApart {
    PyApart {
        inner: proofs::transcendental_apart(name, first.inner, bound),
    }
}

#[pyfunction]
fn algebra_power_apart(
    power: i64,
    operand: PyRef<'_, PyApart>,
    bound: Option<Magnitude>,
    dtype: &str,
) -> PyResult<PyApart> {
    let dt = parse_dtype(dtype)?;
    Ok(PyApart {
        inner: proofs::power_apart(power, operand.inner, bound, &dt),
    })
}

#[pyfunction]
#[pyo3(signature = (name, operands, apart, dtype, int_power=None))]
fn algebra_apart_bound(
    name: &str,
    operands: Vec<Option<Magnitude>>,
    apart: Vec<PyRef<'_, PyApart>>,
    dtype: &str,
    int_power: Option<i64>,
) -> PyResult<Option<Magnitude>> {
    let dt = parse_dtype(dtype)?;
    let ops: Vec<Apart> = apart.iter().map(|a| a.inner).collect();
    proofs::apart_bound_checked(name, &operands, &ops, &dt, int_power).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (operands, bounds, dtype=None, keep_unit=false))]
fn algebra_concat_facts(
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
    dtype: Option<&str>,
    keep_unit: bool,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    if operands.len() != bounds.len() {
        return Err(val_err("operands and bounds must have the same length"));
    }
    let dt = parse_opt_dtype(dtype)?;
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let (b, a) = proofs::concat_facts(&ops, &bounds, dt, keep_unit);
    Ok((b, PyApart { inner: a }))
}

#[pyfunction]
fn algebra_reshape_kept(
    kept: Vec<Option<usize>>,
    in_shape: Vec<i64>,
    out_shape: Vec<i64>,
) -> PyResult<Option<Vec<Option<usize>>>> {
    proofs::reshape_kept_checked(&kept, &in_shape, &out_shape).map_err(val_err)
}

#[pyfunction]
fn algebra_broadcast_kept(
    kept: Vec<Option<usize>>,
    in_shape: Vec<i64>,
    out_shape: Vec<i64>,
    dims: Vec<usize>,
) -> PyResult<Vec<Option<usize>>> {
    proofs::broadcast_kept_checked(&kept, &in_shape, &out_shape, &dims).map_err(val_err)
}

#[pyfunction]
fn algebra_aligned_unit_axes(kept: Vec<Option<usize>>, rank: usize) -> bool {
    proofs::aligned_unit_axes(&kept, rank)
}

#[pyfunction]
#[pyo3(signature = (
    name,
    out_dtype,
    operands,
    bounds,
    src_dtype=None,
    any_complex_input=false,
    reduced_count=None,
    int_power=None,
    dot_contracted_len=None,
    dot_slack=None,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_transfer_equation_proof(
    name: &str,
    out_dtype: &str,
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
    src_dtype: Option<&str>,
    any_complex_input: bool,
    reduced_count: Option<u64>,
    int_power: Option<i64>,
    dot_contracted_len: Option<u64>,
    dot_slack: Option<i64>,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let out_dt = parse_dtype(out_dtype)?;
    let src_dt = parse_opt_dtype(src_dtype)?;
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let (b, a) = proofs::transfer_equation_proof(
        name,
        out_dt,
        src_dt,
        any_complex_input,
        &ops,
        &bounds,
        reduced_count,
        int_power,
        dot_contracted_len,
        dot_slack,
    )
    .map_err(val_err)?;
    Ok((b, PyApart { inner: a }))
}

type PyNanGuardTuple<'a> = (
    PyRef<'a, PyApart>,
    Option<Magnitude>,
    PyRef<'a, PyApart>,
    Option<Magnitude>,
    bool,
);

#[pyfunction]
#[pyo3(signature = (
    op_tag,
    bound,
    proved,
    out_dtype=None,
    src_apart=None,
    select_false_apart=None,
    nan_guard=None,
    src_is_logistic=false,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_refine_equation_proof(
    op_tag: u8,
    bound: Option<Magnitude>,
    proved: PyRef<'_, PyApart>,
    out_dtype: Option<&str>,
    src_apart: Option<PyRef<'_, PyApart>>,
    select_false_apart: Option<PyRef<'_, PyApart>>,
    nan_guard: Option<PyNanGuardTuple<'_>>,
    src_is_logistic: bool,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let op = proofs::RefineProofOp::from_tag(op_tag).map_err(val_err)?;
    let out_dt = parse_opt_dtype(out_dtype)?;
    let ng = nan_guard.map(
        |(left_a, left_b, right_a, right_b, true_matches)| NanGuardContext {
            left_apart: left_a.inner,
            left_bound: left_b,
            right_apart: right_a.inner,
            right_bound: right_b,
            true_matches_sub_operand_or_sum: true_matches,
        },
    );
    let (b, a) = proofs::refine_equation_proof(
        op,
        out_dt,
        src_apart.map(|a| a.inner),
        select_false_apart.map(|a| a.inner),
        bound,
        proved.inner,
        ng,
        src_is_logistic,
    );
    Ok((b, PyApart { inner: a }))
}

#[pyfunction]
#[pyo3(signature = (op_tag, out_dtype, out_rank, operands, bounds, concat_dim=None))]
fn algebra_transfer_nonlang_proof(
    op_tag: u8,
    out_dtype: Option<&str>,
    out_rank: usize,
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
    concat_dim: Option<usize>,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let op = proofs::NonLangProofOp::from_tag(op_tag).map_err(val_err)?;
    let dt = parse_opt_dtype(out_dtype)?;
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let (b, a) = proofs::transfer_nonlang_proof(op, dt, out_rank, concat_dim, &ops, &bounds)
        .map_err(val_err)?;
    Ok((b, PyApart { inner: a }))
}

#[pyfunction]
fn algebra_merge_proven(
    out_dtype: &str,
    local_bound: Option<Magnitude>,
    local_apart: PyRef<'_, PyApart>,
    ext_bound: Option<Magnitude>,
    ext_raw_apart: PyRef<'_, PyApart>,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let out_dt = parse_dtype(out_dtype)?;
    let (b, a) = proofs::merge_proven(
        out_dt,
        local_bound,
        local_apart.inner,
        ext_bound,
        ext_raw_apart.inner,
    );
    Ok((b, PyApart { inner: a }))
}

pub fn register_algebra_proofs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ALGEBRA_NOTHING", proofs::NOTHING)?;
    m.add("ALGEBRA_UNIT", proofs::UNIT)?;
    m.add("ALGEBRA_NOWHERE", PyApart { inner: proofs::NOWHERE })?;
    m.add("ALGEBRA_WHOLE", PyApart { inner: proofs::WHOLE })?;
    m.add_class::<PyApart>()?;
    m.add_class::<PyNormTrack>()?;
    m.add_class::<PySoftmaxTrack>()?;
    m.add_function(wrap_pyfunction!(algebra_log2_ceil, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_floor_log2, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_count_log2_ceil, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_within, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_held_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_declared_interval_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_constant_float_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_side_matches, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_shared_sign, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_keeps_sign, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_lossless_float_cast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_extremes, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_transcendental_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_power_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_apart_bound, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_concat_facts, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_reshape_kept, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_broadcast_kept, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_aligned_unit_axes, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_transfer_equation_proof, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_transfer_nonlang_proof, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_refine_equation_proof, m)?)?;
    m.add("NONLANG_OP_SLICE", proofs::NonLangProofOp::Slice as u8)?;
    m.add(
        "NONLANG_OP_DYNAMIC_SLICE",
        proofs::NonLangProofOp::DynamicSlice as u8,
    )?;
    m.add(
        "NONLANG_OP_STOP_GRADIENT",
        proofs::NonLangProofOp::StopGradient as u8,
    )?;
    m.add(
        "NONLANG_OP_CONCATENATE",
        proofs::NonLangProofOp::Concatenate as u8,
    )?;
    m.add("REFINE_OP_OTHER", proofs::RefineProofOp::Other as u8)?;
    m.add(
        "REFINE_OP_CONVERT",
        proofs::RefineProofOp::ConvertElementType as u8,
    )?;
    m.add("REFINE_OP_SELECT_N", proofs::RefineProofOp::SelectN as u8)?;
    m.add("REFINE_OP_LOG", proofs::RefineProofOp::Log as u8)?;
    m.add_function(wrap_pyfunction!(algebra_merge_proven, m)?)?;
    Ok(())
}
