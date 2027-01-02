//! PyO3 `abi3-py312` bindings for `rime-facts`: unified `TargetCatalog`, `nvgpu-lean`
//! reconciler, native Rust `Work`/`Chain`/`Rates`/`UnitSeconds`/`Serial`/`Multiprocessor` types,
//! and the single shared hardware pricing engine.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyMapping, PyTuple};

use rime_facts::bounds::{
    select_candidates, CandidateSelection, FitConfig, ResidualCalibrator, ResidualCell,
    ResidualEstimate, ResidualObservation, SkuBounds, WorkloadDemands,
};
use rime_facts::catalog::{
    self, Architecture, ArchitectureRates, CatalogTarget, Clocked, Control, FactProvenance,
    IsaLegality, Measured, Multiprocessor, ProvenanceDep, RegisterRaises, SETMAXNREG, TargetSpec,
};
use rime_facts::{Provenance, ProvenanceKind, UnitKind};

type PyProvenanceRow = (String, String, String, String, String);
use rime_facts::gbdt::{
    self, GbdtConfig, GbdtEnsemble, GbdtMember, LaunchFeatureInput, RegressionTree, TreeNode,
};
use rime_facts::held_out::{self, HeldOutReport};
use rime_facts::nvgpu_lean;
use rime_facts::op_work::{self, DotArithmeticSpec, FormsTable, OpWorkRequest};
use rime_facts::work::{
    self, Chain, FusedSchedule, KernelFormsKind, PricedTarget, Rate, Rates, Serial, UnitSeconds,
    WalkSchedule, Work,
};
use crate::errors::val_err;
use crate::online_cal_py::PyNodeSiliconProfile;

struct ArgReader<'a, 'py> {
    cls_name: &'static str,
    args: &'a Bound<'py, PyTuple>,
    kwargs: Option<&'a Bound<'py, PyDict>>,
    seen: usize,
    used_kw: usize,
}

impl<'a, 'py> ArgReader<'a, 'py> {
    fn new(
        cls_name: &'static str,
        args: &'a Bound<'py, PyTuple>,
        kwargs: Option<&'a Bound<'py, PyDict>>,
        max_pos: usize,
    ) -> PyResult<Self> {
        if args.len() > max_pos {
            return Err(PyTypeError::new_err(format!(
                "{cls_name}() takes at most {max_pos} positional arguments ({} given)",
                args.len()
            )));
        }
        Ok(Self {
            cls_name,
            args,
            kwargs,
            seen: 0,
            used_kw: 0,
        })
    }

    fn next_raw(&mut self, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let idx = self.seen;
        self.seen += 1;
        let pos_val = if idx < self.args.len() {
            Some(self.args.get_item(idx)?)
        } else {
            None
        };
        let kw_val = match self.kwargs {
            Some(kw) => kw.get_item(name)?,
            None => None,
        };
        if pos_val.is_some() && kw_val.is_some() {
            return Err(PyTypeError::new_err(format!(
                "{}() got multiple values for argument {name:?}",
                self.cls_name
            )));
        }
        if kw_val.is_some() {
            self.used_kw += 1;
            Ok(kw_val)
        } else {
            Ok(pos_val)
        }
    }

    fn next_or<T: FromPyObject<'py>>(&mut self, name: &str, default: T) -> PyResult<T> {
        match self.next_raw(name)? {
            Some(v) => v.extract(),
            None => Ok(default),
        }
    }

    fn finish(self, allowed: &[&str]) -> PyResult<()> {
        if let Some(kw) = self.kwargs
            && kw.len() != self.used_kw
        {
            for (k, _) in kw.iter() {
                let name: String = k.extract()?;
                if !allowed.contains(&name.as_str()) {
                    return Err(PyTypeError::new_err(format!(
                        "{}() got an unexpected keyword argument {name:?}",
                        self.cls_name
                    )));
                }
            }
        }
        Ok(())
    }
}

fn extract_rate_map(obj: &Bound<'_, PyAny>) -> PyResult<BTreeMap<String, i64>> {
    let mut out = BTreeMap::new();
    for pair in obj.call_method0("items")?.try_iter()? {
        let (k, v): (String, i64) = pair?.extract()?;
        out.insert(k, v);
    }
    Ok(out)
}

fn read_named_field<'py, T: FromPyObject<'py>>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        match dict.get_item(name)? {
            Some(val) => val.extract(),
            None => Err(PyValueError::new_err(format!("missing field {name:?}"))),
        }
    } else {
        obj.getattr(name)?.extract()
    }
}

fn reject_py_bool(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<()> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "field {field:?} expects a numeric value, not bool"
        )));
    }
    Ok(())
}

fn extract_strict_f64(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    reject_py_bool(obj, field)?;
    obj.extract()
}

trait StrictLeafField<'py>: Sized {
    fn extract_strict_leaf(obj: &Bound<'py, PyAny>, field: &str) -> PyResult<Self>;
}

impl<'py> StrictLeafField<'py> for bool {
    fn extract_strict_leaf(obj: &Bound<'py, PyAny>, _field: &str) -> PyResult<Self> {
        obj.extract()
    }
}

impl<'py> StrictLeafField<'py> for Option<f64> {
    fn extract_strict_leaf(obj: &Bound<'py, PyAny>, field: &str) -> PyResult<Self> {
        if obj.is_none() {
            return Ok(None);
        }
        Ok(Some(extract_strict_f64(obj, field)?))
    }
}

impl<'py> StrictLeafField<'py> for Option<(f64, f64)> {
    fn extract_strict_leaf(obj: &Bound<'py, PyAny>, field: &str) -> PyResult<Self> {
        if obj.is_none() {
            return Ok(None);
        }
        let (a, b): (Bound<'py, PyAny>, Bound<'py, PyAny>) = obj.extract()?;
        Ok(Some((
            extract_strict_f64(&a, field)?,
            extract_strict_f64(&b, field)?,
        )))
    }
}

fn read_optional_named_field<'py, T: StrictLeafField<'py> + Default>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        match dict.get_item(name)? {
            Some(val) => T::extract_strict_leaf(&val, name),
            None => Ok(T::default()),
        }
    } else {
        T::extract_strict_leaf(&obj.getattr(name)?, name)
    }
}

fn read_optional_attr_field<'py, T: StrictLeafField<'py> + Default>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        match dict.get_item(name)? {
            Some(val) => T::extract_strict_leaf(&val, name),
            None => Ok(T::default()),
        }
    } else if obj.hasattr(name)? {
        T::extract_strict_leaf(&obj.getattr(name)?, name)
    } else {
        Ok(T::default())
    }
}

fn check_allowed_dict_keys(obj: &Bound<'_, PyAny>, allowed: &[&str], kind: &str) -> PyResult<()> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        for (k, _) in dict.iter() {
            let name: String = k.extract()?;
            if !allowed.contains(&name.as_str()) {
                return Err(PyTypeError::new_err(format!(
                    "{kind} got unexpected field {name:?}"
                )));
            }
        }
    }
    Ok(())
}

fn extract_named_map<T>(
    obj: Option<&Bound<'_, PyAny>>,
    parse: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<BTreeMap<String, T>> {
    let mut out = BTreeMap::new();
    let Some(mapping) = obj else {
        return Ok(out);
    };
    for pair in mapping.call_method0("items")?.try_iter()? {
        let (k, v): (String, Bound<'_, PyAny>) = pair?.extract()?;
        out.insert(k, parse(&v)?);
    }
    Ok(out)
}

macro_rules! define_named_py_codec {
    (
        $ty:ident, $label:expr, $to_dict:ident, $extract:ident,
        [ $($field:ident),+ $(,)? ]
        $(, optional: [ $($opt_field:ident),+ $(,)? ] )?
    ) => {
        fn $to_dict<'py>(py: Python<'py>, value: &$ty) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            $( d.set_item(stringify!($field), value.$field)?; )+
            $( $( d.set_item(stringify!($opt_field), value.$opt_field)?; )+ )?
            Ok(d)
        }

        fn $extract(obj: &Bound<'_, PyAny>) -> PyResult<$ty> {
            const ALLOWED: &[&str] = &[
                $( stringify!($field), )+
                $( $( stringify!($opt_field), )+ )?
            ];
            check_allowed_dict_keys(obj, ALLOWED, $label)?;
            Ok($ty {
                $( $field: read_optional_named_field(obj, stringify!($field))?, )+
                $( $( $opt_field: read_optional_attr_field(obj, stringify!($opt_field))?, )+ )?
            })
        }
    };
}

define_named_py_codec!(
    Measured,
    "Measured",
    measured_to_pydict,
    extract_measured,
    [
        fixed,
        bytes_per_second,
        launch,
        handoff,
        loaded_clock,
        l2_bytes_per_second,
        copy,
        summed_walks,
    ]
);

define_named_py_codec!(
    Clocked,
    "Clocked",
    clocked_to_pydict,
    extract_clocked,
    [
        step,
        kernel_step,
        product,
        barrier,
        copy,
        mma,
        fence,
        store,
        store_reduce,
        gather,
    ],
    optional: [tmem_load]
);

/// A supplied rate: positive (`inf` where unlimited), or a `ValueError` naming it.
fn rate_of(name: &str, value: f64) -> PyResult<Rate> {
    Rate::new(value)
        .ok_or_else(|| PyValueError::new_err(format!("the {name} rate {value} is not positive")))
}

/// A supplied rate where stated (`rate_of`).
fn stated_rate(name: &str, value: Option<f64>) -> PyResult<Option<Rate>> {
    value.map(|v| rate_of(name, v)).transpose()
}

fn hash_f64(h: &mut impl Hasher, v: f64) {
    let bits = if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
    bits.hash(h);
}

fn hash_opt_f64(h: &mut impl Hasher, v: Option<f64>) {
    match v {
        None => 0u8.hash(h),
        Some(x) => {
            1u8.hash(h);
            hash_f64(h, x);
        }
    }
}

fn hash_chain(h: &mut impl Hasher, c: &Chain) {
    hash_f64(h, c.span);
    hash_f64(h, c.products);
    hash_f64(h, c.columns);
    hash_f64(h, c.mma_products);
    hash_f64(h, c.mma_columns);
    hash_f64(h, c.fences);
    hash_f64(h, c.fence_bytes);
    hash_f64(h, c.barriers);
    hash_f64(h, c.copies);
    hash_f64(h, c.copy_bytes);
    hash_f64(h, c.whole_copies);
    hash_f64(h, c.whole_copy_bytes);
    hash_f64(h, c.stores);
    hash_f64(h, c.store_bytes);
    hash_f64(h, c.reduced_stores);
    hash_f64(h, c.reduced_store_bytes);
    hash_f64(h, c.exposed);
    hash_f64(h, c.seconds);
    c.stages.hash(h);
}

fn parse_forms_kind(kind: Option<&str>) -> PyResult<KernelFormsKind> {
    match kind {
        None => Ok(KernelFormsKind::None),
        Some("approximate") => Ok(KernelFormsKind::Approximate),
        Some("accurate") => Ok(KernelFormsKind::Accurate),
        Some(other) => Err(val_err(format!("unknown kernel forms kind {other:?}"))),
    }
}

#[pyclass(name = "RegisterRaises", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyRegisterRaises {
    pub inner: RegisterRaises,
}

#[pymethods]
impl PyRegisterRaises {
    #[new]
    fn new(lowest: i64, highest: i64, step: i64) -> Self {
        Self {
            inner: RegisterRaises {
                lowest,
                highest,
                step,
            },
        }
    }

    #[getter]
    fn lowest(&self) -> i64 {
        self.inner.lowest
    }
    #[getter]
    fn highest(&self) -> i64 {
        self.inner.highest
    }
    #[getter]
    fn step(&self) -> i64 {
        self.inner.step
    }

    fn below(&self, registers: i64) -> i64 {
        self.inner.below(registers)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyRegisterRaises>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!(
            "RegisterRaises(lowest={}, highest={}, step={})",
            self.inner.lowest, self.inner.highest, self.inner.step
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyRegisterRaises>();
        let args = (self.inner.lowest, self.inner.highest, self.inner.step);
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "Control", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyControl {
    pub inner: Control,
}

#[pymethods]
impl PyControl {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        wait: f64,
        turn: f64,
        arrival: f64,
        retire: f64,
        product: f64,
        descriptor: f64,
        advance: f64,
        wide: f64,
        load_coordinates: f64,
        commit: f64,
        trip: f64,
    ) -> Self {
        Self {
            inner: Control {
                wait,
                turn,
                arrival,
                retire,
                product,
                descriptor,
                advance,
                wide,
                load_coordinates,
                commit,
                trip,
            },
        }
    }

    #[getter]
    fn wait(&self) -> f64 { self.inner.wait }
    #[getter]
    fn turn(&self) -> f64 { self.inner.turn }
    #[getter]
    fn arrival(&self) -> f64 { self.inner.arrival }
    #[getter]
    fn retire(&self) -> f64 { self.inner.retire }
    #[getter]
    fn product(&self) -> f64 { self.inner.product }
    #[getter]
    fn descriptor(&self) -> f64 { self.inner.descriptor }
    #[getter]
    fn advance(&self) -> f64 { self.inner.advance }
    #[getter]
    fn wide(&self) -> f64 { self.inner.wide }
    #[getter]
    fn load_coordinates(&self) -> f64 { self.inner.load_coordinates }
    #[getter]
    fn commit(&self) -> f64 { self.inner.commit }
    #[getter]
    fn trip(&self) -> f64 { self.inner.trip }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyControl>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for v in [
            self.inner.wait,
            self.inner.turn,
            self.inner.arrival,
            self.inner.retire,
            self.inner.product,
            self.inner.descriptor,
            self.inner.advance,
            self.inner.wide,
            self.inner.load_coordinates,
            self.inner.commit,
            self.inner.trip,
        ] {
            hash_f64(&mut h, v);
        }
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyControl>();
        let c = self.inner;
        let args = (
            c.wait,
            c.turn,
            c.arrival,
            c.retire,
            c.product,
            c.descriptor,
            c.advance,
            c.wide,
            c.load_coordinates,
            c.commit,
            c.trip,
        );
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "Multiprocessor", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyMultiprocessor {
    pub inner: Multiprocessor,
}

#[pymethods]
impl PyMultiprocessor {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        resident_threads=1536,
        resident_blocks=16,
        registers=65536,
        thread_registers=255,
        block_registers=65536,
        block_threads=1024,
        block_shared=49152,
        warp_threads=32,
        register_step=8,
        reserved_shared=1024,
        shared_bytes_per_clock=128,
        issue_per_clock=128,
        issue_interval=None,
        resident_issue_share=1.0,
        register_raises=Some(PyRegisterRaises { inner: SETMAXNREG })
    ))]
    fn new(
        resident_threads: i64,
        resident_blocks: i64,
        registers: i64,
        thread_registers: i64,
        block_registers: i64,
        block_threads: i64,
        block_shared: i64,
        warp_threads: i64,
        register_step: i64,
        reserved_shared: i64,
        shared_bytes_per_clock: i64,
        issue_per_clock: i64,
        issue_interval: Option<f64>,
        resident_issue_share: f64,
        register_raises: Option<PyRegisterRaises>,
    ) -> Self {
        Self {
            inner: Multiprocessor {
                resident_threads,
                resident_blocks,
                registers,
                thread_registers,
                block_registers,
                block_threads,
                block_shared,
                warp_threads,
                register_step,
                reserved_shared,
                shared_bytes_per_clock,
                issue_per_clock,
                issue_interval,
                resident_issue_share,
                register_raises: register_raises.map(|r| r.inner),
            },
        }
    }

    #[getter] fn resident_threads(&self) -> i64 { self.inner.resident_threads }
    #[getter] fn resident_blocks(&self) -> i64 { self.inner.resident_blocks }
    #[getter] fn registers(&self) -> i64 { self.inner.registers }
    #[getter] fn thread_registers(&self) -> i64 { self.inner.thread_registers }
    #[getter] fn block_registers(&self) -> i64 { self.inner.block_registers }
    #[getter] fn block_threads(&self) -> i64 { self.inner.block_threads }
    #[getter] fn block_shared(&self) -> i64 { self.inner.block_shared }
    #[getter] fn warp_threads(&self) -> i64 { self.inner.warp_threads }
    #[getter] fn register_step(&self) -> i64 { self.inner.register_step }
    #[getter] fn reserved_shared(&self) -> i64 { self.inner.reserved_shared }
    #[getter] fn shared_bytes_per_clock(&self) -> i64 { self.inner.shared_bytes_per_clock }
    #[getter] fn issue_per_clock(&self) -> i64 { self.inner.issue_per_clock }
    #[getter] fn issue_interval(&self) -> Option<f64> { self.inner.issue_interval }
    #[getter] fn resident_issue_share(&self) -> f64 { self.inner.resident_issue_share }
    #[getter]
    fn register_raises(&self) -> Option<PyRegisterRaises> {
        self.inner.register_raises.map(|inner| PyRegisterRaises { inner })
    }

    fn raises(&self) -> PyResult<PyRegisterRaises> {
        self.inner
            .raises()
            .map(|inner| PyRegisterRaises { inner })
            .map_err(val_err)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyMultiprocessor>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let m = self.inner;
        m.resident_threads.hash(&mut h);
        m.resident_blocks.hash(&mut h);
        m.registers.hash(&mut h);
        m.thread_registers.hash(&mut h);
        m.block_registers.hash(&mut h);
        m.block_threads.hash(&mut h);
        m.block_shared.hash(&mut h);
        m.warp_threads.hash(&mut h);
        m.register_step.hash(&mut h);
        m.reserved_shared.hash(&mut h);
        m.shared_bytes_per_clock.hash(&mut h);
        m.issue_per_clock.hash(&mut h);
        hash_opt_f64(&mut h, m.issue_interval);
        hash_f64(&mut h, m.resident_issue_share);
        m.register_raises.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyMultiprocessor>();
        let m = self.inner;
        let rr = m.register_raises.map(|inner| PyRegisterRaises { inner });
        let args = PyTuple::new(
            py,
            [
                m.resident_threads.into_pyobject(py)?.into_any(),
                m.resident_blocks.into_pyobject(py)?.into_any(),
                m.registers.into_pyobject(py)?.into_any(),
                m.thread_registers.into_pyobject(py)?.into_any(),
                m.block_registers.into_pyobject(py)?.into_any(),
                m.block_threads.into_pyobject(py)?.into_any(),
                m.block_shared.into_pyobject(py)?.into_any(),
                m.warp_threads.into_pyobject(py)?.into_any(),
                m.register_step.into_pyobject(py)?.into_any(),
                m.reserved_shared.into_pyobject(py)?.into_any(),
                m.shared_bytes_per_clock.into_pyobject(py)?.into_any(),
                m.issue_per_clock.into_pyobject(py)?.into_any(),
                m.issue_interval.into_pyobject(py)?.into_any(),
                m.resident_issue_share.into_pyobject(py)?.into_any(),
                rr.into_pyobject(py)?.into_any(),
            ],
        )?;
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "Chain", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyChain {
    pub inner: Chain,
}

#[pymethods]
impl PyChain {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        span=0.0,
        products=0.0,
        columns=0.0,
        mma_products=0.0,
        mma_columns=0.0,
        fences=0.0,
        fence_bytes=0.0,
        barriers=0.0,
        copies=0.0,
        copy_bytes=0.0,
        whole_copies=0.0,
        whole_copy_bytes=0.0,
        stores=0.0,
        store_bytes=0.0,
        reduced_stores=0.0,
        reduced_store_bytes=0.0,
        exposed=0.0,
        seconds=0.0,
        stages=NonZeroU32::MIN
    ))]
    fn new(
        span: f64,
        products: f64,
        columns: f64,
        mma_products: f64,
        mma_columns: f64,
        fences: f64,
        fence_bytes: f64,
        barriers: f64,
        copies: f64,
        copy_bytes: f64,
        whole_copies: f64,
        whole_copy_bytes: f64,
        stores: f64,
        store_bytes: f64,
        reduced_stores: f64,
        reduced_store_bytes: f64,
        exposed: f64,
        seconds: f64,
        stages: NonZeroU32,
    ) -> PyResult<Self> {
        let inner = Chain {
            span,
            products,
            columns,
            mma_products,
            mma_columns,
            fences,
            fence_bytes,
            barriers,
            copies,
            copy_bytes,
            whole_copies,
            whole_copy_bytes,
            stores,
            store_bytes,
            reduced_stores,
            reduced_store_bytes,
            exposed,
            seconds,
            stages,
        };
        inner.validate().map_err(val_err)?;
        Ok(Self { inner })
    }

    #[getter] fn span(&self) -> f64 { self.inner.span }
    #[getter] fn products(&self) -> f64 { self.inner.products }
    #[getter] fn columns(&self) -> f64 { self.inner.columns }
    #[getter] fn mma_products(&self) -> f64 { self.inner.mma_products }
    #[getter] fn mma_columns(&self) -> f64 { self.inner.mma_columns }
    #[getter] fn fences(&self) -> f64 { self.inner.fences }
    #[getter] fn fence_bytes(&self) -> f64 { self.inner.fence_bytes }
    #[getter] fn barriers(&self) -> f64 { self.inner.barriers }
    #[getter] fn copies(&self) -> f64 { self.inner.copies }
    #[getter] fn copy_bytes(&self) -> f64 { self.inner.copy_bytes }
    #[getter] fn whole_copies(&self) -> f64 { self.inner.whole_copies }
    #[getter] fn whole_copy_bytes(&self) -> f64 { self.inner.whole_copy_bytes }
    #[getter] fn stores(&self) -> f64 { self.inner.stores }
    #[getter] fn store_bytes(&self) -> f64 { self.inner.store_bytes }
    #[getter] fn reduced_stores(&self) -> f64 { self.inner.reduced_stores }
    #[getter] fn reduced_store_bytes(&self) -> f64 { self.inner.reduced_store_bytes }
    #[getter] fn exposed(&self) -> f64 { self.inner.exposed }
    #[getter] fn seconds(&self) -> f64 { self.inner.seconds }
    #[getter] fn stages(&self) -> u32 { self.inner.stages.get() }

    #[getter]
    fn copied(&self) -> bool {
        self.inner.copied()
    }

    fn then(&self, other: &PyChain) -> Self {
        Self {
            inner: self.inner.then(&other.inner),
        }
    }

    fn whole(&self) -> Self {
        Self {
            inner: self.inner.whole(),
        }
    }

    fn times(&self, count: f64) -> Self {
        Self {
            inner: self.inner.times(count),
        }
    }

    fn outlasts(&self, other: &PyChain) -> bool {
        self.inner.outlasts(&other.inner)
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut c = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                match name.as_str() {
                    "span" => c.span = v.extract()?,
                    "products" => c.products = v.extract()?,
                    "columns" => c.columns = v.extract()?,
                    "mma_products" => c.mma_products = v.extract()?,
                    "mma_columns" => c.mma_columns = v.extract()?,
                    "fences" => c.fences = v.extract()?,
                    "fence_bytes" => c.fence_bytes = v.extract()?,
                    "barriers" => c.barriers = v.extract()?,
                    "copies" => c.copies = v.extract()?,
                    "copy_bytes" => c.copy_bytes = v.extract()?,
                    "whole_copies" => c.whole_copies = v.extract()?,
                    "whole_copy_bytes" => c.whole_copy_bytes = v.extract()?,
                    "stores" => c.stores = v.extract()?,
                    "store_bytes" => c.store_bytes = v.extract()?,
                    "reduced_stores" => c.reduced_stores = v.extract()?,
                    "reduced_store_bytes" => c.reduced_store_bytes = v.extract()?,
                    "exposed" => c.exposed = v.extract()?,
                    "seconds" => c.seconds = v.extract()?,
                    "stages" => c.stages = v.extract()?,
                    other => return Err(val_err(format!("unknown Chain field {other:?}"))),
                }
            }
        }
        c.validate().map_err(val_err)?;
        Ok(Self { inner: c })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyChain>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        hash_chain(&mut h, &self.inner);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyChain>();
        let c = self.inner;
        let args = PyTuple::new(
            py,
            [
                c.span.into_pyobject(py)?.into_any(),
                c.products.into_pyobject(py)?.into_any(),
                c.columns.into_pyobject(py)?.into_any(),
                c.mma_products.into_pyobject(py)?.into_any(),
                c.mma_columns.into_pyobject(py)?.into_any(),
                c.fences.into_pyobject(py)?.into_any(),
                c.fence_bytes.into_pyobject(py)?.into_any(),
                c.barriers.into_pyobject(py)?.into_any(),
                c.copies.into_pyobject(py)?.into_any(),
                c.copy_bytes.into_pyobject(py)?.into_any(),
                c.whole_copies.into_pyobject(py)?.into_any(),
                c.whole_copy_bytes.into_pyobject(py)?.into_any(),
                c.stores.into_pyobject(py)?.into_any(),
                c.store_bytes.into_pyobject(py)?.into_any(),
                c.reduced_stores.into_pyobject(py)?.into_any(),
                c.reduced_store_bytes.into_pyobject(py)?.into_any(),
                c.exposed.into_pyobject(py)?.into_any(),
                c.seconds.into_pyobject(py)?.into_any(),
                c.stages.into_pyobject(py)?.into_any(),
            ],
        )?;
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "Work", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyWork {
    pub inner: Work,
}

#[pymethods]
impl PyWork {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        flops=0.0,
        operations=0.0,
        exponentials=0.0,
        conversions=0.0,
        device_bytes=0.0,
        l2_bytes=0.0,
        device_reads=vec![],
        shared_bytes=0.0,
        tf32_flops=0.0,
        span=0.0,
        fp8_flops=0.0,
        nvfp4_flops=0.0,
        nvfp4_k96_flops=0.0,
        kernels=0.0,
        kept_bytes=0.0,
        integer_operations=0.0,
        integer_multiply_adds=0.0,
        unpriced_operations=0.0,
        fused_multiply_adds=0.0,
        issue_excess=0.0,
        shuffles=0.0,
        global_reductions=0.0,
        partial_reductions=0.0,
        whole_reductions=0.0,
        pair_reductions=0.0,
        quad_reductions=0.0,
        bulk_reductions=0.0,
        control=0.0,
        chains=vec![],
        compulsory_l2_bytes=0.0
    ))]
    fn new(
        flops: f64,
        operations: f64,
        exponentials: f64,
        conversions: f64,
        device_bytes: f64,
        l2_bytes: f64,
        device_reads: Vec<f64>,
        shared_bytes: f64,
        tf32_flops: f64,
        span: f64,
        fp8_flops: f64,
        nvfp4_flops: f64,
        nvfp4_k96_flops: f64,
        kernels: f64,
        kept_bytes: f64,
        integer_operations: f64,
        integer_multiply_adds: f64,
        unpriced_operations: f64,
        fused_multiply_adds: f64,
        issue_excess: f64,
        shuffles: f64,
        global_reductions: f64,
        partial_reductions: f64,
        whole_reductions: f64,
        pair_reductions: f64,
        quad_reductions: f64,
        bulk_reductions: f64,
        control: f64,
        chains: Vec<PyChain>,
        compulsory_l2_bytes: f64,
    ) -> Self {
        Self {
            inner: Work {
                flops,
                operations,
                exponentials,
                conversions,
                device_bytes,
                l2_bytes,
                compulsory_l2_bytes,
                device_reads,
                shared_bytes,
                tf32_flops,
                span,
                fp8_flops,
                nvfp4_flops,
                nvfp4_k96_flops,
                kernels,
                kept_bytes,
                integer_operations,
                integer_multiply_adds,
                unpriced_operations,
                fused_multiply_adds,
                issue_excess,
                shuffles,
                global_reductions,
                partial_reductions,
                whole_reductions,
                pair_reductions,
                quad_reductions,
                bulk_reductions,
                control,
                chains: chains.into_iter().map(|c| c.inner).collect(),
            },
        }
    }

    #[getter] fn flops(&self) -> f64 { self.inner.flops }
    #[getter] fn operations(&self) -> f64 { self.inner.operations }
    #[getter] fn exponentials(&self) -> f64 { self.inner.exponentials }
    #[getter] fn conversions(&self) -> f64 { self.inner.conversions }
    #[getter] fn device_bytes(&self) -> f64 { self.inner.device_bytes }
    #[getter] fn l2_bytes(&self) -> f64 { self.inner.l2_bytes }
    #[getter] fn compulsory_l2_bytes(&self) -> f64 { self.inner.compulsory_l2_bytes }
    #[getter] fn compulsory_l2(&self) -> f64 { self.inner.compulsory_l2() }
    #[getter]
    fn device_reads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.device_reads)
    }
    #[getter] fn shared_bytes(&self) -> f64 { self.inner.shared_bytes }
    #[getter] fn tf32_flops(&self) -> f64 { self.inner.tf32_flops }
    #[getter] fn span(&self) -> f64 { self.inner.span }
    #[getter] fn fp8_flops(&self) -> f64 { self.inner.fp8_flops }
    #[getter] fn nvfp4_flops(&self) -> f64 { self.inner.nvfp4_flops }
    #[getter] fn nvfp4_k96_flops(&self) -> f64 { self.inner.nvfp4_k96_flops }
    #[getter] fn kernels(&self) -> f64 { self.inner.kernels }
    #[getter] fn kept_bytes(&self) -> f64 { self.inner.kept_bytes }
    #[getter] fn integer_operations(&self) -> f64 { self.inner.integer_operations }
    #[getter] fn integer_multiply_adds(&self) -> f64 { self.inner.integer_multiply_adds }
    #[getter] fn unpriced_operations(&self) -> f64 { self.inner.unpriced_operations }
    #[getter] fn fused_multiply_adds(&self) -> f64 { self.inner.fused_multiply_adds }
    #[getter] fn issue_excess(&self) -> f64 { self.inner.issue_excess }
    #[getter] fn shuffles(&self) -> f64 { self.inner.shuffles }
    #[getter] fn global_reductions(&self) -> f64 { self.inner.global_reductions }
    #[getter] fn partial_reductions(&self) -> f64 { self.inner.partial_reductions }
    #[getter] fn whole_reductions(&self) -> f64 { self.inner.whole_reductions }
    #[getter] fn pair_reductions(&self) -> f64 { self.inner.pair_reductions }
    #[getter] fn quad_reductions(&self) -> f64 { self.inner.quad_reductions }
    #[getter] fn bulk_reductions(&self) -> f64 { self.inner.bulk_reductions }
    #[getter] fn control(&self) -> f64 { self.inner.control }
    #[getter]
    fn chains<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PyChain> = self
            .inner
            .chains
            .iter()
            .copied()
            .map(|inner| PyChain { inner })
            .collect();
        PyTuple::new(py, items)
    }

    #[getter]
    fn has_lean_work(&self) -> bool {
        self.inner.has_lean_work()
    }

    fn __add__(&self, other: &PyWork) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.add_parallel(&other.inner).map_err(val_err)?,
        })
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(w) = other.extract::<PyRef<'_, PyWork>>() {
            return Ok(Self {
                inner: w.inner.add_parallel(&self.inner).map_err(val_err)?,
            });
        }
        if let Ok(i) = other.extract::<i64>()
            && i == 0
        {
            return Ok(self.clone());
        }
        Err(PyTypeError::new_err("unsupported operand type for + with Work"))
    }

    fn then(&self, other: &PyWork) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.then(&other.inner).map_err(val_err)?,
        })
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut out = self.inner.clone();
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                match name.as_str() {
                    "device_reads" => out.device_reads = v.extract()?,
                    "chains" => {
                        let cs: Vec<PyChain> = v.extract()?;
                        out.chains = cs.into_iter().map(|c| c.inner).collect();
                    }
                    other => {
                        let val: f64 = v.extract()?;
                        out = out.with_scalar_field(other, val).map_err(val_err)?;
                    }
                }
            }
        }
        Ok(Self { inner: out })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyWork>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let w = &self.inner;
        for v in [
            w.flops,
            w.operations,
            w.exponentials,
            w.conversions,
            w.device_bytes,
            w.l2_bytes,
            w.compulsory_l2_bytes,
            w.shared_bytes,
            w.tf32_flops,
            w.span,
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
        ] {
            hash_f64(&mut h, v);
        }
        w.device_reads.len().hash(&mut h);
        for &r in &w.device_reads {
            hash_f64(&mut h, r);
        }
        w.chains.len().hash(&mut h);
        for c in &w.chains {
            hash_chain(&mut h, c);
        }
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyWork>();
        let w = &self.inner;
        let chains: Vec<PyChain> = w.chains.iter().copied().map(|inner| PyChain { inner }).collect();
        let args = PyTuple::new(
            py,
            [
                w.flops.into_pyobject(py)?.into_any(),
                w.operations.into_pyobject(py)?.into_any(),
                w.exponentials.into_pyobject(py)?.into_any(),
                w.conversions.into_pyobject(py)?.into_any(),
                w.device_bytes.into_pyobject(py)?.into_any(),
                w.l2_bytes.into_pyobject(py)?.into_any(),
                w.device_reads.clone().into_pyobject(py)?.into_any(),
                w.shared_bytes.into_pyobject(py)?.into_any(),
                w.tf32_flops.into_pyobject(py)?.into_any(),
                w.span.into_pyobject(py)?.into_any(),
                w.fp8_flops.into_pyobject(py)?.into_any(),
                w.nvfp4_flops.into_pyobject(py)?.into_any(),
                w.nvfp4_k96_flops.into_pyobject(py)?.into_any(),
                w.kernels.into_pyobject(py)?.into_any(),
                w.kept_bytes.into_pyobject(py)?.into_any(),
                w.integer_operations.into_pyobject(py)?.into_any(),
                w.integer_multiply_adds.into_pyobject(py)?.into_any(),
                w.unpriced_operations.into_pyobject(py)?.into_any(),
                w.fused_multiply_adds.into_pyobject(py)?.into_any(),
                w.issue_excess.into_pyobject(py)?.into_any(),
                w.shuffles.into_pyobject(py)?.into_any(),
                w.global_reductions.into_pyobject(py)?.into_any(),
                w.partial_reductions.into_pyobject(py)?.into_any(),
                w.whole_reductions.into_pyobject(py)?.into_any(),
                w.pair_reductions.into_pyobject(py)?.into_any(),
                w.quad_reductions.into_pyobject(py)?.into_any(),
                w.bulk_reductions.into_pyobject(py)?.into_any(),
                w.control.into_pyobject(py)?.into_any(),
                chains.into_pyobject(py)?.into_any(),
                w.compulsory_l2_bytes.into_pyobject(py)?.into_any(),
            ],
        )?;
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "Rates", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyRates {
    pub inner: Rates,
}

impl PyRates {
    fn as_vec(&self) -> [Option<f64>; 20] {
        let r = self.inner;
        [
            r.tensor,
            r.tf32,
            r.eight,
            r.nvfp4,
            r.nvfp4_k96,
            r.cuda,
            r.special,
            r.shared,
            r.kept,
            r.integer,
            r.multiply_adds,
            r.device,
            r.l2,
            r.reductions,
            Some(r.partial_reductions),
            Some(r.whole_reductions),
            r.pair_reductions,
            r.bulk_reductions,
            r.issue,
            r.fused,
        ]
        .map(|rate| rate.map(Rate::get))
    }
}

#[pymethods]
impl PyRates {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tensor: Option<f64>,
        tf32: Option<f64>,
        eight: Option<f64>,
        nvfp4: Option<f64>,
        nvfp4_k96: Option<f64>,
        cuda: Option<f64>,
        special: Option<f64>,
        shared: Option<f64>,
        kept: Option<f64>,
        integer: Option<f64>,
        multiply_adds: Option<f64>,
        device: Option<f64>,
        l2: Option<f64>,
        reductions: Option<f64>,
        partial_reductions: f64,
        whole_reductions: f64,
        pair_reductions: Option<f64>,
        bulk_reductions: Option<f64>,
        issue: Option<f64>,
        fused: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Rates {
                tensor: stated_rate("tensor", tensor)?,
                tf32: stated_rate("tf32", tf32)?,
                eight: stated_rate("eight", eight)?,
                nvfp4: stated_rate("nvfp4", nvfp4)?,
                nvfp4_k96: stated_rate("nvfp4_k96", nvfp4_k96)?,
                cuda: stated_rate("cuda", cuda)?,
                special: stated_rate("special", special)?,
                shared: stated_rate("shared", shared)?,
                kept: stated_rate("kept", kept)?,
                integer: stated_rate("integer", integer)?,
                multiply_adds: stated_rate("multiply_adds", multiply_adds)?,
                device: stated_rate("device", device)?,
                l2: stated_rate("l2", l2)?,
                reductions: stated_rate("reductions", reductions)?,
                partial_reductions: rate_of("partial_reductions", partial_reductions)?,
                whole_reductions: rate_of("whole_reductions", whole_reductions)?,
                pair_reductions: stated_rate("pair_reductions", pair_reductions)?,
                bulk_reductions: stated_rate("bulk_reductions", bulk_reductions)?,
                issue: stated_rate("issue", issue)?,
                fused: stated_rate("fused", fused)?,
            },
        })
    }

    #[getter] fn tensor(&self) -> Option<f64> { self.inner.tensor.map(Rate::get) }
    #[getter] fn tf32(&self) -> Option<f64> { self.inner.tf32.map(Rate::get) }
    #[getter] fn eight(&self) -> Option<f64> { self.inner.eight.map(Rate::get) }
    #[getter] fn nvfp4(&self) -> Option<f64> { self.inner.nvfp4.map(Rate::get) }
    #[getter] fn nvfp4_k96(&self) -> Option<f64> { self.inner.nvfp4_k96.map(Rate::get) }
    #[getter] fn cuda(&self) -> Option<f64> { self.inner.cuda.map(Rate::get) }
    #[getter] fn special(&self) -> Option<f64> { self.inner.special.map(Rate::get) }
    #[getter] fn shared(&self) -> Option<f64> { self.inner.shared.map(Rate::get) }
    #[getter] fn kept(&self) -> Option<f64> { self.inner.kept.map(Rate::get) }
    #[getter] fn integer(&self) -> Option<f64> { self.inner.integer.map(Rate::get) }
    #[getter] fn multiply_adds(&self) -> Option<f64> { self.inner.multiply_adds.map(Rate::get) }
    #[getter] fn device(&self) -> Option<f64> { self.inner.device.map(Rate::get) }
    #[getter] fn l2(&self) -> Option<f64> { self.inner.l2.map(Rate::get) }
    #[getter] fn reductions(&self) -> Option<f64> { self.inner.reductions.map(Rate::get) }
    #[getter] fn partial_reductions(&self) -> f64 { self.inner.partial_reductions.get() }
    #[getter] fn whole_reductions(&self) -> f64 { self.inner.whole_reductions.get() }
    #[getter] fn pair_reductions(&self) -> Option<f64> { self.inner.pair_reductions.map(Rate::get) }
    #[getter] fn bulk_reductions(&self) -> Option<f64> { self.inner.bulk_reductions.map(Rate::get) }
    #[getter] fn issue(&self) -> Option<f64> { self.inner.issue.map(Rate::get) }
    #[getter] fn fused(&self) -> Option<f64> { self.inner.fused.map(Rate::get) }

    #[pyo3(signature = (**kwargs))]
    fn _replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut r = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                match name.as_str() {
                    "tensor" => r.tensor = stated_rate("tensor", v.extract()?)?,
                    "tf32" => r.tf32 = stated_rate("tf32", v.extract()?)?,
                    "eight" => r.eight = stated_rate("eight", v.extract()?)?,
                    "nvfp4" => r.nvfp4 = stated_rate("nvfp4", v.extract()?)?,
                    "nvfp4_k96" => r.nvfp4_k96 = stated_rate("nvfp4_k96", v.extract()?)?,
                    "cuda" => r.cuda = stated_rate("cuda", v.extract()?)?,
                    "special" => r.special = stated_rate("special", v.extract()?)?,
                    "shared" => r.shared = stated_rate("shared", v.extract()?)?,
                    "kept" => r.kept = stated_rate("kept", v.extract()?)?,
                    "integer" => r.integer = stated_rate("integer", v.extract()?)?,
                    "multiply_adds" => r.multiply_adds = stated_rate("multiply_adds", v.extract()?)?,
                    "device" => r.device = stated_rate("device", v.extract()?)?,
                    "l2" => r.l2 = stated_rate("l2", v.extract()?)?,
                    "reductions" => r.reductions = stated_rate("reductions", v.extract()?)?,
                    "partial_reductions" => r.partial_reductions = rate_of("partial_reductions", v.extract()?)?,
                    "whole_reductions" => r.whole_reductions = rate_of("whole_reductions", v.extract()?)?,
                    "pair_reductions" => r.pair_reductions = stated_rate("pair_reductions", v.extract()?)?,
                    "bulk_reductions" => r.bulk_reductions = stated_rate("bulk_reductions", v.extract()?)?,
                    "issue" => r.issue = stated_rate("issue", v.extract()?)?,
                    "fused" => r.fused = stated_rate("fused", v.extract()?)?,
                    other => return Err(val_err(format!("unknown Rates field {other:?}"))),
                }
            }
        }
        Ok(Self { inner: r })
    }

    fn __len__(&self) -> usize { 20 }

    fn __getitem__(&self, idx: isize) -> PyResult<Option<f64>> {
        let arr = self.as_vec();
        let i = if idx < 0 { 20 + idx } else { idx };
        if !(0..20).contains(&i) {
            return Err(PyIndexError::new_err("Rates index out of range"));
        }
        Ok(arr[i as usize])
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let tuple = PyTuple::new(py, self.as_vec())?;
        tuple.call_method0("__iter__")
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyRates>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for v in self.as_vec() {
            hash_opt_f64(&mut h, v);
        }
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyRates>();
        let args = PyTuple::new(py, self.as_vec())?;
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "UnitSeconds", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyUnitSeconds {
    pub inner: UnitSeconds,
}

#[pymethods]
impl PyUnitSeconds {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tensor: f64,
        cuda: f64,
        special: f64,
        on_chip: f64,
        device: f64,
        integer: f64,
        reductions: f64,
        issue: f64,
        unpriced: f64,
    ) -> Self {
        Self {
            inner: UnitSeconds {
                tensor,
                cuda,
                special,
                on_chip,
                device,
                integer,
                reductions,
                issue,
                unpriced,
            },
        }
    }

    #[getter] fn tensor(&self) -> f64 { self.inner.tensor }
    #[getter] fn cuda(&self) -> f64 { self.inner.cuda }
    #[getter] fn special(&self) -> f64 { self.inner.special }
    #[getter] fn on_chip(&self) -> f64 { self.inner.on_chip }
    #[getter] fn device(&self) -> f64 { self.inner.device }
    #[getter] fn integer(&self) -> f64 { self.inner.integer }
    #[getter] fn reductions(&self) -> f64 { self.inner.reductions }
    #[getter] fn issue(&self) -> f64 { self.inner.issue }
    #[getter] fn unpriced(&self) -> f64 { self.inner.unpriced }

    #[pyo3(signature = (**kwargs))]
    fn _replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut u = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                let val: f64 = v.extract()?;
                match name.as_str() {
                    "tensor" => u.tensor = val,
                    "cuda" => u.cuda = val,
                    "special" => u.special = val,
                    "on_chip" => u.on_chip = val,
                    "device" => u.device = val,
                    "integer" => u.integer = val,
                    "reductions" => u.reductions = val,
                    "issue" => u.issue = val,
                    "unpriced" => u.unpriced = val,
                    other => return Err(val_err(format!("unknown UnitSeconds field {other:?}"))),
                }
            }
        }
        Ok(Self { inner: u })
    }

    fn __len__(&self) -> usize { 9 }

    fn __getitem__(&self, idx: isize) -> PyResult<f64> {
        let arr = self.inner.as_array();
        let i = if idx < 0 { 9 + idx } else { idx };
        if !(0..9).contains(&i) {
            return Err(PyIndexError::new_err("UnitSeconds index out of range"));
        }
        Ok(arr[i as usize])
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let tuple = PyTuple::new(py, self.inner.as_array())?;
        tuple.call_method0("__iter__")
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        if let Ok(o) = other.extract::<PyRef<'_, PyUnitSeconds>>() {
            return self.inner == o.inner;
        }
        if let Ok(t) = other.extract::<Vec<f64>>() {
            return t.len() == 9 && t.as_slice() == self.inner.as_array().as_slice();
        }
        false
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for v in self.inner.as_array() {
            hash_f64(&mut h, v);
        }
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyUnitSeconds>();
        let args = PyTuple::new(py, self.inner.as_array())?;
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "Serial", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PySerial {
    pub inner: Serial,
}

#[pymethods]
impl PySerial {
    #[new]
    #[pyo3(signature = (consumers=1, ahead=0.0))]
    fn new(consumers: i64, ahead: f64) -> Self {
        Self {
            inner: Serial { consumers, ahead },
        }
    }

    #[getter] fn consumers(&self) -> i64 { self.inner.consumers }
    #[getter] fn ahead(&self) -> f64 { self.inner.ahead }

    fn hidden(&self, tensor: f64, issue: f64) -> f64 {
        self.inner.hidden(tensor, issue)
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut s = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                match name.as_str() {
                    "consumers" => s.consumers = v.extract()?,
                    "ahead" => s.ahead = v.extract()?,
                    other => return Err(val_err(format!("unknown Serial field {other:?}"))),
                }
            }
        }
        Ok(Self { inner: s })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PySerial>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.consumers.hash(&mut h);
        hash_f64(&mut h, self.inner.ahead);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!(
            "Serial(consumers={}, ahead={})",
            self.inner.consumers, self.inner.ahead
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PySerial>();
        (cls, (self.inner.consumers, self.inner.ahead)).into_pyobject(py)
    }
}

#[pyclass(name = "Architecture", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyArchitecture {
    pub inner: Architecture,
}

#[pymethods]
impl PyArchitecture {
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        const FIELDS: &[&str] = &[
            "issuers",
            "tensor_rates",
            "multiprocessor",
            "vector_per_clock",
            "exponentials_per_clock",
            "integer_per_clock",
            "integer_multiply_adds_per_clock",
            "global_reduction_requests_per_clock",
            "whole_reduction_requests_per_clock",
            "pair_reduction_requests_per_clock",
            "l2_reduction_bytes_per_clock",
            "l2_shares_reductions",
            "control",
            "tma",
            "dependent_launch",
            "tmem_columns",
            "scoped_vmem",
            "vmem_bytes",
            "deep_left_copy",
            "cluster",
            "portable_max_cluster_ctas",
            "nonportable_max_cluster_ctas",
            "block_scales",
            "float16",
            "fp32_by_bf16_precise",
            "accurate_exp",
        ];
        let mut r = ArgReader::new("Architecture", args, kwargs, FIELDS.len())?;
        let issuers: Vec<String> = match r.next_raw("issuers")? {
            Some(v) => v.extract()?,
            None => {
                return Err(PyTypeError::new_err(
                    "Architecture() missing required argument 'issuers'",
                ));
            }
        };
        let tensor_rates = match r.next_raw("tensor_rates")? {
            Some(v) => extract_rate_map(&v)?,
            None => BTreeMap::new(),
        };
        let multiprocessor: Option<Multiprocessor> = match r.next_raw("multiprocessor")? {
            Some(v) if v.is_none() => None,
            Some(v) => Some(v.extract::<PyMultiprocessor>()?.inner),
            None => Some(Multiprocessor::default()),
        };
        let vector_per_clock = r.next_or("vector_per_clock", None)?;
        let exponentials_per_clock = r.next_or("exponentials_per_clock", None)?;
        let integer_per_clock = r.next_or("integer_per_clock", None)?;
        let integer_multiply_adds_per_clock = r.next_or("integer_multiply_adds_per_clock", None)?;
        let global_reduction_requests_per_clock =
            r.next_or("global_reduction_requests_per_clock", None)?;
        let whole_reduction_requests_per_clock =
            r.next_or("whole_reduction_requests_per_clock", None)?;
        let pair_reduction_requests_per_clock =
            r.next_or("pair_reduction_requests_per_clock", None)?;
        let l2_reduction_bytes_per_clock = r.next_or("l2_reduction_bytes_per_clock", None)?;
        let l2_shares_reductions = r.next_or("l2_shares_reductions", false)?;
        let control: Option<PyControl> = r.next_or("control", None)?;
        let tma = r.next_or("tma", false)?;
        let dependent_launch = r.next_or("dependent_launch", false)?;
        let tmem_columns = r.next_or("tmem_columns", None)?;
        let scoped_vmem = r.next_or("scoped_vmem", None)?;
        let vmem_bytes = r.next_or("vmem_bytes", None)?;
        let deep_left_copy = r.next_or("deep_left_copy", 1.0)?;
        let cluster = r.next_or("cluster", 1)?;
        let portable_max_cluster_ctas = r.next_or("portable_max_cluster_ctas", 1)?;
        let nonportable_max_cluster_ctas = r.next_or("nonportable_max_cluster_ctas", 1)?;
        let block_scales = r.next_or("block_scales", false)?;
        let float16 = r.next_or("float16", true)?;
        let fp32_by_bf16_precise = r.next_or("fp32_by_bf16_precise", true)?;
        let accurate_exp = r.next_or("accurate_exp", true)?;
        r.finish(FIELDS)?;

        Ok(Self {
            inner: Architecture {
                legality: IsaLegality {
                    issuers,
                    tma,
                    dependent_launch,
                    tmem_columns,
                    scoped_vmem,
                    vmem_bytes,
                    deep_left_copy,
                    cluster,
                    portable_max_cluster_ctas,
                    nonportable_max_cluster_ctas,
                    block_scales,
                    float16,
                    fp32_by_bf16_precise,
                    accurate_exp,
                },
                rates: ArchitectureRates {
                    tensor_rates,
                    vector_per_clock,
                    exponentials_per_clock,
                    integer_per_clock,
                    integer_multiply_adds_per_clock,
                    global_reduction_requests_per_clock,
                    whole_reduction_requests_per_clock,
                    pair_reduction_requests_per_clock,
                    l2_reduction_bytes_per_clock,
                    l2_shares_reductions,
                },
                multiprocessor,
                control: control.map(|c| c.inner),
            },
        })
    }

    #[getter]
    fn issuers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.legality.issuers)
    }
    #[getter]
    fn tensor_rates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = (&self.inner.rates.tensor_rates).into_pyobject(py)?;
        py.import("types")?
            .getattr("MappingProxyType")?
            .call1((dict,))
    }
    #[getter]
    fn multiprocessor(&self) -> Option<PyMultiprocessor> {
        self.inner
            .multiprocessor
            .map(|inner| PyMultiprocessor { inner })
    }
    #[getter] fn vector_per_clock(&self) -> Option<f64> { self.inner.rates.vector_per_clock }
    #[getter] fn exponentials_per_clock(&self) -> Option<f64> { self.inner.rates.exponentials_per_clock }
    #[getter] fn integer_per_clock(&self) -> Option<f64> { self.inner.rates.integer_per_clock }
    #[getter] fn integer_multiply_adds_per_clock(&self) -> Option<f64> { self.inner.rates.integer_multiply_adds_per_clock }
    #[getter] fn global_reduction_requests_per_clock(&self) -> Option<f64> { self.inner.rates.global_reduction_requests_per_clock }
    #[getter] fn whole_reduction_requests_per_clock(&self) -> Option<f64> { self.inner.rates.whole_reduction_requests_per_clock }
    #[getter] fn pair_reduction_requests_per_clock(&self) -> Option<f64> { self.inner.rates.pair_reduction_requests_per_clock }
    #[getter] fn l2_reduction_bytes_per_clock(&self) -> Option<f64> { self.inner.rates.l2_reduction_bytes_per_clock }
    #[getter] fn l2_shares_reductions(&self) -> bool { self.inner.rates.l2_shares_reductions }
    #[getter]
    fn control(&self) -> Option<PyControl> {
        self.inner.control.map(|inner| PyControl { inner })
    }
    #[getter] fn tma(&self) -> bool { self.inner.legality.tma }
    #[getter] fn dependent_launch(&self) -> bool { self.inner.legality.dependent_launch }
    #[getter] fn tmem_columns(&self) -> Option<i64> { self.inner.legality.tmem_columns }
    #[getter] fn scoped_vmem(&self) -> Option<i64> { self.inner.legality.scoped_vmem }
    #[getter] fn vmem_bytes(&self) -> Option<i64> { self.inner.legality.vmem_bytes }
    #[getter] fn deep_left_copy(&self) -> f64 { self.inner.legality.deep_left_copy }
    #[getter] fn cluster(&self) -> i64 { self.inner.legality.cluster }
    #[getter] fn portable_max_cluster_ctas(&self) -> i64 { self.inner.legality.portable_max_cluster_ctas }
    #[getter] fn nonportable_max_cluster_ctas(&self) -> i64 { self.inner.legality.nonportable_max_cluster_ctas }
    #[getter] fn block_scales(&self) -> bool { self.inner.legality.block_scales }
    #[getter] fn float16(&self) -> bool { self.inner.legality.float16 }
    #[getter] fn fp32_by_bf16_precise(&self) -> bool { self.inner.legality.fp32_by_bf16_precise }
    #[getter] fn accurate_exp(&self) -> bool { self.inner.legality.accurate_exp }

    #[getter]
    fn family(&self) -> Option<&str> {
        self.inner.family()
    }
    #[getter]
    fn wgmma(&self) -> bool {
        self.inner.wgmma()
    }
    #[getter]
    fn fp8(&self) -> bool {
        self.inner.fp8()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyArchitecture>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let l = &self.inner.legality;
        let r = &self.inner.rates;
        l.issuers.hash(&mut h);
        for (k, v) in &r.tensor_rates {
            k.hash(&mut h);
            v.hash(&mut h);
        }
        hash_opt_f64(&mut h, r.vector_per_clock);
        hash_opt_f64(&mut h, r.exponentials_per_clock);
        hash_opt_f64(&mut h, r.integer_per_clock);
        hash_opt_f64(&mut h, r.integer_multiply_adds_per_clock);
        hash_opt_f64(&mut h, r.global_reduction_requests_per_clock);
        hash_opt_f64(&mut h, r.whole_reduction_requests_per_clock);
        hash_opt_f64(&mut h, r.pair_reduction_requests_per_clock);
        hash_opt_f64(&mut h, r.l2_reduction_bytes_per_clock);
        r.l2_shares_reductions.hash(&mut h);
        l.tma.hash(&mut h);
        l.dependent_launch.hash(&mut h);
        l.tmem_columns.hash(&mut h);
        l.scoped_vmem.hash(&mut h);
        l.vmem_bytes.hash(&mut h);
        hash_f64(&mut h, l.deep_left_copy);
        l.cluster.hash(&mut h);
        l.portable_max_cluster_ctas.hash(&mut h);
        l.nonportable_max_cluster_ctas.hash(&mut h);
        l.block_scales.hash(&mut h);
        l.float16.hash(&mut h);
        l.fp32_by_bf16_precise.hash(&mut h);
        l.accurate_exp.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyArchitecture>();
        let l = &self.inner.legality;
        let r = &self.inner.rates;
        let mp = self.inner.multiprocessor.map(|inner| PyMultiprocessor { inner });
        let ctrl = self.inner.control.map(|inner| PyControl { inner });
        let args = PyTuple::new(
            py,
            [
                PyTuple::new(py, &l.issuers)?.into_any(),
                (&r.tensor_rates).into_pyobject(py)?.into_any(),
                mp.into_pyobject(py)?.into_any(),
                r.vector_per_clock.into_pyobject(py)?.into_any(),
                r.exponentials_per_clock.into_pyobject(py)?.into_any(),
                r.integer_per_clock.into_pyobject(py)?.into_any(),
                r.integer_multiply_adds_per_clock.into_pyobject(py)?.into_any(),
                r.global_reduction_requests_per_clock.into_pyobject(py)?.into_any(),
                r.whole_reduction_requests_per_clock.into_pyobject(py)?.into_any(),
                r.pair_reduction_requests_per_clock.into_pyobject(py)?.into_any(),
                r.l2_reduction_bytes_per_clock.into_pyobject(py)?.into_any(),
                r.l2_shares_reductions.into_pyobject(py)?.to_owned().into_any(),
                ctrl.into_pyobject(py)?.into_any(),
                l.tma.into_pyobject(py)?.to_owned().into_any(),
                l.dependent_launch.into_pyobject(py)?.to_owned().into_any(),
                l.tmem_columns.into_pyobject(py)?.into_any(),
                l.scoped_vmem.into_pyobject(py)?.into_any(),
                l.vmem_bytes.into_pyobject(py)?.into_any(),
                l.deep_left_copy.into_pyobject(py)?.into_any(),
                l.cluster.into_pyobject(py)?.into_any(),
                l.portable_max_cluster_ctas.into_pyobject(py)?.into_any(),
                l.nonportable_max_cluster_ctas.into_pyobject(py)?.into_any(),
                l.block_scales.into_pyobject(py)?.to_owned().into_any(),
                l.float16.into_pyobject(py)?.to_owned().into_any(),
                l.fp32_by_bf16_precise.into_pyobject(py)?.to_owned().into_any(),
                l.accurate_exp.into_pyobject(py)?.to_owned().into_any(),
            ],
        )?;
        (cls, args).into_pyobject(py)
    }
}

#[pyclass(name = "ResidualEstimate", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyResidualEstimate {
    pub inner: ResidualEstimate,
}

#[pymethods]
impl PyResidualEstimate {
    #[staticmethod]
    fn from_lognormal(physics_seconds: f64, log_mu: f64, log_sigma: f64) -> PyResult<Self> {
        let inner = ResidualEstimate::from_lognormal(physics_seconds, log_mu, log_sigma)
            .map_err(val_err)?;
        Ok(Self { inner })
    }

    #[getter] fn physics_seconds(&self) -> f64 { self.inner.physics_seconds }
    #[getter] fn mu_seconds(&self) -> f64 { self.inner.mu_seconds }
    #[getter] fn sigma_seconds(&self) -> f64 { self.inner.sigma_seconds }
    #[getter] fn log_mu(&self) -> f64 { self.inner.log_mu }
    #[getter] fn log_sigma(&self) -> f64 { self.inner.log_sigma }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyResidualEstimate>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "CandidateSelection", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyCandidateSelection {
    pub inner: CandidateSelection,
}

#[pymethods]
impl PyCandidateSelection {
    #[getter] fn prob_best(&self) -> Vec<f64> { self.inner.prob_best.clone() }
    #[getter] fn expected_regret(&self) -> Vec<f64> { self.inner.expected_regret.clone() }
    #[getter] fn best_regret_index(&self) -> usize { self.inner.best_regret_index }
    #[getter] fn shortlist(&self) -> Vec<usize> { self.inner.shortlist.clone() }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyCandidateSelection>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

/// How a runtime model does on observations it was not fitted to.
#[pyclass(name = "HeldOutReport", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyHeldOutReport {
    pub inner: HeldOutReport,
}

#[pymethods]
impl PyHeldOutReport {
    #[getter] fn rows(&self) -> usize { self.inner.rows }
    #[getter] fn mape(&self) -> f64 { self.inner.mape }
    #[getter] fn log_rmse(&self) -> f64 { self.inner.log_rmse }
    #[getter]
    fn cells(&self) -> BTreeMap<(String, String), (usize, f64)> {
        self.inner
            .cells
            .iter()
            .map(|(cell, error)| (cell.clone(), (error.rows, error.mape)))
            .collect()
    }
    #[getter] fn groups(&self) -> usize { self.inner.ranking.map_or(0, |r| r.groups) }
    #[getter] fn pairwise_accuracy(&self) -> Option<f64> { self.inner.ranking.map(|r| r.pairwise_accuracy) }
    #[getter] fn top1_regret_mean(&self) -> Option<f64> { self.inner.ranking.map(|r| r.top1_regret_mean) }
    #[getter] fn top1_regret_max(&self) -> Option<f64> { self.inner.ranking.map(|r| r.top1_regret_max) }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

/// Scores one estimate an observation, each made without it: what `ResidualCalibrator.cross_validate`
/// reports, for any model's estimates.
#[pyfunction]
fn facts_held_out_report(
    observations: &Bound<'_, PyAny>,
    estimates: Vec<PyResidualEstimate>,
) -> PyResult<PyHeldOutReport> {
    let parsed = parse_residual_observations(observations)?;
    let estimates: Vec<ResidualEstimate> = estimates.into_iter().map(|e| e.inner).collect();
    let inner = held_out::held_out_report(&parsed, &estimates).map_err(val_err)?;
    Ok(PyHeldOutReport { inner })
}

#[pyclass(name = "ResidualCalibrator", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyResidualCalibrator {
    pub inner: ResidualCalibrator,
}

fn gbdt_to_pydict<'py>(py: Python<'py>, g: &GbdtEnsemble) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("feature_dim", g.feature_dim)?;
    d.set_item("oob_var", g.oob_var)?;
    d.set_item("min_target", g.min_target)?;
    d.set_item("max_target", g.max_target)?;
    let members = PyList::empty(py);
    for m in &g.members {
        let md = PyDict::new(py);
        md.set_item("base_score", m.base_score)?;
        let trees = PyList::empty(py);
        for t in &m.trees {
            let nodes: Vec<(u16, u16, u16, f64)> = t
                .nodes
                .iter()
                .map(|n| (n.feature, n.left, n.right, n.value))
                .collect();
            trees.append(nodes)?;
        }
        md.set_item("trees", trees)?;
        members.append(md)?;
    }
    d.set_item("members", members)?;
    Ok(d)
}

fn extract_seq<'py>(
    obj: &Bound<'py, PyAny>,
    expected_len: usize,
    label: &str,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut elems = Vec::with_capacity(expected_len);
    for item in obj.try_iter()? {
        elems.push(item?);
    }
    if elems.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{label} must have length {expected_len}, got {}",
            elems.len()
        )));
    }
    Ok(elems)
}

fn extract_gbdt(obj: &Bound<'_, PyAny>) -> PyResult<GbdtEnsemble> {
    let d = obj.downcast::<PyDict>()?;
    let feature_dim: usize = d
        .get_item("feature_dim")?
        .ok_or_else(|| val_err("gbdt dict missing 'feature_dim'"))?
        .extract()?;
    let oob_var: f64 = d
        .get_item("oob_var")?
        .ok_or_else(|| val_err("gbdt dict missing 'oob_var'"))?
        .extract()?;
    let min_target: f64 = d
        .get_item("min_target")?
        .ok_or_else(|| val_err("gbdt dict missing 'min_target'"))?
        .extract()?;
    let max_target: f64 = d
        .get_item("max_target")?
        .ok_or_else(|| val_err("gbdt dict missing 'max_target'"))?
        .extract()?;
    let members_any = d
        .get_item("members")?
        .ok_or_else(|| val_err("gbdt dict missing 'members'"))?;
    let mut members = Vec::new();
    for item in members_any.try_iter()? {
        let item = item?;
        let md = item.downcast::<PyDict>()?;
        let base_score: f64 = md
            .get_item("base_score")?
            .ok_or_else(|| val_err("gbdt member missing 'base_score'"))?
            .extract()?;
        let trees_any = md
            .get_item("trees")?
            .ok_or_else(|| val_err("gbdt member missing 'trees'"))?;
        let mut trees = Vec::new();
        for t_item in trees_any.try_iter()? {
            let mut nodes = Vec::new();
            for n_item in t_item?.try_iter()? {
                let elems = extract_seq(&n_item?, 4, "tree node")?;
                nodes.push(TreeNode {
                    feature: elems[0].extract()?,
                    left: elems[1].extract()?,
                    right: elems[2].extract()?,
                    value: elems[3].extract()?,
                });
            }
            trees.push(RegressionTree { nodes });
        }
        members.push(GbdtMember { base_score, trees });
    }
    GbdtEnsemble::from_parts(feature_dim, oob_var, min_target, max_target, members).map_err(val_err)
}

fn parse_residual_observations(
    observations: &Bound<'_, PyAny>,
) -> PyResult<Vec<ResidualObservation>> {
    let mut parsed = Vec::new();
    for item in observations.try_iter()? {
        let item = item?;
        let mut elems = Vec::with_capacity(7);
        for field in item.try_iter()? {
            elems.push(field?);
        }
        let len = elems.len();
        if !(4..=7).contains(&len) {
            return Err(PyValueError::new_err(format!(
                "each observation must be a 4-tuple (sku, family, physics_s, observed_s), 5-tuple with features, 6-tuple with base_is_rime, or 7-tuple with group_id; got length {len}"
            )));
        }
        let sku: String = elems[0].extract()?;
        let family: String = elems[1].extract()?;
        let physics_seconds: f64 = elems[2].extract()?;
        let observed_seconds: f64 = elems[3].extract()?;
        let features: Option<Vec<f64>> = if len >= 5 {
            elems[4].extract()?
        } else {
            None
        };
        let explicit_rime: Option<bool> = if len >= 6 {
            elems[5].extract()?
        } else {
            None
        };
        let base_is_rime: bool = match (explicit_rime, features.as_ref()) {
            (Some(explicit), Some(f)) => {
                let feat_rime = gbdt::features_indicate_rime_base(f).map_err(val_err)?;
                if explicit != feat_rime {
                    return Err(PyValueError::new_err(format!(
                        "observation base_is_rime={explicit} contradicts features[rime_priced]={}",
                        f[gbdt::RIME_PRICED_FEATURE_IDX]
                    )));
                }
                explicit
            }
            (Some(explicit), None) => explicit,
            (None, Some(f)) => gbdt::features_indicate_rime_base(f).map_err(val_err)?,
            (None, None) => false,
        };
        let group_id: Option<String> = if len == 7 {
            elems[6].extract()?
        } else {
            None
        };
        parsed.push(ResidualObservation {
            sku,
            family,
            physics_seconds,
            observed_seconds,
            features,
            base_is_rime,
            group_id,
        });
    }
    Ok(parsed)
}

/// `fit`'s keyword options, each not given its default.
fn fit_config(options: Option<&Bound<'_, PyDict>>) -> PyResult<FitConfig> {
    let mut config = FitConfig::default();
    for (name, value) in options.into_iter().flatten() {
        let name: String = name.extract()?;
        match name.as_str() {
            "prior_weight" => config.prior_weight = value.extract()?,
            "family_shrinkage" => config.family_shrinkage = value.extract()?,
            "sku_shrinkage" => config.sku_shrinkage = value.extract()?,
            "cell_shrinkage" => config.cell_shrinkage = value.extract()?,
            "var_prior_weight" => config.var_prior_weight = value.extract()?,
            "min_gbdt_cell_rows" => config.gbdt.min_cell_rows = value.extract()?,
            "gbdt_members" => config.gbdt.num_members = value.extract()?,
            "gbdt_max_trees" => config.gbdt.max_trees = value.extract()?,
            "gbdt_learning_rate" => config.gbdt.learning_rate = value.extract()?,
            "gbdt_max_leaf_nodes" => config.gbdt.max_leaf_nodes = value.extract()?,
            "gbdt_max_depth" => config.gbdt.max_depth = value.extract()?,
            "gbdt_min_samples_leaf" => config.gbdt.min_samples_leaf = value.extract()?,
            "gbdt_l2" => config.gbdt.l2_regularization = value.extract()?,
            "gbdt_max_bins" => config.gbdt.max_bins = value.extract()?,
            "gbdt_seed" => config.gbdt.seed = value.extract()?,
            "gbdt_ranking_weight" => config.gbdt.ranking_weight = value.extract()?,
            "gbdt_ranking_sigma" => config.gbdt.ranking_sigma = value.extract()?,
            _ => return Err(PyTypeError::new_err(format!("unexpected fit option {name:?}"))),
        }
    }
    Ok(config)
}

#[pymethods]
impl PyResidualCalibrator {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        global_bias=0.0,
        global_var=0.0,
        global_count=0,
        min_log_residual=0.0,
        max_log_residual=0.0,
        sku_cells=vec![],
        family_cells=vec![],
        pair_cells=vec![],
        feature_cell_counts=vec![],
        min_gbdt_cell_rows=8,
        gbdt=None
    ))]
    fn new(
        global_bias: f64,
        global_var: f64,
        global_count: u64,
        min_log_residual: f64,
        max_log_residual: f64,
        sku_cells: Vec<(String, f64, f64, u64)>,
        family_cells: Vec<(String, f64, f64, u64)>,
        pair_cells: Vec<(String, String, f64, f64, u64)>,
        feature_cell_counts: Vec<(String, String, u64)>,
        min_gbdt_cell_rows: u64,
        gbdt: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let skus = sku_cells
            .into_iter()
            .map(|(k, bias, variance, count)| (k, ResidualCell { bias, variance, count }))
            .collect();
        let families = family_cells
            .into_iter()
            .map(|(k, bias, variance, count)| (k, ResidualCell { bias, variance, count }))
            .collect();
        let pairs = pair_cells
            .into_iter()
            .map(|(s, f, bias, variance, count)| ((s, f), ResidualCell { bias, variance, count }))
            .collect();
        let feat_counts = feature_cell_counts
            .into_iter()
            .map(|(s, f, cnt)| ((s, f), cnt))
            .collect();
        let gbdt_model = gbdt.map(extract_gbdt).transpose()?;
        let inner = ResidualCalibrator::from_cells_with_gbdt(
            global_bias,
            global_var,
            global_count,
            min_log_residual,
            max_log_residual,
            skus,
            families,
            pairs,
            feat_counts,
            min_gbdt_cell_rows,
            gbdt_model,
        )
        .map_err(val_err)?;
        Ok(Self { inner })
    }

    /// The calibration Rime ships, which its planners quote launch plans by.
    #[staticmethod]
    fn shipped() -> Self {
        Self { inner: rime_facts::quote::shipped().clone() }
    }

    #[staticmethod]
    fn pure_physics() -> Self {
        Self {
            inner: ResidualCalibrator::pure_physics(),
        }
    }

    /// Fits a calibrator to `observations`; `options` are `FitConfig`'s, by name.
    #[staticmethod]
    #[pyo3(signature = (observations, **options))]
    fn fit(
        observations: &Bound<'_, PyAny>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let parsed = parse_residual_observations(observations)?;
        let inner = ResidualCalibrator::fit(&parsed, &fit_config(options)?).map_err(val_err)?;
        Ok(Self { inner })
    }

    #[getter] fn global_bias(&self) -> f64 { self.inner.global_bias() }
    #[getter] fn global_var(&self) -> f64 { self.inner.global_var() }
    #[getter] fn global_count(&self) -> u64 { self.inner.global_count() }
    #[getter] fn min_log_residual(&self) -> f64 { self.inner.min_log_residual() }
    #[getter] fn max_log_residual(&self) -> f64 { self.inner.max_log_residual() }
    #[getter] fn has_gbdt(&self) -> bool { self.inner.gbdt().is_some() }
    #[getter] fn has_learned_splits(&self) -> bool { self.inner.has_learned_gbdt() }
    #[getter] fn feature_dim(&self) -> Option<usize> { self.inner.gbdt().map(|g| g.feature_dim) }
    #[getter] fn min_gbdt_cell_rows(&self) -> u64 { self.inner.min_gbdt_cell_rows() }
    #[getter]
    fn feature_cell_counts(&self) -> BTreeMap<(String, String), u64> {
        self.inner.feature_cell_counts().clone()
    }
    #[getter]
    fn sku_cells(&self) -> BTreeMap<String, (f64, f64, u64)> {
        self.inner
            .sku_cells()
            .iter()
            .map(|(k, c)| (k.clone(), (c.bias, c.variance, c.count)))
            .collect()
    }
    #[getter]
    fn family_cells(&self) -> BTreeMap<String, (f64, f64, u64)> {
        self.inner
            .family_cells()
            .iter()
            .map(|(k, c)| (k.clone(), (c.bias, c.variance, c.count)))
            .collect()
    }
    #[getter]
    fn pair_cells(&self) -> BTreeMap<(String, String), (f64, f64, u64)> {
        self.inner
            .pair_cells_iter()
            .map(|((s, f), c)| ((s.to_owned(), f.to_owned()), (c.bias, c.variance, c.count)))
            .collect()
    }

    #[pyo3(signature = (sku=None, family=None, features=None, base_is_rime=None))]
    fn gbdt_active_for(
        &self,
        sku: Option<&str>,
        family: Option<&str>,
        features: Option<Vec<f64>>,
        base_is_rime: Option<bool>,
    ) -> PyResult<bool> {
        let effective_rime = match (features.as_deref(), base_is_rime) {
            (Some(f), explicit) => {
                let feat_rime = gbdt::features_indicate_rime_base(f).map_err(val_err)?;
                if let Some(exp) = explicit
                    && exp != feat_rime
                {
                    return Err(PyValueError::new_err(format!(
                        "gbdt_active_for base_is_rime={exp} contradicts features[rime_priced]={}",
                        f[gbdt::RIME_PRICED_FEATURE_IDX]
                    )));
                }
                feat_rime
            }
            (None, explicit) => explicit.unwrap_or(true),
        };
        Ok(effective_rime && self.inner.gbdt_active_for(sku, family))
    }

    #[pyo3(signature = (physics_seconds, sku=None, family=None, features=None, base_is_rime=None))]
    fn predict(
        &self,
        physics_seconds: f64,
        sku: Option<&str>,
        family: Option<&str>,
        features: Option<Vec<f64>>,
        base_is_rime: Option<bool>,
    ) -> PyResult<PyResidualEstimate> {
        let effective_rime = match (features.as_deref(), base_is_rime) {
            (Some(f), explicit) => {
                let feat_rime = gbdt::features_indicate_rime_base(f).map_err(val_err)?;
                if let Some(exp) = explicit
                    && exp != feat_rime
                {
                    return Err(PyValueError::new_err(format!(
                        "predict base_is_rime={exp} contradicts features[rime_priced]={}",
                        f[gbdt::RIME_PRICED_FEATURE_IDX]
                    )));
                }
                feat_rime
            }
            (None, explicit) => explicit.unwrap_or(false),
        };
        let est = self
            .inner
            .predict_with_features(
                physics_seconds,
                sku,
                family,
                features.as_deref(),
                effective_rime,
            )
            .map_err(val_err)?;
        Ok(PyResidualEstimate { inner: est })
    }

    /// The calibrator's canonical bytes: one calibrator, bit for bit, has one.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    /// The calibrator `to_bytes` wrote; any other bytes are refused.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = ResidualCalibrator::from_bytes(data).map_err(val_err)?;
        Ok(Self { inner })
    }

    /// The BLAKE3 digest of the canonical bytes, in hex.
    fn digest(&self) -> String {
        let bytes = self.inner.to_bytes();
        rime_canon::framing::to_hex(&rime_canon::framing::blake3_domain(
            b"rime.facts.residual_calibrator.digest.v1",
            &bytes,
        ))
    }

    /// Train every arm on identical rows and hold out complete workloads,
    /// devices or device/family cells. Graphs contain the same observations
    /// as the tabular features, with their launch dependency edges.
    #[staticmethod]
    #[pyo3(signature = (observations, graphs, floors, holdout, workers, **options))]
    fn compare_schedules(
        observations: &Bound<'_, PyAny>,
        graphs: &Bound<'_, PyAny>,
        floors: Vec<f64>,
        holdout: &str,
        workers: usize,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<[f64; 6]>> {
        use held_out::{HoldOut, ScheduleObservation};
        let split = match holdout {
            "group" => HoldOut::Group,
            "sku" => HoldOut::Sku,
            "cell" => HoldOut::Cell,
            _ => return Err(val_err("expected a group, sku, or cell holdout")),
        };
        let count = std::num::NonZeroUsize::new(workers).ok_or_else(|| val_err("expected positive workers"))?;
        let timings = parse_residual_observations(observations)?;
        let graphs = graphs.try_iter()?.map(|item| crate::online_cal_py::parse_graph(&item?))
            .collect::<PyResult<Vec<_>>>()?;
        if timings.len() != graphs.len() || timings.len() != floors.len() {
            return Err(val_err("every observation requires its launch graph and physics floor"));
        }
        let data: Vec<_> = timings.into_iter().zip(graphs).zip(floors)
            .map(|((timing, graph), floor)| ScheduleObservation { timing, graph, floor }).collect();
        let cfg = fit_config(options)?;
        observations.py().allow_threads(move || {
            held_out::compare_schedules(&data, split, &cfg, &held_out::graph_config(), count)
        }).map_err(val_err)
    }

    /// Estimates every observation from a calibrator fitted without its group, over `folds` folds (a
    /// group each where not given), `options` those of `fit`, and scores the estimates.
    #[staticmethod]
    #[pyo3(signature = (observations, folds=None, **options))]
    fn cross_validate(
        observations: &Bound<'_, PyAny>,
        folds: Option<usize>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(PyHeldOutReport, Vec<PyResidualEstimate>)> {
        let parsed = parse_residual_observations(observations)?;
        let (inner, estimates) =
            held_out::cross_validate(&parsed, folds, &fit_config(options)?).map_err(val_err)?;
        Ok((
            PyHeldOutReport { inner },
            estimates
                .into_iter()
                .map(|inner| PyResidualEstimate { inner })
                .collect(),
        ))
    }

    /// Exports the full Layer 1 + Layer 2 fitted state as a JSON-serializable Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("global_bias", self.inner.global_bias())?;
        d.set_item("global_var", self.inner.global_var())?;
        d.set_item("global_count", self.inner.global_count())?;
        d.set_item("min_log_residual", self.inner.min_log_residual())?;
        d.set_item("max_log_residual", self.inner.max_log_residual())?;
        let skus: BTreeMap<String, (f64, f64, u64)> = self
            .inner
            .sku_cells()
            .iter()
            .map(|(k, c)| (k.clone(), (c.bias, c.variance, c.count)))
            .collect();
        let fams: BTreeMap<String, (f64, f64, u64)> = self
            .inner
            .family_cells()
            .iter()
            .map(|(k, c)| (k.clone(), (c.bias, c.variance, c.count)))
            .collect();
        let (pairs, fcounts) = self.pair_and_feature_lists();
        d.set_item("sku_cells", skus)?;
        d.set_item("family_cells", fams)?;
        d.set_item("pair_cells", pairs)?;
        d.set_item("feature_cell_counts", fcounts)?;
        d.set_item("min_gbdt_cell_rows", self.inner.min_gbdt_cell_rows())?;
        match self.inner.gbdt() {
            Some(g) => d.set_item("gbdt", gbdt_to_pydict(py, g)?)?,
            None => d.set_item("gbdt", py.None())?,
        }
        Ok(d)
    }

    /// Reconstructs and validates a `ResidualCalibrator` from a `to_dict()` / JSON payload.
    #[staticmethod]
    fn from_dict(data: &Bound<'_, PyDict>) -> PyResult<Self> {
        let req = |k: &str| {
            data.get_item(k)?
                .ok_or_else(|| val_err(format!("calibrator dict missing '{k}'")))
        };
        let global_bias: f64 = req("global_bias")?.extract()?;
        let global_var: f64 = req("global_var")?.extract()?;
        let global_count: u64 = req("global_count")?.extract()?;
        let min_log_residual: f64 = req("min_log_residual")?.extract()?;
        let max_log_residual: f64 = req("max_log_residual")?.extract()?;
        let parse_cell_map = |val: Bound<'_, PyAny>, label: &str| -> PyResult<BTreeMap<String, ResidualCell>> {
            let mut out = BTreeMap::new();
            let d = val.downcast::<PyDict>()?;
            for (k, v) in d.iter() {
                let key: String = k.extract()?;
                let elems = extract_seq(&v, 3, label)?;
                out.insert(
                    key,
                    ResidualCell {
                        bias: elems[0].extract()?,
                        variance: elems[1].extract()?,
                        count: elems[2].extract()?,
                    },
                );
            }
            Ok(out)
        };
        let skus = parse_cell_map(req("sku_cells")?, "sku_cells entry")?;
        let fams = parse_cell_map(req("family_cells")?, "family_cells entry")?;
        let mut pairs = BTreeMap::new();
        for item in req("pair_cells")?.try_iter()? {
            let elems = extract_seq(&item?, 5, "pair_cells entry")?;
            let s: String = elems[0].extract()?;
            let f: String = elems[1].extract()?;
            pairs.insert(
                (s, f),
                ResidualCell {
                    bias: elems[2].extract()?,
                    variance: elems[3].extract()?,
                    count: elems[4].extract()?,
                },
            );
        }
        let mut fcounts = BTreeMap::new();
        if let Some(v) = data.get_item("feature_cell_counts")?
            && !v.is_none()
        {
            for item in v.try_iter()? {
                let elems = extract_seq(&item?, 3, "feature_cell_counts entry")?;
                let s: String = elems[0].extract()?;
                let f: String = elems[1].extract()?;
                let cnt: u64 = elems[2].extract()?;
                fcounts.insert((s, f), cnt);
            }
        }
        let min_gbdt_cell_rows: u64 = match data.get_item("min_gbdt_cell_rows")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => GbdtConfig::default().min_cell_rows,
        };
        let gbdt_model = match data.get_item("gbdt")? {
            Some(v) if !v.is_none() => Some(extract_gbdt(&v)?),
            _ => None,
        };
        let inner = ResidualCalibrator::from_cells_with_gbdt(
            global_bias,
            global_var,
            global_count,
            min_log_residual,
            max_log_residual,
            skus,
            fams,
            pairs,
            fcounts,
            min_gbdt_cell_rows,
            gbdt_model,
        )
        .map_err(val_err)?;
        Ok(Self { inner })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyResidualCalibrator>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyResidualCalibrator>();
        let skus: Vec<(String, f64, f64, u64)> = self
            .inner
            .sku_cells()
            .iter()
            .map(|(k, c)| (k.clone(), c.bias, c.variance, c.count))
            .collect();
        let fams: Vec<(String, f64, f64, u64)> = self
            .inner
            .family_cells()
            .iter()
            .map(|(k, c)| (k.clone(), c.bias, c.variance, c.count))
            .collect();
        let (pairs, fcounts) = self.pair_and_feature_lists();
        let gbdt_py: Py<PyAny> = match self.inner.gbdt() {
            Some(g) => gbdt_to_pydict(py, g)?.into_any().unbind(),
            None => py.None(),
        };
        let args = (
            self.inner.global_bias(),
            self.inner.global_var(),
            self.inner.global_count(),
            self.inner.min_log_residual(),
            self.inner.max_log_residual(),
            skus,
            fams,
            pairs,
            fcounts,
            self.inner.min_gbdt_cell_rows(),
            gbdt_py,
        );
        (cls, args).into_pyobject(py)
    }
}

type PairCellList = Vec<(String, String, f64, f64, u64)>;
type FeatureCountList = Vec<(String, String, u64)>;

impl PyResidualCalibrator {
    fn pair_and_feature_lists(&self) -> (PairCellList, FeatureCountList) {
        let pairs = self
            .inner
            .pair_cells_iter()
            .map(|((s, f), c)| (s.to_owned(), f.to_owned(), c.bias, c.variance, c.count))
            .collect();
        let fcounts = self
            .inner
            .feature_cell_counts()
            .iter()
            .map(|((s, f), &cnt)| (s.clone(), f.clone(), cnt))
            .collect();
        (pairs, fcounts)
    }
}

// Emitted launches and the fitted features must carry the same residency,
// register and cluster constraints through a Python round trip.
fn launch_geometry_fields(item: &Bound<'_, PyAny>) -> PyResult<(f64, Option<u64>, Option<u64>)> {
    let live = read_optional_field(item, "live")?
        .map(|v| v.extract::<Vec<i64>>())
        .transpose()?
        .and_then(|values| values.into_iter().max());
    let regs = if let Some(count) = live {
        count as f64
    } else {
        read_optional_field(item, "live_regs")?.map(|v| v.extract()).transpose()?.unwrap_or(0.0)
    };
    let shared = read_optional_field(item, "shared_bytes_cta")?.map(|v| v.extract()).transpose()?;
    let slots = read_optional_field(item, "wave_slots")?.map(|v| v.extract()).transpose()?;
    Ok((regs, shared, slots))
}

/// Launches as a planner states them (`LaunchFeatureDict`: work, programs, residency, warps, and optional live
/// registers and shared bytes a CTA), each read into Rime's `LaunchFeatureInput`.
fn launch_inputs(launches: &Bound<'_, PyAny>) -> PyResult<Vec<LaunchFeatureInput>> {
    let mut parsed = Vec::new();
    for item in launches.try_iter()? {
        let item = item?;
        let work: PyRef<'_, PyWork> = read_named_field(&item, "work")?;
        let programs: u64 = read_named_field(&item, "programs")?;
        let resident: u64 = read_named_field(&item, "resident")?;
        let warps: f64 = read_named_field(&item, "warps")?;
        let (live_regs, shared_bytes_cta, wave_slots) = launch_geometry_fields(&item)?;
        parsed.push(LaunchFeatureInput {
            work: work.inner.clone(),
            programs,
            resident,
            warps,
            live_regs,
            shared_bytes_cta: shared_bytes_cta.unwrap_or_default(),
            wave_slots,
        });
    }
    Ok(parsed)
}

#[pyfunction]
#[pyo3(signature = (sku, launches, rime_seconds=None, sm_clock_mhz=None))]
fn facts_extract_residual_features(
    sku: &str,
    launches: &Bound<'_, PyAny>,
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> PyResult<(f64, Vec<f64>)> {
    let parsed = launch_inputs(launches)?;
    let (lean_s, feats) =
        gbdt::extract_residual_features(sku, &parsed, rime_seconds, sm_clock_mhz)
            .map_err(val_err)?;
    Ok((lean_s, feats.to_vec()))
}

/// Canonical catalog SKU id for a device identifier, with optional generation fallback and pinned-facts filter.
#[pyfunction]
#[pyo3(signature = (identifier, generation=None, pinned_only=false))]
fn facts_sku_of(identifier: &str, generation: Option<&str>, pinned_only: bool) -> Option<String> {
    rime_facts::quote::sku_of_device(identifier, generation, pinned_only)
}

/// Canonical catalog generation (`"sm80"`, `"sm86"`, `"sm89"`, `"sm90"`, `"sm100"`, `"sm103"`,
/// `"sm120"`, ...) for a generation name, SKU/alias, or non-SKU display name, using token-boundary
/// prefix matching.
#[pyfunction]
fn facts_resolve_generation(identifier: &str) -> Option<String> {
    rime_facts::catalog::resolve_generation(identifier)
}

/// Whether `sku` has pinned `nvgpu-lean` hardware facts.
#[pyfunction]
fn facts_has_pinned_facts(sku: &str) -> bool {
    rime_facts::quote::has_pinned_facts(sku)
}

/// What `launches` of a kernel `family` on `sku` are quoted at (`rime_facts::quote::quote`): Rime's `analytic`
/// price calibrated by the calibration Rime ships, and never less than their physics bound.
#[pyfunction]
fn facts_quote(sku: &str, family: &str, launches: &Bound<'_, PyAny>, analytic: f64) -> PyResult<f64> {
    rime_facts::quote::quote(sku, family, &launch_inputs(launches)?, analytic).map_err(val_err)
}

fn read_optional_field<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        Ok(dict.get_item(name)?.filter(|v| !v.is_none()))
    } else {
        match obj.getattr(name) {
            Ok(val) if !val.is_none() => Ok(Some(val)),
            Ok(_) => Ok(None),
            Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) => {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }
}

/// Calibrated seconds for `launches` of `family` on `target` (`TargetHandle`, `TargetView`, or
/// `device_kind` string), optionally adjusted onto a measured `NodeSiliconProfile`.
#[pyfunction]
#[pyo3(signature = (target, family, launches, physics_seconds, *, profile=None))]
fn facts_calibrated_seconds(
    target: &Bound<'_, PyAny>,
    family: &str,
    launches: &Bound<'_, PyAny>,
    physics_seconds: f64,
    profile: Option<PyRef<'_, PyNodeSiliconProfile>>,
) -> PyResult<f64> {
    let device_kind: String = if let Ok(s) = target.extract::<String>() {
        s
    } else {
        extract_target(target)?.priced.spec().device_kind.clone()
    };
    let parsed = launch_inputs(launches)?;
    rime_facts::quote::quote_calibrated(
        &device_kind,
        family,
        &parsed,
        physics_seconds,
        profile.as_deref().map(|p| &p.inner),
    )
    .map_err(val_err)
}

/// Prices each emitted launch (dict or `EmittedLaunch`-like object) on `target` once in Rust,
/// borrowing each `Work` without cloning and materializing `by_kernel` / `per_kernel` breakdowns
/// only when requested.
#[pyfunction]
#[pyo3(signature = (launches, target, *, family=None, profile=None, by_kernel=true, per_kernel=false))]
fn facts_quote_emitted<'py>(
    py: Python<'py>,
    launches: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    family: Option<&str>,
    profile: Option<PyRef<'py, PyNodeSiliconProfile>>,
    by_kernel: bool,
    per_kernel: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let handle = extract_target(target)?;
    struct ParsedEmitted {
        name: Option<String>,
        work_obj: Py<PyWork>,
        programs: u64,
        resident: u64,
        warps: f64,
        live_regs: f64,
        shared_bytes_cta: Option<u64>,
        wave_slots: Option<u64>,
    }
    impl rime_facts::gbdt::LaunchFeatureView for ParsedEmitted {
        fn as_feature_ref(&self) -> rime_facts::gbdt::LaunchFeatureRef<'_> {
            rime_facts::gbdt::LaunchFeatureRef {
                work: &self.work_obj.get().inner,
                programs: self.programs,
                resident: self.resident,
                warps: self.warps,
                live_regs: self.live_regs,
                shared_bytes_cta: self.shared_bytes_cta.unwrap_or(0),
                wave_slots: self.wave_slots,
            }
        }
    }
    impl rime_facts::quote::EmittedLaunchView for ParsedEmitted {
        fn launch_name(&self) -> Option<&str> {
            self.name.as_deref()
        }
    }
    let mut parsed = Vec::new();
    for item in launches.try_iter()? {
        let item = item?;
        let name = if by_kernel || per_kernel {
            Some(read_named_field::<String>(&item, "name")?)
        } else {
            None
        };
        let work_obj: Py<PyWork> = read_named_field(&item, "work")?;
        let programs: i64 = read_named_field(&item, "programs")?;
        let resident: i64 = read_named_field(&item, "resident")?;
        let warps: f64 = read_named_field(&item, "warps")?;
        let (live_regs, shared_bytes_cta, wave_slots) = launch_geometry_fields(&item)?;
        parsed.push(ParsedEmitted {
            name,
            work_obj,
            programs: programs.max(1) as u64,
            resident: resident.max(1) as u64,
            warps,
            live_regs,
            shared_bytes_cta,
            wave_slots,
        });
    }

    let quoted = rime_facts::quote::quote_emitted_from(
        &parsed,
        &handle.priced,
        family,
        profile.as_deref().map(|p| &p.inner),
        rime_facts::quote::EmittedQuoteOptions { by_kernel, per_kernel },
    )
    .map_err(val_err)?;

    let py_inputs = PyList::empty(py);
    for entry in parsed {
        let d = PyDict::new(py);
        d.set_item("work", entry.work_obj)?;
        d.set_item("programs", entry.programs)?;
        d.set_item("resident", entry.resident)?;
        d.set_item("warps", entry.warps)?;
        d.set_item("live_regs", entry.live_regs)?;
        if let Some(sb) = entry.shared_bytes_cta {
            d.set_item("shared_bytes_cta", sb)?;
        }
        if let Some(slots) = entry.wave_slots {
            d.set_item("wave_slots", slots)?;
        }
        py_inputs.append(d)?;
    }

    let out = PyDict::new(py);
    out.set_item("total", quoted.total)?;
    match quoted.calibrated {
        Some(v) => out.set_item("calibrated", v)?,
        None => out.set_item("calibrated", py.None())?,
    }
    out.set_item("launch_inputs", py_inputs)?;
    if per_kernel {
        let py_per_kernel = PyList::empty(py);
        for (name, secs) in quoted.per_kernel {
            py_per_kernel.append((name, secs))?;
        }
        out.set_item("per_kernel", py_per_kernel)?;
    }
    if by_kernel {
        let py_by_kernel = PyDict::new(py);
        for (name, secs) in quoted.by_kernel {
            py_by_kernel.set_item(name, secs)?;
        }
        out.set_item("by_kernel", py_by_kernel)?;
    }
    Ok(out)
}

/// What a planner ranks `launches` by among the other candidates of one decision (`rime_facts::quote::rank_key`).
#[pyfunction]
fn facts_rank_key(sku: &str, family: &str, launches: &Bound<'_, PyAny>, analytic: f64) -> PyResult<f64> {
    rime_facts::quote::rank_key(sku, family, &launch_inputs(launches)?, analytic).map_err(val_err)
}

/// Native Rust handle holding a target prepared for pricing (`PricedTarget`): its facts, read in
/// O(1), its units' rates, derived once, its bound provenance leaf dependencies, and its cached
/// cross-process semantic key and hash.
#[pyclass(name = "TargetHandle", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyTargetHandle {
    pub priced: Arc<PricedTarget>,
    provenance_deps: Arc<[ProvenanceDep]>,
    semantic_hash: u64,
    semantic_key: Arc<str>,
}

impl PyTargetHandle {
    fn from_spec(spec: TargetSpec, provenance_deps: Vec<ProvenanceDep>) -> PyResult<Self> {
        debug_assert_eq!(spec.provenance.len(), provenance_deps.len());
        let digest = spec.semantic_key_digest();
        let semantic_hash = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        let semantic_key: Arc<str> = Arc::from(TargetSpec::format_semantic_key(&digest));
        let priced = Arc::new(PricedTarget::new(spec).map_err(val_err)?);
        Ok(Self {
            priced,
            provenance_deps: Arc::from(provenance_deps),
            semantic_hash,
            semantic_key,
        })
    }
}

#[pymethods]
impl PyTargetHandle {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        generation,
        device_kind,
        shared_limit=None,
        dense_peaks=None,
        aliases=vec![],
        multiprocessors=None,
        clock_hz=None,
        memory_bandwidth=None,
        memory=None,
        l2_bytes=None,
        l2_partitions=None,
        measured=None,
        clocked=None,
        int8_triton_gemm=false,
        triton_gemm_fusions=true,
        dot_merger=false,
        vmem_rate=None,
        compile_topology=None,
        host_links=None,
        provenance=None,
        provenance_deps=None
    ))]
    fn new(
        generation: String,
        device_kind: String,
        shared_limit: Option<i64>,
        dense_peaks: Option<&Bound<'_, PyAny>>,
        aliases: Vec<String>,
        multiprocessors: Option<NonZeroU32>,
        clock_hz: Option<f64>,
        memory_bandwidth: Option<f64>,
        memory: Option<i64>,
        l2_bytes: Option<i64>,
        l2_partitions: Option<i64>,
        measured: Option<&Bound<'_, PyAny>>,
        clocked: Option<&Bound<'_, PyAny>>,
        int8_triton_gemm: bool,
        triton_gemm_fusions: bool,
        dot_merger: bool,
        vmem_rate: Option<f64>,
        compile_topology: Option<String>,
        host_links: Option<&Bound<'_, PyAny>>,
        provenance: Option<Vec<PyProvenanceRow>>,
        provenance_deps: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let dense_peaks_map = extract_named_map(dense_peaks, |inner| {
            extract_named_map(Some(inner), |v| extract_strict_f64(v, "dense_peaks"))
        })?;
        let measured_map = extract_named_map(measured, extract_measured)?;
        let clocked_map = extract_named_map(clocked, extract_clocked)?;
        let host_links_map = extract_named_map(host_links, |v| extract_strict_f64(v, "host_links"))?;
        let mut parsed_prov = Vec::new();
        if let Some(entries) = provenance {
            parsed_prov.reserve(entries.len());
            for (field, kind_s, subject_sku, units_s, source) in entries {
                let kind = ProvenanceKind::parse_exact(&kind_s).map_err(val_err)?;
                let units = UnitKind::parse_exact(&units_s).map_err(val_err)?;
                parsed_prov.push(FactProvenance {
                    field,
                    provenance: Provenance {
                        kind,
                        subject_sku,
                        units,
                        source,
                    },
                });
            }
        }
        let spec = TargetSpec {
            generation,
            device_kind,
            shared_limit,
            dense_peaks: dense_peaks_map,
            aliases,
            multiprocessors,
            clock_hz,
            memory_bandwidth,
            memory,
            l2_bytes,
            l2_partitions,
            measured: measured_map,
            clocked: clocked_map,
            int8_triton_gemm,
            triton_gemm_fusions,
            dot_merger,
            vmem_rate,
            compile_topology,
            host_links: host_links_map,
            provenance: parsed_prov,
        };
        let parsed_deps = match provenance_deps {
            Some(raw_deps) => {
                if raw_deps.len() != spec.provenance.len() {
                    return Err(PyValueError::new_err(format!(
                        "provenance_deps length ({}) does not match provenance length ({})",
                        raw_deps.len(),
                        spec.provenance.len()
                    )));
                }
                raw_deps
                    .iter()
                    .map(|raw| ProvenanceDep::parse_exact(raw).map_err(val_err))
                    .collect::<PyResult<Vec<_>>>()?
            }
            None => spec
                .provenance
                .iter()
                .map(|p| ProvenanceDep::infer_for_custom_field(&spec, &p.field).map_err(val_err))
                .collect::<PyResult<Vec<_>>>()?,
        };
        Self::from_spec(spec, parsed_deps)
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let Some(kw) = kwargs else {
            return Ok(self.clone());
        };
        if kw.is_empty() {
            return Ok(self.clone());
        }
        let old = self.priced.spec();
        let mut updated: Option<TargetSpec> = None;
        for (k, v) in kw.iter() {
            let name: String = k.extract()?;
            match name.as_str() {
                "generation" => {
                    let next: String = v.extract()?;
                    if next != old.generation {
                        updated.get_or_insert_with(|| old.clone()).generation = next;
                    }
                }
                "device_kind" => {
                    let next: String = v.extract()?;
                    if next != old.device_kind {
                        updated.get_or_insert_with(|| old.clone()).device_kind = next;
                    }
                }
                "shared_limit" => {
                    let next: Option<i64> = v.extract()?;
                    if next != old.shared_limit {
                        updated.get_or_insert_with(|| old.clone()).shared_limit = next;
                    }
                }
                "dense_peaks" => {
                    let next = extract_named_map(Some(&v), |inner| {
                        extract_named_map(Some(inner), |x| extract_strict_f64(x, "dense_peaks"))
                    })?;
                    if next != old.dense_peaks {
                        updated.get_or_insert_with(|| old.clone()).dense_peaks = next;
                    }
                }
                "aliases" => {
                    let next: Vec<String> = v.extract()?;
                    if next != old.aliases {
                        updated.get_or_insert_with(|| old.clone()).aliases = next;
                    }
                }
                "multiprocessors" => {
                    let next: Option<NonZeroU32> = v.extract()?;
                    if next != old.multiprocessors {
                        updated.get_or_insert_with(|| old.clone()).multiprocessors = next;
                    }
                }
                "clock_hz" => {
                    let next: Option<f64> = v.extract()?;
                    if next != old.clock_hz {
                        updated.get_or_insert_with(|| old.clone()).clock_hz = next;
                    }
                }
                "memory_bandwidth" => {
                    let next: Option<f64> = v.extract()?;
                    if next != old.memory_bandwidth {
                        updated.get_or_insert_with(|| old.clone()).memory_bandwidth = next;
                    }
                }
                "memory" => {
                    let next: Option<i64> = v.extract()?;
                    if next != old.memory {
                        updated.get_or_insert_with(|| old.clone()).memory = next;
                    }
                }
                "l2_bytes" => {
                    let next: Option<i64> = v.extract()?;
                    if next != old.l2_bytes {
                        updated.get_or_insert_with(|| old.clone()).l2_bytes = next;
                    }
                }
                "l2_partitions" => {
                    let next: Option<i64> = v.extract()?;
                    if next != old.l2_partitions {
                        updated.get_or_insert_with(|| old.clone()).l2_partitions = next;
                    }
                }
                "measured" => {
                    let next = extract_named_map(Some(&v), extract_measured)?;
                    if next != old.measured {
                        updated.get_or_insert_with(|| old.clone()).measured = next;
                    }
                }
                "clocked" => {
                    let next = extract_named_map(Some(&v), extract_clocked)?;
                    if next != old.clocked {
                        updated.get_or_insert_with(|| old.clone()).clocked = next;
                    }
                }
                "int8_triton_gemm" => {
                    let next: bool = v.extract()?;
                    if next != old.int8_triton_gemm {
                        updated.get_or_insert_with(|| old.clone()).int8_triton_gemm = next;
                    }
                }
                "triton_gemm_fusions" => {
                    let next: bool = v.extract()?;
                    if next != old.triton_gemm_fusions {
                        updated.get_or_insert_with(|| old.clone()).triton_gemm_fusions = next;
                    }
                }
                "dot_merger" => {
                    let next: bool = v.extract()?;
                    if next != old.dot_merger {
                        updated.get_or_insert_with(|| old.clone()).dot_merger = next;
                    }
                }
                "vmem_rate" => {
                    let next: Option<f64> = v.extract()?;
                    if next != old.vmem_rate {
                        updated.get_or_insert_with(|| old.clone()).vmem_rate = next;
                    }
                }
                "compile_topology" => {
                    let next: Option<String> = v.extract()?;
                    if next != old.compile_topology {
                        updated.get_or_insert_with(|| old.clone()).compile_topology = next;
                    }
                }
                "host_links" => {
                    let next =
                        extract_named_map(Some(&v), |x| extract_strict_f64(x, "host_links"))?;
                    if next != old.host_links {
                        updated.get_or_insert_with(|| old.clone()).host_links = next;
                    }
                }
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "TargetHandle.replace() got unexpected keyword argument {other:?}"
                    )));
                }
            }
        }
        let Some(mut spec) = updated else {
            return Ok(self.clone());
        };
        let mut deps = self.provenance_deps.to_vec();
        spec.retain_valid_provenance(&mut deps, old);
        Self::from_spec(spec, deps)
    }

    #[getter] fn generation(&self) -> &str { &self.priced.spec().generation }
    #[getter] fn device_kind(&self) -> &str { &self.priced.spec().device_kind }
    #[getter] fn shared_limit(&self) -> Option<i64> { self.priced.spec().shared_limit }
    #[getter]
    fn dense_peaks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (k, inner) in &self.priced.spec().dense_peaks {
            out.set_item(k, inner)?;
        }
        Ok(out)
    }
    #[getter]
    fn aliases<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.priced.spec().aliases)
    }
    #[getter] fn multiprocessors(&self) -> Option<u32> { self.priced.spec().multiprocessors.map(NonZeroU32::get) }
    #[getter] fn clock_hz(&self) -> Option<f64> { self.priced.spec().clock_hz }
    #[getter] fn memory_bandwidth(&self) -> Option<f64> { self.priced.spec().memory_bandwidth }
    #[getter] fn memory(&self) -> Option<i64> { self.priced.spec().memory }
    #[getter] fn l2_bytes(&self) -> Option<i64> { self.priced.spec().l2_bytes }
    #[getter] fn l2_partitions(&self) -> Option<i64> { self.priced.spec().l2_partitions }
    #[getter]
    fn measured<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (k, m) in &self.priced.spec().measured {
            out.set_item(k, measured_to_pydict(py, m)?)?;
        }
        Ok(out)
    }
    #[getter]
    fn clocked<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (k, c) in &self.priced.spec().clocked {
            out.set_item(k, clocked_to_pydict(py, c)?)?;
        }
        Ok(out)
    }
    #[getter] fn int8_triton_gemm(&self) -> bool { self.priced.spec().int8_triton_gemm }
    #[getter] fn triton_gemm_fusions(&self) -> bool { self.priced.spec().triton_gemm_fusions }
    #[getter] fn dot_merger(&self) -> bool { self.priced.spec().dot_merger }
    #[getter] fn vmem_rate(&self) -> Option<f64> { self.priced.spec().vmem_rate }
    #[getter] fn compile_topology(&self) -> Option<&str> { self.priced.spec().compile_topology.as_deref() }
    #[getter]
    fn host_links<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (k, &v) in &self.priced.spec().host_links {
            out.set_item(k, v)?;
        }
        Ok(out)
    }
    #[getter]
    fn provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let provs = PyList::empty(py);
        for p in &self.priced.spec().provenance {
            provs.append((
                &p.field,
                p.provenance.kind.as_str(),
                &p.provenance.subject_sku,
                p.provenance.units.as_str(),
                &p.provenance.source,
            ))?;
        }
        Ok(provs)
    }

    fn architecture(&self) -> PyArchitecture {
        PyArchitecture {
            inner: self.priced.spec().architecture(),
        }
    }

    fn clocks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        clocked_to_pydict(py, &self.priced.spec().clocks())
    }

    fn part<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.priced
            .spec()
            .part()
            .map(|m| measured_to_pydict(py, &m))
            .transpose()
    }

    fn measured_key(&self) -> Option<&str> {
        self.priced.spec().part_key(&self.priced.spec().measured)
    }

    fn clocked_key(&self) -> Option<&str> {
        self.priced.spec().part_key(&self.priced.spec().clocked)
    }

    fn peaks_key(&self) -> Option<&str> {
        self.priced.spec().part_key(&self.priced.spec().dense_peaks)
    }

    fn host_link_rate(&self) -> Option<f64> {
        self.priced.spec().host_link_rate()
    }

    fn memory_rate(&self) -> Option<f64> {
        self.priced.spec().memory_rate()
    }

    fn loaded_clock_hz(&self) -> Option<f64> {
        self.priced.spec().loaded_clock_hz()
    }

    fn l2_rate(&self) -> Option<f64> {
        self.priced.spec().l2_rate()
    }

    fn copy_latency(&self) -> Option<(f64, f64)> {
        self.priced.spec().copy_latency()
    }

    fn fixed_seconds(&self) -> Option<f64> {
        self.priced.spec().fixed_seconds()
    }

    fn launch_seconds(&self) -> Option<f64> {
        self.priced.spec().launch_seconds()
    }

    fn summed_walks(&self) -> bool {
        self.priced.spec().summed_walks()
    }

    fn handoff_seconds(&self) -> Option<f64> {
        self.priced.spec().handoff_seconds()
    }

    fn reference_workspace(&self) -> Option<i64> {
        self.priced.spec().reference_workspace()
    }

    fn accurate_exp(&self) -> bool {
        self.priced.spec().accurate_exp()
    }

    fn shared_budget(&self) -> i64 {
        self.priced.spec().shared_budget()
    }

    fn tensor_rate(&self, mode: &str) -> Option<f64> {
        self.priced.spec().tensor_rate(mode)
    }

    fn semantic_key(&self) -> &str {
        &self.semantic_key
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.extract::<PyRef<'_, PyTargetHandle>>().is_ok_and(|o| {
            Arc::ptr_eq(&self.priced, &o.priced)
                || (self.semantic_hash == o.semantic_hash
                    && self.priced.spec().semantic_eq(o.priced.spec()))
        })
    }

    fn __hash__(&self) -> u64 {
        self.semantic_hash
    }

    #[classattr]
    const STATE_SCHEMA_VERSION: u32 = 1;

    /// Returns a schema-versioned named state dictionary covering every field of this target
    /// (including provenance and provenance_deps), eliminating positional tuple coupling.
    fn to_state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.priced.spec();
        let deps = PyList::empty(py);
        for dep in self.provenance_deps.iter() {
            deps.append(dep.as_str().as_ref())?;
        }
        let d = PyDict::new(py);
        d.set_item("schema_version", Self::STATE_SCHEMA_VERSION)?;
        d.set_item("generation", s.generation.as_str())?;
        d.set_item("device_kind", s.device_kind.as_str())?;
        d.set_item("shared_limit", s.shared_limit)?;
        d.set_item("dense_peaks", self.dense_peaks(py)?)?;
        d.set_item("aliases", s.aliases.clone())?;
        d.set_item("multiprocessors", s.multiprocessors.map(NonZeroU32::get))?;
        d.set_item("clock_hz", s.clock_hz)?;
        d.set_item("memory_bandwidth", s.memory_bandwidth)?;
        d.set_item("memory", s.memory)?;
        d.set_item("l2_bytes", s.l2_bytes)?;
        d.set_item("l2_partitions", s.l2_partitions)?;
        d.set_item("measured", self.measured(py)?)?;
        d.set_item("clocked", self.clocked(py)?)?;
        d.set_item("int8_triton_gemm", s.int8_triton_gemm)?;
        d.set_item("triton_gemm_fusions", s.triton_gemm_fusions)?;
        d.set_item("dot_merger", s.dot_merger)?;
        d.set_item("vmem_rate", s.vmem_rate)?;
        d.set_item("compile_topology", s.compile_topology.as_deref())?;
        d.set_item("host_links", self.host_links(py)?)?;
        d.set_item("provenance", self.provenance(py)?)?;
        d.set_item("provenance_deps", deps)?;
        Ok(d)
    }

    /// Reconstructs and validates a `TargetHandle` from a complete, schema-versioned named state
    /// mapping produced by `to_state_dict()` (rejecting unknown or missing keys, unsupported
    /// `schema_version`, and Python `bool` values in numeric slots).
    #[staticmethod]
    fn from_state_dict<'py>(state: &Bound<'py, PyAny>) -> PyResult<Self> {
        if state.downcast::<PyMapping>().is_err() {
            return Err(PyTypeError::new_err(
                "TargetHandle.from_state_dict() expects a mapping",
            ));
        }
        const REQUIRED_KEYS: [&str; 22] = [
            "schema_version",
            "generation",
            "device_kind",
            "shared_limit",
            "dense_peaks",
            "aliases",
            "multiprocessors",
            "clock_hz",
            "memory_bandwidth",
            "memory",
            "l2_bytes",
            "l2_partitions",
            "measured",
            "clocked",
            "int8_triton_gemm",
            "triton_gemm_fusions",
            "dot_merger",
            "vmem_rate",
            "compile_topology",
            "host_links",
            "provenance",
            "provenance_deps",
        ];
        let reject_bool = |v: &Bound<'py, PyAny>, field: &str| -> PyResult<()> {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "TargetHandle state field {field:?} must be numeric or None, not bool"
                )));
            }
            Ok(())
        };

        let mut seen_mask: u32 = 0;
        let mut generation: Option<String> = None;
        let mut device_kind: Option<String> = None;
        let mut shared_limit: Option<i64> = None;
        let mut dense_peaks: Option<Bound<'py, PyAny>> = None;
        let mut aliases: Vec<String> = Vec::new();
        let mut multiprocessors: Option<NonZeroU32> = None;
        let mut clock_hz: Option<f64> = None;
        let mut memory_bandwidth: Option<f64> = None;
        let mut memory: Option<i64> = None;
        let mut l2_bytes: Option<i64> = None;
        let mut l2_partitions: Option<i64> = None;
        let mut measured: Option<Bound<'py, PyAny>> = None;
        let mut clocked: Option<Bound<'py, PyAny>> = None;
        let mut int8_triton_gemm = false;
        let mut triton_gemm_fusions = true;
        let mut dot_merger = false;
        let mut vmem_rate: Option<f64> = None;
        let mut compile_topology: Option<String> = None;
        let mut host_links: Option<Bound<'py, PyAny>> = None;
        let mut provenance: Option<Vec<PyProvenanceRow>> = None;
        let mut provenance_deps: Option<Vec<String>> = None;

        for pair in state.call_method0("items")?.try_iter()? {
            let (k, v): (String, Bound<'py, PyAny>) = pair?.extract()?;
            let Some(bit) = REQUIRED_KEYS.iter().position(|&name| name == k.as_str()) else {
                return Err(PyValueError::new_err(format!(
                    "TargetHandle.from_state_dict() got unexpected key {k:?}"
                )));
            };
            seen_mask |= 1u32 << bit;
            match k.as_str() {
                "schema_version" => {
                    reject_bool(&v, "schema_version")?;
                    let ver: u32 = v.extract()?;
                    if ver != Self::STATE_SCHEMA_VERSION {
                        return Err(PyValueError::new_err(format!(
                            "unsupported TargetHandle state schema_version {ver} (expected {})",
                            Self::STATE_SCHEMA_VERSION
                        )));
                    }
                }
                "generation" => generation = Some(v.extract()?),
                "device_kind" => device_kind = Some(v.extract()?),
                "shared_limit" => {
                    reject_bool(&v, "shared_limit")?;
                    shared_limit = v.extract()?;
                }
                "dense_peaks" => dense_peaks = (!v.is_none()).then_some(v),
                "aliases" => {
                    aliases = if v.is_none() {
                        Vec::new()
                    } else {
                        v.extract()?
                    };
                }
                "multiprocessors" => {
                    reject_bool(&v, "multiprocessors")?;
                    multiprocessors = v.extract()?;
                }
                "clock_hz" => {
                    reject_bool(&v, "clock_hz")?;
                    clock_hz = v.extract()?;
                }
                "memory_bandwidth" => {
                    reject_bool(&v, "memory_bandwidth")?;
                    memory_bandwidth = v.extract()?;
                }
                "memory" => {
                    reject_bool(&v, "memory")?;
                    memory = v.extract()?;
                }
                "l2_bytes" => {
                    reject_bool(&v, "l2_bytes")?;
                    l2_bytes = v.extract()?;
                }
                "l2_partitions" => {
                    reject_bool(&v, "l2_partitions")?;
                    l2_partitions = v.extract()?;
                }
                "measured" => measured = (!v.is_none()).then_some(v),
                "clocked" => clocked = (!v.is_none()).then_some(v),
                "int8_triton_gemm" => int8_triton_gemm = v.extract()?,
                "triton_gemm_fusions" => triton_gemm_fusions = v.extract()?,
                "dot_merger" => dot_merger = v.extract()?,
                "vmem_rate" => {
                    reject_bool(&v, "vmem_rate")?;
                    vmem_rate = v.extract()?;
                }
                "compile_topology" => compile_topology = v.extract()?,
                "host_links" => host_links = (!v.is_none()).then_some(v),
                "provenance" => provenance = v.extract()?,
                "provenance_deps" => provenance_deps = v.extract()?,
                _ => unreachable!(),
            }
        }
        let expected_mask = (1u32 << REQUIRED_KEYS.len()) - 1;
        if seen_mask != expected_mask {
            let missing: Vec<&str> = REQUIRED_KEYS
                .iter()
                .enumerate()
                .filter(|&(bit, _)| (seen_mask & (1u32 << bit)) == 0)
                .map(|(_, &name)| name)
                .collect();
            return Err(PyValueError::new_err(format!(
                "TargetHandle state dict missing required v{} key(s): {}",
                Self::STATE_SCHEMA_VERSION,
                missing.join(", ")
            )));
        }
        Self::new(
            generation.expect("checked in seen_mask"),
            device_kind.expect("checked in seen_mask"),
            shared_limit,
            dense_peaks.as_ref(),
            aliases,
            multiprocessors,
            clock_hz,
            memory_bandwidth,
            memory,
            l2_bytes,
            l2_partitions,
            measured.as_ref(),
            clocked.as_ref(),
            int8_triton_gemm,
            triton_gemm_fusions,
            dot_merger,
            vmem_rate,
            compile_topology,
            host_links.as_ref(),
            provenance,
            provenance_deps,
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let cls = py.get_type::<PyTargetHandle>();
        let s = self.priced.spec();
        let deps = PyList::empty(py);
        for dep in self.provenance_deps.iter() {
            deps.append(dep.as_str().as_ref())?;
        }
        let items: Vec<Py<PyAny>> = vec![
            s.generation.as_str().into_pyobject(py)?.into_any().unbind(),
            s.device_kind.as_str().into_pyobject(py)?.into_any().unbind(),
            s.shared_limit.into_pyobject(py)?.into_any().unbind(),
            self.dense_peaks(py)?.into_any().unbind(),
            s.aliases.clone().into_pyobject(py)?.into_any().unbind(),
            s.multiprocessors
                .map(NonZeroU32::get)
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            s.clock_hz.into_pyobject(py)?.into_any().unbind(),
            s.memory_bandwidth.into_pyobject(py)?.into_any().unbind(),
            s.memory.into_pyobject(py)?.into_any().unbind(),
            s.l2_bytes.into_pyobject(py)?.into_any().unbind(),
            s.l2_partitions.into_pyobject(py)?.into_any().unbind(),
            self.measured(py)?.into_any().unbind(),
            self.clocked(py)?.into_any().unbind(),
            s.int8_triton_gemm.into_pyobject(py)?.to_owned().into_any().unbind(),
            s.triton_gemm_fusions.into_pyobject(py)?.to_owned().into_any().unbind(),
            s.dot_merger.into_pyobject(py)?.to_owned().into_any().unbind(),
            s.vmem_rate.into_pyobject(py)?.into_any().unbind(),
            s.compile_topology.as_deref().into_pyobject(py)?.into_any().unbind(),
            self.host_links(py)?.into_any().unbind(),
            self.provenance(py)?.into_any().unbind(),
            deps.into_any().unbind(),
        ];
        let args = PyTuple::new(py, items)?;
        (cls, args).into_pyobject(py)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.priced.spec())
    }
}

pub(crate) fn extract_target<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PyRef<'py, PyTargetHandle>> {
    if let Ok(h) = obj.extract::<PyRef<'py, PyTargetHandle>>() {
        return Ok(h);
    }
    obj.getattr("_rime_handle")?.extract::<PyRef<'py, PyTargetHandle>>()
}

#[pyfunction]
fn facts_capability(generation: &str) -> Option<(u32, u32)> {
    catalog::capability(generation)
}

#[pyfunction]
fn facts_architecture_for(generation: &str) -> Option<PyArchitecture> {
    catalog::architecture_for(generation).map(|inner| PyArchitecture { inner })
}

#[pyfunction]
fn facts_family_for(generation: &str) -> Option<String> {
    catalog::family_for(generation)
}

fn target_handle_from_catalog(target: CatalogTarget) -> PyResult<PyTargetHandle> {
    PyTargetHandle::from_spec(target.spec, target.provenance_deps)
}

#[pyfunction]
fn facts_catalog_targets<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (gen_key, target) in catalog::catalog_targets_with_deps() {
        out.set_item(gen_key, target_handle_from_catalog(target)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn facts_catalog_skus<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for ((sku_id, isa), target) in catalog::catalog_skus_with_deps() {
        out.set_item((sku_id, isa), target_handle_from_catalog(target)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn facts_target_by_sku(sku_id: &str, isa: &str) -> PyResult<PyTargetHandle> {
    let target = catalog::target_with_deps_by_sku(sku_id, isa).map_err(val_err)?;
    target_handle_from_catalog(target)
}

#[pyfunction]
fn facts_sku_bounds_summary<'py>(py: Python<'py>, sku: &str) -> PyResult<Bound<'py, PyDict>> {
    let bounds = SkuBounds::for_sku(sku).map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("sku", bounds.sku)?;
    d.set_item("sms", bounds.sms)?;
    d.set_item("smsps", bounds.smsps)?;
    d.set_item("clock_mhz", bounds.clock_mhz)?;
    d.set_item(
        "dram_bytes_per_cycle",
        bounds.dram.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "l2_bytes_per_cycle",
        bounds.l2.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "l1_bytes_per_cycle",
        bounds.l1.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "sm_in_bytes_per_cycle",
        bounds.sm_in.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "tma_bytes_per_cycle",
        bounds.tma_issue.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "tensor_macs_16_per_cycle",
        bounds.tensor_macs_16.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "tensor_macs_tf32_per_cycle",
        bounds.tensor_macs_tf32.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "tensor_macs_8_per_cycle",
        bounds.tensor_macs_8.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "tensor_macs_4_per_cycle",
        bounds.tensor_macs_4.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    d.set_item(
        "tensor_macs_4_k96_per_cycle",
        bounds.tensor_macs_4_k96.as_ref().map(|r| r.capacity.aggregate_per_cycle_f64()),
    )?;
    let pipes = PyDict::new(py);
    for (op, p) in &bounds.pipes {
        pipes.set_item(op, (p.instances, p.interval))?;
    }
    d.set_item("pipes", pipes)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (sku, spec, **kwargs))]
fn facts_sku_roofline_bound<'py>(
    py: Python<'py>,
    sku: &str,
    spec: &str,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = SkuBounds::for_sku(sku).map_err(val_err)?;
    let mut demands = WorkloadDemands::default();
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let name: String = k.extract()?;
            match name.as_str() {
                "dram_bytes" => demands.dram_bytes = v.extract()?,
                "l2_bytes" => demands.l2_bytes = v.extract()?,
                "l1_bytes" => demands.l1_bytes = v.extract()?,
                "sm_in_bytes" => demands.sm_in_bytes = v.extract()?,
                "tma_bytes" => demands.tma_bytes = v.extract()?,
                "macs_16" => demands.macs_16 = v.extract()?,
                "macs_tf32" => demands.macs_tf32 = v.extract()?,
                "macs_8" => demands.macs_8 = v.extract()?,
                "macs_4" => demands.macs_4 = v.extract()?,
                "macs_4_k96" => demands.macs_4_k96 = v.extract()?,
                "macs_f64" => demands.macs_f64 = v.extract()?,
                "issued_warps" => demands.issued_warps = v.extract()?,
                "pipe_warps" => demands.pipe_warps = v.extract()?,
                "chain_latencies" => demands.chain_latencies = v.extract()?,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "facts_sku_roofline_bound() got unexpected keyword argument {other:?}"
                    )));
                }
            }
        }
    }
    let bound = bounds.roofline_bound(spec, &demands).map_err(val_err)?;
    let total_cycles = bound.cycles().map_err(val_err)?;
    let binding = bound
        .binding()
        .map_err(val_err)?
        .map(|(t, _)| t.resource.clone());
    let terms = PyList::empty(py);
    for t in &bound.terms {
        let cyc = t.demand.cycles().map_err(val_err)?;
        terms.append((&t.resource, &t.unit, cyc, bounds.cycles_to_seconds(cyc)))?;
    }
    let out = PyDict::new(py);
    out.set_item("spec", &bound.spec)?;
    out.set_item("gpu", &bound.gpu)?;
    out.set_item("cycles", total_cycles)?;
    out.set_item("seconds", bounds.cycles_to_seconds(total_cycles))?;
    out.set_item("binding", binding)?;
    out.set_item("terms", terms)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (estimates, min_prob_best=0.05, num_draws=256, seed=0))]
fn facts_select_candidates(
    estimates: Vec<PyResidualEstimate>,
    min_prob_best: f64,
    num_draws: usize,
    seed: u64,
) -> PyResult<PyCandidateSelection> {
    let raw: Vec<ResidualEstimate> = estimates.into_iter().map(|e| e.inner).collect();
    let inner = select_candidates(&raw, min_prob_best, num_draws, seed).map_err(val_err)?;
    Ok(PyCandidateSelection { inner })
}

#[pyfunction]
fn facts_is_free_primitive(prim_name: &str) -> bool {
    op_work::is_free_prim(prim_name)
}

#[pyfunction]
fn facts_operation_prim_names() -> Vec<&'static str> {
    op_work::OPERATION_PRIMS.to_vec()
}

#[pyfunction]
fn facts_reduction_prim_names() -> Vec<&'static str> {
    op_work::REDUCTION_PRIMS.to_vec()
}

#[pyfunction]
fn facts_special_prim_names() -> Vec<&'static str> {
    op_work::SPECIAL_PRIMS.to_vec()
}

#[pyfunction]
fn facts_extra_elementwise_prim_names() -> Vec<&'static str> {
    op_work::EXTRA_ELEMENTWISE_PRIMS.to_vec()
}

#[pyfunction]
fn facts_form_prim_names() -> Vec<&'static str> {
    op_work::FORM_PRIMS.to_vec()
}

#[pyfunction]
fn facts_dtype_lossless_in(src_name: &str, dst_name: &str) -> bool {
    op_work::dtype_lossless_in(src_name, dst_name)
}

#[pyfunction]
fn facts_dtype_round_trips_in(src_name: &str, dst_name: &str) -> bool {
    op_work::dtype_round_trips_in(src_name, dst_name)
}

#[pyfunction]
fn reconcile_nvgpu_lean_facts<'py>(
    py: Python<'py>,
    json_text: &str,
    sku_id: &str,
    isa: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let rep = nvgpu_lean::reconcile_facts_json(json_text, sku_id, isa).map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("sku_id", rep.sku_id)?;
    d.set_item("target_isa", rep.target_isa)?;
    d.set_item("target_generation", rep.target_generation)?;
    d.set_item("target_device_kind", rep.target_device_kind)?;
    d.set_item("json_part", rep.json_part)?;
    d.set_item("native_rows", rep.native_rows)?;
    let kind_counts = PyDict::new(py);
    for (k, v) in rep.kind_counts {
        kind_counts.set_item(k, v)?;
    }
    d.set_item("kind_counts", kind_counts)?;
    d.set_item("row_kinds", rep.row_kinds)?;
    d.set_item("borrowed_rows", rep.borrowed_rows)?;
    let conflicts = PyList::empty(py);
    for c in rep.conflicts {
        let cd = PyDict::new(py);
        cd.set_item("field", c.field)?;
        cd.set_item("json_value", c.json_value)?;
        cd.set_item("catalog_value", c.catalog_value)?;
        cd.set_item("measured_on", c.measured_on)?;
        cd.set_item("reason", c.reason)?;
        conflicts.append(cd)?;
    }
    d.set_item("conflicts", conflicts)?;
    Ok(d)
}

#[pyfunction]
fn facts_followed<'py>(
    py: Python<'py>,
    first: Vec<PyChain>,
    then: Vec<PyChain>,
) -> PyResult<Bound<'py, PyTuple>> {
    let a: Vec<Chain> = first.into_iter().map(|c| c.inner).collect();
    let b: Vec<Chain> = then.into_iter().map(|c| c.inner).collect();
    let out: Vec<PyChain> = work::followed_chains(&a, &b)
        .map_err(val_err)?
        .into_iter()
        .map(|inner| PyChain { inner })
        .collect();
    PyTuple::new(py, out)
}

#[pyfunction]
fn facts_repeated(w: &PyWork, count: f64) -> PyWork {
    PyWork {
        inner: w.inner.repeated(count),
    }
}

#[pyfunction]
fn facts_most(works: Vec<PyWork>) -> PyResult<PyWork> {
    let ws: Vec<Work> = works.into_iter().map(|w| w.inner).collect();
    Ok(PyWork {
        inner: work::most_works(&ws).map_err(val_err)?,
    })
}

#[pyfunction]
fn facts_multiplied(field: &str, flops: f64) -> PyResult<PyWork> {
    work::multiplied(field, flops)
        .map(|inner| PyWork { inner })
        .map_err(val_err)
}

#[pyfunction]
fn facts_issued(w: &PyWork) -> f64 {
    w.inner.issued()
}

#[pyfunction]
fn facts_nvfp4_product(rows_columns: i64, depth: i64, wide: bool) -> PyWork {
    PyWork {
        inner: work::nvfp4_product(rows_columns, depth, wide),
    }
}

#[pyfunction]
#[pyo3(signature = (target, *, device))]
fn facts_rates(target: &Bound<'_, PyAny>, device: bool) -> PyResult<PyRates> {
    let handle = extract_target(target)?;
    Ok(PyRates {
        inner: *handle.priced.rates(device),
    })
}

#[pyfunction]
fn facts_core_rates(target: &Bound<'_, PyAny>) -> PyResult<PyRates> {
    let handle = extract_target(target)?;
    Ok(PyRates {
        inner: *handle.priced.core_rates(),
    })
}

#[pyfunction]
fn facts_units<'py>(
    py: Python<'py>,
    w: &PyWork,
    at: &PyRates,
) -> PyResult<(PyUnitSeconds, Bound<'py, PyTuple>)> {
    let (u, unpriced) = work::units(&w.inner, &at.inner);
    Ok((PyUnitSeconds { inner: u }, PyTuple::new(py, unpriced)?))
}

#[pyfunction]
#[pyo3(signature = (w, at, target, *, held))]
fn facts_latency_bound(
    w: &PyWork,
    at: &PyRates,
    target: &Bound<'_, PyAny>,
    held: f64,
) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::latency_bound(&w.inner, &at.inner, handle.priced.spec(), held))
}

#[pyfunction]
fn facts_spanned(w: &PyWork, latency: Option<f64>) -> (f64, f64) {
    work::spanned(&w.inner, latency)
}

#[pyfunction]
#[pyo3(signature = (target, *, device))]
fn facts_step_latency(target: &Bound<'_, PyAny>, device: bool) -> PyResult<Option<f64>> {
    let handle = extract_target(target)?;
    Ok(work::step_latency(handle.priced.spec(), device))
}

#[pyfunction]
fn facts_path(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::path(&w.inner, handle.priced.spec()))
}

#[pyfunction]
fn facts_chained(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::chained(&w.inner, handle.priced.spec()))
}

#[pyfunction]
fn facts_waited_whole(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::waited_whole(&w.inner, handle.priced.spec()))
}

#[pyfunction]
fn facts_core_computed(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::core_computed(&w.inner, &handle.priced))
}

#[pyfunction]
fn facts_copy_exposed(copied: f64, ran: f64, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::copy_exposed(copied, ran, &handle.priced))
}

#[pyfunction]
fn facts_grouped(on_units: &PyUnitSeconds, target: &Bound<'_, PyAny>) -> PyResult<PyUnitSeconds> {
    let handle = extract_target(target)?;
    Ok(PyUnitSeconds {
        inner: work::grouped(on_units.inner, handle.priced.spec()),
    })
}

#[pyfunction]
#[pyo3(signature = (on_units, target, waited=0.0))]
fn facts_overlapped(
    on_units: &PyUnitSeconds,
    target: &Bound<'_, PyAny>,
    waited: f64,
) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::overlapped(on_units.inner, handle.priced.spec(), waited))
}

#[pyfunction]
fn facts_walked(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::walked(&w.inner, &handle.priced))
}

#[pyfunction]
fn facts_seconds(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::seconds(&w.inner, &handle.priced))
}

#[pyfunction]
fn facts_wave(multiprocessors: Option<NonZeroU32>, resident: i64) -> NonZeroU64 {
    work::wave(multiprocessors, resident)
}

#[pyfunction]
fn facts_spread_int(programs: i64, over: NonZeroU64) -> i64 {
    work::spread(programs, over)
}

#[pyfunction]
#[pyo3(signature = (blocks, programs, wave_size, fewest=1, each=0, joined=0))]
fn facts_waved_spans(
    blocks: u64,
    programs: u64,
    wave_size: NonZeroU64,
    fewest: u64,
    each: u64,
    joined: u64,
) -> NonZeroU64 {
    work::waved_spans(blocks, each, joined, programs, wave_size, fewest)
}

#[pyfunction]
fn facts_sharing(programs: i64, resident: i64, target: &Bound<'_, PyAny>) -> PyResult<i64> {
    let handle = extract_target(target)?;
    Ok(work::sharing(programs, resident, handle.priced.spec()))
}

#[pyfunction]
fn facts_busiest_programs(programs: i64, wave_size: NonZeroU64, multiprocessors: NonZeroU32) -> i64 {
    work::busiest_programs(programs, wave_size, multiprocessors)
}

#[pyfunction]
fn facts_streamed(
    per_program_bytes: f64,
    busiest: i64,
    bandwidth: f64,
    multiprocessors: NonZeroU32,
) -> PyResult<f64> {
    let bandwidth = rate_of("bandwidth", bandwidth)?;
    Ok(work::streamed(per_program_bytes, busiest, bandwidth, multiprocessors))
}

#[pyfunction]
#[pyo3(signature = (w, programs, target, *, resident=1, warps=0.0, serial=None))]
fn facts_launch_seconds(
    w: &PyWork,
    programs: i64,
    target: &Bound<'_, PyAny>,
    resident: i64,
    warps: f64,
    serial: Option<PySerial>,
) -> PyResult<f64> {
    let handle = extract_target(target)?;
    Ok(work::launch_seconds(
        &w.inner,
        programs,
        &handle.priced,
        resident,
        warps,
        serial.map(|s| s.inner),
    ))
}

#[pyfunction]
#[pyo3(signature = (w, target, *, calibrated = true))]
fn facts_fused_pieces<'py>(
    py: Python<'py>,
    w: &PyWork,
    target: &Bound<'_, PyAny>,
    calibrated: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let handle = extract_target(target)?;
    let sched = FusedSchedule {
        facts: &handle.priced,
    };
    let pieces = if calibrated {
        sched.pieces(&w.inner)
    } else {
        sched.analytic_pieces(&w.inner)
    };
    PyTuple::new(py, pieces)
}

#[pyfunction]
#[pyo3(signature = (w, target, *, calibrated = true))]
fn facts_fused_spanned(w: &PyWork, target: &Bound<'_, PyAny>, calibrated: bool) -> PyResult<f64> {
    let handle = extract_target(target)?;
    let sched = FusedSchedule {
        facts: &handle.priced,
    };
    Ok(if calibrated {
        sched.spanned(&w.inner)
    } else {
        sched.analytic_spanned(&w.inner)
    })
}

#[pyfunction]
fn facts_fused_unpriced<'py>(
    py: Python<'py>,
    w: &PyWork,
    target: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let handle = extract_target(target)?;
    let sched = FusedSchedule {
        facts: &handle.priced,
    };
    PyTuple::new(py, sched.unpriced(&w.inner))
}

#[pyfunction]
fn facts_walk_pieces<'py>(
    py: Python<'py>,
    w: &PyWork,
    target: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let handle = extract_target(target)?;
    let sched = WalkSchedule {
        facts: &handle.priced,
    };
    PyTuple::new(py, sched.pieces(&w.inner))
}

#[pyfunction]
fn facts_walk_unpriced<'py>(
    py: Python<'py>,
    w: &PyWork,
    target: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let handle = extract_target(target)?;
    let sched = WalkSchedule {
        facts: &handle.priced,
    };
    PyTuple::new(py, sched.unpriced(&w.inner))
}

#[pyfunction]
fn facts_walk_tiebreak(w: &PyWork, target: &Bound<'_, PyAny>) -> PyResult<f64> {
    let handle = extract_target(target)?;
    let sched = WalkSchedule {
        facts: &handle.priced,
    };
    Ok(sched.tiebreak(&w.inner))
}

#[pyfunction]
fn facts_cheaper_values(
    form_value: f64,
    form_unpriced: Vec<f64>,
    than_value: f64,
    than_unpriced: Vec<f64>,
) -> bool {
    work::cheaper_values(form_value, &form_unpriced, than_value, &than_unpriced)
}

#[pyfunction]
fn facts_mosaic_division() -> PyWork {
    PyWork {
        inner: work::mosaic_division(),
    }
}

#[pyfunction]
fn facts_ieee_division() -> PyWork {
    PyWork {
        inner: work::ieee_division(),
    }
}

#[pyfunction]
fn facts_polynomial_form(prim_name: &str) -> Option<PyWork> {
    work::polynomial_form(prim_name).map(|inner| PyWork { inner })
}

#[pyfunction]
fn facts_kernel_form(kind: Option<&str>, prim_name: &str) -> PyResult<Option<PyWork>> {
    let fk = parse_forms_kind(kind)?;
    Ok(work::kernel_form(fk, prim_name).map(|inner| PyWork { inner }))
}

#[pyfunction]
fn facts_xla_form(prim_name: &str) -> Option<PyWork> {
    work::xla_form(prim_name).map(|inner| PyWork { inner })
}

#[pyfunction]
fn facts_conversion_form(src_dtype: &str, dst_dtype: &str) -> Option<PyWork> {
    work::conversion_form(src_dtype, dst_dtype).map(|inner| PyWork { inner })
}

#[pyfunction]
fn facts_software_division(is_cuda_mp: bool, kind: Option<&str>) -> PyResult<PyWork> {
    let fk = parse_forms_kind(kind)?;
    Ok(PyWork {
        inner: work::software_division_work(is_cuda_mp, fk),
    })
}

#[pyfunction]
fn facts_tpu_passes(precision_name: &str) -> Option<i64> {
    work::tpu_passes(precision_name)
}

#[pyfunction]
fn facts_tpu_algorithm_precision(preset_name: &str) -> Option<&'static str> {
    work::tpu_algorithm_precision(preset_name)
}

#[pyfunction]
fn facts_mode_work_field(mode: &str) -> &'static str {
    work::mode_work_field(mode)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (target, dot_arith, tpu_preset_name, lhs_dtype, rhs_dtype, precision_names, asks_default))]
fn facts_product_mode(
    target: &Bound<'_, PyAny>,
    dot_arith: Option<(bool, u8, u8, u32)>,
    tpu_preset_name: Option<&str>,
    lhs_dtype: &str,
    rhs_dtype: &str,
    precision_names: Vec<String>,
    asks_default: bool,
) -> PyResult<(&'static str, i64)> {
    let handle = extract_target(target)?;
    let arith = dot_arith.map(|(tf32, lhs_bits, rhs_bits, operations)| DotArithmeticSpec {
        tf32,
        lhs_bits,
        rhs_bits,
        operations,
    });
    let prec_refs: Vec<&str> = precision_names.iter().map(String::as_str).collect();
    op_work::product_mode_rules(
        handle.priced.spec(),
        arith,
        tpu_preset_name,
        lhs_dtype,
        rhs_dtype,
        &prec_refs,
        asks_default,
    )
    .map_err(val_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prim_name,
    in_dtypes,
    in_elements,
    out_dtypes,
    out_elements,
    target,
    forms_kind=None,
    custom_form_override=None,
    fp32_override=None,
    reduce_precision_bits=None,
    int_pow_exponent=None,
    convert_new_dtype=None,
    dot_contracted_elements=None,
    dot_arith=None,
    dot_tpu_preset=None,
    dot_precision_names=vec![],
    dot_asks_default=false,
))]
fn facts_operation_work(
    prim_name: &str,
    in_dtypes: Vec<String>,
    in_elements: Vec<f64>,
    out_dtypes: Vec<String>,
    out_elements: Vec<f64>,
    target: &Bound<'_, PyAny>,
    forms_kind: Option<&str>,
    custom_form_override: Option<PyRef<'_, PyWork>>,
    fp32_override: Option<bool>,
    reduce_precision_bits: Option<(u32, u32)>,
    int_pow_exponent: Option<i64>,
    convert_new_dtype: Option<&str>,
    dot_contracted_elements: Option<f64>,
    dot_arith: Option<(bool, u8, u8, u32)>,
    dot_tpu_preset: Option<&str>,
    dot_precision_names: Vec<String>,
    dot_asks_default: bool,
) -> PyResult<PyWork> {
    let handle = extract_target(target)?;
    let in_dt_refs: Vec<&str> = in_dtypes.iter().map(String::as_str).collect();
    let out_dt_refs: Vec<&str> = out_dtypes.iter().map(String::as_str).collect();
    let prec_refs: Vec<&str> = dot_precision_names.iter().map(String::as_str).collect();
    let arith = dot_arith.map(|(tf32, lhs_bits, rhs_bits, operations)| DotArithmeticSpec {
        tf32,
        lhs_bits,
        rhs_bits,
        operations,
    });
    let req = OpWorkRequest {
        prim_name,
        in_dtypes: &in_dt_refs,
        in_elements: &in_elements,
        out_dtypes: &out_dt_refs,
        out_elements: &out_elements,
        forms_table: FormsTable::from_name(forms_kind),
        custom_form_override: custom_form_override.as_ref().map(|w| &w.inner),
        fp32_override,
        reduce_precision_bits,
        int_pow_exponent,
        convert_new_dtype,
        dot_contracted_elements,
        dot_arith: arith,
        dot_tpu_preset,
        dot_precision_names: &prec_refs,
        dot_asks_default,
    };
    let inner = op_work::operation_work_rules(&req, handle.priced.spec()).map_err(val_err)?;
    Ok(PyWork { inner })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn facts_laid_reduction(
    prim_name: &str,
    dtype_name: &str,
    capability: Option<(u8, u8)>,
    warp_spread_in: u64,
    warp_spread_out: u64,
    lane_spread_in: u64,
    lane_spread_out: u64,
    every_lane: bool,
    given_elements: u64,
    kept_elements: u64,
    kept_registers: u64,
    reduced_vector_length: u64,
    threads: u64,
) -> Option<PyWork> {
    op_work::laid_reduction_work(
        prim_name,
        dtype_name,
        capability,
        warp_spread_in,
        warp_spread_out,
        lane_spread_in,
        lane_spread_out,
        every_lane,
        given_elements,
        kept_elements,
        kept_registers,
        reduced_vector_length,
        threads,
    )
    .map(|inner| PyWork { inner })
}

pub fn register_facts(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CUDA_EXPONENTIALS", catalog::CUDA_EXPONENTIALS)?;
    m.add("INTEGER_PER_CLOCK", catalog::INTEGER_PER_CLOCK)?;
    m.add("SHARED_BUDGET", catalog::SHARED_BUDGET)?;
    m.add("SETMAXNREG", PyRegisterRaises { inner: SETMAXNREG })?;
    m.add("SUMMED_UNITS", work::SUMMED_UNITS.to_vec())?;
    m.add("ISSUED_UNITS", work::ISSUED_UNITS.to_vec())?;
    m.add("RESIDUAL_FEATURE_NAMES", gbdt::RESIDUAL_FEATURE_NAMES.to_vec())?;

    m.add_class::<PyRegisterRaises>()?;
    m.add_class::<PyControl>()?;
    m.add_class::<PyMultiprocessor>()?;
    m.add_class::<PyArchitecture>()?;
    m.add_class::<PyResidualEstimate>()?;
    m.add_class::<PyCandidateSelection>()?;
    m.add_class::<PyResidualCalibrator>()?;
    m.add_class::<PyHeldOutReport>()?;
    m.add_class::<PyChain>()?;
    m.add_class::<PyWork>()?;
    m.add_class::<PyRates>()?;
    m.add_class::<PyUnitSeconds>()?;
    m.add_class::<PySerial>()?;
    m.add_class::<PyTargetHandle>()?;

    register_pyfunctions!(
        m,
        facts_capability,
        facts_architecture_for,
        facts_family_for,
        facts_catalog_targets,
        facts_catalog_skus,
        facts_target_by_sku,
        facts_sku_of,
        facts_resolve_generation,
        facts_has_pinned_facts,
        facts_sku_bounds_summary,
        facts_sku_roofline_bound,
        facts_select_candidates,
        facts_held_out_report,
        facts_extract_residual_features,
        facts_quote,
        facts_calibrated_seconds,
        facts_quote_emitted,
        facts_rank_key,
        facts_is_free_primitive,
        facts_operation_prim_names,
        facts_reduction_prim_names,
        facts_special_prim_names,
        facts_extra_elementwise_prim_names,
        facts_form_prim_names,
        facts_dtype_lossless_in,
        facts_dtype_round_trips_in,
        reconcile_nvgpu_lean_facts,
        facts_followed,
        facts_repeated,
        facts_most,
        facts_multiplied,
        facts_issued,
        facts_nvfp4_product,
        facts_rates,
        facts_core_rates,
        facts_units,
        facts_latency_bound,
        facts_spanned,
        facts_step_latency,
        facts_path,
        facts_chained,
        facts_waited_whole,
        facts_core_computed,
        facts_copy_exposed,
        facts_grouped,
        facts_overlapped,
        facts_walked,
        facts_seconds,
        facts_wave,
        facts_spread_int,
        facts_waved_spans,
        facts_sharing,
        facts_busiest_programs,
        facts_streamed,
        facts_launch_seconds,
        facts_fused_pieces,
        facts_fused_spanned,
        facts_fused_unpriced,
        facts_walk_pieces,
        facts_walk_unpriced,
        facts_walk_tiebreak,
        facts_cheaper_values,
        facts_mosaic_division,
        facts_ieee_division,
        facts_polynomial_form,
        facts_kernel_form,
        facts_xla_form,
        facts_conversion_form,
        facts_software_division,
        facts_tpu_passes,
        facts_tpu_algorithm_precision,
        facts_mode_work_field,
        facts_product_mode,
        facts_operation_work,
        facts_laid_reduction,
    );
    Ok(())
}
