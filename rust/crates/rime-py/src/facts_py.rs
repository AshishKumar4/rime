//! PyO3 `abi3-py312` bindings for `rime-facts`: unified `TargetCatalog`, `nvgpu-lean`
//! reconciler, native Rust `Work`/`Chain`/`Rates`/`UnitSeconds`/`Serial`/`Multiprocessor` types,
//! and the single shared hardware pricing engine.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::{NonZeroU32, NonZeroU64};

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use rime_facts::catalog::{
    self, Architecture, Clocked, Control, Measured, Multiprocessor, RegisterRaises, SETMAXNREG,
    TargetSpec,
};
use rime_facts::nvgpu_lean;
use rime_facts::op_work::{self, DotArithmeticSpec, FormsTable, OpWorkRequest};
use rime_facts::work::{
    self, Chain, FusedSchedule, KernelFormsKind, PricedTarget, Rate, Rates, Serial, UnitSeconds,
    WalkSchedule, Work,
};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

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
        chains=vec![]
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
    ) -> Self {
        Self {
            inner: Work {
                flops,
                operations,
                exponentials,
                conversions,
                device_bytes,
                l2_bytes,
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

/// Native Rust handle holding a target prepared for pricing (`PricedTarget`): its facts, read in
/// O(1), and its units' rates, derived once.
#[pyclass(name = "TargetHandle", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyTargetHandle {
    pub priced: PricedTarget,
}

#[pymethods]
impl PyTargetHandle {
    #[new]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        generation,
        device_kind,
        shared_limit=None,
        dense_peaks=BTreeMap::new(),
        aliases=vec![],
        multiprocessors=None,
        clock_hz=None,
        memory_bandwidth=None,
        memory=None,
        l2_bytes=None,
        l2_partitions=None,
        measured=BTreeMap::new(),
        clocked=BTreeMap::new(),
        int8_triton_gemm=false,
        triton_gemm_fusions=true,
        dot_merger=false,
        vmem_rate=None,
        compile_topology=None,
        host_links=BTreeMap::new()
    ))]
    fn new(
        generation: String,
        device_kind: String,
        shared_limit: Option<i64>,
        dense_peaks: BTreeMap<String, BTreeMap<String, f64>>,
        aliases: Vec<String>,
        multiprocessors: Option<NonZeroU32>,
        clock_hz: Option<f64>,
        memory_bandwidth: Option<f64>,
        memory: Option<i64>,
        l2_bytes: Option<i64>,
        l2_partitions: Option<i64>,
        measured: BTreeMap<
            String,
            (
                Option<f64>,
                Option<f64>,
                Option<f64>,
                Option<f64>,
                Option<f64>,
                Option<f64>,
                Option<(f64, f64)>,
                bool,
            ),
        >,
        clocked: BTreeMap<
            String,
            (
                Option<f64>,
                Option<f64>,
                Option<(f64, f64)>,
                Option<f64>,
                Option<(f64, f64)>,
                Option<(f64, f64)>,
                Option<(f64, f64)>,
                Option<(f64, f64)>,
                Option<(f64, f64)>,
                Option<(f64, f64)>,
            ),
        >,
        int8_triton_gemm: bool,
        triton_gemm_fusions: bool,
        dot_merger: bool,
        vmem_rate: Option<f64>,
        compile_topology: Option<String>,
        host_links: BTreeMap<String, f64>,
    ) -> PyResult<Self> {
        let measured_map = measured
            .into_iter()
            .map(
                |(k, (fixed, bps, launch, handoff, loaded_clock, l2_bps, copy, summed_walks))| {
                    (
                        k,
                        Measured {
                            fixed,
                            bytes_per_second: bps,
                            launch,
                            handoff,
                            loaded_clock,
                            l2_bytes_per_second: l2_bps,
                            copy,
                            summed_walks,
                        },
                    )
                },
            )
            .collect();
        let clocked_map = clocked
            .into_iter()
            .map(
                |(
                    k,
                    (step, kernel_step, product, barrier, copy, mma, fence, store, store_reduce, gather),
                )| {
                    (
                        k,
                        Clocked {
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
                        },
                    )
                },
            )
            .collect();
        let spec = TargetSpec {
            generation,
            device_kind,
            shared_limit,
            dense_peaks,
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
            host_links,
            provenance: Vec::new(),
        };
        Ok(Self {
            priced: PricedTarget::new(spec).map_err(val_err)?,
        })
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

fn arch_to_pydict<'py>(py: Python<'py>, arch: &Architecture) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("issuers", PyTuple::new(py, &arch.legality.issuers)?)?;
    d.set_item("tensor_rates", &arch.rates.tensor_rates)?;
    d.set_item(
        "multiprocessor",
        arch.multiprocessor
            .map(|inner| PyMultiprocessor { inner }),
    )?;
    d.set_item("vector_per_clock", arch.rates.vector_per_clock)?;
    d.set_item("exponentials_per_clock", arch.rates.exponentials_per_clock)?;
    d.set_item("integer_per_clock", arch.rates.integer_per_clock)?;
    d.set_item(
        "integer_multiply_adds_per_clock",
        arch.rates.integer_multiply_adds_per_clock,
    )?;
    d.set_item(
        "global_reduction_requests_per_clock",
        arch.rates.global_reduction_requests_per_clock,
    )?;
    d.set_item(
        "whole_reduction_requests_per_clock",
        arch.rates.whole_reduction_requests_per_clock,
    )?;
    d.set_item(
        "pair_reduction_requests_per_clock",
        arch.rates.pair_reduction_requests_per_clock,
    )?;
    d.set_item(
        "l2_reduction_bytes_per_clock",
        arch.rates.l2_reduction_bytes_per_clock,
    )?;
    d.set_item("l2_shares_reductions", arch.rates.l2_shares_reductions)?;
    d.set_item("control", arch.control.map(|inner| PyControl { inner }))?;
    d.set_item("tma", arch.legality.tma)?;
    d.set_item("dependent_launch", arch.legality.dependent_launch)?;
    d.set_item("tmem_columns", arch.legality.tmem_columns)?;
    d.set_item("scoped_vmem", arch.legality.scoped_vmem)?;
    d.set_item("vmem_bytes", arch.legality.vmem_bytes)?;
    d.set_item("deep_left_copy", arch.legality.deep_left_copy)?;
    d.set_item("cluster", arch.legality.cluster)?;
    d.set_item(
        "portable_max_cluster_ctas",
        arch.legality.portable_max_cluster_ctas,
    )?;
    d.set_item(
        "nonportable_max_cluster_ctas",
        arch.legality.nonportable_max_cluster_ctas,
    )?;
    d.set_item("block_scales", arch.legality.block_scales)?;
    d.set_item("float16", arch.legality.float16)?;
    d.set_item("fp32_by_bf16_precise", arch.legality.fp32_by_bf16_precise)?;
    d.set_item("accurate_exp", arch.legality.accurate_exp)?;
    Ok(d)
}

#[pyfunction]
fn facts_capability(generation: &str) -> Option<(u32, u32)> {
    catalog::capability(generation)
}

#[pyfunction]
fn facts_architecture_for<'py>(
    py: Python<'py>,
    generation: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    match catalog::architecture_for(generation) {
        None => Ok(None),
        Some(arch) => Ok(Some(arch_to_pydict(py, &arch)?)),
    }
}

#[pyfunction]
fn facts_family_for(generation: &str) -> Option<String> {
    catalog::family_for(generation)
}

fn target_spec_to_pydict<'py>(py: Python<'py>, spec: &TargetSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("generation", &spec.generation)?;
    d.set_item("device_kind", &spec.device_kind)?;
    d.set_item("shared_limit", spec.shared_limit)?;
    d.set_item("dense_peaks", &spec.dense_peaks)?;
    d.set_item("aliases", PyTuple::new(py, &spec.aliases)?)?;
    d.set_item("multiprocessors", spec.multiprocessors)?;
    d.set_item("clock_hz", spec.clock_hz)?;
    d.set_item("memory_bandwidth", spec.memory_bandwidth)?;
    d.set_item("memory", spec.memory)?;
    d.set_item("l2_bytes", spec.l2_bytes)?;
    d.set_item("l2_partitions", spec.l2_partitions)?;

    let mdict = PyDict::new(py);
    for (k, m) in &spec.measured {
        mdict.set_item(
            k,
            (
                m.fixed,
                m.bytes_per_second,
                m.launch,
                m.handoff,
                m.loaded_clock,
                m.l2_bytes_per_second,
                m.copy,
                m.summed_walks,
            ),
        )?;
    }
    d.set_item("measured", mdict)?;

    let cdict = PyDict::new(py);
    for (k, c) in &spec.clocked {
        cdict.set_item(
            k,
            (
                c.step,
                c.kernel_step,
                c.product,
                c.barrier,
                c.copy,
                c.mma,
                c.fence,
                c.store,
                c.store_reduce,
                c.gather,
            ),
        )?;
    }
    d.set_item("clocked", cdict)?;
    d.set_item("int8_triton_gemm", spec.int8_triton_gemm)?;
    d.set_item("triton_gemm_fusions", spec.triton_gemm_fusions)?;
    d.set_item("dot_merger", spec.dot_merger)?;
    d.set_item("vmem_rate", spec.vmem_rate)?;
    d.set_item("compile_topology", &spec.compile_topology)?;
    d.set_item("host_links", &spec.host_links)?;

    let provs = PyList::empty(py);
    for p in &spec.provenance {
        provs.append((
            &p.field,
            p.provenance.kind.as_str(),
            &p.provenance.subject_sku,
            p.provenance.units.as_str(),
            &p.provenance.source,
        ))?;
    }
    d.set_item("provenance", provs)?;
    Ok(d)
}

#[pyfunction]
fn facts_catalog_targets<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (gen_key, spec) in catalog::catalog_targets() {
        out.set_item(gen_key, target_spec_to_pydict(py, &spec)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn facts_catalog_skus<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for ((sku_id, isa), spec) in catalog::catalog_skus() {
        out.set_item((sku_id, isa), target_spec_to_pydict(py, &spec)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn facts_target_by_sku<'py>(
    py: Python<'py>,
    sku_id: &str,
    isa: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = catalog::target_by_sku(sku_id, isa).map_err(val_err)?;
    target_spec_to_pydict(py, &spec)
}

#[pyfunction]
fn facts_is_free_primitive(prim_name: &str) -> bool {
    op_work::is_free_prim(prim_name)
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
#[pyo3(signature = (blocks, programs, wave_size, fewest=1))]
fn facts_waved_spans(blocks: u64, programs: u64, wave_size: NonZeroU64, fewest: u64) -> NonZeroU64 {
    work::waved_spans(blocks, programs, wave_size, fewest)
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
fn facts_fused_pieces<'py>(
    py: Python<'py>,
    w: &PyWork,
    target: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let handle = extract_target(target)?;
    let sched = FusedSchedule {
        facts: &handle.priced,
    };
    PyTuple::new(py, sched.pieces(&w.inner))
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

    m.add_class::<PyRegisterRaises>()?;
    m.add_class::<PyControl>()?;
    m.add_class::<PyMultiprocessor>()?;
    m.add_class::<PyChain>()?;
    m.add_class::<PyWork>()?;
    m.add_class::<PyRates>()?;
    m.add_class::<PyUnitSeconds>()?;
    m.add_class::<PySerial>()?;
    m.add_class::<PyTargetHandle>()?;

    m.add_function(wrap_pyfunction!(facts_capability, m)?)?;
    m.add_function(wrap_pyfunction!(facts_architecture_for, m)?)?;
    m.add_function(wrap_pyfunction!(facts_family_for, m)?)?;
    m.add_function(wrap_pyfunction!(facts_catalog_targets, m)?)?;
    m.add_function(wrap_pyfunction!(facts_catalog_skus, m)?)?;
    m.add_function(wrap_pyfunction!(facts_target_by_sku, m)?)?;
    m.add_function(wrap_pyfunction!(facts_is_free_primitive, m)?)?;
    m.add_function(wrap_pyfunction!(facts_dtype_lossless_in, m)?)?;
    m.add_function(wrap_pyfunction!(facts_dtype_round_trips_in, m)?)?;
    m.add_function(wrap_pyfunction!(reconcile_nvgpu_lean_facts, m)?)?;
    m.add_function(wrap_pyfunction!(facts_followed, m)?)?;
    m.add_function(wrap_pyfunction!(facts_repeated, m)?)?;
    m.add_function(wrap_pyfunction!(facts_most, m)?)?;
    m.add_function(wrap_pyfunction!(facts_multiplied, m)?)?;
    m.add_function(wrap_pyfunction!(facts_issued, m)?)?;
    m.add_function(wrap_pyfunction!(facts_nvfp4_product, m)?)?;
    m.add_function(wrap_pyfunction!(facts_rates, m)?)?;
    m.add_function(wrap_pyfunction!(facts_core_rates, m)?)?;
    m.add_function(wrap_pyfunction!(facts_units, m)?)?;
    m.add_function(wrap_pyfunction!(facts_latency_bound, m)?)?;
    m.add_function(wrap_pyfunction!(facts_spanned, m)?)?;
    m.add_function(wrap_pyfunction!(facts_step_latency, m)?)?;
    m.add_function(wrap_pyfunction!(facts_path, m)?)?;
    m.add_function(wrap_pyfunction!(facts_chained, m)?)?;
    m.add_function(wrap_pyfunction!(facts_waited_whole, m)?)?;
    m.add_function(wrap_pyfunction!(facts_core_computed, m)?)?;
    m.add_function(wrap_pyfunction!(facts_copy_exposed, m)?)?;
    m.add_function(wrap_pyfunction!(facts_grouped, m)?)?;
    m.add_function(wrap_pyfunction!(facts_overlapped, m)?)?;
    m.add_function(wrap_pyfunction!(facts_walked, m)?)?;
    m.add_function(wrap_pyfunction!(facts_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(facts_wave, m)?)?;
    m.add_function(wrap_pyfunction!(facts_spread_int, m)?)?;
    m.add_function(wrap_pyfunction!(facts_waved_spans, m)?)?;
    m.add_function(wrap_pyfunction!(facts_sharing, m)?)?;
    m.add_function(wrap_pyfunction!(facts_busiest_programs, m)?)?;
    m.add_function(wrap_pyfunction!(facts_streamed, m)?)?;
    m.add_function(wrap_pyfunction!(facts_launch_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(facts_fused_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(facts_fused_unpriced, m)?)?;
    m.add_function(wrap_pyfunction!(facts_walk_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(facts_walk_unpriced, m)?)?;
    m.add_function(wrap_pyfunction!(facts_walk_tiebreak, m)?)?;
    m.add_function(wrap_pyfunction!(facts_cheaper_values, m)?)?;
    m.add_function(wrap_pyfunction!(facts_mosaic_division, m)?)?;
    m.add_function(wrap_pyfunction!(facts_ieee_division, m)?)?;
    m.add_function(wrap_pyfunction!(facts_polynomial_form, m)?)?;
    m.add_function(wrap_pyfunction!(facts_kernel_form, m)?)?;
    m.add_function(wrap_pyfunction!(facts_xla_form, m)?)?;
    m.add_function(wrap_pyfunction!(facts_conversion_form, m)?)?;
    m.add_function(wrap_pyfunction!(facts_software_division, m)?)?;
    m.add_function(wrap_pyfunction!(facts_tpu_passes, m)?)?;
    m.add_function(wrap_pyfunction!(facts_tpu_algorithm_precision, m)?)?;
    m.add_function(wrap_pyfunction!(facts_mode_work_field, m)?)?;
    m.add_function(wrap_pyfunction!(facts_product_mode, m)?)?;
    m.add_function(wrap_pyfunction!(facts_operation_work, m)?)?;
    m.add_function(wrap_pyfunction!(facts_laid_reduction, m)?)?;
    Ok(())
}
