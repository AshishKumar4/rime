//! Compiler-owned typed Python view of [`rime_pjrt::plan::Plan`] (`MemoryPlan`, `PlannedTensor`,
//! `TensorLifetime`, `PlannedStep`, `PlannedLoop`), backed by `PJRT_Executable_GetCostAnalysis`
//! (`rime.memory_plan`) on loaded, cache-hit deserialized, and compile-only executables, as well as
//! offline serialized executable bytes.

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyList, PyString, PyTuple};

use crate::errors::val_err;

/// One logical occupant of a storage slot, inclusive at both ends.
#[pyclass(name = "TensorLifetime", module = "_rime", frozen)]
pub struct TensorLifetime {
    #[pyo3(get)]
    storage: usize,
    #[pyo3(get)]
    first: usize,
    #[pyo3(get)]
    last: usize,
    #[pyo3(get)]
    complete: bool,
    #[pyo3(get)]
    name: Option<String>,
    #[pyo3(get)]
    source: Option<String>,
    names: Py<PyTuple>,
}

#[pymethods]
impl TensorLifetime {
    #[getter]
    fn names(&self, py: Python<'_>) -> Py<PyTuple> {
        self.names.clone_ref(py)
    }
}

impl TensorLifetime {
    fn from_rust(py: Python<'_>, life: rime_pjrt::plan::Lifetime) -> PyResult<Py<Self>> {
        let source = rime_pjrt::plan::format_source(&life.origin);
        let names = PyTuple::new(py, &life.origin.names)?.unbind();
        Py::new(
            py,
            Self {
                storage: life.storage,
                first: life.first,
                last: life.last,
                complete: life.complete,
                name: life.origin.name,
                source,
                names,
            },
        )
    }
}

/// A tensor in a Rime memory plan with its storage root, space, geometry, origin, and lifetimes.
#[pyclass(name = "PlannedTensor", module = "_rime", frozen)]
pub struct PlannedTensor {
    #[pyo3(get)]
    storage: usize,
    #[pyo3(get)]
    memory_space: &'static str,
    #[pyo3(get)]
    in_workspace: bool,
    #[pyo3(get)]
    bytes: usize,
    shape: Py<PyTuple>,
    #[pyo3(get)]
    dtype: String,
    #[pyo3(get)]
    kind: &'static str,
    #[pyo3(get)]
    number: Option<usize>,
    #[pyo3(get)]
    first: Option<usize>,
    #[pyo3(get)]
    last: Option<usize>,
    #[pyo3(get)]
    name: Option<String>,
    #[pyo3(get)]
    source: Option<String>,
    names: Py<PyTuple>,
    lifetimes: Py<PyTuple>,
}

#[pymethods]
impl PlannedTensor {
    #[getter]
    fn shape(&self, py: Python<'_>) -> Py<PyTuple> {
        self.shape.clone_ref(py)
    }

    #[getter]
    fn names(&self, py: Python<'_>) -> Py<PyTuple> {
        self.names.clone_ref(py)
    }

    #[getter]
    fn lifetimes(&self, py: Python<'_>) -> Py<PyTuple> {
        self.lifetimes.clone_ref(py)
    }
}

impl PlannedTensor {
    fn from_rust(py: Python<'_>, held: rime_pjrt::plan::Held) -> PyResult<Py<Self>> {
        let shape = PyTuple::new(py, &held.shape)?.unbind();
        let source = rime_pjrt::plan::format_source(&held.origin);
        let names = PyTuple::new(py, &held.origin.names)?.unbind();
        let lives: Vec<Py<TensorLifetime>> = held
            .lifetimes
            .into_iter()
            .map(|life| TensorLifetime::from_rust(py, life))
            .collect::<PyResult<_>>()?;
        let lifetimes = PyTuple::new(py, lives)?.unbind();
        Py::new(
            py,
            Self {
                storage: held.storage,
                memory_space: held.memory_space.name(),
                in_workspace: held.in_workspace,
                bytes: held.bytes,
                shape,
                dtype: held.dtype,
                kind: held.kind,
                number: held.number,
                first: held.used.map(|(f, _)| f),
                last: held.used.map(|(_, l)| l),
                name: held.origin.name,
                source,
                names,
                lifetimes,
            },
        )
    }
}

/// One step in execution order with its operand/result tensor indices and producer names.
#[pyclass(name = "PlannedStep", module = "_rime", frozen)]
pub struct PlannedStep {
    #[pyo3(get)]
    kind: &'static str,
    reads: Py<PyTuple>,
    writes: Py<PyTuple>,
    data_reads: Py<PyTuple>,
    fills: Py<PyTuple>,
    #[pyo3(get)]
    name: Option<String>,
    write_names: Py<PyTuple>,
}

#[pymethods]
impl PlannedStep {
    #[getter]
    fn reads(&self, py: Python<'_>) -> Py<PyTuple> {
        self.reads.clone_ref(py)
    }

    #[getter]
    fn writes(&self, py: Python<'_>) -> Py<PyTuple> {
        self.writes.clone_ref(py)
    }

    #[getter]
    fn data_reads(&self, py: Python<'_>) -> Py<PyTuple> {
        self.data_reads.clone_ref(py)
    }

    #[getter]
    fn fills(&self, py: Python<'_>) -> Py<PyTuple> {
        self.fills.clone_ref(py)
    }

    #[getter]
    fn write_names(&self, py: Python<'_>) -> Py<PyTuple> {
        self.write_names.clone_ref(py)
    }
}

impl PlannedStep {
    fn from_rust(py: Python<'_>, step: rime_pjrt::plan::Said) -> PyResult<Py<Self>> {
        let name = step.name().map(str::to_owned);
        let reads = PyTuple::new(py, &step.reads)?.unbind();
        let writes = PyTuple::new(py, &step.writes)?.unbind();
        let data_reads = PyTuple::new(py, &step.data_reads)?.unbind();
        let fills = PyTuple::new(py, &step.fills)?.unbind();
        let write_names = PyTuple::new(py, &step.write_names)?.unbind();
        Py::new(
            py,
            Self { kind: step.kind, reads, writes, data_reads, fills, name, write_names },
        )
    }
}

/// A counted/dynamic loop spanning `[start, end]` with its stacked state lifetimes.
#[pyclass(name = "PlannedLoop", module = "_rime", frozen)]
pub struct PlannedLoop {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    stacked: Py<PyTuple>,
    stack_lifetimes: Py<PyTuple>,
}

#[pymethods]
impl PlannedLoop {
    #[getter]
    fn stacked(&self, py: Python<'_>) -> Py<PyTuple> {
        self.stacked.clone_ref(py)
    }

    #[getter]
    fn stack_lifetimes(&self, py: Python<'_>) -> Py<PyTuple> {
        self.stack_lifetimes.clone_ref(py)
    }
}

impl PlannedLoop {
    fn from_rust(py: Python<'_>, lp: rime_pjrt::plan::Looped) -> PyResult<Py<Self>> {
        let stacked = PyTuple::new(py, &lp.stacked)?.unbind();
        let lives: Vec<Py<TensorLifetime>> = lp
            .stack_lifetimes
            .into_iter()
            .map(|life| TensorLifetime::from_rust(py, life))
            .collect::<PyResult<_>>()?;
        let stack_lifetimes = PyTuple::new(py, lives)?.unbind();
        Py::new(py, Self { start: lp.start, end: lp.end, stacked, stack_lifetimes })
    }
}

/// Compiler-owned typed memory plan report for a Rime PJRT executable.
#[pyclass(name = "MemoryPlan", module = "_rime", frozen)]
pub struct MemoryPlan {
    #[pyo3(get)]
    format: u32,
    #[pyo3(get)]
    temporary_bytes: u64,
    steps: Py<PyTuple>,
    tensors: Py<PyTuple>,
    loops: Py<PyTuple>,
}

#[pymethods]
impl MemoryPlan {
    #[getter]
    fn steps(&self, py: Python<'_>) -> Py<PyTuple> {
        self.steps.clone_ref(py)
    }

    #[getter]
    fn tensors(&self, py: Python<'_>) -> Py<PyTuple> {
        self.tensors.clone_ref(py)
    }

    #[getter]
    fn loops(&self, py: Python<'_>) -> Py<PyTuple> {
        self.loops.clone_ref(py)
    }
}

impl MemoryPlan {
    fn from_rust(py: Python<'_>, plan: rime_pjrt::plan::Plan) -> PyResult<Self> {
        let steps: Vec<Py<PlannedStep>> = plan
            .steps
            .into_iter()
            .map(|step| PlannedStep::from_rust(py, step))
            .collect::<PyResult<_>>()?;
        let tensors: Vec<Py<PlannedTensor>> = plan
            .tensors
            .into_iter()
            .map(|tensor| PlannedTensor::from_rust(py, tensor))
            .collect::<PyResult<_>>()?;
        let loops: Vec<Py<PlannedLoop>> = plan
            .loops
            .into_iter()
            .map(|lp| PlannedLoop::from_rust(py, lp))
            .collect::<PyResult<_>>()?;
        Ok(Self {
            format: plan.format,
            temporary_bytes: plan.temporary_bytes,
            steps: PyTuple::new(py, steps)?.unbind(),
            tensors: PyTuple::new(py, tensors)?.unbind(),
            loops: PyTuple::new(py, loops)?.unbind(),
        })
    }
}

/// Returns the compiler-owned [`MemoryPlan`] for a Rime PJRT executable (`jax.stages.Compiled`,
/// loaded `PyLoadedExecutable`, compile-only `PyExecutable`), an encoded cost-analysis report
/// string, or offline serialized PJRT/IFRT executable bytes.
#[pyfunction]
fn memory_plan(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<MemoryPlan> {
    let parsed = if let Ok(bytes) = source.downcast::<PyBytes>() {
        rime_pjrt::plan::of_serialized(bytes.as_bytes()).map_err(|why| val_err(why.message))?
    } else if let Ok(ba) = source.downcast::<PyByteArray>() {
        rime_pjrt::plan::of_serialized(&ba.to_vec()).map_err(|why| val_err(why.message))?
    } else if let Ok(text) = source.downcast::<PyString>() {
        rime_pjrt::plan::decode_report(text.to_str()?).map_err(|why| val_err(why.message))?
    } else {
        let target = if source.hasattr("runtime_executable")? {
            let native = source.call_method0("runtime_executable")?;
            if native.is_none() {
                return Err(val_err("executable has no runtime executable"));
            }
            native
        } else {
            source.clone()
        };
        let raw_cost = target.call_method0("cost_analysis")?;
        let mapping = if let Ok(list) = raw_cost.downcast::<PyList>() {
            if list.len() != 1 {
                return Err(val_err(format!(
                    "expected a single cost_analysis mapping, got {} entries",
                    list.len()
                )));
            }
            list.get_item(0)?
        } else {
            raw_cost
        };
        if mapping.is_none() {
            return Err(val_err(format!(
                "executable cost_analysis does not carry `{}`",
                rime_pjrt::plan::COST_ANALYSIS_KEY
            )));
        }
        let payload = match mapping.get_item(rime_pjrt::plan::COST_ANALYSIS_KEY) {
            Ok(v) => v,
            Err(err) if err.is_instance_of::<PyKeyError>(py) => {
                return Err(val_err(format!(
                    "executable cost_analysis does not carry `{}`",
                    rime_pjrt::plan::COST_ANALYSIS_KEY
                )));
            }
            Err(err) => return Err(err),
        };
        let text = payload.downcast::<PyString>().map_err(|_| {
            val_err(format!(
                "executable cost_analysis[`{}`] must be a string",
                rime_pjrt::plan::COST_ANALYSIS_KEY
            ))
        })?;
        rime_pjrt::plan::decode_report(text.to_str()?).map_err(|why| val_err(why.message))?
    };
    MemoryPlan::from_rust(py, parsed)
}

/// What the executable that Rime's PJRT plugin serialized as `serialized` holds of memory and when,
/// rendered as JSON of [`MemoryPlan`].
#[pyfunction]
fn plan(serialized: &[u8]) -> PyResult<String> {
    rime_pjrt::plan::plan(serialized).map_err(|why| val_err(why.message))
}

pub fn register_plan(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MEMORY_PLAN_FORMAT", rime_pjrt::plan::FORMAT)?;
    m.add("MEMORY_PLAN_COST_ANALYSIS_KEY", rime_pjrt::plan::COST_ANALYSIS_KEY)?;
    for f in [wrap_pyfunction!(memory_plan, m)?, wrap_pyfunction!(plan, m)?] {
        m.add_function(f)?;
    }
    m.add_class::<MemoryPlan>()?;
    m.add_class::<PlannedTensor>()?;
    m.add_class::<TensorLifetime>()?;
    m.add_class::<PlannedStep>()?;
    m.add_class::<PlannedLoop>()?;
    Ok(())
}
