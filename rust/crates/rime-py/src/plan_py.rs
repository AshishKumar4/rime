//! Compiler-owned typed Python view of [`rime_pjrt::plan::Plan`] (`MemoryPlan`, `PlannedTensor`,
//! `TensorLifetime`, `PlannedStep`, `PlannedLoop`), backed by `PJRT_Executable_GetCostAnalysis`
//! (`rime.memory_plan`) on loaded, cache-hit deserialized, and compile-only executables, as well as
//! offline serialized executable bytes.

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyList, PyMapping, PySequence, PyString, PyTuple, PyType};

use crate::errors::val_err;

#[cfg(target_os = "linux")]
mod live_plugin_plan {
    use rime_pjrt::plan::LivePlanLookup;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    const RTLD_LAZY: c_int = 1;
    const RTLD_NOLOAD: c_int = 4;

    #[repr(C)]
    struct DlPhdrInfo {
        dlpi_addr: usize,
        dlpi_name: *const c_char,
    }

    type IterateCb = unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> c_int;
    type LookupPlanFn = unsafe extern "C" fn(*const u8, usize, *mut *mut u8, *mut usize) -> u8;
    type FreePlanFn = unsafe extern "C" fn(*mut u8, usize);

    unsafe extern "C" {
        fn dl_iterate_phdr(callback: IterateCb, data: *mut c_void) -> c_int;
    }

    #[cfg_attr(target_env = "gnu", link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    unsafe extern "C" fn collect_loaded_dsos(info: *mut DlPhdrInfo, size: usize, data: *mut c_void) -> c_int {
        if size < size_of::<DlPhdrInfo>() || info.is_null() || data.is_null() {
            return 0;
        }
        // SAFETY: glibc passes a valid `DlPhdrInfo` with `size >= size_of::<DlPhdrInfo>()` and our `Vec<CString>`.
        let (name_ptr, paths) = unsafe { ((*info).dlpi_name, &mut *data.cast::<Vec<CString>>()) };
        if name_ptr.is_null() {
            return 0;
        }
        // SAFETY: `dlpi_name` is a NUL-terminated path string while the callback executes.
        let name = unsafe { CStr::from_ptr(name_ptr) };
        let bytes = name.to_bytes();
        // Skip the main executable (empty name) and virtual DSOs; do NOT filter by filename
        // because PJRT plugins may be registered under any filename via `PJRT_NAMES_AND_LIBRARY_PATHS`.
        if !bytes.is_empty() && !bytes.starts_with(b"linux-vdso") {
            paths.push(name.to_owned());
        }
        0
    }

    fn loaded_dso_paths() -> Vec<CString> {
        let mut paths: Vec<CString> = Vec::new();
        // SAFETY: `collect_loaded_dsos` only borrows `paths` synchronously during `dl_iterate_phdr`.
        unsafe {
            dl_iterate_phdr(collect_loaded_dsos, (&raw mut paths).cast::<c_void>());
        }
        paths
    }

    fn lookup_in_handle(handle: *mut c_void, key: &str, legacy_is_ambiguous: bool) -> LivePlanLookup {
        // SAFETY: `handle` is a valid open shared library handle and the symbol name is NUL-terminated.
        let free_sym = unsafe { dlsym(handle, c"rime_pjrt_free_memory_plan_bytes".as_ptr()) };
        if free_sym.is_null() {
            return LivePlanLookup::Missing;
        }
        // SAFETY: `handle` is a valid open shared library handle and the symbol name is NUL-terminated.
        let lookup_sym = unsafe { dlsym(handle, c"rime_pjrt_memory_plan_lookup".as_ptr()) };
        if lookup_sym.is_null() {
            // Legacy bool-only providers cannot distinguish Missing from Ambiguous and omit the
            // per-registry ID discriminator; treat them as indeterminate on bare-fingerprint scans
            // and skip them for exact-ID lookups rather than returning a sibling DSO's plan.
            if legacy_is_ambiguous {
                // SAFETY: `handle` is a valid open shared library handle and the symbol name is NUL-terminated.
                let legacy_sym = unsafe { dlsym(handle, c"rime_pjrt_memory_plan_bytes".as_ptr()) };
                if !legacy_sym.is_null() {
                    return LivePlanLookup::Ambiguous;
                }
            }
            return LivePlanLookup::Missing;
        }
        // SAFETY: symbols are exported by `rime_pjrt::export_memory_plan_abi!` with these exact signatures.
        let lookup: LookupPlanFn = unsafe { std::mem::transmute(lookup_sym) };
        // SAFETY: symbols are exported by `rime_pjrt::export_memory_plan_abi!` with these exact signatures.
        let free: FreePlanFn = unsafe { std::mem::transmute(free_sym) };
        let mut ptr = std::ptr::null_mut();
        let mut len = 0usize;
        // SAFETY: `key` is a valid UTF-8 byte slice and `ptr`/`len` are valid out-pointers.
        let status = unsafe { lookup(key.as_ptr(), key.len(), &raw mut ptr, &raw mut len) };
        match status {
            rime_pjrt::MEMORY_PLAN_LOOKUP_UNIQUE => {
                let bytes = if len == 0 {
                    Vec::new()
                } else {
                    // SAFETY: `lookup` wrote a valid allocation of `len` bytes into `ptr`.
                    unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
                };
                // SAFETY: `ptr` and `len` came directly from the matching `lookup` call in this DSO.
                unsafe { free(ptr, len) };
                LivePlanLookup::Unique(bytes)
            }
            rime_pjrt::MEMORY_PLAN_LOOKUP_AMBIGUOUS => LivePlanLookup::Ambiguous,
            _ => LivePlanLookup::Missing,
        }
    }

    /// Visits every distinct already-loaded DSO handle across `paths` (deduplicated by `dlopen`
    /// handle identity so symlinks or repeated paths are queried at most once), closing each
    /// temporary `RTLD_NOLOAD` handle before returning.
    fn visit_loaded_handles(
        paths: impl IntoIterator<Item = CString>,
        seen: &mut Vec<usize>,
        mut visit: impl FnMut(*mut c_void) -> bool,
    ) {
        for path in paths {
            // SAFETY: `path` is NUL-terminated; `RTLD_NOLOAD` never loads new DSOs and every
            // non-null handle is closed before moving on.
            let handle = unsafe { dlopen(path.as_ptr(), RTLD_LAZY | RTLD_NOLOAD) };
            if handle.is_null() {
                continue;
            }
            let addr = handle.addr();
            let keep_going = if seen.contains(&addr) {
                true
            } else {
                seen.push(addr);
                visit(handle)
            };
            // SAFETY: `handle` was returned by `dlopen` above and is closed exactly once.
            unsafe { dlclose(handle) };
            if !keep_going {
                break;
            }
        }
    }

    /// Looks up a process-unique executable plan ID (`p{registry}-{seq}:{fp}`), checking
    /// `preferred_paths` first and falling back to all loaded DSOs by exported symbol.
    pub(super) fn lookup_by_id(id: &str, preferred_paths: &[CString]) -> Option<Vec<u8>> {
        let mut seen = Vec::new();
        let search = |paths: Vec<CString>, seen: &mut Vec<usize>| {
            let mut found = None;
            visit_loaded_handles(paths, seen, |handle| {
                if let LivePlanLookup::Unique(bytes) = lookup_in_handle(handle, id, false) {
                    found = Some(bytes);
                    return false;
                }
                true
            });
            found
        };
        search(preferred_paths.to_vec(), &mut seen).or_else(|| search(loaded_dso_paths(), &mut seen))
    }

    /// Looks up a plan by `compiled.fingerprint` across all distinct loaded DSOs, returning
    /// `Some` only when exactly one live executable in the entire process (including `local_lookup`)
    /// matches `fp`. Local or cross-DSO ambiguity immediately returns `None`.
    pub(super) fn lookup_unique_fingerprint(fp: &str, local_lookup: LivePlanLookup) -> Option<Vec<u8>> {
        let mut found = match local_lookup {
            LivePlanLookup::Missing => None,
            LivePlanLookup::Unique(bytes) => Some(bytes),
            LivePlanLookup::Ambiguous => return None,
        };
        let mut seen = Vec::new();
        let mut ambiguous = false;
        visit_loaded_handles(loaded_dso_paths(), &mut seen, |handle| {
            match lookup_in_handle(handle, fp, true) {
                LivePlanLookup::Missing => true,
                LivePlanLookup::Ambiguous => {
                    ambiguous = true;
                    false
                }
                LivePlanLookup::Unique(bytes) => {
                    if found.is_some() {
                        ambiguous = true;
                        return false;
                    }
                    found = Some(bytes);
                    true
                }
            }
        });
        (!ambiguous).then_some(found).flatten()
    }
}

#[cfg(not(target_os = "linux"))]
mod live_plugin_plan {
    use rime_pjrt::plan::LivePlanLookup;
    use std::ffi::CString;

    pub(super) fn lookup_by_id(_id: &str, _preferred_paths: &[CString]) -> Option<Vec<u8>> {
        None
    }

    pub(super) fn lookup_unique_fingerprint(_fp: &str, local_lookup: LivePlanLookup) -> Option<Vec<u8>> {
        match local_lookup {
            LivePlanLookup::Unique(bytes) => Some(bytes),
            LivePlanLookup::Missing | LivePlanLookup::Ambiguous => None,
        }
    }
}

fn push_unique_string(out: &mut Vec<String>, name: String) {
    if !name.is_empty() && !out.contains(&name) {
        out.push(name);
    }
}

fn push_device_platforms(out: &mut Vec<String>, dev: &Bound<'_, PyAny>) {
    if let Ok(p) = dev.getattr("platform").and_then(|v| v.extract::<String>()) {
        push_unique_string(out, p);
    }
    if let Ok(p) = dev
        .getattr("client")
        .and_then(|c| c.getattr("platform"))
        .and_then(|v| v.extract::<String>())
    {
        push_unique_string(out, p);
    }
}

/// Collects candidate JAX platform names owning `source` / `target` (covering live
/// `PyLoadedExecutable`, `jax.stages.Compiled`, and compile-only `PyExecutable` via device
/// shardings).
fn owning_platforms(source: &Bound<'_, PyAny>, target: &Bound<'_, PyAny>) -> Vec<String> {
    let mut plats = Vec::new();
    for obj in [target, source] {
        if let Ok(plat) = obj
            .getattr("client")
            .and_then(|c| c.getattr("platform"))
            .and_then(|p| p.extract::<String>())
        {
            push_unique_string(&mut plats, plat);
        }
    }
    if let Ok(devs) = target.call_method0("devices")
        && let Ok(iter) = devs.try_iter()
        && let Some(dev) = iter.flatten().next()
    {
        push_device_platforms(&mut plats, &dev);
    }
    for attr in ["in_shardings", "out_shardings"] {
        if let Ok(shardings) = source.getattr(attr)
            && let Ok(iter) = shardings.try_iter()
        {
            for sh in iter.flatten().take(2) {
                if let Ok(devs) = sh.getattr("device_set")
                    && let Ok(diter) = devs.try_iter()
                    && let Some(dev) = diter.flatten().next()
                {
                    push_device_platforms(&mut plats, &dev);
                }
            }
        }
    }
    plats
}

fn push_unique_path_str(paths: &mut Vec<std::ffi::CString>, s: &str) {
    if let Ok(cs) = std::ffi::CString::new(s)
        && !cs.as_bytes().is_empty()
        && !paths.contains(&cs)
    {
        paths.push(cs);
    }
}

/// Prioritizes `PJRT_NAMES_AND_LIBRARY_PATHS` entries for `source` / `target` (matching platform
/// names first, then remaining env-registered plugin libraries) as a fast path for exact plan-ID
/// lookup, without assuming any substring in the plugin's filename.
fn preferred_plugin_paths(
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> Vec<std::ffi::CString> {
    let mut paths = Vec::new();
    let platforms = owning_platforms(source, target);
    let env_entries: Vec<(String, String)> = std::env::var("PJRT_NAMES_AND_LIBRARY_PATHS")
        .ok()
        .map(|val| {
            val.split(',')
                .filter_map(|entry| {
                    let (name, path) = entry.split_once(':')?;
                    let (name, path) = (name.trim(), path.trim());
                    (!name.is_empty() && !path.is_empty()).then(|| (name.to_owned(), path.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default();
    for plat in &platforms {
        for (name, path) in &env_entries {
            if name == plat {
                push_unique_path_str(&mut paths, path);
            }
        }
    }
    for (_, path) in &env_entries {
        push_unique_path_str(&mut paths, path);
    }
    paths
}

fn lookup_live_memory_plan_by_id(
    id: &str,
    preferred_paths: &[std::ffi::CString],
) -> Option<Result<rime_pjrt::plan::Plan, String>> {
    let raw = rime_pjrt::plan::live_plan_bytes(id).or_else(|| live_plugin_plan::lookup_by_id(id, preferred_paths))?;
    Some(rime_pjrt::plan::decode_report_bytes(&raw).map_err(|why| why.message))
}

fn lookup_live_memory_plan_by_fingerprint(fp: &str) -> Option<Result<rime_pjrt::plan::Plan, String>> {
    let local = rime_pjrt::plan::lookup_live_plan_bytes(fp);
    let raw = live_plugin_plan::lookup_unique_fingerprint(fp, local)?;
    Some(rime_pjrt::plan::decode_report_bytes(&raw).map_err(|why| why.message))
}

fn executable_fingerprint(target: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if !target.hasattr("fingerprint")? {
        return Ok(None);
    }
    let fp = target.getattr("fingerprint")?;
    if fp.is_none() {
        return Ok(None);
    }
    if let Ok(s) = fp.downcast::<PyString>() {
        let text = s.to_str()?;
        return Ok((!text.is_empty()).then(|| text.to_owned()));
    }
    if let Ok(b) = fp.downcast::<PyBytes>()
        && let Ok(text) = std::str::from_utf8(b.as_bytes())
    {
        return Ok((!text.is_empty()).then(|| text.to_owned()));
    }
    Ok(None)
}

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

/// One step in execution order with its operand/result tensor indices, producer names, and
/// collective metadata (for `"exchange"` steps).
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
    #[pyo3(get)]
    collective: Option<&'static str>,
    replica_groups: Py<PyTuple>,
    #[pyo3(get)]
    overlaps_compute: bool,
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

    #[getter]
    fn replica_groups(&self, py: Python<'_>) -> Py<PyTuple> {
        self.replica_groups.clone_ref(py)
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
        let groups: Vec<Py<PyTuple>> = step
            .replica_groups
            .iter()
            .map(|group| Ok(PyTuple::new(py, group)?.unbind()))
            .collect::<PyResult<_>>()?;
        let replica_groups = PyTuple::new(py, groups)?.unbind();
        Py::new(
            py,
            Self {
                kind: step.kind,
                reads,
                writes,
                data_reads,
                fills,
                name,
                write_names,
                collective: step.collective,
                replica_groups,
                overlaps_compute: step.overlaps_compute,
            },
        )
    }
}

/// A counted/dynamic loop spanning `[start, end]` with its static trip count (where known) and
/// stacked state lifetimes.
#[pyclass(name = "PlannedLoop", module = "_rime", frozen)]
pub struct PlannedLoop {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    trip_count: Option<u32>,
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
        Py::new(
            py,
            Self { start: lp.start, end: lp.end, trip_count: lp.trip_count, stacked, stack_lifetimes },
        )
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
    /// Builds a validated [`MemoryPlan`] from the same Python mapping structure rendered as JSON
    /// by `rime.plan(...)`, running the same structural checks as `decode_report`.
    #[classmethod]
    fn from_records(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        records: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let plan = parse_plan_records(py, records)?;
        rime_pjrt::plan::validate_plan(&plan).map_err(|why| val_err(why.message))?;
        Self::from_rust(py, plan)
    }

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
        let preferred_paths = preferred_plugin_paths(source, &target);
        // Resolve the executable's exact per-registry `rime.memory_plan_id` from `cost_analysis()`
        // FIRST so distinct loaded PJRT plugins compiling identical-fingerprint modules never
        // resolve a sibling plugin's plan via cross-DSO fingerprint fallback.
        let mut plan_from_cost: Option<rime_pjrt::plan::Plan> = None;
        if target.hasattr("cost_analysis")? {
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
            if !mapping.is_none() {
                match mapping.get_item(rime_pjrt::plan::PLAN_ID_COST_ANALYSIS_KEY) {
                    Ok(id_obj) => {
                        let id = id_obj.downcast::<PyString>().map_err(|_| {
                            val_err(format!(
                                "executable cost_analysis[`{}`] must be a string",
                                rime_pjrt::plan::PLAN_ID_COST_ANALYSIS_KEY
                            ))
                        })?;
                        let id_str = id.to_str()?;
                        let live = lookup_live_memory_plan_by_id(id_str, &preferred_paths).ok_or_else(|| {
                            val_err(format!(
                                "live Rime executable for `{}`={id_str:?} is not registered in this process",
                                rime_pjrt::plan::PLAN_ID_COST_ANALYSIS_KEY
                            ))
                        })?;
                        plan_from_cost = Some(live.map_err(val_err)?);
                    }
                    Err(err) if err.is_instance_of::<PyKeyError>(py) => {
                        match mapping.get_item(rime_pjrt::plan::COST_ANALYSIS_KEY) {
                            Ok(payload) => {
                                let text = payload.downcast::<PyString>().map_err(|_| {
                                    val_err(format!(
                                        "executable cost_analysis[`{}`] must be a string",
                                        rime_pjrt::plan::COST_ANALYSIS_KEY
                                    ))
                                })?;
                                plan_from_cost = Some(
                                    rime_pjrt::plan::decode_report(text.to_str()?)
                                        .map_err(|why| val_err(why.message))?,
                                );
                            }
                            Err(err2) if err2.is_instance_of::<PyKeyError>(py) => {}
                            Err(err2) => return Err(err2),
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        if let Some(plan) = plan_from_cost {
            plan
        } else if let Some(fp) = executable_fingerprint(&target)?
            && let Some(live) = lookup_live_memory_plan_by_fingerprint(&fp)
        {
            live.map_err(val_err)?
        } else {
            return Err(val_err(format!(
                "executable cost_analysis does not carry `{}` or `{}`",
                rime_pjrt::plan::PLAN_ID_COST_ANALYSIS_KEY,
                rime_pjrt::plan::COST_ANALYSIS_KEY,
            )));
        }
    };
    MemoryPlan::from_rust(py, parsed)
}

fn is_py_mapping(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<pyo3::types::PyDict>() {
        return Ok(true);
    }
    let mapping_abc = py.import("collections.abc")?.getattr("Mapping")?;
    obj.is_instance(&mapping_abc)
}

fn as_mapping<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<Bound<'py, PyMapping>> {
    if !is_py_mapping(py, obj)? {
        return Err(val_err(format!("{what} must be a mapping")));
    }
    obj.downcast::<PyMapping>()
        .cloned()
        .map_err(|_| val_err(format!("{what} must be a mapping")))
}

fn check_allowed_keys(map: &Bound<'_, PyMapping>, allowed: &[&str], what: &str) -> PyResult<()> {
    let keys = map.keys()?;
    for item in keys.iter() {
        let key: String = item
            .downcast::<PyString>()
            .map_err(|_| val_err(format!("{what} keys must be strings")))?
            .extract()?;
        if !allowed.contains(&key.as_str()) {
            return Err(val_err(format!("unknown key {key:?} in {what}")));
        }
    }
    Ok(())
}

fn get_opt<'py>(
    py: Python<'py>,
    map: &Bound<'py, PyMapping>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match map.get_item(key) {
        Ok(val) => Ok(Some(val)),
        Err(err) if err.is_instance_of::<PyKeyError>(py) => Ok(None),
        Err(err) => Err(err),
    }
}

fn extract_uint<'py, T: FromPyObject<'py>>(val: &Bound<'py, PyAny>, what: &str) -> PyResult<T> {
    if val.is_instance_of::<PyBool>() {
        return Err(val_err(format!("{what} must be an integer, not bool")));
    }
    val.extract::<T>()
        .map_err(|_| val_err(format!("{what} must be a non-negative integer")))
}

fn extract_bool(val: &Bound<'_, PyAny>, what: &str) -> PyResult<bool> {
    if !val.is_instance_of::<PyBool>() {
        return Err(val_err(format!("{what} must be a bool")));
    }
    val.extract::<bool>()
}

fn extract_str(val: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    val.downcast::<PyString>()
        .map_err(|_| val_err(format!("{what} must be a string")))?
        .extract()
}

fn extract_opt_str(val: &Bound<'_, PyAny>, what: &str) -> PyResult<Option<String>> {
    if val.is_none() {
        Ok(None)
    } else {
        extract_str(val, what).map(Some)
    }
}

fn as_sequence<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<Bound<'py, PySequence>> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || is_py_mapping(py, obj)?
    {
        return Err(val_err(format!("{what} must be a sequence")));
    }
    obj.downcast::<PySequence>()
        .cloned()
        .map_err(|_| val_err(format!("{what} must be a sequence")))
}

fn extract_seq<'py, T>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    what: &str,
    mut parse: impl FnMut(&Bound<'py, PyAny>, &str) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let seq = as_sequence(py, obj, what)?;
    let len = seq.len()?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(parse(&seq.get_item(i)?, what)?);
    }
    Ok(out)
}

fn extract_origin(
    py: Python<'_>,
    map: &Bound<'_, PyMapping>,
    what: &str,
) -> PyResult<rime_pjrt::program::Origin> {
    let name = match get_opt(py, map, "name")? {
        Some(v) => extract_opt_str(&v, &format!("{what}.name"))?,
        None => None,
    };
    let source = match get_opt(py, map, "source")? {
        Some(v) => match extract_opt_str(&v, &format!("{what}.source"))? {
            Some(s) => Some(rime_pjrt::plan::parse_source(&s).map_err(|why| val_err(why.message))?),
            None => None,
        },
        None => None,
    };
    let names = match get_opt(py, map, "names")? {
        Some(v) => extract_seq(py, &v, &format!("{what}.names"), extract_str)?,
        None => Vec::new(),
    };
    Ok(rime_pjrt::program::Origin { name, source, names })
}

fn extract_lifetime(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    default_storage: Option<usize>,
    what: &str,
) -> PyResult<rime_pjrt::plan::Lifetime> {
    let map = as_mapping(py, obj, what)?;
    check_allowed_keys(
        &map,
        &["storage", "first", "last", "complete", "name", "source", "names"],
        what,
    )?;
    let storage = match get_opt(py, &map, "storage")? {
        Some(v) => extract_uint::<usize>(&v, &format!("{what}.storage"))?,
        None => default_storage.ok_or_else(|| val_err(format!("{what} missing required key 'storage'")))?,
    };
    let first = match get_opt(py, &map, "first")? {
        Some(v) => extract_uint::<usize>(&v, &format!("{what}.first"))?,
        None => return Err(val_err(format!("{what} missing required key 'first'"))),
    };
    let last = match get_opt(py, &map, "last")? {
        Some(v) => extract_uint::<usize>(&v, &format!("{what}.last"))?,
        None => return Err(val_err(format!("{what} missing required key 'last'"))),
    };
    let complete = match get_opt(py, &map, "complete")? {
        Some(v) => extract_bool(&v, &format!("{what}.complete"))?,
        None => false,
    };
    let origin = extract_origin(py, &map, what)?;
    Ok(rime_pjrt::plan::Lifetime { storage, first, last, origin, complete })
}

fn parse_plan_records(py: Python<'_>, records: &Bound<'_, PyAny>) -> PyResult<rime_pjrt::plan::Plan> {
    let root = as_mapping(py, records, "memory plan records")?;
    check_allowed_keys(
        &root,
        &["format", "temporary_bytes", "steps", "tensors", "loops"],
        "memory plan records",
    )?;
    let format = match get_opt(py, &root, "format")? {
        Some(v) => extract_uint::<u32>(&v, "format")?,
        None => rime_pjrt::plan::FORMAT,
    };
    let temporary_bytes = match get_opt(py, &root, "temporary_bytes")? {
        Some(v) => extract_uint::<u64>(&v, "temporary_bytes")?,
        None => 0,
    };

    let steps = match get_opt(py, &root, "steps")? {
        None => Vec::new(),
        Some(v) => {
            let seq = as_sequence(py, &v, "steps")?;
            let len = seq.len()?;
            let mut out = Vec::with_capacity(len);
            for si in 0..len {
                let what = format!("steps[{si}]");
                let map = as_mapping(py, &seq.get_item(si)?, &what)?;
                check_allowed_keys(
                    &map,
                    &[
                        "kind",
                        "reads",
                        "writes",
                        "data_reads",
                        "fills",
                        "name",
                        "write_names",
                        "collective",
                        "replica_groups",
                        "overlaps_compute",
                    ],
                    &what,
                )?;
                let kind_raw = match get_opt(py, &map, "kind")? {
                    Some(k) => extract_str(&k, &format!("{what}.kind"))?,
                    None => return Err(val_err(format!("{what} missing required key 'kind'"))),
                };
                let kind = rime_pjrt::plan::step_kind(&kind_raw)
                    .ok_or_else(|| val_err(format!("unknown step kind {kind_raw:?} in {what}")))?;
                let reads = match get_opt(py, &map, "reads")? {
                    Some(r) => extract_seq(py, &r, &format!("{what}.reads"), extract_uint::<usize>)?,
                    None => Vec::new(),
                };
                let writes = match get_opt(py, &map, "writes")? {
                    Some(w) => extract_seq(py, &w, &format!("{what}.writes"), extract_uint::<usize>)?,
                    None => Vec::new(),
                };
                let data_reads = match get_opt(py, &map, "data_reads")? {
                    Some(dr) => extract_seq(py, &dr, &format!("{what}.data_reads"), extract_uint::<usize>)?,
                    None if rime_pjrt::plan::step_reads_data(kind) => reads.clone(),
                    None => Vec::new(),
                };
                let fills = match get_opt(py, &map, "fills")? {
                    Some(f) => extract_seq(py, &f, &format!("{what}.fills"), extract_uint::<usize>)?,
                    None => Vec::new(),
                };
                let step_name = match get_opt(py, &map, "name")? {
                    Some(n) => Some(extract_opt_str(&n, &format!("{what}.name"))?),
                    None => None,
                };
                let write_names = match get_opt(py, &map, "write_names")? {
                    Some(wn) => {
                        let parsed = extract_seq(py, &wn, &format!("{what}.write_names"), extract_opt_str)?;
                        if let Some(expected) = step_name {
                            let derived = parsed.iter().flatten().next().cloned();
                            if expected != derived {
                                return Err(val_err(format!(
                                    "{what}.name {expected:?} does not match write_names {parsed:?}"
                                )));
                            }
                        }
                        parsed
                    }
                    None => match step_name.flatten() {
                        Some(name) => {
                            if writes.is_empty() {
                                return Err(val_err(format!(
                                    "{what}.name {name:?} requires at least one write"
                                )));
                            }
                            let mut names = vec![None; writes.len()];
                            names[0] = Some(name);
                            names
                        }
                        None => vec![None; writes.len()],
                    },
                };
                let collective = match get_opt(py, &map, "collective")? {
                    Some(v) => match extract_opt_str(&v, &format!("{what}.collective"))? {
                        Some(raw) => Some(rime_pjrt::plan::collective_kind(&raw).ok_or_else(|| {
                            val_err(format!("unknown collective kind {raw:?} in {what}"))
                        })?),
                        None => None,
                    },
                    None => None,
                };
                let replica_groups = match get_opt(py, &map, "replica_groups")? {
                    Some(v) => extract_seq(py, &v, &format!("{what}.replica_groups"), |g, label| {
                        extract_seq(py, g, label, extract_uint::<u32>)
                    })?,
                    None => Vec::new(),
                };
                let overlaps_compute = match get_opt(py, &map, "overlaps_compute")? {
                    Some(v) => extract_bool(&v, &format!("{what}.overlaps_compute"))?,
                    None => false,
                };
                out.push(rime_pjrt::plan::Said {
                    kind,
                    reads,
                    writes,
                    data_reads,
                    fills,
                    write_names,
                    collective,
                    replica_groups,
                    overlaps_compute,
                });
            }
            out
        }
    };

    let tensors = match get_opt(py, &root, "tensors")? {
        None => Vec::new(),
        Some(v) => {
            let seq = as_sequence(py, &v, "tensors")?;
            let len = seq.len()?;
            let mut out = Vec::with_capacity(len);
            for ti in 0..len {
                let what = format!("tensors[{ti}]");
                let map = as_mapping(py, &seq.get_item(ti)?, &what)?;
                check_allowed_keys(
                    &map,
                    &[
                        "bytes",
                        "shape",
                        "dtype",
                        "kind",
                        "number",
                        "first",
                        "last",
                        "storage",
                        "memory_space",
                        "in_workspace",
                        "name",
                        "source",
                        "names",
                        "lifetimes",
                    ],
                    &what,
                )?;
                let bytes = match get_opt(py, &map, "bytes")? {
                    Some(b) => extract_uint::<usize>(&b, &format!("{what}.bytes"))?,
                    None => return Err(val_err(format!("{what} missing required key 'bytes'"))),
                };
                let shape = match get_opt(py, &map, "shape")? {
                    Some(s) => extract_seq(py, &s, &format!("{what}.shape"), extract_uint::<u64>)?,
                    None => Vec::new(),
                };
                let dtype = match get_opt(py, &map, "dtype")? {
                    Some(d) => extract_str(&d, &format!("{what}.dtype"))?,
                    None => return Err(val_err(format!("{what} missing required key 'dtype'"))),
                };
                let kind_raw = match get_opt(py, &map, "kind")? {
                    Some(k) => extract_str(&k, &format!("{what}.kind"))?,
                    None => return Err(val_err(format!("{what} missing required key 'kind'"))),
                };
                let kind = rime_pjrt::plan::tensor_kind(&kind_raw)
                    .ok_or_else(|| val_err(format!("unknown tensor kind {kind_raw:?} in {what}")))?;
                let number = match get_opt(py, &map, "number")? {
                    Some(n) if !n.is_none() => Some(extract_uint::<usize>(&n, &format!("{what}.number"))?),
                    _ => None,
                };
                let first = match get_opt(py, &map, "first")? {
                    Some(f) if !f.is_none() => Some(extract_uint::<usize>(&f, &format!("{what}.first"))?),
                    _ => None,
                };
                let last = match get_opt(py, &map, "last")? {
                    Some(l) if !l.is_none() => Some(extract_uint::<usize>(&l, &format!("{what}.last"))?),
                    _ => None,
                };
                let used = match (first, last) {
                    (Some(f), Some(l)) => Some((f, l)),
                    (None, None) => None,
                    _ => {
                        return Err(val_err(format!(
                            "{what} must specify both 'first' and 'last' or neither"
                        )));
                    }
                };
                let storage = match get_opt(py, &map, "storage")? {
                    Some(s) => extract_uint::<usize>(&s, &format!("{what}.storage"))?,
                    None => ti,
                };
                let memory_space = match get_opt(py, &map, "memory_space")? {
                    Some(ms) => {
                        let s = extract_str(&ms, &format!("{what}.memory_space"))?;
                        rime_pjrt::program::Space::named(&s).ok_or_else(|| {
                            val_err(format!("unknown memory_space {s:?} in {what}"))
                        })?
                    }
                    None => rime_pjrt::program::Space::Device,
                };
                let in_workspace = match get_opt(py, &map, "in_workspace")? {
                    Some(w) => extract_bool(&w, &format!("{what}.in_workspace"))?,
                    None => false,
                };
                let origin = extract_origin(py, &map, &what)?;
                let lifetimes = match get_opt(py, &map, "lifetimes")? {
                    None => Vec::new(),
                    Some(ls) => {
                        let lseq = as_sequence(py, &ls, &format!("{what}.lifetimes"))?;
                        let llen = lseq.len()?;
                        let mut lives = Vec::with_capacity(llen);
                        for li in 0..llen {
                            lives.push(extract_lifetime(
                                py,
                                &lseq.get_item(li)?,
                                Some(storage),
                                &format!("{what}.lifetimes[{li}]"),
                            )?);
                        }
                        lives
                    }
                };
                out.push(rime_pjrt::plan::Held {
                    storage, memory_space, in_workspace, bytes, shape,
                    dtype, kind, number, used, origin, lifetimes,
                });
            }
            out
        }
    };

    let loops = match get_opt(py, &root, "loops")? {
        None => Vec::new(),
        Some(v) => {
            let seq = as_sequence(py, &v, "loops")?;
            let len = seq.len()?;
            let mut out = Vec::with_capacity(len);
            for li in 0..len {
                let what = format!("loops[{li}]");
                let map = as_mapping(py, &seq.get_item(li)?, &what)?;
                check_allowed_keys(
                    &map,
                    &["start", "end", "trip_count", "stacked", "stack_lifetimes"],
                    &what,
                )?;
                let start = match get_opt(py, &map, "start")? {
                    Some(s) => extract_uint::<usize>(&s, &format!("{what}.start"))?,
                    None => return Err(val_err(format!("{what} missing required key 'start'"))),
                };
                let end = match get_opt(py, &map, "end")? {
                    Some(e) => extract_uint::<usize>(&e, &format!("{what}.end"))?,
                    None => return Err(val_err(format!("{what} missing required key 'end'"))),
                };
                let trip_count = match get_opt(py, &map, "trip_count")? {
                    Some(t) if !t.is_none() => Some(extract_uint::<u32>(&t, &format!("{what}.trip_count"))?),
                    _ => None,
                };
                let stacked = match get_opt(py, &map, "stacked")? {
                    Some(s) => extract_seq(py, &s, &format!("{what}.stacked"), extract_uint::<usize>)?,
                    None => Vec::new(),
                };
                let stack_lifetimes = match get_opt(py, &map, "stack_lifetimes")? {
                    None => Vec::new(),
                    Some(sl) => {
                        let slseq = as_sequence(py, &sl, &format!("{what}.stack_lifetimes"))?;
                        let sllen = slseq.len()?;
                        let mut lives = Vec::with_capacity(sllen);
                        for si in 0..sllen {
                            lives.push(extract_lifetime(
                                py,
                                &slseq.get_item(si)?,
                                None,
                                &format!("{what}.stack_lifetimes[{si}]"),
                            )?);
                        }
                        lives
                    }
                };
                out.push(rime_pjrt::plan::Looped { start, end, trip_count, stacked, stack_lifetimes });
            }
            out
        }
    };

    Ok(rime_pjrt::plan::Plan { format, temporary_bytes, steps, tensors, loops })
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
    m.add("MEMORY_PLAN_ID_COST_ANALYSIS_KEY", rime_pjrt::plan::PLAN_ID_COST_ANALYSIS_KEY)?;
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
