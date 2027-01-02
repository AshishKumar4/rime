//! The default compiler feature adds target-dependent code generation,
//! program planning and device registration to the algebra bindings.

mod codegen_py;
mod hooks_py;
mod pjrt_py;
mod plan_py;
mod schedule_py;

use crate::digests::parse_hash32;
use crate::errors::val_err;
use crate::to_hex;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

use rime_facts::TargetSm;
use rime_ffi::bundle::{
    BUNDLE_SCHEMA_VERSION, ImageEntry, KernelBundle, LAUNCH_ABI_VERSION, LaunchDescriptor,
    LaunchRecord, parse_digest_hex,
};
use rime_ffi::handler::{
    CPU_ABI_TARGET_NAME, CUDA_TARGET_NAME, probe_snapshot, reset_probe_counters,
    rime_cpu_abi_handler, rime_cuda_handler,
};
use rime_ffi::registry;
use rime_ptx::codegen::abi::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z};
use rime_ptx::cubin::{audit_sass, inspect_cubin};
use rime_ptx::ptxas::{assemble_ptx, fingerprint_ptxas, ptxas_flags};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// Fingerprints an explicit `ptxas` executable (`--version` + binary BLAKE3 + flags).
#[pyfunction]
fn probe_ptxas_binary<'py>(
    py: Python<'py>,
    ptxas_path: &str,
    flags: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let fp = fingerprint_ptxas(Path::new(ptxas_path), &flags).map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("version", fp.version)?;
    d.set_item("build_id", fp.build_id.clone())?;
    d.set_item("binary_blake3", to_hex(&fp.binary_blake3))?;
    d.set_item("flags", fp.flags.clone())?;
    d.set_item("digest", to_hex(&fp.digest()))?;
    Ok(d)
}

/// Assembles PTX to CUBIN using the explicit `ptxas_path` and `scratch_dir`, parses ELF64 `.nv.info`,
/// and optionally audits SASS with `nvdisasm_path`.
#[pyfunction]
#[pyo3(signature = (ptx, target_sm, ptxas_path, scratch_dir, extra_flags=vec![], nvdisasm_path=None))]
fn assemble_and_inspect<'py>(
    py: Python<'py>,
    ptx: &str,
    target_sm: &str,
    ptxas_path: &str,
    scratch_dir: &str,
    extra_flags: Vec<String>,
    nvdisasm_path: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = TargetSm::parse_exact(target_sm).map_err(val_err)?;
    let assembled = assemble_ptx(
        ptx,
        sm,
        Path::new(ptxas_path),
        Path::new(scratch_dir),
        &extra_flags,
    )
    .map_err(val_err)?;
    let flags = ptxas_flags(sm, &extra_flags).map_err(val_err)?;
    let assembler = fingerprint_ptxas(Path::new(ptxas_path), &flags).map_err(val_err)?;

    let out = PyDict::new(py);
    out.set_item("target_sm", assembled.target_sm.to_string())?;
    out.set_item("cubin", PyBytes::new(py, &assembled.cubin))?;
    out.set_item("cubin_blake3", to_hex(&assembled.cubin_blake3))?;
    out.set_item("elf_flags", assembled.info.elf_flags)?;
    out.set_item("assembler_version", assembler.version)?;
    out.set_item("assembler_build_id", &assembler.build_id)?;
    out.set_item(
        "assembler_binary_blake3",
        to_hex(&assembler.binary_blake3),
    )?;
    out.set_item("assembler_digest", to_hex(&assembler.digest()))?;

    let kernels = kernel_cubin_list_to_py(py, &assembled.info.kernels)?;
    out.set_item("kernels", kernels)?;

    let notes = pyo3::types::PyList::empty(py);
    for n in &assembled.notes {
        notes.append((&n.code, &n.message))?;
    }
    out.set_item("notes", notes)?;

    if let Some(disasm) = nvdisasm_path {
        let sass = audit_sass(&assembled.cubin, Path::new(disasm), Path::new(scratch_dir))
            .map_err(val_err)?;
        let sd = PyDict::new(py);
        sd.set_item("local_loads", sass.local_loads)?;
        sd.set_item("local_stores", sass.local_stores)?;
        sd.set_item("has_spills", sass.has_spills())?;
        sd.set_item("uses_tmem", sass.uses_tmem)?;
        sd.set_item("setmaxnreg_ops", sass.setmaxnreg_ops)?;
        sd.set_item("wgmma_ops", sass.wgmma_ops)?;
        sd.set_item("wgmma_mma_ops", sass.wgmma_mma_ops)?;
        sd.set_item("warpgroup_depbars", sass.warpgroup_depbars)?;
        sd.set_item("warpgroup_depbar_zero", sass.warpgroup_depbar_zero)?;
        sd.set_item("wgmma_single_drains", sass.wgmma_single_drains)?;
        sd.set_item("max_serialized_wgmma_run", sass.max_serialized_wgmma_run)?;
        sd.set_item("is_wgmma_serialized", sass.is_wgmma_serialized())?;
        sd.set_item("uniform_spills", sass.uniform_spills)?;
        sd.set_item("uniform_fills", sass.uniform_fills)?;
        sd.set_item("r2ur_ops", sass.r2ur_ops)?;
        sd.set_item("has_uniform_spills", sass.has_uniform_spills())?;
        sd.set_item("tcgen05_ops", sass.tcgen05_ops)?;
        out.set_item("sass", sd)?;
    } else {
        out.set_item("sass", py.None())?;
    }
    Ok(out)
}

fn kernel_cubin_list_to_py<'py>(
    py: Python<'py>,
    kernels: &[rime_ptx::cubin::KernelCubinInfo],
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let list = pyo3::types::PyList::empty(py);
    for k in kernels {
        let kd = PyDict::new(py);
        kd.set_item("name", &k.name)?;
        kd.set_item("is_kernel_entry", k.is_kernel_entry)?;
        kd.set_item("registers", k.registers)?;
        kd.set_item("has_regcount", k.has_regcount)?;
        kd.set_item("frame_bytes", k.frame_bytes)?;
        kd.set_item("min_stack_bytes", k.min_stack_bytes)?;
        kd.set_item("static_smem_bytes", k.static_smem_bytes)?;
        kd.set_item("max_threads", k.max_threads)?;
        list.append(kd)?;
    }
    Ok(list)
}

/// Inspects an existing ELF64 CUBIN binary directly in Rust.
#[pyfunction]
fn inspect_cubin_bytes<'py>(py: Python<'py>, cubin: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let info = inspect_cubin(cubin).map_err(val_err)?;
    let out = PyDict::new(py);
    out.set_item("elf_flags", info.elf_flags)?;
    out.set_item("kernels", kernel_cubin_list_to_py(py, &info.kernels)?)?;
    Ok(out)
}

#[pyclass(frozen, eq)]
#[derive(PartialEq, Eq)]
struct CertifiedKernel {
    source: std::sync::Arc<rime_ffi::bundle::CertifiedSource>,
}

/// Assemble and install exactly the kernel returned by the compiler.
#[pyfunction]
#[pyo3(signature = (kernel, recipe_key_hex, ptxas_path, scratch_dir, extra_flags=vec![]))]
fn install_verified_image(
    py: Python<'_>,
    kernel: PyRef<'_, CertifiedKernel>,
    recipe_key_hex: &str,
    ptxas_path: PathBuf,
    scratch_dir: PathBuf,
    extra_flags: Vec<String>,
) -> PyResult<String> {
    let source = kernel.source.clone();
    let recipe = parse_hash32(recipe_key_hex)?;
    let result = py.allow_threads(move || {
        let entry = source.assemble(recipe, &ptxas_path, &scratch_dir, &extra_flags)?;
        registry::install_entry(entry)
    });
    Ok(to_hex(&result.map_err(val_err)?))
}

/// Import a trusted external binary. The provider is responsible for its
/// semantic ABI and PDL contract, which cannot be recovered from ELF.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cubin, recipe_key_hex, target_sm, entry_symbol, smem_bytes, reg_count=0, frame_bytes=0, uses_pdl=None, required_features=0, abi_spec=None, pdl_producer=None, pdl_consumer=None))]
fn import_external_image(
    cubin: &[u8],
    recipe_key_hex: &str,
    target_sm: &str,
    entry_symbol: String,
    smem_bytes: u32,
    reg_count: u32,
    frame_bytes: u32,
    uses_pdl: Option<bool>,
    required_features: u32,
    abi_spec: Option<&[u8]>,
    pdl_producer: Option<bool>,
    pdl_consumer: Option<bool>,
) -> PyResult<String> {
    let sm = TargetSm::parse_exact(target_sm).map_err(val_err)?;
    let pdl_roles = match (pdl_producer, pdl_consumer) {
        (None, None) => {
            if uses_pdl == Some(true) {
                return Err(val_err(
                    "uses_pdl=True requires explicit verified pdl_producer and/or pdl_consumer roles",
                ));
            }
            rime_ptx::codegen::abi::PdlRoles::NONE
        }
        (p, c) => {
            let roles = rime_ptx::codegen::abi::PdlRoles {
                producer: p.unwrap_or(false),
                consumer: c.unwrap_or(false),
            };
            match uses_pdl {
                Some(false) if roles.any() => {
                    return Err(val_err(
                        "uses_pdl=False contradicts explicit pdl_producer/pdl_consumer=True",
                    ));
                }
                Some(true) if !roles.any() => {
                    return Err(val_err("uses_pdl=True requires pdl_producer or pdl_consumer"));
                }
                _ => roles,
            }
        }
    };
    let entry = ImageEntry::new_with_abi(
        cubin.to_vec(),
        parse_hash32(recipe_key_hex)?,
        sm,
        entry_symbol,
        smem_bytes,
        pdl_roles,
        required_features,
        reg_count,
        frame_bytes,
        abi_spec.map_or_else(Vec::new, <[u8]>::to_vec),
    );
    let installed = registry::install_entry(entry).map_err(val_err)?;
    Ok(to_hex(&installed))
}

/// Encodes a compact per-call-site `LaunchDescriptor` hex string for HLO FFI attributes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn encode_launch_descriptor(
    image_digest_hex: &str,
    recipe_key_hex: &str,
    target_sm: &str,
    entry_symbol: String,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    cluster: (u32, u32, u32),
    smem_bytes: u32,
    flags: u32,
    expected_args: u16,
    expected_rets: u16,
) -> PyResult<String> {
    let sm = TargetSm::parse_exact(target_sm).map_err(val_err)?;
    let desc = LaunchDescriptor {
        abi_version: LAUNCH_ABI_VERSION,
        image_digest: parse_digest_hex(image_digest_hex).map_err(val_err)?,
        recipe_key: parse_hash32(recipe_key_hex)?,
        target_sm: sm,
        grid: [grid.0, grid.1, grid.2],
        block: [block.0, block.1, block.2],
        cluster: [cluster.0, cluster.1, cluster.2],
        smem_bytes,
        flags,
        expected_args,
        expected_rets,
        entry_symbol,
    };
    desc.validate_geometry().map_err(val_err)?;
    Ok(desc.encode_hex())
}

fn launch_desc_to_dict<'py>(
    py: Python<'py>,
    desc: &LaunchDescriptor,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("abi_version", desc.abi_version)?;
    d.set_item("image_digest", to_hex(&desc.image_digest))?;
    d.set_item("recipe_key", to_hex(&desc.recipe_key))?;
    d.set_item("target_sm", desc.target_sm.to_string())?;
    d.set_item("entry_symbol", &desc.entry_symbol)?;
    d.set_item("grid", (desc.grid[0], desc.grid[1], desc.grid[2]))?;
    d.set_item("block", (desc.block[0], desc.block[1], desc.block[2]))?;
    d.set_item(
        "cluster",
        (desc.cluster[0], desc.cluster[1], desc.cluster[2]),
    )?;
    d.set_item("smem_bytes", desc.smem_bytes)?;
    d.set_item("flags", desc.flags)?;
    d.set_item("expected_args", desc.expected_args)?;
    d.set_item("expected_rets", desc.expected_rets)?;
    Ok(d)
}

/// Decodes and BLAKE3-checksum-verifies a single typed `LaunchDescriptor` attribute value (raw
/// binary or hex-encoded UTF-8) read from a verified MLIR/HLO `custom_call` site.
#[pyfunction]
fn decode_launch_descriptor<'py>(py: Python<'py>, raw: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let desc = if raw.starts_with(b"DWLD") {
        LaunchDescriptor::decode_bytes(raw).map_err(val_err)?
    } else {
        LaunchDescriptor::decode_hex_bytes(raw).map_err(val_err)?
    };
    launch_desc_to_dict(py, &desc)
}

#[pyfunction]
#[pyo3(signature = (dir=None, subdir=None))]
fn set_persistent_cache_dir(dir: Option<String>, subdir: Option<String>) {
    registry::set_persistent_cache_location(dir.map(PathBuf::from), subdir.map(PathBuf::from));
}

#[pyfunction]
fn persistent_cache_dir() -> Option<String> {
    registry::persistent_cache_dir().map(|p| p.to_string_lossy().into_owned())
}

#[pyfunction]
fn persistent_cache_location() -> Option<(String, Option<String>)> {
    registry::persistent_cache_location().map(|(root, subdir)| {
        (
            root.to_string_lossy().into_owned(),
            subdir.map(|s| s.to_string_lossy().into_owned()),
        )
    })
}

/// Records an authenticated persistent mapping from a compiler-free `schedule_key` to a verified
/// `image_digest`. Propagates any IO error loudly.
#[pyfunction]
fn install_schedule_ref(schedule_key_hex: &str, image_digest_hex: &str) -> PyResult<()> {
    let sched = parse_digest_hex(schedule_key_hex).map_err(val_err)?;
    let digest = parse_digest_hex(image_digest_hex).map_err(val_err)?;
    registry::install_schedule_ref(&sched, &digest).map_err(val_err)
}

fn launch_record_to_py_dict<'py>(
    py: Python<'py>,
    record: &LaunchRecord,
) -> PyResult<Bound<'py, PyDict>> {
    let ed = PyDict::new(py);
    ed.set_item("image_digest", to_hex(&record.image_digest))?;
    ed.set_item("cubin_digest", to_hex(&record.cubin_digest))?;
    ed.set_item("assembler_digest", record.assembler().map(to_hex))?;
    ed.set_item("recipe_key", to_hex(&record.recipe_key))?;
    ed.set_item("target_sm", record.target_sm.to_string())?;
    ed.set_item("entry_symbol", &record.entry_symbol)?;
    ed.set_item("smem_bytes", record.smem_bytes)?;
    ed.set_item("reg_count", record.reg_count)?;
    ed.set_item("frame_bytes", record.frame_bytes)?;
    ed.set_item("uses_pdl", record.uses_pdl)?;
    ed.set_item("pdl_producer", record.pdl_roles.producer)?;
    ed.set_item("pdl_consumer", record.pdl_roles.consumer)?;
    ed.set_item("required_features", record.required_features)?;
    ed.set_item("abi_spec", PyBytes::new(py, &record.abi_spec))?;
    if !record.abi_spec.is_empty() {
        let abi = rime_ptx::codegen::abi::decode_formal_abi(&record.abi_spec).map_err(val_err)?;
        ed.set_item("param_signature", abi.param_signature())?;
        ed.set_item(
            "required_block",
            (abi.required_block[0], abi.required_block[1], abi.required_block[2]),
        )?;
        ed.set_item(
            "required_cluster",
            (abi.required_cluster[0], abi.required_cluster[1], abi.required_cluster[2]),
        )?;
    } else {
        ed.set_item("param_signature", Vec::<String>::new())?;
        ed.set_item("required_block", (0u32, 0u32, 0u32))?;
        ed.set_item("required_cluster", (0u32, 0u32, 0u32))?;
    }
    Ok(ed)
}

/// Resolves a verified `ImageEntry` from a compiler-free `schedule_key` without invoking `ptxas`.
/// Returns `None` on clean miss, a verified `BundleEntryDict` on hit, or raises on tamper/missing blob.
#[pyfunction]
fn lookup_schedule_ref_verified<'py>(
    py: Python<'py>,
    schedule_key_hex: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let sched = parse_digest_hex(schedule_key_hex).map_err(val_err)?;
    let Some(entry) = registry::lookup_schedule_ref_verified(&sched).map_err(val_err)? else {
        return Ok(None);
    };
    Ok(Some(launch_record_to_py_dict(py, &entry.record)?))
}

/// Exports a deduplicated atomic `KernelBundle` (exact multiplicity == 1 per digest) as bytes.
#[pyfunction]
fn export_kernel_bundle<'py>(
    py: Python<'py>,
    digest_hexes: Vec<String>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut digests = Vec::with_capacity(digest_hexes.len());
    for h in &digest_hexes {
        digests.push(parse_digest_hex(h).map_err(val_err)?);
    }
    let bundle = registry::export_bundle(&digests).map_err(val_err)?;
    Ok(PyBytes::new(py, &bundle.encode()))
}

/// Decodes, verifies EVERY blob digest + ELF64 header, and atomically installs a `KernelBundle`.
#[pyfunction]
fn install_kernel_bundle(bundle_bytes: &[u8]) -> PyResult<usize> {
    registry::install_bundle_bytes(bundle_bytes).map_err(val_err)
}

/// Decodes, verifies EVERY blob digest + ELF64 header, and atomically installs a `KernelBundle`
/// in one pass, returning `(schema_version, entries)` with each entry's verified metadata.
#[pyfunction]
fn install_kernel_bundle_entries<'py>(
    py: Python<'py>,
    bundle_bytes: &[u8],
) -> PyResult<(u32, Bound<'py, pyo3::types::PyList>)> {
    let (schema_version, records) =
        registry::install_bundle_bytes_returning_records(bundle_bytes).map_err(val_err)?;
    let list = pyo3::types::PyList::empty(py);
    for record in &records {
        list.append(launch_record_to_py_dict(py, record)?)?;
    }
    Ok((schema_version, list))
}

/// Inspects a serialized `KernelBundle` (verifying every blob) and returns `(schema_version, entry_digests)`.
#[pyfunction]
fn inspect_kernel_bundle(bundle_bytes: &[u8]) -> PyResult<(u32, Vec<String>)> {
    let bundle = KernelBundle::decode_and_verify(bundle_bytes).map_err(val_err)?;
    let digests = bundle.entries().keys().map(to_hex).collect();
    Ok((bundle.schema_version(), digests))
}

/// Inspects a serialized `KernelBundle` (verifying every blob) and returns `(schema_version, entries)`
/// with each entry's verified metadata (digest, recipe key, target SM, symbol, SMEM, registers).
#[pyfunction]
fn inspect_kernel_bundle_entries<'py>(
    py: Python<'py>,
    bundle_bytes: &[u8],
) -> PyResult<(u32, Bound<'py, pyo3::types::PyList>)> {
    let bundle = KernelBundle::decode_and_verify(bundle_bytes).map_err(val_err)?;
    let list = pyo3::types::PyList::empty(py);
    for entry in bundle.entries().values() {
        list.append(launch_record_to_py_dict(py, &entry.record)?)?;
    }
    Ok((bundle.schema_version(), list))
}

#[pyfunction]
fn has_verified_image(digest_hex: &str) -> PyResult<bool> {
    let digest = parse_digest_hex(digest_hex).map_err(val_err)?;
    Ok(registry::contains(&digest))
}

#[pyfunction]
fn clear_image_registry() {
    registry::clear();
}

#[pyfunction]
fn image_registry_count() -> usize {
    registry::count()
}

/// Returns a PyCapsule (`"xla._CUSTOM_CALL_TARGET"`) wrapping the requested Rust XLA FFI handler.
#[pyfunction]
fn ffi_handler_capsule<'py>(py: Python<'py>, target_name: &str) -> PyResult<Bound<'py, PyAny>> {
    let ptr: *mut c_void = match target_name {
        CUDA_TARGET_NAME => rime_cuda_handler as *const () as *mut c_void,
        CPU_ABI_TARGET_NAME => rime_cpu_abi_handler as *const () as *mut c_void,
        other => return Err(val_err(format!("unknown Rime FFI target {other:?}"))),
    };
    // SAFETY: `ptr` is a static `extern "C"` XLA FFI handler pointer valid for the process
    // lifetime, and the C literal lives in static memory so it outlives the capsule.
    let raw = unsafe {
        pyo3::ffi::PyCapsule_New(ptr, c"xla._CUSTOM_CALL_TARGET".as_ptr(), None)
    };
    unsafe { Bound::from_owned_ptr_or_err(py, raw) }
}

#[pyfunction]
fn reset_ffi_probe() {
    reset_probe_counters();
}

#[pyfunction]
fn ffi_probe_snapshot<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let snap = probe_snapshot();
    let d = PyDict::new(py);
    d.set_item("instantiate_calls", snap.instantiate_calls)?;
    d.set_item("initialize_calls", snap.initialize_calls)?;
    d.set_item("execute_calls", snap.execute_calls)?;
    d.set_item("record_calls", snap.record_calls)?;
    d.set_item("record_create_calls", snap.record_create_calls)?;
    d.set_item("record_update_calls", snap.record_update_calls)?;
    d.set_item(
        "kernel_registry_v0_6_found",
        snap.kernel_registry_v0_6_found,
    )?;
    d.set_item("record_v0_7_found", snap.record_v0_7_found)?;
    d.set_item(
        "kernel_registry_already_loaded_hits",
        snap.kernel_registry_already_loaded_hits,
    )?;
    d.set_item(
        "donated_alias_verified_calls",
        snap.donated_alias_verified_calls,
    )?;
    Ok(d)
}

fn plan_description_to_pydict<'py>(
    py: Python<'py>,
    desc: rime_xla::compile::PlanDescription,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("family", desc.family)?;
    d.set_item("arithmetic", desc.arithmetic)?;
    d.set_item("fused", desc.fused)?;
    d.set_item("parts", desc.parts)?;
    Ok(d)
}

/// Decodes a base64 `"__rime$kernel"` `plan_b64` payload into `{"family": str, "arithmetic": str | None, "fused":
/// bool | None}`, `fused` whether a GEMM's launch computes more than its product, returning `None` for any unknown or
/// malformed input.
#[pyfunction]
fn describe_plan_b64<'py>(py: Python<'py>, plan_b64: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    rime_xla::compile::describe_plan_b64(plan_b64)
        .map(|desc| plan_description_to_pydict(py, desc))
        .transpose()
}

/// Extracts and decodes the `plan_b64` field from an XLA `custom_call_backend_config.attributes`
/// MLIR dictionary string as [`describe_plan_b64`] does, returning `None` when absent, unknown, or malformed.
#[pyfunction]
fn describe_custom_call_attributes<'py>(
    py: Python<'py>,
    attrs: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    rime_xla::compile::describe_custom_call_attributes(attrs)
        .map(|desc| plan_description_to_pydict(py, desc))
        .transpose()
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BUNDLE_SCHEMA_VERSION", BUNDLE_SCHEMA_VERSION)?;
    m.add("LAUNCH_ABI_VERSION", LAUNCH_ABI_VERSION)?;
    m.add("CUDA_TARGET_NAME", CUDA_TARGET_NAME)?;
    m.add("CPU_ABI_TARGET_NAME", CPU_ABI_TARGET_NAME)?;
    m.add("CUDA_MAX_GRID_X", CUDA_MAX_GRID_X)?;
    m.add("CUDA_MAX_GRID_Y", CUDA_MAX_GRID_Y)?;
    m.add("CUDA_MAX_GRID_Z", CUDA_MAX_GRID_Z)?;

    m.add_function(wrap_pyfunction!(probe_ptxas_binary, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_and_inspect, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_cubin_bytes, m)?)?;
    plan_py::register_plan(m)?;
    pjrt_py::register(m)?;
    m.add_class::<CertifiedKernel>()?;
    register_pyfunctions!(m, install_verified_image, import_external_image);
    m.add_function(wrap_pyfunction!(encode_launch_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(decode_launch_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(set_persistent_cache_dir, m)?)?;
    m.add_function(wrap_pyfunction!(persistent_cache_dir, m)?)?;
    m.add_function(wrap_pyfunction!(persistent_cache_location, m)?)?;
    m.add_function(wrap_pyfunction!(install_schedule_ref, m)?)?;
    m.add_function(wrap_pyfunction!(lookup_schedule_ref_verified, m)?)?;
    m.add_function(wrap_pyfunction!(export_kernel_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(install_kernel_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(install_kernel_bundle_entries, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_kernel_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_kernel_bundle_entries, m)?)?;
    m.add_function(wrap_pyfunction!(has_verified_image, m)?)?;
    m.add_function(wrap_pyfunction!(clear_image_registry, m)?)?;
    m.add_function(wrap_pyfunction!(image_registry_count, m)?)?;
    m.add_function(wrap_pyfunction!(ffi_handler_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(reset_ffi_probe, m)?)?;
    m.add_function(wrap_pyfunction!(ffi_probe_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(describe_plan_b64, m)?)?;
    m.add_function(wrap_pyfunction!(describe_custom_call_attributes, m)?)?;
    schedule_py::register_schedule(m)?;
    codegen_py::register_codegen(m)?;
    hooks_py::register_hooks(m)?;
    Ok(())
}
