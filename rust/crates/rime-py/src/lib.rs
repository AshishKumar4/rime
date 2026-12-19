//! Thin PyO3 `abi3-py312` bridge (`_rime`) exposing Rime (Dew's Rust compiler core) and its XLA
//! FFI handlers to Python with zero compile-time CUDA or `jaxlib` linkage.

mod algebra_proofs_py;
mod algebra_py;
mod facts_py;
mod native_algebra_py;

use std::ffi::c_void;
use std::path::{Path, PathBuf};

use rime_canon::framing::{DigestWriter, from_hex, to_hex};
use rime_canon::graph::{CANON_VERSION, CanonArena, NodeId, NodeKind};
use rime_canon::keys::{ArtifactRecipe, LocalExecKey, SemanticKey, TargetArtifactKey};
use rime_canon::region::{
    Atom, Aval, AvalId, AxisMode, ConstBinding, EqnNode, MeshAxis, OpaqueBoundary,
    OpaqueBoundaryId, OpaqueKind, REGION_IR_VERSION, RegionArena, RegionBody, RegionId, VarId,
};
use rime_facts::{AssemblerFingerprint, TargetSm};
use rime_ffi::bundle::{
    BUNDLE_SCHEMA_VERSION, ImageEntry, KernelBundle, LAUNCH_ABI_VERSION, LaunchDescriptor,
    LaunchRecord, parse_digest_hex,
};
use rime_ffi::handler::{
    CPU_ABI_TARGET_NAME, CUDA_TARGET_NAME, probe_snapshot, reset_probe_counters,
    rime_cpu_abi_handler, rime_cuda_handler,
};
use rime_ffi::registry;
use rime_ptx::cubin::{audit_sass, inspect_cubin};
use rime_ptx::leaf::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z, FLAG_ACCUMULATE_INPLACE, FLAG_TRANSPOSE_A,
    FLAG_TRANSPOSE_B, GEMM_BF16_LEAF_SYMBOL, GEMM_LEAF_SMEM_BYTES, GEMM_LEAF_TILE,
    emit_gemm_bf16_leaf_ptx, gemm_leaf_grid_dims,
};
use rime_ptx::ptxas::{assemble_ptx, fingerprint_ptxas};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn parse_hash32(hex: &str) -> PyResult<[u8; 32]> {
    from_hex(hex).ok_or_else(|| val_err(format!("expected 64-char hex digest, got {hex:?}")))
}

/// Native frozen namespace exposing every `rime_canon::graph::NodeKind` numeric tag directly
/// from the single Rust `for_each_canon_node_kind!` declaration (zero Python tag duplication).
#[pyclass(name = "CanonNodeKinds", module = "_rime", frozen)]
pub struct PyCanonNodeKinds;

macro_rules! impl_py_canon_node_kinds {
    ( $( $variant:ident => ($const_name:ident, $str_name:literal, $tag:literal) ),* $(,)? ) => {
        #[pymethods]
        impl PyCanonNodeKinds {
            $(
                #[classattr]
                const $const_name: u8 = NodeKind::$variant as u8;
            )*
        }
    };
}
rime_canon::for_each_canon_node_kind!(impl_py_canon_node_kinds);

/// Stateful per-session arena for unconditional `O(V + E + B)` canonical graph hashing.
#[pyclass]
struct CanonSession {
    arena: CanonArena,
}

#[pymethods]
impl CanonSession {
    #[new]
    fn new() -> Self {
        Self {
            arena: CanonArena::new(),
        }
    }

    fn intern_or_alloc(
        &mut self,
        obj_key: u64,
        policy_ctx: u64,
        kind: u8,
        payload: &[u8],
    ) -> PyResult<(u32, bool)> {
        let node_kind = NodeKind::from_u8(kind)
            .ok_or_else(|| val_err(format!("unknown NodeKind tag {kind}")))?;
        let (id, is_new) = self
            .arena
            .intern_or_alloc(obj_key, policy_ctx, node_kind, payload)
            .map_err(val_err)?;
        Ok((id.0, is_new))
    }

    fn alloc_node(&mut self, kind: u8, payload: &[u8]) -> PyResult<u32> {
        let node_kind = NodeKind::from_u8(kind)
            .ok_or_else(|| val_err(format!("unknown NodeKind tag {kind}")))?;
        Ok(self.arena.alloc_node(node_kind, payload).map_err(val_err)?.0)
    }

    fn set_node_meta(&mut self, node: u32, kind: u8, payload: &[u8]) -> PyResult<()> {
        let node_kind = NodeKind::from_u8(kind)
            .ok_or_else(|| val_err(format!("unknown NodeKind tag {kind}")))?;
        self.arena
            .set_node_meta(NodeId(node), node_kind, payload)
            .map_err(val_err)
    }

    fn set_children(&mut self, node: u32, children: Vec<u32>) -> PyResult<()> {
        let ids: Vec<NodeId> = children.into_iter().map(NodeId).collect();
        self.arena.set_children(NodeId(node), &ids).map_err(val_err)
    }

    /// Finalizes the canonical `O(V + E + B)` versioned digest rooted at `root`.
    /// Returns `(versioned_digest_str, stats_dict)`.
    fn finalize<'py>(&self, py: Python<'py>, root: u32) -> PyResult<(String, Bound<'py, PyDict>)> {
        let res = self.arena.finalize(NodeId(root)).map_err(val_err)?;
        let stats = PyDict::new(py);
        stats.set_item("version", res.version)?;
        stats.set_item("nodes_visited", res.stats.nodes_visited)?;
        stats.set_item("edges_visited", res.stats.edges_visited)?;
        stats.set_item("acyclic_nodes", res.stats.acyclic_nodes)?;
        stats.set_item("cyclic_nodes", res.stats.cyclic_nodes)?;
        stats.set_item("encoded_bytes", res.stats.encoded_bytes)?;
        stats.set_item("sort_comparisons", res.stats.sort_comparisons)?;
        stats.set_item("unordered_cyclic_tie", usize::from(res.stats.unordered_cyclic_tie))?;
        Ok((res.to_versioned_string(), stats))
    }

    /// Finalizes the canonical `O(V + E + B)` digest rooted at `root` and returns its raw 32-byte
    /// BLAKE3 digest alongside its `version` tag.
    fn finalize_digest_bytes<'py>(&self, py: Python<'py>, root: u32) -> PyResult<Bound<'py, PyBytes>> {
        let res = self.arena.finalize(NodeId(root)).map_err(val_err)?;
        Ok(PyBytes::new(py, &res.digest))
    }

    /// Bulk-finalizes all `roots` in ONE `O(V + E + B)` arena pass and returns `(digests, stats)`.
    fn finalize_many_digest_bytes<'py>(
        &self,
        py: Python<'py>,
        roots: Vec<u32>,
    ) -> PyResult<(Vec<Py<PyBytes>>, Bound<'py, PyDict>)> {
        let ids: Vec<NodeId> = roots.into_iter().map(NodeId).collect();
        let batch = self.arena.finalize_many(&ids).map_err(val_err)?;
        let mut out = Vec::with_capacity(batch.digests.len());
        for d in &batch.digests {
            out.push(PyBytes::new(py, d).unbind());
        }
        let stats = PyDict::new(py);
        stats.set_item("version", CANON_VERSION)?;
        stats.set_item("nodes_visited", batch.stats.nodes_visited)?;
        stats.set_item("edges_visited", batch.stats.edges_visited)?;
        stats.set_item("acyclic_nodes", batch.stats.acyclic_nodes)?;
        stats.set_item("cyclic_nodes", batch.stats.cyclic_nodes)?;
        stats.set_item("encoded_bytes", batch.stats.encoded_bytes)?;
        stats.set_item("sort_comparisons", batch.stats.sort_comparisons)?;
        stats.set_item(
            "unordered_cyclic_tie",
            usize::from(batch.stats.unordered_cyclic_tie),
        )?;
        Ok((out, stats))
    }
}

/// Arena builder for post-JAX-transform typed Region DAGs (`REGION_IR_VERSION = 2`).
#[pyclass]
struct RegionBuilder {
    arena: RegionArena,
}

#[pymethods]
impl RegionBuilder {
    #[new]
    fn new() -> Self {
        Self {
            arena: RegionArena::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        dtype,
        shape,
        weak_type,
        mesh_axes,
        partition_spec,
        varying_axes,
        memory_kind=None,
        spec_unreduced=vec![],
        spec_reduced=vec![],
        spec_unreduced_kind=None,
        memory_space=None,
        layout_bytes=vec![],
        manual_unreduced=vec![],
        manual_reduced=vec![],
        manual_unreduced_kind=None,
    ))]
    fn add_aval(
        &mut self,
        dtype: String,
        shape: Vec<i64>,
        weak_type: bool,
        mesh_axes: Vec<(String, u8, Option<u32>)>,
        partition_spec: Vec<Vec<String>>,
        varying_axes: Vec<String>,
        memory_kind: Option<String>,
        spec_unreduced: Vec<String>,
        spec_reduced: Vec<String>,
        spec_unreduced_kind: Option<String>,
        memory_space: Option<String>,
        layout_bytes: Vec<u8>,
        manual_unreduced: Vec<String>,
        manual_reduced: Vec<String>,
        manual_unreduced_kind: Option<String>,
    ) -> PyResult<u32> {
        let mut parsed_axes = Vec::with_capacity(mesh_axes.len());
        for (name, mode_u8, size) in mesh_axes {
            let mode = AxisMode::from_u8(mode_u8)
                .ok_or_else(|| val_err(format!("invalid AxisMode {mode_u8}")))?;
            parsed_axes.push(MeshAxis { name, mode, size });
        }
        let id = self.arena.add_aval(Aval {
            dtype,
            shape,
            weak_type,
            mesh_axes: parsed_axes,
            partition_spec,
            spec_unreduced,
            spec_reduced,
            spec_unreduced_kind,
            memory_kind,
            memory_space,
            layout_bytes,
            varying_axes,
            manual_unreduced,
            manual_reduced,
            manual_unreduced_kind,
        });
        Ok(id.0)
    }

    fn add_var(&mut self, aval_id: u32) -> PyResult<u32> {
        Ok(self.arena.add_var(AvalId(aval_id)).map_err(val_err)?.0)
    }

    fn add_boundary(
        &mut self,
        kind: u8,
        name: String,
        metadata_digest_hex: &str,
        replay_slot: u32,
    ) -> PyResult<u32> {
        let opaque_kind = OpaqueKind::from_u8(kind)
            .ok_or_else(|| val_err(format!("invalid OpaqueKind {kind}")))?;
        let metadata_digest = parse_hash32(metadata_digest_hex)?;
        let id = self.arena.add_boundary(OpaqueBoundary {
            kind: opaque_kind,
            name,
            metadata_digest,
            replay_slot,
        });
        Ok(id.0)
    }

    /// Adds a region body.
    /// - `constvars`: `[(var_id, content_digest_hex, is_fully_addressable, replay_slot)]`
    /// - `invars`: `[var_id]`
    /// - `outvars`: `[("var", var_id, None) | ("lit", aval_id, digest_hex)]`
    /// - `eqns`: `[(primitive, invars_atoms, outvars_ids, params_digest_hex, effects, subregions, opaque_boundary_opt)]`
    #[allow(clippy::type_complexity)]
    fn add_region(
        &mut self,
        constvars: Vec<(u32, String, bool, u32)>,
        invars: Vec<u32>,
        outvars: Vec<(String, u32, Option<String>)>,
        eqns: Vec<(
            String,
            Vec<(String, u32, Option<String>)>,
            Vec<u32>,
            String,
            Vec<String>,
            Vec<u32>,
            Option<u32>,
        )>,
        effects: Vec<String>,
    ) -> PyResult<u32> {
        let parse_atom = |(tag, id, hex_opt): (String, u32, Option<String>)| -> PyResult<Atom> {
            match tag.as_str() {
                "var" => Ok(Atom::Var(VarId(id))),
                "lit" => {
                    let hex = hex_opt
                        .as_deref()
                        .ok_or_else(|| val_err("literal atom requires hex digest"))?;
                    Ok(Atom::Literal {
                        aval: AvalId(id),
                        value_digest: parse_hash32(hex)?,
                    })
                }
                other => Err(val_err(format!("unknown atom tag {other:?}"))),
            }
        };

        let mut cbs = Vec::with_capacity(constvars.len());
        for (v, hex, addr, slot) in constvars {
            cbs.push(ConstBinding {
                var: VarId(v),
                content_digest: parse_hash32(&hex)?,
                is_fully_addressable: addr,
                replay_slot: slot,
            });
        }
        let mut parsed_outs = Vec::with_capacity(outvars.len());
        for atom in outvars {
            parsed_outs.push(parse_atom(atom)?);
        }
        let mut parsed_eqns = Vec::with_capacity(eqns.len());
        for (prim, in_atoms, out_ids, params_hex, eqn_effs, subs, boundary) in eqns {
            let mut ins = Vec::with_capacity(in_atoms.len());
            for a in in_atoms {
                ins.push(parse_atom(a)?);
            }
            parsed_eqns.push(EqnNode {
                primitive: prim,
                invars: ins,
                outvars: out_ids.into_iter().map(VarId).collect(),
                params_digest: parse_hash32(&params_hex)?,
                effects: eqn_effs,
                subregions: subs.into_iter().map(RegionId).collect(),
                opaque_boundary: boundary.map(OpaqueBoundaryId),
            });
        }

        let id = self.arena.add_region(RegionBody {
            constvars: cbs,
            invars: invars.into_iter().map(VarId).collect(),
            outvars: parsed_outs,
            eqns: parsed_eqns,
            effects,
        });
        Ok(id.0)
    }

    #[pyo3(signature = (root_region, numerics_policy="default", unsized_mesh=true))]
    fn semantic_key(
        &self,
        root_region: u32,
        numerics_policy: &str,
        unsized_mesh: bool,
    ) -> PyResult<String> {
        let key = self
            .arena
            .semantic_key(RegionId(root_region), numerics_policy, unsized_mesh)
            .map_err(val_err)?;
        Ok(key.to_hex())
    }

    fn region_count(&self) -> usize {
        self.arena.regions.len()
    }

    fn boundary_count(&self) -> usize {
        self.arena.boundaries.len()
    }
}

/// Computes a length-delimited BLAKE3 digest over an array header (`dtype`, `shape`) + raw C-order bytes.
#[pyfunction]
fn blake3_array_fingerprint(dtype_name: &str, shape: Vec<i64>, raw_bytes: &[u8]) -> String {
    let mut w = DigestWriter::new(b"dew.array.v1");
    w.write_str(dtype_name);
    w.write_u64(shape.len() as u64);
    for dim in shape {
        w.write_i64(dim);
    }
    w.write_bytes(raw_bytes);
    let (digest, _) = w.finalize();
    to_hex(&digest)
}

/// Computes a length-delimited BLAKE3 digest over raw bytes with an explicit domain tag.
#[pyfunction]
fn blake3_domain_bytes(domain: &str, data: &[u8]) -> String {
    let mut w = DigestWriter::new(domain.as_bytes());
    w.write_bytes(data);
    let (digest, _) = w.finalize();
    to_hex(&digest)
}

/// Computes the raw BLAKE3 digest of a file on disk without spawning any subprocess.
#[pyfunction]
fn blake3_file(path: &str) -> PyResult<String> {
    let mut file = std::fs::File::open(path)
        .map_err(|err| val_err(format!("failed opening {path:?} for BLAKE3 hash: {err}")))?;
    let mut hasher = blake3::Hasher::new();
    std::io::copy(&mut file, &mut hasher)
        .map_err(|err| val_err(format!("failed reading {path:?} for BLAKE3 hash: {err}")))?;
    Ok(to_hex(hasher.finalize().as_bytes()))
}

/// Derives a complete `TargetArtifactKey` (recipe key) including schedule/layout/tile config,
/// option/ABI/schema/rule revisions, and assembler binary fingerprint.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn derive_target_artifact_key(
    semantic_key_hex: &str,
    target_sm: &str,
    target_facts_digest_hex: &str,
    schedule_layout_digest_hex: &str,
    compiler_options_digest_hex: &str,
    abi_version: u32,
    schema_version: u32,
    rules_revision: u32,
    assembler_version: (u32, u32, u32),
    assembler_build_id: String,
    assembler_binary_blake3_hex: &str,
    assembler_flags: Vec<String>,
) -> PyResult<String> {
    let sm = TargetSm::parse_exact(target_sm).map_err(val_err)?;
    let asm = AssemblerFingerprint {
        version: assembler_version,
        build_id: assembler_build_id,
        binary_blake3: parse_hash32(assembler_binary_blake3_hex)?,
        flags: assembler_flags,
    };
    let recipe = ArtifactRecipe {
        semantic_key: SemanticKey(parse_hash32(semantic_key_hex)?),
        target_sm: sm,
        target_facts_digest: parse_hash32(target_facts_digest_hex)?,
        schedule_layout_digest: parse_hash32(schedule_layout_digest_hex)?,
        compiler_options_digest: parse_hash32(compiler_options_digest_hex)?,
        abi_version,
        schema_version,
        rules_revision,
        assembler: &asm,
    };
    Ok(TargetArtifactKey::derive(&recipe).to_hex())
}

#[pyfunction]
fn fresh_local_exec_key() -> u64 {
    LocalExecKey::fresh().raw_process_local()
}

/// Emits pure-Rust PTX for Vertical Slice #1 BF16 GEMM leaf targeting an explicit `TargetSm`.
#[pyfunction]
fn emit_gemm_bf16_leaf(target_sm: &str) -> PyResult<String> {
    let sm = TargetSm::parse_exact(target_sm).map_err(val_err)?;
    emit_gemm_bf16_leaf_ptx(sm).map_err(val_err)
}

/// Derives legal CUDA grid dimensions `(grid_x, grid_y, grid_z)` for the 2D grid-stride BF16 GEMM
/// leaf within architectural limits (`grid_x <= 2^31 - 1`, `grid_y <= 65_535`, `grid_z == 1`).
#[pyfunction]
fn gemm_leaf_grid(m: u64, n: u64) -> (u32, u32, u32) {
    let [gx, gy, gz] = gemm_leaf_grid_dims(m, n);
    (gx, gy, gz)
}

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

    let out = PyDict::new(py);
    out.set_item("target_sm", assembled.target_sm.to_string())?;
    out.set_item("cubin", PyBytes::new(py, &assembled.cubin))?;
    out.set_item("cubin_blake3", to_hex(&assembled.cubin_blake3))?;
    out.set_item("elf_flags", assembled.info.elf_flags)?;
    out.set_item("assembler_version", assembled.assembler.version)?;
    out.set_item("assembler_build_id", assembled.assembler.build_id.clone())?;
    out.set_item(
        "assembler_binary_blake3",
        to_hex(&assembled.assembler.binary_blake3),
    )?;
    out.set_item("assembler_digest", to_hex(&assembled.assembler.digest()))?;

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

/// Installs a verified compiled kernel launch record into the process `ImageRegistry`, returning
/// its canonical launch-record digest (`image_digest`, distinct from raw CUBIN binary identity so
/// multiple exported kernels or recipes sharing one CUBIN deduplicate cleanly without collision).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cubin, recipe_key_hex, target_sm, entry_symbol, smem_bytes, reg_count=0, frame_bytes=0, uses_pdl=false, required_features=0))]
fn install_verified_image(
    cubin: &[u8],
    recipe_key_hex: &str,
    target_sm: &str,
    entry_symbol: String,
    smem_bytes: u32,
    reg_count: u32,
    frame_bytes: u32,
    uses_pdl: bool,
    required_features: u32,
) -> PyResult<String> {
    let sm = TargetSm::parse_exact(target_sm).map_err(val_err)?;
    let entry = ImageEntry::new(
        cubin.to_vec(),
        parse_hash32(recipe_key_hex)?,
        sm,
        entry_symbol,
        smem_bytes,
        uses_pdl,
        required_features,
        reg_count,
        frame_bytes,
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
    expected_args: u8,
    expected_rets: u8,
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
    ed.set_item("recipe_key", to_hex(&record.recipe_key))?;
    ed.set_item("target_sm", record.target_sm.to_string())?;
    ed.set_item("entry_symbol", &record.entry_symbol)?;
    ed.set_item("smem_bytes", record.smem_bytes)?;
    ed.set_item("reg_count", record.reg_count)?;
    ed.set_item("frame_bytes", record.frame_bytes)?;
    ed.set_item("uses_pdl", record.uses_pdl)?;
    ed.set_item("required_features", record.required_features)?;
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

#[pymodule]
fn _rime(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CANON_VERSION", CANON_VERSION)?;
    m.add("REGION_IR_VERSION", REGION_IR_VERSION)?;
    m.add("BUNDLE_SCHEMA_VERSION", BUNDLE_SCHEMA_VERSION)?;
    m.add("LAUNCH_ABI_VERSION", LAUNCH_ABI_VERSION)?;
    m.add("RIME_CORE_VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add("RIME_SOURCE_DIGEST", env!("RIME_SOURCE_DIGEST"))?;
    m.add(
        "RIME_ALGEBRA_SOURCE_DIGEST",
        env!("RIME_ALGEBRA_SOURCE_DIGEST"),
    )?;
    m.add("CUDA_TARGET_NAME", CUDA_TARGET_NAME)?;
    m.add("CPU_ABI_TARGET_NAME", CPU_ABI_TARGET_NAME)?;
    m.add("GEMM_BF16_LEAF_SYMBOL", GEMM_BF16_LEAF_SYMBOL)?;
    m.add("GEMM_LEAF_TILE", GEMM_LEAF_TILE)?;
    m.add("GEMM_LEAF_SMEM_BYTES", GEMM_LEAF_SMEM_BYTES)?;
    m.add("CUDA_MAX_GRID_X", CUDA_MAX_GRID_X)?;
    m.add("CUDA_MAX_GRID_Y", CUDA_MAX_GRID_Y)?;
    m.add("CUDA_MAX_GRID_Z", CUDA_MAX_GRID_Z)?;
    m.add("FLAG_ACCUMULATE_INPLACE", FLAG_ACCUMULATE_INPLACE)?;
    m.add("FLAG_TRANSPOSE_A", FLAG_TRANSPOSE_A)?;
    m.add("FLAG_TRANSPOSE_B", FLAG_TRANSPOSE_B)?;

    let node_kinds = PyDict::new(m.py());
    for &(name, tag) in NodeKind::ALL_TAGS {
        node_kinds.set_item(name, tag)?;
    }
    m.add("CANON_NODE_KINDS", node_kinds)?;
    m.add_class::<PyCanonNodeKinds>()?;
    m.add("NODE_KINDS", Py::new(m.py(), PyCanonNodeKinds)?)?;

    m.add_class::<CanonSession>()?;
    m.add_class::<RegionBuilder>()?;

    m.add_function(wrap_pyfunction!(blake3_array_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(blake3_domain_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(blake3_file, m)?)?;
    m.add_function(wrap_pyfunction!(derive_target_artifact_key, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_local_exec_key, m)?)?;
    m.add_function(wrap_pyfunction!(emit_gemm_bf16_leaf, m)?)?;
    m.add_function(wrap_pyfunction!(gemm_leaf_grid, m)?)?;
    m.add_function(wrap_pyfunction!(probe_ptxas_binary, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_and_inspect, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_cubin_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(install_verified_image, m)?)?;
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
    facts_py::register_facts(m)?;
    algebra_py::register_algebra(m)?;
    algebra_proofs_py::register_algebra_proofs(m)?;
    native_algebra_py::register_native_algebra(m)?;
    Ok(())
}
