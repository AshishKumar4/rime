//! PyO3 adapters for `rime-canon`: `PyCanonNodeKinds`, `CanonSession`, BLAKE3 framing helpers,
//! and domain-separated canonical recipe keys (`TargetArtifactKey`, `ConfigKey`,
//! `ProgramBindingKey`, `PlacedProgramKey`, `RungProgramKey`, `RungRecordKey`,
//! `AheadArtifactKey`, and `LocalExecKey`).

use std::collections::HashMap;

use rime_canon::framing::{DigestWriter, to_hex};
use rime_canon::graph::{CANON_VERSION, CanonArena, CanonStats, NodeId, NodeKind};
use rime_canon::keys::{
    AheadArtifactKey, AheadArtifactRecipe, ArtifactRecipe, ConfigKey, LocalExecKey,
    ProgramBindingKey, ProgramBindingRecipe, RungProgramKey, RungProgramRecipe, RungRecordKey,
    RungRecordRecipe, SemanticKey, TargetArtifactKey,
};
use rime_facts::{AssemblerFingerprint, TargetSm};

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple,
};

use crate::digests::parse_hash32;
use crate::errors::val_err;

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
pub struct CanonSession {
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
        finalized(py, &self.arena, NodeId(root))
    }

    /// Finalizes the canonical `O(V + E + B)` digest rooted at `root` and binds it under `domain`,
    /// refusing graphs with non-portable unordered cyclic symmetry ties.
    fn finalize_config_key(&self, domain: &str, root: u32) -> PyResult<String> {
        Ok(ConfigKey::derive(domain, &self.arena, NodeId(root))
            .map_err(val_err)?
            .to_hex())
    }

    /// Finalizes the canonical `O(V + E + B)` digest rooted at `root` and returns its raw 32-byte
    /// BLAKE3 digest.
    fn finalize_digest_bytes<'py>(
        &self,
        py: Python<'py>,
        root: u32,
    ) -> PyResult<Bound<'py, PyBytes>> {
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
        let stats = stats_dict(py, CANON_VERSION, &batch.stats)?;
        Ok((out, stats))
    }
}

/// The statistics of one canonicalization, as Python reads them.
fn stats_dict<'py>(py: Python<'py>, version: u32, stats: &CanonStats) -> PyResult<Bound<'py, PyDict>> {
    let held = PyDict::new(py);
    held.set_item("version", version)?;
    held.set_item("nodes_visited", stats.nodes_visited)?;
    held.set_item("edges_visited", stats.edges_visited)?;
    held.set_item("acyclic_nodes", stats.acyclic_nodes)?;
    held.set_item("cyclic_nodes", stats.cyclic_nodes)?;
    held.set_item("encoded_bytes", stats.encoded_bytes)?;
    held.set_item("sort_comparisons", stats.sort_comparisons)?;
    held.set_item("unordered_cyclic_tie", usize::from(stats.unordered_cyclic_tie))?;
    Ok(held)
}

/// The versioned digest of the graph `arena` holds rooted at `root`, with its statistics.
pub(crate) fn finalized<'py>(
    py: Python<'py>,
    arena: &CanonArena,
    root: NodeId,
) -> PyResult<(String, Bound<'py, PyDict>)> {
    let res = arena.finalize(root).map_err(val_err)?;
    Ok((res.to_versioned_string(), stats_dict(py, res.version, &res.stats)?))
}

/// The digest of an array by its `dtype`'s name, its shape and its C-order bytes.
pub(crate) fn array_fingerprint(dtype_name: &str, shape: &[i64], raw_bytes: &[u8]) -> String {
    let mut w = DigestWriter::new(b"dew.array.v1");
    w.write_str(dtype_name);
    w.write_u64(shape.len() as u64);
    for &dim in shape {
        w.write_i64(dim);
    }
    w.write_bytes(raw_bytes);
    let (digest, _) = w.finalize();
    to_hex(&digest)
}

/// The digest of `data` under `domain`.
pub(crate) fn domain_bytes(domain: &str, data: &[u8]) -> String {
    let mut w = DigestWriter::new(domain.as_bytes());
    w.write_bytes(data);
    let (digest, _) = w.finalize();
    to_hex(&digest)
}

/// A plain Python value's canonical graph: one node a distinct object, so what is shared or cyclic
/// in the value is in the graph.
struct PlainGraph<'py> {
    arena: CanonArena,
    /// The node of each object met, by address (each is held by the container it was met in).
    nodes: HashMap<usize, NodeId>,
    /// The containers whose children are still to be read.
    pending: Vec<(NodeId, Bound<'py, PyAny>)>,
}

impl<'py> PlainGraph<'py> {
    fn node(&mut self, value: Bound<'py, PyAny>) -> PyResult<NodeId> {
        if let Some(&node) = self.nodes.get(&(value.as_ptr() as usize)) {
            return Ok(node);
        }
        let mut alloc = |kind, payload: &[u8]| self.arena.alloc_node(kind, payload).map_err(val_err);
        let (node, container) = if value.is_none() {
            (alloc(NodeKind::Null, b"")?, false)
        } else if let Ok(v) = value.downcast_exact::<PyBool>() {
            (alloc(NodeKind::Bool, &[u8::from(v.is_true())])?, false)
        } else if value.is_exact_instance_of::<PyInt>() {
            // Hexadecimal: Python bounds how long a decimal one it writes.
            let digits = value.call_method1("__format__", ("x",))?;
            (alloc(NodeKind::Int, digits.extract::<PyBackedStr>()?.as_bytes())?, false)
        } else if let Ok(v) = value.downcast_exact::<PyFloat>() {
            let v = v.value();
            // Python tells no NaN from another.
            let bits = if v.is_nan() { f64::NAN } else { v }.to_bits();
            (alloc(NodeKind::FloatBits, &bits.to_le_bytes())?, false)
        } else if value.is_exact_instance_of::<PyString>() {
            // UTF-8, and a lone surrogate (a file name that is not UTF-8 has them) as the three bytes no
            // UTF-8 text holds, so every `str` has its own.
            let text = value.call_method1("encode", ("utf-8", "surrogatepass"))?;
            (alloc(NodeKind::Str, text.downcast::<PyBytes>()?.as_bytes())?, false)
        } else if let Ok(v) = value.downcast_exact::<PyBytes>() {
            (alloc(NodeKind::Bytes, v.as_bytes())?, false)
        } else if value.is_exact_instance_of::<PyList>() {
            (alloc(NodeKind::Sequence, b"list")?, true)
        } else if value.is_exact_instance_of::<PyTuple>() {
            (alloc(NodeKind::Sequence, b"tuple")?, true)
        } else if value.is_exact_instance_of::<PySet>() {
            (alloc(NodeKind::UnorderedSet, b"set")?, true)
        } else if value.is_exact_instance_of::<PyFrozenSet>() {
            (alloc(NodeKind::UnorderedSet, b"frozenset")?, true)
        } else if value.is_exact_instance_of::<PyDict>() {
            (alloc(NodeKind::UnorderedMap, b"dict")?, true)
        } else {
            return Err(PyTypeError::new_err(format!(
                "canonical_key takes None, bool, int, float, str, bytes, list, tuple, set, frozenset \
                 and dict, each exactly, not {}",
                value.get_type().fully_qualified_name()?
            )));
        };
        self.nodes.insert(value.as_ptr() as usize, node);
        if container {
            self.pending.push((node, value));
        }
        Ok(node)
    }

    /// The graph of `value` and its node.
    fn of(value: Bound<'py, PyAny>) -> PyResult<(CanonArena, NodeId)> {
        let mut graph = Self {
            arena: CanonArena::new(),
            nodes: HashMap::new(),
            pending: Vec::new(),
        };
        let root = graph.node(value)?;
        while let Some((node, container)) = graph.pending.pop() {
            let mut children = Vec::with_capacity(container.len()?);
            if let Ok(dict) = container.downcast_exact::<PyDict>() {
                for (key, value) in dict {
                    let pair = [graph.node(key)?, graph.node(value)?];
                    let entry = graph
                        .arena
                        .alloc_node(NodeKind::MapEntry, b"")
                        .map_err(val_err)?;
                    graph.arena.set_children(entry, &pair).map_err(val_err)?;
                    children.push(entry);
                }
            } else {
                for item in container.try_iter()? {
                    children.push(graph.node(item?)?);
                }
            }
            graph.arena.set_children(node, &children).map_err(val_err)?;
        }
        Ok((graph.arena, root))
    }
}

/// The canonical key of a plain Python value under `domain`: equal for values of one structure in
/// any process, whatever order their dicts and sets hold, and different where a type, a value, an
/// order, or what is one object in a cycle differs.
#[pyfunction]
fn canonical_key(domain: &str, value: Bound<'_, PyAny>) -> PyResult<String> {
    let (arena, root) = PlainGraph::of(value)?;
    Ok(ConfigKey::derive(domain, &arena, root)
        .map_err(val_err)?
        .to_hex())
}

/// Computes a length-delimited BLAKE3 digest over an array header (`dtype`, `shape`) + raw C-order bytes.
#[pyfunction]
fn blake3_array_fingerprint(dtype_name: &str, shape: Vec<i64>, raw_bytes: &[u8]) -> String {
    array_fingerprint(dtype_name, &shape, raw_bytes)
}

/// Computes a length-delimited BLAKE3 digest over raw bytes with an explicit domain tag.
#[pyfunction]
fn blake3_domain_bytes(domain: &str, data: &[u8]) -> String {
    domain_bytes(domain, data)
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
fn derive_config_key(
    domain: &str,
    canon_version: u32,
    canon_digest_hex: &str,
    unordered_cyclic_tie: bool,
) -> PyResult<String> {
    let digest = parse_hash32(canon_digest_hex)?;
    Ok(
        ConfigKey::from_canon_digest(domain, canon_version, digest, unordered_cyclic_tie)
            .map_err(val_err)?
            .to_hex(),
    )
}

#[pyfunction]
#[pyo3(signature = (
    program_text_digest,
    in_tree_digest,
    out_tree_digest,
    arg_types=vec![],
    untold_attrs=vec![],
    compiler_options=vec![],
    hoisted_constant_digests=vec![],
))]
fn derive_program_binding_key(
    program_text_digest: &str,
    in_tree_digest: &str,
    out_tree_digest: &str,
    arg_types: Vec<String>,
    untold_attrs: Vec<(String, String)>,
    compiler_options: Vec<(String, String)>,
    hoisted_constant_digests: Vec<String>,
) -> PyResult<String> {
    let recipe = ProgramBindingRecipe {
        program_text_digest,
        in_tree_digest,
        out_tree_digest,
        arg_types: &arg_types,
        untold_attrs: &untold_attrs,
        compiler_options: &compiler_options,
        hoisted_constant_digests: &hoisted_constant_digests,
    };
    Ok(ProgramBindingKey::derive(&recipe)
        .map_err(val_err)?
        .to_hex())
}

#[pyfunction]
fn derive_placed_program_key(program_binding_hex: &str, device_ids: Vec<u32>) -> PyResult<String> {
    let key = ProgramBindingKey(parse_hash32(program_binding_hex)?);
    Ok(key.placed(&device_ids).to_hex())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    record_version,
    traced_digest,
    code_digests,
    splits,
    mesh_shape,
    target_key,
    runtime_versions,
    allocator_env,
    remat_policy,
))]
fn derive_rung_program_key(
    record_version: u32,
    traced_digest: &str,
    code_digests: Vec<String>,
    splits: Vec<i64>,
    mesh_shape: Vec<(String, u64)>,
    target_key: &str,
    runtime_versions: Vec<(String, String)>,
    allocator_env: Vec<(String, String)>,
    remat_policy: &str,
) -> PyResult<String> {
    let recipe = RungProgramRecipe {
        record_version,
        traced_digest,
        code_digests: &code_digests,
        splits: &splits,
        mesh_shape: &mesh_shape,
        target_key,
        runtime_versions: &runtime_versions,
        allocator_env: &allocator_env,
        remat_policy,
    };
    Ok(RungProgramKey::derive(&recipe).map_err(val_err)?.to_hex())
}

#[pyfunction]
#[pyo3(signature = (rung_program_hex, device_limits=vec![], xla_flags=vec![]))]
fn derive_rung_record_key(
    rung_program_hex: &str,
    device_limits: Vec<String>,
    xla_flags: Vec<String>,
) -> PyResult<String> {
    let program = RungProgramKey(parse_hash32(rung_program_hex)?);
    let recipe = RungRecordRecipe {
        program,
        device_limits: &device_limits,
        xla_flags: &xla_flags,
    };
    Ok(RungRecordKey::derive(&recipe).to_hex())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    generation,
    device_count,
    mesh_shape,
    build_target_digest,
    program_binding_hex,
    kernel_bundle_digest_hex=None,
    topology_digest=None,
    xla_flags=vec![],
))]
fn derive_ahead_artifact_key(
    generation: &str,
    device_count: u32,
    mesh_shape: Vec<(String, u64)>,
    build_target_digest: &str,
    program_binding_hex: &str,
    kernel_bundle_digest_hex: Option<&str>,
    topology_digest: Option<&str>,
    xla_flags: Vec<String>,
) -> PyResult<String> {
    let program = ProgramBindingKey(parse_hash32(program_binding_hex)?);
    let kernel_bundle_digest = match kernel_bundle_digest_hex {
        Some(hex) => Some(parse_hash32(hex)?),
        None => None,
    };
    let recipe = AheadArtifactRecipe {
        generation,
        device_count,
        mesh_shape: &mesh_shape,
        build_target_digest,
        program,
        kernel_bundle_digest,
        topology_digest,
        xla_flags: &xla_flags,
    };
    Ok(AheadArtifactKey::derive(&recipe)
        .map_err(val_err)?
        .to_hex())
}

#[pyfunction]
fn fresh_local_exec_key() -> u64 {
    LocalExecKey::fresh().raw_process_local()
}

pub fn register_canon(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CANON_VERSION", CANON_VERSION)?;
    let node_kinds = PyDict::new(m.py());
    for &(name, tag) in NodeKind::ALL_TAGS {
        node_kinds.set_item(name, tag)?;
    }
    m.add("CANON_NODE_KINDS", node_kinds)?;
    m.add_class::<PyCanonNodeKinds>()?;
    m.add("NODE_KINDS", Py::new(m.py(), PyCanonNodeKinds)?)?;
    m.add_class::<CanonSession>()?;

    m.add_function(wrap_pyfunction!(canonical_key, m)?)?;
    m.add_function(wrap_pyfunction!(blake3_array_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(blake3_domain_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(blake3_file, m)?)?;
    m.add_function(wrap_pyfunction!(derive_target_artifact_key, m)?)?;
    m.add_function(wrap_pyfunction!(derive_config_key, m)?)?;
    m.add_function(wrap_pyfunction!(derive_program_binding_key, m)?)?;
    m.add_function(wrap_pyfunction!(derive_placed_program_key, m)?)?;
    m.add_function(wrap_pyfunction!(derive_rung_program_key, m)?)?;
    m.add_function(wrap_pyfunction!(derive_rung_record_key, m)?)?;
    m.add_function(wrap_pyfunction!(derive_ahead_artifact_key, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_local_exec_key, m)?)?;
    Ok(())
}
