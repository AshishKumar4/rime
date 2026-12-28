//! `StatedWalk`: a Python value walked into one canonical graph (`rime_canon::graph::CanonArena`) and
//! its digest, in one pass over an explicit stack, no Python frame a node.
//!
//! The walk states Python's own values itself: its exact scalars, its containers (each one node an
//! object, interned by its identity in its caller's context, so what is shared or cyclic in the value
//! is in the graph), NumPy's arrays and dtypes, an instance of a class whose fields its caller names
//! (`record_fields`), and (when `jax_values=True`) JAX programs (`Jaxpr`/`ClosedJaxpr`) and library
//! values (`ShapedArray`, `Mesh`, `AbstractMesh`, `NamedSharding`, `PartitionSpec`, `Layout`,
//! `Device`, `SingleDeviceSharding`, `jax.Array`, `Primitive`, `HiPrim`, `enum.Enum`). Every other
//! value asks its caller (`ask`), or in `canonical_parameter_key` / `plain_key` consults `resolve`.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString,
    PyTuple, PyType,
};
use rime_canon::graph::{CanonArena, NodeId, NodeKind};
use rime_canon::keys::ConfigKey;

use crate::canon_py::{array_fingerprint, domain_bytes, finalized};
use crate::errors::val_err;

fn kind_of(tag: u8) -> PyResult<NodeKind> {
    NodeKind::from_u8(tag).ok_or_else(|| val_err(format!("unknown NodeKind tag {tag}")))
}

fn type_path(kind: &Bound<'_, PyType>) -> PyResult<String> {
    let module: String = kind.getattr("__module__")?.extract()?;
    let qual: String = kind.getattr("__qualname__")?.extract()?;
    Ok(format!("{module}\0{qual}"))
}

/// A leaf its caller states a value as (`StatedWalk`'s `ask`): a node kind's tag and its payload.
#[pyclass(name = "StatedLeaf", module = "_rime", frozen)]
pub struct StatedLeaf {
    kind: NodeKind,
    payload: Vec<u8>,
}

#[pymethods]
impl StatedLeaf {
    #[new]
    fn new(kind: u8, payload: &[u8]) -> PyResult<Self> {
        Ok(Self {
            kind: kind_of(kind)?,
            payload: payload.to_vec(),
        })
    }
}

/// A node its caller states a value as (`StatedWalk`'s `ask`): a node kind's tag, its payload and
/// the values under it, each `(value, at, entry)`, walked as the value it answers for is. `interned`,
/// the node is the object's in its context, made once a walk however often the walk meets it; else
/// one node a meeting (a node under another, a value's synthetic part, is never interned).
#[pyclass(name = "StatedNode", module = "_rime", frozen)]
pub struct StatedNode {
    kind: NodeKind,
    payload: Vec<u8>,
    children: Vec<(Py<PyAny>, Py<PyString>, Py<PyAny>)>,
    interned: bool,
}

#[pymethods]
impl StatedNode {
    #[new]
    #[pyo3(signature = (kind, payload, children, *, interned = false))]
    fn new(
        kind: u8,
        payload: &[u8],
        children: Vec<(Py<PyAny>, Py<PyString>, Py<PyAny>)>,
        interned: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            kind: kind_of(kind)?,
            payload: payload.to_vec(),
            children,
            interned,
        })
    }
}

/// The walk of a Python value into its canonical graph: `ask(value, at, entry)` states each value the
/// walk does not (`StatedLeaf`, `StatedNode`, or `None` for a container of a subclass);
/// `record_fields(type)` names the fields an instance of a class is stated by, or `None` where it is
/// no record; `known` states the objects its keys are the identities of, as the values they map to;
/// `refused` is the error a value with no form raises. An entry, `(receiver, names)`, is the context
/// each value is read in, by which the walk interns it. `unordered`, a set's and a mapping's members
/// are stated whatever their order. With `jax_values=True`, JAX programs (`Jaxpr`/`ClosedJaxpr`) and
/// library values are walked directly into the arena under `(sized, placed, here)`.
#[derive(Clone, Copy)]
struct WalkFlags {
    unordered: bool,
    jax_values: bool,
    own: bool,
    sized: bool,
    placed: bool,
    here: bool,
}

#[pyclass(name = "StatedWalk", module = "_rime", frozen)]
pub struct StatedWalk {
    ask: Py<PyAny>,
    record_fields: Py<PyAny>,
    known: Py<PyAny>,
    refused: Py<PyType>,
    stated_functions: Option<Py<PyAny>>,
    unstated: Option<Py<PyType>>,
    flags: WalkFlags,
}

#[pymethods]
impl StatedWalk {
    #[new]
    #[pyo3(signature = (
        ask,
        record_fields,
        known,
        refused,
        *,
        unordered = false,
        jax_values = false,
        own = true,
        sized = true,
        placed = true,
        here = false,
        stated_functions = None,
        unstated = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ask: Py<PyAny>,
        record_fields: Py<PyAny>,
        known: Py<PyAny>,
        refused: Py<PyType>,
        unordered: bool,
        jax_values: bool,
        own: bool,
        sized: bool,
        placed: bool,
        here: bool,
        stated_functions: Option<Py<PyAny>>,
        unstated: Option<Py<PyType>>,
    ) -> Self {
        Self {
            ask,
            record_fields,
            known,
            refused,
            stated_functions,
            unstated,
            flags: WalkFlags { unordered, jax_values, own, sized, placed, here },
        }
    }

    /// `value`'s versioned digest (`canon:v4:<blake3>`) and the statistics of its canonicalization.
    fn digest<'py>(
        &self,
        py: Python<'py>,
        value: Bound<'py, PyAny>,
        at: Bound<'py, PyString>,
        entry: Bound<'py, PyAny>,
    ) -> PyResult<(String, Bound<'py, PyDict>)> {
        let mut walk = Walk::from_stated(py, self)?;
        let root = walk.run(value, at, entry)?;
        finalized(py, &walk.arena, root)
    }

    /// `value`'s portable key under `domain` (`rime_canon::keys::ConfigKey`), refusing a graph whose
    /// unordered members tie in a cycle.
    fn config_key<'py>(
        &self,
        py: Python<'py>,
        domain: &str,
        value: Bound<'py, PyAny>,
        at: Bound<'py, PyString>,
        entry: Bound<'py, PyAny>,
    ) -> PyResult<String> {
        let mut walk = Walk::from_stated(py, self)?;
        let root = walk.run(value, at, entry)?;
        Ok(ConfigKey::derive(domain, &walk.arena, root)
            .map_err(val_err)?
            .to_hex())
    }
}

/// Canonical domain-separated BLAKE3 hex key of `value` (including `Jaxpr`/`ClosedJaxpr`, JAX
/// library values, dataclasses, enums, NumPy arrays/scalars, and unordered containers) paired with
/// the ordered tuple of process-local opaque objects encountered (empty iff portable across
/// processes). Each distinct opaque object receives a unique slot in the digest and is retained in
/// the returned tuple so callers hold strong references and never confuse non-portable entries.
#[pyfunction]
#[pyo3(signature = (
    value,
    *,
    domain,
    sized = true,
    placed = true,
    resolve = None,
    stated_functions = None,
    unstated = None,
))]
#[allow(clippy::too_many_arguments)]
fn canonical_parameter_key<'py>(
    py: Python<'py>,
    value: Bound<'py, PyAny>,
    domain: &str,
    sized: bool,
    placed: bool,
    resolve: Option<Bound<'py, PyAny>>,
    stated_functions: Option<Bound<'py, PyAny>>,
    unstated: Option<Bound<'py, PyType>>,
) -> PyResult<(String, Bound<'py, PyTuple>)> {
    let mut walk = Walk::for_param_key(
        py,
        sized,
        placed,
        resolve,
        stated_functions,
        unstated,
        false,
    )?;
    let root_at = PyString::new(py, "value");
    let root_entry = (py.None(), PyFrozenSet::empty(py)?).into_pyobject(py)?.into_any();
    let root = walk.run(value, root_at, root_entry)?;
    let opaques = walk.take_opaques(py)?;
    let key = ConfigKey::derive(domain, &walk.arena, root)
        .map_err(val_err)?
        .to_hex();
    Ok((key, opaques))
}

/// Portable canonical BLAKE3 hex key of `value` under `domain`, or `None` if any reachable part
/// requires local process identity (tracers, non-addressable arrays, object-dtype arrays,
/// identity-compared or extra-state dataclasses, unstated functions, or unknown objects).
#[pyfunction]
#[pyo3(signature = (
    value,
    *,
    domain,
    sized = true,
    placed = true,
    stated_functions = None,
    unstated = None,
))]
fn plain_key(
    py: Python<'_>,
    value: Bound<'_, PyAny>,
    domain: &str,
    sized: bool,
    placed: bool,
    stated_functions: Option<Bound<'_, PyAny>>,
    unstated: Option<Bound<'_, PyType>>,
) -> PyResult<Option<String>> {
    let mut walk = Walk::for_param_key(
        py,
        sized,
        placed,
        None,
        stated_functions,
        unstated,
        true,
    )?;
    let root_at = PyString::new(py, "value");
    let root_entry = (py.None(), PyFrozenSet::empty(py)?).into_pyobject(py)?.into_any();
    let root = walk.run(value, root_at, root_entry)?;
    if !walk.is_portable() {
        return Ok(None);
    }
    Ok(Some(
        ConfigKey::derive(domain, &walk.arena, root)
            .map_err(val_err)?
            .to_hex(),
    ))
}

/// Where a value lies in the value walked, as a refusal and `ask` read it: each step below the one above
/// it, written out only where one is read, a mapping's key's `repr` among it.
struct At<'py> {
    above: Option<Rc<At<'py>>>,
    step: Step<'py>,
}

enum Step<'py> {
    Text(Bound<'py, PyString>),
    Index(usize),
    /// A mapping's key, as its `repr` writes it, read once where the walk meets the entry.
    Key(String),
    Field(Bound<'py, PyString>),
}

impl<'py> At<'py> {
    fn text_of(text: Bound<'py, PyString>) -> Rc<Self> {
        Rc::new(Self {
            above: None,
            step: Step::Text(text),
        })
    }

    fn below(above: &Rc<Self>, step: Step<'py>) -> Rc<Self> {
        Rc::new(Self {
            above: Some(above.clone()),
            step,
        })
    }

    fn text(&self) -> PyResult<String> {
        let mut parts: Vec<&At<'py>> = vec![self];
        while let Some(above) = &parts[parts.len() - 1].above {
            parts.push(above.as_ref());
        }
        let mut out = String::new();
        for part in parts.into_iter().rev() {
            match &part.step {
                Step::Text(text) => out.push_str(text.to_str()?),
                Step::Index(pos) => out.push_str(&format!("[{pos}]")),
                Step::Key(key) => out.push_str(&format!("[{key}]")),
                Step::Field(name) => out.push_str(&format!(".{}", name.to_str()?)),
            }
        }
        Ok(out)
    }

    fn string(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        match (&self.above, &self.step) {
            (None, Step::Text(text)) => Ok(text.clone()),
            _ => Ok(PyString::new(py, &self.text()?)),
        }
    }
}

impl Drop for At<'_> {
    /// Each step above freed in turn where this was its last holder, as deep as the value walked is.
    fn drop(&mut self) {
        let mut above = self.above.take();
        while let Some(held) = above {
            above = match Rc::try_unwrap(held) {
                Ok(mut freed) => freed.above.take(),
                Err(_) => None,
            };
        }
    }
}

/// A value to state, a synthetic node of the walk's own, or an already-allocated node id.
enum Item<'py> {
    Value(Bound<'py, PyAny>),
    Synthetic(NodeKind, Vec<u8>, Vec<Child<'py>>),
    Ready(NodeId),
}

struct Child<'py> {
    item: Item<'py>,
    at: Rc<At<'py>>,
    entry: Bound<'py, PyAny>,
}

enum Frame<'py> {
    Visit {
        child: Child<'py>,
        use_known: bool,
        slots: usize,
        pos: usize,
    },
    Finish {
        node: NodeId,
        slots: usize,
    },
    PopResolving {
        ptr: usize,
    },
}

/// NumPy's types and functions, where a process has imported it (one that has not holds no array).
#[derive(Clone)]
struct Numpy<'py> {
    generic: Bound<'py, PyAny>,
    ndarray: Bound<'py, PyAny>,
    dtype: Bound<'py, PyAny>,
    asarray: Bound<'py, PyAny>,
    contiguous: Bound<'py, PyAny>,
}

/// JAX's types and helpers, loaded strictly when `jax_values=True` and `jax` is already imported.
#[derive(Clone)]
struct Jax<'py> {
    array_cls: Bound<'py, PyAny>,
    typeof_fn: Bound<'py, PyAny>,
    device_cls: Bound<'py, PyAny>,
    shaped_array_cls: Bound<'py, PyAny>,
    tracer_cls: Bound<'py, PyAny>,
    jaxpr_cls: Bound<'py, PyAny>,
    closed_jaxpr_cls: Bound<'py, PyAny>,
    literal_cls: Bound<'py, PyAny>,
    drop_var_cls: Bound<'py, PyAny>,
    primitive_cls: Bound<'py, PyAny>,
    mesh_cls: Bound<'py, PyAny>,
    abstract_mesh_cls: Bound<'py, PyAny>,
    named_sharding_cls: Bound<'py, PyAny>,
    partition_spec_cls: Bound<'py, PyAny>,
    sharding_cls: Bound<'py, PyAny>,
    is_single_device_sharding: Bound<'py, PyAny>,
    layout_cls: Bound<'py, PyAny>,
    layout_auto: Bound<'py, PyAny>,
    unspecified: Bound<'py, PyAny>,
    input_effect_cls: Bound<'py, PyAny>,
    hi_prim_cls: Bound<'py, PyAny>,
    typed_literal_types: [Bound<'py, PyAny>; 4],
    prng_key_dtype: Bound<'py, PyAny>,
    key_ty_cls: Bound<'py, PyAny>,
    prng_impl_cls: Bound<'py, PyAny>,
    builtin_prng_impls: Vec<(String, Bound<'py, PyAny>)>,
    issubdtype: Bound<'py, PyAny>,
    key_data: Bound<'py, PyAny>,
    eqn_ctx_names: Bound<'py, PyAny>,
    function_type: Bound<'py, PyAny>,
}

impl<'py> Jax<'py> {
    fn load_if_imported(py: Python<'py>, modules: &Bound<'py, PyDict>) -> PyResult<Option<Self>> {
        if modules.get_item("jax")?.is_none() {
            return Ok(None);
        }
        let jax = py.import("jax")?;
        let jax_core = py.import("jax.core")?;
        let jax_src_core = py.import("jax._src.core")?;
        let jax_extend_core = py.import("jax.extend.core")?;
        let jax_sharding = py.import("jax.sharding")?;
        let jax_effects = py.import("jax._src.effects")?;
        let jax_dtypes = py.import("jax.dtypes")?;
        let jax_random = py.import("jax.random")?;
        let jax_prng = py.import("jax._src.random.prng")?;
        let jax_config = py.import("jax._src.config")?;
        let prng_enum_values = jax
            .getattr("config")?
            .getattr("meta")?
            .get_item("jax_default_prng_impl")?
            .get_item(2)?
            .get_item("enum_values")?;
        let key_dtype_fn = jax_random.getattr("key_dtype")?;
        let mut builtin_prng_impls = Vec::new();
        for name_obj in prng_enum_values.try_iter()? {
            let name: String = name_obj?.extract()?;
            let impl_obj = key_dtype_fn.call1((&name,))?.getattr("_impl")?;
            builtin_prng_impls.push((name, impl_obj));
        }
        let layout_cls = py.import("jax.experimental.layout")?.getattr("Layout")?;
        let layout_auto = layout_cls.getattr("AUTO")?;
        let unspecified = py.import("jax._src.named_sharding")?.getattr("UNSPECIFIED")?;
        let hi_prim_cls = py.import("jax._src.hijax")?.getattr("HiPrim")?;
        let lit_mod = py.import("jax._src.literals")?;
        let typed_literal_types = [
            lit_mod.getattr("TypedNdArray")?,
            lit_mod.getattr("TypedInt")?,
            lit_mod.getattr("TypedFloat")?,
            lit_mod.getattr("TypedComplex")?,
        ];
        let function_type = py.import("types")?.getattr("FunctionType")?;
        Ok(Some(Self {
            array_cls: jax.getattr("Array")?,
            typeof_fn: jax.getattr("typeof")?,
            device_cls: jax.getattr("Device")?,
            shaped_array_cls: jax_core.getattr("ShapedArray")?,
            tracer_cls: jax_src_core.getattr("Tracer")?,
            jaxpr_cls: jax_extend_core.getattr("Jaxpr")?,
            closed_jaxpr_cls: jax_extend_core.getattr("ClosedJaxpr")?,
            literal_cls: jax_extend_core.getattr("Literal")?,
            drop_var_cls: jax_extend_core.getattr("DropVar")?,
            primitive_cls: jax_extend_core.getattr("Primitive")?,
            mesh_cls: jax_sharding.getattr("Mesh")?,
            abstract_mesh_cls: jax_sharding.getattr("AbstractMesh")?,
            named_sharding_cls: jax_sharding.getattr("NamedSharding")?,
            partition_spec_cls: jax_sharding.getattr("PartitionSpec")?,
            sharding_cls: jax_sharding.getattr("Sharding")?,
            is_single_device_sharding: jax_sharding.getattr("is_single_device_sharding")?,
            layout_cls,
            layout_auto,
            unspecified,
            input_effect_cls: jax_effects.getattr("JaxprInputEffect")?,
            hi_prim_cls,
            typed_literal_types,
            prng_key_dtype: jax_dtypes.getattr("prng_key")?,
            key_ty_cls: jax_prng.getattr("KeyTy")?,
            prng_impl_cls: jax_prng.getattr("PRNGImpl")?,
            builtin_prng_impls,
            issubdtype: jax_dtypes.getattr("issubdtype")?,
            key_data: jax_random.getattr("key_data")?,
            eqn_ctx_names: jax_config.getattr("jaxpr_eqn_ctx_names")?,
            function_type,
        }))
    }
}

#[derive(Clone)]
enum RecordSpec<'py> {
    NotRecord,
    IdentityOnly,
    Fields {
        names: Rc<[Bound<'py, PyString>]>,
        field_names: Rc<HashSet<String>>,
        has_dict_in_mro: bool,
    },
}

enum KeyMode<'py> {
    Ask {
        ask: Bound<'py, PyAny>,
        record_fields: Bound<'py, PyAny>,
        refused: Bound<'py, PyType>,
        /// Each object `ask` stated as a leaf in a context, by its identity and the context.
        leaves: HashMap<(usize, u64), (NodeKind, Vec<u8>)>,
    },
    Param {
        resolve: Option<Bound<'py, PyAny>>,
        dc_is_dataclass: Bound<'py, PyAny>,
        dc_fields: Bound<'py, PyAny>,
        object_eq: Bound<'py, PyAny>,
        resolved: HashMap<usize, Bound<'py, PyAny>>,
        resolving: HashSet<usize>,
        fail_fast_opaque: bool,
        opaques: Vec<Bound<'py, PyAny>>,
        opaque_slots: HashMap<usize, u32>,
    },
}

impl<'py> KeyMode<'py> {
    fn param(
        py: Python<'py>,
        resolve: Option<Bound<'py, PyAny>>,
        fail_fast_opaque: bool,
    ) -> PyResult<Self> {
        let dc = py.import("dataclasses")?;
        let object_eq = py.import("builtins")?.getattr("object")?.getattr("__eq__")?;
        Ok(Self::Param {
            resolve,
            dc_is_dataclass: dc.getattr("is_dataclass")?,
            dc_fields: dc.getattr("fields")?,
            object_eq,
            resolved: HashMap::new(),
            resolving: HashSet::new(),
            fail_fast_opaque,
            opaques: Vec::new(),
            opaque_slots: HashMap::new(),
        })
    }
}

struct Walk<'py> {
    py: Python<'py>,
    mode: KeyMode<'py>,
    flags: WalkFlags,
    stated_functions: Option<Bound<'py, PyAny>>,
    unstated: Option<Bound<'py, PyType>>,
    known: HashMap<usize, Bound<'py, PyAny>>,
    mapping: Bound<'py, PyAny>,
    partial: Bound<'py, PyAny>,
    enum_cls: Option<Bound<'py, PyAny>>,
    numpy: Option<Numpy<'py>>,
    jax: Option<Jax<'py>>,
    arena: CanonArena,
    /// Every object whose identity keys a node, an answer or a context, held so none is freed and its
    /// identity taken by another within the walk.
    pinned: Vec<Bound<'py, PyAny>>,
    contexts: Bound<'py, PyDict>,
    entries: HashMap<(bool, usize), u64>,
    /// Each class met, by its identity, with its record specification.
    records: HashMap<usize, RecordSpec<'py>>,
    slots: Vec<Vec<NodeId>>,
    stack: Vec<Frame<'py>>,
}

#[derive(Clone)]
struct WalkTypes<'py> {
    mapping: Bound<'py, PyAny>,
    partial: Bound<'py, PyAny>,
    enum_cls: Option<Bound<'py, PyAny>>,
    numpy: Option<Numpy<'py>>,
    jax: Option<Jax<'py>>,
}

impl<'py> Walk<'py> {
    fn load_numpy(modules: &Bound<'py, PyDict>) -> PyResult<Option<Numpy<'py>>> {
        match modules.get_item("numpy")? {
            Some(numpy) => Ok(Some(Numpy {
                generic: numpy.getattr("generic")?,
                ndarray: numpy.getattr("ndarray")?,
                dtype: numpy.getattr("dtype")?,
                asarray: numpy.getattr("asarray")?,
                contiguous: numpy.getattr("ascontiguousarray")?,
            })),
            None => Ok(None),
        }
    }

    fn fresh(
        py: Python<'py>,
        mode: KeyMode<'py>,
        flags: WalkFlags,
        stated_functions: Option<Bound<'py, PyAny>>,
        unstated: Option<Bound<'py, PyType>>,
        known: HashMap<usize, Bound<'py, PyAny>>,
        types: WalkTypes<'py>,
    ) -> Self {
        Self {
            py, mode, flags, stated_functions, unstated, known,
            mapping: types.mapping,
            partial: types.partial,
            enum_cls: types.enum_cls,
            numpy: types.numpy,
            jax: types.jax,
            arena: CanonArena::new(),
            pinned: Vec::new(),
            contexts: PyDict::new(py),
            entries: HashMap::new(),
            records: HashMap::new(),
            slots: Vec::new(),
            stack: Vec::new(),
        }
    }

    fn with_mode(
        py: Python<'py>,
        mode: KeyMode<'py>,
        flags: WalkFlags,
        stated_functions: Option<Bound<'py, PyAny>>,
        unstated: Option<Bound<'py, PyType>>,
        known: HashMap<usize, Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let modules_any = py.import("sys")?.getattr("modules")?;
        let modules = modules_any.downcast::<PyDict>()?;
        let numpy = Self::load_numpy(modules)?;
        let (enum_cls, jax) = if flags.jax_values {
            (
                Some(py.import("enum")?.getattr("Enum")?),
                Jax::load_if_imported(py, modules)?,
            )
        } else {
            (None, None)
        };
        let types = WalkTypes {
            mapping: py.import("collections.abc")?.getattr("Mapping")?,
            partial: py.import("functools")?.getattr("partial")?,
            enum_cls,
            numpy,
            jax,
        };
        Ok(Self::fresh(py, mode, flags, stated_functions, unstated, known, types))
    }

    fn from_stated(py: Python<'py>, spec: &StatedWalk) -> PyResult<Self> {
        let mut known = HashMap::new();
        for pair in spec.known.bind(py).call_method0("items")?.try_iter()? {
            let (key, value) = unpacked(&pair?)?;
            known.insert(key.extract::<usize>()?, value);
        }
        Self::with_mode(
            py,
            KeyMode::Ask {
                ask: spec.ask.bind(py).clone(),
                record_fields: spec.record_fields.bind(py).clone(),
                refused: spec.refused.bind(py).clone(),
                leaves: HashMap::new(),
            },
            spec.flags,
            spec.stated_functions.as_ref().map(|v| v.bind(py).clone()),
            spec.unstated.as_ref().map(|v| v.bind(py).clone()),
            known,
        )
    }

    fn for_param_key(
        py: Python<'py>,
        sized: bool,
        placed: bool,
        resolve: Option<Bound<'py, PyAny>>,
        stated_functions: Option<Bound<'py, PyAny>>,
        unstated: Option<Bound<'py, PyType>>,
        fail_fast_opaque: bool,
    ) -> PyResult<Self> {
        Self::with_mode(
            py,
            KeyMode::param(py, resolve, fail_fast_opaque)?,
            WalkFlags { unordered: true, jax_values: true, own: true, sized, placed, here: false },
            stated_functions,
            unstated,
            HashMap::new(),
        )
    }

    fn subwalk_plain_program(&self) -> PyResult<Self> {
        let types = WalkTypes {
            mapping: self.mapping.clone(),
            partial: self.partial.clone(),
            enum_cls: self.enum_cls.clone(),
            numpy: self.numpy.clone(),
            jax: self.jax.clone(),
        };
        Ok(Self::fresh(
            self.py,
            KeyMode::param(self.py, None, true)?,
            WalkFlags {
                unordered: true,
                jax_values: true,
                own: true,
                sized: self.flags.sized,
                placed: self.flags.placed,
                here: self.flags.here,
            },
            self.stated_functions.clone(),
            self.unstated.clone(),
            HashMap::new(),
            types,
        ))
    }

    fn is_portable(&self) -> bool {
        match &self.mode {
            KeyMode::Ask { .. } => true,
            KeyMode::Param { opaques, .. } => opaques.is_empty(),
        }
    }

    fn take_opaques(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        match &mut self.mode {
            KeyMode::Ask { .. } => Ok(PyTuple::empty(py)),
            KeyMode::Param { opaques, .. } => PyTuple::new(py, std::mem::take(opaques)),
        }
    }

    fn aborted(&self) -> bool {
        matches!(
            &self.mode,
            KeyMode::Param {
                fail_fast_opaque: true,
                opaques,
                ..
            } if !opaques.is_empty()
        )
    }

    fn run(
        &mut self,
        value: Bound<'py, PyAny>,
        at: Bound<'py, PyString>,
        entry: Bound<'py, PyAny>,
    ) -> PyResult<NodeId> {
        self.slots.push(vec![NodeId(0)]);
        let child = Child {
            item: Item::Value(value),
            at: At::text_of(at),
            entry,
        };
        self.stack.push(Frame::Visit {
            child,
            use_known: true,
            slots: 0,
            pos: 0,
        });
        while let Some(frame) = self.stack.pop() {
            if self.aborted() {
                break;
            }
            match frame {
                Frame::Finish { node, slots } => {
                    let held = std::mem::take(&mut self.slots[slots]);
                    self.arena.set_children(node, &held).map_err(val_err)?;
                }
                Frame::PopResolving { ptr } => {
                    if let KeyMode::Param { resolving, .. } = &mut self.mode {
                        resolving.remove(&ptr);
                    }
                }
                Frame::Visit {
                    child,
                    use_known,
                    slots,
                    pos,
                } => {
                    let node = self.visit(child, use_known)?;
                    self.slots[slots][pos] = node;
                }
            }
        }
        Ok(self.slots[0][0])
    }

    fn alloc(&mut self, kind: NodeKind, payload: &[u8]) -> PyResult<NodeId> {
        self.arena.alloc_node(kind, payload).map_err(val_err)
    }

    /// Marks the walk non-portable in `Param` mode (assigning a per-instance slot in `opaques` and
    /// returning an `OpaqueRef` node), or raises the configured refusal error in `Ask` mode.
    fn refuse_or_opaque(
        &mut self,
        value: &Bound<'py, PyAny>,
        message: String,
    ) -> PyResult<NodeId> {
        let slot = match &mut self.mode {
            KeyMode::Ask { refused, .. } => return Err(PyErr::from_type(refused.clone(), message)),
            KeyMode::Param {
                fail_fast_opaque,
                opaques,
                opaque_slots,
                ..
            } => {
                if *fail_fast_opaque {
                    if opaques.is_empty() {
                        opaques.push(value.clone());
                    }
                    return Ok(NodeId(0));
                }
                let ptr = value.as_ptr() as usize;
                match opaque_slots.get(&ptr) {
                    Some(&slot) => slot,
                    None => {
                        let slot = opaques.len() as u32;
                        opaques.push(value.clone());
                        opaque_slots.insert(ptr, slot);
                        slot
                    }
                }
            }
        };
        let path = type_path(&value.get_type())?;
        let payload = format!("{path}\0{slot}");
        self.alloc(NodeKind::OpaqueRef, payload.as_bytes())
    }

    /// The context `entry` names, read with or without `known`, as the walk's interning keys it:
    /// `entry`'s receiver by its identity and the names it holds.
    fn context(&mut self, entry: &Bound<'py, PyAny>, use_known: bool) -> PyResult<u64> {
        let held = (use_known, entry.as_ptr() as usize);
        if let Some(&context) = self.entries.get(&held) {
            return Ok(context);
        }
        let (receiver, names): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry.extract()?;
        let receiver = if receiver.is_none() {
            0
        } else {
            receiver.as_ptr() as usize
        };
        let key = (use_known, receiver, names).into_pyobject(self.py)?;
        let context = match self.contexts.get_item(&key)? {
            Some(context) => context.extract()?,
            None => {
                let context = self.contexts.len() as u64 + 1;
                self.contexts.set_item(&key, context)?;
                context
            }
        };
        self.entries.insert(held, context);
        self.pinned.push(entry.clone());
        Ok(context)
    }

    fn intern(
        &mut self,
        value: &Bound<'py, PyAny>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
        kind: NodeKind,
        payload: &[u8],
    ) -> PyResult<(NodeId, bool)> {
        let context = self.context(entry, use_known)?;
        let (node, inserted) = self
            .arena
            .intern_or_alloc(value.as_ptr() as u64, context, kind, payload)
            .map_err(val_err)?;
        if inserted {
            self.pinned.push(value.clone());
        }
        Ok((node, inserted))
    }

    fn push(&mut self, node: NodeId, children: Vec<Child<'py>>, use_known: bool) {
        if children.is_empty() {
            return;
        }
        let slots = self.slots.len();
        self.slots.push(vec![NodeId(0); children.len()]);
        self.stack.push(Frame::Finish { node, slots });
        for (pos, child) in children.into_iter().enumerate().rev() {
            self.stack.push(Frame::Visit {
                child,
                use_known,
                slots,
                pos,
            });
        }
    }

    fn child(
        &self,
        value: Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
    ) -> Child<'py> {
        Child {
            item: Item::Value(value),
            at: at.clone(),
            entry: entry.clone(),
        }
    }

    fn synthetic_child(
        &self,
        kind: NodeKind,
        payload: Vec<u8>,
        children: Vec<Child<'py>>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
    ) -> Child<'py> {
        Child {
            item: Item::Synthetic(kind, payload, children),
            at: at.clone(),
            entry: entry.clone(),
        }
    }

    fn children_of(&self, node: &StatedNode) -> Vec<Child<'py>> {
        node.children
            .iter()
            .map(|(value, at, entry)| Child {
                item: Item::Value(value.bind(self.py).clone()),
                at: At::text_of(at.bind(self.py).clone()),
                entry: entry.bind(self.py).clone(),
            })
            .collect()
    }

    fn visit(&mut self, child: Child<'py>, use_known: bool) -> PyResult<NodeId> {
        let Child { item, at, entry } = child;
        let value = match item {
            Item::Ready(node) => return Ok(node),
            Item::Synthetic(kind, payload, children) => {
                let node = self.alloc(kind, &payload)?;
                self.push(node, children, use_known);
                return Ok(node);
            }
            Item::Value(value) => value,
        };
        if let Ok(leaf) = value.downcast_exact::<StatedLeaf>() {
            let leaf = leaf.get();
            return self.alloc(leaf.kind, &leaf.payload);
        }
        if let Ok(node) = value.downcast_exact::<StatedNode>() {
            let node = node.get();
            if node.interned {
                return Err(PyTypeError::new_err(format!(
                    "{}: a StatedNode under another is no object's, which none interns",
                    at.text()?
                )));
            }
            let id = self.alloc(node.kind, &node.payload)?;
            let children = self.children_of(node);
            self.push(id, children, use_known);
            return Ok(id);
        }
        if use_known && let Some(held) = self.known.get(&(value.as_ptr() as usize)).cloned() {
            // Held while the walk keys by its identity, so no object freed within it takes that.
            self.pinned.push(value.clone());
            let node = self.alloc(NodeKind::KnownOverride, b"")?;
            let children = vec![self.child(held, &at, &entry)];
            self.push(node, children, false);
            return Ok(node);
        }
        if let Some(node) = self.scalar(&value)? {
            return Ok(node);
        }
        if let Some(node) = self.container(&value, &at, &entry, use_known, true)? {
            return Ok(node);
        }
        if let Some(node) = self.array(&value, &at, true)? {
            return Ok(node);
        }
        if self.flags.jax_values
            && let Some(node) = self.jax_or_enum_value(&value, &at, &entry, use_known)?
        {
            return Ok(node);
        }
        if let Some(node) = self.record(&value, &at, &entry, use_known)? {
            return Ok(node);
        }
        if self.flags.jax_values
            && matches!(self.mode, KeyMode::Ask { .. })
            && let Some(node) = self.saved_scalar_or_enum(&value)?
        {
            return Ok(node);
        }
        self.asked(value, at, entry, use_known)
    }

    /// A value of an exact scalar type, by its bits: a float as Python writes its hex, a complex its
    /// parts', bytes by their digest.
    fn scalar(&mut self, value: &Bound<'py, PyAny>) -> PyResult<Option<NodeId>> {
        let node = if let Ok(text) = value.downcast_exact::<PyString>() {
            self.alloc(NodeKind::Str, text.to_str()?.as_bytes())?
        } else if value.is_none() {
            self.alloc(NodeKind::Null, b"")?
        } else if let Ok(flag) = value.downcast_exact::<PyBool>() {
            self.alloc(NodeKind::Bool, &[u8::from(flag.is_true())])?
        } else if value.is_exact_instance_of::<PyInt>() {
            self.alloc(NodeKind::Int, value.str()?.to_str()?.as_bytes())?
        } else if value.is_exact_instance_of::<PyFloat>() {
            let bits = value.call_method0("hex")?;
            self.alloc(
                NodeKind::FloatBits,
                bits.downcast::<PyString>()?.to_str()?.as_bytes(),
            )?
        } else if value.is_exact_instance_of::<PyComplex>() {
            let real = value.getattr("real")?.call_method0("hex")?;
            let imag = value.getattr("imag")?.call_method0("hex")?;
            let bits = format!(
                "{}|{}",
                real.downcast::<PyString>()?.to_str()?,
                imag.downcast::<PyString>()?.to_str()?
            );
            self.alloc(NodeKind::ComplexBits, bits.as_bytes())?
        } else if let Ok(raw) = value.downcast_exact::<PyBytes>() {
            self.alloc(
                NodeKind::Bytes,
                domain_bytes("dew.bytes.v1", raw.as_bytes()).as_bytes(),
            )?
        } else {
            return Ok(None);
        };
        Ok(Some(node))
    }

    /// A sequence, a set or a mapping, by its type and its members; `exact`, one of Python's own
    /// types alone, else of any subclass of them, or a `functools.partial` by its type, function and
    /// arguments.
    fn container(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
        exact: bool,
    ) -> PyResult<Option<NodeId>> {
        let sequence = if exact {
            value.is_exact_instance_of::<PyTuple>() || value.is_exact_instance_of::<PyList>()
        } else {
            value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>()
        };
        if sequence {
            let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Sequence, b"")?;
            if inserted {
                let mut children = vec![self.child(value.get_type().into_any(), at, entry)];
                for (pos, each) in value.try_iter()?.enumerate() {
                    children.push(Child {
                        item: Item::Value(each?),
                        at: At::below(at, Step::Index(pos)),
                        entry: entry.clone(),
                    });
                }
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        let set = if exact {
            value.is_exact_instance_of::<PySet>() || value.is_exact_instance_of::<PyFrozenSet>()
        } else {
            value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>()
        };
        if set {
            let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Set, b"")?;
            if inserted {
                let mut members = Vec::new();
                for each in value.try_iter()? {
                    members.push(self.child(each?, at, entry));
                }
                let children = self.typed(value, at, entry, NodeKind::UnorderedSet, members);
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        let mapping = if exact {
            value.is_exact_instance_of::<PyDict>()
        } else {
            value.is_instance(&self.mapping)?
        };
        if mapping {
            let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Map, b"")?;
            if inserted {
                let mut entries = Vec::new();
                for pair in value.call_method0("items")?.try_iter()? {
                    let (key, held) = unpacked(&pair?)?;
                    let written = key.repr()?.to_str()?.to_owned();
                    let held = Child {
                        item: Item::Value(held),
                        at: At::below(at, Step::Key(written)),
                        entry: entry.clone(),
                    };
                    let pair = vec![self.child(key, at, entry), held];
                    entries.push(Child {
                        item: Item::Synthetic(NodeKind::MapEntry, Vec::new(), pair),
                        at: at.clone(),
                        entry: entry.clone(),
                    });
                }
                let children = self.typed(value, at, entry, NodeKind::UnorderedMap, entries);
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        if !exact && value.is_instance(&self.partial)? {
            let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Partial, b"")?;
            if inserted {
                let children = vec![
                    self.child(value.get_type().into_any(), at, entry),
                    self.child(value.getattr("func")?, at, entry),
                    self.child(value.getattr("args")?, at, entry),
                    self.child(value.getattr("keywords")?, at, entry),
                ];
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        Ok(None)
    }

    /// A set's or a mapping's children: its type, then its members, under one node of `unordered`'s
    /// kind where the walk states them whatever their order.
    fn typed(
        &self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        unordered: NodeKind,
        members: Vec<Child<'py>>,
    ) -> Vec<Child<'py>> {
        let kind = self.child(value.get_type().into_any(), at, entry);
        if self.flags.unordered {
            let members = Child {
                item: Item::Synthetic(unordered, Vec::new(), members),
                at: at.clone(),
                entry: entry.clone(),
            };
            vec![kind, members]
        } else {
            std::iter::once(kind).chain(members).collect()
        }
    }

    /// An instance of a class `record_fields` (or `dataclasses.fields` in `Param` mode) names fields
    /// of, by its type and each field, unless the instance was given the name or the function of
    /// another (`functools.update_wrapper`), which `ask` reads.
    fn record(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<Option<NodeId>> {
        if value.is_instance_of::<PyType>() {
            return Ok(None);
        }
        let kind = value.get_type();
        let key = kind.as_ptr() as usize;
        let is_param_mode = matches!(self.mode, KeyMode::Param { .. });
        if !self.records.contains_key(&key) {
            let spec = match &self.mode {
                KeyMode::Ask { record_fields, .. } => {
                    let named = record_fields.call1((&kind,))?;
                    if named.is_none() {
                        RecordSpec::NotRecord
                    } else {
                        let mut names = Vec::new();
                        for name in named.try_iter()? {
                            names.push(name?.downcast_into::<PyString>()?);
                        }
                        RecordSpec::Fields {
                            names: Rc::from(names),
                            field_names: Rc::new(HashSet::new()),
                            has_dict_in_mro: false,
                        }
                    }
                }
                KeyMode::Param {
                    dc_is_dataclass,
                    dc_fields,
                    object_eq,
                    ..
                } => {
                    if dc_is_dataclass.call1((&kind,))?.is_truthy()? {
                        let kind_eq = kind.getattr("__eq__")?;
                        let dc_eq = kind.getattr("__dataclass_params__")?.getattr("eq")?.is_truthy()?;
                        if kind_eq.is(object_eq) || !dc_eq {
                            RecordSpec::IdentityOnly
                        } else {
                            let mut names = Vec::new();
                            let mut field_names = HashSet::new();
                            for field in dc_fields.call1((&kind,))?.try_iter()? {
                                let name = field?.getattr("name")?.downcast_into::<PyString>()?;
                                field_names.insert(name.to_str()?.to_owned());
                                names.push(name);
                            }
                            let mut has_dict_in_mro = false;
                            let mut extra_slot = false;
                            for cls in kind.getattr("__mro__")?.try_iter()? {
                                let cls = cls?;
                                let cls_dict = cls.getattr("__dict__")?;
                                if cls_dict.contains("__dict__")? {
                                    has_dict_in_mro = true;
                                }
                                if cls_dict.contains("__slots__")? {
                                    let slots = cls_dict.get_item("__slots__")?;
                                    if let Ok(single) = slots.downcast::<PyString>() {
                                        let s = single.to_str()?;
                                        if s != "__dict__" && s != "__weakref__" && !field_names.contains(s) {
                                            extra_slot = true;
                                            break;
                                        }
                                    } else {
                                        for slot in slots.try_iter()? {
                                            let slot = slot?;
                                            let s = slot.downcast::<PyString>()?.to_str()?;
                                            if s != "__dict__" && s != "__weakref__" && !field_names.contains(s) {
                                                extra_slot = true;
                                                break;
                                            }
                                        }
                                        if extra_slot {
                                            break;
                                        }
                                    }
                                }
                            }
                            if extra_slot {
                                RecordSpec::IdentityOnly
                            } else {
                                RecordSpec::Fields {
                                    names: Rc::from(names),
                                    field_names: Rc::new(field_names),
                                    has_dict_in_mro,
                                }
                            }
                        }
                    } else {
                        RecordSpec::NotRecord
                    }
                }
            };
            self.pinned.push(kind.clone().into_any());
            self.records.insert(key, spec);
        }
        let (names, field_names, has_dict_in_mro) = match self.records[&key].clone() {
            RecordSpec::NotRecord => return Ok(None),
            RecordSpec::IdentityOnly => {
                return self.refuse_or_opaque(value, String::new()).map(Some);
            }
            RecordSpec::Fields {
                names,
                field_names,
                has_dict_in_mro,
            } => (names, field_names, has_dict_in_mro),
        };
        if is_param_mode && has_dict_in_mro {
            let inst_dict = value.getattr("__dict__")?;
            for k in inst_dict.try_iter()? {
                let k = k?;
                let ks = k.downcast::<PyString>()?.to_str()?;
                if !field_names.contains(ks) {
                    return self.refuse_or_opaque(value, String::new()).map(Some);
                }
            }
        }
        if !is_param_mode && names_another(value)? {
            return Ok(None);
        }
        let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Record, b"")?;
        if inserted {
            let mut children = vec![self.child(kind.into_any(), at, entry)];
            for name in names.iter() {
                let field_child = match value.getattr(name) {
                    Ok(held) => Child {
                        item: Item::Value(held),
                        at: At::below(at, Step::Field(name.clone())),
                        entry: entry.clone(),
                    },
                    Err(err) if err.is_instance_of::<PyAttributeError>(self.py) => {
                        if is_param_mode {
                            Child {
                                item: Item::Synthetic(NodeKind::Missing, Vec::new(), Vec::new()),
                                at: At::below(at, Step::Field(name.clone())),
                                entry: entry.clone(),
                            }
                        } else {
                            Child {
                                item: Item::Value(self.py.None().into_bound(self.py)),
                                at: At::below(at, Step::Field(name.clone())),
                                entry: entry.clone(),
                            }
                        }
                    }
                    Err(err) => return Err(err),
                };
                children.push(Child {
                    item: Item::Synthetic(
                        NodeKind::NamedField,
                        name.to_str()?.as_bytes().to_vec(),
                        vec![field_child],
                    ),
                    at: at.clone(),
                    entry: entry.clone(),
                });
            }
            self.push(node, children, use_known);
        }
        Ok(Some(node))
    }

    fn fingerprint_host_array(&self, value: &Bound<'py, PyAny>) -> PyResult<(String, String)> {
        let Some(numpy) = &self.numpy else {
            return Err(val_err("numpy is not imported"));
        };
        let raw = numpy.asarray.call1((value,))?;
        let dtype = raw.getattr("dtype")?;
        if dtype.getattr("hasobject")?.is_truthy()? {
            return Err(PyValueError::new_err(format!(
                "an array of {} holds pointers, whose bytes fingerprint nothing",
                dtype.str()?
            )));
        }
        let shape: Vec<i64> = raw.getattr("shape")?.extract()?;
        let bytes = numpy.contiguous.call1((&raw,))?.call_method0("tobytes")?;
        let name = dtype.str()?;
        let dtype_str = name.to_str()?.to_owned();
        let digest = array_fingerprint(
            &dtype_str,
            &shape,
            bytes.downcast::<PyBytes>()?.as_bytes(),
        );
        Ok((dtype_str, digest))
    }

    /// A NumPy array or scalar by its dtype, shape and bytes, refused where its bytes are pointers;
    /// a dtype by its name. `exact`, only plain `numpy.ndarray` (not subclasses like
    /// `numpy.ma.MaskedArray`, which delegate to `ask` like container subclasses); else any
    /// `numpy.ndarray` subclass when `ask` answered `None`.
    fn array(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        exact: bool,
    ) -> PyResult<Option<NodeId>> {
        let Some(numpy) = &self.numpy else {
            return Ok(None);
        };
        let scalar = exact && value.is_instance(&numpy.generic)?;
        let is_ndarray = if exact {
            value.get_type().is(&numpy.ndarray)
        } else {
            value.is_instance(&numpy.ndarray)?
        };
        if scalar || is_ndarray {
            let raw = numpy.asarray.call1((value,))?;
            let dtype = raw.getattr("dtype")?;
            if dtype.getattr("hasobject")?.is_truthy()? {
                let msg = format!(
                    "{}: an array of {} holds pointers, whose bytes fingerprint nothing",
                    at.text()?,
                    dtype.str()?
                );
                return self.refuse_or_opaque(value, msg).map(Some);
            }
            let shape: Vec<i64> = raw.getattr("shape")?.extract()?;
            let bytes = numpy.contiguous.call1((&raw,))?.call_method0("tobytes")?;
            let name = dtype.str()?;
            let digest = array_fingerprint(
                name.to_str()?,
                &shape,
                bytes.downcast::<PyBytes>()?.as_bytes(),
            );
            let kind = if scalar {
                NodeKind::ScalarArray
            } else {
                NodeKind::NdArray
            };
            return self.alloc(kind, digest.as_bytes()).map(Some);
        }
        if exact && value.is_instance(&numpy.dtype)? {
            let name = value.str()?;
            return self
                .alloc(NodeKind::DType, name.to_str()?.as_bytes())
                .map(Some);
        }
        Ok(None)
    }

    /// Returns the portable built-in name iff `impl_obj` is identical (`is`) to one of JAX's
    /// built-in default PRNG singletons derived from `jax.config.meta['jax_default_prng_impl']`
    /// (never trusting mutable `prngs` registry membership and never invoking arbitrary `__eq__`
    /// on custom `PRNGImpl` `NamedTuple` callables).
    fn builtin_prng_name(&self, impl_obj: &Bound<'py, PyAny>) -> Option<&str> {
        let jax = self.jax.as_ref().expect("jax loaded");
        for (name, builtin) in &jax.builtin_prng_impls {
            if impl_obj.is(builtin) {
                return Some(name.as_str());
            }
        }
        None
    }

    /// Fingerprints a `jax.Array` or host array/literal, handling typed PRNG keys via
    /// `jax.random.key_data` (`_keys.held_bits`) and returning the `KeyTy` dtype to attach as a
    /// child of the array node so built-in and custom PRNG impls route through one rule.
    fn jax_array_leaf(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
    ) -> PyResult<(NodeId, Option<Bound<'py, PyAny>>)> {
        let jax = self.jax.as_ref().expect("jax loaded");
        if value.is_instance(&jax.tracer_cls)? {
            let msg = format!("{}: a JAX tracer cannot be stated", at.text()?);
            return Ok((self.refuse_or_opaque(value, msg)?, None));
        }
        if value.is_instance(&jax.array_cls)? {
            if !value.getattr("is_fully_addressable")?.is_truthy()? {
                let msg = format!(
                    "{}: a non-addressable jax.Array cannot be read cross-process",
                    at.text()?
                );
                return Ok((self.refuse_or_opaque(value, msg)?, None));
            }
            let orig_dtype = value.getattr("dtype")?;
            let is_prng = jax
                .issubdtype
                .call1((&orig_dtype, &jax.prng_key_dtype))?
                .is_truthy()?;
            let (tag, arr_val, prng_dtype) = if is_prng {
                let dt_path = type_path(&orig_dtype.get_type())?;
                let dt_str: String = orig_dtype.str()?.extract()?;
                (
                    format!("{dt_path}\0{dt_str}"),
                    jax.key_data.call1((value,))?,
                    Some(orig_dtype),
                )
            } else {
                (orig_dtype.str()?.extract::<String>()?, value.clone(), None)
            };
            let (raw_dt, digest) = self.fingerprint_host_array(&arr_val)?;
            let payload = format!("{tag}\0{raw_dt}\0{digest}");
            let leaf = self.alloc(NodeKind::JaxArray, payload.as_bytes())?;
            return Ok((leaf, prng_dtype));
        }
        // Host value inside a Jaxpr literal or ClosedJaxpr const.
        if let Some(numpy) = &self.numpy {
            let raw = numpy.asarray.call1((value,))?;
            let dtype = raw.getattr("dtype")?;
            if dtype.getattr("hasobject")?.is_truthy()? {
                let msg = format!(
                    "{}: an array of {} holds pointers, whose bytes fingerprint nothing",
                    at.text()?,
                    dtype.str()?
                );
                return Ok((self.refuse_or_opaque(value, msg)?, None));
            }
        }
        let (raw_dt, digest) = self.fingerprint_host_array(value)?;
        let payload = format!("{raw_dt}\0{digest}");
        Ok((self.alloc(NodeKind::JaxprLiteral, payload.as_bytes())?, None))
    }

    /// Saved-form `NodeKind::Native` encoding for `str`/`int`/`float`/`complex` subclasses and
    /// `enum.Enum` members in `KeyMode::Ask`, matching `_stated._plain_check(_keys.parameter_key)`
    /// precedence (`str`, `int`, `float`, `complex`, then `enum`). Runs after `scalar`, `array`,
    /// and `record`, and defers values whose instance or MRO statically defines `__wrapped__` or
    /// `__qualname__` to `ask`.
    fn saved_scalar_or_enum(&mut self, value: &Bound<'py, PyAny>) -> PyResult<Option<NodeId>> {
        enum SavedKind {
            Str,
            Int,
            Float,
            Complex,
            Enum,
        }
        let kind = if value.is_instance_of::<PyString>() {
            SavedKind::Str
        } else if value.is_instance_of::<PyInt>() {
            SavedKind::Int
        } else if value.is_instance_of::<PyFloat>() {
            SavedKind::Float
        } else if value.is_instance_of::<PyComplex>() {
            SavedKind::Complex
        } else if let Some(enum_cls) = &self.enum_cls
            && value.is_instance(enum_cls)?
        {
            SavedKind::Enum
        } else {
            return Ok(None);
        };
        if names_another(value)? {
            return Ok(None);
        }
        let payload = match kind {
            SavedKind::Str => {
                let kname: String = value.get_type().getattr("__name__")?.extract()?;
                let vlen = value.len()?;
                let sval: String = value.call_method1("__format__", ("",))?.extract()?;
                format!("T2:\0S{}:{kname}\0S{vlen}:{sval}", kname.chars().count())
            }
            SavedKind::Int => {
                let ival: String = self
                    .py
                    .get_type::<PyInt>()
                    .call1((value,))?
                    .str()?
                    .extract()?;
                format!("T2:\0S3:int\0I{ival}")
            }
            SavedKind::Float => {
                let hex: String = self
                    .py
                    .get_type::<PyFloat>()
                    .call1((value,))?
                    .call_method0("hex")?
                    .extract()?;
                format!("T2:\0S5:float\0S{}:{hex}", hex.chars().count())
            }
            SavedKind::Complex => {
                let re: String = value.getattr("real")?.call_method0("hex")?.extract()?;
                let im: String = value.getattr("imag")?.call_method0("hex")?.extract()?;
                format!(
                    "T3:\0S7:complex\0S{}:{re}\0S{}:{im}",
                    re.chars().count(),
                    im.chars().count()
                )
            }
            SavedKind::Enum => {
                let kind = value.get_type();
                let module: String = kind.getattr("__module__")?.extract()?;
                let qual: String = kind.getattr("__qualname__")?.extract()?;
                let dotted = format!("{module}.{qual}");
                let n = dotted.chars().count();
                let name_obj = value.getattr("name")?;
                if name_obj.is_none() {
                    format!("T3:\0S4:enum\0S{n}:{dotted}\0N")
                } else {
                    let name: String = name_obj.extract()?;
                    let m = name.chars().count();
                    format!("T3:\0S4:enum\0S{n}:{dotted}\0S{m}:{name}")
                }
            }
        };
        self.alloc(NodeKind::Native, payload.as_bytes()).map(Some)
    }

    /// Native Rust walker for `enum.Enum`, JAX programs (`Jaxpr`/`ClosedJaxpr`), and JAX library
    /// values (`ShapedArray`, `Layout`, `Mesh`, `AbstractMesh`, `NamedSharding`, `PartitionSpec`,
    /// `Device`, `SingleDeviceSharding`, `jax.Array`, `Primitive`, `HiPrim`).
    fn jax_or_enum_value(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<Option<NodeId>> {
        if !matches!(self.mode, KeyMode::Ask { .. })
            && let Some(enum_cls) = &self.enum_cls
            && value.is_instance(enum_cls)?
        {
            let path = type_path(&value.get_type())?;
            let name_obj = value.getattr("name")?;
            if name_obj.is_none() {
                let (node, inserted) = self.intern(
                    value,
                    entry,
                    use_known,
                    NodeKind::EnumValue,
                    path.as_bytes(),
                )?;
                if inserted {
                    let val_child = Child {
                        item: Item::Value(value.getattr("value")?),
                        at: At::below(at, Step::Field(PyString::new(self.py, "value"))),
                        entry: entry.clone(),
                    };
                    self.push(node, vec![val_child], use_known);
                }
                return Ok(Some(node));
            }
            let name: String = name_obj.extract()?;
            let payload = format!("{path}\0{name}");
            return self.alloc(NodeKind::EnumValue, payload.as_bytes()).map(Some);
        }
        let Some(jax) = &self.jax else {
            return Ok(None);
        };
        if !matches!(self.mode, KeyMode::Ask { .. }) {
            if value.is_instance(&jax.prng_impl_cls)? {
                if let Some(name) = self.builtin_prng_name(value) {
                    let payload = format!("jax.prng\0{name}");
                    return self.alloc(NodeKind::Named, payload.as_bytes()).map(Some);
                }
                return Ok(None);
            }
            if value.is_instance(&jax.key_ty_cls)? {
                let path = type_path(&value.get_type())?;
                let (node, inserted) =
                    self.intern(value, entry, use_known, NodeKind::DType, path.as_bytes())?;
                if inserted {
                    let impl_child = Child {
                        item: Item::Value(value.getattr("_impl")?),
                        at: At::below(at, Step::Field(PyString::new(self.py, "_impl"))),
                        entry: entry.clone(),
                    };
                    self.push(node, vec![impl_child], use_known);
                }
                return Ok(Some(node));
            }
        }
        if value.is_instance(&jax.tracer_cls)? {
            let msg = format!("{}: a JAX tracer cannot be stated", at.text()?);
            return self.refuse_or_opaque(value, msg).map(Some);
        }
        if value.is_instance(&jax.array_cls)? {
            if matches!(self.mode, KeyMode::Ask { .. }) {
                if !self.flags.own {
                    let msg = format!(
                        "{}: an array on a device, which naming it would read whole",
                        at.text()?
                    );
                    return self.refuse_or_opaque(value, msg).map(Some);
                }
                if !value.getattr("is_fully_addressable")?.is_truthy()? {
                    let msg = format!(
                        "{}: an array of JAX's this process holds only part of",
                        at.text()?
                    );
                    return self.refuse_or_opaque(value, msg).map(Some);
                }
                let weak = jax
                    .typeof_fn
                    .call1((value,))?
                    .getattr("weak_type")?
                    .is_truthy()?;
                let orig_dtype = value.getattr("dtype")?;
                let is_prng = jax
                    .issubdtype
                    .call1((&orig_dtype, &jax.prng_key_dtype))?
                    .is_truthy()?;
                let numpy = self
                    .numpy
                    .as_ref()
                    .ok_or_else(|| val_err("numpy is not imported"))?;
                let (dtype_child, bits_val) = if is_prng {
                    let bits = numpy.asarray.call1((jax.key_data.call1((value,))?,))?;
                    (orig_dtype, bits)
                } else {
                    let bits = numpy.asarray.call1((value,))?;
                    let dt_str = bits.getattr("dtype")?.str()?.into_any();
                    (dt_str, bits)
                };
                let payload = [u8::from(weak)];
                let node = self.alloc(NodeKind::JaxArray, &payload)?;
                let mut children = vec![
                    Child {
                        item: Item::Value(dtype_child),
                        at: At::below(at, Step::Field(PyString::new(self.py, "dtype"))),
                        entry: entry.clone(),
                    },
                    Child {
                        item: Item::Value(bits_val),
                        at: at.clone(),
                        entry: entry.clone(),
                    },
                ];
                if self.flags.placed {
                    children.push(Child {
                        item: Item::Value(value.getattr("sharding")?),
                        at: At::below(at, Step::Field(PyString::new(self.py, "sharding"))),
                        entry: entry.clone(),
                    });
                }
                self.push(node, children, use_known);
                return Ok(Some(node));
            }
            let (bits_leaf, prng_impl) = self.jax_array_leaf(value, at)?;
            if let Some(impl_val) = prng_impl {
                let node = self.alloc(NodeKind::JaxArray, b"prng")?;
                let children = vec![
                    Child {
                        item: Item::Ready(bits_leaf),
                        at: at.clone(),
                        entry: entry.clone(),
                    },
                    Child {
                        item: Item::Value(impl_val),
                        at: At::below(at, Step::Field(PyString::new(self.py, "dtype"))),
                        entry: entry.clone(),
                    },
                ];
                self.push(node, children, use_known);
                return Ok(Some(node));
            }
            return Ok(Some(bits_leaf));
        }
        let mut is_typed_lit = false;
        for lit_cls in &jax.typed_literal_types {
            if value.is_instance(lit_cls)? {
                is_typed_lit = true;
                break;
            }
        }
        if is_typed_lit {
            return self.jax_array_leaf(value, at).map(|(leaf, _)| Some(leaf));
        }
        if value.is(&jax.layout_auto) {
            return self.alloc(NodeKind::LayoutAuto, b"").map(Some);
        }
        if value.is(&jax.unspecified) {
            return self.alloc(NodeKind::Unspecified, b"").map(Some);
        }
        if value.is_instance(&jax.layout_cls)? {
            let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Layout, b"")?;
            if inserted {
                let children = vec![
                    self.child(value.getattr("major_to_minor")?, at, entry),
                    self.child(value.getattr("tiling")?, at, entry),
                    self.child(value.getattr("sub_byte_element_size_in_bits")?, at, entry),
                ];
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        if value.is_instance(&jax.partition_spec_cls)? {
            let (node, inserted) =
                self.intern(value, entry, use_known, NodeKind::PartitionSpec, b"")?;
            if inserted {
                let children = vec![
                    self.child(value.getattr("partitions")?, at, entry),
                    self.child(value.getattr("unreduced")?, at, entry),
                    self.child(value.getattr("reduced")?, at, entry),
                    self.child(value.getattr("unreduced_kind")?, at, entry),
                ];
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        if value.is_instance(&jax.mesh_cls)? {
            let payload: &[u8] = if self.flags.here { b"here" } else { b"" };
            let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Mesh, payload)?;
            if inserted {
                let mut children = Vec::new();
                if self.flags.here {
                    children.push(self.child(value.getattr("axis_names")?, at, entry));
                    children.push(self.child(value.getattr("axis_types")?, at, entry));
                    let devices = value.getattr("devices")?;
                    children.push(self.child(devices.getattr("shape")?, at, entry));
                    for dev in devices.getattr("flat")?.try_iter()? {
                        children.push(self.child(dev?, at, entry));
                    }
                } else {
                    let empty = value.getattr("empty")?.is_truthy()?;
                    let devs = if empty || !self.flags.sized {
                        PyTuple::empty(self.py).into_any()
                    } else {
                        value.getattr("device_ids")?
                    };
                    children.push(self.child(devs, at, entry));
                    children.push(self.child(value.getattr("axis_names")?, at, entry));
                    children.push(self.child(value.getattr("axis_types")?, at, entry));
                }
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        if value.is_instance(&jax.abstract_mesh_cls)? {
            let (node, inserted) =
                self.intern(value, entry, use_known, NodeKind::AbstractMesh, b"")?;
            if inserted {
                let sizes = if self.flags.sized {
                    value.getattr("axis_sizes")?
                } else {
                    self.py.None().into_bound(self.py)
                };
                let abs_dev = if self.flags.sized {
                    value.getattr("abstract_device")?
                } else {
                    self.py.None().into_bound(self.py)
                };
                let children = vec![
                    self.child(sizes, at, entry),
                    self.child(value.getattr("axis_names")?, at, entry),
                    self.child(value.getattr("axis_types")?, at, entry),
                    self.child(abs_dev, at, entry),
                ];
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        if value.is_instance(&jax.named_sharding_cls)? {
            let payload: &[u8] = if self.flags.here { b"here" } else { b"" };
            let (node, inserted) =
                self.intern(value, entry, use_known, NodeKind::NamedSharding, payload)?;
            if inserted {
                let reduced = value.call_method0("__reduce__")?;
                let args = reduced.get_item(1)?;
                let mut children = Vec::new();
                for part in args.try_iter()? {
                    children.push(self.child(part?, at, entry));
                }
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        if value.is_instance(&jax.device_cls)? {
            let platform: String = value.getattr("platform")?.extract()?;
            let device_kind: String = value.getattr("device_kind")?.extract()?;
            let name = if self.flags.here {
                let local_devs = value.getattr("client")?.call_method0("local_devices")?;
                let mut place_name: Option<String> = None;
                for (idx, dev) in local_devs.try_iter()?.enumerate() {
                    if dev?.eq(value)? {
                        place_name = Some(format!("here {idx}"));
                        break;
                    }
                }
                match place_name {
                    Some(p) => p,
                    None => value.getattr("id")?.str()?.extract::<String>()?,
                }
            } else {
                value.getattr("id")?.str()?.extract::<String>()?
            };
            let payload = format!("{platform}\0{name}\0{device_kind}");
            return self.alloc(NodeKind::Device, payload.as_bytes()).map(Some);
        }
        if value.is_instance(&jax.sharding_cls)?
            && jax.is_single_device_sharding.call1((value,))?.is_truthy()?
        {
            let mem_kind: String = value.getattr("memory_kind")?.str()?.extract()?;
            let (node, inserted) = self.intern(
                value,
                entry,
                use_known,
                NodeKind::DeviceSharding,
                mem_kind.as_bytes(),
            )?;
            if inserted {
                let mut devs = value.getattr("device_set")?.try_iter()?;
                let dev = devs
                    .next()
                    .transpose()?
                    .ok_or_else(|| val_err("SingleDeviceSharding has empty device_set"))?;
                self.push(node, vec![self.child(dev, at, entry)], use_known);
            }
            return Ok(Some(node));
        }
        if value.is_instance(&jax.shaped_array_cls)? {
            let dtype = value.getattr("dtype")?;
            let dtype_name: String = dtype.getattr("name")?.extract()?;
            let is_prng = jax
                .issubdtype
                .call1((&dtype, &jax.prng_key_dtype))?
                .is_truthy()?;
            let (node, inserted) = self.intern(
                value,
                entry,
                use_known,
                NodeKind::ShapedArray,
                dtype_name.as_bytes(),
            )?;
            if inserted {
                let mut children = vec![
                    self.child(value.getattr("shape")?, at, entry),
                    self.child(value.getattr("weak_type")?, at, entry),
                    self.child(value.getattr("memory_space")?, at, entry),
                    self.child(value.getattr("layout")?, at, entry),
                ];
                if is_prng {
                    children.push(Child {
                        item: Item::Value(dtype),
                        at: At::below(at, Step::Field(PyString::new(self.py, "dtype"))),
                        entry: entry.clone(),
                    });
                }
                if self.flags.placed {
                    let sharding = value.getattr("sharding")?;
                    let mesh = sharding.getattr("mesh")?;
                    let axis_sizes = if self.flags.sized {
                        mesh.getattr("axis_sizes")?
                    } else {
                        self.py.None().into_bound(self.py)
                    };
                    let placement = vec![
                        self.child(sharding.getattr("spec")?, at, entry),
                        self.child(axis_sizes, at, entry),
                        self.child(mesh.getattr("axis_names")?, at, entry),
                        self.child(mesh.getattr("axis_types")?, at, entry),
                        self.child(sharding.getattr("memory_kind")?, at, entry),
                    ];
                    children.push(self.synthetic_child(
                        NodeKind::NamedSharding,
                        b"aval".to_vec(),
                        placement,
                        at,
                        entry,
                    ));
                    let axes = value.getattr("manual_axis_type")?;
                    let manual = vec![
                        self.child(axes.getattr("varying")?, at, entry),
                        self.child(axes.getattr("unreduced")?, at, entry),
                        self.child(axes.getattr("reduced")?, at, entry),
                        self.child(axes.getattr("unreduced_kind")?, at, entry),
                    ];
                    children.push(self.synthetic_child(
                        NodeKind::PartitionSpec,
                        b"manual".to_vec(),
                        manual,
                        at,
                        entry,
                    ));
                } else {
                    children.push(self.child(self.py.None().into_bound(self.py), at, entry));
                    children.push(self.child(self.py.None().into_bound(self.py), at, entry));
                }
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        let is_closed = value.is_instance(&jax.closed_jaxpr_cls)?
            && !value.getattr("jaxpr")?.is(value);
        let is_open = !is_closed && value.is_instance(&jax.jaxpr_cls)?;
        if is_closed || is_open {
            if let KeyMode::Ask { refused, .. } = &self.mode {
                let refused = refused.clone();
                let key = value.as_ptr() as usize;
                let context = self.context(entry, use_known)?;
                if let KeyMode::Ask { leaves, .. } = &self.mode
                    && let Some((kind, payload)) = leaves.get(&(key, context))
                {
                    return self.arena.alloc_node(*kind, payload).map_err(val_err).map(Some);
                }
                let mut sub = self.subwalk_plain_program()?;
                let root = sub.run(value.clone(), at.string(self.py)?, entry.clone())?;
                if !sub.is_portable() {
                    return Err(PyErr::from_type(
                        refused,
                        format!("{}: a program with a local dependency", at.text()?),
                    ));
                }
                let payload = ConfigKey::derive("rime.jaxpr.v1", &sub.arena, root)
                    .map_err(val_err)?
                    .to_hex()
                    .into_bytes();
                let node = self.alloc(NodeKind::Jaxpr, &payload)?;
                if let KeyMode::Ask { leaves, .. } = &mut self.mode {
                    leaves.insert((key, context), (NodeKind::Jaxpr, payload));
                }
                self.pinned.push(value.clone());
                return Ok(Some(node));
            }
            if is_closed {
                return self
                    .walk_closed_jaxpr(value, at, entry, use_known)
                    .map(Some);
            }
            return self.walk_open_jaxpr(value, at, entry, use_known).map(Some);
        }
        if value.is_instance(&jax.primitive_cls)? {
            let path = type_path(&value.get_type())?;
            let name: String = value.getattr("name")?.extract()?;
            let payload = format!("{path}\0{name}");
            return self.alloc(NodeKind::Primitive, payload.as_bytes()).map(Some);
        }
        if value.is_instance(&jax.hi_prim_cls)? {
            let path = type_path(&value.get_type())?;
            let (node, inserted) = self.intern(
                value,
                entry,
                use_known,
                NodeKind::HiPrimitive,
                path.as_bytes(),
            )?;
            if inserted {
                let fn_type = self.jax.as_ref().expect("jax loaded").function_type.clone();
                let is_stated_fns = match &self.stated_functions {
                    Some(sf_cls) => value.is_instance(sf_cls)?,
                    None => false,
                };
                let params_obj = value.getattr("params")?;
                let mut param_children = Vec::new();
                let mut pairs: Vec<(String, Bound<'py, PyAny>)> = Vec::new();
                for pair in params_obj.call_method0("items")?.try_iter()? {
                    let (k, v) = unpacked(&pair?)?;
                    pairs.push((k.extract::<String>()?, v));
                }
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                for (name, val) in pairs {
                    let child = if val.is_instance(&fn_type)? {
                        let stated = if is_stated_fns {
                            let label = format!("a {path}'s {name}");
                            match value.call_method1("stated", (&val, label)) {
                                Ok(s) => Some(s.extract::<String>()?),
                                Err(err)
                                    if self
                                        .unstated
                                        .as_ref()
                                        .is_some_and(|u| err.is_instance(self.py, u)) =>
                                {
                                    None
                                }
                                Err(err) => return Err(err),
                            }
                        } else {
                            None
                        };
                        match stated {
                            Some(s) => self.synthetic_child(
                                NodeKind::Function,
                                s.into_bytes(),
                                Vec::new(),
                                at,
                                entry,
                            ),
                            None => {
                                let msg = format!(
                                    "{}: unstated function in {path}.{name}",
                                    at.text()?
                                );
                                let opaque = self.refuse_or_opaque(&val, msg)?;
                                Child {
                                    item: Item::Ready(opaque),
                                    at: at.clone(),
                                    entry: entry.clone(),
                                }
                            }
                        }
                    } else {
                        self.child(val, at, entry)
                    };
                    param_children.push(self.synthetic_child(
                        NodeKind::NamedField,
                        name.into_bytes(),
                        vec![child],
                        at,
                        entry,
                    ));
                }
                let children = vec![
                    self.child(value.getattr("in_avals")?, at, entry),
                    self.child(value.getattr("out_aval")?, at, entry),
                    self.synthetic_child(
                        NodeKind::Map,
                        b"hi_params".to_vec(),
                        param_children,
                        at,
                        entry,
                    ),
                ];
                self.push(node, children, use_known);
            }
            return Ok(Some(node));
        }
        Ok(None)
    }

    fn walk_closed_jaxpr(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<NodeId> {
        let (node, inserted) =
            self.intern(value, entry, use_known, NodeKind::Jaxpr, b"closed")?;
        if inserted {
            let inner = value.getattr("jaxpr")?;
            let consts = value.getattr("consts")?;
            let mut const_children = Vec::new();
            for (i, c) in consts.try_iter()?.enumerate() {
                const_children.push(Child {
                    item: Item::Value(c?),
                    at: At::below(at, Step::Index(i)),
                    entry: entry.clone(),
                });
            }
            let children = vec![
                self.child(inner, at, entry),
                self.synthetic_child(
                    NodeKind::Sequence,
                    b"consts".to_vec(),
                    const_children,
                    at,
                    entry,
                ),
            ];
            self.push(node, children, use_known);
        }
        Ok(node)
    }

    fn walk_open_jaxpr(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<NodeId> {
        let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Jaxpr, b"open")?;
        if !inserted {
            return Ok(node);
        }
        let jax = self.jax.as_ref().expect("jax loaded");
        let literal_cls = jax.literal_cls.clone();
        let drop_var_cls = jax.drop_var_cls.clone();
        let input_effect_cls = jax.input_effect_cls.clone();
        let eqn_ctx_names_fn = jax.eqn_ctx_names.clone();

        let mut binders: HashMap<usize, u32> = HashMap::new();
        let mut constvar_children = Vec::new();
        for v in value.getattr("constvars")?.try_iter()? {
            let v = v?;
            let ord = binders.len() as u32;
            binders.insert(v.as_ptr() as usize, ord);
            let tag: &[u8] = if v.is_instance(&drop_var_cls)? {
                b"drop"
            } else {
                b"var"
            };
            constvar_children.push(self.synthetic_child(
                NodeKind::JaxprVar,
                tag.to_vec(),
                vec![self.child(v.getattr("aval")?, at, entry)],
                at,
                entry,
            ));
        }

        let mut invar_children = Vec::new();
        for v in value.getattr("invars")?.try_iter()? {
            let v = v?;
            let ord = binders.len() as u32;
            binders.insert(v.as_ptr() as usize, ord);
            let tag: &[u8] = if v.is_instance(&drop_var_cls)? {
                b"drop"
            } else {
                b"var"
            };
            invar_children.push(self.synthetic_child(
                NodeKind::JaxprVar,
                tag.to_vec(),
                vec![self.child(v.getattr("aval")?, at, entry)],
                at,
                entry,
            ));
        }

        let ctx_names: Vec<String> = eqn_ctx_names_fn.call0()?.extract()?;
        let mut eqn_children = Vec::new();
        for eqn in value.getattr("eqns")?.try_iter()? {
            let eqn = eqn?;
            let prim = eqn.getattr("primitive")?;
            let prim_path = type_path(&prim.get_type())?;
            let prim_name: String = prim.getattr("name")?.extract()?;
            let prim_child = self.synthetic_child(
                NodeKind::Primitive,
                format!("{prim_path}\0{prim_name}").into_bytes(),
                Vec::new(),
                at,
                entry,
            );

            // Params sorted by key name.
            let params_obj = eqn.getattr("params")?;
            let mut param_pairs: Vec<(String, Bound<'py, PyAny>)> = Vec::new();
            for pair in params_obj.call_method0("items")?.try_iter()? {
                let (k, v) = unpacked(&pair?)?;
                param_pairs.push((k.extract::<String>()?, v));
            }
            param_pairs.sort_by(|a, b| a.0.cmp(&b.0));
            let param_children: Vec<Child<'py>> = param_pairs
                .into_iter()
                .map(|(k, v)| {
                    self.synthetic_child(
                        NodeKind::NamedField,
                        k.into_bytes(),
                        vec![self.child(v, at, entry)],
                        at,
                        entry,
                    )
                })
                .collect();
            let params_child = self.synthetic_child(
                NodeKind::Map,
                b"eqn_params".to_vec(),
                param_children,
                at,
                entry,
            );

            // Context (`xla_metadata` + named configs, omitting `abstract_mesh_context_manager`
            // when `!self.flags.placed`).
            let ctx = eqn.getattr("ctx")?;
            let mut ctx_children = vec![self.child(ctx.getattr("xla_metadata")?, at, entry)];
            let configs = ctx.getattr("configs")?;
            for (name, cfg_val) in ctx_names.iter().zip(configs.try_iter()?) {
                if !self.flags.placed && name == "abstract_mesh_context_manager" {
                    continue;
                }
                let cfg_val = cfg_val?;
                let val_child = if name == "layout_tracing_mode" {
                    let s: String = cfg_val.str()?.extract()?;
                    self.synthetic_child(NodeKind::Str, s.into_bytes(), Vec::new(), at, entry)
                } else {
                    self.child(cfg_val, at, entry)
                };
                ctx_children.push(self.synthetic_child(
                    NodeKind::NamedField,
                    name.as_bytes().to_vec(),
                    vec![val_child],
                    at,
                    entry,
                ));
            }
            let ctx_child =
                self.synthetic_child(NodeKind::EqnContext, Vec::new(), ctx_children, at, entry);

            // Effects (input-indexed + remaining unordered).
            let effects_child = self.build_effects_child(
                &eqn.getattr("effects")?,
                &input_effect_cls,
                &binders,
                at,
                entry,
            )?;

            // Input atoms.
            let mut in_atoms = Vec::new();
            for atom in eqn.getattr("invars")?.try_iter()? {
                let atom = atom?;
                in_atoms.push(self.build_atom_child(&atom, &literal_cls, &binders, at, entry)?);
            }
            let invars_child = self.synthetic_child(
                NodeKind::Sequence,
                b"invars".to_vec(),
                in_atoms,
                at,
                entry,
            );

            // Output vars (bound after inputs).
            let mut out_vars = Vec::new();
            for v in eqn.getattr("outvars")?.try_iter()? {
                let v = v?;
                let ord = binders.len() as u32;
                binders.insert(v.as_ptr() as usize, ord);
                let tag: &[u8] = if v.is_instance(&drop_var_cls)? {
                    b"drop"
                } else {
                    b"var"
                };
                out_vars.push(self.synthetic_child(
                    NodeKind::JaxprVar,
                    tag.to_vec(),
                    vec![self.child(v.getattr("aval")?, at, entry)],
                    at,
                    entry,
                ));
            }
            let outvars_child = self.synthetic_child(
                NodeKind::Sequence,
                b"outvars".to_vec(),
                out_vars,
                at,
                entry,
            );

            eqn_children.push(self.synthetic_child(
                NodeKind::JaxprEqn,
                Vec::new(),
                vec![
                    prim_child,
                    params_child,
                    ctx_child,
                    effects_child,
                    invars_child,
                    outvars_child,
                ],
                at,
                entry,
            ));
        }

        let mut out_atoms = Vec::new();
        for atom in value.getattr("outvars")?.try_iter()? {
            let atom = atom?;
            out_atoms.push(self.build_atom_child(&atom, &literal_cls, &binders, at, entry)?);
        }
        let body_effects = self.build_effects_child(
            &value.getattr("effects")?,
            &input_effect_cls,
            &binders,
            at,
            entry,
        )?;
        let mut const_children = Vec::new();
        for (i, c) in value.getattr("consts")?.try_iter()?.enumerate() {
            const_children.push(Child {
                item: Item::Value(c?),
                at: At::below(at, Step::Index(i)),
                entry: entry.clone(),
            });
        }

        let mut children = vec![
            self.synthetic_child(
                NodeKind::Sequence,
                b"constvars".to_vec(),
                constvar_children,
                at,
                entry,
            ),
            self.synthetic_child(
                NodeKind::Sequence,
                b"invars".to_vec(),
                invar_children,
                at,
                entry,
            ),
            self.synthetic_child(
                NodeKind::Sequence,
                b"eqns".to_vec(),
                eqn_children,
                at,
                entry,
            ),
            self.synthetic_child(
                NodeKind::Sequence,
                b"outvars".to_vec(),
                out_atoms,
                at,
                entry,
            ),
            body_effects,
        ];
        if !const_children.is_empty() {
            children.push(self.synthetic_child(
                NodeKind::Sequence,
                b"consts".to_vec(),
                const_children,
                at,
                entry,
            ));
        }
        self.push(node, children, use_known);
        Ok(node)
    }

    fn build_atom_child(
        &mut self,
        atom: &Bound<'py, PyAny>,
        literal_cls: &Bound<'py, PyAny>,
        binders: &HashMap<usize, u32>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
    ) -> PyResult<Child<'py>> {
        if atom.is_instance(literal_cls)? {
            let val = atom.getattr("val")?;
            let aval = atom.getattr("aval")?;
            Ok(self.synthetic_child(
                NodeKind::JaxprLiteral,
                Vec::new(),
                vec![self.child(val, at, entry), self.child(aval, at, entry)],
                at,
                entry,
            ))
        } else {
            let ord = *binders
                .get(&(atom.as_ptr() as usize))
                .ok_or_else(|| val_err("unbound Jaxpr Var in equation/outvars"))?;
            Ok(self.synthetic_child(
                NodeKind::JaxprVar,
                ord.to_le_bytes().to_vec(),
                Vec::new(),
                at,
                entry,
            ))
        }
    }

    fn build_effects_child(
        &self,
        effects: &Bound<'py, PyAny>,
        input_effect_cls: &Bound<'py, PyAny>,
        binders: &HashMap<usize, u32>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
    ) -> PyResult<Child<'py>> {
        let mut on_inputs: Vec<Vec<u8>> = Vec::new();
        let mut others: Vec<Child<'py>> = Vec::new();
        for eff in effects.try_iter()? {
            let eff = eff?;
            if eff.is_instance(input_effect_cls)? {
                let inp = eff.getattr("input")?;
                if let Some(&ord) = binders.get(&(inp.as_ptr() as usize)) {
                    let path = type_path(&eff.get_type())?;
                    on_inputs.push(format!("{path}\0{ord}").into_bytes());
                    continue;
                }
            }
            others.push(self.child(eff, at, entry));
        }
        on_inputs.sort();
        let input_children: Vec<Child<'py>> = on_inputs
            .into_iter()
            .map(|p| self.synthetic_child(NodeKind::Effect, p, Vec::new(), at, entry))
            .collect();
        let other_child = self.synthetic_child(NodeKind::UnorderedSet, Vec::new(), others, at, entry);
        Ok(self.synthetic_child(
            NodeKind::Effect,
            b"effects".to_vec(),
            vec![
                self.synthetic_child(
                    NodeKind::Sequence,
                    b"input_effects".to_vec(),
                    input_children,
                    at,
                    entry,
                ),
                other_child,
            ],
            at,
            entry,
        ))
    }

    /// A value the walk states no form of: in `Ask` mode delegates to `ask` (cached per context);
    /// in `Param` mode handles `type`, container/ndarray subclasses, and optional `resolve`.
    fn asked(
        &mut self,
        value: Bound<'py, PyAny>,
        at: Rc<At<'py>>,
        entry: Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<NodeId> {
        let key = value.as_ptr() as usize;
        let context = self.context(&entry, use_known)?;
        if let Some(node) = self.arena.interned(key as u64, context) {
            return Ok(node);
        }
        if matches!(self.mode, KeyMode::Param { .. }) {
            return self.asked_param(value, at, entry, use_known);
        }
        if let KeyMode::Ask { leaves, .. } = &self.mode
            && let Some((kind, payload)) = leaves.get(&(key, context))
        {
            return self.arena.alloc_node(*kind, payload).map_err(val_err);
        }
        let ask = match &self.mode {
            KeyMode::Ask { ask, .. } => ask.clone(),
            KeyMode::Param { .. } => unreachable!(),
        };
        let answer = ask.call1((&value, at.string(self.py)?, &entry))?;
        if answer.is_none() {
            if let Some(node) = self.container(&value, &at, &entry, use_known, false)? {
                return Ok(node);
            }
            if let Some(node) = self.array(&value, &at, false)? {
                return Ok(node);
            }
            return Err(PyTypeError::new_err(format!(
                "{}: ask answered None for a {}, which is no container or array",
                at.text()?,
                value.get_type().fully_qualified_name()?
            )));
        }
        if let Ok(leaf) = answer.downcast_exact::<StatedLeaf>() {
            let leaf = leaf.get();
            if let KeyMode::Ask { leaves, .. } = &mut self.mode {
                leaves.insert((key, context), (leaf.kind, leaf.payload.clone()));
            }
            self.pinned.push(value);
            return self.alloc(leaf.kind, &leaf.payload);
        }
        let Ok(node) = answer.downcast_exact::<StatedNode>() else {
            return Err(PyTypeError::new_err(format!(
                "{}: ask answers a StatedLeaf, a StatedNode or None, not a {}",
                at.text()?,
                answer.get_type().fully_qualified_name()?
            )));
        };
        let node = node.get();
        let (id, inserted) = if node.interned {
            self.intern(&value, &entry, use_known, node.kind, &node.payload)?
        } else {
            (self.alloc(node.kind, &node.payload)?, true)
        };
        if inserted {
            let children = self.children_of(node);
            self.push(id, children, use_known);
        }
        Ok(id)
    }

    fn asked_param(
        &mut self,
        value: Bound<'py, PyAny>,
        at: Rc<At<'py>>,
        entry: Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<NodeId> {
        if let Ok(ty) = value.downcast::<PyType>() {
            let path = type_path(ty)?;
            return self.alloc(NodeKind::Named, path.as_bytes());
        }
        if let Some(node) = self.container(&value, &at, &entry, use_known, false)? {
            return Ok(node);
        }
        if let Some(node) = self.array(&value, &at, false)? {
            return Ok(node);
        }
        let ptr = value.as_ptr() as usize;
        let (resolver, cached, in_progress) = match &self.mode {
            KeyMode::Param {
                resolve,
                resolved,
                resolving,
                ..
            } => (
                resolve.clone(),
                resolved.get(&ptr).cloned(),
                resolving.contains(&ptr),
            ),
            KeyMode::Ask { .. } => unreachable!(),
        };
        if let Some(res_val) = cached {
            let (node, inserted) =
                self.intern(&value, &entry, use_known, NodeKind::CustomRule, b"resolved")?;
            if inserted {
                self.push(node, vec![self.child(res_val, &at, &entry)], use_known);
            }
            return Ok(node);
        }
        if let Some(resolver) = resolver
            && !in_progress
        {
            match resolver.call1((&value,)) {
                Ok(res_val) => {
                    if let KeyMode::Param {
                        resolved,
                        resolving,
                        ..
                    } = &mut self.mode
                    {
                        resolved.insert(ptr, res_val.clone());
                        resolving.insert(ptr);
                    }
                    self.pinned.push(value.clone());
                    let (node, inserted) = self.intern(
                        &value,
                        &entry,
                        use_known,
                        NodeKind::CustomRule,
                        b"resolved",
                    )?;
                    if inserted {
                        self.stack.push(Frame::PopResolving { ptr });
                        self.push(node, vec![self.child(res_val, &at, &entry)], use_known);
                    } else if let KeyMode::Param { resolving, .. } = &mut self.mode {
                        resolving.remove(&ptr);
                    }
                    return Ok(node);
                }
                Err(err) if err.is_instance_of::<PyTypeError>(self.py) => {}
                Err(err) => return Err(err),
            }
        }
        self.refuse_or_opaque(&value, String::new())
    }
}

/// A mapping's entry as Python unpacks one (`for key, value in items()`): any iterable of two.
fn unpacked<'py>(pair: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let mut held = pair.try_iter()?;
    let mut next = || held.next().transpose();
    match (next()?, next()?, next()?) {
        (Some(key), Some(value), None) => Ok((key, value)),
        (Some(_), Some(_), Some(_)) => Err(PyValueError::new_err(
            "too many values to unpack (expected 2)",
        )),
        (Some(_), None, _) => Err(PyValueError::new_err(
            "not enough values to unpack (expected 2, got 1)",
        )),
        (None, _, _) => Err(PyValueError::new_err(
            "not enough values to unpack (expected 2, got 0)",
        )),
    }
}

/// Whether `value` or any class in its MRO statically defines `__wrapped__` or `__qualname__`
/// (`functools.update_wrapper` or class-level wrapper metadata), bypassing custom
/// `__getattr__`/`__getattribute__` and tolerating non-dict `__dict__` attributes.
fn names_another(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let obj_get = value
        .py()
        .import("builtins")?
        .getattr("object")?
        .getattr("__getattribute__")?;
    match obj_get.call1((value, "__dict__")) {
        Ok(held) => {
            if let Ok(dict) = held.downcast::<PyDict>()
                && (dict.contains("__wrapped__")? || dict.contains("__qualname__")?)
            {
                return Ok(true);
            }
        }
        Err(err) if err.is_instance_of::<PyAttributeError>(value.py()) => {}
        Err(err) => return Err(err),
    }
    for cls in value.get_type().getattr("__mro__")?.try_iter()? {
        let cls = cls?;
        let cls_dict = cls.getattr("__dict__")?;
        if cls_dict.contains("__wrapped__")? || cls_dict.contains("__qualname__")? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub fn register_stated(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StatedLeaf>()?;
    m.add_class::<StatedNode>()?;
    m.add_class::<StatedWalk>()?;
    m.add_function(wrap_pyfunction!(canonical_parameter_key, m)?)?;
    m.add_function(wrap_pyfunction!(plain_key, m)?)?;
    Ok(())
}
