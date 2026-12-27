//! `StatedWalk`: a Python value walked into one canonical graph (`rime_canon::graph::CanonArena`) and
//! its digest, in one pass over an explicit stack, no Python frame a node.
//!
//! The walk states Python's own values itself: its exact scalars, its containers (each one node an
//! object, interned by its identity in its caller's context, so what is shared or cyclic in the value
//! is in the graph), NumPy's arrays and dtypes, and an instance of a class whose fields its caller
//! names (`record_fields`). Every other value it asks its caller (`ask`), who answers with a leaf
//! (`StatedLeaf`), a node and the values under it (`StatedNode`), or `None` for a container of a
//! subclass, which the walk then states as the container it is. What a library's or a user's value
//! states stays its caller's; the walk, its interning and its digest are here.

use std::collections::HashMap;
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
/// are stated whatever their order.
#[pyclass(name = "StatedWalk", module = "_rime", frozen)]
pub struct StatedWalk {
    ask: Py<PyAny>,
    record_fields: Py<PyAny>,
    known: Py<PyAny>,
    refused: Py<PyType>,
    unordered: bool,
}

#[pymethods]
impl StatedWalk {
    #[new]
    #[pyo3(signature = (ask, record_fields, known, refused, *, unordered = false))]
    fn new(
        ask: Py<PyAny>,
        record_fields: Py<PyAny>,
        known: Py<PyAny>,
        refused: Py<PyType>,
        unordered: bool,
    ) -> Self {
        Self {
            ask,
            record_fields,
            known,
            refused,
            unordered,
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
        let mut walk = Walk::new(py, self)?;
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
        let mut walk = Walk::new(py, self)?;
        let root = walk.run(value, at, entry)?;
        Ok(ConfigKey::derive(domain, &walk.arena, root)
            .map_err(val_err)?
            .to_hex())
    }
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

/// A value to state, or a node of the walk's own over values to state (a mapping's entry, a field).
enum Item<'py> {
    Value(Bound<'py, PyAny>),
    Synthetic(NodeKind, Vec<u8>, Vec<Child<'py>>),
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
}

/// NumPy's types and functions, where a process has imported it (one that has not holds no array).
struct Numpy<'py> {
    generic: Bound<'py, PyAny>,
    ndarray: Bound<'py, PyAny>,
    dtype: Bound<'py, PyAny>,
    asarray: Bound<'py, PyAny>,
    contiguous: Bound<'py, PyAny>,
}

struct Walk<'py> {
    py: Python<'py>,
    ask: Bound<'py, PyAny>,
    record_fields: Bound<'py, PyAny>,
    refused: Bound<'py, PyType>,
    unordered: bool,
    known: HashMap<usize, Bound<'py, PyAny>>,
    mapping: Bound<'py, PyAny>,
    partial: Bound<'py, PyAny>,
    numpy: Option<Numpy<'py>>,
    arena: CanonArena,
    /// Every object whose identity keys a node, an answer or a context, held so none is freed and its
    /// identity taken by another within the walk.
    pinned: Vec<Bound<'py, PyAny>>,
    contexts: Bound<'py, PyDict>,
    entries: HashMap<(bool, usize), u64>,
    /// Each class met, by its identity, with the fields `record_fields` names of it: asked once a walk
    /// and held no longer, since a class may be registered as a mapping's or given an attribute
    /// between two.
    records: HashMap<usize, Option<Rc<[Bound<'py, PyString>]>>>,
    /// Each object `ask` stated as a leaf in a context, by its identity and the context.
    leaves: HashMap<(usize, u64), (NodeKind, Vec<u8>)>,
    slots: Vec<Vec<NodeId>>,
    stack: Vec<Frame<'py>>,
}

impl<'py> Walk<'py> {
    fn new(py: Python<'py>, spec: &StatedWalk) -> PyResult<Self> {
        let mut known = HashMap::new();
        for pair in spec.known.bind(py).call_method0("items")?.try_iter()? {
            let (key, value) = unpacked(&pair?)?;
            known.insert(key.extract::<usize>()?, value);
        }
        let modules = py.import("sys")?.getattr("modules")?;
        let numpy = match modules.downcast::<PyDict>()?.get_item("numpy")? {
            Some(numpy) => Some(Numpy {
                generic: numpy.getattr("generic")?,
                ndarray: numpy.getattr("ndarray")?,
                dtype: numpy.getattr("dtype")?,
                asarray: numpy.getattr("asarray")?,
                contiguous: numpy.getattr("ascontiguousarray")?,
            }),
            None => None,
        };
        Ok(Self {
            py,
            ask: spec.ask.bind(py).clone(),
            record_fields: spec.record_fields.bind(py).clone(),
            refused: spec.refused.bind(py).clone(),
            unordered: spec.unordered,
            known,
            mapping: py.import("collections.abc")?.getattr("Mapping")?,
            partial: py.import("functools")?.getattr("partial")?,
            numpy,
            arena: CanonArena::new(),
            pinned: Vec::new(),
            contexts: PyDict::new(py),
            entries: HashMap::new(),
            records: HashMap::new(),
            leaves: HashMap::new(),
            slots: Vec::new(),
            stack: Vec::new(),
        })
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
            match frame {
                Frame::Finish { node, slots } => {
                    let held = std::mem::take(&mut self.slots[slots]);
                    self.arena.set_children(node, &held).map_err(val_err)?;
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

    fn refusal(&self, message: String) -> PyErr {
        PyErr::from_type(self.refused.clone(), message)
    }

    fn visit(&mut self, child: Child<'py>, use_known: bool) -> PyResult<NodeId> {
        let Child { item, at, entry } = child;
        let value = match item {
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
        if let Some(node) = self.record(&value, &at, &entry, use_known)? {
            return Ok(node);
        }
        if let Some(node) = self.array(&value, &at, true)? {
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
        if self.unordered {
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

    /// An instance of a class `record_fields` names fields of, by its type and each field, unless the
    /// instance was given the name or the function of another (`functools.update_wrapper`), which
    /// `ask` reads.
    fn record(
        &mut self,
        value: &Bound<'py, PyAny>,
        at: &Rc<At<'py>>,
        entry: &Bound<'py, PyAny>,
        use_known: bool,
    ) -> PyResult<Option<NodeId>> {
        let kind = value.get_type();
        let key = kind.as_ptr() as usize;
        if !self.records.contains_key(&key) {
            let named = self.record_fields.call1((&kind,))?;
            let names = if named.is_none() {
                None
            } else {
                let mut names = Vec::new();
                for name in named.try_iter()? {
                    names.push(name?.downcast_into::<PyString>()?);
                }
                Some(Rc::from(names))
            };
            self.pinned.push(kind.clone().into_any());
            self.records.insert(key, names);
        }
        let Some(names) = self.records[&key].clone() else {
            return Ok(None);
        };
        if names_another(value)? {
            return Ok(None);
        }
        let (node, inserted) = self.intern(value, entry, use_known, NodeKind::Record, b"")?;
        if inserted {
            let mut children = vec![self.child(kind.into_any(), at, entry)];
            for name in names.iter() {
                let held = match value.getattr(name) {
                    Ok(held) => held,
                    Err(err) if err.is_instance_of::<PyAttributeError>(self.py) => {
                        self.py.None().into_bound(self.py)
                    }
                    Err(err) => return Err(err),
                };
                let field = Child {
                    item: Item::Value(held),
                    at: At::below(at, Step::Field(name.clone())),
                    entry: entry.clone(),
                };
                children.push(Child {
                    item: Item::Synthetic(
                        NodeKind::NamedField,
                        name.to_str()?.as_bytes().to_vec(),
                        vec![field],
                    ),
                    at: at.clone(),
                    entry: entry.clone(),
                });
            }
            self.push(node, children, use_known);
        }
        Ok(Some(node))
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
                return Err(self.refusal(format!(
                    "{}: an array of {} holds pointers, whose bytes fingerprint nothing",
                    at.text()?,
                    dtype.str()?
                )));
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

    /// A value the walk states no form of, as `ask` answers, which answers one object in one context
    /// alike within a walk: an object it met before in this context is its node again, and one `ask`
    /// stated as a leaf in it that leaf again, without asking.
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
        if let Some((kind, payload)) = self.leaves.get(&(key, context)) {
            return self.arena.alloc_node(*kind, payload).map_err(val_err);
        }
        let answer = self.ask.call1((&value, at.string(self.py)?, &entry))?;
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
            self.leaves
                .insert((key, context), (leaf.kind, leaf.payload.clone()));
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

/// Whether an instance was itself given the name or the function of another
/// (`functools.update_wrapper`), which its record's fields do not state.
fn names_another(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    match value.getattr("__dict__") {
        Ok(held) => Ok(held.contains("__wrapped__")? || held.contains("__qualname__")?),
        Err(err) if err.is_instance_of::<PyAttributeError>(value.py()) => Ok(false),
        Err(err) => Err(err),
    }
}

pub fn register_stated(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StatedLeaf>()?;
    m.add_class::<StatedNode>()?;
    m.add_class::<StatedWalk>()?;
    Ok(())
}
