"""`rime.StatedWalk`: a Python value walked into one canonical graph, Python's own values by the walk itself
and every other by what its caller's `ask` answers."""

from __future__ import annotations

import collections
import dataclasses
import functools

import numpy as np
import pytest
import rime

K = rime.NODE_KINDS
ROOT = (None, frozenset())


class Refused(ValueError):
    pass


@dataclasses.dataclass
class Point:
    x: int
    y: object = None


class Opaque:
    pass


def named(value, at, entry):
    """States a class by its name, `Opaque` as a leaf, and nothing else."""
    if isinstance(value, type):
        return rime.StatedLeaf(K.NAMED, f"{value.__module__}\0{value.__qualname__}".encode())
    if isinstance(value, Opaque):
        return rime.StatedLeaf(K.NATIVE, b"opaque")
    if isinstance(value, tuple | list | set | frozenset | collections.abc.Mapping | functools.partial):
        return None
    raise Refused(f"{at}: no form")


def records(kind):
    return [field.name for field in dataclasses.fields(kind)] if dataclasses.is_dataclass(kind) else None


def walk(ask=named, known=None, *, unordered=False, fields=records):
    return rime.StatedWalk(ask, fields, known or {}, Refused, unordered=unordered)


def digest(value, **kwargs) -> str:
    return walk(**kwargs).digest(value, "v", ROOT)[0]


def test_a_walk_states_a_value_as_the_graph_its_nodes_feed_a_session():
    """The graph a walk makes of `[1, "a", 2.5, b"x", a strided int16 array]` is the one fed by hand: the
    sequence's type, then each member, a float by its hex, bytes by their digest and an array by its dtype,
    shape and C-order bytes."""
    array = np.arange(6, dtype=np.int16)[::2]
    session = rime.CanonSession()
    root = session.alloc_node(K.SEQUENCE, b"")
    members = [session.alloc_node(K.NAMED, b"builtins\0list"), session.alloc_node(K.INT, b"1"),
               session.alloc_node(K.STR, b"a"), session.alloc_node(K.FLOAT_BITS, (2.5).hex().encode()),
               session.alloc_node(K.BYTES, rime.blake3_domain_bytes("dew.bytes.v1", b"x").encode()),
               session.alloc_node(K.ND_ARRAY, rime.blake3_array_fingerprint(
                   "int16", [3], np.ascontiguousarray(array).tobytes()).encode())]
    session.set_children(root, members)
    assert digest([1, "a", 2.5, b"x", array]) == session.finalize(root)[0]


def test_a_mappings_entries_and_a_records_fields_are_the_graph_fed_by_hand():
    """`{"p": Point(1)}`: the mapping's type, then an entry of its key and value; the record's type, then
    each field by its name over its value."""
    session = rime.CanonSession()

    def node(kind, payload=b"", children=()):
        made = session.alloc_node(kind, payload)
        if children:
            session.set_children(made, list(children))
        return made

    point = node(K.RECORD, b"", [node(K.NAMED, f"{__name__}\0Point".encode()),
                                 node(K.NAMED_FIELD, b"x", [node(K.INT, b"1")]),
                                 node(K.NAMED_FIELD, b"y", [node(K.NULL)])])
    root = node(K.MAP, b"", [node(K.NAMED, b"builtins\0dict"), node(K.MAP_ENTRY, b"", [node(K.STR, b"p"), point])])
    assert digest({"p": Point(1)}) == session.finalize(root)[0]


def test_equal_values_state_alike_and_others_apart():
    values = [None, True, 1, 1.0, 1j, "1", b"1", [1], (1,), {1}, frozenset({1}), {1: 1}, Point(1), Point(1, 2),
              np.float32(1), np.array([1]), np.array([1.0]), np.dtype("int8"), [[1]], {"a": [1, 2]}]
    assert len({digest(value) for value in values}) == len(values)
    assert digest({"a": [1, 2], "b": Point(3)}) == digest({"a": [1, 2], "b": Point(3)})


def test_a_mappings_order_is_stated_unless_unordered():
    first, second = {"a": 1, "b": {2, 3}}, {"b": {3, 2}, "a": 1}
    assert digest(first) != digest(second)
    keys = {walk(unordered=True).config_key("test.v1", value, "v", ROOT) for value in (first, second)}
    assert len(keys) == 1


def test_a_cycle_is_stated_by_its_shape_and_sharing_alone_is_not():
    ring: list = [1]
    ring.append(ring)
    again: list = [1]
    again.append(again)
    assert digest(ring) == digest(again) != digest([1, [1]])
    shared = [1, "x"]
    assert digest([shared, shared]) == digest([[1, "x"], [1, "x"]])


def test_each_object_is_asked_once_a_walk_in_a_context_and_each_class_its_fields_once():
    """An object `ask` states is asked once in each context it is met in, a leaf's and an interned node's
    alike, and `record_fields` once a class."""
    asked, read = [], []
    held, method = Opaque(), Opaque()
    elsewhere = (Opaque, frozenset({"name"}))

    def ask(value, at, entry):
        asked.append(value)
        if value is method:
            return rime.StatedNode(K.METHOD, b"", [(held, at, elsewhere)], interned=True)
        if isinstance(value, Opaque):
            return rime.StatedNode(K.OBJECT, b"", [(1, at, entry)], interned=True)
        return named(value, at, entry)

    def fields(kind):
        read.append(kind)
        return records(kind)

    walk(ask, fields=fields).digest([held, held, Point(held), Point(held), method, method], "v", ROOT)
    assert asked.count(held) == 2 and asked.count(method) == 1 and asked.count(Point) == 1
    assert read.count(Point) == 1 and read.count(Opaque) == 1


def test_a_leaf_asked_in_one_context_is_none_of_another_s():
    """An object `ask` states as a leaf by the context it is met in is stated in each as an equal object
    met in that context alone is."""
    held, fresh, method = Opaque(), Opaque(), Opaque()
    elsewhere = (Opaque, frozenset({"name"}))

    def ask(value, at, entry):
        if value is method:
            return rime.StatedNode(K.METHOD, b"", [(fresh if moved else held, at, elsewhere)], interned=True)
        if isinstance(value, Opaque):
            return rime.StatedLeaf(K.NATIVE, b"root" if entry == ROOT else b"method")
        return named(value, at, entry)

    moved = False
    once = walk(ask).digest([held, method], "v", ROOT)[0]
    moved = True
    assert once == walk(ask).digest([held, method], "v", ROOT)[0]


def test_a_mapping_s_entries_are_any_pairs_its_items_give():
    """A registered mapping whose `items` gives lists of two is stated as one giving tuples, as Python
    unpacks each; a mapping's key is written into the paths below it."""

    class Rows(collections.abc.Mapping):
        def __init__(self, rows):
            self.rows = rows

        def __getitem__(self, key):
            return dict(self.rows)[key]

        def __iter__(self):
            return iter(dict(self.rows))

        def __len__(self):
            return len(self.rows)

        def items(self):
            return self.rows

    assert digest(Rows([["a", 1], ["b", 2]])) == digest(Rows([("a", 1), ("b", 2)]))
    with pytest.raises(ValueError, match=r"not enough values to unpack \(expected 2, got 1\)"):
        digest(Rows([["a"]]))
    held = Opaque()
    assert digest([held], known=Rows([[id(held), "the step"]])) == digest([held], known={id(held): "the step"})
    with pytest.raises(Refused, match=r"^v\[\('t', 1\)\]\[0\]: no form"):
        digest({("t", 1): [object()]})


def test_a_known_object_is_stated_as_its_caller_knows_it():
    held, other = Opaque(), Opaque()
    assert digest([held], known={id(held): "the step"}) != digest([held])
    assert digest([held], known={id(held): "the step"}) == digest([other], known={id(other): "the step"})
    assert digest([held], known={id(held): "the step"}) != digest([held], known={id(held): "another"})


def test_a_refusal_names_where_its_value_lies():
    with pytest.raises(Refused, match=r"^v\['k'\]\[1\]\.y: an array of object holds pointers"):
        digest({"k": [0, Point(1, np.array([object()], dtype=object))]})
    with pytest.raises(Refused, match=r"^v\[0\]: no form"):
        digest([object()])


def test_an_answer_out_of_contract_is_a_type_error():
    with pytest.raises(TypeError, match="no container"):
        digest([Opaque()], ask=lambda value, at, entry: None)
    nested = rime.StatedNode(K.OBJECT, b"", [], interned=True)
    with pytest.raises(TypeError, match="no object's"):
        digest([Opaque()], ask=lambda value, at, entry: rime.StatedNode(K.OBJECT, b"", [(nested, at, entry)]))


def test_depth_is_no_limit():
    value: list = []
    for _ in range(200_000):
        value = [value]
    assert digest(value) != digest([value])


def test_ndarray_subclasses_delegate_to_ask_with_plain_fallback():
    asked_types: list[type] = []

    class PlainView(np.ndarray):
        pass

    def ask_masked(value, at, entry):
        if isinstance(value, type):
            return named(value, at, entry)
        asked_types.append(type(value))
        if isinstance(value, np.ma.MaskedArray):
            return rime.StatedNode(
                K.OBJECT,
                b"masked",
                [
                    (type(value), f"{at} (type)", entry),
                    (np.asarray(value.data), f"{at}.data", entry),
                    (np.asarray(np.ma.getmaskarray(value)), f"{at}.mask", entry),
                    (bool(value.hardmask), f"{at}.hardmask", entry),
                    (value.fill_value, f"{at}.fill_value", entry),
                ],
                interned=True,
            )
        if isinstance(value, PlainView):
            return None
        raise Refused(f"{at}: no form")

    base = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    d_plain = digest(base, ask=ask_masked)
    assert asked_types == []
    d_scalar = digest(np.float32(1.0), ask=ask_masked)
    assert d_scalar != d_plain
    assert asked_types == []

    m1 = np.ma.masked_array(base, mask=[False, True, False], fill_value=0.0, hard_mask=False)
    m2 = np.ma.masked_array(base, mask=[False, False, True], fill_value=0.0, hard_mask=False)
    m3 = np.ma.masked_array(base, mask=[False, True, False], fill_value=-1.0, hard_mask=False)
    m4 = np.ma.masked_array(base, mask=[False, True, False], fill_value=0.0, hard_mask=True)
    d1 = digest(m1, ask=ask_masked)
    d2 = digest(m2, ask=ask_masked)
    d3 = digest(m3, ask=ask_masked)
    d4 = digest(m4, ask=ask_masked)
    assert len({d_plain, d1, d2, d3, d4}) == 5
    assert all(t is np.ma.MaskedArray for t in asked_types)

    asked_types.clear()
    view = base.view(PlainView)
    assert digest(view, ask=ask_masked) == d_plain
    assert asked_types == [PlainView]


def test_canonical_parameter_key_and_plain_key_cover_enums_dataclasses_cycles_and_resolve():
    """`canonical_parameter_key` and `plain_key` walk enums, dataclasses (including unset fields),
    unordered dicts/sets, cycles, NumPy arrays/scalars, and custom `resolve` callbacks cleanly."""
    import enum

    class Color(enum.Enum):
        RED = 1
        BLUE = 2

    class OtherColor(enum.Enum):
        RED = 1

    @dataclasses.dataclass
    class UnsetRecord:
        a: int
        b: int = dataclasses.field(init=False)

    k_red, p_red = rime.canonical_parameter_key(Color.RED)
    k_blue, p_blue = rime.canonical_parameter_key(Color.BLUE)
    k_other, p_other = rime.canonical_parameter_key(OtherColor.RED)
    assert p_red and p_blue and p_other
    assert len({k_red, k_blue, k_other}) == 3
    assert rime.plain_key(Color.RED) is not None

    # Dict and set order do not change keys; unset dataclass fields stay distinct from `None`.
    d1, p1 = rime.canonical_parameter_key({"a": 1, "b": {2, 3}, "c": Color.RED})
    d2, p2 = rime.canonical_parameter_key({"c": Color.RED, "b": {3, 2}, "a": 1})
    assert p1 and p2 and d1 == d2
    r_unset = UnsetRecord(1)
    r_none = UnsetRecord(1)
    r_none.b = None  # type: ignore[assignment]
    assert rime.canonical_parameter_key(r_unset) != rime.canonical_parameter_key(r_none)

    # Cycles preserve shape without overflowing; object-dtype arrays and unknown objects mark non-portable.
    ring1: list = [1]
    ring1.append(ring1)
    ring2: list = [1]
    ring2.append(ring2)
    assert rime.canonical_parameter_key(ring1) == rime.canonical_parameter_key(ring2)

    obj_arr = np.array([object()], dtype=object)
    _, p_obj = rime.canonical_parameter_key(obj_arr)
    assert not p_obj and rime.plain_key(obj_arr) is None

    token = Opaque()
    k_unres, p_unres = rime.canonical_parameter_key([token])
    assert not p_unres and rime.plain_key([token]) is None

    seen_resolves: list[object] = []

    def resolve_opaque(v):
        seen_resolves.append(v)
        if isinstance(v, Opaque):
            return ("resolved_opaque", 42)
        raise TypeError("unknown")

    k_res, p_res = rime.canonical_parameter_key([token, token], resolve=resolve_opaque)
    assert p_res and k_res != k_unres and len(seen_resolves) == 1

    class UnknownObj:
        pass

    _, p_fail = rime.canonical_parameter_key(UnknownObj(), resolve=resolve_opaque)
    assert not p_fail

    # `StatedWalk(..., jax_values=True)` handles `enum.Enum` natively without consulting `ask`.
    asked_enums: list[object] = []

    def ask_no_enum(value, at, entry):
        asked_enums.append(value)
        return named(value, at, entry)

    w = rime.StatedWalk(ask_no_enum, records, {}, Refused, jax_values=True)
    e1 = w.digest(Color.RED, "v", ROOT)[0]
    e2 = w.digest(Color.BLUE, "v", ROOT)[0]
    assert e1 != e2 and asked_enums == []


def test_jax_values_walk_jaxpr_sharding_layout_and_modes():
    """When JAX is imported, `StatedWalk(..., jax_values=True, sized=, placed=, here=)`,
    `canonical_parameter_key`, and `plain_key` natively walk `Jaxpr`/`ClosedJaxpr`, `ShapedArray`,
    `Mesh`, `AbstractMesh`, `NamedSharding`, `PartitionSpec`, `Layout`, `jax.Array`, and refuse tracers."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec

    closed = jax.make_jaxpr(lambda x, y: jnp.sin(x) + y * 2.0)(
        jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    )
    k_closed, p_closed = rime.canonical_parameter_key(closed)
    k_open, p_open = rime.canonical_parameter_key(closed.jaxpr)
    assert p_closed and p_open
    if closed.jaxpr is not closed:
        assert k_closed != k_open
    assert rime.plain_key(closed) is not None

    # ClosedJaxpr captured constants distinguish otherwise identical bodies.
    c1 = jnp.asarray([1.0, 2.0, 3.0, 4.0], jnp.float32)
    c2 = jnp.asarray([1.0, 2.0, 3.0, 5.0], jnp.float32)
    with_c1 = jax.make_jaxpr(lambda x: x + c1)(jnp.ones((4,), jnp.float32))
    with_c2 = jax.make_jaxpr(lambda x: x + c2)(jnp.ones((4,), jnp.float32))
    assert rime.canonical_parameter_key(with_c1) != rime.canonical_parameter_key(with_c2)

    # Equivalent traced bodies hash identically; different arithmetic hashes apart.
    closed2 = jax.make_jaxpr(lambda a, b: jnp.sin(a) + b * 2.0)(
        jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    )
    closed_diff = jax.make_jaxpr(lambda a, b: jnp.cos(a) + b * 2.0)(
        jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    )
    assert rime.canonical_parameter_key(closed) == rime.canonical_parameter_key(closed2)
    assert rime.canonical_parameter_key(closed) != rime.canonical_parameter_key(closed_diff)

    # `sized=False` equates AbstractMeshes of different axis sizes; `placed=False` equates placements.
    m1 = AbstractMesh((2,), ("data",), axis_types=(AxisType.Explicit,))
    m2 = AbstractMesh((4,), ("data",), axis_types=(AxisType.Explicit,))
    assert rime.canonical_parameter_key(m1, sized=True) != rime.canonical_parameter_key(m2, sized=True)
    assert rime.canonical_parameter_key(m1, sized=False) == rime.canonical_parameter_key(m2, sized=False)

    s1 = NamedSharding(m1, PartitionSpec("data", None))
    s2 = NamedSharding(m2, PartitionSpec(None, "data"))
    a1 = jax.core.ShapedArray((8, 16), jnp.float32, sharding=s1)
    a2 = jax.core.ShapedArray((8, 16), jnp.float32, sharding=s2)
    assert rime.canonical_parameter_key(a1, placed=True) != rime.canonical_parameter_key(a2, placed=True)
    assert rime.canonical_parameter_key(a1, placed=False) == rime.canonical_parameter_key(a2, placed=False)

    # `StatedWalk(..., jax_values=True, here=True)` walks live Mesh, NamedSharding, Device, and arrays.
    live_mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    live_sh = NamedSharding(live_mesh, PartitionSpec("data"))
    arr = jnp.asarray([1.0, 2.0], jnp.float32)
    w_here = rime.StatedWalk(named, records, {}, Refused, jax_values=True, here=True)
    d_here = w_here.digest((live_mesh, live_sh, jax.devices()[0], arr, closed), "v", ROOT)[0]
    w_global = rime.StatedWalk(named, records, {}, Refused, jax_values=True, here=False)
    d_global = w_global.digest((live_mesh, live_sh, jax.devices()[0], arr, closed), "v", ROOT)[0]
    assert d_here != d_global

    # Tracers are refused in `StatedWalk` and marked non-portable in `plain_key`.
    seen_tracer_refused = False

    def trace_check(x):
        nonlocal seen_tracer_refused
        with pytest.raises(Refused, match="tracer"):
            w_here.digest(x, "v", ROOT)
        assert rime.plain_key(x) is None
        seen_tracer_refused = True
        return x

    jax.eval_shape(trace_check, jax.ShapeDtypeStruct((4,), jnp.float32))
    assert seen_tracer_refused


