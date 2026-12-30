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


def _saved_scalar_or_enum_payload(value) -> bytes:
    """Independent reference matching `_plain_check(parameter_key(value))` for scalar subclasses and enums."""
    if isinstance(value, str):
        kn = type(value).__name__
        return f"T2:\0S{len(kn)}:{kn}\0S{len(value)}:{value}".encode()
    if isinstance(value, int):
        return f"T2:\0S3:int\0I{int(value)}".encode()
    if isinstance(value, float):
        h = float(value).hex()
        return f"T2:\0S5:float\0S{len(h)}:{h}".encode()
    if isinstance(value, complex):
        rh, ih = value.real.hex(), value.imag.hex()
        return f"T3:\0S7:complex\0S{len(rh)}:{rh}\0S{len(ih)}:{ih}".encode()
    kind = type(value)
    dotted = f"{kind.__module__}.{kind.__qualname__}"
    tail = "N" if value.name is None else f"S{len(value.name)}:{value.name}"
    return f"T3:\0S4:enum\0S{len(dotted)}:{dotted}\0{tail}".encode()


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

    @dataclasses.dataclass(eq=False)
    class IdentityBox:
        x: int

    @dataclasses.dataclass(eq=False)
    class CustomEqBox:
        x: int

        def __eq__(self, other: object) -> bool:
            return isinstance(other, CustomEqBox) and self.x == other.x

        def __hash__(self) -> int:
            return hash(self.x)

    @dataclasses.dataclass
    class SlottedExtra:
        __slots__ = ("x", "_cache")
        x: int

        def __post_init__(self) -> None:
            self._cache = 99

    dom = "test.param.v1"
    k_red, o_red = rime.canonical_parameter_key(Color.RED, domain=dom)
    k_blue, o_blue = rime.canonical_parameter_key(Color.BLUE, domain=dom)
    k_other, o_other = rime.canonical_parameter_key(OtherColor.RED, domain=dom)
    assert o_red == () and o_blue == () and o_other == ()
    assert len({k_red, k_blue, k_other}) == 3
    assert rime.plain_key(Color.RED, domain=dom) is not None

    # Dict and set order do not change keys; unset dataclass fields stay distinct from `None`.
    d1, o1 = rime.canonical_parameter_key({"a": 1, "b": {2, 3}, "c": Color.RED}, domain=dom)
    d2, o2 = rime.canonical_parameter_key({"c": Color.RED, "b": {3, 2}, "a": 1}, domain=dom)
    assert o1 == () and o2 == () and d1 == d2
    r_unset = UnsetRecord(1)
    r_none = UnsetRecord(1)
    r_none.b = None  # type: ignore[assignment]
    assert rime.canonical_parameter_key(r_unset, domain=dom) != rime.canonical_parameter_key(r_none, domain=dom)

    # Identity-compared dataclasses, custom-eq dataclasses, and dataclasses with extra
    # undeclared `__dict__` / `__slots__` attributes are non-portable and return themselves in `opaques`.
    ib1, ib2 = IdentityBox(1), IdentityBox(1)
    assert rime.plain_key(ib1, domain=dom) is None
    _, o_ib1 = rime.canonical_parameter_key(ib1, domain=dom)
    _, o_ib2 = rime.canonical_parameter_key(ib2, domain=dom)
    assert o_ib1 == (ib1,) and o_ib2 == (ib2,) and o_ib1[0] is not o_ib2[0]
    k_pair_same, o_pair_same = rime.canonical_parameter_key([ib1, ib1], domain=dom)
    k_pair_diff, o_pair_diff = rime.canonical_parameter_key([ib1, ib2], domain=dom)
    assert k_pair_same != k_pair_diff and o_pair_same == (ib1,) and o_pair_diff == (ib1, ib2)

    assert rime.plain_key(CustomEqBox(1), domain=dom) is None
    assert rime.plain_key(SlottedExtra(1), domain=dom) is None
    r_extra = UnsetRecord(1)
    r_extra.b = 2
    r_extra.extra_attr = "hidden"  # type: ignore[attr-defined]
    assert rime.plain_key(r_extra, domain=dom) is None

    # Cycles preserve shape without overflowing; object-dtype arrays and unknown objects return opaques.
    ring1: list = [1]
    ring1.append(ring1)
    ring2: list = [1]
    ring2.append(ring2)
    assert rime.canonical_parameter_key(ring1, domain=dom) == rime.canonical_parameter_key(ring2, domain=dom)

    obj_arr = np.array([object()], dtype=object)
    _, o_obj = rime.canonical_parameter_key(obj_arr, domain=dom)
    assert len(o_obj) == 1 and o_obj[0] is obj_arr and rime.plain_key(obj_arr, domain=dom) is None

    token, token2 = Opaque(), Opaque()
    k_unres, o_unres = rime.canonical_parameter_key([token], domain=dom)
    _, o_unres2 = rime.canonical_parameter_key([token2], domain=dom)
    assert o_unres == (token,) and o_unres2 == (token2,) and o_unres[0] is not o_unres2[0]
    assert rime.plain_key([token], domain=dom) is None

    seen_resolves: list[object] = []

    def resolve_opaque(v):
        seen_resolves.append(v)
        if isinstance(v, Opaque):
            return ("resolved_opaque", 42)
        raise TypeError("unknown")

    k_res, o_res = rime.canonical_parameter_key([token, token], domain=dom, resolve=resolve_opaque)
    assert o_res == () and k_res != k_unres and len(seen_resolves) == 1

    class UnknownObj:
        pass

    u_obj = UnknownObj()
    _, o_fail = rime.canonical_parameter_key(u_obj, domain=dom, resolve=resolve_opaque)
    assert o_fail == (u_obj,)

    # `StatedWalk(..., jax_values=True)` handles `enum.Enum` natively without consulting `ask`.
    asked_enums: list[object] = []

    def ask_no_enum(value, at, entry):
        asked_enums.append(value)
        return named(value, at, entry)

    w = rime.StatedWalk(ask_no_enum, records, {}, Refused, jax_values=True)
    e1 = w.digest(Color.RED, "v", ROOT)[0]
    e2 = w.digest(Color.BLUE, "v", ROOT)[0]
    assert e1 != e2 and asked_enums == []

    # `StatedWalk(..., jax_values=True)` emits the exact checkpoint saved form (`NodeKind::Native`
    # matching `_keys.parameter_key` precedence: `str`/`int`/`float`/`complex` enum subclasses before
    # plain `enum.Enum` `T3:\0S4:enum\0S{n}:{mod.qual}\0S{m}:{name}` / `N`) without consulting `ask`,
    # while `plain_key` (`KeyMode::Param`) retains `EnumValue` + `.value` distinction across flags.
    class Flags(enum.IntFlag):
        A = 1
        B = 2

    class OtherFlags(enum.IntFlag):
        A = 1

    class PlainFlag(enum.Flag):
        A = 1

    class CodeInt(enum.IntEnum):
        ONE = 1

    class CodeStr(enum.StrEnum):
        HI = "hi"

    class ModeStrMixin(str, enum.Enum):
        FAST = "fast"

    class CodeFloat(float, enum.Enum):
        HALF = 0.5

    class CodeComplex(complex, enum.Enum):
        UNIT = 1.0 + 2.0j

    class MyStr(str):
        pass

    class MyInt(int):
        pass

    class MyFloat(float):
        pass

    class MyComplex(complex):
        pass

    class DictNoneInt(int):
        __dict__ = None

    class PropDictInt(int):
        @property
        def __dict__(self):
            raise AssertionError("dynamic __dict__ property must not be invoked")

    class OpaqueDictNone:
        __dict__ = None

    class WrappedInt(int):
        __wrapped__ = staticmethod(lambda x: x)

    class SubWrappedInt(WrappedInt):
        pass

    @dataclasses.dataclass
    class ClassWrappedRecord:
        x: int
        __wrapped__ = staticmethod(lambda v: v)

    f0, f1, f2, fab = Flags(0), Flags.A, Flags(4), Flags.A | Flags.B
    of0 = OtherFlags(0)
    pf0 = PlainFlag(0)
    assert f0.name is None and f2.name is None and fab.name == "A|B" and pf0.name is None

    for sample in (
        Color.RED, f0, f1, f2, fab, of0, pf0, CodeInt.ONE, CodeStr.HI, ModeStrMixin.FAST,
        CodeFloat.HALF, CodeComplex.UNIT,
        MyStr("a"), MyInt(3), MyFloat(1.25), MyComplex(2.0 - 0.5j), DictNoneInt(3), PropDictInt(3),
    ):
        s = rime.CanonSession()
        root = s.alloc_node(K.NATIVE, _saved_scalar_or_enum_payload(sample))
        assert w.digest(sample, "v", ROOT)[0] == s.finalize(root)[0], f"payload mismatch for {sample!r}"
    # Scalar subclasses stay distinct from exact scalars (`NodeKind::Native` vs scalar kinds).
    assert w.digest(MyInt(3), "v", ROOT)[0] != w.digest(3, "v", ROOT)[0]
    assert w.digest(MyStr("a"), "v", ROOT)[0] != w.digest("a", "v", ROOT)[0]
    assert w.digest(MyFloat(1.25), "v", ROOT)[0] != w.digest(1.25, "v", ROOT)[0]
    assert w.digest(MyComplex(2.0 - 0.5j), "v", ROOT)[0] != w.digest(2.0 - 0.5j, "v", ROOT)[0]
    # Distinct unnamed IntFlag values stay distinct in both `StatedWalk` (`I0` vs `I4`) and `plain_key`.
    assert len({w.digest(x, "v", ROOT)[0] for x in (f0, f1, f2, fab, 0, 4)}) == 6
    assert asked_enums == []
    # Record dispatch keeps instance-only `names_another` even with class-level `__wrapped__`.
    w_rec = rime.StatedWalk(named, records, {}, Refused, jax_values=False)
    assert w_rec.digest(ClassWrappedRecord(1), "v", ROOT)[0] != w_rec.digest(ClassWrappedRecord(2), "v", ROOT)[0]
    # Opaque objects with non-dict `__dict__` and class/inherited `__wrapped__` scalars reach `ask`.
    asked_special: list[object] = []

    def ask_special(value, at, entry):
        asked_special.append(value)
        return rime.StatedLeaf(K.NATIVE, f"asked:{type(value).__name__}".encode())

    w_special = rime.StatedWalk(ask_special, records, {}, Refused, jax_values=True)
    for sample in (OpaqueDictNone(), WrappedInt(3), SubWrappedInt(3)):
        s = rime.CanonSession()
        root = s.alloc_node(K.NATIVE, f"asked:{type(sample).__name__}".encode())
        assert w_special.digest(sample, "v", ROOT)[0] == s.finalize(root)[0]
    assert len(asked_special) == 3
    assert len({rime.plain_key(x, domain=dom) for x in (f0, f1, f2, of0, 0, 4)}) == 6
    assert all(rime.plain_key(x, domain=dom) is not None for x in (f0, f1, f2, of0))


def test_jax_values_walk_jaxpr_sharding_layout_and_modes():
    """`StatedWalk(..., jax_values=True, sized=, placed=, here=)`, `canonical_parameter_key`,
    and `plain_key` natively walk `Jaxpr`/`ClosedJaxpr`, `ShapedArray`, `Mesh`, `AbstractMesh`,
    `NamedSharding`, `PartitionSpec`, `Layout`, `jax.Array`, typed PRNG keys, and refuse tracers."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec

    dom = "test.jax.v1"
    closed = jax.make_jaxpr(lambda x, y: jnp.sin(x) + y * 2.0)(
        jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    )
    k_closed, o_closed = rime.canonical_parameter_key(closed, domain=dom)
    k_open, o_open = rime.canonical_parameter_key(closed.jaxpr, domain=dom)
    assert o_closed == () and o_open == ()
    if closed.jaxpr is not closed:
        assert k_closed != k_open
    assert rime.plain_key(closed, domain=dom) is not None

    # ClosedJaxpr captured constants distinguish otherwise identical bodies.
    c1 = jnp.asarray([1.0, 2.0, 3.0, 4.0], jnp.float32)
    c2 = jnp.asarray([1.0, 2.0, 3.0, 5.0], jnp.float32)
    with_c1 = jax.make_jaxpr(lambda x: x + c1)(jnp.ones((4,), jnp.float32))
    with_c2 = jax.make_jaxpr(lambda x: x + c2)(jnp.ones((4,), jnp.float32))
    assert rime.canonical_parameter_key(with_c1, domain=dom) != rime.canonical_parameter_key(with_c2, domain=dom)

    # Equivalent traced bodies hash identically; different arithmetic hashes apart.
    closed2 = jax.make_jaxpr(lambda a, b: jnp.sin(a) + b * 2.0)(
        jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    )
    closed_diff = jax.make_jaxpr(lambda a, b: jnp.cos(a) + b * 2.0)(
        jnp.ones((4, 8), jnp.float32), jnp.ones((4, 8), jnp.float32)
    )
    assert rime.canonical_parameter_key(closed, domain=dom) == rime.canonical_parameter_key(closed2, domain=dom)
    assert rime.canonical_parameter_key(closed, domain=dom) != rime.canonical_parameter_key(closed_diff, domain=dom)

    # `sized=False` equates AbstractMeshes of different axis sizes; `placed=False` equates placements.
    m1 = AbstractMesh((2,), ("data",), axis_types=(AxisType.Explicit,))
    m2 = AbstractMesh((4,), ("data",), axis_types=(AxisType.Explicit,))
    assert rime.canonical_parameter_key(m1, domain=dom, sized=True) != rime.canonical_parameter_key(m2, domain=dom, sized=True)
    assert rime.canonical_parameter_key(m1, domain=dom, sized=False) == rime.canonical_parameter_key(m2, domain=dom, sized=False)

    s1 = NamedSharding(m1, PartitionSpec("data", None))
    s2 = NamedSharding(m2, PartitionSpec(None, "data"))
    a1 = jax.core.ShapedArray((8, 16), jnp.float32, sharding=s1)
    a2 = jax.core.ShapedArray((8, 16), jnp.float32, sharding=s2)
    assert rime.canonical_parameter_key(a1, domain=dom, placed=True) != rime.canonical_parameter_key(a2, domain=dom, placed=True)
    assert rime.canonical_parameter_key(a1, domain=dom, placed=False) == rime.canonical_parameter_key(a2, domain=dom, placed=False)

    # `StatedWalk(..., jax_values=True, own=, placed=, here=)` walks live Mesh, NamedSharding,
    # Device, and arrays with `own=False` refusal, `weak_type`, and `placed`-gated sharding.
    live_mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    live_sh = NamedSharding(live_mesh, PartitionSpec("data"))
    arr = jnp.asarray([1.0, 2.0], jnp.float32)
    w_here = rime.StatedWalk(named, records, {}, Refused, jax_values=True, own=True, here=True)
    d_here = w_here.digest((live_mesh, live_sh, jax.devices()[0], arr, closed), "v", ROOT)[0]
    w_global = rime.StatedWalk(named, records, {}, Refused, jax_values=True, own=True, here=False)
    d_global = w_global.digest((live_mesh, live_sh, jax.devices()[0], arr, closed), "v", ROOT)[0]
    assert d_here != d_global

    # `own=False` refuses top-level jax.Array (while still allowing portable ClosedJaxpr programs).
    w_no_own = rime.StatedWalk(named, records, {}, Refused, jax_values=True, own=False)
    with pytest.raises(Refused, match=r"^v: an array on a device, which naming it would read whole$"):
        w_no_own.digest(arr, "v", ROOT)
    assert w_no_own.digest(closed, "v", ROOT)[0]

    # `own=True` distinguishes weak_type, PRNG key data, and (when `placed=True` only) sharding/here.
    weak_arr = jnp.asarray(1.0)
    strong_arr = jnp.asarray(1.0, dtype=weak_arr.dtype)
    assert jax.typeof(weak_arr).weak_type and not jax.typeof(strong_arr).weak_type
    assert w_here.digest(weak_arr, "v", ROOT)[0] != w_here.digest(strong_arr, "v", ROOT)[0]
    sh_a = jax.device_put(arr, NamedSharding(live_mesh, PartitionSpec("data")))
    sh_b = jax.device_put(arr, NamedSharding(live_mesh, PartitionSpec()))
    assert w_here.digest(sh_a, "v", ROOT)[0] != w_here.digest(sh_b, "v", ROOT)[0]
    assert w_here.digest(sh_a, "v", ROOT)[0] != w_global.digest(sh_a, "v", ROOT)[0]
    w_unplaced = rime.StatedWalk(named, records, {}, Refused, jax_values=True, own=True, placed=False)
    assert w_unplaced.digest(sh_a, "v", ROOT)[0] == w_unplaced.digest(sh_b, "v", ROOT)[0]

    # Typed PRNG keys distinguish both built-in impls (rbg vs unsafe_rbg) and custom `define_prng_impl`
    # with identical tag `?` and identical key_data bits across `StatedWalk`, `canonical_parameter_key`,
    # `plain_key`, and `ShapedArray`.
    from jax.extend import random as jex_random

    def _flipped_bits(key, bit_width, shape):
        return jnp.bitwise_not(jex_random.threefry_prng_impl.random_bits(key, bit_width, shape))

    def _custom_key(*, flipped: bool):
        tf = jex_random.threefry_prng_impl
        impl = jex_random.define_prng_impl(
            key_shape=tf.key_shape,
            seed=tf.seed,
            split=tf.split,
            random_bits=_flipped_bits if flipped else tf.random_bits,
            fold_in=tf.fold_in,
        )
        return jax.random.wrap_key_data(jnp.zeros(tf.key_shape, jnp.uint32), impl=impl)

    k_rbg = jax.random.wrap_key_data(jax.random.key_data(jax.random.key(0, impl="rbg")), impl="rbg")
    k_urbg = jax.random.wrap_key_data(jax.random.key_data(jax.random.key(0, impl="rbg")), impl="unsafe_rbg")
    pk_rbg = rime.plain_key(k_rbg, domain=dom)
    pk_urbg = rime.plain_key(k_urbg, domain=dom)
    assert pk_rbg is not None and pk_urbg is not None and pk_rbg != pk_urbg
    # Every built-in default PRNG impl (all 6: threefry2x32/4x32, philox2x32/4x32, rbg, unsafe_rbg)
    # produces non-None, pairwise-distinct portable keys for key_dtype, live keys, and seed Jaxprs.
    builtin_names = tuple(jax.config.meta["jax_default_prng_impl"][2]["enum_values"])
    assert len(builtin_names) >= 6
    dt_keys = [rime.plain_key(jax.random.key_dtype(n), domain=dom) for n in builtin_names]
    arr_keys = [rime.plain_key(jax.random.key(0, impl=n), domain=dom) for n in builtin_names]
    seed_keys = [rime.plain_key(jax.make_jaxpr(lambda s, _n=n: jax.random.key(s, impl=_n))(0), domain=dom) for n in builtin_names]
    assert all(k is not None for k in dt_keys) and len(set(dt_keys)) == len(builtin_names)
    assert all(k is not None for k in arr_keys) and len(set(arr_keys)) == len(builtin_names)
    assert all(k is not None for k in seed_keys) and len(set(seed_keys)) == len(builtin_names)
    # Built-in PRNGImpl equation params in `split` and `wrap_key_data` Jaxprs stay portable and distinct.
    jp_split = jax.make_jaxpr(lambda k: jax.random.split(k))(k_rbg)
    raw_rbg = jnp.zeros(jex_random.rbg_prng_impl.key_shape, jnp.uint32)
    jp_wrap_rbg = jax.make_jaxpr(lambda d: jax.random.wrap_key_data(d, impl="rbg"))(raw_rbg)
    jp_wrap_urbg = jax.make_jaxpr(lambda d: jax.random.wrap_key_data(d, impl="unsafe_rbg"))(raw_rbg)
    assert rime.plain_key(jp_split, domain=dom) is not None
    pk_wr, pk_wu = rime.plain_key(jp_wrap_rbg, domain=dom), rime.plain_key(jp_wrap_urbg, domain=dom)
    assert pk_wr is not None and pk_wu is not None and pk_wr != pk_wu

    asked_prng_objs: list[object] = []

    def ask_with_fns(value, at, entry):
        if isinstance(value, (type(k_rbg.dtype), type(jex_random.rbg_prng_impl))):
            asked_prng_objs.append(value)
        if callable(value) and not isinstance(value, type):
            return rime.StatedLeaf(K.FUNCTION, f"{value.__module__}\0{value.__qualname__}".encode())
        t_val = type(value)
        if t_val.__module__.partition(".")[0] == "jax":
            slots = [
                s
                for cls in t_val.__mro__
                for s in getattr(cls, "__slots__", ())
                if s not in ("__weakref__", "__dict__")
            ]
            names = [*slots, *vars(value)] if hasattr(value, "__dict__") else slots
            if names:
                return rime.StatedNode(
                    K.OBJECT,
                    b"",
                    [(t_val, at, entry), *((getattr(value, n), f"{at}.{n}", entry) for n in sorted(names))],
                    interned=True,
                )
        return named(value, at, entry)

    w_fn = rime.StatedWalk(ask_with_fns, records, {}, Refused, jax_values=True, own=True, here=True)
    # In `KeyMode::Ask`, `KeyTy` and `PRNGImpl` delegate to `ask` (as with `jax_values=False`).
    assert w_fn.digest(k_rbg, "v", ROOT)[0] != w_fn.digest(k_urbg, "v", ROOT)[0]
    assert any(isinstance(v, type(k_rbg.dtype)) for v in asked_prng_objs)
    assert any(isinstance(v, type(jex_random.rbg_prng_impl)) for v in asked_prng_objs)
    ck_a1 = _custom_key(flipped=False)
    ck_a2 = _custom_key(flipped=False)
    ck_b = _custom_key(flipped=True)
    assert str(ck_a1.dtype) == str(ck_b.dtype)
    assert w_fn.digest(ck_a1, "v", ROOT)[0] == w_fn.digest(ck_a2, "v", ROOT)[0]
    assert w_fn.digest(ck_a1, "v", ROOT)[0] != w_fn.digest(ck_b, "v", ROOT)[0]
    assert rime.canonical_parameter_key(ck_a1, domain=dom) == rime.canonical_parameter_key(ck_a2, domain=dom)
    assert rime.canonical_parameter_key(ck_a1, domain=dom) != rime.canonical_parameter_key(ck_b, domain=dom)
    assert rime.plain_key(ck_b, domain=dom) is None
    assert w_fn.digest(jax.typeof(ck_a1), "v", ROOT)[0] != w_fn.digest(jax.typeof(ck_b), "v", ROOT)[0]
    assert rime.canonical_parameter_key(jax.typeof(ck_a1), domain=dom) != rime.canonical_parameter_key(jax.typeof(ck_b), domain=dom)

    # Saved-form digest parity between `jax_values=True` and `jax_values=False` (Dew's exact
    # `_stated` saved forms for enums, `jax.Array`, weak/int8/bf16 arrays, raw & typed PRNG keys).
    import enum

    class SavedEnum(enum.Enum):
        ALPHA = 1

    class SavedFlags(enum.IntFlag):
        X = 1
        Y = 2

    class SavedStrEnum(enum.StrEnum):
        MODE = "fast"

    class SavedStrMixin(str, enum.Enum):
        FAST = "fast"

    class SavedIntEnum(enum.IntEnum):
        TWO = 2

    class SavedStr(str):
        pass

    class SavedInt(int):
        pass

    class SavedFloat(float):
        pass

    class SavedComplex(complex):
        pass

    def ask_saved_form(value, at, entry, *, placed: bool, here: bool):
        if isinstance(value, (str, int, float, complex, enum.Enum)):
            return rime.StatedLeaf(K.NATIVE, _saved_scalar_or_enum_payload(value))
        if isinstance(value, jax.Array):
            weak = b"\x01" if jax.typeof(value).weak_type else b"\x00"
            if jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
                dt, bits = value.dtype, np.asarray(jax.random.key_data(value))
            else:
                bits = np.asarray(value)
                dt = str(bits.dtype)
            parts = [(dt, f"{at}.dtype", entry), (bits, at, entry)]
            if placed:
                parts.append((value.sharding, f"{at}.sharding", entry))
            return rime.StatedNode(K.JAX_ARRAY, weak, parts)
        if isinstance(value, jax.Device):
            devs = value.client.local_devices() if here else []
            dev_name = f"here {devs.index(value)}" if value in devs else value.id
            return rime.StatedLeaf(K.DEVICE, f"{value.platform}\0{dev_name}\0{value.device_kind}".encode())
        if isinstance(value, jax.sharding.Sharding) and jax.sharding.is_single_device_sharding(value):
            [dev] = value.device_set
            return rime.StatedNode(K.DEVICE_SHARDING, str(value.memory_kind).encode(), [(dev, at, entry)])
        return ask_with_fns(value, at, entry)

    saved_cases = [
        SavedEnum.ALPHA,
        SavedFlags.X | SavedFlags.Y,
        SavedFlags(0),
        SavedFlags(4),
        SavedStrEnum.MODE,
        SavedStrMixin.FAST,
        SavedIntEnum.TWO,
        SavedStr("a"),
        SavedInt(3),
        SavedFloat(1.25),
        SavedComplex(2.0 - 0.5j),
        jax.lax.Precision.HIGHEST,
        jnp.arange(4.0),
        jnp.asarray(2.0) * 1.0,
        jnp.ones((2, 2), jnp.int8),
        jnp.ones(3, jnp.bfloat16),
        jax.random.PRNGKey(1),
        jax.random.key(3),
        jax.random.split(jax.random.key(3), 2),
    ]
    for placed, here in [(False, False), (True, False), (True, True)]:
        ask_cb = functools.partial(ask_saved_form, placed=placed, here=here)
        w_native = rime.StatedWalk(ask_cb, records, {}, Refused, jax_values=True, own=True, placed=placed, here=here)
        w_legacy = rime.StatedWalk(ask_cb, records, {}, Refused, jax_values=False, own=True, placed=placed, here=here)
        cases = [*saved_cases, sh_a] if not placed else saved_cases
        for sample in cases:
            assert w_native.digest(sample, "v", ROOT)[0] == w_legacy.digest(sample, "v", ROOT)[0], (
                f"saved-form parity mismatch for {sample!r} (placed={placed}, here={here})"
            )

    # Tracers are refused in `StatedWalk` (under both `own=True` and `own=False`) and `plain_key`.
    seen_tracer_refused = False

    def trace_check(x):
        nonlocal seen_tracer_refused
        with pytest.raises(Refused, match="tracer"):
            w_here.digest(x, "v", ROOT)
        with pytest.raises(Refused, match="tracer"):
            w_no_own.digest(x, "v", ROOT)
        assert rime.plain_key(x, domain=dom) is None
        seen_tracer_refused = True
        return x

    jax.eval_shape(trace_check, jax.ShapeDtypeStruct((4,), jnp.float32))
    assert seen_tracer_refused

    # `HiPrim` functions: only `stated_functions` subclasses invoke `stated()`; only `unstated`
    # falls back to opaque; unexpected errors propagate strictly.
    from jax._src.hijax import HiPrim

    class UnstatedErr(Exception):
        pass

    class StatedBase:
        pass

    class PlainHi(HiPrim):
        def __init__(self, fn):
            self.in_avals = ()
            self.out_aval = a1
            self.params = {"fn": fn}

    class GoodHi(HiPrim, StatedBase):
        def __init__(self, fn, mode):
            self.in_avals = ()
            self.out_aval = a1
            self.params = {"fn": fn}
            self._mode = mode

        def stated(self, fn, at):
            if self._mode == "ok":
                return f"stated:{fn.__name__}@{at}"
            if self._mode == "unstated":
                raise UnstatedErr("local")
            raise RuntimeError("boom")

    def sample_fn(x):
        return x

    _, o_plain_hi = rime.canonical_parameter_key(
        PlainHi(sample_fn), domain=dom, stated_functions=StatedBase, unstated=UnstatedErr
    )
    assert o_plain_hi == (sample_fn,)
    _, o_good_hi = rime.canonical_parameter_key(
        GoodHi(sample_fn, "ok"), domain=dom, stated_functions=StatedBase, unstated=UnstatedErr
    )
    assert o_good_hi == ()
    _, o_unstated_hi = rime.canonical_parameter_key(
        GoodHi(sample_fn, "unstated"), domain=dom, stated_functions=StatedBase, unstated=UnstatedErr
    )
    assert o_unstated_hi == (sample_fn,)
    with pytest.raises(RuntimeError, match="boom"):
        rime.canonical_parameter_key(
            GoodHi(sample_fn, "boom"), domain=dom, stated_functions=StatedBase, unstated=UnstatedErr
        )

    # `StatedWalk(..., jax_values=True)` must enforce portable plain-program semantics inside
    # `ClosedJaxpr`/`Jaxpr` rather than delegating callback params to `ask`, while accepting
    # matched pure nested `@jax.jit` programs (carrying `named_sharding.UNSPECIFIED`).
    seen = []

    @jax.jit
    def pure_inner(v):
        return v + 1

    @jax.jit
    def observed(v):
        jax.debug.callback(seen.append, v)
        return v

    pure_nested = jax.make_jaxpr(lambda v: pure_inner(v) * 2)(1.0)
    pure_nested_diff = jax.make_jaxpr(lambda v: pure_inner(v) * 3)(1.0)
    cb_closed = jax.make_jaxpr(lambda v: observed(v) * 2)(1.0)
    pk_pure = rime.plain_key(pure_nested, domain=dom, stated_functions=StatedBase, unstated=UnstatedErr)
    pk_pure_diff = rime.plain_key(pure_nested_diff, domain=dom, stated_functions=StatedBase, unstated=UnstatedErr)
    assert pk_pure is not None and pk_pure_diff is not None and pk_pure != pk_pure_diff
    assert rime.plain_key(cb_closed, domain=dom, stated_functions=StatedBase, unstated=UnstatedErr) is None
    w_cb = rime.StatedWalk(
        ask_with_fns,
        records,
        {},
        Refused,
        jax_values=True,
        own=True,
        here=True,
        stated_functions=StatedBase,
        unstated=UnstatedErr,
    )
    d_pure = w_cb.digest(pure_nested, "prog", ROOT)[0]
    d_pure_diff = w_cb.digest(pure_nested_diff, "prog", ROOT)[0]
    assert d_pure != d_pure_diff
    with pytest.raises(Refused, match=r"^prog: a program with a local dependency$"):
        w_cb.digest(cb_closed, "prog", ROOT)
    # Programs holding a device `jax.Array` (either in `consts` or as a `Literal`) are refused as
    # local dependencies without triggering any device-to-host transfer, while NumPy constants and
    # literals stay portable and top-level `jax.Array`s outside programs stay readable under `own=True`.
    from jax.extend import core as jex_core

    np_c1 = np.asarray([1.0, 2.0, 3.0, 4.0], np.float32)
    np_c2 = np.asarray([1.0, 2.0, 3.0, 5.0], np.float32)
    with_np1 = jax.make_jaxpr(lambda x: x + np_c1)(jnp.ones((4,), jnp.float32))
    with_np2 = jax.make_jaxpr(lambda x: x + np_c2)(jnp.ones((4,), jnp.float32))
    # Build fresh untouched device arrays (never read by `canonical_parameter_key` / `np.asarray`)
    # so JAX's host `_value` cache cannot mask a D2H transfer under `disallow`.
    fresh_const = jnp.arange(4, dtype=jnp.float32) + 1.0
    fresh_const_2 = jnp.arange(4, dtype=jnp.float32) + 1.0
    assert fresh_const is not fresh_const_2
    fresh_const_prog = jax.make_jaxpr(lambda x: x + fresh_const)(jnp.ones((4,), jnp.float32))
    fresh_const_prog_2 = jax.make_jaxpr(lambda x: x + fresh_const_2)(jnp.ones((4,), jnp.float32))
    with_np1_copy = jax.make_jaxpr(lambda x: x + np_c1.copy())(jnp.ones((4,), jnp.float32))
    fresh_lit_val = jnp.ones((), jnp.float32) + 2.0
    dev_lit = jex_core.Literal(fresh_lit_val, jax.core.ShapedArray((), jnp.float32))
    eqns_with_dev_lit = [
        eqn.replace(invars=[dev_lit if isinstance(v, jex_core.Literal) else v for v in eqn.invars])
        for eqn in closed.jaxpr.eqns
    ]
    dev_lit_jaxpr = closed.jaxpr.replace(eqns=eqns_with_dev_lit)
    dev_lit_closed = dev_lit_jaxpr if closed.jaxpr is closed else closed.replace(jaxpr=dev_lit_jaxpr)
    assert any(
        isinstance(v, jex_core.Literal) and isinstance(v.val, jax.Array)
        for eqn in dev_lit_jaxpr.eqns
        for v in eqn.invars
    )
    orig_asarray = np.asarray
    jax_asarray_calls: list[object] = []

    def guarded_asarray(a, *args, **kwargs):
        if isinstance(a, jax.Array):
            jax_asarray_calls.append(a)
        return orig_asarray(a, *args, **kwargs)

    with jax.transfer_guard_device_to_host("disallow"):
        for local_prog in (fresh_const_prog, dev_lit_closed, dev_lit_jaxpr):
            with pytest.raises(Refused):
                w_cb.digest(local_prog, "prog", ROOT)
            with pytest.raises(Refused):
                w_no_own.digest(local_prog, "prog", ROOT)
        # `canonical_parameter_key(..., own=False)` keeps live `jax.Array` captures identity-only
        # as opaque objects with zero D2H / `numpy.asarray` calls, while host NumPy constants and
        # JAX program structure remain bit-exact and portable (`opaques == ()`).
        np.asarray = guarded_asarray  # type: ignore[assignment]
        try:
            k_p1, o_p1 = rime.canonical_parameter_key(fresh_const_prog, domain=dom, own=False)
            k_p2, o_p2 = rime.canonical_parameter_key(fresh_const_prog_2, domain=dom, own=False)
            assert len(o_p1) == 1 and o_p1[0] is fresh_const
            assert len(o_p2) == 1 and o_p2[0] is fresh_const_2
            assert o_p1[0] is not o_p2[0]
            k_p1_again, o_p1_again = rime.canonical_parameter_key(fresh_const_prog, domain=dom, own=False)
            assert k_p1_again == k_p1 and len(o_p1_again) == 1 and o_p1_again[0] is fresh_const

            k_same_pair, o_same_pair = rime.canonical_parameter_key((fresh_const, fresh_const), domain=dom, own=False)
            k_diff_pair, o_diff_pair = rime.canonical_parameter_key((fresh_const, fresh_const_2), domain=dom, own=False)
            assert k_same_pair != k_diff_pair
            assert len(o_same_pair) == 1 and o_same_pair[0] is fresh_const
            assert len(o_diff_pair) == 2 and o_diff_pair[0] is fresh_const and o_diff_pair[1] is fresh_const_2

            _, o_lit = rime.canonical_parameter_key(dev_lit_closed, domain=dom, own=False)
            assert len(o_lit) == 1 and o_lit[0] is fresh_lit_val

            k_np1, o_np1 = rime.canonical_parameter_key(with_np1, domain=dom, own=False)
            k_np1_copy, o_np1_copy = rime.canonical_parameter_key(with_np1_copy, domain=dom, own=False)
            k_np2, o_np2 = rime.canonical_parameter_key(with_np2, domain=dom, own=False)
            assert o_np1 == () and o_np1_copy == () and o_np2 == ()
            assert k_np1 == k_np1_copy and k_np1 != k_np2
            assert jax_asarray_calls == []
        finally:
            np.asarray = orig_asarray  # type: ignore[assignment]
        # Confirm all device arrays remain genuinely uncached and guarded against D2H.
        for guarded in (fresh_const, fresh_const_2, fresh_lit_val):
            with pytest.raises(jax.errors.JaxRuntimeError):
                np.asarray(guarded)
        d_np1 = w_cb.digest((with_np1, with_np1), "prog", ROOT)[0]
        d_np2 = w_cb.digest((with_np2, with_np2), "prog", ROOT)[0]
        assert d_np1 != d_np2
        assert w_cb.digest(closed, "prog", ROOT)[0] == w_cb.digest(closed2, "prog", ROOT)[0]
        assert w_cb.digest(closed, "prog", ROOT)[0] != w_cb.digest(closed_diff, "prog", ROOT)[0]
    # Outside the guard, default `own=True` still fingerprints equal live `jax.Array`s by value.
    k_val1, o_val1 = rime.canonical_parameter_key(fresh_const_prog, domain=dom)
    k_val2, o_val2 = rime.canonical_parameter_key(fresh_const_prog_2, domain=dom)
    assert o_val1 == () and o_val2 == () and k_val1 == k_val2
    assert np.array_equal(np.asarray(fresh_const), np.arange(4, dtype=np.float32) + 1.0)
    assert float(np.asarray(fresh_lit_val)) == 3.0
    assert w_cb.digest(c1, "arr", ROOT)[0] != w_cb.digest(c2, "arr", ROOT)[0]



