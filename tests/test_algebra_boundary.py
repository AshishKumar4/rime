"""The algebra engine through its Python boundary, on the wheel alone: what it refuses, what its extractions
agree on, and what its derivation store reads back.

Ported from Dew's `tests/test_rime_algebra.py`, which keeps the checks that read a traced program."""

from __future__ import annotations

import json
import math

import pytest
import rime

SCHEMA = rime.algebra_schema_ids()
SM90 = rime.facts_catalog_targets()["sm90"]
LEAST = -(1 << 63)
"""The least 64-bit integer, whose halving and negation an unchecked engine would wrap."""


class Term(tuple):
    """A term of the engine's: its constructor's name (`SCHEMA["ctors"]`), then its arguments."""


def term(name: str, *arguments) -> Term:
    return Term((name, *arguments))


def leaf(index: int) -> Term:
    return term("TermLeaf", index)


class Job:
    """The nodes, seeds and roots a call reads, each distinct value one node after those it holds."""

    def __init__(self, *outputs: Term) -> None:
        self.nodes: list[tuple] = []
        self.seeds: list[tuple] = []
        self.roots: list[tuple[str, int]] = []
        self._held: dict[tuple[type, object], int] = {}
        if outputs:
            self.root("main", term("TermBundle", outputs))

    def bind(self, value) -> int:
        """The node of a term, an integer, a string, or a tuple of terms or of integers."""
        key = type(value), value
        if key not in self._held:
            tags = SCHEMA["node_tags"]
            if isinstance(value, Term):
                name, *arguments = value
                entry = tags["Ctor"], SCHEMA["ctors"][name], [self.bind(each) for each in arguments]
            elif isinstance(value, tuple):
                terms = bool(value) and isinstance(value[0], Term)
                entry = ((tags["TermVec"], [self.bind(each) for each in value]) if terms
                         else (tags["IntVec"], list(value)))
            else:
                entry = tags["Str" if isinstance(value, str) else "Int"], value
            self._held[key] = len(self.nodes)
            self.nodes.append(entry)
        return self._held[key]

    def root(self, name: str, value: Term) -> None:
        self.roots.append((name, self.bind(value)))

    def sets(self, function: str, value: Term, held) -> None:
        self.seeds.append((SCHEMA["seed_tags"]["Set"], SCHEMA["funcs"][function], [self.bind(value)],
                           self.bind(held)))

    def states(self, relation: str, value: Term) -> None:
        self.seeds.append((SCHEMA["seed_tags"]["Fact"], SCHEMA["rels"][relation], [self.bind(value)]))

    def unites(self, one: Term, other: Term) -> None:
        self.seeds.append((SCHEMA["seed_tags"]["Union"], self.bind(one), self.bind(other)))


def test_token_scan_replay_distinguishes_symbolic_premises_from_exact_equality() -> None:
    job = Job()
    applied = term("TokenApplied", term("TokenState"), term("TokenValue", 0))
    job.root("read", term("form_of", applied))
    result = rime.native_algebra_derive_scan_token(False, job.nodes, job.seeds, job.roots, 3, ["read"])
    (dag,) = result["dags"]
    (proof,) = result["replay_verdicts"]
    assert dag is not None and proof is not None
    assert proof["claim_levels"] == ["token_symbolic"]
    assert proof["rule_steps"] > 0 and proof["status"] == "conditional"
    assert proof["requires_numerical_check"] and not proof["proved"]


def test_chunk_scan_reports_optimal_cost_independently_of_the_replay_level() -> None:
    job = Job()
    pair = term("ChunkPair", term("ChunkToken", "U"), term("ChunkPrefix"))
    job.root("root", term("ChunkOutputs", pair))
    for checked in (False, True):
        result = rime.native_algebra_derive_scan_chunk(
            True, False, 1, False, False, False, 64, 32, 32, 1, 1, SM90, "fused", [], True, None,
            job.nodes, job.seeds, job.roots, 3, checked=checked,
        )
        assert result["certified_global"] is checked
        assert result["total_cost"] and all(math.isfinite(level["valued"]) for level in result["total_cost"])
        assert result["critical_work"].kernels == 0
        assert result["replay_verdict"]["claim_levels"] == ["chunk_algebraic"]
        assert result["replay_verdict"]["requires_numerical_check"]


def extracted(job: Job, leaves, params=(), *, rules=("identities",), schedule: str = "fused", **options):
    """`native_algebra_saturate_and_extract` of `job` for an H100, its main root."""
    return rime.native_algebra_saturate_and_extract(
        job.nodes, job.seeds, job.roots, 4, 3, list(rules), SM90, schedule, leaves, list(params),
        root_name="main", **options)


def priced(job: Job, leaves, *, root: str = "main"):
    """`native_algebra_price_traced_region` of `job` as it is, for an H100."""
    return rime.native_algebra_price_traced_region(job.nodes, job.seeds, job.roots, SM90, "fused", leaves, [],
                                                   root_name=root)


def primitive(name: str, product: dict | None = None, **registered) -> dict:
    """A primitive's parameters as a traced equation states them, with how it is `registered` where stated."""
    return {"prim_name": name, "reduce_axes": [], "convert_new_dtype": None, "product": product, **registered}


def two_ways(*chains) -> tuple[Job, dict]:
    """One output with two leaves to compute it, the first the cheaper, each of its work's `chains`."""
    job = Job(leaf(0))
    job.unites(leaf(0), leaf(1))
    return job, {index: {"shape": [64], "dtype": "float32", "outside_work": rime.Work(
        operations=operations, device_bytes=moved, chains=chains)}
        for index, (operations, moved) in enumerate(((1024.0, 4096.0), (8192.0, 16384.0)))}


UNREADABLE = {
    "a floor's logarithm outside its domain": [
        (rime.algebra_floor_log2, bad) for bad in (0.0, -1.0, math.nan, math.inf, -math.inf)],
    "a ceiling's logarithm outside its domain": [
        (rime.algebra_log2_ceil, bad) for bad in (-1.0, math.nan, math.inf, -math.inf)],
    "a primitive's operands short of its arity": [
        (rime.algebra_extremes, "clamp", [rime.ALGEBRA_NOWHERE] * 2, [None, None]),
        (rime.algebra_shared_sign, [rime.ALGEBRA_NOWHERE], [None, None]),
        (rime.algebra_apart_bound, "div", [None], [rime.ALGEBRA_NOWHERE] * 2, "float32")],
    "axes and extents that do not lay out": [
        (rime.algebra_reshape_kept, [0], [2, 3], [6]),
        (rime.algebra_broadcast_kept, [0], [2], [2, 3], [5]),
        (rime.algebra_broadcast_kept, [0, 1], [2, 2], [2, 2], [0, 0]),
        (rime.algebra_plan_contraction_sums, [5], [0], [], [], [16, 32], [32, 8]),
        (rime.algebra_plan_contraction_sums, [0], [0], [0], [1], [16, 16], [16, 16]),
        (rime.algebra_plan_contraction_sums, [1], [0], [], [], [16, 32], [64, 8])],
    "tracks fed an axis their operand has not": [
        (lambda: rime.NormTrack().record_reduce_sum(0, 1, 2, [5], -126),),
        (lambda: rime.NormTrack().propagate_layout(0, 1, [-1], [1], None),),
        (lambda: rime.SoftmaxTrack().record_reduce_max(0, 1, 2, [3]),),
        *((lambda axes=axes: rime.algebra_axis_moves("reduce_sum", kind="reduction", reduce_axes=axes,
                                                     layout=[2]),) for axes in ([0, 0], [5]))],
    "a sign that is none": [
        *((lambda sign=sign: rime.Apart(sign=sign),) for sign in (-128, -2, 2, 127)),
        *((lambda sign=sign: rime.ALGEBRA_WHOLE._replace(sign=sign),) for sign in (-128, -2, 2, 127))],
    "a lag graph of a negative bound, or that holds itself": [
        (rime.algebra_lag_cancels, [], [], [], [], [], [], -1.0),
        (rime.algebra_lag_cancels,
         [{"op": "TermUnary", "children": [0], "text_arg": "neg", "int_arg": 0, "int_vec_arg": [],
           "shape": [4], "dtype": "float32"}], [], [None], [0], [], [], 1.0)],
    "a chain of no stages": [(lambda: rime.Chain(exposed=1.0, stages=0),)],
    "a dtype no table holds": [
        (lambda: rime.algebra_product_work(1, 1, 1, 1, "unknown_dtype", [], asks_default=True, dot_arith=None,
                                           target=SM90),),
        (lambda: priced(Job(leaf(0)), {0: {"shape": [4], "dtype": "unknown_dtype"}}),)],
}
"""Calls the engine cannot read, each by what is wrong with it."""


@pytest.mark.parametrize("wrong", UNREADABLE)
def test_a_call_the_engine_cannot_read_is_refused_by_value(wrong):
    """An argument outside a function's domain, arity, rank or graph raises ValueError: no panic, no wrapped
    arithmetic, no hang."""
    for call, *arguments in UNREADABLE[wrong]:
        with pytest.raises(ValueError):
            call(*arguments)


def test_a_bound_at_the_least_integer_halves_without_wrapping():
    """The bounds of a square root and its reciprocal over a floor of the least 64-bit integer."""
    positive = rime.Apart(floor=0, sign=1, number=True, finite=True)
    assert rime.algebra_apart_bound("sqrt", [LEAST], [positive], "float32") == LEAST // 2
    assert rime.algebra_transcendental_apart("rsqrt", positive, LEAST).floor == -(LEAST // 2) - 1


def test_a_session_answers_for_what_it_holds_and_refuses_a_name_it_does_not():
    """A session's relations and functions of the nodes a delta gave it, a relation that does not hold
    answered false; an unknown relation, function or root, and a growth past what an integer counts, raise."""
    job = Job(leaf(0))
    job.sets("walked", leaf(0), 1)
    job.sets("shape", leaf(0), (16, 32))
    job.states("local", leaf(0))
    held, functions, relations = job.bind(leaf(0)), SCHEMA["funcs"], SCHEMA["rels"]
    with rime.RimeNativeSession() as session:
        session.ingest_delta(job.nodes, job.seeds, job.roots)
        assert session.node_count() > 0
        assert session.check_rel(relations["local"], [held])
        assert not session.check_rel(relations["positive"], [held])
        assert session.has_func(functions["walked"], [held])
        assert session.lookup_i64(functions["walked"], [held]) == 1
        assert session.lookup_i64_vec(functions["shape"], [held]) == [16, 32]
        for asked in (session.check_rel, session.lookup_i64):
            with pytest.raises(ValueError):
                asked(255, [held])
    leaves = {0: {"shape": [4], "dtype": "float32"}}
    with pytest.raises(ValueError):
        priced(job, leaves, root="missing")
    with pytest.raises(ValueError):
        extracted(job, leaves, growth=(1 << 63) - 1)


@pytest.mark.parametrize("schedule", ["fused", "carry"])
def test_a_forced_solve_prices_a_choice_alike_beside_a_chain_no_walk_orders(schedule):
    """An extraction whose every choice the integer program settles (no step of search left it) takes the
    cheaper of two leaves, at the same price where their work holds a chain of negative exposed latency, which
    no walk prices monotonically, as where it holds none."""
    clean, chained = (extracted(*two_ways(*chains), schedule=schedule, exact=True, exact_step_budget=0)
                      for chains in ((), (rime.Chain(exposed=-1.0),)))
    assert clean["total_cost"] == chained["total_cost"] and clean["dag"] == chained["dag"]
    assert clean["total_work"].operations == chained["total_work"].operations == 1024.0
    assert sum(clean["total_cost"][2 if schedule == "carry" else 0]["summed"]) > 0.0


PRODUCT = {"lhs_contracted": [2], "rhs_contracted": [0], "lhs_batch": [], "rhs_batch": [],
           "lhs_dtype": "float32", "rhs_dtype": "float32", "made_dtype": "float32"}
STACKED = {0: {"shape": [16, 8], "dtype": "float32"},
           **{index: {"shape": [8, 6, 16], "dtype": "float32"} for index in (1, 2)}}


def contracted() -> Job:
    """`(b * c) @ a`: two rank-three leaves multiplied, contracted with a matrix."""
    product = term("TermBinary", leaf(1), "mul", leaf(2), 0)
    made = term("TermDot", product, leaf(0), 1)
    job = Job(made)
    for value, shape in ((leaf(0), (16, 8)), (leaf(1), (8, 6, 16)), (leaf(2), (8, 6, 16)),
                         (product, (8, 6, 16)), (made, (8, 6, 8))):
        job.sets("shape", value, shape)
        job.sets("dtype", value, "float32")
    return job


def test_a_call_extracts_the_same_after_another_and_refuses_outputs_it_was_not_promised():
    """A contraction extracts to the same graph before and after a job of other shapes, dtypes and rules; the
    same job promised another shape or dtype of its output is refused."""
    params = [primitive("mul"), primitive("dot_general", PRODUCT)]
    rules = ("identities", "contracted", "summed")

    def made(shape=(8, 6, 8), dtype="float32"):
        return extracted(contracted(), STACKED, params, rules=rules, literals=[],
                         expected_roots=[(list(shape), dtype)])["dag"]

    first = made()
    narrow = {index: {"shape": [16, 32], "dtype": "bfloat16"} for index in range(3)}
    scaled = [term("TermBinary", leaf(index), "mul", leaf(2), 0) for index in range(2)]
    other = extracted(Job(term("TermBinary", scaled[0], "add", scaled[1], 1)), narrow,
                      [primitive("mul"), primitive("add")], rules=("identities", "linear"), literals=[],
                      expected_roots=[([16, 32], "bfloat16")])["dag"]
    assert made() == first != other
    for promised in (((8, 6, 16), "float32"), ((8, 6, 8), "bfloat16")):
        with pytest.raises(ValueError):
            made(*promised)


TYPED = {0: {"shape": [16, 8], "dtype": "float32"}, 1: {"shape": [16, 8], "dtype": "bool"},
         2: {"shape": [16, 8], "dtype": "int32"}}
VALUE, WHETHER, COUNT = (leaf(index) for index in TYPED)
ADD = primitive("add", prim_kind="binary", prim_symbol="add")


def selecting(predicate: Term) -> Term:
    return term("TermSelect", predicate, VALUE, VALUE)


@pytest.mark.parametrize("predicate", [WHETHER, COUNT], ids=["a bool", "an integer"])
def test_a_select_reads_a_bool_or_an_integer(predicate):
    """A select's predicate is a bool or an integer leaf."""
    made = extracted(Job(selecting(predicate)), TYPED, [ADD], rules=(), literals=[],
                     expected_roots=[([16, 8], "float32")])
    assert made["dag"]["nodes"]


@pytest.mark.parametrize(("made", "dtype"), [
    (term("TermCompare", VALUE, "lt", VALUE, 0), "bool"),
    (term("TermBinary", VALUE, "add", VALUE, 1), "float32"),
    (selecting(VALUE), "float32"),
    (term("TermSelect", WHETHER, term("TermState", 999, 7), VALUE), "float32"),
    (term("TermDot", VALUE, VALUE, 2), "float32"),
    (leaf(99), "float32"), (term("TermLiteral", 0), "float32"),
], ids=["a comparison under an add's parameters", "an add no primitive was registered for", "a float predicate",
        "a state no scope binds", "a contraction of mismatched ranks", "a leaf the call never described",
        "a literal past the literals given"])
def test_a_term_that_computes_nothing_the_call_described_is_refused(made, dtype):
    """A term whose operands, parameters or places the call's leaves, parameters and literals do not hold is
    refused at the boundary, before any graph returns."""
    params = [ADD, primitive("add", prim_kind=None, prim_symbol=None), primitive("dot_general", PRODUCT)]
    with pytest.raises(ValueError):
        extracted(Job(made), TYPED, params, rules=(), literals=[], expected_roots=[([16, 8], dtype)])


def flipped(raw: bytes, at: int) -> bytes:
    changed = bytearray(raw)
    changed[at] ^= 1
    return bytes(changed)


def test_a_stores_entry_reads_back_under_its_own_key_alone(tmp_path):
    """An entry reads back whole under its key and is torn under another or with any bit changed; the first
    directory that holds a name answers for it, one that does not passes to the next."""
    key, other = rime.algebra_store_key_hex("entry"), rime.algebra_store_key_hex("other")
    payload = b"derived\x00\xff\x10"
    framed = rime.algebra_store_encode(key, payload)
    assert framed.startswith(b"RIMEDER1") and rime.algebra_store_decode(key, framed) == payload
    for held, raw in ((other, framed), *((key, flipped(framed, at)) for at in (0, 8, 12, 44, -1))):
        with pytest.raises(rime.StoreTornError):
            rime.algebra_store_decode(held, raw)
    primary, shipped = tmp_path / "primary", tmp_path / "shipped"
    rime.algebra_store_write_file(str(shipped / "entry.json"), key, payload)

    def found():
        return rime.algebra_store_read_from_dirs([str(primary), str(shipped)], "entry.json", key)[1]

    assert found() == payload
    assert rime.algebra_store_read_file(str(primary / "entry.json"), key) is None
    rime.algebra_store_write_file(str(primary / "entry.json"), key, b"newer")
    assert found() == b"newer"


def solved(store) -> tuple[dict, list]:
    """What a forced solve of one choice told of its verdicts, and those it wrote in `store`."""
    told = extracted(*two_ways(), exact=True, exact_step_budget=0,
                     verdict_writable_dir=str(store))["verdict_telemetry"]
    return told, sorted((store / "verdicts").glob("*.bin"))


def test_a_solve_writes_a_verdict_that_verifies_under_its_own_name(tmp_path):
    """A forced solve writes each verdict it settles, which verifies under its own name and, changed or
    renamed, does not."""
    told, written = solved(tmp_path)
    assert told["write_failed"] == 0 and len(written) == told["solved"] >= 1
    assert all(rime.algebra_store_verify_verdict_file(path.stem, str(path)) for path in written)
    name, raw = written[0].stem, written[0].read_bytes()
    assert rime.algebra_store_verify_verdict_bytes(name, raw)
    assert not rime.algebra_store_verify_verdict_bytes("0" * 64, raw)
    assert not rime.algebra_store_verify_verdict_bytes(name, flipped(raw, -1))


def test_no_verdict_is_written_or_verified_through_a_link(tmp_path):
    """A store that is a link, whose `verdicts` directory is one, or whose entry is one is neither written
    nor verified through, and what the link names is left as it was."""
    held = tmp_path / "held"
    _, (path, *_) = solved(held)
    before = {each.name: each.read_bytes() for each in (held / "verdicts").iterdir()}
    inner, outer, entry = tmp_path / "inner", tmp_path / "outer", tmp_path / "entry" / "verdicts" / path.name
    inner.mkdir()
    entry.parent.mkdir(parents=True)
    (inner / "verdicts").symlink_to(held / "verdicts")
    outer.symlink_to(held)
    entry.symlink_to(path)
    for store in (inner, outer):
        told, _ = solved(store)
        assert told["refused"] >= 1 and told["write_failed"] >= 1, told
        assert not rime.algebra_store_verify_verdict_file(path.stem, str(store / "verdicts" / path.name))
    assert not rime.algebra_store_verify_verdict_file(path.stem, str(entry))
    assert {each.name: each.read_bytes() for each in (held / "verdicts").iterdir()} == before


FORMAT = rime.ALGEBRA_VERDICT_FORMAT
VERDICT = {"format": FORMAT, "optimum": 1.5, "chosen": [0.0, 1.0], "dual_bound": 1.25}


def recorded(name: str, payload: bytes) -> bytes:
    return rime.algebra_store_encode(rime.algebra_store_key_hex(name), payload)


@pytest.mark.parametrize("changed", [
    {"format": FORMAT + 1}, {"format": True}, {"format": float(FORMAT)}, {"optimum": True},
    {"optimum": math.nan}, {"chosen": [math.inf]}, {"chosen": [False]}, {"chosen": "x"},
    {"dual_bound": math.inf}, {"dual_bound": True}], ids=str)
def test_a_recorded_verdict_of_another_format_or_no_number_does_not_verify(changed):
    """A verdict recorded as JSON verifies whole, and with any field another format's, a bool, or no finite
    number does not."""
    name = "a" * 40
    assert rime.algebra_store_verify_verdict_bytes(name, recorded(name, json.dumps(VERDICT).encode()))
    assert not rime.algebra_store_verify_verdict_bytes(
        name, recorded(name, json.dumps({**VERDICT, **changed}).encode()))


def test_a_recorded_verdict_verifies_whole_under_its_own_name_and_store_version(tmp_path):
    """A recorded verdict does not verify under another name, past the most bytes a verdict holds, or framed by
    another version of the store."""
    name = "b" * 40
    raw, path = recorded(name, json.dumps(VERDICT).encode()), tmp_path / f"{name}.json"
    path.write_bytes(raw)
    assert rime.algebra_store_verify_verdict_file(name, str(path))
    assert not rime.algebra_store_verify_verdict_bytes("c" * 40, raw)
    padded = json.dumps(VERDICT).encode() + b" " * rime.ALGEBRA_MAX_VERDICT_BYTES
    assert not rime.algebra_store_verify_verdict_bytes(name, recorded(name, padded))
    # The store's own frame at another version, its checksum made anew over it.
    path.write_bytes(raw[:8] + (99).to_bytes(4, "little") + raw[12:-32])
    path.write_bytes(path.read_bytes() + bytes.fromhex(rime.blake3_file(str(path))))
    assert not rime.algebra_store_verify_verdict_file(name, str(path))


def test_price_traced_region_applies_min_kernels_floor():
    """`native_algebra_price_traced_region(..., min_kernels=1.0)` lifts launch count and cost
    consistently with `facts_price_fused_equations`."""
    job = Job(leaf(0))
    leaves = {0: {"shape": [64, 128], "dtype": "bfloat16"}}
    no_floor = rime.native_algebra_price_traced_region(
        job.nodes, job.seeds, job.roots, SM90, "fused", leaves, [], root_name="main"
    )
    floored = rime.native_algebra_price_traced_region(
        job.nodes, job.seeds, job.roots, SM90, "fused", leaves, [], root_name="main", min_kernels=1.0
    )
    assert no_floor["work"].kernels == 0.0
    assert floored["work"].kernels == 1.0
    assert floored["cost"][0]["valued"] >= no_floor["cost"][0]["valued"]
    direct = rime.facts_price_fused_equations([], [64 * 128 * 2.0], SM90, min_kernels=1.0)
    assert direct["work"].kernels == 1.0
    assert direct["work"].device_bytes == floored["work"].device_bytes
    assert direct["seconds"] == pytest.approx(floored["cost"][0]["valued"])


def test_memory_plan_decodes_executable_cost_analysis_and_empty_reports():
    """`rime.memory_plan` exposes typed compiler-owned objects from executable `cost_analysis()`
    and encoded reports, returns an empty `MemoryPlan` for zero-tensor reports, and refuses
    wrong-format or missing-key inputs."""
    import base64

    empty_raw = b"RMPL" + rime.MEMORY_PLAN_FORMAT.to_bytes(4, "little") + bytes([0, 0, 0, 0, 0])
    empty_b64 = base64.b64encode(empty_raw).decode("ascii")

    class _NativeExec:
        def cost_analysis(self):
            return {rime.MEMORY_PLAN_COST_ANALYSIS_KEY: empty_b64}

    class _Compiled:
        def runtime_executable(self):
            return _NativeExec()

    for source in (empty_b64, _NativeExec(), _Compiled()):
        plan = rime.memory_plan(source)
        assert isinstance(plan, rime.MemoryPlan)
        assert plan.format == rime.MEMORY_PLAN_FORMAT
        assert plan.temporary_bytes == 0
        assert plan.steps == () and plan.tensors == () and plan.loops == ()

    # Legacy inline FORMAT 1 reports (emitted by older plugins) decode cleanly with FORMAT 2
    # collective/trip_count metadata unknown via both string and cost_analysis() dispatch.
    legacy_v1_b64 = base64.b64encode(
        b"RMPL" + (1).to_bytes(4, "little") + bytes([0, 0, 0, 0, 0])
    ).decode("ascii")

    class _LegacyV1Exec:
        def cost_analysis(self):
            return {rime.MEMORY_PLAN_COST_ANALYSIS_KEY: legacy_v1_b64}

    for source in (legacy_v1_b64, _LegacyV1Exec()):
        v1_plan = rime.memory_plan(source)
        assert v1_plan.format == 1
        assert v1_plan.temporary_bytes == 0
        assert v1_plan.steps == () and v1_plan.tensors == () and v1_plan.loops == ()
    v1_from_records = rime.MemoryPlan.from_records({"format": 1})
    assert v1_from_records.format == 1

    bad_format = base64.b64encode(
        b"RMPL" + (rime.MEMORY_PLAN_FORMAT + 1).to_bytes(4, "little") + bytes([0, 0, 0, 0, 0])
    ).decode("ascii")
    with pytest.raises(ValueError, match="unsupported memory plan report format"):
        rime.memory_plan(bad_format)

    class _MissingKey:
        def cost_analysis(self):
            return {"flops": 1.0}

    with pytest.raises(ValueError, match=rime.MEMORY_PLAN_COST_ANALYSIS_KEY):
        rime.memory_plan(_MissingKey())

    class _NoneCost:
        def cost_analysis(self):
            return None

    with pytest.raises(ValueError, match=rime.MEMORY_PLAN_COST_ANALYSIS_KEY):
        rime.memory_plan(_NoneCost())

    class _UnregisteredPlanId:
        def cost_analysis(self):
            return {rime.MEMORY_PLAN_ID_COST_ANALYSIS_KEY: "0" * 64}

    with pytest.raises(ValueError, match=rime.MEMORY_PLAN_ID_COST_ANALYSIS_KEY):
        rime.memory_plan(_UnregisteredPlanId())

    class _NonStringPlanId:
        def cost_analysis(self):
            return {rime.MEMORY_PLAN_ID_COST_ANALYSIS_KEY: 123}

    with pytest.raises(ValueError, match=rime.MEMORY_PLAN_ID_COST_ANALYSIS_KEY):
        rime.memory_plan(_NonStringPlanId())

    class _TypeErrorMap:
        def __getitem__(self, _key):
            raise TypeError("bad key type")

    class _TypeErrorExec:
        def cost_analysis(self):
            return _TypeErrorMap()

    with pytest.raises(TypeError, match="bad key type"):
        rime.memory_plan(_TypeErrorExec())

    class _ExplodingMap:
        def __getitem__(self, _key):
            raise RuntimeError("boom")

    class _BrokenExec:
        def cost_analysis(self):
            return _ExplodingMap()

    with pytest.raises(RuntimeError, match="boom"):
        rime.memory_plan(_BrokenExec())


def test_memory_plan_from_records_validates_and_matches_schema():
    """`MemoryPlan.from_records` builds validated compiler-owned plans from the same mapping
    schema `rime.plan` renders as JSON, and rejects invalid keys, types, and references."""
    empty = rime.MemoryPlan.from_records({})
    assert empty.format == rime.MEMORY_PLAN_FORMAT
    assert empty.temporary_bytes == 0
    assert empty.steps == () and empty.tensors == () and empty.loops == ()

    records = {
        "format": rime.MEMORY_PLAN_FORMAT,
        "temporary_bytes": 4096,
        "steps": [
            {"kind": "loop_start", "reads": [0], "writes": [], "fills": [], "name": None, "write_names": []},
            {"kind": "kernel", "reads": [0], "writes": [1], "data_reads": [0], "fills": [], "name": "jit(step)/remat/dot", "write_names": ["jit(step)/remat/dot"]},
            {
                "kind": "exchange",
                "reads": [1],
                "writes": [2],
                "data_reads": [1],
                "fills": [],
                "name": None,
                "write_names": [None],
                "collective": "all_gather",
                "replica_groups": [[0, 1], [2, 3]],
                "overlaps_compute": True,
            },
            {"kind": "loop_end", "reads": [], "writes": [2], "fills": [], "name": None, "write_names": [None]},
        ],
        "tensors": [
            {
                "bytes": 1024,
                "shape": [16, 16],
                "dtype": "f32",
                "kind": "parameter",
                "number": 0,
                "first": 0,
                "last": 1,
                "storage": 0,
                "memory_space": "device",
                "in_workspace": False,
                "name": "x",
                "source": "train.py:12",
                "names": ["input"],
                "lifetimes": [],
            },
            {
                "bytes": 2048,
                "shape": [16, 32],
                "dtype": "bf16",
                "kind": "temporary",
                "number": None,
                "first": 1,
                "last": 2,
                "storage": 1,
                "memory_space": "device",
                "in_workspace": True,
                "name": "remat/act",
                "source": "model.py:88",
                "names": ["act"],
                "lifetimes": [
                    {
                        "storage": 1,
                        "first": 1,
                        "last": 2,
                        "complete": False,
                        "name": "remat/act",
                        "source": "model.py:88",
                        "names": ["act"],
                    }
                ],
            },
            {
                "bytes": 4096,
                "shape": [2, 16, 32],
                "dtype": "bf16",
                "kind": "output",
                "number": 0,
                "first": 0,
                "last": 3,
                "storage": 2,
                "memory_space": "pinned_host",
                "in_workspace": False,
                "name": "stack",
                "source": None,
                "names": ["saved"],
                "lifetimes": [],
            },
        ],
        "loops": [
            {
                "start": 0,
                "end": 3,
                "trip_count": 6,
                "stacked": [2],
                "stack_lifetimes": [
                    {
                        "storage": 2,
                        "first": 0,
                        "last": 3,
                        "complete": True,
                        "name": "stack",
                        "source": "scan.py:5",
                        "names": ["saved"],
                    }
                ],
            }
        ],
    }
    plan = rime.MemoryPlan.from_records(records)
    assert isinstance(plan, rime.MemoryPlan)
    assert plan.format == rime.MEMORY_PLAN_FORMAT
    assert plan.temporary_bytes == 4096
    assert len(plan.steps) == 4
    assert plan.steps[0].reads == (0,) and plan.steps[0].data_reads == ()
    assert plan.steps[3].data_reads == ()
    assert plan.steps[1].kind == "kernel"
    assert plan.steps[1].name == "jit(step)/remat/dot"
    assert plan.steps[1].write_names == ("jit(step)/remat/dot",)
    assert plan.steps[1].collective is None
    assert plan.steps[1].replica_groups == ()
    assert plan.steps[1].overlaps_compute is False
    assert plan.steps[2].kind == "exchange"
    assert plan.steps[2].collective == "all_gather"
    assert plan.steps[2].replica_groups == ((0, 1), (2, 3))
    assert plan.steps[2].overlaps_compute is True
    assert plan.tensors[1].in_workspace is True
    assert plan.tensors[1].lifetimes[0].source == "model.py:88"
    assert plan.tensors[1].lifetimes[0].names == ("act",)
    assert plan.tensors[2].memory_space == "pinned_host"
    assert plan.loops[0].trip_count == 6
    assert plan.loops[0].stacked == (2,)
    assert plan.loops[0].stack_lifetimes[0].complete is True
    assert plan.loops[0].stack_lifetimes[0].source == "scan.py:5"

    # Empty filename source `":42"` (emitted from MLIR `loc("":42:1)`) round-trips intact.
    empty_file = rime.MemoryPlan.from_records(
        {"tensors": [{"bytes": 4, "dtype": "f32", "kind": "temporary", "source": ":42"}]}
    )
    assert empty_file.tensors[0].source == ":42"

    # Negative validation checks: bad format, unknown key, bool-as-int, str-as-seq, bad refs, bad loop endpoints.
    for bad in [
        {"format": rime.MEMORY_PLAN_FORMAT + 1},
        {"unexpected": 1},
        {"tensors": [{"bytes": True, "dtype": "f32", "kind": "temporary"}]},
        {"tensors": [{"bytes": 4, "dtype": "f32", "kind": "temporary", "names": "abc"}]},
        {"tensors": [{"bytes": 4, "dtype": "f32", "kind": "temporary", "first": 0}]},
        {"tensors": [{"bytes": 4, "dtype": "f32", "kind": "temporary", "source": "no_line"}]},
        {"tensors": [{"bytes": 4, "dtype": "f32", "kind": "temporary", "storage": 9}]},
        {"steps": [{"kind": "kernel", "reads": [0]}]},
        {"steps": [{"kind": "kernel", "writes": [], "name": "orphan"}]},
        {"steps": [{"kind": "kernel", "writes": [0], "name": "a", "write_names": ["b"]}], "tensors": [{"bytes": 4, "dtype": "f32", "kind": "temporary"}]},
        {"steps": [{"kind": "kernel"}, {"kind": "kernel"}], "loops": [{"start": 0, "end": 1}]},
        {"steps": [{"kind": "kernel", "collective": "all_gather"}]},
        {"steps": [{"kind": "kernel", "replica_groups": [[0, 1]]}]},
        {"steps": [{"kind": "kernel", "overlaps_compute": True}]},
        {"steps": [{"kind": "exchange", "collective": "not_a_collective"}]},
        {"steps": [{"kind": "exchange", "replica_groups": [[]]}]},
        {"steps": [{"kind": "exchange", "replica_groups": [[0, 1], [1, 2]]}]},
        {"steps": [{"kind": "exchange", "overlaps_compute": 1}]},
        {"steps": [{"kind": "loop_start"}, {"kind": "loop_end"}], "loops": [{"start": 0, "end": 1, "trip_count": True}]},
    ]:
        with pytest.raises(ValueError):
            rime.MemoryPlan.from_records(bad)

    from collections.abc import Mapping

    class _ExplodingRecords(Mapping):
        def __iter__(self):
            return iter(["format"])

        def __len__(self):
            return 1

        def __getitem__(self, _key):
            raise RuntimeError("mapping failed")

    with pytest.raises(RuntimeError, match="mapping failed"):
        rime.MemoryPlan.from_records(_ExplodingRecords())
