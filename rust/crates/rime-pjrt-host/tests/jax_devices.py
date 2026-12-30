"""Runs programs on eight devices through the plugin and on as many of XLA's CPU backend, and compares.

    python jax_devices.py target/release/librime_pjrt_host.so
"""

import json
import os
import sys
import tempfile

# How a plugin is given options: a file that names it.
config = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
json.dump({"library_path": os.path.abspath(sys.argv[1]), "create_options": {"num_devices": 8}}, config)
config.close()
os.environ["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"rime_host:{config.name}"
os.environ["JAX_PLATFORMS"] = "rime_host,cpu"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import mlir
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

mlir._platforms_with_donation.append("rime_host")
RIME, CPU = np.array(jax.devices("rime_host")), np.array(jax.devices("cpu"))
assert len(RIME) == len(CPU) == 8


def meshes(order=slice(None), shape=(4, 2), names=("data", "model")):
    """The same places on the devices of both."""
    return [Mesh(devices[order].reshape(shape), names) for devices in (RIME, CPU)]


def same(function, specs, outs, *args, on=None):
    """Checks that `function`, run by each device on its parts, gives the same on both, with the same split."""
    results = []
    for mesh in on or meshes():
        run = jax.jit(jax.shard_map(function, mesh=mesh, in_specs=specs, out_specs=outs, check_vma=False))
        # Arrays of no device, which go where the program wants them, and arrays that are split already.
        placed = [jax.device_put(arg, NamedSharding(mesh, spec)) for arg, spec in zip(args, specs, strict=True)]
        results.append((run(*args), run(*placed)))
    (found, again), (wanted, _) = results
    for a, b, c in zip(*(jax.tree.leaves(tree) for tree in (found, again, wanted)), strict=True):
        assert a.dtype == b.dtype == c.dtype and a.shape == b.shape == c.shape, (a, b, c)
        parts = [[shard.index for shard in found.addressable_shards] for found in (a, c)]
        assert parts[0] == parts[1], (a.sharding, c.sharding)
        for found in a, b:
            for mine, theirs in zip(found.addressable_shards, c.addressable_shards, strict=True):
                np.testing.assert_allclose(np.asarray(mine.data), np.asarray(theirs.data), rtol=1e-5, atol=1e-5)
    return results[0][0]


x = np.random.default_rng(0).standard_normal((8, 16)).astype(np.float32)
whole = np.arange(24, dtype=np.int32).reshape(4, 6)
rows, both = P("data"), P("data", "model")

same(lambda x: lax.psum(x * 2, "data"), (rows,), P(), x)
same(lambda x: (lax.pmean(x, "model"), lax.pmax(x, ("data", "model")), lax.pmin(x, "data")), (both,), (rows, P(), P(None, "model")), x)
same(lambda x: lax.all_gather(x, "data"), (rows,), P(), x)
same(lambda x: lax.all_gather(x, "model", axis=1, tiled=True), (both,), rows, x)
same(lambda x: lax.psum_scatter(x, "data", scatter_dimension=1, tiled=True), (P(None, "model"),), P(None, ("model", "data")), x)
same(lambda x: lax.all_to_all(x, "data", split_axis=1, concat_axis=0, tiled=True), (rows,), P(None, "data"), x)
same(lambda x: lax.ppermute(x, "data", [(i, (i + 1) % 4) for i in range(4)]), (rows,), rows, x)
same(lambda x: lax.ppermute(x, "data", [(0, 2), (1, 1)]), (rows,), rows, x)
same(lambda x: x + lax.axis_index("data") * 10 + lax.axis_index("model"), (P(None, "model"),), P("data", "model"), whole)
# Every type there is a reduction for, among them those that no network has.
for dtype in np.int8, np.uint16, np.int32, np.float16, jnp.bfloat16, bool:
    given = (np.abs(x) * 3).astype(dtype)
    same(lambda x: (lax.pmax(x, "data"), lax.psum(x.astype(jnp.int32), "data")), (rows,), P(), given)
# The devices in another order, and a mesh of one axis.
same(lambda x: lax.ppermute(x, "ring", [(i, (i + 3) % 8) for i in range(8)]), (P("ring"),), P("ring"), x, on=meshes([3, 1, 0, 2, 7, 6, 5, 4], (8,), ("ring",)))
same(lambda x: x - lax.pmean(x, "data"), (both,), both, x, on=meshes(slice(None, None, -1)))


# A ring in a loop, and one that goes on for as long as any device wants to.
def around(x):
    def turn(state, _):
        rest, total = state
        return (lax.ppermute(rest, "data", [(i, (i + 1) % 4) for i in range(4)]), total + rest), total.sum()

    return lax.scan(turn, (x, jnp.zeros_like(x)), None, length=4)


same(lambda x: around(x)[0], (rows,), rows, x)
same(
    lambda x: lax.while_loop(lambda s: lax.pmax(jnp.abs(s[0]).max(), ("data", "model")) > 0.1, lambda s: (s[0] / 2, s[1] + 1), (x, 0)),
    (both,), (both, P()), x,
)


def apart(x):
    """Rows of the mesh go their own ways, each by itself: by another branch, and for as many turns as it likes."""
    row = lax.axis_index("data")
    mine = lax.cond(row % 2 == 0, lambda: lax.psum(x, "model"), lambda: lax.pmax(-x, "model") * 3)
    turns = lambda s: (s[0] + 1, lax.psum(s[1], "model") / 2 + 1)
    return lax.while_loop(lambda s: s[0] < row, turns, (0, mine))


same(lambda x: apart(x)[1], (both,), rows, x)


def agreed(x):
    """A loop that goes on while any device's own numbers are large, where only what they agree on is the condition."""
    large = lambda s: lax.pmax(jnp.abs(s[1]).max(), ("data", "model")) > 0.2
    return lax.while_loop(large, lambda s: (s[0] + 1, s[1] - lax.pmean(s[1], "data") / 2 - s[1] / 4), (0, x))


same(agreed, (both,), (P(), both), x)


def train(weights, x, y):
    """Three steps of training on batches that are split, whose gradients are added up."""

    def loss(weights, x, y):
        hidden = jnp.tanh(x @ weights["in"] + weights["bias"])
        return jnp.mean((hidden @ weights["out"] - y) ** 2)

    def step(weights, _):
        value, grads = jax.value_and_grad(loss)(weights, x, y)
        value, grads = lax.pmean((value, grads), "data")
        return jax.tree.map(lambda w, g: w - 0.1 * g, weights, grads), value

    return lax.scan(step, weights, None, length=3)


normal = np.random.default_rng(1).standard_normal
weights = {"in": normal((16, 32)), "bias": np.zeros(32), "out": normal((32, 4))}
weights = jax.tree.map(lambda w: (w / 4).astype(np.float32), weights)
targets = normal((8, 4)).astype(np.float32)
trained = []
for mesh in meshes():
    copies = NamedSharding(mesh, P())
    run = jax.jit(jax.shard_map(train, mesh=mesh, in_specs=(P(), rows, rows), out_specs=P()), donate_argnums=0)
    state = jax.device_put(weights, copies)
    batch = jax.device_put((x, targets), NamedSharding(mesh, rows))
    for _ in range(2):
        before = state
        state, losses = run(state, *batch)
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(before))
    trained.append((state, losses))
for a, b in zip(jax.tree.leaves(trained[0]), jax.tree.leaves(trained[1]), strict=True):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5)


# --- programs that only say how some of their tensors are split ------------------------------------------------------


def split(mesh, specs):
    return jax.tree.map(lambda spec: NamedSharding(mesh, spec), specs, is_leaf=lambda spec: isinstance(spec, P))


def alike(function, specs, *args, outs=None, on=None, by=1e-5, calls=1):
    """Checks that `function`, compiled for arguments that are split so, gives the same on both, split as `outs` says."""
    results = []
    for mesh in on or meshes():
        wanted = None if outs is None else split(mesh, outs)
        run = jax.jit(function, in_shardings=split(mesh, specs), out_shardings=wanted)
        placed = jax.device_put(args, split(mesh, specs))
        found = run(*placed)
        for _ in range(calls - 1):
            # What a step returns is what the next one takes.
            found = run(found[0], *placed[1:])
        for leaf, sharding in zip(jax.tree.leaves(found), jax.tree.leaves(wanted)):
            assert leaf.sharding.is_equivalent_to(sharding, leaf.ndim), (leaf.sharding, sharding)
        results.append(found)
    for a, b in zip(*map(jax.tree.leaves, results), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape, (a, b)
        # Every device has the part that its sharding says, and those that have the same part the same.
        whole = np.asarray(b)
        for shard in a.addressable_shards:
            np.testing.assert_allclose(np.asarray(shard.data), whole[shard.index], rtol=by, atol=by)
    return results[0]


cols = P(None, "model")
w = np.random.default_rng(2).standard_normal((16, 32)).astype(np.float32) / 4
found = alike(jnp.dot, (rows, cols), x, w)
assert found.sharding.spec == P("data", "model"), found.sharding
alike(jnp.dot, (cols, P("model", None)), x, w)
alike(jnp.dot, (P(None, ("model", "data")), P("data")), x, w, outs=P("model"))
alike(lambda x: x + 1, (P(("data", "model")),), x)
alike(lambda x: (x.reshape(2, 4, 16) + 1, x.reshape(4, 32).T, x.reshape(-1)), (P(("data", "model")),), x)
alike(lambda x: (x.sum(), x.sum(0), x.max(1), x.mean(), x.std(1), x.argmax(0), jnp.linalg.norm(x)), (both,), x)
alike(lambda x: (x[1:], x[:, :-1], x[::-1], x[:, 3], jnp.pad(x, 1), jnp.concatenate([x, x], 1), jnp.roll(x, 1, 1)), (both,), x)
alike(lambda x: jnp.arange(8.0)[:, None] + x + jnp.linspace(0, 1, 16), (both,), x)
alike(lambda x: x, (P(),), x, outs=both)
alike(lambda x: x, (both,), x, outs=P(None, "data"))
alike(lambda x: x, (P(("data", "model")),), x, outs=P(("model", "data")))
# Rows of a table that is split by rows, by columns, and by both, at places that are split too.
table, places = np.random.default_rng(3).standard_normal((32, 16)).astype(np.float32), np.array([[3, -1], [31, 40]] * 4)
for spec in P("model"), P(None, "model"), P("data", "model"), P(("data", "model")):
    alike(lambda t, i: (t[i], t[i, 2], jnp.take(t, i, axis=1, mode="clip")), (spec, rows), table, places, on=meshes())
alike(lambda c, u, i: lax.dynamic_update_slice(c, u, (0, i, 0)), (P("data", None, "model"), P("data", None, "model"), P()),
      np.zeros((8, 16, 4), np.float32), np.ones((8, 1, 4), np.float32), np.int32(3))


def constrained(mesh):
    """Tensors inside that are to be split some way, one of them as is best along a dimension."""
    say = lambda x, *spec: lax.with_sharding_constraint(x, NamedSharding(mesh, P(*spec)))
    return lambda x: say(jnp.sin(say(x * 2, "data", P.UNCONSTRAINED)), None, ("model", "data")).sum(0)


for mesh in meshes():
    run = jax.jit(constrained(mesh), in_shardings=NamedSharding(mesh, cols))
    np.testing.assert_allclose(np.asarray(run(x)), np.sin(x * 2).sum(0), rtol=1e-5, atol=1e-5)


# Loops and branches, whose conditions depend on what is split.
def goes(x):
    halved, turns = lax.while_loop(lambda s: jnp.abs(s[0]).max() > 0.1, lambda s: (s[0] / 2, s[1] + 1), (x, 0))
    chosen = lax.cond(x.sum() > 0, lambda: x.sum(0), lambda: x.max(0))
    summed, rows = lax.scan(lambda c, row: (c + row, c.max()), x[0], x)
    return halved, turns, chosen, summed, rows


for spec in rows, cols, both, P(None, ("data", "model")):
    alike(goes, (spec,), x)


# Training: layers in a loop, whose weights are whole, in parts on all devices, or in columns and rows.
def layer(p, x):
    return x + jnp.tanh(x @ p["in"] + p["bias"]) @ p["out"]


def sgd(weights, x, y):
    def loss(weights):
        out = lax.scan(lambda x, p: (layer(p, x), None), x, weights)[0]
        return jnp.mean((out - y) ** 2)

    value, grads = jax.value_and_grad(loss)(weights)
    return jax.tree.map(lambda w, g: w - 0.1 * g, weights, grads), value


layers = {"in": normal((3, 16, 32)), "bias": np.zeros((3, 32)), "out": normal((3, 32, 16))}
layers = jax.tree.map(lambda w: (w / 8).astype(np.float32), layers)
goal = normal((8, 16)).astype(np.float32)
whole_weights = {"in": P(), "bias": P(), "out": P()}
parts = {"in": P(None, "data"), "bias": P(), "out": P(None, "data")}
columns = {"in": P(None, None, "model"), "bias": P(None, "model"), "out": P(None, "model", None)}
mixed = {"in": P(None, "data", "model"), "bias": P(None, "model"), "out": P(None, "model", "data")}
for specs in whole_weights, parts, columns, mixed:
    alike(sgd, (specs, rows, rows), layers, x, goal, outs=(specs, P()), by=1e-4, calls=3)


# A language model: words, attention with heads, and a mask, all of it split by heads and columns or by batch.
def model(p, words):
    x = p["words"][words]
    batch, length, width = x.shape
    heads = lambda w: jnp.einsum("btd,dhk->bhtk", x, w)
    scores = jnp.einsum("bhtk,bhsk->bhts", heads(p["q"]), heads(p["k"])) / np.sqrt(4)
    scores = jnp.where(jnp.tril(jnp.ones((length, length), bool)), scores, -1e9)
    x = x + jnp.einsum("bhts,bhsk,hkd->btd", jax.nn.softmax(scores), heads(p["v"]), p["o"])
    x = x + jax.nn.gelu(x @ p["up"]) @ p["down"]
    return x @ p["words"].T


def learn(p, words):
    def loss(p):
        logits = jax.nn.log_softmax(model(p, words[:, :-1]))
        return -jnp.mean(jnp.sum(logits * jax.nn.one_hot(words[:, 1:], 32), -1))

    value, grads = jax.value_and_grad(loss)(p)
    return jax.tree.map(lambda w, g: w - 0.1 * g, p, grads), value


shapes = {"words": (32, 8), "q": (8, 4, 4), "k": (8, 4, 4), "v": (8, 4, 4), "o": (4, 4, 8), "up": (8, 32), "down": (32, 8)}
params = {name: (normal(shape) / 4).astype(np.float32) for name, shape in shapes.items()}
words = np.random.default_rng(4).integers(0, 32, (8, 9))
by_heads = {"words": P("model"), "q": cols, "k": cols, "v": cols, "o": P("model"), "up": cols, "down": P("model")}
by_parts = {name: P(*[None] * (len(shape) - 1), "data") if name != "o" else P("data") for name, shape in shapes.items()}
for specs in by_heads, by_parts, {name: P() for name in shapes}:
    alike(model, (specs, rows), params, words[:, :-1], by=1e-4)
    alike(learn, (specs, rows), params, words, outs=(specs, P()), by=1e-4, calls=3)


# Experts, each on some devices, and tokens that go to them by weight.
def experts(w, gate, x):
    share = jax.nn.softmax(x @ gate)
    return jnp.einsum("be,ebd->bd", share, jnp.tanh(jnp.einsum("bd,edk->ebk", x, w)))


many = (normal((8, 16, 16)) / 4).astype(np.float32)
for spec in P("model"), P("data"), P(("data", "model")):
    alike(experts, (spec, P(), rows), many, normal((16, 8)).astype(np.float32), x)


# Rows that go into a table where numbers say: it, they and the numbers are split, or not.
def put(table, places, rows):
    looked = jax.grad(lambda table: (table[places] ** 2).sum())(table)
    return table.at[places].add(rows), table.at[places].max(rows), table.at[:, places[:, 0]].add(rows[:, 0, :1].T), looked


for spec in P("model"), P(None, "model"), P("data", "model"), P(("data", "model")), P():
    for by_row in rows, P():
        alike(put, (spec, by_row, by_row), table, places, normal((8, 2, 16)).astype(np.float32), on=meshes(), by=1e-4)
# What is in order along a dimension that is split, or beside it; and random numbers that no device draws twice.
for spec in rows, cols, both:
    alike(lambda x: (jnp.sort(x), jnp.sort(x, 0), lax.top_k(x, 3), jnp.argsort(x, 0)), (spec,), x)
    draws = lambda x: [x + jax.random.normal(jax.random.key(3, impl=kind), x.shape) for kind in ("threefry2x32", "rbg")]
    alike(draws, (spec,), x)
alike(lambda x: (jnp.cumsum(x, 0), lax.reduce_window(x, 0.0, lax.add, (3, 1), (1, 1), "SAME")), (both,), x)


# What devices do by themselves along one axis, in a program that is split along the other.
def partly(mesh):
    def inside(w, x):
        own = lax.ppermute(lax.all_gather(x, "data", tiled=True), "data", [(i, i) for i in range(4)])
        same = lax.psum_scatter(own, "data", scatter_dimension=0, tiled=True) / 4
        return lax.pmean(jnp.tanh(same @ w), "data") + lax.axis_index("data") * 0 + jnp.zeros((2, 32)).sum()

    return jax.shard_map(inside, mesh=mesh, in_specs=(P(), P("data")), out_specs=P(), axis_names={"data"}, check_vma=False)


for mesh in meshes():
    run = jax.jit(lambda w, x: partly(mesh)(w * 2, x) + 1, in_shardings=split(mesh, (cols, both)))
    found = np.asarray(run(w, x))
    want = np.tanh(x @ (w * 2)).reshape(4, 2, 32).mean(0) + 1
    np.testing.assert_allclose(found, want, rtol=1e-4, atol=1e-5)

# Arrays that say themselves how they are split, and a mesh whose shardings are part of types.
explicit = [jax.make_mesh((4, 2), ("data", "model"), devices=devices, axis_types=(jax.sharding.AxisType.Explicit,) * 2) for devices in (RIME, CPU)]
for mesh in explicit:
    a, b = jax.device_put(x, NamedSharding(mesh, rows)), jax.device_put(w, NamedSharding(mesh, cols))
    found = jax.jit(lambda a, b: jnp.sin(a @ b).sum(0))(a, b)
    assert found.sharding.spec == P("model"), found.sharding
    np.testing.assert_allclose(np.asarray(found), np.sin(x @ w).sum(0), rtol=1e-4, atol=1e-5)


# Gradients of parts of a batch that stay in shares, one for each device along an axis, until a loop has summed them.
def accumulated(w, batches):
    left = P(None, "model", unreduced={"data"})

    def turn(total, x):
        return total + jnp.dot(x.T, jnp.tanh(x @ w), out_sharding=left), None

    total, _ = lax.scan(turn, jax.sharding.reshard(jnp.zeros_like(w), left), batches)
    return total, jax.sharding.reshard(total, cols)


batches = normal((3, 8, 16)).astype(np.float32)
for mesh in explicit:
    with jax.set_mesh(mesh):
        shares, total = jax.jit(accumulated)(jax.device_put(w, cols), jax.device_put(batches, P(None, "data")))
        again = jax.jit(lambda shares: jax.sharding.reshard(shares + shares, cols))(shares)
    want = np.einsum("bix,biy->xy", batches, np.tanh(batches @ w))
    np.testing.assert_allclose(np.asarray(total), want, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(again), want * 2, rtol=1e-4, atol=1e-5)

# Rank-0 scalar loss partials with `unreduced={"data"}` stay separate per rank until resharded back to `P()`.
scalar_vec = np.arange(1, 9, dtype=np.float32)
scalar_meshes = [
    jax.make_mesh((2,), ("data",), devices=devices[:2], axis_types=(jax.sharding.AxisType.Explicit,))
    for devices in (RIME, CPU)
]
scalar_results = []
for mesh in scalar_meshes:
    with jax.set_mesh(mesh):
        xs = jax.device_put(scalar_vec, P("data"))

        @jax.jit
        def scalar_partial_and_reduced(v):
            raw = jnp.dot(v, v, out_sharding=P(unreduced={"data"}))
            partial = jax.sharding.reshard(raw, P(unreduced={"data"}))
            reduced = jax.sharding.reshard(partial, P())
            return partial, reduced

        partial, reduced = scalar_partial_and_reduced(xs)
        shards = [float(np.asarray(s.data)) for s in partial.addressable_shards]
        scalar_results.append((shards, float(np.asarray(reduced))))
        np.testing.assert_allclose(shards, [30.0, 174.0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(float(np.asarray(reduced)), 204.0, rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(scalar_results[0][0], scalar_results[1][0], rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(scalar_results[0][1], scalar_results[1][1], rtol=1e-5, atol=1e-5)

# Verify PJRT_Executable_GetCostAnalysis keeps scalar FLOPs + lightweight `rime.memory_plan_id`
# (without eagerly building/base64-encoding `rime.memory_plan`), while native
# `rime_pjrt_memory_plan_bytes` resolves identical compact binary `RMPL` plans across live
# compiled, cache-hit deserialized, compile-only (deserialized & direct topology), and zero-tensor
# executables.
import ctypes
from jax.experimental import serialize_executable, topologies

_plugin_lib = ctypes.CDLL(os.path.abspath(sys.argv[1]))
_plugin_lib.rime_pjrt_memory_plan_bytes.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]
_plugin_lib.rime_pjrt_memory_plan_bytes.restype = ctypes.c_bool
_plugin_lib.rime_pjrt_free_memory_plan_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
_plugin_lib.rime_pjrt_free_memory_plan_bytes.restype = None


def _fetch_plan_bytes(plan_id: str | bytes) -> bytes:
    raw_id = plan_id.encode("utf-8") if isinstance(plan_id, str) else plan_id
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    ok = _plugin_lib.rime_pjrt_memory_plan_bytes(raw_id, len(raw_id), ctypes.byref(out_ptr), ctypes.byref(out_len))
    assert ok, f"rime_pjrt_memory_plan_bytes missed live executable id {raw_id!r}"
    try:
        return ctypes.string_at(out_ptr, out_len.value) if out_len.value else b""
    finally:
        _plugin_lib.rime_pjrt_free_memory_plan_bytes(out_ptr, out_len)


sample_fn = jax.jit(lambda a: jnp.sin(a) + 1.0)
with jax.default_device(RIME[0]):
    live_arg = jax.device_put(x, RIME[0])
    live_compiled = sample_fn.lower(live_arg).compile()
    live_rt = live_compiled.runtime_executable()
    live_cost = live_rt.cost_analysis()
    assert "rime.memory_plan" not in live_cost
    live_id = live_cost["rime.memory_plan_id"]
    assert isinstance(live_id, str) and len(live_id) > 0
    live_report = _fetch_plan_bytes(live_id)
    assert live_report.startswith(b"RMPL\x02\x00\x00\x00")
    if live_rt.fingerprint is not None:
        assert _fetch_plan_bytes(live_rt.fingerprint) == live_report

    payload, in_tree, out_tree = serialize_executable.serialize(live_compiled)
    cached_compiled = serialize_executable.deserialize_and_load(
        payload, in_tree, out_tree, backend="rime_host", execution_devices=[RIME[0]]
    )
    cached_cost = cached_compiled.runtime_executable().cost_analysis()
    assert "rime.memory_plan" not in cached_cost
    assert cached_cost["rime.memory_plan_id"] != live_id
    assert _fetch_plan_bytes(cached_cost["rime.memory_plan_id"]) == live_report

    topo = topologies.TopologyDescription.deserialize(
        topologies.get_attached_topology("rime_host").serialize()
    )
    abstract = jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(topo.devices[0]))
    offline_compiled = sample_fn.lower(abstract).compile()
    offline_cost = offline_compiled.runtime_executable().cost_analysis()
    assert "rime.memory_plan" not in offline_cost
    assert _fetch_plan_bytes(offline_cost["rime.memory_plan_id"]) == live_report

    direct_topo = topologies.get_topology_desc("", platform="rime_host", num_devices=2)
    assert len(direct_topo.devices) == 2
    assert direct_topo.devices[0].client.runtime_type == "compile_only_runtime"
    direct_abstract = jax.ShapeDtypeStruct(
        x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(direct_topo.devices[0])
    )
    direct_compiled = sample_fn.lower(direct_abstract).compile()
    direct_cost = direct_compiled.runtime_executable().cost_analysis()
    assert "rime.memory_plan" not in direct_cost
    assert _fetch_plan_bytes(direct_cost["rime.memory_plan_id"]) == live_report

    empty_compiled = jax.jit(lambda: ()).lower().compile()
    empty_cost = empty_compiled.runtime_executable().cost_analysis()
    assert "rime.memory_plan" not in empty_cost
    empty_report = _fetch_plan_bytes(empty_cost["rime.memory_plan_id"])
    # Format 2, 0 strings, 0 temporary_bytes, 0 steps, 0 tensors, 0 loops.
    assert empty_report == b"RMPL" + (2).to_bytes(4, "little") + bytes(5)
    assert empty_cost["flops"] == 0.0 and empty_cost["hardware_flops"] == 0.0
    assert empty_cost["model_flops"] == 0.0 and empty_cost["bounded_flops"] == 0.0
    assert empty_cost["unsized_launches"] == 0.0

    # Verify cost_analysis() FLOPs keys across live, cache-hit deserialized, and compile-only
    # executables, including distinguishing remat (`jax.checkpoint`) `hardware_flops` vs `model_flops`.
    a_small = normal((8, 16)).astype(np.float32)
    w1_small = normal((16, 16)).astype(np.float32)
    w2_small = normal((16, 16)).astype(np.float32)

    def remat_loss(a, w1, w2):
        @jax.checkpoint
        def block(h):
            return jnp.tanh(h @ w1)
        return jnp.sum((block(a) @ w2) ** 2)

    remat_fn = jax.jit(jax.value_and_grad(remat_loss, argnums=(0, 1, 2)))
    live_remat = remat_fn.lower(
        jax.device_put(a_small, RIME[0]),
        jax.device_put(w1_small, RIME[0]),
        jax.device_put(w2_small, RIME[0]),
    ).compile()
    remat_cost = live_remat.runtime_executable().cost_analysis()
    dot_flops = 2.0 * 8 * 16 * 16
    assert remat_cost["flops"] == remat_cost["hardware_flops"] == 7.0 * dot_flops, remat_cost
    assert remat_cost["model_flops"] == 6.0 * dot_flops, remat_cost
    assert remat_cost["bounded_flops"] == 0.0 and remat_cost["unsized_launches"] == 0.0

    def _scalar_cost(cost: dict) -> dict:
        return {k: v for k, v in cost.items() if k != "rime.memory_plan_id"}

    remat_plan = _fetch_plan_bytes(remat_cost["rime.memory_plan_id"])
    r_payload, r_in, r_out = serialize_executable.serialize(live_remat)
    cached_remat = serialize_executable.deserialize_and_load(
        r_payload, r_in, r_out, backend="rime_host", execution_devices=[RIME[0]]
    )
    cached_remat_cost = cached_remat.runtime_executable().cost_analysis()
    assert _scalar_cost(cached_remat_cost) == _scalar_cost(remat_cost)
    assert _fetch_plan_bytes(cached_remat_cost["rime.memory_plan_id"]) == remat_plan

    sd = lambda arr: jax.ShapeDtypeStruct(
        arr.shape, arr.dtype, sharding=jax.sharding.SingleDeviceSharding(direct_topo.devices[0])
    )
    offline_remat = remat_fn.lower(sd(a_small), sd(w1_small), sd(w2_small)).compile()
    offline_remat_cost = offline_remat.runtime_executable().cost_analysis()
    assert _scalar_cost(offline_remat_cost) == _scalar_cost(remat_cost)
    assert _fetch_plan_bytes(offline_remat_cost["rime.memory_plan_id"]) == remat_plan

    # Verify Host `Op::While` (`lax.scan` over 3 layers) reports exact 3x FLOPs.
    ws_scan = normal((3, 16, 16)).astype(np.float32)
    scan_fn = jax.jit(lambda a, ws: lax.scan(lambda h, w: (h @ w, None), a, ws)[0])
    scan_cost = scan_fn.lower(
        jax.device_put(a_small, RIME[0]), jax.device_put(ws_scan, RIME[0])
    ).compile().runtime_executable().cost_analysis()
    assert scan_cost["flops"] == scan_cost["hardware_flops"] == 3.0 * dot_flops, scan_cost
    assert scan_cost["model_flops"] == 3.0 * dot_flops, scan_cost
    assert scan_cost["bounded_flops"] == 0.0 and scan_cost["unsized_launches"] == 0.0

print("JAX", jax.__version__, "ran on eight devices of", jax.devices("rime_host")[0].client.platform_version)
