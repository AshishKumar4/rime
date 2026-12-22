"""Runs programs on eight devices through the plugin and on as many of XLA's CPU backend, and compares.

    python jax_shard_map.py target/release/librime_pjrt_host.so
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
        assert [shard.index for shard in a.addressable_shards] == [shard.index for shard in c.addressable_shards]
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

# What takes a partitioner says so by name.
mesh = meshes()[0]
split = jax.jit(jnp.dot, in_shardings=(NamedSharding(mesh, rows), NamedSharding(mesh, P(None, "model"))))
try:
    split(x, x.T)
except jax.errors.JaxRuntimeError as error:
    assert "UNIMPLEMENTED" in str(error) and "outside `shard_map`" in str(error), error
else:
    raise AssertionError("a product of parts was compiled")
print("JAX", jax.__version__, "ran on eight devices of", jax.devices("rime_host")[0].client.platform_version)
