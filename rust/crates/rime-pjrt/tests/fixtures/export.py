"""Writes the programs that the tests read: python export.py [NAME...], with jax and jaxlib 0.12.2; those named, or all.

Each program is there in MLIR's generic text, and in the bytecode frontends hand a plugin, for three versions of
StableHLO: `mixed` leaves Shardy's attributes as they are, `plain` has them as strings.
"""

import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ["JAX_PLATFORMS"] = "cpu"

import io
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jax._src.lib import _jax, xla_client
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

HERE = pathlib.Path(__file__).parent
MESH = Mesh(np.array(jax.devices()).reshape(4, 2), ("data", "model"))


def f32(*shape):
    return jnp.zeros(shape, jnp.float32)


def bf16(*shape):
    return jnp.zeros(shape, jnp.bfloat16)


def split(*names):
    return NamedSharding(MESH, P(*names))


@jax.jit
def add_one(x):
    return x + 1


@jax.jit
def mlp(w1, b1, w2, x):
    return jnp.tanh(x @ w1 + b1) @ w2


@jax.jit
def loss_grad(w, x, y):
    return jax.value_and_grad(lambda w: jnp.mean((jax.nn.softmax(x @ w) - y) ** 2))(w)


@jax.jit
def composite(a, b):
    def dot(a, b, transpose_a=None, transpose_b=None):
        return jnp.dot(a, b)

    return lax.composite(dot, "rime.gemm_bf16_leaf", version=1)(a, b, transpose_a=False, transpose_b=False)


@jax.jit
def shapes(x, i):
    y = lax.dynamic_slice(x, (i, 0), (2, 3))
    z = jnp.pad(jnp.concatenate([y, y[::-1]], 0), ((1, 0), (0, 2)), constant_values=7.0)
    integers = jnp.where(x > 0, x, -x).astype(jnp.int32)
    return z.T.reshape(-1)[1:20:3], jnp.argmax(x, axis=1), integers, lax.dynamic_update_slice(x, y, (0, i))


@jax.jit
def loop(x):
    return lax.fori_loop(0, 5, lambda i, c: c * 2 + i, x)


@jax.jit
def rnd(key):
    return jax.random.uniform(key, (4,))


@jax.jit
def consts(x):
    scaled = x * jnp.array([[1.0, 2.0], [3.0, 4.0]], jnp.float32) + jnp.float32(np.inf)
    return scaled, jnp.array([True, False, True]), jnp.arange(6, dtype=jnp.int8)


OFFLOADED = jax.checkpoint_policies.save_and_offload_only_these_names(
    names_which_can_be_saved=(), names_which_can_be_offloaded=("kept",), offload_src="device", offload_dst="pinned_host"
)


@jax.jit
def offload(ws, x):
    """The gradient of a scan whose turns offload what they keep for the way back to the host's memory."""

    def layer(x, w):
        kept = checkpoint_name(jnp.tanh(x @ w), "kept")
        return jnp.sin(kept @ w), None

    turn = jax.checkpoint(layer, policy=OFFLOADED)
    return jax.grad(lambda ws: lax.scan(turn, x, ws)[0].sum())(ws)


@jax.jit
def quantized(w, x):
    """Weights of 8-bit floats held as they are where Shardy says so, then widened for a product."""
    return x @ lax.with_sharding_constraint(w, split(None, None)).astype(jnp.float32)


sharded = jax.jit(
    lambda x, w: lax.with_sharding_constraint(x @ w, split("data", None)),
    in_shardings=(split("data", None), split(None, "model")),
    out_shardings=split("data", None),
)
manual = jax.jit(jax.shard_map(lambda x: lax.psum(x * 2, "data"), mesh=MESH, in_specs=P("data"), out_specs=P()))

PROGRAMS = {
    "add_one": (add_one, f32(3)),
    "composite": (composite, bf16(16, 19), bf16(19, 32)),
    "consts": (consts, f32(2, 2)),
    "loop": (loop, jnp.int32(3)),
    "loss_grad": (loss_grad, f32(4, 3), f32(5, 4), f32(5, 3)),
    "manual": (manual, f32(8, 4)),
    "mlp": (mlp, f32(4, 8), f32(8), f32(8, 2), f32(5, 4)),
    "offload": (offload, f32(4, 16, 16), f32(8, 16)),
    "quantized": (quantized, jnp.zeros((16, 8), jnp.float8_e4m3fn), f32(4, 16)),
    "rnd": (rnd, jax.random.PRNGKey(0)),
    "shapes": (shapes, f32(4, 5), jnp.int32(1)),
    "sharded": (sharded, f32(8, 16), f32(16, 4)),
}

# Lowered for the platforms that have the memories they name; others for the host's.
PLATFORMS = {"offload": ("cuda",)}

for name, (function, *args) in PROGRAMS.items():
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    module = function.trace(*args).lower(lowering_platforms=PLATFORMS.get(name)).compiler_ir("stablehlo")
    text = module.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)
    (HERE / f"{name}.generic.mlir").write_text(text)
    own = io.BytesIO()
    module.operation.write_bytecode(own)
    for version in ("1.27.3", "1.13.0", "1.9.0"):
        for form in ("mixed", "plain"):
            code = _jax.mlir.serialize_portable_artifact(own.getvalue(), version, form == "mixed")
            (HERE / f"{name}.{version}.{form}.mlirbc").write_bytes(code)

options = xla_client.CompileOptions()
options.num_replicas = options.num_partitions = 1
(HERE / "compile_options.pb").write_bytes(options.SerializeAsString())
