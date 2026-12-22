"""Runs JAX programs on a GPU through the plugin, and compares with the same computed by NumPy.

    PJRT_NAMES_AND_LIBRARY_PATHS=rime_cuda:target/release/librime_pjrt_cuda.so python jax_client.py
"""

import os

os.environ["JAX_PLATFORMS"] = "rime_cuda"

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import mlir

# JAX asks for donation only on platforms that it knows by name.
mlir._platforms_with_donation.append("rime_cuda")

M, N, K = 128, 128, 1024
BF16 = jnp.bfloat16


def integers(seed, *shape):
    """Integers that BF16 holds and whose products F32 sums exactly."""
    return np.random.default_rng(seed).integers(-3, 4, shape).astype(BF16)


def product(a, b):
    return (a.astype(np.float32) @ b.astype(np.float32)).astype(BF16)


def rmsnorm(x):
    """`x` with rows of mean square 1, and what their mean squares were."""

    def define(x, **_):
        square = jnp.mean(x.astype(jnp.float32) ** 2, axis=-1) + 1e-6
        return (x * lax.rsqrt(square)[:, None]).astype(x.dtype), square

    return lax.composite(define, "rime.row_norm_fwd", version=1)(x, kind="rmsnorm", has_weight=False, eps=1e-6)


def normed(x):
    square = np.mean(x.astype(np.float64) ** 2, axis=-1) + 1e-6
    return x / np.sqrt(square)[:, None], square


def near(found, wanted, by=0.02):
    np.testing.assert_allclose(np.asarray(found).astype(np.float64), wanted, rtol=by, atol=by)


# Products are exact, by the columns of the second or its rows. One program runs on other arrays each time, before
# the times before have ended.
columns = jax.jit(jnp.dot)
rows = jax.jit(lambda a, b: lax.dot_general(a, b, (((1,), (1,)), ((), ()))))
right = integers(0, N, K)
for run, given in (columns, right.T.copy()), (rows, right):
    lefts = [integers(seed, M, K) for seed in range(1, 5)]
    found = [run(jax.device_put(left), jax.device_put(given)) for left in lefts]
    for left, result in zip(lefts, found, strict=True):
        assert result.dtype == BF16 and result.shape == (M, N)
        np.testing.assert_array_equal(np.asarray(result), product(left, right.T))


# What one operation makes, the next one reads.
@jax.jit
def layer(x, w):
    y, square = rmsnorm(x)
    return lax.dot_general(y, w, (((1,), (1,)), ((), ()))), square


x = np.random.default_rng(9).standard_normal((M, K)).astype(BF16)
result, square = layer(x, right)
y, wanted = normed(x)
near(square, wanted, 1e-5)
near(result, y @ right.T.astype(np.float64), 0.5)

# Kernels that differ only in what they add to the weight are not taken for one.
def chain(x, w, offset):
    def define(x, w, **_):
        scale = lax.rsqrt(jnp.mean(x.astype(jnp.float32) ** 2, axis=-1) + 1e-6)
        return (x * scale[:, None] * (w + int(offset))).astype(x.dtype)

    options = dict(reduce="rmsnorm", has_weight=True, weight_offset=offset, eps=1e-6)
    return lax.composite(define, "rime.row_chain", version=1)(x, w, **options)


without, offset = jax.jit(lambda x, w: (chain(x, w, False), chain(x, w, True)))(np.ones((M, K), BF16), np.zeros(K, BF16))
near(without, 0)
near(offset, 1)

# A donated argument's memory takes the result, and what a program is given stays what it was.
again = jax.jit(lambda x: rmsnorm(x)[0], donate_argnums=0)
kept = jax.device_put(x)
state = jax.device_put(x)
for _ in range(3):
    before, state = state, again(state)
    assert before.is_deleted()
near(state, y)
np.testing.assert_array_equal(np.asarray(kept), x)

# Rows that belong to no group are zero, whatever was in their memory: here that of the argument it takes over.
def grouped(x, w, offsets, *acc):
    def define(x, w, offsets, *acc, **_):
        row = jnp.arange(len(x))[:, None]
        member = (offsets[:-1] <= row) & (row < offsets[1:])
        return sum(acc, jnp.einsum("mg,mk,gnk->mn", member.astype(x.dtype), x, w))

    return lax.composite(define, "rime.grouped_gmm", version=1)(x, w, offsets, *acc, accumulate=bool(acc))


a, b, w = integers(5, 256, 128), integers(6, 128, 128), integers(7, 2, 128, 128) % 2
offsets = np.array([0, 64, 192], np.int32)
run = jax.jit(lambda d, b, w, offsets: grouped(jnp.dot(d, b), w, offsets), donate_argnums=0)
donated = jax.device_put(a)
found = np.asarray(run(donated, b, w, offsets)).astype(np.float32)
assert donated.is_deleted()
inner = product(a, b)
np.testing.assert_array_equal(found[:64], product(inner[:64], w[0].T).astype(np.float32))
np.testing.assert_array_equal(found[64:192], product(inner[64:192], w[1].T).astype(np.float32))
np.testing.assert_array_equal(found[192:], 0)
# Where the product is added to something, they are that.
acc = integers(8, 256, 128)
found = np.asarray(jax.jit(grouped)(a, w, offsets, acc)).astype(np.float32)
np.testing.assert_array_equal(found[192:], acc[192:].astype(np.float32))
wanted = (a[:64].astype(np.float32) @ w[0].T.astype(np.float32) + acc[:64].astype(np.float32)).astype(BF16)
np.testing.assert_array_equal(found[:64], wanted.astype(np.float32))

# What Rime has no kernel for is said by name, and leaves the device usable.
try:
    jax.jit(jnp.sin)(kept)
except jax.errors.JaxRuntimeError as error:
    assert "UNIMPLEMENTED" in str(error) and "sine of (128x1024xbf16)" in str(error), error
else:
    raise AssertionError("a sine was compiled")
near(rows(kept, right), x.astype(np.float64) @ right.T.astype(np.float64), 0.5)
print("JAX", jax.__version__, "ran on", jax.devices()[0].device_kind, "with", jax.devices()[0].client.platform_version)
