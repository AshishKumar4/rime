"""Runs JAX programs on the plugin and on XLA's CPU backend, and compares.

    PJRT_NAMES_AND_LIBRARY_PATHS=rime_host:target/release/librime_pjrt_host.so python jax_client.py
"""

import os

os.environ["JAX_PLATFORMS"] = "rime_host,cpu"

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import mlir
from programs import PROGRAMS

# JAX asks for donation only on platforms that it knows by name.
mlir._platforms_with_donation.append("rime_host")

RIME, CPU = jax.devices("rime_host")[0], jax.devices("cpu")[0]


def same(function, *args, donate=()):
    """Checks that `function` of `args` is the same on both, to the last few bits."""
    compiled = jax.jit(function, donate_argnums=donate)
    found, wanted = (compiled(*jax.device_put(args, device)) for device in (RIME, CPU))
    assert jax.tree.structure(found) == jax.tree.structure(wanted)
    for a, b in zip(jax.tree.leaves(found), jax.tree.leaves(wanted), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and a.devices() == {RIME}, (a, b)
        a, b = np.asarray(a), np.asarray(b)
        if jnp.issubdtype(a.dtype, jnp.inexact):
            wide = np.complex128 if np.iscomplexobj(a) else np.float64
            a, b, precision = a.astype(wide), b.astype(wide), float(jnp.finfo(a.dtype).eps)
            np.testing.assert_allclose(a, b, rtol=64 * precision, atol=64 * precision)
        else:
            np.testing.assert_array_equal(a, b)


def normal(seed, *shape, dtype=np.float32):
    return jnp.asarray(np.random.default_rng(seed).standard_normal(shape), dtype)


def step(weights, momentum, x, y):
    """One step of training a small transformer block with momentum."""

    def loss(weights):
        q, k, v, up, down = weights
        scores = jnp.einsum("bqd,bkd->bqk", x @ q, x @ k) / np.sqrt(q.shape[1])
        mask = jnp.tril(jnp.ones((x.shape[1],) * 2, bool))
        h = x + jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1) @ (x @ v)
        h = h * lax.rsqrt(jnp.mean(h**2, axis=-1, keepdims=True) + 1e-6)
        h = h + (jax.nn.silu(h @ up)) @ down
        return jnp.mean((h - y) ** 2)

    value, gradient = jax.value_and_grad(loss)(weights)
    momentum = jax.tree.map(lambda m, g: 0.9 * m + g, momentum, gradient)
    return value, jax.tree.map(lambda w, m: w - 0.1 * m, weights, momentum), momentum


x = normal(0, 5, 7)
same(lambda x: x + 1, x)
same(lambda x: (x.sum(0), x.max(1), jnp.argmin(x, 1), x.T.reshape(5, -1)[::-1]), x)
same(lambda x: (jnp.exp(x), jnp.log1p(x**2), jnp.tanh(x), jnp.sin(x), jnp.floor(x), jnp.sign(x), jnp.arctan2(x, x + 1)), x)
same(lambda x: (x.astype(jnp.int8), x.astype(jnp.float16) * 3, x > 0, (x * 10).astype(jnp.uint8) >> 1), x)
same(lambda x, y: jnp.dot(x, y), normal(1, 33, 17, dtype=jnp.bfloat16), normal(2, 17, 9, dtype=jnp.bfloat16))
same(lambda x: jnp.einsum("abc,dbc->bad", x, x[:2]), normal(3, 4, 5, 6))
same(lambda x: jnp.pad(x, ((1, 2), (0, 3)), constant_values=2), x)
same(lambda z: (z * z, jnp.abs(z), z.real, jnp.conj(z) + 1), normal(4, 6) + 1j * normal(5, 6))
# A type of complex numbers may be written before the type of its parts, as where JAX makes them of truths one by one.
np.testing.assert_array_equal(np.asarray(jnp.eye(3, dtype=jnp.complex64)), np.eye(3))
same(lambda key: (jax.random.normal(key, (11,)), jax.random.randint(jax.random.split(key)[0], (5,), -9, 9)), jax.random.key_data(jax.random.key(3)))
same(lambda x, n: lax.while_loop(lambda s: s[0] < n, lambda s: (s[0] + 1, jnp.sin(s[1]) + x), (0, x)), x, 9)
same(lambda x: lax.scan(lambda c, row: (c + row, c * row), jnp.zeros(7), x), x)
same(lambda x, i: lax.switch(i, [lambda: x.sum(), lambda: x.max(), lambda: x[0, 0]]), x, 1)
same(lambda x: lax.cond(x.sum() > 0, lambda: x * 2, lambda: x - 1), x)
same(lambda x, i: lax.dynamic_update_slice(x, lax.dynamic_slice(x, (i, 1), (2, 3)) * 2, (0, i)), x, 2)
some = np.array([[2, 0, -1], [1, 9, 2]])
same(lambda x, i: (x[i], x[:, i], x[i, i], jnp.take(x, i, axis=0, mode="clip")), x, some)
same(lambda x: jnp.take_along_axis(x, (x * 9).astype(jnp.int32) % 7, 1), x)
same(jax.vmap(lambda x, i: (x[i], lax.dynamic_slice(x, (i,), (2,)))), x, np.array([0, 6, 3, 9, 1], np.uint8))

for function, *args in PROGRAMS:
    same(function, *args)

# Transforms of a prime length too long for its matrix, whose errors are of the size of their largest elements.
rng = np.random.default_rng(83)
z = (rng.standard_normal((5, 7, 6)) + 1j * rng.standard_normal((5, 7, 6))).astype(np.complex64)
for transform in lambda z: jnp.fft.fft(jnp.resize(z, (2, 1031))), lambda z: jnp.fft.irfft(jnp.resize(z, (516,)), n=1031):
    found, wanted = (np.asarray(jax.jit(transform)(jax.device_put(z, device))) for device in (RIME, CPU))
    np.testing.assert_allclose(found, wanted, rtol=0, atol=64 * float(jnp.finfo(np.float32).eps) * np.abs(wanted).max())

shapes = [(16, 8), (16, 8), (16, 16), (16, 32), (32, 16)]
weights = [normal(10 + i, *shape) / 4 for i, shape in enumerate(shapes)]
zeros = [jnp.zeros_like(w) for w in weights]
batch = normal(20, 2, 6, 16), normal(21, 2, 6, 16)
same(step, weights, zeros, *batch)

# Taking over the memory of what a step no longer needs changes nothing, and is not mistaken for something else.
run = jax.jit(step, donate_argnums=(0, 1))
start = jax.tree.map(np.asarray, (weights, zeros))
state = {}
for device in (RIME, CPU):
    state[device] = tuple(jax.device_put(start, device))
    for _ in range(5):
        before = state[device]
        value, *after = run(*before, *jax.device_put(batch, device))
        state[device] = tuple(after)
    assert all(leaf.is_deleted() for leaf in jax.tree.leaves(before))
    state[device] = (value, *state[device])
for a, b in zip(jax.tree.leaves(state[RIME]), jax.tree.leaves(state[CPU]), strict=True):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5)

# What Rime does not have is said by name, and leaves the client usable.
try:
    jax.jit(lax.linalg.cholesky)(jax.device_put(np.eye(3, dtype=np.complex64), RIME))
except jax.errors.JaxRuntimeError as error:
    assert "UNIMPLEMENTED" in str(error) and "stablehlo.cholesky" in str(error), error
else:
    raise AssertionError("a Cholesky decomposition was compiled")
assert float(jax.jit(jnp.sum)(jax.device_put(jnp.ones(3), RIME))) == 3

analysis = jax.jit(lambda x: x @ x.T).lower(jax.device_put(x, RIME)).compile()
assert analysis.memory_analysis().argument_size_in_bytes == x.nbytes
print("JAX", jax.__version__, "ran on", RIME.client.platform_version)
