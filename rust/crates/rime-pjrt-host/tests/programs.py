"""Programs that every client runs, each with what it is given: those that order, scatter, and draw random numbers, and
those with windows. A client compares what they come to with XLA's own.
"""

import jax
import jax.scipy.linalg
import jax.numpy as jnp
import numpy as np
from jax import lax


def normal(seed, *shape, dtype=np.float32):
    return np.random.default_rng(seed).standard_normal(shape).astype(dtype)


def ordered(x, y):
    """`x` has what is no number, no end, or zero of either sign, and `y` many that are alike."""
    pairs = lax.sort((y, jnp.arange(y.size).reshape(y.shape)), num_keys=1, is_stable=True)
    first = [lax.top_k(x, 3), lax.top_k(y, 5), lax.top_k(x, 1), lax.top_k(y, y.shape[-1]), jnp.sort(x)[:, :6]]
    return [jnp.sort(x), jnp.sort(x, 0), -jnp.sort(-y), jnp.argsort(y), jnp.argsort(y, 0), pairs, *first, jnp.median(y, 1)]


def long(keys, x):
    """Lines of more elements than are sorted at once."""
    return [jnp.sort(x), jnp.argsort(keys, 0), jnp.argsort(-x.T, 0)]


def long_firsts(keys, x):
    return [lax.top_k(x, 50), lax.top_k(x, 3000)[1]]


def long_along(keys, x):
    """Long lines, with what goes along with them."""
    return lax.sort((keys, x, x * 2, jnp.arange(keys.size).reshape(keys.shape)), num_keys=1, is_stable=True)


def long_pairs(keys, x):
    """Long lines in the order of two keys."""
    return lax.sort((keys, x, jnp.arange(keys.size).reshape(keys.shape)), num_keys=2)


def ordered_integers(x):
    return jnp.sort(x), lax.top_k(x, 4), jnp.argsort(-x)


def divided(x, y):
    """What is left of `x` after whole numbers of `y`."""
    return [x % y, jnp.fmod(x, y), jnp.fmod(x * 1000, y), x % 0.25, jnp.fmod(x[0], jnp.array([0, jnp.inf, jnp.nan, -1e-3], x.dtype))]


def scattered(x, i, u):
    """Rows and elements that go where `i` says, some of them to one place and some to none."""
    ways = [x.at[i].add(u), x.at[i].max(u), x.at[i].min(u), x.at[i].mul(u), x.at[:, i[0]].add(u[0, :, : x.shape[0]].T)]
    some = [x.at[i[0], i[1]].add(u[0, :, 0]), x.at[jnp.array([4, 0, 40])].set(u[0, :3]), x.at[2, 3].set(7), x.at[1:3].add(1)]
    # Slices of two rows, one of which would have its second outside.
    slices = lax.ScatterDimensionNumbers((0, 1), (), (0,))
    last = lax.scatter_add(x, jnp.array([x.shape[0] - 1]), u[0, :2], slices, mode="drop")
    return [*ways, *some, last, lax.scatter_add(x, jnp.array([1]), u[0, :2], slices, mode="drop")]


def counted(i, x):
    """How often each number is there, sums of parts, and the gradient of what is looked up."""
    looked = jax.grad(lambda x: (x[i] ** 2).sum())(x)
    sums = jax.ops.segment_sum(x[:, 0], jnp.arange(x.shape[0]) // 2, 3)
    mask = jnp.zeros(x.shape, bool).at[i].set(True)
    return [jnp.bincount(i.ravel(), length=9), looked, sums, mask, jnp.nonzero(x[0] > 0, size=5)[0]]


def windows(x):
    pools = [lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 3), (1, 1, 2), "SAME")]
    pools += [lax.reduce_window(x, 0.0, lax.add, (1, 3, 3), (1, 2, 1), "VALID", window_dilation=(1, 1, 2))]
    pools += [jax.grad(lambda x: lax.reduce_window(x, 0.0, lax.add, (1, 2, 2), (1, 2, 2), "SAME").var())(x)]
    return [*pools, jnp.cumsum(x, 1), jnp.cumsum(x, 2)[:, ::-1], lax.cummax(x, 2), lax.cumsum(x, 0, reverse=True)]


def pooled(x):
    """What the largest of each window, or the smallest, is worth to the elements it could have been."""
    def pool(x, start, by, size, stride, edges):
        return (lax.reduce_window(x, start, by, size, stride, edges) * jnp.pi).var()

    ways = [(-jnp.inf, lax.max, (1, 2, 2), (1, 2, 2), "VALID"), (-jnp.inf, lax.max, (1, 3, 2), (1, 1, 3), "SAME")]
    ways += [(jnp.inf, lax.min, (2, 3, 1), (1, 2, 2), ((1, 0), (2, 2), (0, 0)))]
    return [jax.grad(pool)(x, *way) for way in ways]


def narrowed(x):
    """Floats of fewer digits, and what is kept for the way back, which JAX says has no more than its type."""
    cut = [lax.reduce_precision(x, *bits) for bits in ((5, 10), (8, 7), (4, 3), (11, 52), (3, 0), (8, 2), (5, 23))]
    cut = [jnp.where(jnp.isnan(cut), 0, cut.view(f"u{x.dtype.itemsize}")) for cut in cut]

    def layer(x, w):
        return jnp.tanh(x @ w) + x

    saved = jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    kept = jax.checkpoint(lambda x, w: layer(layer(x, w), w.T), policy=saved)
    x = jnp.tanh(jnp.nan_to_num(x, posinf=1, neginf=-1).astype(jnp.float32)) / 2
    looped = lambda x: lax.scan(lambda x, w: (kept(x, w), None), x, jnp.stack([x.T @ x, x.T @ x * 2]))[0]
    return cut, jax.grad(lambda x: (kept(x, x.T @ x) ** 2).mean())(x), jax.grad(lambda x: jax.remat(looped)(x).var())(x)


def factored(x, b):
    """Matrices that are positive definite, their factors, and what solves with them, from either side and turned over."""
    eye = jnp.eye(x.shape[-1], dtype=x.dtype)
    a = x @ jnp.swapaxes(x, -1, -2) + x.shape[-1] * eye
    low = jnp.linalg.cholesky(a)
    solve = jax.scipy.linalg.solve_triangular
    up = jnp.swapaxes(low, -1, -2)
    return [
        low,
        lax.linalg.cholesky(a, symmetrize_input=False),
        solve(low, b, lower=True),
        solve(low, b, lower=True, trans=1),
        solve(up, b, lower=False, unit_diagonal=True),
        jax.scipy.linalg.cho_solve((low, True), b),
        lax.linalg.triangular_solve(low, jnp.swapaxes(b, -1, -2), left_side=False, lower=True),
        jax.grad(lambda x: jnp.linalg.cholesky(x @ jnp.swapaxes(x, -1, -2) + 5 * eye).sum())(x),
        # What lies on the other side of the diagonal, or on it where it is all ones, is not read, though no number.
        lax.linalg.cholesky(jnp.where(jnp.triu(eye + 1, 1) > 0, jnp.nan, a), symmetrize_input=False),
        solve(jnp.where(jnp.tril(eye + 1, -1) > 0, low, jnp.nan), b, lower=True, unit_diagonal=True),
        solve(jnp.where(jnp.tril(eye + 1, -1) > 0, jnp.nan, up), b, lower=False),
    ]


def turned(z, w):
    """Complex numbers, which a device without them computes of their parts."""
    real = jnp.real(w).astype(jnp.int32)
    matrix = z @ z.conj().T + jnp.eye(z.shape[0], dtype=z.dtype)
    lower = jnp.linalg.cholesky(matrix)
    return [z * w, z / w, z - w, -z, jnp.abs(z), z.real, z.imag, jnp.conj(z) + 1, jnp.exp(z), jnp.log(w), z == w, z != z,
            z @ w.T, z.sum(0), lax.complex(z.real, w.imag), real.astype(z.dtype), jnp.where(z.real > 0, z, w)[::-1].T,
            lower, jax.scipy.linalg.cho_solve((lower, True), w), jnp.linalg.qr(z.T)]


def widened(a, b):
    """Products of narrower types summed in a wider one, as JAX asks for them."""
    pairs = [(jnp.bfloat16, jnp.float32), (jnp.float16, jnp.float32), (jnp.int8, jnp.int32), (jnp.uint8, jnp.int32)]
    return [lax.dot(a.astype(of), b.astype(of), preferred_element_type=to) for of, to in pairs]


def transformed(x):
    """Discrete Fourier transforms, of lengths odd and even, and of real numbers."""
    z = x + 1j * x[::-1]
    fft = jnp.fft
    return [fft.fft(z), fft.ifft(z, axis=-2), fft.rfft(x), fft.irfft(fft.rfft(x)), fft.irfft(z, n=9), fft.fft2(z),
            fft.rfftn(x), fft.irfftn(z, s=(5, 6)), jax.grad(lambda x: jnp.abs(fft.rfft(x)).sum())(x),
            fft.ifft(jnp.resize(z, (3, 210)))]


def anchored(x):
    """What JAX keeps for the way back of floats of eight bits: as many bits as they have, which is the floats themselves."""
    return lax.reduce_precision(x, jnp.finfo(x.dtype).nexp, jnp.finfo(x.dtype).nmant)


def convolved(x, w):
    """Images `x` of 4 features, and a kernel of 3 by 3 for 4 that go in and 8 that come out."""
    names = lax.conv_dimension_numbers(x.shape, w.shape, ("NHWC", "HWIO", "NHWC"))
    conv = lambda x, w, *args, **more: lax.conv_general_dilated(x, w, *args, dimension_numbers=names, **more)
    results = [conv(x, w, (1, 1), "SAME"), conv(x, w, (2, 1), [(1, 0), (2, 2)], rhs_dilation=(1, 2)), conv(x, w, (1, 1), "VALID")]
    results += [conv(x, w, (1, 1), [(1, 1), (2, 0)], lhs_dilation=(2, 2)), conv(x, w[:, :, :2], (1, 1), "SAME", feature_group_count=2)]
    results += [conv(x, w[:, :, :1], (1, 1), "SAME", feature_group_count=4)]
    return results, jax.grad(lambda x, w: (conv(x, w, (2, 2), "SAME") ** 2).sum(), (0, 1))(x, w)


def drawn(seed):
    """Random numbers by JAX's own generator and by those that are operations."""
    results = []
    for kind in "threefry2x32", "rbg", "unsafe_rbg":
        key, other = jax.random.split(jax.random.key(seed, impl=kind))
        results += [jax.random.uniform(key, (3, 5)), jax.random.normal(other, (7,)), jax.random.randint(key, (4, 2), -5, 9)]
        results += [jax.random.permutation(other, 9), jax.random.categorical(key, jnp.log(jnp.arange(1.0, 6.0)), shape=(6,))]
    for algorithm in lax.RandomAlgorithm.RNG_PHILOX, lax.RandomAlgorithm.RNG_THREE_FRY:
        for dtype, shape in (np.uint32, (3, 5)), (np.uint32, (4, 3)), (np.uint8, (7,)), (np.uint16, ()):
            state = jnp.array([seed, 1, 2**32 - 2, 2**32 - 1], np.uint32)
            results += lax.rng_bit_generator(state, shape, dtype, algorithm=algorithm)
    return results


ends = normal(60, 5, 13)
ends[0, :6] = np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0
# Down to what is too small to be normal, and up to the ends of each type.
tails = (normal(74, 6, 8) * 2.0 ** np.random.default_rng(75).integers(-28, 18, (6, 8))).astype(np.float32)
tails[0] = np.nan, np.inf, -np.inf, 0.0, -0.0, 65519.0, 65520.0, 6e-5
alike = np.random.default_rng(61).integers(-4, 5, (6, 33))
places = np.array([[2, 0, 2, 5], [1, 9, -1, 1]])

PROGRAMS = [
    *[(ordered, ends.astype(dtype), alike.astype(dtype)) for dtype in (np.float32, np.float16, jnp.bfloat16)],
    *[(ordered_integers, alike.astype(dtype)) for dtype in (np.int32, np.int8)],
    *[(scattered, normal(62, 6, 8, dtype=dtype), places, normal(63, 2, 4, 8, dtype=dtype)) for dtype in (np.float32, np.float16)],
    *[(scattered, alike[:, :8].astype(dtype), places, alike[:2].reshape(2, 33)[:, :32].reshape(2, 4, 8).astype(dtype))
      for dtype in (np.int32, np.int8, np.uint8)],
    *[(line, np.random.default_rng(68).integers(0, 300, (2, 9000)), normal(69, 2, 9000))
      for line in (long, long_firsts, long_along, long_pairs)],
    *[(divided, normal(70, 5, 4, dtype=dtype) * 9, normal(71, 5, 4, dtype=dtype)) for dtype in (np.float32, np.float16)],
    (counted, places, normal(64, 6, 7)),
    (windows, normal(65, 3, 7, 9)),
    (pooled, normal(72, 3, 7, 9)),
    (pooled, np.random.default_rng(73).integers(-2, 3, (3, 7, 9)).astype(np.float32)),
    *[(narrowed, tails.astype(dtype)) for dtype in (np.float32, np.float16, jnp.bfloat16)],
    *[(anchored, tails.astype(dtype)) for dtype in (jnp.float8_e4m3fn, jnp.float8_e4m3fnuz, jnp.float8_e5m2fnuz)],
    (factored, normal(76, 3, 5, 5), normal(77, 3, 5, 4)),
    (widened, alike[:, :8] + 4, alike[:, 8:16].T * 3),
    (transformed, normal(82, 5, 7, 6)),
    (turned, normal(78, 4, 6) + 1j * normal(79, 4, 6), normal(80, 4, 6) * 3 + 1j * normal(81, 4, 6)),
    (convolved, normal(66, 2, 7, 6, 4), normal(67, 3, 3, 4, 8)),
    (drawn, np.uint32(7)),
]
