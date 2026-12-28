"""Runs JAX programs on a GPU through the plugin, and compares with the same computed by NumPy, or by JAX on the CPU.

    PJRT_NAMES_AND_LIBRARY_PATHS=rime_cuda:target/release/librime_pjrt_cuda.so python jax_client.py

By default, fans out independent test groups across isolated core-pinned worker processes so all
available CPU cores emulate concurrently (and each group's device memory and kernel handles stay
deterministic under `NVGPU_LEAN_LAUNCH_CACHE`). Pass `--group <name>` to run one group in-process
or `--serial` to run every group sequentially in one process.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

GROUP_NAMES = (
    "gemm_and_composites",
    "core_and_train",
    "programs_even",
    "programs_odd_and_scans",
)


def _run_parallel() -> int:
    t0 = time.monotonic()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    base_cache = os.environ.get("NVGPU_LEAN_LAUNCH_CACHE", "").strip()
    base_read = os.environ.get("NVGPU_LEAN_LAUNCH_CACHE_READ", "").strip()

    procs: list[tuple[str, subprocess.Popen[str], float]] = []
    for idx, group in enumerate(GROUP_NAMES):
        env = dict(os.environ)
        env.setdefault("NVGPU_LEAN_WORKERS", "1")
        if base_cache:
            group_cache = Path(base_cache) / group
            group_cache.mkdir(parents=True, exist_ok=True)
            env["NVGPU_LEAN_LAUNCH_CACHE"] = str(group_cache)
        if base_read:
            env["NVGPU_LEAN_LAUNCH_CACHE_READ"] = ":".join(
                str(Path(d) / group) for d in base_read.split(":") if d
            )
        preexec = None
        if len(cpus) >= len(GROUP_NAMES):
            target_cpu = cpus[idx]

            def _pin(cpu: int = target_cpu) -> None:
                os.sched_setaffinity(0, {cpu})

            preexec = _pin
        cmd = [sys.executable, str(Path(__file__).resolve()), "--group", group]
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=preexec,
        )
        procs.append((group, proc, time.monotonic()))

    failed: list[str] = []
    for group, proc, started in procs:
        out, _ = proc.communicate()
        elapsed = time.monotonic() - started
        print(f"=== jax_client group {group} (exit {proc.returncode}, {elapsed:.1f}s) ===", flush=True)
        if out:
            print(out.rstrip(), flush=True)
        if proc.returncode != 0:
            failed.append(f"{group} (exit {proc.returncode})")

    total = time.monotonic() - t0
    if failed:
        print(f"jax_client FAILED after {total:.1f}s: {', '.join(failed)}", file=sys.stderr, flush=True)
        return 1
    print(f"jax_client OK ({len(GROUP_NAMES)} parallel groups in {total:.1f}s)", flush=True)
    return 0


def _run_groups(selected: list[str]) -> int:
    os.environ["JAX_PLATFORMS"] = "rime_cuda,cpu"
    sys.path.append(os.path.join(os.path.dirname(__file__), "../../rime-pjrt-host/tests"))

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax
    from programs import PROGRAMS

    M, N, K = 128, 128, 1024
    BF16 = jnp.bfloat16
    CPU = jax.devices("cpu")[0]

    def integers(seed, *shape):
        """Integers that BF16 holds and whose products F32 sums exactly."""
        return np.random.default_rng(seed).integers(-3, 4, shape).astype(BF16)

    def normal(seed, *shape, dtype=np.float32):
        return np.random.default_rng(seed).standard_normal(shape).astype(dtype)

    def product(a, b):
        return (a.astype(np.float32) @ b.astype(np.float32)).astype(a.dtype)

    def rmsnorm(x):
        """`x` with rows of mean square 1, and what their mean squares were."""

        def define(x, **_):
            square = jnp.mean(x.astype(jnp.float32) ** 2, axis=-1) + 1e-6
            return (x * lax.rsqrt(square)[:, None]).astype(x.dtype), square

        return lax.composite(define, "rime.row_norm_fwd", version=1)(
            x, kind="rmsnorm", has_weight=False, eps=1e-6
        )

    def normed(x):
        square = np.mean(x.astype(np.float64) ** 2, axis=-1) + 1e-6
        return x / np.sqrt(square)[:, None], square

    def near(found, wanted, by=0.02):
        np.testing.assert_allclose(np.asarray(found).astype(np.float64), wanted, rtol=by, atol=by)

    def same(function, *args, by=1e-5):
        """Runs `function` on the GPU and on the CPU, and returns what the GPU computed."""
        found = jax.jit(function)(*args)
        with jax.default_device(CPU):
            wanted = jax.jit(function)(*args)
        for nth, (one, other) in enumerate(zip(jax.tree.leaves(found), jax.tree.leaves(wanted), strict=True)):
            assert (one.dtype, one.shape) == (other.dtype, other.shape)
            assert next(iter(one.devices())).platform != "cpu"
            one, other = np.asarray(one), np.asarray(other)
            if other.dtype == bool or np.issubdtype(other.dtype, np.integer):
                np.testing.assert_array_equal(one, other, f"result {nth}")
            else:
                scale = by if other.dtype != BF16 and other.dtype != np.float16 else 0.01
                wide = np.complex128 if np.iscomplexobj(other) else np.float64
                np.testing.assert_allclose(
                    one.astype(wide), other.astype(wide), rtol=scale, atol=scale, err_msg=f"result {nth}"
                )
        return found

    def timed(label, fn):
        t0 = time.monotonic()
        fn()
        print(f"  [{label}] {time.monotonic() - t0:.2f}s", flush=True)

    def run_gemm_and_composites():
        # A preview runs its own executable on the device calling the host.
        device = jax.devices("rime_cuda")[0]
        paint = jax.jit(lambda image: image * 3 + 1)

        def preview(image):
            uploaded = jax.device_put(np.asarray(image), device)
            return np.asarray(paint(uploaded))

        @jax.jit
        def with_preview(image):
            saved = image + 4
            painted = jax.experimental.io_callback(preview, image, saved)
            return saved + painted

        def step_preview():
            for seed in (1, 2):
                image = np.arange(16, dtype=np.int32).reshape(4, 4) * seed
                np.testing.assert_array_equal(np.asarray(with_preview(image)), 4 * (image + 4) + 1)

        timed("with_preview", step_preview)

        # Packed block weights have their even depths in the low nibble. Converting back after scaling
        # checks the device's rounding as well as the order of the two halves.
        @jax.jit
        def block_values(packed, scales):
            values = lax.bitcast_convert_type(packed, jnp.float4_e2m1fn).astype(BF16)
            scaled = values * scales[:, None, None]
            return values.reshape(packed.shape[0], -1), lax.bitcast_convert_type(
                scaled.astype(jnp.float4_e2m1fn), jnp.uint8
            )

        def step_block_values():
            packed = np.arange(256, dtype=np.uint8).reshape(16, 16)
            scales = np.tile(np.array([0.5, 1.0, 1.25, -1.0], dtype=BF16), 4)
            codes = np.stack((packed & 15, packed >> 4), axis=-1)
            values = codes.view(jnp.float4_e2m1fn).astype(BF16)
            scaled = (values * scales[:, None, None]).astype(jnp.float4_e2m1fn).view(np.uint8)
            decoded, encoded = block_values(packed, scales)
            np.testing.assert_array_equal(np.asarray(decoded), values.reshape(16, 32))
            np.testing.assert_array_equal(np.asarray(encoded), scaled[..., 0] | (scaled[..., 1] << 4))

        timed("block_values", step_block_values)

        right = integers(0, N, K)

        def step_exact_gemms():
            # Products are exact, by the columns of the second or its rows. One program runs on other arrays
            # each time, before the times before have ended.
            columns = jax.jit(jnp.dot)
            rows = jax.jit(lambda a, b: lax.dot_general(a, b, (((1,), (1,)), ((), ()))))
            for dtype in BF16, np.float16:
                other = right.astype(dtype)
                for run, given in (columns, other.T.copy()), (rows, other):
                    lefts = [integers(seed, M, K).astype(dtype) for seed in range(1, 5)]
                    found = [run(jax.device_put(left), jax.device_put(given)) for left in lefts]
                    for left, result in zip(lefts, found, strict=True):
                        assert result.dtype == dtype and result.shape == (M, N)
                        np.testing.assert_array_equal(np.asarray(result), product(left, other.T))

        timed("exact_gemms", step_exact_gemms)

        def step_dot_presets():
            # Products of floats of 16 bits are summed in floats of 32, and those of 32 bits in TF32 where
            # their precision is no more than HIGH or their algorithm says so: of these integers, exactly.
            # Batches of products are exact too, whichever way the second has its columns.
            DOTS = lax.DotAlgorithmPreset
            sixteen = integers(10, 2, M, K), integers(11, 2, K, N)
            wanted = sixteen[0].astype(np.float64) @ sixteen[1].astype(np.float64)
            for precision in None, DOTS.BF16_BF16_F32:
                found = jax.jit(
                    lambda a, b: jnp.dot(a[0], b[0], precision=precision, preferred_element_type=jnp.float32)
                )(*sixteen)
                assert found.dtype == np.float32
                np.testing.assert_array_equal(np.asarray(found), wanted[0])
            for spelled in "bmk,bkn->bmn", "bmk,bnk->bmn":
                second = sixteen[1] if spelled == "bmk,bkn->bmn" else sixteen[1].transpose(0, 2, 1).copy()
                found = jax.jit(lambda a, b: jnp.einsum(spelled, a, b, preferred_element_type=jnp.float32))(
                    sixteen[0], second
                )
                np.testing.assert_array_equal(np.asarray(found), wanted)
            whole = [part.astype(np.float32) for part in sixteen]
            for precision in None, lax.Precision.HIGH, DOTS.TF32_TF32_F32:
                found = jax.jit(lambda a, b: jnp.dot(a[1], b[1], precision=precision))(*whole)
                np.testing.assert_array_equal(np.asarray(found), wanted[1])

            # An algorithm that sums products of parts of its operands is the nearer for each part it sums.
            a, b = normal(12, 64, 256), normal(13, 256, 64)
            wanted_parts = a.astype(np.float64) @ b.astype(np.float64)
            presets = (
                DOTS.BF16_BF16_F32,
                DOTS.BF16_BF16_F32_X3,
                DOTS.BF16_BF16_F32_X6,
                DOTS.BF16_BF16_F32_X9,
                DOTS.TF32_TF32_F32_X3,
                DOTS.F32_F32_F32,
            )
            off = {}
            for preset in presets:
                found = jax.jit(
                    lambda a, b: jnp.dot(a, b, precision=preset, preferred_element_type=jnp.float32)
                )(a, b)
                off[preset] = np.abs(np.asarray(found).astype(np.float64) - wanted_parts).max()
            assert off[DOTS.BF16_BF16_F32_X3] < off[DOTS.BF16_BF16_F32] / 30, off
            assert (
                max(off[DOTS.BF16_BF16_F32_X6], off[DOTS.BF16_BF16_F32_X9], off[DOTS.F32_F32_F32])
                < off[DOTS.BF16_BF16_F32_X3] / 4
            ), off
            assert off[DOTS.TF32_TF32_F32_X3] < off[DOTS.BF16_BF16_F32_X3], off

            # An algorithm that rounds its operands to TF32 does so in a product of a row and a column too,
            # which no tensor core takes; and an infinite operand of a product of parts is infinite, not the
            # no number its part of zero makes it.
            row = np.array([[1.0001, 0.0]], np.float32)
            column = np.array([1.0, 0.0], np.float32)
            found = jax.jit(
                lambda a, b: jnp.dot(a, b, precision=DOTS.TF32_TF32_F32, preferred_element_type=jnp.float32)
            )(row, column)
            np.testing.assert_array_equal(np.asarray(found), [1.0])
            infinite = np.array([[np.inf, 1.0]], np.float32)
            for preset in (
                DOTS.BF16_BF16_F32_X3,
                DOTS.BF16_BF16_F32_X6,
                DOTS.BF16_BF16_F32_X9,
                DOTS.TF32_TF32_F32_X3,
            ):
                found = jax.jit(
                    lambda a, b: jnp.dot(a, b, precision=preset, preferred_element_type=jnp.float32)
                )(infinite, column)
                np.testing.assert_array_equal(np.asarray(found), [np.inf], err_msg=str(preset))

        timed("dot_presets", step_dot_presets)

        def step_composites_and_donation():
            # What one operation makes, the next one reads.
            @jax.jit
            def layer(x, w):
                y, square = rmsnorm(x)
                return lax.dot_general(y, w, (((1,), (1,)), ((), ()))), square

            x = np.random.default_rng(9).standard_normal((M, K)).astype(BF16)
            result, square = layer(x, right)
            y, wanted_sq = normed(x)
            near(square, wanted_sq, 1e-5)
            near(result, y @ right.T.astype(np.float64), 0.5)

            # Kernels that differ only in what they add to the weight are not taken for one.
            def chain(x, w, offset):
                def define(x, w, **_):
                    scale = lax.rsqrt(jnp.mean(x.astype(jnp.float32) ** 2, axis=-1) + 1e-6)
                    return (x * scale[:, None] * (w + int(offset))).astype(x.dtype)

                options = dict(reduce="rmsnorm", has_weight=True, weight_offset=offset, eps=1e-6)
                return lax.composite(define, "rime.row_chain", version=1)(x, w, **options)

            without, offset = jax.jit(lambda x, w: (chain(x, w, False), chain(x, w, True)))(
                np.ones((M, K), BF16), np.zeros(K, BF16)
            )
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

            # Disjoint writes through views share the donated input. Replaying on a new stack must also
            # relocate the views. The untouched suffix of each row distinguishes the two inputs.
            @jax.jit(donate_argnums=0)
            def update_layers(stack, updates):
                layers = [
                    lax.dynamic_update_slice(stack[i : i + 1], updates[i : i + 1], (0, 0))
                    for i in range(len(stack))
                ]
                return jnp.concatenate(layers)

            for seed in (63, 64):
                original = integers(seed, 3, 1024)
                updates = integers(seed + 2, 3, 512)
                stack = jax.device_put(original)
                updated = update_layers(stack, updates)
                assert stack.is_deleted()
                np.testing.assert_array_equal(
                    np.asarray(updated), np.concatenate((updates, original[:, 512:]), axis=1)
                )

            # Rows that belong to no group are zero, whatever was in their memory: here that of the
            # argument it takes over.
            def grouped(x, w, offsets, *acc):
                def define(x, w, offsets, *acc, **_):
                    row = jnp.arange(len(x))[:, None]
                    member = (offsets[:-1] <= row) & (row < offsets[1:])
                    return sum(acc, jnp.einsum("mg,mk,gnk->mn", member.astype(x.dtype), x, w))

                return lax.composite(define, "rime.grouped_gmm", version=1)(
                    x, w, offsets, *acc, accumulate=bool(acc)
                )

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
            wanted_g = (a[:64].astype(np.float32) @ w[0].T.astype(np.float32) + acc[:64].astype(np.float32)).astype(
                BF16
            )
            np.testing.assert_array_equal(found[:64], wanted_g.astype(np.float32))

        timed("composites_and_donation", step_composites_and_donation)

        def step_deep():
            # Layers that use Rime's own kernels, in a loop.
            def deep(x, down, up):
                def turn(x, layer):
                    y, square = rmsnorm(x)
                    return (y @ layer[0]) @ layer[1], square

                return lax.scan(turn, x, (down, up))

            # An element of a layer's result that is rounded to the other BF16 changes the mean square of
            # its row by about 1e-4.
            layered = (
                normal(40, M, K, dtype=BF16),
                normal(41, 2, K, N, dtype=BF16) / 32,
                normal(42, 2, N, K, dtype=BF16) / 12,
            )
            same(deep, *layered, by=1e-3)

        timed("deep", step_deep)

    def run_core_and_train():
        def elementwise(x, y):
            small = jnp.tanh(x)
            return [
                jnp.exp(x), jnp.log(jnp.abs(x)), jnp.sin(x), jnp.cos(x), jnp.tan(small), jnp.sqrt(jnp.abs(x)),
                lax.rsqrt(y * y + 1), jnp.cbrt(x), jnp.expm1(x), jnp.log1p(jnp.abs(x)), jax.nn.sigmoid(x),
                jnp.floor(x), jnp.ceil(x), jnp.round(x), jnp.sign(x), jnp.arctan2(x, y), jnp.abs(x) ** y,
                x / y, jnp.maximum(x, y), jnp.minimum(x, y), jnp.isfinite(x / 0), jnp.where(x > y, x, y * 2),
                jnp.clip(x, -0.5, y), jax.nn.gelu(x), jax.nn.silu(y), x.astype(jnp.int32), x > y,
            ]

        def integers_too(x, y):
            shift = (y & 7).astype(x.dtype)
            nonzero = jnp.where(y == 0, 1, y)
            results = [
                x + y, x - y, x * y, x // nonzero, x % nonzero, x & y, x | y, x ^ y, ~x,
                x << shift, x >> shift, x == y, x < y,
            ]
            return [*results, jnp.maximum(x, y), lax.population_count(x), lax.clz(x), x.astype(jnp.float32), -x]

        def moved(x, start):
            padded = jnp.pad(x, ((1, 2), (0, 3), (2, 0)), constant_values=7)
            spread = lax.pad(x, jnp.float32(-1), ((1, -1, 2), (0, 0, 0), (-2, 1, 1)))
            joined = jnp.concatenate([x, x[:, ::-1], x[:, 1:3] * 2], axis=1)
            part = lax.dynamic_slice(x, (start, 0, start + 100), (2, 3, 4))
            updated = lax.dynamic_update_slice(x, part + 1, (start, start, 0))
            # Rows that a tensor names, some of them outside, and an element of each row.
            some = jnp.array([[2, 0, start], [1, 9, -1]])
            looked = [x[some], x[:, some[0]], x[start], jnp.take(x, some * 5, axis=2, mode="clip")]
            looked += [
                jnp.take_along_axis(x, (x * 9).astype(jnp.int32) % 12, 2),
                jax.vmap(lambda row, i: row[i])(x, some[0, :1].repeat(4)),
            ]
            return [
                *looked, padded, spread, joined, part, updated, x.transpose(2, 0, 1),
                x.reshape(-1, 6)[::2, 1:], x[1, :, None] + x[:, 0],
            ]

        def folded(x, y):
            results = [
                x.sum(), x.sum(0), x.mean((1, 2)), x.max(1), x.min(), x.argmax(2), x.argmin(0),
                (x > 0).any(1), (x < 9).all(),
            ]
            products = [
                jnp.einsum("bij,bkj->bik", x, y), jnp.einsum("bij,bij->", x, y),
                jnp.tensordot(x, y, 3), x[0] @ y[1].T,
            ]
            return [*results, *products, jnp.prod(x[0, :2], 1), x.std(2), jax.nn.softmax(x), jax.nn.logsumexp(x, axis=1)]

        def step_core_ops():
            for dtype in np.float32, np.float16, BF16:
                same(elementwise, normal(1, 9, 37, dtype=dtype), normal(2, 9, 37, dtype=dtype))
            for dtype in np.int32, np.uint32, np.int16, np.uint16, np.int8, np.uint8:
                info = np.iinfo(dtype)
                given = np.random.default_rng(3).integers(info.min, info.max, (2, 5, 33), dtype=dtype, endpoint=True)
                same(integers_too, *given)
            same(moved, normal(4, 4, 5, 12), 1)
            # The CPU's products of floats of 32 bits are as exact as the GPU's are at the highest precision.
            with jax.default_matmul_precision("highest"):
                same(folded, normal(5, 3, 7, 40), normal(6, 3, 7, 40), by=3e-5)
            same(lambda x: [x.sum(), x.max(), (x * x).mean(1)], normal(7, 3, 5000), by=3e-5)

        timed("core_ops", step_core_ops)

        def step_looped():
            # Loops whose turns are known, are not, or are none; loops in loops; branches.
            def looped(x, n):
                known = lax.fori_loop(0, 5, lambda i, c: c * 0.5 + i, x)
                unknown, turns = lax.while_loop(lambda c: jnp.abs(c[0]).max() > 0.1, lambda c: (c[0] * 0.7, c[1] + 1), (x, 0))
                none = lax.while_loop(lambda c: c[1] > 100, lambda c: (c[0] * 2, c[1]), (x, n))[0]
                swapped = lax.fori_loop(0, n, lambda i, c: (c[1], c[0] + c[1], c[2] + c[0].sum()), (x, x + 1, 0.0))
                nested = lax.scan(lambda c, row: (c + lax.fori_loop(0, n, lambda j, d: d * 0.9 + j, row), c.max()), x[0], x)
                chosen = [lax.cond(x[0, 0] > limit, lambda y: y * 2, lambda y: y[::-1], x) for limit in (-100, 100)]
                switched = [lax.switch(n + i, [lambda y: y + 1, lambda y: y.max() - y, lambda y: y], x) for i in (-9, -2, 9)]
                return known, unknown, turns, none, swapped, nested, chosen, switched

            same(looped, normal(8, 6, 11), 3)

        timed("looped", step_looped)

        def step_train():
            # A model of several layers, scanned over, and steps of training it in a loop.
            LAYERS, WIDTH, LENGTH, WORDS = 3, 16, 10, 24

            def block(x, layer):
                def norm(x):
                    return x * lax.rsqrt(jnp.mean(x**2, -1, keepdims=True) + 1e-6)

                query, key, value = (norm(x) @ layer[name] for name in ("query", "key", "value"))
                scores = query @ key.mT / WIDTH**0.5
                scores = jnp.where(jnp.tril(jnp.ones((LENGTH, LENGTH), bool)), scores, -1e9)
                x = x + jax.nn.softmax(scores) @ value
                return x + jax.nn.gelu(norm(x) @ layer["up"] + layer["bias"]) @ layer["down"]

            def loss(params, tokens):
                words = jax.nn.one_hot(tokens, WORDS)
                x = words[:, :-1] @ params["embed"]
                x, _ = lax.scan(lambda x, layer: (block(x, layer), None), x, params["layers"])
                logits = jax.nn.log_softmax(x @ params["embed"].T)
                return -jnp.mean(jnp.sum(logits * words[:, 1:], -1))

            def train(params, batches):
                def step(state, tokens):
                    params, first, second, count = state
                    value, grads = jax.value_and_grad(loss)(params, tokens)
                    count = count + 1
                    first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, grads)
                    second = jax.tree.map(lambda v, g: 0.99 * v + 0.01 * g * g, second, grads)

                    def update(p, m, v):
                        return p - 0.01 * (m / (1 - 0.9**count)) / (jnp.sqrt(v / (1 - 0.99**count)) + 1e-8)

                    return (jax.tree.map(update, params, first, second), first, second, count), value

                zeros = jax.tree.map(jnp.zeros_like, params)
                (params, *_), losses = lax.scan(step, (params, zeros, zeros, 0.0), batches)
                return params, losses

            sizes = {
                "query": (WIDTH, WIDTH),
                "key": (WIDTH, WIDTH),
                "value": (WIDTH, WIDTH),
                "up": (WIDTH, 32),
                "down": (32, WIDTH),
            }
            layers = {name: normal(seed, LAYERS, *size) * 0.2 for seed, (name, size) in enumerate(sizes.items(), 20)}
            layers["bias"] = np.zeros((LAYERS, 32), np.float32)
            params = {"embed": normal(30, WORDS, WIDTH) * 0.2, "layers": layers}
            tokens = np.random.default_rng(31).integers(0, WORDS, (4, 2, LENGTH + 1))
            with jax.default_matmul_precision("highest"):
                _, losses = same(train, params, tokens, by=2e-3)
            assert losses[-1] < losses[0]

        timed("train", step_train)

        def step_x64():
            # Numbers of 64 bits.
            jax.config.update("jax_enable_x64", True)
            wide = np.random.default_rng(50).integers(-(2**62), 2**62, (2, 41))
            same(integers_too, *wide)
            same(
                lambda x, y: [x + y, x * y, x / y, jnp.sqrt(jnp.abs(x)), x.sum(), x.astype(jnp.float32), jnp.floor(x)],
                *normal(51, 2, 41, dtype=np.float64),
            )

            def functions(x, y):
                size = jnp.abs(x)
                waves = [jnp.sin(x), jnp.cos(x * 1e9), jnp.tan(x), jnp.arctan2(x, y), jnp.tanh(x), jax.nn.sigmoid(x)]
                return [
                    *waves, jnp.exp(x * 9), jnp.expm1(x), jnp.log(size), jnp.log1p(size),
                    jnp.cbrt(x), size**y, x % y, jnp.fmod(x * 1e20, y),
                ]

            same(functions, *normal(52, 2, 41, dtype=np.float64), by=1e-14)
            # A device says of itself what XLA's CUDA devices do, which JAX reads as its attributes.
            gpu = jax.devices()[0]
            assert re.fullmatch(r"[0-9]+\.[0-9]+", gpu.compute_capability) and gpu.core_count > 0, gpu
            print("JAX", jax.__version__, "ran on", gpu.device_kind, "with", gpu.client.platform_version)

        timed("x64_and_device_attrs", step_x64)

    def _run_programs_parity(parity: int):
        assert len(PROGRAMS[0::2]) + len(PROGRAMS[1::2]) == len(PROGRAMS)
        with jax.default_matmul_precision("highest"):
            for idx, (function, *args) in enumerate(PROGRAMS):
                if idx % 2 != parity:
                    continue
                name = getattr(function, "__name__", "<lambda>")
                timed(f"program[{idx}]:{name}", lambda fn=function, a=args: same(fn, *a, by=3e-5))

    def run_programs_even():
        _run_programs_parity(0)

    def run_programs_odd_and_scans():
        _run_programs_parity(1)

        def step_scans():
            # A walk over spans of a row's tokens, `h = exp(g) h + x`: a launch sums each span up, one joins them,
            # one walks each from the state that enters it, all through memory that only they use.
            def diagonal_scan(x, g, state):
                def define(x, g, state, span_tokens):
                    def token(h, given):
                        h = jnp.exp(given[1]) * h + given[0]
                        return h, h

                    final, states = lax.scan(token, state, (x.swapaxes(0, 1), g.swapaxes(0, 1)))
                    y = states.swapaxes(0, 1)
                    entering = jnp.concatenate([state[:, None], y[:, :-1]], axis=1)[:, ::span_tokens]
                    return y, final, entering

                return lax.composite(define, "rime.diagonal_scan", version=1)(x, g, state, span_tokens=64)

            same(diagonal_scan, normal(60, 2, 256, 64), -np.abs(normal(61, 2, 256, 64)), normal(62, 2, 64), by=1e-4)

            # Mamba's selective scan, a channel's states walked over spans of a row's tokens:
            # `h = exp(dt A) h + dt x B`, `y = C.h + D x`.
            def selective(x, dt, a, b, c, d, state, span_tokens):
                rows, length, _ = x.shape

                def tokens(p, shared):
                    p = p[None, None] if p.ndim == shared else jnp.repeat(p, span_tokens, axis=1)[:, :length]
                    return jnp.broadcast_to(p, (rows, length, *p.shape[2:]))

                a, d = tokens(a, 2), tokens(d, 1)

                def token(h, given):
                    xt, dtt, bt, ct, at, dd = given
                    h = jnp.exp(dtt[..., None] * at) * h + (dtt * xt)[..., None] * bt[:, None, :]
                    return h, (jnp.einsum("bcn,bn->bc", h, ct) + dd * xt, h)

                final, (y, states) = lax.scan(token, state, tuple(v.swapaxes(0, 1) for v in (x, dt, b, c, a, d)))
                states = states.swapaxes(0, 1)
                entering = jnp.concatenate([state[:, None], states[:, :-1]], axis=1)[:, ::span_tokens]
                return y.swapaxes(0, 1), final, entering

            def selective_scan(x, dt, a, b, c, d, state):
                def define(*operands, span_tokens):
                    return selective(*operands, span_tokens)

                return lax.composite(define, "rime.selective_scan", version=1)(x, dt, a, b, c, d, state, span_tokens=32)

            def selective_scan_grads(x, dt, a, b, c, d, state, dy, dfinal):
                def define(x, dt, a, b, c, d, entering, dy, dfinal, span_tokens):
                    def spread(p):
                        return jnp.broadcast_to(p, (x.shape[0], entering.shape[1], *p.shape))

                    def walked(x, dt, a, b, c, d, state):
                        return selective(x, dt, a, b, c, d, state, span_tokens)[:2]

                    _, pull = jax.vjp(walked, x, dt, spread(a), b, c, spread(d), entering[:, 0])
                    return pull((dy, dfinal))

                entering = selective_scan(x, dt, a, b, c, d, state)[2]
                grads = lax.composite(define, "rime.selective_scan_bwd", version=1)
                return grads(x, dt, a, b, c, d, entering, dy, dfinal, span_tokens=32)

            scanned = (
                normal(70, 2, 64, 64),
                np.abs(normal(71, 2, 64, 64)) * 0.1,
                -np.abs(normal(72, 64, 4)) - 0.5,
                normal(73, 2, 64, 4),
                normal(74, 2, 64, 4),
                normal(75, 64),
                normal(76, 2, 64, 4),
            )
            same(selective_scan, *scanned, by=1e-3)
            same(selective_scan_grads, *scanned, normal(77, 2, 64, 64), normal(78, 2, 64, 4), by=1e-3)

        timed("scans", step_scans)

    runners = {
        "gemm_and_composites": run_gemm_and_composites,
        "core_and_train": run_core_and_train,
        "programs_even": run_programs_even,
        "programs_odd_and_scans": run_programs_odd_and_scans,
    }
    assert tuple(runners.keys()) == GROUP_NAMES
    # Keep `core_and_train` last when running in-process because it enables `jax_enable_x64`.
    ordered = [g for g in selected if g != "core_and_train"] + [g for g in selected if g == "core_and_train"]
    for group in ordered:
        t0 = time.monotonic()
        runners[group]()
        print(f"Group {group} OK in {time.monotonic() - t0:.2f}s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUP_NAMES, help="Run a single test group in-process")
    parser.add_argument("--serial", action="store_true", help="Run all groups sequentially in one process")
    args = parser.parse_args(argv)

    if args.group:
        return _run_groups([args.group])
    if args.serial or os.environ.get("RIME_JAX_CLIENT_SERIAL") == "1":
        return _run_groups(list(GROUP_NAMES))
    return _run_parallel()


if __name__ == "__main__":
    raise SystemExit(main())
