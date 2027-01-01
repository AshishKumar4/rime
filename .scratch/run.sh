#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$(pwd)/.scratch/out"
mkdir -p "$OUT_DIR"

echo "=== 1. cargo test rime-schedule + rime-mosaic-tpu + rime-ptx cute::schedule ==="
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-schedule -p rime-mosaic-tpu -- --nocapture \
  2>&1 | tee "$OUT_DIR/rust_tests.txt" | tail -n 30
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-ptx --lib codegen::cute::schedule::tests::tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e \
  2>&1 | tee "$OUT_DIR/ptx_fused.txt" | tail -n 20
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-ptx --lib codegen::cute::schedule::tests::lowers_and_executes_tiled_gemm_splitk_online_softmax_hooks_and_setmaxnreg \
  2>&1 | tee "$OUT_DIR/ptx_fa.txt" | tail -n 20
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-ptx --lib codegen::cute::schedule::tests::tiled_w2_smem_overlay_bulk_wait_subrole_and_gapped_ts_e2e \
  2>&1 | tee "$OUT_DIR/ptx_w2.txt" | tail -n 20

echo "=== 2. cargo clippy touched crates + duplicates check + ptxas check ==="
sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml --locked \
  -p rime-schedule -p rime-mosaic-tpu -p rime-ptx -p rime-py --all-targets -- -D warnings \
  2>&1 | tee "$OUT_DIR/clippy.txt" | tail -n 20
python3 tools/duplicates.py --base d8b25bc18 2>&1 | tee "$OUT_DIR/duplicates.txt"
if command -v ptxas >/dev/null 2>&1; then
  echo "=== ptxas found: running ptxas_accepts_cute ==="
  sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
    -p rime-ptx --test ptxas_codegen_cert ptxas_accepts_cute -- --nocapture \
    2>&1 | tee "$OUT_DIR/ptxas_cute.txt" | tail -n 30
fi

echo "=== 3. verify OpenXLA Mosaic dialect + real libtpu compile-only (v5e & v6e) ==="
export UV_LINK_MODE=copy
uv venv -p 3.12 "$RUNNER_TEMP/py"
export VIRTUAL_ENV="$RUNNER_TEMP/py"
export PATH="$VIRTUAL_ENV/bin:$PATH"
uv pip install --python "$VIRTUAL_ENV/bin/python" pytest 'jax[tpu]' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
"$VIRTUAL_ENV/bin/python" -c "import jax, jaxlib, libtpu; print('versions:', jax.__version__, jaxlib.__version__, getattr(libtpu, '__version__', '?'))"
sh tools/rust_toolchain.sh cargo build --manifest-path rust/Cargo.toml --release --locked -p rime-py \
  2>&1 | tee "$OUT_DIR/maturin.txt" | tail -n 15
PKG_DIR="$RUNNER_TEMP/rime_pkg"
mkdir -p "$PKG_DIR/rime"
cp "${CARGO_TARGET_DIR}/release/lib_rime.so" "$PKG_DIR/rime/_rime.abi3.so"
printf 'from . import _rime\nfrom ._rime import *\n' > "$PKG_DIR/rime/__init__.py"
export PYTHONPATH="$PKG_DIR"
"$VIRTUAL_ENV/bin/pytest" -v tests/test_stage34_codegen.py -k test_schedule_lower_tpu_mlir_verifies_under_mosaic_dialect \
  2>&1 | tee "$OUT_DIR/mosaic_py.txt"
"$VIRTUAL_ENV/bin/python" - <<'PY' 2>&1 | tee "$OUT_DIR/libtpu_compile.txt"
import jax
from jax._src import tpu_custom_call
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir
from jax.experimental import mosaic, topologies
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
import numpy as np
import rime

# Match the installed LTS libtpu serde ceiling (v22) when compiling offline on CPU.
tpu_custom_call.ir_version_override = lambda: 22

def compile_kernel(res, topo_name):
    assert "vector.step" not in res["mlir_text"], f"vector.step leaked in {res['kernel_name']}"
    devs = topologies.get_topology_desc(topo_name, "tpu").devices
    mesh = jax.sharding.Mesh(np.array(devs[:1]), ("d",))
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    in_specs = [jax.ShapeDtypeStruct(tuple(t["shape"]), t["dtype"], sharding=sh) for t in res["inputs"]]
    out_specs = tuple(jax.ShapeDtypeStruct(tuple(t["shape"]), t["dtype"]) for t in res["outputs"])
    ctx = jax_mlir.make_ir_context()
    tpu_dialect.register_dialect(ctx)
    with ctx:
        mod = ir.Module.parse(res["mlir_text"], context=ctx)
        assert mod.operation.verify()
    k = mosaic.as_tpu_kernel(
        mod,
        out_specs,
        kernel_name=res["kernel_name"],
        input_output_aliases=tuple(res["input_output_aliases"]),
    )
    def fn(*xs):
        return k(*xs)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = jax.jit(fn).trace(*in_specs).lower()
        lowered.compile()

cases = []
for sku, topo in (("v5e", "v5e:2x2"), ("v6e", "v6e:2x2")):
    # 1. Bias-only 384x384 causal/non-causal f32/bf16 auto-tiled (tile_q=256 ragged tail).
    for dt in ("f32", "bf16"):
        for causal in (False, True):
            cases.append((f"bias_only_{sku}_{dt}_c{int(causal)}", topo, rime.schedule_lower_tpu_bhsd_flash_attention_fwd(
                f"dew_tpu_flash_fwd_{sku}_{dt}_c{int(causal)}", 2, 4, 4, 384, 384, 128, 0, 0,
                dt, sku, 1.0 / (128.0 ** 0.5), out_dtype=dt, causal=causal, bias=(2, 4, dt),
            )))
    # 2. Full 12-point BHSD FlashAttention fwd + bwd (both natural & lse_log2, 128-lane aligned 384x256 with ragged Q tail on v6e!)
    for l2 in (False, True):
        cases.append((f"bhsd_12pt_fwd_{sku}_l2{int(l2)}", topo, rime.schedule_lower_tpu_bhsd_flash_attention_fwd(
            f"fa12_fwd_{sku}_{int(l2)}", 2, 4, 2, 384, 256, 128, 0, 0, "bf16", sku, 0.08838835,
            out_dtype="bf16", softcap=30.0, causal=True, window_left=63, window_right=0,
            bias=(1, 4, "bf16"), mask=(2, 1, "i8"), sinks="per_head", has_segment_ids=True, has_q_start=True, lse_log2=l2,
        )))
        cases.append((f"bhsd_12pt_bwd_{sku}_l2{int(l2)}", topo, rime.schedule_lower_tpu_bhsd_flash_attention_bwd(
            f"fa12_bwd_{sku}_{int(l2)}", 2, 4, 2, 384, 256, 128, 0, 0, "bf16", sku, 0.08838835,
            out_dtype="bf16", softcap=30.0, causal=True, window_left=63, window_right=0,
            bias=(1, 4, "bf16"), mask=(2, 1, "i8"), sinks="per_query", has_segment_ids=True, has_q_start=True, lse_log2=l2,
        )))
    # 3. Native TPU GDN (PerHead + B=2 starts + QkNormRope + GatedRmsNorm), KDA (PerKeyDim), SSD recurrences (fwd + bwd)
    for tag, decay, delta, beta, starts, ep, pr in [
        ("gdn", "per_head", True, True, True, "silu", "l2"),
        ("kda", "per_key", True, True, False, None, None),
        ("ssd", "per_head", False, False, False, None, None),
    ]:
        cases.append((f"{tag}_fwd_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_fwd(
            f"tpu_{tag}_fwd_{sku}", 2, 2, 2, 256, 64, 64, "bf16", sku,
            chunk_size=0, decay=decay, delta_rule=delta, has_beta=beta, has_starts=starts,
            epilogue_norm=ep, prologue_norm=pr, prologue_has_rope=(pr is not None),
        )))
        cases.append((f"{tag}_bwd_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_bwd(
            f"tpu_{tag}_bwd_{sku}", 2, 2, 2, 256, 64, 64, "bf16", sku,
            chunk_size=0, decay=decay, delta_rule=delta, has_beta=beta, has_starts=starts,
        )))
        cases.append((f"{tag}_bwd_cum_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_bwd(
            f"tpu_{tag}_bwd_cum_{sku}", 2, 2, 2, 256, 64, 64, "bf16", sku,
            chunk_size=128, decay=decay, delta_rule=delta, has_beta=beta,
            input_is_cumsum=True, base2=True,
        )))
    # 3b. Ragged T=192 C=128 pre-cumulated SSD (F32 out_dtype bwd dO ABI; H=1 on v5e for 4096b row stride, H=2 on v6e) & packed KDA starts=True
    rag_h = 1 if sku == "v5e" else 2
    cases.append((f"ssd_rag192_fwd_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_fwd(
        f"tpu_ssd_rag192_fwd_{sku}", 1, rag_h, rag_h, 192, 64, 64, "bf16", sku,
        chunk_size=128, out_dtype="f32", decay="per_head", delta_rule=False,
        has_beta=False, has_initial_state=True, input_is_cumsum=True, base2=True,
    )))
    cases.append((f"ssd_rag192_bwd_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_bwd(
        f"tpu_ssd_rag192_bwd_{sku}", 1, rag_h, rag_h, 192, 64, 64, "bf16", sku,
        chunk_size=128, out_dtype="f32", decay="per_head", delta_rule=False,
        has_beta=False, input_is_cumsum=True, base2=True,
    )))
    cases.append((f"kda_starts_fwd_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_fwd(
        f"tpu_kda_starts_fwd_{sku}", 2, 2, 2, 128, 64, 64, "bf16", sku,
        chunk_size=128, decay="per_key", delta_rule=True, has_beta=True, has_starts=True,
    )))
    cases.append((f"kda_starts_bwd_{sku}", topo, rime.schedule_lower_tpu_chunk_gdn_bwd(
        f"tpu_kda_starts_bwd_{sku}", 2, 2, 2, 128, 64, 64, "bf16", sku,
        chunk_size=128, decay="per_key", delta_rule=True, has_beta=True, has_starts=True,
    )))
    # 4. Native TPU dynamic ragged MoE GMM (with fused SiLU hook!) & TGMM + ragged M=264 (8-sublane tail!)
    hb = rime.HookBuilder(1)
    hb.output(hb.unary("silu", hb.lane(0)), "bf16")
    silu_hook = hb.finish()
    cases.append((f"moe_gmm_{sku}", topo, rime.schedule_lower_tpu_ragged_gmm(
        f"tpu_moe_gmm_{sku}", 8, 512, 512, 512, "bf16", sku,
        out_dtype="bf16", transpose_b=True, epilogue_hook=silu_hook,
    )))
    cases.append((f"moe_tgmm_{sku}", topo, rime.schedule_lower_tpu_ragged_tgmm(
        f"tpu_moe_tgmm_{sku}", 8, 512, 512, 512, "bf16", sku, out_dtype="f32", transpose_b=False,
    )))
    cases.append((f"moe_gmm_m264_{sku}", topo, rime.schedule_lower_tpu_ragged_gmm(
        f"tpu_moe_gmm_m264_{sku}", 4, 264, 256, 256, "bf16", sku,
        out_dtype="bf16", transpose_b=False, epilogue_hook=silu_hook,
    )))
    cases.append((f"moe_tgmm_m264_{sku}", topo, rime.schedule_lower_tpu_ragged_tgmm(
        f"tpu_moe_tgmm_m264_{sku}", 4, 264, 256, 256, "bf16", sku,
        out_dtype="f32", transpose_b=False, epilogue_hook=silu_hook,
    )))

failures = []
for name, topo, res in cases:
    try:
        compile_kernel(res, topo)
        print(f"PASS libtpu {name}")
    except Exception as e:
        msg = str(e)
        print(f"FAIL libtpu {name}: {msg[:400]} ... {msg[-400:]}")
        failures.append((name, msg))
assert not failures, f"{len(failures)}/{len(cases)} libtpu compile failures: {[n for n, _ in failures]}"
print(f"ALL {len(cases)}/{len(cases)} libtpu v5e/v6e TPU kernels compiled CLEANLY!")
PY
