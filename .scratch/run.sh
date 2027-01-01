#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out/ab_ptx

echo "=== 1. duplicates.py vs 120bb276c ==="
python3 tools/duplicates.py --base 120bb276c > .scratch/out/duplicates.log 2>&1 || { cat .scratch/out/duplicates.log; exit 1; }
tail -n 10 .scratch/out/duplicates.log

echo "=== 2. setup CUDA 13.4 + ptxas + nccl + libclang + cmake ==="
uv venv -p 3.12 "$RUNNER_TEMP/cuda" > .scratch/out/cuda_setup.log 2>&1
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1 cmake >> .scratch/out/cuda_setup.log 2>&1
export PATH="$RUNNER_TEMP/cuda/bin:$PATH"
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
GCC_INC=$(gcc -print-file-name=include)
export BINDGEN_EXTRA_CLANG_ARGS="-isystem $GCC_INC"

echo "=== 3. clippy (-D warnings) ==="
cargo clippy --manifest-path rust/Cargo.toml \
  -p rime-ptx -p rime-fusion -p rime-xla -p rime-pjrt -p rime-runtime -p rime-pjrt-cuda \
  --lib -- -D warnings > .scratch/out/clippy.log 2>&1 || { cat .scratch/out/clippy.log; exit 1; }
echo "PASS clippy"

echo "=== 4. targeted crate tests + rime-runtime/test.sh ==="
cargo test --manifest-path rust/Cargo.toml -p rime-fusion --lib > .scratch/out/test_fusion.log 2>&1 || { tail -n 60 .scratch/out/test_fusion.log; exit 1; }
echo "PASS rime-fusion"

cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib \
  stage4_tiled_fused:: stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  stage5_rewrite_threads_real_plan_seconds_into_competing_gemm_chain \
  schema::tests:: boundary_fusion_e2e:: \
  > .scratch/out/test_xla.log 2>&1 || { tail -n 60 .scratch/out/test_xla.log; exit 1; }
echo "PASS rime-xla"

cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  overlap_compute_with_exchanges_hides_stall_shadow_pulls_producers_and_honors_cm02_seconds \
  sm90_plus_bf16_scatter_add_stays_native_without_f32_widening_or_workspace \
  moe_grouped_gmm_fusion_and_composed_origin_propagation \
  stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host \
  > .scratch/out/test_pjrt.log 2>&1 || { tail -n 60 .scratch/out/test_pjrt.log; exit 1; }
echo "PASS rime-pjrt"

cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib \
  sm90_plus_half_atomic_add_emits_vectorized_noftz_and_matches_exact_semantics \
  tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e \
  > .scratch/out/test_ptx.log 2>&1 || { tail -n 60 .scratch/out/test_ptx.log; exit 1; }
echo "PASS rime-ptx"

(cd rust/crates/rime-runtime && ./test.sh) > .scratch/out/test_runtime.log 2>&1 || { tail -n 80 .scratch/out/test_runtime.log; exit 1; }
echo "PASS rime-runtime + rime-pjrt-cuda"

echo "=== 5. setup nvgpu-lean bundle ==="
(
  cd "$RUNNER_TEMP"
  curl -fsSL --retry 3 -o bundle.tar.gz "https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-5ef18eff0357/nvgpu-lean-bundle.tar.gz"
  echo "b17db43c369e298ac64f2682d127c9680baa6d10acea245ff14531e4893364a5  bundle.tar.gz" | sha256sum -c -
  tar xzf bundle.tar.gz
) > .scratch/out/nvgpu_setup.log 2>&1

inject_probe() {
  python3 - "$1" .scratch/ab_half_scatter_snippet.rs << 'PY'
import pathlib, sys
dev = pathlib.Path(sys.argv[1])
snip = pathlib.Path(sys.argv[2]).read_text()
txt = dev.read_text()
idx = txt.rfind("}")
assert idx != -1
dev.write_text(txt[:idx] + "\n" + snip)
PY
}

build_probe() {
  local wt="$1" out_bin="$2" log="$3"
  cargo test --manifest-path "$wt/rust/Cargo.toml" -p rime-pjrt-cuda --lib --no-run --message-format=json > "$RUNNER_TEMP/build.json" 2> "$log" || {
    python3 - "$RUNNER_TEMP/build.json" << 'PY' >> "$log"
import json, sys
for l in open(sys.argv[1]):
    try: d = json.loads(l)
    except Exception: continue
    if d.get("reason") == "compiler-message":
        print(d.get("message", {}).get("rendered", ""))
PY
    cat "$log"
    return 1
  }
  local exe
  exe=$(python3 - "$RUNNER_TEMP/build.json" << 'PY'
import json, sys
for l in open(sys.argv[1]):
    try: d = json.loads(l)
    except Exception: continue
    if d.get("reason") == "compiler-artifact" and d.get("executable"):
        print(d["executable"])
PY
  )
  exe=$(echo "$exe" | tail -n 1)
  cp "$exe" "$out_bin"
}

echo "=== 6. build head + parent (120bb276c) A/B probe binaries ==="
HEAD_WT="$RUNNER_TEMP/head_wt"
git worktree add --detach "$HEAD_WT" HEAD > .scratch/out/wt.log 2>&1
inject_probe "$HEAD_WT/rust/crates/rime-pjrt-cuda/src/device.rs"
build_probe "$HEAD_WT" "$RUNNER_TEMP/ab_head" .scratch/out/build_head_ab.log
git worktree remove --force "$HEAD_WT" || true

PARENT_WT="$RUNNER_TEMP/parent_wt"
git worktree add --detach "$PARENT_WT" 120bb276c >> .scratch/out/wt.log 2>&1
inject_probe "$PARENT_WT/rust/crates/rime-pjrt-cuda/src/device.rs"
build_probe "$PARENT_WT" "$RUNNER_TEMP/ab_parent" .scratch/out/build_parent_ab.log
git worktree remove --force "$PARENT_WT" || true

echo "=== 7. run parent & head B200 + H100 emulated A/B in parallel ==="
OUT_ABS=$(cd .scratch/out/ab_ptx && pwd)
(
  export NVGPU_LEAN_GPU=b200 NVGPU_LEAN_TIMED=rime_ NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=4
  export AB_TAG=parent AB_OUT_DIR="$OUT_ABS" AB_RUN_GPU=1 AB_DUMP_PTX=1
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_parent" --ignored --nocapture ab_half_scatter_probe > .scratch/out/ab_parent_b200.log 2>&1
) &
PID_PB=$!
(
  export NVGPU_LEAN_GPU=b200 NVGPU_LEAN_TIMED=rime_ NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=4
  export AB_TAG=head AB_OUT_DIR="$OUT_ABS" AB_RUN_GPU=1 AB_DUMP_PTX=1
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_head" --ignored --nocapture ab_half_scatter_probe > .scratch/out/ab_head_b200.log 2>&1
) &
PID_HB=$!
(
  export NVGPU_LEAN_GPU=h100 NVGPU_LEAN_TIMED=rime_ NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=4
  export AB_TAG=parent_h100 AB_OUT_DIR="$OUT_ABS" AB_RUN_GPU=1 AB_DUMP_PTX=0
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_parent" --ignored --nocapture ab_half_scatter_probe > .scratch/out/ab_parent_h100.log 2>&1
) &
PID_PH=$!
(
  export NVGPU_LEAN_GPU=h100 NVGPU_LEAN_TIMED=rime_ NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=4
  export AB_TAG=head_h100 AB_OUT_DIR="$OUT_ABS" AB_RUN_GPU=1 AB_DUMP_PTX=0
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_head" --ignored --nocapture ab_half_scatter_probe > .scratch/out/ab_head_h100.log 2>&1
) &
PID_HH=$!

wait "$PID_PB" && echo "PASS ab_parent_b200" || { tail -n 30 .scratch/out/ab_parent_b200.log; echo "FAIL ab_parent_b200"; }
wait "$PID_HB" && echo "PASS ab_head_b200" || { tail -n 30 .scratch/out/ab_head_b200.log; echo "FAIL ab_head_b200"; }
wait "$PID_PH" && echo "PASS ab_parent_h100" || { tail -n 30 .scratch/out/ab_parent_h100.log; echo "FAIL ab_parent_h100"; }
wait "$PID_HH" && echo "PASS ab_head_h100" || { tail -n 30 .scratch/out/ab_head_h100.log; echo "FAIL ab_head_h100"; }

echo "=== 8. ptxas 13.4 + sibling hash A/B ==="
{
  echo "--- SIBLING PTX SHA256 ---"
  for case in f32_scatter bf16_add; do
    for arch in sm_90a sm_100a sm_103a; do
      p_hash=$(cat .scratch/out/ab_ptx/parent_${case}_${arch}_*.ptx 2>/dev/null | sha256sum | awk '{print $1}')
      h_hash=$(cat .scratch/out/ab_ptx/head_${case}_${arch}_*.ptx 2>/dev/null | sha256sum | awk '{print $1}')
      echo "$case $arch parent=$p_hash head=$h_hash match=$([ "$p_hash" = "$h_hash" ] && echo YES || echo NO)"
    done
  done
  echo "--- PTXAS 13.4 REGS/SPILLS ---"
  for f in .scratch/out/ab_ptx/*.ptx; do
    base=$(basename "$f")
    arch=$(echo "$base" | grep -oE 'sm_[0-9]+a')
    res=$("$DEW_PTXAS" -arch="$arch" -v "$f" -o "$RUNNER_TEMP/tmp.cubin" 2>&1 | grep -E "spill|Used|error" | tr '\n' ' ')
    echo "$base: $res"
  done
} > .scratch/out/ab_ptxas_summary.log 2>&1
cat .scratch/out/ab_ptxas_summary.log
echo "=== DONE ==="
