#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out/ab_ptx

echo "=== 1. setup CUDA 13.4 + ptxas + nccl + libclang + cmake ==="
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

echo "=== 2. rime-runtime/test.sh (rime-runtime + rime-pjrt-cuda) ==="
timeout -k 10 240 bash -c 'cd rust/crates/rime-runtime && bash test.sh' > .scratch/out/test_runtime.log 2>&1 || { tail -n 80 .scratch/out/test_runtime.log; exit 1; }
grep -E "test result:|PASS" .scratch/out/test_runtime.log || tail -n 15 .scratch/out/test_runtime.log
echo "PASS rime-runtime + rime-pjrt-cuda"

echo "=== 3. setup nvgpu-lean bundle ==="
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

echo "=== 4. build head + parent (d8b25bc18) offline PTX + ptxas 13.4 + sibling hashes ==="
HEAD_WT="$RUNNER_TEMP/head_wt"
git worktree add --detach "$HEAD_WT" HEAD > .scratch/out/wt.log 2>&1
inject_probe "$HEAD_WT/rust/crates/rime-pjrt-cuda/src/device.rs"
build_probe "$HEAD_WT" "$RUNNER_TEMP/ab_head" .scratch/out/build_head_ab.log
git worktree remove --force "$HEAD_WT" || true

PARENT_WT="$RUNNER_TEMP/parent_wt"
git worktree add --detach "$PARENT_WT" d8b25bc18 >> .scratch/out/wt.log 2>&1
inject_probe "$PARENT_WT/rust/crates/rime-pjrt-cuda/src/device.rs"
build_probe "$PARENT_WT" "$RUNNER_TEMP/ab_parent" .scratch/out/build_parent_ab.log
git worktree remove --force "$PARENT_WT" || true

OUT_ABS=$(cd .scratch/out/ab_ptx && pwd)
timeout -k 10 120 env AB_TAG=parent AB_OUT_DIR="$OUT_ABS" AB_DUMP_PTX=1 AB_RUN_GPU=0 \
  "$RUNNER_TEMP/ab_parent" --ignored --nocapture ab_half_scatter_probe > .scratch/out/offline_parent.log 2>&1
timeout -k 10 120 env AB_TAG=head AB_OUT_DIR="$OUT_ABS" AB_DUMP_PTX=1 AB_RUN_GPU=0 \
  "$RUNNER_TEMP/ab_head" --ignored --nocapture ab_half_scatter_probe > .scratch/out/offline_head.log 2>&1

{
  echo "--- OFFLINE LAUNCH COUNTS ---"
  grep "^OFFLINE " .scratch/out/offline_parent.log .scratch/out/offline_head.log || true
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
echo "PASS ptxas 13.4 + sibling hashes"

echo "=== 5. parallel per-case nvgpu-lean B200 + H100 A/B ==="
run_sim() {
  local gpu="$1" side="$2" bin="$3" case="$4"
  local log=".scratch/out/sim_${gpu}_${side}_${case}.log"
  timeout -k 10 240 bash -c '
    export NVGPU_LEAN_GPU="$1" NVGPU_LEAN_TIMED="rime_" NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=4
    export AB_TAG="$2_$1" AB_OUT_DIR="$3" AB_RUN_GPU=1 AB_DUMP_PTX=0 AB_CASE="$4"
    . "$5/nvgpu-lean/env.sh"
    exec "$6" --ignored --nocapture ab_half_scatter_probe
  ' _ "$gpu" "$side" "$OUT_ABS" "$case" "$RUNNER_TEMP" "$bin" > "$log" 2>&1
  local rc=$?
  echo "SIM $gpu $side $case rc=$rc"
  return 0
}

run_sim b200 parent "$RUNNER_TEMP/ab_parent" bf16_scatter &
run_sim b200 head   "$RUNNER_TEMP/ab_head"   bf16_scatter &
run_sim b200 parent "$RUNNER_TEMP/ab_parent" f16_scatter &
run_sim b200 head   "$RUNNER_TEMP/ab_head"   f16_scatter &
wait

run_sim b200 parent "$RUNNER_TEMP/ab_parent" gemm_chain &
run_sim b200 head   "$RUNNER_TEMP/ab_head"   gemm_chain &
run_sim b200 parent "$RUNNER_TEMP/ab_parent" gemm_silu_gemm &
run_sim b200 head   "$RUNNER_TEMP/ab_head"   gemm_silu_gemm &
wait

run_sim b200 parent "$RUNNER_TEMP/ab_parent" attn_gemm &
run_sim b200 head   "$RUNNER_TEMP/ab_head"   attn_gemm &
run_sim b200 parent "$RUNNER_TEMP/ab_parent" chunk_o_gemm &
run_sim b200 head   "$RUNNER_TEMP/ab_head"   chunk_o_gemm &
wait

run_sim h100 parent "$RUNNER_TEMP/ab_parent" bf16_scatter &
run_sim h100 head   "$RUNNER_TEMP/ab_head"   bf16_scatter &
run_sim h100 parent "$RUNNER_TEMP/ab_parent" gemm_silu_gemm &
run_sim h100 head   "$RUNNER_TEMP/ab_head"   gemm_silu_gemm &
wait

echo "=== SUMMARY ==="
grep -hE "PARITY |cycles=|total_cycles|\[tsim\]" .scratch/out/sim_*.log 2>/dev/null | head -n 120 || true
echo "=== DONE ==="
