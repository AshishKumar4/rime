#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out/ab_ptx

echo "=== setup CUDA 13.4 + ptxas + nccl + libclang + cmake ==="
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
export DEW_RUST_HOME="$RUNNER_TEMP/highs_home"
mkdir -p "$DEW_RUST_HOME"

echo "=== duplicates ==="
if python3 tools/duplicates.py --base 2c430a6f8 > .scratch/out/duplicates.log 2>&1; then
  echo "PASS duplicates"
else
  tail -n 20 .scratch/out/duplicates.log
  echo "FAIL duplicates"
fi

echo "=== runtime_sh ==="
if sh rust/crates/rime-runtime/test.sh > .scratch/out/runtime_sh.log 2>&1; then
  echo "PASS runtime_sh"
else
  tail -n 45 .scratch/out/runtime_sh.log
  echo "FAIL runtime_sh"
fi

echo "=== setup nvgpu-lean bundle ==="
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

echo "=== build head + parent probe test binaries ==="
HEAD_WT="$RUNNER_TEMP/head_wt"
git worktree add --detach "$HEAD_WT" HEAD > .scratch/out/wt.log 2>&1
inject_probe "$HEAD_WT/rust/crates/rime-pjrt-cuda/src/device.rs"
HEAD_BIN=$(cargo test --manifest-path "$HEAD_WT/rust/Cargo.toml" -p rime-pjrt-cuda --lib --release --no-run --message-format=json 2> .scratch/out/build_head_ab.log | python3 -c 'import json,sys
for l in sys.stdin:
    d=json.loads(l)
    if d.get("reason")=="compiler-artifact" and d.get("target",{}).get("name")=="rime-pjrt-cuda" and d.get("executable"):
        print(d["executable"])
' | tail -n 1)
cp "$HEAD_BIN" "$RUNNER_TEMP/ab_head"
git worktree remove --force "$HEAD_WT" || true

PARENT_WT="$RUNNER_TEMP/parent_wt"
git worktree add --detach "$PARENT_WT" 2c430a6f8 >> .scratch/out/wt.log 2>&1
inject_probe "$PARENT_WT/rust/crates/rime-pjrt-cuda/src/device.rs"
PARENT_BIN=$(cargo test --manifest-path "$PARENT_WT/rust/Cargo.toml" -p rime-pjrt-cuda --lib --release --no-run --message-format=json 2> .scratch/out/build_parent_ab.log | python3 -c 'import json,sys
for l in sys.stdin:
    d=json.loads(l)
    if d.get("reason")=="compiler-artifact" and d.get("target",{}).get("name")=="rime-pjrt-cuda" and d.get("executable"):
        print(d["executable"])
' | tail -n 1)
cp "$PARENT_BIN" "$RUNNER_TEMP/ab_parent"
git worktree remove --force "$PARENT_WT" || true

echo "=== run parent & head B200 emulated A/B in parallel ==="
OUT_ABS=$(cd .scratch/out/ab_ptx && pwd)
(
  export NVGPU_LEAN_GPU=b200 NVGPU_LEAN_TIMED=rime_loops NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=6
  export AB_TAG=parent AB_OUT_DIR="$OUT_ABS" AB_RUN_GPU=1
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_parent" --ignored --nocapture ab_half_scatter_probe > .scratch/out/ab_parent_run.log 2>&1
) &
PID_P=$!
(
  export NVGPU_LEAN_GPU=b200 NVGPU_LEAN_TIMED=rime_loops NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_WORKERS=6
  export AB_TAG=head AB_OUT_DIR="$OUT_ABS" AB_RUN_GPU=1
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_head" --ignored --nocapture ab_half_scatter_probe > .scratch/out/ab_head_run.log 2>&1
) &
PID_H=$!
wait "$PID_P" && echo "PASS ab_parent" || { tail -n 30 .scratch/out/ab_parent_run.log; echo "FAIL ab_parent"; }
wait "$PID_H" && echo "PASS ab_head" || { tail -n 30 .scratch/out/ab_head_run.log; echo "FAIL ab_head"; }

echo "=== ptxas 13.4 + sibling hash A/B ==="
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
