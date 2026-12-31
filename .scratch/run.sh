#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out/ab_ptx

echo "=== setup CUDA 13.4 + ptxas + nccl + libclang ==="
uv venv -p 3.12 "$RUNNER_TEMP/cuda" > .scratch/out/cuda_setup.log 2>&1
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1 >> .scratch/out/cuda_setup.log 2>&1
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
  tail -n 30 .scratch/out/duplicates.log
  echo "FAIL duplicates"
fi

run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" > ".scratch/out/${name}.log" 2>&1; then
    echo "PASS $name"
  else
    tail -n 45 ".scratch/out/${name}.log"
    echo "FAIL $name"
  fi
}

run_case rime_ptx cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib -- \
  tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e \
  sm90_plus_half_atomic_add_emits_vectorized_noftz_and_matches_exact_semantics

run_case rime_xla cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib -- \
  stage4_tiled_fused_plans_compiles_prices_and_certifies_cross_template_chains \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains

run_case runtime_sh sh rust/crates/rime-runtime/test.sh

run_case clippy_all cargo clippy --manifest-path rust/Cargo.toml \
  -p rime-ptx -p rime-fusion -p rime-xla -p rime-pjrt -p rime-runtime -p rime-pjrt-cuda --lib -- -D warnings

echo "=== setup nvgpu-lean bundle ==="
(
  cd "$RUNNER_TEMP"
  curl -fsSL --retry 3 -o bundle.tar.gz "https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-5ef18eff0357/nvgpu-lean-bundle.tar.gz"
  echo "b17db43c369e298ac64f2682d127c9680baa6d10acea245ff14531e4893364a5  bundle.tar.gz" | sha256sum -c -
  tar xzf bundle.tar.gz
) > .scratch/out/nvgpu_setup.log 2>&1

echo "=== build head + parent ab_half_scatter ==="
mkdir -p rust/crates/rime-pjrt-cuda/examples
cp .scratch/ab_half_scatter.rs rust/crates/rime-pjrt-cuda/examples/ab_half_scatter.rs
cargo build --manifest-path rust/Cargo.toml -p rime-pjrt-cuda --example ab_half_scatter --release > .scratch/out/build_head_ab.log 2>&1
HEAD_BIN="$CARGO_TARGET_DIR/release/examples/ab_half_scatter"
cp "$HEAD_BIN" "$RUNNER_TEMP/ab_head"

PARENT_WT="$RUNNER_TEMP/parent_wt"
git worktree add --detach "$PARENT_WT" 2c430a6f8 > .scratch/out/wt.log 2>&1
mkdir -p "$PARENT_WT/rust/crates/rime-pjrt-cuda/examples"
cp .scratch/ab_half_scatter.rs "$PARENT_WT/rust/crates/rime-pjrt-cuda/examples/ab_half_scatter.rs"
cargo build --manifest-path "$PARENT_WT/rust/Cargo.toml" -p rime-pjrt-cuda --example ab_half_scatter --release > .scratch/out/build_parent_ab.log 2>&1
cp "$CARGO_TARGET_DIR/release/examples/ab_half_scatter" "$RUNNER_TEMP/ab_parent"
git worktree remove --force "$PARENT_WT" || true

echo "=== run parent & head B200 emulated A/B in parallel ==="
OUT_ABS=$(cd .scratch/out/ab_ptx && pwd)
(
  export NVGPU_LEAN_GPU=b200
  export NVGPU_LEAN_TIMED=rime_loops
  export NVGPU_LEAN_VERBOSE=1
  export NVGPU_LEAN_WORKERS=6
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_parent" parent "$OUT_ABS" gpu > .scratch/out/ab_parent_run.log 2>&1
) &
PID_P=$!
(
  export NVGPU_LEAN_GPU=b200
  export NVGPU_LEAN_TIMED=rime_loops
  export NVGPU_LEAN_VERBOSE=1
  export NVGPU_LEAN_WORKERS=6
  . "$RUNNER_TEMP/nvgpu-lean/env.sh"
  "$RUNNER_TEMP/ab_head" head "$OUT_ABS" gpu > .scratch/out/ab_head_run.log 2>&1
) &
PID_H=$!
wait "$PID_P" && echo "PASS ab_parent" || echo "FAIL ab_parent"
wait "$PID_H" && echo "PASS ab_head" || echo "FAIL ab_head"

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
