#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$PWD/.scratch/out"
mkdir -p "$OUT_DIR"
base=35cdfb58abab3d0f2702ac459ef78ad7e172fbaf
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
  git fetch --no-tags --depth=2 origin "$GITHUB_SHA" "$base"
  export NVGPU_LEAN_WORKERS=$(nproc)
  export CARGO_TARGET_DIR=$DEW_RUST_HOME/target
fi
tip=$(git rev-parse HEAD^)
workers=${NVGPU_LEAN_WORKERS:?}
echo "base=$base tip=$tip workers=$workers"
BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-3ab963358bc6/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="e6ec4be44e3dfe913f8e699eae2d4c6691c0312899ff83b1aff7dac073448228"
if [ ! -f "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh" ]; then
  curl -fsSL -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
  printf "%s %s\n" "$BUNDLE_URL" "$BUNDLE_SHA" > "$OUT_DIR/release.txt"
  echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
  mkdir -p "$RUNNER_TEMP/nvgpu-extract"
  tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"
fi

export UV_LINK_MODE=copy
if [ ! -x "$RUNNER_TEMP/cuda/bin/python" ]; then
  uv venv -p 3.12 "$RUNNER_TEMP/cuda"
  uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
    nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
    nvidia-cuda-nvcc==13.4.92 nvidia-cuda-nvdisasm==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
fi
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export DEW_NVDISASM="$site/nvidia/cu13/bin/nvdisasm"
"$DEW_NVDISASM" --version
export PATH="$site/nvidia/cu13/bin:$PATH"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
export BINDGEN_EXTRA_CLANG_ARGS="-include stdint.h -isystem $(gcc -print-file-name=include)"
export PATH="$RUNNER_TEMP/cuda/bin:$PATH"
export CARGO_BUILD_JOBS=$((workers / 2))
export RUST_TEST_THREADS=$CARGO_BUILD_JOBS
parent="$RUNNER_TEMP/parent"
git worktree add --detach "$parent" "$base"
trap 'git worktree remove --force "$parent"' EXIT
git diff --numstat --no-renames "$base" "$tip" > "$OUT_DIR/footprint.tsv"
export DEW_PTXAS
# Build both sides of exactly the same harness, outside the source trees.
build_probe() {
    local root=$1 target=$2 kind=$3
    local probe_dir="$RUNNER_TEMP/$kind-probe"
    mkdir -p "$probe_dir/src"
    cp .scratch/probe.rs "$probe_dir/src/lib.rs"
    cat > "$probe_dir/Cargo.toml" <<EOF
[package]
name = "matrix"
version = "0.1.0"
edition = "2024"
[dependencies]
rime-runtime = { path = "$root/rust/crates/rime-runtime" }
rime-ptx = { path = "$root/rust/crates/rime-ptx" }
rime-facts = { path = "$root/rust/crates/rime-facts" }
rime-xla = { path = "$root/rust/crates/rime-xla", default-features = false }
EOF
    cp "$root/rust/Cargo.lock" "$probe_dir/Cargo.lock"
    CARGO_TARGET_DIR="$target" sh tools/rust_toolchain.sh cargo test --release --manifest-path "$probe_dir/Cargo.toml" --lib --no-run --message-format=json-render-diagnostics \
       | python3 -c 'import json, sys
bins = [x["executable"] for x in map(json.loads,sys.stdin) if x.get("executable") and x.get("target",{}).get("name")=="matrix"]
assert len(bins)==1, bins
print(*bins)' > "$OUT_DIR/$kind.bin"
}
capture() {
    local label="$1"
    shift
    "$@" > "$OUT_DIR/$label.log" 2>&1 || { echo "$label failed"; tail -100 "$OUT_DIR/$label.log"; return 1; }
    echo "$label passed"
}
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
    # Validate the external ABI and assemble representative PTX. Leave all timed work on Spot.
    export CARGO_BUILD_JOBS=$workers
    capture head_build build_probe "$PWD" "$CARGO_TARGET_DIR" head
    . "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
    export NVGPU_LEAN_GPU=b300 TSIM_DUMP_HASHES_ONLY=1 PTX_SAVE_DIR="$RUNNER_TEMP/head_b300"
    capture digest "$(cat "$OUT_DIR/head.bin")" --test-threads=1 --nocapture
    for path in "$PTX_SAVE_DIR"/*.ptx; do
        "$DEW_PTXAS" -v -arch=sm_103a "$path" -o /dev/null
    done
    exit 0
fi
fail=0
capture duplicates python3 tools/duplicates.py --base "$base" &
dupid=$!
capture parent_build build_probe "$parent" "$RIME_SCRATCH_CACHE/rust/target-rime-foundation-parent" parent &
pid=$!
capture head_build build_probe "$PWD" "$CARGO_TARGET_DIR" head &
hid=$!
capture clippy env CARGO_BUILD_WARNINGS=deny sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml --all-targets --release --locked --keep-going &
cid=$!
wait "$dupid" || fail=1
build_failed=0
wait "$hid" || build_failed=1
wait "$pid" || build_failed=1
if [[ $build_failed == 0 ]]; then
    (
      . "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
      export NVGPU_LEAN_TIMED=rime NVGPU_LEAN_VERBOSE=1
      python3 .scratch/measure.py "$OUT_DIR" "$RUNNER_TEMP" "$workers"
    ) &
    mid=$!
else
    fail=1
fi
wait "$cid" || fail=1
capture tests env RIME_AUDIT=1 sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml --locked -p rime-algebra -p rime-fusion -p rime-ptx -p rime-xla -p rime-schedule -p rime-pjrt -p rime-facts --lib --test ptxas_codegen_cert --no-fail-fast -- \
    remat:: gbdt::tests:: quote::tests:: partition_milp:: boundary_fusion:: tiled_fused cost::tests:: fused_dag:: product_fusion:: row_hook_fusion:: \
    stage6_recognizes_compiles tiled_p2_tma_ring_cycle fuses_stats_only_rmsnorm shared_prologue_node recognizes_rmsnorm_swiglu declined_candidates unwraps_real_xla regression_fixes_all_soundness row_hook_fusion_covers batched_dot_and_global fuses_f32_master_b_kn stage5_preserves_decode dag_undo_restores rewrite_graphs_parallel rewrite_graph_with_highs_oracle batch_dag_commit rewrite_graph_with_tile_loops composed_rms_split_fusion plan_seconds_milp stage4_attention stage4_decode b300_and_h100_causal bshd_passes_keep \
    stage4_gemm::tests:: product_price residual2 cross_template hooked_gemm:: \
    attention::plan::tests:: rows_occupancy_targets physical_transfer coalesced_residual \
    ptxas_accepts_cute ptxas_accepts_specialized_gemm ptxas_accepts_attention ptxas_accepts_decode || fail=1
# Identical regression functions, inserted exclusively into existing test modules.
python3 - "$parent" <<'PY'
from pathlib import Path
import sys
def prod_witness(file, first, end, anchor=None, indent="    "):
    path = Path("rust/crates")/file
    base = Path(sys.argv[1])/path
    head = path.read_text()
    old = base.read_text()
    test = indent+"#[test]\n"+indent+"fn "
    start = head.index(test+first)
    final = head.index(test+end, start+1)
    insert = test+(anchor or end)
    assert old.count(insert)==1, (insert,path)
    if test+first in old:
        left = old.index(test+first)
        old = old[:left] + old[old.index(insert, left+1):]
    base.write_text(old.replace(insert,head[start:final]+insert))
prod_witness("rime-fusion/src/lib.rs", "rewrite_graphs_parallel_matches", "row_hook_fusion_covers_gated_read_gather_row")
prod_witness("rime-facts/src/gbdt.rs", "physical_features_charge", "feature_extractor_produces")
prod_witness("rime-ptx/src/codegen/cost.rs", "attention_price_matches", "physical_transfer_distinguishes", "no_legal_attention_tile")
prod_witness("rime-algebra/src/remat/tests.rs", "staggered_sibling", "interleaved_backward", indent="")
prod_witness("rime-xla/src/stage4_tiled_fused.rs", "streamed_intermediate_values", "stage4_tiled_fused_plans")
prod_witness("rime-fusion/src/tiled_fused.rs", "transposed_batched_contractions", "routed_token_domain", "tiled_fused_recognizes")
prod_witness("rime-fusion/src/boundary_fusion.rs", "paired_checkpoint", "source_sum_slots", "fuses_scaled_elementwise_prologue")
PY
red=0
CARGO_TARGET_DIR="$RIME_SCRATCH_CACHE/rust/target-rime-foundation-parent" sh tools/rust_toolchain.sh cargo test --manifest-path "$parent/rust/Cargo.toml" --release --locked -p rime-algebra -p rime-fusion -p rime-xla -p rime-ptx -p rime-facts --lib --no-fail-fast -- physical_features_charge attention_price_matches staggered_sibling rewrite_graphs_parallel_matches streamed_intermediate_values streamed_projection transposed_batched_contractions connected_norm_gate flattened_gqa paired_checkpoint residual_adjoint_rounds > "$OUT_DIR/parent_red.log" 2>&1 || red=$?
grep -E ' FAILED$|^error|test result:' "$OUT_DIR/parent_red.log"|tail -22|cut -c1-245
if [[ $red != 101 || $(grep -c '^test .* FAILED$' "$OUT_DIR/parent_red.log") != 11 ]]; then fail=1; fi
if [[ -n ${mid:-} ]]; then wait "$mid" || fail=1; fi
exit "$fail"
