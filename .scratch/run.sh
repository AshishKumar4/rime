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
python3 - <<'PY'
from pathlib import Path
f=Path("rust/crates/rime-ptx/src/codegen/cost.rs")
x=f.read_text()
at="    Ok(Some((key + clear, on_chip)))"
assert x.count(at)==1
x=x.replace(at,"""
    if let [(work, (n,res,t,shared),live,shown,serial,ilp)] = main {
        let sku = pricing_sku(facts.target_sm).unwrap();
        let target = priced_target(facts).unwrap();
        let a = launch_features(work,(*n,*res,*t,*shared), *live,*shown,None);
        let gap = target.spec().launch_seconds().unwrap_or_default();
        let path = rime_facts::work::path(work,target.spec());
        let slots = n.div_euclid(i64::from(facts.multiprocessors)) + i64::from(n.rem_euclid(i64::from(facts.multiprocessors))>0);
        let actual = (*res).min(slots);
        let mut b = a.clone();
        b.resident = actual as u64;
        let floor = |e: &LaunchFeatureInput| rime_facts::gbdt::extract_residual_features(sku, std::slice::from_ref(e),Some(base),None).unwrap().0;
        let price = |e: &LaunchFeatureInput| quote(sku,attention_family(req),std::slice::from_ref(e),base).unwrap();
        let om = price(&b);
        let fp = floor(&b);
        let mut vals = Vec::new();
        for r in [64.,96.,112.,128.,160.,192.,224.] {
            b.live_regs=r;
            vals.push((price(&b)*1e9).round() as u64);
        }
        eprintln!("PW {sku} {:?} B{} S{} D{} H{}-{} {} {} {} {} {} {} {} {} {} {} {} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:?} {:.3} {:.2} {:.2} {:.2} {:?}",
            req.kind,req.batch,req.seq_q,req.head_dim,req.num_q_heads*grid_z.0,req.num_kv_heads*grid_z.1,
            plan.block_q,plan.block_kv,plan.stages,plan.cluster_ctas,n,shown,res,actual,t,live,shared,
            1e6*base,1e6*path,1e6*gap,1e6*clear,1e6*key,1e6*om,1e6*floor(&a),1e6*fp,vals,*ilp,
            work.shared_bytes / 1024.,work.device_bytes / 1024.,work.compulsory_l2()/1024., serial.is_some());
    }
""" + at)
f.write_text(x)
PY
capture head_build build_probe "$PWD" "$CARGO_TARGET_DIR" head
. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export TSIM_DUMP_HASHES_ONLY=1
for gpu in h100 b200 b300; do
   export NVGPU_LEAN_GPU=$gpu
   capture "$gpu" "$(cat "$OUT_DIR/head.bin")" --test-threads=1 --nocapture
done
RIME_AUDIT=1 sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml --locked -p rime-ptx --lib -- a_hopper_tile_holds_its_output --nocapture >"$OUT_DIR/hopper.log" 2>&1 || grep -E 'FAILED|error' "$OUT_DIR/hopper.log"
