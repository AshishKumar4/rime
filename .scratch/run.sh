#!/usr/bin/env bash
# Targeted checks of the work head (this commit but for .scratch) on the Spot machine: clippy over the workspace with
# warnings denied, the library tests of every crate it changes, the runtime's stand-in driver tests (test.sh), the
# duplicate gate against main, and what PDL costs a kernel alone on nvgpu-lean's timed B300, B200 and H100, with
# ptxas 13.4's registers and spills for each kernel as the head and as main emit it.
set -uo pipefail
mkdir -p .scratch/out/ptx
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
export CARGO_TERM_COLOR=never
status=0
step() {
  local name=$1
  shift
  local began
  began=$(date +%s)
  "$@" > ".scratch/out/$name.txt" 2>&1
  local s=$?
  echo "=== $name exited $s after $(( $(date +%s) - began )) s"
  if [ "$s" != 0 ]; then
    status=1
    grep -n "^error\|^warning\|FAILED\|panicked\|test result: FAILED\|^failures:" ".scratch/out/$name.txt" | head -n 120
    tail -n 40 ".scratch/out/$name.txt"
  else
    grep "test result:" ".scratch/out/$name.txt" | tail -n 8
  fi
}
cargo() { sh tools/rust_toolchain.sh cargo "$@"; }

uv venv -q -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install -q --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH=$site/nvidia/cu13 DEW_PTXAS=$site/nvidia/cu13/bin/ptxas LIBCLANG_PATH=$site/clang/native
export NCCL_PATH=$site/nvidia/nccl

sh tools/rust_toolchain.sh rustup component add clippy > /dev/null 2>&1
step clippy env CARGO_BUILD_WARNINGS=deny sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml \
  --all-targets --release --locked --keep-going
step duplicates python3 tools/duplicates.py --base=a30d57c0d
step test-schedule-fusion cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-schedule -p rime-fusion --lib
step test-ptx cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-ptx --lib -- cute:: loops:: abi::
step test-xla cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-xla --lib -- stage4_tiled_fused
step test-pjrt cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-pjrt --lib
step test-runtime sh tools/rust_toolchain.sh sh rust/crates/rime-runtime/test.sh
# Which change the randomized equivalence tests fail on: again without constant Case/While folding.
sed -i 's/^    fold_constant_control_flow(program, protected)?;$/    let _ = (fold_constant_control_flow, protected);/' rust/crates/rime-pjrt/src/simplify.rs
step test-pjrt-unfolded cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-pjrt --lib -- \
  programs_compute_the_same partition::tests::programs_compute_the_same_however_they_are_split
git checkout -- rust/crates/rime-pjrt/src/simplify.rs

# PDL alone on the timed devices.
bundle=https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-c492b899f63f
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu.tar.gz" "$bundle/nvgpu-lean-bundle.tar.gz"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu.sha256" "$bundle/nvgpu-lean-bundle.tar.gz.sha256"
if echo "$(cut -d' ' -f1 "$RUNNER_TEMP/nvgpu.sha256")  $RUNNER_TEMP/nvgpu.tar.gz" | sha256sum -c -; then
  tar xzf "$RUNNER_TEMP/nvgpu.tar.gz" -C "$RUNNER_TEMP"
  cp .scratch/pdl_probe.rs rust/crates/rime-runtime/tests/pdl_probe.rs
  step probe-build cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test pdl_probe --no-run
  for gpu in b300 b200 h100; do
    step "probe-$gpu" env NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_TIMED=rime NVGPU_LEAN_VERBOSE=1 PDL_PROBE_PTX=$PWD/.scratch/out/ptx \
      bash -c ". '$RUNNER_TEMP/nvgpu-lean/env.sh' && sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test pdl_probe -- --nocapture --test-threads=1"
  done
  rm -f rust/crates/rime-runtime/tests/pdl_probe.rs
  for ptx in .scratch/out/ptx/*.ptx; do
    [ -f "$ptx" ] || continue
    sm=${ptx%.ptx}
    sm=${sm##*.}
    echo "--- $(basename "$ptx"): $("$DEW_PTXAS" -arch="${sm/sm/sm_}" -v -o /dev/null "$ptx" 2>&1 | grep -o 'Used [0-9]* registers\|[0-9]* bytes spill stores\|[0-9]* bytes spill loads' | tr '\n' ' ')"
  done
else
  echo "nvgpu-lean bundle digest mismatch"
  status=1
fi
exit $status
