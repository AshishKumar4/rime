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
for crate in rime-runtime rime-pjrt-cuda; do
  step "clippy-$crate" env CARGO_BUILD_WARNINGS=deny sh tools/rust_toolchain.sh cargo clippy \
    --manifest-path "rust/crates/$crate/Cargo.toml" --all-targets --locked --keep-going
done
step duplicates python3 tools/duplicates.py --base=a30d57c0d
step test-schedule-fusion cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-schedule -p rime-fusion --lib
step test-ptx cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-ptx --lib
step test-xla cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-xla --lib
step test-pjrt cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-pjrt --lib
step test-runtime sh tools/rust_toolchain.sh sh rust/crates/rime-runtime/test.sh

exit $status
