#!/usr/bin/env bash
# GemmOpus-6's GEMM checks: clippy, the GEMM/staging/hooks and rime-xla GEMM tests, ptxas certification.
set -uo pipefail
mkdir -p .scratch/out
uv venv --seed -p 3.12 "$RUNNER_TEMP/venv"
uv pip install --python "$RUNNER_TEMP/venv/bin/python" nvidia-cuda-nvcc==13.4.92
export DEW_PTXAS=$("$RUNNER_TEMP/venv/bin/python" -c 'import importlib.util, pathlib; s = importlib.util.find_spec("nvidia.cu13"); print(next(pathlib.Path(l) / "bin" / "ptxas" for l in s.submodule_search_locations if (pathlib.Path(l) / "bin" / "ptxas").is_file()))')
export DEW_REQUIRE_PTXAS=1 PYO3_PYTHON="$RUNNER_TEMP/venv/bin/python"
status=0
step() { echo "::group::$1"; shift; "$@" || { echo "STEP FAILED: $*"; status=1; }; echo "::endgroup::"; }
sh tools/rust_toolchain.sh rustup component add clippy
FILTER=a_grouped_gemm_runs_its_element_program_at_every_element
export RIME_WAIT_DEBUG=1 RIME_COV_DEBUG=1
if [ -n "$FILTER" ]; then
  step "focused" timeout --signal=KILL 1800 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --lib --no-fail-fast -- "$FILTER" --nocapture
  exit $status
fi
step clippy sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml -p rime-ptx -p rime-xla -p rime-py --all-targets --locked -- -D warnings
step "rime-ptx gemm+hooks" timeout --signal=KILL 1800 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --lib --no-fail-fast -- codegen::gemm codegen::hooks
step "rime-xla gemm" timeout --signal=KILL 900 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-xla --release --locked --lib --no-fail-fast -- stage4_gemm
step "ptxas cert" timeout --signal=KILL 1800 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --test ptxas_codegen_cert -- --nocapture
exit $status
