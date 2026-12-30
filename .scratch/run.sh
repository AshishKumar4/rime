#!/usr/bin/env bash
set -euo pipefail
export DEW_RUST_HOME="${DEW_RUST_HOME:-$HOME/.cache/dew/rust}"
export RUSTUP_HOME="$DEW_RUST_HOME/rustup"
export CARGO_HOME="$DEW_RUST_HOME/cargo"
export CARGO_TARGET_DIR="$DEW_RUST_HOME/target"
export PATH="$CARGO_HOME/bin:$PATH"
sh tools/rust_toolchain.sh true

uv venv -p 3.12 "$RUNNER_TEMP/ptxas-venv"
uv pip install --python "$RUNNER_TEMP/ptxas-venv/bin/python" nvidia-cuda-nvcc==13.4.92
export DEW_PTXAS="$("$RUNNER_TEMP/ptxas-venv/bin/python" -c "import importlib.util, os, pathlib; spec = importlib.util.find_spec('nvidia.cu13'); p = next(pathlib.Path(os.path.abspath(loc)) / 'bin' / 'ptxas' for loc in spec.submodule_search_locations if (pathlib.Path(os.path.abspath(loc)) / 'bin' / 'ptxas').is_file()); print(p)")"
export DEW_REQUIRE_PTXAS=1
echo "Using ptxas: $DEW_PTXAS ($("$DEW_PTXAS" --version | tr '\n' ' '))"

TMP_ENV="$RUNNER_TEMP/pkg.env"
TMP_PATH="$RUNNER_TEMP/pkg.path"
: > "$TMP_ENV"
: > "$TMP_PATH"
GITHUB_ENV="$TMP_ENV" GITHUB_PATH="$TMP_PATH" python3 tools/ci/setup_env.py --mode packages
set -a
source "$TMP_ENV"
set +a
while IFS= read -r p; do
  [ -n "$p" ] && export PATH="$p:$PATH"
done < "$TMP_PATH"

(cd rust && cargo check --release --workspace --tests)

FAIL=0
run_suite() {
  echo "=== SUITE: $* ==="
  if ! (cd rust && "$@"); then
    echo "!!! FAILED SUITE: $*"
    FAIL=1
  fi
}

run_suite cargo test --release -p rime-ptx --lib codegen::machine::
run_suite cargo test --release -p rime-ptx --lib codegen::cost::
run_suite cargo test --release -p rime-ptx --lib codegen::gemm::
run_suite cargo test --release -p rime-ptx --lib codegen::rows::
run_suite cargo test --release -p rime-ptx --lib codegen::recurrence::chunk_fwd::
run_suite cargo test --release -p rime-ptx --lib codegen::attention::
run_suite cargo test --release -p rime-fusion --lib
run_suite cargo test --release -p rime-xla --lib
run_suite cargo test --release -p rime-xla --test ptxas_xla_cert -- --nocapture
run_suite cargo test --release -p rime-ptx --test ptxas_codegen_cert -- ptxas_accepts_stage4_gemm ptxas_accepts_rows ptxas_accepts_recurrence_steps ptxas_accepts_attention ptxas_accepts_decode --nocapture

if [ "$FAIL" -ne 0 ]; then
  echo "ONE OR MORE SUITES FAILED"
  exit 1
fi

mkdir -p .scratch/out
python rust/packaging/release.py wheel --glibc 2.39 --out-dir .scratch/out
ls -lh .scratch/out
sha256sum .scratch/out/*.whl
python3 - <<'PY'
import glob, hashlib, zipfile
for whl in sorted(glob.glob(".scratch/out/*.whl")):
    with zipfile.ZipFile(whl) as zf:
        for member in ["rime/_rime.abi3.so", "rime/librime_xla.so"]:
            data = zf.read(member)
            print(f"WHEEL_MEMBER {whl} {member} bytes={len(data)} sha256={hashlib.sha256(data).hexdigest()}")
PY
