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
if [ -f .scratch/lean ]; then
  if ! compgen -G "$HOME/.cache/dew/verify/aeneas-build-*/aeneas" >/dev/null; then
    sudo apt-get update && sudo apt-get install -y --no-install-recommends libgmp-dev m4 pkg-config
  fi
  sh tools/aeneas_lean.sh --write > /dev/null 2>&1 || true
  git diff -- rust/lean/Generated > .scratch/out/extracted.patch
  git diff --stat -- rust/lean/Generated
  sed 's/^/EXTRACTED /' .scratch/out/extracted.patch
  step "lean" sh tools/aeneas_lean.sh
fi
exit $status
