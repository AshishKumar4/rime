#!/usr/bin/env bash
set -euo pipefail
source <(python3 -c '
import subprocess, sys
out = subprocess.check_output([sys.executable, "tools/ci/setup_env.py", "--mode", "test-run"], text=True)
' 2>/dev/null || true)
python3 tools/ci/setup_env.py --mode test-run
if [ -n "${GITHUB_ENV:-}" ] && [ -f "$GITHUB_ENV" ]; then
  set -a
  source "$GITHUB_ENV"
  set +a
fi
export PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
export CARGO_HOME="$HOME/.cache/dew/rust/cargo"
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --test gemm_rc19_diag -- --nocapture
