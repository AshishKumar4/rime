#!/usr/bin/env bash
set -euo pipefail
sh tools/aeneas_lean.sh --write
mkdir -p .scratch/out
git status --short rust/lean/Generated > .scratch/out/status.txt
if [ -s .scratch/out/status.txt ]; then
  git diff rust/lean/Generated > .scratch/out/generated.patch
  tar -czf .scratch/out/generated.tar.gz rust/lean/Generated
  cat .scratch/out/status.txt
fi
