#!/usr/bin/env bash
# The wykey prefetch layout's Lean extraction and proofs: extract into rust/lean/Generated (Aeneas), keep the
# diff, then build and audit the proofs.
set -uo pipefail
mkdir -p .scratch/out
sh tools/aeneas_lean.sh --extract > .scratch/out/extract.log 2>&1; echo "extract exit $?" >> .scratch/out/status.txt
git diff -- rust/lean/Generated > .scratch/out/generated.diff
sh tools/aeneas_lean.sh --check > .scratch/out/check.log 2>&1; echo "check exit $?" >> .scratch/out/status.txt
tail -200 .scratch/out/check.log > .scratch/out/check-tail.log
