#!/usr/bin/env bash
set -uo pipefail
mkdir -p .scratch/out
sh tools/aeneas_lean.sh --extract > .scratch/out/extract.log 2>&1; echo "extract exit $?" >> .scratch/out/status.txt
git diff -- rust/lean/Generated > .scratch/out/generated.diff
sh tools/aeneas_lean.sh --check > .scratch/out/check.log 2>&1; echo "check exit $?" >> .scratch/out/status.txt
grep -n "error" .scratch/out/check.log | head -50 > .scratch/out/errors.txt
sed -n "/error: Rime/,+60p" .scratch/out/check.log | head -400 > .scratch/out/goals.txt
