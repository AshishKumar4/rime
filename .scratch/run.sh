#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
sh tools/aeneas_lean.sh --extract 2>&1 | tee .scratch/out/extract.log
git diff -- rust/lean/Generated > .scratch/out/extraction.patch
git diff --stat -- rust/lean/Generated | tee .scratch/out/extraction_stat.txt
sh tools/aeneas_lean.sh --check 2>&1 | tee .scratch/out/check.log
