#!/usr/bin/env bash
# Rime's Lean proofs at this commit (tools/aeneas_lean.sh --proofs), on the Spot machine: the toolchains, Lake's
# packages and Rime's own built modules kept in the node's store between runs, so a run rebuilds only what changed.
# Then the probes in .scratch/*.lean, each against the built modules.
set -uo pipefail
mkdir -p .scratch/out
# Mathlib's cache unpacks thousands of files at once.
ulimit -n "$(ulimit -Hn)"
echo "open files: $(ulimit -n), cores: $(nproc)"
keep=${RIME_SCRATCH_CACHE:?}/lean-rime-runtime-21578
mkdir -p "$keep/verify" "$keep/build" rust/lean/.lake
export DEW_VERIFY_HOME=$keep/verify
rm -rf rust/lean/.lake/build
mv "$keep/build" rust/lean/.lake/build
trap 'rm -rf "$keep/build"; mv rust/lean/.lake/build "$keep/build"' EXIT
began=$(date +%s)
sh tools/aeneas_lean.sh --proofs > .scratch/out/lean.txt 2>&1
status=$?
echo "aeneas_lean.sh --proofs exited $status after $(( $(date +%s) - began )) s"
grep -n "error\|✖\|sorry\|warning" .scratch/out/lean.txt | grep -v "^.*trace: " | head -n 200
tail -n 40 .scratch/out/lean.txt
export ELAN_HOME=$DEW_VERIFY_HOME/elan PATH=$DEW_VERIFY_HOME/elan/bin:$PATH
(cd rust/lean && lake build NV.Async.Tcgen05 Mathlib.Tactic.SplitIfs > ../../.scratch/out/probe-deps.txt 2>&1) || tail -n 30 .scratch/out/probe-deps.txt
for probe in .scratch/*.lean; do
  [ -f "$probe" ] || continue
  echo "=== $probe"
  (cd rust/lean && timeout 1200 lake env lean "../../$probe") > ".scratch/out/$(basename "$probe" .lean).txt" 2>&1
  echo "exit $?"
  head -c 60000 ".scratch/out/$(basename "$probe" .lean).txt"
done
exit $status
