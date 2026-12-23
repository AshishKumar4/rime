#!/bin/sh
# As the user, once per environment (.armada.json): all that the Lean gate (tools/aeneas_lean.sh) reads of a machine, in
# .venv-lean, which a run of it finds read-only: Charon and its Rust, Aeneas, Lean, and Lake's packages, built.
set -eu
uv venv -q --python 3.13 .venv-lean
export DEW_VERIFY_HOME="$PWD/.venv-lean/verify" DEW_RUST_HOME="$PWD/.venv-lean/rust"
# Mathlib's downloaded archives, unpacked into its package, are nothing a run reads.
MATHLIB_CACHE_DIR=$(mktemp -d)
export MATHLIB_CACHE_DIR
sh tools/aeneas_lean.sh --setup
rm -rf "$MATHLIB_CACHE_DIR" "$DEW_VERIFY_HOME"/opam*
# What the proofs import of the packages, Mathlib's part of which came built.
export ELAN_HOME="$DEW_VERIFY_HOME/elan" LAKE_ARTIFACT_CACHE=false PATH="$DEW_VERIFY_HOME/elan/bin:$PATH"
cd rust/lean
# shellcheck disable=SC2046 # one module a word
lake build -q $(find . -path ./.lake -prune -o -name '*.lean' -exec sed -nE 's/^(public )?import (all )?([A-Za-z0-9_.]+)$/+\3/p' {} + |
  grep -vE '^\+(Rime|Lean$|Std|Init)' | sort -u)
