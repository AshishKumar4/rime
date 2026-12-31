#!/bin/sh
# Usage: DEW_PTXAS=tools/ci/kept_ptxas.sh KEPT_PTXAS=<ptxas> PTXAS_KEPT=<directory> <what assembles PTX>
#
# ptxas, but for a module it assembled before for the same GPU, whose CUBIN and notes come from the directory. That is one
# ptxas binary's. Only what rime-ptx's `assemble_ptx` runs is kept, and no module that ptxas refuses.
set -eu

if [ $# != 7 ] || [ "$1 $3 $4 $6" != "--gpu-name -O3 -v -o" ]; then
  exec "$KEPT_PTXAS" "$@"
fi
gpu=$2 module=$5 cubin=$7

digest=$(sha256sum < "$module")
kept=$PTXAS_KEPT/$gpu-${digest%% *}
if [ -d "$kept" ]; then
  touch "$kept/cubin" "$kept/notes"
  cat "$kept/notes" >&2
  exec cp "$kept/cubin" "$cubin"
fi
new=$(mktemp -d "$PTXAS_KEPT/new.XXXXXX")
code=0
"$KEPT_PTXAS" "$@" 2> "$new/notes" || code=$?
cat "$new/notes" >&2
if [ "$code" = 0 ]; then
  cp "$cubin" "$new/cubin"
  # Two processes may assemble one module at once, and the first keeps it.
  mv -T "$new" "$kept" 2>/dev/null || [ -d "$kept" ]
fi
rm -rf "$new"
exit "$code"
