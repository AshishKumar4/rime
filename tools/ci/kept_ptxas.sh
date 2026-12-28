#!/bin/sh
# Usage: DEW_PTXAS=tools/ci/kept_ptxas.sh KEPT_PTXAS=<ptxas> PTXAS_KEPT=<directory> <what assembles PTX>
#
# ptxas, but for a module it assembled before under the same flags, whose CUBIN and notes come from the directory. That is
# one ptxas binary's. A module it refuses is not kept.
set -eu

flags='' module='' cubin='' before=''
for arg; do
  case $before:$arg in
    -o:*) cubin=$arg ;;
    *:-o) ;;
    *:*.ptx) module=$arg ;;
    *) flags="$flags $arg" ;;
  esac
  before=$arg
done
if [ -z "$module" ] || [ -z "$cubin" ]; then
  exec "$KEPT_PTXAS" "$@"
fi

kept=$PTXAS_KEPT/$({ printf '%s\n' "$flags"; cat "$module"; } | sha256sum | cut -c1-64)
if [ -d "$kept" ]; then
  touch "$kept"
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
