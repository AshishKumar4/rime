#!/bin/sh
# Rime's Lean 4 proofs, checked against the Rust that ships. Charon and Aeneas extract each crate's pinned
# chain (rust/lean/Generated/<Crate>/charon-args: the items Charon starts from and keeps opaque, one argument a
# line) into Lean, which must match the extraction checked in under rust/lean/Generated file for file; Lake then
# builds every proof, and Rime.Audit fails the build where a guarantee's theorem rests on anything but Lean's own
# axioms, where the extraction holds an axiom, and where a function reaches external models its guarantee does
# not trust:
#   sh tools/aeneas_lean.sh           # extract and compare, then build and audit
#   sh tools/aeneas_lean.sh --write   # extract into rust/lean/Generated, deleting what it no longer emits (and
#                                     # pinning lake-manifest.json), then build
#   sh tools/aeneas_lean.sh --setup   # install and fetch all it needs, checking nothing (CI's install)
#   sh tools/aeneas_lean.sh --check   # extract, compare, build and audit, fetching nothing (CI's check)
#   sh tools/aeneas_lean.sh --extract # extract into rust/lean/Generated as --write does, fetching and building nothing
# The proofs are of the extraction checked in, so CI checks that and them at once, on two machines, each of which
# installs what its half needs (with --check, nothing):
#   sh tools/aeneas_lean.sh --extraction   # extract and compare
#   sh tools/aeneas_lean.sh --proofs       # build and audit
# Everything is installed once a machine under ${DEW_VERIFY_HOME:-~/.cache/dew/verify}, under its lock: Charon
# and its nightly from the Aeneas release of the revision Lake's dependency pins (tools/rust_toolchain.sh's
# rustup); Aeneas built from that revision with rust/lean/aeneas-ieee754.patch (Rust floats as
# rust/lean/Rime/Float/Model.lean's IEEE 754 data); elan, which installs the Lean that rust/lean/lean-toolchain
# names; and Lake's packages, Mathlib's downloaded build among them. A crate's extraction is kept there too (or under
# $DEW_EXTRACTED), by the crate's own build (tools/rust_inputs.py's `crate-digest`) and the pins it is made with, and
# made again only as one of them changes. Lake keeps Rime's built proofs in its own cache (rust/lean/lakefile.toml).
set -eu
opam_version=2.6.1
ocaml_version=5.3.0
elan_version=v4.5.0
write=false
setup=true
check=true
extract=true
prove=true
for argument in "$@"; do
  case $argument in
    --write) write=true ;;
    --setup) check=false ;;
    --check) setup=false ;;
    --extract) write=true setup=false prove=false ;;
    --extraction) prove=false ;;
    --proofs) extract=false ;;
    *) echo "aeneas_lean.sh: unknown argument $argument" >&2; exit 2 ;;
  esac
done
tools=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$tools")
lean=$root/rust/lean
# The Aeneas revision is Lake's: the one rust/lean/lakefile.toml's `aeneas` requirement names, which
# lake-manifest.json's `aeneas` package must resolve to, from the same repository and directory (--write
# updates the manifest). The extractor is that revision's release, each archive's SHA-256 pinned here a
# revision at a time: a revision with no release pinned, or a manifest resolving another, fails.
# What the commit's own pins get wrong (a lakefile or manifest that does not parse or does not name aeneas
# once, a manifest resolving another Aeneas, a revision with no release pinned) is refused with exit 3, the
# commit's red; any other failure (no Python, a file that cannot be read, a download) is the machine's.
aeneas_rev=$(python3 - "$lean" "$write" <<'EOF'
import json
import sys
import tomllib

lean, write = sys.argv[1], sys.argv[2] == "true"


def refused(why):
    print(f"aeneas_lean.sh: {why}", file=sys.stderr)
    sys.exit(3)


def table(value, where):
    if not isinstance(value, dict):
        refused(f"{where} is not a table")
    return value


def aeneas(entries, where):
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        refused(f"{where} is not a list of tables")
    named = [entry for entry in entries if entry.get("name") == "aeneas"]
    if len(named) != 1:
        refused(f"{where} names aeneas {len(named)} times, not once")
    return named[0]


def parsed(name, parse):
    """`name`'s document, a table: its syntax and its shape the commit's to get right, its reading not."""
    with open(f"{lean}/{name}") as f:
        text = f.read()
    try:
        return table(parse(text), name)
    except ValueError as error:  # tomllib's and json's decode errors
        refused(f"{name} does not parse: {error}")


required = aeneas(parsed("lakefile.toml", tomllib.loads).get("require", []), "lakefile.toml's [[require]]")
source = table(required.get("git", {}), "lakefile.toml's aeneas git")
pinned = {"url": source.get("url"), "subDir": source.get("subDir"), "rev": required.get("rev")}
if not write:
    manifest = parsed("lake-manifest.json", json.loads)
    locked = aeneas(manifest.get("packages", []), "lake-manifest.json's packages")
    resolved = {key: locked.get(key) for key in pinned}
    if resolved != pinned:
        refused(f"lake-manifest.json resolves aeneas to {resolved}, not lakefile.toml's {pinned} "
                "(run --write)")
print(pinned["rev"])
EOF
)
case $aeneas_rev in
  b89ab1eb38812ae8d668fae9974bbb92ca3eb37f)
    aeneas_tag=nightly-2026.12.15-b89ab1e
    aeneas_sha_x86_64=a1362b9955f1cd5540984419cb855776828a4ff938abc87139e9030473c2bbc2
    aeneas_sha_aarch64=a326434eb3eae1569f3a213f6d2fc1280d50d020741f149b610f5bf471ddc1c3 ;;
  *) echo "aeneas_lean.sh: no Aeneas release pinned for lakefile.toml's revision '$aeneas_rev'" >&2; exit 3 ;;
esac
case $aeneas_tag in
  *-"$(echo "$aeneas_rev" | cut -c1-7)") ;;
  *) echo "aeneas_lean.sh: release $aeneas_tag is not of revision $aeneas_rev" >&2; exit 3 ;;
esac
case $(uname -m) in
  x86_64) arch=x86_64 opam_arch=x86_64 elan_triple=x86_64-unknown-linux-gnu
    aeneas_sha=$aeneas_sha_x86_64
    opam_sha=b533d393a6967150d6ef41cb3d71e147e93ecbabeb59e921aa412c0ae79ebe3d
    elan_sha=797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4 ;;
  aarch64) arch=aarch64 opam_arch=arm64 elan_triple=aarch64-unknown-linux-gnu
    aeneas_sha=$aeneas_sha_aarch64
    opam_sha=8b24ef2f3f44a31763f54878454fb52afa1f2db7e00abed58b8d4e7ee7e290a6
    elan_sha=bcbd317af7c5b6a14c55cbaa601045f4bd2513ec36ae38cc0764bd894e270695 ;;
  *) echo "aeneas_lean.sh: no toolchains pinned for $(uname -m)" >&2; exit 2 ;;
esac
home=${DEW_VERIFY_HOME:-$HOME/.cache/dew/verify}
rust_home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
patch=$lean/aeneas-ieee754.patch
mkdir -p "$home"

# fetch URL SHA256 FILE: FILE holds URL's bytes, which hash to SHA256.
fetch() {
  if [ -f "$3" ] && echo "$2  $3" | sha256sum -c --quiet - 2>/dev/null; then return 0; fi
  curl -fsSL --retry 3 -o "$3.part" "$1"
  if ! echo "$2  $3.part" | sha256sum -c --quiet -; then
    echo "aeneas_lean.sh: $1 does not hash to $2" >&2
    rm -f "$3.part"
    exit 1
  fi
  mv "$3.part" "$3"
}

release=$home/aeneas-$aeneas_tag
# The patched Aeneas is cached under every input it is built from: the commit, the patch, opam and OCaml.
build=$home/aeneas-build-$({ echo "$aeneas_rev $opam_version $ocaml_version"; cat "$patch"; } | sha256sum | cut -c1-16)
export OPAMROOT="$home/opam" OPAMYES=1 OPAMCOLOR=never OPAMCONFIRMLEVEL=unsafe-yes
export ELAN_HOME="$home/elan"
# Installed only by the setup (--check reads what it left).
if $setup && $extract; then (
  flock 9
  # Charon, its driver and the nightly it runs on, from the Aeneas release.
  if [ ! -x "$release/charon" ]; then
    fetch "https://github.com/AeneasVerif/aeneas/releases/download/$aeneas_tag/aeneas-linux-$arch.tar.gz" \
      "$aeneas_sha" "$home/aeneas-$aeneas_tag.tar.gz"
    mkdir -p "$release.part" && tar -xzf "$home/aeneas-$aeneas_tag.tar.gz" -C "$release.part"
    mv "$release.part" "$release"
    rm "$home/aeneas-$aeneas_tag.tar.gz"
  fi
  nightly=$(sed -n 's/^channel = "\(.*\)"/\1/p' "$release/rust-toolchain")
  if ! said=$(sh "$tools/rust_toolchain.sh" rustup toolchain install --no-self-update --profile minimal \
      --component rustc-dev,rust-src,llvm-tools "$nightly" 2>&1); then
    echo "$said" >&2
    exit 1
  fi
  # Aeneas, built from Lake's revision with the float patch, once per patch.
  if [ ! -x "$build/aeneas" ]; then
    fetch "https://github.com/ocaml/opam/releases/download/$opam_version/opam-$opam_version-$opam_arch-linux" \
      "$opam_sha" "$home/opam-$opam_version"
    chmod +x "$home/opam-$opam_version"
    opam="$home/opam-$opam_version"
    [ -d "$OPAMROOT" ] || "$opam" init --bare --disable-sandboxing -n -q
    "$opam" switch list -s 2>/dev/null | grep -qx "$ocaml_version" || "$opam" switch create -q "$ocaml_version"
    src=$build.src
    rm -rf "$src" && git clone -q https://github.com/AeneasVerif/aeneas "$src"
    git -C "$src" checkout -q "$aeneas_rev"
    git clone -q https://github.com/AeneasVerif/charon "$src/charon"
    git -C "$src/charon" checkout -q "$(tail -1 "$src/charon-pin")"
    git -C "$src" apply "$patch"
    "$opam" install -q --switch="$ocaml_version" "$src/src" "$src/charon" --deps-only
    (cd "$src/src" && "$opam" exec --switch="$ocaml_version" -- dune build ./main.exe)
    mkdir -p "$build" && cp "$src/src/_build/default/main.exe" "$build/aeneas"
    rm -rf "$src"
  fi
) 9>"$home/.lock"; fi
if $setup && $prove; then (
  flock 9
  if [ ! -x "$ELAN_HOME/bin/elan" ]; then
    fetch "https://github.com/leanprover/elan/releases/download/$elan_version/elan-$elan_triple.tar.gz" \
      "$elan_sha" "$home/elan-$elan_version.tar.gz"
    tar -xzf "$home/elan-$elan_version.tar.gz" -C "$home"
    "$home/elan-init" -y --no-modify-path --default-toolchain none > /dev/null
    rm "$home/elan-init" "$home/elan-$elan_version.tar.gz"
  fi
) 9>"$home/.lock"; fi


# Extract every pinned chain, then compare it with (or write it over) the extraction checked in. A module's
# directory holds its chain (charon-args), the handwritten models of what the chain calls but Aeneas does not
# translate (<Name>External.lean, one for each <Name>External template Aeneas emits) and what Aeneas emits
# (Types.lean, Funs.lean, the templates as <Name>.template), and nothing else: a file the extraction no longer
# accounts for is stale, and --write deletes it, as it does a module directory with no chain.
export RUSTUP_HOME="$rust_home/rustup" CARGO_HOME="$rust_home/cargo" PATH="$rust_home/cargo/bin:$ELAN_HOME/bin:$PATH"
# Every package Lake builds the proofs against and Mathlib's built files, kept for this machine (which one
# build at a time writes): Lake installs the Lean that rust/lean/lean-toolchain names through elan, clones the
# pinned packages and fetches Mathlib's build; and rust/'s locked dependencies, which Charon builds. The check
# then reads them with nothing more to fetch, Cargo offline.
mkdir -p "$home/lake-packages" "$lean/.lake"
[ -e "$lean/.lake/packages" ] || ln -s "$home/lake-packages" "$lean/.lake/packages"
# rust/'s locked dependencies are fetched whenever setup runs, a regeneration's (--write) too, whose Charon
# builds them offline as the check's does; Mathlib's build alone waits for the check.
if $setup && $extract; then sh "$tools/rust_toolchain.sh" cargo fetch --manifest-path "$root/rust/Cargo.toml" --locked; fi
# Fetches the build of what the proofs reach of Mathlib, 3,700 of its 8,700 modules, whose build takes 7 GB. Lake builds a
# module that is missing, for an hour if all are, so the modules asked for are read from the imports themselves.
mathlib() {
  lake env true # clones the packages
  modules=$(python3 - <<'EOF'
import json
import re
from pathlib import Path

HEADER = re.compile(r"\s+|--[^\n]*|/-|(?:module|prelude)\b|(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?([\w.«»]+)")
"""What may stand before a module's first command."""


def imports(text):
    at = depth = 0
    while True:
        if depth:  # in a comment, which may hold others
            end = re.compile(r"/-|-/").search(text, at)
            depth, at = depth + (1 if end[0] == "/-" else -1), end.end()
        elif found := HEADER.match(text, at):
            depth, at = int(found[0] == "/-"), found.end()
            if found[1]:
                yield found[1]
        else:
            return


def file_of(name, roots):
    return next((file for root in roots if (file := root / (name.replace(".", "/") + ".lean")).is_file()), None)


# Mathlib and what it requires itself, which its cache has with it, are inherited from the packages Rime requires.
packages = json.loads(Path("lake-manifest.json").read_text())["packages"]
places = {inherited: [Path(".lake/packages", each["name"], each.get("subDir") or "") for each in packages
                      if each["inherited"] == inherited] for inherited in (False, True)}
own = [Path("."), Path("Generated"), *places[False]]
asked, seen, left = set(), set(), ["Rime"]
while left:
    if (name := left.pop()) not in seen:
        seen.add(name)
        if file := file_of(name, own):
            left += imports(file.read_text())
        elif file_of(name, places[True]):
            asked.add(name)
print("\n".join(sorted(asked)))
EOF
  )
  # shellcheck disable=SC2086 # one module a word
  lake exe cache get $modules > /dev/null
}
if $setup && $prove && ! $write; then (cd "$lean" && flock 9 && mathlib) 9>"$home/.lake.lock"; fi
$check || exit 0
# Build every proof, the audit of the guarantees among them, against the packages kept for this machine (which
# one build at a time writes); --write pins them again first, and fetches Mathlib's build for the new pin.
# Rime's lakefile has Lake keep what it builds in its artifact cache; the packages' own builds stay where they are.
proofs() {
  export LAKE_ARTIFACT_CACHE=false
  cd "$lean"
  (
    flock 9
    if $write; then
      lake update -q
      mathlib
    fi
    lake build
  ) 9>"$home/.lake.lock"
}
$extract || { proofs; exit; }
export CARGO_NET_OFFLINE=true
staged=$(mktemp -d "$home/extract.XXXXXX")
extracted=${DEW_EXTRACTED:-$home/extracted}
mkdir -p "$extracted"
# Once no extraction still writes there.
trap 'wait; rm -rf "$staged"' EXIT
stale=false
# retire PATH: PATH is not what the extraction accounts for.
retire() {
  if $write; then
    rm -rf "$1"
  else
    echo "aeneas_lean.sh: $1 is not what the extraction accounts for" >&2
    stale=true
  fi
}
# whole DIR: DIR holds the extraction its SHA256SUMS lists, every file of it and no other.
whole() {
  [ -s "$1/SHA256SUMS" ] && [ "$(cd "$1" && sha256sum ./*.lean 2>/dev/null)" = "$(cat "$1/SHA256SUMS")" ]
}
for dir in "$lean"/Generated/*/; do
  dir=${dir%/}
  [ -f "$dir/charon-args" ] || retire "$dir"
done
# taken NAME DIR: DIR is a copy, which no other run changes, of the extraction kept as NAME. Only a whole one: a template
# missing of a cache cut short would have its models retired.
taken() {
  mkdir -p "$2"
  cp "$extracted/$1"/* "$2/" 2>/dev/null || true
  whole "$2" || { rm -rf "$2"; return 1; }
}
# keep DIR NAME: DIR's extraction is kept as NAME, whole at once; another run's stays where it is whole too.
keep() {
  making=$(mktemp -d "$extracted/.making.XXXXXX")
  cp "$1"/*.lean "$1/SHA256SUMS" "$making/"
  chmod 755 "$making"
  if ! mv -T "$making" "$extracted/$2" 2>/dev/null; then
    whole "$extracted/$2" || { rm -rf "${extracted:?}/$2"; mv -T "$making" "$extracted/$2" 2>/dev/null || true; }
    rm -rf "$making"
  fi
}
# extraction MODULE CRATE DIGEST: Aeneas's extraction of the crate from the .llbc Charon staged, in the module's staged
# directory and kept under the digest of all it is made of. It is kept by the .llbc too, which holds what the chain
# reaches of the crate, so an edit out of its reach is Charon's to read (11 s of rime-ptx) and not Aeneas's (71 s). The
# text of each source file, which Charon adds for error messages, is left out: a warning or an error fails the extraction.
extraction() {
  from=$staged/$1
  reached=$(python3 - "$staged/$1.llbc" "$patch" "$tools/aeneas_lean.sh" <<'EOF'
import hashlib
import json
import sys

with open(sys.argv[1]) as f:
    llbc = json.load(f)
for file in llbc["translated"]["files"]:
    del file["contents"]
digest = hashlib.sha256(json.dumps(llbc).encode())
for path in sys.argv[2:]:
    with open(path, "rb") as f:
        digest.update(hashlib.sha256(f.read()).digest())
print(digest.hexdigest())
EOF
  )
  of_llbc=$aeneas_rev-llbc-$reached
  if ! taken "$of_llbc" "$from"; then
    mkdir "$from"
    if ! said=$(flock "$staged/.aeneas" "$build/aeneas" -backend lean -split-files -lean-import Rime.Float.Model -lean-variable "[Division]" -abort-on-error \
        -warnings-as-errors -no-progress-bar -dest "$from" "$staged/$1.llbc" 2>&1); then
      echo "$said" >&2
      return 1
    fi
    # A definition's comment names its source file, not its lines there, which any edit above it moves.
    sed -E -i "/^ *Source: '/s/', lines [0-9]+:[0-9]+-[0-9]+:[0-9]+/'/g" "$from"/*.lean
    (cd "$from" && sha256sum ./*.lean > SHA256SUMS)
    keep "$from" "$of_llbc"
  fi
  if [ "$(made_of "$1" "$2")" != "$3" ]; then
    echo "aeneas_lean.sh: $2 changed while it was extracted: run this again" >&2
    return 1
  fi
  keep "$from" "$arch-$aeneas_rev-$3"
}
# made_of MODULE CRATE: the digest of all the extraction is made of: the crate's build and the settings Cargo has here,
# its chain, the float patch, this script, which names each revision's release and the arguments, and the revision, which
# lakefile.toml pins.
made_of() {
  (cd "$root" && python3 tools/rust_inputs.py crate-digest "$2" "rust/lean/Generated/$1/charon-args" \
    rust/lean/aeneas-ieee754.patch tools/aeneas_lean.sh)
}
# Charon builds one crate after another, in the one Cargo target, and beside it Aeneas extracts one after another. Aeneas
# takes every core for one crate: of eight at once on four cores, each one's collector waited for threads that had none,
# and they took 13 minutes where one after another takes three.
extracting=
for chain in "$lean"/Generated/*/charon-args; do
  [ -f "$chain" ] || continue
  module=$(basename "$(dirname "$chain")")
  crate=$(echo "$module" | sed -E 's/([a-z0-9])([A-Z])/\1-\2/g' | tr '[:upper:]' '[:lower:]')
  digest=$(made_of "$module" "$crate")
  if ! taken "$arch-$aeneas_rev-$digest" "$staged/$module"; then
    # shellcheck disable=SC2046 # one Charon argument a line, none holding a space
    # `--cfg charon` turns on the crates' `#[cfg_attr(charon, charon::...)]` extraction attributes; Charon hands
    # it to rustc beside whatever flags the caller's Cargo takes (RUSTFLAGS, CARGO_ENCODED_RUSTFLAGS, config).
    if ! said=$(cd "$root/rust/crates/$crate" && CARGO_TARGET_DIR="$home/charon-target" "$release/charon" cargo \
        --preset=aeneas --rustc-arg=--cfg=charon $(grep -v '^$' "$chain") --dest-file "$staged/$module.llbc" 2>&1); then
      echo "$said" >&2
      exit 1
    fi
    extraction "$module" "$crate" "$digest" &
    extracting="$extracting $!"
  fi
done
failed=false
for each in $extracting; do
  wait "$each" || failed=true
done
if $failed; then exit 1; fi
for chain in "$lean"/Generated/*/charon-args; do
  [ -f "$chain" ] || continue
  dir=$(dirname "$chain")
  from=$staged/$(basename "$dir")
  accounted="charon-args"
  for made in "$from"/*.lean; do
    kept=$(basename "$made")
    case "$kept" in
      *_Template.lean)
        model=$(basename "$kept" _Template.lean)
        kept=$model.template
        accounted="$accounted $model.lean"
        if [ ! -f "$dir/$model.lean" ]; then
          echo "aeneas_lean.sh: $dir/$model.lean, the models of $kept's declarations, is missing" >&2
          stale=true
        fi ;;
    esac
    accounted="$accounted $kept"
    if $write; then
      cp "$made" "$dir/$kept"
    elif ! cmp -s "$made" "$dir/$kept"; then
      echo "aeneas_lean.sh: $dir/$kept is not what Aeneas extracts from the crate:" >&2
      diff -u "$dir/$kept" "$made" >&2 || true
      stale=true
    fi
  done
  for file in "$dir"/*; do
    case " $accounted " in
      *" $(basename "$file") "*) ;;
      *) retire "$file" ;;
    esac
  done
done
if $stale; then
  echo "aeneas_lean.sh: run sh tools/aeneas_lean.sh --write, then prove what moved" >&2
  exit 1
fi

if $prove; then proofs; fi
