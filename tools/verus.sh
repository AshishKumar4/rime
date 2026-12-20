#!/bin/sh
# Rime's Verus SMT proofs over its `unsafe` FFI/C ABI boundaries, checked against the production Rust
# that ships (zero shadow models):
#   sh tools/verus.sh           # install if needed, audit trust surface, then verify all harnesses
#   sh tools/verus.sh --setup   # install pinned Verus + Z3 + Rust toolchain only (CI install)
#   sh tools/verus.sh --check   # audit trust surface and verify strictly offline, fetching nothing
# Everything installs once per machine under ${DEW_VERIFY_HOME:-$HOME/.cache/dew/verify}, locked.
# Every harness in rust/verus/TRUST_SURFACE.json is audited both statically (before Z3 runs) and
# against Verus's actual compiler dep-info and JSON verification report:
#   - `admit`, `assume`, `assume_new`, `trusted`, `external`, `external_fn_specification`,
#     `exec_allows_no_decreases_clause`, `accept_recursive_types`, `spinoff_prover`, `skip`, and
#     `cfg(not(verus_keep_ghost))` inside/on function bodies are refused (exit 3, commit red).
#   - Every loaded source file (`#[path]`, `mod foo;`, `include!`, and rustc `dep-info`), every
#     `external_body`/`assume_specification` item, and every required verified function must match
#     rust/verus/TRUST_SURFACE.json verbatim.
set -eu

verus_release=0.2026.12.13.c2ee748
verus_tag="release/$verus_release"
z3_version=4.16.0
setup=true
check=true
case "${1:-}" in
  --setup) check=false ;;
  --check) setup=false ;;
  "") ;;
  *) echo "verus.sh: unknown argument $1" >&2; exit 2 ;;
esac

tools=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$tools")
verus_dir=$root/rust/verus
manifest=$verus_dir/TRUST_SURFACE.json
rust_home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}

case $(uname -m) in
  x86_64)
    verus_arch=x86-linux
    verus_sha=89abcab3d7c28414c3f6b8a438e67a5d1f45d4432e67a6f565130be60d76e865
    z3_whl="z3_solver-$z3_version.0-py3-none-manylinux_2_27_x86_64.whl"
    z3_sha=afae2551f795670f0522cfce82132d129c408a2694adff71eb01ba0f2ece44f9
    ;;
  aarch64)
    verus_arch=arm64-linux
    verus_sha=5911851bd2a2083bf4072359f14d06c57f92c31ab17237f6e75506f3d4dfc5ac
    z3_whl="z3_solver-$z3_version.0-py3-none-manylinux_2_38_aarch64.whl"
    z3_sha=358648c3b5ef82b9ec9a25711cf4fc498c7881f03a9f4a2ea6ffa9304ca65d94
    ;;
  *)
    echo "verus.sh: no Verus release pinned for $(uname -m)" >&2
    exit 2
    ;;
esac

# Validate manifest and full static source graph before touching network or cache (exit 3 on commit error).
audit_trust_surface() {
  python3 - "$root" "$manifest" <<'PY'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
manifest_path = Path(sys.argv[2])

def refused(why: str) -> None:
    print(f"verus.sh: {why}", file=sys.stderr)
    sys.exit(3)

try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
except OSError as exc:
    print(f"verus.sh: cannot read {manifest_path}: {exc}", file=sys.stderr)
    sys.exit(1)
except ValueError as exc:
    refused(f"TRUST_SURFACE.json does not parse: {exc}")

if not isinstance(manifest, dict):
    refused("TRUST_SURFACE.json must be a JSON object")
harnesses = manifest.get("harnesses")
expected_ext = manifest.get("external_body")
expected_assume = manifest.get("assume_specification")
if (
    not isinstance(harnesses, dict)
    or not harnesses
    or not isinstance(expected_ext, dict)
    or not isinstance(expected_assume, dict)
):
    refused("TRUST_SURFACE.json must declare non-empty harnesses object, external_body map, and assume_specification map")

for h_rel, h_spec in harnesses.items():
    if not isinstance(h_rel, str) or not isinstance(h_spec, dict):
        refused(f"malformed harness entry {h_rel!r}")
    srcs = h_spec.get("sources")
    reqs = h_spec.get("required_verified")
    if (
        not isinstance(srcs, list)
        or not srcs
        or not all(isinstance(s, str) for s in srcs)
        or not isinstance(reqs, list)
        or not reqs
        or not all(isinstance(r, str) for r in reqs)
    ):
        refused(f"harness {h_rel!r} must declare non-empty sources and required_verified lists")

def strip_comments_and_strings(code: str) -> str:
    """Mask Rust comments, char literals, normal strings, and raw strings with spaces while
    preserving exact 1-to-1 character offsets and line breaks."""
    out = []
    i, n = 0, len(code)
    block_depth = 0
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if c == "/" and nxt == "*":
                block_depth += 1
                out.extend((" ", " "))
                i += 2
            elif c == "*" and nxt == "/":
                block_depth -= 1
                out.extend((" ", " "))
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if c == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            block_depth = 1
            out.extend((" ", " "))
            i += 2
            continue
        raw_start = None
        if c == "r" and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
            raw_start = i + 1
        elif c in ("b", "c") and nxt == "r" and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
            raw_start = i + 2
        if raw_start is not None:
            j = raw_start
            while j < n and code[j] == "#":
                j += 1
            if j < n and code[j] == '"':
                hashes = j - raw_start
                end_seq = '"' + ("#" * hashes)
                k = j + 1
                while k < n:
                    if code.startswith(end_seq, k):
                        k += len(end_seq)
                        break
                    k += 1
                for ch in code[i:k]:
                    out.append("\n" if ch == "\n" else " ")
                i = k
                continue
        if c == '"':
            k = i + 1
            while k < n:
                if code[k] == "\\":
                    k = min(k + 2, n)
                    continue
                if code[k] == '"':
                    k += 1
                    break
                k += 1
            for ch in code[i:k]:
                out.append("\n" if ch == "\n" else " ")
            i = k
            continue
        if c == "'" and i + 1 < n:
            if code[i + 1] == "\\":
                j = i + 2
                while j < n and code[j] != "'" and code[j] != "\n":
                    j += 1
                if j < n and code[j] == "'":
                    out.extend(" " * (j + 1 - i))
                    i = j + 1
                    continue
            elif i + 2 < n and code[i + 2] == "'":
                out.extend((" ", " ", " "))
                i += 3
                continue
        out.append(c)
        i += 1
    masked = "".join(out)
    assert len(masked) == len(code), "strip_comments_and_strings must preserve exact offsets"
    return masked

# Verify every .rs file under rust/verus/ is accounted for as a harness or declared source.
verus_dir = (root / "rust/verus").resolve()
disk_verus_rs = sorted(p.resolve().relative_to(root).as_posix() for p in verus_dir.rglob("*.rs"))
manifest_verus_rs = sorted(
    {
        s
        for h_rel, h_spec in harnesses.items()
        for s in (h_rel, *h_spec["sources"])
        if s.startswith("rust/verus/")
    }
)
if disk_verus_rs != manifest_verus_rs:
    refused(
        f"rust/verus source inventory mismatch:\n"
        f"  manifest: {manifest_verus_rs}\n"
        f"  on disk:  {disk_verus_rs}"
    )

# Resolve full static source graph for each harness (#[path], ordinary `mod foo;`, and `include!`).
path_mod_re = re.compile(
    r'#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]\s*(?:(?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;'
)
plain_mod_re = re.compile(r'(?:^|[\s;{}])(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;')
include_any_re = re.compile(r'\binclude\s*!\s*\(([^)]*)\)')
include_lit_re = re.compile(r'^\s*"([^"]+)"\s*$')

visited: dict[str, Path] = {}
harness_modules: dict[str, dict[str, str]] = {}

for h_rel, h_spec in sorted(harnesses.items()):
    h_path = (root / h_rel).resolve()
    h_sources: set[str] = set()
    mod_map: dict[str, str] = {"": h_rel}
    queue: list[tuple[Path, str, bool]] = [(h_path, "", True)]
    while queue:
        path, prefix, is_crate_root = queue.pop(0)
        path = path.resolve()
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            refused(f"included file escapes repo root: {path}")
        if not path.is_file():
            refused(f"missing verified source file: {rel}")
        if rel in h_sources:
            continue
        h_sources.add(rel)
        visited[rel] = path
        raw = path.read_text(encoding="utf-8")
        cleaned = strip_comments_and_strings(raw)

        # 1. Explicit #[path = "..."] mod <name>;
        explicit_mods: set[str] = set()
        for m in path_mod_re.finditer(raw):
            inc_rel, mod_name = m.group(1), m.group(2)
            explicit_mods.add(mod_name)
            child = (path.parent / inc_rel).resolve()
            try:
                child_rel = child.relative_to(root).as_posix()
            except ValueError:
                refused(f"#[path] target escapes repo root: {child}")
            child_prefix = f"{prefix}::{mod_name}" if prefix else mod_name
            mod_map[child_prefix] = child_rel
            queue.append((child, child_prefix, False))

        # 2. Ordinary out-of-line `mod <name>;`
        for m in plain_mod_re.finditer(cleaned):
            mod_name = m.group(1)
            if mod_name in explicit_mods:
                continue
            candidates = []
            if is_crate_root or path.name in ("lib.rs", "main.rs", "mod.rs"):
                candidates.append(path.parent / f"{mod_name}.rs")
                candidates.append(path.parent / mod_name / "mod.rs")
            else:
                candidates.append(path.parent / path.stem / f"{mod_name}.rs")
                candidates.append(path.parent / path.stem / mod_name / "mod.rs")
                candidates.append(path.parent / f"{mod_name}.rs")
            resolved = [c for c in candidates if c.is_file()]
            if not resolved:
                refused(f"unresolved out-of-line `mod {mod_name};` in {rel}")
            child = resolved[0].resolve()
            try:
                child_rel = child.relative_to(root).as_posix()
            except ValueError:
                refused(f"mod target escapes repo root: {child}")
            child_prefix = f"{prefix}::{mod_name}" if prefix else mod_name
            mod_map[child_prefix] = child_rel
            queue.append((child, child_prefix, False))

        # 3. `include!("...")` (refuse non-literal include! macros).
        for m in include_any_re.finditer(raw):
            # Ignore matches inside comments/strings by verifying span exists in cleaned text.
            if not re.match(r'\binclude\s*!', cleaned[m.start():]):
                continue
            lit = include_lit_re.match(m.group(1))
            if not lit:
                line = raw[:m.start()].count("\n") + 1
                refused(f"non-literal include!(...) is forbidden in verified sources at {rel}:{line}")
            child = (path.parent / lit.group(1)).resolve()
            queue.append((child, prefix, False))

    expected_srcs = sorted(h_spec["sources"])
    if sorted(h_sources) != expected_srcs:
        refused(
            f"source file mismatch for {h_rel}:\n"
            f"  actual:   {sorted(h_sources)}\n"
            f"  manifest: {expected_srcs}"
        )
    harness_modules[h_rel] = mod_map

FORBIDDEN = [
    (re.compile(r'\badmit\s*\('), "admit(...)"),
    (re.compile(r'\bassume\s*\('), "assume(...)"),
    (re.compile(r'\bassume_new(?:_fallback)?\s*\('), "assume_new(...)"),
    (re.compile(r'verifier\s*(?:::|\()\s*trusted\b'), "verifier::trusted"),
    (re.compile(r'verifier\s*(?:::|\()\s*external\b(?!_body\b|_type_specification\b)'), "verifier::external"),
    (re.compile(r'verifier\s*(?:::|\()\s*external_fn_specification\b'), "verifier::external_fn_specification"),
    (re.compile(r'verifier\s*(?:::|\()\s*exec_allows_no_decreases_clause\b'), "verifier::exec_allows_no_decreases_clause"),
    (re.compile(r'verifier\s*(?:::|\()\s*accept_recursive_types\b'), "verifier::accept_recursive_types"),
    (re.compile(r'verifier\s*(?:::|\()\s*spinoff_prover\b'), "verifier::spinoff_prover"),
    (re.compile(r'verifier\s*(?:::|\()\s*skip\b'), "verifier::skip"),
]

ext_attr_re = re.compile(r'verifier\s*(?:::|\()\s*external_body\b')
fn_after_re = re.compile(
    r'(?:\s*#\[(?:[^\]]|\n)*?\]\s*)*\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)'
)
fn_def_re = re.compile(r'\b(?:const\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b')
assume_spec_re = re.compile(r'\bassume_specification\b(?:\s*<[^>]*>)?\s*\[\s*([^\]]+)\]')
cfg_attr_start_re = re.compile(r'#\s*\[\s*cfg\s*\(')
verus_macro_re = re.compile(r'^(?:vstd::prelude::)?verus\s*!\s*\{')

def extract_delimited(text: str, open_pos: int, open_ch: str, close_ch: str) -> tuple[str, int] | None:
    depth = 0
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_pos + 1:idx], idx + 1
    return None

def strip_attributes_prefix(segment: str) -> str:
    """Remove any #[...] attributes inside an item header segment (preserving remaining tokens)."""
    out = []
    i, n = 0, len(segment)
    while i < n:
        if segment[i] == "#":
            j = i + 1
            while j < n and segment[j].isspace():
                j += 1
            if j < n and segment[j] == "[":
                res = extract_delimited(segment, j, "[", "]")
                if res is not None:
                    _, i = res
                    out.append(" ")
                    continue
        out.append(segment[i])
        i += 1
    return "".join(out)

def fn_own_header_qualifiers(block_body: str, fn_pos: int) -> list[str]:
    """Return identifier tokens belonging strictly to the fn item starting at `fn_pos`,
    scanning back only to the nearest preceding `;`, `{`, or `}` item boundary."""
    boundary = max(
        block_body.rfind(";", 0, fn_pos),
        block_body.rfind("{", 0, fn_pos),
        block_body.rfind("}", 0, fn_pos),
    )
    header = strip_attributes_prefix(block_body[boundary + 1:fn_pos])
    # Strip visibility parens like pub(crate) so only qualifier keywords remain.
    header = re.sub(r'\bpub\s*\([^)]*\)', 'pub', header)
    return re.findall(r'[A-Za-z_][A-Za-z0-9_]*', header)

found_ext: dict[str, list[str]] = {}
found_assume: dict[str, list[str]] = {}
defined_fns: dict[str, set[str]] = {}

for rel, path in sorted(visited.items()):
    cleaned = strip_comments_and_strings(path.read_text(encoding="utf-8"))
    for pat, label in FORBIDDEN:
        m = pat.search(cleaned)
        if m:
            line = cleaned[:m.start()].count("\n") + 1
            refused(f"forbidden Verus construct `{label}` at {rel}:{line}")

    # Enforce symmetric cfg(...verus_keep_ghost...) rules across all simple and compound cfg
    # predicates so Verus and Cargo always compile identical executable statements:
    # - #[cfg(not(verus_keep_ghost))] is permitted only on top-level macro_rules! or const _:.
    # - #[cfg(verus_keep_ghost)] is permitted only on use / pub use imports or spec/proof-only
    #   verus! blocks (checking every fn's own header up to its preceding item boundary).
    # - Any compound #[cfg(...)] mentioning verus_keep_ghost is refused.
    for m in cfg_attr_start_re.finditer(cleaned):
        paren_pos = m.end() - 1
        pred_res = extract_delimited(cleaned, paren_pos, "(", ")")
        if pred_res is None:
            line = cleaned[:m.start()].count("\n") + 1
            refused(f"unclosed #[cfg(...)] attribute at {rel}:{line}")
        pred_body, after_paren = pred_res
        if not re.search(r'\bverus_keep_ghost\b', pred_body):
            continue
        close_bracket = cleaned.find("]", after_paren)
        if close_bracket == -1:
            line = cleaned[:m.start()].count("\n") + 1
            refused(f"unclosed #[cfg(...)] bracket at {rel}:{line}")
        norm_pred = re.sub(r'\s+', '', pred_body)
        tail = cleaned[close_bracket + 1:]
        ws_len = len(tail) - len(tail.lstrip())
        after = tail[ws_len:]
        if norm_pred == "not(verus_keep_ghost)":
            if not (after.startswith("macro_rules!") or after.startswith("const _:")):
                line = cleaned[:m.start()].count("\n") + 1
                refused(
                    f"cfg(not(verus_keep_ghost)) is only permitted on top-level macro_rules! or "
                    f"compile-time const assertions, not executable items at {rel}:{line}"
                )
        elif norm_pred == "verus_keep_ghost":
            if re.match(r'^(?:pub(?:\([^)]*\))?\s+)?use\b', after):
                continue
            vm = verus_macro_re.match(after)
            if vm:
                brace_pos = close_bracket + 1 + ws_len + vm.end() - 1
                extracted = extract_delimited(cleaned, brace_pos, "{", "}")
                if extracted is None:
                    line = cleaned[:m.start()].count("\n") + 1
                    refused(f"unclosed cfg(verus_keep_ghost) verus! block at {rel}:{line}")
                block_body, _ = extracted
                for fm in fn_def_re.finditer(block_body):
                    quals = fn_own_header_qualifiers(block_body, fm.start())
                    if not any(tok in ("spec", "proof") for tok in quals):
                        line = cleaned[:brace_pos + 1 + fm.start()].count("\n") + 1
                        refused(
                            f"cfg(verus_keep_ghost) verus! block contains exec fn `{fm.group(1)}` "
                            f"at {rel}:{line}"
                        )
                continue
            line = cleaned[:m.start()].count("\n") + 1
            refused(
                f"cfg(verus_keep_ghost) is only permitted on imports or spec/proof-only verus! "
                f"blocks at {rel}:{line}"
            )
        else:
            line = cleaned[:m.start()].count("\n") + 1
            refused(
                f"compound cfg predicate `{norm_pred}` mentioning verus_keep_ghost is forbidden "
                f"at {rel}:{line}"
            )

    ext_names = []
    for m in ext_attr_re.finditer(cleaned):
        tail = cleaned[m.end():]
        close = tail.find("]")
        if close == -1:
            refused(f"unclosed verifier::external_body attribute in {rel}")
        fm = fn_after_re.match(tail[close + 1:])
        if not fm:
            line = cleaned[:m.start()].count("\n") + 1
            refused(f"verifier::external_body not attached to a named fn at {rel}:{line}")
        ext_names.append(fm.group(1))
    if ext_names:
        found_ext[rel] = sorted(ext_names)

    assume_names = [re.sub(r'\s+', '', m.group(1)) for m in assume_spec_re.finditer(cleaned)]
    if assume_names:
        found_assume[rel] = sorted(assume_names)

    all_fns = {m.group(1) for m in fn_def_re.finditer(cleaned)}
    defined_fns[rel] = all_fns - set(ext_names)

norm_expected_ext = {k: sorted(v) for k, v in expected_ext.items() if v}
norm_expected_assume = {k: sorted(v) for k, v in expected_assume.items() if v}

if found_ext != norm_expected_ext:
    refused(
        f"external_body trust surface mismatch:\n"
        f"  actual:   {json.dumps(found_ext, sort_keys=True)}\n"
        f"  manifest: {json.dumps(norm_expected_ext, sort_keys=True)}"
    )
if found_assume != norm_expected_assume:
    refused(
        f"assume_specification trust surface mismatch:\n"
        f"  actual:   {json.dumps(found_assume, sort_keys=True)}\n"
        f"  manifest: {json.dumps(norm_expected_assume, sort_keys=True)}"
    )

# Confirm every required_verified function exists as a non-external_body definition in its module.
for h_rel, h_spec in sorted(harnesses.items()):
    mod_map = harness_modules[h_rel]
    for item in h_spec["required_verified"]:
        if "::" in item:
            mod_prefix, fn_name = item.rsplit("::", 1)
        else:
            mod_prefix, fn_name = "", item
        src_rel = mod_map.get(mod_prefix)
        if src_rel is None or fn_name not in defined_fns.get(src_rel, set()):
            refused(f"required verified function `{item}` missing from {h_rel} (module {mod_prefix!r} -> {src_rel!r})")

total_ext = sum(len(v) for v in found_ext.values())
total_assume = sum(len(v) for v in found_assume.values())
total_req = sum(len(spec["required_verified"]) for spec in harnesses.values())
print(
    f"verus trust audit ok: {len(harnesses)} harness(es), {len(visited)} source file(s), "
    f"{total_req} required verified fn(s), {total_ext} audited external_body, "
    f"{total_assume} assume_specification, 0 forbidden constructs"
)
PY
}

audit_trust_surface

home=${DEW_VERIFY_HOME:-$HOME/.cache/dew/verify}
install_dir="$home/verus-$verus_release-$verus_arch"
vdir="$install_dir/verus-$verus_arch"
z3_dir="$home/z3-$z3_version-$verus_arch"

fetch() {
  if [ -f "$3" ] && echo "$2  $3" | sha256sum -c --quiet - 2>/dev/null; then return 0; fi
  curl -fsSL --retry 3 -o "$3.part" "$1"
  if ! echo "$2  $3.part" | sha256sum -c --quiet -; then
    echo "verus.sh: $1 does not hash to $2" >&2
    rm -f "$3.part"
    exit 1
  fi
  mv "$3.part" "$3"
}

if $setup; then
  mkdir -p "$home"
  (
    flock 9
    # Ensure rustup + pinned toolchain from rust-toolchain.toml is installed (setup only).
    sh "$tools/rust_toolchain.sh" rustc --version >/dev/null
    if [ ! -x "$vdir/verus" ]; then
      zip="$home/verus-$verus_release-$verus_arch.zip"
      fetch "https://github.com/verus-lang/verus/releases/download/$verus_tag/verus-$verus_release-$verus_arch.zip" \
        "$verus_sha" "$zip"
      rm -rf "$install_dir.part" && mkdir -p "$install_dir.part"
      python3 -m zipfile -e "$zip" "$install_dir.part"
      chmod +x "$install_dir.part/verus-$verus_arch/verus" \
        "$install_dir.part/verus-$verus_arch/rust_verify" \
        "$install_dir.part/verus-$verus_arch/z3" \
        "$install_dir.part/verus-$verus_arch/cargo-verus" 2>/dev/null || true
      rm -rf "$install_dir"
      mv "$install_dir.part" "$install_dir"
      rm -f "$zip"
    fi
    # Use bundled z3 when host glibc supports it; otherwise extract pinned manylinux Z3 wheel.
    if ! "$vdir/z3" --version >/dev/null 2>&1; then
      if [ ! -x "$z3_dir/bin/z3" ]; then
        whl="$home/$z3_whl"
        fetch "https://github.com/Z3Prover/z3/releases/download/z3-$z3_version/$z3_whl" \
          "$z3_sha" "$whl"
        rm -rf "$z3_dir.part" && mkdir -p "$z3_dir.part/bin"
        python3 - "$whl" "$z3_dir.part/bin/z3" <<'PY'
import sys, zipfile
whl, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl) as zf:
    members = [m for m in zf.namelist() if m.endswith("/bin/z3")]
    if len(members) != 1:
        raise SystemExit(f"expected one */bin/z3 entry in {whl}, found {members}")
    with zf.open(members[0]) as src, open(dst, "wb") as out:
        out.write(src.read())
PY
        chmod +x "$z3_dir.part/bin/z3"
        rm -rf "$z3_dir"
        mv "$z3_dir.part" "$z3_dir"
        rm -f "$whl"
      fi
    fi
  ) 9>"$home/.verus.lock"
fi

if ! $check; then
  exit 0
fi

# Strictly offline check environment: read only installed tools, never invoke rust_toolchain.sh/curl.
export RUSTUP_HOME="$rust_home/rustup"
export CARGO_HOME="$rust_home/cargo"
export PATH="$rust_home/cargo/bin:$PATH"
unset RUSTUP_TOOLCHAIN

if [ ! -x "$rust_home/cargo/bin/rustup" ]; then
  echo "verus.sh: rustup not installed at $rust_home/cargo/bin/rustup (run --setup first)" >&2
  exit 1
fi
if [ ! -x "$vdir/verus" ]; then
  echo "verus.sh: Verus not installed at $vdir/verus (run --setup first)" >&2
  exit 1
fi
if "$vdir/z3" --version >/dev/null 2>&1; then
  z3_bin="$vdir/z3"
elif [ -x "$z3_dir/bin/z3" ]; then
  z3_bin="$z3_dir/bin/z3"
else
  echo "verus.sh: runnable z3 not found (bundled z3 incompatible and $z3_dir/bin/z3 missing)" >&2
  exit 1
fi

harnesses=$(python3 - "$manifest" <<'PY'
import json, sys
for h in sorted(json.loads(open(sys.argv[1]).read())["harnesses"]):
    print(h)
PY
)

work=$(mktemp -d "$home/check.XXXXXX")
trap 'rm -rf "$work"' EXIT

for h in $harnesses; do
  echo "verus.sh: verifying $h"
  depfile="$work/harness.d"
  jsonfile="$work/verus.json"
  errfile="$work/verus.err"
  rm -f "$depfile" "$jsonfile" "$errfile"
  if ! VERUS_Z3_PATH="$z3_bin" "$vdir/verus" --edition=2024 --crate-type=lib \
      --output-json --time-expanded --emit="dep-info=$depfile" "$root/$h" \
      >"$jsonfile" 2>"$errfile"; then
    cat "$errfile" >&2
    exit 1
  fi
  python3 - "$root" "$manifest" "$h" "$depfile" "$jsonfile" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
harness = sys.argv[3]
dep_path = Path(sys.argv[4])
json_path = Path(sys.argv[5])
spec = manifest["harnesses"][harness]

# 1. Reconcile ALL compiler source inputs from rustc dep-info (regardless of suffix,
#    honoring Makefile line continuations and backslash-escaped spaces) against manifest sources.
if not dep_path.is_file():
    raise SystemExit(f"verus.sh: missing dep-info output for {harness}")
raw_dep = dep_path.read_text(encoding="utf-8").replace("\\\r\n", " ").replace("\\\n", " ")

def split_makefile_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in (" ", "\t", "\\", ":", "#"):
            buf.append(text[i + 1])
            i += 2
        elif ch in (" ", "\t", "\r", "\n"):
            if buf:
                tokens.append("".join(buf))
                buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    if buf:
        tokens.append("".join(buf))
    return tokens

def split_target_deps(line: str) -> str | None:
    i, n = 0, len(line)
    while i < n:
        if line[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if line[i] == ":":
            return line[i + 1:]
        i += 1
    return None

actual_sources: set[str] = set()
for line in raw_dep.splitlines():
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        continue
    rhs = split_target_deps(line)
    if rhs is None:
        continue
    for tok in split_makefile_tokens(rhs):
        p = Path(tok)
        if not p.is_absolute():
            p = root / p
        p = p.resolve()
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            continue
        actual_sources.add(rel)

expected_sources = sorted(spec["sources"])
if sorted(actual_sources) != expected_sources:
    raise SystemExit(
        f"verus.sh: compiler dep-info mismatch for {harness}:\n"
        f"  dep-info: {sorted(actual_sources)}\n"
        f"  manifest: {expected_sources}"
    )

# 2. Reconcile Verus JSON verification summary and verified function inventory.
data = json.loads(json_path.read_text(encoding="utf-8"))
res = data.get("verification-results", {})
verified = int(res.get("verified", 0))
errors = int(res.get("errors", -1))
if not res.get("success") or errors != 0 or verified < len(spec["required_verified"]):
    raise SystemExit(
        f"verus.sh: verification failed for {harness}: success={res.get('success')}, "
        f"verified={verified}, errors={errors}"
    )

# Collect verified function names from Verus JSON output (`func-details` + `times-ms`).
verified_funcs: set[str] = set()
func_details = data.get("func-details")
if isinstance(func_details, dict):
    for fn_name, detail in func_details.items():
        if isinstance(detail, dict) and not detail.get("failed_proof_notes"):
            verified_funcs.add(fn_name)
def walk(obj, in_breakdown=False):
    if isinstance(obj, dict):
        if in_breakdown:
            for key in ("function", "name"):
                val = obj.get(key)
                if isinstance(val, str):
                    verified_funcs.add(val)
        for k, v in obj.items():
            walk(v, in_breakdown or k == "function-breakdown")
    elif isinstance(obj, list):
        for x in obj:
            walk(x, in_breakdown)
walk(data.get("times-ms", {}))

missing = []
for req in spec["required_verified"]:
    # Match exact suffix `::<req>` or `::_VERUS_VERIFIED_<fn>` (generated by #[verus_spec(with ...)]).
    mod_prefix, _, fn_name = req.rpartition("::")
    twin = f"{mod_prefix}::_VERUS_VERIFIED_{fn_name}" if mod_prefix else f"_VERUS_VERIFIED_{fn_name}"
    if not any(
        f == req or f.endswith(f"::{req}") or f == twin or f.endswith(f"::{twin}")
        for f in verified_funcs
    ):
        missing.append(req)
if missing:
    raise SystemExit(
        f"verus.sh: required functions not reported verified by Verus for {harness}: {missing}\n"
        f"  reported ({len(verified_funcs)}): {sorted(verified_funcs)}\n"
        f"  times-ms keys: {list(data.get('times-ms', {}).keys())}"
    )

print(
    f"verus.sh: {harness} verified: {verified} verified, 0 errors "
    f"({len(spec['required_verified'])} required fn(s) confirmed, "
    f"{len(actual_sources)} compiler dep-info source(s) matched)"
)
PY
done
