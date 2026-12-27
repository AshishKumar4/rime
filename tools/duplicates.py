"""Rust duplicate-code gate for `AshishKumar4/rime`: catches both text copies and renamed-identifier
structural copies across workspace `.rs` files with zero external dependencies.

Two readings (applied independently):
- Text: strips comments, `use` imports, attributes, and brace-only lines, then finds any identical
  run of `>= TEXT_LINES` lines appearing in multiple places.
- Structure: tokenizes Rust functions (`fn name(...) { ... }`), renames non-keyword identifiers in
  first-use order (`_v0`, `_v1`, ...) and normalizes numbers by kind. Calls, fields and embedded
  instructions retain their identities. Finds
  duplicate normalized function bodies (`>= FN_TOKENS` tokens) and duplicate sliding windows of
  `>= WINDOW_STMTS` normalized statements (`>= WINDOW_TOKENS` tokens).

Usage:
    python3 tools/duplicates.py [--base=REF] [--reading=all|text|structure] [PATH...]

With `--base=REF`, only copies whose occurrence count strictly exceeds the merge-base of `REF` and
`HEAD` fail, enforcing a strict zero-new-duplication ratchet on CI while existing copies burn down.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

TEXT_LINES = 8
FN_TOKENS = 28
WINDOW_STMTS = 6
WINDOW_TOKENS = 36

RUST_KEYWORDS = frozenset({
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
    "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move",
    "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true",
    "type", "unsafe", "use", "where", "while",
    # Common primitive types and prelude constructors kept as structural landmarks.
    "bool", "char", "str", "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32",
    "i64", "i128", "isize", "f32", "f64", "Option", "Some", "None", "Result", "Ok", "Err",
    "Vec", "String",
})

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lcomment>//[^\n]*)
  | (?P<bcomment>/\*[\s\S]*?\*/)
  | (?P<rstr>r(?P<hashes>\#*)"[\s\S]*?"(?P=hashes))
  | (?P<str>b?"(?:\\.|[^"\\])*")
  | (?P<chr>b?'(?:\\.|[^'\\])')
  | (?P<float>\b\d[\d_]*\.\d[\d_]*(?:[eE][+-]?\d[\d_]*)?(?:f32|f64)?\b|\b\d[\d_]*[eE][+-]?\d[\d_]*(?:f32|f64)?\b)
  | (?P<int>\b0[xXoObB][0-9a-fA-F_]+(?:[ui](?:8|16|32|64|128|size))?\b|\b\d[\d_]*(?:[ui](?:8|16|32|64|128|size)|f32|f64)?\b)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>::|->|=>|==|!=|<=|>=|&&|\|\||<<=|>>=|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\.\.=|\.\.|[{}()\[\];,.:?+\-*/%&|^!<>~=@#])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int


@dataclass(frozen=True)
class Occurrence:
    path: str
    line: int
    end_line: int
    label: str


def _strip_comments_and_tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    line = 1
    pos = 0
    n = len(source)
    while pos < n:
        m = _TOKEN_RE.match(source, pos)
        if m is None:
            if source[pos] == "\n":
                line += 1
            pos += 1
            continue
        kind = m.lastgroup or "op"
        text = m.group()
        start_line = line
        line += text.count("\n")
        pos = m.end()
        if kind in ("ws", "lcomment", "bcomment"):
            continue
        tokens.append(Token(kind=kind, text=text, line=start_line))
    return tokens


def _text_lines(source: str) -> list[tuple[int, str]]:
    """Strips comments, imports, attributes, and brace-only lines for text similarity."""
    cleaned: list[tuple[int, str]] = []
    in_block_comment = False
    for lineno, raw in enumerate(source.splitlines(), start=1):
        line = raw
        if in_block_comment:
            end = line.find("*/")
            if end == -1:
                continue
            line = line[end + 2:]
            in_block_comment = False
        while "/*" in line:
            start = line.find("/*")
            end = line.find("*/", start + 2)
            if end == -1:
                line = line[:start]
                in_block_comment = True
                break
            line = line[:start] + " " + line[end + 2:]
        if "//" in line:
            line = line[: line.find("//")]
        stripped = " ".join(line.split())
        if not stripped:
            continue
        if stripped.startswith(("use ", "pub use ", "#[", "#![", "mod ", "pub mod ")):
            continue
        if all(ch in "{}()[];," for ch in stripped):
            continue
        cleaned.append((lineno, stripped))
    return cleaned


def _normalize_tokens(tokens: list[Token]) -> tuple[str, ...]:
    names: dict[str, str] = {}
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if tok.kind == "ident":
            member = i > 0 and tokens[i - 1].text in (".", "::")
            called = i + 1 < len(tokens) and tokens[i + 1].text in ("(", "!")
            if member or called or tok.text in RUST_KEYWORDS:
                out.append(tok.text)
            else:
                mapped = names.get(tok.text)
                if mapped is None:
                    mapped = f"_v{len(names)}"
                    names[tok.text] = mapped
                out.append(mapped)
        elif tok.kind in ("int", "float"):
            out.append(f"_{tok.kind.upper()}")
        else:
            out.append(tok.text)
    return tuple(out)


def _split_top_level_statements(body_tokens: list[Token]) -> list[list[Token]]:
    """Splits a brace-enclosed function body into top-level statement token runs."""
    stmts: list[list[Token]] = []
    cur: list[Token] = []
    depth = 0
    for tok in body_tokens:
        if tok.text in ("{", "(", "["):
            depth += 1
            cur.append(tok)
        elif tok.text in ("}", ")", "]"):
            depth = max(0, depth - 1)
            cur.append(tok)
            if depth == 0 and tok.text == "}" and cur:
                stmts.append(cur)
                cur = []
        elif tok.text == ";" and depth == 0:
            cur.append(tok)
            stmts.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        stmts.append(cur)
    return stmts


def _extract_functions(tokens: list[Token]) -> list[tuple[str, int, int, list[Token]]]:
    """Finds top-level and impl `fn name(...) { ... }` bodies outside `#[cfg(test)]` modules."""
    out: list[tuple[str, int, int, list[Token]]] = []
    i = 0
    n = len(tokens)
    while i < n:
        # Skip `#[cfg(test)]` module blocks so test fixture repetition does not trigger product gates.
        if (
            i + 5 < n
            and tokens[i].text == "#"
            and tokens[i + 1].text == "["
            and tokens[i + 2].text == "cfg"
            and tokens[i + 3].text == "("
            and tokens[i + 4].text == "test"
            and tokens[i + 5].text == ")"
        ):
            j = i + 6
            while j < n and tokens[j].text not in ("{", ";"):
                j += 1
            if j < n and tokens[j].text == "{":
                depth = 1
                j += 1
                while j < n and depth > 0:
                    if tokens[j].text == "{":
                        depth += 1
                    elif tokens[j].text == "}":
                        depth -= 1
                    j += 1
                i = j
                continue
        if tokens[i].kind == "ident" and tokens[i].text == "fn" and i + 1 < n and tokens[i + 1].kind == "ident":
            fn_name = tokens[i + 1].text
            start_line = tokens[i].line
            j = i + 2
            paren_depth = 0
            angle_depth = 0
            while j < n:
                t = tokens[j].text
                if t == "(":
                    paren_depth += 1
                elif t == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif t == "<" and paren_depth == 0:
                    angle_depth += 1
                elif t in (">", ">>") and paren_depth == 0:
                    angle_depth = max(0, angle_depth - len(t))
                elif t == ";" and paren_depth == 0 and angle_depth == 0:
                    j += 1
                    break
                elif t == "{" and paren_depth == 0 and angle_depth == 0:
                    body_start = j + 1
                    depth = 1
                    j += 1
                    while j < n and depth > 0:
                        if tokens[j].text == "{":
                            depth += 1
                        elif tokens[j].text == "}":
                            depth -= 1
                        j += 1
                    body_end = j - 1
                    if body_end > body_start:
                        out.append((fn_name, start_line, tokens[body_end].line, tokens[body_start:body_end]))
                    break
                j += 1
            i = j
            continue
        i += 1
    return out


Key = tuple[str, str]


def _index(files: dict[str, str], reading: str, groups: dict[Key, list[Occurrence]]) -> None:
    if reading in ("all", "text"):
        for path, src in sorted(files.items()):
            lines = _text_lines(src)
            if len(lines) < TEXT_LINES:
                continue
            for idx in range(len(lines) - TEXT_LINES + 1):
                window = lines[idx : idx + TEXT_LINES]
                payload = "\n".join(text for _, text in window).encode("utf-8")
                digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
                groups[("text", digest)].append(
                    Occurrence(path=path, line=window[0][0], end_line=window[-1][0], label=f"{TEXT_LINES}-line text block")
                )

    if reading in ("all", "structure"):
        for path, src in sorted(files.items()):
            tokens = _strip_comments_and_tokenize(src)
            for fn_name, start_line, end_line, body in _extract_functions(tokens):
                if len(body) >= FN_TOKENS:
                    norm = _normalize_tokens(body)
                    digest = hashlib.blake2b(" ".join(norm).encode("utf-8"), digest_size=16).hexdigest()
                    groups[("fn", digest)].append(
                        Occurrence(path=path, line=start_line, end_line=end_line, label=f"fn {fn_name}")
                    )
                stmts = _split_top_level_statements(body)
                if len(stmts) >= WINDOW_STMTS:
                    for idx in range(len(stmts) - WINDOW_STMTS + 1):
                        win_tokens = [tok for st in stmts[idx : idx + WINDOW_STMTS] for tok in st]
                        if len(win_tokens) < WINDOW_TOKENS:
                            continue
                        norm = _normalize_tokens(win_tokens)
                        digest = hashlib.blake2b(" ".join(norm).encode("utf-8"), digest_size=16).hexdigest()
                        groups[("window", digest)].append(
                            Occurrence(
                                path=path,
                                line=win_tokens[0].line,
                                end_line=win_tokens[-1].line,
                                label=f"fn {fn_name} ({WINDOW_STMTS}-stmt window)",
                            )
                        )


def scan_files(
    files: dict[str, str], reading: str = "all", *, base: dict[str, str] | None = None
) -> dict[Key, list[Occurrence]]:
    """Return repeated blocks whose number of occurrences increased.

    Index unchanged files once. Their singleton blocks matter too. A
    changed file can introduce the second copy of any of them.
    """
    old = base or {}
    same = {p: src for p, src in files.items() if old.get(p) == src}
    groups: dict[Key, list[Occurrence]] = defaultdict(list)
    _index(same, reading, groups)
    counts = Counter({k: len(v) for k, v in groups.items()})
    removed: dict[Key, list[Occurrence]] = defaultdict(list)
    _index({p: src for p, src in old.items() if p not in same}, reading, removed)
    counts.update({k: len(v) for k, v in removed.items()})
    _index({p: src for p, src in files.items() if p not in same}, reading, groups)
    return {k: v for k, v in groups.items() if len(v) > 1 and len(v) > counts[k]}


def _collect_rs_files(paths: list[Path], root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for p in paths:
        full = p if p.is_absolute() else root / p
        candidates = [full] if full.is_file() else sorted(full.rglob("*.rs"))
        for cand in candidates:
            if not cand.is_file() or "target" in cand.parts:
                continue
            rel = cand.resolve().relative_to(root.resolve()).as_posix()
            found[rel] = cand.read_text(encoding="utf-8")
    return found


def _collect_git_rs_files(root: Path, ref: str, rel_paths: list[str]) -> dict[str, str]:
    merge_base = subprocess.check_output(
        ["git", "-C", str(root), "merge-base", ref, "HEAD"],
        text=True,
    ).strip()
    # ls-tree permits paths introduced after the merge base. Read
    # all matched blobs in one process, including paths with spaces.
    tree = subprocess.check_output([
        "git", "-C", str(root), "ls-tree", "-rz", "--format=%(objectname) %(path)", merge_base, "--", *rel_paths,
    ])
    entries = [line.split(b" ", 1) for line in tree.split(b"\0") if line.endswith(b".rs")]
    data = io.BytesIO(subprocess.check_output(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input=b"".join(oid + b"\n" for oid, _ in entries),
    ))
    files = {}
    for _, path in entries:
        size = int(data.readline().split()[2])
        content = data.read(size)
        data.read(1)  # newline separating blobs
        name = path.decode("utf-8")
        if "target" not in Path(name).parts:
            files[name] = content.decode("utf-8")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rime Rust duplicate-code gate (text + normalized structure)")
    parser.add_argument("--base", default=None, help="Git ref to ratchet against (fail only on added copies)")
    parser.add_argument("--reading", choices=("all", "text", "structure"), default="all")
    parser.add_argument("paths", nargs="*", default=["rust/crates"])
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    current_files = _collect_rs_files([Path(p) for p in args.paths], root)
    base = _collect_git_rs_files(root, args.base, args.paths) if args.base else None
    regressions = scan_files(current_files, reading=args.reading, base=base)
    for (kind, digest), occurrences in sorted(regressions.items()):
        print(f"[{kind}:{digest[:10]}] {len(occurrences)} copies:")
        for occ in occurrences:
            print(f"  - {occ.path}:{occ.line}-{occ.end_line} ({occ.label})")
    print(f"duplicates: {len(current_files)} Rust files, {len(regressions)} new groups")
    return int(bool(regressions))


if __name__ == "__main__":
    raise SystemExit(main())
