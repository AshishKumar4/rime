"""Turns `strace -f -y` of rime-fs publications into Spock traces of `rust/spock/`'s models.

Publications (`publish.spock`): each publication into the cache directory `directory` becomes the
model's steps: the `openat` of a `.rime.*.tmp` (create), writes to it (write, coalesced per dirty
interval so any write after `fsync` requires a fresh `fsync`), an `fsync` of it (sync), its
`renameat` within `directory` over `<hex>.rimecubin` (Cubin), `<hex>.rimekb` (a record) or
`<hex>.rimeref` (a ref) (rename) and an `fsync` of `directory` (sync_dir); a publisher that finds
an entry holding its bytes opens it, syncs it and `directory` (sync_found). Records and refs are
numbered in the order their names first appear (`Record1`, `Ref1`, ...), ref `k` naming record `k`.
Unsynced temp tails, unrenamed temp files, missing final directory `fsync`, empty/wrong-directory
traces, and `--expect N` publication-count mismatches fail loudly.

    strace -f -qq -y -e trace=openat,write,renameat,renameat2,fsync,fdatasync,mkdirat -o run.txt <test>
    python3 tools/rime_fs_trace.py [--expect N] run.txt <cache directory> > run.jsonl
    spock trace rust/spock/publish.spock run.jsonl --model synced_steps

Directories (`observed.spock`, `--dirs`): each thread that creates `made`, mutates/syncs inside
`directory`, or publishes into `directory` is a writer (`A`, `B`, ..., in first-event syscall order).
Events are emitted in original syscall order so observer-first races stay valid (`make` precedes
`observe`). Missing directory `fsync`, empty/wrong-directory traces, and `--expect N` mismatches fail.

    python3 tools/rime_fs_trace.py --dirs [--expect N] run.txt <directory made> <cache directory> > dirs.jsonl
    spock trace rust/spock/observed.spock dirs.jsonl --model synced_steps

A published file (`observed.spock`, `--entry`): each thread that renames over `name` inside
`directory` or successfully `fsync`s an open descriptor of `name` inside `directory` is a writer
(`A`, `B`, ..., in first-event syscall order). Events are emitted in original syscall order so
observer-first completions keep `make` (from an actual creation rename) before `observe`. Missing
directory `fsync`, empty/wrong-directory traces, omitted/failed file `fsync` under `--expect N`,
and observations before any creation rename fail loudly.

    python3 tools/rime_fs_trace.py --entry [--expect N] run.txt <name> <cache directory> > entry.jsonl
    spock trace rust/spock/observed.spock entry.jsonl --model synced_entry_steps
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Iterator, Sequence

CALL = re.compile(r"^(?:\[pid\s+)?(\d+)\]?\s+(\w+)\((.*)\)\s+=\s+(-?\d+)(?:\s+(E[A-Z]+))?")
# A call another thread interrupted, and its resumption: `pid name(args <unfinished ...>` then
# `pid <... name resumed>rest`.
UNFINISHED = re.compile(r"^(\d+)\s+(.*?)\s*<unfinished \.\.\.>$")
RESUMED = re.compile(r"^(\d+)\s+<\.\.\. \w+ resumed>\s*(.*)$")
DESCRIPTOR = re.compile(r"(\d+)<([^>]*)>")
STRING = re.compile(r'"([^"]*)"')
KINDS = {".rimecubin": "Cubin", ".rimekb": "Record", ".rimeref": "Ref"}
# How many records, and refs, `publish.spock`'s replayed models hold.
NUMBERED = 3
# The writers `observed.spock`'s replayed models hold.
WRITERS = "ABCD"


class TraceError(ValueError):
    """Raised when an strace lacks expected or complete durability evidence."""


def calls(
    lines: Sequence[str],
) -> Iterator[tuple[int, str, str, str, list[tuple[str, str]], list[str], int | str]]:
    """Each call with its monotonic index: `(seq, thread, name, args, fds, strings, result)`; a call
    another thread interrupted is joined to its resumption at the resumption's sequence position."""
    interrupted: dict[str, str] = {}
    seq = 0
    for raw in lines:
        line = raw.strip()
        if unfinished := UNFINISHED.match(line):
            interrupted[unfinished.group(1)] = f"{unfinished.group(1)} {unfinished.group(2)}"
            continue
        if (resumed := RESUMED.match(line)) and resumed.group(1) in interrupted:
            line = interrupted.pop(resumed.group(1)) + resumed.group(2)
        call = CALL.match(line)
        if call:
            args = call.group(3)
            result = int(call.group(4))
            yield (
                seq,
                call.group(1),
                call.group(2),
                args,
                DESCRIPTOR.findall(args),
                STRING.findall(args),
                result if result >= 0 else call.group(5) or str(result),
            )
            seq += 1


def _norm_path(path: str) -> str:
    return os.path.normpath(path)


def _same_dir(path: str, directory: str) -> bool:
    return _norm_path(path) == _norm_path(directory)


def _rename_within(held: Sequence[tuple[str, str]], directory: str) -> bool:
    """Whether both source and destination directory descriptors of a `renameat*` match `directory`."""
    return len(held) >= 2 and _same_dir(held[0][1], directory) and _same_dir(held[1][1], directory)


def entry_of(target: str, numbered: dict[str, str]) -> str | None:
    """The model's entry for a published name: `Cubin`, or the record or ref numbered by first
    appearance."""
    kind = next((kind for suffix, kind in KINDS.items() if target.endswith(suffix)), None)
    if kind is None or kind == "Cubin":
        return kind
    if target not in numbered:
        count = sum(1 for entry in numbered.values() if entry.startswith(kind)) + 1
        if count > NUMBERED:
            raise TraceError(
                f"{target}: the run publishes more than {NUMBERED} of {kind}, which the model holds"
            )
        numbered[target] = f"{kind}{count}"
    return numbered[target]


def _assign_writers(events: Sequence[tuple[int, int, str, str]]) -> dict[str, str]:
    """Assign `WRITERS` letters by each thread's first retained event in syscall order."""
    writers: dict[str, str] = {}
    for _, _, thread, _ in events:
        if thread not in writers:
            if len(writers) == len(WRITERS):
                raise TraceError(f"thread {thread}: more threads publish than the model has writers")
            writers[thread] = WRITERS[len(writers)]
    return writers


def steps(lines: Sequence[str], directory: str, *, expected: int | None = None) -> list[tuple[str, str]]:
    """The publications' steps in `directory`, in order, each `(action, entry)`.

    Raises `TraceError` if any temp file is never renamed within `directory`, any temp file is renamed
    with unsynced writes after its last `fsync`, any renamed or in-place synced entry lacks a final
    directory `fsync`, no completed publications occur in `directory`, or `expected` disagrees with
    the completed publication count."""
    directory = _norm_path(directory)
    temps: dict[tuple[str, int], str] = {}
    active_temps: set[str] = set()
    dirty_temps: set[str] = set()
    files: dict[tuple[str, int], str] = {}
    found: dict[str, list[str]] = {}
    entries: dict[str, str] = {}
    pending_dir_sync: dict[str, list[str]] = {}
    numbered: dict[str, str] = {}
    events: list[tuple[str | None, str]] = []
    completed = 0
    for _, pid, name, args, held, names, result in calls(lines):
        if not isinstance(result, int):
            continue
        if name == "openat":
            temps.pop((pid, result), None)
            files.pop((pid, result), None)
            if held and _same_dir(held[0][1], directory) and names:
                if names[0].startswith(".rime.") and "O_CREAT" in args:
                    temps[(pid, result)] = names[0]
                    active_temps.add(names[0])
                    dirty_temps.discard(names[0])
                    events.append((names[0], "create"))
                elif any(names[0].endswith(suffix) for suffix in KINDS):
                    files[(pid, result)] = names[0]
        elif name == "write" and held and (pid, int(held[0][0])) in temps:
            temp = temps[(pid, int(held[0][0]))]
            if temp not in dirty_temps:
                dirty_temps.add(temp)
                events.append((temp, "write"))
        elif name in ("fsync", "fdatasync") and held:
            fd_key = (pid, int(held[0][0]))
            if fd_key in temps:
                temp = temps[fd_key]
                dirty_temps.discard(temp)
                events.append((temp, "sync"))
            elif fd_key in files:
                found.setdefault(pid, []).append(files[fd_key])
            elif _same_dir(held[0][1], directory):
                if found.get(pid):
                    entry = entry_of(found[pid].pop(0), numbered)
                    if entry is not None:
                        events.append((f"={entry}", "sync_found"))
                        completed += 1
                elif pending_dir_sync.get(pid):
                    entry = pending_dir_sync[pid].pop(0)
                    events.append((f"={entry}", "sync_dir"))
                    completed += 1
                else:
                    events.append((None, "sync_dir"))
        elif name.startswith("renameat") and _rename_within(held, directory) and len(names) == 2:
            temp, target = names
            entry = entry_of(target, numbered)
            if entry is not None:
                if temp in dirty_temps:
                    raise TraceError(f"temp file {temp} renamed with unsynced writes in {directory}")
                entries[temp] = entry
                active_temps.discard(temp)
                pending_dir_sync.setdefault(pid, []).append(entry)
                events.append((temp, "rename"))
                for key in [key for key, held_temp in temps.items() if held_temp == temp]:
                    del temps[key]
    if active_temps:
        raise TraceError(f"incomplete publication(s) never renamed in {directory}: {sorted(active_temps)}")
    unsynced = [entry for pending in pending_dir_sync.values() for entry in pending]
    if unsynced:
        raise TraceError(f"publication(s) missing final directory fsync in {directory}: {unsynced}")
    unsynced_found = [target for targets in found.values() for target in targets]
    if unsynced_found:
        raise TraceError(f"in-place file sync missing final directory fsync in {directory}: {unsynced_found}")
    out: list[tuple[str, str]] = []
    last: str | None = None
    for temp, action in events:
        if temp and temp.startswith("="):
            entry_val: str | None = temp[1:]
        else:
            entry_val = entries.get(temp, last) if temp else last
        if entry_val is not None:
            last = entry_val
            out.append((action, entry_val))
    if completed == 0 or not out:
        raise TraceError(f"no completed publications found in {directory}")
    if expected is not None and completed != expected:
        raise TraceError(f"expected {expected} completed publication(s) in {directory}, observed {completed}")
    return out


def dir_steps(
    lines: Sequence[str], made: str, directory: str, *, expected: int | None = None
) -> list[tuple[str, str]]:
    """The writers' steps opening `made` and publishing into `directory`, in original syscall order,
    each `(action, writer)`."""
    made = _norm_path(made)
    directory = _norm_path(directory)
    parent = _norm_path(os.path.dirname(made))
    dir_file_fds: dict[tuple[str, int], str] = {}
    opened: dict[str, bool] = {}
    own: set[str] = set()
    published: set[str] = set()
    publishers: set[str] = set()
    made_writers: set[str] = set()
    dir_attempted: set[str] = set()
    pending_publish: set[str] = set()
    raw_events: list[tuple[int, int, str, str]] = []
    completed = 0

    def record_open(seq: int, thread: str, action: str) -> None:
        if thread in published:
            raw_events.append((seq, 0, thread, "ack"))
            published.discard(thread)
        raw_events.append((seq, 1, thread, action))
        opened[thread] = True

    for seq, thread, name, args, held, names, result in calls(lines):
        if name in ("mkdirat", "openat") and names:
            if name == "openat" and isinstance(result, int):
                dir_file_fds.pop((thread, result), None)
                if held and _same_dir(held[0][1], directory):
                    if names[0].startswith(".rime.") and "O_CREAT" in args:
                        dir_attempted.add(thread)
                        pending_publish.add(thread)
                    elif any(names[0].endswith(suffix) for suffix in KINDS):
                        dir_file_fds[(thread, result)] = names[0]
            target = _norm_path(
                names[0] if names[0].startswith("/") or not held else os.path.join(held[0][1], names[0])
            )
            failed = not isinstance(result, int)
            if target != made or (failed and (name, result) != ("mkdirat", "EEXIST")):
                continue
            if name == "mkdirat":
                record_open(seq, thread, "make" if result == 0 else "observe")
                own.add(thread)
                made_writers.add(thread)
            elif "O_DIRECTORY" in args:
                if thread in own:
                    own.discard(thread)
                else:
                    record_open(seq, thread, "observe")
        elif name.startswith("renameat") and isinstance(result, int):
            if _rename_within(held, directory) and len(names) == 2:
                dir_attempted.add(thread)
                pending_publish.add(thread)
        elif name in ("fsync", "fdatasync") and held and result == 0:
            fd_key = (thread, int(held[0][0]))
            path = _norm_path(held[0][1])
            if fd_key in dir_file_fds:
                dir_attempted.add(thread)
                pending_publish.add(thread)
            elif path == parent and opened.get(thread):
                raw_events.append((seq, 1, thread, "sync_parent"))
                opened[thread] = False
            elif path == directory:
                raw_events.append((seq, 1, thread, "publish"))
                published.add(thread)
                publishers.add(thread)
                pending_publish.discard(thread)
                completed += 1

    unclosed = pending_publish | (made_writers - publishers)
    if unclosed:
        raise TraceError(f"writer(s) missing directory fsync in {directory}: {sorted(unclosed)}")
    writer_threads = publishers | dir_attempted | made_writers
    retained = sorted(ev for ev in raw_events if ev[2] in writer_threads)
    if completed == 0 or not retained:
        raise TraceError(f"no directory publication steps found for {made} -> {directory}")
    if expected is not None and completed != expected:
        raise TraceError(f"expected {expected} directory publication(s), observed {completed}")
    writers = _assign_writers(retained)
    out = [(action, writers[thread]) for _, _, thread, action in retained]
    for thread in sorted(published, key=lambda tid: writers[tid]):
        out.append(("ack", writers[thread]))
    return out


def entry_steps(
    lines: Sequence[str], name: str, directory: str, *, expected: int | None = None
) -> list[tuple[str, str]]:
    """The writers' steps holding `name` in `directory` and syncing `directory`, in original syscall
    order, each `(action, writer)`."""
    directory = _norm_path(directory)
    entry_fds: dict[tuple[str, int], int] = {}
    active_hold: dict[str, int] = {}
    pending_dir_sync: dict[str, list[int]] = {}
    raw_events: list[tuple[int, int, str, str]] = []
    completed = 0

    for seq, thread, call, _args, held, names, result in calls(lines):
        if not isinstance(result, int):
            continue
        if call == "openat":
            entry_fds.pop((thread, result), None)
            if held and _same_dir(held[0][1], directory) and names and names[0] == name:
                entry_fds[(thread, result)] = seq
        elif call.startswith("renameat") and _rename_within(held, directory):
            if len(names) == 2 and names[1] == name:
                raw_events.append((seq, 0, thread, "create_hold"))
                active_hold[thread] = seq
                pending_dir_sync.setdefault(thread, []).append(seq)
        elif call in ("fsync", "fdatasync") and held:
            fd_key = (thread, int(held[0][0]))
            if fd_key in entry_fds:
                open_seq = entry_fds[fd_key]
                if thread not in active_hold:
                    raw_events.append((open_seq, 0, thread, "observe_hold"))
                    active_hold[thread] = open_seq
                pending_dir_sync.setdefault(thread, []).append(open_seq)
            elif _same_dir(held[0][1], directory) and thread in active_hold:
                active_hold.pop(thread)
                if pending_dir_sync.get(thread):
                    pending_dir_sync[thread].pop(0)
                raw_events.append((seq, 1, thread, "sync_parent"))
                raw_events.append((seq, 2, thread, "ack"))
                completed += 1

    unsynced_threads = sorted(tid for tid, pending in pending_dir_sync.items() if pending)
    if unsynced_threads:
        raise TraceError(
            f"entry {name} writer(s) missing directory fsync in {directory}: {unsynced_threads}"
        )
    if completed == 0 or not raw_events:
        raise TraceError(f"no completed entry publications found for {name} in {directory}")
    if expected is not None and completed != expected:
        raise TraceError(
            f"expected {expected} completed publication(s) for {name} in {directory}, observed {completed}"
        )
    ordered = sorted(raw_events)
    writers = _assign_writers(ordered)
    out: list[tuple[str, str]] = []
    made = False
    for _, _, thread, action in ordered:
        if action == "create_hold":
            out.append(("observe" if made else "make", writers[thread]))
            made = True
        elif action == "observe_hold":
            if not made:
                raise TraceError(f"entry {name} observed before any creation rename in {directory}")
            out.append(("observe", writers[thread]))
        else:
            out.append((action, writers[thread]))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert rime-fs strace logs into Spock JSONL traces.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dirs", action="store_true", help="Emit observed.spock directory-creation steps.")
    mode.add_argument("--entry", action="store_true", help="Emit observed.spock file-entry steps.")
    parser.add_argument("--expect", type=int, default=None, help="Expected completed publication count.")
    parser.add_argument("positional", nargs="+")
    parsed = parser.parse_args(argv)
    try:
        if parsed.dirs:
            path, made, directory = parsed.positional
            with open(path) as run:
                found = dir_steps(run.readlines(), made, directory, expected=parsed.expect)
        elif parsed.entry:
            path, name, directory = parsed.positional
            with open(path) as run:
                found = entry_steps(run.readlines(), name, directory, expected=parsed.expect)
        else:
            path, directory = parsed.positional
            with open(path) as run:
                found = steps(run.readlines(), directory, expected=parsed.expect)
    except TraceError as err:
        sys.exit(str(err))
    print(json.dumps({"state": {}}))  # the empty cache
    for action, arg in found:
        print(json.dumps({"action": action, "args": [arg]}))


if __name__ == "__main__":
    main()
