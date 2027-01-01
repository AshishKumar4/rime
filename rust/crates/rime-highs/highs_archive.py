"""Single canonical HiGHS source-archive resolver and pinned no-follow mirror publisher.

Shared by `tools/build_rust.sh` (outside `.build.lock`, for both HiGHS archives and `_rime.abi3.so`
mirror reap/publish) and `rust/crates/rime-highs/build.rs` (`verify-local` under
`DEW_HIGHS_LOCAL_ONLY=1`; full `stage --publish-mirror` on direct Cargo builds such as
`tools/rust_gates.py test` and Windows/macOS `setup.py` builds).
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

_IS_UNIX = (
    os.name != "nt"
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NONBLOCK")
)

_CHUNK_BYTES = 65_536
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_REQUIRED_KEYS = frozenset(
    ("commit", "sha256", "top_dir", "url", "max_bytes", "curl_retry", "curl_retry_delay")
)


@dataclass(frozen=True, slots=True)
class HighsPin:
    commit: str
    sha256: str
    top_dir: str
    url: str
    max_bytes: int
    curl_retry: int
    curl_retry_delay: int

    @property
    def archive_name(self) -> str:
        return f"highs-{self.commit}.tar.gz"


class _SignalTerminate(BaseException):
    """Raised from the CLI `SIGTERM` handler so active `finally:` blocks reap `curl` and remove
    unpublished staging files before re-raising default `SIGTERM`."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"terminated by signal {signum}")
        self.signum = signum


_SIGNAL_DEFER_DEPTH = 0
_SIGNAL_PENDING: int | None = None


def _raise_if_signal_pending() -> None:
    global _SIGNAL_PENDING
    if _SIGNAL_DEFER_DEPTH == 0 and _SIGNAL_PENDING is not None:
        sig = _SIGNAL_PENDING
        _SIGNAL_PENDING = None
        if os.name == "posix":
            signal.signal(sig, signal.SIG_IGN)
        if sig == signal.SIGINT:
            raise KeyboardInterrupt
        raise _SignalTerminate(sig)


@contextlib.contextmanager
def _defer_signals() -> Iterator[None]:
    """Defers CLI `SIGINT`/`SIGTERM` delivery across short resource-acquisition, registration, and
    teardown critical sections so no child process or temp/capture file can ever be created or
    retired outside cleanup ownership, while leaving blocking I/O and locks immediately
    interruptible."""
    global _SIGNAL_DEFER_DEPTH
    _SIGNAL_DEFER_DEPTH += 1
    try:
        yield
    finally:
        _SIGNAL_DEFER_DEPTH -= 1
        if sys.exc_info()[0] is None:
            _raise_if_signal_pending()


class VerifyKind(Enum):
    OK = "ok"
    MISSING = "missing"
    SYMLINK = "symlink"
    NOT_REGULAR = "not_regular"
    NOT_DIRECTORY = "not_directory"
    IS_DIRECTORY = "is_directory"
    OVERSIZE = "oversize"
    SHA_MISMATCH = "sha_mismatch"
    IO_ERROR = "io_error"
    STAGE_IO = "stage_io"


@dataclass(frozen=True, slots=True)
class VerifyResult:
    kind: VerifyKind
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.kind is VerifyKind.OK


class InstallKind(Enum):
    OK = "ok"
    TRANSIENT_FETCH = "transient_fetch"
    HTTP_FATAL = "http_fatal"
    INTEGRITY = "integrity"
    LOCAL_IO = "local_io"


@dataclass(frozen=True, slots=True)
class InstallResult:
    kind: InstallKind
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.kind is InstallKind.OK


class _DestWriteError(OSError):
    """Distinguishes local destination write failures from source read failures while streaming."""


class _NotRegularFileError(OSError):
    """Raised on portable platforms when a target exists and is neither a directory nor regular file."""


_TRANSIENT_HTTP_STATUSES = frozenset((408, 425, 429, 500, 502, 503, 504))
_TRANSIENT_CURL_EXITS = frozenset((6, 7, 18, 28, 35, 52, 55, 56, 92))
_CURLE_HTTP_RETURNED_ERROR = 22
_CURLE_FILESIZE_EXCEEDED = 63


@dataclass(frozen=True, slots=True)
class FetchExit:
    returncode: int
    http_status: int | None
    stderr: str


def _configure_utf8_stdio() -> None:
    """Forces UTF-8 on real pipe streams (notably Windows Python 3.12/3.13 ANSI pipes)."""
    for stream, err_mode in ((sys.stdout, "strict"), (sys.stderr, "replace")):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors=err_mode)
            except (OSError, ValueError):
                pass


def _warn(msg: str, prefix: str = "highs_archive") -> None:
    sys.stderr.write(f"{prefix}: warning: {msg}\n")


def _close_fd_capture(fd: int, first_err: OSError | None = None) -> OSError | None:
    if fd < 0:
        return first_err
    try:
        os.close(fd)
    except OSError as exc:
        return first_err if first_err is not None else exc
    return first_err


def _is_highs_part_name(name: str) -> bool:
    """Matches only `highs-<40-hex>.<token>.part` temp files owned by the HiGHS mirror publisher."""
    if not (name.startswith("highs-") and name.endswith(".part")):
        return False
    stem = name[len("highs-") : -len(".part")]
    commit, sep, suffix = stem.partition(".")
    return bool(sep) and bool(suffix) and len(commit) == 40 and all(ch in _HEX_CHARS for ch in commit)


def _is_ext_part_name(name: str) -> bool:
    """Matches only `<32-hex>.<6+-alnum>.part` temp files owned by the extension mirror publisher."""
    parts = name.split(".")
    if len(parts) != 3 or parts[2] != "part":
        return False
    key, tok, _ = parts
    return (
        len(key) == 32
        and all(ch in _HEX_CHARS for ch in key)
        and len(tok) >= 6
        and tok.isalnum()
    )


def parse_pin(path: Path) -> HighsPin:
    data: dict[str, str] = {}
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{idx}: expected key=value")
        key_raw, val_raw = line.split("=", 1)
        key = key_raw.strip()
        val = val_raw.strip()
        if key not in _REQUIRED_KEYS:
            raise ValueError(f"{path}:{idx}: unknown key {key!r}")
        if key in data:
            raise ValueError(f"{path}:{idx}: duplicate key {key!r}")
        data[key] = val

    missing = sorted(_REQUIRED_KEYS - data.keys())
    if missing:
        raise ValueError(f"{path}: missing required key(s): {', '.join(missing)}")

    commit = data["commit"]
    sha256 = data["sha256"].lower()
    if len(commit) != 40 or any(ch not in _HEX_CHARS for ch in commit):
        raise ValueError(f"{path}: invalid commit {commit!r}")
    if len(sha256) != 64 or any(ch not in "0123456789abcdef" for ch in sha256):
        raise ValueError(f"{path}: invalid sha256 {data['sha256']!r}")

    max_bytes = int(data["max_bytes"])
    curl_retry = int(data["curl_retry"])
    curl_retry_delay = int(data["curl_retry_delay"])
    top_dir = data["top_dir"]
    url = data["url"]
    if not top_dir or not url or max_bytes <= 0 or curl_retry <= 0 or curl_retry_delay < 0:
        raise ValueError(f"{path}: invalid pin value")

    return HighsPin(
        commit=commit,
        sha256=sha256,
        top_dir=top_dir,
        url=url,
        max_bytes=max_bytes,
        curl_retry=curl_retry,
        curl_retry_delay=curl_retry_delay,
    )


def _lstat_no_reparse(path: Path) -> os.stat_result:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or (getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR) != 0:
        raise OSError(errno.ELOOP, "refusing symlink")
    return st


def _open_dir_nofollow_unix(path: Path, *, create: bool = False) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
    try:
        return os.open(path, flags)
    except FileNotFoundError:
        if not create:
            raise
    if os.path.islink(path):
        raise OSError(errno.ELOOP, "refusing symlink")
    os.makedirs(path, exist_ok=True)
    return os.open(path, flags)


def _open_child_dir_nofollow_unix(parent_fd: int, name: str, *, create: bool = False) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
    try:
        return os.open(name, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if not create:
            raise
    # The umask governs a directory made here, as it does `os.makedirs`: a node's shared mirror (DEW_RUST_KEPT)
    # is a group's, whose evictor must unlink what a task publishes into it.
    try:
        os.mkdir(name, 0o777, dir_fd=parent_fd)
    except FileExistsError:
        pass
    return os.open(name, flags, dir_fd=parent_fd)


def _open_under(root: Path, sub: str, name: str) -> int:
    if _IS_UNIX:
        rfd = _open_dir_nofollow_unix(root, create=False)
        try:
            sfd = _open_child_dir_nofollow_unix(rfd, sub, create=False)
        finally:
            os.close(rfd)
        try:
            return os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | _O_CLOEXEC,
                dir_fd=sfd,
            )
        finally:
            os.close(sfd)

    root_st = _lstat_no_reparse(root)
    if not stat.S_ISDIR(root_st.st_mode):
        raise OSError(errno.ENOTDIR, "not a directory")
    sub_path = root / sub
    sub_st = _lstat_no_reparse(sub_path)
    if not stat.S_ISDIR(sub_st.st_mode):
        raise OSError(errno.ENOTDIR, "not a directory")
    target = sub_path / name
    tgt_st = _lstat_no_reparse(target)
    if stat.S_ISDIR(tgt_st.st_mode):
        raise OSError(errno.EISDIR, "is a directory")
    if not stat.S_ISREG(tgt_st.st_mode):
        raise _NotRegularFileError(errno.EINVAL, "not a regular file")
    return os.open(target, os.O_RDONLY | _O_BINARY | _O_CLOEXEC)


def _classify_open_oserror(exc: OSError) -> VerifyResult:
    detail = exc.strerror or str(exc)
    if isinstance(exc, _NotRegularFileError):
        return VerifyResult(VerifyKind.NOT_REGULAR, detail)
    if exc.errno == errno.ENOENT:
        return VerifyResult(VerifyKind.MISSING, "not found")
    if exc.errno == errno.ELOOP:
        return VerifyResult(VerifyKind.SYMLINK, "refusing symlink")
    if exc.errno == errno.ENOTDIR:
        return VerifyResult(VerifyKind.NOT_DIRECTORY, detail)
    if exc.errno == errno.EISDIR:
        return VerifyResult(VerifyKind.IS_DIRECTORY, detail)
    return VerifyResult(VerifyKind.IO_ERROR, detail)


def _write_all_fd(dst_fd: int, chunk: bytes) -> None:
    view = memoryview(chunk)
    try:
        while view:
            written = os.write(dst_fd, view)
            view = view[written:]
    except OSError as exc:
        raise _DestWriteError(exc.errno, exc.strerror or str(exc)) from exc


def _stream_verify_fd(
    fd: int,
    expected_sha: str,
    max_bytes: int,
    dst_fd: int | None = None,
    *,
    check_reg: bool = True,
) -> VerifyResult:
    try:
        if check_reg:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                return VerifyResult(VerifyKind.IS_DIRECTORY, "is a directory")
            if not stat.S_ISREG(st.st_mode):
                return VerifyResult(VerifyKind.NOT_REGULAR, "not a regular file")
            if st.st_size > max_bytes:
                return VerifyResult(
                    VerifyKind.OVERSIZE,
                    f"exceeds maximum size ({st.st_size} > {max_bytes} bytes)",
                )
        hasher = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, _CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return VerifyResult(
                    VerifyKind.OVERSIZE,
                    f"exceeds maximum size ({total} > {max_bytes} bytes)",
                )
            hasher.update(chunk)
            if dst_fd is not None:
                _write_all_fd(dst_fd, chunk)
    except _DestWriteError:
        raise
    except OSError as exc:
        return VerifyResult(VerifyKind.IO_ERROR, exc.strerror or str(exc))
    got = hasher.hexdigest()
    if got != expected_sha:
        return VerifyResult(
            VerifyKind.SHA_MISMATCH,
            f"SHA-256 mismatch (expected {expected_sha}, got {got})",
        )
    return VerifyResult(VerifyKind.OK)


def _open_stage_output(stage_to: Path) -> int:
    if _IS_UNIX:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | _O_CLOEXEC
        return os.open(stage_to, flags, 0o600)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY | _O_CLOEXEC
    return os.open(stage_to, flags, 0o600)


def _verify_archive_under(
    root: Path, pin: HighsPin, *, stage_to: Path | None = None
) -> VerifyResult:
    """Verifies `root/highs/<archive_name>` without following symlinks and optionally streams the
    verified bytes into private extraction file `stage_to` in the same pass."""
    try:
        fd = _open_under(root, "highs", pin.archive_name)
    except OSError as exc:
        return _classify_open_oserror(exc)

    stage_fd = -1
    created_stage = False
    res = VerifyResult(VerifyKind.IO_ERROR, "uninitialized")
    try:
        if stage_to is not None:
            stage_fd = _open_stage_output(stage_to)
            created_stage = True
        res = _stream_verify_fd(
            fd,
            pin.sha256,
            pin.max_bytes,
            dst_fd=stage_fd if stage_fd >= 0 else None,
            check_reg=True,
        )
        if res.ok and stage_fd >= 0:
            os.fsync(stage_fd)
            fd_to_close = stage_fd
            stage_fd = -1
            os.close(fd_to_close)
    except OSError as exc:
        res = VerifyResult(VerifyKind.STAGE_IO, f"stage output {stage_to}: {exc.strerror or exc}")
    finally:
        stage_close_err = _close_fd_capture(stage_fd)
        if stage_close_err is not None and res.ok:
            res = VerifyResult(
                VerifyKind.STAGE_IO,
                f"stage output {stage_to}: {stage_close_err.strerror or stage_close_err}",
            )
        src_close_err = _close_fd_capture(fd)
        if src_close_err is not None:
            _warn(
                f"error closing {root / 'highs' / pin.archive_name}: "
                f"{src_close_err.strerror or src_close_err}"
            )
            if res.ok:
                res = VerifyResult(VerifyKind.IO_ERROR, src_close_err.strerror or str(src_close_err))
        if created_stage and not res.ok and stage_to is not None:
            try:
                stage_to.unlink(missing_ok=True)
            except OSError:
                pass
    return res


_TERMINAL_LOCAL_KINDS = frozenset((
    VerifyKind.IO_ERROR,
    VerifyKind.NOT_DIRECTORY,
    VerifyKind.IS_DIRECTORY,
    VerifyKind.STAGE_IO,
))


def _check_local_cache_decision(
    home_dir: Path, pin: HighsPin, *, stage_to: Path | None = None
) -> tuple[VerifyResult, InstallResult | None]:
    """Single canonical local-cache verification decision shared by initial `stage` inspection
    and every peer-race recheck. Returns `None` ONLY when the local archive is missing or
    replaceable (`MISSING`, `SHA_MISMATCH`, `OVERSIZE`, `SYMLINK`, `NOT_REGULAR`)."""
    local_path = home_dir / "highs" / pin.archive_name
    res = _verify_archive_under(home_dir, pin, stage_to=stage_to)
    if res.ok:
        return res, InstallResult(InstallKind.OK)
    if res.kind is VerifyKind.STAGE_IO:
        return res, InstallResult(InstallKind.LOCAL_IO, res.detail)
    if res.kind in _TERMINAL_LOCAL_KINDS:
        return res, InstallResult(InstallKind.LOCAL_IO, f"{local_path}: {res.detail}")
    return res, None


def _same_highs_dir(home_dir: Path, kept_dir: Path) -> bool:
    return os.path.realpath(home_dir / "highs") == os.path.realpath(kept_dir / "highs")


def _create_exclusive_in_dir_unix(dir_fd: int, prefix: str, suffix: str) -> tuple[int, str]:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | _O_CLOEXEC
    for _ in range(64):
        name = f"{prefix}{secrets.token_hex(6)}{suffix}"
        try:
            fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
            return fd, name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, "failed to allocate exclusive temp file")


def _create_exclusive_portable(directory: Path, prefix: str, suffix: str) -> tuple[int, Path]:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_BINARY | _O_CLOEXEC
    for _ in range(64):
        candidate = directory / f"{prefix}{secrets.token_hex(6)}{suffix}"
        try:
            fd = os.open(candidate, flags, 0o600)
            return fd, candidate
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, "failed to allocate exclusive temp file")


def _http_status_from_line(raw_line: bytes) -> int | None:
    line = raw_line.decode("ascii", errors="ignore").strip()
    if not line.startswith("HTTP/"):
        return None
    parts = line.split()
    if len(parts) >= 2 and len(parts[1]) == 3 and parts[1].isdigit():
        return int(parts[1])
    return None


def _classify_stream_and_finish(
    stream_res: VerifyResult,
    fetch_exit: FetchExit | None,
    label: str,
) -> InstallResult:
    if stream_res.kind is VerifyKind.OVERSIZE:
        return InstallResult(InstallKind.INTEGRITY, f"{label}: {stream_res.detail}")
    if fetch_exit is not None and fetch_exit.returncode != 0:
        rc = fetch_exit.returncode
        status = fetch_exit.http_status
        msg = fetch_exit.stderr or (f"HTTP {status}" if status is not None else f"curl exit {rc}")
        if rc == _CURLE_FILESIZE_EXCEEDED:
            return InstallResult(
                InstallKind.INTEGRITY,
                f"{label}: remote archive exceeds max_bytes (curl exit {rc}: {msg})",
            )
        if rc == _CURLE_HTTP_RETURNED_ERROR:
            if status in _TRANSIENT_HTTP_STATUSES:
                return InstallResult(InstallKind.TRANSIENT_FETCH, f"{label}: HTTP {status} ({msg})")
            status_desc = f"HTTP {status}" if status is not None else f"curl exit {rc}"
            return InstallResult(InstallKind.HTTP_FATAL, f"{label}: {status_desc} ({msg})")
        if rc in _TRANSIENT_CURL_EXITS:
            return InstallResult(InstallKind.TRANSIENT_FETCH, f"{label}: {msg}")
        return InstallResult(InstallKind.HTTP_FATAL, f"{label}: curl exit {rc} ({msg})")
    if stream_res.kind is VerifyKind.SHA_MISMATCH:
        return InstallResult(InstallKind.INTEGRITY, f"{label}: {stream_res.detail}")
    if not stream_res.ok:
        return InstallResult(InstallKind.TRANSIENT_FETCH, f"{label}: {stream_res.detail}")
    return InstallResult(InstallKind.OK)


_MAX_CAPTURE_BYTES = 64 * 1024


def _ensure_portable_dirs(dirs: tuple[tuple[Path, str], ...]) -> None:
    for d, desc in dirs:
        if d.exists() or os.path.islink(d):
            if not stat.S_ISDIR(_lstat_no_reparse(d).st_mode):
                raise OSError(errno.ENOTDIR, f"{desc} is not a directory")
        else:
            os.makedirs(d, exist_ok=True)
            _lstat_no_reparse(d)


@dataclass(slots=True)
class _CaptureSlot:
    fd: int
    name: str
    path: Path


class _LocalStage:
    """Platform-abstracted pinned staging directory & retained capture descriptors inside
    `<home_dir>/highs/`."""

    def __init__(self, home_dir: Path, pin: HighsPin) -> None:
        self._home_dir = home_dir
        self._local_dir = home_dir / "highs"
        self._pin = pin
        self._hfd = -1
        self._lfd = -1
        self.tmp_fd = -1
        self._tmp_name = ""
        self._tmp_path: Path | None = None
        self._captures: list[_CaptureSlot] = []

    def open(self) -> None:
        with _defer_signals():
            if _IS_UNIX:
                self._hfd = _open_dir_nofollow_unix(self._home_dir, create=True)
                self._lfd = _open_child_dir_nofollow_unix(self._hfd, "highs", create=True)
                self.tmp_fd, self._tmp_name = _create_exclusive_in_dir_unix(
                    self._lfd, f".{self._pin.archive_name}.", ".tmp"
                )
                return
            _ensure_portable_dirs(
                ((self._home_dir, "local home"), (self._local_dir, "local highs cache"))
            )
            self.tmp_fd, self._tmp_path = _create_exclusive_portable(
                self._local_dir, f".{self._pin.archive_name}.", ".tmp"
            )

    def create_capture(self, suffix: str) -> _CaptureSlot:
        """Creates an exclusive private capture file inside the already-pinned staging directory."""
        with _defer_signals():
            if _IS_UNIX:
                fd, name = _create_exclusive_in_dir_unix(
                    self._lfd, f".{self._pin.archive_name}.", suffix
                )
                slot = _CaptureSlot(fd=fd, name=name, path=self._local_dir / name)
            else:
                fd, path = _create_exclusive_portable(
                    self._local_dir, f".{self._pin.archive_name}.", suffix
                )
                slot = _CaptureSlot(fd=fd, name=path.name, path=path)
            self._captures.append(slot)
            return slot

    def close_capture_fd(self, slot: _CaptureSlot) -> OSError | None:
        with _defer_signals():
            fd = slot.fd
            slot.fd = -1
            return _close_fd_capture(fd)

    def release_capture(self, slot: _CaptureSlot) -> None:
        with _defer_signals():
            self.close_capture_fd(slot)
            try:
                if _IS_UNIX:
                    if self._lfd >= 0:
                        os.unlink(slot.name, dir_fd=self._lfd)
                else:
                    slot.path.unlink(missing_ok=True)
            except OSError:
                pass
            if slot in self._captures:
                self._captures.remove(slot)

    def release_all_captures(self) -> None:
        with _defer_signals():
            for slot in list(self._captures):
                self.release_capture(slot)

    def sync_and_close_tmp(self, *, verified: bool) -> None:
        if verified:
            os.fsync(self.tmp_fd)
            if _IS_UNIX:
                os.fchmod(self.tmp_fd, 0o644)
        with _defer_signals():
            fd = self.tmp_fd
            self.tmp_fd = -1
            os.close(fd)

    def close_tmp_capture(self) -> None:
        with _defer_signals():
            fd = self.tmp_fd
            self.tmp_fd = -1
            _close_fd_capture(fd)

    def publish(self) -> None:
        with _defer_signals():
            if _IS_UNIX:
                os.replace(
                    self._tmp_name,
                    self._pin.archive_name,
                    src_dir_fd=self._lfd,
                    dst_dir_fd=self._lfd,
                )
                self._tmp_name = ""
            else:
                assert self._tmp_path is not None
                os.replace(self._tmp_path, self._local_dir / self._pin.archive_name)
                self._tmp_path = None

    def unlink(self, *, ignore_errors: bool = False) -> None:
        with _defer_signals():
            try:
                if _IS_UNIX:
                    if self._tmp_name and self._lfd >= 0:
                        os.unlink(self._tmp_name, dir_fd=self._lfd)
                        self._tmp_name = ""
                elif self._tmp_path is not None:
                    self._tmp_path.unlink(missing_ok=True)
                    self._tmp_path = None
            except OSError:
                if not ignore_errors:
                    raise

    def close(self) -> None:
        with _defer_signals():
            self.close_tmp_capture()
            lfd = self._lfd
            self._lfd = -1
            _close_fd_capture(lfd)
            hfd = self._hfd
            self._hfd = -1
            _close_fd_capture(hfd)


def _install_verified_local_from_source(
    home_dir: Path,
    pin: HighsPin,
    label: str,
    open_source: Callable[[_LocalStage], tuple[int, Callable[[bool], FetchExit] | None]],
    *,
    check_reg: bool = True,
) -> InstallResult:
    """Single cross-platform local install state machine. Prepares the pinned staging directory and
    exclusive temp file BEFORE invoking `open_source` so unwritable `$DEW_RUST_HOME/highs` fails
    immediately as `InstallKind.LOCAL_IO` without spawning `curl`, and unconditionally reaps any
    started child and unlinks unpublished staging/capture files on `OSError` or `BaseException`."""
    local_path = home_dir / "highs" / pin.archive_name
    stage = _LocalStage(home_dir, pin)
    finish: Callable[[bool], FetchExit] | None = None
    finished = False
    try:
        stage.open()
        # Defer SIGTERM strictly across resource acquisition & `finish` handoff so no spawned child
        # or capture file can ever escape `finally:` ownership; `_stream_verify_fd` stays interruptible.
        with _defer_signals():
            src_fd, finish = open_source(stage)
        stream_res = _stream_verify_fd(
            src_fd, pin.sha256, pin.max_bytes, dst_fd=stage.tmp_fd, check_reg=check_reg
        )
        stage.sync_and_close_tmp(verified=stream_res.ok)
        fetch_exit: FetchExit | None = None
        if finish is not None:
            # Kill ONLY when we aborted before EOF (e.g. OVERSIZE); at EOF (including SHA_MISMATCH)
            # await natural exit so a completed HTTP 200 digest failure never becomes a signal exit.
            abort_early = stream_res.kind is VerifyKind.OVERSIZE
            fetch_exit = finish(abort_early)
            finished = True
        outcome = _classify_stream_and_finish(stream_res, fetch_exit, label)
        if not outcome.ok:
            stage.unlink()
            return outcome
        # Atomic rename replaces any corrupt/truncated file or symlink at the local cache slot.
        stage.publish()
        return InstallResult(InstallKind.OK)
    except OSError as exc:
        with _defer_signals():
            if finish is not None and not finished:
                finished = True
                finish(True)
            stage.close_tmp_capture()
            stage.unlink(ignore_errors=True)
            stage.release_all_captures()
        _, local_decision = _check_local_cache_decision(home_dir, pin)
        if local_decision is not None:
            return local_decision
        return InstallResult(InstallKind.LOCAL_IO, f"{local_path}: {exc.strerror or exc}")
    finally:
        with _defer_signals():
            try:
                if finish is not None and not finished:
                    finished = True
                    finish(True)
            finally:
                stage.close_tmp_capture()
                stage.unlink(ignore_errors=True)
                stage.release_all_captures()
                stage.close()


def _pull_from_mirror(home_dir: Path, kept_dir: Path, pin: HighsPin) -> InstallResult | None:
    """Returns `InstallResult(OK)` on hit, `InstallResult(LOCAL_IO)` if the local cache cannot be
    written, or `None` when the mirror is absent/invalid so the caller may fall back to fetch."""
    mirror_path = kept_dir / "highs" / pin.archive_name
    try:
        if _same_highs_dir(home_dir, kept_dir):
            return None
        src_fd = _open_under(kept_dir, "highs", pin.archive_name)
    except FileNotFoundError:
        return None
    except OSError as exc:
        open_res = _classify_open_oserror(exc)
        _warn(f"ignoring invalid HiGHS mirror {mirror_path}: {open_res.detail}")
        return None
    try:
        res = _install_verified_local_from_source(
            home_dir,
            pin,
            str(mirror_path),
            lambda _stage: (src_fd, None),
            check_reg=True,
        )
    finally:
        close_err = _close_fd_capture(src_fd)
        if close_err is not None:
            _warn(f"ignoring HiGHS mirror {mirror_path}: {close_err.strerror or close_err}")
    if res.ok or res.kind is InstallKind.LOCAL_IO:
        return res
    _warn(f"ignoring invalid HiGHS mirror {mirror_path}: {res.detail}")
    return None


def _read_http_status_from_fd(fd: int) -> int | None:
    """Streams an open header capture descriptor in O(1) memory, capping per-line buffer at 64
    bytes (HTTP status lines always start with `HTTP/x.y NNN`) so even multi-megabyte headers
    never lose the last status line."""
    os.lseek(fd, 0, os.SEEK_SET)
    status: int | None = None
    line_head = bytearray()
    while True:
        chunk = os.read(fd, 8192)
        if not chunk:
            break
        pos = 0
        while pos < len(chunk):
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                if len(line_head) < 64:
                    line_head.extend(chunk[pos : pos + (64 - len(line_head))])
                break
            if len(line_head) < 64:
                line_head.extend(chunk[pos : min(nl, pos + (64 - len(line_head)))])
            parsed = _http_status_from_line(bytes(line_head))
            if parsed is not None:
                status = parsed
            line_head.clear()
            pos = nl + 1
    if line_head:
        parsed = _http_status_from_line(bytes(line_head))
        if parsed is not None:
            status = parsed
    return status


def _read_and_release_http_status(stage: _LocalStage, hdr: _CaptureSlot) -> int | None:
    """Reads the last HTTP status directly from `hdr`'s retained descriptor (no pathname reopen on
    Unix), then closes and unlinks `hdr` via `stage`'s pinned directory."""
    status: int | None = None
    try:
        if hdr.fd >= 0:
            status = _read_http_status_from_fd(hdr.fd)
        else:
            with hdr.path.open("rb") as fh:
                for raw_line in fh:
                    parsed = _http_status_from_line(raw_line)
                    if parsed is not None:
                        status = parsed
    except OSError:
        pass
    finally:
        stage.release_capture(hdr)
    return status


def _read_and_release_stderr_tail(
    stage: _LocalStage,
    err: _CaptureSlot,
    *,
    max_bytes: int = _MAX_CAPTURE_BYTES,
) -> str:
    """Reads up to the last `max_bytes` directly from `err`'s retained descriptor, then closes
    and unlinks `err` via `stage`'s pinned directory."""
    chunks: list[bytes] = []
    try:
        size = os.lseek(err.fd, 0, os.SEEK_END)
        os.lseek(err.fd, size - max_bytes if size > max_bytes else 0, os.SEEK_SET)
        remaining = max_bytes
        while remaining > 0:
            piece = os.read(err.fd, min(8192, remaining))
            if not piece:
                break
            chunks.append(piece)
            remaining -= len(piece)
    except OSError:
        pass
    finally:
        stage.release_capture(err)
    return b"".join(chunks).decode("utf-8", errors="replace").strip()


def _download_with_retries(home_dir: Path, pin: HighsPin) -> InstallResult:
    """Fresh private file per attempt; retries ONLY transient curl/HTTP failures while treating
    local I/O, non-transient HTTP statuses (e.g. 404), exit 63, and digest mismatches as terminal."""
    last_res = InstallResult(InstallKind.TRANSIENT_FETCH, "download did not run")
    for attempt in range(1, pin.curl_retry + 1):
        _, local_decision = _check_local_cache_decision(home_dir, pin)
        if local_decision is not None:
            return local_decision
        spawn_err: list[str] = []

        def open_curl(stage: _LocalStage) -> tuple[int, Callable[[bool], FetchExit] | None]:
            hdr = stage.create_capture(".hdr")
            err = stage.create_capture(".err")
            if _IS_UNIX:
                hdr_arg = f"/dev/fd/{hdr.fd}"
                pass_fds: tuple[int, ...] = (hdr.fd,)
            else:
                close_hdr = stage.close_capture_fd(hdr)
                if close_hdr is not None:
                    raise close_hdr
                hdr_arg = str(hdr.path)
                pass_fds = ()
            try:
                proc = subprocess.Popen(
                    [
                        "curl",
                        "-fsSL",
                        "--max-filesize",
                        str(pin.max_bytes),
                        "-D",
                        hdr_arg,
                        pin.url,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=err.fd,
                    pass_fds=pass_fds,
                )
            except OSError as exc:
                spawn_err.append(exc.strerror or str(exc))
                raise
            try:
                assert proc.stdout is not None
                stdout_fd = proc.stdout.fileno()
            except BaseException:
                if proc.stdout is not None:
                    proc.stdout.close()
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                proc.wait()
                raise

            def finish_curl(abort_early: bool) -> FetchExit:
                assert proc.stdout is not None
                if not proc.stdout.closed:
                    proc.stdout.close()
                if abort_early:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                rc = proc.wait()
                stderr_out = _read_and_release_stderr_tail(stage, err)
                http_status = _read_and_release_http_status(stage, hdr)
                return FetchExit(returncode=rc, http_status=http_status, stderr=stderr_out)

            return stdout_fd, finish_curl

        res = _install_verified_local_from_source(
            home_dir,
            pin,
            pin.url,
            open_curl,
            check_reg=False,
        )
        if spawn_err:
            _, local_decision = _check_local_cache_decision(home_dir, pin)
            if local_decision is not None:
                return local_decision
            return InstallResult(InstallKind.LOCAL_IO, f"{pin.url}: {spawn_err[0]}")
        if res.ok:
            return InstallResult(InstallKind.OK)
        _, local_decision = _check_local_cache_decision(home_dir, pin)
        if local_decision is not None:
            return local_decision
        last_res = res
        if res.kind is not InstallKind.TRANSIENT_FETCH:
            break
        if attempt < pin.curl_retry and pin.curl_retry_delay > 0:
            time.sleep(pin.curl_retry_delay)
    _, local_decision = _check_local_cache_decision(home_dir, pin)
    if local_decision is not None:
        return local_decision
    return last_res


def _open_regular_lock_unix(tmp_fd: int) -> int:
    lock_fd = os.open(
        ".lock",
        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | _O_CLOEXEC,
        0o644,
        dir_fd=tmp_fd,
    )
    try:
        st = os.fstat(lock_fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "mirror lock is not a regular file")
        return lock_fd
    except BaseException:
        _close_fd_capture(lock_fd)
        raise


def _sweep_parts_unix(tmp_fd: int, is_owned_part: Callable[[str], bool]) -> None:
    """Sweeps ONLY dead unlocked regular part files matching `is_owned_part` inside pinned `tmp_fd`.

    `os.scandir(tmp_fd)` leaves `tmp_fd` open (it duplicates internally and closes its own handle),
    so passing `tmp_fd` directly leaks zero descriptors.
    """
    import fcntl

    with os.scandir(tmp_fd) as entries:
        for entry in entries:
            if not is_owned_part(entry.name):
                continue
            fd = -1
            try:
                fd = os.open(
                    entry.name,
                    os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | _O_CLOEXEC,
                    dir_fd=tmp_fd,
                )
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    continue
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                os.unlink(entry.name, dir_fd=tmp_fd)
            except OSError:
                continue
            finally:
                _close_fd_capture(fd)


def _publish_pinned_unix(
    *,
    kept_dir: Path,
    dest_subdir: str,
    dest_name: str,
    part_prefix: str,
    is_owned_part: Callable[[str], bool],
    write_payload: Callable[[int], None],
    warn_prefix: str,
    allow_rmdir_empty_dest: bool,
) -> None:
    """Shared pinned no-follow mirror publication engine used by both HiGHS and `_rime.abi3.so`.

    Pins `kept_dir`, `dest_subdir`, and `.tmp` via `O_DIRECTORY | O_NOFOLLOW`, serializes temp
    registration on regular-file non-blocking `.tmp/.lock`, sweeps only owned stale parts, writes
    and syncs payload, replaces atomically via `dir_fd`, and traps all `OSError`s (including
    delayed `os.close` write errors) inside the optional-mirror warning boundary.
    """
    import fcntl

    dst_display = kept_dir / dest_subdir / dest_name
    kept_fd = -1
    dest_fd = -1
    tmp_fd = -1
    lock_fd = -1
    part_fd = -1
    part_name = ""
    pub_err: OSError | None = None
    try:
        with _defer_signals():
            kept_fd = _open_dir_nofollow_unix(kept_dir, create=True)
            dest_fd = _open_child_dir_nofollow_unix(kept_fd, dest_subdir, create=True)
        try:
            dst_st = os.lstat(dest_name, dir_fd=dest_fd)
            if stat.S_ISLNK(dst_st.st_mode):
                raise OSError(errno.ELOOP, "refusing symlink")
            if allow_rmdir_empty_dest and stat.S_ISDIR(dst_st.st_mode):
                os.rmdir(dest_name, dir_fd=dest_fd)
            elif not stat.S_ISREG(dst_st.st_mode):
                raise OSError(errno.EINVAL, "not a regular file")
        except FileNotFoundError:
            pass

        with _defer_signals():
            tmp_fd = _open_child_dir_nofollow_unix(kept_fd, ".tmp", create=True)
            lock_fd = _open_regular_lock_unix(tmp_fd)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        _sweep_parts_unix(tmp_fd, is_owned_part)
        with _defer_signals():
            part_fd, part_name = _create_exclusive_in_dir_unix(tmp_fd, part_prefix, ".part")
            fcntl.flock(part_fd, fcntl.LOCK_EX)
            fd_to_close = lock_fd
            lock_fd = -1
            os.close(fd_to_close)

        write_payload(part_fd)
        os.fsync(part_fd)
        os.fchmod(part_fd, 0o644)

        # Re-acquire `.lock` before closing `part_fd` so no concurrent sweeper can touch `part_name`
        # after `part_fd`'s flock releases, and any delayed close error aborts BEFORE `os.replace`.
        with _defer_signals():
            lock_fd = _open_regular_lock_unix(tmp_fd)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        with _defer_signals():
            part_close = part_fd
            part_fd = -1
            os.close(part_close)

        try:
            dst_st = os.lstat(dest_name, dir_fd=dest_fd)
            if stat.S_ISLNK(dst_st.st_mode):
                raise OSError(errno.ELOOP, "refusing symlink")
            if not stat.S_ISREG(dst_st.st_mode):
                raise OSError(errno.EINVAL, "not a regular file")
        except FileNotFoundError:
            pass

        with _defer_signals():
            os.replace(part_name, dest_name, src_dir_fd=tmp_fd, dst_dir_fd=dest_fd)
            part_name = ""
    except OSError as exc:
        pub_err = exc
    finally:
        with _defer_signals():
            if part_name and tmp_fd >= 0:
                try:
                    os.unlink(part_name, dir_fd=tmp_fd)
                except OSError as exc:
                    if pub_err is None:
                        pub_err = exc
            for fd in (part_fd, lock_fd, tmp_fd, dest_fd, kept_fd):
                pub_err = _close_fd_capture(fd, pub_err)
    if pub_err is not None:
        _warn(f"failed to publish {dst_display}: {pub_err.strerror or pub_err}", prefix=warn_prefix)


def _copy_verified_local_to_fd(home_dir: Path, pin: HighsPin, dst_fd: int) -> None:
    src_fd = _open_under(home_dir, "highs", pin.archive_name)
    try:
        src_res = _stream_verify_fd(src_fd, pin.sha256, pin.max_bytes, dst_fd=dst_fd, check_reg=True)
        if not src_res.ok:
            raise OSError(errno.EINVAL, src_res.detail)
    finally:
        close_err = _close_fd_capture(src_fd)
        if close_err is not None:
            raise close_err


def _publish_mirror_portable(
    pin: HighsPin, home_dir: Path, kept_dir: Path, mirror_path: Path
) -> None:
    mirror_dir = kept_dir / "highs"
    pub_tmp = kept_dir / ".tmp"
    part_fd = -1
    part_path: Path | None = None
    pub_err: OSError | None = None
    try:
        _ensure_portable_dirs(
            ((kept_dir, str(kept_dir)), (mirror_dir, str(mirror_dir)), (pub_tmp, str(pub_tmp)))
        )
        if mirror_path.exists() or os.path.islink(mirror_path):
            if not stat.S_ISREG(_lstat_no_reparse(mirror_path).st_mode):
                raise OSError(errno.EINVAL, "not a regular file")
        with _defer_signals():
            part_fd, part_path = _create_exclusive_portable(pub_tmp, f"highs-{pin.commit}.", ".part")
        _copy_verified_local_to_fd(home_dir, pin, part_fd)
        os.fsync(part_fd)
        with _defer_signals():
            part_close = part_fd
            part_fd = -1
            os.close(part_close)
        if mirror_path.exists() or os.path.islink(mirror_path):
            if not stat.S_ISREG(_lstat_no_reparse(mirror_path).st_mode):
                raise OSError(errno.EINVAL, "not a regular file")
        with _defer_signals():
            os.replace(part_path, mirror_path)
            part_path = None
    except OSError as exc:
        pub_err = exc
    finally:
        with _defer_signals():
            pub_err = _close_fd_capture(part_fd, pub_err)
            if part_path is not None:
                try:
                    part_path.unlink(missing_ok=True)
                except OSError as exc:
                    if pub_err is None:
                        pub_err = exc
    if pub_err is not None:
        _warn(f"failed to publish {mirror_path}: {pub_err.strerror or pub_err}")


def publish_mirror(pin: HighsPin, home_dir: Path, kept_dir: Path) -> None:
    """Best-effort unlocked mirror publish/repair from a verified local archive. Never aborts a
    verified local build when the optional mirror is uninspectable, symlinked, or unwritable."""
    mirror_dir = kept_dir / "highs"
    mirror_path = mirror_dir / pin.archive_name
    try:
        if _same_highs_dir(home_dir, kept_dir):
            return
        if not _verify_archive_under(home_dir, pin).ok:
            return
        mirror_res = _verify_archive_under(kept_dir, pin)
        if mirror_res.ok:
            return
        if mirror_res.kind in (VerifyKind.SYMLINK, VerifyKind.NOT_REGULAR):
            _warn(f"failed to publish {mirror_path}: {mirror_res.detail}")
            return
        if mirror_res.kind in (VerifyKind.IS_DIRECTORY, VerifyKind.NOT_DIRECTORY):
            _warn(f"failed to inspect HiGHS mirror {mirror_path}: {mirror_res.detail}")
            return
        if mirror_res.kind is not VerifyKind.MISSING:
            _warn(f"repairing invalid HiGHS mirror {mirror_path} ({mirror_res.detail})")

        if _IS_UNIX:
            _publish_pinned_unix(
                kept_dir=kept_dir,
                dest_subdir="highs",
                dest_name=pin.archive_name,
                part_prefix=f"highs-{pin.commit}.",
                is_owned_part=_is_highs_part_name,
                write_payload=lambda part_fd: _copy_verified_local_to_fd(home_dir, pin, part_fd),
                warn_prefix="highs_archive",
                allow_rmdir_empty_dest=False,
            )
        else:
            _publish_mirror_portable(pin, home_dir, kept_dir, mirror_path)
    except OSError as exc:
        _warn(f"failed to publish {mirror_path}: {exc.strerror or exc}")


def reap_ext_mirror(kept_dir: Path) -> None:
    """Best-effort non-blocking sweep of dead extension `.part` files inside pinned `kept_dir/.tmp`."""
    if not _IS_UNIX:
        return
    import fcntl

    kfd = tfd = lfd = -1
    try:
        kfd = _open_dir_nofollow_unix(kept_dir, create=False)
        tfd = _open_child_dir_nofollow_unix(kfd, ".tmp", create=False)
        lfd = _open_regular_lock_unix(tfd)
        fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _sweep_parts_unix(tfd, _is_ext_part_name)
    except OSError:
        pass
    finally:
        for fd in (lfd, tfd, kfd):
            _close_fd_capture(fd)


def publish_ext_mirror(kept_dir: Path, key: str, ext: str, src_path: Path) -> None:
    """Best-effort pinned no-follow mirror publication for `_rime.abi3.so`."""
    if not _IS_UNIX:
        return

    def write_ext_payload(part_fd: int) -> None:
        sfd = os.open(src_path, os.O_RDONLY | _O_CLOEXEC)
        try:
            total = 0
            while True:
                chunk = os.read(sfd, _CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                view = memoryview(chunk)
                while view:
                    view = view[os.write(part_fd, view) :]
            if total == 0:
                raise OSError(errno.EINVAL, "empty source artifact")
        finally:
            close_err = _close_fd_capture(sfd)
            if close_err is not None:
                raise close_err

    _publish_pinned_unix(
        kept_dir=kept_dir,
        dest_subdir=key,
        dest_name=ext,
        part_prefix=f"{key}.",
        is_owned_part=_is_ext_part_name,
        write_payload=write_ext_payload,
        warn_prefix="build_rust.sh",
        allow_rmdir_empty_dest=True,
    )


def _emit_resolved(pin: HighsPin, home_dir: Path, stage_to: Path | None = None) -> None:
    archive_path = home_dir / "highs" / pin.archive_name
    lines = [pin.commit, pin.sha256, pin.top_dir, str(pin.max_bytes), str(archive_path)]
    if stage_to is not None:
        lines.append(str(stage_to))
    sys.stdout.write("\n".join(lines) + "\n")


def _parse_stage_flags(rest: list[str]) -> tuple[Path | None, bool, Path | None]:
    do_publish = False
    stage_to: Path | None = None
    pos: list[str] = []
    idx = 0
    while idx < len(rest):
        arg = rest[idx]
        if arg == "--publish-mirror":
            do_publish = True
        elif arg == "--stage-to":
            if idx + 1 >= len(rest) or not rest[idx + 1]:
                raise ValueError("--stage-to requires a destination path")
            stage_to = Path(rest[idx + 1])
            idx += 1
        else:
            pos.append(arg)
        idx += 1
    kept_dir = Path(pos[0]) if pos and pos[0] else None
    return kept_dir, do_publish, stage_to


def _run_stage_mode(
    pin: HighsPin,
    home_dir: Path,
    kept_dir: Path | None,
    *,
    do_publish: bool,
    stage_to: Path | None,
) -> int:
    local_path = home_dir / "highs" / pin.archive_name
    local_res, local_decision = _check_local_cache_decision(home_dir, pin, stage_to=stage_to)
    if local_decision is not None:
        if not local_decision.ok:
            sys.stderr.write(f"highs_archive: error: {local_decision.detail}\n")
            return 1
    else:
        if local_res.kind is not VerifyKind.MISSING:
            _warn(f"repairing invalid local HiGHS archive {local_path}: {local_res.detail}")
        pulled = _pull_from_mirror(home_dir, kept_dir, pin) if kept_dir is not None else None
        if pulled is not None and not pulled.ok:
            sys.stderr.write(
                f"highs_archive: error: failed staging HiGHS archive {pin.archive_name}: "
                f"{pulled.detail}\n"
            )
            return 1
        if pulled is None:
            dl_res = _download_with_retries(home_dir, pin)
            if not dl_res.ok:
                sys.stderr.write(
                    f"highs_archive: error: failed staging verified HiGHS archive "
                    f"{pin.archive_name}: {dl_res.detail}\n"
                )
                return 1
        if stage_to is not None:
            stage_res = _verify_archive_under(home_dir, pin, stage_to=stage_to)
            if not stage_res.ok:
                sys.stderr.write(
                    f"highs_archive: error: failed staging verified copy to {stage_to}: "
                    f"{stage_res.detail}\n"
                )
                return 1
    if do_publish and kept_dir is not None:
        publish_mirror(pin, home_dir, kept_dir)
    _emit_resolved(pin, home_dir, stage_to)
    return 0


def _run_with_signal_unwind(action: Callable[[], int]) -> int:
    """Installs unified deferral-aware `SIGINT`/`SIGTERM` handlers when default handlers are active
    on POSIX main threads so supervisor `SIGTERM` and interactive `SIGINT` unwind `finally:`
    cleanup (reaping `curl` and removing unpublished staging/part files) with zero handoff gaps
    before replaying `KeyboardInterrupt` or default `SIGTERM`."""
    global _SIGNAL_DEFER_DEPTH, _SIGNAL_PENDING
    if os.name != "posix" or threading.current_thread() is not threading.main_thread():
        return action()

    installed: dict[int, object] = {}
    if hasattr(signal, "SIGTERM"):
        prev_term = signal.getsignal(signal.SIGTERM)
        if prev_term == signal.SIG_DFL:
            installed[signal.SIGTERM] = prev_term
    if hasattr(signal, "SIGINT"):
        prev_int = signal.getsignal(signal.SIGINT)
        if prev_int is signal.default_int_handler:
            installed[signal.SIGINT] = prev_int
    if not installed:
        return action()

    _SIGNAL_DEFER_DEPTH = 0
    _SIGNAL_PENDING = None

    def _on_signal(signum: int, _frame: object) -> None:
        global _SIGNAL_PENDING
        if _SIGNAL_DEFER_DEPTH > 0:
            if _SIGNAL_PENDING is None:
                _SIGNAL_PENDING = signum
            signal.signal(signum, signal.SIG_IGN)
            return
        signal.signal(signum, signal.SIG_IGN)
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise _SignalTerminate(signum)

    for signum in installed:
        signal.signal(signum, _on_signal)
    terminated_sig: int | None = None
    try:
        rc = action()
        _raise_if_signal_pending()
        return rc
    except _SignalTerminate as term:
        _SIGNAL_PENDING = None
        terminated_sig = term.signum
        for signum, prev in installed.items():
            signal.signal(signum, signal.SIG_DFL if signum == term.signum else prev)
        os.kill(os.getpid(), term.signum)
        return 128 + term.signum
    finally:
        _SIGNAL_DEFER_DEPTH = 0
        _SIGNAL_PENDING = None
        if terminated_sig is None:
            for signum, prev in installed.items():
                signal.signal(signum, prev)


def main(argv: list[str]) -> int:
    _configure_utf8_stdio()
    if len(argv) < 2:
        sys.stderr.write(
            "usage: highs_archive.py <verify-local|stage|publish|reap-ext|publish-ext> ...\n"
        )
        return 2
    mode = argv[1]
    if mode == "reap-ext":
        if len(argv) != 3:
            sys.stderr.write("usage: highs_archive.py reap-ext <kept_dir>\n")
            return 2
        reap_ext_mirror(Path(argv[2]))
        return 0
    if mode == "publish-ext":
        if len(argv) != 6:
            sys.stderr.write("usage: highs_archive.py publish-ext <kept_dir> <key> <ext> <src>\n")
            return 2
        publish_ext_mirror(Path(argv[2]), argv[3], argv[4], Path(argv[5]))
        return 0

    if len(argv) < 4:
        sys.stderr.write(
            "usage: highs_archive.py <verify-local|stage|publish> "
            "<pin_file> <home_dir> [kept_dir] [--publish-mirror] [--stage-to <path>]\n"
        )
        return 2
    pin_file = Path(argv[2])
    try:
        pin = parse_pin(pin_file)
        kept_dir, do_publish, stage_to = _parse_stage_flags(argv[4:])
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"highs_archive: {exc}\n")
        return 2

    home_dir = Path(argv[3])

    if mode == "verify-local":
        res = _verify_archive_under(home_dir, pin, stage_to=stage_to)
        if res.ok:
            _emit_resolved(pin, home_dir, stage_to)
            return 0
        local_path = home_dir / "highs" / pin.archive_name
        if res.kind is VerifyKind.MISSING:
            sys.stderr.write(
                f"highs_archive: verified local HiGHS archive {local_path} is missing while "
                "DEW_HIGHS_LOCAL_ONLY=1; refusing network download under build lock\n"
            )
        else:
            sys.stderr.write(
                f"highs_archive: cached HiGHS archive {local_path} refused: {res.detail}\n"
            )
        return 1

    if mode == "stage":
        return _run_with_signal_unwind(
            lambda: _run_stage_mode(
                pin, home_dir, kept_dir, do_publish=do_publish, stage_to=stage_to
            )
        )

    if mode == "publish":
        if kept_dir is not None:
            return _run_with_signal_unwind(lambda: (publish_mirror(pin, home_dir, kept_dir), 0)[1])
        return 0

    sys.stderr.write(f"highs_archive: unknown mode {mode!r}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
