"""Cross-platform behavioral CLI tests for `rust/crates/rime-highs/highs_archive.py`."""

from __future__ import annotations

import hashlib
import os
import signal
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESOLVER = ROOT / "rust" / "crates" / "rime-highs" / "highs_archive.py"
COMMIT = "a" * 40
TOP_DIR = f"HiGHS-{COMMIT}"


def _make_sample_tar_gz(dest: Path, body: bytes) -> tuple[bytes, str]:
    src_dir = dest.parent / f"{dest.stem}_src" / TOP_DIR
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "LICENSE.txt").write_bytes(body)
    with tarfile.open(dest, "w:gz") as tf:
        tf.add(src_dir, arcname=TOP_DIR)
    raw = dest.read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def _write_pin(
    pin_path: Path,
    sha256: str,
    *,
    max_bytes: int = 67_108_864,
    curl_retry: int = 3,
    curl_retry_delay: int = 0,
) -> Path:
    pin_path.write_text(
        f"commit={COMMIT}\n"
        f"sha256={sha256}\n"
        f"top_dir={TOP_DIR}\n"
        f"url=https://example.invalid/highs-{COMMIT}.tar.gz\n"
        f"max_bytes={max_bytes}\n"
        f"curl_retry={curl_retry}\n"
        f"curl_retry_delay={curl_retry_delay}\n",
        encoding="utf-8",
    )
    return pin_path


def _run_resolver(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    run_env = dict(os.environ if env is None else env)
    run_env["PYTHONUTF8"] = "1"
    run_env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(RESOLVER), *args],
        capture_output=True,
        text=True,
        env=run_env,
        check=False,
    )


def test_highs_archive_stage_mirror_repair_and_stage_to(tmp_path: Path) -> None:
    """Exercises mirror pull, corrupt local cache repair, unwritable-mirror warning preservation,
    `verify-local` fail-closed checks, and private `--stage-to` streaming across Linux, macOS,
    and Windows."""
    good_bytes, good_sha = _make_sample_tar_gz(tmp_path / "good.tar.gz", b"MIT License\n")
    bad_bytes, _ = _make_sample_tar_gz(tmp_path / "bad.tar.gz", b"Tampered License\n")
    pin = _write_pin(tmp_path / "highs_pin.txt", good_sha)

    home = tmp_path / "home"
    kept = tmp_path / "kept"
    archive_name = f"highs-{COMMIT}.tar.gz"
    (kept / "highs").mkdir(parents=True)
    (kept / "highs" / archive_name).write_bytes(good_bytes)

    # Local-only refuses missing cache without consulting mirror or network.
    miss = _run_resolver("verify-local", str(pin), str(home))
    assert miss.returncode != 0 and "DEW_HIGHS_LOCAL_ONLY=1" in miss.stderr

    # Stage pulls verified bytes from mirror into cold local cache.
    staged = _run_resolver("stage", str(pin), str(home), str(kept), "--publish-mirror")
    assert staged.returncode == 0, staged.stderr
    local_arc = home / "highs" / archive_name
    assert local_arc.read_bytes() == good_bytes

    # Corrupt local archive fails verify-local, then repairs atomically from valid mirror on stage.
    local_arc.write_bytes(bad_bytes)
    bad_local = _run_resolver("verify-local", str(pin), str(home))
    assert bad_local.returncode != 0 and "SHA-256 mismatch" in bad_local.stderr

    repaired = _run_resolver("stage", str(pin), str(home), str(kept), "--publish-mirror")
    assert repaired.returncode == 0, repaired.stderr
    assert local_arc.read_bytes() == good_bytes
    assert str(local_arc) in repaired.stderr

    # Unwritable corrupt mirror warns with the mirror path without aborting a verified local build.
    bad_kept = tmp_path / "bad_kept"
    (bad_kept / "highs").mkdir(parents=True)
    bad_mirror = bad_kept / "highs" / archive_name
    bad_mirror.write_bytes(bad_bytes)
    (bad_kept / ".tmp").write_bytes(b"blocker-file")
    warned = _run_resolver("stage", str(pin), str(home), str(bad_kept), "--publish-mirror")
    assert warned.returncode == 0, warned.stderr
    assert str(bad_mirror) in warned.stderr

    # Private --stage-to writes verified copy once and fails closed if target already exists.
    stage_copy = tmp_path / "staged.tar.gz"
    ok_stage = _run_resolver("verify-local", str(pin), str(home), "--stage-to", str(stage_copy))
    assert ok_stage.returncode == 0, ok_stage.stderr
    assert stage_copy.read_bytes() == good_bytes
    dup_stage = _run_resolver("stage", str(pin), str(home), str(kept), "--stage-to", str(stage_copy))
    assert dup_stage.returncode != 0 and str(stage_copy) in dup_stage.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_highs_archive_publishes_into_a_shared_mirror_what_its_group_can_evict(tmp_path: Path) -> None:
    """A publish into a cold mirror under a group's umask (0002, a node's tasks') makes its directories the
    group's to write, so the mirror's evictor, another user of the group, can unlink the archive."""
    good_bytes, good_sha = _make_sample_tar_gz(tmp_path / "good.tar.gz", b"MIT License\n")
    pin = _write_pin(tmp_path / "highs_pin.txt", good_sha)
    home, source, mirror = tmp_path / "home", tmp_path / "source", tmp_path / "mirror"
    (source / "highs").mkdir(parents=True)
    (source / "highs" / f"highs-{COMMIT}.tar.gz").write_bytes(good_bytes)
    mirror.mkdir()
    assert _run_resolver("stage", str(pin), str(home), str(source)).returncode == 0
    umask = os.umask(0o002)
    try:
        published = _run_resolver("stage", str(pin), str(home), str(mirror), "--publish-mirror")
    finally:
        os.umask(umask)
    assert published.returncode == 0, published.stderr
    assert (mirror / "highs" / f"highs-{COMMIT}.tar.gz").read_bytes() == good_bytes
    made = [path for path in mirror.rglob("*") if path.is_dir()]
    assert made and all(path.stat().st_mode & stat.S_IWGRP for path in made), made


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal and /dev/fd curl-shim semantics")
def test_highs_archive_retries_large_io_dir_rotation_and_signal_unwind(tmp_path: Path) -> None:
    """Covers large-header 429 + 256 KiB stderr deadlock prevention, directory-rotation-before-429
    inherited `/dev/fd` header capture, non-retryable terminal fetch statuses (63/404/SHA mismatch),
    and clean `curl` reaping + staging-file cleanup on BOTH `SIGTERM` and `SIGINT` (while respecting
    inherited `SIG_IGN`)."""
    good_tar = tmp_path / "good.tar.gz"
    good_bytes, good_sha = _make_sample_tar_gz(good_tar, b"MIT License\n")
    pin = _write_pin(tmp_path / "highs_pin.txt", good_sha, curl_retry=3, curl_retry_delay=0)

    # 1. 80 KiB headers + 256 KiB stderr on HTTP 429 retry to HTTP 200 without pipe deadlock.
    home_big = tmp_path / "home_big"
    shims_big = tmp_path / "shims_big"
    shims_big.mkdir()
    cnt_big = tmp_path / "cnt_big.txt"
    curl_big = shims_big / "curl"
    curl_big.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"cnt_p = pathlib.Path({str(cnt_big)!r})\n"
        "n = int(cnt_p.read_text()) + 1 if cnt_p.exists() else 1\n"
        "cnt_p.write_text(str(n))\n"
        "hdr = sys.argv[sys.argv.index('-D') + 1]\n"
        "if n == 1:\n"
        "    with open(hdr, 'wb') as f:\n"
        "        f.write(b'HTTP/1.1 429 Too Many Requests\\r\\n')\n"
        "        f.write(b'X-Pad: ' + b'a' * 80_000 + b'\\r\\n\\r\\n')\n"
        "    sys.stderr.buffer.write(b'E' * 262_144)\n"
        "    sys.stderr.buffer.flush()\n"
        "    sys.exit(22)\n"
        "with open(hdr, 'wb') as f:\n"
        "    f.write(b'HTTP/1.1 200 OK\\r\\n\\r\\n')\n"
        f"sys.stdout.buffer.write(pathlib.Path({str(good_tar)!r}).read_bytes())\n",
        encoding="utf-8",
    )
    curl_big.chmod(0o755)
    env_big = {**os.environ, "PATH": f"{shims_big}:{os.environ.get('PATH', '')}"}
    res_big = _run_resolver("stage", str(pin), str(home_big), env=env_big)
    assert res_big.returncode == 0, res_big.stderr
    assert int(cnt_big.read_text()) == 2
    assert (home_big / "highs" / f"highs-{COMMIT}.tar.gz").read_bytes() == good_bytes

    # 2. Directory rotation before curl writes 429 headers still retries via inherited /dev/fd.
    home_rot = tmp_path / "home_rot"
    rotated_aside = tmp_path / "home_rot_aside"
    shims_rot = tmp_path / "shims_rot"
    shims_rot.mkdir()
    cnt_rot = tmp_path / "cnt_rot.txt"
    curl_rot = shims_rot / "curl"
    curl_rot.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        f"cnt_p = pathlib.Path({str(cnt_rot)!r})\n"
        "n = int(cnt_p.read_text()) + 1 if cnt_p.exists() else 1\n"
        "cnt_p.write_text(str(n))\n"
        "hdr = sys.argv[sys.argv.index('-D') + 1]\n"
        "assert hdr.startswith('/dev/fd/'), hdr\n"
        "if n == 1:\n"
        f"    hdir = pathlib.Path({str(home_rot / 'highs')!r})\n"
        f"    os.replace(hdir, pathlib.Path({str(rotated_aside)!r}))\n"
        "    hdir.mkdir()\n"
        "    with open(hdr, 'wb') as f:\n"
        "        f.write(b'HTTP/1.1 429 Too Many Requests\\r\\n\\r\\n')\n"
        "    sys.exit(22)\n"
        "with open(hdr, 'wb') as f:\n"
        "    f.write(b'HTTP/1.1 200 OK\\r\\n\\r\\n')\n"
        f"sys.stdout.buffer.write(pathlib.Path({str(good_tar)!r}).read_bytes())\n",
        encoding="utf-8",
    )
    curl_rot.chmod(0o755)
    env_rot = {**os.environ, "PATH": f"{shims_rot}:{os.environ.get('PATH', '')}"}
    res_rot = _run_resolver("stage", str(pin), str(home_rot), env=env_rot)
    assert res_rot.returncode == 0, res_rot.stderr
    assert int(cnt_rot.read_text()) == 2
    assert list(rotated_aside.iterdir()) == []
    assert [p.name for p in (home_rot / "highs").iterdir()] == [f"highs-{COMMIT}.tar.gz"]

    # 3. Terminal outcomes (exit 63 max-filesize, HTTP 404, HTTP 200 SHA mismatch) do not retry.
    for label, status_line, exit_code, body in (
        ("max_size", b"HTTP/1.1 200 OK\r\n\r\n", 63, b""),
        ("http_404", b"HTTP/1.1 404 Not Found\r\n\r\n", 22, b""),
        ("bad_sha", b"HTTP/1.1 200 OK\r\n\r\n", 0, b"corrupt-payload"),
    ):
        shims_t = tmp_path / f"shims_{label}"
        shims_t.mkdir()
        cnt_t = tmp_path / f"cnt_{label}.txt"
        c_t = shims_t / "curl"
        c_t.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, sys\n"
            f"cnt_p = pathlib.Path({str(cnt_t)!r})\n"
            "cnt_p.write_text(str((int(cnt_p.read_text()) if cnt_p.exists() else 0) + 1))\n"
            "hdr = sys.argv[sys.argv.index('-D') + 1]\n"
            f"with open(hdr, 'wb') as f: f.write({status_line!r})\n"
            f"sys.stdout.buffer.write({body!r})\n"
            f"sys.exit({exit_code})\n",
            encoding="utf-8",
        )
        c_t.chmod(0o755)
        res_t = _run_resolver(
            "stage",
            str(pin),
            str(tmp_path / f"home_{label}"),
            env={**os.environ, "PATH": f"{shims_t}:{os.environ.get('PATH', '')}"},
        )
        assert res_t.returncode != 0 and int(cnt_t.read_text()) == 1

    # 3b. Real streaming max_bytes overflow: curl ignores --max-filesize and emits a valid-SHA-256
    #     128 KiB payload exceeding the 64 KiB pin cap; resolver must abort streaming on attempt 1
    #     with "exceeds maximum size" and leave zero staging or archive files behind.
    oversized_body = b"Z" * (128 * 1024)
    oversized_sha = hashlib.sha256(oversized_body).hexdigest()
    oversized_pin = _write_pin(
        tmp_path / "oversized_pin.txt",
        oversized_sha,
        max_bytes=64 * 1024,
        curl_retry=3,
        curl_retry_delay=0,
    )
    home_over = tmp_path / "home_over"
    shims_over = tmp_path / "shims_over"
    shims_over.mkdir()
    cnt_over = tmp_path / "cnt_over.txt"
    c_over = shims_over / "curl"
    c_over.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"cnt_p = pathlib.Path({str(cnt_over)!r})\n"
        "cnt_p.write_text(str((int(cnt_p.read_text()) if cnt_p.exists() else 0) + 1))\n"
        "hdr = sys.argv[sys.argv.index('-D') + 1]\n"
        "with open(hdr, 'wb') as f: f.write(b'HTTP/1.1 200 OK\\r\\n\\r\\n')\n"
        "try:\n"
        "    sys.stdout.buffer.write(b'Z' * (128 * 1024))\n"
        "    sys.stdout.buffer.flush()\n"
        "except BrokenPipeError:\n"
        "    pass\n",
        encoding="utf-8",
    )
    c_over.chmod(0o755)
    res_over = _run_resolver(
        "stage",
        str(oversized_pin),
        str(home_over),
        env={**os.environ, "PATH": f"{shims_over}:{os.environ.get('PATH', '')}"},
    )
    assert res_over.returncode != 0 and "exceeds maximum size" in res_over.stderr
    assert int(cnt_over.read_text()) == 1
    assert list((home_over / "highs").iterdir()) == []

    # 4. Both SIGTERM (default supervisor signal) and SIGINT reap curl and remove .tmp/.hdr/.err,
    #    including deterministic signal delivery inside the post-Popen/pre-open_source-return window.
    for sig_name, sig_num, use_default_int in (
        ("sigterm", signal.SIGTERM, False),
        ("sigint", signal.SIGINT, True),
    ):
        home_win = tmp_path / f"home_{sig_name}_window"
        shims_win = tmp_path / f"shims_{sig_name}_window"
        shims_win.mkdir()
        pid_win = tmp_path / f"{sig_name}_window_curl.pid"
        ready_win = tmp_path / f"{sig_name}_window_curl.ready"
        curl_win = shims_win / "curl"
        curl_win.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, time\n"
            f"pathlib.Path({str(ready_win)!r}).write_text('ready')\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        curl_win.chmod(0o755)
        sig_init = (
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n" if use_default_int else ""
        )
        window_runner = (
            "import os, pathlib, runpy, signal, subprocess, sys, time\n"
            f"{sig_init}"
            "_orig_popen = subprocess.Popen\n"
            "def _hooked_popen(*a, **kw):\n"
            "    proc = _orig_popen(*a, **kw)\n"
            f"    pathlib.Path({str(pid_win)!r}).write_text(str(proc.pid))\n"
            "    deadline = time.monotonic() + 10.0\n"
            f"    while not pathlib.Path({str(ready_win)!r}).is_file():\n"
            "        assert time.monotonic() < deadline and proc.poll() is None\n"
            "        time.sleep(0.01)\n"
            f"    os.kill(os.getpid(), {int(sig_num)})\n"
            "    return proc\n"
            "subprocess.Popen = _hooked_popen\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        proc_win = subprocess.Popen(
            [sys.executable, "-c", window_runner, str(RESOLVER), "stage", str(pin), str(home_win)],
            env={
                **os.environ,
                "PATH": f"{shims_win}:{os.environ.get('PATH', '')}",
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
            },
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _, err_win = proc_win.communicate(timeout=15)
        finally:
            if proc_win.poll() is None:
                proc_win.kill()
                proc_win.wait(timeout=5)
        if sig_num == signal.SIGTERM:
            assert proc_win.returncode == -signal.SIGTERM
        else:
            assert proc_win.returncode != 0 and "KeyboardInterrupt" in err_win
        curl_win_pid = int(pid_win.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(curl_win_pid, 0)
        assert list((home_win / "highs").iterdir()) == []

    for sig_name, sig_num, use_default_int in (
        ("sigterm", signal.SIGTERM, False),
        ("sigint", signal.SIGINT, True),
    ):
        home_s = tmp_path / f"home_{sig_name}"
        shims_s = tmp_path / f"shims_{sig_name}"
        shims_s.mkdir()
        pid_f = tmp_path / f"{sig_name}_curl.pid"
        ready_f = tmp_path / f"{sig_name}_curl.ready"
        curl_s = shims_s / "curl"
        curl_s.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, sys, time\n"
            f"pathlib.Path({str(pid_f)!r}).write_text(str(os.getpid()))\n"
            "sys.stdout.buffer.write(b'partial-chunk'); sys.stdout.buffer.flush()\n"
            "sys.stderr.write('partial-stderr\\n'); sys.stderr.flush()\n"
            f"pathlib.Path({str(ready_f)!r}).write_text('ready')\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        curl_s.chmod(0o755)
        env_s = {
            **os.environ,
            "PATH": f"{shims_s}:{os.environ.get('PATH', '')}",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        if use_default_int:
            cmd = [
                sys.executable,
                "-c",
                "import runpy, signal, sys; "
                "signal.signal(signal.SIGINT, signal.default_int_handler); "
                "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
                str(RESOLVER),
                "stage",
                str(pin),
                str(home_s),
            ]
        else:
            cmd = [sys.executable, str(RESOLVER), "stage", str(pin), str(home_s)]
        proc = subprocess.Popen(cmd, env=env_s, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 15.0
            while not ready_f.is_file():
                assert time.monotonic() < deadline and proc.poll() is None
                time.sleep(0.05)
            # Wait briefly for parent to observe partial chunk and create all 3 staging files.
            while len(list((home_s / "highs").iterdir())) < 3:
                assert time.monotonic() < deadline and proc.poll() is None
                time.sleep(0.02)
            assert len(list((home_s / "highs").iterdir())) == 3
            curl_pid = int(pid_f.read_text().strip())
            proc.send_signal(sig_num)
            _, stderr_out = proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        if sig_num == signal.SIGTERM:
            assert proc.returncode == -signal.SIGTERM
        else:
            assert proc.returncode != 0 and "KeyboardInterrupt" in stderr_out
        with pytest.raises(ProcessLookupError):
            os.kill(curl_pid, 0)
        assert list((home_s / "highs").iterdir()) == []

    # 5. Inherited SIG_IGN for SIGTERM is preserved (stage completes normally despite SIGTERM).
    home_ign = tmp_path / "home_sigign"
    shims_ign = tmp_path / "shims_sigign"
    shims_ign.mkdir()
    ready_ign = tmp_path / "sigign.ready"
    go_ign = tmp_path / "sigign.go"
    curl_ign = shims_ign / "curl"
    curl_ign.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, time\n"
        f"pathlib.Path({str(ready_ign)!r}).write_text('ready')\n"
        f"while not pathlib.Path({str(go_ign)!r}).is_file(): time.sleep(0.02)\n"
        "hdr = sys.argv[sys.argv.index('-D') + 1]\n"
        "with open(hdr, 'wb') as f: f.write(b'HTTP/1.1 200 OK\\r\\n\\r\\n')\n"
        f"sys.stdout.buffer.write(pathlib.Path({str(good_tar)!r}).read_bytes())\n",
        encoding="utf-8",
    )
    curl_ign.chmod(0o755)
    ign_runner = (
        "import runpy, signal, sys; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    proc_ign = subprocess.Popen(
        [sys.executable, "-c", ign_runner, str(RESOLVER), "stage", str(pin), str(home_ign)],
        env={
            **os.environ,
            "PATH": f"{shims_ign}:{os.environ.get('PATH', '')}",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        },
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_ign.is_file():
            assert time.monotonic() < deadline and proc_ign.poll() is None
            time.sleep(0.02)
        proc_ign.send_signal(signal.SIGTERM)
        time.sleep(0.1)
        assert proc_ign.poll() is None
        go_ign.write_text("go", encoding="utf-8")
        _, err_ign = proc_ign.communicate(timeout=15)
    finally:
        if proc_ign.poll() is None:
            proc_ign.kill()
            proc_ign.wait(timeout=5)
    assert proc_ign.returncode == 0, err_ign
    assert (home_ign / "highs" / f"highs-{COMMIT}.tar.gz").read_bytes() == good_bytes
