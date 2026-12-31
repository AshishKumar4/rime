"""`tools/ci/kept.py`, by which a job finds what every branch's runs of it made and passed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools/ci/kept.py"
GH = """#!/usr/bin/env python3
import sys
from pathlib import Path
asked = sys.argv[2]
at = Path(__file__).with_name("artifacts")
sys.stdout.buffer.write((at / asked.split("/")[-2]).read_bytes() if asked.endswith("/zip") else (at / "listed").read_bytes())
"""


def test_a_job_finds_what_any_branchs_runs_of_it_kept_and_hands_on_what_it_used(tmp_path: Path) -> None:
    kept = tmp_path / "artifacts"
    kept.mkdir()
    (tmp_path / "gh").write_text(GH)
    (tmp_path / "gh").chmod(0o755)
    listed: list[dict] = []

    def ran(*words: str) -> dict[str, str]:
        outputs = tmp_path / "outputs"
        outputs.write_text("")
        env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "GITHUB_REPOSITORY": "a/b", "GITHUB_OUTPUT": str(outputs)}
        subprocess.run([sys.executable, str(TOOL), *words], check=True, env=env)
        return dict(line.split("=", 1) for line in outputs.read_text().splitlines())

    def run(name: str, *made: str, fork: bool = False, stale: str | None = None) -> dict[str, str]:
        """A run's job, which makes the files `made` beside those it finds and leaves `stale` unused for a week."""
        directory = tmp_path / name
        (kept / "listed").write_text(json.dumps({"artifacts": listed}))
        found = ran("gather", "tests 1/8", str(directory), "cubins/a")
        held[name] = {path.relative_to(directory).as_posix(): path.read_text() for path in directory.rglob("cubins/*/*")}
        for each in made:
            (directory / each).parent.mkdir(parents=True, exist_ok=True)
            (directory / each).write_text(name)
        if stale is not None:
            os.utime(directory / stale, (0, 0))
        packed = ran("keep", str(directory), str(tmp_path / "kept.tar.gz"))
        with zipfile.ZipFile(kept / str(len(listed)), "w") as artifact:
            artifact.write(tmp_path / "kept.tar.gz", "kept.tar.gz")
        listed.append({"id": len(listed), "expired": False, "created_at": f"2026-12-31T00:00:{len(listed):02}Z",
                       "workflow_run": {"repository_id": 1, "head_repository_id": 2 if fork else 1}})
        return found | packed

    held: dict[str, dict[str, str]] = {}
    assert run("first", "cubins/a/1", "cubins/a/2") == {"name": "kept-tests-1-8", "gathered": "0", "added": "2"}
    # What another job is of is neither found nor handed on; a fork's is no one's.
    assert run("second", "cubins/a/3", "cubins/b/1")["added"] == "2"
    run("fork", "cubins/a/4", fork=True)
    assert run("third", stale="cubins/a/1")["added"] == "0"
    assert held["third"] == {"cubins/a/1": "first", "cubins/a/2": "first", "cubins/a/3": "second"}
    del listed[:3]
    run("last")
    assert held["last"].keys() == {"cubins/a/2", "cubins/a/3"}
