"""`tools/ci/kept_ptxas.sh`, which answers for `ptxas` where it assembled the same before."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Refuses a module that says so, and otherwise makes a CUBIN of its flags and the module.
PTXAS = r"""#!/bin/sh
echo run >> "$RUNS"
[ "$1" = --version ] && { echo "V13.4"; exit 0; }
echo "note of $2" >&2
grep -q refused "$4" && exit 3
{ echo "$1 $2 $3"; cat "$4"; } > "$6"
"""


def test_a_module_is_assembled_once_for_its_flags_and_a_refused_one_each_time(tmp_path: Path) -> None:
    ptxas, runs, kept = tmp_path / "ptxas", tmp_path / "runs", tmp_path / "kept"
    ptxas.write_text(PTXAS)
    ptxas.chmod(0o755)
    kept.mkdir()

    def run(*args: str) -> tuple[subprocess.CompletedProcess[str], int]:
        runs.write_text("")
        env = os.environ | {"KEPT_PTXAS": str(ptxas), "PTXAS_KEPT": str(kept), "RUNS": str(runs)}
        ran = subprocess.run([str(ROOT / "tools/ci/kept_ptxas.sh"), *args], env=env, capture_output=True, text=True)
        return ran, len(runs.read_text().splitlines())

    def assemble(work: str, module: str, gpu: str) -> tuple[int, str, str | None, int]:
        (tmp_path / work).mkdir()
        source, cubin = tmp_path / work / "kernel.ptx", tmp_path / work / "kernel.cubin"
        source.write_text(module)
        ran, times = run("--gpu-name", gpu, "-v", str(source), "-o", str(cubin))
        return ran.returncode, ran.stderr, cubin.read_text() if cubin.exists() else None, times

    made = (0, "note of sm_90a\n", "--gpu-name sm_90a -v\n.entry a")
    assert assemble("first", ".entry a", "sm_90a") == (*made, 1)
    assert assemble("again", ".entry a", "sm_90a") == (*made, 0)
    assert assemble("gpu", ".entry a", "sm_100a") == (0, "note of sm_100a\n", "--gpu-name sm_100a -v\n.entry a", 1)
    assert assemble("module", ".entry b", "sm_90a") == (0, "note of sm_90a\n", "--gpu-name sm_90a -v\n.entry b", 1)
    for work in ("refused", "refused again"):
        assert assemble(work, "refused", "sm_90a") == (3, "note of sm_90a\n", None, 1)
    assert len(list(kept.iterdir())) == 3
    version, times = run("--version")
    assert (version.stdout, times) == ("V13.4\n", 1)
