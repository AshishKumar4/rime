"""`tools/ci/kept_ptxas.sh`, which answers for `ptxas` where it assembled the same before."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Refuses a module that says so and any file that is not there, and otherwise makes a CUBIN of its flags and modules.
PTXAS = r"""#!/bin/sh
echo run >> "$RUNS"
[ "$1" = --version ] && { echo "V13.4"; exit 0; }
made=
for arg; do
  [ "$made" = -o ] && { made=$arg; continue; }
  case $arg in
    -o) made=-o ;;
    *.ptx) text="$text$(cat "$arg")" || exit 4 ;;
    *) text="$text$arg " ;;
  esac
done
echo "a note" >&2
case $text in *refused*) exit 3 ;; esac
printf %s "$text" > "$made"
"""


def test_a_module_is_assembled_once_a_gpu_and_what_ptxas_refuses_each_time(tmp_path: Path) -> None:
    ptxas, runs, kept = tmp_path / "ptxas", tmp_path / "runs", tmp_path / "kept"
    ptxas.write_text(PTXAS)
    ptxas.chmod(0o755)
    kept.mkdir()
    works = iter(range(100))

    def assemble(module: str, gpu: str = "sm_90a", *, level: str = "-O3", more: tuple[str, ...] = ()) -> tuple[int, str | None, int]:
        """The exit status, the CUBIN and the number of times ptxas ran, in a directory of its own as `assemble_ptx` does."""
        work = tmp_path / f"work{next(works)}"
        work.mkdir()
        source, cubin = work / "kernel.ptx", work / "kernel.cubin"
        source.write_text(module)
        runs.write_text("")
        env = os.environ | {"KEPT_PTXAS": str(ptxas), "PTXAS_KEPT": str(kept), "RUNS": str(runs), "text": ""}
        ran = subprocess.run([str(ROOT / "tools/ci/kept_ptxas.sh"), *more, "--gpu-name", gpu, level, "-v", str(source), "-o", str(cubin)],
                             env=env, capture_output=True, text=True)
        assert ran.stderr.endswith("a note\n") == (ran.returncode != 4)
        return ran.returncode, cubin.read_text() if cubin.exists() else None, len(runs.read_text().splitlines())

    assert assemble(".entry a") == (0, "--gpu-name sm_90a -O3 -v .entry a", 1)
    assert assemble(".entry a") == (0, "--gpu-name sm_90a -O3 -v .entry a", 0)
    assert assemble(".entry a", "sm_100a") == (0, "--gpu-name sm_100a -O3 -v .entry a", 1)
    assert assemble(".entry b") == (0, "--gpu-name sm_90a -O3 -v .entry b", 1)
    for _ in range(2):
        assert assemble("refused") == (3, None, 1)
        assert assemble(".entry a", more=(str(tmp_path / "missing.ptx"),)) == (4, None, 1)
        assert assemble(".entry a", level="-O0") == (0, "--gpu-name sm_90a -O0 -v .entry a", 1)
    assert len(list(kept.iterdir())) == 3
