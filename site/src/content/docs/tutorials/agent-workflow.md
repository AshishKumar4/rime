---
title: Driving Rime from scripts and agents
description: Closed-loop CPU-first kernel development using content-addressed keys, typed errors, certify_kernel protocol audits, isolated ptxas/nvdisasm ELF inspection, and nvgpu-lean cycle and race checks.
---

Rime returns deterministic keys, typed Rust error enums, register and spill counts parsed from real ELF64 CUBINs, and happens-before protocol audit diagnostics with no GPU attached. Engineers and automated search scripts can close the entire compile-audit-profile loop on CPU before booking physical silicon.

<!-- ILLUSTRATION: Automated CPU-First Compiler-Verification Loop - Closed loop diagram from candidate schedule keyed by TargetArtifactKey -> certify_kernel (SSA opt + protocol/overlap audit) -> isolated ptxas/nvdisasm ELF register/spill check -> bounds::select_candidates finalist pruning -> nvgpu-lean --races/--unwritten and C++ tsim cycle diff -> physical silicon calibration and verification. -->

## 1. Deduplicate work with content-addressed keys

Every pipeline stage keeps three keys separate:

- `SemanticKey`: canonical graph identity.
- `TargetArtifactKey`: `SemanticKey` bound to exact `TargetSm`, hardware facts digest, schedule/layout digest, and `AssemblerFingerprint`.
- `LocalExecKey`: process-local execution handle.

Search loops over fusion choices or tile sizes can cache `.rimekb`, `RIMEMLP1`, and `RIMEDER1` artifacts under `TargetArtifactKey` and skip redundant compiles, `ptxas` runs, and protocol audits. If a change alters neither `compute_ptx_blake3` nor `ptxas` register counts, downstream cycle simulation can be skipped immediately.

## 2. Branch on structured errors instead of parsing logs

Illegal targets, resource overflows, and rejected solver choices return typed Rust error enums (`FactsError`, `CanonError`, `ChoiceRejected`, `ScheduleLowerError`, `EmitError`, `FfiError`) naming the violated constraint:

- **`EmitError::Plan(P)`:** the target or planner rejects a request (for example, requesting `wgmma` on `sm_80` or exceeding per-CTA shared memory). A script can step down tile size, drop stages, or route to a reference kernel.
- **`EmitError::Internal(String)`:** an emitted kernel failed static IR checks, `mbarrier.expect_tx` transaction matching, or `audit_protocol` inside `certify_kernel`. Callers treat this strictly as a compiler bug, never as an unsupported shape.

`rime-facts` exposes the `Work` and `Rates` breakdown behind every price, plus Monte Carlo finalist pruning (`bounds::select_candidates`), so scripts see immediately which hardware pipe bounds a candidate and spend simulation budget only on finalists whose uncertainty intervals overlap.

## 3. Assemble and inspect real CUBINs without a GPU

`rime-ptx` (or `rime.assemble_and_inspect` and `rime.inspect_cubin_bytes` in Python) runs `ptxas` and `nvdisasm` in isolated subprocesses with version fingerprinting and parses the ELF64 binary for:

- per-thread register count (`R` and uniform `UR` pressure),
- local-memory stack spills (`lmem` bytes, rejecting spilling configs before execution),
- static shared-memory bytes and constant-bank allocations,
- disassembled SASS instructions and control words.

To run the full abstract-interpreter happens-before protocol and pipeline overlap audit (`audit_protocol`) outside `cargo test`, set `RIME_AUDIT=1` (or `RIME_AUDIT_DUMP=/path/to/dir` to write audited PTX and timing logs). `certify_kernel` refuses any kernel that breaks `needed-waits`, `loads-in-flight`, `live-buffers`, `release-before-store`, or `coalesced-stores` rules, as well as missing proxy fences, unbalanced TMEM, or unsafe barrier reuse.

## 4. Validate numerics, races, and cycles on `nvgpu-lean`

Pass emitted PTX, CUBINs, `.rimekb` bundles, or a JAX program running on `JAX_PLATFORMS=rime_cuda` directly into [nvgpu-lean](https://nvgpu.dewml.dev) on CPU or a cheaper host GPU:

```sh
# Functional + shared/global/async race check + dual-fill unwritten check on an emulated B200
NVGPU_LEAN_GPU=b200 NVGPU_LEAN_RACES=1 python validate_kernel.py

# Fast cycle-level timing and per-SASS-instruction stall profiling via tsim on an emulated B300
NVGPU_LEAN_GPU=b300 NVGPU_LEAN_TIMED=1 \
  NVGPU_LEAN_TSIM=$NVGPU_LEAN_HOME/bin/tsim \
  TSIM_PROFILE=1 \
  python validate_kernel.py
```

Comparing parent vs candidate `tsim` cycle reports catches subtle pipeline stalls and memory-bank conflicts off-GPU. Once outputs match references, races and spills are zero, and emulated cycles improve, promote the exact `TargetArtifactKey` candidate to physical hardware (optionally calibrated to the live node via a 2-second `online_cal` probe; see [Physics-bounded cost model and calibration](/guides/cost-model-calibration/)).
