---
title: Driving Rime from scripts and agents
description: Drive Rime programmatically via content-addressed keys, typed errors, isolated ptxas/nvdisasm inspection, certify_kernel protocol audits, and nvgpu-lean timing oracles.
---

Rime returns deterministic keys, typed Rust error enums, register/spill counts read from real ELF64 CUBINs, and protocol audit diagnostics with no GPU attached. Both engineers and automated search scripts can iterate on CPU before booking physical silicon.

## 1. Deduplicate work with content-addressed keys

Every pipeline stage keeps three keys separate:

- `SemanticKey`: canonical graph identity.
- `TargetArtifactKey`: `SemanticKey` bound to exact `TargetSm`, hardware facts digest, schedule/layout digest, and `AssemblerFingerprint`.
- `LocalExecKey`: process-local execution handle.

Search loops over fusion choices or tile sizes can cache `.rimekb`, `RIMEMLP1`, and `RIMEDER1` artifacts under `TargetArtifactKey` and skip redundant compiles and audits.

## 2. Handle structured errors instead of silent fallbacks

Illegal targets, resource overflows, and rejected solver choices return typed errors (`FactsError`, `CanonError`, `ChoiceRejected`, `ScheduleLowerError`, `EmitError`, `FfiError`) naming the violated constraint:

- `EmitError::Plan(P)` means the target or planner rejects a request (for example, requesting `wgmma` on `sm_80` or exceeding per-CTA shared memory); a caller may choose a different tile or fall back to a reference kernel.
- `EmitError::Internal(String)` means an emitted kernel failed static IR checks, transaction checks, or the protocol/overlap audit inside `certify_kernel`; callers treat this as a compiler defect, never as an unsupported shape.

`rime-facts` exposes the `Work` and `Rates` breakdown behind every price, plus Monte Carlo finalist pruning (`bounds::select_candidates`), so scripts can inspect which hardware pipe bounds a candidate and spend simulation budget only on overlapping finalists.

## 3. Assemble and inspect real CUBINs without a GPU

`rime-ptx` (or `rime.assemble_and_inspect` and `rime.inspect_cubin_bytes` in Python) runs `ptxas` and `nvdisasm` in isolated subprocesses and parses the ELF64 binary for register count, stack/local spills, shared-memory bytes, constant-bank usage, and disassembled SASS.

To run the full abstract-interpreter happens-before protocol and pipeline overlap audit (`audit_protocol`) outside `cargo test`, set `RIME_AUDIT=1` (or `RIME_AUDIT_DUMP=/path/to/dir` to dump audited PTX and timing logs). `certify_kernel` rejects any kernel that breaks `needed-waits`, `loads-in-flight`, `live-buffers`, `release-before-store`, or `coalesced-stores` rules, as well as missing proxy fences, unbalanced TMEM, or unsafe barrier reuse.

## 4. Validate numerics, races, and cycles on `nvgpu-lean`

Pass emitted PTX, CUBINs, `.rimekb` bundles, or a JAX program running on `JAX_PLATFORMS=rime_cuda` directly into [nvgpu-lean](https://nvgpu.dewml.dev) on CPU or a cheaper host GPU:

```sh
# Functional + shared/global/async race check on an emulated B200
NVGPU_LEAN_GPU=b200 NVGPU_LEAN_RACES=1 python validate_kernel.py

# Fast cycle-level timing via tsim on an emulated B300
NVGPU_LEAN_GPU=b300 NVGPU_LEAN_TIMED=1 NVGPU_LEAN_TSIM=$NVGPU_LEAN_HOME/bin/tsim \
  python validate_kernel.py
```

Once outputs match references, races are clear, and emulated cycle counts improve over the baseline, move the exact `TargetArtifactKey` candidate to physical hardware (optionally calibrated to the node via a 2-second `online_cal` probe; see [Physics-bounded cost model and calibration](/guides/cost-model-calibration/)).
