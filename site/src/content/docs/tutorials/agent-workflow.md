---
title: Using Rime from AI agents
description: How coding and kernel-optimization agents use Rime standalone with deterministic keys, typed refusals, verifiable certificates, and closed-loop nvgpu-lean validation.
---

Most GPU compilers assume a human is staring at unstructured text dumps and tuning fragile heuristics by hand. Rime is designed from the ground up to work cleanly as a standalone tool for AI coding and kernel-optimization agents as well.

## Why agents struggle with conventional ML compilers

- **Opaque fallbacks:** a kernel silently drops from a fused template to unfused XLA/Inductor ops without stating which hardware limit failed.
- **Unstructured errors:** agents have to parse unstable compiler warnings or runtime exception strings to guess why a tile spilled registers.
- **No physical target GPU:** an agent optimizing Blackwell (`sm_100a`/`sm_103a`) or Hopper (`sm_90a`) kernels often runs on a CPU container or a cheaper GPU.

## The Rime standalone agent loop

Rime gives an agent four deterministic primitives that eliminate guesswork:

### 1. Strict, content-addressed identity keys

Every stage separates `SemanticKey` (graph math), `TargetArtifactKey` (math + exact `TargetSm` + facts + schedule + assembler fingerprint), and `LocalExecKey` (process handle). An agent can explore dozens of candidate fusions or tile configurations, cache every verified artifact (`.rimekb`, `RIMEMLP1`, `RIMEDER1`), and compare exact hashes without directory collisions.

### 2. Typed refusals and exact roofline attribution

Instead of silent fallbacks, Rime returns structured error enums (`FactsError`, `CanonError`, `ChoiceRejected`, `PtxError`, `FfiError`) and exact `Work` / `Rates` chains from `rime-facts`. When a candidate exceeds register capacity, shared memory, or target ISA legality (for example trying `wgmma` on `sm_80` or `sm_90` without `sm_90a`), the agent gets the exact rejected constraint immediately.

### 3. Machine-checked PTX assembly and ELF64 CUBIN inspection

Using `rime-ptx` (or `_rime.assemble_and_inspect` and `_rime.inspect_cubin_bytes` in Python), an agent compiles emitted PTX with an isolated `ptxas` subprocess and reads back exact register counts, spill bytes (`frame`), shared memory bytes, and disassembled SASS without needing a GPU attached.

### 4. Closed-loop bit-exact execution on `nvgpu-lean`

Once a candidate compiles with zero spills and passes `Rime.Audit`, the agent hands the emitted PTX/CUBIN or `.rimekb` bundle to [nvgpu-lean](https://nvgpu.dewml.dev):

```sh
# Validate a Blackwell PTX/CUBIN kernel on an emulated B200 (CPU or lifted onto an L4/A100)
NVGPU_LEAN_GPU=b200 NVGPU_LEAN_RACES=1 python validate_kernel.py
```

Together, Rime and `nvgpu-lean` let an agent synthesize, prove, assemble, race-check, and numerically validate Hopper and Blackwell kernels end to end without ever needing a physical B200 or B300 in the inner loop.
