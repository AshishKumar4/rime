---
title: Roadmap toward replacing XLA
description: How Rime grows from a verified kernel and fusion compiler inside XLA:GPU into a standalone verified GPU compiler and runtime replacing XLA.
---

Rime is built in six concrete stages. Each stage retires a layer of Python or heuristic C++ compiler machinery and replaces it with safe, verified Rust.

## Stage 1: Canonical Region IR & audited facts (Shipped)

- `rime-canon`: linear-time `O(V + E + B)` graph canonicalization, BLAKE3 Merkle digests, typed Region DAG IR, and disjoint `SemanticKey` / `TargetArtifactKey` / `LocalExecKey`.
- `rime-facts`: explicit GPU (`sm_75` through `sm_121a`) and TPU (`v2` through `7x`) catalog with `nvgpu-lean` reconciliation and Lean-proved `Work`/`Rates`/`Chain` pricing.

## Stage 2: Native e-graph & verified MILP extraction (Shipped)

- `rime-algebra` + `rime-highs`: parallel relational e-graph saturation in safe Rust, in-process MIT HiGHS MILP solver, algebraic proof tracks, SMT-LIB2 rule certificates, and Lean-proved `validate::choice::check_choice`.
- Retired upstream `egglog`, `egglog-bridge`, and Python s-expression builders.

## Stage 3: Verified async schedule IR (Merging next)

- `rime-schedule`: explicit schedule representation for multi-stage TMA, `wgmma`, and Blackwell `tcgen05` warp-specialized rings, barrier phases, register/SMEM/TMEM budgets, and Lean 4 deadlock-freedom and protocol proofs audited by `Rime.Audit`.

## Stage 4: Native multi-SM PTX & CUBIN codegen (Merging next)

- `rime-ptx/src/codegen`: direct pure-Rust PTX generation across all four core ML kernel families (GEMM, FlashAttention, Recurrence/DeltaRule, and fused Reductions/Norms) targeting `sm_80` through `sm_120a` with zero spills and Check-1 numerical verification on emulated Hopper and Blackwell via `nvgpu-lean`.

## Stage 5: In-process XLA:GPU integration (In progress)

- `rime-xla` (`librime_xla.a`): static C ABI library linked directly inside XLA:GPU after SPMD partitioning and collective scheduling.
- Reads `stablehlo.composite` regions alongside surrounding HLO, negotiates layouts across boundaries, runs Stages 1 through 4 in process, and emits native `CustomKernelThunk` entries directly into XLA's `ThunkSequence`, retiring Python JAXpr fusion and Pallas-GPU glue.

## Stage 6: Standalone verified GPU compiler replacing XLA (In progress)

On `main`:

- `rime-pjrt-cuda`: a PJRT plugin on which JAX compiles and runs whole programs. Rime's own kernels, loops generated and audited for the rest, control flow and collectives become one CUDA graph, whose order and memory `rime-graph` plans and checks. A program that only says how some of its tensors are sharded is split among the devices so that it takes the least time by a model of their speeds. It has run on an emulated B200 only, and its collectives only on a stand-in for NCCL.

Planned:

- Other frontends than JAX.
- Verified global layout negotiation, collective communication scheduling (NCCL/NVSHMEM overlap), static buffer/rematerialization memory planning, and a minimal native CUDA/PTX host runtime with zero XLA dependency.
- Standalone CLI (`rime compile`, `rime explain`, `rime verify`) with deterministic JSON output for both human engineers and AI agents.
