---
title: Architecture & crate boundaries
description: How Rime separates its safe compiler crates from the crates that touch the OS, the solver, XLA and CUDA.
---

Rime keeps compiler logic in crates that forbid `unsafe` Rust and need neither CUDA nor Python. Code that talks to the operating system, a C++ library, XLA or a CUDA device lives in small crates of its own, each checked for the boundary it crosses.

## Compiler crates

These crates carry `#![forbid(unsafe_code)]`:

- **`rime-facts`** is the one source of hardware facts: GPU and TPU targets, SKU catalogs with the origin of each number, and the roofline model that prices work. It matches targets exactly, so `sm_90` never becomes `sm_90a`.
- **`rime-canon`** turns a tensor graph into a canonical form in linear time and hashes it. It keeps three identities apart: what a graph computes (`SemanticKey`), what it compiles to on one target (`TargetArtifactKey`), and a handle inside one process (`LocalExecKey`).
- **`rime-algebra`** holds the typed e-graph, the rewrite rules with their certificates, and the checker that accepts or refuses every extraction.
- **`rime-schedule`** describes asynchronous copies, TMA and `tcgen05` products, and checks that a ring of buffers cannot deadlock.
- **`rime-graph`** orders the operations of a whole step, packs its workspace, and checks that the collectives of all ranks fit together.
- **`rime-ptx`** plans kernels, emits PTX, runs `ptxas` in a process of its own, and reads registers, spills and SASS back from the binary.

## Boundary crates

- **`rime-highs`** links the MIT-licensed HiGHS solver statically. Its answers are proposals that `rime-algebra` checks.
- **`rime-fs`** reads and writes files under a fixed root without following symlinks, and publishes each file atomically.
- **`rime-ffi`** packs kernels into `.rimekb` bundles and runs them through XLA's FFI.
- **`rime-xla`** is the C library that XLA:GPU calls to compile `rime.*` operations in process.
- **`rime-pjrt`**, with a host and a CUDA plugin, lets JAX compile and run whole programs on Rime.
- **`rime-runtime`** loads and launches kernels on a CUDA device, one at a time or a whole step in one CUDA graph. Building it needs CUDA 13 headers, so Cargo builds it only where it is named.
- **`rime-py`** exposes the compiler to Python as the `rime` package.

[Crates and targets](/reference/crates-and-targets/) lists each crate with its checks. The repository's [architecture notes](https://github.com/AshishKumar4/rime/blob/main/rust/docs/architecture.md) describe code generation, the kernel audits and the PJRT plugins in full.
