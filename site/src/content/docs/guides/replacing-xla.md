---
title: Roadmap toward replacing XLA
description: The six stages in which Rime grows from a kernel compiler inside XLA:GPU into a GPU compiler and runtime of its own.
---

Rime grows in six stages. Each one takes over work that Python or XLA did before.

| Stage | What it does | Crates | Status |
|---|---|---|---|
| 1 | Canonical graphs, content-addressed keys, and a catalog of GPU and TPU facts | `rime-canon`, `rime-facts` | On `main` |
| 2 | Rewrites a graph in a typed e-graph and picks the cheapest form, with every choice checked | `rime-algebra`, `rime-highs` | On `main` |
| 3 | Schedules asynchronous copies and matrix instructions, and checks them | `rime-schedule` | On `main` |
| 4 | Emits PTX for `sm_80` through `sm_120a`: matrix products, attention, recurrences, convolutions and row operations | `rime-ptx` | On `main` |
| 5 | Runs inside XLA:GPU, which compiles `rime.*` operations with Rime | `rime-xla`, `rime-ffi` | On `main` |
| 6 | Compiles and runs whole programs without XLA | `rime-graph`, `rime-pjrt*`, `rime-runtime` | In progress |

## Stage 5: inside XLA:GPU

A frontend writes an operation as a `stablehlo.composite` named `rime.<family>`, with the same computation in plain StableHLO as its body. After XLA splits the program over devices, its GPU compiler offers each composite to Rime. If Rime takes it, the composite becomes a native kernel launch in XLA's executable. If not, XLA compiles the body, so the program still runs. [Dew](https://dewml.dev) uses this path for its own kernels.

## Stage 6: without XLA

On `main` today, `rime-pjrt-cuda` is a PJRT plugin on which JAX compiles and runs whole programs. Rime's kernels, generated loops for everything else, control flow and collectives become one CUDA graph, whose order and memory `rime-graph` plans and checks. A program that says how some of its tensors are sharded is split over the devices in the way its cost model finds fastest. So far it has run on an emulated B200, with a stand-in for NCCL.

Planned next are frontends other than JAX, collectives that overlap each other, and a command line (`rime compile`, `rime explain`, `rime verify`) with JSON output.
