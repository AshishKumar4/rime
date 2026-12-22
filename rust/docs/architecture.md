# Rime Architecture and Stage 6 Boundary

Rime is a formally verified GPU compiler written in Rust. Its core compiler crates forbid `unsafe` code (`#![forbid(unsafe_code)]`) and carry machine-checked Lean 4 proofs extracted directly from the shipping Rust via Charon and Aeneas. Its unsafe FFI, runtime, and filesystem boundaries carry unbounded Verus SMT proofs, Miri checks, and explicit trust-surface audits.

## Crate Boundaries

The workspace (`rust/Cargo.toml`) separates pure compiler logic from narrow system boundaries:

| Crate | Safety layer | Verification | Role |
|---|---|---|---|
| `rime-facts` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Audit`), Kani | Explicit `TargetSm` identity, SKU catalogs with provenance, `nvgpu-lean` reconciliation, exact roofline `Work`/`Rates`/`Chain` pricing, GBDT calibration with canonical bytes and held-out reports |
| `rime-canon` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Audit`), Kani | Graph canonicalization in `O(V + E + B + Σ d log d)` (nodes, edges, payload bytes, and a sort of each unordered container's `d` children; linear without them), Merkle hashing, typed Region DAG IR, disjoint `SemanticKey`, `TargetArtifactKey`, and `LocalExecKey`; proved, unless two hashed streams collide: equal digests are of one structure, and equal recipe keys of recipes that state the same (named entries in any order, device limits as a set, other lists in order) |
| `rime-algebra` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Audit`), Verus (39 proofs), Kani | Typed relational e-graph, parallel saturation, single-source `RuleTable` replay certification, MILP formulation, Lean-proved `check_choice` and `check_optimal` validators, Verus-proved remat peak memory |
| `rime-schedule` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Schedule`) | Backend-agnostic schedule IR with its verifier, and the ring protocol as a proved transition system |
| `rime-graph` | `#![forbid(unsafe_code)]` | Every plan checked before use, by a check proved in Lean 4; every order of small random programs run against it; the rank check proved in Lean 4 to accept only ranks that never get stuck, and run against ranks that take their real turns | Orders a step's operations with the fewest waits they need, packs its workspace beside a bound no packing goes below, and decides whether the collectives of all ranks fit together |
| `rime-ptx` | `#![forbid(unsafe_code)]` | Lean 4 (planners and encoders), protocol audit by execution, `ptxas`/`nvdisasm` | Typed PTX IR and emission, one launch ABI, isolated `ptxas` assembly, ELF64 CUBIN/SASS inspection |
| `rime-xla` | Safe core + audited `c_api_abi` | Lean 4 (`Rime.Xla`), Verus (38 proofs), Miri | Static `librime_xla.a` library and C99/C++17 binary wire codec (`RXPL`/`RXPR`/`RXCK`/`RXKR`) for XLA:GPU integration |
| `rime-ffi` | Audited FFI boundary | Verus (106 proofs), Miri, Spock | XLA FFI v0.5 handlers, `.rimekb` kernel bundle codec, verified `ImageRegistry`, zero compile-time CUDA linkage |
| `rime-highs` | Audited FFI boundary | Verus (66 proofs), C++17 `static_assert` | Static MIT HiGHS C-API solver wrapper; every solver output is untrusted and validated by `rime-algebra` |
| `rime-fs` | Audited OS boundary | Verus (112 proofs), Miri, Spock | Root-anchored, handle-relative no-follow I/O, bounded reads, atomic rename publication, Windows DACL policy preservation |
| `rime-py` | PyO3 `abi3-py312` bridge | Integration tests | Exposes compiled `_rime` to Python with zero CUDA or `jaxlib` linkage |
| `rime-runtime` | Audited CUDA boundary, a workspace of its own | Tests on a stand-in driver and NCCL built from `cuda.h` and `nccl.h`, and numbers checked on an emulated B200; no proofs | Loads `rime-ptx` kernels on a CUDA device through NVIDIA's `cuda-core`, launches them with arguments checked against `FormalKernelAbi`, and runs whole steps, loops and NCCL collectives included, as one CUDA graph. Building it needs CUDA 13 headers |

## Code Generation (`rime-ptx::codegen`)

Every kernel for every target, `sm_80` through `sm_120a`, goes through the same five owners:

1. **Facts (`legalize`).** `NvidiaTargetFacts::for_sm` reads the `rime-facts` catalog; planners and legalizers take their limits from it. A target the catalog does not fully describe is an error, never a default.
2. **Plans.** The planners decide legality in integers, and Lean proves them. Their default tiles follow policies measured for Dew's kernels. `cost` prices a dense plan with `rime_facts::work`; no run of Rime's own kernels has calibrated that price yet, so it is reported beside the plan and does not choose the tile.
3. **Typed PTX (`inst`).** A kernel body is a list of typed statements with one printer and one strict parser. A statement outside that vocabulary, or an opcode that would not print back exactly, is a codegen defect.
4. **Launch rules (`abi`).** `FormalKernelAbi::eval_launch` alone maps buffer shapes to a grid, parameter bindings, tensor maps and aliases. The emitters, XLA, the FFI handlers and Python all call it.
5. **Certification (`certify`).** `certify_kernel` is the only way to a `GeneratedKernel`. It runs the static audit (`ir`), prints the kernel, binds the printed bytes to the ABI, and runs the protocol audit (`protocol`) once for each distinct kernel in a process. A rejected request is `EmitError::Plan`, which a caller may answer with another kernel; a kernel that fails its audit is `EmitError::Internal`, which no caller may treat as unsupported.

### Protocol audit

The audit executes the kernel (`machine`) on whole clusters, over launches derived from its own ABI: extents below, at and past one tile, enough tiles for barrier parities to repeat, and both ordinary and hostile integer operands. Tensor data stays unknown, so synchronization that depends on it is rejected. Races are decided by happens-before instead of by the interleaving that happened to run, separately for the generic and asynchronous memory proxies and for tensor memory. It rejects, among others, wrong `mbarrier` arrival or byte counts, a barrier that can complete twice before a waiter polls it, a slot reused before its readers finish, a missing proxy or `tcgen05` fence, registers reused under an asynchronous instruction, and unbalanced tensor memory. It also fails when a synchronizing instruction never ran in any audited launch.

Its limits: it covers the launches it runs, not all extents; stores whose addresses tensor data decides are not judged against each other; and a release counts for its whole warp. The executor is tested against seeded defects, not proved. The Lean proofs of `rime-schedule::protocol` are about the design of one ring, not about emitted kernels or chained rings. `rime-ptx::leaf`, the hand-written Stage 1 kernel, uses only `bar.sync`, has no `FormalKernelAbi`, and is not audited this way.

### Overlap rules

A kernel that waits for every copy right after issuing it is correct and slow, so the same execution also judges overlap (`pipeline`). The verdict follows from what each issuer had observed when it issued an operation, not from the interleaving that ran, and needs nothing declared by the emitter:

| Rule | A kernel breaks it when |
| --- | --- |
| `needed-waits` | a load or a tensor product waited for something other than what frees the memory it writes, makes what it reads or gives its address |
| `loads-in-flight` | a loop issues its loads one at a time, although shared memory has room for a second stage |
| `live-buffers` | a stage, or half of the tensor memory, never holds values at the same time as the rest |
| `release-before-store` | a warp stores results between its last load of a tile from tensor memory and the release of that memory |
| `coalesced-stores` | a lane fills 16 aligned bytes with scalar stores in a row, or with scalar reductions where the target has vector ones |

`certify_kernel` refuses a kernel that breaks one, against the memory of the device it was planned for. Emitters written before the rules are listed in `ratchet::KNOWN_DEFECTS` by emitter, ISA family and rule. The list can only shrink: an unlisted defect fails emission, and a listed one that no kernel of the `ptxas` suite shows any more fails that suite. `prefetch` holds the loops that satisfy the rules: `emit_split_ring` for `tcgen05`, where one thread loads and another multiplies; `emit_shared_ring`, where all threads do both; and `emit_overlapped_ring`, where a step has two dependent products and the first of the next step runs beside the second of this one. A window shorter than the ring bounds the loop, and the kernel then has no stage and no refill that the loop could not reach.

On one thread of a GitHub-hosted runner, an audit of the unit tests' kernels takes about 0.1 s at the median and at most 1.3 s for nine in ten. Attention takes up to 4 s, and the slowest, the recurrence backward step at 128 by 128, 5 to 7 s.

## Verification Layers

CI runs clippy, the workspace tests (which assemble every kernel family with the real `ptxas`), and the four checks below on every change:

1. **Unbounded deductive proofs in Lean 4 (`tools/aeneas_lean.sh`).** Charon and Aeneas extract the functions listed in `rust/lean/Generated/<Crate>/charon-args` from `rime-facts`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-ptx`, and `rime-xla`. `Rime.Audit` lists every guarantee and checks each with zero `sorry`, no axioms beyond Lean's `propext`, `Classical.choice`, and `Quot.sound`, exact external-model inventories, and strict zero-divisor agreement.
2. **Unbounded SMT proofs in Verus (`tools/verus.sh`).** Five harnesses (`rime_xla_c_api`, `rime_ffi_abi`, `rime_highs_abi`, `rime_fs_abi`, `rime_remat_live`) directly include production Rust modules with zero shadow models. `rust/verus/TRUST_SURFACE.json` pins every harness source file and the 78 functions that must be verified; they discharge 361 proof obligations over 12 audited `external_body` primitives and 0 `assume_specification` entries.
3. **UB detection (`tools/miri.sh`).** Miri checks pointer provenance, alignment, and padding initialization across `rime-xla`, `rime-ffi`, and `rime-fs`.
4. **Bounded model checking (`tools/kani.sh`).** Kani harnesses check bounded framing and arithmetic invariants in the compiler crates and `rime-ffi`, every input within their bounds tried.

One more is run by hand, and no workflow enforces it: Spock state-machine models with syscall trace replay for multi-process atomic publish, cache locking, and crash-mid-write recovery (`rust/spock/`).

## Standalone Packaging Artifacts

Rime ships two independent, reproducible artifacts from `rust/packaging/`:

1. **Python wheel (`rime-<version>-cp312-abi3-<platform>.whl`).** Built by `python3 rust/packaging/release.py wheel`. Packages package-private `rime/_rime.abi3.so` (zero top-level filename collision with `dewml`), `rime/_rime.pyi`, the standalone `rime` package wrapper (zero Dew imports), Apache-2.0 and HiGHS MIT license notices with Metadata 2.4 `License-File` entries, verified binary ABI/GLIBC/architecture checks, PEP 427 `RECORD` SHA-256 hashes, and PEP 658 `.metadata` sidecars for `pypi.dewml.dev`.
2. **Bzlmod static archive (`rime_xla-<version>-<triple>.tar.gz`).** Built by `python3 rust/packaging/release.py xla-archive` using templates in `rust/crates/rime-xla/bzlmod/`. Packages `MODULE.bazel`, `BUILD.bazel`, `lib/librime_xla.a`, `include/rime_xla.h`, `include/rime_xla_wire.hpp`, and Apache-2.0 `LICENSE`, verifying target architecture and exported C ABI symbols before atomic publication of the archive, SHA-256, and Bazel SRI integrity sidecars.

## Stage 5: In-Process XLA:GPU Integration

In Stage 5, `librime_xla.a` links directly into XLA:GPU through two narrow seams:

1. **HLO composite lowering (`RimeCompositeRewriter`).** Frontends emit `stablehlo.composite` ops named `"rime.<family>"` whose decomposition is the portable reference lowering. Single-device and explicitly local multi-GPU SPMD composites survive pre-SPMD inlining. After SPMD partitioning, `RimeCompositeRewriter` sends each composite (and legal surrounding epilogues) to `rime_xla_plan_region`. Accepted regions become layout-constrained `"__rime$kernel"` custom calls with explicit `output_to_operand_aliasing`. Declined regions stay intact for the immediately following `CallInliner`.
2. **Native thunk folding (`EmitRimeNativeCustomCall`).** After `LayoutAssignment` and `BufferAssignment`, the `"__rime$kernel"` handler verifies exact slice equality for aliases, rejects partial overlaps, calls `rime_xla_compile_kernel`, and emits a native `xla::gpu::CustomKernelThunk`. Identical kernel payloads deduplicate automatically in `GpuExecutableProto::thunk_payloads`.

## Stage 6: Standalone Verified GPU Compiler and Runtime

Stage 6 extends the same verified core into a standalone GPU compiler and runtime for engineers and AI agents without requiring XLA:

1. **Graph frontend (`rime-ir` / StableHLO ingestion).** Parse StableHLO or direct Rust/Python `RegionBuilder` graphs into canonical `rime-canon` DAGs with explicit shape, dtype, layout, and sharding contracts.
2. **Verified optimization and memory planning.** Run `rime-algebra` e-graph saturation, `rime-facts` roofline pricing, and Lean-checked MILP extraction (`validate::choice`, `validate::optimal`), followed by a verified whole-graph buffer liveness and static memory planner that replaces XLA's `BufferAssignment`.
3. **Schedule and code generation.** Lower fused regions through Stage 3 `rime-schedule` (deadlock-free async/TMA/tcgen05 rings) and Stage 4 `rime-ptx` into verified PTX/CUBIN bundles (`.rimekb`) validated on `nvgpu-lean` before hardware runs.
4. **Standalone execution runtime (`rime-runtime`).** Built: load a verified `.rimekb` image or emitted PTX, launch it with the grid, parameters and tensor maps `FormalKernelAbi::eval_launch` derives, on streams it opens or borrows from another runtime, and run a step of launches, copies, loops and collectives as one CUDA graph that `rime-graph` ordered and packed. Ranks compare their collectives before NCCL is asked for any. It loads `libcuda.so.1` and `libnccl.so.2` when first used and links to neither, but building it needs CUDA 13 headers. Not built: a step made from a compiled graph rather than written by hand, sends between two ranks, and collectives that overlap each other. It has not run on a physical GPU, or with the real NCCL.
