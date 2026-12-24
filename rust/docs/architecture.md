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
| `rime-pjrt` | Safe core + audited `abi` | Miri on `abi`; damaged programs of every form; the host's results against JAX on XLA's CPU backend | Runs StableHLO programs behind the PJRT C API, so that JAX can use Rime as a device: reads MLIR bytecode and generic text, checks every operation, joins what `rime-ptx` can compute in one loop, and has `rime-graph` order and place it |
| `rime-pjrt-host` | One exported function | As above | The plugin whose device is the host, which computes each operation by its definition: a reference, not a fast way to run anything |
| `rime-pjrt-cuda` | One exported function, and the promise that `rime-ptx`'s kernels do what their ABIs say; a workspace of its own | JAX programs on an emulated B200 against XLA's CPU backend; several devices on `rime-runtime`'s stand-ins | The plugin whose devices are CUDA's: a program is one CUDA graph of `rime-runtime`, given its arguments and results each time it runs |
| `rime-pjrt-client` | C, and bindings to it | Every struct of the API against a C compiler's layout | A PJRT client in C that checks a plugin the way its callers see it |
| `rime-runtime` | Audited CUDA boundary, a workspace of its own | Tests on a stand-in driver and NCCL built from `cuda.h` and `nccl.h`, and numbers checked on an emulated B200, H100 and A100; no proofs | Loads `rime-ptx` kernels on a CUDA device through NVIDIA's `cuda-core`, launches them with arguments checked against `FormalKernelAbi`, and runs whole steps, loops and NCCL collectives included, as one CUDA graph. Building it needs CUDA 13 headers |

## Code Generation (`rime-ptx::codegen`)

Every kernel for every target, `sm_80` through `sm_120a`, goes through the same five owners:

1. **Facts (`legalize`).** `NvidiaTargetFacts::for_sm` reads the `rime-facts` catalog; planners and legalizers take their limits from it. A target the catalog does not fully describe is an error, never a default.
2. **Plans.** The planners decide legality in integers, and Lean proves them. Their default tiles follow policies measured for Dew's kernels. `cost` prices a dense plan with `rime_facts::work`; no run of Rime's own kernels has calibrated that price yet, so it is reported beside the plan and does not choose the tile.
3. **Typed PTX (`inst`).** A kernel body is a list of typed statements with one printer and one strict parser. A statement outside that vocabulary, or an opcode that would not print back exactly, is a codegen defect.
4. **Launch rules (`abi`).** `FormalKernelAbi::eval_launch` alone maps buffer shapes to a grid, parameter bindings, tensor maps and aliases. The emitters, XLA, the FFI handlers and Python all call it. At a launch, `validate_runtime_buffers` checks the real addresses: that no buffers overlap which may not, and that each starts where the kernel can use it.
5. **Certification (`certify`).** `certify_kernel` is the only way to a `GeneratedKernel`. It runs the static audit (`ir`), prints the kernel, binds the printed bytes to the ABI, and runs the protocol audit (`protocol`) once for each distinct kernel in a process. A rejected request is `EmitError::Plan`, which a caller may answer with another kernel; a kernel that fails its audit is `EmitError::Internal`, which no caller may treat as unsupported.

### Protocol audit

The audit executes the kernel (`machine`) on whole clusters, over launches derived from its own ABI: extents below, at and past one tile, enough tiles for barrier parities to repeat, and both ordinary and hostile integer operands. Tensor data stays unknown, so synchronization that depends on it is rejected. Races are decided by happens-before instead of by the interleaving that happened to run, separately for the generic and asynchronous memory proxies and for tensor memory. It rejects, among others, wrong `mbarrier` arrival or byte counts, a barrier that can complete twice before a waiter polls it, a slot reused before its readers finish, a missing proxy or `tcgen05` fence, registers reused under an asynchronous instruction, and unbalanced tensor memory. It also fails when a synchronizing instruction never ran in any audited launch.

The audit also finds how each buffer has to be aligned. What a tensor map copies starts at a multiple of 16 bytes, or of 32 if it interleaves them. A kernel that moves 16 bytes at once needs them to start at a multiple of 16, unless it looks at the address first and moves less where they do not. So for buffers whose address the kernel looks at, the audit repeats the first and the last launch where a statement moves more than an element at once, with buffers that start at other places: each alone, then all together. The alignment it finds goes into the kernel's ABI.

Its limits: it covers the launches it runs, not all extents; it does not try every start of every buffer with every launch; stores whose addresses tensor data decides are not judged against each other; and a release counts for its whole warp. The executor is tested against seeded defects, not proved. The Lean proofs of `rime-schedule::protocol` are about the design of one ring, not about emitted kernels or chained rings.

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

The executor runs a warp at a time: a register is a row of 32 lanes, and who touched shared memory is kept by pages of 64 words. Clusters that take the same branches, touch the same shared memory and synchronize alike run as one, which is checked at every step; one that does anything else runs on its own, on a thread of its own where there is one. Neither which threads there are nor what they run changes a verdict or its text.

On a GitHub-hosted runner with four cores, the audits of the 443 kernels of the unit tests take 15 to 18 s together. The slowest is the backward Sinkhorn row kernel with 20 iterations over 8 streams, at 0.9 to 1 s, nearly all of it one cluster; the next take 0.2 to 0.65 s.

## Verification Layers

CI runs clippy, the workspace tests (which assemble every kernel family with the real `ptxas`), and the four checks below on every change:

1. **Unbounded deductive proofs in Lean 4 (`tools/aeneas_lean.sh`).** Charon and Aeneas extract the functions listed in `rust/lean/Generated/<Crate>/charon-args` from `rime-facts`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-ptx`, and `rime-xla`. `Rime.Audit` lists every guarantee and checks each with zero `sorry`, no axioms beyond Lean's `propext`, `Classical.choice`, and `Quot.sound`, exact external-model inventories, and strict zero-divisor agreement.
2. **Unbounded SMT proofs in Verus (`tools/verus.sh`).** Five harnesses (`rime_xla_c_api`, `rime_ffi_abi`, `rime_highs_abi`, `rime_fs_abi`, `rime_remat_live`) directly include production Rust modules with zero shadow models. `rust/verus/TRUST_SURFACE.json` pins every harness source file and the 78 functions that must be verified; they discharge 361 proof obligations over 12 audited `external_body` primitives and 0 `assume_specification` entries.
3. **UB detection (`tools/miri.sh`).** Miri checks pointer provenance, alignment, and padding initialization across `rime-xla`, `rime-ffi`, `rime-fs`, and the C API of `rime-pjrt`.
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

1. **Graph frontend (`rime-pjrt`).** Built: a PJRT plugin that reads StableHLO as JAX hands it over, checks it, and runs it on the host or, where Rime has kernels for all of it, on CUDA devices. A program for several devices is split among them as its shardings say (`rime-pjrt/src/partition`). See [PJRT plugin](#pjrt-plugin). Not built: `rime-canon` graphs from it.
2. **Verified optimization and memory planning.** Run `rime-algebra` e-graph saturation, `rime-facts` roofline pricing, and Lean-checked MILP extraction (`validate::choice`, `validate::optimal`), followed by a verified whole-graph buffer liveness and static memory planner that replaces XLA's `BufferAssignment`.
3. **Schedule and code generation.** Lower fused regions through Stage 3 `rime-schedule` (deadlock-free async/TMA/tcgen05 rings) and Stage 4 `rime-ptx` into verified PTX/CUBIN bundles (`.rimekb`) validated on `nvgpu-lean` before hardware runs.
4. **Standalone execution runtime (`rime-runtime`).** Built: load a verified `.rimekb` image or emitted PTX, launch it with the grid, parameters and tensor maps `FormalKernelAbi::eval_launch` derives, on streams it opens or borrows from another runtime, and run a step of launches, copies, loops and collectives as one CUDA graph that `rime-graph` ordered and packed. Ranks compare their collectives before NCCL is asked for any. It loads `libcuda.so.1` and `libnccl.so.2` when first used and links to neither, but building it needs CUDA 13 headers. Not built: collectives that overlap each other. It has not run on a physical GPU, or with the real NCCL.

### PJRT plugin

JAX finds a plugin by its path, and then compiles and runs on it as on any device:

```sh
cargo build --manifest-path rust/Cargo.toml -p rime-pjrt-host --release
PJRT_NAMES_AND_LIBRARY_PATHS=rime_host:<target>/release/librime_pjrt_host.so JAX_PLATFORMS=rime_host python train.py
```

A program is read from MLIR bytecode, with StableHLO as VHLO of any version from 0.9.0 to 1.27.3 or as itself, or from MLIR text in the generic form (`mlir-opt --mlir-print-op-generic`). The short forms of dialects are refused. Every operation is typed and its attributes and shapes checked before anything else, so what runs it can rely on them. What the plugin does not support is refused when a program is compiled, all of it by name. That includes programs for more than one replica, extents that are not fixed, and products that name the types to compute in.

`rime-graph` then finds which operations need their order and packs what only they see, and its checker accepts the plan before anything runs by it.

The plugin for CUDA devices is built in its own workspace, with `CUDA_TOOLKIT_PATH` naming a CUDA 13 toolkit:

```sh
cargo build --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release
PJRT_NAMES_AND_LIBRARY_PATHS=rime_cuda:<target>/release/librime_pjrt_cuda.so JAX_PLATFORMS=rime_cuda python run.py
```

The composites `rime-xla` plans, and products of two BF16 matrices, become its kernels. Everything else becomes loops (`rime_ptx::codegen::loops`), kernels made for the program:

- One kernel computes elementwise operations, broadcasts, transposes, reshapes, slices, concatenations, pads, reductions, dot products, gathers, scatters, and dynamic slices and their updates. An operation is computed in the loop that uses it, unless something would be computed twice. These kernels are audited as all others are.
- A scatter puts slices where a tensor says, and leaves out those that do not fit as a whole. Slices that go to one place are combined there by the target's atomic instructions: sums, `min` and `max`, and `and`, `or` and `xor` of integers. A product has none, and is put in place of an element only while that is what it was made of. Sums of floats take those too small to be normal for zero, as those instructions do.
- Other operations are made of these (`rime-pjrt/src/composed.rs`): random bits, by the generators XLA has and so with the same numbers; windows that are reduced; and convolutions, as gathers and a product.
- A sort is a kernel that sorts tiles in shared memory, some thousand elements each, and after it one for each time that two sorted runs become one (`rime_ptx::codegen::loops::Sort`). A million elements take about ten. Where only the first `k` are read, as by `lax.top_k`, runs keep no more than those. Many tensors that are sorted by one or two are fetched in the end, by where their elements were.
- Refused by name are what has no such kernel yet: complex numbers and linear algebra.
- `while`, `if` and `case` are loops and branches of the CUDA graph itself, so the host has no part in a run. A loop whose count is known repeats that often, any other for as long as its condition says. State is updated in place where nothing needs the old value.

The driver assembles the kernels. Programs of a device run in the order they are started, without the host waiting for them. The devices have to be alike, since a program is compiled for one kind.

A program for several devices says how some of its tensors are split over a mesh, by `jit` with `in_shardings` and `out_shardings`, by constraints inside, or by what devices do themselves in `shard_map`, over all axes of the mesh or some. Both plugins run it. `rime-pjrt/src/partition` finds the rest in three steps:

1. Every operation has a rule for which dimensions of its operands and results go together, and what it takes to divide it along each: nothing, a sum over devices, or rows that are looked up where they are.
2. What the program says is kept. For every axis, the places where the tensors that it does not speak of are split are chosen together, so that the time for memory, products and exchanges is least: a problem of choices with costs between pairs of them, one axis after the other until nothing gets better. One of the places is to leave a sum in shares, one on each device along the axis. Additions, products with what is whole, and what only moves elements take shares and give shares, so gradients that a loop sums are exchanged once, after it.
3. Each operation is written for a device's part. Where a tensor is needed in another split than it is in, `rime_algebra::sharding` finds the exchanges that send the least, and each is made once, as far out of loops as it can be.

`psum` and its like, `all_gather`, `psum_scatter`, `all_to_all` and `ppermute`, and the exchanges found so, go through NCCL, inside loops too. An exchange starts as soon as what it sends is there, while other kernels run. Several meshes in one program may have the devices in different orders, as long as the axes of each are axes of the first, or made of parts of them. Refused by name are others, meshes whose axes have no common parts, exchanges outside of `shard_map` that the program itself has, and unreduced axes. JAX writes neither of the last two. The host's plugin is as many devices as its option `num_devices` says, 1 if it says nothing.

Devices that meet in a `while`, `if` or `case` have to go the same way there, or some wait for ever. A loop or branch with an exchange in it is therefore compiled for CUDA devices only if its condition is shown to be the same on all devices that meet in it (`rime-pjrt/src/alike.rs`): it follows from arguments that all of them have, from an all-reduce or all-gather among them, or from integers worked out for each device's number. Anything else is refused by name, though the program may be right. `lax.pmax` of the condition over the axes of the exchange makes it the same. The host's plugin runs such a program as it is written, and reports an error if devices wait in vain.

- Kernels, loops included, use arguments where they are. Only what an exchange sends is copied first, since NCCL is told once where it is.
- What a program makes of its arguments long before it needs it, as weights gathered from other devices or cast to another type, could all start at once and be held until it is used. `rime-pjrt/src/ahead.rs` has tensors of one size share memory instead, one after the other, so that each is there just before it is needed, by the device's speeds. Weights that are used again much later, as on the way back through layers that are written out one by one, are held until then, unless the program does not fit the device's memory. Then they are gathered again.
- A result takes over its argument's memory where the program asks for that (`tf.aliasing_output`), or the caller lets go of the argument for any result of its size (`jax.buffer_donor`), and nothing else needs the argument. JAX asks only on platforms it knows by name: Dew's JAX (0.12.2.post42 on) knows `rime_cuda`; for another plugin, append its name to `jax._src.interpreters.mlir._platforms_with_donation`.
- Buffers never share memory with the host, so a frontend always copies.
- On the host, floats are computed in 64 bits and rounded once. Everything is where the plan puts it, in memory that held other values, and operations run last to first as far as their waits allow, so a wrong plan gives wrong results there too.

The API is version 0.120, from openxla/xla at `2c6e89b2`. A caller whose arguments, or the structs they point to, are shorter than that version's is refused, but for the options of a run, which may end early. One with longer ones is not refused.
