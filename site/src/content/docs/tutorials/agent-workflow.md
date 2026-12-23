---
title: Driving Rime from scripts and agents
description: How a script or a coding agent uses Rime's keys, typed errors, binary inspection and the nvgpu-lean simulator to write and check GPU kernels.
---

You can drive Rime from a script or a coding agent as well as by hand. Its results are values: stable keys, typed errors, and register counts read from the compiled binary. You need no GPU until the final check on hardware.

## Identify work by key

Every stage keeps three keys apart: `SemanticKey` for what a graph computes, `TargetArtifactKey` for its compiled form on one target with one assembler and one set of facts, and `LocalExecKey` for a handle in this process. A search over fusions or tile sizes can store each result under its key (`.rimekb`, `RIMEMLP1` and `RIMEDER1` files) and never compile the same thing twice.

## Read errors as values

When Rime refuses a request, it returns a typed error such as `FactsError`, `CanonError`, `ChoiceRejected`, `PtxError` or `FfiError`, with the limit that failed. Asking for `wgmma` on `sm_80`, for example, fails with that reason. `rime-facts` also returns the work and rates behind a price, so you can see which part of the hardware bounds a candidate.

## Inspect the compiled kernel

`rime-ptx`, or `rime.assemble_and_inspect` and `rime.inspect_cubin_bytes` in Python, assembles PTX with `ptxas` in a separate process. It reads back the registers, the spilled bytes, the shared memory and the SASS. This works with no GPU attached.

## Run it on a simulated GPU

Pass the PTX, the binary or the `.rimekb` bundle to [nvgpu-lean](https://nvgpu.dewml.dev), which runs NVIDIA kernels on a CPU or on an older GPU:

```sh
NVGPU_LEAN_GPU=b200 NVGPU_LEAN_RACES=1 python validate_kernel.py
```

`validate_kernel.py` is your own script. It runs the kernel, compares its results with a reference and reports any data race. When the numbers match, you can move the kernel to a real B200.
