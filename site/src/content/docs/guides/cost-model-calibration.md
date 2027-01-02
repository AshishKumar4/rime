---
title: Physics-bounded cost model and calibration
description: Why Rime combines exact hardware lower bounds, 34-limb ExactSum arithmetic, bounded learned residuals, nvgpu-lean SASS cycle tie-breaking, and 2-second online silicon calibration.
---

An exact MILP extractor is only as useful as the cost model feeding it. If a cost model predicts impossible runtimes or breaks ties arbitrarily, exact optimization simply finds the buggiest corner of the predictor. `rime-facts` solves this by anchoring every runtime prediction to exact hardware physics, constraining learned residuals strictly inside safe bounds, using `nvgpu-lean` as an off-GPU SASS cycle oracle for close finalists, and calibrating to live silicon in two seconds at startup.

## Why black-box ML fails and textbook rooflines fall short

Compiler cost models fail at both extremes:

- **Pure black-box ML extrapolates off a cliff.** Feed an unconstrained neural network or tree model raw shape dimensions or `ptxas` counts, and on an unseen sequence length, batch size, or newly launched GPU SKU it can predict negative runtimes or faster-than-speed-of-light throughput. When an e-graph or MILP optimizer searches over thousands of candidates, it actively hunts for those extrapolation errors and selects slow schedules that exploit the predictor's blind spots.
- **Naive textbook rooflines miss real bottlenecks.** Taking `max(FLOPs / peak, bytes / HBM_BW)` ignores wave quantization (149 CTAs on a 148-SM chip costs two full waves, not 1.007x), register pressure and occupancy drops, shared-memory bank contention, L2 slice throughput, TMA issue overhead, and per-launch kernel gaps.

## Physics-bounded residual pricing

Rime combines an exact physical lower bound with a bounded multiplicative residual in log space:

$$\hat{t}(x) = \max\Bigl(t_{\text{floor}}(x),\; t_{\text{roofline}}(x) \cdot \exp\bigl(r_{\text{bounded}}(x)\bigr)\Bigr)$$

Every piece of that equation lives in `#![forbid(unsafe_code)]` Rust in `rime-facts`:

### 1. Exact hardware floors (`rime-facts::bounds`, `rime-facts::work`)

Hardware rates are represented as `ExactRate` (`u128` GCD-reduced rational `units / cycles`), preserving exact integer equivalence with `nvgpu-lean`'s `NV.Bounds` resource tables (`Capacity::min_cycles`, `pipe_cycles`). For every candidate schedule, `Work` and `Chain` track concurrent and sequential work across tensor cores (FP16/BF16, TF32, FP8, NVFP4, B300 K96), L1/shared memory, L2 slices, DRAM channels, TMA ports, MUFU, and barrier waits. `kept_chains` discards strictly dominated work chains while retaining the exact Pareto frontier of hardware bottlenecks.

### 2. Why `ExactSum` eliminates objective drift

Adding floating-point costs in `f64` is non-associative: summing the same set of kernel costs in two different traversal orders yields slightly different totals (`a + (b + c) != (a + b) + c`), breaking lexicographic MILP tie-breaking and causing primal/dual verification mismatches.

`rime-facts::exact::ExactSum` accumulates every finite `f64` summand as an exact count of $2^{-1074}$ across 34 two's-complement `u64` limbs and rounds **once** to nearest-even on `finish()`. Lean 4 proves on the extracted Rust (`Rime.Facts.exact_sum_perm`, `exact_sum_le`) that any permutation of fewer than $2^{77}$ summands finishes bit-for-bit identically, and any sub-multiset of non-negative costs finishes no larger.

### 3. Dimensionless bounded residuals (`gbdt.rs`, `neural_ranker/mod.rs`)

Instead of raw shapes or raw `ptxas` covariates (which degraded held-out regret in cross-validation), `rime-facts::gbdt` extracts **23 dimensionless hardware/workload ratios** (`share_dram`, `share_l2`, `share_shared`, `share_tensor16`, `share_tensor_narrow`, `share_tf32`, `share_mufu`, `share_issue`, `log_intensity_over_balance`, `log_waves`, `tail`, `log_launches`, `occupancy_threads`, `regs_pressure`, `regs_per_thread`, `smem_pressure`, `narrow_tensor_share`, `exp_per_flop`, `reductions_per_byte`, `clock_ratio`, `log_rime_over_lean`, `rime_priced`, `log_seconds_scale`).

- **Layer 2 GBDT calibrator (`ResidualCalibrator`):** fits a deterministic SplitMix64 bootstrap ensemble of L2-regularized regression trees over centered log-residuals $\ln(t_{\text{obs}} / t_{\text{phys}}) - b_1$, optionally combining L2 accuracy with within-group pairwise LambdaMART ranking gradients. Out-of-bag spread is calibrated with split-conformal 80%/95% uncertainty intervals, and leaf predictions are clipped within `[min_target - 0.5, max_target + 0.5]` so unseen configurations cannot blow up. Serialized weights round-trip bit for bit via a Lean-proved codec (`Rime.Facts.Bytes.calibrator_bytes_round_trip`).
- **Physics-bounded graph ranker (`GraphScheduleRanker`):** scores multi-launch schedule graphs with a compact pure-Rust message-passing head wrapped in a hard hyperbolic tangent cap:
  $$\delta = B \cdot \tanh(\text{raw} / B)$$
  so out-of-distribution subgraphs never overflow, explode, or emit NaN/Inf.

<!-- ILLUSTRATION: Physics Floor vs Bounded Residual vs Black-Box ML - Interactive curve showing an unconstrained black-box ML predictor extrapolating illegally below the speed-of-light physics floor on unseen shapes, contrasted with Rime's max(physics_floor, roofline * exp(bound * tanh(r / bound))) staying strictly physical with conformal uncertainty intervals. -->

## Three roles of `nvgpu-lean` inside Rime's cost stack

[nvgpu-lean](https://nvgpu.dewml.dev) is a Lean 4 specification and cycle-accurate simulator for Ampere, Hopper, and Blackwell GPUs. Rime integrates it in three distinct ways:

1. **Verified pipe and memory facts (`rime-facts::nvgpu_lean`):** parses `nvgpu-lean`'s sourced `facts-*.json` (`NvgpuLeanFacts`, `PipeSpec`), keeping simulator calibration strictly separate from native launch legality so borrowed constants (`measuredOn != target_sku`) are flagged explicitly rather than silently widening portable limits.
2. **Off-GPU SASS cycle tie-breaking for close finalists (`online_cal::fuse_oracle_estimate`, `refine_finalists_with_oracle`):** each candidate schedule carries a lognormal runtime distribution `(log_mu, log_sigma)`. `bounds::select_candidates` runs deterministic Monte Carlo draws over those posteriors to prune clearly dominated candidates immediately. When two or more finalists have overlapping uncertainty bands (probability of being best above `min_prob_best`), Rime compiles those finalists to SASS and runs `nvgpu-lean`'s C++ timing engine (`tsim`) on CPU, with zero physical GPU needed. The simulated cycle count is placed on the exact same operating-point clock basis as untimed candidates and fused with the analytical prior via precision-weighted Bayesian updating in log space:
   $$\tau_{\text{post}} = \tau_{\text{prior}} + \tau_{\text{oracle}}, \qquad \mu_{\text{post}} = \frac{\tau_{\text{prior}}\mu_{\text{prior}} + \tau_{\text{oracle}}\mu_{\text{oracle}}}{\tau_{\text{post}}}$$
3. **Synthetic calibration data for new architectures:** `nvgpu-lean` generates cycle-accurate timing receipts across Blackwell (`sm_100a`/`sm_103a`) and Hopper (`sm_90a`) geometries off-GPU so new chips start calibrated before scarce physical hardware is even provisioned.

<!-- ILLUSTRATION: Bayesian Finalist Pruning with nvgpu-lean SASS Oracle - Distribution plot of candidate runtime posteriors (log_mu, log_sigma) showing clearly dominated schedules pruned immediately while two overlapping finalists are dispatched to nvgpu-lean tsim and resolved via precision-weighted Bayesian fusion. -->

## Two-second online silicon calibration (`rime-facts::online_cal`)

Datasheet peak clocks rarely match a real datacenter node under thermal load, power caps, or ECC settings, and newly released SKUs may not have offline tuning receipts yet.

At startup, a lightweight (~2 s) microbenchmark probe (`SiliconProbeReading`) measures the live GPU's actual operating point:

- sustained SM boost clock under load (`sm_clock_mhz`),
- HBM streaming bandwidth (`dram_bytes_per_s`),
- resident L2 bandwidth (`l2_bytes_per_s`),
- dense 16-bit tensor throughput (`tensor16_flops_per_s`),
- empty-kernel launch gap (`launch_gap_seconds`).

`NodeSiliconProfile` validates every ratio against pinned catalog specs within a physically plausible `[0.25x, 4.0x]` window (refusing corrupted or misidentified probes loudly rather than silently clamping). When adjusting any candidate estimate (`NodeSiliconProfile::adjust_estimate`), it cleanly separates **scaled work time** from **fixed per-launch gap overhead**:

$$t_{\text{adj}} = t_{\text{work}} \cdot m_{\text{node}} + N_{\text{launches}} \cdot g_{\text{measured}}$$

That separation matters directly for fusion: on a node with a slower host launch gap or throttled HBM, the calibration automatically raises the value of fusing small kernels without retraining a single tree weight.

<!-- ILLUSTRATION: 2-Second Online Silicon Probe Adapting to a Live GPU - Before/after node calibration graphic showing a 2-second startup probe measuring sustained SM clock, HBM, L2, tensor rate, and launch gap, shifting compute/memory work slopes independently from fixed launch-gap intercepts on a throttled or unseen SKU. -->

## Next

- See how priced DAGs lower through unified layouts and PTX optimization in [Architecture and compiler pipeline](/guides/architecture/).
- See how `rime-algebra` proves global extraction optimality over these exact costs in [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/).
