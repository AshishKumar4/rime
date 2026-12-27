import Rime.Facts.Walk
import Rime.Facts.Wave
import Rime.Float.Order

/-!
# Rates, divisors, and the rates a target's facts derive (`rime_facts::work`)

Every division pricing takes is by a literal, a `Rate` (positive, `+∞` where unlimited) or a
`Divisor` (anything but `±0`). Their fields are private to `ratio`: a Rust value of either is made
only by their constructors, each of which is proved here to make a valid one (`RateOk`,
`DivisorOk`), and `Rates` holds rates only. The extraction erases the privacy, so theorems over the
prices that take rates assume the invariant of their rates (`RatesOk`, `PricedOk`), which those
constructors establish: `PricedTarget::new` returns a target whose every rate is valid, or an error.

The definitions that divide take the division as an interpretation (`Division`); their theorems
hold for every lawful one, `Division.strict` among them, under which a zero divisor fails.
-/

-- The theorems quantify over the division interpretation: it is a hypothesis, not a missing
-- global instance.
set_option linter.concreteInstances false

open Aeneas Aeneas.Std Result rime_facts IEEEFloat

namespace Rime.Facts

theorem zero64_isZero : (F64.ofBits 0#64).isZero = true := by decide

theorem top64 : 0 < binary64.top := by decide

/-- A rate (`Rate`): positive, `+∞` where unlimited, as `Rate::new` checks. -/
def RateOk (r : work.ratio.Rate) : Prop := F64.ofBits 0#64 < r

/-- A divisor (`Divisor`): not `±0`. -/
def DivisorOk (d : work.ratio.Divisor) : Prop := d.isZero = false

/-- A rate where one is stated. -/
def OptRateOk (o : Option work.ratio.Rate) : Prop := ∀ r, o = some r → RateOk r

theorem RateOk.divisor {r : work.ratio.Rate} (h : RateOk r) : DivisorOk r :=
  isZero_of_zero_lt top64 zero64_isZero h

@[simp] theorem optRateOk_none : OptRateOk none := by simp [OptRateOk]

@[simp] theorem optRateOk_some (r : work.ratio.Rate) : OptRateOk (some r) ↔ RateOk r := by
  simp [OptRateOk]

theorem optRateOk_or {a b : Option work.ratio.Rate} (ha : OptRateOk a) (hb : OptRateOk b) :
    OptRateOk (a.or b) := by
  cases a <;> simp_all [Option.or]

theorem rateOk_unwrap_or {a : Option work.ratio.Rate} {b : work.ratio.Rate} (ha : OptRateOk a)
    (hb : RateOk b) : RateOk (core.option.Option.unwrap_or a b) := by
  cases a <;> simp_all [core.option.Option.unwrap_or]

/-- Every rate of a `Rates`. -/
def RatesOk (r : work.Rates) : Prop :=
  OptRateOk r.tensor ∧ OptRateOk r.tf32 ∧ OptRateOk r.eight ∧ OptRateOk r.nvfp4 ∧
  OptRateOk r.nvfp4_k96 ∧ OptRateOk r.cuda ∧ OptRateOk r.special ∧ OptRateOk r.shared ∧
  OptRateOk r.kept ∧ OptRateOk r.integer ∧ OptRateOk r.multiply_adds ∧ OptRateOk r.device ∧
  OptRateOk r.l2 ∧ OptRateOk r.reductions ∧ RateOk r.partial_reductions ∧
  RateOk r.whole_reductions ∧ OptRateOk r.pair_reductions ∧ OptRateOk r.bulk_reductions ∧
  OptRateOk r.issue ∧ OptRateOk r.fused

/-- Every rate of a prepared target: on a multiprocessor, the device and a core. -/
def PricedOk (p : work.PricedTarget) : Prop :=
  RatesOk p.multiprocessor ∧ RatesOk p.device ∧ RatesOk p.core

theorem RatesOk.issue {r : work.Rates} (h : RatesOk r) : OptRateOk r.issue := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, h, -⟩ := h
  exact h

theorem RatesOk.device {r : work.Rates} (h : RatesOk r) : OptRateOk r.device := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, h, -⟩ := h
  exact h

macro_rules | `(tactic| close_fact) => `(tactic| (guard_fact; simp_all [RatesOk, PricedOk]; done))

/-! ## The target facts each accessor reads -/

@[step]
theorem target_is_tpu_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.is_tpu t ⦃ r => r = catalog.TargetSpec.is_tpu.read t ⦄ := by
  simp [catalog.TargetSpec.is_tpu, WP.spec_ok]

@[step]
theorem target_architecture_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.architecture t ⦃ r => r = catalog.TargetSpec.architecture.read t ⦄ := by
  simp [catalog.TargetSpec.architecture, WP.spec_ok]

@[step]
theorem target_bf16_peak_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.bf16_peak t ⦃ r => r = catalog.TargetSpec.bf16_peak.read t ⦄ := by
  simp [catalog.TargetSpec.bf16_peak, WP.spec_ok]

@[step]
theorem target_fp8_peak_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fp8_peak t ⦃ r => r = catalog.TargetSpec.fp8_peak.read t ⦄ := by
  simp [catalog.TargetSpec.fp8_peak, WP.spec_ok]

@[step]
theorem target_fused_scale_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fused_scale t ⦃ r => r = catalog.TargetSpec.fused_scale.read t ⦄ := by
  simp [catalog.TargetSpec.fused_scale, WP.spec_ok]

@[step]
theorem target_clocks_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.clocks t ⦃ r => r = catalog.TargetSpec.clocks.read t ⦄ := by
  simp [catalog.TargetSpec.clocks, WP.spec_ok]

@[step]
theorem target_memory_rate_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.memory_rate t ⦃ r => r = catalog.TargetSpec.memory_rate.read t ⦄ := by
  simp [catalog.TargetSpec.memory_rate, WP.spec_ok]

@[step]
theorem target_loaded_clock_hz_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.loaded_clock_hz t
      ⦃ r => r = catalog.TargetSpec.loaded_clock_hz.read t ⦄ := by
  simp [catalog.TargetSpec.loaded_clock_hz, WP.spec_ok]

@[step]
theorem target_step_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.step_seconds t ⦃ r => r = catalog.TargetSpec.step_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.step_seconds, WP.spec_ok]

@[step]
theorem target_kernel_step_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.kernel_step_seconds t
      ⦃ r => r = catalog.TargetSpec.kernel_step_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.kernel_step_seconds, WP.spec_ok]

@[step]
theorem target_product_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.product_latency t
      ⦃ r => r = catalog.TargetSpec.product_latency.read t ⦄ := by
  simp [catalog.TargetSpec.product_latency, WP.spec_ok]

@[step]
theorem target_mma_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.mma_latency t ⦃ r => r = catalog.TargetSpec.mma_latency.read t ⦄ := by
  simp [catalog.TargetSpec.mma_latency, WP.spec_ok]

@[step]
theorem target_store_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.store_latency t ⦃ r => r = catalog.TargetSpec.store_latency.read t ⦄ := by
  simp [catalog.TargetSpec.store_latency, WP.spec_ok]

@[step]
theorem target_store_reduce_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.store_reduce_latency t
      ⦃ r => r = catalog.TargetSpec.store_reduce_latency.read t ⦄ := by
  simp [catalog.TargetSpec.store_reduce_latency, WP.spec_ok]

@[step]
theorem target_fence_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fence_latency t ⦃ r => r = catalog.TargetSpec.fence_latency.read t ⦄ := by
  simp [catalog.TargetSpec.fence_latency, WP.spec_ok]

@[step]
theorem target_barrier_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.barrier_seconds t
      ⦃ r => r = catalog.TargetSpec.barrier_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.barrier_seconds, WP.spec_ok]

@[step]
theorem target_l2_rate_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.l2_rate t ⦃ r => r = catalog.TargetSpec.l2_rate.read t ⦄ := by
  simp [catalog.TargetSpec.l2_rate, WP.spec_ok]

@[step]
theorem target_copy_latency_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.copy_latency t ⦃ r => r = catalog.TargetSpec.copy_latency.read t ⦄ := by
  simp [catalog.TargetSpec.copy_latency, WP.spec_ok]

@[step]
theorem target_fixed_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.fixed_seconds t ⦃ r => r = catalog.TargetSpec.fixed_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.fixed_seconds, WP.spec_ok]

@[step]
theorem target_launch_seconds_spec (t : catalog.TargetSpec) :
    catalog.TargetSpec.launch_seconds t ⦃ r => r = catalog.TargetSpec.launch_seconds.read t ⦄ := by
  simp [catalog.TargetSpec.launch_seconds, WP.spec_ok]

@[step]
theorem target_tensor_rate_spec (t : catalog.TargetSpec) (k : Str) :
    catalog.TargetSpec.tensor_rate t k ⦃ r => r = catalog.TargetSpec.tensor_rate.read t k ⦄ := by
  simp [catalog.TargetSpec.tensor_rate, WP.spec_ok]

/-! ## The constructors make valid rates and divisors -/

@[step]
theorem rate_unlimited_spec : work.ratio.Rate.UNLIMITED ⦃ r => RateOk r ⦄ := by
  simp only [work.ratio.Rate.UNLIMITED, core.f64.F64.INFINITY, bind_ok, WP.spec_ok, RateOk]
  decide

@[step]
theorem rate_new_spec (v : F64) : work.ratio.Rate.new v ⦃ o => OptRateOk o ⦄ := by
  unfold work.ratio.Rate.new
  split <;> simp_all [RateOk]

@[step]
theorem rate_get_spec (r : work.ratio.Rate) : work.ratio.Rate.get r ⦃ x => x = r ⦄ := by
  simp [work.ratio.Rate.get]

/-- `Rate::times`: a rate, where the product is one; none otherwise. -/
@[step]
theorem rate_times_spec (a b : work.ratio.Rate) : work.ratio.Rate.times a b ⦃ o => OptRateOk o ⦄ := by
  unfold work.ratio.Rate.times
  split
  · simp only [lift, bind_ok]
    split_ifs <;> simp_all [RateOk]
  · simp

@[step]
theorem rate_count_spec (m : NZ32) : work.ratio.Rate.count m ⦃ r => RateOk r ⦄ := by
  unfold work.ratio.Rate.count
  simp only [nz32_get_eq, F64.Insts.CoreConvertFromU32.from, bind_ok, WP.spec_ok, RateOk]
  exact zero_lt_ofUScalar zero64_isZero _ m.2

@[step]
theorem divisor_count_spec (n : NZ64) : work.ratio.Divisor.count n ⦃ d => DivisorOk d ⦄ := by
  unfold work.ratio.Divisor.count
  simp only [nz64_get_eq, lift, bind_ok, WP.spec_ok, DivisorOk]
  exact ofUScalar_isZero _ n.2

@[step]
theorem divisor_stages_spec (n : NZ32) : work.ratio.Divisor.stages n ⦃ d => DivisorOk d ⦄ := by
  unfold work.ratio.Divisor.stages
  simp only [nz32_get_eq, F64.Insts.CoreConvertFromU32.from, bind_ok, WP.spec_ok, DivisorOk]
  exact ofUScalar_isZero _ n.2

@[step]
theorem divisor_new_spec (v : F64) :
    work.ratio.Divisor.new v ⦃ o => ∀ d, o = some d → DivisorOk d ⦄ := by
  unfold work.ratio.Divisor.new
  split
  · rename_i h
    simp only [WP.spec_ok, Option.some.injEq]
    rintro d rfl
    exact isZero_of_bne top64 zero64_isZero h
  · simp

@[step]
theorem divisor_get_spec (d : work.ratio.Divisor) : work.ratio.Divisor.get d ⦃ x => x = d ⦄ := by
  simp [work.ratio.Divisor.get]

@[step]
theorem divisor_from_spec (r : work.ratio.Rate) (h : RateOk r) :
    work.ratio.Divisor.Insts.CoreConvertFromRate.from r ⦃ d => DivisorOk d ⦄ := by
  simpa [work.ratio.Divisor.Insts.CoreConvertFromRate.from] using h.divisor

/-! ## Every division is by a nonzero divisor -/

/-- `Divisor::quotient`: IEEE division, by a divisor that is not zero. -/
@[step]
theorem divisor_quotient_spec [Division] [LawfulDivision] (d : work.ratio.Divisor) (a : F64)
    (h : DivisorOk d) : work.ratio.Divisor.quotient d a ⦃ x => x = IEEEFloat.div a d ⦄ := by
  unfold work.ratio.Divisor.quotient
  rw [LawfulDivision.quot_eq a d h, WP.spec_ok]

/-- `Rate::per`: IEEE division, by a rate, which is not zero. -/
@[step]
theorem rate_per_spec [Division] [LawfulDivision] (r : work.ratio.Rate) (a : F64) (h : RateOk r) :
    work.ratio.Rate.per r a ⦃ x => x = IEEEFloat.div a r ⦄ := by
  unfold work.ratio.Rate.per
  rw [LawfulDivision.quot_eq a r h.divisor, WP.spec_ok]

/-- Halving: division by the literal `2.0`. -/
@[step]
theorem quot_two_spec [Division] [LawfulDivision] (a : F64) :
    Division.quot a (F64.ofBits 4611686018427387904#64)
      ⦃ x => x = IEEEFloat.div a (F64.ofBits 4611686018427387904#64) ⦄ := by
  rw [LawfulDivision.quot_eq _ _ (by decide), WP.spec_ok]

/-- A warp's lanes: division by the literal `32.0`. -/
@[step]
theorem quot_thirty_two_spec [Division] [LawfulDivision] (a : F64) :
    Division.quot a (F64.ofBits 4629700416936869888#64)
      ⦃ x => x = IEEEFloat.div a (F64.ofBits 4629700416936869888#64) ⦄ := by
  rw [LawfulDivision.quot_eq _ _ (by decide), WP.spec_ok]

/-- `Rate::shared`: a rate, where the share is one; none otherwise. -/
@[step]
theorem rate_shared_spec [Division] [LawfulDivision] (r : work.ratio.Rate) (m : NZ32) :
    work.ratio.Rate.shared r m ⦃ o => OptRateOk o ⦄ := by
  unfold work.ratio.Rate.shared
  walk

/-! ## The rates a target's facts derive: valid ones, or an explicit error -/

@[step]
theorem stated_spec (label : Str) (v : Option F64) :
    work.stated label v ⦃ r => OkThen OptRateOk r ⦄ := by
  unfold work.stated
  walk

@[step]
theorem per_second_spec (label : Str) (p : Option F64) (each : Option work.ratio.Rate) :
    work.per_second label p each ⦃ r => OkThen OptRateOk r ⦄ := by
  unfold work.per_second
  walk

@[step]
theorem per_second_of_spec (label : Str) (p each : Option work.ratio.Rate) :
    work.per_second_of label p each ⦃ r => OkThen OptRateOk r ⦄ := by
  unfold work.per_second_of
  walk

/-- `residual(slower, fast)`: a rate, none, or `UnrepresentableRate`; its divisions are by `fast`,
a rate, and by the slack `Divisor::new` admits. -/
@[step]
theorem residual_spec [Division] [LawfulDivision] (label : Str) (s f : Option work.ratio.Rate)
    (hs : OptRateOk s) (hf : OptRateOk f) :
    work.residual label s f ⦃ r => OkThen OptRateOk r ⦄ := by
  unfold work.residual
  rcases s with _ | s
  · simp
  rcases f with _ | f
  · simp
  simp only [optRateOk_some] at hs hf
  walk

@[step]
theorem clocks_each_spec (t : catalog.TargetSpec) (device : Bool) :
    work.clocks_each t device ⦃ r => OkThen OptRateOk r ⦄ := by
  unfold work.clocks_each
  walk

@[step]
theorem tensor_rates_spec (t : catalog.TargetSpec) (device : Bool) (each : Option work.ratio.Rate) :
    work.tensor_rates t device each ⦃ r => OkThen (fun p => OptRateOk p.tensor ∧ OptRateOk p.eight) r ⦄ := by
  unfold work.tensor_rates
  walk
  all_goals simp_all [optRateOk_or]

@[step]
theorem narrow_tensor_rates_spec (t : catalog.TargetSpec) (each : Option work.ratio.Rate) :
    work.narrow_tensor_rates t each
      ⦃ r => OkThen (fun p => OptRateOk p.tf32 ∧ OptRateOk p.nvfp4 ∧ OptRateOk p.nvfp4_k96) r ⦄ := by
  unfold work.narrow_tensor_rates
  walk

@[step]
theorem memory_rates_spec (t : catalog.TargetSpec) (device : Bool) (each : Option work.ratio.Rate) :
    work.memory_rates t device each
      ⦃ r => OkThen (fun p => OptRateOk p.kept ∧ OptRateOk p.shared ∧ OptRateOk p.device ∧
        OptRateOk p.l2) r ⦄ := by
  unfold work.memory_rates
  walk
  simp_all [rateOk_unwrap_or]

@[step]
theorem reduction_rates_spec [Division] [LawfulDivision] (t : catalog.TargetSpec)
    (each : Option work.ratio.Rate) :
    work.reduction_rates t each
      ⦃ r => OkThen (fun p => OptRateOk p.reductions ∧ RateOk p.partial ∧ RateOk p.whole ∧
        OptRateOk p.pair ∧ OptRateOk p.bulk) r ⦄ := by
  unfold work.reduction_rates
  walk
  all_goals simp_all [rateOk_unwrap_or]

@[step]
theorem vector_rates_spec [Division] [LawfulDivision] (t : catalog.TargetSpec) (device : Bool)
    (each : Option work.ratio.Rate) :
    work.vector_rates t device each
      ⦃ r => OkThen (fun p => OptRateOk p.cuda ∧ OptRateOk p.special ∧ OptRateOk p.integer ∧
        OptRateOk p.multiply_adds ∧ OptRateOk p.issue ∧ OptRateOk p.fused) r ⦄ := by
  unfold work.vector_rates
  flow

@[step]
theorem derived_rates_spec [Division] [LawfulDivision] (t : catalog.TargetSpec) (device : Bool) :
    work.derived_rates t device ⦃ r => OkThen RatesOk r ⦄ := by
  unfold work.derived_rates
  flow

/-- `PricedTarget::new(spec)`: a target every rate of which is valid, or an explicit error. -/
@[step]
theorem priced_target_new_spec [Division] [LawfulDivision] (t : catalog.TargetSpec) :
    work.PricedTarget.new t ⦃ r => OkThen PricedOk r ⦄ := by
  unfold work.PricedTarget.new
  flow

@[step]
theorem priced_spec_spec (p : work.PricedTarget) :
    work.PricedTarget.impl.spec p ⦃ t => t = p.spec ⦄ := by
  simp [work.PricedTarget.impl.spec]

@[step]
theorem priced_rates_spec (p : work.PricedTarget) (device : Bool) (h : PricedOk p) :
    work.PricedTarget.rates p device ⦃ r => RatesOk r ⦄ := by
  unfold work.PricedTarget.rates
  split <;> simp_all [PricedOk]

@[step]
theorem priced_core_rates_spec (p : work.PricedTarget) (h : PricedOk p) :
    work.PricedTarget.core_rates p ⦃ r => RatesOk r ⦄ := by
  simp_all [work.PricedTarget.core_rates, PricedOk]

end Rime.Facts
