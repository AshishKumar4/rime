import RimeFacts.Funs

/-!
# Waves of a launch (`rime_facts::work`, `rime_facts::catalog`)

`spread` is the exact ceiling of a quotient for every `i64`; `wave` and `busiest_programs` compute
their counts exactly wherever the result fits and saturate at their type's bound beyond it;
`waved_spans` returns the fewest splits of least price, each price computed exactly in 192 bits, its
loop bounded by the splits left to try. None fails: every divisor is a `NonZero`, and no arithmetic
overflows.
-/

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

/-- A nonzero count of `u64`, as the extraction names `NonZero<u64>`. -/
abbrev NZ64 := core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner
/-- A nonzero count of `u32`, as the extraction names `NonZero<u32>`. -/
abbrev NZ32 := core.num.nonzero.NonZero Std.U32 core.num.niche_types.NonZeroU32Inner

/-- Rust's truncating remainder by a positive `o` has the dividend's sign and is smaller than `o`. -/
theorem tmod_bounds (p o : ℤ) (ho : 0 < o) :
    (0 ≤ p → 0 ≤ Int.tmod p o ∧ Int.tmod p o < o) ∧ (p < 0 → -o < Int.tmod p o ∧ Int.tmod p o ≤ 0) := by
  refine ⟨fun hp => ⟨Int.tmod_nonneg o hp, Int.tmod_lt_of_pos p ho⟩, fun hp => ?_⟩
  have h1 := Int.tmod_lt_of_pos (-p) ho
  have h2 := Int.tmod_nonneg o (show 0 ≤ -p by omega)
  rw [Int.neg_tmod] at h1 h2
  omega

/-- The ceiling of `p / o` from Rust's truncating quotient and remainder, for a positive `o`. -/
theorem ceil_div_eq_tdiv (p o : ℤ) (ho : 0 < o) :
    ⌈(p : ℚ) / o⌉ = Int.tdiv p o + if 0 < Int.tmod p o then 1 else 0 := by
  have hdm := Int.mul_tdiv_add_tmod p o
  have hlt := Int.tmod_lt_of_pos p ho
  obtain ⟨hnn, hnp⟩ := tmod_bounds p o ho
  have hoq : (0 : ℚ) < o := by exact_mod_cast ho
  rw [Int.ceil_eq_iff, lt_div_iff₀ hoq, div_le_iff₀ hoq]
  have hp : (p : ℚ) = o * Int.tdiv p o + Int.tmod p o := by exact_mod_cast hdm.symm
  have hr : ((Int.tmod p o : ℤ) : ℚ) < o := by exact_mod_cast hlt
  rw [hp]
  split
  · rename_i hpos
    have : ((Int.tmod p o : ℤ) : ℚ) > 0 := by exact_mod_cast hpos
    constructor <;> push_cast <;> nlinarith
  · rename_i hpos
    have hle : Int.tmod p o ≤ 0 := by omega
    have hle' : ((Int.tmod p o : ℤ) : ℚ) ≤ 0 := by exact_mod_cast hle
    have hgt : ((Int.tmod p o : ℤ) : ℚ) > -o := by
      by_cases hp0 : 0 ≤ p
      · have := (hnn hp0).1
        have h0 : Int.tmod p o = 0 := by omega
        rw [h0]; push_cast; linarith
      · exact_mod_cast (hnp (by omega)).1
    constructor <;> push_cast <;> nlinarith

/-- The ceiling of a quotient by a positive count lies between the dividend and zero (or one). -/
theorem ceil_div_bounds (p o : ℤ) (ho : 0 < o) :
    min p 0 ≤ ⌈(p : ℚ) / o⌉ ∧ ⌈(p : ℚ) / o⌉ ≤ max p 1 := by
  have hoq : (0 : ℚ) < o := by exact_mod_cast ho
  have ho1 : (1 : ℚ) ≤ o := by exact_mod_cast ho
  constructor
  · rw [Int.le_ceil_iff]
    rcases le_total p 0 with hp | hp
    · rw [min_eq_left hp]
      have : (p : ℚ) ≤ 0 := by exact_mod_cast hp
      rw [lt_div_iff₀ hoq]; nlinarith
    · rw [min_eq_right hp]
      have : (0 : ℚ) ≤ p := by exact_mod_cast hp
      push_cast
      have : (0 : ℚ) ≤ p / o := div_nonneg this hoq.le
      linarith
  · rw [Int.ceil_le, div_le_iff₀ hoq]
    rcases le_total p 1 with hp | hp
    · rw [max_eq_right hp]
      rcases le_total p 0 with hp0 | hp0
      · have : (p : ℚ) ≤ 0 := by exact_mod_cast hp0
        push_cast; nlinarith
      · have : p = 0 ∨ p = 1 := by omega
        rcases this with h | h <;> subst h <;> push_cast <;> linarith
    · rw [max_eq_left hp]
      have : (1 : ℚ) ≤ p := by exact_mod_cast hp
      nlinarith


/-- The bounds of an `i64`, as numbers. -/
theorem i64_bounds (x : Std.I64) : -2 ^ 63 ≤ x.val ∧ x.val < 2 ^ 63 := by
  simpa using x.hBounds

/-- Widening an `i64` keeps its value. -/
theorem i64_cast_i128 (x : Std.I64) : ((IScalar.cast .I128 x : Std.I128) : ℤ) = x.val := by
  apply IScalar.val_mod_pow_greater_numBits; decide

/-- Narrowing an `i128` within `i64`'s range keeps its value. -/
theorem i128_cast_i64 (x : Std.I128) (h1 : -2 ^ 63 ≤ x.val) (h2 : x.val < 2 ^ 63) :
    ((IScalar.cast .I64 x : Std.I64) : ℤ) = x.val := by
  apply IScalar.val_mod_pow_inBounds <;> simpa using ‹_›

/-- A `u64` within a signed type's range keeps its value cast into it. -/
theorem u64_hcast_val (ty : IScalarTy) (x : Std.U64) (h : (x.val : ℤ) ≤ IScalar.max ty) :
    ((UScalar.hcast ty x : IScalar ty) : ℤ) = x.val := by
  simpa [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec ty x h

/-- `i64::unsigned_abs`: the magnitude, as `u64`. -/
@[step]
theorem unsigned_abs_spec (x : Std.I64) :
    core.num.I64.unsigned_abs x ⦃ r => r.val = x.val.natAbs ⦄ := by
  have := i64_bounds x
  simp only [core.num.I64.unsigned_abs, WP.spec_ok, UScalar.val, BitVec.toNat_ofNat,
    UScalarTy.U64_numBits_eq]
  apply Nat.mod_eq_of_lt; omega

theorem u64_saturating_add_val (x y : Std.U64) :
    ((UScalar.saturating_add x y : Std.U64) : ℕ) = min U64.max (x.val + y.val) := by
  have h : U64.max < 2 ^ 64 := by simp [U64.max_eq]
  simp only [UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat, UScalar.max_UScalarTy_U64_eq,
    UScalarTy.U64_numBits_eq]
  apply Nat.mod_eq_of_lt
  omega

/-- `NonZero<u64>::get`: the value its niche holds. -/
theorem nz64_get_eq (inst) (x : NZ64) : core.num.nonzero.NonZero.get inst x = ok x.val := rfl

/-- `NonZero<u32>::get`: the value its niche holds. -/
theorem nz32_get_eq (inst) (x : NZ32) : core.num.nonzero.NonZero.get inst x = ok x.val := rfl

/-- `NonZero<u64>::saturating_add`: the sum, clamped to `u64`'s range. -/
@[step]
theorem nz64_saturating_add_spec (x : NZ64) (y : Std.U64) :
    core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add x y
      ⦃ r => r.val.val = min U64.max (x.val.val + y.val) ⦄ := by
  simp only [core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add, WP.spec_ok]
  exact u64_saturating_add_val x.val y

/-- `NonZero<u64>::saturating_mul`: the product, clamped to `u64`'s range. -/
@[step]
theorem nz64_saturating_mul_spec (x y : NZ64) :
    core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul x y
      ⦃ r => r.val.val = min U64.max (x.val.val * y.val.val) ⦄ := by
  have h : U64.max < 2 ^ 64 := by simp [U64.max_eq]
  simp only [core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul, WP.spec_ok, UScalar.val,
    BitVec.toNat_ofNat, UScalar.max_UScalarTy_U64_eq, UScalarTy.U64_numBits_eq]
  apply Nat.mod_eq_of_lt
  omega

/-- `i64::saturating_mul`: the product, clamped to `i64`'s range. -/
@[step]
theorem i64_saturating_mul_spec (x y : Std.I64) :
    core.num.I64.saturating_mul x y ⦃ r => r.val = max I64.min (min I64.max (x.val * y.val)) ⦄ := by
  have h1 : I64.min = -2 ^ 63 := by simp [I64.min_eq]
  have h2 : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  simp only [core.num.I64.saturating_mul, WP.spec_ok, IScalar.val, BitVec.toInt_ofInt,
    IScalar.min_IScalarTy_I64_eq, IScalar.max_IScalarTy_I64_eq, IScalarTy.I64_numBits_eq]
  apply Int.bmod_eq_of_le <;> omega

/-- A positive product saturated into `i64` meets only its upper bound. -/
theorem i64_saturate_pos (x : ℤ) (h : 0 < x) : max I64.min (min I64.max x) = min I64.max x := by
  have h1 : I64.min = -2 ^ 63 := by simp [I64.min_eq]
  have h2 : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  omega

/-- `spread(programs, over)` is `⌈programs / over⌉` for every `programs`, and never fails. -/
@[step]
theorem spread_spec (programs : Std.I64) (over : NZ64) :
    work.spread programs over ⦃ r => (r.val : ℤ) = ⌈(programs.val : ℚ) / (over.val.val : ℤ)⌉ ⦄ := by
  have h := over.property
  have ho : (0 : ℤ) < over.val.val := by omega
  have hceil := ceil_div_eq_tdiv programs.val over.val.val ho
  have hb := ceil_div_bounds programs.val over.val.val ho
  have hp := i64_bounds programs
  have hu := u64_hcast_val .I128 over.val (by scalar_tac)
  have hi := i64_cast_i128 programs
  unfold work.spread
  simp only [nz64_get_eq]
  step*
  subst_vars
  rw [hi, hu] at whole_post rest_post
  split <;> rename_i hrest
  · have hr : (0 : ℤ) < rest.val := by scalar_tac
    have hc : whole.val + 1 = ⌈(programs.val : ℚ) / (over.val.val : ℤ)⌉ := by
      have := hceil; split at this <;> omega
    step as ⟨w1, hw1⟩
    · scalar_tac
    · rw [i128_cast_i64 w1 (by omega) (by omega)]; omega
  · have hr : ¬ (0 : ℤ) < rest.val := by scalar_tac
    have hc : whole.val = ⌈(programs.val : ℚ) / (over.val.val : ℤ)⌉ := by
      have := hceil; split at this <;> omega
    step*
    rw [i128_cast_i64 whole (by omega) (by omega)]; omega

/-- `at_least_one(count)` is `count`, or one where `count` is below one, and never fails. -/
@[step]
theorem at_least_one_spec (count : Std.I64) :
    work.at_least_one count ⦃ r => (r.val.val : ℤ) = max count.val 1 ⦄ := by
  have hc := i64_bounds count
  have hm : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  unfold work.at_least_one core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN
  split <;> rename_i hgt
  · have hgt' : 1 < count.val := by scalar_tac
    have habs : (count.val.natAbs : ℤ) = count.val := Int.natAbs_of_nonneg (by omega)
    step*
    rw [hm] at r_post
    omega
  · have hgt' : ¬ 1 < count.val := by scalar_tac
    step*
    rw [hm] at r_post
    omega

/-- `wave(multiprocessors, resident)` is `resident` (at least one) times the multiprocessors (one
where the target states none), saturating at `u64::MAX`, and never fails. -/
theorem wave_spec (multiprocessors : Option NZ32) (resident : Std.I64) :
    work.wave multiprocessors resident ⦃ w =>
      (w.val.val : ℤ)
        = min (U64.max : ℤ) ((multiprocessors.elim 1 fun m => (m.val.val : ℤ)) * max resident.val 1) ⦄ := by
  have hr := i64_bounds resident
  have hm : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  unfold work.wave
  step with at_least_one_spec as ⟨held, hheld⟩
  split
  · simp only [WP.spec_ok, Option.elim]
    omega
  · rename_i m
    have hm0 := m.property
    unfold core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from
    step with nz64_saturating_mul_spec as ⟨w, hw⟩
    simp only [Option.elim, U32.cast_U64_val_eq] at hw ⊢
    rw [hw]; push_cast; rw [hheld, mul_comm]

/-- `busiest_programs(programs, wave_size, multiprocessors)`: the waves of `programs` (at least one)
times the first wave's programs on each multiprocessor, saturating at `i64::MAX`, and never fails. -/
theorem busiest_programs_spec (programs : Std.I64) (wave_size : NZ64) (multiprocessors : NZ32) :
    work.busiest_programs programs wave_size multiprocessors ⦃ r =>
      (r.val : ℤ) = min I64.max
        (⌈((max programs.val 1 : ℤ) : ℚ) / ((wave_size.val.val : ℤ) : ℚ)⌉
          * ⌈((min (max programs.val 1) (wave_size.val.val : ℤ) : ℤ) : ℚ)
              / ((multiprocessors.val.val : ℤ) : ℚ)⌉) ⦄ := by
  have hw := wave_size.property
  have hm := multiprocessors.property
  have hp := i64_bounds programs
  have hmax : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
  have hcm : ((UScalar.cast .U64 multiprocessors.val : Std.U64) : ℕ) = multiprocessors.val.val := by
    simp
  have hwb := wave_size.val.hBounds
  have hcq : (0 : ℚ) < ((max programs.val 1 : ℤ) : ℚ) := by
    exact_mod_cast (show (0 : ℤ) < max programs.val 1 by omega)
  have hwq : (0 : ℚ) < ((wave_size.val.val : ℤ) : ℚ) := by
    exact_mod_cast (show (0 : ℤ) < wave_size.val.val by omega)
  have hmq : (0 : ℚ) < ((multiprocessors.val.val : ℤ) : ℚ) := by
    exact_mod_cast (show (0 : ℤ) < multiprocessors.val.val by omega)
  have h2 : 0 < ⌈((max programs.val 1 : ℤ) : ℚ) / ((wave_size.val.val : ℤ) : ℚ)⌉ :=
    Int.ceil_pos.mpr (div_pos hcq hwq)
  unfold work.busiest_programs
    core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from
  simp only [nz64_get_eq]
  step*
  have hc : (count : ℤ) = max programs.val 1 := by rw [count_post]; simp
  have habs : (count.val.natAbs : ℤ) = count.val := Int.natAbs_of_nonneg (by omega)
  split <;> rename_i hlt
  · have hlt' : count.val.natAbs < wave_size.val.val := by scalar_tac
    have hm' : min (max programs.val 1) (wave_size.val.val : ℤ) = max programs.val 1 :=
      min_eq_left (by omega)
    have h3 : 0 < ⌈((max programs.val 1 : ℤ) : ℚ) / ((multiprocessors.val.val : ℤ) : ℚ)⌉ :=
      Int.ceil_pos.mpr (div_pos hcq hmq)
    step*
    rw [r_post, i2_post, i3_post, hcm, hc, hm']
    exact i64_saturate_pos _ (mul_pos h2 h3)
  · have hlt' : ¬ count.val.natAbs < wave_size.val.val := by scalar_tac
    have hwc := u64_hcast_val .I64 wave_size.val (by scalar_tac)
    have hm' : min (max programs.val 1) (wave_size.val.val : ℤ) = wave_size.val.val :=
      min_eq_right (by omega)
    have h3 : 0 < ⌈((wave_size.val.val : ℤ) : ℚ) / ((multiprocessors.val.val : ℤ) : ℚ)⌉ :=
      Int.ceil_pos.mpr (div_pos hwq hmq)
    step*
    rw [r_post, i2_post, i3_post, hcm, hc, hwc, hm']
    exact i64_saturate_pos _ (mul_pos h2 h3)

/-- The price `waved_spans` minimises: the waves `count` splits of `programs` take,
`⌈programs · count / waveSize⌉`, times each split's blocks, `⌈blocks / count⌉`, the `each` it costs besides, and what
bringing the splits together takes, `⌈count / joined⌉`, which is none where `joined` is 0. -/
def spansPrice (blocks each joined programs waveSize count : ℕ) : ℕ :=
  (programs * count + waveSize - 1) / waveSize * ((blocks + count - 1) / count + each + (count + joined - 1) / joined)

/-- Rust's ceiling of a quotient, `x / d` plus one where a remainder is left, is `(x + d - 1) / d`. -/
theorem ceil_quotient_eq (x d : ℕ) (hd : 0 < d) :
    x / d + (if x % d ≠ 0 then 1 else 0) = (x + d - 1) / d := by
  have h := Nat.div_add_mod x d
  have hr := Nat.mod_lt x hd
  symm
  apply Nat.div_eq_of_lt_le
  · split <;> (rw [Nat.add_mul]; simp only [one_mul, zero_mul, add_zero]; rw [Nat.mul_comm]; omega)
  · split <;> (rw [Nat.add_mul, Nat.add_mul]; simp only [one_mul, zero_mul, add_zero]
               rw [Nat.mul_comm]; omega)

/-- A ceiling of blocks over a positive count is at most the blocks. -/
theorem ceil_le_self (b c : ℕ) (hc : 0 < c) : (b + c - 1) / c ≤ b := by
  have : (b + c - 1) / c < b + 1 := by
    rw [Nat.div_lt_iff_lt_mul hc, Nat.add_mul, one_mul]
    have : b ≤ b * c := Nat.le_mul_of_pos_right b hc
    omega
  omega

/-- The number a wide price `(high, low)` stands for. -/
def wide (p : Std.U128 × Std.U64) : ℕ := p.1.val * 2 ^ 64 + p.2.val

/-- The invariant of `waved_spans`'s loop at split `count`, its least split so far `best` priced
`price`: every split from `lo` to `count` costs at least `best`'s, and every split below `best`
costs more. -/
def WavedInv (blocks each joined programs w lo hi : ℕ) (count best price : ℕ) : Prop :=
  lo ≤ count ∧ count ≤ max lo hi ∧ lo ≤ best ∧ best ≤ count ∧
  price = spansPrice blocks each joined programs w best ∧
  (∀ c, lo ≤ c → c ≤ count →
    spansPrice blocks each joined programs w best ≤ spansPrice blocks each joined programs w c) ∧
  (∀ c, lo ≤ c → c < best →
    spansPrice blocks each joined programs w best < spansPrice blocks each joined programs w c)

/-- One more turn of `waved_spans_bounded`'s loop keeps its invariant, and brings its split closer to the
last one. -/
theorem wavedInv_advance {blocks each joined programs w lo hi count best price fresh : ℕ}
    (hinv : WavedInv blocks each joined programs w lo hi count best price) (hc : count < hi)
    (hfresh : fresh = spansPrice blocks each joined programs w (count + 1)) :
    (fresh < price → WavedInv blocks each joined programs w lo hi (count + 1) (count + 1) fresh) ∧
    (¬ fresh < price → WavedInv blocks each joined programs w lo hi (count + 1) best price) ∧
    max lo hi - (count + 1) < max lo hi - count := by
  obtain ⟨hl, hh, hbl, hbc, hp, hle, hlt⟩ := hinv
  refine ⟨fun hbetter => ⟨by omega, by omega, by omega, le_refl _, hfresh, ?_, ?_⟩,
    fun hworse => ⟨by omega, by omega, hbl, by omega, hp, ?_, hlt⟩, by omega⟩
  · intro c hcl hcc
    rcases Nat.lt_or_ge c (count + 1) with h | h
    · have := hle c hcl (by omega); rw [← hfresh]; omega
    · rw [show c = count + 1 by omega, ← hfresh]
  · intro c hcl hcc
    have := hle c hcl (by omega); rw [← hfresh]; omega
  · intro c hcl hcc
    rcases Nat.lt_or_ge c (count + 1) with h | h
    · exact hle c hcl (by omega)
    · rw [show c = count + 1 by omega, ← hfresh, ← hp]; omega

/-- The loop of `waved_spans_bounded` stops at its last split. -/
theorem wavedInv_done {blocks each joined programs w lo hi count best price : ℕ}
    (hinv : WavedInv blocks each joined programs w lo hi count best price) (hc : ¬ count < hi) :
    WavedInv blocks each joined programs w lo hi (max lo hi) best price := by
  have hend : max lo hi = count := by
    obtain ⟨hl, hh, -⟩ := hinv; omega
  rw [hend]; exact hinv

/-- `wide_product`'s split of a 192-bit product into its top 128 bits and its low digit. -/
theorem wide_eq (a b D : ℕ) : ((a / D) * b + (a % D * b) / D) * D + (a % D * b) % D = a * b := by
  have h1 := Nat.div_add_mod a D
  have h2 := Nat.div_add_mod (a % D * b) D
  calc ((a / D) * b + (a % D * b) / D) * D + (a % D * b) % D
      = (a / D) * b * D + (D * ((a % D * b) / D) + (a % D * b) % D) := by ring
    _ = (a / D) * b * D + a % D * b := by rw [h2]
    _ = (D * (a / D) + a % D) * b := by ring
    _ = a * b := by rw [h1]

@[step]
theorem digit_spec : work.DIGIT ⦃ d => d.val = 2 ^ 64 ⦄ := by
  have hmax : (UScalar.cast .U128 core.num.U64.MAX : Std.U128).val = 2 ^ 64 - 1 := by
    rw [U64.cast_U128_val_eq]; simp [core.num.U64.MAX, U64.rMax]
  unfold work.DIGIT
  step*

/-- `wide_product(a, b)` is `a · b` exactly, as its top 128 bits and its low digit. -/
@[step]
theorem wide_product_spec (a : Std.U128) (b : Std.U64) :
    work.wide_product a b ⦃ r => wide r = a.val * b.val ⦄ := by
  have ha : a.val < 2 ^ 128 := by simpa using a.hBounds
  have hb : b.val ≤ 2 ^ 64 - 1 := by have := b.hBounds; simp at this; omega
  have hq : a.val / 2 ^ 64 ≤ 2 ^ 64 - 1 := by
    have : a.val / 2 ^ 64 < 2 ^ 64 := Nat.div_lt_of_lt_mul (by simpa using ha)
    omega
  have hr : a.val % 2 ^ 64 ≤ 2 ^ 64 - 1 := by have := Nat.mod_lt a.val (show 0 < 2 ^ 64 by norm_num); omega
  have hlow : a.val % 2 ^ 64 * b.val ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) := Nat.mul_le_mul hr hb
  have hhigh : a.val / 2 ^ 64 * b.val ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) := Nat.mul_le_mul hq hb
  have hcarry : a.val % 2 ^ 64 * b.val / 2 ^ 64 ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) / 2 ^ 64 :=
    Nat.div_le_div_right hlow
  norm_num at hlow hhigh hcarry
  have hm : U128.max = 2 ^ 128 - 1 := by simp [U128.max_eq]
  unfold work.wide_product
  step*
  · rw [i3_post, i4_post, U64.cast_U128_val_eq, i_post, hm]
    norm_num
    omega
  · have hi8 : i8.val < 2 ^ 64 := by rw [i8_post, i_post]; exact Nat.mod_lt _ (by norm_num)
    rw [i9_post] at *
    simp only [wide, UScalar.cast_val_mod_pow_of_inBounds_eq .U64 i8 (by simpa using hi8)]
    rw [i7_post, i5_post, i6_post, i8_post, i3_post, i4_post, low_post, i1_post, i2_post,
      U64.cast_U128_val_eq, i_post]
    exact wide_eq a.val b.val (2 ^ 64)

/-- `ceil_quotient(x, d)` is `⌈x / d⌉` for a nonzero `d`, and never fails. -/
@[step]
theorem ceil_quotient_spec (x d : Std.U128) (hd : d.val ≠ 0) :
    work.ceil_quotient x d ⦃ r => r.val = (x.val + d.val - 1) / d.val ⦄ := by
  have hc := ceil_quotient_eq x.val d.val (by omega)
  have hdm := Nat.div_add_mod x.val d.val
  have hdq : x.val / d.val ≤ d.val * (x.val / d.val) := Nat.le_mul_of_pos_left _ (by omega)
  have hx := x.hBounds
  have hm : U128.max = 2 ^ 128 - 1 := by simp [U128.max_eq]
  unfold work.ceil_quotient
  step*
  have hi1 : i1.val = if x.val % d.val ≠ 0 then 1 else 0 := by
    rw [i1_post]; cases b <;> simp_all
  rw [r_post, i_post, hi1]
  exact hc

/-- `cheaper(a, b)`: whether the wide price `a` is below `b`. -/
@[step]
theorem cheaper_spec (a b : Std.U128 × Std.U64) :
    work.cheaper a b ⦃ r => r = decide (wide a < wide b) ⦄ := by
  obtain ⟨a1, a2⟩ := a
  obtain ⟨b1, b2⟩ := b
  have ha := a2.hBounds
  have hb := b2.hBounds
  unfold work.cheaper
  step*
  · rw [eq_comm, decide_eq_true_iff]; simp only [wide]; scalar_tac
  · have hv : a2 < b2 ↔ wide (b1, a2) < wide (b1, b2) := by
      simp only [wide, UScalar.lt_equiv]; omega
    simp only [hv]
  · rw [eq_comm, decide_eq_false_iff_not]; simp only [wide]; scalar_tac

/-- `spans_price(blocks, each, joined, programs, wave_size, count)` is `spansPrice` exactly, and never fails. -/
@[step]
theorem spans_price_spec (blocks each joined programs : Std.U64) (wave_size count : NZ64)
    (hfit : blocks.val + each.val + count.val.val ≤ U64.max) :
    work.spans_price blocks each joined programs wave_size count
      ⦃ r => wide r
        = spansPrice blocks.val each.val joined.val programs.val wave_size.val.val count.val.val ⦄ := by
  have hw := wave_size.property
  have hc := count.property
  have hle := ceil_le_self blocks.val count.val.val (by omega)
  have hp : programs.val ≤ 2 ^ 64 - 1 := by have := programs.hBounds; simp at this; omega
  have hcb : count.val.val ≤ 2 ^ 64 - 1 := by have := count.val.hBounds; simp at this; omega
  have hbb : blocks.val ≤ 2 ^ 64 - 1 := by have := blocks.hBounds; simp at this; omega
  have hpc : programs.val * count.val.val ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) := Nat.mul_le_mul hp hcb
  norm_num at hpc
  unfold work.spans_price
  simp only [nz64_get_eq, lift, bind_ok]
  have hsplit : (UScalar.cast .U128 count.val).val = count.val.val := U64.cast_U128_val_eq _
  have hwave : (UScalar.cast .U128 wave_size.val).val = wave_size.val.val := U64.cast_U128_val_eq _
  have hprog : (UScalar.cast .U128 programs).val = programs.val := U64.cast_U128_val_eq _
  have hblocks : (UScalar.cast .U128 blocks).val = blocks.val := U64.cast_U128_val_eq _
  have hjoined : (UScalar.cast .U128 joined).val = joined.val := U64.cast_U128_val_eq _
  have hm128 : U128.max = 2 ^ 128 - 1 := by simp [U128.max_eq]
  -- A 128-bit quotient that fits 64 bits is kept whole.
  have hkeep : ∀ (q : Std.U128), q.val ≤ 2 ^ 64 - 1 → (UScalar.cast .U64 q).val = q.val := fun q hq =>
    UScalar.cast_val_mod_pow_of_inBounds_eq .U64 q (by simp; omega)
  step as ⟨i2, hi2⟩
  step as ⟨waves, hwaves⟩
  apply WP.spec_bind (Pₘ := fun (j : Std.U64) => j.val = (count.val.val + joined.val - 1) / joined.val)
  · by_cases hj : joined = 0#u64
    · rw [ite_eq_left hj]
      exact (WP.spec_ok _).mpr (by simp [hj])
    · rw [ite_eq_right hj]
      have hj0 : joined.val ≠ 0 := by scalar_tac
      step as ⟨q, hq⟩
      rw [hsplit, hjoined] at hq
      have := ceil_le_self count.val.val joined.val (by omega)
      rw [hkeep q (by omega), hq]
  intro join hjoin
  step as ⟨q, hq⟩
  rw [hblocks, hsplit] at hq
  have hjoin_le : join.val ≤ count.val.val := by
    rw [hjoin]
    rcases Nat.eq_zero_or_pos joined.val with h | h
    · simp [h]
    · exact ceil_le_self _ _ h
  have hspan : (UScalar.cast .U64 q).val = q.val := hkeep q (by omega)
  have hm64 : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  have hsum1 : (core.num.U64.saturating_add (UScalar.cast .U64 q) each).val = q.val + each.val := by
    change (UScalar.saturating_add (UScalar.cast .U64 q) each : Std.U64).val = _
    rw [u64_saturating_add_val, hspan]; omega
  have hsum2 : (core.num.U64.saturating_add (core.num.U64.saturating_add (UScalar.cast .U64 q) each) join).val
      = q.val + each.val + join.val := by
    change (UScalar.saturating_add (core.num.U64.saturating_add (UScalar.cast .U64 q) each) join : Std.U64).val = _
    rw [u64_saturating_add_val, hsum1]; omega
  step as ⟨r, hr⟩
  rw [hr, hsum2, hwaves, hi2, hsplit, hwave, hprog, hq, hjoin]
  rfl

theorem waved_spans_bounded_loop_spec (blocks each joined programs : Std.U64) (wave_size : NZ64)
    (most : Std.U64) (lo : ℕ) (count best : NZ64) (price : Std.U128 × Std.U64)
    (hfit : blocks.val + each.val + most.val ≤ U64.max)
    (hinv : WavedInv blocks.val each.val joined.val programs.val wave_size.val.val lo most.val
      count.val.val best.val.val (wide price)) :
    work.waved_spans_bounded_loop blocks each joined programs wave_size most count best price ⦃ r =>
      WavedInv blocks.val each.val joined.val programs.val wave_size.val.val lo most.val
        (max lo most.val) r.val.val
        (spansPrice blocks.val each.val joined.val programs.val wave_size.val.val r.val.val) ⦄ := by
  have hm64 : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  have hm : most.val ≤ 2 ^ 64 - 1 := by have := most.hBounds; simp at this; omega
  unfold work.waved_spans_bounded_loop
  apply loop.spec_decr_nat
    (fun (s : NZ64 × NZ64 × (Std.U128 × Std.U64)) => max lo most.val - s.1.val.val)
    (fun s => WavedInv blocks.val each.val joined.val programs.val wave_size.val.val lo most.val
      s.1.val.val s.2.1.val.val (wide s.2.2))
  · rintro ⟨count, best, old⟩ hinv
    simp only at hinv
    unfold work.waved_spans_bounded_loop.body
    simp only [nz64_get_eq]
    step*
    · have hlt : count.val.val < most.val := by scalar_tac
      have hsat : count1.val.val = count.val.val + 1 := by rw [count1_post, hm64]; omega
      have hbetter : wide price < wide old := by simpa [b_post] using ‹b = true›
      rw [hsat] at price_post ⊢
      have := wavedInv_advance hinv hlt price_post
      exact ⟨this.1 hbetter, this.2.2⟩
    · have hlt : count.val.val < most.val := by scalar_tac
      have hsat : count1.val.val = count.val.val + 1 := by rw [count1_post, hm64]; omega
      have hworse : ¬ wide price < wide old := by simpa [b_post] using ‹¬ b = true›
      rw [hsat] at price_post ⊢
      have := wavedInv_advance hinv hlt price_post
      exact ⟨this.2.1 hworse, this.2.2⟩
    · have hge : ¬ count.val.val < most.val := fun h => ‹¬ count < most› (by scalar_tac)
      have := wavedInv_done hinv hge
      rwa [hinv.2.2.2.2.1] at this
  · exact hinv

/-- `waved_spans_bounded(blocks, each, joined, programs, wave_size, fewest, most)` returns the fewest
splits whose price is least among the splits from `fewest` (and one) to `most`, and never fails. -/
theorem waved_spans_bounded_spec (blocks each joined programs : Std.U64) (wave_size : NZ64)
    (fewest most : Std.U64)
    (hfit : blocks.val + each.val + max (max fewest.val 1) most.val ≤ U64.max) :
    work.waved_spans_bounded blocks each joined programs wave_size fewest most ⦃ r =>
      max fewest.val 1 ≤ r.val.val ∧ r.val.val ≤ max (max fewest.val 1) most.val ∧
      (∀ c, max fewest.val 1 ≤ c → c ≤ max (max fewest.val 1) most.val →
        spansPrice blocks.val each.val joined.val programs.val wave_size.val.val r.val.val
          ≤ spansPrice blocks.val each.val joined.val programs.val wave_size.val.val c) ∧
      (∀ c, max fewest.val 1 ≤ c → c < r.val.val →
        spansPrice blocks.val each.val joined.val programs.val wave_size.val.val r.val.val
          < spansPrice blocks.val each.val joined.val programs.val wave_size.val.val c) ⦄ := by
  have hm64 : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  have hf : fewest.val ≤ 2 ^ 64 - 1 := by have := fewest.hBounds; simp at this; omega
  have hsub : (core.num.U64.saturating_sub fewest 1#u64).val = fewest.val - 1 := by
    simp only [core.num.U64.saturating_sub, UScalar.saturating_sub, UScalar.val, BitVec.toNat_ofNat]
    apply Nat.mod_eq_of_lt
    simp; omega
  unfold work.waved_spans_bounded core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN
  simp only [lift]
  step*
  · rw [count_post, hsub]; omega
  have hc1 : count.val.val = max fewest.val 1 := by rw [count_post, hsub, hm64]; omega
  have hstart : WavedInv blocks.val each.val joined.val programs.val wave_size.val.val
      (max fewest.val 1) most.val count.val.val count.val.val (wide best_price) := by
    refine ⟨by omega, by omega, by omega, le_refl _, best_price_post, ?_, ?_⟩
    · intro c hcl hcc
      rw [show c = count.val.val by omega]
    · intro c hcl hcc
      omega
  apply WP.spec_mono (waved_spans_bounded_loop_spec blocks each joined programs wave_size most _ count
    count best_price (by omega) hstart)
  rintro best ⟨-, -, hbl, hbc, -, hle, hlt⟩
  exact ⟨hbl, hbc, hle, hlt⟩

/-- `waved_spans(blocks, each, joined, programs, wave_size, fewest)` returns the fewest splits whose price is
least among the splits from `fewest` (and one) to `blocks`, and never fails: its loop tries one
split more each turn, so it ends after at most `blocks` turns. -/
theorem waved_spans_spec (blocks each joined programs fewest : Std.U64) (wave_size : NZ64)
    (hfit : blocks.val + each.val + max (max fewest.val 1) blocks.val ≤ U64.max) :
    work.waved_spans blocks each joined programs wave_size fewest ⦃ r =>
      max fewest.val 1 ≤ r.val.val ∧ r.val.val ≤ max (max fewest.val 1) blocks.val ∧
      (∀ c, max fewest.val 1 ≤ c → c ≤ max (max fewest.val 1) blocks.val →
        spansPrice blocks.val each.val joined.val programs.val wave_size.val.val r.val.val
          ≤ spansPrice blocks.val each.val joined.val programs.val wave_size.val.val c) ∧
      (∀ c, max fewest.val 1 ≤ c → c < r.val.val →
        spansPrice blocks.val each.val joined.val programs.val wave_size.val.val r.val.val
          < spansPrice blocks.val each.val joined.val programs.val wave_size.val.val c) ⦄ := by
  unfold work.waved_spans
  exact waved_spans_bounded_spec blocks each joined programs wave_size fewest blocks hfit

/-- `split_parts_at_most(outputs, steps, output_steps, joined, wave, max_parts)` never fails and
returns the optimal split count in `1..=min(steps, max_parts)`. -/
@[step]
theorem split_parts_at_most_spec (outputs : Std.U64) (steps output_steps joined wave max_parts : Std.U32) :
    work.split_parts_at_most outputs steps output_steps joined wave max_parts ⦃ r =>
      1 ≤ r.val ∧ r.val ≤ max 1 (min steps.val max_parts.val) ∧
      (r.val ≠ 1 →
        spansPrice steps.val output_steps.val joined.val outputs.val wave.val r.val
            < spansPrice steps.val 0 0 outputs.val wave.val 1 ∧
          ∀ c, 2 ≤ c → c ≤ min steps.val max_parts.val →
            spansPrice steps.val output_steps.val joined.val outputs.val wave.val r.val
              ≤ spansPrice steps.val output_steps.val joined.val outputs.val wave.val c) ∧
      (r.val = 1 → wave.val ≠ 0 → ∀ c, 2 ≤ c → c ≤ min steps.val max_parts.val →
        spansPrice steps.val 0 0 outputs.val wave.val 1
          ≤ spansPrice steps.val output_steps.val joined.val outputs.val wave.val c) ⦄ := by
  have hm64 : U64.max = 2 ^ 64 - 1 := by simp [U64.max_eq]
  have h1u : (1#u32 : Std.U32).val = 1 := rfl
  have hs32 : steps.val < 2 ^ 32 := by scalar_tac
  have he32 : output_steps.val < 2 ^ 32 := by scalar_tac
  unfold work.split_parts_at_most
  have hcap_spec :
      (if max_parts < steps then ok max_parts else ok steps) ⦃ cap =>
        cap.val = min steps.val max_parts.val ⦄ := by
    by_cases hlt : max_parts < steps
    · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
    · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
  apply WP.spec_bind hcap_spec
  intro cap hcap
  split
  · rename_i h
    have hw : wave.val = 0 := by simp [h]
    simp only [WP.spec_ok]
    exact ⟨by decide, by omega, fun h => absurd rfl h, fun _ h => absurd hw h⟩
  rename_i hw
  have hw1 : 1 ≤ wave.val := by scalar_tac
  split
  · rename_i h
    have hc : cap.val < 2 := by scalar_tac
    simp only [WP.spec_ok]
    exact ⟨by decide, by omega, fun h => absurd rfl h, fun _ _ c h1 h2 => by omega⟩
  rename_i hc
  have hc2 : 2 ≤ cap.val := by scalar_tac
  have hwave : ((UScalar.hcast .I64 wave : Std.I64) : ℤ) = wave.val := by
    simpa [lift, WP.spec_ok] using UScalar.hcast_inBounds_spec .I64 wave (by scalar_tac)
  have h1 : (UScalar.cast .U64 steps).val = steps.val := U32.cast_U64_val_eq steps
  have h2 : (UScalar.cast .U64 output_steps).val = output_steps.val := U32.cast_U64_val_eq output_steps
  have h3 : (UScalar.cast .U64 joined).val = joined.val := U32.cast_U64_val_eq joined
  have h4 : (UScalar.cast .U64 cap).val = cap.val := U32.cast_U64_val_eq cap
  have h2u : (2#u64 : Std.U64).val = 2 := rfl
  have hfit : (UScalar.cast .U64 steps).val + (UScalar.cast .U64 output_steps).val
      + max (max (2#u64 : Std.U64).val 1) (UScalar.cast .U64 cap).val ≤ U64.max := by
    rw [h1, h2, h4, h2u, hm64]; omega
  unfold core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN
  simp only [lift, bind_ok, nz64_get_eq]
  step as ⟨wave_size, hwave_size⟩
  have hws : wave_size.val.val = wave.val := by rw [hwave] at hwave_size; omega
  apply WP.spec_bind (waved_spans_bounded_spec _ _ _ outputs wave_size 2#u64 _ hfit)
  rintro parts ⟨hlo, hhi, hleast, _⟩
  apply WP.spec_bind (spans_price_spec _ _ _ outputs wave_size parts (by omega))
  intro split hsplit
  apply WP.spec_bind (spans_price_spec _ _ _ outputs wave_size _ (by rw [h1, hm64]; simp; omega))
  intro whole hwhole
  rw [h1, h2, h3, hws] at hsplit hleast
  rw [h1, hws] at hwhole
  rw [h4] at hhi
  rw [h2u] at hlo hhi hleast
  replace hwhole : wide whole = spansPrice steps.val 0 0 outputs.val wave.val 1 := by simpa using hwhole
  have hp2 : 2 ≤ parts.val.val := by omega
  have hpc : parts.val.val ≤ cap.val := by omega
  step as ⟨b, hb⟩
  cases b
  · have hnot : ¬ wide split < wide whole := by simpa using hb
    simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    refine ⟨by decide, by omega, fun h => absurd rfl h, fun _ _ c hc1 hc2 => ?_⟩
    have := hleast c (by omega) (by omega)
    omega
  · have hless : wide split < wide whole := by simpa using hb
    rw [ite_eq_left rfl]
    refine (WP.spec_ok _).mpr ?_
    have hp32 : parts.val.val < 2 ^ 32 := by omega
    have hcast : (UScalar.cast .U32 parts.val).val = parts.val.val :=
      UScalar.cast_val_mod_pow_of_inBounds_eq .U32 parts.val (by simpa using hp32)
    rw [hcast]
    refine ⟨by omega, by omega, fun _ => ⟨by omega, fun c hc1 hc2 => hleast c (by omega) (by omega)⟩,
      fun h => by omega⟩

/-- `split_parts(outputs, steps, output_steps, joined, wave)` never fails. It takes parts only where they are faster than
whole outputs, whose own writing does not count, and then as many as take the least time of two to `steps`. It leaves
outputs whole only where no parts are faster. -/
@[step]
theorem split_parts_spec (outputs : Std.U64) (steps output_steps joined wave : Std.U32) :
    work.split_parts outputs steps output_steps joined wave ⦃ r =>
      1 ≤ r.val ∧ r.val ≤ max 1 steps.val ∧
      (r.val ≠ 1 →
        spansPrice steps.val output_steps.val joined.val outputs.val wave.val r.val
            < spansPrice steps.val 0 0 outputs.val wave.val 1 ∧
          ∀ c, 2 ≤ c → c ≤ steps.val →
            spansPrice steps.val output_steps.val joined.val outputs.val wave.val r.val
              ≤ spansPrice steps.val output_steps.val joined.val outputs.val wave.val c) ∧
      (r.val = 1 → wave.val ≠ 0 → ∀ c, 2 ≤ c → c ≤ steps.val →
        spansPrice steps.val 0 0 outputs.val wave.val 1
          ≤ spansPrice steps.val output_steps.val joined.val outputs.val wave.val c) ⦄ := by
  unfold work.split_parts
  simpa only [min_self] using split_parts_at_most_spec outputs steps output_steps joined wave steps

/-- `SETMAXNREG.below(registers)`: the multiple of 8 at or below `registers` (truncating toward zero),
at most 256, and never fails. -/
theorem setmaxnreg_below_spec (registers : Std.I64) :
    catalog.RegisterRaises.below catalog.SETMAXNREG registers
      ⦃ v => (v.val : ℤ) = Int.tdiv (min registers.val 256) 8 * 8 ⦄ := by
  unfold catalog.RegisterRaises.below catalog.SETMAXNREG
  have hr := i64_bounds registers
  split <;> rename_i hlt
  · have hlt' : registers.val < 256 := by scalar_tac
    have hdm := Int.mul_tdiv_add_tmod registers.val 8
    have hmod := tmod_bounds registers.val 8 (by decide)
    have h8 : ((8#i64 : Std.I64) : ℤ) = 8 := by simp
    have hmin : I64.min = -2 ^ 63 := by simp [I64.min_eq]
    have hmax : I64.max = 2 ^ 63 - 1 := by simp [I64.max_eq]
    step*
    rw [v_post, i_post, min_eq_left (by omega)]
  · have hlt' : ¬ registers.val < 256 := by scalar_tac
    step*

end Rime.Facts
