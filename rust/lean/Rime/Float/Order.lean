import Rime.Float.Lemmas

/-!
# The order of the IEEE 754 model, and rounding's monotonicity

A datum that is not NaN denotes an extended rational (`ext`): `toRat` where finite, `⊥`/`⊤` where
infinite. The model's `<` and `≤` are the order of those values, and rounding to nearest, ties to
even, is monotone: a larger exact result never rounds to a smaller datum. Pricing's non-negativity
and monotonicity rest on these.
-/

namespace Aeneas.Std.IEEEFloat

variable {f : FloatFormat}

/-! ## Rounding to the nearest natural number, ties to even -/

theorem floor_le_rne (q : ℚ) : ⌊q⌋₊ ≤ rne q := by
  simp only [rne]
  split_ifs <;> omega

theorem rne_le_floor_succ (q : ℚ) : rne q ≤ ⌊q⌋₊ + 1 := by
  simp only [rne]
  split_ifs <;> omega

/-- `rne` is monotone on the nonnegative rationals. -/
theorem rne_mono {p q : ℚ} (hp : 0 ≤ p) (h : p ≤ q) : rne p ≤ rne q := by
  have hq : 0 ≤ q := le_trans hp h
  have hfl : ⌊p⌋₊ ≤ ⌊q⌋₊ := Nat.floor_le_floor h
  rcases Nat.lt_or_eq_of_le hfl with hlt | heq
  · exact le_trans (rne_le_floor_succ p) (le_trans hlt (floor_le_rne q))
  · have hpf := Nat.floor_le hp
    have hqf := Nat.floor_le hq
    simp only [rne, heq]
    have : p - ⌊q⌋₊ ≤ q - ⌊q⌋₊ := by linarith
    split_ifs <;> first | omega | (exfalso; linarith)

/-- A rational below a natural number rounds to at most it. -/
theorem rne_le_of_lt {q : ℚ} {k : ℕ} (hq : 0 ≤ q) (h : q < k) : rne q ≤ k := by
  have : ⌊q⌋₊ < k := (Nat.floor_lt hq).2 h
  exact le_trans (rne_le_floor_succ q) this

/-- A rational at least a natural number rounds to at least it. -/
theorem le_rne_of_le {q : ℚ} {k : ℕ} (h : (k : ℚ) ≤ q) : k ≤ rne q :=
  le_trans (Nat.le_floor h) (floor_le_rne q)

/-! ## The binade of a magnitude -/

theorem quantum_mono {a b : ℚ} (ha : 0 < a) (h : a ≤ b) : quantum f a ≤ quantum f b := by
  unfold quantum
  have := Int.log_mono_right (b := 2) ha h
  omega

theorem two_pow_mul_zpow (n : ℕ) (q : ℤ) : (2 : ℚ) ^ n * 2 ^ q = 2 ^ (q + n) := by
  rw [← zpow_natCast, ← zpow_add₀ two_ne_zero, add_comm]

/-- A magnitude lies below the top of its binade: `a < 2^(quantum + m + 1)`. -/
theorem lt_two_pow_quantum (a : ℚ) : a < (2 : ℚ) ^ (quantum f a + f.m + 1) := by
  have h := Int.lt_zpow_succ_log_self (b := 2) (by norm_num) a
  have hq : Int.log 2 a + 1 ≤ quantum f a + f.m + 1 := by unfold quantum; omega
  exact lt_of_lt_of_le (by exact_mod_cast h) (zpow_le_zpow_right₀ (by norm_num) hq)

/-- Above the subnormals, a magnitude fills its binade: `2^(quantum + m) ≤ a`. -/
theorem two_pow_quantum_le {a : ℚ} (ha : 0 < a) (hn : f.qmin < quantum f a) :
    (2 : ℚ) ^ (quantum f a + f.m) ≤ a := by
  have hq : quantum f a = Int.log 2 a - f.m := by unfold quantum at hn ⊢; omega
  rw [hq, sub_add_cancel]
  exact_mod_cast Int.zpow_log_le_self (b := 2) (by norm_num) ha

/-- The significand a magnitude rounds to: at most `2^(m+1)`. -/
theorem rne_scaled_le {a : ℚ} (ha : 0 < a) :
    rne (a / 2 ^ quantum f a) ≤ 2 ^ (f.m + 1) := by
  apply rne_le_of_lt (div_nonneg ha.le (zpow_nonneg (by norm_num) _))
  rw [div_lt_iff₀ (zpow_pos (by norm_num) _)]
  have := lt_two_pow_quantum (f := f) a
  push_cast
  rw [two_pow_mul_zpow]
  simpa only [Nat.cast_add, Nat.cast_one, add_assoc] using this

/-- Above the subnormals, a magnitude's significand is at least `2^m`. -/
theorem two_pow_le_rne_scaled {a : ℚ} (ha : 0 < a) (hn : f.qmin < quantum f a) :
    2 ^ f.m ≤ rne (a / 2 ^ quantum f a) := by
  apply le_rne_of_le
  rw [le_div_iff₀ (zpow_pos (by norm_num) _)]
  push_cast
  rw [two_pow_mul_zpow]
  exact two_pow_quantum_le (f := f) ha hn

/-- The unbounded rounding of a magnitude: its significand at its quantum. -/
def rounded (f : FloatFormat) (a : ℚ) : ℚ := (rne (a / 2 ^ quantum f a) : ℚ) * 2 ^ quantum f a

theorem rounded_nonneg (a : ℚ) : 0 ≤ rounded f a :=
  mul_nonneg (Nat.cast_nonneg _) (zpow_nonneg (by norm_num) _)

/-- Unbounded rounding is monotone on the positive magnitudes. -/
theorem rounded_mono {a b : ℚ} (ha : 0 < a) (h : a ≤ b) : rounded f a ≤ rounded f b := by
  have hb : 0 < b := lt_of_lt_of_le ha h
  have hq := quantum_mono (f := f) ha h
  rcases Int.lt_or_eq_of_le hq with hlt | heq
  · -- a's rounding stays within its binade's top, which b's binade starts at or above
    have hbn : f.qmin < quantum f b := by
      have : f.qmin ≤ quantum f a := by unfold quantum; omega
      omega
    have h1 : rounded f a ≤ (2 : ℚ) ^ (quantum f a + f.m + 1) := by
      have hc : (rne (a / 2 ^ quantum f a) : ℚ) ≤ (2 : ℚ) ^ (f.m + 1) := by
        exact_mod_cast rne_scaled_le (f := f) ha
      calc rounded f a ≤ (2 : ℚ) ^ (f.m + 1) * 2 ^ quantum f a :=
            mul_le_mul_of_nonneg_right hc (zpow_nonneg (by norm_num) _)
        _ = (2 : ℚ) ^ (quantum f a + f.m + 1) := by
            rw [two_pow_mul_zpow]; push_cast; ring_nf
    have h2 : (2 : ℚ) ^ (quantum f b + f.m) ≤ rounded f b := by
      have hc : (2 : ℚ) ^ f.m ≤ (rne (b / 2 ^ quantum f b) : ℚ) := by
        exact_mod_cast two_pow_le_rne_scaled (f := f) hb hbn
      calc (2 : ℚ) ^ (quantum f b + f.m) = (2 : ℚ) ^ f.m * 2 ^ quantum f b :=
            (two_pow_mul_zpow _ _).symm
        _ ≤ rounded f b := mul_le_mul_of_nonneg_right hc (zpow_nonneg (by norm_num) _)
    have h3 : (2 : ℚ) ^ (quantum f a + f.m + 1) ≤ (2 : ℚ) ^ (quantum f b + f.m) :=
      zpow_le_zpow_right₀ (by norm_num) (by omega)
    linarith
  · have hs : a / 2 ^ quantum f b ≤ b / 2 ^ quantum f b :=
      div_le_div_of_nonneg_right h (zpow_nonneg (by norm_num) _)
    have hr := rne_mono (div_nonneg ha.le (zpow_nonneg (by norm_num) (quantum f b))) hs
    unfold rounded
    rw [heq]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast hr) (zpow_nonneg (by norm_num) _)

/-! ## A count is a nonzero datum -/

/-- A magnitude of at least one rounds to a significand of at least one: its quantum is at most its
binade's, `2^quantum ≤ a`. -/
theorem one_le_rne_scaled {a : ℚ} (ha : 1 ≤ a) (hq : f.qmin ≤ 0) : 1 ≤ rne (a / 2 ^ quantum f a) := by
  have hpos : (0 : ℚ) < a := by linarith
  apply le_rne_of_le
  rw [Nat.cast_one, le_div_iff₀ (zpow_pos (by norm_num) _), one_mul]
  have hlog : 0 ≤ Int.log 2 a := by rw [Int.log_of_one_le_right 2 ha]; positivity
  have hle : quantum f a ≤ Int.log 2 a := by unfold quantum; omega
  exact le_trans (zpow_le_zpow_right₀ (by norm_num) hle) (by exact_mod_cast Int.zpow_log_le_self (b := 2) (by norm_num) hpos)

theorem isZero_of_expField {x : IEEEFloat f} (h : x.expField ≠ 0) : x.isZero = false := by
  simp [isZero, h]

theorem isZero_of_fracField {x : IEEEFloat f} (h : x.fracField ≠ 0) : x.isZero = false := by
  simp [isZero, h]

/-- Assembling a nonzero significand never yields a zero. -/
theorem encode_isZero (s : Bool) {m : ℕ} (hm : m ≠ 0) (hm1 : m ≤ 2 ^ (f.m + 1)) (q : ℤ)
    (hq : f.qmin ≤ q) (htop : 0 < f.top) : (encode s m q : IEEEFloat f).isZero = false := by
  have hpos := Nat.two_pow_pos f.m
  have hpow : 2 ^ (f.m + 1) = 2 * 2 ^ f.m := by rw [Nat.pow_succ]; ring
  have htopE : f.top < 2 ^ f.e := by
    unfold FloatFormat.top; have := Nat.two_pow_pos f.e; omega
  unfold encode
  simp only [hm, ↓reduceIte]
  have hm' : (if m = 2 ^ (f.m + 1) then 2 ^ f.m else m) ≠ 0 ∧
      (if m = 2 ^ (f.m + 1) then 2 ^ f.m else m) < 2 ^ (f.m + 1) := by
    split <;> omega
  have hq' : f.qmin ≤ (if m = 2 ^ (f.m + 1) then q + 1 else q) := by split <;> omega
  generalize (if m = 2 ^ (f.m + 1) then 2 ^ f.m else m) = m' at hm' ⊢
  generalize (if m = 2 ^ (f.m + 1) then q + 1 else q) = q' at hq' ⊢
  by_cases hsub : m' < 2 ^ f.m
  · simp only [hsub, ↓reduceIte]
    apply isZero_of_fracField
    rw [ofFields_fracField, Nat.mod_eq_of_lt hsub]
    exact hm'.1
  · simp only [hsub, ↓reduceIte]
    by_cases hinf : (f.top : ℤ) ≤ q' - f.qmin + 1
    · simp only [hinf, ↓reduceIte]
      apply isZero_of_expField
      simp only [inf, ofFields_expField]
      rw [Nat.mod_eq_of_lt htopE]
      omega
    · simp only [hinf, ↓reduceIte]
      apply isZero_of_expField
      rw [ofFields_expField, Nat.mod_eq_of_lt (by omega)]
      omega

/-- A rational of at least one rounds to a datum that is not zero. -/
theorem round_isZero_of_one_le {q : ℚ} (hq : 1 ≤ q) (hmin : f.qmin ≤ 0) (htop : 0 < f.top) (z : Bool) :
    (round q z : IEEEFloat f).isZero = false := by
  have hpos : (0 : ℚ) < q := by linarith
  unfold round
  simp only [hpos.ne', ↓reduceIte, abs_of_pos hpos]
  exact encode_isZero _ (Nat.one_le_iff_ne_zero.mp (one_le_rne_scaled hq hmin))
    (rne_scaled_le hpos) _ (by unfold quantum; omega) htop

/-- A nonzero unsigned count is a nonzero `f64`. -/
theorem ofUScalar_isZero {ty : UScalarTy} (x : UScalar ty) (h : x.val ≠ 0) :
    (ofUScalar binary64 x).isZero = false := by
  unfold ofUScalar ofInt
  exact round_isZero_of_one_le (by exact_mod_cast Nat.one_le_iff_ne_zero.mpr h) (by decide) (by decide) _

/-! ## Zeros, and the data above them -/

theorem toRat_of_isZero {x : IEEEFloat f} (h : x.isZero = true) : x.toRat = 0 := by
  simp only [isZero, Bool.and_eq_true, beq_iff_eq] at h
  simp [toRat, mant, h.1, h.2]

theorem isNaN_of_isZero {x : IEEEFloat f} (h : x.isZero = true) : x.isNaN = false := by
  simp only [isZero, Bool.and_eq_true, beq_iff_eq] at h
  simp [isNaN, h.2]

theorem isInf_of_isZero {x : IEEEFloat f} (htop : 0 < f.top) (h : x.isZero = true) :
    x.isInf = false := by
  simp only [isZero, Bool.and_eq_true, beq_iff_eq] at h
  simp only [isInf, h.1, Bool.and_eq_false_iff, beq_eq_false_iff_ne]
  left; omega

/-- Nothing is above a zero but a datum that is not one. -/
theorem isZero_of_zero_lt {z x : IEEEFloat f} (htop : 0 < f.top) (hz : z.isZero = true)
    (h : z < x) : x.isZero = false := by
  cases hx : x.isZero
  · rfl
  · have h' : z.lt x = true := h
    simp [lt, isNaN_of_isZero hz, isNaN_of_isZero hx, isInf_of_isZero htop hz,
      isInf_of_isZero htop hx, toRat_of_isZero hz, toRat_of_isZero hx] at h'

/-- A datum unequal to a zero is not one. -/
theorem isZero_of_bne {z x : IEEEFloat f} (htop : 0 < f.top) (hz : z.isZero = true)
    (h : (x != z) = true) : x.isZero = false := by
  cases hx : x.isZero
  · rfl
  · have h' : (!(eq x z)) = true := h
    simp [eq, le, lt, isNaN_of_isZero hz, isNaN_of_isZero hx, isInf_of_isZero htop hz,
      isInf_of_isZero htop hx, toRat_of_isZero hz, toRat_of_isZero hx] at h'

theorem mant_pos {x : IEEEFloat f} (h : x.isZero = false) : 0 < x.mant := by
  simp only [isZero, Bool.and_eq_false_iff, beq_eq_false_iff_ne] at h
  unfold mant
  split
  · omega
  · have := Nat.two_pow_pos f.m; omega

/-- A positive datum is above every zero. -/
theorem zero_lt_of_sign {z x : IEEEFloat f} (htop : 0 < f.top) (hz : z.isZero = true)
    (hn : x.isNaN = false) (hx : x.isZero = false) (hs : x.sign = false) : z < x := by
  show z.lt x = true
  have hm : (0 : ℚ) < x.mant := by exact_mod_cast mant_pos hx
  have hpos : (0 : ℚ) < x.toRat := by
    simp only [toRat, hs, Bool.false_eq_true, ↓reduceIte, one_mul]
    exact mul_pos hm (zpow_pos (by norm_num) _)
  unfold lt
  simp only [isNaN_of_isZero hz, hn, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
    isInf_of_isZero htop hz, toRat_of_isZero hz, hs, Bool.not_false]
  split <;> simp [hpos]

/-- Every datum `encode` assembles is `ofFields` of its sign. -/
theorem encode_fields (s : Bool) (m : ℕ) (q : ℤ) :
    ∃ e t, (encode s m q : IEEEFloat f) = ofFields s e t := by
  unfold encode zero inf
  dsimp only
  split_ifs <;> exact ⟨_, _, rfl⟩

/-- `encode` assembles no NaN. -/
theorem encode_isNaN (s : Bool) {m : ℕ} (hm1 : m ≤ 2 ^ (f.m + 1)) (q : ℤ) (hq : f.qmin ≤ q)
    (htop : 0 < f.top) : (encode s m q : IEEEFloat f).isNaN = false := by
  have hpos := Nat.two_pow_pos f.m
  have hpow : 2 ^ (f.m + 1) = 2 * 2 ^ f.m := by rw [Nat.pow_succ]; ring
  have htopE : f.top < 2 ^ f.e := by
    unfold FloatFormat.top; have := Nat.two_pow_pos f.e; omega
  unfold encode
  by_cases hm : m = 0
  · simp only [hm, ↓reduceIte, zero, isNaN, ofFields_fracField, Nat.zero_mod, bne_self_eq_false,
      Bool.and_false]
  simp only [hm, ↓reduceIte]
  have hm' : (if m = 2 ^ (f.m + 1) then 2 ^ f.m else m) < 2 ^ (f.m + 1) := by split <;> omega
  have hq' : f.qmin ≤ (if m = 2 ^ (f.m + 1) then q + 1 else q) := by split <;> omega
  generalize (if m = 2 ^ (f.m + 1) then 2 ^ f.m else m) = m' at hm' ⊢
  generalize (if m = 2 ^ (f.m + 1) then q + 1 else q) = q' at hq' ⊢
  by_cases hsub : m' < 2 ^ f.m
  · simp only [hsub, ↓reduceIte, isNaN, ofFields_expField, Nat.zero_mod, Bool.and_eq_false_iff,
      beq_eq_false_iff_ne]
    left; omega
  · simp only [hsub, ↓reduceIte]
    by_cases hinf : (f.top : ℤ) ≤ q' - f.qmin + 1
    · simp only [hinf, ↓reduceIte, inf, isNaN, ofFields_fracField, Nat.zero_mod,
        bne_self_eq_false, Bool.and_false]
    · simp only [hinf, ↓reduceIte, isNaN, ofFields_expField, Bool.and_eq_false_iff,
        beq_eq_false_iff_ne]
      left
      rw [Nat.mod_eq_of_lt (by omega)]
      omega

/-- Rounding makes no NaN. -/
theorem round_isNaN (q : ℚ) (z : Bool) (htop : 0 < f.top) :
    (round q z : IEEEFloat f).isNaN = false := by
  unfold round
  split_ifs with hq
  · simp only [zero, isNaN, ofFields_fracField, Nat.zero_mod, bne_self_eq_false, Bool.and_false]
  · exact encode_isNaN _ (rne_scaled_le (abs_pos.mpr hq)) _
      (by unfold quantum; exact le_max_right _ _) htop

/-- A sum with a finite addend is NaN only where the other addend is: an infinite one passes
through, and finite ones round. -/
theorem add_isNaN_of_finite {x y : IEEEFloat f} (htop : 0 < f.top) (hx : x.isNaN = false)
    (hy : y.isFinite = true) : (add x y).isNaN = false := by
  simp only [isFinite, bne_iff_ne, ne_eq] at hy
  have hyN : y.isNaN = false := by simp [isNaN, hy]
  have hyI : y.isInf = false := by simp [isInf, hy]
  unfold add
  simp only [hx, hyN, hyI, Bool.or_self, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
  split_ifs
  · exact hx
  · simp only [zero, isNaN, ofFields_fracField, Nat.zero_mod, bne_self_eq_false, Bool.and_false]
  · exact round_isNaN _ _ htop

/-- A nonzero unsigned count is a positive `f64`, above every zero. -/
theorem zero_lt_ofUScalar {ty : UScalarTy} {z : F64} (hz : z.isZero = true) (x : UScalar ty)
    (h : x.val ≠ 0) : z < ofUScalar binary64 x := by
  have hq : (1 : ℚ) ≤ ((x.val : ℤ) : ℚ) := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr h
  have hpos : (0 : ℚ) < ((x.val : ℤ) : ℚ) := by linarith
  have hround : ofUScalar binary64 x =
      encode false (rne (((x.val : ℤ) : ℚ) / 2 ^ quantum binary64 ((x.val : ℤ) : ℚ)))
        (quantum binary64 ((x.val : ℤ) : ℚ)) := by
    simp only [ofUScalar, ofInt, round, hpos.ne', ↓reduceIte, abs_of_pos hpos,
      decide_eq_false (not_lt.mpr hpos.le)]
  apply zero_lt_of_sign (by decide) hz
  · rw [hround]
    exact encode_isNaN _ (rne_scaled_le hpos) _ (by unfold quantum; omega) (by decide)
  · exact ofUScalar_isZero x h
  · obtain ⟨e, t, he⟩ := encode_fields (f := binary64) false
      (rne (((x.val : ℤ) : ℚ) / 2 ^ quantum binary64 ((x.val : ℤ) : ℚ)))
      (quantum binary64 ((x.val : ℤ) : ℚ))
    rw [hround, he, ofFields_sign]

end Aeneas.Std.IEEEFloat
