import Rime.Float.Model

/-!
# Facts of the IEEE 754 model

The fields of an assembled datum, the classes and values they give, and the rounding of exact
results: what pricing proofs over Rust `f64` code rest on.
-/

namespace Aeneas.Std.IEEEFloat

variable {f : FloatFormat}

theorem two_pow_width (f : FloatFormat) : (2 : ℕ) ^ f.width = 2 * 2 ^ (f.e + f.m) := by
  simp only [FloatFormat.width, Nat.pow_succ]
  ring

/-- The fields packed below the sign bit. -/
theorem fields_lt (e t : ℕ) : e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m < 2 ^ (f.e + f.m) := by
  have he := Nat.mod_lt e (Nat.two_pow_pos f.e)
  have ht := Nat.mod_lt t (Nat.two_pow_pos f.m)
  calc e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m < e % 2 ^ f.e * 2 ^ f.m + 2 ^ f.m := by omega
    _ = (e % 2 ^ f.e + 1) * 2 ^ f.m := by ring
    _ ≤ 2 ^ f.e * 2 ^ f.m := Nat.mul_le_mul_right _ (by omega)
    _ = 2 ^ (f.e + f.m) := (Nat.pow_add 2 f.e f.m).symm

theorem ofFields_toNat (s : Bool) (e t : ℕ) :
    (ofFields s e t : IEEEFloat f).repr.toNat
      = (if s then 2 ^ (f.e + f.m) else 0) + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m := by
  have hf := fields_lt (f := f) e t
  have hw := two_pow_width f
  simp only [ofFields, BitVec.toNat_ofNat]
  apply Nat.mod_eq_of_lt
  split <;> omega

theorem ofFields_fracField (s : Bool) (e t : ℕ) : (ofFields s e t : IEEEFloat f).fracField = t % 2 ^ f.m := by
  have hp : 2 ^ (f.e + f.m) = 2 ^ f.e * 2 ^ f.m := Nat.pow_add 2 f.e f.m
  simp only [fracField, ofFields_toNat]
  split
  · rw [hp, show 2 ^ f.e * 2 ^ f.m + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m
        = t % 2 ^ f.m + (2 ^ f.e + e % 2 ^ f.e) * 2 ^ f.m by ring, Nat.add_mul_mod_self_right,
      Nat.mod_mod]
  · rw [show 0 + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m = t % 2 ^ f.m + e % 2 ^ f.e * 2 ^ f.m by ring,
      Nat.add_mul_mod_self_right, Nat.mod_mod]

theorem ofFields_expField (s : Bool) (e t : ℕ) : (ofFields s e t : IEEEFloat f).expField = e % 2 ^ f.e := by
  have hp : 2 ^ (f.e + f.m) = 2 ^ f.e * 2 ^ f.m := Nat.pow_add 2 f.e f.m
  have hpos := Nat.two_pow_pos f.m
  have ht := Nat.mod_lt t hpos
  simp only [expField, ofFields_toNat]
  split
  · rw [hp, show 2 ^ f.e * 2 ^ f.m + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m
        = t % 2 ^ f.m + (2 ^ f.e + e % 2 ^ f.e) * 2 ^ f.m by ring,
      Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt ht, Nat.zero_add,
      Nat.add_mod_left, Nat.mod_mod]
  · rw [show 0 + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m = t % 2 ^ f.m + e % 2 ^ f.e * 2 ^ f.m by ring,
      Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt ht, Nat.zero_add, Nat.mod_mod]

theorem ofFields_sign (s : Bool) (e t : ℕ) : (ofFields s e t : IEEEFloat f).sign = s := by
  have hf := fields_lt (f := f) e t
  cases s <;> simp only [sign, ofFields_toNat] <;> simp <;> omega

instance : DecidableEq (IEEEFloat f) := fun x y =>
  if h : x.repr = y.repr then isTrue (by cases x; cases y; simp_all)
  else isFalse (by intro e; exact h (congrArg IEEEFloat.repr e))

theorem eq_of_repr {x y : IEEEFloat f} (h : x.repr = y.repr) : x = y := by
  cases x; cases y; simp_all

/-- Every datum is the one its fields assemble. -/
theorem ofFields_fields (x : IEEEFloat f) : ofFields x.sign x.expField x.fracField = x := by
  obtain ⟨b⟩ := x
  have hb := b.isLt
  rw [two_pow_width] at hb
  have hp : 2 ^ (f.e + f.m) = 2 ^ f.e * 2 ^ f.m := Nat.pow_add 2 f.e f.m
  apply eq_of_repr
  apply BitVec.eq_of_toNat_eq
  rw [ofFields_toNat]
  simp only [sign, expField, fracField, Nat.mod_mod]
  have hdm := Nat.div_add_mod b.toNat (2 ^ f.m)
  have hq := Nat.div_add_mod (b.toNat / 2 ^ f.m) (2 ^ f.e)
  have hq' : b.toNat / 2 ^ f.m / 2 ^ f.e = if 2 ^ (f.e + f.m) ≤ b.toNat then 1 else 0 := by
    rw [Nat.div_div_eq_div_mul, ← Nat.pow_add, Nat.add_comm f.m f.e]
    split
    · apply Nat.div_eq_of_lt_le <;> omega
    · exact Nat.div_eq_of_lt (by omega)
  rw [hq'] at hq
  generalize b.toNat / 2 ^ f.m % 2 ^ f.e = E at hq ⊢
  generalize b.toNat % 2 ^ f.m = T at hdm ⊢
  generalize b.toNat / 2 ^ f.m = Q at hq hdm ⊢
  by_cases hs : 2 ^ (f.e + f.m) ≤ b.toNat
  · simp only [hs, decide_true, ↓reduceIte] at hq ⊢
    rw [hp, ← hdm, ← hq]
    ring
  · simp only [hs, decide_false, Bool.false_eq_true, ↓reduceIte] at hq ⊢
    rw [← hdm, ← hq]
    ring

/-- Two NaNs are one datum: no modelled operation reads a NaN's sign or payload. -/
theorem nan_payloads_are_one_class :
    F64.ofBits 0x7ff8000000000001#64 = F64.ofBits 0xfff0000000000001#64 := by
  decide

/-- The two zeros are two data, and division tells them apart: why Rust's `max` and `min`, which
may return either zero of a tie, are not modelled as functions. -/
theorem zero_signs_are_observed :
    (zero false : F64) ≠ zero true ∧
      div (F64.ofBits 0x3ff0000000000000#64) (zero false) = inf false ∧
      div (F64.ofBits 0x3ff0000000000000#64) (zero true) = inf true := by
  decide

end Aeneas.Std.IEEEFloat
