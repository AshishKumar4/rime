import Rime.Float.Lemmas
import Rime.Float.Order
import Rime.Canon.Slices

/-!
# Rounding a count of `2^-1074`

A magnitude `M` counts the least subnormal `2^-1074`. Its nearest `f64`, ties to even, is what
`ExactSum::finish` assembles from `M`'s bits (`round_count`): below `2^53` the count is itself the
datum's pattern below the sign bit; from there `M`'s top 53 bits at `shift` are the significand,
rounded up where the bit below them is set and either a bit under that is or the significand is
odd, the biased exponent `shift + 1` carrying a significand rounded up to `2^53`, and overflowing
to infinity from 2047.
-/

open Aeneas Aeneas.Std
open Rime.Canon (if_pos' if_neg')

namespace Rime.Facts

/-- The `f64` whose pattern is `n` below the sign bit `neg`, as `f64::from_bits` reads it. -/
def bitsOf (neg : Bool) (n : ℕ) : F64 :=
  IEEEFloat.ofRepr (BitVec.ofNat 64 ((if neg then 2 ^ 63 else 0) + n))

theorem fm64 : binary64.m = 52 := rfl
theorem qmin64 : binary64.qmin = -1074 := by decide
theorem top64' : binary64.top = 2047 := by decide

/-- A datum that is not a NaN is the class of its pattern. -/
theorem ofRepr_repr (x : F64) (h : x.isNaN = false) : IEEEFloat.ofRepr x.repr = x := by
  cases x with
  | mk r => simp only [IEEEFloat.ofRepr, h, Bool.false_eq_true, ↓reduceIte]

/-- A pattern of fields below the sign bit, a biased exponent below 2047 or a zero fraction, is
the datum they assemble. -/
theorem bitsOf_fields (neg : Bool) {e t : ℕ} (he : e ≤ 2047) (ht : t < 2 ^ 52)
    (hnan : e < 2047 ∨ t = 0) : bitsOf neg (e * 2 ^ 52 + t) = IEEEFloat.ofFields neg e t := by
  have hE : (IEEEFloat.ofFields neg e t : F64).expField = e := by
    rw [IEEEFloat.ofFields_expField]
    exact Nat.mod_eq_of_lt (show e < 2048 by omega)
  have hT : (IEEEFloat.ofFields neg e t : F64).fracField = t := by
    rw [IEEEFloat.ofFields_fracField]
    exact Nat.mod_eq_of_lt ht
  have hn : (IEEEFloat.ofFields neg e t : F64).isNaN = false := by
    unfold IEEEFloat.isNaN
    rw [hE, hT, top64']
    rcases hnan with h | h
    · simp [Nat.ne_of_lt h]
    · simp [h]
  have hrepr : BitVec.ofNat 64 ((if neg then 2 ^ 63 else 0) + (e * 2 ^ 52 + t)) =
      (IEEEFloat.ofFields neg e t : F64).repr := by
    apply BitVec.eq_of_toNat_eq
    rw [IEEEFloat.ofFields_toNat, BitVec.toNat_ofNat]
    show ((if neg then 2 ^ 63 else 0) + (e * 2 ^ 52 + t)) % 2 ^ 64 =
      (if neg then 2 ^ 63 else 0) + e % 2 ^ 11 * 2 ^ 52 + t % 2 ^ 52
    rw [Nat.mod_eq_of_lt (show e < 2 ^ 11 by omega), Nat.mod_eq_of_lt ht]
    split_ifs <;> omega
  unfold bitsOf
  rw [hrepr, ofRepr_repr _ hn]

/-- An infinity's pattern. -/
theorem bitsOf_inf (neg : Bool) : bitsOf neg (2047 * 2 ^ 52) = IEEEFloat.inf neg := by
  rw [show 2047 * 2 ^ 52 = 2047 * 2 ^ 52 + 0 from rfl,
    bitsOf_fields neg (e := 2047) (t := 0) le_rfl (by omega) (Or.inr rfl), IEEEFloat.inf, top64']

/-- A natural number rounds to itself. -/
theorem rne_nat (n : ℕ) : IEEEFloat.rne (n : ℚ) = n := by
  simp [IEEEFloat.rne]

theorem two_zpow_count (k : ℕ) : ((2 : ℕ) : ℚ) ^ ((k : ℤ) - 1074) * 2 ^ 1074 = 2 ^ k := by
  rw [Nat.cast_ofNat, zpow_sub₀ two_ne_zero, zpow_natCast, zpow_ofNat,
    div_mul_cancel₀ _ (by positivity)]

/-- `M`'s binade: `M · 2^-1074` has `Int.log 2` of `Nat.log 2 M - 1074`. -/
theorem log_count {M : ℕ} (hM : 0 < M) :
    Int.log 2 ((M : ℚ) / 2 ^ 1074) = (Nat.log 2 M : ℤ) - 1074 := by
  have hpos : (0 : ℚ) < (M : ℚ) / 2 ^ 1074 := by positivity
  have hlo : 2 ^ Nat.log 2 M ≤ M := Nat.pow_log_le_self 2 hM.ne'
  have hhi : M < 2 ^ (Nat.log 2 M + 1) := Nat.lt_pow_succ_log_self (by norm_num) M
  apply le_antisymm
  · rw [← Int.lt_add_one_iff, ← Int.lt_zpow_iff_log_lt (b := 2) (by norm_num) hpos,
      div_lt_iff₀ (by positivity),
      show (Nat.log 2 M : ℤ) - 1074 + 1 = ((Nat.log 2 M + 1 : ℕ) : ℤ) - 1074 by push_cast; ring,
      two_zpow_count]
    exact_mod_cast hhi
  · rw [← Int.zpow_le_iff_le_log (b := 2) (by norm_num) hpos, le_div_iff₀ (by positivity),
      two_zpow_count]
    exact_mod_cast hlo

/-- The bits of `M` below `2^(t+1)`: bit `t` and the bits under it. -/
theorem mod_two_pow_split (M t : ℕ) : M % 2 ^ (t + 1) = 2 ^ t * (M / 2 ^ t % 2) + M % 2 ^ t := by
  have h := Nat.div_add_mod (M % (2 ^ t * 2)) (2 ^ t)
  rw [Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod] at h
  rw [pow_succ]
  exact h.symm

/-- `M / 2^(t+1)` rounded to nearest, ties to even: the quotient, plus one where bit `t` is set
and either the quotient is odd or a bit below `t` is set. -/
theorem rne_div_pow (M t : ℕ) :
    IEEEFloat.rne ((M : ℚ) / 2 ^ (t + 1)) = M / 2 ^ (t + 1) +
      (if M / 2 ^ t % 2 = 1 ∧ (M / 2 ^ (t + 1) % 2 = 1 ∨ M % 2 ^ t ≠ 0) then 1 else 0) := by
  have hsplit := mod_two_pow_split M t
  have hb : M / 2 ^ t % 2 < 2 := Nat.mod_lt _ (by norm_num)
  have hlow : M % 2 ^ t < 2 ^ t := Nat.mod_lt _ (by positivity)
  have hpos : (0 : ℚ) < 2 ^ (t + 1) := by positivity
  set n := M / 2 ^ (t + 1) with hn
  set r := M % 2 ^ (t + 1) with hr
  set bit := M / 2 ^ t % 2 with hbit
  set low := M % 2 ^ t with hlowdef
  have hrlt : r < 2 ^ (t + 1) := Nat.mod_lt _ (by positivity)
  have hM : (M : ℚ) = 2 ^ (t + 1) * n + r := by
    exact_mod_cast (Nat.div_add_mod M (2 ^ (t + 1))).symm
  have hq : (M : ℚ) / 2 ^ (t + 1) = n + (r : ℚ) / 2 ^ (t + 1) := by
    rw [hM, add_div, mul_div_cancel_left₀ _ hpos.ne']
  have hfr0 : (0 : ℚ) ≤ (r : ℚ) / 2 ^ (t + 1) := by positivity
  have hfr1 : (r : ℚ) / 2 ^ (t + 1) < 1 := by
    rw [div_lt_one hpos]
    exact_mod_cast hrlt
  have hfloor : ⌊(M : ℚ) / 2 ^ (t + 1)⌋₊ = n := by
    rw [hq, Nat.floor_eq_iff (by positivity)]
    constructor <;> linarith
  have hfrac : (M : ℚ) / 2 ^ (t + 1) - n = (r : ℚ) / 2 ^ (t + 1) := by rw [hq]; ring
  have key1 : (r : ℚ) / 2 ^ (t + 1) < 1 / 2 ↔ r < 2 ^ t := by
    rw [div_lt_iff₀ hpos, pow_succ]
    constructor
    · intro h
      have : (r : ℚ) < 2 ^ t := by linarith
      exact_mod_cast this
    · intro h
      have : (r : ℚ) < 2 ^ t := by exact_mod_cast h
      linarith
  have key2 : 1 / 2 < (r : ℚ) / 2 ^ (t + 1) ↔ 2 ^ t < r := by
    rw [lt_div_iff₀ hpos, pow_succ]
    constructor
    · intro h
      have : (2 : ℚ) ^ t < r := by linarith
      exact_mod_cast this
    · intro h
      have : (2 : ℚ) ^ t < r := by exact_mod_cast h
      linarith
  simp only [IEEEFloat.rne, hfloor, hfrac]
  rw [if_congr key1 rfl rfl, if_congr key2 rfl rfl]
  rcases (by omega : bit = 0 ∨ bit = 1) with h0 | h1
  · have hlt : r < 2 ^ t := by rw [hsplit, h0]; omega
    simp [hlt, h0]
  · rw [h1, mul_one] at hsplit
    by_cases hl : low = 0
    · have h1' : ¬ r < 2 ^ t := by omega
      have h2' : ¬ 2 ^ t < r := by omega
      rcases Nat.mod_two_eq_zero_or_one n with he | ho
      · simp [h1', h2', he, h1, hl]
      · simp [h1', h2', ho, h1, hl]
    · have h1' : ¬ r < 2 ^ t := by omega
      have h2' : 2 ^ t < r := by omega
      simp [h1', h2', h1, hl]

/-- The significand `M` rounds to at bit `s` (`0 < s`): its bits from `s` up, rounded to nearest,
ties to even. -/
def roundedAt (M s : ℕ) : ℕ :=
  M / 2 ^ s + (if M / 2 ^ (s - 1) % 2 = 1 ∧ (M / 2 ^ s % 2 = 1 ∨ M % 2 ^ (s - 1) ≠ 0) then 1 else 0)

/-- Rounding the bits of `M < 2^(s + 53)` from `s` up carries at most to `2^53`. -/
theorem roundedAt_le {M s : ℕ} (h : M < 2 ^ (s + 53)) : roundedAt M s ≤ 2 ^ 53 := by
  have : M / 2 ^ s < 2 ^ 53 := Nat.div_lt_of_lt_mul (by rw [← pow_add]; exact h)
  unfold roundedAt
  split <;> omega

/-- Fields below the top biased exponent are the pattern they assemble. -/
theorem ofFields_eq_bitsOf (neg : Bool) {e t n : ℕ} (he : e < 2047) (ht : t < 2 ^ 52)
    (hn : n = e * 2 ^ 52 + t) : IEEEFloat.ofFields neg e t = bitsOf neg n := by
  rw [hn, bitsOf_fields neg he.le ht (Or.inl he)]

/-- `encode` at the subnormals' quantum of a significand below `2^53`: its pattern. -/
theorem encode_sub (neg : Bool) {M : ℕ} (h0 : M ≠ 0) (h : M < 2 ^ 53) :
    (IEEEFloat.encode neg M (-1074) : F64) = bitsOf neg M := by
  unfold IEEEFloat.encode
  rw [fm64, qmin64, top64']
  dsimp only
  split_ifs <;> first
    | omega
    | exact ofFields_eq_bitsOf neg (by omega) (by omega) (by omega)

/-- `encode` at quantum `s - 1074` of a significand in `[2^52, 2^53]`: the pattern `s · 2^52 + m`,
or infinity's from `s = 2046`. -/
theorem encode_norm (neg : Bool) {m s : ℕ} (hlo : 2 ^ 52 ≤ m) (hhi : m ≤ 2 ^ 53) :
    (IEEEFloat.encode neg m ((s : ℤ) - 1074) : F64) =
      if 2046 ≤ s then bitsOf neg (2047 * 2 ^ 52) else bitsOf neg (s * 2 ^ 52 + m) := by
  unfold IEEEFloat.encode
  rw [fm64, qmin64, top64']
  dsimp only
  by_cases hs : 2046 ≤ s
  · rw [if_pos' hs, bitsOf_inf]
    split_ifs <;> first | omega | rfl
  · rw [if_neg' hs]
    split_ifs <;> first
      | omega
      | (rw [show s * 2 ^ 52 + m = 2047 * 2 ^ 52 by omega, bitsOf_inf])
      | exact ofFields_eq_bitsOf neg (by omega) (by omega) (by omega)

/-- The nearest `f64`, ties to even, to the count `±M` of `2^-1074` (`0 < M`): `M`'s pattern below
`2^53`; from there infinity where the shift reaches 2046, and otherwise the pattern of `M`'s top
53 bits rounded at `shift = log₂ M - 52`, a significand carried to `2^53` moving into the exponent
field. -/
theorem round_count (neg : Bool) {M : ℕ} (hM : 0 < M) :
    IEEEFloat.round ((if neg then -(M : ℚ) else M) / 2 ^ 1074) false =
      if M < 2 ^ 53 then bitsOf neg M
      else if 2046 ≤ Nat.log 2 M - 52 then bitsOf neg (2047 * 2 ^ 52)
      else bitsOf neg ((Nat.log 2 M - 52) * 2 ^ 52 + roundedAt M (Nat.log 2 M - 52)) := by
  have hp : (0 : ℚ) < (M : ℚ) / 2 ^ 1074 := by positivity
  have hq0 : (if neg then -(M : ℚ) else M) / 2 ^ 1074 ≠ 0 := by
    cases neg
    · exact hp.ne'
    · show -(M : ℚ) / 2 ^ 1074 ≠ 0
      rw [neg_div]
      exact neg_ne_zero.mpr hp.ne'
  have habs : |(if neg then -(M : ℚ) else M) / 2 ^ 1074| = (M : ℚ) / 2 ^ 1074 := by
    cases neg
    · exact abs_of_pos hp
    · show |-(M : ℚ) / 2 ^ 1074| = _
      rw [neg_div, abs_neg, abs_of_pos hp]
  have hsign : decide ((if neg then -(M : ℚ) else M) / 2 ^ 1074 < 0) = neg := by
    cases neg
    · show decide ((M : ℚ) / 2 ^ 1074 < 0) = false
      exact decide_eq_false (not_lt.mpr hp.le)
    · show decide (-(M : ℚ) / 2 ^ 1074 < 0) = true
      rw [neg_div]
      exact decide_eq_true (neg_neg_iff_pos.mpr hp)
  have hL := log_count hM
  have hlo : 2 ^ Nat.log 2 M ≤ M := Nat.pow_log_le_self 2 hM.ne'
  have hhi : M < 2 ^ (Nat.log 2 M + 1) := Nat.lt_pow_succ_log_self (by norm_num) M
  unfold IEEEFloat.round
  simp only [hq0, ↓reduceIte, habs, hsign]
  unfold IEEEFloat.quantum
  rw [hL, fm64, qmin64]
  by_cases h53 : M < 2 ^ 53
  · have hlog : Nat.log 2 M < 53 := Nat.log_lt_of_lt_pow hM.ne' h53
    rw [max_eq_right (by push_cast; omega), if_pos' h53,
      show (M : ℚ) / 2 ^ 1074 / 2 ^ (-1074 : ℤ) = M by
        rw [zpow_neg, div_inv_eq_mul, zpow_ofNat, div_mul_cancel₀ _ (by positivity)],
      rne_nat]
    exact encode_sub neg hM.ne' h53
  · rw [if_neg' h53]
    have hlog : 53 ≤ Nat.log 2 M := by
      by_contra hc
      have : M < 2 ^ 53 :=
        lt_of_lt_of_le hhi (Nat.pow_le_pow_right (by norm_num) (by omega))
      exact h53 this
    set s := Nat.log 2 M - 52 with hs
    have hsL : Nat.log 2 M = s + 52 := by omega
    rw [max_eq_left (by push_cast; omega),
      show ((Nat.log 2 M : ℤ) - 1074 - ((52 : ℕ) : ℤ)) = (s : ℤ) - 1074 by push_cast; omega]
    have hdiv : (M : ℚ) / 2 ^ 1074 / ((2 : ℚ) ^ ((s : ℤ) - 1074)) = (M : ℚ) / 2 ^ s := by
      rw [zpow_sub₀ two_ne_zero, zpow_natCast, zpow_ofNat]
      field_simp
    have hs1 : s = (s - 1) + 1 := by omega
    have hround : IEEEFloat.rne ((M : ℚ) / 2 ^ s) = roundedAt M s := by
      unfold roundedAt
      conv_lhs => rw [hs1]
      rw [rne_div_pow, ← hs1]
    rw [hdiv, hround]
    have hqlo : 2 ^ 52 ≤ M / 2 ^ s := by
      rw [Nat.le_div_iff_mul_le (by positivity), ← pow_add]
      rw [hsL] at hlo
      rwa [show 52 + s = s + 52 by ring]
    have hqhi : M / 2 ^ s < 2 ^ 53 := by
      rw [Nat.div_lt_iff_lt_mul (by positivity), ← pow_add]
      rw [hsL] at hhi
      rwa [show 53 + s = s + 52 + 1 by ring]
    have hrlo : 2 ^ 52 ≤ roundedAt M s := le_trans hqlo (by unfold roundedAt; omega)
    have hrhi : roundedAt M s ≤ 2 ^ 53 :=
      roundedAt_le (by rw [hsL] at hhi; rwa [show s + 53 = s + 52 + 1 by ring])
    exact encode_norm neg hrlo hrhi

/-! ## Rounding a non-negative rational is monotone -/

/-- The fields of a datum assembled below the top biased exponent. -/
theorem fields64 {e t : ℕ} (he : e < 2047) (ht : t < 2 ^ 52) :
    (IEEEFloat.ofFields false e t : F64).expField = e ∧
      (IEEEFloat.ofFields false e t : F64).fracField = t ∧
      (IEEEFloat.ofFields false e t : F64).sign = false :=
  ⟨by rw [IEEEFloat.ofFields_expField]; exact Nat.mod_eq_of_lt (show e < 2048 by omega),
    by rw [IEEEFloat.ofFields_fracField]; exact Nat.mod_eq_of_lt ht,
    IEEEFloat.ofFields_sign _ _ _⟩

/-- A positive datum below the top biased exponent: neither NaN nor infinite, its value its
significand at its exponent. -/
theorem ofFields_value {e t : ℕ} (he : e < 2047) (ht : t < 2 ^ 52) :
    (IEEEFloat.ofFields false e t : F64).isNaN = false ∧
      (IEEEFloat.ofFields false e t : F64).isInf = false ∧
      (IEEEFloat.ofFields false e t : F64).sign = false ∧
      (IEEEFloat.ofFields false e t : F64).toRat =
        ((if e = 0 then t else t + 2 ^ 52 : ℕ) : ℚ) *
          (2 : ℚ) ^ ((if e = 0 then 1 else (e : ℤ)) - 1075) := by
  obtain ⟨hE, hT, hS⟩ := fields64 he ht
  have hne : e ≠ 2047 := by omega
  refine ⟨?_, ?_, hS, ?_⟩
  · unfold IEEEFloat.isNaN
    rw [hE, top64']
    simp [hne]
  · unfold IEEEFloat.isInf
    rw [hE, top64']
    simp [hne]
  · have hm : (IEEEFloat.ofFields false e t : F64).mant = if e = 0 then t else t + 2 ^ 52 := by
      unfold IEEEFloat.mant
      rw [hE, hT]
    have hx : (IEEEFloat.ofFields false e t : F64).expo =
        (if e = 0 then 1 else (e : ℤ)) - 1075 := by
      unfold IEEEFloat.expo
      rw [hE, qmin64]
      split <;> ring
    unfold IEEEFloat.toRat
    rw [hS, hm, hx, if_neg' Bool.false_ne_true, one_mul]

theorem zpow_lt_top {m : ℕ} {q : ℤ} (k : ℕ) (hm : m < 2 ^ k) (hq : q + k ≤ 1024) :
    (m : ℚ) * 2 ^ q < 2 ^ (1024 : ℤ) := by
  calc (m : ℚ) * 2 ^ q < (2 : ℚ) ^ k * 2 ^ q :=
        mul_lt_mul_of_pos_right (by exact_mod_cast hm) (zpow_pos (by norm_num) _)
    _ = 2 ^ (q + k) := IEEEFloat.two_pow_mul_zpow k q
    _ ≤ 2 ^ (1024 : ℤ) := zpow_le_zpow_right₀ (by norm_num) hq

theorem top_le_zpow {m : ℕ} {q : ℤ} (k : ℕ) (hm : 2 ^ k ≤ m) (hq : 1024 ≤ q + k) :
    (2 : ℚ) ^ (1024 : ℤ) ≤ (m : ℚ) * 2 ^ q := by
  calc (2 : ℚ) ^ (1024 : ℤ) ≤ 2 ^ (q + k) := zpow_le_zpow_right₀ (by norm_num) hq
    _ = (2 : ℚ) ^ k * 2 ^ q := (IEEEFloat.two_pow_mul_zpow k q).symm
    _ ≤ (m : ℚ) * 2 ^ q :=
        mul_le_mul_of_nonneg_right (by exact_mod_cast hm) (zpow_nonneg (by norm_num) _)

/-- A positive pattern below infinity's: its fields' datum. -/
theorem bitsOf_value {n : ℕ} (hn : n < 2047 * 2 ^ 52) :
    (bitsOf false n).isNaN = false ∧ (bitsOf false n).isInf = false ∧
      (bitsOf false n).sign = false ∧
      (bitsOf false n).toRat =
        ((if n / 2 ^ 52 = 0 then n % 2 ^ 52 else n % 2 ^ 52 + 2 ^ 52 : ℕ) : ℚ) *
          (2 : ℚ) ^ ((if n / 2 ^ 52 = 0 then 1 else ((n / 2 ^ 52 : ℕ) : ℤ)) - 1075) := by
  have he : n / 2 ^ 52 < 2047 := Nat.div_lt_of_lt_mul (by omega)
  have ht : n % 2 ^ 52 < 2 ^ 52 := Nat.mod_lt _ (by positivity)
  have hb := bitsOf_fields false he.le ht (Or.inl he)
  rw [Nat.div_add_mod' n (2 ^ 52)] at hb
  rw [hb]
  exact ofFields_value he ht

/-- A positive significand `m ≤ 2^53` at quantum `q` (the subnormals' where `m < 2^52`): the datum
of value `m · 2^q` below `2^1024`, and `+∞` from there. -/
theorem encode_value {m : ℕ} {q : ℤ} (hm0 : m ≠ 0) (hm : m ≤ 2 ^ 53) (hq : -1074 ≤ q)
    (hsub : m < 2 ^ 52 → q = -1074) :
    (IEEEFloat.encode false m q : F64).isNaN = false ∧
      (IEEEFloat.encode false m q : F64).sign = false ∧
      ((m : ℚ) * 2 ^ q < 2 ^ (1024 : ℤ) → (IEEEFloat.encode false m q : F64).isInf = false ∧
        (IEEEFloat.encode false m q : F64).toRat = (m : ℚ) * 2 ^ q) ∧
      (2 ^ (1024 : ℤ) ≤ (m : ℚ) * 2 ^ q →
        (IEEEFloat.encode false m q : F64) = IEEEFloat.inf false) := by
  have hinf : (IEEEFloat.inf false : F64).isNaN = false ∧
      (IEEEFloat.inf false : F64).sign = false := ⟨by decide, by decide⟩
  by_cases hs : m < 2 ^ 52
  · have hq' := hsub hs
    subst hq'
    rw [encode_sub false hm0 (by omega)]
    obtain ⟨n1, n2, n3, n4⟩ := bitsOf_value (n := m) (by omega)
    have hv : (m : ℚ) * 2 ^ (-1074 : ℤ) < 2 ^ (1024 : ℤ) := zpow_lt_top 52 hs (by omega)
    refine ⟨n1, n3, fun _ => ⟨n2, ?_⟩, fun h => absurd h (not_le.mpr hv)⟩
    rw [n4, Nat.div_eq_of_lt hs, if_pos' rfl, if_pos' rfl, Nat.mod_eq_of_lt hs]
    norm_num
  · obtain ⟨s, rfl⟩ : ∃ s : ℕ, q = (s : ℤ) - 1074 := ⟨(q + 1074).toNat, by omega⟩
    rw [encode_norm false (by omega) hm]
    by_cases hs2 : 2046 ≤ s
    · rw [if_pos' hs2, bitsOf_inf]
      refine ⟨hinf.1, hinf.2, fun h => absurd h (not_lt.mpr ?_), fun _ => rfl⟩
      exact top_le_zpow 52 (by omega) (by push_cast; omega)
    · rw [if_neg' hs2]
      by_cases hedge : 2047 * 2 ^ 52 ≤ s * 2 ^ 52 + m
      · have hn : s * 2 ^ 52 + m = 2047 * 2 ^ 52 := by omega
        rw [hn, bitsOf_inf]
        refine ⟨hinf.1, hinf.2, fun h => absurd h (not_lt.mpr ?_), fun _ => rfl⟩
        exact top_le_zpow 53 (by omega) (by push_cast; omega)
      · obtain ⟨n1, n2, n3, n4⟩ := bitsOf_value (n := s * 2 ^ 52 + m) (by omega)
        have hd0 : (s * 2 ^ 52 + m) / 2 ^ 52 ≠ 0 := by omega
        have hlt : (m : ℚ) * 2 ^ ((s : ℤ) - 1074) < 2 ^ (1024 : ℤ) := by
          by_cases h53 : m = 2 ^ 53
          · exact zpow_lt_top 54 (by omega) (by push_cast; omega)
          · exact zpow_lt_top 53 (by omega) (by push_cast; omega)
        refine ⟨n1, n3, fun _ => ⟨n2, ?_⟩, fun h => absurd h (not_le.mpr hlt)⟩
        rw [n4, if_neg' hd0, if_neg' hd0]
        by_cases h53 : m = 2 ^ 53
        · have e₁ : (s * 2 ^ 52 + m) % 2 ^ 52 + 2 ^ 52 = 2 ^ 52 := by omega
          have e₂ : (((s * 2 ^ 52 + m) / 2 ^ 52 : ℕ) : ℤ) - 1075 = ((s : ℤ) - 1074) + 1 := by
            omega
          rw [e₁, e₂, zpow_add₀ two_ne_zero, zpow_one, h53]
          push_cast
          ring
        · have e₁ : (s * 2 ^ 52 + m) % 2 ^ 52 + 2 ^ 52 = m := by omega
          have e₂ : (((s * 2 ^ 52 + m) / 2 ^ 52 : ℕ) : ℤ) - 1075 = (s : ℤ) - 1074 := by omega
          rw [e₁, e₂]

/-- A non-negative rational rounds to a datum that is not NaN, of sign `+`: its unbounded rounding
below `2^1024`, and `+∞` from there. -/
theorem round_nonneg {q : ℚ} (hq : 0 ≤ q) :
    (IEEEFloat.round q false : F64).isNaN = false ∧ (IEEEFloat.round q false : F64).sign = false ∧
      (IEEEFloat.rounded binary64 q < 2 ^ (1024 : ℤ) →
        (IEEEFloat.round q false : F64).isInf = false ∧
          (IEEEFloat.round q false : F64).toRat = IEEEFloat.rounded binary64 q) ∧
      (2 ^ (1024 : ℤ) ≤ IEEEFloat.rounded binary64 q →
        (IEEEFloat.round q false : F64) = IEEEFloat.inf false) := by
  have hz : (IEEEFloat.zero false : F64).isNaN = false ∧ (IEEEFloat.zero false : F64).sign = false ∧
      (IEEEFloat.zero false : F64).isInf = false ∧ (IEEEFloat.zero false : F64).toRat = 0 :=
    ⟨by decide, by decide, by decide, IEEEFloat.toRat_of_isZero (by decide)⟩
  unfold IEEEFloat.round
  by_cases hq0 : q = 0
  · rw [if_pos' hq0]
    have hr : IEEEFloat.rounded binary64 q = 0 := by
      rw [hq0]; simp [IEEEFloat.rounded, IEEEFloat.rne]
    refine ⟨hz.1, hz.2.1, fun _ => ⟨hz.2.2.1, by rw [hz.2.2.2, hr]⟩, fun h => ?_⟩
    rw [hr] at h
    exact absurd h (not_le.mpr (zpow_pos (by norm_num) _))
  rw [if_neg' hq0]
  dsimp only
  have hpos : 0 < q := lt_of_le_of_ne hq (Ne.symm hq0)
  rw [abs_of_pos hpos, decide_eq_false (not_lt.mpr hq)]
  have hR : IEEEFloat.rounded binary64 q =
      (IEEEFloat.rne (q / 2 ^ IEEEFloat.quantum binary64 q) : ℚ) *
        2 ^ IEEEFloat.quantum binary64 q := rfl
  rw [hR]
  have hm53 := IEEEFloat.rne_scaled_le (f := binary64) hpos
  have hqmin : -1074 ≤ IEEEFloat.quantum binary64 q := by
    unfold IEEEFloat.quantum; rw [qmin64]; exact le_max_right _ _
  have hsub : IEEEFloat.rne (q / 2 ^ IEEEFloat.quantum binary64 q) < 2 ^ 52 →
      IEEEFloat.quantum binary64 q = -1074 := by
    intro h
    by_contra hne
    have := IEEEFloat.two_pow_le_rne_scaled (f := binary64) hpos (by rw [qmin64]; omega)
    exact absurd h (not_lt.mpr this)
  rcases Nat.eq_zero_or_pos (IEEEFloat.rne (q / 2 ^ IEEEFloat.quantum binary64 q)) with h0 | h0
  · have he : (IEEEFloat.encode false 0 (IEEEFloat.quantum binary64 q) : F64) =
        IEEEFloat.zero false := by
      unfold IEEEFloat.encode; rw [if_pos' rfl]
    rw [h0, he, Nat.cast_zero, zero_mul]
    exact ⟨hz.1, hz.2.1, fun _ => ⟨hz.2.2.1, hz.2.2.2⟩,
      fun h => absurd h (not_le.mpr (zpow_pos (by norm_num) _))⟩
  · exact encode_value (Nat.pos_iff_ne_zero.mp h0) hm53 hqmin hsub

/-- Rounding is monotone on the non-negative rationals: `a ≤ b` round to data `x ≤ y`. -/
theorem round_le_round {a b : ℚ} (ha : 0 ≤ a) (hab : a ≤ b) :
    (IEEEFloat.round a false : F64).le (IEEEFloat.round b false) = true := by
  have hb : 0 ≤ b := le_trans ha hab
  obtain ⟨xN, xS, xF, -⟩ := round_nonneg ha
  obtain ⟨yN, yS, yF, yI⟩ := round_nonneg hb
  have hR : IEEEFloat.rounded binary64 a ≤ IEEEFloat.rounded binary64 b := by
    rcases ha.lt_or_eq with h | h
    · exact IEEEFloat.rounded_mono h hab
    · have h0 : IEEEFloat.rounded binary64 a = 0 := by
        rw [← h]; simp [IEEEFloat.rounded, IEEEFloat.rne]
      rw [h0]
      exact IEEEFloat.rounded_nonneg b
  unfold IEEEFloat.le IEEEFloat.lt
  rw [xN, yN]
  by_cases hy : 2 ^ (1024 : ℤ) ≤ IEEEFloat.rounded binary64 b
  · rw [yI hy]
    have hiI : (IEEEFloat.inf false : F64).isInf = true := by decide
    have hiS : (IEEEFloat.inf false : F64).sign = false := by decide
    simp [hiI, hiS]
  · have hy' := not_le.mp hy
    obtain ⟨yInf, yv⟩ := yF hy'
    obtain ⟨xInf, xv⟩ := xF (lt_of_le_of_lt hR hy')
    simp [yInf, xInf, xv, yv, not_lt.mpr hR]

end Rime.Facts
