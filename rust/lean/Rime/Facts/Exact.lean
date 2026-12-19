import RimeFacts.Funs
import Rime.Canon.Slices
import Rime.Facts.Limbs
import Rime.Facts.Round
import Mathlib.Tactic.LinearCombination

/-!
# Exact `f64` summation (`rime_facts::exact::ExactSum`)

`ExactSum` holds the exact sum of its finite summands as a count of `2^-1074` in 34
two's-complement limbs (`signedVal`), and the IEEE sum of the others beside it. Adding a finite
summand adds its count (`count`) modulo `2^2176` (`exact_add_spec`); `finish` rounds the count once,
to nearest with ties to even, or returns the non-finite sum where it is not finite
(`exact_finish_spec`). From empty, fewer than `2^77` summands never wrap: the result is the nearest
`f64`, ties to even, to the summands' exact sum, `+0` for an exact zero, or the IEEE sum of the
summands that are not finite where it is not finite (`exact_sum_spec`), whatever their order
(`exact_sum_perm`); and for finite non-negative summands a sub-multiset never finishes larger
(`exact_sum_le`), the bound branch-and-bound prunes by.
-/

open Aeneas Aeneas.Std Result rime_facts
open Rime.Canon (scalar_eq_of_val array_get!_set cast_usize_val cast_usize_u64 cast_u32_usize
  if_pos' if_neg')

namespace Rime.Facts

/-! ## Limbs and scalars -/

/-- `ExactSum`'s limbs. -/
abbrev Limbs := Std.Array Std.U64 34#usize

theorem limbs_length (a : Limbs) : a.val.length = 34 := by
  simp

theorem limbs_len (a : Limbs) : a.length = 34 := limbs_length a

/-- The limbs' modulus `2^2176`, the least count two's complement reads as negative `2^2175`,
and a summand's bound `2^2098`: folded, so that no tactic evaluates them. -/
irreducible_def limbsMod : ℕ := 2 ^ (64 * 34)
irreducible_def halfMod : ℕ := 2 ^ (64 * 34 - 1)
irreducible_def countBound : ℕ := 2 ^ 2098

theorem limbsMod_half : limbsMod = 2 * halfMod := by
  rw [limbsMod_def, halfMod_def, show 64 * 34 = 64 * 34 - 1 + 1 from rfl, pow_succ, mul_comm]

theorem limbsModZ : ((limbsMod : ℕ) : ℤ) = 2 ^ (64 * 34) := by
  rw [limbsMod_def, Nat.cast_pow, Nat.cast_ofNat]

/-- `2^77` summands' bounds stay below the negative counts. -/
theorem count_room : 2 ^ 77 * countBound = halfMod := by
  rw [countBound_def, halfMod_def, ← pow_add]

theorem limbs_lt (a : Limbs) : limbsVal a.val < limbsMod := by
  have h := limbsVal_lt a.val
  rw [limbs_length, ← limbsMod_def] at h
  exact h

theorem emod_limbs (a : Limbs) : (limbsVal a.val : ℤ) % limbsMod = limbsVal a.val :=
  Int.emod_eq_of_lt (Int.natCast_nonneg _) (by exact_mod_cast limbs_lt a)

/-- A limb read in bounds is the limb. -/
theorem limbs_get (a : Limbs) (i : ℕ) (h : i < 34) :
    a.val[i]'(by rw [limbs_length]; exact h) = a.val[i]! :=
  (getElem!_pos a.val i _).symm

theorem u64size : U64.size = 2 ^ 64 := by
  rw [U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]

theorem usize64 : UScalar.size .U64 = 2 ^ 64 := by
  rw [UScalar.size_UScalarTyU64, u64size]

theorem wadd_val (x y : Std.U64) :
    (core.num.U64.wrapping_add x y).val = (x.val + y.val) % 2 ^ 64 := by
  rw [core.num.U64.wrapping_add_val_eq, usize64]

theorem wsub_val (x y : Std.U64) :
    (core.num.U64.wrapping_sub x y).val = (x.val + (2 ^ 64 - y.val)) % 2 ^ 64 := by
  rw [core.num.U64.wrapping_sub_val_eq, usize64]

theorem i32_52 : (52#i32).toNat = 52 := by decide
theorem i32_63 : (63#i32).toNat = 63 := by decide

theorem fromBool_lt (x y : Std.U64) :
    (core.convert.num.FromU64Bool.from (decide (x < y))).val = if x.val < y.val then 1 else 0 := by
  by_cases h : x.val < y.val
  · have h' : x < y := h
    simp [core.convert.num.FromU64Bool.from, h, h']
  · have h' : ¬ x < y := h
    simp [core.convert.num.FromU64Bool.from, h, h']

theorem fromBool_zero (v : Std.U64) :
    (core.convert.num.FromU64Bool.from (decide (v = 0#u64))).val = if v.val = 0 then 1 else 0 := by
  by_cases h : v.val = 0
  · have h' : v = 0#u64 := scalar_eq_of_val (by simp [h])
    simp [core.convert.num.FromU64Bool.from, h']
  · have h' : v ≠ 0#u64 := fun e => h (by simp [e])
    simp [core.convert.num.FromU64Bool.from, h, h']

theorem u64_bne_zero (c : Std.U64) : (c != 0#u64) = decide (c.val ≠ 0) := by
  by_cases h : c.val = 0
  · have : c = 0#u64 := scalar_eq_of_val (by simp [h])
    simp [this]
  · have : c ≠ 0#u64 := fun e => h (by simp [e])
    simp [this, h]

theorem u64_eq_lit {c : Std.U64} {n : Std.U64} : c = n ↔ c.val = n.val :=
  ⟨fun e => by rw [e], fun e => scalar_eq_of_val e⟩

theorem usize_eq_lit {c : Std.Usize} {n : Std.Usize} : c = n ↔ c.val = n.val :=
  ⟨fun e => by rw [e], fun e => scalar_eq_of_val e⟩

/-- `f64::from_bits` of a pattern below the sign bit. -/
theorem from_bits_eq (z : Std.U64) (neg : Bool) (n : ℕ)
    (h : z.val = (if neg then 2 ^ 63 else 0) + n) : core.f64.from_bits z = bitsOf neg n := by
  unfold core.f64.from_bits bitsOf
  congr 1
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat, ← h, UScalar.bv_toNat, Nat.mod_eq_of_lt (u64_lt z)]

/-- `u64::leading_zeros` of a nonzero limb: `63` less its highest bit. -/
theorem leading_zeros_val (x : Std.U64) (hx : x.val ≠ 0) :
    (core.num.U64.leading_zeros x).val = 63 - Nat.log 2 x.val := by
  have hlog : Nat.log 2 x.val < 64 := Nat.log_lt_of_lt_pow hx (u64_lt x)
  have hbv : x.bv ≠ 0 := by
    intro h
    apply hx
    have h1 := congrArg BitVec.toNat h
    rw [UScalar.bv_toNat] at h1
    simpa using h1
  show (BitVec.ofNat 32 (Aeneas.Std.BitVec.leadingZeros x.bv)).toNat = _
  rw [BitVec.toNat_ofNat, Aeneas.Std.BitVec.leadingZeros, if_neg' hbv, UScalar.bv_toNat]
  omega

/-- `(a mod 2^64)`'s bit `r < 64` is `a`'s. -/
theorem mod_div_mod (a r : ℕ) (hr : r < 64) : a % 2 ^ 64 / 2 ^ r % 2 = a / 2 ^ r % 2 := by
  have h64 : (2 : ℕ) ^ 64 = 2 ^ r * (2 * 2 ^ (63 - r)) := by
    rw [← pow_succ', ← pow_add]; congr 1; omega
  have hsplit : a = a % 2 ^ 64 + 2 ^ r * (2 * (2 ^ (63 - r) * (a / 2 ^ 64))) := by
    conv_lhs => rw [← Nat.mod_add_div a (2 ^ 64)]
    rw [h64]
    ring
  conv_rhs => rw [hsplit]
  rw [Nat.add_mul_div_left _ _ (by positivity), Nat.add_mul_mod_self_left]

/-! ## Carrying and borrowing -/

/-- `add_at`'s carry loop adds `carry · 2^(64 i)` (a carry of at most one), a carry out of the top
limb wrapping. -/
theorem add_at_loop_spec (a : Limbs) (carry : Std.U64) (i : Std.Usize) (hc : carry.val ≤ 1) :
    exact.ExactSum.add_at_loop a carry i ⦃ r =>
      (limbsVal r.val : ℤ) =
        (limbsVal a.val + carry.val * 2 ^ (64 * i.val)) % (limbsMod : ℤ) ⦄ := by
  unfold exact.ExactSum.add_at_loop
  apply loop.spec_decr_nat (fun (s : Limbs × Std.U64 × Std.Usize) => 34 - s.2.2.val)
    (fun s => s.2.1.val ≤ 1 ∧ ((limbsVal s.1.val : ℤ) + s.2.1.val * 2 ^ (64 * s.2.2.val)) %
      (limbsMod : ℤ) = ((limbsVal a.val : ℤ) + carry.val * 2 ^ (64 * i.val)) % (limbsMod : ℤ))
  · rintro ⟨b, c, j⟩ ⟨hc1, hinv⟩
    dsimp only at hc1 hinv ⊢
    unfold exact.ExactSum.add_at_loop.body
    simp only [exact.SUM_LIMBS, lift, bind_ok]
    split
    · rename_i hne
      rw [u64_bne_zero, decide_eq_true_eq] at hne
      have hc' : c.val = 1 := by omega
      split
      · rename_i hlt
        have hj : j.val < 34 := by scalar_tac
        apply WP.spec_bind (Array.index_usize_spec b j (by rw [limbs_len]; exact hj))
        intro x hx
        apply WP.spec_bind (Array.update_spec b j _ (by rw [limbs_len]; exact hj))
        intro b1 hb1
        step as ⟨j1, hj1⟩
        set w := core.num.U64.wrapping_add x 1#u64 with hw
        have hwv : w.val = (x.val + 1) % 2 ^ 64 := by rw [hw, wadd_val]; simp
        set cv := if w.val = 0 then 1 else 0 with hcv
        have hcvv : (core.convert.num.FromU64Bool.from (decide (w = 0#u64))).val = cv :=
          fromBool_zero w
        have hxl := u64_lt x
        have hkey : w.val + cv * 2 ^ 64 = x.val + 1 := by rw [hcv]; split <;> omega
        have hx' : b.val[j.val]! = x := by rw [hx, limbs_get b j.val hj]
        have hset := limbsVal_set b.val j.val w (by rw [limbs_length]; exact hj)
        rw [hx'] at hset
        have hkeyZ : (w.val : ℤ) + (cv : ℤ) * 2 ^ 64 = x.val + 1 := by exact_mod_cast hkey
        refine ⟨?_, ?_, ?_⟩
        · rw [hcvv, hcv]; split <;> omega
        · rw [hcvv, ← hinv, hc', hb1, Array.set_val_eq, hj1, hset]
          congr 1
          push_cast
          linear_combination (2 : ℤ) ^ (64 * j.val) * hkeyZ
        · omega
      · rename_i hge
        have hj : 34 ≤ j.val := by scalar_tac
        have hp : (2 : ℤ) ^ (64 * j.val) = (limbsMod : ℤ) * 2 ^ (64 * j.val - 64 * 34) := by
          rw [limbsModZ, ← pow_add, Nat.add_sub_cancel' (by omega)]
        simp only [WP.spec_ok]
        rw [← emod_limbs b, ← hinv, hc', hp, Nat.cast_one, one_mul, Int.add_mul_emod_self_left]
    · rename_i heq
      rw [u64_bne_zero] at heq
      have hc0 : c.val = 0 := by simpa using heq
      simp only [WP.spec_ok]
      rw [← emod_limbs b, ← hinv, hc0]
      simp
  · exact ⟨hc, rfl⟩

/-- `subtract_at`'s borrow loop subtracts `borrow · 2^(64 i)` (a borrow of at most one), a borrow
out of the top limb wrapping. -/
theorem subtract_at_loop_spec (a : Limbs) (borrow : Std.U64) (i : Std.Usize)
    (hc : borrow.val ≤ 1) :
    exact.ExactSum.subtract_at_loop a borrow i ⦃ r =>
      (limbsVal r.val : ℤ) =
        (limbsVal a.val - borrow.val * 2 ^ (64 * i.val)) % (limbsMod : ℤ) ⦄ := by
  unfold exact.ExactSum.subtract_at_loop
  apply loop.spec_decr_nat (fun (s : Limbs × Std.U64 × Std.Usize) => 34 - s.2.2.val)
    (fun s => s.2.1.val ≤ 1 ∧ ((limbsVal s.1.val : ℤ) - s.2.1.val * 2 ^ (64 * s.2.2.val)) %
      (limbsMod : ℤ) = ((limbsVal a.val : ℤ) - borrow.val * 2 ^ (64 * i.val)) % (limbsMod : ℤ))
  · rintro ⟨b, c, j⟩ ⟨hc1, hinv⟩
    dsimp only at hc1 hinv ⊢
    unfold exact.ExactSum.subtract_at_loop.body
    simp only [exact.SUM_LIMBS, lift, bind_ok]
    split
    · rename_i hne
      rw [u64_bne_zero, decide_eq_true_eq] at hne
      have hc' : c.val = 1 := by omega
      split
      · rename_i hlt
        have hj : j.val < 34 := by scalar_tac
        apply WP.spec_bind (Array.index_usize_spec b j (by rw [limbs_len]; exact hj))
        intro v hv
        apply WP.spec_bind (Array.update_spec b j _ (by rw [limbs_len]; exact hj))
        intro b1 hb1
        step as ⟨j1, hj1⟩
        set w := core.num.U64.wrapping_sub v 1#u64 with hw
        have hwv : w.val = (v.val + (2 ^ 64 - 1)) % 2 ^ 64 := by rw [hw, wsub_val]; simp
        set cv := if v.val = 0 then 1 else 0 with hcv
        have hcvv : (core.convert.num.FromU64Bool.from (decide (v = 0#u64))).val = cv :=
          fromBool_zero v
        have hvl := u64_lt v
        have hkey : w.val + 1 = v.val + cv * 2 ^ 64 := by rw [hcv]; split <;> omega
        have hv' : b.val[j.val]! = v := by rw [hv, limbs_get b j.val hj]
        have hset := limbsVal_set b.val j.val w (by rw [limbs_length]; exact hj)
        rw [hv'] at hset
        have hkeyZ : (w.val : ℤ) + 1 = v.val + (cv : ℤ) * 2 ^ 64 := by exact_mod_cast hkey
        refine ⟨?_, ?_, ?_⟩
        · rw [hcvv, hcv]; split <;> omega
        · rw [hcvv, ← hinv, hc', hb1, Array.set_val_eq, hj1, hset]
          congr 1
          push_cast
          linear_combination (2 : ℤ) ^ (64 * j.val) * hkeyZ
        · omega
      · rename_i hge
        have hj : 34 ≤ j.val := by scalar_tac
        have hp : (2 : ℤ) ^ (64 * j.val) = (limbsMod : ℤ) * 2 ^ (64 * j.val - 64 * 34) := by
          rw [limbsModZ, ← pow_add, Nat.add_sub_cancel' (by omega)]
        simp only [WP.spec_ok]
        rw [← emod_limbs b, ← hinv, hc', hp, Nat.cast_one, one_mul, sub_eq_add_neg, ← mul_neg,
          Int.add_mul_emod_self_left]
    · rename_i heq
      rw [u64_bne_zero] at heq
      have hc0 : c.val = 0 := by simpa using heq
      simp only [WP.spec_ok]
      rw [← emod_limbs b, ← hinv, hc0]
      simp
  · exact ⟨hc, rfl⟩

/-- `add_at(limb, low, high)` adds `low + high · 2^64` at limb `limb`, modulo `2^2176`. -/
theorem add_at_spec (s : exact.ExactSum) (limb : Std.Usize) (low high : Std.U64)
    (hl : limb.val + 1 < 34) :
    s.add_at limb low high ⦃ r => r.non_finite = s.non_finite ∧ r.terms = s.terms ∧
      (limbsVal r.limbs.val : ℤ) = (limbsVal s.limbs.val +
        (low.val + 2 ^ 64 * high.val) * 2 ^ (64 * limb.val)) % (limbsMod : ℤ) ⦄ := by
  unfold exact.ExactSum.add_at
  simp only [lift, bind_ok]
  apply WP.spec_bind (Array.index_usize_spec s.limbs limb (by rw [limbs_len]; omega))
  intro a ha
  have ha' : s.limbs.val[limb.val]! = a := by rw [ha, limbs_get s.limbs limb.val (by omega)]
  set sum := core.num.U64.wrapping_add a low with hsum
  apply WP.spec_bind (Array.update_spec s.limbs limb sum (by rw [limbs_len]; omega))
  intro a1 ha1
  step as ⟨i, hi⟩
  apply WP.spec_bind (Array.index_usize_spec a1 i (by rw [limbs_len]; omega))
  intro b hb
  have hb2 : (s.limbs.val.set limb.val sum)[limb.val + 1]! = b := by
    rw [← Array.set_val_eq, ← ha1, ← hi, hb, limbs_get a1 i.val (by omega)]
  set next := core.num.U64.wrapping_add b high with hnext
  set c1 := core.convert.num.FromU64Bool.from (decide (sum < a)) with hc1
  set carried := core.num.U64.wrapping_add next c1 with hcarried
  apply WP.spec_bind (Array.update_spec a1 i carried (by rw [limbs_len]; omega))
  intro a2 ha2
  have hc1v : c1.val = if sum.val < a.val then 1 else 0 := fromBool_lt sum a
  have hw1 := fromBool_lt next b
  have hw2 := fromBool_lt carried next
  have hsumv : sum.val = (a.val + low.val) % 2 ^ 64 := wadd_val a low
  have hnextv : next.val = (b.val + high.val) % 2 ^ 64 := wadd_val b high
  have hcarv : carried.val = (next.val + c1.val) % 2 ^ 64 := wadd_val next c1
  have hal := u64_lt a
  have hll := u64_lt low
  have hbl := u64_lt b
  have hhl := u64_lt high
  have hc1le : c1.val ≤ 1 := by rw [hc1v]; split <;> omega
  have hle : (core.convert.num.FromU64Bool.from (decide (next < b))).val +
      (core.convert.num.FromU64Bool.from (decide (carried < next))).val ≤ U64.max := by
    rw [hw1, hw2, U64.max_eq]; split_ifs <;> omega
  apply WP.spec_bind (U64.add_spec hle)
  intro carry hcarry
  have hkey1 : sum.val + c1.val * 2 ^ 64 = a.val + low.val := by
    rw [hc1v]; split_ifs <;> omega
  have hkey2 : carried.val + carry.val * 2 ^ 64 = b.val + high.val + c1.val := by
    rw [hcarry, hw1, hw2]; split_ifs <;> omega
  have hcarle : carry.val ≤ 1 := by omega
  step as ⟨i4, hi4⟩
  apply WP.spec_bind (add_at_loop_spec a2 carry i4 hcarle)
  intro a3 ha3
  simp only [WP.spec_ok]
  refine ⟨trivial, trivial, ?_⟩
  show (limbsVal a3.val : ℤ) = _
  rw [ha3]
  congr 1
  have hA2 : (limbsVal a2.val : ℤ) = limbsVal s.limbs.val +
      (sum.val - a.val) * 2 ^ (64 * limb.val) +
        (carried.val - b.val) * 2 ^ (64 * (limb.val + 1)) := by
    have e₁ := limbsVal_set (s.limbs.val.set limb.val sum) (limb.val + 1) carried
      (by rw [List.length_set, limbs_length]; omega)
    have e₂ := limbsVal_set s.limbs.val limb.val sum (by rw [limbs_length]; omega)
    rw [hb2] at e₁
    rw [ha'] at e₂
    rw [ha2, Array.set_val_eq, ha1, Array.set_val_eq, hi, e₁, e₂]
  have hk1 : (sum.val : ℤ) + c1.val * 2 ^ 64 = a.val + low.val := by exact_mod_cast hkey1
  have hk2 : (carried.val : ℤ) + carry.val * 2 ^ 64 = b.val + high.val + c1.val := by
    exact_mod_cast hkey2
  rw [hi4]
  linear_combination hA2 + (2 : ℤ) ^ (64 * limb.val) * hk1 +
    (2 : ℤ) ^ (64 * limb.val) * 2 ^ 64 * hk2

/-- `subtract_at(limb, low, high)` subtracts `low + high · 2^64` at limb `limb`, modulo
`2^2176`. -/
theorem subtract_at_spec (s : exact.ExactSum) (limb : Std.Usize) (low high : Std.U64)
    (hl : limb.val + 1 < 34) :
    s.subtract_at limb low high ⦃ r => r.non_finite = s.non_finite ∧ r.terms = s.terms ∧
      (limbsVal r.limbs.val : ℤ) = (limbsVal s.limbs.val -
        (low.val + 2 ^ 64 * high.val) * 2 ^ (64 * limb.val)) % (limbsMod : ℤ) ⦄ := by
  unfold exact.ExactSum.subtract_at
  simp only [lift, bind_ok]
  apply WP.spec_bind (Array.index_usize_spec s.limbs limb (by rw [limbs_len]; omega))
  intro a ha
  have ha' : s.limbs.val[limb.val]! = a := by rw [ha, limbs_get s.limbs limb.val (by omega)]
  set d := core.num.U64.wrapping_sub a low with hd
  apply WP.spec_bind (Array.update_spec s.limbs limb d (by rw [limbs_len]; omega))
  intro a1 ha1
  step as ⟨i, hi⟩
  apply WP.spec_bind (Array.index_usize_spec a1 i (by rw [limbs_len]; omega))
  intro b hb
  have hb2 : (s.limbs.val.set limb.val d)[limb.val + 1]! = b := by
    rw [← Array.set_val_eq, ← ha1, ← hi, hb, limbs_get a1 i.val (by omega)]
  set bw := core.convert.num.FromU64Bool.from (decide (a < low)) with hbw
  set next := core.num.U64.wrapping_sub b high with hnext
  set next2 := core.num.U64.wrapping_sub next bw with hnext2
  apply WP.spec_bind (Array.update_spec a1 i next2 (by rw [limbs_len]; omega))
  intro a2 ha2
  have hbwv : bw.val = if a.val < low.val then 1 else 0 := fromBool_lt a low
  have hw1 := fromBool_lt b high
  have hw2 := fromBool_lt next bw
  have hdv : d.val = (a.val + (2 ^ 64 - low.val)) % 2 ^ 64 := wsub_val a low
  have hnextv : next.val = (b.val + (2 ^ 64 - high.val)) % 2 ^ 64 := wsub_val b high
  have hnext2v : next2.val = (next.val + (2 ^ 64 - bw.val)) % 2 ^ 64 := wsub_val next bw
  have hal := u64_lt a
  have hll := u64_lt low
  have hbl := u64_lt b
  have hhl := u64_lt high
  have hbwle : bw.val ≤ 1 := by rw [hbwv]; split <;> omega
  have hle : (core.convert.num.FromU64Bool.from (decide (b < high))).val +
      (core.convert.num.FromU64Bool.from (decide (next < bw))).val ≤ U64.max := by
    rw [hw1, hw2, U64.max_eq]; split_ifs <;> omega
  apply WP.spec_bind (U64.add_spec hle)
  intro borrow hborrow
  have hkey1 : d.val + low.val = a.val + bw.val * 2 ^ 64 := by
    rw [hbwv]; split_ifs <;> omega
  have hkey2 : next2.val + high.val + bw.val = b.val + borrow.val * 2 ^ 64 := by
    rw [hborrow, hw1, hw2]; split_ifs <;> omega
  have hborle : borrow.val ≤ 1 := by omega
  step as ⟨i5, hi5⟩
  apply WP.spec_bind (subtract_at_loop_spec a2 borrow i5 hborle)
  intro a3 ha3
  simp only [WP.spec_ok]
  refine ⟨trivial, trivial, ?_⟩
  show (limbsVal a3.val : ℤ) = _
  rw [ha3]
  congr 1
  have hA2 : (limbsVal a2.val : ℤ) = limbsVal s.limbs.val +
      (d.val - a.val) * 2 ^ (64 * limb.val) + (next2.val - b.val) * 2 ^ (64 * (limb.val + 1)) := by
    have e₁ := limbsVal_set (s.limbs.val.set limb.val d) (limb.val + 1) next2
      (by rw [List.length_set, limbs_length]; omega)
    have e₂ := limbsVal_set s.limbs.val limb.val d (by rw [limbs_length]; omega)
    rw [hb2] at e₁
    rw [ha'] at e₂
    rw [ha2, Array.set_val_eq, ha1, Array.set_val_eq, hi, e₁, e₂]
  have hk1 : (d.val : ℤ) + low.val = a.val + bw.val * 2 ^ 64 := by exact_mod_cast hkey1
  have hk2 : (next2.val : ℤ) + high.val + bw.val = b.val + borrow.val * 2 ^ 64 := by
    exact_mod_cast hkey2
  rw [hi5]
  linear_combination hA2 + (2 : ℤ) ^ (64 * limb.val) * hk1 +
    (2 : ℤ) ^ (64 * limb.val) * 2 ^ 64 * hk2

/-! ## Adding a summand -/

/-- The exact value of a datum's fields, in counts of `2^-1074`: a finite datum's value. -/
def count (x : F64) : ℤ := (if x.sign then -1 else 1) * x.mant * 2 ^ (x.expo + 1074).toNat

theorem mant_lt (x : F64) : x.mant < 2 ^ 53 := by
  have h := Nat.mod_lt x.repr.toNat (Nat.two_pow_pos 52)
  show (if x.expField = 0 then x.repr.toNat % 2 ^ 52 else x.repr.toNat % 2 ^ 52 + 2 ^ 52) < 2 ^ 53
  split <;> omega

theorem expField_lt (x : F64) : x.expField < 2048 := by
  show x.repr.toNat / 2 ^ 52 % 2 ^ 11 < 2 ^ 11
  exact Nat.mod_lt _ (by positivity)

theorem expField_finite {x : F64} (h : x.isFinite = true) : x.expField ≠ 2047 := by
  simp only [IEEEFloat.isFinite, bne_iff_ne, ne_eq] at h
  rwa [top64'] at h

/-- A finite datum's binade: its count's power of two is at most `2^2045`. -/
theorem expo_count (x : F64) (h : x.isFinite = true) :
    0 ≤ x.expo + 1074 ∧ x.expo + 1074 ≤ 2045 := by
  have hE := expField_lt x
  have hT := expField_finite h
  unfold IEEEFloat.expo
  rw [qmin64]
  split <;> omega

/-- The value of a datum, from its count. -/
theorem toRat_count (x : F64) : x.toRat = (count x : ℚ) / 2 ^ 1074 := by
  have h : -1074 ≤ x.expo := by unfold IEEEFloat.expo; rw [qmin64]; split <;> omega
  have hp : ((2 : ℚ) ^ (x.expo + 1074).toNat) = 2 ^ x.expo * 2 ^ 1074 := by
    rw [← zpow_natCast, Int.toNat_of_nonneg (by omega), zpow_add₀ two_ne_zero, zpow_ofNat]
  have hc : (count x : ℚ) = (if x.sign then -1 else 1) * (x.mant : ℚ) *
      (2 : ℚ) ^ (x.expo + 1074).toNat := by
    unfold count
    split_ifs <;> push_cast <;> ring
  have hP : (2 : ℚ) ^ 1074 ≠ 0 := pow_ne_zero _ two_ne_zero
  rw [hc, hp, ← mul_assoc, mul_div_cancel_right₀ _ hP]
  rfl

theorem count_abs (x : F64) (h : x.isFinite = true) : |count x| < countBound := by
  have habs : |count x| = (x.mant : ℤ) * 2 ^ (x.expo + 1074).toNat := by
    unfold count
    split_ifs <;> simp [abs_mul]
  rw [habs]
  have hm : (x.mant : ℤ) < 2 ^ 53 := by exact_mod_cast mant_lt x
  have he := (expo_count x h).2
  have hp : (2 : ℤ) ^ (x.expo + 1074).toNat ≤ 2 ^ 2045 :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have hp0 : (0 : ℤ) < 2 ^ (x.expo + 1074).toNat := by positivity
  calc (x.mant : ℤ) * 2 ^ (x.expo + 1074).toNat < 2 ^ 53 * 2 ^ (x.expo + 1074).toNat :=
        mul_lt_mul_of_pos_right hm hp0
    _ ≤ 2 ^ 53 * 2 ^ 2045 := mul_le_mul_of_nonneg_left hp (by positivity)
    _ = countBound := by rw [countBound_def, Nat.cast_pow, Nat.cast_ofNat, ← pow_add]

/-- A datum whose bits below the sign are zero (either zero) counts zero. -/
theorem count_zero (x : F64) (h : x.repr.toNat % 2 ^ 63 = 0) : count x = 0 := by
  have hd := Nat.div_add_mod x.repr.toNat (2 ^ 63)
  rw [h, Nat.add_zero] at hd
  have hF0 : x.fracField = 0 := by
    show x.repr.toNat % 2 ^ 52 = 0
    rw [← hd, show (2 : ℕ) ^ 63 = 2 ^ 52 * 2 ^ 11 by norm_num, mul_assoc, Nat.mul_mod_right]
  have hE0 : x.expField = 0 := by
    show x.repr.toNat / 2 ^ 52 % 2 ^ 11 = 0
    rw [← hd, show (2 : ℕ) ^ 63 = 2 ^ 52 * 2 ^ 11 by norm_num, mul_assoc,
      Nat.mul_div_cancel_left _ (by positivity), Nat.mul_mod_right]
  have hm : x.mant = 0 := by rw [IEEEFloat.mant, if_pos' hE0, hF0]
  rw [count, hm]
  simp

theorem count_scaled_abs (x : F64) (k : ℕ) :
    |count x * 2 ^ k| = (x.mant : ℤ) * 2 ^ ((x.expo + 1074).toNat + k) := by
  unfold count
  rw [pow_add]
  split_ifs <;> simp [abs_mul, mul_assoc]

/-- A count whose significand's `w` bits, shifted, stay below bit 2098 stays below `2^2098`. -/
theorem count_scaled_lt (x : F64) (k w : ℕ) (hw : x.mant < 2 ^ w)
    (h : (x.expo + 1074).toNat + k + w ≤ 2098) : |count x * 2 ^ k| < countBound := by
  rw [count_scaled_abs]
  have hm : (x.mant : ℤ) < 2 ^ w := by exact_mod_cast hw
  have hp0 : (0 : ℤ) < 2 ^ ((x.expo + 1074).toNat + k) := by positivity
  calc (x.mant : ℤ) * 2 ^ ((x.expo + 1074).toNat + k)
      < 2 ^ w * 2 ^ ((x.expo + 1074).toNat + k) := mul_lt_mul_of_pos_right hm hp0
    _ ≤ 2 ^ 2098 := by rw [← pow_add]; exact pow_le_pow_right₀ (by norm_num) (by omega)
    _ = countBound := by rw [countBound_def, Nat.cast_pow, Nat.cast_ofNat]

/-- A nonzero count whose significand's top bit, shifted, reaches bit 2098 is at least `2^2098`. -/
theorem count_scaled_ge (x : F64) (k : ℕ) (hm : x.mant ≠ 0)
    (h : 2098 ≤ (x.expo + 1074).toNat + k + Nat.log 2 x.mant) :
    countBound ≤ |count x * 2 ^ k| := by
  rw [count_scaled_abs]
  have hlo : ((2 ^ Nat.log 2 x.mant : ℕ) : ℤ) ≤ x.mant := by
    exact_mod_cast Nat.pow_log_le_self 2 hm
  push_cast at hlo
  calc (countBound : ℤ) = 2 ^ 2098 := by rw [countBound_def, Nat.cast_pow, Nat.cast_ofNat]
    _ ≤ 2 ^ (Nat.log 2 x.mant + ((x.expo + 1074).toNat + k)) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
    _ = 2 ^ Nat.log 2 x.mant * 2 ^ ((x.expo + 1074).toNat + k) := pow_add _ _ _
    _ ≤ (x.mant : ℤ) * 2 ^ ((x.expo + 1074).toNat + k) :=
        mul_le_mul_of_nonneg_right hlo (by positivity)

/-- A datum with a bit below the sign set has a nonzero significand. -/
theorem mant_ne_zero (x : F64) (h : x.repr.toNat % 2 ^ 63 ≠ 0) : x.mant ≠ 0 := by
  have hd := Nat.div_add_mod x.repr.toNat (2 ^ 52)
  have hq := Nat.div_add_mod (x.repr.toNat / 2 ^ 52) (2 ^ 11)
  show (if x.expField = 0 then x.fracField else x.fracField + 2 ^ 52) ≠ 0
  split_ifs with hE
  · have hE' : x.repr.toNat / 2 ^ 52 % 2 ^ 11 = 0 := hE
    show x.repr.toNat % 2 ^ 52 ≠ 0
    intro hF
    apply h
    rw [hE', Nat.add_zero] at hq
    rw [hF, Nat.add_zero, ← hq, ← mul_assoc, ← pow_add] at hd
    rw [← hd]
    exact Nat.mul_mod_right _ _
  · omega

/-- `add_scaled(x, t)`: a finite `x`'s count times `2^t` into the limbs, modulo `2^2176`, where
it stays below `2^2098` (`2^1024`), else an infinity of `x`'s sign into the non-finite sum; any
other `x` added in IEEE arithmetic to the non-finite sum. -/
theorem exact_add_scaled_spec (s : exact.ExactSum) (x : F64) (k : Std.Usize) :
    s.add_scaled x k ⦃ r => if x.isFinite then
        r.terms = core.num.U64.saturating_add s.terms 1#u64 ∧
        ((r.non_finite = s.non_finite ∧ |count x * 2 ^ k.val| < countBound ∧
          (limbsVal r.limbs.val : ℤ) =
            (limbsVal s.limbs.val + count x * 2 ^ k.val) % (limbsMod : ℤ)) ∨
        (countBound ≤ |count x * 2 ^ k.val| ∧ r.limbs = s.limbs ∧
          r.non_finite = IEEEFloat.add s.non_finite (IEEEFloat.inf x.sign)))
      else r.limbs = s.limbs ∧ r.non_finite = IEEEFloat.add s.non_finite x ∧
        r.terms = s.terms ⦄ := by
  unfold exact.ExactSum.add_scaled
  simp only [lift, bind_ok, core.f64.F64.to_bits, core.f64.is_finite]
  by_cases hfin : x.isFinite = true
  swap
  · simp [hfin]
  simp only [hfin, ↓reduceIte]
  have hr64 : x.repr.toNat < 2 ^ 64 := x.repr.isLt
  -- A zero of either sign returns the sum unchanged.
  apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 63#i32 (by decide) (by decide))
  rintro t ⟨ht, -⟩
  have htv : t.val = 2 ^ 63 := by
    rw [ht, i32_63, u64size, Nat.shiftLeft_eq]; simp
  apply WP.spec_bind (core.num.U64.is_multiple_of.spec ⟨x.repr⟩ t)
  intro z hz
  by_cases hz0 : x.repr.toNat % 2 ^ 63 = 0
  · rw [if_pos' (show z = true by rw [hz, htv]; exact hz0)]
    rw [WP.spec_ok]
    refine ⟨rfl, Or.inl ⟨rfl, ?_, by rw [count_zero x hz0, zero_mul, add_zero, emod_limbs]⟩⟩
    rw [count_zero x hz0, zero_mul, abs_zero, countBound_def]
    positivity
  rw [if_neg' (show ¬ z = true by rw [hz, htv]; exact hz0)]
  apply WP.spec_bind (U64.ShiftRight_IScalar_spec ⟨x.repr⟩ 52#i32 (by decide) (by decide))
  rintro i ⟨hi, -⟩
  step as ⟨biased, hbiased⟩
  apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 52#i32 (by decide) (by decide))
  rintro i1 ⟨hi1, -⟩
  have hi1v : i1.val = 2 ^ 52 := by
    rw [hi1, i32_52, u64size, Nat.shiftLeft_eq]; simp
  step as ⟨fraction, hfraction⟩
  have hE : biased.val = x.expField := by
    rw [hbiased, hi, i32_52, Nat.shiftRight_eq_div_pow]; rfl
  have hF : fraction.val = x.fracField := by
    rw [hfraction, hi1v]; rfl
  have hFl : fraction.val < 2 ^ 52 := by rw [hF]; exact Nat.mod_lt _ (by positivity)
  have hEl := expField_lt x
  have hEf := expField_finite hfin
  apply WP.spec_bind (Pₘ := fun (p : Std.U64 × Std.Usize) => p.1.val = x.mant ∧
    (p.2.val : ℤ) = x.expo + 1074 ∧ p.2.val ≤ 2045)
  · split
    · rename_i h0
      have hb0 : x.expField = 0 := by rw [← hE, u64_eq_lit.mp h0]; rfl
      simp only [WP.spec_ok]
      refine ⟨?_, ?_, by simp⟩
      · rw [hF]; simp [IEEEFloat.mant, hb0]
      · simp [IEEEFloat.expo, hb0, qmin64]
    · rename_i h0
      have hb0 : x.expField ≠ 0 := fun e => h0 (u64_eq_lit.mpr (by rw [hE, e]; rfl))
      have hb1 : 1 ≤ biased.val := by rw [hE]; omega
      step as ⟨i2, hi2⟩
      step as ⟨i3, hi3⟩
      have hi3l : i3.val ≤ Usize.max :=
        le_trans (show i3.val ≤ U32.max by rw [U32.max_eq]; omega) Rime.Canon.u32_le_usize
      rw [cast_usize_val i3 hi3l]
      refine ⟨?_, ?_, by omega⟩
      · rw [hi2, hF, hi1v]
        simp only [IEEEFloat.mant, hb0, ↓reduceIte]
      · simp only [IEEEFloat.expo, hb0, ↓reduceIte, qmin64]
        omega
  · rintro ⟨sig, sh0⟩ ⟨hsig, hsh0, hsh045⟩
    dsimp only at hsig hsh0 hsh045 ⊢
    have hsig53 : sig.val < 2 ^ 53 := by rw [hsig]; exact mant_lt x
    have hsig0 : sig.val ≠ 0 := by rw [hsig]; exact mant_ne_zero x hz0
    have hlog : Nat.log 2 sig.val < 53 := Nat.log_lt_of_lt_pow hsig0 hsig53
    have hlz := leading_zeros_val sig hsig0
    -- The significand's `width` bits: its top bit's place and one.
    step as ⟨w32, hw32⟩
    have hw : w32.val = Nat.log 2 sig.val + 1 := by rw [hw32, hlz]; omega
    have hwl : w32.val ≤ Usize.max :=
      le_trans (show w32.val ≤ U32.max by rw [U32.max_eq]; omega) Rime.Canon.u32_le_usize
    have hcw := cast_usize_val w32 hwl
    step as ⟨room0, hroom0⟩
    step as ⟨room, hroom⟩
    have hsh0' : (x.expo + 1074).toNat = sh0.val := by rw [← hsh0]; rfl
    have hmant : sig.val = x.mant := hsig
    by_cases hov : room < k
    · -- Past `2^1024`: an infinity of `x`'s sign joins the non-finite sum.
      rw [if_pos' hov]
      apply WP.spec_bind (U64.ShiftRight_IScalar_spec ⟨x.repr⟩ 63#i32 (by decide) (by decide))
      rintro sg ⟨hsg, -⟩
      have hsgv : sg.val = x.repr.toNat / 2 ^ 63 := by
        rw [hsg, i32_63, Nat.shiftRight_eq_div_pow]; rfl
      have hgt : countBound ≤ |count x * 2 ^ k.val| := by
        have := (UScalar.lt_equiv _ _).mp hov
        refine count_scaled_ge x k.val (by rw [← hmant]; exact hsig0) ?_
        rw [← hmant]
        omega
      split
      · rename_i hs0
        have hsign : x.sign = false := by
          have : sg.val = 0 := by rw [u64_eq_lit.mp hs0]; rfl
          show decide (2 ^ 63 ≤ x.repr.toNat) = false
          exact decide_eq_false (by omega)
        simp only [core.f64.F64.INFINITY, bind_ok, WP.spec_ok]
        exact ⟨by trivial, Or.inr ⟨hgt, trivial, by rw [hsign]⟩⟩
      · rename_i hs0
        have hsign : x.sign = true := by
          have : sg.val ≠ 0 := fun e => hs0 (u64_eq_lit.mpr (by rw [e]; rfl))
          show decide (2 ^ 63 ≤ x.repr.toNat) = true
          exact decide_eq_true (by omega)
        simp only [core.f64.F64.NEG_INFINITY, bind_ok, WP.spec_ok]
        exact ⟨by trivial, Or.inr ⟨hgt, trivial, by rw [hsign]⟩⟩
    rw [if_neg' hov]
    have hroomv : k.val + Nat.log 2 sig.val + 1 ≤ 2098 - sh0.val := by
      have := (UScalar.lt_equiv _ _).not.mp hov; omega
    step as ⟨sh, hsh1⟩
    have hsh : (sh.val : ℤ) = x.expo + 1074 + k.val := by rw [hsh1]; push_cast; omega
    have hsh45 : sh.val ≤ 2097 := by omega
    step as ⟨limb, hlimb⟩
    step as ⟨off, hoff⟩
    have hoff64 : off.val < 64 := by omega
    apply WP.spec_bind (U64.ShiftLeft_spec sig off hoff64)
    rintro low ⟨hlow, -⟩
    apply WP.spec_bind (Pₘ := fun (h : Std.U64) => h.val = sig.val * 2 ^ off.val / 2 ^ 64)
    · split
      · rename_i ho
        have ho' : off.val = 0 := by rw [usize_eq_lit.mp ho]; rfl
        simp only [WP.spec_ok]
        rw [ho', pow_zero, mul_one, Nat.div_eq_of_lt (by omega)]
        rfl
      · rename_i ho
        have ho' : off.val ≠ 0 := fun e => ho (usize_eq_lit.mpr (by rw [e]; rfl))
        step as ⟨k, hk⟩
        apply WP.spec_mono (U64.ShiftRight_spec sig k (by omega))
        rintro h ⟨hh, -⟩
        rw [hh, hk, Nat.shiftRight_eq_div_pow,
          show (2 : ℕ) ^ 64 = 2 ^ (64 - off.val) * 2 ^ off.val by
            rw [← pow_add]; congr 1; omega,
          Nat.mul_div_mul_right _ _ (by positivity)]
    · intro high hhigh
      apply WP.spec_bind (U64.ShiftRight_IScalar_spec ⟨x.repr⟩ 63#i32 (by decide) (by decide))
      rintro sg ⟨hsg, -⟩
      have hsgv : sg.val = x.repr.toNat / 2 ^ 63 := by
        rw [hsg, i32_63, Nat.shiftRight_eq_div_pow]; rfl
      have hlh : low.val + 2 ^ 64 * high.val = sig.val * 2 ^ off.val := by
        rw [hlow, hhigh, u64size, Nat.shiftLeft_eq]; exact Nat.mod_add_div _ _
      have hlhZ : (low.val : ℤ) + 2 ^ 64 * high.val = sig.val * 2 ^ off.val := by
        exact_mod_cast hlh
      have hpowZ : (2 : ℤ) ^ off.val * 2 ^ (64 * limb.val) = 2 ^ sh.val := by
        rw [← pow_add, hoff, hlimb]; congr 1; omega
      have hval : ((low.val : ℤ) + 2 ^ 64 * high.val) * 2 ^ (64 * limb.val) =
          sig.val * 2 ^ sh.val := by
        rw [hlhZ, mul_assoc, hpowZ]
      have hsh' : (x.expo + 1074).toNat + k.val = sh.val := by
        have h' : (x.expo + 1074).toNat = sh0.val := by rw [← hsh0]; rfl
        omega
      have hlimb33 : limb.val + 1 < 34 := by omega
      have hfit := count_scaled_lt x k.val (Nat.log 2 sig.val + 1)
        (by rw [← hmant]; exact Nat.lt_pow_succ_log_self (by norm_num) _) (by omega)
      split
      · rename_i hs0
        have hsign : x.sign = false := by
          have : sg.val = 0 := by rw [u64_eq_lit.mp hs0]; rfl
          show decide (2 ^ 63 ≤ x.repr.toNat) = false
          exact decide_eq_false (by omega)
        apply WP.spec_mono (add_at_spec _ limb low high hlimb33)
        rintro r ⟨h1, ht, h2⟩
        refine ⟨ht, Or.inl ⟨h1, hfit, ?_⟩⟩
        rw [h2, hval]
        congr 2
        unfold count
        rw [hsign, ← hsh', pow_add, ← hsig]
        simp only [Bool.false_eq_true, ↓reduceIte, one_mul]
        ring
      · rename_i hs0
        have hsign : x.sign = true := by
          have : sg.val ≠ 0 := fun e => hs0 (u64_eq_lit.mpr (by rw [e]; rfl))
          show decide (2 ^ 63 ≤ x.repr.toNat) = true
          exact decide_eq_true (by omega)
        apply WP.spec_mono (subtract_at_spec _ limb low high hlimb33)
        rintro r ⟨h1, ht, h2⟩
        refine ⟨ht, Or.inl ⟨h1, hfit, ?_⟩⟩
        rw [h2, hval]
        congr 1
        unfold count
        rw [hsign, ← hsh', pow_add, ← hsig]
        simp only [↓reduceIte]
        ring


/-- `add(x)`: a finite `x`'s count into the limbs, modulo `2^2176`; any other `x` added in IEEE
arithmetic to the non-finite sum. -/
theorem exact_add_spec (s : exact.ExactSum) (x : F64) :
    s.add x ⦃ r => if x.isFinite then r.non_finite = s.non_finite ∧
        (limbsVal r.limbs.val : ℤ) = (limbsVal s.limbs.val + count x) % (limbsMod : ℤ)
      else r.limbs = s.limbs ∧ r.non_finite = IEEEFloat.add s.non_finite x ⦄ := by
  unfold exact.ExactSum.add
  apply WP.spec_mono (exact_add_scaled_spec s x 0#usize)
  intro r hr
  have h0 : (0#usize).val = 0 := rfl
  split
  · rename_i hfin
    rw [if_pos' hfin] at hr
    rcases hr.2 with ⟨h1, -, h2⟩ | ⟨hgt, -⟩
    · rw [h0, pow_zero, mul_one] at h2
      exact ⟨h1, h2⟩
    · rw [h0, pow_zero, mul_one] at hgt
      exact absurd hgt (not_le.mpr (count_abs x hfin))
  · rename_i hfin
    rw [if_neg' hfin] at hr
    exact ⟨hr.1, hr.2.1⟩

/-- `merge(other)` adds `other`'s limbs to the sum's, modulo `2^2176`, and its non-finite sum in
IEEE arithmetic. -/
theorem exact_merge_spec (s o : exact.ExactSum) :
    s.merge o ⦃ r => r.non_finite = IEEEFloat.add s.non_finite o.non_finite ∧
      r.terms = core.num.U64.saturating_add s.terms o.terms ∧
      (limbsVal r.limbs.val : ℤ) =
        (limbsVal s.limbs.val + limbsVal o.limbs.val) % (limbsMod : ℤ) ⦄ := by
  unfold exact.ExactSum.merge
  apply WP.spec_bind (Pₘ := fun (st : exact.ExactSum × exact.ExactSum) => st.2 = o ∧
    st.1.non_finite = s.non_finite ∧ st.1.terms = s.terms ∧
    (limbsVal st.1.limbs.val : ℤ) = (limbsVal s.limbs.val + limbsVal o.limbs.val) % (limbsMod : ℤ))
  · unfold exact.ExactSum.merge_loop
    apply loop.spec_decr_nat
      (fun (st : exact.ExactSum × Std.U64 × Std.Usize) => 34 - st.2.2.val)
      (fun st => st.2.2.val ≤ 34 ∧ st.2.1.val ≤ 1 ∧ st.1.non_finite = s.non_finite ∧
        st.1.terms = s.terms ∧
        (∀ j, st.2.2.val ≤ j → j < 34 → st.1.limbs.val[j]! = s.limbs.val[j]!) ∧
        (limbsVal st.1.limbs.val : ℤ) + st.2.1.val * 2 ^ (64 * st.2.2.val) =
          limbsVal s.limbs.val + ((limbsVal o.limbs.val % 2 ^ (64 * st.2.2.val) : ℕ) : ℤ))
    · rintro ⟨a, c, i⟩ ⟨hi34, hc1, hnf, hterms, hsame, hinv⟩
      dsimp only at hi34 hc1 hnf hterms hsame hinv ⊢
      unfold exact.ExactSum.merge_loop.body
      simp only [exact.SUM_LIMBS, lift, bind_ok]
      split
      · rename_i hlt
        have hi : i.val < 34 := by scalar_tac
        apply WP.spec_bind (Array.index_usize_spec a.limbs i (by rw [limbs_len]; exact hi))
        intro x hx
        apply WP.spec_bind (Array.index_usize_spec o.limbs i (by rw [limbs_len]; exact hi))
        intro y hy
        have hx' : a.limbs.val[i.val]! = x := by rw [hx, limbs_get a.limbs i.val hi]
        have hy' : o.limbs.val[i.val]! = y := by rw [hy, limbs_get o.limbs i.val hi]
        have hxl := u64_lt x
        have hyl := u64_lt y
        set sm := core.num.U64.wrapping_add x y with hsm
        have hsmv : sm.val = (x.val + y.val) % 2 ^ 64 := wadd_val x y
        set tot := core.num.U64.wrapping_add sm c with htot
        have htotv : tot.val = (sm.val + c.val) % 2 ^ 64 := wadd_val sm c
        apply WP.spec_bind (Array.update_spec a.limbs i tot (by rw [limbs_len]; exact hi))
        intro a1 ha1
        have hb1 := fromBool_lt sm x
        have hb2 := fromBool_lt tot sm
        have hb1' : (core.convert.num.FromU64Bool.from (decide (sm < x))).val ≤ 1 := by
          rw [hb1]; split <;> omega
        have hb2' : (core.convert.num.FromU64Bool.from (decide (tot < sm))).val ≤ 1 := by
          rw [hb2]; split <;> omega
        step as ⟨c1, hc1v⟩
        step as ⟨i1, hi1⟩
        have hkey : tot.val + c1.val * 2 ^ 64 = x.val + y.val + c.val := by
          rw [hc1v, hb1, hb2]; split_ifs <;> omega
        have hmodsplit : limbsVal o.limbs.val % 2 ^ (64 * (i.val + 1)) =
            limbsVal o.limbs.val % 2 ^ (64 * i.val) + 2 ^ (64 * i.val) * y.val := by
          have h := limbsVal_mod o.limbs.val i.val 64 (by rw [limbs_length]; exact hi) le_rfl
          rw [limbsVal_take, hy', Nat.mod_eq_of_lt hyl] at h
          rw [show 64 * (i.val + 1) = 64 * i.val + 64 by ring, h]
        have hset := limbsVal_set a.limbs.val i.val tot (by rw [limbs_length]; exact hi)
        rw [hx'] at hset
        have hkeyZ : (tot.val : ℤ) + c1.val * 2 ^ 64 = x.val + y.val + c.val := by
          exact_mod_cast hkey
        refine ⟨?_, ?_, hnf, hterms, ?_, ?_, ?_⟩
        · omega
        · rw [hc1v, hb1, hb2]; split_ifs <;> omega
        · intro j hj1 hj2
          rw [ha1, array_get!_set a.limbs i tot j (by rw [limbs_len]; exact hi),
            if_neg' (show j ≠ i.val by omega)]
          exact hsame j (by omega) hj2
        · rw [ha1, Array.set_val_eq, hi1, hset, hmodsplit]
          rw [← hx'] at hkeyZ
          push_cast at hinv ⊢
          rw [hx'] at hkeyZ
          linear_combination hinv + (2 : ℤ) ^ (64 * i.val) * hkeyZ
        · omega
      · rename_i hge
        have hi' : i.val = 34 := by scalar_tac
        simp only [WP.spec_ok]
        refine ⟨trivial, hnf, hterms, ?_⟩
        rw [hi', ← limbsMod_def, Nat.mod_eq_of_lt (limbs_lt o.limbs), ← limbsModZ] at hinv
        rw [show (limbsVal s.limbs.val : ℤ) + limbsVal o.limbs.val =
            limbsVal a.limbs.val + c.val * (limbsMod : ℤ) by linear_combination (-1 : ℤ) * hinv,
          Int.add_mul_emod_self_right, emod_limbs]
    · refine ⟨by simp, by simp, rfl, rfl, fun _ _ _ => rfl, ?_⟩
      simp
  · rintro ⟨r, o1⟩ ⟨ho1, hnf, hterms, hval⟩
    dsimp only at ho1 hnf hterms hval
    subst ho1
    show (lift (core.num.U64.saturating_add r.terms o1.terms) >>= fun _ => ok _) ⦃ _ ⦄
    rw [lift]
    apply WP.spec_bind (Pₘ := fun i => i = core.num.U64.saturating_add r.terms o1.terms)
    · rw [WP.spec_ok]
    · intro i hi
      rw [WP.spec_ok]
      exact ⟨by rw [hnf], by rw [hi, hterms], hval⟩

/-- `is_negative()`: the limbs' two's complement sign. -/
theorem exact_is_negative_spec (s : exact.ExactSum) :
    s.is_negative ⦃ b => (b = true ↔ halfMod ≤ limbsVal s.limbs.val) ⦄ := by
  unfold exact.ExactSum.is_negative
  simp only [exact.SUM_LIMBS]
  set S := limbsVal s.limbs.val with hS
  have hSlt : S < limbsMod := limbs_lt s.limbs
  have hhalf := limbsMod_half
  step as ⟨i33, hi33⟩
  have hi33' : i33.val = 33 := by scalar_tac
  apply WP.spec_bind (Array.index_usize_spec s.limbs i33 (by rw [limbs_len]; omega))
  intro t ht
  have ht' : t.val = S / 2 ^ (64 * 33) := by
    have h := limbsVal_digit s.limbs.val 33 (by rw [limbs_length]; omega)
    have hlt : S / 2 ^ (64 * 33) < 2 ^ 64 := by
      apply Nat.div_lt_of_lt_mul
      rw [← pow_add, show 64 * 33 + 64 = 64 * 34 from rfl, ← limbsMod_def]
      exact hSlt
    rw [ht, limbs_get s.limbs i33.val (by omega), hi33', ← h, Nat.mod_eq_of_lt hlt]
  apply WP.spec_bind (U64.ShiftRight_IScalar_spec t 63#i32 (by decide) (by decide))
  rintro ng ⟨hng, -⟩
  have hngv : ng.val = if halfMod ≤ S then 1 else 0 := by
    rw [hng, i32_63, Nat.shiftRight_eq_div_pow, ht', Nat.div_div_eq_div_mul, ← pow_add,
      show 64 * 33 + 63 = 64 * 34 - 1 from rfl, ← halfMod_def]
    split
    · exact Nat.div_eq_of_lt_le (by omega) (by omega)
    · exact Nat.div_eq_of_lt (by omega)
  rw [WP.spec_ok, decide_eq_true_iff, u64_eq_lit, hngv]
  split
  · rename_i h
    exact ⟨fun _ => h, fun _ => rfl⟩
  · rename_i h
    exact ⟨fun e => absurd e (by decide), fun e => absurd e h⟩

/-- `is_zero()`: whether the limbs' number is zero. -/
theorem exact_is_zero_spec (s : exact.ExactSum) :
    s.is_zero ⦃ b => (b = true ↔ limbsVal s.limbs.val = 0) ⦄ := by
  unfold exact.ExactSum.is_zero exact.ExactSum.is_zero_loop
  apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => i.val ≤ 34 ∧
    (∀ j < i.val, (s.limbs.val[j]!).val = 0) ∧ (i.val < 34 → (s.limbs.val[i.val]!).val ≠ 0))
  · apply loop.spec_decr_nat (fun (i : Std.Usize) => 34 - i.val)
      (fun i => i.val ≤ 34 ∧ ∀ j < i.val, (s.limbs.val[j]!).val = 0)
    · rintro i ⟨hi, hall⟩
      unfold exact.ExactSum.is_zero_loop.body
      simp only [exact.SUM_LIMBS]
      split
      · rename_i hlt
        have hi' : i.val < 34 := by scalar_tac
        apply WP.spec_bind (Array.index_usize_spec s.limbs i (by rw [limbs_len]; exact hi'))
        intro x hx
        have hx' : s.limbs.val[i.val]! = x := by rw [hx, limbs_get s.limbs i.val hi']
        split
        · rename_i h0
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          by_cases hji : j = i.val
          · rw [hji, hx', u64_eq_lit.mp h0]; rfl
          · exact hall j (by omega)
        · rename_i h0
          rw [WP.spec_ok]
          refine ⟨hi, hall, fun _ => ?_⟩
          rw [hx']
          exact fun e => h0 (u64_eq_lit.mpr (by rw [e]; rfl))
      · rename_i hge
        have hi' : i.val = 34 := by scalar_tac
        rw [WP.spec_ok]
        exact ⟨hi, hall, fun h => by omega⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro i ⟨hi, hall, hne⟩
    have hS : exact.SUM_LIMBS.val = 34 := by simp [exact.SUM_LIMBS]
    rw [WP.spec_ok, decide_eq_true_iff, usize_eq_lit, limbsVal_eq_zero]
    constructor
    · intro h34 x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hx
      have := hall j (by rw [limbs_length] at hj; omega)
      rwa [getElem!_pos _ j hj] at this
    · intro hz
      by_contra h34
      have hlt : i.val < 34 := by omega
      exact hne hlt (hz _ (by
        rw [getElem!_pos _ i.val (by rw [limbs_length]; exact hlt)]
        exact List.getElem_mem _))

/-! ## Finishing -/

/-- `negate` negates the limbs' number modulo `2^2176`. -/
theorem negate_spec (l : Limbs) :
    exact.negate l ⦃ r => (limbsVal r.val : ℤ) = (-(limbsVal l.val : ℤ)) % (limbsMod : ℤ) ⦄ := by
  have hmax : core.num.U64.MAX.val = 2 ^ 64 - 1 := by simp [core.num.U64.MAX, U64.rMax]
  unfold exact.negate exact.negate_loop
  apply loop.spec_decr_nat (fun (s : Limbs × Std.U64 × Std.Usize) => 34 - s.2.2.val)
    (fun s => s.2.2.val ≤ 34 ∧ s.2.1.val ≤ 1 ∧
      (∀ j, s.2.2.val ≤ j → j < 34 → s.1.val[j]! = l.val[j]!) ∧
      (limbsVal s.1.val : ℤ) + s.2.1.val * 2 ^ (64 * s.2.2.val) =
        2 ^ (64 * s.2.2.val) + limbsVal l.val -
          2 * ((limbsVal l.val % 2 ^ (64 * s.2.2.val) : ℕ) : ℤ))
  · rintro ⟨a, c, i⟩ ⟨hi34, hc1, hsame, hinv⟩
    dsimp only at hi34 hc1 hsame hinv ⊢
    unfold exact.negate_loop.body
    simp only [exact.SUM_LIMBS, lift, bind_ok]
    split
    · rename_i hlt
      have hi : i.val < 34 := by scalar_tac
      apply WP.spec_bind (Array.index_usize_spec a i (by rw [limbs_len]; exact hi))
      intro x hx
      have hx' : a.val[i.val]! = x := by rw [hx, limbs_get a i.val hi]
      have hxl := u64_lt x
      step as ⟨nx, hnx, _⟩
      have hyv : nx.val = 2 ^ 64 - 1 - x.val := by rw [hnx, U64.rMax]; omega
      set w := core.num.U64.wrapping_add nx c with hw
      have hwv : w.val = (nx.val + c.val) % 2 ^ 64 := wadd_val nx c
      apply WP.spec_bind (Pₘ := fun (c1 : Std.U64) => w.val + c1.val * 2 ^ 64 = nx.val + c.val ∧
        c1.val ≤ 1)
      · split
        · rename_i h1
          have h1' : c.val = 1 := by rw [u64_eq_lit.mp h1]; rfl
          simp only [WP.spec_ok]
          rw [fromBool_zero]
          split_ifs <;> omega
        · rename_i h1
          have h1' : c.val = 0 := by
            have : c.val ≠ 1 := fun e => h1 (u64_eq_lit.mpr (by rw [e]; rfl))
            omega
          simp only [WP.spec_ok]
          omega
      · rintro c1 ⟨hc1a, hc1b⟩
        apply WP.spec_bind (Array.update_spec a i w (by rw [limbs_len]; exact hi))
        intro a1 ha1
        step as ⟨i1, hi1⟩
        have hmodsplit : limbsVal l.val % 2 ^ (64 * (i.val + 1)) =
            limbsVal l.val % 2 ^ (64 * i.val) + 2 ^ (64 * i.val) * x.val := by
          have h := limbsVal_mod l.val i.val 64 (by rw [limbs_length]; exact hi) le_rfl
          rw [limbsVal_take, ← hsame i.val le_rfl hi, hx', Nat.mod_eq_of_lt hxl] at h
          rw [show 64 * (i.val + 1) = 64 * i.val + 64 by ring, h]
        have hset := limbsVal_set a.val i.val w (by rw [limbs_length]; exact hi)
        rw [hx'] at hset
        have hc1Z : (w.val : ℤ) + c1.val * 2 ^ 64 = 2 ^ 64 - 1 - x.val + c.val := by
          rw [hyv] at hc1a; omega
        refine ⟨?_, ?_, ?_, ?_, ?_⟩
        · omega
        · exact hc1b
        · intro j hj1 hj2
          rw [ha1, array_get!_set a i w j (by rw [limbs_len]; exact hi),
            if_neg' (show j ≠ i.val by omega)]
          exact hsame j (by omega) hj2
        · rw [ha1, Array.set_val_eq, hi1, hset, hmodsplit]
          push_cast at hinv ⊢
          linear_combination hinv + (2 : ℤ) ^ (64 * i.val) * hc1Z
        · omega
    · rename_i hge
      have hi' : i.val = 34 := by scalar_tac
      simp only [WP.spec_ok]
      rw [hi', ← limbsMod_def, Nat.mod_eq_of_lt (limbs_lt l), ← limbsModZ] at hinv
      rw [show -(limbsVal l.val : ℤ) = limbsVal a.val + (c.val - 1) * (limbsMod : ℤ) by
          linear_combination (-1 : ℤ) * hinv, Int.add_mul_emod_self_right, emod_limbs]
  · refine ⟨by simp, by simp, fun _ _ _ => rfl, ?_⟩
    simp [add_comm]

/-- `finish`'s scan for the top nonzero limb. -/
theorem finish_loop_spec (m : Limbs) :
    exact.ExactSum.finish_loop m 34#usize ⦃ top => top.val ≤ 34 ∧
      (∀ j, top.val ≤ j → j < 34 → (m.val[j]!).val = 0) ∧
      (0 < top.val → (m.val[top.val - 1]!).val ≠ 0) ⦄ := by
  unfold exact.ExactSum.finish_loop
  apply loop.spec_decr_nat (fun (t : Std.Usize) => t.val)
    (fun t => t.val ≤ 34 ∧ ∀ j, t.val ≤ j → j < 34 → (m.val[j]!).val = 0)
  · rintro t ⟨ht34, hz⟩
    unfold exact.ExactSum.finish_loop.body
    split
    · rename_i hpos
      have hp : 0 < t.val := by scalar_tac
      step as ⟨t1, ht1⟩
      apply WP.spec_bind (Array.index_usize_spec m t1 (by rw [limbs_len]; omega))
      intro x hx
      have hx' : m.val[t1.val]! = x := by rw [hx, limbs_get m t1.val (by omega)]
      split
      · rename_i h0
        have h0' : x.val = 0 := by rw [u64_eq_lit.mp h0]; rfl
        simp only [WP.spec_ok]
        refine ⟨?_, ?_, ?_⟩
        · omega
        · intro j hj1 hj2
          by_cases hj : j = t1.val
          · rw [hj, hx', h0']
          · exact hz j (by omega) hj2
        · omega
      · rename_i h0
        have h0' : x.val ≠ 0 := fun e => h0 (u64_eq_lit.mpr (by rw [e]; rfl))
        simp only [WP.spec_ok]
        refine ⟨ht34, hz, fun _ => ?_⟩
        rw [show t.val - 1 = t1.val by omega, hx']
        exact h0'
    · rename_i hpos
      have hp : t.val = 0 := by scalar_tac
      simp only [WP.spec_ok]
      exact ⟨ht34, hz, fun h => absurd h (by omega)⟩
  · exact ⟨by simp, fun j hj1 hj2 => absurd hj2 (by simp at hj1; omega)⟩

/-- `bits_from(limbs, from)`: the number's 64 bits from bit `from`. -/
theorem bits_from_spec (l : Limbs) (fr : Std.Usize) (h : fr.val < 2176) :
    exact.bits_from l fr ⦃ r => r.val = limbsVal l.val / 2 ^ fr.val % 2 ^ 64 ⦄ := by
  unfold exact.bits_from
  simp only [exact.SUM_LIMBS]
  step as ⟨q, hq⟩
  step as ⟨r, hr⟩
  have hq34 : q.val < 34 := by omega
  have hr64 : r.val < 64 := by omega
  have hfr : fr.val = 64 * q.val + r.val := by omega
  apply WP.spec_bind (Array.index_usize_spec l q (by rw [limbs_len]; exact hq34))
  intro a ha
  have ha' : l.val[q.val]! = a := by rw [ha, limbs_get l q.val hq34]
  apply WP.spec_bind (U64.ShiftRight_spec a r hr64)
  rintro low ⟨hlow, -⟩
  have hlowv : low.val = a.val / 2 ^ r.val := by rw [hlow, Nat.shiftRight_eq_div_pow]
  have hdig := limbsVal_digit l.val q.val (by rw [limbs_length]; exact hq34)
  rw [ha'] at hdig
  split
  · rename_i hr0
    have hr0' : r.val = 0 := by rw [usize_eq_lit.mp hr0]; rfl
    simp only [WP.spec_ok]
    rw [hlowv, hr0', pow_zero, Nat.div_one, hfr, hr0', Nat.add_zero, ← hdig]
  · rename_i hr0
    have hr0' : r.val ≠ 0 := fun e => hr0 (usize_eq_lit.mpr (by rw [e]; rfl))
    step as ⟨q1, hq1⟩
    split
    · rename_i htop
      have hq33 : q.val = 33 := by
        have : q1.val = 34 := by rw [usize_eq_lit.mp htop]; rfl
        omega
      simp only [WP.spec_ok]
      rw [hq33] at hdig
      have hlt : limbsVal l.val / 2 ^ (64 * 33) < 2 ^ 64 :=
        Nat.div_lt_of_lt_mul (by
          rw [← pow_add, show 64 * 33 + 64 = 64 * 34 from rfl, ← limbsMod_def]
          exact limbs_lt l)
      rw [Nat.mod_eq_of_lt hlt] at hdig
      rw [hlowv, hfr, hq33, pow_add, ← Nat.div_div_eq_div_mul, hdig,
        Nat.mod_eq_of_lt (lt_of_le_of_lt (Nat.div_le_self _ _) (u64_lt a))]
    · rename_i htop
      have hq33 : q.val + 1 < 34 := by
        have : q1.val ≠ 34 := fun e => htop (usize_eq_lit.mpr (by rw [e]; rfl))
        omega
      apply WP.spec_bind (Array.index_usize_spec l q1 (by rw [limbs_len]; omega))
      intro b hb
      have hb' : l.val[q.val + 1]! = b := by rw [hb, limbs_get l q1.val (by omega), hq1]
      step as ⟨k, hk⟩
      apply WP.spec_bind (U64.ShiftLeft_spec b k (by omega))
      rintro hi ⟨hhi, -⟩
      have hwin := limbsVal_window l.val q.val r.val (by rw [limbs_length]; exact hq33)
        (by omega) hr64
      rw [ha', hb'] at hwin
      have hhiv : hi.val = b.val * 2 ^ (64 - r.val) % 2 ^ 64 := by
        rw [hhi, hk, u64size, Nat.shiftLeft_eq]
      have hsum : low.val + hi.val ≤ U64.max := by
        rw [hlowv, hhiv, ← hwin, U64.max_eq]
        have := Nat.mod_lt (limbsVal l.val / 2 ^ (64 * q.val + r.val)) (Nat.two_pow_pos 64)
        omega
      apply WP.spec_mono (U64.add_spec hsum)
      intro z hz
      rw [hz, hlowv, hhiv, ← hwin, hfr]

/-- `bit_at(limbs, at)`: the number's bit `at`. -/
theorem bit_at_spec (l : Limbs) (pos : Std.Usize) (h : pos.val < 2176) :
    exact.bit_at l pos ⦃ b => b = decide (limbsVal l.val / 2 ^ pos.val % 2 = 1) ⦄ := by
  unfold exact.bit_at
  step as ⟨q, hq⟩
  have hq34 : q.val < 34 := by omega
  apply WP.spec_bind (Array.index_usize_spec l q (by rw [limbs_len]; exact hq34))
  intro a ha
  have ha' : l.val[q.val]! = a := by rw [ha, limbs_get l q.val hq34]
  step as ⟨r, hr⟩
  have hr64 : r.val < 64 := by omega
  have hat : pos.val = 64 * q.val + r.val := by omega
  apply WP.spec_bind (U64.ShiftRight_spec a r hr64)
  rintro c ⟨hc, -⟩
  step as ⟨d, hd⟩
  have hdig := limbsVal_digit l.val q.val (by rw [limbs_length]; exact hq34)
  rw [ha'] at hdig
  have hdv : d.val = limbsVal l.val / 2 ^ pos.val % 2 := by
    rw [hd, hc, Nat.shiftRight_eq_div_pow, ← hdig, mod_div_mod _ _ hr64, Nat.div_div_eq_div_mul,
      ← pow_add, hat]
  have hiff : d = 1#u64 ↔ d.val = 1 := u64_eq_lit
  simp only [hiff, hdv]

/-- `any_below`'s scan of the limbs below `q` for a nonzero one. -/
theorem any_below_loop_spec (l : Limbs) (q : Std.Usize) (hq : q.val < 34) :
    exact.any_below_loop l q 0#usize ⦃ i => i.val ≤ q.val ∧
      (∀ j < i.val, (l.val[j]!).val = 0) ∧ (i.val < q.val → (l.val[i.val]!).val ≠ 0) ⦄ := by
  unfold exact.any_below_loop
  apply loop.spec_decr_nat (fun (i : Std.Usize) => q.val - i.val)
    (fun i => i.val ≤ q.val ∧ ∀ j < i.val, (l.val[j]!).val = 0)
  · rintro i ⟨hiq, hz⟩
    unfold exact.any_below_loop.body
    split
    · rename_i hlt
      have hlt' : i.val < q.val := by scalar_tac
      apply WP.spec_bind (Array.index_usize_spec l i (by rw [limbs_len]; omega))
      intro x hx
      have hx' : l.val[i.val]! = x := by rw [hx, limbs_get l i.val (by omega)]
      split
      · rename_i h0
        have h0' : x.val = 0 := by rw [u64_eq_lit.mp h0]; rfl
        step as ⟨i1, hi1⟩
        refine ⟨?_, ?_, ?_⟩
        · omega
        · intro j hj
          by_cases hji : j = i.val
          · rw [hji, hx', h0']
          · exact hz j (by omega)
        · omega
      · rename_i h0
        have h0' : x.val ≠ 0 := fun e => h0 (u64_eq_lit.mpr (by rw [e]; rfl))
        simp only [WP.spec_ok]
        exact ⟨hiq, hz, fun _ => by rw [hx']; exact h0'⟩
    · rename_i hge
      have hge' : q.val ≤ i.val := by scalar_tac
      simp only [WP.spec_ok]
      exact ⟨hiq, hz, fun h => absurd h (by omega)⟩
  · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩

/-- `any_below(limbs, at)`: whether any bit of the number below bit `at` is set. -/
theorem any_below_spec (l : Limbs) (pos : Std.Usize) (h : pos.val < 2176) :
    exact.any_below l pos ⦃ b => b = decide (limbsVal l.val % 2 ^ pos.val ≠ 0) ⦄ := by
  unfold exact.any_below
  step as ⟨q, hq⟩
  have hq34 : q.val < 34 := by omega
  apply WP.spec_bind (any_below_loop_spec l q hq34)
  rintro i ⟨hiq, hz, hnz⟩
  split
  · rename_i hlt
    have hlt' : i.val < q.val := by scalar_tac
    simp only [WP.spec_ok]
    have hmi := limbsVal_mod l.val i.val 64 (by rw [limbs_length]; omega) le_rfl
    rw [Nat.mod_eq_of_lt (u64_lt _)] at hmi
    have hx := hnz hlt'
    have hpos : 0 < limbsVal l.val % 2 ^ (64 * i.val + 64) := by
      rw [hmi]
      exact lt_of_lt_of_le (Nat.mul_pos (by positivity) (Nat.pos_of_ne_zero hx))
        (Nat.le_add_left _ _)
    have hdvd : 2 ^ (64 * i.val + 64) ∣ 2 ^ pos.val := Nat.pow_dvd_pow 2 (by omega)
    rw [← Nat.mod_mod_of_dvd _ hdvd] at hpos
    have hne : limbsVal l.val % 2 ^ pos.val ≠ 0 := by
      intro h0
      rw [h0, Nat.zero_mod] at hpos
      exact lt_irrefl _ hpos
    simp [hne]
  · rename_i hge
    have hge' : q.val ≤ i.val := by scalar_tac
    have htake : limbsVal (l.val.take q.val) = 0 := by
      rw [limbsVal_eq_zero]
      intro y hy
      obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hy
      rw [List.getElem_take, ← getElem!_pos]
      simp only [List.length_take, limbs_length] at hk
      exact hz k (by omega)
    have hmod := limbsVal_mod l.val q.val (pos.val % 64) (by rw [limbs_length]; exact hq34)
      (by omega)
    rw [show 64 * q.val + pos.val % 64 = pos.val by omega, htake, Nat.zero_add] at hmod
    apply WP.spec_bind (Array.index_usize_spec l q (by rw [limbs_len]; exact hq34))
    intro a ha
    have ha' : l.val[q.val]! = a := by rw [ha, limbs_get l q.val hq34]
    step as ⟨r, hr⟩
    have hr64 : r.val < 64 := by omega
    apply WP.spec_bind (U64.ShiftLeft_spec 1#u64 r hr64)
    rintro p ⟨hp, -⟩
    have hpv : p.val = 2 ^ r.val := by
      rw [hp, u64size, Nat.shiftLeft_eq, show (1#u64).val = 1 from rfl, one_mul,
        Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by norm_num) hr64)]
    apply WP.spec_bind (core.num.U64.is_multiple_of.spec a p)
    intro b hb
    simp only [WP.spec_ok, hb, hpv, hr, hmod, ha', decide_eq_decide]
    constructor
    · intro h h0
      rcases Nat.mul_eq_zero.mp h0 with h1 | h1
      · exact absurd h1 (pow_ne_zero _ two_ne_zero)
      · exact h h1
    · intro h h0
      exact h (by rw [h0, mul_zero])

/-- The limbs' number read as two's complement: a count of `2^-1074`. -/
def signedVal (S : ℕ) : ℤ := if S < halfMod then S else (S : ℤ) - limbsMod

theorem zero_bits : F64.ofBits 0#64 = IEEEFloat.zero false := by decide

/-- `finish()`: the count rounded once to the nearest `f64`, ties to even, an exact zero to `+0`;
the non-finite sum where it is not finite. -/
theorem exact_finish_spec (s : exact.ExactSum) :
    s.finish ⦃ r => r = if s.non_finite.isFinite
      then IEEEFloat.round ((signedVal (limbsVal s.limbs.val) : ℚ) / 2 ^ 1074) false
      else if s.non_finite.isNaN then IEEEFloat.qnan else s.non_finite ⦄ := by
  unfold exact.ExactSum.finish
  simp only [lift, bind_ok, exact.SUM_LIMBS, exact.INFINITY_BITS, core.f64.is_finite]
  by_cases hfin : s.non_finite.isFinite = true
  swap
  · simp only [hfin, Bool.false_eq_true, ↓reduceIte]
    by_cases hn : s.non_finite.isNaN = true
    · simp only [core.f64.is_nan, hn, ↓reduceIte, exact.QUIET_NAN_BITS, WP.spec_ok]
      decide
    · simp only [core.f64.is_nan, hn, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [hfin, ↓reduceIte]
  set S := limbsVal s.limbs.val with hS
  have hSlt : S < limbsMod := limbs_lt s.limbs
  have hhalf := limbsMod_half
  step as ⟨i33, hi33⟩
  have hi33' : i33.val = 33 := by scalar_tac
  apply WP.spec_bind (Array.index_usize_spec s.limbs i33 (by rw [limbs_len]; omega))
  intro t ht
  have ht' : t.val = S / 2 ^ (64 * 33) := by
    have h := limbsVal_digit s.limbs.val 33 (by rw [limbs_length]; omega)
    have hlt : S / 2 ^ (64 * 33) < 2 ^ 64 := by
      apply Nat.div_lt_of_lt_mul
      rw [← pow_add, show 64 * 33 + 64 = 64 * 34 from rfl, ← limbsMod_def]
      exact hSlt
    rw [ht, limbs_get s.limbs i33.val (by omega), hi33', ← h, Nat.mod_eq_of_lt hlt]
  apply WP.spec_bind (U64.ShiftRight_IScalar_spec t 63#i32 (by decide) (by decide))
  rintro ng ⟨hng, -⟩
  have hngv : ng.val = if halfMod ≤ S then 1 else 0 := by
    rw [hng, i32_63, Nat.shiftRight_eq_div_pow, ht', Nat.div_div_eq_div_mul, ← pow_add,
      show 64 * 33 + 63 = 64 * 34 - 1 from rfl, ← halfMod_def]
    split
    · exact Nat.div_eq_of_lt_le (by omega) (by omega)
    · exact Nat.div_eq_of_lt (by omega)
  clear ht'
  apply WP.spec_bind (Pₘ := fun (m : Limbs) =>
    limbsVal m.val = if halfMod ≤ S then limbsMod - S else S)
  · split
    · rename_i h1
      have h1' : halfMod ≤ S := by
        have h2 : ng.val = 1 := by rw [u64_eq_lit.mp h1]; rfl
        rw [hngv] at h2
        by_contra hc
        rw [if_neg' hc] at h2
        omega
      apply WP.spec_mono (negate_spec s.limbs)
      intro r hr
      rw [if_pos' h1']
      have hsub : (-(S : ℤ)) % (limbsMod : ℤ) = ((limbsMod - S : ℕ) : ℤ) := by
        rw [Nat.cast_sub hSlt.le,
          show -(S : ℤ) = ((limbsMod : ℤ) - S) + (-1) * (limbsMod : ℤ) by ring,
          Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by omega) (by omega)]
      exact_mod_cast hr.trans hsub
    · rename_i h1
      have h1' : ¬ halfMod ≤ S := by
        intro h
        apply h1
        apply u64_eq_lit.mpr
        rw [hngv, if_pos' h]
        rfl
      simp only [WP.spec_ok]
      rw [if_neg' h1']
  · intro m hm
    set negB := decide (halfMod ≤ S) with hnegB
    have hsigned : (signedVal S : ℚ) =
        if negB then -(limbsVal m.val : ℚ) else (limbsVal m.val : ℚ) := by
      have hm' : limbsVal m.val = if halfMod ≤ S then limbsMod - S else S := hm
      unfold signedVal
      by_cases h : halfMod ≤ S
      · rw [if_neg' (not_lt.mpr h), hnegB, decide_eq_true h, if_pos' rfl, hm', if_pos' h,
          Nat.cast_sub hSlt.le]
        push_cast
        ring
      · rw [if_pos' (not_le.mp h), hnegB, decide_eq_false h, if_neg' Bool.false_ne_true, hm',
          if_neg' h]
        simp
    have hsgle : ng.val ≤ 1 := by rw [hngv]; split <;> omega
    apply WP.spec_bind (finish_loop_spec m)
    rintro top ⟨htop34, hzero, hnz⟩
    split
    · rename_i h0
      have h0' : top.val = 0 := by rw [usize_eq_lit.mp h0]; rfl
      have hM0 : limbsVal m.val = 0 := by
        rw [limbsVal_of_zero_from m.val 0
          (fun j _ hj => hzero j (by omega) (by rw [limbs_length] at hj; exact hj))]
        simp [limbsVal]
      simp only [WP.spec_ok]
      rw [hsigned, hM0, zero_bits]
      simp [IEEEFloat.round]
    · rename_i h0
      have hpos : 0 < top.val := by
        have : top.val ≠ 0 := fun e => h0 (usize_eq_lit.mpr (by rw [e]; rfl))
        omega
      obtain ⟨hMpos, hMlt, hlogM⟩ :=
        top_limb m.val (limbs_length m) top.val hpos htop34 hzero (hnz hpos)
      apply WP.spec_bind (U64.ShiftLeft_IScalar_spec ng 63#i32 (by decide) (by decide))
      rintro sg ⟨hsg, -⟩
      have hsgv : sg.val = if negB then 2 ^ 63 else 0 := by
        rw [hsg, i32_63, u64size, Nat.shiftLeft_eq, hngv, hnegB]
        by_cases h : halfMod ≤ S <;> simp [h]
      have hsgle' : sg.val ≤ 2 ^ 63 := by rw [hsgv]; split <;> omega
      step as ⟨i2, hi2⟩
      step as ⟨i3, hi3⟩
      step as ⟨i4, hi4⟩
      apply WP.spec_bind (Array.index_usize_spec m i2 (by rw [limbs_len]; omega))
      intro x hx
      have hx' : m.val[top.val - 1]! = x := by
        rw [hx, limbs_get m i2.val (by omega), hi2]
      have hxnz : x.val ≠ 0 := by rw [← hx']; exact hnz hpos
      have hlogx : Nat.log 2 x.val < 64 := Nat.log_lt_of_lt_pow hxnz (u64_lt x)
      have hlz : (UScalar.cast .Usize (core.num.U64.leading_zeros x)).val =
          63 - Nat.log 2 x.val := by
        rw [cast_u32_usize, leading_zeros_val x hxnz]
      step as ⟨hb, hhb⟩
      have hhbv : hb.val = Nat.log 2 (limbsVal m.val) := by
        rw [hlogM, hx']
        scalar_tac
      have hMtop : limbsVal m.val < 2 ^ (Nat.log 2 (limbsVal m.val) + 1) :=
        Nat.lt_pow_succ_log_self (by norm_num) _
      split
      · rename_i hlt
        have hlt' : Nat.log 2 (limbsVal m.val) < 53 := by rw [← hhbv]; scalar_tac
        have hM53 : limbsVal m.val < 2 ^ 53 :=
          lt_of_lt_of_le hMtop (Nat.pow_le_pow_right (by norm_num) (by omega))
        have h0v : (0#usize).val = 0 := rfl
        apply WP.spec_bind (Array.index_usize_spec m 0#usize (by rw [limbs_len, h0v]; omega))
        intro y hy
        have hyv : y.val = limbsVal m.val := by
          have h := limbsVal_digit m.val 0 (by rw [limbs_length]; omega)
          simp only [Nat.mul_zero, pow_zero, Nat.div_one] at h
          rw [hy, limbs_get m _ (by rw [h0v]; omega), h0v, ← h,
            Nat.mod_eq_of_lt (lt_trans hM53 (by norm_num))]
        have hadd : sg.val + y.val ≤ U64.max := by rw [hyv, U64.max_eq]; omega
        apply WP.spec_bind (U64.add_spec hadd)
        intro z hz
        simp only [WP.spec_ok]
        rw [from_bits_eq z negB (limbsVal m.val) (by rw [hz, hsgv, hyv]), hsigned,
          round_count negB hMpos,
          if_pos' hM53]
      · rename_i hge
        have hge' : 53 ≤ Nat.log 2 (limbsVal m.val) := by rw [← hhbv]; scalar_tac
        have hM53 : ¬ limbsVal m.val < 2 ^ 53 := fun h53 => by
          have := Nat.log_lt_of_lt_pow hMpos.ne' h53
          omega
        have hlog2176 : Nat.log 2 (limbsVal m.val) < 64 * 34 := by
          have h := Nat.log_lt_of_lt_pow hMpos.ne' hMlt
          omega
        step as ⟨sh, hsh⟩
        have hshv : sh.val = Nat.log 2 (limbsVal m.val) - 52 := by rw [hsh, hhbv]
        have hMsh : limbsVal m.val < 2 ^ (sh.val + 53) := by
          rw [hshv, show Nat.log 2 (limbsVal m.val) - 52 + 53 = Nat.log 2 (limbsVal m.val) + 1 by
            omega]
          exact hMtop
        have hq53 : limbsVal m.val / 2 ^ sh.val < 2 ^ 53 :=
          Nat.div_lt_of_lt_mul (by rw [← pow_add]; exact hMsh)
        apply WP.spec_bind (bits_from_spec m sh (by omega))
        intro sig hsig
        have hsigv : sig.val = limbsVal m.val / 2 ^ sh.val := by
          rw [hsig, Nat.mod_eq_of_lt (lt_trans hq53 (by norm_num))]
        step as ⟨i8, hi8⟩
        apply WP.spec_bind (bit_at_spec m i8 (by omega))
        intro b1 hb1
        apply WP.spec_bind (Pₘ := fun (v : Std.U64) => v.val = roundedAt (limbsVal m.val) sh.val)
        · unfold roundedAt
          rw [← hi8, ← hsigv]
          split
          · rename_i hb1t
            have hbit : limbsVal m.val / 2 ^ i8.val % 2 = 1 := by
              rw [hb1] at hb1t
              exact of_decide_eq_true hb1t
            step as ⟨r2, hr2⟩
            split
            · rename_i hodd
              have hodd' : sig.val % 2 = 1 := by
                rw [← hr2]
                exact u64_eq_lit.mp hodd
              step as ⟨v, hv⟩
              rw [hv, if_pos' (And.intro hbit (Or.inl hodd'))]
            · rename_i hodd
              have hodd' : ¬ sig.val % 2 = 1 := by
                intro e
                apply hodd
                apply u64_eq_lit.mpr
                rw [hr2]
                exact e
              apply WP.spec_bind (any_below_spec m i8 (by omega))
              intro b2 hb2
              split
              · rename_i hb2t
                have hst : limbsVal m.val % 2 ^ i8.val ≠ 0 := by
                  rw [hb2] at hb2t
                  exact of_decide_eq_true hb2t
                step as ⟨v, hv⟩
                rw [hv, if_pos' (And.intro hbit (Or.inr hst))]
              · rename_i hb2t
                have hst : ¬ limbsVal m.val % 2 ^ i8.val ≠ 0 := by
                  rw [hb2] at hb2t
                  simpa using hb2t
                simp only [WP.spec_ok]
                rw [if_neg' (show ¬ (limbsVal m.val / 2 ^ i8.val % 2 = 1 ∧
                  (sig.val % 2 = 1 ∨ limbsVal m.val % 2 ^ i8.val ≠ 0)) from
                    fun h => h.2.elim hodd' hst), Nat.add_zero]
          · rename_i hb1t
            have hbit : ¬ limbsVal m.val / 2 ^ i8.val % 2 = 1 := by
              rw [hb1] at hb1t
              simpa using hb1t
            simp only [WP.spec_ok]
            rw [if_neg' (show ¬ (limbsVal m.val / 2 ^ i8.val % 2 = 1 ∧
              (sig.val % 2 = 1 ∨ limbsVal m.val % 2 ^ i8.val ≠ 0)) from fun h => hbit h.1),
              Nat.add_zero]
        · intro sig1 hsig1
          have hrle : sig1.val ≤ 2 ^ 53 := by rw [hsig1]; exact roundedAt_le hMsh
          split
          · rename_i hinf
            have hinf' : 2046 ≤ sh.val := by clear * - hinf; scalar_tac
            have hlit : (9218868437227405312#u64).val = 2047 * 2 ^ 52 := rfl
            have hadd : sg.val + (9218868437227405312#u64).val ≤ U64.max := by
              rw [hlit, U64.max_eq]; omega
            apply WP.spec_bind (U64.add_spec hadd)
            intro z hz
            simp only [WP.spec_ok]
            rw [from_bits_eq z negB (2047 * 2 ^ 52) (by rw [hz, hsgv, hlit]), hsigned,
              round_count negB hMpos, if_neg' hM53,
              if_pos' (show 2046 ≤ Nat.log 2 (limbsVal m.val) - 52 by omega)]
          · rename_i hinf
            have hinf' : sh.val < 2046 := by clear * - hinf; scalar_tac
            apply WP.spec_bind (U64.ShiftLeft_IScalar_spec (UScalar.cast .U64 sh) 52#i32
              (by decide) (by decide))
            rintro e ⟨he, -⟩
            have hev : e.val = sh.val * 2 ^ 52 := by
              rw [he, cast_usize_u64, i32_52, u64size, Nat.shiftLeft_eq,
                Nat.mod_eq_of_lt (by omega)]
            have hadd1 : sg.val + e.val ≤ U64.max := by rw [hev, U64.max_eq]; omega
            apply WP.spec_bind (U64.add_spec hadd1)
            intro z1 hz1
            have hadd2 : z1.val + sig1.val ≤ U64.max := by rw [hz1, hev, U64.max_eq]; omega
            apply WP.spec_bind (U64.add_spec hadd2)
            intro z2 hz2
            simp only [WP.spec_ok]
            rw [from_bits_eq z2 negB (sh.val * 2 ^ 52 + roundedAt (limbsVal m.val) sh.val)
                (by rw [hz2, hz1, hev, hsgv, hsig1]; ring),
              hsigned, round_count negB hMpos, if_neg' hM53,
              if_neg' (show ¬ 2046 ≤ Nat.log 2 (limbsVal m.val) - 52 by omega), hshv]

/-! ## Summing -/

theorem limbsVal_replicate : ∀ n, limbsVal (List.replicate n (0#u64)) = 0
  | 0 => rfl
  | n + 1 => by simp [List.replicate_succ, limbsVal, limbsVal_replicate n]

/-- `ExactSum::new()`: the empty sum. -/
theorem exact_new_spec : exact.ExactSum.new ⦃ s =>
    limbsVal s.limbs.val = 0 ∧ s.non_finite = IEEEFloat.zero false ⦄ := by
  unfold exact.ExactSum.new exact.ExactSum.Insts.CoreDefaultDefault.default
  simp only [WP.spec_ok, Array.repeat_val]
  exact ⟨limbsVal_replicate _, zero_bits⟩

/-- `reset()`: back to the empty sum. -/
theorem exact_reset_spec (s : exact.ExactSum) : s.reset ⦃ r =>
    limbsVal r.limbs.val = 0 ∧ r.non_finite = IEEEFloat.zero false ⦄ := by
  unfold exact.ExactSum.reset
  simp only [WP.spec_ok, Array.repeat_val]
  exact ⟨limbsVal_replicate _, zero_bits⟩

/-- Adding `xs` in order. -/
def addAll (s : exact.ExactSum) : List F64 → Result exact.ExactSum
  | [] => ok s
  | x :: xs => do
    let s ← s.add x
    addAll s xs

/-- The exact sum of the finite summands, in counts of `2^-1074`. -/
def finiteCount (xs : List F64) : ℤ := ((xs.filter (·.isFinite)).map count).sum

/-- The IEEE sum, from `acc`, of the summands that are not finite, in order. -/
def nonFinite (acc : F64) (xs : List F64) : F64 :=
  (xs.filter (fun x => !x.isFinite)).foldl IEEEFloat.add acc

theorem addAll_spec (s : exact.ExactSum) (xs : List F64) :
    addAll s xs ⦃ r => (limbsVal r.limbs.val : ℤ) =
        (limbsVal s.limbs.val + finiteCount xs) % (limbsMod : ℤ) ∧
      r.non_finite = nonFinite s.non_finite xs ⦄ := by
  induction xs generalizing s with
  | nil => simp [addAll, finiteCount, nonFinite, emod_limbs]
  | cons x xs ih =>
    unfold addAll
    apply WP.spec_bind (exact_add_spec s x)
    intro s1 h1
    apply WP.spec_mono (ih s1)
    rintro r ⟨hr1, hr2⟩
    by_cases hx : x.isFinite = true
    · rw [if_pos' hx] at h1
      obtain ⟨hn, hv⟩ := h1
      have hf : (x :: xs).filter (·.isFinite) = x :: xs.filter (·.isFinite) :=
        List.filter_cons_of_pos hx
      have hnf : (x :: xs).filter (fun x => !x.isFinite) = xs.filter (fun x => !x.isFinite) :=
        List.filter_cons_of_neg (by simp [hx])
      refine ⟨?_, ?_⟩
      · rw [hr1, hv]
        simp only [finiteCount, hf, List.map_cons, List.sum_cons]
        rw [Int.emod_add_emod, add_assoc]
      · rw [hr2, hn]
        simp only [nonFinite, hnf]
    · rw [if_neg' hx] at h1
      obtain ⟨hl, hn⟩ := h1
      have hf : (x :: xs).filter (·.isFinite) = xs.filter (·.isFinite) :=
        List.filter_cons_of_neg hx
      have hnf : (x :: xs).filter (fun x => !x.isFinite) =
          x :: xs.filter (fun x => !x.isFinite) :=
        List.filter_cons_of_pos (by simp [hx])
      refine ⟨?_, ?_⟩
      · rw [hr1, hl]
        simp only [finiteCount, hf]
      · rw [hr2, hn]
        simp only [nonFinite, hnf, List.foldl_cons]

theorem finiteCount_append (xs ys : List F64) :
    finiteCount (xs ++ ys) = finiteCount xs + finiteCount ys := by
  simp [finiteCount, List.filter_append, List.map_append, List.sum_append]

theorem nonFinite_append (acc : F64) (xs ys : List F64) :
    nonFinite acc (xs ++ ys) = nonFinite (nonFinite acc xs) ys := by
  simp [nonFinite, List.filter_append, List.foldl_append]

theorem finiteCount_abs (xs : List F64) : |finiteCount xs| ≤ xs.length * (countBound : ℤ) := by
  have hB : (0 : ℤ) ≤ countBound := Int.natCast_nonneg _
  induction xs with
  | nil => simp [finiteCount]
  | cons x xs ih =>
    have h2 := abs_le.mp ih
    have e : ((x :: xs).length : ℤ) * countBound = xs.length * countBound + countBound := by
      rw [List.length_cons]
      push_cast
      ring
    rw [e, abs_le]
    by_cases hx : x.isFinite = true
    · have hc : finiteCount (x :: xs) = count x + finiteCount xs := by
        simp only [finiteCount, List.filter_cons_of_pos (p := fun x : F64 => x.isFinite) hx,
          List.map_cons, List.sum_cons]
      rw [hc]
      have h1 := abs_le.mp (count_abs x hx).le
      constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
    · have hc : finiteCount (x :: xs) = finiteCount xs := by
        simp only [finiteCount, List.filter_cons_of_neg (p := fun x : F64 => x.isFinite) hx]
      rw [hc]
      constructor <;> linarith [h2.1, h2.2]

/-- A count that does not wrap is read back. -/
theorem signed_emod {T : ℤ} (h1 : -(halfMod : ℤ) ≤ T) (h2 : T < halfMod) (S : ℕ)
    (hS : (S : ℤ) = T % (limbsMod : ℤ)) : signedVal S = T := by
  have hM : (limbsMod : ℤ) = 2 * halfMod := by exact_mod_cast limbsMod_half
  unfold signedVal
  rcases le_or_gt 0 T with h0 | h0
  · rw [Int.emod_eq_of_lt h0 (by linarith)] at hS
    have hlt : S < halfMod := by
      have h3 : (S : ℤ) < halfMod := by rw [hS]; exact h2
      exact_mod_cast h3
    rw [if_pos' hlt, hS]
  · have hT : T % (limbsMod : ℤ) = T + limbsMod := by
      have e : T % (limbsMod : ℤ) = (T + limbsMod + (-1) * limbsMod) % limbsMod := by
        congr 1
        ring
      rw [e, Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by linarith) (by linarith)]
    rw [hT] at hS
    have hge : ¬ S < halfMod := by
      intro h
      have h3 : (S : ℤ) < halfMod := by exact_mod_cast h
      linarith
    rw [if_neg' hge, hS]
    ring

theorem sum_count_div (L : List F64) :
    (((L.map count).sum : ℤ) : ℚ) / 2 ^ 1074 = (L.map IEEEFloat.toRat).sum := by
  induction L with
  | nil => simp
  | cons x L ih =>
    rw [List.map_cons, List.sum_cons, Int.cast_add, add_div, ih, List.map_cons, List.sum_cons,
      toRat_count x]

/-- What summing `xs` from empty finishes as: the nearest `f64`, ties to even, to the exact sum of
the finite summands, `+0` for an exact zero, where the IEEE sum of the others is finite (there are
none); otherwise that sum. -/
def exactResult (xs : List F64) : F64 :=
  if (nonFinite (IEEEFloat.zero false) xs).isFinite
  then IEEEFloat.round ((xs.filter (·.isFinite)).map IEEEFloat.toRat).sum false
  else nonFinite (IEEEFloat.zero false) xs

/-- An exact zero of finite summands finishes as `+0`. -/
theorem exactResult_zero (xs : List F64) (hfin : ∀ x ∈ xs, x.isFinite = true)
    (h0 : ((xs.filter (·.isFinite)).map IEEEFloat.toRat).sum = 0) :
    exactResult xs = IEEEFloat.zero false := by
  have hnil : xs.filter (fun x => !x.isFinite) = [] :=
    List.filter_eq_nil_iff.mpr (fun x hx => by simp [hfin x hx])
  unfold exactResult nonFinite
  rw [hnil, List.foldl_nil, h0,
    if_pos' (show (IEEEFloat.zero false : F64).isFinite = true by decide)]
  simp [IEEEFloat.round]

/-! ## Order independence -/

theorem inf_ext {a b : F64} (ha : a.isInf = true) (hb : b.isInf = true) (hs : a.sign = b.sign) :
    a = b := by
  simp only [IEEEFloat.isInf, Bool.and_eq_true, beq_iff_eq] at ha hb
  calc a = IEEEFloat.ofFields a.sign a.expField a.fracField := (IEEEFloat.ofFields_fields a).symm
    _ = IEEEFloat.ofFields b.sign b.expField b.fracField := by rw [ha.1, ha.2, hb.1, hb.2, hs]
    _ = b := IEEEFloat.ofFields_fields b

theorem nonfinite_cases {x : F64} (h : x.isFinite = false) :
    x.isNaN = true ∨ (x.isNaN = false ∧ x.isInf = true) := by
  simp only [IEEEFloat.isFinite, bne_eq_false_iff_eq] at h
  by_cases hf : x.fracField = 0
  · right
    simp [IEEEFloat.isNaN, IEEEFloat.isInf, h, hf]
  · left
    simp [IEEEFloat.isNaN, h, hf]

theorem inf_facts (s : Bool) : (IEEEFloat.inf s : F64).isNaN = false ∧
    (IEEEFloat.inf s : F64).isInf = true ∧ (IEEEFloat.inf s : F64).sign = s := by
  cases s <;> decide

/-- An infinity is the infinity of its sign. -/
theorem eq_inf {a : F64} (hI : a.isInf = true) : a = IEEEFloat.inf a.sign :=
  inf_ext hI (inf_facts _).2.1 (inf_facts _).2.2.symm

theorem add_nan_right (w c : F64) (hc : c.isNaN = true) : IEEEFloat.add w c = IEEEFloat.qnan := by
  simp [IEEEFloat.add, hc]

theorem add_nan_left (w c : F64) (hw : w.isNaN = true) : IEEEFloat.add w c = IEEEFloat.qnan := by
  simp [IEEEFloat.add, hw]

/-- A datum that is neither NaN nor infinite, plus an infinity: the infinity. -/
theorem add_inf_right {w : F64} (hN : w.isNaN = false) (hI : w.isInf = false) (s : Bool) :
    IEEEFloat.add w (IEEEFloat.inf s) = IEEEFloat.inf s := by
  simp [IEEEFloat.add, hN, hI, (inf_facts s).1, (inf_facts s).2.1]

/-- Two summands that are not finite add in either order. -/
theorem add_right_comm_nonfinite (z : F64) {a b : F64} (ha : a.isFinite = false)
    (hb : b.isFinite = false) :
    IEEEFloat.add (IEEEFloat.add z a) b = IEEEFloat.add (IEEEFloat.add z b) a := by
  have hq : (IEEEFloat.qnan : F64).isNaN = true := by decide
  rcases nonfinite_cases ha with haN | ⟨-, haI⟩
  · rw [add_nan_right z a haN, add_nan_left _ b hq, add_nan_right _ a haN]
  rcases nonfinite_cases hb with hbN | ⟨-, hbI⟩
  · rw [add_nan_right _ b hbN, add_nan_right z b hbN, add_nan_left _ a hq]
  rw [eq_inf haI, eq_inf hbI]
  generalize a.sign = sa
  generalize b.sign = sb
  by_cases hzN : z.isNaN = true
  · rw [add_nan_left z _ hzN, add_nan_left _ _ hq, add_nan_left z _ hzN, add_nan_left _ _ hq]
  by_cases hzI : z.isInf = true
  · rw [eq_inf hzI]
    generalize z.sign = sz
    cases sa <;> cases sb <;> cases sz <;> decide
  · rw [add_inf_right (Bool.eq_false_iff.mpr hzN) (Bool.eq_false_iff.mpr hzI) sa,
      add_inf_right (Bool.eq_false_iff.mpr hzN) (Bool.eq_false_iff.mpr hzI) sb]
    cases sa <;> cases sb <;> decide

theorem foldl_nonfinite_perm {l₁ l₂ : List F64} (h : l₁.Perm l₂) :
    (∀ x ∈ l₁, x.isFinite = false) →
      ∀ z : F64, l₁.foldl IEEEFloat.add z = l₂.foldl IEEEFloat.add z := by
  induction h with
  | nil => intro _ _; rfl
  | cons x _ ih =>
    intro hall z
    exact ih (fun y hy => hall y (List.mem_cons_of_mem _ hy)) _
  | swap x y l =>
    intro hall z
    simp only [List.foldl_cons]
    rw [add_right_comm_nonfinite z (hall y (by simp)) (hall x (by simp))]
  | trans h₁ _ ih₁ ih₂ =>
    intro hall z
    exact (ih₁ hall z).trans (ih₂ (fun y hy => hall y (h₁.symm.subset hy)) z)

/-- A NaN or a datum that is no NaN, plus a summand that is not finite: again one of them. -/
theorem add_nonfinite_qnan {a x : F64} (ha : a = IEEEFloat.qnan ∨ a.isNaN = false)
    (hx : x.isFinite = false) :
    IEEEFloat.add a x = IEEEFloat.qnan ∨ (IEEEFloat.add a x).isNaN = false := by
  rcases nonfinite_cases hx with hxN | ⟨-, hxI⟩
  · exact Or.inl (add_nan_right a x hxN)
  rcases ha with rfl | haN
  · exact Or.inl (add_nan_left _ x (by decide))
  by_cases haI : a.isInf = true
  · rw [eq_inf haI, eq_inf hxI]
    generalize a.sign = sa
    generalize x.sign = sx
    cases sa <;> cases sx <;> decide
  · right
    rw [eq_inf hxI, add_inf_right haN (Bool.eq_false_iff.mpr haI)]
    exact (inf_facts _).1

theorem foldl_add_qnan (l : List F64) (hl : ∀ x ∈ l, x.isFinite = false) :
    ∀ a : F64, (a = IEEEFloat.qnan ∨ a.isNaN = false) →
      (l.foldl IEEEFloat.add a = IEEEFloat.qnan ∨ (l.foldl IEEEFloat.add a).isNaN = false) := by
  induction l with
  | nil => exact fun a ha => ha
  | cons x l ih =>
    intro a ha
    simp only [List.foldl_cons]
    exact ih (fun y hy => hl y (by simp [hy])) _ (add_nonfinite_qnan ha (hl x (by simp)))

/-- The IEEE sum of summands that are not finite is, where it is a NaN, the quiet NaN. -/
theorem nonFinite_nan (xs : List F64) (h : (nonFinite (IEEEFloat.zero false) xs).isNaN = true) :
    nonFinite (IEEEFloat.zero false) xs = IEEEFloat.qnan := by
  rcases foldl_add_qnan (xs.filter (fun x => !x.isFinite))
      (fun x hx => by simpa using (List.mem_filter.mp hx).2) (IEEEFloat.zero false)
      (Or.inr (by decide)) with h1 | h1
  · exact h1
  · unfold nonFinite at h
    rw [h1] at h
    cases h

/-- A sum holding fewer than `2^77` summands `xs` from empty — their finite count in its limbs,
their non-finite sum beside — finishes as `exactResult xs`. -/
theorem exact_finish_of (s : exact.ExactSum) (xs : List F64) (hn : xs.length < 2 ^ 77)
    (hv : (limbsVal s.limbs.val : ℤ) = finiteCount xs % (limbsMod : ℤ))
    (hnf : s.non_finite = nonFinite (IEEEFloat.zero false) xs) :
    s.finish ⦃ r => r = exactResult xs ⦄ := by
  apply WP.spec_mono (exact_finish_spec s)
  intro y hy
  rw [hy, hnf, exactResult]
  split_ifs
  · congr 1
    obtain ⟨hb1, hb2⟩ := abs_le.mp (finiteCount_abs xs)
    have hlt : (xs.length : ℤ) * countBound < halfMod := by
      have hl : (xs.length : ℤ) < 2 ^ 77 := by exact_mod_cast hn
      have hB : (0 : ℤ) < countBound := by
        rw [countBound_def, Nat.cast_pow, Nat.cast_ofNat]
        positivity
      calc (xs.length : ℤ) * countBound < 2 ^ 77 * countBound := mul_lt_mul_of_pos_right hl hB
        _ = halfMod := by exact_mod_cast count_room
    rw [signed_emod (by linarith) (by linarith) _ hv, finiteCount, sum_count_div]
  · rename_i hnan
    exact (nonFinite_nan xs hnan).symm
  · rfl

/-- Summing fewer than `2^77` summands from empty, in order, and finishing: `exactResult`. -/
theorem exact_sum_spec (xs : List F64) (hn : xs.length < 2 ^ 77) :
    (do
      let s ← exact.ExactSum.new
      let s ← addAll s xs
      s.finish) ⦃ r => r = exactResult xs ⦄ := by
  apply WP.spec_bind exact_new_spec
  rintro s ⟨h0, hz⟩
  apply WP.spec_bind (addAll_spec s xs)
  rintro r ⟨hv, hnf⟩
  rw [h0, Nat.cast_zero, zero_add] at hv
  rw [hz] at hnf
  exact exact_finish_of r xs hn hv hnf

/-- The order of the summands never changes the result. -/
theorem exactResult_perm {xs ys : List F64} (h : xs.Perm ys) : exactResult xs = exactResult ys := by
  have h1 : ((xs.filter (·.isFinite)).map IEEEFloat.toRat).sum =
      ((ys.filter (·.isFinite)).map IEEEFloat.toRat).sum := ((h.filter _).map _).sum_eq
  have h2 : nonFinite (IEEEFloat.zero false) xs = nonFinite (IEEEFloat.zero false) ys :=
    foldl_nonfinite_perm (h.filter _) (fun x hx => by simpa using (List.mem_filter.mp hx).2) _
  unfold exactResult
  rw [h1, h2]

/-- Summing a permutation of the summands finishes as the same datum. -/
theorem exact_sum_perm {xs ys : List F64} (h : xs.Perm ys) (hn : xs.length < 2 ^ 77) :
    (do
      let s ← exact.ExactSum.new
      let s ← addAll s xs
      s.finish) ⦃ r => (do
        let s ← exact.ExactSum.new
        let s ← addAll s ys
        s.finish) ⦃ r' => r' = r ⦄ ⦄ := by
  apply WP.spec_mono (exact_sum_spec xs hn)
  intro r hr
  apply WP.spec_mono (exact_sum_spec ys (by rw [← h.length_eq]; exact hn))
  intro r' hr'
  rw [hr, hr', exactResult_perm h]

/-- For finite non-negative summands, a sub-multiset of them finishes no larger. -/
theorem exactResult_le {xs ys : List F64} (h : xs.Subperm ys)
    (hfin : ∀ y ∈ ys, y.isFinite = true) (hnn : ∀ y ∈ ys, 0 ≤ y.toRat) :
    (exactResult xs).le (exactResult ys) = true := by
  have hfx : ∀ x ∈ xs, x.isFinite = true := fun x hx => hfin x (h.subset hx)
  have nil_of : ∀ l : List F64, (∀ x ∈ l, x.isFinite = true) →
      l.filter (fun x => !x.isFinite) = [] :=
    fun l hl => List.filter_eq_nil_iff.mpr (fun x hx => by simp [hl x hx])
  have self_of : ∀ l : List F64, (∀ x ∈ l, x.isFinite = true) → l.filter (·.isFinite) = l :=
    fun l hl => List.filter_eq_self.mpr (fun x hx => hl x hx)
  have hz : (IEEEFloat.zero false : F64).isFinite = true := by decide
  unfold exactResult nonFinite
  rw [nil_of xs hfx, nil_of ys hfin, List.foldl_nil, if_pos' hz, if_pos' hz, self_of xs hfx,
    self_of ys hfin]
  apply round_le_round
  · exact List.sum_nonneg (fun r hr => by
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hr
      exact hnn x (h.subset hx))
  · obtain ⟨l, hp, hs⟩ := h
    rw [← (hp.map IEEEFloat.toRat).sum_eq]
    exact (hs.map IEEEFloat.toRat).sum_le_sum (fun r hr => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hr
      exact hnn y hy)

/-- Summing fewer than `2^77` finite non-negative summands from empty: a sub-multiset of them
finishes no larger, whatever the order of either. -/
theorem exact_sum_le {xs ys : List F64} (h : xs.Subperm ys) (hn : ys.length < 2 ^ 77)
    (hfin : ∀ y ∈ ys, y.isFinite = true) (hnn : ∀ y ∈ ys, 0 ≤ y.toRat) :
    (do
      let s ← exact.ExactSum.new
      let s ← addAll s xs
      s.finish) ⦃ r => (do
        let s ← exact.ExactSum.new
        let s ← addAll s ys
        s.finish) ⦃ r' => r.le r' = true ⦄ ⦄ := by
  apply WP.spec_mono (exact_sum_spec xs (lt_of_le_of_lt h.length_le hn))
  intro r hr
  apply WP.spec_mono (exact_sum_spec ys hn)
  intro r' hr'
  rw [hr, hr']
  exact exactResult_le h hfin hnn

/-! ## Exact accumulation, tracked

`Holds s T`: where `s`'s non-finite sum is still finite, it is `+0`, the limbs are the count `T`
modulo `2^2176`, and short of the saturated summand count, `T` is within that many summands'
bound. A non-finite summand, or one past `2^2098`, leaves the non-finite sum non-finite for good,
so wherever `is_finite` holds at the end, every summand was finite and the limbs read `T` exactly.
-/

/-- The saturating summand count's value. -/
theorem sat_add_val (x y : Std.U64) :
    (core.num.U64.saturating_add x y).val = min U64.max (x.val + y.val) := by
  have h1 : UScalar.max UScalarTy.U64 = U64.max := by simp [U64.max_eq]
  show (BitVec.ofNat _ (min (UScalar.max UScalarTy.U64) (x.val + y.val))).toNat = _
  rw [BitVec.toNat_ofNat, h1]
  exact Nat.mod_eq_of_lt (lt_of_le_of_lt (min_le_left _ _) (by rw [U64.max_eq]; norm_num))

/-- Fewer than `U64.max` summands stay below `2^2175`. -/
theorem terms_room {n : ℕ} (h : n < U64.max) : (n : ℤ) * countBound < halfMod := by
  have h77 : n < 2 ^ 77 := lt_of_lt_of_le h (by rw [U64.max_eq]; norm_num)
  have hc : (0 : ℤ) < countBound := by rw [countBound_def]; positivity
  calc (n : ℤ) * countBound < 2 ^ 77 * countBound :=
        mul_lt_mul_of_pos_right (by exact_mod_cast h77) hc
    _ = halfMod := by exact_mod_cast count_room

theorem finite_iff (x : F64) : x.isFinite = true ↔ x.isNaN = false ∧ x.isInf = false := by
  simp only [IEEEFloat.isFinite, IEEEFloat.isNaN, IEEEFloat.isInf]
  by_cases h1 : x.expField = binary64.top <;> by_cases h2 : x.fracField = 0 <;> simp [h1, h2]

theorem inf_nonfinite {x : F64} (h : x.isInf = true) : x.isFinite = false := by
  cases hf : x.isFinite
  · rfl
  · exact absurd ((finite_iff x).mp hf).2 (by rw [h]; decide)

/-- A finite IEEE sum has finite summands. -/
theorem finite_of_add {a b : F64} (h : (IEEEFloat.add a b).isFinite = true) :
    a.isFinite = true ∧ b.isFinite = true := by
  have hq : (IEEEFloat.qnan : F64).isFinite = false := by decide
  by_cases haN : a.isNaN = true
  · rw [add_nan_left a b haN, hq] at h; exact absurd h (by decide)
  by_cases hbN : b.isNaN = true
  · rw [add_nan_right a b hbN, hq] at h; exact absurd h (by decide)
  rw [Bool.not_eq_true] at haN hbN
  by_cases haI : a.isInf = true
  · unfold IEEEFloat.add at h
    simp only [haN, hbN, haI, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h
    split_ifs at h
    · rw [hq] at h; exact absurd h (by decide)
    · rw [inf_nonfinite haI] at h; exact absurd h (by decide)
  rw [Bool.not_eq_true] at haI
  by_cases hbI : b.isInf = true
  · unfold IEEEFloat.add at h
    simp only [haN, hbN, haI, hbI, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h
    rw [inf_nonfinite hbI] at h; exact absurd h (by decide)
  rw [Bool.not_eq_true] at hbI
  exact ⟨(finite_iff a).mpr ⟨haN, haI⟩, (finite_iff b).mpr ⟨hbN, hbI⟩⟩

theorem inf_not_finite (s : Bool) : (IEEEFloat.inf s : F64).isFinite = false := by
  cases s <;> decide

/-- `+0 + +0` is `+0`. -/
theorem zero_add_zero : IEEEFloat.add (IEEEFloat.zero false : F64) (IEEEFloat.zero false) =
    IEEEFloat.zero false := by
  have hz : (IEEEFloat.zero false : F64).toRat = 0 := by
    rw [toRat_count, count_zero _ (by decide)]
    simp
  have h1 : (IEEEFloat.zero false : F64).isNaN = false := by decide
  have h2 : (IEEEFloat.zero false : F64).isInf = false := by decide
  have h3 : (IEEEFloat.zero false : F64).isZero = true := by decide
  have h4 : (IEEEFloat.zero false : F64).sign = false := by decide
  unfold IEEEFloat.add
  simp [h1, h2, h3, h4, hz]

def Holds (s : exact.ExactSum) (T : ℤ) : Prop :=
  s.non_finite.isFinite = true → s.non_finite = IEEEFloat.zero false ∧
    (limbsVal s.limbs.val : ℤ) % limbsMod = T % limbsMod ∧
    (s.terms.val < U64.max → |T| ≤ s.terms.val * (countBound : ℤ))

theorem holds_congr {s : exact.ExactSum} {T U : ℤ}
    (h : s.non_finite.isFinite = true → T = U) (hs : Holds s T) : Holds s U := fun hf =>
  h hf ▸ hs hf

/-- Where `s` holds `T`, its non-finite sum is finite and its count unsaturated, the limbs read
`T` exactly. -/
theorem holds_exact {s : exact.ExactSum} {T : ℤ} (h : Holds s T)
    (hf : s.non_finite.isFinite = true) (ht : s.terms.val < U64.max) :
    signedVal (limbsVal s.limbs.val) = T := by
  obtain ⟨-, hmod, hb⟩ := h hf
  have hT := abs_lt.mp (lt_of_le_of_lt (hb ht) (terms_room ht))
  apply signed_emod (by linarith) (by linarith)
  rw [← hmod, emod_limbs]

/-- The empty sum holds zero. -/
theorem exact_new_holds : exact.ExactSum.new ⦃ s => Holds s 0 ⦄ := by
  unfold exact.ExactSum.new exact.ExactSum.Insts.CoreDefaultDefault.default
  rw [WP.spec_ok]
  intro _
  refine ⟨zero_bits, ?_, fun _ => by simp⟩
  rw [Array.repeat_val, limbsVal_replicate]
  rfl

/-- `add_scaled(x, t)` holds the sum plus `x`'s count times `2^t`; where it stays finite, so were
the sum and `x`. -/
theorem exact_add_scaled_holds (s : exact.ExactSum) (x : F64) (k : Std.Usize) (T : ℤ)
    (hs : Holds s T) :
    s.add_scaled x k ⦃ r => Holds r (T + count x * 2 ^ k.val) ∧
      (r.non_finite.isFinite = true → s.non_finite.isFinite = true ∧ x.isFinite = true) ⦄ := by
  apply WP.spec_mono (exact_add_scaled_spec s x k)
  intro r hr
  by_cases hfin : x.isFinite = true
  · rw [if_pos' hfin] at hr
    obtain ⟨hterms, hr⟩ := hr
    rcases hr with ⟨hnf, hfit, hlv⟩ | ⟨-, -, hnf⟩
    · refine ⟨fun hrf => ?_, fun hrf => ⟨by rw [← hnf]; exact hrf, hfin⟩⟩
      rw [hnf] at hrf ⊢
      obtain ⟨hz, hmod, hb⟩ := hs hrf
      refine ⟨hz, ?_, fun hlt => ?_⟩
      · rw [hlv, Int.emod_emod_of_dvd _ (dvd_refl _), Int.add_emod, hmod, ← Int.add_emod]
      · have h1v : (1#u64).val = 1 := rfl
        rw [hterms, sat_add_val, h1v] at hlt ⊢
        have hlt' : s.terms.val + 1 < U64.max := by
          rcases le_total U64.max (s.terms.val + 1) with h | h
          · rw [min_eq_left h] at hlt; exact absurd hlt (lt_irrefl _)
          · rw [min_eq_right h] at hlt; exact hlt
        rw [min_eq_right (le_of_lt hlt')]
        have hT := hb (by omega)
        push_cast
        calc |T + count x * 2 ^ k.val| ≤ |T| + |count x * 2 ^ k.val| := abs_add_le _ _
          _ ≤ s.terms.val * countBound + countBound := add_le_add hT (le_of_lt hfit)
          _ = (s.terms.val + 1) * countBound := by ring
    · have hrf : r.non_finite.isFinite = false := by
        rw [hnf]
        exact Bool.eq_false_iff.mpr fun h => by
          have := (finite_of_add h).2
          rw [inf_not_finite] at this
          exact absurd this (by decide)
      exact ⟨fun h => absurd h (by simp [hrf]), fun h => absurd h (by simp [hrf])⟩
  · rw [if_neg' hfin] at hr
    obtain ⟨-, hnf, -⟩ := hr
    have hrf : r.non_finite.isFinite = false := by
      rw [hnf]
      exact Bool.eq_false_iff.mpr fun h => hfin (finite_of_add h).2
    exact ⟨fun h => absurd h (by simp [hrf]), fun h => absurd h (by simp [hrf])⟩

/-- `add(x)` holds the sum plus `x`'s count. -/
theorem exact_add_holds (s : exact.ExactSum) (x : F64) (T : ℤ) (hs : Holds s T) :
    s.add x ⦃ r => Holds r (T + count x) ∧
      (r.non_finite.isFinite = true → s.non_finite.isFinite = true ∧ x.isFinite = true) ⦄ := by
  unfold exact.ExactSum.add
  apply WP.spec_mono (exact_add_scaled_holds s x 0#usize T hs)
  intro r hr
  have h0 : (0#usize).val = 0 := rfl
  rwa [h0, pow_zero, mul_one] at hr

/-- `merge(other)` holds the two sums' total; where it stays finite, so were both. -/
theorem exact_merge_holds (s o : exact.ExactSum) (T U : ℤ) (hs : Holds s T) (ho : Holds o U) :
    s.merge o ⦃ r => Holds r (T + U) ∧ (r.non_finite.isFinite = true →
      s.non_finite.isFinite = true ∧ o.non_finite.isFinite = true) ∧
      (r.terms.val < U64.max → s.terms.val < U64.max ∧ o.terms.val < U64.max) ⦄ := by
  apply WP.spec_mono (exact_merge_spec s o)
  rintro r ⟨hnf, hterms, hlv⟩
  have hboth : r.non_finite.isFinite = true →
      s.non_finite.isFinite = true ∧ o.non_finite.isFinite = true := fun h =>
    finite_of_add (by rw [← hnf]; exact h)
  have hcount : r.terms.val < U64.max → s.terms.val < U64.max ∧ o.terms.val < U64.max := by
    intro hlt
    rw [hterms, sat_add_val] at hlt
    rcases le_total U64.max (s.terms.val + o.terms.val) with h | h
    · rw [min_eq_left h] at hlt; exact absurd hlt (lt_irrefl _)
    · rw [min_eq_right h] at hlt; omega
  refine ⟨fun hrf => ?_, hboth, hcount⟩
  obtain ⟨hsf, hof⟩ := hboth hrf
  obtain ⟨hsz, hsm, hsb⟩ := hs hsf
  obtain ⟨hoz, hom, hob⟩ := ho hof
  refine ⟨by rw [hnf, hsz, hoz, zero_add_zero], ?_, fun hlt => ?_⟩
  · rw [hlv, Int.emod_emod_of_dvd _ (dvd_refl _), Int.add_emod, hsm, hom, ← Int.add_emod]
  · rw [hterms, sat_add_val] at hlt ⊢
    have h1 : s.terms.val + o.terms.val < U64.max := by
      rcases le_total U64.max (s.terms.val + o.terms.val) with h | h
      · rw [min_eq_left h] at hlt; exact absurd hlt (lt_irrefl _)
      · rw [min_eq_right h] at hlt; exact hlt
    rw [min_eq_right (le_of_lt h1)]
    push_cast
    calc |T + U| ≤ |T| + |U| := abs_add_le _ _
      _ ≤ s.terms.val * countBound + o.terms.val * countBound :=
          add_le_add (hsb (by omega)) (hob (by omega))
      _ = (s.terms.val + o.terms.val) * countBound := by ring

/-- `is_finite()`: where it holds, the non-finite sum is finite and the count unsaturated. -/
theorem exact_is_finite_spec (s : exact.ExactSum) :
    s.is_finite ⦃ b => b = true → s.non_finite.isFinite = true ∧ s.terms.val < U64.max ⦄ := by
  unfold exact.ExactSum.is_finite
  split
  · rename_i heq
    rw [WP.spec_ok]
    intro hb
    refine ⟨?_, ?_⟩
    · by_contra hf
      rw [Bool.not_eq_true] at hf
      rcases nonfinite_cases hf with hN | ⟨-, hI⟩
      · simp [BEq.beq, IEEEFloat.eq, IEEEFloat.le, hN] at heq
      · rw [eq_inf hI] at heq
        revert heq
        cases s.non_finite.sign <;> decide
    · have hlt : s.terms < core.num.U64.MAX := of_decide_eq_true hb
      have hmax : core.num.U64.MAX.val = U64.max := by
        rw [U64.max_eq]; simp [core.num.U64.MAX, U64.rMax]
      have := (UScalar.lt_equiv _ _).mp hlt
      rw [hmax] at this
      exact this
  · rw [WP.spec_ok]
    intro hb
    exact absurd hb (by decide)

/-- IEEE equality of a datum with itself where it is not NaN. -/
theorem beq_self_of_not_nan {x : F64} (h : x.isNaN = false) : (x == x) = true := by
  show IEEEFloat.eq x x = true
  have hlt : IEEEFloat.lt x x = false := by
    unfold IEEEFloat.lt
    rw [h, Bool.or_self, if_neg' Bool.false_ne_true]
    split
    · cases x.sign <;> simp_all
    · simp_all
  simp [IEEEFloat.eq, IEEEFloat.le, h, hlt]

/-- `is_finite()` of a sum that holds its count: exactly where the non-finite sum is finite and the
count unsaturated. -/
theorem exact_is_finite_iff (s : exact.ExactSum) {T : ℤ} (hs : Holds s T) :
    s.is_finite ⦃ b => b = true ↔ s.non_finite.isFinite = true ∧ s.terms.val < U64.max ⦄ := by
  have hmax : core.num.U64.MAX.val = U64.max := by
    rw [U64.max_eq]; simp [core.num.U64.MAX, U64.rMax]
  unfold exact.ExactSum.is_finite
  split
  · rename_i heq
    rw [WP.spec_ok]
    constructor
    · intro hb
      refine ⟨?_, ?_⟩
      · by_contra hf
        rw [Bool.not_eq_true] at hf
        rcases nonfinite_cases hf with hN | ⟨-, hI⟩
        · simp [BEq.beq, IEEEFloat.eq, IEEEFloat.le, hN] at heq
        · rw [eq_inf hI] at heq
          revert heq
          cases s.non_finite.sign <;> decide
      · have := (UScalar.lt_equiv _ _).mp (of_decide_eq_true hb)
        rw [hmax] at this
        exact this
    · rintro ⟨-, hlt⟩
      exact decide_eq_true ((UScalar.lt_equiv _ _).mpr (by rw [hmax]; exact hlt))
  · rename_i hne
    rw [WP.spec_ok]
    constructor
    · intro hb; exact absurd hb (by decide)
    · rintro ⟨hf, -⟩
      have hz := (hs hf).1
      rw [hz, zero_bits] at hne
      exact absurd (beq_self_of_not_nan (by rw [← zero_bits]; decide)) hne

/-- `add_times(n, x, scale)` holds the sum plus `n` times `x`'s count times `2^scale`; where it
stays finite, so was the sum, and `x` where `n` is not zero. -/
theorem exact_add_times_holds (s : exact.ExactSum) (n : Std.U64) (x : F64) (sc : Std.Usize)
    (T : ℤ) (hs : Holds s T) (hsc : sc.val + 64 ≤ Usize.max) :
    s.add_times n x sc ⦃ r => Holds r (T + n.val * count x * 2 ^ sc.val) ∧
      (r.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
        (n.val ≠ 0 → x.isFinite = true)) ⦄ := by
  unfold exact.ExactSum.add_times exact.ExactSum.add_times_loop
  apply loop.spec_decr_nat (fun (st : exact.ExactSum × Std.Usize) => 64 - st.2.val)
    (fun st => st.2.val ≤ 64 ∧
      Holds st.1 (T + (n.val % 2 ^ st.2.val : ℕ) * count x * 2 ^ sc.val) ∧
      (st.1.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
        (n.val % 2 ^ st.2.val ≠ 0 → x.isFinite = true)))
  · rintro ⟨a, t⟩ ⟨ht, hh, hfin⟩
    dsimp only at ht hh hfin ⊢
    unfold exact.ExactSum.add_times_loop.body
    split
    · rename_i hlt
      have ht64 : t.val < 64 := by scalar_tac
      have hsplit : n.val % 2 ^ (t.val + 1) =
          n.val % 2 ^ t.val + 2 ^ t.val * (n.val / 2 ^ t.val % 2) := by
        rw [pow_succ, Nat.mod_mul]
      apply WP.spec_bind (U64.ShiftRight_spec n t (by omega))
      rintro i ⟨hi, -⟩
      have hiv : i.val = n.val / 2 ^ t.val := by rw [hi, Nat.shiftRight_eq_div_pow]
      step as ⟨b, hb⟩
      have hbv : b.val = n.val / 2 ^ t.val % 2 := by rw [hb, hiv]
      split
      · rename_i h1
        have hb1 : n.val / 2 ^ t.val % 2 = 1 := by rw [← hbv, u64_eq_lit.mp h1]; rfl
        step as ⟨k, hk⟩
        apply WP.spec_bind (exact_add_scaled_holds a x k _ hh)
        rintro r ⟨hr, hrf⟩
        step as ⟨t1, ht1⟩
        refine ⟨by omega, ?_, fun h => ?_, by omega⟩
        · rw [ht1]
          refine holds_congr (fun _ => ?_) hr
          rw [hk, hsplit, hb1, pow_add]
          push_cast
          ring
        · obtain ⟨ha, hx⟩ := hrf h
          exact ⟨(hfin ha).1, fun _ => hx⟩
      · rename_i h1
        have hb0 : n.val / 2 ^ t.val % 2 = 0 := by
          have : b.val ≠ 1 := fun e => h1 (u64_eq_lit.mpr (by rw [e]; rfl))
          omega
        step as ⟨t1, ht1⟩
        refine ⟨by omega, ?_, fun h => ?_, by omega⟩
        · rw [ht1, hsplit, hb0, mul_zero, add_zero]
          exact hh
        · obtain ⟨ha, hx⟩ := hfin h
          exact ⟨ha, fun hn => hx (by rw [ht1, hsplit, hb0, mul_zero, add_zero] at hn; exact hn)⟩
    · rename_i hge
      have ht64 : t.val = 64 := by scalar_tac
      rw [WP.spec_ok]
      have hn64 : n.val % 2 ^ t.val = n.val := by rw [ht64]; exact Nat.mod_eq_of_lt n.hBounds
      rw [hn64] at hh hfin
      exact ⟨hh, hfin⟩
  · have h0 : ((s, 0#usize).2 : Std.Usize).val = 0 := rfl
    refine ⟨by rw [h0]; omega, holds_congr (fun _ => ?_) hs, fun h => ⟨h, fun hn => ?_⟩⟩
    · rw [h0, pow_zero, Nat.mod_one]; simp
    · rw [h0, pow_zero, Nat.mod_one] at hn; exact absurd rfl hn

/-- `at_least(other)`: whether the limbs' difference, in two's complement, is not negative. -/
theorem exact_at_least_spec (s o : exact.ExactSum) :
    s.at_least o ⦃ b => (b = true ↔
      ((limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod) < halfMod) ⦄ := by
  unfold exact.ExactSum.at_least
  apply WP.spec_bind (Pₘ := fun (top : Std.U64) =>
    top.val = ((limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod).toNat / 2 ^ (64 * 33))
  · unfold exact.ExactSum.at_least_loop
    apply loop.spec_decr_nat
      (fun (st : Std.U64 × Std.U64 × Std.Usize) => 34 - st.2.2.val)
      (fun st => st.2.2.val ≤ 34 ∧ st.1.val ≤ 1 ∧ ∃ D : ℕ, D < 2 ^ (64 * st.2.2.val) ∧
        ((limbsVal s.limbs.val % 2 ^ (64 * st.2.2.val) : ℕ) : ℤ) +
            st.1.val * 2 ^ (64 * st.2.2.val) =
          ((limbsVal o.limbs.val % 2 ^ (64 * st.2.2.val) : ℕ) : ℤ) + D ∧
        (0 < st.2.2.val → st.2.1.val = D / 2 ^ (64 * (st.2.2.val - 1))))
    · rintro ⟨bw, top, i⟩ ⟨hi34, hbw, D, hD, hinv, htop⟩
      dsimp only at hi34 hbw hD hinv htop ⊢
      unfold exact.ExactSum.at_least_loop.body
      simp only [exact.SUM_LIMBS, lift, bind_ok]
      split
      · rename_i hlt
        have hi : i.val < 34 := by scalar_tac
        apply WP.spec_bind (Array.index_usize_spec s.limbs i (by rw [limbs_len]; exact hi))
        intro a ha
        apply WP.spec_bind (Array.index_usize_spec o.limbs i (by rw [limbs_len]; exact hi))
        intro b hb
        have ha' : s.limbs.val[i.val]! = a := by rw [ha, limbs_get s.limbs i.val hi]
        have hb' : o.limbs.val[i.val]! = b := by rw [hb, limbs_get o.limbs i.val hi]
        have hal := u64_lt a
        have hbl := u64_lt b
        set d := core.num.U64.wrapping_sub a b with hd
        have hdv : d.val = (a.val + (2 ^ 64 - b.val)) % 2 ^ 64 := wsub_val a b
        set tot := core.num.U64.wrapping_sub d bw with htot
        have htv : tot.val = (d.val + (2 ^ 64 - bw.val)) % 2 ^ 64 := wsub_val d bw
        have hb1 := fromBool_lt a b
        have hb2 := fromBool_lt d bw
        have hb1' : (core.convert.num.FromU64Bool.from (decide (a < b))).val ≤ 1 := by
          rw [hb1]; split <;> omega
        have hb2' : (core.convert.num.FromU64Bool.from (decide (d < bw))).val ≤ 1 := by
          rw [hb2]; split <;> omega
        step as ⟨bw1, hbw1⟩
        step as ⟨i1, hi1⟩
        have hkey : tot.val + b.val + bw.val = a.val + bw1.val * 2 ^ 64 := by
          rw [hbw1, hb1, hb2]; split_ifs <;> omega
        have hSs : limbsVal s.limbs.val % 2 ^ (64 * (i.val + 1)) =
            limbsVal s.limbs.val % 2 ^ (64 * i.val) + 2 ^ (64 * i.val) * a.val := by
          have h := limbsVal_mod s.limbs.val i.val 64 (by rw [limbs_length]; exact hi) le_rfl
          rw [limbsVal_take, ha', Nat.mod_eq_of_lt hal] at h
          rw [show 64 * (i.val + 1) = 64 * i.val + 64 by ring, h]
        have hOs : limbsVal o.limbs.val % 2 ^ (64 * (i.val + 1)) =
            limbsVal o.limbs.val % 2 ^ (64 * i.val) + 2 ^ (64 * i.val) * b.val := by
          have h := limbsVal_mod o.limbs.val i.val 64 (by rw [limbs_length]; exact hi) le_rfl
          rw [limbsVal_take, hb', Nat.mod_eq_of_lt hbl] at h
          rw [show 64 * (i.val + 1) = 64 * i.val + 64 by ring, h]
        have htl := u64_lt tot
        refine ⟨by omega, by rw [hbw1, hb1, hb2]; split_ifs <;> omega,
          ⟨D + 2 ^ (64 * i.val) * tot.val, ?_, ?_, fun _ => ?_⟩, by omega⟩
        · rw [hi1]
          calc D + 2 ^ (64 * i.val) * tot.val < 2 ^ (64 * i.val) + 2 ^ (64 * i.val) * tot.val :=
                Nat.add_lt_add_right hD _
            _ = 2 ^ (64 * i.val) * (tot.val + 1) := by ring
            _ ≤ 2 ^ (64 * i.val) * 2 ^ 64 := Nat.mul_le_mul_left _ (by omega)
            _ = 2 ^ (64 * (i.val + 1)) := by rw [← pow_add]; congr 1
        · rw [hi1, hSs, hOs]
          have hkeyZ : (tot.val : ℤ) + b.val + bw.val = a.val + bw1.val * 2 ^ 64 := by
            exact_mod_cast hkey
          push_cast at hinv ⊢
          rw [show 64 * (i.val + 1) = 64 * i.val + 64 by ring, pow_add]
          linear_combination hinv - (2 : ℤ) ^ (64 * i.val) * hkeyZ
        · rw [hi1, show i.val + 1 - 1 = i.val by omega]
          rw [Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hD, zero_add]
      · rename_i hge
        have hi' : i.val = 34 := by scalar_tac
        rw [WP.spec_ok]
        rw [hi'] at hD hinv htop
        rw [← limbsModZ] at hinv
        have hM : (2 : ℕ) ^ (64 * 34) = limbsMod := by rw [limbsMod_def]
        rw [hM, Nat.mod_eq_of_lt (limbs_lt s.limbs), Nat.mod_eq_of_lt (limbs_lt o.limbs)] at hinv
        rw [hM] at hD
        have hDm : ((limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod) = D := by
          have : (limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) =
              D + (-(bw.val : ℤ)) * limbsMod := by
            linear_combination hinv
          rw [this, Int.add_mul_emod_self_right]
          exact Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hD)
        rw [hDm, Int.toNat_natCast]
        have h33 := htop (by norm_num)
        rwa [show (34 : ℕ) - 1 = 33 from rfl] at h33
    · refine ⟨by simp, by simp, 0, by simp, by simp, fun h => absurd h (by simp)⟩
  · intro top htop
    apply WP.spec_bind (U64.ShiftRight_IScalar_spec top 63#i32 (by decide) (by decide))
    rintro ng ⟨hng, -⟩
    have hMpos : (0 : ℤ) < limbsMod := by rw [limbsMod_def]; positivity
    have hnn : 0 ≤ (limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod :=
      Int.emod_nonneg _ hMpos.ne'
    set D := ((limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod).toNat
    have hD : (D : ℤ) = (limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod :=
      Int.toNat_of_nonneg hnn
    have hngv : ng.val = D / halfMod := by
      rw [hng, i32_63, Nat.shiftRight_eq_div_pow, htop, Nat.div_div_eq_div_mul, ← pow_add,
        show 64 * 33 + 63 = 64 * 34 - 1 from rfl, ← halfMod_def]
    have h00 : (0#u64).val = 0 := rfl
    rw [WP.spec_ok, decide_eq_true_iff, u64_eq_lit, hngv, h00, ← hD]
    constructor
    · intro h0
      have : D < halfMod := by
        by_contra hc
        have : 1 ≤ D / halfMod :=
          (Nat.one_le_div_iff (by rw [halfMod_def]; positivity)).mpr (by omega)
        omega
      exact_mod_cast this
    · intro h
      exact Nat.div_eq_of_lt (by exact_mod_cast h)

/-- `s` holds exactly `T`: its non-finite sum finite and its count unsaturated. -/
def ExactAt (s : exact.ExactSum) (T : ℤ) : Prop :=
  Holds s T ∧ s.non_finite.isFinite = true ∧ s.terms.val < U64.max

theorem exactAt_of {s : exact.ExactSum} {T : ℤ} (h : Holds s T)
    (hf : s.non_finite.isFinite = true ∧ s.terms.val < U64.max) : ExactAt s T :=
  ⟨h, hf.1, hf.2⟩

/-- An exact count is less than half the signed range from zero. -/
theorem exactAt_bound {s : exact.ExactSum} {T : ℤ} (h : ExactAt s T) : 2 * |T| < halfMod := by
  obtain ⟨hh, hf, ht⟩ := h
  obtain ⟨-, -, hb⟩ := hh hf
  have h1 := hb ht
  have h77 : 2 * s.terms.val < 2 ^ 77 := by rw [U64.max_eq] at ht; omega
  have hc : (0 : ℤ) < countBound := by rw [countBound_def]; positivity
  calc 2 * |T| ≤ 2 * (s.terms.val * countBound) := by linarith
    _ = ((2 * s.terms.val : ℕ) : ℤ) * countBound := by push_cast; ring
    _ < 2 ^ 77 * countBound := mul_lt_mul_of_pos_right (by exact_mod_cast h77) hc
    _ = halfMod := by exact_mod_cast count_room

theorem exactAt_limbs {s : exact.ExactSum} {T : ℤ} (h : ExactAt s T) :
    (limbsVal s.limbs.val : ℤ) % limbsMod = T % limbsMod :=
  (h.1 h.2.1).2.1

/-- A count less than half the signed range from zero, modulo `2^2176`: itself where not negative,
else past `2^2175`. -/
theorem small_emod {D : ℤ} (h : |D| < halfMod) :
    (0 ≤ D → D % limbsMod = D) ∧ (D < 0 → D % limbsMod = D + limbsMod) := by
  have hM : (limbsMod : ℤ) = 2 * halfMod := by exact_mod_cast limbsMod_half
  have hD := abs_lt.mp h
  refine ⟨fun h0 => Int.emod_eq_of_lt h0 (by rw [hM]; linarith), fun h0 => ?_⟩
  have hshift : D % (limbsMod : ℤ) = (D + 1 * limbsMod) % limbsMod :=
    (Int.add_mul_emod_self_right _ _ _).symm
  rw [hshift, one_mul]
  exact Int.emod_eq_of_lt (by rw [hM]; linarith) (by linarith)

/-- `at_least(other)` on exact counts compares them. -/
theorem at_least_exact (s o : exact.ExactSum) {T U : ℤ} (hs : ExactAt s T) (ho : ExactAt o U) :
    s.at_least o ⦃ b => (b = true ↔ U ≤ T) ⦄ := by
  apply WP.spec_mono (exact_at_least_spec s o)
  intro b hb
  rw [hb]
  have hd : ((limbsVal s.limbs.val - limbsVal o.limbs.val : ℤ) % limbsMod) =
      (T - U) % limbsMod := by
    rw [Int.sub_emod, exactAt_limbs hs, exactAt_limbs ho, ← Int.sub_emod]
  rw [hd]
  have hM : (limbsMod : ℤ) = 2 * halfMod := by exact_mod_cast limbsMod_half
  have hbT := exactAt_bound hs
  have hbU := exactAt_bound ho
  have habs : |T - U| < halfMod := abs_lt.mpr
    ⟨by linarith [le_abs_self U, neg_abs_le T], by linarith [le_abs_self T, neg_abs_le U]⟩
  have hD := abs_lt.mp habs
  rcases le_or_gt 0 (T - U) with h0 | h0
  · rw [(small_emod habs).1 h0]
    exact ⟨fun _ => by linarith, fun _ => by linarith⟩
  · rw [(small_emod habs).2 h0, hM]
    exact ⟨fun h => by linarith, fun h => by linarith⟩

/-- `is_negative()` on an exact count: whether it is below zero. -/
theorem is_negative_exact (s : exact.ExactSum) {T : ℤ} (hs : ExactAt s T) :
    s.is_negative ⦃ b => (b = true ↔ T < 0) ⦄ := by
  apply WP.spec_mono (exact_is_negative_spec s)
  intro b hb
  rw [hb]
  have hT := exactAt_bound hs
  have hM : (limbsMod : ℤ) = 2 * halfMod := by exact_mod_cast limbsMod_half
  have habs : |T| < halfMod := by linarith [abs_nonneg T]
  have hl : (limbsVal s.limbs.val : ℤ) = T % limbsMod := by
    rw [← exactAt_limbs hs, emod_limbs]
  have hT' := abs_lt.mp habs
  rcases le_or_gt 0 T with h0 | h0
  · rw [(small_emod habs).1 h0] at hl
    constructor
    · intro h; have : ((halfMod : ℕ) : ℤ) ≤ limbsVal s.limbs.val := by exact_mod_cast h
      linarith
    · intro h; linarith
  · rw [(small_emod habs).2 h0, hM] at hl
    constructor
    · intro _; exact h0
    · intro _
      have : ((halfMod : ℕ) : ℤ) ≤ limbsVal s.limbs.val := by linarith
      exact_mod_cast this

/-- `is_zero()` on an exact count: whether it is zero. -/
theorem is_zero_exact (s : exact.ExactSum) {T : ℤ} (hs : ExactAt s T) :
    s.is_zero ⦃ b => (b = true ↔ T = 0) ⦄ := by
  apply WP.spec_mono (exact_is_zero_spec s)
  intro b hb
  rw [hb]
  have hT := exactAt_bound hs
  have hM : (limbsMod : ℤ) = 2 * halfMod := by exact_mod_cast limbsMod_half
  have habs : |T| < halfMod := by linarith [abs_nonneg T]
  have hl : (limbsVal s.limbs.val : ℤ) = T % limbsMod := by
    rw [← exactAt_limbs hs, emod_limbs]
  have hT' := abs_lt.mp habs
  constructor
  · intro h0
    rw [h0, Nat.cast_zero] at hl
    rcases le_or_gt 0 T with h1 | h1
    · rw [(small_emod habs).1 h1] at hl; exact hl.symm
    · rw [(small_emod habs).2 h1, hM] at hl; linarith
  · intro h0
    rw [h0, Int.zero_emod] at hl
    exact_mod_cast hl

end Rime.Facts
