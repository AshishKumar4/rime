import RimePtx.Funs
import NV.PTX.Sem.Int

/-!
# Rime's instruction semantics are nvgpu-lean's

`rime_ptx::codegen::semantics` states what each instruction makes of its operands, as functions from integers to
integers that the audit runs (`machine/`). nvgpu-lean states the same instructions' values (`NV.PTX.Sem`). Proved here,
on Aeneas's extraction of Rime's functions, for every width up to 64:
- `int_add_refines`, `int_sub_refines`: `int_add` and `int_sub` are `NV.PTX.Sem.Int.add` and `.sub` without saturation
  on every scalar integer type of 8, 16, 32 or 64 bits, signed or not (nvgpu-lean reads a signed one's value
  sign-extended, `toInt_signed_narrow`, `toInt_signed_64`, the same word modulo `2 ^ w`, `toInt_emod`);
- `mul_lo_refines`, `mad_lo_refines`: `mul_lo` and `mad_lo` are `mul.lo` and unsaturated `mad.lo` on every integer type
  of those widths;
- `int_neg_refines`: `int_neg` is `neg` on every scalar integer type of those widths;
- `shl_refines`: `shl` is `shl` for every amount a 32-bit register holds (the shift's amount operand);
- `low_refines`: `low`, the bits moves and conversions between integers keep, is `NV.PTX.Sem.mask`.

Each is a statement about every 64-bit word of each operand: Rime's value, as the word it is, is nvgpu-lean's. The
right shifts, divisions, comparisons and the floats follow.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx.Semantics

/-! ## Rime's side: the extracted functions' values -/

private theorem pow_lt_i128 (w : Nat) (hw : w ≤ 64) : (2 : Int) ^ w < 2 ^ 127 := by
  have : (2 : Int) ^ w ≤ 2 ^ 64 := pow_le_pow_right₀ (by norm_num) hw
  have : (2 : Int) ^ 64 < 2 ^ 127 := by norm_num
  omega

private theorem pow_pos_int (w : Nat) : (0 : Int) < 2 ^ w := by positivity

private theorem mk_val (b : BitVec IScalarTy.I128.numBits) : (IScalar.mk b : Std.I128).val = b.toInt := rfl

private theorem ite_is {c : Prop} [Decidable c] {α : Type} {a b : α} (h : c) : (if c then a else b) = a := by
  simp [h]

private theorem ite_not {c : Prop} [Decidable c] {α : Type} {a b : α} (h : ¬ c) : (if c then a else b) = b := by
  simp [h]

/-- `1 << width`, an `i128`, is `2 ^ width` for every width up to 64. -/
theorem shl_one_spec (width : Std.U32) (hw : width.val ≤ 64) :
    (1#i128 <<< width) ⦃ z => z.val = 2 ^ width.val ⦄ := by
  apply WP.spec_mono (IScalar.ShiftLeft_spec 1#i128 width (by simp [IScalarTy.numBits]; omega))
  intro z ⟨hz, _⟩
  have h1 : ((1#i128 : Std.I128) : Int) = 1 := by rfl
  rw [hz, Int.shiftLeft_eq, h1, one_mul]
  have hlt := pow_lt_i128 width.val hw
  have hpos := pow_pos_int width.val
  rw [Int.bmod_def]
  simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
  have hbig : (2 : Int) ^ 127 < (2 ^ 128 + 1) / 2 + 1 := by norm_num
  have h127 : (2 : Int) ^ 127 < 2 ^ 128 := by norm_num
  rw [Int.emod_eq_of_lt hpos.le (by omega)]
  split_ifs with h
  · rfl
  · exfalso; apply h; omega

/-- `number(false, width, a)`: the last `width` bits of `a`. -/
theorem number_unsigned_spec (width : Std.U32) (a : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.number false width a ⦃ v => v.val = ((a.val % 2 ^ width.val : Nat) : Int) ⦄ := by
  unfold codegen.semantics.number
  simp only [lift, bind_ok]
  have ha : (UScalar.hcast .I128 a).val = (a.val : Int) := by
    rw [UScalar.hcast_val_eq, Int.bmod_def]
    simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
    have h64 : (a.val : Int) < 2 ^ 64 := by exact_mod_cast (show a.val < 2 ^ 64 by scalar_tac)
    have hbig : (2 : Int) ^ 64 < (2 ^ 128 + 1) / 2 := by norm_num
    have hmod : (a.val : Int) % 2 ^ 128 = a.val := Int.emod_eq_of_lt (by positivity) (by omega)
    rw [hmod]
    split_ifs with h
    · rfl
    · exfalso; apply h; omega
  apply WP.spec_bind (shl_one_spec width hw)
  intro i1 hi1
  have hnz : i1.val ≠ 0 := by rw [hi1]; exact (pow_pos_int width.val).ne'
  apply WP.spec_bind (IScalar.rem_spec (UScalar.hcast .I128 a) hnz)
  intro val hval
  simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [hval, ha, hi1, Int.tmod_eq_emod_of_nonneg (by positivity)]
  push_cast
  rfl

/-- `wrapped(width, val)`: `val` modulo `2 ^ width`, the word it is. -/
theorem wrapped_spec (width : Std.U32) (val : Std.I128) (hw : width.val ≤ 64) :
    codegen.semantics.wrapped width val ⦃ r => (r.val : Int) = val.val % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.wrapped
  apply WP.spec_bind (shl_one_spec width hw)
  intro i hi
  unfold core.num.I128.rem_euclid
  have hpos := pow_pos_int width.val
  have hlt := pow_lt_i128 width.val hw
  have hnm : ¬(i.val = 0 ∨ (val.val = IScalar.min .I128 ∧ i.val = -1)) := by
    rw [hi]; omega
  rw [ite_not hnm]
  simp only [bind_ok, WP.spec_ok]
  rw [IScalar.hcast_val_eq, mk_val, hi]
  have hnn : 0 ≤ val.val % 2 ^ width.val := Int.emod_nonneg _ hpos.ne'
  have hlt' : val.val % 2 ^ width.val < 2 ^ width.val := Int.emod_lt_of_pos _ hpos
  have hval : (BitVec.ofInt IScalarTy.I128.numBits (val.val % 2 ^ width.val)).toInt = val.val % 2 ^ width.val := by
    rw [BitVec.toInt_ofInt, Int.bmod_def]
    simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
    have hbig : (2 : Int) ^ 127 < (2 ^ 128 + 1) / 2 + 1 := by norm_num
    have h127 : (2 : Int) ^ 127 < 2 ^ 128 := by norm_num
    rw [Int.emod_eq_of_lt hnn (by omega)]
    split_ifs with h
    · rfl
    · exfalso; apply h; omega
  rw [hval]
  have h64 : val.val % 2 ^ width.val < 2 ^ UScalarTy.numBits .U64 := by
    simp only [UScalarTy.numBits]
    have : (2 : Int) ^ width.val ≤ 2 ^ 64 := pow_le_pow_right₀ (by norm_num) hw
    omega
  rw [Int.emod_eq_of_lt hnn h64, Int.toNat_of_nonneg hnn]

/-- `int_add(width, a, b)`: the sum of the last `width` bits of each, modulo `2 ^ width`. -/
theorem int_add_spec (width : Std.U32) (a b : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.int_add width a b ⦃ r =>
      r.val = (a.val % 2 ^ width.val + b.val % 2 ^ width.val) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_add
  apply WP.spec_bind (number_unsigned_spec width a hw)
  intro i hi
  apply WP.spec_bind (number_unsigned_spec width b hw)
  intro i1 hi1
  have hpw : (2 : Int) ^ width.val ≤ 2 ^ 64 := pow_le_pow_right₀ (by norm_num) hw
  have ha : a.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  have hb : b.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  apply WP.spec_bind (IScalar.add_spec (x := i) (y := i1)
    (by rw [hi, hi1]; simp only [IScalar.min, IScalarTy.numBits]; push_cast; omega)
    (by rw [hi, hi1]; simp only [IScalar.max, IScalarTy.numBits]; push_cast; omega))
  intro i2 hi2
  apply WP.spec_mono (wrapped_spec width i2 hw)
  intro r hr
  rw [hi2, hi, hi1] at hr
  have : ((a.val % 2 ^ width.val + b.val % 2 ^ width.val) % 2 ^ width.val : Nat) = (r.val : Int) := by
    rw [hr]; push_cast; rfl
  exact_mod_cast this.symm

/-- `int_sub(width, a, b)`: the difference of the last `width` bits of each, modulo `2 ^ width`. -/
theorem int_sub_spec (width : Std.U32) (a b : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.int_sub width a b ⦃ r =>
      (r.val : Int) = (((a.val % 2 ^ width.val : Nat) : Int) - (b.val % 2 ^ width.val : Nat)) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_sub
  apply WP.spec_bind (number_unsigned_spec width a hw)
  intro i hi
  apply WP.spec_bind (number_unsigned_spec width b hw)
  intro i1 hi1
  have hpw : (2 : Int) ^ width.val ≤ 2 ^ 64 := pow_le_pow_right₀ (by norm_num) hw
  have ha : a.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  have hb : b.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  apply WP.spec_bind (IScalar.sub_spec (x := i) (y := i1)
    (by rw [hi, hi1]; simp only [IScalar.min, IScalarTy.numBits]; push_cast; omega)
    (by rw [hi, hi1]; simp only [IScalar.max, IScalarTy.numBits]; push_cast; omega))
  intro i2 hi2
  apply WP.spec_mono (wrapped_spec width i2 hw)
  intro r hr
  rw [hr, hi2, hi, hi1]

/-- `1 << width`, a `u128`, is `2 ^ width` for every width up to 64. -/
theorem shl_one_u128_spec (width : Std.U32) (hw : width.val ≤ 64) :
    (1#u128 <<< width) ⦃ z => z.val = 2 ^ width.val ⦄ := by
  apply WP.spec_mono (U128.ShiftLeft_spec 1#u128 width (by omega))
  intro z ⟨hz, _⟩
  rw [hz, Nat.shiftLeft_eq]
  have h1 : (1#u128 : Std.U128).val = 1 := rfl
  rw [h1, one_mul]
  apply Nat.mod_eq_of_lt
  have : (2 : Nat) ^ width.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by norm_num) hw
  have h128 : (2 : Nat) ^ 64 < 2 ^ 128 := by norm_num
  simp only [U128.size, U128.numBits, UScalarTy.numBits]
  omega

private theorem u64_cast_u128 (a : Std.U64) : (UScalar.cast .U128 a).val = a.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have : a.val < 2 ^ 64 := by scalar_tac
  simp only [UScalarTy.numBits]; omega

/-- `low(width, a)`: the last `width` bits of `a`. -/
theorem low_spec (width : Std.U32) (a : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.low width a ⦃ r => r.val = a.val % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.low
  simp only [lift, bind_ok]
  apply WP.spec_bind (shl_one_u128_spec width hw)
  intro i1 hi1
  have hnz : i1.val ≠ 0 := by rw [hi1]; positivity
  apply WP.spec_bind (U128.rem_spec (UScalar.cast .U128 a) hnz)
  intro i2 hi2
  rw [WP.spec_ok, UScalar.cast_val_eq, hi2, u64_cast_u128, hi1]
  apply Nat.mod_eq_of_lt
  have : a.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  have : (2 : Nat) ^ width.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by norm_num) hw
  simp only [UScalarTy.numBits]; omega

/-- `mul_lo(width, a, b)`: the last `width` bits of the product of the last `width` bits of each. -/
theorem mul_lo_spec (width : Std.U32) (a b : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.mul_lo width a b ⦃ r =>
      r.val = a.val % 2 ^ width.val * (b.val % 2 ^ width.val) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.mul_lo
  simp only [lift, bind_ok]
  apply WP.spec_bind (shl_one_u128_spec width hw)
  intro i1 hi1
  have hnz : i1.val ≠ 0 := by rw [hi1]; positivity
  apply WP.spec_bind (U128.rem_spec (UScalar.cast .U128 a) hnz)
  intro i2 hi2
  apply WP.spec_bind (U128.rem_spec (UScalar.cast .U128 b) hnz)
  intro i4 hi4
  have hpw : (2 : Nat) ^ width.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by norm_num) hw
  have ha : a.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  have hb : b.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  rw [u64_cast_u128, hi1] at hi2
  rw [u64_cast_u128, hi1] at hi4
  have hprod : i2.val * i4.val ≤ UScalar.max .U128 := by
    rw [hi2, hi4]
    have : a.val % 2 ^ width.val * (b.val % 2 ^ width.val) ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) :=
      Nat.mul_le_mul (by omega) (by omega)
    simp only [UScalar.max, UScalarTy.numBits]; omega
  apply WP.spec_bind (UScalar.mul_spec (x := i2) (y := i4) hprod)
  intro all hall
  apply WP.spec_bind (U128.rem_spec all hnz)
  intro i5 hi5
  rw [WP.spec_ok, UScalar.cast_val_eq, hi5, hall, hi2, hi4, hi1]
  apply Nat.mod_eq_of_lt
  have : a.val % 2 ^ width.val * (b.val % 2 ^ width.val) % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
  simp only [UScalarTy.numBits]; omega

/-- `mad_lo(width, a, b, c)`: the last `width` bits of the product's last `width` bits plus `c`'s. -/
theorem mad_lo_spec (width : Std.U32) (a b c : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.mad_lo width a b c ⦃ r =>
      r.val = (a.val % 2 ^ width.val * (b.val % 2 ^ width.val) + c.val % 2 ^ width.val) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.mad_lo
  apply WP.spec_bind (mul_lo_spec width a b hw)
  intro i hi
  apply WP.spec_mono (int_add_spec width i c hw)
  intro r hr
  rw [hr, hi, Nat.mod_mod, Nat.mod_add_mod]

/-- `int_neg(width, a)`: the negation of the last `width` bits of `a`, modulo `2 ^ width`. -/
theorem int_neg_spec (width : Std.U32) (a : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.int_neg width a ⦃ r =>
      (r.val : Int) = (-((a.val % 2 ^ width.val : Nat) : Int)) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_neg
  apply WP.spec_bind (number_unsigned_spec width a hw)
  intro i hi
  have hne : (i : Int) ≠ IScalar.min .I128 := by
    rw [hi]; simp only [IScalar.min, IScalarTy.numBits]; omega
  apply WP.spec_bind (IScalar.neg_step i hne)
  intro i1 hi1
  apply WP.spec_mono (wrapped_spec width i1 hw)
  intro r hr
  rw [hr, hi1, hi]

/-- `shl(width, a, by)`, `by` a 32-bit amount: none of `a`'s bits where `by` is the width or more, else the last `width`
bits of `a` shifted by `by`. -/
theorem shl_spec (width : Std.U32) (a b : Std.U64) (hw : width.val ≤ 64) (hb : b.val < 2 ^ 32) :
    codegen.semantics.shl width a b ⦃ r =>
      r.val = if width.val ≤ b.val then 0 else a.val * 2 ^ b.val % 2 ^ width.val ⦄ := by
  have ha : a.val < 2 ^ 64 := by scalar_tac
  unfold codegen.semantics.shl
  simp only [lift, bind_ok]
  apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 32#i32 (by decide) (by decide))
  intro i ⟨hi, _⟩
  have h1u : (1#u64 : Std.U64).val = 1 := rfl
  have h32 : (32#i32 : Std.I32).toNat = 32 := rfl
  have hi' : i.val = 2 ^ 32 := by
    rw [hi, h1u, h32, Nat.one_shiftLeft]
    exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
  have hnz : i.val ≠ 0 := by rw [hi']; positivity
  apply WP.spec_bind (U64.rem_spec b hnz)
  intro by1 hby1
  have hby : by1.val = b.val := by rw [hby1, hi', Nat.mod_eq_of_lt hb]
  have hwc : (UScalar.cast .U64 width).val = width.val := by
    rw [UScalar.cast_val_eq]; apply Nat.mod_eq_of_lt; simp only [UScalarTy.numBits]; omega
  by_cases hge : width.val ≤ b.val
  · rw [ite_is (show by1 >= UScalar.cast .U64 width from (UScalar.le_equiv _ _).mpr (by rw [hwc, hby]; exact hge)),
      WP.spec_ok, ite_is hge]
    rfl
  · rw [ite_not (fun h => hge (by have := (UScalar.le_equiv _ _).mp h; rwa [hwc, hby] at this)), ite_not hge]
    apply WP.spec_bind (U128.ShiftLeft_spec 1#u128 by1 (by rw [hby]; omega))
    intro i3 ⟨hi3, _⟩
    have h1 : (1#u128 : Std.U128).val = 1 := rfl
    have hpow : (2 : Nat) ^ b.val < 2 ^ 64 := Nat.pow_lt_pow_right (by norm_num) (by omega)
    have h128 : (2 : Nat) ^ 64 < 2 ^ 128 := by norm_num
    have hi3' : i3.val = 2 ^ b.val := by
      rw [hi3, Nat.shiftLeft_eq, h1, one_mul, hby]
      apply Nat.mod_eq_of_lt
      simp only [U128.size, U128.numBits, UScalarTy.numBits]; omega
    have hprod : (UScalar.cast .U128 a).val * i3.val ≤ UScalar.max .U128 := by
      rw [u64_cast_u128, hi3']
      have : a.val * 2 ^ b.val ≤ (2 ^ 64 - 1) * 2 ^ 64 := Nat.mul_le_mul (by omega) hpow.le
      simp only [UScalar.max, UScalarTy.numBits]; omega
    apply WP.spec_bind (UScalar.mul_spec (x := UScalar.cast .U128 a) (y := i3) hprod)
    intro i4 hi4
    apply WP.spec_bind (shl_one_u128_spec width hw)
    intro i5 hi5
    have hnz5 : i5.val ≠ 0 := by rw [hi5]; positivity
    apply WP.spec_bind (U128.rem_spec i4 hnz5)
    intro i6 hi6
    rw [WP.spec_ok, UScalar.cast_val_eq, hi6, hi4, u64_cast_u128, hi3', hi5]
    apply Nat.mod_eq_of_lt
    have : a.val * 2 ^ b.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
    have : (2 : Nat) ^ width.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by norm_num) hw
    simp only [UScalarTy.numBits]; omega

/-! ## nvgpu-lean's side -/

open NV.PTX.Sem in
/-- `mask w x`: the last `w` bits of `x`. -/
theorem mask_toNat (w : Nat) (x : UInt64) (hw : w ≤ 64) : (mask w x).toNat = x.toNat % 2 ^ w := by
  unfold mask
  split_ifs with h
  · have hw64 : w = 64 := by omega
    subst hw64
    exact (Nat.mod_eq_of_lt x.toNat_lt).symm
  · have hlt : w < 64 := by omega
    have hpow : (2 : Nat) ^ w < 2 ^ 64 := Nat.pow_lt_pow_right (by norm_num) hlt
    have hone : ((1 : UInt64) <<< w.toUInt64).toNat = 2 ^ w := by
      rw [UInt64.toNat_shiftLeft, Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : w < 2 ^ 64),
        Nat.mod_eq_of_lt hlt, UInt64.toNat_one, Nat.one_shiftLeft, Nat.mod_eq_of_lt hpow]
    have hm : (((1 : UInt64) <<< w.toUInt64) - 1).toNat = 2 ^ w - 1 := by
      rw [UInt64.toNat_sub_of_le _ _ (by rw [UInt64.le_iff_toNat_le, hone, UInt64.toNat_one]; exact Nat.one_le_two_pow),
        hone, UInt64.toNat_one]
    rw [UInt64.toNat_and, hm, Nat.and_two_pow_sub_one_eq_mod]

open NV.PTX.Sem in
/-- `ofInt w i`: `i` modulo `2 ^ w`. -/
theorem ofInt_toNat (w : Nat) (i : Int) (hw : w ≤ 64) : ((ofInt w i).toNat : Int) = i % 2 ^ w := by
  unfold ofInt
  rw [mask_toNat w _ hw]
  have hof : ((UInt64.ofInt i).toNat : Int) = i % 2 ^ 64 := by
    simp only [UInt64.ofInt, UInt64.toNat_ofNat']
    push_cast
    omega
  have hdvd : (2 : Int) ^ w ∣ 2 ^ 64 := pow_dvd_pow 2 hw
  push_cast
  rw [hof, Int.emod_emod_of_dvd _ hdvd]

open NV.PTX.Sem in
/-- `toInt false w x`: the last `w` bits of `x`. -/
theorem toInt_unsigned (w : Nat) (x : UInt64) (hw : w ≤ 64) : toInt false w x = (x.toNat % 2 ^ w : Nat) := by
  unfold toInt
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [mask_toNat w x hw]

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- A scalar type's `lanewise`: `f` of its one lane, masked. -/
theorem lanewise_scalar (t : NV.PTX.Ty) (f : Int → Int → UInt64) (a b : UInt64) (w : Nat) (ht : lanes t = (w, 1)) :
    lanewise t f a b = mask w (f (toInt (signed t) w a) (toInt (signed t) w b)) := by
  unfold lanewise
  rw [ht]
  simp only [List.range_one, List.foldl_cons, List.foldl_nil, Nat.zero_mul]
  have h0 : Nat.toUInt64 0 = 0 := rfl
  rw [h0, UInt64.shiftRight_zero, UInt64.shiftRight_zero, UInt64.shiftLeft_zero, UInt64.zero_or]

/-! ## Signed types: nvgpu-lean reads their values sign-extended, the same words modulo `2 ^ w` -/

open NV.PTX.Sem in
/-- The low `w` bits of `x`, read signed, for `w` of 8, 16 or 32: `sext`'s shifts through `Int64`. -/
theorem toInt_signed_narrow (w : Nat) (hw : w = 8 ∨ w = 16 ∨ w = 32) (x : UInt64) :
    toInt true w x =
      if 2 ^ (w - 1) ≤ x.toNat % 2 ^ w then (x.toNat % 2 ^ w : Int) - 2 ^ w else (x.toNat % 2 ^ w : Int) := by
  have hx : x.toNat < 2 ^ 64 := x.toNat_lt
  rcases hw with rfl | rfl | rfl
  · unfold toInt sext
    simp only [↓reduceIte]
    rw [ite_not (by decide)]
    rw [← Int64.toInt_toBitVec, UInt64.toBitVec_toInt64, Int64.toBitVec_toUInt64, Int64.toBitVec_shiftRight,
      UInt64.toBitVec_toInt64, UInt64.toBitVec_toInt64, UInt64.toBitVec_shiftLeft]
    have h1 : (Nat.toUInt64 (64 - 8)).toBitVec % 64 = 56#64 := by decide
    have h2 : (Nat.toUInt64 (64 - 8)).toBitVec.smod 64 = 56#64 := by decide
    have h3 : (56#64 : BitVec 64).toNat = 56 := rfl
    rw [h1, h2, BitVec.sshiftRight_eq', BitVec.shiftLeft_eq', BitVec.toInt_sshiftRight, BitVec.toInt_shiftLeft,
      Int.shiftRight_eq_div_pow, UInt64.toNat_toBitVec, h3, Nat.shiftLeft_eq, Int.bmod_def]
    push_cast
    simp only [Nat.reducePow] at hx ⊢
    split_ifs <;> omega
  · unfold toInt sext
    simp only [↓reduceIte]
    rw [ite_not (by decide)]
    rw [← Int64.toInt_toBitVec, UInt64.toBitVec_toInt64, Int64.toBitVec_toUInt64, Int64.toBitVec_shiftRight,
      UInt64.toBitVec_toInt64, UInt64.toBitVec_toInt64, UInt64.toBitVec_shiftLeft]
    have h1 : (Nat.toUInt64 (64 - 16)).toBitVec % 64 = 48#64 := by decide
    have h2 : (Nat.toUInt64 (64 - 16)).toBitVec.smod 64 = 48#64 := by decide
    have h3 : (48#64 : BitVec 64).toNat = 48 := rfl
    rw [h1, h2, BitVec.sshiftRight_eq', BitVec.shiftLeft_eq', BitVec.toInt_sshiftRight, BitVec.toInt_shiftLeft,
      Int.shiftRight_eq_div_pow, UInt64.toNat_toBitVec, h3, Nat.shiftLeft_eq, Int.bmod_def]
    push_cast
    simp only [Nat.reducePow] at hx ⊢
    split_ifs <;> omega
  · unfold toInt sext
    simp only [↓reduceIte]
    rw [ite_not (by decide)]
    rw [← Int64.toInt_toBitVec, UInt64.toBitVec_toInt64, Int64.toBitVec_toUInt64, Int64.toBitVec_shiftRight,
      UInt64.toBitVec_toInt64, UInt64.toBitVec_toInt64, UInt64.toBitVec_shiftLeft]
    have h1 : (Nat.toUInt64 (64 - 32)).toBitVec % 64 = 32#64 := by decide
    have h2 : (Nat.toUInt64 (64 - 32)).toBitVec.smod 64 = 32#64 := by decide
    have h3 : (32#64 : BitVec 64).toNat = 32 := rfl
    rw [h1, h2, BitVec.sshiftRight_eq', BitVec.shiftLeft_eq', BitVec.toInt_sshiftRight, BitVec.toInt_shiftLeft,
      Int.shiftRight_eq_div_pow, UInt64.toNat_toBitVec, h3, Nat.shiftLeft_eq, Int.bmod_def]
    push_cast
    simp only [Nat.reducePow] at hx ⊢
    split_ifs <;> omega


open NV.PTX.Sem in
/-- The 64 bits of `x`, read signed. -/
theorem toInt_signed_64 (x : UInt64) :
    toInt true 64 x = if 2 ^ 63 ≤ x.toNat then (x.toNat : Int) - 2 ^ 64 else (x.toNat : Int) := by
  unfold toInt sext
  simp only [↓reduceIte, show (64 ≥ 64 || 64 == 0) = true from rfl]
  rw [← Int64.toInt_toBitVec, UInt64.toBitVec_toInt64, BitVec.toInt_eq_toNat_bmod, UInt64.toNat_toBitVec,
    Int.bmod_def]
  have hx : x.toNat < 2 ^ 64 := x.toNat_lt
  simp only [Nat.reducePow] at hx ⊢
  push_cast
  split_ifs <;> omega

/-- The widths of PTX's scalar integer types. -/
def IntWidth (w : Nat) : Prop := w = 8 ∨ w = 16 ∨ w = 32 ∨ w = 64

open NV.PTX.Sem in
/-- A word's low `w` bits read either way are the same modulo `2 ^ w`. -/
theorem toInt_emod (s : Bool) (w : Nat) (hw : IntWidth w) (x : UInt64) :
    toInt s w x % 2 ^ w = (x.toNat % 2 ^ w : Nat) := by
  have hx : x.toNat < 2 ^ 64 := x.toNat_lt
  cases s
  · rw [toInt_unsigned w x (by rcases hw with h | h | h | h <;> omega)]
    exact Int.emod_eq_of_lt (by positivity) (by exact_mod_cast Nat.mod_lt _ (by positivity))
  · rcases hw with rfl | rfl | rfl | rfl
    · rw [toInt_signed_narrow 8 (Or.inl rfl)]; simp only [Nat.reducePow] at hx ⊢; split_ifs <;> omega
    · rw [toInt_signed_narrow 16 (Or.inr (Or.inl rfl))]; simp only [Nat.reducePow] at hx ⊢; split_ifs <;> omega
    · rw [toInt_signed_narrow 32 (Or.inr (Or.inr rfl))]; simp only [Nat.reducePow] at hx ⊢; split_ifs <;> omega
    · rw [toInt_signed_64]; simp only [Nat.reducePow] at hx ⊢; split_ifs <;> omega

theorem IntWidth.le_64 {w : Nat} (hw : IntWidth w) : w ≤ 64 := by rcases hw with h | h | h | h <;> omega

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- nvgpu-lean's unsaturated `add` of any scalar integer type: the sum of the last `w` bits of each, modulo `2 ^ w`,
whether it reads them signed or not. -/
theorem nv_add_toNat (t : NV.PTX.Ty) (a b : UInt64) (w : Nat) (hw : IntWidth w) (ht : lanes t = (w, 1)) :
    (add t false a b).toNat = (a.toNat % 2 ^ w + b.toNat % 2 ^ w) % 2 ^ w := by
  unfold add
  rw [ht]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [lanewise_scalar t _ a b w ht, mask_toNat w _ hw.le_64]
  have h := ofInt_toNat w (toInt (signed t) w a + toInt (signed t) w b) hw.le_64
  have hsum : (toInt (signed t) w a + toInt (signed t) w b) % 2 ^ w =
      (((a.toNat % 2 ^ w + b.toNat % 2 ^ w) % 2 ^ w : Nat) : Int) := by
    rw [Int.add_emod, toInt_emod _ w hw a, toInt_emod _ w hw b]; push_cast; rfl
  have hlt : (ofInt w (toInt (signed t) w a + toInt (signed t) w b)).toNat < 2 ^ w := by
    have hi : ((ofInt w (toInt (signed t) w a + toInt (signed t) w b)).toNat : Int) < 2 ^ w := by
      rw [h]; exact Int.emod_lt_of_pos _ (by positivity)
    exact_mod_cast hi
  rw [Nat.mod_eq_of_lt hlt]
  exact_mod_cast h.trans hsum

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- nvgpu-lean's unsaturated `sub` of any scalar integer type, modulo `2 ^ w`. -/
theorem nv_sub_toNat (t : NV.PTX.Ty) (a b : UInt64) (w : Nat) (hw : IntWidth w) (ht : lanes t = (w, 1)) :
    ((sub t false a b).toNat : Int) = (((a.toNat % 2 ^ w : Nat) : Int) - (b.toNat % 2 ^ w : Nat)) % 2 ^ w := by
  unfold sub
  rw [ht]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [lanewise_scalar t _ a b w ht, mask_toNat w _ hw.le_64]
  have h := ofInt_toNat w (toInt (signed t) w a - toInt (signed t) w b) hw.le_64
  have hdiff : (toInt (signed t) w a - toInt (signed t) w b) % 2 ^ w =
      (((a.toNat % 2 ^ w : Nat) : Int) - (b.toNat % 2 ^ w : Nat)) % 2 ^ w := by
    rw [Int.sub_emod, toInt_emod _ w hw a, toInt_emod _ w hw b]
  have hlt : (ofInt w (toInt (signed t) w a - toInt (signed t) w b)).toNat < 2 ^ w := by
    have hi : ((ofInt w (toInt (signed t) w a - toInt (signed t) w b)).toNat : Int) < 2 ^ w := by
      rw [h]; exact Int.emod_lt_of_pos _ (by positivity)
    exact_mod_cast hi
  rw [Nat.mod_eq_of_lt hlt]
  exact h.trans hdiff

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- nvgpu-lean's `mul.lo` of any integer type of `w` bits: the last `w` bits of the product, however it reads them. -/
theorem nv_mul_lo_toNat (t : NV.PTX.Ty) (a b : UInt64) (w : Nat) (hw : IntWidth w) (hb : t.bits = w) :
    (mul t .lo a b).toNat = a.toNat % 2 ^ w * (b.toNat % 2 ^ w) % 2 ^ w := by
  unfold mul prod
  rw [hb]
  have h := ofInt_toNat w (toInt t.isSigned w a * toInt t.isSigned w b) hw.le_64
  have hprod : (toInt t.isSigned w a * toInt t.isSigned w b) % 2 ^ w =
      ((a.toNat % 2 ^ w * (b.toNat % 2 ^ w) % 2 ^ w : Nat) : Int) := by
    rw [Int.mul_emod, toInt_emod _ w hw a, toInt_emod _ w hw b]; push_cast; rfl
  exact_mod_cast h.trans hprod

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- nvgpu-lean's unsaturated `mad.lo` of any integer type of `w` bits, modulo `2 ^ w`. -/
theorem nv_mad_lo_toNat (t : NV.PTX.Ty) (a b c : UInt64) (w : Nat) (hw : IntWidth w) (hb : t.bits = w) :
    (mad t .lo false a b c).toNat = (a.toNat % 2 ^ w * (b.toNat % 2 ^ w) + c.toNat % 2 ^ w) % 2 ^ w := by
  unfold mad prod
  dsimp only
  rw [hb]
  have h := ofInt_toNat w (toInt t.isSigned w a * toInt t.isSigned w b + toInt t.isSigned w c) hw.le_64
  have hsum : (toInt t.isSigned w a * toInt t.isSigned w b + toInt t.isSigned w c) % 2 ^ w =
      (((a.toNat % 2 ^ w * (b.toNat % 2 ^ w) + c.toNat % 2 ^ w) % 2 ^ w : Nat) : Int) := by
    rw [Int.add_emod, Int.mul_emod, toInt_emod _ w hw a, toInt_emod _ w hw b, toInt_emod _ w hw c]
    push_cast
    rw [Int.add_emod (_ % _), Int.emod_emod_of_dvd _ (dvd_refl _)]
    simp [Int.add_emod]
  exact_mod_cast h.trans hsum

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- nvgpu-lean's `neg` of any scalar integer type: the negation of the last `w` bits, modulo `2 ^ w`. -/
theorem nv_neg_toNat (t : NV.PTX.Ty) (a : UInt64) (w : Nat) (hw : IntWidth w) (ht : lanes t = (w, 1)) :
    ((neg t a).toNat : Int) = (-((a.toNat % 2 ^ w : Nat) : Int)) % 2 ^ w := by
  unfold neg
  rw [ht]
  dsimp only
  rw [lanewise_scalar t _ a 0 w ht, mask_toNat w _ hw.le_64]
  have h := ofInt_toNat w (-toInt (signed t) w a) hw.le_64
  have hn : (-toInt (signed t) w a) % 2 ^ w = (-((a.toNat % 2 ^ w : Nat) : Int)) % 2 ^ w := by
    rw [← zero_sub, Int.sub_emod, toInt_emod _ w hw a, Int.zero_emod, zero_sub]
  have hlt : (ofInt w (-toInt (signed t) w a)).toNat < 2 ^ w := by
    have hi : ((ofInt w (-toInt (signed t) w a)).toNat : Int) < 2 ^ w := by
      rw [h]; exact Int.emod_lt_of_pos _ (by positivity)
    exact_mod_cast hi
  rw [Nat.mod_eq_of_lt hlt]
  exact h.trans hn

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- nvgpu-lean's `shl` of `w` bits by an amount below `2 ^ 32`: zero from the width on, else the shifted bits. -/
theorem nv_shl_toNat (a b : UInt64) (w : Nat) (hw : IntWidth w) :
    (shl w a b).toNat = if w ≤ b.toNat then 0 else a.toNat * 2 ^ b.toNat % 2 ^ w := by
  unfold shl
  split_ifs with h
  · rfl
  · have hb64 : b.toNat < 64 := by have := hw.le_64; omega
    rw [mask_toNat w _ hw.le_64, UInt64.toNat_shiftLeft, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hb64,
      Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 hw.le_64)]

/-! ## The refinement -/

open NV.PTX.Sem.Int in
/-- `int_add` is nvgpu-lean's `add` (unsaturated) on every scalar integer type of PTX, signed or not: for every pair
of words, the word Rime computes is the one nvgpu-lean's semantics gives. -/
theorem int_add_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (ht : lanes t = (width.val, 1)) :
    codegen.semantics.int_add width a b ⦃ r =>
      UInt64.ofNat r.val = add t false (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (int_add_spec width a b hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [nv_add_toNat t _ _ width.val hw ht, UInt64.toNat_ofNat', UInt64.toNat_ofNat', UInt64.toNat_ofNat',
    Nat.mod_eq_of_lt (by scalar_tac : a.val < 2 ^ 64), Nat.mod_eq_of_lt (by scalar_tac : b.val < 2 ^ 64),
    Nat.mod_eq_of_lt (by scalar_tac : r.val < 2 ^ 64), hr]

/-- A word's bits as nvgpu-lean's `UInt64` holds them. -/
private theorem toNat_ofNat_val (a : Std.U64) : (UInt64.ofNat a.val).toNat = a.val := by
  rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by scalar_tac : a.val < 2 ^ 64)]

open NV.PTX.Sem.Int in
/-- `int_sub` is nvgpu-lean's `sub` (unsaturated) on every scalar integer type of PTX, signed or not. -/
theorem int_sub_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (ht : lanes t = (width.val, 1)) :
    codegen.semantics.int_sub width a b ⦃ r =>
      UInt64.ofNat r.val = sub t false (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (int_sub_spec width a b hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  have h := nv_sub_toNat t (UInt64.ofNat a.val) (UInt64.ofNat b.val) width.val hw ht
  rw [toNat_ofNat_val, toNat_ofNat_val] at h
  rw [toNat_ofNat_val]
  exact_mod_cast hr.trans h.symm

open NV.PTX.Sem in
/-- `low` is nvgpu-lean's `mask`: the bits a move or a conversion between integers keeps. -/
theorem low_refines (width : Std.U32) (a : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.low width a ⦃ r => UInt64.ofNat r.val = mask width.val (UInt64.ofNat a.val) ⦄ := by
  apply WP.spec_mono (low_spec width a hw)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val, mask_toNat _ _ hw, toNat_ofNat_val, hr]

open NV.PTX.Sem.Int in
/-- `mul_lo` is nvgpu-lean's `mul.lo` on every integer type of PTX, signed or not. -/
theorem mul_lo_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hb : t.bits = width.val) :
    codegen.semantics.mul_lo width a b ⦃ r =>
      UInt64.ofNat r.val = mul t .lo (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (mul_lo_spec width a b hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val, nv_mul_lo_toNat t _ _ width.val hw hb, toNat_ofNat_val, toNat_ofNat_val, hr]

open NV.PTX.Sem.Int in
/-- `mad_lo` is nvgpu-lean's unsaturated `mad.lo` on every integer type of PTX, signed or not. -/
theorem mad_lo_refines (t : NV.PTX.Ty) (width : Std.U32) (a b c : Std.U64) (hw : IntWidth width.val)
    (hb : t.bits = width.val) :
    codegen.semantics.mad_lo width a b c ⦃ r =>
      UInt64.ofNat r.val = mad t .lo false (UInt64.ofNat a.val) (UInt64.ofNat b.val) (UInt64.ofNat c.val) ⦄ := by
  apply WP.spec_mono (mad_lo_spec width a b c hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val, nv_mad_lo_toNat t _ _ _ width.val hw hb, toNat_ofNat_val, toNat_ofNat_val,
    toNat_ofNat_val, hr]

open NV.PTX.Sem.Int in
/-- `int_neg` is nvgpu-lean's `neg` on every scalar integer type of PTX, signed or not. -/
theorem int_neg_refines (t : NV.PTX.Ty) (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val)
    (ht : lanes t = (width.val, 1)) :
    codegen.semantics.int_neg width a ⦃ r => UInt64.ofNat r.val = neg t (UInt64.ofNat a.val) ⦄ := by
  apply WP.spec_mono (int_neg_spec width a hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  have h := nv_neg_toNat t (UInt64.ofNat a.val) width.val hw ht
  rw [toNat_ofNat_val] at h
  rw [toNat_ofNat_val]
  exact_mod_cast hr.trans h.symm

open NV.PTX.Sem.Int in
/-- `shl` is nvgpu-lean's `shl` on every integer width of PTX, for every amount a 32-bit register holds. -/
theorem shl_refines (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val) (hb : b.val < 2 ^ 32) :
    codegen.semantics.shl width a b ⦃ r =>
      UInt64.ofNat r.val = shl width.val (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (shl_spec width a b hw.le_64 hb)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val, nv_shl_toNat _ _ width.val hw, toNat_ofNat_val, toNat_ofNat_val, hr]

end Rime.Ptx.Semantics
