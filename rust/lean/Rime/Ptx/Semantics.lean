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
- `int_compare_refines`: `int_compare` is `cmp` of the same kind on every integer type of those widths, Rime reading
  each operand as nvgpu-lean does (`number_spec`);
- `int_min_max_refines`, `int_abs_refines`: `int_min_max` and `int_abs` are `min`, `max` and `abs` unclamped;
- `int_div_refines`, `int_rem_refines`: `int_div` and `int_rem` are `div` and `rem` for every divisor that reads
  other than zero, where nvgpu-lean states no value;
- `shr_refines`: `shr` is `shr`, arithmetic on signed types and logical on the rest, for every amount a 32-bit
  register holds;
- `not_refines`, `select_refines`, `extended_refines`, `funnel_refines`: `not`, `select`, `extended` and `funnel` are
  `not`, `selp`, `sext` and `shf.r.clamp`;
- `popc_refines`: `popc` is `popc` of the register's bits of the width;
- `low_refines`: `low`, the bits moves and conversions between integers keep, is `NV.PTX.Sem.mask`.

Each is a statement about every 64-bit word of each operand: Rime's value, as the word it is, is nvgpu-lean's. The
leading-zero count and the floats follow.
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

/-- A word's bits as nvgpu-lean's `UInt64` holds them. -/
private theorem toNat_ofNat_val (a : Std.U64) : (UInt64.ofNat a.val).toNat = a.val := by
  rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by scalar_tac : a.val < 2 ^ 64)]

/-- A word as an `i128`, its value unchanged. -/
private theorem hcast_val (a : Std.U64) : (UScalar.hcast .I128 a).val = (a.val : Int) := by
  rw [UScalar.hcast_val_eq, Int.bmod_def]
  simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
  have h64 : (a.val : Int) < 2 ^ 64 := by exact_mod_cast (show a.val < 2 ^ 64 by scalar_tac)
  have hbig : (2 : Int) ^ 64 < (2 ^ 128 + 1) / 2 := by norm_num
  have hmod : (a.val : Int) % 2 ^ 128 = a.val := Int.emod_eq_of_lt (by positivity) (by omega)
  rw [hmod]
  split_ifs with h
  · rfl
  · exfalso; apply h; omega

/-- Two `i128`s are one where their values are. -/
private theorem i128_eq_iff (x y : Std.I128) : x = y ↔ x.val = y.val := by
  constructor
  · rintro rfl; rfl
  · intro h
    cases x
    cases y
    rw [mk_val, mk_val] at h
    congr 1
    exact BitVec.toInt_inj.mp h

private theorem i128_zero_val : (0#i128 : Std.I128).val = 0 := rfl

private theorem ite_not {c : Prop} [Decidable c] {α : Type} {a b : α} (h : ¬ c) : (if c then a else b) = b := by
  simp [h]

/-- `1 << width`, an `i128`, is `2 ^ width` for every unsigned amount up to 64. -/
theorem shl_one_spec {ty : UScalarTy} (width : UScalar ty) (hw : width.val ≤ 64) :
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
  have ha := hcast_val a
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

/-- `1 << 32 : u64`: `2 ^ 32`, the modulus Rime reads a 32-bit amount by. -/
private theorem two32_spec : (1#u64 <<< 32#i32) ⦃ i => i.val = 2 ^ 32 ⦄ := by
  apply WP.spec_mono (U64.ShiftLeft_IScalar_spec 1#u64 32#i32 (by decide) (by decide))
  intro i ⟨hi, _⟩
  rw [hi, show (1#u64 : Std.U64).val = 1 from rfl, show (32#i32 : Std.I32).toNat = 32 from rfl, Nat.one_shiftLeft]
  exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)

/-- A 32-bit amount as Rime reads it, `b % 2 ^ 32`: `b` itself for every amount a 32-bit register holds. -/
private theorem amount_spec (b i : Std.U64) (hi : i.val = 2 ^ 32) (hb : b.val < 2 ^ 32) :
    (b % i) ⦃ by1 => by1.val = b.val ⦄ := by
  apply WP.spec_mono (U64.rem_spec b (by rw [hi]; positivity))
  intro by1 h
  rw [h, hi, Nat.mod_eq_of_lt hb]

/-- `shl(width, a, by)`, `by` a 32-bit amount: none of `a`'s bits where `by` is the width or more, else the last `width`
bits of `a` shifted by `by`. -/
theorem shl_spec (width : Std.U32) (a b : Std.U64) (hw : width.val ≤ 64) (hb : b.val < 2 ^ 32) :
    codegen.semantics.shl width a b ⦃ r =>
      r.val = if width.val ≤ b.val then 0 else a.val * 2 ^ b.val % 2 ^ width.val ⦄ := by
  have ha : a.val < 2 ^ 64 := by scalar_tac
  unfold codegen.semantics.shl
  simp only [lift, bind_ok]
  apply WP.spec_bind two32_spec
  intro i hi'
  apply WP.spec_bind (amount_spec b i hi' hb)
  intro by1 hby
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

/-! ## Readings: Rime's numbers are nvgpu-lean's values -/

open NV.PTX.Sem in
/-- The low `w` bits of `x` read signed, for every width of PTX's integer types. -/
theorem toInt_signed (w : Nat) (hw : IntWidth w) (x : UInt64) :
    toInt true w x =
      if 2 ^ (w - 1) ≤ x.toNat % 2 ^ w then (x.toNat % 2 ^ w : Int) - 2 ^ w else (x.toNat % 2 ^ w : Int) := by
  have hx : x.toNat < 2 ^ 64 := x.toNat_lt
  rcases hw with rfl | rfl | rfl | rfl
  · exact toInt_signed_narrow 8 (Or.inl rfl) x
  · exact toInt_signed_narrow 16 (Or.inr (Or.inl rfl)) x
  · exact toInt_signed_narrow 32 (Or.inr (Or.inr rfl)) x
  · have hxI : (x.toNat : Int) % 2 ^ 64 = x.toNat := Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hx)
    rw [toInt_signed_64, Nat.mod_eq_of_lt hx, hxI, show 64 - 1 = 63 from rfl]

open NV.PTX.Sem in
/-- A word's low `w` bits, read either way, lie strictly between `-2 ^ 64` and `2 ^ 64`. -/
theorem toInt_bounds (s : Bool) (w : Nat) (hw : IntWidth w) (x : UInt64) :
    -(2 : Int) ^ 64 < toInt s w x ∧ toInt s w x < 2 ^ 64 := by
  have hx : x.toNat < 2 ^ 64 := x.toNat_lt
  cases s
  · rw [toInt_unsigned w x hw.le_64]
    rcases hw with rfl | rfl | rfl | rfl <;> simp only [Nat.reducePow] at hx ⊢ <;> constructor <;> omega
  · rw [toInt_signed w hw x]
    rcases hw with rfl | rfl | rfl | rfl <;> simp only [Nat.reducePow, Nat.reduceSub] at hx ⊢ <;>
      split_ifs <;> constructor <;> omega

open NV.PTX.Sem in
/-- `ofInt w i`'s low `w` bits: `i` modulo `2 ^ w`. -/
theorem ofInt_mod_toNat (w : Nat) (i : Int) (hw : w ≤ 64) : (((ofInt w i).toNat % 2 ^ w : Nat) : Int) = i % 2 ^ w := by
  have h := ofInt_toNat w i hw
  have hlt : (ofInt w i).toNat < 2 ^ w := by
    have hi : ((ofInt w i).toNat : Int) < 2 ^ w := by rw [h]; exact Int.emod_lt_of_pos _ (by positivity)
    exact_mod_cast hi
  rw [Nat.mod_eq_of_lt hlt]
  exact h

/-- `number(signed, width, a)`: the last `width` bits of `a`, read signed where `signed`, as nvgpu-lean reads them. -/
theorem number_spec (s : Bool) (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.number s width a ⦃ v => v.val = NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val) ⦄ := by
  have hw64 := hw.le_64
  cases s
  · apply WP.spec_mono (number_unsigned_spec width a hw64)
    intro v hv
    rw [hv, toInt_unsigned _ _ hw64, toNat_ofNat_val]
  · have hw1 : 1 ≤ width.val := by rcases hw with h | h | h | h <;> omega
    unfold codegen.semantics.number
    simp only [lift, bind_ok, ↓reduceIte]
    apply WP.spec_bind (shl_one_spec width hw64)
    intro i1 hi1
    have hnz : i1.val ≠ 0 := by rw [hi1]; exact (pow_pos_int width.val).ne'
    apply WP.spec_bind (IScalar.rem_spec (UScalar.hcast .I128 a) hnz)
    intro val hval
    have hv : val.val = (a.val : Int) % 2 ^ width.val := by
      rw [hval, hcast_val, hi1, Int.tmod_eq_emod_of_nonneg (by positivity)]
    have h1 : (1#u32 : Std.U32).val = 1 := rfl
    apply WP.spec_bind (UScalar.sub_spec (x := width) (y := 1#u32) (by rw [h1]; exact hw1))
    intro i2 ⟨hi2, _⟩
    rw [h1] at hi2
    apply WP.spec_bind (shl_one_spec i2 (by omega))
    intro i3 hi3
    rw [hi2] at hi3
    have hltI : (a.val : Int) % 2 ^ width.val < 2 ^ width.val := Int.emod_lt_of_pos _ (by positivity)
    have hnnI : 0 ≤ (a.val : Int) % 2 ^ width.val := Int.emod_nonneg _ (by positivity)
    have hb := pow_lt_i128 width.val hw64
    rw [toInt_signed _ hw, toNat_ofNat_val]
    by_cases hge : 2 ^ (width.val - 1) ≤ a.val % 2 ^ width.val
    · have hge' : i3 ≤ val := (IScalar.le_equiv _ _).mpr (by rw [hi3, hv]; exact_mod_cast hge)
      rw [ite_is (show val >= i3 from hge'), ite_is hge]
      apply WP.spec_mono (IScalar.sub_spec (x := val) (y := i1)
        (by rw [hv, hi1]; simp only [IScalar.min, IScalarTy.numBits]; omega)
        (by rw [hv, hi1]; simp only [IScalar.max, IScalarTy.numBits]; omega))
      intro r hr
      rw [hr, hv, hi1]
    · have hlt' : ¬ i3 ≤ val := fun h => hge (by
        have := (IScalar.le_equiv _ _).mp h
        rw [hi3, hv] at this
        exact_mod_cast this)
      rw [ite_not (show ¬ val >= i3 from hlt'), ite_not hge, WP.spec_ok, hv]

/-- A reading's value is no `i128`'s least: the products of two readings divide without overflow. -/
private theorem reading_not_min (s : Bool) (width : Std.U32) (hw : IntWidth width.val) (a : Std.U64) (x : Std.I128)
    (hx : x.val = NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val)) : x.val ≠ IScalar.min .I128 := by
  have hb := (toInt_bounds s width.val hw (UInt64.ofNat a.val)).1
  rw [← hx] at hb
  simp only [IScalar.min, IScalarTy.numBits]
  omega

/-- `int_min_max(signed, larger, width, a, b)`: the larger of the two readings where `larger`, else the smaller,
modulo `2 ^ width`. -/
theorem int_min_max_spec (s larger : Bool) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.int_min_max s larger width a b ⦃ r =>
      (r.val : Int) =
        (if larger then Max.max (NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val))
            (NV.PTX.Sem.toInt s width.val (UInt64.ofNat b.val))
          else Min.min (NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val))
            (NV.PTX.Sem.toInt s width.val (UInt64.ofNat b.val))) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_min_max
  apply WP.spec_bind (number_spec s width a hw)
  intro x hx
  apply WP.spec_bind (number_spec s width b hw)
  intro y hy
  rw [← hx, ← hy]
  have key : ∀ v : Std.I128, v.val = (if larger then Max.max x.val y.val else Min.min x.val y.val) →
      codegen.semantics.wrapped width v ⦃ r =>
        (r.val : Int) = (if larger then Max.max x.val y.val else Min.min x.val y.val) % 2 ^ width.val ⦄ := by
    intro v hv
    apply WP.spec_mono (wrapped_spec width v hw.le_64)
    intro r hr
    rw [hr, hv]
  split
  · rename_i hc
    simp only [bind_ok]
    apply key
    cases larger <;> simp [IScalar.lt_equiv] at hc <;> simp only [Bool.false_eq_true, ↓reduceIte, min_def,
      max_def] <;> split_ifs <;> omega
  · rename_i hc
    simp only [bind_ok]
    apply key
    cases larger <;> simp [IScalar.lt_equiv] at hc <;> simp only [Bool.false_eq_true, ↓reduceIte, min_def,
      max_def] <;> split_ifs <;> omega

/-- `int_div(signed, width, a, b)`: the readings' quotient truncated toward zero, modulo `2 ^ width`, for every
divisor that reads other than zero. -/
theorem int_div_spec (s : Bool) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hy : NV.PTX.Sem.toInt s width.val (UInt64.ofNat b.val) ≠ 0) :
    codegen.semantics.int_div s width a b ⦃ r =>
      (r.val : Int) = (NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val)).tdiv
        (NV.PTX.Sem.toInt s width.val (UInt64.ofNat b.val)) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_div
  apply WP.spec_bind (number_spec s width b hw)
  intro d hd
  have hne : ¬ d = 0#i128 := fun h => hy (by rw [← hd, h]; rfl)
  rw [ite_not hne]
  apply WP.spec_bind (number_spec s width a hw)
  intro x hx
  obtain ⟨z, hz, hzv⟩ := IScalar.div_spec (x := x) (y := d) (by rw [hd]; exact hy)
    (fun h => reading_not_min s width hw a x hx h.1)
  rw [hz]
  simp only [bind_ok]
  apply WP.spec_mono (wrapped_spec width z hw.le_64)
  intro r hr
  rw [hr, hzv, hx, hd]

/-- `int_rem(signed, width, a, b)`: the remainder of the readings' quotient truncated toward zero, modulo `2 ^ width`,
for every divisor that reads other than zero. -/
theorem int_rem_spec (s : Bool) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hy : NV.PTX.Sem.toInt s width.val (UInt64.ofNat b.val) ≠ 0) :
    codegen.semantics.int_rem s width a b ⦃ r =>
      (r.val : Int) = (NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val)).tmod
        (NV.PTX.Sem.toInt s width.val (UInt64.ofNat b.val)) % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_rem
  apply WP.spec_bind (number_spec s width a hw)
  intro x hx
  apply WP.spec_bind (number_spec s width b hw)
  intro d hd
  have hne : ¬ d = 0#i128 := fun h => hy (by rw [← hd, h]; rfl)
  rw [ite_not hne]
  apply WP.spec_bind (IScalar.rem_spec x (by rw [hd]; exact hy))
  intro z hz
  apply WP.spec_mono (wrapped_spec width z hw.le_64)
  intro r hr
  rw [hr, hz, hx, hd]

/-- `int_abs(width, a)`: the magnitude of the signed reading, modulo `2 ^ width`. -/
theorem int_abs_spec (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.int_abs width a ⦃ r =>
      (r.val : Int) = |NV.PTX.Sem.toInt true width.val (UInt64.ofNat a.val)| % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.int_abs
  apply WP.spec_bind (number_spec true width a hw)
  intro x hx
  rw [← hx]
  by_cases hneg : x.val < 0
  · rw [ite_is (show x < 0#i128 from (IScalar.lt_equiv _ _).mpr (by rw [i128_zero_val]; exact hneg))]
    apply WP.spec_bind (IScalar.neg_step x (reading_not_min true width hw a x hx))
    intro y hy
    apply WP.spec_mono (wrapped_spec width y hw.le_64)
    intro r hr
    rw [hr, hy, abs_of_neg hneg]
  · rw [ite_not (show ¬ x < 0#i128 from fun h => hneg (by
      have := (IScalar.lt_equiv _ _).mp h
      rwa [i128_zero_val] at this))]
    simp only [bind_ok]
    apply WP.spec_mono (wrapped_spec width x hw.le_64)
    intro r hr
    rw [hr, abs_of_nonneg (by omega)]

/-- The tail of `shr` once its amount `by2` is settled: the reading over `2 ^ by2`, rounded toward minus infinity
(`i128::div_euclid` by a positive divisor), modulo `2 ^ width`. -/
private theorem shr_tail_spec (s : Bool) (width : Std.U32) (a by2 : Std.U64) (hw : IntWidth width.val)
    (hby2 : by2.val ≤ 64) :
    (do
      let i2 ← codegen.semantics.number s width a
      let i3 ← 1#i128 <<< by2
      let i4 ← core.num.I128.div_euclid i2 i3
      codegen.semantics.wrapped width i4) ⦃ r =>
      (r.val : Int) = NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val) / 2 ^ by2.val % 2 ^ width.val ⦄ := by
  apply WP.spec_bind (number_spec s width a hw)
  intro x hx
  apply WP.spec_bind (shl_one_spec by2 hby2)
  intro p hp
  have hpos : (0 : Int) < p.val := by rw [hp]; positivity
  have hpmax : p.val ≤ 2 ^ 64 := by rw [hp]; exact pow_le_pow_right₀ (by norm_num) hby2
  have hxb := toInt_bounds s width.val hw (UInt64.ofNat a.val)
  rw [← hx] at hxb
  unfold core.num.I128.div_euclid
  rw [ite_not (show ¬(p.val = 0 ∨ (x.val = IScalar.min .I128 ∧ p.val = -1)) by omega)]
  simp only [bind_ok]
  apply WP.spec_mono (wrapped_spec width _ hw.le_64)
  intro r hr
  have hq1 := Int.ediv_mul_le x.val hpos.ne'
  have hq2 := Int.lt_ediv_add_one_mul_self x.val hpos
  have hlo : -(2 : Int) ^ 64 ≤ x.val / p.val := by nlinarith
  have hhi : x.val / p.val < 2 ^ 64 := by nlinarith
  have hq : (BitVec.ofInt IScalarTy.I128.numBits (x.val / p.val)).toInt = x.val / p.val := by
    rw [BitVec.toInt_ofInt]
    apply Int.bmod_eq_of_le_mul_two
    · simp only [IScalarTy.numBits]; push_cast; omega
    · simp only [IScalarTy.numBits]; push_cast; omega
  rw [hr, mk_val, hq, hx, hp]

/-- `shr(signed, width, a, by)`, `by` a 32-bit amount: the reading over `2` to the smaller of `by` and the width,
rounded toward minus infinity, modulo `2 ^ width`. -/
theorem shr_spec (s : Bool) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val) (hb : b.val < 2 ^ 32) :
    codegen.semantics.shr s width a b ⦃ r =>
      (r.val : Int) =
        NV.PTX.Sem.toInt s width.val (UInt64.ofNat a.val) / 2 ^ min b.val width.val % 2 ^ width.val ⦄ := by
  have hw64 := hw.le_64
  unfold codegen.semantics.shr
  simp only [lift, bind_ok]
  apply WP.spec_bind two32_spec
  intro i hi'
  apply WP.spec_bind (amount_spec b i hi' hb)
  intro by1 hby
  have hwc : (UScalar.cast .U64 width).val = width.val := by
    rw [UScalar.cast_val_eq]; apply Nat.mod_eq_of_lt; simp only [UScalarTy.numBits]; omega
  split
  · rename_i hgt
    have hlt : width.val < b.val := by
      have := (UScalar.lt_equiv _ _).mp hgt
      rwa [hwc, hby] at this
    simp only [bind_ok]
    apply WP.spec_mono (shr_tail_spec s width a (UScalar.cast .U64 width) hw (by rw [hwc]; exact hw64))
    intro r hr
    rw [hr, hwc, min_eq_right hlt.le]
  · rename_i hle
    have hle' : b.val ≤ width.val := by
      by_contra h
      exact hle ((UScalar.lt_equiv _ _).mpr (by rw [hwc, hby]; omega))
    simp only [bind_ok]
    apply WP.spec_mono (shr_tail_spec s width a by1 hw (by rw [hby]; omega))
    intro r hr
    rw [hr, hby, min_eq_left hle']

/-- `joined(width, high, low)`, for widths up to 32: the last `width` bits of `high` above those of `low`. -/
theorem joined_spec (width : Std.U32) (high low : Std.U64) (hw : width.val ≤ 32) :
    codegen.semantics.joined width high low ⦃ r =>
      r.val = high.val % 2 ^ width.val * 2 ^ width.val + low.val % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.joined
  apply WP.spec_bind (U64.ShiftLeft_spec 1#u64 width (by omega))
  intro i ⟨hi, _⟩
  have h1u : (1#u64 : Std.U64).val = 1 := rfl
  have hp : (2 : Nat) ^ width.val ≤ 2 ^ 32 := Nat.pow_le_pow_right (by norm_num) hw
  have hi' : i.val = 2 ^ width.val := by
    rw [hi, h1u, Nat.one_shiftLeft]
    exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega)
  have hnz : i.val ≠ 0 := by rw [hi']; positivity
  apply WP.spec_bind (U64.rem_spec high hnz)
  intro i1 hi1
  have hm1 : i1.val < 2 ^ width.val := by rw [hi1, hi']; exact Nat.mod_lt _ (by positivity)
  have hhigh : i1.val * 2 ^ width.val ≤ (2 ^ 32 - 1) * 2 ^ 32 := Nat.mul_le_mul (by omega) hp
  have hprod : i1.val * i.val ≤ UScalar.max .U64 := by
    rw [hi']
    exact le_trans hhigh (by simp only [UScalar.max, UScalarTy.numBits]; norm_num)
  apply WP.spec_bind (UScalar.mul_spec (x := i1) (y := i) hprod)
  intro i2 hi2
  apply WP.spec_bind (U64.rem_spec low hnz)
  intro i3 hi3
  have hm3 : i3.val < 2 ^ width.val := by rw [hi3, hi']; exact Nat.mod_lt _ (by positivity)
  have hsum : i2.val + i3.val ≤ UScalar.max .U64 := by
    rw [hi2, hi']
    simp only [UScalar.max, UScalarTy.numBits]
    generalize i1.val * 2 ^ width.val = P at hhigh ⊢
    omega
  apply WP.spec_mono (UScalar.add_spec hsum)
  intro r hr
  rw [hr, hi2, hi1, hi3, hi']

/-- `funnel(low, high, by)`, `by` a 32-bit amount: the 64 bits of `high` above `low` (32 each) shifted right by the
smaller of `by` and 32, their last 32 bits (`shf.r.clamp`). -/
theorem funnel_spec (low high b : Std.U64) (hb : b.val < 2 ^ 32) :
    codegen.semantics.funnel low high b ⦃ r =>
      r.val = (high.val % 2 ^ 32 * 2 ^ 32 + low.val % 2 ^ 32) / 2 ^ min b.val 32 % 2 ^ 32 ⦄ := by
  unfold codegen.semantics.funnel
  apply WP.spec_bind (joined_spec 32#u32 high low (by decide))
  intro all hall
  have h32u : (32#u32 : Std.U32).val = 32 := rfl
  rw [h32u] at hall
  apply WP.spec_bind two32_spec
  intro i hi'
  apply WP.spec_bind (amount_spec b i hi' hb)
  intro by1 hby
  have h1u : (1#u64 : Std.U64).val = 1 := rfl
  have hnz : i.val ≠ 0 := by rw [hi']; positivity
  have h32v : (32#u64 : Std.U64).val = 32 := rfl
  have tail : ∀ by2 : Std.U64, by2.val = min b.val 32 →
      (do
        let i1 ← 1#u64 <<< by2
        let i2 ← all / i1
        i2 % i) ⦃ r => r.val = (high.val % 2 ^ 32 * 2 ^ 32 + low.val % 2 ^ 32) / 2 ^ min b.val 32 % 2 ^ 32 ⦄ := by
    intro by2 hby2
    have hle : by2.val ≤ 32 := by rw [hby2]; exact min_le_right _ _
    apply WP.spec_bind (U64.ShiftLeft_spec 1#u64 by2 (by omega))
    intro i1 ⟨hi1, _⟩
    have hi1' : i1.val = 2 ^ by2.val := by
      rw [hi1, h1u, Nat.one_shiftLeft]
      have : (2 : Nat) ^ by2.val ≤ 2 ^ 32 := Nat.pow_le_pow_right (by norm_num) hle
      exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega)
    have hnz1 : i1.val ≠ 0 := by rw [hi1']; positivity
    obtain ⟨i2, hd, hi2⟩ := UScalar.div_spec all hnz1
    rw [hd]
    simp only [bind_ok]
    apply WP.spec_mono (U64.rem_spec i2 hnz)
    intro r hr
    rw [hr, hi2, hall, hi1', hby2, hi']
  split
  · rename_i hgt
    have hlt : 32 < b.val := by
      have := (UScalar.lt_equiv _ _).mp hgt
      rwa [h32v, hby] at this
    simp only [bind_ok]
    exact tail _ (by rw [h32v, min_eq_right hlt.le])
  · rename_i hle
    have hle' : b.val ≤ 32 := by
      by_contra h
      exact hle ((UScalar.lt_equiv _ _).mpr (by rw [h32v, hby]; omega))
    simp only [bind_ok]
    exact tail _ (by rw [hby, min_eq_left hle'])

/-- `not(width, a)`: the complement of the last `width` bits of `a`. -/
theorem not_spec (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.not width a ⦃ r => r.val = 2 ^ width.val - 1 - a.val % 2 ^ width.val ⦄ := by
  unfold codegen.semantics.not
  apply WP.spec_bind (low_spec width core.num.U64.MAX hw.le_64)
  intro i hi
  apply WP.spec_bind (low_spec width a hw.le_64)
  intro i1 hi1
  have hmax : (core.num.U64.MAX : Std.U64).val = 2 ^ 64 - 1 := rfl
  have hall : (2 ^ 64 - 1) % 2 ^ width.val = 2 ^ width.val - 1 := by
    rcases hw with h | h | h | h <;> rw [h] <;> norm_num
  have hle : i1.val ≤ i.val := by
    rw [hi, hi1, hmax, hall]
    have := Nat.mod_lt a.val (show 0 < 2 ^ width.val by positivity)
    omega
  apply WP.spec_mono (UScalar.sub_spec hle)
  intro r ⟨hr, _⟩
  rw [hr, hi, hi1, hmax, hall]

/-- `extended(width, a)`: the signed reading of the last `width` bits of `a` as a 64-bit word. -/
theorem extended_spec (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.extended width a ⦃ r =>
      (r.val : Int) = NV.PTX.Sem.toInt true width.val (UInt64.ofNat a.val) % 2 ^ 64 ⦄ := by
  unfold codegen.semantics.extended
  apply WP.spec_bind (number_spec true width a hw)
  intro x hx
  apply WP.spec_mono (wrapped_spec 64#u32 x (by decide))
  intro r hr
  rw [hr, hx]
  rfl

/-- The set bits of `n`. -/
def setBits : ℕ → ℕ
  | 0 => 0
  | n + 1 => (n + 1) % 2 + setBits ((n + 1) / 2)
decreasing_by omega

theorem setBits_pos (n : ℕ) (hn : 0 < n) : setBits n = n % 2 + setBits (n / 2) := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [setBits]

theorem setBits_le (n : ℕ) : setBits n ≤ n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [setBits]
    · rw [setBits_pos n hn]
      have := ih (n / 2) (by omega)
      omega

/-- `popc`'s loop: the ones counted so far and the set bits left. -/
theorem popc_loop_spec (left ones : Std.U64) (h : ones.val + setBits left.val < 2 ^ 64) :
    codegen.semantics.popc_loop left ones ⦃ r => r.val = ones.val + setBits left.val ⦄ := by
  unfold codegen.semantics.popc_loop
  apply loop.spec_decr_nat (fun s : Std.U64 × Std.U64 => s.1.val)
    (fun s => s.2.val + setBits s.1.val = ones.val + setBits left.val)
  · rintro ⟨l, o⟩ hinv
    dsimp only at hinv ⊢
    unfold codegen.semantics.popc_loop.body
    have h2 : (2#u64 : Std.U64).val = 2 := rfl
    by_cases hpos : 0 < l.val
    · rw [ite_is (show l > 0#u64 from (UScalar.lt_equiv _ _).mpr (by simpa using hpos))]
      apply WP.spec_bind (U64.rem_spec l (by rw [h2]; omega))
      intro i hi
      have hbits := setBits_pos l.val hpos
      have hsum : o.val + i.val ≤ UScalar.max .U64 := by
        rw [hi, h2]
        simp only [UScalar.max, UScalarTy.numBits]
        omega
      apply WP.spec_bind (UScalar.add_spec hsum)
      intro o1 ho1
      apply WP.spec_bind (U64.div_spec l (by rw [h2]; omega))
      intro l1 hl1
      rw [WP.spec_ok]
      refine ⟨?_, ?_⟩
      · rw [ho1, hl1, hi, h2, ← hinv, hbits]
        omega
      · rw [hl1, h2]
        omega
    · have hz : l.val = 0 := by omega
      rw [ite_not (show ¬ l > 0#u64 from fun hg => hpos (by simpa using (UScalar.lt_equiv _ _).mp hg)),
        WP.spec_ok]
      rw [← hinv, hz, setBits, Nat.add_zero]
  · rfl

/-- `popc(width, a)`: the set bits of the last `width` bits of `a`. -/
theorem popc_spec (width : Std.U32) (a : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.popc width a ⦃ r => r.val = setBits (a.val % 2 ^ width.val) ⦄ := by
  unfold codegen.semantics.popc
  apply WP.spec_bind (low_spec width a hw)
  intro left hleft
  have hl : left.val < 2 ^ 64 := by scalar_tac
  apply WP.spec_mono (popc_loop_spec left 0#u64 (by
    have := setBits_le left.val
    show 0 + setBits left.val < 2 ^ 64
    omega))
  intro r hr
  rw [hr, hleft, show (0#u64 : Std.U64).val = 0 from rfl, Nat.zero_add]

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

/-- PTX's comparison of each kind Rime evaluates. -/
def cmpOf : codegen.semantics.Comparison → NV.PTX.CmpOp
  | .Eq => .eq
  | .Ne => .ne
  | .Lt => .lt
  | .Le => .le
  | .Gt => .gt
  | .Ge => .ge

open NV.PTX.Sem.Int in
/-- `int_compare` is nvgpu-lean's `cmp` of the same kind on every integer type of PTX, signed or not. -/
theorem int_compare_refines (c : codegen.semantics.Comparison) (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64)
    (hw : IntWidth width.val) (hb : t.bits = width.val) :
    codegen.semantics.int_compare c t.isSigned width a b ⦃ r =>
      NV.PTX.Sem.Int.cmp t (cmpOf c) (UInt64.ofNat a.val) (UInt64.ofNat b.val) = some r ⦄ := by
  unfold codegen.semantics.int_compare
  apply WP.spec_bind (number_spec t.isSigned width a hw)
  intro x hx
  apply WP.spec_bind (number_spec t.isSigned width b hw)
  intro y hy
  unfold NV.PTX.Sem.Int.cmp
  dsimp only
  rw [hb, ← hx, ← hy]
  cases c <;> simp [codegen.semantics.holds, cmpOf, i128_eq_iff, IScalar.lt_equiv, IScalar.le_equiv] <;>
    rw [Bool.eq_iff_iff] <;> simp [i128_eq_iff]

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `int_min_max` is nvgpu-lean's `max` where `larger`, else its `min`, unclamped, on every scalar integer type of
PTX, signed or not. -/
theorem int_min_max_refines (t : NV.PTX.Ty) (larger : Bool) (width : Std.U32) (a b : Std.U64)
    (hw : IntWidth width.val) (ht : lanes t = (width.val, 1)) :
    codegen.semantics.int_min_max (signed t) larger width a b ⦃ r =>
      UInt64.ofNat r.val = (if larger then NV.PTX.Sem.Int.max t false else NV.PTX.Sem.Int.min t false)
        (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (int_min_max_spec (signed t) larger width a b hw)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  cases larger
  · simp only [Bool.false_eq_true, ↓reduceIte] at hr ⊢
    unfold NV.PTX.Sem.Int.min
    rw [ht]
    dsimp only
    rw [lanewise_scalar t _ _ _ width.val ht, mask_toNat _ _ hw.le_64]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have h := ofInt_mod_toNat width.val (Min.min (toInt (signed t) width.val (UInt64.ofNat a.val))
      (toInt (signed t) width.val (UInt64.ofNat b.val))) hw.le_64
    exact_mod_cast hr.trans h.symm
  · simp only [↓reduceIte] at hr ⊢
    unfold NV.PTX.Sem.Int.max
    rw [ht]
    dsimp only
    rw [lanewise_scalar t _ _ _ width.val ht, mask_toNat _ _ hw.le_64]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have h := ofInt_mod_toNat width.val (Max.max (toInt (signed t) width.val (UInt64.ofNat a.val))
      (toInt (signed t) width.val (UInt64.ofNat b.val))) hw.le_64
    exact_mod_cast hr.trans h.symm

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `int_div` is nvgpu-lean's `div` on every integer type of PTX, signed or not, for every divisor that reads other
than zero (where nvgpu-lean states no value). -/
theorem int_div_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hb : t.bits = width.val) (hy : toInt t.isSigned width.val (UInt64.ofNat b.val) ≠ 0) :
    codegen.semantics.int_div t.isSigned width a b ⦃ r =>
      NV.PTX.Sem.Int.div t (UInt64.ofNat a.val) (UInt64.ofNat b.val) = some (UInt64.ofNat r.val) ⦄ := by
  apply WP.spec_mono (int_div_spec t.isSigned width a b hw hy)
  intro r hr
  unfold NV.PTX.Sem.Int.div
  rw [hb]
  simp only [hy, beq_iff_eq, ↓reduceIte, Option.some.injEq]
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  exact_mod_cast (ofInt_toNat _ _ hw.le_64).trans hr.symm

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `int_rem` is nvgpu-lean's `rem` on every integer type of PTX, signed or not, for every divisor that reads other
than zero (where nvgpu-lean states no value). -/
theorem int_rem_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hb : t.bits = width.val) (hy : toInt t.isSigned width.val (UInt64.ofNat b.val) ≠ 0) :
    codegen.semantics.int_rem t.isSigned width a b ⦃ r =>
      NV.PTX.Sem.Int.rem t (UInt64.ofNat a.val) (UInt64.ofNat b.val) = some (UInt64.ofNat r.val) ⦄ := by
  apply WP.spec_mono (int_rem_spec t.isSigned width a b hw hy)
  intro r hr
  unfold NV.PTX.Sem.Int.rem
  rw [hb]
  simp only [hy, beq_iff_eq, ↓reduceIte, Option.some.injEq]
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  exact_mod_cast (ofInt_toNat _ _ hw.le_64).trans hr.symm

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `int_abs` is nvgpu-lean's `abs` on every signed scalar integer type of PTX. -/
theorem int_abs_refines (t : NV.PTX.Ty) (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val)
    (ht : lanes t = (width.val, 1)) (hs : signed t = true) :
    codegen.semantics.int_abs width a ⦃ r =>
      UInt64.ofNat r.val = NV.PTX.Sem.Int.abs t (UInt64.ofNat a.val) ⦄ := by
  apply WP.spec_mono (int_abs_spec width a hw)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold NV.PTX.Sem.Int.abs
  rw [ht]
  dsimp only
  rw [lanewise_scalar t _ _ _ width.val ht, mask_toNat _ _ hw.le_64, hs]
  have h := ofInt_mod_toNat width.val ((toInt true width.val (UInt64.ofNat a.val)).natAbs : Int) hw.le_64
  rw [Int.natCast_natAbs] at h
  exact_mod_cast hr.trans h.symm

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `shr` is nvgpu-lean's `shr` on every integer type of PTX, signed or not, for every amount a 32-bit register holds
(the shift's amount operand). -/
theorem shr_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hb : t.bits = width.val) (hb32 : b.val < 2 ^ 32) :
    codegen.semantics.shr t.isSigned width a b ⦃ r =>
      UInt64.ofNat r.val = NV.PTX.Sem.Int.shr t (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (shr_spec t.isSigned width a b hw hb32)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold NV.PTX.Sem.Int.shr
  dsimp only
  rw [hb, toNat_ofNat_val, show Nat.min b.val width.val = min b.val width.val from rfl]
  have hmin : min b.val width.val ≤ width.val := min_le_right _ _
  cases hs : t.isSigned
  · rw [hs, toInt_unsigned _ _ hw.le_64, toNat_ofNat_val] at hr
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hm : a.val % 2 ^ width.val < 2 ^ width.val := Nat.mod_lt _ (by positivity)
    split_ifs with hge
    · have hn : min b.val width.val = width.val := by omega
      rw [hn] at hr
      have hz : ((a.val % 2 ^ width.val : Nat) : Int) / 2 ^ width.val = 0 :=
        Int.ediv_eq_zero_of_lt (by positivity) (by exact_mod_cast hm)
      rw [hz, Int.zero_emod] at hr
      exact_mod_cast hr
    · have hn64 : min b.val width.val < 64 := by have := hw.le_64; omega
      rw [UInt64.toNat_shiftRight, mask_toNat _ _ hw.le_64, toNat_ofNat_val]
      have htn : (min b.val width.val).toUInt64.toNat = min b.val width.val :=
        Nat.mod_eq_of_lt (by have := hw.le_64; omega)
      rw [htn, Nat.mod_eq_of_lt hn64, Nat.shiftRight_eq_div_pow]
      have hd : a.val % 2 ^ width.val / 2 ^ min b.val width.val < 2 ^ width.val :=
        lt_of_le_of_lt (Nat.div_le_self _ _) hm
      have hcast : ((a.val % 2 ^ width.val : Nat) : Int) / 2 ^ min b.val width.val =
          ((a.val % 2 ^ width.val / 2 ^ min b.val width.val : Nat) : Int) := by norm_cast
      have hc : (((a.val % 2 ^ width.val / 2 ^ min b.val width.val : Nat) : Int)) % 2 ^ width.val =
          ((a.val % 2 ^ width.val / 2 ^ min b.val width.val : Nat) : Int) :=
        Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hd)
      rw [hcast, hc] at hr
      exact_mod_cast hr
  · rw [hs] at hr
    simp only [↓reduceIte]
    have h := ofInt_toNat width.val (toInt true width.val (UInt64.ofNat a.val) >>> min b.val width.val) hw.le_64
    have hsh : toInt true width.val (UInt64.ofNat a.val) >>> min b.val width.val =
        toInt true width.val (UInt64.ofNat a.val) / 2 ^ min b.val width.val := by
      rw [Int.shiftRight_eq_div_pow]
      norm_cast
    rw [← hsh] at hr
    exact_mod_cast hr.trans h.symm

open NV.PTX.Sem in
/-- `sext w y`'s word: the signed reading of `y`'s last `w` bits modulo `2 ^ 64`. -/
theorem sext_toNat (w : Nat) (y : UInt64) : ((sext w y).toNat : Int) = toInt true w y % 2 ^ 64 := by
  unfold toInt
  simp only [↓reduceIte]
  rw [← Int64.toInt_toBitVec, UInt64.toBitVec_toInt64, BitVec.toInt_eq_toNat_bmod, UInt64.toNat_toBitVec]
  have h := Int.bmod_emod (x := ((sext w y).toNat : Int)) (m := 2 ^ 64)
  rw [Nat.cast_pow, Nat.cast_ofNat] at h
  rw [h, Int.emod_eq_of_lt (by positivity) (by exact_mod_cast (sext w y).toNat_lt)]

open NV.PTX.Sem in
/-- `extended` is nvgpu-lean's `sext` of every integer width of PTX: the sign extension conversions and moves take. -/
theorem extended_refines (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.extended width a ⦃ r => UInt64.ofNat r.val = sext width.val (UInt64.ofNat a.val) ⦄ := by
  apply WP.spec_mono (extended_spec width a hw)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  exact_mod_cast hr.trans (sext_toNat _ _).symm

open NV.PTX.Sem in
/-- `not` is nvgpu-lean's `not` of an integer register of every width of PTX (`~~~a`, written to the register's
width). -/
theorem not_refines (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.not width a ⦃ r => UInt64.ofNat r.val = mask width.val (~~~UInt64.ofNat a.val) ⦄ := by
  apply WP.spec_mono (not_spec width a hw)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val, mask_toNat _ _ hw.le_64, UInt64.toNat_not, toNat_ofNat_val, hr]
  have ha : a.val < 2 ^ 64 := by scalar_tac
  simp only [UInt64.size]
  rcases hw with h | h | h | h <;> rw [h] <;> omega

/-- `select` is nvgpu-lean's `selp`: the first operand where the predicate's word is not zero, else the second. -/
theorem select_refines (p : UInt64) (a b : Std.U64) :
    codegen.semantics.select (p != 0) a b ⦃ r =>
      UInt64.ofNat r.val = if p != 0 then UInt64.ofNat a.val else UInt64.ofNat b.val ⦄ := by
  unfold codegen.semantics.select
  split <;> simp_all

open NV.PTX.Sem in
/-- `funnel` is nvgpu-lean's `shf.r.clamp` of the two 32-bit registers (`low` the low word) for every amount a 32-bit
register holds. -/
theorem funnel_refines (low high b : Std.U64) (hb : b.val < 2 ^ 32) :
    codegen.semantics.funnel low high b ⦃ r =>
      UInt64.ofNat r.val = Int.shf false true (mask 32 (UInt64.ofNat low.val)) (mask 32 (UInt64.ofNat high.val))
        (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (funnel_spec low high b hb)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold Int.shf
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [mask_toNat _ _ (by norm_num), mask_toNat _ _ (by norm_num), toNat_ofNat_val, toNat_ofNat_val, toNat_ofNat_val,
    show Nat.min b.val 32 = min b.val 32 from rfl]
  have hl : low.val % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by positivity)
  rw [← Nat.shiftLeft_add_eq_or_of_lt hl, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, UInt64.toNat_and,
    Nat.toUInt64_eq, UInt64.toNat_ofNat', show (0xFFFFFFFF : UInt64).toNat = 2 ^ 32 - 1 from rfl,
    Nat.and_two_pow_sub_one_eq_mod, Nat.mod_mod_of_dvd _ (by norm_num : 2 ^ 32 ∣ 2 ^ 64), hr]

/-- The set bits of a number below `2 ^ w`: those of its first `w` bits. -/
theorem setBits_eq_filter (w x : ℕ) (hx : x < 2 ^ w) :
    setBits x = ((List.range w).filter (fun i => x / 2 ^ i % 2 = 1)).length := by
  induction w generalizing x with
  | zero =>
    have : x = 0 := by simpa using hx
    simp [this, setBits]
  | succ w ih =>
    have hhalf : x / 2 < 2 ^ w := by rw [pow_succ] at hx; omega
    have hshift : ∀ i, x / 2 ^ (i + 1) % 2 = x / 2 / 2 ^ i % 2 := by
      intro i
      rw [Nat.div_div_eq_div_mul, pow_succ, Nat.mul_comm]
    rw [List.range_succ_eq_map, List.filter_cons, List.filter_map]
    have hrest : (List.filter ((fun i => decide (x / 2 ^ i % 2 = 1)) ∘ Nat.succ) (List.range w)) =
        List.filter (fun i => decide (x / 2 / 2 ^ i % 2 = 1)) (List.range w) := by
      congr 1
      funext i
      simp only [Function.comp, Nat.succ_eq_add_one, hshift]
    rw [hrest]
    have hlen := ih (x / 2) hhalf
    rcases Nat.eq_zero_or_pos x with rfl | hpos
    · simp [setBits]
    · rw [setBits_pos x hpos]
      split_ifs with h0
      · rw [List.length_cons, List.length_map, ← hlen]
        simp at h0
        omega
      · rw [List.length_map, ← hlen]
        simp at h0
        omega

open NV.PTX.Sem in
/-- `popc` is nvgpu-lean's `popc` of every integer width of PTX, of the register's bits of that width. -/
theorem popc_refines (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.popc width a ⦃ r =>
      UInt64.ofNat r.val = Int.popc width.val (mask width.val (UInt64.ofNat a.val)) ⦄ := by
  apply WP.spec_mono (popc_spec width a hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold Int.popc
  have hm : (mask width.val (UInt64.ofNat a.val)).toNat = a.val % 2 ^ width.val := by
    rw [mask_toNat _ _ hw.le_64, toNat_ofNat_val]
  have hbit : ∀ i ∈ List.range width.val,
      ((mask width.val (UInt64.ofNat a.val) >>> i.toUInt64) &&& 1 == 1) = decide (a.val % 2 ^ width.val / 2 ^ i % 2 = 1) := by
    intro i hi
    have hi64 : i < 64 := by have := List.mem_range.mp hi; have := hw.le_64; omega
    have hti : i.toUInt64.toNat = i := by rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
    rw [Bool.eq_iff_iff, beq_iff_eq, decide_eq_true_iff, ← UInt64.toNat_inj, UInt64.toNat_and, UInt64.toNat_shiftRight,
      hti, Nat.mod_eq_of_lt hi64, hm, Nat.shiftRight_eq_div_pow, UInt64.toNat_one, Nat.and_one_is_mod]
  rw [List.filter_congr hbit, ← setBits_eq_filter width.val _ (Nat.mod_lt _ (by positivity)), ← hr,
    Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by scalar_tac)]

end Rime.Ptx.Semantics
