import RimePtx.Funs
import Rime.Ptx.Descriptors
import NV.PTX.Sem.Int
import NV.PTX.Async.MBarrier
import NV.Machine.Collective
import NV.Async.Tcgen05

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
- `not_refines`, `select_refines`, `extended_refines`, `funnel_refines`, `prmt_refines`: `not`, `select`, `extended`,
  `funnel` and `prmt` are `not`, `selp`, `sext`, `shf.r.clamp` and generic `prmt.b32`;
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

/-- Byte `sel % 8` of `all`, or its sign-bit fill (`255`/`0`) when `sel ≥ 8`. -/
private def prmtByteVal (all sel : Nat) : Nat :=
  let byte := all / 2 ^ (8 * (sel % 8)) % 256
  if sel ≥ 8 then if byte ≥ 128 then 255 else 0 else byte

private theorem prmtByteVal_lt (all sel : Nat) : prmtByteVal all sel < 256 := by
  unfold prmtByteVal
  dsimp only
  split_ifs
  · omega
  · omega
  · exact Nat.mod_lt _ (by decide)

private theorem prmt_byte_spec (all sel : Std.U64) :
    codegen.semantics.prmt_byte all sel ⦃ r => r.val = prmtByteVal all.val sel.val ⦄ := by
  unfold codegen.semantics.prmt_byte prmtByteVal
  apply WP.spec_bind (U64.rem_spec sel (by decide : (8#u64 : Std.U64).val ≠ 0))
  intro idx hidx
  have hidx_lt : idx.val < 8 := by rw [hidx]; exact Nat.mod_lt _ (by decide)
  have hmul_le : (8#u64 : Std.U64).val * idx.val ≤ UScalar.max .U64 := by
    simp only [UScalar.max, UScalarTy.numBits]
    change 8 * idx.val ≤ 2 ^ 64 - 1
    omega
  apply WP.spec_bind (UScalar.mul_spec (x := 8#u64) (y := idx) hmul_le)
  intro i hi
  have hi_val : i.val = 8 * (sel.val % 8) := by rw [hi, hidx]; rfl
  have hi_lt64 : i.val < 64 := by omega
  apply WP.spec_bind (U64.ShiftLeft_spec 1#u64 i hi_lt64)
  intro i1 ⟨hi1, _⟩
  have h1u : (1#u64 : Std.U64).val = 1 := rfl
  have hi1' : i1.val = 2 ^ (8 * (sel.val % 8)) := by
    rw [hi1, h1u, Nat.one_shiftLeft, hi_val]
    have hpow : (2 : Nat) ^ (8 * (sel.val % 8)) ≤ 2 ^ 56 := Nat.pow_le_pow_right (by decide) (by omega)
    exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega)
  have hnz1 : i1.val ≠ 0 := by rw [hi1']; positivity
  obtain ⟨i2, hd, hi2⟩ := UScalar.div_spec all hnz1
  rw [hd]
  simp only [bind_ok]
  apply WP.spec_bind (U64.rem_spec i2 (by decide : (256#u64 : Std.U64).val ≠ 0))
  intro byte hbyte
  have hbyte_val : byte.val = all.val / 2 ^ (8 * (sel.val % 8)) % 256 := by
    rw [hbyte, hi2, hi1']; rfl
  by_cases hsel : 8 ≤ sel.val
  · rw [ite_is (show sel >= 8#u64 from (UScalar.le_equiv _ _).mpr hsel)]
    by_cases hsign : 128 ≤ byte.val
    · rw [ite_is (show byte >= 128#u64 from (UScalar.le_equiv _ _).mpr hsign), WP.spec_ok]
      have hsign' : all.val / 2 ^ (8 * (sel.val % 8)) % 256 ≥ 128 := by omega
      simp [hsel, hsign']
    · rw [ite_not (show ¬ byte >= 128#u64 from fun h => hsign ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
      have hsign' : ¬ (all.val / 2 ^ (8 * (sel.val % 8)) % 256 ≥ 128) := by omega
      simp [hsel, hsign']
  · rw [ite_not (show ¬ sel >= 8#u64 from fun h => hsel ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
    simp [hsel, hbyte_val]

/-- `prmt(a, b, c)`: four bytes selected from `[a, b]` by the four 4-bit selectors of `c`. -/
theorem prmt_spec (a b c : Std.U64) :
    codegen.semantics.prmt a b c ⦃ r =>
      let all := b.val % 2 ^ 32 * 2 ^ 32 + a.val % 2 ^ 32
      r.val = prmtByteVal all (c.val % 16)
        + prmtByteVal all (c.val / 16 % 16) * 256
        + prmtByteVal all (c.val / 256 % 16) * 65536
        + prmtByteVal all (c.val / 4096 % 16) * 16777216 ⦄ := by
  unfold codegen.semantics.prmt
  apply WP.spec_bind (joined_spec 32#u32 b a (by decide))
  intro all hall
  have h32u : (32#u32 : Std.U32).val = 32 := rfl
  rw [h32u] at hall
  apply WP.spec_bind (U64.rem_spec c (by decide : (16#u64 : Std.U64).val ≠ 0))
  intro i hi
  apply WP.spec_bind (prmt_byte_spec all i)
  intro b0 hb0
  apply WP.spec_bind (U64.div_spec c (by decide : (16#u64 : Std.U64).val ≠ 0))
  intro i1 hi1
  apply WP.spec_bind (U64.rem_spec i1 (by decide : (16#u64 : Std.U64).val ≠ 0))
  intro i2 hi2
  apply WP.spec_bind (prmt_byte_spec all i2)
  intro b1 hb1
  apply WP.spec_bind (U64.div_spec c (by decide : (256#u64 : Std.U64).val ≠ 0))
  intro i3 hi3
  apply WP.spec_bind (U64.rem_spec i3 (by decide : (16#u64 : Std.U64).val ≠ 0))
  intro i4 hi4
  apply WP.spec_bind (prmt_byte_spec all i4)
  intro b2 hb2
  apply WP.spec_bind (U64.div_spec c (by decide : (4096#u64 : Std.U64).val ≠ 0))
  intro i5 hi5
  apply WP.spec_bind (U64.rem_spec i5 (by decide : (16#u64 : Std.U64).val ≠ 0))
  intro i6 hi6
  apply WP.spec_bind (prmt_byte_spec all i6)
  intro b3 hb3
  have hb0_lt : b0.val < 256 := hb0 ▸ prmtByteVal_lt _ _
  have hb1_lt : b1.val < 256 := hb1 ▸ prmtByteVal_lt _ _
  have hb2_lt : b2.val < 256 := hb2 ▸ prmtByteVal_lt _ _
  have hb3_lt : b3.val < 256 := hb3 ▸ prmtByteVal_lt _ _
  have hm1 : b1.val * (256#u64 : Std.U64).val ≤ UScalar.max .U64 := by
    simp only [UScalar.max, UScalarTy.numBits]; change b1.val * 256 ≤ 2 ^ 64 - 1; omega
  apply WP.spec_bind (UScalar.mul_spec (x := b1) (y := 256#u64) hm1)
  intro i7 hi7
  have ha1 : b0.val + i7.val ≤ UScalar.max .U64 := by
    rw [hi7]; simp only [UScalar.max, UScalarTy.numBits]; change b0.val + b1.val * 256 ≤ 2 ^ 64 - 1; omega
  apply WP.spec_bind (UScalar.add_spec (x := b0) (y := i7) ha1)
  intro i8 hi8
  have hm2 : b2.val * (65536#u64 : Std.U64).val ≤ UScalar.max .U64 := by
    simp only [UScalar.max, UScalarTy.numBits]; change b2.val * 65536 ≤ 2 ^ 64 - 1; omega
  apply WP.spec_bind (UScalar.mul_spec (x := b2) (y := 65536#u64) hm2)
  intro i9 hi9
  have ha2 : i8.val + i9.val ≤ UScalar.max .U64 := by
    rw [hi8, hi7, hi9]; simp only [UScalar.max, UScalarTy.numBits]
    change b0.val + b1.val * 256 + b2.val * 65536 ≤ 2 ^ 64 - 1; omega
  apply WP.spec_bind (UScalar.add_spec (x := i8) (y := i9) ha2)
  intro i10 hi10
  have hm3 : b3.val * (16777216#u64 : Std.U64).val ≤ UScalar.max .U64 := by
    simp only [UScalar.max, UScalarTy.numBits]; change b3.val * 16777216 ≤ 2 ^ 64 - 1; omega
  apply WP.spec_bind (UScalar.mul_spec (x := b3) (y := 16777216#u64) hm3)
  intro i11 hi11
  have ha3 : i10.val + i11.val ≤ UScalar.max .U64 := by
    rw [hi10, hi8, hi7, hi9, hi11]; simp only [UScalar.max, UScalarTy.numBits]
    change b0.val + b1.val * 256 + b2.val * 65536 + b3.val * 16777216 ≤ 2 ^ 64 - 1; omega
  apply WP.spec_mono (UScalar.add_spec (x := i10) (y := i11) ha3)
  intro r hr
  dsimp only
  rw [hr, hi10, hi8, hi7, hi9, hi11, hb0, hb1, hb2, hb3, hall, hi, hi2, hi1, hi4, hi3, hi6, hi5]
  rfl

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

private theorem or_byte_shift_toNat (acc p : UInt64) (k : Nat)
    (hacc : acc.toNat < 2 ^ k) (hp : p.toNat < 256) (hk : k ≤ 24) :
    (acc ||| (p <<< k.toUInt64)).toNat = acc.toNat + p.toNat * 2 ^ k := by
  have htk : k.toUInt64.toNat = k := by
    rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  have hshift : (p <<< k.toUInt64).toNat = p.toNat * 2 ^ k := by
    rw [UInt64.toNat_shiftLeft, htk, Nat.mod_eq_of_lt (by omega : k < 64), Nat.shiftLeft_eq]
    have hpow : (2 : Nat) ^ k ≤ 2 ^ 24 := Nat.pow_le_pow_right (by decide) hk
    have hprod : p.toNat * 2 ^ k ≤ 255 * 2 ^ 24 := Nat.mul_le_mul (by omega) hpow
    exact Nat.mod_eq_of_lt (by omega)
  rw [UInt64.toNat_or, hshift, Nat.or_comm, ← Nat.shiftLeft_eq,
    ← Nat.shiftLeft_add_eq_or_of_lt hacc, Nat.shiftLeft_eq, Nat.add_comm]

private theorem nat_and_two_pow_bne_zero (n b : Nat) (hn : n < 2 ^ (b + 1)) :
    (n &&& 2 ^ b != 0) = decide (n ≥ 2 ^ b) := by
  have hpow : (0 : Nat) < 2 ^ b := Nat.pow_pos (by decide)
  have h2 : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
  apply Bool.eq_iff_iff.mpr
  simp only [bne_iff_ne, ne_eq, decide_eq_true_eq]
  constructor
  · intro hne
    by_contra hlt
    apply hne
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases hi : b = i
    · rw [decide_eq_true hi, Bool.and_true, ← hi, Nat.testBit_eq_decide_div_mod_eq]
      have hdiv : n / 2 ^ b = 0 := Nat.div_eq_of_lt (by omega)
      rw [hdiv]; rfl
    · rw [decide_eq_false hi, Bool.and_false]
  · intro hge hzero
    have htb := congrArg (fun x => x.testBit b) hzero
    rw [Nat.testBit_and, Nat.testBit_two_pow, decide_eq_true rfl, Bool.and_true,
      Nat.testBit_eq_decide_div_mod_eq, Nat.zero_testBit] at htb
    have hdiv : n / 2 ^ b = 1 := by
      have hlo : 1 ≤ n / 2 ^ b := (Nat.le_div_iff_mul_le hpow).mpr (by omega)
      have hhi : n / 2 ^ b < 2 := (Nat.div_lt_iff_lt_mul hpow).mpr (by omega)
      omega
    rw [hdiv] at htb
    simp at htb

private def prmtPick (bytes : UInt64) (sel : Nat) : UInt64 :=
  let v := (bytes >>> (8 * ((sel &&& 7) % 8)).toUInt64) &&& (0xFF : UInt64)
  if sel &&& 8 != 0 then if v &&& (0x80 : UInt64) != 0 then (0xFF : UInt64) else 0 else v

private theorem prmt_pick_toNat (bytes : UInt64) (sel : Nat) (hsel : sel < 16) :
    (prmtPick bytes sel).toNat = prmtByteVal bytes.toNat sel := by
  unfold prmtPick
  have h7 : sel &&& 7 = sel % 8 := by
    simpa [show 2 ^ 3 - 1 = 7 by decide] using Nat.and_two_pow_sub_one_eq_mod sel 3
  have hmod : (sel &&& 7) % 8 = sel % 8 := by rw [h7, Nat.mod_mod]
  have hsh : (8 * (sel % 8)).toUInt64.toNat = 8 * (sel % 8) := by
    rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  have hbyte : ((bytes >>> (8 * ((sel &&& 7) % 8)).toUInt64) &&& (0xFF : UInt64)).toNat =
      bytes.toNat / 2 ^ (8 * (sel % 8)) % 256 := by
    rw [hmod, UInt64.toNat_and, UInt64.toNat_shiftRight, hsh,
      Nat.mod_eq_of_lt (by omega : 8 * (sel % 8) < 64), Nat.shiftRight_eq_div_pow,
      show (0xFF : UInt64).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hsel_bit : (sel &&& 8 != 0) = decide (sel ≥ 8) := by
    simpa only [show (2 : Nat) ^ 3 = 8 from rfl] using nat_and_two_pow_bne_zero sel 3 (by omega)
  set v := (bytes >>> (8 * ((sel &&& 7) % 8)).toUInt64) &&& (0xFF : UInt64)
  have hv_lt : v.toNat < 256 := by rw [hbyte]; exact Nat.mod_lt _ (by decide)
  have hv_bit : (v &&& (0x80 : UInt64) != 0) = decide (v.toNat ≥ 128) := by
    have hne : (v &&& (0x80 : UInt64) != 0) = (v.toNat &&& 128 != 0) := by
      apply Bool.eq_iff_iff.mpr
      simp only [bne_iff_ne, ne_eq, ← UInt64.toNat_inj, UInt64.toNat_and,
        UInt64.toNat_zero, show (0x80 : UInt64).toNat = 128 from rfl]
    rw [hne]
    simpa only [show (2 : Nat) ^ 7 = 128 from rfl] using nat_and_two_pow_bne_zero v.toNat 7 (by omega)
  dsimp only
  unfold prmtByteVal
  rw [hsel_bit, hv_bit]
  by_cases h1 : sel ≥ 8
  · simp only [h1, decide_true, ↓reduceIte]
    by_cases h2 : v.toNat ≥ 128
    · have h2' : bytes.toNat / 2 ^ (8 * (sel % 8)) % 256 ≥ 128 := hbyte ▸ h2
      simp only [h2, h2', decide_true, ↓reduceIte]; rfl
    · have h2' : ¬ (bytes.toNat / 2 ^ (8 * (sel % 8)) % 256 ≥ 128) := hbyte ▸ h2
      simp only [h2, h2', decide_false, Bool.false_eq_true, ↓reduceIte]; rfl
  · simp only [h1, decide_false, Bool.false_eq_true, ↓reduceIte, hbyte]

private theorem list_zipIdx_4 {α : Type} (x0 x1 x2 x3 : α) :
    [x0, x1, x2, x3].zipIdx = [(x0, 0), (x1, 1), (x2, 2), (x3, 3)] := rfl

private theorem prmt_none_eq (a b c : UInt64) :
    NV.PTX.Sem.Int.prmt none a b c =
      let bytes : UInt64 := (a &&& (0xFFFFFFFF : UInt64)) ||| ((b &&& (0xFFFFFFFF : UInt64)) <<< 32)
      let s0 := ((c >>> (4 * 0).toUInt64) &&& (0xF : UInt64)).toNat
      let s1 := ((c >>> (4 * 1).toUInt64) &&& (0xF : UInt64)).toNat
      let s2 := ((c >>> (4 * 2).toUInt64) &&& (0xF : UInt64)).toNat
      let s3 := ((c >>> (4 * 3).toUInt64) &&& (0xF : UInt64)).toNat
      ((((0 : UInt64) ||| (prmtPick bytes s0 <<< (8 * 0).toUInt64)) |||
        (prmtPick bytes s1 <<< (8 * 1).toUInt64)) |||
       (prmtPick bytes s2 <<< (8 * 2).toUInt64)) |||
      (prmtPick bytes s3 <<< (8 * 3).toUInt64) := by
  unfold NV.PTX.Sem.Int.prmt prmtPick
  dsimp only
  rw [show List.range 4 = [0, 1, 2, 3] from rfl]
  simp only [List.map_cons, List.map_nil, list_zipIdx_4, List.foldl_cons, List.foldl_nil]

private theorem prmt_pack4_toNat (p0 p1 p2 p3 : UInt64)
    (h0 : p0.toNat < 256) (h1 : p1.toNat < 256)
    (h2 : p2.toNat < 256) (h3 : p3.toNat < 256) :
    (((((0 : UInt64) ||| (p0 <<< (8 * 0).toUInt64)) |||
       (p1 <<< (8 * 1).toUInt64)) |||
      (p2 <<< (8 * 2).toUInt64)) |||
     (p3 <<< (8 * 3).toUInt64)).toNat =
      p0.toNat + p1.toNat * 256 + p2.toNat * 65536 + p3.toNat * 16777216 := by
  set a0 : UInt64 := (0 : UInt64) ||| (p0 <<< (8 * 0).toUInt64)
  set a1 : UInt64 := a0 ||| (p1 <<< (8 * 1).toUInt64)
  set a2 : UInt64 := a1 ||| (p2 <<< (8 * 2).toUInt64)
  have ha0 : a0.toNat = p0.toNat := by simp [a0]
  have ha1 : a1.toNat = p0.toNat + p1.toNat * 256 := by
    simpa [a1, ha0] using or_byte_shift_toNat a0 p1 8 (by omega) h1 (by decide)
  have ha2 : a2.toNat = p0.toNat + p1.toNat * 256 + p2.toNat * 65536 := by
    simpa [a2, ha1] using or_byte_shift_toNat a1 p2 16 (by omega) h2 (by decide)
  simpa [ha2] using or_byte_shift_toNat a2 p3 24 (by omega) h3 (by decide)

open NV.PTX.Sem in
/-- `prmt` is nvgpu-lean's generic `prmt.b32` (`mode = none`) for every triple of 64-bit words. -/
theorem prmt_refines (a b c : Std.U64) :
    codegen.semantics.prmt a b c ⦃ r =>
      UInt64.ofNat r.val =
        Int.prmt none (UInt64.ofNat a.val) (UInt64.ofNat b.val) (UInt64.ofNat c.val) ⦄ := by
  apply WP.spec_mono (prmt_spec a b c)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val, prmt_none_eq]
  dsimp only
  have hbytes : ((UInt64.ofNat a.val &&& (0xFFFFFFFF : UInt64)) |||
      ((UInt64.ofNat b.val &&& (0xFFFFFFFF : UInt64)) <<< 32)).toNat =
      b.val % 2 ^ 32 * 2 ^ 32 + a.val % 2 ^ 32 := by
    have ha : (UInt64.ofNat a.val &&& (0xFFFFFFFF : UInt64)).toNat = a.val % 2 ^ 32 := by
      rw [UInt64.toNat_and, toNat_ofNat_val,
        show (0xFFFFFFFF : UInt64).toNat = 2 ^ 32 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    have hb : (UInt64.ofNat b.val &&& (0xFFFFFFFF : UInt64)).toNat = b.val % 2 ^ 32 := by
      rw [UInt64.toNat_and, toNat_ofNat_val,
        show (0xFFFFFFFF : UInt64).toNat = 2 ^ 32 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    have hbs : ((UInt64.ofNat b.val &&& (0xFFFFFFFF : UInt64)) <<< 32).toNat =
        b.val % 2 ^ 32 * 2 ^ 32 := by
      rw [UInt64.toNat_shiftLeft, hb, show (32 : UInt64).toNat % 64 = 32 from rfl, Nat.shiftLeft_eq]
      exact Nat.mod_eq_of_lt (by have := Nat.mod_lt b.val (show 0 < 2 ^ 32 by decide); omega)
    rw [UInt64.toNat_or, ha, hbs, Nat.or_comm, ← Nat.shiftLeft_eq,
      ← Nat.shiftLeft_add_eq_or_of_lt (Nat.mod_lt a.val (by decide)), Nat.shiftLeft_eq]
  have hsel : ∀ k : Nat, k < 64 →
      ((UInt64.ofNat c.val >>> k.toUInt64) &&& (0xF : UInt64)).toNat = c.val / 2 ^ k % 16 := by
    intro k hk
    have htk : k.toUInt64.toNat = k := by
      rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
    rw [UInt64.toNat_and, UInt64.toNat_shiftRight, toNat_ofNat_val, htk, Nat.mod_eq_of_lt hk,
      Nat.shiftRight_eq_div_pow, show (0xF : UInt64).toNat = 2 ^ 4 - 1 from rfl,
      Nat.and_two_pow_sub_one_eq_mod]
  set bytes : UInt64 := (UInt64.ofNat a.val &&& (0xFFFFFFFF : UInt64)) |||
      ((UInt64.ofNat b.val &&& (0xFFFFFFFF : UInt64)) <<< 32)
  have hs0 : ((UInt64.ofNat c.val >>> (4 * 0).toUInt64) &&& (0xF : UInt64)).toNat = c.val % 16 := by
    simpa using hsel 0 (by decide)
  have hs1 : ((UInt64.ofNat c.val >>> (4 * 1).toUInt64) &&& (0xF : UInt64)).toNat = c.val / 16 % 16 := by
    simpa using hsel 4 (by decide)
  have hs2 : ((UInt64.ofNat c.val >>> (4 * 2).toUInt64) &&& (0xF : UInt64)).toNat = c.val / 256 % 16 := by
    simpa using hsel 8 (by decide)
  have hs3 : ((UInt64.ofNat c.val >>> (4 * 3).toUInt64) &&& (0xF : UInt64)).toNat = c.val / 4096 % 16 := by
    simpa using hsel 12 (by decide)
  rw [hs0, hs1, hs2, hs3]
  have hp0 := prmt_pick_toNat bytes (c.val % 16) (Nat.mod_lt _ (by decide))
  have hp1 := prmt_pick_toNat bytes (c.val / 16 % 16) (Nat.mod_lt _ (by decide))
  have hp2 := prmt_pick_toNat bytes (c.val / 256 % 16) (Nat.mod_lt _ (by decide))
  have hp3 := prmt_pick_toNat bytes (c.val / 4096 % 16) (Nat.mod_lt _ (by decide))
  have hp0_lt := hp0.symm ▸ prmtByteVal_lt bytes.toNat (c.val % 16)
  have hp1_lt := hp1.symm ▸ prmtByteVal_lt bytes.toNat (c.val / 16 % 16)
  have hp2_lt := hp2.symm ▸ prmtByteVal_lt bytes.toNat (c.val / 256 % 16)
  have hp3_lt := hp3.symm ▸ prmtByteVal_lt bytes.toNat (c.val / 4096 % 16)
  rw [prmt_pack4_toNat _ _ _ _ hp0_lt hp1_lt hp2_lt hp3_lt, hp0, hp1, hp2, hp3, hbytes]
  exact hr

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

/-- `mul_hi(width, a, b)`: the upper `width` bits of the unsigned product of the last `width` bits of `a` and `b`. -/
theorem mul_hi_spec (width : Std.U32) (a b : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.mul_hi width a b ⦃ r =>
      r.val = a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val ⦄ := by
  unfold codegen.semantics.mul_hi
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
  obtain ⟨i5, hd, hi5⟩ := UScalar.div_spec all hnz
  rw [hd]
  simp only [bind_ok, WP.spec_ok]
  rw [UScalar.cast_val_eq, hi5, hall, hi2, hi4, hi1]
  apply Nat.mod_eq_of_lt
  have hlt : a.val % 2 ^ width.val * (b.val % 2 ^ width.val) < 2 ^ width.val * 2 ^ width.val :=
    Nat.mul_lt_mul_of_lt_of_lt ha hb
  have hdiv : a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val < 2 ^ width.val :=
    Nat.div_lt_of_lt_mul hlt
  simp only [UScalarTy.numBits]; omega

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `mul_hi` is nvgpu-lean's unsigned `mul.hi` on every unsigned integer type of 8, 16, 32 or 64 bits. -/
theorem mul_hi_refines (t : NV.PTX.Ty) (width : Std.U32) (a b : Std.U64) (hw : IntWidth width.val)
    (hs : t.isSigned = false) (hb : t.bits = width.val) :
    codegen.semantics.mul_hi width a b ⦃ r =>
      UInt64.ofNat r.val = NV.PTX.Sem.Int.mul t .hi (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (mul_hi_spec width a b hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold NV.PTX.Sem.Int.mul NV.PTX.Sem.Int.prod
  dsimp only
  rw [hs, hb, toInt_unsigned _ _ hw.le_64, toInt_unsigned _ _ hw.le_64, toNat_ofNat_val, toNat_ofNat_val]
  have hsh : (((a.val % 2 ^ width.val : Nat) : Int) * (b.val % 2 ^ width.val : Nat)) >>> width.val =
      ((a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val : Nat) : Int) := by
    rw [Int.shiftRight_eq_div_pow]
    norm_cast
  rw [hsh]
  have h := ofInt_toNat width.val ((a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val : Nat) : Int) hw.le_64
  have hlt : a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val < 2 ^ width.val :=
    Nat.div_lt_of_lt_mul (Nat.mul_lt_mul_of_lt_of_lt (Nat.mod_lt _ (by positivity)) (Nat.mod_lt _ (by positivity)))
  have hmod : (((a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val : Nat) : Int)) % 2 ^ width.val =
      ((a.val % 2 ^ width.val * (b.val % 2 ^ width.val) / 2 ^ width.val : Nat) : Int) :=
    Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hlt)
  rw [hmod] at h
  exact_mod_cast (show (r.val : Int) = _ by exact_mod_cast hr).trans h.symm

/-- `mul_wide(a, b)`: all 64 bits of the unsigned product of the low 32 bits of `a` and `b`. -/
theorem mul_wide_spec (a b : Std.U64) :
    codegen.semantics.mul_wide a b ⦃ r => r.val = a.val % 2 ^ 32 * (b.val % 2 ^ 32) ⦄ := by
  unfold codegen.semantics.mul_wide
  apply WP.spec_bind two32_spec
  intro i hi
  have hnz : i.val ≠ 0 := by rw [hi]; positivity
  apply WP.spec_bind (U64.rem_spec a hnz)
  intro i1 hi1
  apply WP.spec_bind (U64.rem_spec b hnz)
  intro i2 hi2
  have ha : i1.val < 2 ^ 32 := by rw [hi1, hi]; exact Nat.mod_lt _ (by positivity)
  have hb : i2.val < 2 ^ 32 := by rw [hi2, hi]; exact Nat.mod_lt _ (by positivity)
  have hprod : i1.val * i2.val ≤ UScalar.max .U64 := by
    have : i1.val * i2.val ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) := Nat.mul_le_mul (by omega) (by omega)
    simp only [UScalar.max, UScalarTy.numBits]; omega
  apply WP.spec_mono (UScalar.mul_spec (x := i1) (y := i2) hprod)
  intro r hr
  rw [hr, hi1, hi2, hi]

open NV.PTX.Sem NV.PTX.Sem.Int in
/-- `mul_wide` is nvgpu-lean's unsigned 32-bit `mul.wide`. -/
theorem mul_wide_refines (a b : Std.U64) :
    codegen.semantics.mul_wide a b ⦃ r =>
      UInt64.ofNat r.val = NV.PTX.Sem.Int.mul .u32 .wide (UInt64.ofNat a.val) (UInt64.ofNat b.val) ⦄ := by
  apply WP.spec_mono (mul_wide_spec a b)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold NV.PTX.Sem.Int.mul NV.PTX.Sem.Int.prod
  dsimp only
  have hs : (NV.PTX.Ty.u32).isSigned = false := rfl
  have hb : (NV.PTX.Ty.u32).bits = 32 := rfl
  rw [hs, hb, toInt_unsigned _ _ (by norm_num), toInt_unsigned _ _ (by norm_num), toNat_ofNat_val, toNat_ofNat_val]
  have h := ofInt_toNat 64 (((a.val % 2 ^ 32 * (b.val % 2 ^ 32) : Nat) : Int)) (by norm_num)
  have hlt : a.val % 2 ^ 32 * (b.val % 2 ^ 32) < 2 ^ 64 := by
    have ha : a.val % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by positivity)
    have hb : b.val % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by positivity)
    have : a.val % 2 ^ 32 * (b.val % 2 ^ 32) < 2 ^ 32 * 2 ^ 32 := Nat.mul_lt_mul_of_lt_of_lt ha hb
    omega
  have hmod : (((a.val % 2 ^ 32 * (b.val % 2 ^ 32) : Nat) : Int)) % 2 ^ 64 =
      ((a.val % 2 ^ 32 * (b.val % 2 ^ 32) : Nat) : Int) :=
    Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hlt)
  rw [hmod] at h
  have hcast : ((a.val % 2 ^ 32 : Nat) : Int) * (b.val % 2 ^ 32 : Nat) =
      ((a.val % 2 ^ 32 * (b.val % 2 ^ 32) : Nat) : Int) := by norm_cast
  rw [show 2 * 32 = 64 from rfl, hcast]
  exact_mod_cast (show (r.val : Int) = _ by exact_mod_cast hr).trans h.symm

/-- Binary digit length of a natural number: 0 for 0, `log2 n + 1` for `n > 0`. -/
def bitLen (n : ℕ) : ℕ := if n = 0 then 0 else Nat.log2 n + 1

private theorem bitLen_zero : bitLen 0 = 0 := rfl
private theorem bitLen_one : bitLen 1 = 1 := by decide

private theorem bitLen_le_of_lt {n w : ℕ} (h : n < 2 ^ w) : bitLen n ≤ w := by
  unfold bitLen
  split_ifs with hz
  · exact Nat.zero_le _
  · have hlog : Nat.log2 n < w := Nat.log2_lt hz |>.mpr h
    omega

private theorem bitLen_div_pow2 {n k : ℕ} (hge : 2 ^ k ≤ n) : bitLen n = bitLen (n / 2 ^ k) + k := by
  have hn : n ≠ 0 := by have : 0 < 2 ^ k := Nat.two_pow_pos k; omega
  have hq : n / 2 ^ k ≠ 0 := (Nat.div_pos hge (Nat.two_pow_pos k)).ne'
  unfold bitLen
  rw [ite_not hn, ite_not hq]
  have h1 : 2 ^ (Nat.log2 (n / 2 ^ k) + k) ≤ n := by
    have := Nat.log2_self_le hq
    rw [pow_add]
    exact le_trans (Nat.mul_le_mul_right _ this) (Nat.div_mul_le_self n (2 ^ k))
  have h2 : n < 2 ^ (Nat.log2 (n / 2 ^ k) + 1 + k) := by
    have := (Nat.log2_lt hq).mp (Nat.lt_succ_self _)
    rw [pow_add]
    have hmul : (n / 2 ^ k + 1) * 2 ^ k ≤ 2 ^ (Nat.log2 (n / 2 ^ k) + 1) * 2 ^ k :=
      Nat.mul_le_mul_right _ this
    have hrem : n < (n / 2 ^ k + 1) * 2 ^ k := by
      rw [Nat.add_mul, Nat.one_mul]
      have hdm := Nat.div_add_mod n (2 ^ k)
      rw [Nat.mul_comm (2 ^ k)] at hdm
      have := Nat.mod_lt n (Nat.two_pow_pos k)
      omega
    omega
  have hlo : Nat.log2 (n / 2 ^ k) + k ≤ Nat.log2 n := Nat.le_log2 hn |>.mpr h1
  have hhi : Nat.log2 n < Nat.log2 (n / 2 ^ k) + 1 + k := (Nat.log2_lt hn).mpr h2
  omega

/-- `length(val)`: binary digit length of `val` (`0` for `0`, `log2 val + 1` for `val > 0`). -/
theorem length_spec (val : Std.U128) :
    codegen.semantics.length val ⦃ r => r.val = bitLen val.val ⦄ := by
  unfold codegen.semantics.length codegen.semantics.length_loop
  have hbl_val : bitLen val.val ≤ 128 := bitLen_le_of_lt (by scalar_tac : val.val < 2 ^ 128)
  have hloop : loop (fun (left1, found1, by1) => codegen.semantics.length_loop.body left1 found1 by1)
      (val, 0#u32, 64#u32)
      ⦃ p => p.1.val ≤ 1 ∧ p.2.val + p.1.val = bitLen val.val ⦄ := by
    apply loop.spec_decr_nat (fun s : Std.U128 × Std.U32 × Std.U32 => s.2.2.val)
      (fun s => (s.2.2.val = 0 ∨ ∃ k ≤ 6, s.2.2.val = 2 ^ k) ∧
        (s.2.2.val = 0 → s.1.val ≤ 1) ∧
        (s.2.2.val > 0 → s.1.val < 2 ^ (2 * s.2.2.val)) ∧
        s.2.1.val + bitLen s.1.val = bitLen val.val)
    · rintro ⟨left, found, by_⟩ ⟨hpow, hz, hlt, hinv⟩
      dsimp only at hpow hz hlt hinv ⊢
      unfold codegen.semantics.length_loop.body
      by_cases hby : 0 < by_.val
      · rw [ite_is (show by_ > 0#u32 from (UScalar.lt_equiv _ _).mpr (by simpa using hby))]
        rcases hpow with h0 | ⟨k, hk, hbk⟩
        · omega
        have hby_le : by_.val ≤ 64 := by rw [hbk]; exact Nat.pow_le_pow_right (by decide) hk
        apply WP.spec_bind (U128.ShiftLeft_spec 1#u128 by_ (by omega))
        intro i ⟨hi, _⟩
        have hi_eq : i.val = 2 ^ by_.val := by
          rw [hi, show (1#u128 : Std.U128).val = 1 from rfl, Nat.one_shiftLeft]
          apply Nat.mod_eq_of_lt
          have : (2 : Nat) ^ by_.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) hby_le
          simp only [U128.size, U128.numBits, UScalarTy.numBits]; omega
        have hstep : (if left >= i then do let l2 ← left / i; let f2 ← found + by_; ok (l2, f2) else ok (left, found))
            ⦃ p => p.1.val < 2 ^ by_.val ∧ p.2.val + bitLen p.1.val = bitLen val.val ⦄ := by
          by_cases hge : 2 ^ by_.val ≤ left.val
          · rw [ite_is (show left >= i from (UScalar.le_equiv _ _).mpr (by rwa [hi_eq]))]
            apply WP.spec_bind (U128.div_spec left (by rw [hi_eq]; positivity))
            intro l2 hl2
            have hbl_div := bitLen_div_pow2 (n := left.val) (k := by_.val) hge
            apply WP.spec_bind (UScalar.add_spec (x := found) (y := by_) (by
              simp only [UScalar.max, UScalarTy.numBits]; omega))
            intro f2 hf2
            rw [WP.spec_ok]; dsimp only
            refine ⟨?_, ?_⟩
            · rw [hl2, hi_eq]; apply Nat.div_lt_of_lt_mul
              rw [← pow_add, show by_.val + by_.val = 2 * by_.val by omega]; exact hlt hby
            · rw [hf2, hl2, hi_eq]; omega
          · rw [ite_not (show ¬ left >= i from fun h => hge (by have := (UScalar.le_equiv _ _).mp h; rwa [hi_eq] at this)), WP.spec_ok]
            dsimp only
            exact ⟨by omega, hinv⟩
        apply WP.spec_bind hstep
        rintro ⟨l1, f1⟩ ⟨hl1, hf1⟩
        dsimp only at hl1 hf1 ⊢
        apply WP.spec_bind (U32.div_spec by_ (by decide : (2#u32 : Std.U32).val ≠ 0))
        intro by1 hby1
        rw [WP.spec_ok]
        dsimp only
        have h2 : (2#u32 : Std.U32).val = 2 := rfl
        rw [h2] at hby1
        refine ⟨⟨?_, ?_, ?_, hf1⟩, ?_⟩
        · rcases k with _ | k'
          · left; rw [hby1, hbk]; rfl
          · right; refine ⟨k', by omega, ?_⟩; rw [hby1, hbk, pow_succ]; omega
        · intro hb10
          rcases k with _ | k'
          · rw [hbk] at hl1; omega
          · rw [hby1, hbk, pow_succ] at hb10; have := Nat.two_pow_pos k'; omega
        · intro hb1p
          rcases k with _ | k'
          · rw [hby1, hbk] at hb1p; omega
          · have : 2 * by1.val = by_.val := by rw [hby1, hbk, pow_succ]; omega
            rwa [this]
        · rw [hby1]; omega
      · have h0 : by_.val = 0 := by omega
        rw [ite_not (show ¬ by_ > 0#u32 from fun h => hby (by simpa using (UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
        dsimp only
        have hl1 := hz h0
        refine ⟨hl1, ?_⟩
        rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hl1 with h | h
        · rw [h, bitLen_zero] at hinv; omega
        · rw [h, bitLen_one] at hinv; omega
    · dsimp only
      refine ⟨Or.inr ⟨6, le_rfl, rfl⟩, ?_, ?_, ?_⟩
      · intro h; change 64 = 0 at h; omega
      · intro _; change val.val < 2 ^ (2 * 64); exact show val.val < 2 ^ 128 by scalar_tac
      · change 0 + bitLen val.val = bitLen val.val; omega
  apply WP.spec_bind hloop
  rintro ⟨left, found⟩ ⟨hl1, hsum⟩
  dsimp only at hl1 hsum
  simp only [lift, bind_ok]
  have hc : (UScalar.cast .U32 left).val = left.val := by
    rw [UScalar.cast_val_eq]; apply Nat.mod_eq_of_lt; simp only [UScalarTy.numBits]; omega
  apply WP.spec_mono (UScalar.add_spec (x := found) (y := UScalar.cast .U32 left)
    (by rw [hc]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro r hr
  rw [hr, hc, hsum]

/-- `clz(width, a)`: leading zeros in the low `width` bits of `a`. -/
theorem clz_spec (width : Std.U32) (a : Std.U64) (hw : width.val ≤ 64) :
    codegen.semantics.clz width a ⦃ r => r.val = width.val - bitLen (a.val % 2 ^ width.val) ⦄ := by
  unfold codegen.semantics.clz
  apply WP.spec_bind (low_spec width a hw)
  intro i hi
  simp only [lift, bind_ok]
  apply WP.spec_bind (length_spec (UScalar.cast .U128 i))
  intro i2 hi2
  rw [u64_cast_u128, hi] at hi2
  have hle : i2.val ≤ width.val := by rw [hi2]; exact bitLen_le_of_lt (Nat.mod_lt _ (by positivity))
  apply WP.spec_bind (UScalar.sub_spec (x := width) (y := i2) hle)
  intro i3 hi3
  rw [WP.spec_ok, UScalar.cast_val_eq, hi3.1, hi2]
  apply Nat.mod_eq_of_lt
  simp only [UScalarTy.numBits]; omega

private theorem takeWhile_leading_zeros (w x : ℕ) :
    ((List.range w).reverse.takeWhile (fun i => decide (x / 2 ^ i % 2 = 0))).length =
      w - bitLen (x % 2 ^ w) := by
  induction w with
  | zero => simp
  | succ w ih =>
    rw [List.range_succ, List.reverse_append, List.reverse_cons, List.reverse_nil, List.nil_append,
      List.singleton_append, List.takeWhile_cons]
    have hsplit : x % 2 ^ (w + 1) = (x / 2 ^ w % 2) * 2 ^ w + x % 2 ^ w := by
      have h1 : x % (2 ^ w * 2) = x % 2 ^ w + 2 ^ w * (x / 2 ^ w % 2) := Nat.mod_mul
      rw [pow_succ, h1]; ring
    have hrem : x % 2 ^ w < 2 ^ w := Nat.mod_lt _ (by positivity)
    have hbit : x / 2 ^ w % 2 = 0 ∨ x / 2 ^ w % 2 = 1 := by omega
    rcases hbit with h0 | h1
    · simp only [h0, decide_true, ↓reduceIte, List.length_cons, ih]
      rw [hsplit, h0, Nat.zero_mul, Nat.zero_add]
      have hle : bitLen (x % 2 ^ w) ≤ w := bitLen_le_of_lt hrem
      omega
    · simp only [h1, show decide (1 = 0) = false from rfl, Bool.false_eq_true, ↓reduceIte, List.length_nil]
      have hge : 2 ^ w ≤ x % 2 ^ (w + 1) := by rw [hsplit, h1, Nat.one_mul]; omega
      have hlt : x % 2 ^ (w + 1) < 2 ^ (w + 1) := Nat.mod_lt _ (by positivity)
      have hbl : bitLen (x % 2 ^ (w + 1)) = w + 1 := by
        have hnz : x % 2 ^ (w + 1) ≠ 0 := by have : 0 < 2 ^ w := Nat.two_pow_pos w; omega
        unfold bitLen
        rw [ite_not hnz]
        have hlo : w ≤ Nat.log2 (x % 2 ^ (w + 1)) := (Nat.le_log2 hnz).mpr hge
        have hhi : Nat.log2 (x % 2 ^ (w + 1)) < w + 1 := (Nat.log2_lt hnz).mpr hlt
        omega
      rw [hbl]; omega

open NV.PTX.Sem in
/-- `clz` is nvgpu-lean's `clz` of every integer width of PTX, of the register's bits of that width. -/
theorem clz_refines (width : Std.U32) (a : Std.U64) (hw : IntWidth width.val) :
    codegen.semantics.clz width a ⦃ r =>
      UInt64.ofNat r.val = Int.clz width.val (mask width.val (UInt64.ofNat a.val)) ⦄ := by
  apply WP.spec_mono (clz_spec width a hw.le_64)
  intro r hr
  apply UInt64.toNat_inj.mp
  rw [toNat_ofNat_val]
  unfold Int.clz
  have hm : (mask width.val (UInt64.ofNat a.val)).toNat = a.val % 2 ^ width.val := by
    rw [mask_toNat _ _ hw.le_64, toNat_ofNat_val]
  have hbit : ∀ i ∈ (List.range width.val).reverse,
      ((mask width.val (UInt64.ofNat a.val) >>> i.toUInt64) &&& 1 == 0) =
        decide (a.val % 2 ^ width.val / 2 ^ i % 2 = 0) := by
    intro i hi
    have hi64 : i < 64 := by have := List.mem_range.mp (List.mem_reverse.mp hi); have := hw.le_64; omega
    have hti : i.toUInt64.toNat = i := by rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
    rw [Bool.eq_iff_iff, beq_iff_eq, decide_eq_true_iff, ← UInt64.toNat_inj, UInt64.toNat_and, UInt64.toNat_shiftRight,
      hti, Nat.mod_eq_of_lt hi64, hm, Nat.shiftRight_eq_div_pow, UInt64.toNat_one, UInt64.toNat_zero, Nat.and_one_is_mod]
  have htw : (List.range width.val).reverse.takeWhile
      (fun i => (mask width.val (UInt64.ofNat a.val) >>> i.toUInt64) &&& 1 == 0) =
      (List.range width.val).reverse.takeWhile (fun i => decide (a.val % 2 ^ width.val / 2 ^ i % 2 = 0)) := by
    generalize (List.range width.val).reverse = l at hbit ⊢
    induction l with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.takeWhile_cons]
      have hx := hbit x (List.mem_cons_self ..)
      rw [hx]
      split_ifs with h
      · congr 1
        exact ih (fun i hi => hbit i (List.mem_cons_of_mem _ hi))
      · rfl
  rw [htw, takeWhile_leading_zeros, Nat.mod_mod, ← hr, Nat.toUInt64_eq, UInt64.toNat_ofNat',
    Nat.mod_eq_of_lt (by scalar_tac)]

/-! ## Tensor-core layouts, barriers and warp shuffles against `NV` -/

/-- `accumulator_place` is nvgpu-lean's `NV.Async.Wgmma.accPos` for every warpgroup warp, lane and accumulator slot. -/
theorem accumulator_place_refines (warp lane nth : Std.U32)
    (hw : warp.val < 4) (hl : lane.val < 32) (hn : nth.val < 128) :
    codegen.semantics.accumulator_place warp lane nth ⦃ p =>
      (p.1.val, p.2.val) = NV.Async.Wgmma.accPos warp.val lane.val nth.val ⦄ := by
  unfold codegen.semantics.accumulator_place NV.Async.Wgmma.accPos
  step*

/-- `fragment_place` is nvgpu-lean's 32-bit word layout `NV.Async.Wgmma.aPos .tf32` for every warp, lane and word. -/
theorem fragment_place_refines (warp lane nth : Std.U32)
    (hw : warp.val < 4) (hl : lane.val < 32) (hn : nth.val < 4) :
    codegen.semantics.fragment_place warp lane nth ⦃ p =>
      (p.1.val, p.2.val) = NV.Async.Wgmma.aPos .tf32 warp.val lane.val nth.val ⦄ := by
  unfold codegen.semantics.fragment_place NV.Async.Wgmma.aPos
  have hbits : NV.Async.Wgmma.InType.bits .tf32 = 32 := rfl
  rw [hbits]
  step*

/-- The start row resolved by NV.Async.Tcgen05.moveReq, including
addresses relative to the issuing warp. -/
theorem transfer_first_refines (warp row : Std.U32) :
    codegen.semantics.transfer_first warp row ⦃ r =>
      r.val = if row.val < 32 then (NV.Async.Tcgen05.warpLanes warp.val).1 + row.val else row.val ⦄ := by
  unfold codegen.semantics.transfer_first NV.Async.Tcgen05.warpLanes
  by_cases h : row.val < 32
  · rw [ite_is (show row < 32#u32 by scalar_tac), ite_is h]
    step*
  · rw [ite_not (show ¬ row < 32#u32 by scalar_tac), WP.spec_ok, ite_not h]

/-- Word positions for every thread and register of the supported load/store shapes. -/
theorem transfer_offset_refines (half : Bool) (lane nth : Std.U32)
    (hl : lane.val < 32) (hn : nth.val < 128) :
    codegen.semantics.transfer_offset half lane nth ⦃ p =>
      (p.1.val, p.2.val) = NV.Async.Tcgen05.Shape.pos
        (if half then .s16x256b else .s32x32b) 0 lane.val nth.val 0 0 ⦄ := by
  cases half <;> simp only [codegen.semantics.transfer_offset, Bool.false_eq_true, ↓reduceIte,
    NV.Async.Tcgen05.Shape.pos, Nat.zero_add, WP.spec_ok]
  step*

/-- `product_lane` is nvgpu-lean's `NV.Async.Tcgen05.rowLane` for every `tcgen05` product of 64 or 128 rows. -/
theorem product_lane_refines (rows first row : Std.U32)
    (hrows : rows.val = 64 ∨ rows.val = 128) (hfirst : first.val < 128) (hrow : row.val < rows.val) :
    codegen.semantics.product_lane rows first row ⦃ r =>
      r.val = NV.Async.Tcgen05.rowLane rows.val first.val row.val ⦄ := by
  unfold codegen.semantics.product_lane NV.Async.Tcgen05.rowLane
  rcases hrows with h64 | h128
  · rw [ite_is (show rows = 64#u32 by scalar_tac), h64]
    simp only [show (64 == 128) = false from rfl, Bool.false_eq_true, ↓reduceIte]
    step*
  · rw [ite_not (show ¬ rows = 64#u32 by scalar_tac), h128]
    simp only [beq_self_eq_true, ↓reduceIte]
    step*

private theorem u32_shl16_spec : (1#u32 <<< 16#i32) ⦃ i => i.val = 2 ^ 16 ⦄ := by
  apply WP.spec_mono (U32.ShiftLeft_IScalar_spec 1#u32 16#i32 (by decide) (by decide))
  intro i ⟨hi, _⟩
  rw [hi, show (1#u32 : Std.U32).val = 1 from rfl, show (16#i32 : Std.I32).toNat = 16 from rfl, Nat.one_shiftLeft]
  exact Nat.mod_eq_of_lt (by simp only [U32.size, U32.numBits, UScalarTy.numBits]; norm_num)

/-- `tmem_lane` is nvgpu-lean's `NV.Async.Tcgen05.laneOf` for every 32-bit TMEM address. -/
theorem tmem_lane_refines (at_ : Std.U32) :
    codegen.semantics.tmem_lane at_ ⦃ r => r.val = NV.Async.Tcgen05.laneOf at_.val ⦄ := by
  unfold codegen.semantics.tmem_lane NV.Async.Tcgen05.laneOf
  apply WP.spec_bind u32_shl16_spec
  intro i hi
  obtain ⟨q, hd, hq⟩ := UScalar.div_spec at_ (by rw [hi]; positivity)
  rw [hd, WP.spec_ok, hq, hi, Nat.shiftRight_eq_div_pow]
  have hlt : at_.val / 2 ^ 16 < 2 ^ 16 := by
    have : at_.val < 2 ^ 32 := by scalar_tac
    omega
  exact (Nat.mod_eq_of_lt hlt).symm

/-- `tmem_column` is nvgpu-lean's `NV.Async.Tcgen05.colOf` for every 32-bit TMEM address. -/
theorem tmem_column_refines (at_ : Std.U32) :
    codegen.semantics.tmem_column at_ ⦃ r => r.val = NV.Async.Tcgen05.colOf at_.val ⦄ := by
  unfold codegen.semantics.tmem_column NV.Async.Tcgen05.colOf
  apply WP.spec_bind u32_shl16_spec
  intro i hi
  apply WP.spec_mono (U32.rem_spec at_ (by rw [hi]; positivity))
  intro r hr
  rw [hr, hi]

/-- `row_scale` gives the exact `(lane, col)` coordinates and `NV.Async.Tcgen05.sfaByte`. -/
theorem row_scale_refines (first row : Std.U32)
    (hfirst : NV.Async.Tcgen05.laneOf first.val < 128 ∧ NV.Async.Tcgen05.colOf first.val < 512)
    (hrow : row.val < 128) :
    codegen.semantics.row_scale first row ⦃ p =>
      p.1.val = NV.Async.Tcgen05.laneOf first.val + row.val ∧
      p.2.val = NV.Async.Tcgen05.colOf first.val + row.val / 32 ∧
      NV.Async.Tcgen05.byteAt p.1.val p.2.val = NV.Async.Tcgen05.sfaByte first.val row.val ⦄ := by
  unfold codegen.semantics.row_scale NV.Async.Tcgen05.sfaByte
  apply WP.spec_bind (tmem_lane_refines first)
  intro l hl
  apply WP.spec_bind (UScalar.add_spec (x := l) (y := row) (by rw [hl]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro l1 hl1
  apply WP.spec_bind (tmem_column_refines first)
  intro c hc
  obtain ⟨q, hd, hq⟩ := UScalar.div_spec row (by decide : (32#u32 : Std.U32).val ≠ 0)
  rw [hd]; simp only [bind_ok]
  have h32 : (32#u32 : Std.U32).val = 32 := rfl
  apply WP.spec_bind (UScalar.add_spec (x := c) (y := q) (by rw [hc, hq, h32]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro c1 hc1
  rw [WP.spec_ok, hl1, hl, hc1, hc, hq, h32]
  exact ⟨rfl, rfl, rfl⟩

/-- `column_scale` gives the exact `(lane, col)` coordinates and `NV.Async.Tcgen05.sfbByte`. -/
theorem column_scale_refines (first row column : Std.U32)
    (hfirst : NV.Async.Tcgen05.laneOf first.val < 128 ∧ NV.Async.Tcgen05.colOf first.val < 512)
    (hrow : row.val < 128) (hcol : column.val < 512) :
    codegen.semantics.column_scale first row column ⦃ p =>
      p.1.val = NV.Async.Tcgen05.laneOf first.val + 32 * (row.val / 32) + column.val % 32 ∧
      p.2.val = NV.Async.Tcgen05.colOf first.val + column.val / 32 ∧
      NV.Async.Tcgen05.byteAt p.1.val p.2.val = NV.Async.Tcgen05.sfbByte first.val row.val column.val ⦄ := by
  unfold codegen.semantics.column_scale NV.Async.Tcgen05.sfbByte
  apply WP.spec_bind (tmem_lane_refines first)
  intro l hl
  obtain ⟨qr, hdr, hqr⟩ := UScalar.div_spec row (by decide : (32#u32 : Std.U32).val ≠ 0)
  rw [hdr]; simp only [bind_ok]
  have h32 : (32#u32 : Std.U32).val = 32 := rfl
  apply WP.spec_bind (UScalar.mul_spec (x := 32#u32) (y := qr) (by rw [hqr, h32]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro m hm
  apply WP.spec_bind (UScalar.add_spec (x := l) (y := m) (by rw [hl, hm, hqr, h32]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro lm hlm
  apply WP.spec_bind (U32.rem_spec column (by decide : (32#u32 : Std.U32).val ≠ 0))
  intro cr hcr
  apply WP.spec_bind (UScalar.add_spec (x := lm) (y := cr) (by rw [hlm, hl, hm, hqr, hcr, h32]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro lout hlout
  apply WP.spec_bind (tmem_column_refines first)
  intro c hc
  obtain ⟨qc, hdc, hqc⟩ := UScalar.div_spec column (by decide : (32#u32 : Std.U32).val ≠ 0)
  rw [hdc]; simp only [bind_ok]
  apply WP.spec_bind (UScalar.add_spec (x := c) (y := qc) (by rw [hc, hqc, h32]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro cout hcout
  rw [WP.spec_ok, hlout, hlm, hl, hm, hqr, hcr, hcout, hc, hqc, h32]
  exact ⟨rfl, rfl, rfl⟩

/-- `rime_ptx`'s extracted `SwizzleMode` as nvgpu-lean's `NV.Async.Swizzle`. -/
def nvSwizzlePtx : rime_ptx.rime_cute.swizzle.SwizzleMode → NV.Async.Swizzle
  | .None => .none
  | .B32 => .b32
  | .B64 => .b64
  | .B128 => .b128

/-- `SwizzleMode.apply` on a `u32` agrees with `(nvSwizzlePtx mode).apply`. -/
private theorem swizzle_mode_apply_u32 (mode : rime_ptx.rime_cute.swizzle.SwizzleMode) (x : Std.U32) :
    rime_ptx.rime_cute.swizzle.SwizzleMode.apply mode x ⦃ y =>
      y.val = (nvSwizzlePtx mode).apply x.val ⦄ := by
  have hx32 : x.val < 2 ^ 32 := by scalar_tac
  have hx64 : (UScalar.cast .U64 x).val = x.val := by
    rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (by simp only [UScalarTy.numBits]; omega)
  unfold rime_ptx.rime_cute.swizzle.SwizzleMode.apply rime_ptx.rime_cute.swizzle.SwizzleMode.swizzle
    rime_ptx.rime_cute.swizzle.Swizzle.apply rime_ptx.rime_cute.swizzle.Swizzle.apply_u64
  cases mode
  · simp only [nvSwizzlePtx, NV.Async.Swizzle.apply, rime_ptx.rime_cute.swizzle.Swizzle.NONE, bind_ok, lift, ↓reduceIte, WP.spec_ok]
    rw [UScalar.cast_val_eq, hx64]; exact Nat.mod_eq_of_lt (by simp only [UScalarTy.numBits]; exact hx32)
  · simp only [nvSwizzlePtx, NV.Async.Swizzle.apply, rime_ptx.rime_cute.swizzle.Swizzle.B32, bind_ok, lift, show (1#u8 = 0#u8) ↔ False by decide, ↓reduceIte]
    step as ⟨i, hi⟩; step as ⟨mask, hmask⟩; step as ⟨i1, hi1⟩; step as ⟨i2, hi2⟩; step as ⟨i3, hi3⟩
    rw [UScalar.cast_val_eq, UScalar.val_xor, hx64]
    have hhi : ((i2 &&& mask).val) = (x.val >>> 7) &&& 1 := by
      rw [UScalar.val_and, hi2, hx64, hmask, hi, hi1]; simp [U64.size, U64.numBits, UScalarTy.numBits]
    have h3 : i3.val = ((x.val >>> 7) &&& 1) <<< 4 := by
      rw [hi3, hhi]; apply Nat.mod_eq_of_lt
      have : (x.val >>> 7) &&& 1 ≤ 1 := Nat.and_le_right
      rw [Nat.shiftLeft_eq]; simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega
    rw [h3]; apply Nat.mod_eq_of_lt
    have h1 : (((x.val >>> 7) &&& 1) <<< 4) < 2 ^ 32 := by
      rw [Nat.shiftLeft_eq]; have : (x.val >>> 7) &&& 1 ≤ 1 := Nat.and_le_right; omega
    simpa [UScalarTy.numBits] using Nat.xor_lt_two_pow hx32 h1
  · simp only [nvSwizzlePtx, NV.Async.Swizzle.apply, rime_ptx.rime_cute.swizzle.Swizzle.B64, bind_ok, lift, show (2#u8 = 0#u8) ↔ False by decide, ↓reduceIte]
    step as ⟨i, hi⟩; step as ⟨mask, hmask⟩; step as ⟨i1, hi1⟩; step as ⟨i2, hi2⟩; step as ⟨i3, hi3⟩
    rw [UScalar.cast_val_eq, UScalar.val_xor, hx64]
    have hhi : ((i2 &&& mask).val) = (x.val >>> 7) &&& 3 := by
      rw [UScalar.val_and, hi2, hx64, hmask, hi, hi1]; simp [U64.size, U64.numBits, UScalarTy.numBits]
    have h3 : i3.val = ((x.val >>> 7) &&& 3) <<< 4 := by
      rw [hi3, hhi]; apply Nat.mod_eq_of_lt
      have : (x.val >>> 7) &&& 3 ≤ 3 := Nat.and_le_right
      rw [Nat.shiftLeft_eq]; simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega
    rw [h3]; apply Nat.mod_eq_of_lt
    have h1 : (((x.val >>> 7) &&& 3) <<< 4) < 2 ^ 32 := by
      rw [Nat.shiftLeft_eq]; have : (x.val >>> 7) &&& 3 ≤ 3 := Nat.and_le_right; omega
    simpa [UScalarTy.numBits] using Nat.xor_lt_two_pow hx32 h1
  · simp only [nvSwizzlePtx, NV.Async.Swizzle.apply, rime_ptx.rime_cute.swizzle.Swizzle.B128, bind_ok, lift, show (3#u8 = 0#u8) ↔ False by decide, ↓reduceIte]
    step as ⟨i, hi⟩; step as ⟨mask, hmask⟩; step as ⟨i1, hi1⟩; step as ⟨i2, hi2⟩; step as ⟨i3, hi3⟩
    rw [UScalar.cast_val_eq, UScalar.val_xor, hx64]
    have hhi : ((i2 &&& mask).val) = (x.val >>> 7) &&& 7 := by
      rw [UScalar.val_and, hi2, hx64, hmask, hi, hi1]; simp [U64.size, U64.numBits, UScalarTy.numBits]
    have h3 : i3.val = ((x.val >>> 7) &&& 7) <<< 4 := by
      rw [hi3, hhi]; apply Nat.mod_eq_of_lt
      have : (x.val >>> 7) &&& 7 ≤ 7 := Nat.and_le_right
      rw [Nat.shiftLeft_eq]; simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega
    rw [h3]; apply Nat.mod_eq_of_lt
    have h1 : (((x.val >>> 7) &&& 7) <<< 4) < 2 ^ 32 := by
      rw [Nat.shiftLeft_eq]; have : (x.val >>> 7) &&& 7 ≤ 7 := Nat.and_le_right; omega
    simpa [UScalarTy.numBits] using Nat.xor_lt_two_pow hx32 h1

private theorem swizzle_apply_ge_mul128 (mode : rime_ptx.rime_cute.swizzle.SwizzleMode) (x m : ℕ) (hm : 128 * m ≤ x) :
    128 * m ≤ (nvSwizzlePtx mode).apply x := by
  have hdiv : ((nvSwizzlePtx mode).apply x) / 128 = x / 128 := by
    cases mode <;> simp only [nvSwizzlePtx, NV.Async.Swizzle.apply]
    all_goals
      apply Nat.eq_of_testBit_eq
      intro i
      rw [show (128 : Nat) = 2 ^ 7 from rfl, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow]
      show (x ^^^ (((x >>> 7) &&& _) <<< 4)).testBit (i + 7) = x.testBit (i + 7)
      rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
      have hge4 : 4 ≤ i + 7 := by omega
      simp only [hge4, decide_true, Bool.true_and, Nat.testBit_and]
      have hzero : ∀ c < 8, Nat.testBit c (i + 7 - 4) = false := by
        intro c hc
        apply Nat.testBit_lt_two_pow
        have : 2 ^ 3 ≤ 2 ^ (i + 7 - 4) := Nat.pow_le_pow_right (by norm_num) (by omega)
        omega
      first
      | rw [hzero 1 (by decide), Bool.and_false, Bool.xor_false]
      | rw [hzero 3 (by decide), Bool.and_false, Bool.xor_false]
      | rw [hzero 7 (by decide), Bool.and_false, Bool.xor_false]
  have := Nat.div_mul_le_self ((nvSwizzlePtx mode).apply x) 128
  rw [hdiv] at this
  have : m ≤ x / 128 := (Nat.le_div_iff_mul_le (by decide)).mpr (by omega)
  omega

private theorem swizzle_b128_atom32b_apply_u32 (x : Std.U32) :
    rime_ptx.rime_cute.swizzle.Swizzle.apply rime_ptx.rime_cute.swizzle.Swizzle.B128_ATOM32B x ⦃ y =>
      y.val = NV.Async.Swizzle.b128Atom32.apply x.val ⦄ := by
  have hx32 : x.val < 2 ^ 32 := by scalar_tac
  have hx64 : (UScalar.cast .U64 x).val = x.val := by
    rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (by simp only [UScalarTy.numBits]; omega)
  unfold rime_ptx.rime_cute.swizzle.Swizzle.apply rime_ptx.rime_cute.swizzle.Swizzle.apply_u64
    rime_ptx.rime_cute.swizzle.Swizzle.B128_ATOM32B
  simp only [NV.Async.Swizzle.apply, bind_ok, lift, show (2#u8 = 0#u8) ↔ False by decide, ↓reduceIte]
  step as ⟨i, hi⟩; step as ⟨mask, hmask⟩; step as ⟨i1, hi1⟩; step as ⟨i2, hi2⟩; step as ⟨i3, hi3⟩
  rw [UScalar.cast_val_eq, UScalar.val_xor, hx64]
  have hhi : ((i2 &&& mask).val) = (x.val >>> 7) &&& 3 := by
    rw [UScalar.val_and, hi2, hx64, hmask, hi, hi1]; simp [U64.size, U64.numBits, UScalarTy.numBits]
  have h3 : i3.val = ((x.val >>> 7) &&& 3) <<< 5 := by
    rw [hi3, hhi]; apply Nat.mod_eq_of_lt
    have : (x.val >>> 7) &&& 3 ≤ 3 := Nat.and_le_right
    rw [Nat.shiftLeft_eq]; simp only [U64.size, U64.numBits, UScalarTy.numBits]; omega
  rw [h3]; apply Nat.mod_eq_of_lt
  have h1 : (((x.val >>> 7) &&& 3) <<< 5) < 2 ^ 32 := by
    rw [Nat.shiftLeft_eq]; have : (x.val >>> 7) &&& 3 ≤ 3 := Nat.and_le_right; omega
  simpa [UScalarTy.numBits] using Nat.xor_lt_two_pow hx32 h1

private theorem swizzle_b128_atom32b_ge_mul128 (x m : ℕ) (hm : 128 * m ≤ x) :
    128 * m ≤ NV.Async.Swizzle.b128Atom32.apply x := by
  have hdiv : (NV.Async.Swizzle.b128Atom32.apply x) / 128 = x / 128 := by
    simp only [NV.Async.Swizzle.apply]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [show (128 : Nat) = 2 ^ 7 from rfl, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow]
    show (x ^^^ (((x >>> 7) &&& 3) <<< 5)).testBit (i + 7) = x.testBit (i + 7)
    rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
    have hge5 : 5 ≤ i + 7 := by omega
    simp only [hge5, decide_true, Bool.true_and, Nat.testBit_and]
    have hzero : Nat.testBit 3 (i + 7 - 5) = false := by
      apply Nat.testBit_lt_two_pow
      have : 2 ^ 2 ≤ 2 ^ (i + 7 - 5) := Nat.pow_le_pow_right (by norm_num) (by omega)
      omega
    rw [hzero, Bool.and_false, Bool.xor_false]
  have := Nat.div_mul_le_self (NV.Async.Swizzle.b128Atom32.apply x) 128
  rw [hdiv] at this
  have : m ≤ x / 128 := (Nat.le_div_iff_mul_le (by decide)).mpr (by omega)
  omega

private theorem swizzle_mode_span_ok (sw : rime_ptx.rime_cute.swizzle.SwizzleMode) :
    rime_ptx.rime_cute.swizzle.SwizzleMode.span sw ⦃ _ => True ⦄ := by
  cases sw <;> simp [rime_ptx.rime_cute.swizzle.SwizzleMode.span,
    rime_ptx.rime_cute.swizzle.SwizzleMode.bytes, WP.spec_ok]

/-- Rime's `Matrix` as nvgpu-lean's `NV.Async.Wgmma.Desc`. -/
def nvMatrix (m : codegen.semantics.Matrix) : NV.Async.Wgmma.Desc :=
  { start := m.start.val, lbo := m.leading.val, sbo := m.stride.val,
    baseOffset := m.first_line.val,
    swizzle := if m.atom32b then .b128Atom32 else nvSwizzlePtx m.swizzle }

private theorem operand_address_tail (sw : rime_ptx.rime_cute.swizzle.SwizzleMode)
    (start first_line before at_ : Std.U32)
    (hbef : before.val = 128 * ((8 - first_line.val % 8) % 8))
    (hfit : start.val + at_.val + 896 < 2 ^ 32) :
    (do
      let i3 ← start + at_
      let i4 ← i3 + before
      let i5 ← rime_ptx.rime_cute.swizzle.SwizzleMode.apply sw i4
      i5 - before) ⦃ r =>
      let shift := 128 * ((8 - first_line.val % 8) % 8)
      r.val = (nvSwizzlePtx sw).apply (start.val + at_.val + shift) - shift ⦄ := by
  have hbef_le : before.val ≤ 896 := by rw [hbef]; omega
  step as ⟨i3, hi3⟩
  step as ⟨i4, hi4⟩
  apply WP.spec_bind (swizzle_mode_apply_u32 sw i4)
  intro i5 hi5
  have hge : before.val ≤ i5.val := by
    rw [hi5, hbef]
    exact swizzle_apply_ge_mul128 sw i4.val _ (by omega)
  apply WP.spec_mono (UScalar.sub_spec (x := i5) (y := before) hge)
  intro r hr
  simp only [hr.1, hi5, hi4, hi3, hbef]

private theorem operand_address_b128_atom32b_tail
    (start first_line before at_ : Std.U32)
    (hbef : before.val = 128 * ((8 - first_line.val % 8) % 8))
    (hfit : start.val + at_.val + 896 < 2 ^ 32) :
    (do
      let i13 ← start + at_
      let i14 ← i13 + before
      let i15 ← rime_ptx.rime_cute.swizzle.Swizzle.apply rime_ptx.rime_cute.swizzle.Swizzle.B128_ATOM32B i14
      i15 - before) ⦃ r =>
      r.val = NV.Async.Swizzle.b128Atom32.apply
        (start.val + at_.val + 128 * ((8 - first_line.val % 8) % 8)) -
        128 * ((8 - first_line.val % 8) % 8) ⦄ := by
  have hbef_le : before.val ≤ 896 := by rw [hbef]; omega
  have hmax : UScalar.max .U32 = 2 ^ 32 - 1 := by simp [U32.max, U32.numBits]
  apply WP.spec_bind (UScalar.add_spec (x := start) (y := at_) (by rw [hmax]; omega))
  intro i13 hi13
  apply WP.spec_bind (UScalar.add_spec (x := i13) (y := before) (by rw [hmax, hi13]; omega))
  intro i14 hi14
  apply WP.spec_bind (swizzle_b128_atom32b_apply_u32 i14)
  intro i15 hi15
  have hge : before.val ≤ i15.val := by
    rw [hi15, hbef]
    exact swizzle_b128_atom32b_ge_mul128 i14.val _ (by omega)
  apply WP.spec_mono (UScalar.sub_spec (x := i15) (y := before) hge)
  intro r hr
  rw [hr.1, hi15, hi14, hi13, hbef]

private theorem u32_two_dim_spec (a d1 m1 s1 b d2 m2 s2 : Std.U32)
    (ha : a.val < 1024) (hb : b.val < 1024) (hd1 : 0 < d1.val) (hd2 : 0 < d2.val)
    (hm1 : m1.val ≤ 128) (hm2 : m2.val ≤ 128) (hs1 : s1.val < 2 ^ 20) (hs2 : s2.val < 2 ^ 20) :
    (do let i ← a % d1; let i1 ← i * m1; let i2 ← a / d1; let i3 ← i2 * s1; let i4 ← i1 + i3
        let i5 ← b % d2; let i6 ← i5 * m2; let i7 ← i4 + i6; let i8 ← b / d2; let i9 ← i8 * s2; i7 + i9)
    ⦃ r => r.val = a.val % d1.val * m1.val + a.val / d1.val * s1.val + b.val % d2.val * m2.val + b.val / d2.val * s2.val ⦄ := by
  have hmax : UScalar.max .U32 = 2 ^ 32 - 1 := by simp [U32.max, U32.numBits]
  apply WP.spec_bind (U32.rem_spec a (by omega)); intro i hi
  have hi_le : i.val ≤ 1023 := by rw [hi]; have := Nat.mod_le a.val d1.val; omega
  have hi1_bd : i.val * m1.val ≤ 1023 * 128 := Nat.mul_le_mul hi_le hm1
  apply WP.spec_bind (UScalar.mul_spec (x := i) (y := m1) (by omega)); intro i1 hi1
  apply WP.spec_bind (U32.div_spec a (by omega)); intro i2 hi2
  have hi2_le : i2.val ≤ 1023 := by rw [hi2]; have := Nat.div_le_self a.val d1.val; omega
  have hi3_bd : i2.val * s1.val ≤ 1023 * 2 ^ 20 := Nat.mul_le_mul hi2_le (by omega)
  apply WP.spec_bind (UScalar.mul_spec (x := i2) (y := s1) (by omega)); intro i3 hi3
  apply WP.spec_bind (UScalar.add_spec (x := i1) (y := i3) (by rw [hi1, hi3]; omega)); intro i4 hi4
  apply WP.spec_bind (U32.rem_spec b (by omega)); intro i5 hi5
  have hi5_le : i5.val ≤ 1023 := by rw [hi5]; have := Nat.mod_le b.val d2.val; omega
  have hi6_bd : i5.val * m2.val ≤ 1023 * 128 := Nat.mul_le_mul hi5_le hm2
  apply WP.spec_bind (UScalar.mul_spec (x := i5) (y := m2) (by omega)); intro i6 hi6
  apply WP.spec_bind (UScalar.add_spec (x := i4) (y := i6) (by rw [hi4, hi1, hi3, hi6]; omega)); intro i7 hi7
  apply WP.spec_bind (U32.div_spec b (by omega)); intro i8 hi8
  have hi8_le : i8.val ≤ 1023 := by rw [hi8]; have := Nat.div_le_self b.val d2.val; omega
  have hi9_bd : i8.val * s2.val ≤ 1023 * 2 ^ 20 := Nat.mul_le_mul hi8_le (by omega)
  apply WP.spec_bind (UScalar.mul_spec (x := i8) (y := s2) (by omega)); intro i9 hi9
  apply WP.spec_mono (UScalar.add_spec (x := i7) (y := i9) (by rw [hi7, hi4, hi1, hi3, hi6, hi9]; omega))
  intro r hr; rw [hr, hi7, hi4, hi1, hi3, hi6, hi9, hi, hi2, hi5, hi8]

private theorem u32_two_dim_then {α : Type} (a d1 m1 s1 b d2 m2 s2 : Std.U32)
    (k : Std.U32 → Result α) (Q : α → Prop)
    (ha : a.val < 1024) (hb : b.val < 1024) (hd1 : 0 < d1.val) (hd2 : 0 < d2.val)
    (hm1 : m1.val ≤ 128) (hm2 : m2.val ≤ 128) (hs1 : s1.val < 2 ^ 20) (hs2 : s2.val < 2 ^ 20)
    (hk : ∀ r : Std.U32,
      r.val = a.val % d1.val * m1.val + a.val / d1.val * s1.val + b.val % d2.val * m2.val + b.val / d2.val * s2.val →
      k r ⦃ Q ⦄) :
    (do let i ← a % d1; let i1 ← i * m1; let i2 ← a / d1; let i3 ← i2 * s1; let i4 ← i1 + i3
        let i5 ← b % d2; let i6 ← i5 * m2; let i7 ← i4 + i6; let i8 ← b / d2; let i9 ← i8 * s2
        let r ← i7 + i9; k r) ⦃ Q ⦄ := by
  have hmax : UScalar.max .U32 = 2 ^ 32 - 1 := by simp [U32.max, U32.numBits]
  apply WP.spec_bind (U32.rem_spec a (by omega)); intro i hi
  have hi_le : i.val ≤ 1023 := by rw [hi]; have := Nat.mod_le a.val d1.val; omega
  have hi1_bd : i.val * m1.val ≤ 1023 * 128 := Nat.mul_le_mul hi_le hm1
  apply WP.spec_bind (UScalar.mul_spec (x := i) (y := m1) (by omega)); intro i1 hi1
  apply WP.spec_bind (U32.div_spec a (by omega)); intro i2 hi2
  have hi2_le : i2.val ≤ 1023 := by rw [hi2]; have := Nat.div_le_self a.val d1.val; omega
  have hi3_bd : i2.val * s1.val ≤ 1023 * 2 ^ 20 := Nat.mul_le_mul hi2_le (by omega)
  apply WP.spec_bind (UScalar.mul_spec (x := i2) (y := s1) (by omega)); intro i3 hi3
  apply WP.spec_bind (UScalar.add_spec (x := i1) (y := i3) (by rw [hi1, hi3]; omega)); intro i4 hi4
  apply WP.spec_bind (U32.rem_spec b (by omega)); intro i5 hi5
  have hi5_le : i5.val ≤ 1023 := by rw [hi5]; have := Nat.mod_le b.val d2.val; omega
  have hi6_bd : i5.val * m2.val ≤ 1023 * 128 := Nat.mul_le_mul hi5_le hm2
  apply WP.spec_bind (UScalar.mul_spec (x := i5) (y := m2) (by omega)); intro i6 hi6
  apply WP.spec_bind (UScalar.add_spec (x := i4) (y := i6) (by rw [hi4, hi1, hi3, hi6]; omega)); intro i7 hi7
  apply WP.spec_bind (U32.div_spec b (by omega)); intro i8 hi8
  have hi8_le : i8.val ≤ 1023 := by rw [hi8]; have := Nat.div_le_self b.val d2.val; omega
  have hi9_bd : i8.val * s2.val ≤ 1023 * 2 ^ 20 := Nat.mul_le_mul hi8_le (by omega)
  apply WP.spec_bind (UScalar.mul_spec (x := i8) (y := s2) (by omega)); intro i9 hi9
  apply WP.spec_bind (UScalar.add_spec (x := i7) (y := i9) (by rw [hi7, hi4, hi1, hi3, hi6, hi9]; omega))
  intro r hr
  exact hk r (by rw [hr, hi7, hi4, hi1, hi3, hi6, hi9, hi, hi2, hi5, hi8])

private theorem u32_k_swizzled_spec (a m1 s1 b m2 : Std.U32)
    (ha : a.val < 1024) (hb : b.val < 1024) (hm1 : m1.val ≤ 128) (hm2 : m2.val ≤ 128) (hs1 : s1.val < 2 ^ 20) :
    (do let i ← a % 8#u32; let i1 ← i * m1; let i2 ← a / 8#u32; let i3 ← i2 * s1; let i4 ← i1 + i3
        let i5 ← b * m2; i4 + i5)
    ⦃ r => r.val = a.val % 8 * m1.val + a.val / 8 * s1.val + b.val * m2.val ⦄ := by
  have hmax : UScalar.max .U32 = 2 ^ 32 - 1 := by simp [U32.max, U32.numBits]
  have h8 : (8#u32 : Std.U32).val = 8 := rfl
  apply WP.spec_bind (U32.rem_spec a (by rw [h8]; omega)); intro i hi
  have hi_le : i.val ≤ 7 := by rw [hi, h8]; omega
  have hi1_bd : i.val * m1.val ≤ 7 * 128 := Nat.mul_le_mul hi_le hm1
  apply WP.spec_bind (UScalar.mul_spec (x := i) (y := m1) (by omega)); intro i1 hi1
  apply WP.spec_bind (U32.div_spec a (by rw [h8]; omega)); intro i2 hi2
  have hi2_le : i2.val ≤ 127 := by rw [hi2, h8]; omega
  have hi3_bd : i2.val * s1.val ≤ 127 * 2 ^ 20 := Nat.mul_le_mul hi2_le (by omega)
  apply WP.spec_bind (UScalar.mul_spec (x := i2) (y := s1) (by omega)); intro i3 hi3
  apply WP.spec_bind (UScalar.add_spec (x := i1) (y := i3) (by rw [hi1, hi3]; omega)); intro i4 hi4
  have hi5_bd : b.val * m2.val ≤ 1023 * 128 := Nat.mul_le_mul (by omega) hm2
  apply WP.spec_bind (UScalar.mul_spec (x := b) (y := m2) (by omega)); intro i5 hi5
  apply WP.spec_mono (UScalar.add_spec (x := i4) (y := i5) (by rw [hi4, hi1, hi3, hi5]; omega))
  intro r hr; rw [hr, hi4, hi1, hi3, hi5, hi, hi2, h8]

/-- `operand_address` (standard descriptor mode `abs_lbo = false`, covering both `atom32b = false`
in K/MN-major and `atom32b = true` in MN-major `B128_ATOM32B`) is nvgpu-lean's
`NV.Async.Wgmma.Desc.addrOf` for every 1-, 2- or 4-byte `wgmma`/`tcgen05` element type and every swizzle mode. -/
theorem operand_address_refines (of : codegen.semantics.Matrix) (t : NV.Async.Wgmma.InType)
    (bytes : Std.U32) (by_row : Bool) (row k : Std.U32)
    (habs : of.abs_lbo = false) (hatom : of.atom32b = true → by_row = false)
    (hbits : t.bits = 8 ∨ t.bits = 16 ∨ t.bits = 32)
    (hbytes : bytes.val = t.bits / 8)
    (hstart : of.start.val < 2 ^ 20) (hlead : of.leading.val < 2 ^ 20) (hstride : of.stride.val < 2 ^ 20)
    (hrow : row.val < 1024) (hk : k.val < 1024) :
    codegen.semantics.operand_address of bytes by_row row k ⦃ r =>
      r.val = (nvMatrix of).addrOf t by_row row.val k.val ⦄ := by
  have hesz : bytes.val = 1 ∨ bytes.val = 2 ∨ bytes.val = 4 := by rcases hbits with h | h | h <;> omega
  have hbytes_pos : 0 < bytes.val := by rcases hesz with h | h | h <;> omega
  have hbytes_le : bytes.val ≤ 4 := by rcases hesz with h | h | h <;> omega
  rcases of with ⟨start, leading, stride, first_line, swizzle, abs_lbo, atom32b⟩
  subst habs
  dsimp only at hstart hlead hstride hatom
  have h_rs : row.val * stride.val < 2 ^ 30 := by simpa [show (1024 : Nat) * 2 ^ 20 = 2 ^ 30 by decide] using Nat.mul_lt_mul'' hrow hstride
  have h_rl : row.val * leading.val < 2 ^ 30 := by simpa [show (1024 : Nat) * 2 ^ 20 = 2 ^ 30 by decide] using Nat.mul_lt_mul'' hrow hlead
  have h_ks : k.val * stride.val < 2 ^ 30 := by simpa [show (1024 : Nat) * 2 ^ 20 = 2 ^ 30 by decide] using Nat.mul_lt_mul'' hk hstride
  have h_kl : k.val * leading.val < 2 ^ 30 := by simpa [show (1024 : Nat) * 2 ^ 20 = 2 ^ 30 by decide] using Nat.mul_lt_mul'' hk hlead
  have h_r8s : row.val / 8 * stride.val ≤ row.val * stride.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
  have h_k8s : k.val / 8 * stride.val ≤ k.val * stride.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
  have h_k8l : k.val / 8 * leading.val ≤ k.val * leading.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
  have h_kb : k.val * bytes.val < 4096 := by rcases hesz with h | h | h <;> (rw [h]; omega)
  have h_rb : row.val * bytes.val < 4096 := by rcases hesz with h | h | h <;> (rw [h]; omega)
  cases atom32b
  case true =>
    have hbr : by_row = false := hatom rfl
    subst hbr
    unfold codegen.semantics.operand_address NV.Async.Wgmma.Desc.addrOf nvMatrix
    dsimp only
    apply WP.spec_bind (swizzle_mode_span_ok swizzle); intro _ _
    apply WP.spec_bind (U32.div_spec (x := 16#u32) (y := bytes) (by omega)); intro _ _
    step as ⟨i_fl, hi_fl⟩
    step as ⟨i_fl1, hi_fl1⟩
    step as ⟨i_fl2, hi_fl2⟩
    step as ⟨before, hbefore⟩
    have hbef : before.val = 128 * ((8 - first_line.val % 8) % 8) := by omega
    have hbef_le : before.val ≤ 896 := by rw [hbef]; omega
    simp only [Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_bind (U32.div_spec (x := 128#u32) (y := bytes) (by omega)); intro inl hinl
    have hinlv : inl.val = 128 / bytes.val := hinl
    have hinl_pos : 0 < inl.val := by rw [hinlv]; rcases hesz with h | h | h <;> rw [h] <;> decide
    apply u32_two_dim_then row inl bytes leading k 4#u32 128#u32 stride _ _ hrow hk hinl_pos (by decide) (by omega) (by decide) hlead hstride
    intro at_ hat
    change at_.val = row.val % inl.val * bytes.val + row.val / inl.val * leading.val + k.val % 4 * 128 + k.val / 4 * stride.val at hat
    have h_mod : row.val % inl.val * bytes.val ≤ row.val * bytes.val := Nat.mul_le_mul_right _ (Nat.mod_le _ _)
    have h_div : row.val / inl.val * leading.val ≤ row.val * leading.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
    have h_k4s : k.val / 4 * stride.val ≤ k.val * stride.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
    apply WP.spec_mono (operand_address_b128_atom32b_tail start first_line before at_ hbef (by omega))
    intro r hr
    rw [hr]
    simp only [NV.Async.Swizzle.span,
      show (128 == 0) = false from rfl,
      show (NV.Async.Swizzle.b128Atom32 == NV.Async.Swizzle.b128Atom32) = true from rfl,
      Bool.false_eq_true, ↓reduceIte]
    congr 1; congr 1
    rw [← hbytes, hat, hinlv]
    rcases hesz with h | h | h <;> (simp only [h]; norm_num; omega)
  case false =>
  unfold codegen.semantics.operand_address NV.Async.Wgmma.Desc.addrOf nvMatrix
  dsimp only
  cases swizzle <;>
    (unfold rime_ptx.rime_cute.swizzle.SwizzleMode.span rime_ptx.rime_cute.swizzle.SwizzleMode.bytes
     simp only [bind_ok, nvSwizzlePtx, NV.Async.Swizzle.span])
  all_goals
    apply WP.spec_bind (U32.div_spec (x := 16#u32) (y := bytes) (by omega))
    intro ic hicv
    have h16 : (16#u32 : Std.U32).val = 16 := rfl
    rw [h16] at hicv
    have hic_pos : 0 < ic.val := by rw [hicv]; rcases hesz with h | h | h <;> rw [h] <;> decide
    have h_rics : row.val / ic.val * stride.val ≤ row.val * stride.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
    have h_kicl : k.val / ic.val * leading.val ≤ k.val * leading.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
    step as ⟨i_fl, hi_fl⟩
    step as ⟨i_fl1, hi_fl1⟩
    step as ⟨i_fl2, hi_fl2⟩
    step as ⟨before, hbefore⟩
    have hbef : before.val = 128 * ((8 - first_line.val % 8) % 8) := by omega
    cases by_row <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · -- None, MN-major
    apply WP.spec_bind (u32_two_dim_spec row ic bytes stride k 8#u32 16#u32 leading hrow hk hic_pos (by decide) (by omega) (by decide) hstride hlead)
    intro at_ hat
    change at_.val = row.val % ic.val * bytes.val + row.val / ic.val * stride.val + k.val % 8 * 16 + k.val / 8 * leading.val at hat
    have h_mod : row.val % ic.val * bytes.val ≤ row.val * bytes.val := Nat.mul_le_mul_right _ (Nat.mod_le _ _)
    apply WP.spec_mono (operand_address_tail .None start first_line before at_ hbef (by omega))
    intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]; simp only [beq_self_eq_true, ↓reduceIte]
    congr 1; congr 1; rw [← hbytes, hat, hicv]
  · -- None, K-major
    apply WP.spec_bind (u32_two_dim_spec row 8#u32 16#u32 stride k ic bytes leading hrow hk (by decide) hic_pos (by decide) (by omega) hstride hlead)
    intro at_ hat
    change at_.val = row.val % 8 * 16 + row.val / 8 * stride.val + k.val % ic.val * bytes.val + k.val / ic.val * leading.val at hat
    have h_mod : k.val % ic.val * bytes.val ≤ k.val * bytes.val := Nat.mul_le_mul_right _ (Nat.mod_le _ _)
    apply WP.spec_mono (operand_address_tail .None start first_line before at_ hbef (by omega))
    intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]; simp only [beq_self_eq_true, ↓reduceIte]
    congr 1; congr 1; rw [← hbytes, hat, hicv]
  · -- B32, MN-major
    apply WP.spec_bind (Pₘ := fun at_ =>
      at_.val = row.val % (32 / bytes.val) * bytes.val + row.val / (32 / bytes.val) * leading.val + k.val % 8 * 32 + k.val / 8 * stride.val)
    · apply WP.spec_bind (U32.div_spec (x := 32#u32) (y := bytes) (by omega)); intro inl hinl
      have hinlv : inl.val = 32 / bytes.val := hinl
      have hinl_pos : 0 < inl.val := by rw [hinlv]; rcases hesz with h | h | h <;> rw [h] <;> decide
      apply WP.spec_mono (u32_two_dim_spec row inl bytes leading k 8#u32 32#u32 stride hrow hk hinl_pos (by decide) (by omega) (by decide) hlead hstride)
      intro r hr; rw [hr, hinlv]; rfl
    · intro at_ hat
      have h_mod : row.val % (32 / bytes.val) * bytes.val ≤ row.val * bytes.val := Nat.mul_le_mul_right _ (Nat.mod_le _ _)
      have h_div : row.val / (32 / bytes.val) * leading.val ≤ row.val * leading.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
      apply WP.spec_mono (operand_address_tail .B32 start first_line before at_ hbef (by omega))
      intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]
      simp only [show (32 == 0) = false from rfl, show (NV.Async.Swizzle.b32 == NV.Async.Swizzle.b128Atom32) = false from rfl,
        Bool.false_eq_true, ↓reduceIte]
      congr 1; congr 1; rw [← hbytes, hat]; rcases hesz with h | h | h <;> (simp only [h]; norm_num; omega)
  · -- B32, K-major
    apply WP.spec_bind (u32_k_swizzled_spec row 32#u32 stride k bytes hrow hk (by decide) (by omega) hstride)
    intro at_ hat
    change at_.val = row.val % 8 * 32 + row.val / 8 * stride.val + k.val * bytes.val at hat
    apply WP.spec_mono (operand_address_tail .B32 start first_line before at_ hbef (by omega))
    intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]
    simp only [show (32 == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte]
    congr 1; congr 1; rw [← hbytes, hat]
  · -- B64, MN-major
    apply WP.spec_bind (Pₘ := fun at_ =>
      at_.val = row.val % (64 / bytes.val) * bytes.val + row.val / (64 / bytes.val) * leading.val + k.val % 8 * 64 + k.val / 8 * stride.val)
    · apply WP.spec_bind (U32.div_spec (x := 64#u32) (y := bytes) (by omega)); intro inl hinl
      have hinlv : inl.val = 64 / bytes.val := hinl
      have hinl_pos : 0 < inl.val := by rw [hinlv]; rcases hesz with h | h | h <;> rw [h] <;> decide
      apply WP.spec_mono (u32_two_dim_spec row inl bytes leading k 8#u32 64#u32 stride hrow hk hinl_pos (by decide) (by omega) (by decide) hlead hstride)
      intro r hr; rw [hr, hinlv]; rfl
    · intro at_ hat
      have h_mod : row.val % (64 / bytes.val) * bytes.val ≤ row.val * bytes.val := Nat.mul_le_mul_right _ (Nat.mod_le _ _)
      have h_div : row.val / (64 / bytes.val) * leading.val ≤ row.val * leading.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
      apply WP.spec_mono (operand_address_tail .B64 start first_line before at_ hbef (by omega))
      intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]
      simp only [show (64 == 0) = false from rfl, show (NV.Async.Swizzle.b64 == NV.Async.Swizzle.b128Atom32) = false from rfl,
        Bool.false_eq_true, ↓reduceIte]
      congr 1; congr 1; rw [← hbytes, hat]; rcases hesz with h | h | h <;> (simp only [h]; norm_num; omega)
  · -- B64, K-major
    apply WP.spec_bind (u32_k_swizzled_spec row 64#u32 stride k bytes hrow hk (by decide) (by omega) hstride)
    intro at_ hat
    change at_.val = row.val % 8 * 64 + row.val / 8 * stride.val + k.val * bytes.val at hat
    apply WP.spec_mono (operand_address_tail .B64 start first_line before at_ hbef (by omega))
    intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]
    simp only [show (64 == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte]
    congr 1; congr 1; rw [← hbytes, hat]
  · -- B128, MN-major
    apply WP.spec_bind (Pₘ := fun at_ =>
      at_.val = row.val % (128 / bytes.val) * bytes.val + row.val / (128 / bytes.val) * leading.val + k.val % 8 * 128 + k.val / 8 * stride.val)
    · apply WP.spec_bind (U32.div_spec (x := 128#u32) (y := bytes) (by omega)); intro inl hinl
      have hinlv : inl.val = 128 / bytes.val := hinl
      have hinl_pos : 0 < inl.val := by rw [hinlv]; rcases hesz with h | h | h <;> rw [h] <;> decide
      apply WP.spec_mono (u32_two_dim_spec row inl bytes leading k 8#u32 128#u32 stride hrow hk hinl_pos (by decide) (by omega) (by decide) hlead hstride)
      intro r hr; rw [hr, hinlv]; rfl
    · intro at_ hat
      have h_mod : row.val % (128 / bytes.val) * bytes.val ≤ row.val * bytes.val := Nat.mul_le_mul_right _ (Nat.mod_le _ _)
      have h_div : row.val / (128 / bytes.val) * leading.val ≤ row.val * leading.val := Nat.mul_le_mul_right _ (Nat.div_le_self _ _)
      apply WP.spec_mono (operand_address_tail .B128 start first_line before at_ hbef (by omega))
      intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]
      simp only [show (128 == 0) = false from rfl, show (NV.Async.Swizzle.b128 == NV.Async.Swizzle.b128Atom32) = false from rfl,
        Bool.false_eq_true, ↓reduceIte]
      congr 1; congr 1; rw [← hbytes, hat]; rcases hesz with h | h | h <;> (simp only [h]; norm_num; omega)
  · -- B128, K-major
    apply WP.spec_bind (u32_k_swizzled_spec row 128#u32 stride k bytes hrow hk (by decide) (by omega) hstride)
    intro at_ hat
    change at_.val = row.val % 8 * 128 + row.val / 8 * stride.val + k.val * bytes.val at hat
    apply WP.spec_mono (operand_address_tail .B128 start first_line before at_ hbef (by omega))
    intro r hr; rw [hr]; dsimp only [nvSwizzlePtx]
    simp only [show (128 == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte]
    congr 1; congr 1; rw [← hbytes, hat]

/-- Rime's `Barrier` as nvgpu-lean's `NV.PTX.MBarrier` (at an observed phase). -/
def nvBarrier (b : codegen.semantics.Barrier) : NV.PTX.MBarrier :=
  { phase := b.phases.val, pending := b.left.val, expected := b.count.val, tx := b.bytes.val, observed := true }

/-- `has_ended` is nvgpu-lean's `NV.PTX.MBarrier.parityDone` for every phase count and 1-bit parity. -/
theorem has_ended_refines (phases parity : Std.U32) (b : NV.PTX.MBarrier)
    (hp : b.phase = phases.val) (hpar : parity.val < 2) :
    codegen.semantics.has_ended phases parity ⦃ r => r = b.parityDone parity.val ⦄ := by
  unfold codegen.semantics.has_ended NV.PTX.MBarrier.parityDone
  apply WP.spec_bind (U32.rem_spec phases (by decide : (2#u32 : Std.U32).val ≠ 0))
  intro i hi
  rw [WP.spec_ok, hp, Nat.mod_eq_of_lt hpar]
  have : (i != parity) = (phases.val % 2 != parity.val) := by
    by_cases h : phases.val % 2 = parity.val
    · have : i = parity := by scalar_tac
      rw [this, h]; simp
    · have hne : i ≠ parity := by intro heq; apply h; rw [← heq]; exact hi.symm
      rw [bne_iff_ne.mpr hne, bne_iff_ne.mpr h]
  exact this

private theorem barrier_most_spec :
    codegen.semantics.BARRIER_MOST ⦃ m => m.val = NV.PTX.MBarrier.countMax ⦄ := by
  unfold codegen.semantics.BARRIER_MOST NV.PTX.MBarrier.countMax
  apply WP.spec_bind (U32.ShiftLeft_IScalar_spec 1#u32 20#i32 (by decide) (by decide))
  intro i ⟨hi, _⟩
  have hi' : i.val = 2 ^ 20 := by
    rw [hi, show (1#u32 : Std.U32).val = 1 from rfl, show (20#i32 : Std.I32).toNat = 20 from rfl, Nat.one_shiftLeft]
    exact Nat.mod_eq_of_lt (by simp only [U32.size, U32.numBits, UScalarTy.numBits]; norm_num)
  apply WP.spec_mono (UScalar.sub_spec (x := i) (y := 1#u32) (by rw [hi']; norm_num))
  intro m hm
  rw [hm.1, hi']; rfl

/-- `arrive` refines nvgpu-lean's `NV.PTX.MBarrier` across all four event shapes (`arrive`, `completeTx`,
standalone `expectTx` which never settles, and `arriveExpectTx` including over-arrival and `txRange` precedence)
for every observed-phase barrier within representable `phases` and `i64` tx-sum bounds. -/
theorem arrive_refines (of : codegen.semantics.Barrier) (arrivals : Std.U32) (bytes : Std.I64)
    (hph : of.phases.val < UScalar.max .U32)
    (htx : -(NV.PTX.MBarrier.countMax : Int) ≤ of.bytes.val ∧ of.bytes.val ≤ NV.PTX.MBarrier.countMax)
    (hsum : IScalar.min .I64 ≤ of.bytes.val + bytes.val ∧ of.bytes.val + bytes.val ≤ IScalar.max .I64) :
    codegen.semantics.arrive of arrivals bytes ⦃ r =>
      (bytes.val = 0 → match r, (nvBarrier of).arrive arrivals.val with
        | .Err .Arrivals, .error .overArrival => True
        | .Ok b', .ok nb =>
            b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
        | _, _ => False) ∧
      (arrivals.val = 0 ∧ bytes.val ≤ 0 → match r, (nvBarrier of).completeTx (-bytes.val).toNat with
        | .Err .Bytes, .error .txRange => True
        | .Ok b', .ok nb =>
            b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
        | _, _ => False) ∧
      (arrivals.val = 0 ∧ 0 < bytes.val → match r, (nvBarrier of).expectTx bytes.val.toNat with
        | .Err .Bytes, .error .txRange => True
        | .Ok b', .ok nb =>
            b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
        | _, _ => False) ∧
      (arrivals.val = 1 ∧ 0 ≤ bytes.val → match r, (nvBarrier of).arriveExpectTx bytes.val.toNat with
        | .Err .Bytes, .error .txRange => True
        | .Err .Arrivals, .error .overArrival => True
        | .Ok b', .ok nb =>
            b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
        | _, _ => False) ⦄ := by
  unfold codegen.semantics.arrive
  apply WP.spec_bind (IScalar.add_spec (x := of.bytes) (y := bytes) hsum.1 hsum.2)
  intro bytes1 hbytes1
  apply WP.spec_bind barrier_most_spec
  intro m hm
  simp only [lift, bind_ok]
  have hm64 : (UScalar.hcast .I64 m).val = (NV.PTX.MBarrier.countMax : Int) := by
    rw [UScalar.hcast_val_eq, hm, NV.PTX.MBarrier.countMax, Int.bmod_def]
    simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]; norm_num
  by_cases hgt : (NV.PTX.MBarrier.countMax : Int) < bytes1.val
  · rw [ite_is (show bytes1 > UScalar.hcast .I64 m from (IScalar.lt_equiv _ _).mpr (by rw [hm64]; exact hgt)),
      WP.spec_ok]
    have hbad : NV.PTX.MBarrier.txOk bytes1.val = false := by
      rw [NV.PTX.MBarrier.txOk]; simp; omega
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro h0; exfalso; omega
    · intro ⟨_, hneg⟩; exfalso; omega
    · intro ⟨_, hpos⟩
      have heq : (nvBarrier of).tx + (bytes.val.toNat : Int) = bytes1.val := by dsimp [nvBarrier]; omega
      unfold NV.PTX.MBarrier.expectTx
      rw [heq, hbad]; simp
    · intro ⟨_, hpos⟩
      have heq : (nvBarrier of).tx + (bytes.val.toNat : Int) = bytes1.val := by dsimp [nvBarrier]; omega
      unfold NV.PTX.MBarrier.arriveExpectTx NV.PTX.MBarrier.expectTx
      rw [heq, hbad]; simp [Bind.bind, Except.bind]
  · rw [ite_not (show ¬ bytes1 > UScalar.hcast .I64 m from fun h => hgt (by have := (IScalar.lt_equiv _ _).mp h; rwa [hm64] at this))]
    apply WP.spec_bind (IScalar.neg_step (UScalar.hcast .I64 m) (by rw [hm64, NV.PTX.MBarrier.countMax]; simp only [IScalar.min, IScalarTy.numBits]; norm_num))
    intro negm hnegm
    have hnegm' : negm.val = -(NV.PTX.MBarrier.countMax : Int) := by rw [hnegm, hm64]
    by_cases hlt : bytes1.val < -(NV.PTX.MBarrier.countMax : Int)
    · rw [ite_is (show bytes1 < negm from (IScalar.lt_equiv _ _).mpr (by rw [hnegm']; exact hlt)), WP.spec_ok]
      have hbad : NV.PTX.MBarrier.txOk bytes1.val = false := by
        rw [NV.PTX.MBarrier.txOk]; simp; omega
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro h0; exfalso; omega
      · intro ⟨_, hneg⟩
        have heq : (nvBarrier of).tx - ((-bytes.val).toNat : Int) = bytes1.val := by dsimp [nvBarrier]; omega
        unfold NV.PTX.MBarrier.completeTx
        rw [heq, hbad]; simp
      · intro ⟨_, hpos⟩; exfalso; omega
      · intro ⟨_, hpos⟩; exfalso; omega
    · rw [ite_not (show ¬ bytes1 < negm from fun h => hlt (by have := (IScalar.lt_equiv _ _).mp h; rwa [hnegm'] at this))]
      by_cases hov : of.left.val < arrivals.val
      · rw [ite_is (show arrivals > of.left from (UScalar.lt_equiv _ _).mpr hov), WP.spec_ok]
        refine ⟨?_, ?_, ?_, ?_⟩
        · intro _; simp [NV.PTX.MBarrier.arrive, nvBarrier, show ¬ arrivals.val ≤ of.left.val by omega]
        · intro ⟨ha0, _⟩; omega
        · intro ⟨ha0, _⟩; omega
        · intro ⟨ha1, hpos⟩
          have htx_e : NV.PTX.MBarrier.txOk ((nvBarrier of).tx + (bytes.val.toNat : Int)) = true := by
            rw [NV.PTX.MBarrier.txOk_iff]; dsimp [nvBarrier]; omega
          unfold NV.PTX.MBarrier.arriveExpectTx
          rw [NV.PTX.MBarrier.expectTx_eq htx_e]
          dsimp only [Bind.bind, Except.bind]
          simp [NV.PTX.MBarrier.arrive, nvBarrier, show ¬ (1 : Nat) ≤ of.left.val by omega]
      · have hle : arrivals.val ≤ of.left.val := by omega
        rw [ite_not (show ¬ arrivals > of.left from fun h => hov ((UScalar.lt_equiv _ _).mp h))]
        apply WP.spec_bind (UScalar.sub_spec (x := of.left) (y := arrivals) hle)
        intro left hleft
        have hphase_adv : ((do
            let i4 ← of.phases + 1#u32
            ok (core.result.Result.Ok { of with phases := i4, left := of.count, bytes := bytes1 })) :
              Result (core.result.Result codegen.semantics.Barrier codegen.semantics.Overrun)) ⦃ r =>
            (left.val = 0 ∧ bytes1.val = 0 ∧ ¬ (arrivals.val = 0 ∧ 0 < bytes.val)) →
            (bytes.val = 0 → match r, (nvBarrier of).arrive arrivals.val with
              | .Err .Arrivals, .error .overArrival => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ∧
            (arrivals.val = 0 ∧ bytes.val ≤ 0 → match r, (nvBarrier of).completeTx (-bytes.val).toNat with
              | .Err .Bytes, .error .txRange => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ∧
            (arrivals.val = 0 ∧ 0 < bytes.val → match r, (nvBarrier of).expectTx bytes.val.toNat with
              | .Err .Bytes, .error .txRange => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ∧
            (arrivals.val = 1 ∧ 0 ≤ bytes.val → match r, (nvBarrier of).arriveExpectTx bytes.val.toNat with
              | .Err .Bytes, .error .txRange => True
              | .Err .Arrivals, .error .overArrival => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ⦄ := by
          apply WP.spec_bind (UScalar.add_spec (x := of.phases) (y := 1#u32) (by change of.phases.val + 1 ≤ _; omega))
          intro ph1 hph1
          rw [WP.spec_ok]
          rintro ⟨hl0, hb0, hns⟩
          refine ⟨?_, ?_, ?_, ?_⟩
          · intro h0
            rw [NV.PTX.MBarrier.arrive_eq rfl hle, NV.PTX.MBarrier.settle_of_done (by dsimp [nvBarrier]; omega) (by dsimp [nvBarrier]; omega)]
            exact ⟨by simpa [nvBarrier] using hph1, rfl, rfl, by dsimp [nvBarrier]; omega⟩
          · intro ⟨ha0, hneg⟩
            have htx_c : NV.PTX.MBarrier.txOk ((nvBarrier of).tx - ((-bytes.val).toNat : Int)) = true := by
              rw [NV.PTX.MBarrier.txOk_iff]; dsimp [nvBarrier]; omega
            rw [NV.PTX.MBarrier.completeTx_eq htx_c, NV.PTX.MBarrier.settle_of_done (by dsimp [nvBarrier]; omega) (by dsimp [nvBarrier]; omega)]
            exact ⟨by simpa [nvBarrier] using hph1, rfl, rfl, by dsimp [nvBarrier]; omega⟩
          · intro hexp; exact absurd hexp hns
          · intro ⟨ha1, hpos⟩
            have htx_e : NV.PTX.MBarrier.txOk ((nvBarrier of).tx + (bytes.val.toNat : Int)) = true := by
              rw [NV.PTX.MBarrier.txOk_iff]; dsimp [nvBarrier]; omega
            unfold NV.PTX.MBarrier.arriveExpectTx
            rw [NV.PTX.MBarrier.expectTx_eq htx_e]
            dsimp only [Bind.bind, Except.bind]
            rw [NV.PTX.MBarrier.arrive_eq rfl (by dsimp [nvBarrier]; omega),
              NV.PTX.MBarrier.settle_of_done (by dsimp [nvBarrier]; omega) (by dsimp [nvBarrier]; omega)]
            exact ⟨by simpa [nvBarrier] using hph1, rfl, rfl, by dsimp [nvBarrier]; omega⟩
        have hphase_stay : (ok (core.result.Result.Ok { of with left := left, bytes := bytes1 }) :
              Result (core.result.Result codegen.semantics.Barrier codegen.semantics.Overrun)) ⦃ r =>
            (¬ (left.val = 0 ∧ bytes1.val = 0) ∨ (arrivals.val = 0 ∧ 0 < bytes.val)) →
            (bytes.val = 0 → match r, (nvBarrier of).arrive arrivals.val with
              | .Err .Arrivals, .error .overArrival => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ∧
            (arrivals.val = 0 ∧ bytes.val ≤ 0 → match r, (nvBarrier of).completeTx (-bytes.val).toNat with
              | .Err .Bytes, .error .txRange => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ∧
            (arrivals.val = 0 ∧ 0 < bytes.val → match r, (nvBarrier of).expectTx bytes.val.toNat with
              | .Err .Bytes, .error .txRange => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ∧
            (arrivals.val = 1 ∧ 0 ≤ bytes.val → match r, (nvBarrier of).arriveExpectTx bytes.val.toNat with
              | .Err .Bytes, .error .txRange => True
              | .Err .Arrivals, .error .overArrival => True
              | .Ok b', .ok nb =>
                  b'.phases.val = nb.phase ∧ b'.left.val = nb.pending ∧ b'.count.val = nb.expected ∧ b'.bytes.val = nb.tx
              | _, _ => False) ⦄ := by
          rw [WP.spec_ok]
          intro hstay
          refine ⟨?_, ?_, ?_, ?_⟩
          · intro h0
            have hnd : ¬ (left.val = 0 ∧ bytes1.val = 0) := by rcases hstay with h | ⟨_, hp⟩; exact h; omega
            rw [NV.PTX.MBarrier.arrive_eq rfl hle, NV.PTX.MBarrier.settle_of_not (by dsimp [nvBarrier]; omega)]
            exact ⟨rfl, by dsimp [nvBarrier]; omega, rfl, by dsimp [nvBarrier]; omega⟩
          · intro ⟨ha0, hneg⟩
            have hnd : ¬ (left.val = 0 ∧ bytes1.val = 0) := by rcases hstay with h | ⟨_, hp⟩; exact h; omega
            have htx_c : NV.PTX.MBarrier.txOk ((nvBarrier of).tx - ((-bytes.val).toNat : Int)) = true := by
              rw [NV.PTX.MBarrier.txOk_iff]; dsimp [nvBarrier]; omega
            rw [NV.PTX.MBarrier.completeTx_eq htx_c, NV.PTX.MBarrier.settle_of_not (by dsimp [nvBarrier]; omega)]
            exact ⟨rfl, by dsimp [nvBarrier]; omega, rfl, by dsimp [nvBarrier]; omega⟩
          · intro ⟨ha0, hpos⟩
            have htx_e : NV.PTX.MBarrier.txOk ((nvBarrier of).tx + (bytes.val.toNat : Int)) = true := by
              rw [NV.PTX.MBarrier.txOk_iff]; dsimp [nvBarrier]; omega
            rw [NV.PTX.MBarrier.expectTx_eq htx_e]
            exact ⟨rfl, by dsimp [nvBarrier]; omega, rfl, by dsimp [nvBarrier]; omega⟩
          · intro ⟨ha1, hpos⟩
            have hnd : ¬ (left.val = 0 ∧ bytes1.val = 0) := by rcases hstay with h | ⟨ha0, _⟩; exact h; omega
            have htx_e : NV.PTX.MBarrier.txOk ((nvBarrier of).tx + (bytes.val.toNat : Int)) = true := by
              rw [NV.PTX.MBarrier.txOk_iff]; dsimp [nvBarrier]; omega
            unfold NV.PTX.MBarrier.arriveExpectTx
            rw [NV.PTX.MBarrier.expectTx_eq htx_e]
            dsimp only [Bind.bind, Except.bind]
            rw [NV.PTX.MBarrier.arrive_eq rfl (by dsimp [nvBarrier]; omega),
              NV.PTX.MBarrier.settle_of_not (by dsimp [nvBarrier]; omega)]
            exact ⟨rfl, by dsimp [nvBarrier]; omega, rfl, by dsimp [nvBarrier]; omega⟩
        by_cases hl0 : left = 0#u32
        · rw [ite_is hl0]
          have hl0_v : left.val = 0 := by rw [hl0]; rfl
          by_cases hb0 : bytes1 = 0#i64
          · rw [ite_is hb0]
            have hb0_v : bytes1.val = 0 := by rw [hb0]; rfl
            by_cases ha0 : arrivals = 0#u32
            · rw [ite_is ha0]
              have ha0_v : arrivals.val = 0 := by rw [ha0]; rfl
              by_cases hbp : 0 < bytes.val
              · rw [ite_is (show bytes > 0#i64 from (IScalar.lt_equiv _ _).mpr (by simpa using hbp))]
                exact WP.spec_mono hphase_stay (fun _ h => h (Or.inr ⟨ha0_v, hbp⟩))
              · rw [ite_not (show ¬ bytes > 0#i64 from fun h => hbp (by simpa using (IScalar.lt_equiv _ _).mp h))]
                exact WP.spec_mono hphase_adv (fun _ h => h ⟨hl0_v, hb0_v, fun ⟨_, hp⟩ => hbp hp⟩)
            · rw [ite_not ha0]
              have ha_nz : arrivals.val ≠ 0 := fun h => ha0 (by scalar_tac)
              exact WP.spec_mono hphase_adv (fun _ h => h ⟨hl0_v, hb0_v, fun ⟨h0, _⟩ => ha_nz h0⟩)
          · rw [ite_not hb0]
            have hb_nz : bytes1.val ≠ 0 := fun h => hb0 (by scalar_tac)
            exact WP.spec_mono hphase_stay (fun _ h => h (Or.inl fun ⟨_, h0⟩ => hb_nz h0))
        · rw [ite_not hl0]
          have hl_nz : left.val ≠ 0 := fun h => hl0 (by scalar_tac)
          exact WP.spec_mono hphase_stay (fun _ h => h (Or.inl fun ⟨h0, _⟩ => hl_nz h0))

/-- Rime's `Shuffle` as nvgpu-lean's `NV.ShflMode`. -/
def nvShuffle : codegen.semantics.Shuffle → NV.ShflMode
  | .Up => .up
  | .Down => .down
  | .Butterfly => .bfly
  | .Index => .idx

private theorem u32_and_31_eq_mod (x : Std.U32) : (UInt32.ofNat x.val &&& 31).toNat = x.val % 32 := by
  rw [UInt32.toNat_and, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by scalar_tac : x.val < 2 ^ 32),
    show (31 : UInt32).toNat = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]

private theorem u32_shr8_and_31_eq (x : Std.U32) : ((UInt32.ofNat x.val >>> 8) &&& 31).toNat = x.val / 256 % 32 := by
  rw [UInt32.toNat_and, UInt32.toNat_shiftRight, UInt32.toNat_ofNat',
    Nat.mod_eq_of_lt (by scalar_tac : x.val < 2 ^ 32), show (8 : UInt32).toNat % 32 = 8 from rfl,
    Nat.shiftRight_eq_div_pow, show (31 : UInt32).toNat = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]

/-- `shuffle_source` is nvgpu-lean's `NV.Collective.shflSource` for every shuffle mode, lane `< 32` and 32-bit `by`/`limit`. -/
theorem shuffle_source_refines (shuffle : codegen.semantics.Shuffle) (lane by_ limit : Std.U32)
    (hl : lane.val < 32) :
    codegen.semantics.shuffle_source shuffle lane by_ limit ⦃ p =>
      (p.1.val, p.2) = NV.Collective.shflSource (nvShuffle shuffle) lane.val
        (UInt32.ofNat by_.val) (UInt32.ofNat limit.val) ⦄ := by
  unfold codegen.semantics.shuffle_source
  apply WP.spec_bind (U32.rem_spec by_ (by decide : (32#u32 : Std.U32).val ≠ 0))
  intro by1 hby1
  apply WP.spec_bind (U32.rem_spec limit (by decide : (32#u32 : Std.U32).val ≠ 0))
  intro end_ hend
  obtain ⟨i, hd, hi⟩ := UScalar.div_spec limit (by decide : (256#u32 : Std.U32).val ≠ 0)
  rw [hd]; simp only [bind_ok]
  apply WP.spec_bind (U32.rem_spec i (by decide : (32#u32 : Std.U32).val ≠ 0))
  intro seg hseg
  simp only [lift, bind_ok]
  have hseg_lt : seg.val < 32 := by rw [hseg]; exact Nat.mod_lt _ (by decide)
  apply WP.spec_bind (UScalar.sub_spec (x := 31#u32) (y := seg) (by change seg.val ≤ 31; omega))
  intro mask_ hmask
  have hby_eq : (UInt32.ofNat by_.val &&& 31).toNat = by1.val := by rw [u32_and_31_eq_mod, hby1]; rfl
  have hend_eq : (UInt32.ofNat limit.val &&& 31).toNat = end_.val := by rw [u32_and_31_eq_mod, hend]; rfl
  have hseg_eq : ((UInt32.ofNat limit.val >>> 8) &&& 31).toNat = seg.val := by rw [u32_shr8_and_31_eq, hseg, hi]; rfl
  have hleast : (lane &&& seg).val = lane.val &&& seg.val := UScalar.val_and lane seg
  have hpart : (end_ &&& mask_).val = end_.val &&& (31 - seg.val) := by rw [UScalar.val_and, hmask.1]; rfl
  have hmost : ((lane &&& seg) ||| (end_ &&& mask_)).val = (lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)) := by
    rw [UScalar.val_or, hleast, hpart]
  have hby_lt : by1.val < 32 := by rw [hby1]; exact Nat.mod_lt _ (by decide)
  cases shuffle
  · -- Up
    simp only [nvShuffle, NV.Collective.shflSource, hby_eq, hend_eq, hseg_eq]
    by_cases hge : by1.val ≤ lane.val
    · rw [ite_is (show lane >= by1 from (UScalar.le_equiv _ _).mpr hge)]
      apply WP.spec_bind (UScalar.sub_spec (x := lane) (y := by1) hge)
      intro sub hsub
      by_cases hin : ((lane &&& seg) ||| (end_ &&& mask_)).val ≤ sub.val
      · rw [ite_is (show sub >= ((lane &&& seg) ||| (end_ &&& mask_)) from (UScalar.le_equiv _ _).mpr hin), WP.spec_ok]
        have hok : decide (((lane.val : Int) - by1.val) ≥ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = true := by
          rw [decide_eq_true_eq]; rw [hmost, hsub.1] at hin; omega
        simp only [hok, ↓reduceIte, Prod.mk.injEq, and_true]; rw [hsub.1]; omega
      · rw [ite_not (show ¬ sub >= ((lane &&& seg) ||| (end_ &&& mask_)) from fun h => hin ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
        have hok : decide (((lane.val : Int) - by1.val) ≥ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = false := by
          rw [decide_eq_false_iff_not]; rw [hmost, hsub.1] at hin; omega
        simp only [hok, Bool.false_eq_true, ↓reduceIte]
    · rw [ite_not (show ¬ lane >= by1 from fun h => hge ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
      have hok : decide (((lane.val : Int) - by1.val) ≥ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = false := by
        rw [decide_eq_false_iff_not]; omega
      simp only [hok, Bool.false_eq_true, ↓reduceIte]
  · -- Down
    simp only [nvShuffle, NV.Collective.shflSource, hby_eq, hend_eq, hseg_eq]
    apply WP.spec_bind (UScalar.add_spec (x := lane) (y := by1) (by simp only [UScalar.max, UScalarTy.numBits]; omega))
    intro sum hsum
    by_cases hin : sum.val ≤ ((lane &&& seg) ||| (end_ &&& mask_)).val
    · rw [ite_is (show sum <= ((lane &&& seg) ||| (end_ &&& mask_)) from (UScalar.le_equiv _ _).mpr hin), WP.spec_ok]
      have hok : decide (lane.val + by1.val ≤ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = true := by
        rw [decide_eq_true_eq]; rwa [hmost, hsum] at hin
      simp only [hok, ↓reduceIte, Prod.mk.injEq, and_true, hsum]; rfl
    · rw [ite_not (show ¬ sum <= ((lane &&& seg) ||| (end_ &&& mask_)) from fun h => hin ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
      have hok : decide (lane.val + by1.val ≤ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = false := by
        rw [decide_eq_false_iff_not]; rwa [hmost, hsum] at hin
      simp only [hok, Bool.false_eq_true, ↓reduceIte]
  · -- Butterfly
    simp only [nvShuffle, NV.Collective.shflSource, hby_eq, hend_eq, hseg_eq]
    have hxor : (lane ^^^ by1).val = lane.val ^^^ by1.val := UScalar.val_xor lane by1
    by_cases hin : (lane ^^^ by1).val ≤ ((lane &&& seg) ||| (end_ &&& mask_)).val
    · rw [ite_is (show (lane ^^^ by1) <= ((lane &&& seg) ||| (end_ &&& mask_)) from (UScalar.le_equiv _ _).mpr hin), WP.spec_ok]
      have hok : decide ((lane.val ^^^ by1.val) ≤ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = true := by
        rw [decide_eq_true_eq]; rwa [hmost, hxor] at hin
      simp only [hok, ↓reduceIte, Prod.mk.injEq, and_true, hxor]; rfl
    · rw [ite_not (show ¬ (lane ^^^ by1) <= ((lane &&& seg) ||| (end_ &&& mask_)) from fun h => hin ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
      have hok : decide ((lane.val ^^^ by1.val) ≤ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = false := by
        rw [decide_eq_false_iff_not]; rwa [hmost, hxor] at hin
      simp only [hok, Bool.false_eq_true, ↓reduceIte]
  · -- Index
    simp only [nvShuffle, NV.Collective.shflSource, hby_eq, hend_eq, hseg_eq]
    have hidx : ((lane &&& seg) ||| (by1 &&& mask_)).val = (lane.val &&& seg.val) ||| (by1.val &&& (31 - seg.val)) := by
      rw [UScalar.val_or, hleast, UScalar.val_and, hmask.1]; rfl
    by_cases hin : ((lane &&& seg) ||| (by1 &&& mask_)).val ≤ ((lane &&& seg) ||| (end_ &&& mask_)).val
    · rw [ite_is (show ((lane &&& seg) ||| (by1 &&& mask_)) <= ((lane &&& seg) ||| (end_ &&& mask_)) from (UScalar.le_equiv _ _).mpr hin), WP.spec_ok]
      have hok : decide (((lane.val &&& seg.val) ||| (by1.val &&& (31 - seg.val))) ≤ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = true := by
        rw [decide_eq_true_eq]; rwa [hmost, hidx] at hin
      simp only [hok, ↓reduceIte, Prod.mk.injEq, and_true, hidx]; rfl
    · rw [ite_not (show ¬ ((lane &&& seg) ||| (by1 &&& mask_)) <= ((lane &&& seg) ||| (end_ &&& mask_)) from fun h => hin ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
      have hok : decide (((lane.val &&& seg.val) ||| (by1.val &&& (31 - seg.val))) ≤ ((lane.val &&& seg.val) ||| (end_.val &&& (31 - seg.val)))) = false := by
        rw [decide_eq_false_iff_not]; rwa [hmost, hidx] at hin
      simp only [hok, Bool.false_eq_true, ↓reduceIte]

end Rime.Ptx.Semantics
