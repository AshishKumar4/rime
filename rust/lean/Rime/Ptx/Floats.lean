import RimePtx.Funs
import Rime.Ptx.Semantics
import NV.Num.Theorems

/-!
# Rime's floating-point semantics are nvgpu-lean's

Every floating-point operation in `rime_ptx::codegen::semantics` (`add`, `sub`, `mul`, `fma`,
`div`, `sqrt`, `min_max`, `compare`, `abs`, `neg`, `convert`, `flushed`, `whole`, `float_to_int`,
`int_to_float`) refines nvgpu-lean's `NV.Num` bit-for-bit on every valid floating-point format
(`F64`, `F32`, `F16`, `BF16`, `E4M3`, `E5M2`, `E2M1`).
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx.Floats

/-- Rime's `Top` as nvgpu-lean's `NV.Num.Special`. -/
def nvTop : codegen.semantics.Top → NV.Num.Special
  | .Ieee => .ieee
  | .OneNan => .nanOnly
  | .Numbers => .finite

/-- Rime's `Format` as nvgpu-lean's `NV.Num.Format`. -/
def nvFormat (f : codegen.semantics.Format) : NV.Num.Format :=
  { exp := f.exponent.val, man := f.fraction.val, signed := true, special := nvTop f.top,
    subnormals := true, pad := 0 }

/-- Rime's `Rounding` as nvgpu-lean's `NV.Num.Rounding`. -/
def nvRounding : codegen.semantics.Rounding → NV.Num.Rounding
  | .Nearest => .rn
  | .Zero => .rz
  | .Down => .rm
  | .Up => .rp

/-- Rime's `(Comparison, otherwise)` as nvgpu-lean's `NV.Num.CmpOp`. -/
def nvCmp : codegen.semantics.Comparison → Bool → NV.Num.CmpOp
  | .Eq, false => .eq  | .Eq, true => .equ
  | .Ne, false => .ne  | .Ne, true => .neu
  | .Lt, false => .lt  | .Lt, true => .ltu
  | .Le, false => .le  | .Le, true => .leu
  | .Gt, false => .gt  | .Gt, true => .gtu
  | .Ge, false => .ge  | .Ge, true => .geu

/-- A floating-point format supported by `codegen::semantics` (all seven PTX formats `F64`, `F32`,
`F16`, `BF16`, `E4M3`, `E5M2`, `E2M1`). -/
structure ValidFormat (f : codegen.semantics.Format) : Prop where
  exp_ge : 2 ≤ f.exponent.val
  exp_le : f.exponent.val ≤ 11
  man_ge : 1 ≤ f.fraction.val
  man_le : f.fraction.val ≤ 52
  width_le : 1 + f.exponent.val + f.fraction.val ≤ 64
  f64_iff : 1 + f.exponent.val + f.fraction.val = 64 ↔ nvFormat f = .f64
  f32_iff : 1 + f.exponent.val + f.fraction.val = 32 ↔ nvFormat f = .f32

theorem valid_F64 : ValidFormat { exponent := 11#u32, fraction := 52#u32, top := .Ieee } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

theorem valid_F32 : ValidFormat { exponent := 8#u32, fraction := 23#u32, top := .Ieee } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

theorem valid_F16 : ValidFormat { exponent := 5#u32, fraction := 10#u32, top := .Ieee } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

theorem valid_BF16 : ValidFormat { exponent := 8#u32, fraction := 7#u32, top := .Ieee } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

theorem valid_E4M3 : ValidFormat { exponent := 4#u32, fraction := 3#u32, top := .OneNan } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

theorem valid_E5M2 : ValidFormat { exponent := 5#u32, fraction := 2#u32, top := .Ieee } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

theorem valid_E2M1 : ValidFormat { exponent := 2#u32, fraction := 1#u32, top := .Numbers } :=
  ⟨by decide, by decide, by decide, by decide, by decide, by simp [nvFormat, nvTop, NV.Num.Format.f64],
    by simp [nvFormat, nvTop, NV.Num.Format.f32]⟩

private theorem ite_is {c : Prop} [Decidable c] {α : Type} {a b : α} (h : c) : (if c then a else b) = a := by
  simp [h]

private theorem ite_not {c : Prop} [Decidable c] {α : Type} {a b : α} (h : ¬ c) : (if c then a else b) = b := by
  simp [h]

private theorem shl1_u64 {s : Std.U32} (hs : s.val < 64) :
    (1#u64 <<< s) ⦃ z => z.val = 2 ^ s.val ⦄ := by
  apply WP.spec_mono (U64.ShiftLeft_spec 1#u64 s (by omega))
  intro z ⟨hz, _⟩
  rw [hz, Nat.shiftLeft_eq, show (1#u64 : Std.U64).val = 1 from rfl, one_mul]
  exact Nat.mod_eq_of_lt (by
    simpa [U64.size, U64.numBits, UScalarTy.numBits] using Nat.pow_lt_pow_right (by decide : 1 < 2) hs)

private theorem shl1_u128 {s : Std.U32} (hs : s.val < 128) :
    (1#u128 <<< s) ⦃ z => z.val = 2 ^ s.val ⦄ := by
  apply WP.spec_mono (U128.ShiftLeft_spec 1#u128 s (by omega))
  intro z ⟨hz, _⟩
  rw [hz, Nat.shiftLeft_eq, show (1#u128 : Std.U128).val = 1 from rfl, one_mul]
  exact Nat.mod_eq_of_lt (by
    simpa [U128.size, U128.numBits, UScalarTy.numBits] using Nat.pow_lt_pow_right (by decide : 1 < 2) hs)

private theorem shl1_i32 {s : Std.U32} (hs : s.val < 31) :
    (1#i32 <<< s) ⦃ z => z.val = (2 ^ s.val : Nat) ⦄ := by
  apply WP.spec_mono (IScalar.ShiftLeft_spec 1#i32 s (by simp [IScalarTy.numBits]; omega))
  intro z ⟨hz, _⟩
  rw [hz, Int.shiftLeft_eq, show ((1#i32 : Std.I32) : Int) = 1 from rfl, one_mul, Int.bmod_def]
  simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
  have hlt : (2 : Int) ^ s.val < 2 ^ 31 := by exact_mod_cast Nat.pow_lt_pow_right (by decide) hs
  have hpos : (0 : Int) < 2 ^ s.val := by positivity
  rw [Int.emod_eq_of_lt hpos.le (by omega)]
  split_ifs with h
  · rfl
  · exfalso; apply h; omega

private theorem nvFormat_width (f : codegen.semantics.Format) :
    (nvFormat f).width = 1 + f.exponent.val + f.fraction.val := by
  simp [nvFormat, NV.Num.Format.width]

private theorem nvFormat_bias (f : codegen.semantics.Format) :
    (nvFormat f).bias = 2 ^ (f.exponent.val - 1) - 1 := by
  simp [nvFormat, NV.Num.Format.bias]

private theorem nvFormat_expMax (f : codegen.semantics.Format) :
    (nvFormat f).expMax = 2 ^ f.exponent.val - 1 := by
  simp [nvFormat, NV.Num.Format.expMax]

private theorem nvFormat_qMin (f : codegen.semantics.Format) :
    (nvFormat f).qMin = 1 - ((2 ^ (f.exponent.val - 1) - 1 : Nat) : Int) - f.fraction.val := by
  simp [nvFormat, NV.Num.Format.qMin, NV.Num.Format.bias]

/-! ## Core `Format` methods -/

theorem width_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.width f ⦃ w => w.val = (nvFormat f).width ⦄ := by
  unfold codegen.semantics.Format.width
  apply WP.spec_bind (UScalar.add_spec (x := 1#u32) (y := f.exponent) (by
    have := hf.exp_le; simp only [UScalar.max, UScalarTy.numBits]; change 1 + f.exponent.val ≤ _; omega))
  intro i hi
  apply WP.spec_mono (UScalar.add_spec (x := i) (y := f.fraction) (by
    have := hf.width_le; simp only [UScalar.max, UScalarTy.numBits]; rw [hi]; change 1 + f.exponent.val + f.fraction.val ≤ _; omega))
  intro w hw
  rw [hw, hi, nvFormat_width]; rfl

theorem most_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.most f ⦃ m => m.val = (nvFormat f).expMax ⦄ := by
  unfold codegen.semantics.Format.most
  apply WP.spec_bind (shl1_u64 (by have := hf.exp_le; omega))
  intro i hi
  apply WP.spec_mono (UScalar.sub_spec (x := i) (y := 1#u64) (by
    rw [hi]; change 1 ≤ 2 ^ f.exponent.val; exact Nat.one_le_two_pow))
  intro m ⟨hm, _⟩
  rw [hm, hi, nvFormat_expMax]; rfl

theorem bias_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.bias f ⦃ b => b.val = ((nvFormat f).bias : Int) ⦄ := by
  unfold codegen.semantics.Format.bias
  apply WP.spec_bind (UScalar.sub_spec (x := f.exponent) (y := 1#u32) (by
    have := hf.exp_ge; change 1 ≤ f.exponent.val; omega))
  intro i ⟨hi, _⟩
  apply WP.spec_bind (shl1_i32 (s := i) (by rw [hi]; have := hf.exp_le; change f.exponent.val - 1 < 31; omega))
  intro i1 hi1
  apply WP.spec_mono (IScalar.sub_spec (x := i1) (y := 1#i32) (by
    rw [hi1, hi]; have := hf.exp_le
    have hnn : (0 : Int) ≤ ((2 ^ (f.exponent.val - 1) : Nat) : Int) := Int.natCast_nonneg _
    simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ ((2 ^ (f.exponent.val - 1) : Nat) : Int) - 1; omega)
    (by rw [hi1, hi]; have := hf.exp_le; have : 2 ^ (f.exponent.val - 1) ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) (by omega)
        simp only [IScalar.max, IScalarTy.numBits]; change ((2 ^ (f.exponent.val - 1) : Nat) : Int) - 1 ≤ (2 ^ 31 - 1 : Int); omega))
  intro b hb
  rw [hb, hi1, hi, nvFormat_bias]
  have h1 : 1 ≤ 2 ^ (f.exponent.val - 1) := Nat.one_le_two_pow
  change ((2 ^ (f.exponent.val - 1) : Nat) : Int) - 1 = _
  omega

theorem least_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.least f ⦃ l => l.val = (nvFormat f).qMin ⦄ := by
  unfold codegen.semantics.Format.least
  apply WP.spec_bind (bias_spec f hf)
  intro i hi
  have hbias_le : (nvFormat f).bias ≤ 1023 := by
    rw [nvFormat_bias]; have := hf.exp_le
    have : 2 ^ (f.exponent.val - 1) ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) (by omega); omega
  apply WP.spec_bind (IScalar.sub_spec (x := 1#i32) (y := i)
    (by rw [hi]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ 1 - _; omega)
    (by rw [hi]; simp only [IScalar.max, IScalarTy.numBits]; change 1 - _ ≤ (2 ^ 31 - 1 : Int); omega))
  intro i1 hi1
  simp only [lift, bind_ok]
  have hfrac : (UScalar.hcast .I32 f.fraction).val = (f.fraction.val : Int) := by
    rw [UScalar.hcast_val_eq, Int.bmod_def]
    simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
    have := hf.man_le
    rw [Int.emod_eq_of_lt (by omega) (by omega)]
    split_ifs with h
    · rfl
    · exfalso; apply h; omega
  apply WP.spec_mono (IScalar.sub_spec (x := i1) (y := UScalar.hcast .I32 f.fraction)
    (by rw [hi1, hi, hfrac]; have := hf.man_le; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ 1 - _ - _; omega)
    (by rw [hi1, hi, hfrac]; have := hf.man_le; simp only [IScalar.max, IScalarTy.numBits]; change 1 - _ - _ ≤ (2 ^ 31 - 1 : Int); omega))
  intro l hl
  rw [hl, hi1, hi, hfrac, nvFormat_qMin, nvFormat_bias]
  rfl

theorem pack_spec (f : codegen.semantics.Format) (hf : ValidFormat f)
    (neg : Bool) (e frac : Std.U64)
    (hsum : (if neg then 2 ^ (f.exponent.val + f.fraction.val) else 0) + e.val * 2 ^ f.fraction.val + frac.val < 2 ^ 64) :
    codegen.semantics.Format.pack f neg e frac ⦃ p => p.val = (nvFormat f).pack neg e.val frac.val ⦄ := by
  unfold codegen.semantics.Format.pack
  have hsign : (if neg then (do let i ← codegen.semantics.Format.width f; let i1 ← i - 1#u32; 1#u64 <<< i1) else ok 0#u64)
      ⦃ s => s.val = if neg then 2 ^ (f.exponent.val + f.fraction.val) else 0 ⦄ := by
    cases neg
    · simp [WP.spec_ok]
    · simp only [↓reduceIte]
      apply WP.spec_bind (width_spec f hf)
      intro i hi
      apply WP.spec_bind (UScalar.sub_spec (x := i) (y := 1#u32) (by
        rw [hi, nvFormat_width]; change 1 ≤ _; omega))
      intro i1 ⟨hi1, _⟩
      apply WP.spec_mono (shl1_u64 (s := i1) (by
        rw [hi1, hi, nvFormat_width]; have := hf.width_le; change 1 + f.exponent.val + f.fraction.val - 1 < 64; omega))
      intro s hs
      rw [hs, hi1, hi, nvFormat_width, show (1#u32 : Std.U32).val = 1 from rfl]; congr 1; omega
  apply WP.spec_bind hsign
  intro sign hsign_v
  apply WP.spec_bind (shl1_u64 (s := f.fraction) (by have := hf.man_le; omega))
  intro i hi
  apply WP.spec_bind (UScalar.mul_spec (x := e) (y := i) (by
    rw [hi]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro i1 hi1
  apply WP.spec_bind (UScalar.add_spec (x := sign) (y := i1) (by
    rw [hsign_v, hi1, hi]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro i2 hi2
  apply WP.spec_mono (UScalar.add_spec (x := i2) (y := frac) (by
    rw [hi2, hsign_v, hi1, hi]; simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro p hp
  rw [hp, hi2, hsign_v, hi1, hi]
  simp only [NV.Num.Format.pack, NV.Num.Format.signBit, NV.Num.Format.width, NV.Num.pow2_eq, nvFormat,
    Bool.and_true, ite_true, Nat.add_zero, Nat.pow_zero, Nat.mul_one]
  have hw : 1 + f.exponent.val + f.fraction.val - 1 = f.exponent.val + f.fraction.val := by omega
  rw [hw]
  exact Nat.add_assoc _ _ _

private theorem pack_valid_lt (f : codegen.semantics.Format) (hf : ValidFormat f)
    (neg : Bool) (e frac : Nat) (he : e < 2 ^ f.exponent.val) (hfr : frac < 2 ^ f.fraction.val) :
    (if neg then 2 ^ (f.exponent.val + f.fraction.val) else 0) + e * 2 ^ f.fraction.val + frac < 2 ^ 64 := by
  have h1 : e * 2 ^ f.fraction.val + frac < 2 ^ (f.exponent.val + f.fraction.val) := by
    have : (e + 1) * 2 ^ f.fraction.val ≤ 2 ^ f.exponent.val * 2 ^ f.fraction.val := Nat.mul_le_mul_right _ he
    rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add] at this; omega
  have h2 : 2 ^ (1 + f.exponent.val + f.fraction.val) ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) hf.width_le
  have h3 : 2 ^ (1 + f.exponent.val + f.fraction.val) = 2 * 2 ^ (f.exponent.val + f.fraction.val) := by
    rw [show 1 + f.exponent.val + f.fraction.val = (f.exponent.val + f.fraction.val) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
  cases neg <;> simp <;> omega

theorem zero_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (neg : Bool) :
    codegen.semantics.Format.zero f neg ⦃ r => r.val = (nvFormat f).zero neg ⦄ := by
  unfold codegen.semantics.Format.zero NV.Num.Format.zero
  exact pack_spec f hf neg 0#u64 0#u64 (pack_valid_lt f hf neg 0 0 (Nat.two_pow_pos _) (Nat.two_pow_pos _))

theorem infinity_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (neg : Bool) :
    codegen.semantics.Format.infinity f neg ⦃ r => r.val = (nvFormat f).inf neg ⦄ := by
  unfold codegen.semantics.Format.infinity NV.Num.Format.inf
  apply WP.spec_bind (most_spec f hf)
  intro i hi
  apply WP.spec_mono (pack_spec f hf neg i 0#u64 (pack_valid_lt f hf neg i.val 0
    (by rw [hi, nvFormat_expMax]; have := Nat.two_pow_pos f.exponent.val; omega) (Nat.two_pow_pos _)))
  intro r hr; rw [hr, hi]; rfl

theorem nan_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.nan f ⦃ r => r.val = (nvFormat f).nan ⦄ := by
  unfold codegen.semantics.Format.nan NV.Num.Format.nan
  apply WP.spec_bind (most_spec f hf)
  intro i hi
  apply WP.spec_bind (shl1_u64 (s := f.fraction) (by have := hf.man_le; omega))
  intro i1 hi1
  apply WP.spec_bind (UScalar.sub_spec (x := i1) (y := 1#u64) (by rw [hi1]; change 1 ≤ _; exact Nat.one_le_two_pow))
  intro i2 ⟨hi2, _⟩
  apply WP.spec_mono (pack_spec f hf false i i2 (pack_valid_lt f hf false i.val i2.val
    (by rw [hi, nvFormat_expMax]; have := Nat.two_pow_pos f.exponent.val; omega)
    (by rw [hi2, hi1]; have := Nat.two_pow_pos f.fraction.val; change _ - 1 < _; omega)))
  intro r hr
  rw [hr, hi, hi2, hi1]; simp [nvFormat]

theorem last_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.last f ⦃ p => p.1.val = (nvFormat f).topFinite.1 ∧ p.2.val = (nvFormat f).topFinite.2 ⦄ := by
  unfold codegen.semantics.Format.last
  apply WP.spec_bind (shl1_u64 (s := f.fraction) (by have := hf.man_le; omega))
  intro i hi
  apply WP.spec_bind (UScalar.sub_spec (x := i) (y := 1#u64) (by rw [hi]; change 1 ≤ _; exact Nat.one_le_two_pow))
  intro all ⟨hall, _⟩
  have hall_v : all.val = 2 ^ f.fraction.val - 1 := by rw [hall, hi]; rfl
  have hman_pos : 2 ≤ 2 ^ f.fraction.val := by
    have := hf.man_ge; calc 2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ f.fraction.val := Nat.pow_le_pow_right (by decide) this
  have hexp_pos : 2 ≤ 2 ^ f.exponent.val := by
    have := hf.exp_ge; calc 2 ≤ 2 ^ 2 := by decide
      _ ≤ 2 ^ f.exponent.val := Nat.pow_le_pow_right (by decide) this
  cases htop : f.top
  · apply WP.spec_bind (most_spec f hf)
    intro i1 hi1
    apply WP.spec_bind (UScalar.sub_spec (x := i1) (y := 1#u64) (by rw [hi1, nvFormat_expMax]; change 1 ≤ _; omega))
    intro i2 ⟨hi2, _⟩
    rw [WP.spec_ok]; dsimp only
    simp only [NV.Num.Format.topFinite, NV.Num.Format.expMax, nvFormat, nvTop, htop, NV.Num.pow2_eq]
    exact ⟨by rw [hi2, hi1, nvFormat_expMax]; rfl, hall_v⟩
  · apply WP.spec_bind (most_spec f hf)
    intro i1 hi1
    apply WP.spec_bind (UScalar.sub_spec (x := all) (y := 1#u64) (by rw [hall_v]; change 1 ≤ _; omega))
    intro i2 ⟨hi2, _⟩
    rw [WP.spec_ok]; dsimp only
    have hne : f.fraction.val ≠ 0 := by have := hf.man_ge; omega
    simp only [NV.Num.Format.topFinite, NV.Num.Format.expMax, nvFormat, nvTop, htop, NV.Num.pow2_eq, hne, ↓reduceIte]
    exact ⟨by rw [hi1, nvFormat_expMax], by rw [hi2, hall_v]; change 2 ^ f.fraction.val - 1 - 1 = _; omega⟩
  · apply WP.spec_bind (most_spec f hf)
    intro i1 hi1
    rw [WP.spec_ok]; dsimp only
    simp only [NV.Num.Format.topFinite, NV.Num.Format.expMax, nvFormat, nvTop, htop, NV.Num.pow2_eq]
    exact ⟨by rw [hi1, nvFormat_expMax], hall_v⟩

private theorem topFinite_exp_lt (f : codegen.semantics.Format) :
    (nvFormat f).topFinite.1 < 2 ^ f.exponent.val := by
  unfold NV.Num.Format.topFinite; simp only [nvFormat, NV.Num.Format.expMax, NV.Num.pow2_eq]
  have hp := Nat.two_pow_pos f.exponent.val
  cases nvTop f.top <;> dsimp only
  · exact Nat.lt_of_le_of_lt (Nat.sub_le _ 1) (Nat.sub_lt hp (by decide))
  · split_ifs
    · exact Nat.lt_of_le_of_lt (Nat.sub_le _ 1) (Nat.sub_lt hp (by decide))
    · exact Nat.sub_lt hp (by decide)
  · exact Nat.sub_lt hp (by decide)

theorem largest_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (neg : Bool) :
    codegen.semantics.Format.largest f neg ⦃ r => r.val = (nvFormat f).maxFinite neg ⦄ := by
  unfold codegen.semantics.Format.largest NV.Num.Format.maxFinite
  apply WP.spec_bind (last_spec f hf)
  rintro ⟨e, fr⟩ ⟨he, hfr⟩
  dsimp only at he hfr ⊢
  have he_lt : e.val < 2 ^ f.exponent.val := by rw [he]; exact topFinite_exp_lt f
  have hfr_lt : fr.val < 2 ^ f.fraction.val := by
    rw [hfr]; unfold NV.Num.Format.topFinite; simp only [nvFormat, NV.Num.pow2_eq]
    have := Nat.two_pow_pos f.fraction.val
    cases nvTop f.top <;> dsimp only
    · omega
    · split_ifs <;> omega
    · omega
  apply WP.spec_mono (pack_spec f hf neg e fr (pack_valid_lt f hf neg e.val fr.val he_lt hfr_lt))
  intro r hr; rw [hr, he, hfr]

theorem is_negative_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64) :
    codegen.semantics.Format.is_negative f bits ⦃ b => b = (nvFormat f).isNeg bits.val ⦄ := by
  unfold codegen.semantics.Format.is_negative
  apply WP.spec_bind (width_spec f hf)
  intro i hi
  apply WP.spec_bind (UScalar.sub_spec (x := i) (y := 1#u32) (by rw [hi, nvFormat_width]; change 1 ≤ _; omega))
  intro i1 ⟨hi1, _⟩
  apply WP.spec_bind (shl1_u64 (s := i1) (by rw [hi1, hi, nvFormat_width]; have := hf.width_le; change _ - 1 < 64; omega))
  intro i2 hi2
  apply WP.spec_bind (U64.div_spec bits (by rw [hi2]; positivity))
  intro i3 hi3
  apply WP.spec_bind (U64.rem_spec i3 (by decide : (2#u64 : Std.U64).val ≠ 0))
  intro i4 hi4
  rw [WP.spec_ok]
  simp only [NV.Num.Format.isNeg, NV.Num.Format.fields, NV.Num.Format.width, NV.Num.pow2_eq, nvFormat,
    Bool.true_and, Nat.add_zero]
  have h1 : i1.val = 1 + f.exponent.val + f.fraction.val - 1 := by rw [hi1, hi, nvFormat_width]; rfl
  have h4 : i4.val = bits.val / 2 ^ (1 + f.exponent.val + f.fraction.val - 1) % 2 := by
    rw [hi4, hi3, hi2, h1]; rfl
  by_cases h : i4.val = 1
  · have heq : i4 = 1#u64 := by scalar_tac
    simp [heq, ← h4]
  · have hne : i4 ≠ 1#u64 := by intro he; apply h; rw [he]; rfl
    simp [hne, ← h4, h]

private theorem nat_mod_pow_add (x a b : Nat) :
    x % 2 ^ (a + b) = x / 2 ^ b % 2 ^ a * 2 ^ b + x % 2 ^ b := by
  rw [Nat.pow_add, Nat.mul_comm (2 ^ a), Nat.mod_mul, Nat.mul_comm (2 ^ b), Nat.add_comm]

theorem magnitude_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64) :
    codegen.semantics.Format.magnitude f bits ⦃ m => m.val = (nvFormat f).magnitude bits.val ⦄ := by
  unfold codegen.semantics.Format.magnitude
  apply WP.spec_bind (width_spec f hf)
  intro i hi
  apply WP.spec_bind (UScalar.sub_spec (x := i) (y := 1#u32) (by rw [hi, nvFormat_width]; change 1 ≤ _; omega))
  intro i1 ⟨hi1, _⟩
  apply WP.spec_bind (shl1_u64 (s := i1) (by rw [hi1, hi, nvFormat_width]; have := hf.width_le; change _ - 1 < 64; omega))
  intro i2 hi2
  apply WP.spec_mono (U64.rem_spec bits (by rw [hi2]; positivity))
  intro m hm
  have h1 : i1.val = f.exponent.val + f.fraction.val := by rw [hi1, hi, nvFormat_width]; change 1 + _ + _ - 1 = _; omega
  rw [hm, hi2, h1]
  simp only [NV.Num.Format.magnitude, NV.Num.Format.fields, NV.Num.Format.pack, NV.Num.pow2_eq, nvFormat,
    Nat.pow_zero, Nat.div_one, Nat.mul_one, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
  exact nat_mod_pow_add bits.val f.exponent.val f.fraction.val

/-- Decoded Rime `Value` matches `NV.Num.Val`. -/
def valMatches (v : codegen.semantics.Value) : NV.Num.Val → Prop
  | .nan => v.kind = .Nan
  | .inf neg => v.kind = .Infinity ∧ v.negative = neg
  | .fin neg m e => v.kind = .Number ∧ v.negative = neg ∧ v.digits.val = m ∧ v.exponent.val = e

theorem decode_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64) :
    codegen.semantics.Format.decode f bits ⦃ v =>
      valMatches v ((nvFormat f).decode bits.val) ∧ v.negative = (nvFormat f).isNeg bits.val ⦄ := by
  unfold codegen.semantics.Format.decode
  apply WP.spec_bind (is_negative_spec f hf bits)
  intro neg hneg
  apply WP.spec_bind (magnitude_spec f hf bits)
  intro mag hmag
  apply WP.spec_bind (shl1_u64 (s := f.fraction) (by have := hf.man_le; omega))
  intro i1 hi1
  apply WP.spec_bind (U64.div_spec mag (by rw [hi1]; positivity))
  intro exp hexp
  apply WP.spec_bind (U64.rem_spec bits (by rw [hi1]; positivity))
  intro frac hfrac
  apply WP.spec_bind (most_spec f hf)
  intro i2 hi2
  -- Relate `exp.val` and `frac.val` directly to `(nvFormat f).fields bits.val`.
  have hfields : (nvFormat f).fields bits.val = (neg, exp.val, frac.val) := by
    have hmag_eq : mag.val = (bits.val / 2 ^ f.fraction.val % 2 ^ f.exponent.val) * 2 ^ f.fraction.val +
        bits.val % 2 ^ f.fraction.val := by
      rw [hmag]; simp [NV.Num.Format.magnitude, NV.Num.Format.fields, NV.Num.Format.pack, nvFormat]
    have hfrac_v : frac.val = bits.val % 2 ^ f.fraction.val := by rw [hfrac, hi1]
    have hexp_v : exp.val = bits.val / 2 ^ f.fraction.val % 2 ^ f.exponent.val := by
      rw [hexp, hi1, hmag_eq, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _),
        Nat.div_eq_of_lt (Nat.mod_lt _ (Nat.two_pow_pos _)), Nat.zero_add]
    have hneg_v : neg = (bits.val / 2 ^ ((nvFormat f).width - 1) % 2 == 1) := by
      rw [hneg]; simp [NV.Num.Format.isNeg, NV.Num.Format.fields, nvFormat, NV.Num.Format.width]
    simp only [NV.Num.Format.fields, NV.Num.Format.width, NV.Num.pow2_eq, nvFormat,
      Nat.pow_zero, Nat.div_one, Bool.true_and, ite_true, Nat.add_zero]
    rw [← hfrac_v, ← hexp_v]
    simp only [NV.Num.Format.width, nvFormat, ite_true, Nat.add_zero] at hneg_v
    rw [← hneg_v]
  have hexp_lt : exp.val < 2 ^ f.exponent.val := by
    have : exp.val = ((nvFormat f).fields bits.val).2.1 := by rw [hfields]
    rw [this]; simp only [NV.Num.Format.fields, NV.Num.pow2_eq, nvFormat, Nat.pow_zero, Nat.div_one]
    exact Nat.mod_lt _ (Nat.two_pow_pos _)
  have hfrac_lt : frac.val < 2 ^ f.fraction.val := by rw [hfrac, hi1]; exact Nat.mod_lt _ (Nat.two_pow_pos _)
  have hkind : (match f.top with
      | codegen.semantics.Top.Ieee => do
        let k ← if exp = i2 then
            if frac = 0#u64 then ok codegen.semantics.Kind.Infinity
            else if exp = i2 then ok codegen.semantics.Kind.Nan else ok codegen.semantics.Kind.Number
          else if exp = i2 then ok codegen.semantics.Kind.Nan else ok codegen.semantics.Kind.Number
        ok (codegen.semantics.Top.Ieee, k)
      | codegen.semantics.Top.OneNan => do
        let k ← if exp = i2 then do
            let i3 ← i1 - 1#u64
            if frac = i3 then ok codegen.semantics.Kind.Nan else ok codegen.semantics.Kind.Number
          else ok codegen.semantics.Kind.Number
        ok (codegen.semantics.Top.OneNan, k)
      | codegen.semantics.Top.Numbers => ok (codegen.semantics.Top.Numbers, codegen.semantics.Kind.Number))
      ⦃ p => p.1 = f.top ∧
        (p.2 = if exp.val = (nvFormat f).expMax ∧ nvTop f.top = .ieee then
                 if frac.val = 0 then .Infinity else .Nan
               else if exp.val = (nvFormat f).expMax ∧ nvTop f.top = .nanOnly ∧ frac.val = 2 ^ f.fraction.val - 1 then .Nan
               else .Number) ⦄ := by
    cases htop : f.top <;> dsimp only
    · by_cases he : exp = i2
      · by_cases hf0 : frac = 0#u64
        · simp [he, hf0, hi2, nvTop, bind_ok, WP.spec_ok]
        · have hf0' : frac.val ≠ 0 := by intro h; apply hf0; scalar_tac
          simp [he, hf0, hf0', hi2, nvTop, bind_ok, WP.spec_ok]
      · have he' : exp.val ≠ (nvFormat f).expMax := by intro h; apply he; scalar_tac
        simp [he, he', nvTop, bind_ok, WP.spec_ok]
    · by_cases he : exp = i2
      · rw [ite_is he]; simp only [Std.bind_assoc]
        apply WP.spec_bind (UScalar.sub_spec (x := i1) (y := 1#u64) (by rw [hi1]; change 1 ≤ _; exact Nat.one_le_two_pow))
        intro i3 ⟨hi3, _⟩
        by_cases hfm : frac = i3
        · simp [hfm, bind_ok, WP.spec_ok, hi3, hi1, he, hi2, nvTop]
        · have hfm' : frac.val ≠ 2 ^ f.fraction.val - 1 := by intro h; apply hfm; scalar_tac
          simp [hfm, hfm', bind_ok, WP.spec_ok, he, hi2, nvTop]
      · have he' : exp.val ≠ (nvFormat f).expMax := by intro h; apply he; scalar_tac
        simp [he, he', nvTop, bind_ok, WP.spec_ok]
    · simp [nvTop, WP.spec_ok]
  have hkind_bind : ∀ {α β γ : Type} {x : Result (α × β)} {g : α → β → Result γ}
      {P : α × β → Prop} {Q : γ → Prop},
      x ⦃ P ⦄ → (∀ a b, P (a, b) → g a b ⦃ Q ⦄) → (do let (a, b) ← x; g a b) ⦃ Q ⦄ :=
    fun hx hg => WP.spec_bind hx (fun ⟨a, b⟩ h => hg a b h)
  apply hkind_bind hkind
  intro t kind ⟨ht, hkind_eq⟩
  dsimp only at ht hkind_eq
  have hf_eq : { f with top := t } = f := by cases f; dsimp at ht ⊢; subst ht; rfl
  rw [hf_eq]
  unfold NV.Num.Format.decode; rw [hfields]; dsimp only
  simp only [NV.Num.pow2_eq, nvFormat, and_true]
  by_cases hexp0 : exp = 0#u64
  · rw [ite_is hexp0]
    apply WP.spec_bind (least_spec f hf)
    intro l hl
    rw [WP.spec_ok]
    have he0 : exp.val = 0 := by rw [hexp0]; rfl
    have he_ne_max : exp.val ≠ (nvFormat f).expMax := by
      rw [he0, nvFormat_expMax]; have := hf.exp_ge
      have : 2 ≤ 2 ^ f.exponent.val := calc 2 ≤ 2 ^ 2 := by decide
        _ ≤ 2 ^ f.exponent.val := Nat.pow_le_pow_right (by decide) this
      omega
    have hk_num : kind = .Number := by rw [hkind_eq]; simp [he_ne_max]
    rw [he0] at he_ne_max
    simp only [nvFormat] at he_ne_max
    simp only [he0, he_ne_max, false_and, ↓reduceIte, valMatches]
    exact ⟨⟨hk_num, trivial, trivial, by simpa [nvFormat] using hl⟩, hneg⟩
  · rw [ite_not hexp0]
    have he_pos : 0 < exp.val := by
      by_contra h; apply hexp0; scalar_tac
    apply WP.spec_bind (UScalar.add_spec (x := i1) (y := frac) (by
      rw [hi1]; have := hf.man_le; have : 2 ^ f.fraction.val ≤ 2 ^ 52 := Nat.pow_le_pow_right (by decide) this
      simp only [UScalar.max, UScalarTy.numBits]; omega))
    intro i3 hi3
    apply WP.spec_bind (least_spec f hf)
    intro i4 hi4
    simp only [lift, bind_ok]
    have hexp_le : exp.val ≤ 2047 := by
      have := hf.exp_le
      have : 2 ^ f.exponent.val ≤ 2 ^ 11 := Nat.pow_le_pow_right (by decide) this; omega
    have hi5 : (UScalar.hcast .I32 exp).val = (exp.val : Int) := by
      rw [UScalar.hcast_val_eq, Int.bmod_def]
      simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
      rw [Int.emod_eq_of_lt (by omega) (by omega)]
      split_ifs with h
      · rfl
      · exfalso; apply h; omega
    have hqmin_bd : -2048 ≤ (nvFormat f).qMin ∧ (nvFormat f).qMin ≤ 10 := by
      rw [nvFormat_qMin]; have := hf.exp_le; have := hf.man_le
      have : 2 ^ (f.exponent.val - 1) ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) (by omega); omega
    apply WP.spec_bind (IScalar.add_spec (x := i4) (y := UScalar.hcast .I32 exp)
      (by rw [hi4, hi5]; simp only [IScalar.min, IScalarTy.numBits]; omega)
      (by rw [hi4, hi5]; simp only [IScalar.max, IScalarTy.numBits]; omega))
    intro i6 hi6
    apply WP.spec_bind (IScalar.sub_spec (x := i6) (y := 1#i32)
      (by rw [hi6, hi4, hi5]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _ - 1; omega)
      (by rw [hi6, hi4, hi5]; simp only [IScalar.max, IScalarTy.numBits]; change _ - 1 ≤ (2 ^ 31 - 1 : Int); omega))
    intro i7 hi7
    rw [WP.spec_ok]
    have hq_exp : i7.val = (exp.val : Int) - (nvFormat f).bias - f.fraction.val := by
      rw [hi7, hi6, hi4, hi5, nvFormat_qMin, nvFormat_bias]
      change (1 - ((2 ^ (f.exponent.val - 1) - 1 : Nat) : Int) - f.fraction.val) + exp.val - 1 = _; omega
    refine ⟨?_, hneg⟩
    split_ifs with h1 h2 h3 h4
    · rw [hkind_eq]; simp [h1, h2, valMatches, nvFormat]
    · rw [hkind_eq]; simp [h1, h2, valMatches, nvFormat]
    · rw [hkind_eq]; simp [h3, valMatches, nvFormat]
    · omega
    · rw [hkind_eq]; simp [h1, h3, valMatches, hi3, hi1, hq_exp, nvFormat]

theorem is_nan_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64) :
    codegen.semantics.Format.is_nan f bits ⦃ b => b = (nvFormat f).isNaN bits.val ⦄ := by
  unfold codegen.semantics.Format.is_nan NV.Num.Format.isNaN
  apply WP.spec_bind (decode_spec f hf bits)
  intro v ⟨hv, _⟩
  cases hd : (nvFormat f).decode bits.val <;> rw [hd] at hv
  · simp [valMatches] at hv; simp [hv, WP.spec_ok]
  · simp [valMatches] at hv; simp [hv.1, WP.spec_ok]
  · simp [valMatches] at hv; simp [hv.1, WP.spec_ok]

theorem nan_of_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64)
    (hnan : (nvFormat f).isNaN bits.val = true) :
    codegen.semantics.Format.nan_of f bits ⦃ r => r.val = (nvFormat f).nanOf [bits.val] ⦄ := by
  unfold codegen.semantics.Format.nan_of NV.Num.Format.nanOf
  apply WP.spec_bind (width_spec f hf)
  intro w hw
  by_cases h64 : w = 64#u32
  · rw [ite_is h64]
    have hf64 : nvFormat f = .f64 := hf.f64_iff.mp (by rw [← nvFormat_width, ← hw, h64]; rfl)
    apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 51#i32 (by decide) (by decide))
    intro i1 ⟨hi1, _⟩
    have hi1' : i1.val = 2 ^ 51 := by
      rw [hi1, show (1#u64 : Std.U64).val = 1 from rfl, show (51#i32 : Std.I32).toNat = 51 from rfl, Nat.one_shiftLeft]
      exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
    rw [WP.spec_ok, UScalar.val_or, hi1', hf64]
    have hnan' : NV.Num.Format.f64.isNaN bits.val = true := by rwa [hf64] at hnan
    simp [List.find?, hnan']
  · rw [ite_not h64]
    have hne : nvFormat f ≠ .f64 := by
      intro h; apply h64; have := hf.f64_iff.mpr h; rw [← nvFormat_width] at this; scalar_tac
    apply WP.spec_mono (nan_spec f hf)
    intro r hr; simp [hr, hne]

theorem invalid_spec (f : codegen.semantics.Format) (hf : ValidFormat f) :
    codegen.semantics.Format.invalid f ⦃ r => r.val = (nvFormat f).nanOf [] ⦄ := by
  unfold codegen.semantics.Format.invalid NV.Num.Format.nanOf
  apply WP.spec_bind (width_spec f hf)
  intro w hw
  by_cases h64 : w = 64#u32
  · rw [ite_is h64, WP.spec_ok]
    have hf64 : nvFormat f = .f64 := hf.f64_iff.mp (by rw [← nvFormat_width, ← hw, h64]; rfl)
    simp [hf64]
  · rw [ite_not h64]
    have hne : nvFormat f ≠ .f64 := by
      intro h; apply h64; have := hf.f64_iff.mpr h; rw [← nvFormat_width] at this; scalar_tac
    apply WP.spec_mono (nan_spec f hf)
    intro r hr; simp [hr, hne]

theorem beyond_spec (f : codegen.semantics.Format) (hf : ValidFormat f)
    (r : codegen.semantics.Rounding) (sat neg : Bool) :
    codegen.semantics.Format.beyond f r sat neg ⦃ out =>
      out.val = (nvFormat f).overflow (if sat then .sat else .ieee) ((nvRounding r).away neg) neg ⦄ := by
  unfold codegen.semantics.Format.beyond NV.Num.Format.overflow
  have haway : (match r with
      | .Nearest => ok true | .Zero => ok false | .Down => ok neg | .Up => ok (!neg))
      ⦃ a => a = (nvRounding r).away neg ⦄ := by
    cases r <;> simp [nvRounding, NV.Num.Rounding.away, WP.spec_ok]
  apply WP.spec_bind haway
  intro away haway_eq
  have haway' : (nvRounding r).away neg = away := haway_eq.symm
  have hsp : (nvFormat f).special = nvTop f.top := rfl
  cases sat
  · cases htop : f.top <;> cases away <;>
      simp only [hsp, nvTop, htop, haway', Bool.false_eq_true, ↓reduceIte]
    · exact largest_spec f hf neg
    · exact infinity_spec f hf neg
    · exact largest_spec f hf neg
    · apply WP.spec_bind (most_spec f hf); intro i hi
      apply WP.spec_bind (shl1_u64 (s := f.fraction) (by have := hf.man_le; omega)); intro i1 hi1
      apply WP.spec_bind (UScalar.sub_spec (x := i1) (y := 1#u64) (by rw [hi1]; change 1 ≤ _; exact Nat.one_le_two_pow))
      intro i2 ⟨hi2, _⟩
      apply WP.spec_mono (pack_spec f hf neg i i2 (pack_valid_lt f hf neg i.val i2.val
        (by rw [hi, nvFormat_expMax]; have := Nat.two_pow_pos f.exponent.val; omega)
        (by rw [hi2, hi1]; have := Nat.two_pow_pos f.fraction.val; change _ - 1 < _; omega)))
      intro out hout; rw [hout, hi, hi2, hi1]; simp [nvFormat]
    · exact largest_spec f hf neg
    · exact largest_spec f hf neg
  · cases htop : f.top <;> simp only [hsp, nvTop, htop, ↓reduceIte, ite_self]
    · exact largest_spec f hf neg
    · exact largest_spec f hf neg
    · exact largest_spec f hf neg

theorem turned_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64) :
    codegen.semantics.turned f bits ⦃ r => r.val = (nvFormat f).negate bits.val ⦄ := by
  unfold codegen.semantics.turned
  apply WP.spec_bind (is_negative_spec f hf bits)
  intro b hb
  apply WP.spec_bind (magnitude_spec f hf bits)
  intro m hm
  have hmlt : m.val < 2 ^ (f.exponent.val + f.fraction.val) := by
    rw [hm]; simp only [NV.Num.Format.magnitude, NV.Num.Format.fields, NV.Num.Format.pack, NV.Num.pow2_eq,
      nvFormat, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.pow_zero, Nat.div_one, Nat.mul_one]
    have h1 := Nat.mod_lt (bits.val / 2 ^ f.fraction.val) (Nat.two_pow_pos f.exponent.val)
    have h2 := Nat.mod_lt bits.val (Nat.two_pow_pos f.fraction.val)
    have h3 : (bits.val / 2 ^ f.fraction.val % 2 ^ f.exponent.val + 1) * 2 ^ f.fraction.val ≤
        2 ^ f.exponent.val * 2 ^ f.fraction.val := Nat.mul_le_mul_right _ h1
    rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add] at h3; omega
  have hsum : (if !b then 2 ^ (f.exponent.val + f.fraction.val) else 0) + 0 * 2 ^ f.fraction.val + m.val < 2 ^ 64 := by
    have h2 : 2 ^ (1 + f.exponent.val + f.fraction.val) ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) hf.width_le
    have h3 : 2 ^ (1 + f.exponent.val + f.fraction.val) = 2 * 2 ^ (f.exponent.val + f.fraction.val) := by
      rw [show 1 + f.exponent.val + f.fraction.val = (f.exponent.val + f.fraction.val) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
    cases b <;> simp <;> omega
  apply WP.spec_mono (pack_spec f hf (!b) 0#u64 m hsum)
  intro r hr
  rw [hr, hm, hb]
  simp only [NV.Num.Format.negate, NV.Num.Format.magnitude, NV.Num.Format.isNeg, NV.Num.Format.fields,
    NV.Num.Format.pack, NV.Num.Format.signBit, NV.Num.Format.width, NV.Num.pow2_eq, nvFormat,
    show (0#u64 : Std.U64).val = 0 from rfl, Bool.true_and, Bool.and_true,
    Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.add_zero, Nat.zero_mul,
    Nat.pow_zero, Nat.div_one, Nat.mul_one]

theorem place_spec (f : codegen.semantics.Format) (hf : ValidFormat f) (bits : Std.U64) (apart : Bool) :
    codegen.semantics.place f bits apart ⦃ r => r.val = (nvFormat f).orderKey apart bits.val ⦄ := by
  unfold codegen.semantics.place NV.Num.Format.orderKey
  apply WP.spec_bind (magnitude_spec f hf bits)
  intro m hm
  simp only [lift, bind_ok]
  have hmlt : m.val < 2 ^ 63 := by
    rw [hm]; simp only [NV.Num.Format.magnitude, NV.Num.Format.fields, NV.Num.Format.pack, NV.Num.pow2_eq,
      nvFormat, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.pow_zero, Nat.div_one, Nat.mul_one]
    have h1 := Nat.mod_lt (bits.val / 2 ^ f.fraction.val) (Nat.two_pow_pos f.exponent.val)
    have h2 := Nat.mod_lt bits.val (Nat.two_pow_pos f.fraction.val)
    have h3 : (bits.val / 2 ^ f.fraction.val % 2 ^ f.exponent.val + 1) * 2 ^ f.fraction.val ≤
        2 ^ f.exponent.val * 2 ^ f.fraction.val := Nat.mul_le_mul_right _ h1
    rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add] at h3
    have h4 : 2 ^ (f.exponent.val + f.fraction.val) ≤ 2 ^ 63 :=
      Nat.pow_le_pow_right (by decide) (by have := hf.width_le; omega)
    omega
  have hsz : (UScalar.hcast .I64 m).val = (m.val : Int) := by
    rw [UScalar.hcast_val_eq, Int.bmod_def]
    simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
    have hlt64 : (m.val : Int) < 2 ^ 63 := by exact_mod_cast hmlt
    rw [Int.emod_eq_of_lt (by omega) (by omega)]
    split_ifs with h
    · rfl
    · exfalso; apply h; omega
  apply WP.spec_bind (is_negative_spec f hf bits)
  intro neg hneg
  cases neg
  · simp only [WP.spec_ok, hsz, hm, ← hneg, Bool.false_eq_true, ↓reduceIte]
  · simp only [↓reduceIte]
    apply WP.spec_bind (IScalar.neg_step (UScalar.hcast .I64 m) (by
      rw [hsz]; simp only [IScalar.min, IScalarTy.numBits]; omega))
    intro i1 hi1
    have hab : (IScalar.cast_fromBool .I64 apart).val = if apart then 1 else 0 := by cases apart <;> rfl
    apply WP.spec_mono (IScalar.sub_spec (x := i1) (y := IScalar.cast_fromBool .I64 apart)
      (by rw [hi1, hsz, hab]; simp only [IScalar.min, IScalarTy.numBits]; cases apart <;> dsimp <;> omega)
      (by rw [hi1, hsz, hab]; simp only [IScalar.max, IScalarTy.numBits]; cases apart <;> dsimp <;> omega))
    intro r hr
    rw [hr, hi1, hsz, hab, hm, ← hneg]
    cases apart <;> simp only [Bool.false_eq_true, ↓reduceIte, sub_zero]

/-! ## Non-rounding float ops: `flushed`, `abs`, `neg`, `min_max`, `compare` -/

/-- `flushed` is nvgpu-lean's `NV.Num.Format.flush` for every in-width encoding. -/
theorem flushed_refines (of : codegen.semantics.Format) (a : Std.U64)
    (hof : ValidFormat of) (ha : a.val < 2 ^ (nvFormat of).width) :
    codegen.semantics.flushed of a ⦃ r => r.val = (nvFormat of).flush a.val ⦄ := by
  unfold codegen.semantics.flushed NV.Num.Format.flush
  apply WP.spec_bind (magnitude_spec of hof a)
  intro m hm
  apply WP.spec_bind (shl1_u64 (s := of.fraction) (by have := hof.man_le; omega))
  intro i1 hi1
  have hmag_eq : m.val = (a.val / 2 ^ of.fraction.val % 2 ^ of.exponent.val) * 2 ^ of.fraction.val +
      a.val % 2 ^ of.fraction.val := by
    rw [hm]; simp [NV.Num.Format.magnitude, NV.Num.Format.fields, NV.Num.Format.pack, nvFormat]
  have hfrac_lt := Nat.mod_lt a.val (Nat.two_pow_pos of.fraction.val)
  by_cases hlt : m.val < 2 ^ of.fraction.val
  · rw [ite_is (show m < i1 from (UScalar.lt_equiv _ _).mpr (by rw [hi1]; exact hlt))]
    apply WP.spec_bind (is_negative_spec of hof a)
    intro neg hneg
    apply WP.spec_mono (zero_spec of hof neg)
    intro r hr
    have he0 : a.val / 2 ^ of.fraction.val % 2 ^ of.exponent.val = 0 := by
      by_contra h
      have : 1 * 2 ^ of.fraction.val ≤ (a.val / 2 ^ of.fraction.val % 2 ^ of.exponent.val) * 2 ^ of.fraction.val :=
        Nat.mul_le_mul_right _ (by omega)
      omega
    by_cases hfr0 : a.val % 2 ^ of.fraction.val = 0
    · have hsub : (nvFormat of).isSubnormal a.val = false := by
        simp [NV.Num.Format.isSubnormal, NV.Num.Format.isTiny, NV.Num.Format.fields, nvFormat, hfr0]
      rw [hsub]; simp only [Bool.false_eq_true, ↓reduceIte, hr, hneg]
      have ha_zero : a.val = (nvFormat of).zero ((nvFormat of).isNeg a.val) := by
        have hdm : a.val = (a.val / 2 ^ (of.exponent.val + of.fraction.val)) * 2 ^ (of.exponent.val + of.fraction.val) + m.val := by
          rw [hm]; simp only [NV.Num.Format.magnitude, NV.Num.Format.fields, NV.Num.Format.pack, NV.Num.pow2_eq,
            nvFormat, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.pow_zero, Nat.div_one, Nat.mul_one]
          rw [← nat_mod_pow_add a.val of.exponent.val of.fraction.val, Nat.mul_comm (a.val / _), Nat.div_add_mod]
        have hm0 : m.val = 0 := by rw [hmag_eq, he0, hfr0]; simp
        have hq_lt : a.val / 2 ^ (of.exponent.val + of.fraction.val) < 2 := by
          rw [nvFormat_width] at ha
          have hpow2 : 2 ^ (1 + of.exponent.val + of.fraction.val) = 2 ^ (of.exponent.val + of.fraction.val) * 2 := by
            rw [show 1 + of.exponent.val + of.fraction.val = (of.exponent.val + of.fraction.val) + 1 by omega, Nat.pow_succ]
          exact Nat.div_lt_of_lt_mul (by rwa [← hpow2])
        simp only [NV.Num.Format.zero, NV.Num.Format.isNeg, NV.Num.Format.fields, NV.Num.Format.pack,
          NV.Num.Format.signBit, NV.Num.Format.width, NV.Num.pow2_eq, nvFormat, Bool.true_and,
          Bool.and_true, ite_true, Nat.add_zero, Nat.zero_mul, Nat.pow_zero, Nat.mul_one]
        have hw1 : 1 + of.exponent.val + of.fraction.val - 1 = of.exponent.val + of.fraction.val := by omega
        rw [hw1]
        have hq_cases : a.val / 2 ^ (of.exponent.val + of.fraction.val) = 0 ∨
            a.val / 2 ^ (of.exponent.val + of.fraction.val) = 1 := by
          generalize a.val / 2 ^ (of.exponent.val + of.fraction.val) = q at hq_lt ⊢; omega
        rcases hq_cases with hq0 | hq1
        · rw [hq0]; (conv_lhs => rw [hdm, hq0, hm0]); simp
        · rw [hq1]; (conv_lhs => rw [hdm, hq1, hm0]); simp
      exact ha_zero.symm
    · have hsub : (nvFormat of).isSubnormal a.val = true := by
        simp [NV.Num.Format.isSubnormal, NV.Num.Format.isTiny, NV.Num.Format.fields, nvFormat, he0, hfr0]
      simp [hsub, hr, hneg]
  · rw [ite_not (show ¬ m < i1 from fun h => hlt (by have := (UScalar.lt_equiv _ _).mp h; rwa [hi1] at this)), WP.spec_ok]
    have hsub : (nvFormat of).isSubnormal a.val = false := by
      have he_nz : a.val / 2 ^ of.fraction.val % 2 ^ of.exponent.val ≠ 0 := by intro h; rw [h, Nat.zero_mul, Nat.zero_add] at hmag_eq; omega
      simp [NV.Num.Format.isSubnormal, NV.Num.Format.isTiny, NV.Num.Format.fields, nvFormat, he_nz]
    simp [hsub]

/-- `abs` is nvgpu-lean's `NV.Num.abs` (`ftz = false`). -/
theorem abs_refines (of : codegen.semantics.Format) (a : Std.U64) (hof : ValidFormat of) :
    codegen.semantics.abs of a ⦃ r => r.val = NV.Num.abs (nvFormat of) false a.val ⦄ := by
  unfold codegen.semantics.abs NV.Num.abs
  apply WP.spec_bind (is_nan_spec of hof a)
  intro b hb
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, ← hb]
    exact magnitude_spec of hof a
  · simp only [↓reduceIte, ← hb]
    apply WP.spec_bind (width_spec of hof)
    intro w hw
    by_cases h64 : w = 64#u32
    · rw [ite_is h64, WP.spec_ok]
      have hf64 : nvFormat of = .f64 := hof.f64_iff.mp (by rw [← nvFormat_width, ← hw, h64]; rfl)
      simp [hf64]
    · rw [ite_not h64]
      have hne : nvFormat of ≠ .f64 := by
        intro h; apply h64; have := hof.f64_iff.mpr h; rw [← nvFormat_width] at this; scalar_tac
      apply WP.spec_mono (nan_spec of hof)
      intro r hr; simp [hr, hne]

/-- `neg` is nvgpu-lean's `NV.Num.neg` (`ftz = false`). -/
theorem neg_refines (of : codegen.semantics.Format) (a : Std.U64) (hof : ValidFormat of) :
    codegen.semantics.neg of a ⦃ r => r.val = NV.Num.neg (nvFormat of) false a.val ⦄ := by
  unfold codegen.semantics.neg NV.Num.neg
  apply WP.spec_bind (is_nan_spec of hof a)
  intro b hb
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, ← hb]
    exact turned_spec of hof a
  · simp only [↓reduceIte, ← hb]
    apply WP.spec_bind (width_spec of hof)
    intro w hw
    by_cases h64 : w = 64#u32
    · have hf64 : nvFormat of = .f64 := hof.f64_iff.mp (by rw [← nvFormat_width, ← hw, h64]; rfl)
      have hne_f : (w != 64#u32) = false := by subst h64; decide
      simp only [hne_f, Bool.false_eq_true, ↓reduceIte, hf64, beq_self_eq_true]
      apply WP.spec_mono (turned_spec of hof a)
      intro r hr; rw [hr, hf64]
    · have hne : nvFormat of ≠ .f64 := by
        intro h; apply h64; have := hof.f64_iff.mpr h; rw [← nvFormat_width] at this; scalar_tac
      have hne_u : (w != 64#u32) = true := bne_iff_ne.mpr h64
      simp only [hne_u, ↓reduceIte]
      apply WP.spec_mono (nan_spec of hof)
      intro r hr; simp [hr, hne]

/-- `min_max` is nvgpu-lean's `NV.Num.minMax` (`ftz = false, xorsignAbs = false`). -/
theorem min_max_refines (of : codegen.semantics.Format) (larger spreads : Bool) (a b : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.min_max of larger spreads a b ⦃ r =>
      r.val = NV.Num.minMax larger (nvFormat of) false spreads false a.val b.val ⦄ := by
  unfold codegen.semantics.min_max NV.Num.minMax
  apply WP.spec_bind (is_nan_spec of hof a)
  intro no_a hna
  apply WP.spec_bind (is_nan_spec of hof b)
  intro no_b hnb
  have hna' : (nvFormat of).isNaN a.val = no_a := hna.symm
  have hnb' : (nvFormat of).isNaN b.val = no_b := hnb.symm
  simp only [Bool.false_eq_true, ↓reduceIte, hna', hnb']
  cases spreads <;> cases no_a <;> cases no_b
  · -- false, false, false
    simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and]
    apply WP.spec_bind (place_spec of hof a true)
    intro pa hpa
    apply WP.spec_bind (place_spec of hof b true)
    intro pb hpb
    have hlt_eq : decide (pa < pb) = decide ((nvFormat of).orderKey true a.val < (nvFormat of).orderKey true b.val) := by
      rw [← hpa, ← hpb]; by_cases h : pa.val < pb.val
      · simp [h, (IScalar.lt_equiv _ _).mpr h]
      · simp [h, show ¬ (pa < pb) from fun hc => h ((IScalar.lt_equiv _ _).mp hc)]
    rw [← hlt_eq]
    cases (decide (pa < pb) != larger) <;> simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp only [Bool.false_and, Bool.and_true, ↓reduceIte]
    have hnan_a : (nvFormat of).isNaN a.val = true := hna'
    have hnan_ab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [a.val] := by
      simp [NV.Num.Format.nanOf, List.find?, hnan_a]
    rw [hnan_ab]; exact nan_of_spec of hof a hnan_a
  · -- true, false, false
    simp only [Bool.false_eq_true, ↓reduceIte, Bool.or_false, Bool.and_false]
    apply WP.spec_bind (place_spec of hof a true)
    intro pa hpa
    apply WP.spec_bind (place_spec of hof b true)
    intro pb hpb
    have hlt_eq : decide (pa < pb) = decide ((nvFormat of).orderKey true a.val < (nvFormat of).orderKey true b.val) := by
      rw [← hpa, ← hpb]; by_cases h : pa.val < pb.val
      · simp [h, (IScalar.lt_equiv _ _).mpr h]
      · simp [h, show ¬ (pa < pb) from fun hc => h ((IScalar.lt_equiv _ _).mp hc)]
    rw [← hlt_eq]
    cases (decide (pa < pb) != larger) <;> simp [WP.spec_ok]
  · simp only [Bool.or_true, Bool.and_true, ↓reduceIte]; exact nan_spec of hof
  · simp only [Bool.true_or, Bool.and_true, ↓reduceIte]; exact nan_spec of hof
  · simp only [Bool.true_or, Bool.and_true, ↓reduceIte]; exact nan_spec of hof

private theorem i128_cast_of_i64 (x : Std.I64) : (IScalar.cast .I128 x).val = x.val := by
  have hx_lo : -(2 ^ 63 : Int) ≤ x.val := by scalar_tac
  have hx_hi : x.val < 2 ^ 63 := by scalar_tac
  rw [IScalar.cast_val_eq, Int.bmod_def]
  simp only [IScalarTy.numBits]
  change (if x.val % (2 ^ 64 : Int) < ((2 ^ 64 : Int) + 1) / 2 then x.val % (2 ^ 64 : Int)
          else x.val % (2 ^ 64 : Int) - (2 ^ 64 : Int)) = x.val
  by_cases h0 : 0 ≤ x.val
  · rw [Int.emod_eq_of_lt h0 (by omega)]; split_ifs <;> omega
  · have hadd : (x.val + (2 ^ 64 : Int)) % (2 ^ 64 : Int) = x.val % (2 ^ 64 : Int) := by
      rw [Int.add_emod, Int.emod_self, Int.add_zero, Int.emod_emod]
    rw [← hadd, Int.emod_eq_of_lt (by omega) (by omega)]; split_ifs <;> omega

/-- `compare` is nvgpu-lean's `NV.Num.cmp` (`ftz = false`). -/
theorem compare_refines (of : codegen.semantics.Format) (by_ : codegen.semantics.Comparison)
    (otherwise : Bool) (a b : Std.U64) (hof : ValidFormat of) :
    codegen.semantics.compare of by_ otherwise a b ⦃ r =>
      r = NV.Num.cmp (nvFormat of) (nvCmp by_ otherwise) false a.val b.val ⦄ := by
  unfold codegen.semantics.compare NV.Num.cmp
  apply WP.spec_bind (is_nan_spec of hof a)
  intro na hna
  have hna' : (nvFormat of).isNaN a.val = na := hna.symm
  cases na
  · simp only [Bool.false_eq_true, ↓reduceIte, hna', Bool.false_or]
    apply WP.spec_bind (is_nan_spec of hof b)
    intro nb hnb
    have hnb' : (nvFormat of).isNaN b.val = nb := hnb.symm
    cases nb
    · simp only [Bool.false_eq_true, ↓reduceIte, hnb']
      apply WP.spec_bind (place_spec of hof a false)
      intro pa hpa
      simp only [lift, bind_ok]
      apply WP.spec_bind (place_spec of hof b false)
      intro pb hpb
      unfold codegen.semantics.holds
      have hpa' : (IScalar.cast .I128 pa).val = (nvFormat of).orderKey false a.val := by
        rw [i128_cast_of_i64, hpa]
      have hpb' : (IScalar.cast .I128 pb).val = (nvFormat of).orderKey false b.val := by
        rw [i128_cast_of_i64, hpb]
      have heq_iff : IScalar.cast .I128 pa = IScalar.cast .I128 pb ↔
          (IScalar.cast .I128 pa).val = (IScalar.cast .I128 pb).val := by
        constructor
        · intro h; rw [h]
        · intro h
          cases hca : IScalar.cast .I128 pa
          cases hcb : IScalar.cast .I128 pb
          rw [hca, hcb] at h
          exact congrArg IScalar.mk (BitVec.eq_of_toInt_eq h)
      have heq_b : decide (IScalar.cast .I128 pa = IScalar.cast .I128 pb) =
          ((IScalar.cast .I128 pa).val == (IScalar.cast .I128 pb).val) := by
        by_cases h : (IScalar.cast .I128 pa).val = (IScalar.cast .I128 pb).val
        · rw [decide_eq_true (heq_iff.mpr h), beq_iff_eq.mpr h]
        · have hn : IScalar.cast .I128 pa ≠ IScalar.cast .I128 pb := fun hc => h (heq_iff.mp hc)
          rw [decide_eq_false hn, beq_eq_false_iff_ne.mpr h]
      have hne_b : (IScalar.cast .I128 pa != IScalar.cast .I128 pb) =
          ((IScalar.cast .I128 pa).val != (IScalar.cast .I128 pb).val) := by
        by_cases h : (IScalar.cast .I128 pa).val = (IScalar.cast .I128 pb).val
        · rw [heq_iff.mpr h]; simp
        · have hn : IScalar.cast .I128 pa ≠ IScalar.cast .I128 pb := fun hc => h (heq_iff.mp hc)
          rw [bne_iff_ne.mpr hn, bne_iff_ne.mpr h]
      cases by_ <;> cases otherwise <;>
        simp [nvCmp, WP.spec_ok, ← hpa', ← hpb', IScalar.lt_equiv, IScalar.le_equiv, heq_b, hne_b]
    · rw [ite_is (rfl : true = true), WP.spec_ok]
      cases by_ <;> cases otherwise <;> simp [nvCmp, hnb']
  · rw [ite_is (rfl : true = true), WP.spec_ok]
    cases by_ <;> cases otherwise <;> simp [nvCmp, hna']

/-! ## Exact binary length, integer square root, and rounding -/

/-- `length` computes the exact binary digit length (`0` for `0`, `Nat.log2 val + 1` for `val > 0`). -/
theorem length_spec (val : Std.U128) :
    codegen.semantics.length val ⦃ r =>
      r.val = if val.val = 0 then 0 else Nat.log2 val.val + 1 ⦄ :=
  Rime.Ptx.Semantics.length_spec val

/-- `root` computes the exact integer square root `Nat.sqrt val`. -/
theorem root_spec (val : Std.U128) :
    codegen.semantics.root val ⦃ r => r.val = Nat.sqrt val.val ⦄ := by
  unfold codegen.semantics.root codegen.semantics.root_loop
  apply WP.spec_bind (U128.ShiftLeft_IScalar_spec 1#u128 63#i32 (by decide) (by decide))
  intro place0 ⟨hp0, _⟩
  have hp0_v : place0.val = 2 ^ 63 := by
    rw [hp0, show (1#u128 : Std.U128).val = 1 from rfl, show (63#i32 : Std.I32).toNat = 63 from rfl, Nat.one_shiftLeft]
    exact Nat.mod_eq_of_lt (by simp only [U128.size, U128.numBits, UScalarTy.numBits]; norm_num)
  apply loop.spec_decr_nat (fun s : Std.U128 × Std.U128 => s.2.val)
    (fun s => (s.2.val = 0 ∨ ∃ k ≤ 63, s.2.val = 2 ^ k) ∧
      s.1.val + 2 * s.2.val ≤ 2 ^ 64 ∧
      s.1.val * s.1.val ≤ val.val ∧
      (s.2.val = 0 → val.val < (s.1.val + 1) * (s.1.val + 1)) ∧
      (s.2.val > 0 → val.val < (s.1.val + 2 * s.2.val) * (s.1.val + 2 * s.2.val)))
  · rintro ⟨rt, pl⟩ ⟨hpow, hbd, hlo, hhi0, hhi⟩
    dsimp only at hpow hbd hlo hhi0 hhi ⊢
    unfold codegen.semantics.root_loop.body
    by_cases hpl : 0 < pl.val
    · rw [ite_is (show pl > 0#u128 from (UScalar.lt_equiv _ _).mpr (by simpa using hpl))]
      rcases hpow with h0 | ⟨k, hk, hpk⟩
      · omega
      apply WP.spec_bind (UScalar.add_spec (x := rt) (y := pl) (by
        simp only [UScalar.max, UScalarTy.numBits]; omega))
      intro i hi
      have hi_lt : i.val < 2 ^ 64 := by rw [hi]; omega
      apply WP.spec_bind (UScalar.mul_spec (x := i) (y := i) (by
        have : i.val * i.val < 2 ^ 64 * 2 ^ 64 := Nat.mul_lt_mul'' hi_lt hi_lt
        simp only [UScalar.max, UScalarTy.numBits]; omega))
      intro i1 hi1
      have hstep : (if i1 <= val then ok i else ok rt)
          ⦃ r1 => r1.val + pl.val ≤ 2 ^ 64 ∧ r1.val * r1.val ≤ val.val ∧
            val.val < (r1.val + pl.val) * (r1.val + pl.val) ⦄ := by
        by_cases hle : i1.val ≤ val.val
        · rw [ite_is (show i1 <= val from (UScalar.le_equiv _ _).mpr hle), WP.spec_ok]
          refine ⟨by rw [hi]; omega, by rwa [hi1] at hle, ?_⟩
          have := hhi hpl; rw [hi]; rwa [show rt.val + pl.val + pl.val = rt.val + 2 * pl.val by omega]
        · rw [ite_not (show ¬ i1 <= val from fun h => hle ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
          exact ⟨by omega, hlo, by rw [hi1, hi] at hle; omega⟩
      apply WP.spec_bind hstep
      intro r1 ⟨hr_bd, hr_lo, hr_hi⟩
      apply WP.spec_bind (U128.div_spec pl (by decide : (2#u128 : Std.U128).val ≠ 0))
      intro pl1 hpl1
      rw [WP.spec_ok]; dsimp only
      have h2 : (2#u128 : Std.U128).val = 2 := rfl
      rw [h2] at hpl1
      refine ⟨⟨?_, ?_, hr_lo, ?_, ?_⟩, ?_⟩
      · rcases k with _ | k'
        · left; rw [hpl1, hpk]; rfl
        · right; refine ⟨k', by omega, ?_⟩; rw [hpl1, hpk, Nat.pow_succ]; omega
      · rcases k with _ | k'
        · rw [hpl1, hpk]; simp; omega
        · have : 2 * pl1.val = pl.val := by rw [hpl1, hpk, Nat.pow_succ]; omega
          omega
      · intro hp10
        rcases k with _ | k'
        · rwa [hpk] at hr_hi
        · rw [hpl1, hpk, Nat.pow_succ] at hp10; have := Nat.two_pow_pos k'; omega
      · intro hp1p
        rcases k with _ | k'
        · rw [hpl1, hpk] at hp1p; omega
        · have : 2 * pl1.val = pl.val := by rw [hpl1, hpk, Nat.pow_succ]; omega
          rwa [this]
      · rw [hpl1]; omega
    · have h0 : pl.val = 0 := by omega
      rw [ite_not (show ¬ pl > 0#u128 from fun h => hpl (by simpa using (UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact Nat.eq_sqrt.mpr ⟨hlo, hhi0 h0⟩
  · dsimp only
    refine ⟨Or.inr ⟨63, le_rfl, hp0_v⟩, by rw [hp0_v]; change 0 + 2 * 2 ^ 63 ≤ 2 ^ 64; omega, Nat.zero_le _, ?_, ?_⟩
    · intro h; rw [hp0_v] at h; omega
    · intro _; rw [hp0_v]
      have : val.val < 2 ^ 128 := by scalar_tac
      change val.val < (0 + 2 * 2 ^ 63) * (0 + 2 * 2 ^ 63); omega

/-- `kept` computes `NV.Num.Rounding.shift` for every positive cut and 127-bit significand whose
rounded quotient fits in `u64`. -/
theorem kept_spec (r : codegen.semantics.Rounding) (neg : Bool) (digits : Std.U128) (cut : Std.U32) (more : Bool)
    (hcut : 0 < cut.val) (hd : digits.val < 2 ^ 127)
    (hfit : digits.val / 2 ^ cut.val + 1 < 2 ^ 64) :
    codegen.semantics.kept r neg digits cut more ⦃ out =>
      out.val = (nvRounding r).shift neg digits.val cut.val more ⦄ := by
  unfold codegen.semantics.kept NV.Num.Rounding.shift
  have hpart : (if cut > 127#u32 then ok (0#u64, digits, core.num.U128.MAX) else do
      let i ← 1#u128 <<< cut; let i1 ← digits / i; let i2 ← lift (UScalar.cast .U64 i1)
      let i3 ← digits % i; let i4 ← cut - 1#u32; let i5 ← 1#u128 <<< i4; ok (i2, i3, i5))
      ⦃ p => p.1.val = digits.val / 2 ^ cut.val ∧
        p.2.1.val = digits.val % 2 ^ cut.val ∧
        (p.2.1.val > p.2.2.val ↔ digits.val % 2 ^ cut.val > 2 ^ (cut.val - 1)) ∧
        (p.2.1.val = p.2.2.val ↔ digits.val % 2 ^ cut.val = 2 ^ (cut.val - 1)) ⦄ := by
    by_cases hbig : 127 < cut.val
    · rw [ite_is (show cut > 127#u32 from (UScalar.lt_equiv _ _).mpr (by simpa using hbig)), WP.spec_ok]
      have hlt_pow : digits.val < 2 ^ cut.val := lt_of_lt_of_le hd (Nat.pow_le_pow_right (by decide) (by omega))
      have hlt_half : digits.val < 2 ^ (cut.val - 1) := lt_of_lt_of_le hd (Nat.pow_le_pow_right (by decide) (by omega))
      have hmax : core.num.U128.MAX.val = 2 ^ 128 - 1 := by decide
      dsimp only
      refine ⟨(Nat.div_eq_of_lt hlt_pow).symm, (Nat.mod_eq_of_lt hlt_pow).symm, ?_, ?_⟩
      · rw [Nat.mod_eq_of_lt hlt_pow, hmax]; constructor <;> intro h <;> omega
      · rw [Nat.mod_eq_of_lt hlt_pow, hmax]; constructor <;> intro h <;> omega
    · rw [ite_not (show ¬ cut > 127#u32 from fun h => hbig (by simpa using (UScalar.lt_equiv _ _).mp h))]
      apply WP.spec_bind (shl1_u128 (s := cut) (by omega))
      intro i hi
      apply WP.spec_bind (U128.div_spec digits (by rw [hi]; positivity))
      intro i1 hi1
      simp only [lift, bind_ok]
      apply WP.spec_bind (U128.rem_spec digits (by rw [hi]; positivity))
      intro i3 hi3
      apply WP.spec_bind (UScalar.sub_spec (x := cut) (y := 1#u32) (by change 1 ≤ cut.val; omega))
      intro i4 ⟨hi4, _⟩
      apply WP.spec_bind (shl1_u128 (s := i4) (by rw [hi4]; change cut.val - 1 < 128; omega))
      intro i5 hi5
      rw [WP.spec_ok]; dsimp only
      have hc64 : (UScalar.cast .U64 i1).val = digits.val / 2 ^ cut.val := by
        rw [UScalar.cast_val_eq, hi1, hi]
        exact Nat.mod_eq_of_lt (by simp only [UScalarTy.numBits]; omega)
      have h5 : i5.val = 2 ^ (cut.val - 1) := by rw [hi5, hi4]; rfl
      refine ⟨hc64, by rw [hi3, hi], by rw [hi3, hi, h5], by rw [hi3, hi, h5]⟩
  apply WP.spec_bind hpart
  rintro ⟨whole, rest, half⟩ ⟨hw, hr, hgt_iff, heq_iff⟩
  dsimp only at hw hr hgt_iff heq_iff ⊢
  have hup_bet : (if rest != 0#u128 then ok true else ok more) ⦃ b => b = (rest.val != 0 || more) ⦄ := by
    by_cases h0 : rest = 0#u128
    · simp [h0, WP.spec_ok]
    · have : rest.val ≠ 0 := by intro h; apply h0; scalar_tac
      simp [h0, this, WP.spec_ok]
  apply WP.spec_bind hup_bet
  intro is_bet his_bet
  have hup_res : (match r with
      | .Nearest =>
        if rest > half then ok true
        else if rest = half then if more then ok true else do let i ← whole % 2#u64; ok (i = 1#u64)
        else ok false
      | .Zero => ok false
      | .Down => if neg then ok is_bet else ok false
      | .Up => if neg then ok false else ok is_bet)
      ⦃ b => b = (nvRounding r).up neg (digits.val / 2 ^ cut.val % 2 == 1) (digits.val % 2 ^ cut.val) cut.val more ⦄ := by
    cases r
    · -- Nearest
      simp only [nvRounding, NV.Num.Rounding.up, NV.Num.pow2_eq, decide_eq_true hcut, Bool.true_and]
      by_cases hgt : rest.val > half.val
      · rw [ite_is (show rest > half from (UScalar.lt_equiv _ _).mpr hgt), WP.spec_ok]
        have hgt' := hgt_iff.mp hgt
        simp [hgt']
      · rw [ite_not (show ¬ rest > half from fun h => hgt ((UScalar.lt_equiv _ _).mp h))]
        have hngt' : ¬ digits.val % 2 ^ cut.val > 2 ^ (cut.val - 1) := fun h => hgt (hgt_iff.mpr h)
        by_cases heq : rest.val = half.val
        · rw [ite_is (show rest = half by scalar_tac)]
          have heq' := heq_iff.mp heq
          cases more
          · simp only [Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_bind (U64.rem_spec whole (by decide : (2#u64 : Std.U64).val ≠ 0))
            intro i hi
            rw [WP.spec_ok]
            have hi' : i.val = digits.val / 2 ^ cut.val % 2 := by rw [hi, hw]; rfl
            simp only [Bool.false_or, heq', beq_self_eq_true, Bool.true_and]
            by_cases h1 : i.val = 1
            · have : i = 1#u64 := by scalar_tac
              simp [this, ← hi']
            · have : i ≠ 1#u64 := by intro he; apply h1; rw [he]; rfl
              simp [this, ← hi', h1]
          · simp [WP.spec_ok, heq']
        · rw [ite_not (show ¬ rest = half from fun h => heq (by rw [h])), WP.spec_ok]
          have hneq' : digits.val % 2 ^ cut.val ≠ 2 ^ (cut.val - 1) := fun h => heq (heq_iff.mpr h)
          simp [hngt', hneq']
    · simp [nvRounding, NV.Num.Rounding.up, WP.spec_ok]
    · cases neg <;> simp [nvRounding, NV.Num.Rounding.up, his_bet, hr, WP.spec_ok]
    · cases neg <;> simp [nvRounding, NV.Num.Rounding.up, his_bet, hr, WP.spec_ok]
  apply WP.spec_bind hup_res
  intro up1 hup1
  simp only [lift, bind_ok]
  have hcb : (UScalar.cast_fromBool .U64 up1).val = if up1 then 1 else 0 := by cases up1 <;> rfl
  apply WP.spec_mono (UScalar.add_spec (x := whole) (y := UScalar.cast_fromBool .U64 up1) (by
    rw [hw, hcb]; simp only [UScalar.max, UScalarTy.numBits]; cases up1 <;> dsimp <;> omega))
  intro out hout
  rw [hout, hw, hcb, hup1]; simp only [NV.Num.pow2_eq]; cases (nvRounding r).up _ _ _ _ _ <;> simp

private theorem i32_hcast_of_u32 (x : Std.U32) (hx : x.val < 2 ^ 31) :
    (UScalar.hcast .I32 x).val = (x.val : Int) := by
  rw [UScalar.hcast_val_eq, Int.bmod_def]
  simp only [IScalarTy.numBits, Nat.cast_pow, Nat.cast_ofNat]
  have hlt : (x.val : Int) < 2 ^ 31 := by exact_mod_cast hx
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  split_ifs with h
  · rfl
  · exfalso; apply h; omega

private theorem u32_hcast_of_i32 (x : Std.I32) (h0 : 0 ≤ x.val) :
    (IScalar.hcast .U32 x).val = x.val.toNat := by
  rw [IScalar.hcast_val_eq]
  have hlt : x.val < 2 ^ 31 := by scalar_tac
  have : (x.val % (2 ^ 32 : Int)) = x.val := Int.emod_eq_of_lt h0 (by omega)
  simp only [UScalarTy.numBits, this]

private theorem u64_hcast_of_i32 (x : Std.I32) (h0 : 0 ≤ x.val) :
    (IScalar.hcast .U64 x).val = x.val.toNat := by
  rw [IScalar.hcast_val_eq]
  have hlt : x.val < 2 ^ 31 := by scalar_tac
  have : (x.val % (2 ^ 64 : Int)) = x.val := Int.emod_eq_of_lt h0 (by omega)
  simp only [UScalarTy.numBits, this]

/-- `Format.round` refines `NV.Num.Format.round` for every 127-bit significand and bounded exponent. -/
theorem round_spec (f : codegen.semantics.Format) (hf : ValidFormat f)
    (r : codegen.semantics.Rounding) (sat : Bool) (ex : codegen.semantics.Exact)
    (hd : ex.digits.val < 2 ^ 127)
    (he_lo : -100000 ≤ ex.exponent.val) (he_hi : ex.exponent.val ≤ 100000) :
    codegen.semantics.Format.round f r sat ex ⦃ out =>
      out.val = (nvFormat f).round (nvRounding r) (if sat then .sat else .ieee)
        ex.negative ex.digits.val ex.exponent.val ex.more ⦄ := by
  unfold codegen.semantics.Format.round NV.Num.Format.round NV.Num.Format.roundWith
  have hsg : (nvFormat f).signed = true := rfl
  have hsub : (nvFormat f).subnormals = true := rfl
  have hman_eq : (nvFormat f).man = f.fraction.val := rfl
  simp only [hsg, hsub, hman_eq, Bool.and_true, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
    NV.Num.pow2_eq]
  by_cases hd0 : ex.digits = 0#u128
  · rw [ite_is hd0]
    have h0 : ex.digits.val = 0 := by rw [hd0]; rfl
    simp only [h0, ↓reduceIte]
    exact zero_spec f hf ex.negative
  · rw [ite_not hd0]
    have hd_pos : 0 < ex.digits.val := by by_contra h; apply hd0; scalar_tac
    have hd_nz : ex.digits.val ≠ 0 := by omega
    simp only [hd_nz, ↓reduceIte]
    apply WP.spec_bind (length_spec ex.digits)
    intro len hlen
    simp only [hd_nz, ↓reduceIte] at hlen
    have hlog_le : Nat.log2 ex.digits.val ≤ 126 := by
      have := (Nat.log2_lt hd_nz).mpr hd; omega
    simp only [lift, bind_ok]
    have hlen_i32 : (UScalar.hcast .I32 len).val = (Nat.log2 ex.digits.val + 1 : Int) := by
      rw [i32_hcast_of_u32 len (by omega), hlen]; push_cast; rfl
    apply WP.spec_bind (IScalar.sub_spec (x := UScalar.hcast .I32 len) (y := 1#i32)
      (by rw [hlen_i32]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _ - 1; omega)
      (by rw [hlen_i32]; simp only [IScalar.max, IScalarTy.numBits]; change _ - 1 ≤ (2 ^ 31 - 1 : Int); omega))
    intro first hfirst
    have hfirst_v : first.val = (Nat.log2 ex.digits.val : Int) := by rw [hfirst, hlen_i32]; change _ - 1 = _; omega
    apply WP.spec_bind (IScalar.add_spec (x := ex.exponent) (y := first)
      (by rw [hfirst_v]; simp only [IScalar.min, IScalarTy.numBits]; omega)
      (by rw [hfirst_v]; simp only [IScalar.max, IScalarTy.numBits]; omega))
    intro i2 hi2
    have hfrac_i32 : (UScalar.hcast .I32 f.fraction).val = (f.fraction.val : Int) :=
      i32_hcast_of_u32 f.fraction (by have := hf.man_le; omega)
    apply WP.spec_bind (IScalar.sub_spec (x := i2) (y := UScalar.hcast .I32 f.fraction)
      (by rw [hi2, hfirst_v, hfrac_i32]; have := hf.man_le; simp only [IScalar.min, IScalarTy.numBits]; omega)
      (by rw [hi2, hfirst_v, hfrac_i32]; have := hf.man_le; simp only [IScalar.max, IScalarTy.numBits]; omega))
    intro wanted hwanted
    have hwanted_v : wanted.val = ex.exponent.val + (Nat.log2 ex.digits.val : Int) - f.fraction.val := by
      rw [hwanted, hi2, hfirst_v, hfrac_i32]
    apply WP.spec_bind (least_spec f hf)
    intro i4 hi4
    have hqmin_bd : -2048 ≤ (nvFormat f).qMin ∧ (nvFormat f).qMin ≤ 10 := by
      rw [nvFormat_qMin]; have := hf.exp_le; have := hf.man_le
      have : 2 ^ (f.exponent.val - 1) ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) (by omega); omega
    have hlast_spec : (if wanted < i4 then ok i4 else ok wanted)
        ⦃ last => last.val = max wanted.val (nvFormat f).qMin ⦄ := by
      by_cases hlt : wanted.val < (nvFormat f).qMin
      · rw [ite_is (show wanted < i4 from (IScalar.lt_equiv _ _).mpr (by rwa [hi4])), WP.spec_ok, hi4]
        omega
      · rw [ite_not (show ¬ wanted < i4 from fun h => hlt (by have := (IScalar.lt_equiv _ _).mp h; rwa [hi4] at this)), WP.spec_ok]
        omega
    apply WP.spec_bind hlast_spec
    intro last hlast
    have hlast_bd : -100200 ≤ last.val ∧ last.val ≤ 100200 := by rw [hlast, hwanted_v]; have := hf.man_le; omega
    have hman_le : f.fraction.val ≤ 52 := hf.man_le
    -- Compute `kept` and match `NV.Num.Format.quantize`.
    have hkept_spec : (if last <= ex.exponent then do
        let i5 ← ex.exponent - last; let i6 ← ex.digits <<< i5; ok (UScalar.cast .U64 i6)
      else do
        let i5 ← last - ex.exponent
        codegen.semantics.kept r ex.negative ex.digits (IScalar.hcast .U32 i5) ex.more)
        ⦃ k => (k.val =
          if last.val ≤ ex.exponent.val then ex.digits.val * 2 ^ (ex.exponent.val - last.val).toNat
          else (nvRounding r).shift ex.negative ex.digits.val (last.val - ex.exponent.val).toNat ex.more) ∧
          (last.val ≤ ex.exponent.val → k.val < 2 ^ (f.fraction.val + 1)) ⦄ := by
      by_cases hle : last.val ≤ ex.exponent.val
      · rw [ite_is (show last <= ex.exponent from (IScalar.le_equiv _ _).mpr hle)]
        apply WP.spec_bind (IScalar.sub_spec (x := ex.exponent) (y := last)
          (by simp only [IScalar.min, IScalarTy.numBits]; omega)
          (by simp only [IScalar.max, IScalarTy.numBits]; omega))
        intro i5 hi5
        have hi5_le : i5.val ≤ f.fraction.val - Nat.log2 ex.digits.val := by rw [hi5]; omega
        have hi5_nn : 0 ≤ i5.val := by rw [hi5]; omega
        have hlt_pow : ex.digits.val * 2 ^ i5.val.toNat < 2 ^ (f.fraction.val + 1) := by
          have h1 := Nat.lt_log2_self (n := ex.digits.val)
          calc ex.digits.val * 2 ^ i5.val.toNat
              < 2 ^ (Nat.log2 ex.digits.val + 1) * 2 ^ i5.val.toNat := Nat.mul_lt_mul_of_pos_right h1 (Nat.two_pow_pos _)
            _ = 2 ^ (Nat.log2 ex.digits.val + 1 + i5.val.toNat) := (Nat.pow_add 2 _ _).symm
            _ ≤ 2 ^ (f.fraction.val + 1) := Nat.pow_le_pow_right (by decide) (by omega)
        have hlt64 : ex.digits.val * 2 ^ i5.val.toNat < 2 ^ 64 :=
          lt_of_lt_of_le hlt_pow (Nat.pow_le_pow_right (by decide) (by omega))
        apply WP.spec_bind (U128.ShiftLeft_IScalar_spec ex.digits i5 hi5_nn (by omega))
        intro i6 ⟨hi6, _⟩
        rw [WP.spec_ok]
        have hi6_v : i6.val = ex.digits.val * 2 ^ i5.val.toNat := by
          rw [hi6, IScalar.toNat, Nat.shiftLeft_eq]
          exact Nat.mod_eq_of_lt (lt_trans hlt64 (by simp only [U128.size, U128.numBits, UScalarTy.numBits]; norm_num))
        rw [UScalar.cast_val_eq, hi6_v, hi5]
        have hmod : ex.digits.val * 2 ^ (ex.exponent.val - last.val).toNat % 2 ^ 64 =
            ex.digits.val * 2 ^ (ex.exponent.val - last.val).toNat :=
          Nat.mod_eq_of_lt (by simpa [hi5] using hlt64)
        have hlt_pow' : ex.digits.val * 2 ^ (ex.exponent.val - last.val).toNat < 2 ^ (f.fraction.val + 1) := by
          simpa [hi5] using hlt_pow
        simp only [hle, ↓reduceIte]
        change (_ % 2 ^ 64 = _) ∧ (True → _ % 2 ^ 64 < _)
        rw [hmod]
        exact ⟨rfl, fun _ => hlt_pow'⟩
      · rw [ite_not (show ¬ last <= ex.exponent from fun h => hle ((IScalar.le_equiv _ _).mp h))]
        apply WP.spec_bind (IScalar.sub_spec (x := last) (y := ex.exponent)
          (by simp only [IScalar.min, IScalarTy.numBits]; omega)
          (by simp only [IScalar.max, IScalarTy.numBits]; omega))
        intro i5 hi5
        have hi6_v : (IScalar.hcast .U32 i5).val = (last.val - ex.exponent.val).toNat := by
          rw [u32_hcast_of_i32 i5 (by rw [hi5]; omega), hi5]
        have hcut_pos : 0 < (IScalar.hcast .U32 i5).val := by rw [hi6_v]; omega
        have hq_lt : ex.digits.val / 2 ^ (IScalar.hcast .U32 i5).val < 2 ^ (f.fraction.val + 1) := by
          apply Nat.div_lt_of_lt_mul
          have h1 := Nat.lt_log2_self (n := ex.digits.val)
          rw [← Nat.pow_add]
          exact lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by decide) (by rw [hi6_v]; omega))
        have hfit : ex.digits.val / 2 ^ (IScalar.hcast .U32 i5).val + 1 < 2 ^ 64 := by
          have : 2 ^ (f.fraction.val + 1) ≤ 2 ^ 53 := Nat.pow_le_pow_right (by decide) (by omega); omega
        apply WP.spec_mono (kept_spec r ex.negative ex.digits (IScalar.hcast .U32 i5) ex.more hcut_pos hd hfit)
        intro k hk
        simp only [hle, ↓reduceIte, IsEmpty.forall_iff, and_true]
        rw [hk, hi6_v]
    apply WP.spec_bind hkept_spec
    intro k hk_pair
    -- Match `2 << f.fraction` carry check with `quantize`.
    apply WP.spec_bind (U64.ShiftLeft_spec 2#u64 f.fraction (by omega))
    intro i5 ⟨hi5, _⟩
    have hi5_v : i5.val = 2 ^ (f.fraction.val + 1) := by
      rw [hi5, Nat.shiftLeft_eq, show (2#u64 : Std.U64).val = 2 from rfl, Nat.mul_comm, ← Nat.pow_succ]
      exact Nat.mod_eq_of_lt (by
        simpa [U64.size, U64.numBits, UScalarTy.numBits] using
          Nat.pow_lt_pow_right (by decide : 1 < 2) (show f.fraction.val + 1 < 64 by omega))
    have hcarry : (if k = i5 then do let k2 ← 1#u64 <<< f.fraction; let l2 ← last + 1#i32; ok (l2, k2)
        else ok (last, k))
        ⦃ p => (p.2.val, p.1.val) = (nvFormat f).quantize (nvRounding r).up ex.negative ex.digits.val ex.exponent.val ex.more ⦄ := by
      have hq_def : (nvFormat f).quantize (nvRounding r).up ex.negative ex.digits.val ex.exponent.val ex.more =
          if last.val ≤ ex.exponent.val then (ex.digits.val * 2 ^ (ex.exponent.val - last.val).toNat, last.val)
          else
            let t := (nvRounding r).shift ex.negative ex.digits.val (last.val - ex.exponent.val).toNat ex.more
            if t = 2 ^ (f.fraction.val + 1) then (2 ^ f.fraction.val, last.val + 1) else (t, last.val) := by
        unfold NV.Num.Format.quantize NV.Num.Rounding.shift
        simp only [NV.Num.pow2_eq, nvFormat]
        have hl_eq : max (ex.exponent.val + ↑(Nat.log2 ex.digits.val) - ↑f.fraction.val) (nvFormat f).qMin = last.val := by
          rw [hlast, hwanted_v]
        simp only [nvFormat] at hl_eq
        rw [hl_eq]
      rw [hq_def]
      by_cases hle : last.val ≤ ex.exponent.val
      · simp only [hle, ↓reduceIte] at hk_pair ⊢
        have hne : k ≠ i5 := by intro h; have hlt := hk_pair.2 trivial; rw [h, hi5_v] at hlt; exact Nat.lt_irrefl _ hlt
        rw [ite_not hne, WP.spec_ok]; exact Prod.ext hk_pair.1 rfl
      · simp only [hle, ↓reduceIte] at hk_pair ⊢
        by_cases hkeq : k = i5
        · rw [ite_is hkeq]
          have htk : (nvRounding r).shift ex.negative ex.digits.val (last.val - ex.exponent.val).toNat ex.more =
              2 ^ (f.fraction.val + 1) := by rw [← hk_pair.1, hkeq, hi5_v]
          apply WP.spec_bind (shl1_u64 (s := f.fraction) (by omega))
          intro k2 hk2
          apply WP.spec_bind (IScalar.add_spec (x := last) (y := 1#i32)
            (by simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ last.val + 1; omega)
            (by simp only [IScalar.max, IScalarTy.numBits]; change last.val + 1 ≤ (2 ^ 31 - 1 : Int); omega))
          intro l2 hl2
          rw [WP.spec_ok]; dsimp only
          simp only [htk, ↓reduceIte, Prod.mk.injEq]
          exact ⟨hk2, by rw [hl2]; rfl⟩
        · rw [ite_not hkeq, WP.spec_ok]
          have htk : (nvRounding r).shift ex.negative ex.digits.val (last.val - ex.exponent.val).toNat ex.more ≠
              2 ^ (f.fraction.val + 1) := by intro h; apply hkeq; scalar_tac
          simp only [htk, ↓reduceIte, Prod.mk.injEq]
          exact ⟨hk_pair.1, trivial⟩
    apply WP.spec_bind hcarry
    rintro ⟨last1, kept1⟩ hq_eq
    dsimp only at hq_eq ⊢
    have hq_ge : (nvFormat f).qMin ≤ last1.val := by
      have : last1.val = ((nvFormat f).quantize (nvRounding r).up ex.negative ex.digits.val ex.exponent.val ex.more).2 :=
        congrArg Prod.snd hq_eq
      rw [this]; unfold NV.Num.Format.quantize; dsimp only; split_ifs <;> omega
    have hl1_bd : last1.val ≤ 100201 := by
      have : last1.val = ((nvFormat f).quantize (nvRounding r).up ex.negative ex.digits.val ex.exponent.val ex.more).2 :=
        congrArg Prod.snd hq_eq
      rw [this]; unfold NV.Num.Format.quantize; dsimp only; split_ifs <;> omega
    apply WP.spec_bind (shl1_u64 (s := f.fraction) (by omega))
    intro i6 hi6
    have hown_spec : (if kept1 >= i6 then do
        let i7 ← last1 - i4; (IScalar.hcast .U64 i7) + 1#u64
      else ok 0#u64)
        ⦃ own => own.val = if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1 ⦄ := by
      by_cases hge : 2 ^ f.fraction.val ≤ kept1.val
      · rw [ite_is (show kept1 >= i6 from (UScalar.le_equiv _ _).mpr (by rwa [hi6]))]
        apply WP.spec_bind (IScalar.sub_spec (x := last1) (y := i4)
          (by rw [hi4]; simp only [IScalar.min, IScalarTy.numBits]; omega)
          (by rw [hi4]; simp only [IScalar.max, IScalarTy.numBits]; omega))
        intro i7 hi7
        have hi8_v : (IScalar.hcast .U64 i7).val = (last1.val - (nvFormat f).qMin).toNat := by
          rw [u64_hcast_of_i32 i7 (by rw [hi7, hi4]; omega), hi7, hi4]
        apply WP.spec_mono (UScalar.add_spec (x := IScalar.hcast .U64 i7) (y := 1#u64) (by
          rw [hi8_v]; simp only [UScalar.max, UScalarTy.numBits]; change (last1.val - (nvFormat f).qMin).toNat + 1 ≤ _; omega))
        intro own hown
        have hnl : ¬ kept1.val < 2 ^ f.fraction.val := by omega
        simp only [hnl, ↓reduceIte, hown, hi8_v]; rfl
      · rw [ite_not (show ¬ kept1 >= i6 from fun h => hge (by have := (UScalar.le_equiv _ _).mp h; rwa [hi6] at this)), WP.spec_ok]
        have hlt : kept1.val < 2 ^ f.fraction.val := by omega
        simp [hlt]
    apply WP.spec_bind hown_spec
    intro own hown
    apply WP.spec_bind (U64.rem_spec kept1 (by rw [hi6]; positivity))
    intro frac hfrac
    have hlast_bind : ∀ {P : Std.U64 × Std.U64 → Prop} {Q : Std.U64 → Prop}
        {g : Std.U64 → Std.U64 → Result Std.U64},
        codegen.semantics.Format.last f ⦃ P ⦄ →
        (∀ a b, P (a, b) → g a b ⦃ Q ⦄) →
        (do let (a, b) ← codegen.semantics.Format.last f; g a b) ⦃ Q ⦄ :=
      fun hx hg => WP.spec_bind hx (fun ⟨a, b⟩ h => hg a b h)
    apply hlast_bind (last_spec f hf)
    intro most end_ ⟨hmost, hend⟩
    dsimp only at hmost hend
    -- Rewrite goal's `quantize` pair using `hq_eq`.
    rw [hq_eq.symm]; dsimp only
    have hfrac_v : frac.val = kept1.val % 2 ^ f.fraction.val := by rw [hfrac, hi6]
    have hfrac_lt : frac.val < 2 ^ f.fraction.val := by rw [hfrac_v]; exact Nat.mod_lt _ (Nat.two_pow_pos _)
    -- Case split on `kept1 = 0` vs `kept1 > 0`.
    by_cases hk0 : kept1.val = 0
    · have hown0 : own.val = 0 := by rw [hown, hk0]; simp
      have hfr0 : frac.val = 0 := by rw [hfrac_v, hk0, Nat.zero_mod]
      have htop_ge : 1 ≤ (nvFormat f).topFinite.1 := by
        unfold NV.Num.Format.topFinite; simp only [nvFormat, NV.Num.Format.expMax, NV.Num.pow2_eq]
        have := hf.exp_ge
        have : 4 ≤ 2 ^ f.exponent.val := calc 4 = 2 ^ 2 := rfl
          _ ≤ 2 ^ f.exponent.val := Nat.pow_le_pow_right (by decide) this
        cases nvTop f.top <;> dsimp only
        · omega
        · split_ifs <;> omega
        · omega
      rw [ite_not (show ¬ own > most from fun h => by have := (UScalar.lt_equiv _ _).mp h; omega)]
      rw [ite_not (show ¬ own = most from fun h => by have : own.val = most.val := congrArg UScalar.val h; omega)]
      simp only [hk0, ↓reduceIte]
      apply WP.spec_mono (pack_spec f hf ex.negative own frac (pack_valid_lt f hf ex.negative own.val frac.val
        (by rw [hown0]; exact Nat.two_pow_pos _) hfrac_lt))
      intro out hout; rw [hout, hown0, hfr0]; rfl
    · simp only [hk0, ↓reduceIte]
      have hown_eq : own.val = if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1 := hown
      by_cases hov1 : most.val < own.val
      · rw [ite_is (show own > most from (UScalar.lt_equiv _ _).mpr hov1)]
        have hov_nv : (if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1) >
            (nvFormat f).topFinite.1 := by omega
        rw [ite_is (Or.inl hov_nv)]
        exact beyond_spec f hf r sat ex.negative
      · rw [ite_not (show ¬ own > most from fun h => hov1 ((UScalar.lt_equiv _ _).mp h))]
        by_cases heqm : own.val = most.val
        · rw [ite_is (show own = most by scalar_tac)]
          by_cases hov2 : end_.val < frac.val
          · rw [ite_is (show frac > end_ from (UScalar.lt_equiv _ _).mpr hov2)]
            have hov_nv : (if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1) =
                (nvFormat f).topFinite.1 ∧ kept1.val % 2 ^ f.fraction.val > (nvFormat f).topFinite.2 := by omega
            rw [ite_is (Or.inr hov_nv)]
            exact beyond_spec f hf r sat ex.negative
          · rw [ite_not (show ¬ frac > end_ from fun h => hov2 ((UScalar.lt_equiv _ _).mp h))]
            have hnot_ov : ¬ ((if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1) >
                (nvFormat f).topFinite.1 ∨
                ((if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1) =
                  (nvFormat f).topFinite.1 ∧ kept1.val % 2 ^ f.fraction.val > (nvFormat f).topFinite.2)) := by omega
            have hown_lt : own.val < 2 ^ f.exponent.val := by
              have := topFinite_exp_lt f; omega
            rw [ite_not hnot_ov]
            apply WP.spec_mono (pack_spec f hf ex.negative own frac (pack_valid_lt f hf ex.negative own.val frac.val hown_lt hfrac_lt))
            intro out hout; rw [hout, hown_eq, hfrac_v]
        · rw [ite_not (show ¬ own = most from fun h => heqm (by rw [h]))]
          have hnot_ov : ¬ ((if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1) >
              (nvFormat f).topFinite.1 ∨
              ((if kept1.val < 2 ^ f.fraction.val then 0 else (last1.val - (nvFormat f).qMin).toNat + 1) =
                (nvFormat f).topFinite.1 ∧ kept1.val % 2 ^ f.fraction.val > (nvFormat f).topFinite.2)) := by omega
          have hown_lt : own.val < 2 ^ f.exponent.val := by
            have := topFinite_exp_lt f; omega
          rw [ite_not hnot_ov]
          apply WP.spec_mono (pack_spec f hf ex.negative own frac (pack_valid_lt f hf ex.negative own.val frac.val hown_lt hfrac_lt))
          intro out hout; rw [hout, hown_eq, hfrac_v]

/-! ## Sticky-bit rounding invariance (for `sum`, `add`, `sub`, `fma`) -/

/-- Replacing low discarded bits `rem ∈ (0, 2^d)` by a sticky flag preserves `NV.Num.Format.round`
whenever `m_s` has more than `f.man` bits below its MSB (so at least one bit is discarded from `m_s`). -/
theorem round_sticky_div (f : NV.Num.Format) (r : NV.Num.Rounding) (ovf : NV.Num.Overflow)
    (neg : Bool) (m_s rem d : Nat) (e_s : Int)
    (hm : 0 < m_s) (hd : 0 < d) (hrem_pos : 0 < rem) (hrem_lt : rem < 2 ^ d)
    (hcut : f.man < Nat.log2 m_s) :
    f.round r ovf neg (m_s * 2 ^ d + rem) (e_s - d) false = f.round r ovf neg m_s e_s true := by
  have hm_nz : m_s ≠ 0 := by omega
  have hbig_nz : m_s * 2 ^ d + rem ≠ 0 := by positivity
  have hlog : Nat.log2 (m_s * 2 ^ d + rem) = Nat.log2 m_s + d := by
    apply NV.Num.log2_eq
    · rw [Nat.pow_add]; have := Nat.mul_le_mul_right (2 ^ d) (Nat.log2_self_le hm_nz); omega
    · rw [show Nat.log2 m_s + d + 1 = (Nat.log2 m_s + 1) + d by omega, Nat.pow_add]
      have h1 : m_s + 1 ≤ 2 ^ (Nat.log2 m_s + 1) := Nat.lt_log2_self (n := m_s)
      have h2 := Nat.mul_le_mul_right (2 ^ d) h1
      rw [Nat.add_mul, Nat.one_mul] at h2; omega
  unfold NV.Num.Format.round NV.Num.Format.roundWith
  simp only [hm_nz, hbig_nz, ↓reduceIte]
  suffices hq : f.quantize r.up (neg && f.signed) (m_s * 2 ^ d + rem) (e_s - d) false =
      f.quantize r.up (neg && f.signed) m_s e_s true by rw [hq]
  unfold NV.Num.Format.quantize
  simp only [NV.Num.pow2_eq, hlog]
  have hq_eq : max (e_s - ↑d + ↑(Nat.log2 m_s + d) - ↑f.man) f.qMin =
      max (e_s + ↑(Nat.log2 m_s) - ↑f.man) f.qMin := by congr 1; omega
  rw [hq_eq]
  generalize hQ : max (e_s + ↑(Nat.log2 m_s) - ↑f.man) f.qMin = q
  have hq_gt : e_s < q := by omega
  have hnot1 : ¬ q ≤ e_s - ↑d := by omega
  have hnot2 : ¬ q ≤ e_s := by omega
  simp only [hnot1, hnot2, ↓reduceIte]
  set k := (q - e_s).toNat
  have hk_pos : 0 < k := by omega
  have hkd : (q - (e_s - ↑d)).toNat = k + d := by omega
  rw [hkd]
  have hdiv : (m_s * 2 ^ d + rem) / 2 ^ (k + d) = m_s / 2 ^ k := by
    rw [Nat.pow_add, Nat.mul_comm (2 ^ k), ← Nat.div_div_eq_div_mul, Nat.mul_comm m_s,
      Nat.mul_add_div (Nat.two_pow_pos d), Nat.div_eq_of_lt hrem_lt, Nat.add_zero]
  have hmod : (m_s * 2 ^ d + rem) % 2 ^ (k + d) = (m_s % 2 ^ k) * 2 ^ d + rem := by
    have hsplit : m_s * 2 ^ d + rem = (m_s / 2 ^ k) * 2 ^ (k + d) + ((m_s % 2 ^ k) * 2 ^ d + rem) := by
      have hdm := Nat.div_add_mod m_s (2 ^ k)
      rw [Nat.pow_add, ← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul, Nat.mul_comm (m_s / 2 ^ k), hdm]
    have hlt : (m_s % 2 ^ k) * 2 ^ d + rem < 2 ^ (k + d) := by
      have := Nat.mod_lt m_s (Nat.two_pow_pos k)
      have h1 := Nat.mul_le_mul_right (2 ^ d) (show m_s % 2 ^ k + 1 ≤ 2 ^ k by omega)
      rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add] at h1; omega
    rw [hsplit, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt]
  rw [hdiv, hmod]
  -- Compare `r.up` on `((m_s % 2^k) * 2^d + rem, k + d, false)` vs `(m_s % 2^k, k, true)`.
  have hup : r.up (neg && f.signed) (m_s / 2 ^ k % 2 == 1) ((m_s % 2 ^ k) * 2 ^ d + rem) (k + d) false =
      r.up (neg && f.signed) (m_s / 2 ^ k % 2 == 1) (m_s % 2 ^ k) k true := by
    have hh : 2 ^ (k + d - 1) = 2 ^ (k - 1) * 2 ^ d := by rw [← Nat.pow_add]; congr 1; omega
    have hD := Nat.two_pow_pos d
    generalize hH : 2 ^ (k - 1) = H at hh
    generalize hρ : m_s % 2 ^ k = ρ
    have hnz : (ρ * 2 ^ d + rem != 0) = true := by simp; omega
    have hk0 : decide (k > 0) = true := decide_eq_true hk_pos
    have hkd0 : decide (k + d > 0) = true := decide_eq_true (by omega)
    cases r
    · -- rn
      simp only [NV.Num.Rounding.up, NV.Num.pow2_eq, hh, hH, hk0, hkd0, Bool.true_and, Bool.true_or, Bool.false_or]
      rcases Nat.lt_trichotomy ρ H with h | h | h
      · have hlt_m : ρ * 2 ^ d + rem < H * 2 ^ d := by
          have := Nat.mul_le_mul_right (2 ^ d) (show ρ + 1 ≤ H by omega); rw [Nat.add_mul, Nat.one_mul] at this; omega
        rw [decide_eq_false (by omega : ¬ ρ * 2 ^ d + rem > H * 2 ^ d),
          beq_eq_false_iff_ne.mpr (by omega : ρ * 2 ^ d + rem ≠ H * 2 ^ d),
          decide_eq_false (by omega : ¬ ρ > H), beq_eq_false_iff_ne.mpr (by omega : ρ ≠ H)]; rfl
      · subst h
        rw [decide_eq_true (by omega : ρ * 2 ^ d + rem > ρ * 2 ^ d),
          decide_eq_false (by omega : ¬ ρ > ρ), beq_self_eq_true]; rfl
      · have hgt_m : ρ * 2 ^ d + rem > H * 2 ^ d := by
          have := Nat.mul_le_mul_right (2 ^ d) (show H + 1 ≤ ρ by omega); rw [Nat.add_mul, Nat.one_mul] at this; omega
        rw [decide_eq_true (by omega : ρ * 2 ^ d + rem > H * 2 ^ d),
          decide_eq_true (by omega : ρ > H)]; rfl
    · -- rna
      simp only [NV.Num.Rounding.up, NV.Num.pow2_eq, hh, hH, hk0, hkd0, Bool.true_and]
      rcases Nat.lt_or_ge ρ H with h | h
      · have hlt_m : ρ * 2 ^ d + rem < H * 2 ^ d := by
          have := Nat.mul_le_mul_right (2 ^ d) (show ρ + 1 ≤ H by omega); rw [Nat.add_mul, Nat.one_mul] at this; omega
        rw [decide_eq_false (by omega : ¬ ρ * 2 ^ d + rem ≥ H * 2 ^ d), decide_eq_false (by omega : ¬ ρ ≥ H)]
      · have hge_m : ρ * 2 ^ d + rem ≥ H * 2 ^ d := by
          have := Nat.mul_le_mul_right (2 ^ d) h; omega
        rw [decide_eq_true hge_m, decide_eq_true h]
    · rfl
    · simp only [NV.Num.Rounding.up, hnz, Bool.or_true, Bool.or_false]
    · simp only [NV.Num.Rounding.up, hnz, Bool.or_true, Bool.or_false]
  rw [hup]

/-! ## Conversions: `convert`, `whole`, `float_to_int`, `int_to_float` -/

private theorem decode_fin_bounds (f : codegen.semantics.Format) (hf : ValidFormat f) (a : Std.U64)
    (n : Bool) (m : Nat) (e : Int) (hd : (nvFormat f).decode a.val = .fin n m e) :
    m < 2 ^ (f.fraction.val + 1) ∧ -2048 ≤ e ∧ e ≤ 2048 := by
  unfold NV.Num.Format.decode at hd
  simp only [NV.Num.Format.fields, NV.Num.pow2_eq, nvFormat, Nat.pow_zero, Nat.div_one, and_true] at hd
  have hfr_lt := Nat.mod_lt a.val (Nat.two_pow_pos f.fraction.val)
  have hex_lt := Nat.mod_lt (a.val / 2 ^ f.fraction.val) (Nat.two_pow_pos f.exponent.val)
  have hex_le : 2 ^ f.exponent.val ≤ 2 ^ 11 := Nat.pow_le_pow_right (by decide) hf.exp_le
  have hqmin_bd : -2048 ≤ (nvFormat f).qMin ∧ (nvFormat f).qMin ≤ 10 := by
    rw [nvFormat_qMin]; have := hf.exp_le; have := hf.man_le
    have : 2 ^ (f.exponent.val - 1) ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) (by omega); omega
  have hbias_bd : (nvFormat f).bias ≤ 1023 := by
    rw [nvFormat_bias]; have := hf.exp_le
    have : 2 ^ (f.exponent.val - 1) ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) (by omega); omega
  split_ifs at hd <;> cases hd
  · refine ⟨lt_trans hfr_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) (by omega)), ?_, ?_⟩
    · simp only [nvFormat] at hqmin_bd; omega
    · simp only [nvFormat] at hqmin_bd; omega
  · refine ⟨by rw [Nat.pow_succ]; omega, ?_, ?_⟩
    · simp only [nvFormat] at hbias_bd; have := hf.man_le; omega
    · simp only [nvFormat] at hbias_bd; omega

/-- `convert` is nvgpu-lean's `NV.Num.cvt` (`ftz = sat = relu = pzo = false`, `satfinite = saturates`). -/
theorem convert_refines (from_ to_ : codegen.semantics.Format) (r : codegen.semantics.Rounding)
    (sat : Bool) (a : Std.U64) (hfrom : ValidFormat from_) (hto : ValidFormat to_) :
    codegen.semantics.convert from_ to_ r sat a ⦃ out =>
      out.val = NV.Num.cvt (nvFormat from_) (nvFormat to_) (nvRounding r) { satfinite := sat } a.val ⦄ := by
  unfold codegen.semantics.convert NV.Num.cvt NV.Num.Format.decodeIn
  simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (decode_spec from_ hfrom a)
  intro x ⟨hx, hx_neg⟩
  cases hd : (nvFormat from_).decode a.val <;> rw [hd] at hx
  · -- Nan
    simp only [valMatches] at hx; rw [hx]
    apply WP.spec_bind (width_spec from_ hfrom)
    intro wf hwf
    have hwf_eq : wf.val = 1 + from_.exponent.val + from_.fraction.val := by rw [hwf, nvFormat_width]
    by_cases hf32 : wf = 32#u32
    · rw [ite_is hf32]
      have hfrom32 : nvFormat from_ = .f32 := hfrom.f32_iff.mp (by rw [← hwf_eq, hf32]; rfl)
      apply WP.spec_bind (width_spec to_ hto)
      intro wt hwt
      have hwt_eq : wt.val = 1 + to_.exponent.val + to_.fraction.val := by rw [hwt, nvFormat_width]
      by_cases ht64 : wt = 64#u32
      · rw [ite_is ht64]
        have hto64 : nvFormat to_ = .f64 := hto.f64_iff.mp (by rw [← hwt_eq, ht64]; rfl)
        simp only [hfrom32, hto64, beq_self_eq_true, Bool.and_true, Bool.true_or, Bool.not_false, ↓reduceIte]
        apply WP.spec_bind (most_spec to_ hto)
        intro i2 hi2
        apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 23#i32 (by decide) (by decide))
        intro i3 ⟨hi3, _⟩
        have hi3_v : i3.val = 2 ^ 23 := by
          rw [hi3, show (1#u64 : Std.U64).val = 1 from rfl, show (23#i32 : Std.I32).toNat = 23 from rfl, Nat.one_shiftLeft]
          exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
        apply WP.spec_bind (U64.rem_spec a (by rw [hi3_v]; positivity))
        intro i4 hi4
        apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 29#i32 (by decide) (by decide))
        intro i5 ⟨hi5, _⟩
        have hi5_v : i5.val = 2 ^ 29 := by
          rw [hi5, show (1#u64 : Std.U64).val = 1 from rfl, show (29#i32 : Std.I32).toNat = 29 from rfl, Nat.one_shiftLeft]
          exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
        have hi4_lt : i4.val < 2 ^ 23 := by rw [hi4, hi3_v]; exact Nat.mod_lt _ (by decide)
        apply WP.spec_bind (UScalar.mul_spec (x := i4) (y := i5) (by
          rw [hi5_v]; simp only [UScalar.max, UScalarTy.numBits]; omega))
        intro i6 hi6
        apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 51#i32 (by decide) (by decide))
        intro i7 ⟨hi7, _⟩
        have hi7_v : i7.val = 2 ^ 51 := by
          rw [hi7, show (1#u64 : Std.U64).val = 1 from rfl, show (51#i32 : Std.I32).toNat = 51 from rfl, Nat.one_shiftLeft]
          exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
        simp only [lift, bind_ok]
        have hi8_lt : (i6 ||| i7).val < 2 ^ to_.fraction.val := by
          have hman : to_.fraction.val = 52 := by
            have := congrArg NV.Num.Format.man hto64; simpa [nvFormat, NV.Num.Format.f64] using this
          rw [hman, UScalar.val_or, hi6, hi4, hi3_v, hi5_v, hi7_v]
          have h1 : a.val % 2 ^ 23 * 2 ^ 29 < 2 ^ 52 := by
            have := Nat.mod_lt a.val (by decide : 0 < 2 ^ 23); omega
          exact Nat.or_lt_two_pow h1 (by decide)
        apply WP.spec_mono (pack_spec to_ hto x.negative i2 (i6 ||| i7) (pack_valid_lt to_ hto x.negative i2.val _
          (by rw [hi2, nvFormat_expMax]; have := Nat.two_pow_pos to_.exponent.val; omega) hi8_lt))
        intro out hout
        rw [hout, hi2, UScalar.val_or, hi6, hi4, hi3_v, hi5_v, hi7_v, hx_neg, hfrom32, hto64]
        simp [NV.Num.nanAcross, NV.Num.Format.isNeg, NV.Num.Format.fields, NV.Num.Format.f32, NV.Num.Format.f64,
          NV.Num.Format.width]
      · rw [ite_not ht64]
        have hto_ne64 : nvFormat to_ ≠ .f64 := by intro h; apply ht64; have := hto.f64_iff.mpr h; scalar_tac
        have hne64 : wf ≠ 64#u32 := by rw [hf32]; decide
        rw [ite_not hne64]
        have hf32_ne64 : (NV.Num.Format.f32 == .f64) = false := by decide
        have hcond : (((nvFormat from_ == .f32 && nvFormat to_ == .f64) ||
            (nvFormat from_ == .f64 && nvFormat to_ == .f32)) && !false && !false) = false := by
          simp [hfrom32, hto_ne64, hf32_ne64]
        rw [hcond]; simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.cvtVal, NV.Num.CvtOpts.finish,
          NV.Num.Format.flushResult, Bool.false_and]
        exact nan_spec to_ hto
    · rw [ite_not hf32]
      have hfrom_ne32 : nvFormat from_ ≠ .f32 := by intro h; apply hf32; have := hfrom.f32_iff.mpr h; scalar_tac
      by_cases hf64 : wf = 64#u32
      · rw [ite_is hf64]
        have hfrom64 : nvFormat from_ = .f64 := hfrom.f64_iff.mp (by rw [← hwf_eq, hf64]; rfl)
        apply WP.spec_bind (width_spec to_ hto)
        intro wt hwt
        have hwt_eq : wt.val = 1 + to_.exponent.val + to_.fraction.val := by rw [hwt, nvFormat_width]
        by_cases ht32 : wt = 32#u32
        · rw [ite_is ht32]
          have hto32 : nvFormat to_ = .f32 := hto.f32_iff.mp (by rw [← hwt_eq, ht32]; rfl)
          simp only [hfrom64, hto32, beq_self_eq_true, Bool.and_true, Bool.or_true, Bool.not_false, ↓reduceIte]
          apply WP.spec_bind (most_spec to_ hto)
          intro i2 hi2
          apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 52#i32 (by decide) (by decide))
          intro i3 ⟨hi3, _⟩
          have hi3_v : i3.val = 2 ^ 52 := by
            rw [hi3, show (1#u64 : Std.U64).val = 1 from rfl, show (52#i32 : Std.I32).toNat = 52 from rfl, Nat.one_shiftLeft]
            exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
          apply WP.spec_bind (U64.rem_spec a (by rw [hi3_v]; positivity))
          intro i4 hi4
          apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 29#i32 (by decide) (by decide))
          intro i5 ⟨hi5, _⟩
          have hi5_v : i5.val = 2 ^ 29 := by
            rw [hi5, show (1#u64 : Std.U64).val = 1 from rfl, show (29#i32 : Std.I32).toNat = 29 from rfl, Nat.one_shiftLeft]
            exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
          apply WP.spec_bind (U64.div_spec i4 (by rw [hi5_v]; positivity))
          intro i6 hi6
          apply WP.spec_bind (U64.ShiftLeft_IScalar_spec 1#u64 22#i32 (by decide) (by decide))
          intro i7 ⟨hi7, _⟩
          have hi7_v : i7.val = 2 ^ 22 := by
            rw [hi7, show (1#u64 : Std.U64).val = 1 from rfl, show (22#i32 : Std.I32).toNat = 22 from rfl, Nat.one_shiftLeft]
            exact Nat.mod_eq_of_lt (by simp only [U64.size, U64.numBits, UScalarTy.numBits]; norm_num)
          simp only [lift, bind_ok]
          have hi8_lt : (i6 ||| i7).val < 2 ^ to_.fraction.val := by
            have hman : to_.fraction.val = 23 := by
              have := congrArg NV.Num.Format.man hto32; simpa [nvFormat, NV.Num.Format.f32] using this
            rw [hman, UScalar.val_or, hi6, hi4, hi3_v, hi5_v, hi7_v]
            have h1 : a.val % 2 ^ 52 / 2 ^ 29 < 2 ^ 23 := by
              have := Nat.mod_lt a.val (by decide : 0 < 2 ^ 52); omega
            exact Nat.or_lt_two_pow h1 (by decide)
          apply WP.spec_mono (pack_spec to_ hto x.negative i2 (i6 ||| i7) (pack_valid_lt to_ hto x.negative i2.val _
            (by rw [hi2, nvFormat_expMax]; have := Nat.two_pow_pos to_.exponent.val; omega) hi8_lt))
          intro out hout
          rw [hout, hi2, UScalar.val_or, hi6, hi4, hi3_v, hi5_v, hi7_v, hx_neg, hfrom64, hto32]
          simp [NV.Num.nanAcross, NV.Num.Format.isNeg, NV.Num.Format.fields, NV.Num.Format.f32, NV.Num.Format.f64,
            NV.Num.Format.width]
        · rw [ite_not ht32]
          have hto_ne32 : nvFormat to_ ≠ .f32 := by intro h; apply ht32; have := hto.f32_iff.mpr h; scalar_tac
          have hf64_ne32 : (NV.Num.Format.f64 == .f32) = false := by decide
          have hcond : (((nvFormat from_ == .f32 && nvFormat to_ == .f64) ||
              (nvFormat from_ == .f64 && nvFormat to_ == .f32)) && !false && !false) = false := by
            simp [hfrom64, hto_ne32, hf64_ne32]
          rw [hcond]; simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.cvtVal, NV.Num.CvtOpts.finish,
            NV.Num.Format.flushResult, Bool.false_and]
          exact nan_spec to_ hto
      · rw [ite_not hf64]
        have hfrom_ne64 : nvFormat from_ ≠ .f64 := by intro h; apply hf64; have := hfrom.f64_iff.mpr h; scalar_tac
        have hcond : (((nvFormat from_ == .f32 && nvFormat to_ == .f64) ||
            (nvFormat from_ == .f64 && nvFormat to_ == .f32)) && !false && !false) = false := by
          simp [hfrom_ne32, hfrom_ne64]
        rw [hcond]; simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.cvtVal, NV.Num.CvtOpts.finish,
          NV.Num.Format.flushResult, Bool.false_and]
        exact nan_spec to_ hto
  · -- Inf
    rename_i neg
    simp only [valMatches] at hx; rw [hx.1, hx.2]
    simp only [NV.Num.cvtVal, NV.Num.CvtOpts.finish, NV.Num.Format.flushResult, Bool.false_and,
      Bool.false_eq_true, ↓reduceIte, NV.Num.Format.encode]
    have hinf_eq : (if (decide ((nvFormat to_).special = .ieee) &&
          ((if sat then NV.Num.Overflow.sat else .ieee) != .sat)) = true
        then (nvFormat to_).inf neg
        else (nvFormat to_).overflow (if sat then .sat else .ieee) true neg) =
        (nvFormat to_).overflow (if sat then .sat else .ieee) true neg := by
      cases sat <;> cases hsp : (nvFormat to_).special <;> simp [NV.Num.Format.overflow, hsp]
    rw [hinf_eq]
    simpa [nvRounding, NV.Num.Rounding.away] using beyond_spec to_ hto .Nearest sat neg
  · -- Fin
    rename_i neg m e
    obtain ⟨hm_lt, he_lo, he_hi⟩ := decode_fin_bounds from_ hfrom a neg m e hd
    simp only [valMatches] at hx; rcases hx with ⟨hk, hneg, hm_eq, he_eq⟩
    rw [hk]
    unfold codegen.semantics.exact
    simp only [lift, bind_ok, NV.Num.cvtVal, NV.Num.CvtOpts.finish, NV.Num.Format.flushResult,
      Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    have hd_u128 : (UScalar.cast .U128 x.digits).val = m := by
      rw [UScalar.cast_val_eq, hm_eq]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hm_lt
        (Nat.pow_le_pow_right (by decide) (by have := hfrom.man_le; simp only [UScalarTy.numBits]; omega)))
    have hd_lt : (UScalar.cast .U128 x.digits).val < 2 ^ 127 := by
      rw [hd_u128]; exact lt_of_lt_of_le hm_lt (Nat.pow_le_pow_right (by decide) (by have := hfrom.man_le; omega))
    apply WP.spec_mono (round_spec to_ hto r sat _ hd_lt (by rw [he_eq]; omega) (by rw [he_eq]; omega))
    intro out hout; rw [hout, hneg, hd_u128, he_eq]

/-- `whole` is nvgpu-lean's `NV.Num.roundInt` (`ftz = false`) on every in-width encoding. -/
theorem whole_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a : Std.U64)
    (hof : ValidFormat of) (ha : a.val < 2 ^ (nvFormat of).width) :
    codegen.semantics.whole of r a ⦃ out =>
      out.val = NV.Num.roundInt (nvFormat of) (nvRounding r) false a.val ⦄ := by
  unfold codegen.semantics.whole NV.Num.roundInt NV.Num.Format.decodeIn
  simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.Format.flushResult]
  apply WP.spec_bind (decode_spec of hof a)
  intro x ⟨hx, _⟩
  cases hd : (nvFormat of).decode a.val <;> rw [hd] at hx
  · simp only [valMatches] at hx; rw [hx]
    have hnan : (nvFormat of).isNaN a.val = true := by simp [NV.Num.Format.isNaN, hd]
    exact nan_of_spec of hof a hnan
  · rename_i neg
    simp only [valMatches] at hx; rw [hx.1, WP.spec_ok]
    -- In-width encoding decoding to `.inf neg` equals `(nvFormat of).inf neg`.
    unfold NV.Num.Format.decode at hd
    simp only [NV.Num.Format.fields, NV.Num.pow2_eq, nvFormat, Nat.pow_zero, Nat.div_one, and_true] at hd
    split_ifs at hd with h1 h2
    · cases hd
      simp only [NV.Num.Format.inf, NV.Num.Format.pack, NV.Num.Format.signBit, NV.Num.Format.width,
        NV.Num.Format.expMax, NV.Num.pow2_eq, nvFormat, Bool.true_and, Bool.and_true, ite_true,
        Nat.add_zero, Nat.pow_zero, Nat.mul_one]
      have hdm : a.val = (a.val / 2 ^ (of.exponent.val + of.fraction.val)) * 2 ^ (of.exponent.val + of.fraction.val) +
          (a.val / 2 ^ of.fraction.val % 2 ^ of.exponent.val) * 2 ^ of.fraction.val + a.val % 2 ^ of.fraction.val := by
        have h0 := (Nat.div_add_mod a.val (2 ^ (of.exponent.val + of.fraction.val))).symm
        rw [nat_mod_pow_add a.val of.exponent.val of.fraction.val,
          Nat.mul_comm (2 ^ (of.exponent.val + of.fraction.val)), ← Nat.add_assoc] at h0
        exact h0
      have hq_lt : a.val / 2 ^ (of.exponent.val + of.fraction.val) < 2 := by
        rw [nvFormat_width] at ha
        have hpow2 : 2 ^ (1 + of.exponent.val + of.fraction.val) = 2 ^ (of.exponent.val + of.fraction.val) * 2 := by
          rw [show 1 + of.exponent.val + of.fraction.val = (of.exponent.val + of.fraction.val) + 1 by omega, Nat.pow_succ]
        exact Nat.div_lt_of_lt_mul (by rwa [← hpow2])
      have hw1 : 1 + of.exponent.val + of.fraction.val - 1 = of.exponent.val + of.fraction.val := by omega
      rw [hw1]
      have hq_cases : a.val / 2 ^ (of.exponent.val + of.fraction.val) = 0 ∨
          a.val / 2 ^ (of.exponent.val + of.fraction.val) = 1 := by
        generalize a.val / 2 ^ (of.exponent.val + of.fraction.val) = q at hq_lt ⊢; omega
      rcases hq_cases with hq0 | hq1
      · rw [hq0]; simp only [Nat.zero_mod, show (0 == 1) = false from rfl, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        rw [hdm, hq0, h1.1, h2]; simp [NV.Num.Format.expMax]
      · rw [hq1]; simp only [Nat.one_mod, show (1 == 1) = true from rfl, ↓reduceIte]
        rw [hdm, hq1, h1.1, h2]; simp [NV.Num.Format.expMax]
  · rename_i neg m e
    obtain ⟨hm_lt, he_lo, he_hi⟩ := decode_fin_bounds of hof a neg m e hd
    simp only [valMatches] at hx; rcases hx with ⟨hk, hneg, hm_eq, he_eq⟩
    rw [hk]
    by_cases hneg_e : e < 0
    · rw [ite_is (show x.exponent < 0#i32 from (IScalar.lt_equiv _ _).mpr (by rw [he_eq]; exact hneg_e))]
      have hnot_ge : ¬ e ≥ 0 := by omega
      simp only [hnot_ge, ↓reduceIte, lift, bind_ok]
      apply WP.spec_bind (IScalar.neg_step x.exponent (by rw [he_eq]; simp only [IScalar.min, IScalarTy.numBits]; omega))
      intro i1 hi1
      have hi2_v : (IScalar.hcast .U32 i1).val = (-e).toNat := by
        rw [u32_hcast_of_i32 i1 (by rw [hi1, he_eq]; omega), hi1, he_eq]
      have hm_u128 : (UScalar.cast .U128 x.digits).val = m := by
        rw [UScalar.cast_val_eq, hm_eq]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hm_lt
          (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; simp only [UScalarTy.numBits]; omega)))
      have hm_lt127 : (UScalar.cast .U128 x.digits).val < 2 ^ 127 := by
        rw [hm_u128]; exact lt_of_lt_of_le hm_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
      have hfit : (UScalar.cast .U128 x.digits).val / 2 ^ (IScalar.hcast .U32 i1).val + 1 < 2 ^ 64 := by
        rw [hm_u128]; have : m / 2 ^ (IScalar.hcast .U32 i1).val ≤ m := Nat.div_le_self _ _
        have : 2 ^ (of.fraction.val + 1) ≤ 2 ^ 53 := Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega); omega
      apply WP.spec_bind (kept_spec r x.negative (UScalar.cast .U128 x.digits) (IScalar.hcast .U32 i1) false
        (by rw [hi2_v]; omega) hm_lt127 hfit)
      intro i3 hi3
      have hi3_u128 : (UScalar.cast .U128 i3).val = i3.val := by
        rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (lt_trans (by scalar_tac : i3.val < 2 ^ 64)
          (by simp only [UScalarTy.numBits]; norm_num))
      apply WP.spec_mono (round_spec of hof .Zero false _
        (by rw [hi3_u128]; exact lt_trans (by scalar_tac : i3.val < 2 ^ 64) (by norm_num))
        (by change (-100000 : Int) ≤ 0; decide) (by change (0 : Int) ≤ 100000; decide))
      intro out hout
      rw [hout, hneg, hi3_u128, hi3, hm_u128, hi2_v, hneg]; rfl
    · rw [ite_not (show ¬ x.exponent < 0#i32 from fun h => hneg_e (by have := (IScalar.lt_equiv _ _).mp h; rwa [he_eq] at this)), WP.spec_ok]
      have hge : e ≥ 0 := by omega
      simp [hge]

/-- `int_to_float` is nvgpu-lean's `NV.Num.ofInt` for every scalar integer width (`8, 16, 32, 64`). -/
theorem int_to_float_refines (to_ : codegen.semantics.Format) (r : codegen.semantics.Rounding)
    (signed : Bool) (width : Std.U32) (a : Std.U64)
    (hto : ValidFormat to_) (hw : Rime.Ptx.Semantics.IntWidth width.val) :
    codegen.semantics.int_to_float to_ r signed width a ⦃ out =>
      out.val = NV.Num.ofInt (nvFormat to_) (nvRounding r) signed width.val a.val ⦄ := by
  unfold codegen.semantics.int_to_float NV.Num.ofInt
  apply WP.spec_bind (Rime.Ptx.Semantics.number_spec signed width a hw)
  intro val hval
  have hv_eq : val.val = NV.Num.intOfBits signed width.val a.val := by
    rw [hval]; unfold NV.Num.intOfBits
    simp only [NV.Num.pow2_eq]
    have hw_le := hw.le_64
    cases signed
    · rw [Rime.Ptx.Semantics.toInt_unsigned width.val (UInt64.ofNat a.val) hw_le,
        UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by scalar_tac : a.val < 2 ^ 64)]
      simp
    · rw [Rime.Ptx.Semantics.toInt_signed width.val hw (UInt64.ofNat a.val),
        UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by scalar_tac : a.val < 2 ^ 64)]
      simp only [Bool.true_and]
      by_cases h : a.val % 2 ^ width.val ≥ 2 ^ (width.val - 1)
      · simp [h]
      · simp [h]
  unfold core.num.I128.unsigned_abs
  simp only [bind_ok]
  have hnat : (UScalar.mk (BitVec.ofNat UScalarTy.U128.numBits val.val.natAbs) : Std.U128).val = val.val.natAbs := by
    show (BitVec.ofNat 128 val.val.natAbs).toNat = val.val.natAbs
    rw [BitVec.toNat_ofNat]; apply Nat.mod_eq_of_lt
    have hbd := Rime.Ptx.Semantics.toInt_bounds signed width.val hw (UInt64.ofNat a.val)
    rw [← hval] at hbd
    have : (2 : Int) ^ width.val ≤ 2 ^ 64 := pow_le_pow_right₀ (by norm_num) hw.le_64
    omega
  have hlt127 : (UScalar.mk (BitVec.ofNat UScalarTy.U128.numBits val.val.natAbs) : Std.U128).val < 2 ^ 127 := by
    rw [hnat]
    have hbd := Rime.Ptx.Semantics.toInt_bounds signed width.val hw (UInt64.ofNat a.val)
    rw [← hval] at hbd
    have : (2 : Int) ^ width.val ≤ 2 ^ 64 := pow_le_pow_right₀ (by norm_num) hw.le_64
    omega
  apply WP.spec_mono (round_spec to_ hto r false _ hlt127
    (by change (-100000 : Int) ≤ 0; decide) (by change (0 : Int) ≤ 100000; decide))
  intro out hout
  have hneg_eq : decide (val < 0#i128) = decide (NV.Num.intOfBits signed width.val a.val < 0) := by
    rw [← hv_eq]
    by_cases h : val.val < 0
    · simp [h, (IScalar.lt_equiv val 0#i128).mpr (by simpa using h)]
    · simp [h, show ¬ (val < 0#i128) from fun hc => h (by simpa using (IScalar.lt_equiv val 0#i128).mp hc)]
  dsimp only at hout
  rw [hout, hneg_eq, hnat, hv_eq]; rfl

private theorem exact_spec (a : codegen.semantics.Value) :
    codegen.semantics.exact a ⦃ e =>
      e = { negative := a.negative, digits := UScalar.cast .U128 a.digits,
            exponent := a.exponent, more := false } ⦄ := by
  unfold codegen.semantics.exact
  simp only [lift, bind_ok, WP.spec_ok]

private theorem product_spec (a b : codegen.semantics.Value)
    (ha : a.digits.val < 2 ^ 53) (hb : b.digits.val < 2 ^ 53)
    (hea_lo : -5000 ≤ a.exponent.val) (hea_hi : a.exponent.val ≤ 5000)
    (heb_lo : -5000 ≤ b.exponent.val) (heb_hi : b.exponent.val ≤ 5000) :
    codegen.semantics.product a b ⦃ e =>
      e.negative = (a.negative != b.negative) ∧
      e.digits.val = a.digits.val * b.digits.val ∧
      e.exponent.val = a.exponent.val + b.exponent.val ∧
      e.more = false ⦄ := by
  unfold codegen.semantics.product
  simp only [lift, bind_ok]
  have hau : (UScalar.cast .U128 a.digits).val = a.digits.val := by
    rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (lt_trans ha (by simp only [UScalarTy.numBits]; decide))
  have hbu : (UScalar.cast .U128 b.digits).val = b.digits.val := by
    rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (lt_trans hb (by simp only [UScalarTy.numBits]; decide))
  apply WP.spec_bind (UScalar.mul_spec (x := UScalar.cast .U128 a.digits) (y := UScalar.cast .U128 b.digits) (by
    rw [hau, hbu]
    have : a.digits.val * b.digits.val < 2 ^ 53 * 2 ^ 53 := Nat.mul_lt_mul'' ha hb
    simp only [UScalar.max, UScalarTy.numBits]; omega))
  intro i2 hi2
  apply WP.spec_bind (IScalar.add_spec (x := a.exponent) (y := b.exponent)
    (by simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _; omega)
    (by simp only [IScalar.max, IScalarTy.numBits]; change _ ≤ (2 ^ 31 - 1 : Int); omega))
  intro i3 hi3
  rw [WP.spec_ok]; exact ⟨rfl, by rw [hi2, hau, hbu], hi3, rfl⟩

/-- `mul` is nvgpu-lean's `NV.Num.mul` (`ftz = false`). -/
theorem mul_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a b : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.mul of r a b ⦃ out =>
      out.val = NV.Num.mul (nvFormat of) (nvRounding r) false a.val b.val ⦄ := by
  unfold codegen.semantics.mul NV.Num.mul NV.Num.Format.decodeIn
  simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.Format.flushResult]
  apply WP.spec_bind (decode_spec of hof a)
  intro x ⟨hx, _⟩
  apply WP.spec_bind (decode_spec of hof b)
  intro y ⟨hy, _⟩
  cases hda : (nvFormat of).decode a.val <;> rw [hda] at hx
  · simp only [valMatches] at hx; rw [hx]
    have hna : (nvFormat of).isNaN a.val = true := by simp [NV.Num.Format.isNaN, hda]
    have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [a.val] := by
      simp [NV.Num.Format.nanOf, List.find?, hna]
    rw [hnab]; exact nan_of_spec of hof a hna
  · rename_i na
    simp only [valMatches] at hx; rw [hx.1, hx.2]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2]; exact infinity_spec of hof (na != nb)
    · rename_i nb mb eb; simp only [valMatches] at hy; rcases hy with ⟨hyk, hyn, hym, _⟩; rw [hyk, hyn]
      by_cases hm0 : mb = 0
      · rw [ite_is (show y.digits = 0#u64 by scalar_tac)]; simp only [hm0, ↓reduceIte]; exact invalid_spec of hof
      · rw [ite_not (show ¬ y.digits = 0#u64 from fun h => hm0 (by rw [← hym, h]; rfl))]; simp only [hm0, ↓reduceIte]
        exact infinity_spec of hof (na != nb)
  · rename_i na ma ea
    obtain ⟨hma_lt, hea_lo, hea_hi⟩ := decode_fin_bounds of hof a na ma ea hda
    simp only [valMatches] at hx; rcases hx with ⟨hxk, hxn, hxm, hxe⟩; rw [hxk]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2, hxn]
      by_cases hm0 : ma = 0
      · rw [ite_is (show x.digits = 0#u64 by scalar_tac)]; simp only [hm0, ↓reduceIte]; exact invalid_spec of hof
      · rw [ite_not (show ¬ x.digits = 0#u64 from fun h => hm0 (by rw [← hxm, h]; rfl))]; simp only [hm0, ↓reduceIte]
        rw [show (nb != na) = (na != nb) by cases na <;> cases nb <;> rfl]
        exact infinity_spec of hof (na != nb)
    · rename_i nb mb eb
      obtain ⟨hmb_lt, heb_lo, heb_hi⟩ := decode_fin_bounds of hof b nb mb eb hdb
      simp only [valMatches] at hy; rcases hy with ⟨hyk, hyn, hym, hye⟩; rw [hyk]
      have hma53 : x.digits.val < 2 ^ 53 := by
        rw [hxm]; exact lt_of_lt_of_le hma_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
      have hmb53 : y.digits.val < 2 ^ 53 := by
        rw [hym]; exact lt_of_lt_of_le hmb_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
      apply WP.spec_bind (product_spec x y hma53 hmb53
        (by rw [hxe]; omega) (by rw [hxe]; omega) (by rw [hye]; omega) (by rw [hye]; omega))
      intro e ⟨hen, hed, hee, hem⟩
      have he_lt : e.digits.val < 2 ^ 127 := by
        rw [hed]; have : x.digits.val * y.digits.val < 2 ^ 53 * 2 ^ 53 := Nat.mul_lt_mul'' hma53 hmb53; omega
      apply WP.spec_mono (round_spec of hof r false e he_lt
        (by rw [hee, hxe, hye]; omega) (by rw [hee, hxe, hye]; omega))
      intro out hout; rw [hout, hen, hed, hee, hem, hxn, hyn, hxm, hym, hxe, hye]; rfl

/-- `div` is nvgpu-lean's `NV.Num.div` (`ftz = false`). -/
theorem div_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a b : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.div of r a b ⦃ out =>
      out.val = NV.Num.div (nvFormat of) (nvRounding r) false a.val b.val ⦄ := by
  unfold codegen.semantics.div NV.Num.div NV.Num.Format.decodeIn
  simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.Format.flushResult]
  apply WP.spec_bind (decode_spec of hof a)
  intro x ⟨hx, _⟩
  apply WP.spec_bind (decode_spec of hof b)
  intro y ⟨hy, _⟩
  cases hda : (nvFormat of).decode a.val <;> rw [hda] at hx
  · simp only [valMatches] at hx; rw [hx]
    have hna : (nvFormat of).isNaN a.val = true := by simp [NV.Num.Format.isNaN, hda]
    have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [a.val] := by
      simp [NV.Num.Format.nanOf, List.find?, hna]
    rw [hnab]; exact nan_of_spec of hof a hna
  · rename_i na; simp only [valMatches] at hx; rw [hx.1, hx.2]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · simp only [valMatches] at hy; rw [hy.1]; exact invalid_spec of hof
    · rename_i nb _ _; simp only [valMatches] at hy; rw [hy.1, hy.2.1]; exact infinity_spec of hof (na != nb)
  · rename_i na ma ea
    obtain ⟨hma_lt, hea_lo, hea_hi⟩ := decode_fin_bounds of hof a na ma ea hda
    simp only [valMatches] at hx; rcases hx with ⟨hxk, hxn, hxm, hxe⟩; rw [hxk]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2, hxn]; exact zero_spec of hof (na != nb)
    · rename_i nb mb eb
      obtain ⟨hmb_lt, heb_lo, heb_hi⟩ := decode_fin_bounds of hof b nb mb eb hdb
      simp only [valMatches] at hy; rcases hy with ⟨hyk, hyn, hym, hye⟩; rw [hyk, hxn, hyn]
      by_cases hmb0 : mb = 0
      · rw [ite_is (show y.digits = 0#u64 by scalar_tac)]; simp only [hmb0, ↓reduceIte]
        by_cases hma0 : ma = 0
        · rw [ite_is (show x.digits = 0#u64 by scalar_tac)]; simp only [hma0, ↓reduceIte]; exact invalid_spec of hof
        · rw [ite_not (show ¬ x.digits = 0#u64 from fun h => hma0 (by rw [← hxm, h]; rfl))]
          rw [ite_is (show y.digits = 0#u64 by scalar_tac)]; simp only [hma0, ↓reduceIte]; exact infinity_spec of hof (na != nb)
      · rw [ite_not (show ¬ y.digits = 0#u64 from fun h => hmb0 (by rw [← hym, h]; rfl))]
        rw [ite_not (show ¬ y.digits = 0#u64 from fun h => hmb0 (by rw [← hym, h]; rfl))]
        simp only [hmb0, ↓reduceIte]
        by_cases hma0 : ma = 0
        · rw [ite_is (show x.digits = 0#u64 by scalar_tac)]; simp only [hma0, ↓reduceIte]; exact zero_spec of hof (na != nb)
        · rw [ite_not (show ¬ x.digits = 0#u64 from fun h => hma0 (by rw [← hxm, h]; rfl))]
          simp only [hma0, ↓reduceIte, NV.Num.divExact, NV.Num.pow2_eq, nvFormat]
          have hman_le := hof.man_le
          apply WP.spec_bind (UScalar.add_spec (x := of.fraction) (y := 4#u32) (by
            simp only [UScalar.max, UScalarTy.numBits]; change of.fraction.val + 4 ≤ _; omega))
          intro i hi
          simp only [lift, bind_ok]
          have hmb_u : (UScalar.cast .U128 y.digits).val = mb := by
            rw [UScalar.cast_val_eq, hym]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hmb_lt
              (Nat.pow_le_pow_right (by decide) (by simp only [UScalarTy.numBits]; omega)))
          have hma_u : (UScalar.cast .U128 x.digits).val = ma := by
            rw [UScalar.cast_val_eq, hxm]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hma_lt
              (Nat.pow_le_pow_right (by decide) (by simp only [UScalarTy.numBits]; omega)))
          apply WP.spec_bind (length_spec (UScalar.cast .U128 y.digits))
          intro i2 hi2
          rw [hmb_u] at hi2; simp only [hmb0, ↓reduceIte] at hi2
          have hlog_b : Nat.log2 mb ≤ of.fraction.val := by
            have := (Nat.log2_lt hmb0).mpr hmb_lt; omega
          have hlog_a : Nat.log2 ma ≤ of.fraction.val := by
            have := (Nat.log2_lt hma0).mpr hma_lt; omega
          apply WP.spec_bind (UScalar.add_spec (x := i) (y := i2) (by
            rw [hi, hi2]; simp only [UScalar.max, UScalarTy.numBits]; change of.fraction.val + 4 + _ ≤ _; omega))
          intro i3 hi3
          apply WP.spec_bind (length_spec (UScalar.cast .U128 x.digits))
          intro i5 hi5
          rw [hma_u] at hi5; simp only [hma0, ↓reduceIte] at hi5
          apply WP.spec_bind (UScalar.sub_spec (x := i3) (y := i5) (by
            rw [hi3, hi, hi2, hi5]; change Nat.log2 ma + 1 ≤ of.fraction.val + 4 + (Nat.log2 mb + 1); omega))
          intro by_ ⟨hby, _⟩
          have hby_v : by_.val = of.fraction.val + 1 + 2 + Nat.log2 mb + 1 - Nat.log2 ma := by
            rw [hby, hi3, hi, hi2, hi5]; change (of.fraction.val + 4) + (Nat.log2 mb + 1) - (Nat.log2 ma + 1) = _; omega
          have hby_lt : by_.val < 128 := by rw [hby_v]; omega
          apply WP.spec_bind (U128.ShiftLeft_spec (UScalar.cast .U128 x.digits) by_ hby_lt)
          intro all ⟨hall, _⟩
          have hall_lt : ma * 2 ^ by_.val < 2 ^ 128 := by
            have h1 := Nat.lt_log2_self (n := ma)
            calc ma * 2 ^ by_.val < 2 ^ (Nat.log2 ma + 1) * 2 ^ by_.val := Nat.mul_lt_mul_of_pos_right h1 (Nat.two_pow_pos _)
              _ = 2 ^ (Nat.log2 ma + 1 + by_.val) := (Nat.pow_add 2 _ _).symm
              _ ≤ 2 ^ 110 := Nat.pow_le_pow_right (by decide) (by rw [hby_v]; omega)
              _ < 2 ^ 128 := by decide
          have hall_v : all.val = ma * 2 ^ by_.val := by
            rw [hall, hma_u, Nat.shiftLeft_eq]
            exact Nat.mod_eq_of_lt (by simpa [U128.size, U128.numBits, UScalarTy.numBits] using hall_lt)
          apply WP.spec_bind (IScalar.sub_spec (x := x.exponent) (y := y.exponent)
            (by rw [hxe, hye]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _; omega)
            (by rw [hxe, hye]; simp only [IScalar.max, IScalarTy.numBits]; change _ ≤ (2 ^ 31 - 1 : Int); omega))
          intro i7 hi7
          have hi8_v : (UScalar.hcast .I32 by_).val = (by_.val : Int) := i32_hcast_of_u32 by_ (by omega)
          apply WP.spec_bind (IScalar.sub_spec (x := i7) (y := UScalar.hcast .I32 by_)
            (by rw [hi7, hxe, hye, hi8_v]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _; omega)
            (by rw [hi7, hxe, hye, hi8_v]; simp only [IScalar.max, IScalarTy.numBits]; change _ ≤ (2 ^ 31 - 1 : Int); omega))
          intro exp hexp
          apply WP.spec_bind (U128.div_spec all (by rw [hmb_u]; omega))
          intro i9 hi9
          apply WP.spec_bind (U128.rem_spec all (by rw [hmb_u]; omega))
          intro i10 hi10
          have hi9_lt : i9.val < 2 ^ 127 := by
            rw [hi9, hall_v, hmb_u]; exact lt_of_le_of_lt (Nat.div_le_self _ _) (by
              have h1 := Nat.lt_log2_self (n := ma)
              calc ma * 2 ^ by_.val < 2 ^ (Nat.log2 ma + 1) * 2 ^ by_.val := Nat.mul_lt_mul_of_pos_right h1 (Nat.two_pow_pos _)
                _ = 2 ^ (Nat.log2 ma + 1 + by_.val) := (Nat.pow_add 2 _ _).symm
                _ ≤ 2 ^ 110 := Nat.pow_le_pow_right (by decide) (by rw [hby_v]; omega)
                _ < 2 ^ 127 := by decide)
          apply WP.spec_mono (round_spec of hof r false _ hi9_lt
            (by rw [hexp, hi7, hxe, hye, hi8_v]; omega) (by rw [hexp, hi7, hxe, hye, hi8_v]; omega))
          intro out hout; dsimp only at hout
          have hmore_eq : (i10 != 0#u128) = (ma * 2 ^ by_.val % mb != 0) := by
            by_cases h0 : i10 = 0#u128
            · have hz : ma * 2 ^ by_.val % mb = 0 := by rw [← hall_v, ← hmb_u, ← hi10, h0]; rfl
              rw [h0, hz]; rfl
            · have hnz : ma * 2 ^ by_.val % mb ≠ 0 := by intro hc; apply h0; scalar_tac
              rw [bne_iff_ne.mpr h0, bne_iff_ne.mpr hnz]
          rw [hout, hi9, hall_v, hmb_u, hexp, hi7, hxe, hye, hi8_v, hmore_eq, hby_v]
          rfl

/-- `sqrt` is nvgpu-lean's `NV.Num.sqrt` (`ftz = false`). -/
theorem sqrt_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.sqrt of r a ⦃ out =>
      out.val = NV.Num.sqrt (nvFormat of) (nvRounding r) false a.val ⦄ := by
  unfold codegen.semantics.sqrt NV.Num.sqrt NV.Num.Format.decodeIn
  simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.Format.flushResult]
  apply WP.spec_bind (decode_spec of hof a)
  intro x ⟨hx, _⟩
  cases hda : (nvFormat of).decode a.val <;> rw [hda] at hx
  · simp only [valMatches] at hx; rw [hx]
    have hna : (nvFormat of).isNaN a.val = true := by simp [NV.Num.Format.isNaN, hda]
    exact nan_of_spec of hof a hna
  · rename_i neg; simp only [valMatches] at hx; rw [hx.1, hx.2]
    cases neg
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact infinity_spec of hof false
    · simp only [↓reduceIte]; exact invalid_spec of hof
  · rename_i neg m e
    obtain ⟨hm_lt, he_lo, he_hi⟩ := decode_fin_bounds of hof a neg m e hda
    simp only [valMatches] at hx; rcases hx with ⟨hxk, hxn, hxm, hxe⟩; rw [hxk, hxn]
    by_cases hm0 : m = 0
    · rw [ite_is (show x.digits = 0#u64 by scalar_tac)]; simp only [hm0, ↓reduceIte]; exact zero_spec of hof neg
    · rw [ite_not (show ¬ x.digits = 0#u64 from fun h => hm0 (by rw [← hxm, h]; rfl))]
      simp only [hm0, ↓reduceIte]
      cases neg
      · simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.pow2_eq, nvFormat]
        have hman_le := hof.man_le
        apply WP.spec_bind (UScalar.add_spec (x := of.fraction) (y := 3#u32) (by
          simp only [UScalar.max, UScalarTy.numBits]; change of.fraction.val + 3 ≤ _; omega))
        intro i hi
        apply WP.spec_bind (UScalar.mul_spec (x := 2#u32) (y := i) (by
          rw [hi]; simp only [UScalar.max, UScalarTy.numBits]; change 2 * (of.fraction.val + 3) ≤ _; omega))
        intro i1 hi1
        apply WP.spec_bind (UScalar.add_spec (x := i1) (y := 1#u32) (by
          rw [hi1, hi]; simp only [UScalar.max, UScalarTy.numBits]; change 2 * (of.fraction.val + 3) + 1 ≤ _; omega))
        intro i2 hi2
        simp only [lift, bind_ok]
        have hm_u : (UScalar.cast .U128 x.digits).val = m := by
          rw [UScalar.cast_val_eq, hxm]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hm_lt
            (Nat.pow_le_pow_right (by decide) (by simp only [UScalarTy.numBits]; omega)))
        apply WP.spec_bind (length_spec (UScalar.cast .U128 x.digits))
        intro i4 hi4
        rw [hm_u] at hi4; simp only [hm0, ↓reduceIte] at hi4
        have hlog_m : Nat.log2 m ≤ of.fraction.val := by have := (Nat.log2_lt hm0).mpr hm_lt; omega
        apply WP.spec_bind (UScalar.sub_spec (x := i2) (y := i4) (by
          rw [hi2, hi1, hi, hi4]; change Nat.log2 m + 1 ≤ 2 * (of.fraction.val + 3) + 1; omega))
        intro least ⟨hleast, _⟩
        have hleast_v : least.val = 2 * (of.fraction.val + 3) - Nat.log2 m := by
          rw [hleast, hi2, hi1, hi, hi4]; change 2 * (of.fraction.val + 3) + 1 - (Nat.log2 m + 1) = _; omega
        have hi5_v : (UScalar.hcast .I32 least).val = (least.val : Int) := i32_hcast_of_u32 least (by rw [hleast_v]; omega)
        apply WP.spec_bind (IScalar.sub_spec (x := x.exponent) (y := UScalar.hcast .I32 least)
          (by rw [hxe, hi5_v, hleast_v]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _; omega)
          (by rw [hxe, hi5_v, hleast_v]; simp only [IScalar.max, IScalarTy.numBits]; change _ ≤ (2 ^ 31 - 1 : Int); omega))
        intro i6 hi6
        unfold core.num.I32.rem_euclid
        have hnm : ¬ ((2#i32 : Std.I32).val = 0 ∨ (i6.val = IScalar.min .I32 ∧ (2#i32 : Std.I32).val = -1)) := by
          rintro (h | ⟨_, h⟩) <;> exact absurd h (by decide)
        rw [ite_not hnm]; simp only [bind_ok]
        have hi7_v : (IScalar.mk (BitVec.ofInt IScalarTy.I32.numBits (i6.val % (2#i32 : Std.I32).val)) : Std.I32).val = i6.val % 2 := by
          show (BitVec.ofInt 32 (i6.val % 2)).toInt = i6.val % 2
          rw [BitVec.toInt_ofInt, Int.bmod_def]
          have hmod_bd : 0 ≤ i6.val % 2 ∧ i6.val % 2 < 2 := ⟨Int.emod_nonneg _ (by decide), Int.emod_lt_of_pos _ (by decide)⟩
          rw [Int.emod_eq_of_lt hmod_bd.1 (by omega)]
          split_ifs with h
          · rfl
          · exfalso; apply h; omega
        have hi8_v : (IScalar.hcast .U32 (IScalar.mk (BitVec.ofInt IScalarTy.I32.numBits (i6.val % (2#i32 : Std.I32).val)) : Std.I32)).val = (i6.val % 2).toNat := by
          rw [u32_hcast_of_i32 _ (by rw [hi7_v]; exact Int.emod_nonneg _ (by decide)), hi7_v]
        apply WP.spec_bind (UScalar.add_spec (x := least) (y := IScalar.hcast .U32 _) (by
          rw [hi8_v, hleast_v]; have : (i6.val % 2).toNat ≤ 1 := by omega
          simp only [UScalar.max, UScalarTy.numBits]; omega))
        intro by_ hby
        have hby_v : by_.val = 2 * (of.fraction.val + 3) - Nat.log2 m + ((e - ↑(2 * (of.fraction.val + 3) - Nat.log2 m)) % 2).toNat := by
          rw [hby, hi8_v, hi6, hxe, hi5_v, hleast_v]
        have hby_lt : by_.val < 128 := by rw [hby_v]; omega
        apply WP.spec_bind (U128.ShiftLeft_spec (UScalar.cast .U128 x.digits) by_ hby_lt)
        intro all ⟨hall, _⟩
        have hall_lt : m * 2 ^ by_.val < 2 ^ 128 := by
          have h1 := Nat.lt_log2_self (n := m)
          calc m * 2 ^ by_.val < 2 ^ (Nat.log2 m + 1) * 2 ^ by_.val := Nat.mul_lt_mul_of_pos_right h1 (Nat.two_pow_pos _)
            _ = 2 ^ (Nat.log2 m + 1 + by_.val) := (Nat.pow_add 2 _ _).symm
            _ ≤ 2 ^ 112 := Nat.pow_le_pow_right (by decide) (by rw [hby_v]; omega)
            _ < 2 ^ 128 := by decide
        have hall_v : all.val = m * 2 ^ by_.val := by
          rw [hall, hm_u, Nat.shiftLeft_eq]
          exact Nat.mod_eq_of_lt (by simpa [U128.size, U128.numBits, UScalarTy.numBits] using hall_lt)
        apply WP.spec_bind (root_spec all)
        intro digits hdigits
        have hi10_v : (UScalar.hcast .I32 by_).val = (by_.val : Int) := i32_hcast_of_u32 by_ (by omega)
        apply WP.spec_bind (IScalar.sub_spec (x := x.exponent) (y := UScalar.hcast .I32 by_)
          (by rw [hxe, hi10_v]; simp only [IScalar.min, IScalarTy.numBits]; change -(2 ^ 31 : Int) ≤ _; omega)
          (by rw [hxe, hi10_v]; simp only [IScalar.max, IScalarTy.numBits]; change _ ≤ (2 ^ 31 - 1 : Int); omega))
        intro i11 hi11
        have heven : i11.val % 2 = 0 := by
          rw [hi11, hxe, hi10_v, hby_v]; omega
        obtain ⟨exp, hde, hexp⟩ := IScalar.div_spec (x := i11) (y := 2#i32) (by decide)
          (by intro ⟨_, h⟩; change (2 : Int) = -1 at h; omega)
        rw [hde]; simp only [bind_ok]
        have hexp_v : exp.val = (e - ↑by_.val) / 2 := by
          rw [hexp, hi11, hxe, hi10_v]; change (e - ↑by_.val).tdiv 2 = (e - ↑by_.val) / 2
          have hev : (e - ↑by_.val) % 2 = 0 := by rwa [hi11, hxe, hi10_v] at heven
          have h2q : e - ↑by_.val = 2 * ((e - ↑by_.val) / 2) := by omega
          conv_lhs => rw [h2q]
          exact Int.mul_tdiv_cancel_left _ (by decide)
        have hdig_lt : digits.val < 2 ^ 64 := by
          rw [hdigits]; exact Nat.sqrt_lt'.mpr (by rw [hall_v]; exact lt_of_lt_of_le hall_lt (by decide))
        apply WP.spec_bind (UScalar.mul_spec (x := digits) (y := digits) (by
          have : digits.val * digits.val < 2 ^ 64 * 2 ^ 64 := Nat.mul_lt_mul'' hdig_lt hdig_lt
          simp only [UScalar.max, UScalarTy.numBits]; omega))
        intro i12 hi12
        apply WP.spec_mono (round_spec of hof r false _ (by change digits.val < 2 ^ 127; omega)
          (by change -100000 ≤ exp.val; rw [hexp_v]; omega) (by change exp.val ≤ 100000; rw [hexp_v]; omega))
        intro out hout
        have hmore_eq : (i12 != all) = (Nat.sqrt (m * 2 ^ by_.val) * Nat.sqrt (m * 2 ^ by_.val) != m * 2 ^ by_.val) := by
          by_cases h0 : i12 = all
          · have hz : Nat.sqrt (m * 2 ^ by_.val) * Nat.sqrt (m * 2 ^ by_.val) = m * 2 ^ by_.val := by
              rw [← hall_v, ← hdigits, ← hi12, h0]
            rw [h0, hz]; simp
          · have hnz : Nat.sqrt (m * 2 ^ by_.val) * Nat.sqrt (m * 2 ^ by_.val) ≠ m * 2 ^ by_.val := by
              intro hc; apply h0; scalar_tac
            rw [bne_iff_ne.mpr h0, bne_iff_ne.mpr hnz]
        dsimp only at hout
        rw [hout, hdigits, hall_v, hexp_v, hmore_eq, hby_v]
        rfl
      · simp only [↓reduceIte]; exact invalid_spec of hof

/-- `float_to_int` is nvgpu-lean's `NV.Num.toInt` (`ftz = false`) for every scalar integer width (`8, 16, 32, 64`). -/
theorem float_to_int_refines (from_ : codegen.semantics.Format) (r : codegen.semantics.Rounding)
    (signed : Bool) (width : Std.U32) (a : Std.U64)
    (hfrom : ValidFormat from_) (hw : Rime.Ptx.Semantics.IntWidth width.val) :
    codegen.semantics.float_to_int from_ r signed width a ⦃ out =>
      out.val = NV.Num.toInt (nvFormat from_) (nvRounding r) signed width.val false a.val ⦄ := by
  unfold codegen.semantics.float_to_int NV.Num.toInt NV.Num.Format.decodeIn
  simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, NV.Num.pow2_eq]
  have hw_le : width.val ≤ 64 := hw.le_64
  have hw_ge : 8 ≤ width.val := by rcases hw with h | h | h | h <;> omega
  apply WP.spec_bind (decode_spec from_ hfrom a)
  intro x ⟨hx, _⟩
  have hmost : (if signed then do let i ← width - 1#u32; let i1 ← 1#u128 <<< i; i1 - 1#u128
      else do let i ← 1#u128 <<< width; i - 1#u128)
      ⦃ m => m.val = if signed then 2 ^ (width.val - 1) - 1 else 2 ^ width.val - 1 ⦄ := by
    cases signed
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_bind (shl1_u128 (s := width) (by omega))
      intro i hi
      apply WP.spec_mono (UScalar.sub_spec (x := i) (y := 1#u128) (by rw [hi]; change 1 ≤ _; exact Nat.one_le_two_pow))
      intro m ⟨hm, _⟩; rw [hm, hi]; rfl
    · simp only [↓reduceIte]
      apply WP.spec_bind (UScalar.sub_spec (x := width) (y := 1#u32) (by change 1 ≤ width.val; omega))
      intro i ⟨hi, _⟩
      apply WP.spec_bind (shl1_u128 (s := i) (by rw [hi]; change width.val - 1 < 128; omega))
      intro i1 hi1
      apply WP.spec_mono (UScalar.sub_spec (x := i1) (y := 1#u128) (by rw [hi1]; change 1 ≤ _; exact Nat.one_le_two_pow))
      intro m ⟨hm, _⟩; rw [hm, hi1, hi]; rfl
  apply WP.spec_bind hmost
  intro most hmost_v
  have hleast : (if signed then do let i ← width - 1#u32; 1#u128 <<< i else ok 0#u128)
      ⦃ l => l.val = if signed then 2 ^ (width.val - 1) else 0 ⦄ := by
    cases signed
    · simp [WP.spec_ok]
    · simp only [↓reduceIte]
      apply WP.spec_bind (UScalar.sub_spec (x := width) (y := 1#u32) (by change 1 ≤ width.val; omega))
      intro i ⟨hi, _⟩
      apply WP.spec_mono (shl1_u128 (s := i) (by rw [hi]; change width.val - 1 < 128; omega))
      intro l hl; rw [hl, hi]; rfl
  apply WP.spec_bind hleast
  intro least hleast_v
  have hend_spec : (if x.negative then ok least else ok most)
      ⦃ e => e.val = if x.negative then (if signed then 2 ^ (width.val - 1) else 0)
                     else (if signed then 2 ^ (width.val - 1) - 1 else 2 ^ width.val - 1) ⦄ := by
    cases x.negative <;> simp [WP.spec_ok, hleast_v, hmost_v]
  apply WP.spec_bind hend_spec
  intro end_ hend_v
  -- Shared final wrap: given clamped magnitude `sz ≤ end_`, compute two's complement mod `2^width`.
  have hfinish : ∀ (neg : Bool) (sz : Std.U128) (hneg : x.negative = neg) (hsz_le : sz.val ≤ end_.val),
      (do let val ← if x.negative then do let i ← 1#u128 <<< width; i - sz else ok sz
          let i ← 1#u128 <<< width; let i1 ← val % i; ok (UScalar.cast .U64 i1))
      ⦃ out =>
        out.val = ((if neg then (2 ^ width.val - sz.val : Nat) else sz.val) % 2 ^ width.val) ⦄ := by
    intro neg sz hneg hsz_le
    have hle_w : sz.val ≤ 2 ^ width.val := by
      have h1 : 2 ^ (width.val - 1) ≤ 2 ^ width.val := Nat.pow_le_pow_right (by decide) (by omega)
      have hpos_w := Nat.two_pow_pos width.val
      rw [hend_v, hneg] at hsz_le; cases neg <;> cases signed <;> dsimp at hsz_le <;> omega
    have hval : (if x.negative then do let i ← 1#u128 <<< width; i - sz else ok sz)
        ⦃ v => v.val = if neg then 2 ^ width.val - sz.val else sz.val ⦄ := by
      rw [hneg]; cases neg
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_bind (shl1_u128 (s := width) (by omega))
        intro i hi
        apply WP.spec_mono (UScalar.sub_spec (x := i) (y := sz) (by rw [hi]; exact hle_w))
        intro v ⟨hv, _⟩; rw [hv, hi]
    apply WP.spec_bind hval
    intro v hv
    apply WP.spec_bind (shl1_u128 (s := width) (by omega))
    intro i hi
    apply WP.spec_bind (U128.rem_spec v (by rw [hi]; positivity))
    intro i1 hi1
    rw [WP.spec_ok, UScalar.cast_val_eq, hi1, hv, hi]
    have hmod_lt : (if neg then 2 ^ width.val - sz.val else sz.val) % 2 ^ width.val < 2 ^ width.val :=
      Nat.mod_lt _ (Nat.two_pow_pos _)
    have hpow64 : 2 ^ width.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) hw_le
    exact Nat.mod_eq_of_lt (by simp only [UScalarTy.numBits]; omega)
  have hclamp_eq : ∀ (neg : Bool) (mag : Nat),
      let lo : Int := if signed then -(2 ^ (width.val - 1) : Nat) else 0
      let hi : Int := if signed then (2 ^ (width.val - 1) : Nat) - 1 else (2 ^ width.val : Nat) - 1
      let lim : Nat := if neg then (if signed then 2 ^ (width.val - 1) else 0)
                       else (if signed then 2 ^ (width.val - 1) - 1 else 2 ^ width.val - 1)
      (if neg then 2 ^ width.val - min mag lim else min mag lim) % 2 ^ width.val =
        (max lo (min hi (if neg then -(mag : Int) else mag)) % ((2 ^ width.val : Nat) : Int)).toNat := by
    intro neg mag lo hi lim
    have hpw : 2 ^ width.val = 2 * 2 ^ (width.val - 1) := by
      have : width.val = (width.val - 1) + 1 := by omega
      conv_lhs => rw [this, Nat.pow_succ, Nat.mul_comm]
    have hp1 : 1 ≤ 2 ^ (width.val - 1) := Nat.one_le_two_pow
    cases signed <;> cases neg <;> simp only [lo, hi, lim, Bool.false_eq_true, ↓reduceIte]
    · -- unsigned, non-neg
      have h1 : max (0 : Int) (min ((2 ^ width.val : Nat) - 1) (mag : Int)) = (min mag (2 ^ width.val - 1) : Nat) := by omega
      rw [h1, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast, Nat.mod_eq_of_lt (by omega)]
    · -- unsigned, neg
      have h1 : max (0 : Int) (min ((2 ^ width.val : Nat) - 1) (-(mag : Int))) = 0 := by omega
      rw [h1]; simp
    · -- signed, non-neg
      have h1 : max (-(2 ^ (width.val - 1) : Nat) : Int) (min ((2 ^ (width.val - 1) : Nat) - 1) (mag : Int)) =
          (min mag (2 ^ (width.val - 1) - 1) : Nat) := by omega
      rw [h1, Int.emod_eq_of_lt (by omega) (by omega), Int.toNat_natCast, Nat.mod_eq_of_lt (by omega)]
    · -- signed, neg
      have h1 : max (-(2 ^ (width.val - 1) : Nat) : Int) (min ((2 ^ (width.val - 1) : Nat) - 1) (-(mag : Int))) =
          -(min mag (2 ^ (width.val - 1)) : Nat) := by omega
      rw [h1]
      by_cases hm0 : min mag (2 ^ (width.val - 1)) = 0
      · rw [hm0]; simp
      · have hmod : (-(min mag (2 ^ (width.val - 1)) : Nat) : Int) % ((2 ^ width.val : Nat) : Int) =
            ((2 ^ width.val - min mag (2 ^ (width.val - 1)) : Nat) : Int) := by
          have : -(min mag (2 ^ (width.val - 1)) : Nat) + ((2 ^ width.val : Nat) : Int) =
              ((2 ^ width.val - min mag (2 ^ (width.val - 1)) : Nat) : Int) := by omega
          have hmod_add : (-(min mag (2 ^ (width.val - 1)) : Nat) + ((2 ^ width.val : Nat) : Int)) % ((2 ^ width.val : Nat) : Int) =
              (-(min mag (2 ^ (width.val - 1)) : Nat) : Int) % ((2 ^ width.val : Nat) : Int) := by
            rw [Int.add_emod, Int.emod_self, Int.add_zero, Int.emod_emod]
          rw [← hmod_add, this]
          exact Int.emod_eq_of_lt (by omega) (by omega)
        rw [hmod, Int.toNat_natCast, Nat.mod_eq_of_lt (by omega)]
  cases hd : (nvFormat from_).decode a.val <;> rw [hd] at hx
  · -- Nan
    simp only [valMatches] at hx; rw [hx]
    apply WP.spec_bind (width_spec from_ hfrom)
    intro wf hwf
    have hwf_eq : wf.val = 1 + from_.exponent.val + from_.fraction.val := by rw [hwf, nvFormat_width]
    by_cases hf64 : wf = 64#u32
    · rw [ite_is hf64]
      have hfrom64 : nvFormat from_ = .f64 := hfrom.f64_iff.mp (by rw [← hwf_eq, hf64]; rfl)
      simp only [hfrom64, beq_self_eq_true, Bool.true_or, ↓reduceIte]
      apply WP.spec_bind (UScalar.sub_spec (x := width) (y := 1#u32) (by change 1 ≤ width.val; omega))
      intro i1 ⟨hi1, _⟩
      apply WP.spec_mono (shl1_u64 (s := i1) (by rw [hi1]; change width.val - 1 < 64; omega))
      intro out hout; rw [hout, hi1]; rfl
    · rw [ite_not hf64]
      have hfrom_ne64 : nvFormat from_ ≠ .f64 := by intro h; apply hf64; have := hfrom.f64_iff.mpr h; scalar_tac
      by_cases hw64 : width = 64#u32
      · rw [ite_is hw64]
        have hw64' : width.val = 64 := by rw [hw64]; rfl
        simp only [hw64', beq_self_eq_true, Bool.or_true, ↓reduceIte]
        apply WP.spec_bind (UScalar.sub_spec (x := width) (y := 1#u32) (by change 1 ≤ width.val; omega))
        intro i1 ⟨hi1, _⟩
        apply WP.spec_mono (shl1_u64 (s := i1) (by rw [hi1]; change width.val - 1 < 64; omega))
        intro out hout; rw [hout, hi1, hw64']; rfl
      · rw [ite_not hw64, WP.spec_ok]
        have hw_ne64 : width.val ≠ 64 := by intro h; apply hw64; scalar_tac
        simp [hfrom_ne64, hw_ne64]
  · -- Inf
    rename_i neg
    simp only [valMatches] at hx; rw [hx.1]
    have hlt_self : ¬ end_ > end_ := fun h => by have := (UScalar.lt_equiv _ _).mp h; omega
    rw [ite_not hlt_self]; simp only [bind_ok]
    apply WP.spec_mono (hfinish neg end_ hx.2 le_rfl)
    intro out hout
    have hcl := hclamp_eq neg end_.val
    have hm_eq : min end_.val (if neg then (if signed then 2 ^ (width.val - 1) else 0)
        else (if signed then 2 ^ (width.val - 1) - 1 else 2 ^ width.val - 1)) = end_.val := by
      rw [hend_v, hx.2]; exact Nat.min_self _
    rw [hout, ← hm_eq, hcl]
    rw [hend_v, hx.2]
    cases signed <;> cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> congr 2 <;> omega
  · -- Fin
    rename_i neg m e
    obtain ⟨hm_lt, he_lo, he_hi⟩ := decode_fin_bounds from_ hfrom a neg m e hd
    simp only [valMatches] at hx; rcases hx with ⟨hxk, hxn, hxm, hxe⟩; rw [hxk]
    have hm_u : (UScalar.cast .U128 x.digits).val = m := by
      rw [UScalar.cast_val_eq, hxm]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hm_lt
        (Nat.pow_le_pow_right (by decide) (by have := hfrom.man_le; simp only [UScalarTy.numBits]; omega)))
    have hsz1 : (if x.exponent > 64#i32 then
        if x.digits != 0#u64 then ok end_
        else if x.exponent >= 0#i32 then do let i ← lift (UScalar.cast .U128 x.digits); i <<< x.exponent
        else do let i ← lift (UScalar.cast .U128 x.digits); let i1 ← -. x.exponent
                let i2 ← lift (IScalar.hcast .U32 i1); let i3 ← codegen.semantics.kept r x.negative i i2 false
                ok (UScalar.cast .U128 i3)
      else if x.exponent >= 0#i32 then do let i ← lift (UScalar.cast .U128 x.digits); i <<< x.exponent
      else do let i ← lift (UScalar.cast .U128 x.digits); let i1 ← -. x.exponent
              let i2 ← lift (IScalar.hcast .U32 i1); let i3 ← codegen.semantics.kept r x.negative i i2 false
              ok (UScalar.cast .U128 i3))
        ⦃ s1 => min s1.val end_.val =
          min (if e ≥ 0 then m * 2 ^ e.toNat else (nvRounding r).shift neg m (-e).toNat false) end_.val ⦄ := by
      by_cases hgt64 : 64 < e
      · rw [ite_is (show x.exponent > 64#i32 from (IScalar.lt_equiv _ _).mpr (by rw [hxe]; exact hgt64))]
        have hge0 : e ≥ 0 := by omega
        by_cases hm0 : m = 0
        · have hne0 : (x.digits != 0#u64) = false := by
            have : x.digits = 0#u64 := by scalar_tac
            simp [this]
          rw [ite_not (show ¬ (x.digits != 0#u64) = true by simp [hne0])]
          rw [ite_is (show x.exponent >= 0#i32 from (IScalar.le_equiv _ _).mpr (by rw [hxe]; exact hge0))]
          simp only [lift, bind_ok]
          -- Note: `e` could be up to `2048` when `m = 0`, wait: `decode` sets `e = qMin < 0` when `m = 0`!
          -- Indeed `m = 0` only happens in subnormal/zero branch where `e = qMin ≤ 10 < 64`!
          exfalso
          unfold NV.Num.Format.decode at hd
          simp only [NV.Num.Format.fields, NV.Num.pow2_eq, nvFormat, Nat.pow_zero, Nat.div_one, and_true] at hd
          split_ifs at hd <;> cases hd
          · have : (nvFormat from_).qMin ≤ 10 := by
              rw [nvFormat_qMin]; have := hfrom.exp_ge; have := hfrom.man_ge
              have : 2 ≤ 2 ^ (from_.exponent.val - 1) := by
                calc 2 = 2 ^ 1 := rfl
                  _ ≤ 2 ^ (from_.exponent.val - 1) := Nat.pow_le_pow_right (by decide) (by omega)
              omega
            simp only [nvFormat] at this; omega
          · have := Nat.two_pow_pos from_.fraction.val; omega
        · have hne0 : (x.digits != 0#u64) = true := bne_iff_ne.mpr (by intro h; apply hm0; rw [← hxm, h]; rfl)
          rw [ite_is hne0, WP.spec_ok]
          have hbig : end_.val ≤ m * 2 ^ e.toNat := by
            have h1 : 1 * 2 ^ 65 ≤ m * 2 ^ e.toNat := Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
            have h2 : end_.val < 2 ^ 65 := by
              rw [hend_v]; have : 2 ^ width.val ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) hw_le
              have : 2 ^ (width.val - 1) ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) (by omega)
              cases x.negative <;> cases signed <;> dsimp <;> omega
            omega
          simp only [hge0, ↓reduceIte, Nat.min_self]
          exact (Nat.min_eq_right hbig).symm
      · rw [ite_not (show ¬ x.exponent > 64#i32 from fun h => hgt64 (by have := (IScalar.lt_equiv _ _).mp h; rwa [hxe] at this))]
        by_cases hge0 : 0 ≤ e
        · rw [ite_is (show x.exponent >= 0#i32 from (IScalar.le_equiv _ _).mpr (by rw [hxe]; exact hge0))]
          simp only [lift, bind_ok]
          apply WP.spec_mono (U128.ShiftLeft_IScalar_spec (UScalar.cast .U128 x.digits) x.exponent
            (by rw [hxe]; exact hge0) (by rw [hxe]; omega))
          intro s1 ⟨hs1, _⟩
          have hs1_lt : m * 2 ^ e.toNat < 2 ^ 128 := by
            have h1 : m < 2 ^ 53 := lt_of_lt_of_le hm_lt (Nat.pow_le_pow_right (by decide) (by have := hfrom.man_le; omega))
            have h2 : 2 ^ e.toNat ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) (by omega)
            calc m * 2 ^ e.toNat < 2 ^ 53 * 2 ^ 64 := Nat.mul_lt_mul_of_lt_of_le h1 h2 (by decide)
              _ = 2 ^ 117 := rfl
              _ < 2 ^ 128 := by decide
          have hs1_v : s1.val = m * 2 ^ e.toNat := by
            rw [hs1, hm_u, IScalar.toNat, hxe, Nat.shiftLeft_eq]
            exact Nat.mod_eq_of_lt (by simpa [U128.size, U128.numBits, UScalarTy.numBits] using hs1_lt)
          simp only [hge0, ↓reduceIte, hs1_v]
        · rw [ite_not (show ¬ x.exponent >= 0#i32 from fun h => hge0 (by have := (IScalar.le_equiv _ _).mp h; rwa [hxe] at this))]
          simp only [lift, bind_ok]
          apply WP.spec_bind (IScalar.neg_step x.exponent (by rw [hxe]; simp only [IScalar.min, IScalarTy.numBits]; omega))
          intro i1 hi1
          have hi2_v : (IScalar.hcast .U32 i1).val = (-e).toNat := by
            rw [u32_hcast_of_i32 i1 (by rw [hi1, hxe]; omega), hi1, hxe]
          have hm_lt127 : (UScalar.cast .U128 x.digits).val < 2 ^ 127 := by
            rw [hm_u]; exact lt_of_lt_of_le hm_lt (Nat.pow_le_pow_right (by decide) (by have := hfrom.man_le; omega))
          have hfit : (UScalar.cast .U128 x.digits).val / 2 ^ (IScalar.hcast .U32 i1).val + 1 < 2 ^ 64 := by
            rw [hm_u]; have : m / 2 ^ (IScalar.hcast .U32 i1).val ≤ m := Nat.div_le_self _ _
            have : 2 ^ (from_.fraction.val + 1) ≤ 2 ^ 53 := Nat.pow_le_pow_right (by decide) (by have := hfrom.man_le; omega); omega
          apply WP.spec_bind (kept_spec r x.negative (UScalar.cast .U128 x.digits) (IScalar.hcast .U32 i1) false
            (by rw [hi2_v]; omega) hm_lt127 hfit)
          intro i3 hi3
          rw [WP.spec_ok]
          have hi3_u : (UScalar.cast .U128 i3).val = i3.val := by
            rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (lt_trans (by scalar_tac : i3.val < 2 ^ 64)
              (by simp only [UScalarTy.numBits]; norm_num))
          simp only [hge0, ↓reduceIte, hi3_u, hi3, hm_u, hi2_v, hxn]
    apply WP.spec_bind hsz1
    intro s1 hs1
    have hsz2 : (if s1 > end_ then ok end_ else ok s1) ⦃ s2 => s2.val ≤ end_.val ∧ s2.val = min s1.val end_.val ⦄ := by
      by_cases hgt : end_.val < s1.val
      · rw [ite_is (show s1 > end_ from (UScalar.lt_equiv _ _).mpr hgt), WP.spec_ok]; exact ⟨le_rfl, by omega⟩
      · rw [ite_not (show ¬ s1 > end_ from fun h => hgt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]; exact ⟨by omega, by omega⟩
    apply WP.spec_bind hsz2
    intro s2 ⟨hs2_le, hs2_eq⟩
    apply WP.spec_mono (hfinish neg s2 hxn hs2_le)
    intro out hout
    rw [hout, hs2_eq, hs1, hend_v, hxn]
    exact hclamp_eq neg (if e ≥ 0 then m * 2 ^ e.toNat else (nvRounding r).shift neg m (-e).toNat false)

/-! ## `filled`, `sum`, `add`, `sub`, `fma` -/

theorem filled_spec (a : codegen.semantics.Exact) (ha_pos : 0 < a.digits.val)
    (ha_lt : a.digits.val < 2 ^ 106) (he_lo : -10000 ≤ a.exponent.val) (he_hi : a.exponent.val ≤ 10000) :
    codegen.semantics.filled a ⦃ a1 =>
      a1.negative = a.negative ∧ a1.more = a.more ∧
      2 ^ 125 ≤ a1.digits.val ∧ a1.digits.val < 2 ^ 126 ∧
      2 ^ 20 ∣ a1.digits.val ∧
      a1.exponent.val ≤ a.exponent.val ∧ a.exponent.val - 125 ≤ a1.exponent.val ∧
      a1.digits.val = a.digits.val * 2 ^ (a.exponent.val - a1.exponent.val).toNat ⦄ := by
  unfold codegen.semantics.filled
  have ha_nz : a.digits.val ≠ 0 := by omega
  apply WP.spec_bind (length_spec a.digits)
  intro i hi
  simp only [ha_nz, ↓reduceIte] at hi
  have hlog_le : Nat.log2 a.digits.val ≤ 105 := by have := (Nat.log2_lt ha_nz).mpr ha_lt; omega
  apply WP.spec_bind (UScalar.sub_spec (x := 126#u32) (y := i) (by rw [hi]; change Nat.log2 a.digits.val + 1 ≤ 126; omega))
  intro by_ ⟨hby, _⟩
  have hby_v : by_.val = 125 - Nat.log2 a.digits.val := by rw [hby, hi]; change 126 - (Nat.log2 a.digits.val + 1) = _; omega
  have hby_ge20 : 20 ≤ by_.val := by omega
  apply WP.spec_bind (U128.ShiftLeft_spec a.digits by_ (by omega))
  intro i1 ⟨hi1, _⟩
  have hmul_lo : 2 ^ 125 ≤ a.digits.val * 2 ^ by_.val := by
    have := Nat.log2_self_le ha_nz
    calc 2 ^ 125 = 2 ^ Nat.log2 a.digits.val * 2 ^ by_.val := by rw [← Nat.pow_add]; congr 1; omega
      _ ≤ a.digits.val * 2 ^ by_.val := Nat.mul_le_mul_right _ this
  have hmul_hi : a.digits.val * 2 ^ by_.val < 2 ^ 126 := by
    have := Nat.lt_log2_self (n := a.digits.val)
    calc a.digits.val * 2 ^ by_.val < 2 ^ (Nat.log2 a.digits.val + 1) * 2 ^ by_.val :=
          Nat.mul_lt_mul_of_pos_right this (Nat.two_pow_pos _)
      _ = 2 ^ 126 := by rw [← Nat.pow_add]; congr 1; omega
  have hi1_v : i1.val = a.digits.val * 2 ^ by_.val := by
    rw [hi1, Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (lt_trans hmul_hi (by simp only [U128.size, U128.numBits, UScalarTy.numBits]; decide))
  simp only [lift, bind_ok]
  have hi2_v : (UScalar.hcast .I32 by_).val = (by_.val : Int) := i32_hcast_of_u32 by_ (by omega)
  apply WP.spec_bind (IScalar.sub_spec (x := a.exponent) (y := UScalar.hcast .I32 by_)
    (by rw [hi2_v]; simp only [IScalar.min, IScalarTy.numBits]; omega)
    (by rw [hi2_v]; simp only [IScalar.max, IScalarTy.numBits]; omega))
  intro i3 hi3
  rw [WP.spec_ok]; dsimp only
  refine ⟨rfl, rfl, by rwa [hi1_v], by rwa [hi1_v], ?_, by rw [hi3, hi2_v]; omega, by rw [hi3, hi2_v]; omega, ?_⟩
  · rw [hi1_v]
    have : 2 ^ 20 ∣ 2 ^ by_.val := Nat.pow_dvd_pow 2 hby_ge20
    exact dvd_mul_of_dvd_right this _
  · rw [hi1_v, hi3, hi2_v]; congr 2; omega

/-- Helper for the non-zero branch of `sum` followed by `Format.round`. -/
private theorem sum_nonzero_round_spec (of : codegen.semantics.Format) (hof : ValidFormat of)
    (r : codegen.semantics.Rounding) (a b : codegen.semantics.Exact)
    (ha_pos : 0 < a.digits.val) (hb_pos : 0 < b.digits.val)
    (ha_lt : a.digits.val < 2 ^ 106) (hb_lt : b.digits.val < 2 ^ 106)
    (hea_lo : -10000 ≤ a.exponent.val) (hea_hi : a.exponent.val ≤ 10000)
    (heb_lo : -10000 ≤ b.exponent.val) (heb_hi : b.exponent.val ≤ 10000) :
    codegen.semantics.sum r a b
    ⦃ res =>
      codegen.semantics.Format.round of r false res ⦃ out =>
        let (n, m, e) := NV.Num.addExact (nvRounding r) a.negative a.digits.val a.exponent.val
          b.negative b.digits.val b.exponent.val
        out.val = (nvFormat of).round (nvRounding r) .ieee n m e ⦄ ⦄ := by
  unfold codegen.semantics.sum
  have ha_ne0 : a.digits ≠ 0#u128 := fun h => by have : a.digits.val = 0 := congrArg UScalar.val h; omega
  have hb_ne0 : b.digits ≠ 0#u128 := fun h => by have : b.digits.val = 0 := congrArg UScalar.val h; omega
  rw [ite_not ha_ne0, ite_not ha_ne0, ite_not hb_ne0]
  apply WP.spec_bind (filled_spec a ha_pos ha_lt hea_lo hea_hi)
  intro a1 ⟨han, _, ha1_lo, ha1_hi, ha1_d20, ha1_ele, ha1_ege, ha1_eq⟩
  apply WP.spec_bind (filled_spec b hb_pos hb_lt heb_lo heb_hi)
  intro b1 ⟨hbn, _, hb1_lo, hb1_hi, hb1_d20, hb1_ele, hb1_ege, hb1_eq⟩
  have hfirst : (if a1.exponent > b1.exponent then ok true
      else if a1.exponent = b1.exponent then ok (a1.digits >= b1.digits) else ok false)
      ⦃ f => f = decide (b1.exponent.val < a1.exponent.val ∨
               (a1.exponent.val = b1.exponent.val ∧ b1.digits.val ≤ a1.digits.val)) ⦄ := by
    by_cases hgt : b1.exponent.val < a1.exponent.val
    · rw [ite_is (show a1.exponent > b1.exponent from (IScalar.lt_equiv _ _).mpr hgt), WP.spec_ok]; simp [hgt]
    · rw [ite_not (show ¬ a1.exponent > b1.exponent from fun h => hgt ((IScalar.lt_equiv _ _).mp h))]
      by_cases heq : a1.exponent.val = b1.exponent.val
      · rw [ite_is (show a1.exponent = b1.exponent by scalar_tac), WP.spec_ok]
        by_cases hge : b1.digits.val ≤ a1.digits.val
        · simp [heq, hge, (UScalar.le_equiv _ _).mpr hge]
        · simp [heq, hge, show ¬ (a1.digits >= b1.digits) from fun h => hge ((UScalar.le_equiv _ _).mp h)]
      · rw [ite_not (show ¬ a1.exponent = b1.exponent from fun h => heq (by rw [h])), WP.spec_ok]; simp [hgt, heq]
  apply WP.spec_bind hfirst
  intro is_first his_first
  -- Establish unified invariants for `(ln, ld, le)` (larger) and `(sn, sd, se)` (smaller) after swap.
  suffices hbody : ∀ (ln : Bool) (ld : Std.U128) (le : Std.I32) (sn : Bool) (sd : Std.U128) (se : Std.I32),
      2 ^ 125 ≤ ld.val → ld.val < 2 ^ 126 → 2 ^ 125 ≤ sd.val → sd.val < 2 ^ 126 →
      2 ^ 20 ∣ sd.val → se.val ≤ le.val → (le.val = se.val → sd.val ≤ ld.val) →
      -10200 ≤ le.val → le.val ≤ 10000 → -10200 ≤ se.val → se.val ≤ 10000 →
      (
        let (n, m, e) := NV.Num.addExact (nvRounding r) a.negative a.digits.val a.exponent.val
          b.negative b.digits.val b.exponent.val
        let (n', m', e') := NV.Num.addExact (nvRounding r) ln ld.val le.val sn sd.val se.val
        (nvFormat of).round (nvRounding r) .ieee n m e = (nvFormat of).round (nvRounding r) .ieee n' m' e') →
      (do
        let i4 ← le - se
        let «by» ← lift (IScalar.hcast .U32 i4)
        let (part, more) ← if «by» > 125#u32 then ok (0#u128, true)
          else do let i5 ← 1#u128 <<< «by»; let i6 ← sd / i5; let i7 ← sd % i5; ok (i6, i7 != 0#u128)
        (if ln = sn then do let i5 ← ld + part; ok ({ negative := ln, digits := i5, exponent := le, more } : codegen.semantics.Exact)
        else do
          let i5 ← ld - part; let i6 ← lift (UScalar.cast_fromBool .U128 more); let digits ← i5 - i6
          if digits = 0#u128 then
            match r with
            | .Nearest => ok ({ negative := false, digits, exponent := le, more } : codegen.semantics.Exact)
            | .Zero => ok ({ negative := false, digits, exponent := le, more } : codegen.semantics.Exact)
            | .Down => ok ({ negative := true, digits, exponent := le, more } : codegen.semantics.Exact)
            | .Up => ok ({ negative := false, digits, exponent := le, more } : codegen.semantics.Exact)
          else ok ({ negative := ln, digits, exponent := le, more } : codegen.semantics.Exact)))
      ⦃ res =>
        codegen.semantics.Format.round of r false res ⦃ out =>
          let (n, m, e) := NV.Num.addExact (nvRounding r) a.negative a.digits.val a.exponent.val
            b.negative b.digits.val b.exponent.val
          out.val = (nvFormat of).round (nvRounding r) .ieee n m e ⦄ ⦄ by
    have hadd_eq : ∀ (n1 n2 : Bool) (m1 m2 : Nat) (e1 e2 : Int) (j1 j2 : Nat),
        let (n, m, e) := NV.Num.addExact (nvRounding r) n1 m1 e1 n2 m2 e2
        let (n', m', e') := NV.Num.addExact (nvRounding r) n1 (m1 * 2 ^ j1) (e1 - j1) n2 (m2 * 2 ^ j2) (e2 - j2)
        (nvFormat of).round (nvRounding r) .ieee n m e = (nvFormat of).round (nvRounding r) .ieee n' m' e' := by
      intro n1 n2 m1 m2 e1 e2 j1 j2
      unfold NV.Num.addExact; simp only [NV.Num.pow2_eq]
      set emin := min e1 e2
      set emin' := min (e1 - j1) (e2 - j2)
      have hle : emin' ≤ emin := by omega
      set d := (emin - emin').toNat
      have hd_eq : emin' = emin - d := by omega
      have h1 : m1 * 2 ^ j1 * 2 ^ (e1 - j1 - emin').toNat = (m1 * 2 ^ (e1 - emin).toNat) * 2 ^ d := by
        rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add]; congr 2; omega
      have h2 : m2 * 2 ^ j2 * 2 ^ (e2 - j2 - emin').toNat = (m2 * 2 ^ (e2 - emin).toNat) * 2 ^ d := by
        rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add]; congr 2; omega
      rw [h1, h2]
      generalize hA : m1 * 2 ^ (e1 - emin).toNat = A
      generalize hB : m2 * 2 ^ (e2 - emin).toNat = B
      set s : Int := (if n1 then -(A : Int) else A) + (if n2 then -(B : Int) else B)
      have hs' : (if n1 then -((A * 2 ^ d : Nat) : Int) else (A * 2 ^ d : Nat)) +
          (if n2 then -((B * 2 ^ d : Nat) : Int) else (B * 2 ^ d : Nat)) = s * (2 ^ d : Nat) := by
        cases n1 <;> cases n2 <;> dsimp [s] <;> ring
      rw [hs']
      have hdp : (0 : Int) < (2 ^ d : Nat) := by positivity
      by_cases hs0 : s = 0
      · simp [hs0, NV.Num.Format.round, NV.Num.Format.roundWith]
      · have hsn0 : s * (2 ^ d : Nat) ≠ 0 := mul_ne_zero hs0 hdp.ne'
        have hlt_iff : decide (s * (2 ^ d : Nat) < 0) = decide (s < 0) := by
          by_cases h : s < 0
          · have : s * (2 ^ d : Nat) < 0 := mul_neg_of_neg_of_pos h hdp
            rw [decide_eq_true h, decide_eq_true this]
          · have : ¬ s * (2 ^ d : Nat) < 0 := not_lt.mpr (mul_nonneg (not_lt.mp h) hdp.le)
            rw [decide_eq_false h, decide_eq_false this]
        have habs : (s * (2 ^ d : Nat)).natAbs = s.natAbs * 2 ^ d := by
          rw [Int.natAbs_mul, Int.natAbs_natCast]
        simp only [hs0, hsn0, ↓reduceIte, hlt_iff, habs, hd_eq]
        exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee _ s.natAbs emin d).symm
    have hcomm : NV.Num.addExact (nvRounding r) a1.negative a1.digits.val a1.exponent.val
        b1.negative b1.digits.val b1.exponent.val =
        NV.Num.addExact (nvRounding r) b1.negative b1.digits.val b1.exponent.val
        a1.negative a1.digits.val a1.exponent.val := by
      unfold NV.Num.addExact; dsimp only
      rw [min_comm b1.exponent.val a1.exponent.val,
        Int.add_comm (if b1.negative then _ else _) (if a1.negative then _ else _)]
      cases a1.negative <;> cases b1.negative <;> simp
    have hscaled :
        let (n, m, e) := NV.Num.addExact (nvRounding r) a.negative a.digits.val a.exponent.val
          b.negative b.digits.val b.exponent.val
        let (n', m', e') := NV.Num.addExact (nvRounding r) a1.negative a1.digits.val a1.exponent.val
          b1.negative b1.digits.val b1.exponent.val
        (nvFormat of).round (nvRounding r) .ieee n m e = (nvFormat of).round (nvRounding r) .ieee n' m' e' := by
      have := hadd_eq a.negative b.negative a.digits.val b.digits.val a.exponent.val b.exponent.val
        (a.exponent.val - a1.exponent.val).toNat (b.exponent.val - b1.exponent.val).toNat
      have hae : a.exponent.val - ↑(a.exponent.val - a1.exponent.val).toNat = a1.exponent.val := by omega
      have hbe : b.exponent.val - ↑(b.exponent.val - b1.exponent.val).toNat = b1.exponent.val := by omega
      rw [← ha1_eq, ← hb1_eq, hae, hbe] at this
      rw [han, hbn]; exact this
    cases hf_b : is_first
    · rw [hf_b] at his_first
      have hcond : ¬ (b1.exponent.val < a1.exponent.val ∨
          (a1.exponent.val = b1.exponent.val ∧ b1.digits.val ≤ a1.digits.val)) := by
        intro hc; rw [decide_eq_true hc] at his_first; cases his_first
      rw [ite_not (by decide : ¬ (false = true)), bind_ok]; dsimp only
      exact hbody b1.negative b1.digits b1.exponent a1.negative a1.digits a1.exponent
        hb1_lo hb1_hi ha1_lo ha1_hi ha1_d20 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        (by rwa [hcomm] at hscaled)
    · rw [hf_b] at his_first
      have hcond : b1.exponent.val < a1.exponent.val ∨
          (a1.exponent.val = b1.exponent.val ∧ b1.digits.val ≤ a1.digits.val) := by
        by_contra hc; rw [decide_eq_false hc] at his_first; cases his_first
      rw [ite_is (rfl : true = true), bind_ok]; dsimp only
      exact hbody a1.negative a1.digits a1.exponent b1.negative b1.digits b1.exponent
        ha1_lo ha1_hi hb1_lo hb1_hi hb1_d20 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
        hscaled
  intro ln ld le sn sd se hld_lo hld_hi hsd_lo hsd_hi hsd_d20 hse_le htie hle_lo hle_hi hse_lo hse_hi hgoal_eq
  dsimp only at hgoal_eq
  apply WP.spec_bind (IScalar.sub_spec (x := le) (y := se)
    (by simp only [IScalar.min, IScalarTy.numBits]; omega)
    (by simp only [IScalar.max, IScalarTy.numBits]; omega))
  intro i4 hi4
  simp only [lift, bind_ok]
  have hby_v : (IScalar.hcast .U32 i4).val = (le.val - se.val).toNat := by
    rw [u32_hcast_of_i32 i4 (by rw [hi4]; omega), hi4]
  set by_ := (IScalar.hcast .U32 i4)
  set d := by_.val
  have hse_eq : se.val = le.val - d := by omega
  have hpart : (if by_ > 125#u32 then ok (0#u128, true) else do
      let i5 ← 1#u128 <<< by_; let i6 ← sd / i5; let i7 ← sd % i5; ok (i6, i7 != 0#u128))
      ⦃ p => p.1.val = sd.val / 2 ^ d ∧ p.2 = (sd.val % 2 ^ d != 0) ∧
        (p.2 = true → 0 < d ∧ 21 ≤ d) ⦄ := by
    by_cases hbig : 125 < d
    · rw [ite_is (show by_ > 125#u32 from (UScalar.lt_equiv _ _).mpr (by simpa using hbig)), WP.spec_ok]
      have hlt : sd.val < 2 ^ d := lt_of_lt_of_le hsd_hi (Nat.pow_le_pow_right (by decide) (by omega))
      have hsd_nz : sd.val ≠ 0 := by have := Nat.two_pow_pos 125; omega
      refine ⟨(Nat.div_eq_of_lt hlt).symm, ?_, fun _ => ⟨by omega, by omega⟩⟩
      rw [Nat.mod_eq_of_lt hlt]; simp [hsd_nz]
    · rw [ite_not (show ¬ by_ > 125#u32 from fun h => hbig (by simpa using (UScalar.lt_equiv _ _).mp h))]
      apply WP.spec_bind (shl1_u128 (s := by_) (by omega))
      intro i5 hi5
      apply WP.spec_bind (U128.div_spec sd (by rw [hi5]; positivity))
      intro i6 hi6
      apply WP.spec_bind (U128.rem_spec sd (by rw [hi5]; positivity))
      intro i7 hi7
      rw [WP.spec_ok]; dsimp only
      have hnz_eq : (i7 != 0#u128) = (sd.val % 2 ^ d != 0) := by
        by_cases h0 : i7 = 0#u128
        · have hz : sd.val % 2 ^ d = 0 := by rw [← hi5, ← hi7, h0]; rfl
          rw [h0, hz]; rfl
        · have hnz : sd.val % 2 ^ d ≠ 0 := fun hc => h0 (by
            have hi7z : i7.val = 0 := by rw [hi7, hi5, hc]
            cases i7 with | mk bv => exact congrArg UScalar.mk (BitVec.eq_of_toNat_eq hi7z))
          rw [bne_iff_ne.mpr h0, bne_iff_ne.mpr hnz]
      refine ⟨by rw [hi6, hi5], hnz_eq, ?_⟩
      intro htr
      rw [hnz_eq] at htr
      have hrem_nz : sd.val % 2 ^ d ≠ 0 := bne_iff_ne.mp htr
      have hd_ge21 : 21 ≤ d := by
        by_contra hlt21
        have hdvd : 2 ^ d ∣ sd.val := dvd_trans (Nat.pow_dvd_pow 2 (by omega)) hsd_d20
        exact hrem_nz (Nat.mod_eq_zero_of_dvd hdvd)
      exact ⟨by omega, hd_ge21⟩
  apply WP.spec_bind hpart
  rintro ⟨part, more⟩ ⟨hpart_v, hmore_v, hmore_d⟩
  dsimp only at hpart_v hmore_v hmore_d ⊢
  -- Rewrite the target using `hgoal_eq` and simplify `NV.Num.addExact` on `(ln, ld, le)` and `(sn, sd, se)`.
  have hadd_ls : NV.Num.addExact (nvRounding r) ln ld.val le.val sn sd.val se.val =
      if ln == sn then (ln, ld.val * 2 ^ d + sd.val, se.val)
      else
        let diff := ld.val * 2 ^ d - sd.val
        if diff = 0 then (nvRounding r == .rm, 0, se.val) else (ln, diff, se.val) := by
    unfold NV.Num.addExact; simp only [NV.Num.pow2_eq]
    have hmin : min le.val se.val = se.val := min_eq_right hse_le
    have hed : (le.val - se.val).toNat = d := hby_v.symm
    have hse0 : (se.val - se.val).toNat = 0 := by simp
    rw [hmin, hed, hse0, Nat.pow_zero, Nat.mul_one]
    have hge_ls : sd.val ≤ ld.val * 2 ^ d := by
      rcases Nat.eq_zero_or_pos d with hd0 | hdpos
      · have hle_eq : le.val = se.val := by omega
        rw [hd0, Nat.pow_zero, Nat.mul_one]; exact htie hle_eq
      · exact Nat.le_of_lt (calc sd.val < 2 ^ 126 := hsd_hi
          _ = 2 ^ 125 * 2 ^ 1 := by rw [← Nat.pow_add]
          _ ≤ ld.val * 2 ^ d := Nat.mul_le_mul hld_lo (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)))
    have hld_pos : 0 < ld.val * 2 ^ d :=
      Nat.mul_pos (lt_of_lt_of_le (Nat.two_pow_pos 125) hld_lo) (Nat.two_pow_pos d)
    cases ln <;> cases sn
    · -- false, false
      have hnz : ((ld.val * 2 ^ d : Nat) : Int) + (sd.val : Int) ≠ 0 := by omega
      have hnn : ¬ ((ld.val * 2 ^ d : Nat) : Int) + (sd.val : Int) < 0 := by omega
      simp only [Bool.false_eq_true, beq_self_eq_true, ↓reduceIte, hnz, hnn, decide_false]
      refine Prod.ext rfl (Prod.ext ?_ rfl); dsimp only; omega
    · -- false, true
      by_cases heq : ld.val * 2 ^ d = sd.val
      · have hz : ((ld.val * 2 ^ d : Nat) : Int) + -(sd.val : Int) = 0 := by omega
        have hd0 : ld.val * 2 ^ d - sd.val = 0 := by omega
        simp only [Bool.false_eq_true, ↓reduceIte, hz, hd0, beq_iff_eq]
      · have hgt : sd.val < ld.val * 2 ^ d := by omega
        have hnz : ((ld.val * 2 ^ d : Nat) : Int) + -(sd.val : Int) ≠ 0 := by omega
        have hnn : ¬ ((ld.val * 2 ^ d : Nat) : Int) + -(sd.val : Int) < 0 := by omega
        have hdn : ld.val * 2 ^ d - sd.val ≠ 0 := by omega
        simp only [Bool.false_eq_true, ↓reduceIte, hnz, hnn, hdn, decide_false, beq_iff_eq]
        refine Prod.ext rfl (Prod.ext ?_ rfl); dsimp only; omega
    · -- true, false
      by_cases heq : ld.val * 2 ^ d = sd.val
      · have hz : -((ld.val * 2 ^ d : Nat) : Int) + (sd.val : Int) = 0 := by omega
        have hd0 : ld.val * 2 ^ d - sd.val = 0 := by omega
        simp only [Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hz, hd0, beq_iff_eq]
      · have hgt : sd.val < ld.val * 2 ^ d := by omega
        have hnz : -((ld.val * 2 ^ d : Nat) : Int) + (sd.val : Int) ≠ 0 := by omega
        have hng : -((ld.val * 2 ^ d : Nat) : Int) + (sd.val : Int) < 0 := by omega
        have hdn : ld.val * 2 ^ d - sd.val ≠ 0 := by omega
        simp only [Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hnz, hng, hdn, decide_true, beq_iff_eq]
        refine Prod.ext rfl (Prod.ext ?_ rfl); dsimp only; omega
    · -- true, true
      have hnz : -((ld.val * 2 ^ d : Nat) : Int) + -(sd.val : Int) ≠ 0 := by omega
      have hng : -((ld.val * 2 ^ d : Nat) : Int) + -(sd.val : Int) < 0 := by omega
      simp only [beq_self_eq_true, ↓reduceIte, hnz, hng, decide_true]
      refine Prod.ext rfl (Prod.ext ?_ rfl); dsimp only; omega
  have hpart_le : part.val ≤ ld.val := by
    rw [hpart_v]
    rcases Nat.eq_zero_or_pos d with hd0 | hdpos
    · rw [hd0, Nat.pow_zero, Nat.div_one]; exact htie (by omega)
    · have : sd.val / 2 ^ d < 2 ^ 125 := by
        apply Nat.div_lt_of_lt_mul
        calc sd.val < 2 ^ 126 := hsd_hi
          _ = 2 ^ 125 * 2 ^ 1 := by rw [← Nat.pow_add]
          _ ≤ 2 ^ 125 * 2 ^ d := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega))
          _ = 2 ^ d * 2 ^ 125 := Nat.mul_comm _ _
      omega
  have hman_le := hof.man_le
  by_cases hsame : ln = sn
  · simp only [hsame, ↓reduceIte]
    have hsum_lt : ld.val + part.val < 2 ^ 127 := by
      have hp : part.val < 2 ^ 126 := by rw [hpart_v]; exact lt_of_le_of_lt (Nat.div_le_self _ _) hsd_hi
      calc ld.val + part.val < 2 ^ 126 + 2 ^ 126 := Nat.add_lt_add hld_hi hp
        _ = 2 ^ 127 := by norm_num
    apply WP.spec_bind (UScalar.add_spec (x := ld) (y := part) (by
      simp only [UScalar.max, UScalarTy.numBits]
      exact Nat.le_of_lt (lt_of_lt_of_le hsum_lt (by norm_num))))
    intro i5 hi5
    rw [WP.spec_ok]
    apply WP.spec_mono (round_spec of hof r false _ (by dsimp only; rw [hi5]; exact hsum_lt)
      (by dsimp only; omega) (by dsimp only; omega))
    intro out hout; dsimp only at hout
    rw [hgoal_eq, hadd_ls, hsame]; simp only [beq_self_eq_true, ↓reduceIte]
    rw [hout, hi5, hse_eq]
    have hdecomp : ld.val * 2 ^ d + sd.val = (ld.val + part.val) * 2 ^ d + sd.val % 2 ^ d := by
      have := Nat.div_add_mod sd.val (2 ^ d)
      rw [← hpart_v, Nat.mul_comm (2 ^ d)] at this
      rw [Nat.add_mul, Nat.add_assoc, this]
    rw [hdecomp]
    cases hm_b : more
    · rw [hm_b] at hmore_v
      have hrem0 : sd.val % 2 ^ d = 0 := by by_contra hc; simp [hc] at hmore_v
      rw [hrem0, Nat.add_zero]
      exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee sn (ld.val + part.val) le.val d).symm
    · obtain ⟨hd_pos, _⟩ := hmore_d hm_b
      rw [hm_b] at hmore_v
      have hrem_pos : 0 < sd.val % 2 ^ d := by by_contra hc; simp [show sd.val % 2 ^ d = 0 by omega] at hmore_v
      have hrem_lt : sd.val % 2 ^ d < 2 ^ d := Nat.mod_lt _ (Nat.two_pow_pos d)
      have hsum_pos : 0 < ld.val + part.val :=
        lt_of_lt_of_le (Nat.two_pow_pos 125) (Nat.le_trans hld_lo (Nat.le_add_right _ _))
      have hlog_ge : (nvFormat of).man < Nat.log2 (ld.val + part.val) := by
        have h1 : 125 ≤ Nat.log2 (ld.val + part.val) :=
          (Nat.le_log2 (Nat.pos_iff_ne_zero.mp hsum_pos)).mpr (Nat.le_trans hld_lo (Nat.le_add_right _ _))
        simp only [nvFormat]; omega
      exact (round_sticky_div (nvFormat of) (nvRounding r) .ieee sn (ld.val + part.val) (sd.val % 2 ^ d) d le.val
        hsum_pos hd_pos hrem_pos hrem_lt hlog_ge).symm
  · simp only [hsame, ↓reduceIte]
    apply WP.spec_bind (UScalar.sub_spec (x := ld) (y := part) hpart_le)
    intro i5 ⟨hi5, _⟩
    have hcb : (UScalar.cast_fromBool .U128 more).val = if more then 1 else 0 := by cases more <;> rfl
    have hmore_sub : (if more then 1 else 0) ≤ i5.val := by
      cases hm_b : more
      · simp
      · obtain ⟨_, hd21⟩ := hmore_d hm_b
        have hp_lt : part.val < 2 ^ 105 := by
          rw [hpart_v]; apply Nat.div_lt_of_lt_mul
          calc sd.val < 2 ^ 126 := hsd_hi
            _ = 2 ^ 105 * 2 ^ 21 := by rw [← Nat.pow_add]
            _ ≤ 2 ^ 105 * 2 ^ d := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) hd21)
            _ = 2 ^ d * 2 ^ 105 := Nat.mul_comm _ _
        have : 2 ^ 105 + 1 ≤ 2 ^ 125 := by norm_num
        rw [hi5]; simp; omega
    apply WP.spec_bind (UScalar.sub_spec (x := i5) (y := UScalar.cast_fromBool .U128 more) (by rw [hcb]; exact hmore_sub))
    intro digs ⟨hdigs, _⟩
    have hdigs_v : digs.val = ld.val - part.val - if more then 1 else 0 := by rw [hdigs, hi5, hcb]
    have hdigs_lt : digs.val < 2 ^ 127 :=
      lt_of_le_of_lt (by rw [hdigs_v]; exact Nat.le_trans (Nat.sub_le _ _) (Nat.sub_le _ _))
        (lt_trans hld_hi (by norm_num : 2 ^ 126 < 2 ^ 127))
    have hne_beq : (ln == sn) = false := beq_eq_false_iff_ne.mpr hsame
    have hres_spec : (if digs = 0#u128 then
        match r with
        | .Nearest => ok ({ negative := false, digits := digs, exponent := le, more } : codegen.semantics.Exact)
        | .Zero => ok { negative := false, digits := digs, exponent := le, more }
        | .Down => ok { negative := true, digits := digs, exponent := le, more }
        | .Up => ok { negative := false, digits := digs, exponent := le, more }
      else ok { negative := ln, digits := digs, exponent := le, more })
      ⦃ res => res.digits = digs ∧ res.exponent = le ∧ res.more = more ∧
        res.negative = if digs.val = 0 then (nvRounding r == .rm) else ln ⦄ := by
      by_cases hd0 : digs = 0#u128
      · simp only [hd0, ↓reduceIte]
        cases r <;> simp [nvRounding, WP.spec_ok]
      · simp only [hd0, ↓reduceIte, WP.spec_ok]
        have hnz : digs.val ≠ 0 := fun h => hd0 (by
          cases digs with | mk bv => exact congrArg UScalar.mk (BitVec.eq_of_toNat_eq h))
        simp [hnz]
    apply WP.spec_mono hres_spec
    intro res ⟨hres_d, hres_e, hres_m, hres_n⟩
    apply WP.spec_mono (round_spec of hof r false res (by rw [hres_d]; exact hdigs_lt)
      (by rw [hres_e]; omega) (by rw [hres_e]; omega))
    intro out hout
    rw [hgoal_eq, hadd_ls, hne_beq]; simp only [Bool.false_eq_true, ↓reduceIte]
    rw [hout, hres_d, hres_e, hres_m, hres_n, hse_eq]
    cases hm_b : more
    · rw [hm_b] at hmore_v hdigs_v
      have hrem0 : sd.val % 2 ^ d = 0 := by by_contra hc; simp [hc] at hmore_v
      have hsd_eq : sd.val = part.val * 2 ^ d := by
        have := Nat.div_add_mod sd.val (2 ^ d)
        rw [← hpart_v, hrem0, Nat.add_zero, Nat.mul_comm] at this; exact this.symm
      have hdiff_eq : ld.val * 2 ^ d - sd.val = digs.val * 2 ^ d := by
        rw [hsd_eq, ← Nat.sub_mul]; congr 1; simp at hdigs_v; omega
      rw [hdiff_eq]
      by_cases hdz : digs.val = 0
      · simp [hdz, NV.Num.Format.round, NV.Num.Format.roundWith]
      · have hdnz : digs.val * 2 ^ d ≠ 0 := Nat.mul_ne_zero hdz (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos d))
        simp only [hdz, hdnz, ↓reduceIte]
        exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee ln digs.val le.val d).symm
    · obtain ⟨hd_pos, hd21⟩ := hmore_d hm_b
      rw [hm_b] at hmore_v hdigs_v
      have hrem_pos : 0 < sd.val % 2 ^ d := by by_contra hc; simp [show sd.val % 2 ^ d = 0 by omega] at hmore_v
      have hrem_lt : sd.val % 2 ^ d < 2 ^ d := Nat.mod_lt _ (Nat.two_pow_pos d)
      have hp_lt : part.val < 2 ^ 105 := by
        rw [hpart_v]; apply Nat.div_lt_of_lt_mul
        calc sd.val < 2 ^ 126 := hsd_hi
          _ = 2 ^ 105 * 2 ^ 21 := by rw [← Nat.pow_add]
          _ ≤ 2 ^ 105 * 2 ^ d := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) hd21)
          _ = 2 ^ d * 2 ^ 105 := Nat.mul_comm _ _
      have hdigs_ge : 2 ^ 124 ≤ digs.val := by
        have hgap : 2 ^ 124 + 2 ^ 105 + 1 ≤ 2 ^ 125 := by norm_num
        simp only [↓reduceIte] at hdigs_v
        rw [hdigs_v]
        apply Nat.le_sub_of_add_le
        apply Nat.le_sub_of_add_le
        calc 2 ^ 124 + 1 + part.val ≤ 2 ^ 124 + 1 + 2 ^ 105 := Nat.add_le_add_left (Nat.le_of_lt hp_lt) _
          _ = 2 ^ 124 + 2 ^ 105 + 1 := by ring
          _ ≤ 2 ^ 125 := hgap
          _ ≤ ld.val := hld_lo
      have hdigs_pos : 0 < digs.val := lt_of_lt_of_le (Nat.two_pow_pos 124) hdigs_ge
      have hdigs_nz : digs.val ≠ 0 := Nat.pos_iff_ne_zero.mp hdigs_pos
      have hdiff_eq : ld.val * 2 ^ d - sd.val = digs.val * 2 ^ d + (2 ^ d - sd.val % 2 ^ d) := by
        have hsd_sp := Nat.div_add_mod sd.val (2 ^ d)
        rw [← hpart_v, Nat.mul_comm (2 ^ d)] at hsd_sp
        simp only [↓reduceIte] at hdigs_v
        have hpl1 : part.val + 1 ≤ ld.val := by
          have := hmore_sub; rw [hm_b, hi5] at this; simp only [↓reduceIte] at this; omega
        have h1 : (digs.val + 1) * 2 ^ d + part.val * 2 ^ d = ld.val * 2 ^ d := by
          rw [← Nat.add_mul]; congr 1; omega
        rw [Nat.add_mul, Nat.one_mul] at h1; omega
      have hdiff_nz : ld.val * 2 ^ d - sd.val ≠ 0 := by
        rw [hdiff_eq]; exact Nat.pos_iff_ne_zero.mp (Nat.add_pos_left (Nat.mul_pos hdigs_pos (Nat.two_pow_pos d)) _)
      have hlog_ge : (nvFormat of).man < Nat.log2 digs.val := by
        have h1 : 124 ≤ Nat.log2 digs.val := (Nat.le_log2 hdigs_nz).mpr hdigs_ge
        simp only [nvFormat]; omega
      simp only [hdigs_nz, hdiff_nz, ↓reduceIte]
      rw [hdiff_eq]
      exact (round_sticky_div (nvFormat of) (nvRounding r) .ieee ln digs.val (2 ^ d - sd.val % 2 ^ d) d le.val
        hdigs_pos hd_pos (by omega) (by omega) hlog_ge).symm

/-- `sum` followed by `Format.round` refines `NV.Num.addExact` followed by `NV.Num.Format.round`. -/
theorem sum_round_spec (of : codegen.semantics.Format) (hof : ValidFormat of)
    (r : codegen.semantics.Rounding) (a b : codegen.semantics.Exact)
    (ha_lt : a.digits.val < 2 ^ 106) (hb_lt : b.digits.val < 2 ^ 106)
    (hea_lo : -10000 ≤ a.exponent.val) (hea_hi : a.exponent.val ≤ 10000)
    (heb_lo : -10000 ≤ b.exponent.val) (heb_hi : b.exponent.val ≤ 10000)
    (ham : a.more = false) (hbm : b.more = false) :
    (do let s ← codegen.semantics.sum r a b; codegen.semantics.Format.round of r false s)
    ⦃ out =>
      let (n, m, e) := NV.Num.addExact (nvRounding r) a.negative a.digits.val a.exponent.val
        b.negative b.digits.val b.exponent.val
      out.val = (nvFormat of).round (nvRounding r) .ieee n m e ⦄ := by
  by_cases ha0 : a.digits = 0#u128
  · unfold codegen.semantics.sum
    rw [ite_is ha0]
    have ha_v0 : a.digits.val = 0 := by rw [ha0]; rfl
    by_cases hb0 : b.digits = 0#u128
    · rw [ite_is hb0]
      have hb_v0 : b.digits.val = 0 := by rw [hb0]; rfl
      have hzero_res : (if a.negative = b.negative then ok a else
          match r with
          | .Nearest => ok { a with negative := false }
          | .Zero => ok { a with negative := false }
          | .Down => ok { a with negative := true }
          | .Up => ok { a with negative := false })
          ⦃ s => s.digits = 0#u128 ∧ s.negative = if a.negative == b.negative then a.negative else (nvRounding r == .rm) ⦄ := by
        by_cases hsn : a.negative = b.negative
        · rw [ite_is hsn, WP.spec_ok]; simp [ha0, hsn]
        · rw [ite_not hsn]; have hne : (a.negative == b.negative) = false := beq_eq_false_iff_ne.mpr hsn
          cases r <;> simp [ha0, hne, nvRounding, WP.spec_ok]
      apply WP.spec_bind hzero_res
      intro s ⟨hsd, hsn⟩
      unfold codegen.semantics.Format.round; rw [ite_is hsd]
      apply WP.spec_mono (zero_spec of hof s.negative)
      intro out hout
      rw [hout, hsn]; simp [NV.Num.addExact, ha_v0, hb_v0, NV.Num.Format.round, NV.Num.Format.roundWith, nvFormat]
    · rw [ite_not hb0, ite_is ha0, bind_ok]
      have hb_nz : b.digits.val ≠ 0 := by intro h; apply hb0; scalar_tac
      apply WP.spec_mono (round_spec of hof r false b (by omega) (by omega) (by omega))
      intro out hout
      rw [hout, hbm]
      unfold NV.Num.addExact; simp only [NV.Num.pow2_eq, ha_v0, Nat.zero_mul, Nat.cast_zero, neg_zero, ite_self, zero_add]
      set db := (b.exponent.val - min a.exponent.val b.exponent.val).toNat
      set mb' := b.digits.val * 2 ^ db
      have hpos : 0 < mb' := Nat.mul_pos (by omega) (Nat.two_pow_pos db)
      have hmin_eq : min a.exponent.val b.exponent.val = b.exponent.val - ↑db := by omega
      have hm_ne : ((mb' : Nat) : Int) ≠ 0 := by omega
      have hm_nlt : ¬ ((mb' : Nat) : Int) < 0 := by omega
      have hm_neg_ne : -((mb' : Nat) : Int) ≠ 0 := by omega
      have hm_neg_lt : -((mb' : Nat) : Int) < 0 := by omega
      cases b.negative
      · simp only [Bool.false_eq_true, ↓reduceIte, hm_ne, hm_nlt, Int.natAbs_natCast]
        rw [hmin_eq]
        exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee false b.digits.val b.exponent.val db).symm
      · simp only [↓reduceIte, hm_neg_ne, hm_neg_lt, Int.natAbs_neg, Int.natAbs_natCast]
        rw [hmin_eq]
        exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee true b.digits.val b.exponent.val db).symm
  · have ha_nz : a.digits.val ≠ 0 := by intro h; apply ha0; scalar_tac
    by_cases hb0 : b.digits = 0#u128
    · unfold codegen.semantics.sum
      rw [ite_not ha0, ite_not ha0, ite_is hb0, bind_ok]
      have hb_v0 : b.digits.val = 0 := by rw [hb0]; rfl
      apply WP.spec_mono (round_spec of hof r false a (by omega) (by omega) (by omega))
      intro out hout
      rw [hout, ham]
      unfold NV.Num.addExact; simp only [NV.Num.pow2_eq, hb_v0, Nat.zero_mul, Nat.cast_zero, neg_zero, ite_self, add_zero]
      set da := (a.exponent.val - min a.exponent.val b.exponent.val).toNat
      set ma' := a.digits.val * 2 ^ da
      have hpos : 0 < ma' := Nat.mul_pos (by omega) (Nat.two_pow_pos da)
      have hmin_eq : min a.exponent.val b.exponent.val = a.exponent.val - ↑da := by omega
      have hm_ne : ((ma' : Nat) : Int) ≠ 0 := by omega
      have hm_nlt : ¬ ((ma' : Nat) : Int) < 0 := by omega
      have hm_neg_ne : -((ma' : Nat) : Int) ≠ 0 := by omega
      have hm_neg_lt : -((ma' : Nat) : Int) < 0 := by omega
      cases a.negative
      · simp only [Bool.false_eq_true, ↓reduceIte, hm_ne, hm_nlt, Int.natAbs_natCast]
        rw [hmin_eq]
        exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee false a.digits.val a.exponent.val da).symm
      · simp only [↓reduceIte, hm_neg_ne, hm_neg_lt, Int.natAbs_neg, Int.natAbs_natCast]
        rw [hmin_eq]
        exact (NV.Num.Format.round_scale (nvFormat of) (nvRounding r) .ieee true a.digits.val a.exponent.val da).symm
    · have hb_nz : b.digits.val ≠ 0 := by intro h; apply hb0; scalar_tac
      apply WP.spec_bind (sum_nonzero_round_spec of hof r a b (by omega) (by omega) ha_lt hb_lt hea_lo hea_hi heb_lo heb_hi)
      intro res hres; exact hres

/-- `add` is nvgpu-lean's `NV.Num.add` (`ftz = false`). -/
theorem add_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a b : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.add of r a b ⦃ out =>
      out.val = NV.Num.add (nvFormat of) (nvRounding r) false a.val b.val ⦄ := by
  unfold codegen.semantics.add NV.Num.add NV.Num.Format.decodeIn
  simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.Format.flushResult]
  apply WP.spec_bind (decode_spec of hof a)
  intro x ⟨hx, _⟩
  apply WP.spec_bind (decode_spec of hof b)
  intro y ⟨hy, _⟩
  cases hda : (nvFormat of).decode a.val <;> rw [hda] at hx
  · simp only [valMatches] at hx; rw [hx]
    have hna : (nvFormat of).isNaN a.val = true := by simp [NV.Num.Format.isNaN, hda]
    have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [a.val] := by
      simp [NV.Num.Format.nanOf, List.find?, hna]
    rw [hnab]; exact nan_of_spec of hof a hna
  · rename_i na; simp only [valMatches] at hx; rw [hx.1, hx.2]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2]
      cases na <;> cases nb <;> simp only [bne_self_eq_false, bne_iff_ne, ne_eq, Bool.false_eq_true,
        Bool.true_eq_false, not_false_eq_true, ↓reduceIte, beq_self_eq_true]
      · exact infinity_spec of hof false
      · exact invalid_spec of hof
      · exact invalid_spec of hof
      · exact infinity_spec of hof true
    · simp only [valMatches] at hy; rw [hy.1]; exact infinity_spec of hof na
  · rename_i na ma ea
    obtain ⟨hma_lt, hea_lo, hea_hi⟩ := decode_fin_bounds of hof a na ma ea hda
    simp only [valMatches] at hx; rcases hx with ⟨hxk, hxn, hxm, hxe⟩; rw [hxk]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2]; exact infinity_spec of hof nb
    · rename_i nb mb eb
      obtain ⟨hmb_lt, heb_lo, heb_hi⟩ := decode_fin_bounds of hof b nb mb eb hdb
      simp only [valMatches] at hy; rcases hy with ⟨hyk, hyn, hym, hye⟩; rw [hyk]
      apply WP.spec_bind (exact_spec x)
      intro e he; subst he
      apply WP.spec_bind (exact_spec y)
      intro e1 he1; subst he1
      have hma_u : (UScalar.cast .U128 x.digits).val = ma := by
        rw [UScalar.cast_val_eq, hxm]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hma_lt
          (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; simp only [UScalarTy.numBits]; omega)))
      have hmb_u : (UScalar.cast .U128 y.digits).val = mb := by
        rw [UScalar.cast_val_eq, hym]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hmb_lt
          (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; simp only [UScalarTy.numBits]; omega)))
      have ha106 : (UScalar.cast .U128 x.digits).val < 2 ^ 106 := by
        rw [hma_u]; exact lt_of_lt_of_le hma_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
      have hb106 : (UScalar.cast .U128 y.digits).val < 2 ^ 106 := by
        rw [hmb_u]; exact lt_of_lt_of_le hmb_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
      apply WP.spec_mono (sum_round_spec of hof r
        { negative := x.negative, digits := UScalar.cast .U128 x.digits, exponent := x.exponent, more := false }
        { negative := y.negative, digits := UScalar.cast .U128 y.digits, exponent := y.exponent, more := false }
        ha106 hb106 (by rw [hxe]; omega) (by rw [hxe]; omega) (by rw [hye]; omega) (by rw [hye]; omega) rfl rfl)
      intro out hout; dsimp only at hout ⊢
      rwa [hxn, hyn, hma_u, hmb_u, hxe, hye] at hout

/-- `sub` is nvgpu-lean's `NV.Num.sub` (`ftz = false`). -/
theorem sub_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a b : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.sub of r a b ⦃ out =>
      out.val = NV.Num.sub (nvFormat of) (nvRounding r) false a.val b.val ⦄ := by
  unfold codegen.semantics.sub NV.Num.sub
  apply WP.spec_bind (is_nan_spec of hof b)
  intro bn hbn
  cases bn
  · simp only [Bool.false_eq_true, ↓reduceIte, ← hbn]
    apply WP.spec_bind (turned_spec of hof b)
    intro b2 hb2
    apply WP.spec_mono (add_refines of r a b2 hof)
    intro out hout; rw [hout, hb2]
  · simp only [↓reduceIte, ← hbn, bind_ok]
    exact add_refines of r a b hof

/-- `fma` is nvgpu-lean's `NV.Num.fma` (`ftz = false`). -/
theorem fma_refines (of : codegen.semantics.Format) (r : codegen.semantics.Rounding) (a b c : Std.U64)
    (hof : ValidFormat of) :
    codegen.semantics.fma of r a b c ⦃ out =>
      out.val = NV.Num.fma (nvFormat of) (nvRounding r) false a.val b.val c.val ⦄ := by
  unfold codegen.semantics.fma NV.Num.fma NV.Num.Format.decodeIn
  simp only [Bool.false_eq_true, ↓reduceIte, NV.Num.Format.flushResult]
  apply WP.spec_bind (decode_spec of hof a)
  intro x ⟨hx, _⟩
  apply WP.spec_bind (decode_spec of hof b)
  intro y ⟨hy, _⟩
  apply WP.spec_bind (decode_spec of hof c)
  intro z ⟨hz, _⟩
  cases hda : (nvFormat of).decode a.val <;> rw [hda] at hx
  · simp only [valMatches] at hx; rw [hx]
    have hna : (nvFormat of).isNaN a.val = true := by simp [NV.Num.Format.isNaN, hda]
    have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [a.val] := by
      simp [NV.Num.Format.nanOf, List.find?, hna]
    rw [hnab]; exact nan_of_spec of hof a hna
  · rename_i na; simp only [valMatches] at hx; rw [hx.1, hx.2]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2]
      cases hdc : (nvFormat of).decode c.val <;> rw [hdc] at hz
      · simp only [valMatches] at hz; rw [hz]
        have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
        have hnb : (nvFormat of).isNaN b.val = false := by simp [NV.Num.Format.isNaN, hdb]
        have hnc : (nvFormat of).isNaN c.val = true := by simp [NV.Num.Format.isNaN, hdc]
        have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [c.val] := by
          simp [NV.Num.Format.nanOf, List.find?, hna, hnb, hnc]
        rw [hnab]; exact nan_of_spec of hof c hnc
      · rename_i nc; simp only [valMatches] at hz; rw [hz.1, hz.2]; dsimp only
        unfold NV.Num.fma.addInf
        cases na <;> cases nb <;> cases nc <;> simp only [bne_self_eq_false, bne_iff_ne, ne_eq,
          Bool.false_eq_true, Bool.true_eq_false, not_false_eq_true, ↓reduceIte, beq_self_eq_true]
        · exact infinity_spec of hof false
        · exact invalid_spec of hof
        · exact invalid_spec of hof
        · exact infinity_spec of hof true
        · exact invalid_spec of hof
        · exact infinity_spec of hof true
        · exact infinity_spec of hof false
        · exact invalid_spec of hof
      · simp only [valMatches] at hz; rw [hz.1]; unfold NV.Num.fma.addInf; exact infinity_spec of hof (na != nb)
    · rename_i nb mb eb; simp only [valMatches] at hy; rcases hy with ⟨hyk, hyn, hym, _⟩; rw [hyk, hyn]
      cases hdc : (nvFormat of).decode c.val <;> rw [hdc] at hz
      · simp only [valMatches] at hz; rw [hz]
        have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
        have hnb : (nvFormat of).isNaN b.val = false := by simp [NV.Num.Format.isNaN, hdb]
        have hnc : (nvFormat of).isNaN c.val = true := by simp [NV.Num.Format.isNaN, hdc]
        have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [c.val] := by
          simp [NV.Num.Format.nanOf, List.find?, hna, hnb, hnc]
        rw [hnab]; exact nan_of_spec of hof c hnc
      · rename_i nc; simp only [valMatches] at hz; rw [hz.1, hz.2]; dsimp only
        by_cases hmb0 : mb = 0
        · rw [ite_is (show y.digits = 0#u64 by scalar_tac)]; simp only [hmb0, ↓reduceIte]; exact invalid_spec of hof
        · rw [ite_not (show ¬ y.digits = 0#u64 from fun h => hmb0 (by rw [← hym, h]; rfl))]
          simp only [hmb0, ↓reduceIte, NV.Num.fma.addInf]
          cases na <;> cases nb <;> cases nc <;> simp only [bne_self_eq_false, bne_iff_ne, ne_eq,
            Bool.false_eq_true, Bool.true_eq_false, not_false_eq_true, ↓reduceIte, beq_self_eq_true]
          · exact infinity_spec of hof false
          · exact invalid_spec of hof
          · exact invalid_spec of hof
          · exact infinity_spec of hof true
          · exact invalid_spec of hof
          · exact infinity_spec of hof true
          · exact infinity_spec of hof false
          · exact invalid_spec of hof
      · simp only [valMatches] at hz; rw [hz.1]; dsimp only
        by_cases hmb0 : mb = 0
        · rw [ite_is (show y.digits = 0#u64 by scalar_tac)]; simp only [hmb0, ↓reduceIte]; exact invalid_spec of hof
        · rw [ite_not (show ¬ y.digits = 0#u64 from fun h => hmb0 (by rw [← hym, h]; rfl))]
          simp only [hmb0, ↓reduceIte, NV.Num.fma.addInf]; exact infinity_spec of hof (na != nb)
  · rename_i na ma ea
    obtain ⟨hma_lt, hea_lo, hea_hi⟩ := decode_fin_bounds of hof a na ma ea hda
    simp only [valMatches] at hx; rcases hx with ⟨hxk, hxn, hxm, hxe⟩; rw [hxk]
    cases hdb : (nvFormat of).decode b.val <;> rw [hdb] at hy
    · simp only [valMatches] at hy; rw [hy]
      have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
      have hnb : (nvFormat of).isNaN b.val = true := by simp [NV.Num.Format.isNaN, hdb]
      have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [b.val] := by
        simp [NV.Num.Format.nanOf, List.find?, hna, hnb]
      rw [hnab]; exact nan_of_spec of hof b hnb
    · rename_i nb; simp only [valMatches] at hy; rw [hy.1, hy.2, hxn]
      cases hdc : (nvFormat of).decode c.val <;> rw [hdc] at hz
      · simp only [valMatches] at hz; rw [hz]
        have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
        have hnb : (nvFormat of).isNaN b.val = false := by simp [NV.Num.Format.isNaN, hdb]
        have hnc : (nvFormat of).isNaN c.val = true := by simp [NV.Num.Format.isNaN, hdc]
        have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [c.val] := by
          simp [NV.Num.Format.nanOf, List.find?, hna, hnb, hnc]
        rw [hnab]; exact nan_of_spec of hof c hnc
      · rename_i nc; simp only [valMatches] at hz; rw [hz.1, hz.2]; dsimp only
        by_cases hma0 : ma = 0
        · rw [ite_is (show x.digits = 0#u64 by scalar_tac)]; simp only [hma0, ↓reduceIte]; exact invalid_spec of hof
        · rw [ite_not (show ¬ x.digits = 0#u64 from fun h => hma0 (by rw [← hxm, h]; rfl))]
          simp only [hma0, ↓reduceIte, NV.Num.fma.addInf]
          cases na <;> cases nb <;> cases nc <;> simp only [bne_self_eq_false, bne_iff_ne, ne_eq,
            Bool.false_eq_true, Bool.true_eq_false, not_false_eq_true, ↓reduceIte, beq_self_eq_true]
          · exact infinity_spec of hof false
          · exact invalid_spec of hof
          · exact invalid_spec of hof
          · exact infinity_spec of hof true
          · exact invalid_spec of hof
          · exact infinity_spec of hof true
          · exact infinity_spec of hof false
          · exact invalid_spec of hof
      · simp only [valMatches] at hz; rw [hz.1]; dsimp only
        by_cases hma0 : ma = 0
        · rw [ite_is (show x.digits = 0#u64 by scalar_tac)]; simp only [hma0, ↓reduceIte]; exact invalid_spec of hof
        · rw [ite_not (show ¬ x.digits = 0#u64 from fun h => hma0 (by rw [← hxm, h]; rfl))]
          simp only [hma0, ↓reduceIte, NV.Num.fma.addInf]
          rw [show (nb != na) = (na != nb) by cases na <;> cases nb <;> rfl]
          exact infinity_spec of hof (na != nb)
    · rename_i nb mb eb
      obtain ⟨hmb_lt, heb_lo, heb_hi⟩ := decode_fin_bounds of hof b nb mb eb hdb
      simp only [valMatches] at hy; rcases hy with ⟨hyk, hyn, hym, hye⟩; rw [hyk]
      cases hdc : (nvFormat of).decode c.val <;> rw [hdc] at hz
      · simp only [valMatches] at hz; rw [hz]
        have hna : (nvFormat of).isNaN a.val = false := by simp [NV.Num.Format.isNaN, hda]
        have hnb : (nvFormat of).isNaN b.val = false := by simp [NV.Num.Format.isNaN, hdb]
        have hnc : (nvFormat of).isNaN c.val = true := by simp [NV.Num.Format.isNaN, hdc]
        have hnab : (nvFormat of).nanOf [a.val, b.val, c.val] = (nvFormat of).nanOf [c.val] := by
          simp [NV.Num.Format.nanOf, List.find?, hna, hnb, hnc]
        rw [hnab]; exact nan_of_spec of hof c hnc
      · rename_i nc; simp only [valMatches] at hz; rw [hz.1, hz.2]; exact infinity_spec of hof nc
      · rename_i nc mc ec
        obtain ⟨hmc_lt, hec_lo, hec_hi⟩ := decode_fin_bounds of hof c nc mc ec hdc
        simp only [valMatches] at hz; rcases hz with ⟨hzk, hzn, hzm, hze⟩; rw [hzk]; dsimp only
        have hma53 : x.digits.val < 2 ^ 53 := by
          rw [hxm]; exact lt_of_lt_of_le hma_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
        have hmb53 : y.digits.val < 2 ^ 53 := by
          rw [hym]; exact lt_of_lt_of_le hmb_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
        apply WP.spec_bind (product_spec x y hma53 hmb53
          (by rw [hxe]; omega) (by rw [hxe]; omega) (by rw [hye]; omega) (by rw [hye]; omega))
        intro e ⟨hen, hed, hee, hem⟩
        apply WP.spec_bind (exact_spec z)
        intro e1 he1; subst he1
        have hmc_u : (UScalar.cast .U128 z.digits).val = mc := by
          rw [UScalar.cast_val_eq, hzm]; exact Nat.mod_eq_of_lt (lt_of_lt_of_le hmc_lt
            (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; simp only [UScalarTy.numBits]; omega)))
        have hprod_lt : e.digits.val < 2 ^ 106 := by
          rw [hed]; have : x.digits.val * y.digits.val < 2 ^ 53 * 2 ^ 53 := Nat.mul_lt_mul'' hma53 hmb53; omega
        have hc106 : (UScalar.cast .U128 z.digits).val < 2 ^ 106 := by
          rw [hmc_u]; exact lt_of_lt_of_le hmc_lt (Nat.pow_le_pow_right (by decide) (by have := hof.man_le; omega))
        apply WP.spec_mono (sum_round_spec of hof r e
          { negative := z.negative, digits := UScalar.cast .U128 z.digits, exponent := z.exponent, more := false }
          hprod_lt hc106
          (by rw [hee, hxe, hye]; omega) (by rw [hee, hxe, hye]; omega)
          (by rw [hze]; omega) (by rw [hze]; omega) hem rfl)
        intro out hout; dsimp only at hout
        rwa [hen, hed, hee, hxn, hyn, hzn, hxm, hym, hmc_u, hxe, hye, hze] at hout

end Rime.Ptx.Floats
