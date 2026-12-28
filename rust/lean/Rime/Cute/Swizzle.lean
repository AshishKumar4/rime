import RimeCute.Funs

/-!
# General CuTe `Swizzle<B, M, S>` algebra (`rime_cute::swizzle`)

Unbounded Lean 4 proofs over `rime_cute::swizzle` covering **every** valid `Swizzle<bits, base, shift>`
accepted by `Swizzle::new` (all Hopper/Blackwell modes `B32`, `B64`, `B128`, `B128_ATOM32B`,
`B128_ATOM64B`, and arbitrary custom parameters with `base < 64`, `bits ≤ shift`, `base + shift + bits ≤ 64`):
- `swizzle_new_spec`: exact soundness and completeness of parameter validation.
- `swizzle_atom_bytes_spec` / `swizzle_span_bytes_spec`: exact `2^base` atom width and `2^(base+bits)` span.
- `swizzle_apply_u64_spec`: exact bit formula, **unbounded involution** (`apply_u64 (apply_u64 x) = x`,
  hence bijection on `U64`), atom-offset preservation (`% 2^base`), and aligned-block containment
  (`/ 2^k` preserved for every `k ≥ base + bits`, proving swizzling never crosses a `span_bytes` boundary).
- `swizzle_apply_u32_spec`: exact 32-bit projection and exact `U32` involution whenever `base + bits ≤ 32`.
- `swizzle_mode_desc_code_roundtrip`: `from_desc_code (desc_code m) = m` for all 4 hardware modes.
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-- Validity invariant enforced by `Swizzle::new`: disjoint source `[base+shift, base+shift+bits)`
and destination `[base, base+bits)` bitfields inside a 64-bit byte address. -/
def SwizzleOk (s : swizzle.Swizzle) : Prop :=
  s.base.val < 64 ∧ s.bits.val ≤ s.shift.val ∧ s.base.val + s.shift.val + s.bits.val ≤ 64

/-- Pure mathematical CuTe `Swizzle<bits, base, shift>` action on a byte address. -/
def swizzleNat (bits base shift x : ℕ) : ℕ :=
  if bits = 0 then x
  else x ^^^ (((x >>> (base + shift)) &&& (2 ^ bits - 1)) <<< base)

/-- Bit-level characterization of `swizzleNat`: flips bit `j ∈ [base, base + bits)` by XORing
with bit `j + shift`, leaving all other bits unchanged. -/
theorem swizzleNat_testBit (bits base shift x j : ℕ) (hpos : 0 < bits) :
    (swizzleNat bits base shift x).testBit j =
      if base ≤ j ∧ j < base + bits then Bool.xor (x.testBit j) (x.testBit (j + shift))
      else x.testBit j := by
  unfold swizzleNat
  simp only [show bits ≠ 0 by omega, ↓reduceIte]
  rw [Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_and,
    Nat.testBit_two_pow_sub_one, Nat.shiftRight_eq_div_pow, Nat.testBit_div_two_pow]
  by_cases hlo : base ≤ j
  · by_cases hhi : j < base + bits
    · have h1 : j - base < bits := by omega
      have h2 : j - base + (base + shift) = j + shift := by omega
      simp [hlo, hhi, h1, h2]
    · have h1 : ¬(j - base < bits) := by omega
      simp [hlo, hhi, h1]
  · simp [hlo]

/-- Unbounded involution: whenever `bits ≤ shift`, source and destination bitfields are disjoint,
so applying `swizzleNat` twice recovers `x` identically. -/
theorem swizzleNat_involutive (bits base shift x : ℕ) (hdisj : bits ≤ shift) :
    swizzleNat bits base shift (swizzleNat bits base shift x) = x := by
  by_cases hz : bits = 0
  · simp [swizzleNat, hz]
  · have hpos : 0 < bits := by omega
    apply Nat.eq_of_testBit_eq
    intro j
    rw [swizzleNat_testBit bits base shift _ j hpos]
    by_cases h : base ≤ j ∧ j < base + bits
    · simp only [h, and_self, ↓reduceIte]
      rw [swizzleNat_testBit bits base shift x j hpos,
        swizzleNat_testBit bits base shift x (j + shift) hpos]
      have hout : ¬(base ≤ j + shift ∧ j + shift < base + bits) := by omega
      simp only [h, and_self, ↓reduceIte, hout]
      cases x.testBit j <;> cases x.testBit (j + shift) <;> rfl
    · simp only [h, ↓reduceIte]
      rw [swizzleNat_testBit bits base shift x j hpos]
      simp [h]

/-- Atom preservation: byte offsets within a `2^base`-byte atom are untouched by swizzling. -/
theorem swizzleNat_mod_atom (bits base shift x : ℕ) :
    swizzleNat bits base shift x % 2 ^ base = x % 2 ^ base := by
  by_cases hz : bits = 0
  · simp [swizzleNat, hz]
  · have hpos : 0 < bits := by omega
    apply Nat.eq_of_testBit_eq
    intro j
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hj : j < base
    · have hout : ¬(base ≤ j ∧ j < base + bits) := by omega
      simp only [hj, decide_true, Bool.true_and]
      rw [swizzleNat_testBit bits base shift x j hpos]
      simp [hout]
    · simp [hj]

/-- Block containment: for every power-of-two block size `2^k` covering the swizzle span
(`base + bits ≤ k`), swizzling preserves the block index `x / 2^k` and never crosses a boundary. -/
theorem swizzleNat_div_block (bits base shift x k : ℕ) (hk : base + bits ≤ k) :
    swizzleNat bits base shift x / 2 ^ k = x / 2 ^ k := by
  by_cases hz : bits = 0
  · simp [swizzleNat, hz]
  · have hpos : 0 < bits := by omega
    apply Nat.eq_of_testBit_eq
    intro j
    rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow,
      swizzleNat_testBit bits base shift x (j + k) hpos]
    have hout : ¬(base ≤ j + k ∧ j + k < base + bits) := by omega
    simp [hout]

/-- Power-of-two range preservation: if `x < 2^k` and `base + bits ≤ k`, then `swizzleNat ... x < 2^k`. -/
theorem swizzleNat_lt_pow (bits base shift x k : ℕ) (hk : base + bits ≤ k) (hx : x < 2 ^ k) :
    swizzleNat bits base shift x < 2 ^ k := by
  have hdiv : swizzleNat bits base shift x / 2 ^ k = 0 := by
    rw [swizzleNat_div_block bits base shift x k hk, Nat.div_eq_of_lt hx]
  have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
  have h := Nat.div_add_mod (swizzleNat bits base shift x) (2 ^ k)
  rw [hdiv, Nat.mul_zero, Nat.zero_add] at h
  have hm := Nat.mod_lt (swizzleNat bits base shift x) hpos
  omega

/-- `Swizzle::new` accepts `(bits, base, shift)` iff `SwizzleOk { bits, base, shift }`. -/
theorem swizzle_new_spec (bits base shift : U8) :
    swizzle.Swizzle.new bits base shift ⦃ r =>
      match r with
      | none => ¬(base.val < 64 ∧ bits.val ≤ shift.val ∧ base.val + shift.val + bits.val ≤ 64)
      | some s =>
          SwizzleOk s ∧ s = { bits := bits, base := base, shift := shift } ⦄ := by
  unfold swizzle.Swizzle.new
  simp only [lift, bind_ok]
  have hcast_u8 : ∀ (u : U8), (UScalar.cast .U16 u).val = u.val := fun u => by
    have : u.val < 2 ^ 8 := by scalar_tac
    rw [UScalar.cast_val_eq, UScalarTy.U16_numBits_eq, Nat.mod_eq_of_lt (by omega)]
  have hb_u16 : (UScalar.cast .U16 base).val = base.val := hcast_u8 base
  have hs_u16 : (UScalar.cast .U16 shift).val = shift.val := hcast_u8 shift
  have hbi_u16 : (UScalar.cast .U16 bits).val = bits.val := hcast_u8 bits
  have hmax8 : ∀ (u : U8), u.val ≤ 255 := fun u => by
    have : u.val < 2 ^ 8 := by scalar_tac
    omega
  have hb_le := hmax8 base
  have hs_le := hmax8 shift
  have hbi_le := hmax8 bits
  have hi2_fit : (UScalar.cast .U16 base).val + (UScalar.cast .U16 shift).val ≤ U16.max := by
    rw [hb_u16, hs_u16, U16.max_eq]; omega
  step as ⟨i2, hi2⟩
  have hsum_fit : i2.val + (UScalar.cast .U16 bits).val ≤ U16.max := by
    rw [hi2, hb_u16, hs_u16, hbi_u16, U16.max_eq]; omega
  step as ⟨sum, hsum⟩
  have hsum_eq : sum.val = base.val + shift.val + bits.val := by
    rw [hsum, hi2, hb_u16, hs_u16, hbi_u16]
  by_cases hbase : base < 64#u8
  · have hbase_lt : base.val < 64 := by
      have := (UScalar.lt_equiv base 64#u8).mp hbase; exact this
    simp only [hbase, ↓reduceIte]
    by_cases hsh : shift ≥ bits
    · have hsh_ge : bits.val ≤ shift.val := (UScalar.le_equiv bits shift).mp hsh
      simp only [hsh, ↓reduceIte]
      by_cases hle : sum ≤ 64#u16
      · have hsum_le : base.val + shift.val + bits.val ≤ 64 := by
          have := (UScalar.le_equiv sum 64#u16).mp hle
          rw [hsum_eq] at this; exact this
        simp only [hle, ↓reduceIte, WP.spec_ok]
        exact ⟨⟨hbase_lt, hsh_ge, hsum_le⟩, trivial⟩
      · have hsum_gt : 64 < base.val + shift.val + bits.val := by
          have := mt (UScalar.le_equiv sum 64#u16).mpr hle
          rw [hsum_eq] at this; change ¬(base.val + shift.val + bits.val ≤ 64) at this; omega
        simp only [hle, ↓reduceIte, WP.spec_ok]
        omega
    · have hsh_lt : shift.val < bits.val := by
        have := mt (UScalar.le_equiv bits shift).mpr hsh
        change ¬(bits.val ≤ shift.val) at this; omega
      simp only [hsh, ↓reduceIte, WP.spec_ok]
      omega
  · have hbase_ge : 64 ≤ base.val := by
      have := mt (UScalar.lt_equiv base 64#u8).mpr hbase
      change ¬(base.val < 64) at this; omega
    simp only [hbase, ↓reduceIte, WP.spec_ok]
    omega

/-- `Swizzle::atom_bytes` returns `2^base` without shift overflow for every valid `SwizzleOk`. -/
theorem swizzle_atom_bytes_spec (s : swizzle.Swizzle) (hok : SwizzleOk s) :
    swizzle.Swizzle.atom_bytes s ⦃ a => a.val = 2 ^ s.base.val ⦄ := by
  unfold swizzle.Swizzle.atom_bytes
  have hlt : s.base.val < 64 := hok.1
  step as ⟨a, ha⟩
  rw [ha, U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq,
    Nat.shiftLeft_eq, Nat.one_mul,
    Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) hlt)]

/-- `Swizzle::span_bytes` returns `0` when `bits = 0` and `2^(base + bits)` otherwise for every valid `SwizzleOk`. -/
theorem swizzle_span_bytes_spec (s : swizzle.Swizzle) (hok : SwizzleOk s) :
    swizzle.Swizzle.span_bytes s ⦃ sp =>
      sp.val = if s.bits.val = 0 then 0 else 2 ^ (s.base.val + s.bits.val) ⦄ := by
  unfold swizzle.Swizzle.span_bytes
  obtain ⟨hbase, hdisj, hsum⟩ := hok
  by_cases hz : s.bits = 0#u8
  · simp only [hz, ↓reduceIte, WP.spec_ok]; rfl
  · have hpos : 0 < s.bits.val := by
      by_contra h0; apply hz; apply UScalar.eq_of_val_eq; change s.bits.val = 0; omega
    simp only [hz, ↓reduceIte]
    have hadd_fit : s.base.val + s.bits.val ≤ U8.max := by rw [U8.max_eq]; omega
    step as ⟨e, he⟩
    have he_lt : e.val < 64 := by omega
    step as ⟨sp, hsp⟩
    rw [ite_eq_right (by omega), hsp, he, U64.size_def, U64.numBits_def,
      UScalarTy.U64_numBits_eq, Nat.shiftLeft_eq, Nat.one_mul,
      Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) (by omega))]

/-- `Swizzle::apply_u64` computes `swizzleNat` exactly for every valid `SwizzleOk`, is its own
inverse (hence a bijection on `U64`), preserves intra-atom byte offsets (`% 2^base`), and never
crosses any aligned `2^k`-byte block boundary with `k ≥ base + bits`. -/
theorem swizzle_apply_u64_spec (s : swizzle.Swizzle) (hok : SwizzleOk s) (x : U64) :
    swizzle.Swizzle.apply_u64 s x ⦃ y =>
      y.val = swizzleNat s.bits.val s.base.val s.shift.val x.val ∧
      swizzleNat s.bits.val s.base.val s.shift.val y.val = x.val ∧
      y.val % 2 ^ s.base.val = x.val % 2 ^ s.base.val ∧
      ∀ k, s.base.val + s.bits.val ≤ k → y.val / 2 ^ k = x.val / 2 ^ k ⦄ := by
  obtain ⟨hbase, hdisj, hsum⟩ := hok
  have hmain : swizzle.Swizzle.apply_u64 s x ⦃ y =>
      y.val = swizzleNat s.bits.val s.base.val s.shift.val x.val ⦄ := by
    unfold swizzle.Swizzle.apply_u64
    by_cases hz : s.bits = 0#u8
    · simp only [hz, ↓reduceIte, WP.spec_ok, swizzleNat]; rfl
    · have hpos : 0 < s.bits.val := by
        by_contra h0; apply hz; apply UScalar.eq_of_val_eq; change s.bits.val = 0; omega
      simp only [hz, ↓reduceIte]
      have hbits_lt : s.bits.val < 64 := by omega
      step as ⟨p, hp⟩
      have hpv : p.val = 2 ^ s.bits.val := by
        rw [hp, U64.size_def, U64.numBits_def,
          UScalarTy.U64_numBits_eq, Nat.shiftLeft_eq, Nat.one_mul,
          Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) hbits_lt)]
      have h1_le : 1 ≤ p.val := by rw [hpv]; exact Nat.one_le_two_pow
      step as ⟨mask, hmask⟩
      have hsh_fit : s.base.val + s.shift.val ≤ U8.max := by rw [U8.max_eq]; omega
      step as ⟨sh, hsh⟩
      have hsh_lt : sh.val < 64 := by omega
      step as ⟨line, hline⟩
      simp only [lift, bind_ok]
      step as ⟨delta, hdelta⟩
      have hhi : (line &&& mask).val = (x.val >>> (s.base.val + s.shift.val)) &&& (2 ^ s.bits.val - 1) := by
        rw [UScalar.val_and, hline, hsh, hmask, hpv]
      have hhi_lt : (line &&& mask).val < 2 ^ s.bits.val := by
        rw [hhi]
        have hle : (x.val >>> (s.base.val + s.shift.val)) &&& (2 ^ s.bits.val - 1) ≤ 2 ^ s.bits.val - 1 :=
          Nat.and_le_right
        have hpow_pos : 0 < 2 ^ s.bits.val := Nat.two_pow_pos _
        omega
      have hdelta_lt : (line &&& mask).val <<< s.base.val < 2 ^ 64 := by
        rw [Nat.shiftLeft_eq]
        have h1 : (line &&& mask).val * 2 ^ s.base.val < 2 ^ s.bits.val * 2 ^ s.base.val :=
          Nat.mul_lt_mul_of_pos_right hhi_lt (Nat.two_pow_pos _)
        have h2 : 2 ^ s.bits.val * 2 ^ s.base.val = 2 ^ (s.bits.val + s.base.val) := by
          rw [← Nat.pow_add]
        have h3 : 2 ^ (s.bits.val + s.base.val) ≤ 2 ^ 64 :=
          Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
        omega
      show (x ^^^ delta).val = swizzleNat s.bits.val s.base.val s.shift.val x.val
      rw [UScalar.val_xor, hdelta, U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq,
        Nat.mod_eq_of_lt hdelta_lt, hhi]
      unfold swizzleNat
      simp [show s.bits.val ≠ 0 by omega]
  apply WP.spec_mono hmain
  intro y hy
  refine ⟨hy, ?_, ?_, ?_⟩
  · rw [hy]; exact swizzleNat_involutive _ _ _ _ hdisj
  · rw [hy]; exact swizzleNat_mod_atom _ _ _ _
  · intro k hk; rw [hy]; exact swizzleNat_div_block _ _ _ _ _ hk

/-- `Swizzle::apply` on 32-bit offsets computes `swizzleNat % 2^32` for every valid `SwizzleOk`,
and whenever `base + bits ≤ 32` is an exact 32-bit involution with no truncation. -/
theorem swizzle_apply_u32_spec (s : swizzle.Swizzle) (hok : SwizzleOk s) (x : U32) :
    swizzle.Swizzle.apply s x ⦃ y =>
      y.val = swizzleNat s.bits.val s.base.val s.shift.val x.val % 2 ^ 32 ∧
      (s.base.val + s.bits.val ≤ 32 →
        y.val = swizzleNat s.bits.val s.base.val s.shift.val x.val ∧
        swizzleNat s.bits.val s.base.val s.shift.val y.val = x.val) ⦄ := by
  unfold swizzle.Swizzle.apply
  simp only [lift, bind_ok]
  have hx_lt32 : x.val < 2 ^ 32 := by scalar_tac
  have hx_u64 : (UScalar.cast .U64 x).val = x.val := by
    rw [UScalar.cast_val_eq, UScalarTy.U64_numBits_eq, Nat.mod_eq_of_lt (by omega)]
  apply WP.spec_bind (swizzle_apply_u64_spec s hok (UScalar.cast .U64 x))
  rintro y64 ⟨hy64, _, _, _⟩
  rw [WP.spec_ok]
  rw [hx_u64] at hy64
  have hy_val : (UScalar.cast .U32 y64).val = swizzleNat s.bits.val s.base.val s.shift.val x.val % 2 ^ 32 := by
    rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq, hy64]
  refine ⟨hy_val, fun hle32 => ?_⟩
  have hlt32 := swizzleNat_lt_pow s.bits.val s.base.val s.shift.val x.val 32 hle32 hx_lt32
  have heq : (UScalar.cast .U32 y64).val = swizzleNat s.bits.val s.base.val s.shift.val x.val := by
    rw [hy_val, Nat.mod_eq_of_lt hlt32]
  exact ⟨heq, by rw [heq]; exact swizzleNat_involutive _ _ _ _ hok.2.1⟩

/-- `SwizzleMode::from_desc_code` is the exact left inverse of `SwizzleMode::desc_code`. -/
theorem swizzle_mode_desc_code_roundtrip (m : swizzle.SwizzleMode) :
    (do let c ← swizzle.SwizzleMode.desc_code m
        swizzle.SwizzleMode.from_desc_code c) ⦃ m' => m' = m ⦄ := by
  have h0 : (0#u64 &&& 3#u64) = 0#u64 := UScalar.eq_of_val_eq (by rw [UScalar.val_and]; rfl)
  have h1 : (1#u64 &&& 3#u64) = 1#u64 := UScalar.eq_of_val_eq (by rw [UScalar.val_and]; rfl)
  have h2 : (2#u64 &&& 3#u64) = 2#u64 := UScalar.eq_of_val_eq (by rw [UScalar.val_and]; rfl)
  have h3 : (3#u64 &&& 3#u64) = 3#u64 := UScalar.eq_of_val_eq (by rw [UScalar.val_and]; rfl)
  cases m
  · simp only [swizzle.SwizzleMode.desc_code, swizzle.SwizzleMode.from_desc_code, lift, bind_ok, h0]
    change ok swizzle.SwizzleMode.None ⦃ m' => m' = swizzle.SwizzleMode.None ⦄
    rw [WP.spec_ok]
  · simp only [swizzle.SwizzleMode.desc_code, swizzle.SwizzleMode.from_desc_code, lift, bind_ok, h3]
    change ok swizzle.SwizzleMode.B32 ⦃ m' => m' = swizzle.SwizzleMode.B32 ⦄
    rw [WP.spec_ok]
  · simp only [swizzle.SwizzleMode.desc_code, swizzle.SwizzleMode.from_desc_code, lift, bind_ok, h2]
    change ok swizzle.SwizzleMode.B64 ⦃ m' => m' = swizzle.SwizzleMode.B64 ⦄
    rw [WP.spec_ok]
  · simp only [swizzle.SwizzleMode.desc_code, swizzle.SwizzleMode.from_desc_code, lift, bind_ok, h1]
    change ok swizzle.SwizzleMode.B128 ⦃ m' => m' = swizzle.SwizzleMode.B128 ⦄
    rw [WP.spec_ok]

/-- Byte span of a hardware `SwizzleMode` (`0` for `None`, `32`/`64`/`128` for `B32`/`B64`/`B128`). -/
def swizzleModeBytesNat : swizzle.SwizzleMode → ℕ
  | .None => 0
  | .B32 => 32
  | .B64 => 64
  | .B128 => 128

/-- Canonical `Swizzle` descriptor associated with each hardware `SwizzleMode`. -/
def swizzleModeSwizzle : swizzle.SwizzleMode → swizzle.Swizzle
  | .None => swizzle.Swizzle.NONE
  | .B32 => swizzle.Swizzle.B32
  | .B64 => swizzle.Swizzle.B64
  | .B128 => swizzle.Swizzle.B128

theorem swizzleModeSwizzle_ok (m : swizzle.SwizzleMode) : SwizzleOk (swizzleModeSwizzle m) := by
  cases m with
  | None => simp only [swizzleModeSwizzle, swizzle.Swizzle.NONE, SwizzleOk]; refine ⟨by decide, by decide, by decide⟩
  | B32 => simp only [swizzleModeSwizzle, swizzle.Swizzle.B32, SwizzleOk]; refine ⟨by decide, by decide, by decide⟩
  | B64 => simp only [swizzleModeSwizzle, swizzle.Swizzle.B64, SwizzleOk]; refine ⟨by decide, by decide, by decide⟩
  | B128 => simp only [swizzleModeSwizzle, swizzle.Swizzle.B128, SwizzleOk]; refine ⟨by decide, by decide, by decide⟩

@[step]
theorem swizzle_mode_bytes_spec (m : swizzle.SwizzleMode) :
    swizzle.SwizzleMode.bytes m ⦃ b => b.val = swizzleModeBytesNat m ⦄ := by
  cases m <;> simp [swizzle.SwizzleMode.bytes, swizzleModeBytesNat, WP.spec_ok]

@[step]
theorem swizzle_mode_swizzle_spec (m : swizzle.SwizzleMode) :
    swizzle.SwizzleMode.swizzle m ⦃ s => s = swizzleModeSwizzle m ∧ SwizzleOk s ⦄ := by
  have hok := swizzleModeSwizzle_ok m
  cases m <;> (unfold swizzle.SwizzleMode.swizzle; rw [WP.spec_ok]; exact ⟨rfl, hok⟩)

/-- `SwizzleMode::apply` computes the exact 32-bit hardware swizzle involution for every `SwizzleMode`. -/
theorem swizzle_mode_apply_spec (m : swizzle.SwizzleMode) (x : U32) :
    swizzle.SwizzleMode.apply m x ⦃ y =>
      let s := swizzleModeSwizzle m
      y.val = swizzleNat s.bits.val s.base.val s.shift.val x.val ∧
      swizzleNat s.bits.val s.base.val s.shift.val y.val = x.val ⦄ := by
  unfold swizzle.SwizzleMode.apply
  apply WP.spec_bind (swizzle_mode_swizzle_spec m)
  rintro s ⟨rfl, hok⟩
  apply WP.spec_mono (swizzle_apply_u32_spec (swizzleModeSwizzle m) hok x)
  intro y ⟨_, h32⟩
  exact h32 (by
    cases m with
    | None => simp only [swizzleModeSwizzle, swizzle.Swizzle.NONE]; decide
    | B32 => simp only [swizzleModeSwizzle, swizzle.Swizzle.B32]; decide
    | B64 => simp only [swizzleModeSwizzle, swizzle.Swizzle.B64]; decide
    | B128 => simp only [swizzleModeSwizzle, swizzle.Swizzle.B128]; decide)

/-- `box_address` computes the exact swizzled TMA box byte address `swizzle(base_addr + row * max(row_bytes, span) + byte)`
whenever the unswizzled byte offset fits `u32`, and applying the same swizzle recovers that linear offset. -/
theorem box_address_spec (m : swizzle.SwizzleMode) (base_addr row row_bytes byte : U32)
    (hfit : base_addr.val + row.val * max row_bytes.val (swizzleModeBytesNat m) + byte.val ≤ U32.max) :
    swizzle.box_address m base_addr row row_bytes byte ⦃ addr =>
      let s := swizzleModeSwizzle m
      let lin := base_addr.val + row.val * max row_bytes.val (swizzleModeBytesNat m) + byte.val
      addr.val = swizzleNat s.bits.val s.base.val s.shift.val lin ∧
      swizzleNat s.bits.val s.base.val s.shift.val addr.val = lin ⦄ := by
  unfold swizzle.box_address
  apply WP.spec_bind (swizzle_mode_bytes_spec m)
  intro span hspan
  have hapart : (if row_bytes > span then ok row_bytes else ok span) ⦃ apart =>
      apart.val = max row_bytes.val (swizzleModeBytesNat m) ⦄ := by
    by_cases hgt : row_bytes > span
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
      have hlt : span.val < row_bytes.val := (UScalar.lt_equiv span row_bytes).mp hgt
      rw [hspan] at hlt; omega
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
      have hle : row_bytes.val ≤ span.val := by
        have := mt (UScalar.lt_equiv span row_bytes).mpr hgt; omega
      rw [hspan] at hle ⊢; omega
  apply WP.spec_bind hapart
  intro apart hap
  have hmul : row.val * apart.val ≤ U32.max := by rw [hap]; omega
  apply WP.spec_bind (U32.mul_spec hmul); intro i hi
  have hadd1 : base_addr.val + i.val ≤ U32.max := by rw [hi, hap]; omega
  apply WP.spec_bind (U32.add_spec hadd1); intro i1 hi1
  have hadd2 : i1.val + byte.val ≤ U32.max := by rw [hi1, hi, hap]; omega
  apply WP.spec_bind (U32.add_spec hadd2); intro i2 hi2
  apply WP.spec_mono (swizzle_mode_apply_spec m i2)
  intro addr haddr
  have hlin : i2.val = base_addr.val + row.val * max row_bytes.val (swizzleModeBytesNat m) + byte.val := by
    rw [hi2, hi1, hi, hap]
  dsimp only at haddr ⊢
  rw [← hlin]
  exact haddr

/-- `SwizzleMode::span` is an exact alias for `SwizzleMode::bytes`. -/
theorem swizzle_mode_span_spec (m : swizzle.SwizzleMode) :
    swizzle.SwizzleMode.span m ⦃ b => b.val = swizzleModeBytesNat m ⦄ := by
  unfold swizzle.SwizzleMode.span
  exact swizzle_mode_bytes_spec m

/-- `SwizzleMode::tma_xor_mask` returns the exact TMA XOR bitmask (`0, 0x10, 0x30, 0x70`) such
that `x ^^^ ((x >>> 3) &&& mask)` equals `swizzleNat` of `m.swizzle()` for every byte offset `x`. -/
theorem swizzle_mode_tma_xor_mask_spec (m : swizzle.SwizzleMode) :
    swizzle.SwizzleMode.tma_xor_mask m ⦃ mask =>
      let s := swizzleModeSwizzle m
      mask.val = (2 ^ s.bits.val - 1) * 16 ∧
      ∀ x : ℕ, x ^^^ ((x >>> 3) &&& mask.val) = swizzleNat s.bits.val s.base.val s.shift.val x ⦄ := by
  have hbit : ∀ (b x : ℕ),
      x ^^^ ((x >>> 3) &&& ((2 ^ b - 1) * 16)) = swizzleNat b 4 3 x := by
    intro b x
    by_cases hb : b = 0
    · simp [hb, swizzleNat]
    · have hpos : 0 < b := by omega
      apply Nat.eq_of_testBit_eq
      intro j
      rw [swizzleNat_testBit b 4 3 x j hpos, Nat.testBit_xor, Nat.testBit_and,
        Nat.shiftRight_eq_div_pow, Nat.testBit_div_two_pow,
        show (2 ^ b - 1) * 16 = (2 ^ b - 1) <<< 4 by rw [Nat.shiftLeft_eq],
        Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]
      by_cases h4 : 4 ≤ j
      · by_cases hhi : j < 4 + b
        · have hsub : j - 4 < b := by omega
          simp [h4, hhi, hsub]
        · have hsub : ¬(j - 4 < b) := by omega
          simp [h4, hhi, hsub]
      · simp [h4]
  cases m with
  | None =>
    unfold swizzle.SwizzleMode.tma_xor_mask; rw [WP.spec_ok]
    exact ⟨by simp only [swizzleModeSwizzle, swizzle.Swizzle.NONE]; decide,
      fun x => by simpa [swizzleModeSwizzle, swizzle.Swizzle.NONE] using hbit 0 x⟩
  | B32 =>
    unfold swizzle.SwizzleMode.tma_xor_mask; rw [WP.spec_ok]
    exact ⟨by simp only [swizzleModeSwizzle, swizzle.Swizzle.B32]; decide,
      fun x => by simpa [swizzleModeSwizzle, swizzle.Swizzle.B32] using hbit 1 x⟩
  | B64 =>
    unfold swizzle.SwizzleMode.tma_xor_mask; rw [WP.spec_ok]
    exact ⟨by simp only [swizzleModeSwizzle, swizzle.Swizzle.B64]; decide,
      fun x => by simpa [swizzleModeSwizzle, swizzle.Swizzle.B64] using hbit 2 x⟩
  | B128 =>
    unfold swizzle.SwizzleMode.tma_xor_mask; rw [WP.spec_ok]
    exact ⟨by simp only [swizzleModeSwizzle, swizzle.Swizzle.B128]; decide,
      fun x => by simpa [swizzleModeSwizzle, swizzle.Swizzle.B128] using hbit 3 x⟩

/-- Canonical `SwizzleMode → TmaSwizzle` embedding. -/
def swizzleModeToTma : swizzle.SwizzleMode → swizzle.TmaSwizzle
  | .None => .None
  | .B32 => .B32
  | .B64 => .B64
  | .B128 => .B128

/-- `SwizzleMode::to_tma` maps each of the 4 standard swizzle modes to its CUDA `TmaSwizzle`. -/
theorem swizzle_mode_to_tma_spec (m : swizzle.SwizzleMode) :
    swizzle.SwizzleMode.to_tma m ⦃ t => t = swizzleModeToTma m ⦄ := by
  cases m <;> simp [swizzle.SwizzleMode.to_tma, swizzleModeToTma, WP.spec_ok]

/-- `TmaSwizzle::max_inner_box_bytes` returns `none` for `None` and the exact byte ceiling
(`32`, `64`, or `128`) for every swizzled TMA mode. -/
theorem tma_swizzle_max_inner_box_bytes_spec (t : swizzle.TmaSwizzle) :
    swizzle.TmaSwizzle.max_inner_box_bytes t ⦃ r =>
      match t with
      | .None => r = none
      | .B32 => r = some 32#u64
      | .B64 => r = some 64#u64
      | .B128 | .B128Atom32B | .B128Atom32BFlip8B | .B128Atom64B => r = some 128#u64 ⦄ := by
  cases t <;> simp [swizzle.TmaSwizzle.max_inner_box_bytes, WP.spec_ok]

/-- `TmaSwizzle::requires_blackwell` is `true` iff the mode uses a Blackwell-only custom atom width. -/
theorem tma_swizzle_requires_blackwell_spec (t : swizzle.TmaSwizzle) :
    swizzle.TmaSwizzle.requires_blackwell t ⦃ b =>
      b = true ↔ (t = .B128Atom32B ∨ t = .B128Atom32BFlip8B ∨ t = .B128Atom64B) ⦄ := by
  cases t <;> simp [swizzle.TmaSwizzle.requires_blackwell, WP.spec_ok]

/-- `TmaSwizzle::from_code` is an exact bijection between `0..=6` and the 7 CUDA `CUtensorMapSwizzle`
discriminants, rejecting every code `> 6`. -/
theorem tma_swizzle_from_code_spec (code : U32) :
    swizzle.TmaSwizzle.from_code code ⦃ r =>
      match r with
      | none => 6 < code.val
      | some .None => code.val = 0
      | some .B32 => code.val = 1
      | some .B64 => code.val = 2
      | some .B128 => code.val = 3
      | some .B128Atom32B => code.val = 4
      | some .B128Atom32BFlip8B => code.val = 5
      | some .B128Atom64B => code.val = 6 ⦄ := by
  unfold swizzle.TmaSwizzle.from_code
  split <;> simp only [WP.spec_ok]
  all_goals first | decide | (
    next h0 h1 h2 h3 h4 h5 h6 =>
    by_contra h
    have hcases : code.val = 0 ∨ code.val = 1 ∨ code.val = 2 ∨ code.val = 3 ∨
        code.val = 4 ∨ code.val = 5 ∨ code.val = 6 := by omega
    rcases hcases with hv | hv | hv | hv | hv | hv | hv
    · exact h0 (UScalar.eq_of_val_eq hv)
    · exact h1 (UScalar.eq_of_val_eq hv)
    · exact h2 (UScalar.eq_of_val_eq hv)
    · exact h3 (UScalar.eq_of_val_eq hv)
    · exact h4 (UScalar.eq_of_val_eq hv)
    · exact h5 (UScalar.eq_of_val_eq hv)
    · exact h6 (UScalar.eq_of_val_eq hv))

/-- `TmaSwizzle::as_swizzle_mode` is the exact left inverse of `SwizzleMode::to_tma` on the 4
standard modes and returns `none` iff the mode requires Blackwell. -/
theorem tma_swizzle_as_swizzle_mode_spec (t : swizzle.TmaSwizzle) :
    swizzle.TmaSwizzle.as_swizzle_mode t ⦃ r =>
      match r with
      | none => t = .B128Atom32B ∨ t = .B128Atom32BFlip8B ∨ t = .B128Atom64B
      | some m => swizzleModeToTma m = t ⦄ := by
  cases t <;> simp [swizzle.TmaSwizzle.as_swizzle_mode, swizzleModeToTma, WP.spec_ok]

/-- `TmaSwizzle::swizzle` returns a valid `SwizzleOk` algebraic functor for every non-flip mode
and `none` iff the mode is `B128Atom32BFlip8B`. -/
theorem tma_swizzle_swizzle_spec (t : swizzle.TmaSwizzle) :
    swizzle.TmaSwizzle.swizzle t ⦃ r =>
      match t with
      | .None => r = some swizzle.Swizzle.NONE ∧ SwizzleOk swizzle.Swizzle.NONE
      | .B32 => r = some swizzle.Swizzle.B32 ∧ SwizzleOk swizzle.Swizzle.B32
      | .B64 => r = some swizzle.Swizzle.B64 ∧ SwizzleOk swizzle.Swizzle.B64
      | .B128 => r = some swizzle.Swizzle.B128 ∧ SwizzleOk swizzle.Swizzle.B128
      | .B128Atom32B => r = some swizzle.Swizzle.B128_ATOM32B ∧ SwizzleOk swizzle.Swizzle.B128_ATOM32B
      | .B128Atom64B => r = some swizzle.Swizzle.B128_ATOM64B ∧ SwizzleOk swizzle.Swizzle.B128_ATOM64B
      | .B128Atom32BFlip8B => r = none ⦄ := by
  cases t with
  | None => unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]; exact ⟨rfl, swizzleModeSwizzle_ok .None⟩
  | B32 => unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]; exact ⟨rfl, swizzleModeSwizzle_ok .B32⟩
  | B64 => unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]; exact ⟨rfl, swizzleModeSwizzle_ok .B64⟩
  | B128 => unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]; exact ⟨rfl, swizzleModeSwizzle_ok .B128⟩
  | B128Atom32B =>
    unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]
    exact ⟨rfl, by unfold SwizzleOk swizzle.Swizzle.B128_ATOM32B; refine ⟨by decide, by decide, by decide⟩⟩
  | B128Atom32BFlip8B => unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]
  | B128Atom64B =>
    unfold swizzle.TmaSwizzle.swizzle; rw [WP.spec_ok]
    exact ⟨rfl, by unfold SwizzleOk swizzle.Swizzle.B128_ATOM64B; refine ⟨by decide, by decide, by decide⟩⟩

end Rime.Cute
