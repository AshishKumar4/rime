import RimeCute.Funs
import RimePtx.Funs
import Rime.Canon.Slices

/-!
# PTX IR bitfield encoders, alignment, `setmaxnreg` budgets, and symbol validation (`rime_ptx::codegen::ir`)

Unbounded Lean 4 proofs over the Aeneas-extracted certifying functions of `rime_ptx::codegen::ir`:
- `encode_smem_matrix_desc` & `encode_tcgen05_smem_desc`: the 64-bit value each packs (Hopper's, and Blackwell's
  with bit 46 set); `Rime.Ptx.Descriptors` reads them with nvgpu-lean's decoders.
- `encode_tcgen05_idesc_major`: disjoint 32-bit Blackwell instruction descriptor bitfields across
  unscaled (`f16`/`bf16`/`tf32`/`f8f6f4`) and block-scaled (`NvFp4` `ue4m3` vs `MxFp4` `ue8m0`).
- `checked_align_up`: panic-free exact least aligned power-of-two multiple.
- `hopper_setmaxnreg_budgets`: panic-free, 8-aligned in hardware bounds `[24, 40]` × `[24, 256]`,
  fitting inside Hopper's 65,536-register CTA pool for all `total_wgs, prod_wgs : u32`.
- `is_valid_ptx_symbol`: panic-free exact decision procedure for NVIDIA PTX ISA §4.4 identifiers.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

private theorem u64size : U64.size = 2 ^ 64 := by
  rw [U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]

private theorem u32size : U32.size = 2 ^ 32 := by
  rw [U32.size_def, U32.numBits_def, UScalarTy.U32_numBits_eq]

/-- Disjoint bit-packing: if `a < 2 ^ k`, then `a ||| (b <<< k) = a + b * 2 ^ k`. -/
theorem nat_or_shift_eq_add {a b k : ℕ} (ha : a < 2 ^ k) :
    (a ||| (b <<< k)) = a + b * 2 ^ k := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.add_comm]
  rw [show b * 2 ^ k + a = 2 ^ k * b + a by ring]
  rw [Nat.testBit_two_pow_mul_add _ ha]
  by_cases hi : i < k
  · have hge : ¬ (k ≤ i) := by omega
    simp [hi, hge]
  · have hge : k ≤ i := by omega
    have hzero : a.testBit i = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) hge))
    simp [hi, hge, hzero]

theorem nat_or_mul_pow_eq_add {a b k : ℕ} (ha : a < 2 ^ k) :
    (a ||| (b * 2 ^ k)) = a + b * 2 ^ k := by
  conv_lhs => rw [← Nat.shiftLeft_eq]
  exact nat_or_shift_eq_add ha

private theorem nat_div_mod_extract {lo mid hi p q : ℕ} (hp : 0 < p)
    (hlo : lo < p) (hmid : mid < q) :
    ((lo + mid * p + hi * (p * q)) / p) % q = mid := by
  have h1 : lo + mid * p + hi * (p * q) = lo + (mid + hi * q) * p := by ring
  rw [h1, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hlo, Nat.zero_add,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hmid]

/-- Expected `SwizzleMode::desc_code` value in `0..3`. -/
def swizzleCode : _root_.rime_cute.swizzle.SwizzleMode → ℕ
  | .None => 0
  | .B32 => 3
  | .B64 => 2
  | .B128 => 1

@[step]
theorem desc_code_spec (s : _root_.rime_cute.swizzle.SwizzleMode) :
    _root_.rime_cute.swizzle.SwizzleMode.desc_code s ⦃ c => c.val = swizzleCode s ∧ c.val < 4 ⦄ := by
  cases s <;> simp [_root_.rime_cute.swizzle.SwizzleMode.desc_code, swizzleCode]

theorem swizzleCode_lt (s : _root_.rime_cute.swizzle.SwizzleMode) : swizzleCode s < 4 := by cases s <;> decide

/-- The value `encode_smem_matrix_desc` packs, never panicking: what each field reads as is
`Rime.Ptx.encode_smem_matrix_desc_spec`'s, by nvgpu-lean's decoder. -/
@[step]
theorem encode_smem_matrix_desc_val
    (start_addr lbo sbo : Std.U32) (base_off : Std.U8) (swz : _root_.rime_cute.swizzle.SwizzleMode) :
    _root_.rime_cute.swizzle.encode_smem_matrix_desc start_addr lbo sbo base_off swz ⦃ d =>
      d.val = start_addr.val / 16 % 2 ^ 14 + lbo.val / 16 % 2 ^ 14 * 2 ^ 16 + sbo.val / 16 % 2 ^ 14 * 2 ^ 32 +
        base_off.val % 8 * 2 ^ 49 + swizzleCode swz * 2 ^ 62 ⦄ := by
  unfold _root_.rime_cute.swizzle.encode_smem_matrix_desc
  step*
  have h0 : start_enc.val = (start_addr.val / 16) % 2 ^ 14 := by
    have hc : i1.val = i.val := by rw [i1_post]; scalar_tac
    rw [start_enc_post, UScalar.val_and, hc, i_post, Nat.shiftRight_eq_div_pow]
    simpa [show (16383#u64).val = 2 ^ 14 - 1 by decide] using
      Nat.and_two_pow_sub_one_eq_mod (start_addr.val / 16) 14
  have h1 : lbo_enc.val = (lbo.val / 16) % 2 ^ 14 := by
    have hc : i3.val = i2.val := by rw [i3_post]; scalar_tac
    rw [lbo_enc_post, UScalar.val_and, hc, i2_post, Nat.shiftRight_eq_div_pow]
    simpa [show (16383#u64).val = 2 ^ 14 - 1 by decide] using
      Nat.and_two_pow_sub_one_eq_mod (lbo.val / 16) 14
  have h2 : sbo_enc.val = (sbo.val / 16) % 2 ^ 14 := by
    have hc : i5.val = i4.val := by rw [i5_post]; scalar_tac
    rw [sbo_enc_post, UScalar.val_and, hc, i4_post, Nat.shiftRight_eq_div_pow]
    simpa [show (16383#u64).val = 2 ^ 14 - 1 by decide] using
      Nat.and_two_pow_sub_one_eq_mod (sbo.val / 16) 14
  have h3 : base_enc.val = base_off.val % 8 := by
    have hc : i6.val = base_off.val := by rw [i6_post]; scalar_tac
    rw [base_enc_post, UScalar.val_and, hc]
    simpa [show (7#u64).val = 2 ^ 3 - 1 by decide] using
      Nat.and_two_pow_sub_one_eq_mod base_off.val 3
  have h4 : swiz_enc.val = swizzleCode swz := by
    rw [swiz_enc_post, UScalar.val_and, show (3#u64).val = 2 ^ 2 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod, i7_post, Nat.mod_eq_of_lt (by rw [← i7_post]; exact i7_post1)]
  have hs : start_enc.val < 2 ^ 14 := by omega
  have hl : lbo_enc.val < 2 ^ 14 := by omega
  have hb : sbo_enc.val < 2 ^ 14 := by omega
  have hbo : base_enc.val < 8 := by omega
  have hsw : swiz_enc.val < 4 := by rw [h4, ← i7_post]; exact i7_post1
  have hi8 : i8.val = lbo_enc.val <<< 16 := by
    rw [i8_post, u64size, Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  have hi9 : i9.val = start_enc.val + lbo_enc.val * 2 ^ 16 := by
    rw [i9_post, UScalar.val_or, hi8]
    exact nat_or_shift_eq_add (by omega)
  have hi10 : i10.val = sbo_enc.val <<< 32 := by
    rw [i10_post, u64size, Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  have hi11 : i11.val = i9.val + sbo_enc.val * 2 ^ 32 := by
    rw [i11_post, UScalar.val_or, hi10]
    exact nat_or_shift_eq_add (by omega)
  have hi12 : i12.val = base_enc.val <<< 49 := by
    rw [i12_post, u64size, Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  have hi13 : i13.val = i11.val + base_enc.val * 2 ^ 49 := by
    rw [i13_post, UScalar.val_or, hi12]
    exact nat_or_shift_eq_add (by omega)
  have hi14 : i14.val = swiz_enc.val <<< 62 := by
    rw [i14_post, u64size, Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  have hres : (i13 ||| i14).val = i13.val + swiz_enc.val * 2 ^ 62 := by
    rw [UScalar.val_or, hi14]
    exact nat_or_shift_eq_add (by omega)
  rw [hres, hi13, hi11, hi9]
  omega

/-- Bitwise OR with `2 ^ k` equals addition whenever bit `k` of `a` is zero. -/
theorem nat_or_pow2_eq_add (a k : ℕ) (hbit : a / 2 ^ k % 2 = 0) :
    a ||| 2 ^ k = a + 2 ^ k := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_or, Nat.testBit_two_pow]
  by_cases hj : j = k
  · rw [hj]
    have hdiv : (a + 2 ^ k) / 2 ^ k = a / 2 ^ k + 1 := Nat.add_div_right a (Nat.two_pow_pos k)
    have hmod : (a + 2 ^ k) / 2 ^ k % 2 = 1 := by rw [hdiv, Nat.add_mod, hbit]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq, hbit, hmod]
    simp
  · simp only [Ne.symm hj, decide_false, Bool.or_false]
    by_cases hlt : j < k
    · rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
      obtain ⟨q, hq⟩ : 2 ^ j ∣ 2 ^ k := Nat.pow_dvd_pow 2 (by omega)
      have hqeven : 2 ∣ q := by
        have : 2 ^ (j + 1) ∣ 2 ^ k := Nat.pow_dvd_pow 2 (by omega)
        rw [pow_succ, hq] at this
        exact (Nat.mul_dvd_mul_iff_left (Nat.two_pow_pos j)).mp this
      have hdiv : (a + 2 ^ k) / 2 ^ j = a / 2 ^ j + q := by
        rw [hq, Nat.add_mul_div_left _ _ (Nat.two_pow_pos j)]
      rw [hdiv]
      obtain ⟨m, rfl⟩ := hqeven
      simp [Nat.add_mul_mod_self_left]
    · rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
      have hge : k + 1 ≤ j := by omega
      obtain ⟨q, hq⟩ : 2 ^ (k + 1) ∣ 2 ^ j := Nat.pow_dvd_pow 2 hge
      have hqpos : 1 ≤ q := by
        rcases Nat.eq_zero_or_pos q with rfl | hp
        · simp at hq
        · exact hp
      have h2j : 2 ^ j = 2 ^ k * (2 * q) := by rw [hq, Nat.pow_succ]; ring
      have hrem_bit : (a % 2 ^ j) / 2 ^ k % 2 = 0 := by
        have hdiv_eq : a = 2 ^ k * ((a / 2 ^ j) * (2 * q)) + a % 2 ^ j := by
          have := Nat.div_add_mod a (2 ^ j)
          calc a
            _ = 2 ^ j * (a / 2 ^ j) + a % 2 ^ j := this.symm
            _ = 2 ^ k * (2 * q) * (a / 2 ^ j) + a % 2 ^ j := by rw [h2j]
            _ = 2 ^ k * ((a / 2 ^ j) * (2 * q)) + a % 2 ^ j := by ring
        have h1 : a / 2 ^ k = (a / 2 ^ j) * (2 * q) + (a % 2 ^ j) / 2 ^ k := by
          conv_lhs => rw [hdiv_eq]
          rw [Nat.mul_add_div (Nat.two_pow_pos k)]
        rw [h1, show (a / 2 ^ j) * (2 * q) = 2 * ((a / 2 ^ j) * q) by ring,
          Nat.mul_add_mod] at hbit
        exact hbit
      have hrem_lt : a % 2 ^ j + 2 ^ k < 2 ^ j := by
        have hk_lt : (a % 2 ^ j) / 2 ^ k < 2 * q := by
          have : a % 2 ^ j < 2 ^ k * (2 * q) := by
            rw [← h2j]; exact Nat.mod_lt _ (Nat.two_pow_pos j)
          exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos k)).mpr (by rw [Nat.mul_comm]; exact this)
        have hk_le : (a % 2 ^ j) / 2 ^ k ≤ 2 * q - 2 := by omega
        have hmodk : (a % 2 ^ j) % 2 ^ k < 2 ^ k := Nat.mod_lt _ (Nat.two_pow_pos k)
        have hdecomp := Nat.div_add_mod (a % 2 ^ j) (2 ^ k)
        have hmul : 2 ^ k * ((a % 2 ^ j) / 2 ^ k) ≤ 2 ^ k * (2 * q - 2) :=
          Nat.mul_le_mul_left _ hk_le
        have hmul2 : 2 ^ k * (2 * q - 2) + 2 ^ k + 2 ^ k = 2 ^ k * (2 * q) := by
          have : 2 * q - 2 + 2 = 2 * q := by omega
          calc 2 ^ k * (2 * q - 2) + 2 ^ k + 2 ^ k
            _ = 2 ^ k * (2 * q - 2 + 2) := by ring
            _ = 2 ^ k * (2 * q) := by rw [this]
        calc a % 2 ^ j + 2 ^ k
          _ = 2 ^ k * ((a % 2 ^ j) / 2 ^ k) + (a % 2 ^ j) % 2 ^ k + 2 ^ k := by rw [hdecomp]
          _ < 2 ^ k * (2 * q - 2) + 2 ^ k + 2 ^ k :=
            Nat.add_lt_add_right (Nat.add_lt_add_of_le_of_lt hmul hmodk) (2 ^ k)
          _ = 2 ^ k * (2 * q) := hmul2
          _ = 2 ^ j := h2j.symm
      have hdiv : (a + 2 ^ k) / 2 ^ j = a / 2 ^ j := by
        have hdm : a / 2 ^ j * 2 ^ j + a % 2 ^ j = a := by
          rw [Nat.mul_comm]; exact Nat.div_add_mod a (2 ^ j)
        have hlo : a / 2 ^ j * 2 ^ j ≤ a + 2 ^ k := by
          calc a / 2 ^ j * 2 ^ j
            _ ≤ a / 2 ^ j * 2 ^ j + a % 2 ^ j := Nat.le_add_right _ _
            _ = a := hdm
            _ ≤ a + 2 ^ k := Nat.le_add_right _ _
        have hhi : a + 2 ^ k < (a / 2 ^ j + 1) * 2 ^ j := by
          rw [Nat.add_mul, Nat.one_mul]
          conv_lhs => rw [← hdm, Nat.add_assoc]
          exact Nat.add_lt_add_left hrem_lt _
        exact Nat.div_eq_of_lt_le hlo hhi
      rw [hdiv]

/-- The value `encode_tcgen05_smem_desc` packs: Hopper's, with version bit 46 set. -/
theorem encode_tcgen05_smem_desc_val
    (start_addr lbo sbo : Std.U32) (base_off : Std.U8) (swz : _root_.rime_cute.swizzle.SwizzleMode) :
    _root_.rime_cute.swizzle.encode_tcgen05_smem_desc start_addr lbo sbo base_off swz ⦃ d =>
      d.val = start_addr.val / 16 % 2 ^ 14 + lbo.val / 16 % 2 ^ 14 * 2 ^ 16 + sbo.val / 16 % 2 ^ 14 * 2 ^ 32 +
        base_off.val % 8 * 2 ^ 49 + swizzleCode swz * 2 ^ 62 + 2 ^ 46 ⦄ := by
  unfold _root_.rime_cute.swizzle.encode_tcgen05_smem_desc
  step as ⟨base, hbase⟩
  have hsw := swizzleCode_lt swz
  have hbit46 : (base.val / 2 ^ 46) % 2 = 0 := by rw [hbase]; omega
  step as ⟨bit46, hbit46_val⟩
  have hb46 : bit46.val = 2 ^ 46 := by
    rw [hbit46_val, u64size, Nat.shiftLeft_eq]
    decide
  have hor : (base ||| bit46).val = base.val + 2 ^ 46 := by
    rw [UScalar.val_or, hb46]
    exact nat_or_pow2_eq_add base.val 46 hbit46
  rw [hor, hbase]

private theorem pack_idesc_scaled
    (a_maj b_maj n_bits scale_fmt ab_bits m_bits : U32)
    (a_mn b_mn : Bool) (n_val m_val sf_val : ℕ)
    (ha : a_maj.val = (if a_mn then 1 else 0) * 2 ^ 15)
    (hb : b_maj.val = (if b_mn then 1 else 0) * 2 ^ 16)
    (hn : n_bits.val = n_val * 2 ^ 17) (hn_lt : n_val < 64)
    (hsf : scale_fmt.val = sf_val * 2 ^ 23) (hsf_lt : sf_val < 2)
    (hab : ab_bits.val = 128 + 1024)
    (hm : m_bits.val = m_val * 2 ^ 27) (hm_lt : m_val < 4) :
    let d := (((((ab_bits ||| a_maj) ||| b_maj) ||| n_bits) ||| scale_fmt) ||| m_bits)
    (d.val / 2 ^ 15) % 2 = (if a_mn then 1 else 0) ∧
    (d.val / 2 ^ 16) % 2 = (if b_mn then 1 else 0) ∧
    (d.val / 2 ^ 17) % 64 = n_val ∧
    (d.val / 2 ^ 23) % 2 = sf_val ∧
    (d.val / 2 ^ 27) % 4 = m_val := by
  dsimp only
  have ha_lt : (if a_mn then 1 else 0) < 2 := by cases a_mn <;> decide
  have hb_lt : (if b_mn then 1 else 0) < 2 := by cases b_mn <;> decide
  have h1 : (ab_bits ||| a_maj).val = ab_bits.val + (if a_mn then 1 else 0) * 2 ^ 15 := by
    rw [UScalar.val_or, ha]; exact nat_or_mul_pow_eq_add (k := 15) (by omega)
  have h2 : ((ab_bits ||| a_maj) ||| b_maj).val =
      (ab_bits ||| a_maj).val + (if b_mn then 1 else 0) * 2 ^ 16 := by
    rw [UScalar.val_or, hb]; exact nat_or_mul_pow_eq_add (k := 16) (by omega)
  have h3 : (((ab_bits ||| a_maj) ||| b_maj) ||| n_bits).val =
      ((ab_bits ||| a_maj) ||| b_maj).val + n_val * 2 ^ 17 := by
    rw [UScalar.val_or, hn]; exact nat_or_mul_pow_eq_add (k := 17) (by omega)
  have h4 : ((((ab_bits ||| a_maj) ||| b_maj) ||| n_bits) ||| scale_fmt).val =
      (((ab_bits ||| a_maj) ||| b_maj) ||| n_bits).val + sf_val * 2 ^ 23 := by
    rw [UScalar.val_or, hsf]; exact nat_or_mul_pow_eq_add (k := 23) (by omega)
  have h5 : (((((ab_bits ||| a_maj) ||| b_maj) ||| n_bits) ||| scale_fmt) ||| m_bits).val =
      ((((ab_bits ||| a_maj) ||| b_maj) ||| n_bits) ||| scale_fmt).val + m_val * 2 ^ 27 := by
    rw [UScalar.val_or, hm]; exact nat_or_mul_pow_eq_add (k := 27) (by omega)
  rw [h5, h4, h3, h2, h1, hab]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> omega

private theorem pack_idesc_unscaled
    (d_f32 a_bits b_bits a_maj b_maj n_bits m_bits : U32)
    (a_mn b_mn : Bool) (ab_val n_val m_val : ℕ)
    (hd : d_f32.val = 16)
    (hab_a : a_bits.val = ab_val * 2 ^ 7) (hab_b : b_bits.val = ab_val * 2 ^ 10) (hab_lt : ab_val < 8)
    (ha : a_maj.val = (if a_mn then 1 else 0) * 2 ^ 15)
    (hb : b_maj.val = (if b_mn then 1 else 0) * 2 ^ 16)
    (hn : n_bits.val = n_val * 2 ^ 17) (hn_lt : n_val < 64)
    (hm : m_bits.val = m_val * 2 ^ 24) (hm_lt : m_val < 32) :
    let d := ((((((d_f32 ||| a_bits) ||| b_bits) ||| a_maj) ||| b_maj) ||| n_bits) ||| m_bits)
    (d.val / 2 ^ 15) % 2 = (if a_mn then 1 else 0) ∧
    (d.val / 2 ^ 16) % 2 = (if b_mn then 1 else 0) ∧
    (d.val / 2 ^ 17) % 64 = n_val ∧
    (d.val / 2 ^ 4) % 2 = 1 ∧
    (d.val / 2 ^ 24) % 32 = m_val := by
  dsimp only
  have ha_lt : (if a_mn then 1 else 0) < 2 := by cases a_mn <;> decide
  have hb_lt : (if b_mn then 1 else 0) < 2 := by cases b_mn <;> decide
  have h1 : (d_f32 ||| a_bits).val = 16 + ab_val * 2 ^ 7 := by
    rw [UScalar.val_or, hd, hab_a]; exact nat_or_mul_pow_eq_add (k := 7) (by decide)
  have h2 : ((d_f32 ||| a_bits) ||| b_bits).val = (d_f32 ||| a_bits).val + ab_val * 2 ^ 10 := by
    rw [UScalar.val_or, hab_b]; exact nat_or_mul_pow_eq_add (k := 10) (by omega)
  have h3 : (((d_f32 ||| a_bits) ||| b_bits) ||| a_maj).val =
      ((d_f32 ||| a_bits) ||| b_bits).val + (if a_mn then 1 else 0) * 2 ^ 15 := by
    rw [UScalar.val_or, ha]; exact nat_or_mul_pow_eq_add (k := 15) (by omega)
  have h4 : ((((d_f32 ||| a_bits) ||| b_bits) ||| a_maj) ||| b_maj).val =
      (((d_f32 ||| a_bits) ||| b_bits) ||| a_maj).val + (if b_mn then 1 else 0) * 2 ^ 16 := by
    rw [UScalar.val_or, hb]; exact nat_or_mul_pow_eq_add (k := 16) (by omega)
  have h5 : (((((d_f32 ||| a_bits) ||| b_bits) ||| a_maj) ||| b_maj) ||| n_bits).val =
      ((((d_f32 ||| a_bits) ||| b_bits) ||| a_maj) ||| b_maj).val + n_val * 2 ^ 17 := by
    rw [UScalar.val_or, hn]; exact nat_or_mul_pow_eq_add (k := 17) (by omega)
  have h6 : ((((((d_f32 ||| a_bits) ||| b_bits) ||| a_maj) ||| b_maj) ||| n_bits) ||| m_bits).val =
      (((((d_f32 ||| a_bits) ||| b_bits) ||| a_maj) ||| b_maj) ||| n_bits).val + m_val * 2 ^ 24 := by
    rw [UScalar.val_or, hm]; exact nat_or_mul_pow_eq_add (k := 24) (by omega)
  rw [h6, h5, h4, h3, h2, h1]
  have hab_lt : 16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 < 2 ^ 15 := by omega
  have ha01 : (if a_mn then 1 else 0) < 2 := by split_ifs <;> decide
  have hb01 : (if b_mn then 1 else 0) < 2 := by split_ifs <;> decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have hsum :
        16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16 + n_val * 2 ^ 17 + m_val * 2 ^ 24 =
        (16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10) + (if a_mn then 1 else 0) * 2 ^ 15 +
          ((if b_mn then 1 else 0) + n_val * 2 + m_val * 2 ^ 8) * (2 ^ 15 * 2) := by ring
    rw [hsum]; exact nat_div_mod_extract (by decide) hab_lt ha01
  · have hsum :
        16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16 + n_val * 2 ^ 17 + m_val * 2 ^ 24 =
        (16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15) +
          (if b_mn then 1 else 0) * 2 ^ 16 + (n_val + m_val * 2 ^ 7) * (2 ^ 16 * 2) := by ring
    rw [hsum]; exact nat_div_mod_extract (by decide) (by omega) hb01
  · have hsum :
        16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16 + n_val * 2 ^ 17 + m_val * 2 ^ 24 =
        (16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16) + n_val * 2 ^ 17 + (m_val * 2) * (2 ^ 17 * 64) := by ring
    rw [hsum]; exact nat_div_mod_extract (by decide) (by omega) (by omega)
  · have hsum :
        16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16 + n_val * 2 ^ 17 + m_val * 2 ^ 24 =
        0 + 1 * 2 ^ 4 + (ab_val * 2 ^ 2 + ab_val * 2 ^ 5 + (if a_mn then 1 else 0) * 2 ^ 10 +
          (if b_mn then 1 else 0) * 2 ^ 11 + n_val * 2 ^ 12 + m_val * 2 ^ 19) * (2 ^ 4 * 2) := by ring
    rw [hsum]; exact nat_div_mod_extract (by decide) (by decide) (by decide)
  · have hsum :
        16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16 + n_val * 2 ^ 17 + m_val * 2 ^ 24 =
        (16 + ab_val * 2 ^ 7 + ab_val * 2 ^ 10 + (if a_mn then 1 else 0) * 2 ^ 15 +
          (if b_mn then 1 else 0) * 2 ^ 16 + n_val * 2 ^ 17) + m_val * 2 ^ 24 + 0 * (2 ^ 24 * 32) := by ring
    rw [hsum]; exact nat_div_mod_extract (by decide) (by omega) (by omega)

/-- `encode_tcgen05_idesc_major` never panics and encodes every Blackwell `tcgen05.mma` instruction
descriptor bitfield disjointly for both unscaled (`f16`/`bf16`/`tf32`/`f8f6f4`) and block-scaled
(`NvFp4` `ue4m3` vs `MxFp4` `ue8m0`) tensor-core dtypes. -/
theorem encode_tcgen05_idesc_major_spec
    (dtype : codegen.ir.MmaDType) (tile_m tile_n : Std.U32) (a_mn b_mn : Bool) :
    codegen.ir.encode_tcgen05_idesc_major dtype tile_m tile_n a_mn b_mn ⦃ d =>
      (d.val / 2 ^ 15) % 2 = (if a_mn then 1 else 0) ∧
      (d.val / 2 ^ 16) % 2 = (if b_mn then 1 else 0) ∧
      (d.val / 2 ^ 17) % 64 = (tile_n.val / 8) % 64 ∧
      match dtype with
      | .NvFp4 => (d.val / 2 ^ 23) % 2 = 0 ∧ (d.val / 2 ^ 27) % 4 = (tile_m.val / 128) % 4
      | .MxFp4 => (d.val / 2 ^ 23) % 2 = 1 ∧ (d.val / 2 ^ 27) % 4 = (tile_m.val / 128) % 4
      | _ => (d.val / 2 ^ 4) % 2 = 1 ∧ (d.val / 2 ^ 24) % 32 = (tile_m.val / 16) % 32 ⦄ := by
  unfold codegen.ir.encode_tcgen05_idesc_major
  have ha_spec : (if a_mn = true then 1#u32 <<< 15#i32 else ok 0#u32) ⦃ a_maj =>
      a_maj.val = (if a_mn then 1 else 0) * 2 ^ 15 ⦄ := by
    cases a_mn
    · simp [WP.spec_ok]
    · simp only [↓reduceIte]; step as ⟨x, hx⟩; rw [hx, u32size, Nat.shiftLeft_eq]; decide
  apply WP.spec_bind ha_spec
  intro a_maj ha_maj
  have hb_spec : (if b_mn = true then 1#u32 <<< 16#i32 else ok 0#u32) ⦃ b_maj =>
      b_maj.val = (if b_mn then 1 else 0) * 2 ^ 16 ⦄ := by
    cases b_mn
    · simp [WP.spec_ok]
    · simp only [↓reduceIte]; step as ⟨x, hx⟩; rw [hx, u32size, Nat.shiftLeft_eq]; decide
  apply WP.spec_bind hb_spec
  intro b_maj hb_maj
  step as ⟨i, hi⟩
  step as ⟨i1, hi1⟩
  step as ⟨n_bits, hnb⟩
  have hn_val : i1.val = (tile_n.val / 8) % 64 := by
    rw [hi1, UScalar.val_and, hi, Nat.shiftRight_eq_div_pow]
    simpa [show (63#u32).val = 2 ^ 6 - 1 by decide] using
      Nat.and_two_pow_sub_one_eq_mod (tile_n.val / 8) 6
  have hn_lt : i1.val < 64 := by omega
  have hnb_val : n_bits.val = i1.val * 2 ^ 17 := by
    rw [hnb, u32size, Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  cases dtype <;>
    simp only [codegen.ir.MmaDType.is_block_scaled_fp4, bind_ok, Bool.false_eq_true, ↓reduceIte]
  all_goals (
    first
    | (step as ⟨i2, hi2⟩
       step as ⟨i3, hi3⟩
       step as ⟨ab_bits, hab⟩
       step as ⟨scale_fmt, hsf⟩
       step as ⟨i4, hi4⟩
       step as ⟨i5, hi5⟩
       step as ⟨m_bits, hmb⟩
       simp only [lift, bind_ok, WP.spec_ok]
       have hab_v : ab_bits.val = 128 + 1024 := by
         rw [hab, UScalar.val_or, hi2, hi3, u32size, Nat.shiftLeft_eq, Nat.shiftLeft_eq]; decide
       have hm_v : i5.val = (tile_m.val / 128) % 4 := by
         rw [hi5, UScalar.val_and, hi4, Nat.shiftRight_eq_div_pow]
         simpa [show (3#u32).val = 2 ^ 2 - 1 by decide] using
           Nat.and_two_pow_sub_one_eq_mod (tile_m.val / 128) 2
       have hmb_v : m_bits.val = i5.val * 2 ^ 27 := by
         rw [hmb, u32size, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
       first
       | (have hsf_v : scale_fmt.val = 0 * 2 ^ 23 := by
            rw [hsf, u32size, Nat.shiftLeft_eq]; decide
          have hp := pack_idesc_scaled a_maj b_maj n_bits scale_fmt ab_bits m_bits a_mn b_mn
            i1.val i5.val 0 ha_maj hb_maj hnb_val hn_lt hsf_v (by decide) hab_v hmb_v (by omega)
          rw [hn_val, hm_v] at hp
          exact ⟨hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2⟩)
       | (have hsf_v : scale_fmt.val = 1 * 2 ^ 23 := by
            rw [hsf, u32size, Nat.shiftLeft_eq]; decide
          have hp := pack_idesc_scaled a_maj b_maj n_bits scale_fmt ab_bits m_bits a_mn b_mn
            i1.val i5.val 1 ha_maj hb_maj hnb_val hn_lt hsf_v (by decide) hab_v hmb_v (by omega)
          rw [hn_val, hm_v] at hp
          exact ⟨hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2⟩))
    | (step as ⟨d_f32, hdf⟩
       step as ⟨i2, hi2⟩
       step as ⟨a_bits, hab_a⟩
       step as ⟨i3, hi3⟩
       step as ⟨b_bits, hab_b⟩
       step as ⟨i4, hi4⟩
       step as ⟨i5, hi5⟩
       step as ⟨m_bits, hmb⟩
       simp only [lift, bind_ok, WP.spec_ok]
       have hdf_v : d_f32.val = 16 := by rw [hdf, u32size, Nat.shiftLeft_eq]; decide
       have hm_v : i5.val = (tile_m.val / 16) % 32 := by
         rw [hi5, UScalar.val_and, hi4, Nat.shiftRight_eq_div_pow]
         simpa [show (31#u32).val = 2 ^ 5 - 1 by decide] using
           Nat.and_two_pow_sub_one_eq_mod (tile_m.val / 16) 5
       have hmb_v : m_bits.val = i5.val * 2 ^ 24 := by
         rw [hmb, u32size, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
       have hi23 : i2.val = i3.val ∧ i2.val < 8 := by
         rw [hi2, hi3, UScalar.val_and]; constructor <;> decide
       have ha_b : a_bits.val = i2.val * 2 ^ 7 := by
         rw [hab_a, u32size, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
       have hb_b : b_bits.val = i2.val * 2 ^ 10 := by
         rw [hab_b, ← hi23.1, u32size, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
       have hp := pack_idesc_unscaled d_f32 a_bits b_bits a_maj b_maj n_bits m_bits a_mn b_mn
         i2.val i1.val i5.val hdf_v ha_b hb_b hi23.2 ha_maj hb_maj hnb_val hn_lt hmb_v (by omega)
       rw [hn_val, hm_v] at hp
       exact ⟨hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2⟩))

/-- `hopper_setmaxnreg_budgets` never panics for ANY `(total_wgs, prod_wgs) : u32 × u32`, always
returns 8-aligned register budgets in `[24, 40]` × `[24, 256]`, and fits within Hopper's
65,536-register CTA pool across the clamped warpgroup split. -/
theorem hopper_setmaxnreg_budgets_spec (total_wgs prod_wgs : Std.U32) :
    codegen.ir.hopper_setmaxnreg_budgets total_wgs prod_wgs ⦃ r =>
      let n_wgs := if total_wgs.val < 2 then 2 else if total_wgs.val > 8 then 8 else total_wgs.val
      let p_wgs := if prod_wgs.val = 0 then 1 else if prod_wgs.val ≥ n_wgs then n_wgs - 1 else prod_wgs.val
      let c_wgs := n_wgs - p_wgs
      24 ≤ r.1.val ∧ r.1.val ≤ 40 ∧ r.1.val % 8 = 0 ∧
      24 ≤ r.2.val ∧ r.2.val ≤ 256 ∧ r.2.val % 8 = 0 ∧
      r.1.val * 128 * p_wgs + r.2.val * 128 * c_wgs ≤ 65536 ⦄ := by
  unfold codegen.ir.hopper_setmaxnreg_budgets
  have hcheck : ∀ n ∈ [2, 3, 4, 5, 6, 7, 8], ∀ p ∈ [1, 2, 3, 4, 5, 6, 7], p < n →
      let entry := min 248 (((65536 / (n * 128)) / 8) * 8)
      let pdec := if entry < 40 then max 24 entry else 40
      let c := n - p
      let rcons := (((entry * n - pdec * p) / c) / 8) * 8
      let cinc := min 256 (max 24 rcons)
      24 ≤ pdec ∧ pdec ≤ 40 ∧ pdec % 8 = 0 ∧
      24 ≤ cinc ∧ cinc ≤ 256 ∧ cinc % 8 = 0 ∧
      pdec * 128 * p + cinc * 128 * c ≤ 65536 := by decide
  have hn_spec : (if total_wgs < 2#u32 then ok 2#u32
      else if total_wgs > 8#u32 then ok 8#u32 else ok total_wgs) ⦃ n_wgs =>
      n_wgs.val = (if total_wgs.val < 2 then 2 else if total_wgs.val > 8 then 8 else total_wgs.val) ∧
      2 ≤ n_wgs.val ∧ n_wgs.val ≤ 8 ⦄ := by
    split
    · rename_i hlt; simp only [WP.spec_ok]; have h1 : total_wgs.val < 2 := by scalar_tac
      simp [h1]
    · split
      · rename_i hge hgt; simp only [WP.spec_ok]
        have h1 : ¬ total_wgs.val < 2 := by scalar_tac
        have h2 : total_wgs.val > 8 := by scalar_tac
        simp [h1, h2]
      · rename_i hge hle; simp only [WP.spec_ok]
        have h1 : ¬ total_wgs.val < 2 := by scalar_tac
        have h2 : ¬ total_wgs.val > 8 := by scalar_tac
        simp [h1, h2]; omega
  apply WP.spec_bind hn_spec
  intro n_wgs ⟨hn_eq, hn_lo, hn_hi⟩
  have hp_spec : (if prod_wgs = 0#u32 then ok 1#u32
      else if prod_wgs ≥ n_wgs then n_wgs - 1#u32 else ok prod_wgs) ⦃ p_wgs =>
      p_wgs.val = (if prod_wgs.val = 0 then 1 else if prod_wgs.val ≥ n_wgs.val then n_wgs.val - 1 else prod_wgs.val) ∧
      1 ≤ p_wgs.val ∧ p_wgs.val < n_wgs.val ⦄ := by
    split
    · rename_i h0; simp only [WP.spec_ok]
      have h0' : prod_wgs.val = 0 := by scalar_tac
      simp [h0']; omega
    · split
      · rename_i hne0 hge
        step as ⟨p, hp⟩
        have hne0' : prod_wgs.val ≠ 0 := by scalar_tac
        have hge' : prod_wgs.val ≥ n_wgs.val := by scalar_tac
        refine ⟨by simp [hne0', hge', hp], by omega, by omega⟩
      · rename_i hne0 hlt
        simp only [WP.spec_ok]
        have hne0' : prod_wgs.val ≠ 0 := by scalar_tac
        have hlt' : ¬ prod_wgs.val ≥ n_wgs.val := by scalar_tac
        refine ⟨by simp [hne0', hlt'], by omega, by omega⟩
  apply WP.spec_bind hp_spec
  intro p_wgs ⟨hp_eq, hp_lo, hp_lt⟩
  step as ⟨c_wgs, hc_eq⟩
  step as ⟨i, hi⟩
  step as ⟨i1, hi1⟩
  step as ⟨i2, hi2⟩
  step as ⟨raw_entry, hraw_entry⟩
  have hentry_spec : (if raw_entry > 248#u32 then ok 248#u32 else ok raw_entry) ⦃ entry_regs =>
      entry_regs.val = min 248 raw_entry.val ⦄ := by
    split <;> simp only [WP.spec_ok] <;> scalar_tac
  apply WP.spec_bind hentry_spec
  intro entry_regs hentry
  have hpdec_spec : (if entry_regs < 40#u32 then
      if entry_regs < 24#u32 then ok 24#u32 else ok entry_regs else ok 40#u32) ⦃ prod_dec =>
      prod_dec.val = if entry_regs.val < 40 then max 24 entry_regs.val else 40 ⦄ := by
    split
    · split <;> simp only [WP.spec_ok] <;> scalar_tac
    · simp only [WP.spec_ok]; split_ifs <;> scalar_tac
  apply WP.spec_bind hpdec_spec
  intro prod_dec hpdec
  have hentry_le : entry_regs.val ≤ 248 := by omega
  have hpdec_le : prod_dec.val ≤ 40 := by rw [hpdec]; split_ifs <;> omega
  step as ⟨i3, hi3⟩
  step as ⟨i4, hi4⟩
  simp only [lift, bind_ok]
  set rem := core.num.U32.saturating_sub i3 i4
  have hrem : rem.val = i3.val - i4.val := by
    simp only [rem, core.num.U32.saturating_sub, UScalar.saturating_sub, UScalar.val, BitVec.toNat_ofNat]
    have hi3_lt : i3.bv.toNat < 2 ^ 32 := i3.bv.isLt
    exact Nat.mod_eq_of_lt (by omega)
  step as ⟨i5, hi5⟩
  step as ⟨i6, hi6⟩
  step as ⟨raw_cons, hraw_cons⟩
  have hmem_n : n_wgs.val ∈ [2, 3, 4, 5, 6, 7, 8] := by simp; omega
  have hmem_p : p_wgs.val ∈ [1, 2, 3, 4, 5, 6, 7] := by simp; omega
  have hinst := hcheck n_wgs.val hmem_n p_wgs.val hmem_p hp_lt
  dsimp only at hinst ⊢
  rw [← hn_eq, ← hp_eq]
  have hentry_eq : entry_regs.val = min 248 (65536 / (n_wgs.val * 128) / 8 * 8) := by
    rw [hentry, hraw_entry, hi2, hi1, hi]
  have hpdec_eq : prod_dec.val =
      if min 248 (65536 / (n_wgs.val * 128) / 8 * 8) < 40
      then max 24 (min 248 (65536 / (n_wgs.val * 128) / 8 * 8)) else 40 := by
    rw [hpdec, hentry_eq]
  have hrcons_eq : raw_cons.val =
      (min 248 (65536 / (n_wgs.val * 128) / 8 * 8) * n_wgs.val - prod_dec.val * p_wgs.val) /
        (n_wgs.val - p_wgs.val) / 8 * 8 := by
    rw [hraw_cons, hi6, hi5, hrem, hi3, hi4, hentry_eq, hc_eq]
  split
  · rename_i hgt256
    simp only [WP.spec_ok]
    have hmin : min 256 (max 24 raw_cons.val) = 256 := by scalar_tac
    rw [hpdec_eq] at hrcons_eq ⊢
    rw [← hrcons_eq, hmin] at hinst
    simpa [hpdec_eq] using hinst
  · split
    · rename_i _ hlt24
      simp only [WP.spec_ok]
      have hmin : min 256 (max 24 raw_cons.val) = 24 := by scalar_tac
      rw [hpdec_eq] at hrcons_eq ⊢
      rw [← hrcons_eq, hmin] at hinst
      simpa [hpdec_eq] using hinst
    · simp only [WP.spec_ok]
      have hmin : min 256 (max 24 raw_cons.val) = raw_cons.val := by scalar_tac
      rw [hpdec_eq] at hrcons_eq ⊢
      rw [← hrcons_eq, hmin] at hinst
      simpa [hpdec_eq] using hinst

/-- `checked_align_up` never panics; it returns `some v` iff `align` is a power of two and
`val + align - 1` fits in `u32`, and whenever `some v`, `v` is the least multiple of `align`
at or above `val`. -/
theorem checked_align_up_spec (val align : Std.U32) :
    codegen.ir.checked_align_up val align ⦃ r =>
      match r with
      | none =>
        align.val = 0 ∨ (align.val &&& (align.val - 1)) ≠ 0 ∨ val.val + align.val - 1 > U32.max
      | some v =>
        align.val > 0 ∧ (align.val &&& (align.val - 1)) = 0 ∧
        val.val ≤ v.val ∧ v.val < val.val + align.val ∧ v.val % align.val = 0 ⦄ := by
  unfold codegen.ir.checked_align_up
  split
  · rename_i hz
    simp only [WP.spec_ok]; left; scalar_tac
  · rename_i hnz
    step as ⟨i, hi⟩
    step as ⟨i1, hi1⟩
    split
    · rename_i hpow
      simp only [WP.spec_ok]; right; left
      have h1 : i1.val ≠ 0 := by scalar_tac
      simpa [hi1, UScalar.val_and, hi] using h1
    · rename_i hpow
      have hpow0 : (align.val &&& (align.val - 1)) = 0 := by
        have h1 : i1.val = 0 := by scalar_tac
        simpa [hi1, UScalar.val_and, hi] using h1
      have hpos : align.val > 0 := by scalar_tac
      -- Every positive natural `a` with `a &&& (a - 1) = 0` is a power of two `2 ^ k`.
      have hpow2 : ∃ k : ℕ, align.val = 2 ^ k := by
        obtain ⟨k, hk⟩ : ∃ k, 2 ^ k ≤ align.val ∧ align.val < 2 ^ (k + 1) :=
          ⟨Nat.log 2 align.val, Nat.pow_log_le_self 2 (by omega), Nat.lt_pow_succ_log_self (by omega) _⟩
        refine ⟨k, ?_⟩
        by_contra hne
        have hgt : 2 ^ k < align.val := by omega
        have hbit : (align.val &&& (align.val - 1)).testBit k = true := by
          rw [Nat.testBit_and]
          have h2k : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [pow_succ']
          have hb1 : align.val.testBit k = true := by
            rw [Nat.testBit_eq_decide_div_mod_eq]
            have hq : align.val / 2 ^ k = 1 :=
              Nat.le_antisymm
                (Nat.le_of_lt_succ (Nat.div_lt_of_lt_mul (by omega)))
                (Nat.div_pos hk.1 (Nat.two_pow_pos k))
            simp [hq]
          have hb2 : (align.val - 1).testBit k = true := by
            rw [Nat.testBit_eq_decide_div_mod_eq]
            have hq : (align.val - 1) / 2 ^ k = 1 :=
              Nat.le_antisymm
                (Nat.le_of_lt_succ (Nat.div_lt_of_lt_mul (by omega)))
                (Nat.div_pos (by omega) (Nat.two_pow_pos k))
            simp [hq]
          simp [hb1, hb2]
        rw [hpow0] at hbit
        simp at hbit
      step as ⟨o, ho⟩
      cases o with
      | none =>
        simp only [WP.spec_ok]; right; right; omega
      | some v =>
        rcases ho with ⟨hfit, hvval, _⟩
        simp only []
        step as ⟨i2, hi2⟩
        step as ⟨i3, hi3⟩
        obtain ⟨k, hk⟩ := hpow2
        have hmask : i3.val = ((val.val + (2 ^ k - 1)) / 2 ^ k) * 2 ^ k := by
          have hvval' : v.val = val.val + (2 ^ k - 1) := by rw [hvval, hi, hk]
          have hklt32 : k < 32 := by
            by_contra hge32
            have halign_lt : align.val < 2 ^ 32 := by scalar_tac
            have : 2 ^ 32 ≤ 2 ^ k := Nat.pow_le_pow_right (by omega) (by omega)
            omega
          have hi2_val : i2.val = 2 ^ k * (2 ^ (32 - k) - 1) := by
            have hnot : i2.val = 2 ^ 32 - 1 - i.val := by
              rw [hi2]; change (~~~i.bv).toNat = 2 ^ 32 - 1 - i.bv.toNat; rw [BitVec.toNat_not]
            have hpow_split : 2 ^ 32 = 2 ^ k * 2 ^ (32 - k) := by
              rw [← pow_add]; congr 1; omega
            have h1le : 1 ≤ 2 ^ k := Nat.two_pow_pos k
            have h1le2 : 1 ≤ 2 ^ (32 - k) := Nat.two_pow_pos (32 - k)
            rw [hnot, hi, hk, Nat.mul_sub_left_distrib, Nat.mul_one, ← hpow_split]
            omega
          have hbit : ∀ j, i3.val.testBit j = (((val.val + (2 ^ k - 1)) / 2 ^ k) * 2 ^ k).testBit j := by
            intro j
            rw [hi3, UScalar.val_and, Nat.testBit_and, hvval', hi2_val]
            rw [show ((val.val + (2 ^ k - 1)) / 2 ^ k) * 2 ^ k = 2 ^ k * ((val.val + (2 ^ k - 1)) / 2 ^ k) by ring]
            rw [Nat.testBit_two_pow_mul, Nat.testBit_two_pow_mul]
            by_cases hj : j < k
            · have hge : ¬ (k ≤ j) := by omega
              simp [hge]
            · have hge : k ≤ j := by omega
              rcases lt_or_ge j 32 with h32 | h32
              · have hi2t : (2 ^ (32 - k) - 1).testBit (j - k) = true := by
                  rw [Nat.testBit_two_pow_sub_one]; exact decide_eq_true (by omega)
                simp only [hge, decide_true, Bool.true_and, hi2t, Bool.and_true]
                rw [Nat.testBit_div_two_pow, Nat.sub_add_cancel hge]
              · have hlt32 : val.val + (2 ^ k - 1) < 2 ^ 32 := by
                  have : val.val + (2 ^ k - 1) ≤ U32.max := by rw [← hk, ← hi]; exact hfit
                  scalar_tac
                have h0 : (val.val + (2 ^ k - 1)).testBit j = false :=
                  Nat.testBit_lt_two_pow (lt_of_lt_of_le hlt32 (Nat.pow_le_pow_right (by omega) h32))
                have h1 : ((val.val + (2 ^ k - 1)) / 2 ^ k).testBit (j - k) = false := by
                  rw [Nat.testBit_div_two_pow, Nat.sub_add_cancel hge]; exact h0
                simp [h0, h1]
          exact Nat.eq_of_testBit_eq hbit
        have hdm := Nat.div_add_mod (val.val + (2 ^ k - 1)) (2 ^ k)
        have hmlt := Nat.mod_lt (val.val + (2 ^ k - 1)) (Nat.two_pow_pos k)
        have hmul_comm : ((val.val + (2 ^ k - 1)) / 2 ^ k) * 2 ^ k = 2 ^ k * ((val.val + (2 ^ k - 1)) / 2 ^ k) :=
          Nat.mul_comm _ _
        refine ⟨hpos, hpow0, ?_, ?_, ?_⟩
        · rw [hmask]; omega
        · rw [hmask, hk]; omega
        · rw [hmask, hk]; exact Nat.mul_mod_left _ _

/-- PTX ISA §4.4 follow-character predicate (`[a-zA-Z0-9_$]`). -/
def isFollowByte (b : ℕ) : Prop :=
  (48 ≤ b ∧ b ≤ 57) ∨ (65 ≤ b ∧ b ≤ 90) ∨ (97 ≤ b ∧ b ≤ 122) ∨ b = 95 ∨ b = 36

/-- PTX ISA §4.4 identifier grammar predicate on a byte sequence. -/
def validPtxSymbolBytes (bs : List Std.U8) : Prop :=
  bs.length > 0 ∧
  (let b0 := (bs[0]!).val
   ((65 ≤ b0 ∧ b0 ≤ 90) ∨ (97 ≤ b0 ∧ b0 ≤ 122)) ∨
   ((b0 = 95 ∨ b0 = 36 ∨ b0 = 37) ∧ bs.length ≥ 2)) ∧
  ∀ j, 1 ≤ j → j < bs.length → isFollowByte (bs[j]!).val

private theorem is_valid_ptx_symbol_loop0_spec (bytes : Slice Std.U8) (hpos : 0 < bytes.val.length) :
    codegen.ir.is_valid_ptx_symbol_loop0 bytes 1#usize true ⦃ okb =>
      okb = true ↔ ∀ j, 1 ≤ j → j < bytes.val.length → isFollowByte (bytes.val[j]!).val ⦄ := by
  unfold codegen.ir.is_valid_ptx_symbol_loop0
  apply loop.spec_decr_nat
    (fun (s : Std.Usize × Bool) => bytes.val.length - s.1.val)
    (fun s => 1 ≤ s.1.val ∧ s.1.val ≤ bytes.val.length ∧
      (s.2 = true ↔ ∀ j, 1 ≤ j → j < s.1.val → isFollowByte (bytes.val[j]!).val))
  · rintro ⟨i, acc⟩ ⟨h1, hle, hinv⟩
    unfold codegen.ir.is_valid_ptx_symbol_loop0.body
    dsimp only at h1 hle hinv ⊢
    rcases acc with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, false_iff]
      intro hall
      have : true = false := (hinv.mpr (fun j hj1 hji => hall j hj1 (by omega))).symm
      cases this
    · simp only [↓reduceIte]
      split
      · rename_i hlt
        have hlt' : i.val < bytes.val.length := by simpa [Slice.len, Slice.length] using hlt
        step as ⟨b, hb⟩
        have hb_eq : b = bytes.val[i.val]! := by rw [hb, getElem!_pos bytes.val i.val hlt']
        simp only [core.num.U8.is_ascii_alphanumeric, bind_ok]
        have hok2_spec : (if decide ((48 ≤ b.val ∧ b.val ≤ 57) ∨ (65 ≤ b.val ∧ b.val ≤ 90) ∨
            (97 ≤ b.val ∧ b.val ≤ 122)) = true then ok true
            else if b = 95#u8 then ok true
            else if b = 36#u8 then ok true else ok false) ⦃ ok2 =>
            ok2 = true ↔ isFollowByte (bytes.val[i.val]!).val ⦄ := by
          rw [← hb_eq, isFollowByte]
          split_ifs <;> simp_all <;> scalar_tac
        apply WP.spec_bind hok2_spec
        intro ok2 hok2_iff
        step as ⟨i2, hi2⟩
        refine ⟨by omega, by omega, ?_, by omega⟩
        constructor
        · intro hok j hj1 hjlt
          by_cases heq : j = i.val
          · subst heq; exact hok2_iff.mp hok
          · exact (hinv.mp rfl) j hj1 (by omega)
        · intro hall
          exact hok2_iff.mpr (hall i.val h1 (by omega))
      · rename_i hge
        simp only [WP.spec_ok, true_iff]
        have heq : i.val = bytes.val.length := by
          have : bytes.val.length ≤ i.val := by simpa [Slice.len, Slice.length] using hge
          omega
        exact fun j hj1 hjlt => (hinv.mp rfl) j hj1 (by omega)
  · exact ⟨by decide, hpos, by dsimp only; simp only [true_iff]; intro j hj1 hjlt; scalar_tac⟩

/-- `is_valid_ptx_symbol` never panics and returns `true` iff `s`'s bytes satisfy the NVIDIA
PTX ISA §4.4 identifier grammar. -/
theorem is_valid_ptx_symbol_spec (s : Str) :
    codegen.ir.is_valid_ptx_symbol s ⦃ okb =>
      okb = true ↔ validPtxSymbolBytes s.val ⦄ := by
  unfold codegen.ir.is_valid_ptx_symbol
  have has_bytes : core.str.Str.as_bytes s ⦃ b => b = (s : Slice Std.U8) ⦄ := by
    unfold core.str.Str.as_bytes
    exact (WP.spec_ok ..).mpr rfl
  step with has_bytes as ⟨bytes, hbytes⟩
  have hs_val : s.val = bytes.val := by rw [hbytes]
  rw [hs_val]
  step with core.slice.Slice.is_empty_spec as ⟨empty, hempty⟩
  split
  · rename_i he
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff, validPtxSymbolBytes]
    intro ⟨hpos, _⟩
    have hnil : bytes.val = [] := by simpa [he] using hempty
    rw [hnil] at hpos; simp at hpos
  · rename_i hne
    have hpos : 0 < bytes.val.length := List.length_pos_of_ne_nil (by simpa [hne] using hempty)
    step as ⟨first, hfirst⟩
    have hfirst_eq : first = bytes.val[0]! := by
      rw [hfirst, getElem!_pos bytes.val 0 hpos]
    have halpha_fn : core.num.U8.is_ascii_alphabetic first ⦃ b =>
        b = decide ((65 ≤ first.val ∧ first.val ≤ 90) ∨ (97 ≤ first.val ∧ first.val ≤ 122)) ⦄ := by
      unfold core.num.U8.is_ascii_alphabetic
      exact (WP.spec_ok ..).mpr rfl
    step with halpha_fn as ⟨b1, hb1⟩
    have hloop_eq1 : codegen.ir.is_valid_ptx_symbol_loop1 bytes 1#usize true =
        codegen.ir.is_valid_ptx_symbol_loop0 bytes 1#usize true := rfl
    have hloop_eq2 : codegen.ir.is_valid_ptx_symbol_loop2 bytes 1#usize true =
        codegen.ir.is_valid_ptx_symbol_loop0 bytes 1#usize true := rfl
    have hloop_eq3 : codegen.ir.is_valid_ptx_symbol_loop3 bytes 1#usize true =
        codegen.ir.is_valid_ptx_symbol_loop0 bytes 1#usize true := rfl
    split
    · rename_i halpha
      apply WP.spec_mono (is_valid_ptx_symbol_loop0_spec bytes hpos)
      intro okb hiff
      rw [hiff, validPtxSymbolBytes]
      have hfirst_alpha : (65 ≤ (bytes.val[0]!).val ∧ (bytes.val[0]!).val ≤ 90) ∨
          (97 ≤ (bytes.val[0]!).val ∧ (bytes.val[0]!).val ≤ 122) := by
        rw [← hfirst_eq]; exact of_decide_eq_true (hb1 ▸ halpha)
      exact ⟨fun hf => ⟨hpos, Or.inl hfirst_alpha, hf⟩, fun ⟨_, _, hf⟩ => hf⟩
    · rename_i hnot_alpha
      have hna : ¬ ((65 ≤ (bytes.val[0]!).val ∧ (bytes.val[0]!).val ≤ 90) ∨
          (97 ≤ (bytes.val[0]!).val ∧ (bytes.val[0]!).val ≤ 122)) := by
        rw [← hfirst_eq]
        intro h
        exact hnot_alpha (hb1.trans (decide_eq_true h))
      split
      · rename_i h95
        split
        · rename_i h36
          split
          · rename_i h37
            simp only [WP.spec_ok, Bool.false_eq_true, false_iff, validPtxSymbolBytes]
            intro ⟨_, h0, _⟩
            rcases h0 with ha | ⟨hp, _⟩
            · exact hna ha
            · rw [← hfirst_eq] at hp; scalar_tac
          · rename_i h37
            split
            · rename_i hlen1
              simp only [WP.spec_ok, Bool.false_eq_true, false_iff, validPtxSymbolBytes]
              intro ⟨_, h0, _⟩
              rcases h0 with ha | ⟨_, hl⟩
              · exact hna ha
              · simp [Slice.len] at hlen1; omega
            · rename_i hlen1
              rw [hloop_eq1]
              apply WP.spec_mono (is_valid_ptx_symbol_loop0_spec bytes hpos)
              intro okb hiff
              rw [hiff, validPtxSymbolBytes]
              have hf37 : (bytes.val[0]!).val = 37 := by rw [← hfirst_eq]; scalar_tac
              have hl2 : bytes.val.length ≥ 2 := by simp [Slice.len] at hlen1; omega
              exact ⟨fun hf => ⟨hpos, Or.inr ⟨Or.inr (Or.inr hf37), hl2⟩, hf⟩, fun ⟨_, _, hf⟩ => hf⟩
        · rename_i h36
          split
          · rename_i hlen2
            simp only [WP.spec_ok, Bool.false_eq_true, false_iff, validPtxSymbolBytes]
            intro ⟨_, h0, _⟩
            rcases h0 with ha | ⟨_, hl⟩
            · exact hna ha
            · simp [Slice.len] at hlen2; omega
          · rename_i hlen2
            rw [hloop_eq2]
            apply WP.spec_mono (is_valid_ptx_symbol_loop0_spec bytes hpos)
            intro okb hiff
            rw [hiff, validPtxSymbolBytes]
            have hf36 : (bytes.val[0]!).val = 36 := by rw [← hfirst_eq]; scalar_tac
            have hl2 : bytes.val.length ≥ 2 := by simp [Slice.len] at hlen2; omega
            exact ⟨fun hf => ⟨hpos, Or.inr ⟨Or.inr (Or.inl hf36), hl2⟩, hf⟩, fun ⟨_, _, hf⟩ => hf⟩
      · rename_i h95
        split
        · rename_i hlen3
          simp only [WP.spec_ok, Bool.false_eq_true, false_iff, validPtxSymbolBytes]
          intro ⟨_, h0, _⟩
          rcases h0 with ha | ⟨_, hl⟩
          · exact hna ha
          · simp [Slice.len] at hlen3; omega
        · rename_i hlen3
          rw [hloop_eq3]
          apply WP.spec_mono (is_valid_ptx_symbol_loop0_spec bytes hpos)
          intro okb hiff
          rw [hiff, validPtxSymbolBytes]
          have hf95 : (bytes.val[0]!).val = 95 := by rw [← hfirst_eq]; scalar_tac
          have hl2 : bytes.val.length ≥ 2 := by simp [Slice.len] at hlen3; omega
          exact ⟨fun hf => ⟨hpos, Or.inr ⟨Or.inl hf95, hl2⟩, hf⟩, fun ⟨_, _, hf⟩ => hf⟩

end Rime.Ptx
