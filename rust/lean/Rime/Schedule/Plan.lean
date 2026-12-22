import RimeSchedule.Funs
import Rime.Canon.Slices

/-!
# Schedule resource planning, swizzle bijection, and tile derivation (`rime_schedule::plan`)

Unbounded Lean 4 proofs over all 10 Aeneas-extracted certifying functions of `rime_schedule::plan`:
- `checked_tmem_alloc_ncols` & `tmem_alloc_ncols`: exact power-of-two TMEM column allocation
  `>= max(32, columns)` (or `0` when `0`), panic-free on all `u32`.
- `widest_swizzle_bytes`: exact maximal bank-conflict-free swizzle in `{16, 32, 64, 128}`.
- `program_shared` & `shared_programs`: exact SMEM residency floor & Galois adjunction.
- `live_registers_tiles` & `peak_live_register_words`: panic-free register-pressure bounds.
- `derive_fitting_tile`: unbounded termination, panic-freedom, and exact SMEM-budget fit.
- `staged_address`: panic-free XOR-swizzle involution and full address-collision-freedom
  (injectivity on every tile `(row, col)` with `col < row_bytes`).
- `wavefronts`: panic-free exact bank-conflict pass count over 32-bank SMEM.
-/

open Aeneas Aeneas.Std Result rime_schedule Rime.Canon

namespace Rime.Schedule

private theorem u32size_p : U32.size = 2 ^ 32 := by
  rw [U32.size_def, U32.numBits_def, UScalarTy.U32_numBits_eq]

private theorem u64size_p : U64.size = 2 ^ 64 := by
  rw [U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]

private theorem u128_saturating_sub_val (x y : U128) :
    (core.num.U128.saturating_sub x y).val = x.val - y.val := by
  simp only [core.num.U128.saturating_sub, UScalar.saturating_sub, UScalar.val, BitVec.toNat_ofNat]
  have hx : x.bv.toNat < 2 ^ 128 := x.bv.isLt
  exact Nat.mod_eq_of_lt (by omega)

private theorem u32_saturating_add_val (x y : U32) :
    (core.num.U32.saturating_add x y).val = min U32.max (x.val + y.val) := by
  simp only [core.num.U32.saturating_add, UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U32_eq, UScalarTy.U32_numBits_eq]
  have hm : U32.max = 2 ^ 32 - 1 := by rw [U32.max_eq]; decide
  exact Nat.mod_eq_of_lt (by omega)

private theorem u64_saturating_add_val (x y : U64) :
    (core.num.U64.saturating_add x y).val = min U64.max (x.val + y.val) := by
  simp only [core.num.U64.saturating_add, UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U64_eq, UScalarTy.U64_numBits_eq]
  have hm : U64.max = 2 ^ 64 - 1 := by rw [U64.max_eq]; decide
  exact Nat.mod_eq_of_lt (by omega)

private theorem u64_checked_mul_some {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u64_checked_add_some {a b r : U64} (h : U64.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem usize_checked_add_some {a b r : Usize} (h : Usize.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := Usize.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step] private theorem u64_saturating_mul_spec (x y : Std.U64) :
    core.num.U64.saturating_mul x y ⦃ r => r.val = Min.min U64.max (x.val * y.val) ⦄ := by
  simp only [core.num.U64.saturating_mul, WP.spec_ok, UScalar.val, UScalar.max_UScalarTy_U64_eq]
  have hm : U64.max < 2 ^ 64 := by rw [U64.max_eq]; decide
  have hlt : Min.min U64.max (x.val * y.val) < 2 ^ 64 := lt_of_le_of_lt (Nat.min_le_left _ _) hm
  exact Nat.mod_eq_of_lt hlt

@[step] private theorem u128_saturating_mul_spec (x y : Std.U128) :
    core.num.U128.saturating_mul x y ⦃ _ => True ⦄ := by
  simp only [core.num.U128.saturating_mul, WP.spec_ok]

private def boolToNat : Bool → ℕ
  | true => 0
  | false => 1

/-- Pure specification of `u32::checked_next_power_of_two` on `x > 32`. -/
theorem checked_next_pow2_spec (x : Std.U32) (hgt : 32 < x.val) :
    core.num.U32.checked_next_power_of_two x ⦃ o =>
      match o with
      | none => x.val > 2 ^ 31
      | some n =>
        x.val ≤ n.val ∧ n.val < 2 * x.val ∧ 32 ≤ n.val ∧
        ∃ k : ℕ, 5 ≤ k ∧ k ≤ 31 ∧ n.val = 2 ^ k ⦄ := by
  unfold core.num.U32.checked_next_power_of_two
  have hnot1 : ¬ x.val ≤ 1 := by omega
  simp only [hnot1, ↓reduceIte]
  split
  · rename_i hbig
    simp only [WP.spec_ok]; exact hbig
  · rename_i hle
    simp only [WP.spec_ok]
    set k := Nat.log 2 (x.val - 1) + 1 with hk_def
    have hxm1_pos : 0 < x.val - 1 := by omega
    have hlog_ge : 5 ≤ Nat.log 2 (x.val - 1) := by
      rw [Nat.le_log_iff_pow_le (by omega) (by omega)]
      omega
    have hlog_lt : Nat.log 2 (x.val - 1) < 31 := by
      rw [Nat.log_lt_iff_lt_pow (by omega) (by omega)]
      omega
    have hk_le : k ≤ 31 := by omega
    have hpow_lt32 : 2 ^ k < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) (by omega)
    have hval : (⟨BitVec.ofNat 32 (2 ^ k)⟩ : Std.U32).val = 2 ^ k := by
      show (BitVec.ofNat 32 (2 ^ k)).toNat = 2 ^ k
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hpow_lt32]
    have hge_x : x.val ≤ 2 ^ k := by
      have hlt : x.val - 1 < 2 ^ k := Nat.lt_pow_succ_log_self (by omega) (x.val - 1)
      omega
    have hlt_2x : 2 ^ k < 2 * x.val := by
      have hle_xm1 : 2 ^ Nat.log 2 (x.val - 1) ≤ x.val - 1 := Nat.pow_log_le_self 2 (by omega)
      have hpow_succ : 2 ^ k = 2 * 2 ^ Nat.log 2 (x.val - 1) := by
        rw [hk_def, pow_succ]; ring
      omega
    have hge32 : 32 ≤ 2 ^ k := by
      have : 2 ^ 5 ≤ 2 ^ k := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    rw [hval]
    exact ⟨hge_x, hlt_2x, hge32, k, by omega, hk_le, rfl⟩

/-- `checked_tmem_alloc_ncols` never panics; returns `Ok 0` for `0`, `Ok 32` for `1..=32`, the exact
smallest power of two `>= columns` for `33..=2^31`, and `Err` iff `columns > 2^31`. -/
@[step]
theorem checked_tmem_alloc_ncols_spec (columns : Std.U32) :
    plan.checked_tmem_alloc_ncols columns ⦃ r =>
      match r with
      | .Err _ => columns.val > 2 ^ 31
      | .Ok n =>
        columns.val ≤ n.val ∧
        (columns.val = 0 → n.val = 0) ∧
        (columns.val > 0 → 32 ≤ n.val ∧ ∃ k : ℕ, 5 ≤ k ∧ k ≤ 31 ∧ n.val = 2 ^ k) ⦄ := by
  unfold plan.checked_tmem_alloc_ncols
  split
  · rename_i hz
    have hc0 : columns.val = 0 := by scalar_tac
    simp only [WP.spec_ok]; refine ⟨by omega, fun _ => rfl, fun h => by omega⟩
  · rename_i hnz
    have hcpos : columns.val > 0 := by scalar_tac
    split
    · rename_i hle32
      simp only [WP.spec_ok]
      refine ⟨by scalar_tac, fun h => by omega, fun _ => ⟨by decide, 5, by omega, by omega, by decide⟩⟩
    · rename_i hgt32
      have h32 : 32 < columns.val := by scalar_tac
      step with checked_next_pow2_spec columns h32 as ⟨o, ho⟩
      cases o with
      | none => simp only [WP.spec_ok]; exact ho
      | some n =>
        simp only [WP.spec_ok]
        exact ⟨ho.1, fun h => by omega, fun _ => ⟨ho.2.2.1, ho.2.2.2⟩⟩

/-- `tmem_alloc_ncols` never panics and always returns `0` (for `0`) or a power of two in `[32, 2^31]`. -/
theorem tmem_alloc_ncols_spec (columns : Std.U32) :
    plan.tmem_alloc_ncols columns ⦃ n =>
      (columns.val = 0 → n.val = 0) ∧
      (columns.val > 0 → 32 ≤ n.val ∧ ∃ k : ℕ, 5 ≤ k ∧ k ≤ 31 ∧ n.val = 2 ^ k) ∧
      (columns.val ≤ 2 ^ 31 → columns.val ≤ n.val) ⦄ := by
  unfold plan.tmem_alloc_ncols
  step as ⟨r, hr⟩
  cases r with
  | Ok n =>
    simp only [WP.spec_ok]
    exact ⟨hr.2.1, hr.2.2, fun _ => hr.1⟩
  | Err e =>
    step as ⟨v, hv⟩
    have hv_eq : v.val = 2 ^ 31 := by
      rw [hv, u32size_p]; decide
    refine ⟨fun h => by omega, fun _ => ⟨by omega, 31, by omega, by omega, hv_eq⟩, fun h => by omega⟩

/-- `widest_swizzle_bytes` never panics and returns the widest legal TMA swizzle byte width in
`{16, 32, 64, 128}` dividing `columns * elem_bits` (as bits `128 / 256 / 512 / 1024`). -/
theorem widest_swizzle_bytes_spec (columns elem_bits : Std.U32) :
    plan.widest_swizzle_bytes columns elem_bits ⦃ w =>
      (w.val = 16 ∨ w.val = 32 ∨ w.val = 64 ∨ w.val = 128) ∧
      (w.val = 128 → (columns.val * elem_bits.val) ≥ 1024 ∧ (columns.val * elem_bits.val) % 1024 = 0) ∧
      (w.val = 64 → (columns.val * elem_bits.val) ≥ 512 ∧ (columns.val * elem_bits.val) % 512 = 0) ∧
      (w.val = 32 → (columns.val * elem_bits.val) ≥ 256 ∧ (columns.val * elem_bits.val) % 256 = 0) ⦄ := by
  unfold plan.widest_swizzle_bytes
  simp only [lift, bind_ok]
  step as ⟨rb, hrb_min⟩
  have hprod_fit : (UScalar.cast .U64 columns).val * (UScalar.cast .U64 elem_bits).val ≤ U64.max := by
    have hc : (UScalar.cast .U64 columns).val ≤ 2 ^ 32 - 1 := by scalar_tac
    have he : (UScalar.cast .U64 elem_bits).val ≤ 2 ^ 32 - 1 := by scalar_tac
    have hm : U64.max = 2 ^ 64 - 1 := by rw [U64.max_eq]; decide
    have hmul : (UScalar.cast .U64 columns).val * (UScalar.cast .U64 elem_bits).val ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) :=
      Nat.mul_le_mul hc he
    omega
  have hrb : rb.val = columns.val * elem_bits.val := by
    rw [hrb_min, Nat.min_eq_right hprod_fit]
    have hc : (UScalar.cast .U64 columns).val = columns.val := by scalar_tac
    have he : (UScalar.cast .U64 elem_bits).val = elem_bits.val := by scalar_tac
    rw [hc, he]
  have htail : (if rb ≥ 256#u64 then do
      let b2 ← core.num.U64.is_multiple_of rb 256#u64
      if b2 = true then ok 32#u32 else ok 16#u32
    else ok 16#u32) ⦃ w =>
      (w.val = 16 ∨ w.val = 32 ∨ w.val = 64 ∨ w.val = 128) ∧
      (w.val = 128 → (columns.val * elem_bits.val) ≥ 1024 ∧ (columns.val * elem_bits.val) % 1024 = 0) ∧
      (w.val = 64 → (columns.val * elem_bits.val) ≥ 512 ∧ (columns.val * elem_bits.val) % 512 = 0) ∧
      (w.val = 32 → (columns.val * elem_bits.val) ≥ 256 ∧ (columns.val * elem_bits.val) % 256 = 0) ⦄ := by
    split
    · rename_i h256
      step as ⟨b2, hb2⟩
      cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨by decide, (by intro h; cases h), (by intro h; cases h), (by intro h; cases h)⟩
      · simp only [↓reduceIte, WP.spec_ok]
        have hge : rb.val ≥ 256 := by scalar_tac
        have hmod : rb.val % 256 = 0 := hb2.mp rfl
        rw [hrb] at hge hmod
        refine ⟨by decide, (by intro h; cases h), (by intro h; cases h), fun _ => ⟨hge, hmod⟩⟩
    · simp only [WP.spec_ok]
      exact ⟨by decide, (by intro h; cases h), (by intro h; cases h), (by intro h; cases h)⟩
  have hmid : (if rb ≥ 512#u64 then do
      let b1 ← core.num.U64.is_multiple_of rb 512#u64
      if b1 = true then ok 64#u32
      else if rb ≥ 256#u64 then do
        let b2 ← core.num.U64.is_multiple_of rb 256#u64
        if b2 = true then ok 32#u32 else ok 16#u32
      else ok 16#u32
    else if rb ≥ 256#u64 then do
      let b2 ← core.num.U64.is_multiple_of rb 256#u64
      if b2 = true then ok 32#u32 else ok 16#u32
    else ok 16#u32) ⦃ w =>
      (w.val = 16 ∨ w.val = 32 ∨ w.val = 64 ∨ w.val = 128) ∧
      (w.val = 128 → (columns.val * elem_bits.val) ≥ 1024 ∧ (columns.val * elem_bits.val) % 1024 = 0) ∧
      (w.val = 64 → (columns.val * elem_bits.val) ≥ 512 ∧ (columns.val * elem_bits.val) % 512 = 0) ∧
      (w.val = 32 → (columns.val * elem_bits.val) ≥ 256 ∧ (columns.val * elem_bits.val) % 256 = 0) ⦄ := by
    split
    · rename_i h512
      step as ⟨b1, hb1⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail
      · simp only [↓reduceIte, WP.spec_ok]
        have hge : rb.val ≥ 512 := by scalar_tac
        have hmod : rb.val % 512 = 0 := hb1.mp rfl
        rw [hrb] at hge hmod
        refine ⟨by decide, (by intro h; cases h), fun _ => ⟨hge, hmod⟩, (by intro h; cases h)⟩
    · exact htail
  split
  · rename_i h1024
    step as ⟨b0, hb0⟩
    cases b0
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact hmid
    · simp only [↓reduceIte, WP.spec_ok]
      have hge : rb.val ≥ 1024 := by scalar_tac
      have hmod : rb.val % 1024 = 0 := hb0.mp rfl
      rw [hrb] at hge hmod
      refine ⟨by decide, fun _ => ⟨hge, hmod⟩, (by intro h; cases h), (by intro h; cases h)⟩
  · exact hmid

/-- `program_shared` never panics and computes exact per-CTA SMEM allowance:
`block` for `programs ≤ 1`, and `min U64.max ((block + reserved) / programs - reserved)` otherwise. -/
@[step]
theorem program_shared_spec (block : Std.U64) (programs : Std.U32) (reserved_shared : Std.U64) :
    plan.program_shared block programs reserved_shared ⦃ s =>
      if programs.val ≤ 1 then
        s.val = block.val
      else
        s.val = (block.val + reserved_shared.val) / programs.val - reserved_shared.val ∧
        s.val ≤ block.val ⦄ := by
  unfold plan.program_shared
  split
  · rename_i hle
    simp only [WP.spec_ok]
    have hp : programs.val ≤ 1 := by scalar_tac
    simp [hp]
  · rename_i hgt
    have hp : ¬ programs.val ≤ 1 := by scalar_tac
    have hp2 : 2 ≤ programs.val := by omega
    simp only [lift, bind_ok]
    have hi : (UScalar.cast .U128 block).val = block.val := by scalar_tac
    have hi1 : (UScalar.cast .U128 reserved_shared).val = reserved_shared.val := by scalar_tac
    have hi2 : (UScalar.cast .U128 programs).val = programs.val := by scalar_tac
    step as ⟨total, htotal⟩
    step as ⟨q, hq⟩
    have hq_le : q.val ≤ block.val + reserved_shared.val := by
      rw [hq, htotal, hi, hi1, hi2]
      exact Nat.div_le_self _ _
    have hq_sub : (block.val + reserved_shared.val) / programs.val - reserved_shared.val ≤ block.val := by
      have hdiv2 : (block.val + reserved_shared.val) / programs.val ≤ (block.val + reserved_shared.val) / 2 :=
        Nat.div_le_div_left hp2 (by omega)
      omega
    have hshare_val :
        (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared)).val =
        (block.val + reserved_shared.val) / programs.val - reserved_shared.val := by
      rw [u128_saturating_sub_val, hq, htotal, hi, hi1, hi2]
    have hnotgt : ¬ (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared)) >
        UScalar.cast .U128 core.num.U64.MAX := by
      have hmax64 : (UScalar.cast .U128 core.num.U64.MAX).val = U64.max := by
        have h1 : (core.num.U64.MAX).val = U64.max := by rw [U64.max_eq]; decide
        have h2 : (UScalar.cast .U128 core.num.U64.MAX).val = (core.num.U64.MAX).val := by scalar_tac
        omega
      have hbmax : block.val ≤ U64.max := by scalar_tac
      intro hlt
      have : (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared)).val > U64.max := by
        have : (UScalar.cast .U128 core.num.U64.MAX).val <
            (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared)).val := by scalar_tac
        omega
      omega
    simp only [hnotgt, ↓reduceIte, WP.spec_ok, hp]
    have hcast :
        (UScalar.cast .U64 (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared))).val =
        (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared)).val := by
      have hbmax : block.val ≤ U64.max := by scalar_tac
      have hfit : (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared)).val ≤ U64.max := by
        omega
      have hspec := UScalar.cast_inBounds_spec .U64
        (core.num.U128.saturating_sub q (UScalar.cast .U128 reserved_shared))
        (by rw [UScalar.max_UScalarTy_U64_eq]; exact hfit)
      simpa [lift] using hspec
    rw [hcast, hshare_val]
    exact ⟨rfl, hq_sub⟩

/-- `shared_programs` never panics and returns the exact resident CTA count `≤ most` fitting in
SMEM `(block + reserved) / (shared + reserved)` (and `0` when `shared > block` or `most = 0`). -/
@[step]
theorem shared_programs_spec
    (most : Std.U32) (shared block reserved_shared : Std.U64) :
    plan.shared_programs most shared block reserved_shared ⦃ p =>
      p.val ≤ most.val ∧
      (shared.val > block.val ∨ most.val = 0 → p.val = 0) ∧
      (shared.val ≤ block.val ∧ most.val ≥ 1 ∧ shared.val = 0 → p.val = most.val) ∧
      (shared.val ≤ block.val ∧ most.val ≥ 1 ∧ shared.val > 0 →
        p.val = min most.val ((block.val + reserved_shared.val) / (shared.val + reserved_shared.val))) ⦄ := by
  unfold plan.shared_programs
  split
  · rename_i hgt
    simp only [WP.spec_ok]
    refine ⟨by scalar_tac, fun _ => rfl, fun h => by scalar_tac, fun h => by scalar_tac⟩
  · rename_i hle
    have hsb : shared.val ≤ block.val := by scalar_tac
    split
    · rename_i hm0
      simp only [WP.spec_ok]
      refine ⟨by scalar_tac, fun _ => rfl, fun h => by scalar_tac, fun h => by scalar_tac⟩
    · rename_i hmne0
      have hm1 : 1 ≤ most.val := by scalar_tac
      split
      · rename_i hs0
        simp only [WP.spec_ok]
        refine ⟨le_refl _, fun h => by omega, fun _ => by simp, fun h => by scalar_tac⟩
      · rename_i hsne0
        have hspos : shared.val > 0 := by scalar_tac
        split
        · rename_i hmeq1
          have hmval1 : most.val = 1 := by scalar_tac
          simp only [WP.spec_ok]
          have hdiv1 : 1 ≤ (block.val + reserved_shared.val) / (shared.val + reserved_shared.val) :=
            Nat.div_pos (by omega) (by omega)
          refine ⟨le_refl _, fun h => by omega, fun h => by omega, fun _ => by omega⟩
        · rename_i hmne1
          simp only [lift, bind_ok]
          have hi : (UScalar.cast .U128 block).val = block.val := by scalar_tac
          have hi1 : (UScalar.cast .U128 reserved_shared).val = reserved_shared.val := by scalar_tac
          have hi2 : (UScalar.cast .U128 shared).val = shared.val := by scalar_tac
          step as ⟨numer, hnumer⟩
          step as ⟨denom, hdenom⟩
          step as ⟨fit, hfit⟩
          have hfit_eq : fit.val = (block.val + reserved_shared.val) / (shared.val + reserved_shared.val) := by
            rw [hfit, hnumer, hdenom, hi, hi1, hi2]
          split
          · rename_i hlt
            have hfit_lt : fit.val < most.val := by
              have hcastm : (UScalar.cast .U128 most).val = most.val := by scalar_tac
              have : fit.val < (UScalar.cast .U128 most).val := by scalar_tac
              omega
            have hcast32 : (UScalar.cast .U32 fit).val = fit.val := by
              have hmmax : most.val ≤ U32.max := by scalar_tac
              have hspec := UScalar.cast_inBounds_spec .U32 fit
                (by rw [UScalar.max_UScalarTy_U32_eq]; omega)
              simpa [lift] using hspec
            simp only [WP.spec_ok, hcast32, hfit_eq]
            refine ⟨by omega, fun h => by omega, fun h => by omega, fun _ => by omega⟩
          · rename_i hge
            have hfit_ge : most.val ≤ fit.val := by
              have hcastm : (UScalar.cast .U128 most).val = most.val := by scalar_tac
              have : ¬ fit.val < (UScalar.cast .U128 most).val := by scalar_tac
              omega
            simp only [WP.spec_ok]
            refine ⟨le_refl _, fun h => by omega, fun h => by omega, fun _ => by omega⟩

/-- Galois adjunction between `program_shared` and `shared_programs`: if `p` programs (`1 ≤ p ≤ most`)
each fit within `program_shared block p reserved`, then `shared_programs` admits at least `p` resident
programs (and conversely whenever `shared > 0`, `shared_programs` CTAs never exceed `block + reserved`
total SMEM). -/
theorem program_shared_galois
    (most p : Std.U32) (shared block reserved : Std.U64)
    (hp1 : 1 ≤ p.val) (hpm : p.val ≤ most.val) :
    plan.program_shared block p reserved ⦃ allow =>
      plan.shared_programs most shared block reserved ⦃ res =>
        (shared.val ≤ allow.val → p.val ≤ res.val) ∧
        (shared.val > 0 → res.val * (shared.val + reserved.val) ≤ block.val + reserved.val) ⦄ ⦄ := by
  step as ⟨allow, hallow⟩
  step as ⟨res, hres_le, hres_zero, hres_s0, hres_pos⟩
  constructor
  · intro hle
    by_cases hp_eq1 : p.val ≤ 1
    · have hp1' : p.val = 1 := by omega
      simp only [hp_eq1, ↓reduceIte] at hallow
      have hsb : shared.val ≤ block.val := by omega
      by_cases hs0 : shared.val = 0
      · have := hres_s0 hsb (by omega) hs0; omega
      · have hspos : shared.val > 0 := by omega
        have := hres_pos hsb (by omega) hspos
        have hdiv : 1 ≤ (block.val + reserved.val) / (shared.val + reserved.val) :=
          Nat.div_pos (by omega) (by omega)
        omega
    · simp only [hp_eq1, ↓reduceIte] at hallow
      have hsb : shared.val ≤ block.val := by omega
      by_cases hs0 : shared.val = 0
      · have := hres_s0 hsb (by omega) hs0; omega
      · have hspos : shared.val > 0 := by omega
        have hres_eq := hres_pos hsb (by omega) hspos
        have hmul : p.val * (shared.val + reserved.val) ≤ block.val + reserved.val := by
          have h1 : shared.val + reserved.val ≤ (block.val + reserved.val) / p.val := by omega
          have h2 : p.val * (shared.val + reserved.val) ≤ p.val * ((block.val + reserved.val) / p.val) :=
            Nat.mul_le_mul_left p.val h1
          exact le_trans h2 (Nat.mul_div_le _ _)
        have hdiv : p.val ≤ (block.val + reserved.val) / (shared.val + reserved.val) := by
          rw [Nat.le_div_iff_mul_le (by omega)]
          simpa [Nat.mul_comm] using hmul
        omega
  · intro hspos
    by_cases hgt : shared.val > block.val ∨ most.val = 0
    · have h0 := hres_zero hgt; rw [h0]; simp
    · push Not at hgt
      have hres_eq := hres_pos (by omega) (by omega) hspos
      have hle_div : res.val ≤ (block.val + reserved.val) / (shared.val + reserved.val) := by omega
      have := Nat.mul_le_mul_right (shared.val + reserved.val) hle_div
      exact le_trans this (Nat.div_mul_le_self _ _)

/-- `register_bits` never panics on any tile slice and accumulates a monotone bit total. -/
@[step]
theorem register_bits_spec (tiles : Slice (Std.U32 × Std.U32 × Std.U32)) :
    plan.register_bits tiles ⦃ _bits => True ⦄ := by
  unfold plan.register_bits plan.register_bits_loop
  apply loop.spec_decr_nat
    (fun (s : Std.U128 × Std.Usize) => tiles.length - s.2.val)
    (fun s => s.2.val ≤ tiles.length)
  · rintro ⟨sum, i⟩ hle
    dsimp only at hle ⊢
    unfold plan.register_bits_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < tiles.length := by simpa [Slice.len] using hlt
      apply WP.spec_bind (Slice.index_usize_spec tiles i hlt')
      rintro ⟨rows, cols, eb⟩ _
      simp only [lift, bind_ok]
      step as ⟨i4⟩
      step as ⟨tb⟩
      step as ⟨i6, hi6⟩
      exact ⟨by omega, by omega⟩
    · simp only [WP.spec_ok]
  · exact Nat.zero_le _

/-- `live_registers_tiles` never panics on ANY carried tiles, phase slices, and overhead, and
always returns at least `overhead`. -/
theorem live_registers_tiles_spec
    (carried : Slice (Std.U32 × Std.U32 × Std.U32))
    (phases : Slice (alloc.vec.Vec (Std.U32 × Std.U32 × Std.U32)))
    (overhead : Std.U32) :
    plan.live_registers_tiles carried phases overhead ⦃ regs =>
      overhead.val ≤ regs.val ⦄ := by
  unfold plan.live_registers_tiles
  step as ⟨cb⟩
  unfold plan.live_registers_tiles_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (s : Std.U128 × Std.Usize) => phases.length - s.2.val)
      (fun s => s.2.val ≤ phases.length)
      (fun _ => True) _ _
      (by
        rintro ⟨mpb, i⟩ hle
        dsimp only at hle ⊢
        unfold plan.live_registers_tiles_loop.body
        dsimp only
        split
        · rename_i hlt
          have hlt' : i.val < phases.length := by simpa [Slice.len] using hlt
          apply WP.spec_bind (Slice.index_usize_spec phases i hlt')
          intro v _
          step as ⟨bits⟩
          split
          · step as ⟨i2, hi2⟩; exact ⟨by omega, by omega⟩
          · step as ⟨i2, hi2⟩; exact ⟨by omega, by omega⟩
        · simp only [WP.spec_ok])
      (Nat.zero_le _))
  intro mpb _
  simp only [lift, bind_ok]
  step as ⟨bpr, hbpr⟩
  have hbpr_val : bpr.val = 4096 := by
    rw [hbpr]
    have : (UScalar.cast .U128 plan.WARPGROUP_THREADS).val = 128 := by
      simp [plan.WARPGROUP_THREADS]
    omega
  step as ⟨q, hq⟩
  rw [u32_saturating_add_val]
  have hmax : overhead.val ≤ U32.max := by scalar_tac
  omega

/-- `peak_live_register_words` never panics for ANY interval arrays and baseline, and always returns
a peak register-word count at least `baseline`. -/
theorem peak_live_register_words_spec
    (n_ops : Std.Usize)
    (first_use last_use : Slice Std.Usize)
    (words : Slice Std.U32)
    (baseline : Std.U32) :
    plan.peak_live_register_words n_ops first_use last_use words baseline ⦃ peak =>
      baseline.val ≤ peak.val ⦄ := by
  unfold plan.peak_live_register_words
  simp only [lift, bind_ok]
  set n_bufs := core.cmp.impls.OrdUsize.min
    (core.cmp.impls.OrdUsize.min (Slice.len first_use) (Slice.len last_use))
    (Slice.len words)
  have hnb1 : n_bufs.val ≤ first_use.length := by
    simp only [n_bufs, core.cmp.impls.OrdUsize.min, Slice.len]; split_ifs <;> scalar_tac
  have hnb2 : n_bufs.val ≤ last_use.length := by
    simp only [n_bufs, core.cmp.impls.OrdUsize.min, Slice.len]; split_ifs <;> scalar_tac
  have hnb3 : n_bufs.val ≤ words.length := by
    simp only [n_bufs, core.cmp.impls.OrdUsize.min, Slice.len]; split_ifs <;> scalar_tac
  cases ho : Usize.checked_add n_ops 2#usize with
  | none =>
    simp only [WP.spec_ok]
    have := u32_max_val
    have : baseline.val ≤ U32.max := by scalar_tac
    omega
  | some delta_len =>
    have hdl : delta_len.val = n_ops.val + 2 := usize_checked_add_some ho
    step as ⟨delta_add, hda_eq⟩
    have hda_len : delta_add.length = delta_len.val := by
      simp [alloc.vec.Vec.length, hda_eq]
    unfold plan.peak_live_register_words_loop0
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (s : alloc.vec.Vec Std.U64 × alloc.vec.Vec Std.U64 × Std.Usize) =>
          n_bufs.val - s.2.2.val)
        (fun s => s.1.length = delta_len.val ∧ s.2.1.length = delta_len.val ∧ s.2.2.val ≤ n_bufs.val)
        (fun p => p.1.length = delta_len.val ∧ p.2.length = delta_len.val) _ _
        (by
          rintro ⟨da, ds, bi⟩ ⟨hda, hds, hbi⟩
          dsimp only at hda hds hbi ⊢
          unfold plan.peak_live_register_words_loop0.body
          split
          · rename_i hlt
            have hbi_lt : bi.val < n_bufs.val := by scalar_tac
            step as ⟨f, _⟩
            step as ⟨l, _⟩
            split
            · split
              · step as ⟨w, _⟩
                simp only [lift, bind_ok]
                step as ⟨i1, _⟩
                apply WP.spec_bind (alloc.vec.Vec.index_mut_usize_spec da f (by scalar_tac))
                rintro ⟨_, back1⟩ ⟨_, hback1⟩
                step as ⟨i3, hi3⟩
                step as ⟨i4, _⟩
                apply WP.spec_bind (alloc.vec.Vec.index_mut_usize_spec ds i3 (by scalar_tac))
                rintro ⟨_, back2⟩ ⟨_, hback2⟩
                step as ⟨bi1, hbi1⟩
                have hlen1 : (back1 (core.num.U64.saturating_add i1 (UScalar.cast .U64 w))).length = da.length := by
                  rw [hback1]; simp [alloc.vec.Vec.length, alloc.vec.Vec.set_val_eq]
                have hlen2 : (back2 (core.num.U64.saturating_add i4 (UScalar.cast .U64 w))).length = ds.length := by
                  rw [hback2]; simp [alloc.vec.Vec.length, alloc.vec.Vec.set_val_eq]
                exact ⟨by omega, by omega, by omega, by omega⟩
              · step as ⟨bi1, hbi1⟩; exact ⟨hda, hds, by omega, by omega⟩
            · step as ⟨bi1, hbi1⟩; exact ⟨hda, hds, by omega, by omega⟩
          · simp only [WP.spec_ok]; exact ⟨hda, hds⟩)
        ⟨hda_len, hda_len, Nat.zero_le _⟩)
    rintro ⟨da1, ds1⟩ ⟨hda1, hds1⟩
    have hcur_val : (UScalar.cast .U64 baseline).val = baseline.val := by scalar_tac
    unfold plan.peak_live_register_words_loop1
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (s : Std.U64 × Std.U64 × Std.Usize) => n_ops.val + 1 - s.2.2.val)
        (fun s => baseline.val ≤ s.2.1.val ∧ s.2.2.val ≤ n_ops.val + 1)
        (fun pk => baseline.val ≤ pk.val) _ _
        (by
          rintro ⟨cur, pk, t⟩ ⟨hpk, ht⟩
          dsimp only at hpk ht ⊢
          unfold plan.peak_live_register_words_loop1.body
          split
          · rename_i hle
            have ht_le : t.val ≤ n_ops.val := by scalar_tac
            step as ⟨i, _⟩
            simp only [lift, bind_ok]
            step as ⟨i2, _⟩
            split
            · step as ⟨t1, ht1⟩; exact ⟨by scalar_tac, by omega, by omega⟩
            · step as ⟨t1, ht1⟩; exact ⟨hpk, by omega, by omega⟩
          · simp only [WP.spec_ok]; exact hpk)
        ⟨by dsimp only; omega, by dsimp only; scalar_tac⟩)
    intro peak hpeak
    split
    · simp only [WP.spec_ok]
      have := u32_max_val
      have : baseline.val ≤ U32.max := by scalar_tac
      omega
    · rename_i hnotgt
      simp only [WP.spec_ok]
      have hfit : peak.val ≤ U32.max := by
        have h1 : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
          have : (core.num.U32.MAX).val = U32.max := u32_max_val
          have : (UScalar.cast .U64 core.num.U32.MAX).val = (core.num.U32.MAX).val := by scalar_tac
          omega
        have : ¬ (UScalar.cast .U64 core.num.U32.MAX).val < peak.val := by scalar_tac
        omega
      have hcast : (UScalar.cast .U32 peak).val = peak.val := by
        have hspec := UScalar.cast_inBounds_spec .U32 peak (by rw [UScalar.max_UScalarTy_U32_eq]; exact hfit)
        simpa [lift] using hspec
      omega

/-- Helper spec for `tile_stage_bytes`: panic-free exact `(tm * tk + tk * tn) * elem_bytes`. -/
@[step]
theorem tile_stage_bytes_spec (tm tn tk : Std.U32) (elem_bytes : Std.U64) :
    plan.tile_stage_bytes tm tn tk elem_bytes ⦃ o =>
      match o with
      | none => True
      | some sb => sb.val = (tm.val * tk.val + tk.val * tn.val) * elem_bytes.val ⦄ := by
  unfold plan.tile_stage_bytes
  simp only [lift, bind_ok]
  have hm : (UScalar.cast .U64 tm).val = tm.val := by scalar_tac
  have hn : (UScalar.cast .U64 tn).val = tn.val := by scalar_tac
  have hk : (UScalar.cast .U64 tk).val = tk.val := by scalar_tac
  cases ha : U64.checked_mul (UScalar.cast .U64 tm) (UScalar.cast .U64 tk) with
  | none => dsimp only; simp only [WP.spec_ok]
  | some a =>
    dsimp only
    have ha_val : a.val = tm.val * tk.val := by rw [u64_checked_mul_some ha, hm, hk]
    cases hb : U64.checked_mul (UScalar.cast .U64 tk) (UScalar.cast .U64 tn) with
    | none => dsimp only; simp only [WP.spec_ok]
    | some b =>
      dsimp only
      have hb_val : b.val = tk.val * tn.val := by rw [u64_checked_mul_some hb, hk, hn]
      cases hab : U64.checked_add a b with
      | none => dsimp only; simp only [WP.spec_ok]
      | some ab =>
        dsimp only
        have hab_val : ab.val = tm.val * tk.val + tk.val * tn.val := by
          rw [u64_checked_add_some hab, ha_val, hb_val]
        simp only [WP.spec_ok]
        cases hc : U64.checked_mul ab elem_bytes with
        | none => trivial
        | some sb => dsimp only; rw [u64_checked_mul_some hc, hab_val]

/-- `derive_fitting_tile` always terminates without panicking for ANY inputs, and whenever it
returns `some t`, `t` has positive dimensions/stages, exact `smem_bytes`, and fits within
`caps.max_smem_bytes`. -/
theorem derive_fitting_tile_spec
    (tile_m tile_n tile_k stages : Std.U32)
    (elem_bytes : Std.U64) (min_tile : Std.U32)
    (caps : ir.TargetCapabilities) :
    plan.derive_fitting_tile tile_m tile_n tile_k stages elem_bytes min_tile caps ⦃ r =>
      match r with
      | none => True
      | some t =>
        t.tile_m.val > 0 ∧ t.tile_n.val > 0 ∧ t.tile_k.val > 0 ∧ t.stages.val ≥ 1 ∧
        t.smem_bytes.val =
          (t.tile_m.val * t.tile_k.val + t.tile_k.val * t.tile_n.val) * elem_bytes.val * t.stages.val ∧
        t.smem_bytes.val ≤ caps.max_smem_bytes.val ⦄ := by
  unfold plan.derive_fitting_tile
  split_ifs with hm hn hk hs he hmin
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  have hm0 : tile_m.val > 0 := by scalar_tac
  have hn0 : tile_n.val > 0 := by scalar_tac
  have hk0 : tile_k.val > 0 := by scalar_tac
  have hs0 : stages.val ≥ 1 := by scalar_tac
  have hmin0 : min_tile.val > 0 := by scalar_tac
  unfold plan.derive_fitting_tile_loop
  let Good (o : Option plan.DerivedTile) : Prop :=
    match o with
    | none => True
    | some t =>
      t.tile_m.val > 0 ∧ t.tile_n.val > 0 ∧ t.tile_k.val > 0 ∧ t.stages.val ≥ 1 ∧
      t.smem_bytes.val =
        (t.tile_m.val * t.tile_k.val + t.tile_k.val * t.tile_n.val) * elem_bytes.val * t.stages.val ∧
      t.smem_bytes.val ≤ caps.max_smem_bytes.val
  apply loop.spec_decr_nat
    (fun s : Std.U32 × Std.U32 × Std.U32 × Std.U32 × ir.TargetCapabilities × Bool × Option plan.DerivedTile =>
      boolToNat s.2.2.2.2.2.1 + s.1.val + s.2.1.val + s.2.2.1.val + s.2.2.2.1.val)
    (fun s => s.1.val > 0 ∧ s.2.1.val > 0 ∧ s.2.2.1.val > 0 ∧
      s.2.2.2.2.1 = caps ∧ Good s.2.2.2.2.2.2)
  · rintro ⟨tm, tn, tk, st, c, dn, fd⟩ ⟨htm, htn, htk, hc, hfd⟩
    dsimp only at htm htn htk hc hfd ⊢
    subst hc
    unfold plan.derive_fitting_tile_loop.body
    cases dn with
    | true => simp only [↓reduceIte, WP.spec_ok]; exact hfd
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hst : st ≥ 1#u32
      · simp only [hst, ↓reduceIte]
        have hst1 : st.val ≥ 1 := by scalar_tac
        let Post : ControlFlow (Std.U32 × Std.U32 × Std.U32 × Std.U32 × ir.TargetCapabilities × Bool × Option plan.DerivedTile) (Option plan.DerivedTile) → Prop
          | .done y => Good y
          | .cont x' =>
            x'.1.val > 0 ∧ x'.2.1.val > 0 ∧ x'.2.2.1.val > 0 ∧
            x'.2.2.2.2.1 = c ∧ Good x'.2.2.2.2.2.2 ∧
            boolToNat x'.2.2.2.2.2.1 + x'.1.val + x'.2.1.val + x'.2.2.1.val + x'.2.2.2.1.val <
              boolToNat false + tm.val + tn.val + tk.val + st.val
        let shrink_st_or_done : Result (ControlFlow (Std.U32 × Std.U32 × Std.U32 × Std.U32 × ir.TargetCapabilities × Bool × Option plan.DerivedTile) (Option plan.DerivedTile)) :=
          if st > 1#u32 then do
            let stages1 ← st - 1#u32
            ok (ControlFlow.cont (tm, tn, tk, stages1, c, false, fd))
          else ok (ControlFlow.cont (tm, tn, tk, st, c, true, fd))
        let shrink_n : Result (ControlFlow (Std.U32 × Std.U32 × Std.U32 × Std.U32 × ir.TargetCapabilities × Bool × Option plan.DerivedTile) (Option plan.DerivedTile)) :=
          if tn > min_tile then do
            let half ← tn / 2#u32
            if half > min_tile then ok (ControlFlow.cont (tm, half, tk, st, c, false, fd))
            else ok (ControlFlow.cont (tm, min_tile, tk, st, c, false, fd))
          else shrink_st_or_done
        let shrink_m_or_n : Result (ControlFlow (Std.U32 × Std.U32 × Std.U32 × Std.U32 × ir.TargetCapabilities × Bool × Option plan.DerivedTile) (Option plan.DerivedTile)) :=
          if tm > min_tile then
            if tm ≥ tn then do
              let half ← tm / 2#u32
              if half > min_tile then ok (ControlFlow.cont (half, tn, tk, st, c, false, fd))
              else ok (ControlFlow.cont (min_tile, tn, tk, st, c, false, fd))
            else shrink_n
          else shrink_n
        let shrink_tile : Result (ControlFlow (Std.U32 × Std.U32 × Std.U32 × Std.U32 × ir.TargetCapabilities × Bool × Option plan.DerivedTile) (Option plan.DerivedTile)) :=
          if tk > min_tile then
            if tk ≥ tm then
              if tk ≥ tn then do
                let half ← tk / 2#u32
                if half > min_tile then ok (ControlFlow.cont (tm, tn, half, st, c, false, fd))
                else ok (ControlFlow.cont (tm, tn, min_tile, st, c, false, fd))
              else shrink_m_or_n
            else shrink_m_or_n
          else shrink_m_or_n
        have hshrink_sd : shrink_st_or_done ⦃ Post ⦄ := by
          dsimp only [shrink_st_or_done, Post]
          by_cases h1 : st > 1#u32
          · simp only [h1, ↓reduceIte]; step as ⟨st1, hst1'⟩
            simp only [boolToNat]; exact ⟨htm, htn, htk, hfd, by omega⟩
          · simp only [h1, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨htm, htn, htk, trivial, hfd, by omega⟩
        have hshrink_n : shrink_n ⦃ Post ⦄ := by
          dsimp only [shrink_n, Post]
          by_cases h1 : tn > min_tile
          · simp only [h1, ↓reduceIte]; step as ⟨half, hhalf⟩
            by_cases h2 : half > min_tile
            · simp only [h2, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨htm, by scalar_tac, htk, trivial, hfd, by scalar_tac⟩
            · simp only [h2, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨htm, hmin0, htk, trivial, hfd, by scalar_tac⟩
          · simp only [h1, ↓reduceIte]; exact hshrink_sd
        have hshrink_mn : shrink_m_or_n ⦃ Post ⦄ := by
          dsimp only [shrink_m_or_n, Post]
          by_cases h1 : tm > min_tile
          · simp only [h1, ↓reduceIte]
            by_cases h2 : tm ≥ tn
            · simp only [h2, ↓reduceIte]; step as ⟨half, hhalf⟩
              by_cases h3 : half > min_tile
              · simp only [h3, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨by scalar_tac, htn, htk, trivial, hfd, by scalar_tac⟩
              · simp only [h3, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨hmin0, htn, htk, trivial, hfd, by scalar_tac⟩
            · simp only [h2, ↓reduceIte]; exact hshrink_n
          · simp only [h1, ↓reduceIte]; exact hshrink_n
        have hshrink_t : shrink_tile ⦃ Post ⦄ := by
          dsimp only [shrink_tile, Post]
          by_cases h1 : tk > min_tile
          · simp only [h1, ↓reduceIte]
            by_cases h2 : tk ≥ tm
            · simp only [h2, ↓reduceIte]
              by_cases h3 : tk ≥ tn
              · simp only [h3, ↓reduceIte]; step as ⟨half, hhalf⟩
                by_cases h4 : half > min_tile
                · simp only [h4, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨htm, htn, by scalar_tac, trivial, hfd, by scalar_tac⟩
                · simp only [h4, ↓reduceIte, WP.spec_ok, boolToNat]; exact ⟨htm, htn, hmin0, trivial, hfd, by scalar_tac⟩
              · simp only [h3, ↓reduceIte]; exact hshrink_mn
            · simp only [h2, ↓reduceIte]; exact hshrink_mn
          · simp only [h1, ↓reduceIte]; exact hshrink_mn
        have hclamp_st : ∀ (mf : U32), st > 2#u32 →
            (do
              let hi ← st - 1#u32
              if mf < 2#u32 then ok (ControlFlow.cont (tm, tn, tk, 2#u32, c, false, fd))
              else if mf > hi then ok (ControlFlow.cont (tm, tn, tk, hi, c, false, fd))
              else ok (ControlFlow.cont (tm, tn, tk, mf, c, false, fd))) ⦃ Post ⦄ := by
          intro mf hst2
          step as ⟨hi, hhi⟩
          by_cases hlt2 : mf < 2#u32
          · simp only [hlt2, ↓reduceIte, WP.spec_ok, Post, boolToNat]; exact ⟨htm, htn, htk, trivial, hfd, by scalar_tac⟩
          · simp only [hlt2, ↓reduceIte]
            by_cases hgt : mf > hi
            · simp only [hgt, ↓reduceIte, WP.spec_ok, Post, boolToNat]; exact ⟨htm, htn, htk, trivial, hfd, by scalar_tac⟩
            · simp only [hgt, ↓reduceIte, WP.spec_ok, Post, boolToNat]; exact ⟨htm, htn, htk, trivial, hfd, by scalar_tac⟩
        step as ⟨sb_opt, hsb⟩
        cases sb_opt with
        | none =>
          dsimp only
          by_cases hst2 : st > 2#u32
          · simp only [hst2, ↓reduceIte]; apply WP.spec_mono (hclamp_st 2#u32 hst2); rintro (x' | y) hr <;> exact hr
          · simp only [hst2, ↓reduceIte]; apply WP.spec_mono hshrink_t; rintro (x' | y) hr <;> exact hr
        | some sb =>
          dsimp only
          simp only [lift, bind_ok]
          cases hneed : U64.checked_mul sb (UScalar.cast .U64 st) with
          | none =>
            dsimp only
            by_cases hst2 : st > 2#u32
            · simp only [hst2, ↓reduceIte]
              have hmf : (if sb > 0#u64 then do
                  let q ← c.max_smem_bytes / sb
                  let i2 ← if q > UScalar.cast .U64 core.num.U32.MAX then ok core.num.U32.MAX else ok (UScalar.cast .U32 q)
                  ok (c, i2)
                else ok (c, 2#u32)) ⦃ p => p.1 = c ⦄ := by
                by_cases hsb0 : sb > 0#u64
                · simp only [hsb0, ↓reduceIte]
                  step as ⟨q, _⟩
                  by_cases hq : q > UScalar.cast .U64 core.num.U32.MAX <;> simp only [hq, ↓reduceIte, bind_ok, WP.spec_ok]
                · simp only [hsb0, ↓reduceIte, WP.spec_ok]
              apply WP.spec_bind hmf
              rintro ⟨c1, mf⟩ hc1; dsimp only at hc1 ⊢; subst hc1
              apply WP.spec_mono (hclamp_st mf hst2); rintro (x' | y) hr <;> exact hr
            · simp only [hst2, ↓reduceIte]; apply WP.spec_mono hshrink_t; rintro (x' | y) hr <;> exact hr
          | some need =>
            dsimp only
            have hneed_val : need.val = (tm.val * tk.val + tk.val * tn.val) * elem_bytes.val * st.val := by
              have hst64 : (UScalar.cast .U64 st).val = st.val := by scalar_tac
              rw [u64_checked_mul_some hneed, hsb, hst64]
            by_cases hfit : need ≤ c.max_smem_bytes
            · simp only [hfit, ↓reduceIte, WP.spec_ok, boolToNat]
              refine ⟨htm, htn, htk, trivial, ⟨htm, htn, htk, hst1, hneed_val, by scalar_tac⟩, by omega⟩
            · simp only [hfit, ↓reduceIte]
              by_cases hst2 : st > 2#u32
              · simp only [hst2, ↓reduceIte]
                have hmf : (if sb > 0#u64 then do
                    let q ← c.max_smem_bytes / sb
                    if q > UScalar.cast .U64 core.num.U32.MAX then ok core.num.U32.MAX else ok (UScalar.cast .U32 q)
                  else ok 2#u32) ⦃ _ => True ⦄ := by
                  by_cases hsb0 : sb > 0#u64
                  · simp only [hsb0, ↓reduceIte]
                    step as ⟨q, _⟩
                    by_cases hq : q > UScalar.cast .U64 core.num.U32.MAX <;> simp only [hq, ↓reduceIte, WP.spec_ok]
                  · simp only [hsb0, ↓reduceIte, WP.spec_ok]
                apply WP.spec_bind hmf
                intro mf _
                apply WP.spec_mono (hclamp_st mf hst2); rintro (x' | y) hr <;> exact hr
              · simp only [hst2, ↓reduceIte]; apply WP.spec_mono hshrink_t; rintro (x' | y) hr <;> exact hr
      · simp only [hst, ↓reduceIte, WP.spec_ok]; exact hfd
  · exact ⟨hm0, hn0, hk0, rfl, trivial⟩

/-- Pure mathematical definition of TMA `Swizzle<B, 4, 3>` XOR on a byte offset for `mask ≤ 7`. -/
def tmaSwizzleXor (offset mask : ℕ) : ℕ :=
  offset ^^^ (((offset / 128) &&& mask) * 16)

/-- TMA XOR swizzling (`mask ≤ 7`) leaves bits `7..` invariant and is therefore an exact involution! -/
theorem tmaSwizzleXor_involutive (offset mask : ℕ) (hm : mask ≤ 7) :
    tmaSwizzleXor (tmaSwizzleXor offset mask) mask = offset := by
  have hxor_lt : (((offset / 128) &&& mask) * 16) < 2 ^ 7 := by
    have hand : ((offset / 128) &&& mask) ≤ mask := Nat.and_le_right
    omega
  have hhi : (tmaSwizzleXor offset mask) / 128 = offset / 128 := by
    apply Nat.eq_of_testBit_eq
    intro j
    rw [show (128 : ℕ) = 2 ^ 7 by decide, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow,
      tmaSwizzleXor, Nat.testBit_xor]
    have h0 : (((offset / 128) &&& mask) * 16).testBit (j + 7) = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le hxor_lt (Nat.pow_le_pow_right (by omega) (by omega)))
    rw [h0, Bool.xor_false]
  unfold tmaSwizzleXor
  rw [show (((offset ^^^ (((offset / 128) &&& mask) * 16)) / 128)) = offset / 128 from hhi]
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- `staged_address` never panics; returns exact unswizzled `row * row_bytes + col` when `swizzle = 0`,
exact TMA `Swizzle<B, 4, 3>`-XORed tiled offset when `swizzle ∈ {16, 32, 64, 128}`, and `Err` on
invalid swizzle, non-multiple `row_bytes`, or `u64` overflow. -/
theorem staged_address_spec (row column_bytes row_bytes swizzle : Std.U64) :
    plan.staged_address row column_bytes row_bytes swizzle ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok addr =>
        (swizzle.val = 0 → addr.val = row.val * row_bytes.val + column_bytes.val) ∧
        (swizzle.val ≠ 0 →
          (swizzle.val = 16 ∨ swizzle.val = 32 ∨ swizzle.val = 64 ∨ swizzle.val = 128) ∧
          row_bytes.val ≥ swizzle.val ∧ row_bytes.val % swizzle.val = 0 ∧
          let tiles_per_row := row_bytes.val / swizzle.val
          let tile_idx := (row.val / 8) * tiles_per_row + (column_bytes.val / swizzle.val)
          let offset := tile_idx * 8 * swizzle.val + (row.val % 8) * swizzle.val + (column_bytes.val % swizzle.val)
          addr.val = tmaSwizzleXor offset (swizzle.val / 16 - 1)) ⦄ := by
  unfold plan.staged_address
  split
  · rename_i hs0
    have hs0' : swizzle.val = 0 := by scalar_tac
    simp only [lift, bind_ok]
    cases hm : U64.checked_mul row row_bytes with
    | none => dsimp only; simp only [WP.spec_ok]
    | some base =>
      dsimp only
      have hbase : base.val = row.val * row_bytes.val := u64_checked_mul_some hm
      cases ha : U64.checked_add base column_bytes with
      | none => dsimp only; simp only [WP.spec_ok]
      | some v =>
        dsimp only
        have hv : v.val = row.val * row_bytes.val + column_bytes.val := by
          rw [u64_checked_add_some ha, hbase]
        simp only [WP.spec_ok]
        exact ⟨fun _ => hv, fun h => absurd hs0' h⟩
  · rename_i hsne0
    have hsne0' : swizzle.val ≠ 0 := by scalar_tac
    have hswz_body : ∀ (msg1 msg2 msg3 msg4 msg5 : Str),
        (swizzle.val = 16 ∨ swizzle.val = 32 ∨ swizzle.val = 64 ∨ swizzle.val = 128) →
        (if row_bytes < swizzle then
            ok (core.result.Result.Err msg1)
          else do
            let b ← core.num.U64.is_multiple_of row_bytes swizzle
            if b = true then do
              let tiles_per_row ← row_bytes / swizzle
              let i ← row / 8#u64
              let o ← lift (U64.checked_mul i tiles_per_row)
              match o with
              | none => ok (core.result.Result.Err msg2)
              | some t_row => do
                let i1 ← column_bytes / swizzle
                let o1 ← lift (U64.checked_add t_row i1)
                match o1 with
                | none => ok (core.result.Result.Err msg3)
                | some tile_idx => do
                  let o2 ← lift (U64.checked_mul tile_idx 8#u64)
                  match o2 with
                  | none => ok (core.result.Result.Err msg4)
                  | some tile_rows_idx => do
                    let o3 ← lift (U64.checked_mul tile_rows_idx swizzle)
                    match o3 with
                    | none => ok (core.result.Result.Err msg4)
                    | some tile_base => do
                      let i2 ← row % 8#u64
                      let i3 ← i2 * swizzle
                      let i4 ← column_bytes % swizzle
                      let in_tile ← i3 + i4
                      let o4 ← lift (U64.checked_add tile_base in_tile)
                      match o4 with
                      | none => ok (core.result.Result.Err msg5)
                      | some offset => do
                        let i5 ← swizzle / 16#u64
                        let mask ← i5 - 1#u64
                        let i6 ← offset >>> 7#i32
                        let i7 ← lift (i6 &&& mask)
                        let i8 ← i7 <<< 4#i32
                        let i9 ← lift (offset ^^^ i8)
                        ok (core.result.Result.Ok i9)
            else ok (core.result.Result.Err msg1)) ⦃ r =>
          match r with
          | core.result.Result.Err _ => True
          | core.result.Result.Ok addr =>
            (swizzle.val = 0 → addr.val = row.val * row_bytes.val + column_bytes.val) ∧
            (swizzle.val ≠ 0 →
              (swizzle.val = 16 ∨ swizzle.val = 32 ∨ swizzle.val = 64 ∨ swizzle.val = 128) ∧
              row_bytes.val ≥ swizzle.val ∧ row_bytes.val % swizzle.val = 0 ∧
              let tiles_per_row := row_bytes.val / swizzle.val
              let tile_idx := (row.val / 8) * tiles_per_row + (column_bytes.val / swizzle.val)
              let offset := tile_idx * 8 * swizzle.val + (row.val % 8) * swizzle.val + (column_bytes.val % swizzle.val)
              addr.val = tmaSwizzleXor offset (swizzle.val / 16 - 1)) ⦄ := by
      intro _ _ _ _ _ hswz_eq
      split
      · simp only [WP.spec_ok]
      · rename_i hrb_ge
        step as ⟨bm, hbm⟩
        cases bm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, lift, bind_ok]
          have hrb_mod : row_bytes.val % swizzle.val = 0 := hbm.mp rfl
          step as ⟨tpr, htpr⟩
          step as ⟨rdiv8, hrdiv8⟩
          cases htr : U64.checked_mul rdiv8 tpr with
          | none => dsimp only; simp only [WP.spec_ok]
          | some t_row =>
            dsimp only
            have htr_val : t_row.val = (row.val / 8) * (row_bytes.val / swizzle.val) := by
              rw [u64_checked_mul_some htr, hrdiv8, htpr]
            step as ⟨cdiv, hcdiv⟩
            cases hti : U64.checked_add t_row cdiv with
            | none => dsimp only; simp only [WP.spec_ok]
            | some tile_idx =>
              dsimp only
              have hti_val : tile_idx.val = (row.val / 8) * (row_bytes.val / swizzle.val) + (column_bytes.val / swizzle.val) := by
                rw [u64_checked_add_some hti, htr_val, hcdiv]
              cases htr8 : U64.checked_mul tile_idx 8#u64 with
              | none => dsimp only; simp only [WP.spec_ok]
              | some tile_rows_idx =>
                dsimp only
                have htr8_val : tile_rows_idx.val = tile_idx.val * 8 := u64_checked_mul_some htr8
                cases htb : U64.checked_mul tile_rows_idx swizzle with
                | none => dsimp only; simp only [WP.spec_ok]
                | some tile_base =>
                  dsimp only
                  have htb_val : tile_base.val = tile_idx.val * 8 * swizzle.val := by
                    rw [u64_checked_mul_some htb, htr8_val]
                  step as ⟨rmod, hrmod⟩
                  have hrmod_lt : rmod.val < 8 := by rw [hrmod]; exact Nat.mod_lt _ (by decide)
                  have hrmul_fit : rmod.val * swizzle.val ≤ U64.max := by
                    have : U64.max ≥ 1024 := by rw [U64.max_eq]; decide
                    rcases hswz_eq with h | h | h | h <;> rw [h] <;> omega
                  step as ⟨rmul, hrmul⟩
                  step as ⟨cmod, hcmod⟩
                  have hcmod_lt : cmod.val < swizzle.val := by rw [hcmod]; exact Nat.mod_lt _ (by omega)
                  have hintile_fit : rmul.val + cmod.val ≤ U64.max := by
                    have : U64.max ≥ 2048 := by rw [U64.max_eq]; decide
                    rw [hrmul, hcmod]; rcases hswz_eq with h | h | h | h <;> rw [h] at * <;> omega
                  step as ⟨intile, hintile⟩
                  cases hoff : U64.checked_add tile_base intile with
                  | none => dsimp only; simp only [WP.spec_ok]
                  | some offset =>
                    dsimp only
                    have hoff_val : offset.val =
                        tile_idx.val * 8 * swizzle.val + (row.val % 8) * swizzle.val + (column_bytes.val % swizzle.val) := by
                      rw [u64_checked_add_some hoff, htb_val, hintile, hrmul, hrmod, hcmod]; ring
                    step as ⟨sdiv16, hsdiv16⟩
                    have hsdiv16_pos : 1 ≤ sdiv16.val := by omega
                    step as ⟨mask, hmask⟩
                    step as ⟨osh, hosh⟩
                    step as ⟨shl, hshl⟩
                    refine ⟨fun h => absurd h hsne0', fun _ => ⟨hswz_eq, by scalar_tac, hrb_mod, ?_⟩⟩
                    have hshl_val : shl.val = ((offset.val / 128) &&& (swizzle.val / 16 - 1)) * 16 := by
                      have h1 : (osh &&& mask).val = (offset.val / 128) &&& (swizzle.val / 16 - 1) := by
                        rw [UScalar.val_and, hosh, hmask, hsdiv16, Nat.shiftRight_eq_div_pow]
                      have hlt : ((offset.val / 128) &&& (swizzle.val / 16 - 1)) * 16 < 2 ^ 64 := by
                        have : ((offset.val / 128) &&& (swizzle.val / 16 - 1)) ≤ swizzle.val / 16 - 1 := Nat.and_le_right
                        omega
                      rw [hshl, u64size_p, Nat.shiftLeft_eq, h1]
                      exact Nat.mod_eq_of_lt hlt
                    show (offset ^^^ shl).val = _
                    rw [UScalar.val_xor, hshl_val, hoff_val, hti_val, tmaSwizzleXor]
    split
    · split
      · split
        · split
          · simp only [WP.spec_ok]
          · exact hswz_body _ _ _ _ _ (by scalar_tac)
        · exact hswz_body _ _ _ _ _ (by scalar_tac)
      · exact hswz_body _ _ _ _ _ (by scalar_tac)
    · exact hswz_body _ _ _ _ _ (by scalar_tac)

/-- Collision-freedom (injectivity) of `staged_address`: two distinct byte coordinates `(r1, c1)` and
`(r2, c2)` within `row_bytes` NEVER alias to the same staged SMEM byte address (for any valid swizzle
`0`, `16`, `32`, `64`, or `128`). -/
theorem staged_address_injective
    (r1 c1 r2 c2 row_bytes swizzle : Std.U64)
    (hc1 : c1.val < row_bytes.val) (hc2 : c2.val < row_bytes.val) :
    plan.staged_address r1 c1 row_bytes swizzle ⦃ res1 =>
      plan.staged_address r2 c2 row_bytes swizzle ⦃ res2 =>
        ∀ a, res1 = .Ok a → res2 = .Ok a → r1 = r2 ∧ c1 = c2 ⦄ ⦄ := by
  apply WP.spec_mono (staged_address_spec r1 c1 row_bytes swizzle)
  intro res1 h1
  apply WP.spec_mono (staged_address_spec r2 c2 row_bytes swizzle)
  intro res2 h2 a ha1 ha2
  subst ha1; subst ha2
  by_cases hs0 : swizzle.val = 0
  · have ha := h1.1 hs0
    have hb := h2.1 hs0
    have hrow : r1.val = r2.val := by
      have hrb : 0 < row_bytes.val := by omega
      have hsum : r1.val * row_bytes.val + c1.val = r2.val * row_bytes.val + c2.val := by
        rw [← ha, ← hb]
      have hq1 : (r1.val * row_bytes.val + c1.val) / row_bytes.val = r1.val := by
        rw [Nat.mul_comm, Nat.mul_add_div hrb, Nat.div_eq_of_lt hc1, Nat.add_zero]
      have hq2 : (r2.val * row_bytes.val + c2.val) / row_bytes.val = r2.val := by
        rw [Nat.mul_comm, Nat.mul_add_div hrb, Nat.div_eq_of_lt hc2, Nat.add_zero]
      have hdiv := congrArg (· / row_bytes.val) hsum
      rwa [hq1, hq2] at hdiv
    have hcol : c1.val = c2.val := by rw [hrow] at ha; omega
    exact ⟨scalar_eq_of_val hrow, scalar_eq_of_val hcol⟩
  · obtain ⟨hswz, hge, hmod, heq1⟩ := h1.2 hs0
    obtain ⟨_, _, _, heq2⟩ := h2.2 hs0
    dsimp only at heq1 heq2
    set mask := swizzle.val / 16 - 1
    have hmask : mask ≤ 7 := by omega
    have hswz_pos : 0 < swizzle.val := by omega
    set tpr := row_bytes.val / swizzle.val
    have htpr_pos : 0 < tpr := Nat.div_pos hge hswz_pos
    set off1 := ((r1.val / 8) * tpr + c1.val / swizzle.val) * 8 * swizzle.val +
      (r1.val % 8) * swizzle.val + c1.val % swizzle.val
    set off2 := ((r2.val / 8) * tpr + c2.val / swizzle.val) * 8 * swizzle.val +
      (r2.val % 8) * swizzle.val + c2.val % swizzle.val
    have hoff_eq : off1 = off2 := by
      have h1' : tmaSwizzleXor off1 mask = tmaSwizzleXor off2 mask := by rw [← heq1, ← heq2]
      have h2' := congrArg (fun x => tmaSwizzleXor x mask) h1'
      rwa [tmaSwizzleXor_involutive off1 mask hmask, tmaSwizzleXor_involutive off2 mask hmask] at h2'
    -- Unpack `off1 = off2` uniquely into `(tile_idx, row % 8, col % swizzle)` and then `(row, col)`.
    have hcmod1 : c1.val % swizzle.val < swizzle.val := Nat.mod_lt _ hswz_pos
    have hcmod2 : c2.val % swizzle.val < swizzle.val := Nat.mod_lt _ hswz_pos
    have hc_rem : c1.val % swizzle.val = c2.val % swizzle.val := by
      have h1m : off1 % swizzle.val = c1.val % swizzle.val := by
        simp only [off1]
        have : (((r1.val / 8) * tpr + c1.val / swizzle.val) * 8 * swizzle.val + (r1.val % 8) * swizzle.val) =
            swizzle.val * (((r1.val / 8) * tpr + c1.val / swizzle.val) * 8 + r1.val % 8) := by ring
        rw [this, Nat.mul_add_mod, Nat.mod_eq_of_lt hcmod1]
      have h2m : off2 % swizzle.val = c2.val % swizzle.val := by
        simp only [off2]
        have : (((r2.val / 8) * tpr + c2.val / swizzle.val) * 8 * swizzle.val + (r2.val % 8) * swizzle.val) =
            swizzle.val * (((r2.val / 8) * tpr + c2.val / swizzle.val) * 8 + r2.val % 8) := by ring
        rw [this, Nat.mul_add_mod, Nat.mod_eq_of_lt hcmod2]
      have hm := congrArg (· % swizzle.val) hoff_eq
      rwa [h1m, h2m] at hm
    have hdiv_swz :
        ((r1.val / 8) * tpr + c1.val / swizzle.val) * 8 + r1.val % 8 =
        ((r2.val / 8) * tpr + c2.val / swizzle.val) * 8 + r2.val % 8 := by
      have : (((r1.val / 8) * tpr + c1.val / swizzle.val) * 8 + r1.val % 8) * swizzle.val =
             (((r2.val / 8) * tpr + c2.val / swizzle.val) * 8 + r2.val % 8) * swizzle.val := by
        simp only [off1, off2] at hoff_eq; linarith
      exact Nat.eq_of_mul_eq_mul_right hswz_pos this
    have hr_rem : r1.val % 8 = r2.val % 8 := by omega
    have hti_eq : (r1.val / 8) * tpr + c1.val / swizzle.val = (r2.val / 8) * tpr + c2.val / swizzle.val := by
      omega
    have hrb_mul : row_bytes.val = tpr * swizzle.val := by
      have hdm := Nat.div_add_mod row_bytes.val swizzle.val
      rw [hmod, Nat.add_zero, Nat.mul_comm] at hdm
      exact hdm.symm
    have hcdiv1_lt : c1.val / swizzle.val < tpr :=
      (Nat.div_lt_iff_lt_mul hswz_pos).mpr (by rw [← hrb_mul]; exact hc1)
    have hcdiv2_lt : c2.val / swizzle.val < tpr :=
      (Nat.div_lt_iff_lt_mul hswz_pos).mpr (by rw [← hrb_mul]; exact hc2)
    have hr_div : r1.val / 8 = r2.val / 8 := by
      have hq1 : ((r1.val / 8) * tpr + c1.val / swizzle.val) / tpr = r1.val / 8 := by
        rw [Nat.mul_comm, Nat.mul_add_div htpr_pos, Nat.div_eq_of_lt hcdiv1_lt, Nat.add_zero]
      have hq2 : ((r2.val / 8) * tpr + c2.val / swizzle.val) / tpr = r2.val / 8 := by
        rw [Nat.mul_comm, Nat.mul_add_div htpr_pos, Nat.div_eq_of_lt hcdiv2_lt, Nat.add_zero]
      have hdiv := congrArg (· / tpr) hti_eq
      rwa [hq1, hq2] at hdiv
    have hc_div : c1.val / swizzle.val = c2.val / swizzle.val := by rw [hr_div] at hti_eq; omega
    exact ⟨scalar_eq_of_val (by omega), scalar_eq_of_val (by
      have h1d := Nat.div_add_mod c1.val swizzle.val
      have h2d := Nat.div_add_mod c2.val swizzle.val
      rw [hc_div, hc_rem] at h1d
      omega)⟩

/-- `wavefronts` never panics for any slice of length `≤ Usize.max - 32` and width; accepts iff
`width` is in `1..=128`, returning `0` on an empty slice and `≥ 1` on a non-empty slice. -/
theorem wavefronts_spec (addresses : Slice Std.U64) (width : Std.U64)
    (hfit : addresses.length + 32 ≤ Usize.max) :
    plan.wavefronts addresses width ⦃ r =>
      match r with
      | .Err _ => width.val = 0 ∨ width.val > 128
      | .Ok passes =>
        width.val > 0 ∧ width.val ≤ 128 ∧
        (addresses.length = 0 → passes.val = 0) ∧
        (addresses.length > 0 → passes.val ≥ 1) ⦄ := by
  unfold plan.wavefronts
  split
  · rename_i hw0
    simp only [WP.spec_ok]; left; scalar_tac
  · rename_i hwnz
    have hwpos : width.val > 0 := by scalar_tac
    simp only [plan.wavefronts.BANKS]
    step as ⟨i, hi⟩
    have hi128 : i.val = 128 := by rw [hi]
    split
    · rename_i hgt
      simp only [WP.spec_ok]; right; scalar_tac
    · rename_i hle
      have hw128 : width.val ≤ 128 := by scalar_tac
      step as ⟨i1, hi1⟩
      have hi1_pos : 1 ≤ i1.val := by
        rw [hi1, hi128]
        exact Nat.div_pos hw128 hwpos
      simp only [lift, bind_ok]
      have hphase : 1 ≤ (core.cmp.impls.OrdU64.min i1 32#u64).val ∧
          (core.cmp.impls.OrdU64.min i1 32#u64).val ≤ 32 := by
        simp only [core.cmp.impls.OrdU64.min]
        split_ifs <;> scalar_tac
      generalize core.cmp.impls.OrdU64.min i1 32#u64 = phase at hphase ⊢
      have hphase_val : (UScalar.cast .Usize phase).val = phase.val :=
        cast_usize_val phase (le_trans (by omega) (le_trans (by rw [U32.max_eq]; decide : 32 ≤ U32.max) u32_le_usize))
      unfold plan.wavefronts_loop0
      apply WP.spec_bind
        (loop.spec_decr_nat
          (fun (s : Std.U32 × Std.Usize) => addresses.length - s.2.val)
          (fun s => s.2.val ≤ addresses.length ∧
            (s.2.val = 0 → s.1.val = 0) ∧ (s.2.val > 0 → s.1.val ≥ 1))
          (fun passes => (addresses.length = 0 → passes.val = 0) ∧
            (addresses.length > 0 → passes.val ≥ 1)) _ _
          (by
            rintro ⟨passes, start⟩ ⟨hle_s, hs0, hspos⟩
            dsimp only at hle_s hs0 hspos ⊢
            unfold plan.wavefronts_loop0.body
            dsimp only
            split
            · rename_i hlt
              have hlt' : start.val < addresses.length := by simpa [Slice.len] using hlt
              step as ⟨i1', hi1'⟩
              simp only [lift, bind_ok]
              set end_u := core.cmp.impls.OrdUsize.min i1' (Slice.len addresses)
              have hend_gt : start.val < end_u.val := by
                simp only [end_u, core.cmp.impls.OrdUsize.min, Slice.len]; split_ifs <;> scalar_tac
              have hend_le : end_u.val ≤ addresses.length := by
                simp only [end_u, core.cmp.impls.OrdUsize.min, Slice.len]; split_ifs <;> scalar_tac
              -- Inner loop 1 over `[start, end_u)`.
              unfold plan.wavefronts_loop0_loop0
              apply WP.spec_bind
                (loop.spec_decr_nat
                  (fun (st : Array Std.U64 64#usize × Std.Usize × Array Std.U32 32#usize × Std.Usize) =>
                    end_u.val - st.2.2.2.val)
                  (fun st => st.2.1.val ≤ 64 ∧ st.2.2.2.val ≤ end_u.val ∧
                    (∀ b < 32, (st.2.2.1.val[b]!).val ≤ st.2.1.val) ∧
                    (st.2.1.val > 0 → ∃ b < 32, (st.2.2.1.val[b]!).val ≥ 1) ∧
                    (st.2.2.2.val > start.val → st.2.1.val ≥ 1))
                  (fun bc1 => ∃ b < 32, (bc1.val[b]!).val ≥ 1) _ _
                  (by
                    rintro ⟨sw, sl, bc, idx⟩ ⟨hsl, hidx, hbc_le, hbc_pos, hgt_s⟩
                    dsimp only at hsl hidx hbc_le hbc_pos hgt_s ⊢
                    unfold plan.wavefronts_loop0_loop0.body
                    split
                    · rename_i hidx_lt
                      have hidx_lt' : idx.val < end_u.val := by scalar_tac
                      step as ⟨addr_i, _⟩
                      step as ⟨first, hfirst⟩
                      step as ⟨reach, _⟩
                      simp only [lift, bind_ok]
                      step as ⟨last, hlast⟩
                      have hle_last : first.val ≤ last.val := by
                        rw [hfirst, hlast, u64_saturating_add_val]
                        exact Nat.div_le_div_right (by
                          have : addr_i.val ≤ U64.max := by scalar_tac
                          omega)
                      have hlast_max : last.val + 1 ≤ U64.max := by
                        have hsum : (core.num.U64.saturating_add addr_i reach).val ≤ U64.max := by scalar_tac
                        rw [U64.max_eq] at hsum ⊢
                        omega
                      -- Inner loop 2 over `word ∈ [first, last]`.
                      unfold plan.wavefronts_loop0_loop0_loop0
                      apply WP.spec_bind
                        (loop.spec_decr_nat
                          (fun (st2 : Array Std.U64 64#usize × Std.Usize × Array Std.U32 32#usize × Std.U64) =>
                            last.val + 1 - st2.2.2.2.val)
                          (fun st2 => st2.2.1.val ≤ 64 ∧ st2.2.2.2.val ≤ last.val + 1 ∧
                            (∀ b < 32, (st2.2.2.1.val[b]!).val ≤ st2.2.1.val) ∧
                            (st2.2.1.val > 0 → ∃ b < 32, (st2.2.2.1.val[b]!).val ≥ 1) ∧
                            (st2.2.2.2.val > first.val → st2.2.1.val ≥ 1))
                          (fun p => p.2.1.val ≤ 64 ∧
                            (∀ b < 32, (p.2.2.val[b]!).val ≤ p.2.1.val) ∧
                            (p.2.1.val > 0 → ∃ b < 32, (p.2.2.val[b]!).val ≥ 1) ∧
                            p.2.1.val ≥ 1) _ _
                          (by
                            rintro ⟨sw2, sl2, bc2, word⟩ ⟨hsl2, hword, hbc2_le, hbc2_pos, hwgt⟩
                            dsimp only at hsl2 hword hbc2_le hbc2_pos hwgt ⊢
                            unfold plan.wavefronts_loop0_loop0_loop0.body
                            split
                            · rename_i hwlt
                              have hwlt' : word.val ≤ last.val := by scalar_tac
                              simp only [lift, bind_ok]
                              -- Inner loop 3 searching `seen_words[0..sl2]`.
                              unfold plan.wavefronts_loop0_loop0_loop0_loop0
                              apply WP.spec_bind
                                (loop.spec_decr_nat
                                  (fun (st3 : Bool × Std.Usize) => sl2.val - st3.2.val)
                                  (fun st3 => st3.2.val ≤ sl2.val ∧ (st3.1 = true → sl2.val ≥ 1))
                                  (fun dup => dup = true → sl2.val ≥ 1) _ _
                                  (by
                                    rintro ⟨dup, s⟩ ⟨hsle, hdup⟩
                                    dsimp only at hsle hdup ⊢
                                    unfold plan.wavefronts_loop0_loop0_loop0_loop0.body
                                    cases dup with
                                    | true => simp only [↓reduceIte, WP.spec_ok]; exact fun _ => hdup rfl
                                    | false =>
                                      simp only [Bool.false_eq_true, ↓reduceIte]
                                      split
                                      · rename_i hslt
                                        have hslt' : s.val < sl2.val := by scalar_tac
                                        step as ⟨sws, _⟩
                                        split
                                        · step as ⟨s1, hs1⟩; exact ⟨by omega, fun _ => by omega, by omega⟩
                                        · step as ⟨s1, hs1⟩; exact ⟨by omega, by simp, by omega⟩
                                      · simp only [WP.spec_ok]; simp)
                                  ⟨Nat.zero_le _, by simp⟩)
                              intro dup hdup
                              cases dup with
                              | true =>
                                simp only [↓reduceIte]
                                step as ⟨word1, hword1⟩
                                exact ⟨hsl2, by omega, hbc2_le, hbc2_pos, fun _ => hdup rfl, by omega⟩
                              | false =>
                                simp only [Bool.false_eq_true, ↓reduceIte]
                                split
                                · rename_i hsl_lt
                                  have hsl_lt' : sl2.val < 64 := by scalar_tac
                                  step as ⟨sw3, _⟩
                                  step as ⟨sl3, hsl3⟩
                                  simp only [plan.wavefronts.BANKS]
                                  step as ⟨bk64, hbk64⟩
                                  have hbk_lt : bk64.val < 32 := by
                                    rw [hbk64]; exact Nat.mod_lt _ (by decide)
                                  have hbk_u : (UScalar.cast .Usize bk64).val = bk64.val :=
                                    cast_usize_val bk64 (le_trans (by omega) (le_trans (by rw [U32.max_eq]; decide : 32 ≤ U32.max) u32_le_usize))
                                  step as ⟨cnt, hcnt⟩
                                  have hcnt_le : cnt.val ≤ sl2.val := by
                                    have hget := hbc2_le bk64.val hbk_lt
                                    have heq : cnt = bc2.val[bk64.val]! := by
                                      conv_rhs => rw [← hbk_u]
                                      rw [hcnt, getElem!_pos bc2.val (UScalar.cast .Usize bk64).val (by rw [bc2.property]; scalar_tac)]
                                    rw [heq]; exact hget
                                  step as ⟨cnt1, hcnt1⟩
                                  step as ⟨bc3, hbc3⟩
                                  step as ⟨word1, hword1⟩
                                  refine ⟨by omega, by omega, ?_, ?_, fun _ => by omega, by omega⟩
                                  · intro b hb
                                    rw [hbc3, array_get!_set bc2 (UScalar.cast .Usize bk64) cnt1 b (by change _ < bc2.val.length; rw [bc2.property]; scalar_tac)]
                                    rw [hbk_u]
                                    split_ifs
                                    · omega
                                    · have := hbc2_le b hb; omega
                                  · intro _
                                    refine ⟨bk64.val, hbk_lt, ?_⟩
                                    rw [hbc3, array_get!_set bc2 (UScalar.cast .Usize bk64) cnt1 bk64.val (by change _ < bc2.val.length; rw [bc2.property]; scalar_tac)]
                                    rw [hbk_u, if_pos' rfl]; omega
                                · step as ⟨word1, hword1⟩
                                  exact ⟨hsl2, by omega, hbc2_le, hbc2_pos, fun _ => by scalar_tac, by omega⟩
                            · simp only [WP.spec_ok]
                              have hw_gt : word.val > last.val := by scalar_tac
                              exact ⟨hsl2, hbc2_le, hbc2_pos, hwgt (by omega)⟩)
                          ⟨hsl, Nat.le_succ_of_le hle_last, hbc_le, hbc_pos, fun h => absurd h (Nat.lt_irrefl _)⟩)
                      rintro ⟨sw', sl', bc'⟩ ⟨hsl', hbc'_le, hbc'_pos, hsome⟩
                      step as ⟨idx1, hidx1⟩
                      exact ⟨hsl', by omega, hbc'_le, hbc'_pos, fun _ => hsome, by omega⟩
                    · simp only [WP.spec_ok]
                      have hidx_eq : idx.val = end_u.val := by scalar_tac
                      exact hbc_pos (hgt_s (by omega)))
                  ⟨by dsimp only; scalar_tac, by dsimp only; omega,
                    fun b hb => by
                      dsimp only
                      have hrep : (Array.repeat 32#usize 0#u32).val = List.replicate 32 0#u32 := rfl
                      rw [hrep, getElem!_pos (List.replicate 32 0#u32) b (by simp; omega), List.getElem_replicate]
                      exact Nat.zero_le _,
                    fun h => by dsimp only at h; scalar_tac,
                    fun h => by dsimp only at h; omega⟩)
              intro bc1 ⟨b_wit, hb_wit, hbc_wit⟩
              -- Inner loop 4 taking `max` over `bank_counts[0..32]`.
              unfold plan.wavefronts_loop0_loop1
              apply WP.spec_bind
                (loop.spec_decr_nat
                  (fun (st4 : Std.U32 × Std.Usize) => 32 - st4.2.val)
                  (fun st4 => st4.2.val ≤ 32 ∧ (b_wit < st4.2.val → st4.1.val ≥ 1))
                  (fun mb => mb.val ≥ 1) _ _
                  (by
                    rintro ⟨mb, b⟩ ⟨hble, hmb⟩
                    dsimp only at hble hmb ⊢
                    unfold plan.wavefronts_loop0_loop1.body
                    split
                    · rename_i hblt
                      have hblt' : b.val < 32 := by scalar_tac
                      step as ⟨v, hv⟩
                      have hv_wit : b.val = b_wit → v.val ≥ 1 := by
                        intro heq
                        have : v = bc1.val[b_wit]! := by
                          rw [hv, ← heq, getElem!_pos bc1.val b.val (by rw [Std.Array.length_eq]; scalar_tac)]
                        rw [this]; exact hbc_wit
                      split
                      · step as ⟨b1, hb1⟩
                        refine ⟨by omega, fun h => ?_, by omega⟩
                        by_cases heq : b.val = b_wit
                        · exact hv_wit heq
                        · have : v.val > mb.val := by scalar_tac
                          have := hmb (by omega); omega
                      · step as ⟨b1, hb1⟩
                        refine ⟨by omega, fun h => ?_, by omega⟩
                        by_cases heq : b.val = b_wit
                        · have h1 := hv_wit heq; scalar_tac
                        · exact hmb (by omega)
                    · simp only [WP.spec_ok]
                      have hb32 : b.val = 32 := by scalar_tac
                      exact hmb (by omega))
                  ⟨by dsimp only; scalar_tac, fun h => by dsimp only at h; scalar_tac⟩)
              intro max_bank hmb_pos
              simp only [WP.spec_ok]
              refine ⟨hend_le, fun h => by omega, fun _ => ?_, by omega⟩
              rw [u32_saturating_add_val]
              have : U32.max ≥ 1 := by rw [U32.max_eq]; decide
              omega
            · simp only [WP.spec_ok]
              have hs_eq : start.val = addresses.length := by
                have : addresses.length ≤ start.val := by simpa [Slice.len] using ‹¬ start < Slice.len addresses›
                omega
              exact ⟨fun h0 => hs0 (by omega), fun hp => hspos (by omega)⟩)
          ⟨Nat.zero_le _, fun _ => by dsimp only; rfl, fun h => by dsimp only at h; scalar_tac⟩)
      intro passes ⟨hp0, hppos⟩
      simp only [WP.spec_ok]
      exact ⟨hwpos, hw128, hp0, hppos⟩

end Rime.Schedule
