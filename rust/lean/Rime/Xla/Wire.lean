import RimeXla.Funs
import Rime.Canon.Slices

/-!
# XLA binary wire protocol & layout-permutation invariants (`rime_xla::wire`)

Unbounded Lean 4 proofs over every Aeneas-extracted wire function in `rime-xla`:
- `ArchSuffix::from_u8_opt`, `Dtype::from_u8_opt`, `Dtype::byte_width`: panic-free, exact
  discriminant bijections and positive widths.
- `DeviceTarget::to_target_sm`: panic-free, never silently promotes `Base` to `Accelerated`
  (`sm_*a`) or maps unrecognized SM tuples.
- `is_valid_minor_to_major`: panic-free on arbitrary rank and slice; returns `true` iff
  `minor_to_major.length = rank`, every axis is `< rank`, and all axes are pairwise distinct
  (a permutation of `0..rank`).
-/

open Aeneas Aeneas.Std Result rime_xla Rime.Canon

namespace Rime.Xla

/-- Exact discriminant roundtrip for `ArchSuffix`. -/
theorem arch_suffix_from_u8_opt_spec (tag : Std.U8) :
    wire.ArchSuffix.from_u8_opt tag ⦃ r =>
      (r = some .Base ↔ tag.val = 0) ∧
      (r = some .Accelerated ↔ tag.val = 1) ∧
      (r = none ↔ tag.val ≠ 0 ∧ tag.val ≠ 1) ⦄ := by
  unfold wire.ArchSuffix.from_u8_opt
  have _ : (0#8#uscalar : Std.U8).val = 0 := by decide
  have _ : (1#8#uscalar : Std.U8).val = 1 := by decide
  split <;> simp_all [WP.spec_ok]

/-- Exact discriminant roundtrip for `Dtype`. -/
theorem dtype_from_u8_opt_spec (tag : Std.U8) :
    wire.Dtype.from_u8_opt tag ⦃ r =>
      (r.isSome ↔ 1 ≤ tag.val ∧ tag.val ≤ 15) ∧
      ∀ d, r = some d → (UScalar.cast .U8 (wire.Dtype.read_discriminant d)) = tag ⦄ := by
  unfold wire.Dtype.from_u8_opt
  have _ : (1#8#uscalar : Std.U8).val = 1 := by decide
  have _ : (2#8#uscalar : Std.U8).val = 2 := by decide
  have _ : (3#8#uscalar : Std.U8).val = 3 := by decide
  have _ : (4#8#uscalar : Std.U8).val = 4 := by decide
  have _ : (5#8#uscalar : Std.U8).val = 5 := by decide
  have _ : (6#8#uscalar : Std.U8).val = 6 := by decide
  have _ : (7#8#uscalar : Std.U8).val = 7 := by decide
  have _ : (8#8#uscalar : Std.U8).val = 8 := by decide
  have _ : (9#8#uscalar : Std.U8).val = 9 := by decide
  have _ : (10#8#uscalar : Std.U8).val = 10 := by decide
  have _ : (11#8#uscalar : Std.U8).val = 11 := by decide
  have _ : (12#8#uscalar : Std.U8).val = 12 := by decide
  have _ : (13#8#uscalar : Std.U8).val = 13 := by decide
  have _ : (14#8#uscalar : Std.U8).val = 14 := by decide
  have _ : (15#8#uscalar : Std.U8).val = 15 := by decide
  split <;> simp_all [WP.spec_ok, wire.Dtype.read_discriminant, UScalar.cast]; omega

/-- Exact byte width of each `Dtype`. -/
def dtypeWidth : wire.Dtype → ℕ
  | .F8E4M3Fn | .F8E5M2 | .Pred | .U8 | .S8 | .F8E8M0Fnu | .F4E2M1Fn => 1
  | .Bf16 | .F16 => 2
  | .F32 | .S32 | .U32 => 4
  | .F64 | .S64 | .U64 => 8

/-- `Dtype::byte_width` never fails and returns each dtype's exact positive byte width. -/
theorem dtype_byte_width_spec (d : wire.Dtype) :
    wire.Dtype.byte_width d ⦃ w => w.val = dtypeWidth d ∧ 1 ≤ w.val ⦄ := by
  cases d <;> simp [wire.Dtype.byte_width, dtypeWidth, WP.spec_ok]

/-- Whether a `TargetSm` is architecture-accelerated (`sm_*a`). -/
def isAccelSm : rime_xla.rime_facts.TargetSm → Bool
  | .Sm90a | .Sm100a | .Sm103a | .Sm110a | .Sm120a | .Sm121a => true
  | _ => false

/-- Whether an `ArchSuffix` is `Accelerated`. -/
def isAccelSuffix : wire.ArchSuffix → Bool
  | .Accelerated => true
  | .Base => false

/-- `DeviceTarget::to_target_sm` never panics, never emits a TPU target, and never promotes a
`Base` target to an accelerated (`sm_*a`) `TargetSm` (or vice versa). -/
theorem device_target_to_target_sm_spec (t : wire.DeviceTarget) :
    wire.DeviceTarget.to_target_sm t ⦃ r =>
      ∀ sm, r = some sm →
        isAccelSm sm = isAccelSuffix t.arch_suffix ∧
        match sm with
        | .TpuV2 | .TpuV3 | .TpuV4 | .TpuV5e | .TpuV5p | .TpuV6e | .Tpu7x => False
        | _ => True ⦄ := by
  unfold wire.DeviceTarget.to_target_sm
  split <;> (try split) <;> (try split) <;> simp_all [WP.spec_ok, isAccelSm, isAccelSuffix]

/-- Predicate characterizing a legal XLA `minor_to_major` layout permutation of `0..rank`. -/
def IsValidMinorToMajor (rank : ℕ) (m2m : Slice Std.U32) : Prop :=
  m2m.length = rank ∧
  (∀ j < rank, (get! m2m j).val < rank) ∧
  (∀ j₁ < rank, ∀ j₂ < rank, j₁ ≠ j₂ → (get! m2m j₁).val ≠ (get! m2m j₂).val)

private def PrefixScanInv (m2m : Slice Std.U32) (hi : ℕ) (axis : Std.U32) (j : Std.Usize) : Prop :=
  j.val ≤ hi ∧ ∀ k < j.val, get! m2m k ≠ axis

private theorem slice_contains_prefix_spec
    (m2m : Slice Std.U32) (hi : Std.Usize) (axis : Std.U32) (hhi : hi.val ≤ m2m.length) :
    wire.slice_contains_prefix m2m hi axis ⦃ found =>
      found = true ↔ ∃ j < hi.val, get! m2m j = axis ⦄ := by
  unfold wire.slice_contains_prefix wire.slice_contains_prefix_loop
  apply loop.spec_decr_nat
    (fun (j : Std.Usize) => hi.val - j.val)
    (PrefixScanInv m2m hi.val axis)
  · intro j ⟨hj, hno⟩
    unfold wire.slice_contains_prefix_loop.body
    split
    · rename_i hjlt
      have hjval : j.val < hi.val := by scalar_tac
      step as ⟨elem, helem_eq⟩
      have helem_get : elem = get! m2m j.val := by
        rw [helem_eq]; exact get!_eq m2m j.val (by omega)
      split
      · rename_i heq
        simp only [WP.spec_ok, true_iff]
        exact ⟨j.val, hjval, by rw [← helem_get]; exact heq⟩
      · rename_i hne
        step as ⟨j', hj'⟩
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        intro k hk
        by_cases hkj : k < j.val
        · exact hno k hkj
        · have hkeq : k = j.val := by omega
          subst hkeq; rw [← helem_get]; exact hne
    · rename_i hjge
      have hjeq : j.val = hi.val := by scalar_tac
      simp only [WP.spec_ok, Bool.false_eq_true, false_iff, not_exists, not_and]
      intro k hk
      exact hno k (by omega)
  · refine ⟨by scalar_tac, ?_⟩
    intro k hk; scalar_tac

private def PermInv (rank : ℕ) (m2m : Slice Std.U32) (i : Std.Usize) : Prop :=
  i.val ≤ rank ∧
  (∀ j < i.val, (get! m2m j).val < rank) ∧
  (∀ j₁ < i.val, ∀ j₂ < i.val, j₁ ≠ j₂ → (get! m2m j₁).val ≠ (get! m2m j₂).val)

/-- `is_valid_minor_to_major` never panics and returns `true` iff `minor_to_major` is a
permutation of `0..rank` for arbitrary `rank`. -/
theorem is_valid_minor_to_major_spec (rank : Std.Usize) (minor_to_major : Slice Std.U32) :
    wire.is_valid_minor_to_major rank minor_to_major ⦃ ok_perm =>
      ok_perm = true ↔ IsValidMinorToMajor rank.val minor_to_major ⦄ := by
  unfold wire.is_valid_minor_to_major
  dsimp only
  split
  · rename_i hne
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
    intro hvalid
    have : minor_to_major.length ≠ rank.val := by
      intro hl
      have h1 : Slice.len minor_to_major = rank := scalar_eq_of_val (by simpa [Slice.len] using hl)
      simp [h1] at hne
    exact this hvalid.1
  · rename_i heq
    have hlen : minor_to_major.length = rank.val := by
      simpa [Slice.len] using heq
    unfold wire.is_valid_minor_to_major_loop
    apply loop.spec_decr_nat
      (fun (i : Std.Usize) => rank.val - i.val)
      (PermInv rank.val minor_to_major)
    · intro i ⟨hi, hlt, huniq⟩
      unfold wire.is_valid_minor_to_major_loop.body
      dsimp only
      split
      · rename_i hilt
        have hival : i.val < rank.val := by
          have : i.val < minor_to_major.length := by simpa [Slice.len] using hilt
          omega
        step as ⟨axis, hax_eq⟩
        have hax_get : axis = get! minor_to_major i.val := by
          rw [hax_eq]; exact get!_eq minor_to_major i.val (by omega)
        simp only [lift, bind_ok]
        have hidx_val : (UScalar.cast .Usize axis).val = axis.val := cast_u32_usize axis
        split
        · rename_i hge
          simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
          intro hvalid
          have hax_ge : axis.val ≥ rank.val := by scalar_tac
          have := hvalid.2.1 i.val hival
          rw [← hax_get] at this
          omega
        · rename_i hax_lt_r
          have hax_lt : axis.val < rank.val := by scalar_tac
          step with slice_contains_prefix_spec minor_to_major i axis (by omega) as ⟨found, hfound⟩
          split
          · rename_i hdup
            simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
            intro hvalid
            obtain ⟨j, hjlt, hjeq⟩ := hfound.1 hdup
            have hdistinct := hvalid.2.2 j (by omega) i.val hival (by omega)
            rw [← hax_get] at hdistinct
            exact hdistinct (congrArg UScalar.val hjeq)
          · rename_i hnodup
            have hnotfound : ¬ ∃ j < i.val, get! minor_to_major j = axis := by
              intro hex
              exact hnodup (hfound.2 hex)
            have hfresh : ∀ j < i.val, (get! minor_to_major j).val ≠ axis.val := by
              intro j hj hjeq
              exact hnotfound ⟨j, hj, scalar_eq_of_val hjeq⟩
            step as ⟨i', hi'⟩
            refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
            · intro j hj
              by_cases hji : j < i.val
              · exact hlt j hji
              · have hjei : j = i.val := by omega
                subst hjei; rw [← hax_get]; exact hax_lt
            · intro j₁ hj₁ j₂ hj₂ hne
              by_cases h1 : j₁ < i.val <;> by_cases h2 : j₂ < i.val
              · exact huniq j₁ h1 j₂ h2 hne
              · have : j₂ = i.val := by omega
                subst this; rw [← hax_get]; exact hfresh j₁ h1
              · have : j₁ = i.val := by omega
                subst this; rw [← hax_get]; exact Ne.symm (hfresh j₂ h2)
              · omega
      · rename_i hge
        have hieq : i.val = rank.val := by
          have : ¬ (i.val < minor_to_major.length) := by simpa [Slice.len] using hge
          omega
        simp only [WP.spec_ok, true_iff, IsValidMinorToMajor]
        refine ⟨hlen, ?_, ?_⟩
        · intro j hj; exact hlt j (by omega)
        · intro j₁ hj₁ j₂ hj₂ hne; exact huniq j₁ (by omega) j₂ (by omega) hne
    · refine ⟨by scalar_tac, ?_, ?_⟩
      · intro j hj; scalar_tac
      · intro j₁ hj₁; scalar_tac
end Rime.Xla
