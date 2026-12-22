import RimeXla.Funs
import Rime.Canon.Slices

/-!
# HLO region planning (`rime_xla::plan`)

Unbounded Lean 4 proofs over `rime_xla::plan::driver_ptx_supports_target`:
- panic-free; accepts `(0, 0)` unconstrained AOT and otherwise holds iff
  `(driver_major, driver_minor) ≥ target.min_ptx_isa()` lexicographically.
-/

open Aeneas Aeneas.Std Result rime_xla Rime.Canon

namespace Rime.Xla

/-- Mechanical proof that `toRimeFactsTargetSm` preserves every `TargetSm` discriminant between
`RimeXla`'s and `RimeFacts`'s extracted definitions. -/
theorem toRimeFactsTargetSm_discriminant (t : rime_xla.rime_facts.TargetSm) :
    rime_xla.rime_facts.TargetSm.read_discriminant t =
      _root_.rime_facts.TargetSm.read_discriminant (toRimeFactsTargetSm t) := by
  cases t <;> rfl

private theorem min_ptx_isa_total (s : _root_.rime_facts.TargetSm) :
    ∃ req, _root_.rime_facts.TargetSm.min_ptx_isa s = ok req := by
  cases s <;> exact ⟨_, rfl⟩

/-- `driver_ptx_supports_target` never panics; accepts unconstrained `(0, 0)` AOT and otherwise
holds iff `(driver_major, driver_minor) ≥ min_ptx_isa(target)` directly against the extracted
`RimeFacts.Funs` `TargetSm::min_ptx_isa` definition (zero duplicated PTX table). -/
theorem driver_ptx_supports_target_spec (t : rime_xla.rime_facts.TargetSm)
    (dmaj dmin : Std.U16) :
    plan.driver_ptx_supports_target t dmaj dmin ⦃ ok_drv =>
      ∃ req, _root_.rime_facts.TargetSm.min_ptx_isa (toRimeFactsTargetSm t) = ok req ∧
        (ok_drv = true ↔
          (dmaj.val = 0 ∧ dmin.val = 0) ∨
          match req with
          | none => True
          | some (req_maj, req_min) =>
            dmaj.val > req_maj.val ∨ (dmaj.val = req_maj.val ∧ dmin.val ≥ req_min.val)) ⦄ := by
  obtain ⟨req, hreq⟩ := min_ptx_isa_total (toRimeFactsTargetSm t)
  have hbridge : rime_xla.rime_facts.TargetSm.min_ptx_isa t = ok req := hreq
  unfold plan.driver_ptx_supports_target
  have hcast : ∀ (x : Std.U16), (UScalar.cast .U32 x).val = x.val := by
    intro x
    have hsp := UScalar.cast_inBounds_spec .U32 x (by
      rw [UScalar.max_UScalarTy_U32_eq, U32.max_eq]; scalar_tac)
    simp only [lift, WP.spec_ok] at hsp
    exact hsp
  have hcmp : ∀ (req_maj req_min : Std.U32),
      (if UScalar.cast .U32 dmaj > req_maj then ok true
       else if UScalar.cast .U32 dmaj = req_maj then ok (decide (UScalar.cast .U32 dmin ≥ req_min))
       else ok false) ⦃ ok_drv =>
         ok_drv = true ↔
           dmaj.val > req_maj.val ∨ (dmaj.val = req_maj.val ∧ dmin.val ≥ req_min.val) ⦄ := by
    intro req_maj req_min
    have h1 := hcast dmaj
    have h2 := hcast dmin
    split
    · rename_i hgt
      simp only [WP.spec_ok, true_iff]
      left; scalar_tac
    · split
      · rename_i hle heq
        simp only [WP.spec_ok, decide_eq_true_eq]
        constructor
        · intro hge; right; exact ⟨by scalar_tac, by scalar_tac⟩
        · rintro (hgt | ⟨_, hge⟩)
          · exfalso; scalar_tac
          · scalar_tac
      · rename_i hle hne
        simp only [WP.spec_ok, Bool.false_eq_true, false_iff]
        rintro (hgt | ⟨heq, _⟩)
        · scalar_tac
        · exact hne (scalar_eq_of_val (by omega))
  by_cases hmaj0 : dmaj = 0#u16
  · subst hmaj0
    simp only [↓reduceIte]
    by_cases hmin0 : dmin = 0#u16
    · subst hmin0
      simp only [↓reduceIte, WP.spec_ok]
      exact ⟨req, hreq, by simp⟩
    · simp only [hmin0, ↓reduceIte, hbridge, bind_ok, lift]
      have hmin_ne : dmin.val ≠ 0 := fun hz => hmin0 (scalar_eq_of_val hz)
      cases req with
      | none =>
        simp only [WP.spec_ok]
        exact ⟨none, hreq, by simp⟩
      | some p =>
        rcases p with ⟨req_maj, req_min⟩
        apply WP.spec_mono (hcmp req_maj req_min)
        intro r hr
        refine ⟨some (req_maj, req_min), hreq, ?_⟩
        rw [hr]
        constructor
        · intro h; right; exact h
        · rintro (⟨_, hz⟩ | h)
          · exact absurd hz hmin_ne
          · exact h
  · simp only [hmaj0, ↓reduceIte, hbridge, bind_ok, lift]
    have hmaj_ne : dmaj.val ≠ 0 := fun hz => hmaj0 (scalar_eq_of_val hz)
    cases req with
    | none =>
      simp only [WP.spec_ok]
      exact ⟨none, hreq, by simp⟩
    | some p =>
      rcases p with ⟨req_maj, req_min⟩
      apply WP.spec_mono (hcmp req_maj req_min)
      intro r hr
      refine ⟨some (req_maj, req_min), hreq, ?_⟩
      rw [hr]
      constructor
      · intro h; right; exact h
      · rintro (⟨hz, _⟩ | h)
        · exact absurd hz hmaj_ne
        · exact h
end Rime.Xla
