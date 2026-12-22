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
  `rank ≤ 16`, `minor_to_major.length = rank`, every axis is `< rank`, and all axes are pairwise
  distinct (a permutation of `0..rank`).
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
      (r.isSome ↔ 1 ≤ tag.val ∧ tag.val ≤ 12) ∧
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
  split <;> simp_all [WP.spec_ok, wire.Dtype.read_discriminant, UScalar.cast]; omega

/-- Exact byte width of each `Dtype`. -/
def dtypeWidth : wire.Dtype → ℕ
  | .F8E4M3Fn | .F8E5M2 | .Pred | .U8 => 1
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
  rank ≤ 16 ∧
  m2m.length = rank ∧
  (∀ j < rank, (get! m2m j).val < rank) ∧
  (∀ j₁ < rank, ∀ j₂ < rank, j₁ ≠ j₂ → (get! m2m j₁).val ≠ (get! m2m j₂).val)

private def SeenInv (rank : ℕ) (m2m : Slice Std.U32) (st : Std.U32 × Std.Usize) : Prop :=
  let (seen, i) := st
  i.val ≤ rank ∧
  (∀ k < 32, seen.bv.getLsbD k = true ↔ ∃ j < i.val, (get! m2m j).val = k) ∧
  (∀ j < i.val, (get! m2m j).val < rank) ∧
  (∀ j₁ < i.val, ∀ j₂ < i.val, j₁ ≠ j₂ → (get! m2m j₁).val ≠ (get! m2m j₂).val)

private theorem testBit_one_of_pos {d : ℕ} (hd : 0 < d) : Nat.testBit 1 d = false := by
  cases d with
  | zero => omega
  | succ m =>
    rw [Nat.testBit_succ]
    simp

private theorem shl1_getLsbD (axis : Std.U32) (k : ℕ) (hk : k < 32) :
    (1#32 <<< axis.val).getLsbD k = decide (k = axis.val) := by
  rw [BitVec.getLsbD_shiftLeft]
  by_cases hke : k = axis.val
  · subst hke; simp [hk]
  · by_cases hlt : k < axis.val
    · simp [hlt, hke]
    · have hgt : 0 < k - axis.val := by omega
      simp [hk, hlt, hke, BitVec.getLsbD_ofNat, testBit_one_of_pos hgt]

private theorem u32_and_shl1_eq_zero_iff (seen : Std.U32) (axis : Std.U32) (hax : axis.val < 32) :
    ((seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)) = 0#u32) ↔
      seen.bv.getLsbD axis.val = false := by
  constructor
  · intro heq
    have hbv : (seen.bv &&& (1#32 <<< axis.val)).getLsbD axis.val = (0#32).getLsbD axis.val := by
      have h0 : (seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)).bv = (0#u32).bv :=
        congrArg UScalar.bv heq
      exact congrArg (fun x => x.getLsbD axis.val) h0
    simp only [BitVec.getLsbD_and, shl1_getLsbD axis axis.val hax, decide_true, Bool.and_true,
      BitVec.getLsbD_zero] at hbv
    exact hbv
  · intro hfalse
    rw [UScalar.eq_equiv_bv_eq]
    apply BitVec.eq_of_getLsbD_eq
    intro k hk
    show (seen.bv &&& (1#32 <<< axis.val)).getLsbD k = (0#32).getLsbD k
    simp only [BitVec.getLsbD_and, shl1_getLsbD axis k hk, BitVec.getLsbD_zero]
    by_cases hke : k = axis.val
    · subst hke; simp [hfalse]
    · simp [hke]

/-- `is_valid_minor_to_major` never panics and returns `true` iff `minor_to_major` is a
permutation of `0..rank` with `rank ≤ 16`. -/
theorem is_valid_minor_to_major_spec (rank : Std.Usize) (minor_to_major : Slice Std.U32) :
    wire.is_valid_minor_to_major rank minor_to_major ⦃ ok_perm =>
      ok_perm = true ↔ IsValidMinorToMajor rank.val minor_to_major ⦄ := by
  unfold wire.is_valid_minor_to_major
  have hmax : wire.MAX_TENSOR_RANK.val = 16 := by simp [wire.MAX_TENSOR_RANK]
  split
  · rename_i hgt
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
    intro hvalid
    have : rank.val > 16 := by scalar_tac
    omega
  · rename_i hle
    have hr16 : rank.val ≤ 16 := by scalar_tac
    dsimp only
    split
    · rename_i hne
      simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
      intro hvalid
      have : minor_to_major.length ≠ rank.val := by
        intro hl
        have h1 : Slice.len minor_to_major = rank := scalar_eq_of_val (by simpa [Slice.len] using hl)
        simp [h1] at hne
      exact this hvalid.2.1
    · rename_i heq
      have hlen : minor_to_major.length = rank.val := by
        simpa [Slice.len] using heq
      unfold wire.is_valid_minor_to_major_loop
      apply loop.spec_decr_nat
        (fun (st : Std.U32 × Std.Usize) => rank.val - st.2.val)
        (SeenInv rank.val minor_to_major)
      · rintro ⟨seen, i⟩ ⟨hi, hseen, hlt, huniq⟩
        dsimp only at hi hseen hlt huniq ⊢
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
            have := hvalid.2.2.1 i.val hival
            rw [← hax_get] at this
            omega
          · rename_i hax_lt_r
            have hax_lt : axis.val < rank.val := by scalar_tac
            have hax32 : axis.val < 32 := by omega
            step as ⟨bit, _, hbit_bv⟩
            have hbit_eq : bit = (UScalar.mk (1#32 <<< axis.val) : Std.U32) := by
              rw [UScalar.eq_equiv_bv_eq]; exact hbit_bv
            split
            · rename_i hdup
              simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
              intro hvalid
              have hne0 : (seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)) ≠ 0#u32 := by
                rw [← hbit_eq]; simpa using hdup
              have hbit_true : seen.bv.getLsbD axis.val = true := by
                cases hgb : seen.bv.getLsbD axis.val
                · exfalso
                  exact hne0 ((u32_and_shl1_eq_zero_iff seen axis hax32).2 hgb)
                · rfl
              obtain ⟨j, hjlt, hjeq⟩ := (hseen axis.val hax32).1 hbit_true
              have hdistinct := hvalid.2.2.2 j (by omega) i.val hival (by omega)
              rw [← hax_get] at hdistinct
              exact hdistinct hjeq
            · rename_i hnodup
              have heq0 : (seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)) = 0#u32 := by
                rw [← hbit_eq]
                apply scalar_eq_of_val
                simpa [UScalar.val_and] using hnodup
              have hbit_false : seen.bv.getLsbD axis.val = false :=
                (u32_and_shl1_eq_zero_iff seen axis hax32).1 heq0
              have hfresh : ∀ j < i.val, (get! minor_to_major j).val ≠ axis.val := by
                intro j hj hjeq
                have ht : seen.bv.getLsbD axis.val = true := (hseen axis.val hax32).2 ⟨j, hj, hjeq⟩
                rw [hbit_false] at ht; contradiction
              step as ⟨i', hi'⟩
              refine ⟨⟨by omega, ?_, ?_, ?_⟩, by omega⟩
              · intro k hk
                show (seen.bv ||| bit.bv).getLsbD k = true ↔
                  ∃ j < i'.val, (get! minor_to_major j).val = k
                rw [BitVec.getLsbD_or, hbit_eq]
                simp only [shl1_getLsbD axis k hk, Bool.or_eq_true, decide_eq_true_eq, hseen k hk]
                constructor
                · rintro (⟨j, hj, hjeq⟩ | hke)
                  · exact ⟨j, by omega, hjeq⟩
                  · exact ⟨i.val, by omega, by rw [← hax_get, hke]⟩
                · rintro ⟨j, hj, hjeq⟩
                  by_cases hji : j < i.val
                  · left; exact ⟨j, hji, hjeq⟩
                  · right
                    have hjei : j = i.val := by omega
                    subst hjei; rw [← hax_get] at hjeq; exact hjeq.symm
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
          refine ⟨hr16, hlen, ?_, ?_⟩
          · intro j hj; exact hlt j (by omega)
          · intro j₁ hj₁ j₂ hj₂ hne; exact huniq j₁ (by omega) j₂ (by omega) hne
      · refine ⟨by scalar_tac, ?_, ?_, ?_⟩
        · intro k _
          have h0bv : U32.bv 0#u32 = 0#32 := rfl
          rw [h0bv]
          simp only [BitVec.getLsbD_zero, Bool.false_eq_true, false_iff, not_exists, not_and]
          intro j hj; scalar_tac
        · intro j hj; scalar_tac
        · intro j₁ hj₁; scalar_tac
end Rime.Xla
