import RimePtx.Funs
import Rime.Ptx.Legalize

/-!
# Row-reduction legality (`rime_ptx::codegen::reduction`)

Unbounded Lean 4 proofs over the Aeneas-extracted certifying reduction validator
`validate_reduction_spec`:
- Panic-free for ALL `ReductionSpec` inputs.
- Every accepted `ReductionLayout` guarantees warp-aligned `threads_per_block ∈ [32, 1024]`,
  `warps_per_block = threads_per_block / 32`, 128-byte-aligned `smem_bytes >= warps * 8`,
  weight/bias kind legality, scalar-reduction plain-epilogue legality, and SM89+ FP8 conversion
  hardware legality for `RowQuantizeFp8E4M3`.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

private theorem u32_and_not_127 (x : U32) :
    (x &&& (~~~ 127#u32)).val = x.val / 128 * 128 := by
  have hnot : (~~~ 127#u32).val = 4294967168 := by decide
  rw [UScalar.val_and, hnot]
  have hxlt : x.val < 2 ^ 32 := by scalar_tac
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_and]
  have hdiv : (x.val / 128 * 128).testBit k = (decide (7 ≤ k) && x.val.testBit k) := by
    have h128 : (128 : ℕ) = 2 ^ 7 := rfl
    rw [h128, Nat.mul_comm, Nat.testBit_two_pow_mul]
    by_cases hk : 7 ≤ k
    · simp only [hk, decide_true, Bool.true_and]
      rw [Nat.testBit_div_two_pow, Nat.sub_add_cancel hk]
    · simp [hk]
  rw [hdiv]
  by_cases hk32 : k < 32
  · have hmask : (4294967168 : ℕ).testBit k = decide (7 ≤ k) := by
      have : ∀ j < 32, (4294967168 : ℕ).testBit j = decide (7 ≤ j) := by decide
      exact this k hk32
    rw [hmask, Bool.and_comm]
  · have hx0 : x.val.testBit k = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le hxlt (Nat.pow_le_pow_right (by omega) (by omega)))
    simp [hx0]

@[step]
private theorem align_up_128_spec (v : U32) (hv : v.val ≤ 256) :
    codegen.ir.align_up v 128#u32 ⦃ s => s.val % 128 = 0 ∧ v.val ≤ s.val ⦄ := by
  unfold codegen.ir.align_up
  simp only [show ¬ (128#u32 ≤ 1#u32) by decide, ↓reduceIte]
  step as ⟨i, hi⟩
  have hi127 : i = 127#u32 := by scalar_tac
  subst hi127
  simp only [lift, bind_ok, WP.spec_ok]
  have hsat : (core.num.U32.saturating_add v 127#u32).val = v.val + 127 := by
    unfold core.num.U32.saturating_add UScalar.saturating_add
    simp only [UScalar.val, BitVec.toNat_ofNat, UScalar.max_UScalarTy_U32_eq, U32.max_eq]
    change Min.min 4294967295 (v.val + 127) % 4294967296 = v.val + 127
    rw [Nat.min_eq_right (by omega)]
    exact Nat.mod_eq_of_lt (by omega)
  rw [u32_and_not_127, hsat]
  omega

private theorem supports_fp8_cvt_eq_ok (sm : rime_ptx.rime_facts.TargetSm) :
    ∃ b, codegen.reduction.supports_fp8_cvt sm = ok b ∧
      (b = true → codegen.legalize.dtype_supported_on sm .F8E4M3 = ok true) := by
  cases sm <;> (refine ⟨_, rfl, fun h => ?_⟩; first | exact absurd h (by decide) | simp [codegen.legalize.dtype_supported_on])

/-- `validate_reduction_spec` never panics, and every accepted `ReductionLayout` satisfies every
thread, warp, SMEM, weight/bias, epilogue, and FP8 target-SM hardware invariant. -/
theorem validate_reduction_spec_sound (spec : codegen.reduction.ReductionSpec) :
    codegen.reduction.validate_reduction_spec spec ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok lay =>
        lay.threads_per_block = spec.threads_per_block ∧
        32 ≤ lay.threads_per_block.val ∧
        lay.threads_per_block.val ≤ 1024 ∧
        lay.threads_per_block.val % 32 = 0 ∧
        lay.warps_per_block.val = lay.threads_per_block.val / 32 ∧
        1 ≤ lay.warps_per_block.val ∧ lay.warps_per_block.val ≤ 32 ∧
        lay.smem_bytes.val % 128 = 0 ∧
        lay.warps_per_block.val * 8 ≤ lay.smem_bytes.val ∧
        (spec.has_weight = true →
          spec.kind = .RmsNorm ∨ spec.kind = .LayerNorm) ∧
        (spec.has_bias = true → spec.kind = .LayerNorm) ∧
        ((spec.kind = .RowSum ∨ spec.kind = .RowMax) →
          spec.epilogue = .Plain) ∧
        (spec.epilogue = .RowQuantizeFp8E4M3 →
          codegen.legalize.dtype_supported_on spec.target_sm .F8E4M3 = ok true) ⦄ := by
  unfold codegen.reduction.validate_reduction_spec
  rcases spec with ⟨sm, kind, io_dt, ep, hw, hb, hr, acc, pdl, tpb, rwh⟩
  dsimp only
  by_cases h0 : tpb = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    step as ⟨bm, hbm⟩
    cases bm
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      by_cases hgt : tpb > 1024#u32
      · simp only [hgt, ↓reduceIte, WP.spec_ok]
      · simp only [hgt, ↓reduceIte]
        have htpb_lo : 32 ≤ tpb.val := by
          have hmod : tpb.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
          have hpos : 0 < tpb.val := by scalar_tac
          omega
        have htpb_hi : tpb.val ≤ 1024 := by scalar_tac
        have htpb_mod : tpb.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
        obtain ⟨bfp8, hfp8_eq, hfp8_imp⟩ := supports_fp8_cvt_eq_ok sm
        let LayOk (lay : codegen.reduction.ReductionLayout) : Prop :=
          lay.threads_per_block = tpb ∧
          32 ≤ lay.threads_per_block.val ∧
          lay.threads_per_block.val ≤ 1024 ∧
          lay.threads_per_block.val % 32 = 0 ∧
          lay.warps_per_block.val = lay.threads_per_block.val / 32 ∧
          1 ≤ lay.warps_per_block.val ∧ lay.warps_per_block.val ≤ 32 ∧
          lay.smem_bytes.val % 128 = 0 ∧
          lay.warps_per_block.val * 8 ≤ lay.smem_bytes.val
        let lay_tail : Result (core.result.Result codegen.reduction.ReductionLayout codegen.reduction.ReductionSpecError) := do
          let warps ← tpb / 32#u32
          let i ← warps * 2#u32
          let i1 ← i * 4#u32
          let smem_bytes ← codegen.ir.align_up i1 128#u32
          ok (core.result.Result.Ok
            { threads_per_block := tpb, warps_per_block := warps, smem_bytes := smem_bytes })
        have hlay_ok :
            lay_tail ⦃ r => match r with | .Err _ => True | .Ok lay => LayOk lay ⦄ := by
          dsimp only [lay_tail, LayOk]
          step as ⟨warps, hwarps⟩
          step as ⟨i, hi⟩
          step as ⟨i1, hi1⟩
          step as ⟨smem, hsmem1, hsmem2⟩
          exact ⟨htpb_lo, htpb_hi, htpb_mod, by omega, by omega, by omega, hsmem1, by omega⟩
        let fp8_tail (re : codegen.reduction.ReductionEpilogue) :
            Result (core.result.Result codegen.reduction.ReductionLayout codegen.reduction.ReductionSpecError) := do
          let b5 ← match re with
            | codegen.reduction.ReductionEpilogue.Plain => ok false
            | codegen.reduction.ReductionEpilogue.SiluGate => ok false
            | codegen.reduction.ReductionEpilogue.RowQuantizeFp8E4M3 => ok true
          if b5 = true then do
            let b6 ← codegen.reduction.supports_fp8_cvt sm
            if b6 = true then lay_tail
            else ok (core.result.Result.Err codegen.reduction.ReductionSpecError.Fp8QuantizeRequiresSm89OrNewer)
          else lay_tail
        have hfp8_ok : ∀ (re : codegen.reduction.ReductionEpilogue),
            fp8_tail re ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok lay =>
                LayOk lay ∧
                (re = .RowQuantizeFp8E4M3 →
                  codegen.legalize.dtype_supported_on sm .F8E4M3 = ok true) ⦄ := by
          intro re
          dsimp only [fp8_tail]
          cases re with
          | Plain =>
            simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_mono hlay_ok; intro r hr; cases r with
            | Err _ => trivial
            | Ok lay => exact ⟨hr, fun h => by cases h⟩
          | SiluGate =>
            simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_mono hlay_ok; intro r hr; cases r with
            | Err _ => trivial
            | Ok lay => exact ⟨hr, fun h => by cases h⟩
          | RowQuantizeFp8E4M3 =>
            simp only [bind_ok, ↓reduceIte, hfp8_eq]
            cases bfp8
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              apply WP.spec_mono hlay_ok; intro r hr; cases r with
              | Err _ => trivial
              | Ok lay => exact ⟨hr, fun _ => hfp8_imp rfl⟩
        let scalar_tail (rk : codegen.reduction.ReductionKind) :
            Result (core.result.Result codegen.reduction.ReductionLayout codegen.reduction.ReductionSpecError) := do
          let b3 ← match rk with
            | codegen.reduction.ReductionKind.RmsNorm => ok false
            | codegen.reduction.ReductionKind.LayerNorm => ok false
            | codegen.reduction.ReductionKind.RowSoftmax => ok false
            | codegen.reduction.ReductionKind.RowSum => ok true
            | codegen.reduction.ReductionKind.RowMax => ok true
          if b3 = true then do
            let (re, b4) ← match ep with
              | codegen.reduction.ReductionEpilogue.Plain =>
                  ok (codegen.reduction.ReductionEpilogue.Plain, true)
              | codegen.reduction.ReductionEpilogue.SiluGate =>
                  ok (codegen.reduction.ReductionEpilogue.SiluGate, false)
              | codegen.reduction.ReductionEpilogue.RowQuantizeFp8E4M3 =>
                  ok (codegen.reduction.ReductionEpilogue.RowQuantizeFp8E4M3, false)
            if b4 = true then fp8_tail re
            else ok (core.result.Result.Err codegen.reduction.ReductionSpecError.EpilogueUnsupportedForScalarReduction)
          else fp8_tail ep
        have hscalar_ok : ∀ (rk : codegen.reduction.ReductionKind),
            scalar_tail rk ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok lay =>
                LayOk lay ∧
                ((rk = .RowSum ∨ rk = .RowMax) → ep = .Plain) ∧
                (ep = .RowQuantizeFp8E4M3 →
                  codegen.legalize.dtype_supported_on sm .F8E4M3 = ok true) ⦄ := by
          intro rk
          dsimp only [scalar_tail]
          cases rk with
          | RmsNorm | LayerNorm | RowSoftmax =>
            simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_mono (hfp8_ok ep); intro r hr; cases r with
            | Err _ => trivial
            | Ok lay => exact ⟨hr.1, (fun h => by rcases h with h | h <;> cases h), hr.2⟩
          | RowSum | RowMax =>
            simp only [bind_ok, ↓reduceIte]
            cases ep with
            | Plain =>
              simp only [bind_ok]
              show (if true = true then fp8_tail .Plain else _) ⦃ _ ⦄
              simp only [↓reduceIte]
              apply WP.spec_mono (hfp8_ok .Plain); intro r hr; cases r with
              | Err _ => trivial
              | Ok lay => exact ⟨hr.1, (fun _ => trivial), hr.2⟩
            | SiluGate | RowQuantizeFp8E4M3 =>
              simp only [bind_ok]
              show (if false = true then _ else ok _) ⦃ _ ⦄
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        cases hw with
        | true =>
          simp only [↓reduceIte]
          cases kind with
          | RmsNorm =>
            simp only [bind_ok]
            show (if true = true then _ else _) ⦃ _ ⦄
            simp only [↓reduceIte]
            cases hb with
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte]
              apply WP.spec_mono (hscalar_ok .RmsNorm); intro r hr; cases r with
              | Err _ => trivial
              | Ok lay =>
                obtain ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩, hse, hfp⟩ := hr
                exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, by simp, by simp, hse, hfp⟩
            | true =>
              simp only [↓reduceIte, bind_ok, Bool.false_eq_true, WP.spec_ok]
          | LayerNorm =>
            simp only [bind_ok]
            show (if true = true then _ else _) ⦃ _ ⦄
            simp only [↓reduceIte]
            cases hb with
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte]
              apply WP.spec_mono (hscalar_ok .LayerNorm); intro r hr; cases r with
              | Err _ => trivial
              | Ok lay =>
                obtain ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩, hse, hfp⟩ := hr
                exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, by simp, by simp, hse, hfp⟩
            | true =>
              simp only [↓reduceIte, bind_ok, Bool.false_eq_true]
              apply WP.spec_mono (hfp8_ok ep); intro r hr; cases r with
              | Err _ => trivial
              | Ok lay =>
                obtain ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩, hfp⟩ := hr
                exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, by simp, by simp,
                  (fun h => by rcases h with h | h <;> cases h), hfp⟩
          | RowSoftmax | RowSum | RowMax =>
            simp only [bind_ok]
            show (if false = true then _ else ok _) ⦃ _ ⦄
            simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          cases hb with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_mono (hscalar_ok kind); intro r hr; cases r with
            | Err _ => trivial
            | Ok lay =>
              obtain ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩, hse, hfp⟩ := hr
              exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, by simp, by simp, hse, hfp⟩
          | true =>
            simp only [↓reduceIte]
            cases kind with
            | LayerNorm =>
              simp only [bind_ok]
              apply WP.spec_mono (hscalar_ok .LayerNorm); intro r hr; cases r with
              | Err _ => trivial
              | Ok lay =>
                obtain ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩, hse, hfp⟩ := hr
                exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, by simp, by simp, hse, hfp⟩
            | RmsNorm | RowSoftmax | RowSum | RowMax =>
              simp only [bind_ok]
              show (if false = true then _ else ok _) ⦃ _ ⦄
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

end Rime.Ptx
