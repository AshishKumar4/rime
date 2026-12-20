import RimeXla.Funs
import Rime.Canon.Slices

/-!
# Finalized XLA kernel contract and 64-byte ABI metadata derivation (`rime_xla::compile`)

Unbounded Lean 4 proofs over every Aeneas-extracted compilation-contract function in `rime-xla`:
- `parse_2d_col_major_opt`: panic-free; returns `some false` iff `[1, 0]` (row-major),
  `some true` iff `[0, 1]` (col-major), and `none` for every other slice.
- `validate_finalized_gemm_contract`: panic-free on arbitrary operand/result/alias slices; accepts
  ONLY when:
  1. `operands.length = if accumulate = None then 2 else 3` and `results.length = 1`;
  2. every operand and result is `Bf16` rank-2 with exact planned dimensions (`A`, `B`, `C`, and
     `C_in` when accumulating);
  3. `output_aliases` is EXACTLY `[{ result_index := 0, operand_index := 2 }]` iff accumulating
     (making conflicting aliases like `[(0,0),(0,2)]` impossible) and `[]` iff non-accumulating;
  4. `C` and `C_in` are strictly row-major `[1, 0]`, and `A`/`B` are legal 2D `[1, 0]`/`[0, 1]`
     matching the returned `a_col_major`/`b_col_major` booleans.
- `derive_gemm_leaf_meta`: panic-free; guarantees `_pad = [0, 0, 0]` (zero ABI tail-padding UB),
  mutually exclusive accumulation flags (`FLAG_ACCUMULATE_INPLACE` and
  `FLAG_ACCUMULATE_BF16_ROUNDED` never both set, and zero unknown flag bits), and exact physical
  transpose folding (`lda`, `ldb`, `ldc`).
-/

open Aeneas Aeneas.Std Result rime_xla Rime.Canon

namespace Rime.Xla

instance : Inhabited wire.TensorDesc :=
  ⟨{ dtype := .Bf16, dims := alloc.vec.Vec.new Std.U64, minor_to_major := alloc.vec.Vec.new Std.U32 }⟩

instance : Inhabited wire.OutputAlias :=
  ⟨{ result_index := 0#u32, operand_index := 0#u32 }⟩

/-- Exact characterization of a 2D `minor_to_major` layout slice. -/
def IsRowMajor2D (s : Slice Std.U32) : Prop :=
  s.length = 2 ∧ (get! s 0).val = 1 ∧ (get! s 1).val = 0

def IsColMajor2D (s : Slice Std.U32) : Prop :=
  s.length = 2 ∧ (get! s 0).val = 0 ∧ (get! s 1).val = 1

/-- `parse_2d_col_major_opt` never panics and recognizes strictly `[1, 0]` and `[0, 1]`. -/
@[step]
theorem parse_2d_col_major_opt_spec (layout : Slice Std.U32) :
    compile.parse_2d_col_major_opt layout ⦃ r =>
      (r = some false ↔ IsRowMajor2D layout) ∧
      (r = some true ↔ IsColMajor2D layout) ⦄ := by
  unfold compile.parse_2d_col_major_opt
  dsimp only
  by_cases hlen : Slice.len layout = 2#usize
  · simp only [hlen, ↓reduceIte]
    have hl2 : layout.length = 2 := by
      have := congrArg UScalar.val hlen; simpa [Slice.len] using this
    step as ⟨x0, hx0⟩
    have hx0' : get! layout 0 = x0 := (get!_eq layout 0 (by omega)).symm.trans hx0.symm
    by_cases h01 : x0 = 1#u32
    · simp only [h01, ↓reduceIte]
      step as ⟨x1, hx1⟩
      have hx1' : get! layout 1 = x1 := (get!_eq layout 1 (by omega)).symm.trans hx1.symm
      have hv0 : (get! layout 0).val = 1 := by rw [hx0', h01]; rfl
      by_cases h10 : x1 = 0#u32
      · simp only [h10, ↓reduceIte, WP.spec_ok]
        have hv1 : (get! layout 1).val = 0 := by rw [hx1', h10]; rfl
        exact ⟨⟨fun _ => ⟨hl2, hv0, hv1⟩, fun _ => trivial⟩,
          ⟨fun h => (by cases h), fun h => by have := h.2.1; omega⟩⟩
      · simp only [h10, ↓reduceIte]
        simp only [show ¬ (1#u32 = 0#u32) by decide, ↓reduceIte, WP.spec_ok]
        have hv1 : (get! layout 1).val ≠ 0 := by
          intro hz; exact h10 (scalar_eq_of_val (by rw [← hx1']; exact hz))
        exact ⟨⟨fun h => (by cases h), fun h => absurd h.2.2 hv1⟩,
          ⟨fun h => (by cases h), fun h => by have := h.2.1; omega⟩⟩
    · simp only [h01, ↓reduceIte]
      have hv0_ne1 : (get! layout 0).val ≠ 1 := by
        intro h1; exact h01 (scalar_eq_of_val (by rw [← hx0']; exact h1))
      by_cases h00 : x0 = 0#u32
      · simp only [h00, ↓reduceIte]
        step as ⟨x1, hx1⟩
        have hx1' : get! layout 1 = x1 := (get!_eq layout 1 (by omega)).symm.trans hx1.symm
        have hv0 : (get! layout 0).val = 0 := by rw [hx0', h00]; rfl
        by_cases h11 : x1 = 1#u32
        · simp only [h11, ↓reduceIte, WP.spec_ok]
          have hv1 : (get! layout 1).val = 1 := by rw [hx1', h11]; rfl
          exact ⟨⟨fun h => (by cases h), fun h => absurd h.2.1 hv0_ne1⟩,
            ⟨fun _ => ⟨hl2, hv0, hv1⟩, fun _ => trivial⟩⟩
        · simp only [h11, ↓reduceIte, WP.spec_ok]
          have hv1 : (get! layout 1).val ≠ 1 := by
            intro h1; exact h11 (scalar_eq_of_val (by rw [← hx1']; exact h1))
          exact ⟨⟨fun h => (by cases h), fun h => absurd h.2.1 hv0_ne1⟩,
            ⟨fun h => (by cases h), fun h => absurd h.2.2 hv1⟩⟩
      · simp only [h00, ↓reduceIte, WP.spec_ok]
        have hv0_ne0 : (get! layout 0).val ≠ 0 := by
          intro h0; exact h00 (scalar_eq_of_val (by rw [← hx0']; exact h0))
        exact ⟨⟨fun h => (by cases h), fun h => absurd h.2.1 hv0_ne1⟩,
          ⟨fun h => (by cases h), fun h => absurd h.2.1 hv0_ne0⟩⟩
  · simp only [hlen, ↓reduceIte, WP.spec_ok]
    have hlne : layout.length ≠ 2 := by
      intro hl; apply hlen; apply scalar_eq_of_val; simpa [Slice.len] using hl
    exact ⟨⟨fun h => (by cases h), fun h => absurd h.1 hlne⟩,
      ⟨fun h => (by cases h), fun h => absurd h.1 hlne⟩⟩

/-- Predicate: `desc` is a rank-2 `Bf16` tensor with exact extents `[rows, cols]`. -/
def MatchesBf162D (desc : wire.TensorDesc) (rows cols : Std.U64) : Prop :=
  desc.dtype = wire.Dtype.Bf16 ∧
  desc.dims.length = 2 ∧
  desc.dims.val[0]! = rows ∧
  desc.dims.val[1]! = cols

@[step]
private theorem tensor_matches_bf16_2d_spec (desc : wire.TensorDesc) (rows cols : Std.U64) :
    compile.tensor_matches_bf16_2d desc rows cols ⦃ ok_m =>
      ok_m = true ↔ MatchesBf162D desc rows cols ⦄ := by
  unfold compile.tensor_matches_bf16_2d
  cases hdt : desc.dtype <;> simp only [WP.spec_ok, MatchesBf162D, hdt]
  all_goals try (simp; done)
  by_cases hl : alloc.vec.Vec.len desc.dims = 2#usize
  · simp only [hl, ↓reduceIte]
    have hl2 : desc.dims.length = 2 := by
      have := congrArg UScalar.val hl; simpa [alloc.vec.Vec.len] using this
    have hvl : desc.dims.val.length = 2 := hl2
    step as ⟨d0, hd0⟩
    have hd0' : desc.dims.val[0]! = d0 := (getElem!_pos desc.dims.val 0 (by omega)).trans hd0.symm
    by_cases h0 : d0 = rows
    · simp only [h0, ↓reduceIte]
      step as ⟨d1, hd1⟩
      have hd1' : desc.dims.val[1]! = d1 := (getElem!_pos desc.dims.val 1 (by omega)).trans hd1.symm
      rw [hd0', hd1', h0]
      constructor
      · intro h1; exact ⟨hl2, rfl, by simpa using h1⟩
      · intro ⟨_, _, h1⟩; simpa using h1
    · simp only [h0, ↓reduceIte, WP.spec_ok]
      constructor
      · intro hf; cases hf
      · intro ⟨_, hr, _⟩; rw [hd0'] at hr; exact absurd hr h0
  · simp only [hl, ↓reduceIte, WP.spec_ok]
    have hlne : desc.dims.length ≠ 2 := by
      intro h; apply hl; apply scalar_eq_of_val; simpa [alloc.vec.Vec.len] using h
    constructor
    · intro hf; cases hf
    · intro ⟨_, h2, _, _⟩; exact absurd h2 hlne

/-- Boolean helper indicating whether `acc` accumulates into `C`. -/
def hasAccumulate : wire.AccumulateMode → Bool
  | .None => false
  | .InplaceFp32 => true
  | .ResidualBf16 => true

/-- Complete finalized BF16 GEMM contract sound under `validate_finalized_gemm_contract`. -/
def ValidFinalizedGemmContract
    (operands results : Slice wire.TensorDesc) (output_aliases : Slice wire.OutputAlias)
    (m n k : Std.U64) (ta tb : Bool) (acc : wire.AccumulateMode)
    (out : compile.FinalizedGemmLayouts) : Prop :=
  let has_acc := hasAccumulate acc
  operands.length = (if has_acc then 3 else 2) ∧
  results.length = 1 ∧
  MatchesBf162D (get! operands 0) (if ta then k else m) (if ta then m else k) ∧
  MatchesBf162D (get! operands 1) (if tb then n else k) (if tb then k else n) ∧
  MatchesBf162D (get! results 0) m n ∧
  (if out.a_col_major then IsColMajor2D (alloc.vec.Vec.deref (get! operands 0).minor_to_major)
   else IsRowMajor2D (alloc.vec.Vec.deref (get! operands 0).minor_to_major)) ∧
  (if out.b_col_major then IsColMajor2D (alloc.vec.Vec.deref (get! operands 1).minor_to_major)
   else IsRowMajor2D (alloc.vec.Vec.deref (get! operands 1).minor_to_major)) ∧
  IsRowMajor2D (alloc.vec.Vec.deref (get! results 0).minor_to_major) ∧
  (has_acc = true →
    MatchesBf162D (get! operands 2) m n ∧
    IsRowMajor2D (alloc.vec.Vec.deref (get! operands 2).minor_to_major) ∧
    output_aliases.length = 1 ∧
    (get! output_aliases 0).result_index = 0#u32 ∧
    (get! output_aliases 0).operand_index = 2#u32) ∧
  (has_acc = false → output_aliases.length = 0)

private theorem ok_err_vacuous {P : compile.FinalizedGemmLayouts → Prop}
    (f : compile.GemmContractFault) :
    (ok (core.result.Result.Err f) : Result (core.result.Result compile.FinalizedGemmLayouts
      compile.GemmContractFault)) ⦃ r => ∀ out, r = core.result.Result.Ok out → P out ⦄ := by
  simp only [WP.spec_ok]
  intro _ h; cases h

/-- `validate_finalized_gemm_contract` never panics on ANY inputs and returns `Ok layouts` ONLY
when every finalized operand/result shape, dtype, layout, and exact output-alias invariant holds. -/
theorem validate_finalized_gemm_contract_spec
    (operands results : Slice wire.TensorDesc) (output_aliases : Slice wire.OutputAlias)
    (m n k : Std.U64) (ta tb : Bool) (acc : wire.AccumulateMode) :
    compile.validate_finalized_gemm_contract operands results output_aliases m n k ta tb acc ⦃ r =>
      ∀ out, r = core.result.Result.Ok out →
        ValidFinalizedGemmContract operands results output_aliases m n k ta tb acc out ⦄ := by
  unfold compile.validate_finalized_gemm_contract
  have hta_spec : (if ta then ok (k, m) else ok (m, k)) ⦃ p =>
      p.1 = (if ta then k else m) ∧ p.2 = (if ta then m else k) ⦄ := by
    cases ta <;> simp [WP.spec_ok]
  have htb_spec : (if tb then ok (n, k) else ok (k, n)) ⦃ p =>
      p.1 = (if tb then n else k) ∧ p.2 = (if tb then k else n) ⦄ := by
    cases tb <;> simp [WP.spec_ok]
  cases acc with
  | None =>
    dsimp only
    rw [bind_ok, if_neg' (by decide : ¬ ¬ (true = true)), bind_ok]
    by_cases hop : (Slice.len operands != 2#usize) = true
    · rw [if_pos' hop]; exact ok_err_vacuous _
    · rw [if_neg' hop]
      have hoplen : operands.length = 2 := by scalar_tac
      by_cases hres : (Slice.len results != 1#usize) = true
      · rw [if_pos' hres]; exact ok_err_vacuous _
      · rw [if_neg' hres]
        have hreslen : results.length = 1 := by scalar_tac
        step with hta_spec as ⟨a_rows, a_cols, har, hac⟩
        step with htb_spec as ⟨b_rows, b_cols, hbr, hbc⟩
        subst har hac hbr hbc
        step as ⟨td0, htd0⟩
        have htd0' : td0 = get! operands 0 := by rw [htd0]; exact get!_eq operands 0 (by omega)
        step with tensor_matches_bf16_2d_spec td0 _ _ as ⟨b1, hb1⟩
        cases b1
        · rw [if_neg' (by decide)]; exact ok_err_vacuous _
        · rw [if_pos' rfl]
          step as ⟨td1, htd1⟩
          have htd1' : td1 = get! operands 1 := by rw [htd1]; exact get!_eq operands 1 (by omega)
          step with tensor_matches_bf16_2d_spec td1 _ _ as ⟨b2, hb2⟩
          cases b2
          · rw [if_neg' (by decide)]; exact ok_err_vacuous _
          · rw [if_pos' rfl]
            step as ⟨td2, htd2⟩
            have htd2' : td2 = get! results 0 := by rw [htd2]; exact get!_eq results 0 (by omega)
            step with tensor_matches_bf16_2d_spec td2 m n as ⟨b3, hb3⟩
            cases b3
            · rw [if_neg' (by decide)]; exact ok_err_vacuous _
            · rw [if_pos' rfl, if_neg' (not_not_intro trivial)]
              step as ⟨b4, hb4⟩
              cases b4
              · rw [if_neg' (by decide)]; exact ok_err_vacuous _
              · rw [if_pos' rfl]
                have hoalen : output_aliases.length = 0 := hb4.symm ▸ rfl
                step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td0.minor_to_major)
                  as ⟨o0, ho0r, ho0c⟩
                cases o0 with
                | none => dsimp only; exact ok_err_vacuous _
                | some v0 =>
                  dsimp only
                  step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td1.minor_to_major)
                    as ⟨o1, ho1r, ho1c⟩
                  cases o1 with
                  | none => dsimp only; exact ok_err_vacuous _
                  | some v1 =>
                    dsimp only
                    step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td2.minor_to_major)
                      as ⟨o2, ho2r, _⟩
                    cases o2 with
                    | none => dsimp only; exact ok_err_vacuous _
                    | some b5 =>
                      dsimp only
                      cases b5
                      · rw [if_neg' (by decide), if_neg' (not_not_intro trivial)]
                        simp only [WP.spec_ok]
                        intro out hout
                        injection hout with heq; subst heq
                        rw [htd0'] at hb1 ho0r ho0c
                        rw [htd1'] at hb2 ho1r ho1c
                        rw [htd2'] at hb3 ho2r
                        refine ⟨by simp [hasAccumulate, hoplen], hreslen, hb1.1 rfl, hb2.1 rfl,
                          hb3.1 rfl, ?_, ?_, ho2r.1 rfl, (fun h => by cases h), fun _ => hoalen⟩
                        · cases v0
                          · exact ho0r.1 rfl
                          · exact ho0c.1 rfl
                        · cases v1
                          · exact ho1r.1 rfl
                          · exact ho1c.1 rfl
                      · rw [if_pos' rfl]; exact ok_err_vacuous _
  | InplaceFp32 | ResidualBf16 =>
    dsimp only
    rw [bind_ok, if_pos' (by decide : ¬ (false = true)), bind_ok]
    by_cases hop : (Slice.len operands != 3#usize) = true
    · rw [if_pos' hop]; exact ok_err_vacuous _
    · rw [if_neg' hop]
      have hoplen : operands.length = 3 := by scalar_tac
      by_cases hres : (Slice.len results != 1#usize) = true
      · rw [if_pos' hres]; exact ok_err_vacuous _
      · rw [if_neg' hres]
        have hreslen : results.length = 1 := by scalar_tac
        step with hta_spec as ⟨a_rows, a_cols, har, hac⟩
        step with htb_spec as ⟨b_rows, b_cols, hbr, hbc⟩
        subst har hac hbr hbc
        step as ⟨td0, htd0⟩
        have htd0' : td0 = get! operands 0 := by rw [htd0]; exact get!_eq operands 0 (by omega)
        step with tensor_matches_bf16_2d_spec td0 _ _ as ⟨b1, hb1⟩
        cases b1
        · rw [if_neg' (by decide)]; exact ok_err_vacuous _
        · rw [if_pos' rfl]
          step as ⟨td1, htd1⟩
          have htd1' : td1 = get! operands 1 := by rw [htd1]; exact get!_eq operands 1 (by omega)
          step with tensor_matches_bf16_2d_spec td1 _ _ as ⟨b2, hb2⟩
          cases b2
          · rw [if_neg' (by decide)]; exact ok_err_vacuous _
          · rw [if_pos' rfl]
            step as ⟨td2, htd2⟩
            have htd2' : td2 = get! results 0 := by rw [htd2]; exact get!_eq results 0 (by omega)
            step with tensor_matches_bf16_2d_spec td2 m n as ⟨b3, hb3⟩
            cases b3
            · rw [if_neg' (by decide)]; exact ok_err_vacuous _
            · rw [if_pos' rfl, if_pos' (by decide : ¬ (false = true))]
              step as ⟨td3, htd3⟩
              have htd3' : td3 = get! operands 2 := by rw [htd3]; exact get!_eq operands 2 (by omega)
              step with tensor_matches_bf16_2d_spec td3 m n as ⟨b4, hb4⟩
              cases b4
              · rw [if_neg' (by decide)]; exact ok_err_vacuous _
              · rw [if_pos' rfl]
                by_cases hoa : (Slice.len output_aliases != 1#usize) = true
                · rw [if_pos' hoa]; exact ok_err_vacuous _
                · rw [if_neg' hoa]
                  have hoalen : output_aliases.length = 1 := by scalar_tac
                  step as ⟨oa, hoa_eq⟩
                  have hoa' : oa = get! output_aliases 0 := by
                    rw [hoa_eq]; exact get!_eq output_aliases 0 (by omega)
                  by_cases hr0 : (oa.result_index != 0#u32) = true
                  · rw [if_pos' hr0]; exact ok_err_vacuous _
                  · rw [if_neg' hr0]
                    have hr0' : oa.result_index = 0#u32 := by scalar_tac
                    by_cases ho2 : (oa.operand_index != 2#u32) = true
                    · rw [if_pos' ho2]; exact ok_err_vacuous _
                    · rw [if_neg' ho2]
                      have ho2' : oa.operand_index = 2#u32 := by scalar_tac
                      step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td0.minor_to_major)
                        as ⟨o0, ho0r, ho0c⟩
                      cases o0 with
                      | none => dsimp only; exact ok_err_vacuous _
                      | some v0 =>
                        dsimp only
                        step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td1.minor_to_major)
                          as ⟨o1, ho1r, ho1c⟩
                        cases o1 with
                        | none => dsimp only; exact ok_err_vacuous _
                        | some v1 =>
                          dsimp only
                          step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td2.minor_to_major)
                            as ⟨o2, ho2r, _⟩
                          cases o2 with
                          | none => dsimp only; exact ok_err_vacuous _
                          | some b5 =>
                            dsimp only
                            cases b5
                            · rw [if_neg' (by decide), if_pos' (by decide : ¬ (false = true))]
                              step with parse_2d_col_major_opt_spec (alloc.vec.Vec.deref td3.minor_to_major)
                                as ⟨o3, ho3r, _⟩
                              cases o3 with
                              | none => dsimp only; exact ok_err_vacuous _
                              | some b6 =>
                                dsimp only
                                cases b6
                                · rw [if_neg' (by decide)]
                                  simp only [WP.spec_ok]
                                  intro out hout
                                  injection hout with heq; subst heq
                                  rw [htd0'] at hb1 ho0r ho0c
                                  rw [htd1'] at hb2 ho1r ho1c
                                  rw [htd2'] at hb3 ho2r
                                  rw [htd3'] at hb4 ho3r
                                  rw [hoa'] at hr0' ho2'
                                  refine ⟨by simp [hasAccumulate, hoplen], hreslen, hb1.1 rfl,
                                    hb2.1 rfl, hb3.1 rfl, ?_, ?_, ho2r.1 rfl,
                                    fun _ => ⟨hb4.1 rfl, ho3r.1 rfl, hoalen, hr0', ho2'⟩,
                                    (fun h => by cases h)⟩
                                  · cases v0
                                    · exact ho0r.1 rfl
                                    · exact ho0c.1 rfl
                                  · cases v1
                                    · exact ho1r.1 rfl
                                    · exact ho1c.1 rfl
                                · rw [if_pos' rfl]; exact ok_err_vacuous _
                            · rw [if_pos' rfl]; exact ok_err_vacuous _

/-- `derive_gemm_leaf_meta` never panics and guarantees:
- zero-initialized 12-byte `_pad = [0, 0, 0]` (zero HostValue ABI padding UB);
- no unknown flag bits (`flags &&& ~~~15#u32 = 0#u32`) and mutually exclusive accumulation bits
  (`(flags &&& 9#u32) ≠ 9#u32`);
- exact physical transpose XOR folding and strides (`lda`, `ldb`, `ldc`). -/
theorem derive_gemm_leaf_meta_spec
    (m n k : Std.U64) (ta tb : Bool) (acc : wire.AccumulateMode) (a_col b_col : Bool) :
    compile.derive_gemm_leaf_meta m n k ta tb acc a_col b_col ⦃ lm =>
      lm.m = m ∧ lm.n = n ∧ lm.k = k ∧
      lm.lda = (if ta ^^ a_col then m else k) ∧
      lm.ldb = (if tb ^^ b_col then k else n) ∧
      lm.ldc = n ∧
      lm._pad = Array.repeat 3#usize 0#u32 ∧
      (lm.flags &&& 4294967280#u32) = 0#u32 ∧
      (lm.flags &&& 9#u32) ≠ 9#u32 ∧
      ((lm.flags &&& 1#u32) = 1#u32 ↔ acc = wire.AccumulateMode.InplaceFp32) ∧
      ((lm.flags &&& 8#u32) = 8#u32 ↔ acc = wire.AccumulateMode.ResidualBf16) ∧
      ((lm.flags &&& 2#u32) = 2#u32 ↔ (ta ^^ a_col) = true) ∧
      ((lm.flags &&& 4#u32) = 4#u32 ↔ (tb ^^ b_col) = true) ⦄ := by
  unfold compile.derive_gemm_leaf_meta
  have hacc : (match acc with
      | wire.AccumulateMode.None => ok 0#u32
      | wire.AccumulateMode.InplaceFp32 => rime_ptx.leaf.FLAG_ACCUMULATE_INPLACE
      | wire.AccumulateMode.ResidualBf16 => rime_ptx.leaf.FLAG_ACCUMULATE_BF16_ROUNDED) ⦃ v =>
        v = match acc with
          | .None => 0#u32 | .InplaceFp32 => 1#u32 | .ResidualBf16 => 8#u32 ⦄ := by
    cases acc
    · simp [WP.spec_ok]
    · unfold rime_ptx.leaf.FLAG_ACCUMULATE_INPLACE
      step as ⟨v, _, hbv⟩; rw [UScalar.eq_equiv_bv_eq, hbv]; decide
    · unfold rime_ptx.leaf.FLAG_ACCUMULATE_BF16_ROUNDED
      step as ⟨v, _, hbv⟩; rw [UScalar.eq_equiv_bv_eq, hbv]; decide
  have hta : (if ta ^^ a_col then rime_ptx.leaf.FLAG_TRANSPOSE_A else ok 0#u32) ⦃ v =>
      v = if ta ^^ a_col then 2#u32 else 0#u32 ⦄ := by
    cases h : (ta ^^ a_col) <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    unfold rime_ptx.leaf.FLAG_TRANSPOSE_A
    step as ⟨v, _, hbv⟩; rw [UScalar.eq_equiv_bv_eq, hbv]; decide
  have htb : (if tb ^^ b_col then rime_ptx.leaf.FLAG_TRANSPOSE_B else ok 0#u32) ⦃ v =>
      v = if tb ^^ b_col then 4#u32 else 0#u32 ⦄ := by
    cases h : (tb ^^ b_col) <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    unfold rime_ptx.leaf.FLAG_TRANSPOSE_B
    step as ⟨v, _, hbv⟩; rw [UScalar.eq_equiv_bv_eq, hbv]; decide
  step with hacc as ⟨facc, hfacc⟩
  step with hta as ⟨fta, hfta⟩
  step with htb as ⟨ftb, hftb⟩
  subst hfacc hfta hftb
  cases acc <;> cases ta <;> cases tb <;> cases a_col <;> cases b_col <;>
    simp (config := { decide := true }) [lift, WP.spec_ok]

end Rime.Xla
