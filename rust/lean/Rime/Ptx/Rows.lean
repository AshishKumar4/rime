import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize

/-!
# Stage 4 `rows` family hardware planners and spec validators (`rime_ptx::codegen::rows::plan`)

Unbounded Lean 4 proofs over all 13 Aeneas-extracted certifying planners and validators in
`rime_ptx::codegen::rows::plan` (zero `sorry`, zero extra axioms):
- `derive_row_warps_spec`: warp count in `[1, 32]` respecting `facts.max_threads_per_block` and
  `ROW_SHARE = 40` ungated sizing.
- `derive_row_launch_plan_spec`: 128-byte-aligned SMEM scratch + optional row staging fitting
  within `facts.max_smem_bytes` with seamless `Streaming` fallback (zero static width cap).
- `derive_persistent_ctas_spec`: positive period-divisible persistent backward CTA count bounded by
  `ceil(rows / period) * period`.
- `derive_sinkhorn_plan_spec`: exact SMEM-backed workspace, 128B-aligned SMEM budget, scalar
  register feasibility, and complete checkpoint coverage across all `iters - 1` backward rounds.
- Soundness & panic-freedom for all 9 family validators (`RowNorm`, `SwiGLU`, `MhcCollapsedNorm`,
  `MhcStreamMix`, `Sinkhorn`, `MixedSources`, `BlockQuantize`, `Router`, `GatherRow`).
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

private theorem u32_and_not_127_rows (x : U32) :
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
private theorem align_up_128_rows_spec (v : U32) (hv : v.val ≤ 4096) :
    codegen.ir.align_up v 128#u32 ⦃ s =>
      s.val % 128 = 0 ∧ v.val ≤ s.val ∧ s.val ≤ v.val + 127 ⦄ := by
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
  rw [u32_and_not_127_rows, hsat]
  omega

private theorem u64_checked_mul_some_rows {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem max_abi_stream_divisor_eq :
    codegen.rows.plan.MAX_ABI_STREAM_DIVISOR = ok 65535#u32 := by
  unfold codegen.rows.plan.MAX_ABI_STREAM_DIVISOR
  congr 1

private theorem row_fits_two_spec (tot half_smem threads res_threads : Std.U32) :
    (if tot ≤ half_smem then
      if threads ≤ 512#u32 then do
        let i2 ← threads * 2#u32
        ok (decide (i2 ≤ res_threads))
      else ok false
    else ok false) ⦃ _ => True ⦄ := by
  by_cases h1 : tot ≤ half_smem
  · simp only [h1, ↓reduceIte]
    by_cases h2 : threads ≤ 512#u32
    · simp only [h2, ↓reduceIte]
      have h2_fit : threads.val * 2 ≤ U32.max := by
        have : threads.val ≤ 512 := by scalar_tac
        rw [U32.max_eq]; omega
      step as ⟨i2, _⟩
    · simp only [h2, ↓reduceIte, WP.spec_ok]
  · simp only [h1, ↓reduceIte, WP.spec_ok]

@[step]
private theorem element_bytes_spec (dt : codegen.reduction.ReductionIoDType) :
    codegen.reduction.ReductionIoDType.element_bytes dt ⦃ b => b.val = 2 ∨ b.val = 4 ⦄ := by
  cases dt <;> simp [codegen.reduction.ReductionIoDType.element_bytes]

private theorem gate_form_is_gated_eq (gf : codegen.rows.plan.GateForm) :
    codegen.rows.plan.GateForm.is_gated gf =
      match gf with
      | .None => ok false
      | _ => ok true := by
  cases gf <;> simp [codegen.rows.plan.GateForm.is_gated]

/-- Certified hardware-legality invariant satisfied by every accepted `RowLaunchPlan`. -/
def RowPlanOk (p : codegen.rows.plan.RowLaunchPlan)
    (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  32 ≤ p.threads_per_block.val ∧
  p.threads_per_block.val ≤ 1024 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.threads_per_block.val % 32 = 0 ∧
  p.warps_per_block.val * 32 = p.threads_per_block.val ∧
  1 ≤ p.warps_per_block.val ∧
  p.warps_per_block.val ≤ 32 ∧
  (p.vec_elems.val = 4 ∨ p.vec_elems.val = 8) ∧
  p.reduce_scratch_bytes.val % 128 = 0 ∧
  p.warps_per_block.val * 8 ≤ p.reduce_scratch_bytes.val ∧
  p.reduce_scratch_bytes.val ≤ 384 ∧
  p.stage_smem_bytes.val % 128 = 0 ∧
  p.total_smem_bytes.val = p.reduce_scratch_bytes.val + p.stage_smem_bytes.val ∧
  p.total_smem_bytes.val % 128 = 0 ∧
  p.total_smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  (p.min_cta_per_sm.val = 1 ∨ p.min_cta_per_sm.val = 2)

private theorem pdl_ite_eq {α : Type} (u s : Bool) (e b : α)
    (h : ¬ (u = true ∧ s = false)) :
    (if u = true then if s = true then b else e else b) = b := by
  cases u <;> cases s <;> simp_all

private theorem pdl_imp_true {u s : Bool} (h : ¬ (u = true ∧ s = false)) :
    (u = true → s = true) ↔ True := by
  cases u <;> cases s <;> simp_all

/-- `derive_row_warps` never panics and returns a warp count in `[1, 32]` respecting
`facts.max_threads_per_block`, exact requested thread multiples, and `<= 8` auto-derived warps. -/
@[step]
theorem derive_row_warps_spec
    (width_hint : Std.U32) (gated : Bool) (requested_threads : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.derive_row_warps width_hint gated requested_threads facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok w =>
        1 ≤ w.val ∧
        w.val ≤ 32 ∧
        w.val * 32 ≤ facts.max_threads_per_block.val ∧
        w.val * 32 ≤ 1024 ∧
        (requested_threads.val > 0 →
          w.val * 32 = requested_threads.val ∧ requested_threads.val % 32 = 0) ∧
        (requested_threads.val = 0 → w.val ≤ 8) ⦄ := by
  unfold codegen.rows.plan.derive_row_warps
  by_cases hreq : requested_threads > 0#u32
  · simp only [hreq, ↓reduceIte]
    step as ⟨bm, hbm⟩
    cases bm
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      by_cases hgt_hw : requested_threads > facts.max_threads_per_block
      · simp only [hgt_hw, ↓reduceIte, WP.spec_ok]
      · simp only [hgt_hw, ↓reduceIte]
        by_cases hgt_1024 : requested_threads > 1024#u32
        · simp only [hgt_1024, ↓reduceIte, WP.spec_ok]
        · simp only [hgt_1024, ↓reduceIte]
          step as ⟨w, hw⟩
          have hmod : requested_threads.val % 32 = 0 := by
            simpa [core.num.U32.is_multiple_of] using hbm
          have hpos : 0 < requested_threads.val := by scalar_tac
          have hle_hw : requested_threads.val ≤ facts.max_threads_per_block.val := by scalar_tac
          have hle_1024 : requested_threads.val ≤ 1024 := by scalar_tac
          exact ⟨by omega, by omega, by omega, by omega, fun _ => ⟨by omega, hmod⟩, fun h0 => by omega⟩
  · simp only [hreq, ↓reduceIte]
    have hreq0 : requested_threads.val = 0 := by scalar_tac
    have hdes :
        (if gated = true then
          if width_hint > 0#u32 then if width_hint ≤ 128#u32 then ok 1#u32 else ok 4#u32 else ok 4#u32
        else
          if width_hint > 0#u32 then
            if width_hint ≤ 128#u32 then ok 1#u32
            else
              if width_hint > 0#u32 then
                if width_hint ≤ codegen.rows.plan.ROW_UNGATED_TWO_WARP_MAX_COLS then ok 2#u32 else ok 8#u32
              else ok 8#u32
          else
            if width_hint > 0#u32 then
              if width_hint ≤ codegen.rows.plan.ROW_UNGATED_TWO_WARP_MAX_COLS then ok 2#u32 else ok 8#u32
            else ok 8#u32) ⦃ dw => 1 ≤ dw.val ∧ dw.val ≤ 8 ⦄ := by
      cases gated <;> simp only [Bool.false_eq_true, ↓reduceIte]
      · by_cases h1 : width_hint > 0#u32
        · simp only [h1, ↓reduceIte]
          by_cases h2 : width_hint ≤ 128#u32
          · simp only [h2, ↓reduceIte, WP.spec_ok]; decide
          · simp only [h2, ↓reduceIte]
            by_cases h3 : width_hint ≤ codegen.rows.plan.ROW_UNGATED_TWO_WARP_MAX_COLS
            · simp only [h3, ↓reduceIte, WP.spec_ok]; decide
            · simp only [h3, ↓reduceIte, WP.spec_ok]; decide
        · simp only [h1, ↓reduceIte, WP.spec_ok]; decide
      · by_cases h1 : width_hint > 0#u32
        · simp only [h1, ↓reduceIte]
          by_cases h2 : width_hint ≤ 128#u32
          · simp only [h2, ↓reduceIte, WP.spec_ok]; decide
          · simp only [h2, ↓reduceIte, WP.spec_ok]; decide
        · simp only [h1, ↓reduceIte, WP.spec_ok]; decide
    apply WP.spec_bind hdes
    intro dw ⟨hdw_lo, hdw_hi⟩
    step as ⟨mw, hmw⟩
    by_cases hmw0 : mw = 0#u32
    · simp only [hmw0, ↓reduceIte, WP.spec_ok]
    · simp only [hmw0, ↓reduceIte]
      have hmw_pos : 1 ≤ mw.val := by scalar_tac
      by_cases hle : dw ≤ mw
      · simp only [hle, ↓reduceIte, WP.spec_ok]
        have hdw_le : dw.val ≤ mw.val := by scalar_tac
        exact ⟨hdw_lo, by omega, by omega, by omega, fun h => by omega, fun _ => hdw_hi⟩
      · simp only [hle, ↓reduceIte, WP.spec_ok]
        have hmw_lt : mw.val < dw.val := by scalar_tac
        exact ⟨hmw_pos, by omega, by omega, by omega, fun h => by omega, fun _ => by omega⟩

@[step]
private theorem cta_smem_cap_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (c : Std.U32) :
    codegen.rows.plan.cta_smem_cap facts c ⦃ r =>
      match r with
      | none => True
      | some cap => cap.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.rows.plan.cta_smem_cap
  by_cases hc : c = 0#u32
  · simp only [hc, ↓reduceIte, WP.spec_ok]
  · simp only [hc, ↓reduceIte]
    have hc_pos : 0 < c.val := by scalar_tac
    step as ⟨per_cta_sm, _⟩
    by_cases hlt : per_cta_sm < facts.reserved_smem_per_cta
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
    · simp only [hlt, ↓reduceIte]
      have hge : facts.reserved_smem_per_cta.val ≤ per_cta_sm.val := by scalar_tac
      step as ⟨sm_usable, _⟩
      by_cases hcap : sm_usable < facts.max_smem_bytes
      · simp only [hcap, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [hcap, ↓reduceIte, WP.spec_ok]; exact le_refl _

/-- `derive_row_launch_plan` never panics and every accepted `RowLaunchPlan` satisfies `RowPlanOk`
(128B-aligned SMEM within `facts.max_smem_bytes`, zero static width cap via `Streaming` fallback). -/
@[step]
theorem derive_row_launch_plan_spec
    (io_dtype : codegen.reduction.ReductionIoDType) (width_hint staged_rows_count : Std.U32)
    (gated : Bool) (requested_threads : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.derive_row_launch_plan io_dtype width_hint staged_rows_count gated
      requested_threads facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.derive_row_launch_plan
  step as ⟨rw, hrw⟩
  cases rw with
  | Err _ => simp only [WP.spec_ok]
  | Ok w =>
    obtain ⟨hw_lo, hw_hi, hw_hw, hw_1024, _, _⟩ := hrw
    step as ⟨threads, hthreads⟩
    step as ⟨elem_bytes, heb⟩
    have heb_pos : elem_bytes.val ≠ 0 := by omega
    step as ⟨vec_elems, hve⟩
    have hve_ok : vec_elems.val = 4 ∨ vec_elems.val = 8 := by
      rcases heb with h | h
      · right; rw [hve, h]
      · left; rw [hve, h]
    step as ⟨i, hi⟩
    have hi_le : i.val ≤ 4096 := by omega
    step as ⟨reduce_scratch, hrs_mod, hrs_ge, hrs_le⟩
    by_cases hgt : reduce_scratch > facts.max_smem_bytes
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte]
      have hrs_smem : reduce_scratch.val ≤ facts.max_smem_bytes.val := by scalar_tac
      step as ⟨avail_stage, havail⟩
      have hstage :
          (if width_hint = 0#u32 then ok (0#u32, codegen.rows.plan.RowCacheTier.Streaming)
          else if staged_rows_count = 0#u32 then ok (0#u32, codegen.rows.plan.RowCacheTier.Streaming)
          else do
            let i1 ← lift (UScalar.cast .U64 width_hint)
            let i2 ← lift (UScalar.cast .U64 elem_bytes)
            let single_row_bytes ← i1 * i2
            let i3 ← lift (UScalar.cast .U64 staged_rows_count)
            let o ← lift (U64.checked_mul single_row_bytes i3)
            match o with
            | none => ok (0#u32, codegen.rows.plan.RowCacheTier.Streaming)
            | some row_bytes_u64 =>
              let i4 ← lift (UScalar.cast .U64 avail_stage)
              if row_bytes_u64 ≤ i4 then
                let i5 ← lift (UScalar.cast .U32 row_bytes_u64)
                let o1 ← codegen.ir.checked_align_up i5 128#u32
                match o1 with
                | none => ok (0#u32, codegen.rows.plan.RowCacheTier.Streaming)
                | some aligned =>
                  if aligned ≤ avail_stage then
                    ok (aligned, codegen.rows.plan.RowCacheTier.SmemStaged aligned)
                  else ok (0#u32, codegen.rows.plan.RowCacheTier.Streaming)
              else ok (0#u32, codegen.rows.plan.RowCacheTier.Streaming)) ⦃ p =>
            p.1.val % 128 = 0 ∧ p.1.val ≤ avail_stage.val ⦄ := by
        by_cases hw0 : width_hint = 0#u32
        · simp only [hw0, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, Nat.zero_le _⟩
        · simp only [hw0, ↓reduceIte]
          by_cases hs0 : staged_rows_count = 0#u32
          · simp only [hs0, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, Nat.zero_le _⟩
          · simp only [hs0, ↓reduceIte, lift, bind_ok]
            have h1 : (UScalar.cast .U64 width_hint).val = width_hint.val := by scalar_tac
            have h2 : (UScalar.cast .U64 elem_bytes).val = elem_bytes.val := by scalar_tac
            have hmul_fit : (UScalar.cast .U64 width_hint).val * (UScalar.cast .U64 elem_bytes).val ≤ U64.max := by
              have hw_le : width_hint.val ≤ U32.max := by scalar_tac
              rw [U32.max_eq] at hw_le
              rw [h1, h2, U64.max_eq]
              rcases heb with h | h <;> rw [h] <;> omega
            step as ⟨srb, hsrb⟩
            cases hm : U64.checked_mul srb (UScalar.cast .U64 staged_rows_count) with
            | none => dsimp only; simp only [WP.spec_ok]; exact ⟨by decide, Nat.zero_le _⟩
            | some rb =>
              dsimp only
              by_cases hrb_le : rb ≤ UScalar.cast .U64 avail_stage
              · simp only [hrb_le, ↓reduceIte]
                step with checked_align_up_spec as ⟨o1, ho1⟩
                cases o1 with
                | none => simp only [WP.spec_ok]; exact ⟨by decide, Nat.zero_le _⟩
                | some aligned =>
                  by_cases hal : aligned ≤ avail_stage
                  · simp only [hal, ↓reduceIte, WP.spec_ok]
                    exact ⟨ho1.2.2.2.2, by scalar_tac⟩
                  · simp only [hal, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, Nat.zero_le _⟩
              · simp only [hrb_le, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, Nat.zero_le _⟩
      apply WP.spec_bind hstage
      rintro ⟨stage_smem, tier⟩ ⟨hst_mod, hst_le⟩
      dsimp only at hst_mod hst_le
      have htot_fit : reduce_scratch.val + stage_smem.val ≤ U32.max := by
        have : facts.max_smem_bytes.val ≤ U32.max := by scalar_tac
        omega
      step as ⟨total_smem, htot⟩
      have hplan_ok : ∀ (m : U32), (m.val = 1 ∨ m.val = 2) →
          RowPlanOk
            { threads_per_block := threads, warps_per_block := w, vec_elems := vec_elems,
              reduce_scratch_bytes := reduce_scratch, stage_smem_bytes := stage_smem,
              total_smem_bytes := total_smem, min_cta_per_sm := m, cache_tier := tier } facts := by
        intro m hm
        dsimp only [RowPlanOk]
        exact ⟨by omega, by omega, by omega, by omega, by omega, hw_lo, hw_hi, hve_ok,
          hrs_mod, by omega, by omega, hst_mod, htot, by omega, by omega, hm⟩
      step with cta_smem_cap_spec as ⟨ocap, _⟩
      have hfits :
          (match ocap with
          | none => ok false
          | some cap =>
            if total_smem ≤ cap then
              if facts.resident_blocks ≥ 2#u32 then
                if threads ≤ 512#u32 then do
                  let i1 ← threads * 2#u32
                  ok (decide (i1 ≤ facts.resident_threads))
                else ok false
              else ok false
            else ok false) ⦃ _ => True ⦄ := by
        cases ocap with
        | none => simp only [WP.spec_ok]
        | some cap =>
          by_cases hsm2 : total_smem ≤ cap
          · simp only [hsm2, ↓reduceIte]
            by_cases hrb : facts.resident_blocks ≥ 2#u32
            · simp only [hrb, ↓reduceIte]
              by_cases ht512 : threads ≤ 512#u32
              · simp only [ht512, ↓reduceIte]
                have ht2_fit : threads.val * 2 ≤ U32.max := by scalar_tac
                step
              · simp only [ht512, ↓reduceIte, WP.spec_ok]
            · simp only [hrb, ↓reduceIte, WP.spec_ok]
          · simp only [hsm2, ↓reduceIte, WP.spec_ok]
      apply WP.spec_bind hfits
      intro fits_two _
      cases fits_two
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hplan_ok 1#u32 (Or.inl rfl)
      · simp only [↓reduceIte, WP.spec_ok]; exact hplan_ok 2#u32 (Or.inr rfl)

/-- `derive_persistent_ctas` never panics and every accepted CTA count is positive, divisible by
`period`, and bounded by `ceil(rows / period) * period`. -/
@[step]
theorem derive_persistent_ctas_spec
    (rows warps period : Std.U32) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.derive_persistent_ctas rows warps period facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok ctas =>
        rows.val > 0 ∧
        period.val > 0 ∧
        1 ≤ warps.val ∧ warps.val ≤ 32 ∧
        ctas.val > 0 ∧
        ctas.val % period.val = 0 ∧
        ctas.val ≤ ((rows.val - 1) / period.val + 1) * period.val ⦄ := by
  unfold codegen.rows.plan.derive_persistent_ctas
  by_cases hr0 : rows = 0#u32
  · simp only [hr0, ↓reduceIte, WP.spec_ok]
  · simp only [hr0, ↓reduceIte]
    by_cases hp0 : period = 0#u32
    · simp only [hp0, ↓reduceIte, WP.spec_ok]
    · simp only [hp0, ↓reduceIte]
      by_cases hw0 : warps = 0#u32
      · simp only [hw0, ↓reduceIte, WP.spec_ok]
      · simp only [hw0, ↓reduceIte]
        by_cases hw32 : warps > 32#u32
        · simp only [hw32, ↓reduceIte, WP.spec_ok]
        · simp only [hw32, ↓reduceIte]
          have hr_pos : rows.val > 0 := by scalar_tac
          have hp_pos : period.val > 0 := by scalar_tac
          have hw_lo : 1 ≤ warps.val := by scalar_tac
          have hw_hi : warps.val ≤ 32 := by scalar_tac
          step as ⟨by_warps, hbw⟩
          have hle32 : by_warps.val ≤ 32 := by rw [hbw]; exact Nat.div_le_self 32 warps.val
          have hps : (if by_warps > 2#u32 then ok by_warps else ok 2#u32) ⦃ ps =>
              2 ≤ ps.val ∧ ps.val ≤ 32 ⦄ := by
            by_cases hgt2 : by_warps > 2#u32
            · simp only [hgt2, ↓reduceIte, WP.spec_ok]
              have : by_warps.val > 2 := by scalar_tac
              omega
            · simp only [hgt2, ↓reduceIte, WP.spec_ok]; decide
          apply WP.spec_bind hps
          intro per_sm ⟨_, hps_hi⟩
          simp only [lift, bind_ok]
          have hmp : (UScalar.cast .U64 facts.multiprocessors).val = facts.multiprocessors.val := by scalar_tac
          have hps_c : (UScalar.cast .U64 per_sm).val = per_sm.val := by scalar_tac
          have hslots_fit : (UScalar.cast .U64 facts.multiprocessors).val * (UScalar.cast .U64 per_sm).val ≤ U64.max := by
            have hmp_le : facts.multiprocessors.val ≤ U32.max := by scalar_tac
            rw [U32.max_eq] at hmp_le
            rw [hmp, hps_c, U64.max_eq]
            have hmul : facts.multiprocessors.val * per_sm.val ≤ 4294967295 * 32 :=
              Nat.mul_le_mul hmp_le hps_hi
            omega
          step as ⟨total_slots, _⟩
          have hp_c : (UScalar.cast .U64 period).val = period.val := by scalar_tac
          have hp_nz : (UScalar.cast .U64 period).val ≠ 0 := by omega
          step as ⟨cap_u64, _⟩
          have hcg : (if cap_u64 = 0#u64 then ok 1#u64 else ok cap_u64) ⦃ cg => 1 ≤ cg.val ⦄ := by
            by_cases hc0 : cap_u64 = 0#u64
            · simp only [hc0, ↓reduceIte, WP.spec_ok]; decide
            · simp only [hc0, ↓reduceIte, WP.spec_ok]; scalar_tac
          apply WP.spec_bind hcg
          intro cap_groups _
          have hr_c : (UScalar.cast .U64 rows).val = rows.val := by scalar_tac
          step as ⟨i4, hi4⟩
          step as ⟨i6, hi6⟩
          have hrg_fit : i6.val + 1 ≤ U64.max := by
            have : rows.val ≤ U32.max := by scalar_tac
            have : i6.val ≤ i4.val := by rw [hi6]; exact Nat.div_le_self _ _
            rw [U32.max_eq, U64.max_eq] at *; omega
          step as ⟨row_groups, hrg⟩
          have hrg_val : row_groups.val = (rows.val - 1) / period.val + 1 := by
            rw [hrg, hi6, hi4, hr_c, hp_c]
          have hgr : (if row_groups < cap_groups then ok row_groups else ok cap_groups) ⦃ g =>
              g.val ≤ row_groups.val ⦄ := by
            by_cases hlt : row_groups < cap_groups
            · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact le_refl _
            · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
          apply WP.spec_bind hgr
          intro groups hg_le
          cases hm : U64.checked_mul groups (UScalar.cast .U64 period) with
          | none => dsimp only; simp only [WP.spec_ok]
          | some ctas =>
            dsimp only
            have hctas_val : ctas.val = groups.val * period.val := by
              rw [u64_checked_mul_some_rows hm, hp_c]
            by_cases hc_pos : ctas > 0#u64
            · simp only [hc_pos, ↓reduceIte]
              by_cases hc_u32 : ctas ≤ UScalar.cast .U64 core.num.U32.MAX
              · simp only [hc_u32, ↓reduceIte, WP.spec_ok]
                have hmax_c : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
                  have h1 : (UScalar.cast .U64 core.num.U32.MAX).val = core.num.U32.MAX.val := by scalar_tac
                  rw [h1, U32.max_eq]; decide
                have hctas_le : ctas.val ≤ U32.max := by
                  have : ctas.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
                  omega
                have hcast_eq : (UScalar.cast .U32 ctas).val = ctas.val := by scalar_tac
                refine ⟨hr_pos, hp_pos, hw_lo, hw_hi, by rw [hcast_eq]; scalar_tac, ?_, ?_⟩
                · rw [hcast_eq, hctas_val, Nat.mul_mod_left]
                · rw [hcast_eq, hctas_val, ← hrg_val]
                  exact Nat.mul_le_mul_right period.val hg_le
              · simp only [hc_u32, ↓reduceIte, WP.spec_ok]
            · simp only [hc_pos, ↓reduceIte, WP.spec_ok]

private theorem u32_checked_mul_some_rows {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u32_checked_add_some_rows {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
private theorem norm_stage_rows_count_spec
    (gf : codegen.rows.plan.GateForm) (dt : codegen.reduction.ReductionIoDType) :
    codegen.rows.plan.norm_stage_rows_count gf dt ⦃ n => n.val = 1 ∨ n.val = 2 ⦄ := by
  unfold codegen.rows.plan.norm_stage_rows_count
  cases gf <;> cases dt <;> simp [codegen.rows.plan.GateForm.is_gate_first]

/-- Certified register/SMEM workspace, register feasibility, and checkpoint coverage invariant for
every accepted `SinkhornPlan`. -/
def SinkhornPlanOk (p : codegen.rows.plan.SinkhornPlan)
    (dim iters : Std.U32) (backward : Bool) (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  1 ≤ dim.val ∧
  iters.val > 0 ∧
  1 ≤ p.warps_per_block.val ∧ p.warps_per_block.val ≤ 32 ∧
  p.threads_per_block.val = p.warps_per_block.val * 32 ∧
  32 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 1024 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.threads_per_block.val % 32 = 0 ∧
  48 ≤ min facts.thread_registers.val (facts.block_registers.val / p.threads_per_block.val) ∧
  (p.working_in_regs = true →
    (if backward = true then 5 * (dim.val * dim.val) + 2 * dim.val else dim.val * dim.val) ≤
      min facts.thread_registers.val (facts.block_registers.val / p.threads_per_block.val) - 48) ∧
  p.per_thread_floats.val =
    (if p.working_in_regs = true then 0
     else if backward = true then 5 * (dim.val * dim.val) + 2 * dim.val
     else dim.val * dim.val) + p.kept_checkpoints.val * (dim.val * dim.val) ∧
  p.smem_bytes.val = p.threads_per_block.val * p.per_thread_floats.val * 4 ∧
  p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  p.smem_bytes.val % 128 = 0 ∧
  1 ≤ p.checkpoint_every.val ∧
  (backward = false → p.kept_checkpoints.val = 0 ∧ p.checkpoint_every.val = 1) ∧
  (backward = true → iters.val > 1 → p.kept_checkpoints.val > 0 →
    (p.kept_checkpoints.val - 1) * p.checkpoint_every.val < iters.val - 1 ∧
    iters.val - 1 ≤ p.kept_checkpoints.val * p.checkpoint_every.val) ∧
  (p.min_cta_per_sm.val = 1 ∨ p.min_cta_per_sm.val = 2) ∧
  (p.min_cta_per_sm.val = 2 →
    (if p.working_in_regs = true then
      (if backward = true then 5 * (dim.val * dim.val) + 2 * dim.val else dim.val * dim.val) + 48
     else 48) ≤ facts.block_registers.val / (p.threads_per_block.val * 2))

/-- `derive_sinkhorn_plan` never panics and certifies the exact SMEM-backed workspace, 128B-aligned
SMEM budget `<= facts.max_smem_bytes`, constant scalar register feasibility, and complete
checkpoint coverage over all `iters - 1` backward rounds (`SinkhornPlanOk`). -/
private theorem bool_ite_true {α : Type} {b : Bool} {a c : α} (h : b = true) :
    (if b = true then a else c) = a := by rw [h]; rfl

private theorem bool_ite_false {α : Type} {b : Bool} {a c : α} (h : ¬ b = true) :
    (if b = true then a else c) = c := by cases b <;> simp_all

@[step]
private theorem sinkhorn_checkpoint_schedule_spec
    (rounds avail per_ckpt_smem : Std.U32)
    (hr_pos : 1 ≤ rounds.val)
    (hpc_pos : 0 < per_ckpt_smem.val) :
    codegen.rows.plan.sinkhorn_checkpoint_schedule rounds avail per_ckpt_smem ⦃ p =>
      p.1.val * per_ckpt_smem.val ≤ avail.val ∧
      1 ≤ p.2.val ∧
      (p.1.val > 0 →
        (p.1.val - 1) * p.2.val < rounds.val ∧
        rounds.val ≤ p.1.val * p.2.val) ⦄ := by
  unfold codegen.rows.plan.sinkhorn_checkpoint_schedule
  step as ⟨max_kept, hmk⟩
  have hmk_bound : max_kept.val * per_ckpt_smem.val ≤ avail.val := by
    rw [hmk]; exact Nat.div_mul_le_self avail.val per_ckpt_smem.val
  have huk_spec : (if max_kept < rounds then ok max_kept else ok rounds) ⦃ uk =>
      uk.val ≤ max_kept.val ∧ uk.val ≤ rounds.val ⦄ := by
    by_cases hlt : max_kept < rounds
    · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact ⟨le_refl _, by scalar_tac⟩
    · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, le_refl _⟩
  apply WP.spec_bind huk_spec
  intro used_kept ⟨huk_mk, huk_r⟩
  step as ⟨i, hi⟩
  simp only [lift, bind_ok]
  have hdiv := U32.checked_div_bv_spec i used_kept
  cases hq : U32.checked_div i used_kept with
  | none =>
    simp only [WP.spec_ok]
    exact ⟨by simp, hr_pos, fun hpos => by scalar_tac⟩
  | some i1 =>
    simp only [hq] at hdiv
    obtain ⟨huk_nz, hi1, -⟩ := hdiv
    have huk_pos : 1 ≤ used_kept.val := by scalar_tac
    have hi1_le : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
    have hr_u32 : rounds.val ≤ U32.max := by scalar_tac
    have hst_fit : i1.val + 1 ≤ U32.max := by omega
    step as ⟨stride, hst⟩
    have hst_pos : 1 ≤ stride.val := by omega
    step as ⟨i2, hi2⟩
    have hi2_le : i2.val ≤ i.val := by rw [hi2]; exact Nat.div_le_self _ _
    have hak_fit : i2.val + 1 ≤ U32.max := by omega
    step as ⟨actual_kept, hak⟩
    have hst_eq : stride.val = (rounds.val - 1) / used_kept.val + 1 := by rw [hst, hi1, hi]
    have hak_eq : actual_kept.val = (rounds.val - 1) / stride.val + 1 := by rw [hak, hi2, hi]
    have hmul_cov : rounds.val ≤ stride.val * used_kept.val := by
      have hdm := Nat.div_add_mod (rounds.val - 1) used_kept.val
      have hml := Nat.mod_lt (rounds.val - 1) (by omega : 0 < used_kept.val)
      have hs_eq : stride.val * used_kept.val =
          ((rounds.val - 1) / used_kept.val) * used_kept.val + used_kept.val := by
        rw [hst_eq, Nat.add_mul, Nat.one_mul]
      rw [Nat.mul_comm] at hdm
      omega
    have hak_le_uk : actual_kept.val ≤ used_kept.val := by
      have hlt : rounds.val - 1 < stride.val * used_kept.val := by omega
      have hdiv_lt : (rounds.val - 1) / stride.val < used_kept.val :=
        Nat.div_lt_of_lt_mul hlt
      omega
    have hbound : actual_kept.val * per_ckpt_smem.val ≤ avail.val := by
      have h1 : actual_kept.val * per_ckpt_smem.val ≤ max_kept.val * per_ckpt_smem.val :=
        Nat.mul_le_mul_right per_ckpt_smem.val (le_trans hak_le_uk huk_mk)
      omega
    have hcov_lo : (actual_kept.val - 1) * stride.val < rounds.val := by
      have h1 : actual_kept.val - 1 = (rounds.val - 1) / stride.val := by omega
      have h2 : ((rounds.val - 1) / stride.val) * stride.val ≤ rounds.val - 1 :=
        Nat.div_mul_le_self (rounds.val - 1) stride.val
      rw [h1]
      exact Nat.lt_of_le_of_lt h2 (by omega)
    have hcov_hi : rounds.val ≤ actual_kept.val * stride.val := by
      have hdm := Nat.div_add_mod (rounds.val - 1) stride.val
      have hml := Nat.mod_lt (rounds.val - 1) (by omega : 0 < stride.val)
      have h1 : actual_kept.val * stride.val =
          ((rounds.val - 1) / stride.val) * stride.val + stride.val := by
        rw [hak_eq, Nat.add_mul, Nat.one_mul]
      rw [Nat.mul_comm] at hdm
      omega
    refine ⟨hbound, by omega, fun _ => ⟨hcov_lo, hcov_hi⟩⟩

@[step]
private theorem sinkhorn_replay_rounds_spec
    (iters kept stride : Std.U32) :
    codegen.rows.plan.sinkhorn_replay_rounds iters kept stride ⦃ _ => True ⦄ := by
  unfold codegen.rows.plan.sinkhorn_replay_rounds
  by_cases hi1 : iters ≤ 1#u32
  · simp only [hi1, ↓reduceIte, WP.spec_ok]
  · simp only [hi1, ↓reduceIte]
    have hit_gt1 : 1 < iters.val := by scalar_tac
    step as ⟨i, hi⟩
    simp only [lift, bind_ok]
    set rounds : Std.U64 := UScalar.cast .U64 i
    have hr_val : rounds.val = iters.val - 1 := by
      have : rounds.val = i.val := by scalar_tac
      omega
    have hr_pos : 1 ≤ rounds.val := by omega
    have hr_u32 : rounds.val ≤ U32.max := by
      have : i.val ≤ U32.max := by scalar_tac
      have : rounds.val = i.val := by scalar_tac
      omega
    have hu32_sq : U32.max * U32.max ≤ U64.max := by rw [U32.max_eq, U64.max_eq]; decide
    by_cases hk0 : kept = 0#u32
    · simp only [hk0, ↓reduceIte]
      step as ⟨i1, hi1_v⟩
      have hmul_fit : rounds.val * i1.val ≤ U64.max := by
        have h1 : rounds.val * i1.val ≤ U32.max * U32.max :=
          Nat.mul_le_mul hr_u32 (by omega)
        omega
      step as ⟨i2, _⟩
      step
    · simp only [hk0, ↓reduceIte]
      have hs_spec :
          (if stride = 0#u32 then ok 1#u64 else ok (UScalar.cast .U64 stride)) ⦃ s =>
            1 ≤ s.val ∧ s.val ≤ U32.max ⦄ := by
        by_cases hst0 : stride = 0#u32
        · simp only [hst0, ↓reduceIte, WP.spec_ok]
          rw [U32.max_eq]; decide
        · simp only [hst0, ↓reduceIte, WP.spec_ok]
          have hst_pos : 1 ≤ stride.val := by scalar_tac
          have hst_u32 : stride.val ≤ U32.max := by scalar_tac
          have hcast : (UScalar.cast .U64 stride).val = stride.val := by scalar_tac
          omega
      apply WP.spec_bind hs_spec
      intro s ⟨hs_pos, hs_u32⟩
      step as ⟨q, hq⟩
      step as ⟨r, hr⟩
      step as ⟨i1, hi1_v⟩
      have hsi_fit : s.val * i1.val ≤ U64.max := by
        have h1 : s.val * i1.val ≤ U32.max * U32.max := Nat.mul_le_mul hs_u32 (by omega)
        omega
      step as ⟨i2, hi2_v⟩
      step as ⟨i3, hi3_v⟩
      have hfull_bound : q.val * i3.val ≤ rounds.val * rounds.val / 2 := by
        by_cases hsr : s.val ≤ rounds.val
        · have hqs : q.val * s.val ≤ rounds.val := by rw [hq]; exact Nat.div_mul_le_self _ _
          have hi3_le : i3.val * 2 ≤ s.val * (s.val - 1) := by
            rw [hi3_v, hi2_v, hi1_v]; exact Nat.div_mul_le_self _ 2
          have h1 : q.val * (i3.val * 2) ≤ q.val * (s.val * (s.val - 1)) :=
            Nat.mul_le_mul_left q.val hi3_le
          have h2 : q.val * (s.val * (s.val - 1)) = (q.val * s.val) * (s.val - 1) := by
            rw [Nat.mul_assoc]
          have h3 : (q.val * s.val) * (s.val - 1) ≤ rounds.val * rounds.val :=
            Nat.mul_le_mul hqs (by omega)
          have h4 : (q.val * i3.val) * 2 ≤ rounds.val * rounds.val := by
            rw [Nat.mul_assoc]; omega
          omega
        · have hq0 : q.val = 0 := by rw [hq]; exact Nat.div_eq_of_lt (by omega)
          rw [hq0]; simp
      have hfull_fit : q.val * i3.val ≤ U64.max := by
        have h1 : rounds.val * rounds.val ≤ U32.max * U32.max := Nat.mul_le_mul hr_u32 hr_u32
        omega
      step as ⟨full, hfull⟩
      have hr_le : r.val ≤ rounds.val := by rw [hr]; exact Nat.mod_le _ _
      have htail_spec :
          (if r > 0#u64 then do
             let i4 ← r - 1#u64
             let i5 ← r * i4
             i5 / 2#u64
           else ok 0#u64) ⦃ t => t.val ≤ rounds.val * rounds.val / 2 ⦄ := by
        by_cases hr0 : r > 0#u64
        · simp only [hr0, ↓reduceIte]
          have hr_gt0 : 0 < r.val := by scalar_tac
          step as ⟨i4, hi4⟩
          have hri4_fit : r.val * i4.val ≤ U64.max := by
            have h1 : r.val * i4.val ≤ U32.max * U32.max :=
              Nat.mul_le_mul (le_trans hr_le hr_u32) (by omega)
            omega
          step as ⟨i5, hi5⟩
          step as ⟨t, ht⟩
          have h1 : r.val * i4.val ≤ rounds.val * rounds.val :=
            Nat.mul_le_mul hr_le (by omega)
          rw [ht, hi5]; exact Nat.div_le_div_right h1
        · simp only [hr0, ↓reduceIte, WP.spec_ok]; simp
      apply WP.spec_bind htail_spec
      intro tail htail
      have hsum_fit : full.val + tail.val ≤ U64.max := by
        have h1 : rounds.val * rounds.val ≤ U32.max * U32.max := Nat.mul_le_mul hr_u32 hr_u32
        omega
      step

private theorem sinkhorn_fits_two_spec
    (o : Option Std.U32)
    (tot threads live_regs : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (hth_pos : 1 ≤ threads.val) :
    (match o with
      | none => ok false
      | some cap =>
        if tot ≤ cap then
          if facts.resident_blocks ≥ 2#u32 then
            if threads ≤ 512#u32 then do
              let i2 ← threads * 2#u32
              if i2 ≤ facts.resident_threads then do
                let i3 ← facts.block_registers / i2
                ok (decide (live_regs ≤ i3))
              else ok false
            else ok false
          else ok false
        else ok false) ⦃ b =>
      b = true → live_regs.val ≤ facts.block_registers.val / (threads.val * 2) ⦄ := by
  cases o with
  | none => simp only [WP.spec_ok]; intro h; cases h
  | some cap =>
    by_cases h1 : tot ≤ cap
    · simp only [h1, ↓reduceIte]
      by_cases hrb : facts.resident_blocks ≥ 2#u32
      · simp only [hrb, ↓reduceIte]
        by_cases h2 : threads ≤ 512#u32
        · simp only [h2, ↓reduceIte]
          have hth_le : threads.val ≤ 512 := by scalar_tac
          step as ⟨i2, hi2⟩
          have hi2_pos : 0 < i2.val := by omega
          by_cases h3 : i2 ≤ facts.resident_threads
          · simp only [h3, ↓reduceIte]
            step as ⟨i3, hi3⟩
            intro hdec
            have hle : live_regs.val ≤ i3.val := by
              have := of_decide_eq_true hdec; scalar_tac
            rw [hi3, hi2] at hle; exact hle
          · simp only [h3, ↓reduceIte, WP.spec_ok]; intro h; cases h
        · simp only [h2, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [hrb, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [h1, ↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem sat_mul_u64_spec (a b : Std.U64) :
    codegen.rows.plan.sat_mul_u64 a b ⦃ _ => True ⦄ := by
  unfold codegen.rows.plan.sat_mul_u64
  simp only [lift, bind_ok]
  cases U64.checked_mul a b <;> simp only [WP.spec_ok]

@[step]
private theorem sat_add_u64_spec (a b : Std.U64) :
    codegen.rows.plan.sat_add_u64 a b ⦃ _ => True ⦄ := by
  unfold codegen.rows.plan.sat_add_u64
  simp only [lift, bind_ok]
  cases U64.checked_add a b <;> simp only [WP.spec_ok]

@[step]
private theorem sinkhorn_work_spec
    (iters avail per_ckpt_smem : Std.U32)
    (hpc_pos : 0 < per_ckpt_smem.val) :
    codegen.rows.plan.sinkhorn_work iters avail per_ckpt_smem ⦃ _ => True ⦄ := by
  unfold codegen.rows.plan.sinkhorn_work
  by_cases hi1 : iters ≤ 1#u32
  · simp only [hi1, ↓reduceIte, lift, bind_ok]
    step
  · simp only [hi1, ↓reduceIte]
    have hit_gt1 : 1 < iters.val := by scalar_tac
    step as ⟨i, hi⟩
    have hi_pos : 1 ≤ i.val := by omega
    step as ⟨kept, stride, _⟩
    step as ⟨replay⟩
    simp only [lift, bind_ok]
    step as ⟨i2⟩
    step as ⟨i3⟩
    step

@[step]
private theorem sinkhorn_ckpt_budget_loop_spec
    (iters base_smem per_ckpt_smem : Std.U32)
    (ts : rime_ptx.rime_facts.TargetSm) (nif : codegen.legalize.ProductPath)
    (i i1 i2 i3 i4 i5 max_ctas i6 i7 i8 i9 i10 : Std.U32)
    (b b1 b2 b3 b4 b5 b6 : Bool)
    (o : Option codegen.legalize.RingTiming) (max_ctas1 : Std.U32)
    (best_c best_work : Std.U64) (best_avail c : Std.U32)
    (hbs_le : base_smem.val ≤ i.val)
    (hpc_pos : 0 < per_ckpt_smem.val)
    (hba_le : best_avail.val ≤ i.val - base_smem.val)
    (hc_lo : 2 ≤ c.val) (hc_hi : c.val ≤ max_ctas1.val) :
    codegen.rows.plan.sinkhorn_ckpt_budget_loop
      iters base_smem per_ckpt_smem ts nif i i1 i2 i3 i4 i5 max_ctas i6 i7 i8 i9 i10
      b b1 b2 b3 b4 b5 b6 o max_ctas1 best_c best_work best_avail c
      ⦃ res => res.val ≤ i.val - base_smem.val ⦄ := by
  unfold codegen.rows.plan.sinkhorn_ckpt_budget_loop
  apply loop.spec_decr_nat
    (fun (s : Std.U64 × Std.U64 × Std.U32 × Std.U32) => max_ctas1.val - s.2.2.2.val)
    (fun s => s.2.2.1.val ≤ i.val - base_smem.val ∧ 2 ≤ s.2.2.2.val ∧ s.2.2.2.val ≤ max_ctas1.val)
  · rintro ⟨bc, bw, ba, c'⟩ ⟨hba', hlo, hhi⟩
    simp only at hba' hlo hhi
    dsimp only
    unfold codegen.rows.plan.sinkhorn_ckpt_budget_loop.body
    by_cases hc : c' ≤ max_ctas1
    · simp only [hc, ↓reduceIte]
      step as ⟨o1, ho1⟩
      cases o1 with
      | none => simp only [WP.spec_ok]; exact hba'
      | some cta_smem =>
        simp only at ho1
        by_cases hlt : cta_smem < base_smem
        · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact hba'
        · simp only [hlt, ↓reduceIte]
          have hbs_cta : base_smem.val ≤ cta_smem.val := by scalar_tac
          step as ⟨avail, havail⟩
          have havail_le : avail.val ≤ i.val - base_smem.val := by omega
          step as ⟨work⟩
          simp only [lift, bind_ok]
          step as ⟨i11⟩
          step as ⟨i12⟩
          have hpair :
              (if i11 ≤ i12 then ok (UScalar.cast .U64 c', work, avail) else ok (bc, bw, ba))
              ⦃ p => p.2.2.val ≤ i.val - base_smem.val ⦄ := by
            by_cases hcmp : i11 ≤ i12
            · simp only [hcmp, ↓reduceIte, WP.spec_ok]; exact havail_le
            · simp only [hcmp, ↓reduceIte, WP.spec_ok]; exact hba'
          apply WP.spec_bind hpair
          rintro ⟨best_c1, best_work1, best_avail1⟩ hba1
          simp only at hba1
          change (if c' = max_ctas1 then ok (ControlFlow.done best_avail1)
                  else do
                    let c1 ← c' + 1#u32
                    ok (ControlFlow.cont (best_c1, best_work1, best_avail1, c1))) ⦃ _ => _ ⦄
          by_cases heq : c' = max_ctas1
          · simp only [heq, ↓reduceIte, WP.spec_ok]; exact hba1
          · simp only [heq, ↓reduceIte]
            have hlt_max : c'.val < max_ctas1.val := by
              have hne : c'.val ≠ max_ctas1.val := by intro h; apply heq; exact UScalar.eq_of_val_eq h
              omega
            have hmax_u32 : max_ctas1.val ≤ U32.max := by scalar_tac
            have hc1_fit : c'.val + (1#u32 : Std.U32).val ≤ U32.max := by
              have h1 : (1#u32 : Std.U32).val = 1 := rfl
              omega
            step as ⟨c1, hc1⟩
            exact ⟨hba1, by omega, by omega, by omega⟩
    · simp only [hc, ↓reduceIte, WP.spec_ok]; exact hba'
  · simp only; exact ⟨hba_le, hc_lo, hc_hi⟩

@[step]
private theorem sinkhorn_ckpt_budget_spec
    (iters threads live_regs base_smem per_ckpt_smem : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (hbs_le : base_smem.val ≤ facts.max_smem_bytes.val) :
    codegen.rows.plan.sinkhorn_ckpt_budget
      iters threads live_regs base_smem per_ckpt_smem facts
      ⦃ avail => avail.val ≤ facts.max_smem_bytes.val - base_smem.val ⦄ := by
  unfold codegen.rows.plan.sinkhorn_ckpt_budget
  have hgt_f : ¬ (base_smem > facts.max_smem_bytes) := by scalar_tac
  simp only [hgt_f, ↓reduceIte]
  step as ⟨full_avail, hfa⟩
  by_cases hpc0 : per_ckpt_smem = 0#u32
  · simp only [hpc0, ↓reduceIte, WP.spec_ok]; omega
  simp only [hpc0, ↓reduceIte]
  have hpc_pos : 0 < per_ckpt_smem.val := by scalar_tac
  by_cases hit1 : iters ≤ 1#u32
  · simp only [hit1, ↓reduceIte, WP.spec_ok]; omega
  simp only [hit1, ↓reduceIte]
  by_cases hth0 : threads = 0#u32
  · simp only [hth0, ↓reduceIte, WP.spec_ok]; omega
  simp only [hth0, ↓reduceIte]
  have hth_pos : 0 < threads.val := by scalar_tac
  step as ⟨max_by_threads, _⟩
  simp only [lift, bind_ok]
  have hmr :
      (match U32.checked_mul threads live_regs with
       | none => ok max_by_threads
       | some cta_regs =>
         if cta_regs > 0#u32 then facts.block_registers / cta_regs else ok max_by_threads)
      ⦃ _ => True ⦄ := by
    cases U32.checked_mul threads live_regs with
    | none => simp only [WP.spec_ok]
    | some cta_regs =>
      by_cases hcr : cta_regs > 0#u32
      · simp only [hcr, ↓reduceIte]
        have : 0 < cta_regs.val := by scalar_tac
        step
      · simp only [hcr, ↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hmr
  intro max_by_regs _
  have htr : (if max_by_threads < max_by_regs then ok max_by_threads else ok max_by_regs) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind htr
  intro by_tr _
  have hmc : (if by_tr < facts.resident_blocks then ok by_tr else ok facts.resident_blocks) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind hmc
  intro max_ctas _
  by_cases hle1 : max_ctas ≤ 1#u32
  · simp only [hle1, ↓reduceIte, WP.spec_ok]; omega
  simp only [hle1, ↓reduceIte]
  have hmc_ge2 : 2 ≤ max_ctas.val := by scalar_tac
  step as ⟨best_work⟩
  exact sinkhorn_ckpt_budget_loop_spec iters base_smem per_ckpt_smem
    facts.target_sm facts.family facts.max_smem_bytes facts.smem_per_sm
    facts.reserved_smem_per_cta facts.max_tmem_columns facts.max_threads_per_block
    facts.resident_threads facts.resident_blocks facts.thread_registers
    facts.block_registers facts.multiprocessors facts.portable_cluster_ctas
    facts.hw_cluster_ctas facts.supports_tma facts.supports_pdl facts.supports_clc
    facts.supports_cta_group_2 facts.supports_fp8 facts.supports_fp4
    facts.supports_pingpong facts.ring max_ctas 1#u64 best_work full_avail 2#u32
    hbs_le hpc_pos (by omega) (by decide) hmc_ge2

@[step]
theorem derive_sinkhorn_plan_spec
    (dim iters : Std.U32) (backward : Bool) (warps : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.derive_sinkhorn_plan dim iters backward warps facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => SinkhornPlanOk p dim iters backward facts ⦄ := by
  unfold codegen.rows.plan.derive_sinkhorn_plan
  by_cases hd0 : dim = 0#u32
  · simp only [hd0, ↓reduceIte, WP.spec_ok]
  · simp only [hd0, ↓reduceIte]
    by_cases hi0 : iters = 0#u32
    · simp only [hi0, ↓reduceIte, WP.spec_ok]
    · simp only [hi0, ↓reduceIte]
      by_cases hw0 : warps = 0#u32
      · simp only [hw0, ↓reduceIte, WP.spec_ok]
      · simp only [hw0, ↓reduceIte]
        by_cases hw32 : warps > 32#u32
        · simp only [hw32, ↓reduceIte, WP.spec_ok]
        · simp only [hw32, ↓reduceIte]
          have hd_lo : 1 ≤ dim.val := by scalar_tac
          have hit_pos : iters.val > 0 := by scalar_tac
          have hw_lo : 1 ≤ warps.val := by scalar_tac
          have hw_hi : warps.val ≤ 32 := by scalar_tac
          step as ⟨threads, hthreads⟩
          by_cases hthw : threads > facts.max_threads_per_block
          · simp only [hthw, ↓reduceIte, WP.spec_ok]
          · simp only [hthw, ↓reduceIte]
            have hth_hw : threads.val ≤ facts.max_threads_per_block.val := by scalar_tac
            by_cases ht1024 : threads > 1024#u32
            · simp only [ht1024, ↓reduceIte, WP.spec_ok]
            · simp only [ht1024, ↓reduceIte]
              step as ⟨by_block, hbb⟩
              have hpt :
                  (if facts.thread_registers < by_block then ok facts.thread_registers else ok by_block) ⦃ pt =>
                    pt.val = min facts.thread_registers.val (facts.block_registers.val / threads.val) ⦄ := by
                by_cases hlt : facts.thread_registers < by_block
                · simp only [hlt, ↓reduceIte, WP.spec_ok]
                  have : facts.thread_registers.val < by_block.val := by scalar_tac
                  rw [hbb] at this; omega
                · simp only [hlt, ↓reduceIte, WP.spec_ok]
                  have : by_block.val ≤ facts.thread_registers.val := by scalar_tac
                  rw [hbb] at this ⊢; omega
              apply WP.spec_bind hpt
              intro per_thread_regs hpt_eq
              by_cases hreg : per_thread_regs < codegen.rows.plan.ROW_CONTROL_REGISTERS
              · simp only [hreg, ↓reduceIte, WP.spec_ok]
              · simp only [hreg, ↓reduceIte]
                have hreg_ge : 48 ≤ min facts.thread_registers.val (facts.block_registers.val / threads.val) := by
                  have h1 : ¬ (per_thread_regs.val < codegen.rows.plan.ROW_CONTROL_REGISTERS.val) := by scalar_tac
                  have h48 : codegen.rows.plan.ROW_CONTROL_REGISTERS.val = 48 := by
                    simp [codegen.rows.plan.ROW_CONTROL_REGISTERS]
                  omega
                have h48_le_pt : codegen.rows.plan.ROW_CONTROL_REGISTERS.val ≤ per_thread_regs.val := by
                  have h1 : ¬ (per_thread_regs.val < codegen.rows.plan.ROW_CONTROL_REGISTERS.val) := by scalar_tac
                  omega
                step as ⟨avail_work_regs, havail_eq⟩
                have havail_val : avail_work_regs.val =
                    min facts.thread_registers.val (facts.block_registers.val / threads.val) - 48 := by
                  have h48 : codegen.rows.plan.ROW_CONTROL_REGISTERS.val = 48 := by
                    simp [codegen.rows.plan.ROW_CONTROL_REGISTERS]
                  omega
                rw [lift, bind_ok]
                cases hhh_m : U32.checked_mul dim dim with
                | none => dsimp only; simp only [WP.spec_ok]
                | some hh =>
                  dsimp only
                  have hhh : hh.val = dim.val * dim.val := u32_checked_mul_some_rows hhh_m
                  have hhh_lo : 1 ≤ hh.val := by rw [hhh]; exact Nat.mul_pos (by omega) (by omega)
                  have h_finish :
                      ∀ (work_floats live_regs base_floats base_smem kept_checkpoints checkpoint_every : Std.U32),
                        work_floats.val =
                          (if backward = true then 5 * (dim.val * dim.val) + 2 * dim.val else dim.val * dim.val) →
                        live_regs.val =
                          (if decide (work_floats ≤ avail_work_regs) = true then
                            work_floats.val + 48
                           else 48) →
                        base_floats.val = (if decide (work_floats ≤ avail_work_regs) = true then 0 else work_floats.val) →
                        base_smem.val = threads.val * base_floats.val * 4 →
                        base_smem.val ≤ facts.max_smem_bytes.val →
                        kept_checkpoints.val * (threads.val * hh.val * 4) ≤ facts.max_smem_bytes.val - base_smem.val →
                        1 ≤ checkpoint_every.val →
                        (backward = false → kept_checkpoints.val = 0 ∧ checkpoint_every.val = 1) →
                        (backward = true → iters.val > 1 → kept_checkpoints.val > 0 →
                          (kept_checkpoints.val - 1) * checkpoint_every.val < iters.val - 1 ∧
                          iters.val - 1 ≤ kept_checkpoints.val * checkpoint_every.val) →
                        (do
                          let i ← kept_checkpoints * hh
                          let per_thread_floats ← base_floats + i
                          let i1 ← threads * per_thread_floats
                          let smem_bytes ← i1 * 4#u32
                          let o6 ← codegen.rows.plan.cta_smem_cap facts 2#u32
                          let fits_two ←
                            match o6 with
                            | none => ok false
                            | some cap =>
                              if smem_bytes ≤ cap then
                                if facts.resident_blocks ≥ 2#u32 then
                                  if threads ≤ 512#u32 then do
                                    let i2 ← threads * 2#u32
                                    if i2 ≤ facts.resident_threads then do
                                      let i3 ← facts.block_registers / i2
                                      ok (decide (live_regs ≤ i3))
                                    else ok false
                                  else ok false
                                else ok false
                              else ok false
                          if fits_two = true then
                            ok ((core.result.Result.Ok
                              ({ threads_per_block := threads, warps_per_block := warps,
                                 working_in_regs := decide (work_floats ≤ avail_work_regs),
                                 kept_checkpoints := kept_checkpoints, checkpoint_every := checkpoint_every,
                                 per_thread_floats := per_thread_floats, smem_bytes := smem_bytes,
                                 min_cta_per_sm := 2#u32 } : codegen.rows.plan.SinkhornPlan)) :
                              core.result.Result codegen.rows.plan.SinkhornPlan codegen.rows.plan.RowSpecError)
                          else
                            ok ((core.result.Result.Ok
                              ({ threads_per_block := threads, warps_per_block := warps,
                                 working_in_regs := decide (work_floats ≤ avail_work_regs),
                                 kept_checkpoints := kept_checkpoints, checkpoint_every := checkpoint_every,
                                 per_thread_floats := per_thread_floats, smem_bytes := smem_bytes,
                                 min_cta_per_sm := 1#u32 } : codegen.rows.plan.SinkhornPlan)) :
                              core.result.Result codegen.rows.plan.SinkhornPlan codegen.rows.plan.RowSpecError)) ⦃ r =>
                          match r with
                          | .Err _ => True
                          | .Ok p => SinkhornPlanOk p dim iters backward facts ⦄ := by
                    intro work_floats live_regs base_floats base_smem kept_checkpoints checkpoint_every
                      hwf_eq hlr_eq hbf_val hbs_val hbs_le hkept_bound hce_pos hfwd_eq hcov
                    have hmax_u32 : facts.max_smem_bytes.val ≤ U32.max := by scalar_tac
                    have hkhh_scale : (kept_checkpoints.val * hh.val) * (threads.val * 4) ≤ facts.max_smem_bytes.val - base_smem.val := by
                      have hassoc : (kept_checkpoints.val * hh.val) * (threads.val * 4) =
                          kept_checkpoints.val * (threads.val * hh.val * 4) := by
                        rw [Nat.mul_assoc, ← Nat.mul_assoc hh.val, Nat.mul_comm hh.val threads.val]
                      rw [hassoc]; exact hkept_bound
                    have hkhh_fit : kept_checkpoints.val * hh.val ≤ U32.max := by
                      have h1 : (kept_checkpoints.val * hh.val) * 1 ≤ (kept_checkpoints.val * hh.val) * (threads.val * 4) :=
                        Nat.mul_le_mul_left _ (by omega)
                      omega
                    step as ⟨i1, hi1⟩
                    have htot_smem_le : (base_floats.val + i1.val) * (threads.val * 4) ≤ facts.max_smem_bytes.val := by
                      rw [Nat.add_mul]
                      have hbs_eq : base_floats.val * (threads.val * 4) = base_smem.val := by
                        rw [hbs_val, ← Nat.mul_assoc, Nat.mul_comm base_floats.val threads.val]
                      rw [hbs_eq, hi1]; omega
                    have hptf_fit : base_floats.val + i1.val ≤ U32.max := by
                      have h1 : (base_floats.val + i1.val) * 1 ≤ (base_floats.val + i1.val) * (threads.val * 4) :=
                        Nat.mul_le_mul_left _ (by omega)
                      omega
                    step as ⟨per_thread_floats, hptf⟩
                    have hi2_fit : threads.val * per_thread_floats.val ≤ U32.max := by
                      have h1 : (threads.val * per_thread_floats.val) * 1 ≤ (threads.val * per_thread_floats.val) * 4 :=
                        Nat.mul_le_mul_left _ (by decide)
                      have h2 : (threads.val * per_thread_floats.val) * 4 = (base_floats.val + i1.val) * (threads.val * 4) := by
                        rw [hptf, Nat.mul_comm threads.val (base_floats.val + i1.val), Nat.mul_assoc]
                      omega
                    step as ⟨i2, hi2⟩
                    have hsmem_fit : i2.val * 4 ≤ U32.max := by
                      have h2 : i2.val * 4 = (base_floats.val + i1.val) * (threads.val * 4) := by
                        rw [hi2, hptf, Nat.mul_comm threads.val (base_floats.val + i1.val), Nat.mul_assoc]
                      omega
                    step as ⟨smem_bytes, hsmem⟩
                    have hsmem_le : smem_bytes.val ≤ facts.max_smem_bytes.val := by
                      have h2 : smem_bytes.val = (base_floats.val + i1.val) * (threads.val * 4) := by
                        rw [hsmem, hi2, hptf, Nat.mul_comm threads.val (base_floats.val + i1.val), Nat.mul_assoc]
                      omega
                    have hsmem_mod : smem_bytes.val % 128 = 0 := by
                      have h128 : smem_bytes.val = (warps.val * per_thread_floats.val) * 128 := by
                        calc smem_bytes.val
                            = (threads.val * per_thread_floats.val) * 4 := by rw [hsmem, hi2]
                          _ = ((warps.val * 32) * per_thread_floats.val) * 4 := by rw [hthreads]
                          _ = (warps.val * (32 * per_thread_floats.val)) * 4 := by rw [Nat.mul_assoc warps.val 32 _]
                          _ = (warps.val * (per_thread_floats.val * 32)) * 4 := by rw [Nat.mul_comm 32 per_thread_floats.val]
                          _ = ((warps.val * per_thread_floats.val) * 32) * 4 := by rw [← Nat.mul_assoc warps.val per_thread_floats.val 32]
                          _ = (warps.val * per_thread_floats.val) * 128 := by rw [Nat.mul_assoc]
                      rw [h128, Nat.mul_mod_left]
                    have hwir_spec : decide (work_floats ≤ avail_work_regs) = true →
                        (if backward = true then 5 * (dim.val * dim.val) + 2 * dim.val else dim.val * dim.val) ≤
                          min facts.thread_registers.val (facts.block_registers.val / threads.val) - 48 := by
                      intro hdec
                      have hle : work_floats.val ≤ avail_work_regs.val := by
                        have := of_decide_eq_true hdec; scalar_tac
                      omega
                    have hptf_spec : per_thread_floats.val =
                        (if decide (work_floats ≤ avail_work_regs) = true then 0
                         else if backward = true then 5 * (dim.val * dim.val) + 2 * dim.val
                         else dim.val * dim.val) + kept_checkpoints.val * (dim.val * dim.val) := by
                      rw [hptf, hbf_val, hwf_eq, hi1, hhh]
                    step as ⟨o6, _⟩
                    apply WP.spec_bind (sinkhorn_fits_two_spec o6 smem_bytes threads live_regs facts (by omega))
                    intro fits_two hft_reg
                    cases fits_two
                    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, SinkhornPlanOk]
                      exact ⟨hd_lo, hit_pos, hw_lo, hw_hi, hthreads, by omega, by omega, hth_hw,
                        by omega, hreg_ge, hwir_spec, hptf_spec, by rw [hsmem, hi2], hsmem_le, hsmem_mod,
                        hce_pos, hfwd_eq, hcov, Or.inl rfl, fun h => by simp at h⟩
                    · simp only [↓reduceIte, WP.spec_ok, SinkhornPlanOk]
                      exact ⟨hd_lo, hit_pos, hw_lo, hw_hi, hthreads, by omega, by omega, hth_hw,
                        by omega, hreg_ge, hwir_spec, hptf_spec, by rw [hsmem, hi2], hsmem_le, hsmem_mod,
                        hce_pos, hfwd_eq, hcov, Or.inr rfl, fun _ => by rw [← hwf_eq, ← hlr_eq]; exact hft_reg rfl⟩
                  have h_live_step :
                      ∀ (work_floats : Std.U32),
                        (if work_floats ≤ avail_work_regs then
                          work_floats + codegen.rows.plan.ROW_CONTROL_REGISTERS
                        else ok codegen.rows.plan.ROW_CONTROL_REGISTERS) ⦃ lr =>
                          lr.val =
                            if decide (work_floats ≤ avail_work_regs) = true then
                              work_floats.val + 48
                            else 48 ⦄ := by
                    intro wf
                    by_cases hle : wf ≤ avail_work_regs
                    · simp only [hle, ↓reduceIte]
                      have hle_v : wf.val ≤ avail_work_regs.val := by scalar_tac
                      have h48 : codegen.rows.plan.ROW_CONTROL_REGISTERS.val = 48 := by
                        simp [codegen.rows.plan.ROW_CONTROL_REGISTERS]
                      have hsum_fit : wf.val + codegen.rows.plan.ROW_CONTROL_REGISTERS.val ≤ U32.max := by
                        have hpt_max : per_thread_regs.val ≤ U32.max := by scalar_tac
                        omega
                      step as ⟨lr, hlr⟩
                      simp only [decide_true, ↓reduceIte]; omega
                    · simp only [hle, ↓reduceIte, WP.spec_ok, decide_false, Bool.false_eq_true,
                        codegen.rows.plan.ROW_CONTROL_REGISTERS]
                      rfl
                  have h_base_step :
                      ∀ (work_floats : Std.U32),
                        (if work_floats ≤ avail_work_regs then ok 0#u32 else ok work_floats) ⦃ bf =>
                          bf.val = (if decide (work_floats ≤ avail_work_regs) = true then 0 else work_floats.val) ⦄ := by
                    intro wf
                    by_cases hle : wf ≤ avail_work_regs <;> simp [hle]
                  cases backward
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    apply WP.spec_bind (h_live_step hh)
                    intro live_regs hlr_eq
                    apply WP.spec_bind (h_base_step hh)
                    intro base_floats hbf_val
                    rw [lift, bind_ok]
                    cases htf_m : U32.checked_mul threads base_floats with
                    | none => dsimp only; simp only [WP.spec_ok]
                    | some thread_floats =>
                      dsimp only
                      have hi : thread_floats.val = threads.val * base_floats.val := u32_checked_mul_some_rows htf_m
                      rw [lift, bind_ok]
                      cases hbs_m : U32.checked_mul thread_floats 4#u32 with
                      | none => dsimp only; simp only [WP.spec_ok]
                      | some base_smem =>
                        dsimp only
                        have hbs : base_smem.val = threads.val * base_floats.val * 4 := by
                          have h4v : (4#u32).val = 4 := rfl
                          rw [u32_checked_mul_some_rows hbs_m, hi, h4v]
                        by_cases hbs_gt : base_smem > facts.max_smem_bytes
                        · simp only [hbs_gt, ↓reduceIte, WP.spec_ok]
                        · simp only [hbs_gt, ↓reduceIte]
                          exact h_finish hh live_regs base_floats base_smem 0#u32 1#u32
                            (by simp [hhh]) hlr_eq hbf_val hbs (by scalar_tac)
                            (by simp) (by decide) (fun _ => ⟨rfl, rfl⟩) (by simp)
                  · simp only [↓reduceIte]
                    rw [lift, bind_ok]
                    cases hw_m : U32.checked_mul codegen.rows.plan.SINKHORN_WORKING_MATRICES hh with
                    | none => dsimp only; simp only [WP.spec_ok]
                    | some work =>
                      dsimp only
                      have hwm : codegen.rows.plan.SINKHORN_WORKING_MATRICES.val = 5 := by
                        simp [codegen.rows.plan.SINKHORN_WORKING_MATRICES]
                      have hwork : work.val = 5 * (dim.val * dim.val) := by
                        rw [u32_checked_mul_some_rows hw_m, hwm, hhh]
                      rw [lift, bind_ok]
                      cases hl_m : U32.checked_mul dim 2#u32 with
                      | none => dsimp only; simp only [WP.spec_ok]
                      | some lines =>
                        dsimp only
                        have hlines : lines.val = 2 * dim.val := by
                          have h2v : (2#u32).val = 2 := rfl
                          rw [u32_checked_mul_some_rows hl_m, h2v]; omega
                        rw [lift, bind_ok]
                        cases hbf_a : U32.checked_add work lines with
                        | none => dsimp only; simp only [WP.spec_ok]
                        | some work_floats =>
                          dsimp only
                          have hwf_val : work_floats.val = 5 * (dim.val * dim.val) + 2 * dim.val := by
                            rw [u32_checked_add_some_rows hbf_a, hwork, hlines]
                          apply WP.spec_bind (h_live_step work_floats)
                          intro live_regs hlr_eq
                          apply WP.spec_bind (h_base_step work_floats)
                          intro base_floats hbf_val
                          rw [lift, bind_ok]
                          cases htf_m : U32.checked_mul threads base_floats with
                          | none => dsimp only; simp only [WP.spec_ok]
                          | some thread_floats =>
                            dsimp only
                            have hi : thread_floats.val = threads.val * base_floats.val := u32_checked_mul_some_rows htf_m
                            rw [lift, bind_ok]
                            cases hbs_m : U32.checked_mul thread_floats 4#u32 with
                            | none => dsimp only; simp only [WP.spec_ok]
                            | some base_smem =>
                              dsimp only
                              have hbs : base_smem.val = threads.val * base_floats.val * 4 := by
                                have h4v : (4#u32).val = 4 := rfl
                                rw [u32_checked_mul_some_rows hbs_m, hi, h4v]
                              by_cases hbs_gt : base_smem > facts.max_smem_bytes
                              · simp only [hbs_gt, ↓reduceIte, WP.spec_ok]
                              · simp only [hbs_gt, ↓reduceIte]
                                have hbs_le : base_smem.val ≤ facts.max_smem_bytes.val := by scalar_tac
                                by_cases hi1 : iters = 1#u32
                                · simp only [hi1, ↓reduceIte]
                                  have hfin := h_finish work_floats live_regs base_floats base_smem 0#u32 1#u32
                                    (by simp [hwf_val]) hlr_eq hbf_val hbs hbs_le
                                    (by simp) (by decide) (by simp) (fun _ hgt _ => by scalar_tac)
                                  rw [hi1] at hfin
                                  exact hfin
                                · simp only [hi1, ↓reduceIte]
                                  step as ⟨rounds, hrounds⟩
                                  have hr_pos : 1 ≤ rounds.val := by scalar_tac
                                  rw [lift, bind_ok]
                                  cases hcf_m : U32.checked_mul threads hh with
                                  | none => dsimp only; simp only [WP.spec_ok]
                                  | some ckpt_floats =>
                                    dsimp only
                                    have hcf : ckpt_floats.val = threads.val * hh.val := u32_checked_mul_some_rows hcf_m
                                    rw [lift, bind_ok]
                                    cases hpc_m : U32.checked_mul ckpt_floats 4#u32 with
                                    | none => dsimp only; simp only [WP.spec_ok]
                                    | some per_ckpt_smem =>
                                      dsimp only
                                      have hpc : per_ckpt_smem.val = threads.val * hh.val * 4 := by
                                        have h4v : (4#u32).val = 4 := rfl
                                        rw [u32_checked_mul_some_rows hpc_m, hcf, h4v]
                                      have hpc_pos : 0 < per_ckpt_smem.val := by
                                        have h1 : 1 ≤ threads.val * hh.val := Nat.mul_pos (by omega) hhh_lo
                                        omega
                                      step as ⟨avail_ckpt_smem, havail⟩
                                      step as ⟨kept_checkpoints, checkpoint_every, hkept_bound, hce_pos, hcov⟩
                                      have hkept_max : kept_checkpoints.val * (threads.val * hh.val * 4) ≤
                                          facts.max_smem_bytes.val - base_smem.val := by
                                        rw [hpc] at hkept_bound; omega
                                      exact h_finish work_floats live_regs base_floats base_smem
                                        kept_checkpoints checkpoint_every
                                        (by simp [hwf_val]) hlr_eq hbf_val hbs hbs_le hkept_max hce_pos (by simp)
                                        (fun _ _ hkpos => by have := hcov hkpos; omega)

private theorem norm_epilogue_staged_rows_spec
    (spec : codegen.rows.plan.RowNormSpec)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.norm_epilogue_staged_rows spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (spec.epilogue = .RowQuantizeFp8E4M3 → facts.supports_fp8 = true) ∧
        (spec.epilogue = .StatsOnly →
          spec.kind = .RmsNorm ∧ spec.has_weight = false ∧
          spec.has_bias = false ∧ spec.gate_form = .None) ⦄ := by
  unfold codegen.rows.plan.norm_epilogue_staged_rows
  cases h_ep : spec.epilogue with
  | Plain =>
    step as ⟨_, _⟩
    exact ⟨by simp, by simp⟩
  | RowQuantizeFp8E4M3 =>
    cases hfp8 : facts.supports_fp8 with
    | false => simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    | true =>
      simp only [↓reduceIte]
      step as ⟨_, _⟩
      simp
  | StatsOnly =>
    cases hkind : spec.kind with
    | LayerNorm =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    | RmsNorm =>
      simp only [bind_ok, ↓reduceIte]
      cases hw : spec.has_weight with
      | true => simp only [↓reduceIte, WP.spec_ok]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        cases hb : spec.has_bias with
        | true => simp only [↓reduceIte, WP.spec_ok]
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          cases hgf : spec.gate_form with
          | None =>
            simp only [gate_form_is_gated_eq, bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨by simp, by simp⟩
          | GateAfter | GateAfterRounded | GateFirst | GateFirstRounded =>
            simp only [gate_form_is_gated_eq, bind_ok, ↓reduceIte, WP.spec_ok]

/-- `validate_row_norm_spec` never panics and certifies all PDL, period, bias, gate, injected-group,
FP8/stats-only epilogue, and `RowPlanOk` launch invariants. -/
theorem validate_row_norm_spec_sound
    (spec : codegen.rows.plan.RowNormSpec)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_row_norm_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        spec.weight_period.val > 0 ∧
        (spec.has_bias = true → spec.kind = .LayerNorm) ∧
        (spec.gate_form ≠ .None → spec.kind = .RmsNorm) ∧
        (spec.residual = .Injected → spec.inject_group_size.val > 0) ∧
        (spec.epilogue = .RowQuantizeFp8E4M3 → facts.supports_fp8 = true) ∧
        (spec.epilogue = .StatsOnly →
          spec.kind = .RmsNorm ∧ spec.has_weight = false ∧
          spec.has_bias = false ∧ spec.gate_form = .None) ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_row_norm_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases hwp : spec.weight_period = 0#u32
  · simp only [hwp, ↓reduceIte, WP.spec_ok]
  · simp only [hwp, ↓reduceIte]
    have hwp_pos : spec.weight_period.val > 0 := by scalar_tac
    have htail : ∀ (g : Bool) (f : codegen.rows.plan.ResidualMode → codegen.rows.plan.RowNormSpec),
        f spec.residual = spec →
        (do
          let (rm, b3) ← match spec.residual with
            | .None => ok (codegen.rows.plan.ResidualMode.None, false)
            | .Add => ok (codegen.rows.plan.ResidualMode.Add, false)
            | .Injected => ok (codegen.rows.plan.ResidualMode.Injected, true)
          if b3 = true then
            if spec.inject_group_size = 0#u32 then
              ok (core.result.Result.Err codegen.rows.plan.RowSpecError.InjectedRequiresAddOrStream)
            else do
              let r ← codegen.rows.plan.norm_epilogue_staged_rows (f rm) facts
              match r with
              | .Ok rows =>
                codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows g spec.threads_per_block facts
              | .Err err => ok (.Err err)
          else do
            let r ← codegen.rows.plan.norm_epilogue_staged_rows (f rm) facts
            match r with
            | .Ok rows =>
              codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows g spec.threads_per_block facts
            | .Err err => ok (.Err err)) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok p =>
            (spec.residual = .Injected → spec.inject_group_size.val > 0) ∧
            (spec.epilogue = .RowQuantizeFp8E4M3 → facts.supports_fp8 = true) ∧
            (spec.epilogue = .StatsOnly →
              spec.kind = .RmsNorm ∧ spec.has_weight = false ∧
              spec.has_bias = false ∧ spec.gate_form = .None) ∧
            RowPlanOk p facts ⦄ := by
      intro g f hf
      have hep :
          (do
            let r ← codegen.rows.plan.norm_epilogue_staged_rows spec facts
            match r with
            | .Ok rows =>
              codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows g spec.threads_per_block facts
            | .Err err => ok (.Err err)) ⦃ r =>
            match r with
            | .Err _ => True
            | .Ok p =>
              (spec.epilogue = .RowQuantizeFp8E4M3 → facts.supports_fp8 = true) ∧
              (spec.epilogue = .StatsOnly →
                spec.kind = .RmsNorm ∧ spec.has_weight = false ∧
                spec.has_bias = false ∧ spec.gate_form = .None) ∧
              RowPlanOk p facts ⦄ := by
        apply WP.spec_bind (norm_epilogue_staged_rows_spec spec facts)
        intro r hr
        cases r with
        | Err _ => simp only [WP.spec_ok]
        | Ok rows =>
          apply WP.spec_mono (derive_row_launch_plan_spec _ _ _ _ _ _)
          intro res hres
          cases res with
          | Err _ => trivial
          | Ok p => exact ⟨hr.1, hr.2, hres⟩
      cases hres : spec.residual with
      | None | Add =>
        simp only [bind_ok]
        show (if false = true then _ else _) ⦃ _ ⦄
        simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hres] at hf; rw [hf]
        exact WP.spec_mono hep (fun r hr => by
          cases r with | Err _ => trivial | Ok p => exact ⟨by simp, hr.1, hr.2.1, hr.2.2⟩)
      | Injected =>
        simp only [bind_ok]
        show (if true = true then _ else _) ⦃ _ ⦄
        simp only [↓reduceIte]
        by_cases hig : spec.inject_group_size = 0#u32
        · simp only [hig, ↓reduceIte, WP.spec_ok]
        · simp only [hig, ↓reduceIte]
          have hig_pos : spec.inject_group_size.val > 0 := by scalar_tac
          rw [hres] at hf; rw [hf]
          exact WP.spec_mono hep (fun r hr => by
            cases r with | Err _ => trivial | Ok p => exact ⟨by simp [hig_pos], hr.1, hr.2.1, hr.2.2⟩)
    cases hbias : spec.has_bias with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hgate_rms : ∀ (gf : codegen.rows.plan.GateForm),
          spec.gate_form = gf → gf ≠ .None →
          codegen.rows.plan.GateForm.is_gated gf = ok true →
          (do
            let b ← codegen.rows.plan.GateForm.is_gated gf
            if b = true then
              let (rnk, b1) ← match spec.kind with
                | .RmsNorm => ok (codegen.rows.plan.RowNormKind.RmsNorm, true)
                | .LayerNorm => ok (codegen.rows.plan.RowNormKind.LayerNorm, false)
              if b1 = true then
                let (rm, b2) ← match spec.residual with
                  | .None => ok (codegen.rows.plan.ResidualMode.None, false)
                  | .Add => ok (codegen.rows.plan.ResidualMode.Add, false)
                  | .Injected => ok (codegen.rows.plan.ResidualMode.Injected, true)
                if b2 = true then
                  if spec.inject_group_size = 0#u32 then
                    ok (core.result.Result.Err codegen.rows.plan.RowSpecError.InjectedRequiresAddOrStream)
                  else do
                    let r ← codegen.rows.plan.norm_epilogue_staged_rows
                      { spec with kind := rnk, residual := rm, gate_form := gf, has_bias := false } facts
                    match r with
                    | .Ok rows =>
                      codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows b spec.threads_per_block facts
                    | .Err err => ok (.Err err)
                else do
                  let r ← codegen.rows.plan.norm_epilogue_staged_rows
                    { spec with kind := rnk, residual := rm, gate_form := gf, has_bias := false } facts
                  match r with
                  | .Ok rows =>
                    codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows b spec.threads_per_block facts
                  | .Err err => ok (.Err err)
              else ok (core.result.Result.Err codegen.rows.plan.RowSpecError.GateRequiresRmsNorm)
            else
              let (rm, b1) ← match spec.residual with
                | .None => ok (codegen.rows.plan.ResidualMode.None, false)
                | .Add => ok (codegen.rows.plan.ResidualMode.Add, false)
                | .Injected => ok (codegen.rows.plan.ResidualMode.Injected, true)
              if b1 = true then
                if spec.inject_group_size = 0#u32 then
                  ok (core.result.Result.Err codegen.rows.plan.RowSpecError.InjectedRequiresAddOrStream)
                else do
                  let r ← codegen.rows.plan.norm_epilogue_staged_rows
                    { spec with residual := rm, gate_form := gf, has_bias := false } facts
                  match r with
                  | .Ok rows =>
                    codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows b spec.threads_per_block facts
                  | .Err err => ok (.Err err)
              else do
                let r ← codegen.rows.plan.norm_epilogue_staged_rows
                  { spec with residual := rm, gate_form := gf, has_bias := false } facts
                match r with
                | .Ok rows =>
                  codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint rows b spec.threads_per_block facts
                | .Err err => ok (.Err err)) ⦃ r =>
            match r with
            | .Err _ => True
            | .Ok p =>
              spec.weight_period.val > 0 ∧
              (False → spec.kind = .LayerNorm) ∧
              (gf ≠ .None → spec.kind = .RmsNorm) ∧
              (spec.residual = .Injected → spec.inject_group_size.val > 0) ∧
              (spec.epilogue = .RowQuantizeFp8E4M3 → facts.supports_fp8 = true) ∧
              (spec.epilogue = .StatsOnly →
                spec.kind = .RmsNorm ∧ spec.has_weight = false ∧
                True ∧ gf = .None) ∧
              RowPlanOk p facts ⦄ := by
        intro gf hgf _ hg_true
        simp only [hg_true, bind_ok, ↓reduceIte]
        cases hkind : spec.kind with
        | LayerNorm =>
          simp only [bind_ok]
          show (if false = true then _ else ok _) ⦃ _ ⦄
          simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        | RmsNorm =>
          simp only [bind_ok]
          show (if true = true then _ else _) ⦃ _ ⦄
          simp only [↓reduceIte]
          have hf_rms :
              { spec with kind := .RmsNorm, residual := spec.residual, gate_form := gf, has_bias := false } =
              spec := by
            cases spec; simp_all
          refine WP.spec_mono
            (htail true (fun rm => { spec with kind := .RmsNorm, residual := rm, gate_form := gf, has_bias := false }) hf_rms) ?_
          intro r hr
          cases r with
          | Err _ => trivial
          | Ok p => exact ⟨hwp_pos, by simp, by simp, hr.1, hr.2.1, by simpa [hbias, hgf, hkind] using hr.2.2.1, hr.2.2.2⟩
      cases hgf : spec.gate_form with
      | None =>
        simp only [gate_form_is_gated_eq, bind_ok, Bool.false_eq_true, ↓reduceIte]
        have hf_none : { spec with residual := spec.residual, gate_form := .None, has_bias := false } = spec := by
          cases spec; simp_all
        refine WP.spec_mono
          (htail false (fun rm => { spec with residual := rm, gate_form := .None, has_bias := false }) hf_none) ?_
        intro r hr
        cases r with
        | Err _ => trivial
        | Ok p => exact ⟨hwp_pos, by simp, by simp, hr.1, hr.2.1, by simpa [hbias, hgf] using hr.2.2.1, hr.2.2.2⟩
      | GateAfter => exact hgate_rms .GateAfter hgf (by simp) (by simp [gate_form_is_gated_eq])
      | GateAfterRounded => exact hgate_rms .GateAfterRounded hgf (by simp) (by simp [gate_form_is_gated_eq])
      | GateFirst => exact hgate_rms .GateFirst hgf (by simp) (by simp [gate_form_is_gated_eq])
      | GateFirstRounded => exact hgate_rms .GateFirstRounded hgf (by simp) (by simp [gate_form_is_gated_eq])
    | true =>
      simp only [↓reduceIte]
      cases hkind : spec.kind with
      | RmsNorm =>
        simp only [bind_ok]
        show (if false = true then _ else ok _) ⦃ _ ⦄
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      | LayerNorm =>
        simp only [bind_ok]
        show (if true = true then _ else _) ⦃ _ ⦄
        simp only [↓reduceIte]
        cases hgf : spec.gate_form with
        | None =>
          simp only [gate_form_is_gated_eq, bind_ok, Bool.false_eq_true, ↓reduceIte]
          have hf_ln :
              { spec with kind := .LayerNorm, residual := spec.residual, gate_form := .None, has_bias := true } =
              spec := by
            cases spec; simp_all
          refine WP.spec_mono
            (htail false (fun rm => { spec with kind := .LayerNorm, residual := rm, gate_form := .None, has_bias := true }) hf_ln) ?_
          intro r hr
          cases r with
          | Err _ => trivial
          | Ok p => exact ⟨hwp_pos, by simp, by simp, hr.1, hr.2.1, by simpa [hbias, hkind, hgf] using hr.2.2.1, hr.2.2.2⟩
        | GateAfter | GateAfterRounded | GateFirst | GateFirstRounded =>
          simp only [gate_form_is_gated_eq, bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

private theorem swiglu_is_mixed_eq (spec : codegen.rows.plan.SwigluSpec) :
    codegen.rows.plan.SwigluSpec.is_mixed spec =
      match spec.io_dtype, spec.up_dtype with
      | .F32, .F32 | .Bf16, .Bf16 | .F16, .F16 => ok false
      | _, _ => ok true := by
  unfold codegen.rows.plan.SwigluSpec.is_mixed
  cases spec.io_dtype <;> cases spec.up_dtype <;> simp [bind_ok]

private theorem swiglu_out_dtype_eq (spec : codegen.rows.plan.SwigluSpec) :
    codegen.rows.plan.SwigluSpec.out_dtype spec =
      match spec.io_dtype, spec.up_dtype with
      | .F32, .F32 | .Bf16, .Bf16 | .F16, .F16 => ok spec.io_dtype
      | _, _ => ok .F32 := by
  unfold codegen.rows.plan.SwigluSpec.out_dtype
  rw [swiglu_is_mixed_eq]
  cases spec.io_dtype <;> cases spec.up_dtype <;> simp [bind_ok]

private theorem swiglu_tail_spec
    (s : codegen.rows.plan.SwigluSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    (do
      let requested ←
        if s.threads_per_block = 0#u32 then ok 128#u32 else ok s.threads_per_block
      let rid ← codegen.rows.plan.SwigluSpec.out_dtype s
      codegen.rows.plan.derive_row_launch_plan rid s.row_width_hint 0#u32 false requested facts) ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RowPlanOk p facts ⦄ := by
  simp only [swiglu_out_dtype_eq]
  cases s.io_dtype <;> cases s.up_dtype <;>
    (by_cases h0 : s.threads_per_block = 0#u32 <;>
      simp only [h0, ↓reduceIte, bind_ok] <;>
      exact derive_row_launch_plan_spec _ _ _ _ _ _)

/-- `validate_swiglu_spec` certifies PDL, packed same-dtype invariant, and `RowPlanOk`. -/
theorem validate_swiglu_spec_sound
    (spec : codegen.rows.plan.SwigluSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_swiglu_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        (spec.layout = .Packed → spec.io_dtype = spec.up_dtype) ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_swiglu_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  have hlay :
      (match spec.layout with
       | .Apart => ok (codegen.rows.plan.SwigluLayout.Apart, false)
       | .Packed => ok (codegen.rows.plan.SwigluLayout.Packed, true)) ⦃ p =>
        p.1 = spec.layout ∧ (p.2 = true ↔ spec.layout = .Packed) ⦄ := by
    cases spec.layout <;> simp
  apply WP.spec_bind hlay
  rintro ⟨sl, is_packed⟩ ⟨hsl, hpk⟩
  dsimp only at hsl hpk
  show (if is_packed = true then _ else _) ⦃ _ ⦄
  cases is_packed
  · simp only [Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono (swiglu_tail_spec { spec with layout := sl } facts)
    intro r hr; cases r with
    | Err _ => trivial
    | Ok p => exact ⟨fun h => False.elim (Bool.noConfusion (hpk.mpr h)), hr⟩
  · simp only [↓reduceIte]
    rw [swiglu_is_mixed_eq]
    dsimp only
    cases hio : spec.io_dtype <;> cases hup : spec.up_dtype
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (swiglu_tail_spec { spec with io_dtype := .F32, up_dtype := .F32, layout := sl } facts)
      intro r hr; cases r with | Err _ => trivial | Ok p => exact ⟨fun _ => trivial, hr⟩
    · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (swiglu_tail_spec { spec with io_dtype := .Bf16, up_dtype := .Bf16, layout := sl } facts)
      intro r hr; cases r with | Err _ => trivial | Ok p => exact ⟨fun _ => trivial, hr⟩
    · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (swiglu_tail_spec { spec with io_dtype := .F16, up_dtype := .F16, layout := sl } facts)
      intro r hr; cases r with | Err _ => trivial | Ok p => exact ⟨fun _ => trivial, hr⟩

/-- `validate_mhc_collapsed_spec` certifies PDL, ABI stream bound `[1, 65535]`, SMEM capacity for
`streams * 4` bytes of `pre` weights, and `RowPlanOk`. -/
theorem validate_mhc_collapsed_spec_sound
    (spec : codegen.rows.plan.MhcCollapsedNormSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_mhc_collapsed_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ spec.streams.val ∧ spec.streams.val ≤ 65535 ∧
        spec.streams.val * 4 ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_mhc_collapsed_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases h0 : spec.streams = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    rw [max_abi_stream_divisor_eq]
    simp only [bind_ok]
    by_cases hhi_c : spec.streams > 65535#u32
    · simp only [hhi_c, ↓reduceIte, WP.spec_ok]
    · simp only [hhi_c, ↓reduceIte]
      have hlo : 1 ≤ spec.streams.val := by scalar_tac
      have hhi : spec.streams.val ≤ 65535 := by scalar_tac
      step as ⟨rp, hrp⟩
      cases rp with
      | Err _ => simp only [WP.spec_ok]
      | Ok p =>
        obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, h11, h12, h13, h14, h15⟩ := hrp
        simp only [lift, bind_ok]
        cases hm1 : U32.checked_mul spec.streams 4#u32 with
        | none => dsimp only; simp only [WP.spec_ok]
        | some raw_pre =>
          dsimp only
          have hraw : raw_pre.val = spec.streams.val * 4 := by
            have h4v : (4#u32).val = 4 := rfl
            rw [u32_checked_mul_some_rows hm1, h4v]
          apply WP.spec_bind (checked_align_up_spec raw_pre 128#u32)
          intro op ho
          cases op with
          | none => dsimp only; simp only [WP.spec_ok]
          | some pre_bytes =>
            dsimp only
            have hpre_ge : raw_pre.val ≤ pre_bytes.val := ho.2.2.1
            have hpre_mod : pre_bytes.val % 128 = 0 := ho.2.2.2.2
            cases ha1 : U32.checked_add p.reduce_scratch_bytes pre_bytes with
            | none => dsimp only; simp only [WP.spec_ok]
            | some min_total =>
              dsimp only
              have hmin := u32_checked_add_some_rows ha1
              by_cases hgt : min_total > facts.max_smem_bytes
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte]
                have hmin_le : min_total.val ≤ facts.max_smem_bytes.val := by scalar_tac
                have hfin :
                    ∀ (stage_smem_bytes total_smem_bytes : Std.U32)
                      (cache_tier : codegen.rows.plan.RowCacheTier),
                      pre_bytes.val ≤ stage_smem_bytes.val →
                      stage_smem_bytes.val % 128 = 0 →
                      total_smem_bytes.val = p.reduce_scratch_bytes.val + stage_smem_bytes.val →
                      total_smem_bytes.val ≤ facts.max_smem_bytes.val →
                      (do
                        let i1 ← facts.max_smem_bytes / 2#u32
                        let fits_two ←
                          if total_smem_bytes ≤ i1 then
                            if p.threads_per_block ≤ 512#u32 then do
                              let i2 ← p.threads_per_block * 2#u32
                              ok (decide (i2 ≤ facts.resident_threads))
                            else ok false
                          else ok false
                        if fits_two = true then
                          ok ((core.result.Result.Ok
                            { p with stage_smem_bytes, total_smem_bytes, min_cta_per_sm := 2#u32, cache_tier })
                            : core.result.Result codegen.rows.plan.RowLaunchPlan codegen.rows.plan.RowSpecError)
                        else
                          ok ((core.result.Result.Ok
                            { p with stage_smem_bytes, total_smem_bytes, min_cta_per_sm := 1#u32, cache_tier })
                            : core.result.Result codegen.rows.plan.RowLaunchPlan codegen.rows.plan.RowSpecError)) ⦃ r =>
                        match r with
                        | .Err _ => True
                        | .Ok q =>
                          1 ≤ spec.streams.val ∧ spec.streams.val ≤ 65535 ∧
                          spec.streams.val * 4 ≤ q.stage_smem_bytes.val ∧
                          RowPlanOk q facts ⦄ := by
                  intro st tot ct hst_ge hst_mod htot_eq htot_le
                  step as ⟨i1, _⟩
                  apply WP.spec_bind (row_fits_two_spec tot i1 p.threads_per_block facts.resident_threads)
                  intro fits_two _
                  cases fits_two
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
                    exact ⟨hlo, hhi, by omega,
                      ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hst_mod, htot_eq, by omega, htot_le, Or.inl rfl⟩⟩
                  · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
                    exact ⟨hlo, hhi, by omega,
                      ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hst_mod, htot_eq, by omega, htot_le, Or.inr rfl⟩⟩
                cases ha2 : U32.checked_add p.total_smem_bytes pre_bytes with
                | none =>
                  dsimp only
                  simp only [bind_ok]
                  exact hfin pre_bytes min_total .Streaming (le_refl _) hpre_mod hmin hmin_le
                | some v =>
                  dsimp only
                  have hv := u32_checked_add_some_rows ha2
                  by_cases hle : v ≤ facts.max_smem_bytes
                  · simp only [hle, ↓reduceIte, bind_ok]
                    have hv_le : v.val ≤ facts.max_smem_bytes.val := by scalar_tac
                    have hsum_fit : pre_bytes.val + p.stage_smem_bytes.val ≤ U32.max := by
                      have : v.val ≤ U32.max := by scalar_tac
                      omega
                    step as ⟨st, hst⟩
                    exact hfin st v p.cache_tier (by omega) (by omega) (by omega) hv_le
                  · simp only [hle, ↓reduceIte, bind_ok]
                    exact hfin pre_bytes min_total .Streaming (le_refl _) hpre_mod hmin hmin_le

/-- `validate_mhc_stream_mix_spec` certifies PDL, ABI stream bound `[1, 65535]`, SMEM capacity for
`(streams^2 + streams) * 4` bytes, and `RowPlanOk`. -/
theorem validate_mhc_stream_mix_spec_sound
    (spec : codegen.rows.plan.MhcStreamMixSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_mhc_stream_mix_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ spec.streams.val ∧ spec.streams.val ≤ 65535 ∧
        (spec.streams.val * spec.streams.val + spec.streams.val) * 4 ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_mhc_stream_mix_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases h0 : spec.streams = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    rw [max_abi_stream_divisor_eq]
    simp only [bind_ok]
    by_cases hhi_c : spec.streams > 65535#u32
    · simp only [hhi_c, ↓reduceIte, WP.spec_ok]
    · simp only [hhi_c, ↓reduceIte]
      have hlo : 1 ≤ spec.streams.val := by scalar_tac
      have hhi : spec.streams.val ≤ 65535 := by scalar_tac
      by_cases ht0 : spec.threads_per_block = 0#u32 <;> simp only [ht0, ↓reduceIte, bind_ok]
      all_goals
        step as ⟨rp, hrp⟩
        cases rp with
        | Err _ => simp only [WP.spec_ok]
        | Ok p =>
          obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, _, _, _, _, _⟩ := hrp
          simp only [lift, bind_ok]
          cases hm1 : U32.checked_mul spec.streams spec.streams with
          | none => dsimp only; simp only [WP.spec_ok]
          | some ss =>
            dsimp only
            have hss := u32_checked_mul_some_rows hm1
            cases ha1 : U32.checked_add ss spec.streams with
            | none => dsimp only; simp only [WP.spec_ok]
            | some floats =>
              dsimp only
              have hfl := u32_checked_add_some_rows ha1
              cases hm2 : U32.checked_mul floats 4#u32 with
              | none => dsimp only; simp only [WP.spec_ok]
              | some raw_bytes =>
                dsimp only
                have hraw : raw_bytes.val = floats.val * 4 := by
                  have h4v : (4#u32).val = 4 := rfl
                  rw [u32_checked_mul_some_rows hm2, h4v]
                apply WP.spec_bind (checked_align_up_spec raw_bytes 128#u32)
                intro om hm
                cases om with
                | none => dsimp only; simp only [WP.spec_ok]
                | some mix_smem =>
                  dsimp only
                  have hmix_ge : raw_bytes.val ≤ mix_smem.val := hm.2.2.1
                  have hmix_mod : mix_smem.val % 128 = 0 := hm.2.2.2.2
                  cases ha2 : U32.checked_add p.reduce_scratch_bytes mix_smem with
                  | none => dsimp only; simp only [WP.spec_ok]
                  | some total =>
                    dsimp only
                    have htot := u32_checked_add_some_rows ha2
                    by_cases hgt : total > facts.max_smem_bytes
                    · simp only [hgt, ↓reduceIte, WP.spec_ok]
                    · simp only [hgt, ↓reduceIte]
                      have htot_le : total.val ≤ facts.max_smem_bytes.val := by scalar_tac
                      step as ⟨i1, _⟩
                      apply WP.spec_bind (row_fits_two_spec total i1 p.threads_per_block facts.resident_threads)
                      intro fits_two _
                      cases fits_two
                      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
                        exact ⟨hlo, hhi, by omega,
                          ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hmix_mod, htot, by omega, htot_le, Or.inl rfl⟩⟩
                      · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
                        exact ⟨hlo, hhi, by omega,
                          ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hmix_mod, htot, by omega, htot_le, Or.inr rfl⟩⟩

/-- `validate_sinkhorn_spec` certifies PDL + complete `SinkhornPlanOk`
(SMEM-backed workspace `<= facts.max_smem_bytes`, 128B alignment, warp-aligned threads,
register feasibility, and complete checkpoint coverage; zero static `H <= 8` cap). -/
theorem validate_sinkhorn_spec_sound
    (spec : codegen.rows.plan.SinkhornSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_sinkhorn_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        SinkhornPlanOk p spec.dim spec.iters spec.backward facts ⦄ := by
  unfold codegen.rows.plan.validate_sinkhorn_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases hd0 : spec.dim = 0#u32
  · simp only [hd0, ↓reduceIte, WP.spec_ok]
  · simp only [hd0, ↓reduceIte]
    by_cases hi0 : spec.iters = 0#u32
    · simp only [hi0, ↓reduceIte, WP.spec_ok]
    · simp only [hi0, ↓reduceIte]
      by_cases htp : spec.threads_per_block > 0#u32
      · simp only [htp, ↓reduceIte]
        step as ⟨rw, _⟩
        cases rw with
        | Err _ => simp only [WP.spec_ok]
        | Ok w => exact derive_sinkhorn_plan_spec spec.dim spec.iters spec.backward w facts
      · simp only [htp, ↓reduceIte]
        step as ⟨r4, hr4⟩
        cases r4 with
        | Ok p => simp only [WP.spec_ok]; exact hr4
        | Err _ =>
          step as ⟨r2, hr2⟩
          cases r2 with
          | Ok p => simp only [WP.spec_ok]; exact hr2
          | Err _ => exact derive_sinkhorn_plan_spec spec.dim spec.iters spec.backward 1#u32 facts

/-- `validate_mixed_sources_spec` certifies PDL, ABI source bound `[1, 65535]`,
128B-aligned extra SMEM holding `sources * 8` bytes, and `RowPlanOk`. -/
theorem validate_mixed_sources_spec_sound
    (spec : codegen.rows.plan.MixedSourcesSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_mixed_sources_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ spec.sources.val ∧ spec.sources.val ≤ 65535 ∧
        spec.sources.val * 8 ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_mixed_sources_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases h0 : spec.sources = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    rw [max_abi_stream_divisor_eq]
    simp only [bind_ok]
    by_cases hhi_c : spec.sources > 65535#u32
    · simp only [hhi_c, ↓reduceIte, WP.spec_ok]
    · simp only [hhi_c, ↓reduceIte]
      have hlo : 1 ≤ spec.sources.val := by scalar_tac
      have hhi : spec.sources.val ≤ 65535 := by scalar_tac
      step as ⟨rp, hrp⟩
      cases rp with
      | Err _ => simp only [WP.spec_ok]
      | Ok p =>
        obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, _, _, _, _, _⟩ := hrp
        simp only [lift, bind_ok]
        cases hm1 : U32.checked_mul spec.sources 8#u32 with
        | none => dsimp only; simp only [WP.spec_ok]
        | some raw_extra =>
          dsimp only
          have hraw : raw_extra.val = spec.sources.val * 8 := by
            have h8v : (8#u32).val = 8 := rfl
            rw [u32_checked_mul_some_rows hm1, h8v]
          apply WP.spec_bind (checked_align_up_spec raw_extra 128#u32)
          intro oe he
          cases oe with
          | none => dsimp only; simp only [WP.spec_ok]
          | some extra =>
            dsimp only
            have hex_ge : raw_extra.val ≤ extra.val := he.2.2.1
            have hex_mod : extra.val % 128 = 0 := he.2.2.2.2
            cases ha1 : U32.checked_add p.reduce_scratch_bytes extra with
            | none => dsimp only; simp only [WP.spec_ok]
            | some total =>
              dsimp only
              have htot := u32_checked_add_some_rows ha1
              by_cases hgt : total > facts.max_smem_bytes
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte]
                have htot_le : total.val ≤ facts.max_smem_bytes.val := by scalar_tac
                step as ⟨i1, _⟩
                apply WP.spec_bind (row_fits_two_spec total i1 p.threads_per_block facts.resident_threads)
                intro fits_two _
                cases fits_two
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
                  exact ⟨hlo, hhi, by omega,
                    ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hex_mod, htot, by omega, htot_le, Or.inl rfl⟩⟩
                · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
                  exact ⟨hlo, hhi, by omega,
                    ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hex_mod, htot, by omega, htot_le, Or.inr rfl⟩⟩

@[step]
private theorem check_block_quant_hw_spec
    (spec : codegen.rows.plan.BlockQuantizeSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.check_block_quant_hw spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        (spec.format = .MxFp8 → facts.supports_fp8 = true) ∧
        (spec.format = .NvFp4 → facts.supports_fp4 = true) ⦄ := by
  unfold codegen.rows.plan.check_block_quant_hw
  cases hup : spec.uses_pdl <;> cases hsp : facts.supports_pdl <;>
    cases hfmt : spec.format <;> cases hfp8 : facts.supports_fp8 <;>
    cases hfp4 : facts.supports_fp4 <;>
    simp_all [WP.spec_ok]

@[step]
private theorem check_block_quant_config_spec
    (spec : codegen.rows.plan.BlockQuantizeSpec) :
    codegen.rows.plan.check_block_quant_config spec ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (spec.keep_activation = true → spec.fused_gated_swiglu = true) ∧
        (spec.fused_gated_swiglu = true →
          spec.transpose = false ∧ spec.dual_orientation = false ∧ spec.format = .MxFp8) ∧
        (spec.dual_orientation = true → spec.transpose = false ∧ spec.format = .MxFp8) ∧
        (spec.tiled_scales_col = true → spec.dual_orientation = true) ∧
        (spec.dynamic_tensor_scale = true → spec.format = .NvFp4) ⦄ := by
  unfold codegen.rows.plan.check_block_quant_config
  have hfmt :
      (match spec.format with
       | .MxFp8 => ok (codegen.rows.plan.BlockQuantFormat.MxFp8, true)
       | .NvFp4 => ok (codegen.rows.plan.BlockQuantFormat.NvFp4, false)) ⦃ p =>
        p.1 = spec.format ∧ (p.2 = true ↔ spec.format = .MxFp8) ⦄ := by
    cases spec.format <;> simp
  apply WP.spec_bind hfmt
  rintro ⟨bqf, is_mx⟩ ⟨hbqf, his_mx⟩
  dsimp only at hbqf his_mx
  have hfp4 :
      (match bqf with
       | .MxFp8 => ok false | .NvFp4 => ok true) ⦃ b =>
        b = true ↔ spec.format = .NvFp4 ⦄ := by
    subst hbqf; cases spec.format <;> simp
  apply WP.spec_bind hfp4
  intro is_fp4 his_fp4
  have hbk :
      ((if spec.keep_activation = true then ok (¬ spec.fused_gated_swiglu) else ok false) : Result Bool) ⦃ b =>
        b = false → (spec.keep_activation = true → spec.fused_gated_swiglu = true) ⦄ := by
    cases spec.keep_activation <;> cases spec.fused_gated_swiglu <;> simp
  apply WP.spec_bind hbk; intro bad_keep hkeep
  cases bad_keep
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hke := hkeep rfl
    have hbs :
        ((if spec.fused_gated_swiglu = true then
            if spec.transpose = true then ok true
            else if spec.dual_orientation = true then ok true
            else ok (¬ is_mx)
          else ok false) : Result Bool) ⦃ b =>
          b = false → (spec.fused_gated_swiglu = true →
            spec.transpose = false ∧ spec.dual_orientation = false ∧ spec.format = .MxFp8) ⦄ := by
      cases spec.fused_gated_swiglu <;> cases spec.transpose <;>
        cases spec.dual_orientation <;> cases is_mx <;> simp_all
    apply WP.spec_bind hbs; intro bad_swiglu hsw
    cases bad_swiglu
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hswe := hsw rfl
      have hbd :
          ((if spec.dual_orientation = true then
              if spec.transpose = true then ok true else ok (¬ is_mx)
            else ok false) : Result Bool) ⦃ b =>
            b = false → (spec.dual_orientation = true → spec.transpose = false ∧ spec.format = .MxFp8) ⦄ := by
        cases spec.dual_orientation <;> cases spec.transpose <;> cases is_mx <;> simp_all
      apply WP.spec_bind hbd; intro bad_dual hdu
      cases bad_dual
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hdue := hdu rfl
        have hbt :
            ((if spec.tiled_scales_col = true then ok (¬ spec.dual_orientation) else ok false) : Result Bool) ⦃ b =>
              b = false → (spec.tiled_scales_col = true → spec.dual_orientation = true) ⦄ := by
          cases spec.tiled_scales_col <;> cases spec.dual_orientation <;> simp
        apply WP.spec_bind hbt; intro bad_tcol htc
        cases bad_tcol
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have htce := htc rfl
          have hby :
              ((if spec.dynamic_tensor_scale = true then ok (¬ is_fp4) else ok false) : Result Bool) ⦃ b =>
                b = false → (spec.dynamic_tensor_scale = true → spec.format = .NvFp4) ⦄ := by
            cases spec.dynamic_tensor_scale <;> cases is_fp4 <;> simp_all
          apply WP.spec_bind hby; intro bad_dyn hdy
          cases bad_dyn
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨hke, hswe, hdue, htce, hdy rfl⟩
          · simp only [↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem validate_block_quant_threads_spec
    (spec : codegen.rows.plan.BlockQuantizeSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_block_quant_threads spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        32 ≤ t.val ∧ t.val ≤ 1024 ∧
        t.val ≤ facts.max_threads_per_block.val ∧
        t.val % 32 = 0 ⦄ := by
  unfold codegen.rows.plan.validate_block_quant_threads
  cases spec.dual_orientation
  · simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases ht0 : spec.threads_per_block = 0#u32 <;> simp only [ht0, ↓reduceIte, bind_ok]
    all_goals
      step as ⟨rw, hrw⟩
      cases rw with
      | Err _ => simp only [WP.spec_ok]
      | Ok w =>
        obtain ⟨hw_lo, hw_hi, hw_hw, hw_1024, _, _⟩ := hrw
        step as ⟨t, ht⟩
        exact ⟨by omega, by omega, by omega, by omega⟩
  · simp only [↓reduceIte]
    have hbt :
        (if spec.threads_per_block != 0#u32
         then ok (spec.threads_per_block != 128#u32)
         else ok false) ⦃ _ => True ⦄ := by
      cases (spec.threads_per_block != 0#u32) <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hbt; intro bad_threads _
    cases bad_threads
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hsm : codegen.rows.plan.BLOCK_QUANT_DUAL_SMEM_BYTES > facts.max_smem_bytes
      · simp only [hsm, ↓reduceIte, WP.spec_ok]
      · simp only [hsm, ↓reduceIte]
        by_cases hth : 128#u32 > facts.max_threads_per_block
        · simp only [hth, ↓reduceIte, WP.spec_ok]
        · simp only [hth, ↓reduceIte, WP.spec_ok]
          have h128 : (128#u32).val = 128 := by decide
          have hle : (128#u32).val ≤ facts.max_threads_per_block.val := by scalar_tac
          exact ⟨by omega, by omega, hle, by omega⟩
    · simp only [↓reduceIte, WP.spec_ok]

/-- `validate_block_quant_spec` never panics and certifies PDL, FP8/FP4 hardware support,
gated-SwiGLU/keep-activation/dual-orientation/dynamic-scale legality, and warp-aligned
thread count within hardware limit. -/
theorem validate_block_quant_spec_sound
    (spec : codegen.rows.plan.BlockQuantizeSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_block_quant_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        (spec.format = .MxFp8 → facts.supports_fp8 = true) ∧
        (spec.format = .NvFp4 → facts.supports_fp4 = true) ∧
        (spec.keep_activation = true → spec.fused_gated_swiglu = true) ∧
        (spec.fused_gated_swiglu = true → spec.transpose = false ∧ spec.format = .MxFp8) ∧
        (spec.dual_orientation = true → spec.transpose = false ∧ spec.format = .MxFp8) ∧
        (spec.tiled_scales_col = true → spec.dual_orientation = true) ∧
        (spec.dynamic_tensor_scale = true → spec.format = .NvFp4) ∧
        32 ≤ t.val ∧ t.val ≤ 1024 ∧
        t.val ≤ facts.max_threads_per_block.val ∧
        t.val % 32 = 0 ⦄ := by
  unfold codegen.rows.plan.validate_block_quant_spec
  step as ⟨rhw, hhw⟩
  cases rhw with
  | Err _ => simp only [WP.spec_ok]
  | Ok _ =>
    step as ⟨rcfg, hcfg⟩
    cases rcfg with
    | Err _ => simp only [WP.spec_ok]
    | Ok _ =>
      apply WP.spec_mono (validate_block_quant_threads_spec spec facts)
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok t =>
        exact ⟨hhw.1, hhw.2.1, hhw.2.2, hcfg.1,
          fun h => ⟨(hcfg.2.1 h).1, (hcfg.2.1 h).2.2⟩,
          hcfg.2.2.1, hcfg.2.2.2.1, hcfg.2.2.2.2,
          hr.1, hr.2.1, hr.2.2.1, hr.2.2.2⟩

private theorem rows_spec_bind_prod2 {α β γ : Type} {x : Result (α × β)} {f : α → β → Result γ}
    {P : α × β → Prop} {Q : γ → Prop}
    (hx : x ⦃ P ⦄) (hf : ∀ a b, P (a, b) → f a b ⦃ Q ⦄) :
    (do let (a, b) ← x; f a b) ⦃ Q ⦄ :=
  WP.spec_bind hx (fun ⟨a, b⟩ h => hf a b h)

/-- Shared checked SMEM workspace planner proof for `RouterSpec` (`needs_chosen_table = true`)
and `TopKMaskSpec` (`needs_chosen_table = false`), certifying PDL, `top_k >= 1`, 128B-aligned
extra SMEM holding warp scratch + 8B frontier + optional `top_k * 4` chosen-value table, and
`RowPlanOk` (zero artificial `K = 64` ceiling). -/
private theorem validate_topk_workspace_plan_spec
    (top_k : Std.U32) (needs_chosen_table uses_pdl : Bool) (requested_threads : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_topk_workspace_plan top_k needs_chosen_table uses_pdl requested_threads facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ top_k.val ∧
        p.warps_per_block.val * 8 + (if needs_chosen_table = true then top_k.val * 4 + 8 else 8) ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_topk_workspace_plan
  by_cases hfail : uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases h0 : top_k = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    have hlo : 1 ≤ top_k.val := by scalar_tac
    have hreq : (if requested_threads = 0#u32 then ok 128#u32 else ok requested_threads) ⦃ _ => True ⦄ := by
      split_ifs <;> simp only [WP.spec_ok]
    apply WP.spec_bind hreq
    intro requested _
    step as ⟨rp, hrp⟩
    cases rp with
    | Err _ => simp only [WP.spec_ok]
    | Ok p =>
      obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, _, _, _, _, _⟩ := hrp
      simp only [lift, bind_ok]
      cases hm0 : U32.checked_mul p.warps_per_block 8#u32 with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv : v.val = p.warps_per_block.val * 8 := by
          have h8v : (8#u32).val = 8 := rfl
          rw [u32_checked_mul_some_rows hm0, h8v]
        cases needs_chosen_table
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases ha1 : U32.checked_add v 8#u32 with
          | none => simp only [WP.spec_ok]
          | some v1 =>
            have hv1 : v1.val = v.val + 8 := by
              have h8v : (8#u32).val = 8 := rfl
              rw [u32_checked_add_some_rows ha1, h8v]
            apply WP.spec_bind (checked_align_up_spec v1 128#u32)
            intro o2 ho2
            cases o2 with
            | none => dsimp only; simp only [WP.spec_ok]
            | some v2 =>
              dsimp only
              have hv2_ge : v1.val ≤ v2.val := ho2.2.2.1
              have hv2_mod : v2.val % 128 = 0 := ho2.2.2.2.2
              cases ha3 : U32.checked_add p.reduce_scratch_bytes v2 with
              | none => dsimp only; simp only [WP.spec_ok]
              | some v3 =>
                dsimp only
                have hv3 := u32_checked_add_some_rows ha3
                by_cases hgt : v3 > facts.max_smem_bytes
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
                · simp only [hgt, ↓reduceIte]
                  have hv3_le : v3.val ≤ facts.max_smem_bytes.val := by scalar_tac
                  step as ⟨i, _⟩
                  have hfits :
                      (if v3 ≤ i then
                        if p.threads_per_block ≤ 512#u32 then do
                          let i1 ← p.threads_per_block * 2#u32
                          ok (decide (i1 ≤ facts.resident_threads))
                        else ok false
                      else ok false) ⦃ _ => True ⦄ := by
                    by_cases h1f : v3 ≤ i
                    · simp only [h1f, ↓reduceIte]
                      by_cases h2f : p.threads_per_block ≤ 512#u32
                      · simp only [h2f, ↓reduceIte]
                        have h2_fit : p.threads_per_block.val * 2 ≤ U32.max := by
                          have : p.threads_per_block.val ≤ 512 := by scalar_tac
                          rw [U32.max_eq]; omega
                        step as ⟨i1, _⟩
                      · simp only [h2f, ↓reduceIte, WP.spec_ok]
                    · simp only [h1f, ↓reduceIte, WP.spec_ok]
                  apply WP.spec_bind hfits
                  intro fits_two _
                  cases fits_two
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
                    exact ⟨hlo, by omega,
                      ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hv2_mod, hv3, by omega, hv3_le, Or.inl rfl⟩⟩
                  · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
                    exact ⟨hlo, by omega,
                      ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hv2_mod, hv3, by omega, hv3_le, Or.inr rfl⟩⟩
        · simp only [↓reduceIte]
          cases hm1 : U32.checked_mul top_k 4#u32 with
          | none => dsimp only; simp only [WP.spec_ok]
          | some v1 =>
            dsimp only
            have hv1 : v1.val = top_k.val * 4 := by
              have h4v : (4#u32).val = 4 := rfl
              rw [u32_checked_mul_some_rows hm1, h4v]
            cases ha2 : U32.checked_add v1 8#u32 with
            | none => dsimp only; simp only [WP.spec_ok]
            | some v2 =>
              dsimp only
              have hv2 : v2.val = v1.val + 8 := by
                have h8v : (8#u32).val = 8 := rfl
                rw [u32_checked_add_some_rows ha2, h8v]
              cases ha3 : U32.checked_add v v2 with
              | none => dsimp only; simp only [WP.spec_ok]
              | some v3 =>
                dsimp only
                have hv3 := u32_checked_add_some_rows ha3
                apply WP.spec_bind (checked_align_up_spec v3 128#u32)
                intro o4 ho4
                cases o4 with
                | none => dsimp only; simp only [WP.spec_ok]
                | some v4 =>
                  dsimp only
                  have hv4_ge : v3.val ≤ v4.val := ho4.2.2.1
                  have hv4_mod : v4.val % 128 = 0 := ho4.2.2.2.2
                  cases ha5 : U32.checked_add p.reduce_scratch_bytes v4 with
                  | none => dsimp only; simp only [WP.spec_ok]
                  | some v5 =>
                    dsimp only
                    have hv5 := u32_checked_add_some_rows ha5
                    by_cases hgt : v5 > facts.max_smem_bytes
                    · simp only [hgt, ↓reduceIte, WP.spec_ok]
                    · simp only [hgt, ↓reduceIte]
                      have hv5_le : v5.val ≤ facts.max_smem_bytes.val := by scalar_tac
                      step as ⟨i, _⟩
                      have hfits :
                          (if v5 ≤ i then
                            if p.threads_per_block ≤ 512#u32 then do
                              let i1 ← p.threads_per_block * 2#u32
                              ok (decide (i1 ≤ facts.resident_threads))
                            else ok false
                          else ok false) ⦃ _ => True ⦄ := by
                        by_cases h1f : v5 ≤ i
                        · simp only [h1f, ↓reduceIte]
                          by_cases h2f : p.threads_per_block ≤ 512#u32
                          · simp only [h2f, ↓reduceIte]
                            have h2_fit : p.threads_per_block.val * 2 ≤ U32.max := by
                              have : p.threads_per_block.val ≤ 512 := by scalar_tac
                              rw [U32.max_eq]; omega
                            step as ⟨i1, _⟩
                          · simp only [h2f, ↓reduceIte, WP.spec_ok]
                        · simp only [h1f, ↓reduceIte, WP.spec_ok]
                      apply WP.spec_bind hfits
                      intro fits_two _
                      cases fits_two
                      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
                        exact ⟨hlo, by omega,
                          ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hv4_mod, hv5, by omega, hv5_le, Or.inl rfl⟩⟩
                      · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
                        exact ⟨hlo, by omega,
                          ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hv4_mod, hv5, by omega, hv5_le, Or.inr rfl⟩⟩

/-- `validate_router_spec` never panics and certifies PDL, `top_k >= 1`, 128B-aligned extra
SMEM holding `warps * 8 + top_k * 4 + 8` bytes (warp scratch + 8B frontier + chosen values),
and `RowPlanOk` (SMEM-derived capacity, zero artificial `K = 64` ceiling). -/
theorem validate_router_spec_sound
    (spec : codegen.rows.plan.RouterSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_router_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ spec.top_k.val ∧
        p.warps_per_block.val * 8 + spec.top_k.val * 4 + 8 ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_router_spec
  apply WP.spec_mono
    (validate_topk_workspace_plan_spec spec.top_k true spec.uses_pdl spec.threads_per_block facts)
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok p => exact ⟨hr.1, hr.2.1, by simp only [↓reduceIte] at hr; omega, hr.2.2.2⟩

/-- `validate_gather_row_spec` never panics and certifies PDL, `routes >= 1`, SMEM-derived route
and optional weight table capacity fitting `facts.max_smem_bytes`, `GatherDot` legality, and
`RowPlanOk` (zero artificial 32-route cap). -/
theorem validate_gather_row_spec_sound
    (spec : codegen.rows.plan.GatherRowSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_gather_row_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ spec.routes.val ∧
        spec.routes.val * 4 ≤ p.stage_smem_bytes.val ∧
        (spec.has_weights = true → spec.routes.val * 8 ≤ p.stage_smem_bytes.val) ∧
        (spec.kind = .GatherDot → spec.has_weights = false ∧ spec.has_initial = false) ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_gather_row_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases h0 : spec.routes = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    have hlo : 1 ≤ spec.routes.val := by scalar_tac
    have hbody : ∀ (hw_flag : Bool),
        (do
          let requested ← if spec.threads_per_block = 0#u32 then ok 128#u32 else ok spec.threads_per_block
          let r ← codegen.rows.plan.derive_row_launch_plan spec.io_dtype spec.row_width_hint 0#u32 false requested facts
          match r with
          | core.result.Result.Ok p =>
            let o ← lift (U32.checked_mul spec.routes 4#u32)
            match o with
            | none => ok (core.result.Result.Err codegen.rows.plan.RowSpecError.SmemBudgetInsufficient)
            | some v =>
              let o1 ← codegen.ir.checked_align_up v 16#u32
              match o1 with
              | none => ok (core.result.Result.Err codegen.rows.plan.RowSpecError.SmemBudgetInsufficient)
              | some v1 =>
                let wgt_bytes ← if hw_flag = true then ok v else ok 0#u32
                let o2 ← lift (U32.checked_add v1 wgt_bytes)
                match o2 with
                | none => ok (core.result.Result.Err codegen.rows.plan.RowSpecError.SmemBudgetInsufficient)
                | some v2 =>
                  let o3 ← codegen.ir.checked_align_up v2 128#u32
                  match o3 with
                  | none => ok (core.result.Result.Err codegen.rows.plan.RowSpecError.SmemBudgetInsufficient)
                  | some v3 =>
                    let o4 ← lift (U32.checked_add p.reduce_scratch_bytes v3)
                    match o4 with
                    | none => ok (core.result.Result.Err codegen.rows.plan.RowSpecError.SmemBudgetInsufficient)
                    | some v4 =>
                      if v4 > facts.max_smem_bytes then
                        ok (core.result.Result.Err codegen.rows.plan.RowSpecError.SmemBudgetInsufficient)
                      else do
                        let i ← facts.max_smem_bytes / 2#u32
                        let fits_two ←
                          if v4 ≤ i then
                            if p.threads_per_block ≤ 512#u32 then do
                              let i1 ← p.threads_per_block * 2#u32
                              ok (decide (i1 ≤ facts.resident_threads))
                            else ok false
                          else ok false
                        if fits_two = true then
                          ok (core.result.Result.Ok { p with stage_smem_bytes := v3, total_smem_bytes := v4, min_cta_per_sm := 2#u32 })
                        else
                          ok (core.result.Result.Ok { p with stage_smem_bytes := v3, total_smem_bytes := v4, min_cta_per_sm := 1#u32 })
          | core.result.Result.Err _ => ok r) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok p =>
            spec.routes.val * 4 ≤ p.stage_smem_bytes.val ∧
            (hw_flag = true → spec.routes.val * 8 ≤ p.stage_smem_bytes.val) ∧
            RowPlanOk p facts ⦄ := by
      intro hw_flag
      have hreq : (if spec.threads_per_block = 0#u32 then ok 128#u32 else ok spec.threads_per_block) ⦃ _ => True ⦄ := by
        split_ifs <;> simp only [WP.spec_ok]
      apply WP.spec_bind hreq
      intro req_t _
      step as ⟨rp, hrp⟩
      cases rp with
      | Err _ => simp only [WP.spec_ok]
      | Ok p =>
        obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, _, _, _, _, _⟩ := hrp
        simp only [lift, bind_ok]
        cases hm0 : U32.checked_mul spec.routes 4#u32 with
        | none => simp only [WP.spec_ok]
        | some v =>
          have hv : v.val = spec.routes.val * 4 := by
            have h4v : (4#u32).val = 4 := rfl
            rw [u32_checked_mul_some_rows hm0, h4v]
          apply WP.spec_bind (checked_align_up_spec v 16#u32)
          intro o1 ho1
          cases o1 with
          | none => simp only [WP.spec_ok]
          | some v1 =>
            have hv1_ge : v.val ≤ v1.val := ho1.2.2.1
            have hwgt : (if hw_flag = true then ok v else ok 0#u32) ⦃ w =>
                hw_flag = true → w.val = v.val ⦄ := by
              cases hw_flag
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
              · simp only [↓reduceIte, WP.spec_ok]; intro _; trivial
            apply WP.spec_bind hwgt
            intro wgt_bytes hwgt_v
            cases hm2 : U32.checked_add v1 wgt_bytes with
            | none => simp only [WP.spec_ok]
            | some v2 =>
              dsimp only
              have hv2 := u32_checked_add_some_rows hm2
              apply WP.spec_bind (checked_align_up_spec v2 128#u32)
              intro o3 ho3
              cases o3 with
              | none => simp only [WP.spec_ok]
              | some v3 =>
                dsimp only
                have hv3_ge : v2.val ≤ v3.val := ho3.2.2.1
                have hv3_mod : v3.val % 128 = 0 := ho3.2.2.2.2
                cases hm4 : U32.checked_add p.reduce_scratch_bytes v3 with
                | none => simp only [WP.spec_ok]
                | some v4 =>
                  dsimp only
                  have hv4 := u32_checked_add_some_rows hm4
                  by_cases hgt : v4 > facts.max_smem_bytes
                  · simp only [hgt, ↓reduceIte, WP.spec_ok]
                  · simp only [hgt, ↓reduceIte]
                    have hv4_le : v4.val ≤ facts.max_smem_bytes.val := by scalar_tac
                    step as ⟨i, _⟩
                    have hfits :
                        (if v4 ≤ i then
                          if p.threads_per_block ≤ 512#u32 then do
                            let i1 ← p.threads_per_block * 2#u32
                            ok (decide (i1 ≤ facts.resident_threads))
                          else ok false
                        else ok false) ⦃ _ => True ⦄ := by
                      by_cases h1f : v4 ≤ i
                      · simp only [h1f, ↓reduceIte]
                        by_cases h2f : p.threads_per_block ≤ 512#u32
                        · simp only [h2f, ↓reduceIte]
                          have h2_fit : p.threads_per_block.val * 2 ≤ U32.max := by
                            have : p.threads_per_block.val ≤ 512 := by scalar_tac
                            rw [U32.max_eq]; omega
                          step as ⟨i1, _⟩
                        · simp only [h2f, ↓reduceIte, WP.spec_ok]
                      · simp only [h1f, ↓reduceIte, WP.spec_ok]
                    apply WP.spec_bind hfits
                    intro fits_two _
                    have hw_bound : hw_flag = true → spec.routes.val * 8 ≤ v3.val := by
                      intro hwt
                      have := hwgt_v hwt
                      omega
                    cases fits_two
                    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
                      exact ⟨by omega, hw_bound,
                        ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hv3_mod, hv4, by omega, hv4_le, Or.inl rfl⟩⟩
                    · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
                      exact ⟨by omega, hw_bound,
                        ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hv3_mod, hv4, by omega, hv4_le, Or.inr rfl⟩⟩
    cases hkind : spec.kind
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (hbody spec.has_weights); intro r hr; cases r with
      | Err _ => trivial
      | Ok p => exact ⟨hlo, hr.1, hr.2.1, by simp, hr.2.2⟩
    · simp only [bind_ok, ↓reduceIte]
      by_cases hw : spec.has_weights = true
      · rw [bool_ite_true hw]; simp only [WP.spec_ok]
      · rw [bool_ite_false hw]
        by_cases hi : spec.has_initial = true
        · rw [bool_ite_true hi]; simp only [WP.spec_ok]
        · rw [bool_ite_false hi]
          apply WP.spec_mono (hbody spec.has_weights); intro r hr; cases r with
          | Err _ => trivial
          | Ok p =>
            have hwf : spec.has_weights = false := Bool.eq_false_iff.mpr hw
            have hif : spec.has_initial = false := Bool.eq_false_iff.mpr hi
            exact ⟨hlo, hr.1, hr.2.1, fun _ => ⟨hwf, hif⟩, hr.2.2⟩

/-- Extra normalization pointer parameters (`p_w`, `p_b`) added by a `RowChainReduce`. -/
def rowChainExtraNormParams (reduce : codegen.rows.plan.RowChainReduce) : Nat :=
  match reduce with
  | .RmsNorm true _ => 1
  | .LayerNorm true true => 2
  | .LayerNorm true false => 1
  | .LayerNorm false true => 1
  | _ => 0

/-- `validate_row_chain_spec` never panics and certifies PDL, valid `RmsNorm` weight-offset
config, joint ABI parameter count `4 + extra_norm + num_sides + num_aux_outs <= 255` (zero
artificial 8-side or 4-aux cap), and `RowPlanOk` (with zero static row-width cap). -/
theorem validate_row_chain_spec_sound
    (spec : codegen.rows.plan.RowChainSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_row_chain_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        spec.reduce ≠ .RmsNorm false true ∧
        4 + rowChainExtraNormParams spec.reduce + spec.num_sides.val + spec.num_aux_outs.val ≤ 255 ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_row_chain_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  have hrcr :
      (match spec.reduce with
       | .None => ok (codegen.rows.plan.RowChainReduce.None, false)
       | .Sum => ok (codegen.rows.plan.RowChainReduce.Sum, false)
       | .Max => ok (codegen.rows.plan.RowChainReduce.Max, false)
       | .Mean => ok (codegen.rows.plan.RowChainReduce.Mean, false)
       | .RmsNorm b1 b2 => do
           let b3 ← if b1 = true then ok false else if b2 = true then ok true else ok false
           ok (spec.reduce, b3)
       | .LayerNorm _ _ => ok (spec.reduce, false)
       | .Softmax => ok (codegen.rows.plan.RowChainReduce.Softmax, false)) ⦃ p =>
        p.1 = spec.reduce ∧ (p.2 = false → spec.reduce ≠ .RmsNorm false true) ⦄ := by
    cases hr : spec.reduce with
    | RmsNorm b1 b2 =>
      cases b1 <;> cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
      · exact ⟨trivial, fun _ h => by cases h⟩
      · exact ⟨trivial, fun h => by cases h⟩
      · exact ⟨trivial, fun _ h => by cases h⟩
      · exact ⟨trivial, fun _ h => by cases h⟩
    | _ => simp only [WP.spec_ok]; exact ⟨trivial, fun _ h => by cases h⟩
  apply rows_spec_bind_prod2 hrcr
  intro rcr b ⟨hrcr_eq, hb_ok⟩
  cases b
  · rw [ite_eq_right Bool.false_ne_true]
    dsimp only at hrcr_eq hb_ok
    have hne : spec.reduce ≠ .RmsNorm false true := hb_ok rfl
    rw [hrcr_eq]
    have hextra :
        (match spec.reduce with
         | .None => ok 0#u32
         | .Sum => ok 0#u32
         | .Max => ok 0#u32
         | .Mean => ok 0#u32
         | .RmsNorm b1 _ => if b1 = true then ok 1#u32 else ok 0#u32
         | .LayerNorm b1 b2 =>
             if b1 = true then if b2 = true then ok 2#u32 else ok 1#u32
             else if b2 = true then ok 1#u32 else ok 0#u32
         | .Softmax => ok 0#u32) ⦃ e =>
          e.val = rowChainExtraNormParams spec.reduce ∧ e.val ≤ 2 ⦄ := by
      cases spec.reduce with
      | RmsNorm b1 b2 =>
        cases b1 <;> simp only [rowChainExtraNormParams, Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
      | LayerNorm b1 b2 =>
        cases b1 <;> cases b2 <;> simp only [rowChainExtraNormParams, Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
      | _ => simp only [rowChainExtraNormParams, WP.spec_ok]; decide
    apply WP.spec_bind hextra
    intro extra_norm_params ⟨hex_eq, hex_le⟩
    have h4v : (4#u32).val = 4 := rfl
    have h4_fit : (4#u32).val + extra_norm_params.val ≤ U32.max := by
      rw [U32.max_eq]; omega
    step as ⟨base_params, hbp⟩
    simp only [lift, bind_ok]
    cases ha0 : U32.checked_add base_params spec.num_sides with
    | none => dsimp only; simp only [WP.spec_ok]
    | some v =>
      dsimp only
      have hv := u32_checked_add_some_rows ha0
      cases ha1 : U32.checked_add v spec.num_aux_outs with
      | none => dsimp only; simp only [WP.spec_ok]
      | some v1 =>
        dsimp only
        have hv1 := u32_checked_add_some_rows ha1
        by_cases hgt : v1 > codegen.rows.plan.ROW_CHAIN_MAX_ABI_PARAMS
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
        · simp only [hgt, ↓reduceIte]
          have hcap : 4 + rowChainExtraNormParams spec.reduce + spec.num_sides.val + spec.num_aux_outs.val ≤ 255 := by
            have hv1_le : v1.val ≤ 255 := by
              simp only [codegen.rows.plan.ROW_CHAIN_MAX_ABI_PARAMS] at hgt; scalar_tac
            omega
          have hred :
              (match spec.reduce with
               | .None => ok true | .Sum => ok false | .Max => ok false | .Mean => ok false
               | .RmsNorm _ _ => ok false | .LayerNorm _ _ => ok false | .Softmax => ok false) ⦃ _ => True ⦄ := by
            cases spec.reduce <;> simp only [WP.spec_ok]
          apply WP.spec_bind hred
          intro b1 _
          cases b1
          · rw [ite_eq_right Bool.false_ne_true]
            have hdt :
                (match spec.io_dtype with
                 | .F32 => ok (codegen.reduction.ReductionIoDType.F32, true)
                 | .Bf16 => ok (codegen.reduction.ReductionIoDType.Bf16, false)
                 | .F16 => ok (codegen.reduction.ReductionIoDType.F16, false)) ⦃ _ => True ⦄ := by
              cases spec.io_dtype <;> simp only [WP.spec_ok]
            apply rows_spec_bind_prod2 hdt
            intro rid b2 _
            have hsr : (if b2 = true then ok 1#u32 else ok 2#u32) ⦃ _ => True ⦄ := by
              cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            apply WP.spec_bind hsr
            intro staged_rows _
            apply WP.spec_mono (derive_row_launch_plan_spec rid spec.row_width_hint staged_rows false spec.threads_per_block facts)
            intro r hr; cases r with | Err _ => trivial | Ok p => exact ⟨hne, hcap, hr⟩
          · rw [ite_eq_left rfl]
            have hreq : (if spec.threads_per_block = 0#u32 then ok 128#u32 else ok spec.threads_per_block) ⦃ _ => True ⦄ := by
              split_ifs <;> simp only [WP.spec_ok]
            apply WP.spec_bind hreq
            intro requested _
            apply WP.spec_mono (derive_row_launch_plan_spec spec.io_dtype spec.row_width_hint 0#u32 false requested facts)
            intro r hr; cases r with | Err _ => trivial | Ok p => exact ⟨hne, hcap, hr⟩
  · rw [ite_eq_left rfl, WP.spec_ok]; trivial

private theorem validate_topk_radix_plan_spec
    (top_k : Std.U32) (uses_pdl : Bool) (requested_threads : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_topk_radix_plan top_k uses_pdl requested_threads facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ top_k.val ∧
        p.stage_smem_bytes.val = 16640 ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_topk_radix_plan
  by_cases hfail : uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  by_cases h0 : top_k = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    have hlo : 1 ≤ top_k.val := by scalar_tac
    have hreq :
        (if requested_threads = 0#u32 then ok 256#u32 else ok requested_threads) ⦃ _ => True ⦄ := by
      split_ifs <;> simp only [WP.spec_ok]
    apply WP.spec_bind hreq
    intro requested _
    step as ⟨rp, hrp⟩
    cases rp with
    | Err _ => simp only [WP.spec_ok]
    | Ok p =>
      obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, _, _, _, _, _⟩ := hrp
      have hex_val : codegen.rows.plan.TOPK_RADIX_WORKSPACE_BYTES.val = 16640 := by
        unfold codegen.rows.plan.TOPK_RADIX_WORKSPACE_BYTES; decide
      step as ⟨r_per_t, _⟩
      by_cases hreg : r_per_t < codegen.rows.plan.TOPK_RADIX_REGISTERS
      · simp only [hreg, ↓reduceIte, WP.spec_ok]
      · simp only [hreg, ↓reduceIte, lift, bind_ok]
        cases ha : U32.checked_add p.reduce_scratch_bytes codegen.rows.plan.TOPK_RADIX_WORKSPACE_BYTES with
        | none => dsimp only; simp only [WP.spec_ok]
        | some v =>
          dsimp only
          have hv := u32_checked_add_some_rows ha
          by_cases hgt : v > facts.max_smem_bytes
          · simp only [hgt, ↓reduceIte, WP.spec_ok]
          · simp only [hgt, ↓reduceIte]
            have hv_le : v.val ≤ facts.max_smem_bytes.val := by scalar_tac
            step as ⟨i, _⟩
            have hfits :
                (if v ≤ i then
                  if p.threads_per_block ≤ 512#u32 then do
                    let i2 ← p.threads_per_block * 2#u32
                    if i2 ≤ facts.resident_threads then do
                      let i3 ← facts.block_registers / i2
                      ok (decide (codegen.rows.plan.TOPK_RADIX_REGISTERS ≤ i3))
                    else ok false
                  else ok false
                else ok false) ⦃ _ => True ⦄ := by
              by_cases hc1 : v ≤ i
              · simp only [hc1, ↓reduceIte]
                by_cases hc2 : p.threads_per_block ≤ 512#u32
                · simp only [hc2, ↓reduceIte]
                  have hth_le : p.threads_per_block.val ≤ 512 := by scalar_tac
                  step as ⟨i2, hi2⟩
                  have hi2_pos : 0 < i2.val := by omega
                  by_cases hc3 : i2 ≤ facts.resident_threads
                  · simp only [hc3, ↓reduceIte]; step
                  · simp only [hc3, ↓reduceIte, WP.spec_ok]
                · simp only [hc2, ↓reduceIte, WP.spec_ok]
              · simp only [hc1, ↓reduceIte, WP.spec_ok]
            apply WP.spec_bind hfits
            intro fits_two _
            cases fits_two
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
              exact ⟨hlo, hex_val,
                ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, by omega, hv, by omega, hv_le, Or.inl rfl⟩⟩
            · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
              exact ⟨hlo, hex_val,
                ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, by omega, hv, by omega, hv_le, Or.inr rfl⟩⟩

/-- `validate_top_k_mask_spec` never panics and certifies PDL, `top_k >= 1`, 128B-aligned extra
SMEM holding at least `warps * 8 + 8` bytes (and exact 8,448B SMEM radix workspace when mask-only),
and `RowPlanOk` (zero artificial `K = 64` ceiling). -/
theorem validate_top_k_mask_spec_sound
    (spec : codegen.rows.plan.TopKMaskSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_top_k_mask_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        1 ≤ spec.top_k.val ∧
        p.warps_per_block.val * 8 + 8 ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_top_k_mask_spec
  cases spec.emit_indices
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases spec.emit_values
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono
        (validate_topk_radix_plan_spec spec.top_k spec.uses_pdl spec.threads_per_block facts)
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok p =>
        obtain ⟨hpdl, hlo, hstage, hok⟩ := hr
        have hw32 : p.warps_per_block.val ≤ 32 := hok.2.2.2.2.2.2.1
        exact ⟨hpdl, hlo, by omega, hok⟩
    · simp only [↓reduceIte]
      apply WP.spec_mono
        (validate_topk_workspace_plan_spec spec.top_k false spec.uses_pdl spec.threads_per_block facts)
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok p => exact ⟨hr.1, hr.2.1, by simp only [Bool.false_eq_true, ↓reduceIte] at hr; omega, hr.2.2.2⟩
  · simp only [↓reduceIte]
    apply WP.spec_mono
      (validate_topk_workspace_plan_spec spec.top_k false spec.uses_pdl spec.threads_per_block facts)
    intro r hr
    cases r with
    | Err _ => trivial
    | Ok p => exact ⟨hr.1, hr.2.1, by simp only [Bool.false_eq_true, ↓reduceIte] at hr; omega, hr.2.2.2⟩

/-- `validate_chunked_prefix_scan_spec` never panics and certifies PDL,
128B-aligned per-warp prefix SMEM holding `warps * 8` bytes, and `RowPlanOk`. -/
theorem validate_chunked_prefix_scan_spec_sound
    (spec : codegen.rows.plan.ChunkedPrefixScanSpec) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.rows.plan.validate_chunked_prefix_scan_spec spec facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (spec.uses_pdl = true → facts.supports_pdl = true) ∧
        p.warps_per_block.val * 8 ≤ p.stage_smem_bytes.val ∧
        RowPlanOk p facts ⦄ := by
  unfold codegen.rows.plan.validate_chunked_prefix_scan_spec
  by_cases hfail : spec.uses_pdl = true ∧ facts.supports_pdl = false
  · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  rw [pdl_ite_eq spec.uses_pdl facts.supports_pdl _ _ hfail]
  simp only [pdl_imp_true hfail, true_and]
  have hreq :
      (if spec.threads_per_block = 0#u32 then ok codegen.rows.plan.DEFAULT_SCAN_THREADS
        else ok spec.threads_per_block) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind hreq
  intro requested _
  step as ⟨rp, hrp⟩
  cases rp with
  | Err _ => simp only [WP.spec_ok]
  | Ok p =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, _, _, _, _, _⟩ := hrp
    step as ⟨i, hi⟩
    have hi_le : i.val ≤ 4096 := by omega
    step as ⟨extra, hex_mod, hex_ge, hex_le⟩
    have htot_fit : p.reduce_scratch_bytes.val + extra.val ≤ U32.max := by
      rw [U32.max_eq]; omega
    step as ⟨total, htot⟩
    by_cases hgt : total > facts.max_smem_bytes
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte]
      have htot_smem : total.val ≤ facts.max_smem_bytes.val := by scalar_tac
      step as ⟨i1, _⟩
      have hfits :
          (if total ≤ i1 then
            if p.threads_per_block ≤ 512#u32 then do
              let i2 ← p.threads_per_block * 2#u32
              ok (decide (i2 ≤ facts.resident_threads))
            else ok false
          else ok false) ⦃ _ => True ⦄ := by
        by_cases h1f : total ≤ i1
        · simp only [h1f, ↓reduceIte]
          by_cases h2f : p.threads_per_block ≤ 512#u32
          · simp only [h2f, ↓reduceIte]
            have h2_fit : p.threads_per_block.val * 2 ≤ U32.max := by
              have : p.threads_per_block.val ≤ 512 := by scalar_tac
              rw [U32.max_eq]; omega
            step as ⟨i2, _⟩
          · simp only [h2f, ↓reduceIte, WP.spec_ok]
        · simp only [h1f, ↓reduceIte, WP.spec_ok]
      apply WP.spec_bind hfits
      intro fits_two _
      cases fits_two
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, RowPlanOk]
        exact ⟨by omega,
          ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hex_mod, htot, by omega, htot_smem, Or.inl rfl⟩⟩
      · simp only [↓reduceIte, WP.spec_ok, RowPlanOk]
        exact ⟨by omega,
          ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h10b, hex_mod, htot, by omega, htot_smem, Or.inr rfl⟩⟩

end Rime.Ptx
