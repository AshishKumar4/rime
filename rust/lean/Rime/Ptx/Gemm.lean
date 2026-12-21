import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize

/-!
# Stage 4 `gemm` & MoE grouped-GEMM hardware planners (`rime_ptx::codegen::gemm::plan`)

Unbounded Lean 4 proofs over all 8 Aeneas-extracted certifying planners and validators in
`rime_ptx::codegen::gemm::plan` (zero `sorry`, zero extra axioms):
- `next_tmem_pow2_spec`: exact Blackwell TMEM allocation column rounding in `{32, 64, 128, 256, 512}`.
- `derive_blackwell_tmem_turns_spec`: double-buffered TMEM (`turns ∈ {1, 2}`) fitting `max_tmem_cols ≤ 512`.
- `derive_planar_snake_band_spec`: L2 swizzle band in `[1, 16]` (`1` on `GatheredSteps`, bounded by `tiles_n`).
- `derive_tgmm_splits_spec`: split-K factor in `{1, 2, 4, 8}` (`1` when `k_tiles < 4`).
- `derive_gemm_stage_budget_spec`: 1024-byte-aligned stage stride and SMEM total `stride * stages + 1024 ≤ max_smem_bytes`.
- `validate_gemm_epilogue_and_scales_sound`: complete dimension, group, PDL, CLC, FP8/FP4, SwiGLU, accumulate, and scale alignment soundness.
- `derive_gemm_swizzle_spec`: hardware-legal TMA swizzle (`None` on Ampere/Ada and SM120 FP4).
- `derive_gemm_plan_sound`: end-to-end certified `GemmLaunchPlan` invariants across all four NVIDIA ISA families.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

private theorem try_branch_ok {T E : Type} (v : T) :
    core.result.Result.Insts.CoreOpsTry.branch (E := E) (.Ok v) = ok (.Continue v) := rfl

private theorem try_branch_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry.branch (T := T) (.Err e) = ok (.Break (.Err e)) := rfl

private theorem try_from_residual_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual T
      (core.convert.FromSame E) (.Err e) = ok (.Err e) := by
  simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    core.convert.FromSame.from]

private theorem u32_checked_mul_some_gemm {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u32_checked_add_some_gemm {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
private theorem mma_dtype_is_fp4_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.is_block_scaled_fp4 dt ⦃ b =>
      b = true ↔ (dt = .NvFp4 ∨ dt = .MxFp4) ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.is_block_scaled_fp4]

@[step]
private theorem gemm_output_is_bq_spec (out : codegen.gemm.plan.GemmOutputDType) :
    codegen.gemm.plan.GemmOutputDType.is_block_quant out ⦃ b =>
      b = true ↔ (out = .MxFp8 ∨ out = .NvFp4) ⦄ := by
  cases out <;> simp [codegen.gemm.plan.GemmOutputDType.is_block_quant]

@[step]
private theorem checked_tile_bytes_gemm_spec (dt : codegen.ir.MmaDType) (elems : U32) :
    codegen.ir.MmaDType.checked_tile_bytes dt elems ⦃ _ => True ⦄ := by
  unfold codegen.ir.MmaDType.checked_tile_bytes
  have hbits : codegen.ir.MmaDType.element_bits dt ⦃ _ => True ⦄ := by
    cases dt <;> simp [codegen.ir.MmaDType.element_bits]
  simp only [lift, bind_ok]
  apply WP.spec_bind hbits
  intro i1 _
  cases hm : U64.checked_mul (UScalar.cast .U64 elems) (UScalar.cast .U64 i1) with
  | none => simp only [WP.spec_ok]
  | some bits =>
    step as ⟨bytes, _⟩
    by_cases hle : bytes ≤ UScalar.cast .U64 core.num.U32.MAX
    · simp only [hle, ↓reduceIte, WP.spec_ok]
    · simp only [hle, ↓reduceIte, WP.spec_ok]

/-- Valid Blackwell TMEM column counts (`{32, 64, 128, 256, 512}`). -/
def ValidTmemCols (c : ℕ) : Prop :=
  c = 32 ∨ c = 64 ∨ c = 128 ∨ c = 256 ∨ c = 512

/-- `next_tmem_pow2` never panics and returns the least power of two in `{32, 64, 128, 256, 512}`
at or above `cols` (rejecting `0` and `> 512`). -/
@[step]
theorem next_tmem_pow2_spec (cols : Std.U32) :
    codegen.gemm.plan.next_tmem_pow2 cols ⦃ r =>
      match r with
      | .Err _ => cols.val = 0 ∨ cols.val > 512
      | .Ok p =>
        1 ≤ cols.val ∧ cols.val ≤ p.val ∧ p.val ≤ 512 ∧ ValidTmemCols p.val ⦄ := by
  unfold codegen.gemm.plan.next_tmem_pow2
  by_cases h0 : cols = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; left; scalar_tac
  · simp only [h0, ↓reduceIte]
    by_cases h512 : cols > 512#u32
    · simp only [h512, ↓reduceIte, WP.spec_ok]; right; scalar_tac
    · simp only [h512, ↓reduceIte]
      by_cases h32 : cols ≤ 32#u32
      · simp only [h32, ↓reduceIte, WP.spec_ok]; refine ⟨by scalar_tac, by scalar_tac, by decide, Or.inl rfl⟩
      · simp only [h32, ↓reduceIte]
        by_cases h64 : cols ≤ 64#u32
        · simp only [h64, ↓reduceIte, WP.spec_ok]; refine ⟨by scalar_tac, by scalar_tac, by decide, Or.inr (Or.inl rfl)⟩
        · simp only [h64, ↓reduceIte]
          by_cases h128 : cols ≤ 128#u32
          · simp only [h128, ↓reduceIte, WP.spec_ok]; refine ⟨by scalar_tac, by scalar_tac, by decide, Or.inr (Or.inr (Or.inl rfl))⟩
          · simp only [h128, ↓reduceIte]
            by_cases h256 : cols ≤ 256#u32
            · simp only [h256, ↓reduceIte, WP.spec_ok]; refine ⟨by scalar_tac, by scalar_tac, by decide, Or.inr (Or.inr (Or.inr (Or.inl rfl)))⟩
            · simp only [h256, ↓reduceIte, WP.spec_ok]; refine ⟨by scalar_tac, by scalar_tac, by decide, Or.inr (Or.inr (Or.inr (Or.inr rfl)))⟩

/-- `derive_blackwell_tmem_turns` never panics and certifies `turns ∈ {1, 2}`, valid power-of-two
TMEM allocation `cols ∈ {32, 64, 128, 256, 512}` fitting both `max_tmem_cols` and `512`. -/
@[step]
theorem derive_blackwell_tmem_turns_spec
    (tile_n : Std.U32) (needs_tmem_scales : Bool) (max_tmem_cols : Std.U32) :
    codegen.gemm.plan.derive_blackwell_tmem_turns tile_n needs_tmem_scales max_tmem_cols ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        (res.1.val = 1 ∨ res.1.val = 2) ∧
        res.2.val ≤ max_tmem_cols.val ∧
        res.2.val ≤ 512 ∧
        ValidTmemCols res.2.val ∧
        (res.1.val = 2 → 64 ≤ res.2.val) ∧
        (needs_tmem_scales = true →
          tile_n.val + (if tile_n.val > 128 then 12 else 8) ≤ res.2.val / res.1.val) ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_tmem_turns
  by_cases h0 : tile_n = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    by_cases h256 : tile_n > 256#u32
    · simp only [h256, ↓reduceIte, WP.spec_ok]
    · simp only [h256, ↓reduceIte]
      have htn_le : tile_n.val ≤ 256 := by scalar_tac
      step as ⟨bm, _⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hraw_spec :
            (if needs_tmem_scales = true then do
              let i ← if tile_n > 128#u32 then ok 12#u32 else ok 8#u32
              tile_n + i
             else ok tile_n) ⦃ raw =>
              raw.val ≤ 268 ∧
              (if needs_tmem_scales = true then
                tile_n.val + (if tile_n.val > 128 then 12 else 8)
               else tile_n.val) ≤ raw.val ⦄ := by
          cases needs_tmem_scales
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; omega
          · simp only [↓reduceIte]
            by_cases h128 : tile_n > 128#u32
            · simp only [h128, ↓reduceIte, bind_ok]
              have h128v : tile_n.val > 128 := by scalar_tac
              have hfit : tile_n.val + 12 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨raw, hraw⟩
              exact ⟨by omega, by simp only [h128v, ↓reduceIte]; omega⟩
            · simp only [h128, ↓reduceIte, bind_ok]
              have h128v : ¬ (tile_n.val > 128) := by scalar_tac
              have hfit : tile_n.val + 8 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨raw, hraw⟩
              exact ⟨by omega, by simp only [h128v, ↓reduceIte]; omega⟩
        apply WP.spec_bind hraw_spec
        intro raw ⟨_, hraw_sc⟩
        step as ⟨rn, hrn⟩
        cases rn with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok val =>
          simp only [try_branch_ok, bind_ok]
          obtain ⟨_, hraw_le_val, hval512, hvalid⟩ := hrn
          have hsc1 : needs_tmem_scales = true →
              tile_n.val + (if tile_n.val > 128 then 12 else 8) ≤ val.val / (1#u32).val := by
            intro hs; simp only [hs, ↓reduceIte] at hraw_sc; have h1 : (1#u32).val = 1 := rfl; rw [h1, Nat.div_one]; omega
          by_cases hgt : val > max_tmem_cols
          · simp only [hgt, ↓reduceIte, WP.spec_ok]
          · simp only [hgt, ↓reduceIte]
            have hval_le : val.val ≤ max_tmem_cols.val := by scalar_tac
            by_cases hle256 : val ≤ 256#u32
            · simp only [hle256, ↓reduceIte]
              have hval256 : val.val ≤ 256 := by scalar_tac
              have hmul_fit : val.val * 2 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨doubled, hd⟩
              by_cases hd_max : doubled ≤ max_tmem_cols
              · simp only [hd_max, ↓reduceIte]
                by_cases hd_512 : doubled ≤ 512#u32
                · simp only [hd_512, ↓reduceIte, WP.spec_ok]
                  have hd_valid : ValidTmemCols doubled.val := by
                    rcases hvalid with h | h | h | h | h <;> simp [ValidTmemCols] <;> omega
                  have hd_ge64 : 64 ≤ doubled.val := by
                    rcases hvalid with h | h | h | h | h <;> omega
                  have hsc2 : needs_tmem_scales = true →
                      tile_n.val + (if tile_n.val > 128 then 12 else 8) ≤ doubled.val / (2#u32).val := by
                    intro hs; simp only [hs, ↓reduceIte] at hraw_sc; have h2 : (2#u32).val = 2 := rfl; rw [h2]; omega
                  exact ⟨Or.inr rfl, by scalar_tac, by scalar_tac, hd_valid, fun _ => hd_ge64, hsc2⟩
                · simp only [hd_512, ↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inl rfl, hval_le, hval512, hvalid, fun h => by scalar_tac, hsc1⟩
              · simp only [hd_max, ↓reduceIte, WP.spec_ok]
                exact ⟨Or.inl rfl, hval_le, hval512, hvalid, fun h => by scalar_tac, hsc1⟩
            · simp only [hle256, ↓reduceIte, WP.spec_ok]
              exact ⟨Or.inl rfl, hval_le, hval512, hvalid, fun h => by scalar_tac, hsc1⟩

/-- `derive_planar_snake_band` never panics, always returns a power of two in `[1, 16]` bounded
by `tiles_n` (when `tiles_n ≥ 1`), and forces `band = 1` on `GatheredSteps`. -/
@[step]
theorem derive_planar_snake_band_spec
    (tiles_m tiles_n active_ctas : Std.U32) (gather_mode : codegen.gemm.plan.GemmGatherMode) :
    codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas gather_mode ⦃ b =>
      1 ≤ b.val ∧ b.val ≤ 16 ∧
      (b.val = 1 ∨ b.val = 2 ∨ b.val = 4 ∨ b.val = 8 ∨ b.val = 16) ∧
      (gather_mode = .GatheredSteps → b.val = 1) ∧
      (1 ≤ tiles_n.val → b.val ≤ tiles_n.val) ⦄ := by
  unfold codegen.gemm.plan.derive_planar_snake_band
  by_cases htn : tiles_n ≤ 1#u32
  · simp only [htn, ↓reduceIte, WP.spec_ok]
    exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl, fun h => by scalar_tac⟩
  · simp only [htn, ↓reduceIte]
    have htn_gt1 : tiles_n.val > 1 := by scalar_tac
    by_cases htm : tiles_m ≤ 1#u32
    · simp only [htm, ↓reduceIte, WP.spec_ok]
      exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl, fun _ => by scalar_tac⟩
    · simp only [htm, ↓reduceIte]
      cases gather_mode with
      | GatheredSteps =>
        simp only [bind_ok, ↓reduceIte, WP.spec_ok]
        exact ⟨by decide, by decide, Or.inl rfl, by simp, fun _ => by scalar_tac⟩
      | None | GatheredRows =>
        simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
        have hdes :
            (if active_ctas ≥ 256#u32 then ok 16#u32
             else if active_ctas ≥ 64#u32 then ok 8#u32
             else if active_ctas ≥ 16#u32 then ok 4#u32
             else if active_ctas ≥ 4#u32 then ok 2#u32
             else ok 1#u32) ⦃ d =>
              1 ≤ d.val ∧ d.val ≤ 16 ∧
              (d.val = 1 ∨ d.val = 2 ∨ d.val = 4 ∨ d.val = 8 ∨ d.val = 16) ⦄ := by
          split_ifs <;> simp only [WP.spec_ok] <;> decide
        apply WP.spec_bind hdes
        intro d ⟨hd1, hd16, hdpow⟩
        by_cases hgt : d > tiles_n
        · simp only [hgt, ↓reduceIte]
          by_cases h8 : tiles_n ≥ 8#u32
          · simp only [h8, ↓reduceIte, WP.spec_ok]
            exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inr (Or.inl rfl))), by simp, fun _ => by scalar_tac⟩
          · simp only [h8, ↓reduceIte]
            by_cases h4 : tiles_n ≥ 4#u32
            · simp only [h4, ↓reduceIte, WP.spec_ok]
              exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inl rfl)), by simp, fun _ => by scalar_tac⟩
            · simp only [h4, ↓reduceIte]
              by_cases h2 : tiles_n ≥ 2#u32
              · simp only [h2, ↓reduceIte, WP.spec_ok]
                exact ⟨by decide, by decide, Or.inr (Or.inl rfl), by simp, fun _ => by scalar_tac⟩
              · simp only [h2, ↓reduceIte, WP.spec_ok]
                exact ⟨by decide, by decide, Or.inl rfl, by simp, fun _ => by scalar_tac⟩
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
          have hd_le : d.val ≤ tiles_n.val := by scalar_tac
          exact ⟨hd1, hd16, hdpow, by simp, fun _ => hd_le⟩

/-- `derive_tgmm_splits` never panics, always returns a split-K count in `{1, 2, 4, 8}`,
and forces `splits = 1` whenever `k_tiles < 4`. -/
@[step]
theorem derive_tgmm_splits_spec
    (groups tiles_m tiles_n k_tiles active_ctas : Std.U32) :
    codegen.gemm.plan.derive_tgmm_splits groups tiles_m tiles_n k_tiles active_ctas ⦃ s =>
      1 ≤ s.val ∧ s.val ≤ 8 ∧
      (s.val = 1 ∨ s.val = 2 ∨ s.val = 4 ∨ s.val = 8) ∧
      (k_tiles.val < 4 → s.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_tgmm_splits
  by_cases hg : groups = 0#u32
  · simp only [hg, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
  · simp only [hg, ↓reduceIte]
    by_cases htm : tiles_m = 0#u32
    · simp only [htm, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
    · simp only [htm, ↓reduceIte]
      by_cases htn : tiles_n = 0#u32
      · simp only [htn, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
      · simp only [htn, ↓reduceIte]
        by_cases hk : k_tiles < 4#u32
        · simp only [hk, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
        · simp only [hk, ↓reduceIte]
          have hk4 : ¬ (k_tiles.val < 4) := by scalar_tac
          by_cases ha : active_ctas = 0#u32
          · simp only [ha, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
          · simp only [ha, ↓reduceIte, lift, bind_ok]
            have hgm_fit : (UScalar.cast .U64 groups).val * (UScalar.cast .U64 tiles_m).val ≤ U64.max := by
              have h1 : (UScalar.cast .U64 groups).val ≤ U32.max := by scalar_tac
              have h2 : (UScalar.cast .U64 tiles_m).val ≤ U32.max := by scalar_tac
              rw [U32.max_eq, U64.max_eq] at *
              have := Nat.mul_le_mul h1 h2; omega
            step as ⟨gm, _⟩
            cases ho : U64.checked_mul gm (UScalar.cast .U64 tiles_n) with
            | none => simp only [WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
            | some v =>
              by_cases hge : v ≥ UScalar.cast .U64 active_ctas
              · simp only [hge, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
              · simp only [hge, ↓reduceIte]
                step as ⟨max_by_k, _⟩
                have hw2_fit : (UScalar.cast .U64 active_ctas).val * 2 ≤ U64.max := by
                  have h1 : (UScalar.cast .U64 active_ctas).val ≤ U32.max := by scalar_tac
                  rw [U32.max_eq, U64.max_eq] at *; omega
                have hcheck : ∀ (cand : Option U64),
                    (match cand with
                     | none => ok false
                     | some v1 => do
                       let i3 ← (UScalar.cast .U64 active_ctas) * 2#u64
                       if v1 ≤ i3 then ok true else ok false) ⦃ _ => True ⦄ := by
                  intro cand
                  cases cand with
                  | none => simp only [WP.spec_ok]
                  | some v1 =>
                    step as ⟨i3, _⟩
                    by_cases hle : v1 ≤ i3 <;> simp only [hle, ↓reduceIte, WP.spec_ok]
                have htail4 :
                    (if max_by_k ≥ 4#u32 then
                      do
                      let b1 ← match U64.checked_mul v 4#u64 with
                        | none => ok false
                        | some v1 => do
                          let i3 ← (UScalar.cast .U64 active_ctas) * 2#u64
                          if v1 ≤ i3 then ok true else ok false
                      if b1 = true then ok 4#u32
                      else if max_by_k ≥ 2#u32 then ok 2#u32 else ok 1#u32
                    else if max_by_k ≥ 2#u32 then ok 2#u32 else ok 1#u32) ⦃ s =>
                      1 ≤ s.val ∧ s.val ≤ 8 ∧
                      (s.val = 1 ∨ s.val = 2 ∨ s.val = 4 ∨ s.val = 8) ∧
                      (k_tiles.val < 4 → s.val = 1) ⦄ := by
                  by_cases hm4 : max_by_k ≥ 4#u32
                  · simp only [hm4, ↓reduceIte]
                    apply WP.spec_bind (hcheck (U64.checked_mul v 4#u64))
                    intro b1 _
                    cases b1
                    · simp only [Bool.false_eq_true, ↓reduceIte]
                      by_cases hm2 : max_by_k ≥ 2#u32
                      · simp only [hm2, ↓reduceIte, WP.spec_ok]
                        exact ⟨by decide, by decide, Or.inr (Or.inl rfl), fun h => absurd h hk4⟩
                      · simp only [hm2, ↓reduceIte, WP.spec_ok]
                        exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
                    · simp only [↓reduceIte, WP.spec_ok]
                      exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inl rfl)), fun h => absurd h hk4⟩
                  · simp only [hm4, ↓reduceIte]
                    by_cases hm2 : max_by_k ≥ 2#u32
                    · simp only [hm2, ↓reduceIte, WP.spec_ok]
                      exact ⟨by decide, by decide, Or.inr (Or.inl rfl), fun h => absurd h hk4⟩
                    · simp only [hm2, ↓reduceIte, WP.spec_ok]
                      exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
                by_cases hm8 : max_by_k ≥ 8#u32
                · simp only [hm8, ↓reduceIte]
                  apply WP.spec_bind (hcheck (U64.checked_mul v 8#u64))
                  intro b _
                  cases b
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    exact htail4
                  · simp only [↓reduceIte, WP.spec_ok]
                    exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inr rfl)), fun h => absurd h hk4⟩
                · simp only [hm8, ↓reduceIte]
                  exact htail4

/-- `derive_gemm_stage_budget` never panics and certifies `stages ∈ [1, 6]` (`≥ 2` when
auto-derived), 1024-byte-aligned positive `stage_stride`, and exact `total = stride * stages + 1024 ≤ max_smem_bytes`. -/
@[step]
theorem derive_gemm_stage_budget_spec
    (dtype : codegen.ir.MmaDType) (tile_m tile_n tile_k cta_group : Std.U32)
    (has_step_scales : Bool) (max_smem_bytes requested_stages : Std.U32) :
    codegen.gemm.plan.derive_gemm_stage_budget dtype tile_m tile_n tile_k cta_group
      has_step_scales max_smem_bytes requested_stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        1 ≤ res.1.val ∧ res.1.val ≤ 6 ∧
        1 ≤ cta_group.val ∧ cta_group.val ≤ 2 ∧
        res.2.1.val > 0 ∧ res.2.1.val % 1024 = 0 ∧
        res.2.2.val = res.2.1.val * res.1.val + 1024 ∧
        res.2.2.val ≤ max_smem_bytes.val ∧
        (requested_stages.val = 0 → 2 ≤ res.1.val) ∧
        (requested_stages.val > 0 → res.1 = requested_stages) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_stage_budget
  by_cases hcg0 : cta_group = 0#u32
  · simp only [hcg0, ↓reduceIte, WP.spec_ok]
  · simp only [hcg0, ↓reduceIte]
    by_cases hcg2 : cta_group > 2#u32
    · simp only [hcg2, ↓reduceIte, WP.spec_ok]
    · simp only [hcg2, ↓reduceIte]
      have hcg_lo : 1 ≤ cta_group.val := by scalar_tac
      have hcg_hi : cta_group.val ≤ 2 := by scalar_tac
      have htail : ∀ (o : Option U32),
          (match o with
           | none => True
           | some v => v.val % 1024 = 0) →
          (match o with
            | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
            | some v =>
              if v = 0#u32 then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              else if requested_stages > 0#u32 then
                if requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let o9 ← lift (U32.checked_mul v requested_stages)
                  match o9 with
                  | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  | some v9 => do
                    let o10 ← lift (U32.checked_add v9 1024#u32)
                    match o10 with
                    | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                    | some v10 =>
                      if v10 > max_smem_bytes then
                        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                      else ok (core.result.Result.Ok (requested_stages, v, v10))
              else if max_smem_bytes ≤ 1024#u32 then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              else do
                let avail ← max_smem_bytes - 1024#u32
                let max_fit ← avail / v
                if max_fit < 2#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let stages ← if max_fit > codegen.gemm.plan.GEMM_MAX_STAGES
                               then ok codegen.gemm.plan.GEMM_MAX_STAGES else ok max_fit
                  let i ← v * stages
                  let total ← i + 1024#u32
                  ok (core.result.Result.Ok (stages, v, total))) ⦃ r =>
            match r with
            | .Err _ => True
            | .Ok res =>
              1 ≤ res.1.val ∧ res.1.val ≤ 6 ∧
              1 ≤ cta_group.val ∧ cta_group.val ≤ 2 ∧
              res.2.1.val > 0 ∧ res.2.1.val % 1024 = 0 ∧
              res.2.2.val = res.2.1.val * res.1.val + 1024 ∧
              res.2.2.val ≤ max_smem_bytes.val ∧
              (requested_stages.val = 0 → 2 ≤ res.1.val) ∧
              (requested_stages.val > 0 → res.1 = requested_stages) ⦄ := by
        intro o ho
        cases o with
        | none => simp only [WP.spec_ok]
        | some v =>
          have hv_mod : v.val % 1024 = 0 := ho
          by_cases hv0 : v = 0#u32
          · simp only [hv0, ↓reduceIte, WP.spec_ok]
          · simp only [hv0, ↓reduceIte]
            have hv_pos : v.val > 0 := by scalar_tac
            by_cases hrp : requested_stages > 0#u32
            · simp only [hrp, ↓reduceIte]
              by_cases hrmax : requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES
              · simp only [hrmax, ↓reduceIte, WP.spec_ok]
              · simp only [hrmax, ↓reduceIte]
                have hr_lo : 1 ≤ requested_stages.val := by scalar_tac
                have hr_hi : requested_stages.val ≤ 6 := by
                  have hle : requested_stages.val ≤ codegen.gemm.plan.GEMM_MAX_STAGES.val := by scalar_tac
                  have h6 : codegen.gemm.plan.GEMM_MAX_STAGES.val = 6 := by simp [codegen.gemm.plan.GEMM_MAX_STAGES]
                  omega
                simp only [lift, bind_ok]
                cases hm9 : U32.checked_mul v requested_stages with
                | none => simp only [WP.spec_ok]
                | some v9 =>
                  dsimp only
                  have hv9 := u32_checked_mul_some_gemm hm9
                  cases hm10 : U32.checked_add v9 1024#u32 with
                  | none => simp only [WP.spec_ok]
                  | some v10 =>
                    dsimp only
                    have hv10 := u32_checked_add_some_gemm hm10
                    have hv10_eq : v10.val = v.val * requested_stages.val + 1024 := by
                      have h1024 : (1024#u32).val = 1024 := rfl
                      rw [hv10, hv9, h1024]
                    by_cases hgt : v10 > max_smem_bytes
                    · simp only [hgt, ↓reduceIte, WP.spec_ok]
                    · simp only [hgt, ↓reduceIte, WP.spec_ok]
                      have hv10_le : v10.val ≤ max_smem_bytes.val := by scalar_tac
                      exact ⟨hr_lo, hr_hi, hcg_lo, hcg_hi, hv_pos, hv_mod, hv10_eq, hv10_le,
                        fun hz => by omega, fun _ => trivial⟩
            · simp only [hrp, ↓reduceIte]
              have hr0 : requested_stages.val = 0 := by scalar_tac
              by_cases hsm : max_smem_bytes ≤ 1024#u32
              · simp only [hsm, ↓reduceIte, WP.spec_ok]
              · simp only [hsm, ↓reduceIte]
                step as ⟨avail, hav⟩
                step as ⟨max_fit, hmf⟩
                by_cases hmf2 : max_fit < 2#u32
                · simp only [hmf2, ↓reduceIte, WP.spec_ok]
                · simp only [hmf2, ↓reduceIte]
                  have hmf_ge2 : 2 ≤ max_fit.val := by scalar_tac
                  have h6 : codegen.gemm.plan.GEMM_MAX_STAGES.val = 6 := by simp [codegen.gemm.plan.GEMM_MAX_STAGES]
                  have hst_spec :
                      (if max_fit > codegen.gemm.plan.GEMM_MAX_STAGES
                       then ok codegen.gemm.plan.GEMM_MAX_STAGES else ok max_fit) ⦃ st =>
                        2 ≤ st.val ∧ st.val ≤ 6 ∧ st.val ≤ max_fit.val ⦄ := by
                    by_cases hgt6 : max_fit > codegen.gemm.plan.GEMM_MAX_STAGES
                    · simp only [hgt6, ↓reduceIte, WP.spec_ok]
                      have : max_fit.val > codegen.gemm.plan.GEMM_MAX_STAGES.val := by scalar_tac
                      omega
                    · simp only [hgt6, ↓reduceIte, WP.spec_ok]
                      have : max_fit.val ≤ codegen.gemm.plan.GEMM_MAX_STAGES.val := by scalar_tac
                      omega
                  apply WP.spec_bind hst_spec
                  intro st ⟨hst_lo, hst_hi, hst_le⟩
                  have hprod_le : v.val * st.val ≤ avail.val := by
                    have h1 : v.val * st.val ≤ v.val * max_fit.val := Nat.mul_le_mul_left v.val hst_le
                    have h2 : v.val * (avail.val / v.val) ≤ avail.val := Nat.mul_div_le avail.val v.val
                    rw [hmf] at h1
                    exact le_trans h1 h2
                  have hmax_u32 : max_smem_bytes.val ≤ U32.max := by scalar_tac
                  have hmul_fit : v.val * st.val ≤ U32.max := by omega
                  step as ⟨i, hi⟩
                  have htot_fit : i.val + 1024 ≤ U32.max := by omega
                  step as ⟨total, htot⟩
                  exact ⟨by omega, hst_hi, hcg_lo, hcg_hi, hv_pos, hv_mod, by omega, by omega,
                    fun _ => hst_lo, fun hpos => by omega⟩
      by_cases htm : tile_m = 0#u32
      · simp only [htm, ↓reduceIte, WP.spec_ok]
      · simp only [htm, ↓reduceIte]
        by_cases htn : tile_n = 0#u32
        · simp only [htn, ↓reduceIte, WP.spec_ok]
        · simp only [htn, ↓reduceIte]
          by_cases htk : tile_k = 0#u32
          · simp only [htk, ↓reduceIte, WP.spec_ok]
          · simp only [htk, ↓reduceIte]
            step as ⟨bm, _⟩
            cases bm
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              step as ⟨bn, _⟩
              cases bn
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]
                step as ⟨local_m, _⟩
                step as ⟨local_n, _⟩
                rw [show lift (U32.checked_mul local_m tile_k) = ok (U32.checked_mul local_m tile_k) from rfl, bind_ok]
                cases hm1 : U32.checked_mul local_m tile_k with
                | none => simp only [WP.spec_ok]
                | some v =>
                  dsimp only
                  rw [show lift (U32.checked_mul local_n tile_k) = ok (U32.checked_mul local_n tile_k) from rfl, bind_ok]
                  cases hm2 : U32.checked_mul local_n tile_k with
                  | none => simp only [WP.spec_ok]
                  | some v1 =>
                    dsimp only
                    step as ⟨o2⟩
                    cases o2 with
                    | none => simp only [WP.spec_ok]
                    | some v2 =>
                      dsimp only
                      step as ⟨o3⟩
                      cases o3 with
                      | none => simp only [WP.spec_ok]
                      | some v3 =>
                        dsimp only
                        cases has_step_scales
                        · simp only [Bool.false_eq_true, ↓reduceIte]
                          rw [show lift (U32.checked_add v2 v3) = ok (U32.checked_add v2 v3) from rfl, bind_ok]
                          cases ha1 : U32.checked_add v2 v3 with
                          | none => simp only [WP.spec_ok]
                          | some v4 =>
                            dsimp only
                            rw [show lift (U32.checked_add v4 0#u32) = ok (U32.checked_add v4 0#u32) from rfl, bind_ok]
                            cases ha2 : U32.checked_add v4 0#u32 with
                            | none => simp only [WP.spec_ok]
                            | some v5 =>
                              dsimp only
                              apply WP.spec_bind (checked_align_up_spec v5 1024#u32)
                              intro o ho
                              exact htail o (by cases o with | none => trivial | some v => exact ho.2.2.2.2)
                        · simp only [↓reduceIte]
                          rw [show lift (U32.checked_add local_m local_n) = ok (U32.checked_add local_m local_n) from rfl, bind_ok]
                          cases ha1 : U32.checked_add local_m local_n with
                          | none => simp only [WP.spec_ok]
                          | some v4 =>
                            dsimp only
                            rw [show lift (U32.checked_mul v4 4#u32) = ok (U32.checked_mul v4 4#u32) from rfl, bind_ok]
                            cases hm3 : U32.checked_mul v4 4#u32 with
                            | none => simp only [WP.spec_ok]
                            | some v5 =>
                              dsimp only
                              rw [show lift (U32.checked_add v2 v3) = ok (U32.checked_add v2 v3) from rfl, bind_ok]
                              cases ha2 : U32.checked_add v2 v3 with
                              | none => simp only [WP.spec_ok]
                              | some v6 =>
                                dsimp only
                                rw [show lift (U32.checked_add v6 v5) = ok (U32.checked_add v6 v5) from rfl, bind_ok]
                                cases ha3 : U32.checked_add v6 v5 with
                                | none => simp only [WP.spec_ok]
                                | some v7 =>
                                  dsimp only
                                  apply WP.spec_bind (checked_align_up_spec v7 1024#u32)
                                  intro o ho
                                  exact htail o (by cases o with | none => trivial | some v => exact ho.2.2.2.2)

@[step]
private theorem check_gemm_dims_groups_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.check_gemm_dims_groups req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
        (req.kind = .Dense → req.groups.val = 1) ∧
        ((req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → req.k.val % 2 = 0) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_dims_groups
  by_cases hm : req.m = 0#u32
  · simp only [hm, ↓reduceIte, WP.spec_ok]
  · simp only [hm, ↓reduceIte]
    by_cases hn : req.n = 0#u32
    · simp only [hn, ↓reduceIte, WP.spec_ok]
    · simp only [hn, ↓reduceIte]
      by_cases hk : req.k = 0#u32
      · simp only [hk, ↓reduceIte, WP.spec_ok]
      · simp only [hk, ↓reduceIte]
        have hrest :
            (if req.groups = 0#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.ZeroGroups)
            else do
              let (gkk, b2) ←
                match req.kind with
                | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
                | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
                | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
              if b2 = true then
                if req.groups != 1#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.InvalidDimensions)
                else do
                  let b3 ← match req.gather_mode with
                    | .None => ok true | .GatheredRows => ok false | .GatheredSteps => ok false
                  if b3 = true then ok (core.result.Result.Ok ())
                  else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let b3 ← match gkk with | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                if b3 = true then do
                  let b4 ← match req.gather_mode with
                    | .None => ok false | .GatheredRows => ok false | .GatheredSteps => ok true
                  if b4 = true then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else ok (core.result.Result.Ok ())
                else do
                  let b4 ← match req.gather_mode with
                    | .None => ok false | .GatheredRows => ok true | .GatheredSteps => ok false
                  if b4 = true then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else ok (core.result.Result.Ok ())) ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok _ =>
                req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
                (req.kind = .Dense → req.groups.val = 1) ⦄ := by
          by_cases hg : req.groups = 0#u32
          · simp only [hg, ↓reduceIte, WP.spec_ok]
          · simp only [hg, ↓reduceIte]
            have hgk :
                (match req.kind with
                 | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
                 | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
                 | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)) ⦃ p =>
                  p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .Dense) ⦄ := by
              cases req.kind <;> simp
            apply WP.spec_bind hgk
            rintro ⟨gkk, b⟩ ⟨_, hb_dense⟩
            dsimp only at hb_dense
            show (if b = true then _ else _) ⦃ _ ⦄
            cases b
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hnd : req.kind ≠ .Dense := fun h => absurd (hb_dense.mpr h) (by decide)
              have hpos : req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
                  (req.kind = .Dense → req.groups.val = 1) :=
                ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, fun h => absurd h hnd⟩
              cases gkk
              · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                cases req.gather_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                all_goals exact hpos
              · simp only [bind_ok, ↓reduceIte]
                cases req.gather_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                all_goals exact hpos
              · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                cases req.gather_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                all_goals exact hpos
            · simp only [↓reduceIte]
              cases hg1 : (req.groups != 1#u32)
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hge1 : req.groups = 1#u32 := by simpa using hg1
                cases req.gather_mode
                · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
                  exact ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, fun _ => by rw [hge1]; rfl⟩
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte, WP.spec_ok]
        step as ⟨bfp4, hfp4⟩
        cases bfp4
        · simp only [Bool.false_eq_true, ↓reduceIte]
          apply WP.spec_mono hrest
          intro r hr; cases r with | Err _ => trivial | Ok _ =>
            exact ⟨hr.1, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2,
              fun hd => absurd (hfp4.mpr hd) (by decide)⟩
        · simp only [↓reduceIte]
          step as ⟨bk2, hbk2⟩
          cases bk2
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            have hk2 : req.k.val % 2 = 0 := by simpa [core.num.U32.is_multiple_of] using hbk2
            apply WP.spec_mono hrest
            intro r hr; cases r with | Err _ => trivial | Ok _ =>
              exact ⟨hr.1, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2, fun _ => hk2⟩

@[step]
private theorem check_gemm_pdl_spec (u s : Bool) :
    codegen.gemm.plan.check_gemm_pdl u s ⦃ r =>
      match r with | .Err _ => True | .Ok _ => u = true → s = true ⦄ := by
  unfold codegen.gemm.plan.check_gemm_pdl
  cases u <;> cases s <;> simp

@[step]
private theorem check_gemm_clc_spec (u s : Bool) :
    codegen.gemm.plan.check_gemm_clc u s ⦃ r =>
      match r with | .Err _ => True | .Ok _ => u = true → s = true ⦄ := by
  unfold codegen.gemm.plan.check_gemm_clc
  cases u <;> cases s <;> simp

@[step]
private theorem check_gemm_target_caps_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.check_gemm_target_caps req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (req.uses_pdl = true → facts.supports_pdl = true) ∧
        (req.uses_clc = true → facts.supports_clc = true) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_target_caps
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨rp, hrp⟩
    cases rp with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok _ =>
      simp only [try_branch_ok, bind_ok]
      step as ⟨rc, hrc⟩
      cases rc with
      | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok _ => simp only [try_branch_ok, bind_ok, WP.spec_ok]; exact ⟨hrp, hrc⟩

@[step]
private theorem check_gemm_output_caps_spec
    (out : codegen.gemm.plan.GemmOutputDType) (fp8 fp4 : Bool) :
    codegen.gemm.plan.check_gemm_output_caps out fp8 fp4 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        ((out = .F8E4M3 ∨ out = .MxFp8) → fp8 = true) ∧
        (out = .NvFp4 → fp4 = true) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_output_caps
  cases out <;> cases fp8 <;> cases fp4 <;> simp

@[step]
private theorem check_gemm_epilogue_and_acc_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.check_gemm_epilogue_and_acc req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (req.epilogue = .SwigluPacked →
          req.n.val % 2 = 0 ∧ req.accumulate = false ∧ req.kind ≠ .GroupedTgmm) ∧
        (req.accumulate = true → req.output_dtype ≠ .MxFp8 ∧ req.output_dtype ≠ .NvFp4) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_epilogue_and_acc
  have hacc :
      (if req.accumulate = true then do
        let b1 ← codegen.gemm.plan.GemmOutputDType.is_block_quant req.output_dtype
        if b1 = true then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.AccumulateIncompatibleWithQuantOutput)
        else ok (core.result.Result.Ok ())
      else ok (core.result.Result.Ok ())) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => req.accumulate = true → req.output_dtype ≠ .MxFp8 ∧ req.output_dtype ≠ .NvFp4 ⦄ := by
    cases hacc_b : req.accumulate
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, false_implies]
    · simp only [↓reduceIte]
      step as ⟨bq, hbq⟩
      cases bq
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        constructor <;> intro h <;> exact Bool.false_ne_true (hbq.mpr (by simp [h]))
      · simp only [↓reduceIte, WP.spec_ok]
  cases hep : req.epilogue with
  | Plain | Bias | ResidualAdd | BiasResidualAdd | Silu | Gelu | ReluSq =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono hacc
    intro r hr; cases r with | Err _ => trivial | Ok _ => exact ⟨by simp, hr⟩
  | SwigluPacked =>
    simp only [bind_ok, ↓reduceIte]
    step as ⟨b1, hb1⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      have hn2 : req.n.val % 2 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
      cases hac : req.accumulate
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases hkd : req.kind with
        | GroupedTgmm => simp only [bind_ok, ↓reduceIte, WP.spec_ok]
        | Dense | GroupedGmm =>
          simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          simp [hn2]
      · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem check_gemm_block_quant_align_spec
    (m out_cols : Std.U32) (out : codegen.gemm.plan.GemmOutputDType) (tiled_scales : Bool) :
    codegen.gemm.plan.check_gemm_block_quant_align m out_cols out tiled_scales ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (out = .MxFp8 → out_cols.val % 32 = 0) ∧
        (out = .NvFp4 → out_cols.val % 16 = 0) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_block_quant_align
  cases out with
  | F32 | Bf16 | F16 | F8E4M3 => simp
  | MxFp8 =>
    step as ⟨b, hb⟩
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      have hm32 : out_cols.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
      cases tiled_scales
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨by simp [hm32], by simp⟩
      · simp only [↓reduceIte]
        step as ⟨b1, _⟩; cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨b2, _⟩; cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]; exact ⟨by simp [hm32], by simp⟩
  | NvFp4 =>
    step as ⟨b, hb⟩
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      have hm16 : out_cols.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
      cases tiled_scales
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp [hm16]⟩
      · simp only [↓reduceIte]
        step as ⟨b1, _⟩; cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨b2, _⟩; cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp [hm16]⟩

@[step]
private theorem check_gemm_scale_mode_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (family : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.check_gemm_scale_mode req family ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (req.scale_mode = .StepScales1x128 → req.k.val % 128 = 0) ∧
        (req.scale_mode = .BlockScaledMxFp8 → req.k.val % 32 = 0) ∧
        (req.scale_mode = .BlockScaledNvFp4 → req.k.val % 64 = 0) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_scale_mode
  cases hsm : req.scale_mode with
  | None => simp
  | StepScales1x128 =>
    cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals
      step as ⟨b1, hb1⟩; cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
        have hk128 : req.k.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
        exact ⟨hk128, by simp, by simp⟩
  | BlockScaledMxFp8 =>
    cases family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals
      cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk32 : req.k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, hk32, by simp⟩
  | BlockScaledNvFp4 =>
    cases family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals
      step as ⟨b1, _⟩; cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk64 : req.k.val % 64 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by simp, hk64⟩

@[step]
private theorem check_gemm_grouped_caps_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.check_gemm_grouped_caps req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.kind ≠ .Dense →
          req.scale_mode = .None ∧ req.uses_clc = false ∧
          (req.kind = .GroupedTgmm → req.epilogue = .Plain) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_grouped_caps
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .Dense) ⦄ := by
    cases req.kind <;> simp
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ ⟨hgkk, hb_dense⟩
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b1, _⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases req.scale_mode
      · simp only [bind_ok, ↓reduceIte]
        step as ⟨b3, _⟩
        cases b3
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases req.uses_clc
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases req.persistent
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              have htail :
                  (do
                    let b4 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                    if b4 = true then do
                      let b5 ← match req.epilogue with
                        | .Plain => ok true | .Bias => ok false | .ResidualAdd => ok false
                        | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
                        | .ReluSq => ok false | .SwigluPacked => ok false
                      if b5 = true then ok (core.result.Result.Ok ())
                      else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                    else ok (core.result.Result.Ok ())) ⦃ r =>
                    match r with
                    | .Err _ => True
                    | .Ok _ => req.kind ≠ .Dense → req.kind = .GroupedTgmm → req.epilogue = .Plain ⦄ := by
                cases gkk
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact fun _ h => by dsimp only at hgkk; rw [← hgkk] at h; cases h
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact fun _ h => by dsimp only at hgkk; rw [← hgkk] at h; cases h
                · simp only [bind_ok, ↓reduceIte]
                  cases req.epilogue
                  · simp only [bind_ok, ↓reduceIte, WP.spec_ok]; exact fun _ _ => trivial
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              by_cases hrs : req.requested_stages > 0#u32
              · simp only [hrs, ↓reduceIte]
                cases hne2 : (req.requested_stages != 2#u32)
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  apply WP.spec_mono htail
                  intro r hr; cases r with | Err _ => trivial | Ok _ => exact fun hnd => ⟨trivial, hr hnd⟩
                · simp only [↓reduceIte, WP.spec_ok]
              · simp only [hrs, ↓reduceIte]
                apply WP.spec_mono htail
                intro r hr; cases r with | Err _ => trivial | Ok _ => exact fun hnd => ⟨trivial, hr hnd⟩
          · simp only [↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]
    intro h; exact absurd (hb_dense.mp rfl) h

@[step]
private theorem gemm_row_stride_tma_aligned_spec
    (dtype : codegen.ir.MmaDType) (k : Std.U32) :
    codegen.gemm.plan.gemm_row_stride_tma_aligned dtype k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemm_row_stride_tma_aligned
  have htail :
      (do
        let o ← codegen.ir.MmaDType.checked_tile_bytes dtype k
        match o with
        | none => ok false
        | some bytes =>
          if bytes ≥ 16#u32 then core.num.U32.is_multiple_of bytes 16#u32 else ok false) ⦃ _ => True ⦄ := by
    step as ⟨o⟩
    cases o with
    | none => simp only [WP.spec_ok]
    | some bytes =>
      by_cases h16 : bytes ≥ 16#u32
      · simp only [h16, ↓reduceIte]; step
      · simp only [h16, ↓reduceIte, WP.spec_ok]
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail
  · simp only [↓reduceIte]
    step as ⟨b1, _⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]; exact htail

@[step]
private theorem bq_min_tile_n_spec
    (epilogue : codegen.gemm.plan.GemmEpilogue)
    (output_dtype : codegen.gemm.plan.GemmOutputDType)
    (is_mma_sync is_2cta : Bool) :
    codegen.gemm.plan.bq_min_tile_n epilogue output_dtype is_mma_sync is_2cta ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.bq_min_tile_n
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have hb1 :
        (match output_dtype with
         | .F32 => ok false | .Bf16 => ok false | .F16 => ok false
         | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok true) ⦃ _ => True ⦄ := by
      cases output_dtype <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb1; intro b1 _
    have hblk : (if b1 = true then ok 16#u32 else ok 32#u32) ⦃ blk => blk.val ≤ 32 ⦄ := by
      cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
    apply WP.spec_bind hblk; intro blk hblk_le
    have hsw :
        (match epilogue with
         | .Plain => ok false | .Bias => ok false | .ResidualAdd => ok false
         | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
         | .ReluSq => ok false | .SwigluPacked => ok true) ⦃ _ => True ⦄ := by
      cases epilogue <;> simp only [WP.spec_ok]
    apply WP.spec_bind hsw; intro is_swiglu _
    have _ : blk.val * 4 ≤ U32.max := by rw [U32.max_eq]; omega
    have _ : blk.val * 2 ≤ U32.max := by rw [U32.max_eq]; omega
    cases is_mma_sync
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases is_2cta
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step
      · simp only [↓reduceIte]
        cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step
    · simp only [↓reduceIte]
      cases is_swiglu
      · simp only [Bool.false_eq_true, ↓reduceIte]; step
      · simp only [↓reduceIte]; step

/-- `validate_gemm_epilogue_and_scales` never panics and certifies every dimension, group, PDL,
CLC, FP8/FP4 output, SwiGLU, accumulate, and scale-mode alignment invariant. -/
@[step]
theorem validate_gemm_epilogue_and_scales_sound
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.validate_gemm_epilogue_and_scales req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
        (req.kind = .Dense → req.groups.val = 1) ∧
        (req.uses_pdl = true → facts.supports_pdl = true) ∧
        (req.uses_clc = true → facts.supports_clc = true) ∧
        ((req.output_dtype = .F8E4M3 ∨ req.output_dtype = .MxFp8) → facts.supports_fp8 = true) ∧
        (req.output_dtype = .NvFp4 → facts.supports_fp4 = true) ∧
        (req.epilogue = .SwigluPacked →
          req.n.val % 2 = 0 ∧ req.accumulate = false ∧ req.kind ≠ .GroupedTgmm) ∧
        (req.accumulate = true → req.output_dtype ≠ .MxFp8 ∧ req.output_dtype ≠ .NvFp4) ∧
        (req.scale_mode = .StepScales1x128 → req.k.val % 128 = 0) ∧
        (req.scale_mode = .BlockScaledMxFp8 → req.k.val % 32 = 0) ∧
        (req.scale_mode = .BlockScaledNvFp4 → req.k.val % 64 = 0) ∧
        ((req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → req.k.val % 2 = 0) ⦄ := by
  unfold codegen.gemm.plan.validate_gemm_epilogue_and_scales
  step as ⟨r0, hr0⟩
  cases r0 with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [try_branch_ok, bind_ok]
    step as ⟨r1, _⟩
    cases r1 with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok _ =>
      simp only [try_branch_ok, bind_ok]
      step as ⟨r2, hr2⟩
      cases r2 with
      | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok _ =>
        simp only [try_branch_ok, bind_ok]
        step as ⟨r3, hr3⟩
        cases r3 with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok _ =>
          simp only [try_branch_ok, bind_ok]
          step as ⟨r4, hr4⟩
          cases r4 with
          | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
          | Ok _ =>
            simp only [try_branch_ok, bind_ok]
            have hge_spec :
                (match req.epilogue with
                 | .Plain => ok (codegen.gemm.plan.GemmEpilogue.Plain, false)
                 | .Bias => ok (codegen.gemm.plan.GemmEpilogue.Bias, false)
                 | .ResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.ResidualAdd, false)
                 | .BiasResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.BiasResidualAdd, false)
                 | .Silu => ok (codegen.gemm.plan.GemmEpilogue.Silu, false)
                 | .Gelu => ok (codegen.gemm.plan.GemmEpilogue.Gelu, false)
                 | .ReluSq => ok (codegen.gemm.plan.GemmEpilogue.ReluSq, false)
                 | .SwigluPacked => ok (codegen.gemm.plan.GemmEpilogue.SwigluPacked, true)) ⦃ _ => True ⦄ := by
              cases req.epilogue <;> simp only [WP.spec_ok]
            apply WP.spec_bind hge_spec
            rintro ⟨ge, b⟩ _
            have hoc : (if b = true then req.n / 2#u32 else ok req.n) ⦃ _ => True ⦄ := by
              cases b
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]; step
            apply WP.spec_bind hoc
            intro out_cols _
            step as ⟨r5, _⟩
            cases r5 with
            | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
            | Ok _ =>
              simp only [try_branch_ok, bind_ok]
              step as ⟨r6, hr6⟩
              cases r6 with
              | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
              | Ok _ =>
                simp only [try_branch_ok, bind_ok, WP.spec_ok]
                exact ⟨hr0.1, hr0.2.1, hr0.2.2.1, hr0.2.2.2.1, hr0.2.2.2.2.1,
                  hr2.1, hr2.2, hr3.1, hr3.2, hr4.1, hr4.2, hr6.1, hr6.2.1, hr6.2.2, hr0.2.2.2.2.2⟩

/-- `derive_gemm_swizzle` never panics and returns `SwizzleMode.None` on Ampere/Ada and on
Blackwell Consumer (`sm_120a`) block-scaled FP4. -/
@[step]
theorem derive_gemm_swizzle_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (tile_k : Std.U32) :
    codegen.gemm.plan.derive_gemm_swizzle family dtype tile_k ⦃ sw =>
      (family = .AmpereAdaMmaSync → sw = .None) ∧
      (family = .BlackwellConsumerMmaTma → (dtype = .NvFp4 ∨ dtype = .MxFp4) → sw = .None) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_swizzle
  have hpick : ∀ (v : U32),
      (if v ≥ 128#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 128#u32
        if b3 = true then ok codegen.ir.SwizzleMode.B128
        else if v ≥ 64#u32 then do
          let b4 ← core.num.U32.is_multiple_of v 64#u32
          if b4 = true then ok codegen.ir.SwizzleMode.B64
          else if v ≥ 32#u32 then do
            let b5 ← core.num.U32.is_multiple_of v 32#u32
            if b5 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
          else ok codegen.ir.SwizzleMode.None
        else if v ≥ 32#u32 then do
          let b4 ← core.num.U32.is_multiple_of v 32#u32
          if b4 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
        else ok codegen.ir.SwizzleMode.None
      else if v ≥ 64#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 64#u32
        if b3 = true then ok codegen.ir.SwizzleMode.B64
        else if v ≥ 32#u32 then do
          let b4 ← core.num.U32.is_multiple_of v 32#u32
          if b4 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
        else ok codegen.ir.SwizzleMode.None
      else if v ≥ 32#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 32#u32
        if b3 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
      else ok codegen.ir.SwizzleMode.None) ⦃ _ => True ⦄ := by
    intro v
    have h32 : (if v ≥ 32#u32 then do
      let b ← core.num.U32.is_multiple_of v 32#u32
      if b = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
      else ok codegen.ir.SwizzleMode.None) ⦃ _ => True ⦄ := by
      by_cases h : v ≥ 32#u32
      · simp only [h, ↓reduceIte]; step as ⟨b, _⟩; cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [h, ↓reduceIte, WP.spec_ok]
    have h64 : (if v ≥ 64#u32 then do
      let b ← core.num.U32.is_multiple_of v 64#u32
      if b = true then ok codegen.ir.SwizzleMode.B64
      else if v ≥ 32#u32 then do
        let b4 ← core.num.U32.is_multiple_of v 32#u32
        if b4 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
      else ok codegen.ir.SwizzleMode.None
      else if v ≥ 32#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 32#u32
        if b3 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
      else ok codegen.ir.SwizzleMode.None) ⦃ _ => True ⦄ := by
      by_cases h : v ≥ 64#u32
      · simp only [h, ↓reduceIte]; step as ⟨b, _⟩; cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact h32
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [h, ↓reduceIte]; exact h32
    by_cases h : v ≥ 128#u32
    · simp only [h, ↓reduceIte]; step as ⟨b, _⟩; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact h64
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [h, ↓reduceIte]; exact h64
  cases family with
  | AmpereAdaMmaSync =>
    simp only [bind_ok, ↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp⟩
  | HopperWgmmaTma | BlackwellTcgen05Tmem =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    step as ⟨o⟩
    cases o with
    | none => simp only [WP.spec_ok]; exact ⟨by simp, by simp⟩
    | some v =>
      apply WP.spec_mono (hpick v); intro _ _; exact ⟨by simp, by simp⟩
  | BlackwellConsumerMmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    step as ⟨o⟩
    cases o with
    | none => simp only [WP.spec_ok]; exact ⟨by simp, by simp⟩
    | some v =>
      step as ⟨bfp4, hfp4⟩
      cases bfp4
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_mono (hpick v); intro _ _
        exact ⟨by simp, fun hd => absurd (hfp4.mpr hd) (by decide)⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp⟩

@[step]
private theorem derive_gemm_tile_k_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (family : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.derive_gemm_tile_k req family ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok tk => tk.val ≥ 1 ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_tile_k
  have hkd :
      (match req.kind with
       | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false) ⦃ _ => True ⦄ := by
    cases req.kind <;> simp only [WP.spec_ok]
  apply WP.spec_bind hkd
  intro b _
  step as ⟨is_fp4, _⟩
  have hmd :
      (match req.dtype with
       | .Bf16 => ok (codegen.ir.MmaDType.Bf16, false)
       | .F16 => ok (codegen.ir.MmaDType.F16, false)
       | .Tf32 => ok (codegen.ir.MmaDType.Tf32, false)
       | .F8E4M3 => ok (codegen.ir.MmaDType.F8E4M3, true)
       | .F8E5M2 => ok (codegen.ir.MmaDType.F8E5M2, true)
       | .NvFp4 => ok (codegen.ir.MmaDType.NvFp4, false)
       | .MxFp4 => ok (codegen.ir.MmaDType.MxFp4, false)) ⦃ _ => True ⦄ := by
    cases req.dtype <;> simp only [WP.spec_ok]
  apply WP.spec_bind hmd
  rintro ⟨md, is_fp8⟩ _
  cases b
  · simp only [Bool.false_eq_true, not_false_eq_true, ↓reduceIte]
    have hgk : (if is_fp8 = true then ok 64#u32 else ok 32#u32) ⦃ gk => gk.val ≥ 1 ⦄ := by
      cases is_fp8 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
    apply WP.spec_bind hgk
    intro gk hgk_pos
    split_ifs <;> simp only [WP.spec_ok]
    all_goals exact hgk_pos
  · simp only [not_true_eq_false, ↓reduceIte]
    have hss :
        (match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)) ⦃ _ => True ⦄ := by
      cases req.scale_mode <;> simp only [WP.spec_ok]
    apply WP.spec_bind hss
    rintro ⟨gsm, has_step_scales⟩ _
    have htk :
        (if req.requested_tile_k > 0#u32 then ok (family, req.requested_tile_k)
         else if has_step_scales = true then ok (family, 128#u32)
         else if is_fp4 = true then do
           let b1 ← match family with
             | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
             | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
           let i ← if b1 = true then if req.k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
           ok (family, i)
         else do
           let i ← if is_fp8 = true then if req.k ≥ 128#u32 then ok 128#u32 else ok 64#u32
                   else if req.k ≥ 64#u32 then ok 64#u32 else ok 32#u32
           ok (family, i)) ⦃ _ => True ⦄ := by
      by_cases hreq : req.requested_tile_k > 0#u32
      · simp only [hreq, ↓reduceIte, WP.spec_ok]
      · simp only [hreq, ↓reduceIte]
        cases has_step_scales
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases is_fp4
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases is_fp8
            · simp only [Bool.false_eq_true, ↓reduceIte]; split_ifs <;> simp only [bind_ok, WP.spec_ok]
            · simp only [↓reduceIte]; split_ifs <;> simp only [bind_ok, WP.spec_ok]
          · simp only [↓reduceIte]
            cases family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            split_ifs <;> simp only [bind_ok, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
    apply WP.spec_bind htk
    rintro ⟨family1, tile_k⟩ _
    show (if tile_k = 0#u32 then _ else _) ⦃ _ ⦄
    by_cases h0 : tile_k = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]
    · simp only [h0, ↓reduceIte]
      have htk_pos : tile_k.val ≥ 1 := by scalar_tac
      have hku :
          (do
            let k_unit ← match family1 with
              | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md
              | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md
              | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md
              | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md
            let bm ← core.num.U32.is_multiple_of tile_k k_unit
            if bm = true then ok (core.result.Result.Ok tile_k)
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
            match r with | .Err _ => True | .Ok tk => tk.val ≥ 1 ⦄ := by
        have hk1 :
            (match family1 with
             | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md
             | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md
             | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md
             | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md) ⦃ ku => ku.val ≥ 8 ⦄ := by
          cases family1 <;> cases md <;>
            simp [codegen.ir.MmaDType.mma_sync_k, codegen.ir.MmaDType.wgmma_k, codegen.ir.MmaDType.tcgen05_k]
        apply WP.spec_bind hk1
        intro ku hku_ge
        have _ : ku ≠ 0#u32 := by intro hz; rw [hz] at hku_ge; exact absurd hku_ge (by decide)
        step as ⟨bm, _⟩
        cases bm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]; exact htk_pos
      have htail :
          (do
            let b1 ← match gsm with
              | .None => ok false | .StepScales1x128 => ok false
              | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
            if b1 = true then
              if tile_k > 128#u32 then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let k_unit ← match family1 with
                  | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md
                  | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md
                  | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md
                  | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md
                let b2 ← core.num.U32.is_multiple_of tile_k k_unit
                if b2 = true then ok (core.result.Result.Ok tile_k)
                else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let b2 ← match md with
                | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok false
                | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false
                | .MxFp4 => ok true
              if b2 = true then
                if tile_k > 128#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                else do
                  let k_unit ← match family1 with
                    | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md
                    | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md
                    | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md
                    | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md
                  let b3 ← core.num.U32.is_multiple_of tile_k k_unit
                  if b3 = true then ok (core.result.Result.Ok tile_k)
                  else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let k_unit ← match family1 with
                  | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md
                  | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md
                  | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md
                  | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md
                let b3 ← core.num.U32.is_multiple_of tile_k k_unit
                if b3 = true then ok (core.result.Result.Ok tile_k)
                else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
            match r with | .Err _ => True | .Ok tk => tk.val ≥ 1 ⦄ := by
        have hb1 :
            (match gsm with
             | .None => ok false | .StepScales1x128 => ok false
             | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false) ⦃ _ => True ⦄ := by
          cases gsm <;> simp only [WP.spec_ok]
        apply WP.spec_bind hb1
        intro b1 _
        cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hb2 :
              (match md with
               | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok false
               | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false
               | .MxFp4 => ok true) ⦃ _ => True ⦄ := by
            cases md <;> simp only [WP.spec_ok]
          apply WP.spec_bind hb2
          intro b2 _
          cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hku
          · simp only [↓reduceIte]
            by_cases hgt : tile_k > 128#u32
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte]; exact hku
        · simp only [↓reduceIte]
          by_cases hgt : tile_k > 128#u32
          · simp only [hgt, ↓reduceIte, WP.spec_ok]
          · simp only [hgt, ↓reduceIte]; exact hku
      cases has_step_scales
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail
      · simp only [↓reduceIte]
        cases h128 : (tile_k != 128#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail
        · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem blackwell_can_pair_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts)
    (tile_n : Std.U32) :
    codegen.gemm.plan.blackwell_can_pair req facts tile_n ⦃ b =>
      b = true → req.gather_mode ≠ .GatheredRows ⦄ := by
  unfold codegen.gemm.plan.blackwell_can_pair
  cases facts.supports_cta_group_2
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [↓reduceIte]
    cases hgm : req.gather_mode with
    | GatheredRows => simp only [bind_ok, ↓reduceIte, WP.spec_ok]; intro h; cases h
    | None | GatheredSteps =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
      cases req.uses_clc
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases req.scale_mode with
        | None =>
          simp only [bind_ok, ↓reduceIte]
          step as ⟨b2, _⟩
          cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte]
            by_cases hlt16 : tile_n < 16#u32
            · simp only [hlt16, ↓reduceIte, WP.spec_ok]; intro h; cases h
            · simp only [hlt16, ↓reduceIte]
              step as ⟨b3, _⟩
              cases b3
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
              · simp only [↓reduceIte]
                step as ⟨min_2cta_tn⟩
                by_cases hgt0 : min_2cta_tn > 0#u32
                · simp only [hgt0, ↓reduceIte]
                  have _ : min_2cta_tn ≠ 0#u32 := by intro hz; rw [hz] at hgt0; exact absurd hgt0 (by decide)
                  step as ⟨b4, _⟩
                  cases b4
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
                  · simp only [↓reduceIte, WP.spec_ok]; intro _; simp
                · simp only [hgt0, ↓reduceIte, WP.spec_ok]; intro _; simp
          · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
        | StepScales1x128 | BlockScaledMxFp8 | BlockScaledNvFp4 =>
          simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem blackwell_select_raw_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.blackwell_select_raw_tile req facts ⦃ res =>
      (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧
      (req.gather_mode = .GatheredRows → res.2.2.val = 1) ⦄ := by
  unfold codegen.gemm.plan.blackwell_select_raw_tile
  step as ⟨b_fp4, _⟩
  have hnm :
      (if b_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)) ⦃ p =>
        p.1 = req.scale_mode ⦄ := by
    cases b_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hnm
  rintro ⟨gsm, needs_m128⟩ _
  have hb1 :
      (match gsm with
       | .None => ok true | .StepScales1x128 => ok false
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false) ⦃ _ => True ⦄ := by
    cases gsm <;> simp only [WP.spec_ok]
  apply WP.spec_bind hb1
  intro b1 _
  have hgm_spec :
      (match req.gather_mode with
       | .None => ok (codegen.gemm.plan.GemmGatherMode.None, false)
       | .GatheredRows => ok (codegen.gemm.plan.GemmGatherMode.GatheredRows, true)
       | .GatheredSteps => ok (codegen.gemm.plan.GemmGatherMode.GatheredSteps, false)) ⦃ p =>
        p.1 = req.gather_mode ∧ (p.2 = true ↔ req.gather_mode = .GatheredRows) ⦄ := by
    cases req.gather_mode <;> simp
  apply WP.spec_bind hgm_spec
  rintro ⟨ggm, gathered_rows⟩ ⟨hggm, hgr⟩
  step as ⟨min_1cta_tn⟩
  step as ⟨min_2cta_tn⟩
  have hmdt :
      (if req.requested_tile_m = 256#u32 then ok min_2cta_tn else ok min_1cta_tn) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind hmdt
  intro min_def_tn _
  have htn :
      (if req.n ≥ 128#u32 then ok 128#u32
       else if min_def_tn > 64#u32 then ok min_def_tn else ok 64#u32) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind htn
  intro tn _
  have htn1 :
      (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n else ok tn) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind htn1
  intro tn1 _
  by_cases hrm : req.requested_tile_m > 0#u32
  · simp only [hrm, ↓reduceIte]
    by_cases h256 : req.requested_tile_m = 256#u32
    · simp only [h256, ↓reduceIte]
      cases gathered_rows
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases req.uses_clc
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases needs_m128
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases b1
            · simp only [Bool.false_eq_true, not_false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨Or.inl rfl, fun _ => rfl⟩
            · simp only [not_true_eq_false, ↓reduceIte]
              by_cases hge16 : tn1 ≥ 16#u32
              · simp only [hge16, ↓reduceIte]
                step as ⟨b2, _⟩
                cases b2
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inl rfl, fun _ => rfl⟩
                · simp only [↓reduceIte]
                  by_cases hm0 : min_2cta_tn = 0#u32
                  · simp only [hm0, ↓reduceIte, WP.spec_ok]
                    exact ⟨Or.inr rfl, fun h => absurd (hgr.mpr h) (by simp)⟩
                  · simp only [hm0, ↓reduceIte]
                    step as ⟨b3, _⟩
                    cases b3
                    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      exact ⟨Or.inl rfl, fun _ => rfl⟩
                    · simp only [↓reduceIte, WP.spec_ok]
                      exact ⟨Or.inr rfl, fun h => absurd (hgr.mpr h) (by simp)⟩
              · simp only [hge16, ↓reduceIte, WP.spec_ok]
                exact ⟨Or.inl rfl, fun _ => rfl⟩
          · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
        · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
    · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
  · simp only [hrm, ↓reduceIte]
    step as ⟨b2, hb2⟩
    cases b2
    · simp only [Bool.false_eq_true, ↓reduceIte]
      split_ifs <;> simp only [WP.spec_ok] <;> exact ⟨Or.inl rfl, fun _ => rfl⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨Or.inr rfl, fun h => absurd (hggm.trans h) (hb2 rfl)⟩

@[step]
private theorem derive_blackwell_dc_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.derive_blackwell_dc_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        1 ≤ cl.val ∧ cl.val ≤ 2 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_dc_tile
  step as ⟨b_fp4, _⟩
  have hnm :
      (if b_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)) ⦃ _ => True ⦄ := by
    cases b_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hnm
  rintro ⟨gsm, needs_m128⟩ _
  have hb1 :
      (match gsm with
       | .None => ok false | .StepScales1x128 => ok true
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false) ⦃ _ => True ⦄ := by
    cases gsm <;> simp only [WP.spec_ok]
  apply WP.spec_bind hb1
  intro b1 _
  have hmt : (if b1 = true then ok 128#u32 else ok 256#u32) ⦃ _ => True ⦄ := by
    cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hmt
  intro max_tn _
  apply WP.spec_bind (blackwell_select_raw_tile_spec { req with scale_mode := gsm } facts)
  rintro ⟨tm, tn, cg⟩ ⟨hcg_12, hcg_gr⟩
  dsimp only at hcg_12 hcg_gr
  have hcg_pos : cg.val > 0 := by omega
  step as ⟨local_m, hlm⟩
  have hvl :
      (if local_m = 128#u32 then ok true
       else if local_m = 64#u32 then if cg = 1#u32 then ok (¬ needs_m128) else ok false
       else ok false) ⦃ vl => vl = true → local_m.val = 128 ∨ local_m.val = 64 ⦄ := by
    by_cases h128 : local_m = 128#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]; intro _; left; scalar_tac
    · simp only [h128, ↓reduceIte]
      by_cases h64 : local_m = 64#u32
      · simp only [h64, ↓reduceIte]
        by_cases h1 : cg = 1#u32
        · simp only [h1, ↓reduceIte, WP.spec_ok]; intro _; right; scalar_tac
        · simp only [h1, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [h64, ↓reduceIte, WP.spec_ok]; intro h; cases h
  apply WP.spec_bind hvl
  intro valid_lm hvalid_lm
  have hna : (if cg = 2#u32 then ok 16#u32 else ok 8#u32) ⦃ na => na.val = 16 ∨ na.val = 8 ⦄ := by
    split_ifs <;> simp only [WP.spec_ok] <;> decide
  apply WP.spec_bind hna
  intro n_align hna_v
  cases valid_lm
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have htm_ge : tm.val ≥ 32 := by
      have hlm_v := hvalid_lm rfl
      have hmul : local_m.val * cg.val ≤ tm.val := by rw [hlm]; exact Nat.div_mul_le_self tm.val cg.val
      rcases hcg_12 with hcg | hcg <;> rcases hlm_v with hlm1 | hlm1 <;> (rw [hcg, hlm1] at hmul; omega)
    by_cases htn0 : tn = 0#u32
    · simp only [htn0, ↓reduceIte, WP.spec_ok]
    · simp only [htn0, ↓reduceIte]
      by_cases htn_max : tn > max_tn
      · simp only [htn_max, ↓reduceIte, WP.spec_ok]
      · simp only [htn_max, ↓reduceIte]
        step as ⟨bm, hbm⟩
        cases bm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have htn_mod : tn.val % n_align.val = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
          have htn_pos : tn.val > 0 := by scalar_tac
          have htn_ge8 : tn.val ≥ 8 := by
            rcases hna_v with h | h <;> (rw [h] at htn_mod; omega)
          exact ⟨htm_ge, htn_ge8, hcg_12, by omega, by omega, Or.inl rfl, hcg_gr⟩

@[step]
private theorem hopper_select_raw_tile_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.hopper_select_raw_tile req ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.hopper_select_raw_tile
  have htm :
      (if req.requested_tile_m > 0#u32 then ok req.requested_tile_m
       else if req.m ≥ 128#u32 then ok 128#u32 else ok 64#u32) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind htm
  intro tm _
  split_ifs <;> simp only [WP.spec_ok]

@[step]
private theorem hopper_uses_pingpong_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) (cwg : U32) :
    codegen.gemm.plan.hopper_uses_pingpong req facts cwg ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.hopper_uses_pingpong
  cases facts.supports_pingpong
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    cases req.persistent
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases req.uses_clc
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases h2 : (cwg != 2#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.kind <;> simp only [bind_ok, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases h2 : (cwg != 2#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.kind <;> simp only [bind_ok, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem hopper_cluster_ctas_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (cwg : U32) (pp : Bool) :
    codegen.gemm.plan.hopper_cluster_ctas req cwg pp ⦃ cl => cl.val = 1 ⦄ := by
  simp [codegen.gemm.plan.hopper_cluster_ctas]

@[step]
private theorem derive_hopper_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.derive_hopper_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        cl.val = 1 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_hopper_tile
  step as ⟨tm, tn⟩
  by_cases htm0 : tm = 0#u32
  · simp only [htm0, ↓reduceIte, WP.spec_ok]
  · simp only [htm0, ↓reduceIte]
    by_cases htm128 : tm > 128#u32
    · simp only [htm128, ↓reduceIte, WP.spec_ok]
    · simp only [htm128, ↓reduceIte]
      step as ⟨bm, hbm⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have htm_mod : tm.val % 64 = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
        have htm_v : tm.val = 64 ∨ tm.val = 128 := by
          have : tm.val > 0 := by scalar_tac
          have : tm.val ≤ 128 := by scalar_tac
          omega
        have hge :
            (match req.epilogue with
             | .Plain => ok (codegen.gemm.plan.GemmEpilogue.Plain, false)
             | .Bias => ok (codegen.gemm.plan.GemmEpilogue.Bias, false)
             | .ResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.ResidualAdd, false)
             | .BiasResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.BiasResidualAdd, false)
             | .Silu => ok (codegen.gemm.plan.GemmEpilogue.Silu, false)
             | .Gelu => ok (codegen.gemm.plan.GemmEpilogue.Gelu, false)
             | .ReluSq => ok (codegen.gemm.plan.GemmEpilogue.ReluSq, false)
             | .SwigluPacked => ok (codegen.gemm.plan.GemmEpilogue.SwigluPacked, true)) ⦃ _ => True ⦄ := by
          cases req.epilogue <;> simp only [WP.spec_ok]
        apply WP.spec_bind hge
        rintro ⟨ge, b1⟩ _
        have hna : (if b1 = true then ok 16#u32 else ok 8#u32) ⦃ na => na.val = 16 ∨ na.val = 8 ⦄ := by
          cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
        apply WP.spec_bind hna
        intro n_align hna_v
        by_cases htn0 : tn = 0#u32
        · simp only [htn0, ↓reduceIte, WP.spec_ok]
        · simp only [htn0, ↓reduceIte]
          by_cases htn256 : tn > 256#u32
          · simp only [htn256, ↓reduceIte, WP.spec_ok]
          · simp only [htn256, ↓reduceIte]
            step as ⟨bn, hbn⟩
            cases bn
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              have htn_mod : tn.val % n_align.val = 0 := by simpa [core.num.U32.is_multiple_of] using hbn
              have htn_ge8 : tn.val ≥ 8 := by
                have : tn.val > 0 := by scalar_tac
                rcases hna_v with h | h <;> (rw [h] at htn_mod; omega)
              step as ⟨cwg, hcwg⟩
              have hcwg_v : cwg.val = 1 ∨ cwg.val = 2 := by omega
              step as ⟨pp⟩
              have heff : (if pp = true then ok 64#u32 else ok tm) ⦃ etm => etm.val ≥ 32 ⦄ := by
                cases pp
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; omega
                · simp only [↓reduceIte, WP.spec_ok]; decide
              apply WP.spec_bind heff
              intro eff_tm heff_ge
              step as ⟨cl, hcl1⟩
              exact ⟨heff_ge, htn_ge8, Or.inl rfl, hcl1, hcwg_v, fun _ => rfl⟩

@[step]
private theorem derive_mma_sync_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.derive_mma_sync_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        cl.val = 1 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_mma_sync_tile
  step as ⟨is_fp4, _⟩
  have hss :
      (match req.scale_mode with
       | .None => ok false | .StepScales1x128 => ok true
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false) ⦃ _ => True ⦄ := by
    cases req.scale_mode <;> simp only [WP.spec_ok]
  apply WP.spec_bind hss
  intro has_step_scales _
  have hge :
      (match req.epilogue with
       | .Plain => ok (codegen.gemm.plan.GemmEpilogue.Plain, false)
       | .Bias => ok (codegen.gemm.plan.GemmEpilogue.Bias, false)
       | .ResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.ResidualAdd, false)
       | .BiasResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.BiasResidualAdd, false)
       | .Silu => ok (codegen.gemm.plan.GemmEpilogue.Silu, false)
       | .Gelu => ok (codegen.gemm.plan.GemmEpilogue.Gelu, false)
       | .ReluSq => ok (codegen.gemm.plan.GemmEpilogue.ReluSq, false)
       | .SwigluPacked => ok (codegen.gemm.plan.GemmEpilogue.SwigluPacked, true)) ⦃ _ => True ⦄ := by
    cases req.epilogue <;> simp only [WP.spec_ok]
  apply WP.spec_bind hge
  rintro ⟨ge, b⟩ _
  have hbna : (if b = true then ok 32#u32 else ok 16#u32) ⦃ na => 16 ≤ na.val ⦄ := by
    cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
  apply WP.spec_bind hbna
  intro base_n_align hbna_ge
  step as ⟨bq_tn⟩
  have hna :
      (if bq_tn > base_n_align then ok bq_tn else ok base_n_align) ⦃ na => 16 ≤ na.val ⦄ := by
    by_cases hgt : bq_tn > base_n_align
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact hbna_ge
  apply WP.spec_bind hna
  intro n_align hna_ge16
  have hna_pos : n_align ≠ 0#u32 := by intro hz; rw [hz] at hna_ge16; exact absurd hna_ge16 (by decide)
  have hma :
      (if has_step_scales = true then 64#u64 * 64#u64 else 192#u64 * 128#u64) ⦃ ma => ma.val ≤ 24576 ⦄ := by
    cases has_step_scales
    · simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨v, hv⟩; omega
    · simp only [↓reduceIte]; step as ⟨v, hv⟩; omega
  apply WP.spec_bind hma
  intro max_area hma_le
  have htnp :
      (if n_align ≥ 128#u32 then ok (facts, n_align)
       else if has_step_scales = true then do
         let i ← if n_align > 64#u32 then ok n_align else ok 64#u32
         ok (facts, i)
       else if is_fp4 = true then do
         let i ← if n_align > 64#u32 then ok n_align else ok 64#u32
         ok (facts, i)
       else if req.m ≥ 128#u32 then
         if req.n ≥ 128#u32 then do
           let i ← if facts.max_smem_bytes ≥ 98304#u32 then ok 128#u32
                   else if n_align > 64#u32 then ok n_align else ok 64#u32
           ok (facts, i)
         else do
           let i ← if n_align > 64#u32 then ok n_align else ok 64#u32
           ok (facts, i)
       else do
         let i ← if n_align > 64#u32 then ok n_align else ok 64#u32
         ok (facts, i)) ⦃ _ => True ⦄ := by
    have h64 : (if n_align > 64#u32 then ok n_align else ok 64#u32) ⦃ _ => True ⦄ := by
      split_ifs <;> simp only [WP.spec_ok]
    by_cases h128 : n_align ≥ 128#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]
    · simp only [h128, ↓reduceIte]
      cases has_step_scales
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases is_fp4
        · simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hm128 : req.m ≥ 128#u32
          · simp only [hm128, ↓reduceIte]
            by_cases hn128 : req.n ≥ 128#u32
            · simp only [hn128, ↓reduceIte]
              by_cases hsm : facts.max_smem_bytes ≥ 98304#u32
              · simp only [hsm, ↓reduceIte, bind_ok, WP.spec_ok]
              · simp only [hsm, ↓reduceIte]; apply WP.spec_bind h64; intro _ _; simp only [WP.spec_ok]
            · simp only [hn128, ↓reduceIte]; apply WP.spec_bind h64; intro _ _; simp only [WP.spec_ok]
          · simp only [hm128, ↓reduceIte]; apply WP.spec_bind h64; intro _ _; simp only [WP.spec_ok]
        · simp only [↓reduceIte]; apply WP.spec_bind h64; intro _ _; simp only [WP.spec_ok]
      · simp only [↓reduceIte]; apply WP.spec_bind h64; intro _ _; simp only [WP.spec_ok]
  apply WP.spec_bind htnp
  rintro ⟨facts1, tn_pref⟩ _
  have hmul64 : ∀ (x y : U32), (UScalar.cast .U64 x).val * (UScalar.cast .U64 y).val ≤ U64.max := by
    intro x y
    have h1 : (UScalar.cast .U64 x).val ≤ U32.max := by scalar_tac
    have h2 : (UScalar.cast .U64 y).val ≤ U32.max := by scalar_tac
    rw [U32.max_eq, U64.max_eq] at *
    have := Nat.mul_le_mul h1 h2; omega
  show (if req.requested_tile_m > 0#u32 then _ else _) ⦃ _ ⦄
  by_cases hrm : req.requested_tile_m > 0#u32
  · simp only [hrm, ↓reduceIte]
    by_cases hrn : req.requested_tile_n > 0#u32
    · simp only [hrn, ↓reduceIte]
      by_cases htm : req.requested_tile_m < 32#u32
      · simp only [htm, ↓reduceIte, WP.spec_ok]
      · simp only [htm, ↓reduceIte]
        step as ⟨b1, _⟩
        cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases htn : req.requested_tile_n < n_align
          · simp only [htn, ↓reduceIte, WP.spec_ok]
          · simp only [htn, ↓reduceIte]
            step as ⟨b2, _⟩
            cases b2
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, lift, bind_ok]
              have _ := hmul64 req.requested_tile_m req.requested_tile_n
              step as ⟨i2, _⟩
              by_cases hgt : i2 > max_area
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                exact ⟨by scalar_tac, by scalar_tac, Or.inl rfl, rfl, Or.inl rfl, fun _ => rfl⟩
    · simp only [hrn, ↓reduceIte]
      by_cases htm : req.requested_tile_m < 32#u32
      · simp only [htm, ↓reduceIte, WP.spec_ok]
      · simp only [htm, ↓reduceIte]
        step as ⟨b1, _⟩
        cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, lift, bind_ok]
          have hm_nz : (UScalar.cast .U64 req.requested_tile_m).val > 0 := by scalar_tac
          step as ⟨i1, hi1⟩
          step as ⟨i2, hi2⟩
          have hfit : i2.val * n_align.val ≤ U32.max := by
            have hdiv : (UScalar.cast .U32 i1).val / n_align.val * n_align.val ≤ (UScalar.cast .U32 i1).val :=
              Nat.div_mul_le_self _ _
            have hle : (UScalar.cast .U32 i1).val ≤ U32.max := by scalar_tac
            rw [hi2]; omega
          step as ⟨max_tn_fit, _⟩
          have htn_sel : (if tn_pref ≤ max_tn_fit then ok tn_pref else ok max_tn_fit) ⦃ _ => True ⦄ := by
            split_ifs <;> simp only [WP.spec_ok]
          apply WP.spec_bind htn_sel
          intro tn _
          by_cases htn : tn < n_align
          · simp only [htn, ↓reduceIte, WP.spec_ok]
          · simp only [htn, ↓reduceIte]
            step as ⟨b2, _⟩
            cases b2
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              have _ := hmul64 req.requested_tile_m tn
              step as ⟨i5, _⟩
              by_cases hgt : i5 > max_area
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                exact ⟨by scalar_tac, by scalar_tac, Or.inl rfl, rfl, Or.inl rfl, fun _ => rfl⟩
  · simp only [hrm, ↓reduceIte]
    have htn_sel : (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n else ok tn_pref) ⦃ _ => True ⦄ := by
      split_ifs <;> simp only [WP.spec_ok]
    apply WP.spec_bind htn_sel
    intro tn _
    by_cases htn : tn < n_align
    · simp only [htn, ↓reduceIte, WP.spec_ok]
    · simp only [htn, ↓reduceIte]
      step as ⟨b1, _⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have htmp :
            (if has_step_scales = true then if tn > 64#u32 then ok 32#u32 else ok 64#u32
             else if is_fp4 = true then ok 128#u32
             else if req.m ≥ 128#u32 then if req.n ≥ 128#u32 then
               if facts1.max_smem_bytes ≥ 98304#u32 then ok 128#u32 else ok 64#u32
               else ok 64#u32 else ok 64#u32) ⦃ _ => True ⦄ := by
          split_ifs <;> simp only [WP.spec_ok]
        apply WP.spec_bind htmp
        intro tm_pref _
        simp only [lift, bind_ok]
        have htn_nz : (UScalar.cast .U64 tn).val > 0 := by scalar_tac
        step as ⟨i1, hi1⟩
        step as ⟨i2, hi2⟩
        have hfit : i2.val * 32 ≤ U32.max := by
          have hdiv : (UScalar.cast .U32 i1).val / 32 * 32 ≤ (UScalar.cast .U32 i1).val :=
            Nat.div_mul_le_self _ _
          have hle : (UScalar.cast .U32 i1).val ≤ U32.max := by scalar_tac
          rw [hi2]; omega
        step as ⟨max_tm_fit, _⟩
        have htm_sel : (if tm_pref ≤ max_tm_fit then ok tm_pref else ok max_tm_fit) ⦃ _ => True ⦄ := by
          split_ifs <;> simp only [WP.spec_ok]
        apply WP.spec_bind htm_sel
        intro tm _
        by_cases htm : tm < 32#u32
        · simp only [htm, ↓reduceIte, WP.spec_ok]
        · simp only [htm, ↓reduceIte]
          step as ⟨b2, _⟩
          cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            have _ := hmul64 tm tn
            step as ⟨i5, _⟩
            by_cases hgt : i5 > max_area
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              exact ⟨by scalar_tac, by scalar_tac, Or.inl rfl, rfl, Or.inl rfl, fun _ => rfl⟩

@[step]
private theorem derive_gemm_family_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.derive_gemm_family_tile req exec_family facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        1 ≤ cl.val ∧ cl.val ≤ 2 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ∧
        (req.kind ≠ .Dense → tm.val = 64 ∧ tn.val = 64 ∧ cg.val = 1 ∧ cl.val = 1 ∧ wg.val = 1) ∧
        ((exec_family = .HopperWgmmaTma ∨ exec_family = .AmpereAdaMmaSync) → cl.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_family_tile
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .Dense) ⦄ := by
    cases req.kind <;> simp
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ ⟨_, hb_dense⟩
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    split_ifs <;> simp only [WP.spec_ok]
    all_goals exact ⟨by decide, by decide, Or.inl rfl, by decide, by decide, Or.inl rfl,
      fun _ => rfl, fun _ => ⟨rfl, rfl, rfl, rfl, rfl⟩, fun _ => rfl⟩
  · simp only [↓reduceIte]
    have hdense : req.kind = .Dense := hb_dense.mp rfl
    cases exec_family
    · apply WP.spec_mono (derive_mma_sync_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        have hcl1 : cl.val = 1 := hr.2.2.2.1
        exact ⟨hr.1, hr.2.1, hr.2.2.1, by omega, by omega, hr.2.2.2.2.1, hr.2.2.2.2.2,
          fun h => absurd hdense h, fun _ => hcl1⟩
    · apply WP.spec_mono (derive_hopper_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        have hcl1 : cl.val = 1 := hr.2.2.2.1
        exact ⟨hr.1, hr.2.1, hr.2.2.1, by omega, by omega, hr.2.2.2.2.1, hr.2.2.2.2.2,
          fun h => absurd hdense h, fun _ => hcl1⟩
    · apply WP.spec_mono (derive_blackwell_dc_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        exact ⟨hr.1, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2,
          fun h => absurd hdense h, by simp⟩
    · apply WP.spec_mono (derive_mma_sync_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        have hcl1 : cl.val = 1 := hr.2.2.2.1
        exact ⟨hr.1, hr.2.1, hr.2.2.1, by omega, by omega, hr.2.2.2.2.1, hr.2.2.2.2.2,
          fun h => absurd hdense h, by simp⟩

@[step]
private theorem check_gemm_block_quant_tile_spec
    (family : codegen.legalize.NvidiaIsaFamily) (epilogue : codegen.gemm.plan.GemmEpilogue)
    (output_dtype : codegen.gemm.plan.GemmOutputDType) (tile_n cta_group : Std.U32)
    (hcg : cta_group.val > 0) :
    codegen.gemm.plan.check_gemm_block_quant_tile family epilogue output_dtype tile_n cta_group ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.check_gemm_block_quant_tile
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have hsw :
        (match epilogue with
         | .Plain => ok false | .Bias => ok false | .ResidualAdd => ok false
         | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
         | .ReluSq => ok false | .SwigluPacked => ok true) ⦃ _ => True ⦄ := by
      cases epilogue <;> simp only [WP.spec_ok]
    apply WP.spec_bind hsw
    intro is_swiglu _
    have hb1 :
        (match output_dtype with
         | .F32 => ok false | .Bf16 => ok false | .F16 => ok false
         | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok true) ⦃ _ => True ⦄ := by
      cases output_dtype <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb1
    intro b1 _
    have hblk : (if b1 = true then ok 16#u32 else ok 32#u32) ⦃ blk => blk.val ≥ 16 ⦄ := by
      cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
    apply WP.spec_bind hblk
    intro blk _
    have hseg :
        (match family with
         | .AmpereAdaMmaSync => if is_swiglu = true then tile_n / 4#u32 else tile_n / 2#u32
         | .HopperWgmmaTma => if is_swiglu = true then tile_n / 2#u32 else ok tile_n
         | .BlackwellTcgen05Tmem =>
           if is_swiglu = true then do let i ← tile_n / cta_group; i / 2#u32 else ok tile_n
         | .BlackwellConsumerMmaTma => if is_swiglu = true then tile_n / 4#u32 else tile_n / 2#u32) ⦃ _ => True ⦄ := by
      cases family
      · cases is_swiglu <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> step
      · cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step
      · cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step; step
      · cases is_swiglu <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> step
    apply WP.spec_bind hseg
    intro seg_out_n _
    by_cases h0 : seg_out_n = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]
    · simp only [h0, ↓reduceIte]
      step as ⟨b2, _⟩
      cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem derive_gemm_active_ctas_spec
    (effective_persistent : Bool) (multiprocessors cluster_ctas tiles_m tiles_n : Std.U32)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 2)
    (htm1 : 1 ≤ tiles_m.val) (htm_hi : tiles_m.val ≤ 2 ^ 28)
    (htn1 : 1 ≤ tiles_n.val) (htn_hi : tiles_n.val ≤ 2 ^ 30) :
    codegen.gemm.plan.derive_gemm_active_ctas effective_persistent multiprocessors cluster_ctas tiles_m tiles_n ⦃ a =>
      1 ≤ a.val ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_active_ctas
  have hbs : (if multiprocessors = 0#u32 then ok 1#u32 else ok multiprocessors) ⦃ bs => 1 ≤ bs.val ⦄ := by
    by_cases h0 : multiprocessors = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
    · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac
  apply WP.spec_bind hbs
  intro base_sms _
  cases effective_persistent
  · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
    have hm1 : (UScalar.cast .U64 tiles_m).val * (UScalar.cast .U64 tiles_n).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 tiles_m).val = tiles_m.val := by scalar_tac
      have h2 : (UScalar.cast .U64 tiles_n).val = tiles_n.val := by scalar_tac
      rw [h1, h2, U64.max_eq]
      have := Nat.mul_le_mul htm_hi htn_hi; omega
    step as ⟨i2, hi2⟩
    have hm2 : i2.val * (UScalar.cast .U64 cluster_ctas).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 tiles_m).val = tiles_m.val := by scalar_tac
      have h2 : (UScalar.cast .U64 tiles_n).val = tiles_n.val := by scalar_tac
      have h3 : (UScalar.cast .U64 cluster_ctas).val = cluster_ctas.val := by scalar_tac
      have h12 : tiles_m.val * tiles_n.val ≤ 2 ^ 28 * 2 ^ 30 := Nat.mul_le_mul htm_hi htn_hi
      have h123 : (tiles_m.val * tiles_n.val) * cluster_ctas.val ≤ (2 ^ 28 * 2 ^ 30) * 2 :=
        Nat.mul_le_mul h12 hcl2
      rw [hi2, h1, h2, h3, U64.max_eq]; omega
    step as ⟨total_u64, htot⟩
    have htot_pos : 1 ≤ total_u64.val := by
      have h1 : (UScalar.cast .U64 tiles_m).val = tiles_m.val := by scalar_tac
      have h2 : (UScalar.cast .U64 tiles_n).val = tiles_n.val := by scalar_tac
      have h3 : (UScalar.cast .U64 cluster_ctas).val = cluster_ctas.val := by scalar_tac
      have hpos1 : 1 ≤ tiles_m.val * tiles_n.val := Nat.mul_pos htm1 htn1
      have hpos2 : 1 ≤ (tiles_m.val * tiles_n.val) * cluster_ctas.val := Nat.mul_pos hpos1 hcl1
      rw [htot, hi2, h1, h2, h3]; exact hpos2
    by_cases hgt : total_u64 > UScalar.cast .U64 core.num.U32.MAX
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; simp [core.num.U32.MAX, U32.rMax]
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
      have hle : total_u64.val ≤ U32.max := by
        have : total_u64.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
        have h1 : (UScalar.cast .U64 core.num.U32.MAX).val = core.num.U32.MAX.val := by scalar_tac
        have hmx : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
          rw [h1, U32.max_eq]; decide
        omega
      have hcast : (UScalar.cast .U32 total_u64).val = total_u64.val := by scalar_tac
      omega
  · simp only [↓reduceIte]
    step as ⟨i, hi⟩
    have hal_fit : i.val * cluster_ctas.val ≤ U32.max := by
      have h1 : (base_sms.val / cluster_ctas.val) * cluster_ctas.val ≤ base_sms.val :=
        Nat.div_mul_le_self base_sms.val cluster_ctas.val
      have h2 : base_sms.val ≤ U32.max := by scalar_tac
      rw [hi]; omega
    step as ⟨aligned, _⟩
    by_cases h0 : aligned = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]; exact hcl1
    · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac

/-- Certified hardware-legality invariant satisfied by every accepted `GemmLaunchPlan`. -/
def GemmPlanOk (p : codegen.gemm.plan.GemmLaunchPlan)
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) : Prop :=
  p.family = facts.family ∧
  p.tile_m.val ≥ 32 ∧
  p.tile_n.val ≥ 8 ∧
  p.tile_k.val ≥ 1 ∧
  1 ≤ p.stages.val ∧ p.stages.val ≤ 6 ∧
  p.stage_stride_bytes.val > 0 ∧ p.stage_stride_bytes.val % 1024 = 0 ∧
  p.smem_bytes.val = p.stage_stride_bytes.val * p.stages.val + 1024 ∧
  p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  1 ≤ p.cluster_ctas.val ∧ p.cluster_ctas.val ≤ 2 ∧
  (req.gather_mode = .GatheredRows → p.uses_cta_group_2 = false) ∧
  (req.gather_mode = .GatheredSteps → p.grid_block_n.val = 1) ∧
  (req.kind = .GroupedTgmm → p.grid_block_n.val = 1) ∧
  128 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 1024 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.threads_per_block.val % 128 = 0 ∧
  p.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ p.tmem_columns.val ≤ 512 ∧
  (p.tmem_turns.val = 1 ∨ p.tmem_turns.val = 2) ∧
  1 ≤ p.grid_block_n.val ∧ p.grid_block_n.val ≤ 16 ∧
  1 ≤ p.splits.val ∧ p.splits.val ≤ 8 ∧
  1 ≤ p.active_ctas.val ∧
  (req.uses_pdl = true → facts.supports_pdl = true) ∧
  (req.uses_clc = true → facts.supports_clc = true) ∧
  (req.kind ≠ .Dense →
    p.tile_m.val = 64 ∧ p.tile_n.val = 64 ∧ p.threads_per_block.val = 128 ∧
    p.swizzle = .None ∧ p.tmem_columns.val = 0 ∧ p.stages.val = 2 ∧ p.uses_tma = false) ∧
  (p.uses_tma = false → p.swizzle = .None) ∧
  (facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
    (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → p.tmem_columns.val ≥ 32) ∧
  (facts.family = .HopperWgmmaTma → p.cluster_ctas.val = 1)

/-- `derive_gemm_plan` never panics and certifies every tile, stage, SMEM, TMEM, cluster, thread,
planar-snake band, split-K, gather-policy, grouped-parity, TMA stride route, DC FP4 tcgen05 TMEM,
Hopper cluster, PDL, and CLC invariant in `GemmPlanOk`. -/
theorem derive_gemm_plan_sound
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.gemm.plan.GemmHardwareFacts) :
    codegen.gemm.plan.derive_gemm_plan req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_plan
  step as ⟨rv, hrv⟩
  cases rv with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [try_branch_ok, bind_ok]
    obtain ⟨hm_pos, hn_pos, hk_pos, _, _, hpdl, hclc, _, _, _, _, _, _, _, _⟩ := hrv
    have hgk :
        (match req.kind with
         | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
         | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
         | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)) ⦃ p =>
          p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .Dense) ⦄ := by
      cases req.kind <;> simp
    apply WP.spec_bind hgk
    rintro ⟨gkk, b⟩ ⟨hgkk, hb_dense⟩
    dsimp only at hgkk hb_dense
    step as ⟨is_fp4, his_fp4⟩
    have hnts :
        (if is_fp4 = true then ok (req.scale_mode, true)
         else match req.scale_mode with
           | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
           | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
           | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
           | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)) ⦃ _ => True ⦄ := by
      cases is_fp4
      · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hnts
    rintro ⟨gsm, needs_tmem_scales⟩ _
    have hss :
        (match gsm with
         | .None => ok false | .StepScales1x128 => ok true
         | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false) ⦃ _ => True ⦄ := by
      cases gsm <;> simp only [WP.spec_ok]
    apply WP.spec_bind hss
    intro has_step_scales _
    have hep :
        (if req.persistent = true then ok true else ok req.uses_clc) ⦃ _ => True ⦄ := by
      cases req.persistent
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hep
    intro effective_persistent _
    have hutma :
        (if ¬ (b = true) then ok (facts, false)
         else do
           let b1 ← if facts.supports_tma = true then codegen.gemm.plan.gemm_row_stride_tma_aligned req.dtype req.k else ok false
           ok (facts, b1)) ⦃ p => p.1 = facts ∧ (b = false → p.2 = false) ⦄ := by
      cases b
      · simp only [Bool.false_eq_true, not_false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun _ => trivial⟩
      · simp only [not_true_eq_false, ↓reduceIte]
        have hb1 : (if facts.supports_tma = true then codegen.gemm.plan.gemm_row_stride_tma_aligned req.dtype req.k else ok false) ⦃ _ => True ⦄ := by
          cases facts.supports_tma
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]; step
        apply WP.spec_bind hb1; intro b1 _
        simp only [WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
    apply WP.spec_bind hutma
    rintro ⟨facts1, uses_tma⟩ ⟨hf1, hutma_grp⟩
    dsimp only at hf1 hutma_grp
    have hbody :
        (do
          let (facts_k, keep_dc_tcgen05) ←
            if ¬ (b = true) then ok (facts1, false)
            else if is_fp4 = true then do
              let (nif, b1) ← match facts1.family with
                | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
                | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
                | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
                | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)
              ok ({ facts1 with family := nif }, b1)
            else ok (facts1, false)
          let (facts2, exec_family) ←
            if ¬ (b = true) then ok (facts_k, facts_k.family)
            else if uses_tma = true then ok (facts_k, facts_k.family)
            else if keep_dc_tcgen05 = true then ok (facts_k, facts_k.family)
            else ok (facts_k, codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync)
          let r1 ← codegen.gemm.plan.derive_gemm_tile_k { req with kind := gkk, scale_mode := gsm } exec_family
          let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
          match cf1 with
          | core.ops.control_flow.ControlFlow.Continue val =>
            let r2 ← codegen.gemm.plan.derive_gemm_family_tile { req with kind := gkk, scale_mode := gsm } exec_family facts2
            let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
            match cf2 with
            | core.ops.control_flow.ControlFlow.Continue val1 =>
              let (tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong) := val1
              if ¬ (b = true) then
                let (exec_family1, threads_per_block) ←
                  if ¬ (b = true) then ok (exec_family, 128#u32)
                  else do
                    let i ← match exec_family with
                      | .AmpereAdaMmaSync => ok 128#u32
                      | .HopperWgmmaTma => do let i1 ← 1#u32 + warpgroups; i1 * 128#u32
                      | .BlackwellTcgen05Tmem => ok 128#u32
                      | .BlackwellConsumerMmaTma => ok 128#u32
                    ok (exec_family, i)
                if threads_per_block > facts2.max_threads_per_block then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                else if threads_per_block > 1024#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                else if ¬ (b = true) then
                  let req_stages ← if ¬ (b = true) then ok 2#u32 else ok req.requested_stages
                  let r3 ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n val cta_group has_step_scales facts2.max_smem_bytes req_stages
                  let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
                  match cf3 with
                  | core.ops.control_flow.ControlFlow.Continue val2 =>
                    let (stages, stage_stride_bytes, smem_bytes) := val2
                    let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                    let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                    let i ← out_m - 1#u32
                    let i1 ← i / tile_m
                    let tiles_m ← i1 + 1#u32
                    let i2 ← out_n - 1#u32
                    let i3 ← i2 / tile_n
                    let tiles_n ← i3 + 1#u32
                    let i4 ← red_k - 1#u32
                    let i5 ← i4 / val
                    let k_tiles ← i5 + 1#u32
                    let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                    let b1 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                    let grid_block_n ← if b1 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                    let b2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                    let splits ← if b2 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                    let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype val else ok codegen.ir.SwizzleMode.None
                    ok (core.result.Result.Ok
                      ({ family := facts2.family, tile_m, tile_n, tile_k := val, stages, cluster_ctas,
                         uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                         stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32,
                         grid_block_n, pingpong, persistent := effective_persistent,
                         uses_clc := req.uses_clc, uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                  | core.ops.control_flow.ControlFlow.Break residual =>
                    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                      codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                else
                  let b1 ← match exec_family1 with | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                  if b1 = true then
                    let r3 ← codegen.gemm.plan.derive_blackwell_tmem_turns tile_n needs_tmem_scales facts2.max_tmem_columns
                    let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
                    match cf3 with
                    | core.ops.control_flow.ControlFlow.Continue val2 =>
                      let (tmem_turns, tmem_columns) := val2
                      let req_stages ← if ¬ (b = true) then ok 2#u32 else ok req.requested_stages
                      let r4 ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n val cta_group has_step_scales facts2.max_smem_bytes req_stages
                      let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
                      match cf4 with
                      | core.ops.control_flow.ControlFlow.Continue val3 =>
                        let (stages, stage_stride_bytes, smem_bytes) := val3
                        let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                        let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                        let i ← out_m - 1#u32
                        let i1 ← i / tile_m
                        let tiles_m ← i1 + 1#u32
                        let i2 ← out_n - 1#u32
                        let i3 ← i2 / tile_n
                        let tiles_n ← i3 + 1#u32
                        let i4 ← red_k - 1#u32
                        let i5 ← i4 / val
                        let k_tiles ← i5 + 1#u32
                        let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                        let b2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                        let grid_block_n ← if b2 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                        let b3 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                        let splits ← if b3 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                        let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype val else ok codegen.ir.SwizzleMode.None
                        ok (core.result.Result.Ok
                          ({ family := facts2.family, tile_m, tile_n, tile_k := val, stages, cluster_ctas,
                             uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                             stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns,
                             grid_block_n, pingpong, persistent := effective_persistent,
                             uses_clc := req.uses_clc, uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                      | core.ops.control_flow.ControlFlow.Break residual =>
                        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                          codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                    | core.ops.control_flow.ControlFlow.Break residual =>
                      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                        codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                  else
                    let req_stages ← if ¬ (b = true) then ok 2#u32 else ok req.requested_stages
                    let r3 ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n val cta_group has_step_scales facts2.max_smem_bytes req_stages
                    let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
                    match cf3 with
                    | core.ops.control_flow.ControlFlow.Continue val2 =>
                      let (stages, stage_stride_bytes, smem_bytes) := val2
                      let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                      let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                      let i ← out_m - 1#u32
                      let i1 ← i / tile_m
                      let tiles_m ← i1 + 1#u32
                      let i2 ← out_n - 1#u32
                      let i3 ← i2 / tile_n
                      let tiles_n ← i3 + 1#u32
                      let i4 ← red_k - 1#u32
                      let i5 ← i4 / val
                      let k_tiles ← i5 + 1#u32
                      let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                      let b2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                      let grid_block_n ← if b2 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                      let b3 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                      let splits ← if b3 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                      let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype val else ok codegen.ir.SwizzleMode.None
                      ok (core.result.Result.Ok
                        ({ family := facts2.family, tile_m, tile_n, tile_k := val, stages, cluster_ctas,
                           uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                           stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32,
                           grid_block_n, pingpong, persistent := effective_persistent,
                           uses_clc := req.uses_clc, uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                    | core.ops.control_flow.ControlFlow.Break residual =>
                      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                        codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
              else
                let r3 ← codegen.gemm.plan.check_gemm_block_quant_tile exec_family req.epilogue req.output_dtype tile_n cta_group
                let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
                match cf3 with
                | core.ops.control_flow.ControlFlow.Continue _ =>
                  let (exec_family1, threads_per_block) ←
                    if ¬ (b = true) then ok (exec_family, 128#u32)
                    else do
                      let i ← match exec_family with
                        | .AmpereAdaMmaSync => ok 128#u32
                        | .HopperWgmmaTma => do let i1 ← 1#u32 + warpgroups; i1 * 128#u32
                        | .BlackwellTcgen05Tmem => ok 128#u32
                        | .BlackwellConsumerMmaTma => ok 128#u32
                      ok (exec_family, i)
                  if threads_per_block > facts2.max_threads_per_block then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else if threads_per_block > 1024#u32 then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else if ¬ (b = true) then
                    let req_stages ← if ¬ (b = true) then ok 2#u32 else ok req.requested_stages
                    let r4 ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n val cta_group has_step_scales facts2.max_smem_bytes req_stages
                    let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
                    match cf4 with
                    | core.ops.control_flow.ControlFlow.Continue val2 =>
                      let (stages, stage_stride_bytes, smem_bytes) := val2
                      let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                      let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                      let i ← out_m - 1#u32
                      let i1 ← i / tile_m
                      let tiles_m ← i1 + 1#u32
                      let i2 ← out_n - 1#u32
                      let i3 ← i2 / tile_n
                      let tiles_n ← i3 + 1#u32
                      let i4 ← red_k - 1#u32
                      let i5 ← i4 / val
                      let k_tiles ← i5 + 1#u32
                      let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                      let b1 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                      let grid_block_n ← if b1 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                      let b2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                      let splits ← if b2 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                      let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype val else ok codegen.ir.SwizzleMode.None
                      ok (core.result.Result.Ok
                        ({ family := facts2.family, tile_m, tile_n, tile_k := val, stages, cluster_ctas,
                           uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                           stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32,
                           grid_block_n, pingpong, persistent := effective_persistent,
                           uses_clc := req.uses_clc, uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                    | core.ops.control_flow.ControlFlow.Break residual =>
                      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                        codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                  else
                    let b1 ← match exec_family1 with | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                    if b1 = true then
                      let r4 ← codegen.gemm.plan.derive_blackwell_tmem_turns tile_n needs_tmem_scales facts2.max_tmem_columns
                      let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
                      match cf4 with
                      | core.ops.control_flow.ControlFlow.Continue val2 =>
                        let (tmem_turns, tmem_columns) := val2
                        let req_stages ← if ¬ (b = true) then ok 2#u32 else ok req.requested_stages
                        let r5 ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n val cta_group has_step_scales facts2.max_smem_bytes req_stages
                        let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
                        match cf5 with
                        | core.ops.control_flow.ControlFlow.Continue val3 =>
                          let (stages, stage_stride_bytes, smem_bytes) := val3
                          let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                          let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                          let i ← out_m - 1#u32
                          let i1 ← i / tile_m
                          let tiles_m ← i1 + 1#u32
                          let i2 ← out_n - 1#u32
                          let i3 ← i2 / tile_n
                          let tiles_n ← i3 + 1#u32
                          let i4 ← red_k - 1#u32
                          let i5 ← i4 / val
                          let k_tiles ← i5 + 1#u32
                          let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                          let b2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                          let grid_block_n ← if b2 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                          let b3 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                          let splits ← if b3 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                          let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype val else ok codegen.ir.SwizzleMode.None
                          ok (core.result.Result.Ok
                            ({ family := facts2.family, tile_m, tile_n, tile_k := val, stages, cluster_ctas,
                               uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                               stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns,
                               grid_block_n, pingpong, persistent := effective_persistent,
                               uses_clc := req.uses_clc, uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                        | core.ops.control_flow.ControlFlow.Break residual =>
                          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                            codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                      | core.ops.control_flow.ControlFlow.Break residual =>
                        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                          codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                    else
                      let req_stages ← if ¬ (b = true) then ok 2#u32 else ok req.requested_stages
                      let r4 ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n val cta_group has_step_scales facts2.max_smem_bytes req_stages
                      let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
                      match cf4 with
                      | core.ops.control_flow.ControlFlow.Continue val2 =>
                        let (stages, stage_stride_bytes, smem_bytes) := val2
                        let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                        let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                        let i ← out_m - 1#u32
                        let i1 ← i / tile_m
                        let tiles_m ← i1 + 1#u32
                        let i2 ← out_n - 1#u32
                        let i3 ← i2 / tile_n
                        let tiles_n ← i3 + 1#u32
                        let i4 ← red_k - 1#u32
                        let i5 ← i4 / val
                        let k_tiles ← i5 + 1#u32
                        let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                        let b2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                        let grid_block_n ← if b2 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                        let b3 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                        let splits ← if b3 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                        let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype val else ok codegen.ir.SwizzleMode.None
                        ok (core.result.Result.Ok
                          ({ family := facts2.family, tile_m, tile_n, tile_k := val, stages, cluster_ctas,
                             uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                             stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32,
                             grid_block_n, pingpong, persistent := effective_persistent,
                             uses_clc := req.uses_clc, uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                      | core.ops.control_flow.ControlFlow.Break residual =>
                        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                          codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                | core.ops.control_flow.ControlFlow.Break residual =>
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                    codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
          match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
      have hkeep_dc :
          (if ¬ (b = true) then ok (facts1, false)
           else if is_fp4 = true then do
             let (nif, b1) ← match facts1.family with
               | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
               | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
               | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
               | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)
             ok ({ facts1 with family := nif }, b1)
           else ok (facts1, false)) ⦃ p =>
            p.1 = facts ∧
            (p.2 = true ↔ (b = true ∧ is_fp4 = true ∧ facts.family = .BlackwellTcgen05Tmem)) ⦄ := by
        cases b
        · simp only [Bool.false_eq_true, not_false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨hf1, by simp⟩
        · cases is_fp4
          · simp only [not_true_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨hf1, by simp⟩
          · simp only [not_true_eq_false, ↓reduceIte]
            have hfam_m :
                (match facts1.family with
                 | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
                 | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
                 | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
                 | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ q =>
                  q.1 = facts1.family ∧ (q.2 = true ↔ facts1.family = .BlackwellTcgen05Tmem) ⦄ := by
              cases facts1.family <;> simp
            apply WP.spec_bind hfam_m
            rintro ⟨nif, b1⟩ ⟨hnif, hb1⟩
            dsimp only at hnif hb1
            show (ok ({ facts1 with family := nif }, b1) : Result _) ⦃ _ ⦄
            simp only [WP.spec_ok, ← hf1]
            exact ⟨by cases facts1; simp_all, by simp [hb1]⟩
      apply WP.spec_bind hkeep_dc
      rintro ⟨facts_k, keep_dc_tcgen05⟩ ⟨hfk, hkeep_iff⟩
      dsimp only at hfk hkeep_iff
      have hef :
          (if ¬ (b = true) then ok (facts_k, facts_k.family)
           else if uses_tma = true then ok (facts_k, facts_k.family)
           else if keep_dc_tcgen05 = true then ok (facts_k, facts_k.family)
           else ok (facts_k, codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync)) ⦃ p =>
            p.1 = facts ∧
            (b = false → p.2 = facts.family) ∧
            (b = true → uses_tma = true → p.2 = facts.family) ∧
            (b = true → keep_dc_tcgen05 = true → p.2 = facts.family) ∧
            (b = true → uses_tma = false → keep_dc_tcgen05 = false → p.2 = .AmpereAdaMmaSync) ⦄ := by
        cases b
        · simp only [Bool.false_eq_true, not_false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨hfk, fun _ => by rw [hfk], fun h => False.elim h, fun h => False.elim h, fun h => False.elim h⟩
        · cases uses_tma
          · cases keep_dc_tcgen05
            · simp only [not_true_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hfk, fun h => absurd h (by decide), fun _ h => False.elim h, fun _ h => False.elim h, fun _ _ _ => trivial⟩
            · simp only [not_true_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hfk, fun h => absurd h (by decide), fun _ h => False.elim h, fun _ _ => by rw [hfk], fun _ _ h => absurd h (by decide)⟩
          · simp only [not_true_eq_false, ↓reduceIte, WP.spec_ok]
            exact ⟨hfk, fun h => absurd h (by decide), fun _ _ => by rw [hfk], fun _ _ => by rw [hfk], fun _ h _ => absurd h (by decide)⟩
      apply WP.spec_bind hef
      rintro ⟨facts2, exec_family⟩ ⟨hf2, hef_grp, hef_tma, hef_dc, hef_notma⟩
      dsimp only at hf2 hef_grp hef_tma hef_dc hef_notma
      step as ⟨r1, hr1⟩
      cases r1 with
      | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok tk =>
        simp only [try_branch_ok, bind_ok]
        have htk_pos : tk.val ≥ 1 := hr1
        step as ⟨r2, hr2⟩
        cases r2 with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok val1 =>
          simp only [try_branch_ok, bind_ok]
          rcases val1 with ⟨tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong⟩
          obtain ⟨htm_ge, htn_ge, hcg12, hcl1, hcl2, hwg12, hcg_gr, hgrp_tile, hhop_cl⟩ := hr2
          dsimp only at htm_ge htn_ge hcg12 hcl1 hcl2 hwg12 hcg_gr hgrp_tile hhop_cl
          have hcg_pos : cta_group.val > 0 := by omega
          have hgr_cg : req.gather_mode = .GatheredRows → decide (cta_group = 2#u32) = false := by
            intro hgr
            have h1 := hcg_gr hgr
            have hne : cta_group ≠ 2#u32 := by intro heq; rw [heq] at h1; exact absurd h1 (by decide)
            exact decide_eq_false hne
          have hhop_facts : facts.family = .HopperWgmmaTma → cluster_ctas.val = 1 := by
            intro hhf
            cases hb_c : b
            · have hg1 := hgrp_tile (by rw [hgkk]; intro hd; exact absurd (hb_dense.mpr hd) (by rw [hb_c]; decide))
              exact hg1.2.2.2.1
            · cases hut_c : uses_tma
              · cases hkd_c : keep_dc_tcgen05
                · exact hhop_cl (Or.inr (hef_notma hb_c hut_c hkd_c))
                · have hbl := (hkeep_iff.mp hkd_c).2.2
                  rw [hhf] at hbl; cases hbl
              · exact hhop_cl (Or.inl (by rw [hef_tma hb_c hut_c, hhf]))
          have hfinish : ∀ (exec_family1 : codegen.legalize.NvidiaIsaFamily)
              (threads_per_block tmem_turns tmem_columns req_stages : U32),
              128 ≤ threads_per_block.val → threads_per_block.val ≤ 1024 →
              threads_per_block.val ≤ facts.max_threads_per_block.val →
              threads_per_block.val % 128 = 0 →
              tmem_columns.val ≤ facts.max_tmem_columns.val → tmem_columns.val ≤ 512 →
              (tmem_turns.val = 1 ∨ tmem_turns.val = 2) →
              (req.kind ≠ .Dense →
                threads_per_block.val = 128 ∧ tmem_columns.val = 0 ∧ req_stages.val = 2) →
              (facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
                (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → tmem_columns.val ≥ 32) →
              (do
                let r_sb ← codegen.gemm.plan.derive_gemm_stage_budget req.dtype tile_m tile_n tk cta_group has_step_scales facts2.max_smem_bytes req_stages
                let cf_sb ← core.result.Result.Insts.CoreOpsTry.branch r_sb
                match cf_sb with
                | core.ops.control_flow.ControlFlow.Continue val_sb =>
                  let (stages, stage_stride_bytes, smem_bytes) := val_sb
                  let b_ax ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                  let (out_m, out_n, red_k) ← if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                  let i ← out_m - 1#u32
                  let i1 ← i / tile_m
                  let tiles_m ← i1 + 1#u32
                  let i2 ← out_n - 1#u32
                  let i3 ← i2 / tile_n
                  let tiles_n ← i3 + 1#u32
                  let i4 ← red_k - 1#u32
                  let i5 ← i4 / tk
                  let k_tiles ← i5 + 1#u32
                  let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent facts2.multiprocessors cluster_ctas tiles_m tiles_n
                  let b_tg1 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                  let grid_block_n ← if b_tg1 = true then ok 1#u32 else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                  let b_tg2 ← match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                  let splits ← if b_tg2 = true then if has_step_scales = true then ok 1#u32 else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas else ok 1#u32
                  let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype tk else ok codegen.ir.SwizzleMode.None
                  ok (core.result.Result.Ok
                    ({ family := facts2.family, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                       uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                       stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns, grid_block_n,
                       pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                       uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan))
                | core.ops.control_flow.ControlFlow.Break residual =>
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                    codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
                match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
            intro exec_family1 threads_per_block tmem_turns tmem_columns req_stages
              htpb128 htpb1024 htpbhw htpbmod htc_hw htc512 htt hgrp_extra hdc_fp4
            step as ⟨r_sb, hr_sb⟩
            cases r_sb with
            | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
            | Ok val_sb =>
              simp only [try_branch_ok, bind_ok]
              rcases val_sb with ⟨stages, stage_stride_bytes, smem_bytes⟩
              obtain ⟨hst1, hst6, _, _, hss_pos, hss_mod, hsmem_eq, hsmem_le, _, hst_req⟩ := hr_sb
              dsimp only at hst1 hst6 hss_pos hss_mod hsmem_eq hsmem_le hst_req
              rw [hf2] at hsmem_le
              have hbax :
                  (match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true) ⦃ _ => True ⦄ := by
                cases gkk <;> simp only [WP.spec_ok]
              apply WP.spec_bind hbax
              intro b_ax _
              have haxes :
                  (if b_ax = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)) ⦃ p =>
                    p.1.val > 0 ∧ p.2.1.val > 0 ∧ p.2.2.val > 0 ⦄ := by
                cases b_ax
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨hm_pos, hn_pos, hk_pos⟩
                · simp only [↓reduceIte, WP.spec_ok]; exact ⟨hn_pos, hk_pos, hm_pos⟩
              apply WP.spec_bind haxes
              rintro ⟨out_m, out_n, red_k⟩ ⟨hout_m_pos, hout_n_pos, hred_k_pos⟩
              dsimp only at hout_m_pos hout_n_pos hred_k_pos ⊢
              step as ⟨i, hi⟩
              step as ⟨i1, hi1⟩
              have hi1_hi : i1.val < 2 ^ 27 := by
                have : i.val < 2 ^ 32 := by scalar_tac
                have hle : i.val / tile_m.val ≤ i.val / 32 := Nat.div_le_div_left htm_ge (by decide)
                omega
              have htm_fit : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨tiles_m, htm_eq⟩
              step as ⟨i2, hi2⟩
              step as ⟨i3, hi3⟩
              have hi3_hi : i3.val < 2 ^ 29 := by
                have : i2.val < 2 ^ 32 := by scalar_tac
                have hle : i2.val / tile_n.val ≤ i2.val / 8 := Nat.div_le_div_left htn_ge (by decide)
                omega
              have htn_fit : i3.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨tiles_n, htn_eq⟩
              step as ⟨i4, hi4⟩
              step as ⟨i5, hi5⟩
              have hi5_le : i5.val ≤ i4.val := by rw [hi5]; exact Nat.div_le_self _ _
              have hk_fit : i5.val + 1 ≤ U32.max := by
                have : red_k.val ≤ U32.max := by scalar_tac
                omega
              step as ⟨k_tiles, _⟩
              have htm1 : 1 ≤ tiles_m.val := by omega
              have htm_bound : tiles_m.val ≤ 2 ^ 28 := by omega
              have htn1 : 1 ≤ tiles_n.val := by omega
              have htn_bound : tiles_n.val ≤ 2 ^ 30 := by omega
              apply WP.spec_bind (derive_gemm_active_ctas_spec effective_persistent facts2.multiprocessors
                cluster_ctas tiles_m tiles_n hcl1 hcl2 htm1 htm_bound htn1 htn_bound)
              intro active_ctas hact_pos
              have hbtg1 :
                  (match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true) ⦃ x =>
                    x = true ↔ req.kind = .GroupedTgmm ⦄ := by
                cases hgk1 : gkk <;> simp [← hgkk, hgk1]
              apply WP.spec_bind hbtg1
              intro b_tg1 hbtg1_iff
              have hgb_spec :
                  (if b_tg1 = true then ok 1#u32
                   else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode) ⦃ gb =>
                    1 ≤ gb.val ∧ gb.val ≤ 16 ∧
                    (req.gather_mode = .GatheredSteps → gb.val = 1) ∧
                    (req.kind = .GroupedTgmm → gb.val = 1) ⦄ := by
                cases b_tg1
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  step as ⟨gb, hgb1, hgb16, _, hgb_gs, _⟩
                  exact ⟨hgb1, hgb16, hgb_gs, fun htg => absurd (hbtg1_iff.mpr htg) (by decide)⟩
                · simp only [↓reduceIte, WP.spec_ok]
                  exact ⟨by decide, by decide, fun _ => rfl, fun _ => rfl⟩
              apply WP.spec_bind hgb_spec
              intro grid_block_n ⟨hgb1, hgb16, hgb_gs, hgb_tg⟩
              have hbtg2 :
                  (match gkk with | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true) ⦃ _ => True ⦄ := by
                cases gkk <;> simp only [WP.spec_ok]
              apply WP.spec_bind hbtg2
              intro b_tg2 _
              have hsp_spec :
                  (if b_tg2 = true then
                    if has_step_scales = true then ok 1#u32
                    else codegen.gemm.plan.derive_tgmm_splits req.groups tiles_m tiles_n k_tiles active_ctas
                  else ok 1#u32) ⦃ sp => 1 ≤ sp.val ∧ sp.val ≤ 8 ⦄ := by
                cases b_tg2
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; decide
                · simp only [↓reduceIte]
                  cases has_step_scales
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    step as ⟨sp, hsp1, hsp8, _, _⟩
                    exact ⟨hsp1, hsp8⟩
                  · simp only [↓reduceIte, WP.spec_ok]; decide
              apply WP.spec_bind hsp_spec
              intro splits ⟨hsp1, hsp8⟩
              have hsw_spec :
                  (if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle exec_family1 req.dtype tk
                   else ok codegen.ir.SwizzleMode.None) ⦃ sw => uses_tma = false → sw = .None ⦄ := by
                cases uses_tma
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; trivial
                · simp only [↓reduceIte]
                  apply WP.spec_mono (derive_gemm_swizzle_spec exec_family1 req.dtype tk)
                  intro _ _ hf; cases hf
              apply WP.spec_bind hsw_spec
              intro swizzle hsw_notma
              simp only [WP.spec_ok, GemmPlanOk]
              have hgrp_ok : req.kind ≠ .Dense →
                  tile_m.val = 64 ∧ tile_n.val = 64 ∧ threads_per_block.val = 128 ∧
                  swizzle = .None ∧ tmem_columns.val = 0 ∧ stages.val = 2 ∧ uses_tma = false := by
                intro hnd
                have hbf : b = false := by
                  cases hb_c : b
                  · rfl
                  · exact absurd (hb_dense.mp hb_c) hnd
                have hut_f : uses_tma = false := hutma_grp hbf
                have hg1 := hgrp_tile (by rw [hgkk]; exact hnd)
                have hg2 := hgrp_extra hnd
                have hst_eq := hst_req (by omega)
                exact ⟨hg1.1, hg1.2.1, hg2.1, hsw_notma hut_f, hg2.2.1, by rw [hst_eq, hg2.2.2], hut_f⟩
              exact ⟨by rw [hf2], htm_ge, htn_ge, htk_pos, hst1, hst6, hss_pos, hss_mod, hsmem_eq, hsmem_le,
                hcl1, hcl2, hgr_cg, hgb_gs, hgb_tg, htpb128, htpb1024, htpbhw, htpbmod,
                htc_hw, htc512, htt, hgb1, hgb16, hsp1, hsp8, hact_pos, hpdl, hclc, hgrp_ok, hsw_notma, hdc_fp4, hhop_facts⟩
          cases b
          · simp only [Bool.false_eq_true, not_false_eq_true, ↓reduceIte]
            have hfam_f : (ok (exec_family, 128#u32) : Result _) ⦃ p => p.1 = exec_family ∧ p.2 = 128#u32 ⦄ := by
              simp only [WP.spec_ok]; exact ⟨trivial, trivial⟩
            apply WP.spec_bind hfam_f
            rintro ⟨exec_family1, threads_per_block⟩ ⟨hef1, htpb_eq⟩
            dsimp only at hef1 htpb_eq
            subst exec_family1; subst threads_per_block
            show (if 128#u32 > facts2.max_threads_per_block then _ else _) ⦃ _ ⦄
            by_cases hgt_hw : 128#u32 > facts2.max_threads_per_block
            · simp only [hgt_hw, ↓reduceIte, WP.spec_ok]
            · simp only [hgt_hw, ↓reduceIte]
              have h128 : ¬ (128#u32 > 1024#u32) := by decide
              simp only [h128, ↓reduceIte, bind_ok]
              have htpbhw : (128#u32).val ≤ facts.max_threads_per_block.val := by rw [← hf2]; scalar_tac
              exact hfinish exec_family 128#u32 1#u32 0#u32 2#u32
                (by decide) (by decide) htpbhw (by decide)
                (Nat.zero_le _) (by decide) (Or.inl rfl) (fun _ => ⟨rfl, rfl, rfl⟩)
                (fun _ hd _ => absurd (hb_dense.mpr hd) (by decide))
          · simp only [not_true_eq_false, ↓reduceIte]
            have hdense : req.kind = .Dense := hb_dense.mp rfl
            apply WP.spec_bind (check_gemm_block_quant_tile_spec exec_family req.epilogue req.output_dtype tile_n cta_group hcg_pos)
            intro r3 _
            cases r3 with
            | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
            | Ok _ =>
              simp only [try_branch_ok, bind_ok]
              have hfam_spec :
                  (do
                    let i ← match exec_family with
                      | .AmpereAdaMmaSync => ok 128#u32
                      | .HopperWgmmaTma => do let i1 ← 1#u32 + warpgroups; i1 * 128#u32
                      | .BlackwellTcgen05Tmem => ok 128#u32
                      | .BlackwellConsumerMmaTma => ok 128#u32
                    ok (exec_family, i)) ⦃ p =>
                    p.1 = exec_family ∧ 128 ≤ p.2.val ∧ p.2.val ≤ 1024 ∧ p.2.val % 128 = 0 ⦄ := by
                cases exec_family with
                | AmpereAdaMmaSync | BlackwellTcgen05Tmem | BlackwellConsumerMmaTma =>
                  simp only [bind_ok, WP.spec_ok]; exact ⟨trivial, by decide, by decide, by decide⟩
                | HopperWgmmaTma =>
                  have hwg_fit : 1 + warpgroups.val ≤ U32.max := by rw [U32.max_eq]; omega
                  step as ⟨iwg, hiwg⟩
                  have htp_fit : iwg.val * 128 ≤ U32.max := by rw [U32.max_eq]; omega
                  step as ⟨tpb1, htpb1⟩
                  exact ⟨by omega, by omega, by omega⟩
              apply WP.spec_bind hfam_spec
              rintro ⟨exec_family1, threads_per_block⟩ ⟨hef1, htpb128, htpb1024, htpbmod⟩
              dsimp only at hef1 htpb128 htpb1024 htpbmod
              show (if threads_per_block > facts2.max_threads_per_block then _ else _) ⦃ _ ⦄
              by_cases hgt_hw : threads_per_block > facts2.max_threads_per_block
              · simp only [hgt_hw, ↓reduceIte, WP.spec_ok]
              · simp only [hgt_hw, ↓reduceIte]
                have htpbhw : threads_per_block.val ≤ facts.max_threads_per_block.val := by rw [← hf2]; scalar_tac
                by_cases hgt_1024 : threads_per_block > 1024#u32
                · simp only [hgt_1024, ↓reduceIte, WP.spec_ok]
                · simp only [hgt_1024, ↓reduceIte]
                  have hb_spec :
                      (match exec_family1 with
                       | .AmpereAdaMmaSync => ok false
                       | .HopperWgmmaTma => ok false
                       | .BlackwellTcgen05Tmem => ok true
                       | .BlackwellConsumerMmaTma => ok false) ⦃ x =>
                        x = true ↔ exec_family1 = .BlackwellTcgen05Tmem ⦄ := by
                    cases exec_family1 <;> simp
                  apply WP.spec_bind hb_spec
                  intro b_tc hb_tc_iff
                  cases b_tc
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    have hdc_false : facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
                        (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → (0#u32).val ≥ 32 := by
                      intro hfam _ hdt
                      have his : is_fp4 = true := his_fp4.mpr hdt
                      have hkp : keep_dc_tcgen05 = true := hkeep_iff.mpr ⟨rfl, his, hfam⟩
                      have hef_eq : exec_family = .BlackwellTcgen05Tmem := by rw [hef_dc rfl hkp, hfam]
                      have htc_t : exec_family1 = .BlackwellTcgen05Tmem := by rw [hef1, hef_eq]
                      exact absurd (hb_tc_iff.mpr htc_t) (by decide)
                    exact hfinish exec_family1 threads_per_block 1#u32 0#u32 req.requested_stages
                      htpb128 htpb1024 htpbhw htpbmod (Nat.zero_le _) (by decide) (Or.inl rfl)
                      (fun hnd => absurd hdense hnd) hdc_false
                  · simp only [↓reduceIte]
                    step as ⟨r4, hr4⟩
                    cases r4 with
                    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
                    | Ok val2 =>
                      simp only [try_branch_ok, bind_ok]
                      rcases val2 with ⟨tmem_turns, tmem_columns⟩
                      dsimp only at hr4
                      have htc_hw : tmem_columns.val ≤ facts.max_tmem_columns.val := by rw [← hf2]; exact hr4.2.1
                      have htc_ge32 : tmem_columns.val ≥ 32 := by
                        rcases hr4.2.2.2.1 with h | h | h | h | h <;> omega
                      exact hfinish exec_family1 threads_per_block tmem_turns tmem_columns req.requested_stages
                        htpb128 htpb1024 htpbhw htpbmod htc_hw hr4.2.2.1 hr4.1
                        (fun hnd => absurd hdense hnd) (fun _ _ _ => htc_ge32)
    show (if req.uses_clc = true then _ else _) ⦃ _ ⦄
    by_cases hclc_b : req.uses_clc = true
    · rw [ite_eq_left hclc_b]
      by_cases hut_b : uses_tma = true
      · rw [ite_eq_left hut_b]; exact hbody
      · rw [ite_eq_right hut_b]; simp only [WP.spec_ok]
    · rw [ite_eq_right hclc_b]; exact hbody

end Rime.Ptx
