import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize

/-!
# Stage 4 `gemm` & MoE grouped-GEMM hardware planners (`rime_ptx::codegen::gemm::plan`)

Unbounded Lean 4 proofs over all 11 Aeneas-extracted certifying planners and validators in
`rime_ptx::codegen::gemm::plan` (zero `sorry`, zero extra axioms):
- `next_tmem_pow2_spec`: exact Blackwell TMEM allocation column rounding in `{32, 64, 128, 256, 512}`.
- `derive_blackwell_tmem_turns_spec`: double-buffered TMEM (`turns ∈ {1, 2}`) fitting `max_tmem_cols ≤ 512`.
- `derive_planar_snake_band_spec`: L2 swizzle band in `[1, 16]` (`1` on `GatheredSteps`, bounded by `tiles_n`).
- `derive_tgmm_splits_spec`: split-K factor in `{1, 2, 4, 8}` (`1` when `k_tiles < 4`).
- `derive_gemv_splits_spec`: skinny-M / decode split-K factor in `{1, 2, 4, 8, 16}` (`1` on zero inputs).
- `derive_gemm_stage_budget_spec`: 1024-byte-aligned stage stride and SMEM total `stride * stages + 1024 ≤ max_smem_bytes`.
- `validate_gemm_epilogue_and_scales_sound`: complete dimension, group, PDL, CLC, FP8/FP4, SwiGLU/GeGLU, LinearCe, SplitKGemv, accumulate, and scale alignment soundness.
- `derive_gemm_swizzle_spec`: hardware-legal TMA swizzle (`None` on Ampere/Ada and SM120 FP4).
- `derive_tcgen05_halves_swizzle_spec`: exact `Tcgen05Rings64` half-tile divisibility soundness.
- `derive_gemm_swizzle_for_tile_spec`: 2D `Tcgen05Rings64` `halves_swizzle` cap for `M=64` Blackwell DC tiles.
- `derive_gemm_plan_sound`: end-to-end certified `GemmLaunchPlan` invariants across all four NVIDIA ISA families and all seven kernel kinds (`Dense`, native Blackwell/Hopper `GroupedGmm`/`GroupedTgmm`, `SplitKGemv`/`SplitKGemvMerge`, `LinearCe`/`LinearCeMerge`).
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

private theorem u64_checked_mul_some_gemm {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

/-- Element bit-width of an `MmaDType` in natural arithmetic. -/
def gemmElemBits : codegen.ir.MmaDType → ℕ
  | .Bf16 | .F16 => 16
  | .Tf32 => 32
  | .F8E4M3 | .F8E5M2 => 8
  | .NvFp4 | .MxFp4 => 4

/-- Ceiling byte size of `elems` elements of `dt`. -/
def gemmTileBytesNat (dt : codegen.ir.MmaDType) (elems : ℕ) : ℕ :=
  (elems * gemmElemBits dt + 7) / 8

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
private theorem gemm_epilogue_is_gated_packed_spec (ep : codegen.gemm.plan.GemmEpilogue) :
    codegen.gemm.plan.GemmEpilogue.is_gated_packed ep ⦃ b =>
      b = true ↔ (ep = .SwigluPacked ∨ ep = .GegluPacked) ⦄ := by
  cases ep <;> simp [codegen.gemm.plan.GemmEpilogue.is_gated_packed]

@[step]
private theorem checked_tile_bytes_gemm_spec (dt : codegen.ir.MmaDType) (elems : U32) :
    codegen.ir.MmaDType.checked_tile_bytes dt elems ⦃ o =>
      match o with
      | none => True
      | some b => b.val = gemmTileBytesNat dt elems.val ⦄ := by
  unfold codegen.ir.MmaDType.checked_tile_bytes
  have hbits : codegen.ir.MmaDType.element_bits dt ⦃ b => b.val = gemmElemBits dt ⦄ := by
    cases dt <;> simp [codegen.ir.MmaDType.element_bits, gemmElemBits]
  simp only [lift, bind_ok]
  apply WP.spec_bind hbits
  intro i1 hi1
  cases hm : U64.checked_mul (UScalar.cast .U64 elems) (UScalar.cast .U64 i1) with
  | none => simp only [WP.spec_ok]
  | some bits =>
    dsimp only
    step as ⟨bytes, hbytes⟩
    by_cases hle : bytes ≤ UScalar.cast .U64 core.num.U32.MAX
    · simp only [hle, ↓reduceIte, WP.spec_ok]
      have hce : (UScalar.cast .U64 elems).val = elems.val := by scalar_tac
      have hcb : (UScalar.cast .U64 i1).val = gemmElemBits dt := by
        have : (UScalar.cast .U64 i1).val = i1.val := by scalar_tac
        omega
      have hbits_eq : bits.val = elems.val * gemmElemBits dt := by
        have hmul := u64_checked_mul_some_gemm hm
        rw [hmul, hce, hcb]
      have hbytes_le : bytes.val ≤ U32.max := by
        have h1 : bytes.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
        have h2 : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
          have : (core.num.U32.MAX).val = U32.max := by rw [U32.max_eq]; decide
          scalar_tac
        omega
      have hcast_out : (UScalar.cast .U32 bytes).val = bytes.val := by scalar_tac
      unfold gemmTileBytesNat
      rw [hcast_out, ← hbits_eq]
      rw [Nat.ceilDiv_eq_add_pred_div] at hbytes
      omega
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

/-- `derive_blackwell_tmem_turns_with_scales` never panics and certifies `turns ∈ {1, 2}`, valid
power-of-two TMEM allocation `cols ∈ {32, 64, 128, 256, 512}` fitting both `max_tmem_cols` and
`512`, and exact per-turn capacity `tile_n + scale_cols ≤ cols / turns`. -/
@[step]
theorem derive_blackwell_tmem_turns_with_scales_spec
    (tile_n scale_cols max_tmem_cols : Std.U32) :
    codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales tile_n scale_cols max_tmem_cols ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        (res.1.val = 1 ∨ res.1.val = 2) ∧
        res.2.val ≤ max_tmem_cols.val ∧
        res.2.val ≤ 512 ∧
        ValidTmemCols res.2.val ∧
        tile_n.val + scale_cols.val ≤ res.2.val / res.1.val ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales
  by_cases h0 : tile_n = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    by_cases h256 : tile_n > 256#u32
    · simp only [h256, ↓reduceIte, WP.spec_ok]
    · simp only [h256, ↓reduceIte]
      step as ⟨bm, _⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        rw [show lift (U32.checked_add tile_n scale_cols) = ok (U32.checked_add tile_n scale_cols) from rfl, bind_ok]
        cases ha : U32.checked_add tile_n scale_cols with
        | none => simp only [WP.spec_ok]
        | some raw =>
          dsimp only
          have hraw_eq : raw.val = tile_n.val + scale_cols.val := u32_checked_add_some_gemm ha
          step as ⟨rn, hrn⟩
          cases rn with
          | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
          | Ok val =>
            simp only [try_branch_ok, bind_ok]
            obtain ⟨_, hraw_le_val, hval512, hvalid⟩ := hrn
            have hsc1 : tile_n.val + scale_cols.val ≤ val.val / (1#u32).val := by
              have h1 : (1#u32).val = 1 := rfl; rw [h1, Nat.div_one]; omega
            by_cases hgt : val > max_tmem_cols
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte]
              have hval_le : val.val ≤ max_tmem_cols.val := by scalar_tac
              by_cases hle256 : val ≤ 256#u32
              · simp only [hle256, ↓reduceIte]
                have hdoub :
                    (if raw ≤ 16#u32 then ok 32#u32 else val * 2#u32) ⦃ doubled =>
                      ValidTmemCols doubled.val ∧ doubled.val ≤ 512 ∧
                      tile_n.val + scale_cols.val ≤ doubled.val / 2 ⦄ := by
                  by_cases hr16 : raw ≤ 16#u32
                  · simp only [hr16, ↓reduceIte, WP.spec_ok]
                    have hr16v : raw.val ≤ 16 := by scalar_tac
                    have h32v : (32#u32).val = 32 := rfl
                    exact ⟨Or.inl h32v, by omega, by omega⟩
                  · simp only [hr16, ↓reduceIte]
                    have hval256 : val.val ≤ 256 := by scalar_tac
                    have hmul_fit : val.val * 2 ≤ U32.max := by rw [U32.max_eq]; omega
                    step as ⟨doubled, hd⟩
                    have hd_valid : ValidTmemCols doubled.val := by
                      rcases hvalid with h | h | h | h | h <;> simp [ValidTmemCols] <;> omega
                    exact ⟨hd_valid, by omega, by omega⟩
                apply WP.spec_bind hdoub
                intro doubled ⟨hd_valid, _, hsc2⟩
                by_cases hd_max : doubled ≤ max_tmem_cols
                · simp only [hd_max, ↓reduceIte]
                  by_cases hd_512 : doubled ≤ 512#u32
                  · simp only [hd_512, ↓reduceIte, WP.spec_ok]
                    have h2 : (2#u32).val = 2 := rfl
                    exact ⟨Or.inr rfl, by scalar_tac, by scalar_tac, hd_valid, by rw [h2]; exact hsc2⟩
                  · simp only [hd_512, ↓reduceIte, WP.spec_ok]
                    exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩
                · simp only [hd_max, ↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩
              · simp only [hle256, ↓reduceIte, WP.spec_ok]
                exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩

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
        (needs_tmem_scales = true →
          tile_n.val + (if tile_n.val > 128 then 12 else 8) ≤ res.2.val / res.1.val) ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_tmem_turns
  have hsc :
      (if needs_tmem_scales = true then
         if tile_n > 128#u32 then ok 12#u32 else ok 8#u32
       else ok 0#u32) ⦃ sc =>
        needs_tmem_scales = true → sc.val = if tile_n.val > 128 then 12 else 8 ⦄ := by
    cases needs_tmem_scales
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte]
      by_cases h128 : tile_n > 128#u32
      · simp only [h128, ↓reduceIte, WP.spec_ok]
        have h128v : tile_n.val > 128 := by scalar_tac
        intro _; simp only [h128v, ↓reduceIte]; rfl
      · simp only [h128, ↓reduceIte, WP.spec_ok]
        have h128v : ¬ (tile_n.val > 128) := by scalar_tac
        intro _; simp only [h128v, ↓reduceIte]; rfl
  apply WP.spec_bind hsc
  intro scale_cols hscale
  apply WP.spec_mono (derive_blackwell_tmem_turns_with_scales_spec tile_n scale_cols max_tmem_cols)
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok res =>
    obtain ⟨h1, h2, h3, h4, h5⟩ := hr
    exact ⟨h1, h2, h3, h4, fun hs => by rw [← hscale hs]; exact h5⟩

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

/-- `derive_gemv_splits` never panics, always returns a split-K power of two in
`{1, 2, 4, 8, 16}`, and returns `1` on any zero input parameter. -/
@[step]
theorem derive_gemv_splits_spec
    (m out_n k block_k block_n multiprocessors : Std.U32) (paired : Bool) :
    codegen.gemm.plan.derive_gemv_splits m out_n k block_k block_n multiprocessors paired ⦃ s =>
      1 ≤ s.val ∧ s.val ≤ 16 ∧
      (s.val = 1 ∨ s.val = 2 ∨ s.val = 4 ∨ s.val = 8 ∨ s.val = 16) ∧
      ((m.val = 0 ∨ out_n.val = 0 ∨ k.val = 0 ∨ block_k.val = 0 ∨
        block_n.val = 0 ∨ multiprocessors.val = 0) → s.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_gemv_splits
  by_cases hm : m = 0#u32
  · simp only [hm, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
  · simp only [hm, ↓reduceIte]
    by_cases hn : out_n = 0#u32
    · simp only [hn, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
    · simp only [hn, ↓reduceIte]
      by_cases hk : k = 0#u32
      · simp only [hk, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
      · simp only [hk, ↓reduceIte]
        by_cases hbk : block_k = 0#u32
        · simp only [hbk, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
        · simp only [hbk, ↓reduceIte]
          by_cases hbn : block_n = 0#u32
          · simp only [hbn, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
          · simp only [hbn, ↓reduceIte]
            by_cases hmp : multiprocessors = 0#u32
            · simp only [hmp, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, Or.inl rfl, fun _ => rfl⟩
            · simp only [hmp, ↓reduceIte]
              have hnz : ¬ (m.val = 0 ∨ out_n.val = 0 ∨ k.val = 0 ∨ block_k.val = 0 ∨
                  block_n.val = 0 ∨ multiprocessors.val = 0) := by
                have : m.val ≠ 0 := by scalar_tac
                have : out_n.val ≠ 0 := by scalar_tac
                have : k.val ≠ 0 := by scalar_tac
                have : block_k.val ≠ 0 := by scalar_tac
                have : block_n.val ≠ 0 := by scalar_tac
                have : multiprocessors.val ≠ 0 := by scalar_tac
                omega
              step as ⟨i, hi⟩
              step as ⟨i1, hi1⟩
              have hi1_fit : i1.val + 1 ≤ U32.max := by
                have hle : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
                have : out_n.val ≤ U32.max := by scalar_tac
                omega
              step as ⟨n_tiles, _⟩
              step as ⟨i2, hi2⟩
              step as ⟨i3, hi3⟩
              have hi3_fit : i3.val + 1 ≤ U32.max := by
                have hle : i3.val ≤ i2.val := by rw [hi3]; exact Nat.div_le_self _ _
                have : k.val ≤ U32.max := by scalar_tac
                omega
              step as ⟨k_steps, _⟩
              by_cases hks : k_steps < 2#u32
              · simp only [hks, ↓reduceIte, WP.spec_ok]
                exact ⟨by decide, by decide, Or.inl rfl, fun h => absurd h hnz⟩
              · simp only [hks, ↓reduceIte, lift, bind_ok]
                have hmul_u32 : ∀ (x y : U32),
                    (UScalar.cast .U64 x).val * (UScalar.cast .U64 y).val ≤ U64.max := by
                  intro x y
                  have h1 : (UScalar.cast .U64 x).val ≤ U32.max := by scalar_tac
                  have h2 : (UScalar.cast .U64 y).val ≤ U32.max := by scalar_tac
                  rw [U32.max_eq, U64.max_eq] at *
                  have := Nat.mul_le_mul h1 h2; omega
                have _ := hmul_u32 m n_tiles
                step as ⟨blocks, _⟩
                have ht_fit : (UScalar.cast .U64 multiprocessors).val * 4 ≤ U64.max := by
                  have h1 : (UScalar.cast .U64 multiprocessors).val ≤ U32.max := by scalar_tac
                  rw [U32.max_eq, U64.max_eq] at *; omega
                step as ⟨target, htgt⟩
                by_cases hge : blocks ≥ target
                · simp only [hge, ↓reduceIte, WP.spec_ok]
                  exact ⟨by decide, by decide, Or.inl rfl, fun h => absurd h hnz⟩
                · simp only [hge, ↓reduceIte]
                  have hmult : (if paired = true then ok 8#u64 else ok 4#u64) ⦃ _ => True ⦄ := by
                    cases paired <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  apply WP.spec_bind hmult
                  intro mult _
                  have _ := hmul_u32 m out_n
                  step as ⟨i9, _⟩
                  cases ho : U64.checked_mul i9 mult with
                  | none =>
                    simp only [WP.spec_ok]
                    exact ⟨by decide, by decide, Or.inl rfl, fun h => absurd h hnz⟩
                  | some v =>
                    dsimp only
                    have hml2 :
                        (if v ≥ 4#u64 then 16777216#u64 / v
                         else ok (UScalar.cast .U64 codegen.gemm.plan.GEMV_MAX_SPLITS)) ⦃ _ => True ⦄ := by
                      by_cases hv4 : v ≥ 4#u64
                      · simp only [hv4, ↓reduceIte]; have _ : v ≠ 0#u64 := by scalar_tac
                        step
                      · simp only [hv4, ↓reduceIte, WP.spec_ok]
                    apply WP.spec_bind hml2
                    intro max_by_l2 _
                    have hlim :
                        (if UScalar.cast .U64 k_steps < max_by_l2
                         then ok (UScalar.cast .U64 k_steps) else ok max_by_l2) ⦃ _ => True ⦄ := by
                      split_ifs <;> simp only [WP.spec_ok]
                    apply WP.spec_bind hlim
                    intro limit _
                    have ht2_fit : target.val * 2 ≤ U64.max := by
                      have h1 : (UScalar.cast .U64 multiprocessors).val ≤ U32.max := by scalar_tac
                      rw [U32.max_eq, U64.max_eq] at *; omega
                    have hchk : ∀ (cand : Option U64),
                        (match cand with
                         | none => ok false
                         | some v1 => do
                           let i11 ← target * 2#u64
                           if v1 ≤ i11 then ok true else ok false) ⦃ _ => True ⦄ := by
                      intro cand
                      cases cand with
                      | none => simp only [WP.spec_ok]
                      | some v1 =>
                        step as ⟨i11, _⟩
                        by_cases hle : v1 ≤ i11 <;> simp only [hle, ↓reduceIte, WP.spec_ok]
                    have htail4 :
                        (if limit ≥ 4#u64 then do
                           let b ← match U64.checked_mul blocks 4#u64 with
                             | none => ok false
                             | some v1 => do
                               let i11 ← target * 2#u64
                               if v1 ≤ i11 then ok true else ok false
                           if b = true then ok 4#u32
                           else if limit ≥ 2#u64 then ok 2#u32 else ok 1#u32
                         else if limit ≥ 2#u64 then ok 2#u32 else ok 1#u32) ⦃ s =>
                          1 ≤ s.val ∧ s.val ≤ 16 ∧
                          (s.val = 1 ∨ s.val = 2 ∨ s.val = 4 ∨ s.val = 8 ∨ s.val = 16) ∧
                          ((m.val = 0 ∨ out_n.val = 0 ∨ k.val = 0 ∨ block_k.val = 0 ∨
                            block_n.val = 0 ∨ multiprocessors.val = 0) → s.val = 1) ⦄ := by
                      by_cases hl4 : limit ≥ 4#u64
                      · simp only [hl4, ↓reduceIte]
                        apply WP.spec_bind (hchk (U64.checked_mul blocks 4#u64))
                        intro b _; cases b
                        · simp only [Bool.false_eq_true, ↓reduceIte]
                          by_cases hl2 : limit ≥ 2#u64
                          · simp only [hl2, ↓reduceIte, WP.spec_ok]
                            exact ⟨by decide, by decide, Or.inr (Or.inl rfl), fun h => absurd h hnz⟩
                          · simp only [hl2, ↓reduceIte, WP.spec_ok]
                            exact ⟨by decide, by decide, Or.inl rfl, fun h => absurd h hnz⟩
                        · simp only [↓reduceIte, WP.spec_ok]
                          exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inl rfl)), fun h => absurd h hnz⟩
                      · simp only [hl4, ↓reduceIte]
                        by_cases hl2 : limit ≥ 2#u64
                        · simp only [hl2, ↓reduceIte, WP.spec_ok]
                          exact ⟨by decide, by decide, Or.inr (Or.inl rfl), fun h => absurd h hnz⟩
                        · simp only [hl2, ↓reduceIte, WP.spec_ok]
                          exact ⟨by decide, by decide, Or.inl rfl, fun h => absurd h hnz⟩
                    have htail8 :
                        (if limit ≥ 8#u64 then do
                           let b ← match U64.checked_mul blocks 8#u64 with
                             | none => ok false
                             | some v1 => do
                               let i11 ← target * 2#u64
                               if v1 ≤ i11 then ok true else ok false
                           if b = true then ok 8#u32
                           else if limit ≥ 4#u64 then do
                             let b1 ← match U64.checked_mul blocks 4#u64 with
                               | none => ok false
                               | some v1 => do
                                 let i11 ← target * 2#u64
                                 if v1 ≤ i11 then ok true else ok false
                             if b1 = true then ok 4#u32
                             else if limit ≥ 2#u64 then ok 2#u32 else ok 1#u32
                           else if limit ≥ 2#u64 then ok 2#u32 else ok 1#u32
                         else if limit ≥ 4#u64 then do
                           let b1 ← match U64.checked_mul blocks 4#u64 with
                             | none => ok false
                             | some v1 => do
                               let i11 ← target * 2#u64
                               if v1 ≤ i11 then ok true else ok false
                           if b1 = true then ok 4#u32
                           else if limit ≥ 2#u64 then ok 2#u32 else ok 1#u32
                         else if limit ≥ 2#u64 then ok 2#u32 else ok 1#u32) ⦃ s =>
                          1 ≤ s.val ∧ s.val ≤ 16 ∧
                          (s.val = 1 ∨ s.val = 2 ∨ s.val = 4 ∨ s.val = 8 ∨ s.val = 16) ∧
                          ((m.val = 0 ∨ out_n.val = 0 ∨ k.val = 0 ∨ block_k.val = 0 ∨
                            block_n.val = 0 ∨ multiprocessors.val = 0) → s.val = 1) ⦄ := by
                      by_cases hl8 : limit ≥ 8#u64
                      · simp only [hl8, ↓reduceIte]
                        apply WP.spec_bind (hchk (U64.checked_mul blocks 8#u64))
                        intro b _; cases b
                        · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail4
                        · simp only [↓reduceIte, WP.spec_ok]
                          exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inr (Or.inl rfl))), fun h => absurd h hnz⟩
                      · simp only [hl8, ↓reduceIte]; exact htail4
                    by_cases hl16 : limit ≥ 16#u64
                    · simp only [hl16, ↓reduceIte]
                      apply WP.spec_bind (hchk (U64.checked_mul blocks 16#u64))
                      intro b _; cases b
                      · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail8
                      · simp only [↓reduceIte, WP.spec_ok]
                        exact ⟨by decide, by decide, Or.inr (Or.inr (Or.inr (Or.inr rfl))), fun h => absurd h hnz⟩
                    · simp only [hl16, ↓reduceIte]; exact htail8

/-- `derive_gemm_stage_budget_with_extra` never panics and certifies `stages ∈ [1, 6]` (`≥ 2` when
auto-derived), 1024-byte-aligned positive `stage_stride`, and exact `total = stride * stages + 1024 ≤ max_smem_bytes`. -/
@[step]
theorem derive_gemm_stage_budget_with_extra_spec
    (dtype : codegen.ir.MmaDType) (tile_m tile_n tile_k cta_group : Std.U32)
    (has_step_scales : Bool) (extra_stage_bytes max_smem_bytes requested_stages : Std.U32) :
    codegen.gemm.plan.derive_gemm_stage_budget_with_extra dtype tile_m tile_n tile_k cta_group
      has_step_scales extra_stage_bytes max_smem_bytes requested_stages ⦃ r =>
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
  unfold codegen.gemm.plan.derive_gemm_stage_budget_with_extra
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
                              rw [show lift (U32.checked_add v5 extra_stage_bytes) = ok (U32.checked_add v5 extra_stage_bytes) from rfl, bind_ok]
                              cases ha3 : U32.checked_add v5 extra_stage_bytes with
                              | none => simp only [WP.spec_ok]
                              | some v6 =>
                                dsimp only
                                apply WP.spec_bind (checked_align_up_spec v6 1024#u32)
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
                                  rw [show lift (U32.checked_add v7 extra_stage_bytes) = ok (U32.checked_add v7 extra_stage_bytes) from rfl, bind_ok]
                                  cases ha4 : U32.checked_add v7 extra_stage_bytes with
                                  | none => simp only [WP.spec_ok]
                                  | some v8 =>
                                    dsimp only
                                    apply WP.spec_bind (checked_align_up_spec v8 1024#u32)
                                    intro o ho
                                    exact htail o (by cases o with | none => trivial | some v => exact ho.2.2.2.2)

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
  exact derive_gemm_stage_budget_with_extra_spec dtype tile_m tile_n tile_k cta_group
    has_step_scales 0#u32 max_smem_bytes requested_stages

@[step]
private theorem check_gemm_dims_groups_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.check_gemm_dims_groups req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
        ((req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) → req.groups.val = 1) ∧
        ((req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 2 = 0) ⦄ := by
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
        have hrest_gkk : ∀ (gkk : codegen.gemm.plan.GemmKernelKind), gkk = req.kind →
            (if req.groups = 0#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.ZeroGroups)
            else do
              let b2 ← match gkk with
                | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false
                | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                | .LinearCe => ok true | .LinearCeMerge => ok true
              if b2 = true then
                if req.groups != 1#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.InvalidDimensions)
                else do
                  let b3 ← match req.gather_mode with
                    | .None => ok true | .GatheredRows => ok false | .GatheredSteps => ok false
                  if b3 = true then ok (core.result.Result.Ok ())
                  else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let b3 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                  | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
                  | .LinearCe => ok false | .LinearCeMerge => ok false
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
                ((req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
                  req.groups.val = 1) ⦄ := by
          intro gkk hgkk
          by_cases hg : req.groups = 0#u32
          · simp only [hg, ↓reduceIte, WP.spec_ok]
          · simp only [hg, ↓reduceIte]
            have hgk :
                (match gkk with
                 | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false
                 | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                 | .LinearCe => ok true | .LinearCeMerge => ok true) ⦃ b =>
                  b = true ↔ (req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) ⦄ := by
              cases h : gkk <;> simp [← hgkk, h]
            apply WP.spec_bind hgk
            intro b hb_single
            cases b
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hns : ¬ (req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) :=
                fun h => absurd (hb_single.mpr h) (by decide)
              have hpos : req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
                  ((req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
                    req.groups.val = 1) :=
                ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, fun h => absurd h hns⟩
              cases gkk <;>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte] <;>
                cases req.gather_mode <;>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
                exact hpos
            · simp only [↓reduceIte]
              cases hg1 : (req.groups != 1#u32)
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hge1 : req.groups = 1#u32 := by simpa using hg1
                cases req.gather_mode
                · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
                  exact ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                    fun _ => by rw [hge1]; rfl⟩
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte, WP.spec_ok]
        have hrest :
            (if req.groups = 0#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.ZeroGroups)
            else do
              let (gkk, b2) ←
                match req.kind with
                | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
                | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
                | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
                | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
                | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
                | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, true)
                | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, true)
              if b2 = true then
                if req.groups != 1#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.InvalidDimensions)
                else do
                  let b3 ← match req.gather_mode with
                    | .None => ok true | .GatheredRows => ok false | .GatheredSteps => ok false
                  if b3 = true then ok (core.result.Result.Ok ())
                  else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let b3 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                  | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
                  | .LinearCe => ok false | .LinearCeMerge => ok false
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
                ((req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
                  req.groups.val = 1) ⦄ := by
          by_cases hg : req.groups = 0#u32
          · simp only [hg, ↓reduceIte, WP.spec_ok]
          · simp only [hg, ↓reduceIte]
            have hgk :
                (match req.kind with
                 | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
                 | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
                 | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
                 | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
                 | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
                 | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, true)
                 | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, true)) ⦃ p =>
                  p.1 = req.kind ∧
                  (p.2 = true ↔ (req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge)) ⦄ := by
              cases req.kind <;> simp
            apply WP.spec_bind hgk
            rintro ⟨gkk, b⟩ ⟨_, hb_single⟩
            dsimp only at hb_single
            show (if b = true then _ else _) ⦃ _ ⦄
            cases b
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hns : ¬ (req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) :=
                fun h => absurd (hb_single.mpr h) (by decide)
              have hpos : req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
                  ((req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
                    req.groups.val = 1) :=
                ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, fun h => absurd h hns⟩
              cases gkk <;>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte] <;>
                cases req.gather_mode <;>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
                exact hpos
            · simp only [↓reduceIte]
              cases hg1 : (req.groups != 1#u32)
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hge1 : req.groups = 1#u32 := by simpa using hg1
                cases req.gather_mode
                · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
                  exact ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                    fun _ => by rw [hge1]; rfl⟩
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
          have htg :
              (match req.kind with
               | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
               | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
               | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
               | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
               | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
               | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
               | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
                p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .GroupedTgmm) ⦄ := by
            cases req.kind <;> simp
          apply WP.spec_bind htg
          rintro ⟨gkk, b1⟩ ⟨hgkk, hb1_tg⟩
          dsimp only at hgkk hb1_tg
          have hrk :
              (if b1 = true then ok req.m else ok req.k) ⦃ rk =>
                rk.val = match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val ⦄ := by
            cases b1
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (hb1_tg.mpr h) (by decide)
              cases hkk : req.kind <;> simp [hkk] at hntg ⊢
            · simp only [↓reduceIte, WP.spec_ok]
              have htg1 : req.kind = .GroupedTgmm := hb1_tg.mp rfl
              simp only [htg1]
          apply WP.spec_bind hrk
          intro red_k hrk_eq
          step as ⟨bk2, hbk2⟩
          cases bk2
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            have hk2 : red_k.val % 2 = 0 := by simpa [core.num.U32.is_multiple_of] using hbk2
            rw [hrk_eq] at hk2
            apply WP.spec_mono (hrest_gkk gkk hgkk)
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
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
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
        ((req.epilogue = .SwigluPacked ∨ req.epilogue = .GegluPacked) →
          req.n.val % 2 = 0 ∧ req.accumulate = false ∧
          req.kind ≠ .GroupedTgmm ∧ req.kind ≠ .LinearCe ∧ req.kind ≠ .LinearCeMerge) ∧
        (req.accumulate = true → req.output_dtype ≠ .MxFp8 ∧ req.output_dtype ≠ .NvFp4) ∧
        ((req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
          req.accumulate = false ∧ req.uses_clc = false ∧
          req.output_dtype = .F32 ∧ req.scale_mode = .None ∧
          req.dtype ≠ .NvFp4 ∧ req.dtype ≠ .MxFp4 ∧
          (req.kind = .LinearCeMerge → req.epilogue = .Plain)) ∧
        ((req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge) →
          req.uses_clc = false ∧ req.scale_mode ≠ .StepScales1x128) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_epilogue_and_acc
  have hgemv_chk : ∀ (gkk : codegen.gemm.plan.GemmKernelKind)
      (md : codegen.ir.MmaDType) (gsm : codegen.gemm.plan.GemmScaleMode)
      (god : codegen.gemm.plan.GemmOutputDType),
      gkk = req.kind → gsm = req.scale_mode →
      (do
        let b_g ← match gkk with
          | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
          | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
          | .LinearCe => ok false | .LinearCeMerge => ok false
        if b_g = true then do
          let b_dt ← match md with
            | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
            | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false | .MxFp4 => ok false
          if b_dt = true then do
            let b_sm ← match gsm with
              | .None => ok false | .StepScales1x128 => ok true
              | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
              | .WeightOnlyMxFp8 => ok false
            if b_sm = true then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let b_bq ← codegen.gemm.plan.GemmOutputDType.is_block_quant god
              if b_bq = true then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else if req.uses_clc = true then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else ok (core.result.Result.Ok ())
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Ok ())) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => (req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge) →
            req.uses_clc = false ∧ req.scale_mode ≠ .StepScales1x128 ⦄ := by
    intro gkk md gsm god hgkk hgsm
    cases hg : gkk
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, ↓reduceIte]
      cases md <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals
        cases hs : gsm <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          step as ⟨bbq, _⟩; cases bbq
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hclc : req.uses_clc
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; exact ⟨trivial, by rw [← hgsm, hs]; intro h; cases h⟩
            · simp only [↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, ↓reduceIte]
      cases md <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals
        cases hs : gsm <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          step as ⟨bbq, _⟩; cases bbq
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hclc : req.uses_clc
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; exact ⟨trivial, by rw [← hgsm, hs]; intro h; cases h⟩
            · simp only [↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
  have hgemv_pre : ∀ (gkk : codegen.gemm.plan.GemmKernelKind) (b_bq : Bool),
      gkk = req.kind →
      (do
        let b_g ← match gkk with
          | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
          | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
          | .LinearCe => ok false | .LinearCeMerge => ok false
        if b_g = true then do
          let b_dt ← match req.dtype with
            | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
            | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false | .MxFp4 => ok false
          if b_dt = true then do
            let b_sm ← match req.scale_mode with
              | .None => ok false | .StepScales1x128 => ok true
              | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
              | .WeightOnlyMxFp8 => ok false
            if b_sm = true then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else if b_bq = true then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else if req.uses_clc = true then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else ok (core.result.Result.Ok ())
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Ok ())) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => (req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge) →
            req.uses_clc = false ∧ req.scale_mode ≠ .StepScales1x128 ⦄ := by
    intro gkk b_bq hgkk
    cases hg : gkk
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, ↓reduceIte]
      cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals
        cases hs : req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          cases b_bq
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hclc : req.uses_clc
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; exact ⟨trivial, by intro h; cases h⟩
            · simp only [↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, ↓reduceIte]
      cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals
        cases hs : req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          cases b_bq
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hclc : req.uses_clc
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; exact ⟨trivial, by intro h; cases h⟩
            · simp only [↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
    · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; rw [← hgkk, hg]; simp
  have hlce_body : ∀ (gkk : codegen.gemm.plan.GemmKernelKind) (acc : Bool),
      gkk = req.kind → acc = req.accumulate → (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
      (if acc = true then
        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
      else if req.uses_clc = true then
        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
      else do
        let (god, b_f32) ← match req.output_dtype with
          | .F32 => ok (codegen.gemm.plan.GemmOutputDType.F32, true)
          | .Bf16 => ok (codegen.gemm.plan.GemmOutputDType.Bf16, false)
          | .F16 => ok (codegen.gemm.plan.GemmOutputDType.F16, false)
          | .F8E4M3 => ok (codegen.gemm.plan.GemmOutputDType.F8E4M3, false)
          | .MxFp8 => ok (codegen.gemm.plan.GemmOutputDType.MxFp8, false)
          | .NvFp4 => ok (codegen.gemm.plan.GemmOutputDType.NvFp4, false)
        if b_f32 = true then do
          let (ge, b_ep) ← match req.epilogue with
            | .Plain => ok (codegen.gemm.plan.GemmEpilogue.Plain, true)
            | .Bias => ok (codegen.gemm.plan.GemmEpilogue.Bias, true)
            | .ResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.ResidualAdd, false)
            | .BiasResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.BiasResidualAdd, false)
            | .Silu => ok (codegen.gemm.plan.GemmEpilogue.Silu, false)
            | .Gelu => ok (codegen.gemm.plan.GemmEpilogue.Gelu, false)
            | .ReluSq => ok (codegen.gemm.plan.GemmEpilogue.ReluSq, false)
            | .SwigluPacked => ok (codegen.gemm.plan.GemmEpilogue.SwigluPacked, false)
            | .GegluPacked => ok (codegen.gemm.plan.GemmEpilogue.GegluPacked, false)
          if b_ep = true then do
            let (gsm, b_sm) ← match req.scale_mode with
              | .None => ok (codegen.gemm.plan.GemmScaleMode.None, true)
              | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
              | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
              | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
              | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
            if b_sm = true then do
              let (md, b_dt) ← match req.dtype with
                | .Bf16 => ok (codegen.ir.MmaDType.Bf16, true)
                | .F16 => ok (codegen.ir.MmaDType.F16, true)
                | .Tf32 => ok (codegen.ir.MmaDType.Tf32, true)
                | .F8E4M3 => ok (codegen.ir.MmaDType.F8E4M3, false)
                | .F8E5M2 => ok (codegen.ir.MmaDType.F8E5M2, false)
                | .NvFp4 => ok (codegen.ir.MmaDType.NvFp4, false)
                | .MxFp4 => ok (codegen.ir.MmaDType.MxFp4, false)
              if b_dt = true then do
                let b9 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                  | .LinearCe => ok false | .LinearCeMerge => ok true
                if b9 = true then do
                  let b10 ← match ge with
                    | .Plain => ok true | .Bias => ok false | .ResidualAdd => ok false
                    | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
                    | .ReluSq => ok false | .SwigluPacked => ok false | .GegluPacked => ok false
                  if b10 = true then do
                    let b11 ← match gkk with
                      | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                      | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
                      | .LinearCe => ok false | .LinearCeMerge => ok false
                    if b11 = true then do
                      let b12 ← match md with
                        | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
                        | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false | .MxFp4 => ok false
                      if b12 = true then do
                        let b13 ← match gsm with
                          | .None => ok false | .StepScales1x128 => ok true
                          | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
                          | .WeightOnlyMxFp8 => ok false
                        if b13 = true then
                          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                        else do
                          let b14 ← codegen.gemm.plan.GemmOutputDType.is_block_quant god
                          if b14 = true then
                            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                          else if req.uses_clc = true then
                            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                          else ok (core.result.Result.Ok ())
                      else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                    else ok (core.result.Result.Ok ())
                  else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                else do
                  let b10 ← match gkk with
                    | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                    | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
                    | .LinearCe => ok false | .LinearCeMerge => ok false
                  if b10 = true then do
                    let b11 ← match md with
                      | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
                      | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false | .MxFp4 => ok false
                    if b11 = true then do
                      let b12 ← match gsm with
                        | .None => ok false | .StepScales1x128 => ok true
                        | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
                        | .WeightOnlyMxFp8 => ok false
                      if b12 = true then
                        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                      else do
                        let b13 ← codegen.gemm.plan.GemmOutputDType.is_block_quant god
                        if b13 = true then
                          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                        else if req.uses_clc = true then
                          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                        else ok (core.result.Result.Ok ())
                    else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else ok (core.result.Result.Ok ())
              else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ =>
          req.accumulate = false ∧ req.uses_clc = false ∧
          req.output_dtype = .F32 ∧ req.scale_mode = .None ∧
          req.dtype ≠ .NvFp4 ∧ req.dtype ≠ .MxFp4 ∧
          (req.kind = .LinearCeMerge → req.epilogue = .Plain) ∧
          ((req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge) →
            req.uses_clc = false ∧ req.scale_mode ≠ .StepScales1x128) ⦄ := by
    intro gkk acc hgkk hacc_eq hlce
    cases acc
    · rw [ite_eq_right Bool.false_ne_true]
      cases hclc : req.uses_clc
      · rw [ite_eq_right Bool.false_ne_true]
        have hgod :
            (match req.output_dtype with
             | .F32 => ok (codegen.gemm.plan.GemmOutputDType.F32, true)
             | .Bf16 => ok (codegen.gemm.plan.GemmOutputDType.Bf16, false)
             | .F16 => ok (codegen.gemm.plan.GemmOutputDType.F16, false)
             | .F8E4M3 => ok (codegen.gemm.plan.GemmOutputDType.F8E4M3, false)
             | .MxFp8 => ok (codegen.gemm.plan.GemmOutputDType.MxFp8, false)
             | .NvFp4 => ok (codegen.gemm.plan.GemmOutputDType.NvFp4, false)) ⦃ p =>
              p.2 = true → req.output_dtype = .F32 ⦄ := by
          cases req.output_dtype <;> simp
        apply WP.spec_bind hgod
        rintro ⟨god, b_f32⟩ hb_f32
        dsimp only at hb_f32
        show (if b_f32 = true then _ else _) ⦃ _ ⦄
        cases b_f32
        · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
        · rw [ite_eq_left rfl]
          have hf32 : req.output_dtype = .F32 := hb_f32 rfl
          have hep :
              (match req.epilogue with
               | .Plain => ok (codegen.gemm.plan.GemmEpilogue.Plain, true)
               | .Bias => ok (codegen.gemm.plan.GemmEpilogue.Bias, true)
               | .ResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.ResidualAdd, false)
               | .BiasResidualAdd => ok (codegen.gemm.plan.GemmEpilogue.BiasResidualAdd, false)
               | .Silu => ok (codegen.gemm.plan.GemmEpilogue.Silu, false)
               | .Gelu => ok (codegen.gemm.plan.GemmEpilogue.Gelu, false)
               | .ReluSq => ok (codegen.gemm.plan.GemmEpilogue.ReluSq, false)
               | .SwigluPacked => ok (codegen.gemm.plan.GemmEpilogue.SwigluPacked, false)
               | .GegluPacked => ok (codegen.gemm.plan.GemmEpilogue.GegluPacked, false)) ⦃ p =>
                p.1 = req.epilogue ⦄ := by
            cases req.epilogue <;> simp
          apply WP.spec_bind hep
          rintro ⟨ge, b_ep⟩ hge
          dsimp only at hge
          show (if b_ep = true then _ else _) ⦃ _ ⦄
          cases b_ep
          · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
          · rw [ite_eq_left rfl]
            have hsm :
                (match req.scale_mode with
                 | .None => ok (codegen.gemm.plan.GemmScaleMode.None, true)
                 | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
                 | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
                 | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
                 | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ p =>
                  p.2 = true → req.scale_mode = .None ⦄ := by
              cases req.scale_mode <;> simp
            apply WP.spec_bind hsm
            rintro ⟨gsm, b_sm⟩ hb_sm
            dsimp only at hb_sm
            show (if b_sm = true then _ else _) ⦃ _ ⦄
            cases b_sm
            · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
            · rw [ite_eq_left rfl]
              have hnone : req.scale_mode = .None := hb_sm rfl
              have hdt :
                  (match req.dtype with
                   | .Bf16 => ok (codegen.ir.MmaDType.Bf16, true)
                   | .F16 => ok (codegen.ir.MmaDType.F16, true)
                   | .Tf32 => ok (codegen.ir.MmaDType.Tf32, true)
                   | .F8E4M3 => ok (codegen.ir.MmaDType.F8E4M3, false)
                   | .F8E5M2 => ok (codegen.ir.MmaDType.F8E5M2, false)
                   | .NvFp4 => ok (codegen.ir.MmaDType.NvFp4, false)
                   | .MxFp4 => ok (codegen.ir.MmaDType.MxFp4, false)) ⦃ p =>
                    p.2 = true → req.dtype ≠ .NvFp4 ∧ req.dtype ≠ .MxFp4 ⦄ := by
                cases req.dtype <;> simp
              apply WP.spec_bind hdt
              rintro ⟨md, b_dt⟩ hdt_ok
              dsimp only at hdt_ok
              show (if b_dt = true then _ else _) ⦃ _ ⦄
              cases b_dt
              · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
              · rw [ite_eq_left rfl]
                obtain ⟨hnv, hmx⟩ := hdt_ok rfl
                have hbg :
                    (match gkk with
                     | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                     | .SplitKGemv => ok true | .SplitKGemvMerge => ok true
                     | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ x => x = false ⦄ := by
                  rcases hlce with h1 | h1 <;> (rw [hgkk, h1]; simp only [WP.spec_ok])
                have hb9 :
                    (match gkk with
                     | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                     | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                     | .LinearCe => ok false | .LinearCeMerge => ok true) ⦃ x =>
                      x = true ↔ req.kind = .LinearCeMerge ⦄ := by
                  cases hg : gkk <;> simp [← hgkk, hg]
                apply WP.spec_bind hb9
                intro b9 hb9_iff
                cases b9
                · rw [ite_eq_right Bool.false_ne_true]
                  have hnlcm : req.kind ≠ .LinearCeMerge := fun h => absurd (hb9_iff.mpr h) (by decide)
                  apply WP.spec_bind hbg
                  intro b10 hb10f
                  rw [hb10f, ite_eq_right Bool.false_ne_true, WP.spec_ok]
                  exact ⟨hacc_eq.symm, rfl, hf32, hnone, hnv, hmx, fun h => absurd h hnlcm, fun _ => ⟨rfl, by rw [hnone]; intro h; cases h⟩⟩
                · rw [ite_eq_left rfl]
                  have hb10 :
                      (match ge with
                       | .Plain => ok true | .Bias => ok false | .ResidualAdd => ok false
                       | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
                       | .ReluSq => ok false | .SwigluPacked => ok false | .GegluPacked => ok false) ⦃ x =>
                        x = true → req.epilogue = .Plain ⦄ := by
                    cases hge_c : ge <;> simp [← hge, hge_c]
                  apply WP.spec_bind hb10
                  intro b10 hb10_p
                  cases b10
                  · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
                  · rw [ite_eq_left rfl]
                    have hpl : req.epilogue = .Plain := hb10_p rfl
                    apply WP.spec_bind hbg
                    intro b11 hb11f
                    rw [hb11f, ite_eq_right Bool.false_ne_true, WP.spec_ok]
                    exact ⟨hacc_eq.symm, rfl, hf32, hnone, hnv, hmx, fun _ => hpl, fun _ => ⟨rfl, by rw [hnone]; intro h; cases h⟩⟩
      · rw [ite_eq_left rfl, WP.spec_ok]; trivial
    · rw [ite_eq_left rfl, WP.spec_ok]; trivial
  step as ⟨bg, hbg⟩
  cases bg
  · rw [ite_eq_right Bool.false_ne_true]
    have hng : ¬ (req.epilogue = .SwigluPacked ∨ req.epilogue = .GegluPacked) :=
      fun h => absurd (hbg.mpr h) (by decide)
    cases hacc : req.accumulate
    · rw [ite_eq_right Bool.false_ne_true]
      have hgk :
          (match req.kind with
           | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
           | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
           | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
           | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
           | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
           | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, true)
           | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, true)) ⦃ p =>
            p.1 = req.kind ∧ (p.2 = true ↔ (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge)) ⦄ := by
        cases req.kind <;> simp
      apply WP.spec_bind hgk
      rintro ⟨gkk, b1⟩ ⟨hgkk, hb1⟩
      dsimp only at hgkk hb1
      show (if b1 = true then _ else _) ⦃ _ ⦄
      cases b1
      · rw [ite_eq_right Bool.false_ne_true]
        have hnlce : ¬ (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) :=
          fun h => absurd (hb1.mpr h) (by decide)
        have hb_lm :
            (match gkk with
             | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
             | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
             | .LinearCe => ok false | .LinearCeMerge => ok true) ⦃ x => x = false ⦄ := by
          cases hg : gkk <;> simp
          rw [← hgkk, hg] at hnlce; exact absurd (Or.inr rfl) hnlce
        apply WP.spec_bind hb_lm; intro b_lm hblmf
        rw [hblmf, ite_eq_right Bool.false_ne_true]
        apply WP.spec_mono (hgemv_chk gkk req.dtype req.scale_mode req.output_dtype hgkk rfl)
        intro r hr; cases r with | Err _ => trivial | Ok _ =>
          exact ⟨fun h => absurd h hng, (fun h => by cases h), fun h => absurd h hnlce, hr⟩
      · rw [ite_eq_left rfl]
        apply WP.spec_mono (hlce_body gkk false hgkk hacc.symm (hb1.mp rfl))
        intro r hr; cases r with | Err _ => trivial | Ok _ =>
          exact ⟨fun h => absurd h hng, (fun h => by cases h),
            fun _ => ⟨rfl, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1⟩,
            hr.2.2.2.2.2.2.2⟩
    · rw [ite_eq_left rfl]
      step as ⟨bbq, hbbq⟩
      cases bbq
      · rw [ite_eq_right Bool.false_ne_true]
        have hnbq : req.output_dtype ≠ .MxFp8 ∧ req.output_dtype ≠ .NvFp4 :=
          ⟨fun h => Bool.false_ne_true (hbbq.mpr (Or.inl h)),
           fun h => Bool.false_ne_true (hbbq.mpr (Or.inr h))⟩
        have hgk :
            (match req.kind with
             | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
             | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
             | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
             | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
             | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
             | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, true)
             | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, true)) ⦃ p =>
              p.1 = req.kind ∧ (p.2 = true ↔ (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge)) ⦄ := by
          cases req.kind <;> simp
        apply WP.spec_bind hgk
        rintro ⟨gkk, b2⟩ ⟨hgkk, hb2⟩
        dsimp only at hgkk hb2
        show (if b2 = true then _ else _) ⦃ _ ⦄
        cases b2
        · rw [ite_eq_right Bool.false_ne_true]
          have hnlce : ¬ (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) :=
            fun h => absurd (hb2.mpr h) (by decide)
          have hb_lm :
              (match gkk with
               | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok false | .LinearCeMerge => ok true) ⦃ x => x = false ⦄ := by
            cases hg : gkk <;> simp
            rw [← hgkk, hg] at hnlce; exact absurd (Or.inr rfl) hnlce
          apply WP.spec_bind hb_lm; intro b_lm hblmf
          rw [hblmf, ite_eq_right Bool.false_ne_true]
          apply WP.spec_mono (hgemv_pre gkk false hgkk)
          intro r hr; cases r with | Err _ => trivial | Ok _ =>
            exact ⟨fun h => absurd h hng, hnbq.1, hnbq.2, fun h => absurd h hnlce, hr⟩
        · rw [ite_eq_left rfl]
          apply WP.spec_mono (hlce_body gkk true hgkk hacc.symm (hb2.mp rfl))
          intro r hr; cases r with | Err _ => trivial | Ok _ =>
            exact ⟨fun h => absurd h hng, hnbq.1, hnbq.2,
              fun _ => ⟨by rw [← hacc]; exact hr.1, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1⟩,
              hr.2.2.2.2.2.2.2⟩
      · rw [ite_eq_left rfl, WP.spec_ok]; trivial
  · rw [ite_eq_left rfl]
    step as ⟨bn2, hbn2⟩
    cases bn2
    · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
    · rw [ite_eq_left rfl]
      have hn2 : req.n.val % 2 = 0 := by simpa [core.num.U32.is_multiple_of] using hbn2
      cases hacc : req.accumulate
      · rw [ite_eq_right Bool.false_ne_true]
        have hgk :
            (match req.kind with
             | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
             | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
             | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
             | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
             | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
             | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, true)
             | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, true)) ⦃ p =>
              p.1 = req.kind ∧
              (p.2 = true ↔ (req.kind = .GroupedTgmm ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge)) ⦄ := by
          cases req.kind <;> simp
        apply WP.spec_bind hgk
        rintro ⟨gkk, b2⟩ ⟨hgkk, hb2⟩
        dsimp only at hgkk hb2
        show (if b2 = true then _ else _) ⦃ _ ⦄
        cases b2
        · rw [ite_eq_right Bool.false_ne_true]
          have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (hb2.mpr (Or.inl h)) (by decide)
          have hnl1 : req.kind ≠ .LinearCe := fun h => absurd (hb2.mpr (Or.inr (Or.inl h))) (by decide)
          have hnl2 : req.kind ≠ .LinearCeMerge := fun h => absurd (hb2.mpr (Or.inr (Or.inr h))) (by decide)
          have hnlce : ¬ (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) :=
            fun h => h.elim hnl1 hnl2
          rw [ite_eq_right Bool.false_ne_true]
          have hb3 :
              (match gkk with
               | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok true | .LinearCeMerge => ok true) ⦃ x => x = false ⦄ := by
            cases hg : gkk <;> simp
            · rw [← hgkk, hg] at hnl1; exact absurd rfl hnl1
            · rw [← hgkk, hg] at hnl2; exact absurd rfl hnl2
          apply WP.spec_bind hb3
          intro b3 hb3f
          rw [hb3f, ite_eq_right Bool.false_ne_true]
          have hb_lm :
              (match gkk with
               | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok false | .LinearCeMerge => ok true) ⦃ x => x = false ⦄ := by
            cases hg : gkk <;> simp
            rw [← hgkk, hg] at hnl2; exact absurd rfl hnl2
          apply WP.spec_bind hb_lm; intro b_lm hblmf
          rw [hblmf, ite_eq_right Bool.false_ne_true]
          apply WP.spec_mono (hgemv_chk gkk req.dtype req.scale_mode req.output_dtype hgkk rfl)
          intro r hr; cases r with | Err _ => trivial | Ok _ =>
            exact ⟨fun _ => ⟨hn2, rfl, hntg, hnl1, hnl2⟩, (fun h => by cases h),
              fun h => absurd h hnlce, hr⟩
        · rw [ite_eq_left rfl, WP.spec_ok]; trivial
      · rw [ite_eq_left rfl, WP.spec_ok]; trivial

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
        (req.scale_mode = .BlockScaledMxFp8 →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 32 = 0) ∧
        (req.scale_mode = .BlockScaledNvFp4 →
          (req.kind = .SplitKGemv → req.k.val % 16 = 0) ∧
          (req.kind ≠ .SplitKGemv →
            (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 64 = 0)) ∧
        (req.scale_mode = .WeightOnlyMxFp8 →
          (req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm) ∧ req.k.val % 32 = 0) ∧
        (req.kind = .SplitKGemvMerge → req.scale_mode = .None) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_scale_mode
  have hgk0 :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, true)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .SplitKGemvMerge) ⦄ := by
    cases req.kind <;> simp
  apply WP.spec_bind hgk0
  rintro ⟨gkk, b⟩ ⟨hgkk, hb_merge⟩
  dsimp only at hgkk hb_merge
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hnmerge : req.kind ≠ .SplitKGemvMerge := fun h => absurd (hb_merge.mpr h) (by decide)
    have hgk1 :
        (match gkk with
         | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
         | .SplitKGemv => ok true | .SplitKGemvMerge => ok false
         | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ b1 =>
          b1 = true ↔ req.kind = .SplitKGemv ⦄ := by
      cases hg : gkk <;> simp [← hgkk, hg]
    apply WP.spec_bind hgk1
    intro b1 hb1_gemv
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hngemv : req.kind ≠ .SplitKGemv := fun h => absurd (hb1_gemv.mpr h) (by decide)
      cases hsm : req.scale_mode with
      | None => simp only [WP.spec_ok]; exact ⟨by simp, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
      | StepScales1x128 =>
        cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          step as ⟨b3, hb3⟩; cases b3
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
            have hk128 : req.k.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb3
            exact ⟨hk128, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
      | BlockScaledMxFp8 =>
        cases family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          all_goals
            have htg4 :
                (match gkk with
                 | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                 | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                 | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ b4 =>
                  b4 = true ↔ req.kind = .GroupedTgmm ⦄ := by
              cases hg : gkk <;> simp [← hgkk, hg]
            apply WP.spec_bind htg4; intro b4 hb4_tg
            have hrk : (if b4 = true then ok req.m else ok req.k) ⦃ rk =>
                rk.val = match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val ⦄ := by
              cases b4
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (hb4_tg.mpr h) (by decide)
                cases hkk : req.kind <;> simp [hkk] at hntg ⊢
              · simp only [↓reduceIte, WP.spec_ok]
                have htg1 : req.kind = .GroupedTgmm := hb4_tg.mp rfl
                simp only [htg1]
            apply WP.spec_bind hrk; intro red_k hrk_eq
            step as ⟨b5, hb5⟩; cases b5
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
              have hk32 : red_k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb5
              rw [hrk_eq] at hk32
              exact ⟨by simp, hk32, by simp, by simp, fun h => absurd h hnmerge⟩
      | BlockScaledNvFp4 =>
        cases family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          step as ⟨b3, _⟩; cases b3
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            have htg4 :
                (match gkk with
                 | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                 | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                 | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ b4 =>
                  b4 = true ↔ req.kind = .GroupedTgmm ⦄ := by
              cases hg : gkk <;> simp [← hgkk, hg]
            apply WP.spec_bind htg4; intro b4 hb4_tg
            have hrk : (if b4 = true then ok req.m else ok req.k) ⦃ rk =>
                rk.val = match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val ⦄ := by
              cases b4
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (hb4_tg.mpr h) (by decide)
                cases hkk : req.kind <;> simp [hkk] at hntg ⊢
              · simp only [↓reduceIte, WP.spec_ok]
                have htg1 : req.kind = .GroupedTgmm := hb4_tg.mp rfl
                simp only [htg1]
            apply WP.spec_bind hrk; intro red_k hrk_eq
            step as ⟨b5, hb5⟩; cases b5
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
              have hk64 : red_k.val % 64 = 0 := by simpa [core.num.U32.is_multiple_of] using hb5
              rw [hrk_eq] at hk64
              exact ⟨by simp, by simp, fun h => absurd h hngemv, fun _ => hk64, by simp, fun h => absurd h hnmerge⟩
      | WeightOnlyMxFp8 =>
        have hgm2 :
            (match gkk with
             | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
             | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
             | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ b2 =>
              b2 = true ↔ req.kind = .GroupedGmm ⦄ := by
          cases hg : gkk <;> simp [← hgkk, hg]
        apply WP.spec_bind hgm2; intro b2 hb2_gm
        cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          have hgm : req.kind = .GroupedGmm := hb2_gm.mp rfl
          cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          all_goals
            step as ⟨b4, hb4⟩; cases b4
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
              have hk32 : req.k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb4
              exact ⟨by simp, by simp, by simp, Or.inr hgm, hk32, fun h => absurd h hnmerge⟩
    · simp only [↓reduceIte]
      have hgemv : req.kind = .SplitKGemv := hb1_gemv.mp rfl
      have hntg_g : req.kind ≠ .GroupedTgmm := by rw [hgemv]; intro h; cases h
      cases hsm : req.scale_mode with
      | None => simp only [WP.spec_ok]; exact ⟨by simp, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
      | StepScales1x128 => simp only [WP.spec_ok]
      | BlockScaledMxFp8 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk32 : req.k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by rw [hgemv]; exact hk32, by simp, by simp, fun h => absurd h hnmerge⟩
      | BlockScaledNvFp4 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk16 : req.k.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by simp, fun _ => hk16, fun h => absurd hgemv h, by simp, fun h => absurd h hnmerge⟩
      | WeightOnlyMxFp8 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk32 : req.k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by simp, by simp, Or.inl hgemv, hk32, fun h => absurd h hnmerge⟩
  · simp only [↓reduceIte]
    cases hsm : req.scale_mode with
    | None => simp only [bind_ok, ↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp, by simp, by simp, fun _ => trivial⟩
    | StepScales1x128 | BlockScaledMxFp8 | BlockScaledNvFp4 | WeightOnlyMxFp8 =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem check_gemm_grouped_caps_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.check_gemm_grouped_caps req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
          req.scale_mode ≠ .StepScales1x128 ∧ req.persistent = true ∧ req.uses_clc = false ∧
          (req.kind = .GroupedTgmm → req.epilogue = .Plain) ⦄ := by
  unfold codegen.gemm.plan.check_gemm_grouped_caps
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, true)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm)) ⦄ := by
    cases req.kind <;> simp
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ ⟨hgkk, hb_grp⟩
  dsimp only at hgkk hb_grp
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    intro h; exact absurd (hb_grp.mpr h) (by decide)
  · simp only [↓reduceIte]
    have hsm :
        (match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ p =>
          p.1 = req.scale_mode ∧ (p.2 = true ↔ req.scale_mode = .StepScales1x128) ⦄ := by
      cases req.scale_mode <;> simp
    apply WP.spec_bind hsm
    rintro ⟨gsm, b1⟩ ⟨_, hb1_ss⟩
    dsimp only at hb1_ss
    show (if b1 = true then _ else _) ⦃ _ ⦄
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hnss : req.scale_mode ≠ .StepScales1x128 := fun h => absurd (hb1_ss.mpr h) (by decide)
      step as ⟨b2, _⟩
      cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases hp : req.persistent
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          cases hclc : req.uses_clc
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hg : gkk <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · exact fun _ => ⟨hnss, trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
            · exact fun _ => ⟨hnss, trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
            · cases hep : req.epilogue <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              cases gsm <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · exact fun _ => ⟨hnss, trivial, trivial, fun _ => trivial⟩
              all_goals
                cases req.gather_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                exact fun _ => ⟨hnss, trivial, trivial, fun _ => trivial⟩
            · exact fun _ => ⟨hnss, trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
            · exact fun _ => ⟨hnss, trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
            · exact fun _ => ⟨hnss, trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
            · exact fun _ => ⟨hnss, trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
          · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]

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
    step as ⟨o, _⟩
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
    step as ⟨is_swiglu, _⟩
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
CLC, FP8/FP4 output, SwiGLU/GeGLU, LinearCe, SplitKGemv, grouped, accumulate, and scale-mode
alignment invariant. -/
@[step]
theorem validate_gemm_epilogue_and_scales_sound
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.validate_gemm_epilogue_and_scales req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧ req.groups.val > 0 ∧
        ((req.kind = .Dense ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
          req.groups.val = 1) ∧
        (req.uses_pdl = true → facts.supports_pdl = true) ∧
        (req.uses_clc = true → facts.supports_clc = true) ∧
        ((req.output_dtype = .F8E4M3 ∨ req.output_dtype = .MxFp8) → facts.supports_fp8 = true) ∧
        (req.output_dtype = .NvFp4 → facts.supports_fp4 = true) ∧
        ((req.epilogue = .SwigluPacked ∨ req.epilogue = .GegluPacked) →
          req.n.val % 2 = 0 ∧ req.accumulate = false ∧
          req.kind ≠ .GroupedTgmm ∧ req.kind ≠ .LinearCe ∧ req.kind ≠ .LinearCeMerge) ∧
        (req.accumulate = true → req.output_dtype ≠ .MxFp8 ∧ req.output_dtype ≠ .NvFp4) ∧
        (req.scale_mode = .StepScales1x128 → req.k.val % 128 = 0) ∧
        (req.scale_mode = .BlockScaledMxFp8 →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 32 = 0) ∧
        (req.scale_mode = .BlockScaledNvFp4 →
          (req.kind = .SplitKGemv → req.k.val % 16 = 0) ∧
          (req.kind ≠ .SplitKGemv →
            (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 64 = 0)) ∧
        (req.scale_mode = .WeightOnlyMxFp8 →
          (req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm) ∧ req.k.val % 32 = 0) ∧
        ((req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 2 = 0) ∧
        ((req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
          req.scale_mode ≠ .StepScales1x128 ∧ req.persistent = true ∧ req.uses_clc = false ∧
          (req.kind = .GroupedTgmm → req.epilogue = .Plain)) ∧
        ((req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
          req.accumulate = false ∧ req.uses_clc = false ∧
          req.output_dtype = .F32 ∧ req.scale_mode = .None ∧
          req.dtype ≠ .NvFp4 ∧ req.dtype ≠ .MxFp4 ∧
          (req.kind = .LinearCeMerge → req.epilogue = .Plain)) ∧
        ((req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge) →
          req.uses_clc = false ∧ req.scale_mode ≠ .StepScales1x128 ∧
          (req.kind = .SplitKGemvMerge → req.scale_mode = .None)) ⦄ := by
  unfold codegen.gemm.plan.validate_gemm_epilogue_and_scales
  step as ⟨r0, hr0⟩
  cases r0 with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [try_branch_ok, bind_ok]
    step as ⟨r1, hr1⟩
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
            step as ⟨bg, _⟩
            have hoc : (if bg = true then req.n / 2#u32 else ok req.n) ⦃ _ => True ⦄ := by
              cases bg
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
                  hr2.1, hr2.2, hr3.1, hr3.2, hr4.1, hr4.2.1, hr6.1, hr6.2.1, hr6.2.2.1, hr6.2.2.2.1,
                  hr0.2.2.2.2.2, hr1, hr4.2.2.1,
                  fun h => ⟨(hr4.2.2.2 h).1, (hr4.2.2.2 h).2, hr6.2.2.2.2⟩⟩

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
    step as ⟨o, _⟩
    cases o with
    | none => simp only [WP.spec_ok]; exact ⟨by simp, by simp⟩
    | some v =>
      step as ⟨bfp4, hfp4⟩
      cases bfp4
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_mono (hpick v); intro _ _
        exact ⟨by simp, fun hd => absurd (hfp4.mpr hd) (by decide)⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp⟩

private def swizzleRankNat : codegen.ir.SwizzleMode → ℕ
  | .None => 0
  | .B32 => 1
  | .B64 => 2
  | .B128 => 3

@[step]
private theorem swizzle_rank_spec (s : codegen.ir.SwizzleMode) :
    codegen.gemm.plan.swizzle_rank s ⦃ r => r.val = swizzleRankNat s ⦄ := by
  cases s <;> simp [codegen.gemm.plan.swizzle_rank, swizzleRankNat]

@[step]
private theorem min_swizzle_mode_spec (a b : codegen.ir.SwizzleMode) :
    codegen.gemm.plan.min_swizzle_mode a b ⦃ r =>
      swizzleRankNat r ≤ swizzleRankNat a ∧ swizzleRankNat r ≤ swizzleRankNat b ⦄ := by
  unfold codegen.gemm.plan.min_swizzle_mode
  step as ⟨ra, hra⟩
  step as ⟨rb, hrb⟩
  by_cases hle : ra ≤ rb
  · simp only [hle, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.le_refl _, by scalar_tac⟩
  · simp only [hle, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, Nat.le_refl _⟩

/-- `Tcgen05Rings64` half-tile divisibility invariant for `derive_tcgen05_halves_swizzle`. -/
def HalvesSwizzleOk (dt : codegen.ir.MmaDType) (extent : ℕ) (sw : codegen.ir.SwizzleMode) : Prop :=
  let hb := gemmTileBytesNat dt (extent / 2)
  (sw = .B128 → hb ≥ 128 ∧ hb % 128 = 0) ∧
  (sw = .B64 → hb ≥ 64 ∧ hb % 64 = 0) ∧
  (sw = .B32 → hb ≥ 32 ∧ hb % 32 = 0)

/-- `derive_tcgen05_halves_swizzle` never panics and guarantees that any returned swizzle
(`B32`/`B64`/`B128`) divides the ceiling byte size of `extent / 2`. -/
@[step]
theorem derive_tcgen05_halves_swizzle_spec
    (dtype : codegen.ir.MmaDType) (extent : Std.U32) :
    codegen.gemm.plan.derive_tcgen05_halves_swizzle dtype extent ⦃ sw =>
      HalvesSwizzleOk dtype extent.val sw ⦄ := by
  unfold codegen.gemm.plan.derive_tcgen05_halves_swizzle
  step as ⟨half, hhalf⟩
  step as ⟨o, ho⟩
  cases o with
  | none =>
    simp only [WP.spec_ok, HalvesSwizzleOk]
    exact ⟨(fun h => by cases h), (fun h => by cases h), (fun h => by cases h)⟩
  | some v =>
    dsimp only at ho
    have hv_eq : v.val = gemmTileBytesNat dtype (extent.val / 2) := by rw [ho, hhalf]
    have h32 :
        (if v ≥ 32#u32 then do
           let b ← core.num.U32.is_multiple_of v 32#u32
           if b = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
         else ok codegen.ir.SwizzleMode.None) ⦃ sw => HalvesSwizzleOk dtype extent.val sw ⦄ := by
      by_cases h : v ≥ 32#u32
      · simp only [h, ↓reduceIte]
        step as ⟨b, hb⟩; cases b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, HalvesSwizzleOk]
          exact ⟨(fun h => by cases h), (fun h => by cases h), (fun h => by cases h)⟩
        · simp only [↓reduceIte, WP.spec_ok, HalvesSwizzleOk]
          have hm : v.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
          exact ⟨(fun h => by cases h), (fun h => by cases h), fun _ => ⟨by rw [← hv_eq]; scalar_tac, by rw [← hv_eq]; exact hm⟩⟩
      · simp only [h, ↓reduceIte, WP.spec_ok, HalvesSwizzleOk]
        exact ⟨(fun h => by cases h), (fun h => by cases h), (fun h => by cases h)⟩
    have h64 :
        (if v ≥ 64#u32 then do
           let b ← core.num.U32.is_multiple_of v 64#u32
           if b = true then ok codegen.ir.SwizzleMode.B64
           else if v ≥ 32#u32 then do
             let b2 ← core.num.U32.is_multiple_of v 32#u32
             if b2 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
           else ok codegen.ir.SwizzleMode.None
         else if v ≥ 32#u32 then do
           let b1 ← core.num.U32.is_multiple_of v 32#u32
           if b1 = true then ok codegen.ir.SwizzleMode.B32 else ok codegen.ir.SwizzleMode.None
         else ok codegen.ir.SwizzleMode.None) ⦃ sw => HalvesSwizzleOk dtype extent.val sw ⦄ := by
      by_cases h : v ≥ 64#u32
      · simp only [h, ↓reduceIte]
        step as ⟨b, hb⟩; cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact h32
        · simp only [↓reduceIte, WP.spec_ok, HalvesSwizzleOk]
          have hm : v.val % 64 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
          exact ⟨(fun h => by cases h), fun _ => ⟨by rw [← hv_eq]; scalar_tac, by rw [← hv_eq]; exact hm⟩, (fun h => by cases h)⟩
      · simp only [h, ↓reduceIte]; exact h32
    by_cases h128 : v ≥ 128#u32
    · simp only [h128, ↓reduceIte]
      step as ⟨b, hb⟩; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact h64
      · simp only [↓reduceIte, WP.spec_ok, HalvesSwizzleOk]
        have hm : v.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        exact ⟨fun _ => ⟨by rw [← hv_eq]; scalar_tac, by rw [← hv_eq]; exact hm⟩, (fun h => by cases h), (fun h => by cases h)⟩
    · simp only [h128, ↓reduceIte]; exact h64

/-- `derive_gemm_swizzle_for_tile` never panics, preserves `None` on Ampere/Ada and SM120 FP4,
and enforces the exact 2D `Tcgen05Rings64` `halves_swizzle` divisibility cap across `B128`, `B64`,
and `B32` for `M=64` Blackwell DC tiles (forbidding `B128` on BF16 `M=64, N=192` and `B32` on
BF16 `M=64, N=48`). -/
@[step]
theorem derive_gemm_swizzle_for_tile_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (local_m tile_n tile_k : Std.U32) :
    codegen.gemm.plan.derive_gemm_swizzle_for_tile family dtype local_m tile_n tile_k ⦃ sw =>
      (family = .AmpereAdaMmaSync → sw = .None) ∧
      (family = .BlackwellConsumerMmaTma → (dtype = .NvFp4 ∨ dtype = .MxFp4) → sw = .None) ∧
      (family = .BlackwellTcgen05Tmem → local_m.val = 64 →
        (sw = .B128 →
          gemmTileBytesNat dtype (tile_k.val / 2) ≥ 128 ∧
          gemmTileBytesNat dtype (tile_k.val / 2) % 128 = 0 ∧
          gemmTileBytesNat dtype (tile_n.val / 2) ≥ 128 ∧
          gemmTileBytesNat dtype (tile_n.val / 2) % 128 = 0) ∧
        (sw = .B64 →
          gemmTileBytesNat dtype (tile_k.val / 2) ≥ 64 ∧
          gemmTileBytesNat dtype (tile_k.val / 2) % 64 = 0 ∧
          gemmTileBytesNat dtype (tile_n.val / 2) ≥ 64 ∧
          gemmTileBytesNat dtype (tile_n.val / 2) % 64 = 0) ∧
        (sw = .B32 →
          gemmTileBytesNat dtype (tile_k.val / 2) ≥ 32 ∧
          gemmTileBytesNat dtype (tile_k.val / 2) % 32 = 0 ∧
          gemmTileBytesNat dtype (tile_n.val / 2) ≥ 32 ∧
          gemmTileBytesNat dtype (tile_n.val / 2) % 32 = 0)) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_swizzle_for_tile
  step as ⟨base, hbase_amp, hbase_sm120⟩
  cases family with
  | AmpereAdaMmaSync =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨fun _ => hbase_amp rfl, by simp, by simp⟩
  | HopperWgmmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨by simp, by simp, by simp⟩
  | BlackwellConsumerMmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨by simp, fun _ => hbase_sm120 rfl, by simp⟩
  | BlackwellTcgen05Tmem =>
    simp only [bind_ok, ↓reduceIte]
    by_cases hm64 : local_m = 64#u32
    · simp only [hm64, ↓reduceIte]
      step as ⟨hk, hhk⟩
      step as ⟨hn, hhn⟩
      step as ⟨sm, hsm_k, hsm_n⟩
      apply WP.spec_mono (min_swizzle_mode_spec base sm)
      intro capped ⟨_, hcap_sm⟩
      have hcap_k : swizzleRankNat capped ≤ swizzleRankNat hk := Nat.le_trans hcap_sm hsm_k
      have hcap_n : swizzleRankNat capped ≤ swizzleRankNat hn := Nat.le_trans hcap_sm hsm_n
      have hdiv32 : ∀ (dt : codegen.ir.MmaDType) (ext : ℕ) (s : codegen.ir.SwizzleMode),
          HalvesSwizzleOk dt ext s → 1 ≤ swizzleRankNat s →
          gemmTileBytesNat dt (ext / 2) ≥ 32 ∧ gemmTileBytesNat dt (ext / 2) % 32 = 0 := by
        intro dt ext s hs hrk
        cases s with
        | None => simp [swizzleRankNat] at hrk
        | B32 => exact hs.2.2 rfl
        | B64 => have h64 := hs.2.1 rfl; exact ⟨by omega, by omega⟩
        | B128 => have h128 := hs.1 rfl; exact ⟨by omega, by omega⟩
      have hdiv64 : ∀ (dt : codegen.ir.MmaDType) (ext : ℕ) (s : codegen.ir.SwizzleMode),
          HalvesSwizzleOk dt ext s → 2 ≤ swizzleRankNat s →
          gemmTileBytesNat dt (ext / 2) ≥ 64 ∧ gemmTileBytesNat dt (ext / 2) % 64 = 0 := by
        intro dt ext s hs hrk
        cases s with
        | None | B32 => simp [swizzleRankNat] at hrk
        | B64 => exact hs.2.1 rfl
        | B128 =>
          have h128 := hs.1 rfl
          exact ⟨by omega, by omega⟩
      have hdiv128 : ∀ (dt : codegen.ir.MmaDType) (ext : ℕ) (s : codegen.ir.SwizzleMode),
          HalvesSwizzleOk dt ext s → 3 ≤ swizzleRankNat s →
          gemmTileBytesNat dt (ext / 2) ≥ 128 ∧ gemmTileBytesNat dt (ext / 2) % 128 = 0 := by
        intro dt ext s hs hrk
        cases s with
        | None | B32 | B64 => simp [swizzleRankNat] at hrk
        | B128 => exact hs.1 rfl
      cases hcap : capped with
      | None =>
        exact ⟨by simp, by simp, fun _ => ⟨(fun h => by cases h), (fun h => by cases h), (fun h => by cases h)⟩⟩
      | B32 =>
        rw [hcap] at hcap_k hcap_n
        have hk32 := hdiv32 dtype tile_k.val hk hhk hcap_k
        have hn32 := hdiv32 dtype tile_n.val hn hhn hcap_n
        exact ⟨by simp, by simp, fun _ => ⟨(fun h => by cases h), (fun h => by cases h), fun _ => ⟨hk32.1, hk32.2, hn32.1, hn32.2⟩⟩⟩
      | B64 =>
        rw [hcap] at hcap_k hcap_n
        have hk64 := hdiv64 dtype tile_k.val hk hhk hcap_k
        have hn64 := hdiv64 dtype tile_n.val hn hhn hcap_n
        exact ⟨by simp, by simp, fun _ => ⟨(fun h => by cases h), fun _ => ⟨hk64.1, hk64.2, hn64.1, hn64.2⟩, (fun h => by cases h)⟩⟩
      | B128 =>
        rw [hcap] at hcap_k hcap_n
        have hk128 := hdiv128 dtype tile_k.val hk hhk hcap_k
        have hn128 := hdiv128 dtype tile_n.val hn hhn hcap_n
        exact ⟨by simp, by simp, fun _ => ⟨fun _ => ⟨hk128.1, hk128.2, hn128.1, hn128.2⟩, (fun h => by cases h), (fun h => by cases h)⟩⟩
    · simp only [hm64, ↓reduceIte, WP.spec_ok]
      exact ⟨by simp, by simp, fun _ hm => absurd (by scalar_tac : local_m = 64#u32) hm64⟩

/-- `gemm_tma_swizzle_legal` never panics and certifies that Hopper WGMMA and Blackwell DC
`tcgen05` TMA descriptors never pair `SwizzleMode.None` with `k_row_bytes > 16`. -/
@[step]
theorem gemm_tma_swizzle_legal_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (tile_k : Std.U32) (swizzle : codegen.ir.SwizzleMode) :
    codegen.gemm.plan.gemm_tma_swizzle_legal family dtype tile_k swizzle ⦃ b =>
      b = true →
        (family = .HopperWgmmaTma ∨ family = .BlackwellTcgen05Tmem) →
        swizzle ≠ .None ∨ gemmTileBytesNat dtype tile_k.val ≤ 16 ⦄ := by
  unfold codegen.gemm.plan.gemm_tma_swizzle_legal
  cases family with
  | AmpereAdaMmaSync | BlackwellConsumerMmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    intro _ h; rcases h with h | h <;> cases h
  | HopperWgmmaTma | BlackwellTcgen05Tmem =>
    simp only [bind_ok, ↓reduceIte]
    cases swizzle with
    | B32 | B64 | B128 =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro _ _; left; intro h; cases h
    | None =>
      simp only [bind_ok, ↓reduceIte]
      step as ⟨o, ho⟩
      cases o with
      | none => simp only [WP.spec_ok]; intro h; cases h
      | some b2 =>
        simp only [WP.spec_ok]
        intro hle _
        right
        have hle' : b2 ≤ 16#u32 := by simpa using hle
        have hb16 : b2.val ≤ 16 := by scalar_tac
        rw [← ho]; exact hb16

@[step]
private theorem derive_gemm_tile_k_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (family : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.derive_gemm_tile_k req family ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok tk => tk.val ≥ 1 ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_tile_k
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
  have hss :
      (match req.scale_mode with
       | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
       | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
       | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
       | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
       | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ _ => True ⦄ := by
    cases req.scale_mode <;> simp only [WP.spec_ok]
  apply WP.spec_bind hss
  rintro ⟨gsm, has_step_scales⟩ _
  have hkd :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ _ => True ⦄ := by
    cases req.kind <;> simp only [WP.spec_ok]
  apply WP.spec_bind hkd
  rintro ⟨gkk, b⟩ _
  have hrk : (if b = true then ok req.m else ok req.k) ⦃ _ => True ⦄ := by
    cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hrk
  intro red_k _
  have htk :
      (if req.requested_tile_k > 0#u32 then ok (md, gsm, family, req.requested_tile_k)
       else if has_step_scales = true then ok (md, gsm, family, 128#u32)
       else if is_fp4 = true then do
         let b1 ← match family with
           | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
           | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
         let (md2, nif, i) ←
           if b1 = true then do
             let b2 ← match gkk with
               | .Dense => ok true | .GroupedGmm => ok true | .GroupedTgmm => ok true
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok false | .LinearCeMerge => ok false
             if b2 = true then do
               let b3 ← match md with
                 | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok false
                 | .F8E4M3 => ok false | .F8E5M2 => ok false
                 | .NvFp4 => ok true | .MxFp4 => ok false
               let (nif1, i1) ←
                 if b3 = true then
                   if red_k ≥ 256#u32 then ok (family, 256#u32)
                   else do
                     let b4 ← match family with
                       | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                       | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                     let i2 ← if b4 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
                     ok (family, i2)
                 else do
                   let b4 ← match family with
                     | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                     | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                   let i2 ← if b4 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
                   ok (family, i2)
               ok (md, nif1, i1)
             else do
               let b3 ← match family with
                 | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                 | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
               let i1 ← if b3 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
               ok (md, family, i1)
           else do
             let b2 ← match family with
               | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
               | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
             let i1 ← if b2 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
             ok (md, family, i1)
         ok (md2, gsm, nif, i)
       else if is_fp8 = true then do
         let (gsm2, i) ←
           if red_k ≥ 128#u32 then do
             let b1 ← match gkk with
               | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok false | .LinearCeMerge => ok false
             if b1 = true then do
               let b2 ← match gsm with
                 | .None => ok false | .StepScales1x128 => ok false
                 | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
                 | .WeightOnlyMxFp8 => ok false
               let i1 ← if b2 = true then ok 128#u32 else ok 64#u32
               ok (gsm, i1)
             else ok (gsm, 128#u32)
           else ok (gsm, 64#u32)
         ok (md, gsm2, family, i)
       else do
         let b1 ← match gkk with
           | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok true
           | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
           | .LinearCe => ok false | .LinearCeMerge => ok false
         let (md2, nif, i) ←
           if b1 = true then do
             let b2 ← match family with
               | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
               | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
             if b2 = true then do
               let b3 ← match md with
                 | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok false
                 | .F8E4M3 => ok false | .F8E5M2 => ok false
                 | .NvFp4 => ok false | .MxFp4 => ok false
               let (nif1, i1) ←
                 if b3 = true then do
                   let i2 ← if red_k ≥ 64#u32 then ok 64#u32 else if red_k > 16#u32 then ok 32#u32 else ok 16#u32
                   ok (family, i2)
                 else do
                   let b4 ← match gkk with
                     | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                     | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                     | .LinearCe => ok false | .LinearCeMerge => ok false
                   if b4 = true then do
                     let b5 ← match family with
                       | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
                       | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                     let i2 ← if b5 = true then if red_k ≥ 64#u32 then ok 64#u32 else ok 32#u32 else ok 32#u32
                     ok (family, i2)
                   else do
                     let i2 ← if red_k ≥ 64#u32 then ok 64#u32 else ok 32#u32
                     ok (family, i2)
               ok (md, nif1, i1)
             else do
               let b3 ← match gkk with
                 | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                 | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                 | .LinearCe => ok false | .LinearCeMerge => ok false
               let (nif1, i1) ←
                 if b3 = true then do
                   let b4 ← match family with
                     | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
                     | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                   let i2 ← if b4 = true then if red_k ≥ 64#u32 then ok 64#u32 else ok 32#u32 else ok 32#u32
                   ok (family, i2)
                 else do
                   let i2 ← if red_k ≥ 64#u32 then ok 64#u32 else ok 32#u32
                   ok (family, i2)
               ok (md, nif1, i1)
           else do
             let b2 ← match gkk with
               | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok false | .LinearCeMerge => ok false
             let (nif1, i1) ←
               if b2 = true then do
                 let b3 ← match family with
                   | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
                   | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                 let i2 ← if b3 = true then if red_k ≥ 64#u32 then ok 64#u32 else ok 32#u32 else ok 32#u32
                 ok (family, i2)
               else do
                 let i2 ← if red_k ≥ 64#u32 then ok 64#u32 else ok 32#u32
                 ok (family, i2)
             ok (md, nif1, i1)
         ok (md2, gsm, nif, i)) ⦃ _ => True ⦄ := by
    by_cases hreq : req.requested_tile_k > 0#u32
    · simp only [hreq, ↓reduceIte, WP.spec_ok]
    · simp only [hreq, ↓reduceIte]
      have hwrap4 : ∀ (x : Result (codegen.ir.MmaDType × codegen.legalize.NvidiaIsaFamily × U32)),
          x ⦃ _ => True ⦄ → (do let (md2, nif, i) ← x; ok (md2, gsm, nif, i)) ⦃ _ => True ⦄ := by
        intro x hx; exact WP.spec_bind hx (fun ⟨a, b, c⟩ _ => show ok (a, gsm, b, c) ⦃ _ => True ⦄ by simp only [WP.spec_ok])
      have hwrap : ∀ (x : Result (codegen.legalize.NvidiaIsaFamily × U32)),
          x ⦃ _ => True ⦄ → (do let (nif, i) ← x; ok (md, nif, i)) ⦃ _ => True ⦄ := by
        intro x hx; exact WP.spec_bind hx (fun ⟨a, b⟩ _ => show ok (md, a, b) ⦃ _ => True ⦄ by simp only [WP.spec_ok])
      have hpair : ∀ (x : Result U32),
          x ⦃ _ => True ⦄ → (do let i1 ← x; ok (family, i1)) ⦃ _ => True ⦄ := by
        intro x hx; exact WP.spec_bind hx (fun _ _ => by simp only [WP.spec_ok])
      have htriple : ∀ (x : Result U32),
          x ⦃ _ => True ⦄ → (do let i ← x; ok (md, family, i)) ⦃ _ => True ⦄ := by
        intro x hx; exact WP.spec_bind hx (fun _ _ => by simp only [WP.spec_ok])
      have hquad : ∀ (x : Result (codegen.gemm.plan.GemmScaleMode × U32)),
          x ⦃ _ => True ⦄ → (do let (gsm2, i) ← x; ok (md, gsm2, family, i)) ⦃ _ => True ⦄ := by
        intro x hx; exact WP.spec_bind hx (fun ⟨a, b⟩ _ => show ok (md, a, family, b) ⦃ _ => True ⦄ by simp only [WP.spec_ok])
      cases has_step_scales
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases is_fp4
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases is_fp8
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases gkk with
            | GroupedGmm =>
              simp only [bind_ok, ↓reduceIte]
              apply hwrap4
              cases family with
              | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                apply hwrap; apply hpair
                by_cases h64 : red_k ≥ 64#u32 <;> simp only [h64, ↓reduceIte, WP.spec_ok]
              | BlackwellTcgen05Tmem =>
                simp only [bind_ok, ↓reduceIte]
                cases md with
                | Bf16 | F16 =>
                  simp only [bind_ok, ↓reduceIte]
                  apply hwrap; apply hpair
                  by_cases h64 : red_k ≥ 64#u32
                  · simp only [h64, ↓reduceIte, WP.spec_ok]
                  · simp only [h64, ↓reduceIte]
                    by_cases h16 : red_k > 16#u32 <;> simp only [h16, ↓reduceIte, WP.spec_ok]
                | Tf32 | F8E4M3 | F8E5M2 | NvFp4 | MxFp4 =>
                  simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                  apply hwrap; apply hpair
                  by_cases h64 : red_k ≥ 64#u32 <;> simp only [h64, ↓reduceIte, WP.spec_ok]
            | GroupedTgmm =>
              simp only [bind_ok, ↓reduceIte]
              apply hwrap4
              cases family with
              | AmpereAdaMmaSync | BlackwellConsumerMmaTma =>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                apply hwrap; simp only [WP.spec_ok]
              | HopperWgmmaTma =>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                apply hwrap; apply hpair
                by_cases h64 : red_k ≥ 64#u32 <;> simp only [h64, ↓reduceIte, WP.spec_ok]
              | BlackwellTcgen05Tmem =>
                simp only [bind_ok, ↓reduceIte]
                cases md with
                | Bf16 | F16 =>
                  simp only [bind_ok, ↓reduceIte]
                  apply hwrap; apply hpair
                  by_cases h64 : red_k ≥ 64#u32
                  · simp only [h64, ↓reduceIte, WP.spec_ok]
                  · simp only [h64, ↓reduceIte]
                    by_cases h16 : red_k > 16#u32 <;> simp only [h16, ↓reduceIte, WP.spec_ok]
                | Tf32 | F8E4M3 | F8E5M2 | NvFp4 | MxFp4 =>
                  simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                  apply hwrap; apply hpair
                  by_cases h64 : red_k ≥ 64#u32 <;> simp only [h64, ↓reduceIte, WP.spec_ok]
            | Dense | SplitKGemv | SplitKGemvMerge | LinearCe | LinearCeMerge =>
              simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
              apply hwrap4; apply hwrap; apply hpair
              by_cases h64 : red_k ≥ 64#u32 <;> simp only [h64, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            apply hquad
            by_cases h128 : red_k ≥ 128#u32
            · simp only [h128, ↓reduceIte]
              cases gkk <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              cases gsm <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [h128, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          cases family with
          | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
            simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
            apply hwrap4; simp only [WP.spec_ok]
          | BlackwellTcgen05Tmem =>
            simp only [bind_ok, ↓reduceIte]
            apply hwrap4
            cases gkk with
            | Dense | GroupedGmm | GroupedTgmm =>
              simp only [bind_ok, ↓reduceIte]
              cases md with
              | NvFp4 =>
                simp only [bind_ok, ↓reduceIte]
                apply hwrap
                by_cases h256 : red_k ≥ 256#u32
                · simp only [h256, ↓reduceIte, WP.spec_ok]
                · simp only [h256, ↓reduceIte]
                  apply hpair; by_cases h128 : red_k ≥ 128#u32 <;> simp only [h128, ↓reduceIte, WP.spec_ok]
              | Bf16 | F16 | Tf32 | F8E4M3 | F8E5M2 | MxFp4 =>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                apply hwrap; apply hpair
                by_cases h128 : red_k ≥ 128#u32 <;> simp only [h128, ↓reduceIte, WP.spec_ok]
            | SplitKGemv | SplitKGemvMerge | LinearCe | LinearCeMerge =>
              simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
              apply htriple; by_cases h128 : red_k ≥ 128#u32 <;> simp only [h128, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind htk
  rintro ⟨md1, gsm1, family1, tile_k⟩ _
  show (if tile_k = 0#u32 then _ else _) ⦃ _ ⦄
  by_cases h0 : tile_k = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    have htk_pos : tile_k.val ≥ 1 := by scalar_tac
    have hku :
        (do
          let k_unit ← match family1 with
            | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md1
            | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md1
            | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md1
            | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md1
          let bm ← core.num.U32.is_multiple_of tile_k k_unit
          if bm = true then ok (core.result.Result.Ok tile_k)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
          match r with | .Err _ => True | .Ok tk => tk.val ≥ 1 ⦄ := by
      have hk1 :
          (match family1 with
           | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md1
           | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md1
           | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md1
           | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md1) ⦃ ku => ku.val ≥ 8 ⦄ := by
        cases family1 <;> cases md1 <;>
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
          let b1 ← match gsm1 with
            | .None => ok false | .StepScales1x128 => ok false
            | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
            | .WeightOnlyMxFp8 => ok false
          if b1 = true then
            if tile_k > 128#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let k_unit ← match family1 with
                | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md1
                | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md1
                | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md1
                | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md1
              let b2 ← core.num.U32.is_multiple_of tile_k k_unit
              if b2 = true then ok (core.result.Result.Ok tile_k)
              else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else do
            let b2 ← match md1 with
              | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok false
              | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false
              | .MxFp4 => ok true
            if b2 = true then
              if tile_k > 128#u32 then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let k_unit ← match family1 with
                  | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md1
                  | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md1
                  | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md1
                  | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md1
                let b3 ← core.num.U32.is_multiple_of tile_k k_unit
                if b3 = true then ok (core.result.Result.Ok tile_k)
                else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let k_unit ← match family1 with
                | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md1
                | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md1
                | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md1
                | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md1
              let b3 ← core.num.U32.is_multiple_of tile_k k_unit
              if b3 = true then ok (core.result.Result.Ok tile_k)
              else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
          match r with | .Err _ => True | .Ok tk => tk.val ≥ 1 ⦄ := by
      have hb1 :
          (match gsm1 with
           | .None => ok false | .StepScales1x128 => ok false
           | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
           | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
        cases gsm1 <;> simp only [WP.spec_ok]
      apply WP.spec_bind hb1
      intro b1 _
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hb2 :
            (match md1 with
             | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok false
             | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false
             | .MxFp4 => ok true) ⦃ _ => True ⦄ := by
          cases md1 <;> simp only [WP.spec_ok]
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
private theorem is_block_scaled_dense_pairable_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.is_block_scaled_dense_pairable req ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_block_scaled_dense_pairable
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals
    step as ⟨b1, _⟩; cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals step as ⟨_, _⟩
    · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem is_odd_64_dense_m_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.is_odd_64_dense_m req ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_odd_64_dense_m
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  step as ⟨b2, _⟩; cases b2
  · simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases hlt : req.m < 256#u32
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
    · simp only [hlt, ↓reduceIte]
      by_cases hge : req.m ≥ 512#u32
      · simp only [hge, ↓reduceIte, WP.spec_ok]
      · simp only [hge, ↓reduceIte]
        step as ⟨b3, _⟩; cases b3
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step as ⟨_, _⟩
  · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem is_dense_odd_half_n_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (eff_n min_1cta_tn : Std.U32) :
    codegen.gemm.plan.is_dense_odd_half_n req eff_n min_1cta_tn ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_dense_odd_half_n
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  step as ⟨b2, _⟩; cases b2
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b3, _⟩; cases b3
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases hm0 : (min_1cta_tn != 0#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hle : eff_n ≤ 128#u32
        · simp only [hle, ↓reduceIte, WP.spec_ok]
        · simp only [hle, ↓reduceIte]
          by_cases hgt : eff_n > 512#u32
          · simp only [hgt, ↓reduceIte, WP.spec_ok]
          · simp only [hgt, ↓reduceIte]
            step as ⟨b4, _⟩; cases b4
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨b5, _⟩; cases b5
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]; step as ⟨i, _⟩; step as ⟨_, _⟩
            · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem is_grouped_unscaled_plain_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (min_1cta_tn : Std.U32) :
    codegen.gemm.plan.is_grouped_unscaled_plain req min_1cta_tn ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_grouped_unscaled_plain
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals
    cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    step as ⟨b2, _⟩; cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem is_dense_2cta_256n_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (eff_m eff_n min_1cta_tn : Std.U32) :
    codegen.gemm.plan.is_dense_2cta_256n req facts eff_m eff_n min_1cta_tn ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_dense_2cta_256n
  have hbody : ∀ (gkk : codegen.gemm.plan.GemmKernelKind),
      (if facts.supports_cta_group_2 = true then do
        let (gsm, is_step) ←
          match req.scale_mode with
          | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
          | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
          | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
          | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
          | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
        if is_step = true then ok false
        else do
          let b ← codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
          if b = true then ok false
          else if min_1cta_tn != 0#u32 then ok false
          else if eff_m < 256#u32 then ok false
          else if eff_n < 256#u32 then ok false
          else do
            let b1 ← codegen.gemm.plan.is_block_scaled_dense_pairable { req with kind := gkk, scale_mode := gsm }
            if b1 = true then ok true
            else if eff_n < 512#u32 then ok false
            else do
              let b2 ← codegen.gemm.plan.is_odd_64_dense_m { req with kind := gkk, scale_mode := gsm }
              if b2 = true then ok false
              else do
                let i ← eff_m - 1#u32
                let i1 ← i / 256#u32
                let i2 ← i1 + 1#u32
                let tm ← lift (UScalar.cast .U64 i2)
                let i3 ← eff_n - 1#u32
                let i4 ← i3 / 256#u32
                let i5 ← i4 + 1#u32
                let tn ← lift (UScalar.cast .U64 i5)
                let i6 ← facts.multiprocessors / 2#u32
                let clusters ← lift (UScalar.cast .U64 i6)
                if clusters = 0#u64 then ok false
                else do let i7 ← tm * tn; ok (decide (i7 ≥ clusters))
       else ok false) ⦃ _ => True ⦄ := by
    intro gkk
    cases facts.supports_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      have hsm :
          (match req.scale_mode with
           | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
           | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
           | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
           | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
           | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ _ => True ⦄ := by
        cases req.scale_mode <;> simp only [WP.spec_ok]
      apply WP.spec_bind hsm; rintro ⟨gsm, is_step⟩ _
      show (if is_step = true then _ else _) ⦃ _ ⦄
      cases is_step
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨b⟩
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases hm0 : (min_1cta_tn != 0#u32)
          · simp only [Bool.false_eq_true, ↓reduceIte]
            by_cases hm256 : eff_m < 256#u32
            · simp only [hm256, ↓reduceIte, WP.spec_ok]
            · simp only [hm256, ↓reduceIte]
              by_cases hn256 : eff_n < 256#u32
              · simp only [hn256, ↓reduceIte, WP.spec_ok]
              · simp only [hn256, ↓reduceIte]
                step as ⟨b1⟩
                cases b1
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  by_cases hn512 : eff_n < 512#u32
                  · simp only [hn512, ↓reduceIte, WP.spec_ok]
                  · simp only [hn512, ↓reduceIte]
                    step as ⟨b2⟩
                    cases b2
                    · simp only [Bool.false_eq_true, ↓reduceIte]
                      have hm_ge : 256 ≤ eff_m.val := by scalar_tac
                      have hn_ge : 512 ≤ eff_n.val := by scalar_tac
                      step as ⟨i, hi⟩
                      step as ⟨i1, hi1⟩
                      have hi1_le : i1.val ≤ 16777215 := by
                        have : i.val ≤ U32.max := by scalar_tac
                        rw [U32.max_eq] at this; omega
                      have hi2_fit : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
                      step as ⟨i2, hi2⟩
                      simp only [lift, bind_ok]
                      step as ⟨i3, hi3⟩
                      step as ⟨i4, hi4⟩
                      have hi4_le : i4.val ≤ 16777215 := by
                        have : i3.val ≤ U32.max := by scalar_tac
                        rw [U32.max_eq] at this; omega
                      have hi5_fit : i4.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
                      step as ⟨i5, hi5⟩
                      step as ⟨i6, _⟩
                      by_cases hc0 : UScalar.cast .U64 i6 = 0#u64
                      · simp only [hc0, ↓reduceIte, WP.spec_ok]
                      · simp only [hc0, ↓reduceIte]
                        have hmul_fit : (UScalar.cast .U64 i2).val * (UScalar.cast .U64 i5).val ≤ U64.max := by
                          have htm_le : (UScalar.cast .U64 i2).val ≤ 16777216 := by
                            have : (UScalar.cast .U64 i2).val = i2.val := by scalar_tac
                            omega
                          have htn_le : (UScalar.cast .U64 i5).val ≤ 16777216 := by
                            have : (UScalar.cast .U64 i5).val = i5.val := by scalar_tac
                            omega
                          rw [U64.max_eq]
                          have hprod := Nat.mul_le_mul htm_le htn_le
                          omega
                        step as ⟨i7, _⟩
                    · simp only [↓reduceIte, WP.spec_ok]
                · simp only [↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ _ => True ⦄ := by
    cases req.kind <;> simp only [WP.spec_ok]
  apply WP.spec_bind hgk; rintro ⟨gkk, is_dense⟩ _
  show (if is_dense = true then _ else _) ⦃ _ ⦄
  cases is_dense
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b_bs⟩
    cases b_bs
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]; exact hbody gkk
  · simp only [↓reduceIte]; exact hbody gkk

/-- Kernel kinds permitted to pair two CTAs (`tcgen05.mma.cta_group::2`) on Blackwell DC. -/
def KindAllows2Cta (k : codegen.gemm.plan.GemmKernelKind) : Prop :=
  k = .Dense ∨ k = .GroupedGmm ∨ k = .GroupedTgmm

@[step]
private theorem blackwell_can_pair_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_n : Std.U32) :
    codegen.gemm.plan.blackwell_can_pair req facts tile_n ⦃ b =>
      b = true → KindAllows2Cta req.kind ∧ req.gather_mode ≠ .GatheredRows ⦄ := by
  unfold codegen.gemm.plan.blackwell_can_pair
  have htail : ∀ (gkk : codegen.gemm.plan.GemmKernelKind),
      KindAllows2Cta req.kind → req.gather_mode ≠ .GatheredRows →
      ((do
        let b_tg ← match gkk with
          | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
          | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
          | .LinearCe => ok false | .LinearCeMerge => ok false
        if b_tg = true then ok (decide (req.n ≥ 256#u32))
        else do
          let b_gm ← match gkk with
            | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
            | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
            | .LinearCe => ok false | .LinearCeMerge => ok false
          if b_gm = true then
            if req.groups > 0#u32 then do let i ← req.m / req.groups; ok (decide (i ≥ 256#u32))
            else ok false
          else ok (decide (req.m ≥ 256#u32))) : Result Bool) ⦃ b =>
        b = true → KindAllows2Cta req.kind ∧ req.gather_mode ≠ .GatheredRows ⦄ := by
    intro gkk hall hngr
    cases gkk <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals try (intro _; exact ⟨hall, hngr⟩)
    by_cases hg0 : req.groups > 0#u32
    · simp only [hg0, ↓reduceIte]
      step as ⟨i, _⟩
      intro _; exact ⟨hall, hngr⟩
    · simp only [hg0, ↓reduceIte, WP.spec_ok]; intro h; cases h
  have hpost : ∀ (gkk : codegen.gemm.plan.GemmKernelKind)
      (gsm : codegen.gemm.plan.GemmScaleMode) (ggm : codegen.gemm.plan.GemmGatherMode),
      KindAllows2Cta req.kind → req.gather_mode ≠ .GatheredRows →
      ((do
        let b6 ← codegen.gemm.plan.is_odd_64_dense_m
          { req with kind := gkk, scale_mode := gsm, gather_mode := ggm }
        if b6 = true then ok false
        else if tile_n < 16#u32 then ok false
        else do
          let b7 ← core.num.U32.is_multiple_of tile_n 16#u32
          if b7 = true then do
            let min_2cta_tn ← codegen.gemm.plan.bq_min_tile_n req.epilogue req.output_dtype false true
            if min_2cta_tn > 0#u32 then do
              let b8 ← core.num.U32.is_multiple_of tile_n min_2cta_tn
              if b8 = true then do
                let b9 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                  | .LinearCe => ok false | .LinearCeMerge => ok false
                if b9 = true then ok (decide (req.n ≥ 256#u32))
                else do
                  let b10 ← match gkk with
                    | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                    | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                    | .LinearCe => ok false | .LinearCeMerge => ok false
                  if b10 = true then
                    if req.groups > 0#u32 then do let i ← req.m / req.groups; ok (decide (i ≥ 256#u32))
                    else ok false
                  else ok (decide (req.m ≥ 256#u32))
              else ok false
            else do
              let b8 ← match gkk with
                | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                | .LinearCe => ok false | .LinearCeMerge => ok false
              if b8 = true then ok (decide (req.n ≥ 256#u32))
              else do
                let b9 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                  | .LinearCe => ok false | .LinearCeMerge => ok false
                if b9 = true then
                  if req.groups > 0#u32 then do let i ← req.m / req.groups; ok (decide (i ≥ 256#u32))
                  else ok false
                else ok (decide (req.m ≥ 256#u32))
          else ok false) : Result Bool) ⦃ b =>
        b = true → KindAllows2Cta req.kind ∧ req.gather_mode ≠ .GatheredRows ⦄ := by
    intro gkk gsm ggm hall hngr
    step as ⟨b6⟩
    cases b6
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hlt16 : tile_n < 16#u32
      · simp only [hlt16, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [hlt16, ↓reduceIte]
        step as ⟨b7, _⟩
        cases b7
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
        · simp only [↓reduceIte]
          step as ⟨min_2cta_tn⟩
          by_cases hgt0 : min_2cta_tn > 0#u32
          · simp only [hgt0, ↓reduceIte]
            have _ : min_2cta_tn ≠ 0#u32 := by intro hz; rw [hz] at hgt0; exact absurd hgt0 (by decide)
            step as ⟨b8, _⟩
            cases b8
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
            · simp only [↓reduceIte]; exact htail gkk hall hngr
          · simp only [hgt0, ↓reduceIte]; exact htail gkk hall hngr
    · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, true)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
        p.2 = true → KindAllows2Cta req.kind ⦄ := by
    cases req.kind <;> simp [KindAllows2Cta]
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ hb_ok
  dsimp only at hb_ok
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [↓reduceIte]
    have hall : KindAllows2Cta req.kind := hb_ok rfl
    cases facts.supports_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte]
      have hgm_m :
          (match req.gather_mode with
           | .None => ok (codegen.gemm.plan.GemmGatherMode.None, false)
           | .GatheredRows => ok (codegen.gemm.plan.GemmGatherMode.GatheredRows, true)
           | .GatheredSteps => ok (codegen.gemm.plan.GemmGatherMode.GatheredSteps, false)) ⦃ p =>
            p.2 = false → req.gather_mode ≠ .GatheredRows ⦄ := by
        cases req.gather_mode <;> simp
      apply WP.spec_bind hgm_m
      rintro ⟨ggm, b1⟩ hb1_gr
      dsimp only at hb1_gr
      show (if b1 = true then _ else _) ⦃ _ ⦄
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hngr : req.gather_mode ≠ .GatheredRows := hb1_gr rfl
        have hclc :
            ((if req.uses_clc = true then do
                let b2 ←
                  match gkk with
                  | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                  | .LinearCe => ok false | .LinearCeMerge => ok false
                ok (gkk, ¬ b2)
              else ok (gkk, false)) : Result (codegen.gemm.plan.GemmKernelKind × Bool)) ⦃ p =>
              p.1 = gkk ⦄ := by
          cases req.uses_clc
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]; cases gkk <;> simp
        apply WP.spec_bind hclc
        rintro ⟨gkk1, clc_blocked⟩ hgkk1
        dsimp only at hgkk1
        subst gkk1
        show (if clc_blocked = true then _ else _) ⦃ _ ⦄
        cases clc_blocked
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hsm_m :
              (match req.scale_mode with
               | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
               | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
               | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
               | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
               | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ _ => True ⦄ := by
            cases req.scale_mode <;> simp only [WP.spec_ok]
          apply WP.spec_bind hsm_m
          rintro ⟨gsm, b2⟩ _
          show (if b2 = true then _ else _) ⦃ _ ⦄
          cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hb3 :
                (match gsm with
                 | .None => ok true | .StepScales1x128 => ok false
                 | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
                 | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
              cases gsm <;> simp only [WP.spec_ok]
            apply WP.spec_bind hb3
            intro b3 _
            cases b3
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨b4⟩
              cases b4
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
              · simp only [↓reduceIte]
                step as ⟨b5, _⟩
                exact hpost gkk gsm ggm hall hngr
            · simp only [↓reduceIte]
              step as ⟨b4, _⟩
              cases b4
              · simp only [Bool.false_eq_true, ↓reduceIte]; exact hpost gkk gsm ggm hall hngr
              · simp only [↓reduceIte]
                step as ⟨b5⟩
                cases b5
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
                · simp only [↓reduceIte]; exact hpost gkk gsm ggm hall hngr
          · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
        · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem blackwell_select_raw_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.blackwell_select_raw_tile req facts ⦃ res =>
      (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧
      (req.gather_mode = .GatheredRows → res.2.2.val = 1) ∧
      (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ⦄ := by
  unfold codegen.gemm.plan.blackwell_select_raw_tile
  step as ⟨b_fp4, _⟩
  have hnm :
      (if b_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ p =>
        p.1 = req.scale_mode ⦄ := by
    cases b_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hnm
  rintro ⟨gsm, needs_m128⟩ _
  step as ⟨bs_pairable⟩
  have hiss :
      (match gsm with
       | .None => ok false | .StepScales1x128 => ok true
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
       | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
    cases gsm <;> simp only [WP.spec_ok]
  apply WP.spec_bind hiss
  intro is_step_scaled _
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
      (if bs_pairable = true then
         if req.requested_tile_m = 256#u32 then
           if req.n ≥ 256#u32 then ok 256#u32
           else if req.n ≥ 128#u32 then ok 128#u32
           else if min_def_tn > 64#u32 then ok min_def_tn else ok 64#u32
         else if req.n ≥ 128#u32 then ok 128#u32
         else if min_def_tn > 64#u32 then ok min_def_tn else ok 64#u32
       else if req.n ≥ 128#u32 then ok 128#u32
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
    have hclc_req :
        (if req.uses_clc = true then
           match req.kind with
           | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
           | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
           | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
           | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
           | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
           | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
           | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)
         else ok (req.kind, true)) ⦃ p => p.1 = req.kind ⦄ := by
      cases req.uses_clc
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]; cases req.kind <;> simp
    apply WP.spec_bind hclc_req
    rintro ⟨gkk, clc_ok⟩ hgkk_r
    dsimp only at hgkk_r
    subst hgkk_r
    have hkd :
        (match req.kind with
         | .Dense => ok true | .GroupedGmm => ok true | .GroupedTgmm => ok true
         | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
         | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ b2 =>
          b2 = true ↔ KindAllows2Cta req.kind ⦄ := by
      cases req.kind <;> simp [KindAllows2Cta]
    apply WP.spec_bind hkd
    intro b2 hb2_dense
    cases b2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
    · simp only [↓reduceIte]
      have hdense : KindAllows2Cta req.kind := hb2_dense.mp rfl
      by_cases h256 : req.requested_tile_m = 256#u32
      · simp only [h256, ↓reduceIte]
        cases gathered_rows
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have h2cta_n :
              (if tn1 ≥ 16#u32 then do
                 let b2 ← core.num.U32.is_multiple_of tn1 16#u32
                 if b2 = true then
                   if min_2cta_tn = 0#u32 then ok (256#u32, tn1, 2#u32)
                   else do
                     let b3 ← core.num.U32.is_multiple_of tn1 min_2cta_tn
                     if b3 = true then ok (256#u32, tn1, 2#u32)
                     else ok (256#u32, tn1, 1#u32)
                 else ok (256#u32, tn1, 1#u32)
               else ok (256#u32, tn1, 1#u32)) ⦃ res =>
                (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧
                (req.gather_mode = .GatheredRows → res.2.2.val = 1) ∧
                (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ⦄ := by
            by_cases hge16 : tn1 ≥ 16#u32
            · simp only [hge16, ↓reduceIte]
              step as ⟨b3, _⟩
              cases b3
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
              · simp only [↓reduceIte]
                by_cases hm0 : min_2cta_tn = 0#u32
                · simp only [hm0, ↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inr rfl, fun h => absurd (hgr.mpr h) (by simp), fun h => absurd hdense h⟩
                · simp only [hm0, ↓reduceIte]
                  step as ⟨b4, _⟩
                  cases b4
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
                  · simp only [↓reduceIte, WP.spec_ok]
                    exact ⟨Or.inr rfl, fun h => absurd (hgr.mpr h) (by simp), fun h => absurd hdense h⟩
            · simp only [hge16, ↓reduceIte, WP.spec_ok]
              exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
          cases clc_ok
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
          · simp only [↓reduceIte]
            cases is_step_scaled
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases needs_m128
              · simp only [Bool.false_eq_true, ↓reduceIte]; exact h2cta_n
              · simp only [↓reduceIte]
                cases bs_pairable
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
                · simp only [↓reduceIte]; exact h2cta_n
            · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
        · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
      · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
  · simp only [hrm, ↓reduceIte]
    have hgk :
        (match req.kind with
         | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
         | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
         | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
         | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
         | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
         | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
         | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
          p.1 = req.kind ⦄ := by
      cases req.kind <;> simp
    apply WP.spec_bind hgk
    rintro ⟨gkk, b2⟩ hgkk
    dsimp only at hgkk
    have hem : (if b2 = true then ok req.n else ok req.m) ⦃ _ => True ⦄ := by
      cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hem
    intro eff_m _
    have hb3 :
        (match gkk with
         | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
         | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
         | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
      cases gkk <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb3
    intro b3 _
    have hen : (if b3 = true then ok req.k else ok req.n) ⦃ _ => True ⦄ := by
      cases b3 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hen
    intro eff_n _
    step as ⟨grp_plain⟩
    have hdef_tn :
        (do
          let b3 ← codegen.gemm.plan.is_dense_odd_half_n
            { req with kind := gkk, scale_mode := gsm, gather_mode := ggm } eff_n min_1cta_tn
          if b3 = true then eff_n / 2#u32
          else if eff_n ≥ 128#u32 then ok 128#u32
          else if grp_plain = true then
            if eff_n ≤ 16#u32 then ok 16#u32
            else if grp_plain = true then
              if eff_n ≤ 32#u32 then ok 32#u32
              else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
            else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
          else if grp_plain = true then
            if eff_n ≤ 32#u32 then ok 32#u32
            else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
          else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32) ⦃ _ => True ⦄ := by
      step as ⟨b_half⟩
      cases b_half
      · simp only [Bool.false_eq_true, ↓reduceIte]; split_ifs <;> simp only [WP.spec_ok]
      · simp only [↓reduceIte]; step as ⟨_, _⟩
    have hetn :
        (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n
         else do
           let b3 ← codegen.gemm.plan.is_dense_2cta_256n
             { req with kind := gkk, scale_mode := gsm, gather_mode := ggm }
             facts eff_m eff_n min_1cta_tn
           if b3 = true then ok 256#u32
           else do
             let b4 ← codegen.gemm.plan.is_dense_odd_half_n
               { req with kind := gkk, scale_mode := gsm, gather_mode := ggm } eff_n min_1cta_tn
             if b4 = true then eff_n / 2#u32
             else if eff_n ≥ 128#u32 then ok 128#u32
             else if grp_plain = true then
               if eff_n ≤ 16#u32 then ok 16#u32
               else if grp_plain = true then
                 if eff_n ≤ 32#u32 then ok 32#u32
                 else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
               else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
             else if grp_plain = true then
               if eff_n ≤ 32#u32 then ok 32#u32
               else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
             else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32) ⦃ _ => True ⦄ := by
      by_cases hrtn : req.requested_tile_n > 0#u32
      · simp only [hrtn, ↓reduceIte, WP.spec_ok]
      · simp only [hrtn, ↓reduceIte]
        step as ⟨b_2cta⟩
        cases b_2cta
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdef_tn
        · simp only [↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hetn
    intro eff_tn _
    step as ⟨b4, hb4⟩
    cases b4
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨b5⟩
      cases b5
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split_ifs <;> simp only [WP.spec_ok] <;> exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
    · simp only [↓reduceIte, WP.spec_ok]
      obtain ⟨hd, hngr⟩ := hb4 rfl
      exact ⟨Or.inr rfl, fun h => absurd (hggm.trans h) hngr, fun h => absurd (by rw [← hgkk]; exact hd) h⟩

@[step]
private theorem derive_blackwell_dc_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.derive_blackwell_dc_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        1 ≤ cl.val ∧ cl.val ≤ 2 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_dc_tile
  step as ⟨b_fp4, _⟩
  have hnm :
      (if b_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ _ => True ⦄ := by
    cases b_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hnm
  rintro ⟨gsm, needs_m128⟩ _
  have hb1 :
      (match gsm with
       | .None => ok false | .StepScales1x128 => ok true
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
       | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
    cases gsm <;> simp only [WP.spec_ok]
  apply WP.spec_bind hb1
  intro b1 _
  have hmt : (if b1 = true then ok 128#u32 else ok 256#u32) ⦃ _ => True ⦄ := by
    cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hmt
  intro max_tn _
  apply WP.spec_bind (blackwell_select_raw_tile_spec { req with scale_mode := gsm } facts)
  rintro ⟨tm, tn, cg⟩ ⟨hcg_12, hcg_gr, hcg_nd⟩
  dsimp only at hcg_12 hcg_gr hcg_nd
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
          exact ⟨htm_ge, htn_ge8, hcg_12, by omega, by omega, Or.inl rfl, hcg_gr, hcg_nd⟩

@[step]
private theorem hopper_select_raw_tile_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.hopper_select_raw_tile req ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.hopper_select_raw_tile
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ _ => True ⦄ := by
    cases req.kind <;> simp only [WP.spec_ok]
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ _
  have hem : (if b = true then ok req.n else ok req.m) ⦃ _ => True ⦄ := by
    cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hem
  intro eff_m _
  have hb1 :
      (match gkk with
       | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
       | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
       | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
    cases gkk <;> simp only [WP.spec_ok]
  apply WP.spec_bind hb1
  intro b1 _
  have hen : (if b1 = true then ok req.k else ok req.n) ⦃ _ => True ⦄ := by
    cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hen
  intro eff_n _
  have htm :
      (if req.requested_tile_m > 0#u32 then ok (gkk, req.requested_tile_m)
       else do
         let b2 ← match gkk with
           | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
           | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
           | .LinearCe => ok false | .LinearCeMerge => ok false
         let i ← if b2 = true then ok 64#u32 else if eff_m ≥ 128#u32 then ok 128#u32 else ok 64#u32
         ok (gkk, i)) ⦃ _ => True ⦄ := by
    by_cases hrm : req.requested_tile_m > 0#u32
    · simp only [hrm, ↓reduceIte, WP.spec_ok]
    · simp only [hrm, ↓reduceIte]
      cases gkk <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      all_goals split_ifs <;> simp only [bind_ok, WP.spec_ok]
  apply WP.spec_bind htm
  rintro ⟨gkk1, tm⟩ _
  show (if req.requested_tile_n > 0#u32 then _ else _) ⦃ _ ⦄
  by_cases hrn : req.requested_tile_n > 0#u32
  · simp only [hrn, ↓reduceIte, WP.spec_ok]
  · simp only [hrn, ↓reduceIte]
    by_cases hn128 : eff_n ≥ 128#u32
    · simp only [hn128, ↓reduceIte]
      by_cases hm128 : eff_m ≥ 128#u32
      · simp only [hm128, ↓reduceIte, WP.spec_ok]
      · simp only [hm128, ↓reduceIte]
        cases gkk1 <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [hn128, ↓reduceIte, WP.spec_ok]

@[step]
private theorem hopper_uses_pingpong_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) (cwg : U32) :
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
        · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.kind <;> simp only [WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases h2 : (cwg != 2#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.kind <;> simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem hopper_cluster_ctas_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (cwg : U32) (pp : Bool) :
    codegen.gemm.plan.hopper_cluster_ctas req cwg pp ⦃ cl => cl.val = 1 ⦄ := by
  simp [codegen.gemm.plan.hopper_cluster_ctas]

@[step]
private theorem derive_hopper_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.derive_hopper_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        cg.val = 1 ∧
        cl.val = 1 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_hopper_tile
  step as ⟨tm, tn⟩
  have hcheck_n : ∀ (gkk : codegen.gemm.plan.GemmKernelKind),
      (tm.val = 64 ∨ tm.val = 128) →
      (do
        let b1 ← codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
        let n_align ← if b1 = true then ok 16#u32 else ok 8#u32
        if tn = 0#u32 then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else if tn > 256#u32 then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else do
          let b2 ← core.num.U32.is_multiple_of tn n_align
          if b2 = true then do
            let cwg ← tm / 64#u32
            let pp ← codegen.gemm.plan.hopper_uses_pingpong { req with kind := gkk } facts cwg
            let eff_tm ← if pp = true then ok 64#u32 else ok tm
            let cluster ← codegen.gemm.plan.hopper_cluster_ctas { req with kind := gkk } cwg pp
            ok (core.result.Result.Ok (eff_tm, tn, 1#u32, cluster, cwg, pp))
          else
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          let (etm, etn, cg, cl, wg, _) := res
          etm.val ≥ 32 ∧ etn.val ≥ 8 ∧ cg.val = 1 ∧ cl.val = 1 ∧
          (wg.val = 1 ∨ wg.val = 2) ∧
          (req.gather_mode = .GatheredRows → cg.val = 1) ∧
          (¬ KindAllows2Cta req.kind → cg.val = 1) ⦄ := by
    intro gkk htm_v
    step as ⟨b1, _⟩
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
          exact ⟨heff_ge, htn_ge8, rfl, hcl1, hcwg_v, fun _ => rfl, fun _ => rfl⟩
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ _ => True ⦄ := by
    cases req.kind <;> simp only [WP.spec_ok]
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ _
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]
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
          exact hcheck_n gkk htm_v
  · simp only [↓reduceIte]
    cases hne64 : (tm != 64#u32)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have htm64 : tm = 64#u32 := by simpa using hne64
      exact hcheck_n gkk (Or.inl (by rw [htm64]; rfl))
    · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem derive_mma_sync_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.derive_mma_sync_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        cg.val = 1 ∧
        cl.val = 1 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (req.gather_mode = .GatheredRows → cg.val = 1) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_mma_sync_tile
  step as ⟨is_fp4, _⟩
  have hss :
      (match req.scale_mode with
       | .None => ok false | .StepScales1x128 => ok true
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
       | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
    cases req.scale_mode <;> simp only [WP.spec_ok]
  apply WP.spec_bind hss
  intro has_step_scales _
  step as ⟨b, _⟩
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
                exact ⟨by scalar_tac, by scalar_tac, rfl, rfl, Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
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
                exact ⟨by scalar_tac, by scalar_tac, rfl, rfl, Or.inl rfl, fun _ => rfl, fun _ => rfl⟩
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
              exact ⟨by scalar_tac, by scalar_tac, rfl, rfl, Or.inl rfl, fun _ => rfl, fun _ => rfl⟩

@[step]
private theorem derive_gemm_family_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts) :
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
        (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
        ((exec_family = .HopperWgmmaTma ∨ exec_family = .AmpereAdaMmaSync) → cl.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_family_tile
  have hgk :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, true)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
        p.1 = req.kind ⦄ := by
    cases req.kind <;> simp
  apply WP.spec_bind hgk
  rintro ⟨gkk, b⟩ hgkk
  dsimp only at hgkk
  have hdispatch :
      (match exec_family with
       | .AmpereAdaMmaSync => codegen.gemm.plan.derive_mma_sync_tile { req with kind := gkk } facts
       | .HopperWgmmaTma => codegen.gemm.plan.derive_hopper_tile { req with kind := gkk } facts
       | .BlackwellTcgen05Tmem => codegen.gemm.plan.derive_blackwell_dc_tile { req with kind := gkk } facts
       | .BlackwellConsumerMmaTma => codegen.gemm.plan.derive_mma_sync_tile { req with kind := gkk } facts) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          let (tm, tn, cg, cl, wg, _) := res
          tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
          (cg.val = 1 ∨ cg.val = 2) ∧
          1 ≤ cl.val ∧ cl.val ≤ 2 ∧
          (wg.val = 1 ∨ wg.val = 2) ∧
          (req.gather_mode = .GatheredRows → cg.val = 1) ∧
          (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
          ((exec_family = .HopperWgmmaTma ∨ exec_family = .AmpereAdaMmaSync) → cl.val = 1) ⦄ := by
    cases exec_family
    · apply WP.spec_mono (derive_mma_sync_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
          hr.2.2.2.2.2.1, fun h => hr.2.2.2.2.2.2 (by rw [hgkk]; exact h), fun _ => hr.2.2.2.1⟩
    · apply WP.spec_mono (derive_hopper_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
          hr.2.2.2.2.2.1, fun h => hr.2.2.2.2.2.2 (by rw [hgkk]; exact h), fun _ => hr.2.2.2.1⟩
    · apply WP.spec_mono (derive_blackwell_dc_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2.1,
          hr.2.2.2.2.2.2.1, fun h => hr.2.2.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩
    · apply WP.spec_mono (derive_mma_sync_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
          hr.2.2.2.2.2.1, fun h => hr.2.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdispatch
  · simp only [↓reduceIte]
    cases exec_family
    · simp only [bind_ok, ↓reduceIte]
      apply WP.spec_mono (derive_mma_sync_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
          hr.2.2.2.2.2.1, fun h => hr.2.2.2.2.2.2 (by rw [hgkk]; exact h), fun _ => hr.2.2.2.1⟩
    · rw [bind_ok, ite_eq_right Bool.false_ne_true]; exact hdispatch
    · rw [bind_ok, ite_eq_right Bool.false_ne_true]; exact hdispatch
    · simp only [bind_ok, ↓reduceIte]
      apply WP.spec_mono (derive_mma_sync_tile_spec _ facts)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
          hr.2.2.2.2.2.1, fun h => hr.2.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩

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
    step as ⟨is_swiglu, _⟩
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
    (htm1 : 1 ≤ tiles_m.val)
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
    have htm_hi : tiles_m.val ≤ 2 ^ 32 := by
      have : tiles_m.val ≤ U32.max := by scalar_tac
      rw [U32.max_eq] at this; omega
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
      have h12 : tiles_m.val * tiles_n.val ≤ 2 ^ 32 * 2 ^ 30 := Nat.mul_le_mul htm_hi htn_hi
      have h123 : (tiles_m.val * tiles_n.val) * cluster_ctas.val ≤ (2 ^ 32 * 2 ^ 30) * 2 :=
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

/-- Certified hardware-legality invariant satisfied by every accepted `GemmLaunchPlan` across all
seven kernel kinds (`Dense`, native Blackwell/Hopper `GroupedGmm`/`GroupedTgmm`, `SplitKGemv`/
`SplitKGemvMerge`, and `LinearCe`/`LinearCeMerge`). -/
def GemmPlanOk (p : codegen.gemm.plan.GemmLaunchPlan)
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  p.family = facts.family ∧
  p.tile_m.val ≥ 1 ∧
  ((req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge ∧ req.scale_mode ≠ .WeightOnlyMxFp8) →
    p.tile_m.val ≥ 32) ∧
  ((req.kind = .GroupedGmm ∧ req.scale_mode = .WeightOnlyMxFp8) →
    p.tile_m.val = 16 ∧ (p.tile_n.val = 32 ∨ p.tile_n.val = 64) ∧
    (p.tile_k.val = 32 ∨ p.tile_k.val = 64)) ∧
  p.tile_n.val ≥ 8 ∧
  p.tile_k.val ≥ 1 ∧
  1 ≤ p.stages.val ∧ p.stages.val ≤ 6 ∧
  ((req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge ∧ req.kind ≠ .LinearCeMerge) →
    p.stage_stride_bytes.val > 0 ∧ p.stage_stride_bytes.val % 1024 = 0 ∧
    p.smem_bytes.val ≥ p.stage_stride_bytes.val * p.stages.val + 1024 ∧
    (req.kind ≠ .LinearCe → p.smem_bytes.val = p.stage_stride_bytes.val * p.stages.val + 1024) ∧
    ((req.kind = .LinearCe ∧
      (facts.family = .AmpereAdaMmaSync ∨ facts.family = .BlackwellConsumerMmaTma ∨ p.uses_tma = false)) →
      p.tile_m.val * 40 ≤ p.smem_bytes.val) ∧
    p.smem_bytes.val ≤ facts.max_smem_bytes.val) ∧
  ((req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge ∨ req.kind = .LinearCeMerge) →
    p.stage_stride_bytes.val = 0 ∧ p.smem_bytes.val = 0 ∧ p.uses_tma = false ∧
    p.swizzle = .None ∧ p.uses_clc = false) ∧
  1 ≤ p.cluster_ctas.val ∧ p.cluster_ctas.val ≤ 2 ∧
  (req.gather_mode = .GatheredRows → p.uses_cta_group_2 = false) ∧
  (¬ KindAllows2Cta req.kind → p.uses_cta_group_2 = false) ∧
  (req.gather_mode = .GatheredSteps → p.grid_block_n.val = 1) ∧
  ((req.kind = .GroupedTgmm ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
    p.grid_block_n.val = 1) ∧
  64 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 1024 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.threads_per_block.val % 64 = 0 ∧
  (req.kind = .SplitKGemv →
    p.tile_m.val = 1 ∧ p.tile_n.val = 16 ∧ 16 ≤ p.tile_k.val ∧ p.tile_k.val ≤ 256 ∧
    p.tile_k.val % 16 = 0 ∧ p.threads_per_block.val = 64) ∧
  (req.kind ≠ .SplitKGemv → 128 ≤ p.threads_per_block.val ∧ p.threads_per_block.val % 128 = 0) ∧
  p.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ p.tmem_columns.val ≤ 512 ∧
  (p.tmem_turns.val = 1 ∨ p.tmem_turns.val = 2) ∧
  1 ≤ p.grid_block_n.val ∧ p.grid_block_n.val ≤ 16 ∧
  1 ≤ p.splits.val ∧ p.splits.val ≤ 16 ∧
  ((req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge) → p.splits.val ≤ 8) ∧
  1 ≤ p.active_ctas.val ∧
  (req.uses_pdl = true → facts.supports_pdl = true) ∧
  (req.uses_clc = true → facts.supports_clc = true) ∧
  ((req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
    p.uses_clc = false ∧ p.persistent = true) ∧
  (req.kind = .GroupedTgmm → req.scale_mode ≠ .BlockScaledMxFp8 →
    req.scale_mode ≠ .BlockScaledNvFp4 → p.uses_tma = false ∧ p.swizzle = .None) ∧
  (p.uses_tma = false → p.swizzle = .None) ∧
  (facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
    (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → p.tmem_columns.val ≥ 32) ∧
  (facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedTgmm → p.tmem_columns.val ≥ 32) ∧
  (facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedGmm → p.uses_tma = true →
    p.tmem_columns.val ≥ 32) ∧
  (facts.family = .HopperWgmmaTma → p.cluster_ctas.val = 1) ∧
  (p.uses_tma = true →
    (facts.family = .HopperWgmmaTma ∨ facts.family = .BlackwellTcgen05Tmem) →
    p.swizzle ≠ .None ∨ gemmTileBytesNat req.dtype p.tile_k.val ≤ 16)

set_option maxHeartbeats 800000 in
@[step]
private theorem plan_splitk_gemv_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (hkind : req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge)
    (hm_pos : req.m.val > 0) (hn_pos : req.n.val > 0)
    (heven : (req.epilogue = .SwigluPacked ∨ req.epilogue = .GegluPacked) → req.n.val % 2 = 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true) :
    codegen.gemm.plan.plan_splitk_gemv req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.plan_splitk_gemv
  step as ⟨paired, hpaired⟩
  have hon : (if paired = true then req.n / 2#u32 else ok req.n) ⦃ on => on.val ≥ 1 ⦄ := by
    cases paired
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; omega
    · simp only [↓reduceIte]
      have hn2 := heven (hpaired.mp rfl)
      step as ⟨q, hq⟩
      omega
  apply WP.spec_bind hon
  intro out_n hout_n_pos
  have hbk :
      (if req.requested_tile_k > 0#u32 then ok req.requested_tile_k
       else if paired = true then ok 64#u32 else ok 128#u32) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind hbk
  intro block_k _
  have hbn :
      (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n else ok 16#u32) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind hbn
  intro block_n _
  by_cases hbk_lo : block_k < 16#u32
  · simp only [hbk_lo, ↓reduceIte, WP.spec_ok]
  · simp only [hbk_lo, ↓reduceIte]
    by_cases hbk_hi : block_k > 256#u32
    · simp only [hbk_hi, ↓reduceIte, WP.spec_ok]
    · simp only [hbk_hi, ↓reduceIte]
      step as ⟨hbk16, hbk16_spec⟩
      cases hbk16
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hbody :
            ((if block_n != 16#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let (gkk, b3) ← match req.kind with
                | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
                | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
                | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
                | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
                | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, true)
                | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
                | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)
              let threads_per_block ← if b3 = true then ok 128#u32 else ok 64#u32
              if threads_per_block > facts.max_threads_per_block then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let splits ← codegen.gemm.plan.derive_gemv_splits req.m out_n req.k block_k block_n facts.multiprocessors paired
                let i ← out_n - 1#u32
                let i1 ← i / block_n
                let n_tiles ← i1 + 1#u32
                let b4 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok true
                  | .LinearCe => ok false | .LinearCeMerge => ok false
                if b4 = true then do
                  let i2 ← i / 128#u32
                  let m_ctas ← i2 + 1#u32
                  let i3 ← lift (UScalar.cast .U64 req.m)
                  let i4 ← lift (UScalar.cast .U64 m_ctas)
                  let tot ← i3 * i4
                  let i5 ← lift (UScalar.cast .U64 core.num.U32.MAX)
                  if tot > i5 then
                    ok (core.result.Result.Ok
                      { family := facts.family, tile_m := 1#u32, tile_n := block_n, tile_k := block_k,
                        stages := 1#u32, cluster_ctas := 1#u32, uses_cta_group_2 := false,
                        warpgroups := 1#u32, threads_per_block, stage_stride_bytes := 0#u32,
                        smem_bytes := 0#u32, tmem_columns := 0#u32, tmem_turns := 1#u32,
                        grid_block_n := 1#u32, pingpong := false, persistent := false,
                        uses_clc := false, uses_tma := false, splits,
                        swizzle := codegen.ir.SwizzleMode.None, active_ctas := core.num.U32.MAX })
                  else do
                    let active_ctas ← lift (UScalar.cast .U32 tot)
                    ok (core.result.Result.Ok
                      { family := facts.family, tile_m := 1#u32, tile_n := block_n, tile_k := block_k,
                        stages := 1#u32, cluster_ctas := 1#u32, uses_cta_group_2 := false,
                        warpgroups := 1#u32, threads_per_block, stage_stride_bytes := 0#u32,
                        smem_bytes := 0#u32, tmem_columns := 0#u32, tmem_turns := 1#u32,
                        grid_block_n := 1#u32, pingpong := false, persistent := false,
                        uses_clc := false, uses_tma := false, splits,
                        swizzle := codegen.ir.SwizzleMode.None, active_ctas })
                else do
                  let i2 ← lift (UScalar.cast .U64 req.m)
                  let i3 ← lift (UScalar.cast .U64 n_tiles)
                  let i4 ← i2 * i3
                  let i5 ← lift (UScalar.cast .U64 splits)
                  let tot ← i4 * i5
                  let i6 ← lift (UScalar.cast .U64 core.num.U32.MAX)
                  if tot > i6 then
                    ok (core.result.Result.Ok
                      { family := facts.family, tile_m := 1#u32, tile_n := block_n, tile_k := block_k,
                        stages := 1#u32, cluster_ctas := 1#u32, uses_cta_group_2 := false,
                        warpgroups := 1#u32, threads_per_block, stage_stride_bytes := 0#u32,
                        smem_bytes := 0#u32, tmem_columns := 0#u32, tmem_turns := 1#u32,
                        grid_block_n := 1#u32, pingpong := false, persistent := false,
                        uses_clc := false, uses_tma := false, splits,
                        swizzle := codegen.ir.SwizzleMode.None, active_ctas := core.num.U32.MAX })
                  else do
                    let active_ctas ← lift (UScalar.cast .U32 tot)
                    ok (core.result.Result.Ok
                      { family := facts.family, tile_m := 1#u32, tile_n := block_n, tile_k := block_k,
                        stages := 1#u32, cluster_ctas := 1#u32, uses_cta_group_2 := false,
                        warpgroups := 1#u32, threads_per_block, stage_stride_bytes := 0#u32,
                        smem_bytes := 0#u32, tmem_columns := 0#u32, tmem_turns := 1#u32,
                        grid_block_n := 1#u32, pingpong := false, persistent := false,
                        uses_clc := false, uses_tma := false, splits,
                        swizzle := codegen.ir.SwizzleMode.None, active_ctas })) :
              Result (core.result.Result codegen.gemm.plan.GemmLaunchPlan codegen.gemm.plan.GemmPlanError)) ⦃ r =>
              match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
          cases hbn16 : (block_n != 16#u32)
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hbn_eq : block_n = 16#u32 := by simpa using hbn16
            have hbk_ge16 : 16 ≤ block_k.val := by scalar_tac
            have hbk_le256 : block_k.val ≤ 256 := by scalar_tac
            have hbk_mod16 : block_k.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hbk16_spec
            have hgk :
                (match req.kind with
                 | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
                 | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
                 | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
                 | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
                 | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, true)
                 | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
                 | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
                  p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .SplitKGemvMerge) ⦄ := by
              cases req.kind <;> simp
            apply WP.spec_bind hgk
            rintro ⟨gkk, b1⟩ ⟨hgkk, hb1_merge⟩
            dsimp only at hgkk hb1_merge
            have htpb :
                (if b1 = true then ok 128#u32 else ok 64#u32) ⦃ tpb =>
                  64 ≤ tpb.val ∧ tpb.val ≤ 1024 ∧ tpb.val % 64 = 0 ∧
                  (req.kind = .SplitKGemv → tpb.val = 64) ∧
                  (req.kind ≠ .SplitKGemv → 128 ≤ tpb.val ∧ tpb.val % 128 = 0) ⦄ := by
              cases b1
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                have hsg : req.kind = .SplitKGemv := by
                  rcases hkind with h | h
                  · exact h
                  · exact absurd (hb1_merge.mpr h) (by decide)
                exact ⟨by decide, by decide, by decide, fun _ => rfl, fun h => absurd hsg h⟩
              · simp only [↓reduceIte, WP.spec_ok]
                have hmg : req.kind = .SplitKGemvMerge := hb1_merge.mp rfl
                exact ⟨by decide, by decide, by decide, (fun h => by rw [hmg] at h; cases h), fun _ => ⟨by decide, by decide⟩⟩
            apply WP.spec_bind htpb
            intro threads_per_block ⟨htpb64, htpb1024, htpbmod64, htpb_sg, htpb_nsg⟩
            by_cases hgt : threads_per_block > facts.max_threads_per_block
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte]
              have htpbhw : threads_per_block.val ≤ facts.max_threads_per_block.val := by scalar_tac
              step as ⟨splits, hsp1, hsp16, _, _⟩
              step as ⟨i, hi⟩
              have hbn_pos : block_n.val = 16 := by rw [hbn_eq]; rfl
              step as ⟨i1, hi1⟩
              have hi1_hi : i1.val < 2 ^ 28 := by
                have : i.val < 2 ^ 32 := by scalar_tac
                rw [hi1, hbn_pos]; omega
              have hnt_fit : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨n_tiles, hnt_eq⟩
              have hnt_lo : 1 ≤ n_tiles.val := by omega
              have hnt_hi : n_tiles.val ≤ 2 ^ 28 := by omega
              have hgemv_ok : ∀ (act : U32), 1 ≤ act.val →
                  GemmPlanOk {
                    family := facts.family, tile_m := 1#u32, tile_n := block_n, tile_k := block_k,
                    stages := 1#u32, cluster_ctas := 1#u32, uses_cta_group_2 := false,
                    warpgroups := 1#u32, threads_per_block, stage_stride_bytes := 0#u32,
                    smem_bytes := 0#u32, tmem_columns := 0#u32, tmem_turns := 1#u32,
                    grid_block_n := 1#u32, pingpong := false, persistent := false,
                    uses_clc := false, uses_tma := false, splits,
                    swizzle := codegen.ir.SwizzleMode.None, active_ctas := act } req facts := by
                intro act hact
                have hns : ¬ (req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge) := by
                  rcases hkind with h | h <;> simp [h]
                have hns3 : ¬ (req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge ∧ req.kind ≠ .LinearCeMerge) := by
                  rcases hkind with h | h <;> simp [h]
                have hnd : req.kind ≠ .Dense := by rcases hkind with h | h <;> simp [h]
                have hngrp : ¬ (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) := by
                  rcases hkind with h | h <;> simp [h]
                have hntg : req.kind ≠ .GroupedTgmm := by rcases hkind with h | h <;> simp [h]
                have hngm : req.kind ≠ .GroupedGmm := by rcases hkind with h | h <;> simp [h]
                unfold GemmPlanOk
                dsimp only
                exact ⟨rfl, by decide, fun h => absurd ⟨h.1, h.2.1⟩ hns,
                  fun h => absurd h.1 hngm, by rw [hbn_pos]; decide, by omega,
                  by decide, by decide, fun h => absurd h hns3,
                  fun _ => ⟨rfl, rfl, rfl, rfl, rfl⟩,
                  by decide, by decide, fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl,
                  htpb64, htpb1024, htpbhw, htpbmod64,
                  fun hsg => ⟨rfl, hbn_pos, hbk_ge16, hbk_le256, hbk_mod16, htpb_sg hsg⟩,
                  htpb_nsg, Nat.zero_le _, by decide, Or.inl rfl, by decide, by decide,
                  hsp1, hsp16, fun h => absurd h hns, hact, hpdl, hclc,
                  fun h => absurd h hngrp, fun h _ _ => absurd h hntg, fun _ => rfl,
                  fun _ hd _ => absurd hd hnd, fun _ h => absurd h hntg, fun _ h _ => absurd h hngm,
                  fun _ => rfl, fun h => by cases h⟩
              have hb2 :
                  (match gkk with
                   | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                   | .SplitKGemv => ok false | .SplitKGemvMerge => ok true
                   | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
                cases gkk <;> simp only [WP.spec_ok]
              apply WP.spec_bind hb2
              intro b2 _
              cases b2
              · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
                have hm1 : (UScalar.cast .U64 req.m).val * (UScalar.cast .U64 n_tiles).val ≤ U64.max := by
                  have h1 : (UScalar.cast .U64 req.m).val ≤ U32.max := by scalar_tac
                  have h2 : (UScalar.cast .U64 n_tiles).val ≤ 2 ^ 28 := by
                    have : (UScalar.cast .U64 n_tiles).val = n_tiles.val := by scalar_tac
                    omega
                  rw [U32.max_eq, U64.max_eq] at *
                  have := Nat.mul_le_mul h1 h2; omega
                step as ⟨i4, hi4⟩
                have hm2 : i4.val * (UScalar.cast .U64 splits).val ≤ U64.max := by
                  have h1 : (UScalar.cast .U64 req.m).val ≤ 2 ^ 32 - 1 := by
                    have : (UScalar.cast .U64 req.m).val ≤ U32.max := by scalar_tac
                    rw [U32.max_eq] at this; exact this
                  have h2 : (UScalar.cast .U64 n_tiles).val ≤ 2 ^ 28 := by
                    have : (UScalar.cast .U64 n_tiles).val = n_tiles.val := by scalar_tac
                    omega
                  have h3 : (UScalar.cast .U64 splits).val ≤ 16 := by
                    have : (UScalar.cast .U64 splits).val = splits.val := by scalar_tac
                    omega
                  have h12 : i4.val ≤ (2 ^ 32 - 1) * 2 ^ 28 := by
                    rw [hi4]; exact Nat.mul_le_mul h1 h2
                  have h123 : i4.val * (UScalar.cast .U64 splits).val ≤ ((2 ^ 32 - 1) * 2 ^ 28) * 16 :=
                    Nat.mul_le_mul h12 h3
                  rw [U64.max_eq]; omega
                step as ⟨tot, htot⟩
                have htot_pos : 1 ≤ tot.val := by
                  have h1 : 1 ≤ (UScalar.cast .U64 req.m).val := by scalar_tac
                  have h2 : 1 ≤ (UScalar.cast .U64 n_tiles).val := by scalar_tac
                  have h3 : 1 ≤ (UScalar.cast .U64 splits).val := by scalar_tac
                  rw [htot, hi4]
                  exact Nat.mul_pos (Nat.mul_pos h1 h2) h3
                by_cases hbig : tot > UScalar.cast .U64 core.num.U32.MAX
                · simp only [hbig, ↓reduceIte, WP.spec_ok]
                  exact hgemv_ok core.num.U32.MAX (by simp [core.num.U32.MAX, U32.rMax])
                · simp only [hbig, ↓reduceIte, WP.spec_ok]
                  have hle : tot.val ≤ U32.max := by
                    have : tot.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
                    have hmx : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
                      have : (core.num.U32.MAX).val = U32.max := by rw [U32.max_eq]; decide
                      scalar_tac
                    omega
                  have hcast : (UScalar.cast .U32 tot).val = tot.val := by scalar_tac
                  exact hgemv_ok (UScalar.cast .U32 tot) (by omega)
              · simp only [↓reduceIte, lift, bind_ok]
                step as ⟨i2, hi2⟩
                have hi2_hi : i2.val < 2 ^ 25 := by
                  have : i.val < 2 ^ 32 := by scalar_tac
                  rw [hi2]; omega
                have hmc_fit : i2.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
                step as ⟨m_ctas, hmc_eq⟩
                have hm1 : (UScalar.cast .U64 req.m).val * (UScalar.cast .U64 m_ctas).val ≤ U64.max := by
                  have h1 : (UScalar.cast .U64 req.m).val ≤ U32.max := by scalar_tac
                  have h2 : (UScalar.cast .U64 m_ctas).val ≤ U32.max := by scalar_tac
                  rw [U32.max_eq, U64.max_eq] at *
                  have := Nat.mul_le_mul h1 h2; omega
                step as ⟨tot, htot⟩
                have htot_pos : 1 ≤ tot.val := by
                  have h1 : 1 ≤ (UScalar.cast .U64 req.m).val := by scalar_tac
                  have h2 : 1 ≤ (UScalar.cast .U64 m_ctas).val := by
                    have : (UScalar.cast .U64 m_ctas).val = m_ctas.val := by scalar_tac
                    omega
                  rw [htot]; exact Nat.mul_pos h1 h2
                by_cases hbig : tot > UScalar.cast .U64 core.num.U32.MAX
                · simp only [hbig, ↓reduceIte, WP.spec_ok]
                  exact hgemv_ok core.num.U32.MAX (by simp [core.num.U32.MAX, U32.rMax])
                · simp only [hbig, ↓reduceIte, WP.spec_ok]
                  have hle : tot.val ≤ U32.max := by
                    have : tot.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
                    have hmx : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
                      have : (core.num.U32.MAX).val = U32.max := by rw [U32.max_eq]; decide
                      scalar_tac
                    omega
                  have hcast : (UScalar.cast .U32 tot).val = tot.val := by scalar_tac
                  exact hgemv_ok (UScalar.cast .U32 tot) (by omega)
          · simp only [↓reduceIte, WP.spec_ok]
        have hsm_mx :
            (match req.scale_mode with
             | .None => ok false | .StepScales1x128 => ok false
             | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
             | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
          cases req.scale_mode <;> simp only [WP.spec_ok]
        apply WP.spec_bind hsm_mx
        intro b_mx _
        cases b_mx
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hbody
        · simp only [↓reduceIte]
          step as ⟨b_k32, _⟩
          cases b_k32
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]; exact hbody

@[step]
private theorem linear_ce_summary_scratch_bytes_spec
    (kind : codegen.gemm.plan.GemmKernelKind)
    (exec_family : codegen.legalize.NvidiaIsaFamily) (tile_m : Std.U32) :
    codegen.gemm.plan.linear_ce_summary_scratch_bytes kind exec_family tile_m ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok v =>
        (kind = .LinearCe → (exec_family = .AmpereAdaMmaSync ∨ exec_family = .BlackwellConsumerMmaTma) →
          tile_m.val * 40 ≤ v.val) ∧
        (kind ≠ .LinearCe → v.val = 0) ⦄ := by
  unfold codegen.gemm.plan.linear_ce_summary_scratch_bytes
  cases kind with
  | Dense | GroupedGmm | GroupedTgmm | SplitKGemv | SplitKGemvMerge | LinearCeMerge =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨(fun h => by cases h), fun _ => rfl⟩
  | LinearCe =>
    simp only [bind_ok, ↓reduceIte]
    cases exec_family with
    | HopperWgmmaTma | BlackwellTcgen05Tmem =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨(fun _ h => by rcases h with h | h <;> cases h), fun h => absurd rfl h⟩
    | AmpereAdaMmaSync | BlackwellConsumerMmaTma =>
      simp only [bind_ok, ↓reduceIte, lift]
      cases hm : U32.checked_mul tile_m 40#u32 with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv : v.val = tile_m.val * 40 := by
          have h40 : (40#u32).val = 40 := rfl
          rw [u32_checked_mul_some_gemm hm, h40]
        dsimp only
        apply WP.spec_bind (checked_align_up_spec v 1024#u32)
        intro o ho
        cases o with
        | none => simp only [WP.spec_ok]
        | some v1 =>
          simp only [WP.spec_ok]
          exact ⟨fun _ _ => by have := ho.2.2.1; omega, fun h => absurd rfl h⟩

@[step]
private theorem derive_plan_splits_and_ctas_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (cluster_ctas : Std.U32) (effective_persistent has_step_scales : Bool)
    (tiles_m tiles_n k_tiles : Std.U32)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 2)
    (htm1 : 1 ≤ tiles_m.val)
    (htn1 : 1 ≤ tiles_n.val) (htn_hi : tiles_n.val ≤ 2 ^ 30) :
    codegen.gemm.plan.derive_plan_splits_and_ctas req exec_family facts cluster_ctas
      effective_persistent has_step_scales tiles_m tiles_n k_tiles ⦃ res =>
      1 ≤ res.1.val ∧ res.1.val ≤ 8 ∧ 1 ≤ res.2.val ⦄ := by
  unfold codegen.gemm.plan.derive_plan_splits_and_ctas
  apply WP.spec_bind (derive_gemm_active_ctas_spec effective_persistent facts.multiprocessors
    cluster_ctas tiles_m tiles_n hcl1 hcl2 htm1 htn1 htn_hi)
  intro base_active_ctas hbase_pos
  have hcl_nz : cluster_ctas ≠ 0#u32 := by intro hz; rw [hz] at hcl1; exact absurd hcl1 (by decide)
  have hdense : ∀ (gkk : codegen.gemm.plan.GemmKernelKind) (god : codegen.gemm.plan.GemmOutputDType),
      (do
        let b1 ← match gkk with
          | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false
          | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
          | .LinearCe => ok false | .LinearCeMerge => ok false
        let can_dense_split_k ←
          if b1 = true then do
            let b2 ← match exec_family with
              | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
              | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
            if b2 = true then do
              let b3 ← match god with
                | .F32 => ok true | .Bf16 => ok false | .F16 => ok false
                | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
              if b3 = true then do
                let b4 ← match req.epilogue with
                  | .Plain => ok true | .Bias => ok false | .ResidualAdd => ok false
                  | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
                  | .ReluSq => ok false | .SwigluPacked => ok false | .GegluPacked => ok false
                if b4 = true then
                  if req.accumulate = true then ok false
                  else if has_step_scales = true then ok false
                  else if req.uses_clc = true then ok false
                  else ok (decide (k_tiles ≥ 8#u32))
                else ok false
              else ok false
            else ok false
          else ok false
        if can_dense_split_k = true then do
          let i ← facts.multiprocessors / cluster_ctas
          let splits ← codegen.gemm.plan.derive_tgmm_splits 1#u32 tiles_m tiles_n k_tiles i
          if splits ≤ 1#u32 then ok (1#u32, base_active_ctas)
          else do
            let o ← lift (U32.checked_mul tiles_m splits)
            let split_m ← match o with | none => ok tiles_m | some v => ok v
            let active_ctas ← codegen.gemm.plan.derive_gemm_active_ctas effective_persistent
              facts.multiprocessors cluster_ctas split_m tiles_n
            ok (splits, active_ctas)
        else ok (1#u32, base_active_ctas)) ⦃ res =>
        1 ≤ res.1.val ∧ res.1.val ≤ 8 ∧ 1 ≤ res.2.val ⦄ := by
    intro gkk god
    have hgk1 :
        (match gkk with
         | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false
         | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
         | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
      cases gkk <;> simp only [WP.spec_ok]
    apply WP.spec_bind hgk1
    intro b1 _
    have hcds' :
        ((if b1 = true then do
           let b2 ← match exec_family with
             | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
             | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
           if b2 = true then do
             let b3 ← match god with
               | .F32 => ok true | .Bf16 => ok false | .F16 => ok false
               | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
             if b3 = true then do
               let b4 ← match req.epilogue with
                 | .Plain => ok true | .Bias => ok false | .ResidualAdd => ok false
                 | .BiasResidualAdd => ok false | .Silu => ok false | .Gelu => ok false
                 | .ReluSq => ok false | .SwigluPacked => ok false | .GegluPacked => ok false
               if b4 = true then
                 if req.accumulate = true then ok false
                 else if has_step_scales = true then ok false
                 else if req.uses_clc = true then ok false
                 else ok (decide (k_tiles ≥ 8#u32))
               else ok false
             else ok false
           else ok false
         else ok false) : Result Bool) ⦃ _ => True ⦄ := by
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        cases god <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        cases req.epilogue <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        split_ifs <;> simp only [WP.spec_ok]
    apply WP.spec_bind hcds'
    intro can_dense_split_k _
    cases can_dense_split_k
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨by decide, by decide, hbase_pos⟩
    · simp only [↓reduceIte]
      step as ⟨i, _⟩
      step as ⟨splits, hsp1, hsp8, _, _⟩
      by_cases hle1 : splits ≤ 1#u32
      · simp only [hle1, ↓reduceIte, WP.spec_ok]
        exact ⟨by decide, by decide, hbase_pos⟩
      · simp only [hle1, ↓reduceIte, lift, bind_ok]
        have hsm :
            (match U32.checked_mul tiles_m splits with
             | none => ok tiles_m
             | some v => ok v) ⦃ sm => 1 ≤ sm.val ⦄ := by
          cases hm : U32.checked_mul tiles_m splits with
          | none => simp only [WP.spec_ok]; exact htm1
          | some v =>
            simp only [WP.spec_ok]
            have hv := u32_checked_mul_some_gemm hm
            have := Nat.mul_pos htm1 hsp1; omega
        apply WP.spec_bind hsm
        intro split_m hsm_pos
        apply WP.spec_bind (derive_gemm_active_ctas_spec effective_persistent facts.multiprocessors
          cluster_ctas split_m tiles_n hcl1 hcl2 hsm_pos htn1 htn_hi)
        intro active_ctas hact_pos
        simp only [WP.spec_ok]
        exact ⟨hsp1, hsp8, hact_pos⟩
  have hgk0 :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ _ => True ⦄ := by
    cases req.kind <;> simp only [WP.spec_ok]
  apply WP.spec_bind hgk0
  rintro ⟨gkk, b⟩ _
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdense gkk req.output_dtype
  · simp only [↓reduceIte]
    have hgod :
        (match req.output_dtype with
         | .F32 => ok (codegen.gemm.plan.GemmOutputDType.F32, true)
         | .Bf16 => ok (codegen.gemm.plan.GemmOutputDType.Bf16, false)
         | .F16 => ok (codegen.gemm.plan.GemmOutputDType.F16, false)
         | .F8E4M3 => ok (codegen.gemm.plan.GemmOutputDType.F8E4M3, false)
         | .MxFp8 => ok (codegen.gemm.plan.GemmOutputDType.MxFp8, false)
         | .NvFp4 => ok (codegen.gemm.plan.GemmOutputDType.NvFp4, false)) ⦃ _ => True ⦄ := by
      cases req.output_dtype <;> simp only [WP.spec_ok]
    apply WP.spec_bind hgod
    rintro ⟨god, b1⟩ _
    show (if b1 = true then _ else _) ⦃ _ ⦄
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdense gkk god
    · simp only [↓reduceIte]
      cases has_step_scales
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨i, _⟩
        step as ⟨splits, hsp1, hsp8, _, _⟩
        exact ⟨hsp1, hsp8, hbase_pos⟩
      · simp only [↓reduceIte]; exact hdense gkk god

@[step]
private theorem uses_blackwell_warp_spec_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily) (uses_tma : Bool) :
    codegen.gemm.plan.uses_blackwell_warp_spec req exec_family uses_tma ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.uses_blackwell_warp_spec
  cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · cases req.kind <;> simp [WP.spec_ok]
  · cases uses_tma <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    cases req.kind <;> simp only [WP.spec_ok]

@[step]
private theorem block_scale_sf_slots_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (tile_k : Std.U32) :
    codegen.gemm.plan.block_scale_sf_slots req tile_k ⦃ s => s.val ≤ 128 ⦄ := by
  unfold codegen.gemm.plan.block_scale_sf_slots
  cases req.scale_mode <;> simp [bind_ok, WP.spec_ok]
  all_goals try scalar_tac
  cases req.dtype <;> simp [bind_ok, WP.spec_ok]
  all_goals try scalar_tac
  step as ⟨slots, _⟩
  by_cases h0 : slots = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac
  · simp only [h0, ↓reduceIte]
    by_cases h128 : slots > 128#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]; scalar_tac
    · simp only [h128, ↓reduceIte, WP.spec_ok]; scalar_tac

@[step]
private theorem block_scale_smem_bytes_per_stage_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily) (uses_tma : Bool)
    (tile_n tile_k : Std.U32) :
    codegen.gemm.plan.block_scale_smem_bytes_per_stage req exec_family uses_tma tile_n tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.block_scale_smem_bytes_per_stage
  step as ⟨b⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨slots, hsl_le⟩
    by_cases h0 : slots = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]
    · simp only [h0, ↓reduceIte]
      have hsfb : (if tile_n > 128#u32 then ok 2#u32 else ok 1#u32) ⦃ s => s.val ≤ 2 ⦄ := by
        split_ifs <;> simp only [WP.spec_ok] <;> decide
      apply WP.spec_bind hsfb
      intro sfb_chunks hsfb_le
      have h1 : 1 + sfb_chunks.val ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨i, hi⟩
      have hprod : slots.val * i.val ≤ 128 * 3 := Nat.mul_le_mul hsl_le (by omega)
      have h2 : slots.val * i.val ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨i1, hi1⟩
      have h3 : i1.val * 512 ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨_, _⟩

@[step]
private theorem block_scale_tmem_cols_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (tile_n tile_k : Std.U32) :
    codegen.gemm.plan.block_scale_tmem_cols req tile_n tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.block_scale_tmem_cols
  step as ⟨b, _⟩
  have hneeds :
      (if b = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ _ => True ⦄ := by
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hneeds
  rintro ⟨gsm, needs⟩ _
  show (if needs = true then _ else _) ⦃ _ ⦄
  cases needs
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have hsfb : (if tile_n > 128#u32 then ok 2#u32 else ok 1#u32) ⦃ s => s.val ≤ 2 ⦄ := by
      split_ifs <;> simp only [WP.spec_ok] <;> decide
    apply WP.spec_bind hsfb
    intro sfb_chunks hsfb_le
    step as ⟨slots, hsl_le⟩
    have heff : (if slots = 0#u32 then ok 1#u32 else ok slots) ⦃ e => e.val ≤ 128 ⦄ := by
      by_cases h0 : slots = 0#u32
      · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
      · simp only [h0, ↓reduceIte, WP.spec_ok]; exact hsl_le
    apply WP.spec_bind heff
    intro eff_slots heff_le
    have h1 : 4 * sfb_chunks.val ≤ U32.max := by rw [U32.max_eq]; omega
    step as ⟨i, hi⟩
    have h2 : 4 + i.val ≤ U32.max := by rw [U32.max_eq]; omega
    step as ⟨i1, hi1⟩
    have hprod : eff_slots.val * i1.val ≤ 128 * 12 := Nat.mul_le_mul heff_le (by omega)
    have h3 : eff_slots.val * i1.val ≤ U32.max := by rw [U32.max_eq]; omega
    step as ⟨_, _⟩

set_option maxHeartbeats 800000 in
private theorem plan_gemm_post_swizzle_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (uses_tma : Bool) (gkk : codegen.gemm.plan.GemmKernelKind)
    (gsm : codegen.gemm.plan.GemmScaleMode)
    (nif exec_family : codegen.legalize.NvidiaIsaFamily)
    (is_tgmm has_step_scales needs_tmem_scales effective_persistent pingpong : Bool)
    (tile_m tile_n tk cta_group cluster_ctas warpgroups : U32)
    (swizzle : codegen.ir.SwizzleMode)
    (hm_pos : req.m.val > 0) (hn_pos : req.n.val > 0) (hk_pos : req.k.val > 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true)
    (hgrp_caps : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
      req.scale_mode ≠ .StepScales1x128 ∧ req.persistent = true ∧ req.uses_clc = false ∧
      (req.kind = .GroupedTgmm → req.epilogue = .Plain))
    (hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge)
    (hnot_wo : req.scale_mode ≠ .WeightOnlyMxFp8)
    (hnlcem : req.kind ≠ .LinearCeMerge)
    (hgkk : gkk = req.kind)
    (his_tgmm_iff : is_tgmm = true ↔ req.kind = .GroupedTgmm)
    (hnif : nif = facts.family)
    (hep_grp : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) → effective_persistent = true)
    (htm_ge : tile_m.val ≥ 32) (htn_ge : tile_n.val ≥ 8) (htk_pos : tk.val ≥ 1)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 2)
    (hwg12 : warpgroups.val = 1 ∨ warpgroups.val = 2)
    (hgr_cg : req.gather_mode = .GatheredRows → decide (cta_group = 2#u32) = false)
    (hnd_cg : ¬ KindAllows2Cta req.kind → decide (cta_group = 2#u32) = false)
    (hhop_facts : facts.family = .HopperWgmmaTma → cluster_ctas.val = 1)
    (hef_or : exec_family = facts.family ∨ exec_family = .AmpereAdaMmaSync)
    (hef_tma : uses_tma = true → exec_family = facts.family)
    (hlce_notma_mma : req.kind = .LinearCe → uses_tma = false → exec_family = .AmpereAdaMmaSync)
    (hdc_fp4_exec : facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
      (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → exec_family = .BlackwellTcgen05Tmem)
    (hdc_tg_exec : facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedTgmm →
      exec_family = .BlackwellTcgen05Tmem)
    (hutma_tg : req.kind = .GroupedTgmm → req.scale_mode ≠ .BlockScaledMxFp8 →
      req.scale_mode ≠ .BlockScaledNvFp4 → uses_tma = false)
    (hsw_notma : uses_tma = false → swizzle = .None)
    (hsw_tma_ok : uses_tma = true →
      (facts.family = .HopperWgmmaTma ∨ facts.family = .BlackwellTcgen05Tmem) →
      swizzle ≠ .None ∨ gemmTileBytesNat req.dtype tk.val ≤ 16) :
    (do
      let b5 ← match exec_family with
        | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
        | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false
      let threads_per_block ←
        if b5 = true then
          if is_tgmm = true then ok 128#u32 else do let i ← 1#u32 + warpgroups; i * 128#u32
        else do
          let b6 ← codegen.gemm.plan.uses_blackwell_warp_spec { req with kind := gkk, scale_mode := gsm } exec_family uses_tma
          if b6 = true then ok 256#u32 else ok 128#u32
      if threads_per_block > facts.max_threads_per_block then
        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
      else if threads_per_block > 1024#u32 then
        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
      else do
        let b6 ← match exec_family with
          | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
          | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
        if b6 = true then do
          let sf_cols ←
            if needs_tmem_scales = true then
              codegen.gemm.plan.block_scale_tmem_cols { req with kind := gkk, scale_mode := gsm } tile_n tk
            else ok 0#u32
          let r3 ← codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales tile_n sf_cols facts.max_tmem_columns
          let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
          match cf3 with
          | core.ops.control_flow.ControlFlow.Continue val2 =>
            let (raw_turns, raw_cols) := val2
            let (gkk1, tmem_turns, tmem_columns) ←
              if effective_persistent = true then ok (gkk, raw_turns, raw_cols)
              else if has_step_scales = true then ok (gkk, raw_turns, raw_cols)
              else do
                let b7 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok true
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                  | .LinearCe => ok false | .LinearCeMerge => ok false
                let (i, i1) ← if b7 = true then ok val2 else do let i2 ← if raw_cols = 32#u32 then ok 32#u32 else raw_cols / raw_turns; ok (1#u32, i2)
                ok (gkk, i, i1)
            let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
              { req with kind := gkk1, scale_mode := gsm } exec_family uses_tma tile_n tk
            let (exec_family1, eff_requested_stages) ←
              if is_tgmm = true then
                if uses_tma = true then ok (exec_family, req.requested_stages)
                else do
                  let b7 ← match exec_family with
                    | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                    | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                  let i ← if b7 = true then ok req.requested_stages
                    else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                  ok (exec_family, i)
              else ok (exec_family, req.requested_stages)
            let r4 ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
            let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
            match cf4 with
            | core.ops.control_flow.ControlFlow.Continue val3 =>
              let (stages, stage_stride_bytes, stage_smem_bytes) := val3
              let r5 ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk1 exec_family1 tile_m
              let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
              match cf5 with
              | core.ops.control_flow.ControlFlow.Continue val4 =>
                if val4 > facts.max_smem_bytes then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let smem_bytes ← if val4 > stage_smem_bytes then ok val4 else ok stage_smem_bytes
                  let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                  let i ← out_m - 1#u32
                  let i1 ← i / tile_m
                  let tiles_m ← i1 + 1#u32
                  let i2 ← out_n - 1#u32
                  let i3 ← i2 / tile_n
                  let tiles_n ← i3 + 1#u32
                  let i4 ← red_k - 1#u32
                  let i5 ← i4 / tk
                  let k_tiles ← i5 + 1#u32
                  let (splits, active_ctas) ←
                    codegen.gemm.plan.derive_plan_splits_and_ctas
                      { req with kind := gkk1, scale_mode := gsm } exec_family1
                      { facts with family := nif } cluster_ctas effective_persistent
                      has_step_scales tiles_m tiles_n k_tiles
                  let grid_block_n ←
                    if is_tgmm = true then ok 1#u32
                    else do
                      let b7 ← match gkk1 with
                        | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                        | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                        | .LinearCe => ok true | .LinearCeMerge => ok false
                      if b7 = true then ok 1#u32
                      else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                  ok (core.result.Result.Ok (some
                    ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                       uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                       stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns, grid_block_n,
                       pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                       uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
        else do
          let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
            { req with kind := gkk, scale_mode := gsm } exec_family uses_tma tile_n tk
          let (exec_family1, eff_requested_stages) ←
            if is_tgmm = true then
              if uses_tma = true then ok (exec_family, req.requested_stages)
              else do
                let b7 ← match exec_family with
                  | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                  | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                let i ← if b7 = true then ok req.requested_stages
                  else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                ok (exec_family, i)
            else ok (exec_family, req.requested_stages)
          let r3 ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
          let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
          match cf3 with
          | core.ops.control_flow.ControlFlow.Continue val2 =>
            let (stages, stage_stride_bytes, stage_smem_bytes) := val2
            let r4 ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk exec_family1 tile_m
            let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
            match cf4 with
            | core.ops.control_flow.ControlFlow.Continue val3 =>
              if val3 > facts.max_smem_bytes then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              else do
                let smem_bytes ← if val3 > stage_smem_bytes then ok val3 else ok stage_smem_bytes
                let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                let i ← out_m - 1#u32
                let i1 ← i / tile_m
                let tiles_m ← i1 + 1#u32
                let i2 ← out_n - 1#u32
                let i3 ← i2 / tile_n
                let tiles_n ← i3 + 1#u32
                let i4 ← red_k - 1#u32
                let i5 ← i4 / tk
                let k_tiles ← i5 + 1#u32
                let (splits, active_ctas) ←
                  codegen.gemm.plan.derive_plan_splits_and_ctas
                    { req with kind := gkk, scale_mode := gsm } exec_family1
                    { facts with family := nif } cluster_ctas effective_persistent
                    has_step_scales tiles_m tiles_n k_tiles
                let grid_block_n ←
                  if is_tgmm = true then ok 1#u32
                  else do
                    let b7 ← match gkk with
                      | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                      | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                      | .LinearCe => ok true | .LinearCeMerge => ok false
                    if b7 = true then ok 1#u32
                    else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                ok (core.result.Result.Ok (some
                  ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                     uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                     stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n,
                     pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                     uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
      match r with | .Err _ => True | .Ok none => True | .Ok (some p) => GemmPlanOk p req facts ⦄ := by
  have hb5_hop :
      (match exec_family with
       | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
       | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false) ⦃ _ => True ⦄ := by
    cases exec_family <;> simp only [WP.spec_ok]
  apply WP.spec_bind hb5_hop
  intro b5 _
  have htpb_spec :
      (if b5 = true then
         if is_tgmm = true then ok 128#u32 else do let i ← 1#u32 + warpgroups; i * 128#u32
       else do
         let b6 ← codegen.gemm.plan.uses_blackwell_warp_spec { req with kind := gkk, scale_mode := gsm } exec_family uses_tma
         if b6 = true then ok 256#u32 else ok 128#u32) ⦃ tpb =>
        128 ≤ tpb.val ∧ tpb.val ≤ 1024 ∧ tpb.val % 128 = 0 ⦄ := by
    cases b5
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨b6⟩
      cases b6 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
        exact ⟨by decide, by decide, by decide⟩
    · simp only [↓reduceIte]
      cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hwg_fit : 1 + warpgroups.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨iwg, hiwg⟩
        have htp_fit : iwg.val * 128 ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨tpb1, htpb1⟩
        exact ⟨by omega, by omega, by omega⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, by decide⟩
  apply WP.spec_bind htpb_spec
  intro threads_per_block ⟨htpb128, htpb1024, htpbmod128⟩
  by_cases hgt_hw : threads_per_block > facts.max_threads_per_block
  · simp only [hgt_hw, ↓reduceIte, WP.spec_ok]
  · simp only [hgt_hw, ↓reduceIte]
    have htpbhw : threads_per_block.val ≤ facts.max_threads_per_block.val := by scalar_tac
    by_cases hgt_1024 : threads_per_block > 1024#u32
    · simp only [hgt_1024, ↓reduceIte, WP.spec_ok]
    · simp only [hgt_1024, ↓reduceIte]
      have hfinish : ∀ (gkk' : codegen.gemm.plan.GemmKernelKind) (tmem_turns tmem_columns : U32),
          gkk' = req.kind →
          tmem_columns.val ≤ facts.max_tmem_columns.val → tmem_columns.val ≤ 512 →
          (tmem_turns.val = 1 ∨ tmem_turns.val = 2) →
          (facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
            (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → tmem_columns.val ≥ 32) →
          (facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedTgmm → tmem_columns.val ≥ 32) →
          (facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedGmm → uses_tma = true →
            tmem_columns.val ≥ 32) →
          (do
            let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
              { req with kind := gkk', scale_mode := gsm } exec_family uses_tma tile_n tk
            let (exec_family1, eff_requested_stages) ←
              if is_tgmm = true then
                if uses_tma = true then ok (exec_family, req.requested_stages)
                else do
                  let b7 ← match exec_family with
                    | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                    | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                  let i ← if b7 = true then ok req.requested_stages
                    else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                  ok (exec_family, i)
              else ok (exec_family, req.requested_stages)
            let r_sb ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
            let cf_sb ← core.result.Result.Insts.CoreOpsTry.branch r_sb
            match cf_sb with
            | core.ops.control_flow.ControlFlow.Continue val_sb =>
              let (stages, stage_stride_bytes, stage_smem_bytes) := val_sb
              let r_lce ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk' exec_family1 tile_m
              let cf_lce ← core.result.Result.Insts.CoreOpsTry.branch r_lce
              match cf_lce with
              | core.ops.control_flow.ControlFlow.Continue val_lce =>
                if val_lce > facts.max_smem_bytes then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let smem_bytes ← if val_lce > stage_smem_bytes then ok val_lce else ok stage_smem_bytes
                  let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                  let i ← out_m - 1#u32
                  let i1 ← i / tile_m
                  let tiles_m ← i1 + 1#u32
                  let i2 ← out_n - 1#u32
                  let i3 ← i2 / tile_n
                  let tiles_n ← i3 + 1#u32
                  let i4 ← red_k - 1#u32
                  let i5 ← i4 / tk
                  let k_tiles ← i5 + 1#u32
                  let (splits, active_ctas) ←
                    codegen.gemm.plan.derive_plan_splits_and_ctas
                      { req with kind := gkk', scale_mode := gsm } exec_family1
                      { facts with family := nif } cluster_ctas effective_persistent
                      has_step_scales tiles_m tiles_n k_tiles
                  let grid_block_n ←
                    if is_tgmm = true then ok 1#u32
                    else do
                      let b6 ← match gkk' with
                        | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                        | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                        | .LinearCe => ok true | .LinearCeMerge => ok false
                      if b6 = true then ok 1#u32
                      else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                  ok (core.result.Result.Ok (some
                    ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                       uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                       stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns, grid_block_n,
                       pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                       uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
            match r with | .Err _ => True | .Ok none => True | .Ok (some p) => GemmPlanOk p req facts ⦄ := by
        intro gkk' tmem_turns tmem_columns hgkk' htc_hw htc512 htt hdc_fp4 hdc_tg hdc_gm
        step as ⟨extra_stage_bytes⟩
        have heff_st :
            (if is_tgmm = true then
               if uses_tma = true then ok (exec_family, req.requested_stages)
               else do
                 let b7 ← match exec_family with
                   | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                   | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                 let i ← if b7 = true then ok req.requested_stages
                   else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                 ok (exec_family, i)
             else ok (exec_family, req.requested_stages)) ⦃ p => p.1 = exec_family ⦄ := by
          cases is_tgmm
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            cases uses_tma
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              all_goals split_ifs <;> simp only [bind_ok, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
        apply WP.spec_bind heff_st
        rintro ⟨exec_family1, eff_requested_stages⟩ hef1_eq
        dsimp only at hef1_eq
        subst exec_family1
        step as ⟨r_sb, hr_sb⟩
        cases r_sb with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok val_sb =>
          simp only [try_branch_ok, bind_ok]
          rcases val_sb with ⟨stages, stage_stride_bytes, stage_smem_bytes⟩
          obtain ⟨hst1, hst6, _, _, hss_pos, hss_mod, hsmem_eq, hsmem_le, _, _⟩ := hr_sb
          dsimp only at hst1 hst6 hss_pos hss_mod hsmem_eq hsmem_le
          step as ⟨r_lce, hr_lce⟩
          cases r_lce with
          | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
          | Ok val_lce =>
            simp only [try_branch_ok, bind_ok]
            obtain ⟨hval_ce, hval_0⟩ := hr_lce
            by_cases hgt_lce : val_lce > facts.max_smem_bytes
            · simp only [hgt_lce, ↓reduceIte, WP.spec_ok]
            · simp only [hgt_lce, ↓reduceIte]
              have hval_le : val_lce.val ≤ facts.max_smem_bytes.val := by scalar_tac
              have hsm_max :
                  (if val_lce > stage_smem_bytes then ok val_lce else ok stage_smem_bytes) ⦃ sm =>
                    sm.val ≥ stage_smem_bytes.val ∧ sm.val ≥ val_lce.val ∧
                    sm.val ≤ facts.max_smem_bytes.val ∧
                    (val_lce.val = 0 → sm.val = stage_smem_bytes.val) ⦄ := by
                by_cases hcmp : val_lce > stage_smem_bytes
                · simp only [hcmp, ↓reduceIte, WP.spec_ok]
                  have hgtv : stage_smem_bytes.val < val_lce.val := by scalar_tac
                  exact ⟨by omega, Nat.le_refl _, hval_le, fun h0 => by omega⟩
                · simp only [hcmp, ↓reduceIte, WP.spec_ok]
                  have hlev : val_lce.val ≤ stage_smem_bytes.val := by scalar_tac
                  exact ⟨Nat.le_refl _, hlev, hsmem_le, fun _ => trivial⟩
              apply WP.spec_bind hsm_max
              intro smem_bytes ⟨hsm_ge_stage, hsm_ge_val, hsm_le_hw, hsm_zero⟩
              have haxes :
                  (if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)) ⦃ p =>
                    p.1.val > 0 ∧ p.2.1.val > 0 ∧ p.2.2.val > 0 ⦄ := by
                cases is_tgmm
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
              have htn1 : 1 ≤ tiles_n.val := by omega
              have htn_bound : tiles_n.val ≤ 2 ^ 30 := by omega
              apply WP.spec_bind (derive_plan_splits_and_ctas_spec
                { req with kind := gkk', scale_mode := gsm } exec_family
                { facts with family := nif } cluster_ctas effective_persistent
                has_step_scales tiles_m tiles_n k_tiles hcl1 hcl2 htm1 htn1 htn_bound)
              rintro ⟨splits, active_ctas⟩ ⟨hsp1, hsp8, hact_pos⟩
              dsimp only at hsp1 hsp8 hact_pos
              have hgb_spec :
                  (if is_tgmm = true then ok 1#u32
                   else do
                     let b6 ← match gkk' with
                       | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                       | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                       | .LinearCe => ok true | .LinearCeMerge => ok false
                     if b6 = true then ok 1#u32
                     else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode) ⦃ gb =>
                    1 ≤ gb.val ∧ gb.val ≤ 16 ∧
                    (req.gather_mode = .GatheredSteps → gb.val = 1) ∧
                    ((req.kind = .GroupedTgmm ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) → gb.val = 1) ⦄ := by
                cases is_tgmm
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (his_tgmm_iff.mpr h) (by decide)
                  have hb6 :
                      (match gkk' with
                       | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                       | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                       | .LinearCe => ok true | .LinearCeMerge => ok false) ⦃ x =>
                        x = true ↔ req.kind = .LinearCe ⦄ := by
                    cases hg : gkk' <;> simp [← hgkk', hg]
                  apply WP.spec_bind hb6
                  intro b6 hb6_lce
                  cases b6
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    have hnlce : req.kind ≠ .LinearCe := fun h => absurd (hb6_lce.mpr h) (by decide)
                    step as ⟨gb, hgb1, hgb16, _, hgb_gs, _⟩
                    exact ⟨hgb1, hgb16, hgb_gs, (fun h => by rcases h with h | h | h; exact absurd h hntg; exact absurd h hnlce; exact absurd h hnlcem)⟩
                  · simp only [↓reduceIte, WP.spec_ok]
                    exact ⟨by decide, by decide, fun _ => rfl, fun _ => rfl⟩
                · simp only [↓reduceIte, WP.spec_ok]
                  exact ⟨by decide, by decide, fun _ => rfl, fun _ => rfl⟩
              apply WP.spec_bind hgb_spec
              intro grid_block_n ⟨hgb1, hgb16, hgb_gs, hgb_tg⟩
              simp only [WP.spec_ok, GemmPlanOk]
              have hreg_false : ¬ (req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge ∨ req.kind = .LinearCeMerge) := by
                intro h; rcases h with h | h | h
                · exact hnot_gemv.1 h
                · exact hnot_gemv.2 h
                · exact hnlcem h
              exact ⟨hnif, by omega, fun _ => htm_ge, fun h => absurd h.2 hnot_wo, htn_ge, htk_pos, hst1, hst6,
                fun _ => ⟨hss_pos, hss_mod, by omega,
                  fun hnl => by have h0 := hval_0 (by rw [hgkk']; exact hnl); have := hsm_zero h0; omega,
                  fun ⟨hlce, hcond⟩ => by
                    have hef_mma : exec_family = .AmpereAdaMmaSync ∨ exec_family = .BlackwellConsumerMmaTma := by
                      rcases hcond with h | h | hut
                      · rcases hef_or with he | he
                        · exact Or.inl (he.trans h)
                        · exact Or.inl he
                      · rcases hef_or with he | he
                        · exact Or.inr (he.trans h)
                        · exact Or.inl he
                      · exact Or.inl (hlce_notma_mma hlce hut)
                    have hv4 := hval_ce (by rw [hgkk']; exact hlce) hef_mma
                    omega,
                  hsm_le_hw⟩,
                fun h => absurd h hreg_false,
                hcl1, hcl2, hgr_cg, hnd_cg, hgb_gs, hgb_tg,
                by omega, htpb1024, htpbhw, by omega,
                fun h => absurd h hnot_gemv.1, fun _ => ⟨htpb128, htpbmod128⟩,
                htc_hw, htc512, htt, hgb1, hgb16, hsp1, by omega, fun _ => hsp8, hact_pos,
                hpdl, hclc,
                fun hgrp => ⟨(hgrp_caps hgrp).2.2.1, hep_grp hgrp⟩,
                fun htg hnmx hnnv => ⟨hutma_tg htg hnmx hnnv, hsw_notma (hutma_tg htg hnmx hnnv)⟩,
                hsw_notma, hdc_fp4, hdc_tg, hdc_gm, hhop_facts, hsw_tma_ok⟩
      have hb6_spec :
          (match exec_family with
           | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
           | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false) ⦃ x =>
            x = true ↔ exec_family = .BlackwellTcgen05Tmem ⦄ := by
        cases exec_family <;> simp
      apply WP.spec_bind hb6_spec
      intro b6 hb6_tc
      cases b6
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hntc : exec_family ≠ .BlackwellTcgen05Tmem := fun h => absurd (hb6_tc.mpr h) (by decide)
        exact hfinish gkk 1#u32 0#u32 hgkk (Nat.zero_le _) (by decide) (Or.inl rfl)
          (fun hfam hd hdt => absurd (hdc_fp4_exec hfam hd hdt) hntc)
          (fun hfam htg => absurd (hdc_tg_exec hfam htg) hntc)
          (fun hfam _ hut => absurd ((hef_tma hut).trans hfam) hntc)
      · simp only [↓reduceIte]
        have hsf :
            (if needs_tmem_scales = true then
               codegen.gemm.plan.block_scale_tmem_cols { req with kind := gkk, scale_mode := gsm } tile_n tk
             else ok 0#u32) ⦃ _ => True ⦄ := by
          cases needs_tmem_scales
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]; step
        apply WP.spec_bind hsf
        intro sf_cols _
        step as ⟨r3, hr3⟩
        cases r3 with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok val2 =>
          simp only [try_branch_ok, bind_ok]
          rcases val2 with ⟨raw_turns, raw_cols⟩
          obtain ⟨hrt12, hrc_hw, hrc512, hrc_valid, _⟩ := hr3
          dsimp only at hrt12 hrc_hw hrc512 hrc_valid ⊢
          have hrc_ge32 : raw_cols.val ≥ 32 := by
            rcases hrc_valid with h | h | h | h | h <;> omega
          have htmem_pick :
              (if effective_persistent = true then ok (gkk, raw_turns, raw_cols)
               else if has_step_scales = true then ok (gkk, raw_turns, raw_cols)
               else do
                 let b7 ← match gkk with
                   | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok true
                   | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                   | .LinearCe => ok false | .LinearCeMerge => ok false
                 let (i, i1) ← if b7 = true then ok (raw_turns, raw_cols)
                   else do let i2 ← if raw_cols = 32#u32 then ok 32#u32 else raw_cols / raw_turns; ok (1#u32, i2)
                 ok (gkk, i, i1)) ⦃ p =>
                p.1 = gkk ∧
                (p.2.1.val = 1 ∨ p.2.1.val = 2) ∧
                p.2.2.val ≤ facts.max_tmem_columns.val ∧
                p.2.2.val ≤ 512 ∧
                p.2.2.val ≥ 32 ⦄ := by
            cases effective_persistent
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases has_step_scales
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hb7 :
                    (match gkk with
                     | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok true
                     | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                     | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
                  cases gkk <;> simp only [WP.spec_ok]
                apply WP.spec_bind hb7
                intro b7 _
                have hpair_pick :
                    (if b7 = true then ok (raw_turns, raw_cols)
                     else do let i2 ← if raw_cols = 32#u32 then ok 32#u32 else raw_cols / raw_turns; ok (1#u32, i2)) ⦃ q =>
                      (q.1.val = 1 ∨ q.1.val = 2) ∧
                      q.2.val ≤ facts.max_tmem_columns.val ∧
                      q.2.val ≤ 512 ∧
                      q.2.val ≥ 32 ⦄ := by
                  cases b7
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    have hi2_spec :
                        (if raw_cols = 32#u32 then ok 32#u32 else raw_cols / raw_turns) ⦃ i2 =>
                          i2.val ≤ raw_cols.val ∧ i2.val ≥ 32 ⦄ := by
                      by_cases h32 : raw_cols = 32#u32
                      · simp only [h32, ↓reduceIte, WP.spec_ok]
                        have h32v : raw_cols.val = 32 := by rw [h32]; rfl
                        have h32l : (32#u32).val = 32 := rfl
                        exact ⟨by omega, by omega⟩
                      · simp only [h32, ↓reduceIte]
                        have hrt_nz : raw_turns ≠ 0#u32 := by
                          intro hz; rw [hz] at hrt12; exact absurd hrt12 (by decide)
                        have hrc_ge64 : raw_cols.val ≥ 64 := by
                          have hne : raw_cols.val ≠ 32 := by intro heq; apply h32; scalar_tac
                          rcases hrc_valid with h | h | h | h | h <;> omega
                        step as ⟨i2, hi2⟩
                        have hi2_le : i2.val ≤ raw_cols.val := by rw [hi2]; exact Nat.div_le_self _ _
                        have hi2_ge32 : i2.val ≥ 32 := by
                          rcases hrt12 with h1 | h2
                          · rw [hi2, h1, Nat.div_one]; omega
                          · rw [hi2, h2]; omega
                        exact ⟨hi2_le, hi2_ge32⟩
                    apply WP.spec_bind hi2_spec
                    intro i2 ⟨hi2_le, hi2_ge32⟩
                    simp only [WP.spec_ok]
                    have h1v : (1#u32).val = 1 := rfl
                    exact ⟨Or.inl h1v, by omega, by omega, hi2_ge32⟩
                  · simp only [↓reduceIte, WP.spec_ok]
                    exact ⟨hrt12, hrc_hw, hrc512, hrc_ge32⟩
                apply WP.spec_bind hpair_pick
                rintro ⟨i, i1⟩ ⟨h1, h2, h3, h4⟩
                dsimp only at h1 h2 h3 h4 ⊢
                exact ⟨rfl, h1, h2, h3, h4⟩
              · simp only [↓reduceIte, WP.spec_ok]
                exact ⟨by simp, hrt12, hrc_hw, hrc512, hrc_ge32⟩
            · simp only [↓reduceIte, WP.spec_ok]
              exact ⟨by simp, hrt12, hrc_hw, hrc512, hrc_ge32⟩
          apply WP.spec_bind htmem_pick
          rintro ⟨gkk1, tmem_turns, tmem_columns⟩ ⟨hgkk1_eq, htt12, htc_hw, htc512, htc_ge32⟩
          dsimp only at hgkk1_eq htt12 htc_hw htc512 htc_ge32 ⊢
          exact hfinish gkk1 tmem_turns tmem_columns (hgkk1_eq.trans hgkk) htc_hw htc512 htt12
            (fun _ _ _ => htc_ge32) (fun _ _ => htc_ge32) (fun _ _ _ => htc_ge32)

set_option maxHeartbeats 800000 in
private theorem plan_gemm_after_bq_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (uses_tma : Bool) (gkk : codegen.gemm.plan.GemmKernelKind)
    (gsm : codegen.gemm.plan.GemmScaleMode)
    (nif exec_family : codegen.legalize.NvidiaIsaFamily)
    (is_tgmm is_linear_ce_merge has_step_scales needs_tmem_scales effective_persistent pingpong : Bool)
    (tile_m tile_n tk cta_group cluster_ctas warpgroups : U32)
    (hm_pos : req.m.val > 0) (hn_pos : req.n.val > 0) (hk_pos : req.k.val > 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true)
    (hgrp_caps : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
      req.scale_mode ≠ .StepScales1x128 ∧ req.persistent = true ∧ req.uses_clc = false ∧
      (req.kind = .GroupedTgmm → req.epilogue = .Plain))
    (hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge)
    (hnot_wo : req.scale_mode ≠ .WeightOnlyMxFp8)
    (hgkk : gkk = req.kind)
    (his_tgmm_iff : is_tgmm = true ↔ req.kind = .GroupedTgmm)
    (his_lcem_iff : is_linear_ce_merge = true ↔ req.kind = .LinearCeMerge)
    (hnif : nif = facts.family)
    (hep_grp : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) → effective_persistent = true)
    (htm_ge : tile_m.val ≥ 32) (htn_ge : tile_n.val ≥ 8) (htk_pos : tk.val ≥ 1)
    (hcg_pos : cta_group.val > 0)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 2)
    (hwg12 : warpgroups.val = 1 ∨ warpgroups.val = 2)
    (hgr_cg : req.gather_mode = .GatheredRows → decide (cta_group = 2#u32) = false)
    (hnd_cg : ¬ KindAllows2Cta req.kind → decide (cta_group = 2#u32) = false)
    (hhop_facts : facts.family = .HopperWgmmaTma → cluster_ctas.val = 1)
    (hef_or : exec_family = facts.family ∨ exec_family = .AmpereAdaMmaSync)
    (hef_tma : uses_tma = true → exec_family = facts.family)
    (hlce_notma_mma : is_linear_ce_merge = false → req.kind = .LinearCe → uses_tma = false →
      exec_family = .AmpereAdaMmaSync)
    (hdc_fp4_exec : facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
      (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → exec_family = .BlackwellTcgen05Tmem)
    (hdc_tg_exec : facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedTgmm →
      exec_family = .BlackwellTcgen05Tmem)
    (hutma_tg : req.kind = .GroupedTgmm → req.scale_mode ≠ .BlockScaledMxFp8 →
      req.scale_mode ≠ .BlockScaledNvFp4 → uses_tma = false) :
    (if is_linear_ce_merge = true then
      if 128#u32 > facts.max_threads_per_block then
        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
      else do
        let i ← req.m - 1#u32
        let i1 ← i / 128#u32
        let m_ctas ← i1 + 1#u32
        ok (core.result.Result.Ok (some
          ({ family := nif, tile_m, tile_n, tile_k := tk, stages := 1#u32,
             cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
             threads_per_block := 128#u32, stage_stride_bytes := 0#u32, smem_bytes := 0#u32,
             tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
             pingpong := false, persistent := false, uses_clc := false, uses_tma := false,
             splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := m_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
    else do
      let local_m ← tile_m / cta_group
      let swizzle ← if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle_for_tile exec_family req.dtype local_m tile_n tk else ok codegen.ir.SwizzleMode.None
      if uses_tma = true then do
        let b4 ← codegen.gemm.plan.gemm_tma_swizzle_legal exec_family req.dtype tk swizzle
        if b4 = true then do
          let b5 ← match exec_family with
            | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
            | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false
          let threads_per_block ←
            if b5 = true then
              if is_tgmm = true then ok 128#u32 else do let i ← 1#u32 + warpgroups; i * 128#u32
            else do
              let b6 ← codegen.gemm.plan.uses_blackwell_warp_spec { req with kind := gkk, scale_mode := gsm } exec_family uses_tma
              if b6 = true then ok 256#u32 else ok 128#u32
          if threads_per_block > facts.max_threads_per_block then
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else if threads_per_block > 1024#u32 then
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else do
            let b6 ← match exec_family with
              | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
              | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
            if b6 = true then do
              let sf_cols ←
                if needs_tmem_scales = true then
                  codegen.gemm.plan.block_scale_tmem_cols { req with kind := gkk, scale_mode := gsm } tile_n tk
                else ok 0#u32
              let r3 ← codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales tile_n sf_cols facts.max_tmem_columns
              let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
              match cf3 with
              | core.ops.control_flow.ControlFlow.Continue val2 =>
                let (raw_turns, raw_cols) := val2
                let (gkk1, tmem_turns, tmem_columns) ←
                  if effective_persistent = true then ok (gkk, raw_turns, raw_cols)
                  else if has_step_scales = true then ok (gkk, raw_turns, raw_cols)
                  else do
                    let b7 ← match gkk with
                      | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok true
                      | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                      | .LinearCe => ok false | .LinearCeMerge => ok false
                    let (i, i1) ← if b7 = true then ok val2 else do let i2 ← if raw_cols = 32#u32 then ok 32#u32 else raw_cols / raw_turns; ok (1#u32, i2)
                    ok (gkk, i, i1)
                let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
                  { req with kind := gkk1, scale_mode := gsm } exec_family uses_tma tile_n tk
                let (exec_family1, eff_requested_stages) ←
                  if is_tgmm = true then
                    if uses_tma = true then ok (exec_family, req.requested_stages)
                    else do
                      let b7 ← match exec_family with
                        | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                        | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                      let i ← if b7 = true then ok req.requested_stages
                        else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                      ok (exec_family, i)
                  else ok (exec_family, req.requested_stages)
                let r4 ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
                let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
                match cf4 with
                | core.ops.control_flow.ControlFlow.Continue val3 =>
                  let (stages, stage_stride_bytes, stage_smem_bytes) := val3
                  let r5 ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk1 exec_family1 tile_m
                  let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
                  match cf5 with
                  | core.ops.control_flow.ControlFlow.Continue val4 =>
                    if val4 > facts.max_smem_bytes then
                      ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                    else do
                      let smem_bytes ← if val4 > stage_smem_bytes then ok val4 else ok stage_smem_bytes
                      let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                      let i ← out_m - 1#u32
                      let i1 ← i / tile_m
                      let tiles_m ← i1 + 1#u32
                      let i2 ← out_n - 1#u32
                      let i3 ← i2 / tile_n
                      let tiles_n ← i3 + 1#u32
                      let i4 ← red_k - 1#u32
                      let i5 ← i4 / tk
                      let k_tiles ← i5 + 1#u32
                      let (splits, active_ctas) ←
                        codegen.gemm.plan.derive_plan_splits_and_ctas
                          { req with kind := gkk1, scale_mode := gsm } exec_family1
                          { facts with family := nif } cluster_ctas effective_persistent
                          has_step_scales tiles_m tiles_n k_tiles
                      let grid_block_n ←
                        if is_tgmm = true then ok 1#u32
                        else do
                          let b7 ← match gkk1 with
                            | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                            | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                            | .LinearCe => ok true | .LinearCeMerge => ok false
                          if b7 = true then ok 1#u32
                          else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                      ok (core.result.Result.Ok (some
                        ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                           uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                           stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns, grid_block_n,
                           pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                           uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
                  | core.ops.control_flow.ControlFlow.Break residual =>
                    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                      (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                | core.ops.control_flow.ControlFlow.Break residual =>
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                    (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            else do
              let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
                { req with kind := gkk, scale_mode := gsm } exec_family uses_tma tile_n tk
              let (exec_family1, eff_requested_stages) ←
                if is_tgmm = true then
                  if uses_tma = true then ok (exec_family, req.requested_stages)
                  else do
                    let b7 ← match exec_family with
                      | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                      | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                    let i ← if b7 = true then ok req.requested_stages
                      else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                    ok (exec_family, i)
                else ok (exec_family, req.requested_stages)
              let r3 ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
              let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
              match cf3 with
              | core.ops.control_flow.ControlFlow.Continue val2 =>
                let (stages, stage_stride_bytes, stage_smem_bytes) := val2
                let r4 ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk exec_family1 tile_m
                let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
                match cf4 with
                | core.ops.control_flow.ControlFlow.Continue val3 =>
                  if val3 > facts.max_smem_bytes then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  else do
                    let smem_bytes ← if val3 > stage_smem_bytes then ok val3 else ok stage_smem_bytes
                    let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                    let i ← out_m - 1#u32
                    let i1 ← i / tile_m
                    let tiles_m ← i1 + 1#u32
                    let i2 ← out_n - 1#u32
                    let i3 ← i2 / tile_n
                    let tiles_n ← i3 + 1#u32
                    let i4 ← red_k - 1#u32
                    let i5 ← i4 / tk
                    let k_tiles ← i5 + 1#u32
                    let (splits, active_ctas) ←
                      codegen.gemm.plan.derive_plan_splits_and_ctas
                        { req with kind := gkk, scale_mode := gsm } exec_family1
                        { facts with family := nif } cluster_ctas effective_persistent
                        has_step_scales tiles_m tiles_n k_tiles
                    let grid_block_n ←
                      if is_tgmm = true then ok 1#u32
                      else do
                        let b7 ← match gkk with
                          | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                          | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                          | .LinearCe => ok true | .LinearCeMerge => ok false
                        if b7 = true then ok 1#u32
                        else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                    ok (core.result.Result.Ok (some
                      ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                         uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                         stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n,
                         pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                         uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
                | core.ops.control_flow.ControlFlow.Break residual =>
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                    (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
        else if req.uses_clc = true then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Ok none)
      else do
        let b4 ← match exec_family with
          | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
          | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false
        let threads_per_block ←
          if b4 = true then
            if is_tgmm = true then ok 128#u32 else do let i ← 1#u32 + warpgroups; i * 128#u32
          else do
            let b5 ← codegen.gemm.plan.uses_blackwell_warp_spec { req with kind := gkk, scale_mode := gsm } exec_family uses_tma
            if b5 = true then ok 256#u32 else ok 128#u32
        if threads_per_block > facts.max_threads_per_block then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else if threads_per_block > 1024#u32 then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else do
          let b5 ← match exec_family with
            | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
            | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
          if b5 = true then do
            let sf_cols ←
              if needs_tmem_scales = true then
                codegen.gemm.plan.block_scale_tmem_cols { req with kind := gkk, scale_mode := gsm } tile_n tk
              else ok 0#u32
            let r3 ← codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales tile_n sf_cols facts.max_tmem_columns
            let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
            match cf3 with
            | core.ops.control_flow.ControlFlow.Continue val2 =>
              let (raw_turns, raw_cols) := val2
              let (gkk1, tmem_turns, tmem_columns) ←
                if effective_persistent = true then ok (gkk, raw_turns, raw_cols)
                else if has_step_scales = true then ok (gkk, raw_turns, raw_cols)
                else do
                  let b6 ← match gkk with
                    | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok true
                    | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                    | .LinearCe => ok false | .LinearCeMerge => ok false
                  let (i, i1) ← if b6 = true then ok val2 else do let i2 ← if raw_cols = 32#u32 then ok 32#u32 else raw_cols / raw_turns; ok (1#u32, i2)
                  ok (gkk, i, i1)
              let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
                { req with kind := gkk1, scale_mode := gsm } exec_family uses_tma tile_n tk
              let (exec_family1, eff_requested_stages) ←
                if is_tgmm = true then
                  if uses_tma = true then ok (exec_family, req.requested_stages)
                  else do
                    let b6 ← match exec_family with
                      | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                      | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                    let i ← if b6 = true then ok req.requested_stages
                      else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                    ok (exec_family, i)
                else ok (exec_family, req.requested_stages)
              let r4 ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
              let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
              match cf4 with
              | core.ops.control_flow.ControlFlow.Continue val3 =>
                let (stages, stage_stride_bytes, stage_smem_bytes) := val3
                let r5 ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk1 exec_family1 tile_m
                let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
                match cf5 with
                | core.ops.control_flow.ControlFlow.Continue val4 =>
                  if val4 > facts.max_smem_bytes then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  else do
                    let smem_bytes ← if val4 > stage_smem_bytes then ok val4 else ok stage_smem_bytes
                    let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                    let i ← out_m - 1#u32
                    let i1 ← i / tile_m
                    let tiles_m ← i1 + 1#u32
                    let i2 ← out_n - 1#u32
                    let i3 ← i2 / tile_n
                    let tiles_n ← i3 + 1#u32
                    let i4 ← red_k - 1#u32
                    let i5 ← i4 / tk
                    let k_tiles ← i5 + 1#u32
                    let (splits, active_ctas) ←
                      codegen.gemm.plan.derive_plan_splits_and_ctas
                        { req with kind := gkk1, scale_mode := gsm } exec_family1
                        { facts with family := nif } cluster_ctas effective_persistent
                        has_step_scales tiles_m tiles_n k_tiles
                    let grid_block_n ←
                      if is_tgmm = true then ok 1#u32
                      else do
                        let b6 ← match gkk1 with
                          | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                          | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                          | .LinearCe => ok true | .LinearCeMerge => ok false
                        if b6 = true then ok 1#u32
                        else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                    ok (core.result.Result.Ok (some
                      ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                         uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                         stage_stride_bytes, smem_bytes, tmem_columns, tmem_turns, grid_block_n,
                         pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                         uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
                | core.ops.control_flow.ControlFlow.Break residual =>
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                    (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
          else do
            let extra_stage_bytes ← codegen.gemm.plan.block_scale_smem_bytes_per_stage
              { req with kind := gkk, scale_mode := gsm } exec_family uses_tma tile_n tk
            let (exec_family1, eff_requested_stages) ←
              if is_tgmm = true then
                if uses_tma = true then ok (exec_family, req.requested_stages)
                else do
                  let b6 ← match exec_family with
                    | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                    | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                  let i ← if b6 = true then ok req.requested_stages
                    else if req.requested_stages = 0#u32 then ok 1#u32 else ok req.requested_stages
                  ok (exec_family, i)
              else ok (exec_family, req.requested_stages)
            let r3 ← codegen.gemm.plan.derive_gemm_stage_budget_with_extra req.dtype tile_m tile_n tk cta_group has_step_scales extra_stage_bytes facts.max_smem_bytes eff_requested_stages
            let cf3 ← core.result.Result.Insts.CoreOpsTry.branch r3
            match cf3 with
            | core.ops.control_flow.ControlFlow.Continue val2 =>
              let (stages, stage_stride_bytes, stage_smem_bytes) := val2
              let r4 ← codegen.gemm.plan.linear_ce_summary_scratch_bytes gkk exec_family1 tile_m
              let cf4 ← core.result.Result.Insts.CoreOpsTry.branch r4
              match cf4 with
              | core.ops.control_flow.ControlFlow.Continue val3 =>
                if val3 > facts.max_smem_bytes then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let smem_bytes ← if val3 > stage_smem_bytes then ok val3 else ok stage_smem_bytes
                  let (out_m, out_n, red_k) ← if is_tgmm = true then ok (req.n, req.k, req.m) else ok (req.m, req.n, req.k)
                  let i ← out_m - 1#u32
                  let i1 ← i / tile_m
                  let tiles_m ← i1 + 1#u32
                  let i2 ← out_n - 1#u32
                  let i3 ← i2 / tile_n
                  let tiles_n ← i3 + 1#u32
                  let i4 ← red_k - 1#u32
                  let i5 ← i4 / tk
                  let k_tiles ← i5 + 1#u32
                  let (splits, active_ctas) ←
                    codegen.gemm.plan.derive_plan_splits_and_ctas
                      { req with kind := gkk, scale_mode := gsm } exec_family1
                      { facts with family := nif } cluster_ctas effective_persistent
                      has_step_scales tiles_m tiles_n k_tiles
                  let grid_block_n ←
                    if is_tgmm = true then ok 1#u32
                    else do
                      let b6 ← match gkk with
                        | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
                        | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                        | .LinearCe => ok true | .LinearCeMerge => ok false
                      if b6 = true then ok 1#u32
                      else codegen.gemm.plan.derive_planar_snake_band tiles_m tiles_n active_ctas req.gather_mode
                  ok (core.result.Result.Ok (some
                    ({ family := nif, tile_m, tile_n, tile_k := tk, stages, cluster_ctas,
                       uses_cta_group_2 := (cta_group = 2#u32), warpgroups, threads_per_block,
                       stage_stride_bytes, smem_bytes, tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n,
                       pingpong, persistent := effective_persistent, uses_clc := req.uses_clc,
                       uses_tma, splits, swizzle, active_ctas } : codegen.gemm.plan.GemmLaunchPlan)))
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                (Option codegen.gemm.plan.GemmLaunchPlan) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
      match r with | .Err _ => True | .Ok none => True | .Ok (some p) => GemmPlanOk p req facts ⦄ := by
  cases is_linear_ce_merge
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hnlcem : req.kind ≠ .LinearCeMerge := fun h => by
      have := his_lcem_iff.mpr h; cases this
    step as ⟨local_m, _⟩
    have hsw_spec :
        (if uses_tma = true then codegen.gemm.plan.derive_gemm_swizzle_for_tile exec_family req.dtype local_m tile_n tk
         else ok codegen.ir.SwizzleMode.None) ⦃ sw => uses_tma = false → sw = .None ⦄ := by
      cases uses_tma
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; trivial
      · simp only [↓reduceIte]
        apply WP.spec_mono (derive_gemm_swizzle_for_tile_spec exec_family req.dtype local_m tile_n tk)
        intro _ _ hf; cases hf
    apply WP.spec_bind hsw_spec
    intro swizzle hsw_notma
    cases uses_tma
    · rw [ite_eq_right Bool.false_ne_true]
      exact plan_gemm_post_swizzle_spec req facts false gkk gsm nif exec_family is_tgmm
        has_step_scales needs_tmem_scales effective_persistent pingpong
        tile_m tile_n tk cta_group cluster_ctas warpgroups swizzle
        hm_pos hn_pos hk_pos hpdl hclc hgrp_caps hnot_gemv hnot_wo hnlcem hgkk his_tgmm_iff
        hnif hep_grp htm_ge htn_ge htk_pos hcl1 hcl2 hwg12 hgr_cg hnd_cg hhop_facts
        hef_or (fun h => by cases h) (fun hlce _ => hlce_notma_mma rfl hlce rfl)
        hdc_fp4_exec hdc_tg_exec (fun _ _ _ => rfl) hsw_notma (fun h => by cases h)
    · rw [ite_eq_left rfl]
      step as ⟨b4, hb4⟩
      cases b4
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases req.uses_clc <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · rw [ite_eq_left rfl]
        have hsw_tma_ok :
            true = true →
            (facts.family = .HopperWgmmaTma ∨ facts.family = .BlackwellTcgen05Tmem) →
            swizzle ≠ .None ∨ gemmTileBytesNat req.dtype tk.val ≤ 16 := by
          intro _ hfam
          have heq : exec_family = facts.family := hef_tma rfl
          exact hb4 rfl (by rw [heq]; exact hfam)
        exact plan_gemm_post_swizzle_spec req facts true gkk gsm nif exec_family is_tgmm
          has_step_scales needs_tmem_scales effective_persistent pingpong
          tile_m tile_n tk cta_group cluster_ctas warpgroups swizzle
          hm_pos hn_pos hk_pos hpdl hclc hgrp_caps hnot_gemv hnot_wo hnlcem hgkk his_tgmm_iff
          hnif hep_grp htm_ge htn_ge htk_pos hcl1 hcl2 hwg12 hgr_cg hnd_cg hhop_facts
          hef_or hef_tma (fun _ h => by cases h)
          hdc_fp4_exec hdc_tg_exec hutma_tg hsw_notma hsw_tma_ok
  · simp only [↓reduceIte]
    have hlcem : req.kind = .LinearCeMerge := his_lcem_iff.mp rfl
    by_cases hgt : 128#u32 > facts.max_threads_per_block
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte]
      have htpbhw : (128#u32).val ≤ facts.max_threads_per_block.val := by scalar_tac
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      have hi1_hi : i1.val < 2 ^ 25 := by
        have : i.val < 2 ^ 32 := by scalar_tac
        rw [hi1]; omega
      have hmc_fit : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨m_ctas, hmc_eq⟩
      simp only [GemmPlanOk]
      exact ⟨hnif, by omega, fun _ => htm_ge, fun h => absurd h.2 hnot_wo, htn_ge, htk_pos, by decide, by decide,
        fun h => absurd hlcem h.2.2,
        fun _ => ⟨rfl, rfl, trivial, trivial, trivial⟩,
        by decide, by decide, fun _ => trivial, fun _ => trivial, fun _ => rfl, fun _ => rfl,
        by decide, by decide, htpbhw, by decide,
        (fun h => by rw [hlcem] at h; cases h), fun _ => ⟨by decide, by decide⟩,
        Nat.zero_le _, by decide, Or.inl rfl, by decide, by decide,
        by decide, by decide, fun _ => by decide, by omega,
        hpdl, hclc,
        (fun h => by rw [hlcem] at h; rcases h with h | h <;> cases h),
        (fun h _ _ => by rw [hlcem] at h; cases h),
        fun _ => trivial,
        (fun _ h _ => by rw [hlcem] at h; cases h),
        (fun _ h => by rw [hlcem] at h; cases h),
        (fun _ h _ => by rw [hlcem] at h; cases h),
        fun _ => rfl, fun h => by cases h⟩

set_option maxHeartbeats 800000 in
private theorem plan_gemm_for_tma_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (uses_tma : Bool)
    (hm_pos : req.m.val > 0) (hn_pos : req.n.val > 0) (hk_pos : req.k.val > 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true)
    (hgrp_caps : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
      req.scale_mode ≠ .StepScales1x128 ∧ req.persistent = true ∧ req.uses_clc = false ∧
      (req.kind = .GroupedTgmm → req.epilogue = .Plain))
    (hlce_caps : (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
      req.accumulate = false ∧ req.uses_clc = false ∧
      req.output_dtype = .F32 ∧ req.scale_mode = .None ∧
      req.dtype ≠ .NvFp4 ∧ req.dtype ≠ .MxFp4 ∧
      (req.kind = .LinearCeMerge → req.epilogue = .Plain))
    (hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge)
    (hnot_wo : req.scale_mode ≠ .WeightOnlyMxFp8)
    (hutma_tg : req.kind = .GroupedTgmm → req.scale_mode ≠ .BlockScaledMxFp8 →
      req.scale_mode ≠ .BlockScaledNvFp4 → uses_tma = false) :
    codegen.gemm.plan.plan_gemm_for_tma req facts uses_tma ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok none => True
      | .Ok (some p) => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.plan_gemm_for_tma
  have his_tgmm :
      (match req.kind with
       | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
       | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
       | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, true)
       | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
       | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
       | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
       | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .GroupedTgmm) ⦄ := by
    cases req.kind <;> simp
  apply WP.spec_bind his_tgmm
  rintro ⟨gkk, is_tgmm⟩ ⟨hgkk, his_tgmm_iff⟩
  dsimp only at hgkk his_tgmm_iff
  have his_lcem :
      (match gkk with
       | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
       | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
       | .LinearCe => ok false | .LinearCeMerge => ok true) ⦃ x =>
        x = true ↔ req.kind = .LinearCeMerge ⦄ := by
    cases hg : gkk <;> simp [← hgkk, hg]
  apply WP.spec_bind his_lcem
  intro is_linear_ce_merge his_lcem_iff
  step as ⟨is_fp4, his_fp4⟩
  have hnts :
      (if is_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)) ⦃ _ => True ⦄ := by
    cases is_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hnts
  rintro ⟨gsm, needs_tmem_scales⟩ _
  have hss :
      (match gsm with
       | .None => ok false | .StepScales1x128 => ok true
       | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
       | .WeightOnlyMxFp8 => ok false) ⦃ _ => True ⦄ := by
    cases gsm <;> simp only [WP.spec_ok]
  apply WP.spec_bind hss
  intro has_step_scales _
  have hb_lce :
      (match gkk with
       | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
       | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
       | .LinearCe => ok true | .LinearCeMerge => ok true) ⦃ x =>
        x = true ↔ (req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) ⦄ := by
    cases hg : gkk <;> simp [← hgkk, hg]
  apply WP.spec_bind hb_lce
  intro b_lce hb_lce_iff
  have hep :
      (if b_lce = true then ok false
       else if req.persistent = true then ok true else ok req.uses_clc) ⦃ ep =>
        ((req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) → ep = true) ⦄ := by
    cases b_lce
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases hp_b : req.persistent
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        intro hgrp; have hpt := (hgrp_caps hgrp).2.1; rw [hp_b] at hpt; cases hpt
      · simp only [↓reduceIte, WP.spec_ok]; intro _; trivial
    · simp only [↓reduceIte, WP.spec_ok]
      intro hgrp
      have hlce := hb_lce_iff.mp rfl
      rcases hgrp with h | h <;> rcases hlce with h1 | h1 <;> (rw [h] at h1; cases h1)
  apply WP.spec_bind hep
  intro effective_persistent hep_grp
  have hfam_m :
      (match facts.family with
       | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
       | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
       | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
       | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ p =>
        p.1 = facts.family ∧ (p.2 = true ↔ facts.family = .BlackwellTcgen05Tmem) ⦄ := by
    cases facts.family <;> simp
  apply WP.spec_bind hfam_m
  rintro ⟨nif, b1⟩ ⟨hnif, hb1_bw⟩
  dsimp only at hnif hb1_bw
  have hkeep_dc :
      (if b1 = true then
         if is_tgmm = true then ok true
         else ok is_fp4
       else ok false) ⦃ kdc =>
        kdc = true ↔
          (facts.family = .BlackwellTcgen05Tmem ∧
           (req.kind = .GroupedTgmm ∨ is_fp4 = true)) ⦄ := by
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨(fun h => by cases h), fun ⟨hf, _⟩ => absurd (hb1_bw.mpr hf) (by decide)⟩
    · simp only [↓reduceIte]
      have hbw : facts.family = .BlackwellTcgen05Tmem := hb1_bw.mp rfl
      cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (his_tgmm_iff.mpr h) (by decide)
        exact ⟨fun hf4 => ⟨hbw, Or.inr hf4⟩, fun ⟨_, h⟩ => h.elim (fun h1 => absurd h1 hntg) id⟩
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨fun _ => ⟨hbw, Or.inl (his_tgmm_iff.mp rfl)⟩, fun _ => trivial⟩
  apply WP.spec_bind hkeep_dc
  intro keep_dc_tcgen05 hkeep_dc_iff
  have hb2 :
      (match nif with
       | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
       | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false) ⦃ x =>
        x = true ↔ facts.family = .HopperWgmmaTma ⦄ := by
    cases hnf : nif <;> simp [← hnif, hnf]
  apply WP.spec_bind hb2
  intro b2 hb2_hop
  have hkeep_hop :
      (if b2 = true then ok is_tgmm else ok false) ⦃ khw =>
        khw = true → req.kind = .GroupedTgmm ⦄ := by
    cases b2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte, WP.spec_ok]; exact his_tgmm_iff.mp
  apply WP.spec_bind hkeep_hop
  intro keep_hopper_wgmma hkeep_hop_tg
  have hef :
      (if is_linear_ce_merge = true then ok nif
       else if uses_tma = true then ok nif
       else if keep_dc_tcgen05 = true then ok nif
       else if keep_hopper_wgmma = true then ok nif
       else ok codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync) ⦃ ef =>
        (ef = facts.family ∨ ef = .AmpereAdaMmaSync) ∧
        (uses_tma = true → ef = facts.family) ∧
        (keep_dc_tcgen05 = true → ef = facts.family) ∧
        (is_linear_ce_merge = false → uses_tma = false → keep_dc_tcgen05 = false →
          keep_hopper_wgmma = false → ef = .AmpereAdaMmaSync) ⦄ := by
    cases is_linear_ce_merge
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases uses_tma
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases keep_dc_tcgen05
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases keep_hopper_wgmma
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨Or.inr trivial, (fun h => by cases h), (fun h => by cases h), fun _ _ _ _ => trivial⟩
          · simp only [↓reduceIte, WP.spec_ok]
            exact ⟨Or.inl hnif, (fun h => by cases h), (fun h => by cases h), fun _ _ _ h => by cases h⟩
        · simp only [↓reduceIte, WP.spec_ok]
          exact ⟨Or.inl hnif, (fun h => by cases h), fun _ => hnif, fun _ _ h _ => by cases h⟩
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨Or.inl hnif, fun _ => hnif, fun _ => hnif, fun _ h _ _ => by cases h⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨Or.inl hnif, fun _ => hnif, fun _ => hnif, fun h _ _ _ => by cases h⟩
  apply WP.spec_bind hef
  intro exec_family ⟨hef_or, hef_tma, hef_dc, hef_fallback⟩
  have hfacts_eq : { facts with family := nif } = facts := by
    cases facts; rw [hnif]
  step as ⟨r, hr⟩
  cases r with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tk =>
    simp only [try_branch_ok, bind_ok]
    have htk_pos : tk.val ≥ 1 := hr
    step as ⟨r1, hr1⟩
    cases r1 with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok val1 =>
      simp only [try_branch_ok, bind_ok]
      rcases val1 with ⟨tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong⟩
      obtain ⟨htm_ge, htn_ge, hcg12, hcl1, hcl2, hwg12, hcg_gr, hcg_nd, hhop_cl⟩ := hr1
      dsimp only at htm_ge htn_ge hcg12 hcl1 hcl2 hwg12 hcg_gr hcg_nd hhop_cl
      have hcg_pos : cta_group.val > 0 := by omega
      have hgr_cg : req.gather_mode = .GatheredRows → decide (cta_group = 2#u32) = false := by
        intro hgr
        have h1 := hcg_gr hgr
        have hne : cta_group ≠ 2#u32 := by intro heq; rw [heq] at h1; exact absurd h1 (by decide)
        exact decide_eq_false hne
      have hnd_cg : ¬ KindAllows2Cta req.kind → decide (cta_group = 2#u32) = false := by
        intro hnd
        have h1 := hcg_nd (by rw [hgkk]; exact hnd)
        have hne : cta_group ≠ 2#u32 := by intro heq; rw [heq] at h1; exact absurd h1 (by decide)
        exact decide_eq_false hne
      have hhop_facts : facts.family = .HopperWgmmaTma → cluster_ctas.val = 1 := by
        intro hhf
        rcases hef_or with h | h
        · exact hhop_cl (Or.inl (h.trans hhf))
        · exact hhop_cl (Or.inr h)
      have hlce_notma_mma : is_linear_ce_merge = false → req.kind = .LinearCe → uses_tma = false →
          exec_family = .AmpereAdaMmaSync := by
        intro hlc_f hlce hut_f
        have hnot_fp4 : is_fp4 = false := by
          have ⟨_, _, _, _, hnv, hmx, _⟩ := hlce_caps (Or.inl hlce)
          cases hfp : is_fp4 with
          | false => rfl
          | true =>
            rcases his_fp4.mp hfp with h1 | h1
            · exact absurd h1 hnv
            · exact absurd h1 hmx
        have hntg : req.kind ≠ .GroupedTgmm := by rw [hlce]; intro h; cases h
        have hkdc_f : keep_dc_tcgen05 = false := by
          cases hk : keep_dc_tcgen05 with
          | false => rfl
          | true =>
            rcases (hkeep_dc_iff.mp hk).2 with h1 | h2
            · exact absurd h1 hntg
            · rw [hnot_fp4] at h2; cases h2
        have hkhop_f : keep_hopper_wgmma = false := by
          cases hk : keep_hopper_wgmma with
          | false => rfl
          | true => exact absurd (hkeep_hop_tg hk) hntg
        exact hef_fallback hlc_f hut_f hkdc_f hkhop_f
      have hdc_fp4_exec : facts.family = .BlackwellTcgen05Tmem → req.kind = .Dense →
          (req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) → exec_family = .BlackwellTcgen05Tmem := by
        intro hfam _ hdt
        exact (hef_dc (hkeep_dc_iff.mpr ⟨hfam, Or.inr (his_fp4.mpr hdt)⟩)).trans hfam
      have hdc_tg_exec : facts.family = .BlackwellTcgen05Tmem → req.kind = .GroupedTgmm →
          exec_family = .BlackwellTcgen05Tmem := by
        intro hfam htg
        exact (hef_dc (hkeep_dc_iff.mpr ⟨hfam, Or.inl htg⟩)).trans hfam
      have hb3 :
          (match gkk with
           | .Dense => ok true | .GroupedGmm => ok false | .GroupedTgmm => ok false
           | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
           | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
        cases gkk <;> simp only [WP.spec_ok]
      apply WP.spec_bind hb3
      intro b3 _
      cases b3
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact plan_gemm_after_bq_spec req facts uses_tma gkk gsm nif exec_family is_tgmm
          is_linear_ce_merge has_step_scales needs_tmem_scales effective_persistent pingpong
          tile_m tile_n tk cta_group cluster_ctas warpgroups
          hm_pos hn_pos hk_pos hpdl hclc hgrp_caps hnot_gemv hnot_wo hgkk his_tgmm_iff his_lcem_iff
          hnif hep_grp htm_ge htn_ge htk_pos hcg_pos hcl1 hcl2 hwg12 hgr_cg hnd_cg hhop_facts
          hef_or hef_tma hlce_notma_mma hdc_fp4_exec hdc_tg_exec hutma_tg
      · simp only [↓reduceIte]
        apply WP.spec_bind (check_gemm_block_quant_tile_spec exec_family req.epilogue req.output_dtype tile_n cta_group hcg_pos)
        intro r2 _
        cases r2 with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok _ =>
          simp only [try_branch_ok, bind_ok]
          exact plan_gemm_after_bq_spec req facts uses_tma gkk gsm nif exec_family is_tgmm
            is_linear_ce_merge has_step_scales needs_tmem_scales effective_persistent pingpong
            tile_m tile_n tk cta_group cluster_ctas warpgroups
            hm_pos hn_pos hk_pos hpdl hclc hgrp_caps hnot_gemv hnot_wo hgkk his_tgmm_iff his_lcem_iff
            hnif hep_grp htm_ge htn_ge htk_pos hcg_pos hcl1 hcl2 hwg12 hgr_cg hnd_cg hhop_facts
            hef_or hef_tma hlce_notma_mma hdc_fp4_exec hdc_tg_exec hutma_tg

set_option maxHeartbeats 800000 in
@[step]
private theorem plan_weight_only_mxfp8_gmm_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (hgm : req.kind = .GroupedGmm)
    (hwo : req.scale_mode = .WeightOnlyMxFp8)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true) :
    codegen.gemm.plan.plan_weight_only_mxfp8_gmm req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.plan_weight_only_mxfp8_gmm
  have htm_s : (if req.requested_tile_m > 0#u32 then ok req.requested_tile_m else ok 16#u32) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind htm_s
  intro tile_m _
  cases htm16 : (tile_m != 16#u32)
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have htm_eq : tile_m.val = 16 := by
      have : tile_m = 16#u32 := by simpa using htm16
      rw [this]; rfl
    step as ⟨is_gated, _⟩
    have htn_s :
        (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n
         else if is_gated = true then ok 64#u32
         else if req.n ≤ 32#u32 then ok 32#u32 else ok 64#u32) ⦃ _ => True ⦄ := by
      split_ifs <;> simp only [WP.spec_ok]
    apply WP.spec_bind htn_s
    intro tile_n _
    have hcore : ∀ (tile_k : U32),
        (tile_n.val = 32 ∨ tile_n.val = 64) → (tile_k.val = 32 ∨ tile_k.val = 64) →
        (if 128#u32 > facts.max_threads_per_block then
          ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else do
          let i ← tile_m * tile_k
          let a_bytes ← i * 2#u32
          let w_codes_bytes ← tile_n * tile_k
          let i1 ← tile_k / 32#u32
          let w_scales_bytes ← tile_n * i1
          let i2 ← a_bytes + w_codes_bytes
          let raw_stage ← i2 + w_scales_bytes
          let o ← codegen.ir.checked_align_up raw_stage 1024#u32
          match o with
          | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
          | some v =>
            if req.requested_stages > 0#u32 then
              if req.requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              else do
                let i3 ← v * req.requested_stages
                let total ← i3 + 1024#u32
                if total > facts.max_smem_bytes then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let smem_bytes ← i3 + 1024#u32
                  if facts.multiprocessors = 0#u32 then
                    ok (core.result.Result.Ok
                      ({ family := facts.family, tile_m, tile_n, tile_k, stages := req.requested_stages,
                         cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                         threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                         tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                         pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                         splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := 1#u32 } : codegen.gemm.plan.GemmLaunchPlan))
                  else
                    ok (core.result.Result.Ok
                      ({ family := facts.family, tile_m, tile_n, tile_k, stages := req.requested_stages,
                         cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                         threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                         tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                         pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                         splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := facts.multiprocessors } : codegen.gemm.plan.GemmLaunchPlan))
            else if facts.max_smem_bytes ≤ 1024#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
            else do
              let i3 ← facts.max_smem_bytes - 1024#u32
              let max_fit ← i3 / v
              if max_fit < 2#u32 then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              else do
                let stages ← if max_fit > codegen.gemm.plan.GEMM_MAX_STAGES then ok codegen.gemm.plan.GEMM_MAX_STAGES else ok max_fit
                let i4 ← v * stages
                let smem_bytes ← i4 + 1024#u32
                if facts.multiprocessors = 0#u32 then
                  ok (core.result.Result.Ok
                    ({ family := facts.family, tile_m, tile_n, tile_k, stages,
                       cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                       threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                       tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                       pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                       splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := 1#u32 } : codegen.gemm.plan.GemmLaunchPlan))
                else
                  ok (core.result.Result.Ok
                    ({ family := facts.family, tile_m, tile_n, tile_k, stages,
                       cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                       threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                       tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                       pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                       splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := facts.multiprocessors } : codegen.gemm.plan.GemmLaunchPlan))) ⦃ r =>
          match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
      intro tile_k htn_v htk_v
      by_cases hgt : 128#u32 > facts.max_threads_per_block
      · simp only [hgt, ↓reduceIte, WP.spec_ok]
      · simp only [hgt, ↓reduceIte]
        have htpbhw : (128#u32).val ≤ facts.max_threads_per_block.val := by scalar_tac
        have htm_tk_lo : 1 ≤ tile_m.val * tile_k.val := by
          rcases htk_v with h | h <;> rw [htm_eq, h] <;> decide
        have htm_tk_hi : tile_m.val * tile_k.val ≤ 16 * 64 := by
          rcases htk_v with h | h <;> rw [htm_eq, h] <;> decide
        have htn_tk_hi : tile_n.val * tile_k.val ≤ 64 * 64 := by
          rcases htn_v with h1 | h1 <;> rcases htk_v with h2 | h2 <;> rw [h1, h2] <;> decide
        have h1 : tile_m.val * tile_k.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨i, hi⟩
        have h2 : i.val * 2 ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨a_bytes, hab⟩
        have h3 : tile_n.val * tile_k.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨w_codes_bytes, hwc⟩
        step as ⟨i1, hi1⟩
        have hi1_le : i1.val ≤ 2 := by
          rw [hi1]; rcases htk_v with h | h <;> rw [h] <;> decide
        have htn_i1_hi : tile_n.val * i1.val ≤ 64 * 2 := Nat.mul_le_mul (by omega) hi1_le
        have h4 : tile_n.val * i1.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨w_scales_bytes, hws⟩
        have h5 : a_bytes.val + w_codes_bytes.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨i2, hi2⟩
        have h6 : i2.val + w_scales_bytes.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨raw_stage, hrs⟩
        have hrs_pos : 1 ≤ raw_stage.val := by omega
        have hrs_le : raw_stage.val ≤ 6272 := by omega
        apply WP.spec_bind (checked_align_up_spec raw_stage 1024#u32)
        intro o ho
        cases o with
        | none => simp only [WP.spec_ok]
        | some v =>
          have hv_ge : raw_stage.val ≤ v.val := ho.2.2.1
          have hv_lt : v.val < raw_stage.val + 1024 := ho.2.2.2.1
          have hv_mod : v.val % 1024 = 0 := ho.2.2.2.2
          have hv_pos : v.val > 0 := by omega
          have hv_le : v.val ≤ 7168 := by omega
          have hmk_ok : ∀ (st sm act : U32),
              1 ≤ st.val → st.val ≤ 6 →
              sm.val = v.val * st.val + 1024 → sm.val ≤ facts.max_smem_bytes.val →
              1 ≤ act.val →
              GemmPlanOk {
                family := facts.family, tile_m, tile_n, tile_k, stages := st,
                cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes := sm,
                tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := act } req facts := by
            intro st sm act hst1 hst6 hsm_eq hsm_le hact1
            unfold GemmPlanOk; dsimp only
            exact ⟨rfl, by omega, (fun h => absurd hwo h.2.2), (fun _ => ⟨htm_eq, htn_v, htk_v⟩),
              by omega, by omega, hst1, hst6,
              (fun _ => ⟨hv_pos, hv_mod, by omega, (fun _ => hsm_eq), (fun h => by rw [hgm] at h; cases h.1), hsm_le⟩),
              (fun h => by rw [hgm] at h; rcases h with h | h | h <;> cases h),
              by decide, by decide, (fun _ => rfl), (fun _ => rfl), (fun _ => rfl), (fun _ => rfl),
              by decide, by decide, htpbhw, by decide,
              (fun h => by rw [hgm] at h; cases h), (fun _ => ⟨by decide, by decide⟩),
              Nat.zero_le _, by decide, Or.inl rfl, by decide, by decide,
              by decide, by decide, (fun _ => by decide), hact1, hpdl, hclc,
              (fun _ => ⟨rfl, rfl⟩), (fun h _ _ => by rw [hgm] at h; cases h), (fun _ => rfl),
              (fun _ h _ => by rw [hgm] at h; cases h), (fun _ h => by rw [hgm] at h; cases h),
              (fun _ _ h => by cases h), (fun _ => rfl), (fun h => by cases h)⟩
          by_cases hrp : req.requested_stages > 0#u32
          · simp only [hrp, ↓reduceIte]
            by_cases hrmax : req.requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES
            · simp only [hrmax, ↓reduceIte, WP.spec_ok]
            · simp only [hrmax, ↓reduceIte]
              have hr1 : 1 ≤ req.requested_stages.val := by scalar_tac
              have hr6 : req.requested_stages.val ≤ 6 := by
                have hle : req.requested_stages.val ≤ codegen.gemm.plan.GEMM_MAX_STAGES.val := by scalar_tac
                have h6 : codegen.gemm.plan.GEMM_MAX_STAGES.val = 6 := by simp [codegen.gemm.plan.GEMM_MAX_STAGES]
                omega
              have hprod_req : v.val * req.requested_stages.val ≤ 7168 * 6 := Nat.mul_le_mul hv_le hr6
              have hm_fit : v.val * req.requested_stages.val ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨i3, hi3⟩
              have ha_fit : i3.val + 1024 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨total, htot⟩
              by_cases hbig : total > facts.max_smem_bytes
              · simp only [hbig, ↓reduceIte, WP.spec_ok]
              · simp only [hbig, ↓reduceIte]
                have htot_le : total.val ≤ facts.max_smem_bytes.val := by scalar_tac
                step as ⟨smem_bytes, hsm_eq⟩
                by_cases hmp0 : facts.multiprocessors = 0#u32
                · simp only [hmp0, ↓reduceIte, WP.spec_ok]
                  exact hmk_ok req.requested_stages smem_bytes 1#u32 hr1 hr6 (by omega) (by omega) (by decide)
                · simp only [hmp0, ↓reduceIte, WP.spec_ok]
                  have hmp1 : 1 ≤ facts.multiprocessors.val := by scalar_tac
                  exact hmk_ok req.requested_stages smem_bytes facts.multiprocessors hr1 hr6 (by omega) (by omega) hmp1
          · simp only [hrp, ↓reduceIte]
            by_cases hsm_lo : facts.max_smem_bytes ≤ 1024#u32
            · simp only [hsm_lo, ↓reduceIte, WP.spec_ok]
            · simp only [hsm_lo, ↓reduceIte]
              step as ⟨i3, hi3⟩
              step as ⟨max_fit, hmf⟩
              by_cases hmf2 : max_fit < 2#u32
              · simp only [hmf2, ↓reduceIte, WP.spec_ok]
              · simp only [hmf2, ↓reduceIte]
                have hmf_ge2 : 2 ≤ max_fit.val := by scalar_tac
                have h6 : codegen.gemm.plan.GEMM_MAX_STAGES.val = 6 := by simp [codegen.gemm.plan.GEMM_MAX_STAGES]
                have hst_s :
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
                apply WP.spec_bind hst_s
                intro stages ⟨hst2, hst6, hst_le⟩
                have hprod_le : v.val * stages.val ≤ i3.val := by
                  have ha : v.val * stages.val ≤ v.val * max_fit.val := Nat.mul_le_mul_left v.val hst_le
                  have hb : v.val * (i3.val / v.val) ≤ i3.val := Nat.mul_div_le i3.val v.val
                  rw [hmf] at ha; exact le_trans ha hb
                have hsm_max : facts.max_smem_bytes.val ≤ U32.max := by scalar_tac
                have hm_fit : v.val * stages.val ≤ U32.max := by omega
                step as ⟨i4, hi4⟩
                have ha_fit : i4.val + 1024 ≤ U32.max := by omega
                step as ⟨smem_bytes, hsm_eq⟩
                by_cases hmp0 : facts.multiprocessors = 0#u32
                · simp only [hmp0, ↓reduceIte, WP.spec_ok]
                  exact hmk_ok stages smem_bytes 1#u32 (by omega) hst6 (by omega) (by omega) (by decide)
                · simp only [hmp0, ↓reduceIte, WP.spec_ok]
                  have hmp1 : 1 ≤ facts.multiprocessors.val := by scalar_tac
                  exact hmk_ok stages smem_bytes facts.multiprocessors (by omega) hst6 (by omega) (by omega) hmp1
    have htk_tail : (tile_n.val = 32 ∨ tile_n.val = 64) →
        (do
          let tile_k ← if req.requested_tile_k > 0#u32 then ok req.requested_tile_k
            else if req.k ≥ 64#u32 then ok 64#u32 else ok 32#u32
          if tile_k != 32#u32 then
            if tile_k != 64#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else
              if 128#u32 > facts.max_threads_per_block then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else do
                let i ← tile_m * tile_k
                let a_bytes ← i * 2#u32
                let w_codes_bytes ← tile_n * tile_k
                let i1 ← tile_k / 32#u32
                let w_scales_bytes ← tile_n * i1
                let i2 ← a_bytes + w_codes_bytes
                let raw_stage ← i2 + w_scales_bytes
                let o ← codegen.ir.checked_align_up raw_stage 1024#u32
                match o with
                | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                | some v =>
                  if req.requested_stages > 0#u32 then
                    if req.requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES then
                      ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                    else do
                      let i3 ← v * req.requested_stages
                      let total ← i3 + 1024#u32
                      if total > facts.max_smem_bytes then
                        ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                      else do
                        let smem_bytes ← i3 + 1024#u32
                        if facts.multiprocessors = 0#u32 then
                          ok (core.result.Result.Ok
                            ({ family := facts.family, tile_m, tile_n, tile_k, stages := req.requested_stages,
                               cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                               threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                               tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                               pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                               splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := 1#u32 } : codegen.gemm.plan.GemmLaunchPlan))
                        else
                          ok (core.result.Result.Ok
                            ({ family := facts.family, tile_m, tile_n, tile_k, stages := req.requested_stages,
                               cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                               threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                               tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                               pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                               splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := facts.multiprocessors } : codegen.gemm.plan.GemmLaunchPlan))
                  else if facts.max_smem_bytes ≤ 1024#u32 then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  else do
                    let i3 ← facts.max_smem_bytes - 1024#u32
                    let max_fit ← i3 / v
                    if max_fit < 2#u32 then
                      ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                    else do
                      let stages ← if max_fit > codegen.gemm.plan.GEMM_MAX_STAGES then ok codegen.gemm.plan.GEMM_MAX_STAGES else ok max_fit
                      let i4 ← v * stages
                      let smem_bytes ← i4 + 1024#u32
                      if facts.multiprocessors = 0#u32 then
                        ok (core.result.Result.Ok
                          ({ family := facts.family, tile_m, tile_n, tile_k, stages,
                             cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                             threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                             tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                             pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                             splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := 1#u32 } : codegen.gemm.plan.GemmLaunchPlan))
                      else
                        ok (core.result.Result.Ok
                          ({ family := facts.family, tile_m, tile_n, tile_k, stages,
                             cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                             threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                             tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                             pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                             splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := facts.multiprocessors } : codegen.gemm.plan.GemmLaunchPlan))
          else
            if 128#u32 > facts.max_threads_per_block then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let i ← tile_m * tile_k
              let a_bytes ← i * 2#u32
              let w_codes_bytes ← tile_n * tile_k
              let i1 ← tile_k / 32#u32
              let w_scales_bytes ← tile_n * i1
              let i2 ← a_bytes + w_codes_bytes
              let raw_stage ← i2 + w_scales_bytes
              let o ← codegen.ir.checked_align_up raw_stage 1024#u32
              match o with
              | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              | some v =>
                if req.requested_stages > 0#u32 then
                  if req.requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  else do
                    let i3 ← v * req.requested_stages
                    let total ← i3 + 1024#u32
                    if total > facts.max_smem_bytes then
                      ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                    else do
                      let smem_bytes ← i3 + 1024#u32
                      if facts.multiprocessors = 0#u32 then
                        ok (core.result.Result.Ok
                          ({ family := facts.family, tile_m, tile_n, tile_k, stages := req.requested_stages,
                             cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                             threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                             tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                             pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                             splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := 1#u32 } : codegen.gemm.plan.GemmLaunchPlan))
                      else
                        ok (core.result.Result.Ok
                          ({ family := facts.family, tile_m, tile_n, tile_k, stages := req.requested_stages,
                             cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                             threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                             tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                             pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                             splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := facts.multiprocessors } : codegen.gemm.plan.GemmLaunchPlan))
                else if facts.max_smem_bytes ≤ 1024#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                else do
                  let i3 ← facts.max_smem_bytes - 1024#u32
                  let max_fit ← i3 / v
                  if max_fit < 2#u32 then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  else do
                    let stages ← if max_fit > codegen.gemm.plan.GEMM_MAX_STAGES then ok codegen.gemm.plan.GEMM_MAX_STAGES else ok max_fit
                    let i4 ← v * stages
                    let smem_bytes ← i4 + 1024#u32
                    if facts.multiprocessors = 0#u32 then
                      ok (core.result.Result.Ok
                        ({ family := facts.family, tile_m, tile_n, tile_k, stages,
                           cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                           threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                           tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                           pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                           splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := 1#u32 } : codegen.gemm.plan.GemmLaunchPlan))
                    else
                      ok (core.result.Result.Ok
                        ({ family := facts.family, tile_m, tile_n, tile_k, stages,
                           cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                           threads_per_block := 128#u32, stage_stride_bytes := v, smem_bytes,
                           tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                           pingpong := false, persistent := true, uses_clc := false, uses_tma := false,
                           splits := 1#u32, swizzle := codegen.ir.SwizzleMode.None, active_ctas := facts.multiprocessors } : codegen.gemm.plan.GemmLaunchPlan))) ⦃ r =>
          match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
      intro htn_v
      have htk_s :
          (if req.requested_tile_k > 0#u32 then ok req.requested_tile_k
           else if req.k ≥ 64#u32 then ok 64#u32 else ok 32#u32) ⦃ _ => True ⦄ := by
        split_ifs <;> simp only [WP.spec_ok]
      apply WP.spec_bind htk_s
      intro tile_k _
      cases htk32 : (tile_k != 32#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have htk_eq : tile_k.val = 32 := by
          have : tile_k = 32#u32 := by simpa using htk32
          rw [this]; rfl
        exact hcore tile_k htn_v (Or.inl htk_eq)
      · simp only [↓reduceIte]
        cases htk64 : (tile_k != 64#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have htk_eq : tile_k.val = 64 := by
            have : tile_k = 64#u32 := by simpa using htk64
            rw [this]; rfl
          exact hcore tile_k htn_v (Or.inr htk_eq)
        · simp only [↓reduceIte, WP.spec_ok]
    cases is_gated
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases htn32 : (tile_n != 32#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have htn_eq : tile_n.val = 32 := by
          have : tile_n = 32#u32 := by simpa using htn32
          rw [this]; rfl
        exact htk_tail (Or.inl htn_eq)
      · simp only [↓reduceIte]
        cases htn64 : (tile_n != 64#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have htn_eq : tile_n.val = 64 := by
            have : tile_n = 64#u32 := by simpa using htn64
            rw [this]; rfl
          exact htk_tail (Or.inr htn_eq)
        · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases htn64 : (tile_n != 64#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have htn_eq : tile_n.val = 64 := by
          have : tile_n = 64#u32 := by simpa using htn64
          rw [this]; rfl
        cases htn32 : (tile_n != 32#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact htk_tail (Or.inr htn_eq)
        · simp only [↓reduceIte]
          simp only [Bool.false_eq_true, ↓reduceIte]; exact htk_tail (Or.inr htn_eq)
      · simp only [↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]

set_option maxHeartbeats 800000 in
/-- `derive_gemm_plan` never panics and certifies every tile, stage, SMEM, TMEM, cluster, thread,
planar-snake band, split-K, gather-policy, native Blackwell/Hopper grouped TMEM/TMA, TMA swizzle
descriptor contract, Split-K GEMV, WeightOnlyMxFp8 grouped decode, LinearCe, Hopper cluster, PDL,
and CLC invariant in `GemmPlanOk`. -/
theorem derive_gemm_plan_sound
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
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
    obtain ⟨hm_pos, hn_pos, hk_pos, _, _, hpdl, hclc, _, _, hgate_even, _, _, _, _, hwo_caps, _, hgrp_caps, hlce_caps, _⟩ := hrv
    have hgk :
        (match req.kind with
         | .Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, false)
         | .GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, false)
         | .GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
         | .SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, true)
         | .SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, true)
         | .LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
         | .LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)) ⦃ p =>
          p.1 = req.kind ∧ (p.2 = true ↔ (req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge)) ⦄ := by
      cases req.kind <;> simp
    apply WP.spec_bind hgk
    rintro ⟨gkk, b_gemv⟩ ⟨hgkk, hb_gemv⟩
    dsimp only at hgkk hb_gemv
    show (if b_gemv = true then _ else _) ⦃ _ ⦄
    cases b_gemv
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge :=
        ⟨fun h => absurd (hb_gemv.mpr (Or.inl h)) (by decide),
         fun h => absurd (hb_gemv.mpr (Or.inr h)) (by decide)⟩
      have hsm_wo :
          (match req.scale_mode with
           | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
           | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
           | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
           | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
           | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, true)) ⦃ p =>
            p.1 = req.scale_mode ∧ (p.2 = true ↔ req.scale_mode = .WeightOnlyMxFp8) ⦄ := by
        cases req.scale_mode <;> simp
      apply WP.spec_bind hsm_wo
      rintro ⟨gsm, b_wo⟩ ⟨hgsm, hb_wo⟩
      dsimp only at hgsm hb_wo
      show (if b_wo = true then _ else _) ⦃ _ ⦄
      cases b_wo
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hnot_wo : req.scale_mode ≠ .WeightOnlyMxFp8 :=
          fun h => absurd (hb_wo.mpr h) (by decide)
        have his_tgmm :
            (match gkk with
             | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
             | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
             | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ x =>
              x = true ↔ req.kind = .GroupedTgmm ⦄ := by
          cases hg : gkk <;> simp [← hgkk, hg]
        apply WP.spec_bind his_tgmm
        intro is_tgmm his_tgmm_iff
        have his_bs :
            (if is_tgmm = true then do
               let b2 ← match gsm with
                 | .None => ok false | .StepScales1x128 => ok false
                 | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok true
                 | .WeightOnlyMxFp8 => ok false
               ok (gsm, b2)
             else ok (gsm, false)) ⦃ p =>
              p.1 = req.scale_mode ∧
              (p.2 = true ↔ req.kind = .GroupedTgmm ∧
                (req.scale_mode = .BlockScaledMxFp8 ∨ req.scale_mode = .BlockScaledNvFp4)) ⦄ := by
          cases is_tgmm
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (his_tgmm_iff.mpr h) (by decide)
            exact ⟨hgsm, ⟨(fun h => by cases h), (fun ⟨htg, _⟩ => absurd htg hntg)⟩⟩
          · simp only [↓reduceIte]
            have htg : req.kind = .GroupedTgmm := his_tgmm_iff.mp rfl
            cases hgs : gsm <;> simp [← hgsm, hgs, htg]
        apply WP.spec_bind his_bs
        rintro ⟨gsm1, is_bs_tgmm⟩ ⟨hgsm1, his_bs_iff⟩
        dsimp only at hgsm1 his_bs_iff
        have his_lcem :
            (match gkk with
             | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok false
             | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
             | .LinearCe => ok false | .LinearCeMerge => ok true) ⦃ x =>
              x = true ↔ req.kind = .LinearCeMerge ⦄ := by
          cases hg : gkk <;> simp [← hgkk, hg]
        apply WP.spec_bind his_lcem
        intro is_linear_ce_merge his_lcem_iff
        have htma_dim : (if is_bs_tgmm = true then ok req.m else ok req.k) ⦃ _ => True ⦄ := by
          cases is_bs_tgmm <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        apply WP.spec_bind htma_dim
        intro tma_dim _
        have hutma :
            (if is_tgmm = true then
               if is_bs_tgmm = true then
                 if is_linear_ce_merge = true then ok (facts, false)
                 else do
                   let b2 ← if facts.supports_tma = true then codegen.gemm.plan.gemm_row_stride_tma_aligned req.dtype tma_dim else ok false
                   ok (facts, b2)
               else ok (facts, false)
             else if is_linear_ce_merge = true then ok (facts, false)
             else do
               let b2 ← if facts.supports_tma = true then codegen.gemm.plan.gemm_row_stride_tma_aligned req.dtype tma_dim else ok false
               ok (facts, b2)) ⦃ p =>
              p.1 = facts ∧
              (req.kind = .GroupedTgmm → req.scale_mode ≠ .BlockScaledMxFp8 →
                req.scale_mode ≠ .BlockScaledNvFp4 → p.2 = false) ⦄ := by
          have htma_chk :
              (if is_linear_ce_merge = true then ok (facts, false)
               else do
                 let b2 ← if facts.supports_tma = true then codegen.gemm.plan.gemm_row_stride_tma_aligned req.dtype tma_dim else ok false
                 ok (facts, b2)) ⦃ p => p.1 = facts ⦄ := by
            cases is_linear_ce_merge
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hb2 : (if facts.supports_tma = true then codegen.gemm.plan.gemm_row_stride_tma_aligned req.dtype tma_dim else ok false) ⦃ _ => True ⦄ := by
                cases facts.supports_tma
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                · simp only [↓reduceIte]; step
              apply WP.spec_bind hb2; intro _ _; simp only [WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
          cases is_tgmm
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hntg : req.kind ≠ .GroupedTgmm := fun h => absurd (his_tgmm_iff.mpr h) (by decide)
            apply WP.spec_mono htma_chk
            intro p hp; exact ⟨hp, fun h _ _ => absurd h hntg⟩
          · simp only [↓reduceIte]
            cases is_bs_tgmm
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨trivial, fun _ _ _ => trivial⟩
            · simp only [↓reduceIte]
              have hbs := (his_bs_iff.mp rfl).2
              apply WP.spec_mono htma_chk
              intro p hp
              exact ⟨hp, fun _ hnmx hnnv => hbs.elim (fun h => absurd h hnmx) (fun h => absurd h hnnv)⟩
        apply WP.spec_bind hutma
        rintro ⟨facts1, base_uses_tma⟩ ⟨hf1, hutma_tg⟩
        dsimp only at hf1 hutma_tg
        have hreq_eq : ({ req with kind := gkk, scale_mode := gsm1 } : codegen.gemm.plan.GemmPlanRequest) = req := by
          cases req; rw [hgkk, hgsm1]
        have hrun_false :
            (do
              let r1 ← codegen.gemm.plan.plan_gemm_for_tma req facts false
              let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
              match cf1 with
              | core.ops.control_flow.ControlFlow.Continue val =>
                match val with
                | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                | some plan => ok (core.result.Result.Ok plan)
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
              match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
          apply WP.spec_bind (plan_gemm_for_tma_spec req facts false hm_pos hn_pos hk_pos hpdl hclc hgrp_caps hlce_caps hnot_gemv hnot_wo (fun _ _ _ => rfl))
          intro r1 hr1
          cases r1 with
          | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
          | Ok opt =>
            simp only [try_branch_ok, bind_ok]
            cases opt with
            | none => simp only [WP.spec_ok]
            | some p => simp only [WP.spec_ok]; exact hr1
        have hrun_tma :
            (if base_uses_tma = true then do
              let r1 ← codegen.gemm.plan.plan_gemm_for_tma { req with kind := gkk, scale_mode := gsm1 } facts1 true
              let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
              match cf1 with
              | core.ops.control_flow.ControlFlow.Continue val =>
                match val with
                | none =>
                  let r2 ← codegen.gemm.plan.plan_gemm_for_tma { req with kind := gkk, scale_mode := gsm1 } facts1 false
                  let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
                  match cf2 with
                  | core.ops.control_flow.ControlFlow.Continue val1 =>
                    match val1 with
                    | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                    | some plan => ok (core.result.Result.Ok plan)
                  | core.ops.control_flow.ControlFlow.Break residual =>
                    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                      codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                | some plan => ok (core.result.Result.Ok plan)
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            else do
              let r1 ← codegen.gemm.plan.plan_gemm_for_tma { req with kind := gkk, scale_mode := gsm1 } facts1 false
              let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
              match cf1 with
              | core.ops.control_flow.ControlFlow.Continue val =>
                match val with
                | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                | some plan => ok (core.result.Result.Ok plan)
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
              match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts ⦄ := by
          cases hbu : base_uses_tma
          · simp only [Bool.false_eq_true, ↓reduceIte]
            rw [hreq_eq, hf1]
            exact hrun_false
          · simp only [↓reduceIte]
            have hut_t : req.kind = .GroupedTgmm → req.scale_mode ≠ .BlockScaledMxFp8 →
                req.scale_mode ≠ .BlockScaledNvFp4 → true = false := fun h hnmx hnnv => by
              have := hutma_tg h hnmx hnnv; rw [hbu] at this; exact this
            rw [hreq_eq, hf1]
            apply WP.spec_bind (plan_gemm_for_tma_spec req facts true hm_pos hn_pos hk_pos hpdl hclc hgrp_caps hlce_caps hnot_gemv hnot_wo hut_t)
            intro r1 hr1
            cases r1 with
            | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
            | Ok opt =>
              simp only [try_branch_ok, bind_ok]
              cases opt with
              | some p => simp only [WP.spec_ok]; exact hr1
              | none => exact hrun_false
        show (if req.uses_clc = true then _ else _) ⦃ _ ⦄
        by_cases hclc_b : req.uses_clc = true
        · rw [ite_eq_left hclc_b]
          by_cases hut_b : base_uses_tma = true
          · rw [ite_eq_left hut_b]; exact hrun_tma
          · rw [ite_eq_right hut_b]; simp only [WP.spec_ok]
        · rw [ite_eq_right hclc_b]; exact hrun_tma
      · simp only [↓reduceIte]
        have hwo : req.scale_mode = .WeightOnlyMxFp8 := hb_wo.mp rfl
        have hgm : req.kind = .GroupedGmm :=
          (hwo_caps hwo).1.elim (fun h => absurd h hnot_gemv.1) id
        have hreq_eq : ({ req with kind := gkk, scale_mode := gsm } : codegen.gemm.plan.GemmPlanRequest) = req := by
          cases req; rw [hgkk, hgsm]
        rw [hreq_eq]
        exact plan_weight_only_mxfp8_gmm_spec req facts hgm hwo hpdl hclc
    · simp only [↓reduceIte]
      have hkind_gemv : req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge := hb_gemv.mp rfl
      have hreq_eq : { req with kind := gkk } = req := by rw [hgkk]
      rw [hreq_eq]
      exact plan_splitk_gemv_spec req facts hkind_gemv hm_pos hn_pos
        (fun h => (hgate_even h).1) hpdl hclc

end Rime.Ptx
