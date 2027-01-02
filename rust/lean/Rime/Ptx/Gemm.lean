import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize
import Rime.Ptx.Storage
import Rime.Facts.Wave

/-!
# Stage 4 `gemm` & MoE grouped-GEMM hardware planners (`rime_ptx::codegen::gemm::plan`)

Unbounded Lean 4 proofs over the Aeneas-extracted planners and validators in
`rime_ptx::codegen::gemm::plan` (zero `sorry`, zero extra axioms):
- `next_tmem_pow2_spec`: exact Blackwell TMEM allocation column rounding in `{32, 64, 128, 256, 512}`.
- `derive_blackwell_tmem_turns_spec`: double-buffered TMEM (`turns ∈ {1, 2}`) fitting `max_tmem_cols ≤ 512`.
- `derive_planar_snake_band_spec`: L2 swizzle band within the output's tile columns (`1` on `GatheredSteps`).
- `gemm_stage_budget_bounded_spec`: 1024-byte-aligned stage stride, `stages ≤ min(32, max_stages)`, and SMEM total `stride * stages + trailer ≤ max_smem_bytes`.
- `validate_gemm_epilogue_and_scales_sound`: complete dimension, group, PDL, CLC, FP8/FP4, SwiGLU/GeGLU, LinearCe, SplitKGemv, accumulate, and scale alignment soundness.
- `derive_gemm_swizzle_spec`: hardware-legal TMA swizzle (`None` on Ampere/Ada and SM120 FP4).
- `derive_tcgen05_halves_swizzle_spec`: exact `Tcgen05Rings64` half-tile divisibility soundness.
- `derive_gemm_swizzle_for_tile_spec`: 2D `Tcgen05Rings64` `halves_swizzle` cap for `M=64` Blackwell DC tiles.
- `derive_gemm_plan_sound`: end-to-end certified `GemmLaunchPlan` invariants across all four NVIDIA ISA families and all seven kernel kinds (`Dense`, native Blackwell/Hopper `GroupedGmm`/`GroupedTgmm`, `SplitKGemv`/`SplitKGemvMerge`, `LinearCe`/`LinearCeMerge`).
- `derive_gemm_plan_for_b_sound`: the same for a B that lies N-minor. On Hopper and Blackwell every tiled product has what
  their tensor cores need, whether or not TMA can load its rows.
- `gemm_n_minor_swizzle_spec`: a B lies N-minor in shared memory only where the tensor cores read its type so.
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
private theorem gemm_output_element_bytes_spec (out : codegen.gemm.plan.GemmOutputDType) :
    codegen.gemm.plan.GemmOutputDType.element_bytes out ⦃ b => b.val ≤ 4 ⦄ := by
  cases out <;> simp [codegen.gemm.plan.GemmOutputDType.element_bytes]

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

/-- A weight-only product's scale mode (`GemmScaleMode::is_weight_only`): its weights' codes scaled by blocks, its
activations not. -/
def WeightOnly (s : codegen.gemm.plan.GemmScaleMode) : Prop :=
  s = .WeightOnlyMxFp8 ∨ s = .WeightOnlyNvFp4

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

/-- `single_turn_tmem_cols` never panics and certifies a valid power-of-two single-turn TMEM
allocation fitting `tile_n + scale_cols` and `<= 512`. -/
@[step]
theorem single_turn_tmem_cols_spec
    (tile_n scale_cols : Std.U32) :
    codegen.gemm.plan.single_turn_tmem_cols tile_n scale_cols ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok single =>
        tile_n.val + scale_cols.val ≤ single.val ∧
        single.val ≤ 512 ∧
        ValidTmemCols single.val ⦄ := by
  unfold codegen.gemm.plan.single_turn_tmem_cols
  by_cases h0 : tile_n = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  · simp only [h0, ↓reduceIte]
    by_cases h512 : tile_n > 512#u32
    · simp only [h512, ↓reduceIte, WP.spec_ok]
    · simp only [h512, ↓reduceIte]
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
          apply WP.spec_mono (next_tmem_pow2_spec raw)
          intro rn hrn
          cases rn with
          | Err _ => trivial
          | Ok val =>
            obtain ⟨_, hraw_le_val, hval512, hvalid⟩ := hrn
            exact ⟨by omega, hval512, hvalid⟩

/-- `derive_blackwell_tmem_turns_with_scales` never panics and certifies `turns ∈ {1, 2}`, valid
power-of-two TMEM allocation `cols ∈ {32, 64, 128, 256, 512}` fitting both `max_tmem_cols` and
`512`, and exact shared-scale capacity `turns * tile_n + scale_cols ≤ cols`. -/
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
        res.1.val * tile_n.val + scale_cols.val ≤ res.2.val ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales
  step as ⟨rn, hrn⟩
  cases rn with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok val =>
    simp only [try_branch_ok, bind_ok]
    obtain ⟨hraw_le_val, hval512, hvalid⟩ := hrn
    have hsc1 : (1#u32).val * tile_n.val + scale_cols.val ≤ val.val := by
      have h1 : (1#u32).val = 1 := rfl; rw [h1, one_mul]; exact hraw_le_val
    by_cases hgt : val > max_tmem_cols
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte]
      have hval_le : val.val ≤ max_tmem_cols.val := by scalar_tac
      rw [show lift (U32.checked_mul tile_n 2#u32) = ok (U32.checked_mul tile_n 2#u32) from rfl, bind_ok]
      cases hm2 : U32.checked_mul tile_n 2#u32 with
      | none => simp only [WP.spec_ok]; exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩
      | some two_acc =>
        dsimp only
        have h2acc : two_acc.val = tile_n.val * 2 := u32_checked_mul_some_gemm hm2
        rw [show lift (U32.checked_add two_acc scale_cols) = ok (U32.checked_add two_acc scale_cols) from rfl, bind_ok]
        cases ha2 : U32.checked_add two_acc scale_cols with
        | none => simp only [WP.spec_ok]; exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩
        | some raw_double =>
          dsimp only
          have hraw2 : raw_double.val = two_acc.val + scale_cols.val := u32_checked_add_some_gemm ha2
          by_cases hr512 : raw_double ≤ 512#u32
          · simp only [hr512, ↓reduceIte]
            step as ⟨rd, hrd⟩
            cases rd with
            | Err _ => simp only [WP.spec_ok]; exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩
            | Ok doubled =>
              obtain ⟨_, hraw2_le, hd512, hd_valid⟩ := hrd
              by_cases hd_max : doubled ≤ max_tmem_cols
              · simp only [hd_max, ↓reduceIte, WP.spec_ok]
                have h2 : (2#u32).val = 2 := rfl
                exact ⟨Or.inr rfl, by scalar_tac, hd512, hd_valid, by rw [h2]; omega⟩
              · simp only [hd_max, ↓reduceIte, WP.spec_ok]
                exact ⟨Or.inl rfl, hval_le, hval512, hvalid, hsc1⟩
          · simp only [hr512, ↓reduceIte, WP.spec_ok]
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
          res.1.val * tile_n.val + (if tile_n.val > 128 then 12 else 8) ≤ res.2.val) ⦄ := by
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

/-- `u32::leading_zeros` of a nonzero number: `31` less its highest bit. -/
private theorem u32_leading_zeros_val (x : Std.U32) (hx : x.val ≠ 0) :
    (core.num.U32.leading_zeros x).val = 31 - Nat.log 2 x.val := by
  have h32 : x.val < 2 ^ 32 := by scalar_tac
  have hlog : Nat.log 2 x.val < 32 := Nat.log_lt_of_lt_pow hx h32
  have hbv : x.bv ≠ 0 := by
    intro h
    apply hx
    have h1 := congrArg BitVec.toNat h
    rw [UScalar.bv_toNat] at h1
    simpa using h1
  show (BitVec.ofNat 32 (Aeneas.Std.BitVec.leadingZeros x.bv)).toNat = _
  rw [BitVec.toNat_ofNat, Aeneas.Std.BitVec.leadingZeros, Rime.Canon.if_neg' hbv, UScalar.bv_toNat]
  omega

/-- `u32::saturating_mul`: the product, or `u32::MAX` where it does not fit. -/
@[step]
theorem u32_saturating_mul_spec (x y : Std.U32) :
    core.num.U32.saturating_mul x y ⦃ r => r.val = min U32.max (x.val * y.val) ⦄ := by
  have h : U32.max < 2 ^ 32 := by simp [U32.max_eq]
  simp only [core.num.U32.saturating_mul, WP.spec_ok, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U32_eq, UScalarTy.U32_numBits_eq]
  exact Nat.mod_eq_of_lt (lt_of_le_of_lt (min_le_left _ _) h)

/-- `u64::saturating_mul`: the product, or `u64::MAX` where it does not fit. -/
@[step]
theorem u64_saturating_mul_spec (x y : Std.U64) :
    core.num.U64.saturating_mul x y ⦃ r => r.val = min U64.max (x.val * y.val) ⦄ := by
  have h : U64.max < 2 ^ 64 := by simp [U64.max_eq]
  simp only [core.num.U64.saturating_mul, WP.spec_ok, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U64_eq, UScalarTy.U64_numBits_eq]
  exact Nat.mod_eq_of_lt (lt_of_le_of_lt (min_le_left _ _) h)

@[step]
private theorem schedule_at_least_one_spec (n : Std.U32) :
    rime_schedule.plan.at_least_one n ⦃ r => r.val = max 1 n.val ⦄ := by
  unfold rime_schedule.plan.at_least_one
  by_cases h : n > 0#u32
  · have : 0 < n.val := by scalar_tac
    rw [ite_eq_left h]
    exact (WP.spec_ok _).mpr (by omega)
  · have : n.val = 0 := by scalar_tac
    rw [ite_eq_right h]
    exact (WP.spec_ok _).mpr (by rw [this]; rfl)

/-- The power of two at or below `x` is at least one and at most `x`, or one where `x` is zero. -/
@[step]
private theorem floor_pow2_spec (x : Std.U32) :
    rime_schedule.plan.floor_pow2_u32 x ⦃ r => 1 ≤ r.val ∧ r.val ≤ max 1 x.val ⦄ := by
  unfold rime_schedule.plan.floor_pow2_u32
  by_cases h : x ≤ 1#u32
  · rw [ite_eq_left h]
    exact (WP.spec_ok _).mpr ⟨le_refl 1, le_max_left 1 _⟩
  · rw [ite_eq_right h]
    have hx : 1 < x.val := by scalar_tac
    have h32 : x.val < 2 ^ 32 := by scalar_tac
    have hlog : Nat.log 2 x.val < 32 := Nat.log_lt_of_lt_pow (by omega) h32
    have hz := u32_leading_zeros_val x (by omega)
    have h31 : (31#u32 : Std.U32).val = 31 := rfl
    simp only [lift, bind_ok]
    have hle : (core.num.U32.leading_zeros x).val ≤ (31#u32 : Std.U32).val := by omega
    step as ⟨i, hi⟩
    have hi' : i.val = Nat.log 2 x.val := by omega
    apply WP.spec_mono (U32.ShiftLeft_spec 1#u32 i (by omega))
    rintro r ⟨hr, _⟩
    have hpow : 2 ^ Nat.log 2 x.val ≤ x.val := Nat.pow_log_le_self 2 (by omega)
    have hrv : r.val = 2 ^ Nat.log 2 x.val := by
      rw [hr, hi', Nat.shiftLeft_eq, show (1#u32 : Std.U32).val = 1 from rfl, one_mul, U32.size_def,
        U32.numBits_def, UScalarTy.U32_numBits_eq]
      exact Nat.mod_eq_of_lt (by omega)
    have h1 : 1 ≤ 2 ^ Nat.log 2 x.val := Nat.one_le_two_pow
    exact ⟨by omega, by omega⟩

@[step]
private theorem band_within_spec (best : Std.U64) (column_tiles : Std.U32) :
    rime_schedule.plan.band_within best column_tiles ⦃ b =>
      1 ≤ b.val ∧ b.val ≤ max 1 column_tiles.val ⦄ := by
  unfold rime_schedule.plan.band_within
  step as ⟨cap, hcap⟩
  simp only [lift, bind_ok]
  apply WP.spec_bind (Pₘ := fun (c : Std.U32) => c.val ≤ cap.val)
  · by_cases h : best < UScalar.cast .U64 cap
    · rw [ite_eq_left h]
      have hb : best.val < cap.val := by
        have h1 : best.val < (UScalar.cast .U64 cap).val := h
        rwa [U32.cast_U64_val_eq] at h1
      have hcast : (UScalar.cast .U32 best).val = best.val := by
        have : best.val ≤ U32.max := by scalar_tac
        scalar_tac
      exact (WP.spec_ok _).mpr (by omega)
    · rw [ite_eq_right h]
      exact (WP.spec_ok _).mpr (le_refl _)
  intro c hc
  apply WP.spec_mono (floor_pow2_spec c)
  rintro b ⟨h1, h2⟩
  exact ⟨h1, by omega⟩

/-- The schedule's band of an ungrouped product lies within the output's tile columns, for any wave, tile and grid. -/
@[step]
private theorem snake_band_spec (multiprocessors rows columns column_tiles row_tiles cluster : Std.U32) :
    rime_schedule.plan.snake_band multiprocessors rows columns column_tiles row_tiles false cluster ⦃ b =>
      1 ≤ b.val ∧ b.val ≤ max 1 column_tiles.val ⦄ := by
  unfold rime_schedule.plan.snake_band
  rw [ite_eq_right Bool.false_ne_true]
  step as ⟨i, hi⟩
  have hi0 : i.val ≠ 0 := by omega
  step as ⟨i1, _⟩
  simp only [lift, bind_ok]
  have hmul : (UScalar.cast .U64 i1).val * (UScalar.cast .U64 rows).val ≤ U64.max := by
    have h1 : (UScalar.cast .U64 i1).val ≤ U32.max := by scalar_tac
    have h2 : (UScalar.cast .U64 rows).val ≤ U32.max := by scalar_tac
    rw [U32.max_eq, U64.max_eq] at *
    have := Nat.mul_le_mul h1 h2; omega
  step as ⟨i3, _⟩
  step as ⟨i4, hi4⟩
  have hi40 : (UScalar.cast .U64 i4).val ≠ 0 := by rw [U32.cast_U64_val_eq]; omega
  step as ⟨i6, _⟩
  simp only [core.num.U64.isqrt, bind_ok]
  step as ⟨i7, hi7⟩
  have hi70 : (UScalar.cast .U64 i7).val ≠ 0 := by rw [U32.cast_U64_val_eq]; omega
  step as ⟨spanning, _⟩
  apply WP.spec_bind (Pₘ := fun (_ : Std.U64) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro best _
  exact band_within_spec best column_tiles

/-- `derive_planar_snake_band` never panics and keeps the band within the output's tile columns: at least one, and one
on `GatheredSteps`. -/
@[step]
theorem derive_planar_snake_band_spec
    (tile_m tile_n tiles_m tiles_n programs : Std.U32) (gather_mode : codegen.gemm.plan.GemmGatherMode) :
    codegen.gemm.plan.derive_planar_snake_band (tile_m, tile_n) (tiles_m, tiles_n) programs gather_mode ⦃ b =>
      1 ≤ b.val ∧ b.val ≤ max 1 tiles_n.val ∧ (gather_mode = .GatheredSteps → b.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_planar_snake_band
  apply WP.spec_bind (Pₘ := fun (b : Bool) =>
    b = true ↔ (gather_mode = .GatheredSteps ∨ gather_mode = .GatheredBoth))
  · cases gather_mode <;> simp
  intro b hb
  by_cases h : b = true
  · rw [ite_eq_left h]
    exact (WP.spec_ok _).mpr ⟨le_refl 1, le_max_left 1 _, fun _ => rfl⟩
  · rw [ite_eq_right h]
    apply WP.spec_mono (snake_band_spec programs tile_m tile_n tiles_n tiles_m 1#u32)
    rintro r ⟨h1, h2⟩
    exact ⟨h1, h2, fun hg => absurd (hb.mpr (Or.inl hg)) h⟩

/-- Trailer bytes reserved past `stages` ring slots (`gemm_stage_trailer_bytes`). -/
def gemmStageTrailerNat (stages : ℕ) : ℕ :=
  if stages ≤ 8 then 1024 else 2048

@[step]
theorem gemm_stage_trailer_bytes_spec (stages : Std.U32) :
    codegen.gemm.plan.gemm_stage_trailer_bytes stages ⦃ t =>
      t.val = gemmStageTrailerNat stages.val ∧ 1024 ≤ t.val ∧ t.val ≤ 2048 ⦄ := by
  unfold codegen.gemm.plan.gemm_stage_trailer_bytes gemmStageTrailerNat
  by_cases h8 : stages ≤ 8#u32
  · simp only [h8, ↓reduceIte, WP.spec_ok]
    have : stages.val ≤ 8 := by scalar_tac
    simp [this]
  · simp only [h8, ↓reduceIte, WP.spec_ok]
    have hgt8 : ¬ stages.val ≤ 8 := by scalar_tac
    simp [hgt8]

/-- `gemm_stage_budget_bounded` never panics and certifies `stages ∈ [1, min(32, max_stages)]` (`≥ 2` when
auto-derived), a 1024-byte-aligned positive `stage_stride`, and exact
`total = stride * stages + gemmStageTrailerNat stages ≤ max_smem_bytes`. -/
@[step]
theorem gemm_stage_budget_bounded_spec
    (raw_stage max_smem_bytes requested_stages max_stages : Std.U32) :
    codegen.gemm.plan.gemm_stage_budget_bounded raw_stage max_smem_bytes requested_stages max_stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        1 ≤ res.1.val ∧ res.1.val ≤ 32 ∧ res.1.val ≤ max_stages.val ∧
        res.2.1.val > 0 ∧ res.2.1.val % 1024 = 0 ∧
        res.2.2.val = res.2.1.val * res.1.val + gemmStageTrailerNat res.1.val ∧
        res.2.2.val ≤ max_smem_bytes.val ∧
        (requested_stages.val = 0 → 2 ≤ res.1.val) ∧
        (requested_stages.val > 0 → res.1 = requested_stages) ⦄ := by
  unfold codegen.gemm.plan.gemm_stage_budget_bounded
  apply WP.spec_bind (checked_align_up_spec raw_stage 1024#u32)
  intro o ho0
  have ho : (match o with
      | none => True
      | some v => v.val % 1024 = 0) := by
    cases o with
    | none => trivial
    | some v => exact ho0.2.2.2.2
  cases o with
  | none => simp only [WP.spec_ok]
  | some v =>
    have hv_mod : v.val % 1024 = 0 := ho
    by_cases hv0 : v = 0#u32
    · simp only [hv0, ↓reduceIte, WP.spec_ok]
    · simp only [hv0, ↓reduceIte]
      have hv_pos : v.val > 0 := by scalar_tac
      have h32 : codegen.gemm.plan.GEMM_MAX_STAGES.val = 32 := by
        simp [codegen.gemm.plan.GEMM_MAX_STAGES]
      have hcap :
          (if max_stages > codegen.gemm.plan.GEMM_MAX_STAGES
           then ok codegen.gemm.plan.GEMM_MAX_STAGES
           else ok max_stages) ⦃ cap => cap.val ≤ 32 ∧ cap.val ≤ max_stages.val ⦄ := by
        by_cases hm : max_stages > codegen.gemm.plan.GEMM_MAX_STAGES
        · simp only [hm, ↓reduceIte, WP.spec_ok]
          have : codegen.gemm.plan.GEMM_MAX_STAGES.val < max_stages.val := by scalar_tac
          omega
        · simp only [hm, ↓reduceIte, WP.spec_ok]
          have : max_stages.val ≤ codegen.gemm.plan.GEMM_MAX_STAGES.val := by scalar_tac
          omega
      apply WP.spec_bind hcap
      intro cap ⟨hcap_le, hcap_max⟩
      by_cases hrp : requested_stages > 0#u32
      · simp only [hrp, ↓reduceIte]
        by_cases hrmax : requested_stages > cap
        · simp only [hrmax, ↓reduceIte, WP.spec_ok]
        · simp only [hrmax, ↓reduceIte]
          have hr_lo : 1 ≤ requested_stages.val := by scalar_tac
          have hr_cap : requested_stages.val ≤ cap.val := by scalar_tac
          have hr_hi : requested_stages.val ≤ 32 := by omega
          have hr_max : requested_stages.val ≤ max_stages.val := by omega
          step as ⟨trailer, htr, _, _⟩
          simp only [lift, bind_ok]
          cases hm9 : U32.checked_mul v requested_stages with
          | none => simp only [WP.spec_ok]
          | some v9 =>
            dsimp only
            have hv9 := u32_checked_mul_some_gemm hm9
            cases hm10 : U32.checked_add v9 trailer with
            | none => simp only [WP.spec_ok]
            | some v10 =>
              dsimp only
              have hv10 := u32_checked_add_some_gemm hm10
              have hv10_eq : v10.val = v.val * requested_stages.val + gemmStageTrailerNat requested_stages.val := by
                rw [hv10, hv9, htr]
              by_cases hgt : v10 > max_smem_bytes
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                have hv10_le : v10.val ≤ max_smem_bytes.val := by scalar_tac
                exact ⟨hr_lo, hr_hi, hr_max, hv_pos, hv_mod, hv10_eq, hv10_le,
                  fun hz => by omega, fun _ => trivial⟩
      · simp only [hrp, ↓reduceIte]
        have hr0 : requested_stages.val = 0 := by scalar_tac
        have hfit1 :
            (if max_smem_bytes > 1024#u32 then do
               let i ← max_smem_bytes - 1024#u32
               let n ← i / v
               let c ← if cap < 8#u32 then ok cap else ok 8#u32
               if n > c then ok c else ok n
             else ok 0#u32) ⦃ f1 =>
              f1.val ≤ 8 ∧ f1.val ≤ cap.val ∧ (f1.val > 0 → v.val * f1.val + 1024 ≤ max_smem_bytes.val) ⦄ := by
          by_cases hsm : max_smem_bytes > 1024#u32
          · simp only [hsm, ↓reduceIte]
            have hsub : 1024 ≤ max_smem_bytes.val := by scalar_tac
            step as ⟨i, hi⟩
            step as ⟨n, hn⟩
            have hc : (if cap < 8#u32 then ok cap else ok 8#u32) ⦃ c => c.val ≤ 8 ∧ c.val ≤ cap.val ⦄ := by
              by_cases hlt : cap < 8#u32
              · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, le_refl _⟩
              · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by scalar_tac⟩
            apply WP.spec_bind hc
            intro c ⟨hc_le, hc_cap⟩
            by_cases hgt : n > c
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              have hle : c.val ≤ n.val := by scalar_tac
              have hmul : v.val * c.val ≤ i.val :=
                le_trans (Nat.mul_le_mul_left v.val hle) (by rw [hn]; exact Nat.mul_div_le i.val v.val)
              exact ⟨hc_le, hc_cap, fun _ => by omega⟩
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              have hle : n.val ≤ c.val := by scalar_tac
              have hmul : v.val * n.val ≤ i.val := by rw [hn]; exact Nat.mul_div_le i.val v.val
              exact ⟨by omega, by omega, fun _ => by omega⟩
          · simp only [hsm, ↓reduceIte, WP.spec_ok]
            exact ⟨by decide, Nat.zero_le _, fun h => by simp at h⟩
        apply WP.spec_bind hfit1
        intro fit1 hf1
        have hfit2 :
            (if cap > 8#u32 then
               if max_smem_bytes > 2048#u32 then do
                 let i ← max_smem_bytes - 2048#u32
                 let n ← i / v
                 if n > cap then ok cap else ok n
               else ok 0#u32
             else ok 0#u32) ⦃ f2 =>
              f2.val ≤ 32 ∧ f2.val ≤ cap.val ∧ (f2.val > 0 → v.val * f2.val + 2048 ≤ max_smem_bytes.val) ⦄ := by
          by_cases hc8 : cap > 8#u32
          · simp only [hc8, ↓reduceIte]
            by_cases hsm : max_smem_bytes > 2048#u32
            · simp only [hsm, ↓reduceIte]
              have hsub : 2048 ≤ max_smem_bytes.val := by scalar_tac
              step as ⟨i, hi⟩
              step as ⟨n, hn⟩
              by_cases hgt : n > cap
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                have hle : cap.val ≤ n.val := by scalar_tac
                have hmul : v.val * cap.val ≤ i.val :=
                  le_trans (Nat.mul_le_mul_left v.val hle) (by rw [hn]; exact Nat.mul_div_le i.val v.val)
                exact ⟨hcap_le, le_refl _, fun _ => by omega⟩
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                have hle : n.val ≤ cap.val := by scalar_tac
                have hmul : v.val * n.val ≤ i.val := by rw [hn]; exact Nat.mul_div_le i.val v.val
                exact ⟨by omega, hle, fun _ => by omega⟩
            · simp only [hsm, ↓reduceIte, WP.spec_ok]
              exact ⟨by decide, Nat.zero_le _, fun h => by simp at h⟩
          · simp only [hc8, ↓reduceIte, WP.spec_ok]
            exact ⟨by decide, Nat.zero_le _, fun h => by simp at h⟩
        apply WP.spec_bind hfit2
        intro fit2 hf2
        have hst :
            (if fit2 > 8#u32 then ok fit2 else ok fit1) ⦃ st =>
              st.val ≤ 32 ∧ st.val ≤ cap.val ∧
              (st.val > 0 → v.val * st.val + gemmStageTrailerNat st.val ≤ max_smem_bytes.val) ⦄ := by
          by_cases h2 : fit2 > 8#u32
          · simp only [h2, ↓reduceIte, WP.spec_ok]
            have h2v : fit2.val > 8 := by scalar_tac
            have htr : gemmStageTrailerNat fit2.val = 2048 := by
              unfold gemmStageTrailerNat; split_ifs <;> omega
            exact ⟨hf2.1, hf2.2.1, fun _ => by rw [htr]; exact hf2.2.2 (by omega)⟩
          · simp only [h2, ↓reduceIte, WP.spec_ok]
            have htr : gemmStageTrailerNat fit1.val = 1024 := by
              unfold gemmStageTrailerNat; split_ifs <;> omega
            exact ⟨by omega, hf1.2.1, fun hpos => by rw [htr]; exact hf1.2.2 hpos⟩
        apply WP.spec_bind hst
        intro st ⟨hst_le, hst_cap, hst_fit⟩
        by_cases hlt2 : st < 2#u32
        · simp only [hlt2, ↓reduceIte, WP.spec_ok]
        · simp only [hlt2, ↓reduceIte]
          have hst_ge2 : 2 ≤ st.val := by scalar_tac
          step as ⟨trailer, htr, _, _⟩
          have hmax_u32 : max_smem_bytes.val ≤ U32.max := by scalar_tac
          have hbound : v.val * st.val + trailer.val ≤ max_smem_bytes.val := by
            rw [htr]; exact hst_fit (by omega)
          have hmul_fit : v.val * st.val ≤ U32.max := by omega
          step as ⟨i, hi⟩
          have htot_fit : i.val + trailer.val ≤ U32.max := by omega
          step as ⟨total, htot⟩
          exact ⟨by omega, hst_le, by omega, hv_pos, hv_mod, by omega, by omega,
            fun _ => hst_ge2, fun hpos => by omega⟩

/-- `placed_stage_bytes` never panics, and a stage it sizes is of a CTA group of one or two. -/
@[step]
theorem placed_stage_bytes_spec
    (dtype : codegen.ir.MmaDType) (tile_m tile_n tile_k cta_group : Std.U32)
    (has_step_scales : Bool) (extra_stage_bytes : Std.U32) :
    codegen.gemm.plan.placed_stage_bytes dtype tile_m tile_n tile_k cta_group has_step_scales extra_stage_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ => 1 ≤ cta_group.val ∧ cta_group.val ≤ 2 ⦄ := by
  unfold codegen.gemm.plan.placed_stage_bytes
  by_cases hcg0 : cta_group = 0#u32
  · simp only [hcg0, ↓reduceIte, WP.spec_ok]
  · simp only [hcg0, ↓reduceIte]
    by_cases hcg2 : cta_group > 2#u32
    · simp only [hcg2, ↓reduceIte, WP.spec_ok]
    · simp only [hcg2, ↓reduceIte]
      have hcg_lo : 1 ≤ cta_group.val := by scalar_tac
      have hcg_hi : cta_group.val ≤ 2 := by scalar_tac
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
                                exact (WP.spec_ok _).mpr ⟨hcg_lo, hcg_hi⟩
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
                                    exact (WP.spec_ok _).mpr ⟨hcg_lo, hcg_hi⟩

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
                    | .GatheredBoth => ok false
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
                    | .GatheredBoth => ok true
                  if b4 = true then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else ok (core.result.Result.Ok ())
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
                    | .GatheredBoth => ok false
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
                    | .GatheredBoth => ok true
                  if b4 = true then
                    ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                  else ok (core.result.Result.Ok ())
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
              | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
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
              | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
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
              | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)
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
                          | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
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
                        | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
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
                 | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
                 | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ p =>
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
        (req.scale_mode = .StepScales1x128 →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 128 = 0) ∧
        (req.scale_mode = .BlockScaledMxFp8 →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 32 = 0) ∧
        (req.scale_mode = .BlockScaledNvFp4 →
          (req.kind = .SplitKGemv → req.k.val % 16 = 0) ∧
          (req.kind ≠ .SplitKGemv →
            (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 64 = 0)) ∧
        (req.scale_mode = .WeightOnlyMxFp8 →
          (req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm) ∧ req.k.val % 32 = 0) ∧
        (req.scale_mode = .WeightOnlyNvFp4 →
          (req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm) ∧ req.k.val % 16 = 0) ∧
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
      | None => simp only [WP.spec_ok]; exact ⟨by simp, by simp, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
      | StepScales1x128 =>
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
          apply WP.spec_bind hrk; intro depth hrk_eq
          step as ⟨b3, hb3⟩; cases b3
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
            have hk128 : depth.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb3
            rw [hrk_eq] at hk128
            exact ⟨hk128, by simp, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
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
              exact ⟨by simp, hk32, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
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
              exact ⟨by simp, by simp, fun h => absurd h hngemv, fun _ => hk64, by simp, by simp, fun h => absurd h hnmerge⟩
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
              exact ⟨by simp, by simp, by simp, Or.inr hgm, hk32, by simp, fun h => absurd h hnmerge⟩
      | WeightOnlyNvFp4 =>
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
              exact ⟨by simp, by simp, by simp, by simp, Or.inr hgm, by omega, fun h => absurd h hnmerge⟩
    · simp only [↓reduceIte]
      have hgemv : req.kind = .SplitKGemv := hb1_gemv.mp rfl
      have hntg_g : req.kind ≠ .GroupedTgmm := by rw [hgemv]; intro h; cases h
      cases hsm : req.scale_mode with
      | None => simp only [WP.spec_ok]; exact ⟨by simp, by simp, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
      | StepScales1x128 => simp only [WP.spec_ok]
      | BlockScaledMxFp8 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk32 : req.k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, hk32, by simp, by simp, by simp, fun h => absurd h hnmerge⟩
      | BlockScaledNvFp4 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk16 : req.k.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by simp, fun _ => hk16, fun h => absurd hgemv h, by simp, by simp, fun h => absurd h hnmerge⟩
      | WeightOnlyMxFp8 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk32 : req.k.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by simp, by simp, Or.inl hgemv, hk32, by simp, fun h => absurd h hnmerge⟩
      | WeightOnlyNvFp4 =>
        step as ⟨b2, hb2⟩; cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hk16 : req.k.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
          exact ⟨by simp, by simp, by simp, by simp, Or.inl hgemv, hk16, fun h => absurd h hnmerge⟩
  · simp only [↓reduceIte]
    cases hsm : req.scale_mode with
    | None => simp only [bind_ok, ↓reduceIte, WP.spec_ok]; exact ⟨by simp, by simp, by simp, by simp, by simp, fun _ => trivial⟩
    | StepScales1x128 | BlockScaledMxFp8 | BlockScaledNvFp4 | WeightOnlyMxFp8 | WeightOnlyNvFp4 =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem check_gemm_grouped_caps_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.check_gemm_grouped_caps req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
          req.persistent = true ∧ req.uses_clc = false ∧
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
    step as ⟨b2, _⟩
    cases b2
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases hp : req.persistent
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases hclc : req.uses_clc
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases hg : gkk <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · exact fun _ => ⟨trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
          · exact fun _ => ⟨trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
          · cases hep : req.epilogue <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
            · step as ⟨bfp4, _⟩
              cases bfp4
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                exact fun _ _ => trivial
              · simp only [↓reduceIte, WP.spec_ok]
            all_goals
              cases req.gather_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact fun _ => ⟨trivial, trivial, fun _ => trivial⟩
          · exact fun _ => ⟨trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
          · exact fun _ => ⟨trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
          · exact fun _ => ⟨trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
          · exact fun _ => ⟨trivial, trivial, fun h => by rw [← hgkk, hg] at h; cases h⟩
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
private theorem blackwell_tgmm_rows_mn_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.blackwell_tgmm_rows_mn req ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.blackwell_tgmm_rows_mn codegen.gemm.plan.tgmm_mn_rows codegen.gemm.plan.mn_major_reads_dtype
  cases req.kind <;> cases req.scale_mode <;> cases req.dtype <;> simp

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
        (req.scale_mode = .StepScales1x128 →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 128 = 0) ∧
        (req.scale_mode = .BlockScaledMxFp8 →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 32 = 0) ∧
        (req.scale_mode = .BlockScaledNvFp4 →
          (req.kind = .SplitKGemv → req.k.val % 16 = 0) ∧
          (req.kind ≠ .SplitKGemv →
            (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 64 = 0)) ∧
        (req.scale_mode = .WeightOnlyMxFp8 →
          (req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm) ∧ req.k.val % 32 = 0) ∧
        (req.scale_mode = .WeightOnlyNvFp4 →
          (req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm) ∧ req.k.val % 16 = 0) ∧
        ((req.dtype = .NvFp4 ∨ req.dtype = .MxFp4) →
          (match req.kind with | .GroupedTgmm => req.m.val | _ => req.k.val) % 2 = 0) ∧
        ((req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
          req.persistent = true ∧ req.uses_clc = false ∧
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
                  hr6.2.2.2.2.1, hr0.2.2.2.2.2, hr1, hr4.2.2.1,
                  fun h => ⟨(hr4.2.2.2 h).1, (hr4.2.2.2 h).2, hr6.2.2.2.2.2⟩⟩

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
        if b3 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B128
        else if v ≥ 64#u32 then do
          let b4 ← core.num.U32.is_multiple_of v 64#u32
          if b4 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B64
          else if v ≥ 32#u32 then do
            let b5 ← core.num.U32.is_multiple_of v 32#u32
            if b5 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
          else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
        else if v ≥ 32#u32 then do
          let b4 ← core.num.U32.is_multiple_of v 32#u32
          if b4 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
        else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else if v ≥ 64#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 64#u32
        if b3 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B64
        else if v ≥ 32#u32 then do
          let b4 ← core.num.U32.is_multiple_of v 32#u32
          if b4 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
        else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else if v ≥ 32#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 32#u32
        if b3 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None) ⦃ _ => True ⦄ := by
    intro v
    have h32 : (if v ≥ 32#u32 then do
      let b ← core.num.U32.is_multiple_of v 32#u32
      if b = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None) ⦃ _ => True ⦄ := by
      by_cases h : v ≥ 32#u32
      · simp only [h, ↓reduceIte]; step as ⟨b, _⟩; cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [h, ↓reduceIte, WP.spec_ok]
    have h64 : (if v ≥ 64#u32 then do
      let b ← core.num.U32.is_multiple_of v 64#u32
      if b = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B64
      else if v ≥ 32#u32 then do
        let b4 ← core.num.U32.is_multiple_of v 32#u32
        if b4 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else if v ≥ 32#u32 then do
        let b3 ← core.num.U32.is_multiple_of v 32#u32
        if b3 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
      else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None) ⦃ _ => True ⦄ := by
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

private def swizzleRankNat : rime_ptx.rime_cute.swizzle.SwizzleMode → ℕ
  | .None => 0
  | .B32 => 1
  | .B64 => 2
  | .B128 => 3

@[step]
private theorem swizzle_rank_spec (s : rime_ptx.rime_cute.swizzle.SwizzleMode) :
    codegen.gemm.plan.swizzle_rank s ⦃ r => r.val = swizzleRankNat s ⦄ := by
  cases s <;> simp [codegen.gemm.plan.swizzle_rank, swizzleRankNat]

@[step]
private theorem min_swizzle_mode_spec (a b : rime_ptx.rime_cute.swizzle.SwizzleMode) :
    codegen.gemm.plan.min_swizzle_mode a b ⦃ r =>
      swizzleRankNat r ≤ swizzleRankNat a ∧ swizzleRankNat r ≤ swizzleRankNat b ⦄ := by
  unfold codegen.gemm.plan.min_swizzle_mode
  step as ⟨ra, hra⟩
  step as ⟨rb, hrb⟩
  by_cases hle : ra ≤ rb
  · simp only [hle, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.le_refl _, by scalar_tac⟩
  · simp only [hle, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, Nat.le_refl _⟩

/-- `Tcgen05Rings64` half-tile divisibility invariant for `derive_tcgen05_halves_swizzle`. -/
def HalvesSwizzleOk (dt : codegen.ir.MmaDType) (extent : ℕ) (sw : rime_ptx.rime_cute.swizzle.SwizzleMode) : Prop :=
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
           if b = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
         else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None) ⦃ sw => HalvesSwizzleOk dtype extent.val sw ⦄ := by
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
           if b = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B64
           else if v ≥ 32#u32 then do
             let b2 ← core.num.U32.is_multiple_of v 32#u32
             if b2 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
           else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
         else if v ≥ 32#u32 then do
           let b1 ← core.num.U32.is_multiple_of v 32#u32
           if b1 = true then ok rime_ptx.rime_cute.swizzle.SwizzleMode.B32 else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None
         else ok rime_ptx.rime_cute.swizzle.SwizzleMode.None) ⦃ sw => HalvesSwizzleOk dtype extent.val sw ⦄ := by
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
      have hdiv32 : ∀ (dt : codegen.ir.MmaDType) (ext : ℕ) (s : rime_ptx.rime_cute.swizzle.SwizzleMode),
          HalvesSwizzleOk dt ext s → 1 ≤ swizzleRankNat s →
          gemmTileBytesNat dt (ext / 2) ≥ 32 ∧ gemmTileBytesNat dt (ext / 2) % 32 = 0 := by
        intro dt ext s hs hrk
        cases s with
        | None => simp [swizzleRankNat] at hrk
        | B32 => exact hs.2.2 rfl
        | B64 => have h64 := hs.2.1 rfl; exact ⟨by omega, by omega⟩
        | B128 => have h128 := hs.1 rfl; exact ⟨by omega, by omega⟩
      have hdiv64 : ∀ (dt : codegen.ir.MmaDType) (ext : ℕ) (s : rime_ptx.rime_cute.swizzle.SwizzleMode),
          HalvesSwizzleOk dt ext s → 2 ≤ swizzleRankNat s →
          gemmTileBytesNat dt (ext / 2) ≥ 64 ∧ gemmTileBytesNat dt (ext / 2) % 64 = 0 := by
        intro dt ext s hs hrk
        cases s with
        | None | B32 => simp [swizzleRankNat] at hrk
        | B64 => exact hs.2.1 rfl
        | B128 =>
          have h128 := hs.1 rfl
          exact ⟨by omega, by omega⟩
      have hdiv128 : ∀ (dt : codegen.ir.MmaDType) (ext : ℕ) (s : rime_ptx.rime_cute.swizzle.SwizzleMode),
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
    (tile_k : Std.U32) (swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) :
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
       | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
       | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ _ => True ⦄ := by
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
         let (nif, i) ←
           if b1 = true then do
             let b2 ← match gkk with
               | .Dense => ok true | .GroupedGmm => ok true | .GroupedTgmm => ok true
               | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
               | .LinearCe => ok false | .LinearCeMerge => ok false
             if b2 = true then
               if red_k ≥ 256#u32 then ok (family, 256#u32)
               else do
                 let b3 ← match family with
                   | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                   | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
                 let i1 ← if b3 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
                 ok (family, i1)
             else do
               let b3 ← match family with
                 | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
                 | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
               let i1 ← if b3 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
               ok (family, i1)
           else do
             let b2 ← match family with
               | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
               | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
             let i1 ← if b2 = true then if red_k ≥ 128#u32 then ok 128#u32 else ok 64#u32 else ok 64#u32
             ok (family, i1)
         ok (md, gsm, nif, i)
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
                 | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
               let i1 ← if b2 = true then ok 128#u32 else ok 64#u32
               ok (gsm, i1)
             else ok (gsm, 128#u32)
           else ok (gsm, 64#u32)
         ok (md, gsm2, family, i)
       else do
         let b1 ← match gkk with
           | .Dense => ok true | .GroupedGmm => ok true | .GroupedTgmm => ok true
           | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
           | .LinearCe => ok false | .LinearCeMerge => ok false
         let (md2, nif, i) ←
           if b1 = true then do
             let b2 ← match family with
               | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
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
            | Dense | GroupedGmm =>
              simp only [bind_ok, ↓reduceIte]
              apply hwrap4
              cases family with
              | AmpereAdaMmaSync | BlackwellConsumerMmaTma =>
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
                apply hwrap; apply hpair
                by_cases h64 : red_k ≥ 64#u32 <;> simp only [h64, ↓reduceIte, WP.spec_ok]
              | HopperWgmmaTma | BlackwellTcgen05Tmem =>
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
                exact (WP.spec_ok _).mpr trivial
              | HopperWgmmaTma | BlackwellTcgen05Tmem =>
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
            | SplitKGemv | SplitKGemvMerge | LinearCe | LinearCeMerge =>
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
          have hfp4_wrap : ∀ (x : Result (codegen.legalize.NvidiaIsaFamily × U32)),
              x ⦃ _ => True ⦄ → (do let (nif, i) ← x; ok (md, gsm, nif, i)) ⦃ _ => True ⦄ := by
            intro x hx; exact WP.spec_bind hx (fun ⟨a, b⟩ _ => show ok (md, gsm, a, b) ⦃ _ => True ⦄ by simp only [WP.spec_ok])
          cases family with
          | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
            simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
            exact (WP.spec_ok _).mpr trivial
          | BlackwellTcgen05Tmem =>
            simp only [bind_ok, ↓reduceIte]
            apply hfp4_wrap
            cases gkk with
            | Dense | GroupedGmm | GroupedTgmm =>
              simp only [bind_ok, ↓reduceIte]
              by_cases h256 : red_k ≥ 256#u32
              · simp only [h256, ↓reduceIte, WP.spec_ok]
              · simp only [h256, ↓reduceIte]
                apply hpair
                by_cases h128 : red_k ≥ 128#u32 <;> simp only [h128, ↓reduceIte, WP.spec_ok]
            | SplitKGemv | SplitKGemvMerge | LinearCe | LinearCeMerge =>
              simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
              apply hpair; by_cases h128 : red_k ≥ 128#u32 <;> simp only [h128, ↓reduceIte, WP.spec_ok]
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
          let b0 ← match family1 with
            | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
            | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
          if b0 = true then do
            let k_unit ← match family1 with
              | .AmpereAdaMmaSync => codegen.ir.MmaDType.mma_sync_k md1
              | .HopperWgmmaTma => codegen.ir.MmaDType.wgmma_k md1
              | .BlackwellTcgen05Tmem => codegen.ir.MmaDType.tcgen05_k md1
              | .BlackwellConsumerMmaTma => codegen.ir.MmaDType.mma_sync_k md1
            let b1 ← core.num.U32.is_multiple_of tile_k k_unit
            if b1 = true then ok (core.result.Result.Ok tile_k)
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else do
            let b1 ← match gsm1 with
              | .None => ok false | .StepScales1x128 => ok false
              | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
              | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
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
      have hb0 :
          (match family1 with
           | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
           | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false) ⦃ _ => True ⦄ := by
        cases family1 <;> simp only [WP.spec_ok]
      apply WP.spec_bind hb0
      intro b0 _
      cases b0
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hb1 :
            (match gsm1 with
             | .None => ok false | .StepScales1x128 => ok false
             | .BlockScaledMxFp8 => ok true | .BlockScaledNvFp4 => ok false
             | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false) ⦃ _ => True ⦄ := by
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
      · simp only [↓reduceIte]; exact hku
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
    cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals step as ⟨_, _⟩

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
private theorem is_unscaled_plain_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (min_1cta_tn : Std.U32) :
    codegen.gemm.plan.is_unscaled_plain req min_1cta_tn ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_unscaled_plain
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals
    cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    step as ⟨b2, _⟩; cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    step as ⟨b3, _⟩; cases b3 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem blackwell_max_active_clusters_spec (sms cluster_ctas : Std.U32)
    (_hcl : cluster_ctas.val ≤ 8) :
    codegen.gemm.plan.blackwell_max_active_clusters sms cluster_ctas ⦃ c =>
      c.val ≤ sms.val / cluster_ctas.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_max_active_clusters
  by_cases h0 : cluster_ctas = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [h0, ↓reduceIte]
  have hcnz : cluster_ctas.val ≠ 0 := by scalar_tac
  by_cases hlt : sms < cluster_ctas
  · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hlt, ↓reduceIte]
  by_cases h148 : sms = 148#u32
  · simp only [h148, ↓reduceIte]
    split
    · simp only [WP.spec_ok]; decide
    · simp only [WP.spec_ok]; decide
    · step as ⟨q, hq⟩
      exact le_of_eq hq
  simp only [h148, ↓reduceIte]
  step as ⟨q, hq⟩
  exact le_of_eq hq

@[step]
private theorem is_dense_2cta_256n_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (eff_m eff_n min_1cta_tn : Std.U32) :
    codegen.gemm.plan.is_dense_2cta_256n req facts eff_m eff_n min_1cta_tn ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.is_dense_2cta_256n
  have hbody : ∀ (gkk : codegen.gemm.plan.GemmKernelKind),
      (if facts.supports_cta_group_2 = true then do
        let i ← codegen.gemm.plan.blackwell_max_active_clusters facts.multiprocessors 2#u32
        if i = 0#u32 then ok false
        else do
          let (gsm, is_step) ←
            match req.scale_mode with
            | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
            | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
            | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
            | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
            | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
            | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)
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
                  let i1 ← eff_m - 1#u32
                  let i2 ← i1 / 256#u32
                  let i3 ← i2 + 1#u32
                  let tm ← lift (UScalar.cast .U64 i3)
                  let i4 ← eff_n - 1#u32
                  let i5 ← i4 / 256#u32
                  let i6 ← i5 + 1#u32
                  let tn ← lift (UScalar.cast .U64 i6)
                  let i7 ← facts.multiprocessors / 2#u32
                  let clusters ← lift (UScalar.cast .U64 i7)
                  if clusters = 0#u64 then ok false
                  else do let i8 ← tm * tn; ok (decide (i8 ≥ clusters))
       else ok false) ⦃ _ => True ⦄ := by
    intro gkk
    cases facts.supports_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      apply WP.spec_bind (blackwell_max_active_clusters_spec facts.multiprocessors 2#u32 (by decide))
      intro i0 _
      by_cases hi0 : i0 = 0#u32
      · simp only [hi0, ↓reduceIte, WP.spec_ok]
      · simp only [hi0, ↓reduceIte]
        have hsm :
            (match req.scale_mode with
             | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
             | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
             | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
             | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
             | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
             | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ _ => True ⦄ := by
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

@[step]
private theorem blackwell_scale_and_m_pairable_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (tile_n : Std.U32) :
    codegen.gemm.plan.blackwell_scale_and_m_pairable req tile_n ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.blackwell_scale_and_m_pairable
  have hodd : ∀ (gsm : codegen.gemm.plan.GemmScaleMode),
      ((if req.requested_tile_m = 0#u32 then
          codegen.gemm.plan.is_odd_64_dense_m { req with scale_mode := gsm }
        else ok false) : Result Bool) ⦃ _ => True ⦄ := by
    intro gsm
    by_cases hrm0 : req.requested_tile_m = 0#u32
    · simp only [hrm0, ↓reduceIte]; step as ⟨_⟩
    · simp only [hrm0, ↓reduceIte, WP.spec_ok]
  have hbody : ∀ (gsm : codegen.gemm.plan.GemmScaleMode),
      ((do
        let b1 ←
          match gsm with
          | .None => ok true | .StepScales1x128 => ok true
          | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
          | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
        let needs_bs_pair ←
          if b1 = true then codegen.ir.MmaDType.is_block_scaled_fp4 req.dtype
          else ok true
        if needs_bs_pair = true then do
          let b2 ← codegen.gemm.plan.is_block_scaled_dense_pairable { req with scale_mode := gsm }
          if b2 = true then do
            let b3 ←
              if req.requested_tile_m = 0#u32 then
                codegen.gemm.plan.is_odd_64_dense_m { req with scale_mode := gsm }
              else ok false
            ok (¬ b3)
          else ok false
        else do
          let b2 ←
            if req.requested_tile_m = 0#u32 then
              codegen.gemm.plan.is_odd_64_dense_m { req with scale_mode := gsm }
            else ok false
          ok (¬ b2)) : Result Bool) ⦃ _ => True ⦄ := by
    intro gsm
    have hb1 :
        (match gsm with
         | .None => ok true | .StepScales1x128 => ok true
         | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
         | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false) ⦃ _ => True ⦄ := by
      cases gsm <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb1; intro b1 _
    have hneed :
        ((if b1 = true then codegen.ir.MmaDType.is_block_scaled_fp4 req.dtype else ok true) : Result Bool)
          ⦃ _ => True ⦄ := by
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]; step as ⟨_, _⟩
    apply WP.spec_bind hneed; intro need _
    show (if need = true then _ else _) ⦃ _ ⦄
    cases need
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_bind (hodd gsm); intro _ _; simp only [WP.spec_ok]
    · simp only [↓reduceIte]
      step as ⟨b2⟩
      show (if b2 = true then _ else _) ⦃ _ ⦄
      cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_bind (hodd gsm); intro _ _; simp only [WP.spec_ok]
  have hsm :
      (match req.scale_mode with
       | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
       | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
       | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
       | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
       | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
       | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ _ => True ⦄ := by
    cases req.scale_mode <;> simp only [WP.spec_ok]
  apply WP.spec_bind hsm
  rintro ⟨gsm, b⟩ _
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact hbody gsm
  · simp only [↓reduceIte]
    by_cases hgt : tile_n > 128#u32
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte]; exact hbody gsm

/-- Kernel kinds permitted to pair two CTAs (`tcgen05.mma.cta_group::2`) on Blackwell DC. -/
def KindAllows2Cta (k : codegen.gemm.plan.GemmKernelKind) : Prop :=
  k = .Dense ∨ k = .GroupedGmm ∨ k = .GroupedTgmm

@[step]
private theorem blackwell_can_pair_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_n : Std.U32) :
    codegen.gemm.plan.blackwell_can_pair req facts tile_n ⦃ b =>
      b = true → KindAllows2Cta req.kind ∧ facts.multiprocessors.val ≥ 2 ⦄ := by
  unfold codegen.gemm.plan.blackwell_can_pair
  have htail : ∀ (gkk : codegen.gemm.plan.GemmKernelKind),
      KindAllows2Cta req.kind → facts.multiprocessors.val ≥ 2 →
      ((do
        let b_tg ← match gkk with
          | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
          | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
          | .LinearCe => ok false | .LinearCeMerge => ok false
        if b_tg = true then ok (decide (req.n ≥ 129#u32))
        else do
          let b_gm ← match gkk with
            | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
            | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
            | .LinearCe => ok false | .LinearCeMerge => ok false
          if b_gm = true then
            if req.groups > 0#u32 then do let i ← req.m / req.groups; ok (decide (i ≥ 129#u32))
            else ok false
          else ok (decide (req.m ≥ 129#u32))) : Result Bool) ⦃ b =>
        b = true → KindAllows2Cta req.kind ∧ facts.multiprocessors.val ≥ 2 ⦄ := by
    intro gkk hall hmp2
    cases gkk <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals try (intro _; exact ⟨hall, hmp2⟩)
    by_cases hg0 : req.groups > 0#u32
    · simp only [hg0, ↓reduceIte]
      step as ⟨i, _⟩
      intro _; exact ⟨hall, hmp2⟩
    · simp only [hg0, ↓reduceIte, WP.spec_ok]; intro h; cases h
  have hpost_tile : ∀ (gkk : codegen.gemm.plan.GemmKernelKind),
      KindAllows2Cta req.kind → facts.multiprocessors.val ≥ 2 →
      ((if tile_n < 32#u32 then ok false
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
                if b9 = true then ok (decide (req.n ≥ 129#u32))
                else do
                  let b10 ← match gkk with
                    | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                    | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                    | .LinearCe => ok false | .LinearCeMerge => ok false
                  if b10 = true then
                    if req.groups > 0#u32 then do let i ← req.m / req.groups; ok (decide (i ≥ 129#u32))
                    else ok false
                  else ok (decide (req.m ≥ 129#u32))
              else ok false
            else do
              let b8 ← match gkk with
                | .Dense => ok false | .GroupedGmm => ok false | .GroupedTgmm => ok true
                | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                | .LinearCe => ok false | .LinearCeMerge => ok false
              if b8 = true then ok (decide (req.n ≥ 129#u32))
              else do
                let b9 ← match gkk with
                  | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
                  | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
                  | .LinearCe => ok false | .LinearCeMerge => ok false
                if b9 = true then
                  if req.groups > 0#u32 then do let i ← req.m / req.groups; ok (decide (i ≥ 129#u32))
                  else ok false
                else ok (decide (req.m ≥ 129#u32))
          else ok false) : Result Bool) ⦃ b =>
        b = true → KindAllows2Cta req.kind ∧ facts.multiprocessors.val ≥ 2 ⦄ := by
    intro gkk hall hmp2
    by_cases hlt32 : tile_n < 32#u32
    · simp only [hlt32, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [hlt32, ↓reduceIte]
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
          · simp only [↓reduceIte]; exact htail gkk hall hmp2
        · simp only [hgt0, ↓reduceIte]; exact htail gkk hall hmp2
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
      apply WP.spec_bind (blackwell_max_active_clusters_spec facts.multiprocessors 2#u32 (by decide))
      intro i hi
      by_cases hi0 : i = 0#u32
      · simp only [hi0, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [hi0, ↓reduceIte]
        have hmp2 : facts.multiprocessors.val ≥ 2 := by
          have hipos : i.val ≥ 1 := by scalar_tac
          have h2v : (2#u32 : Std.U32).val = 2 := by decide
          rw [h2v] at hi
          omega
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
          step as ⟨b1⟩
          show (if b1 = true then _ else _) ⦃ _ ⦄
          cases b1
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
          · simp only [↓reduceIte]; exact hpost_tile gkk hall hmp2
        · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h

/-- Total: a group's share of the rows divides by groups past one. -/
@[step]
private theorem hopper_tile_rows_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.hopper_tile_rows req ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.hopper_tile_rows
  cases req.kind <;> simp only [WP.spec_ok]
  by_cases hg : req.groups > 1#u32
  · simp only [hg, ↓reduceIte]
    have hz : req.groups ≠ 0#u32 := by intro h; rw [h] at hg; exact absurd hg (by decide)
    step as ⟨r⟩
  · simp only [hg, ↓reduceIte, WP.spec_ok]

@[step]
private theorem blackwell_select_raw_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.blackwell_select_raw_tile req facts ⦃ res =>
      (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧
      (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ∧
      (req.requested_tile_m.val = 0 → res.2.2.val = 2 → facts.multiprocessors.val ≥ 2) ⦄ := by
  unfold codegen.gemm.plan.blackwell_select_raw_tile
  step as ⟨b_fp4, _⟩
  have hnm :
      (if b_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
         | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ p =>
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
       | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false) ⦃ _ => True ⦄ := by
    cases gsm <;> simp only [WP.spec_ok]
  apply WP.spec_bind hiss
  intro is_step_scaled _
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
    have hmono : ∀ (m : Result (Std.U32 × Std.U32 × Std.U32)),
        m ⦃ res => (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧ (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ⦄ →
        m ⦃ res => (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧ (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ∧
          (req.requested_tile_m.val = 0 → res.2.2.val = 2 → facts.multiprocessors.val ≥ 2) ⦄ :=
      fun _ h => WP.spec_mono h (fun _ hr => ⟨hr.1, hr.2, fun h0 => by exfalso; scalar_tac⟩)
    apply hmono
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
      exact ⟨Or.inl rfl, fun _ => rfl⟩
    · simp only [↓reduceIte]
      have hdense : KindAllows2Cta req.kind := hb2_dense.mp rfl
      by_cases h256 : req.requested_tile_m = 256#u32
      · simp only [h256, ↓reduceIte]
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
              (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ⦄ := by
          by_cases hge16 : tn1 ≥ 16#u32
          · simp only [hge16, ↓reduceIte]
            step as ⟨b3, _⟩
            cases b3
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨Or.inl rfl, fun _ => rfl⟩
            · simp only [↓reduceIte]
              by_cases hm0 : min_2cta_tn = 0#u32
              · simp only [hm0, ↓reduceIte, WP.spec_ok]
                exact ⟨Or.inr rfl, fun h => absurd hdense h⟩
              · simp only [hm0, ↓reduceIte]
                step as ⟨b4, _⟩
                cases b4
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inl rfl, fun _ => rfl⟩
                · simp only [↓reduceIte, WP.spec_ok]
                  exact ⟨Or.inr rfl, fun h => absurd hdense h⟩
          · simp only [hge16, ↓reduceIte, WP.spec_ok]
            exact ⟨Or.inl rfl, fun _ => rfl⟩
        have hstep_ok :
            (if needs_m128 = true then
               if bs_pairable = true then
                 if tn1 ≥ 16#u32 then do
                   let b2 ← core.num.U32.is_multiple_of tn1 16#u32
                   if b2 = true then
                     if min_2cta_tn = 0#u32 then ok (256#u32, tn1, 2#u32)
                     else do
                       let b3 ← core.num.U32.is_multiple_of tn1 min_2cta_tn
                       if b3 = true then ok (256#u32, tn1, 2#u32)
                       else ok (256#u32, tn1, 1#u32)
                   else ok (256#u32, tn1, 1#u32)
                 else ok (256#u32, tn1, 1#u32)
               else ok (256#u32, tn1, 1#u32)
             else
               if tn1 ≥ 16#u32 then do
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
              (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ⦄ := by
          cases needs_m128
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact h2cta_n
          · simp only [↓reduceIte]
            cases bs_pairable
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
            · simp only [↓reduceIte]; exact h2cta_n
        cases clc_ok
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
        · simp only [↓reduceIte]
          cases is_step_scaled
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hstep_ok
          · simp only [↓reduceIte]
            by_cases h128 : tn1 ≤ 128#u32
            · simp only [h128, ↓reduceIte]; exact hstep_ok
            · simp only [h128, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
      · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl⟩
  · simp only [hrm, ↓reduceIte]
    step as ⟨eff_m⟩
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
    have hen : (if b2 = true then ok req.k else ok req.n) ⦃ _ => True ⦄ := by
      cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hen
    intro eff_n _
    step as ⟨grp_plain⟩
    have hsc :
        (match gsm with
         | .None => ok true | .StepScales1x128 => ok false
         | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
         | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false) ⦃ _ => True ⦄ := by
      cases gsm <;> simp only [WP.spec_ok]
    apply WP.spec_bind hsc
    intro b_none _
    have hlie :
        (if b_none = true then
           codegen.gemm.plan.blackwell_tgmm_rows_mn { req with kind := gkk, scale_mode := gsm }
         else ok false) ⦃ _ => True ⦄ := by
      cases b_none
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]; step
    apply WP.spec_bind hlie
    intro rows_lie _
    refine WP.spec_bind (Pₘ := fun p => p.1 = req.dtype ∧ p.2.1 = facts) ?_ (fun p hp => ?_)
    · by_cases h256 : eff_n ≥ 256#u32
      · simp only [h256, ↓reduceIte]
        have hmd :
            (match req.dtype with
             | .Bf16 => ok (.Bf16, false) | .F16 => ok (.F16, false)
             | .Tf32 => ok (.Tf32, true) | .F8E4M3 => ok (.F8E4M3, false)
             | .F8E5M2 => ok (.F8E5M2, false) | .NvFp4 => ok (.NvFp4, false)
             | .MxFp4 => ok (.MxFp4, false)) ⦃ (q : codegen.ir.MmaDType × Bool) => q.1 = req.dtype ⦄ := by
          cases req.dtype <;> simp only [WP.spec_ok]
        apply WP.spec_bind hmd
        rintro ⟨md1, b_tf32⟩ hmd1
        dsimp only at hmd1
        refine WP.spec_bind (Pₘ := fun q => q.1 = facts) ?_ (fun q hq => ?_)
        · cases b_tf32
          · simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨i, _⟩
            step as ⟨pad256, _⟩
            step as ⟨i1, _⟩
            step as ⟨pad64, _⟩
            step as ⟨i2, _⟩
            step as ⟨tiles256, _⟩
            step as ⟨i3, _⟩
            step as ⟨i4, _⟩
            by_cases hle : i3 ≤ i4
            · simp only [hle, ↓reduceIte]
              step as ⟨i5, _⟩
              by_cases hlt : i5 < facts.multiprocessors
              · simp only [hlt, ↓reduceIte, bind_ok, WP.spec_ok]
              · simp only [hlt, ↓reduceIte, bind_ok, WP.spec_ok]
            · simp only [hle, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            by_cases h128 : eff_n ≥ 128#u32
            · simp only [h128, ↓reduceIte, bind_ok, WP.spec_ok]
            · simp only [h128, ↓reduceIte, bind_ok, WP.spec_ok]
        obtain ⟨ntf, i_tn⟩ := q
        dsimp only at hq
        exact (WP.spec_ok _).mpr ⟨hmd1, hq⟩
      · simp only [h256, ↓reduceIte]
        by_cases h128 : eff_n ≥ 128#u32
        · simp only [h128, ↓reduceIte, bind_ok, WP.spec_ok]; exact ⟨trivial, trivial⟩
        · simp only [h128, ↓reduceIte, bind_ok, WP.spec_ok]; exact ⟨trivial, trivial⟩
    obtain ⟨md, facts0, eff_tn⟩ := p
    obtain ⟨hmd, hf0⟩ := hp
    dsimp only at hmd hf0
    subst facts0
    subst md
    have hb3_gmm :
        (match gkk with
         | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
         | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
         | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
      cases gkk <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb3_gmm
    intro b3 _
    have hgrp_wide :
        (if b3 = true then
           if grp_plain = true then
             if eff_m ≥ 128#u32 then
               if eff_n ≥ 256#u32 then do
                 let i ← core.num.U32.div_ceil eff_m 128#u32
                 let i1 ← lift (UScalar.cast .U64 i)
                 let i2 ← core.num.U32.div_ceil eff_n 256#u32
                 let i3 ← lift (UScalar.cast .U64 i2)
                 let i4 ← core.num.U64.saturating_mul i1 i3
                 let i5 ← lift (UScalar.cast .U64 facts.multiprocessors)
                 ok (facts, decide (i4 ≥ i5))
               else ok (facts, false)
             else ok (facts, false)
           else ok (facts, false)
         else ok (facts, false)) ⦃ p => p.1 = facts ⦄ := by
      cases b3
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases grp_plain
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases hm128 : eff_m ≥ 128#u32
          · simp only [hm128, ↓reduceIte]
            by_cases hn256 : eff_n ≥ 256#u32
            · simp only [hn256, ↓reduceIte]
              step as ⟨i, _⟩
              simp only [lift, bind_ok]
              step as ⟨i2, _⟩
              step as ⟨i4, _⟩
            · simp only [hn256, ↓reduceIte, WP.spec_ok]
          · simp only [hm128, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hgrp_wide
    rintro ⟨facts1, grp_wide_n⟩ hf1
    dsimp only at hf1
    subst facts1
    let def_tn : Result Std.U32 := do
      let b4 ← codegen.gemm.plan.is_dense_2cta_256n
        { req with kind := gkk, scale_mode := gsm }
        facts eff_m eff_n min_1cta_tn
      if b4 = true then ok 256#u32
      else if grp_wide_n = true then ok 256#u32
      else do
        let b5 ← codegen.gemm.plan.is_dense_odd_half_n
          { req with kind := gkk, scale_mode := gsm } eff_n min_1cta_tn
        if b5 = true then eff_n / 2#u32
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
        else if min_1cta_tn > 64#u32 then ok min_1cta_tn else ok 64#u32
    have hdef_tn : def_tn ⦃ _ => True ⦄ := by
      dsimp only [def_tn]
      step as ⟨b_2cta⟩
      cases b_2cta
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases grp_wide_n
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨b_half⟩
          cases b_half
          · simp only [Bool.false_eq_true, ↓reduceIte]; split_ifs <;> simp only [WP.spec_ok]
          · simp only [↓reduceIte]; step as ⟨_, _⟩
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    have hetn :
        (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n
         else if rows_lie = true then
           if eff_n ≥ 128#u32 then ok eff_tn else def_tn
         else def_tn) ⦃ _ => True ⦄ := by
      by_cases hrtn : req.requested_tile_n > 0#u32
      · simp only [hrtn, ↓reduceIte, WP.spec_ok]
      · simp only [hrtn, ↓reduceIte]
        cases rows_lie
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdef_tn
        · simp only [↓reduceIte]
          by_cases h128 : eff_n ≥ 128#u32
          · simp only [h128, ↓reduceIte, WP.spec_ok]
          · simp only [h128, ↓reduceIte]; exact hdef_tn
    apply WP.spec_bind hetn
    intro eff_tn1 _
    have hact_g : (if req.m < req.groups then ok req.m else ok req.groups) ⦃ _ => True ⦄ := by
      split_ifs <;> simp only [WP.spec_ok]
    apply WP.spec_bind hact_g
    intro active_g _
    have hb4_gmm :
        (match gkk with
         | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
         | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
         | .LinearCe => ok false | .LinearCeMerge => ok false) ⦃ _ => True ⦄ := by
      cases gkk <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb4_gmm
    intro b4 _
    have hsparse :
        (if b4 = true then
           if grp_plain = true then
             if req.groups > 1#u32 then
               if eff_n ≥ 128#u32 then do
                 let i ← lift (UScalar.cast .U64 active_g)
                 let i1 ← eff_n / 128#u32
                 let i2 ← lift (UScalar.cast .U64 i1)
                 let i3 ← core.num.U64.saturating_mul i i2
                 let i4 ← lift (UScalar.cast .U64 facts.multiprocessors)
                 ok (facts, decide (i3 ≥ i4))
               else ok (facts, false)
             else ok (facts, false)
           else ok (facts, false)
         else ok (facts, false)) ⦃ p => p.1 = facts ⦄ := by
      cases b4
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases grp_plain
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases hg1 : req.groups > 1#u32
          · simp only [hg1, ↓reduceIte]
            by_cases hn128 : eff_n ≥ 128#u32
            · simp only [hn128, ↓reduceIte]
              simp only [lift, bind_ok]
              step as ⟨i1, _⟩
              step as ⟨i3, _⟩
            · simp only [hn128, ↓reduceIte, WP.spec_ok]
          · simp only [hg1, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hsparse
    rintro ⟨facts2, sparse_gmm_n128⟩ hf2
    dsimp only at hf2 ⊢
    subst facts2
    have hsmall :
        (if req.requested_tile_n > 0#u32 then ok (64#u32, eff_tn1, 1#u32)
         else if min_1cta_tn > 64#u32 then ok (64#u32, min_1cta_tn, 1#u32)
         else if sparse_gmm_n128 = true then ok (64#u32, 128#u32, 1#u32)
         else ok (64#u32, 64#u32, 1#u32))
        ⦃ res => (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧
          (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ∧
          (req.requested_tile_m.val = 0 → res.2.2.val = 2 → facts.multiprocessors.val ≥ 2) ⦄ := by
      by_cases h1 : req.requested_tile_n > 0#u32
      · simp only [h1, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      simp only [h1, ↓reduceIte]
      by_cases h2 : min_1cta_tn > 64#u32
      · simp only [h2, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      simp only [h2, ↓reduceIte]
      cases sparse_gmm_n128
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
    have h1cta :
        (if eff_m ≥ 128#u32 then ok (128#u32, eff_tn1, 1#u32)
         else if needs_m128 = true then ok (128#u32, eff_tn1, 1#u32)
         else if grp_plain = true then
           if eff_tn1 < 64#u32 then ok (128#u32, eff_tn1, 1#u32)
           else if req.k < 64#u32 then ok (128#u32, eff_tn1, 1#u32)
           else if req.requested_tile_n > 0#u32 then ok (64#u32, eff_tn1, 1#u32)
           else if min_1cta_tn > 64#u32 then ok (64#u32, min_1cta_tn, 1#u32)
           else if sparse_gmm_n128 = true then ok (64#u32, 128#u32, 1#u32)
           else ok (64#u32, 64#u32, 1#u32)
         else if req.requested_tile_n > 0#u32 then ok (64#u32, eff_tn1, 1#u32)
         else if min_1cta_tn > 64#u32 then ok (64#u32, min_1cta_tn, 1#u32)
         else if sparse_gmm_n128 = true then ok (64#u32, 128#u32, 1#u32)
         else ok (64#u32, 64#u32, 1#u32))
        ⦃ res => (res.2.2.val = 1 ∨ res.2.2.val = 2) ∧
          (¬ KindAllows2Cta req.kind → res.2.2.val = 1) ∧
          (req.requested_tile_m.val = 0 → res.2.2.val = 2 → facts.multiprocessors.val ≥ 2) ⦄ := by
      by_cases hm : eff_m ≥ 128#u32
      · simp only [hm, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      simp only [hm, ↓reduceIte]
      cases needs_m128
      swap
      · simp only [↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      simp only [Bool.false_eq_true, ↓reduceIte]
      cases grp_plain
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hsmall
      simp only [↓reduceIte]
      by_cases htn : eff_tn1 < 64#u32
      · simp only [htn, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      simp only [htn, ↓reduceIte]
      by_cases hk : req.k < 64#u32
      · simp only [hk, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
      simp only [hk, ↓reduceIte]; exact hsmall
    -- A kernel gradient whose rows lie takes one CTA's tile, its CTA group 1.
    cases rows_lie
    swap
    · simp only [↓reduceIte]
      step as ⟨b5⟩
      cases b5
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hlt128 : eff_m < 128#u32
        · simp only [hlt128, ↓reduceIte, WP.spec_ok]; exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
        · simp only [hlt128, ↓reduceIte]; exact h1cta
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
    simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b5, hb5⟩
    cases b5
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨b6⟩
      cases b6
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact h1cta
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩
    · simp only [↓reduceIte, WP.spec_ok]
      have ⟨hd, hmp2⟩ := hb5 rfl
      exact ⟨Or.inr rfl, fun h => absurd (by rw [← hgkk]; exact hd) h, fun _ _ => hmp2⟩

/-- Number of N-tiles sharing A via Blackwell 4-CTA `2x2` multicast (`2` for 4-CTA paired Blackwell, else `1`). -/
def blackwellAMcastPeersNat (f : codegen.legalize.NvidiaIsaFamily) (cta_group_2 : Bool) (cluster_ctas : ℕ) : ℕ :=
  match f with
  | .BlackwellTcgen05Tmem => if cta_group_2 = true ∧ cluster_ctas = 4 then 2 else 1
  | _ => 1

@[step]
private theorem blackwell_a_mcast_peers_of_spec
    (exec_family : codegen.legalize.NvidiaIsaFamily) (cta_group cluster_ctas : Std.U32) :
    codegen.gemm.plan.blackwell_a_mcast_peers_of exec_family cta_group cluster_ctas ⦃ p =>
      p.val = blackwellAMcastPeersNat exec_family (decide (cta_group = 2#u32)) cluster_ctas.val ∧
      1 ≤ p.val ∧ p.val ≤ 2 ⦄ := by
  unfold codegen.gemm.plan.blackwell_a_mcast_peers_of blackwellAMcastPeersNat
  cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals try exact ⟨rfl, by decide, by decide⟩
  by_cases hcg : cta_group = 2#u32
  · simp only [hcg, ↓reduceIte]
    by_cases hcl : cluster_ctas = 4#u32
    · simp only [hcl, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, by decide⟩
    · simp only [hcl, ↓reduceIte, WP.spec_ok]
      have hclne : cluster_ctas.val ≠ 4 := fun h => hcl (UScalar.eq_of_val_eq h)
      exact ⟨by simp [hclne], by decide, by decide⟩
  · simp only [hcg, ↓reduceIte, WP.spec_ok]
    exact ⟨by simp, by decide, by decide⟩

@[step]
private theorem blackwell_is_layout_b_spec
    (exec_family : codegen.legalize.NvidiaIsaFamily) (tile_m cta_group : Std.U32) :
    codegen.gemm.plan.blackwell_is_layout_b exec_family tile_m cta_group ⦃ b =>
      b = true ↔ exec_family = .BlackwellTcgen05Tmem ∧ cta_group.val = 2 ∧ tile_m.val = 128 ⦄ := by
  unfold codegen.gemm.plan.blackwell_is_layout_b
  cases exec_family
  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨False.elim, fun h => by cases h.1⟩
  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨False.elim, fun h => by cases h.1⟩
  · simp only [bind_ok, ↓reduceIte]
    by_cases hcg : cta_group = 2#u32
    · simp only [hcg, ↓reduceIte, WP.spec_ok]
      by_cases h128 : tile_m = 128#u32
      · simp only [h128, decide_true]
        exact ⟨fun _ => ⟨trivial, by decide, by decide⟩, fun _ => trivial⟩
      · simp only [h128, decide_false, Bool.false_eq_true]
        exact ⟨False.elim, fun h => absurd (UScalar.eq_of_val_eq h.2.2) h128⟩
    · simp only [hcg, ↓reduceIte, WP.spec_ok, Bool.false_eq_true]
      exact ⟨False.elim, fun h => absurd (UScalar.eq_of_val_eq h.2.1) hcg⟩
  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨False.elim, fun h => by cases h.1⟩

@[step]
private theorem blackwell_plain_dense_tma_base_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (b_parts : Std.U8) :
    codegen.gemm.plan.blackwell_plain_dense_tma_base req facts b_parts ⦃ b =>
      b = true →
        req.kind = .Dense ∧
        req.scale_mode = .None ∧
        facts.family = .BlackwellTcgen05Tmem ∧
        facts.supports_tma = true ⦄ := by
  unfold codegen.gemm.plan.blackwell_plain_dense_tma_base
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  any_goals (intro h; cases h)
  cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  any_goals (intro h; cases h)
  cases facts.family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  any_goals (intro h; cases h)
  cases facts.supports_tma
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [↓reduceIte]
  cases req.output_dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  any_goals (intro h; cases h)
  all_goals
    cases req.epilogue <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals first | (intro h; exact False.elim h) | (intro _; exact ⟨trivial, trivial, trivial, trivial⟩)

@[step]
private theorem blackwell_dense_wide_n_eligible_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (b_parts : Std.U8) :
    codegen.gemm.plan.blackwell_dense_wide_n_eligible req facts b_parts ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.blackwell_dense_wide_n_eligible
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    cases facts.supports_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases req.dtype <;> simp only [WP.spec_ok]

@[step]
private theorem blackwell_dc_max_tile_n_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.blackwell_dc_max_tile_n req facts ⦃ mt => mt.val ≤ 512 ⦄ := by
  unfold codegen.gemm.plan.blackwell_dc_max_tile_n
  have hwide : ∀ (gsm : codegen.gemm.plan.GemmScaleMode),
      (do
        let b1 ← codegen.gemm.plan.blackwell_dense_wide_n_eligible { req with scale_mode := gsm } facts 1#u8
        if b1 = true then
          if req.requested_tile_n = 384#u32 then
            if req.requested_tile_m = 0#u32 then ok 512#u32
            else if req.requested_tile_m = 256#u32 then ok 512#u32 else ok 256#u32
          else if req.requested_tile_n = 512#u32 then
            if req.requested_tile_m = 0#u32 then ok 512#u32
            else if req.requested_tile_m = 256#u32 then ok 512#u32 else ok 256#u32
          else ok 256#u32
        else ok 256#u32) ⦃ mt => mt.val ≤ 512 ⦄ := by
    intro gsm
    step as ⟨b1⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; decide
    · simp only [↓reduceIte]
      split_ifs <;> simp only [WP.spec_ok] <;> decide
  apply WP.spec_bind (Pₘ := fun (_ : codegen.gemm.plan.GemmScaleMode × Bool) => True)
  · cases req.scale_mode <;> simp only [WP.spec_ok]
  rintro ⟨gsm, b⟩ _
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact hwide gsm
  · simp only [↓reduceIte, WP.spec_ok]; decide

@[step]
private theorem blackwell_dc_tile_n_valid_spec
    (tm tn raw_cg max_tn : Std.U32) (dtype : codegen.ir.MmaDType) :
    codegen.gemm.plan.blackwell_dc_tile_n_valid tm tn raw_cg max_tn dtype ⦃ b =>
      b = true → tn.val > 0 ∧ tn.val ≤ max_tn.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_dc_tile_n_valid
  by_cases h0 : tn = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [h0, ↓reduceIte]
  by_cases hgt : tn > max_tn
  · simp only [hgt, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [hgt, ↓reduceIte]
  have hok : tn.val > 0 ∧ tn.val ≤ max_tn.val := by scalar_tac
  by_cases hle : tn <= 256#u32
  · simp only [hle, ↓reduceIte, WP.spec_ok]; intro _; exact hok
  · simp only [hle, ↓reduceIte]
    step as ⟨b, _⟩
    exact hok

set_option maxHeartbeats 800000 in
@[step]
private theorem derive_blackwell_dc_tile_cluster_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (requested_cluster : Std.U32) :
    codegen.gemm.plan.derive_blackwell_dc_tile_cluster req facts requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧ tn.val ≤ 512 ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        1 ≤ cl.val ∧ cl.val ≤ 4 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
        (cl.val > 1 → facts.multiprocessors.val ≥ cl.val) ⦄ := by
  unfold codegen.gemm.plan.derive_blackwell_dc_tile_cluster
  step as ⟨b_fp4, _⟩
  have hnm :
      (if b_fp4 = true then ok (req.scale_mode, true)
       else match req.scale_mode with
         | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
         | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
         | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, true)
         | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
         | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ _ => True ⦄ := by
    cases b_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hnm
  rintro ⟨gsm, needs_m128⟩ _
  step as ⟨max_tn, hmax_tn⟩
  apply WP.spec_bind (blackwell_select_raw_tile_spec { req with scale_mode := gsm } facts)
  rintro ⟨tm, tn, raw_cg⟩ ⟨hcg_12, hcg_nd, _⟩
  dsimp only at hcg_12 hcg_nd
  step as ⟨valid_tn, hvalid_tn⟩
  cases valid_tn
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  obtain ⟨htn_pos, htn_le_max⟩ := hvalid_tn rfl
  have htn_le512 : tn.val ≤ 512 := by omega
  apply WP.spec_bind (bq_min_tile_n_spec req.epilogue req.output_dtype false true)
  intro min_2cta_tn _
  apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmKernelKind × codegen.gemm.plan.GemmScaleMode × Bool) =>
      p.1 = req.kind ∧ (p.2.2 = true → KindAllows2Cta req.kind))
  · have htn16 :
        (if tn ≥ 16#u32 then do
           let b6 ← core.num.U32.is_multiple_of tn 16#u32
           if b6 = true then
             if min_2cta_tn = 0#u32 then ok true else core.num.U32.is_multiple_of tn min_2cta_tn
           else ok false
         else ok false) ⦃ _ => True ⦄ := by
      by_cases h16 : tn ≥ 16#u32
      · simp only [h16, ↓reduceIte]
        step as ⟨bm, _⟩
        cases bm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases hm0 : min_2cta_tn = 0#u32
          · simp only [hm0, ↓reduceIte, WP.spec_ok]
          · simp only [hm0, ↓reduceIte]; step as ⟨_, _⟩
      · simp only [h16, ↓reduceIte, WP.spec_ok]
    by_cases h128 : tm = 128#u32
    · simp only [h128, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmKernelKind × Bool) =>
        p.1 = req.kind ∧ (p.2 = true → KindAllows2Cta req.kind))
      · cases req.kind <;> simp only [WP.spec_ok] <;>
          first | exact ⟨trivial, fun _ => Or.inl rfl⟩ | exact ⟨trivial, fun _ => Or.inr (Or.inl rfl)⟩
                | exact ⟨trivial, fun h => by cases h⟩
      rintro ⟨gkk1, b2⟩ ⟨hgkk1, hb2⟩
      dsimp only at hgkk1 hb2
      apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmScaleMode × Bool) =>
        p.2 = true → KindAllows2Cta req.kind)
      · show (if b2 = true then _ else _) ⦃ _ ⦄
        cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
        · simp only [↓reduceIte]
          have hallow := hb2 rfl
          cases needs_m128
          · simp only [Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
            · cases gsm <;> simp only [WP.spec_ok]
            intro b4 _
            apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
            · cases b4
              · simp only [Bool.false_eq_true, ↓reduceIte]
                cases req.uses_clc
                · simp only [Bool.false_eq_true, ↓reduceIte]; exact htn16
                · simp only [↓reduceIte]
                  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
                  · unfold codegen.gemm.plan.GemmKernelKind.is_dense; cases gkk1 <;> simp
                  intro bd _
                  cases bd
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [↓reduceIte]; exact htn16
              · simp only [↓reduceIte, WP.spec_ok]
            intro _ _
            simp only [WP.spec_ok]; intro _; exact hallow
          · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
      rintro ⟨gsm2, b3⟩ hb3
      dsimp only at hb3
      exact (WP.spec_ok _).mpr ⟨hgkk1, hb3⟩
    · simp only [h128, ↓reduceIte, WP.spec_ok]
      exact ⟨trivial, fun h => by cases h⟩
  rintro ⟨gkk, gsm1, layout_b_ok⟩ ⟨hgkk, hlb_ok⟩
  dsimp only at hgkk hlb_ok
  show (if requested_cluster = 4#u32 then _ else _) ⦃ _ ⦄
  have hfinish_core : ∀ (cg cl : Std.U32),
      (cg.val = 1 ∨ cg.val = 2) → 1 ≤ cl.val → cl.val ≤ 4 →
      (¬ KindAllows2Cta req.kind → cg.val = 1) →
      (cl.val > 1 → facts.multiprocessors.val ≥ cl.val) →
      (do
        let local_m ← tm / cg
        let valid_lm ←
          if local_m = 128#u32 then ok true
          else if local_m = 64#u32 then ok (¬ needs_m128)
          else ok false
        let n_align ← if cg = 2#u32 then ok 16#u32 else ok 8#u32
        if valid_lm = true then do
          let b2 ← core.num.U32.is_multiple_of tn n_align
          if b2 = true then ok (core.result.Result.Ok (tm, tn, cg, cl, 1#u32, false))
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          let (tm', tn', cg', cl', wg', _) := res
          tm'.val ≥ 32 ∧ tn'.val ≥ 8 ∧ tn'.val ≤ 512 ∧
          (cg'.val = 1 ∨ cg'.val = 2) ∧ 1 ≤ cl'.val ∧ cl'.val ≤ 4 ∧
          (wg'.val = 1 ∨ wg'.val = 2) ∧ (¬ KindAllows2Cta req.kind → cg'.val = 1) ∧
          (cl'.val > 1 → facts.multiprocessors.val ≥ cl'.val) ⦄ := by
    intro cg cl hcg hcl1 hcl4 hnd hcap
    have hcg_pos : cg.val > 0 := by omega
    step as ⟨local_m, hlm⟩
    have hvl :
        (if local_m = 128#u32 then ok true
         else if local_m = 64#u32 then ok (¬ needs_m128)
         else ok false) ⦃ vl => vl = true → local_m.val = 128 ∨ local_m.val = 64 ⦄ := by
      by_cases h128 : local_m = 128#u32
      · simp only [h128, ↓reduceIte, WP.spec_ok]; intro _; left; scalar_tac
      simp only [h128, ↓reduceIte]
      by_cases h64 : local_m = 64#u32
      · simp only [h64, ↓reduceIte, WP.spec_ok]; intro _; right; scalar_tac
      simp only [h64, ↓reduceIte, WP.spec_ok]; intro h; cases h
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
        rcases hcg with hc | hc <;> rcases hlm_v with hlm1 | hlm1 <;> (rw [hc, hlm1] at hmul; omega)
      step as ⟨bm, hbm⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
        have htn_mod : tn.val % n_align.val = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
        have htn_ge8 : tn.val ≥ 8 := by
          rcases hna_v with h | h <;> (rw [h] at htn_mod; omega)
        exact ⟨htm_ge, htn_ge8, htn_le512, hcg, hcl1, hcl4, Or.inl rfl, hnd, hcap⟩
  have hfinish : ∀ (cg cl : Std.U32),
      (cg.val = 1 ∨ cg.val = 2) → 1 ≤ cl.val → cl.val ≤ 4 →
      (¬ KindAllows2Cta req.kind → cg.val = 1) →
      (if cl > 1#u32 then do
        let i ← codegen.gemm.plan.blackwell_max_active_clusters facts.multiprocessors cl
        if i = 0#u32 then ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else do
          let local_m ← tm / cg
          let valid_lm ←
            if local_m = 128#u32 then ok true
            else if local_m = 64#u32 then ok (¬ needs_m128)
            else ok false
          let n_align ← if cg = 2#u32 then ok 16#u32 else ok 8#u32
          if valid_lm = true then do
            let b2 ← core.num.U32.is_multiple_of tn n_align
            if b2 = true then ok (core.result.Result.Ok (tm, tn, cg, cl, 1#u32, false))
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
       else do
        let local_m ← tm / cg
        let valid_lm ←
          if local_m = 128#u32 then ok true
          else if local_m = 64#u32 then ok (¬ needs_m128)
          else ok false
        let n_align ← if cg = 2#u32 then ok 16#u32 else ok 8#u32
        if valid_lm = true then do
          let b2 ← core.num.U32.is_multiple_of tn n_align
          if b2 = true then ok (core.result.Result.Ok (tm, tn, cg, cl, 1#u32, false))
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          let (tm', tn', cg', cl', wg', _) := res
          tm'.val ≥ 32 ∧ tn'.val ≥ 8 ∧ tn'.val ≤ 512 ∧
          (cg'.val = 1 ∨ cg'.val = 2) ∧ 1 ≤ cl'.val ∧ cl'.val ≤ 4 ∧
          (wg'.val = 1 ∨ wg'.val = 2) ∧ (¬ KindAllows2Cta req.kind → cg'.val = 1) ∧
          (cl'.val > 1 → facts.multiprocessors.val ≥ cl'.val) ⦄ := by
    intro cg cl hcg hcl1 hcl4 hnd
    by_cases hgt1 : cl > 1#u32
    · simp only [hgt1, ↓reduceIte]
      apply WP.spec_bind (blackwell_max_active_clusters_spec facts.multiprocessors cl (by omega))
      intro i hi
      by_cases hi0 : i = 0#u32
      · simp only [hi0, ↓reduceIte, WP.spec_ok]
      · simp only [hi0, ↓reduceIte]
        have hcap : cl.val > 1 → facts.multiprocessors.val ≥ cl.val := fun _ => by
          have hipos : i.val ≥ 1 := by scalar_tac
          exact (Nat.div_pos_iff.mp (by omega : 0 < facts.multiprocessors.val / cl.val)).2
        exact hfinish_core cg cl hcg hcl1 hcl4 hnd hcap
    · simp only [hgt1, ↓reduceIte]
      have hcap : cl.val > 1 → facts.multiprocessors.val ≥ cl.val := fun h => by
        exfalso; scalar_tac
      exact hfinish_core cg cl hcg hcl1 hcl4 hnd hcap
  by_cases hrc4 : requested_cluster = 4#u32
  · rw [ite_eq_left hrc4]
    apply WP.spec_bind (Pₘ := fun (b2 : Bool) => b2 = true ↔ gkk = .Dense)
    · unfold codegen.gemm.plan.GemmKernelKind.is_dense; cases gkk <;> simp
    intro b2 hb2
    have hmcast_tail :
        (if req.m ≥ tm then do
           let i ← core.num.U32.div_ceil req.n tn
           if i ≥ 2#u32 then do
             let b4 ←
               if facts.portable_cluster_ctas ≥ 4#u32 then do
                 let i1 ← codegen.gemm.plan.blackwell_max_active_clusters facts.multiprocessors 4#u32
                 ok (decide (i1 ≥ 1#u32))
               else ok false
             ok (facts, b4)
           else ok (facts, false)
         else ok (facts, false)) ⦃ p => p.1 = facts ⦄ := by
      by_cases hm : req.m ≥ tm
      · simp only [hm, ↓reduceIte]
        have htn_nz : tn.val ≠ 0 := by omega
        step as ⟨i, _⟩
        by_cases hi : i ≥ 2#u32
        · simp only [hi, ↓reduceIte]
          apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
          · by_cases hpc : facts.portable_cluster_ctas ≥ 4#u32
            · simp only [hpc, ↓reduceIte]
              apply WP.spec_bind (blackwell_max_active_clusters_spec facts.multiprocessors 4#u32 (by decide))
              intro _ _; simp only [WP.spec_ok]
            · simp only [hpc, ↓reduceIte, WP.spec_ok]
          intro _ _; simp only [WP.spec_ok]
        · simp only [hi, ↓reduceIte, WP.spec_ok]
      · simp only [hm, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaTargetFacts × Bool) =>
        p.1 = facts ∧ (p.2 = true → KindAllows2Cta req.kind))
    · cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
      · simp only [↓reduceIte]
        have hallow : KindAllows2Cta req.kind := Or.inl (hgkk.symm.trans (hb2.mp rfl))
        cases req.persistent
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
        · simp only [↓reduceIte]
          cases req.uses_clc
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases needs_m128
            · simp only [Bool.false_eq_true, ↓reduceIte]
              apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
              · cases gsm1 <;> simp only [WP.spec_ok]
              intro b3 _
              cases b3
              · simp only [Bool.false_eq_true, ↓reduceIte]
                by_cases h2 : raw_cg = 2#u32
                · simp only [h2, ↓reduceIte]; exact WP.spec_mono hmcast_tail (fun _ hp => ⟨hp, fun _ => hallow⟩)
                · simp only [h2, ↓reduceIte]
                  cases layout_b_ok
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
                  · simp only [↓reduceIte]; exact WP.spec_mono hmcast_tail (fun _ hp => ⟨hp, fun _ => hallow⟩)
              · simp only [↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
            · simp only [↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
          · simp only [↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h => by cases h⟩
    rintro ⟨facts1, mcast_4_ok⟩ ⟨hfacts1, hm4⟩
    dsimp only at hfacts1 hm4
    subst hfacts1
    show (if mcast_4_ok = true then _ else _) ⦃ _ ⦄
    cases mcast_4_ok
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      exact hfinish 2#u32 4#u32 (Or.inr rfl) (by decide) (by decide) (fun h => absurd (hm4 rfl) h)
  rw [ite_eq_right hrc4]
  by_cases hrc2 : requested_cluster = 2#u32
  · rw [ite_eq_left hrc2]
    by_cases h2 : raw_cg = 2#u32
    · rw [ite_eq_left h2]
      have hallow2 : ¬ KindAllows2Cta req.kind → (2#u32 : Std.U32).val = 1 := fun h => by
        have h1 := hcg_nd h
        rw [h2] at h1; exact h1
      exact hfinish 2#u32 2#u32 (Or.inr rfl) (by decide) (by decide) hallow2
    · rw [ite_eq_right h2]
      show (if layout_b_ok = true then _ else _) ⦃ _ ⦄
      cases layout_b_ok
      · rw [ite_eq_right Bool.false_ne_true]; exact (WP.spec_ok _).mpr trivial
      · rw [ite_eq_left rfl]
        exact hfinish 2#u32 2#u32 (Or.inr rfl) (by decide) (by decide) (fun h => absurd (hlb_ok rfl) h)
  rw [ite_eq_right hrc2]
  by_cases hrc1 : requested_cluster = 1#u32
  · rw [ite_eq_left hrc1]
    by_cases h1 : raw_cg = 1#u32
    · rw [ite_eq_left h1]
      exact hfinish 1#u32 1#u32 (Or.inl rfl) (by decide) (by decide) (fun _ => rfl)
    · rw [ite_eq_right h1]; exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_right hrc1]
  by_cases hgt2 : requested_cluster > 2#u32
  · rw [ite_eq_left hgt2]; exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_right hgt2]
  exact hfinish raw_cg raw_cg hcg_12 (by omega) (by omega) hcg_nd

@[step]
private theorem hopper_select_raw_tile_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.hopper_select_raw_tile req facts ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.hopper_select_raw_tile
  step as ⟨eff_m⟩
  apply WP.spec_bind (Pₘ := fun (_ : codegen.gemm.plan.GemmKernelKind × Bool) => True)
  · cases req.kind <;> simp only [WP.spec_ok]
  rintro ⟨gkk, b⟩ _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  intro eff_n _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro tm _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases gkk <;> simp only [WP.spec_ok]
  intro b1 _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
      · unfold codegen.gemm.plan.GemmScaleMode.is_per_step
        cases req.scale_mode <;> simp only [WP.spec_ok]
      intro b2 _
      cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨b3, _⟩
        cases b3
        · simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hm128 : eff_m ≥ 128#u32
          · simp only [hm128, ↓reduceIte]
            by_cases hn256 : eff_n ≥ 256#u32
            · simp only [hn256, ↓reduceIte, lift, bind_ok]
              step*
            · simp only [hn256, ↓reduceIte, WP.spec_ok]
          · simp only [hm128, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
  intro tgmm_wide_n _
  step as ⟨hopper_plain_unscaled⟩
  by_cases hrn : req.requested_tile_n > 0#u32
  · simp only [hrn, ↓reduceIte, WP.spec_ok]
  · simp only [hrn, ↓reduceIte]
    cases tgmm_wide_n
    · simp only [Bool.false_eq_true, ↓reduceIte]
      split_ifs <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]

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
        · simp only [Bool.false_eq_true, ↓reduceIte]
          split_ifs
          · simp only [WP.spec_ok]
          · cases req.kind <;> simp only [WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases h2 : (cwg != 2#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split_ifs
        · simp only [WP.spec_ok]
        · cases req.kind <;> simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem hopper_cluster_ctas_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (tm : U32) :
    codegen.gemm.plan.hopper_cluster_ctas req facts tm ⦃ cl =>
      cl.val = 1 ∨
      (cl.val = 2 ∧ tm.val = 256 ∧ req.kind = .Dense ∧ req.persistent = true ∧
       req.uses_clc = false ∧ 2 ≤ facts.multiprocessors.val) ⦄ := by
  unfold codegen.gemm.plan.hopper_cluster_ctas
  by_cases h256 : tm = 256#u32
  · simp only [h256, ↓reduceIte]
    cases hk : req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals try exact Or.inl rfl
    cases hp : req.persistent <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · cases hc : req.uses_clc <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · exact Or.inl rfl
      · exact Or.inl rfl
    · cases hc : req.uses_clc <;> simp only [Bool.false_eq_true, ↓reduceIte]
      · by_cases hmp : facts.multiprocessors ≥ 2#u32
        · simp only [hmp, ↓reduceIte, WP.spec_ok]
          exact Or.inr ⟨rfl, rfl, trivial, trivial, trivial, by scalar_tac⟩
        · simp only [hmp, ↓reduceIte, WP.spec_ok]; exact Or.inl rfl
      · simp only [WP.spec_ok]; exact Or.inl rfl
  · simp only [h256, ↓reduceIte, WP.spec_ok]; exact Or.inl rfl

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
        1 ≤ cl.val ∧ cl.val ≤ 2 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
        (cl.val = 2 → req.kind = .Dense ∧ tm.val = 256 ∧ req.persistent = true ∧ req.uses_clc = false) ⦄ := by
  unfold codegen.gemm.plan.derive_hopper_tile
  step as ⟨tm, tn⟩
  step as ⟨cluster, hcl⟩
  have hcl_pos : 0 < cluster.val := by rcases hcl with h | h <;> omega
  have hcl1 : 1 ≤ cluster.val := by rcases hcl with h | h <;> omega
  have hcl2 : cluster.val ≤ 2 := by rcases hcl with h | h <;> omega
  step as ⟨local_tm, hltm⟩
  by_cases htm0 : local_tm = 0#u32
  · simp only [htm0, ↓reduceIte, WP.spec_ok]
  · simp only [htm0, ↓reduceIte]
    by_cases htm128 : local_tm > 128#u32
    · simp only [htm128, ↓reduceIte, WP.spec_ok]
    · simp only [htm128, ↓reduceIte]
      step as ⟨bm, hbm⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hltm_mod : local_tm.val % 64 = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
        have hltm_v : local_tm.val = 64 ∨ local_tm.val = 128 := by
          have : local_tm.val > 0 := by scalar_tac
          have : local_tm.val ≤ 128 := by scalar_tac
          omega
        have htm_ge32 : tm.val ≥ 32 := by
          rcases hcl with h1 | ⟨_, h256, _, _, _, _⟩
          · rw [h1, Nat.div_one] at hltm; omega
          · omega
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
              have hpp :
                  (if cluster > 1#u32 then ok false else codegen.gemm.plan.hopper_uses_pingpong req facts cwg)
                    ⦃ pp => cluster.val = 2 → pp = false ⦄ := by
                by_cases hgt : cluster > 1#u32
                · simp only [hgt, ↓reduceIte, WP.spec_ok]; intro _; trivial
                · simp only [hgt, ↓reduceIte]
                  apply WP.spec_mono (hopper_uses_pingpong_spec req facts cwg)
                  intro _ _ h2; have : cluster.val ≤ 1 := by scalar_tac
                  omega
              apply WP.spec_bind hpp
              intro pp hpp_cl
              cases pp
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                refine ⟨htm_ge32, htn_ge8, rfl, hcl1, hcl2, hcwg_v, fun _ => rfl, ?_⟩
                intro hcl_eq2
                rcases hcl with h1 | ⟨_, h256, hk, hp, hc, _⟩
                · omega
                · exact ⟨hk, h256, hp, hc⟩
              · simp only [↓reduceIte, WP.spec_ok]
                refine ⟨by decide, htn_ge8, rfl, hcl1, hcl2, hcwg_v, fun _ => rfl, ?_⟩
                intro hcl_eq2
                exact absurd (hpp_cl hcl_eq2) (by decide)

@[step]
private theorem is_dense_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_dense k ⦃ b => b = true ↔ k = .Dense ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_dense; cases k <;> simp

@[step]
private theorem mma_sync_warp_grid_spec (tile_m tile_n warpgroups : Std.U32) :
    codegen.gemm.plan.mma_sync_warp_grid tile_m tile_n warpgroups ⦃ g =>
      2 ≤ g.1.val ∧ 2 ≤ g.2.val ⦄ := by
  unfold codegen.gemm.plan.mma_sync_warp_grid
  by_cases hwg : warpgroups ≥ 2#u32
  · simp only [hwg, ↓reduceIte]
    have h24 :
        (if tile_m ≥ 32#u32 then do
           let b ← core.num.U32.is_multiple_of tile_m 32#u32
           if b = true then if tile_n ≥ 32#u32 then core.num.U32.is_multiple_of tile_n 32#u32 else ok false
           else ok false
         else ok false) ⦃ _ => True ⦄ := by
      by_cases hm : tile_m ≥ 32#u32
      · simp only [hm, ↓reduceIte]; step as ⟨b, _⟩
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases hn : tile_n ≥ 32#u32
          · simp only [hn, ↓reduceIte]; step
          · simp only [hn, ↓reduceIte, WP.spec_ok]
      · simp only [hm, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind h24; intro ok_2x4 _
    have h42 :
        (if tile_m ≥ 64#u32 then do
           let b ← core.num.U32.is_multiple_of tile_m 64#u32
           if b = true then if tile_n ≥ 16#u32 then core.num.U32.is_multiple_of tile_n 16#u32 else ok false
           else ok false
         else ok false) ⦃ _ => True ⦄ := by
      by_cases hm : tile_m ≥ 64#u32
      · simp only [hm, ↓reduceIte]; step as ⟨b, _⟩
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases hn : tile_n ≥ 16#u32
          · simp only [hn, ↓reduceIte]; step
          · simp only [hn, ↓reduceIte, WP.spec_ok]
      · simp only [hm, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind h42; intro ok_4x2 _
    split_ifs <;> simp only [WP.spec_ok] <;> decide
  · simp only [hwg, ↓reduceIte, WP.spec_ok]; decide

@[step]
private theorem mma_sync_warpgroups_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily) (tm tn : Std.U32) :
    codegen.gemm.plan.mma_sync_warpgroups req exec_family tm tn ⦃ wg =>
      wg.val = 1 ∨ wg.val = 2 ⦄ := by
  unfold codegen.gemm.plan.mma_sync_warpgroups
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; left; rfl
  · simp only [↓reduceIte]
    have hb1 :
        (match exec_family with
         | .AmpereAdaMmaSync => ok true | .HopperWgmmaTma => ok false
         | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false) ⦃ _ => True ⦄ := by
      cases exec_family <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb1; intro b1 _
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; left; rfl
    · simp only [↓reduceIte]
      have hb2 :
          (match req.scale_mode with
           | .None => ok false | .StepScales1x128 => ok true
           | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
           | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false) ⦃ _ => True ⦄ := by
        cases req.scale_mode <;> simp only [WP.spec_ok]
      apply WP.spec_bind hb2; intro b2 _
      cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨b3, _⟩
        cases b3
        · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
          step as ⟨i2, _⟩
          step as ⟨i3, _⟩
          by_cases hlt : i2 < i3
          · simp only [hlt, ↓reduceIte, WP.spec_ok]; left; rfl
          · simp only [hlt, ↓reduceIte]
            apply WP.spec_bind (mma_sync_warp_grid_spec tm tn 2#u32)
            rintro ⟨wm, wn⟩ ⟨_, hwn_ge⟩
            dsimp only at hwn_ge
            step as ⟨i4, _⟩
            split_ifs
            · simp only [WP.spec_ok]; left; rfl
            · have hwn_nz : wn.val > 0 := by omega
              step as ⟨warp_n, _⟩
              step as ⟨is_gated, _⟩
              have hna : (if is_gated = true then ok 16#u32 else ok 8#u32) ⦃ na => na.val > 0 ⦄ := by
                cases is_gated <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
              apply WP.spec_bind hna; intro n_align_warp _
              by_cases hw0 : warp_n = 0#u32
              · simp only [hw0, ↓reduceIte, WP.spec_ok]; left; rfl
              · simp only [hw0, ↓reduceIte]
                step as ⟨b4, _⟩
                cases b4
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; left; rfl
                · simp only [↓reduceIte]
                  step as ⟨b5, _⟩
                  cases b5
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; right; rfl
                  · simp only [↓reduceIte]
                    have hb6 :
                        (match req.output_dtype with
                         | .F32 => ok false | .Bf16 => ok false | .F16 => ok false
                         | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok true) ⦃ _ => True ⦄ := by
                      cases req.output_dtype <;> simp only [WP.spec_ok]
                    apply WP.spec_bind hb6; intro b6 _
                    have hblk : (if b6 = true then ok 16#u32 else ok 32#u32) ⦃ blk => blk.val > 0 ⦄ := by
                      cases b6 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
                    apply WP.spec_bind hblk; intro blk _
                    have hseg : (if is_gated = true then warp_n / 2#u32 else ok warp_n) ⦃ _ => True ⦄ := by
                      cases is_gated
                      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      · simp only [↓reduceIte]; step
                    apply WP.spec_bind hseg; intro seg _
                    by_cases hs0 : seg = 0#u32
                    · simp only [hs0, ↓reduceIte, WP.spec_ok]; left; rfl
                    · simp only [hs0, ↓reduceIte]
                      step as ⟨b7, _⟩
                      cases b7 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      · left; rfl
                      · right; rfl
        · simp only [↓reduceIte, WP.spec_ok]; left; rfl
      · simp only [↓reduceIte, WP.spec_ok]; left; rfl

@[step]
private theorem derive_mma_sync_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.derive_mma_sync_tile req exec_family facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        cg.val = 1 ∧
        cl.val = 1 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ⦄ := by
  unfold codegen.gemm.plan.derive_mma_sync_tile
  step as ⟨is_fp4, _⟩
  have hss :
      (match req.scale_mode with
       | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
       | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, true)
       | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
       | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
       | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
       | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ _ => True ⦄ := by
    cases req.scale_mode <;> simp only [WP.spec_ok]
  apply WP.spec_bind hss
  rintro ⟨gsm, has_step_scales⟩ _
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
  step as ⟨b1_dense, _⟩
  have hdwg :
      (if b1_dense = true then do
         let b2 ← match exec_family with
           | .AmpereAdaMmaSync => ok true | .HopperWgmmaTma => ok false
           | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false
         let b3 ← if b2 = true then if has_step_scales = true then ok false else ok (¬ is_fp4) else ok false
         ok (exec_family, b3)
       else ok (exec_family, false)) ⦃ _ => True ⦄ := by
    cases b1_dense
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      cases has_step_scales <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
  apply WP.spec_bind hdwg
  rintro ⟨exec_family1, dense_ampere_wg2⟩ _
  have hma :
      (if has_step_scales = true then do let ma1 ← 64#u64 * 64#u64; ok (exec_family1, ma1)
       else if dense_ampere_wg2 = true then do let ma1 ← 128#u64 * 256#u64; ok (exec_family1, ma1)
       else do
         let b2 ← match exec_family1 with
           | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
           | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok true
         let i ← if b2 = true then 192#u64 * 128#u64 else 128#u64 * 128#u64
         ok (exec_family1, i)) ⦃ _ => True ⦄ := by
    cases has_step_scales
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases dense_ampere_wg2
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases exec_family1 <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte] <;> step
      · simp only [↓reduceIte]; step
    · simp only [↓reduceIte]; step
  apply WP.spec_bind hma
  rintro ⟨exec_family2, max_area⟩ _
  have hcheck_area : ∀ (tm tn : Std.U32),
      tm.val ≥ 32 → tn.val ≥ 8 →
      (do
        let wg ← codegen.gemm.plan.mma_sync_warpgroups { req with scale_mode := gsm } exec_family2 tm tn
        let wg_area ←
          if has_step_scales = true then 64#u64 * 64#u64
          else if wg ≥ 2#u32 then 128#u64 * 256#u64
          else do
            let b4 ← match exec_family2 with
              | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
              | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok true
            if b4 = true then 192#u64 * 128#u64 else 128#u64 * 128#u64
        let i2 ← core.num.U64.saturating_mul (UScalar.cast .U64 tm) (UScalar.cast .U64 tn)
        if i2 > wg_area then ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Ok (tm, tn, 1#u32, 1#u32, wg, false))) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          let (tm', tn', cg, cl, wg, _) := res
          tm'.val ≥ 32 ∧ tn'.val ≥ 8 ∧ cg.val = 1 ∧ cl.val = 1 ∧
          (wg.val = 1 ∨ wg.val = 2) ∧ (¬ KindAllows2Cta req.kind → cg.val = 1) ⦄ := by
    intro tm tn htm_ge htn_ge
    step as ⟨wg, hwg⟩
    have hwga :
        (if has_step_scales = true then 64#u64 * 64#u64
         else if wg ≥ 2#u32 then 128#u64 * 256#u64
         else do
           let b4 ← match exec_family2 with
             | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
             | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok true
           if b4 = true then 192#u64 * 128#u64 else 128#u64 * 128#u64) ⦃ _ => True ⦄ := by
      cases has_step_scales
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hw2 : wg ≥ 2#u32
        · simp only [hw2, ↓reduceIte]; step
        · simp only [hw2, ↓reduceIte]
          cases exec_family2 <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte] <;> step
      · simp only [↓reduceIte]; step
    apply WP.spec_bind hwga; intro wg_area _
    step as ⟨i2, _⟩
    by_cases hgt : i2 > wg_area
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
      exact ⟨htm_ge, htn_ge, rfl, rfl, hwg, fun _ => rfl⟩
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
              exact hcheck_area req.requested_tile_m req.requested_tile_n (by scalar_tac) (by scalar_tac)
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
              exact hcheck_area req.requested_tile_m tn (by scalar_tac) (by scalar_tac)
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
            exact hcheck_area tm tn (by scalar_tac) (by scalar_tac)

@[step]
private theorem derive_gemm_family_tile_cluster_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (requested_cluster : Std.U32) :
    codegen.gemm.plan.derive_gemm_family_tile_cluster req exec_family facts requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (tm, tn, cg, cl, wg, _) := res
        tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
        (exec_family = .BlackwellTcgen05Tmem → tn.val ≤ 512) ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        1 ≤ cl.val ∧ cl.val ≤ 4 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
        (exec_family = .HopperWgmmaTma → cg.val = 1 ∧
          (cl.val = 2 → req.kind = .Dense ∧ tm.val = 256 ∧ req.persistent = true ∧ req.uses_clc = false)) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_family_tile_cluster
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
       | .AmpereAdaMmaSync =>
         if requested_cluster > 1#u32 then
           ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
         else codegen.gemm.plan.derive_mma_sync_tile { req with kind := gkk } .AmpereAdaMmaSync facts
       | .HopperWgmmaTma => do
         let r ← codegen.gemm.plan.derive_hopper_tile { req with kind := gkk } facts
         let cf ← core.result.Result.Insts.CoreOpsTry.branch r
         match cf with
         | core.ops.control_flow.ControlFlow.Continue val =>
           if requested_cluster > 0#u32 then
             let (_, _, _, i, _, _) := val
             if i != requested_cluster then
               ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
             else ok (core.result.Result.Ok val)
           else ok (core.result.Result.Ok val)
         | core.ops.control_flow.ControlFlow.Break residual =>
           core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
             (Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32 × Bool)
             (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
       | .BlackwellTcgen05Tmem => codegen.gemm.plan.derive_blackwell_dc_tile_cluster { req with kind := gkk } facts requested_cluster
       | .BlackwellConsumerMmaTma =>
         if requested_cluster > 1#u32 then
           ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
         else codegen.gemm.plan.derive_mma_sync_tile { req with kind := gkk } .BlackwellConsumerMmaTma facts) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          let (tm, tn, cg, cl, wg, _) := res
          tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
          (exec_family = .BlackwellTcgen05Tmem → tn.val ≤ 512) ∧
          (cg.val = 1 ∨ cg.val = 2) ∧
          1 ≤ cl.val ∧ cl.val ≤ 4 ∧
          (wg.val = 1 ∨ wg.val = 2) ∧
          (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
          (exec_family = .HopperWgmmaTma → cg.val = 1 ∧
            (cl.val = 2 → req.kind = .Dense ∧ tm.val = 256 ∧ req.persistent = true ∧ req.uses_clc = false)) ⦄ := by
    cases exec_family
    · by_cases hrc : requested_cluster > 1#u32
      · simp only [hrc, ↓reduceIte, WP.spec_ok]
      · simp only [hrc, ↓reduceIte]
        refine WP.spec_mono (derive_mma_sync_tile_spec { req with kind := gkk } .AmpereAdaMmaSync facts) ?_
        intro r hr; cases r with | Err _ => trivial | Ok res =>
          rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
          dsimp at hr ⊢
          exact ⟨hr.1, hr.2.1, (fun h => by cases h), Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
            fun h => hr.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩
    · apply WP.spec_bind (derive_hopper_tile_spec { req with kind := gkk } facts)
      intro r hr
      cases r with
      | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok res =>
        simp only [try_branch_ok, bind_ok]
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp only at hr
        change (if requested_cluster > 0#u32 then
          if cl != requested_cluster then
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Ok (tm, tn, cg, cl, wg, pp))
        else ok (core.result.Result.Ok (tm, tn, cg, cl, wg, pp))) ⦃ _ ⦄
        have hok :
            tm.val ≥ 32 ∧ tn.val ≥ 8 ∧
            (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma = .BlackwellTcgen05Tmem → tn.val ≤ 512) ∧
            (cg.val = 1 ∨ cg.val = 2) ∧
            1 ≤ cl.val ∧ cl.val ≤ 4 ∧
            (wg.val = 1 ∨ wg.val = 2) ∧
            (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
            (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma = .HopperWgmmaTma → cg.val = 1 ∧
              (cl.val = 2 → req.kind = .Dense ∧ tm.val = 256 ∧ req.persistent = true ∧ req.uses_clc = false)) :=
          ⟨hr.1, hr.2.1, (fun h => by cases h), Or.inl hr.2.2.1, hr.2.2.2.1, by omega, hr.2.2.2.2.2.1,
            fun h => hr.2.2.2.2.2.2.1 (by rw [hgkk]; exact h),
            fun _ => ⟨hr.2.2.1, fun h2 => by
              have := hr.2.2.2.2.2.2.2 h2
              exact ⟨by rw [← hgkk]; exact this.1, this.2.1, this.2.2.1, this.2.2.2⟩⟩⟩
        by_cases hrc : requested_cluster > 0#u32
        · simp only [hrc, ↓reduceIte]
          cases (cl != requested_cluster)
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; simpa using hok
          · simp only [↓reduceIte, WP.spec_ok]
        · simp only [hrc, ↓reduceIte, WP.spec_ok]; simpa using hok
    · apply WP.spec_mono (derive_blackwell_dc_tile_cluster_spec { req with kind := gkk } facts requested_cluster)
      intro r hr; cases r with | Err _ => trivial | Ok res =>
        rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
        dsimp at hr ⊢
        exact ⟨hr.1, hr.2.1, fun _ => hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1,
          fun h => hr.2.2.2.2.2.2.2.1 (by rw [hgkk]; exact h), by simp⟩
    · by_cases hrc : requested_cluster > 1#u32
      · simp only [hrc, ↓reduceIte, WP.spec_ok]
      · simp only [hrc, ↓reduceIte]
        refine WP.spec_mono (derive_mma_sync_tile_spec { req with kind := gkk } .BlackwellConsumerMmaTma facts) ?_
        intro r hr; cases r with | Err _ => trivial | Ok res =>
          rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
          dsimp at hr ⊢
          exact ⟨hr.1, hr.2.1, (fun h => by cases h), Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
            fun h => hr.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩
  show (if b = true then _ else _) ⦃ _ ⦄
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]; exact hdispatch
  · simp only [↓reduceIte]
    cases exec_family
    · simp only [bind_ok, ↓reduceIte]
      by_cases hrc : requested_cluster > 1#u32
      · simp only [hrc, ↓reduceIte, WP.spec_ok]
      · simp only [hrc, ↓reduceIte]
        refine WP.spec_mono (derive_mma_sync_tile_spec { req with kind := gkk } .AmpereAdaMmaSync facts) ?_
        intro r hr; cases r with | Err _ => trivial | Ok res =>
          rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
          dsimp at hr ⊢
          exact ⟨hr.1, hr.2.1, (fun h => by cases h), Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
            fun h => hr.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩
    · rw [bind_ok, ite_eq_right Bool.false_ne_true]; exact hdispatch
    · rw [bind_ok, ite_eq_right Bool.false_ne_true]; exact hdispatch
    · simp only [bind_ok, ↓reduceIte]
      by_cases hrc : requested_cluster > 1#u32
      · simp only [hrc, ↓reduceIte, WP.spec_ok]
      · simp only [hrc, ↓reduceIte]
        refine WP.spec_mono (derive_mma_sync_tile_spec { req with kind := gkk } .BlackwellConsumerMmaTma facts) ?_
        intro r hr; cases r with | Err _ => trivial | Ok res =>
          rcases res with ⟨tm, tn, cg, cl, wg, pp⟩
          dsimp at hr ⊢
          exact ⟨hr.1, hr.2.1, (fun h => by cases h), Or.inl hr.2.2.1, by omega, by omega, hr.2.2.2.2.1,
            fun h => hr.2.2.2.2.2 (by rw [hgkk]; exact h), by simp⟩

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
        (exec_family = .BlackwellTcgen05Tmem → tn.val ≤ 512) ∧
        (cg.val = 1 ∨ cg.val = 2) ∧
        1 ≤ cl.val ∧ cl.val ≤ 4 ∧
        (wg.val = 1 ∨ wg.val = 2) ∧
        (¬ KindAllows2Cta req.kind → cg.val = 1) ∧
        (exec_family = .HopperWgmmaTma → cg.val = 1 ∧
          (cl.val = 2 → req.kind = .Dense ∧ tm.val = 256 ∧ req.persistent = true ∧ req.uses_clc = false)) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_family_tile
  exact derive_gemm_family_tile_cluster_spec req exec_family facts 0#u32

/-! What the planner asks of a request. -/

@[step]
private theorem is_gemv_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_gemv k ⦃ b => b = true ↔ (k = .SplitKGemv ∨ k = .SplitKGemvMerge) ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_gemv; cases k <;> simp

@[step]
private theorem is_gemv_merge_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_gemv_merge k ⦃ b => b = true ↔ k = .SplitKGemvMerge ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_gemv_merge; cases k <;> simp

@[step]
private theorem is_tgmm_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_tgmm k ⦃ b => b = true ↔ k = .GroupedTgmm ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_tgmm; cases k <;> simp

@[step]
private theorem is_grouped_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_grouped k ⦃ b => b = true ↔ (k = .GroupedGmm ∨ k = .GroupedTgmm) ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_grouped; cases k <;> simp

@[step]
private theorem is_linear_ce_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_linear_ce k ⦃ b => b = true ↔ k = .LinearCe ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_linear_ce; cases k <;> simp

@[step]
private theorem is_linear_ce_merge_spec (k : codegen.gemm.plan.GemmKernelKind) :
    codegen.gemm.plan.GemmKernelKind.is_linear_ce_merge k ⦃ b => b = true ↔ k = .LinearCeMerge ⦄ := by
  unfold codegen.gemm.plan.GemmKernelKind.is_linear_ce_merge; cases k <;> simp

@[step]
private theorem is_per_step_spec (s : codegen.gemm.plan.GemmScaleMode) :
    codegen.gemm.plan.GemmScaleMode.is_per_step s ⦃ b => b = true ↔ s = .StepScales1x128 ⦄ := by
  unfold codegen.gemm.plan.GemmScaleMode.is_per_step; cases s <;> simp

@[step]
private theorem is_block_scaled_spec (s : codegen.gemm.plan.GemmScaleMode) :
    codegen.gemm.plan.GemmScaleMode.is_block_scaled s ⦃ b => b = true ↔ (s = .BlockScaledMxFp8 ∨ s = .BlockScaledNvFp4) ⦄ := by
  unfold codegen.gemm.plan.GemmScaleMode.is_block_scaled; cases s <;> simp

@[step]
private theorem is_weight_only_spec (s : codegen.gemm.plan.GemmScaleMode) :
    codegen.gemm.plan.GemmScaleMode.is_weight_only s ⦃ b => b = true ↔ WeightOnly s ⦄ := by
  unfold codegen.gemm.plan.GemmScaleMode.is_weight_only WeightOnly; cases s <;> simp

@[step]
private theorem check_gemm_block_quant_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (family : codegen.legalize.NvidiaIsaFamily)
    (tile_m tile_n cta_group warpgroups : Std.U32) (hcg : cta_group.val > 0) :
    codegen.gemm.plan.check_gemm_block_quant_tile req family tile_m tile_n cta_group warpgroups ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.check_gemm_block_quant_tile
  step as ⟨dense, _⟩
  cases dense
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨is_swiglu, _⟩
    have hb1 :
        (match req.output_dtype with
         | .F32 => ok false | .Bf16 => ok false | .F16 => ok false
         | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok true) ⦃ _ => True ⦄ := by
      cases req.output_dtype <;> simp only [WP.spec_ok]
    apply WP.spec_bind hb1
    intro b1 _
    have hblk : (if b1 = true then ok 16#u32 else ok 32#u32) ⦃ blk => blk.val ≥ 16 ⦄ := by
      cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
    apply WP.spec_bind hblk
    intro blk _
    have hseg :
        (match family with
         | .AmpereAdaMmaSync => do
             let (_, wn) ← codegen.gemm.plan.mma_sync_warp_grid tile_m tile_n warpgroups
             let warp_n ← tile_n / wn
             if is_swiglu = true then warp_n / 2#u32 else ok warp_n
         | .HopperWgmmaTma => if is_swiglu = true then tile_n / 2#u32 else ok tile_n
         | .BlackwellTcgen05Tmem =>
           if is_swiglu = true then do let i ← tile_n / cta_group; i / 2#u32
           else do
             let b3 ← codegen.gemm.plan.blackwell_is_layout_b .BlackwellTcgen05Tmem tile_m cta_group
             if b3 = true then tile_n / 2#u32 else ok tile_n
         | .BlackwellConsumerMmaTma => do
             let (_, wn) ← codegen.gemm.plan.mma_sync_warp_grid tile_m tile_n warpgroups
             let warp_n ← tile_n / wn
             if is_swiglu = true then warp_n / 2#u32 else ok warp_n) ⦃ _ => True ⦄ := by
      cases family
      · apply WP.spec_bind (mma_sync_warp_grid_spec tile_m tile_n warpgroups)
        rintro ⟨_, wn⟩ ⟨_, hwn_ge⟩
        dsimp only at hwn_ge
        have hwn : wn.val > 0 := by omega
        step as ⟨warp_n, _⟩
        cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step
      · cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step
      · cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨b3, _⟩
          cases b3
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]; step
        · simp only [↓reduceIte]; step; step
      · apply WP.spec_bind (mma_sync_warp_grid_spec tile_m tile_n warpgroups)
        rintro ⟨_, wn⟩ ⟨_, hwn_ge⟩
        dsimp only at hwn_ge
        have hwn : wn.val > 0 := by omega
        step as ⟨warp_n, _⟩
        cases is_swiglu
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step
    apply WP.spec_bind hseg
    intro seg_out_n _
    by_cases h0 : seg_out_n = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]
    · simp only [h0, ↓reduceIte]
      step as ⟨b2, _⟩
      cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem gemm_local_m_spec
    (f : codegen.legalize.NvidiaIsaFamily) (tile_m cta_group cluster_ctas : Std.U32) :
    codegen.gemm.plan.gemm_local_m f tile_m cta_group cluster_ctas ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemm_local_m
  have hdiv : ∀ (div : Std.U32), (if div = 0#u32 then ok tile_m else tile_m / div) ⦃ _ => True ⦄ := by
    intro div
    by_cases h0 : div = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]
    · simp only [h0, ↓reduceIte]
      have hnz : div.val ≠ 0 := by scalar_tac
      step as ⟨_, _⟩
  cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
  · exact hdiv cta_group
  · by_cases hge : cluster_ctas ≥ 2#u32
    · simp only [hge, ↓reduceIte, bind_ok]; exact hdiv cluster_ctas
    · simp only [hge, ↓reduceIte, bind_ok]; exact hdiv cta_group
  · exact hdiv cta_group
  · exact hdiv cta_group

@[step]
private theorem derive_gemm_active_ctas_spec
    (effective_persistent : Bool) (multiprocessors cluster_ctas tiles_m tiles_n : Std.U32)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 8)
    (htm1 : 1 ≤ tiles_m.val)
    (htn1 : 1 ≤ tiles_n.val) (htn_hi : tiles_n.val ≤ 2 ^ 29) :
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
    have htm_hi : tiles_m.val ≤ 2 ^ 32 - 1 := by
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
      have h12 : tiles_m.val * tiles_n.val ≤ (2 ^ 32 - 1) * 2 ^ 29 := Nat.mul_le_mul htm_hi htn_hi
      have h123 : (tiles_m.val * tiles_n.val) * cluster_ctas.val ≤ ((2 ^ 32 - 1) * 2 ^ 29) * 8 :=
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
    apply WP.spec_bind (blackwell_max_active_clusters_spec base_sms cluster_ctas hcl2)
    intro i hi
    have hal_fit : i.val * cluster_ctas.val ≤ U32.max := by
      have h1 : (base_sms.val / cluster_ctas.val) * cluster_ctas.val ≤ base_sms.val :=
        Nat.div_mul_le_self base_sms.val cluster_ctas.val
      have h1' : i.val * cluster_ctas.val ≤ (base_sms.val / cluster_ctas.val) * cluster_ctas.val :=
        Nat.mul_le_mul_right cluster_ctas.val hi
      have h2 : base_sms.val ≤ U32.max := by scalar_tac
      omega
    step as ⟨aligned, _⟩
    by_cases h0 : aligned = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]; exact hcl1
    · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac

/-- A family whose tensor cores multiply what lies in shared memory. -/
def TensorCores (f : codegen.legalize.NvidiaIsaFamily) : Prop :=
  f = .HopperWgmmaTma ∨ f = .BlackwellTcgen05Tmem

/-- A kernel that multiplies tiles, and does not stream rows (GEMV, weights in 8 bits) or merge results. -/
def MultipliesTiles (req : codegen.gemm.plan.GemmPlanRequest) : Prop :=
  req.kind = .Dense ∨ req.kind = .GroupedTgmm ∨ req.kind = .LinearCe ∨
    (req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)

/-- A kernel gradient whose operands lie MN-major in its stages (`tgmm_mn_rows`): any but block-scaled codes, which lie
transposed. -/
def MnTgmm (req : codegen.gemm.plan.GemmPlanRequest) : Prop :=
  req.kind = .GroupedTgmm ∧ req.scale_mode ≠ .BlockScaledMxFp8 ∧ req.scale_mode ≠ .BlockScaledNvFp4

/-- Exact condition under which a Blackwell CTA can execute more than one TMEM turn. -/
def GemmTmemTakesTurns (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (cta_group_2 : Bool)
    (tile_m tile_n cluster_ctas splits active_ctas : ℕ) (persistent : Bool) : Prop :=
  req.scale_mode = .StepScales1x128 ∨
  (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) ∨
  req.uses_clc = true ∨
  (persistent = true ∧
    min U64.max (min U64.max (((req.m.val - 1) / tile_m + 1) *
      (((req.n.val - 1) / tile_n + 1) ⌈/⌉ blackwellAMcastPeersNat f cta_group_2 cluster_ctas)) * splits) >
      active_ctas / cluster_ctas)

/-- Blackwell transposed `W`-as-`A` native block-scaled grouped GEMM (`plan::is_block_scaled_tcgen05_was_a`). -/
def BlockScaledWasA (req : codegen.gemm.plan.GemmPlanRequest)
    (p : codegen.gemm.plan.GemmLaunchPlan) : Prop :=
  req.kind = .GroupedGmm ∧
  (req.scale_mode = .BlockScaledMxFp8 ∨ req.scale_mode = .BlockScaledNvFp4) ∧
  p.family = .BlackwellTcgen05Tmem ∧
  ((p.cluster_ctas.val = 1 ∧ p.uses_cta_group_2 = false ∧ p.tile_n.val = 128) ∨
   (p.cluster_ctas.val = 2 ∧ p.uses_cta_group_2 = true ∧ p.tile_n.val = 256)) ∧
  (p.tile_m.val = 8 ∨ p.tile_m.val = 16 ∨ p.tile_m.val = 32 ∨ p.tile_m.val = 64)

/-- Blackwell transposed swapped-A/B dense GEMM (`plan::is_blackwell_dense_swapped_ab`). -/
def BlackwellDenseSwappedAb (req : codegen.gemm.plan.GemmPlanRequest)
    (p : codegen.gemm.plan.GemmLaunchPlan) : Prop :=
  req.kind = .Dense ∧
  p.family = .BlackwellTcgen05Tmem ∧
  ((p.cluster_ctas.val = 1 ∧ p.uses_cta_group_2 = false ∧ p.tile_n.val = 128 ∧
    (p.tile_m.val = 8 ∨ p.tile_m.val = 16 ∨ p.tile_m.val = 32)) ∨
   ((p.cluster_ctas.val = 2 ∨ p.cluster_ctas.val = 4) ∧ p.uses_cta_group_2 = true ∧ p.tile_n.val = 256 ∧
    (p.tile_m.val = 16 ∨ p.tile_m.val = 32 ∨ p.tile_m.val = 64)))

/-- Certified hardware-legality invariant satisfied by every accepted `GemmLaunchPlan` across all
seven kernel kinds (`Dense`, native Blackwell/Hopper `GroupedGmm`/`GroupedTgmm`, `SplitKGemv`/
`SplitKGemvMerge`, and `LinearCe`/`LinearCeMerge`). -/
def GemmPlanOk (p : codegen.gemm.plan.GemmLaunchPlan)
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  p.family = facts.family ∧
  p.tile_m.val ≥ 1 ∧
  ((req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge ∧ ¬ WeightOnly req.scale_mode ∧
    ¬ BlockScaledWasA req p ∧ ¬ BlackwellDenseSwappedAb req p) →
    p.tile_m.val ≥ 32) ∧
  ((req.kind = .GroupedGmm ∧ WeightOnly req.scale_mode) →
    (p.tile_m.val = 16 ∨ p.tile_m.val = 32 ∨ p.tile_m.val = 64 ∨ p.tile_m.val = 128) ∧
    (p.tile_n.val = 32 ∨ p.tile_n.val = 64 ∨ p.tile_n.val = 128) ∧
    (p.tile_k.val = 32 ∨ p.tile_k.val = 64 ∨ p.tile_k.val = 128)) ∧
  p.tile_n.val ≥ 8 ∧
  p.tile_k.val ≥ 1 ∧
  1 ≤ p.stages.val ∧
  (¬(WeightOnly req.scale_mode ∧ p.family = .BlackwellTcgen05Tmem ∧ 64 ≤ p.tile_n.val) → p.stages.val ≤ 32) ∧
  ((p.family = .AmpereAdaMmaSync ∨
    (p.family = .BlackwellConsumerMmaTma ∧ ¬(p.uses_tma = true ∧ p.b_uses_tma = true)) ∨
    (WeightOnly req.scale_mode ∧ ¬(p.family = .BlackwellTcgen05Tmem ∧ 64 ≤ p.tile_n.val))) → p.stages.val ≤ 8) ∧
  ((req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge ∧ req.kind ≠ .LinearCeMerge) →
    p.stage_stride_bytes.val > 0 ∧ p.stage_stride_bytes.val % 1024 = 0 ∧
    p.smem_bytes.val ≥ p.stage_stride_bytes.val * p.stages.val + gemmStageTrailerNat p.stages.val ∧
    (req.kind ≠ .LinearCe →
      ((facts.family ≠ .HopperWgmmaTma ∧ facts.family ≠ .BlackwellTcgen05Tmem) ∨
        (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm)) →
      p.smem_bytes.val = p.stage_stride_bytes.val * p.stages.val + gemmStageTrailerNat p.stages.val) ∧
    (req.kind = .LinearCe → ¬ TensorCores facts.family → p.tile_m.val * 40 ≤ p.smem_bytes.val) ∧
    p.smem_bytes.val ≤ facts.max_smem_bytes.val) ∧
  ((req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge ∨ req.kind = .LinearCeMerge) →
    p.stage_stride_bytes.val = 0 ∧ p.smem_bytes.val = 0 ∧ p.uses_tma = false ∧
    p.swizzle = .None ∧ p.uses_clc = false) ∧
  1 ≤ p.cluster_ctas.val ∧ p.cluster_ctas.val ≤ 4 ∧
  (¬ KindAllows2Cta req.kind → p.uses_cta_group_2 = false) ∧
  (req.gather_mode = .GatheredSteps → p.grid_block_n.val = 1) ∧
  ((req.kind = .GroupedTgmm ∨ req.kind = .LinearCe ∨ req.kind = .LinearCeMerge) →
    p.grid_block_n.val = 1) ∧
  64 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 1024 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  (p.threads_per_block.val % 64 = 0 ∨ (BlockScaledWasA req p ∧ p.threads_per_block.val = 224)) ∧
  (req.kind = .SplitKGemv →
    ((p.tile_m.val = 1 ∧ p.tile_n.val = 16) ∨
      ((p.tile_m.val = 16 ∨ p.tile_m.val = 32) ∧ (p.tile_n.val = 32 ∨ p.tile_n.val = 64))) ∧
    16 ≤ p.tile_k.val ∧ p.tile_k.val ≤ 256 ∧ p.tile_k.val % 16 = 0 ∧ p.threads_per_block.val = 64) ∧
  (req.kind ≠ .SplitKGemv →
    128 ≤ p.threads_per_block.val ∧
    (p.threads_per_block.val % 128 = 0 ∨
      ((WeightOnly req.scale_mode ∧ p.family = .BlackwellTcgen05Tmem ∧ 64 ≤ p.tile_n.val ∧
        (p.threads_per_block.val = 320 ∨ p.threads_per_block.val = 448)) ∨
       (BlockScaledWasA req p ∧ p.threads_per_block.val = 224)))) ∧
  p.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ p.tmem_columns.val ≤ 512 ∧
  (p.tmem_turns.val = 1 ∨ p.tmem_turns.val = 2) ∧
  1 ≤ p.grid_block_n.val ∧
  1 ≤ p.splits.val ∧
  1 ≤ p.active_ctas.val ∧
  (req.uses_pdl = true → facts.supports_pdl = true) ∧
  (req.uses_clc = true → facts.supports_clc = true) ∧
  ((req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) →
    p.uses_clc = false ∧ p.persistent = true) ∧
  (MnTgmm req → p.swizzle = .None) ∧
  (¬ TensorCores facts.family → p.uses_tma = false → p.swizzle = .None) ∧
  (MultipliesTiles req → facts.family = .BlackwellTcgen05Tmem → 32 ≤ p.tmem_columns.val) ∧
  (MultipliesTiles req → req.kind ≠ .GroupedTgmm → facts.family = .HopperWgmmaTma →
    p.threads_per_block.val = (1 + p.warpgroups.val) * 128) ∧
  (facts.family = .HopperWgmmaTma → p.uses_cta_group_2 = false ∧
    (p.cluster_ctas.val = 2 → req.kind = .Dense ∧ p.tile_m.val = 256 ∧ p.persistent = true ∧
      req.uses_clc = false ∧ p.b_uses_tma = true)) ∧
  (p.uses_tma = true → TensorCores facts.family → ¬ MnTgmm req →
    p.swizzle ≠ .None ∨ gemmTileBytesNat req.dtype p.tile_k.val ≤ 16) ∧
  (req.requested_splits.val > 0 → p.splits = req.requested_splits) ∧
  ((req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge) → req.m.val ≤ 65535) ∧
  p.splits.val ≤ 65535 ∧
  (¬ GemmTmemTakesTurns req p.family p.uses_cta_group_2 p.tile_m.val p.tile_n.val p.cluster_ctas.val p.splits.val p.active_ctas.val p.persistent →
    p.tmem_turns.val = 1)

/-- One split is what was asked for, where any was and no more than one. -/
private theorem whole_as_asked {asked : Std.U32} (h : asked.val > 0) (hle : asked.val ≤ 1) : 1#u32 = asked :=
  UScalar.eq_of_val_eq (by have : (1#u32 : Std.U32).val = 1 := rfl; omega)

/-- A split vector product's block takes whole runs of 16 steps, at most 256. -/
@[step]
private theorem gemv_takes_tile_spec (req : codegen.gemm.plan.GemmPlanRequest) (block_k : Std.U32) :
    codegen.gemm.plan.gemv_takes_tile req block_k ⦃ b =>
      b = true → 16 ≤ block_k.val ∧ block_k.val ≤ 256 ∧ block_k.val % 16 = 0 ⦄ := by
  unfold codegen.gemm.plan.gemv_takes_tile
  have hno : (ok false : Result Bool) ⦃ b =>
      b = true → 16 ≤ block_k.val ∧ block_k.val ≤ 256 ∧ block_k.val % 16 = 0 ⦄ :=
    (WP.spec_ok _).mpr (fun h => absurd h Bool.false_ne_true)
  by_cases h256 : block_k > 256#u32
  · rw [ite_eq_left h256]
    exact hno
  rw [ite_eq_right h256]
  have hle : block_k.val ≤ 256 := by scalar_tac
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.scale_mode <;> simp only [WP.spec_ok]
  intro mx _
  apply WP.spec_bind (Pₘ := fun (run : Std.U32) => run.val = 16 ∨ run.val = 32)
  · cases mx
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact Or.inl rfl
    · simp only [↓reduceIte, WP.spec_ok]
      exact Or.inr rfl
  intro run hrun
  have hwhole : (if block_k ≥ 16#u32 then core.num.U32.is_multiple_of block_k run else ok false) ⦃ b =>
      b = true → 16 ≤ block_k.val ∧ block_k.val ≤ 256 ∧ block_k.val % 16 = 0 ⦄ := by
    by_cases h16 : block_k ≥ 16#u32
    · rw [ite_eq_left h16]
      have hge : 16 ≤ block_k.val := by scalar_tac
      apply WP.spec_mono (core.num.U32.is_multiple_of.spec block_k run)
      intro b hb h
      have hmod : block_k.val % run.val = 0 := Eq.mp hb h
      refine ⟨hge, hle, ?_⟩
      rcases hrun with h1 | h1 <;> rw [h1] at hmod <;> omega
    · rw [ite_eq_right h16]
      exact hno
  by_cases h0 : req.requested_tile_n = 0#u32
  · rw [ite_eq_left h0]
    exact hwhole
  rw [ite_eq_right h0]
  by_cases h1 : req.requested_tile_n = 16#u32
  · rw [ite_eq_left h1]
    exact hwhole
  · rw [ite_eq_right h1]
    exact hno

/-- What CUDA launches has at most 65535 blocks along its second axis, and along its third. -/
@[step]
private theorem can_launch_spec (x : Std.U64) (y z : Std.U32) :
    codegen.gemm.plan.can_launch x y z ⦃ b => b = true → y.val ≤ 65535 ∧ z.val ≤ 65535 ⦄ := by
  have hy : codegen.abi.CUDA_MAX_GRID_Y.val = 65535 := by simp [codegen.abi.CUDA_MAX_GRID_Y]
  have hz : codegen.abi.CUDA_MAX_GRID_Z.val = 65535 := by simp [codegen.abi.CUDA_MAX_GRID_Z]
  unfold codegen.gemm.plan.can_launch codegen.abi.CUDA_MAX_GRID_X
  simp only [lift, bind_ok]
  split_ifs with _ h2
  · refine (WP.spec_ok _).mpr fun h3 => ?_
    have h4 := of_decide_eq_true h3
    have : y.val ≤ codegen.abi.CUDA_MAX_GRID_Y.val := by scalar_tac
    have : z.val ≤ codegen.abi.CUDA_MAX_GRID_Z.val := by scalar_tac
    exact ⟨by omega, by omega⟩
  · exact (WP.spec_ok _).mpr fun h => absurd h Bool.false_ne_true
  · exact (WP.spec_ok _).mpr fun h => absurd h Bool.false_ne_true

/-- A GEMV that CUDA launches has at most 65535 rows, and as many splits. -/
@[step]
private theorem launches_gemv_spec (req : codegen.gemm.plan.GemmPlanRequest) (n_tiles splits : Std.U32) :
    codegen.gemm.plan.launches_gemv req n_tiles splits ⦃ b =>
      b = true → req.m.val ≤ 65535 ∧ splits.val ≤ 65535 ⦄ := by
  unfold codegen.gemm.plan.launches_gemv
  simp only [lift, bind_ok]
  have h := can_launch_spec (UScalar.cast .U64 n_tiles) req.m splits
  by_cases hs : splits = 1#u32
  · rw [ite_eq_left hs]
    step as ⟨merge, _⟩
    cases merge
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact h
    · simp only [↓reduceIte]
      exact (WP.spec_ok _).mpr fun h1 => absurd h1 Bool.false_ne_true
  · rw [ite_eq_right hs]
    exact h

/-- Splits that a launch can number are at most 65535. -/
@[step]
private theorem numbers_splits_spec (tiles : Std.U64) (splits : Std.U32) :
    codegen.gemm.plan.numbers_splits tiles splits ⦃ b => b = true → splits.val ≤ 65535 ⦄ := by
  unfold codegen.gemm.plan.numbers_splits
  by_cases h : splits ≤ codegen.abi.CUDA_MAX_GRID_Z
  · rw [ite_eq_left h]
    have hmax : codegen.abi.CUDA_MAX_GRID_Z.val = 65535 := by simp [codegen.abi.CUDA_MAX_GRID_Z]
    have hle : splits.val ≤ codegen.abi.CUDA_MAX_GRID_Z.val := by scalar_tac
    simp only [lift, bind_ok]
    apply WP.spec_bind (u64_saturating_mul_spec tiles _)
    intro _ _
    exact (WP.spec_ok _).mpr (fun _ => by omega)
  · rw [ite_eq_right h]
    exact (WP.spec_ok _).mpr (fun hf => absurd hf Bool.false_ne_true)

/-- A split vector product, and its merge, start at least one block. -/
@[step]
private theorem gemv_active_ctas_spec (req : codegen.gemm.plan.GemmPlanRequest) (out_n : Std.U32) (tiles : Std.U64)
    (splits : Std.U32) (hm : 1 ≤ req.m.val) (hn : 1 ≤ out_n.val) (ht : 1 ≤ tiles.val) (hs : 1 ≤ splits.val) :
    codegen.gemm.plan.gemv_active_ctas req out_n tiles splits ⦃ a => 1 ≤ a.val ⦄ := by
  unfold codegen.gemm.plan.gemv_active_ctas
  step as ⟨merge⟩
  apply WP.spec_bind (Pₘ := fun (b : Std.U64) => 1 ≤ b.val)
  · by_cases h : merge = true
    · rw [ite_eq_left h]
      simp only [lift, bind_ok]
      step as ⟨i1, hi1⟩
      step as ⟨i2, hi2⟩
      have hi2_hi : i2.val < 2 ^ 25 := by
        have : i1.val < 2 ^ 32 := by scalar_tac
        rw [hi2]; omega
      have hfit : i2.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨i3, hi3⟩
      have hmul : (UScalar.cast .U64 req.m).val * (UScalar.cast .U64 i3).val ≤ U64.max := by
        have h1 : (UScalar.cast .U64 req.m).val ≤ U32.max := by scalar_tac
        have h2 : (UScalar.cast .U64 i3).val ≤ U32.max := by scalar_tac
        rw [U32.max_eq, U64.max_eq] at *
        have := Nat.mul_le_mul h1 h2; omega
      step as ⟨b, hb⟩
      rw [hb, U32.cast_U64_val_eq, U32.cast_U64_val_eq]
      exact Nat.mul_pos hm (by omega)
    · rw [ite_eq_right h]
      simp only [lift, bind_ok]
      apply WP.spec_mono (u64_saturating_mul_spec tiles _)
      intro b hb
      have hprod : 1 ≤ tiles.val * (UScalar.cast .U64 splits).val := by
        rw [U32.cast_U64_val_eq]; exact Nat.mul_pos ht hs
      rw [hb, U64.max_eq]; omega
  intro blocks hblocks
  simp only [lift, bind_ok]
  have hmax : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
    have : (core.num.U32.MAX).val = U32.max := by rw [U32.max_eq]; decide
    scalar_tac
  by_cases hbig : blocks > UScalar.cast .U64 core.num.U32.MAX
  · rw [ite_eq_left hbig]
    exact (WP.spec_ok _).mpr (by simp [core.num.U32.MAX, U32.rMax])
  · rw [ite_eq_right hbig]
    have hle : blocks.val ≤ U32.max := by
      have : blocks.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
      omega
    have hcast : (UScalar.cast .U32 blocks).val = blocks.val := by scalar_tac
    exact (WP.spec_ok _).mpr (by omega)

/-- A vector product's rows are always chosen. -/
@[step]
private theorem gemv_rows_spec (req : codegen.gemm.plan.GemmPlanRequest) (block_k : Std.U32) :
    codegen.gemm.plan.gemv_rows req block_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemv_rows
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.gather_mode <;> simp only [WP.spec_ok]
  intro b _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.dtype <;> simp only [WP.spec_ok]
  intro own_type _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.scale_mode <;> simp only [WP.spec_ok]
  intro unscaled _
  apply WP.spec_bind (core.num.U32.is_multiple_of.spec req.k 8#u32)
  intro b1 _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      exact WP.spec_mono (core.num.U32.is_multiple_of.spec block_k 64#u32) (fun _ _ => trivial)
  intro whole_words _
  split_ifs <;> simp only [WP.spec_ok]

/-- A vector product's rows hold only at 1, 16 or 32. -/
@[step]
private theorem gemv_rows_hold_spec (req : codegen.gemm.plan.GemmPlanRequest) (rows : Std.U32) :
    codegen.gemm.plan.gemv_rows_hold req rows ⦃ b =>
      b = true → rows.val = 1 ∨ rows.val = 16 ∨ rows.val = 32 ⦄ := by
  unfold codegen.gemm.plan.gemv_rows_hold
  cases h1 : (rows != 1#u32)
  · have hv : rows.val = 1 := by
      have : rows = 1#u32 := by simpa using h1
      rw [this]; rfl
    simp only [Bool.false_eq_true, ↓reduceIte]
    split_ifs <;> simp only [WP.spec_ok] <;> intro _ <;> omega
  · simp only [↓reduceIte]
    cases h16 : (rows != 16#u32)
    · have hv : rows.val = 16 := by
        have : rows = 16#u32 := by simpa using h16
        rw [this]; rfl
      simp only [Bool.false_eq_true, ↓reduceIte]
      split_ifs <;> simp only [WP.spec_ok] <;> intro _ <;> omega
    · simp only [↓reduceIte]
      cases h32 : (rows != 32#u32)
      · have hv : rows.val = 32 := by
          have : rows = 32#u32 := by simpa using h32
          rw [this]; rfl
        simp only [Bool.false_eq_true, ↓reduceIte]
        split_ifs <;> simp only [WP.spec_ok] <;> intro _ <;> omega
      · simp only [↓reduceIte, WP.spec_ok]
        intro h; cases h

/-- A vector product's block is 16 columns on the FMA lanes, 32 or 64 on the tensor cores. -/
@[step]
private theorem gemv_tile_n_spec (rows : Std.U32) (paired : Bool) :
    codegen.gemm.plan.gemv_tile_n rows paired ⦃ t =>
      (rows.val = 1 → t.val = 16) ∧ (rows.val ≠ 1 → t.val = 32 ∨ t.val = 64) ⦄ := by
  unfold codegen.gemm.plan.gemv_tile_n
  by_cases h1 : rows = 1#u32
  · subst h1
    simp only [↓reduceIte, WP.spec_ok]
    exact ⟨fun _ => by decide, fun h => absurd (by decide) h⟩
  · have hne : rows.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq (by simpa using h))
    rw [ite_eq_right h1]
    cases paired
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨fun h => absurd h hne, fun _ => Or.inr (by decide)⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨fun h => absurd h hne, fun _ => Or.inl (by decide)⟩

/-- A vector product's registers a thread, at least one, never overflowing for its rows and depth. -/
@[step]
private theorem gemv_registers_spec (rows block_k : Std.U32) (scale : codegen.gemm.plan.GemmScaleMode)
    (hrows : rows.val ≤ 32) (hbk : block_k.val ≤ 256) :
    codegen.gemm.plan.gemv_registers rows block_k scale ⦃ r => 1 ≤ r.val ⦄ := by
  unfold codegen.gemm.plan.gemv_registers
  by_cases h1 : rows = 1#u32
  · rw [ite_eq_left h1]
    cases scale <;> step*
  · rw [ite_eq_right h1]
    step as ⟨runs, hruns⟩
    step as ⟨fragments, hfr⟩
    have hruns4 : runs.val ≤ 4 := by omega
    have hfr2 : fragments.val ≤ 2 := by omega
    step with U32.mul_spec as ⟨i, hi⟩
    step with U32.add_spec as ⟨i1, hi1⟩
    step with U32.mul_spec as ⟨i2, hi2⟩
    have hi2_le : i2.val ≤ 32 := by omega
    step with U32.mul_spec as ⟨i3, hi3⟩
    have hi3_le : i3.val ≤ 128 := by rw [hi3]; exact Nat.mul_le_mul hi2_le hruns4
    step with U32.add_spec as ⟨i4, hi4⟩
    step with U32.mul_spec as ⟨i5, hi5⟩
    step with U32.add_spec as ⟨i6, hi6⟩
    step with U32.add_spec as ⟨i7, hi7⟩
    step with U32.add_spec as ⟨r, hr⟩
    omega

/-- Blocks a multiprocessor holds at once, at least one, of threads and registers above none. -/
@[step]
private theorem gemv_resident_spec (facts : codegen.legalize.NvidiaTargetFacts) (threads registers : Std.U32)
    (hth : 0 < threads.val) (hreg : 0 < registers.val) :
    codegen.gemm.plan.gemv_resident facts threads registers ⦃ r => 1 ≤ r.val ⦄ := by
  unfold codegen.gemm.plan.gemv_resident
  step as ⟨by_threads, _⟩
  apply WP.spec_bind (u32_saturating_mul_spec threads registers)
  intro i hi
  have hi0 : 0 < i.val := by
    rw [hi]
    exact lt_min (by rw [U32.max_eq]; decide) (Nat.mul_pos hth hreg)
  step as ⟨by_registers, _⟩
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro resident _
  by_cases h0 : resident = 0#u32
  · rw [ite_eq_left h0]
    exact (WP.spec_ok _).mpr (by decide)
  · rw [ite_eq_right h0]
    have : resident.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq (by simpa using h))
    exact (WP.spec_ok _).mpr (by omega)

set_option maxHeartbeats 800000 in
@[step]
private theorem plan_splitk_gemv_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (hkind : req.kind = .SplitKGemv ∨ req.kind = .SplitKGemvMerge)
    (hm_pos : req.m.val > 0) (hn_pos : req.n.val > 0) (hk_pos : req.k.val > 0)
    (heven : (req.epilogue = .SwigluPacked ∨ req.epilogue = .GegluPacked) → req.n.val % 2 = 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true) :
    codegen.gemm.plan.plan_splitk_gemv req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.plan_splitk_gemv
  step as ⟨paired, hpaired⟩
  apply WP.spec_bind (Pₘ := fun (on : Std.U32) => on.val ≥ 1)
  · cases paired
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; omega
    · simp only [↓reduceIte]
      have hn2 := heven (hpaired.mp rfl)
      step as ⟨q, hq⟩
      omega
  intro out_n hout_n_pos
  step as ⟨_⟩
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro block_k _
  step as ⟨takes, htakes⟩
  by_cases htk : takes = true
  swap
  · rw [ite_eq_right htk]
    exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_left htk]
  obtain ⟨hbk16, hbk256, hbkmod⟩ := htakes htk
  step as ⟨merge, hmerge⟩
  apply WP.spec_bind (Pₘ := fun (tpb : Std.U32) => 64 ≤ tpb.val ∧ tpb.val ≤ 1024 ∧ tpb.val % 64 = 0 ∧
    (req.kind = .SplitKGemv → tpb.val = 64) ∧
    (req.kind ≠ .SplitKGemv → 128 ≤ tpb.val ∧ tpb.val % 128 = 0))
  · cases merge
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, codegen.gemm.plan.GEMV_THREADS]
      have hsg : req.kind = .SplitKGemv := by
        rcases hkind with h | h
        · exact h
        · exact absurd (hmerge.mpr h) (by decide)
      exact ⟨by decide, by decide, by decide, fun _ => rfl, fun h => absurd hsg h⟩
    · simp only [↓reduceIte, WP.spec_ok]
      have hmg : req.kind = .SplitKGemvMerge := hmerge.mp rfl
      exact ⟨by decide, by decide, by decide, (fun h => by rw [hmg] at h; cases h),
        fun _ => ⟨by decide, by decide⟩⟩
  rintro threads_per_block ⟨htpb64, htpb1024, htpbmod64, htpb_sg, htpb_nsg⟩
  by_cases hgt : threads_per_block > facts.max_threads_per_block
  · rw [ite_eq_left hgt]
    exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_right hgt]
  have htpbhw : threads_per_block.val ≤ facts.max_threads_per_block.val := by scalar_tac
  have hm32 : req.m.val ≤ U32.max := by scalar_tac
  have hk32 : req.k.val ≤ U32.max := by scalar_tac
  step as ⟨rows⟩
  step as ⟨holds, hholds⟩
  cases holds
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  have hrows : rows.val = 1 ∨ rows.val = 16 ∨ rows.val = 32 := hholds rfl
  have hrows0 : rows.val ≠ 0 := by omega
  step as ⟨tile_n, htn1, htn2⟩
  have htn16 : 16 ≤ tile_n.val := by
    by_cases h1 : rows.val = 1
    · rw [htn1 h1]
    · rcases htn2 h1 with h | h <;> omega
  step as ⟨i, hi⟩
  step as ⟨i1, hi1⟩
  have hi1_hi : i1.val < 2 ^ 28 := by
    have : i.val < 2 ^ 32 := by scalar_tac
    have : i1.val ≤ i.val / 16 := by rw [hi1]; exact Nat.div_le_div_left htn16 (by decide)
    omega
  have hnt_fit : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨n_tiles, hnt⟩
  step as ⟨j, hj⟩
  step as ⟨j1, hj1⟩
  have hj1_le : j1.val ≤ j.val := by rw [hj1]; exact Nat.div_le_self _ _
  have hrt_fit : j1.val + 1 ≤ U32.max := by omega
  step as ⟨row_tiles, hrt⟩
  step as ⟨i2, hi2⟩
  have hbk0 : block_k.val ≠ 0 := by omega
  step as ⟨i3, hi3⟩
  have hi3_le : i3.val ≤ i2.val := by rw [hi3]; exact Nat.div_le_self _ _
  have hks_fit : i3.val + 1 ≤ U32.max := by omega
  step as ⟨k_steps, _⟩
  simp only [lift, bind_ok]
  have hmul : (UScalar.cast .U64 row_tiles).val * (UScalar.cast .U64 n_tiles).val ≤ U64.max := by
    have h1 : row_tiles.val ≤ U32.max := by scalar_tac
    have h2 : n_tiles.val ≤ U32.max := by scalar_tac
    rw [U32.cast_U64_val_eq, U32.cast_U64_val_eq]
    rw [U32.max_eq] at h1 h2
    have := Nat.mul_le_mul h1 h2
    rw [U64.max_eq]; omega
  step as ⟨tiles, htiles⟩
  have htiles1 : 1 ≤ tiles.val := by
    rw [htiles, U32.cast_U64_val_eq, U32.cast_U64_val_eq]
    exact Nat.mul_pos (by omega) (by omega)
  step with gemv_registers_spec rows block_k req.scale_mode (by omega) hbk256 as ⟨regs, hregs⟩
  step with gemv_resident_spec facts codegen.gemm.plan.GEMV_THREADS regs
    (by unfold codegen.gemm.plan.GEMV_THREADS; decide) (by omega) as ⟨resident, _⟩
  apply WP.spec_bind (Pₘ := fun (s : Std.U32) =>
    1 ≤ s.val ∧ (req.requested_splits.val > 0 → s = req.requested_splits))
  · by_cases hasked : req.requested_splits > 0#u32
    · rw [ite_eq_left hasked]
      exact (WP.spec_ok _).mpr ⟨by scalar_tac, fun _ => rfl⟩
    · rw [ite_eq_right hasked]
      step as ⟨i6⟩
      apply WP.spec_mono (Rime.Facts.split_parts_spec tiles k_steps 1#u32 _ i6)
      rintro s ⟨hs1, _⟩
      exact ⟨hs1, fun h => absurd (by scalar_tac) hasked⟩
  rintro splits ⟨hs1, hasked⟩
  step as ⟨launches, hlaunches⟩
  cases launches
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  obtain ⟨hgrid_rows, hnumbered⟩ := hlaunches rfl
  apply WP.spec_bind (gemv_active_ctas_spec req out_n tiles splits hm_pos hout_n_pos htiles1 hs1)
  intro act hact
  refine (WP.spec_ok _).mpr ?_
  have hns : ¬ (req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge) := by
    rcases hkind with h | h <;> simp [h]
  have hns3 : ¬ (req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge ∧ req.kind ≠ .LinearCeMerge) := by
    rcases hkind with h | h <;> simp [h]
  have hngrp : ¬ (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) := by
    rcases hkind with h | h <;> simp [h]
  have hntg : req.kind ≠ .GroupedTgmm := by rcases hkind with h | h <;> simp [h]
  have hngm : req.kind ≠ .GroupedGmm := by rcases hkind with h | h <;> simp [h]
  have hnmt : ¬ MultipliesTiles req := by
    rcases hkind with h | h <;> simp [MultipliesTiles, h]
  have hshape : (rows.val = 1 ∧ tile_n.val = 16) ∨
      ((rows.val = 16 ∨ rows.val = 32) ∧ (tile_n.val = 32 ∨ tile_n.val = 64)) := by
    rcases hrows with h | h | h
    · exact Or.inl ⟨h, htn1 h⟩
    · exact Or.inr ⟨Or.inl h, htn2 (by omega)⟩
    · exact Or.inr ⟨Or.inr h, htn2 (by omega)⟩
  simp only [GemmPlanOk]
  exact ⟨trivial, by omega, fun h => absurd ⟨h.1, h.2.1⟩ hns,
    fun h => absurd h.1 hngm, by omega, by omega,
    by decide, (fun _ => by decide), (fun _ => by decide), fun h => absurd h hns3,
    fun _ => ⟨rfl, rfl, trivial, trivial, trivial⟩,
    by decide, by decide, fun _ => trivial, fun _ => rfl, fun _ => rfl,
    htpb64, htpb1024, htpbhw, Or.inl htpbmod64,
    fun hsg => ⟨hshape, hbk16, hbk256, hbkmod, htpb_sg hsg⟩,
    fun h => ⟨(htpb_nsg h).1, Or.inl (htpb_nsg h).2⟩, Nat.zero_le _, by decide, Or.inl rfl, by decide,
    hs1, hact, hpdl, hclc,
    fun h => absurd h hngrp, fun h => absurd h.1 hntg, fun _ _ => trivial,
    fun h => absurd h hnmt, fun h => absurd h hnmt,
    fun _ => ⟨trivial, fun h => by simp at h⟩, (fun h => by cases h), hasked, fun _ => hgrid_rows, hnumbered, fun _ => rfl⟩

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

/-- Which products split K is always told. -/
@[step]
private theorem gemm_splits_k_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.gemm_splits_k req f ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemm_splits_k
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.output_dtype <;> simp only [WP.spec_ok]
  intro b _
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨per_step⟩
  cases per_step
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨tgmm⟩
    cases tgmm
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨dense⟩
      cases dense
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases req.epilogue <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        split_ifs <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]

/-- A product has at least one split of K, those asked for where any are and never more than a launch numbers,
respects the requested live-stage cap on automatic dense packed splits, and has at least one block at work. -/
@[step]
private theorem derive_plan_splits_and_ctas_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (cluster_ctas : Std.U32) (persistent : Bool) (tiles_m tiles_n k_tiles output_steps : Std.U32)
    (stage_split_cap : Bool)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 8) (htm1 : 1 ≤ tiles_m.val)
    (htn1 : 1 ≤ tiles_n.val) (htn_hi : tiles_n.val ≤ 2 ^ 29) (hk1 : 1 ≤ k_tiles.val) :
    codegen.gemm.plan.derive_plan_splits_and_ctas req f facts cluster_ctas persistent tiles_m tiles_n k_tiles
      output_steps stage_split_cap ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => 1 ≤ res.1.val ∧ 1 ≤ res.2.val ∧
          (req.requested_splits.val > 0 → res.1 = req.requested_splits) ∧
          (res.1.val ≠ 1 → res.1.val ≤ 65535) ∧
          (stage_split_cap = true → req.requested_splits.val = 0 → req.groups.val = 1 →
            1 < req.requested_stages.val → req.requested_stages.val ≤ k_tiles.val →
            res.1.val ≤ (k_tiles.val - 1) / (req.requested_stages.val - 1)) ⦄ := by
  unfold codegen.gemm.plan.derive_plan_splits_and_ctas
  simp only [lift, bind_ok]
  have hmul : (UScalar.cast .U64 tiles_m).val * (UScalar.cast .U64 tiles_n).val ≤ U64.max := by
    have h1 : (UScalar.cast .U64 tiles_m).val ≤ U32.max := by scalar_tac
    have h2 : (UScalar.cast .U64 tiles_n).val ≤ U32.max := by scalar_tac
    rw [U32.max_eq, U64.max_eq] at *
    have := Nat.mul_le_mul h1 h2; omega
  step as ⟨tiles, _⟩
  step as ⟨outputs⟩
  step as ⟨may_split⟩
  apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaTargetFacts × Std.U32) =>
    1 ≤ p.2.val ∧ (req.requested_splits.val > 0 → p.2 = req.requested_splits) ∧
    (stage_split_cap = true → req.requested_splits.val = 0 → req.groups.val = 1 →
      1 < req.requested_stages.val → req.requested_stages.val ≤ k_tiles.val →
      p.2.val ≤ (k_tiles.val - 1) / (req.requested_stages.val - 1)))
  · by_cases hasked : req.requested_splits > 0#u32
    · rw [ite_eq_left hasked]
      exact (WP.spec_ok _).mpr ⟨by dsimp only; scalar_tac, fun _ => rfl, fun _ h0 => by scalar_tac⟩
    rw [ite_eq_right hasked]
    have hnone : req.requested_splits.val > 0 → ∀ (s : Std.U32), s = req.requested_splits :=
      fun h => absurd (by scalar_tac) hasked
    by_cases hpays : may_split = true
    · rw [ite_eq_left hpays]
      apply WP.spec_bind (Pₘ := fun (st : Std.U32) => req.groups.val = 1 → st = k_tiles)
      · by_cases hg : req.groups > 1#u32
        · rw [ite_eq_left hg]
          have hg0 : req.groups.val ≠ 0 := by scalar_tac
          step as ⟨i4, hi4⟩
          step as ⟨i5, hi5⟩
          have h1 : i5.val ≤ i4.val := by rw [hi5]; exact Nat.div_le_self _ _
          have h2 : i5.val + 1 ≤ U32.max := by
            have : k_tiles.val ≤ U32.max := by scalar_tac
            omega
          step as ⟨_, _⟩
          scalar_tac
        · rw [ite_eq_right hg]
          exact (WP.spec_ok _).mpr (fun _ => rfl)
      intro steps hsteps_eq
      have hcl0 : cluster_ctas.val ≠ 0 := by omega
      step as ⟨wave, _⟩
      apply WP.spec_bind (Pₘ := fun (c : Bool) => c = true ↔ stage_split_cap = true ∧ 1 < req.requested_stages.val)
      · cases stage_split_cap
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; simp
        · simp only [↓reduceIte, WP.spec_ok]
          constructor <;> intro h <;> scalar_tac
      intro cap_splits hcap_eq
      apply WP.spec_bind (Pₘ := fun (splits : Std.U32) =>
        1 ≤ splits.val ∧ (req.requested_splits.val > 0 → splits = req.requested_splits) ∧
        (stage_split_cap = true → req.requested_splits.val = 0 → req.groups.val = 1 →
          1 < req.requested_stages.val → req.requested_stages.val ≤ k_tiles.val →
          splits.val ≤ (k_tiles.val - 1) / (req.requested_stages.val - 1)))
      · by_cases hcs : cap_splits = true
        · rw [ite_eq_left hcs]
          have ⟨_, hrs1⟩ := hcap_eq.mp hcs
          apply WP.spec_bind (Pₘ := fun (cap : Std.U32) =>
            req.requested_stages.val ≤ steps.val → cap.val = (steps.val - 1) / (req.requested_stages.val - 1))
          · by_cases hge : steps ≥ req.requested_stages
            · rw [ite_eq_left hge]
              have hst1 : 1 ≤ steps.val := by scalar_tac
              have hr1 : 1 ≤ req.requested_stages.val := by omega
              step as ⟨i6, hi6⟩
              step as ⟨i7, hi7⟩
              have hi7ne : i7.val ≠ 0 := by omega
              step as ⟨c, hc⟩
              simp [hc, hi6, hi7]
            · rw [ite_eq_right hge]
              exact (WP.spec_ok _).mpr (fun h => absurd (by scalar_tac) hge)
          intro cap hcap_val
          apply WP.spec_mono (Rime.Facts.split_parts_at_most_spec outputs steps output_steps 0#u32 wave cap)
          rintro splits ⟨hs1, hsle, _, _⟩
          refine ⟨hs1, fun h => hnone h _, fun _ _ hg1 _ hle => ?_⟩
          have hsk : steps = k_tiles := hsteps_eq hg1
          rw [← hsk] at hle ⊢
          have hcval := hcap_val hle
          have hcap1 : 1 ≤ cap.val := by
            rw [hcval]
            exact Nat.div_pos (by omega) (by omega)
          omega
        · rw [ite_eq_right hcs]
          apply WP.spec_mono (Rime.Facts.split_parts_spec outputs steps output_steps 0#u32 wave)
          rintro splits ⟨hs1, _⟩
          exact ⟨hs1, fun h => hnone h _,
            fun hsc _ _ hrs1 _ => absurd (hcap_eq.mpr ⟨hsc, hrs1⟩) hcs⟩
      intro splits hsp
      exact (WP.spec_ok _).mpr hsp
    · rw [ite_eq_right hpays]
      exact (WP.spec_ok _).mpr ⟨le_refl 1, fun h => hnone h _,
        fun _ _ _ hrs1 hle => Nat.div_pos (by omega) (by omega)⟩
  rintro ⟨facts1, splits⟩ ⟨hs, hasked, hcap_bound⟩
  dsimp only [uncurry] at hs hasked hcap_bound ⊢
  apply WP.spec_bind (Pₘ := fun (run : Bool) => run = true → splits.val ≠ 1 → splits.val ≤ 65535)
  · by_cases hone : splits = 1#u32
    · rw [ite_eq_left hone]
      exact (WP.spec_ok _).mpr (fun _ h => absurd (by rw [hone]; rfl) h)
    · rw [ite_eq_right hone]
      cases may_split
      · rw [ite_eq_right Bool.false_ne_true]
        exact (WP.spec_ok _).mpr (fun h => absurd h Bool.false_ne_true)
      · rw [ite_eq_left rfl]
        apply WP.spec_mono (numbers_splits_spec outputs splits)
        exact fun _ h hrun _ => h hrun
  intro run hnumbered
  cases run
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨split_m, hsm⟩
  have hprod : 1 ≤ tiles_m.val * splits.val := Nat.mul_pos htm1 hs
  have hsm1 : 1 ≤ split_m.val := by rw [hsm, U32.max_eq]; omega
  apply WP.spec_bind (derive_gemm_active_ctas_spec persistent facts1.multiprocessors cluster_ctas split_m tiles_n
    hcl1 hcl2 hsm1 htn1 htn_hi)
  intro active hact
  exact (WP.spec_ok _).mpr ⟨hs, hact, hasked, hnumbered rfl, hcap_bound⟩

/-- What an output costs to write, in steps, is always told. -/
@[step]
private theorem output_steps_spec (dtype : codegen.ir.MmaDType) (tile_m tile_n tile_k : Std.U32) :
    codegen.gemm.plan.output_steps dtype tile_m tile_n tile_k ⦃ _ => True ⦄ := by
  have hm : tile_m.val < 2 ^ 32 := by scalar_tac
  have hn : tile_n.val < 2 ^ 32 := by scalar_tac
  have hk : tile_k.val < 2 ^ 32 := by scalar_tac
  have h128 : U128.max = 2 ^ 128 - 1 := by simp [U128.max_eq]
  unfold codegen.gemm.plan.output_steps
  simp only [lift, bind_ok]
  have h1 : (UScalar.cast .U128 tile_m).val + (UScalar.cast .U128 tile_n).val ≤ U128.max := by
    rw [U32.cast_U128_val_eq, U32.cast_U128_val_eq, h128]; omega
  step as ⟨i2, hi2⟩
  rw [U32.cast_U128_val_eq, U32.cast_U128_val_eq] at hi2
  have h2 : i2.val * tile_k.val ≤ 2 ^ 33 * 2 ^ 32 := Nat.mul_le_mul (by omega) (by omega)
  have h2' : i2.val * (UScalar.cast .U128 tile_k).val ≤ U128.max := by
    rw [U32.cast_U128_val_eq, h128]; omega
  step as ⟨i4, hi4⟩
  rw [U32.cast_U128_val_eq] at hi4
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · cases dtype <;> simp [codegen.ir.MmaDType.element_bits]
  intro bits _
  have hbits : bits.val < 2 ^ 32 := by scalar_tac
  have h3 : i4.val * bits.val ≤ 2 ^ 65 * 2 ^ 32 := Nat.mul_le_mul (by omega) (by omega)
  have h3' : i4.val * (UScalar.cast .U128 bits).val ≤ U128.max := by
    rw [U32.cast_U128_val_eq, h128]; omega
  step as ⟨loaded, _⟩
  have h4 : tile_m.val * tile_n.val ≤ 2 ^ 32 * 2 ^ 32 := Nat.mul_le_mul (by omega) (by omega)
  have h4' : (UScalar.cast .U128 tile_m).val * (UScalar.cast .U128 tile_n).val ≤ U128.max := by
    rw [U32.cast_U128_val_eq, U32.cast_U128_val_eq, h128]; omega
  step as ⟨i9, hi9⟩
  rw [U32.cast_U128_val_eq, U32.cast_U128_val_eq] at hi9
  have h32 : (32#u128 : Std.U128).val = 32 := rfl
  have h5 : i9.val * (32#u128 : Std.U128).val ≤ U128.max := by rw [h32, h128]; omega
  step as ⟨written, _⟩
  by_cases hl : loaded = 0#u128
  · rw [ite_eq_left hl]
    exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_right hl]
  by_cases hw : written = 0#u128
  · rw [ite_eq_left hw]
    exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_right hw]
  have hl0 : loaded.val ≠ 0 := by scalar_tac
  have hw0 : 1 ≤ written.val := by scalar_tac
  step as ⟨i10, hi10⟩
  step as ⟨i11, hi11⟩
  have h6 : i11.val ≤ i10.val := by rw [hi11]; exact Nat.div_le_self _ _
  have h7 : i11.val + 1 ≤ U128.max := by
    have : written.val ≤ U128.max := by scalar_tac
    omega
  step as ⟨steps, _⟩
  split_ifs <;> simp only [WP.spec_ok]

@[step]
private theorem copies_beside_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (exec_family : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.copies_beside req exec_family ⦃ b =>
      b = true ↔ (exec_family = .AmpereAdaMmaSync ∧ req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode) ⦄ := by
  unfold codegen.gemm.plan.copies_beside WeightOnly
  cases exec_family <;> cases req.kind <;> cases req.scale_mode <;>
    simp [WP.spec_ok, codegen.gemm.plan.GemmScaleMode.is_weight_only]

@[step]
private theorem ring_streams_across_tiles_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (exec_family : codegen.legalize.NvidiaIsaFamily)
    (persistent uses_mbarrier : Bool) :
    codegen.gemm.plan.ring_streams_across_tiles req exec_family persistent uses_mbarrier ⦃ st =>
      st = true ↔
        persistent = true ∧
          (uses_mbarrier = true ∨
            (exec_family = .AmpereAdaMmaSync ∧ req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ⦄ := by
  unfold codegen.gemm.plan.ring_streams_across_tiles
  cases persistent
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; tauto
  · simp only [↓reduceIte]
    cases uses_mbarrier
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (copies_beside_spec req exec_family)
      intro b hb; simp [hb]
    · simp only [↓reduceIte, WP.spec_ok]; tauto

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
  · step as ⟨slots, _⟩
    split_ifs <;> simp only [WP.spec_ok] <;> scalar_tac
  · cases req.dtype <;> simp [bind_ok] <;>
      (step as ⟨slots, _⟩; split_ifs <;> simp only [WP.spec_ok] <;> scalar_tac)

@[step]
private theorem block_scale_sfb_chunks_spec (tile_n : Std.U32) :
    codegen.gemm.plan.block_scale_sfb_chunks tile_n ⦃ s => s.val ≤ 4 ⦄ := by
  unfold codegen.gemm.plan.block_scale_sfb_chunks
  step as ⟨raw, _⟩
  by_cases h1 : raw < 1#u32
  · simp only [h1, ↓reduceIte, WP.spec_ok]; decide
  · simp only [h1, ↓reduceIte]
    by_cases h4 : raw > 4#u32
    · simp only [h4, ↓reduceIte, WP.spec_ok]; decide
    · simp only [h4, ↓reduceIte, WP.spec_ok]; scalar_tac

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
      step as ⟨sfb_chunks, hsfb_le⟩
      have h1 : 1 + sfb_chunks.val ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨i, hi⟩
      have hprod : slots.val * i.val ≤ 128 * 5 := Nat.mul_le_mul hsl_le (by omega)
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
         | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
         | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, false)) ⦃ _ => True ⦄ := by
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]; cases req.scale_mode <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  apply WP.spec_bind hneeds
  rintro ⟨gsm, needs⟩ _
  show (if needs = true then _ else _) ⦃ _ ⦄
  cases needs
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨sfb_chunks, hsfb_le⟩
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
    have hprod : eff_slots.val * i1.val ≤ 128 * 20 := Nat.mul_le_mul heff_le (by omega)
    have h3 : eff_slots.val * i1.val ≤ U32.max := by rw [U32.max_eq]; omega
    step as ⟨_, _⟩

@[step]
private theorem is_tensor_core_family_spec (f : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.is_tensor_core_family f ⦃ b => b = true ↔ TensorCores f ⦄ := by
  unfold codegen.gemm.plan.is_tensor_core_family TensorCores; cases f <;> simp

@[step]
private theorem stages_rows_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.stages_rows req f ⦃ b => b = true ↔ (TensorCores f ∧ req.kind ≠ .GroupedTgmm) ⦄ := by
  unfold codegen.gemm.plan.stages_rows
  step as ⟨b, hb⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, false_iff]
    exact fun h => by have := hb.mpr h.1; simp at this
  · simp only [↓reduceIte]
    step as ⟨t, ht⟩
    cases t <;> simp_all

/-- `packed_bytes` never panics: its groups' words and bytes are counted in checked arithmetic. -/
@[step]
private theorem packed_bytes_spec (groups words : Std.U32) :
    codegen.gemm.plan.packed_bytes groups words ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.packed_bytes
  step*

/-- `RawOperand.row_bytes` never panics: a packed row's groups and words are counted in checked arithmetic, a
group of no depths holding none. -/
@[step]
private theorem raw_operand_row_bytes_spec (raw : codegen.gemm.plan.RawOperand) (inner : Std.U32) :
    codegen.gemm.plan.RawOperand.row_bytes raw inner ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.RawOperand.row_bytes
  cases raw with
  | Elements dtype => step
  | Packed group words => step*

/-- `raw_operand_bytes` never panics: sizes that do not fit are refused. -/
@[step]
private theorem raw_operand_bytes_spec (raw : codegen.gemm.plan.RawOperand) (rows inner : Std.U32) :
    codegen.gemm.plan.raw_operand_bytes raw rows inner ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.raw_operand_bytes
  step as ⟨o⟩
  cases o with
  | none => simp only [WP.spec_ok]
  | some v =>
    dsimp only
    apply WP.spec_bind (checked_align_up_spec v 16#u32)
    intro o1 _
    cases o1 with
    | none => simp only [WP.spec_ok]
    | some v1 =>
      simp only [lift, bind_ok]
      split
      · simp only [WP.spec_ok]
      · split <;> simp only [WP.spec_ok]

@[step]
private theorem raw_b_bytes_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (rows : codegen.gemm.plan.GemmRows) (local_n tile_k : Std.U32) :
    codegen.gemm.plan.raw_b_bytes req rows local_n tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.raw_b_bytes
  cases rows.b_tma
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases rows.b_n_minor
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step
    · simp only [↓reduceIte]
      step as ⟨gated, _⟩
      cases gated
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step
      · simp only [↓reduceIte]
        step as ⟨half_n, _⟩
        step as ⟨r⟩
        cases r with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok v =>
          simp only [try_branch_ok, bind_ok, lift]
          split <;> simp only [WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem raw_stage_bytes_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (rows : codegen.gemm.plan.GemmRows) (local_m local_n tile_k : Std.U32) :
    codegen.gemm.plan.raw_stage_bytes req rows local_m local_n tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.raw_stage_bytes
  step as ⟨rb⟩
  cases rb with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok b =>
    simp only [try_branch_ok, bind_ok]
    cases rows.a_tma
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨ra⟩
      cases ra with
      | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok a =>
        simp only [try_branch_ok, bind_ok, lift]
        split <;> simp only [WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem gemm_raw_bytes_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (loaded : codegen.gemm.plan.GemmRows)
    (local_m local_n tile_k : Std.U32) :
    codegen.gemm.plan.gemm_raw_bytes req f loaded local_m local_n tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemm_raw_bytes
  step*

/-- The types whose B the tensor cores read N-minor from stages whose swizzle keeps pieces of 16 bytes whole: BF16 and
F16 in `wgmma`, and all but TF32 and those of 4 bits in `tcgen05` (PTX ISA 9.7.18.10.1). -/
def ReadsNMinor (f : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) : Prop :=
  (f = .HopperWgmmaTma ∧ (dtype = .Bf16 ∨ dtype = .F16)) ∨
  (f = .BlackwellTcgen05Tmem ∧ (dtype = .Bf16 ∨ dtype = .F16 ∨ dtype = .F8E4M3 ∨ dtype = .F8E5M2))

/-- The tensor cores read MN-major exactly the types `ReadsNMinor` names. -/
@[step]
theorem mn_major_reads_dtype_spec (f : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) :
    codegen.gemm.plan.mn_major_reads_dtype f dtype ⦃ b => (b = true ↔ ReadsNMinor f dtype) ⦄ := by
  unfold codegen.gemm.plan.mn_major_reads_dtype
  cases f <;> cases dtype <;> simp [ReadsNMinor]

/-- `gemm_n_minor_swizzle` never panics, and lets a B lie N-minor only where the tensor cores read it so. -/
@[step]
theorem gemm_n_minor_swizzle_spec (f : codegen.legalize.NvidiaIsaFamily)
    (dtype : codegen.ir.MmaDType) (box_n : Std.U32) (swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) :
    codegen.gemm.plan.gemm_n_minor_swizzle f dtype box_n swizzle ⦃ r => r.isSome = true → ReadsNMinor f dtype ⦄ := by
  unfold codegen.gemm.plan.gemm_n_minor_swizzle
  step as ⟨reads, hreads⟩
  cases reads
  · simp
  · simp only [↓reduceIte]
    step as ⟨aligned⟩
    cases aligned
    · simp
    · simp only [↓reduceIte]
      step as ⟨by_n, _⟩
      step as ⟨both, _⟩
      exact fun _ => hreads.mp rfl

@[step]
private theorem tgmm_gathered_spec (mode : codegen.gemm.plan.GemmGatherMode) (x : Bool) :
    codegen.gemm.plan.tgmm_gathered mode x ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.tgmm_gathered
  cases mode <;> cases x <;> simp

/-- A kernel gradient's operands lie MN-major exactly where `MnTgmm` says. -/
@[step]
theorem tgmm_mn_rows_spec (req : codegen.gemm.plan.GemmPlanRequest) :
    codegen.gemm.plan.tgmm_mn_rows req ⦃ b => (b = true ↔ MnTgmm req) ⦄ := by
  unfold codegen.gemm.plan.tgmm_mn_rows MnTgmm
  cases req.kind <;> cases req.scale_mode <;> simp

@[step]
private theorem stages_apart_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (reads : codegen.gemm.plan.GemmReads) :
    codegen.gemm.plan.stages_apart req f reads
      ⦃ b => b = true → (TensorCores f ∧ req.kind ≠ .GroupedTgmm) ∨ MnTgmm req ⦄ := by
  unfold codegen.gemm.plan.stages_apart
  step as ⟨sr, hsr⟩
  cases sr
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨mn, hmn⟩
    cases mn
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; simp at h
    · simp only [↓reduceIte]
      unfold codegen.gemm.plan.tgmm_mn_reads_supported codegen.gemm.plan.raw_is_elements
      cases reads.a with
      | none =>
        simp only [bind_ok, ↓reduceIte]
        cases reads.b with
        | none => simp only [WP.spec_ok]; intro _; exact Or.inr (hmn.mp rfl)
        | some rb => cases rb <;> simp only [WP.spec_ok] <;> intro _ <;> exact Or.inr (hmn.mp rfl)
      | some ra =>
        cases ra with
        | Elements _ =>
          simp only [bind_ok, ↓reduceIte]
          cases reads.b with
          | none => simp only [WP.spec_ok]; intro _; exact Or.inr (hmn.mp rfl)
          | some rb => cases rb <;> simp only [WP.spec_ok] <;> intro _ <;> exact Or.inr (hmn.mp rfl)
        | Packed _ _ =>
          simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; simp at h
  · simp only [↓reduceIte, WP.spec_ok]
    intro _
    exact Or.inl (hsr.mp rfl)

/-- TMA loads a kernel gradient's operand as it lies only on a family of tensor cores. -/
@[step]
private theorem tgmm_operand_lies_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (gathered : Bool) (columns : Std.U32) :
    codegen.gemm.plan.tgmm_operand_lies req f gathered columns ⦃ b => b = true → TensorCores f ⦄ := by
  unfold codegen.gemm.plan.tgmm_operand_lies
  cases gathered
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨mn, _⟩
    cases mn
    · simp
    · simp only [↓reduceIte]
      apply WP.spec_bind (gemm_n_minor_swizzle_spec f req.dtype columns .B128)
      intro o ho
      cases o with
      | none => simp
      | some s =>
        simp only [WP.spec_ok]
        intro _
        rcases ho rfl with ⟨hf, _⟩ | ⟨hf, _⟩
        exacts [Or.inl hf, Or.inr hf]
  · simp only [↓reduceIte]
    cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals try (intro h; cases h)
    step as ⟨mn, _⟩
    cases mn
    · simp
    · simp only [↓reduceIte]
      step as ⟨b2⟩
      cases b2
      · simp
      · simp only [↓reduceIte]
        step as ⟨b3⟩
        cases b3 <;> simp [TensorCores]

@[step]
private theorem raw_is_elements_spec (raw : Option codegen.gemm.plan.RawOperand) :
    codegen.gemm.plan.raw_is_elements raw ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.raw_is_elements
  cases raw with
  | none => simp only [WP.spec_ok]
  | some ro => cases ro <;> simp only [WP.spec_ok]

@[step]
private theorem tgmm_mn_reads_supported_spec (reads : codegen.gemm.plan.GemmReads) :
    codegen.gemm.plan.tgmm_mn_reads_supported reads ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.tgmm_mn_reads_supported
  step as ⟨b⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]; step

@[step]
private theorem tgmm_mn_atom_swizzle_spec
    (f : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (columns : Std.U32) :
    codegen.gemm.plan.tgmm_mn_atom_swizzle f dtype columns ⦃ _ => True ⦄ := by
  have hfallback :
      (do
        let o ← codegen.gemm.plan.gemm_n_minor_swizzle f dtype columns .B128
        match o with
        | none => ok none
        | some swizzle =>
          let b ← codegen.gemm.plan.gemm_tma_swizzle_legal f dtype columns swizzle
          if b = true then ok o else ok none) ⦃ _ => True ⦄ := by
    step as ⟨o, _⟩
    cases o with
    | none => simp only [WP.spec_ok]
    | some sw =>
      step as ⟨b, _⟩
      cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  unfold codegen.gemm.plan.tgmm_mn_atom_swizzle
  cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
  · exact hfallback
  · exact hfallback
  · cases dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    any_goals exact hfallback
    by_cases h32 : columns ≥ 32#u32
    · simp only [h32, ↓reduceIte]
      step as ⟨b2, _⟩
      cases b2 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [h32, ↓reduceIte, WP.spec_ok]
  · exact hfallback

@[step]
private theorem tgmm_mn_atom_swizzles_spec
    (f : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (a_cols b_cols : Std.U32) :
    codegen.gemm.plan.tgmm_mn_atom_swizzles f dtype a_cols b_cols ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.tgmm_mn_atom_swizzles
  step as ⟨oa⟩
  cases oa with
  | none => simp only [WP.spec_ok]
  | some _ =>
    step as ⟨ob⟩
    cases ob <;> simp only [WP.spec_ok]

@[step]
private theorem tgmm_gathers_spec (mode : codegen.gemm.plan.GemmGatherMode) :
    codegen.gemm.plan.tgmm_gathers mode ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.tgmm_gathers
  step; step

@[step]
private theorem tgmm_gather4_ok_spec
    (f : codegen.legalize.NvidiaIsaFamily) (swz : rime_ptx.rime_cute.swizzle.SwizzleMode) (tile_k : Std.U32) :
    codegen.gemm.plan.tgmm_gather4_ok f swz tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.tgmm_gather4_ok
  cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  cases swz <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals step

/-- Any swizzle is legal where no descriptor names one. -/
private theorem gemm_tma_swizzle_legal_of_mma_sync (f : codegen.legalize.NvidiaIsaFamily)
    (dtype : codegen.ir.MmaDType) (tile_k : Std.U32) (swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) (hf : ¬ TensorCores f) :
    codegen.gemm.plan.gemm_tma_swizzle_legal f dtype tile_k swizzle = ok true := by
  unfold codegen.gemm.plan.gemm_tma_swizzle_legal
  cases f <;> simp_all [TensorCores]

@[step]
private theorem gemm_n_minor_box_n_spec
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (epilogue : codegen.gemm.plan.GemmEpilogue) (local_n : Std.U32) :
    codegen.gemm.plan.gemm_n_minor_box_n exec_family epilogue local_n ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemm_n_minor_box_n
  step as ⟨gated, _⟩
  cases gated
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    split_ifs <;> simp only [WP.spec_ok]
  · simp only [↓reduceIte]; step

/-- What TMA loads, for a K-minor B: only what the caller lets it, both operands or neither, and into boxes that a
swizzle fits or that are one piece of 16 bytes wide. Without tensor cores it loads all it may. -/
@[step]
private theorem gemm_loaded_rows_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (rows : codegen.gemm.plan.GemmRows)
    (tgmm_a_cols local_n tile_k : Std.U32) (swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) :
    codegen.gemm.plan.gemm_loaded_rows req f rows tgmm_a_cols local_n tile_k swizzle ⦃ r =>
      (r.a_tma = true → rows.a_tma = true) ∧
      (r.a_tma = true → TensorCores f → ¬ MnTgmm req →
        swizzle ≠ .None ∨ gemmTileBytesNat req.dtype tile_k.val ≤ 16) ∧
      (¬ MnTgmm req → rows.b_n_minor = false → rows.b_tma = rows.a_tma →
        r.b_tma = r.a_tma ∧ (¬ TensorCores f → r.a_tma = rows.a_tma)) ∧
      r.a_raw = rows.a_raw ∧ r.b_raw = rows.b_raw ⦄ := by
  have hbox : codegen.gemm.plan.gemm_tma_swizzle_legal f req.dtype tile_k swizzle ⦃ b =>
      (b = true → TensorCores f → swizzle ≠ .None ∨ gemmTileBytesNat req.dtype tile_k.val ≤ 16) ∧
      (¬ TensorCores f → b = true) ⦄ := by
    by_cases hf : TensorCores f
    · apply WP.spec_mono (gemm_tma_swizzle_legal_spec f req.dtype tile_k swizzle)
      intro b hb
      exact ⟨hb, fun h => absurd hf h⟩
    · rw [gemm_tma_swizzle_legal_of_mma_sync f req.dtype tile_k swizzle hf]
      simp [hf]
  unfold codegen.gemm.plan.gemm_loaded_rows
  step as ⟨mn, hmn⟩
  cases mn
  swap
  · simp only [↓reduceIte]
    have hmn_t : MnTgmm req := hmn.mp rfl
    step as ⟨b1⟩
    apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmPlanRequest × Option (rime_ptx.rime_cute.swizzle.SwizzleMode × rime_ptx.rime_cute.swizzle.SwizzleMode)) => True)
    · cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]; step
    rintro ⟨req1, atom_swz⟩ _
    cases atom_swz with
    | none =>
      exact (WP.spec_ok _).mpr ⟨(fun h => by cases h), fun _ _ h => absurd hmn_t h, fun h => absurd hmn_t h, rfl, rfl⟩
    | some p =>
      obtain ⟨a_swz, b_swz⟩ := p
      step as ⟨gathers⟩
      step as ⟨g_a, _⟩
      step as ⟨g_b, _⟩
      have hb2 :
          (match f with
           | .AmpereAdaMmaSync => ok false
           | .HopperWgmmaTma => ok false
           | .BlackwellTcgen05Tmem => ok true
           | .BlackwellConsumerMmaTma => ok false) ⦃ _ => True ⦄ := by
        cases f <;> simp only [WP.spec_ok]
      apply WP.spec_bind hb2
      intro b2 _
      have htf32 :
          (if b2 = true then
             match req1.dtype with
             | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok true
             | .F8E4M3 => ok false | .F8E5M2 => ok false
             | .NvFp4 => ok false | .MxFp4 => ok false
           else ok false) ⦃ _ => True ⦄ := by
        cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; cases req1.dtype <;> simp only [WP.spec_ok]
      apply WP.spec_bind htf32
      intro tf32_atom32b _
      apply WP.spec_bind (Pₘ := fun (b3 : Bool) => b3 = true → rows.a_tma = true)
      · cases ha_t : rows.a_tma
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
        · simp only [↓reduceIte]
          cases tf32_atom32b
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases a_swz <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · intro h; cases h
            all_goals
              cases g_a
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; trivial
              · simp only [↓reduceIte]
                apply WP.spec_mono (tgmm_gather4_ok_spec f _ tile_k)
                intro _ _ _; trivial
          · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
      intro b3 hb3
      cases rows.b_tma
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨hb3, fun _ _ h => absurd hmn_t h, fun h => absurd hmn_t h, trivial, trivial⟩
      · simp only [↓reduceIte]
        cases tf32_atom32b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases b_swz <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · exact ⟨hb3, fun _ _ h => absurd hmn_t h, fun h => absurd hmn_t h, trivial, trivial⟩
          all_goals
            cases g_b
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hb3, fun _ _ h => absurd hmn_t h, fun h => absurd hmn_t h, trivial, trivial⟩
            · simp only [↓reduceIte]
              apply WP.spec_bind (tgmm_gather4_ok_spec f _ tile_k)
              intro _ _
              exact (WP.spec_ok _).mpr ⟨hb3, fun _ _ h => absurd hmn_t h, fun h => absurd hmn_t h, rfl, rfl⟩
        · simp only [↓reduceIte, WP.spec_ok]
          exact ⟨hb3, fun _ _ h => absurd hmn_t h, fun h => absurd hmn_t h, trivial, trivial⟩
  simp only [Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind hbox
  rintro box_fits ⟨hlegal, hsync⟩
  apply WP.spec_bind (Pₘ := fun (b : Bool) => rows.b_n_minor = false → b = (rows.b_tma && box_fits))
  · cases rows.b_tma
    · simp
    · simp only [↓reduceIte]
      cases rows.b_n_minor
      · simp
      · simp only [↓reduceIte]
        refine WP.spec_mono (P₀ := fun (_ : Bool) => True) ?_ (fun _ _ h => by cases h)
        step as ⟨box_n⟩
        step as ⟨o⟩
        cases o with
        | none => simp only [WP.spec_ok]
        | some b1 =>
          dsimp only
          step
  intro b_tma hb
  apply WP.spec_bind (Pₘ := fun (g : Bool) => True)
  · cases req.gather_mode <;> simp only [WP.spec_ok]
  intro gathered _
  by_cases ha : rows.a_tma = true
  · rw [ite_eq_left ha]
    by_cases hf : box_fits = true
    · rw [ite_eq_left hf]
      by_cases hbt : b_tma = true
      · rw [ite_eq_left hbt]
        exact (WP.spec_ok _).mpr ⟨fun _ => ha, fun _ hc _ => hlegal hf hc,
          fun _ _ _ => ⟨hbt.trans ha.symm, fun _ => rfl⟩, rfl, rfl⟩
      · rw [ite_eq_right hbt]
        exact (WP.spec_ok _).mpr ⟨fun _ => ha, fun _ hc _ => hlegal hf hc,
          fun _ hn he => absurd (by simp [hb hn, he, ha, hf]) hbt, rfl, rfl⟩
    · rw [ite_eq_right hf]
      refine (WP.spec_ok _).mpr ⟨fun h => absurd h Bool.false_ne_true, fun h => absurd h Bool.false_ne_true,
        fun _ hn _ => ⟨?_, fun hc => absurd (hsync hc) hf⟩, rfl, rfl⟩
      show b_tma = false
      simp [hb hn, hf]
  · rw [ite_eq_right ha]
    refine (WP.spec_ok _).mpr ⟨fun h => h, fun h => absurd h ha, fun _ hn he => ⟨?_, fun _ => rfl⟩, rfl, rfl⟩
    show b_tma = rows.a_tma
    simp [hb hn, he, ha]

/-- A block's threads are whole warpgroups within what the device and CUDA allow, and on Hopper one that loads beside
all that multiply. -/
@[step]
private theorem gemm_threads_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (warpgroups : Std.U32) (uses_tma : Bool) (hwg : warpgroups.val = 1 ∨ warpgroups.val = 2) :
    codegen.gemm.plan.gemm_threads req f facts warpgroups uses_tma ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        128 ≤ t.val ∧ t.val ≤ 1024 ∧ t.val ≤ facts.max_threads_per_block.val ∧ t.val % 128 = 0 ∧
        (f = .HopperWgmmaTma → req.kind ≠ .GroupedTgmm → t.val = (1 + warpgroups.val) * 128) ⦄ := by
  unfold codegen.gemm.plan.gemm_threads
  refine WP.spec_bind (show _ ⦃ (b : Bool) => b = true ↔ f = .HopperWgmmaTma ⦄ from ?_) fun b hb => ?_
  · cases f <;> simp
  refine WP.spec_bind (show _ ⦃ (t : Std.U32) =>
      128 ≤ t.val ∧ t.val ≤ 384 ∧ t.val % 128 = 0 ∧
      (f = .HopperWgmmaTma → req.kind ≠ .GroupedTgmm → t.val = (1 + warpgroups.val) * 128) ⦄ from ?_) fun t ht => ?_
  · cases b
    · have hf : f ≠ .HopperWgmmaTma := fun h => by have := hb.mpr h; simp at this
      simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨w⟩
      cases w
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨w2⟩
        cases w2
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hmul : warpgroups.val * 128 ≤ U32.max := by rw [U32.max_eq]; omega
          step as ⟨t, ht⟩
          exact ⟨by omega, by omega, by omega, fun h => absurd h hf⟩
        · simp [hf]
      · simp [hf]
    · simp only [↓reduceIte]
      have h1 : 1 + warpgroups.val ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨i, hi⟩
      have h2 : i.val * 128 ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨t, ht⟩
      exact ⟨by omega, by omega, by omega, fun _ _ => by omega⟩
  · obtain ⟨h1, h2, h3, h4⟩ := ht
    by_cases hm : t > facts.max_threads_per_block
    · simp only [hm, ↓reduceIte, WP.spec_ok]
    · simp only [hm, ↓reduceIte]
      by_cases hk : t > 1024#u32
      · simp only [hk, ↓reduceIte, WP.spec_ok]
      · simp only [hk, ↓reduceIte, WP.spec_ok]
        exact ⟨h1, by omega, by scalar_tac, h3, h4⟩

/-- One or two accumulators within what the device has, and on Blackwell never none: its kernels stay on its tensor
cores, whoever loads the operands. When `takes_turns = false`, it allocates a single TMEM turn covering
`tile_n + scale_columns` without dividing shared scale columns. -/
@[step]
private theorem gemm_tmem_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cta_group : Std.U32) (takes_turns : Bool) :
    codegen.gemm.plan.gemm_tmem req f facts tile_m tile_n tile_k cta_group takes_turns ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        (res.1.val = 1 ∨ res.1.val = 2) ∧ res.2.val ≤ facts.max_tmem_columns.val ∧ res.2.val ≤ 512 ∧
        (f = .BlackwellTcgen05Tmem → 32 ≤ res.2.val) ∧
        (takes_turns = false → res.1.val = 1) ∧
        (f ≠ .BlackwellTcgen05Tmem → res.1.val = 1) ⦄ := by
  unfold codegen.gemm.plan.gemm_tmem
  refine WP.spec_bind (show _ ⦃ (b : Bool) => b = true ↔ f = .BlackwellTcgen05Tmem ⦄ from ?_) fun b hb => ?_
  · cases f <;> simp
  cases b
  · have hf : f ≠ .BlackwellTcgen05Tmem := fun h => by have := hb.mpr h; simp at this
    simp [hf]
  · have hfb : f = .BlackwellTcgen05Tmem := hb.mp rfl
    simp only [↓reduceIte]
    step as ⟨scale_columns⟩
    step as ⟨is_lb, _⟩
    apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
    · cases is_lb
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]; step
    intro acc_cols _
    cases takes_turns
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨rn, hrn⟩
      cases rn with
      | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok single =>
        simp only [try_branch_ok, bind_ok]
        obtain ⟨_, hs512, hsvalid⟩ := hrn
        have h32 : 32 ≤ single.val := by rcases hsvalid with h | h | h | h | h <;> omega
        by_cases hgt : single > facts.max_tmem_columns
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
          exact ⟨Or.inl rfl, by scalar_tac, hs512, fun _ => h32, rfl, fun h => absurd hfb h⟩
    · simp only [↓reduceIte]
      apply WP.spec_mono (derive_blackwell_tmem_turns_with_scales_spec acc_cols scale_columns facts.max_tmem_columns)
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok res =>
        obtain ⟨ht, hmax, h512, hvalid, _⟩ := hr
        have h32 : 32 ≤ res.2.val := by rcases hvalid with h | h | h | h | h <;> omega
        exact ⟨ht, hmax, h512, fun _ => h32, (fun h => by cases h), fun h => absurd hfb h⟩

/-- What holds of a ring of `stages` of `stage_bytes` in `smem_bytes` of shared memory. -/
def GemmStagesOk (req : codegen.gemm.plan.GemmPlanRequest) (f : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts) (tile_m : ℕ) (stages stage_bytes smem_bytes : ℕ) : Prop :=
  1 ≤ stages ∧ stages ≤ 32 ∧ stage_bytes > 0 ∧ stage_bytes % 1024 = 0 ∧
  stage_bytes * stages + gemmStageTrailerNat stages ≤ smem_bytes ∧
  (req.kind ≠ .LinearCe → smem_bytes = stage_bytes * stages + gemmStageTrailerNat stages) ∧
  (req.kind = .LinearCe → ¬ TensorCores f → tile_m * 40 ≤ smem_bytes) ∧
  smem_bytes ≤ facts.max_smem_bytes.val

/-- `copy_bytes` never panics: sizes that do not fit are refused. -/
@[step]
private theorem copy_bytes_spec (raw : codegen.gemm.plan.RawOperand) (rows inner : Std.U32) :
    codegen.gemm.plan.copy_bytes raw rows inner ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.copy_bytes
  step as ⟨o⟩
  cases o with
  | none => simp only [WP.spec_ok]
  | some row =>
    dsimp only
    rw [show lift (U32.checked_mul rows row) = ok (U32.checked_mul rows row) from rfl, bind_ok]
    cases hm : U32.checked_mul rows row with
    | none => simp only [WP.spec_ok]
    | some bytes =>
      dsimp only
      apply WP.spec_bind (checked_align_up_spec bytes 16#u32)
      intro o1 _
      cases o1 with
      | none => simp only [WP.spec_ok]
      | some v => simp only [WP.spec_ok]

/-- `ring_stage_bytes` never panics. -/
@[step]
private theorem ring_stage_bytes_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (tile_m tile_n tile_k cta_group cluster_ctas : Std.U32)
    (loaded : codegen.gemm.plan.GemmRows) (extra : Std.U32)
    (hcg : 0 < cta_group.val) (_hcl : 0 < cluster_ctas.val) :
    codegen.gemm.plan.ring_stage_bytes req f tile_m tile_n tile_k cta_group cluster_ctas loaded extra ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.ring_stage_bytes
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases req.scale_mode <;> simp only [bind_ok] <;> step*
  · simp only [↓reduceIte]
    step*

set_option linter.unusedSimpArgs false in
/-- Trying one Hopper epilogue swizzle atom returns SMEM bytes within `slack_smem`. -/
@[step]
private theorem hopper_ep_try_atom_spec (out_tile_bytes : Std.U64) (warpgroups slack_smem atom : Std.U32)
    (allow_double persistent : Bool) :
    codegen.gemm.plan.hopper_ep_try_atom out_tile_bytes warpgroups slack_smem atom allow_double persistent ⦃ r =>
      r.2.2.val ≤ slack_smem.val ⦄ := by
  unfold codegen.gemm.plan.hopper_ep_try_atom
  by_cases ha0 : atom = 0#u32
  · simp only [ha0, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [ha0, ↓reduceIte]
  by_cases ha128 : atom > 128#u32
  · simp only [ha128, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [ha128, ↓reduceIte]
  by_cases hw0 : warpgroups = 0#u32
  · simp only [hw0, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [hw0, ↓reduceIte]
  by_cases hw2 : warpgroups > 2#u32
  · simp only [hw2, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [hw2, ↓reduceIte]
  by_cases hot0 : out_tile_bytes = 0#u64
  · simp only [hot0, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [hot0, ↓reduceIte, lift, bind_ok]
  apply WP.spec_bind (core.num.U64.is_multiple_of.spec out_tile_bytes (UScalar.cast .U64 atom))
  intro bm _
  cases bm
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [↓reduceIte]
  have hwg_le : warpgroups.val ≤ 2 := by scalar_tac
  have ha_le : atom.val ≤ 128 := by scalar_tac
  have h1 : warpgroups.val * 64 ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨w64, hw64⟩
  have h2 : w64.val * atom.val ≤ U32.max := by
    have : w64.val * atom.val ≤ 128 * 128 := Nat.mul_le_mul (by omega) ha_le
    rw [U32.max_eq]; omega
  step as ⟨one, hone⟩
  by_cases hgt : one > slack_smem
  · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
  simp only [hgt, ↓reduceIte]
  have hone_le : one.val ≤ slack_smem.val := by scalar_tac
  cases allow_double
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hone_le
  simp only [↓reduceIte]
  have h3 : one.val * 2 ≤ U32.max := by
    have : w64.val * atom.val ≤ 128 * 128 := Nat.mul_le_mul (by omega) ha_le
    rw [U32.max_eq]; omega
  step as ⟨two, htwo⟩
  by_cases h2le : two ≤ slack_smem
  · simp only [h2le, ↓reduceIte]
    cases persistent
    · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
      split_ifs <;> simp only [WP.spec_ok] <;> scalar_tac
    · simp only [↓reduceIte, WP.spec_ok]; scalar_tac
  · simp only [h2le, ↓reduceIte, WP.spec_ok]; exact hone_le

set_option maxHeartbeats 800000 in
set_option linter.unusedSimpArgs false in
/-- Hopper epilogue SMEM fits inside `slack_smem` and is zero outside Hopper dense/grouped GEMMs. -/
@[step]
private theorem hopper_epilogue_tma_box_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily) (warpgroups tile_n slack_smem : Std.U32)
    (uses_tma persistent : Bool) :
    codegen.gemm.plan.hopper_epilogue_tma_box req exec_family warpgroups tile_n slack_smem uses_tma persistent ⦃ r =>
      r.2.2.val ≤ slack_smem.val ∧
      (exec_family ≠ .HopperWgmmaTma ∨ (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm) → r.2.2.val = 0) ⦄ := by
  unfold codegen.gemm.plan.hopper_epilogue_tma_box
  cases exec_family <;> simp only [bind_ok, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
  all_goals try exact ⟨by scalar_tac, fun _ => rfl⟩
  step as ⟨bq, _⟩
  cases bq
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, fun _ => rfl⟩
  simp only [Bool.false_eq_true, ↓reduceIte]
  by_cases hw0 : warpgroups = 0#u32
  · simp only [hw0, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, fun _ => rfl⟩
  simp only [hw0, ↓reduceIte]
  by_cases hw2 : warpgroups > 2#u32
  · simp only [hw2, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, fun _ => rfl⟩
  simp only [hw2, ↓reduceIte]
  have hcore : ∀ (k : codegen.gemm.plan.GemmKernelKind) (god : codegen.gemm.plan.GemmOutputDType)
      (is_dense is_gmm is_tgmm : Bool),
      (is_dense = true → k = .Dense) →
      (is_gmm = true → k = .GroupedGmm) →
      (is_tgmm = true → k = .GroupedTgmm) →
      (is_dense = true ∨ is_gmm = true ∨ is_tgmm = true) →
      ((do
        let out_elem ← codegen.gemm.plan.GemmOutputDType.element_bytes god
        let out_n ← if is_tgmm = true then ok req.k
          else do
            let gated ← codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
            if gated = true then req.n / 2#u32 else ok req.n
        let i ← lift (UScalar.cast .U64 out_n)
        let i1 ← lift (UScalar.cast .U64 out_elem)
        let out_row_bytes ← i * i1
        if out_row_bytes < 16#u64 then ok (0#u32, 0#u32, 0#u32)
        else do
          let bm16 ← core.num.U64.is_multiple_of out_row_bytes 16#u64
          if bm16 = true then do
            let out_tile_n ← if is_tgmm = true then ok tile_n
              else do
                let gated ← codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
                if gated = true then tile_n / 2#u32 else ok tile_n
            let i2 ← lift (UScalar.cast .U64 out_tile_n)
            let i3 ← lift (UScalar.cast .U64 out_elem)
            let out_tile_bytes ← i2 * i3
            if out_tile_bytes = 0#u64 then ok (0#u32, 0#u32, 0#u32)
            else do
              let (i4, i5, i6) ← codegen.gemm.plan.hopper_ep_try_atom out_tile_bytes warpgroups slack_smem 128#u32 is_dense persistent
              if i4 > 0#u32 then ok (i4, i5, i6)
              else do
                let (i7, i8, i9) ← codegen.gemm.plan.hopper_ep_try_atom out_tile_bytes warpgroups slack_smem 64#u32 is_dense persistent
                if i7 > 0#u32 then ok (i7, i8, i9)
                else do
                  let (i10, i11, i12) ← codegen.gemm.plan.hopper_ep_try_atom out_tile_bytes warpgroups slack_smem 32#u32 is_dense persistent
                  if i10 > 0#u32 then ok (i10, i11, i12)
                  else if is_gmm = true then ok (0#u32, 0#u32, 0#u32)
                  else if is_tgmm = true then ok (0#u32, 0#u32, 0#u32)
                  else if out_elem > 2#u32 then ok (0#u32, 0#u32, 0#u32)
                  else codegen.gemm.plan.hopper_ep_try_atom out_tile_bytes warpgroups slack_smem 16#u32 is_dense persistent
          else ok (0#u32, 0#u32, 0#u32)) : Result (Std.U32 × Std.U32 × Std.U32)) ⦃ r =>
        r.2.2.val ≤ slack_smem.val ∧
        (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma ≠ .HopperWgmmaTma ∨
          (k ≠ .Dense ∧ k ≠ .GroupedGmm ∧ k ≠ .GroupedTgmm) → r.2.2.val = 0) ⦄ := by
    intro k god is_dense is_gmm is_tgmm hd hg ht hdg
    have hvac : ∀ (r : Std.U32 × Std.U32 × Std.U32),
        r.2.2.val ≤ slack_smem.val →
        r.2.2.val ≤ slack_smem.val ∧
          (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma ≠ .HopperWgmmaTma ∨
            (k ≠ .Dense ∧ k ≠ .GroupedGmm ∧ k ≠ .GroupedTgmm) → r.2.2.val = 0) := fun r h =>
      ⟨h, fun hne => by
        rcases hne with h1 | ⟨hnd, hng, hnt⟩
        · exact absurd rfl h1
        · rcases hdg with h1 | h1 | h1
          · exact absurd (hd h1) hnd
          · exact absurd (hg h1) hng
          · exact absurd (ht h1) hnt⟩
    have hzero := hvac (0#u32, 0#u32, 0#u32) (by dsimp only; scalar_tac)
    step as ⟨out_elem, hoe⟩
    apply WP.spec_bind (Pₘ := fun (out_n : Std.U32) => True)
    · cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨gated, _⟩
        cases gated
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step as ⟨_, _⟩
      · simp only [↓reduceIte, WP.spec_ok]
    intro out_n _
    simp only [lift, bind_ok]
    have hmul1 : (UScalar.cast .U64 out_n).val * (UScalar.cast .U64 out_elem).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 out_n).val ≤ U32.max := by scalar_tac
      have h2 : (UScalar.cast .U64 out_elem).val ≤ 4 := by scalar_tac
      have := Nat.mul_le_mul h1 h2
      rw [U32.max_eq, U64.max_eq] at *; omega
    step as ⟨out_row_bytes, _⟩
    by_cases hlt16 : out_row_bytes < 16#u64
    · simp only [hlt16, ↓reduceIte, WP.spec_ok]; exact hzero
    simp only [hlt16, ↓reduceIte]
    apply WP.spec_bind (core.num.U64.is_multiple_of.spec out_row_bytes 16#u64)
    intro bm16 _
    cases bm16
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hzero
    simp only [↓reduceIte]
    apply WP.spec_bind (Pₘ := fun (out_tile_n : Std.U32) => True)
    · cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨gated, _⟩
        cases gated
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step as ⟨_, _⟩
      · simp only [↓reduceIte, WP.spec_ok]
    intro out_tile_n _
    have hmul2 : (UScalar.cast .U64 out_tile_n).val * (UScalar.cast .U64 out_elem).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 out_tile_n).val ≤ U32.max := by scalar_tac
      have h2 : (UScalar.cast .U64 out_elem).val ≤ 4 := by scalar_tac
      have := Nat.mul_le_mul h1 h2
      rw [U32.max_eq, U64.max_eq] at *; omega
    step as ⟨out_tile_bytes, _⟩
    by_cases hot0 : out_tile_bytes = 0#u64
    · simp only [hot0, ↓reduceIte, WP.spec_ok]; exact hzero
    simp only [hot0, ↓reduceIte]
    apply WP.spec_bind (hopper_ep_try_atom_spec out_tile_bytes warpgroups slack_smem 128#u32 is_dense persistent)
    rintro ⟨i4, i5, i6⟩ hr128
    dsimp only [uncurry] at hr128 ⊢
    by_cases h128 : i4 > 0#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]; exact hvac (i4, i5, i6) hr128
    simp only [h128, ↓reduceIte]
    apply WP.spec_bind (hopper_ep_try_atom_spec out_tile_bytes warpgroups slack_smem 64#u32 is_dense persistent)
    rintro ⟨i7, i8, i9⟩ hr64
    dsimp only [uncurry] at hr64 ⊢
    by_cases h64 : i7 > 0#u32
    · simp only [h64, ↓reduceIte, WP.spec_ok]; exact hvac (i7, i8, i9) hr64
    simp only [h64, ↓reduceIte]
    apply WP.spec_bind (hopper_ep_try_atom_spec out_tile_bytes warpgroups slack_smem 32#u32 is_dense persistent)
    rintro ⟨i10, i11, i12⟩ hr32
    dsimp only [uncurry] at hr32 ⊢
    by_cases h32 : i10 > 0#u32
    · simp only [h32, ↓reduceIte, WP.spec_ok]; exact hvac (i10, i11, i12) hr32
    simp only [h32, ↓reduceIte]
    cases is_gmm
    swap
    · simp only [↓reduceIte, WP.spec_ok]; exact hzero
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases is_tgmm
    swap
    · simp only [↓reduceIte, WP.spec_ok]; exact hzero
    simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases hoe2 : out_elem > 2#u32
    · simp only [hoe2, ↓reduceIte, WP.spec_ok]; exact hzero
    simp only [hoe2, ↓reduceIte]
    apply WP.spec_mono (hopper_ep_try_atom_spec out_tile_bytes warpgroups slack_smem 16#u32 is_dense persistent)
    exact fun r hr => hvac r hr
  cases hkind : req.kind <;> simp only [bind_ok, uncurry, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
  all_goals try exact ⟨by scalar_tac, fun _ => rfl⟩
  · cases uses_tma
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨by scalar_tac, fun _ => rfl⟩
    · simp only [↓reduceIte]
      cases req.accumulate
      · simp only [Bool.false_eq_true, ↓reduceIte]
        simpa only [↓reduceIte, Bool.false_eq_true] using
          (hcore .Dense req.output_dtype true false false (fun _ => rfl) (fun h => by cases h) (fun h => by cases h) (Or.inl rfl))
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨by scalar_tac, fun _ => rfl⟩
  · cases hod : req.output_dtype <;> simp only [bind_ok, uncurry, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
    all_goals try exact ⟨by scalar_tac, fun _ => rfl⟩
    all_goals (simpa only [↓reduceIte, Bool.false_eq_true] using
      (hcore .GroupedGmm _ false true false (fun h => by cases h) (fun _ => rfl) (fun h => by cases h) (Or.inr (Or.inl rfl))))
  · cases hod : req.output_dtype <;> simp only [bind_ok, uncurry, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
    all_goals try exact ⟨by scalar_tac, fun _ => rfl⟩
    all_goals (simpa only [bind_ok, ↓reduceIte, Bool.false_eq_true] using
      (hcore .GroupedTgmm _ false false true (fun h => by cases h) (fun h => by cases h) (fun _ => rfl) (Or.inr (Or.inr rfl))))

/-- `blackwell_ep_try_row` never panics and its reserved SMEM fits within `avail_smem`. -/
@[step]
private theorem blackwell_ep_try_row_spec
    (out_row_bytes seg_bytes : Std.U64) (local_m avail_smem rb : Std.U32) (want_double : Bool) :
    codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes local_m avail_smem rb want_double ⦃ r =>
      r.2.2.val ≤ avail_smem.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_ep_try_row
  by_cases hrb0 : rb = 0#u32
  · simp only [hrb0, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hrb0, ↓reduceIte]
  by_cases hrb128 : rb > 128#u32
  · simp only [hrb128, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hrb128, ↓reduceIte]
  by_cases hlm0 : local_m = 0#u32
  · simp only [hlm0, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hlm0, ↓reduceIte]
  by_cases hlm128 : local_m > 128#u32
  · simp only [hlm128, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hlm128, ↓reduceIte, lift, bind_ok]
  by_cases hor : out_row_bytes < UScalar.cast .U64 rb
  · simp only [hor, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hor, ↓reduceIte]
  by_cases hsb : seg_bytes < UScalar.cast .U64 rb
  · simp only [hsb, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hsb, ↓reduceIte]
  apply WP.spec_bind (core.num.U64.is_multiple_of.spec seg_bytes (UScalar.cast .U64 rb))
  intro bm _
  cases bm
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  have hrb_le : rb.val ≤ 128 := by scalar_tac
  have hlm_le : local_m.val ≤ 128 := by scalar_tac
  have hone_fit : local_m.val * rb.val ≤ U32.max := by
    have := Nat.mul_le_mul hlm_le hrb_le; rw [U32.max_eq]; omega
  step as ⟨one, hone⟩
  by_cases hgt : one > avail_smem
  · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hgt, ↓reduceIte]
  have hone_le : one.val ≤ avail_smem.val := by scalar_tac
  cases want_double
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hone_le
  simp only [↓reduceIte]
  by_cases hseg : seg_bytes > UScalar.cast .U64 rb
  · simp only [hseg, ↓reduceIte]
    have htwo_fit : one.val * 2 ≤ U32.max := by
      have := Nat.mul_le_mul hlm_le hrb_le; rw [U32.max_eq]; omega
    step as ⟨two, htwo⟩
    by_cases h2le : two ≤ avail_smem
    · simp only [h2le, ↓reduceIte, WP.spec_ok]; scalar_tac
    · simp only [h2le, ↓reduceIte, WP.spec_ok]; exact hone_le
  · simp only [hseg, ↓reduceIte, WP.spec_ok]; exact hone_le

/-- `blackwell_gmm_prefix_smem_bytes` fits within `avail_smem` and is zero outside Blackwell `GroupedGmm`. -/
@[step]
private theorem blackwell_gmm_prefix_smem_bytes_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (f : codegen.legalize.NvidiaIsaFamily) (avail_smem : Std.U32) :
    codegen.gemm.plan.blackwell_gmm_prefix_smem_bytes req f avail_smem ⦃ b =>
      b.val ≤ avail_smem.val ∧
      ((f ≠ .BlackwellTcgen05Tmem ∨ req.kind ≠ .GroupedGmm) → b.val = 0) ⦄ := by
  unfold codegen.gemm.plan.blackwell_gmm_prefix_smem_bytes
  cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals try exact ⟨Nat.zero_le _, fun _ => rfl⟩
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals try exact ⟨Nat.zero_le _, fun _ => rfl⟩
  by_cases hg1 : req.groups ≤ 1#u32
  · simp only [hg1, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
  simp only [hg1, ↓reduceIte, lift, bind_ok]
  cases U32.checked_add req.groups 1#u32 with
  | none => simp only [WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
  | some entries =>
    dsimp only
    cases U32.checked_mul entries 4#u32 with
    | none => simp only [WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
    | some raw =>
      dsimp only
      apply WP.spec_bind (checked_align_up_spec raw 128#u32)
      intro o _
      cases o with
      | none => simp only [WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
      | some aligned =>
        by_cases hle : aligned ≤ avail_smem
        · simp only [hle, ↓reduceIte, WP.spec_ok]
          exact ⟨by scalar_tac, fun h => by rcases h with h | h <;> exact absurd rfl h⟩
        · simp only [hle, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩

/-- `blackwell_dense_tma_epilogue_allowed` never panics. -/
@[step]
private theorem blackwell_dense_tma_epilogue_allowed_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (f : codegen.legalize.NvidiaIsaFamily)
    (a_tma b_tma : Bool) (splits : Std.U32) :
    codegen.gemm.plan.blackwell_dense_tma_epilogue_allowed req f a_tma b_tma splits ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.blackwell_dense_tma_epilogue_allowed
  have htail :
      (if req.accumulate = true then ok false
       else do
         let b2 ← codegen.gemm.plan.GemmOutputDType.is_block_quant req.output_dtype
         if b2 = true then ok false
         else do
           let b3 ← match req.scale_mode with
             | .None => ok false | .StepScales1x128 => ok true
             | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
             | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
           if b3 = true then ok false
           else if splits ≤ 1#u32 then ok true
           else match req.output_dtype with
             | .F32 => ok true | .Bf16 => ok false | .F16 => ok false
             | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false) ⦃ _ => True ⦄ := by
    cases req.accumulate
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨bq, _⟩
      cases bq
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        all_goals
          by_cases hsp : splits ≤ 1#u32
          · simp only [hsp, ↓reduceIte, WP.spec_ok]
          · simp only [hsp, ↓reduceIte]
            cases req.output_dtype <;> simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  cases req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  cases a_tma
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases b_tma
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]; exact htail
  · simp only [↓reduceIte]; exact htail

set_option maxHeartbeats 800000 in
/-- `blackwell_epilogue_smem_box` fits within `avail_smem` and is zero outside Blackwell `Dense`/`GroupedGmm`/`GroupedTgmm`. -/
@[step]
private theorem blackwell_epilogue_smem_box_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (f : codegen.legalize.NvidiaIsaFamily)
    (tile_m tile_n cta_group splits avail_smem : Std.U32) (allow_double : Bool) :
    codegen.gemm.plan.blackwell_epilogue_smem_box req f tile_m tile_n cta_group splits avail_smem allow_double ⦃ r =>
      r.2.2.val ≤ avail_smem.val ∧
      ((f ≠ .BlackwellTcgen05Tmem ∨
        (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm)) → r.2.2.val = 0) ⦄ := by
  have htry_64_32 (out_row_bytes seg_bytes : Std.U64) (ep_rows : Std.U32)
      (god : codegen.gemm.plan.GemmOutputDType) (want_double : Bool) :
      (do
        let b7 ← match god with
          | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
          | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
        if b7 = true then do
          let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
          if i4 > 0#u32 then ok (i4, i5, i6)
          else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
        else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double)
      ⦃ r => r.2.2.val ≤ avail_smem.val ⦄ := by
    have htry32 := blackwell_ep_try_row_spec out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
    have htry64 :
        (do
          let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
          if i4 > 0#u32 then ok (i4, i5, i6)
          else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double)
        ⦃ r => r.2.2.val ≤ avail_smem.val ⦄ := by
      apply WP.spec_bind (blackwell_ep_try_row_spec out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double)
      rintro ⟨i4, i5, i6⟩ h64
      dsimp only [uncurry] at h64 ⊢
      by_cases hgt : i4 > 0#u32
      · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact h64
      · simp only [hgt, ↓reduceIte]; exact htry32
    cases god <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte] <;> first | exact htry64 | exact htry32
  have hbody (gkk : codegen.gemm.plan.GemmKernelKind) (god : codegen.gemm.plan.GemmOutputDType)
      (local_m : Std.U32) (hcg0 : cta_group.val ≠ 0) :
      (do
        let layout_b ← codegen.gemm.plan.blackwell_is_layout_b .BlackwellTcgen05Tmem tile_m cta_group
        let ep_rows ← if layout_b = true then ok 128#u32 else ok local_m
        let is_tgmm ← codegen.gemm.plan.GemmKernelKind.is_tgmm gkk
        let is_gated ←
          if is_tgmm = true then ok false
          else codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
        let out_elem ← codegen.gemm.plan.GemmOutputDType.element_bytes god
        let out_n ←
          if is_tgmm = true then ok req.k
          else if is_gated = true then req.n / 2#u32 else ok req.n
        let i ← lift (UScalar.cast .U64 out_n)
        let i1 ← lift (UScalar.cast .U64 out_elem)
        let out_row_bytes ← i * i1
        if out_row_bytes < 32#u64 then ok (0#u32, 0#u32, 0#u32)
        else do
          let b4 ← core.num.U64.is_multiple_of out_row_bytes 16#u64
          if b4 = true then do
            let seg_n ←
              if is_gated = true then do let i2 ← tile_n / cta_group; i2 / 2#u32
              else if layout_b = true then tile_n / 2#u32
              else ok tile_n
            let i2 ← lift (UScalar.cast .U64 seg_n)
            let i3 ← lift (UScalar.cast .U64 out_elem)
            let seg_bytes ← i2 * i3
            if seg_bytes < 32#u64 then ok (0#u32, 0#u32, 0#u32)
            else do
              let b5 ← core.num.U64.is_multiple_of seg_bytes 32#u64
              if b5 = true then do
                let want_double ←
                  if allow_double = true then do
                    let b6 ← match req.scale_mode with
                      | .None => ok false | .StepScales1x128 => ok true
                      | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
                      | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
                    ok (¬ b6)
                  else ok false
                let b6 ← match god with
                  | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                  | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                if b6 = true then
                  if is_gated = true then do
                    let b7 ← match god with
                      | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                      | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                    if b7 = true then do
                      let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                      if i4 > 0#u32 then ok (i4, i5, i6)
                      else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                    else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                  else do
                    let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 128#u32 want_double
                    if i4 > 0#u32 then do
                      let b7 ← match god with
                        | .F32 => ok true | .Bf16 => ok false | .F16 => ok false
                        | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                      if b7 = true then ok (i4, i5, i6)
                      else if req.accumulate = true then ok (i4, i5, i6)
                      else if want_double = true then
                        if i5 = 2#u32 then ok (i4, i5, i6)
                        else if seg_bytes = 128#u64 then ok (i4, i5, i6)
                        else do
                          let b8 ← match god with
                            | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                            | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                          if b8 = true then do
                            let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                            if i7 > 0#u32 then ok (i7, i8, i9)
                            else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                          else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                      else do
                        let b8 ← match god with
                          | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                          | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                        if b8 = true then do
                          let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                          if i7 > 0#u32 then ok (i7, i8, i9)
                          else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                        else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                    else do
                      let b7 ← match god with
                        | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                        | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                      if b7 = true then do
                        let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                        if i7 > 0#u32 then ok (i7, i8, i9)
                        else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                      else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                else do
                  let b7 ← match god with
                    | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                    | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                  if b7 = true then do
                    let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                    if i4 > 0#u32 then ok (i4, i5, i6)
                    else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                  else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
              else ok (0#u32, 0#u32, 0#u32)
          else ok (0#u32, 0#u32, 0#u32)) ⦃ r => r.2.2.val ≤ avail_smem.val ⦄ := by
    step as ⟨layout_b, _⟩
    apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
    · cases layout_b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    intro ep_rows _
    step as ⟨is_tgmm, _⟩
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨_, _⟩
      · simp only [↓reduceIte, WP.spec_ok]
    intro is_gated _
    step as ⟨out_elem, hoe⟩
    apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
    · cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases is_gated
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step as ⟨_, _⟩
      · simp only [↓reduceIte, WP.spec_ok]
    intro out_n _
    simp only [lift, bind_ok]
    have hmul1 : (UScalar.cast .U64 out_n).val * (UScalar.cast .U64 out_elem).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 out_n).val ≤ U32.max := by scalar_tac
      have h2 : (UScalar.cast .U64 out_elem).val ≤ U32.max := by scalar_tac
      rw [U32.max_eq, U64.max_eq] at *
      have := Nat.mul_le_mul h1 h2; omega
    step as ⟨out_row_bytes, _⟩
    by_cases hlt32 : out_row_bytes < 32#u64
    · simp only [hlt32, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [hlt32, ↓reduceIte]
    step as ⟨bm16, _⟩
    cases bm16
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [↓reduceIte]
    apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
    · cases is_gated
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases layout_b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]; step as ⟨_, _⟩
      · simp only [↓reduceIte]; step as ⟨i2, _⟩; step as ⟨_, _⟩
    intro seg_n _
    have hmul2 : (UScalar.cast .U64 seg_n).val * (UScalar.cast .U64 out_elem).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 seg_n).val ≤ U32.max := by scalar_tac
      have h2 : (UScalar.cast .U64 out_elem).val ≤ U32.max := by scalar_tac
      rw [U32.max_eq, U64.max_eq] at *
      have := Nat.mul_le_mul h1 h2; omega
    step as ⟨seg_bytes, _⟩
    by_cases hs32 : seg_bytes < 32#u64
    · simp only [hs32, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [hs32, ↓reduceIte]
    step as ⟨bm32, _⟩
    cases bm32
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [↓reduceIte]
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases allow_double
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases req.scale_mode <;> simp only [bind_ok, WP.spec_ok]
    intro want_double _
    have h64_32 := htry_64_32 out_row_bytes seg_bytes ep_rows god want_double
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases god <;> simp only [WP.spec_ok]
    intro b6 _
    cases b6
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact h64_32
    · simp only [↓reduceIte]
      cases is_gated
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (blackwell_ep_try_row_spec out_row_bytes seg_bytes ep_rows avail_smem 128#u32 want_double)
        rintro ⟨i4, i5, i6⟩ h128
        dsimp only [uncurry] at h128 ⊢
        by_cases hgt : i4 > 0#u32
        · simp only [hgt, ↓reduceIte]
          apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
          · cases god <;> simp only [WP.spec_ok]
          intro b7 _
          cases b7
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases req.accumulate
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases want_double
              · simp only [Bool.false_eq_true, ↓reduceIte]; exact h64_32
              · simp only [↓reduceIte]
                by_cases hi5 : i5 = 2#u32
                · simp only [hi5, ↓reduceIte, WP.spec_ok]; exact h128
                · simp only [hi5, ↓reduceIte]
                  by_cases hsb : seg_bytes = 128#u64
                  · simp only [hsb, ↓reduceIte, WP.spec_ok]; exact h128
                  · simp only [hsb, ↓reduceIte]; exact h64_32
            · simp only [↓reduceIte, WP.spec_ok]; exact h128
          · simp only [↓reduceIte, WP.spec_ok]; exact h128
        · simp only [hgt, ↓reduceIte]; exact h64_32
      · simp only [↓reduceIte]; exact h64_32
  have hcg_arm (gkk : codegen.gemm.plan.GemmKernelKind) (god : codegen.gemm.plan.GemmOutputDType) :
      (if cta_group = 0#u32 then ok (0#u32, 0#u32, 0#u32)
       else do
         let local_m ← tile_m / cta_group
         if local_m != 64#u32 then
           if local_m != 128#u32 then ok (0#u32, 0#u32, 0#u32)
           else do
             let layout_b ← codegen.gemm.plan.blackwell_is_layout_b .BlackwellTcgen05Tmem tile_m cta_group
             let ep_rows ← if layout_b = true then ok 128#u32 else ok local_m
             let is_tgmm ← codegen.gemm.plan.GemmKernelKind.is_tgmm gkk
             let is_gated ←
               if is_tgmm = true then ok false
               else codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
             let out_elem ← codegen.gemm.plan.GemmOutputDType.element_bytes god
             let out_n ←
               if is_tgmm = true then ok req.k
               else if is_gated = true then req.n / 2#u32 else ok req.n
             let i ← lift (UScalar.cast .U64 out_n)
             let i1 ← lift (UScalar.cast .U64 out_elem)
             let out_row_bytes ← i * i1
             if out_row_bytes < 32#u64 then ok (0#u32, 0#u32, 0#u32)
             else do
               let b4 ← core.num.U64.is_multiple_of out_row_bytes 16#u64
               if b4 = true then do
                 let seg_n ←
                   if is_gated = true then do let i2 ← tile_n / cta_group; i2 / 2#u32
                   else if layout_b = true then tile_n / 2#u32
                   else ok tile_n
                 let i2 ← lift (UScalar.cast .U64 seg_n)
                 let i3 ← lift (UScalar.cast .U64 out_elem)
                 let seg_bytes ← i2 * i3
                 if seg_bytes < 32#u64 then ok (0#u32, 0#u32, 0#u32)
                 else do
                   let b5 ← core.num.U64.is_multiple_of seg_bytes 32#u64
                   if b5 = true then do
                     let want_double ←
                       if allow_double = true then do
                         let b6 ← match req.scale_mode with
                           | .None => ok false | .StepScales1x128 => ok true
                           | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
                           | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
                         ok (¬ b6)
                       else ok false
                     let b6 ← match god with
                       | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                       | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                     if b6 = true then
                       if is_gated = true then do
                         let b7 ← match god with
                           | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                           | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                         if b7 = true then do
                           let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                           if i4 > 0#u32 then ok (i4, i5, i6)
                           else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                         else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                       else do
                         let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 128#u32 want_double
                         if i4 > 0#u32 then do
                           let b7 ← match god with
                             | .F32 => ok true | .Bf16 => ok false | .F16 => ok false
                             | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                           if b7 = true then ok (i4, i5, i6)
                           else if req.accumulate = true then ok (i4, i5, i6)
                           else if want_double = true then
                             if i5 = 2#u32 then ok (i4, i5, i6)
                             else if seg_bytes = 128#u64 then ok (i4, i5, i6)
                             else do
                               let b8 ← match god with
                                 | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                                 | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                               if b8 = true then do
                                 let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                                 if i7 > 0#u32 then ok (i7, i8, i9)
                                 else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                               else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                           else do
                             let b8 ← match god with
                               | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                               | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                             if b8 = true then do
                               let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                               if i7 > 0#u32 then ok (i7, i8, i9)
                               else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                             else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                         else do
                           let b7 ← match god with
                             | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                             | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                           if b7 = true then do
                             let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                             if i7 > 0#u32 then ok (i7, i8, i9)
                             else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                           else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                     else do
                       let b7 ← match god with
                         | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                         | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                       if b7 = true then do
                         let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                         if i4 > 0#u32 then ok (i4, i5, i6)
                         else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                       else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                   else ok (0#u32, 0#u32, 0#u32)
               else ok (0#u32, 0#u32, 0#u32)
         else do
           let layout_b ← codegen.gemm.plan.blackwell_is_layout_b .BlackwellTcgen05Tmem tile_m cta_group
           let ep_rows ← if layout_b = true then ok 128#u32 else ok local_m
           let is_tgmm ← codegen.gemm.plan.GemmKernelKind.is_tgmm gkk
           let is_gated ←
             if is_tgmm = true then ok false
             else codegen.gemm.plan.GemmEpilogue.is_gated_packed req.epilogue
           let out_elem ← codegen.gemm.plan.GemmOutputDType.element_bytes god
           let out_n ←
             if is_tgmm = true then ok req.k
             else if is_gated = true then req.n / 2#u32 else ok req.n
           let i ← lift (UScalar.cast .U64 out_n)
           let i1 ← lift (UScalar.cast .U64 out_elem)
           let out_row_bytes ← i * i1
           if out_row_bytes < 32#u64 then ok (0#u32, 0#u32, 0#u32)
           else do
             let b4 ← core.num.U64.is_multiple_of out_row_bytes 16#u64
             if b4 = true then do
               let seg_n ←
                 if is_gated = true then do let i2 ← tile_n / cta_group; i2 / 2#u32
                 else if layout_b = true then tile_n / 2#u32
                 else ok tile_n
               let i2 ← lift (UScalar.cast .U64 seg_n)
               let i3 ← lift (UScalar.cast .U64 out_elem)
               let seg_bytes ← i2 * i3
               if seg_bytes < 32#u64 then ok (0#u32, 0#u32, 0#u32)
               else do
                 let b5 ← core.num.U64.is_multiple_of seg_bytes 32#u64
                 if b5 = true then do
                   let want_double ←
                     if allow_double = true then do
                       let b6 ← match req.scale_mode with
                         | .None => ok false | .StepScales1x128 => ok true
                         | .BlockScaledMxFp8 => ok false | .BlockScaledNvFp4 => ok false
                         | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok false
                       ok (¬ b6)
                     else ok false
                   let b6 ← match god with
                     | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                     | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                   if b6 = true then
                     if is_gated = true then do
                       let b7 ← match god with
                         | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                         | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                       if b7 = true then do
                         let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                         if i4 > 0#u32 then ok (i4, i5, i6)
                         else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                       else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                     else do
                       let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 128#u32 want_double
                       if i4 > 0#u32 then do
                         let b7 ← match god with
                           | .F32 => ok true | .Bf16 => ok false | .F16 => ok false
                           | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                         if b7 = true then ok (i4, i5, i6)
                         else if req.accumulate = true then ok (i4, i5, i6)
                         else if want_double = true then
                           if i5 = 2#u32 then ok (i4, i5, i6)
                           else if seg_bytes = 128#u64 then ok (i4, i5, i6)
                           else do
                             let b8 ← match god with
                               | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                               | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                             if b8 = true then do
                               let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                               if i7 > 0#u32 then ok (i7, i8, i9)
                               else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                             else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                         else do
                           let b8 ← match god with
                             | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                             | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                           if b8 = true then do
                             let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                             if i7 > 0#u32 then ok (i7, i8, i9)
                             else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                           else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                       else do
                         let b7 ← match god with
                           | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                           | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                         if b7 = true then do
                           let (i7, i8, i9) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                           if i7 > 0#u32 then ok (i7, i8, i9)
                           else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                         else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                   else do
                     let b7 ← match god with
                       | .F32 => ok true | .Bf16 => ok true | .F16 => ok true
                       | .F8E4M3 => ok false | .MxFp8 => ok false | .NvFp4 => ok false
                     if b7 = true then do
                       let (i4, i5, i6) ← codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 64#u32 want_double
                       if i4 > 0#u32 then ok (i4, i5, i6)
                       else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                     else codegen.gemm.plan.blackwell_ep_try_row out_row_bytes seg_bytes ep_rows avail_smem 32#u32 want_double
                 else ok (0#u32, 0#u32, 0#u32)
             else ok (0#u32, 0#u32, 0#u32)) ⦃ r => r.2.2.val ≤ avail_smem.val ⦄ := by
    by_cases hcg : cta_group = 0#u32
    · simp only [hcg, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [hcg, ↓reduceIte]
    have hcg0 : cta_group.val ≠ 0 := by scalar_tac
    step as ⟨local_m, _⟩
    cases (local_m != 64#u32)
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact hbody gkk god local_m hcg0
    · simp only [↓reduceIte]
      cases (local_m != 128#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hbody gkk god local_m hcg0
      · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  unfold codegen.gemm.plan.blackwell_epilogue_smem_box
  cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals try exact ⟨Nat.zero_le _, fun _ => rfl⟩
  apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmKernelKind × Bool) =>
      p.2 = true → req.kind = .Dense ∨ req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm)
  · cases req.kind <;> simp [WP.spec_ok]
  rintro ⟨gkk, b1⟩ hb1
  dsimp only [uncurry] at hb1 ⊢
  cases b1
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
  simp only [↓reduceIte]
  have hkind_ok := hb1 rfl
  have hvac : ∀ r : Std.U32 × Std.U32 × Std.U32, r.2.2.val ≤ avail_smem.val →
      r.2.2.val ≤ avail_smem.val ∧
      ((codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem ≠ .BlackwellTcgen05Tmem ∨
        (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm)) → r.2.2.val = 0) :=
    fun r hr => ⟨hr, fun h => by
      rcases h with h | ⟨h1, h2, h3⟩
      · exact absurd rfl h
      · rcases hkind_ok with hk | hk | hk <;> [exact absurd hk h1; exact absurd hk h2; exact absurd hk h3]⟩
  apply WP.spec_bind (Pₘ := fun (_ : codegen.gemm.plan.GemmOutputDType × Bool) => True)
  · cases req.output_dtype <;> simp only [WP.spec_ok]
  rintro ⟨god, b2⟩ _
  dsimp only [uncurry]
  cases b2
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
  simp only [↓reduceIte]
  by_cases hsp : splits > 1#u32
  · simp only [hsp, ↓reduceIte]
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases god <;> simp only [WP.spec_ok]
    intro b3 _
    cases b3
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨Nat.zero_le _, fun _ => rfl⟩
    · simp only [↓reduceIte]
      exact WP.spec_mono (hcg_arm gkk god) hvac
  · simp only [hsp, ↓reduceIte]
    exact WP.spec_mono (hcg_arm gkk god) hvac

@[step]
private theorem blackwell_tiled_epilogue_smem_override_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (tile : Std.U32 × Std.U32 × Std.U32 × Std.U32)
    (loaded : Bool × Bool × Bool) (avail : Std.U32) :
    codegen.gemm.plan.blackwell_tiled_epilogue_smem_override req exec_family tile loaded avail ⦃ b =>
      b.val ≤ avail.val ⦄ := by
  rcases tile with ⟨tile_m, tile_n, cta_group, splits⟩
  rcases loaded with ⟨a_tma, b_tma, raw_elements_both⟩
  unfold codegen.gemm.plan.blackwell_tiled_epilogue_smem_override
  step as ⟨b⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  cases (cta_group != 2#u32)
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases (tile_m != 256#u32)
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases raw_elements_both
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  by_cases hsp : splits > 1#u32
  · simp only [hsp, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [hsp, ↓reduceIte]
  cases req.accumulate
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases req.accurate
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases req.uses_pdl
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases req.uses_clc
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.epilogue <;> simp only [WP.spec_ok]
  intro b1 _
  cases b1
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.scale_mode <;> simp only [WP.spec_ok]
  intro b2 _
  cases b2
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.dtype <;> simp only [WP.spec_ok]
  intro b3 _
  cases b3
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.output_dtype <;> simp only [WP.spec_ok]
  intro b4 _
  cases b4
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  simp only [↓reduceIte]
  by_cases h128 : tile_n ≥ 128#u32
  · simp only [h128, ↓reduceIte]
    step as ⟨b5, _⟩
    cases b5
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    · simp only [↓reduceIte]
      by_cases ha : avail ≥ 24576#u32
      · simp only [ha, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [ha, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
  · simp only [h128, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _

private theorem u32_saturating_sub_val (x y : Std.U32) :
    (core.num.U32.saturating_sub x y).val = x.val - y.val := by
  simp only [core.num.U32.saturating_sub, UScalar.saturating_sub, UScalar.val, BitVec.toNat_ofNat]
  have hx : x.bv.toNat < 2 ^ 32 := x.bv.isLt
  exact Nat.mod_eq_of_lt (by omega)

/-- Combined Blackwell `tcgen05` epilogue box + GMM prefix-sum SMEM reservation fits within `slack`
and is zero outside Blackwell `Dense`/`GroupedGmm`/`GroupedTgmm`. -/
@[step]
private theorem blackwell_epilogue_and_prefix_smem_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (f : codegen.legalize.NvidiaIsaFamily)
    (tile_m tile_n cta_group splits : Std.U32) (a_tma b_tma : Bool) (slack : Std.U32) :
    codegen.gemm.plan.blackwell_epilogue_and_prefix_smem
      req f tile_m tile_n cta_group splits a_tma b_tma slack ⦃ b =>
      b.val ≤ slack.val ∧
      ((f ≠ .BlackwellTcgen05Tmem ∨
        (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm)) →
        b.val = 0) ⦄ := by
  unfold codegen.gemm.plan.blackwell_epilogue_and_prefix_smem
  apply WP.spec_bind (blackwell_dense_tma_epilogue_allowed_spec req f a_tma b_tma splits)
  intro allow_double _
  apply WP.spec_bind (blackwell_epilogue_smem_box_spec req f tile_m tile_n cta_group splits slack allow_double)
  rintro ⟨_, _, bw_ep⟩ ⟨hbw_le, hbw_zero⟩
  dsimp only at hbw_le hbw_zero ⊢
  simp only [lift, bind_ok]
  have hrem_eq : (core.num.U32.saturating_sub slack bw_ep).val = slack.val - bw_ep.val :=
    u32_saturating_sub_val slack bw_ep
  apply WP.spec_bind (blackwell_gmm_prefix_smem_bytes_spec req f (core.num.U32.saturating_sub slack bw_ep))
  intro bw_pfx ⟨hpfx_le, hpfx_zero⟩
  have hadd_fit : bw_ep.val + bw_pfx.val ≤ U32.max := by
    have : slack.val ≤ U32.max := by scalar_tac
    omega
  step as ⟨tot, htot⟩
  refine ⟨by omega, fun h => ?_⟩
  have hb0 : bw_ep.val = 0 := hbw_zero h
  have hp0 : bw_pfx.val = 0 := hpfx_zero (h.elim Or.inl (fun hk => Or.inr hk.2.1))
  omega

/-- Whether a raw operand is stored in bit-packed groups (`RawOperand::Packed`), pinning `K` in the ABI. -/
private def isPackedRaw (raw : codegen.gemm.plan.RawOperand) : Prop :=
  match raw with
  | .Elements _ => False
  | .Packed _ _ => True

private def isDenseKind : codegen.gemm.plan.GemmKernelKind → Bool
  | .Dense => true
  | _ => false

/-- Maximum stages a per-tile-resetting ring can occupy for pinned depth `k`, tile `tile_k`,
and K splits `splits` (with `div = splits` on Dense Split-K, else `1`):
`max 1 (ceil(ceil(k / tile_k) / div))`. -/
private def pinnedRingKCapNat (k tile_k splits : ℕ) (is_dense : Bool) : ℕ :=
  let kt := (k + tile_k - 1) / tile_k
  let div := if is_dense = true ∧ splits > 1 then splits else 1
  max 1 ((kt + div - 1) / div)

private theorem ceil_div_step_spec (num den q r : Std.U32)
    (hden : den.val > 0) (hq : q.val = num.val / den.val) (hr : r.val = num.val % den.val) :
    (if r > 0#u32 then q + 1#u32 else ok q) ⦃ res =>
      res.val = (num.val + den.val - 1) / den.val ⦄ := by
  have hdiv_mod : den.val * (num.val / den.val) + num.val % den.val = num.val :=
    Nat.div_add_mod num.val den.val
  have hmod_lt : num.val % den.val < den.val := Nat.mod_lt num.val hden
  by_cases hr_pos : r > 0#u32
  · simp only [hr_pos, ↓reduceIte]
    have hr_gt : 0 < num.val % den.val := by scalar_tac
    have hden_ge2 : 2 ≤ den.val := by omega
    have hq_fit : q.val + 1 ≤ U32.max := by
      have hnu : num.val ≤ U32.max := by scalar_tac
      have h2 : 2 * q.val ≤ den.val * (num.val / den.val) := by
        rw [← hq]; exact Nat.mul_le_mul_right q.val hden_ge2
      rw [U32.max_eq] at hnu ⊢
      omega
    step as ⟨res, hres_eq⟩
    have hmul : q.val * den.val = den.val * (num.val / den.val) := by
      rw [hq, Nat.mul_comm]
    have hceil : (num.val + den.val - 1) / den.val = q.val + 1 := by
      apply Nat.div_eq_of_lt_le
      · rw [Nat.add_mul, Nat.one_mul]; omega
      · rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]; omega
    omega
  · simp only [hr_pos, ↓reduceIte, WP.spec_ok]
    have hr0 : num.val % den.val = 0 := by scalar_tac
    by_cases h0 : num.val = 0
    · have hq0 : q.val = 0 := by rw [hq, h0]; simp
      have hceil0 : (num.val + den.val - 1) / den.val = 0 := by
        rw [h0]; exact Nat.div_eq_of_lt (by omega)
      omega
    · have hmul : q.val * den.val = num.val := by
        rw [hq, Nat.mul_comm]; omega
      have hceil : (num.val + den.val - 1) / den.val = q.val := by
        apply Nat.div_eq_of_lt_le
        · omega
        · rw [Nat.add_mul, Nat.one_mul]; omega
      omega

@[step]
private theorem is_packed_raw_spec (raw : codegen.gemm.plan.RawOperand) :
    codegen.gemm.plan.is_packed_raw raw ⦃ b => b = true ↔ isPackedRaw raw ⦄ := by
  unfold codegen.gemm.plan.is_packed_raw isPackedRaw
  cases raw <;> simp [WP.spec_ok]

@[step]
private theorem gemm_uses_mbarrier_spec (f : codegen.legalize.NvidiaIsaFamily)
    (loaded : codegen.gemm.plan.GemmRows) :
    codegen.gemm.plan.gemm_uses_mbarrier f loaded ⦃ b =>
      b = false ↔
        (f = .AmpereAdaMmaSync ∨
          (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) ⦄ := by
  unfold codegen.gemm.plan.gemm_uses_mbarrier
  cases f <;> cases loaded.a_tma <;> cases loaded.b_tma <;> simp [bind_ok, WP.spec_ok]

@[step]
private theorem pinned_ring_k_cap_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (streams_across_tiles : Bool) (loaded : codegen.gemm.plan.GemmRows)
    (tile_k splits : Std.U32) :
    codegen.gemm.plan.pinned_ring_k_cap req streams_across_tiles loaded tile_k splits ⦃ cap =>
      (tile_k.val > 0 → streams_across_tiles = false →
        (isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) →
        req.kind ≠ .GroupedTgmm →
        cap.val = pinnedRingKCapNat req.k.val tile_k.val splits.val (isDenseKind req.kind)) ∧
      (¬(tile_k.val > 0 ∧ streams_across_tiles = false ∧
         (isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) ∧ req.kind ≠ .GroupedTgmm) →
        cap.val = 0) ⦄ := by
  unfold codegen.gemm.plan.pinned_ring_k_cap pinnedRingKCapNat
  by_cases htk : tile_k = 0#u32
  · simp only [htk, ↓reduceIte, WP.spec_ok]
    exact ⟨fun h _ _ _ => by scalar_tac, fun _ => rfl⟩
  · simp only [htk, ↓reduceIte]
    have htk_pos : tile_k.val > 0 := by
      have hne : tile_k.val ≠ 0 := fun h => htk (by scalar_tac)
      omega
    cases streams_across_tiles
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨b, hb_iff⟩
      have hpin :
          (if b = true then ok true else codegen.gemm.plan.is_packed_raw loaded.b_raw) ⦃ kp =>
            kp = true ↔ (isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) ⦄ := by
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          apply WP.spec_mono (is_packed_raw_spec loaded.b_raw)
          intro b2 hb2
          have hna : ¬isPackedRaw loaded.a_raw := fun ha => by have := hb_iff.mpr ha; simp at this
          simpa [hna] using hb2
        · simp only [↓reduceIte, WP.spec_ok]
          exact ⟨fun _ => Or.inl (hb_iff.mp rfl), fun _ => trivial⟩
      apply WP.spec_bind hpin
      intro k_pinned hpin_iff
      cases k_pinned
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        have hnp : ¬(isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) := fun h => by
          have := hpin_iff.mpr h; simp at this
        exact ⟨fun _ h _ => absurd h hnp, fun _ => rfl⟩
      · simp only [↓reduceIte]
        have hp_ok : isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw := hpin_iff.mp rfl
        step as ⟨is_tgmm, htgmm_iff⟩
        cases is_tgmm
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hntgmm : req.kind ≠ .GroupedTgmm := fun h => by
            have := htgmm_iff.mpr h; simp at this
          have htk_ne : tile_k.val ≠ 0 := by omega
          step as ⟨q, hq⟩
          step as ⟨r, hr⟩
          apply WP.spec_bind (ceil_div_step_spec req.k tile_k q r htk_pos hq hr)
          intro kt hkt_val
          apply WP.spec_bind (Pₘ := fun (b2 : Bool) => b2 = isDenseKind req.kind)
          · cases req.kind <;> simp [isDenseKind, WP.spec_ok]
          intro b2 hb2
          have hdiv :
              (if b2 = true then if splits > 1#u32 then ok splits else ok 1#u32 else ok 1#u32) ⦃ d =>
                d.val > 0 ∧
                d.val = if isDenseKind req.kind = true ∧ splits.val > 1 then splits.val else 1 ⦄ := by
            rw [hb2]
            cases hd : isDenseKind req.kind
            · simp [WP.spec_ok]
            · simp only [↓reduceIte]
              by_cases hs : splits > 1#u32
              · simp only [hs, ↓reduceIte, WP.spec_ok]
                have hgt : splits.val > 1 := by scalar_tac
                exact ⟨by omega, by simp [hgt]⟩
              · simp only [hs, ↓reduceIte, WP.spec_ok]
                have hle : ¬splits.val > 1 := by scalar_tac
                exact ⟨by decide, by simp [hle]⟩
          apply WP.spec_bind hdiv
          intro div ⟨hdiv_pos, hdiv_eq⟩
          have hdiv_ne : div.val ≠ 0 := by omega
          step as ⟨sq, hsq⟩
          step as ⟨sr, hsr⟩
          apply WP.spec_bind (ceil_div_step_spec kt div sq sr hdiv_pos hsq hsr)
          intro steps hsteps_val
          have hcond :
              tile_k.val > 0 ∧
              (isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) ∧ req.kind ≠ .GroupedTgmm :=
            ⟨htk_pos, hp_ok, hntgmm⟩
          have hsteps_nat :
              steps.val =
                (((req.k.val + tile_k.val - 1) / tile_k.val) +
                 (if isDenseKind req.kind = true ∧ splits.val > 1 then splits.val else 1) - 1) /
                (if isDenseKind req.kind = true ∧ splits.val > 1 then splits.val else 1) := by
            rw [hsteps_val, hkt_val, hdiv_eq]
          by_cases hs0 : steps = 0#u32
          · simp only [hs0, ↓reduceIte, WP.spec_ok]
            have : steps.val = 0 := by scalar_tac
            exact ⟨fun _ _ _ => by simp [← hsteps_nat, this], fun hn => absurd hcond hn⟩
          · simp only [hs0, ↓reduceIte, WP.spec_ok]
            have : steps.val ≥ 1 := by
              have : steps.val ≠ 0 := fun h => hs0 (by scalar_tac)
              omega
            exact ⟨fun _ _ _ => by omega, fun hn => absurd hcond hn⟩
        · simp only [↓reduceIte, WP.spec_ok]
          have htg : req.kind = .GroupedTgmm := htgmm_iff.mp rfl
          exact ⟨fun _ _ hne => absurd htg hne, fun _ => rfl⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨(fun _ h _ _ => by cases h), fun _ => rfl⟩

/-- Available SMEM beyond a `min_stages`-stage ring (`epilogue_min_ring_avail`), bounded by
`max_smem_bytes` and leaving at least 1024 B headroom whenever positive. -/
@[step]
private theorem epilogue_min_ring_avail_spec
    (max_smem_bytes raw_stage min_stages : Std.U32) :
    codegen.gemm.plan.epilogue_min_ring_avail max_smem_bytes raw_stage min_stages ⦃ av =>
      av.val ≤ max_smem_bytes.val ∧ (av.val > 0 → av.val + 1024 ≤ U32.max) ⦄ := by
  unfold codegen.gemm.plan.epilogue_min_ring_avail
  apply WP.spec_bind (checked_align_up_spec raw_stage 1024#u32)
  intro o _
  cases o with
  | none => simp only [WP.spec_ok]; exact ⟨Nat.zero_le _, fun h => absurd h (by decide)⟩
  | some stride =>
    by_cases hs0 : stride > 0#u32
    · simp only [hs0, ↓reduceIte, lift, bind_ok]
      have hfinish (min_ring : Std.U32) (hmr_lb : 1024 ≤ min_ring.val ∨ min_ring = max_smem_bytes) :
          (if max_smem_bytes > min_ring then max_smem_bytes - min_ring else ok 0#u32) ⦃ av =>
            av.val ≤ max_smem_bytes.val ∧ (av.val > 0 → av.val + 1024 ≤ U32.max) ⦄ := by
        by_cases hgt : max_smem_bytes > min_ring
        · rw [ite_eq_left hgt]
          have hsub : min_ring.val ≤ max_smem_bytes.val := by scalar_tac
          apply WP.spec_mono (U32.sub_spec hsub)
          intro av hav
          have hne : min_ring ≠ max_smem_bytes := by
            intro heq; subst heq; scalar_tac
          have h1024 : 1024 ≤ min_ring.val := hmr_lb.resolve_right hne
          have hmax_u32 : max_smem_bytes.val ≤ U32.max := by scalar_tac
          exact ⟨by omega, fun _ => by omega⟩
        · rw [ite_eq_right hgt, WP.spec_ok]
          exact ⟨Nat.zero_le _, fun h => absurd h (by decide)⟩
      cases hm1 : U32.checked_mul stride min_stages with
      | none => simp only [bind_ok]; exact hfinish max_smem_bytes (Or.inr rfl)
      | some v =>
        dsimp only
        cases hm2 : U32.checked_add v 1024#u32 with
        | none => simp only [bind_ok]; exact hfinish max_smem_bytes (Or.inr rfl)
        | some t =>
          simp only [bind_ok]
          have ht := u32_checked_add_some_gemm hm2
          have h1024 : (1024#u32).val = 1024 := rfl
          exact hfinish t (Or.inl (by omega))
    · simp only [hs0, ↓reduceIte, WP.spec_ok]
      exact ⟨Nat.zero_le _, fun h => absurd h (by decide)⟩

/-- `gemm_ring` never panics and certifies the stage budget's ring: `stages ∈ [1, min(32, max_stages)]`
(`≥ 2` when auto-derived), a 1024-byte-aligned positive stride, and exact
`total = stride * stages + gemmStageTrailerNat stages ≤ max_smem_bytes`. -/
@[step]
private theorem gemm_ring_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cta_group cluster_ctas warpgroups : Std.U32) (persistent : Bool)
    (loaded : codegen.gemm.plan.GemmRows) (extra splits requested_stages max_stages : Std.U32)
    (hcg : 0 < cta_group.val) (hcl : 0 < cluster_ctas.val) :
    codegen.gemm.plan.gemm_ring req f facts tile_m tile_n tile_k cta_group cluster_ctas warpgroups persistent loaded extra splits requested_stages max_stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        1 ≤ res.1.val ∧ res.1.val ≤ 32 ∧ res.1.val ≤ max_stages.val ∧
        res.2.1.val > 0 ∧ res.2.1.val % 1024 = 0 ∧
        res.2.2.val = res.2.1.val * res.1.val + gemmStageTrailerNat res.1.val ∧ res.2.2.val ≤ facts.max_smem_bytes.val ∧
        (requested_stages.val = 0 → 2 ≤ res.1.val) ∧ (requested_stages.val > 0 → res.1 = requested_stages) ⦄ := by
  unfold codegen.gemm.plan.gemm_ring
  step as ⟨r⟩
  cases r with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok raw =>
    simp only [try_branch_ok, bind_ok]
    refine WP.spec_bind (Pₘ := fun bud : Std.U32 => bud.val ≤ facts.max_smem_bytes.val) ?_ (fun budget hbud_le => ?_)
    · by_cases hr0 : requested_stages = 0#u32
      · have hring_deduct (ep_bytes : Std.U32)
            (hfit : ep_bytes.val > 0 → ep_bytes.val + 1024 ≤ U32.max ∧ ep_bytes.val ≤ facts.max_smem_bytes.val) :
            (if ep_bytes > 0#u32 then do
              let i ← ep_bytes + 1024#u32
              if facts.max_smem_bytes > i then facts.max_smem_bytes - ep_bytes
              else ok facts.max_smem_bytes
            else ok facts.max_smem_bytes) ⦃ bud => bud.val ≤ facts.max_smem_bytes.val ⦄ := by
          by_cases he0 : ep_bytes > 0#u32
          · simp only [he0, ↓reduceIte]
            have ⟨hadd_fit, hep_le⟩ := hfit (by scalar_tac)
            step as ⟨i, hi⟩
            by_cases hgt : facts.max_smem_bytes > i
            · simp only [hgt, ↓reduceIte]
              apply WP.spec_mono (U32.sub_spec hep_le)
              intro red hred; omega
            · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact le_refl _
          · simp only [he0, ↓reduceIte, WP.spec_ok]; exact le_refl _
        have hring_hop (ep : Std.U32 → Result Std.U32)
            (hep : ∀ avail : Std.U32, ep avail ⦃ b => b.val ≤ avail.val ⦄) :
            (do
              let avail ← codegen.gemm.plan.epilogue_min_ring_avail facts.max_smem_bytes raw 4#u32
              let ep_bytes ←
                if avail = 0#u32 then ok 0#u32
                else ep avail
              if ep_bytes > 0#u32 then do
                let i ← ep_bytes + 1024#u32
                if facts.max_smem_bytes > i then facts.max_smem_bytes - ep_bytes
                else ok facts.max_smem_bytes
              else ok facts.max_smem_bytes) ⦃ bud => bud.val ≤ facts.max_smem_bytes.val ⦄ := by
          apply WP.spec_bind (epilogue_min_ring_avail_spec facts.max_smem_bytes raw 4#u32)
          intro avail ⟨hav_le, hav_fit⟩
          apply WP.spec_bind (Pₘ := fun ep_bytes : Std.U32 =>
            ep_bytes.val > 0 → ep_bytes.val + 1024 ≤ U32.max ∧ ep_bytes.val ≤ facts.max_smem_bytes.val)
          · by_cases ha0 : avail = 0#u32
            · simp only [ha0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
            · simp only [ha0, ↓reduceIte]
              have hapos : avail.val > 0 := by scalar_tac
              have h1 := hav_fit hapos
              exact WP.spec_mono (hep avail) (fun _ h _ => ⟨by omega, by omega⟩)
          intro ep_bytes hfit
          exact hring_deduct ep_bytes hfit
        have hbw_tiled_ov (gkk : codegen.gemm.plan.GemmKernelKind)
            (raw_both : Bool) (avail : Std.U32) :
            codegen.gemm.plan.blackwell_tiled_epilogue_smem_override
              { req with kind := gkk } .BlackwellTcgen05Tmem
              (tile_m, tile_n, cta_group, splits) (loaded.a_tma, loaded.b_tma, raw_both) avail ⦃ b =>
              b.val ≤ avail.val ⦄ :=
          blackwell_tiled_epilogue_smem_override_spec
            { req with kind := gkk } .BlackwellTcgen05Tmem
            (tile_m, tile_n, cta_group, splits) (loaded.a_tma, loaded.b_tma, raw_both) avail
        have hbw_ep (gkk : codegen.gemm.plan.GemmKernelKind) (ld : codegen.gemm.plan.GemmRows) (avail : Std.U32) :
            codegen.gemm.plan.blackwell_epilogue_and_prefix_smem
              { req with kind := gkk } .BlackwellTcgen05Tmem tile_m tile_n cta_group splits
              ld.a_tma ld.b_tma avail ⦃ b => b.val ≤ avail.val ⦄ :=
          WP.spec_mono
            (blackwell_epilogue_and_prefix_smem_spec { req with kind := gkk } .BlackwellTcgen05Tmem
              tile_m tile_n cta_group splits ld.a_tma ld.b_tma avail)
            (fun _ h => h.1)
        have hring_bw (gkk : codegen.gemm.plan.GemmKernelKind) :
            (do
              let avail ← codegen.gemm.plan.epilogue_min_ring_avail facts.max_smem_bytes raw 4#u32
              let ep_bytes ←
                do
                  let (loaded1, ep4) ←
                    if avail = 0#u32 then ok (loaded, 0#u32)
                    else do
                      let (ro, b4) ←
                        match loaded.a_raw with
                        | .Elements _ => ok (loaded.a_raw, true)
                        | .Packed _ _ => ok (loaded.a_raw, false)
                      let (ro1, raw_both) ←
                        if b4 = true then
                          match loaded.b_raw with
                          | .Elements _ => ok (loaded.b_raw, true)
                          | .Packed _ _ => ok (loaded.b_raw, false)
                        else ok (loaded.b_raw, false)
                      let tiled_ep ←
                        codegen.gemm.plan.blackwell_tiled_epilogue_smem_override
                          { req with kind := gkk } .BlackwellTcgen05Tmem
                          (tile_m, tile_n, cta_group, splits) (loaded.a_tma, loaded.b_tma, raw_both) avail
                      let i ←
                        if tiled_ep > 0#u32 then ok tiled_ep
                        else
                          codegen.gemm.plan.blackwell_epilogue_and_prefix_smem
                            { req with kind := gkk } .BlackwellTcgen05Tmem
                            tile_m tile_n cta_group splits loaded.a_tma loaded.b_tma avail
                      ok ({ loaded with a_raw := ro, b_raw := ro1 }, i)
                  if ep4 > 0#u32 then ok ep4
                  else do
                    let avail3 ← codegen.gemm.plan.epilogue_min_ring_avail facts.max_smem_bytes raw 3#u32
                    if avail3 = 0#u32 then ok 0#u32
                    else
                      codegen.gemm.plan.blackwell_epilogue_and_prefix_smem
                        { req with kind := gkk } .BlackwellTcgen05Tmem
                        tile_m tile_n cta_group splits loaded1.a_tma loaded1.b_tma avail3
              if ep_bytes > 0#u32 then do
                let i ← ep_bytes + 1024#u32
                if facts.max_smem_bytes > i then facts.max_smem_bytes - ep_bytes
                else ok facts.max_smem_bytes
              else ok facts.max_smem_bytes) ⦃ bud => bud.val ≤ facts.max_smem_bytes.val ⦄ := by
          apply WP.spec_bind (epilogue_min_ring_avail_spec facts.max_smem_bytes raw 4#u32)
          intro avail ⟨hav_le, hav_fit⟩
          apply WP.spec_bind (Pₘ := fun ep_bytes : Std.U32 =>
            ep_bytes.val > 0 → ep_bytes.val + 1024 ≤ U32.max ∧ ep_bytes.val ≤ facts.max_smem_bytes.val)
          · apply WP.spec_bind (Pₘ := fun p : codegen.gemm.plan.GemmRows × Std.U32 =>
              p.2.val > 0 → p.2.val + 1024 ≤ U32.max ∧ p.2.val ≤ facts.max_smem_bytes.val)
            · by_cases ha0 : avail = 0#u32
              · simp only [ha0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
              · simp only [ha0, ↓reduceIte]
                have hapos : avail.val > 0 := by scalar_tac
                have h1 := hav_fit hapos
                have hro :
                    (match loaded.a_raw with
                     | .Elements _ => ok (loaded.a_raw, true)
                     | .Packed _ _ => ok (loaded.a_raw, false)) ⦃ _ => True ⦄ := by
                  cases loaded.a_raw <;> simp only [WP.spec_ok]
                apply WP.spec_bind hro
                rintro ⟨ro, b4⟩ _
                have hro1 :
                    (if b4 = true then
                       match loaded.b_raw with
                       | .Elements _ => ok (loaded.b_raw, true)
                       | .Packed _ _ => ok (loaded.b_raw, false)
                     else ok (loaded.b_raw, false)) ⦃ _ => True ⦄ := by
                  cases b4
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [↓reduceIte]; cases loaded.b_raw <;> simp only [WP.spec_ok]
                apply WP.spec_bind hro1
                rintro ⟨ro1, raw_both⟩ _
                apply WP.spec_bind (hbw_tiled_ov gkk raw_both avail)
                intro tiled_ep htiled_le
                apply WP.spec_bind (Pₘ := fun i : Std.U32 => i.val ≤ avail.val)
                · by_cases ht0 : tiled_ep > 0#u32
                  · simp only [ht0, ↓reduceIte, WP.spec_ok]; exact htiled_le
                  · simp only [ht0, ↓reduceIte]; exact hbw_ep gkk loaded avail
                intro i hi
                simp only [WP.spec_ok]; intro _; exact ⟨by omega, by omega⟩
            rintro ⟨loaded1, ep4⟩ hfit4
            dsimp only at hfit4
            change (if ep4 > 0#u32 then _ else _) ⦃ _ ⦄
            by_cases he4 : ep4 > 0#u32
            · simp only [he4, ↓reduceIte, WP.spec_ok]; exact hfit4
            · simp only [he4, ↓reduceIte]
              apply WP.spec_bind (epilogue_min_ring_avail_spec facts.max_smem_bytes raw 3#u32)
              intro avail3 ⟨hav3_le, hav3_fit⟩
              by_cases ha3 : avail3 = 0#u32
              · simp only [ha3, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
              · simp only [ha3, ↓reduceIte]
                have ha3pos : avail3.val > 0 := by scalar_tac
                have h3 := hav3_fit ha3pos
                exact WP.spec_mono (hbw_ep gkk loaded1 avail3) (fun _ h _ => ⟨by omega, by omega⟩)
          intro ep_bytes hfit
          exact hring_deduct ep_bytes hfit
        have hamp_inner :
            (if loaded.a_tma = true then ok facts.max_smem_bytes
             else if warpgroups ≥ 2#u32 then do
               let i ← lift (UScalar.cast .U64 tile_m)
               let i1 ← lift (UScalar.cast .U64 tile_n)
               let i2 ← core.num.U64.saturating_mul i i1
               let i3 ← 128#u64 * 128#u64
               if i2 ≤ i3 then do
                 let half ← facts.smem_per_sm / 2#u32
                 let o ← codegen.ir.checked_align_up raw 1024#u32
                 match o with
                 | none => ok facts.max_smem_bytes
                 | some stride =>
                   if stride > 0#u32 then do
                     let o1 ← lift (U32.checked_mul stride 3#u32)
                     let min3 ← match o1 with
                       | none => ok core.num.U32.MAX
                       | some v => ok (core.num.U32.saturating_add v 1024#u32)
                     if min3 ≤ half then
                       if half ≤ facts.max_smem_bytes then ok half else ok facts.max_smem_bytes
                     else ok facts.max_smem_bytes
                   else ok facts.max_smem_bytes
               else ok facts.max_smem_bytes
             else ok facts.max_smem_bytes) ⦃ bud => bud.val ≤ facts.max_smem_bytes.val ⦄ := by
          cases loaded.a_tma
          · simp only [Bool.false_eq_true, ↓reduceIte]
            by_cases hwg2 : warpgroups ≥ 2#u32
            · simp only [hwg2, ↓reduceIte, lift, bind_ok]
              step as ⟨i2, _⟩; step as ⟨i3, _⟩
              by_cases hle : i2 ≤ i3
              · simp only [hle, ↓reduceIte]
                step as ⟨half, _⟩
                apply WP.spec_bind (checked_align_up_spec raw 1024#u32)
                intro o _
                cases o with
                | none => simp only [WP.spec_ok]; exact le_refl _
                | some stride =>
                  by_cases hs0 : stride > 0#u32
                  · simp only [hs0, ↓reduceIte]
                    cases U32.checked_mul stride 3#u32 <;> dsimp only <;> simp only [bind_ok]
                    all_goals
                      split_ifs with h1 h2
                      · simp only [WP.spec_ok]; scalar_tac
                      · simp only [WP.spec_ok]; exact le_refl _
                      · simp only [WP.spec_ok]; exact le_refl _
                  · simp only [hs0, ↓reduceIte, WP.spec_ok]; exact le_refl _
              · simp only [hle, ↓reduceIte, WP.spec_ok]; exact le_refl _
            · simp only [hwg2, ↓reduceIte, WP.spec_ok]; exact le_refl _
          · simp only [↓reduceIte, WP.spec_ok]; exact le_refl _
        have hhop_ep (gkk : codegen.gemm.plan.GemmKernelKind) (avail : Std.U32) :
            (do
              let b4 ← if loaded.a_tma = true then ok true else ok loaded.b_tma
              let t ← codegen.gemm.plan.hopper_epilogue_tma_box
                { req with kind := gkk } .HopperWgmmaTma warpgroups tile_n avail b4 persistent
              if t.1 > 0#u32 then ok t.2.2 else ok 0#u32) ⦃ b => b.val ≤ avail.val ⦄ := by
          have hb4 : (if loaded.a_tma = true then ok true else ok loaded.b_tma) ⦃ _ => True ⦄ := by
            cases loaded.a_tma
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
          apply WP.spec_bind hb4
          intro b4 _
          apply WP.spec_bind (hopper_epilogue_tma_box_spec { req with kind := gkk } .HopperWgmmaTma warpgroups tile_n avail b4 persistent)
          rintro ⟨atom, _, bytes⟩ ⟨hep_le, _⟩
          by_cases ha0 : atom > 0#u32
          · simp only [ha0, ↓reduceIte, WP.spec_ok]; exact hep_le
          · simp only [ha0, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
        cases f
        · rw [ite_eq_left hr0]; simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
          cases req.kind <;> simp only [↓reduceIte, hr0] <;> exact hamp_inner
        · rw [ite_eq_left hr0]; simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
          cases req.kind <;> simp only [bind_ok, uncurry, Bool.false_eq_true, ↓reduceIte, hr0, WP.spec_ok]
          all_goals try exact le_refl _
          · exact hring_hop _ (hhop_ep .Dense)
          · exact hring_hop _ (hhop_ep .GroupedGmm)
          · exact hring_hop _ (hhop_ep .GroupedTgmm)
        · rw [ite_eq_left hr0]; simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
          cases req.kind <;> simp only [bind_ok, uncurry, Bool.false_eq_true, ↓reduceIte, hr0, WP.spec_ok]
          all_goals try exact le_refl _
          · exact hring_bw .Dense
          · exact hring_bw .GroupedGmm
          · exact hring_bw .GroupedTgmm
        · rw [ite_eq_left hr0]; simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
          cases req.kind <;> simp only [↓reduceIte, hr0, WP.spec_ok] <;> exact le_refl _
      · rw [ite_eq_right hr0, ite_eq_right hr0]; exact (WP.spec_ok _).mpr (le_refl facts.max_smem_bytes.val)
    · apply WP.spec_mono (gemm_stage_budget_bounded_spec raw budget requested_stages max_stages)
      intro res hres
      cases res with
      | Err _ => trivial
      | Ok v =>
        obtain ⟨h1, h32, hmax, hp, hm, heq, hle, h0, hgt⟩ := hres
        exact ⟨h1, h32, hmax, hp, hm, heq, le_trans hle hbud_le, h0, hgt⟩

@[step]
private theorem balanced_grouped_m_tiles_spec (m groups tile_m : Std.U32) :
    codegen.gemm.plan.balanced_grouped_m_tiles m groups tile_m ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.balanced_grouped_m_tiles
  by_cases ht0 : tile_m = 0#u32
  · simp only [ht0, ↓reduceIte, WP.spec_ok]
  simp only [ht0, ↓reduceIte]
  have htnz : tile_m.val ≠ 0 := fun h => ht0 (by scalar_tac)
  by_cases hm0 : m = 0#u32
  · simp only [hm0, ↓reduceIte, WP.spec_ok]
  simp only [hm0, ↓reduceIte]
  have hmpos : 1 ≤ m.val := by scalar_tac
  by_cases hg1 : groups <= 1#u32
  · simp only [hg1, ↓reduceIte]
    step as ⟨i, hi⟩
    step as ⟨i1, hi1⟩
    have : i1.val + 1 ≤ U32.max := by
      have : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
      have : m.val ≤ U32.max := by scalar_tac
      omega
    step as ⟨_, _⟩
  · simp only [hg1, ↓reduceIte]
    have hgpos : 1 ≤ groups.val := by scalar_tac
    apply WP.spec_bind (Pₘ := fun (ag : Std.U32) => 1 ≤ ag.val ∧ ag.val ≤ m.val ∧ (ag.val = m.val ∨ ag.val = groups.val))
    · by_cases hlt : m < groups
      · simp only [hlt, ↓reduceIte]; rw [WP.spec_ok]; exact ⟨by omega, le_refl _, Or.inl rfl⟩
      · simp only [hlt, ↓reduceIte]; rw [WP.spec_ok]; exact ⟨by scalar_tac, by scalar_tac, Or.inr rfl⟩
    intro active_g ⟨hag1, hagle, hag_eq⟩
    have hagnz : active_g.val ≠ 0 := by omega
    step as ⟨base, hbase⟩
    step as ⟨rem, hrem⟩
    apply WP.spec_bind (Pₘ := fun (_ : Std.U64) => True)
    · by_cases hb0 : base = 0#u32
      · simp only [hb0, ↓reduceIte, WP.spec_ok]
      · simp only [hb0, ↓reduceIte]
        have hbpos : 1 ≤ base.val := by scalar_tac
        step as ⟨i, hi⟩
        step as ⟨i1, hi1⟩
        have : i1.val + 1 ≤ U32.max := by
          have : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
          have : base.val ≤ U32.max := by scalar_tac
          omega
        step as ⟨_, _⟩
    intro t_base _
    step as ⟨i, hi⟩
    have hbase_lt : base.val < U32.max := by
      have h2 : 2 ≤ active_g.val ∨ active_g.val = 1 := by omega
      have hm_le : m.val ≤ U32.max := by scalar_tac
      rcases h2 with h2 | h1
      · have hdiv2 : m.val / active_g.val ≤ m.val / 2 := Nat.div_le_div_left h2 (by decide)
        rw [hbase, U32.max_eq] at *; omega
      · have : groups.val ≥ 2 := by scalar_tac
        have : m.val = 1 := by omega
        rw [hbase, this, h1, U32.max_eq]; decide
    have hi_fit : i.val + 1 ≤ U32.max := by
      have : i.val ≤ base.val := by rw [hi]; exact Nat.div_le_self _ _
      omega
    step as ⟨i1, _⟩
    simp only [lift, bind_ok]
    have hrem_le : rem.val ≤ active_g.val := by
      have hlt : m.val % active_g.val < active_g.val := Nat.mod_lt m.val (by omega)
      omega
    step as ⟨i2, _⟩
    step as ⟨i4, _⟩
    step as ⟨i6, _⟩

/-- Shallow-K Blackwell 2-CTA/SM stage target: when positive, certifies unscaled single-CTA
`BlackwellTcgen05Tmem` Dense/GroupedGmm with positive dimensions and `tile_m ∈ {64, 128}`, `tile_n ≤ 128`. -/
@[step]
private theorem blackwell_shallow_2cta_target_stages_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cluster_ctas : Std.U32) :
    codegen.gemm.plan.blackwell_shallow_2cta_target_stages req exec_family facts
      (tile_m, tile_n, tile_k, cluster_ctas) ⦃ r =>
      r.val > 0 →
        (req.kind = .Dense ∨ req.kind = .GroupedGmm) ∧
        exec_family = .BlackwellTcgen05Tmem ∧
        req.scale_mode = .None ∧
        cluster_ctas.val = 1 ∧
        req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧
        (tile_m.val = 64 ∨ tile_m.val = 128) ∧
        1 ≤ tile_n.val ∧ tile_n.val ≤ 128 ∧
        1 ≤ tile_k.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_shallow_2cta_target_stages
  apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmKernelKind × Bool) =>
    p.1 = req.kind ∧ (p.2 = true → req.kind = .Dense ∨ req.kind = .GroupedGmm))
  · cases req.kind <;> rw [WP.spec_ok] <;>
      exact ⟨rfl, fun h => by first | exact Or.inl rfl | exact Or.inr rfl | cases h⟩
  rintro ⟨gkk, b⟩ ⟨hgkk, hkind⟩
  dsimp only at hgkk hkind; subst hgkk
  change (if b = true then _ else ok 0#u32) ⦃ _ ⦄
  cases b
  · rw [ite_eq_right (by decide), WP.spec_ok]; intro h; exact absurd h (by decide)
  rw [ite_eq_left rfl]
  have hkind' := hkind rfl
  apply WP.spec_bind (Pₘ := fun (b1 : Bool) => b1 = true → exec_family = .BlackwellTcgen05Tmem)
  · cases exec_family <;> rw [WP.spec_ok] <;> intro h <;> first | rfl | cases h
  intro b1 hfam
  cases b1
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [↓reduceIte]
  have hfam' := hfam rfl
  apply WP.spec_bind (Pₘ := fun (b2 : Bool) => b2 = true → req.scale_mode = .None)
  · cases req.scale_mode <;> rw [WP.spec_ok] <;> intro h <;> first | rfl | cases h
  intro b2 hsm
  cases b2
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [↓reduceIte]
  have hsm' := hsm rfl
  step as ⟨b3, _⟩
  cases b3
  swap
  · simp only [↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases hcl : (cluster_ctas != 1#u32)
  swap
  · simp only [↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hcl1 : cluster_ctas.val = 1 := by simp at hcl; rw [hcl]; rfl
  by_cases hm0 : req.m = 0#u32
  · simp only [hm0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [hm0, ↓reduceIte]; have hm : req.m.val > 0 := by scalar_tac
  by_cases hn0 : req.n = 0#u32
  · simp only [hn0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [hn0, ↓reduceIte]; have hn : req.n.val > 0 := by scalar_tac
  by_cases hk0 : req.k = 0#u32
  · simp only [hk0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [hk0, ↓reduceIte]; have hk : req.k.val > 0 := by scalar_tac
  by_cases htm0 : tile_m = 0#u32
  · simp only [htm0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [htm0, ↓reduceIte]; have htm_pos : tile_m.val > 0 := by scalar_tac
  by_cases htk0 : tile_k = 0#u32
  · simp only [htk0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [htk0, ↓reduceIte]; have htk_pos : tile_k.val > 0 := by scalar_tac
  by_cases htn0 : tile_n = 0#u32
  · simp only [htn0, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [htn0, ↓reduceIte]; have htn_pos : tile_n.val > 0 := by scalar_tac
  by_cases htn128 : tile_n > 128#u32
  · simp only [htn128, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  simp only [htn128, ↓reduceIte]; have htn_le : tile_n.val ≤ 128 := by scalar_tac
  step as ⟨i, hi⟩
  step as ⟨i1, hi1⟩
  have hi1_fit : i1.val + 1 ≤ U32.max := by
    have : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
    have : req.k.val ≤ U32.max := by scalar_tac
    omega
  step as ⟨k_tiles, _⟩
  have hge2_core (htm_v : tile_m.val = 64 ∨ tile_m.val = 128) :
      (if k_tiles >= 2#u32 then
        if k_tiles <= 8#u32 then do
          let b5 ← match req.kind with
            | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
            | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
            | .LinearCe => ok false | .LinearCeMerge => ok false
          let tiles_m ←
            if b5 = true then codegen.gemm.plan.balanced_grouped_m_tiles req.m req.groups tile_m
            else do
              let i2 ← req.m - 1#u32
              let i3 ← i2 / tile_m
              let i4 ← i3 + 1#u32
              ok (UScalar.cast .U64 i4)
          let i2 ← req.n - 1#u32
          let i3 ← i2 / tile_n
          let i4 ← i3 + 1#u32
          let tiles_n ← lift (UScalar.cast .U64 i4)
          let total_tiles ← core.num.U64.saturating_mul tiles_m tiles_n
          let i5 ← lift (UScalar.cast .U64 facts.multiprocessors)
          let i6 ← core.num.U64.saturating_mul i5 2#u64
          if total_tiles >= i6 then
            if k_tiles < 4#u32 then ok k_tiles else ok 4#u32
          else ok 0#u32
        else ok 0#u32
      else ok 0#u32) ⦃ r =>
        r.val > 0 →
          (req.kind = .Dense ∨ req.kind = .GroupedGmm) ∧ exec_family = .BlackwellTcgen05Tmem ∧
          req.scale_mode = .None ∧ cluster_ctas.val = 1 ∧ req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧
          (tile_m.val = 64 ∨ tile_m.val = 128) ∧ 1 ≤ tile_n.val ∧ tile_n.val ≤ 128 ∧ 1 ≤ tile_k.val ⦄ := by
    by_cases hkt2 : k_tiles >= 2#u32
    · simp only [hkt2, ↓reduceIte]
      by_cases hkt8 : k_tiles <= 8#u32
      · simp only [hkt8, ↓reduceIte]
        apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
        · cases req.kind <;> simp only [WP.spec_ok]
        intro b5 _
        apply WP.spec_bind (Pₘ := fun (_ : Std.U64) => True)
        · cases b5
          · simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨i2, hi2⟩; step as ⟨i3, hi3⟩
            have : i3.val + 1 ≤ U32.max := by
              have : i3.val ≤ i2.val := by rw [hi3]; exact Nat.div_le_self _ _
              have : req.m.val ≤ U32.max := by scalar_tac
              omega
            step as ⟨_, _⟩
          · simp only [↓reduceIte]
            exact balanced_grouped_m_tiles_spec req.m req.groups tile_m
        intro tiles_m _
        step as ⟨i2, hi2⟩; step as ⟨i3, hi3⟩
        have : i3.val + 1 ≤ U32.max := by
          have : i3.val ≤ i2.val := by rw [hi3]; exact Nat.div_le_self _ _
          have : req.n.val ≤ U32.max := by scalar_tac
          omega
        step as ⟨i4, _⟩
        rw [show lift (UScalar.cast .U64 i4) = ok (UScalar.cast .U64 i4) from rfl, bind_ok]
        step as ⟨total_tiles, _⟩
        rw [show lift (UScalar.cast .U64 facts.multiprocessors) = ok (UScalar.cast .U64 facts.multiprocessors) from rfl, bind_ok]
        step as ⟨i6, _⟩
        by_cases htot : total_tiles >= i6
        · simp only [htot, ↓reduceIte]
          by_cases hlt4 : k_tiles < 4#u32
          · simp only [hlt4, ↓reduceIte, WP.spec_ok]
            intro _; exact ⟨hkind', hfam', hsm', hcl1, hm, hn, hk, htm_v, htn_pos, htn_le, htk_pos⟩
          · simp only [hlt4, ↓reduceIte, WP.spec_ok]
            intro _; exact ⟨hkind', hfam', hsm', hcl1, hm, hn, hk, htm_v, htn_pos, htn_le, htk_pos⟩
        · simp only [htot, ↓reduceIte, WP.spec_ok]
          intro h; exact absurd h (by decide)
      · simp only [hkt8, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
    · simp only [hkt2, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
  have hge2_branch :
      (if tile_m = 64#u32 then
        if k_tiles >= 2#u32 then
          if k_tiles <= 8#u32 then do
            let b5 ← match req.kind with
              | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
              | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
              | .LinearCe => ok false | .LinearCeMerge => ok false
            let tiles_m ←
              if b5 = true then codegen.gemm.plan.balanced_grouped_m_tiles req.m req.groups tile_m
              else do
                let i2 ← req.m - 1#u32
                let i3 ← i2 / tile_m
                let i4 ← i3 + 1#u32
                ok (UScalar.cast .U64 i4)
            let i2 ← req.n - 1#u32
            let i3 ← i2 / tile_n
            let i4 ← i3 + 1#u32
            let tiles_n ← lift (UScalar.cast .U64 i4)
            let total_tiles ← core.num.U64.saturating_mul tiles_m tiles_n
            let i5 ← lift (UScalar.cast .U64 facts.multiprocessors)
            let i6 ← core.num.U64.saturating_mul i5 2#u64
            if total_tiles >= i6 then
              if k_tiles < 4#u32 then ok k_tiles else ok 4#u32
            else ok 0#u32
          else ok 0#u32
        else ok 0#u32
       else if tile_m = 128#u32 then
        if k_tiles >= 2#u32 then
          if k_tiles <= 8#u32 then do
            let b5 ← match req.kind with
              | .Dense => ok false | .GroupedGmm => ok true | .GroupedTgmm => ok false
              | .SplitKGemv => ok false | .SplitKGemvMerge => ok false
              | .LinearCe => ok false | .LinearCeMerge => ok false
            let tiles_m ←
              if b5 = true then codegen.gemm.plan.balanced_grouped_m_tiles req.m req.groups tile_m
              else do
                let i2 ← req.m - 1#u32
                let i3 ← i2 / tile_m
                let i4 ← i3 + 1#u32
                ok (UScalar.cast .U64 i4)
            let i2 ← req.n - 1#u32
            let i3 ← i2 / tile_n
            let i4 ← i3 + 1#u32
            let tiles_n ← lift (UScalar.cast .U64 i4)
            let total_tiles ← core.num.U64.saturating_mul tiles_m tiles_n
            let i5 ← lift (UScalar.cast .U64 facts.multiprocessors)
            let i6 ← core.num.U64.saturating_mul i5 2#u64
            if total_tiles >= i6 then
              if k_tiles < 4#u32 then ok k_tiles else ok 4#u32
            else ok 0#u32
          else ok 0#u32
        else ok 0#u32
       else ok 0#u32) ⦃ r =>
        r.val > 0 →
          (req.kind = .Dense ∨ req.kind = .GroupedGmm) ∧ exec_family = .BlackwellTcgen05Tmem ∧
          req.scale_mode = .None ∧ cluster_ctas.val = 1 ∧ req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧
          (tile_m.val = 64 ∨ tile_m.val = 128) ∧ 1 ≤ tile_n.val ∧ tile_n.val ≤ 128 ∧ 1 ≤ tile_k.val ⦄ := by
    by_cases htm64 : tile_m = 64#u32
    · rw [ite_eq_left htm64]
      exact hge2_core (Or.inl (by rw [htm64]; rfl))
    · rw [ite_eq_right htm64]
      by_cases htm128 : tile_m = 128#u32
      · rw [ite_eq_left htm128]
        exact hge2_core (Or.inr (by rw [htm128]; rfl))
      · rw [ite_eq_right htm128, WP.spec_ok]; intro h; exact absurd h (by decide)
  by_cases hkt1 : k_tiles = 1#u32
  · rw [ite_eq_left hkt1]
    by_cases htm128 : tile_m = 128#u32
    · rw [ite_eq_left htm128, WP.spec_ok]
      intro _; exact ⟨hkind', hfam', hsm', hcl1, hm, hn, hk, Or.inr (by rw [htm128]; rfl), htn_pos, htn_le, htk_pos⟩
    · rw [ite_eq_right htm128]
      apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
      · cases req.kind <;> simp only [WP.spec_ok]
      intro b4 _
      cases b4
      · rw [ite_eq_right (by decide)]; exact hge2_branch
      · rw [ite_eq_left rfl]
        by_cases htm64 : tile_m = 64#u32
        · rw [ite_eq_left htm64, WP.spec_ok]
          intro _; exact ⟨hkind', hfam', hsm', hcl1, hm, hn, hk, Or.inl (by rw [htm64]; rfl), htn_pos, htn_le, htk_pos⟩
        · rw [ite_eq_right htm64]; exact hge2_branch
  · rw [ite_eq_right hkt1]; exact hge2_branch

@[step]
private theorem blackwell_shallow_2cta_fits_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cluster_ctas tmem_columns smem_bytes : Std.U32) :
    codegen.gemm.plan.blackwell_shallow_2cta_fits req exec_family facts
      (tile_m, tile_n, tile_k, cluster_ctas) tmem_columns smem_bytes ⦃ b =>
      b = true →
        (req.kind = .Dense ∨ req.kind = .GroupedGmm) ∧
        exec_family = .BlackwellTcgen05Tmem ∧
        req.scale_mode = .None ∧
        cluster_ctas.val = 1 ∧
        req.m.val > 0 ∧ req.n.val > 0 ∧ req.k.val > 0 ∧
        (tile_m.val = 64 ∨ tile_m.val = 128) ∧
        1 ≤ tile_n.val ∧ tile_n.val ≤ 128 ∧
        1 ≤ tile_k.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_shallow_2cta_fits
  step as ⟨i, hi⟩
  by_cases hi0 : i > 0#u32
  · simp only [hi0, ↓reduceIte]
    have hprops := hi (by scalar_tac)
    by_cases ht0 : tmem_columns > 0#u32
    · simp only [ht0, ↓reduceIte]
      step as ⟨i1, _⟩
      by_cases ht2 : i1 <= facts.max_tmem_columns
      · simp only [ht2, ↓reduceIte]
        by_cases hs0 : smem_bytes > 0#u32
        · simp only [hs0, ↓reduceIte, lift, bind_ok]
          step as ⟨_, _⟩
          intro _; exact hprops
        · simp only [hs0, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [ht2, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [ht0, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [hi0, ↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem blackwell_shallow_2cta_stage_cap_loop_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tmem_columns tile_m tile_n tile_k cluster_ctas stride min_s ep_reserve s : Std.U32)
    (hmin : 1 ≤ min_s.val) :
    codegen.gemm.plan.blackwell_shallow_2cta_stage_cap_loop req exec_family facts
      tmem_columns tile_m tile_n tile_k cluster_ctas stride min_s ep_reserve s ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.blackwell_shallow_2cta_stage_cap_loop
  apply loop.spec_decr_nat (fun (k : Std.U32) => k.val) (fun _ => True)
  · intro k _
    unfold codegen.gemm.plan.blackwell_shallow_2cta_stage_cap_loop.body
    by_cases hge : k >= min_s
    · simp only [hge, ↓reduceIte, lift, bind_ok]
      have hk1 : 1 ≤ k.val := by
        have : min_s.val ≤ k.val := by scalar_tac
        omega
      step as ⟨_, _⟩
      step as ⟨_, _⟩
      step as ⟨b, _⟩
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨k1, hk1_eq⟩
        omega
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hge, ↓reduceIte, WP.spec_ok]
  · trivial

@[step]
private theorem blackwell_shallow_2cta_stage_cap_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cta_group cluster_ctas : Std.U32)
    (loaded : codegen.gemm.plan.GemmRows) (extra_bytes tmem_columns k_tiles : Std.U32)
    (hcg : 0 < cta_group.val) (hcl : 0 < cluster_ctas.val) :
    codegen.gemm.plan.blackwell_shallow_2cta_stage_cap req exec_family facts
      (tile_m, tile_n, tile_k, cta_group, cluster_ctas) loaded extra_bytes tmem_columns k_tiles
      ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.blackwell_shallow_2cta_stage_cap
  step as ⟨target_2cta, _⟩
  by_cases ht0 : target_2cta = 0#u32
  · simp only [ht0, ↓reduceIte, WP.spec_ok]
  simp only [ht0, ↓reduceIte]
  step as ⟨r⟩
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok v =>
    apply WP.spec_bind (checked_align_up_spec v 1024#u32)
    intro o _
    cases o with
    | none => simp only [WP.spec_ok]
    | some v1 =>
      apply WP.spec_bind (Pₘ := fun (ms : Std.U32) => 1 ≤ ms.val)
      · by_cases hk3 : k_tiles >= 3#u32 <;> simp only [hk3, ↓reduceIte, WP.spec_ok] <;> decide
      intro min_s hmin1
      apply WP.spec_bind (Pₘ := fun (_ : codegen.gemm.plan.GemmPlanRequest × Std.U32) => True)
      · by_cases hk1 : k_tiles = 1#u32
        · simp only [hk1, ↓reduceIte]
          step as ⟨b, _⟩
          cases b
          · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
          · simp only [↓reduceIte]; step as ⟨_, _⟩
        · simp only [hk1, ↓reduceIte]; step as ⟨_, _⟩
      rintro ⟨req1, ep_reserve⟩ _
      exact blackwell_shallow_2cta_stage_cap_loop_spec req1 exec_family facts
        tmem_columns tile_m tile_n tile_k cluster_ctas v1 min_s ep_reserve target_2cta hmin1

/-- The ring fits the block's shared memory, with room for the summary of a cross-entropy that `mma.sync` computes,
its tiles have steps, `cp.async` rings stay `≤ 8`, and packed per-tile-resetting rings stay `≤ pinnedRingKCapNat`. -/
@[step]
private theorem gemm_stages_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cta_group cluster_ctas warpgroups : Std.U32) (persistent : Bool)
    (loaded : codegen.gemm.plan.GemmRows) (raw_bytes splits tmem_columns : Std.U32)
    (hcg : 0 < cta_group.val) (hcl : 0 < cluster_ctas.val) :
    codegen.gemm.plan.gemm_stages req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas) warpgroups persistent loaded raw_bytes splits tmem_columns ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        GemmStagesOk req f facts tile_m.val res.1.val res.2.1.val res.2.2.val ∧ 1 ≤ tile_k.val ∧
        ((f = .AmpereAdaMmaSync ∨
          (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) → res.1.val ≤ 8) ∧
        ((((f = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
           (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) ∨
          persistent = false) →
          (isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) →
          req.kind ≠ .GroupedTgmm →
          res.1.val ≤ pinnedRingKCapNat req.k.val tile_k.val splits.val (isDenseKind req.kind)) ⦄ := by
  unfold codegen.gemm.plan.gemm_stages
  step as ⟨scale_bytes⟩
  simp only [lift, bind_ok]
  split
  · simp only [WP.spec_ok]
  rename_i extra _
  by_cases hk : tile_k = 0#u32
  · simp only [hk, ↓reduceIte, WP.spec_ok]
  simp only [hk, ↓reduceIte]
  have hk1 : 1 ≤ tile_k.val := by scalar_tac
  step as ⟨uses_mbarrier, hmbar_spec⟩
  step as ⟨streams_across_tiles, hstr_iff⟩
  have hstr_spec :
      (((f = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
        (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) ∨
       persistent = false) → streams_across_tiles = false := by
    intro hreset
    cases hst : streams_across_tiles
    · rfl
    · have ⟨hp, hor⟩ := hstr_iff.mp hst
      rcases hreset with (⟨hfa, hng⟩ | ⟨hfb, hnt⟩) | hnp
      · rcases hor with hmb | ⟨_, hgk, hnw⟩
        · have := hmbar_spec.mpr (Or.inl hfa); rw [hmb] at this; cases this
        · exact absurd ⟨hgk, hnw⟩ hng
      · rcases hor with hmb | ⟨hfa, _, _⟩
        · have := hmbar_spec.mpr (Or.inr ⟨hfb, hnt⟩); rw [hmb] at this; cases this
        · rw [hfa] at hfb; cases hfb
      · rw [hp] at hnp; cases hnp
  have hms :
      (if uses_mbarrier = true then ok codegen.gemm.plan.GEMM_MAX_STAGES
       else codegen.prefetch.CP_ASYNC_PENDING + 1#u32) ⦃ ms => uses_mbarrier = false → ms.val = 8 ⦄ := by
    cases uses_mbarrier
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hcp : codegen.prefetch.CP_ASYNC_PENDING.val = 7 := by
        simp [codegen.prefetch.CP_ASYNC_PENDING]
      have hfit : codegen.prefetch.CP_ASYNC_PENDING.val + 1 ≤ U32.max := by
        rw [U32.max_eq]; omega
      step as ⟨ms, hms_eq⟩
      omega
    · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
  apply WP.spec_bind hms
  intro base_max_stages hms_spec
  step as ⟨k_cap, hkcap_spec⟩
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · by_cases hrs0 : req.requested_stages = 0#u32
    · simp only [hrs0, ↓reduceIte]
      step as ⟨is_tgmm, _⟩
      cases is_tgmm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hrk0 : req.k > 0#u32
        · simp only [hrk0, ↓reduceIte]
          step as ⟨i, hi⟩
          step as ⟨i1, hi1⟩
          have : i1.val + 1 ≤ U32.max := by
            have : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
            have : req.k.val ≤ U32.max := by scalar_tac
            omega
          step as ⟨k_tiles, _⟩
          exact blackwell_shallow_2cta_stage_cap_spec req f facts tile_m tile_n tile_k cta_group
            cluster_ctas loaded extra tmem_columns k_tiles hcg hcl
        · simp only [hrk0, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hrs0, ↓reduceIte, WP.spec_ok]
  intro shallow_k_cap _
  have hms2 :
      (if k_cap > 0#u32 then if k_cap < base_max_stages then ok k_cap else ok base_max_stages
       else ok base_max_stages) ⦃ ms =>
        ms.val ≤ base_max_stages.val ∧ (k_cap.val > 0 → ms.val ≤ k_cap.val) ⦄ := by
    by_cases hkp : k_cap > 0#u32
    · simp only [hkp, ↓reduceIte]
      by_cases hlt : k_cap < base_max_stages
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        exact ⟨by scalar_tac, fun _ => le_refl _⟩
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        exact ⟨le_refl _, fun _ => by scalar_tac⟩
    · simp only [hkp, ↓reduceIte, WP.spec_ok]
      have hk0 : k_cap.val = 0 := by scalar_tac
      exact ⟨le_refl _, fun h => by omega⟩
  apply WP.spec_bind hms2
  intro max_stages ⟨hms2_base, hms2_kcap⟩
  have hms3 :
      (if shallow_k_cap > 0#u32 then if shallow_k_cap < max_stages then ok shallow_k_cap else ok max_stages
       else ok max_stages) ⦃ ms => ms.val ≤ max_stages.val ⦄ := by
    by_cases hsk : shallow_k_cap > 0#u32
    · simp only [hsk, ↓reduceIte]
      by_cases hlt : shallow_k_cap < max_stages
      · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact le_refl _
    · simp only [hsk, ↓reduceIte, WP.spec_ok]; exact le_refl _
  apply WP.spec_bind hms3
  intro max_stages1 hms3_le
  apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaIsaFamily × Std.U32) => p.1 = f)
  · by_cases hr0 : req.requested_stages = 0#u32
    · simp only [hr0, ↓reduceIte]
      by_cases hk1_cap : k_cap = 1#u32
      · simp only [hk1_cap, ↓reduceIte, WP.spec_ok]
      · simp only [hk1_cap, ↓reduceIte]
        step as ⟨is_tgmm, _⟩
        cases is_tgmm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          cases f <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [hr0, ↓reduceIte, WP.spec_ok]
  rintro ⟨f1, requested⟩ hf1
  dsimp only [uncurry] at hf1 ⊢
  subst f1
  step as ⟨r, hr⟩
  cases r with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok val =>
    obtain ⟨stages, stage_bytes, smem_bytes⟩ := val
    simp only [try_branch_ok, bind_ok]
    obtain ⟨hst1, hst6, hst_max, hpos, hmod, heq, hle, _, _⟩ := hr
    dsimp only at hst1 hst6 hst_max hpos hmod heq hle ⊢
    have hst8 :
        (f = .AmpereAdaMmaSync ∨
          (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) →
        stages.val ≤ 8 := fun hcp => by
      have := hms_spec (hmbar_spec.mpr hcp)
      omega
    have hst_kcap :
        (((f = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
          (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) ∨
         persistent = false) →
        (isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw) →
        req.kind ≠ .GroupedTgmm →
        stages.val ≤ pinnedRingKCapNat req.k.val tile_k.val splits.val (isDenseKind req.kind) :=
      fun hreset hpack hntgmm => by
      have hsf : streams_across_tiles = false := hstr_spec hreset
      have hkcap_eq :
          k_cap.val = pinnedRingKCapNat req.k.val tile_k.val splits.val (isDenseKind req.kind) :=
        hkcap_spec (by omega) hsf hpack hntgmm
      have hpos_cap : k_cap.val > 0 := by
        rw [hkcap_eq]
        exact Nat.lt_of_lt_of_le Nat.zero_lt_one (Nat.le_max_left _ _)
      have := hms2_kcap hpos_cap
      omega
    step as ⟨r1, hr1⟩
    cases r1 with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok summary =>
      simp only [try_branch_ok, bind_ok]
      obtain ⟨hce, h0⟩ := hr1
      have hce' : req.kind = .LinearCe → ¬ TensorCores f → tile_m.val * 40 ≤ summary.val := fun hk hf =>
        hce hk (by cases f <;> simp_all [TensorCores])
      by_cases hfit : summary > facts.max_smem_bytes
      · simp only [hfit, ↓reduceIte, WP.spec_ok]
      · simp only [hfit, ↓reduceIte]
        have hsle : summary.val ≤ facts.max_smem_bytes.val := by scalar_tac
        by_cases hmore : summary > smem_bytes
        · simp only [hmore, ↓reduceIte, WP.spec_ok, GemmStagesOk]
          have hgt : smem_bytes.val < summary.val := by scalar_tac
          exact ⟨⟨hst1, hst6, hpos, hmod, by omega, fun hn => by have := h0 hn; omega, hce', hsle⟩, hk1, hst8, hst_kcap⟩
        · simp only [hmore, ↓reduceIte, WP.spec_ok, GemmStagesOk]
          have hge : summary.val ≤ smem_bytes.val := by scalar_tac
          exact ⟨⟨hst1, hst6, hpos, hmod, by omega, fun _ => heq, fun hk hf => (hce' hk hf).trans hge, hle⟩, hk1, hst8, hst_kcap⟩

/-- The kernel's family is the device's own, but where `mma.sync` runs without TMA. -/
@[step]
private theorem gemm_exec_family_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (rows : codegen.gemm.plan.GemmRows) :
    codegen.gemm.plan.gemm_exec_family req facts rows ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok f =>
        f = facts.family ∨ (f = .AmpereAdaMmaSync ∧ ¬ TensorCores facts.family ∧ rows.a_tma = false) ⦄ := by
  unfold codegen.gemm.plan.gemm_exec_family
  step as ⟨b, hb⟩
  cases b
  · have hf : ¬ TensorCores facts.family := fun h => by have := hb.mpr h; simp at this
    cases rows.a_tma <;> cases req.uses_clc <;> simp [hf]
  · simp

@[step]
private theorem gemm_stage_swizzle_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (rows : codegen.gemm.plan.GemmRows)
    (local_m tile_n tile_k : Std.U32) :
    codegen.gemm.plan.gemm_stage_swizzle req f rows local_m tile_n tile_k ⦃ sw =>
      (MnTgmm req → sw = .None) ∧
      (rows.a_tma = false → (¬ TensorCores f ∨ req.kind = .GroupedTgmm) → sw = .None) ⦄ := by
  unfold codegen.gemm.plan.gemm_stage_swizzle
  step as ⟨mn, hmn⟩
  cases mn
  swap
  · simp
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hnmn : ¬ MnTgmm req := fun h => by have := hmn.mpr h; simp at this
  refine WP.spec_mono (P₀ := fun sw => rows.a_tma = false → (¬ TensorCores f ∨ req.kind = .GroupedTgmm) →
    sw = .None) ?_ (fun _ h => ⟨fun hm => absurd hm hnmn, h⟩)
  cases rows.a_tma
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b, hb⟩
    cases b
    · simp
    · simp only [↓reduceIte]
      apply WP.spec_mono (derive_gemm_swizzle_for_tile_spec f req.dtype local_m tile_n tile_k)
      intro sw _ h
      obtain ⟨h1, h2⟩ := hb.mp rfl
      exact absurd h (by tauto)
  · simp only [↓reduceIte]
    apply WP.spec_mono (derive_gemm_swizzle_for_tile_spec f req.dtype local_m tile_n tile_k)
    simp

/-- How the rows of a tile lie: without a swizzle where no descriptor names one, and by TMA only where the caller lets it
and the boxes fit. -/
@[step]
private theorem gemm_lay_rows_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (rows : codegen.gemm.plan.GemmRows)
    (tile_m tile_n tile_k cta_group cluster_ctas : Std.U32)
    (hcg : 0 < cta_group.val) (_hcl : 0 < cluster_ctas.val) :
    codegen.gemm.plan.gemm_lay_rows req f rows (tile_m, tile_n, tile_k, cta_group, cluster_ctas) ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        (MnTgmm req → res.1 = .None) ∧
        (rows.a_tma = false → (¬ TensorCores f ∨ req.kind = .GroupedTgmm) → res.1 = .None) ∧
        (res.2.1.a_tma = true → rows.a_tma = true) ∧
        (res.2.1.a_tma = true → TensorCores f → ¬ MnTgmm req →
          res.1 ≠ .None ∨ gemmTileBytesNat req.dtype tile_k.val ≤ 16) ∧
        (¬ MnTgmm req → rows.b_n_minor = false → rows.b_tma = rows.a_tma →
          res.2.1.b_tma = res.2.1.a_tma ∧ (¬ TensorCores f → res.2.1.a_tma = rows.a_tma)) ∧
        res.2.1.a_raw = rows.a_raw ∧ res.2.1.b_raw = rows.b_raw ⦄ := by
  unfold codegen.gemm.plan.gemm_lay_rows
  step as ⟨local_m⟩
  step as ⟨local_n, _⟩
  step as ⟨swizzle, hsw_mn, hsw⟩
  step as ⟨tgmm_a_cols, _⟩
  step as ⟨loaded, hla, hlegal, hkminor, hraw_a, hraw_b⟩
  step as ⟨rr⟩
  cases rr with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok raw_bytes =>
    simp only [try_branch_ok, bind_ok]
    exact (WP.spec_ok _).mpr ⟨hsw_mn, hsw, hla, hlegal, hkminor, hraw_a, hraw_b⟩

@[step]
private theorem gemm_tile_k_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (rows : codegen.gemm.plan.GemmRows) (tile_m tile_n cta_group cluster_ctas : Std.U32)
    (hcg : 0 < cta_group.val) (hcl : 0 < cluster_ctas.val) :
    codegen.gemm.plan.gemm_tile_k req f facts rows (tile_m, tile_n, cta_group, cluster_ctas) ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.gemm_tile_k
  step as ⟨r⟩
  cases r with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tile_k =>
    simp only [try_branch_ok, bind_ok]
    step as ⟨laid⟩
    cases laid with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok res =>
      obtain ⟨swizzle, loaded, raw_bytes⟩ := res
      simp only [try_branch_ok, bind_ok]
      show (if req.requested_tile_k > 0#u32 then _ else _) ⦃ _ ⦄
      by_cases h1 : req.requested_tile_k > 0#u32
      · rw [ite_eq_left h1]
        exact (WP.spec_ok _).mpr trivial
      rw [ite_eq_right h1]
      by_cases h2 : raw_bytes = 0#u32
      · rw [ite_eq_left h2]
        exact (WP.spec_ok _).mpr trivial
      rw [ite_eq_right h2]
      step as ⟨fits⟩
      cases fits with
      | Ok _ => exact (WP.spec_ok _).mpr trivial
      | Err _ =>
        dsimp only
        step as ⟨half, _⟩

/-- There is at least one split, one block and a band of one, automatic dense packed splits respect `requested_stages`,
and a kernel that walks its tiles column by column has no wider band. -/
@[step]
private theorem gemm_grid_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cta_group cluster_ctas : Std.U32) (persistent stage_split_cap : Bool)
    (hm : req.m.val > 0) (hn : req.n.val > 0) (hk : req.k.val > 0)
    (htm : 8 ≤ tile_m.val) (htn : 8 ≤ tile_n.val) (htn_bw : f = .BlackwellTcgen05Tmem → tile_n.val ≤ 512)
    (htk : 1 ≤ tile_k.val)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl2 : cluster_ctas.val ≤ 8) :
    codegen.gemm.plan.gemm_grid req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas) persistent stage_split_cap ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok g =>
        1 ≤ g.1.val ∧ 1 ≤ g.2.1.val ∧ 1 ≤ g.2.2.1.val ∧
        (req.gather_mode = .GatheredSteps → g.2.2.1.val = 1) ∧
        ((req.kind = .GroupedTgmm ∨ req.kind = .LinearCe) → g.2.2.1.val = 1) ∧
        (req.requested_splits.val > 0 → g.1 = req.requested_splits) ∧
        g.1.val ≤ 65535 ∧
        (stage_split_cap = true → req.kind = .Dense → req.requested_splits.val = 0 → req.groups.val = 1 →
          1 < req.requested_stages.val → req.requested_stages.val ≤ (req.k.val - 1) / tile_k.val + 1 →
          g.1.val ≤ ((req.k.val - 1) / tile_k.val) / (req.requested_stages.val - 1)) ∧
        (g.2.2.2 = true ↔
          GemmTmemTakesTurns req f (decide (cta_group = 2#u32)) tile_m.val tile_n.val cluster_ctas.val g.1.val g.2.1.val persistent) ⦄ := by
  unfold codegen.gemm.plan.gemm_grid
  step as ⟨is_tgmm, htg⟩
  apply WP.spec_bind (Pₘ := fun (p : Std.U32 × Std.U32 × Std.U32) =>
    0 < p.1.val ∧ 0 < p.2.1.val ∧ 0 < p.2.2.val ∧ (req.kind = .Dense → p.2.2 = req.k) ∧
    (is_tgmm = false → p.1 = req.m ∧ p.2.1 = req.n))
  · cases is_tgmm
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨hm, hn, hk, (fun _ => trivial), (fun _ => ⟨trivial, trivial⟩)⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨hn, hk, hm, (fun h => by have := htg.mp rfl; rw [h] at this; cases this), (fun h => by cases h)⟩
  rintro ⟨out_m, out_n, red_k⟩ ⟨hom, hon, hrk, hred_dense, hmn_ntg⟩
  dsimp only at hom hon hrk hred_dense hmn_ntg ⊢
  step as ⟨bw_a_peers, hpeers_eq, hpeers1, hpeers2⟩
  step as ⟨i, hi⟩
  step as ⟨i1, hi1⟩
  have h1 : i1.val < 2 ^ 29 := by
    have : i.val < 2 ^ 32 := by scalar_tac
    have : i.val / tile_m.val ≤ i.val / 8 := Nat.div_le_div_left htm (by decide)
    omega
  have : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨tiles_m, htiles_m⟩
  step as ⟨i2, hi2⟩
  step as ⟨i3, hi3⟩
  have h3 : i3.val < 2 ^ 29 := by
    have : i2.val < 2 ^ 32 := by scalar_tac
    have : i2.val / tile_n.val ≤ i2.val / 8 := Nat.div_le_div_left htn (by decide)
    omega
  have : i3.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨i4, hi4_raw⟩
  have hpeers_nz : bw_a_peers.val ≠ 0 := by omega
  step as ⟨tiles_n, htiles_n⟩
  have htn_ge1 : 1 ≤ tiles_n.val := by
    rw [htiles_n, Nat.ceilDiv_eq_add_pred_div]
    have : 1 ≤ i4.val := by omega
    exact Nat.div_pos (by omega) (by omega)
  have htn_le29 : tiles_n.val ≤ 2 ^ 29 := by
    rw [htiles_n, Nat.ceilDiv_eq_add_pred_div]
    have : i4.val ≤ 2 ^ 29 := by omega
    have : (i4.val + bw_a_peers.val - 1) / bw_a_peers.val ≤ i4.val := by
      rcases (show bw_a_peers.val = 1 ∨ bw_a_peers.val = 2 by omega) with hp | hp <;> (rw [hp]; omega)
    omega
  step as ⟨i5, hi5⟩
  step as ⟨i6, hi6⟩
  have : i6.val + 1 ≤ U32.max := by
    have : i6.val ≤ i5.val := by rw [hi6]; exact Nat.div_le_self _ _
    have : red_k.val ≤ U32.max := by scalar_tac
    omega
  step as ⟨k_tiles, hkt⟩
  step as ⟨steps⟩
  apply WP.spec_bind (derive_plan_splits_and_ctas_spec req f facts cluster_ctas persistent tiles_m tiles_n k_tiles
    steps stage_split_cap hcl1 hcl2 (by omega) htn_ge1 htn_le29 (by omega))
  intro rs hrs
  cases rs with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok both =>
  obtain ⟨splits, active_ctas⟩ := both
  simp only [try_branch_ok, bind_ok]
  dsimp only [uncurry] at hrs ⊢
  obtain ⟨hs1, hact, hasked, hsplits, hcap_bound⟩ := hrs
  have hcap_dense :
      stage_split_cap = true → req.kind = .Dense → req.requested_splits.val = 0 → req.groups.val = 1 →
      1 < req.requested_stages.val → req.requested_stages.val ≤ (req.k.val - 1) / tile_k.val + 1 →
      splits.val ≤ ((req.k.val - 1) / tile_k.val) / (req.requested_stages.val - 1) := by
    intro hsc hdense hsp0 hg1 hrs1 hle
    have hkt_eq : k_tiles.val = (req.k.val - 1) / tile_k.val + 1 := by
      rw [hkt, hi6, hi5, hred_dense hdense]
    have := hcap_bound hsc hsp0 hg1 hrs1 (by omega)
    simpa [hkt_eq] using this
  have hnumbered : splits.val ≤ 65535 := by
    by_cases h : splits.val = 1
    · omega
    · exact hsplits h
  have hone : (1#u32 : Std.U32).val = 1 := rfl
  have hmul : (UScalar.cast .U64 tiles_n).val * (UScalar.cast .U64 cluster_ctas).val ≤ U64.max := by
    have h4 : tiles_n.val ≤ U32.max := by scalar_tac
    rw [U32.cast_U64_val_eq, U32.cast_U64_val_eq, U64.max_eq]
    rw [U32.max_eq] at h4
    have := Nat.mul_le_mul h4 hcl2; omega
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · simp only [lift, bind_ok]
    split_ifs
    · step as ⟨blocks, _⟩
      exact WP.spec_mono (can_launch_spec blocks tiles_m splits) fun _ _ => trivial
    · exact WP.spec_mono (can_launch_spec _ _ _) fun _ _ => trivial
    · step as ⟨blocks, _⟩
      exact WP.spec_mono (can_launch_spec blocks tiles_m splits) fun _ _ => trivial
  intro launches _
  by_cases hl : launches = true
  swap
  · rw [ite_eq_right hl]
    exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_left hl]
  apply WP.spec_bind (Pₘ := fun (band : Std.U32) =>
    1 ≤ band.val ∧ (req.gather_mode = .GatheredSteps → band.val = 1) ∧
    ((req.kind = .GroupedTgmm ∨ req.kind = .LinearCe) → band.val = 1))
  · by_cases ht : is_tgmm = true
    · rw [ite_eq_left ht]
      exact (WP.spec_ok _).mpr ⟨hone.ge, fun _ => hone, fun _ => hone⟩
    · rw [ite_eq_right ht]
      step as ⟨is_ce, hce⟩
      by_cases hc : is_ce = true
      · rw [ite_eq_left hc]
        exact (WP.spec_ok _).mpr ⟨hone.ge, fun _ => hone, fun _ => hone⟩
      · rw [ite_eq_right hc]
        apply WP.spec_bind (blackwell_max_active_clusters_spec facts.multiprocessors cluster_ctas hcl2)
        intro programs _
        have htn_mul : tile_n.val * bw_a_peers.val ≤ U32.max := by
          unfold blackwellAMcastPeersNat at hpeers_eq
          cases hf : f
          · rw [hf] at hpeers_eq; dsimp only at hpeers_eq
            have hle : tile_n.val ≤ U32.max := by scalar_tac
            rw [hpeers_eq]; omega
          · rw [hf] at hpeers_eq; dsimp only at hpeers_eq
            have hle : tile_n.val ≤ U32.max := by scalar_tac
            rw [hpeers_eq]; omega
          · have h256 := htn_bw hf
            have hmul := Nat.mul_le_mul h256 hpeers2
            rw [U32.max_eq]; omega
          · rw [hf] at hpeers_eq; dsimp only at hpeers_eq
            have hle : tile_n.val ≤ U32.max := by scalar_tac
            rw [hpeers_eq]; omega
        step as ⟨i8, _⟩
        step as ⟨band, hb1, _, hsteps⟩
        exact ⟨hb1, hsteps, fun h => by
          rcases h with h | h
          · exact absurd (htg.mpr h) ht
          · exact absurd (hce.mpr h) hc⟩
  rintro band ⟨hb1, hsteps, hcol⟩
  step as ⟨b, hb⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hns : req.scale_mode ≠ .StepScales1x128 := fun h => by have := hb.mpr h; simp at this
    step as ⟨b1, hb1_grp⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hng : ¬ (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) := fun h => by
        have := hb1_grp.mpr h; simp at this
      have hntg : is_tgmm = false := by
        cases h : is_tgmm
        · rfl
        · exact absurd (Or.inr (htg.mp h)) hng
      cases hclc : req.uses_clc
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases persistent
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨hs1, hact, hb1, hsteps, hcol, hasked, hnumbered, hcap_dense,
            by unfold GemmTmemTakesTurns; simp [hns, hng, hclc]⟩
        · simp only [↓reduceIte, lift, bind_ok]
          step as ⟨i9, hi9⟩
          step as ⟨i11, hi11⟩
          have hcl0 : cluster_ctas.val ≠ 0 := by omega
          step as ⟨i12, hi12⟩
          obtain ⟨hm_eq, hn_eq⟩ := hmn_ntg hntg
          have htm_v : (UScalar.cast .U64 tiles_m).val = (req.m.val - 1) / tile_m.val + 1 := by
            rw [U32.cast_U64_val_eq, htiles_m, hi1, hi, hm_eq]
          have htn_v : (UScalar.cast .U64 tiles_n).val =
              ((req.n.val - 1) / tile_n.val + 1) ⌈/⌉
                blackwellAMcastPeersNat f (decide (cta_group = 2#u32)) cluster_ctas.val := by
            rw [U32.cast_U64_val_eq, htiles_n, hi4_raw, hi3, hi2, hn_eq, hpeers_eq]
          have hsp_v : (UScalar.cast .U64 splits).val = splits.val := U32.cast_U64_val_eq _
          have hcl_v : (UScalar.cast .U64 i12).val = active_ctas.val / cluster_ctas.val := by
            rw [U32.cast_U64_val_eq]; exact hi12
          have htot_v : i11.val =
              min U64.max (min U64.max (((req.m.val - 1) / tile_m.val + 1) *
                (((req.n.val - 1) / tile_n.val + 1) ⌈/⌉
                  blackwellAMcastPeersNat f (decide (cta_group = 2#u32)) cluster_ctas.val)) * splits.val) := by
            rw [hi11, hi9, htm_v, htn_v, hsp_v]
          have hgt : decide (i11 > UScalar.cast .U64 i12) = true ↔
              i11.val > (UScalar.cast .U64 i12).val := by
            simp [gt_iff_lt, UScalar.lt_equiv]
          refine ⟨hs1, hact, hb1, hsteps, hcol, hasked, hnumbered, hcap_dense, ?_⟩
          unfold GemmTmemTakesTurns
          rw [hgt, htot_v, hcl_v]
          constructor
          · intro h; exact Or.inr (Or.inr (Or.inr ⟨rfl, h⟩))
          · rintro (h | h | h | ⟨_, h⟩)
            · exact absurd h hns
            · exact absurd h hng
            · simp [hclc] at h
            · exact h
      · simp only [↓reduceIte, WP.spec_ok]
        exact ⟨hs1, hact, hb1, hsteps, hcol, hasked, hnumbered, hcap_dense,
          by unfold GemmTmemTakesTurns; simp [hclc]⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨hs1, hact, hb1, hsteps, hcol, hasked, hnumbered, hcap_dense,
        by unfold GemmTmemTakesTurns; simp [hb1_grp.mp rfl]⟩
  · simp only [↓reduceIte, WP.spec_ok]
    exact ⟨hs1, hact, hb1, hsteps, hcol, hasked, hnumbered, hcap_dense,
      by unfold GemmTmemTakesTurns; simp [hb.mp rfl]⟩

/-- The merge of a cross-entropy's rows keeps nothing in shared memory. -/
private theorem plan_linear_ce_merge_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (hkind : req.kind = .LinearCeMerge)
    (hm : req.m.val > 0) (hnot_wo : ¬ WeightOnly req.scale_mode) (hwhole : req.requested_splits.val ≤ 1)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true) :
    codegen.gemm.plan.plan_linear_ce_merge req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.plan_linear_ce_merge
  step as ⟨rt, ht⟩
  cases rt with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok t =>
    obtain ⟨tile_m, tile_n, _, _, _, _⟩ := t
    simp only [try_branch_ok, bind_ok]
    dsimp only at ht
    obtain ⟨htm, htn, _⟩ := ht
    step as ⟨rk, htk⟩
    cases rk with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok tile_k =>
      simp only [try_branch_ok, bind_ok]
      by_cases hgt : 128#u32 > facts.max_threads_per_block
      · simp only [hgt, ↓reduceIte, WP.spec_ok]
      · simp only [hgt, ↓reduceIte]
        have hthreads : (128#u32).val ≤ facts.max_threads_per_block.val := by scalar_tac
        step as ⟨i, hi⟩
        step as ⟨i1, hi1⟩
        have h1 : i1.val < 2 ^ 25 := by
          have : i.val < 2 ^ 32 := by scalar_tac
          omega
        have : i1.val + 1 ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨active, hactive⟩
        have hnmt : ¬ MultipliesTiles req := by simp [MultipliesTiles, hkind]
        simp only [GemmPlanOk]
        exact ⟨trivial, by omega, fun _ => htm, fun h => absurd h.2 hnot_wo, htn, htk, by decide, (fun _ => by decide),
          (fun _ => by decide), fun h => absurd hkind h.2.2, fun _ => ⟨rfl, rfl, trivial, trivial, trivial⟩,
          by decide, by decide, fun _ => trivial, fun _ => rfl, fun _ => rfl,
          by decide, by decide, hthreads, Or.inl (by decide),
          (fun h => by rw [hkind] at h; cases h), fun _ => ⟨by decide, Or.inl (by decide)⟩,
          Nat.zero_le _, by decide, Or.inl rfl, by decide, by decide, by omega, hpdl, hclc,
          (fun h => by rw [hkind] at h; rcases h with h | h <;> cases h),
          (fun h => absurd (hkind.symm.trans h.1) (by simp)), fun _ _ => trivial,
          fun h => absurd h hnmt, fun h => absurd h hnmt, fun _ => ⟨trivial, fun h => by simp at h⟩, (fun h => by cases h),
          fun h => whole_as_asked h hwhole, (fun h => by rw [hkind] at h; rcases h with h | h <;> cases h), by decide,
          fun _ => rfl⟩

set_option linter.unusedSimpArgs false in
/-- Free SMEM per CTA within the same resident-CTA occupancy tier fits inside `facts.max_smem_bytes`. -/
@[step]
private theorem hopper_epilogue_slack_smem_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (base_smem threads_per_block tmem_columns : Std.U32) :
    codegen.gemm.plan.hopper_epilogue_slack_smem facts base_smem threads_per_block tmem_columns ⦃ slack =>
      base_smem.val ≤ facts.max_smem_bytes.val → base_smem.val + slack.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.hopper_epilogue_slack_smem
  by_cases h0 : base_smem = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; intro h; scalar_tac
  simp only [h0, ↓reduceIte]
  by_cases hge : base_smem ≥ facts.max_smem_bytes
  · simp only [hge, ↓reduceIte, WP.spec_ok]; intro h; scalar_tac
  simp only [hge, ↓reduceIte]
  have hbpos : base_smem.val > 0 := by scalar_tac
  step as ⟨smem_ctas, _⟩
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · by_cases ht : threads_per_block > 0#u32
    · simp only [ht, ↓reduceIte]
      have htpos : threads_per_block.val > 0 := by scalar_tac
      step as ⟨_, _⟩
    · simp only [ht, ↓reduceIte, WP.spec_ok]
  intro thr_ctas _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · by_cases htm : tmem_columns > 0#u32
    · simp only [htm, ↓reduceIte]
      by_cases hm : facts.max_tmem_columns > 0#u32
      · simp only [hm, ↓reduceIte]
        have htmpos : tmem_columns.val > 0 := by scalar_tac
        step as ⟨_, _⟩
      · simp only [hm, ↓reduceIte, WP.spec_ok]
    · simp only [htm, ↓reduceIte, WP.spec_ok]
  intro tmem_ctas _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro cap _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro resident _
  apply WP.spec_bind (Pₘ := fun (per_cta : Std.U32) => per_cta.val ≤ facts.max_smem_bytes.val)
  · by_cases hr1 : resident ≤ 1#u32
    · simp only [hr1, ↓reduceIte, WP.spec_ok]; omega
    · simp only [hr1, ↓reduceIte]
      have hrpos : resident.val > 0 := by scalar_tac
      step as ⟨q, hq⟩
      have : facts.max_smem_bytes.val / resident.val ≤ facts.max_smem_bytes.val := Nat.div_le_self _ _
      omega
  intro per_cta hper
  by_cases hgt : per_cta > base_smem
  · simp only [hgt, ↓reduceIte]
    step as ⟨d, hd⟩
    omega
  · simp only [hgt, ↓reduceIte, WP.spec_ok]
    intro h; scalar_tac

/-- Resident CTA occupancy tier derived from target SMEM/TMEM budgets (`>= 1` CTAs/SM). -/
@[step]
private theorem blackwell_tcgen05_cta_occupancy_tier_spec
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tmem_columns smem_bytes max_res : Std.U32) :
    codegen.gemm.plan.blackwell_tcgen05_cta_occupancy_tier facts tmem_columns smem_bytes max_res ⦃ tier =>
      1 ≤ tier.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_tcgen05_cta_occupancy_tier
  by_cases hm1 : max_res <= 1#u32
  · simp only [hm1, ↓reduceIte, WP.spec_ok]; decide
  simp only [hm1, ↓reduceIte]
  by_cases ht0 : tmem_columns = 0#u32
  · simp only [ht0, ↓reduceIte, WP.spec_ok]; decide
  simp only [ht0, ↓reduceIte]
  by_cases hs0 : smem_bytes = 0#u32
  · simp only [hs0, ↓reduceIte, WP.spec_ok]; decide
  simp only [hs0, ↓reduceIte, lift, bind_ok]
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · cases U32.checked_div facts.max_tmem_columns tmem_columns <;> simp only [WP.spec_ok]
  intro by_tmem _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · cases U32.checked_div facts.smem_per_sm (core.num.U32.saturating_add smem_bytes facts.reserved_smem_per_cta) <;>
      simp only [WP.spec_ok]
  intro by_smem _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · by_cases hlt : by_tmem < by_smem <;> simp only [hlt, ↓reduceIte, WP.spec_ok]
  intro by_hw _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · by_cases hlt : by_hw < max_res <;> simp only [hlt, ↓reduceIte, WP.spec_ok]
  intro tier _
  by_cases hz : tier = 0#u32
  · simp only [hz, ↓reduceIte, WP.spec_ok]; decide
  · simp only [hz, ↓reduceIte, WP.spec_ok]; scalar_tac

/-- Reservation-aware Blackwell epilogue SMEM slack fits inside `facts.max_smem_bytes`. -/
@[step]
private theorem blackwell_epilogue_slack_smem_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cluster_ctas : Std.U32)
    (persistent has_staged_reads : Bool)
    (tmem_columns base_smem : Std.U32) :
    codegen.gemm.plan.blackwell_epilogue_slack_smem req exec_family facts
      (tile_m, tile_n, tile_k, cluster_ctas) persistent has_staged_reads tmem_columns base_smem ⦃ slack =>
      base_smem.val ≤ facts.max_smem_bytes.val → base_smem.val + slack.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_epilogue_slack_smem
  by_cases h0 : base_smem = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; intro h; scalar_tac
  simp only [h0, ↓reduceIte]
  by_cases hge : base_smem ≥ facts.max_smem_bytes
  · simp only [hge, ↓reduceIte, WP.spec_ok]; intro h; scalar_tac
  simp only [hge, ↓reduceIte, lift, bind_ok]
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · cases U32.checked_div facts.max_tmem_columns tmem_columns <;> simp only [WP.spec_ok]
  intro by_tmem _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · cases persistent
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      cases req.uses_clc
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases has_staged_reads
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨b, _⟩
          cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
  intro max_res _
  step as ⟨res_tier, _⟩
  apply WP.spec_bind (Pₘ := fun (cap : Std.U32) => cap.val ≤ facts.max_smem_bytes.val)
  · by_cases hr1 : res_tier <= 1#u32
    · simp only [hr1, ↓reduceIte, WP.spec_ok]; exact le_refl _
    · simp only [hr1, ↓reduceIte]
      have hrpos : res_tier.val > 0 := by scalar_tac
      step as ⟨half_smem, _⟩
      by_cases hlt : core.num.U32.saturating_sub half_smem facts.reserved_smem_per_cta < facts.max_smem_bytes
      · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [hlt, ↓reduceIte, WP.spec_ok]; exact le_refl _
  intro cap hcap
  simp only [WP.spec_ok]
  intro hle
  rw [u32_saturating_sub_val]; omega

@[step]
private theorem ampere_2cta_per_sm_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n warpgroups : Std.U32) (uses_tma : Bool) (stage_smem_bytes : Std.U32) :
    codegen.gemm.plan.ampere_2cta_per_sm req exec_family facts tile_m tile_n warpgroups uses_tma stage_smem_bytes ⦃ b =>
      b = true → exec_family = .AmpereAdaMmaSync ⦄ := by
  unfold codegen.gemm.plan.ampere_2cta_per_sm
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [↓reduceIte]
    cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    all_goals try (intro h; cases h)
    cases uses_tma
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hwg : warpgroups ≥ 2#u32
      · simp only [hwg, ↓reduceIte, lift, bind_ok]
        step as ⟨i2, _⟩; step as ⟨i3, _⟩
        by_cases hle : i2 ≤ i3
        · simp only [hle, ↓reduceIte]
          step as ⟨i7, _⟩
          intro _; trivial
        · simp only [hle, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [hwg, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h

/-- Valid weight-only `tile_m` predicate: `16`, `32`, `64` (ungated or `tcgen05`), or `128` (`tcgen05` only). -/
@[step]
private theorem weight_only_tile_m_ok_spec (tile_m : Std.U32) (is_gated tcgen05 : Bool) :
    codegen.gemm.plan.weight_only_tile_m_ok tile_m is_gated tcgen05 ⦃ b =>
      b = true → tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64 ∨ (tcgen05 = true ∧ tile_m.val = 128) ⦄ := by
  unfold codegen.gemm.plan.weight_only_tile_m_ok
  by_cases h16 : tile_m = 16#u32
  · simp only [h16, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inl rfl
  · simp only [h16, ↓reduceIte]
    by_cases h32 : tile_m = 32#u32
    · simp only [h32, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr (Or.inl rfl)
    · simp only [h32, ↓reduceIte]
      cases tcgen05
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases h64 : tile_m = 64#u32
        · simp only [h64, ↓reduceIte]
          cases is_gated <;> simp only [Bool.false_eq_true, WP.spec_ok]
          · intro _; exact Or.inr (Or.inr (Or.inl rfl))
          · intro h; cases h
        · simp only [h64, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte]
        by_cases h64 : tile_m = 64#u32
        · simp only [h64, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr (Or.inr (Or.inl rfl))
        · simp only [h64, ↓reduceIte, WP.spec_ok, decide_eq_true_eq]
          intro h128; exact Or.inr (Or.inr (Or.inr ⟨trivial, by rw [h128]; rfl⟩))

/-- Valid weight-only `tile_n` predicate: `64`, `128`, or ungated `32`. -/
@[step]
private theorem weight_only_tile_n_ok_spec (tile_n : Std.U32) (is_gated : Bool) :
    codegen.gemm.plan.weight_only_tile_n_ok tile_n is_gated ⦃ b =>
      b = true → tile_n.val = 32 ∨ tile_n.val = 64 ∨ tile_n.val = 128 ⦄ := by
  unfold codegen.gemm.plan.weight_only_tile_n_ok
  by_cases h64 : tile_n = 64#u32
  · simp only [h64, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr (Or.inl rfl)
  · simp only [h64, ↓reduceIte]
    by_cases h128 : tile_n = 128#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr (Or.inr rfl)
    · simp only [h128, ↓reduceIte]
      by_cases h32 : tile_n = 32#u32
      · simp only [h32, ↓reduceIte]
        cases is_gated <;> simp only [Bool.false_eq_true, WP.spec_ok]
        · intro _; exact Or.inl rfl
        · intro h; cases h
      · simp only [h32, ↓reduceIte, WP.spec_ok]; intro h; cases h

/-- Blackwell `tcgen05` weight-only route predicate (`BlackwellTcgen05Tmem` with `tile_n ≥ 64`). -/
@[step]
private theorem weight_only_uses_tcgen05_spec
    (family : codegen.legalize.NvidiaIsaFamily) (tile_n : Std.U32) :
    codegen.gemm.plan.weight_only_uses_tcgen05 family tile_n ⦃ b =>
      b = true ↔ (family = .BlackwellTcgen05Tmem ∧ 64 ≤ tile_n.val) ⦄ := by
  unfold codegen.gemm.plan.weight_only_uses_tcgen05
  cases family <;> simp [WP.spec_ok]

private theorem gemm_spec_bind_prod2 {α β γ : Type} {x : Result (α × β)} {f : α → β → Result γ}
    {P : α × β → Prop} {Q : γ → Prop}
    (hx : x ⦃ P ⦄) (hf : ∀ a b, P (a, b) → f a b ⦃ Q ⦄) :
    (do let (a, b) ← x; f a b) ⦃ Q ⦄ :=
  WP.spec_bind hx (fun ⟨a, b⟩ h => hf a b h)

/-- Blackwell `tcgen05` weight-only `SmemStorage` stage layout. -/
@[step]
private theorem weight_only_tcgen05_stage_layout_spec
    (tile_m tile_n tile_k : Std.U32) (htn : 1 ≤ tile_n.val) (htk : 1 ≤ tile_k.val) :
    codegen.gemm.plan.weight_only_tcgen05_stage_layout tile_m tile_n tile_k ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => t.2.2.1.val > 0 ∧ t.2.2.1.val % 1024 = 0 ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_stage_layout
  have hnew : rime_ptx.rime_cute.storage.SmemStorage.new 128#u32 =
      ok (.Ok { «end» := 0#u32, alignment := 128#u32 }) := by
    simp [rime_ptx.rime_cute.storage.SmemStorage.new]
  rw [hnew]
  simp only [bind_ok]
  let stage0 : rime_ptx.rime_cute.storage.SmemStorage := { «end» := 0#u32, alignment := 128#u32 }
  have hsok : PtxSmemStorageOk stage0 128 := ⟨rfl, by decide, by decide⟩
  apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec stage0 tile_n tile_k 2#u32 hsok)
  intro r1 stage1 hr1
  dsimp only at hr1
  cases r1 with
  | Err _ => simp only [WP.spec_ok]
  | Ok _ =>
    obtain ⟨_, hs1ok, hs1end, _⟩ := hr1
    apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec stage1 tile_m tile_k 2#u32 hs1ok)
    intro r2 stage2 hr2
    dsimp only at hr2
    cases r2 with
    | Err _ => simp only [WP.spec_ok]
    | Ok _ =>
      obtain ⟨_, _, hs2end, _⟩ := hr2
      apply WP.spec_bind (ptx_smem_storage_bytes_spec stage2)
      intro i hi
      apply WP.spec_bind (checked_align_up_spec i 1024#u32)
      intro o ho
      cases o with
      | none => simp only [WP.spec_ok]
      | some stage_stride =>
        obtain ⟨_, _, hss_ge, _, hss_mod⟩ := ho
        have h2 : (2#u32 : U32).val = 2 := rfl
        have hpos_prod : 1 ≤ tile_n.val * tile_k.val * (2#u32 : U32).val := by
          have := Nat.mul_pos htn htk; rw [h2]; omega
        have hal1 : tile_n.val * tile_k.val * (2#u32 : U32).val ≤
            Rime.Cute.alignUpNat (tile_n.val * tile_k.val * (2#u32 : U32).val) 128 :=
          Rime.Cute.alignUpNat_ge _ 128
        have hss_pos : stage_stride.val > 0 := by rw [hi] at hss_ge; omega
        by_cases hk64 : tile_k ≥ 64#u32 <;> simp only [hk64, ↓reduceIte, WP.spec_ok] <;>
          exact ⟨hss_pos, hss_mod⟩

private theorem u32_saturating_add_val (x y : Std.U32) :
    (core.num.U32.saturating_add x y).val = min U32.max (x.val + y.val) := by
  simp only [core.num.U32.saturating_add, UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U32_eq, UScalarTy.U32_numBits_eq]
  have hm : U32.max = 2 ^ 32 - 1 := by rw [U32.max_eq]; decide
  exact Nat.mod_eq_of_lt (by omega)

private def weightOnlyCtaSmemCap2Nat (facts : codegen.legalize.NvidiaTargetFacts) : ℕ :=
  let per_cta := facts.smem_per_sm.val / 2
  if per_cta ≤ facts.reserved_smem_per_cta.val then 0
  else min (per_cta - facts.reserved_smem_per_cta.val) facts.max_smem_bytes.val

private def weightOnlyTierCapNat (facts : codegen.legalize.NvidiaTargetFacts) (base : ℕ) : ℕ :=
  let cap2 := weightOnlyCtaSmemCap2Nat facts
  if 0 < cap2 ∧ base ≤ cap2 then cap2 else facts.max_smem_bytes.val

private theorem weightOnlyTierCapNat_le (facts : codegen.legalize.NvidiaTargetFacts) (base : ℕ) :
    weightOnlyTierCapNat facts base ≤ facts.max_smem_bytes.val := by
  unfold weightOnlyTierCapNat weightOnlyCtaSmemCap2Nat
  dsimp only
  split_ifs <;> omega

@[step]
private theorem weight_only_tcgen05_min_ep_rows_spec (tile_m : Std.U32) (htm : 16 ≤ tile_m.val) :
    codegen.gemm.plan.weight_only_tcgen05_min_ep_rows tile_m ⦃ r =>
      16 ≤ r.val ∧ r.val ≤ tile_m.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_min_ep_rows
  by_cases hgt : tile_m > 16#u32
  · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by scalar_tac⟩
  · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact ⟨htm, le_refl _⟩

/-- Shared `SmemStorage` trailer layout spec for Blackwell `tcgen05` `W`-as-`A` and weight-only grouped GEMM. -/
@[step]
private theorem grouped_tcgen05_trailer_layout_spec
    (tile_m ep_cols ep_rows ep_elem_bytes stages bars_per_stage groups : Std.U32) :
    codegen.gemm.plan.grouped_tcgen05_trailer_layout
      tile_m ep_cols ep_rows ep_elem_bytes stages bars_per_stage groups ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => ep_rows.val * ep_cols.val * ep_elem_bytes.val ≤ t.2.2.2.2.val ⦄ := by
  unfold codegen.gemm.plan.grouped_tcgen05_trailer_layout
  by_cases hs0 : stages = 0#u32
  · simp only [hs0, ↓reduceIte, WP.spec_ok]
  · simp only [hs0, ↓reduceIte]
    by_cases hg0 : groups = 0#u32
    · simp only [hg0, ↓reduceIte, WP.spec_ok]
    · simp only [hg0, ↓reduceIte]
      by_cases hep0 : ep_rows = 0#u32
      · simp only [hep0, ↓reduceIte, WP.spec_ok]
      · simp only [hep0, ↓reduceIte]
        step as ⟨bm, _⟩
        cases bm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, lift, bind_ok]
          cases U32.checked_mul stages bars_per_stage with
          | none => simp only [WP.spec_ok]
          | some mbar_stage =>
            dsimp only
            have hwtt : codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS.val = 2 := by
              simp [codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS]
            have hmul2 : codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS.val * 2 ≤ U32.max := by
              rw [hwtt, U32.max_eq]; decide
            step as ⟨i_turn, _⟩
            cases U32.checked_add mbar_stage i_turn with
            | none => simp only [WP.spec_ok]
            | some mbar_bars =>
              dsimp only
              cases U32.checked_mul mbar_bars 8#u32 with
              | none => simp only [WP.spec_ok]
              | some mbar_raw =>
                dsimp only
                cases U32.checked_add mbar_raw 16#u32 with
                | none => simp only [WP.spec_ok]
                | some mbar_bytes =>
                  dsimp only
                  cases U32.checked_add groups 1#u32 with
                  | none => simp only [WP.spec_ok]
                  | some prefix_len =>
                    dsimp only
                    have hnew : rime_ptx.rime_cute.storage.SmemStorage.new 128#u32 =
                        ok (.Ok { «end» := 0#u32, alignment := 128#u32 }) := by
                      simp [rime_ptx.rime_cute.storage.SmemStorage.new]
                    rw [hnew]
                    simp only [bind_ok]
                    let tail0 : rime_ptx.rime_cute.storage.SmemStorage := { «end» := 0#u32, alignment := 128#u32 }
                    have htok : PtxSmemStorageOk tail0 128 := ⟨rfl, by decide, by decide⟩
                    apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec tail0 ep_rows ep_cols ep_elem_bytes htok)
                    intro r1 tail1 hr1
                    dsimp only at hr1
                    cases r1 with
                    | Err _ => simp only [WP.spec_ok]
                    | Ok _ =>
                      obtain ⟨_, ht1ok, ht1end, _⟩ := hr1
                      apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec tail1 1#u32 mbar_bytes 1#u32 ht1ok)
                      intro r2 tail2 hr2
                      dsimp only at hr2
                      cases r2 with
                      | Err _ => simp only [WP.spec_ok]
                      | Ok _ =>
                        obtain ⟨_, ht2ok, ht2end, _⟩ := hr2
                        apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec tail2 prefix_len 1#u32 4#u32 ht2ok)
                        intro r3 tail3 hr3
                        dsimp only at hr3
                        cases r3 with
                        | Err _ => simp only [WP.spec_ok]
                        | Ok _ =>
                          obtain ⟨_, ht3ok, ht3end, _⟩ := hr3
                          apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec tail3 tile_m 1#u32 4#u32 ht3ok)
                          intro r4 tail4 hr4
                          dsimp only at hr4
                          cases r4 with
                          | Err _ => simp only [WP.spec_ok]
                          | Ok _ =>
                            obtain ⟨_, _, ht4end, _⟩ := hr4
                            apply WP.spec_bind (ptx_smem_storage_bytes_spec tail4)
                            intro i1 hi1
                            apply WP.spec_bind (checked_align_up_spec i1 1024#u32)
                            intro o5 ho5
                            cases o5 with
                            | none => simp only [WP.spec_ok]
                            | some trailer_bytes =>
                              simp only [WP.spec_ok]
                              obtain ⟨_, _, htb_ge, _, _⟩ := ho5
                              have hal1 : ep_rows.val * ep_cols.val * ep_elem_bytes.val ≤
                                  Rime.Cute.alignUpNat (ep_rows.val * ep_cols.val * ep_elem_bytes.val) 128 :=
                                Rime.Cute.alignUpNat_ge _ 128
                              rw [hi1] at htb_ge; omega

/-- Blackwell `tcgen05` weight-only `SmemStorage` trailer layout for an explicit `ep_rows`. -/
@[step]
private theorem weight_only_tcgen05_trailer_layout_for_ep_spec
    (tile_m tile_n ep_rows stages groups : Std.U32)
    (hep : 16 ≤ ep_rows.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_trailer_layout_for_ep tile_m tile_n ep_rows stages groups ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 4096 ≤ t.2.2.2.2.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_trailer_layout_for_ep
  apply WP.spec_mono (grouped_tcgen05_trailer_layout_spec tile_m tile_n ep_rows 4#u32 stages 2#u32 groups)
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok t =>
    have h4 : (4#u32 : U32).val = 4 := rfl
    have := Nat.mul_le_mul hep htn; rw [h4] at hr; omega

/-- Blackwell `tcgen05` weight-only `SmemStorage` trailer layout (`ep + mbar + prefix(G+1) + gather`). -/
@[step]
private theorem weight_only_tcgen05_trailer_layout_spec
    (tile_m tile_n stages groups : Std.U32)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_trailer_layout tile_m tile_n stages groups ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 4096 ≤ t.2.2.2.2.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_trailer_layout
  apply WP.spec_bind (weight_only_tcgen05_min_ep_rows_spec tile_m htm)
  intro min_ep ⟨hmin_lo, _⟩
  exact weight_only_tcgen05_trailer_layout_for_ep_spec tile_m tile_n min_ep stages groups hmin_lo htn

/-- Valid weight-only `tile_k` predicate: `32`, `64`, or (`tcgen05` only) `128`. -/
@[step]
private theorem weight_only_tile_k_ok_spec (tile_k : Std.U32) (tcgen05 : Bool) :
    codegen.gemm.plan.weight_only_tile_k_ok tile_k tcgen05 ⦃ b =>
      b = true → tile_k.val = 32 ∨ tile_k.val = 64 ∨ (tcgen05 = true ∧ tile_k.val = 128) ⦄ := by
  unfold codegen.gemm.plan.weight_only_tile_k_ok
  by_cases h32 : tile_k = 32#u32
  · simp only [h32, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inl rfl
  · simp only [h32, ↓reduceIte]
    by_cases h64 : tile_k = 64#u32
    · simp only [h64, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr (Or.inl rfl)
    · simp only [h64, ↓reduceIte]
      cases tcgen05
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte, WP.spec_ok, decide_eq_true_eq]
        intro h128; exact Or.inr (Or.inr ⟨trivial, by rw [h128]; rfl⟩)

set_option maxHeartbeats 800000 in
/-- A weight-only product's codes: 8 bits, 32 a scale (MXFP8), or 4 bits, 16 a scale (NVFP4). -/
@[step]
private theorem weight_only_codes_spec (s : codegen.gemm.plan.GemmScaleMode) :
    codegen.gemm.plan.weight_only_codes s ⦃ p => (p.1.val = 8 ∧ p.2.val = 32) ∨ (p.1.val = 4 ∧ p.2.val = 16) ⦄ := by
  unfold codegen.gemm.plan.weight_only_codes
  cases s <;> simp

@[step]
private theorem weight_only_warps_spec (tile_m tile_n : U32) :
    codegen.gemm.plan.weight_only_warps tile_m tile_n ⦃ t =>
      t.2.2.val = 128 ∨ t.2.2.val = 256 ⦄ := by
  unfold codegen.gemm.plan.weight_only_warps
  apply WP.spec_bind (Pₘ := fun (wm : Std.U32) => wm.val = 1 ∨ wm.val = 2)
  · by_cases hm : tile_m = 64#u32 <;> simp only [hm, ↓reduceIte, WP.spec_ok]
    · exact Or.inr rfl
    · exact Or.inl rfl
  intro wm hwm
  apply WP.spec_bind (Pₘ := fun (wn : Std.U32) => wm.val * wn.val = 4 ∨ wm.val * wn.val = 8)
  · by_cases hn : tile_n = 128#u32
    · simp only [hn, ↓reduceIte]
      by_cases hw1 : wm = 1#u32
      · simp only [hw1, ↓reduceIte, WP.spec_ok]
        right; rfl
      · simp only [hw1, ↓reduceIte, WP.spec_ok]
        have hne : wm.val ≠ 1 := fun h => hw1 (by scalar_tac)
        right; change wm.val * 4 = 8; omega
    · simp only [hn, ↓reduceIte, WP.spec_ok]
      rcases hwm with h | h
      · left; change wm.val * 4 = 4; omega
      · right; change wm.val * 4 = 8; omega
  intro wn hprod
  have h1 : wm.val * wn.val ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨i, hi⟩
  have h2 : i.val * 32 ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨i1, hi1⟩
  omega

@[step]
private theorem weight_only_stage_layout_spec
    (scale_mode : codegen.gemm.plan.GemmScaleMode) (tile_m tile_n tile_k : U32)
    (htm : tile_m.val ≤ 64) (htn : tile_n.val ≤ 128) (htk : tile_k.val ≤ 64) :
    codegen.gemm.plan.weight_only_stage_layout scale_mode tile_m tile_n tile_k ⦃ r =>
      r.1.val ≤ 8192 ∧ r.2.2.1.val ≤ 8192 ∧ r.2.2.2.2.val ≤ 2048 ⦄ := by
  unfold codegen.gemm.plan.weight_only_stage_layout
  have his : (match scale_mode with
      | .None => ok false | .StepScales1x128 => ok false | .BlockScaledMxFp8 => ok false
      | .BlockScaledNvFp4 => ok false | .WeightOnlyMxFp8 => ok false | .WeightOnlyNvFp4 => ok true)
      ⦃ _ => True ⦄ := by cases scale_mode <;> simp [WP.spec_ok]
  apply WP.spec_bind his; intro is_nvfp4 _
  step as ⟨code_bits, block, hcodes⟩
  have hcb : code_bits.val ≤ 8 := by rcases hcodes with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
  have hbl : 16 ≤ block.val := by rcases hcodes with ⟨_, h⟩ | ⟨_, h⟩ <;> omega
  have hmk : tile_m.val * tile_k.val ≤ 64 * 64 := Nat.mul_le_mul htm htk
  have h1 : tile_m.val * tile_k.val ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨i, hi⟩
  have h2 : i.val * 2 ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨a_bytes, hab⟩
  have hkc : tile_k.val * code_bits.val ≤ 64 * 8 := Nat.mul_le_mul htk hcb
  have h3 : tile_k.val * code_bits.val ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨i1, hi1⟩
  step as ⟨w_row_tile_bytes, hwr⟩
  have hwsb : (if is_nvfp4 then if w_row_tile_bytes = 32#u32 then ok 48#u32 else ok w_row_tile_bytes
      else ok w_row_tile_bytes) ⦃ b => b.val ≤ 64 ⦄ := by
    cases is_nvfp4
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; omega
    · simp only [↓reduceIte]
      by_cases h32 : w_row_tile_bytes = 32#u32
      · simp only [h32, ↓reduceIte, WP.spec_ok]; decide
      · simp only [h32, ↓reduceIte, WP.spec_ok]; omega
  apply WP.spec_bind hwsb; intro w_smem_row_bytes hwsr
  have hwc_hi : tile_n.val * w_smem_row_bytes.val ≤ 128 * 64 := Nat.mul_le_mul htn hwsr
  have h4 : tile_n.val * w_smem_row_bytes.val ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨w_codes_bytes, hwc⟩
  step as ⟨k_grps, hkg⟩
  have hkg_le : k_grps.val ≤ 4 := by
    rw [hkg]
    exact (Nat.div_le_div_left hbl (by norm_num)).trans (by omega)
  have hss : (if is_nvfp4
      then if k_grps = 4#u32 then ok 16#u32
           else if is_nvfp4 then ok k_grps else if k_grps = 2#u32 then ok 8#u32 else ok k_grps
      else if is_nvfp4 then ok k_grps else if k_grps = 2#u32 then ok 8#u32 else ok k_grps)
      ⦃ s => s.val ≤ 16 ⦄ := by
    cases is_nvfp4 <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · by_cases h2k : k_grps = 2#u32 <;> simp only [h2k, ↓reduceIte, WP.spec_ok] <;> scalar_tac
    · by_cases h4k : k_grps = 4#u32 <;> simp only [h4k, ↓reduceIte, WP.spec_ok] <;> scalar_tac
  apply WP.spec_bind hss; intro scale_slot_stride hsss
  have hws_hi : tile_n.val * scale_slot_stride.val ≤ 128 * 16 := Nat.mul_le_mul htn hsss
  have h5 : tile_n.val * scale_slot_stride.val ≤ U32.max := by rw [U32.max_eq]; omega
  step as ⟨w_scales_bytes, hws⟩
  exact ⟨by omega, by omega, by omega⟩

@[step]
private theorem weight_only_ctas_per_sm_spec
    (max_smem_bytes smem_bytes threads_per_block : U32) :
    codegen.gemm.plan.weight_only_ctas_per_sm max_smem_bytes smem_bytes threads_per_block ⦃ c =>
      1 ≤ c.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_ctas_per_sm
  by_cases h0 : smem_bytes = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
  · simp only [h0, ↓reduceIte]
    by_cases hlt : max_smem_bytes < smem_bytes
    · simp only [hlt, ↓reduceIte, WP.spec_ok]; decide
    · simp only [hlt, ↓reduceIte]
      have hmc : (if threads_per_block >= 320#u32 then ok 2#u32
          else if threads_per_block >= 256#u32 then ok 3#u32 else ok 4#u32) ⦃ m => 1 ≤ m.val ⦄ := by
        by_cases ht320 : threads_per_block >= 320#u32
        · simp only [ht320, ↓reduceIte, WP.spec_ok]; decide
        · simp only [ht320, ↓reduceIte]
          by_cases ht256 : threads_per_block >= 256#u32 <;> simp only [ht256, ↓reduceIte, WP.spec_ok] <;> decide
      apply WP.spec_bind hmc; intro max_ctas hmc1
      have hnz : smem_bytes.val ≠ 0 := by intro h; exact h0 (by scalar_tac)
      step as ⟨by_smem, _⟩
      by_cases hgt : by_smem > max_ctas
      · simp only [hgt, ↓reduceIte, WP.spec_ok]; omega
      · simp only [hgt, ↓reduceIte]
        by_cases hbz : by_smem = 0#u32
        · simp only [hbz, ↓reduceIte, WP.spec_ok]; decide
        · simp only [hbz, ↓reduceIte, WP.spec_ok]; scalar_tac

@[step]
private theorem weight_only_cta_occupancy_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (smem_bytes threads_per_block : U32) :
    codegen.gemm.plan.weight_only_cta_occupancy facts smem_bytes threads_per_block ⦃ c =>
      1 ≤ c.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_cta_occupancy
  simp only [lift, bind_ok]
  step as ⟨c, hc⟩
  exact hc

@[step]
private theorem weight_only_cta_smem_cap_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (c : U32) :
    codegen.gemm.plan.weight_only_cta_smem_cap facts c ⦃ cap =>
      cap.val ≤ facts.max_smem_bytes.val ∧
      (c.val = 2 → cap.val = weightOnlyCtaSmemCap2Nat facts) ⦄ := by
  unfold codegen.gemm.plan.weight_only_cta_smem_cap weightOnlyCtaSmemCap2Nat
  by_cases hc0 : c = 0#u32
  · simp only [hc0, ↓reduceIte, WP.spec_ok]
    exact ⟨Nat.zero_le _, fun h => by simp at h⟩
  · simp only [hc0, ↓reduceIte]
    have hcnz : c.val ≠ 0 := fun h => hc0 (by scalar_tac)
    step as ⟨per_cta, hpc⟩
    by_cases hle : per_cta <= facts.reserved_smem_per_cta
    · simp only [hle, ↓reduceIte, WP.spec_ok]
      refine ⟨Nat.zero_le _, fun hc2 => ?_⟩
      have hpc2 : facts.smem_per_sm.val / 2 ≤ facts.reserved_smem_per_cta.val := by
        rw [← hc2, ← hpc]; scalar_tac
      simp [hpc2]
    · simp only [hle, ↓reduceIte]
      have hsub : facts.reserved_smem_per_cta.val ≤ per_cta.val := by scalar_tac
      step as ⟨usable, hus⟩
      by_cases hlt : usable < facts.max_smem_bytes
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        refine ⟨by scalar_tac, fun hc2 => ?_⟩
        have hgt2 : ¬ (facts.smem_per_sm.val / 2 ≤ facts.reserved_smem_per_cta.val) := by
          rw [← hc2, ← hpc]; scalar_tac
        have hlt2 : usable.val < facts.max_smem_bytes.val := by scalar_tac
        simp only [hgt2, ↓reduceIte]; rw [← hc2, ← hpc]; omega
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        refine ⟨le_refl _, fun hc2 => ?_⟩
        have hgt2 : ¬ (facts.smem_per_sm.val / 2 ≤ facts.reserved_smem_per_cta.val) := by
          rw [← hc2, ← hpc]; scalar_tac
        have hge2 : facts.max_smem_bytes.val ≤ usable.val := by scalar_tac
        simp only [hgt2, ↓reduceIte]; rw [← hc2, ← hpc]; omega

@[step]
private theorem weight_only_tcgen05_packed_ring_loop0_spec
    (base_smem slot_bytes tier_cap p_stages : Std.U32)
    (hbs : base_smem.val ≤ tier_cap.val) :
    codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop0 base_smem slot_bytes tier_cap p_stages ⦃ p =>
      base_smem.val + p.2.2.val ≤ tier_cap.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop0
  apply loop.spec_decr_nat (fun (s : Std.U32) => s.val) (fun _ => True)
  · intro s _
    unfold codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop0.body
    by_cases hge : s ≥ 2#u32
    · simp only [hge, ↓reduceIte, lift, bind_ok]
      have hs1 : 1 ≤ s.val := by scalar_tac
      cases U32.checked_mul slot_bytes s with
      | none => step as ⟨s1, hs1_eq⟩; omega
      | some raw =>
        dsimp only
        apply WP.spec_bind (checked_align_up_spec raw 1024#u32)
        intro o1 _
        cases o1 with
        | none => step as ⟨s1, hs1_eq⟩; omega
        | some aligned =>
          dsimp only
          cases ha : U32.checked_add base_smem aligned with
          | none => step as ⟨s1, hs1_eq⟩; omega
          | some total =>
            have htot : total.val = base_smem.val + aligned.val := u32_checked_add_some_gemm ha
            dsimp only
            by_cases hle : total ≤ tier_cap
            · simp only [hle, ↓reduceIte, WP.spec_ok]
              have hle_val : total.val ≤ tier_cap.val := by scalar_tac
              omega
            · simp only [hle, ↓reduceIte]; step as ⟨s1, hs1_eq⟩; omega
    · simp only [hge, ↓reduceIte, WP.spec_ok]; simpa using hbs
  · trivial

@[step]
private theorem weight_only_tcgen05_packed_ring_loop1_spec
    (base_smem slot_bytes tier_cap p_stages : Std.U32)
    (hbs : base_smem.val ≤ tier_cap.val) :
    codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop1 base_smem slot_bytes tier_cap p_stages ⦃ p =>
      base_smem.val + p.2.2.val ≤ tier_cap.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop1
  apply loop.spec_decr_nat (fun (s : Std.U32) => s.val) (fun _ => True)
  · intro s _
    unfold codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop1.body
    by_cases hge : s ≥ 2#u32
    · simp only [hge, ↓reduceIte, lift, bind_ok]
      have hs1 : 1 ≤ s.val := by scalar_tac
      cases U32.checked_mul slot_bytes s with
      | none => step as ⟨s1, hs1_eq⟩; omega
      | some raw =>
        dsimp only
        apply WP.spec_bind (checked_align_up_spec raw 1024#u32)
        intro o1 _
        cases o1 with
        | none => step as ⟨s1, hs1_eq⟩; omega
        | some aligned =>
          dsimp only
          cases ha : U32.checked_add base_smem aligned with
          | none => step as ⟨s1, hs1_eq⟩; omega
          | some total =>
            have htot : total.val = base_smem.val + aligned.val := u32_checked_add_some_gemm ha
            dsimp only
            by_cases hle : total ≤ tier_cap
            · simp only [hle, ↓reduceIte, WP.spec_ok]
              have hle_val : total.val ≤ tier_cap.val := by scalar_tac
              omega
            · simp only [hle, ↓reduceIte]; step as ⟨s1, hs1_eq⟩; omega
    · simp only [hge, ↓reduceIte, WP.spec_ok]; simpa using hbs
  · trivial

@[step]
private theorem weight_only_tcgen05_packed_ring_spec
    (scale_mode : codegen.gemm.plan.GemmScaleMode) (req_k tile_n tile_k base_smem : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (hbs : base_smem.val ≤ facts.max_smem_bytes.val) :
    codegen.gemm.plan.weight_only_tcgen05_packed_ring scale_mode req_k tile_n tile_k base_smem facts ⦃ p =>
      base_smem.val + p.2.2.val ≤ weightOnlyTierCapNat facts base_smem.val ⦄ := by
  have hbase_tier : base_smem.val ≤ weightOnlyTierCapNat facts base_smem.val := by
    unfold weightOnlyTierCapNat; dsimp only; split_ifs with h
    · exact h.2
    · exact hbs
  have hrun (use0 : Bool) (htn_eq : tile_n.val = 128) (htk_ok : tile_k.val = 128 ∨ tile_k.val = 64) :
      (do
        let b1 ← core.num.U32.is_multiple_of req_k 64#u32
        if b1 = true then do
          let i ← tile_k / 2#u32
          let i1 ← tile_k / 16#u32
          let i2 ← i + i1
          let slot_bytes ← tile_n * i2
          let cap2 ← codegen.gemm.plan.weight_only_cta_smem_cap facts 2#u32
          let tier_cap ←
            if cap2 > 0#u32 then if base_smem ≤ cap2 then ok cap2 else ok facts.max_smem_bytes
            else ok facts.max_smem_bytes
          if base_smem >= tier_cap then ok (0#u32, 0#u32, 0#u32)
          else do
            let slack ← tier_cap - base_smem
            let smem_slots ← slack / slot_bytes
            let k_steps ← core.num.U32.div_ceil req_k tile_k
            let hw_cap ← codegen.prefetch.CP_ASYNC_PENDING + 1#u32
            let by_k ← if k_steps < hw_cap then ok k_steps else ok hw_cap
            let p_stages ← if smem_slots < by_k then ok smem_slots else ok by_k
            if use0 = true then
              codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop0 base_smem slot_bytes tier_cap p_stages
            else
              codegen.gemm.plan.weight_only_tcgen05_packed_ring_loop1 base_smem slot_bytes tier_cap p_stages
        else ok (0#u32, 0#u32, 0#u32))
      ⦃ p => base_smem.val + p.2.2.val ≤ weightOnlyTierCapNat facts base_smem.val ⦄ := by
    step as ⟨b1, _⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; simpa using hbase_tier
    · simp only [↓reduceIte]
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      have hi2_le : i.val + i1.val ≤ U32.max := by rw [U32.max_eq]; omega
      step as ⟨i2, hi2⟩
      have hsb_le : tile_n.val * i2.val ≤ U32.max := by rw [htn_eq, U32.max_eq]; omega
      step as ⟨slot_bytes, hsb⟩
      have hsb_pos : slot_bytes.val ≠ 0 := by rw [hsb, htn_eq]; omega
      have htk_nz : tile_k.val ≠ 0 := by omega
      step as ⟨cap2, _, hcap2_eq⟩
      have hc2v := hcap2_eq trivial
      apply WP.spec_bind (Pₘ := fun (tc : Std.U32) => tc.val = weightOnlyTierCapNat facts base_smem.val)
      · unfold weightOnlyTierCapNat
        by_cases hc2 : cap2 > 0#u32
        · simp only [hc2, ↓reduceIte]
          have hc2pos : 0 < weightOnlyCtaSmemCap2Nat facts := by rw [← hc2v]; scalar_tac
          by_cases hle : base_smem ≤ cap2
          · simp only [hle, ↓reduceIte, WP.spec_ok]
            have hle' : base_smem.val ≤ weightOnlyCtaSmemCap2Nat facts := by rw [← hc2v]; scalar_tac
            simp only [hc2pos, hle', and_self, ↓reduceIte]; exact hc2v
          · simp only [hle, ↓reduceIte, WP.spec_ok]
            have hgt' : ¬ (base_smem.val ≤ weightOnlyCtaSmemCap2Nat facts) := by rw [← hc2v]; scalar_tac
            simp only [hgt', and_false, ↓reduceIte]
        · simp only [hc2, ↓reduceIte, WP.spec_ok]
          have hc2zero : ¬ (0 < weightOnlyCtaSmemCap2Nat facts) := by rw [← hc2v]; scalar_tac
          simp only [hc2zero, false_and, ↓reduceIte]
      intro tier_cap htc_eq
      have hbs_tc : base_smem.val ≤ tier_cap.val := by rw [htc_eq]; exact hbase_tier
      by_cases hge : base_smem ≥ tier_cap
      · simp only [hge, ↓reduceIte, WP.spec_ok]; simpa using hbase_tier
      · simp only [hge, ↓reduceIte]
        step as ⟨slack, _⟩
        step as ⟨smem_slots, _⟩
        step as ⟨k_steps, _⟩
        have hcp : codegen.prefetch.CP_ASYNC_PENDING.val = 7 := by simp [codegen.prefetch.CP_ASYNC_PENDING]
        have hcp_fit : codegen.prefetch.CP_ASYNC_PENDING.val + 1 ≤ U32.max := by rw [hcp, U32.max_eq]; omega
        step as ⟨hw_cap, _⟩
        apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
        · split_ifs <;> simp only [WP.spec_ok]
        intro by_k _
        apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
        · split_ifs <;> simp only [WP.spec_ok]
        intro p_stages _
        cases use0
        · simp only [Bool.false_eq_true, ↓reduceIte]
          apply WP.spec_mono (weight_only_tcgen05_packed_ring_loop1_spec base_smem slot_bytes tier_cap p_stages hbs_tc)
          intro p hp; rw [← htc_eq]; exact hp
        · simp only [↓reduceIte]
          apply WP.spec_mono (weight_only_tcgen05_packed_ring_loop0_spec base_smem slot_bytes tier_cap p_stages hbs_tc)
          intro p hp; rw [← htc_eq]; exact hp
  unfold codegen.gemm.plan.weight_only_tcgen05_packed_ring
  cases scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals try simpa using hbase_tier
  cases htn : (tile_n != 128#u32)
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have htn_eq : tile_n.val = 128 := by
      have h : tile_n = 128#u32 := by simpa [bne] using htn
      rw [h]; rfl
    cases htk128 : (tile_k != 128#u32)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have htk_eq : tile_k.val = 128 := by
        have h : tile_k = 128#u32 := by simpa [bne] using htk128
        rw [h]; rfl
      simpa using hrun false htn_eq (Or.inl htk_eq)
    · simp only [↓reduceIte]
      cases htk64 : (tile_k != 64#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have htk_eq : tile_k.val = 64 := by
          have h : tile_k = 64#u32 := by simpa [bne] using htk64
          rw [h]; rfl
        simpa using hrun true htn_eq (Or.inr htk_eq)
      · simp only [↓reduceIte, WP.spec_ok]; simpa using hbase_tier
  · simp only [↓reduceIte, WP.spec_ok]; simpa using hbase_tier

@[step]
private theorem weight_only_tcgen05_resolved_layout_loop_spec
    (gsm : codegen.gemm.plan.GemmScaleMode) (req_k groups stages : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k min_ep min_ep_rel min_mbar min_pref min_gath min_trailer
      ring tier_cap1 min_p min_slot min_packed ep : Std.U32)
    (htn : 64 ≤ tile_n.val) (hmep : 16 ≤ min_ep.val)
    (hmtr : 4096 ≤ min_trailer.val)
    (htc_le : tier_cap1.val ≤ facts.max_smem_bytes.val)
    (hmin_fit : ring.val + min_trailer.val + min_packed.val ≤ tier_cap1.val) :
    codegen.gemm.plan.weight_only_tcgen05_resolved_layout_loop
      gsm req_k groups stages facts.target_sm facts.family facts.max_smem_bytes facts.smem_per_sm
      facts.reserved_smem_per_cta facts.max_tmem_columns facts.max_threads_per_block
      facts.resident_threads facts.resident_blocks facts.thread_registers facts.block_registers
      facts.multiprocessors facts.portable_cluster_ctas facts.hw_cluster_ctas
      facts.supports_tma facts.supports_pdl facts.supports_clc facts.supports_cta_group_2
      facts.supports_fp8 facts.supports_fp4 facts.supports_pingpong facts.ring
      tile_m tile_n tile_k min_ep min_ep_rel min_mbar min_pref min_gath min_trailer
      ring tier_cap1 min_p min_slot min_packed ep ⦃ res =>
      4096 ≤ res.2.2.2.2.2.1.val ∧
      ring.val + res.2.2.2.2.2.1.val + res.2.2.2.2.2.2.2.2.val ≤ tier_cap1.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_resolved_layout_loop
  apply loop.spec_decr_nat (fun (e : Std.U32) => e.val) (fun _ => True)
  · intro e _
    unfold codegen.gemm.plan.weight_only_tcgen05_resolved_layout_loop.body
    by_cases hgt : e > min_ep
    · simp only [hgt, ↓reduceIte]
      have hmin_lt : min_ep.val < e.val := by scalar_tac
      have he_gt : 16 < e.val := by omega
      have hdiv_lt : (e.val / 2) < e.val := Nat.div_lt_self (by omega) (by decide)
      step as ⟨bm, _⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨e1, he1⟩; omega
      · simp only [↓reduceIte]
        apply WP.spec_bind (weight_only_tcgen05_trailer_layout_for_ep_spec tile_m tile_n e stages groups (by omega) htn)
        intro r hr
        cases r with
        | Err _ => step as ⟨e1, he1⟩; omega
        | Ok t =>
          rcases t with ⟨ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes⟩
          dsimp only at hr
          change (do
            let o1 ← lift (U32.checked_add ring trailer_bytes)
            match o1 with
            | none => let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
            | some base =>
              if base ≤ tier_cap1 then
                let (ep_p, ep_slot, ep_packed) ←
                  codegen.gemm.plan.weight_only_tcgen05_packed_ring gsm req_k tile_n tile_k base
                    { target_sm := facts.target_sm, family := facts.family,
                      max_smem_bytes := facts.max_smem_bytes, smem_per_sm := facts.smem_per_sm,
                      reserved_smem_per_cta := facts.reserved_smem_per_cta,
                      max_tmem_columns := facts.max_tmem_columns,
                      max_threads_per_block := facts.max_threads_per_block,
                      resident_threads := facts.resident_threads,
                      resident_blocks := facts.resident_blocks,
                      thread_registers := facts.thread_registers,
                      block_registers := facts.block_registers,
                      multiprocessors := facts.multiprocessors,
                      portable_cluster_ctas := facts.portable_cluster_ctas,
                      hw_cluster_ctas := facts.hw_cluster_ctas,
                      supports_tma := facts.supports_tma, supports_pdl := facts.supports_pdl,
                      supports_clc := facts.supports_clc, supports_cta_group_2 := facts.supports_cta_group_2,
                      supports_fp8 := facts.supports_fp8, supports_fp4 := facts.supports_fp4,
                      supports_pingpong := facts.supports_pingpong, ring := facts.ring }
                if min_p < 2#u32 then
                  let o2 ← lift (U32.checked_add base ep_packed)
                  match o2 with
                  | none => let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
                  | some total =>
                    if total ≤ tier_cap1 then
                      ok (ControlFlow.done (e, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes, ep_p, ep_slot, ep_packed))
                    else let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
                else if ep_p ≥ 2#u32 then
                  let o2 ← lift (U32.checked_add base ep_packed)
                  match o2 with
                  | none => let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
                  | some total =>
                    if total ≤ tier_cap1 then
                      ok (ControlFlow.done (e, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes, ep_p, ep_slot, ep_packed))
                    else let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
                else let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
              else let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)) ⦃ _ ⦄
          simp only [lift, bind_ok]
          cases ha0 : U32.checked_add ring trailer_bytes with
          | none => step as ⟨e1, he1⟩; omega
          | some base =>
            have hbase : base.val = ring.val + trailer_bytes.val := u32_checked_add_some_gemm ha0
            by_cases hble : base ≤ tier_cap1
            · simp only [hble, ↓reduceIte]
              have hbase_max : base.val ≤ facts.max_smem_bytes.val := by
                have : base.val ≤ tier_cap1.val := by scalar_tac
                omega
              have hfacts_eta :
                  ({ target_sm := facts.target_sm, family := facts.family,
                     max_smem_bytes := facts.max_smem_bytes, smem_per_sm := facts.smem_per_sm,
                     reserved_smem_per_cta := facts.reserved_smem_per_cta,
                     max_tmem_columns := facts.max_tmem_columns,
                     max_threads_per_block := facts.max_threads_per_block,
                     resident_threads := facts.resident_threads,
                     resident_blocks := facts.resident_blocks,
                     thread_registers := facts.thread_registers,
                     block_registers := facts.block_registers,
                     multiprocessors := facts.multiprocessors,
                     portable_cluster_ctas := facts.portable_cluster_ctas,
                     hw_cluster_ctas := facts.hw_cluster_ctas,
                     supports_tma := facts.supports_tma, supports_pdl := facts.supports_pdl,
                     supports_clc := facts.supports_clc, supports_cta_group_2 := facts.supports_cta_group_2,
                     supports_fp8 := facts.supports_fp8, supports_fp4 := facts.supports_fp4,
                     supports_pingpong := facts.supports_pingpong, ring := facts.ring }
                    : codegen.legalize.NvidiaTargetFacts) = facts := by cases facts; rfl
              rw [hfacts_eta]
              apply WP.spec_bind (weight_only_tcgen05_packed_ring_spec gsm req_k tile_n tile_k base facts hbase_max)
              rintro ⟨ep_p, ep_slot, ep_packed⟩ _
              change ((if min_p < 2#u32 then
                match U32.checked_add base ep_packed with
                | none => do let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
                | some total =>
                  if total ≤ tier_cap1 then
                    ok (ControlFlow.done (e, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes, ep_p, ep_slot, ep_packed))
                  else do let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
              else if ep_p ≥ 2#u32 then
                match U32.checked_add base ep_packed with
                | none => do let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
                | some total =>
                  if total ≤ tier_cap1 then
                    ok (ControlFlow.done (e, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes, ep_p, ep_slot, ep_packed))
                  else do let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
              else do let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1))
                : Result (ControlFlow Std.U32 (Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32))) ⦃ _ ⦄
              by_cases hmp : min_p < 2#u32
              swap; rw [ite_eq_right hmp]
              by_cases hepp : ep_p ≥ 2#u32
              swap; · rw [ite_eq_right hepp]; step as ⟨e1, he1⟩; omega
              rw [ite_eq_left hepp]; swap; rw [ite_eq_left hmp]
              all_goals
                cases ha1 : U32.checked_add base ep_packed with
                | none => step as ⟨e1, he1⟩; omega
                | some total =>
                  have htot : total.val = base.val + ep_packed.val := u32_checked_add_some_gemm ha1
                  by_cases hle : total ≤ tier_cap1
                  · simp only [hle, ↓reduceIte, WP.spec_ok]
                    have : total.val ≤ tier_cap1.val := by scalar_tac
                    exact ⟨hr, by omega⟩
                  · simp only [hle, ↓reduceIte]
                    step as ⟨e1, he1⟩; omega
            · simp only [hble, ↓reduceIte]
              step as ⟨e1, he1⟩; omega
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact ⟨hmtr, hmin_fit⟩
  · trivial

@[step]
private theorem weight_only_tcgen05_resolved_layout_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (tile_m tile_n tile_k stages stage_stride : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_resolved_layout req (tile_m, tile_n, tile_k) stages stage_stride facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok lay =>
        4096 ≤ lay.trailer_bytes.val ∧
        stage_stride.val * stages.val + lay.trailer_bytes.val + lay.packed_ring_bytes.val ≤
          facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_resolved_layout
  apply WP.spec_bind (weight_only_tcgen05_min_ep_rows_spec tile_m htm)
  intro min_ep ⟨hmep, _⟩
  apply WP.spec_bind (weight_only_tcgen05_trailer_layout_for_ep_spec tile_m tile_n min_ep stages req.groups hmep htn)
  intro r hr
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok t =>
    rcases t with ⟨min_ep_rel, min_mbar, min_pref, min_gath, min_trailer⟩
    dsimp only at hr
    change ((do
      let o ← lift (U32.checked_mul stage_stride stages)
      match o with
      | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
      | some ring =>
        let o1 ← lift (U32.checked_add ring min_trailer)
        match o1 with
        | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
        | some min_base =>
          if min_base > facts.max_smem_bytes then
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
          else
            let cap2 ← codegen.gemm.plan.weight_only_cta_smem_cap facts 2#u32
            let tier_cap ←
              if cap2 > 0#u32 then if min_base ≤ cap2 then ok cap2 else ok facts.max_smem_bytes
              else ok facts.max_smem_bytes
            let (min_p, min_slot, min_packed) ←
              codegen.gemm.plan.weight_only_tcgen05_packed_ring req.scale_mode req.k tile_n tile_k min_base facts
            let (i, i1, i2, i3, i4, i5, i6, i7, i8) ←
              codegen.gemm.plan.weight_only_tcgen05_resolved_layout_loop
                req.scale_mode req.k req.groups stages facts.target_sm facts.family facts.max_smem_bytes
                facts.smem_per_sm facts.reserved_smem_per_cta facts.max_tmem_columns
                facts.max_threads_per_block facts.resident_threads facts.resident_blocks
                facts.thread_registers facts.block_registers facts.multiprocessors
                facts.portable_cluster_ctas facts.hw_cluster_ctas facts.supports_tma facts.supports_pdl
                facts.supports_clc facts.supports_cta_group_2 facts.supports_fp8 facts.supports_fp4
                facts.supports_pingpong facts.ring tile_m tile_n tile_k min_ep min_ep_rel min_mbar
                min_pref min_gath min_trailer ring tier_cap min_p min_slot min_packed tile_m
            ok (core.result.Result.Ok
              (codegen.gemm.plan.WeightOnlyTcgen05Layout.mk i i1 i2 i3 i4 i5 i6 i7 i8)))
      : Result (core.result.Result codegen.gemm.plan.WeightOnlyTcgen05Layout codegen.gemm.plan.GemmPlanError)) ⦃ _ ⦄
    simp only [lift, bind_ok]
    cases hm : U32.checked_mul stage_stride stages with
    | none => simp only [WP.spec_ok]
    | some ring =>
      have hring : ring.val = stage_stride.val * stages.val := u32_checked_mul_some_gemm hm
      dsimp only
      cases ha : U32.checked_add ring min_trailer with
      | none => simp only [WP.spec_ok]
      | some min_base =>
        have hmb : min_base.val = ring.val + min_trailer.val := u32_checked_add_some_gemm ha
        dsimp only
        by_cases hgt : min_base > facts.max_smem_bytes
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
        · simp only [hgt, ↓reduceIte]
          have hmb_le : min_base.val ≤ facts.max_smem_bytes.val := by scalar_tac
          step as ⟨cap2, _, hcap2_eq⟩
          have hc2v := hcap2_eq trivial
          apply WP.spec_bind (Pₘ := fun (tc : Std.U32) => tc.val = weightOnlyTierCapNat facts min_base.val)
          · unfold weightOnlyTierCapNat
            by_cases hc2 : cap2 > 0#u32
            · simp only [hc2, ↓reduceIte]
              have hc2pos : 0 < weightOnlyCtaSmemCap2Nat facts := by rw [← hc2v]; scalar_tac
              by_cases hle : min_base ≤ cap2
              · simp only [hle, ↓reduceIte, WP.spec_ok]
                have hle' : min_base.val ≤ weightOnlyCtaSmemCap2Nat facts := by rw [← hc2v]; scalar_tac
                simp only [hc2pos, hle', and_self, ↓reduceIte]; exact hc2v
              · simp only [hle, ↓reduceIte, WP.spec_ok]
                have hgt' : ¬ (min_base.val ≤ weightOnlyCtaSmemCap2Nat facts) := by rw [← hc2v]; scalar_tac
                simp only [hgt', and_false, ↓reduceIte]
            · simp only [hc2, ↓reduceIte, WP.spec_ok]
              have hc2zero : ¬ (0 < weightOnlyCtaSmemCap2Nat facts) := by rw [← hc2v]; scalar_tac
              simp only [hc2zero, false_and, ↓reduceIte]
          intro tier_cap htc_eq
          have htc_le : tier_cap.val ≤ facts.max_smem_bytes.val := by
            rw [htc_eq]; exact weightOnlyTierCapNat_le facts min_base.val
          apply WP.spec_bind (weight_only_tcgen05_packed_ring_spec req.scale_mode req.k tile_n tile_k min_base facts hmb_le)
          rintro ⟨min_p, min_slot, min_packed⟩ hpk
          dsimp only at hpk
          have hmin_fit : ring.val + min_trailer.val + min_packed.val ≤ tier_cap.val := by
            rw [htc_eq, ← hmb]; exact hpk
          apply WP.spec_bind (weight_only_tcgen05_resolved_layout_loop_spec
            req.scale_mode req.k req.groups stages facts tile_m tile_n tile_k min_ep min_ep_rel min_mbar
            min_pref min_gath min_trailer ring tier_cap min_p min_slot min_packed tile_m htn hmep hr htc_le hmin_fit)
          rintro ⟨i, i1, i2, i3, i4, i5, i6, i7, i8⟩ ⟨hi5_lo, hi5_fit⟩
          dsimp only at hi5_lo hi5_fit
          exact (WP.spec_ok _).mpr ⟨hi5_lo, by dsimp only; omega⟩

/-- Exact SMEM bytes for `stages` of a Blackwell `tcgen05` weight-only plan, bounded by `cap`. -/
@[step]
private theorem weight_only_tcgen05_smem_for_spec
    (tile_m tile_n stage_stride stages groups cap : Std.U32)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_smem_for tile_m tile_n stage_stride stages groups cap ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        1 ≤ stages.val ∧
        stage_stride.val * stages.val + gemmStageTrailerNat stages.val ≤ smem.val ∧
        smem.val ≤ cap.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_smem_for
  by_cases hss0 : stage_stride = 0#u32
  · simp only [hss0, ↓reduceIte, WP.spec_ok]
  · simp only [hss0, ↓reduceIte]
    by_cases hs0 : stages = 0#u32
    · simp only [hs0, ↓reduceIte, WP.spec_ok]
    · simp only [hs0, ↓reduceIte]
      have hs1 : 1 ≤ stages.val := by scalar_tac
      step as ⟨rt, hrt⟩
      cases rt with
      | Err _ => simp only [WP.spec_ok]
      | Ok t =>
        obtain ⟨_, _, _, _, trailer_bytes⟩ := t
        dsimp only at hrt ⊢
        change (do
          let o ← lift (U32.checked_mul stage_stride stages)
          match o with
          | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
          | some ring =>
            let o1 ← lift (U32.checked_add ring trailer_bytes)
            match o1 with
            | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
            | some smem_bytes =>
              if smem_bytes > cap then
                ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              else ok (core.result.Result.Ok smem_bytes)) ⦃ _ ⦄
        simp only [lift, bind_ok]
        cases hm : U32.checked_mul stage_stride stages with
        | none => simp only [WP.spec_ok]
        | some ring =>
          have hring : ring.val = stage_stride.val * stages.val := u32_checked_mul_some_gemm hm
          dsimp only
          cases ha : U32.checked_add ring trailer_bytes with
          | none => simp only [WP.spec_ok]
          | some smem =>
            have hsm : smem.val = ring.val + trailer_bytes.val := u32_checked_add_some_gemm ha
            dsimp only
            by_cases hgt : smem > cap
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              have htr : gemmStageTrailerNat stages.val ≤ trailer_bytes.val := by
                unfold gemmStageTrailerNat; split_ifs <;> omega
              exact ⟨hs1, by omega, by scalar_tac⟩

@[step]
private theorem weight_only_tcgen05_max_auto_stages_spec
    (req_k tile_k stage_stride cap : Std.U32) :
    codegen.gemm.plan.weight_only_tcgen05_max_auto_stages req_k tile_k stage_stride cap ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_max_auto_stages
  by_cases hs0 : stage_stride = 0#u32
  · simp only [hs0, ↓reduceIte, WP.spec_ok]
  simp only [hs0, ↓reduceIte]
  by_cases hk0 : tile_k = 0#u32
  · simp only [hk0, ↓reduceIte, WP.spec_ok]
  simp only [hk0, ↓reduceIte]
  have hs_nz : stage_stride.val ≠ 0 := by scalar_tac
  have hk_nz : tile_k.val ≠ 0 := by scalar_tac
  have hcp : codegen.prefetch.CP_ASYNC_PENDING.val = 7 := by simp [codegen.prefetch.CP_ASYNC_PENDING]
  have hcp_fit : codegen.prefetch.CP_ASYNC_PENDING.val + 1 ≤ U32.max := by rw [hcp, U32.max_eq]; omega
  step as ⟨hw_cap, _⟩
  step as ⟨by_smem, _⟩
  step as ⟨k_steps, _⟩
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro by_k _
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · split_ifs <;> simp only [WP.spec_ok]
  intro cap_k _
  split_ifs <;> simp only [WP.spec_ok]

/-- Fits Blackwell `tcgen05` weight-only stages in `min_s..=max_s` inside `cap`. -/
@[step]
private theorem weight_only_tcgen05_fit_in_cap_loop_spec
    (tile_m tile_n stage_stride groups cap min_s s : Std.U32)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_fit_in_cap_loop tile_m tile_n stage_stride groups cap min_s s ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧
        stage_stride.val * p.1.val + gemmStageTrailerNat p.1.val ≤ p.2.val ∧
        p.2.val ≤ cap.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_fit_in_cap_loop
  apply loop.spec_decr_nat (fun (s' : Std.U32) => s'.val) (fun _ => True)
  · intro s' _
    unfold codegen.gemm.plan.weight_only_tcgen05_fit_in_cap_loop.body
    by_cases hge : s' ≥ min_s
    · simp only [hge, ↓reduceIte]
      by_cases h1 : s' ≥ 1#u32
      · simp only [h1, ↓reduceIte]
        have hs1 : 1 ≤ s'.val := by scalar_tac
        apply WP.spec_bind (weight_only_tcgen05_smem_for_spec tile_m tile_n stage_stride s' groups cap htm htn)
        intro r hr
        cases r with
        | Ok smem => exact (WP.spec_ok _).mpr ⟨hr.1, hr.2.1, hr.2.2⟩
        | Err _ => step as ⟨s1, hs1_eq⟩; omega
      · simp only [h1, ↓reduceIte, WP.spec_ok]
    · simp only [hge, ↓reduceIte, WP.spec_ok]
  · trivial

@[step]
private theorem weight_only_tcgen05_fit_in_cap_spec
    (tile_m tile_n stage_stride groups cap min_s max_s : Std.U32)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_fit_in_cap tile_m tile_n stage_stride groups cap min_s max_s ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧
        stage_stride.val * p.1.val + gemmStageTrailerNat p.1.val ≤ p.2.val ∧
        p.2.val ≤ cap.val ⦄ :=
  weight_only_tcgen05_fit_in_cap_loop_spec tile_m tile_n stage_stride groups cap min_s max_s htm htn

@[step]
private theorem weight_only_tcgen05_fit_with_packed_ring_loop_spec
    (gsm : codegen.gemm.plan.GemmScaleMode) (req_k groups stage_stride cap : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) (tile_m tile_n tile_k s : Std.U32)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) (hcap : cap.val ≤ facts.max_smem_bytes.val) :
    codegen.gemm.plan.weight_only_tcgen05_fit_with_packed_ring_loop gsm req_k groups stage_stride cap facts tile_m tile_n tile_k s ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧
        stage_stride.val * p.1.val + gemmStageTrailerNat p.1.val ≤ p.2.val ∧
        p.2.val ≤ cap.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_fit_with_packed_ring_loop
  apply loop.spec_decr_nat (fun (s' : Std.U32) => s'.val) (fun _ => True)
  · intro s' _
    unfold codegen.gemm.plan.weight_only_tcgen05_fit_with_packed_ring_loop.body
    by_cases hge : s' ≥ 2#u32
    · simp only [hge, ↓reduceIte]
      have hs1 : 1 ≤ s'.val := by scalar_tac
      apply WP.spec_bind (weight_only_tcgen05_smem_for_spec tile_m tile_n stage_stride s' groups cap htm htn)
      intro r hr
      cases r with
      | Err _ => step as ⟨s1, hs1_eq⟩; omega
      | Ok smem =>
        have hsm_max : smem.val ≤ facts.max_smem_bytes.val := hr.2.2.trans hcap
        apply WP.spec_bind (weight_only_tcgen05_packed_ring_spec gsm req_k tile_n tile_k smem facts hsm_max)
        rintro ⟨p_stages, _, packed_bytes⟩ _
        show (if p_stages ≥ 2#u32 then _ else _) ⦃ _ ⦄
        by_cases hp : p_stages ≥ 2#u32
        · simp only [hp, ↓reduceIte, lift, bind_ok]
          cases U32.checked_add smem packed_bytes with
          | none => step as ⟨s1, hs1_eq⟩; omega
          | some total =>
            by_cases hle : total ≤ cap
            · simp only [hle, ↓reduceIte, WP.spec_ok]; exact ⟨hr.1, hr.2.1, hr.2.2⟩
            · simp only [hle, ↓reduceIte]; step as ⟨s1, hs1_eq⟩; omega
        · simp only [hp, ↓reduceIte]; step as ⟨s1, hs1_eq⟩; omega
    · simp only [hge, ↓reduceIte, WP.spec_ok]
  · trivial

@[step]
private theorem weight_only_tcgen05_fit_with_packed_ring_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (tile_m tile_n tile_k stage_stride cap : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) (hcap : cap.val ≤ facts.max_smem_bytes.val) :
    codegen.gemm.plan.weight_only_tcgen05_fit_with_packed_ring req (tile_m, tile_n, tile_k) stage_stride cap facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧
        stage_stride.val * p.1.val + gemmStageTrailerNat p.1.val ≤ p.2.val ∧
        p.2.val ≤ cap.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_fit_with_packed_ring
  step as ⟨s⟩
  exact weight_only_tcgen05_fit_with_packed_ring_loop_spec req.scale_mode req.k req.groups stage_stride cap facts tile_m tile_n tile_k s htm htn hcap

@[step]
private theorem weight_only_tcgen05_k_fits_with_packed_ring_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (tile_m tile_n tile_k cap : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) (htk : 1 ≤ tile_k.val)
    (hcap : cap.val ≤ facts.max_smem_bytes.val) :
    codegen.gemm.plan.weight_only_tcgen05_k_fits_with_packed_ring req tile_m tile_n tile_k cap facts ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_k_fits_with_packed_ring
  apply WP.spec_bind (weight_only_tcgen05_stage_layout_spec tile_m tile_n tile_k (by omega) htk)
  intro r _
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok t =>
    rcases t with ⟨_, _, stride, _⟩
    dsimp only
    simp only [lift, bind_ok]
    cases U32.checked_mul tile_m codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS with
    | none => exact (WP.spec_ok _).mpr trivial
    | some raw_cols =>
      apply WP.spec_bind (next_tmem_pow2_spec raw_cols)
      intro r1 _
      cases r1 with
      | Err _ => simp only [WP.spec_ok]
      | Ok tmem_cols =>
        by_cases hle : tmem_cols ≤ facts.max_tmem_columns
        · simp only [hle, ↓reduceIte]
          apply WP.spec_bind (weight_only_tcgen05_fit_with_packed_ring_spec req tile_m tile_n tile_k stride cap facts htm htn hcap)
          intro r2 _; cases r2 <;> simp [core.result.Result.is_ok, WP.spec_ok]
        · simp only [hle, ↓reduceIte, WP.spec_ok]

@[step]
private theorem weight_only_tcgen05_threads_spec (tile_n tile_k : Std.U32) :
    codegen.gemm.plan.weight_only_tcgen05_threads tile_n tile_k ⦃ tpb =>
      tpb.val = 320 ∨ tpb.val = 448 ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_threads
  by_cases hn : tile_n ≥ 128#u32
  · simp only [hn, ↓reduceIte]
    by_cases hk : tile_k ≥ 64#u32
    · simp only [hk, ↓reduceIte, WP.spec_ok]; right; simp [codegen.gemm.plan.WEIGHT_ONLY_TCGEN05_WIDE_THREADS]
    · simp only [hk, ↓reduceIte, WP.spec_ok]; left; simp [codegen.gemm.plan.WEIGHT_ONLY_TCGEN05_THREADS]
  · simp only [hn, ↓reduceIte, WP.spec_ok]; left; simp [codegen.gemm.plan.WEIGHT_ONLY_TCGEN05_THREADS]

/-- Blackwell `tcgen05` weight-only pipeline stage count (`≥ 1`, exact SMEM fit) and total SMEM bytes. -/
@[step]
private theorem weight_only_tcgen05_stages_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (tile_m tile_n tile_k stage_stride : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_stages req (tile_m, tile_n, tile_k) stage_stride facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧
        stage_stride.val * p.1.val + gemmStageTrailerNat p.1.val ≤ p.2.val ∧
        p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_stages
  have hfb :
      (do
        let max_s1 ← codegen.gemm.plan.weight_only_tcgen05_max_auto_stages req.k tile_k stage_stride facts.max_smem_bytes
        codegen.gemm.plan.weight_only_tcgen05_fit_in_cap tile_m tile_n stage_stride req.groups facts.max_smem_bytes 1#u32 max_s1) ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧
        stage_stride.val * p.1.val + gemmStageTrailerNat p.1.val ≤ p.2.val ∧
        p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
    step as ⟨max_s1⟩
    exact weight_only_tcgen05_fit_in_cap_spec tile_m tile_n stage_stride req.groups facts.max_smem_bytes 1#u32 max_s1 htm htn
  by_cases hreq : req.requested_stages > 0#u32
  · simp only [hreq, ↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Err _ => simp only [WP.spec_ok]
    | Ok smem => exact (WP.spec_ok _).mpr ⟨hr.1, hr.2.1, hr.2.2⟩
  · simp only [hreq, ↓reduceIte]
    step as ⟨cap2, hcap2_le, _⟩
    by_cases hc2 : cap2 > 0#u32
    · simp only [hc2, ↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_fit_with_packed_ring_spec req tile_m tile_n tile_k stage_stride cap2 facts htm htn hcap2_le)
      intro r hr
      cases r with
      | Ok p => exact (WP.spec_ok _).mpr ⟨hr.1, hr.2.1, hr.2.2.trans hcap2_le⟩
      | Err _ =>
        step as ⟨max_s2⟩
        step as ⟨r1, hr1⟩
        cases r1 with
        | Ok p => exact (WP.spec_ok _).mpr ⟨hr1.1, hr1.2.1, hr1.2.2.trans hcap2_le⟩
        | Err _ => exact hfb
    · simp only [hc2, ↓reduceIte]; exact hfb

/-- Blackwell `tcgen05` weight-only SMEM + TMEM fit check terminates cleanly for legal `(tile_m, tile_n, tile_k)`. -/
@[step]
private theorem weight_only_tcgen05_k_fits_spec
    (tile_m tile_n tile_k groups cap max_tmem_columns requested_stages min_s : Std.U32)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) (htk : 1 ≤ tile_k.val) :
    codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n tile_k groups cap
      max_tmem_columns requested_stages min_s ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_k_fits
  apply WP.spec_bind (weight_only_tcgen05_stage_layout_spec tile_m tile_n tile_k (by omega) htk)
  intro r _
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok t =>
    rcases t with ⟨_, _, stride, _⟩
    dsimp only
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · by_cases hreq : requested_stages > 0#u32
      · simp only [hreq, ↓reduceIte]
        step as ⟨r1, _⟩
        cases r1 <;> simp [core.result.Result.is_ok, WP.spec_ok]
      · simp only [hreq, ↓reduceIte]
        step as ⟨r1, _⟩
        cases r1 <;> simp [core.result.Result.is_ok, WP.spec_ok]
    intro smem_ok _
    cases smem_ok
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, lift, bind_ok]
      cases U32.checked_mul tile_m codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS with
      | none => simp only [WP.spec_ok]
      | some raw_cols =>
        apply WP.spec_bind (next_tmem_pow2_spec raw_cols)
        intro r2 _
        cases r2 <;> simp only [WP.spec_ok]

@[step]
private theorem weight_only_tcgen05_pick_k_in_cap_spec
    (tile_m tile_n : Std.U32) (req : codegen.gemm.plan.GemmPlanRequest)
    (cap max_tmem req_s min_s : Std.U32) (try_32 : Bool)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n req cap max_tmem req_s min_s try_32 ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap
  have h32 :
      (if try_32 = true then do
        let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups cap max_tmem req_s min_s
        if b = true then ok 32#u32 else ok 0#u32
       else ok 0#u32) ⦃ _ => True ⦄ := by
    cases try_32
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_k_fits_spec tile_m tile_n 32#u32 req.groups cap max_tmem req_s min_s htm htn (by decide))
      intro b _; cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  have h64 :
      (if req.k ≥ 64#u32 then do
        let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 64#u32 req.groups cap max_tmem req_s min_s
        if b = true then ok 64#u32 else
          if try_32 = true then do
            let b1 ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups cap max_tmem req_s min_s
            if b1 = true then ok 32#u32 else ok 0#u32
          else ok 0#u32
       else
        if try_32 = true then do
          let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups cap max_tmem req_s min_s
          if b = true then ok 32#u32 else ok 0#u32
        else ok 0#u32) ⦃ _ => True ⦄ := by
    by_cases hk64 : req.k ≥ 64#u32
    · simp only [hk64, ↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_k_fits_spec tile_m tile_n 64#u32 req.groups cap max_tmem req_s min_s htm htn (by decide))
      intro b _; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact h32
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hk64, ↓reduceIte]; exact h32
  by_cases hc0 : cap = 0#u32
  · simp only [hc0, ↓reduceIte, WP.spec_ok]
  · simp only [hc0, ↓reduceIte]
    by_cases hk128 : req.k ≥ 128#u32
    · simp only [hk128, ↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_k_fits_spec tile_m tile_n 128#u32 req.groups cap max_tmem req_s min_s htm htn (by decide))
      intro b _; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact h64
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hk128, ↓reduceIte]; exact h64

/-- Widest fitting `tile_k` search for Blackwell `tcgen05` weight-only terminates cleanly. -/
@[step]
private theorem weight_only_tcgen05_pick_k_spec
    (tile_m tile_n : Std.U32)
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 16 ≤ tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_pick_k tile_m tile_n req facts ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_pick_k
  step as ⟨cap2, hcap2_le, _⟩
  by_cases hrk : req.requested_tile_k > 0#u32
  · simp only [hrk, ↓reduceIte]
    have htk1 : 1 ≤ req.requested_tile_k.val := by scalar_tac
    apply WP.spec_bind (weight_only_tcgen05_k_fits_spec tile_m tile_n req.requested_tile_k req.groups
      facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32 htm htn htk1)
    intro b _; cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [hrk, ↓reduceIte]
    have hpref :
        (if req.requested_stages = 0#u32 then
           if cap2 > 0#u32 then
             if tile_n = 128#u32 then do
               let (gsm1, b) ← match req.scale_mode with
                 | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
                 | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
                 | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
                 | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
                 | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
                 | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, true)
               let b1 ← if b = true then core.num.U32.is_multiple_of req.k 64#u32 else ok false
               ok (gsm1, b1)
             else ok (req.scale_mode, false)
           else ok (req.scale_mode, false)
         else ok (req.scale_mode, false)) ⦃ _ => True ⦄ := by
      by_cases h1 : req.requested_stages = 0#u32
      · simp only [h1, ↓reduceIte]
        by_cases h2 : cap2 > 0#u32
        · simp only [h2, ↓reduceIte]
          by_cases h3 : tile_n = 128#u32
          · simp only [h3, ↓reduceIte]
            cases req.scale_mode with
            | WeightOnlyNvFp4 =>
              simp only [bind_ok]
              show (do let b1 ← if true = true then core.num.U32.is_multiple_of req.k 64#u32 else ok false
                       ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, b1)) ⦃ _ => True ⦄
              simp only [↓reduceIte]
              step as ⟨_, _⟩
            | _ =>
              simp only [bind_ok]
              show (do let b1 ← if false = true then core.num.U32.is_multiple_of req.k 64#u32 else ok false
                       ok (_, b1)) ⦃ _ => True ⦄
              simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
          · simp only [h3, ↓reduceIte, WP.spec_ok]
        · simp only [h2, ↓reduceIte, WP.spec_ok]
      · simp only [h1, ↓reduceIte, WP.spec_ok]
    apply WP.spec_bind hpref
    rintro ⟨gsm, prefer_packed⟩ _
    show (if prefer_packed = true then _ else _) ⦃ _ => True ⦄
    have hfallback :
        (do
          let k1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
            { req with scale_mode := gsm } cap2 facts.max_tmem_columns req.requested_stages 2#u32 false
          if k1 > 0#u32 then ok k1
          else do
            let k2 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
              { req with scale_mode := gsm } facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 2#u32 true
            if k2 > 0#u32 then ok k2
            else if req.requested_stages = 0#u32 then do
              let k3 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
                { req with scale_mode := gsm } facts.max_smem_bytes facts.max_tmem_columns 0#u32 1#u32 false
              if k3 > 0#u32 then ok k3
              else do
                let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
                  facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
                if b = true then ok 32#u32 else ok 0#u32
            else do
              let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
                facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
              if b = true then ok 32#u32 else ok 0#u32) ⦃ _ => True ⦄ := by
      have hlast :
          (do
            let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
              facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
            if b = true then ok 32#u32 else ok 0#u32) ⦃ _ => True ⦄ := by
        apply WP.spec_bind (weight_only_tcgen05_k_fits_spec tile_m tile_n 32#u32 req.groups
          facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32 htm htn (by decide))
        intro b _; cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      apply WP.spec_bind (weight_only_tcgen05_pick_k_in_cap_spec tile_m tile_n { req with scale_mode := gsm }
        cap2 facts.max_tmem_columns req.requested_stages 2#u32 false htm htn)
      intro k1 _
      by_cases hk1 : k1 > 0#u32
      · simp only [hk1, ↓reduceIte, WP.spec_ok]
      · simp only [hk1, ↓reduceIte]
        apply WP.spec_bind (weight_only_tcgen05_pick_k_in_cap_spec tile_m tile_n { req with scale_mode := gsm }
          facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 2#u32 true htm htn)
        intro k2 _
        by_cases hk2 : k2 > 0#u32
        · simp only [hk2, ↓reduceIte, WP.spec_ok]
        · simp only [hk2, ↓reduceIte]
          by_cases hrs0 : req.requested_stages = 0#u32
          · simp only [hrs0, ↓reduceIte]
            apply WP.spec_bind (weight_only_tcgen05_pick_k_in_cap_spec tile_m tile_n { req with scale_mode := gsm }
              facts.max_smem_bytes facts.max_tmem_columns 0#u32 1#u32 false htm htn)
            intro k3 _
            by_cases hk3 : k3 > 0#u32
            · simp only [hk3, ↓reduceIte, WP.spec_ok]
            · simp only [hk3, ↓reduceIte]; simpa [hrs0] using hlast
          · simp only [hrs0, ↓reduceIte]; exact hlast
    have h64_packed :
        (if req.k ≥ 64#u32 then do
           let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits_with_packed_ring
             { req with scale_mode := gsm } tile_m tile_n 64#u32 cap2 facts
           if b = true then ok 64#u32 else do
             let k1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
               { req with scale_mode := gsm } cap2 facts.max_tmem_columns req.requested_stages 2#u32 false
             if k1 > 0#u32 then ok k1
             else do
               let k2 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
                 { req with scale_mode := gsm } facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 2#u32 true
               if k2 > 0#u32 then ok k2
               else if req.requested_stages = 0#u32 then do
                 let k3 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
                   { req with scale_mode := gsm } facts.max_smem_bytes facts.max_tmem_columns 0#u32 1#u32 false
                 if k3 > 0#u32 then ok k3
                 else do
                   let b1 ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
                     facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
                   if b1 = true then ok 32#u32 else ok 0#u32
               else do
                 let b1 ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
                   facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
                 if b1 = true then ok 32#u32 else ok 0#u32
         else do
           let k1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
             { req with scale_mode := gsm } cap2 facts.max_tmem_columns req.requested_stages 2#u32 false
           if k1 > 0#u32 then ok k1
           else do
             let k2 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
               { req with scale_mode := gsm } facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 2#u32 true
             if k2 > 0#u32 then ok k2
             else if req.requested_stages = 0#u32 then do
               let k3 ← codegen.gemm.plan.weight_only_tcgen05_pick_k_in_cap tile_m tile_n
                 { req with scale_mode := gsm } facts.max_smem_bytes facts.max_tmem_columns 0#u32 1#u32 false
               if k3 > 0#u32 then ok k3
               else do
                 let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
                   facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
                 if b = true then ok 32#u32 else ok 0#u32
             else do
               let b ← codegen.gemm.plan.weight_only_tcgen05_k_fits tile_m tile_n 32#u32 req.groups
                 facts.max_smem_bytes facts.max_tmem_columns req.requested_stages 1#u32
               if b = true then ok 32#u32 else ok 0#u32) ⦃ _ => True ⦄ := by
      by_cases hk64 : req.k ≥ 64#u32
      · simp only [hk64, ↓reduceIte]
        apply WP.spec_bind (weight_only_tcgen05_k_fits_with_packed_ring_spec
          { req with scale_mode := gsm } tile_m tile_n 64#u32 cap2 facts htm htn (by decide) hcap2_le)
        intro b _
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hfallback
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [hk64, ↓reduceIte]; exact hfallback
    cases prefer_packed
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact hfallback
    · simp only [↓reduceIte]
      by_cases hk128 : req.k ≥ 128#u32
      · simp only [hk128, ↓reduceIte]
        apply WP.spec_bind (weight_only_tcgen05_k_fits_with_packed_ring_spec
          { req with scale_mode := gsm } tile_m tile_n 128#u32 cap2 facts htm htn (by decide) hcap2_le)
        intro b _
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact h64_packed
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [hk128, ↓reduceIte]; exact h64_packed

/-- Widest fitting `(tile_m, tile_k)` search at fixed `tile_n` for Blackwell `tcgen05` weight-only. -/
@[step]
private theorem weight_only_tcgen05_pick_for_n_spec
    (pref_m tile_n : Std.U32)
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (hrm : req.requested_tile_m > 0#u32 → 16 ≤ req.requested_tile_m.val) (htn : 64 ≤ tile_n.val) :
    codegen.gemm.plan.weight_only_tcgen05_pick_for_n pref_m tile_n req facts ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.weight_only_tcgen05_pick_for_n
  have h16 :
      (do
        let tk ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
        if tk > 0#u32 then ok (16#u32, tk) else ok (0#u32, 0#u32)) ⦃ _ => True ⦄ := by
    apply WP.spec_bind (weight_only_tcgen05_pick_k_spec 16#u32 tile_n req facts (by decide) htn)
    intro tk _; split_ifs <;> simp only [WP.spec_ok]
  have h32 :
      (if pref_m ≥ 32#u32 then do
        let tk ← codegen.gemm.plan.weight_only_tcgen05_pick_k 32#u32 tile_n req facts
        if tk > 0#u32 then ok (32#u32, tk) else do
          let tk1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
          if tk1 > 0#u32 then ok (16#u32, tk1) else ok (0#u32, 0#u32)
       else do
        let tk ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
        if tk > 0#u32 then ok (16#u32, tk) else ok (0#u32, 0#u32)) ⦃ _ => True ⦄ := by
    by_cases h3 : pref_m ≥ 32#u32
    · simp only [h3, ↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_pick_k_spec 32#u32 tile_n req facts (by decide) htn)
      intro tk _; by_cases htk : tk > 0#u32
      · simp only [htk, ↓reduceIte, WP.spec_ok]
      · simp only [htk, ↓reduceIte]; exact h16
    · simp only [h3, ↓reduceIte]; exact h16
  have h64 :
      (if pref_m ≥ 64#u32 then do
        let tk ← codegen.gemm.plan.weight_only_tcgen05_pick_k 64#u32 tile_n req facts
        if tk > 0#u32 then ok (64#u32, tk) else
          if pref_m ≥ 32#u32 then do
            let tk1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k 32#u32 tile_n req facts
            if tk1 > 0#u32 then ok (32#u32, tk1) else do
              let tk2 ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
              if tk2 > 0#u32 then ok (16#u32, tk2) else ok (0#u32, 0#u32)
          else do
            let tk1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
            if tk1 > 0#u32 then ok (16#u32, tk1) else ok (0#u32, 0#u32)
       else if pref_m ≥ 32#u32 then do
        let tk ← codegen.gemm.plan.weight_only_tcgen05_pick_k 32#u32 tile_n req facts
        if tk > 0#u32 then ok (32#u32, tk) else do
          let tk1 ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
          if tk1 > 0#u32 then ok (16#u32, tk1) else ok (0#u32, 0#u32)
       else do
        let tk ← codegen.gemm.plan.weight_only_tcgen05_pick_k 16#u32 tile_n req facts
        if tk > 0#u32 then ok (16#u32, tk) else ok (0#u32, 0#u32)) ⦃ _ => True ⦄ := by
    by_cases h6 : pref_m ≥ 64#u32
    · simp only [h6, ↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_pick_k_spec 64#u32 tile_n req facts (by decide) htn)
      intro tk _; by_cases htk : tk > 0#u32
      · simp only [htk, ↓reduceIte, WP.spec_ok]
      · simp only [htk, ↓reduceIte]; exact h32
    · simp only [h6, ↓reduceIte]; exact h32
  by_cases hreq : req.requested_tile_m > 0#u32
  · simp only [hreq, ↓reduceIte]
    apply WP.spec_bind (weight_only_tcgen05_pick_k_spec req.requested_tile_m tile_n req facts (hrm hreq) htn)
    intro tk _; split_ifs <;> simp only [WP.spec_ok]
  · simp only [hreq, ↓reduceIte]
    by_cases h128 : pref_m ≥ 128#u32
    · simp only [h128, ↓reduceIte]
      apply WP.spec_bind (weight_only_tcgen05_pick_k_spec 128#u32 tile_n req facts (by decide) htn)
      intro tk _; by_cases htk : tk > 0#u32
      · simp only [htk, ↓reduceIte, WP.spec_ok]
      · simp only [htk, ↓reduceIte]; exact h64
    · simp only [h128, ↓reduceIte]; exact h64

/-- A weight-only grouped GEMM's tile: `16|32|64` (or `128` on `tcgen05`) rows, `32|64|128` columns, `32|64` (or `128` on `tcgen05`) steps. -/
@[step]
private theorem weight_only_tile_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.weight_only_tile req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        (t.1.val = 16 ∨ t.1.val = 32 ∨ t.1.val = 64 ∨
          (facts.family = .BlackwellTcgen05Tmem ∧ 64 ≤ t.2.1.val ∧ t.1.val = 128)) ∧
        (t.2.1.val = 32 ∨ t.2.1.val = 64 ∨ t.2.1.val = 128) ∧
        (t.2.2.val = 32 ∨ t.2.2.val = 64 ∨
          (facts.family = .BlackwellTcgen05Tmem ∧ 64 ≤ t.2.1.val ∧ t.2.2.val = 128)) ⦄ := by
  unfold codegen.gemm.plan.weight_only_tile
  step as ⟨is_gated, _⟩
  have hact_g : (if req.m < req.groups then ok req.m else ok req.groups) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind hact_g
  intro i _
  simp only [lift, bind_ok]
  apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaTargetFacts × Bool) => p.1 = facts)
  · by_cases hn128 : req.n ≥ 128#u32
    · simp only [hn128, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
      · by_cases hsm : facts.max_smem_bytes ≥ 65536#u32
        · simp only [hsm, ↓reduceIte]
          step as ⟨i1, _⟩
          step as ⟨i3, _⟩
          step as ⟨i5, _⟩
        · simp only [hsm, ↓reduceIte, WP.spec_ok]
      intro _ _
      simp only [WP.spec_ok]
    · simp only [hn128, ↓reduceIte, WP.spec_ok]
  rintro ⟨facts1, wide_n_ok⟩ hf1
  dsimp only at hf1
  subst facts1
  apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaIsaFamily × Bool) => p.1 = facts.family)
  · cases facts.family <;> simp only [WP.spec_ok]
  rintro ⟨nif, is_blackwell_tc⟩ hnif
  dsimp only at hnif
  subst nif
  have htn_s :
      (if req.requested_tile_n > 0#u32 then ok req.requested_tile_n
       else if is_gated = true then
         if wide_n_ok = true then ok 128#u32 else ok 64#u32
       else if wide_n_ok = true then ok 128#u32
       else if is_blackwell_tc = true then ok 64#u32
       else if req.n > 32#u32 then ok 64#u32 else ok 32#u32) ⦃ _ => True ⦄ := by
    split_ifs <;> simp only [WP.spec_ok]
  apply WP.spec_bind htn_s
  intro pref_n _
  step as ⟨bn_ok, hbn_ok⟩
  cases bn_ok
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have hpn_pos : 0 < pref_n.val := by
      rcases hbn_ok rfl with h | h | h <;> omega
    step as ⟨tcgen05, htc⟩
    have hsm16 :
        (do
          let i3 ← core.num.U32.saturating_mul req.groups 16#u32
          if req.m > i3 then ok 32#u32 else ok 16#u32) ⦃ _ => True ⦄ := by
      step as ⟨i3, _⟩; split_ifs <;> simp only [WP.spec_ok]
    have hnv_m :
        (if tcgen05 = true then do
           let (gsm1, b1) ← match req.scale_mode with
             | .None => ok (codegen.gemm.plan.GemmScaleMode.None, false)
             | .StepScales1x128 => ok (codegen.gemm.plan.GemmScaleMode.StepScales1x128, false)
             | .BlockScaledMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledMxFp8, false)
             | .BlockScaledNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.BlockScaledNvFp4, false)
             | .WeightOnlyMxFp8 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyMxFp8, false)
             | .WeightOnlyNvFp4 => ok (codegen.gemm.plan.GemmScaleMode.WeightOnlyNvFp4, true)
           let i2 ←
             if b1 = true then do
               let i3 ← core.num.U32.saturating_mul req.groups 32#u32
               if req.m ≥ i3 then
                 if req.k ≥ 64#u32 then do
                   let i4 ← codegen.gemm.plan.weight_only_cta_smem_cap { facts with family := facts.family } 2#u32
                   if i4 > 0#u32 then do
                     let b2 ← codegen.gemm.plan.weight_only_tcgen05_k_fits 64#u32 pref_n 64#u32 req.groups i4
                       facts.max_tmem_columns req.requested_stages 2#u32
                     if b2 = true then ok 64#u32
                     else do
                       let i5 ← core.num.U32.saturating_mul req.groups 16#u32
                       if req.m > i5 then ok 32#u32 else ok 16#u32
                   else do
                     let i5 ← core.num.U32.saturating_mul req.groups 16#u32
                     if req.m > i5 then ok 32#u32 else ok 16#u32
                 else do
                   let i4 ← core.num.U32.saturating_mul req.groups 16#u32
                   if req.m > i4 then ok 32#u32 else ok 16#u32
               else do
                 let i4 ← core.num.U32.saturating_mul req.groups 16#u32
                 if req.m > i4 then ok 32#u32 else ok 16#u32
             else do
               let i3 ← core.num.U32.saturating_mul req.groups 16#u32
               if req.m > i3 then ok 32#u32 else ok 16#u32
           ok (gsm1, i2)
         else do
           let i2 ← core.num.U32.saturating_mul req.groups 16#u32
           let i3 ← if req.m > i2 then ok 32#u32 else ok 16#u32
           ok (req.scale_mode, i3)) ⦃ _ => True ⦄ := by
      cases htc_v : tcgen05
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨i2, _⟩
        apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
        · split_ifs <;> simp only [WP.spec_ok]
        intro _ _; simp only [WP.spec_ok]
      · simp only [↓reduceIte]
        have hpn64 : 64 ≤ pref_n.val := (htc.mp htc_v).2
        apply WP.spec_bind (Pₘ := fun (_ : codegen.gemm.plan.GemmScaleMode × Bool) => True)
        · cases req.scale_mode <;> simp only [WP.spec_ok]
        rintro ⟨gsm1, b1⟩ _
        apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
        · cases b1
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hsm16
          · simp only [↓reduceIte]
            step as ⟨i3, _⟩
            by_cases hm32 : req.m ≥ i3
            · simp only [hm32, ↓reduceIte]
              by_cases hk64 : req.k ≥ 64#u32
              · simp only [hk64, ↓reduceIte]
                step as ⟨i4, _⟩
                by_cases hi4 : i4 > 0#u32
                · simp only [hi4, ↓reduceIte]
                  apply WP.spec_bind (weight_only_tcgen05_k_fits_spec 64#u32 pref_n 64#u32 req.groups i4
                    facts.max_tmem_columns req.requested_stages 2#u32 (by decide) hpn64 (by decide))
                  intro b2 _
                  cases b2
                  · simp only [Bool.false_eq_true, ↓reduceIte]; exact hsm16
                  · simp only [↓reduceIte, WP.spec_ok]
                · simp only [hi4, ↓reduceIte]; exact hsm16
              · simp only [hk64, ↓reduceIte]; exact hsm16
            · simp only [hm32, ↓reduceIte]; exact hsm16
        intro _ _; simp only [WP.spec_ok]
    apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmScaleMode × Std.U32) =>
      req.requested_tile_m > 0#u32 → p.2 = req.requested_tile_m)
    · by_cases hrm : req.requested_tile_m > 0#u32
      · simp only [hrm, ↓reduceIte, WP.spec_ok]; intro _; trivial
      · simp only [hrm, ↓reduceIte]
        step as ⟨i1, _⟩
        by_cases h48 : req.m > i1
        · simp only [h48, ↓reduceIte]
          cases tcgen05
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases is_gated
            · simp only [Bool.false_eq_true, ↓reduceIte]
              by_cases hsm : facts.max_smem_bytes ≥ 65536#u32
              · simp only [hsm, ↓reduceIte, WP.spec_ok]; intro h; exact False.elim h
              · simp only [hsm, ↓reduceIte]; exact WP.spec_mono hnv_m (fun _ _ h => False.elim h)
            · simp only [↓reduceIte]; exact WP.spec_mono hnv_m (fun _ _ h => False.elim h)
          · simp only [↓reduceIte]
            by_cases hsm : facts.max_smem_bytes ≥ 65536#u32
            · simp only [hsm, ↓reduceIte, WP.spec_ok]; intro h; exact False.elim h
            · simp only [hsm, ↓reduceIte]; exact WP.spec_mono hnv_m (fun _ _ h => False.elim h)
        · simp only [h48, ↓reduceIte]; exact WP.spec_mono hnv_m (fun _ _ h => False.elim h)
    rintro ⟨gsm, pref_m⟩ hpm_eq
    dsimp only at hpm_eq
    step as ⟨bm_ok, hbm_ok⟩
    cases bm_ok
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      have hpm16 : 16 ≤ pref_m.val := by
        rcases hbm_ok rfl with h | h | h | ⟨_, h⟩ <;> omega
      have hrm16 : req.requested_tile_m > 0#u32 → 16 ≤ req.requested_tile_m.val := fun h => by
        rw [← hpm_eq h]; exact hpm16
      have htk_s :
          (if req.requested_tile_k > 0#u32 then ok req.requested_tile_k
           else if tcgen05 = true then do
             let k ← codegen.gemm.plan.weight_only_tcgen05_pick_k pref_m pref_n
               { req with scale_mode := gsm } { facts with family := facts.family }
             if k > 0#u32 then ok k else ok 32#u32
           else if req.k ≥ 64#u32 then ok 64#u32 else ok 32#u32) ⦃ _ => True ⦄ := by
        by_cases hrk : req.requested_tile_k > 0#u32
        · simp only [hrk, ↓reduceIte, WP.spec_ok]
        · simp only [hrk, ↓reduceIte]
          cases htc_k : tcgen05
          · simp only [Bool.false_eq_true, ↓reduceIte]
            split_ifs <;> simp only [WP.spec_ok]
          · simp only [↓reduceIte]
            have hpn64 : 64 ≤ pref_n.val := (htc.mp htc_k).2
            apply WP.spec_bind (weight_only_tcgen05_pick_k_spec pref_m pref_n
              { req with scale_mode := gsm } { facts with family := facts.family } hpm16 hpn64)
            intro k _; split_ifs <;> simp only [WP.spec_ok]
      apply WP.spec_bind htk_s
      intro pref_k _
      step as ⟨bk_ok, _⟩
      cases bk_ok
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_bind (Pₘ := fun (t : Std.U32 × Std.U32 × Std.U32) => tcgen05 = true → 64 ≤ t.2.1.val)
        · cases htc_c : tcgen05
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            intro h; cases h
          · simp only [↓reduceIte]
            have hpn64 : 64 ≤ pref_n.val := (htc.mp htc_c).2
            apply WP.spec_bind (weight_only_tcgen05_pick_for_n_spec pref_m pref_n
              { req with scale_mode := gsm } { facts with family := facts.family } hrm16 hpn64)
            rintro ⟨fm, fk⟩ _
            show (if fm > 0#u32 then _ else _) ⦃ _ ⦄
            by_cases hfm : fm > 0#u32
            · simp only [hfm, ↓reduceIte, WP.spec_ok]; intro _; exact hpn64
            · simp only [hfm, ↓reduceIte]
              by_cases hrn0 : req.requested_tile_n = 0#u32
              · simp only [hrn0, ↓reduceIte]
                by_cases hpn : pref_n > 64#u32
                · simp only [hpn, ↓reduceIte]
                  apply WP.spec_bind (weight_only_tcgen05_pick_for_n_spec pref_m 64#u32
                    { req with scale_mode := gsm } { facts with family := facts.family } hrm16 (by decide))
                  rintro ⟨fm2, fk2⟩ _
                  show (if fm2 > 0#u32 then _ else _) ⦃ _ ⦄
                  by_cases hfm2 : fm2 > 0#u32
                  · simp only [hfm2, ↓reduceIte, WP.spec_ok]; intro _; decide
                  · simp only [hfm2, ↓reduceIte, WP.spec_ok]; intro _; exact hpn64
                · simp only [hpn, ↓reduceIte, WP.spec_ok]; intro _; exact hpn64
              · simp only [hrn0, ↓reduceIte, WP.spec_ok]; intro _; exact hpn64
        rintro ⟨tile_m, tile_n, tile_k⟩ htn64_if
        dsimp only at htn64_if ⊢
        step as ⟨b3, hb3⟩
        cases b3
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨b4, hb4⟩
          cases b4
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            step as ⟨b5, hb5⟩
            cases b5
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
              refine ⟨?_, hb3 rfl, ?_⟩
              · rcases hb4 rfl with h | h | h | ⟨ht, h128⟩
                · exact Or.inl h
                · exact Or.inr (Or.inl h)
                · exact Or.inr (Or.inr (Or.inl h))
                · exact Or.inr (Or.inr (Or.inr ⟨(htc.mp ht).1, htn64_if ht, h128⟩))
              · rcases hb5 rfl with h | h | ⟨ht, h128⟩
                · exact Or.inl h
                · exact Or.inr (Or.inl h)
                · exact Or.inr (Or.inr ⟨(htc.mp ht).1, htn64_if ht, h128⟩)

set_option maxHeartbeats 800000 in
/-- A weight-only gmm's plan, where it plans one, is sound. -/
@[step]
private theorem plan_weight_only_gmm_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (hgm : req.kind = .GroupedGmm)
    (hwo : WeightOnly req.scale_mode) (hwhole : req.requested_splits.val ≤ 1)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true) :
    codegen.gemm.plan.plan_weight_only_gmm req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ⦄ := by
  unfold codegen.gemm.plan.plan_weight_only_gmm
  step as ⟨rt, hrt⟩
  cases rt with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok t =>
    obtain ⟨tile_m, tile_n, tile_k⟩ := t
    simp only [try_branch_ok, bind_ok]
    dsimp only [uncurry] at hrt ⊢
    obtain ⟨htm_raw, htn_v, htk_raw⟩ := hrt
    have htm_v : tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64 ∨ tile_m.val = 128 := by
      rcases htm_raw with h | h | h | ⟨_, _, h⟩ <;> omega
    have htk_v : tile_k.val = 32 ∨ tile_k.val = 64 ∨ tile_k.val = 128 := by
      rcases htk_raw with h | h | ⟨_, _, h⟩ <;> omega
    step as ⟨use_tcgen05, htc⟩
    apply WP.spec_bind (Pₘ := fun (tpb : Std.U32) =>
      if use_tcgen05 = true then tpb.val = 320 ∨ tpb.val = 448 else tpb.val = 128 ∨ tpb.val = 256)
    · cases use_tcgen05
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨_, _, tpb, htpb⟩
        exact htpb
      · simp only [↓reduceIte]
        exact weight_only_tcgen05_threads_spec tile_n tile_k
    intro threads_per_block htpb
    by_cases hgt : threads_per_block > facts.max_threads_per_block
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
    · simp only [hgt, ↓reduceIte]
      have htpbhw : threads_per_block.val ≤ facts.max_threads_per_block.val := by scalar_tac
      have htn_hi : tile_n.val ≤ 128 := by omega
      have htm_nz : tile_m.val ≠ 0 := by omega
      have htn_nz : tile_n.val ≠ 0 := by omega
      cases use_tcgen05
      · simp only [Bool.false_eq_true, ↓reduceIte] at htpb ⊢
        have hnot_tc : ¬ (facts.family = .BlackwellTcgen05Tmem ∧ 64 ≤ tile_n.val) := fun h => by
          have := htc.mpr h; cases this
        have htm_hi : tile_m.val ≤ 64 := by
          rcases htm_raw with h | h | h | ⟨hfam, htn64, _⟩
          · omega
          · omega
          · omega
          · exact absurd ⟨hfam, htn64⟩ hnot_tc
        have htk_hi : tile_k.val ≤ 64 := by
          rcases htk_raw with h | h | ⟨hfam, htn64, _⟩
          · omega
          · omega
          · exact absurd ⟨hfam, htn64⟩ hnot_tc
        step as ⟨a_bytes, _, w_codes_bytes, _, w_scales_bytes, ha_hi, hwc_hi, hws_hi⟩
        have h1 : a_bytes.val + w_codes_bytes.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨i, hi⟩
        have h2 : i.val + w_scales_bytes.val ≤ U32.max := by rw [U32.max_eq]; omega
        step as ⟨raw_stage, hrs⟩
        have hcp : codegen.prefetch.CP_ASYNC_PENDING.val = 7 := by
          simp [codegen.prefetch.CP_ASYNC_PENDING]
        have hfit : codegen.prefetch.CP_ASYNC_PENDING.val + 1 ≤ U32.max := by
          rw [U32.max_eq]; omega
        step as ⟨max_stages, hms⟩
        apply WP.spec_bind (Pₘ := fun (cap : Std.U32) => cap.val ≤ facts.max_smem_bytes.val)
        · by_cases hrs0 : req.requested_stages > 0#u32
          · simp only [hrs0, ↓reduceIte, WP.spec_ok]; omega
          · simp only [hrs0, ↓reduceIte]
            apply WP.spec_bind (checked_align_up_spec raw_stage 1024#u32)
            intro o _
            apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
            · cases o with
              | none => simp only [WP.spec_ok]
              | some s =>
                simp only [lift, bind_ok]
                cases s.checked_mul 4#u32 with
                | none => simp only [WP.spec_ok]
                | some b =>
                  dsimp only
                  cases b.checked_add 1024#u32 <;> simp only [WP.spec_ok]
            intro cap4 _
            by_cases hlt : cap4 < facts.max_smem_bytes
            · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
            · simp only [hlt, ↓reduceIte, WP.spec_ok]; omega
        intro smem_cap hsm_cap
        step as ⟨rb, hrb⟩
        cases rb with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok ring =>
          obtain ⟨stages, v, smem_bytes⟩ := ring
          simp only [try_branch_ok, bind_ok]
          dsimp only [uncurry] at hrb ⊢
          obtain ⟨hst1, hst6, hst_max, hv_pos, hv_mod, hsm_eq, hsm_cap_le, _, _⟩ := hrb
          have hsm_le : smem_bytes.val ≤ facts.max_smem_bytes.val := hsm_cap_le.trans hsm_cap
          have hst8 : stages.val ≤ 8 := by omega
          apply WP.spec_bind (Pₘ := fun (s : Std.U32) => 1 ≤ s.val)
          · by_cases hmp0 : facts.multiprocessors = 0#u32
            · simp only [hmp0, ↓reduceIte, WP.spec_ok]; decide
            · simp only [hmp0, ↓reduceIte, WP.spec_ok]; scalar_tac
          intro sms hsms1
          step as ⟨ctas_per_sm, hctas1⟩
          apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
          · by_cases h : req.m < req.groups <;> simp only [h, ↓reduceIte, WP.spec_ok]
          intro active_g _
          step as ⟨i1, _⟩
          simp only [lift, bind_ok]
          apply WP.spec_bind (Pₘ := fun (m : Std.U32) => 1 ≤ m.val)
          · by_cases h0 : core.num.U32.saturating_add active_g i1 = 0#u32
            · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
            · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac
          intro max_m_tiles hmt1
          step as ⟨n_tiles_raw, _⟩
          apply WP.spec_bind (Pₘ := fun (n : Std.U32) => 1 ≤ n.val)
          · by_cases h0 : n_tiles_raw = 0#u32
            · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
            · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac
          intro n_tiles hnt1
          step as ⟨max_tiles, hmax_tiles⟩
          have hmax_tiles1 : 1 ≤ max_tiles.val := by
            have hmul : 1 ≤ max_m_tiles.val * n_tiles.val := Nat.mul_pos hmt1 hnt1
            rw [hmax_tiles, U32.max_eq]; omega
          step as ⟨want_ctas, hwant_ctas⟩
          have hwant_ctas1 : 1 ≤ want_ctas.val := by
            have hmul : 1 ≤ sms.val * ctas_per_sm.val := Nat.mul_pos hsms1 hctas1
            rw [hwant_ctas, U32.max_eq]; omega
          have hmk_ok : ∀ (act : U32), 1 ≤ act.val →
              GemmPlanOk {
                family := facts.family, tile_m, tile_n, tile_k, stages,
                cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                threads_per_block, stage_stride_bytes := v, smem_bytes,
                tmem_columns := 0#u32, tmem_turns := 1#u32, grid_block_n := 1#u32,
                pingpong := false, persistent := true, uses_clc := false, uses_tma := false, b_uses_tma := false,
                splits := 1#u32, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, active_ctas := act } req facts := by
            intro act hact1
            have hnmt : ¬ MultipliesTiles req := by simp [MultipliesTiles, hgm, hwo]
            unfold GemmPlanOk; dsimp only
            exact ⟨rfl, by omega, (fun h => absurd hwo h.2.2.1), (fun _ => ⟨htm_v, htn_v, htk_v⟩),
              by omega, by omega, hst1, (fun _ => hst6), (fun _ => hst8),
              (fun _ => ⟨hv_pos, hv_mod, by omega, (fun _ _ => hsm_eq), (fun h => by rw [hgm] at h; cases h), hsm_le⟩),
              (fun h => by rw [hgm] at h; rcases h with h | h | h <;> cases h),
              by decide, by decide, (fun _ => rfl), (fun _ => rfl), (fun _ => rfl),
              by omega, by omega, htpbhw, Or.inl (by omega),
              (fun h => by rw [hgm] at h; cases h), (fun _ => ⟨by omega, Or.inl (by omega)⟩),
              Nat.zero_le _, by decide, Or.inl rfl, by decide, by decide, hact1, hpdl, hclc,
              (fun _ => ⟨rfl, rfl⟩), (fun h => absurd (hgm.symm.trans h.1) (by simp)), (fun _ _ => rfl),
              (fun h => absurd h hnmt), (fun h => absurd h hnmt),
              (fun _ => ⟨rfl, fun h => by simp at h⟩), (fun h => by cases h),
              (fun h => whole_as_asked h hwhole),
              (fun h => by rw [hgm] at h; rcases h with h | h <;> cases h), by decide, fun _ => rfl⟩
          by_cases hlt_c : want_ctas < max_tiles
          · simp only [hlt_c, ↓reduceIte, WP.spec_ok]
            exact hmk_ok want_ctas hwant_ctas1
          · simp only [hlt_c, ↓reduceIte, WP.spec_ok]
            exact hmk_ok max_tiles hmax_tiles1
      · simp only [↓reduceIte] at htpb ⊢
        obtain ⟨hfam_bw, htn64⟩ := htc.mp rfl
        have htm16 : 16 ≤ tile_m.val := by omega
        apply WP.spec_bind (weight_only_tcgen05_stage_layout_spec tile_m tile_n tile_k (by omega) (by omega))
        intro r1 hr1
        cases r1 with
        | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
        | Ok val1 =>
          obtain ⟨_, _, stage_stride, _⟩ := val1
          simp only [try_branch_ok, bind_ok]
          dsimp only [uncurry] at hr1 ⊢
          obtain ⟨hss_pos, hss_mod⟩ := hr1
          apply WP.spec_bind (weight_only_tcgen05_stages_spec req tile_m tile_n tile_k stage_stride facts htm16 htn64)
          intro r2 hr2
          cases r2 with
          | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
          | Ok val2 =>
            obtain ⟨stages, _⟩ := val2
            simp only [try_branch_ok, bind_ok]
            dsimp only [uncurry] at hr2 ⊢
            obtain ⟨hst1, _, _⟩ := hr2
            apply WP.spec_bind (weight_only_tcgen05_resolved_layout_spec req tile_m tile_n tile_k stages stage_stride facts htm16 htn64)
            intro r3_lay hr3_lay
            cases r3_lay with
            | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
            | Ok lay =>
            simp only [try_branch_ok, bind_ok]
            obtain ⟨htr_lo, hlay_fit⟩ := hr3_lay
            step as ⟨i_ring, hi_ring⟩
            simp only [lift, bind_ok]
            have hmax_u32 : facts.max_smem_bytes.val ≤ U32.max := by scalar_tac
            have hring_eq : i_ring.val = stage_stride.val * stages.val := by
              rw [hi_ring]; exact min_eq_right (by omega)
            have hi1_eq : (core.num.U32.saturating_add i_ring lay.trailer_bytes).val =
                stage_stride.val * stages.val + lay.trailer_bytes.val := by
              rw [u32_saturating_add_val, hring_eq]; exact min_eq_right (by omega)
            set i_sm1 := core.num.U32.saturating_add i_ring lay.trailer_bytes
            have hsm_eq : (core.num.U32.saturating_add i_sm1 lay.packed_ring_bytes).val =
                stage_stride.val * stages.val + lay.trailer_bytes.val + lay.packed_ring_bytes.val := by
              rw [u32_saturating_add_val, hi1_eq]; exact min_eq_right (by omega)
            set smem_bytes := core.num.U32.saturating_add i_sm1 lay.packed_ring_bytes
            have hsm_le : smem_bytes.val ≤ facts.max_smem_bytes.val := by omega
            have hsm_ge : stage_stride.val * stages.val + gemmStageTrailerNat stages.val ≤ smem_bytes.val := by
              unfold gemmStageTrailerNat; split_ifs <;> omega
            have hwtt : codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS.val = 2 := by
              simp [codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS]
            have htm2 : tile_m.val * codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS.val ≤ U32.max := by
              rw [hwtt, U32.max_eq]; omega
            step as ⟨i, _⟩
            step as ⟨r3, hr3⟩
            cases r3 with
            | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
            | Ok tmem_cols =>
              simp only [try_branch_ok, bind_ok]
              obtain ⟨_, _, htmem512, _⟩ := hr3
              by_cases htm_gt : tmem_cols > facts.max_tmem_columns
              · simp only [htm_gt, ↓reduceIte, WP.spec_ok]
              · simp only [htm_gt, ↓reduceIte]
                have htmem_hw : tmem_cols.val ≤ facts.max_tmem_columns.val := by scalar_tac
                apply WP.spec_bind (Pₘ := fun (_ : rime_ptx.rime_cute.swizzle.SwizzleMode) => True)
                · by_cases hk64 : tile_k ≥ 64#u32 <;> simp only [hk64, ↓reduceIte, WP.spec_ok]
                intro swz _
                apply WP.spec_bind (Pₘ := fun (s : Std.U32) => 1 ≤ s.val)
                · by_cases hmp0 : facts.multiprocessors = 0#u32
                  · simp only [hmp0, ↓reduceIte, WP.spec_ok]; decide
                  · simp only [hmp0, ↓reduceIte, WP.spec_ok]; scalar_tac
                intro sms hsms1
                step as ⟨ctas_per_sm, hctas1⟩
                apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
                · by_cases h : req.m < req.groups <;> simp only [h, ↓reduceIte, WP.spec_ok]
                intro active_g _
                step as ⟨i1, _⟩
                apply WP.spec_bind (Pₘ := fun (m : Std.U32) => 1 ≤ m.val)
                · by_cases h0 : core.num.U32.saturating_add active_g i1 = 0#u32
                  · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
                  · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac
                intro max_m_tiles hmt1
                step as ⟨n_tiles_raw, _⟩
                apply WP.spec_bind (Pₘ := fun (n : Std.U32) => 1 ≤ n.val)
                · by_cases h0 : n_tiles_raw = 0#u32
                  · simp only [h0, ↓reduceIte, WP.spec_ok]; decide
                  · simp only [h0, ↓reduceIte, WP.spec_ok]; scalar_tac
                intro n_tiles hnt1
                step as ⟨max_tiles, hmax_tiles⟩
                have hmax_tiles1 : 1 ≤ max_tiles.val := by
                  have hmul : 1 ≤ max_m_tiles.val * n_tiles.val := Nat.mul_pos hmt1 hnt1
                  rw [hmax_tiles, U32.max_eq]; omega
                step as ⟨want_ctas, hwant_ctas⟩
                have hwant_ctas1 : 1 ≤ want_ctas.val := by
                  have hmul : 1 ≤ sms.val * ctas_per_sm.val := Nat.mul_pos hsms1 hctas1
                  rw [hwant_ctas, U32.max_eq]; omega
                have hmk_ok : ∀ (act : U32), 1 ≤ act.val →
                    GemmPlanOk {
                      family := facts.family, tile_m, tile_n, tile_k, stages,
                      cluster_ctas := 1#u32, uses_cta_group_2 := false, warpgroups := 1#u32,
                      threads_per_block, stage_stride_bytes := stage_stride, smem_bytes,
                      tmem_columns := tmem_cols, tmem_turns := codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS,
                      grid_block_n := 1#u32, pingpong := false, persistent := true, uses_clc := false,
                      uses_tma := false, b_uses_tma := false,
                      splits := 1#u32, swizzle := swz, active_ctas := act } req facts := by
                  intro act hact1
                  have hnmt : ¬ MultipliesTiles req := by simp [MultipliesTiles, hgm, hwo]
                  have htc_f : TensorCores facts.family := Or.inr hfam_bw
                  unfold GemmPlanOk; dsimp only
                  exact ⟨rfl, by omega, (fun h => absurd hwo h.2.2.1), (fun _ => ⟨htm_v, htn_v, htk_v⟩),
                    by omega, by omega, hst1, (fun hnot => absurd ⟨hwo, hfam_bw, htn64⟩ hnot),
                    (fun h => by
                      rcases h with h | ⟨h, _⟩ | ⟨_, hnot⟩
                      · rw [hfam_bw] at h; cases h
                      · rw [hfam_bw] at h; cases h
                      · exact absurd ⟨hfam_bw, htn64⟩ hnot),
                    (fun _ => ⟨hss_pos, hss_mod, hsm_ge,
                      (fun _ h => by
                        rcases h with ⟨_, hne⟩ | ⟨_, hne, _⟩
                        · exact absurd hfam_bw hne
                        · exact absurd hgm hne),
                      (fun h => by rw [hgm] at h; cases h), hsm_le⟩),
                    (fun h => by rw [hgm] at h; rcases h with h | h | h <;> cases h),
                    by decide, by decide, (fun _ => rfl), (fun _ => rfl), (fun _ => rfl),
                    by omega, by omega, htpbhw, Or.inl (by omega),
                    (fun h => by rw [hgm] at h; cases h), (fun _ => ⟨by omega, Or.inr (Or.inl ⟨hwo, hfam_bw, htn64, htpb⟩)⟩),
                    htmem_hw, htmem512, Or.inr hwtt, by decide, by decide, hact1, hpdl, hclc,
                    (fun _ => ⟨rfl, rfl⟩), (fun h => absurd (hgm.symm.trans h.1) (by simp)),
                    (fun h => absurd htc_f h),
                    (fun h => absurd h hnmt), (fun h => absurd h hnmt),
                    (fun h => by rw [hfam_bw] at h; cases h), (fun h => by cases h),
                    (fun h => whole_as_asked h hwhole),
                    (fun h => by rw [hgm] at h; rcases h with h | h <;> cases h), by decide,
                    (fun h => absurd (Or.inr (Or.inl (Or.inl hgm))) h)⟩
                by_cases hlt_c : want_ctas < max_tiles
                · simp only [hlt_c, ↓reduceIte, WP.spec_ok]
                  exact hmk_ok want_ctas hwant_ctas1
                · simp only [hlt_c, ↓reduceIte, WP.spec_ok]
                  exact hmk_ok max_tiles hmax_tiles1
/-- Eligibility predicate for Blackwell transposed `W`-as-`A` native block-scaled grouped GEMM. -/
@[step]
private theorem block_scaled_was_a_eligible_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (b_kn : Bool) (b_parts : Std.U8) :
    codegen.gemm.plan.block_scaled_was_a_eligible req facts b_kn b_parts ⦃ b =>
      b = true →
        req.kind = .GroupedGmm ∧
        (req.scale_mode = .BlockScaledMxFp8 ∨ req.scale_mode = .BlockScaledNvFp4) ∧
        facts.family = .BlackwellTcgen05Tmem ∧
        facts.supports_tma = true ∧
        req.uses_clc = false ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_eligible
  cases hkind : req.kind <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  any_goals (intro h; cases h)
  cases hsm : req.scale_mode <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  any_goals (intro h; cases h)
  all_goals
    cases hfam : facts.family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    any_goals (intro h; cases h)
    cases htma : facts.supports_tma
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte]
      cases b_kn
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases hbp0 : (b_parts != 0#u8)
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
        · simp only [↓reduceIte]
          by_cases hbp2 : b_parts ≤ 2#u8
          · simp only [hbp2, ↓reduceIte]
            cases hclc : req.uses_clc
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨bg, _⟩
              cases bg
              · simp only [Bool.false_eq_true, ↓reduceIte]
                apply WP.spec_bind (gemm_output_is_bq_spec req.output_dtype)
                intro bq _
                simp only [WP.spec_ok]
                intro _
                first | exact Or.inl trivial | exact Or.inr trivial
              · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
            · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
          · simp only [hbp2, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem is_was_a_request_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (rows : codegen.gemm.plan.GemmRows) (requested_cluster : Std.U32) :
    codegen.gemm.plan.is_was_a_request req facts rows requested_cluster ⦃ b =>
      b = true →
        req.kind = .GroupedGmm ∧
        (req.scale_mode = .BlockScaledMxFp8 ∨ req.scale_mode = .BlockScaledNvFp4) ∧
        facts.family = .BlackwellTcgen05Tmem ∧
        facts.supports_tma = true ∧
        req.uses_clc = false ∧
        (req.requested_tile_m.val = 8 ∨ req.requested_tile_m.val = 16 ∨
         req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64) ⦄ := by
  unfold codegen.gemm.plan.is_was_a_request
  step as ⟨el, hel⟩
  cases el
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [↓reduceIte]
    cases rows.b_tma
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte]
      by_cases hcl : requested_cluster <= 2#u32
      · simp only [hcl, ↓reduceIte]
        obtain ⟨hgm, hbs, hfam, htma, hclc⟩ := hel rfl
        generalize req.requested_tile_m = tm
        split
        · simp only [WP.spec_ok]; intro _; exact ⟨hgm, hbs, hfam, htma, hclc, Or.inl (by decide)⟩
        · simp only [WP.spec_ok]; intro _; exact ⟨hgm, hbs, hfam, htma, hclc, Or.inr (Or.inl (by decide))⟩
        · simp only [WP.spec_ok]; intro _; exact ⟨hgm, hbs, hfam, htma, hclc, Or.inr (Or.inr (Or.inl (by decide)))⟩
        · simp only [WP.spec_ok]; intro _; exact ⟨hgm, hbs, hfam, htma, hclc, Or.inr (Or.inr (Or.inr (by decide)))⟩
        · simp only [WP.spec_ok]; intro h; cases h
      · simp only [hcl, ↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem block_scaled_was_a_occupancy_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (smem_bytes tmem_columns : Std.U32) :
    codegen.gemm.plan.block_scaled_was_a_occupancy facts smem_bytes tmem_columns ⦃ occ =>
      1 ≤ occ.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_occupancy
  by_cases hs0 : smem_bytes = 0#u32
  · simp only [hs0, ↓reduceIte, WP.spec_ok]; decide
  · simp only [hs0, ↓reduceIte]
    by_cases ht0 : tmem_columns = 0#u32
    · simp only [ht0, ↓reduceIte, WP.spec_ok]; decide
    · simp only [ht0, ↓reduceIte, lift, bind_ok]
      have htnz : tmem_columns.val ≠ 0 := fun h => ht0 (by scalar_tac)
      have hsnz : smem_bytes.val ≠ 0 := fun h => hs0 (by scalar_tac)
      have hcta_nz : (core.num.U32.saturating_add smem_bytes facts.reserved_smem_per_cta).val ≠ 0 := by
        rw [u32_saturating_add_val]
        have : U32.max ≥ 1 := by rw [U32.max_eq]; decide
        omega
      step as ⟨by_smem, _⟩
      step as ⟨by_tmem, _⟩
      step as ⟨by_thr, _⟩
      have h256 : (256#u32 : U32).val * (96#u32 : U32).val ≤ U32.max := by rw [U32.max_eq]; decide
      step as ⟨i, hi⟩
      have hinz : i.val ≠ 0 := by omega
      step as ⟨by_regs, _⟩
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases h : by_tmem < by_smem <;> simp only [h, ↓reduceIte, WP.spec_ok]
      intro occ _
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases h : by_thr < occ <;> simp only [h, ↓reduceIte, WP.spec_ok]
      intro occ1 _
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases h : by_regs < occ1 <;> simp only [h, ↓reduceIte, WP.spec_ok]
      intro occ2 _
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases h : facts.resident_blocks < occ2 <;> simp only [h, ↓reduceIte, WP.spec_ok]
      intro occ3 _
      by_cases h1 : occ3 >= 1#u32
      · simp only [h1, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [h1, ↓reduceIte, WP.spec_ok]; decide

@[step]
private theorem block_scaled_was_a_sf_slots_spec (dtype : codegen.ir.MmaDType) (tile_k : Std.U32) :
    codegen.gemm.plan.block_scaled_was_a_sf_slots dtype tile_k ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_sf_slots
  cases dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte] <;> (step as ⟨_, _⟩)

@[step]
private theorem block_scaled_was_a_tmem_cols_spec
    (dtype : codegen.ir.MmaDType) (tile_m tile_k : Std.U32) :
    codegen.gemm.plan.block_scaled_was_a_tmem_cols dtype tile_m tile_k ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok cols => 32 ≤ cols.val ∧ cols.val ≤ 512 ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_tmem_cols
  step as ⟨sf_slots⟩
  simp only [lift, bind_ok]
  cases hm : U32.checked_mul tile_m codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS with
  | none => simp only [WP.spec_ok]
  | some acc =>
    dsimp only
    step as ⟨i, _⟩
    cases ha : U32.checked_add acc i with
    | none => simp only [WP.spec_ok]
    | some raw =>
      dsimp only
      apply WP.spec_mono (next_tmem_pow2_spec raw)
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok cols =>
        obtain ⟨_, _, h512, hvalid⟩ := hr
        have h32 : 32 ≤ cols.val := by rcases hvalid with h | h | h | h | h <;> omega
        exact ⟨h32, h512⟩

@[step]
private theorem block_scaled_was_a_stage_layout_spec
    (dtype : codegen.ir.MmaDType) (local_m tile_k : Std.U32) :
    codegen.gemm.plan.block_scaled_was_a_stage_layout dtype local_m tile_k ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => t.2.2.2.2.1.val > 0 ∧ t.2.2.2.2.1.val % 1024 = 0 ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_stage_layout
  step as ⟨o, _⟩
  cases o with
  | none => simp only [WP.spec_ok]
  | some k_row_bytes =>
    dsimp only
    step as ⟨sf_slots⟩
    by_cases hsf0 : sf_slots = 0#u32
    · simp only [hsf0, ↓reduceIte, WP.spec_ok]
    · simp only [hsf0, ↓reduceIte]
      by_cases hlm0 : local_m = 0#u32
      · simp only [hlm0, ↓reduceIte, WP.spec_ok]
      · simp only [hlm0, ↓reduceIte]
        have hbuild : ∀ (hk_pos : 1 ≤ k_row_bytes.val),
            (do
              let r ← rime_ptx.rime_cute.storage.SmemStorage.new 128#u32
              match r with
              | core.result.Result.Ok stage =>
                let (r1, stage1) ← rime_ptx.rime_cute.storage.SmemStorage.tile stage 128#u32 k_row_bytes 1#u32
                match r1 with
                | core.result.Result.Ok w_off =>
                  let (r2, stage2) ← rime_ptx.rime_cute.storage.SmemStorage.tile stage1 local_m k_row_bytes 1#u32
                  match r2 with
                  | core.result.Result.Ok x_off =>
                    let (r3, stage3) ← rime_ptx.rime_cute.storage.SmemStorage.tile stage2 sf_slots 512#u32 1#u32
                    match r3 with
                    | core.result.Result.Ok sfa_off =>
                      let (r4, stage4) ← rime_ptx.rime_cute.storage.SmemStorage.tile stage3 sf_slots 512#u32 1#u32
                      match r4 with
                      | core.result.Result.Ok sfb_off =>
                        let i ← rime_ptx.rime_cute.storage.SmemStorage.bytes stage4
                        let o1 ← codegen.ir.checked_align_up i 1024#u32
                        match o1 with
                        | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                        | some stage_stride => ok (core.result.Result.Ok (w_off, x_off, sfa_off, sfb_off, stage_stride, sf_slots))
                      | core.result.Result.Err _ => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                    | core.result.Result.Err _ => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                  | core.result.Result.Err _ => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
                | core.result.Result.Err _ => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
              | core.result.Result.Err _ => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded))
            ⦃ r => match r with | .Err _ => True | .Ok t => t.2.2.2.2.1.val > 0 ∧ t.2.2.2.2.1.val % 1024 = 0 ⦄ := by
          intro hk_pos
          have hnew : rime_ptx.rime_cute.storage.SmemStorage.new 128#u32 =
              ok (.Ok { «end» := 0#u32, alignment := 128#u32 }) := by
            simp [rime_ptx.rime_cute.storage.SmemStorage.new]
          rw [hnew]; simp only [bind_ok]
          let stage0 : rime_ptx.rime_cute.storage.SmemStorage := { «end» := 0#u32, alignment := 128#u32 }
          have hsok : PtxSmemStorageOk stage0 128 := ⟨rfl, by decide, by decide⟩
          apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec stage0 128#u32 k_row_bytes 1#u32 hsok)
          intro r1 stage1 hr1; dsimp only at hr1
          cases r1 with
          | Err _ => simp only [WP.spec_ok]
          | Ok _ =>
            obtain ⟨_, hs1ok, hs1end, _⟩ := hr1
            apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec stage1 local_m k_row_bytes 1#u32 hs1ok)
            intro r2 stage2 hr2; dsimp only at hr2
            cases r2 with
            | Err _ => simp only [WP.spec_ok]
            | Ok _ =>
              obtain ⟨_, hs2ok, hs2end, _⟩ := hr2
              apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec stage2 sf_slots 512#u32 1#u32 hs2ok)
              intro r3 stage3 hr3; dsimp only at hr3
              cases r3 with
              | Err _ => simp only [WP.spec_ok]
              | Ok _ =>
                obtain ⟨_, hs3ok, hs3end, _⟩ := hr3
                apply gemm_spec_bind_prod2 (ptx_smem_storage_tile_spec stage3 sf_slots 512#u32 1#u32 hs3ok)
                intro r4 stage4 hr4; dsimp only at hr4
                cases r4 with
                | Err _ => simp only [WP.spec_ok]
                | Ok _ =>
                  obtain ⟨_, _, hs4end, _⟩ := hr4
                  apply WP.spec_bind (ptx_smem_storage_bytes_spec stage4)
                  intro i hi
                  apply WP.spec_bind (checked_align_up_spec i 1024#u32)
                  intro o1 ho1
                  cases o1 with
                  | none => simp only [WP.spec_ok]
                  | some stage_stride =>
                    simp only [WP.spec_ok]
                    obtain ⟨_, _, hss_ge, _, hss_mod⟩ := ho1
                    have h128 : (128#u32 : U32).val = 128 := rfl
                    have h1 : (1#u32 : U32).val = 1 := rfl
                    have hpos_prod : 1 ≤ (128#u32 : U32).val * k_row_bytes.val * (1#u32 : U32).val := by
                      rw [h128, h1]; omega
                    have hal1 : (128#u32 : U32).val * k_row_bytes.val * (1#u32 : U32).val ≤
                        Rime.Cute.alignUpNat ((128#u32 : U32).val * k_row_bytes.val * (1#u32 : U32).val) 128 :=
                      Rime.Cute.alignUpNat_ge _ 128
                    rw [hi] at hss_ge
                    exact ⟨by omega, hss_mod⟩
        cases hne64 : (k_row_bytes != 64#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hk64 : k_row_bytes.val = 64 := by simp at hne64; rw [hne64]; rfl
          exact hbuild (by omega)
        · simp only [↓reduceIte]
          cases hne128 : (k_row_bytes != 128#u32)
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hk128 : k_row_bytes.val = 128 := by simp at hne128; rw [hne128]; rfl
            exact hbuild (by omega)
          · simp only [↓reduceIte]
            cases hne256 : (k_row_bytes != 256#u32)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hk256 : k_row_bytes.val = 256 := by simp at hne256; rw [hne256]; rfl
              exact hbuild (by omega)
            · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem block_scaled_was_a_ep_elem_bytes_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (elem_ops : Bool) :
    codegen.gemm.plan.block_scaled_was_a_ep_elem_bytes req elem_ops ⦃ eb =>
      eb.val = 2 ∨ eb.val = 4 ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_ep_elem_bytes
  cases elem_ops
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Or.inr rfl
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases req.accumulate
  swap
  · simp only [↓reduceIte, WP.spec_ok]; exact Or.inr rfl
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases req.epilogue <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals try exact Or.inr rfl
  cases req.output_dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
    first | exact Or.inl rfl | exact Or.inr rfl

@[step]
private theorem block_scaled_was_a_trailer_layout_for_ep_spec
    (tile_m ep_rows ep_elem_bytes stages groups cta_group : Std.U32)
    (hep : 8 ≤ ep_rows.val) :
    codegen.gemm.plan.block_scaled_was_a_trailer_layout_for_ep tile_m ep_rows ep_elem_bytes stages groups cta_group ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 2048 ≤ t.2.2.2.2.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_trailer_layout_for_ep
  have hbuild : ∀ (heb : 2 ≤ ep_elem_bytes.val),
      (do
        let i ← lift (UScalar.cast_fromBool .U32 (decide (cta_group = 2#u32)))
        let bars_per_stage ← 2#u32 + i
        codegen.gemm.plan.grouped_tcgen05_trailer_layout
          tile_m 128#u32 ep_rows ep_elem_bytes stages bars_per_stage groups) ⦃ r =>
          match r with | .Err _ => True | .Ok t => 2048 ≤ t.2.2.2.2.val ⦄ := by
    intro heb
    simp only [lift, bind_ok]
    have hcb_le : (UScalar.cast_fromBool .U32 (decide (cta_group = 2#u32))).val ≤ 1 := by
      cases decide (cta_group = 2#u32) <;> decide
    have h2_val : (2#u32 : U32).val = 2 := rfl
    have hbars_fit : (2#u32 : U32).val + (UScalar.cast_fromBool .U32 (decide (cta_group = 2#u32))).val ≤ U32.max := by
      rw [h2_val, U32.max_eq]; omega
    step as ⟨bars_per_stage, _⟩
    apply WP.spec_mono (grouped_tcgen05_trailer_layout_spec tile_m 128#u32 ep_rows ep_elem_bytes stages bars_per_stage groups)
    intro r hr
    cases r with
    | Err _ => trivial
    | Ok t =>
      have h128 : (128#u32 : U32).val = 128 := rfl
      have := Nat.mul_le_mul (Nat.mul_le_mul_right 128 hep) heb
      rw [h128] at hr; omega
  cases hne2 : (ep_elem_bytes != 2#u32)
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have he2 : ep_elem_bytes.val = 2 := by simp at hne2; rw [hne2]; rfl
    exact hbuild (by omega)
  · simp only [↓reduceIte]
    cases hne4 : (ep_elem_bytes != 4#u32)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have he4 : ep_elem_bytes.val = 4 := by simp at hne4; rw [hne4]; rfl
      exact hbuild (by omega)
    · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem block_scaled_was_a_min_base_spec
    (tile_m stages stage_stride groups cta_group ep_elem_bytes max_smem_bytes : Std.U32)
    (htm : 8 ≤ tile_m.val) :
    codegen.gemm.plan.block_scaled_was_a_min_base tile_m stages stage_stride groups cta_group ep_elem_bytes max_smem_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        8 ≤ t.1.1.val ∧ 2048 ≤ t.1.2.2.2.2.2.val ∧
        t.2.1.val = stage_stride.val * stages.val ∧
        t.2.1.val + t.1.2.2.2.2.2.val ≤ max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_min_base
  simp only [lift, bind_ok]
  cases hm : U32.checked_mul stage_stride stages with
  | none => simp only [WP.spec_ok]
  | some ring =>
    have hring : ring.val = stage_stride.val * stages.val := u32_checked_mul_some_gemm hm
    dsimp only
    apply WP.spec_bind (Pₘ := fun (min_ep : Std.U32) => 8 ≤ min_ep.val)
    · by_cases hgt8 : tile_m > 8#u32
      · simp only [hgt8, ↓reduceIte, WP.spec_ok]; decide
      · simp only [hgt8, ↓reduceIte, WP.spec_ok]; exact htm
    intro min_ep hmep
    apply WP.spec_bind (block_scaled_was_a_trailer_layout_for_ep_spec tile_m min_ep ep_elem_bytes stages groups cta_group hmep)
    intro r hr
    cases r with
    | Err _ => simp only [WP.spec_ok]
    | Ok t =>
      rcases t with ⟨ep_rel0, mbar_rel0, prefix_rel0, gath_rel0, tr0⟩
      dsimp only at hr
      change (match U32.checked_add ring tr0 with
        | none => ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
        | some base0 =>
          if base0 > max_smem_bytes then
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
          else
            ok (core.result.Result.Ok ((min_ep, ep_rel0, mbar_rel0, prefix_rel0, gath_rel0, tr0), ring, base0))) ⦃ _ ⦄
      cases ha : U32.checked_add ring tr0 with
      | none => simp only [WP.spec_ok]
      | some base0 =>
        have hb0 : base0.val = ring.val + tr0.val := u32_checked_add_some_gemm ha
        dsimp only
        by_cases hgt : base0 > max_smem_bytes
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
        · simp only [hgt, ↓reduceIte, WP.spec_ok]
          have : base0.val ≤ max_smem_bytes.val := by scalar_tac
          exact ⟨hmep, hr, hring, by omega⟩

@[step]
private theorem block_scaled_was_a_resolved_layout_loop_spec
    (tile_m stages groups tmem_columns cta_group ep_elem_bytes : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (min_ep ep_rel0 mbar_rel0 prefix_rel0 gath_rel0 tr0 ring min_ep1 target_occ ep : Std.U32)
    (hmep : 8 ≤ min_ep1.val) (htr0 : 2048 ≤ tr0.val)
    (hfit0 : ring.val + tr0.val ≤ facts.max_smem_bytes.val) :
    codegen.gemm.plan.block_scaled_was_a_resolved_layout_loop
      tile_m stages groups tmem_columns cta_group ep_elem_bytes facts.target_sm facts.family facts.max_smem_bytes
      facts.smem_per_sm facts.reserved_smem_per_cta facts.max_tmem_columns
      facts.max_threads_per_block facts.resident_threads facts.resident_blocks
      facts.thread_registers facts.block_registers facts.multiprocessors
      facts.portable_cluster_ctas facts.hw_cluster_ctas facts.supports_tma facts.supports_pdl
      facts.supports_clc facts.supports_cta_group_2 facts.supports_fp8 facts.supports_fp4
      facts.supports_pingpong facts.ring min_ep ep_rel0 mbar_rel0 prefix_rel0 gath_rel0 tr0
      ring min_ep1 target_occ ep ⦃ res =>
      2048 ≤ res.2.2.2.2.2.val ∧ ring.val + res.2.2.2.2.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_resolved_layout_loop
  apply loop.spec_decr_nat (fun (e : Std.U32) => e.val) (fun _ => True)
  · intro e _
    unfold codegen.gemm.plan.block_scaled_was_a_resolved_layout_loop.body
    by_cases hgt : e > min_ep1
    · simp only [hgt, ↓reduceIte]
      have hmin_lt : min_ep1.val < e.val := by scalar_tac
      have hdiv_lt : e.val / 2 < e.val := Nat.div_lt_self (by omega) (by decide)
      step as ⟨bm, _⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨e1, he1⟩; omega
      · simp only [↓reduceIte]
        apply WP.spec_bind (block_scaled_was_a_trailer_layout_for_ep_spec tile_m e ep_elem_bytes stages groups cta_group (by omega))
        intro r hr
        cases r with
        | Err _ => step as ⟨e1, he1⟩; omega
        | Ok t =>
          rcases t with ⟨er, mr, pr, gr, tr⟩
          dsimp only at hr
          change (do
            let o1 ← lift (U32.checked_add ring tr)
            match o1 with
            | none => let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
            | some tot =>
              if tot <= facts.max_smem_bytes then
                let i17 ← codegen.gemm.plan.block_scaled_was_a_occupancy
                  { target_sm := facts.target_sm, family := facts.family,
                    max_smem_bytes := facts.max_smem_bytes, smem_per_sm := facts.smem_per_sm,
                    reserved_smem_per_cta := facts.reserved_smem_per_cta,
                    max_tmem_columns := facts.max_tmem_columns,
                    max_threads_per_block := facts.max_threads_per_block,
                    resident_threads := facts.resident_threads,
                    resident_blocks := facts.resident_blocks,
                    thread_registers := facts.thread_registers,
                    block_registers := facts.block_registers,
                    multiprocessors := facts.multiprocessors,
                    portable_cluster_ctas := facts.portable_cluster_ctas,
                    hw_cluster_ctas := facts.hw_cluster_ctas,
                    supports_tma := facts.supports_tma, supports_pdl := facts.supports_pdl,
                    supports_clc := facts.supports_clc, supports_cta_group_2 := facts.supports_cta_group_2,
                    supports_fp8 := facts.supports_fp8, supports_fp4 := facts.supports_fp4,
                    supports_pingpong := facts.supports_pingpong, ring := facts.ring } tot tmem_columns
                if i17 >= target_occ then ok (ControlFlow.done (e, er, mr, pr, gr, tr))
                else let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)
              else let ep1 ← e / 2#u32; ok (ControlFlow.cont ep1)) ⦃ _ ⦄
          simp only [lift, bind_ok]
          cases ha : U32.checked_add ring tr with
          | none => step as ⟨e1, he1⟩; omega
          | some tot =>
            have htot : tot.val = ring.val + tr.val := u32_checked_add_some_gemm ha
            dsimp only
            by_cases hle : tot <= facts.max_smem_bytes
            · simp only [hle, ↓reduceIte]
              have htot_le : tot.val ≤ facts.max_smem_bytes.val := by scalar_tac
              have hfacts_eta :
                  ({ target_sm := facts.target_sm, family := facts.family,
                     max_smem_bytes := facts.max_smem_bytes, smem_per_sm := facts.smem_per_sm,
                     reserved_smem_per_cta := facts.reserved_smem_per_cta,
                     max_tmem_columns := facts.max_tmem_columns,
                     max_threads_per_block := facts.max_threads_per_block,
                     resident_threads := facts.resident_threads,
                     resident_blocks := facts.resident_blocks,
                     thread_registers := facts.thread_registers,
                     block_registers := facts.block_registers,
                     multiprocessors := facts.multiprocessors,
                     portable_cluster_ctas := facts.portable_cluster_ctas,
                     hw_cluster_ctas := facts.hw_cluster_ctas,
                     supports_tma := facts.supports_tma, supports_pdl := facts.supports_pdl,
                     supports_clc := facts.supports_clc, supports_cta_group_2 := facts.supports_cta_group_2,
                     supports_fp8 := facts.supports_fp8, supports_fp4 := facts.supports_fp4,
                     supports_pingpong := facts.supports_pingpong, ring := facts.ring }
                    : codegen.legalize.NvidiaTargetFacts) = facts := by cases facts; rfl
              rw [hfacts_eta]
              step as ⟨i17, _⟩
              by_cases hocc : i17 >= target_occ
              · simp only [hocc, ↓reduceIte, WP.spec_ok]; exact ⟨hr, by omega⟩
              · simp only [hocc, ↓reduceIte]; step as ⟨e1, he1⟩; omega
            · simp only [hle, ↓reduceIte]; step as ⟨e1, he1⟩; omega
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact ⟨htr0, hfit0⟩
  · trivial

@[step]
private theorem block_scaled_was_a_resolved_layout_spec
    (tile_m stages stage_stride groups tmem_columns cta_group ep_elem_bytes : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) (htm : 8 ≤ tile_m.val) :
    codegen.gemm.plan.block_scaled_was_a_resolved_layout tile_m stages stage_stride groups tmem_columns cta_group ep_elem_bytes facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 2048 ≤ t.2.2.2.2.2.val ∧ stage_stride.val * stages.val + t.2.2.2.2.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_resolved_layout
  apply WP.spec_bind (block_scaled_was_a_min_base_spec tile_m stages stage_stride groups cta_group ep_elem_bytes facts.max_smem_bytes htm)
  intro r hr
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok t =>
    rcases t with ⟨⟨min_ep, ep_rel0, mbar_rel0, prefix_rel0, gath_rel0, tr0⟩, ring, base0⟩
    dsimp only at hr
    obtain ⟨hmep, htr0, hring, hfit0⟩ := hr
    change (do
      let target_occ ← codegen.gemm.plan.block_scaled_was_a_occupancy facts base0 tmem_columns
      let t1 ← codegen.gemm.plan.block_scaled_was_a_resolved_layout_loop
        tile_m stages groups tmem_columns cta_group ep_elem_bytes facts.target_sm facts.family facts.max_smem_bytes
        facts.smem_per_sm facts.reserved_smem_per_cta facts.max_tmem_columns
        facts.max_threads_per_block facts.resident_threads facts.resident_blocks
        facts.thread_registers facts.block_registers facts.multiprocessors
        facts.portable_cluster_ctas facts.hw_cluster_ctas facts.supports_tma facts.supports_pdl
        facts.supports_clc facts.supports_cta_group_2 facts.supports_fp8 facts.supports_fp4
        facts.supports_pingpong facts.ring min_ep ep_rel0 mbar_rel0 prefix_rel0 gath_rel0 tr0
        ring min_ep target_occ tile_m
      ok (core.result.Result.Ok t1)) ⦃ _ ⦄
    step as ⟨target_occ, _⟩
    apply WP.spec_bind (block_scaled_was_a_resolved_layout_loop_spec
      tile_m stages groups tmem_columns cta_group ep_elem_bytes facts min_ep ep_rel0 mbar_rel0 prefix_rel0 gath_rel0 tr0
      ring min_ep target_occ tile_m hmep htr0 hfit0)
    intro t1 ⟨htr, hfit⟩
    simp only [WP.spec_ok]
    exact ⟨htr, by rw [← hring]; exact hfit⟩

@[step]
private theorem block_scaled_was_a_try_stages_spec
    (tile_m stages stage_stride groups tmem_columns cta_group ep_elem_bytes cap : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) (htm : 8 ≤ tile_m.val) :
    codegen.gemm.plan.block_scaled_was_a_try_stages tile_m stages stage_stride groups tmem_columns cta_group ep_elem_bytes cap facts ⦃ o =>
      match o with
      | none => True
      | some smem =>
        stage_stride.val * stages.val + 2048 ≤ smem.val ∧ smem.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_try_stages
  apply WP.spec_bind (block_scaled_was_a_resolved_layout_spec tile_m stages stage_stride groups tmem_columns cta_group ep_elem_bytes facts htm)
  intro r hr
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok t =>
    rcases t with ⟨_, _, _, _, _, tr⟩
    dsimp only at hr
    obtain ⟨htr, _⟩ := hr
    change (do
      let o ← lift (U32.checked_mul stage_stride stages)
      match o with
      | none => ok none
      | some ring =>
        let o1 ← lift (U32.checked_add ring tr)
        match o1 with
        | none => ok none
        | some tot =>
          if tot <= cap then
            if tot <= facts.max_smem_bytes then ok o1 else ok none
          else ok none) ⦃ _ ⦄
    simp only [lift, bind_ok]
    cases hm : U32.checked_mul stage_stride stages with
    | none => simp only [WP.spec_ok]
    | some ring =>
      have hring : ring.val = stage_stride.val * stages.val := u32_checked_mul_some_gemm hm
      dsimp only
      cases ha : U32.checked_add ring tr with
      | none => simp only [WP.spec_ok]
      | some tot =>
        have htot : tot.val = ring.val + tr.val := u32_checked_add_some_gemm ha
        dsimp only
        by_cases hcap : tot <= cap
        · simp only [hcap, ↓reduceIte]
          by_cases hmax : tot <= facts.max_smem_bytes
          · simp only [hmax, ↓reduceIte, WP.spec_ok]
            exact ⟨by omega, by scalar_tac⟩
          · simp only [hmax, ↓reduceIte, WP.spec_ok]
        · simp only [hcap, ↓reduceIte, WP.spec_ok]

@[step]
private theorem block_scaled_was_a_scan_stages_loop_spec
    (cap : Std.U32) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes min_s s : Std.U32)
    (htm : 8 ≤ tile_m.val) (hmin : 1 ≤ min_s.val) (hs_le : s.val ≤ 32) :
    codegen.gemm.plan.block_scaled_was_a_scan_stages_loop
      cap facts tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes min_s s ⦃ o =>
      match o with
      | none => True
      | some p =>
        1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧
        stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_scan_stages_loop
  apply loop.spec_decr_nat (fun (k : Std.U32) => k.val) (fun k => k.val ≤ 32)
  · intro k hk
    unfold codegen.gemm.plan.block_scaled_was_a_scan_stages_loop.body
    by_cases hge : k >= min_s
    · simp only [hge, ↓reduceIte]
      have hk1 : 1 ≤ k.val := by
        have : min_s.val ≤ k.val := by scalar_tac
        omega
      apply WP.spec_bind (block_scaled_was_a_try_stages_spec tile_m k stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes cap facts htm)
      intro o ho
      cases o with
      | none => step as ⟨k1, hk1_eq⟩; exact ⟨by omega, by omega⟩
      | some smem => simp only [WP.spec_ok]; exact ⟨hk1, hk, ho.1, ho.2⟩
    · simp only [hge, ↓reduceIte, WP.spec_ok]
  · exact hs_le

@[step]
private theorem block_scaled_was_a_scan_stages_spec
    (geom : Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32 × Std.U32)
    (stage_bounds : Std.U32 × Std.U32) (cap : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 8 ≤ geom.1.val) (hmin : 1 ≤ stage_bounds.1.val) (hmax : stage_bounds.2.val ≤ 32) :
    codegen.gemm.plan.block_scaled_was_a_scan_stages geom stage_bounds cap facts ⦃ o =>
      match o with
      | none => True
      | some p =>
        1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧
        geom.2.1.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  rcases geom with ⟨tile_m, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes⟩
  rcases stage_bounds with ⟨min_s, max_s⟩
  unfold codegen.gemm.plan.block_scaled_was_a_scan_stages
  exact block_scaled_was_a_scan_stages_loop_spec cap facts tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes min_s max_s htm hmin hmax

@[step]
private theorem block_scaled_was_a_pick_stages_loop_spec
    (k_row_bytes : Std.U32) (facts : codegen.legalize.NvidiaTargetFacts) (max_auto : Std.U32)
    (tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes : Std.U32)
    (chosen : Option (Std.U32 × Std.U32)) (occ : Std.U32)
    (htm : 8 ≤ tile_m.val) (hma : max_auto.val ≤ 32)
    (hch : match chosen with
      | none => True
      | some p => 1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧ stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val) :
    codegen.gemm.plan.block_scaled_was_a_pick_stages_loop k_row_bytes facts max_auto
      tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes chosen occ ⦃ o =>
      match o with
      | none => True
      | some p =>
        1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧
        stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_pick_stages_loop
  apply loop.spec_decr_nat (fun (st : Option (Std.U32 × Std.U32) × Std.U32) => st.2.val)
    (fun st => match st.1 with
      | none => True
      | some p => 1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧ stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val)
  · rintro ⟨ch, o⟩ hch_o
    unfold codegen.gemm.plan.block_scaled_was_a_pick_stages_loop.body
    by_cases hge : o >= 2#u32
    · simp only [hge, ↓reduceIte]
      have ho2 : 2 ≤ o.val := by scalar_tac
      cases core.option.Option.is_none ch
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hch_o
      · simp only [↓reduceIte]
        step as ⟨cap, _⟩
        apply WP.spec_bind (Pₘ := fun (ms : Std.U32) => 1 ≤ ms.val)
        · by_cases h3 : o >= 3#u32
          · simp only [h3, ↓reduceIte]
            by_cases hm3 : max_auto >= 3#u32 <;> simp only [hm3, ↓reduceIte, WP.spec_ok] <;> decide
          · simp only [h3, ↓reduceIte]
            by_cases hk256 : k_row_bytes >= 256#u32
            · simp only [hk256, ↓reduceIte]
              by_cases hm3 : max_auto >= 3#u32 <;> simp only [hm3, ↓reduceIte, WP.spec_ok] <;> decide
            · simp only [hk256, ↓reduceIte, WP.spec_ok]; decide
        intro min_s hms1
        apply WP.spec_bind (Pₘ := fun (ch1 : Option (Std.U32 × Std.U32)) => match ch1 with
          | none => True
          | some p => 1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧ stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val)
        · by_cases hcap : cap > 0#u32
          · simp only [hcap, ↓reduceIte]
            exact block_scaled_was_a_scan_stages_spec (tile_m, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes) (min_s, max_auto) cap facts htm hms1 hma
          · simp only [hcap, ↓reduceIte, WP.spec_ok]; exact hch_o
        intro ch1 hch1
        step as ⟨o1, ho1⟩
        exact ⟨hch1, by omega⟩
    · simp only [hge, ↓reduceIte, WP.spec_ok]; exact hch_o
  · exact hch

@[step]
private theorem block_scaled_was_a_pick_stages_spec
    (tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes k_row_bytes : Std.U32)
    (auto_bounds : Std.U32 × Std.U32)
    (single_wave : Bool) (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 8 ≤ tile_m.val) (hma : auto_bounds.1.val ≤ 32) :
    codegen.gemm.plan.block_scaled_was_a_pick_stages
      tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes k_row_bytes auto_bounds single_wave facts ⦃ o =>
      match o with
      | none => True
      | some p =>
        1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧
        stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  rcases auto_bounds with ⟨max_auto, max_occ⟩
  unfold codegen.gemm.plan.block_scaled_was_a_pick_stages
  change (if single_wave = true then _ else _) ⦃ _ ⦄
  cases single_wave
  · rw [ite_eq_right (by decide)]
    apply WP.spec_bind (block_scaled_was_a_pick_stages_loop_spec
      k_row_bytes facts max_auto tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes none max_occ htm hma trivial)
    intro ch hch
    cases core.option.Option.is_some ch
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact block_scaled_was_a_scan_stages_spec
        (tile_m, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes) (1#u32, max_auto) facts.max_smem_bytes facts htm (by dsimp; decide) hma
    · simp only [↓reduceIte, WP.spec_ok]; exact hch
  · rw [ite_eq_left rfl]
    exact block_scaled_was_a_scan_stages_spec
      (tile_m, stage_stride_bytes, groups, tmem_columns, cta_group, ep_elem_bytes) (1#u32, max_auto) facts.max_smem_bytes facts htm (by dsimp; decide) hma

@[step]
private theorem block_scaled_was_a_cta_tile_spec
    (tile_m req_n requested_cluster : Std.U32) (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.block_scaled_was_a_cta_tile tile_m req_n requested_cluster facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (p.1.val = 1 ∧ p.2.val = 128) ∨
        (p.1.val = 2 ∧ p.2.val = 256 ∧ (tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64)) ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_cta_tile
  have h2cta :
      (if requested_cluster = 1#u32 then
         ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
       else if req_n > 0#u32 then
         if req_n != 256#u32 then
           ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
         else do
           let b ← match tile_m with | 16#uscalar => ok true | 32#uscalar => ok true | 64#uscalar => ok true | _ => ok false
           if b = true then
             if facts.supports_cta_group_2 = true then do
               let i ← codegen.gemm.plan.blackwell_max_active_clusters facts.multiprocessors 2#u32
               if i = 0#u32 then ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
               else ok (core.result.Result.Ok (2#u32, 256#u32))
             else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
           else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
       else do
         let b ← match tile_m with | 16#uscalar => ok true | 32#uscalar => ok true | 64#uscalar => ok true | _ => ok false
         if b = true then
           if facts.supports_cta_group_2 = true then do
             let i ← codegen.gemm.plan.blackwell_max_active_clusters facts.multiprocessors 2#u32
             if i = 0#u32 then ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
             else ok (core.result.Result.Ok (2#u32, 256#u32))
           else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
         else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok p =>
          (p.1.val = 1 ∧ p.2.val = 128) ∨
          (p.1.val = 2 ∧ p.2.val = 256 ∧ (tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64)) ⦄ := by
    have hchk :
        (do
          let b ← match tile_m with | 16#uscalar => ok true | 32#uscalar => ok true | 64#uscalar => ok true | _ => ok false
          if b = true then
            if facts.supports_cta_group_2 = true then do
              let i ← codegen.gemm.plan.blackwell_max_active_clusters facts.multiprocessors 2#u32
              if i = 0#u32 then ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
              else ok (core.result.Result.Ok (2#u32, 256#u32))
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok p =>
            (p.1.val = 1 ∧ p.2.val = 128) ∨
            (p.1.val = 2 ∧ p.2.val = 256 ∧ (tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64)) ⦄ := by
      apply WP.spec_bind (Pₘ := fun (b : Bool) => b = true → tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64)
      · generalize tile_m = tm
        split
        · simp only [WP.spec_ok]; intro _; exact Or.inl (by decide)
        · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
        · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (by decide))
        · simp only [WP.spec_ok]; intro h; cases h
      intro b hb
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp only [↓reduceIte]
      cases facts.supports_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp only [↓reduceIte]
      step as ⟨i, _⟩
      by_cases hi0 : i = 0#u32
      · simp only [hi0, ↓reduceIte, WP.spec_ok]
      · simp only [hi0, ↓reduceIte, WP.spec_ok]; exact Or.inr ⟨rfl, rfl, hb rfl⟩
    by_cases h1 : requested_cluster = 1#u32
    · simp only [h1, ↓reduceIte, WP.spec_ok]
    simp only [h1, ↓reduceIte]
    by_cases hn0 : req_n > 0#u32
    · simp only [hn0, ↓reduceIte]
      cases hne : (req_n != 256#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hchk
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hn0, ↓reduceIte]; exact hchk
  have h1cta :
      (if req_n > 0#u32 then
         if req_n != 128#u32 then
           ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
         else ok (core.result.Result.Ok (1#u32, 128#u32))
       else ok (core.result.Result.Ok (1#u32, 128#u32))) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok p =>
          (p.1.val = 1 ∧ p.2.val = 128) ∨
          (p.1.val = 2 ∧ p.2.val = 256 ∧ (tile_m.val = 16 ∨ tile_m.val = 32 ∨ tile_m.val = 64)) ⦄ := by
    by_cases hn0 : req_n > 0#u32
    · simp only [hn0, ↓reduceIte]
      cases (req_n != 128#u32)
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Or.inl ⟨rfl, rfl⟩
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hn0, ↓reduceIte, WP.spec_ok]; exact Or.inl ⟨rfl, rfl⟩
  by_cases hc2 : requested_cluster = 2#u32
  · rw [ite_eq_left hc2]; exact h2cta
  rw [ite_eq_right hc2]
  by_cases hn256 : req_n = 256#u32
  · rw [ite_eq_left hn256]; exact h2cta
  rw [ite_eq_right hn256]
  by_cases hc1 : requested_cluster = 1#u32
  · rw [ite_eq_left hc1]; exact h1cta
  rw [ite_eq_right hc1]
  by_cases hn128 : req_n = 128#u32
  · rw [ite_eq_left hn128]; exact h1cta
  rw [ite_eq_right hn128]
  by_cases hm8 : tile_m = 8#u32
  · rw [ite_eq_left hm8]; exact h1cta
  rw [ite_eq_right hm8]
  by_cases hn0 : req_n = 0#u32
  · rw [ite_eq_left hn0]; exact h1cta
  · rw [ite_eq_right hn0]; exact (WP.spec_ok _).mpr trivial

@[step]
private theorem block_scaled_was_a_tile_k_spec (req_k k : Std.U32) (is_fp4 : Bool) :
    codegen.gemm.plan.block_scaled_was_a_tile_k req_k k is_fp4 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok tk => tk.val = 128 ∨ tk.val = 256 ∨ tk.val = 512 ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_tile_k
  apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
  · by_cases hr0 : req_k > 0#u32
    · simp only [hr0, ↓reduceIte, WP.spec_ok]
    · simp only [hr0, ↓reduceIte]
      by_cases hk128 : k > 128#u32 <;> simp only [hk128, ↓reduceIte, WP.spec_ok]
  intro tile_k _
  apply WP.spec_bind (Pₘ := fun (lk : Bool) => lk = true → tile_k.val = 128 ∨ tile_k.val = 256 ∨ tile_k.val = 512)
  · cases is_fp4
    · simp only [Bool.false_eq_true, ↓reduceIte]
      generalize tile_k = tk
      split
      · simp only [WP.spec_ok]; intro _; exact Or.inl (by decide)
      · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
      · simp only [WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte]
      generalize tile_k = tk
      split
      · simp only [WP.spec_ok]; intro _; exact Or.inl (by decide)
      · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
      · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (by decide))
      · simp only [WP.spec_ok]; intro h; cases h
  intro legal_k hlk
  cases legal_k
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok]; exact hlk rfl

@[step]
private theorem block_scaled_was_a_select_stages_spec
    (tile_m requested_stages stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes k_row_bytes : Std.U32)
    (auto_bounds : Std.U32 × Std.U32) (single_wave : Bool)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (htm : 8 ≤ tile_m.val) (hrst : requested_stages.val ≤ 32) (hma : auto_bounds.1.val ≤ 32) :
    codegen.gemm.plan.block_scaled_was_a_select_stages
      tile_m requested_stages stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes
      k_row_bytes auto_bounds single_wave facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧ p.1.val ≤ 32 ∧
        stage_stride_bytes.val * p.1.val + 2048 ≤ p.2.val ∧ p.2.val ≤ facts.max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_select_stages
  by_cases hrs : requested_stages > 0#u32
  · simp only [hrs, ↓reduceIte]
    have hst1 : 1 ≤ requested_stages.val := by scalar_tac
    apply WP.spec_bind (block_scaled_was_a_try_stages_spec
      tile_m requested_stages stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes
      facts.max_smem_bytes facts htm)
    intro o ho
    cases o with
    | none => simp only [WP.spec_ok]
    | some smem => simp only [WP.spec_ok]; exact ⟨hst1, hrst, ho.1, ho.2⟩
  · simp only [hrs, ↓reduceIte]
    apply WP.spec_bind (block_scaled_was_a_pick_stages_spec
      tile_m stage_stride_bytes groups tmem_columns cta_group ep_elem_bytes k_row_bytes
      auto_bounds single_wave facts htm hma)
    intro o ho
    cases o with
    | none => simp only [WP.spec_ok]
    | some p => simp only [WP.spec_ok]; exact ho

@[step]
private theorem block_scaled_was_a_active_ctas_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (total_tiles : Std.U64) (cta_group occ : Std.U32) :
    codegen.gemm.plan.block_scaled_was_a_active_ctas facts total_tiles cta_group occ ⦃ act =>
      1 ≤ act.val ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_active_ctas
  have hu32m : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
    have : core.num.U32.MAX.val = U32.max := by rw [U32.max_eq]; decide
    scalar_tac
  by_cases hc2 : cta_group = 2#u32
  · simp only [hc2, ↓reduceIte, lift, bind_ok]
    step as ⟨i2, _⟩
    step as ⟨i3, _⟩
    set pair_cap := core.cmp.impls.OrdU64.max i3 1#u64
    set active_pairs := core.cmp.impls.OrdU64.max (core.cmp.impls.OrdU64.min total_tiles pair_cap) 1#u64
    have hap1 : 1 ≤ active_pairs.val := by
      dsimp only [active_pairs]; simp only [core.cmp.impls.OrdU64.max]; split_ifs <;> scalar_tac
    step as ⟨i5, hi5⟩
    have hi5_lo : 1 ≤ i5.val := by
      have h2 : (2#u64 : U64).val = 2 := rfl
      have hmul : 1 ≤ active_pairs.val * (2#u64 : U64).val := by rw [h2]; omega
      have hmax : 1 ≤ U64.max := by rw [U64.max_eq]; decide
      rw [hi5]; exact le_min hmax hmul
    set i7 := core.cmp.impls.OrdU64.min i5 (UScalar.cast .U64 core.num.U32.MAX)
    have hi7_lo : 1 ≤ i7.val := by
      dsimp only [i7]; simp only [core.cmp.impls.OrdU64.min]; split_ifs <;> scalar_tac
    have hi7_hi : i7.val ≤ U32.max := by
      rw [← hu32m]; dsimp only [i7]; simp only [core.cmp.impls.OrdU64.min]; split_ifs <;> scalar_tac
    have : (UScalar.cast .U32 i7).val = i7.val := by scalar_tac
    omega
  · simp only [hc2, ↓reduceIte, lift, bind_ok]
    step as ⟨i2, _⟩
    set sm_cap := core.cmp.impls.OrdU64.max i2 1#u64
    set i4 := core.cmp.impls.OrdU64.max (core.cmp.impls.OrdU64.min total_tiles sm_cap) 1#u64
    have hi4_lo : 1 ≤ i4.val := by
      dsimp only [i4]; simp only [core.cmp.impls.OrdU64.max]; split_ifs <;> scalar_tac
    set i6 := core.cmp.impls.OrdU64.min i4 (UScalar.cast .U64 core.num.U32.MAX)
    have hi6_lo : 1 ≤ i6.val := by
      dsimp only [i6]; simp only [core.cmp.impls.OrdU64.min]; split_ifs <;> scalar_tac
    have hi6_hi : i6.val ≤ U32.max := by
      rw [← hu32m]; dsimp only [i6]; simp only [core.cmp.impls.OrdU64.min]; split_ifs <;> scalar_tac
    have : (UScalar.cast .U32 i6).val = i6.val := by scalar_tac
    omega

@[step]
private theorem block_scaled_was_a_swizzle_spec (is_fp4 : Bool) (tile_k : Std.U32) :
    codegen.gemm.plan.block_scaled_was_a_swizzle is_fp4 tile_k ⦃ swz => swz ≠ .None ⦄ := by
  unfold codegen.gemm.plan.block_scaled_was_a_swizzle
  cases is_fp4
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [↓reduceIte]
    by_cases h128 : tile_k = 128#u32 <;> simp only [h128, ↓reduceIte, WP.spec_ok] <;> (intro h; cases h)

set_option maxHeartbeats 800000 in
private theorem plan_block_scaled_was_a_gmm_with_ep_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (a_tma : Bool) (requested_cluster ep_elem_bytes : Std.U32)
    (hgm : req.kind = .GroupedGmm)
    (hbs : req.scale_mode = .BlockScaledMxFp8 ∨ req.scale_mode = .BlockScaledNvFp4)
    (hfam : facts.family = .BlackwellTcgen05Tmem)
    (hclc : req.uses_clc = false)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (_hm : req.m.val > 0) (_hn : req.n.val > 0) (_hk : req.k.val > 0) :
    codegen.gemm.plan.plan_block_scaled_was_a_gmm_with_ep req facts a_tma requested_cluster ep_elem_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧ BlockScaledWasA req p ∧ p.persistent = true ⦄ := by
  unfold codegen.gemm.plan.plan_block_scaled_was_a_gmm_with_ep
  apply WP.spec_bind (Pₘ := fun (lm : Bool) =>
    lm = true → req.requested_tile_m.val = 8 ∨ req.requested_tile_m.val = 16 ∨
      req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64)
  · generalize req.requested_tile_m = tm
    split
    · simp only [WP.spec_ok]; intro _; exact Or.inl (by decide)
    · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
    · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (Or.inl (by decide)))
    · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (Or.inr (by decide)))
    · simp only [WP.spec_ok]; intro h; cases h
  intro legal_m hlm
  cases legal_m
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  have htm_cases := hlm rfl
  have htm8 : 8 ≤ req.requested_tile_m.val := by omega
  by_cases hsp : req.requested_splits > 1#u32
  · simp only [hsp, ↓reduceIte, WP.spec_ok]
  simp only [hsp, ↓reduceIte]
  have hsp1 : req.requested_splits.val ≤ 1 := by scalar_tac
  by_cases hthr : 256#u32 > facts.max_threads_per_block
  · simp only [hthr, ↓reduceIte, WP.spec_ok]
  simp only [hthr, ↓reduceIte]
  have hthr_hw : 256 ≤ facts.max_threads_per_block.val := by scalar_tac
  by_cases hstg_over : req.requested_stages > codegen.gemm.plan.GEMM_MAX_STAGES
  · simp only [hstg_over, ↓reduceIte, WP.spec_ok]
  simp only [hstg_over, ↓reduceIte]
  have hmax_stg : codegen.gemm.plan.GEMM_MAX_STAGES.val = 32 := by simp [codegen.gemm.plan.GEMM_MAX_STAGES]
  have hreq_stg_le : req.requested_stages.val ≤ 32 := by
    have : req.requested_stages.val ≤ codegen.gemm.plan.GEMM_MAX_STAGES.val := by scalar_tac
    omega
  step as ⟨r_ct, hr_ct⟩
  cases r_ct with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok ct =>
  obtain ⟨cta_group, tile_n⟩ := ct
  simp only [try_branch_ok, bind_ok]
  dsimp only at hr_ct
  have hcg_nz : cta_group.val ≠ 0 := by rcases hr_ct with ⟨h, _⟩ | ⟨h, _, _⟩ <;> omega
  have htn_nz : tile_n.val ≠ 0 := by rcases hr_ct with ⟨_, h⟩ | ⟨_, h, _⟩ <;> omega
  have htn8 : 8 ≤ tile_n.val := by rcases hr_ct with ⟨_, h⟩ | ⟨_, h, _⟩ <;> omega
  have hcl_14 : 1 ≤ cta_group.val ∧ cta_group.val ≤ 4 := by rcases hr_ct with ⟨h, _⟩ | ⟨h, _, _⟩ <;> omega
  have hcg_pair : (cta_group.val = 1 ∧ decide (cta_group = 2#u32) = false ∧ tile_n.val = 128) ∨
      (cta_group.val = 2 ∧ decide (cta_group = 2#u32) = true ∧ tile_n.val = 256) := by
    rcases hr_ct with ⟨h1, h2⟩ | ⟨h1, h2, _⟩
    · left; refine ⟨h1, ?_, h2⟩; rw [decide_eq_false_iff_not]; intro heq; rw [heq] at h1; exact absurd h1 (by decide)
    · right; refine ⟨h1, ?_, h2⟩; rw [decide_eq_true_eq]; exact UScalar.eq_of_val_eq h1
  step as ⟨local_m, _⟩
  step as ⟨is_fp4, _⟩
  step as ⟨r_tk, hr_tk⟩
  cases r_tk with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tile_k =>
  simp only [try_branch_ok, bind_ok]
  have htk_pos : tile_k.val > 0 := by rcases hr_tk with h | h | h <;> omega
  step as ⟨o_kb, _⟩
  cases o_kb with
  | none => simp only [WP.spec_ok]
  | some k_row_bytes =>
  dsimp only
  step as ⟨r_lay, hr_lay⟩
  cases r_lay with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok lay =>
  obtain ⟨_, _, _, _, stage_stride_bytes, _⟩ := lay
  simp only [try_branch_ok, bind_ok]
  dsimp only at hr_lay
  obtain ⟨hss_pos, hss_mod⟩ := hr_lay
  step as ⟨r_tm, hr_tm⟩
  cases r_tm with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tmem_columns =>
  simp only [try_branch_ok, bind_ok]
  obtain ⟨htmem32, htmem512⟩ := hr_tm
  by_cases htmem_over : tmem_columns > facts.max_tmem_columns
  · simp only [htmem_over, ↓reduceIte, WP.spec_ok]
  simp only [htmem_over, ↓reduceIte]
  have htmem_hw : tmem_columns.val ≤ facts.max_tmem_columns.val := by scalar_tac
  step as ⟨n_tiles, _⟩
  step as ⟨est_m_tiles⟩
  simp only [lift, bind_ok]
  step as ⟨total_tiles, _⟩
  step as ⟨total_ctas, _⟩
  step as ⟨i3, _⟩
  step as ⟨i4, _⟩
  set capped_stages := core.cmp.impls.OrdU32.min
    (core.cmp.impls.OrdU32.min (core.cmp.impls.OrdU32.max i3 1#u32) (core.cmp.impls.OrdU32.max i4 1#u32))
    codegen.gemm.plan.GEMM_MAX_STAGES
  have hcap_le : capped_stages.val ≤ 32 := by
    dsimp only [capped_stages]; simp only [core.cmp.impls.OrdU32.min]; split_ifs <;> scalar_tac
  apply WP.spec_bind (Pₘ := fun (ma : Std.U32) => ma.val ≤ 32)
  · by_cases hlt2 : capped_stages < 2#u32
    · simp only [hlt2, ↓reduceIte, WP.spec_ok]; decide
    · simp only [hlt2, ↓reduceIte, WP.spec_ok]; exact hcap_le
  intro max_auto hma_le
  step as ⟨max_occ, _⟩
  apply WP.spec_bind (block_scaled_was_a_select_stages_spec
    req.requested_tile_m req.requested_stages stage_stride_bytes req.groups tmem_columns
    cta_group ep_elem_bytes k_row_bytes (max_auto, max_occ)
    (decide (total_ctas <= UScalar.cast .U64 facts.multiprocessors)) facts htm8 hreq_stg_le hma_le)
  intro r_st hr_st
  cases r_st with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok stp =>
  obtain ⟨stages, smem_bytes⟩ := stp
  simp only [try_branch_ok, bind_ok]
  dsimp only at hr_st
  obtain ⟨hst1, hst32, hsm_ge2, hsm_le⟩ := hr_st
  step as ⟨occ, _⟩
  step as ⟨active_ctas, hact1⟩
  step as ⟨swizzle, hswz_ne⟩
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases req.gather_mode <;> simp only [WP.spec_ok]
  intro b1 _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  intro uses_tma _
  simp only [WP.spec_ok]
  have hsm_ge : stage_stride_bytes.val * stages.val + gemmStageTrailerNat stages.val ≤ smem_bytes.val := by
    unfold gemmStageTrailerNat; split_ifs <;> omega
  have hwtt : codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS.val = 2 := by
    simp [codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS]
  have hnot_wo : ¬ WeightOnly req.scale_mode := by
    rcases hbs with h | h <;> simp [WeightOnly, h]
  have htc_f : TensorCores facts.family := Or.inr hfam
  have hbw : BlockScaledWasA req {
      family := facts.family, tile_m := req.requested_tile_m, tile_n, tile_k,
      stages, cluster_ctas := cta_group, uses_cta_group_2 := decide (cta_group = 2#u32),
      warpgroups := 1#u32, threads_per_block := 256#u32, stage_stride_bytes, smem_bytes,
      tmem_columns, tmem_turns := codegen.gemm.plan.WEIGHT_ONLY_TMEM_TURNS, grid_block_n := 1#u32,
      pingpong := false, persistent := true, uses_clc := false, uses_tma, b_uses_tma := true,
      splits := 1#u32, swizzle, active_ctas } :=
    ⟨hgm, hbs, hfam, hcg_pair, htm_cases⟩
  refine ⟨?_, hbw, trivial⟩
  unfold GemmPlanOk; dsimp only
  exact ⟨rfl, by omega, (fun h => absurd hbw h.2.2.2.1), (fun h => absurd h.2 hnot_wo),
    htn8, htk_pos, hst1, (fun _ => hst32),
    (fun h => by
      rcases h with h | ⟨h, _⟩ | ⟨hwo, _⟩
      · rw [hfam] at h; cases h
      · rw [hfam] at h; cases h
      · exact absurd hwo hnot_wo),
    (fun _ => ⟨hss_pos, hss_mod, hsm_ge,
      (fun _ h => by
        rcases h with ⟨_, hne⟩ | ⟨_, hne, _⟩
        · exact absurd hfam hne
        · exact absurd hgm hne),
      (fun h => by rw [hgm] at h; cases h), hsm_le⟩),
    (fun h => by rw [hgm] at h; rcases h with h | h | h <;> cases h),
    hcl_14.1, hcl_14.2, (fun h => absurd (Or.inr (Or.inl hgm)) h), (fun _ => rfl), (fun _ => rfl),
    by decide, by decide, hthr_hw, Or.inl (by decide),
    (fun h => by rw [hgm] at h; cases h), (fun _ => ⟨by decide, Or.inl (by decide)⟩),
    htmem_hw, htmem512, Or.inr hwtt, by decide, by decide, hact1, hpdl, (fun h => by rw [hclc] at h; cases h),
    (fun _ => ⟨rfl, rfl⟩), (fun h => absurd (hgm.symm.trans h.1) (by simp)),
    (fun h => absurd htc_f h), (fun _ _ => htmem32),
    (fun _ _ h => by rw [hfam] at h; cases h),
    (fun h => by rw [hfam] at h; cases h),
    (fun _ _ _ => Or.inl hswz_ne),
    (fun h => whole_as_asked h hsp1),
    (fun h => by rw [hgm] at h; rcases h with h | h <;> cases h), by decide,
    (fun h => absurd (Or.inr (Or.inl (Or.inl hgm))) h)⟩

private theorem plan_block_scaled_was_a_gmm_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (rows : codegen.gemm.plan.GemmRows) (requested_cluster : Std.U32)
    (hgm : req.kind = .GroupedGmm)
    (hbs : req.scale_mode = .BlockScaledMxFp8 ∨ req.scale_mode = .BlockScaledNvFp4)
    (hfam : facts.family = .BlackwellTcgen05Tmem)
    (hclc : req.uses_clc = false)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hm : req.m.val > 0) (hn : req.n.val > 0) (hk : req.k.val > 0) :
    codegen.gemm.plan.plan_block_scaled_was_a_gmm req facts rows requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧ BlockScaledWasA req p ∧ p.persistent = true ⦄ := by
  unfold codegen.gemm.plan.plan_block_scaled_was_a_gmm
  step as ⟨eb, _⟩
  exact plan_block_scaled_was_a_gmm_with_ep_spec req facts rows.a_tma requested_cluster eb
    hgm hbs hfam hclc hpdl hm hn hk

@[step]
private theorem blackwell_dense_swapped_ab_eligible_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (b_parts : Std.U8) :
    codegen.gemm.plan.blackwell_dense_swapped_ab_eligible req facts b_parts ⦃ b =>
      b = true →
        req.kind = .Dense ∧
        req.scale_mode = .None ∧
        facts.family = .BlackwellTcgen05Tmem ∧
        facts.supports_tma = true ∧
        req.uses_clc = false ⦄ := by
  unfold codegen.gemm.plan.blackwell_dense_swapped_ab_eligible
  step as ⟨b, hb⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact False.elim h
  · simp only [↓reduceIte]
    obtain ⟨hk, hsc, hfam, htma⟩ := hb rfl
    have hacc :
        (if req.accumulate = true then ok false else ok (¬ req.uses_clc)) ⦃ b =>
          b = true →
            req.kind = .Dense ∧ req.scale_mode = .None ∧
            facts.family = .BlackwellTcgen05Tmem ∧ facts.supports_tma = true ∧
            req.uses_clc = false ⦄ := by
      cases req.accumulate
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases req.uses_clc
        · simp only [WP.spec_ok]; intro _; exact ⟨hk, hsc, hfam, htma, trivial⟩
        · simp only [WP.spec_ok]; intro h; exact absurd h (by decide)
      · simp only [↓reduceIte, WP.spec_ok]; exact fun h => absurd h Bool.false_ne_true
    cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · exact hacc
    · exact hacc
    · exact hacc
    · exact hacc
    · exact hacc
    · intro h; exact False.elim h
    · intro h; exact False.elim h

def swappedAbCtaGroupNat (req : codegen.gemm.plan.GemmPlanRequest) (requested_cluster : Std.U32) : ℕ :=
  if requested_cluster.val = 2 ∨ requested_cluster.val = 4 ∨
     (requested_cluster.val = 0 ∧ req.requested_tile_n.val = 256 ∧
      (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) then 2 else 1

@[step]
private theorem swapped_ab_cta_group_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (requested_cluster : Std.U32) :
    codegen.gemm.plan.swapped_ab_cta_group req requested_cluster ⦃ cg =>
      cg.val = swappedAbCtaGroupNat req requested_cluster ∧ (cg.val = 1 ∨ cg.val = 2) ⦄ := by
  unfold codegen.gemm.plan.swapped_ab_cta_group swappedAbCtaGroupNat
  by_cases h2 : requested_cluster = 2#u32
  · simp only [h2, ↓reduceIte]; rw [WP.spec_ok]
    have hv : (2#u32 : U32).val = 2 := rfl
    rw [hv]; simp only [true_or, ↓reduceIte]; exact ⟨trivial, Or.inr trivial⟩
  simp only [h2, ↓reduceIte]
  have hne2 : requested_cluster.val ≠ 2 := fun h => h2 (UScalar.eq_of_val_eq h)
  by_cases h4 : requested_cluster = 4#u32
  · simp only [h4, ↓reduceIte]; rw [WP.spec_ok]
    have hv : (4#u32 : U32).val = 4 := rfl
    rw [hv]; simp only [true_or, or_true, ↓reduceIte]; exact ⟨rfl, Or.inr rfl⟩
  simp only [h4, ↓reduceIte]
  have hne4 : requested_cluster.val ≠ 4 := fun h => h4 (UScalar.eq_of_val_eq h)
  by_cases h0 : requested_cluster = 0#u32
  · simp only [h0, ↓reduceIte]
    have h0v : (0#u32 : U32).val = 0 := rfl
    by_cases hn : req.requested_tile_n = 256#u32
    · simp only [hn, ↓reduceIte]
      have hnv : (256#u32 : U32).val = 256 := rfl
      apply WP.spec_bind (Pₘ := fun (b : Bool) => b = true ↔ req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)
      · generalize req.requested_tile_m = tm
        split
        · rw [WP.spec_ok]; exact ⟨fun _ => Or.inl (by decide), fun _ => rfl⟩
        · rw [WP.spec_ok]; exact ⟨fun _ => Or.inr (by decide), fun _ => rfl⟩
        · rename_i hne16 hne32
          rw [WP.spec_ok]
          refine ⟨fun h => (by cases h), fun hor => ?_⟩
          rcases hor with h | h
          · exact absurd (UScalar.eq_of_val_eq h) (by intro heq; exact hne16 heq)
          · exact absurd (UScalar.eq_of_val_eq h) (by intro heq; exact hne32 heq)
      intro b hb
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; rw [WP.spec_ok]
        have hnot : ¬(req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32) := fun h => by
          have := hb.mpr h; cases this
        have hcond : ¬((0#u32 : U32).val = 2 ∨ (0#u32 : U32).val = 4 ∨
            (0#u32 : U32).val = 0 ∧ (256#u32 : U32).val = 256 ∧
            (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) := by
          rw [h0v, hnv]; rintro (h | h | ⟨_, _, h⟩)
          · exact absurd h (by decide)
          · exact absurd h (by decide)
          · exact hnot h
        rw [ite_eq_right hcond]; exact ⟨rfl, Or.inl rfl⟩
      · simp only [↓reduceIte]; rw [WP.spec_ok]
        have hyes := hb.mp rfl
        have hcond : (0#u32 : U32).val = 2 ∨ (0#u32 : U32).val = 4 ∨
            (0#u32 : U32).val = 0 ∧ (256#u32 : U32).val = 256 ∧
            (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32) := Or.inr (Or.inr ⟨h0v, hnv, hyes⟩)
        rw [ite_eq_left hcond]; exact ⟨rfl, Or.inr rfl⟩
    · simp only [hn, ↓reduceIte]; rw [WP.spec_ok]
      have hnen : req.requested_tile_n.val ≠ 256 := fun h => hn (UScalar.eq_of_val_eq h)
      have hcond : ¬((0#u32 : U32).val = 2 ∨ (0#u32 : U32).val = 4 ∨
          (0#u32 : U32).val = 0 ∧ req.requested_tile_n.val = 256 ∧
          (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) := by
        rw [h0v]; rintro (h | h | ⟨_, h, _⟩)
        · exact absurd h (by decide)
        · exact absurd h (by decide)
        · exact hnen h
      rw [ite_eq_right hcond]; exact ⟨rfl, Or.inl rfl⟩
  · simp only [h0, ↓reduceIte]; rw [WP.spec_ok]
    have hne0 : requested_cluster.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
    have hcond : ¬(requested_cluster.val = 2 ∨ requested_cluster.val = 4 ∨
        requested_cluster.val = 0 ∧ req.requested_tile_n.val = 256 ∧
        (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) := by
      rintro (h | h | ⟨h, _, _⟩)
      · exact hne2 h
      · exact hne4 h
      · exact hne0 h
    rw [ite_eq_right hcond]; exact ⟨rfl, Or.inl rfl⟩

@[step]
private theorem is_swapped_ab_request_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (rows : codegen.gemm.plan.GemmRows) (requested_cluster : Std.U32) :
    codegen.gemm.plan.is_swapped_ab_request req facts rows requested_cluster ⦃ b =>
      b = true →
        req.kind = .Dense ∧
        req.scale_mode = .None ∧
        facts.family = .BlackwellTcgen05Tmem ∧
        req.uses_clc = false ∧
        ¬ isPackedRaw rows.a_raw ∧ ¬ isPackedRaw rows.b_raw ∧
        ((swappedAbCtaGroupNat req requested_cluster = 1 ∧
          (req.requested_tile_m.val = 8 ∨ req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) ∨
         (swappedAbCtaGroupNat req requested_cluster = 2 ∧
          (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64))) ⦄ := by
  unfold codegen.gemm.plan.is_swapped_ab_request
  step as ⟨el, hel⟩
  cases el
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [↓reduceIte]
  obtain ⟨hd, hsm, hfam, _, hclc⟩ := hel rfl
  cases rows.a_tma
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [↓reduceIte]
  cases rows.b_tma
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [↓reduceIte]
  cases ha_raw : rows.a_raw with
  | Packed _ _ => simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  | Elements dt_a =>
  cases hb_raw : rows.b_raw with
  | Packed _ _ => simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
  | Elements dt_b =>
  simp only [bind_ok, ↓reduceIte]
  have hna : ¬ isPackedRaw (.Elements dt_a) := by simp [isPackedRaw]
  have hnb : ¬ isPackedRaw (.Elements dt_b) := by simp [isPackedRaw]
  by_cases hcl4 : requested_cluster = 4#u32
  · simp only [hcl4, ↓reduceIte]
    have hnat4 : swappedAbCtaGroupNat req 4#u32 = 2 := by
      unfold swappedAbCtaGroupNat
      have hv : (4#u32 : U32).val = 4 := rfl
      rw [hv]; simp
    cases facts.supports_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    simp only [↓reduceIte]
    by_cases hpc4 : facts.portable_cluster_ctas >= 4#u32
    · simp only [hpc4, ↓reduceIte]
      cases req.persistent
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
      simp only [↓reduceIte]
      by_cases hn256 : req.n > 256#u32
      · simp only [hn256, ↓reduceIte]
        step as ⟨i0, _⟩
        by_cases hi0 : i0 > 0#u32
        · simp only [hi0, ↓reduceIte]
          apply WP.spec_bind (Pₘ := fun (b3 : Bool) => b3 = true →
            req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64)
          · generalize req.requested_tile_m = tm
            split
            · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
            · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (by decide))
            · simp only [WP.spec_ok]; intro h; cases h
          intro b3 hb3
          cases b3
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
          simp only [↓reduceIte]
          generalize req.requested_tile_n = tn
          split
          · simp only [WP.spec_ok]; intro _; exact ⟨hd, hsm, hfam, hclc, hna, hnb, Or.inr ⟨hnat4, hb3 rfl⟩⟩
          · simp only [WP.spec_ok]; intro _; exact ⟨hd, hsm, hfam, hclc, hna, hnb, Or.inr ⟨hnat4, hb3 rfl⟩⟩
          · simp only [WP.spec_ok]; intro h; cases h
        · simp only [hi0, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [hn256, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [hpc4, ↓reduceIte, WP.spec_ok]; intro h; cases h
  simp only [hcl4, ↓reduceIte]
  step as ⟨cg0, hcg0_eq, hcg0_v⟩
  by_cases h2 : cg0 = 2#u32
  · simp only [h2, ↓reduceIte]
    have hnat2 : swappedAbCtaGroupNat req requested_cluster = 2 := by rw [← hcg0_eq, h2]; rfl
    cases facts.supports_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
    simp only [↓reduceIte]
    step as ⟨i1, _⟩
    by_cases hi1 : i1 > 0#u32
    · simp only [hi1, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (b3 : Bool) => b3 = true →
        req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64)
      · generalize req.requested_tile_m = tm
        split
        · simp only [WP.spec_ok]; intro _; exact Or.inl (by decide)
        · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
        · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (by decide))
        · simp only [WP.spec_ok]; intro h; cases h
      intro b3 hb3
      cases b3
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
      simp only [↓reduceIte]
      generalize req.requested_tile_n = tn
      split
      · simp only [WP.spec_ok]; intro _; exact ⟨hd, hsm, hfam, hclc, hna, hnb, Or.inr ⟨hnat2, hb3 rfl⟩⟩
      · simp only [WP.spec_ok]; intro _; exact ⟨hd, hsm, hfam, hclc, hna, hnb, Or.inr ⟨hnat2, hb3 rfl⟩⟩
      · simp only [WP.spec_ok]; intro h; cases h
    · simp only [hi1, ↓reduceIte, WP.spec_ok]; intro h; cases h
  · simp only [h2, ↓reduceIte]
    have hnat1 : swappedAbCtaGroupNat req requested_cluster = 1 := by
      rw [← hcg0_eq]
      rcases hcg0_v with h | h
      · exact h
      · exact absurd (UScalar.eq_of_val_eq h) h2
    by_cases hcl1 : requested_cluster <= 1#u32
    · simp only [hcl1, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (b3 : Bool) => b3 = true →
        req.requested_tile_m.val = 8 ∨ req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)
      · generalize req.requested_tile_m = tm
        split
        · simp only [WP.spec_ok]; intro _; exact Or.inl (by decide)
        · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inl (by decide))
        · simp only [WP.spec_ok]; intro _; exact Or.inr (Or.inr (by decide))
        · simp only [WP.spec_ok]; intro h; cases h
      intro b3 hb3
      cases b3
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
      simp only [↓reduceIte]
      generalize req.requested_tile_n = tn
      split
      · simp only [WP.spec_ok]; intro _; exact ⟨hd, hsm, hfam, hclc, hna, hnb, Or.inl ⟨hnat1, hb3 rfl⟩⟩
      · simp only [WP.spec_ok]; intro _; exact ⟨hd, hsm, hfam, hclc, hna, hnb, Or.inl ⟨hnat1, hb3 rfl⟩⟩
      · simp only [WP.spec_ok]; intro h; cases h
    · simp only [hcl1, ↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem swapped_ab_check_b_n_minor_spec
    (b_n_minor : Bool) (family : codegen.legalize.NvidiaIsaFamily)
    (dtype : codegen.ir.MmaDType) (n local_n : Std.U32) :
    codegen.gemm.plan.swapped_ab_check_b_n_minor b_n_minor family dtype n local_n ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.swapped_ab_check_b_n_minor
  cases b_n_minor
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨b⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨o, _⟩
  cases o with
  | none => simp only [WP.spec_ok]
  | some swz =>
    step as ⟨b1, _⟩
    cases b1 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

@[step]
private theorem swapped_ab_tmem_spec
    (takes_turns : Bool) (tile_m max_tmem_columns : Std.U32) :
    codegen.gemm.plan.swapped_ab_tmem takes_turns tile_m max_tmem_columns ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        (p.1.val = 1 ∨ p.1.val = 2) ∧
        32 ≤ p.2.val ∧ p.2.val ≤ max_tmem_columns.val ∧ p.2.val ≤ 512 ∧
        (takes_turns = false → p.1.val = 1) ⦄ := by
  unfold codegen.gemm.plan.swapped_ab_tmem
  unfold codegen.gemm.plan.blackwell_swapped_ab_tmem_turn_stride
  simp only [bind_ok]
  cases takes_turns
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [try_branch_ok, bind_ok]
      obtain ⟨_, _, h512, hvalid⟩ := hr
      have h32 : 32 ≤ val.val := by rcases hvalid with h | h | h | h | h <;> omega
      by_cases hgt : val > max_tmem_columns
      · rw [ite_eq_left hgt]; exact (WP.spec_ok _).mpr trivial
      · rw [ite_eq_right hgt]; exact (WP.spec_ok _).mpr ⟨Or.inl rfl, h32, by scalar_tac, h512, rfl⟩
  · simp only [↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok val =>
      obtain ⟨turns, cols⟩ := val
      simp only [try_branch_ok, bind_ok]
      dsimp only at hr
      obtain ⟨ht, hcmax, hc512, hvalid⟩ := hr
      have h32 : 32 ≤ cols.val := by rcases hvalid with h | h | h | h | h <;> omega
      change (if cols > max_tmem_columns then ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TmemBudgetExceeded)
        else ok (core.result.Result.Ok (turns, cols))) ⦃ _ ⦄
      by_cases hgt : cols > max_tmem_columns
      · rw [ite_eq_left hgt]; exact (WP.spec_ok _).mpr trivial
      · rw [ite_eq_right hgt]; exact (WP.spec_ok _).mpr ⟨ht, h32, hcmax, hc512, fun h => by cases h⟩

@[step]
private theorem blackwell_swapped_ab_epilogue_box_spec
    (out_dtype : codegen.gemm.plan.GemmOutputDType)
    (tile_m avail_smem : Std.U32) (allow_double persistent : Bool) :
    codegen.gemm.plan.blackwell_swapped_ab_epilogue_box out_dtype tile_m avail_smem allow_double persistent ⦃ t =>
      t.2.2.val ≤ avail_smem.val ⦄ := by
  unfold codegen.gemm.plan.blackwell_swapped_ab_epilogue_box
  have hbox : ∀ (cap stride : Std.U32), cap.val ≤ 32 → stride.val ≤ 512 →
      (do
        let chunk_m ← if tile_m >= cap then ok cap else ok tile_m
        if chunk_m = 0#u32 then ok (0#u32, 0#u32, 0#u32)
        else do
          let b ← core.num.U32.is_multiple_of chunk_m 8#u32
          if b = true then do
            let one ← chunk_m * stride
            if one > avail_smem then ok (0#u32, 0#u32, 0#u32)
            else if allow_double = true then
              if persistent = true then do
                let i ← one * 2#u32
                if i <= avail_smem then ok (chunk_m, 2#u32, i) else ok (chunk_m, 1#u32, one)
              else if tile_m > chunk_m then do
                let i ← one * 2#u32
                if i <= avail_smem then ok (chunk_m, 2#u32, i) else ok (chunk_m, 1#u32, one)
              else ok (chunk_m, 1#u32, one)
            else ok (chunk_m, 1#u32, one)
          else ok (0#u32, 0#u32, 0#u32)) ⦃ t => t.2.2.val ≤ avail_smem.val ⦄ := by
    intro cap stride hcap hstr
    apply WP.spec_bind (Pₘ := fun (cm : Std.U32) => cm.val ≤ 32)
    · by_cases hge : tile_m >= cap
      · simp only [hge, ↓reduceIte, WP.spec_ok]; exact hcap
      · simp only [hge, ↓reduceIte, WP.spec_ok]; scalar_tac
    intro chunk_m hcm_le
    by_cases h0 : chunk_m = 0#u32
    · simp only [h0, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [h0, ↓reduceIte]
    step as ⟨b, _⟩
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [↓reduceIte]
    have hm1 : chunk_m.val * stride.val ≤ U32.max := by
      have := Nat.mul_le_mul hcm_le hstr; rw [U32.max_eq]; omega
    step as ⟨one, hone⟩
    have hone_le : one.val ≤ 16384 := by
      have := Nat.mul_le_mul hcm_le hstr; omega
    by_cases hgt : one > avail_smem
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact Nat.zero_le _
    simp only [hgt, ↓reduceIte]
    have hone_av : one.val ≤ avail_smem.val := by scalar_tac
    have hm2 : one.val * (2#u32 : U32).val ≤ U32.max := by
      have h2 : (2#u32 : U32).val = 2 := rfl; rw [h2, U32.max_eq]; omega
    cases allow_double
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hone_av
    simp only [↓reduceIte]
    cases persistent
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases htm : tile_m > chunk_m
      · simp only [htm, ↓reduceIte]
        step as ⟨i, _⟩
        by_cases hi : i <= avail_smem
        · simp only [hi, ↓reduceIte, WP.spec_ok]; scalar_tac
        · simp only [hi, ↓reduceIte, WP.spec_ok]; exact hone_av
      · simp only [htm, ↓reduceIte, WP.spec_ok]; exact hone_av
    · simp only [↓reduceIte]
      step as ⟨i, _⟩
      by_cases hi : i <= avail_smem
      · simp only [hi, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [hi, ↓reduceIte, WP.spec_ok]; exact hone_av
  cases out_dtype
  · exact hbox 16#u32 512#u32 (by decide) (by decide)
  · exact hbox 32#u32 256#u32 (by decide) (by decide)
  · exact hbox 32#u32 256#u32 (by decide) (by decide)
  · simp only [WP.spec_ok]; exact Nat.zero_le _
  · simp only [WP.spec_ok]; exact Nat.zero_le _
  · simp only [WP.spec_ok]; exact Nat.zero_le _

@[step]
private theorem swapped_ab_ring_budget_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (raw_stage max_smem_bytes : Std.U32) (allow_double : Bool) :
    codegen.gemm.plan.swapped_ab_ring_budget req raw_stage max_smem_bytes allow_double ⦃ bud =>
      bud.val ≤ max_smem_bytes.val ⦄ := by
  unfold codegen.gemm.plan.swapped_ab_ring_budget
  by_cases h0 : (req.requested_stages != 0#u32) = true
  · rw [ite_eq_left h0]; exact (WP.spec_ok _).mpr (le_refl max_smem_bytes.val)
  rw [ite_eq_right h0]
  step as ⟨avail, hav_le, hav_fit⟩
  step as ⟨_, _, ep_res, hep_le⟩
  by_cases he0 : ep_res > 0#u32
  · rw [ite_eq_left he0]
    have hadd : ep_res.val + 1024 ≤ U32.max := by
      have hav_pos : avail.val > 0 := by scalar_tac
      have := hav_fit hav_pos; omega
    step as ⟨i, hi⟩
    by_cases hgt : max_smem_bytes > i
    · rw [ite_eq_left hgt]
      have hsub : ep_res.val ≤ max_smem_bytes.val := by scalar_tac
      apply WP.spec_mono (U32.sub_spec hsub)
      intro red hred; omega
    · rw [ite_eq_right hgt]; exact (WP.spec_ok _).mpr (le_refl max_smem_bytes.val)
  · rw [ite_eq_right he0]; exact (WP.spec_ok _).mpr (le_refl max_smem_bytes.val)

set_option maxHeartbeats 800000 in
private theorem plan_blackwell_dense_swapped_ab_spec
    (req : codegen.gemm.plan.GemmPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (rows : codegen.gemm.plan.GemmRows) (requested_cluster : Std.U32)
    (hd : req.kind = .Dense) (hsm : req.scale_mode = .None)
    (hfam : facts.family = .BlackwellTcgen05Tmem) (hclc : req.uses_clc = false)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hm : req.m.val > 0) (hn : req.n.val > 0) (hk : req.k.val > 0)
    (hcg_tm :
      (swappedAbCtaGroupNat req requested_cluster = 1 ∧
        (req.requested_tile_m.val = 8 ∨ req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) ∨
      (swappedAbCtaGroupNat req requested_cluster = 2 ∧
        (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64))) :
    codegen.gemm.plan.plan_blackwell_dense_swapped_ab req facts rows requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧ BlackwellDenseSwappedAb req p ∧ p.uses_tma = true ∧ p.b_uses_tma = true ⦄ := by
  unfold codegen.gemm.plan.plan_blackwell_dense_swapped_ab
  step as ⟨cg, hcg_eq, hcg_12⟩
  apply WP.spec_bind (Pₘ := fun (cl : Std.U32) =>
    (cg.val = 1 → cl.val = 1) ∧ (cg.val = 2 → cl.val = 2 ∨ cl.val = 4) ∧
    1 ≤ cl.val ∧ cl.val ≤ 4)
  · by_cases h4 : requested_cluster = 4#u32
    · simp only [h4, ↓reduceIte]
      by_cases hc2 : cg = 2#u32
      · simp only [hc2, ↓reduceIte, WP.spec_ok]
        exact ⟨fun h => absurd h (by decide), fun _ => Or.inr rfl, by decide, by decide⟩
      · simp only [hc2, ↓reduceIte, WP.spec_ok]
        exact ⟨fun h => h, fun h => Or.inl h, by omega, by omega⟩
    · simp only [h4, ↓reduceIte, WP.spec_ok]
      exact ⟨fun h => h, fun h => Or.inl h, by omega, by omega⟩
  intro cluster_ctas ⟨hcl_1, hcl_2, hcl_lo, hcl_hi⟩
  have hcg_cases : (cg.val = 1 ∧ (req.requested_tile_m.val = 8 ∨ req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32)) ∨
      (cg.val = 2 ∧ (req.requested_tile_m.val = 16 ∨ req.requested_tile_m.val = 32 ∨ req.requested_tile_m.val = 64)) := by
    rw [hcg_eq]; exact hcg_tm
  have htm8 : 8 ≤ req.requested_tile_m.val := by rcases hcg_cases with ⟨_, h⟩ | ⟨_, h⟩ <;> omega
  have hmul_tn : (128#u32 : U32).val * cg.val ≤ U32.max := by
    have h128 : (128#u32 : U32).val = 128 := rfl; rw [h128, U32.max_eq]; omega
  step as ⟨tile_n, htn_eq⟩
  have hcg_nz : cg.val ≠ 0 := by omega
  step as ⟨local_m, _⟩
  step as ⟨r_tk, htk_s⟩
  cases r_tk with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tile_k =>
  simp only [try_branch_ok, bind_ok]
  by_cases hthr : 256#u32 > facts.max_threads_per_block
  · simp only [hthr, ↓reduceIte, WP.spec_ok]
  simp only [hthr, ↓reduceIte]
  have hthr_hw : 256 ≤ facts.max_threads_per_block.val := by scalar_tac
  step as ⟨b_al⟩
  cases b_al
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨r_nm⟩
  cases r_nm with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok _ =>
  simp only [try_branch_ok, bind_ok]
  step as ⟨swizzle, _⟩
  apply WP.spec_bind (Pₘ := fun (b1 : Bool) => b1 = false → swizzle ≠ .None)
  · cases swizzle <;> rw [WP.spec_ok]
    · intro h; cases h
    · intro _ hne; cases hne
    · intro _ hne; cases hne
    · intro _ hne; cases hne
  intro b1 hswz_ne
  cases b1
  swap
  · simp only [↓reduceIte, WP.spec_ok]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hswz_ok : swizzle ≠ .None := hswz_ne rfl
  step as ⟨b2, _⟩
  cases b2
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  have htn_bounds : 8 ≤ tile_n.val ∧ tile_n.val ≤ 512 := by
    have h128 : (128#u32 : U32).val = 128 := rfl; omega
  apply WP.spec_bind (gemm_grid_spec req facts.family facts req.requested_tile_m tile_n tile_k cg cluster_ctas
    req.persistent false hm hn hk htm8 htn_bounds.1 (fun _ => htn_bounds.2) htk_s hcl_lo (by omega))
  intro r_grid hgrid
  cases r_grid with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok gv =>
  obtain ⟨splits, active_ctas, grid_block_n, takes_turns⟩ := gv
  simp only [try_branch_ok, bind_ok]
  dsimp only at hgrid
  obtain ⟨hs1, hact1, hb1, hsteps, hcol, hasked, hnumbered, _, htake⟩ := hgrid
  step as ⟨r_tm, htm_s⟩
  cases r_tm with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tv =>
  obtain ⟨tmem_turns, tmem_columns⟩ := tv
  simp only [try_branch_ok, bind_ok]
  dsimp only at htm_s
  obtain ⟨hturns, hc32, hcmax, hc512, hsingle⟩ := htm_s
  step as ⟨r_raw, _⟩
  cases r_raw with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok raw_stage =>
  simp only [try_branch_ok, bind_ok]
  step as ⟨allow_double⟩
  step as ⟨budget, hbud_le⟩
  apply WP.spec_bind (gemm_stage_budget_bounded_spec raw_stage budget req.requested_stages codegen.gemm.plan.GEMM_MAX_STAGES)
  intro r_st hst_s
  cases r_st with
  | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok sv =>
  obtain ⟨stages, stage_stride_bytes, base_smem⟩ := sv
  simp only [try_branch_ok, bind_ok]
  dsimp only at hst_s
  obtain ⟨hst1, hst32, _, hss_pos, hss_mod, hbase_eq, hbase_bud, _, _⟩ := hst_s
  have hbase_le : base_smem.val ≤ facts.max_smem_bytes.val := le_trans hbase_bud hbud_le
  apply WP.spec_bind (Pₘ := fun (sl : Std.U32) => base_smem.val + sl.val ≤ facts.max_smem_bytes.val)
  · by_cases hgt : facts.max_smem_bytes > base_smem
    · simp only [hgt, ↓reduceIte]
      apply WP.spec_mono (U32.sub_spec (by scalar_tac))
      intro d hd_eq; omega
    · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
  intro ep_slack hslack
  step as ⟨_, _, ep_smem, hep_le⟩
  by_cases hep0 : ep_smem = 0#u32
  · rw [ite_eq_left hep0]; exact (WP.spec_ok _).mpr trivial
  rw [ite_eq_right hep0]
  have hsm_le : base_smem.val + ep_smem.val ≤ facts.max_smem_bytes.val := by omega
  have hsm_fit : base_smem.val + ep_smem.val ≤ U32.max := by
    have : facts.max_smem_bytes.val ≤ U32.max := by scalar_tac
    omega
  step as ⟨smem_bytes, hsm_eq⟩
  have hswab : BlackwellDenseSwappedAb req {
      family := facts.family, tile_m := req.requested_tile_m, tile_n, tile_k,
      stages, cluster_ctas, uses_cta_group_2 := decide (cg = 2#u32),
      warpgroups := 1#u32, threads_per_block := 256#u32, stage_stride_bytes, smem_bytes,
      tmem_columns, tmem_turns, grid_block_n, pingpong := false, persistent := req.persistent,
      uses_clc := false, uses_tma := true, b_uses_tma := true, splits, swizzle, active_ctas } := by
    refine ⟨hd, hfam, ?_⟩
    dsimp only
    have h128 : (128#u32 : U32).val = 128 := rfl
    rcases hcg_cases with ⟨h1, hm_c⟩ | ⟨h2, hm_c⟩
    · left; refine ⟨hcl_1 h1, ?_, by omega, hm_c⟩
      rw [decide_eq_false_iff_not]; intro heq; rw [heq] at h1; exact absurd h1 (by decide)
    · right; refine ⟨hcl_2 h2, ?_, by omega, hm_c⟩
      rw [decide_eq_true_eq]; exact UScalar.eq_of_val_eq h2
  have hnot_wo : ¬ WeightOnly req.scale_mode := by simp [WeightOnly, hsm]
  have htc_f : TensorCores facts.family := Or.inr hfam
  have hturns_ok :
      ¬ GemmTmemTakesTurns req facts.family (decide (cg = 2#u32)) req.requested_tile_m.val tile_n.val
          cluster_ctas.val splits.val active_ctas.val req.persistent →
      tmem_turns.val = 1 := by
    intro hnt
    apply hsingle
    apply Bool.eq_false_iff.mpr
    intro ht
    exact hnt (htake.mp ht)
  refine ⟨?_, hswab⟩
  unfold GemmPlanOk; dsimp only
  exact ⟨rfl, by omega, (fun h => absurd hswab h.2.2.2.2), (fun h => absurd h.2 hnot_wo),
    htn_bounds.1, htk_s, hst1, (fun _ => hst32),
    (fun h => by
      rcases h with h | ⟨h, _⟩ | ⟨hwo, _⟩
      · rw [hfam] at h; cases h
      · rw [hfam] at h; cases h
      · exact absurd hwo hnot_wo),
    (fun _ => ⟨hss_pos, hss_mod, by omega,
      (fun _ h => by
        rcases h with ⟨_, hne⟩ | ⟨hne, _, _⟩
        · exact absurd hfam hne
        · exact absurd hd hne),
      (fun h => by rw [hd] at h; cases h), by omega⟩),
    (fun h => by rw [hd] at h; rcases h with h | h | h <;> cases h),
    by omega, by omega, (fun h => absurd (Or.inl hd) h), hsteps,
    (fun h => by rw [hd] at h; rcases h with h | h | h <;> cases h),
    by decide, by decide, hthr_hw, Or.inl (by decide),
    (fun h => by rw [hd] at h; cases h), (fun _ => ⟨by decide, Or.inl (by decide)⟩),
    hcmax, hc512, hturns, hb1, hs1, hact1, hpdl, (fun h => by rw [hclc] at h; cases h),
    (fun h => by rw [hd] at h; rcases h with h | h <;> cases h),
    (fun h => absurd (hd.symm.trans h.1) (by simp)),
    (fun h => absurd htc_f h), (fun _ _ => hc32),
    (fun _ _ h => by rw [hfam] at h; cases h),
    (fun h => by rw [hfam] at h; cases h),
    (fun _ _ _ => Or.inl hswz_ok),
    hasked,
    (fun h => by rw [hd] at h; rcases h with h | h <;> cases h), hnumbered,
    hturns_ok⟩

@[step]
private theorem gemm_try_double_ctas_spec
    (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) (facts : codegen.legalize.NvidiaTargetFacts)
    (tile_m tile_n tile_k cta_group cluster_ctas warpgroups : Std.U32)
    (persistent a_tma : Bool) (stage_smem smem_bytes splits : Std.U32)
    (active_ctas tmem_turns tmem_columns : Std.U32)
    (hcl1 : 1 ≤ cluster_ctas.val) (hcl4 : cluster_ctas.val ≤ 4)
    (hact : 1 ≤ active_ctas.val)
    (hcmax : tmem_columns.val ≤ facts.max_tmem_columns.val) (hc512 : tmem_columns.val ≤ 512)
    (hturns : tmem_turns.val = 1 ∨ tmem_turns.val = 2)
    (hc32 : f = .BlackwellTcgen05Tmem → 32 ≤ tmem_columns.val)
    (hnonbw : f ≠ .BlackwellTcgen05Tmem → tmem_turns.val = 1)
    (hcur_turns : ¬ GemmTmemTakesTurns req f (decide (cta_group = 2#u32)) tile_m.val tile_n.val
        cluster_ctas.val splits.val active_ctas.val persistent → tmem_turns.val = 1) :
    codegen.gemm.plan.gemm_try_double_ctas req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
      warpgroups persistent a_tma stage_smem smem_bytes splits (active_ctas, tmem_turns, tmem_columns) ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        1 ≤ res.1.val ∧
        res.2.2.val ≤ facts.max_tmem_columns.val ∧ res.2.2.val ≤ 512 ∧
        (res.2.1.val = 1 ∨ res.2.1.val = 2) ∧
        (f = .BlackwellTcgen05Tmem → 32 ≤ res.2.2.val) ∧
        (¬ GemmTmemTakesTurns req f (decide (cta_group = 2#u32)) tile_m.val tile_n.val
            cluster_ctas.val splits.val res.1.val persistent → res.2.1.val = 1) ⦄ := by
  unfold codegen.gemm.plan.gemm_try_double_ctas
  cases persistent
  · change (ok (core.result.Result.Ok (active_ctas, tmem_turns, tmem_columns))) ⦃ _ ⦄
    exact (WP.spec_ok _).mpr ⟨hact, hcmax, hc512, hturns, hc32, hcur_turns⟩
  change (if req.uses_clc = true then ok (core.result.Result.Ok (active_ctas, tmem_turns, tmem_columns)) else _) ⦃ _ ⦄
  cases req.uses_clc
  swap
  · rw [ite_eq_left rfl]; exact (WP.spec_ok _).mpr ⟨hact, hcmax, hc512, hturns, hc32, hcur_turns⟩
  rw [ite_eq_right (by decide)]
  step as ⟨amp, hamp⟩
  apply WP.spec_bind (Pₘ := fun (bw : Bool) =>
    bw = true →
      (req.kind = .Dense ∨ req.kind = .GroupedGmm) ∧
      f = .BlackwellTcgen05Tmem ∧ req.scale_mode = .None ∧
      cluster_ctas.val = 1 ∧ req.m.val > 0 ∧ req.n.val > 0 ∧
      (tile_m.val = 64 ∨ tile_m.val = 128) ∧ 1 ≤ tile_n.val)
  · cases amp
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (blackwell_shallow_2cta_fits_spec req f facts tile_m tile_n tile_k cluster_ctas tmem_columns smem_bytes)
      intro b hb hbt
      obtain ⟨hk, hf, hsm, hcl, hm, hn, _, htm, htn, _, _⟩ := hb hbt
      exact ⟨hk, hf, hsm, hcl, hm, hn, htm, htn⟩
    · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h
  intro bw hbw
  have hdouble : (amp = true ∨ bw = true) →
      (do
        let i ← core.num.U32.saturating_mul facts.multiprocessors 2#u32
        let double_ctas ← codegen.gemm.plan.derive_gemm_active_ctas true i cluster_ctas 1#u32 1#u32
        let i1 ← lift (UScalar.cast .U64 double_ctas)
        let b ← codegen.gemm.plan.can_launch i1 1#u32 1#u32
        if b = true then
          if bw = true then
            if tmem_turns > 1#u32 then do
              let b1 ← codegen.gemm.plan.GemmKernelKind.is_grouped req.kind
              if b1 = true then ok (core.result.Result.Ok (double_ctas, tmem_turns, tmem_columns))
              else do
                let b2 ← codegen.gemm.plan.GemmScaleMode.is_per_step req.scale_mode
                if b2 = true then ok (core.result.Result.Ok (double_ctas, tmem_turns, tmem_columns))
                else do
                  let i2 ← req.m - 1#u32
                  let i3 ← i2 / tile_m
                  let tiles_m ← i3 + 1#u32
                  let i4 ← req.n - 1#u32
                  let i5 ← i4 / tile_n
                  let tiles_n ← i5 + 1#u32
                  let i6 ← lift (UScalar.cast .U64 tiles_m)
                  let i7 ← lift (UScalar.cast .U64 tiles_n)
                  let i8 ← core.num.U64.saturating_mul i6 i7
                  let i9 ← lift (UScalar.cast .U64 splits)
                  let total ← core.num.U64.saturating_mul i8 i9
                  let i10 ← double_ctas / cluster_ctas
                  let i11 ← lift (UScalar.cast .U64 i10)
                  if total <= i11 then do
                    let r ← codegen.gemm.plan.gemm_tmem req f facts tile_m tile_n tile_k cta_group false
                    let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                    match cf with
                    | core.ops.control_flow.ControlFlow.Continue val =>
                      let (turns1, cols1) := val
                      ok (core.result.Result.Ok (double_ctas, turns1, cols1))
                    | core.ops.control_flow.ControlFlow.Break residual =>
                      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                        (Std.U32 × Std.U32 × Std.U32) (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
                  else ok (core.result.Result.Ok (double_ctas, tmem_turns, tmem_columns))
            else ok (core.result.Result.Ok (double_ctas, tmem_turns, tmem_columns))
          else ok (core.result.Result.Ok (double_ctas, tmem_turns, tmem_columns))
        else ok (core.result.Result.Ok (active_ctas, tmem_turns, tmem_columns))) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok res =>
          1 ≤ res.1.val ∧
          res.2.2.val ≤ facts.max_tmem_columns.val ∧ res.2.2.val ≤ 512 ∧
          (res.2.1.val = 1 ∨ res.2.1.val = 2) ∧
          (f = .BlackwellTcgen05Tmem → 32 ≤ res.2.2.val) ∧
          (¬ GemmTmemTakesTurns req f (decide (cta_group = 2#u32)) tile_m.val tile_n.val
              cluster_ctas.val splits.val res.1.val true → res.2.1.val = 1) ⦄ := by
    intro hor
    step as ⟨i, _⟩
    apply WP.spec_bind (derive_gemm_active_ctas_spec true i cluster_ctas 1#u32 1#u32 hcl1 (by omega) (by decide) (by decide) (by decide))
    intro double_ctas hdc1
    simp only [lift, bind_ok]
    step as ⟨b_launch, _⟩
    cases b_launch
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨hact, hcmax, hc512, hturns, hc32, hcur_turns⟩
    simp only [↓reduceIte]
    cases hbw_c : bw
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      have hamp_t : amp = true := hor.resolve_right (by rw [hbw_c]; decide)
      have hf_amp : f = .AmpereAdaMmaSync := hamp hamp_t
      have ht1 : tmem_turns.val = 1 := hnonbw (by rw [hf_amp]; intro h; cases h)
      exact ⟨hdc1, hcmax, hc512, hturns, hc32, fun _ => ht1⟩
    simp only [↓reduceIte]
    obtain ⟨_, hfbw, _, hcl1_eq, hm, hn, htm_v, htn1⟩ := hbw hbw_c
    by_cases htgt : tmem_turns > 1#u32
    swap
    · simp only [htgt, ↓reduceIte, WP.spec_ok]
      have ht1 : tmem_turns.val = 1 := by
        have : tmem_turns.val ≤ 1 := by scalar_tac
        omega
      exact ⟨hdc1, hcmax, hc512, hturns, hc32, fun _ => ht1⟩
    simp only [htgt, ↓reduceIte]
    step as ⟨b1, hb1⟩
    cases b1
    swap
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨hdc1, hcmax, hc512, hturns, hc32, fun hnt => absurd (Or.inr (Or.inl (hb1.mp rfl))) hnt⟩
    simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b2, hb2⟩
    cases b2
    swap
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨hdc1, hcmax, hc512, hturns, hc32, fun hnt => absurd (Or.inl (hb2.mp rfl)) hnt⟩
    simp only [Bool.false_eq_true, ↓reduceIte]
    have htm_nz : tile_m.val ≠ 0 := by omega
    have htn_nz : tile_n.val ≠ 0 := by omega
    step as ⟨i2, hi2⟩
    step as ⟨i3, hi3⟩
    have hi3_fit : i3.val + 1 ≤ U32.max := by
      have : i3.val ≤ i2.val := by rw [hi3]; exact Nat.div_le_self _ _
      have : req.m.val ≤ U32.max := by scalar_tac
      omega
    step as ⟨tiles_m, htm_eq⟩
    step as ⟨i4, hi4⟩
    step as ⟨i5, hi5⟩
    have hi5_fit : i5.val + 1 ≤ U32.max := by
      have : i5.val ≤ i4.val := by rw [hi5]; exact Nat.div_le_self _ _
      have : req.n.val ≤ U32.max := by scalar_tac
      omega
    step as ⟨tiles_n, htn_eq⟩
    step as ⟨i8, hi8⟩
    step as ⟨total, htot⟩
    have hcl_nz : cluster_ctas.val ≠ 0 := by omega
    step as ⟨i10, hi10⟩
    by_cases hle : total <= UScalar.cast .U64 i10
    · simp only [hle, ↓reduceIte]
      step as ⟨rtm, htm_r⟩
      cases rtm with
      | Err _ => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
      | Ok val =>
        obtain ⟨turns1, cols1⟩ := val
        simp only [try_branch_ok, bind_ok]
        dsimp only at htm_r
        obtain ⟨ht1_12, hc1_max, hc1_512, hc1_32, h1_eq, _⟩ := htm_r
        exact (WP.spec_ok _).mpr ⟨hdc1, hc1_max, hc1_512, ht1_12, hc1_32, fun _ => h1_eq⟩
    · simp only [hle, ↓reduceIte, WP.spec_ok]
      refine ⟨hdc1, hcmax, hc512, hturns, hc32, fun hnt => False.elim (hnt ?_)⟩
      right; right; right; refine ⟨rfl, ?_⟩
      have hpeers1 : blackwellAMcastPeersNat f (decide (cta_group = 2#u32)) cluster_ctas.val = 1 := by
        unfold blackwellAMcastPeersNat; rw [hfbw, hcl1_eq]; simp
      have hcd1 : ∀ k : ℕ, k ⌈/⌉ 1 = k := fun k => by
        rw [Nat.ceilDiv_eq_add_pred_div]; omega
      rw [hpeers1, hcd1]
      have hgt : (UScalar.cast .U64 i10).val < total.val := by scalar_tac
      have hi10_c : (UScalar.cast .U64 i10).val = double_ctas.val / cluster_ctas.val := by
        rw [U32.cast_U64_val_eq, hi10]
      have htm_c : (UScalar.cast .U64 tiles_m).val = (req.m.val - 1) / tile_m.val + 1 := by
        rw [U32.cast_U64_val_eq, htm_eq, hi3, hi2]
      have htn_c : (UScalar.cast .U64 tiles_n).val = (req.n.val - 1) / tile_n.val + 1 := by
        rw [U32.cast_U64_val_eq, htn_eq, hi5, hi4]
      have hsp_c : (UScalar.cast .U64 splits).val = splits.val := U32.cast_U64_val_eq _
      rw [htot, hi8, htm_c, htn_c, hsp_c, hi10_c] at hgt
      exact hgt
  cases amp
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases bw
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨hact, hcmax, hc512, hturns, hc32, hcur_turns⟩
    · simp only [↓reduceIte]
      exact hdouble (Or.inr rfl)
  · simp only [↓reduceIte]
    exact hdouble (Or.inl rfl)

@[step]
private theorem tile_requires_both_tma_spec
    (exec_family : codegen.legalize.NvidiaIsaFamily)
    (cta_group cluster_ctas tile_n : Std.U32) :
    codegen.gemm.plan.tile_requires_both_tma exec_family cta_group cluster_ctas tile_n ⦃ _ => True ⦄ := by
  unfold codegen.gemm.plan.tile_requires_both_tma
  step as ⟨i, _⟩
  by_cases h : i > 1#u32
  · simp only [h, ↓reduceIte, WP.spec_ok]
  · simp only [h, ↓reduceIte]
    cases exec_family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]

set_option maxHeartbeats 1600000 in
private theorem plan_gemm_rows_cluster_once_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (rows : codegen.gemm.plan.GemmRows)
    (requested_cluster : Std.U32)
    (hm : req.m.val > 0) (hn : req.n.val > 0) (hk : req.k.val > 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true)
    (hgrp : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) → req.persistent = true ∧ req.uses_clc = false)
    (hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge) (hnot_merge : req.kind ≠ .LinearCeMerge)
    (hnot_wo : ¬ WeightOnly req.scale_mode)
    (hminor : ¬ TensorCores facts.family → rows.b_n_minor = false)
    (hboth : rows.b_n_minor = false → ¬ TensorCores facts.family → rows.b_tma = rows.a_tma) :
    codegen.gemm.plan.plan_gemm_rows_cluster_once req facts rows requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧
          (¬ MnTgmm req → ¬ BlockScaledWasA req p → rows.b_n_minor = false → rows.b_tma = rows.a_tma → p.b_uses_tma = p.uses_tma) ∧
          ((((facts.family = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
             (facts.family = .BlackwellConsumerMmaTma ∧ ¬(p.uses_tma = true ∧ p.b_uses_tma = true) ∧
              (p.uses_tma = true ∨ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)))) ∨
            p.persistent = false) →
            (isPackedRaw rows.a_raw ∨ isPackedRaw rows.b_raw) →
            req.kind ≠ .GroupedTgmm →
            p.stages.val ≤ pinnedRingKCapNat req.k.val p.tile_k.val p.splits.val (isDenseKind req.kind)) ⦄ := by
  unfold codegen.gemm.plan.plan_gemm_rows_cluster_once
  step as ⟨wasa, hwasa⟩
  cases wasa
  swap
  · simp only [↓reduceIte]
    obtain ⟨hgm, hbs, hfam, _, hclc_f, _⟩ := hwasa rfl
    apply WP.spec_mono (plan_block_scaled_was_a_gmm_spec req facts rows requested_cluster hgm hbs hfam hclc_f hpdl hm hn hk)
    intro r hr
    cases r with
    | Err _ => trivial
    | Ok p =>
      obtain ⟨hok, hbw, hpers⟩ := hr
      refine ⟨hok, fun _ hnot _ _ => absurd hbw hnot, fun h _ _ => ?_⟩
      rcases h with (⟨hf, _⟩ | ⟨hf, _⟩) | hp
      · rw [hfam] at hf; cases hf
      · rw [hfam] at hf; cases hf
      · rw [hpers] at hp; cases hp
  simp only [Bool.false_eq_true, ↓reduceIte]
  step as ⟨swab, hswab⟩
  cases swab
  swap
  · simp only [↓reduceIte]
    obtain ⟨hd, hsm, hfam, hclc_f, hna, hnb, hcg_tm⟩ := hswab rfl
    apply WP.spec_mono (plan_blackwell_dense_swapped_ab_spec req facts rows requested_cluster
      hd hsm hfam hclc_f hpdl hm hn hk hcg_tm)
    intro r hr
    cases r with
    | Err _ => trivial
    | Ok p =>
      obtain ⟨hok, _, hat, hbt⟩ := hr
      refine ⟨hok, fun _ _ _ _ => by rw [hat, hbt], fun _ hpack _ => ?_⟩
      rcases hpack with ha | hb
      · exact absurd ha hna
      · exact absurd hb hnb
  simp only [Bool.false_eq_true, ↓reduceIte]
  step as ⟨is_ce, hce⟩
  apply WP.spec_bind (Pₘ := fun (p : Bool) =>
    ((req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) → p = true) ∧
    (req.kind = .Dense → req.persistent = true → p = true))
  · cases is_ce
    · cases hp : req.persistent
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨(fun h => by have := (hgrp h).1; rw [hp] at this; cases this), (fun _ h => by cases h)⟩
      · simp
    · have := hce.mp rfl
      simp [this]
  intro persistent ⟨hpersist, hpersist_dense⟩
  step as ⟨rf, hf⟩
  cases rf with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok f =>
  simp only [try_branch_ok, bind_ok]
  have hcores : TensorCores facts.family → f = facts.family := fun h => by
    rcases hf with h1 | h1
    · exact h1
    · exact absurd h h1.2.1
  have hsync : ¬ TensorCores facts.family → ¬ TensorCores f := fun h => by
    rcases hf with h1 | h1
    · rw [h1]; exact h
    · rw [h1.1]; simp [TensorCores]
  step as ⟨rt, ht⟩
  cases rt with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok t =>
  obtain ⟨tile_m, tile_n, cta_group, cluster_ctas, warpgroups, pingpong⟩ := t
  simp only [try_branch_ok, bind_ok]
  dsimp only at ht
  obtain ⟨htm, htn, htn_bw, hcg, hcl1, hcl4, hwg, hcg_kind, hhop_cl⟩ := ht
  have hcg0 : cta_group.val > 0 := by omega
  have hcl0 : cluster_ctas.val > 0 := by omega
  have hcg1 : cta_group.val = 1 → decide (cta_group = 2#u32) = false := fun h => by
    rw [decide_eq_false_iff_not]
    intro h2
    rw [h2] at h
    exact absurd h (by decide)
  step as ⟨rk⟩
  cases rk with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok tile_k =>
  simp only [try_branch_ok, bind_ok]
  step as ⟨rq⟩
  cases rq with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok _ =>
  simp only [try_branch_ok, bind_ok]
  step as ⟨rl, hlaid⟩
  cases rl with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok laid =>
  obtain ⟨swizzle, loaded, raw_bytes⟩ := laid
  simp only [try_branch_ok, bind_ok]
  dsimp only at hlaid ⊢
  obtain ⟨hsw_mn, hsw, hla, hlegal, hkminor, hraw_a, hraw_b⟩ := hlaid
  have hbody :
      (f = .HopperWgmmaTma → cluster_ctas.val = 2 → loaded.b_tma = true) →
      (do
        let r5 ← codegen.gemm.plan.gemm_threads req f facts warpgroups loaded.a_tma
        let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
        match cf5 with
        | core.ops.control_flow.ControlFlow.Continue val4 =>
          if tile_k = 0#u32 then
            ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else do
            let uses_mbarrier ← codegen.gemm.plan.gemm_uses_mbarrier f loaded
            let streams ← codegen.gemm.plan.ring_streams_across_tiles req f persistent uses_mbarrier
            let b3 ← codegen.gemm.plan.is_packed_raw loaded.a_raw
            let packed ← if b3 = true then ok true else codegen.gemm.plan.is_packed_raw loaded.b_raw
            let stage_split_cap ←
              if streams = true then ok false
              else if packed = true then codegen.gemm.plan.GemmKernelKind.is_dense req.kind
              else ok false
            let r6 ← codegen.gemm.plan.gemm_grid req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
              persistent stage_split_cap
            let cf6 ← core.result.Result.Insts.CoreOpsTry.branch r6
            match cf6 with
            | core.ops.control_flow.ControlFlow.Continue val5 =>
              let (splits, active_ctas, grid_block_n, takes_turns) := val5
              let r7 ← codegen.gemm.plan.gemm_tmem req f facts tile_m tile_n tile_k cta_group takes_turns
              let cf7 ← core.result.Result.Insts.CoreOpsTry.branch r7
              match cf7 with
              | core.ops.control_flow.ControlFlow.Continue val6 =>
                let (tmem_turns, tmem_columns) := val6
                let r8 ← codegen.gemm.plan.gemm_stages req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                  warpgroups persistent loaded raw_bytes splits tmem_columns
                let cf8 ← core.result.Result.Insts.CoreOpsTry.branch r8
                match cf8 with
                | core.ops.control_flow.ControlFlow.Continue val7 =>
                  let (stages, stage_stride_bytes, base_smem) := val7
                  let b5 ← match f with
                    | codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync => ok false
                    | codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma => ok false
                    | codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem => ok true
                    | codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma => ok false
                  let ep_slack ←
                    if b5 = true then
                      codegen.gemm.plan.blackwell_epilogue_slack_smem req f facts (tile_m, tile_n, tile_k, cluster_ctas)
                        persistent (raw_bytes > 0#u32) tmem_columns base_smem
                    else
                      codegen.gemm.plan.hopper_epilogue_slack_smem facts base_smem val4 tmem_columns
                  let b6 ← if loaded.a_tma = true then ok true else ok loaded.b_tma
                  let (_, _, hop_ep) ← codegen.gemm.plan.hopper_epilogue_tma_box req f warpgroups tile_n ep_slack b6 persistent
                  let bw_total ← codegen.gemm.plan.blackwell_epilogue_and_prefix_smem req f tile_m tile_n cta_group splits loaded.a_tma loaded.b_tma ep_slack
                  let ep_smem ← if hop_ep > 0#u32 then ok hop_ep else ok bw_total
                  let smem_bytes ← base_smem + ep_smem
                  let i1 ← core.num.U32.saturating_mul stages stage_stride_bytes
                  let r9 ← codegen.gemm.plan.gemm_try_double_ctas req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                    warpgroups persistent loaded.a_tma i1 smem_bytes splits (active_ctas, tmem_turns, tmem_columns)
                  let cf9 ← core.result.Result.Insts.CoreOpsTry.branch r9
                  match cf9 with
                  | core.ops.control_flow.ControlFlow.Continue val8 =>
                    let (active_ctas1, tmem_turns1, tmem_columns1) := val8
                    ok (core.result.Result.Ok ({
                      family := facts.family, tile_m, tile_n, tile_k, stages, cluster_ctas,
                      uses_cta_group_2 := decide (cta_group = 2#u32), warpgroups, threads_per_block := val4,
                      stage_stride_bytes, smem_bytes, tmem_columns := tmem_columns1, tmem_turns := tmem_turns1,
                      grid_block_n, pingpong, persistent,
                      uses_clc := req.uses_clc, uses_tma := loaded.a_tma, b_uses_tma := loaded.b_tma, splits, swizzle,
                      active_ctas := active_ctas1 } : codegen.gemm.plan.GemmLaunchPlan))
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
                codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
        | core.ops.control_flow.ControlFlow.Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok p => GemmPlanOk p req facts ∧
            (¬ MnTgmm req → ¬ BlockScaledWasA req p → rows.b_n_minor = false → rows.b_tma = rows.a_tma → p.b_uses_tma = p.uses_tma) ∧
            ((((facts.family = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
               (facts.family = .BlackwellConsumerMmaTma ∧ ¬(p.uses_tma = true ∧ p.b_uses_tma = true) ∧
                (p.uses_tma = true ∨ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)))) ∨
              p.persistent = false) →
              (isPackedRaw rows.a_raw ∨ isPackedRaw rows.b_raw) →
              req.kind ≠ .GroupedTgmm →
              p.stages.val ≤ pinnedRingKCapNat req.k.val p.tile_k.val p.splits.val (isDenseKind req.kind)) ⦄ := by
    intro hhop_b
    step as ⟨rth, hth⟩
    cases rth with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok threads =>
    simp only [try_branch_ok, bind_ok]
    obtain ⟨hth128, hth1024, hthmax, hthmod, hthwg⟩ := hth
    by_cases htk0 : tile_k = 0#u32
    · simp only [htk0, ↓reduceIte]
      exact (WP.spec_ok _).mpr trivial
    simp only [htk0, ↓reduceIte]
    have htk : 1 ≤ tile_k.val := by scalar_tac
    step as ⟨uses_mbarrier, _⟩
    step as ⟨streams, _⟩
    step as ⟨pa, _⟩
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases pa
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨_, _⟩
      · simp only [↓reduceIte, WP.spec_ok]
    intro packed _
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases streams
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases packed
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨_, _⟩
      · simp only [↓reduceIte, WP.spec_ok]
    intro stage_split_cap _
    apply WP.spec_bind (gemm_grid_spec req f facts tile_m tile_n tile_k cta_group cluster_ctas persistent stage_split_cap
      hm hn hk (by omega) htn htn_bw htk hcl1 (by omega))
    intro rg hg
    cases rg with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok grid =>
    obtain ⟨splits, active_ctas, band, takes_turns⟩ := grid
    simp only [try_branch_ok, bind_ok]
    dsimp only [uncurry] at hg ⊢
    obtain ⟨hs1, hact, hb1, hsteps, hcol, hasked, hnumbered, _, htake⟩ := hg
    step as ⟨rtm, htmem⟩
    cases rtm with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok tmem =>
    obtain ⟨tmem_turns, tmem_columns⟩ := tmem
    simp only [try_branch_ok, bind_ok]
    dsimp only at htmem ⊢
    obtain ⟨hturns, hcmax, hc512, hc32, hsingle, hnonbw_tmem⟩ := htmem
    step as ⟨rs, hs⟩
    cases rs with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok ring =>
    obtain ⟨stages, stage_bytes, base_smem⟩ := ring
    simp only [try_branch_ok, bind_ok]
    dsimp only at hs
    obtain ⟨⟨hst1, hst6, hsb, hsbmod, hfit, hexact, hsummary, hsmax⟩, _, hst8, hst_kcap⟩ := hs
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases f <;> simp only [WP.spec_ok]
    intro is_bw_sl _
    apply WP.spec_bind (Pₘ := fun (sl : Std.U32) => base_smem.val ≤ facts.max_smem_bytes.val → base_smem.val + sl.val ≤ facts.max_smem_bytes.val)
    · cases is_bw_sl
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact hopper_epilogue_slack_smem_spec facts base_smem threads tmem_columns
      · simp only [↓reduceIte]
        exact blackwell_epilogue_slack_smem_spec req f facts tile_m tile_n tile_k cluster_ctas persistent
          (decide (raw_bytes > 0#u32)) tmem_columns base_smem
    intro ep_slack hslack
    apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
    · cases loaded.a_tma
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    intro ep_tma _
    apply WP.spec_bind (hopper_epilogue_tma_box_spec req f warpgroups tile_n ep_slack ep_tma persistent)
    rintro ⟨_, _, hop_ep⟩ ⟨hhop_le, hhop_zero⟩
    dsimp only at hhop_le hhop_zero
    apply WP.spec_bind (blackwell_epilogue_and_prefix_smem_spec req f tile_m tile_n cta_group splits loaded.a_tma loaded.b_tma ep_slack)
    intro bw_total ⟨hbw_le, hbw_zero⟩
    have hep_sel :
        (if hop_ep > 0#u32 then ok hop_ep else ok bw_total) ⦃ ep_smem =>
          ep_smem.val ≤ ep_slack.val ∧
          (((f ≠ .HopperWgmmaTma ∧ f ≠ .BlackwellTcgen05Tmem) ∨
            (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm)) →
            ep_smem.val = 0) ⦄ := by
      by_cases hh : hop_ep > 0#u32
      · simp only [hh, ↓reduceIte, WP.spec_ok]
        exact ⟨hhop_le, fun h => hhop_zero (h.elim (fun hf' => Or.inl hf'.1) Or.inr)⟩
      · simp only [hh, ↓reduceIte, WP.spec_ok]
        exact ⟨hbw_le, fun h => hbw_zero (h.elim (fun hf' => Or.inl hf'.2) Or.inr)⟩
    apply WP.spec_bind hep_sel
    intro ep_smem ⟨hep_le, hep_zero⟩
    have hsm_le_max : base_smem.val + ep_smem.val ≤ facts.max_smem_bytes.val := by
      have := hslack hsmax
      omega
    have hsm_fit : base_smem.val + ep_smem.val ≤ U32.max := by
      have : facts.max_smem_bytes.val ≤ U32.max := by scalar_tac
      omega
    step as ⟨smem_bytes, hsm_eq⟩
    step as ⟨stage_smem, _⟩
    have hcur_turns :
        ¬ GemmTmemTakesTurns req f (decide (cta_group = 2#u32)) tile_m.val tile_n.val
            cluster_ctas.val splits.val active_ctas.val persistent →
        tmem_turns.val = 1 := by
      intro hnt
      apply hsingle
      apply Bool.eq_false_iff.mpr
      intro ht
      exact hnt (htake.mp ht)
    apply WP.spec_bind (gemm_try_double_ctas_spec req f facts tile_m tile_n tile_k cta_group cluster_ctas
      warpgroups persistent loaded.a_tma stage_smem smem_bytes splits active_ctas tmem_turns tmem_columns
      hcl1 hcl4 hact hcmax hc512 hturns hc32 hnonbw_tmem hcur_turns)
    intro r9 hr9
    cases r9 with
    | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
    | Ok dbl =>
    obtain ⟨active_ctas1, tmem_turns1, tmem_columns1⟩ := dbl
    simp only [try_branch_ok, bind_ok]
    dsimp only at hr9
    obtain ⟨hact1, hcmax1, hc512_1, hturns1, hc32_1, hturns1_f⟩ := hr9
    have hexact' : req.kind ≠ .LinearCe →
        ((facts.family ≠ .HopperWgmmaTma ∧ facts.family ≠ .BlackwellTcgen05Tmem) ∨
          (req.kind ≠ .Dense ∧ req.kind ≠ .GroupedGmm ∧ req.kind ≠ .GroupedTgmm)) →
        smem_bytes.val = stage_bytes.val * stages.val + gemmStageTrailerNat stages.val := by
      intro hne hnot_hd
      have hep0 : ep_smem.val = 0 := hep_zero (by
        rcases hnot_hd with ⟨hf1, hf2⟩ | hk'
        · left
          rcases hf with h1 | h1
          · rw [h1]; exact ⟨hf1, hf2⟩
          · rw [h1.1]; constructor <;> simp
        · exact Or.inr hk')
      have := hexact hne
      omega
    have hst8' : (facts.family = .AmpereAdaMmaSync ∨
        (facts.family = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true)) ∨
        (WeightOnly req.scale_mode ∧ ¬(facts.family = .BlackwellTcgen05Tmem ∧ 64 ≤ tile_n.val))) → stages.val ≤ 8 := by
      rintro (h | ⟨h, hnt⟩ | ⟨hwo, _⟩)
      · exact hst8 (Or.inl (hf.elim (fun h1 => h1.trans h) (fun h1 => h1.1)))
      · rcases hf with h1 | h1
        · exact hst8 (Or.inr ⟨h1.trans h, hnt⟩)
        · exact hst8 (Or.inl h1.1)
      · exact absurd hwo hnot_wo
    have hst_kcap' :
        (((facts.family = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
          (facts.family = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true) ∧
           (loaded.a_tma = true ∨ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)))) ∨
         persistent = false) →
        (isPackedRaw rows.a_raw ∨ isPackedRaw rows.b_raw) →
        req.kind ≠ .GroupedTgmm →
        stages.val ≤ pinnedRingKCapNat req.k.val tile_k.val splits.val (isDenseKind req.kind) := by
      intro hreset hpack hntgmm
      have hreset' :
          ((f = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
           (f = .BlackwellConsumerMmaTma ∧ ¬(loaded.a_tma = true ∧ loaded.b_tma = true))) ∨
          persistent = false := by
        rcases hreset with (⟨h, hng⟩ | ⟨h, hnt, hok⟩) | hnp
        · exact Or.inl (Or.inl ⟨hf.elim (fun h1 => h1.trans h) (fun h1 => h1.1), hng⟩)
        · rcases hf with h1 | h1
          · exact Or.inl (Or.inr ⟨h1.trans h, hnt⟩)
          · rcases hok with hat | hng
            · have : rows.a_tma = true := hla hat
              rw [h1.2.2] at this; cases this
            · exact Or.inl (Or.inl ⟨h1.1, hng⟩)
        · exact Or.inr hnp
      have hpack' : isPackedRaw loaded.a_raw ∨ isPackedRaw loaded.b_raw := by
        rw [hraw_a, hraw_b]; exact hpack
      exact hst_kcap hreset' hpack' hntgmm
    have hhop_ok :
        facts.family = .HopperWgmmaTma →
        decide (cta_group = 2#u32) = false ∧
        (cluster_ctas.val = 2 → req.kind = .Dense ∧ tile_m.val = 256 ∧ persistent = true ∧
          req.uses_clc = false ∧ loaded.b_tma = true) := by
      intro hfh
      have hfeq : f = .HopperWgmmaTma := (hcores (Or.inl hfh)).trans hfh
      obtain ⟨hcg_h, hcl_h⟩ := hhop_cl hfeq
      refine ⟨hcg1 hcg_h, fun h2 => ?_⟩
      obtain ⟨hkd, htm256, hpr, hclc0⟩ := hcl_h h2
      exact ⟨hkd, htm256, hpersist_dense hkd hpr, hclc0, hhop_b hfeq h2⟩
    have hturns_ok :
        ¬ GemmTmemTakesTurns req facts.family (decide (cta_group = 2#u32)) tile_m.val tile_n.val cluster_ctas.val splits.val active_ctas1.val persistent →
        tmem_turns1.val = 1 := by
      intro hnt
      apply hturns1_f
      intro ht
      apply hnt
      rcases hf with h1 | h1
      · rw [← h1]; exact ht
      · have hne : f ≠ .BlackwellTcgen05Tmem := by rw [h1.1]; intro h; cases h
        have hfb_ne : facts.family ≠ .BlackwellTcgen05Tmem := fun h => h1.2.1 (Or.inr h)
        unfold GemmTmemTakesTurns blackwellAMcastPeersNat at ht ⊢
        generalize hff : facts.family = ff at hfb_ne ⊢
        rcases f with _ | _ | _ | _ <;> try exact absurd rfl hne
        all_goals rcases ff with _ | _ | _ | _ <;> try exact absurd rfl hfb_ne
        all_goals exact ht
    apply (WP.spec_ok _).mpr
    simp only [GemmPlanOk]
    refine ⟨⟨trivial, by omega, fun _ => htm, fun h => absurd h.2 hnot_wo, htn, htk, hst1, fun _ => hst6, hst8',
      fun _ => ⟨hsb, hsbmod, by omega, hexact', fun h hn => (hsummary h (hsync hn)).trans (by omega), by omega⟩, ?_,
      hcl1, hcl4, fun h => hcg1 (hcg_kind h), hsteps, ?_,
      by omega, hth1024, hthmax, Or.inl (by omega), fun h => absurd h hnot_gemv.1, fun _ => ⟨hth128, Or.inl hthmod⟩,
      hcmax1, hc512_1, hturns1, hb1, hs1, hact1, hpdl, hclc,
      fun h => ⟨(hgrp h).2, hpersist h⟩, ?_, ?_,
      fun _ h => hc32_1 (by rw [hcores (Or.inr h)]; exact h),
      fun _ hne h => hthwg (by rw [hcores (Or.inl h)]; exact h) hne,
      hhop_ok,
      fun hl h hmn => hlegal hl (by rw [hcores h]; exact h) hmn, hasked,
      (fun h => by rcases h with h | h; exacts [absurd h hnot_gemv.1, absurd h hnot_gemv.2]), hnumbered,
      hturns_ok⟩,
      fun hmn _ h hb => (hkminor hmn h hb).1, hst_kcap'⟩
    · rintro (h | h | h)
      · exact absurd h hnot_gemv.1
      · exact absurd h hnot_gemv.2
      · exact absurd h hnot_merge
    · rintro (h | h | h)
      · exact hcol (Or.inl h)
      · exact hcol (Or.inr h)
      · exact absurd h hnot_merge
    · exact hsw_mn
    · intro h hl
      by_cases hmn : MnTgmm req
      · exact hsw_mn hmn
      · refine hsw ?_ (Or.inl (hsync h))
        rw [← (hkminor hmn (hminor h) (hboth (hminor h) h)).2 (hsync h)]
        exact hl
  have hcont :
      (f = .HopperWgmmaTma → cluster_ctas.val = 2 → loaded.b_tma = true) →
      (do
        let b4 ← codegen.gemm.plan.tile_requires_both_tma f cta_group cluster_ctas tile_n
        if b4 = true then
          if loaded.a_tma = true then
            if loaded.b_tma = true then
              let r5 ← codegen.gemm.plan.gemm_threads req f facts warpgroups loaded.a_tma
              let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
              match cf5 with
              | core.ops.control_flow.ControlFlow.Continue val4 =>
                if tile_k = 0#u32 then
                  ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
                else do
                  let uses_mbarrier ← codegen.gemm.plan.gemm_uses_mbarrier f loaded
                  let streams ← codegen.gemm.plan.ring_streams_across_tiles req f persistent uses_mbarrier
                  let b3 ← codegen.gemm.plan.is_packed_raw loaded.a_raw
                  let packed ← if b3 = true then ok true else codegen.gemm.plan.is_packed_raw loaded.b_raw
                  let stage_split_cap ←
                    if streams = true then ok false
                    else if packed = true then codegen.gemm.plan.GemmKernelKind.is_dense req.kind
                    else ok false
                  let r6 ← codegen.gemm.plan.gemm_grid req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                    persistent stage_split_cap
                  let cf6 ← core.result.Result.Insts.CoreOpsTry.branch r6
                  match cf6 with
                  | core.ops.control_flow.ControlFlow.Continue val5 =>
                    let (splits, active_ctas, grid_block_n, takes_turns) := val5
                    let r7 ← codegen.gemm.plan.gemm_tmem req f facts tile_m tile_n tile_k cta_group takes_turns
                    let cf7 ← core.result.Result.Insts.CoreOpsTry.branch r7
                    match cf7 with
                    | core.ops.control_flow.ControlFlow.Continue val6 =>
                      let (tmem_turns, tmem_columns) := val6
                      let r8 ← codegen.gemm.plan.gemm_stages req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                        warpgroups persistent loaded raw_bytes splits tmem_columns
                      let cf8 ← core.result.Result.Insts.CoreOpsTry.branch r8
                      match cf8 with
                      | core.ops.control_flow.ControlFlow.Continue val7 =>
                        let (stages, stage_stride_bytes, base_smem) := val7
                        let b5 ← match f with
                          | codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync => ok false
                          | codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma => ok false
                          | codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem => ok true
                          | codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma => ok false
                        let ep_slack ←
                          if b5 = true then
                            codegen.gemm.plan.blackwell_epilogue_slack_smem req f facts (tile_m, tile_n, tile_k, cluster_ctas)
                              persistent (raw_bytes > 0#u32) tmem_columns base_smem
                          else
                            codegen.gemm.plan.hopper_epilogue_slack_smem facts base_smem val4 tmem_columns
                        let b6 ← if loaded.a_tma = true then ok true else ok loaded.b_tma
                        let (_, _, hop_ep) ← codegen.gemm.plan.hopper_epilogue_tma_box req f warpgroups tile_n ep_slack b6 persistent
                        let bw_total ← codegen.gemm.plan.blackwell_epilogue_and_prefix_smem req f tile_m tile_n cta_group splits loaded.a_tma loaded.b_tma ep_slack
                        let ep_smem ← if hop_ep > 0#u32 then ok hop_ep else ok bw_total
                        let smem_bytes ← base_smem + ep_smem
                        let i1 ← core.num.U32.saturating_mul stages stage_stride_bytes
                        let r9 ← codegen.gemm.plan.gemm_try_double_ctas req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                          warpgroups persistent loaded.a_tma i1 smem_bytes splits (active_ctas, tmem_turns, tmem_columns)
                        let cf9 ← core.result.Result.Insts.CoreOpsTry.branch r9
                        match cf9 with
                        | core.ops.control_flow.ControlFlow.Continue val8 =>
                          let (active_ctas1, tmem_turns1, tmem_columns1) := val8
                          ok (core.result.Result.Ok ({
                            family := facts.family, tile_m, tile_n, tile_k, stages, cluster_ctas,
                            uses_cta_group_2 := decide (cta_group = 2#u32), warpgroups, threads_per_block := val4,
                            stage_stride_bytes, smem_bytes, tmem_columns := tmem_columns1, tmem_turns := tmem_turns1,
                            grid_block_n, pingpong, persistent,
                            uses_clc := req.uses_clc, uses_tma := loaded.a_tma, b_uses_tma := loaded.b_tma, splits, swizzle,
                            active_ctas := active_ctas1 } : codegen.gemm.plan.GemmLaunchPlan))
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
                      codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
        else
          let r5 ← codegen.gemm.plan.gemm_threads req f facts warpgroups loaded.a_tma
          let cf5 ← core.result.Result.Insts.CoreOpsTry.branch r5
          match cf5 with
          | core.ops.control_flow.ControlFlow.Continue val4 =>
            if tile_k = 0#u32 then
              ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.TileUnsupportedOnFamily)
            else do
              let uses_mbarrier ← codegen.gemm.plan.gemm_uses_mbarrier f loaded
              let streams ← codegen.gemm.plan.ring_streams_across_tiles req f persistent uses_mbarrier
              let b3 ← codegen.gemm.plan.is_packed_raw loaded.a_raw
              let packed ← if b3 = true then ok true else codegen.gemm.plan.is_packed_raw loaded.b_raw
              let stage_split_cap ←
                if streams = true then ok false
                else if packed = true then codegen.gemm.plan.GemmKernelKind.is_dense req.kind
                else ok false
              let r6 ← codegen.gemm.plan.gemm_grid req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                persistent stage_split_cap
              let cf6 ← core.result.Result.Insts.CoreOpsTry.branch r6
              match cf6 with
              | core.ops.control_flow.ControlFlow.Continue val5 =>
                let (splits, active_ctas, grid_block_n, takes_turns) := val5
                let r7 ← codegen.gemm.plan.gemm_tmem req f facts tile_m tile_n tile_k cta_group takes_turns
                let cf7 ← core.result.Result.Insts.CoreOpsTry.branch r7
                match cf7 with
                | core.ops.control_flow.ControlFlow.Continue val6 =>
                  let (tmem_turns, tmem_columns) := val6
                  let r8 ← codegen.gemm.plan.gemm_stages req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                    warpgroups persistent loaded raw_bytes splits tmem_columns
                  let cf8 ← core.result.Result.Insts.CoreOpsTry.branch r8
                  match cf8 with
                  | core.ops.control_flow.ControlFlow.Continue val7 =>
                    let (stages, stage_stride_bytes, base_smem) := val7
                    let b5 ← match f with
                      | codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync => ok false
                      | codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma => ok false
                      | codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem => ok true
                      | codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma => ok false
                    let ep_slack ←
                      if b5 = true then
                        codegen.gemm.plan.blackwell_epilogue_slack_smem req f facts (tile_m, tile_n, tile_k, cluster_ctas)
                          persistent (raw_bytes > 0#u32) tmem_columns base_smem
                      else
                        codegen.gemm.plan.hopper_epilogue_slack_smem facts base_smem val4 tmem_columns
                    let b6 ← if loaded.a_tma = true then ok true else ok loaded.b_tma
                    let (_, _, hop_ep) ← codegen.gemm.plan.hopper_epilogue_tma_box req f warpgroups tile_n ep_slack b6 persistent
                    let bw_total ← codegen.gemm.plan.blackwell_epilogue_and_prefix_smem req f tile_m tile_n cta_group splits loaded.a_tma loaded.b_tma ep_slack
                    let ep_smem ← if hop_ep > 0#u32 then ok hop_ep else ok bw_total
                    let smem_bytes ← base_smem + ep_smem
                    let i1 ← core.num.U32.saturating_mul stages stage_stride_bytes
                    let r9 ← codegen.gemm.plan.gemm_try_double_ctas req f facts (tile_m, tile_n, tile_k, cta_group, cluster_ctas)
                      warpgroups persistent loaded.a_tma i1 smem_bytes splits (active_ctas, tmem_turns, tmem_columns)
                    let cf9 ← core.result.Result.Insts.CoreOpsTry.branch r9
                    match cf9 with
                    | core.ops.control_flow.ControlFlow.Continue val8 =>
                      let (active_ctas1, tmem_turns1, tmem_columns1) := val8
                      ok (core.result.Result.Ok ({
                        family := facts.family, tile_m, tile_n, tile_k, stages, cluster_ctas,
                        uses_cta_group_2 := decide (cta_group = 2#u32), warpgroups, threads_per_block := val4,
                        stage_stride_bytes, smem_bytes, tmem_columns := tmem_columns1, tmem_turns := tmem_turns1,
                        grid_block_n, pingpong, persistent,
                        uses_clc := req.uses_clc, uses_tma := loaded.a_tma, b_uses_tma := loaded.b_tma, splits, swizzle,
                        active_ctas := active_ctas1 } : codegen.gemm.plan.GemmLaunchPlan))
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
                  codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              codegen.gemm.plan.GemmLaunchPlan (core.convert.FromSame codegen.gemm.plan.GemmPlanError) residual) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok p => GemmPlanOk p req facts ∧
            (¬ MnTgmm req → ¬ BlockScaledWasA req p → rows.b_n_minor = false → rows.b_tma = rows.a_tma → p.b_uses_tma = p.uses_tma) ∧
            ((((facts.family = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
               (facts.family = .BlackwellConsumerMmaTma ∧ ¬(p.uses_tma = true ∧ p.b_uses_tma = true) ∧
                (p.uses_tma = true ∨ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)))) ∨
              p.persistent = false) →
              (isPackedRaw rows.a_raw ∨ isPackedRaw rows.b_raw) →
              req.kind ≠ .GroupedTgmm →
              p.stages.val ≤ pinnedRingKCapNat req.k.val p.tile_k.val p.splits.val (isDenseKind req.kind)) ⦄ := by
    intro hhop_b
    step as ⟨b_need⟩
    cases b_need
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact hbody hhop_b
    · simp only [↓reduceIte]
      by_cases hat : loaded.a_tma = true
      · rw [ite_eq_left hat]
        by_cases hbt : loaded.b_tma = true
        · rw [ite_eq_left hbt]; exact hbody hhop_b
        · rw [ite_eq_right hbt]; exact (WP.spec_ok _).mpr trivial
      · rw [ite_eq_right hat]; exact (WP.spec_ok _).mpr trivial
  clear hbody
  apply WP.spec_bind (Pₘ := fun b3 : Bool => b3 = true ↔ f = .HopperWgmmaTma)
  · cases f <;> rw [WP.spec_ok] <;> constructor <;> intro h <;> first | rfl | cases h
  intro b3 hb3
  cases b3
  · rw [ite_eq_right (by decide)]
    exact hcont (fun hf => by have := hb3.mpr hf; cases this)
  · rw [ite_eq_left rfl]
    by_cases hcl_gt : cluster_ctas > 1#u32
    · rw [ite_eq_left hcl_gt]
      by_cases hbt : loaded.b_tma = true
      · rw [ite_eq_left hbt]; exact hcont (fun _ _ => hbt)
      · rw [ite_eq_right hbt]; exact (WP.spec_ok _).mpr trivial
    · rw [ite_eq_right hcl_gt]
      exact hcont (fun _ h2 => by
        have hle : cluster_ctas.val ≤ 1 := by scalar_tac
        omega)

set_option maxHeartbeats 800000 in
private theorem plan_gemm_rows_cluster_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (rows : codegen.gemm.plan.GemmRows)
    (requested_cluster : Std.U32)
    (hm : req.m.val > 0) (hn : req.n.val > 0) (hk : req.k.val > 0)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true)
    (hclc : req.uses_clc = true → facts.supports_clc = true)
    (hgrp : (req.kind = .GroupedGmm ∨ req.kind = .GroupedTgmm) → req.persistent = true ∧ req.uses_clc = false)
    (hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge) (hnot_merge : req.kind ≠ .LinearCeMerge)
    (hnot_wo : ¬ WeightOnly req.scale_mode)
    (hminor : ¬ TensorCores facts.family → rows.b_n_minor = false)
    (hboth : rows.b_n_minor = false → ¬ TensorCores facts.family → rows.b_tma = rows.a_tma) :
    codegen.gemm.plan.plan_gemm_rows_cluster req facts rows requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧
          (¬ MnTgmm req → ¬ BlockScaledWasA req p → rows.b_n_minor = false → rows.b_tma = rows.a_tma → p.b_uses_tma = p.uses_tma) ∧
          ((((facts.family = .AmpereAdaMmaSync ∧ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)) ∨
             (facts.family = .BlackwellConsumerMmaTma ∧ ¬(p.uses_tma = true ∧ p.b_uses_tma = true) ∧
              (p.uses_tma = true ∨ ¬(req.kind = .GroupedGmm ∧ ¬ WeightOnly req.scale_mode)))) ∨
            p.persistent = false) →
            (isPackedRaw rows.a_raw ∨ isPackedRaw rows.b_raw) →
            req.kind ≠ .GroupedTgmm →
            p.stages.val ≤ pinnedRingKCapNat req.k.val p.tile_k.val p.splits.val (isDenseKind req.kind)) ⦄ := by
  unfold codegen.gemm.plan.plan_gemm_rows_cluster
  apply WP.spec_bind (plan_gemm_rows_cluster_once_spec req facts rows requested_cluster
    hm hn hk hpdl hclc hgrp hnot_gemv hnot_merge hnot_wo hminor hboth)
  intro r hr
  cases r with
  | Ok p => exact (WP.spec_ok _).mpr hr
  | Err gpe =>
    cases gpe <;> simp only [WP.spec_ok]
    by_cases hrc0 : requested_cluster = 0#u32
    · rw [ite_eq_left hrc0]
      by_cases htm128 : req.requested_tile_m = 128#u32
      · rw [ite_eq_left htm128]
        apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaIsaFamily × Bool) => p.1 = facts.family)
        · cases facts.family <;> simp only [WP.spec_ok]
        rintro ⟨nif, b⟩ hnif
        dsimp only at hnif; subst hnif
        change ((if b = true then do
          let (gkk, b1) ←
            match req.kind with
            | codegen.gemm.plan.GemmKernelKind.Dense => ok (codegen.gemm.plan.GemmKernelKind.Dense, true)
            | codegen.gemm.plan.GemmKernelKind.GroupedGmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedGmm, true)
            | codegen.gemm.plan.GemmKernelKind.GroupedTgmm => ok (codegen.gemm.plan.GemmKernelKind.GroupedTgmm, false)
            | codegen.gemm.plan.GemmKernelKind.SplitKGemv => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemv, false)
            | codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge => ok (codegen.gemm.plan.GemmKernelKind.SplitKGemvMerge, false)
            | codegen.gemm.plan.GemmKernelKind.LinearCe => ok (codegen.gemm.plan.GemmKernelKind.LinearCe, false)
            | codegen.gemm.plan.GemmKernelKind.LinearCeMerge => ok (codegen.gemm.plan.GemmKernelKind.LinearCeMerge, false)
          if b1 = true then
            if facts.portable_cluster_ctas ≥ 2#u32 then
              codegen.gemm.plan.plan_gemm_rows_cluster_once { req with kind := gkk } { facts with family := facts.family } rows 2#u32
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
        else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded))
          : Result (core.result.Result codegen.gemm.plan.GemmLaunchPlan codegen.gemm.plan.GemmPlanError)) ⦃ _ ⦄
        cases b
        · rw [ite_eq_right Bool.false_ne_true]; exact (WP.spec_ok _).mpr trivial
        · rw [ite_eq_left rfl]
          apply WP.spec_bind (Pₘ := fun (p : codegen.gemm.plan.GemmKernelKind × Bool) => p.1 = req.kind)
          · cases req.kind <;> simp only [WP.spec_ok]
          rintro ⟨gkk, b1⟩ hgkk
          dsimp only at hgkk; subst hgkk
          change ((if b1 = true then
            if facts.portable_cluster_ctas ≥ 2#u32 then
              codegen.gemm.plan.plan_gemm_rows_cluster_once { req with kind := req.kind } { facts with family := facts.family } rows 2#u32
            else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded)
          else ok (core.result.Result.Err codegen.gemm.plan.GemmPlanError.SmemBudgetExceeded))
            : Result (core.result.Result codegen.gemm.plan.GemmLaunchPlan codegen.gemm.plan.GemmPlanError)) ⦃ _ ⦄
          cases b1
          · rw [ite_eq_right Bool.false_ne_true]; exact (WP.spec_ok _).mpr trivial
          · rw [ite_eq_left rfl]
            by_cases hpc : facts.portable_cluster_ctas ≥ 2#u32
            · rw [ite_eq_left hpc]
              have hreq_eq : { req with kind := req.kind } = req := by cases req; rfl
              have hfacts_eq : { facts with family := facts.family } = facts := by cases facts; rfl
              rw [hreq_eq, hfacts_eq]
              exact plan_gemm_rows_cluster_once_spec req facts rows 2#u32
                hm hn hk hpdl hclc hgrp hnot_gemv hnot_merge hnot_wo hminor hboth
            · rw [ite_eq_right hpc]; exact (WP.spec_ok _).mpr trivial
      · rw [ite_eq_right htm128]; exact (WP.spec_ok _).mpr trivial
    · rw [ite_eq_right hrc0]; exact (WP.spec_ok _).mpr trivial

/-- TMA loads the `dY` of a kernel gradient whose operands lie MN-major only on a family of tensor cores. -/
@[step]
private theorem gemm_a_rows_tma_aligned_spec (req : codegen.gemm.plan.GemmPlanRequest)
    (f : codegen.legalize.NvidiaIsaFamily) :
    codegen.gemm.plan.gemm_a_rows_tma_aligned req f ⦃ b => MnTgmm req → b = true → TensorCores f ⦄ := by
  unfold codegen.gemm.plan.gemm_a_rows_tma_aligned
  step as ⟨g, hg⟩
  cases g
  · have hne : req.kind ≠ .GroupedTgmm := fun h => by have := hg.mpr h; simp at this
    simp only [Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono (gemm_row_stride_tma_aligned_spec req.dtype req.k)
    intro _ _ h
    exact absurd h.1 hne
  · simp only [↓reduceIte]
    step as ⟨s, hs⟩
    cases s
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨gathered⟩
      apply WP.spec_mono (tgmm_operand_lies_spec req f gathered req.n)
      intro _ hb _
      exact hb
    · simp only [↓reduceIte]
      apply WP.spec_mono (gemm_row_stride_tma_aligned_spec req.dtype req.m)
      intro _ _ h
      rcases hs.mp rfl with h' | h'
      · exact absurd h' h.2.1
      · exact absurd h' h.2.2

set_option maxHeartbeats 800000 in
/-- `read_rows` never panics, and stages an operand read through a program (`GemmReads`) exactly as `GemmRows` says: B
lies as it did; an operand read through a program lies as it asks and TMA does not load it, nor, where B lies K-minor
and the kernel does not stage its operands apart (`apart`), the other operand; with no operand read so, the rows are as
they were; an operand TMA did not load stays unloaded; where B lies K-minor and the operands are not staged apart, TMA
still loads both operands or neither; and where they are, an operand no program reads loads as it did. -/
@[step]
private theorem read_rows_spec (rows : codegen.gemm.plan.GemmRows) (reads : codegen.gemm.plan.GemmReads)
    (apart : Bool) :
    codegen.gemm.plan.read_rows rows reads apart ⦃ r =>
      r.b_n_minor = rows.b_n_minor ∧
        (∀ x, reads.a = some x → r.a_raw = x ∧ r.a_tma = false) ∧
        (∀ x, reads.b = some x → r.b_raw = x ∧ r.b_tma = false) ∧
        (reads.a = none → r.a_raw = rows.a_raw) ∧
        (reads.b = none → r.b_raw = rows.b_raw) ∧
        (apart = false → rows.b_n_minor = false → (reads.a ≠ none ∨ reads.b ≠ none) →
          r.a_tma = false ∧ r.b_tma = false) ∧
        (reads.a = none → reads.b = none → r.a_tma = rows.a_tma ∧ r.b_tma = rows.b_tma) ∧
        (rows.a_tma = false → r.a_tma = false) ∧
        (rows.b_tma = false → r.b_tma = false) ∧
        (apart = false → (rows.b_n_minor = false → rows.b_tma = rows.a_tma) → r.b_n_minor = false →
          r.b_tma = r.a_tma) ∧
        (apart = true → reads.a = none → r.a_tma = rows.a_tma) ∧
        (apart = true → reads.b = none → r.b_tma = rows.b_tma) ⦄ := by
  unfold codegen.gemm.plan.read_rows
  cases ha : reads.a <;> cases hb : reads.b <;> cases hn : rows.b_n_minor <;> cases hat : rows.a_tma <;>
    cases hbt : rows.b_tma <;> cases apart <;>
    simp_all [core.option.Option.is_some, core.option.Option.unwrap_or, lift, bind_ok, WP.spec_ok]

/-- `derive_gemm_plan_for_b` never panics, and what it accepts is as `GemmPlanOk` says: every tile, stage, thread, split
and TMEM column within what the device has, descriptors that are legal, and tensor cores that multiply every tile on
Hopper and Blackwell, whether or not TMA can load its rows, and whatever operands it reads through programs
(`reads`). If B lies K-minor, TMA loads both operands or neither, where no program reads an operand or the kernel does
not stage its operands apart (`stages_rows`: Hopper's and Blackwell's tensor cores, but a kernel gradient). -/
theorem derive_gemm_plan_for_b_cluster_sound (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (b_n_minor : Bool) (reads : codegen.gemm.plan.GemmReads)
    (requested_cluster : Std.U32) :
    codegen.gemm.plan.derive_gemm_plan_for_b_cluster req facts b_n_minor reads requested_cluster ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧
          (b_n_minor = false → MultipliesTiles req → ¬ MnTgmm req → ¬ BlockScaledWasA req p →
            ((reads.a = none ∧ reads.b = none) ∨ ¬ TensorCores facts.family ∨ req.kind = .GroupedTgmm) →
            p.b_uses_tma = p.uses_tma) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_plan_for_b_cluster
  step as ⟨rv, hrv⟩
  cases rv with
  | Err e => simp only [try_branch_err, bind_ok, try_from_residual_err, WP.spec_ok]
  | Ok _ =>
  simp only [try_branch_ok, bind_ok]
  obtain ⟨hm, hn, hk, _, _, hpdl, hclc, _, _, heven, _, _, _, _, hwmx_caps, hwnv_caps, _, hgrp, _, _⟩ := hrv
  have keep : ∀ (r : core.result.Result codegen.gemm.plan.GemmLaunchPlan codegen.gemm.plan.GemmPlanError),
      ¬ MultipliesTiles req → (match r with | .Err _ => True | .Ok p => GemmPlanOk p req facts) →
      (match r with
        | .Err _ => True
        | .Ok p => GemmPlanOk p req facts ∧
            (b_n_minor = false → MultipliesTiles req → ¬ MnTgmm req → ¬ BlockScaledWasA req p →
              ((reads.a = none ∧ reads.b = none) ∨ ¬ TensorCores facts.family ∨ req.kind = .GroupedTgmm) →
              p.b_uses_tma = p.uses_tma)) := by
    intro r hnmt hr
    cases r with
    | Err _ => trivial
    | Ok p => exact ⟨hr, fun _ h _ _ _ => absurd h hnmt⟩
  step as ⟨gemv, hgemv⟩
  cases gemv
  swap
  · simp only [↓reduceIte]
    by_cases hrc : requested_cluster > 1#u32
    · rw [ite_eq_left hrc]; exact (WP.spec_ok _).mpr trivial
    rw [ite_eq_right hrc]
    have h := hgemv.mp rfl
    apply WP.spec_mono (plan_splitk_gemv_spec req facts h hm hn hk (fun h => (heven h).1) hpdl hclc)
    exact fun r => keep r (by rcases h with h | h <;> simp [MultipliesTiles, h])
  have hnot_gemv : req.kind ≠ .SplitKGemv ∧ req.kind ≠ .SplitKGemvMerge :=
    ⟨fun h => by have := hgemv.mpr (Or.inl h); simp at this, fun h => by have := hgemv.mpr (Or.inr h); simp at this⟩
  simp only [Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (run : Bool) =>
    run = true → req.kind ≠ .Dense → req.kind ≠ .GroupedTgmm → req.requested_splits.val ≤ 1)
  · by_cases hle : req.requested_splits ≤ 1#u32
    · rw [ite_eq_left hle]
      exact (WP.spec_ok _).mpr (fun _ _ _ => by scalar_tac)
    · rw [ite_eq_right hle]
      step as ⟨dense, hdense⟩
      cases dense
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_mono (is_tgmm_spec req.kind)
        exact fun tgmm htgmm ht _ h => absurd (htgmm.mp ht) h
      · simp only [↓reduceIte]
        exact (WP.spec_ok _).mpr (fun _ h _ => absurd (hdense.mp rfl) h)
  intro run hrun
  cases run
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  simp only [↓reduceIte]
  step as ⟨weights, hweights⟩
  cases weights
  swap
  · simp only [↓reduceIte]
    by_cases hrc : requested_cluster > 1#u32
    · rw [ite_eq_left hrc]; exact (WP.spec_ok _).mpr trivial
    rw [ite_eq_right hrc]
    have hwo := hweights.mp rfl
    have hgemv_or_gmm : req.kind = .SplitKGemv ∨ req.kind = .GroupedGmm :=
      hwo.elim (fun h => (hwmx_caps h).1) (fun h => (hwnv_caps h).1)
    have hgmm : req.kind = .GroupedGmm := hgemv_or_gmm.elim (fun h => absurd h hnot_gemv.1) id
    have hwhole := hrun rfl (by simp [hgmm]) (by simp [hgmm])
    apply WP.spec_mono (plan_weight_only_gmm_spec req facts hgmm hwo hwhole hpdl hclc)
    exact fun r => keep r (by simp [MultipliesTiles, hgmm, hwo])
  have hnot_wo : ¬ WeightOnly req.scale_mode := fun h => by have := hweights.mpr h; simp at this
  simp only [Bool.false_eq_true, ↓reduceIte]
  step as ⟨merge, hmerge⟩
  cases merge
  swap
  · simp only [↓reduceIte]
    by_cases hrc : requested_cluster > 1#u32
    · rw [ite_eq_left hrc]; exact (WP.spec_ok _).mpr trivial
    rw [ite_eq_right hrc]
    have h := hmerge.mp rfl
    have hwhole := hrun rfl (by simp [h]) (by simp [h])
    apply WP.spec_mono (plan_linear_ce_merge_spec req facts h hm hnot_wo hwhole hpdl hclc)
    exact fun r => keep r (by simp [MultipliesTiles, h])
  have hnot_merge : req.kind ≠ .LinearCeMerge := fun h => by have := hmerge.mpr h; simp at this
  simp only [Bool.false_eq_true, ↓reduceIte]
  step as ⟨cores, hcores⟩
  apply WP.spec_bind (Pₘ := fun (a : Bool) => MnTgmm req → a = true → TensorCores facts.family)
  · cases facts.supports_tma
    · simp
    · simp only [↓reduceIte]
      cases cores
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases b_n_minor
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact gemm_a_rows_tma_aligned_spec req facts.family
        · simp
      · simp only [↓reduceIte]
        exact gemm_a_rows_tma_aligned_spec req facts.family
  intro a_tma ha_tc
  apply WP.spec_bind (Pₘ := fun (minor : Bool) => minor = (b_n_minor && cores))
  · cases b_n_minor <;> simp
  intro minor hminor
  apply WP.spec_bind (Pₘ := fun (b : Bool) => (b_n_minor && cores) = false →
      (¬ MnTgmm req → b = a_tma) ∧ (MnTgmm req → b = true → TensorCores facts.family))
  · cases minor
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨mn, hmn⟩
      cases mn
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact (WP.spec_ok _).mpr (fun _ => ⟨fun _ => rfl, fun h => absurd (hmn.mpr h) (by simp)⟩)
      · simp only [↓reduceIte]
        cases facts.supports_tma
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact (WP.spec_ok _).mpr (fun _ => ⟨fun h => absurd (hmn.mp rfl) h, fun _ h => absurd h (by simp)⟩)
        · simp only [↓reduceIte]
          step as ⟨gathered⟩
          apply WP.spec_mono (tgmm_operand_lies_spec req facts.family gathered req.k)
          intro _ hb _
          exact ⟨fun h => absurd (hmn.mp rfl) h, fun _ => hb⟩
    · simp only [↓reduceIte]
      cases facts.supports_tma
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact (WP.spec_ok _).mpr (fun h => absurd (hminor.trans h) (by simp))
      · simp only [↓reduceIte]
        apply WP.spec_mono (gemm_row_stride_tma_aligned_spec req.dtype req.n)
        intro _ _ h
        exact absurd (hminor.trans h) (by simp)
  intro b_tma hb
  step as ⟨apart, hapart⟩
  apply WP.spec_bind (read_rows_spec
    { a_tma, b_tma, b_n_minor := minor, a_raw := .Elements req.dtype, b_raw := .Elements req.dtype } reads apart)
  intro rows hrows
  obtain ⟨hrows_minor, -, -, -, -, -, hrows_none, hrows_a, hrows_b, hrows_both, -, -⟩ := hrows
  -- Staged rows lie as TMA's where tensor cores multiply them, or in an MN-major kernel gradient (`stages_apart`).
  have hjoint : ¬ MnTgmm req → (¬ TensorCores facts.family ∨ req.kind = .GroupedTgmm) → apart = false :=
    fun hnot_mn h => by
      cases ha : apart
      · rfl
      · rcases hapart ha with ⟨htc, hntg⟩ | hmn
        · rcases h with h | h
          · exact absurd htc h
          · exact absurd h hntg
        · exact absurd hmn hnot_mn
  apply WP.spec_mono (plan_gemm_rows_cluster_spec req facts rows requested_cluster hm hn hk hpdl hclc
    (fun h => ⟨(hgrp h).1, (hgrp h).2.1⟩) hnot_gemv hnot_merge hnot_wo
    (fun h => by
      have : cores = false := by
        cases hc : cores
        · rfl
        · exact absurd (hcores.mp hc) h
      simp [hrows_minor, hminor, this])
    (fun hrm hntc => by
      have hm0 : minor = false := by simpa [hrows_minor] using hrm
      have hm1 : (b_n_minor && cores) = false := by rw [← hminor]; exact hm0
      by_cases hmn : MnTgmm req
      · have ha : a_tma = false := by
          cases h : a_tma
          · rfl
          · exact absurd (ha_tc hmn h) hntc
        have hbf : b_tma = false := by
          cases h : b_tma
          · rfl
          · exact absurd ((hb hm1).2 hmn h) hntc
        rw [hrows_a ha, hrows_b hbf]
      · exact hrows_both (hjoint hmn (Or.inl hntc)) (fun _ => (hb hm1).1 hmn) hrm))
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok p =>
    refine ⟨hr.1, fun h _ hmn hnbw hcase => ?_⟩
    have hm1 : (b_n_minor && cores) = false := by simp [h]
    have hrm : rows.b_n_minor = false := by simp [hrows_minor, hminor, h]
    have hin : b_tma = a_tma := (hb hm1).1 hmn
    apply hr.2.1 hmn hnbw hrm
    rcases hcase with ⟨hna, hnb⟩ | hcase
    · obtain ⟨hra, hrb⟩ := hrows_none hna hnb
      rw [hra, hrb]
      exact hin
    · exact hrows_both (hjoint hmn hcase) (fun _ => hin) hrm

theorem derive_gemm_plan_for_b_sound (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (b_n_minor : Bool) (reads : codegen.gemm.plan.GemmReads) :
    codegen.gemm.plan.derive_gemm_plan_for_b req facts b_n_minor reads ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧
          (b_n_minor = false → MultipliesTiles req → ¬ MnTgmm req → ¬ BlockScaledWasA req p →
            ((reads.a = none ∧ reads.b = none) ∨ ¬ TensorCores facts.family ∨ req.kind = .GroupedTgmm) →
            p.b_uses_tma = p.uses_tma) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_plan_for_b
  exact derive_gemm_plan_for_b_cluster_sound req facts b_n_minor reads 0#u32

/-- `derive_gemm_plan` is the same for a B that lies K-minor. -/
theorem derive_gemm_plan_sound (req : codegen.gemm.plan.GemmPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.gemm.plan.derive_gemm_plan req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => GemmPlanOk p req facts ∧ (MultipliesTiles req → ¬ MnTgmm req → ¬ BlockScaledWasA req p → p.b_uses_tma = p.uses_tma) ⦄ := by
  unfold codegen.gemm.plan.derive_gemm_plan
  apply WP.spec_mono (derive_gemm_plan_for_b_sound req facts false codegen.gemm.plan.GemmReads.NONE)
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok p => exact ⟨hr.1, fun hm hmn hnbw => hr.2 rfl hm hmn hnbw (Or.inl (by simp [codegen.gemm.plan.GemmReads.NONE]))⟩

end Rime.Ptx
