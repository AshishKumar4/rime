import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize
import Rime.Ptx.Gemm

/-!
# Stage 4 `attention` / FlashDecoding / QSA hardware planners (`rime_ptx::codegen::attention::plan`)

Unbounded Lean 4 proofs over all 4 Aeneas-extracted certifying planners and validators in
`rime_ptx::codegen::attention::plan` (zero `sorry`, zero extra axioms):
- `derive_attention_gqa_ratio_spec`: exact positive integer GQA divisibility `num_q_heads = g * num_kv_heads`
  and `num_q_heads ≤ 65535` (no CUDA `grid.z` or `u16` ABI truncation).
- `validate_paged_kv_alignment_spec`: exact paged-KV block alignment (`page_size | block_kv` or `block_kv | page_size`).
- `derive_decode_kv_splits_spec`: panic-free FlashDecoding Split-KV wave sizing in `[1, 64]`.
- `derive_attention_plan_sound`: end-to-end certified `AttentionLaunchPlan` invariants across
  DecodeSplitKv / DecodeMerge / QsaForward / QsaBackward / PrefillForward / PrefillBackward,
  preserving exact GQA quotient, exact requested `head_dim`/`value_dim`, CUDA grid bounds,
  exact per-family tile constraints (`PrefillFamilyTilesOk`), exact Blackwell prefill TMEM
  sufficiency (`needed ≤ tmem_columns ≤ 512`), and exact layout-size SMEM lower/upper bounds
  covering every emitted scratch / Q / KV-stage / P / dS allocation.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

/-- Element bit width of `MmaDType` matching `MmaDType::element_bits`. -/
def mmaElemBits : codegen.ir.MmaDType → Nat
  | .Bf16 => 16
  | .F16 => 16
  | .Tf32 => 32
  | .F8E4M3 => 8
  | .F8E5M2 => 8
  | .NvFp4 => 4
  | .MxFp4 => 4

/-- Exact packed byte size of `elems` elements of `dt` (`ceil(elems * bits / 8)`). -/
def tileBytesNat (dt : codegen.ir.MmaDType) (elems : Nat) : Nat :=
  (elems * mmaElemBits dt + 7) / 8

/-- Exact `tcgen05` K-step matching `MmaDType::tcgen05_k`. -/
def tcgen05K : codegen.ir.MmaDType → Nat
  | .Bf16 => 16
  | .F16 => 16
  | .Tf32 => 8
  | .F8E4M3 => 32
  | .F8E5M2 => 32
  | .NvFp4 => 64
  | .MxFp4 => 64

/-- Exact `a`-element ceiling alignment for `a > 0`. -/
def alignUp (x a : Nat) : Nat := ((x + a - 1) / a) * a

/-- Exact 1024-byte ceiling alignment. -/
def alignUp1024 (x : Nat) : Nat := ((x + 1023) / 1024) * 1024

/-- Exact 1024-byte-aligned tile byte size. -/
def alignedTileBytesNat (dt : codegen.ir.MmaDType) (elems : Nat) : Nat :=
  alignUp1024 (tileBytesNat dt elems)

/-- Exact PV contraction K extent matching `prefill_pv_k` (Blackwell DC forward pads `block_kv`
up to a multiple of `tcgen05K dtype`, e.g. `16 -> 32` for `F8E4M3`). -/
def prefillPvK (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (block_kv : Nat) : Nat :=
  match family with
  | .BlackwellTcgen05Tmem =>
    if is_bwd = true then block_kv else alignUp block_kv (tcgen05K dtype)
  | _ => block_kv

/-- Exact layout-size SMEM lower bound for FlashAttention prefill (covering aligned Q, KV stages
with exact aligned PV K extent for V, optional Blackwell P with exact aligned PV K extent, and
trailer for forward; and control header + 2×KV + 2×Q + 2×P for backward). -/
def prefillSmemBytesMin (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (local_q local_kv local_d block_kv stages : Nat) : Nat :=
  let pv_k := prefillPvK family is_bwd dtype block_kv
  if is_bwd = true then
    1024 +
    2 * alignedTileBytesNat dtype (block_kv * local_d) +
    2 * alignedTileBytesNat dtype (local_q * local_d) +
    2 * alignedTileBytesNat dtype (local_q * block_kv)
  else
    stages * alignUp1024 (tileBytesNat dtype (local_kv * local_d) +
                          tileBytesNat dtype (pv_k * local_d)) +
    alignedTileBytesNat dtype (local_q * local_d) +
    (match family with
     | .BlackwellTcgen05Tmem => alignedTileBytesNat dtype (local_q * pv_k)
     | _ => 0) +
    alignUp1024 (stages * 16 + 128)

/-- Exact family-specific tile legality enforced by `validate_prefill_tiles`. -/
def PrefillFamilyTilesOk (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (block_q block_kv head_dim : Nat) : Prop :=
  16 ≤ block_kv ∧ block_kv ≤ 256 ∧ block_kv % 16 = 0 ∧
  16 ≤ head_dim ∧ head_dim ≤ 256 ∧ head_dim % 16 = 0 ∧
  (family = .BlackwellTcgen05Tmem →
    (block_q = 64 ∨ block_q = 128) ∧
    (is_bwd = true → block_kv = 64 ∨ block_kv = 128)) ∧
  (family ≠ .BlackwellTcgen05Tmem →
    block_q = 64 ∧
    (is_bwd = true → block_kv = 64 ∧ head_dim ≤ 128) ∧
    (family ≠ .HopperWgmmaTma → block_kv ≤ 128))

private theorem alignUp_eq_of_bounds {x v a : Nat}
    (ha : a = 8 ∨ a = 16 ∨ a = 32 ∨ a = 64)
    (h1 : x ≤ v) (h2 : v < x + a) (h3 : v % a = 0) :
    v = alignUp x a := by
  unfold alignUp
  rcases ha with rfl | rfl | rfl | rfl <;> omega

private theorem alignUp1024_eq_of_bounds {x v : Nat}
    (h1 : x ≤ v) (h2 : v < x + 1024) (h3 : v % 1024 = 0) :
    v = alignUp1024 x := by
  unfold alignUp1024
  omega

private theorem attn_try_branch_ok {T E : Type} (v : T) :
    core.result.Result.Insts.CoreOpsTry.branch (E := E) (.Ok v) = ok (.Continue v) := rfl

private theorem attn_try_branch_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry.branch (T := T) (.Err e) = ok (.Break (.Err e)) := rfl

private theorem attn_from_residual_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual T
      (core.convert.FromSame E) (.Err e) = ok (.Err e) := by
  simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    core.convert.FromSame.from]

private theorem attn_pdl_ite_eq {α : Type} (u s : Bool) (e b : α)
    (h : ¬ (u = true ∧ s = false)) :
    (if u = true then if s = true then b else e else b) = b := by
  cases u <;> cases s <;> simp_all

private theorem attn_pdl_imp_true {u s : Bool} (h : ¬ (u = true ∧ s = false)) :
    (u = true → s = true) ↔ True := by
  cases u <;> cases s <;> simp_all

private theorem attn_u32_checked_add_some {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem attn_u32_checked_mul_some {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem attn_u64_checked_mul_some {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
private theorem attn_checked_tile_bytes_spec (dt : codegen.ir.MmaDType) (elems : U32) :
    codegen.ir.MmaDType.checked_tile_bytes dt elems ⦃ o =>
      match o with
      | none => True
      | some b => b.val = tileBytesNat dt elems.val ⦄ := by
  unfold codegen.ir.MmaDType.checked_tile_bytes
  have hbits : codegen.ir.MmaDType.element_bits dt ⦃ b => b.val = mmaElemBits dt ⦄ := by
    cases dt <;> simp [codegen.ir.MmaDType.element_bits, mmaElemBits]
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
      have hcb : (UScalar.cast .U64 i1).val = mmaElemBits dt := by
        have : (UScalar.cast .U64 i1).val = i1.val := by scalar_tac
        omega
      have hbits_eq : bits.val = elems.val * mmaElemBits dt := by
        have hmul := attn_u64_checked_mul_some hm
        rw [hmul, hce, hcb]
      have hbytes_le : bytes.val ≤ U32.max := by
        have h1 : bytes.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
        have h2 : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
          have : (core.num.U32.MAX).val = U32.max := by rw [U32.max_eq]; decide
          scalar_tac
        omega
      have hcast_out : (UScalar.cast .U32 bytes).val = bytes.val := by scalar_tac
      unfold tileBytesNat
      rw [hcast_out, ← hbits_eq]
      rw [Nat.ceilDiv_eq_add_pred_div] at hbytes
      omega
    · simp only [hle, ↓reduceIte, WP.spec_ok]

@[step]
private theorem attn_is_fp4_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.is_block_scaled_fp4 dt ⦃ _ => True ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.is_block_scaled_fp4]

@[step]
private theorem attn_tcgen05_k_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.tcgen05_k dt ⦃ k =>
      k.val = tcgen05K dt ∧ (k.val = 8 ∨ k.val = 16 ∨ k.val = 32 ∨ k.val = 64) ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.tcgen05_k, tcgen05K]

/-- `derive_attention_gqa_ratio` never panics and certifies exact positive GQA divisibility
`num_q_heads % num_kv_heads = 0`, `num_q_heads ≤ 65535`, and `gqa = num_q_heads / num_kv_heads ≥ 1`. -/
@[step]
theorem derive_attention_gqa_ratio_spec (num_q_heads num_kv_heads : Std.U32) :
    codegen.attention.plan.derive_attention_gqa_ratio num_q_heads num_kv_heads ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok g =>
        num_q_heads.val > 0 ∧ num_q_heads.val ≤ 65535 ∧ num_kv_heads.val > 0 ∧
        num_q_heads.val % num_kv_heads.val = 0 ∧
        g.val = num_q_heads.val / num_kv_heads.val ∧
        g.val ≥ 1 ⦄ := by
  unfold codegen.attention.plan.derive_attention_gqa_ratio
  have hmax : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  by_cases hq : num_q_heads = 0#u32
  · simp only [hq, ↓reduceIte, WP.spec_ok]
  · simp only [hq, ↓reduceIte]
    by_cases hq65 : num_q_heads > codegen.attention.plan.CUDA_MAX_GRID_YZ
    · simp only [hq65, ↓reduceIte, WP.spec_ok]
    · simp only [hq65, ↓reduceIte]
      by_cases hkv : num_kv_heads = 0#u32
      · simp only [hkv, ↓reduceIte, WP.spec_ok]
      · simp only [hkv, ↓reduceIte]
        have hq_pos : num_q_heads.val > 0 := by scalar_tac
        have hq_le : num_q_heads.val ≤ 65535 := by
          have : num_q_heads.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
          omega
        have hkv_pos : num_kv_heads.val > 0 := by scalar_tac
        step as ⟨bm, hbm⟩
        cases bm
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          have hmod : num_q_heads.val % num_kv_heads.val = 0 := by
            simpa [core.num.U32.is_multiple_of] using hbm
          step as ⟨g, hg⟩
          have hge1 : g.val ≥ 1 := by
            have hle : num_kv_heads.val ≤ num_q_heads.val :=
              Nat.le_of_dvd hq_pos (Nat.dvd_of_mod_eq_zero hmod)
            have : 1 ≤ num_q_heads.val / num_kv_heads.val := Nat.div_pos hle hkv_pos
            omega
          exact ⟨hq_pos, hq_le, hkv_pos, hmod, hg, hge1⟩

/-- `validate_paged_kv_alignment` never panics and certifies that whenever `page_size > 0`,
`block_kv > 0` and either `page_size % block_kv = 0` or `block_kv % page_size = 0`. -/
@[step]
theorem validate_paged_kv_alignment_spec (page_size block_kv : Std.U32) :
    codegen.attention.plan.validate_paged_kv_alignment page_size block_kv ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        page_size.val > 0 →
          block_kv.val > 0 ∧
          (page_size.val % block_kv.val = 0 ∨ block_kv.val % page_size.val = 0) ⦄ := by
  unfold codegen.attention.plan.validate_paged_kv_alignment
  by_cases hp : page_size = 0#u32
  · simp only [hp, ↓reduceIte, WP.spec_ok]
    intro h; simp at h
  · simp only [hp, ↓reduceIte]
    by_cases hb : block_kv = 0#u32
    · simp only [hb, ↓reduceIte, WP.spec_ok]
    · simp only [hb, ↓reduceIte]
      have hb_pos : block_kv.val > 0 := by scalar_tac
      step as ⟨b, hbm⟩
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨b1, hbm1⟩
        cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
          have hmod1 : block_kv.val % page_size.val = 0 := by
            simpa [core.num.U32.is_multiple_of] using hbm1
          exact fun _ => ⟨hb_pos, Or.inr hmod1⟩
      · simp only [↓reduceIte, WP.spec_ok]
        have hmod : page_size.val % block_kv.val = 0 := by
          simpa [core.num.U32.is_multiple_of] using hbm
        exact fun _ => ⟨hb_pos, Or.inl hmod⟩

/-- `derive_decode_kv_splits` never panics and certifies `splits ∈ [1, 64]` alongside positive
`batch`, `num_kv_heads`, `seq_kv`, and `block_kv`. -/
@[step]
theorem derive_decode_kv_splits_spec
    (batch num_kv_heads seq_kv block_kv multiprocessors requested_splits : Std.U32) :
    codegen.attention.plan.derive_decode_kv_splits batch num_kv_heads seq_kv block_kv
      multiprocessors requested_splits ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s =>
        1 ≤ s.val ∧ s.val ≤ 64 ∧
        batch.val > 0 ∧ num_kv_heads.val > 0 ∧ seq_kv.val > 0 ∧ block_kv.val > 0 ⦄ := by
  unfold codegen.attention.plan.derive_decode_kv_splits
  by_cases hb : batch = 0#u32
  · simp only [hb, ↓reduceIte, WP.spec_ok]
  · simp only [hb, ↓reduceIte]
    by_cases hkv : num_kv_heads = 0#u32
    · simp only [hkv, ↓reduceIte, WP.spec_ok]
    · simp only [hkv, ↓reduceIte]
      by_cases hskv : seq_kv = 0#u32
      · simp only [hskv, ↓reduceIte, WP.spec_ok]
      · simp only [hskv, ↓reduceIte]
        by_cases hbk : block_kv = 0#u32
        · simp only [hbk, ↓reduceIte, WP.spec_ok]
        · simp only [hbk, ↓reduceIte]
          have hb_pos : batch.val > 0 := by scalar_tac
          have hkv_pos : num_kv_heads.val > 0 := by scalar_tac
          have hskv_pos : seq_kv.val > 0 := by scalar_tac
          have hbk_pos : block_kv.val > 0 := by scalar_tac
          step as ⟨i, hi⟩
          step as ⟨i1, hi1⟩
          have hi1_le : i1.val ≤ i.val := by rw [hi1]; exact Nat.div_le_self _ _
          have hkvt_fit : i1.val + 1 ≤ U32.max := by
            have : seq_kv.val ≤ U32.max := by scalar_tac
            omega
          step as ⟨kv_tiles, _⟩
          have h64 : codegen.attention.plan.ATTENTION_MAX_KV_SPLITS.val = 64 := by
            simp [codegen.attention.plan.ATTENTION_MAX_KV_SPLITS]
          by_cases hreq : requested_splits > 0#u32
          · simp only [hreq, ↓reduceIte]
            by_cases hgt : requested_splits > codegen.attention.plan.ATTENTION_MAX_KV_SPLITS
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              have hlo : 1 ≤ requested_splits.val := by scalar_tac
              have hhi : requested_splits.val ≤ codegen.attention.plan.ATTENTION_MAX_KV_SPLITS.val := by scalar_tac
              exact ⟨hlo, by omega, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩
          · simp only [hreq, ↓reduceIte, lift, bind_ok]
            have hbw_fit : (UScalar.cast .U64 batch).val * (UScalar.cast .U64 num_kv_heads).val ≤ U64.max := by
              have h1 : (UScalar.cast .U64 batch).val ≤ U32.max := by scalar_tac
              have h2 : (UScalar.cast .U64 num_kv_heads).val ≤ U32.max := by scalar_tac
              rw [U32.max_eq, U64.max_eq] at *
              have := Nat.mul_le_mul h1 h2; omega
            step as ⟨base_work, hbw⟩
            have hbw_pos : base_work.val > 0 := by
              have h1 : (UScalar.cast .U64 batch).val = batch.val := by scalar_tac
              have h2 : (UScalar.cast .U64 num_kv_heads).val = num_kv_heads.val := by scalar_tac
              have := Nat.mul_pos hb_pos hkv_pos
              rw [hbw, h1, h2]; exact this
            have htw_spec :
                (if multiprocessors = 0#u32 then ok 1#u64
                 else (UScalar.cast .U64 multiprocessors) * 2#u64) ⦃ tw =>
                  1 ≤ tw.val ∧ tw.val ≤ 2 * U32.max ⦄ := by
              by_cases hmp : multiprocessors = 0#u32
              · simp only [hmp, ↓reduceIte, WP.spec_ok]; rw [U32.max_eq]; decide
              · simp only [hmp, ↓reduceIte]
                have hmp_pos : multiprocessors.val > 0 := by scalar_tac
                have hmp_le : (UScalar.cast .U64 multiprocessors).val ≤ U32.max := by scalar_tac
                have hm2_fit : (UScalar.cast .U64 multiprocessors).val * 2 ≤ U64.max := by
                  rw [U32.max_eq, U64.max_eq] at *; omega
                step as ⟨tw, htw⟩
                have hc : (UScalar.cast .U64 multiprocessors).val = multiprocessors.val := by scalar_tac
                omega
            apply WP.spec_bind htw_spec
            intro target_wave ⟨htw_pos, htw_hi⟩
            by_cases hge : base_work ≥ target_wave
            · simp only [hge, ↓reduceIte, WP.spec_ok]
              exact ⟨by decide, by decide, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩
            · simp only [hge, ↓reduceIte]
              by_cases hkv1 : kv_tiles ≤ 1#u32
              · simp only [hkv1, ↓reduceIte, WP.spec_ok]
                exact ⟨by decide, by decide, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩
              · simp only [hkv1, ↓reduceIte]
                step as ⟨i4, hi4⟩
                step as ⟨i5, hi5⟩
                have hi5_le : i5.val ≤ i4.val := by rw [hi5]; exact Nat.div_le_self _ _
                have hrn_fit : i5.val + 1 ≤ U64.max := by rw [U32.max_eq, U64.max_eq] at *; omega
                step as ⟨raw_need, _⟩
                have hcap_spec :
                    (if raw_need > UScalar.cast .U64 kv_tiles
                     then ok (UScalar.cast .U64 kv_tiles) else ok raw_need) ⦃ _ => True ⦄ := by
                  split_ifs <;> simp only [WP.spec_ok]
                apply WP.spec_bind hcap_spec
                intro capped_by_tiles _
                by_cases hgt64 : capped_by_tiles > UScalar.cast .U64 codegen.attention.plan.ATTENTION_MAX_KV_SPLITS
                · simp only [hgt64, ↓reduceIte, WP.spec_ok]
                  exact ⟨by omega, by omega, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩
                · simp only [hgt64, ↓reduceIte]
                  by_cases hc0 : capped_by_tiles = 0#u64
                  · simp only [hc0, ↓reduceIte, WP.spec_ok]
                    exact ⟨by decide, by decide, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩
                  · simp only [hc0, ↓reduceIte, WP.spec_ok]
                    have hc_pos : 1 ≤ capped_by_tiles.val := by scalar_tac
                    have hc_le64 : capped_by_tiles.val ≤ 64 := by
                      have h1 : capped_by_tiles.val ≤ (UScalar.cast .U64 codegen.attention.plan.ATTENTION_MAX_KV_SPLITS).val := by scalar_tac
                      have h2 : (UScalar.cast .U64 codegen.attention.plan.ATTENTION_MAX_KV_SPLITS).val = codegen.attention.plan.ATTENTION_MAX_KV_SPLITS.val := by scalar_tac
                      omega
                    have hcast : (UScalar.cast .U32 capped_by_tiles).val = capped_by_tiles.val := by
                      have : capped_by_tiles.val ≤ U32.max := by rw [U32.max_eq]; omega
                      scalar_tac
                    exact ⟨by omega, by omega, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩

/-- Certified hardware-legality invariant satisfied by every accepted `AttentionLaunchPlan`,
including exact GQA quotient, exact requested dimensions, CUDA grid bounds, exact per-family
prefill tile constraints, Blackwell TMEM sufficiency, and exact layout-size SMEM lower/upper
bounds covering every emitted scratch, Q, KV-stage, P, and dS allocation. -/
def AttentionPlanOk (p : codegen.attention.plan.AttentionLaunchPlan)
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts) : Prop :=
  p.family = facts.family ∧
  p.head_dim = req.head_dim ∧ p.value_dim = req.value_dim ∧
  p.head_dim.val > 0 ∧ p.value_dim.val > 0 ∧
  p.block_q.val > 0 ∧ p.block_kv.val > 0 ∧
  1 ≤ req.num_q_heads.val ∧ req.num_q_heads.val ≤ 65535 ∧
  p.gqa_ratio.val = req.num_q_heads.val / req.num_kv_heads.val ∧
  p.gqa_ratio.val ≥ 1 ∧ req.num_q_heads.val % req.num_kv_heads.val = 0 ∧
  1 ≤ p.stages.val ∧ p.stages.val ≤ 4 ∧
  128 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 256 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  p.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ p.tmem_columns.val ≤ 512 ∧
  1 ≤ p.kv_splits.val ∧ p.kv_splits.val ≤ 64 ∧
  (req.page_size.val > 0 →
    p.page_size = req.page_size ∧
    (req.page_size.val % p.block_kv.val = 0 ∨ p.block_kv.val % req.page_size.val = 0)) ∧
  (req.uses_pdl = true → facts.supports_pdl = true) ∧
  (req.kind = .DecodeSplitKv →
    req.has_doc_ids = false ∧ p.block_q = req.seq_q ∧
    req.seq_q.val ≤ 65535 ∧ req.batch.val * req.num_q_heads.val ≤ 2147483647 ∧
    128 + req.head_dim.val * 4 + req.value_dim.val * 4 ≤ p.smem_bytes.val) ∧
  (req.kind = .DecodeMerge →
    req.has_doc_ids = false ∧ p.block_q = req.seq_q ∧
    req.seq_q.val ≤ 65535 ∧ req.batch.val * req.num_q_heads.val ≤ 2147483647 ∧
    p.smem_bytes.val = 256) ∧
  (req.kind = .QsaForward →
    req.page_size.val = 0 ∧ p.kv_splits.val = 1 ∧
    p.block_q.val = 1 ∧ p.block_kv.val = 1 ∧
    req.seq_q.val ≤ 2147483647 ∧ req.batch.val ≤ 65535 ∧
    128 + req.head_dim.val * 4 + req.value_dim.val * 4 ≤ p.smem_bytes.val) ∧
  (req.kind = .QsaBackward →
    req.page_size.val = 0 ∧ p.kv_splits.val = 1 ∧
    p.block_q.val = 1 ∧ p.block_kv.val = 1 ∧
    req.seq_q.val ≤ 2147483647 ∧ req.batch.val ≤ 65535 ∧
    128 + req.head_dim.val * 8 + req.value_dim.val * 4 ≤ p.smem_bytes.val) ∧
  (req.kind = .PrefillForward →
    p.head_dim = p.value_dim ∧ req.page_size.val = 0 ∧
    req.has_sinks = false ∧ req.has_doc_ids = false ∧
    req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.seq_q.val ≤ 2147483647 ∧
    PrefillFamilyTilesOk facts.family false p.block_q.val p.block_kv.val p.head_dim.val ∧
    prefillSmemBytesMin facts.family false req.dtype p.block_q.val p.block_kv.val p.head_dim.val p.block_kv.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ p.block_kv.val + p.head_dim.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .PrefillBackward →
    p.head_dim = p.value_dim ∧ req.page_size.val = 0 ∧
    req.has_sinks = false ∧ req.has_doc_ids = false ∧
    req.batch.val * req.num_kv_heads.val ≤ 65535 ∧ req.seq_kv.val ≤ 2147483647 ∧
    PrefillFamilyTilesOk facts.family true p.block_q.val p.block_kv.val p.head_dim.val ∧
    prefillSmemBytesMin facts.family true req.dtype p.block_q.val p.block_kv.val p.head_dim.val p.block_kv.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ p.head_dim.val * 2 + max p.block_kv.val p.head_dim.val ≤ p.tmem_columns.val))

@[step]
private theorem check_attention_request_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts) :
    codegen.attention.plan.check_attention_request req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok gqa =>
        req.seq_q.val > 0 ∧
        req.head_dim.val > 0 ∧ req.value_dim.val > 0 ∧
        1 ≤ req.num_q_heads.val ∧ req.num_q_heads.val ≤ 65535 ∧
        gqa.val = req.num_q_heads.val / req.num_kv_heads.val ∧
        gqa.val ≥ 1 ∧ req.num_q_heads.val % req.num_kv_heads.val = 0 ∧
        (req.uses_pdl = true → facts.supports_pdl = true) ⦄ := by
  unfold codegen.attention.plan.check_attention_request
  by_cases hb : req.batch = 0#u32
  · simp only [hb, ↓reduceIte, WP.spec_ok]
  · simp only [hb, ↓reduceIte]
    by_cases hsq : req.seq_q = 0#u32
    · simp only [hsq, ↓reduceIte, WP.spec_ok]
    · simp only [hsq, ↓reduceIte]
      by_cases hskv : req.seq_kv = 0#u32
      · simp only [hskv, ↓reduceIte, WP.spec_ok]
      · simp only [hskv, ↓reduceIte]
        by_cases hhd0 : req.head_dim = 0#u32
        · simp only [hhd0, ↓reduceIte, WP.spec_ok]
        · simp only [hhd0, ↓reduceIte]
          by_cases hvd0 : req.value_dim = 0#u32
          · simp only [hvd0, ↓reduceIte, WP.spec_ok]
          · simp only [hvd0, ↓reduceIte]
            have hsq_pos : req.seq_q.val > 0 := by scalar_tac
            have hhd_pos : req.head_dim.val > 0 := by scalar_tac
            have hvd_pos : req.value_dim.val > 0 := by scalar_tac
            have hmask :
                (match req.mask with
                 | .Full => ok false | .Causal => ok false
                 | .SlidingWindow i => match i with | 0#uscalar => ok true | _ => ok false) ⦃ _ => True ⦄ := by
              cases req.mask with
              | Full | Causal => simp only [WP.spec_ok]
              | SlidingWindow i => dsimp only; split <;> simp only [WP.spec_ok]
            apply WP.spec_bind hmask
            intro bmask _
            cases bmask
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨rg, hrg⟩
              cases rg with
              | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
              | Ok gqa =>
                simp only [attn_try_branch_ok, bind_ok]
                obtain ⟨hq_pos, hq_le, _, hgqa_mod, hgqa_eq, hgqa_ge1⟩ := hrg
                step as ⟨bdt, _⟩
                cases bdt
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                · simp only [↓reduceIte]
                  step as ⟨bfp4⟩
                  cases bfp4
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    by_cases hfail : req.uses_pdl = true ∧ facts.supports_pdl = false
                    · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    rw [attn_pdl_ite_eq req.uses_pdl facts.supports_pdl _ _ hfail]
                    simp only [WP.spec_ok]
                    exact ⟨hsq_pos, hhd_pos, hvd_pos, by omega, hq_le, hgqa_eq, hgqa_ge1,
                      hgqa_mod, (attn_pdl_imp_true hfail).mpr trivial⟩
                  · simp only [↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem check_decode_caps_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.check_decode_caps req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.has_doc_ids = false ∧
        req.seq_q.val ≤ 65535 ∧
        req.batch.val * req.num_q_heads.val ≤ 2147483647 ⦄ := by
  unfold codegen.attention.plan.check_decode_caps
  have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  have hx : codegen.attention.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_X]
  have hdt :
      (match req.dtype with
       | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
       | .F8E4M3 => ok false | .F8E5M2 => ok false
       | .NvFp4 => ok false | .MxFp4 => ok false) ⦃ _ => True ⦄ := by
    cases req.dtype <;> simp only [WP.spec_ok]
  apply WP.spec_bind hdt
  intro b _
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    split
    · simp only [WP.spec_ok]
    · rename_i hdoc
      have hdoc_f : req.has_doc_ids = false := by cases h : req.has_doc_ids <;> simp_all
      by_cases hst : req.requested_stages > 1#u32
      · simp only [hst, ↓reduceIte, WP.spec_ok]
      · simp only [hst, ↓reduceIte]
        have hgrid :
            (if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_YZ
             then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
             else do
               let i ← lift (UScalar.cast .U64 req.batch)
               let i1 ← lift (UScalar.cast .U64 req.num_q_heads)
               let bh ← i * i1
               let i2 ← lift (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X)
               if bh > i2
               then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else ok (core.result.Result.Ok ())) ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok _ =>
                req.has_doc_ids = false ∧ req.seq_q.val ≤ 65535 ∧
                req.batch.val * req.num_q_heads.val ≤ 2147483647 ⦄ := by
          by_cases hsq : req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_YZ
          · simp only [hsq, ↓reduceIte, WP.spec_ok]
          · simp only [hsq, ↓reduceIte, lift, bind_ok]
            have hsq_le : req.seq_q.val ≤ 65535 := by
              have : req.seq_q.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
              omega
            have hfit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 req.num_q_heads).val ≤ U64.max := by
              have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
              have h2 : (UScalar.cast .U64 req.num_q_heads).val ≤ U32.max := by scalar_tac
              rw [U32.max_eq, U64.max_eq] at *
              have := Nat.mul_le_mul h1 h2; omega
            step as ⟨bh, hbh⟩
            by_cases hgt : bh > UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
              have h2 : (UScalar.cast .U64 req.num_q_heads).val = req.num_q_heads.val := by scalar_tac
              have h3 : (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X).val = codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
              have hle : bh.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X).val := by scalar_tac
              exact ⟨hdoc_f, hsq_le, by rw [hbh, h1, h2] at hle; omega⟩
        by_cases hbq0 : req.requested_block_q > 0#u32
        · simp only [hbq0, ↓reduceIte]
          cases hne : (req.requested_block_q != req.seq_q)
          · simp only [Bool.false_eq_true, ↓reduceIte]; exact hgrid
          · simp only [↓reduceIte, WP.spec_ok]
        · simp only [hbq0, ↓reduceIte]; exact hgrid

@[step]
private theorem compute_scalar_scratch_smem_spec
    (dqk_mult head_dim value_dim max_smem_bytes : Std.U32) :
    codegen.attention.plan.compute_scalar_scratch_smem dqk_mult head_dim value_dim max_smem_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        128 + head_dim.val * dqk_mult.val + value_dim.val * 4 ≤ smem.val ∧
        smem.val ≤ max_smem_bytes.val ⦄ := by
  unfold codegen.attention.plan.compute_scalar_scratch_smem
  simp only [lift, bind_ok]
  cases hm1 : U32.checked_mul head_dim dqk_mult with
  | none => simp only [WP.spec_ok]
  | some v =>
    dsimp only
    have hv := attn_u32_checked_mul_some hm1
    cases hm2 : U32.checked_mul value_dim 4#u32 with
    | none => simp only [WP.spec_ok]
    | some v1 =>
      dsimp only
      have hv1 := attn_u32_checked_mul_some hm2
      have h4 : (4#u32 : U32).val = 4 := by decide
      rw [h4] at hv1
      cases ha1 : U32.checked_add 128#u32 v with
      | none => simp only [WP.spec_ok]
      | some v2 =>
        dsimp only
        have hv2 := attn_u32_checked_add_some ha1
        have h128 : (128#u32 : U32).val = 128 := by decide
        rw [h128] at hv2
        cases ha2 : U32.checked_add v2 v1 with
        | none => simp only [WP.spec_ok]
        | some v3 =>
          have hv3 := attn_u32_checked_add_some ha2
          dsimp only
          apply WP.spec_bind (checked_align_up_spec v3 128#u32)
          intro o4 ho4
          cases o4 with
          | none => simp only [WP.spec_ok]
          | some v4 =>
            by_cases hgt : v4 > max_smem_bytes
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              obtain ⟨_, _, hle, _, _⟩ := ho4
              have hmax : v4.val ≤ max_smem_bytes.val := by scalar_tac
              omega

@[step]
private theorem check_qsa_caps_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.check_qsa_caps req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.page_size.val = 0 ∧
        req.seq_q.val ≤ 2147483647 ∧
        req.batch.val ≤ 65535 ⦄ := by
  unfold codegen.attention.plan.check_qsa_caps
  have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  have hx : codegen.attention.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_X]
  have hdt :
      (match req.dtype with
       | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
       | .F8E4M3 => ok false | .F8E5M2 => ok false
       | .NvFp4 => ok false | .MxFp4 => ok false) ⦃ _ => True ⦄ := by
    cases req.dtype <;> simp only [WP.spec_ok]
  apply WP.spec_bind hdt
  intro b _
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    by_cases hpg : req.page_size > 0#u32
    · simp only [hpg, ↓reduceIte, WP.spec_ok]
    · simp only [hpg, ↓reduceIte]
      have hpg0 : req.page_size.val = 0 := by scalar_tac
      by_cases hsp : req.requested_splits > 1#u32
      · simp only [hsp, ↓reduceIte, WP.spec_ok]
      · simp only [hsp, ↓reduceIte]
        by_cases hst : req.requested_stages > 1#u32
        · simp only [hst, ↓reduceIte, WP.spec_ok]
        · simp only [hst, ↓reduceIte]
          by_cases hbq : req.requested_block_q > 1#u32
          · simp only [hbq, ↓reduceIte, WP.spec_ok]
          · simp only [hbq, ↓reduceIte]
            by_cases hbk : req.requested_block_kv > 1#u32
            · simp only [hbk, ↓reduceIte, WP.spec_ok]
            · simp only [hbk, ↓reduceIte]
              by_cases hsq : req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X
              · simp only [hsq, ↓reduceIte, WP.spec_ok]
              · simp only [hsq, ↓reduceIte]
                by_cases hb : req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ
                · simp only [hb, ↓reduceIte, WP.spec_ok]
                · simp only [hb, ↓reduceIte, WP.spec_ok]
                  have hsq_le : req.seq_q.val ≤ codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                  have hb_le : req.batch.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
                  exact ⟨hpg0, by omega, by omega⟩

@[step]
private theorem checked_aligned_tile_bytes_spec (dt : codegen.ir.MmaDType) (elems : U32) :
    codegen.attention.plan.checked_aligned_tile_bytes dt elems ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = alignedTileBytesNat dt elems.val ⦄ := by
  unfold codegen.attention.plan.checked_aligned_tile_bytes
  step as ⟨o, ho⟩
  cases o with
  | none => simp only [WP.spec_ok]
  | some v =>
    apply WP.spec_bind (checked_align_up_spec v 1024#u32)
    intro o1 ho1
    cases o1 with
    | none => simp only [WP.spec_ok]
    | some v1 =>
      simp only [WP.spec_ok]
      obtain ⟨_, _, h1, h2, h3⟩ := ho1
      have h1024 : (1024#u32 : U32).val = 1024 := by decide
      rw [h1024] at h2 h3
      unfold alignedTileBytesNat
      rw [← ho]
      exact alignUp1024_eq_of_bounds h1 h2 h3

@[step]
private theorem prefill_pv_k_spec
    (is_blackwell_dc is_bwd : Bool) (dtype : codegen.ir.MmaDType) (block_kv : Std.U32) :
    codegen.attention.plan.prefill_pv_k is_blackwell_dc is_bwd dtype block_kv ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok pv_k =>
        pv_k.val =
          (if is_blackwell_dc = true then
             if is_bwd = true then block_kv.val else alignUp block_kv.val (tcgen05K dtype)
           else block_kv.val) ⦄ := by
  unfold codegen.attention.plan.prefill_pv_k
  cases is_blackwell_dc
  · simp [WP.spec_ok]
  · simp only [↓reduceIte]
    cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨tc_k, htc_eq, htc_vals⟩
      apply WP.spec_bind (checked_align_up_spec block_kv tc_k)
      intro o ho
      cases o with
      | none => simp only [WP.spec_ok]
      | some v =>
        simp only [WP.spec_ok]
        obtain ⟨_, _, h1, h2, h3⟩ := ho
        rw [← htc_eq]
        exact alignUp_eq_of_bounds htc_vals h1 h2 h3
    · simp [WP.spec_ok]

@[step]
private theorem derive_prefill_tmem_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (block_kv head_dim max_tmem_columns : Std.U32) :
    codegen.attention.plan.derive_prefill_tmem family is_bwd block_kv head_dim max_tmem_columns ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok c =>
        c.val ≤ max_tmem_columns.val ∧ c.val ≤ 512 ∧
        (family = .BlackwellTcgen05Tmem →
          32 ≤ c.val ∧
          (is_bwd = true → head_dim.val * 2 + max block_kv.val head_dim.val ≤ c.val) ∧
          (is_bwd = false → block_kv.val + head_dim.val ≤ c.val)) ⦄ := by
  unfold codegen.attention.plan.derive_prefill_tmem
  have hround : ∀ (v : U32),
      (if v > 512#u32
       then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TmemBudgetExceeded)
       else do
         let cols ←
           if v ≤ 32#u32 then ok 32#u32
           else if v ≤ 64#u32 then ok 64#u32
           else if v ≤ 128#u32 then ok 128#u32
           else if v ≤ 256#u32 then ok 256#u32
           else ok 512#u32
         if cols > max_tmem_columns
         then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TmemBudgetExceeded)
         else ok (core.result.Result.Ok cols)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok c => c.val ≤ max_tmem_columns.val ∧ 32 ≤ c.val ∧ c.val ≤ 512 ∧ v.val ≤ c.val ⦄ := by
    intro v
    by_cases h512 : v > 512#u32
    · simp only [h512, ↓reduceIte, WP.spec_ok]
    · simp only [h512, ↓reduceIte]
      have hle512 : v.val ≤ 512 := by scalar_tac
      have hcols :
          (if v ≤ 32#u32 then ok 32#u32
           else if v ≤ 64#u32 then ok 64#u32
           else if v ≤ 128#u32 then ok 128#u32
           else if v ≤ 256#u32 then ok 256#u32 else ok 512#u32) ⦃ c =>
            32 ≤ c.val ∧ c.val ≤ 512 ∧ v.val ≤ c.val ⦄ := by
        by_cases h32 : v ≤ 32#u32
        · simp only [h32, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, by scalar_tac⟩
        · simp only [h32, ↓reduceIte]
          by_cases h64 : v ≤ 64#u32
          · simp only [h64, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, by scalar_tac⟩
          · simp only [h64, ↓reduceIte]
            by_cases h128 : v ≤ 128#u32
            · simp only [h128, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, by scalar_tac⟩
            · simp only [h128, ↓reduceIte]
              by_cases h256 : v ≤ 256#u32
              · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, by scalar_tac⟩
              · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide, hle512⟩
      apply WP.spec_bind hcols
      intro cols ⟨hc32, hc512, hvc⟩
      by_cases hgt : cols > max_tmem_columns
      · simp only [hgt, ↓reduceIte, WP.spec_ok]
      · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact ⟨by scalar_tac, hc32, hc512, hvc⟩
  cases family with
  | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨Nat.zero_le _, by decide, fun h => nomatch h⟩
  | BlackwellTcgen05Tmem =>
    simp only [bind_ok, ↓reduceIte]
    cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
      cases ha : U32.checked_add block_kv head_dim with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv := attn_u32_checked_add_some ha
        dsimp only
        apply WP.spec_mono (hround v)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok c =>
          exact ⟨hr.1, hr.2.2.1, fun _ => ⟨hr.2.1, (fun h => by cases h), fun _ => by omega⟩⟩
    · simp only [↓reduceIte]
      have htail :
          (if block_kv ≥ head_dim then ok block_kv else ok head_dim) ⦃ t =>
            t.val = max block_kv.val head_dim.val ⦄ := by
        by_cases hge : block_kv ≥ head_dim
        · simp only [hge, ↓reduceIte, WP.spec_ok]
          have : head_dim.val ≤ block_kv.val := by scalar_tac
          omega
        · simp only [hge, ↓reduceIte, WP.spec_ok]
          have : block_kv.val < head_dim.val := by scalar_tac
          omega
      apply WP.spec_bind htail
      intro tail htv
      simp only [lift, bind_ok]
      cases hm : U32.checked_mul head_dim 2#u32 with
      | none => simp only [WP.spec_ok]
      | some v =>
        dsimp only
        have hv := attn_u32_checked_mul_some hm
        have h2 : (2#u32 : U32).val = 2 := by decide
        rw [h2] at hv
        cases ha : U32.checked_add v tail with
        | none => simp only [WP.spec_ok]
        | some v1 =>
          have hv1 := attn_u32_checked_add_some ha
          dsimp only
          apply WP.spec_mono (hround v1)
          intro r hr; cases r with
          | Err _ => trivial
          | Ok c =>
            exact ⟨hr.1, hr.2.2.1, fun _ => ⟨hr.2.1, fun _ => by omega, (fun h => by cases h)⟩⟩

@[step]
private theorem validate_prefill_tiles_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (local_q block_kv head_dim : Std.U32) (uses_cta_group_2 : Bool) :
    codegen.attention.plan.validate_prefill_tiles family is_bwd dtype local_q block_kv head_dim uses_cta_group_2 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ => PrefillFamilyTilesOk family is_bwd local_q.val block_kv.val head_dim.val ⦄ := by
  unfold codegen.attention.plan.validate_prefill_tiles
  have hbw_d :
      (do
        let tc_k ← codegen.ir.MmaDType.tcgen05_k dtype
        if head_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
        else
          let b1 ← core.num.U32.is_multiple_of head_dim 16#u32
          if b1 = true then
            let b2 ← core.num.U32.is_multiple_of head_dim tc_k
            if b2 = true then
              if head_dim > 256#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
              else ok (core.result.Result.Ok ())
            else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => 16 ≤ head_dim.val ∧ head_dim.val ≤ 256 ∧ head_dim.val % 16 = 0 ⦄ := by
    step as ⟨tc_k, _⟩
    by_cases hd16 : head_dim < 16#u32
    · simp only [hd16, ↓reduceIte, WP.spec_ok]
    · simp only [hd16, ↓reduceIte]
      step as ⟨b1, hb1⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hd_mod : head_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
        step as ⟨b2, _⟩
        cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          by_cases hd256 : head_dim > 256#u32
          · simp only [hd256, ↓reduceIte, WP.spec_ok]
          · simp only [hd256, ↓reduceIte, WP.spec_ok]
            exact ⟨by scalar_tac, by scalar_tac, hd_mod⟩
  have hnon_bw_d : ∀ (max_d : U32),
      (if head_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
       else do
         let b1 ← core.num.U32.is_multiple_of head_dim 16#u32
         if b1 = true then
           if head_dim > max_d then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
           else ok (core.result.Result.Ok ())
         else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => 16 ≤ head_dim.val ∧ head_dim.val ≤ max_d.val ∧ head_dim.val % 16 = 0 ⦄ := by
    intro max_d
    by_cases hd16 : head_dim < 16#u32
    · simp only [hd16, ↓reduceIte, WP.spec_ok]
    · simp only [hd16, ↓reduceIte]
      step as ⟨b1, hb1⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hd_mod : head_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
        by_cases hdm : head_dim > max_d
        · simp only [hdm, ↓reduceIte, WP.spec_ok]
        · simp only [hdm, ↓reduceIte, WP.spec_ok]
          exact ⟨by scalar_tac, by scalar_tac, hd_mod⟩
  cases family with
  | BlackwellTcgen05Tmem =>
    simp only [bind_ok, ↓reduceIte]
    step as ⟨bfp4⟩
    cases bfp4
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hvalid_q :
          (if local_q = 128#u32 then ok true
           else if local_q = 64#u32 then ok (¬ uses_cta_group_2)
           else ok false) ⦃ b => b = true → local_q.val = 64 ∨ local_q.val = 128 ⦄ := by
        by_cases h128 : local_q = 128#u32
        · simp only [h128, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr rfl
        · simp only [h128, ↓reduceIte]
          by_cases h64 : local_q = 64#u32
          · simp only [h64, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inl rfl
          · simp only [h64, ↓reduceIte, WP.spec_ok]; intro h; cases h
      apply WP.spec_bind hvalid_q
      intro valid_q hvq
      cases valid_q
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hq_ok := hvq rfl
        cases is_bwd
        · simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hkv16 : block_kv < 16#u32
          · simp only [hkv16, ↓reduceIte, WP.spec_ok]
          · simp only [hkv16, ↓reduceIte]
            step as ⟨b1, hb1⟩
            cases b1
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              have hkv_mod : block_kv.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
              by_cases hkv256 : block_kv > 256#u32
              · simp only [hkv256, ↓reduceIte, WP.spec_ok]
              · simp only [hkv256, ↓reduceIte]
                apply WP.spec_mono hbw_d
                intro r hr; cases r with
                | Err _ => trivial
                | Ok _ =>
                  exact ⟨by scalar_tac, by scalar_tac, hkv_mod, hr.1, hr.2.1, hr.2.2,
                    fun _ => ⟨hq_ok, (fun h => by cases h)⟩, fun h => absurd rfl h⟩
        · simp only [↓reduceIte]
          cases hkv64 : (block_kv != 64#u32)
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hkv_eq : block_kv.val = 64 := by
              have hne : ¬ (block_kv != 64#u32) = true := by simp [hkv64]
              simpa [bne_iff_ne] using hne
            apply WP.spec_mono hbw_d
            intro r hr; cases r with
            | Err _ => trivial
            | Ok _ =>
              exact ⟨by omega, by omega, by omega, hr.1, hr.2.1, hr.2.2,
                fun _ => ⟨hq_ok, fun _ => Or.inl hkv_eq⟩, fun h => absurd rfl h⟩
          · simp only [↓reduceIte]
            cases hkv128 : (block_kv != 128#u32)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hkv_eq : block_kv.val = 128 := by
                have hne : ¬ (block_kv != 128#u32) = true := by simp [hkv128]
                simpa [bne_iff_ne] using hne
              apply WP.spec_mono hbw_d
              intro r hr; cases r with
              | Err _ => trivial
              | Ok _ =>
                exact ⟨by omega, by omega, by omega, hr.1, hr.2.1, hr.2.2,
                  fun _ => ⟨hq_ok, fun _ => Or.inr hkv_eq⟩, fun h => absurd rfl h⟩
            · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    cases dtype with
    | Tf32 | F8E4M3 | F8E5M2 | NvFp4 | MxFp4 =>
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    | Bf16 | F16 =>
      simp only [bind_ok, ↓reduceIte]
      cases uses_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases hq64 : (local_q != 64#u32)
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hq_eq : local_q.val = 64 := by
            have hne : ¬ (local_q != 64#u32) = true := by simp [hq64]
            simpa [bne_iff_ne] using hne
          cases is_bwd
          · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
            by_cases hkv16 : block_kv < 16#u32
            · simp only [hkv16, ↓reduceIte, WP.spec_ok]
            · simp only [hkv16, ↓reduceIte]
              step as ⟨b1, hb1⟩
              cases b1
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]
                have hkv_mod : block_kv.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
                split
                · simp only [WP.spec_ok]
                · rename_i hkv_gt
                  apply WP.spec_mono (hnon_bw_d 256#u32)
                  intro r hr; cases r with
                  | Err _ => trivial
                  | Ok _ =>
                    have h256 : (256#u32 : U32).val = 256 := by decide
                    refine ⟨by scalar_tac, by scalar_tac, hkv_mod, hr.1, by rw [h256] at hr; exact hr.2.1, hr.2.2,
                      (fun h => nomatch h), fun _ => ⟨hq_eq, (fun h => by cases h), ?_⟩⟩
                    intro hnhop
                    first | (exact absurd rfl hnhop) | scalar_tac
          · simp only [↓reduceIte, bind_ok]
            cases hkv64 : (block_kv != 64#u32)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hkv_eq : block_kv.val = 64 := by
                have hne : ¬ (block_kv != 64#u32) = true := by simp [hkv64]
                simpa [bne_iff_ne] using hne
              apply WP.spec_mono (hnon_bw_d 128#u32)
              intro r hr; cases r with
              | Err _ => trivial
              | Ok _ =>
                have h128 : (128#u32 : U32).val = 128 := by decide
                have hhd128 : head_dim.val ≤ 128 := by rw [h128] at hr; exact hr.2.1
                exact ⟨by omega, by omega, by omega, hr.1, by omega, hr.2.2,
                  (fun h => nomatch h), fun _ => ⟨hq_eq, fun _ => ⟨hkv_eq, hhd128⟩, fun _ => by omega⟩⟩
            · simp only [↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem compute_prefill_smem_for_cfg_spec
    (cfg : codegen.attention.plan.PrefillTileConfig)
    (local_q local_kv local_d pv_k : Std.U32)
    (hpvk : pv_k.val = prefillPvK cfg.family cfg.is_bwd cfg.dtype cfg.block_kv.val)
    (hd_eq : local_d.val = cfg.head_dim.val) :
    codegen.attention.plan.compute_prefill_smem_for_cfg cfg local_q local_kv local_d pv_k ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        prefillSmemBytesMin cfg.family cfg.is_bwd cfg.dtype
          local_q.val local_kv.val cfg.head_dim.val cfg.block_kv.val cfg.stages.val ≤ smem.val ⦄ := by
  unfold codegen.attention.plan.compute_prefill_smem_for_cfg
  have hbw :
      (match cfg.family with
       | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
       | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false) ⦃ b =>
        b = true ↔ cfg.family = .BlackwellTcgen05Tmem ⦄ := by
    cases cfg.family <;> simp [WP.spec_ok]
  apply WP.spec_bind hbw
  intro is_blackwell_dc hbw_iff
  simp only [lift, bind_ok]
  cases hm_q : U32.checked_mul local_q cfg.head_dim with
  | none => simp only [WP.spec_ok]
  | some v =>
    have hv := attn_u32_checked_mul_some hm_q
    dsimp only
    step as ⟨r, hr⟩
    cases r with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [attn_try_branch_ok, bind_ok]
      rw [hv] at hr
      cases hisbwd : cfg.is_bwd
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hpvk_f : pv_k.val = prefillPvK cfg.family false cfg.dtype cfg.block_kv.val := by
          rw [← hisbwd]; exact hpvk
        cases hm_k : U32.checked_mul local_kv cfg.head_dim with
        | none => simp only [WP.spec_ok]
        | some v1 =>
          have hv1 := attn_u32_checked_mul_some hm_k
          dsimp only
          step as ⟨o2, ho2⟩
          cases o2 with
          | none => simp only [WP.spec_ok]
          | some v2 =>
            rw [hv1] at ho2
            dsimp only
            cases hm_v : U32.checked_mul pv_k local_d with
            | none => simp only [WP.spec_ok]
            | some v3 =>
              have hv3 := attn_u32_checked_mul_some hm_v
              dsimp only
              step as ⟨o4, ho4⟩
              cases o4 with
              | none => simp only [WP.spec_ok]
              | some v4 =>
                rw [hv3, hd_eq, hpvk_f] at ho4
                dsimp only
                cases ha_kv : U32.checked_add v2 v4 with
                | none => simp only [WP.spec_ok]
                | some v5 =>
                  have hv5 := attn_u32_checked_add_some ha_kv
                  dsimp only
                  apply WP.spec_bind (checked_align_up_spec v5 1024#u32)
                  intro o6 ho6
                  cases o6 with
                  | none => simp only [WP.spec_ok]
                  | some v6 =>
                    obtain ⟨_, _, h6a, h6b, h6c⟩ := ho6
                    have h1024 : (1024#u32 : U32).val = 1024 := by decide
                    rw [h1024] at h6b h6c
                    have hv6_eq : v6.val = alignUp1024 v5.val := alignUp1024_eq_of_bounds h6a h6b h6c
                    have hkv_eq :
                        v6.val = alignUp1024 (tileBytesNat cfg.dtype (local_kv.val * cfg.head_dim.val) +
                                              tileBytesNat cfg.dtype (prefillPvK cfg.family false cfg.dtype cfg.block_kv.val * cfg.head_dim.val)) := by
                      rw [hv6_eq, hv5, ho2, ho4]
                    have htail : ∀ (p_stage : U32),
                        (match cfg.family with
                         | .BlackwellTcgen05Tmem => alignedTileBytesNat cfg.dtype (local_q.val * prefillPvK cfg.family false cfg.dtype cfg.block_kv.val)
                         | _ => 0) ≤ p_stage.val →
                        (match U32.checked_mul v6 cfg.stages with
                         | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                         | some v8 =>
                           match U32.checked_add v8 val with
                           | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                           | some v9 =>
                             match U32.checked_add v9 p_stage with
                             | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                             | some v10 =>
                               match U32.checked_mul cfg.stages 16#u32 with
                               | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                               | some v11 =>
                                 match U32.checked_add v11 128#u32 with
                                 | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                                 | some v12 => do
                                   let o13 ← codegen.ir.checked_align_up v12 1024#u32
                                   match o13 with
                                   | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                                   | some v13 =>
                                     match U32.checked_add v10 v13 with
                                     | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
                                     | some v14 => ok (core.result.Result.Ok v14)) ⦃ r =>
                          match r with
                          | .Err _ => True
                          | .Ok smem =>
                            prefillSmemBytesMin cfg.family false cfg.dtype
                              local_q.val local_kv.val cfg.head_dim.val cfg.block_kv.val cfg.stages.val ≤ smem.val ⦄ := by
                      intro p_stage hp_le
                      cases hm8 : U32.checked_mul v6 cfg.stages with
                      | none => simp only [WP.spec_ok]
                      | some v8 =>
                        have hv8 := attn_u32_checked_mul_some hm8
                        dsimp only
                        cases ha9 : U32.checked_add v8 val with
                        | none => simp only [WP.spec_ok]
                        | some v9 =>
                          have hv9 := attn_u32_checked_add_some ha9
                          dsimp only
                          cases ha10 : U32.checked_add v9 p_stage with
                          | none => simp only [WP.spec_ok]
                          | some v10 =>
                            have hv10 := attn_u32_checked_add_some ha10
                            dsimp only
                            cases hm11 : U32.checked_mul cfg.stages 16#u32 with
                            | none => simp only [WP.spec_ok]
                            | some v11 =>
                              have hv11 := attn_u32_checked_mul_some hm11
                              have h16 : (16#u32 : U32).val = 16 := by decide
                              rw [h16] at hv11
                              dsimp only
                              cases ha12 : U32.checked_add v11 128#u32 with
                              | none => simp only [WP.spec_ok]
                              | some v12 =>
                                have hv12 := attn_u32_checked_add_some ha12
                                have h128 : (128#u32 : U32).val = 128 := by decide
                                rw [h128] at hv12
                                dsimp only
                                apply WP.spec_bind (checked_align_up_spec v12 1024#u32)
                                intro o13 ho13
                                cases o13 with
                                | none => simp only [WP.spec_ok]
                                | some v13 =>
                                  obtain ⟨_, _, h13a, h13b, h13c⟩ := ho13
                                  rw [h1024] at h13b h13c
                                  have hv13_eq : v13.val = alignUp1024 (cfg.stages.val * 16 + 128) := by
                                    rw [← hv11, ← hv12]
                                    exact alignUp1024_eq_of_bounds h13a h13b h13c
                                  dsimp only
                                  cases ha14 : U32.checked_add v10 v13 with
                                  | none => simp only [WP.spec_ok]
                                  | some v14 =>
                                    have hv14 := attn_u32_checked_add_some ha14
                                    simp only [WP.spec_ok]
                                    unfold prefillSmemBytesMin
                                    dsimp only
                                    simp only [Bool.false_eq_true, ↓reduceIte]
                                    rw [hv8, Nat.mul_comm v6.val cfg.stages.val, hkv_eq] at hv9
                                    omega
                    cases is_blackwell_dc
                    · simp only [Bool.false_eq_true, ↓reduceIte]
                      have hnbw : (match cfg.family with
                                   | .BlackwellTcgen05Tmem => alignedTileBytesNat cfg.dtype (local_q.val * prefillPvK cfg.family false cfg.dtype cfg.block_kv.val)
                                   | _ => 0) = 0 := by
                        cases hfc : cfg.family with
                        | BlackwellTcgen05Tmem => have := hbw_iff.mpr hfc; cases this
                        | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma => rfl
                      exact htail 0#u32 (by rw [hnbw]; exact Nat.zero_le _)
                    · simp only [↓reduceIte]
                      cases hm_p : U32.checked_mul local_q pv_k with
                      | none => simp only [WP.spec_ok]
                      | some v7 =>
                        have hv7 := attn_u32_checked_mul_some hm_p
                        dsimp only
                        step as ⟨r1, hr1⟩
                        cases r1 with
                        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                        | Ok val1 =>
                          simp only [attn_try_branch_ok, bind_ok]
                          rw [hv7, hpvk_f] at hr1
                          have hp_le :
                              (match cfg.family with
                               | .BlackwellTcgen05Tmem => alignedTileBytesNat cfg.dtype (local_q.val * prefillPvK cfg.family false cfg.dtype cfg.block_kv.val)
                               | _ => 0) ≤ val1.val := by
                            cases hfc : cfg.family with
                            | BlackwellTcgen05Tmem =>
                              rw [hfc] at hr1
                              exact Nat.le_of_eq hr1.symm
                            | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
                              exact Nat.zero_le _
                          exact htail val1 hp_le
      · simp only [↓reduceIte]
        have hpvk_eq : pv_k.val = cfg.block_kv.val := by
          rw [hisbwd] at hpvk
          cases hfc : cfg.family <;> simp [prefillPvK, hfc] at hpvk <;> exact hpvk
        cases hm1 : U32.checked_mul cfg.block_kv cfg.head_dim with
        | none => simp only [WP.spec_ok]
        | some v1 =>
          have hv1 := attn_u32_checked_mul_some hm1
          dsimp only
          step as ⟨r1, hr1⟩
          cases r1 with
          | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok val1 =>
            simp only [attn_try_branch_ok, bind_ok]
            rw [hv1] at hr1
            cases hm2 : U32.checked_mul local_q pv_k with
            | none => simp only [WP.spec_ok]
            | some v2 =>
              have hv2 := attn_u32_checked_mul_some hm2
              dsimp only
              step as ⟨r2, hr2⟩
              cases r2 with
              | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
              | Ok val2 =>
                simp only [attn_try_branch_ok, bind_ok]
                rw [hv2, hpvk_eq] at hr2
                cases hm3 : U32.checked_mul val1 2#u32 with
                | none => simp only [WP.spec_ok]
                | some v3 =>
                  have hv3 := attn_u32_checked_mul_some hm3
                  have h2 : (2#u32 : U32).val = 2 := by decide
                  rw [h2] at hv3
                  dsimp only
                  cases hm4 : U32.checked_mul val 2#u32 with
                  | none => simp only [WP.spec_ok]
                  | some v4 =>
                    have hv4 := attn_u32_checked_mul_some hm4
                    rw [h2] at hv4
                    dsimp only
                    cases hm5 : U32.checked_mul val2 2#u32 with
                    | none => simp only [WP.spec_ok]
                    | some v5 =>
                      have hv5 := attn_u32_checked_mul_some hm5
                      rw [h2] at hv5
                      dsimp only
                      cases ha6 : U32.checked_add 1024#u32 v3 with
                      | none => simp only [WP.spec_ok]
                      | some v6 =>
                        have hv6 := attn_u32_checked_add_some ha6
                        have h1024 : (1024#u32 : U32).val = 1024 := by decide
                        rw [h1024] at hv6
                        dsimp only
                        cases ha7 : U32.checked_add v6 v4 with
                        | none => simp only [WP.spec_ok]
                        | some v7 =>
                          have hv7 := attn_u32_checked_add_some ha7
                          dsimp only
                          cases ha8 : U32.checked_add v7 v5 with
                          | none => simp only [WP.spec_ok]
                          | some v8 =>
                            have hv8 := attn_u32_checked_add_some ha8
                            simp only [WP.spec_ok]
                            unfold prefillSmemBytesMin
                            dsimp only
                            simp only [↓reduceIte]
                            omega

@[step]
private theorem derive_prefill_resources_spec
    (cfg : codegen.attention.plan.PrefillTileConfig)
    (hdiv1 : cfg.cta_div = 1#u32) :
    codegen.attention.plan.derive_prefill_resources cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        prefillSmemBytesMin cfg.family cfg.is_bwd cfg.dtype
          cfg.block_q.val cfg.block_kv.val cfg.head_dim.val cfg.block_kv.val cfg.stages.val ≤ res.smem_bytes.val ∧
        128 ≤ res.threads_per_block.val ∧ res.threads_per_block.val ≤ 256 ∧
        res.tmem_columns.val ≤ 512 ∧
        (cfg.family = .BlackwellTcgen05Tmem →
          32 ≤ res.tmem_columns.val ∧
          (cfg.is_bwd = true → cfg.head_dim.val * 2 + max cfg.block_kv.val cfg.head_dim.val ≤ res.tmem_columns.val) ∧
          (cfg.is_bwd = false → cfg.block_kv.val + cfg.head_dim.val ≤ res.tmem_columns.val)) ⦄ := by
  unfold codegen.attention.plan.derive_prefill_resources
  have hne1 : (cfg.cta_div != 1#u32) = false := by rw [hdiv1]; decide
  simp only [hne1, Bool.false_eq_true, ↓reduceIte]
  step as ⟨b, _⟩
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨b1, _⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      step as ⟨b2, _⟩
      cases b2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hdiv_val : cfg.cta_div.val = 1 := by rw [hdiv1]; rfl
        step as ⟨local_q, hlq⟩
        step as ⟨local_kv, hlkv⟩
        step as ⟨local_d, hld⟩
        have hlq_eq : local_q.val = cfg.block_q.val := by rw [hlq, hdiv_val, Nat.div_one]
        have hlkv_eq : local_kv.val = cfg.block_kv.val := by rw [hlkv, hdiv_val, Nat.div_one]
        have hld_eq : local_d.val = cfg.head_dim.val := by rw [hld, hdiv_val, Nat.div_one]
        have hfam :
            (match cfg.family with
             | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
             | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
             | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
             | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ q =>
              q.1 = cfg.family ∧ (q.2 = true ↔ cfg.family = .BlackwellTcgen05Tmem) ⦄ := by
          cases cfg.family <;> simp [WP.spec_ok]
        apply WP.spec_bind hfam
        rintro ⟨nif, is_blackwell_dc⟩ ⟨hnif, hbw_iff⟩
        dsimp at hnif hbw_iff ⊢
        have hhop :
            (match nif with
             | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
             | .BlackwellTcgen05Tmem => ok false | .BlackwellConsumerMmaTma => ok false) ⦃ _ => True ⦄ := by
          cases nif <;> simp only [WP.spec_ok]
        apply WP.spec_bind hhop
        intro is_hopper _
        step as ⟨r, hr⟩
        cases r with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok pv_k =>
          simp only [attn_try_branch_ok, bind_ok]
          have hpvk : pv_k.val = prefillPvK nif cfg.is_bwd cfg.dtype cfg.block_kv.val := by
            rw [hnif, hr]
            unfold prefillPvK
            cases hfc : cfg.family <;> cases hbdc : is_blackwell_dc <;> simp_all
          apply WP.spec_bind
            (compute_prefill_smem_for_cfg_spec { cfg with family := nif } local_q local_kv local_d pv_k hpvk hld_eq)
          intro r1 hr1
          cases r1 with
          | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok smem =>
            simp only [attn_try_branch_ok, bind_ok]
            dsimp only at hr1
            rw [hnif, hlq_eq, hlkv_eq] at hr1
            step as ⟨r2, hr2⟩
            cases r2 with
            | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
            | Ok tmem =>
              simp only [attn_try_branch_ok, bind_ok]
              rw [hnif] at hr2
              cases is_hopper
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                exact ⟨hr1, by decide, by decide, hr2.2.1, hr2.2.2⟩
              · simp only [↓reduceIte]
                split
                · simp only [WP.spec_ok]
                  exact ⟨hr1, by decide, by decide, hr2.2.1, hr2.2.2⟩
                · simp only [WP.spec_ok]
                  exact ⟨hr1, by decide, by decide, hr2.2.1, hr2.2.2⟩

private def PrefillCandOk
    (facts : codegen.attention.plan.AttentionHardwareFacts)
    (is_bwd : Bool) (dtype : codegen.ir.MmaDType)
    (block_q block_kv head_dim stages : Std.U32)
    (res : codegen.attention.plan.PrefillResources) : Prop :=
  PrefillFamilyTilesOk facts.family is_bwd block_q.val block_kv.val head_dim.val ∧
  prefillSmemBytesMin facts.family is_bwd dtype block_q.val block_kv.val head_dim.val block_kv.val stages.val ≤ res.smem_bytes.val ∧
  res.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  128 ≤ res.threads_per_block.val ∧ res.threads_per_block.val ≤ 256 ∧
  res.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  res.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ res.tmem_columns.val ≤ 512 ∧
  (facts.family = .BlackwellTcgen05Tmem →
    32 ≤ res.tmem_columns.val ∧
    (is_bwd = true → head_dim.val * 2 + max block_kv.val head_dim.val ≤ res.tmem_columns.val) ∧
    (is_bwd = false → block_kv.val + head_dim.val ≤ res.tmem_columns.val))

@[step]
private theorem try_prefill_candidate_spec
    (facts : codegen.attention.plan.AttentionHardwareFacts) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (block_q block_kv head_dim stages : Std.U32) :
    codegen.attention.plan.try_prefill_candidate facts is_bwd dtype block_q block_kv head_dim stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => PrefillCandOk facts is_bwd dtype block_q block_kv head_dim stages res ⦄ := by
  unfold codegen.attention.plan.try_prefill_candidate
  step as ⟨rv, hrv⟩
  cases rv with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    apply WP.spec_bind
      (derive_prefill_resources_spec
        { family := facts.family, is_bwd, dtype, block_q, block_kv, head_dim, stages, cta_div := 1#u32 } rfl)
    intro rr hrr
    cases rr with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok res =>
      simp only [attn_try_branch_ok, bind_ok]
      by_cases hsm : res.smem_bytes > facts.max_smem_bytes
      · simp only [hsm, ↓reduceIte, WP.spec_ok]
      · simp only [hsm, ↓reduceIte]
        by_cases htm : res.tmem_columns > facts.max_tmem_columns
        · simp only [htm, ↓reduceIte, WP.spec_ok]
        · simp only [htm, ↓reduceIte]
          by_cases htp : res.threads_per_block > facts.max_threads_per_block
          · simp only [htp, ↓reduceIte, WP.spec_ok]
          · simp only [htp, ↓reduceIte, WP.spec_ok, PrefillCandOk]
            exact ⟨hrv, hrr.1, by scalar_tac, hrr.2.1, hrr.2.2.1, by scalar_tac,
              by scalar_tac, hrr.2.2.2.1, hrr.2.2.2.2⟩

@[step]
private theorem pick_prefill_kv_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts) (is_bwd : Bool)
    (block_q stages : Std.U32) :
    codegen.attention.plan.pick_prefill_kv req facts is_bwd block_q stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => PrefillCandOk facts is_bwd req.dtype block_q p.1 req.head_dim stages p.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill_kv
  by_cases hreq : req.requested_block_kv > 0#u32
  · simp only [hreq, ↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok res => simp only [attn_try_branch_ok, bind_ok, WP.spec_ok]; exact hr
  · simp only [hreq, ↓reduceIte]
    cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨r, hr⟩
      cases r with
      | Ok res => simp only [WP.spec_ok]; exact hr
      | Err _ =>
        step as ⟨r1, hr1⟩
        cases r1 with
        | Ok res => simp only [WP.spec_ok]; exact hr1
        | Err _ =>
          step as ⟨r2, hr2⟩
          cases r2 with
          | Ok res => simp only [WP.spec_ok]; exact hr2
          | Err _ => simp only [WP.spec_ok]
    · simp only [↓reduceIte]
      step as ⟨r, hr⟩
      cases r with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok res => simp only [attn_try_branch_ok, bind_ok, WP.spec_ok]; exact hr

@[step]
private theorem pick_prefill_for_stages_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts) (is_bwd : Bool) (stages : Std.U32) :
    codegen.attention.plan.pick_prefill_for_stages req facts is_bwd stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => PrefillCandOk facts is_bwd req.dtype t.1 t.2.1 req.head_dim stages t.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill_for_stages
  by_cases hreq : req.requested_block_q > 0#u32
  · simp only [hreq, ↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok p =>
      rcases p with ⟨bkv, res⟩
      simp only [attn_try_branch_ok, bind_ok]
      change ok (core.result.Result.Ok (req.requested_block_q, bkv, res)) ⦃ _ ⦄
      rw [WP.spec_ok]; exact hr
  · simp only [hreq, ↓reduceIte]
    have h64 : ∀ (nif : codegen.legalize.NvidiaIsaFamily), nif = facts.family →
        (do
          let r ← codegen.attention.plan.pick_prefill_kv req { facts with family := nif } is_bwd 64#u32 stages
          let cf ← core.result.Result.Insts.CoreOpsTry.branch r
          match cf with
          | core.ops.control_flow.ControlFlow.Continue val =>
            let (bkv, res) := val
            ok (core.result.Result.Ok (64#u32, bkv, res))
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              (Std.U32 × Std.U32 × codegen.attention.plan.PrefillResources)
              (core.convert.FromSame codegen.attention.plan.AttentionPlanError) residual) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok t => PrefillCandOk facts is_bwd req.dtype t.1 t.2.1 req.head_dim stages t.2.2 ⦄ := by
      intro nif hnif
      have hfeq : ({ facts with family := nif } : codegen.attention.plan.AttentionHardwareFacts) = facts := by
        cases facts; cases hnif; rfl
      rw [hfeq]
      step as ⟨r, hr⟩
      cases r with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok p =>
        rcases p with ⟨bkv, res⟩
        simp only [attn_try_branch_ok, bind_ok]
        change ok (core.result.Result.Ok (64#u32, bkv, res)) ⦃ _ ⦄
        rw [WP.spec_ok]; exact hr
    have hbw_fwd : ∀ (nif : codegen.legalize.NvidiaIsaFamily), nif = facts.family →
        (do
          let r ← codegen.attention.plan.pick_prefill_kv req { facts with family := nif } false 128#u32 stages
          match r with
          | core.result.Result.Ok p =>
            let (bkv, res) := p
            ok (core.result.Result.Ok (128#u32, bkv, res))
          | core.result.Result.Err first_err =>
            let r1 ← codegen.attention.plan.pick_prefill_kv req { facts with family := nif } false 64#u32 stages
            match r1 with
            | core.result.Result.Ok p =>
              let (bkv, res) := p
              ok (core.result.Result.Ok (64#u32, bkv, res))
            | core.result.Result.Err _ => ok (core.result.Result.Err first_err)) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok t => PrefillCandOk facts false req.dtype t.1 t.2.1 req.head_dim stages t.2.2 ⦄ := by
      intro nif hnif
      have hfeq : ({ facts with family := nif } : codegen.attention.plan.AttentionHardwareFacts) = facts := by
        cases facts; cases hnif; rfl
      rw [hfeq]
      step as ⟨r, hr⟩
      cases r with
      | Ok p =>
        rcases p with ⟨bkv, res⟩
        change ok (core.result.Result.Ok (128#u32, bkv, res)) ⦃ _ ⦄
        rw [WP.spec_ok]; exact hr
      | Err _ =>
        step as ⟨r1, hr1⟩
        cases r1 with
        | Ok p =>
          rcases p with ⟨bkv, res⟩
          change ok (core.result.Result.Ok (64#u32, bkv, res)) ⦃ _ ⦄
          rw [WP.spec_ok]; exact hr1
        | Err _ => simp only [WP.spec_ok]
    cases hfc : facts.family
    · simp only [bind_ok]; exact h64 _ hfc.symm
    · simp only [bind_ok]; exact h64 _ hfc.symm
    · cases is_bwd
      · simp only [bind_ok]; exact hbw_fwd _ hfc.symm
      · simp only [bind_ok]; exact h64 _ hfc.symm
    · simp only [bind_ok]; exact h64 _ hfc.symm

@[step]
private theorem check_prefill_caps_spec
    (req : codegen.attention.plan.AttentionPlanRequest) (is_bwd : Bool) :
    codegen.attention.plan.check_prefill_caps req is_bwd ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.head_dim = req.value_dim ∧ req.page_size.val = 0 ∧
        req.has_sinks = false ∧ req.has_doc_ids = false ∧
        req.requested_stages.val ≤ 4 ∧
        (is_bwd = false → req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.seq_q.val ≤ 2147483647) ∧
        (is_bwd = true → req.batch.val * req.num_kv_heads.val ≤ 65535 ∧ req.seq_kv.val ≤ 2147483647) ⦄ := by
  unfold codegen.attention.plan.check_prefill_caps
  have h4 : codegen.attention.plan.ATTENTION_MAX_STAGES.val = 4 := by
    simp [codegen.attention.plan.ATTENTION_MAX_STAGES]
  have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  have hx : codegen.attention.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_X]
  cases hdim : (req.head_dim != req.value_dim)
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hdim_eq : req.head_dim = req.value_dim := by
      have hne : ¬ (req.head_dim != req.value_dim) = true := by simp [hdim]
      exact UScalar.eq_of_val_eq (by simpa [bne_iff_ne] using hne)
    by_cases hpg : req.page_size > 0#u32
    · simp only [hpg, ↓reduceIte, WP.spec_ok]
    · simp only [hpg, ↓reduceIte]
      have hpg0 : req.page_size.val = 0 := by scalar_tac
      by_cases hsp : req.requested_splits > 1#u32
      · simp only [hsp, ↓reduceIte, WP.spec_ok]
      · simp only [hsp, ↓reduceIte]
        split
        · simp only [WP.spec_ok]
        · rename_i hsink_t
          have hsink : req.has_sinks = false := by cases h : req.has_sinks <;> simp_all
          split
          · simp only [WP.spec_ok]
          · rename_i hdoc_t
            have hdoc : req.has_doc_ids = false := by cases h : req.has_doc_ids <;> simp_all
            by_cases hst : req.requested_stages > codegen.attention.plan.ATTENTION_MAX_STAGES
            · simp only [hst, ↓reduceIte, WP.spec_ok]
            · simp only [hst, ↓reduceIte]
              have hst4 : req.requested_stages.val ≤ 4 := by
                have : req.requested_stages.val ≤ codegen.attention.plan.ATTENTION_MAX_STAGES.val := by scalar_tac
                omega
              have hgy :
                  (if is_bwd = true then ok req.num_kv_heads else ok req.num_q_heads) ⦃ h =>
                    h = (if is_bwd = true then req.num_kv_heads else req.num_q_heads) ⦄ := by
                cases is_bwd <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              apply WP.spec_bind hgy
              intro grid_y_heads hgy_eq
              simp only [lift, bind_ok]
              have hfit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 grid_y_heads).val ≤ U64.max := by
                have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
                have h2 : (UScalar.cast .U64 grid_y_heads).val ≤ U32.max := by scalar_tac
                rw [U32.max_eq, U64.max_eq] at *
                have := Nat.mul_le_mul h1 h2; omega
              step as ⟨grid_y, hgrid_y⟩
              by_cases hgt : grid_y > UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte]
                have hgy_le : req.batch.val * grid_y_heads.val ≤ 65535 := by
                  have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                  have h2 : (UScalar.cast .U64 grid_y_heads).val = grid_y_heads.val := by scalar_tac
                  have h3 : (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val = codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
                  have hle : grid_y.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
                  rw [hgrid_y, h1, h2] at hle; omega
                have hseq :
                    (if is_bwd = true then ok req.seq_kv else ok req.seq_q) ⦃ s =>
                      s = (if is_bwd = true then req.seq_kv else req.seq_q) ⦄ := by
                  cases is_bwd <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                apply WP.spec_bind hseq
                intro seq_axis hseq_eq
                by_cases hsgt : seq_axis > codegen.attention.plan.CUDA_MAX_GRID_X
                · simp only [hsgt, ↓reduceIte, WP.spec_ok]
                · simp only [hsgt, ↓reduceIte, WP.spec_ok]
                  have hs_le : seq_axis.val ≤ 2147483647 := by
                    have : seq_axis.val ≤ codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                    omega
                  refine ⟨hdim_eq, hpg0, hsink, hdoc, hst4, ?_, ?_⟩
                  · intro hf
                    rw [hf] at hgy_eq hseq_eq
                    simp only [Bool.false_eq_true, ↓reduceIte] at hgy_eq hseq_eq
                    rw [hgy_eq] at hgy_le; rw [hseq_eq] at hs_le
                    exact ⟨hgy_le, hs_le⟩
                  · intro ht
                    rw [ht] at hgy_eq hseq_eq
                    simp only [↓reduceIte] at hgy_eq hseq_eq
                    rw [hgy_eq] at hgy_le; rw [hseq_eq] at hs_le
                    exact ⟨hgy_le, hs_le⟩
  · simp only [↓reduceIte, WP.spec_ok]

private theorem plan_attention_decode_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts)
    (gqa : Std.U32)
    (hkind : req.kind = .DecodeSplitKv ∨ req.kind = .DecodeMerge)
    (hsq_pos : req.seq_q.val > 0)
    (hhd_pos : req.head_dim.val > 0) (hvd_pos : req.value_dim.val > 0)
    (hq_lo : 1 ≤ req.num_q_heads.val) (hq_hi : req.num_q_heads.val ≤ 65535)
    (hgqa_eq : gqa.val = req.num_q_heads.val / req.num_kv_heads.val)
    (hgqa_ge1 : gqa.val ≥ 1) (hgqa_mod : req.num_q_heads.val % req.num_kv_heads.val = 0)
    (hpdl_ok : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.attention.plan.plan_attention_decode req facts gqa ⦃ r =>
      match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.plan_attention_decode
  step as ⟨rc, hrc⟩
  cases rc with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hdoc_f, hsq_le, hbh_le⟩ := hrc
    have hbk_sel :
        (if req.requested_block_kv > 0#u32 then ok req.requested_block_kv
         else if req.page_size > 0#u32 then
           if req.page_size ≤ 64#u32 then ok req.page_size else ok 32#u32
         else ok 32#u32) ⦃ bk => bk.val > 0 ⦄ := by
      split_ifs <;> simp only [WP.spec_ok] <;> scalar_tac
    apply WP.spec_bind hbk_sel
    intro block_kv hbk_pos
    step as ⟨r1, hr1⟩
    cases r1 with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok _ =>
      simp only [attn_try_branch_ok, bind_ok]
      step as ⟨r2, hr2⟩
      cases r2 with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok splits =>
        simp only [attn_try_branch_ok, bind_ok]
        by_cases htp : 128#u32 > facts.max_threads_per_block
        · simp only [htp, ↓reduceIte, WP.spec_ok]
        · simp only [htp, ↓reduceIte, lift, bind_ok]
          have htp_le : 128 ≤ facts.max_threads_per_block.val := by scalar_tac
          cases U32.checked_mul req.value_dim 4#u32 with
          | none => simp only [WP.spec_ok]
          | some v =>
            dsimp only
            cases U32.checked_mul splits v with
            | none => simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]
            | some _ =>
              simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
              have hmrg :
                  (match req.kind with
                   | .PrefillForward => ok false | .PrefillBackward => ok false
                   | .DecodeSplitKv => ok false | .DecodeMerge => ok true
                   | .QsaForward => ok false | .QsaBackward => ok false) ⦃ b =>
                    b = true ↔ req.kind = .DecodeMerge ⦄ := by
                cases req.kind <;> simp [WP.spec_ok]
              apply WP.spec_bind hmrg
              intro is_merge hmrg_iff
              have hnot_qsa_f : req.kind ≠ .QsaForward := by rcases hkind with h | h <;> simp [h]
              have hnot_qsa_b : req.kind ≠ .QsaBackward := by rcases hkind with h | h <;> simp [h]
              have hnot_pre_f : req.kind ≠ .PrefillForward := by rcases hkind with h | h <;> simp [h]
              have hnot_pre_b : req.kind ≠ .PrefillBackward := by rcases hkind with h | h <;> simp [h]
              cases is_merge
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hnot_mrg : req.kind ≠ .DecodeMerge := fun hm => by
                  have := hmrg_iff.mpr hm; cases this
                step as ⟨r3, hr3⟩
                cases r3 with
                | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                | Ok smem =>
                  simp only [attn_try_branch_ok, bind_ok, WP.spec_ok, AttentionPlanOk]
                  exact ⟨trivial, trivial, trivial, hhd_pos, hvd_pos, hsq_pos, hbk_pos,
                    hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod,
                    by decide, by decide, by decide, by decide, htp_le,
                    hr3.2, Nat.zero_le _, by decide, hr2.1, hr2.2.1,
                    fun hp => ⟨trivial, (hr1 hp).2⟩, hpdl_ok,
                    fun _ => ⟨hdoc_f, trivial, hsq_le, hbh_le, hr3.1⟩,
                    fun h => False.elim (hnot_mrg h),
                    fun h => False.elim (hnot_qsa_f h),
                    fun h => False.elim (hnot_qsa_b h),
                    fun h => False.elim (hnot_pre_f h),
                    fun h => False.elim (hnot_pre_b h)⟩
              · simp only [↓reduceIte]
                have hnot_sp : req.kind ≠ .DecodeSplitKv := fun hs => by
                  have hm := hmrg_iff.mp rfl; rw [hs] at hm; cases hm
                by_cases hgt : 256#u32 > facts.max_smem_bytes
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
                · simp only [hgt, ↓reduceIte, WP.spec_ok, AttentionPlanOk]
                  exact ⟨trivial, trivial, trivial, hhd_pos, hvd_pos, hsq_pos, hbk_pos,
                    hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod,
                    by decide, by decide, by decide, by decide, htp_le,
                    by scalar_tac, Nat.zero_le _, by decide, hr2.1, hr2.2.1,
                    fun hp => ⟨trivial, (hr1 hp).2⟩, hpdl_ok,
                    fun h => False.elim (hnot_sp h),
                    fun _ => ⟨hdoc_f, trivial, hsq_le, hbh_le, by decide⟩,
                    fun h => False.elim (hnot_qsa_f h),
                    fun h => False.elim (hnot_qsa_b h),
                    fun h => False.elim (hnot_pre_f h),
                    fun h => False.elim (hnot_pre_b h)⟩

private theorem plan_attention_qsa_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts)
    (gqa : Std.U32)
    (hkind : req.kind = .QsaForward ∨ req.kind = .QsaBackward)
    (hhd_pos : req.head_dim.val > 0) (hvd_pos : req.value_dim.val > 0)
    (hq_lo : 1 ≤ req.num_q_heads.val) (hq_hi : req.num_q_heads.val ≤ 65535)
    (hgqa_eq : gqa.val = req.num_q_heads.val / req.num_kv_heads.val)
    (hgqa_ge1 : gqa.val ≥ 1) (hgqa_mod : req.num_q_heads.val % req.num_kv_heads.val = 0)
    (hpdl_ok : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.attention.plan.plan_attention_qsa req facts gqa ⦃ r =>
      match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.plan_attention_qsa
  step as ⟨rc, hrc⟩
  cases rc with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hpg0, hsq_le, hb_le⟩ := hrc
    by_cases htp : 128#u32 > facts.max_threads_per_block
    · simp only [htp, ↓reduceIte, WP.spec_ok]
    · simp only [htp, ↓reduceIte]
      have htp_le : 128 ≤ facts.max_threads_per_block.val := by scalar_tac
      have hisbwd :
          (match req.kind with
           | .PrefillForward => ok false | .PrefillBackward => ok false
           | .DecodeSplitKv => ok false | .DecodeMerge => ok false
           | .QsaForward => ok false | .QsaBackward => ok true) ⦃ b =>
            b = true ↔ req.kind = .QsaBackward ⦄ := by
        cases req.kind <;> simp [WP.spec_ok]
      apply WP.spec_bind hisbwd
      intro is_bwd hisbwd_iff
      have hdm :
          (if is_bwd = true then ok 8#u32 else ok 4#u32) ⦃ m =>
            (is_bwd = true → m.val = 8) ∧ (is_bwd = false → m.val = 4) ⦄ := by
        cases is_bwd <;> simp [WP.spec_ok]
      apply WP.spec_bind hdm
      intro dqk_mult ⟨hdm_t, hdm_f⟩
      step as ⟨r1, hr1⟩
      cases r1 with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok smem =>
        simp only [attn_try_branch_ok, bind_ok, WP.spec_ok, AttentionPlanOk]
        have hnot_ds : req.kind ≠ .DecodeSplitKv := by rcases hkind with h | h <;> simp [h]
        have hnot_dm : req.kind ≠ .DecodeMerge := by rcases hkind with h | h <;> simp [h]
        have hnot_pf : req.kind ≠ .PrefillForward := by rcases hkind with h | h <;> simp [h]
        have hnot_pb : req.kind ≠ .PrefillBackward := by rcases hkind with h | h <;> simp [h]
        refine ⟨trivial, trivial, trivial, hhd_pos, hvd_pos, by decide, by decide,
          hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod,
          by decide, by decide, by decide, by decide, htp_le,
          hr1.2, Nat.zero_le _, by decide, by decide, by decide,
          fun hp => by omega, hpdl_ok,
          fun h => False.elim (hnot_ds h),
          fun h => False.elim (hnot_dm h),
          fun hqf => ?_, fun hqb => ?_,
          fun h => False.elim (hnot_pf h),
          fun h => False.elim (hnot_pb h)⟩
        · have hb_f : is_bwd = false := by
            cases h : is_bwd with
            | false => rfl
            | true => have := hisbwd_iff.mp h; rw [hqf] at this; cases this
          have hm4 := hdm_f hb_f
          exact ⟨hpg0, by decide, by decide, by decide, hsq_le, hb_le, by rw [hm4] at hr1; exact hr1.1⟩
        · have hb_t : is_bwd = true := hisbwd_iff.mpr hqb
          have hm8 := hdm_t hb_t
          exact ⟨hpg0, by decide, by decide, by decide, hsq_le, hb_le, by rw [hm8] at hr1; exact hr1.1⟩

private theorem plan_attention_prefill_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts)
    (gqa : Std.U32)
    (hkind : req.kind = .PrefillForward ∨ req.kind = .PrefillBackward)
    (hhd_pos : req.head_dim.val > 0) (hvd_pos : req.value_dim.val > 0)
    (hq_lo : 1 ≤ req.num_q_heads.val) (hq_hi : req.num_q_heads.val ≤ 65535)
    (hgqa_eq : gqa.val = req.num_q_heads.val / req.num_kv_heads.val)
    (hgqa_ge1 : gqa.val ≥ 1) (hgqa_mod : req.num_q_heads.val % req.num_kv_heads.val = 0)
    (hpdl_ok : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.attention.plan.plan_attention_prefill req facts gqa ⦃ r =>
      match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.plan_attention_prefill
  have hbody : ∀ (ask : codegen.attention.plan.AttentionScheduleKind) (is_bwd : Bool),
      ask = req.kind → (is_bwd = true ↔ req.kind = .PrefillBackward) →
      (do
        let r ← codegen.attention.plan.check_prefill_caps { req with kind := ask } is_bwd
        let cf ← core.result.Result.Insts.CoreOpsTry.branch r
        match cf with
        | core.ops.control_flow.ControlFlow.Continue _ =>
          if req.requested_stages > 0#u32 then
            let r1 ← codegen.attention.plan.pick_prefill_for_stages { req with kind := ask } facts is_bwd req.requested_stages
            let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
            match cf1 with
            | core.ops.control_flow.ControlFlow.Continue val =>
              let (bq, bkv, r2) := val
              let swizzle ← codegen.gemm.plan.derive_gemm_swizzle facts.family req.dtype req.head_dim
              ok (core.result.Result.Ok
                ({ family := facts.family, block_q := bq, block_kv := bkv,
                   head_dim := req.head_dim, value_dim := req.value_dim,
                   gqa_ratio := gqa, gqa_packed_q := false, stages := req.requested_stages,
                   cluster_ctas := 1#u32, uses_cta_group_2 := false,
                   threads_per_block := r2.threads_per_block, smem_bytes := r2.smem_bytes,
                   tmem_columns := r2.tmem_columns, kv_splits := 1#u32, page_size := 0#u32,
                   swizzle } : codegen.attention.plan.AttentionLaunchPlan))
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                codegen.attention.plan.AttentionLaunchPlan
                (core.convert.FromSame codegen.attention.plan.AttentionPlanError) residual
          else
            let r1 ← codegen.attention.plan.pick_prefill_for_stages { req with kind := ask } facts is_bwd 2#u32
            match r1 with
            | core.result.Result.Ok t =>
              let (bq, bkv, r2) := t
              let swizzle ← codegen.gemm.plan.derive_gemm_swizzle facts.family req.dtype req.head_dim
              ok (core.result.Result.Ok
                ({ family := facts.family, block_q := bq, block_kv := bkv,
                   head_dim := req.head_dim, value_dim := req.value_dim,
                   gqa_ratio := gqa, gqa_packed_q := false, stages := 2#u32,
                   cluster_ctas := 1#u32, uses_cta_group_2 := false,
                   threads_per_block := r2.threads_per_block, smem_bytes := r2.smem_bytes,
                   tmem_columns := r2.tmem_columns, kv_splits := 1#u32, page_size := 0#u32,
                   swizzle } : codegen.attention.plan.AttentionLaunchPlan))
            | core.result.Result.Err first_err =>
              let r2 ← codegen.attention.plan.pick_prefill_for_stages { req with kind := ask } facts is_bwd 1#u32
              match r2 with
              | core.result.Result.Ok t =>
                let (bq, bkv, r3) := t
                let swizzle ← codegen.gemm.plan.derive_gemm_swizzle facts.family req.dtype req.head_dim
                ok (core.result.Result.Ok
                  ({ family := facts.family, block_q := bq, block_kv := bkv,
                     head_dim := req.head_dim, value_dim := req.value_dim,
                     gqa_ratio := gqa, gqa_packed_q := false, stages := 1#u32,
                     cluster_ctas := 1#u32, uses_cta_group_2 := false,
                     threads_per_block := r3.threads_per_block, smem_bytes := r3.smem_bytes,
                     tmem_columns := r3.tmem_columns, kv_splits := 1#u32, page_size := 0#u32,
                     swizzle } : codegen.attention.plan.AttentionLaunchPlan))
              | core.result.Result.Err _ => ok (core.result.Result.Err first_err)
        | core.ops.control_flow.ControlFlow.Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            codegen.attention.plan.AttentionLaunchPlan
            (core.convert.FromSame codegen.attention.plan.AttentionPlanError) residual) ⦃ r =>
        match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
    intro ask is_bwd hask hisbwd_iff
    have hreq_eq : ({ req with kind := ask } : codegen.attention.plan.AttentionPlanRequest) = req := by
      cases req; cases hask; rfl
    rw [hreq_eq]
    step as ⟨rc, hrc⟩
    cases rc with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok _ =>
      simp only [attn_try_branch_ok, bind_ok]
      obtain ⟨hdim_eq, hpg0, hsink, hdoc, hst_max, hgf, hgb⟩ := hrc
      have hnot_ds : req.kind ≠ .DecodeSplitKv := by rcases hkind with h | h <;> simp [h]
      have hnot_dm : req.kind ≠ .DecodeMerge := by rcases hkind with h | h <;> simp [h]
      have hnot_qf : req.kind ≠ .QsaForward := by rcases hkind with h | h <;> simp [h]
      have hnot_qb : req.kind ≠ .QsaBackward := by rcases hkind with h | h <;> simp [h]
      have hmk : ∀ (st bq bkv : U32) (res : codegen.attention.plan.PrefillResources),
          1 ≤ st.val → st.val ≤ 4 →
          PrefillCandOk facts is_bwd req.dtype bq bkv req.head_dim st res →
          (do
            let swizzle ← codegen.gemm.plan.derive_gemm_swizzle facts.family req.dtype req.head_dim
            ok (core.result.Result.Ok (E := codegen.attention.plan.AttentionPlanError)
              ({ family := facts.family, block_q := bq, block_kv := bkv,
                 head_dim := req.head_dim, value_dim := req.value_dim,
                 gqa_ratio := gqa, gqa_packed_q := false, stages := st,
                 cluster_ctas := 1#u32, uses_cta_group_2 := false,
                 threads_per_block := res.threads_per_block, smem_bytes := res.smem_bytes,
                 tmem_columns := res.tmem_columns, kv_splits := 1#u32, page_size := 0#u32,
                 swizzle } : codegen.attention.plan.AttentionLaunchPlan))) ⦃ r =>
            match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
        intro st bq bkv res hst1 hst4 hcand
        apply WP.spec_bind (derive_gemm_swizzle_spec facts.family req.dtype req.head_dim)
        intro swizzle _
        simp only [WP.spec_ok, AttentionPlanOk]
        obtain ⟨htiles, hsm_min, hsm_max, htp128, htp256, htp_hw, htm_hw, htm512, htm_bw⟩ := hcand
        have hbq_pos : bq.val > 0 := by
          cases hfam_c : facts.family with
          | BlackwellTcgen05Tmem =>
            have hq := (htiles.2.2.2.2.2.2.1 hfam_c).1; omega
          | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
            have hq := (htiles.2.2.2.2.2.2.2 (by rw [hfam_c]; intro h; cases h)).1; omega
        have hbkv_pos : bkv.val > 0 := by have := htiles.1; omega
        refine ⟨trivial, trivial, trivial, hhd_pos, hvd_pos, hbq_pos, hbkv_pos,
          hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, hst1, hst4, htp128, htp256, htp_hw,
          hsm_max, htm_hw, htm512, by decide, by decide,
          fun hp => by omega, hpdl_ok,
          fun h => False.elim (hnot_ds h), fun h => False.elim (hnot_dm h),
          fun h => False.elim (hnot_qf h), fun h => False.elim (hnot_qb h),
          fun hpf => ?_, fun hpb => ?_⟩
        · have hf : is_bwd = false := by
            cases h : is_bwd with
            | false => rfl
            | true => have := hisbwd_iff.mp h; rw [hpf] at this; cases this
          obtain ⟨hg1, hg2⟩ := hgf hf
          rw [hf] at htiles hsm_min
          refine ⟨hdim_eq, hpg0, hsink, hdoc, hg1, hg2, htiles, hsm_min, fun hbw => ?_⟩
          obtain ⟨hc32, _, hcf⟩ := htm_bw hbw
          exact ⟨hc32, hcf hf⟩
        · have ht : is_bwd = true := hisbwd_iff.mpr hpb
          obtain ⟨hg1, hg2⟩ := hgb ht
          rw [ht] at htiles hsm_min
          refine ⟨hdim_eq, hpg0, hsink, hdoc, hg1, hg2, htiles, hsm_min, fun hbw => ?_⟩
          obtain ⟨hc32, hcb, _⟩ := htm_bw hbw
          exact ⟨hc32, hcb ht⟩
      by_cases hst : req.requested_stages > 0#u32
      · simp only [hst, ↓reduceIte]
        have hst1 : 1 ≤ req.requested_stages.val := by scalar_tac
        step as ⟨r1, hr1⟩
        cases r1 with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok t =>
          rcases t with ⟨bq, bkv, res⟩
          simp only [attn_try_branch_ok, bind_ok]
          exact hmk req.requested_stages bq bkv res hst1 hst_max hr1
      · simp only [hst, ↓reduceIte]
        step as ⟨r1, hr1⟩
        cases r1 with
        | Ok t =>
          rcases t with ⟨bq, bkv, res⟩
          exact hmk 2#u32 bq bkv res (by decide) (by decide) hr1
        | Err _ =>
          step as ⟨r2, hr2⟩
          cases r2 with
          | Ok t =>
            rcases t with ⟨bq, bkv, res⟩
            exact hmk 1#u32 bq bkv res (by decide) (by decide) hr2
          | Err _ => simp only [WP.spec_ok]
  cases hk : req.kind
  · simp only [bind_ok]; exact hbody _ false hk.symm (by rw [hk]; simp)
  · simp only [bind_ok]; exact hbody _ true hk.symm (by rw [hk]; simp)
  · exact False.elim (by rcases hkind with h | h <;> rw [hk] at h <;> cases h)
  · exact False.elim (by rcases hkind with h | h <;> rw [hk] at h <;> cases h)
  · exact False.elim (by rcases hkind with h | h <;> rw [hk] at h <;> cases h)
  · exact False.elim (by rcases hkind with h | h <;> rw [hk] at h <;> cases h)

/-- `derive_attention_plan` never panics and certifies every GQA, paged-KV, split-KV, CUDA grid,
per-family tile legality, thread, layout-size SMEM lower/upper, TMEM, stage, and PDL invariant
in `AttentionPlanOk`. -/
theorem derive_attention_plan_sound
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.attention.plan.AttentionHardwareFacts) :
    codegen.attention.plan.derive_attention_plan req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.derive_attention_plan
  step as ⟨rc, hrc⟩
  cases rc with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok gqa =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hsq_pos, hhd_pos, hvd_pos, hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, hpdl_ok⟩ := hrc
    cases hkind : req.kind
    · exact plan_attention_prefill_spec req facts gqa (Or.inl hkind) hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_prefill_spec req facts gqa (Or.inr hkind) hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_decode_spec req facts gqa (Or.inl hkind) hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_decode_spec req facts gqa (Or.inr hkind) hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_qsa_spec req facts gqa (Or.inl hkind) hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_qsa_spec req facts gqa (Or.inr hkind) hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok

end Rime.Ptx
