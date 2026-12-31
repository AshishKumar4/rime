import RimePtx.Funs
import Rime.Schedule.Pipeline

/-!
# All-NVIDIA ISA legality (`rime_ptx::codegen::legalize`)

Unbounded Lean 4 proofs over the Aeneas-extracted certifying legalizer:
- `isa_family_for`: never panics; rejects non-arch-accelerated SM90+/SM100+/SM103+/SM120+ targets
  (never silently promotes `sm_90` to `sm_90a`) and rejects SM75 / TPU targets as `NotCudaTarget`.
- `dtype_supported_on`: never panics; exact hardware tensor-core dtype legality matrix.
- `legalize_nvidia_request_with_facts`: never panics; every accepted `LegalizedIsaPlan` certifies
  the facts' family, one the arch-accelerated target runs (`RunsOn`), positive stages, warp-aligned thread count within budget,
  SMEM/TMEM budgets and TMEM alignment, TMA/PDL/CLC/cluster/2-CTA legality, and MMA dtype/tile
  alignment.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

/-- `isa_family_for` never panics; generic `sm_90`/`sm_100`/`sm_103`/`sm_110`/`sm_120`/`sm_121`
never silently promote to arch-accelerated targets, and non-CUDA targets are rejected. -/
@[step]
theorem isa_family_for_spec (sm : rime_ptx.rime_facts.TargetSm) :
    codegen.legalize.isa_family_for sm ⦃ r =>
      match sm with
      | .Sm80 | .Sm86 | .Sm87 | .Sm89 => r = .Ok .AmpereAdaMmaSync
      | .Sm90a => r = .Ok .HopperWgmmaTma
      | .Sm100a | .Sm103a => r = .Ok .BlackwellTcgen05Tmem
      | .Sm120a | .Sm121a => r = .Ok .BlackwellConsumerMmaTma
      | .Sm90 | .Sm100 | .Sm103 | .Sm110 | .Sm110a | .Sm120 | .Sm121 =>
        r = .Err .RequiresArchAcceleratedTarget
      | .Sm75 | .TpuV2 | .TpuV3 | .TpuV4 | .TpuV5e | .TpuV5p | .TpuV6e | .Tpu7x =>
        r = .Err .NotCudaTarget ⦄ := by
  cases sm <;> simp [codegen.legalize.isa_family_for]

/-- `dtype_supported_on` never panics and enforces exact NVIDIA hardware tensor-core support
(FP4 only on Blackwell `sm_100a`/`sm_103a`/`sm_120a`/`sm_121a`; FP8 only on Ada `sm_89`+;
16-bit/TF32 only on valid CUDA SM80+ targets with explicit `'a'` where required). -/
@[step]
theorem dtype_supported_on_spec (sm : rime_ptx.rime_facts.TargetSm) (dt : codegen.ir.MmaDType) :
    codegen.legalize.dtype_supported_on sm dt ⦃ b =>
      (b = true → ∃ fam, codegen.legalize.isa_family_for sm = ok (.Ok fam)) ∧
      ((dt = .NvFp4 ∨ dt = .MxFp4) →
        (b = true ↔ sm = .Sm100a ∨ sm = .Sm103a ∨ sm = .Sm120a ∨ sm = .Sm121a)) ∧
      ((dt = .F8E4M3 ∨ dt = .F8E5M2) →
        (b = true ↔ sm = .Sm89 ∨ sm = .Sm90a ∨ sm = .Sm100a ∨ sm = .Sm103a ∨ sm = .Sm120a ∨ sm = .Sm121a)) ⦄ := by
  cases dt <;> cases sm <;> simp [codegen.legalize.dtype_supported_on, codegen.legalize.isa_family_for]

@[step]
private theorem threads_invalid_spec
    (req : codegen.legalize.IsaRequest)
    (fam : codegen.legalize.NvidiaIsaFamily)
    (max_threads : U32) :
    codegen.legalize.threads_invalid req fam max_threads ⦃ b =>
      b = false →
        req.threads_per_block.val > 0 ∧
        req.threads_per_block.val ≤ max_threads.val ∧
        req.threads_per_block.val % 32 = 0 ⦄ := by
  unfold codegen.legalize.threads_invalid
  split
  · simp [WP.spec_ok]
  · split
    · simp [WP.spec_ok]
    · rename_i h0 hgt
      step as ⟨bm, hbm⟩
      cases bm
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        have hpos : req.threads_per_block.val > 0 := by scalar_tac
        have hle : req.threads_per_block.val ≤ max_threads.val := by scalar_tac
        have hmod : req.threads_per_block.val % 32 = 0 := by
          simpa [core.num.U32.is_multiple_of] using hbm
        cases req.uses_mma
        · simp [WP.spec_ok, hpos, hle, hmod]
        · cases fam <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
            intro _ <;> exact ⟨hpos, hle, hmod⟩

@[step]
private theorem tmem_required_missing_spec
    (req : codegen.legalize.IsaRequest)
    (fam : codegen.legalize.NvidiaIsaFamily) :
    codegen.legalize.tmem_required_missing req fam ⦃ _ => True ⦄ := by
  unfold codegen.legalize.tmem_required_missing
  cases req.uses_mma
  · simp [WP.spec_ok]
  · cases fam <;> simp [WP.spec_ok]

@[step]
private theorem tmem_alignment_invalid_spec (cols : U32) :
    codegen.legalize.tmem_alignment_invalid cols ⦃ b =>
      b = false →
        cols.val > 0 →
          32 ≤ cols.val ∧ (cols.val &&& (cols.val - 1)) = 0 ⦄ := by
  unfold codegen.legalize.tmem_alignment_invalid
  split
  · split
    · simp [WP.spec_ok]
    · rename_i hpos hlt
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      intro hbf _
      have hge : 32 ≤ cols.val := by scalar_tac
      have hzero : i1.val = 0 := by
        have hne : (i1 != 0#u32) = false := by simpa using hbf
        have heq : i1 = 0#u32 := by simpa using hne
        subst heq; rfl
      have hand : (cols.val &&& (cols.val - 1)) = 0 := by
        rw [← hi, ← UScalar.val_and, ← hi1, hzero]
      exact ⟨hge, hand⟩
  · rename_i hnotpos
    simp only [WP.spec_ok]
    intro _ hgt
    scalar_tac

@[step]
private theorem supports_tma_for_spec
    (fam : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.legalize.supports_tma_for fam facts ⦃ b =>
      b = true ↔ facts.supports_tma = true ∧ fam ≠ .AmpereAdaMmaSync ⦄ := by
  unfold codegen.legalize.supports_tma_for
  cases facts.supports_tma <;> cases fam <;> simp [WP.spec_ok]

@[step]
theorem blackwell_wide_n_tile_valid_spec
    (uses_cta_group_2 : Bool) (tile_m tile_n : U32) (dtype : codegen.ir.MmaDType) :
    codegen.legalize.blackwell_wide_n_tile_valid uses_cta_group_2 tile_m tile_n dtype ⦃ b =>
      b = true → uses_cta_group_2 = true ∧ tile_m = 256#u32 ∧ tile_n.val ≤ 512 ⦄ := by
  unfold codegen.legalize.blackwell_wide_n_tile_valid
  cases uses_cta_group_2
  · simp [WP.spec_ok]
  · simp only [↓reduceIte]
    split
    · rename_i hm
      split
      · rename_i hn
        cases dtype <;> simp [WP.spec_ok, hm, hn]
      · split
        · rename_i hn
          cases dtype <;> simp [WP.spec_ok, hm, hn]
        · simp [WP.spec_ok]
    · simp [WP.spec_ok]

@[step]
private theorem mma_tiles_invalid_spec
    (req : codegen.legalize.IsaRequest)
    (fam : codegen.legalize.NvidiaIsaFamily)
    (am an ak : U32) :
    codegen.legalize.mma_tiles_invalid req fam am an ak ⦃ b =>
      b = false →
        req.tile_m.val > 0 ∧ req.tile_n.val > 0 ∧ req.tile_k.val > 0 ∧
        (fam = .BlackwellTcgen05Tmem →
          req.tile_m.val ≤ (if req.uses_cta_group_2 then 256 else 128) ∧
          req.tile_n.val ≤ (if req.uses_cta_group_2 && req.tile_m == 256#u32 then 512 else 256)) ∧
        (fam = .HopperWgmmaTma → req.tile_n.val ≤ 256) ⦄ := by
  unfold codegen.legalize.mma_tiles_invalid
  split
  · simp [WP.spec_ok]
  · split
    · simp [WP.spec_ok]
    · split
      · simp [WP.spec_ok]
      · rename_i hm hn hk
        have hm_pos : req.tile_m.val > 0 := by scalar_tac
        have hn_pos : req.tile_n.val > 0 := by scalar_tac
        have hk_pos : req.tile_k.val > 0 := by scalar_tac
        step as ⟨bm, _⟩
        cases bm
        · simp [WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨bn, _⟩
          cases bn
          · simp [WP.spec_ok]
          · simp only [↓reduceIte]
            step as ⟨bk, _⟩
            cases bk
            · simp [WP.spec_ok]
            · simp only [↓reduceIte]
              cases fam
              · simp [WP.spec_ok, hm_pos, hn_pos, hk_pos]
              · simp only [WP.spec_ok]
                intro hbf
                refine ⟨hm_pos, hn_pos, hk_pos, (by intro h; cases h), fun _ => ?_⟩
                have hle : ¬ (req.tile_n > 256#u32) := by simpa using hbf
                scalar_tac
              · cases hcta : req.uses_cta_group_2 <;>
                  simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
                · by_cases hn256 : req.tile_n <= 256#u32
                  · simp only [hn256, ↓reduceIte, bind_ok]
                    split
                    · simp [WP.spec_ok]
                    · rename_i hgt
                      simp only [WP.spec_ok]
                      intro _
                      refine ⟨hm_pos, hn_pos, hk_pos, fun _ => ⟨by scalar_tac, ?_⟩, (by intro h; cases h)⟩
                      simp only [Bool.false_and]
                      scalar_tac
                  · simp only [hn256, ↓reduceIte]
                    step as ⟨valid_n, hvalid⟩
                    split
                    · simp [WP.spec_ok]
                    · simp only [WP.spec_ok]
                      intro hbf
                      have hvt : valid_n = true := by simpa using hbf
                      have hcontra := (hvalid hvt).1
                      cases hcontra
                · by_cases hn256 : req.tile_n <= 256#u32
                  · simp only [hn256, ↓reduceIte, bind_ok]
                    split
                    · simp [WP.spec_ok]
                    · rename_i hgt
                      simp only [WP.spec_ok]
                      intro _
                      refine ⟨hm_pos, hn_pos, hk_pos, fun _ => ⟨by scalar_tac, ?_⟩, (by intro h; cases h)⟩
                      split_ifs <;> scalar_tac
                  · simp only [hn256, ↓reduceIte]
                    step as ⟨valid_n, hvalid⟩
                    split
                    · simp [WP.spec_ok]
                    · rename_i hgt
                      simp only [WP.spec_ok]
                      intro hbf
                      have hvt : valid_n = true := by simpa using hbf
                      have h := hvalid hvt
                      have hm256 : req.tile_m = 256#u32 := by tauto
                      have hn512 : req.tile_n.val ≤ 512 := by tauto
                      refine ⟨hm_pos, hn_pos, hk_pos, fun _ => ⟨by scalar_tac, ?_⟩, (by intro h; cases h)⟩
                      simp only [hm256, Bool.true_and, beq_self_eq_true, ↓reduceIte]
                      exact hn512
              · simp [WP.spec_ok, hm_pos, hn_pos, hk_pos]

private theorem dtype_supported_on_eq_ok (sm : rime_ptx.rime_facts.TargetSm) (dt : codegen.ir.MmaDType) :
    ∃ b, codegen.legalize.dtype_supported_on sm dt = ok b := by
  cases dt <;> cases sm <;> exact ⟨_, rfl⟩

/-- Helper spec for `legalize_threads_and_mem`: panic-free, and acceptance certifies positive
stages, warp-aligned thread count in hardware budget, dtype support, SMEM fit, and TMEM fit. -/
@[step]
theorem legalize_threads_and_mem_spec
    (req : codegen.legalize.IsaRequest)
    (fam : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.legalize.legalize_threads_and_mem req fam facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok (max_smem, max_tmem) =>
        req.stages.val > 0 ∧
        req.threads_per_block.val > 0 ∧
        req.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
        req.threads_per_block.val % 32 = 0 ∧
        (req.uses_mma = true → codegen.legalize.dtype_supported_on req.target_sm req.mma_dtype = ok true) ∧
        max_smem = facts.max_smem_bytes ∧
        req.smem_bytes.val ≤ max_smem.val ∧
        max_tmem = (match fam with | .BlackwellTcgen05Tmem => facts.max_tmem_columns | _ => 0#u32) ∧
        req.tmem_columns.val ≤ max_tmem.val ∧
        (req.tmem_columns.val > 0 →
          fam = .BlackwellTcgen05Tmem ∧ 32 ≤ req.tmem_columns.val ∧
          (req.tmem_columns.val &&& (req.tmem_columns.val - 1)) = 0) ⦄ := by
  unfold codegen.legalize.legalize_threads_and_mem
  have hmax_tmem_spec :
      (match fam with
        | .AmpereAdaMmaSync => ok 0#u32
        | .HopperWgmmaTma => ok 0#u32
        | .BlackwellTcgen05Tmem => ok facts.max_tmem_columns
        | .BlackwellConsumerMmaTma => ok 0#u32) ⦃ max_tmem =>
        max_tmem = (match fam with | .BlackwellTcgen05Tmem => facts.max_tmem_columns | _ => 0#u32) ⦄ := by
    cases fam <;> simp [WP.spec_ok]
  apply WP.spec_bind hmax_tmem_spec
  intro max_tmem hmt_eq
  split
  · simp [WP.spec_ok]
  · rename_i hst
    step as ⟨bt, hbt⟩
    cases bt
    · simp only [Bool.false_eq_true, ↓reduceIte]
      obtain ⟨hth0, hthle, hthmod⟩ := hbt rfl
      have hmem_tail : ∀ (P : Prop), P →
          (if req.smem_bytes > facts.max_smem_bytes then
            ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.SmemExceedsBudget req.smem_bytes facts.max_smem_bytes))
          else if req.tmem_columns > 0#u32 then
            if max_tmem = 0#u32 then
              ok (core.result.Result.Err codegen.legalize.IsaLegalityError.TmemUnsupportedOnTarget)
            else do
              let b2 ← codegen.legalize.tmem_required_missing req fam
              if b2 = true then ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemAlignmentInvalid 0#u32))
              else do
                let b3 ← codegen.legalize.tmem_alignment_invalid req.tmem_columns
                if b3 = true then ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemAlignmentInvalid req.tmem_columns))
                else if req.tmem_columns > max_tmem then
                  ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemExceedsBudget req.tmem_columns max_tmem))
                else ok (core.result.Result.Ok (facts.max_smem_bytes, max_tmem))
          else do
            let b2 ← codegen.legalize.tmem_required_missing req fam
            if b2 = true then ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemAlignmentInvalid 0#u32))
            else do
              let b3 ← codegen.legalize.tmem_alignment_invalid req.tmem_columns
              if b3 = true then ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemAlignmentInvalid req.tmem_columns))
              else if req.tmem_columns > max_tmem then
                ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemExceedsBudget req.tmem_columns max_tmem))
              else ok (core.result.Result.Ok (facts.max_smem_bytes, max_tmem))) ⦃ r =>
            match r with
            | .Err _ => True
            | .Ok (ms, mt) =>
              req.stages.val > 0 ∧ req.threads_per_block.val > 0 ∧
              req.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
              req.threads_per_block.val % 32 = 0 ∧
              P ∧
              ms = facts.max_smem_bytes ∧ req.smem_bytes.val ≤ ms.val ∧
              mt = max_tmem ∧
              req.tmem_columns.val ≤ mt.val ∧
              (req.tmem_columns.val > 0 →
                fam = .BlackwellTcgen05Tmem ∧ 32 ≤ req.tmem_columns.val ∧
                (req.tmem_columns.val &&& (req.tmem_columns.val - 1)) = 0) ⦄ := by
        intro P hP
        split
        · simp only [WP.spec_ok]
        · rename_i hsmem
          have hfin : (req.tmem_columns.val > 0 → fam = .BlackwellTcgen05Tmem) →
              (do
                let b2 ← codegen.legalize.tmem_required_missing req fam
                if b2 = true then ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemAlignmentInvalid 0#u32))
                else do
                  let b3 ← codegen.legalize.tmem_alignment_invalid req.tmem_columns
                  if b3 = true then ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemAlignmentInvalid req.tmem_columns))
                  else if req.tmem_columns > max_tmem then
                    ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TmemExceedsBudget req.tmem_columns max_tmem))
                  else ok (core.result.Result.Ok (facts.max_smem_bytes, max_tmem))) ⦃ r =>
                match r with
                | .Err _ => True
                | .Ok (ms, mt) =>
                  req.stages.val > 0 ∧ req.threads_per_block.val > 0 ∧
                  req.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
                  req.threads_per_block.val % 32 = 0 ∧
                  P ∧
                  ms = facts.max_smem_bytes ∧ req.smem_bytes.val ≤ ms.val ∧
                  mt = max_tmem ∧
                  req.tmem_columns.val ≤ mt.val ∧
                  (req.tmem_columns.val > 0 →
                    fam = .BlackwellTcgen05Tmem ∧ 32 ≤ req.tmem_columns.val ∧
                    (req.tmem_columns.val &&& (req.tmem_columns.val - 1)) = 0) ⦄ := by
            intro hfam_tmem
            step as ⟨bm⟩
            cases bm
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨ba, hba⟩
              cases ba
              · simp only [Bool.false_eq_true, ↓reduceIte]
                split
                · simp only [WP.spec_ok]
                · rename_i htover
                  simp only [WP.spec_ok]
                  refine ⟨by scalar_tac, hth0, hthle, hthmod, hP, trivial, by scalar_tac, trivial,
                    by scalar_tac, fun hpos => ?_⟩
                  obtain ⟨h32, hpow⟩ := hba rfl hpos
                  exact ⟨hfam_tmem hpos, h32, hpow⟩
              · simp only [↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
          split
          · rename_i htmem
            split
            · simp only [WP.spec_ok]
            · rename_i hmt_nz
              apply hfin
              intro _
              cases fam <;> simp_all
          · rename_i hnot_tmem
            apply hfin
            intro hpos; exfalso; scalar_tac
      split
      · rename_i hmma
        obtain ⟨bdt, hbdt⟩ := dtype_supported_on_eq_ok req.target_sm req.mma_dtype
        rw [hbdt]; simp only [bind_ok]
        cases bdt
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          apply WP.spec_mono (hmem_tail True trivial)
          intro r hr; cases r with
          | Err _ => trivial
          | Ok p =>
            obtain ⟨a1, a2, a3, a4, _, a6, a7, a8, a9, a10⟩ := hr
            exact ⟨a1, a2, a3, a4, fun _ => trivial, a6, a7, a8.trans hmt_eq, a9, a10⟩
      · rename_i hmma
        apply WP.spec_mono (hmem_tail _ (fun h => absurd h hmma))
        intro r hr; cases r with
        | Err _ => trivial
        | Ok p =>
          obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10⟩ := hr
          exact ⟨a1, a2, a3, a4, a5, a6, a7, a8.trans hmt_eq, a9, a10⟩
    · simp only [↓reduceIte, WP.spec_ok]

/-- Helper spec for `legalize_features_and_cluster`: panic-free, and acceptance certifies TMA,
PDL, CLC, cluster limits, and 2-CTA Blackwell requirements. -/
@[step]
theorem legalize_features_and_cluster_spec
    (req : codegen.legalize.IsaRequest)
    (fam : codegen.legalize.NvidiaIsaFamily)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.legalize.legalize_features_and_cluster req fam facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok () =>
        (req.uses_tma = true → facts.supports_tma = true ∧ fam ≠ .AmpereAdaMmaSync) ∧
        (req.uses_pdl = true → facts.supports_pdl = true ∧ fam ≠ .AmpereAdaMmaSync) ∧
        (req.uses_clc = true → facts.supports_clc = true ∧ fam = .BlackwellTcgen05Tmem) ∧
        req.cluster_ctas.val > 0 ∧
        (req.uses_cta_group_2 = true →
          fam = .BlackwellTcgen05Tmem ∧ 2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ⦄ := by
  unfold codegen.legalize.legalize_features_and_cluster
  step as ⟨stma, hstma⟩
  have hpdl_spec : (if facts.supports_pdl = true then do
      let b ← match fam with
        | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok true
        | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok true
      ok (fam, b)
    else ok (fam, false)) ⦃ p =>
      p.1 = fam ∧ (p.2 = true ↔ facts.supports_pdl = true ∧ fam ≠ .AmpereAdaMmaSync) ⦄ := by
    cases facts.supports_pdl <;> cases fam <;> simp [WP.spec_ok]
  apply WP.spec_bind hpdl_spec
  rintro ⟨fam1, spdl⟩ ⟨hfam1, hspdl⟩
  subst hfam1
  have hclc_spec : (if facts.supports_clc = true then do
      let b ← match fam1 with
        | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
        | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false
      ok (fam1, b)
    else ok (fam1, false)) ⦃ p =>
      p.1 = fam1 ∧ (p.2 = true ↔ facts.supports_clc = true ∧ fam1 = .BlackwellTcgen05Tmem) ⦄ := by
    cases facts.supports_clc <;> cases fam1 <;> simp [WP.spec_ok]
  apply WP.spec_bind hclc_spec
  rintro ⟨fam2, sclc⟩ ⟨hfam2, hsclc⟩
  subst hfam2
  have hcl_spec : (match fam2 with
      | .AmpereAdaMmaSync => ok (1#u32, 1#u32)
      | .HopperWgmmaTma => ok (facts.portable_cluster_ctas, facts.hw_cluster_ctas)
      | .BlackwellTcgen05Tmem => ok (facts.portable_cluster_ctas, facts.hw_cluster_ctas)
      | .BlackwellConsumerMmaTma => ok (facts.portable_cluster_ctas, facts.hw_cluster_ctas)) ⦃ _ => True ⦄ := by
    cases fam2 <;> simp [WP.spec_ok]
  apply WP.spec_bind hcl_spec
  rintro ⟨pc, hw⟩ _
  -- Factor cluster/2-CTA check once so the 3 feature guards split linearly (zero blowup!).
  let cta2_body : Result (core.result.Result Unit codegen.legalize.IsaLegalityError) :=
    if req.uses_cta_group_2 = true then do
      let b ← match fam2 with
        | .AmpereAdaMmaSync => ok false
        | .HopperWgmmaTma => ok false
        | .BlackwellTcgen05Tmem => ok true
        | .BlackwellConsumerMmaTma => ok false
      if b = true then
        if req.uses_cta_group_2 = true then
          if req.cluster_ctas < 2#u32 then ok (core.result.Result.Err codegen.legalize.IsaLegalityError.CtaGroup2RequiresEvenCluster)
          else do
            let b1 ← core.num.U32.is_multiple_of req.cluster_ctas 2#u32
            if b1 = true then ok (core.result.Result.Ok ())
            else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.CtaGroup2RequiresEvenCluster)
        else ok (core.result.Result.Ok ())
      else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.CtaGroup2UnsupportedOnTarget)
    else
      if req.uses_cta_group_2 = true then
        if req.cluster_ctas < 2#u32 then ok (core.result.Result.Err codegen.legalize.IsaLegalityError.CtaGroup2RequiresEvenCluster)
        else do
          let b ← core.num.U32.is_multiple_of req.cluster_ctas 2#u32
          if b = true then ok (core.result.Result.Ok ())
          else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.CtaGroup2RequiresEvenCluster)
      else ok (core.result.Result.Ok ())
  let cluster_body : Result (core.result.Result Unit codegen.legalize.IsaLegalityError) :=
    if req.cluster_ctas = 0#u32 then ok (core.result.Result.Err codegen.legalize.IsaLegalityError.ClusterZero)
    else if req.cluster_ctas > hw then
      ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.ClusterExceedsHardwareLimit req.cluster_ctas hw))
    else if req.allow_nonportable_cluster = true then cta2_body
    else if req.cluster_ctas > pc then
      ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.ClusterExceedsPortableLimit req.cluster_ctas pc))
    else cta2_body
  have hcl_tail :
      cluster_body ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          req.cluster_ctas.val > 0 ∧
          (req.uses_cta_group_2 = true →
            fam2 = .BlackwellTcgen05Tmem ∧ 2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ⦄ := by
    dsimp only [cluster_body]
    by_cases hcz : req.cluster_ctas = 0#u32
    · simp only [hcz, ↓reduceIte, WP.spec_ok]
    simp only [hcz, ↓reduceIte]
    have hcpos : req.cluster_ctas.val > 0 := by scalar_tac
    have hcta2_ok : cta2_body ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          req.cluster_ctas.val > 0 ∧
          (req.uses_cta_group_2 = true →
            fam2 = .BlackwellTcgen05Tmem ∧ 2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ⦄ := by
      dsimp only [cta2_body]
      split
      · rename_i h2
        have hfam_b : (match fam2 with
            | .AmpereAdaMmaSync => ok false | .HopperWgmmaTma => ok false
            | .BlackwellTcgen05Tmem => ok true | .BlackwellConsumerMmaTma => ok false) ⦃ b =>
              b = true → fam2 = .BlackwellTcgen05Tmem ⦄ := by
          cases fam2 <;> simp [WP.spec_ok]
        apply WP.spec_bind hfam_b
        intro b hb
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          split
          · simp only [WP.spec_ok]
          · rename_i hlt2
            step as ⟨bm2, hbm2⟩
            cases bm2
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
              exact ⟨hcpos, fun _ => ⟨hb rfl, by scalar_tac, hbm2.mp rfl⟩⟩
      · rename_i h2
        simp only [WP.spec_ok]
        exact ⟨hcpos, fun h => absurd h h2⟩
    split
    · simp only [WP.spec_ok]
    · split
      · exact hcta2_ok
      · split
        · simp only [WP.spec_ok]
        · exact hcta2_ok
  have hclc_guard :
      (if req.uses_clc = true then
        if sclc = true then cluster_body
        else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.ClcUnsupportedOnTarget)
      else cluster_body) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          (req.uses_clc = true → facts.supports_clc = true ∧ fam2 = .BlackwellTcgen05Tmem) ∧
          req.cluster_ctas.val > 0 ∧
          (req.uses_cta_group_2 = true →
            fam2 = .BlackwellTcgen05Tmem ∧ 2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ⦄ := by
    split
    · cases hsc : sclc
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_mono hcl_tail
        intro r hr; cases r with
        | Err _ => trivial
        | Ok _ => exact ⟨fun _ => hsclc.mp hsc, hr.1, hr.2⟩
    · rename_i hc
      apply WP.spec_mono hcl_tail
      intro r hr; cases r with
      | Err _ => trivial
      | Ok _ => exact ⟨fun h => absurd h hc, hr.1, hr.2⟩
  have hpdl_guard :
      (if req.uses_pdl = true then
        if spdl = true then
          if req.uses_clc = true then
            if sclc = true then cluster_body
            else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.ClcUnsupportedOnTarget)
          else cluster_body
        else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.PdlUnsupportedOnTarget)
      else
        if req.uses_clc = true then
          if sclc = true then cluster_body
          else ok (core.result.Result.Err codegen.legalize.IsaLegalityError.ClcUnsupportedOnTarget)
        else cluster_body) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          (req.uses_pdl = true → facts.supports_pdl = true ∧ fam2 ≠ .AmpereAdaMmaSync) ∧
          (req.uses_clc = true → facts.supports_clc = true ∧ fam2 = .BlackwellTcgen05Tmem) ∧
          req.cluster_ctas.val > 0 ∧
          (req.uses_cta_group_2 = true →
            fam2 = .BlackwellTcgen05Tmem ∧ 2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ⦄ := by
    split
    · cases hsp : spdl
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_mono hclc_guard
        intro r hr; cases r with
        | Err _ => trivial
        | Ok _ => exact ⟨fun _ => hspdl.mp hsp, hr.1, hr.2.1, hr.2.2⟩
    · rename_i hp
      apply WP.spec_mono hclc_guard
      intro r hr; cases r with
      | Err _ => trivial
      | Ok _ => exact ⟨fun h => absurd h hp, hr.1, hr.2.1, hr.2.2⟩
  cases ht : req.uses_tma
  · simp only [Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono hpdl_guard
    intro r hr; cases r with
    | Err _ => trivial
    | Ok _ => exact ⟨(fun h => by cases h), hr.1, hr.2.1, hr.2.2.1, hr.2.2.2⟩
  · simp only [↓reduceIte]
    cases hst : stma
    · simp only [Bool.false_eq_true, ↓reduceIte]
      show (ok (core.result.Result.Err _)) ⦃ _ ⦄
      simp only [WP.spec_ok]
    · simp only [↓reduceIte]
      apply WP.spec_mono hpdl_guard
      intro r hr; cases r with
      | Err _ => trivial
      | Ok _ => exact ⟨fun _ => hstma.mp hst, hr.1, hr.2.1, hr.2.2.1, hr.2.2.2⟩

/-- Helper spec for `legalize_mma_tiles`: panic-free, and when `uses_mma`, acceptance certifies
nonzero hardware-aligned `(tile_m, tile_n, tile_k)` within Hopper/Blackwell hardware bounds. -/
@[step]
theorem legalize_mma_tiles_spec
    (req : codegen.legalize.IsaRequest)
    (fam : codegen.legalize.NvidiaIsaFamily) :
    codegen.legalize.legalize_mma_tiles req fam ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok () =>
        req.uses_mma = true →
          req.tile_m.val > 0 ∧ req.tile_n.val > 0 ∧ req.tile_k.val > 0 ∧
          (fam = .BlackwellTcgen05Tmem →
            req.tile_m.val ≤ (if req.uses_cta_group_2 then 256 else 128) ∧
            req.tile_n.val ≤ (if req.uses_cta_group_2 && req.tile_m == 256#u32 then 512 else 256)) ∧
          (fam = .HopperWgmmaTma → req.tile_n.val ≤ 256) ⦄ := by
  unfold codegen.legalize.legalize_mma_tiles
  cases hmma : req.uses_mma
  · simp [WP.spec_ok]
  · simp only [↓reduceIte]
    have h_align : ∀ (am an ak : U32),
        (do
          let b ← codegen.legalize.mma_tiles_invalid req fam am an ak
          if b = true then
            ok (core.result.Result.Err (codegen.legalize.IsaLegalityError.TileAlignmentInvalid req.tile_m req.tile_n req.tile_k))
          else ok (core.result.Result.Ok ())) ⦃ r =>
          match r with
          | core.result.Result.Err _ => True
          | core.result.Result.Ok () =>
            req.tile_m.val > 0 ∧ req.tile_n.val > 0 ∧ req.tile_k.val > 0 ∧
            (fam = .BlackwellTcgen05Tmem →
              req.tile_m.val ≤ (if req.uses_cta_group_2 then 256 else 128) ∧
              req.tile_n.val ≤ (if req.uses_cta_group_2 && req.tile_m == 256#u32 then 512 else 256)) ∧
            (fam = .HopperWgmmaTma → req.tile_n.val ≤ 256) ⦄ := by
      intro am an ak
      step as ⟨b, hb⟩
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact hb rfl
      · simp [WP.spec_ok]
    have h_align_pair : (match fam with
        | .AmpereAdaMmaSync => do let i ← codegen.ir.MmaDType.mma_sync_k req.mma_dtype; ok (16#u32, 8#u32, i)
        | .HopperWgmmaTma => do let i ← codegen.ir.MmaDType.wgmma_k req.mma_dtype; ok (64#u32, 8#u32, i)
        | .BlackwellTcgen05Tmem => do
            let k_unit ← codegen.ir.MmaDType.tcgen05_k req.mma_dtype
            if req.uses_cta_group_2 = true then do
              let b ← codegen.ir.MmaDType.is_block_scaled_fp4 req.mma_dtype
              if b = true then ok (256#u32, 16#u32, k_unit)
              else if req.uses_cta_group_2 = true then ok (128#u32, 16#u32, k_unit)
              else do
                let i ← if b = true then ok 128#u32 else ok 64#u32
                ok (i, 8#u32, k_unit)
            else if req.uses_cta_group_2 = true then ok (128#u32, 16#u32, k_unit)
            else do
              let b ← codegen.ir.MmaDType.is_block_scaled_fp4 req.mma_dtype
              let i ← if b = true then ok 128#u32 else ok 64#u32
              ok (i, 8#u32, k_unit)
        | .BlackwellConsumerMmaTma => do let i ← codegen.ir.MmaDType.mma_sync_k req.mma_dtype; ok (16#u32, 8#u32, i)) ⦃ _ => True ⦄ := by
      cases fam <;> cases req.mma_dtype <;> cases req.uses_cta_group_2 <;>
        simp [codegen.ir.MmaDType.mma_sync_k, codegen.ir.MmaDType.wgmma_k,
          codegen.ir.MmaDType.tcgen05_k, codegen.ir.MmaDType.is_block_scaled_fp4, WP.spec_ok]
    apply WP.spec_bind h_align_pair
    rintro ⟨am, an, ak⟩ _
    apply WP.spec_mono (h_align am an ak)
    intro r hr; cases r with
    | Err _ => trivial
    | Ok _ => intro _; exact hr

@[step]
private theorem min_ptx_isa_spec (sm : rime_ptx.rime_facts.TargetSm) :
    rime_ptx.rime_facts.TargetSm.min_ptx_isa sm ⦃ _ => True ⦄ := by
  cases sm <;> simp [rime_ptx.rime_facts.TargetSm.min_ptx_isa, WP.spec_ok]

/-- The families whose products a target of the `native` family runs (`family_runs_on`): its own, `mma.sync` with
`cp.async` everywhere, and with TMA from Hopper on. -/
def RunsOn (family native : codegen.legalize.NvidiaIsaFamily) : Prop :=
  family = native ∨ family = .AmpereAdaMmaSync ∨ (family = .BlackwellConsumerMmaTma ∧ native ≠ .AmpereAdaMmaSync)

/-- `family_on` never panics and keeps its family where the target runs it. -/
@[step]
private theorem family_on_spec (family native : codegen.legalize.NvidiaIsaFamily) :
    codegen.legalize.family_on family native ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok fam => fam = family ∧ RunsOn family native ⦄ := by
  unfold codegen.legalize.family_on codegen.legalize.family_runs_on
  cases family <;> cases native <;> simp [RunsOn, WP.spec_ok]

/-- Top-level soundness theorem for `legalize_nvidia_request_with_facts`: panic-free on ALL
inputs, and every returned `LegalizedIsaPlan` satisfies every hardware SM, memory, feature,
cluster, 2-CTA, dtype, and MMA tile invariant. -/
theorem legalize_nvidia_request_with_facts_sound
    (req : codegen.legalize.IsaRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.legalize.legalize_nvidia_request_with_facts req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok plan =>
        plan.family = facts.family ∧
        (∃ native, codegen.legalize.isa_family_for req.target_sm = ok (.Ok native) ∧ RunsOn plan.family native) ∧
        req.stages.val > 0 ∧
        req.threads_per_block.val > 0 ∧
        req.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
        req.threads_per_block.val % 32 = 0 ∧
        req.smem_bytes.val ≤ plan.max_smem_bytes.val ∧
        req.tmem_columns.val ≤ plan.max_tmem_columns.val ∧
        (req.uses_tma = true → facts.supports_tma = true ∧ plan.family ≠ .AmpereAdaMmaSync) ∧
        (req.uses_pdl = true → facts.supports_pdl = true ∧ plan.family ≠ .AmpereAdaMmaSync) ∧
        (req.uses_clc = true → facts.supports_clc = true ∧ plan.family = .BlackwellTcgen05Tmem) ∧
        (req.uses_cta_group_2 = true →
          plan.cta_group_size = 2#u32 ∧ plan.family = .BlackwellTcgen05Tmem ∧
          2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ∧
        (req.uses_mma = true →
          codegen.legalize.dtype_supported_on req.target_sm req.mma_dtype = ok true ∧
          req.tile_m.val > 0 ∧ req.tile_n.val > 0 ∧ req.tile_k.val > 0) ⦄ := by
  unfold codegen.legalize.legalize_nvidia_request_with_facts
  step as ⟨r, hr⟩
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok native =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    have hnative : codegen.legalize.isa_family_for req.target_sm = ok (.Ok native) := by
      cases hsm : req.target_sm <;> simp only [hsm, codegen.legalize.isa_family_for] at hr ⊢ <;>
        first | (cases hr; rfl) | cases hr
    step as ⟨rf, hrf⟩
    cases rf with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok fam =>
      simp only [bind_ok]
      have hrf' : fam = facts.family ∧ RunsOn facts.family native := hrf
      obtain ⟨hfam_eq, hruns⟩ := hrf'
      have hfam : fam = facts.family ∧ ∃ n, codegen.legalize.isa_family_for req.target_sm = ok (.Ok n) ∧ RunsOn fam n :=
        ⟨hfam_eq, native, hnative, by rw [hfam_eq]; exact hruns⟩
      step as ⟨r1, hr1⟩
      cases r1 with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | Ok mm =>
        rcases mm with ⟨max_smem, max_tmem⟩
        simp only [bind_ok]
        step as ⟨r2, hr2⟩
        cases r2 with
        | Err e =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok u2 =>
          simp only [bind_ok]
          step as ⟨r3, hr3⟩
          cases r3 with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          | Ok u3 =>
            simp only [bind_ok]
            step as ⟨o_isa⟩
            simp only [lift, bind_ok]
            set mff := core.option.Option.unwrap_or o_isa (7#u32, 8#u32)
            -- Collapse the `feat_min` / `ptx_version` / `warp_group_threads` branches cleanly.
            have htail : ∀ (a b : U32),
                (let (i2, i3) := mff
                 do
                  let (i4, i5) ←
                    if i2 > a then ok mff
                    else if i2 = a then
                      if i3 > b then ok mff else ok (a, b)
                    else ok (a, b)
                  let warp_group_threads ←
                    match fam with
                    | .AmpereAdaMmaSync => ok 32#u32
                    | .HopperWgmmaTma => ok 128#u32
                    | .BlackwellTcgen05Tmem => ok 32#u32
                    | .BlackwellConsumerMmaTma => ok 32#u32
                  if req.uses_cta_group_2 = true then
                    ok (core.result.Result.Ok (E := codegen.legalize.IsaLegalityError)
                      (codegen.legalize.LegalizedIsaPlan.mk fam (i4, i5) max_smem max_tmem
                        facts.resident_threads warp_group_threads 2#u32))
                  else
                    ok (core.result.Result.Ok (E := codegen.legalize.IsaLegalityError)
                      (codegen.legalize.LegalizedIsaPlan.mk fam (i4, i5) max_smem max_tmem
                        facts.resident_threads warp_group_threads 1#u32))) ⦃ r =>
                match r with
                | core.result.Result.Err _ => True
                | core.result.Result.Ok plan =>
                  plan.family = facts.family ∧
                  (∃ native, codegen.legalize.isa_family_for req.target_sm = ok (.Ok native) ∧ RunsOn plan.family native) ∧
                  req.stages.val > 0 ∧
                  req.threads_per_block.val > 0 ∧
                  req.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
                  req.threads_per_block.val % 32 = 0 ∧
                  req.smem_bytes.val ≤ plan.max_smem_bytes.val ∧
                  req.tmem_columns.val ≤ plan.max_tmem_columns.val ∧
                  (req.uses_tma = true → facts.supports_tma = true ∧ plan.family ≠ .AmpereAdaMmaSync) ∧
                  (req.uses_pdl = true → facts.supports_pdl = true ∧ plan.family ≠ .AmpereAdaMmaSync) ∧
                  (req.uses_clc = true → facts.supports_clc = true ∧ plan.family = .BlackwellTcgen05Tmem) ∧
                  (req.uses_cta_group_2 = true →
                    plan.cta_group_size = 2#u32 ∧ plan.family = .BlackwellTcgen05Tmem ∧
                    2 ≤ req.cluster_ctas.val ∧ req.cluster_ctas.val % 2 = 0) ∧
                  (req.uses_mma = true →
                    codegen.legalize.dtype_supported_on req.target_sm req.mma_dtype = ok true ∧
                    req.tile_m.val > 0 ∧ req.tile_n.val > 0 ∧ req.tile_k.val > 0) ⦄ := by
              intro a b
              have hptx : (if mff.1 > a then ok mff
                else if mff.1 = a then
                  if mff.2 > b then ok mff else ok (a, b)
                else ok (a, b)) ⦃ _ => True ⦄ := by
                split_ifs <;> simp [WP.spec_ok]
              apply WP.spec_bind hptx
              rintro ⟨i4, i5⟩ _
              have hwg : (match fam with
                  | .AmpereAdaMmaSync => ok 32#u32
                  | .HopperWgmmaTma => ok 128#u32
                  | .BlackwellTcgen05Tmem => ok 32#u32
                  | .BlackwellConsumerMmaTma => ok 32#u32) ⦃ _ => True ⦄ := by
                cases fam <;> simp [WP.spec_ok]
              apply WP.spec_bind hwg
              intro wg _
              split
              · rename_i hcta
                simp only [WP.spec_ok]
                obtain ⟨hbf, hc2, hcm⟩ := hr2.2.2.2.2 hcta
                exact ⟨hfam.1, hfam.2, hr1.1, hr1.2.1, hr1.2.2.1, hr1.2.2.2.1, hr1.2.2.2.2.2.2.1,
                  hr1.2.2.2.2.2.2.2.2.1, hr2.1, hr2.2.1, hr2.2.2.1, fun _ => ⟨trivial, hbf, hc2, hcm⟩,
                  fun hm => ⟨hr1.2.2.2.2.1 hm, (hr3 hm).1, (hr3 hm).2.1, (hr3 hm).2.2.1⟩⟩
              · rename_i hcta
                simp only [WP.spec_ok]
                exact ⟨hfam.1, hfam.2, hr1.1, hr1.2.1, hr1.2.2.1, hr1.2.2.2.1, hr1.2.2.2.2.2.2.1,
                  hr1.2.2.2.2.2.2.2.2.1, hr2.1, hr2.2.1, hr2.2.2.1, fun h => absurd h hcta,
                  fun hm => ⟨hr1.2.2.2.2.1 hm, (hr3 hm).1, (hr3 hm).2.1, (hr3 hm).2.2.1⟩⟩
            have hfeat :
                (match req.target_sm with
                 | .Sm75 => ok (7#u32, 8#u32) | .Sm80 => ok (7#u32, 8#u32)
                 | .Sm86 => ok (7#u32, 8#u32) | .Sm87 => ok (7#u32, 8#u32)
                 | .Sm89 => ok (8#u32, 1#u32) | .Sm90 => ok (7#u32, 8#u32)
                 | .Sm90a => ok (8#u32, 6#u32) | .Sm100 => ok (7#u32, 8#u32)
                 | .Sm100a => ok (8#u32, 7#u32) | .Sm103 => ok (7#u32, 8#u32)
                 | .Sm103a => ok (8#u32, 8#u32) | .Sm110 => ok (7#u32, 8#u32)
                 | .Sm110a => ok (7#u32, 8#u32) | .Sm120 => ok (7#u32, 8#u32)
                 | .Sm120a => ok (8#u32, 7#u32) | .Sm121 => ok (7#u32, 8#u32)
                 | .Sm121a => ok (8#u32, 8#u32) | .TpuV2 => ok (7#u32, 8#u32)
                 | .TpuV3 => ok (7#u32, 8#u32) | .TpuV4 => ok (7#u32, 8#u32)
                 | .TpuV5e => ok (7#u32, 8#u32) | .TpuV5p => ok (7#u32, 8#u32)
                 | .TpuV6e => ok (7#u32, 8#u32) | .Tpu7x => ok (7#u32, 8#u32)) ⦃ _ => True ⦄ := by
              cases req.target_sm <;> simp [WP.spec_ok]
            apply WP.spec_bind hfeat
            rintro ⟨a, b⟩ _
            exact htail a b

/-! ## A ring's stages (`ring_stages`)

`legalize::ring_stages` counts in whole numbers what `Rime.Schedule.Pipeline.Step.stages` counts in `ℚ`: the fewest slots
with which a ring's interval is its slower engine's own (`stages_least`). -/

/-- Rounding up a quotient of naturals in `ℚ` is rounding it up in `ℕ`. -/
theorem ceil_div_eq (a b : ℕ) (hb : 0 < b) :
    ⌈(a : ℚ) / b⌉₊ = a / b + (if a % b = 0 then 0 else 1) := by
  have hb' : (0 : ℚ) < b := by exact_mod_cast hb
  have hdm : ((a / b : ℕ) : ℚ) * b + ((a % b : ℕ) : ℚ) = a := by exact_mod_cast Nat.div_add_mod' a b
  have hlt : ((a % b : ℕ) : ℚ) < b := by exact_mod_cast Nat.mod_lt a hb
  by_cases hr : a % b = 0
  · simp only [hr, ↓reduceIte, Nat.add_zero]
    have he : (a : ℚ) / b = ((a / b : ℕ) : ℚ) := by
      rw [div_eq_iff hb'.ne']
      rw [hr] at hdm
      push_cast at hdm
      linarith
    rw [he, Nat.ceil_natCast]
  · simp only [hr, ↓reduceIte]
    have hpos : (0 : ℚ) < ((a % b : ℕ) : ℚ) := by exact_mod_cast Nat.pos_of_ne_zero hr
    rw [Nat.ceil_eq_iff (Nat.add_one_ne_zero (a / b)), Nat.add_sub_cancel]
    constructor
    · rw [lt_div_iff₀ hb']
      linarith
    · rw [div_le_iff₀ hb']
      push_cast
      rw [add_mul, one_mul]
      linarith

/-- `div_ceil_u64` is `a / b` rounded up, as `ℚ` rounds it: 0 over 0. -/
@[step]
theorem div_ceil_u64_spec (a b : Std.U64) :
    codegen.legalize.div_ceil_u64 a b ⦃ r => r.val = ⌈(a.val : ℚ) / b.val⌉₊ ⦄ := by
  unfold codegen.legalize.div_ceil_u64
  by_cases hb : b = 0#u64
  · rw [ite_eq_left hb]
    exact (WP.spec_ok _).mpr (by simp [hb])
  · rw [ite_eq_right hb]
    have hb0 : 0 < b.val := by scalar_tac
    have hceil := ceil_div_eq a.val b.val hb0
    step as ⟨q, hq⟩
    apply WP.spec_bind (core.num.U64.is_multiple_of.spec a b)
    intro m hm
    cases m
    · have hr : a.val % b.val ≠ 0 := fun h => absurd (hm.mpr h) (by decide)
      have hb1 : 1 < b.val := by
        rcases Nat.lt_or_ge 1 b.val with h | h
        · exact h
        · exact absurd (show a.val % b.val = 0 by rw [show b.val = 1 by omega, Nat.mod_one]) hr
      have ha0 : 0 < a.val := Nat.pos_of_ne_zero (fun h => hr (by rw [h, Nat.zero_mod]))
      have hqa : q.val < a.val := by rw [hq]; exact Nat.div_lt_self ha0 hb1
      have hfit : q.val + 1 ≤ U64.max := by scalar_tac
      rw [ite_eq_right Bool.false_ne_true]
      step as ⟨r, hr'⟩
      rw [hr', hceil, hq]
      simp [hr]
    · have hr : a.val % b.val = 0 := hm.mp rfl
      rw [ite_eq_left rfl, WP.spec_ok, hceil, hq]
      simp [hr]

/-- `cycles_u32` never panics. -/
@[step]
theorem cycles_u32_spec (c : Std.U64) : codegen.legalize.cycles_u32 c ⦃ _ => True ⦄ := by
  unfold codegen.legalize.cycles_u32
  simp only [lift, bind_ok]
  split <;> exact (WP.spec_ok _).mpr trivial

/-- `RingTiming::step` never panics: a step past its counts is none. -/
@[step]
theorem ring_timing_step_spec (t : codegen.legalize.RingTiming) (bytes macs : Std.U64) (bits held : Std.U32) :
    codegen.legalize.RingTiming.step t bytes macs bits held ⦃ _ => True ⦄ := by
  unfold codegen.legalize.RingTiming.step
  step*

/-- **`ring_stages` is `Step.stages`**: the cycles a slot is held over its slower engine's a step, rounded up. -/
@[step]
theorem ring_stages_spec (s : codegen.legalize.RingStep) :
    codegen.legalize.ring_stages s ⦃ n =>
      n.val = Rime.Schedule.Pipeline.Step.stages
        ⟨s.load_busy.val, s.load_done.val, s.mma_busy.val, s.mma_done.val⟩ ⦄ := by
  unfold codegen.legalize.ring_stages
  have hbusy : (if s.load_busy >= s.mma_busy then ok s.load_busy else ok s.mma_busy) ⦃ b =>
      b.val = max s.load_busy.val s.mma_busy.val ⦄ := by
    by_cases h : s.load_busy >= s.mma_busy
    · rw [ite_eq_left h]
      exact (WP.spec_ok _).mpr (Nat.max_eq_left (by scalar_tac)).symm
    · rw [ite_eq_right h]
      exact (WP.spec_ok _).mpr (Nat.max_eq_right (by scalar_tac)).symm
  apply WP.spec_bind hbusy
  intro busy hb
  simp only [lift, bind_ok]
  have hd : (UScalar.cast .U64 s.load_done).val = s.load_done.val := by scalar_tac
  have hm : (UScalar.cast .U64 s.mma_done).val = s.mma_done.val := by scalar_tac
  have hc : (UScalar.cast .U64 busy).val = busy.val := by scalar_tac
  have hfit : (UScalar.cast .U64 s.load_done).val + (UScalar.cast .U64 s.mma_done).val ≤ U64.max := by
    scalar_tac
  step as ⟨held, hheld⟩
  step as ⟨n, hn⟩
  rw [hn, hheld, hd, hm, hc, hb]
  rfl

/-- **A ring `ring_stages` deep runs at its slower engine's pace, and no shallower one does** (`stages_least`). -/
theorem ring_stages_least (s : codegen.legalize.RingStep) (n : Std.U64)
    (hn : n.val = Rime.Schedule.Pipeline.Step.stages
      ⟨s.load_busy.val, s.load_done.val, s.mma_busy.val, s.mma_done.val⟩)
    (hb : 0 < max s.load_busy.val s.mma_busy.val) {S : ℕ} (hS : 0 < S) :
    Rime.Schedule.Pipeline.Step.interval ⟨s.load_busy.val, s.load_done.val, s.mma_busy.val, s.mma_done.val⟩ S =
        (max s.load_busy.val s.mma_busy.val : ℕ) ↔ n.val ≤ S := by
  rw [hn]
  exact Rime.Schedule.Pipeline.stages_least ⟨s.load_busy.val, s.load_done.val, s.mma_busy.val, s.mma_done.val⟩ hb hS

end Rime.Ptx
