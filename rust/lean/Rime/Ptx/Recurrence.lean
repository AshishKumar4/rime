import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize
import Rime.Ptx.Gemm
import Rime.Ptx.Attention

/-!
# Stage 4 `recurrence` (GDN/KDA/SSD/GLA) & Causal Conv1D hardware planners (`rime_ptx::codegen::recurrence::plan`)

Unbounded Lean 4 proofs over Aeneas-extracted planners and validators in
`rime_ptx::codegen::recurrence::plan` (zero `sorry`, zero extra axioms):
- `validate_conv1d_spec_sound`: positive causal depthwise conv1d width (no arbitrary cutoff),
  positive channels, PDL, and warp-aligned threads `∈ {128, 256}` within `facts.max_threads_per_block`.
- the chunked recurrence's SMEM, TMA swizzle and box sizes (`compute_chunked_smem_spec`,
  `tma_row_swizzle_ok_spec`, `tma_outer_box_dim_spec`), and the chunked backward's and staged step's
  SMEM layouts.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

/-- Exact 128-byte ceiling alignment. -/
def alignUp128 (x : Nat) : Nat := ((x + 127) / 128) * 128

/-- True iff `dt` is a block-scaled 4-bit format (`NvFp4` or `MxFp4`). -/
def isFp4DType : codegen.ir.MmaDType → Bool
  | .NvFp4 => true
  | .MxFp4 => true
  | _ => false

/-- Exact `wgmma` K-step matching `MmaDType::wgmma_k`. -/
def wgmmaK : codegen.ir.MmaDType → Nat
  | .Bf16 => 16
  | .F16 => 16
  | .Tf32 => 8
  | .F8E4M3 => 32
  | .F8E5M2 => 32
  | .NvFp4 => 32
  | .MxFp4 => 32

/-- Exact `mma.sync` K-step matching `MmaDType::mma_sync_k`. -/
def mmaSyncK : codegen.ir.MmaDType → Nat
  | .Bf16 => 16
  | .F16 => 16
  | .Tf32 => 8
  | .F8E4M3 => 32
  | .F8E5M2 => 32
  | .NvFp4 => 64
  | .MxFp4 => 64

/-- Exact widest legal TMA outer box height (`<= 256`, exact divisor of `outer_rows`), matching
`tma_outer_box_dim` byte-for-byte. -/
def tmaOuterBoxNat (n : Nat) : Nat :=
  if n = 0 then 0
  else if n ≤ 256 then n
  else if n % 256 = 0 then 256
  else if n % 128 = 0 then 128
  else if n % 64 = 0 then 64
  else if n % 32 = 0 then 32
  else if n % 16 = 0 then 16
  else if n % 8 = 0 then 8
  else 0

/-- Exact per-operand TMA row/swizzle legality matching `tma_row_swizzle_ok` and
`tma::check_tma_swizzle_row`. -/
def TmaRowSwizzleOk (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (inner : Nat) (swz : codegen.ir.SwizzleMode) : Prop :=
  let rb := tileBytesNat dtype inner
  16 ≤ rb ∧ rb % 16 = 0 ∧
  (swz = .None → (family = .BlackwellTcgen05Tmem ∨ family = .HopperWgmmaTma) → rb = 16) ∧
  (swz = .B32 → 32 ≤ rb ∧ rb % 32 = 0) ∧
  (swz = .B64 → 64 ≤ rb ∧ rb % 64 = 0) ∧
  (swz = .B128 → 128 ≤ rb ∧ rb % 128 = 0)

/-- Full 3D TMA descriptor legality across BOTH inner row/swizzle AND outer box (`1 <= box <= 256`,
exact divisor of `outer`, matching `tma::validate_tma_tiled_spec` and `emit_tma_3d_atoms_offset`). -/
def Tma3dDescOk (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (outer inner outer_box : Nat) (swz : codegen.ir.SwizzleMode) : Prop :=
  1 ≤ outer_box ∧ outer_box ≤ 256 ∧ outer % outer_box = 0 ∧
  TmaRowSwizzleOk family dtype inner swz

/-- Exact layout-size SMEM lower bound for `RecurrentStep` / `RecurrentBackward`. -/
def stepSmemBytesMin (is_bwd : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (dk dv : Nat) : Nat :=
  let k_mult := match decay with | .PerKeyDim => 12 | _ => 8
  let v_mult := if is_bwd = true then (if delta_rule = true then 12 else 8) else 0
  alignUp128 (128 + dk * k_mult + dv * v_mult)

/-- Exact decay-table SMEM bytes matching `compute_chunk_bwd_g_bytes`. -/
def chunkBwdGBytes (decay : codegen.recurrence.DecayKind) (c dk : Nat) : Nat :=
  match decay with
  | .None => 0
  | .PerHead => alignUp1024 (c * 4)
  | .PerKeyDim => alignUp1024 (c * dk * 4)

/-- Bytes of the Gram matrix's own buffer. Only `PerKeyDim` has one: elsewhere the matrix replaces `Q`. -/
def chunkBwdGramBytes (decay : codegen.recurrence.DecayKind) (c : Nat) : Nat :=
  match decay with
  | .PerKeyDim => alignUp1024 (c * c * 2)
  | _ => 0

/-- Exact layout-size SMEM bytes for `ChunkBwdDqDh` (`is_wy_key = false`) and
`ChunkBwdWyKey` (`is_wy_key = true`) matching `derive_chunk_bwd_smem_layout` byte-for-byte. -/
def chunkBwdSmemBytes (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (c dk vb : Nat) : Nat :=
  let g := chunkBwdGBytes decay c dk
  if is_wy_key = false then
    let dk_pad := alignUp dk 64
    let qk := alignUp1024 (c * dk_pad * 2)
    let w := if delta_rule = true then qk else 0
    1024 + g + qk + qk +
    alignUp1024 (c * vb * 2) + w +
    chunkBwdGramBytes decay c +
    alignUp1024 (dk_pad * vb * 4) +
    alignUp1024 (dk_pad * vb * 2)
  else
    let ds := alignUp1024 (c * c * 4)
    let grad := alignUp1024 (c * dk * 4)
    let dw := if delta_rule = true then grad else 0
    let sa := alignUp1024 (c * max vb dk * 2)
    let sb := alignUp1024 (max (max c dk * vb * 2) (c * dk * 2))
    1024 + g + ds + grad + grad + dw + sa + sb

/-- The operands of one `ChunkBwdDqDh` chunk, `g | Q | K | dO | W`, which every stage repeats. -/
def chunkBwdStageBytes (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (c dk vb : Nat) : Nat :=
  let qk := alignUp1024 (c * alignUp dk 64 * 2)
  let w := if delta_rule = true then qk else 0
  chunkBwdGBytes decay c dk + qk + qk + alignUp1024 (c * vb * 2) + w

/-- Blackwell TMEM columns that hold values at once, before power-of-2 rounding: a slice of at most 64 and,
for `ChunkBwdDqDh` (`is_wy_key = false`) but with `PerKeyDim`, the Gram matrix beside it. The slices of
`ChunkBwdWyKey` have up to `chunk_size` columns. -/
def chunkBwdTmemMin (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind)
    (c vb : Nat) : Nat :=
  match is_wy_key, decay with
  | false, .PerKeyDim => min vb 64
  | false, _ => min vb 64 + c
  | true, _ => c

/-- Exact prefix-sum disjointness invariant certified by `derive_chunk_bwd_smem_layout`:
every buffer starts at `previous_offset + previous_aligned_byte_extent`, and the final buffer
ends at exact `lay.total_bytes = chunkBwdSmemBytes ...` (proving zero SMEM overlap). -/
def ChunkBwdSmemLayoutOk (lay : codegen.recurrence.plan.ChunkBwdSmemLayout)
    (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (c dk vb : Nat) : Prop :=
  let g := chunkBwdGBytes decay c dk
  lay.total_bytes.val = chunkBwdSmemBytes is_wy_key decay delta_rule c dk vb ∧
  lay.total_bytes.val % 1024 = 0 ∧
  lay.g_off.val = 1024 ∧
  (is_wy_key = false →
    let dk_pad := alignUp dk 64
    let qk := alignUp1024 (c * dk_pad * 2)
    let do_b := alignUp1024 (c * vb * 2)
    let s_b := chunkBwdGramBytes decay c
    let dh_f32 := alignUp1024 (dk_pad * vb * 4)
    let dh_16 := alignUp1024 (dk_pad * vb * 2)
    lay.q_off.val = 1024 + g ∧
    lay.k_off.val = lay.q_off.val + qk ∧
    lay.do_off.val = lay.k_off.val + qk ∧
    lay.w_off.val = lay.do_off.val + do_b ∧
    lay.s_off.val = lay.w_off.val + (if delta_rule = true then qk else 0) ∧
    lay.s_off.val % 1024 = 0 ∧
    lay.dh_f32_off.val = lay.s_off.val + s_b ∧
    lay.dh_16_off.val = lay.dh_f32_off.val + dh_f32 ∧
    lay.total_bytes.val = lay.dh_16_off.val + dh_16) ∧
  (is_wy_key = true →
    let ds := alignUp1024 (c * c * 4)
    let grad := alignUp1024 (c * dk * 4)
    let dw := if delta_rule = true then grad else 0
    let sa := alignUp1024 (c * max vb dk * 2)
    let sb := alignUp1024 (max (max c dk * vb * 2) (c * dk * 2))
    lay.ds_off.val = 1024 + g ∧
    lay.dq_off.val = lay.ds_off.val + ds ∧
    lay.dk_off.val = lay.dq_off.val + grad ∧
    lay.dw_off.val = lay.dk_off.val + grad ∧
    lay.sa_off.val = lay.dw_off.val + dw ∧
    lay.sb_off.val = lay.sa_off.val + sa ∧
    lay.total_bytes.val = lay.sb_off.val + sb)

/-- Exact layout-size SMEM lower bound for chunked recurrence (`IntraChunkSolve`,
`InterChunkState`, `ChunkOutput`) matching `compute_chunked_smem` byte-for-byte. -/
def chunkedSmemBytesMin (stage : codegen.recurrence.RecurrenceStage) (dtype : codegen.ir.MmaDType)
    (c dk vb stages : Nat) : Nat :=
  let trailer := alignUp1024 (stages * 16 + 128)
  match stage with
  | .IntraChunkSolve =>
    stages * alignUp1024 (tileBytesNat dtype (c * dk)) +
    alignUp1024 (alignUp1024 (c * c * 4) + alignUp128 (c * 4) * 2) +
    trailer
  | .InterChunkState =>
    stages * alignUp1024 (tileBytesNat dtype (c * dk) + tileBytesNat dtype (c * vb)) +
    trailer
  | .ChunkOutput =>
    stages * alignUp1024 (tileBytesNat dtype (c * dk) + tileBytesNat dtype (dk * vb)) +
    trailer

/-- Exact Blackwell TMEM column requirement before power-of-2 rounding. -/
def chunkedTmemMin (stage : codegen.recurrence.RecurrenceStage) (dtype : codegen.ir.MmaDType)
    (c vb : Nat) : Nat :=
  (match stage with
   | .IntraChunkSolve => c
   | .InterChunkState => vb * 2
   | .ChunkOutput => vb) +
  (if isFp4DType dtype = true then 8 else 0)

/-- Exact dtype-aware family-specific chunked tile legality enforced by
`validate_chunked_recurrence_tiles`. -/
def ChunkedFamilyTilesOk (family : codegen.legalize.NvidiaIsaFamily)
    (stage : codegen.recurrence.RecurrenceStage) (decay : codegen.recurrence.DecayKind)
    (dtype : codegen.ir.MmaDType) (c dk vb : Nat) : Prop :=
  let tm := match stage with | .IntraChunkSolve => c | .InterChunkState => dk | .ChunkOutput => c
  let tn := match stage with | .IntraChunkSolve => c | .InterChunkState => vb | .ChunkOutput => vb
  let tk := match stage with | .IntraChunkSolve => dk | .InterChunkState => c | .ChunkOutput => dk
  c > 0 ∧ dk > 0 ∧ vb > 0 ∧
  ¬ (isFp4DType dtype = true ∧ decay = .PerKeyDim) ∧
  1 ≤ tn ∧ tn % 8 = 0 ∧ tk > 0 ∧
  (family = .BlackwellTcgen05Tmem →
    (isFp4DType dtype = true → stage = .IntraChunkSolve ∧ tm = 128) ∧
    (tm = 64 ∨ tm = 128) ∧ tn ≤ 256 ∧ tk % tcgen05K dtype = 0) ∧
  (family = .HopperWgmmaTma →
    (stage ≠ .IntraChunkSolve → dtype = .Bf16 ∨ dtype = .F16) ∧
    tm = 64 ∧ tn ≤ (match stage with | .InterChunkState => 128 | _ => 256) ∧
    tk % wgmmaK dtype = 0) ∧
  (family ≠ .BlackwellTcgen05Tmem → family ≠ .HopperWgmmaTma →
    (dtype = .Bf16 ∨ dtype = .F16) ∧ tm = 64 ∧ tn ≤ 128 ∧ tk % mmaSyncK dtype = 0)

private theorem alignUp128_eq_of_bounds {x v : Nat}
    (h1 : x ≤ v) (h2 : v < x + 128) (h3 : v % 128 = 0) :
    v = alignUp128 x := by
  unfold alignUp128
  omega

private theorem rec_alignUp1024_eq_of_bounds {x v : Nat}
    (h1 : x ≤ v) (h2 : v < x + 1024) (h3 : v % 1024 = 0) :
    v = alignUp1024 x := by
  unfold alignUp1024
  omega

private theorem rec_alignUp64_eq_of_bounds {x v : Nat}
    (h1 : x ≤ v) (h2 : v < x + 64) (h3 : v % 64 = 0) :
    v = alignUp x 64 := by
  unfold alignUp
  omega

private theorem rec_try_branch_ok {T E : Type} (v : T) :
    core.result.Result.Insts.CoreOpsTry.branch (E := E) (.Ok v) = ok (.Continue v) := rfl

private theorem rec_spec_bind_prod2 {α β γ : Type} {x : Result (α × β)} {f : α → β → Result γ}
    {P : α × β → Prop} {Q : γ → Prop}
    (hx : x ⦃ P ⦄) (hf : ∀ a b, P (a, b) → f a b ⦃ Q ⦄) :
    (do let (a, b) ← x; f a b) ⦃ Q ⦄ :=
  WP.spec_bind hx (fun ⟨a, b⟩ h => hf a b h)

private theorem rec_try_branch_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry.branch (T := T) (.Err e) = ok (.Break (.Err e)) := rfl

private theorem rec_from_residual_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual T
      (core.convert.FromSame E) (.Err e) = ok (.Err e) := by
  simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    core.convert.FromSame.from]

private theorem rec_u32_checked_add_some {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem rec_u32_checked_mul_some {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem rec_u64_checked_mul_some {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
private theorem rec_checked_tile_bytes_spec (dt : codegen.ir.MmaDType) (elems : U32) :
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
        have hmul := rec_u64_checked_mul_some hm
        rw [hmul, hce, hcb]
      have hbytes_le : bytes.val ≤ U32.max := by
        have h1 : bytes.val ≤ (UScalar.cast .U64 core.num.U32.MAX).val := by scalar_tac
        have h2 : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
          have : (core.num.U32.MAX).val = U32.max := by rw [U32.max_eq]; decide
          scalar_tac
        omega
      have hcast : (UScalar.cast .U32 bytes).val = bytes.val := by scalar_tac
      rw [Nat.ceilDiv_eq_add_pred_div] at hbytes
      unfold tileBytesNat
      omega
    · simp only [hle, ↓reduceIte, WP.spec_ok]

@[step]
private theorem rec_is_fp4_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.is_block_scaled_fp4 dt ⦃ b => b = isFp4DType dt ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.is_block_scaled_fp4, isFp4DType, WP.spec_ok]

@[step]
private theorem rec_tcgen05_k_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.tcgen05_k dt ⦃ k => k.val = tcgen05K dt ∧ k.val > 0 ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.tcgen05_k, tcgen05K, WP.spec_ok]

@[step]
private theorem rec_wgmma_k_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.wgmma_k dt ⦃ k => k.val = wgmmaK dt ∧ k.val > 0 ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.wgmma_k, wgmmaK, WP.spec_ok]

@[step]
private theorem rec_mma_sync_k_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.mma_sync_k dt ⦃ k => k.val = mmaSyncK dt ∧ k.val > 0 ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.mma_sync_k, mmaSyncK, WP.spec_ok]

/-- `validate_conv1d_spec` never panics and certifies positive kernel width (no arbitrary cutoff),
positive channels, PDL legality, and warp-aligned threads `∈ {128, 256}` within
`facts.max_threads_per_block`. -/
@[step]
theorem validate_conv1d_spec_sound
    (kernel_width channels : Std.U32) (uses_pdl : Bool)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.recurrence.plan.validate_conv1d_spec kernel_width channels uses_pdl facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        1 ≤ kernel_width.val ∧
        channels.val > 0 ∧
        (uses_pdl = true → facts.supports_pdl = true) ∧
        128 ≤ t.val ∧ t.val ≤ 256 ∧
        (t.val = 128 ∨ t.val = 256) ∧
        t.val ≤ facts.max_threads_per_block.val ⦄ := by
  unfold codegen.recurrence.plan.validate_conv1d_spec
  by_cases hw0 : kernel_width = 0#u32
  · simp only [hw0, ↓reduceIte, WP.spec_ok]
  · simp only [hw0, ↓reduceIte]
    have hw1 : 1 ≤ kernel_width.val := by scalar_tac
    simp only [lift, bind_ok]
    cases hmul : U32.checked_mul kernel_width 4#u32 with
    | none => simp only [core.option.Option.is_none, Option.isNone, ↓reduceIte, WP.spec_ok]
    | some _ =>
      simp only [core.option.Option.is_none, Option.isNone, Bool.false_eq_true, ↓reduceIte]
      by_cases hc0 : channels = 0#u32
      · simp only [hc0, ↓reduceIte, WP.spec_ok]
      · simp only [hc0, ↓reduceIte]
        have hc_pos : channels.val > 0 := by scalar_tac
        have hthr : (uses_pdl = true → facts.supports_pdl = true) →
            (do
              let threads ← if channels ≤ 128#u32 then ok 128#u32 else ok 256#u32
              if threads > facts.max_threads_per_block then
                ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
              else ok (core.result.Result.Ok threads)) ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok t =>
                1 ≤ kernel_width.val ∧ channels.val > 0 ∧
                (uses_pdl = true → facts.supports_pdl = true) ∧
                128 ≤ t.val ∧ t.val ≤ 256 ∧
                (t.val = 128 ∨ t.val = 256) ∧
                t.val ≤ facts.max_threads_per_block.val ⦄ := by
          intro hpdl
          by_cases hc128 : channels ≤ 128#u32
          · simp only [hc128, ↓reduceIte, bind_ok]
            by_cases hgt : 128#u32 > facts.max_threads_per_block
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              exact ⟨hw1, hc_pos, hpdl, by decide, by decide, Or.inl rfl, by scalar_tac⟩
          · simp only [hc128, ↓reduceIte, bind_ok]
            by_cases hgt : 256#u32 > facts.max_threads_per_block
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
            · simp only [hgt, ↓reduceIte, WP.spec_ok]
              exact ⟨hw1, hc_pos, hpdl, by decide, by decide, Or.inr rfl, by scalar_tac⟩
        by_cases hu : uses_pdl = true
        · rw [ite_eq_left hu]
          by_cases hs : facts.supports_pdl = true
          · rw [ite_eq_left hs]
            exact hthr (fun _ => hs)
          · rw [ite_eq_right hs]
            simp only [WP.spec_ok]
        · rw [ite_eq_right hu]
          exact hthr (fun h => absurd h hu)

/-- `compute_step_smem` never panics and returns exact 128-byte-aligned step/bwd SMEM bytes
matching `stepSmemBytesMin` within `max_smem_bytes`. -/
@[step]
private theorem compute_step_smem_spec
    (is_bwd : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (key_dim value_dim max_smem_bytes : Std.U32) :
    codegen.recurrence.plan.compute_step_smem is_bwd decay delta_rule key_dim value_dim
      max_smem_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        stepSmemBytesMin is_bwd decay delta_rule key_dim.val value_dim.val ≤ smem.val ∧
        smem.val ≤ max_smem_bytes.val ⦄ := by
  unfold codegen.recurrence.plan.compute_step_smem
  cases decay <;> cases is_bwd <;> cases delta_rule <;>
  · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, lift]
    cases hm1 : U32.checked_mul key_dim _ with
    | none => simp only [WP.spec_ok]
    | some v =>
      dsimp only
      have hv := rec_u32_checked_mul_some hm1
      cases hm2 : U32.checked_mul value_dim _ with
      | none => simp only [WP.spec_ok]
      | some v1 =>
        dsimp only
        have hv1 := rec_u32_checked_mul_some hm2
        cases ha1 : U32.checked_add 128#u32 v with
        | none => simp only [WP.spec_ok]
        | some v2 =>
          dsimp only
          have hv2 := rec_u32_checked_add_some ha1
          cases ha2 : U32.checked_add v2 v1 with
          | none => simp only [WP.spec_ok]
          | some v3 =>
            dsimp only
            have hv3 := rec_u32_checked_add_some ha2
            apply WP.spec_bind (checked_align_up_spec v3 128#u32)
            intro o4 ho4
            cases o4 with
            | none => simp only [WP.spec_ok]
            | some v4 =>
              obtain ⟨_, _, hge, hlt, hmod⟩ := ho4
              have halign : v4.val = alignUp128 v3.val := alignUp128_eq_of_bounds hge hlt hmod
              by_cases hgt : v4 > max_smem_bytes
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                have hle : v4.val ≤ max_smem_bytes.val := by scalar_tac
                refine ⟨?_, hle⟩
                rw [halign]
                unfold stepSmemBytesMin
                dsimp only
                simp only [Bool.false_eq_true, ↓reduceIte]
                exact Nat.le_of_eq (congrArg alignUp128 (by scalar_tac))

/-- `tma_outer_box_dim` never panics and returns `tmaOuterBoxNat outer_rows.val`, certifying
`1 ≤ box ≤ 256` and `outer_rows % box = 0` whenever nonzero. -/
@[step]
private theorem tma_outer_box_dim_spec (outer_rows : Std.U32) :
    codegen.recurrence.plan.tma_outer_box_dim outer_rows ⦃ b =>
      b.val = tmaOuterBoxNat outer_rows.val ∧
      (b.val > 0 → 1 ≤ b.val ∧ b.val ≤ 256 ∧ outer_rows.val % b.val = 0) ⦄ := by
  unfold codegen.recurrence.plan.tma_outer_box_dim
  by_cases h0 : outer_rows = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
    refine ⟨by unfold tmaOuterBoxNat; simp, fun h => by have hz : (0#u32).val = 0 := rfl; omega⟩
  · simp only [h0, ↓reduceIte]
    have hv_ne0 : outer_rows.val ≠ 0 := by scalar_tac
    by_cases h256 : outer_rows ≤ 256#u32
    · simp only [h256, ↓reduceIte, WP.spec_ok]
      have hv256 : outer_rows.val ≤ 256 := by scalar_tac
      refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv256],
        fun _ => ⟨by omega, hv256, Nat.mod_self _⟩⟩
    · simp only [h256, ↓reduceIte]
      have hv_gt256 : ¬ (outer_rows.val ≤ 256) := by scalar_tac
      step as ⟨b256, hb256⟩
      cases b256
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hn256 : outer_rows.val % 256 ≠ 0 := by
          intro hm; simp [hm] at hb256
        step as ⟨b128, hb128⟩
        cases b128
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hn128 : outer_rows.val % 128 ≠ 0 := by
            intro hm; simp [hm] at hb128
          step as ⟨b64, hb64⟩
          cases b64
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hn64 : outer_rows.val % 64 ≠ 0 := by
              intro hm; simp [hm] at hb64
            step as ⟨b32, hb32⟩
            cases b32
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hn32 : outer_rows.val % 32 ≠ 0 := by
                intro hm; simp [hm] at hb32
              step as ⟨b16, hb16⟩
              cases b16
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hn16 : outer_rows.val % 16 ≠ 0 := by
                  intro hm; simp [hm] at hb16
                step as ⟨b8, hb8⟩
                cases b8
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  have hn8 : outer_rows.val % 8 ≠ 0 := by
                    intro hm; simp [hm] at hb8
                  refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hn256, hn128, hn64, hn32, hn16, hn8],
                    fun h => by have hz : (0#u32).val = 0 := rfl; omega⟩
                · simp only [↓reduceIte, WP.spec_ok]
                  have hm8 : outer_rows.val % 8 = 0 := by simpa [core.num.U32.is_multiple_of] using hb8
                  refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hn256, hn128, hn64, hn32, hn16, hm8],
                    fun _ => ⟨by decide, by decide, hm8⟩⟩
              · simp only [↓reduceIte, WP.spec_ok]
                have hm16 : outer_rows.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb16
                refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hn256, hn128, hn64, hn32, hm16],
                  fun _ => ⟨by decide, by decide, hm16⟩⟩
            · simp only [↓reduceIte, WP.spec_ok]
              have hm32 : outer_rows.val % 32 = 0 := by simpa [core.num.U32.is_multiple_of] using hb32
              refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hn256, hn128, hn64, hm32],
                fun _ => ⟨by decide, by decide, hm32⟩⟩
          · simp only [↓reduceIte, WP.spec_ok]
            have hm64 : outer_rows.val % 64 = 0 := by simpa [core.num.U32.is_multiple_of] using hb64
            refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hn256, hn128, hm64],
              fun _ => ⟨by decide, by decide, hm64⟩⟩
        · simp only [↓reduceIte, WP.spec_ok]
          have hm128 : outer_rows.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb128
          refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hn256, hm128],
            fun _ => ⟨by decide, by decide, hm128⟩⟩
      · simp only [↓reduceIte, WP.spec_ok]
        have hm256 : outer_rows.val % 256 = 0 := by simpa [core.num.U32.is_multiple_of] using hb256
        refine ⟨by unfold tmaOuterBoxNat; simp [hv_ne0, hv_gt256, hm256],
          fun _ => ⟨by decide, by decide, hm256⟩⟩

/-- `tma_row_swizzle_ok` never panics and returns `true` only when `TmaRowSwizzleOk` holds. -/
@[step]
private theorem tma_row_swizzle_ok_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (inner_elems : Std.U32) (swizzle : codegen.ir.SwizzleMode) :
    codegen.recurrence.plan.tma_row_swizzle_ok family dtype inner_elems swizzle ⦃ b =>
      b = true → TmaRowSwizzleOk family dtype inner_elems.val swizzle ⦄ := by
  unfold codegen.recurrence.plan.tma_row_swizzle_ok
  step as ⟨o, ho⟩
  cases o with
  | none => simp only [WP.spec_ok, Bool.false_eq_true, IsEmpty.forall_iff]
  | some v =>
    dsimp only at ho ⊢
    by_cases h16 : v < 16#u32
    · simp only [h16, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, IsEmpty.forall_iff]
    · simp only [h16, ↓reduceIte]
      have hv16 : 16 ≤ v.val := by scalar_tac
      step as ⟨b, hb⟩
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, IsEmpty.forall_iff]
      · simp only [↓reduceIte]
        have hmod16 : v.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        cases swizzle with
        | None =>
          cases family <;>
          · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            intro h
            unfold TmaRowSwizzleOk
            dsimp only
            rw [← ho]
            refine ⟨hv16, hmod16, ?_, (fun hc => by cases hc), (fun hc => by cases hc), (fun hc => by cases hc)⟩
            intro _ hfh
            first
            | (have hv_eq : v = 16#u32 := by simpa using h
               have : v.val = 16 := by rw [hv_eq]; rfl
               exact this)
            | (rcases hfh with hc | hc <;> cases hc)
        | B32 =>
          by_cases h32 : v ≥ 32#u32
          · simp only [h32, ↓reduceIte]
            step as ⟨bm, hbm⟩
            have hmod32 : v.val % 32 = 0 := by simp_all
            unfold TmaRowSwizzleOk; dsimp only; rw [← ho]
            exact ⟨hv16, hmod16, (fun hc => by cases hc), (fun _ => ⟨by scalar_tac, hmod32⟩),
              (fun hc => by cases hc), (fun hc => by cases hc)⟩
          · simp only [h32, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, IsEmpty.forall_iff]
        | B64 =>
          by_cases h64 : v ≥ 64#u32
          · simp only [h64, ↓reduceIte]
            step as ⟨bm, hbm⟩
            have hmod64 : v.val % 64 = 0 := by simp_all
            unfold TmaRowSwizzleOk; dsimp only; rw [← ho]
            exact ⟨hv16, hmod16, (fun hc => by cases hc), (fun hc => by cases hc),
              (fun _ => ⟨by scalar_tac, hmod64⟩), (fun hc => by cases hc)⟩
          · simp only [h64, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, IsEmpty.forall_iff]
        | B128 =>
          by_cases h128 : v ≥ 128#u32
          · simp only [h128, ↓reduceIte]
            step as ⟨bm, hbm⟩
            have hmod128 : v.val % 128 = 0 := by simp_all
            unfold TmaRowSwizzleOk; dsimp only; rw [← ho]
            exact ⟨hv16, hmod16, (fun hc => by cases hc), (fun hc => by cases hc),
              (fun hc => by cases hc), (fun _ => ⟨by scalar_tac, hmod128⟩)⟩
          · simp only [h128, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, IsEmpty.forall_iff]

@[step]
private theorem derive_chunked_swizzle_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (key_dim : Std.U32) :
    codegen.recurrence.plan.derive_chunked_swizzle family dtype key_dim ⦃ _ => True ⦄ := by
  unfold codegen.recurrence.plan.derive_chunked_swizzle
  step as ⟨swz, _⟩

@[step]
private theorem derive_chunked_v_swizzle_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (value_block : Std.U32) (k_swizzle : codegen.ir.SwizzleMode) :
    codegen.recurrence.plan.derive_chunked_v_swizzle family dtype value_block k_swizzle ⦃ _ => True ⦄ := by
  unfold codegen.recurrence.plan.derive_chunked_v_swizzle
  cases family
  · simp only [bind_ok, ↓reduceIte, WP.spec_ok]
  all_goals
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    step as ⟨b1, _⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨swz, _⟩
    · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem round_tmem_cols_spec (raw : Std.U32) :
    codegen.recurrence.plan.round_tmem_cols raw ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        32 ≤ t.val ∧ t.val ≤ 512 ∧ raw.val ≤ t.val ∧
        (t.val = 32 ∨ t.val = 64 ∨ t.val = 128 ∨ t.val = 256 ∨ t.val = 512) ⦄ := by
  unfold codegen.recurrence.plan.round_tmem_cols
  by_cases h512 : raw > 512#u32
  · simp only [h512, ↓reduceIte, WP.spec_ok]
  · simp only [h512, ↓reduceIte]
    by_cases h32 : raw ≤ 32#u32
    · simp only [h32, ↓reduceIte, WP.spec_ok]
      exact ⟨by decide, by decide, by scalar_tac, Or.inl rfl⟩
    · simp only [h32, ↓reduceIte]
      by_cases h64 : raw ≤ 64#u32
      · simp only [h64, ↓reduceIte, WP.spec_ok]
        exact ⟨by decide, by decide, by scalar_tac, Or.inr (Or.inl rfl)⟩
      · simp only [h64, ↓reduceIte]
        by_cases h128 : raw ≤ 128#u32
        · simp only [h128, ↓reduceIte, WP.spec_ok]
          exact ⟨by decide, by decide, by scalar_tac, Or.inr (Or.inr (Or.inl rfl))⟩
        · simp only [h128, ↓reduceIte]
          by_cases h256 : raw ≤ 256#u32
          · simp only [h256, ↓reduceIte, WP.spec_ok]
            exact ⟨by decide, by decide, by scalar_tac, Or.inr (Or.inr (Or.inr (Or.inl rfl)))⟩
          · simp only [h256, ↓reduceIte, WP.spec_ok]
            exact ⟨by decide, by decide, by scalar_tac, Or.inr (Or.inr (Or.inr (Or.inr rfl)))⟩

@[step]
private theorem compute_chunked_smem_spec (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) :
    codegen.recurrence.plan.compute_chunked_smem cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        chunkedSmemBytesMin cfg.stage cfg.dtype cfg.chunk_size.val cfg.key_dim.val
          cfg.value_block.val cfg.stages.val ≤ smem.val ⦄ := by
  unfold codegen.recurrence.plan.compute_chunked_smem
  simp only [lift, bind_ok]
  cases hm_ck : U32.checked_mul cfg.chunk_size cfg.key_dim with
  | none => simp only [WP.spec_ok]
  | some ck_el =>
    dsimp only
    have hck_el := rec_u32_checked_mul_some hm_ck
    step as ⟨o_ck, ho_ck⟩
    cases o_ck with
    | none => simp only [WP.spec_ok]
    | some ck_b =>
      dsimp only at ho_ck ⊢
      cases hm_cv : U32.checked_mul cfg.chunk_size cfg.value_block with
      | none => simp only [WP.spec_ok]
      | some cv_el =>
        dsimp only
        have hcv_el := rec_u32_checked_mul_some hm_cv
        step as ⟨o_cv, ho_cv⟩
        cases o_cv with
        | none => simp only [WP.spec_ok]
        | some cv_b =>
          dsimp only at ho_cv ⊢
          cases hm_kv : U32.checked_mul cfg.key_dim cfg.value_block with
          | none => simp only [WP.spec_ok]
          | some kv_el =>
            dsimp only
            have hkv_el := rec_u32_checked_mul_some hm_kv
            step as ⟨o_kv, ho_kv⟩
            cases o_kv with
            | none => simp only [WP.spec_ok]
            | some kv_b =>
              dsimp only at ho_kv ⊢
              have htail : ∀ (stage_b tri_b : U32),
                  (match U32.checked_mul cfg.stages 16#u32 with
                  | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                  | some v3 =>
                    match U32.checked_add v3 128#u32 with
                    | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                    | some v4 => do
                      let o5 ← codegen.ir.checked_align_up v4 1024#u32
                      match o5 with
                      | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                      | some v5 =>
                        match U32.checked_mul stage_b cfg.stages with
                        | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                        | some v6 =>
                          match U32.checked_add v6 tri_b with
                          | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                          | some v7 =>
                            match U32.checked_add v7 v5 with
                            | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                            | some v8 => ok (core.result.Result.Ok v8)) ⦃ r =>
                  match r with
                  | .Err _ => True
                  | .Ok smem =>
                    cfg.stages.val * stage_b.val + tri_b.val +
                      alignUp1024 (cfg.stages.val * 16 + 128) ≤ smem.val ⦄ := by
                intro stage_b tri_b
                cases hm_t16 : U32.checked_mul cfg.stages 16#u32 with
                | none => simp only [WP.spec_ok]
                | some t16 =>
                  dsimp only
                  have ht16 := rec_u32_checked_mul_some hm_t16
                  cases ha_t128 : U32.checked_add t16 128#u32 with
                  | none => simp only [WP.spec_ok]
                  | some t128 =>
                    dsimp only
                    have ht128 := rec_u32_checked_add_some ha_t128
                    apply WP.spec_bind (checked_align_up_spec t128 1024#u32)
                    intro o5 ho5
                    cases o5 with
                    | none => simp only [WP.spec_ok]
                    | some tr =>
                      dsimp only
                      obtain ⟨_, _, hge, hlt, hmod⟩ := ho5
                      have htr : tr.val = alignUp1024 (cfg.stages.val * 16 + 128) := by
                        have h := rec_alignUp1024_eq_of_bounds hge hlt hmod
                        have heq : t128.val = cfg.stages.val * 16 + 128 := by scalar_tac
                        rw [heq] at h; exact h
                      cases hm_st : U32.checked_mul stage_b cfg.stages with
                      | none => simp only [WP.spec_ok]
                      | some staged =>
                        dsimp only
                        have hst_eq := rec_u32_checked_mul_some hm_st
                        cases ha_wt : U32.checked_add staged tri_b with
                        | none => simp only [WP.spec_ok]
                        | some wt =>
                          dsimp only
                          have hwt := rec_u32_checked_add_some ha_wt
                          cases ha_tot : U32.checked_add wt tr with
                          | none => simp only [WP.spec_ok]
                          | some tot =>
                            simp only [WP.spec_ok]
                            have htot := rec_u32_checked_add_some ha_tot
                            have hmul_comm : stage_b.val * cfg.stages.val = cfg.stages.val * stage_b.val :=
                              Nat.mul_comm _ _
                            omega
              cases hst : cfg.stage
              · -- IntraChunkSolve
                cases hm_cc : U32.checked_mul cfg.chunk_size cfg.chunk_size with
                | none => simp only [WP.spec_ok]
                | some cc =>
                  dsimp only
                  have hcc := rec_u32_checked_mul_some hm_cc
                  cases hm_cc4 : U32.checked_mul cc 4#u32 with
                  | none => simp only [WP.spec_ok]
                  | some cc4 =>
                    dsimp only
                    have hcc4 := rec_u32_checked_mul_some hm_cc4
                    apply WP.spec_bind (checked_align_up_spec cc4 1024#u32)
                    intro o_tm ho_tm
                    cases o_tm with
                    | none => simp only [WP.spec_ok]
                    | some tri_mat =>
                      dsimp only
                      obtain ⟨_, _, hge1, hlt1, hmod1⟩ := ho_tm
                      have htm_eq : tri_mat.val = alignUp1024 (cfg.chunk_size.val * cfg.chunk_size.val * 4) := by
                        have h := rec_alignUp1024_eq_of_bounds hge1 hlt1 hmod1
                        have heq : cc4.val = cfg.chunk_size.val * cfg.chunk_size.val * 4 := by scalar_tac
                        rw [heq] at h; exact h
                      cases hm_c4 : U32.checked_mul cfg.chunk_size 4#u32 with
                      | none => simp only [WP.spec_ok]
                      | some c4 =>
                        dsimp only
                        have hc4 := rec_u32_checked_mul_some hm_c4
                        apply WP.spec_bind (checked_align_up_spec c4 128#u32)
                        intro o_gv ho_gv
                        cases o_gv with
                        | none => simp only [WP.spec_ok]
                        | some g_vec =>
                          dsimp only
                          obtain ⟨_, _, hge2, hlt2, hmod2⟩ := ho_gv
                          have hgv_eq : g_vec.val = alignUp128 (cfg.chunk_size.val * 4) := by
                            have h := alignUp128_eq_of_bounds hge2 hlt2 hmod2
                            have heq : c4.val = cfg.chunk_size.val * 4 := by scalar_tac
                            rw [heq] at h; exact h
                          cases hm_aux : U32.checked_mul g_vec 2#u32 with
                          | none => simp only [WP.spec_ok]
                          | some aux =>
                            dsimp only
                            have haux := rec_u32_checked_mul_some hm_aux
                            cases ha_ts : U32.checked_add tri_mat aux with
                            | none => simp only [WP.spec_ok]
                            | some tri_sum =>
                              dsimp only
                              have hts := rec_u32_checked_add_some ha_ts
                              apply WP.spec_bind (checked_align_up_spec tri_sum 1024#u32)
                              intro o_tb ho_tb
                              cases o_tb with
                              | none => simp only [WP.spec_ok]
                              | some tri_b =>
                                dsimp only
                                obtain ⟨_, _, hge3, hlt3, hmod3⟩ := ho_tb
                                have htb_eq : tri_b.val = alignUp1024 (alignUp1024 (cfg.chunk_size.val * cfg.chunk_size.val * 4) + alignUp128 (cfg.chunk_size.val * 4) * 2) := by
                                  have h := rec_alignUp1024_eq_of_bounds hge3 hlt3 hmod3
                                  have heq : tri_sum.val = alignUp1024 (cfg.chunk_size.val * cfg.chunk_size.val * 4) + alignUp128 (cfg.chunk_size.val * 4) * 2 := by scalar_tac
                                  rw [heq] at h; exact h
                                apply WP.spec_bind (checked_align_up_spec ck_b 1024#u32)
                                intro o_sb ho_sb
                                cases o_sb with
                                | none => simp only [WP.spec_ok]
                                | some stage_b =>
                                  dsimp only
                                  obtain ⟨_, _, hge4, hlt4, hmod4⟩ := ho_sb
                                  have hsb_eq : stage_b.val = alignUp1024 (tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val)) := by
                                    have h := rec_alignUp1024_eq_of_bounds hge4 hlt4 hmod4
                                    rw [ho_ck, hck_el] at h; exact h
                                  apply WP.spec_mono (htail stage_b tri_b)
                                  intro r hr; cases r with
                                  | Err _ => trivial
                                  | Ok smem =>
                                    unfold chunkedSmemBytesMin; dsimp only
                                    rw [hsb_eq, htb_eq] at hr; exact hr
              · -- InterChunkState
                cases ha_s : U32.checked_add ck_b cv_b with
                | none => simp only [WP.spec_ok]
                | some s =>
                  dsimp only
                  have hs_eq := rec_u32_checked_add_some ha_s
                  apply WP.spec_bind (checked_align_up_spec s 1024#u32)
                  intro o_sb ho_sb
                  cases o_sb with
                  | none => simp only [WP.spec_ok]
                  | some stage_b =>
                    dsimp only
                    obtain ⟨_, _, hge, hlt, hmod⟩ := ho_sb
                    have hsb_eq : stage_b.val = alignUp1024 (tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) + tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.value_block.val)) := by
                      have h := rec_alignUp1024_eq_of_bounds hge hlt hmod
                      have heq : s.val = tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) + tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.value_block.val) := by
                        rw [hs_eq, ho_ck, ho_cv, hck_el, hcv_el]
                      rw [heq] at h; exact h
                    apply WP.spec_mono (htail stage_b 0#u32)
                    intro r hr; cases r with
                    | Err _ => trivial
                    | Ok smem =>
                      unfold chunkedSmemBytesMin; dsimp only
                      rw [hsb_eq] at hr; have h0 : (0#u32).val = 0 := rfl; omega
              · -- ChunkOutput
                cases ha_s : U32.checked_add ck_b kv_b with
                | none => simp only [WP.spec_ok]
                | some s =>
                  dsimp only
                  have hs_eq := rec_u32_checked_add_some ha_s
                  apply WP.spec_bind (checked_align_up_spec s 1024#u32)
                  intro o_sb ho_sb
                  cases o_sb with
                  | none => simp only [WP.spec_ok]
                  | some stage_b =>
                    dsimp only
                    obtain ⟨_, _, hge, hlt, hmod⟩ := ho_sb
                    have hsb_eq : stage_b.val = alignUp1024 (tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) + tileBytesNat cfg.dtype (cfg.key_dim.val * cfg.value_block.val)) := by
                      have h := rec_alignUp1024_eq_of_bounds hge hlt hmod
                      have heq : s.val = tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) + tileBytesNat cfg.dtype (cfg.key_dim.val * cfg.value_block.val) := by
                        rw [hs_eq, ho_ck, ho_kv, hck_el, hkv_el]
                      rw [heq] at h; exact h
                    apply WP.spec_mono (htail stage_b 0#u32)
                    intro r hr; cases r with
                    | Err _ => trivial
                    | Ok smem =>
                      unfold chunkedSmemBytesMin; dsimp only
                      rw [hsb_eq] at hr; have h0 : (0#u32).val = 0 := rfl; omega

/-- Bundled invariants of a certified chunked recurrence candidate `(res, k_swz, v_swz)`. -/
def ChunkedCandOk (facts : codegen.legalize.NvidiaTargetFacts)
    (stage : codegen.recurrence.RecurrenceStage) (decay : codegen.recurrence.DecayKind)
    (dtype : codegen.ir.MmaDType) (c dk vb stages : Std.U32)
    (res : codegen.recurrence.plan.ChunkedRecurrenceResources)
    (k_swz v_swz : codegen.ir.SwizzleMode) : Prop :=
  let v_outer := match stage with | .ChunkOutput => dk.val | _ => c.val
  1 ≤ stages.val ∧ stages.val ≤ 8 ∧
  ChunkedFamilyTilesOk facts.family stage decay dtype c.val dk.val vb.val ∧
  (facts.supports_tma = true →
    Tma3dDescOk facts.family dtype c.val dk.val (tmaOuterBoxNat c.val) k_swz ∧
    Tma3dDescOk facts.family dtype v_outer vb.val (tmaOuterBoxNat v_outer) v_swz) ∧
  chunkedSmemBytesMin stage dtype c.val dk.val vb.val stages.val ≤ res.smem_bytes.val ∧
  res.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  128 ≤ res.threads_per_block.val ∧ res.threads_per_block.val ≤ 256 ∧
  res.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  res.tmem_columns.val ≤ facts.max_tmem_columns.val ∧
  res.tmem_columns.val ≤ 512 ∧
  (facts.family = .BlackwellTcgen05Tmem →
    ¬ (stage = .IntraChunkSolve ∧ decay = .PerKeyDim) →
    32 ≤ res.tmem_columns.val ∧
    chunkedTmemMin stage dtype c.val vb.val ≤ res.tmem_columns.val)

/-- End-to-end certified invariants of `RecurrenceLaunchPlan` across all 10 recurrence & conv1d kinds. -/
def RecurrencePlanOk (p : codegen.recurrence.plan.RecurrenceLaunchPlan)
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  p.family = facts.family ∧
  p.chunk_size.val > 0 ∧ p.key_dim.val > 0 ∧ p.value_block.val > 0 ∧
  1 ≤ p.stages.val ∧ p.stages.val ≤ 8 ∧
  128 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 256 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  p.tmem_columns.val ≤ facts.max_tmem_columns.val ∧
  p.tmem_columns.val ≤ 512 ∧
  (req.uses_pdl = true → facts.supports_pdl = true) ∧
  (req.kind = .DepthwiseConv1dFwd →
    p.conv_width = req.conv_width ∧ 1 ≤ p.conv_width.val ∧
    (p.conv_width.val = 1 → req.has_state_in = false ∧ req.has_state_out = false) ∧
    p.value_block = req.value_dim ∧ p.smem_bytes.val = 0 ∧ p.tmem_columns.val = 0 ∧
    req.batch.val ≤ 2147483647 ∧ (req.value_dim.val - 1) / p.threads_per_block.val + 1 ≤ 65535) ∧
  (req.kind = .DepthwiseConv1dBwd →
    p.conv_width = req.conv_width ∧ 1 ≤ p.conv_width.val ∧
    (p.conv_width.val = 1 → req.has_state_in = false ∧ req.has_state_out = false) ∧
    p.value_block = req.value_dim ∧ p.smem_bytes.val = 0 ∧ p.tmem_columns.val = 0 ∧
    (req.value_dim.val - 1) / p.threads_per_block.val + 1 ≤ 2147483647) ∧
  (req.kind = .RecurrentStep →
    req.seq_len.val = 1 ∧ p.key_dim = req.key_dim ∧ p.value_block = req.value_dim ∧
    req.batch.val * req.num_heads.val ≤ 2147483647 ∧
    stepSmemBytesMin false req.decay req.delta_rule req.key_dim.val req.value_dim.val ≤ p.smem_bytes.val ∧
    p.tmem_columns.val = 0) ∧
  (req.kind = .RecurrentStepPool →
    req.seq_len.val = 1 ∧ req.has_state_in = true ∧ req.has_state_out = true ∧
    p.key_dim = req.key_dim ∧ p.value_block = req.value_dim ∧
    req.batch.val * req.num_heads.val ≤ 2147483647 ∧
    stepSmemBytesMin false req.decay req.delta_rule req.key_dim.val req.value_dim.val ≤ p.smem_bytes.val ∧
    p.tmem_columns.val = 0) ∧
  (req.kind = .RecurrentBackward →
    req.has_state_in = true ∧ p.key_dim = req.key_dim ∧ p.value_block = req.value_dim ∧
    req.batch.val * req.num_heads.val ≤ 2147483647 ∧
    stepSmemBytesMin true req.decay req.delta_rule req.key_dim.val req.value_dim.val ≤ p.smem_bytes.val ∧
    p.tmem_columns.val = 0) ∧
  (req.kind = .ChunkBwdDqDh →
    (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
    p.chunk_size.val = 64 ∧ p.key_dim = req.key_dim ∧
    16 ≤ p.key_dim.val ∧ p.key_dim.val ≤ 256 ∧ p.key_dim.val % 16 = 0 ∧
    16 ≤ p.value_block.val ∧ p.value_block.val ≤ 128 ∧ p.value_block.val % 16 = 0 ∧
    req.seq_len.val % 64 = 0 ∧ req.value_dim.val % p.value_block.val = 0 ∧
    req.batch.val * req.num_heads.val ≤ 2147483647 ∧
    req.value_dim.val / p.value_block.val ≤ 65535 ∧
    p.smem_bytes.val = chunkBwdSmemBytes false req.decay req.delta_rule p.chunk_size.val req.key_dim.val p.value_block.val +
      (if p.stages.val ≤ 1 then 0 else
        chunkBwdStageBytes req.decay req.delta_rule p.chunk_size.val req.key_dim.val p.value_block.val) ∧
    p.smem_bytes.val % 1024 = 0 ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkBwdTmemMin false req.decay p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkBwdWyKey →
    (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
    p.chunk_size.val = 64 ∧ p.key_dim = req.key_dim ∧
    16 ≤ p.key_dim.val ∧ p.key_dim.val ≤ 256 ∧ p.key_dim.val % 16 = 0 ∧
    16 ≤ p.value_block.val ∧ p.value_block.val ≤ 128 ∧ p.value_block.val % 16 = 0 ∧
    req.seq_len.val % 64 = 0 ∧ req.value_dim.val % p.value_block.val = 0 ∧
    req.seq_len.val / 64 ≤ 2147483647 ∧ req.batch.val * req.num_heads.val ≤ 65535 ∧
    p.smem_bytes.val = chunkBwdSmemBytes true req.decay req.delta_rule p.chunk_size.val req.key_dim.val p.value_block.val ∧
    p.smem_bytes.val % 1024 = 0 ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkBwdTmemMin true req.decay p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkIntra →
    p.key_dim = req.key_dim ∧
    req.seq_len.val % p.chunk_size.val = 0 ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.has_state_in = false ∧ req.has_state_out = false ∧ req.accurate = false ∧
    req.batch.val * req.num_heads.val ≤ 65535 ∧
    (facts.supports_tma = true →
      Tma3dDescOk facts.family req.dtype p.chunk_size.val req.key_dim.val p.k_outer_box.val p.swizzle ∧
      Tma3dDescOk facts.family req.dtype p.chunk_size.val p.value_block.val p.v_outer_box.val p.v_swizzle) ∧
    ChunkedFamilyTilesOk facts.family .IntraChunkSolve req.decay req.dtype
      p.chunk_size.val req.key_dim.val p.value_block.val ∧
    chunkedSmemBytesMin .IntraChunkSolve req.dtype p.chunk_size.val req.key_dim.val p.value_block.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem → req.decay ≠ .PerKeyDim →
      32 ≤ p.tmem_columns.val ∧ chunkedTmemMin .IntraChunkSolve req.dtype p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkState →
    p.key_dim = req.key_dim ∧
    req.seq_len.val % p.chunk_size.val = 0 ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.has_state_in = false ∧ req.has_state_out = false ∧ req.accurate = false ∧
    req.batch.val * req.num_heads.val ≤ 65535 ∧
    (facts.supports_tma = true →
      Tma3dDescOk facts.family req.dtype p.chunk_size.val req.key_dim.val p.k_outer_box.val p.swizzle ∧
      Tma3dDescOk facts.family req.dtype p.chunk_size.val p.value_block.val p.v_outer_box.val p.v_swizzle) ∧
    ChunkedFamilyTilesOk facts.family .InterChunkState req.decay req.dtype
      p.chunk_size.val req.key_dim.val p.value_block.val ∧
    chunkedSmemBytesMin .InterChunkState req.dtype p.chunk_size.val req.key_dim.val p.value_block.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkedTmemMin .InterChunkState req.dtype p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkOutput →
    p.key_dim = req.key_dim ∧
    req.seq_len.val % p.chunk_size.val = 0 ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.has_state_in = false ∧ req.has_state_out = false ∧ req.accurate = false ∧
    req.batch.val * req.num_heads.val ≤ 65535 ∧
    (facts.supports_tma = true →
      Tma3dDescOk facts.family req.dtype p.chunk_size.val req.key_dim.val p.k_outer_box.val p.swizzle ∧
      Tma3dDescOk facts.family req.dtype req.key_dim.val p.value_block.val p.v_outer_box.val p.v_swizzle) ∧
    ChunkedFamilyTilesOk facts.family .ChunkOutput req.decay req.dtype
      p.chunk_size.val req.key_dim.val p.value_block.val ∧
    chunkedSmemBytesMin .ChunkOutput req.dtype p.chunk_size.val req.key_dim.val p.value_block.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkedTmemMin .ChunkOutput req.dtype p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val))

@[step]
private theorem check_conv1d_caps_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest) :
    codegen.recurrence.plan.check_conv1d_caps req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.conv_width.val = 1 → req.has_state_in = false ∧ req.has_state_out = false ⦄ := by
  unfold codegen.recurrence.plan.check_conv1d_caps
  have htail :
      (if req.conv_width = 1#u32 then
        if req.has_state_in = true then
          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidConvWidth)
        else if req.has_state_out = true then
          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidConvWidth)
        else do
          let o ← lift (U32.checked_add req.seq_len req.conv_width)
          let b2 := core.option.Option.is_none o
          if b2 = true then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
          else ok (core.result.Result.Ok ())
       else do
        let o ← lift (U32.checked_add req.seq_len req.conv_width)
        let b2 := core.option.Option.is_none o
        if b2 = true then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
        else ok (core.result.Result.Ok ())) ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.conv_width.val = 1 → req.has_state_in = false ∧ req.has_state_out = false ⦄ := by
    by_cases hw1 : req.conv_width = 1#u32
    · simp only [hw1, ↓reduceIte]
      cases hsin : req.has_state_in
      · simp only [Bool.false_eq_true, ↓reduceIte]
        cases hsout : req.has_state_out
        · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
          cases U32.checked_add req.seq_len 1#u32 with
          | none => simp only [core.option.Option.is_none, Option.isNone, ↓reduceIte, WP.spec_ok]
          | some _ => simp only [core.option.Option.is_none, Option.isNone, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro _; exact ⟨trivial, trivial⟩
        · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hw1, ↓reduceIte, lift, bind_ok]
      have hwne : req.conv_width.val ≠ 1 := by scalar_tac
      cases U32.checked_add req.seq_len req.conv_width with
      | none => simp only [core.option.Option.is_none, Option.isNone, ↓reduceIte, WP.spec_ok]
      | some _ => simp only [core.option.Option.is_none, Option.isNone, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h hwne
  cases req.dtype <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  all_goals
    cases req.delta_rule <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    cases req.decay <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    cases req.has_skip <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    by_cases hrc : req.requested_chunk_size > 1#u32
    · simp only [hrc, ↓reduceIte, WP.spec_ok]
    · simp only [hrc, ↓reduceIte]
      by_cases hrv : req.requested_value_block > 0#u32
      · simp only [hrv, ↓reduceIte]
        by_cases hne : req.requested_value_block != req.value_dim
        · simp only [hne, ↓reduceIte, WP.spec_ok]
        · simp only [hne]; exact htail
      · simp only [hrv, ↓reduceIte]; exact htail

private theorem plan_conv1d_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (hkind : req.kind = .DepthwiseConv1dFwd ∨ req.kind = .DepthwiseConv1dBwd) :
    codegen.recurrence.plan.plan_conv1d req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts ⦄ := by
  unfold codegen.recurrence.plan.plan_conv1d
  step as ⟨rc, hrc⟩
  cases rc with
  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [rec_try_branch_ok, bind_ok]
    step as ⟨rv, hrv⟩
    cases rv with
    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [rec_try_branch_ok, bind_ok]
      obtain ⟨hw1, hc_pos, hpdl, htp128, htp256, _, htp_hw⟩ := hrv
      have hsub_fit : req.value_dim.val ≥ 1 := hc_pos
      step as ⟨i, hi⟩
      have hval_pos : val.val > 0 := by omega
      step as ⟨i1, hi1⟩
      have hadd_fit : i1.val + 1 ≤ U32.max := by
        have hdiv_le : i.val / val.val ≤ i.val := Nat.div_le_self _ _
        rw [U32.max_eq]; scalar_tac
      step as ⟨c_blocks, hcb⟩
      have hcb_eq : c_blocks.val = (req.value_dim.val - 1) / val.val + 1 := by rw [hcb, hi1, hi]
      rcases hkind with hk | hk
      · rw [hk]; simp only [bind_ok, ↓reduceIte]
        by_cases hbx : req.batch > codegen.recurrence.plan.CUDA_MAX_GRID_X
        · simp only [hbx, ↓reduceIte, WP.spec_ok]
        · simp only [hbx, ↓reduceIte]
          by_cases hcy : c_blocks > codegen.recurrence.plan.CUDA_MAX_GRID_YZ
          · simp only [hcy, ↓reduceIte, WP.spec_ok]
          · simp only [hcy, ↓reduceIte]
            rw [WP.spec_ok]; unfold RecurrencePlanOk
            have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
              simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
            have hgy : codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
              simp [codegen.recurrence.plan.CUDA_MAX_GRID_YZ]
            have hb_le : req.batch.val ≤ 2147483647 := by scalar_tac
            have hc_le : (req.value_dim.val - 1) / val.val + 1 ≤ 65535 := by scalar_tac
            exact ⟨rfl, by scalar_tac, by scalar_tac, hc_pos, by scalar_tac, by scalar_tac, htp128, htp256, htp_hw,
              by scalar_tac, by scalar_tac, by scalar_tac, hpdl,
              (fun _ => ⟨rfl, hw1, hrc, rfl, rfl, rfl, hb_le, hc_le⟩),
              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
              (fun h => by rw [hk] at h; cases h)⟩
      · rw [hk]; simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
        by_cases hcx : c_blocks > codegen.recurrence.plan.CUDA_MAX_GRID_X
        · simp only [hcx, ↓reduceIte, WP.spec_ok]
        · simp only [hcx, ↓reduceIte]
          rw [WP.spec_ok]; unfold RecurrencePlanOk
          have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
            simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
          have hc_le : (req.value_dim.val - 1) / val.val + 1 ≤ 2147483647 := by scalar_tac
          exact ⟨rfl, by scalar_tac, by scalar_tac, hc_pos, by scalar_tac, by scalar_tac, htp128, htp256, htp_hw,
            by scalar_tac, by scalar_tac, by scalar_tac, hpdl,
            (fun h => by rw [hk] at h; cases h),
            (fun _ => ⟨rfl, hw1, hrc, rfl, rfl, rfl, hc_le⟩),
            (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
            (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
            (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
            (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h)⟩

@[step]
private theorem step_or_bwd_state_ok_spec
    (is_bwd is_pool has_state_in has_state_out : Bool) :
    codegen.recurrence.plan.step_or_bwd_state_ok is_bwd is_pool has_state_in has_state_out ⦃ b =>
      b = true →
        (is_bwd = true → has_state_in = true) ∧
        (is_bwd = false → is_pool = true → has_state_in = true ∧ has_state_out = true) ⦄ := by
  unfold codegen.recurrence.plan.step_or_bwd_state_ok
  cases is_bwd
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases is_pool
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro _; exact ⟨(fun h => by cases h), (fun _ h => by cases h)⟩
    · cases has_state_in
      · simp only [↓reduceIte, Bool.false_eq_true, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte, WP.spec_ok]
        intro hs; exact ⟨(fun h => by cases h), fun _ _ => ⟨trivial, hs⟩⟩
  · simp only [↓reduceIte, WP.spec_ok]
    intro hs; exact ⟨fun _ => hs, (fun h _ => by cases h)⟩

set_option maxHeartbeats 400000 in
private theorem plan_step_or_bwd_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (hkind : req.kind = .RecurrentStep ∨ req.kind = .RecurrentStepPool ∨ req.kind = .RecurrentBackward)
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.recurrence.plan.plan_step_or_bwd req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts ⦄ := by
  unfold codegen.recurrence.plan.plan_step_or_bwd
  have hdt :
      (match req.dtype with
       | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
       | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false | .MxFp4 => ok false) ⦃ _ => True ⦄ := by
    cases req.dtype <;> simp only [WP.spec_ok]
  apply WP.spec_bind hdt; intro bdt _
  cases bdt
  · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
  · rw [ite_eq_left rfl]
    by_cases hnh : req.num_heads = 0#u32
    · simp only [hnh, ↓reduceIte, WP.spec_ok]
    · simp only [hnh, ↓reduceIte]
      by_cases hdk : req.key_dim = 0#u32
      · simp only [hdk, ↓reduceIte, WP.spec_ok]
      · simp only [hdk, ↓reduceIte]
        by_cases hdv : req.value_dim = 0#u32
        · simp only [hdv, ↓reduceIte, WP.spec_ok]
        · simp only [hdv, ↓reduceIte]
          have hdk_pos : req.key_dim.val > 0 := by scalar_tac
          have hdv_pos : req.value_dim.val > 0 := by scalar_tac
          by_cases hcw : req.conv_width > 0#u32
          · simp only [hcw, ↓reduceIte, WP.spec_ok]
          · simp only [hcw, ↓reduceIte]
            cases req.has_silu
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases req.has_bias
              · simp only [Bool.false_eq_true, ↓reduceIte]
                by_cases hrc : req.requested_chunk_size > 1#u32
                · simp only [hrc, ↓reduceIte, WP.spec_ok]
                · simp only [hrc, ↓reduceIte]
                  have hbody : ∀ (is_bwd is_pool : Bool),
                      (is_bwd = false → is_pool = false → req.kind = .RecurrentStep ∧ req.seq_len.val = 1) →
                      (is_bwd = false → is_pool = true → req.kind = .RecurrentStepPool ∧ req.seq_len.val = 1 ∧ req.has_state_in = true ∧ req.has_state_out = true) →
                      (is_bwd = true → req.kind = .RecurrentBackward ∧ req.has_state_in = true) →
                      (do
                        let i ← lift (UScalar.cast .U64 req.batch)
                        let i1 ← lift (UScalar.cast .U64 req.num_heads)
                        let bh ← i * i1
                        let i2 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X)
                        if bh > i2 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                        else
                          let o ← lift (U32.checked_mul req.key_dim req.value_dim)
                          match o with
                          | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                          | some v =>
                            let o1 ← lift (U32.checked_mul v 4#u32)
                            let b2 := core.option.Option.is_none o1
                            if b2 = true then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                            else if 128#u32 > facts.max_threads_per_block then
                              ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                            else
                              let r ← codegen.recurrence.plan.compute_step_smem is_bwd req.decay req.delta_rule req.key_dim req.value_dim facts.max_smem_bytes
                              let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                              match cf with
                              | .Continue val =>
                                ok (core.result.Result.Ok
                                  ({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                     value_block := req.value_dim, conv_width := 0#u32, stages := 1#u32,
                                     threads_per_block := 128#u32, smem_bytes := val, tmem_columns := 0#u32,
                                     swizzle := codegen.ir.SwizzleMode.None, v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                              | .Break residual =>
                                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                                  codegen.recurrence.plan.RecurrenceLaunchPlan
                                  (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual) ⦃ r =>
                        match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts ⦄ := by
                    intro is_bwd is_pool hst hpl hbwd
                    simp only [lift, bind_ok]
                    have hmul_fit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 req.num_heads).val ≤ U64.max := by
                      have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
                      have h2 : (UScalar.cast .U64 req.num_heads).val ≤ U32.max := by scalar_tac
                      rw [U32.max_eq] at h1 h2; rw [U64.max_eq]; nlinarith
                    step as ⟨bh, hbh⟩
                    by_cases hgt : bh > UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X
                    · simp only [hgt, ↓reduceIte, WP.spec_ok]
                    · simp only [hgt, ↓reduceIte]
                      have hbh_le : req.batch.val * req.num_heads.val ≤ 2147483647 := by
                        have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
                          simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
                        have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                        have h2 : (UScalar.cast .U64 req.num_heads).val = req.num_heads.val := by scalar_tac
                        have h3 : (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X).val = codegen.recurrence.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                        have hle : bh.val ≤ (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X).val := by scalar_tac
                        rw [hbh, h1, h2] at hle; omega
                      cases U32.checked_mul req.key_dim req.value_dim with
                      | none => simp only [WP.spec_ok]
                      | some v =>
                        dsimp only
                        cases U32.checked_mul v 4#u32 with
                        | none => simp only [Option.isNone, ↓reduceIte, WP.spec_ok]
                        | some _ =>
                          simp only [Option.isNone, Bool.false_eq_true, ↓reduceIte]
                          by_cases hth : 128#u32 > facts.max_threads_per_block
                          · simp only [hth, ↓reduceIte, WP.spec_ok]
                          · simp only [hth, ↓reduceIte]
                            step as ⟨r, hr⟩
                            cases r with
                            | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                            | Ok val =>
                              simp only [rec_try_branch_ok, bind_ok]
                              rw [WP.spec_ok]; unfold RecurrencePlanOk
                              obtain ⟨hsm_min, hsm_max⟩ := hr
                              cases is_bwd
                              · cases is_pool
                                · obtain ⟨hk, hseq1⟩ := hst rfl rfl
                                  exact ⟨rfl, by scalar_tac, hdk_pos, hdv_pos, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                                    by scalar_tac, hsm_max, by scalar_tac, by scalar_tac, hpdl,
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun _ => ⟨hseq1, rfl, rfl, hbh_le, hsm_min, rfl⟩),
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun h => by rw [hk] at h; cases h)⟩
                                · obtain ⟨hk, hseq1, hsin, hsout⟩ := hpl rfl rfl
                                  exact ⟨rfl, by scalar_tac, hdk_pos, hdv_pos, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                                    by scalar_tac, hsm_max, by scalar_tac, by scalar_tac, hpdl,
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun h => by rw [hk] at h; cases h),
                                    (fun _ => ⟨hseq1, hsin, hsout, rfl, rfl, hbh_le, hsm_min, rfl⟩),
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                    (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h)⟩
                              · obtain ⟨hk, hsin⟩ := hbwd rfl
                                exact ⟨rfl, by scalar_tac, hdk_pos, hdv_pos, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                                  by scalar_tac, hsm_max, by scalar_tac, by scalar_tac, hpdl,
                                  (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                  (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                  (fun _ => ⟨hsin, rfl, rfl, hbh_le, hsm_min, rfl⟩),
                                  (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                  (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                                  (fun h => by rw [hk] at h; cases h)⟩
                  have hdispatch :
                      (do
                        let (rkk, is_bwd) ←
                          match req.kind with
                          | .ChunkIntra => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkIntra, false)
                          | .ChunkState => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkState, false)
                          | .ChunkOutput => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkOutput, false)
                          | .RecurrentStep => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentStep, false)
                          | .RecurrentStepPool => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentStepPool, false)
                          | .RecurrentStepStaged => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentStepStaged, false)
                          | .RecurrentBackward => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentBackward, true)
                          | .ChunkBwdDqDh => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkBwdDqDh, false)
                          | .ChunkBwdWyKey => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkBwdWyKey, false)
                          | .DepthwiseConv1dFwd => ok (codegen.recurrence.plan.RecurrenceKernelKind.DepthwiseConv1dFwd, false)
                          | .DepthwiseConv1dBwd => ok (codegen.recurrence.plan.RecurrenceKernelKind.DepthwiseConv1dBwd, false)
                        let is_pool ←
                          match rkk with
                          | .ChunkIntra => ok false | .ChunkState => ok false | .ChunkOutput => ok false
                          | .RecurrentStep => ok false | .RecurrentStepPool => ok true | .RecurrentStepStaged => ok false | .RecurrentBackward => ok false
                          | .ChunkBwdDqDh => ok false | .ChunkBwdWyKey => ok false
                          | .DepthwiseConv1dFwd => ok false | .DepthwiseConv1dBwd => ok false
                        if is_bwd = true then
                          let b1 ← codegen.recurrence.plan.step_or_bwd_state_ok is_bwd is_pool req.has_state_in req.has_state_out
                          if b1 = true then
                            let i ← lift (UScalar.cast .U64 req.batch)
                            let i1 ← lift (UScalar.cast .U64 req.num_heads)
                            let bh ← i * i1
                            let i2 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X)
                            if bh > i2 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                            else
                              let o ← lift (U32.checked_mul req.key_dim req.value_dim)
                              match o with
                              | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                              | some v =>
                                let o1 ← lift (U32.checked_mul v 4#u32)
                                let b2 := core.option.Option.is_none o1
                                if b2 = true then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                                else if 128#u32 > facts.max_threads_per_block then
                                  ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                                else
                                  let r ← codegen.recurrence.plan.compute_step_smem is_bwd req.decay req.delta_rule req.key_dim req.value_dim facts.max_smem_bytes
                                  let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                                  match cf with
                                  | .Continue val =>
                                    ok (core.result.Result.Ok
                                      ({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                         value_block := req.value_dim, conv_width := 0#u32, stages := 1#u32,
                                         threads_per_block := 128#u32, smem_bytes := val, tmem_columns := 0#u32,
                                         swizzle := codegen.ir.SwizzleMode.None, v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                                  | .Break residual =>
                                    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                                      codegen.recurrence.plan.RecurrenceLaunchPlan
                                      (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
                          else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                        else if req.seq_len != 1#u32 then
                          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                        else
                          let b1 ← codegen.recurrence.plan.step_or_bwd_state_ok is_bwd is_pool req.has_state_in req.has_state_out
                          if b1 = true then
                            let i ← lift (UScalar.cast .U64 req.batch)
                            let i1 ← lift (UScalar.cast .U64 req.num_heads)
                            let bh ← i * i1
                            let i2 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X)
                            if bh > i2 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                            else
                              let o ← lift (U32.checked_mul req.key_dim req.value_dim)
                              match o with
                              | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                              | some v =>
                                let o1 ← lift (U32.checked_mul v 4#u32)
                                let b2 := core.option.Option.is_none o1
                                if b2 = true then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                                else if 128#u32 > facts.max_threads_per_block then
                                  ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                                else
                                  let r ← codegen.recurrence.plan.compute_step_smem is_bwd req.decay req.delta_rule req.key_dim req.value_dim facts.max_smem_bytes
                                  let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                                  match cf with
                                  | .Continue val =>
                                    ok (core.result.Result.Ok
                                      ({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                         value_block := req.value_dim, conv_width := 0#u32, stages := 1#u32,
                                         threads_per_block := 128#u32, smem_bytes := val, tmem_columns := 0#u32,
                                         swizzle := codegen.ir.SwizzleMode.None, v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                                  | .Break residual =>
                                    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                                      codegen.recurrence.plan.RecurrenceLaunchPlan
                                      (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
                          else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)) ⦃ r =>
                      match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts ⦄ := by
                    have hkb :
                        (match req.kind with
                         | .ChunkIntra => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkIntra, false)
                         | .ChunkState => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkState, false)
                         | .ChunkOutput => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkOutput, false)
                         | .RecurrentStep => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentStep, false)
                         | .RecurrentStepPool => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentStepPool, false)
                         | .RecurrentStepStaged => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentStepStaged, false)
                         | .RecurrentBackward => ok (codegen.recurrence.plan.RecurrenceKernelKind.RecurrentBackward, true)
                         | .ChunkBwdDqDh => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkBwdDqDh, false)
                         | .ChunkBwdWyKey => ok (codegen.recurrence.plan.RecurrenceKernelKind.ChunkBwdWyKey, false)
                         | .DepthwiseConv1dFwd => ok (codegen.recurrence.plan.RecurrenceKernelKind.DepthwiseConv1dFwd, false)
                         | .DepthwiseConv1dBwd => ok (codegen.recurrence.plan.RecurrenceKernelKind.DepthwiseConv1dBwd, false)) ⦃ p =>
                          p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .RecurrentBackward) ⦄ := by
                      cases req.kind <;> simp
                    apply rec_spec_bind_prod2 hkb
                    intro rkk is_bwd ⟨hrkk, hbwd_iff⟩
                    dsimp only at hrkk hbwd_iff
                    have hpl_s :
                        (match rkk with
                         | .ChunkIntra => ok false | .ChunkState => ok false | .ChunkOutput => ok false
                         | .RecurrentStep => ok false | .RecurrentStepPool => ok true | .RecurrentStepStaged => ok false | .RecurrentBackward => ok false
                         | .ChunkBwdDqDh => ok false | .ChunkBwdWyKey => ok false
                         | .DepthwiseConv1dFwd => ok false | .DepthwiseConv1dBwd => ok false) ⦃ b =>
                          b = true ↔ rkk = .RecurrentStepPool ⦄ := by
                      cases rkk <;> simp
                    apply WP.spec_bind hpl_s
                    intro is_pool hpool_iff
                    rcases hkind with hk | hk | hk
                    · have hb_f : is_bwd = false := by cases hb : is_bwd; rfl; have := hbwd_iff.mp hb; rw [hk] at this; cases this
                      have hp_f : is_pool = false := by cases hp : is_pool; rfl; have := hpool_iff.mp hp; rw [hrkk, hk] at this; cases this
                      rw [hb_f, hp_f, ite_eq_right Bool.false_ne_true]
                      by_cases hseq : (req.seq_len != 1#u32) = true
                      · rw [ite_eq_left hseq, WP.spec_ok]; trivial
                      · rw [ite_eq_right hseq]
                        have hseq1 : req.seq_len.val = 1 := by scalar_tac
                        step as ⟨b1, _⟩
                        cases b1
                        · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
                        · rw [ite_eq_left rfl]
                          exact hbody false false (fun _ _ => ⟨hk, hseq1⟩) (fun _ h => by cases h) (fun h => by cases h)
                    · have hb_f : is_bwd = false := by cases hb : is_bwd; rfl; have := hbwd_iff.mp hb; rw [hk] at this; cases this
                      have hp_t : is_pool = true := hpool_iff.mpr (by rw [hrkk, hk])
                      rw [hb_f, hp_t, ite_eq_right Bool.false_ne_true]
                      by_cases hseq : (req.seq_len != 1#u32) = true
                      · rw [ite_eq_left hseq, WP.spec_ok]; trivial
                      · rw [ite_eq_right hseq]
                        have hseq1 : req.seq_len.val = 1 := by scalar_tac
                        step as ⟨b1, hb1⟩
                        cases b1
                        · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
                        · rw [ite_eq_left rfl]
                          obtain ⟨hsin, hsout⟩ := (hb1 rfl).2
                          exact hbody false true (fun _ h => by cases h) (fun _ _ => ⟨hk, hseq1, hsin, hsout⟩) (fun h => by cases h)
                    · have hb_t : is_bwd = true := hbwd_iff.mpr hk
                      have hp_f : is_pool = false := by cases hp : is_pool; rfl; have := hpool_iff.mp hp; rw [hrkk, hk] at this; cases this
                      rw [hb_t, hp_f, ite_eq_left rfl]
                      step as ⟨b1, hb1⟩
                      cases b1
                      · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
                      · rw [ite_eq_left rfl]
                        have hsin := (hb1 rfl).1
                        exact hbody true false (fun h _ => by cases h) (fun h _ => by cases h) (fun _ => ⟨hk, hsin⟩)
                  by_cases hrv : req.requested_value_block > 0#u32
                  · simp only [hrv, ↓reduceIte]
                    by_cases hne : req.requested_value_block != req.value_dim
                    · simp only [hne, ↓reduceIte, WP.spec_ok]
                    · simp only [hne]; exact hdispatch
                  · simp only [hrv, ↓reduceIte]; exact hdispatch
              · simp only [↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]

@[step]
private theorem compute_chunk_bwd_g_bytes_spec
    (decay : codegen.recurrence.DecayKind) (chunk_size key_dim : Std.U32) :
    codegen.recurrence.plan.compute_chunk_bwd_g_bytes decay chunk_size key_dim ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok g => g.val = chunkBwdGBytes decay chunk_size.val key_dim.val ∧ g.val % 1024 = 0 ⦄ := by
  unfold codegen.recurrence.plan.compute_chunk_bwd_g_bytes
  cases decay with
  | None => simp only [WP.spec_ok, chunkBwdGBytes]; decide
  | PerHead =>
    simp only [lift, bind_ok]
    cases hm : U32.checked_mul chunk_size 4#u32 with
    | none => simp only [WP.spec_ok]
    | some v =>
      have hv := rec_u32_checked_mul_some hm
      have h4 : (4#u32 : U32).val = 4 := by decide
      rw [h4] at hv; dsimp only
      apply WP.spec_bind (checked_align_up_spec v 1024#u32)
      intro o ho
      cases o with
      | none => simp only [WP.spec_ok]
      | some v1 =>
        simp only [WP.spec_ok, chunkBwdGBytes]
        have heq := rec_alignUp1024_eq_of_bounds ho.2.2.1 ho.2.2.2.1 ho.2.2.2.2
        rw [hv] at heq
        exact ⟨heq, ho.2.2.2.2⟩
  | PerKeyDim =>
    simp only [lift, bind_ok]
    cases hm1 : U32.checked_mul chunk_size key_dim with
    | none => simp only [WP.spec_ok]
    | some v =>
      have hv := rec_u32_checked_mul_some hm1; dsimp only
      cases hm2 : U32.checked_mul v 4#u32 with
      | none => simp only [WP.spec_ok]
      | some v1 =>
        have hv1 := rec_u32_checked_mul_some hm2
        have h4 : (4#u32 : U32).val = 4 := by decide
        rw [h4] at hv1; dsimp only
        apply WP.spec_bind (checked_align_up_spec v1 1024#u32)
        intro o ho
        cases o with
        | none => simp only [WP.spec_ok]
        | some v2 =>
          simp only [WP.spec_ok, chunkBwdGBytes]
          have heq := rec_alignUp1024_eq_of_bounds ho.2.2.1 ho.2.2.2.1 ho.2.2.2.2
          rw [hv1, hv] at heq
          exact ⟨heq, ho.2.2.2.2⟩

/-- `derive_chunk_bwd_smem_layout` never panics and certifies exact 1024B-aligned layout-size SMEM
and ordered non-overlapping offsets (`ChunkBwdSmemLayoutOk`) across `ChunkBwdDqDh` and `ChunkBwdWyKey`. -/
@[step]
theorem derive_chunk_bwd_smem_layout_spec
    (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (chunk_size key_dim value_block : Std.U32) :
    codegen.recurrence.plan.derive_chunk_bwd_smem_layout is_wy_key decay delta_rule chunk_size key_dim value_block ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok lay =>
        ChunkBwdSmemLayoutOk lay is_wy_key decay delta_rule chunk_size.val key_dim.val value_block.val ⦄ := by
  unfold codegen.recurrence.plan.derive_chunk_bwd_smem_layout
  have h1024 : (1024#u32 : U32).val = 1024 := by decide
  have h2v : (2#u32 : U32).val = 2 := by decide
  have h4v : (4#u32 : U32).val = 4 := by decide
  apply WP.spec_bind (checked_align_up_spec key_dim 64#u32)
  intro o ho0
  cases o with
  | none => simp only [WP.spec_ok]
  | some v =>
    have hdkp : v.val = alignUp key_dim.val 64 :=
      rec_alignUp64_eq_of_bounds ho0.2.2.1 ho0.2.2.2.1 ho0.2.2.2.2
    step as ⟨rg, hrg⟩
    cases rg with
    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [rec_try_branch_ok, bind_ok, lift]
      obtain ⟨hval_eq, hval_mod⟩ := hrg
      cases ha1 : U32.checked_add 1024#u32 val with
      | none => simp only [WP.spec_ok]
      | some v1 =>
        have hv1 := rec_u32_checked_add_some ha1; rw [h1024] at hv1; dsimp only
        cases is_wy_key
        · rw [ite_eq_right Bool.false_ne_true]
          cases hm1 : U32.checked_mul chunk_size v with | none => simp only [WP.spec_ok] | some v2 =>
          have hv2 := rec_u32_checked_mul_some hm1; dsimp only
          cases hm2 : U32.checked_mul v2 2#u32 with | none => simp only [WP.spec_ok] | some b =>
          have hb := rec_u32_checked_mul_some hm2; rw [h2v] at hb; dsimp only
          apply WP.spec_bind (checked_align_up_spec b 1024#u32); intro o4 ho4
          cases o4 with | none => simp only [WP.spec_ok] | some v3 =>
          have hv3_eq := rec_alignUp1024_eq_of_bounds ho4.2.2.1 ho4.2.2.2.1 ho4.2.2.2.2
          have hv3_m := ho4.2.2.2.2; dsimp only
          cases hm3 : U32.checked_mul chunk_size value_block with | none => simp only [WP.spec_ok] | some v4 =>
          have hv4 := rec_u32_checked_mul_some hm3; dsimp only
          cases hm4 : U32.checked_mul v4 2#u32 with | none => simp only [WP.spec_ok] | some b1 =>
          have hb1 := rec_u32_checked_mul_some hm4; rw [h2v] at hb1; dsimp only
          apply WP.spec_bind (checked_align_up_spec b1 1024#u32); intro o7 ho7
          cases o7 with | none => simp only [WP.spec_ok] | some v5 =>
          have hv5_eq := rec_alignUp1024_eq_of_bounds ho7.2.2.1 ho7.2.2.2.1 ho7.2.2.2.2
          have hv5_m := ho7.2.2.2.2; dsimp only
          cases hm5 : U32.checked_mul chunk_size chunk_size with | none => simp only [WP.spec_ok] | some v6 =>
          have hv6 := rec_u32_checked_mul_some hm5; dsimp only
          cases hm6 : U32.checked_mul v6 2#u32 with | none => simp only [WP.spec_ok] | some b2 =>
          have hb2 := rec_u32_checked_mul_some hm6; rw [h2v] at hb2; dsimp only
          apply WP.spec_bind (checked_align_up_spec b2 1024#u32); intro o10 ho10
          cases o10 with | none => simp only [WP.spec_ok] | some v7 =>
          have hv7_eq := rec_alignUp1024_eq_of_bounds ho10.2.2.1 ho10.2.2.2.1 ho10.2.2.2.2
          have hv7_m := ho10.2.2.2.2; dsimp only
          cases hm7 : U32.checked_mul v value_block with | none => simp only [WP.spec_ok] | some v8 =>
          have hv8 := rec_u32_checked_mul_some hm7; dsimp only
          cases hm8 : U32.checked_mul v8 4#u32 with | none => simp only [WP.spec_ok] | some v9 =>
          have hv9 := rec_u32_checked_mul_some hm8; rw [h4v] at hv9; dsimp only
          apply WP.spec_bind (checked_align_up_spec v9 1024#u32); intro o13 ho13
          cases o13 with | none => simp only [WP.spec_ok] | some v10 =>
          have hv10_eq := rec_alignUp1024_eq_of_bounds ho13.2.2.1 ho13.2.2.2.1 ho13.2.2.2.2
          have hv10_m := ho13.2.2.2.2; dsimp only
          cases hm9 : U32.checked_mul v8 2#u32 with | none => simp only [WP.spec_ok] | some v11 =>
          have hv11 := rec_u32_checked_mul_some hm9; rw [h2v] at hv11; dsimp only
          apply WP.spec_bind (checked_align_up_spec v11 1024#u32); intro o15 ho15
          cases o15 with | none => simp only [WP.spec_ok] | some v12 =>
          have hv12_eq := rec_alignUp1024_eq_of_bounds ho15.2.2.1 ho15.2.2.2.1 ho15.2.2.2.2
          have hv12_m := ho15.2.2.2.2; dsimp only
          cases ha16 : U32.checked_add v1 v3 with | none => simp only [WP.spec_ok] | some v13 =>
          have hv13 := rec_u32_checked_add_some ha16; dsimp only
          cases ha17 : U32.checked_add v13 v3 with | none => simp only [WP.spec_ok] | some v14 =>
          have hv14 := rec_u32_checked_add_some ha17; dsimp only
          cases ha18 : U32.checked_add v14 v5 with | none => simp only [WP.spec_ok] | some v15 =>
          have hv15 := rec_u32_checked_add_some ha18; dsimp only
          have hdw : (if delta_rule = true then ok v3 else ok 0#u32) ⦃ d =>
              d.val = (if delta_rule = true then v3.val else 0) ∧ d.val % 1024 = 0 ⦄ := by
            cases delta_rule
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨rfl, by decide⟩
            · simp only [↓reduceIte, WP.spec_ok]; exact ⟨trivial, by rw [h1024] at hv3_m; exact hv3_m⟩
          apply WP.spec_bind hdw; intro w_b ⟨hw_eq, hw_m⟩
          cases ha19 : U32.checked_add v15 w_b with | none => simp only [WP.spec_ok] | some v16 =>
          have hv16 := rec_u32_checked_add_some ha19; dsimp only
          rw [hb2, hv6] at hv7_eq; rw [h1024] at hv7_m
          have hsb : (match decay with
                | codegen.recurrence.DecayKind.None => ok 0#u32
                | codegen.recurrence.DecayKind.PerHead => ok 0#u32
                | codegen.recurrence.DecayKind.PerKeyDim => ok v7) ⦃ s =>
              s.val = chunkBwdGramBytes decay chunk_size.val ∧ s.val % 1024 = 0 ⦄ := by
            cases decay
            · rw [WP.spec_ok]; exact ⟨rfl, by decide⟩
            · rw [WP.spec_ok]; exact ⟨rfl, by decide⟩
            · rw [WP.spec_ok]; exact ⟨hv7_eq, hv7_m⟩
          apply WP.spec_bind hsb; intro s_b ⟨hsb_eq, hsb_m⟩
          cases ha20 : U32.checked_add v16 s_b with | none => simp only [WP.spec_ok] | some v17 =>
          have hv17 := rec_u32_checked_add_some ha20; dsimp only
          cases ha21 : U32.checked_add v17 v10 with | none => simp only [WP.spec_ok] | some v18 =>
          have hv18 := rec_u32_checked_add_some ha21; dsimp only
          cases ha22 : U32.checked_add v18 v12 with | none => simp only [WP.spec_ok] | some v19 =>
          have hv19 := rec_u32_checked_add_some ha22
          simp only [WP.spec_ok, ChunkBwdSmemLayoutOk, chunkBwdSmemBytes, ↓reduceIte]
          rw [h1024] at hv3_m hv5_m hv10_m hv12_m
          rw [hval_eq] at hv1; rw [hb, hv2, hdkp] at hv3_eq; rw [hb1, hv4] at hv5_eq
          rw [hv9, hv8, hdkp] at hv10_eq; rw [hv11, hv8, hdkp] at hv12_eq
          rw [hv3_eq] at hw_eq
          exact ⟨by omega, by omega, h1024,
            (fun _ => ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩),
            (fun h => by cases h)⟩
        · rw [ite_eq_left rfl]
          cases hm1 : U32.checked_mul chunk_size chunk_size with | none => simp only [WP.spec_ok] | some v2 =>
          have hv2 := rec_u32_checked_mul_some hm1; dsimp only
          cases hm2 : U32.checked_mul v2 4#u32 with | none => simp only [WP.spec_ok] | some b =>
          have hb := rec_u32_checked_mul_some hm2; rw [h4v] at hb; dsimp only
          apply WP.spec_bind (checked_align_up_spec b 1024#u32); intro o4 ho4
          cases o4 with | none => simp only [WP.spec_ok] | some v3 =>
          have hv3_eq := rec_alignUp1024_eq_of_bounds ho4.2.2.1 ho4.2.2.2.1 ho4.2.2.2.2
          have hv3_m := ho4.2.2.2.2; rw [h1024] at hv3_m; dsimp only
          cases hm3 : U32.checked_mul chunk_size key_dim with | none => simp only [WP.spec_ok] | some v4 =>
          have hv4 := rec_u32_checked_mul_some hm3; dsimp only
          cases hm4 : U32.checked_mul v4 4#u32 with | none => simp only [WP.spec_ok] | some b1 =>
          have hb1 := rec_u32_checked_mul_some hm4; rw [h4v] at hb1; dsimp only
          apply WP.spec_bind (checked_align_up_spec b1 1024#u32); intro o7 ho7
          cases o7 with | none => simp only [WP.spec_ok] | some v5 =>
          have hv5_eq := rec_alignUp1024_eq_of_bounds ho7.2.2.1 ho7.2.2.2.1 ho7.2.2.2.2
          have hv5_m := ho7.2.2.2.2; rw [h1024] at hv5_m; dsimp only
          have hdw : (if delta_rule = true then ok v5 else ok 0#u32) ⦃ d =>
              d.val = (if delta_rule = true then v5.val else 0) ∧ d.val % 1024 = 0 ⦄ := by
            cases delta_rule
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨rfl, by decide⟩
            · simp only [↓reduceIte, WP.spec_ok]; exact ⟨trivial, hv5_m⟩
          apply WP.spec_bind hdw; intro dw_b ⟨hdw_eq, hdw_m⟩
          have hsac : (if value_block > key_dim then ok value_block else ok key_dim) ⦃ c =>
              c.val = max value_block.val key_dim.val ⦄ := by
            by_cases hc : value_block > key_dim
            · simp only [hc, ↓reduceIte, WP.spec_ok]
              have : key_dim.val < value_block.val := by scalar_tac
              omega
            · simp only [hc, ↓reduceIte, WP.spec_ok]
              have : value_block.val ≤ key_dim.val := by scalar_tac
              omega
          apply WP.spec_bind hsac; intro stage_a_cols hsac_eq
          cases hm5 : U32.checked_mul chunk_size stage_a_cols with | none => simp only [WP.spec_ok] | some v6 =>
          have hv6 := rec_u32_checked_mul_some hm5; dsimp only
          cases hm6 : U32.checked_mul v6 2#u32 with | none => simp only [WP.spec_ok] | some b2 =>
          have hb2 := rec_u32_checked_mul_some hm6; rw [h2v] at hb2; dsimp only
          apply WP.spec_bind (checked_align_up_spec b2 1024#u32); intro o10 ho10
          cases o10 with | none => simp only [WP.spec_ok] | some v7 =>
          have hv7_eq := rec_alignUp1024_eq_of_bounds ho10.2.2.1 ho10.2.2.2.1 ho10.2.2.2.2
          have hv7_m := ho10.2.2.2.2; rw [h1024] at hv7_m; dsimp only
          have hsbr : (if chunk_size > key_dim then ok chunk_size else ok key_dim) ⦃ r =>
              r.val = max chunk_size.val key_dim.val ⦄ := by
            by_cases hc : chunk_size > key_dim
            · simp only [hc, ↓reduceIte, WP.spec_ok]
              have : key_dim.val < chunk_size.val := by scalar_tac
              omega
            · simp only [hc, ↓reduceIte, WP.spec_ok]
              have : chunk_size.val ≤ key_dim.val := by scalar_tac
              omega
          apply WP.spec_bind hsbr; intro stage_b_rows hsbr_eq
          cases hm7 : U32.checked_mul stage_b_rows value_block with | none => simp only [WP.spec_ok] | some v8 =>
          have hv8 := rec_u32_checked_mul_some hm7; dsimp only
          cases hm8 : U32.checked_mul v8 2#u32 with | none => simp only [WP.spec_ok] | some b3 =>
          have hb3 := rec_u32_checked_mul_some hm8; rw [h2v] at hb3; dsimp only
          cases hm10 : U32.checked_mul v4 2#u32 with | none => simp only [WP.spec_ok] | some b4 =>
          have hb4 := rec_u32_checked_mul_some hm10; rw [h2v] at hb4; dsimp only
          have hsbraw : (if b3 > b4 then ok b3 else ok b4) ⦃ r => r.val = max b3.val b4.val ⦄ := by
            by_cases hc : b3 > b4
            · simp only [hc, ↓reduceIte, WP.spec_ok]
              have : b4.val < b3.val := by scalar_tac
              omega
            · simp only [hc, ↓reduceIte, WP.spec_ok]
              have : b3.val ≤ b4.val := by scalar_tac
              omega
          apply WP.spec_bind hsbraw; intro stage_b_raw hsbraw_eq
          apply WP.spec_bind (checked_align_up_spec stage_b_raw 1024#u32); intro o15 ho15
          cases o15 with | none => simp only [WP.spec_ok] | some v10 =>
          have hv10_eq := rec_alignUp1024_eq_of_bounds ho15.2.2.1 ho15.2.2.2.1 ho15.2.2.2.2
          have hv10_m := ho15.2.2.2.2; rw [h1024] at hv10_m; dsimp only
          cases ha16 : U32.checked_add v1 v3 with | none => simp only [WP.spec_ok] | some v11 =>
          have hv11 := rec_u32_checked_add_some ha16; dsimp only
          cases ha17 : U32.checked_add v11 v5 with | none => simp only [WP.spec_ok] | some v12 =>
          have hv12 := rec_u32_checked_add_some ha17; dsimp only
          cases ha18 : U32.checked_add v12 v5 with | none => simp only [WP.spec_ok] | some v13 =>
          have hv13 := rec_u32_checked_add_some ha18; dsimp only
          cases ha19 : U32.checked_add v13 dw_b with | none => simp only [WP.spec_ok] | some v14 =>
          have hv14 := rec_u32_checked_add_some ha19; dsimp only
          cases ha20 : U32.checked_add v14 v7 with | none => simp only [WP.spec_ok] | some v15 =>
          have hv15 := rec_u32_checked_add_some ha20; dsimp only
          cases ha21 : U32.checked_add v15 v10 with | none => simp only [WP.spec_ok] | some v16 =>
          have hv16 := rec_u32_checked_add_some ha21
          simp only [WP.spec_ok, ChunkBwdSmemLayoutOk, chunkBwdSmemBytes, Bool.true_eq_false, ↓reduceIte]
          rw [hval_eq] at hv1; rw [hb, hv2] at hv3_eq; rw [hb1, hv4] at hv5_eq
          rw [hv5_eq] at hdw_eq
          rw [hb2, hv6, hsac_eq] at hv7_eq
          rw [hsbraw_eq, hb3, hv8, hsbr_eq, hb4, hv4] at hv10_eq
          exact ⟨by omega, by omega, h1024,
            (fun h => by cases h),
            (fun _ => ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩)⟩

private theorem rec_u32_checked_sub_some {a b r : U32} (h : U32.checked_sub a b = some r) :
    r.val = a.val - b.val := by
  have hs := U32.checked_sub_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
private theorem chunk_bwd_smem_bytes_spec
    (lay : codegen.recurrence.plan.ChunkBwdSmemLayout) (stages : Std.U32) :
    codegen.recurrence.plan.chunk_bwd_smem_bytes lay stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = lay.total_bytes.val +
          (if stages.val ≤ 1 then 0 else lay.s_off.val - lay.g_off.val) ⦄ := by
  unfold codegen.recurrence.plan.chunk_bwd_smem_bytes
  by_cases h : stages <= 1#u32
  · have h' : stages.val ≤ 1 := by scalar_tac
    simp only [h, h', ↓reduceIte, WP.spec_ok, Nat.add_zero]
  · have h' : ¬ stages.val ≤ 1 := by scalar_tac
    simp only [h, h', ↓reduceIte, lift, bind_ok]
    cases hs : U32.checked_sub lay.s_off lay.g_off with
    | none => simp only [WP.spec_ok]
    | some v =>
      have hv := rec_u32_checked_sub_some hs
      dsimp only
      cases ha : U32.checked_add lay.total_bytes v with
      | none => simp only [WP.spec_ok]
      | some b =>
        have hb := rec_u32_checked_add_some ha
        simp only [WP.spec_ok]
        omega

@[step]
private theorem chunk_bwd_tmem_cols_spec
    (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (chunk_size vb : Std.U32) :
    codegen.recurrence.plan.chunk_bwd_tmem_cols is_wy_key decay chunk_size vb ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok c => c.val = chunkBwdTmemMin is_wy_key decay chunk_size.val vb.val ⦄ := by
  unfold codegen.recurrence.plan.chunk_bwd_tmem_cols
  have hsl : (if vb < 64#u32 then ok vb else ok 64#u32) ⦃ s => s.val = min vb.val 64 ⦄ := by
    by_cases hlt : vb < 64#u32
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have : vb.val < 64 := by scalar_tac
      omega
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have : 64 ≤ vb.val := by scalar_tac
      have h64 : (64#u32).val = 64 := rfl
      rw [h64]; omega
  cases is_wy_key
  · simp only [Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_bind hsl; intro slice hslice
    cases decay
    · simp only [lift, bind_ok]
      cases ha : U32.checked_add slice chunk_size with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv := rec_u32_checked_add_some ha
        simp only [WP.spec_ok, chunkBwdTmemMin]
        omega
    · simp only [lift, bind_ok]
      cases ha : U32.checked_add slice chunk_size with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv := rec_u32_checked_add_some ha
        simp only [WP.spec_ok, chunkBwdTmemMin]
        omega
    · simp only [WP.spec_ok, chunkBwdTmemMin]
      exact hslice
  · simp only [↓reduceIte, WP.spec_ok, chunkBwdTmemMin]

@[step]
private theorem try_chunk_bwd_vb_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (chunk_size vb stages : Std.U32)
    (hst : is_wy_key = true → stages.val ≤ 1) :
    codegen.recurrence.plan.try_chunk_bwd_vb req facts is_wy_key chunk_size vb stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        16 ≤ t.1.val ∧ t.1.val ≤ 128 ∧ t.1.val % 16 = 0 ∧
        req.value_dim.val % t.1.val = 0 ∧
        t.2.1.val = chunkBwdSmemBytes is_wy_key req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val +
          (if stages.val ≤ 1 then 0 else chunkBwdStageBytes req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val) ∧
        t.2.1.val % 1024 = 0 ∧ t.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ t.2.2.val ∧
          chunkBwdTmemMin is_wy_key req.decay chunk_size.val t.1.val ≤ t.2.2.val) ⦄ := by
  unfold codegen.recurrence.plan.try_chunk_bwd_vb
  by_cases h16 : vb < 16#u32
  · simp only [h16, ↓reduceIte, WP.spec_ok]
  · simp only [h16, ↓reduceIte]
    by_cases h128 : vb > 128#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]
    · simp only [h128, ↓reduceIte]
      have hvb_lo : 16 ≤ vb.val := by scalar_tac
      have hvb_hi : vb.val ≤ 128 := by scalar_tac
      step as ⟨b, hb⟩
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hvb_mod : vb.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        step as ⟨b1, hb1⟩
        cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          have hvd_mod : req.value_dim.val % vb.val = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
          step as ⟨r, hr⟩
          cases r with
          | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
          | Ok lay =>
            simp only [rec_try_branch_ok, bind_ok]
            step as ⟨rb, hrb⟩
            cases rb with
            | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
            | Ok sm =>
              simp only [rec_try_branch_ok, bind_ok]
              have htot : lay.total_bytes.val = chunkBwdSmemBytes is_wy_key req.decay req.delta_rule
                  chunk_size.val req.key_dim.val vb.val := hr.1
              have htot_mod : lay.total_bytes.val % 1024 = 0 := hr.2.1
              have hsm : sm.val = chunkBwdSmemBytes is_wy_key req.decay req.delta_rule
                    chunk_size.val req.key_dim.val vb.val +
                  (if stages.val ≤ 1 then 0
                   else chunkBwdStageBytes req.decay req.delta_rule chunk_size.val req.key_dim.val vb.val) ∧
                  sm.val % 1024 = 0 := by
                by_cases h1 : stages.val ≤ 1
                · simp only [h1, ↓reduceIte, Nat.add_zero] at hrb ⊢
                  exact ⟨by rw [hrb]; exact htot, by rw [hrb]; exact htot_mod⟩
                · have hwy : is_wy_key = false := by
                    cases hw : is_wy_key
                    · rfl
                    · exact absurd (hst hw) h1
                  have hg : lay.g_off.val = 1024 := hr.2.2.1
                  obtain ⟨hq, hk, hdo, hw, hs, hs_mod, _⟩ := hr.2.2.2.1 hwy
                  have hstage : lay.s_off.val - lay.g_off.val =
                      chunkBwdStageBytes req.decay req.delta_rule chunk_size.val req.key_dim.val vb.val := by
                    unfold chunkBwdStageBytes; dsimp only; omega
                  simp only [h1, ↓reduceIte] at hrb ⊢
                  exact ⟨by rw [hrb, hstage, htot], by rw [hrb]; omega⟩
              obtain ⟨hsm_eq, hsm_mod⟩ := hsm
              by_cases hgt : sm > facts.max_smem_bytes
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte]
                have hsm_le : sm.val ≤ facts.max_smem_bytes.val := by scalar_tac
                cases hfam : facts.family
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm_mod, hsm_le, Nat.zero_le _, by decide, (fun h => by cases h)⟩
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm_mod, hsm_le, Nat.zero_le _, by decide, (fun h => by cases h)⟩
                · simp only [bind_ok, ↓reduceIte]
                  step as ⟨rc, hrc_eq⟩
                  cases rc with
                  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                  | Ok raw_cols =>
                    have hrc : raw_cols.val = chunkBwdTmemMin is_wy_key req.decay chunk_size.val vb.val := hrc_eq
                    simp only [rec_try_branch_ok, bind_ok]
                    step as ⟨rt, hrt⟩
                    cases rt with
                    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                    | Ok cols =>
                      simp only [rec_try_branch_ok, bind_ok]
                      by_cases hct : cols > facts.max_tmem_columns
                      · simp only [hct, ↓reduceIte, WP.spec_ok]
                      · simp only [hct, ↓reduceIte, WP.spec_ok]
                        exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm_mod, hsm_le, by scalar_tac, hrt.2.1,
                          ⟨hrt.1, by rw [← hrc]; exact hrt.2.2.1⟩⟩
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm_mod, hsm_le, Nat.zero_le _, by decide, (fun h => by cases h)⟩

@[step]
private theorem pick_chunk_bwd_vb_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (chunk_size : Std.U32) :
    codegen.recurrence.plan.pick_chunk_bwd_vb req facts is_wy_key chunk_size ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        16 ≤ t.1.val ∧ t.1.val ≤ 128 ∧ t.1.val % 16 = 0 ∧
        req.value_dim.val % t.1.val = 0 ∧
        t.2.1.val = chunkBwdSmemBytes is_wy_key req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val +
          (if (1#u32 : U32).val ≤ 1 then 0 else chunkBwdStageBytes req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val) ∧
        t.2.1.val % 1024 = 0 ∧ t.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ t.2.2.val ∧
          chunkBwdTmemMin is_wy_key req.decay chunk_size.val t.1.val ≤ t.2.2.val) ⦄ := by
  have hst : is_wy_key = true → (1#u32 : U32).val ≤ 1 := fun _ => by decide
  unfold codegen.recurrence.plan.pick_chunk_bwd_vb
  by_cases hreq : req.requested_value_block > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact try_chunk_bwd_vb_spec req facts is_wy_key chunk_size req.requested_value_block 1#u32 hst
  · simp only [hreq, ↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Ok _ => rw [WP.spec_ok]; exact hr
    | Err _ =>
      step as ⟨r1, hr1⟩
      cases r1 with
      | Ok _ => rw [WP.spec_ok]; exact hr1
      | Err _ =>
        step as ⟨r2, hr2⟩
        cases r2 with
        | Ok _ => rw [WP.spec_ok]; exact hr2
        | Err _ =>
          step as ⟨r3, hr3⟩
          cases r3 with
          | Ok _ => rw [WP.spec_ok]; exact hr3
          | Err _ => exact try_chunk_bwd_vb_spec req facts is_wy_key chunk_size 16#u32 1#u32 hst

@[step]
private theorem pick_chunk_bwd_stages_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (chunk_size : Std.U32) :
    codegen.recurrence.plan.pick_chunk_bwd_stages req facts is_wy_key chunk_size ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        1 ≤ t.1.val ∧ t.1.val ≤ 2 ∧ (is_wy_key = true → t.1.val ≤ 1) ∧
        16 ≤ t.2.1.val ∧ t.2.1.val ≤ 128 ∧ t.2.1.val % 16 = 0 ∧
        req.value_dim.val % t.2.1.val = 0 ∧
        t.2.2.1.val = chunkBwdSmemBytes is_wy_key req.decay req.delta_rule chunk_size.val req.key_dim.val t.2.1.val +
          (if t.1.val ≤ 1 then 0 else chunkBwdStageBytes req.decay req.delta_rule chunk_size.val req.key_dim.val t.2.1.val) ∧
        t.2.2.1.val % 1024 = 0 ∧ t.2.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ t.2.2.2.val ∧
          chunkBwdTmemMin is_wy_key req.decay chunk_size.val t.2.1.val ≤ t.2.2.2.val) ⦄ := by
  unfold codegen.recurrence.plan.pick_chunk_bwd_stages
  apply WP.spec_bind (pick_chunk_bwd_vb_spec req facts is_wy_key chunk_size)
  intro r hr
  cases r with
  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
  | Ok t =>
    rcases t with ⟨vb, sm, tm⟩
    simp only [rec_try_branch_ok, bind_ok]
    dsimp only at hr
    cases is_wy_key
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_bind (try_chunk_bwd_vb_spec req facts false chunk_size vb 2#u32 (fun h => by cases h))
      intro r1 hr1
      cases r1 with
      | Ok t1 =>
        rcases t1 with ⟨vb1, sm1, tm1⟩
        dsimp only at hr1
        change ok (core.result.Result.Ok (2#u32, vb1, sm1, tm1)) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, (fun h => by cases h), hr1⟩
      | Err _ =>
        change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, (fun _ => by dsimp only; decide), hr⟩
    · simp only [↓reduceIte]
      change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact ⟨by dsimp only; decide, by dsimp only; decide, (fun _ => by dsimp only; decide), hr⟩

set_option maxHeartbeats 600000 in
private theorem plan_chunk_bwd_core_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (md : codegen.ir.MmaDType)
    (hmd : md = req.dtype)
    (hbf16 : req.dtype = .Bf16 ∨ req.dtype = .F16)
    (hmatch : (is_wy_key = false ∧ req.kind = .ChunkBwdDqDh) ∨ (is_wy_key = true ∧ req.kind = .ChunkBwdWyKey))
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true) :
    (if req.key_dim < 16#u32 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
     else if req.key_dim > 256#u32 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
     else do
       let b1 ← core.num.U32.is_multiple_of req.key_dim 16#u32
       if b1 = true then do
         let chunk_size ← if req.requested_chunk_size > 0#u32 then ok req.requested_chunk_size else ok 64#u32
         if chunk_size != 64#u32 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidChunkSize)
         else do
           let b2 ← core.num.U32.is_multiple_of req.seq_len chunk_size
           if b2 = true then do
             let num_chunks ← req.seq_len / chunk_size
             let i ← lift (UScalar.cast .U64 req.batch)
             let i1 ← lift (UScalar.cast .U64 req.num_heads)
             let bh ← i * i1
             if is_wy_key = true then
               if num_chunks > codegen.recurrence.plan.CUDA_MAX_GRID_X then
                 ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
               else do
                 let i2 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ)
                 if bh > i2 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                 else if 128#u32 > facts.max_threads_per_block then
                   ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                 else do
                   let r ← codegen.recurrence.plan.pick_chunk_bwd_stages { req with dtype := md } facts is_wy_key chunk_size
                   let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                   match cf with
                   | .Continue val =>
                     let (stages, value_block, smem_bytes, tmem_columns) := val
                     if is_wy_key = true then
                       ok (core.result.Result.Ok
                         ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                            conv_width := 0#u32, stages, threads_per_block := 128#u32,
                            smem_bytes, tmem_columns, swizzle := codegen.ir.SwizzleMode.None,
                            v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                     else do
                       let i3 ← req.value_dim / value_block
                       if i3 > codegen.recurrence.plan.CUDA_MAX_GRID_YZ then
                         ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                       else
                         ok (core.result.Result.Ok
                           ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                              conv_width := 0#u32, stages, threads_per_block := 128#u32,
                              smem_bytes, tmem_columns, swizzle := codegen.ir.SwizzleMode.None,
                              v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                   | .Break residual =>
                     core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                       codegen.recurrence.plan.RecurrenceLaunchPlan
                       (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
             else do
               let i2 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X)
               if bh > i2 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
               else if 128#u32 > facts.max_threads_per_block then
                 ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
               else do
                 let r ← codegen.recurrence.plan.pick_chunk_bwd_stages { req with dtype := md } facts is_wy_key chunk_size
                 let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                 match cf with
                 | .Continue val =>
                   let (stages, value_block, smem_bytes, tmem_columns) := val
                   if is_wy_key = true then
                     ok (core.result.Result.Ok
                       ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                          conv_width := 0#u32, stages, threads_per_block := 128#u32,
                          smem_bytes, tmem_columns, swizzle := codegen.ir.SwizzleMode.None,
                          v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                   else do
                     let i3 ← req.value_dim / value_block
                     if i3 > codegen.recurrence.plan.CUDA_MAX_GRID_YZ then
                       ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                     else
                       ok (core.result.Result.Ok
                         ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                            conv_width := 0#u32, stages, threads_per_block := 128#u32,
                            smem_bytes, tmem_columns, swizzle := codegen.ir.SwizzleMode.None,
                            v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                 | .Break residual =>
                   core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                     codegen.recurrence.plan.RecurrenceLaunchPlan
                     (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
           else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidChunkSize)
       else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)) ⦃ r =>
      match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts ⦄ := by
  have hreq_eq : { req with dtype := md } = req := by cases req; rw [hmd]
  by_cases hdk16 : req.key_dim < 16#u32
  · simp only [hdk16, ↓reduceIte, WP.spec_ok]
  · simp only [hdk16, ↓reduceIte]
    by_cases hdk256 : req.key_dim > 256#u32
    · simp only [hdk256, ↓reduceIte, WP.spec_ok]
    · simp only [hdk256, ↓reduceIte]
      have hdk_lo : 16 ≤ req.key_dim.val := by scalar_tac
      have hdk_hi : req.key_dim.val ≤ 256 := by scalar_tac
      step as ⟨b1, hb1⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hdk_mod : req.key_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
        have hcs_s : (if req.requested_chunk_size > 0#u32 then ok req.requested_chunk_size else ok 64#u32) ⦃ _ => True ⦄ := by
          split_ifs <;> simp only [WP.spec_ok]
        apply WP.spec_bind hcs_s; intro chunk_size _
        by_cases hcs64 : (chunk_size != 64#u32) = true
        · rw [ite_eq_left hcs64, WP.spec_ok]; trivial
        · rw [ite_eq_right hcs64]
          have hcs_eq : chunk_size.val = 64 := by scalar_tac
          step as ⟨b2, hb2⟩
          cases b2
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            have hseq_div : req.seq_len.val % 64 = 0 := by
              have h : req.seq_len.val % chunk_size.val = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
              rw [hcs_eq] at h; exact h
            have hcs_pos : chunk_size.val > 0 := by omega
            step as ⟨num_chunks, hnc_eq⟩
            simp only [lift, bind_ok]
            have hmul_fit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 req.num_heads).val ≤ U64.max := by
              have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
              have h2 : (UScalar.cast .U64 req.num_heads).val ≤ U32.max := by scalar_tac
              rw [U32.max_eq] at h1 h2; rw [U64.max_eq]; nlinarith
            step as ⟨bh, hbh⟩
            rcases hmatch with ⟨hwy_f, hk⟩ | ⟨hwy_t, hk⟩
            · rw [hwy_f]; simp only [Bool.false_eq_true, ↓reduceIte]
              by_cases hgt : bh > UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte]
                have hbh_le : req.batch.val * req.num_heads.val ≤ 2147483647 := by
                  have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
                  have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                  have h2 : (UScalar.cast .U64 req.num_heads).val = req.num_heads.val := by scalar_tac
                  have h3 : (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X).val = codegen.recurrence.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                  have hle : bh.val ≤ (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X).val := by scalar_tac
                  rw [hbh, h1, h2] at hle; omega
                by_cases hth : 128#u32 > facts.max_threads_per_block
                · simp only [hth, ↓reduceIte, WP.spec_ok]
                · simp only [hth, ↓reduceIte]
                  rw [hreq_eq]
                  step as ⟨r, hr⟩
                  cases r with
                  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                  | Ok val =>
                    simp only [rec_try_branch_ok, bind_ok]
                    rcases val with ⟨st, vb, sm, tm⟩
                    dsimp only at hr
                    obtain ⟨hst1, hst2, hst_wy, hvb16, hvb128, hvb_mod, hvd_mod, hsm1024, hsm_mod, hsm_le, htm_hw, htm512, htm_bw⟩ := hr
                    change (do
                      let i3 ← req.value_dim / vb
                      if i3 > codegen.recurrence.plan.CUDA_MAX_GRID_YZ then
                        ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                      else
                        ok (core.result.Result.Ok
                          ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block := vb,
                             conv_width := 0#u32, stages := st, threads_per_block := 128#u32,
                             smem_bytes := sm, tmem_columns := tm, swizzle := codegen.ir.SwizzleMode.None,
                             v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))) ⦃ _ ⦄
                    have hvb_pos : vb.val > 0 := by omega
                    step as ⟨i3, hi3⟩
                    by_cases hgy : i3 > codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                    · simp only [hgy, ↓reduceIte, WP.spec_ok]
                    · simp only [hgy, ↓reduceIte, WP.spec_ok]; unfold RecurrencePlanOk
                      have hi3_le : req.value_dim.val / vb.val ≤ 65535 := by
                        have hgyv : codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val = 65535 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_YZ]
                        have : i3.val ≤ codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
                        rw [hi3] at this; omega
                      exact ⟨rfl, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                        by scalar_tac, hsm_le, htm_hw, htm512, hpdl,
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h),
                        (fun _ => ⟨hbf16, hcs_eq, rfl, hdk_lo, hdk_hi, hdk_mod, hvb16, hvb128, hvb_mod, hseq_div, hvd_mod, hbh_le, hi3_le, hsm1024, hsm_mod, fun hbw => by simpa using htm_bw hbw⟩),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h)⟩
            · rw [hwy_t]; simp only [↓reduceIte]
              by_cases hncx : num_chunks > codegen.recurrence.plan.CUDA_MAX_GRID_X
              · simp only [hncx, ↓reduceIte, WP.spec_ok]
              · simp only [hncx, ↓reduceIte]
                have hnc_le : req.seq_len.val / 64 ≤ 2147483647 := by
                  have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
                  have : num_chunks.val ≤ codegen.recurrence.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                  rw [hnc_eq, hcs_eq] at this; omega
                by_cases hgt : bh > UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
                · simp only [hgt, ↓reduceIte]
                  have hbh_le : req.batch.val * req.num_heads.val ≤ 65535 := by
                    have hgyv : codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val = 65535 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_YZ]
                    have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                    have h2 : (UScalar.cast .U64 req.num_heads).val = req.num_heads.val := by scalar_tac
                    have h3 : (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ).val = codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
                    have hle : bh.val ≤ (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
                    rw [hbh, h1, h2] at hle; omega
                  by_cases hth : 128#u32 > facts.max_threads_per_block
                  · simp only [hth, ↓reduceIte, WP.spec_ok]
                  · simp only [hth, ↓reduceIte]
                    rw [hreq_eq]
                    step as ⟨r, hr⟩
                    cases r with
                    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                    | Ok val =>
                      simp only [rec_try_branch_ok, bind_ok]
                      rcases val with ⟨st, vb, sm, tm⟩
                      dsimp only at hr
                      obtain ⟨hst1, hst2, hst_wy, hvb16, hvb128, hvb_mod, hvd_mod, hsm1024, hsm_mod, hsm_le, htm_hw, htm512, htm_bw⟩ := hr
                      simp only [hst_wy, ↓reduceIte, Nat.add_zero] at hsm1024
                      change ok (core.result.Result.Ok
                        ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block := vb,
                           conv_width := 0#u32, stages := st, threads_per_block := 128#u32,
                           smem_bytes := sm, tmem_columns := tm, swizzle := codegen.ir.SwizzleMode.None,
                           v_swizzle := codegen.ir.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan)) ⦃ _ ⦄
                      rw [WP.spec_ok]; unfold RecurrencePlanOk
                      exact ⟨rfl, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                        by scalar_tac, hsm_le, htm_hw, htm512, hpdl,
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun _ => ⟨hbf16, hcs_eq, rfl, hdk_lo, hdk_hi, hdk_mod, hvb16, hvb128, hvb_mod, hseq_div, hvd_mod, hnc_le, hbh_le, hsm1024, hsm_mod, fun hbw => by simpa using htm_bw hbw⟩),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h)⟩

private theorem plan_chunk_bwd_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool)
    (hmatch : (is_wy_key = false ∧ req.kind = .ChunkBwdDqDh) ∨ (is_wy_key = true ∧ req.kind = .ChunkBwdWyKey))
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.recurrence.plan.plan_chunk_bwd req facts is_wy_key ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts ⦄ := by
  unfold codegen.recurrence.plan.plan_chunk_bwd
  have hdt :
      (match req.dtype with
       | .Bf16 => ok (codegen.ir.MmaDType.Bf16, true)
       | .F16 => ok (codegen.ir.MmaDType.F16, true)
       | .Tf32 => ok (codegen.ir.MmaDType.Tf32, false)
       | .F8E4M3 => ok (codegen.ir.MmaDType.F8E4M3, false)
       | .F8E5M2 => ok (codegen.ir.MmaDType.F8E5M2, false)
       | .NvFp4 => ok (codegen.ir.MmaDType.NvFp4, false)
       | .MxFp4 => ok (codegen.ir.MmaDType.MxFp4, false)) ⦃ p =>
        p.1 = req.dtype ∧ (p.2 = true ↔ (req.dtype = .Bf16 ∨ req.dtype = .F16)) ⦄ := by
    cases req.dtype <;> simp
  apply rec_spec_bind_prod2 hdt
  intro md b ⟨hmd, hdt_bf⟩
  dsimp only at hmd hdt_bf
  cases b
  · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
  · rw [ite_eq_left rfl]
    have hbf16 : req.dtype = .Bf16 ∨ req.dtype = .F16 := hdt_bf.mp rfl
    by_cases hnh : req.num_heads = 0#u32
    · simp only [hnh, ↓reduceIte, WP.spec_ok]
    · simp only [hnh, ↓reduceIte]
      by_cases hdk : req.key_dim = 0#u32
      · simp only [hdk, ↓reduceIte, WP.spec_ok]
      · simp only [hdk, ↓reduceIte]
        by_cases hdv : req.value_dim = 0#u32
        · simp only [hdv, ↓reduceIte, WP.spec_ok]
        · simp only [hdv, ↓reduceIte]
          by_cases hcw : req.conv_width > 0#u32
          · simp only [hcw, ↓reduceIte, WP.spec_ok]
          · simp only [hcw, ↓reduceIte]
            cases req.has_silu
            · simp only [Bool.false_eq_true, ↓reduceIte]
              cases req.has_bias
              · simp only [Bool.false_eq_true, ↓reduceIte]
                cases req.has_skip
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  cases req.has_state_in
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    cases is_wy_key
                    · rw [ite_eq_right Bool.false_ne_true]
                      exact plan_chunk_bwd_core_spec req facts false md hmd hbf16 hmatch hpdl
                    · rw [ite_eq_left rfl]
                      cases req.has_state_out
                      · rw [ite_eq_right Bool.false_ne_true]
                        exact plan_chunk_bwd_core_spec req facts true md hmd hbf16 hmatch hpdl
                      · rw [ite_eq_left rfl, WP.spec_ok]; trivial
                  · simp only [↓reduceIte, WP.spec_ok]
                · simp only [↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]

/-- A specification holds of a branch where it holds of both arms. -/
private theorem rec_spec_ite {α : Type} {c : Prop} [Decidable c] {a b : Result α} {p : α → Prop}
    (ht : c → a ⦃ r => p r ⦄) (hf : ¬ c → b ⦃ r => p r ⦄) : (if c then a else b) ⦃ r => p r ⦄ := by
  by_cases h : c
  · rw [ite_eq_left h]
    exact ht h
  · rw [ite_eq_right h]
    exact hf h

/-- Bytes a staged step keeps for its gains: a vector of them where each key dimension has its own. -/
def gainBytes (decay : codegen.recurrence.DecayKind) (key_dim : Nat) : Nat :=
  match decay with
  | .PerKeyDim => key_dim * 4
  | .None | .PerHead => 0

/-- Causal convolution history length (`conv_width - 1` when `conv_width >= 2`, else `0`). -/
def histLen (conv_width : Nat) : Nat :=
  if conv_width ≥ 2 then conv_width - 1 else 0

/-- Exact disjointness and alignment invariant of `StagedStepSmemLayout`. -/
def StagedStepSmemLayoutOk (l : codegen.recurrence.plan.StagedStepSmemLayout)
    (decay : codegen.recurrence.DecayKind)
    (key_dim value_dim conv_width state_elem_bytes hist_elem_bytes : Nat) : Prop :=
  l.q_off.val = 128 ∧
  l.k_off.val = l.q_off.val + key_dim * 4 ∧
  l.g_off.val = l.k_off.val + key_dim * 4 ∧
  l.v_off.val = l.g_off.val + gainBytes decay key_dim ∧
  l.out_off.val = l.v_off.val + value_dim * 4 ∧
  l.out_off.val + value_dim * 4 ≤ l.held_v_off.val ∧ l.held_v_off.val % 16 = 0 ∧
  l.held_q_off.val = l.held_v_off.val + histLen conv_width * value_dim * hist_elem_bytes ∧
  l.held_k_off.val = l.held_q_off.val + histLen conv_width * key_dim * hist_elem_bytes ∧
  l.held_k_off.val + histLen conv_width * key_dim * hist_elem_bytes ≤ l.state_off.val ∧
  l.state_off.val % 16 = 0 ∧
  l.state_off.val + key_dim * value_dim * state_elem_bytes ≤ l.total_bytes.val ∧
  l.total_bytes.val % 1024 = 0 ∧
  conv_width ≠ 1

set_option maxHeartbeats 800000 in
/-- `derive_staged_step_smem_layout` never panics and certifies exact disjoint vector/history/state
offsets, 16-byte vector/state alignment, and 1024-byte total SMEM alignment for `RecurrentStepStaged`. -/
@[step]
theorem derive_staged_step_smem_layout_spec
    (decay : codegen.recurrence.DecayKind)
    (key_dim value_dim conv_width state_elem_bytes hist_elem_bytes : Std.U32) :
    codegen.recurrence.plan.derive_staged_step_smem_layout decay key_dim value_dim conv_width
      state_elem_bytes hist_elem_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l => StagedStepSmemLayoutOk l decay key_dim.val value_dim.val conv_width.val state_elem_bytes.val hist_elem_bytes.val ⦄ := by
  unfold codegen.recurrence.plan.derive_staged_step_smem_layout
  have hbody : conv_width.val ≠ 1 →
      (do
        let o ← lift (U32.checked_mul key_dim 4#u32)
        match o with
        | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
        | some v =>
          let o1 ← lift (U32.checked_mul value_dim 4#u32)
          match o1 with
          | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
          | some v1 =>
            let o2 ← lift (U32.checked_add 128#u32 v)
            match o2 with
            | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
            | some v2 =>
              let o3 ← lift (U32.checked_add v2 v)
              match o3 with
              | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
              | some v3 =>
                let b ← match decay with | .None => ok false | .PerHead => ok false | .PerKeyDim => ok true
                let g_bytes ← if b = true then ok v else ok 0#u32
                let o4 ← lift (U32.checked_add v3 g_bytes)
                match o4 with
                | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                | some v4 =>
                  let o5 ← lift (U32.checked_add v4 v1)
                  match o5 with
                  | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                  | some v5 =>
                    let o6 ← lift (U32.checked_add v5 v1)
                    match o6 with
                    | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                    | some v6 =>
                      let o7 ← codegen.ir.checked_align_up v6 16#u32
                      match o7 with
                      | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                      | some v7 =>
                        let hist_len ← if conv_width ≥ 2#u32 then conv_width - 1#u32 else ok 0#u32
                        let o8 ← lift (U32.checked_mul hist_len value_dim)
                        match o8 with
                        | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                        | some v8 =>
                          let o9 ← lift (U32.checked_mul v8 hist_elem_bytes)
                          match o9 with
                          | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                          | some b1 =>
                            let o10 ← lift (U32.checked_mul hist_len key_dim)
                            match o10 with
                            | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                            | some v9 =>
                              let o11 ← lift (U32.checked_mul v9 hist_elem_bytes)
                              match o11 with
                              | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                              | some b2 =>
                                let o12 ← lift (U32.checked_add v7 b1)
                                match o12 with
                                | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                | some v10 =>
                                  let o13 ← lift (U32.checked_add v10 b2)
                                  match o13 with
                                  | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                  | some v11 =>
                                    let o14 ← lift (U32.checked_add v11 b2)
                                    match o14 with
                                    | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                    | some v12 =>
                                      let o15 ← codegen.ir.checked_align_up v12 16#u32
                                      match o15 with
                                      | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                      | some v13 =>
                                        let o16 ← lift (U32.checked_mul key_dim value_dim)
                                        match o16 with
                                        | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                        | some v14 =>
                                          let o17 ← lift (U32.checked_mul v14 state_elem_bytes)
                                          match o17 with
                                          | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                          | some b3 =>
                                            let o18 ← lift (U32.checked_add v13 b3)
                                            match o18 with
                                            | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                            | some v15 =>
                                              let o19 ← codegen.ir.checked_align_up v15 1024#u32
                                              match o19 with
                                              | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                              | some v16 =>
                                                ok (core.result.Result.Ok
                                                  ({ q_off := 128#u32, k_off := v2, g_off := v3, v_off := v4,
                                                     out_off := v5, held_v_off := v7, held_q_off := v10,
                                                     held_k_off := v11, state_off := v13, total_bytes := v16 } :
                                                    codegen.recurrence.plan.StagedStepSmemLayout))) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok l => StagedStepSmemLayoutOk l decay key_dim.val value_dim.val conv_width.val state_elem_bytes.val hist_elem_bytes.val ⦄ := by
    intro hcw1
    rw [show lift (U32.checked_mul key_dim 4#u32) = ok (U32.checked_mul key_dim 4#u32) from rfl, bind_ok]
    cases hm0 : U32.checked_mul key_dim 4#u32 with
    | none => simp only [WP.spec_ok]
    | some v =>
      dsimp only
      have hv : v.val = key_dim.val * 4 := by simpa using rec_u32_checked_mul_some hm0
      rw [show lift (U32.checked_mul value_dim 4#u32) = ok (U32.checked_mul value_dim 4#u32) from rfl, bind_ok]
      cases hm1 : U32.checked_mul value_dim 4#u32 with
      | none => simp only [WP.spec_ok]
      | some v1 =>
        dsimp only
        have hv1 : v1.val = value_dim.val * 4 := by simpa using rec_u32_checked_mul_some hm1
        rw [show lift (U32.checked_add 128#u32 v) = ok (U32.checked_add 128#u32 v) from rfl, bind_ok]
        cases ha2 : U32.checked_add 128#u32 v with
        | none => simp only [WP.spec_ok]
        | some v2 =>
          dsimp only
          have hv2 : v2.val = 128 + v.val := by simpa using rec_u32_checked_add_some ha2
          rw [show lift (U32.checked_add v2 v) = ok (U32.checked_add v2 v) from rfl, bind_ok]
          cases ha3 : U32.checked_add v2 v with
          | none => simp only [WP.spec_ok]
          | some v3 =>
            dsimp only
            have hv3 : v3.val = v2.val + v.val := rec_u32_checked_add_some ha3
            apply WP.spec_bind (Pₘ := fun (b : Bool) => b = true ↔ decay = .PerKeyDim)
            · cases decay <;> simp
            intro b hb
            apply WP.spec_bind (Pₘ := fun (g : Std.U32) => g.val = gainBytes decay key_dim.val)
            · cases b
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                cases decay with
                | None | PerHead => rfl
                | PerKeyDim => exact absurd (hb.mpr rfl) Bool.false_ne_true
              · simp only [↓reduceIte, WP.spec_ok]
                rw [hb.mp rfl]
                exact hv
            intro g_bytes hgb_eq
            rw [show lift (U32.checked_add v3 g_bytes) = ok (U32.checked_add v3 g_bytes) from rfl, bind_ok]
            cases ha4 : U32.checked_add v3 g_bytes with
            | none => simp only [WP.spec_ok]
            | some v4 =>
              dsimp only
              have hv4 : v4.val = v3.val + g_bytes.val := rec_u32_checked_add_some ha4
              rw [show lift (U32.checked_add v4 v1) = ok (U32.checked_add v4 v1) from rfl, bind_ok]
              cases ha5 : U32.checked_add v4 v1 with
              | none => simp only [WP.spec_ok]
              | some v5 =>
                dsimp only
                have hv5 : v5.val = v4.val + v1.val := rec_u32_checked_add_some ha5
                rw [show lift (U32.checked_add v5 v1) = ok (U32.checked_add v5 v1) from rfl, bind_ok]
                cases ha6 : U32.checked_add v5 v1 with
                | none => simp only [WP.spec_ok]
                | some v6 =>
                  dsimp only
                  have hv6 : v6.val = v5.val + v1.val := rec_u32_checked_add_some ha6
                  apply WP.spec_bind (checked_align_up_spec v6 16#u32)
                  intro o7 ho7
                  cases o7 with
                  | none => simp only [WP.spec_ok]
                  | some v7 =>
                    have hv7_ge : v6.val ≤ v7.val := ho7.2.2.1
                    have hv7_mod : v7.val % 16 = 0 := ho7.2.2.2.2
                    have hhl : (if conv_width ≥ 2#u32 then conv_width - 1#u32 else ok 0#u32) ⦃ hl =>
                        hl.val = histLen conv_width.val ⦄ := by
                      by_cases h2 : conv_width ≥ 2#u32
                      · simp only [h2, ↓reduceIte]
                        step as ⟨hl, hhl_eq⟩
                        have hc2 : conv_width.val ≥ 2 := by scalar_tac
                        dsimp only [histLen]
                        rw [ite_eq_left hc2]
                        scalar_tac
                      · simp only [h2, ↓reduceIte, WP.spec_ok]
                        have hc2 : ¬ conv_width.val ≥ 2 := by scalar_tac
                        dsimp only [histLen]
                        rw [ite_eq_right hc2]
                        rfl
                    apply WP.spec_bind hhl
                    intro hist_len hhl_val
                    rw [show lift (U32.checked_mul hist_len value_dim) = ok (U32.checked_mul hist_len value_dim) from rfl, bind_ok]
                    cases hm8 : U32.checked_mul hist_len value_dim with
                    | none => simp only [WP.spec_ok]
                    | some v8 =>
                      dsimp only
                      have hv8 : v8.val = hist_len.val * value_dim.val := rec_u32_checked_mul_some hm8
                      rw [show lift (U32.checked_mul v8 hist_elem_bytes) = ok (U32.checked_mul v8 hist_elem_bytes) from rfl, bind_ok]
                      cases hm9 : U32.checked_mul v8 hist_elem_bytes with
                      | none => simp only [WP.spec_ok]
                      | some b1 =>
                        dsimp only
                        have hb1 : b1.val = v8.val * hist_elem_bytes.val := rec_u32_checked_mul_some hm9
                        rw [show lift (U32.checked_mul hist_len key_dim) = ok (U32.checked_mul hist_len key_dim) from rfl, bind_ok]
                        cases hm10 : U32.checked_mul hist_len key_dim with
                        | none => simp only [WP.spec_ok]
                        | some v9 =>
                          dsimp only
                          have hv9 : v9.val = hist_len.val * key_dim.val := rec_u32_checked_mul_some hm10
                          rw [show lift (U32.checked_mul v9 hist_elem_bytes) = ok (U32.checked_mul v9 hist_elem_bytes) from rfl, bind_ok]
                          cases hm11 : U32.checked_mul v9 hist_elem_bytes with
                          | none => simp only [WP.spec_ok]
                          | some b2 =>
                            dsimp only
                            have hb2 : b2.val = v9.val * hist_elem_bytes.val := rec_u32_checked_mul_some hm11
                            rw [show lift (U32.checked_add v7 b1) = ok (U32.checked_add v7 b1) from rfl, bind_ok]
                            cases ha12 : U32.checked_add v7 b1 with
                            | none => simp only [WP.spec_ok]
                            | some v10 =>
                              dsimp only
                              have hv10 : v10.val = v7.val + b1.val := rec_u32_checked_add_some ha12
                              rw [show lift (U32.checked_add v10 b2) = ok (U32.checked_add v10 b2) from rfl, bind_ok]
                              cases ha13 : U32.checked_add v10 b2 with
                              | none => simp only [WP.spec_ok]
                              | some v11 =>
                                dsimp only
                                have hv11 : v11.val = v10.val + b2.val := rec_u32_checked_add_some ha13
                                rw [show lift (U32.checked_add v11 b2) = ok (U32.checked_add v11 b2) from rfl, bind_ok]
                                cases ha14 : U32.checked_add v11 b2 with
                                | none => simp only [WP.spec_ok]
                                | some v12 =>
                                  dsimp only
                                  have hv12 : v12.val = v11.val + b2.val := rec_u32_checked_add_some ha14
                                  apply WP.spec_bind (checked_align_up_spec v12 16#u32)
                                  intro o15 ho15
                                  cases o15 with
                                  | none => simp only [WP.spec_ok]
                                  | some v13 =>
                                    have hv13_ge : v12.val ≤ v13.val := ho15.2.2.1
                                    have hv13_mod : v13.val % 16 = 0 := ho15.2.2.2.2
                                    dsimp only
                                    rw [show lift (U32.checked_mul key_dim value_dim) = ok (U32.checked_mul key_dim value_dim) from rfl, bind_ok]
                                    cases hm16 : U32.checked_mul key_dim value_dim with
                                    | none => simp only [WP.spec_ok]
                                    | some v14 =>
                                      dsimp only
                                      have hv14 : v14.val = key_dim.val * value_dim.val := rec_u32_checked_mul_some hm16
                                      rw [show lift (U32.checked_mul v14 state_elem_bytes) = ok (U32.checked_mul v14 state_elem_bytes) from rfl, bind_ok]
                                      cases hm17 : U32.checked_mul v14 state_elem_bytes with
                                      | none => simp only [WP.spec_ok]
                                      | some b3 =>
                                        dsimp only
                                        have hb3 : b3.val = v14.val * state_elem_bytes.val := rec_u32_checked_mul_some hm17
                                        rw [show lift (U32.checked_add v13 b3) = ok (U32.checked_add v13 b3) from rfl, bind_ok]
                                        cases ha18 : U32.checked_add v13 b3 with
                                        | none => simp only [WP.spec_ok]
                                        | some v15 =>
                                          dsimp only
                                          have hv15 : v15.val = v13.val + b3.val := rec_u32_checked_add_some ha18
                                          apply WP.spec_bind (checked_align_up_spec v15 1024#u32)
                                          intro o19 ho19
                                          cases o19 with
                                          | none => simp only [WP.spec_ok]
                                          | some v16 =>
                                            have hv16_ge : v15.val ≤ v16.val := ho19.2.2.1
                                            have hv16_mod : v16.val % 1024 = 0 := ho19.2.2.2.2
                                            refine (WP.spec_ok _).mpr ?_
                                            dsimp only [StagedStepSmemLayoutOk]
                                            have h128 : (128#u32 : Std.U32).val = 128 := rfl
                                            have hb1_eq : b1.val = histLen conv_width.val * value_dim.val * hist_elem_bytes.val := by
                                              rw [hb1, hv8, hhl_val]
                                            have hb2_eq : b2.val = histLen conv_width.val * key_dim.val * hist_elem_bytes.val := by
                                              rw [hb2, hv9, hhl_val]
                                            exact ⟨by decide, by omega, by omega, by omega, by omega,
                                              by omega, hv7_mod, by omega, by omega, by omega, hv13_mod,
                                              by rw [hv14] at hb3; omega, hv16_mod, hcw1⟩
  refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => ?_
  refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => ?_
  refine rec_spec_ite (fun _ => rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => ?_) fun _ => ?_
  all_goals
    refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun hcw1 => ?_
    have h := hbody (fun h => hcw1 (by scalar_tac))
    exact rec_spec_ite (fun _ => rec_spec_ite
      (fun _ => rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => h) fun _ => h) fun _ => h

set_option maxHeartbeats 400000 in
/-- `derive_staged_step_plan` never panics and certifies SMEM budget, disjoint layout, PDL,
grid bounds, and threads `= 128 ≤ max_threads_per_block` for single-launch `RecurrentStepStaged`. -/
@[step]
theorem derive_staged_step_plan_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (state_elem_bytes hist_elem_bytes : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.recurrence.plan.derive_staged_step_plan req state_elem_bytes hist_elem_bytes facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        let (p, l) := res
        p.family = facts.family ∧
        p.chunk_size.val = 1 ∧ p.key_dim = req.key_dim ∧ p.value_block = req.value_dim ∧
        p.key_dim.val > 0 ∧ p.value_block.val > 0 ∧
        p.conv_width = req.conv_width ∧ req.conv_width.val ≠ 1 ∧
        p.stages.val = 1 ∧ p.threads_per_block.val = 128 ∧
        p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
        p.smem_bytes = l.total_bytes ∧ p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
        p.tmem_columns.val = 0 ∧
        req.batch.val * req.num_heads.val ≤ 2147483647 ∧
        (req.uses_pdl = true → facts.supports_pdl = true) ∧
        StagedStepSmemLayoutOk l req.decay req.key_dim.val req.value_dim.val req.conv_width.val state_elem_bytes.val hist_elem_bytes.val ⦄ := by
  unfold codegen.recurrence.plan.derive_staged_step_plan
  by_cases hb : req.batch = 0#u32
  · simp only [hb, ↓reduceIte, WP.spec_ok]
  · simp only [hb, ↓reduceIte]
    by_cases hs : req.seq_len = 0#u32
    · simp only [hs, ↓reduceIte, WP.spec_ok]
    · simp only [hs, ↓reduceIte]
      by_cases hnh : req.num_heads = 0#u32
      · simp only [hnh, ↓reduceIte, WP.spec_ok]
      · simp only [hnh, ↓reduceIte]
        by_cases hdk : req.key_dim = 0#u32
        · simp only [hdk, ↓reduceIte, WP.spec_ok]
        · simp only [hdk, ↓reduceIte]
          by_cases hdv : req.value_dim = 0#u32
          · simp only [hdv, ↓reduceIte, WP.spec_ok]
          · simp only [hdv, ↓reduceIte]
            have hdk_pos : req.key_dim.val > 0 := by scalar_tac
            have hdv_pos : req.value_dim.val > 0 := by scalar_tac
            have hdt :
                (match req.dtype with
                 | .Bf16 => ok true | .F16 => ok true | .Tf32 => ok true
                 | .F8E4M3 => ok false | .F8E5M2 => ok false | .NvFp4 => ok false | .MxFp4 => ok false) ⦃ _ => True ⦄ := by
              cases req.dtype <;> simp only [WP.spec_ok]
            apply WP.spec_bind hdt; intro bdt _
            cases bdt
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              have htail : (req.uses_pdl = true → facts.supports_pdl = true) → req.conv_width.val ≠ 1 →
                  (do
                    let i ← lift (UScalar.cast .U64 req.batch)
                    let i1 ← lift (UScalar.cast .U64 req.num_heads)
                    let bh ← i * i1
                    let i2 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X)
                    if bh > i2 then
                      ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                    else if 128#u32 > facts.max_threads_per_block then
                      ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                    else do
                      let r ← codegen.recurrence.plan.derive_staged_step_smem_layout
                        req.decay req.key_dim req.value_dim req.conv_width state_elem_bytes hist_elem_bytes
                      let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                      match cf with
                      | .Continue val =>
                        if val.total_bytes > facts.max_smem_bytes then
                          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                        else
                          ok (core.result.Result.Ok
                            (({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                value_block := req.value_dim, conv_width := req.conv_width, stages := 1#u32,
                                threads_per_block := 128#u32, smem_bytes := val.total_bytes, tmem_columns := 0#u32,
                                swizzle := codegen.ir.SwizzleMode.None, v_swizzle := codegen.ir.SwizzleMode.None,
                                k_outer_box := 1#u32, v_outer_box := 1#u32 } :
                              codegen.recurrence.plan.RecurrenceLaunchPlan), val))
                      | .Break residual =>
                        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                          (codegen.recurrence.plan.RecurrenceLaunchPlan × codegen.recurrence.plan.StagedStepSmemLayout)
                          (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual) ⦃ r =>
                    match r with
                    | .Err _ => True
                    | .Ok res =>
                      let (p, l) := res
                      p.family = facts.family ∧
                      p.chunk_size.val = 1 ∧ p.key_dim = req.key_dim ∧ p.value_block = req.value_dim ∧
                      p.key_dim.val > 0 ∧ p.value_block.val > 0 ∧
                      p.conv_width = req.conv_width ∧ req.conv_width.val ≠ 1 ∧
                      p.stages.val = 1 ∧ p.threads_per_block.val = 128 ∧
                      p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
                      p.smem_bytes = l.total_bytes ∧ p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
                      p.tmem_columns.val = 0 ∧
                      req.batch.val * req.num_heads.val ≤ 2147483647 ∧
                      (req.uses_pdl = true → facts.supports_pdl = true) ∧
                      StagedStepSmemLayoutOk l req.decay req.key_dim.val req.value_dim.val req.conv_width.val state_elem_bytes.val hist_elem_bytes.val ⦄ := by
                intro hpdl hcw_ne1
                simp only [lift, bind_ok]
                have hbmul : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 req.num_heads).val ≤ U64.max := by
                  have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
                  have h2 : (UScalar.cast .U64 req.num_heads).val ≤ U32.max := by scalar_tac
                  rw [U32.max_eq, U64.max_eq] at *
                  have := Nat.mul_le_mul h1 h2; omega
                step as ⟨bh, hbh⟩
                by_cases hgt : bh > UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
                · simp only [hgt, ↓reduceIte]
                  have hbh_le : req.batch.val * req.num_heads.val ≤ 2147483647 := by
                    have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
                      simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
                    have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                    have h2 : (UScalar.cast .U64 req.num_heads).val = req.num_heads.val := by scalar_tac
                    have h3 : (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X).val = 2147483647 := by scalar_tac
                    have hle : bh.val ≤ (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_X).val := by scalar_tac
                    rw [h1, h2] at hbh
                    omega
                  by_cases htp : 128#u32 > facts.max_threads_per_block
                  · simp only [htp, ↓reduceIte, WP.spec_ok]
                  · simp only [htp, ↓reduceIte]
                    have htp_hw : (128#u32).val ≤ facts.max_threads_per_block.val := by scalar_tac
                    step as ⟨r, hr⟩
                    cases r with
                    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                    | Ok val =>
                      simp only [rec_try_branch_ok, bind_ok]
                      by_cases hsm : val.total_bytes > facts.max_smem_bytes
                      · simp only [hsm, ↓reduceIte, WP.spec_ok]
                      · rw [ite_eq_right hsm]
                        have hsm_le : val.total_bytes.val ≤ facts.max_smem_bytes.val := by scalar_tac
                        refine (WP.spec_ok _).mpr ?_
                        dsimp only
                        exact ⟨rfl, rfl, rfl, rfl, hdk_pos, hdv_pos, rfl, hcw_ne1, rfl, rfl, htp_hw,
                          rfl, hsm_le, rfl, hbh_le, hpdl, hr⟩
              refine rec_spec_ite (fun hp => ?_) fun hp => ?_
              on_goal 1 => refine rec_spec_ite (fun hsup => ?_) fun _ => (WP.spec_ok _).mpr trivial
              all_goals
                refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun hcw1 => ?_
                have h := htail (by tauto) (fun h => hcw1 (by scalar_tac))
                exact rec_spec_ite (fun _ => rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ =>
                  rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => h) fun _ => h

end Rime.Ptx
