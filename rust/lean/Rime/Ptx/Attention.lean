import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize
import Rime.Ptx.Gemm
import Rime.Facts.Wave

/-!
# Stage 4 `attention` / FlashDecoding / QSA hardware planners (`rime_ptx::codegen::attention::plan`)

Unbounded Lean 4 proofs over all 4 Aeneas-extracted certifying planners and validators in
`rime_ptx::codegen::attention::plan` (zero `sorry`, zero extra axioms):
- `derive_attention_gqa_ratio_spec`: exact positive integer GQA divisibility `num_q_heads = g * num_kv_heads`
  and `num_q_heads ≤ 65535` (no CUDA `grid.z` or `u16` ABI truncation).
- `validate_paged_kv_alignment_spec`: exact paged-KV block alignment (`page_size | block_kv` or `block_kv | page_size`).
- `derive_vector_decode_plan_sound`: the vector kernels' decode plans, as `AttentionPlanOk`.
- `derive_decode_kv_splits_spec`: panic-free FlashDecoding Split-KV wave sizing: what is asked for, or the fewest splits of
  least time (`Rime.Facts.split_parts_spec`).
- `derive_attention_plan_sound`: end-to-end certified `AttentionLaunchPlan` invariants across
  DecodeSplitKv / DecodeDirect (on the prefill forward where it takes them, `DecodeForwardOk`, else the vector kernels) /
  DecodeMerge (of the parts its split takes) / QsaForward / QsaBackward / PrefillForward / PrefillBackward,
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

/-- The sets of key and value tiles a forward keeps (`key_tile_sets`): one a stage, but one for all where the threads that
multiply a stage take a cache of codes (`staged` bytes a key) into the tiles right before (`mma.sync`). -/
def keyTileSets (family : codegen.legalize.NvidiaIsaFamily) (stages staged : Nat) : Nat :=
  match family with
  | .AmpereAdaMmaSync | .BlackwellConsumerMmaTma => if 0 < staged then 1 else stages
  | _ => stages

/-- The staging areas of a cache of codes a forward keeps (`code_areas`): a stage each where the threads that multiply a
stage take it into the tiles, two for a loader of its own, whose stages alternate between them. -/
def codeAreas (family : codegen.legalize.NvidiaIsaFamily) (stages : Nat) : Nat :=
  match family with
  | .AmpereAdaMmaSync | .BlackwellConsumerMmaTma => stages
  | _ => 2

/-- The parts a forward's value head splits into (`value_parts`), each a CTA's: the fewest of at most 256 columns; a
backward takes its value head whole. -/
def valueParts (is_bwd : Bool) (dv : Nat) : Nat :=
  if is_bwd = true ∨ dv ≤ 256 then 1 else if dv % 256 = 0 then dv / 256 else dv / 256 + 1

/-- The columns of each part of a forward's value head (`value_part`): the whole head where one part holds it, else the
parts' even share rounded up to whole 16 columns. -/
def valuePart (is_bwd : Bool) (dv : Nat) : Nat :=
  if valueParts is_bwd dv = 1 then dv
  else
    let share := if dv % valueParts is_bwd dv = 0 then dv / valueParts is_bwd dv else dv / valueParts is_bwd dv + 1
    if share % 16 = 0 then share else (share / 16 + 1) * 16

/-- Whether a forward reads its values from the tile of its keys, whose leading columns they are (`values_share_keys`). -/
def valuesShareKeys (is_bwd values_in_key : Bool) (staged cta_div bkv pv_k part_bytes value_bytes : Nat) : Bool :=
  !is_bwd && values_in_key && staged == 0 && cta_div == 1 && pv_k == bkv && part_bytes % 128 == 0 &&
    value_bytes % 128 == 0

/-- The value columns each stage of a prefill CTA holds beside its keys (`derive_prefill_resources`): none where a
forward reads them from its keys' tile (`valuesShareKeys`), else its part of the value head (`valuePart`). -/
def prefillLocalDv (family : codegen.legalize.NvidiaIsaFamily) (is_bwd values_in_key : Bool)
    (dtype : codegen.ir.MmaDType) (staged bkv dv : Nat) : Nat :=
  if valuesShareKeys is_bwd values_in_key staged 1 bkv (prefillPvK family is_bwd dtype bkv)
      (tileBytesNat dtype (valuePart is_bwd dv)) (tileBytesNat dtype dv) then 0
  else valuePart is_bwd dv

theorem valuePart_bwd (dv : Nat) : valuePart true dv = dv := by simp [valuePart, valueParts]

theorem prefillLocalDv_bwd (family : codegen.legalize.NvidiaIsaFamily) (values_in_key : Bool)
    (dtype : codegen.ir.MmaDType) (staged bkv dv : Nat) : prefillLocalDv family true values_in_key dtype staged bkv dv = dv := by
  simp [prefillLocalDv, valuesShareKeys, valuePart_bwd]

/-- The bytes of a prefill forward's barriers a stage (`ring_barrier_bytes`): the keys' two, and where a Hopper forward's
values have a ring of their own (`hopper_values_ring`: a tile of their own, `dv` columns, no cache of codes, two stages)
theirs. -/
def ringBarrierBytes (family : codegen.legalize.NvidiaIsaFamily) (dv staged stages : Nat) : Nat :=
  match family with
  | .HopperWgmmaTma => if 0 < dv ∧ staged = 0 ∧ stages = 2 then 32 else 16
  | _ => 16

/-- The type of the output gradient's tiles (`grad_dtype`): fp32 words, as TF32's, where it arrives in fp32 (`split`,
`AttentionPlanRequest::split_grads`), else the call's own. -/
def gradDt (dtype : codegen.ir.MmaDType) (split : Bool) : codegen.ir.MmaDType :=
  if split = true then .Tf32 else dtype

/-- Whether a family's products take an fp32 output gradient's halves from tiles of their own (`halves_tiled`):
`wgmma`'s and `tcgen05`'s. -/
def halvesTiled : codegen.legalize.NvidiaIsaFamily → Bool
  | .HopperWgmmaTma | .BlackwellTcgen05Tmem => true
  | _ => false

/-- The shared memory of an fp32 output gradient's halves' tiles, `elems` of them in `dtype` (`halves_bytes`). -/
def halvesBytes (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (split : Bool) (elems : Nat) : Nat :=
  if split = true ∧ halvesTiled family = true then 2 * alignedTileBytesNat dtype elems else 0

/-- A delta call's tiles of its output gradient (`delta_grad_bytes`): its halves' or its words'. -/
def deltaGradBytes (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (split : Bool) (elems : Nat) : Nat :=
  if split = true ∧ halvesTiled family = true then halvesBytes family dtype split elems
  else alignedTileBytesNat (gradDt dtype split) elems

/-- The shared memory of a deterministic query-shared band bias's step scratch (`band_scratch_bytes`): fp32 logits'
gradients (`local_q * block_kv`) and row origins (`local_q`), aligned to 1024 B, when walking queries (`keys = false`). -/
def bandBytes (ordered keys : Bool) (local_q bkv : Nat) : Nat :=
  if ordered = true ∧ keys = false then alignedTileBytesNat .Tf32 (local_q * (bkv + 1)) else 0

/-- Exact layout-size SMEM lower bound for FlashAttention prefill of heads `hd` wide and values `dv` wide (covering
aligned Q, KV tiles with exact aligned PV K extent for V (`keyTileSets` of them), the `codeAreas` areas of the `staged`
bytes a key lands in, and a trailer of the barriers, the spans' reach and the skipped tiles' words for forward, whose `P`
stays in registers or tensor memory; and a header of the same + K + V + `stages` × (Q + dO) for backward, with
`P` and `dS` where it makes the queries' gradient (`queries`; a delta call keeps `P` itself) and a third P where the CTA
holds one (`owns`, `ownsProbTile`)); `dO`'s tiles of its own words (`gradDt`). A backward that walks the keys (`keys`)
holds Q + dO and stages K + V, stages `dS` alone, and writes `dQ` through an fp32 tile of `hd` words and 8 more a row
past the header. -/
def prefillSmemBytesMin (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (split : Bool) (local_q local_kv hd dv block_kv stages staged : Nat)
    (queries owns keys ordered : Bool) : Nat :=
  let pv_k := prefillPvK family is_bwd dtype block_kv
  if is_bwd = true then
    let hdr := alignUp1024 (stages * 16 + 288)
    let kv := alignedTileBytesNat dtype (block_kv * hd) + alignedTileBytesNat dtype (block_kv * dv)
    let qdo := alignedTileBytesNat dtype (local_q * hd) + alignedTileBytesNat (gradDt dtype split) (local_q * dv)
    if keys = true then
      max (hdr + qdo + stages * kv +
        (1 + (if owns = true then 1 else 0)) * alignedTileBytesNat dtype (local_q * block_kv))
        (hdr + local_q * (hd * 4 + 32))
    else
      hdr + kv + stages * qdo +
      ((if queries = true then 2 else 0) + (if owns = true then 1 else 0)) * alignedTileBytesNat dtype (local_q * block_kv) +
      bandBytes ordered false local_q block_kv
  else
    keyTileSets family stages staged * alignUp1024 (tileBytesNat dtype (local_kv * hd) + tileBytesNat dtype (pv_k * dv)) +
    codeAreas family stages * alignUp1024 (local_kv * staged) +
    alignedTileBytesNat dtype (local_q * hd) +
    alignUp1024 (stages * (ringBarrierBytes family dv staged stages + 4) + 256)

/-- The softmax warpgroups of a Blackwell prefill forward with `q` rows a CTA (`blackwell_prefill_consumers`). -/
def blackwellConsumers (q : Nat) : Nat := if q > 128 then 2 else 1

/-- The tiles of scores each of `c` softmax warpgroups holds at once (`blackwell_prefill_lookahead`), of `most` columns. -/
def blackwellLookahead (c bkv hd stages most : Nat) : Nat :=
  if stages < 3 then 1 else if (bkv * 2 + hd) * c ≤ most then 2 else 1

/-- The tensor-memory columns a Blackwell prefill forward of `q` rows a CTA uses: every softmax warpgroup's output and
the scores of the tiles it holds at once; where each CTA walks one tile of keys (`one_tile`), the larger of that tile's
scores and its output past the `p_cols` columns `P` packs into. -/
def prefillTmemNeed (one_tile : Bool) (p_cols q bkv hd stages : Nat) : Nat :=
  if one_tile then max bkv (p_cols + hd) * blackwellConsumers q
  else (bkv * blackwellLookahead (blackwellConsumers q) bkv hd stages 512 + hd) * blackwellConsumers q

/-- Whether every CTA of a prefill walks a single tile of keys (`walks_one_key_tile`). -/
def walksOneTile (is_bwd : Bool) (mask : codegen.attention.AttentionMask) (bq bkv : Nat) : Bool :=
  !is_bwd && (match mask with | .SlidingWindow w => w.val | _ => 0) == 1 && bkv % bq == 0

/-- The tensor-memory columns of a Blackwell backward CTA (`backward_columns`): `dK` (`hd`), `dV` (`dv`) and a tail for
the scores, `dP` and `dQ`; where they pass 512, each tile of keys takes two CTAs, either with its gradient and the tail
past the wider; the tail alone without the keys' gradients (`keys`), and the probabilities beside `dP` without the queries'
(`queries`, a delta call). -/
def prefillBwdCols (bkv hd dv : Nat) (keys queries adds : Bool) : Nat :=
  if keys = false then (if queries then max bkv hd else 2 * bkv)
  else if hd + dv + max bkv hd ≤ 512 then hd + dv + (if adds then max bkv hd else bkv)
  else max hd dv + (if adds then max bkv hd else bkv)

/-- Whether each tile of keys of a Blackwell backward takes two CTAs (`splits_key_tile`): the keys' and values' gradients
and the tail pass 512 columns. -/
def prefillSplitsKeyTile (bkv hd dv : Nat) (keys : Bool) : Bool :=
  keys && decide (512 < hd + dv + max bkv hd)

/-- Whether a backward CTA holds a third tile of probabilities (`owns_probability_tile`): on Blackwell, where the bias's
gradient reads probabilities other than `dV`'s (`keeps`) and the CTA makes `dV` of a tile of keys it holds alone. -/
def ownsProbTile (family : codegen.legalize.NvidiaIsaFamily) (bkv hd dv : Nat) (keys keeps : Bool) : Bool :=
  if keeps then
    if keys then
      match family with
      | .BlackwellTcgen05Tmem => !prefillSplitsKeyTile bkv hd dv keys
      | _ => false
    else false
  else false

/-- The columns `P` packs a Blackwell forward's `block_kv` scores into. -/
def prefillPCols (dtype : codegen.ir.MmaDType) (bkv : Nat) : Nat :=
  prefillPvK .BlackwellTcgen05Tmem false dtype bkv * mmaElemBits dtype / 32

private theorem bkv_hd_le_prefillTmemNeed (p q bkv hd stages : Nat) :
    bkv + hd ≤ prefillTmemNeed false p q bkv hd stages := by
  unfold prefillTmemNeed
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hl : 1 ≤ blackwellLookahead (blackwellConsumers q) bkv hd stages 512 := by
    unfold blackwellLookahead; split_ifs <;> omega
  have hc : 1 ≤ blackwellConsumers q := by unfold blackwellConsumers; split_ifs <;> omega
  calc bkv + hd ≤ bkv * blackwellLookahead (blackwellConsumers q) bkv hd stages 512 + hd :=
        Nat.add_le_add_right (Nat.le_mul_of_pos_right _ hl) _
    _ ≤ _ := Nat.le_mul_of_pos_right _ hc

/-- Exact layout-size SMEM bytes required by Tensor-Core QSA forward or Q-stationary backward
(covering aligned doc-ID buffer, Q / dO, `stages` tiles of K / V, P / dS, and backward row-meta). -/
def qsaTcSmemBytes (family : codegen.legalize.NvidiaIsaFamily) (is_bwd has_doc_ids : Bool)
    (dtype : codegen.ir.MmaDType) (block_q block_kv head_dim stages : Nat) : Nat :=
  let doc := if has_doc_ids = true then alignUp1024 ((block_q + block_kv * stages) * 4) else 0
  let q := alignedTileBytesNat dtype (block_q * head_dim)
  let kv := alignedTileBytesNat dtype (block_kv * head_dim * 2 * stages)
  if is_bwd = true then
    1024 + doc + q + q + kv + alignedTileBytesNat dtype (block_q * block_kv * 2) +
      alignUp1024 (block_q * 8)
  else
    1024 + doc + q + kv +
      (match family with
       | .BlackwellTcgen05Tmem => alignedTileBytesNat dtype (block_q * block_kv)
       | _ => 0)

/-- The widest heads of `dtype` a backward's warps take whole (`wide_heads`): 128 columns, 32 of TF32. -/
def wideLimit (dtype : codegen.ir.MmaDType) : Std.U32 :=
  match dtype with
  | .Tf32 => 32#u32
  | _ => 128#u32

/-- The shared memory of Hopper backward's dedicated fp32 `dQ` TMA reduction buffer (`hopper_dq_buf_bytes`). -/
def hopperDqBufBytes (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (walks_keys adds_dq split ordered : Bool) (local_q hd dv : Nat) : Nat :=
  match family with
  | .HopperWgmmaTma =>
    if walks_keys = false ∧ adds_dq = true ∧ split = false ∧ ordered = false ∧
       hd ≤ (wideLimit dtype).val ∧ dv ≤ (wideLimit dtype).val ∧ hd ≤ dv
    then alignedTileBytesNat .Tf32 (local_q * hd)
    else 0
  | _ => 0

/-- Exact family-specific tile legality enforced by `validate_prefill_tiles`, of heads `head_dim` wide (a backward's at
most 256, a forward's as wide as shared memory holds its tiles) and values `value_dim` wide, a part of which
(`valuePart`, a backward's whole) is the `N` of `P · V`, in `dtype`. -/
def PrefillFamilyTilesOk (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (is_bwd : Bool)
    (block_q block_kv head_dim value_dim : Nat) : Prop :=
  16 ≤ block_kv ∧ block_kv ≤ 256 ∧ block_kv % 16 = 0 ∧
  16 ≤ head_dim ∧ (is_bwd = true → head_dim ≤ 256) ∧ head_dim % 16 = 0 ∧
  16 ≤ value_dim ∧ valuePart is_bwd value_dim ≤ 256 ∧ value_dim % 16 = 0 ∧
  (family = .BlackwellTcgen05Tmem →
    (block_q = 64 ∨ block_q = 128 ∨ (block_q = 256 ∧ is_bwd = false)) ∧
    (is_bwd = true → block_kv = 64 ∨ block_kv = 128)) ∧
  (family ≠ .BlackwellTcgen05Tmem →
    (block_q = 64 ∨ (block_q = 128 ∧ family = .HopperWgmmaTma ∧ is_bwd = false) ∨
      (block_q = 32 ∧ is_bwd = true ∧ family ≠ .HopperWgmmaTma)) ∧
    (is_bwd = true → block_kv = block_q ∨
      (family = .HopperWgmmaTma ∧ block_kv = 128 ∧ head_dim ≤ (wideLimit dtype).val ∧ value_dim ≤ (wideLimit dtype).val)) ∧
    (family ≠ .HopperWgmmaTma → block_kv ≤ 128) ∧
    (is_bwd = true → (wideLimit dtype).val < head_dim ∨ (wideLimit dtype).val < value_dim →
      block_q = 32 ∨ family = .HopperWgmmaTma))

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

private theorem attn_is_none_none {α : Type} :
    core.option.Option.is_none (none : Option α) = true := rfl

private theorem attn_is_none_some {α : Type} (x : α) :
    core.option.Option.is_none (some x) = false := rfl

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

private theorem attn_spec_bind_prod2 {α β γ : Type} {x : Result (α × β)} {f : α → β → Result γ}
    {P : α × β → Prop} {Q : γ → Prop}
    (hx : x ⦃ P ⦄) (hf : ∀ a b, P (a, b) → f a b ⦃ Q ⦄) :
    (do let (a, b) ← x; f a b) ⦃ Q ⦄ :=
  WP.spec_bind hx (fun ⟨a, b⟩ h => hf a b h)

private theorem attn_spec_bind_prod3 {α β γ δ : Type} {x : Result (α × β × γ)}
    {f : α → β → γ → Result δ} {P : α × β × γ → Prop} {Q : δ → Prop}
    (hx : x ⦃ P ⦄) (hf : ∀ a b c, P (a, b, c) → f a b c ⦃ Q ⦄) :
    (do let (a, b, c) ← x; f a b c) ⦃ Q ⦄ :=
  WP.spec_bind hx (fun ⟨a, b, c⟩ h => hf a b c h)

/-- `derive_decode_gqa_group_tile` never panics and certifies maximal KV-once GQA query-head
packing group `g_blk ∈ [1, min(gqa_ratio, 16)]` with aligned SMEM budget
`128 + g_blk * ((head_dim + value_dim) * 4) ≤ smem_bytes ≤ max_smem_bytes` and `smem_bytes % 128 = 0`. -/
@[step]
theorem derive_decode_gqa_group_tile_spec
    (gqa_ratio head_dim value_dim max_smem_bytes : Std.U32) :
    codegen.attention.plan.derive_decode_gqa_group_tile gqa_ratio head_dim value_dim
      max_smem_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        1 ≤ p.1.val ∧ p.1.val ≤ 16 ∧ p.1.val ≤ gqa_ratio.val ∧
        128 + p.1.val * ((head_dim.val + value_dim.val) * 4) ≤ p.2.val ∧
        p.2.val ≤ max_smem_bytes.val ∧ p.2.val % 128 = 0 ⦄ := by
  unfold codegen.attention.plan.derive_decode_gqa_group_tile
  by_cases hg : gqa_ratio = 0#u32
  · simp only [hg, ↓reduceIte, WP.spec_ok]
  · simp only [hg, ↓reduceIte]
    by_cases hhd : head_dim = 0#u32
    · simp only [hhd, ↓reduceIte, WP.spec_ok]
    · simp only [hhd, ↓reduceIte]
      by_cases hvd : value_dim = 0#u32
      · simp only [hvd, ↓reduceIte, WP.spec_ok]
      · simp only [hvd, ↓reduceIte, lift, bind_ok]
        have hg_pos : gqa_ratio.val > 0 := by scalar_tac
        have hhd_pos : head_dim.val > 0 := by scalar_tac
        have hvd_pos : value_dim.val > 0 := by scalar_tac
        cases ha : U32.checked_add head_dim value_dim with
        | none => simp only [WP.spec_ok]
        | some v =>
          have hv := attn_u32_checked_add_some ha
          dsimp only
          cases hm : U32.checked_mul v 4#u32 with
          | none => simp only [WP.spec_ok]
          | some v1 =>
            have hv1 := attn_u32_checked_mul_some hm
            have h4 : (4#u32 : U32).val = 4 := by decide
            rw [h4] at hv1
            have hv1_pos : v1.val > 0 := by omega
            dsimp only
            by_cases hms : max_smem_bytes < 256#u32
            · simp only [hms, ↓reduceIte, WP.spec_ok]
            · simp only [hms, ↓reduceIte]
              step as ⟨i, hi⟩
              have hi_le : i.val * 128 ≤ max_smem_bytes.val := by
                rw [hi]; exact Nat.div_mul_le_self _ _
              have hmul_fit : i.val * 128 ≤ U32.max := by
                have : max_smem_bytes.val ≤ U32.max := by scalar_tac
                omega
              step as ⟨max_aligned, hma⟩
              have hma_ge : 128 ≤ max_aligned.val := by
                have : 256 ≤ max_smem_bytes.val := by scalar_tac
                rw [hma, hi]; omega
              step as ⟨avail, _⟩
              step as ⟨max_fit, _⟩
              by_cases hmf0 : max_fit = 0#u32
              · simp only [hmf0, ↓reduceIte, WP.spec_ok]
              · simp only [hmf0, ↓reduceIte]
                have hmf_pos : 1 ≤ max_fit.val := by scalar_tac
                have hcap_s :
                    (if gqa_ratio > 16#u32 then ok 16#u32 else ok gqa_ratio) ⦃ c =>
                      1 ≤ c.val ∧ c.val ≤ 16 ∧ c.val ≤ gqa_ratio.val ⦄ := by
                  by_cases h16 : gqa_ratio > 16#u32
                  · simp only [h16, ↓reduceIte, WP.spec_ok]
                    exact ⟨by decide, by decide, by scalar_tac⟩
                  · simp only [h16, ↓reduceIte, WP.spec_ok]
                    exact ⟨by omega, by scalar_tac, le_refl _⟩
                apply WP.spec_bind hcap_s
                intro cap16 ⟨hc1, hc16, hcg⟩
                have hgb_s :
                    (if max_fit < cap16 then ok max_fit else ok cap16) ⦃ g =>
                      1 ≤ g.val ∧ g.val ≤ 16 ∧ g.val ≤ gqa_ratio.val ⦄ := by
                  by_cases hlt : max_fit < cap16
                  · simp only [hlt, ↓reduceIte, WP.spec_ok]
                    have : max_fit.val < cap16.val := by scalar_tac
                    exact ⟨hmf_pos, by omega, by omega⟩
                  · simp only [hlt, ↓reduceIte, WP.spec_ok]
                    exact ⟨hc1, hc16, hcg⟩
                apply WP.spec_bind hgb_s
                intro g_blk ⟨hg1, hg16, hgg⟩
                cases hm2 : U32.checked_mul g_blk v1 with
                | none => simp only [WP.spec_ok]
                | some v2 =>
                  have hv2 := attn_u32_checked_mul_some hm2
                  dsimp only
                  cases ha3 : U32.checked_add 128#u32 v2 with
                  | none => simp only [WP.spec_ok]
                  | some v3 =>
                    have hv3 := attn_u32_checked_add_some ha3
                    have h128 : (128#u32 : U32).val = 128 := by decide
                    rw [h128] at hv3
                    dsimp only
                    apply WP.spec_bind (checked_align_up_spec v3 128#u32)
                    intro o4 ho4
                    cases o4 with
                    | none => simp only [WP.spec_ok]
                    | some v4 =>
                      by_cases hgt : v4 > max_smem_bytes
                      · simp only [hgt, ↓reduceIte, WP.spec_ok]
                      · simp only [hgt, ↓reduceIte, WP.spec_ok]
                        obtain ⟨_, _, hle, _, hmod⟩ := ho4
                        rw [h128] at hmod
                        have hmax : v4.val ≤ max_smem_bytes.val := by scalar_tac
                        have hlb : 128 + g_blk.val * ((head_dim.val + value_dim.val) * 4) ≤ v4.val := by
                          rw [hv2, hv1, hv] at hv3; omega
                        exact ⟨hg1, hg16, hgg, hlb, hmax, hmod⟩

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

/-- `derive_decode_kv_splits` never panics and takes at least one split of positive `batch`, `num_kv_heads`, `seq_kv` and
`block_kv`: those asked for, or what `split_parts` finds. -/
@[step]
theorem derive_decode_kv_splits_spec
    (batch num_kv_heads seq_kv block_kv multiprocessors requested_splits : Std.U32) :
    codegen.attention.plan.derive_decode_kv_splits batch num_kv_heads seq_kv block_kv
      multiprocessors requested_splits ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s =>
        1 ≤ s.val ∧ (requested_splits.val > 0 → s = requested_splits) ∧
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
          by_cases hreq : requested_splits > 0#u32
          · simp only [hreq, ↓reduceIte, WP.spec_ok]
            exact ⟨by scalar_tac, fun _ => trivial, hb_pos, hkv_pos, hskv_pos, hbk_pos⟩
          · simp only [hreq, ↓reduceIte, lift, bind_ok, core.num.U32.saturating_mul]
            have hbw_fit : (UScalar.cast .U64 batch).val * (UScalar.cast .U64 num_kv_heads).val ≤ U64.max := by
              have h1 : (UScalar.cast .U64 batch).val ≤ U32.max := by scalar_tac
              have h2 : (UScalar.cast .U64 num_kv_heads).val ≤ U32.max := by scalar_tac
              rw [U32.max_eq, U64.max_eq] at *
              have := Nat.mul_le_mul h1 h2; omega
            step as ⟨base_work, _⟩
            apply WP.spec_bind (Rime.Facts.split_parts_spec base_work kv_tiles 1#u32 _ _)
            rintro splits ⟨hs1, _⟩
            simp only [WP.spec_ok]
            exact ⟨hs1, fun h => absurd h (by scalar_tac), hb_pos, hkv_pos, hskv_pos, hbk_pos⟩

/-- The shared memory of a delta call from the output (`output_delta_resources`): the header and its tiles of `dO` and of
`O`'s `min(bkv, bq)` rows, each aligned, `dO`'s of its own words (`gradDt`). -/
def outputDeltaSmem (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (split : Bool)
    (bq bkv dv : Nat) : Nat :=
  1024 + deltaGradBytes family dtype split (bq * dv) + alignedTileBytesNat dtype (min bkv bq * dv)

/-- Whether a backward call makes at least one gradient (`makes_gradients`), as opposed to a delta call. -/
def makesGradients (makes : codegen.attention.plan.BackwardMakes) : Bool :=
  makes.key_grads || makes.query_grads || makes.bias_grads

/-- Whether a backward makes a delta of the output alone (`BackwardMakes`), which runs a kernel of its own. -/
def deltaOfOutput (is_bwd : Bool) (makes : codegen.attention.plan.BackwardMakes) : Bool :=
  is_bwd && !makesGradients makes && makes.delta_of_output

/-- Whether a backward is the query-stationary pass (`backward_walks_keys`), holding a tile of queries and walking the
keys on its ring (`!key_grads && query_grads && !adds_query_grads && !delta_of_output`). -/
def backwardWalksKeys (is_bwd : Bool) (makes : codegen.attention.plan.BackwardMakes) : Bool :=
  is_bwd && !makes.key_grads && makes.query_grads && !makes.adds_query_grads && !makes.delta_of_output

/-- Whether a call walks its keys' tiles on its grid (`check_prefill_caps`): a query-walk backward's, whereas a forward,
a delta of the output alone, and a stationary `dQ` pass run on a grid of queries' tiles. -/
def walksKeys (is_bwd : Bool) (makes : codegen.attention.plan.BackwardMakes) : Bool :=
  is_bwd && !deltaOfOutput is_bwd makes && !backwardWalksKeys is_bwd makes

private def PrefillCandOk
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (dtype : codegen.ir.MmaDType) (mask : codegen.attention.AttentionMask) (keeps : Bool) (staged : Nat)
    (values_in_key : Bool) (makes : codegen.attention.plan.BackwardMakes) (split : Bool)
    (block_q block_kv head_dim value_dim stages : Std.U32)
    (res : codegen.attention.plan.PrefillResources) : Prop :=
  PrefillFamilyTilesOk facts.family dtype is_bwd block_q.val block_kv.val head_dim.val value_dim.val ∧
  (if deltaOfOutput is_bwd makes then outputDeltaSmem facts.family dtype split block_q.val block_kv.val value_dim.val ≤ res.smem_bytes.val
   else
    prefillSmemBytesMin facts.family is_bwd dtype split block_q.val block_kv.val head_dim.val
      (prefillLocalDv facts.family is_bwd values_in_key dtype staged block_kv.val value_dim.val) block_kv.val
      stages.val staged (!is_bwd || makesGradients makes)
      (ownsProbTile facts.family block_kv.val head_dim.val value_dim.val (!is_bwd || makes.key_grads) keeps)
      (backwardWalksKeys is_bwd makes) (is_bwd && makes.ordered_band) ≤ res.smem_bytes.val) ∧
  res.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  128 ≤ res.threads_per_block.val ∧ res.threads_per_block.val ≤ 1024 ∧
  res.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  res.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ res.tmem_columns.val ≤ 512 ∧
  (facts.family = .BlackwellTcgen05Tmem →
    32 ≤ res.tmem_columns.val ∧
    (is_bwd = true →
      if deltaOfOutput is_bwd makes then min block_kv.val block_q.val ≤ res.tmem_columns.val
      else prefillBwdCols block_kv.val head_dim.val value_dim.val makes.key_grads
        (makesGradients makes) makes.adds_query_grads ≤
        res.tmem_columns.val) ∧
    (is_bwd = false →
      prefillTmemNeed (walksOneTile is_bwd mask block_q.val block_kv.val) (prefillPCols dtype block_kv.val) block_q.val
        block_kv.val (valuePart false value_dim.val) stages.val ≤ res.tmem_columns.val))

/-- A merge's shared memory (`decode_merge_smem_bytes`): a weight a part and the carried values', in 16-byte units. -/
def mergeSmemBytes (splits : Nat) : Nat := (4 * (splits + 1) + 15) / 16 * 16

/-- A decode call's plan on the prefill forward over its cache (`plan_decode_forward`): a forward tile the family
takes, of every resource `PrefillCandOk` bounds over a walk of all keys, packing at least one query head, with no
document ids, and a grid whose batch rows and heads of all splits are within CUDA's. -/
def DecodeForwardOk (p : codegen.attention.plan.AttentionLaunchPlan)
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  req.has_doc_ids = false ∧ 1 ≤ p.gqa_group_tile.val ∧ req.batch.val ≤ 65535 ∧
  (∃ res : codegen.attention.plan.PrefillResources,
    PrefillCandOk facts false req.dtype .Full req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads p.block_q p.block_kv req.head_dim req.value_dim
      p.stages res ∧
    p.smem_bytes = res.smem_bytes ∧ p.tmem_columns = res.tmem_columns ∧ p.threads_per_block = res.threads_per_block) ∧
  (if 1 < p.gqa_group_tile.val then req.num_kv_heads.val else req.num_q_heads.val) * p.kv_splits.val *
    valueParts false req.value_dim.val ≤ 65535

/-- Certified hardware-legality invariant satisfied by every accepted `AttentionLaunchPlan`,
including exact GQA quotient, exact requested dimensions, CUDA grid bounds, exact per-family
prefill tile constraints, Blackwell TMEM sufficiency, and exact layout-size SMEM lower/upper
bounds covering every emitted scratch, Q, KV-stage, P, and dS allocation. -/
def AttentionPlanOk (p : codegen.attention.plan.AttentionLaunchPlan)
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  p.family = facts.family ∧
  p.head_dim = req.head_dim ∧ p.value_dim = req.value_dim ∧
  p.head_dim.val > 0 ∧ p.value_dim.val > 0 ∧
  p.block_q.val > 0 ∧ p.block_kv.val > 0 ∧
  1 ≤ req.num_q_heads.val ∧ req.num_q_heads.val ≤ 65535 ∧
  p.gqa_ratio.val = req.num_q_heads.val / req.num_kv_heads.val ∧
  p.gqa_ratio.val ≥ 1 ∧ req.num_q_heads.val % req.num_kv_heads.val = 0 ∧
  1 ≤ p.gqa_group_tile.val ∧
  1 ≤ p.stages.val ∧
  128 ≤ p.threads_per_block.val ∧ p.threads_per_block.val ≤ 1024 ∧
  p.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  p.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  p.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ p.tmem_columns.val ≤ 512 ∧
  1 ≤ p.kv_splits.val ∧ p.kv_splits.val ≤ 65535 ∧
  ((req.kind = .DecodeSplitKv ∨ req.kind = .DecodeMerge) → req.requested_splits.val > 0 →
    p.kv_splits = req.requested_splits) ∧
  (req.page_size.val > 0 →
    p.page_size = req.page_size ∧
    (p.uses_tensor_core = false →
      req.page_size.val % p.block_kv.val = 0 ∨ p.block_kv.val % req.page_size.val = 0)) ∧
  (req.uses_pdl = true → facts.supports_pdl = true) ∧
  (req.kind = .DecodeSplitKv → p.uses_tensor_core = false →
    req.has_doc_ids = false ∧ p.block_q = req.seq_q ∧
    req.seq_q.val ≤ 65535 ∧ req.batch.val * req.num_q_heads.val ≤ 2147483647 ∧
    128 + p.gqa_group_tile.val * ((req.head_dim.val + req.value_dim.val) * 4) ≤ p.smem_bytes.val) ∧
  (req.kind = .DecodeMerge →
    req.has_doc_ids = false ∧ p.block_q = req.seq_q ∧
    req.seq_q.val ≤ 65535 ∧ req.batch.val * req.num_q_heads.val ≤ 2147483647 ∧
    p.smem_bytes.val = mergeSmemBytes p.kv_splits.val) ∧
  (req.kind = .DecodeDirect → p.kv_splits.val = 1 ∧ (p.uses_tensor_core = false →
    req.has_doc_ids = false ∧ p.block_q = req.seq_q ∧
    req.seq_q.val ≤ 65535 ∧ req.batch.val * req.num_q_heads.val ≤ 2147483647 ∧
    128 + p.gqa_group_tile.val * ((req.head_dim.val + req.value_dim.val) * 4) ≤ p.smem_bytes.val)) ∧
  ((req.kind = .DecodeSplitKv ∨ req.kind = .DecodeDirect) → p.uses_tensor_core = true →
    DecodeForwardOk p req facts) ∧
  (req.kind = .QsaForward →
    req.page_size.val = 0 ∧ p.kv_splits.val = 1 ∧
    req.seq_q.val ≤ 2147483647 ∧ req.batch.val ≤ 65535 ∧
    (p.uses_tensor_core = false →
      p.block_q.val = 1 ∧ p.block_kv.val = 1 ∧
      128 + req.head_dim.val * 4 + req.value_dim.val * 4 ≤ p.smem_bytes.val) ∧
    (p.uses_tensor_core = true →
      (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
      16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
      req.head_dim = req.value_dim ∧
      (p.block_q.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ p.block_q.val = 128)) ∧
      (p.block_kv.val = 16 ∨ p.block_kv.val = 32 ∨ p.block_kv.val = 64) ∧
      p.smem_bytes.val = qsaTcSmemBytes facts.family false req.has_doc_ids req.dtype p.block_q.val p.block_kv.val req.head_dim.val p.stages.val ∧
      (facts.family = .BlackwellTcgen05Tmem → p.block_kv.val + req.head_dim.val ≤ p.tmem_columns.val))) ∧
  (req.kind = .QsaBackward →
    req.page_size.val = 0 ∧ p.kv_splits.val = 1 ∧
    req.seq_q.val ≤ 2147483647 ∧ req.batch.val ≤ 65535 ∧
    (p.uses_tensor_core = false →
      p.block_q.val = 1 ∧ p.block_kv.val = 1 ∧
      128 + req.head_dim.val * 8 + req.value_dim.val * 4 ≤ p.smem_bytes.val) ∧
    (p.uses_tensor_core = true →
      (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
      16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
      req.head_dim = req.value_dim ∧ p.block_q.val = 64 ∧
      (p.block_kv.val = 16 ∨ p.block_kv.val = 32 ∨ p.block_kv.val = 64) ∧
      ((facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → p.block_kv.val = 64) ∧
      p.smem_bytes.val = qsaTcSmemBytes facts.family true req.has_doc_ids req.dtype p.block_q.val p.block_kv.val req.head_dim.val p.stages.val ∧
      (facts.family = .BlackwellTcgen05Tmem → req.head_dim.val + max p.block_kv.val req.head_dim.val ≤ p.tmem_columns.val))) ∧
  (req.kind = .PrefillForward →
    req.page_size.val = 0 ∧
    req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.num_q_heads.val * valueParts false req.value_dim.val ≤ 65535 ∧
    req.seq_q.val ≤ 2147483647 ∧
    PrefillFamilyTilesOk facts.family req.dtype false p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val ∧
    prefillSmemBytesMin facts.family false req.dtype req.split_grads p.block_q.val p.block_kv.val p.head_dim.val
      (prefillLocalDv facts.family false req.values_in_key req.dtype req.staged_key_bytes.val p.block_kv.val p.value_dim.val)
      p.block_kv.val p.stages.val
      req.staged_key_bytes.val true (ownsProbTile facts.family p.block_kv.val p.head_dim.val p.value_dim.val true req.keeps_probabilities) false false
      ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧
      prefillTmemNeed (walksOneTile false req.mask p.block_q.val p.block_kv.val) (prefillPCols req.dtype p.block_kv.val)
        p.block_q.val p.block_kv.val (valuePart false p.value_dim.val) p.stages.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .PrefillBackward →
    req.page_size.val = 0 ∧
    (makesGradients req.makes = false → mmaElemBits req.dtype ≠ 8) ∧
    (if deltaOfOutput true req.makes || backwardWalksKeys true req.makes then req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.seq_q.val ≤ 2147483647
     else req.batch.val * req.num_kv_heads.val ≤ 65535 ∧ req.seq_kv.val ≤ 2147483647) ∧
    (deltaOfOutput true req.makes → p.stages.val = 1) ∧
    PrefillFamilyTilesOk facts.family req.dtype true p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val ∧
    (if deltaOfOutput true req.makes then outputDeltaSmem facts.family req.dtype req.split_grads p.block_q.val p.block_kv.val p.value_dim.val ≤ p.smem_bytes.val
     else
      prefillSmemBytesMin facts.family true req.dtype req.split_grads p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val
        p.block_kv.val p.stages.val req.staged_key_bytes.val (makesGradients req.makes)
        (ownsProbTile facts.family p.block_kv.val p.head_dim.val p.value_dim.val req.makes.key_grads req.keeps_probabilities)
        (backwardWalksKeys true req.makes) req.makes.ordered_band
        ≤ p.smem_bytes.val) ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧
      (if deltaOfOutput true req.makes then min p.block_kv.val p.block_q.val ≤ p.tmem_columns.val
       else prefillBwdCols p.block_kv.val p.head_dim.val p.value_dim.val req.makes.key_grads
         (makesGradients req.makes)
         req.makes.adds_query_grads ≤ p.tmem_columns.val)))

/-- Values that fit where they come from (`values_fit_keys`): in the keys, no wider than them. -/
private theorem values_fit_keys_spec (values_in_key : Bool) (head_dim value_dim : Std.U32) :
    codegen.attention.plan.values_fit_keys values_in_key head_dim value_dim ⦃ b =>
      b = true → values_in_key = true → value_dim.val ≤ head_dim.val ⦄ := by
  unfold codegen.attention.plan.values_fit_keys
  cases values_in_key
  · simp [WP.spec_ok]
  · simp only [↓reduceIte, WP.spec_ok, decide_eq_true_eq]
    intro h _
    scalar_tac

/-- The type of the output gradient's tiles (`grad_dtype`), as `gradDt` has it. -/
@[step]
private theorem grad_dtype_spec (dtype : codegen.ir.MmaDType) (split : Bool) :
    codegen.attention.plan.grad_dtype dtype split ⦃ d => d = gradDt dtype split ⦄ := by
  unfold codegen.attention.plan.grad_dtype gradDt
  cases split <;> simp

/-- `takes_split_grads` never fails. -/
@[step]
private theorem takes_split_grads_spec (split : Bool) (kind : codegen.attention.plan.AttentionScheduleKind)
    (dtype : codegen.ir.MmaDType) :
    codegen.attention.plan.takes_split_grads split kind dtype ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.takes_split_grads codegen.attention.plan.passes_take
  cases split
  · simp
  · cases kind <;> cases dtype <;> simp [codegen.ir.MmaDType.element_bits]

/-- `halved_widths` never fails: its product saturates. -/
@[step]
private theorem halved_widths_spec (split key : Bool) (dv : Std.U64) :
    codegen.attention.plan.halved_widths split key dv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.halved_widths
  cases split <;> cases key <;> simp [core.num.U64.saturating_mul]

@[step]
private theorem check_attention_request_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.attention.plan.check_attention_request req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok gqa =>
        req.seq_q.val > 0 ∧
        req.head_dim.val > 0 ∧ req.value_dim.val > 0 ∧
        1 ≤ req.num_q_heads.val ∧ req.num_q_heads.val ≤ 65535 ∧
        gqa.val = req.num_q_heads.val / req.num_kv_heads.val ∧
        gqa.val ≥ 1 ∧ req.num_q_heads.val % req.num_kv_heads.val = 0 ∧
        (req.uses_pdl = true → facts.supports_pdl = true) ∧
        req.seq_kv.val > 0 ∧ req.batch.val > 0 ∧
        (req.values_in_key = true → req.value_dim.val ≤ req.head_dim.val) ⦄ := by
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
            -- Values in the keys are their leading columns (`values_fit_keys`).
            apply WP.spec_bind (values_fit_keys_spec req.values_in_key req.head_dim req.value_dim)
            intro fits hfits
            cases fits
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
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
                      -- An output gradient in fp32 where the products take its halves (`takes_split_grads`).
                      step as ⟨bsg⟩
                      cases bsg
                      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      simp only [↓reduceIte]
                      by_cases hfail : req.uses_pdl = true ∧ facts.supports_pdl = false
                      · simp only [hfail.1, hfail.2, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      rw [attn_pdl_ite_eq req.uses_pdl facts.supports_pdl _ _ hfail]
                      simp only [WP.spec_ok]
                      exact ⟨hsq_pos, hhd_pos, hvd_pos, by omega, hq_le, hgqa_eq, hgqa_ge1,
                        hgqa_mod, (attn_pdl_imp_true hfail).mpr trivial, by scalar_tac, by scalar_tac, hfits rfl⟩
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
      by_cases hst : req.requested_stages > 0#u32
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
        have hbq_tail :
            (if req.requested_block_q > 0#u32 then
               if req.requested_block_q != req.seq_q then
                 ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
               else if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_YZ then
                 ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else do
                 let i ← lift (UScalar.cast .U64 req.batch)
                 let i1 ← lift (UScalar.cast .U64 req.num_q_heads)
                 let bh ← i * i1
                 let i2 ← lift (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X)
                 if bh > i2 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                 else ok (core.result.Result.Ok ())
             else if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_YZ then
               ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
             else do
               let i ← lift (UScalar.cast .U64 req.batch)
               let i1 ← lift (UScalar.cast .U64 req.num_q_heads)
               let bh ← i * i1
               let i2 ← lift (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X)
               if bh > i2 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else ok (core.result.Result.Ok ())) ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok _ =>
                req.has_doc_ids = false ∧ req.seq_q.val ≤ 65535 ∧
                req.batch.val * req.num_q_heads.val ≤ 2147483647 ⦄ := by
          by_cases hbq0 : req.requested_block_q > 0#u32
          · simp only [hbq0, ↓reduceIte]
            cases hne : (req.requested_block_q != req.seq_q)
            · simp only [Bool.false_eq_true, ↓reduceIte]; exact hgrid
            · simp only [↓reduceIte, WP.spec_ok]
          · simp only [hbq0, ↓reduceIte]; exact hgrid
        have hdir :
            (match req.kind with
             | .PrefillForward => ok false | .PrefillBackward => ok false
             | .DecodeSplitKv => ok false | .DecodeMerge => ok false
             | .DecodeDirect => ok true | .QsaForward => ok false
             | .QsaBackward => ok false) ⦃ _ => True ⦄ := by
          cases req.kind <;> simp only [WP.spec_ok]
        -- A split call's sinks: its merge's.
        have hspl :
            (match req.kind with
             | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
             | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
             | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, true)
             | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, false)
             | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, false)
             | .QsaForward => ok (codegen.attention.plan.AttentionScheduleKind.QsaForward, false)
             | .QsaBackward => ok (codegen.attention.plan.AttentionScheduleKind.QsaBackward, false)) ⦃ p => p.1 = req.kind ⦄ := by
          cases req.kind <;> simp
        apply attn_spec_bind_prod2 hspl
        intro ask b0 hask
        have hask' : ask = req.kind := hask
        subst hask'
        apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
        · split <;> simp only [WP.spec_ok]
        intro sinks_of_split _
        split
        · simp only [WP.spec_ok]
        apply WP.spec_bind hdir
        intro b1 _
        cases b1
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hbq_tail
        · simp only [↓reduceIte]
          by_cases hsp : req.requested_splits > 1#u32
          · simp only [hsp, ↓reduceIte, WP.spec_ok]
          · simp only [hsp, ↓reduceIte]; exact hbq_tail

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
        by_cases hst : req.requested_stages > 0#u32
        · simp only [hst, ↓reduceIte, WP.spec_ok]
        · simp only [hst, ↓reduceIte]
          have hgrid_tail :
              (if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X then
                 ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else if req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ then
                 ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else ok (core.result.Result.Ok ())) ⦃ r =>
                match r with
                | .Err _ => True
                | .Ok _ => req.page_size.val = 0 ∧ req.seq_q.val ≤ 2147483647 ∧ req.batch.val ≤ 65535 ⦄ := by
            by_cases hsq : req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X
            · simp only [hsq, ↓reduceIte, WP.spec_ok]
            · simp only [hsq, ↓reduceIte]
              by_cases hb : req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ
              · simp only [hb, ↓reduceIte, WP.spec_ok]
              · simp only [hb, ↓reduceIte, WP.spec_ok]
                have hsq_le : req.seq_q.val ≤ codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                have hb_le : req.batch.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
                exact ⟨hpg0, by omega, by omega⟩
          have hbk_tail :
              (if req.requested_block_kv > 1#u32 then
                 if req.requested_block_kv != 16#u32 then
                   if req.requested_block_kv != 32#u32 then
                     if req.requested_block_kv != 64#u32 then
                       ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
                     else if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X then
                       ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                     else if req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ then
                       ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                     else ok (core.result.Result.Ok ())
                   else if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X then
                     ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                   else if req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ then
                     ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                   else ok (core.result.Result.Ok ())
                 else if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X then
                   ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                 else if req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ then
                   ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
                 else ok (core.result.Result.Ok ())
               else if req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_X then
                 ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else if req.batch > codegen.attention.plan.CUDA_MAX_GRID_YZ then
                 ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.InvalidDimensions)
               else ok (core.result.Result.Ok ())) ⦃ r =>
                match r with
                | .Err _ => True
                | .Ok _ => req.page_size.val = 0 ∧ req.seq_q.val ≤ 2147483647 ∧ req.batch.val ≤ 65535 ⦄ := by
            by_cases hbk : req.requested_block_kv > 1#u32
            · simp only [hbk, ↓reduceIte]
              by_cases h16 : (req.requested_block_kv != 16#u32) = true
              · rw [ite_eq_left h16]
                by_cases h32 : (req.requested_block_kv != 32#u32) = true
                · rw [ite_eq_left h32]
                  by_cases h64 : (req.requested_block_kv != 64#u32) = true
                  · rw [ite_eq_left h64, WP.spec_ok]; trivial
                  · rw [ite_eq_right h64]; exact hgrid_tail
                · rw [ite_eq_right h32]; exact hgrid_tail
              · rw [ite_eq_right h16]; exact hgrid_tail
            · simp only [hbk, ↓reduceIte]; exact hgrid_tail
          by_cases hbq : req.requested_block_q > 1#u32
          · simp only [hbq, ↓reduceIte]
            by_cases hq64 : (req.requested_block_q != 64#u32) = true
            · rw [ite_eq_left hq64]
              by_cases hq128 : (req.requested_block_q != 128#u32) = true
              · rw [ite_eq_left hq128, WP.spec_ok]; trivial
              · rw [ite_eq_right hq128]; exact hbk_tail
            · rw [ite_eq_right hq64]; exact hbk_tail
          · simp only [hbq, ↓reduceIte]; exact hbk_tail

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

/-- Whether a family's products take an fp32 gradient's halves from tiles (`halves_tiled`), as `halvesTiled` has it. -/
@[step]
private theorem halves_tiled_spec (family : codegen.legalize.NvidiaIsaFamily) :
    codegen.attention.plan.halves_tiled family ⦃ b => b = halvesTiled family ⦄ := by
  unfold codegen.attention.plan.halves_tiled halvesTiled
  cases family <;> simp

/-- A deterministic query-shared band bias's step scratch (`band_scratch_bytes`), as `bandBytes` has it. -/
@[step]
private theorem band_scratch_bytes_spec (ordered keys : Bool) (local_q block_kv : Std.U32) :
    codegen.attention.plan.band_scratch_bytes ordered keys local_q block_kv ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = bandBytes ordered keys local_q.val block_kv.val ⦄ := by
  unfold codegen.attention.plan.band_scratch_bytes
  cases ordered
  · simp [bandBytes]
  · cases keys
    · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
      cases ha : U32.checked_add block_kv 1#u32 with
      | none => simp only [WP.spec_ok]
      | some cols =>
        have hcols := attn_u32_checked_add_some ha
        have h1 : (1#u32 : U32).val = 1 := by decide
        rw [h1] at hcols
        cases hm : local_q.checked_mul cols with
        | none => simp only [hm, WP.spec_ok]
        | some elems =>
          have helems := attn_u32_checked_mul_some hm
          simp only [hm]
          step as ⟨r, hr⟩
          cases r with
          | Err _ => trivial
          | Ok b =>
            simp [bandBytes, hr, helems, hcols]
    · simp [bandBytes]

/-- An fp32 gradient's halves' tiles (`halves_bytes`), as `halvesBytes` has them. -/
@[step]
private theorem halves_bytes_spec (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (split : Bool) (elems : Std.U32) :
    codegen.attention.plan.halves_bytes family dtype split elems ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = halvesBytes family dtype split elems.val ⦄ := by
  unfold codegen.attention.plan.halves_bytes
  cases split
  · simp [halvesBytes]
  · simp only [↓reduceIte]
    step as ⟨t, ht⟩
    cases t
    · simp [halvesBytes, ← ht]
    · simp only [↓reduceIte]
      step as ⟨r, hr⟩
      cases r with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok val =>
        simp only [attn_try_branch_ok, bind_ok, lift]
        cases hm : U32.checked_mul val 2#u32 with
        | none => simp only [WP.spec_ok]
        | some v =>
          have hv := attn_u32_checked_mul_some hm
          have h2 : (2#u32 : U32).val = 2 := by decide
          have hc : (true = true ∧ halvesTiled family = true) := ⟨rfl, ht.symm⟩
          simp only [WP.spec_ok, halvesBytes, hc, and_self, ↓reduceIte]
          rw [hv, h2, hr]
          omega

/-- A delta call's tiles of its output gradient (`delta_grad_bytes`), as `deltaGradBytes` has them. -/
@[step]
private theorem delta_grad_bytes_spec (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (split : Bool) (elems : Std.U32) :
    codegen.attention.plan.delta_grad_bytes family dtype split elems ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = deltaGradBytes family dtype split elems.val ⦄ := by
  unfold codegen.attention.plan.delta_grad_bytes
  -- Its words' tiles (`grad_dtype`), where the products take no halves' tiles.
  have words : ∀ (md : codegen.ir.MmaDType), md = gradDt dtype split → ¬(split = true ∧ halvesTiled family = true) →
      codegen.attention.plan.checked_aligned_tile_bytes md elems ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok b => b.val = deltaGradBytes family dtype split elems.val ⦄ := by
    intro md hmd hc
    apply WP.spec_mono (checked_aligned_tile_bytes_spec md elems)
    intro r hr
    cases r with
    | Err _ => trivial
    | Ok b =>
      simp only [deltaGradBytes, hc, ↓reduceIte, ← hmd]
      exact hr
  cases split
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨md, hmd⟩
    exact words md hmd (by simp)
  · simp only [↓reduceIte]
    step as ⟨t, ht⟩
    cases t
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨md, hmd⟩
      exact words md hmd (by rw [← ht]; decide)
    · simp only [↓reduceIte]
      apply WP.spec_mono (halves_bytes_spec family dtype true elems)
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok b =>
        have hc : (true = true ∧ halvesTiled family = true) := ⟨rfl, ht.symm⟩
        simp only [deltaGradBytes, hc, and_self, ↓reduceIte]
        exact hr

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

private theorem blackwellLookahead_eq_one {c bkv hd s m : Nat} (h : s < 3 ∨ ¬ (bkv * 2 + hd) * c ≤ m) :
    blackwellLookahead c bkv hd s m = 1 := by
  unfold blackwellLookahead; split_ifs <;> omega

private theorem blackwellLookahead_eq_two {c bkv hd s m : Nat} (hs : ¬ s < 3) (h : (bkv * 2 + hd) * c ≤ m) :
    blackwellLookahead c bkv hd s m = 2 := by
  unfold blackwellLookahead; simp only [hs, h, ↓reduceIte]

@[step]
private theorem blackwell_prefill_consumers_spec (local_q : Std.U32) :
    codegen.attention.plan.blackwell_prefill_consumers local_q ⦃ c =>
      1 ≤ c.val ∧ c.val ≤ 2 ∧ c.val = blackwellConsumers local_q.val ⦄ := by
  unfold codegen.attention.plan.blackwell_prefill_consumers
  by_cases h : local_q > 128#u32
  · simp only [h, ↓reduceIte, WP.spec_ok]
    have hq : local_q.val > 128 := by scalar_tac
    refine ⟨by decide, by decide, ?_⟩
    rw [show blackwellConsumers local_q.val = 2 by simp [blackwellConsumers, hq]]; decide
  · simp only [h, ↓reduceIte, WP.spec_ok]
    have hq : ¬ local_q.val > 128 := by scalar_tac
    refine ⟨by decide, by decide, ?_⟩
    rw [show blackwellConsumers local_q.val = 1 by simp [blackwellConsumers, hq]]; decide

/-- With at least one warpgroup the lookahead is exactly `blackwellLookahead`: a sum that overflows is past `most`. -/
private theorem blackwell_prefill_lookahead_spec (consumers block_kv head_dim stages max_tmem_columns : Std.U32)
    (hc : 1 ≤ consumers.val) :
    codegen.attention.plan.blackwell_prefill_lookahead consumers block_kv head_dim stages max_tmem_columns ⦃ l =>
      1 ≤ l.val ∧ l.val ≤ 2 ∧
      l.val = blackwellLookahead consumers.val block_kv.val head_dim.val stages.val max_tmem_columns.val ⦄ := by
  unfold codegen.attention.plan.blackwell_prefill_lookahead
  have h2 : (2#u32 : Std.U32).val = 2 := by decide
  have hmx : max_tmem_columns.val ≤ 4294967295 := by scalar_tac
  have hgrow : ∀ x : Nat, x ≤ x * consumers.val := fun x => Nat.le_mul_of_pos_right x hc
  by_cases hs : stages < 3#u32
  · simp only [hs, ↓reduceIte, WP.spec_ok]
    have hs' : stages.val < 3 := by scalar_tac
    exact ⟨by decide, by decide, by rw [blackwellLookahead_eq_one (Or.inl hs')]; decide⟩
  · simp only [hs, ↓reduceIte, lift, bind_ok]
    have hs' : ¬ stages.val < 3 := by scalar_tac
    cases hm : U32.checked_mul block_kv 2#u32 with
    | none =>
      have hov := U32.checked_mul_bv_spec block_kv 2#u32
      rw [hm, h2, U32.max_eq] at hov
      have hbig := hgrow (block_kv.val * 2 + head_dim.val)
      simp only [WP.spec_ok]
      exact ⟨by decide, by decide, by rw [blackwellLookahead_eq_one (Or.inr (by omega))]; decide⟩
    | some v =>
      have hv := attn_u32_checked_mul_some hm
      rw [h2] at hv
      dsimp only
      cases ha : U32.checked_add v head_dim with
      | none =>
        have hov := U32.checked_add_bv_spec v head_dim
        rw [ha, U32.max_eq] at hov
        have hbig := hgrow (block_kv.val * 2 + head_dim.val)
        simp only [WP.spec_ok]
        exact ⟨by decide, by decide, by rw [blackwellLookahead_eq_one (Or.inr (by omega))]; decide⟩
      | some v1 =>
        have hv1 := attn_u32_checked_add_some ha
        dsimp only
        cases hm1 : U32.checked_mul v1 consumers with
        | none =>
          have hov := U32.checked_mul_bv_spec v1 consumers
          rw [hm1, U32.max_eq, hv1, hv] at hov
          simp only [WP.spec_ok]
          exact ⟨by decide, by decide, by rw [blackwellLookahead_eq_one (Or.inr (by omega))]; decide⟩
        | some need =>
          have hneed := attn_u32_checked_mul_some hm1
          rw [hv1, hv] at hneed
          dsimp only
          by_cases hn : need ≤ max_tmem_columns
          · simp only [hn, ↓reduceIte, WP.spec_ok]
            have hn' : need.val ≤ max_tmem_columns.val := by scalar_tac
            exact ⟨by decide, by decide, by rw [blackwellLookahead_eq_two hs' (by omega)]; decide⟩
          · simp only [hn, ↓reduceIte, WP.spec_ok]
            have hn' : ¬ need.val ≤ max_tmem_columns.val := by scalar_tac
            exact ⟨by decide, by decide, by rw [blackwellLookahead_eq_one (Or.inr (by omega))]; decide⟩

@[step]
private theorem splits_key_tile_spec (block_kv head_dim value_dim : Std.U32) (key_grads : Bool) :
    codegen.attention.plan.splits_key_tile block_kv head_dim value_dim key_grads ⦃ b =>
      b = prefillSplitsKeyTile block_kv.val head_dim.val value_dim.val key_grads ⦄ := by
  unfold codegen.attention.plan.splits_key_tile prefillSplitsKeyTile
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
  cases key_grads
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Bool.false_and]
  · simp only [↓reduceIte, lift, bind_ok]
    have hh : (UScalar.cast .U64 head_dim).val = head_dim.val := by scalar_tac
    have hv : (UScalar.cast .U64 value_dim).val = value_dim.val := by scalar_tac
    have ht : (UScalar.cast .U64 tail).val = tail.val := by scalar_tac
    step as ⟨i2, hi2⟩
    step as ⟨i4, hi4⟩
    simp only [Bool.true_and, decide_eq_decide]
    constructor <;> intro h <;> scalar_tac

@[step]
private theorem backward_columns_spec (block_kv head_dim value_dim : Std.U32) (key_grads query_grads adds_query_grads : Bool) :
    codegen.attention.plan.backward_columns block_kv head_dim value_dim key_grads query_grads adds_query_grads ⦃ o =>
      match o with
      | none => True
      | some p => p.1.val = prefillBwdCols block_kv.val head_dim.val value_dim.val key_grads query_grads adds_query_grads ⦄ := by
  unfold codegen.attention.plan.backward_columns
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
  cases key_grads
  · cases query_grads
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases hm : U32.checked_mul block_kv 2#u32 with
      | none => simp only [lift, bind_ok, WP.spec_ok]
      | some v =>
        have hv := attn_u32_checked_mul_some hm
        have h2 : (2#u32 : U32).val = 2 := by decide
        rw [h2] at hv
        simp only [lift, bind_ok, WP.spec_ok]
        show v.val = prefillBwdCols block_kv.val head_dim.val value_dim.val false false adds_query_grads
        unfold prefillBwdCols
        simp only [Bool.false_eq_true, ↓reduceIte]
        omega
    · simp [prefillBwdCols, htv, WP.spec_ok]
  · simp only [↓reduceIte]
    -- The scores and `dP` take the tail in turn with `dQ` where the walk adds into it, else alone.
    apply WP.spec_bind (Pₘ := fun (n : U32) =>
      (adds_query_grads = true → n.val = tail.val) ∧ (adds_query_grads = false → n.val = block_kv.val))
    · split
      · rename_i ha
        rw [WP.spec_ok]
        exact ⟨fun _ => rfl, fun h' => by rw [ha] at h'; cases h'⟩
      · rename_i ha
        rw [WP.spec_ok]
        exact ⟨fun h' => absurd h' ha, fun _ => rfl⟩
    intro held hheld
    apply WP.spec_bind (splits_key_tile_spec block_kv head_dim value_dim true)
    intro b hb
    simp only [prefillSplitsKeyTile, Bool.true_and] at hb
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hle : head_dim.val + value_dim.val + max block_kv.val head_dim.val ≤ 512 := by
        have := (decide_eq_false_iff_not.mp hb.symm)
        omega
      have hhle : held.val ≤ max block_kv.val head_dim.val := by
        cases hadd : adds_query_grads
        · exact (hheld.2 hadd).trans_le (Nat.le_max_left _ _)
        · exact Nat.le_of_eq ((hheld.1 hadd).trans htv)
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      show i1.val = prefillBwdCols block_kv.val head_dim.val value_dim.val true query_grads adds_query_grads
      unfold prefillBwdCols
      cases hadd : adds_query_grads
      · have hh := hheld.2 hadd
        simp only [Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte]
        split <;> omega
      · have hh := hheld.1 hadd
        simp only [Bool.true_eq_false, ↓reduceIte]
        split <;> omega
    · simp only [↓reduceIte]
      have hgt : 512 < head_dim.val + value_dim.val + max block_kv.val head_dim.val :=
        decide_eq_true_iff.mp hb.symm
      have hwider :
          (if head_dim ≥ value_dim then ok head_dim else ok value_dim) ⦃ w =>
            w.val = max head_dim.val value_dim.val ⦄ := by
        by_cases hge : head_dim ≥ value_dim
        · simp only [hge, ↓reduceIte, WP.spec_ok]
          have : value_dim.val ≤ head_dim.val := by scalar_tac
          omega
        · simp only [hge, ↓reduceIte, WP.spec_ok]
          have : head_dim.val < value_dim.val := by scalar_tac
          omega
      apply WP.spec_bind hwider
      intro wider hw
      simp only [lift, bind_ok]
      cases ha2 : U32.checked_add wider held with
      | none => simp only [WP.spec_ok]
      | some v2 =>
        have hv2 := attn_u32_checked_add_some ha2
        simp only [WP.spec_ok]
        show v2.val = prefillBwdCols block_kv.val head_dim.val value_dim.val true query_grads adds_query_grads
        unfold prefillBwdCols
        cases hadd : adds_query_grads
        · have hh := hheld.2 hadd
          simp only [Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte]
          split <;> omega
        · have hh := hheld.1 hadd
          simp only [Bool.true_eq_false, ↓reduceIte]
          split <;> omega

@[step]
private theorem walk_columns_spec (block_kv head_dim : Std.U32) :
    codegen.attention.plan.walk_columns block_kv head_dim ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.walk_columns
  simp only [lift, bind_ok]
  split <;> simp only [WP.spec_ok]

@[step]
private theorem derive_prefill_tmem_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd walks_keys one_tile : Bool)
    (local_q block_kv head_dim value_dim : Std.U32) (key_grads query_grads adds_query_grads : Bool)
    (p_cols stages max_tmem_columns : Std.U32) :
    codegen.attention.plan.derive_prefill_tmem family is_bwd walks_keys one_tile local_q block_kv head_dim value_dim key_grads
      query_grads adds_query_grads p_cols
      stages max_tmem_columns ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok c =>
        c.val ≤ max_tmem_columns.val ∧ c.val ≤ 512 ∧
        (family = .BlackwellTcgen05Tmem →
          32 ≤ c.val ∧
          (is_bwd = true → prefillBwdCols block_kv.val head_dim.val value_dim.val key_grads query_grads adds_query_grads ≤ c.val) ∧
          (is_bwd = false →
            prefillTmemNeed one_tile p_cols.val local_q.val block_kv.val value_dim.val stages.val ≤ c.val)) ⦄ := by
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
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases one_tile
      · -- Each softmax warpgroup holds the scores of the tiles it looks ahead and its output.
        simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨consumers, hc1, _, hc_eq⟩
        apply WP.spec_bind (blackwell_prefill_lookahead_spec consumers block_kv value_dim stages 512#u32 hc1)
        rintro lookahead ⟨_, _, hl_eq⟩
        simp only [lift, bind_ok]
        cases hm : U32.checked_mul block_kv lookahead with
        | none => simp only [WP.spec_ok]
        | some v =>
          have hv := attn_u32_checked_mul_some hm
          dsimp only
          cases ha : U32.checked_add v value_dim with
          | none => simp only [WP.spec_ok]
          | some v1 =>
            have hv1 := attn_u32_checked_add_some ha
            dsimp only
            cases hm1 : U32.checked_mul v1 consumers with
            | none => simp only [WP.spec_ok]
            | some v2 =>
              have hv2 := attn_u32_checked_mul_some hm1
              have h512 : (512#u32 : Std.U32).val = 512 := by decide
              have hneed : prefillTmemNeed false p_cols.val local_q.val block_kv.val value_dim.val stages.val = v2.val := by
                simp only [prefillTmemNeed, Bool.false_eq_true, ↓reduceIte]
                rw [hv2, hv1, hv, hl_eq, hc_eq, h512]
              dsimp only
              apply WP.spec_mono (hround v2)
              intro r hr; cases r with
              | Err _ => trivial
              | Ok c =>
                have hc32 := hr.2.1
                have hle := hr.2.2.2
                refine ⟨hr.1, hr.2.2.1, ?_⟩
                exact ⟨hc32, (fun h => by cases h), by omega⟩
      · -- One tile: each warpgroup's output lies over its scores past `P`.
        simp only [↓reduceIte]
        step as ⟨consumers, hc1, _, hc_eq⟩
        simp only [lift, bind_ok]
        cases ha : U32.checked_add p_cols value_dim with
        | none => simp only [WP.spec_ok]
        | some past_p =>
          have hpp := attn_u32_checked_add_some ha
          dsimp only
          have heach : (if block_kv >= past_p then ok block_kv else ok past_p) ⦃ e =>
              e.val = max block_kv.val past_p.val ⦄ := by
            by_cases hge : block_kv >= past_p
            · simp only [hge, ↓reduceIte, WP.spec_ok]
              have : past_p.val ≤ block_kv.val := by scalar_tac
              omega
            · simp only [hge, ↓reduceIte, WP.spec_ok]
              have : block_kv.val < past_p.val := by scalar_tac
              omega
          apply WP.spec_bind heach
          intro each heach_eq
          cases hm1 : U32.checked_mul each consumers with
          | none => simp only [WP.spec_ok]
          | some v2 =>
            have hv2 := attn_u32_checked_mul_some hm1
            have hneed : prefillTmemNeed true p_cols.val local_q.val block_kv.val value_dim.val stages.val = v2.val := by
              simp only [prefillTmemNeed, ↓reduceIte]
              rw [hv2, heach_eq, hpp, hc_eq]
            dsimp only
            apply WP.spec_mono (hround v2)
            intro r hr; cases r with
            | Err _ => trivial
            | Ok c =>
              have hc32 := hr.2.1
              have hle := hr.2.2.2
              refine ⟨hr.1, hr.2.2.1, ?_⟩
              exact ⟨hc32, (fun h => by cases h), by omega⟩
    · simp only [↓reduceIte]
      step as ⟨o, ho⟩
      cases o with
      | none => simp only [WP.spec_ok]
      | some p =>
        obtain ⟨columns, _⟩ := p
        dsimp only at ho
        -- A walk of the keys holds `dQ` beside the scores and `dP` (`walk_columns`), at least the columns above.
        step as ⟨ow⟩
        cases ow with
        | none => simp only [WP.spec_ok]
        | some walk =>
        dsimp only
        apply WP.spec_bind (Pₘ := fun (_ : U32) => True)
        · split <;> simp only [WP.spec_ok]
        intro floor _
        apply WP.spec_bind (Pₘ := fun (n : U32) => columns.val ≤ n.val)
        · split
          · rename_i hc; simp only [WP.spec_ok]; scalar_tac
          · simp only [WP.spec_ok]; exact Nat.le_refl _
        intro needed hneed
        apply WP.spec_mono (hround needed)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok c =>
          have hle := hr.2.2.2
          exact ⟨hr.1, hr.2.2.1, hr.2.1, by omega, fun h => by cases h⟩

/-- Whether heads pass the widest `widest` (`wide_heads`' test). -/
private theorem wide_heads_past (widest head_dim value_dim : Std.U32) :
    (if head_dim > widest then ok true else ok (decide (value_dim > widest))) ⦃ b =>
      b = true ↔ (widest.val < head_dim.val ∨ widest.val < value_dim.val) ⦄ := by
  by_cases hh : head_dim > widest
  · rw [ite_eq_left hh, WP.spec_ok]
    exact ⟨fun _ => Or.inl (by scalar_tac), fun _ => rfl⟩
  · rw [ite_eq_right hh, WP.spec_ok]
    have hn : ¬ widest.val < head_dim.val := by scalar_tac
    simp only [decide_eq_true_eq, hn, false_or]
    constructor <;> intro h <;> scalar_tac

/-- Whether a backward's heads in `dtype` are wider than its warps take whole (`wide_heads`, `wideLimit`). -/
@[step]
private theorem wide_heads_spec (dtype : codegen.ir.MmaDType) (head_dim value_dim : Std.U32) :
    codegen.attention.plan.wide_heads dtype head_dim value_dim ⦃ b =>
      b = true ↔ ((wideLimit dtype).val < head_dim.val ∨ (wideLimit dtype).val < value_dim.val) ⦄ := by
  unfold codegen.attention.plan.wide_heads
  cases dtype <;> simp only [bind_ok] <;> exact wide_heads_past _ head_dim value_dim

/-- Hopper backward's dedicated fp32 `dQ` TMA reduction buffer (`hopper_dq_buf_bytes`), as `hopperDqBufBytes` has it. -/
@[step]
private theorem hopper_dq_buf_bytes_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (walks_keys adds_dq split ordered : Bool) (local_q head_dim value_dim : Std.U32) :
    codegen.attention.plan.hopper_dq_buf_bytes family dtype walks_keys adds_dq split ordered
      local_q head_dim value_dim ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = hopperDqBufBytes family dtype walks_keys adds_dq split ordered
          local_q.val head_dim.val value_dim.val ⦄ := by
  unfold codegen.attention.plan.hopper_dq_buf_bytes
  cases family
  · simp [hopperDqBufBytes, bind_ok]
  · cases walks_keys
    · cases adds_dq
      · simp [hopperDqBufBytes, bind_ok]
      · cases split
        · cases ordered
          · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
            step as ⟨w, hw⟩
            cases w
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hnw : head_dim.val ≤ (wideLimit dtype).val ∧ value_dim.val ≤ (wideLimit dtype).val := by
                have h : ¬ ((wideLimit dtype).val < head_dim.val ∨ (wideLimit dtype).val < value_dim.val) := by
                  intro hc; exact Bool.false_ne_true (hw.mpr hc)
                omega
              have h0 : (0#u32 : U32).val = 0 := by decide
              by_cases hgt : head_dim > value_dim
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
                have hle_not : ¬ head_dim.val ≤ value_dim.val := by scalar_tac
                simp only [hopperDqBufBytes]
                split_ifs <;> omega
              · simp only [hgt, ↓reduceIte, lift, bind_ok]
                have hle : head_dim.val ≤ value_dim.val := by scalar_tac
                cases hm : U32.checked_mul local_q head_dim with
                | none => simp only [WP.spec_ok]
                | some elems =>
                  have helems := attn_u32_checked_mul_some hm
                  step as ⟨r, hr⟩
                  cases r with
                  | Err _ => trivial
                  | Ok b =>
                    simp [hopperDqBufBytes, hr, helems, hnw.1, hnw.2, hle]
            · simp only [↓reduceIte, WP.spec_ok]
              have h0 : (0#u32 : U32).val = 0 := by decide
              have hgt := hw.mp rfl
              simp only [hopperDqBufBytes]
              split_ifs <;> omega
          · simp [hopperDqBufBytes, bind_ok]
        · simp [hopperDqBufBytes, bind_ok]
    · simp [hopperDqBufBytes, bind_ok]
  · simp [hopperDqBufBytes, bind_ok]
  · simp [hopperDqBufBytes, bind_ok]

/-- Adding backward's trailing scratch (`add_bwd_tail_smem`): `base + bandBytes + hopperDqBufBytes`. -/
@[step]
private theorem add_bwd_tail_smem_spec
    (base : Std.U32) (cfg : codegen.attention.plan.PrefillTileConfig) (local_q : Std.U32) :
    codegen.attention.plan.add_bwd_tail_smem base cfg local_q ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        smem.val = base.val +
          bandBytes cfg.ordered_band cfg.walks_keys local_q.val cfg.block_kv.val +
          hopperDqBufBytes cfg.family cfg.dtype cfg.walks_keys cfg.adds_query_grads cfg.split_grads
            cfg.ordered_band local_q.val cfg.head_dim.val cfg.value_dim.val ⦄ := by
  unfold codegen.attention.plan.add_bwd_tail_smem
  step as ⟨rb, hrb⟩
  cases rb with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok bb =>
    simp only [attn_try_branch_ok, bind_ok, lift]
    cases hab : U32.checked_add base bb with
    | none => simp only [WP.spec_ok]
    | some wb =>
      have hwb := attn_u32_checked_add_some hab
      step as ⟨rd, hrd⟩
      cases rd with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok db =>
        simp only [attn_try_branch_ok, bind_ok]
        cases had : U32.checked_add wb db with
        | none => simp only [WP.spec_ok]
        | some smem =>
          have hsmem := attn_u32_checked_add_some had
          simp only [WP.spec_ok]
          omega

@[step]
private theorem warpgroups_hold_spec (is_hopper is_bwd wide : Bool) (rows : Std.U32) :
    codegen.attention.plan.warpgroups_hold is_hopper is_bwd wide rows ⦃ r =>
      r = true → (rows.val = 64 ∧ (is_bwd = true → wide = true → is_hopper = true)) ∨
        (rows.val = 128 ∧ is_hopper = true ∧ is_bwd = false) ∨
        (rows.val = 32 ∧ is_bwd = true ∧ is_hopper = false) ⦄ := by
  unfold codegen.attention.plan.warpgroups_hold
  by_cases h64 : rows = 64#u32
  · simp only [h64, ↓reduceIte]
    cases is_hopper <;> cases is_bwd <;> cases wide <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok] <;>
      decide
  · simp only [h64, ↓reduceIte]
    by_cases h128 : rows = 128#u32
    · simp only [h128, ↓reduceIte]
      cases is_hopper
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
      · simp only [↓reduceIte, WP.spec_ok]
        cases is_bwd
        · intro _; right; left; refine ⟨rfl, ?_, ?_⟩ <;> simp
        · intro h; exact absurd h (by decide)
    · simp only [h128, ↓reduceIte]
      by_cases h32 : rows = 32#u32
      · simp only [h32, ↓reduceIte]
        cases is_bwd
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
        · simp only [↓reduceIte, WP.spec_ok]
          cases is_hopper
          · intro _; right; right; refine ⟨rfl, ?_, ?_⟩ <;> simp
          · intro h; exact absurd h (by decide)
      · simp only [h32, ↓reduceIte, WP.spec_ok]; intro h; cases h

@[step]
private theorem blackwell_rows_hold_spec (rows : Std.U32) (is_bwd uses_cta_group_2 : Bool) :
    codegen.attention.plan.blackwell_rows_hold rows is_bwd uses_cta_group_2 ⦃ r =>
      r = true → rows.val = 64 ∨ rows.val = 128 ∨ (rows.val = 256 ∧ is_bwd = false) ⦄ := by
  unfold codegen.attention.plan.blackwell_rows_hold
  by_cases h128 : rows = 128#u32
  · simp only [h128, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr (Or.inl rfl)
  · simp only [h128, ↓reduceIte]
    cases uses_cta_group_2
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases h64 : rows = 64#u32
      · simp only [h64, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inl rfl
      · simp only [h64, ↓reduceIte]
        by_cases h256 : rows = 256#u32
        · simp only [h256, ↓reduceIte, WP.spec_ok]
          cases is_bwd
          · intro _; exact Or.inr (Or.inr ⟨rfl, rfl⟩)
          · intro h; exact absurd h (by decide)
        · simp only [h256, ↓reduceIte, WP.spec_ok]; intro h; cases h
    · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h

theorem valueParts_pos (is_bwd : Bool) (dv : Nat) : 0 < valueParts is_bwd dv := by
  unfold valueParts
  by_cases h : is_bwd = true ∨ dv ≤ 256
  · rw [ite_eq_left h]; omega
  · rw [ite_eq_right h]
    have h256 : 256 < dv := by
      rcases Nat.lt_or_ge 256 dv with h' | h'
      · exact h'
      · exact absurd (Or.inr h') h
    split <;> omega

@[step]
private theorem value_parts_spec (is_bwd : Bool) (value_dim : Std.U32) :
    codegen.attention.plan.value_parts is_bwd value_dim ⦃ p => p.val = valueParts is_bwd value_dim.val ⦄ := by
  unfold codegen.attention.plan.value_parts
  cases is_bwd
  · by_cases h : value_dim ≤ 256#u32
    · have h' : value_dim.val ≤ 256 := by scalar_tac
      simp [valueParts, h, h']
    · have h' : ¬ value_dim.val ≤ 256 := by scalar_tac
      simp only [Bool.false_eq_true, ↓reduceIte, h]
      step as ⟨b, hb⟩
      cases b
      · have hm : ¬ value_dim.val % 256 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨q, hq⟩
        step as ⟨p, hp⟩
        simp only [valueParts, Bool.false_eq_true, false_or, h', hm, ↓reduceIte]
        scalar_tac
      · have hm : value_dim.val % 256 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        simp only [↓reduceIte]
        step as ⟨q, hq⟩
        simp only [valueParts, Bool.false_eq_true, false_or, h', hm, ↓reduceIte]
        scalar_tac
  · simp [valueParts]

/-- A pair's part of the values whole swizzle atoms a CTA (`pair_value_cols`); one CTA's as it is. -/
@[step]
private theorem pair_value_cols_spec (dtype : codegen.ir.MmaDType) (part : Std.U32) (pair : Bool) :
    codegen.attention.plan.pair_value_cols dtype part pair ⦃ o => pair = false → o = some part ⦄ := by
  unfold codegen.attention.plan.pair_value_cols
  cases pair
  · simp
  · cases dtype <;> simp only [codegen.ir.MmaDType.element_bits, ↓reduceIte, bind_ok] <;> step as ⟨step_cols, _⟩ <;>
      exact WP.spec_mono (checked_align_up_spec _ _) (fun _ _ h => absurd h (by decide))

@[step]
private theorem value_part_spec (is_bwd : Bool) (value_dim : Std.U32) :
    codegen.attention.plan.value_part is_bwd value_dim ⦃ p => p.val = valuePart is_bwd value_dim.val ⦄ := by
  unfold codegen.attention.plan.value_part
  step as ⟨parts, hparts⟩
  by_cases h1 : parts = 1#u32
  · have h1' : valueParts is_bwd value_dim.val = 1 := by simp [← hparts, h1]
    simp [valuePart, h1, h1']
  · have h1v : parts.val ≠ 1 := by scalar_tac
    have h1' : valueParts is_bwd value_dim.val ≠ 1 := by rw [← hparts]; exact h1v
    have h2 : 2 ≤ parts.val := by
      have := valueParts_pos is_bwd value_dim.val
      omega
    have hq2 : value_dim.val / parts.val ≤ value_dim.val / 2 := by
      have hmul := Nat.div_mul_le_self value_dim.val parts.val
      have hmono := Nat.mul_le_mul (Nat.le_refl (value_dim.val / parts.val)) h2
      omega
    simp only [h1, ↓reduceIte]
    step as ⟨b, hb⟩
    apply WP.spec_bind (Pₘ := fun (s : Std.U32) =>
      s.val = (if value_dim.val % parts.val = 0 then value_dim.val / parts.val else value_dim.val / parts.val + 1) ∧
        s.val ≤ value_dim.val / 2 + 1)
    · cases b
      · have hm : ¬ value_dim.val % parts.val = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨q, hq⟩
        step as ⟨s, hs⟩
        simp only [hm, ↓reduceIte]
        constructor <;> scalar_tac
      · have hm : value_dim.val % parts.val = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        simp only [↓reduceIte]
        step as ⟨q, hq⟩
        simp only [hm, ↓reduceIte]
        constructor <;> scalar_tac
    intro share ⟨hs, hsb⟩
    unfold valuePart
    simp only [h1', ↓reduceIte]
    rw [← hparts, ← hs]
    step as ⟨b1, hb1⟩
    cases b1
    · have hm16 : ¬ share.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
      simp only [Bool.false_eq_true, ↓reduceIte, hm16]
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      step as ⟨r, hr⟩
      scalar_tac
    · have hm16 : share.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb1
      simp only [↓reduceIte, hm16, WP.spec_ok]

@[step]
private theorem values_share_keys_spec (is_bwd values_in_key : Bool)
    (staged cta_div block_kv pv_k part_bytes value_bytes : Std.U32) :
    codegen.attention.plan.values_share_keys is_bwd values_in_key staged cta_div block_kv pv_k part_bytes value_bytes ⦃ b =>
      b = valuesShareKeys is_bwd values_in_key staged.val cta_div.val block_kv.val pv_k.val part_bytes.val
        value_bytes.val ⦄ := by
  unfold codegen.attention.plan.values_share_keys
  cases is_bwd
  · cases values_in_key
    · simp [valuesShareKeys]
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hs : staged = 0#u32
      · rw [ite_eq_left hs]
        by_cases hc : cta_div = 1#u32
        · rw [ite_eq_left hc]
          by_cases hp : pv_k = block_kv
          · rw [ite_eq_left hp]
            have hs' : staged.val = 0 := by scalar_tac
            have hc' : cta_div.val = 1 := by scalar_tac
            have hp' : pv_k.val = block_kv.val := by rw [hp]
            step as ⟨b, hb⟩
            cases b
            · have hm : ¬ part_bytes.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
              simp [valuesShareKeys, hs', hc', hp', hm]
            · have hm : part_bytes.val % 128 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
              simp only [↓reduceIte]
              step as ⟨b1, hb1⟩
              have hv : (b1 = true) ↔ value_bytes.val % 128 = 0 := by rw [hb1]
              cases b1
              · have hvm : ¬ value_bytes.val % 128 = 0 := fun h => absurd (hv.mpr h) (by decide)
                simp [valuesShareKeys, hs', hc', hp', hm, hvm]
              · have hvm : value_bytes.val % 128 = 0 := hv.mp rfl
                simp [valuesShareKeys, hs', hc', hp', hm, hvm]
          · have hp' : pv_k.val ≠ block_kv.val := fun h => hp (by scalar_tac)
            rw [ite_eq_right hp]
            simp [valuesShareKeys, hp']
        · have hc' : cta_div.val ≠ 1 := by scalar_tac
          rw [ite_eq_right hc]
          simp [valuesShareKeys, hc']
      · have hs' : staged.val ≠ 0 := by scalar_tac
        rw [ite_eq_right hs]
        simp [valuesShareKeys, hs']
  · simp [valuesShareKeys]

/-- A thread's words of a Hopper forward's probabilities (`hopper_probability_words`): four a step of at least 8 keys,
and one step at least, at most `2^31`. -/
@[step]
private theorem hopper_probability_words_spec (dtype : codegen.ir.MmaDType) (block_kv : Std.U32) :
    codegen.attention.plan.hopper_probability_words dtype block_kv ⦃ w => 4 ≤ w.val ∧ w.val ≤ 2147483648 ⦄ := by
  unfold codegen.attention.plan.hopper_probability_words
  have hk : codegen.ir.MmaDType.wgmma_k dtype ⦃ k => 8 ≤ k.val ⦄ := by
    cases dtype <;> simp [codegen.ir.MmaDType.wgmma_k]
  apply WP.spec_bind hk
  intro k hk8
  step as ⟨steps, hsteps⟩
  split
  · simp only [WP.spec_ok]
    decide
  · rename_i hne
    have hne' : steps.val ≠ 0 := fun h => hne (by scalar_tac)
    have hs : steps.val ≤ 536870911 := by
      have hb : block_kv.val ≤ 4294967295 := by scalar_tac
      rw [hsteps]
      calc block_kv.val / k.val ≤ block_kv.val / 8 := Nat.div_le_div_left hk8 (by decide)
        _ ≤ 4294967295 / 8 := Nat.div_le_div_right hb
        _ = 536870911 := by decide
    step as ⟨w, hw⟩
    exact ⟨by omega, by omega⟩

/-- `probability_slot_bytes` never panics. -/
@[step]
private theorem probability_slot_bytes_spec (dtype : codegen.ir.MmaDType) (block_kv : Std.U32) :
    codegen.attention.plan.probability_slot_bytes dtype block_kv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.probability_slot_bytes
  step as ⟨w, _⟩
  simp only [lift, bind_ok]
  split
  · simp only [WP.spec_ok]
  · step as ⟨c, _⟩

/-- The consumer warpgroups of a Hopper forward that takes every part of its values (`hopper_value_warpgroups`): at least
one, and at most seven, which with the loader's are a CTA's 1024 threads. -/
@[step]
private theorem hopper_value_warpgroups_spec (hopper_forward shares : Bool) (dtype : codegen.ir.MmaDType)
    (block_q block_kv value_dim : Std.U32) :
    codegen.attention.plan.hopper_value_warpgroups hopper_forward shares dtype block_q block_kv value_dim ⦃ r =>
      match r with
      | some w => 1 ≤ w.val ∧ w.val ≤ 7
      | none => True ⦄ := by
  unfold codegen.attention.plan.hopper_value_warpgroups
  step as ⟨parts, hparts⟩
  step as ⟨rows, hrows⟩
  have hpos : 0 < parts.val := by rw [hparts]; exact valueParts_pos false value_dim.val
  split
  · split
    · split
      · simp only [WP.spec_ok]
      · split
        · simp only [WP.spec_ok]
        · rename_i hr0
          have hr0' : 0 < rows.val := by scalar_tac
          step as ⟨b, _⟩
          split
          · split
            · simp only [WP.spec_ok]
            · step as ⟨q, hq⟩
              split
              · simp only [WP.spec_ok]
              · have hrq : rows.val ≤ 7 / parts.val := by scalar_tac
                have hw7 : rows.val * parts.val ≤ 7 := (Nat.le_div_iff_mul_le hpos).mp hrq
                have hw1 : 1 ≤ rows.val * parts.val := Nat.mul_pos hr0' hpos
                step as ⟨warpgroups, hwg⟩
                rw [← hwg] at hw7 hw1
                step as ⟨total, _⟩
                apply WP.spec_bind (hopper_setmaxnreg_budgets_spec total 1#u32)
                rintro ⟨_, registers⟩ _
                step as ⟨vpart, _⟩
                step as ⟨half_part, _⟩
                apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
                · split <;> simp only [WP.spec_ok]
                intro outputs _
                step as ⟨tile_groups, _⟩
                apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
                · split <;> simp only [WP.spec_ok]
                intro score_groups _
                step as ⟨words, _⟩
                split
                · simp only [WP.spec_ok]
                · step as ⟨free, _⟩
                  step as ⟨quarter, _⟩
                  split
                  · simp only [WP.spec_ok]
                  · step as ⟨held, _⟩
                    step as ⟨left, _⟩
                    split
                    · simp only [WP.spec_ok]
                    · simp only [WP.spec_ok]
                      exact ⟨hw1, hw7⟩
          · simp only [WP.spec_ok]
    · simp only [WP.spec_ok]
  · simp only [WP.spec_ok]

/-- The shared memory with a Hopper forward's slots of probabilities (`with_probability_slots`): no less than its ring's. -/
@[step]
private theorem with_probability_slots_spec (ring : Std.U32) (vw : Option Std.U32) (dtype : codegen.ir.MmaDType)
    (local_q block_kv : Std.U32) :
    codegen.attention.plan.with_probability_slots ring vw dtype local_q block_kv ⦃ r =>
      match r with
      | .Ok v => ring.val ≤ v.val
      | .Err _ => True ⦄ := by
  unfold codegen.attention.plan.with_probability_slots
  cases vw with
  | none => simp [WP.spec_ok]
  | some w =>
    simp only []
    step as ⟨o⟩
    apply WP.spec_bind (Pₘ := fun (_ : Option Std.U32) => True)
    · split
      · simp only [WP.spec_ok]
      · step as ⟨i, _⟩
    intro slots _
    split
    · simp only [WP.spec_ok]
    · rename_i slots1
      simp only [lift, bind_ok]
      cases hadd : U32.checked_add ring slots1
      · simp only [WP.spec_ok]
      · rename_i bytes
        have hb := attn_u32_checked_add_some hadd
        simp only [WP.spec_ok]
        omega

/-- `forward_part_ctas` never panics. -/
@[step]
private theorem forward_part_ctas_spec (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (values_in_key : Bool) (staged block_q block_kv value_dim : Std.U32) :
    codegen.attention.plan.forward_part_ctas family dtype values_in_key staged block_q block_kv value_dim
      ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.forward_part_ctas
  step as ⟨parts, _⟩
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · cases family <;> simp only [WP.spec_ok]
  intro hopper _
  step as ⟨part, _⟩
  step as ⟨o, _⟩
  step as ⟨o1, _⟩
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · split
    · simp only [WP.spec_ok]
    · split
      · simp only [WP.spec_ok]
      · exact WP.spec_mono (values_share_keys_spec _ _ _ _ _ _ _ _) (fun _ _ => trivial)
  intro shares _
  step as ⟨o2, _⟩
  split <;> simp only [WP.spec_ok]

/-- `hopper_takes_parts` never panics. -/
@[step]
private theorem hopper_takes_parts_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.hopper_takes_parts req ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.hopper_takes_parts
  step as ⟨part_ctas⟩
  step as ⟨parts, _⟩

/-- The types of a warp MMA other than Blackwell's (`warp_mma_takes`): 16-bit, and TF32 off Hopper. -/
private theorem warp_mma_takes_spec (is_hopper : Bool) (dtype : codegen.ir.MmaDType) :
    codegen.attention.plan.warp_mma_takes is_hopper dtype ⦃ b =>
      b = true → dtype = .Bf16 ∨ dtype = .F16 ∨ (dtype = .Tf32 ∧ is_hopper = false) ⦄ := by
  unfold codegen.attention.plan.warp_mma_takes
  cases dtype <;> cases is_hopper <;> simp [WP.spec_ok]

@[step]
private theorem backward_kv_ok_spec (is_hopper wide : Bool) (local_q block_kv : Std.U32) :
    codegen.attention.plan.backward_kv_ok is_hopper wide local_q block_kv ⦃ b =>
      b = true → (is_hopper = true ∧ (block_kv.val = 64 ∨ (block_kv.val = 128 ∧ wide = false))) ∨
        (is_hopper = false ∧ block_kv.val = local_q.val) ⦄ := by
  unfold codegen.attention.plan.backward_kv_ok
  cases is_hopper
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    intro h
    have heq : block_kv = local_q := by simpa [decide_eq_true_eq] using h
    exact Or.inr ⟨trivial, by rw [heq]⟩
  · simp only [↓reduceIte]
    by_cases h64 : block_kv = 64#u32
    · simp only [h64, ↓reduceIte, WP.spec_ok]
      intro _; exact Or.inl ⟨trivial, Or.inl (by decide)⟩
    · simp only [h64, ↓reduceIte]
      by_cases h128 : block_kv = 128#u32
      · cases wide <;> simp only [h128, ↓reduceIte, WP.spec_ok, decide_eq_true_eq, Bool.false_eq_true, not_false_eq_true, not_true_eq_false]
        · intro _; exact Or.inl ⟨trivial, Or.inr ⟨by decide, trivial⟩⟩
        · intro h; exact absurd h (by decide)
      · simp only [h128, ↓reduceIte, WP.spec_ok]
        intro h; exact absurd h (by decide)

@[step]
private theorem hopper_bwd_consumers_spec (walks_keys wide : Bool) (block_kv : Std.U32) :
    codegen.attention.plan.hopper_bwd_consumers walks_keys wide block_kv ⦃ c =>
      1 ≤ c.val ∧ c.val ≤ 2 ⦄ := by
  unfold codegen.attention.plan.hopper_bwd_consumers
  cases wide <;> cases walks_keys <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · split <;> simp only [WP.spec_ok] <;> exact ⟨by decide, by decide⟩
  · exact ⟨by decide, by decide⟩
  · exact ⟨by decide, by decide⟩
  · exact ⟨by decide, by decide⟩

@[step]
private theorem validate_prefill_tiles_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (local_q block_kv head_dim value_dim : Std.U32) (uses_cta_group_2 : Bool) :
    codegen.attention.plan.validate_prefill_tiles family is_bwd dtype local_q block_kv head_dim value_dim
      uses_cta_group_2 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ => PrefillFamilyTilesOk family dtype is_bwd local_q.val block_kv.val head_dim.val value_dim.val ⦄ := by
  unfold codegen.attention.plan.validate_prefill_tiles
  -- The value head's checks, last in every branch: whole 16 columns, a part of them (`value_part`) at most 256.
  have hv :
      (if value_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
       else do
         let b ← core.num.U32.is_multiple_of value_dim 16#u32
         if b = true then do
           let i ← codegen.attention.plan.value_part is_bwd value_dim
           if i > 256#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
           else ok (core.result.Result.Ok ())
         else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => 16 ≤ value_dim.val ∧ valuePart is_bwd value_dim.val ≤ 256 ∧ value_dim.val % 16 = 0 ⦄ := by
    by_cases hv16 : value_dim < 16#u32
    · simp only [hv16, ↓reduceIte, WP.spec_ok]
    · simp only [hv16, ↓reduceIte]
      step as ⟨b, hb⟩
      cases b
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hv_mod : value_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb
        step as ⟨i, hi⟩
        by_cases hi256 : i > 256#u32
        · simp only [hi256, ↓reduceIte, WP.spec_ok]
        · simp only [hi256, ↓reduceIte, WP.spec_ok]
          exact ⟨by scalar_tac, by rw [← hi]; scalar_tac, hv_mod⟩
  -- Blackwell's query head checks, whole 16 columns and `tcgen05` K steps, then the value head's.
  have hbwK : ∀ (tc_k : U32),
      (if head_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
       else do
         let b4 ← core.num.U32.is_multiple_of head_dim 16#u32
         if b4 = true then do
           let b5 ← core.num.U32.is_multiple_of head_dim tc_k
           if b5 = true then
             if value_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
             else do
               let b ← core.num.U32.is_multiple_of value_dim 16#u32
               if b = true then do
                 let i ← codegen.attention.plan.value_part is_bwd value_dim
                 if i > 256#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
                 else ok (core.result.Result.Ok ())
               else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
           else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
         else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => 16 ≤ head_dim.val ∧ head_dim.val % 16 = 0 ∧
            16 ≤ value_dim.val ∧ valuePart is_bwd value_dim.val ≤ 256 ∧ value_dim.val % 16 = 0 ⦄ := by
    intro tc_k
    by_cases hd16 : head_dim < 16#u32
    · simp only [hd16, ↓reduceIte, WP.spec_ok]
    · simp only [hd16, ↓reduceIte]
      step as ⟨b4, hb4⟩
      cases b4
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hd_mod : head_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb4
        step as ⟨b5, _⟩
        cases b5
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          apply WP.spec_mono hv
          intro r hr; cases r with
          | Err _ => trivial
          | Ok _ => exact ⟨by scalar_tac, hd_mod, hr⟩
  -- A Blackwell backward's: heads at most 256 and values of whole `tcgen05` K steps first.
  have hbwB : ∀ (tc_k : U32),
      (if head_dim > 256#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
       else do
         let b3 ← core.num.U32.is_multiple_of value_dim tc_k
         if b3 = true then
           if head_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
           else do
             let b4 ← core.num.U32.is_multiple_of head_dim 16#u32
             if b4 = true then do
               let b5 ← core.num.U32.is_multiple_of head_dim tc_k
               if b5 = true then
                 if value_dim < 16#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
                 else do
                   let b ← core.num.U32.is_multiple_of value_dim 16#u32
                   if b = true then do
                     let i ← codegen.attention.plan.value_part is_bwd value_dim
                     if i > 256#u32 then ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
                     else ok (core.result.Result.Ok ())
                   else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
               else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
             else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
         else ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok _ => head_dim.val ≤ 256 ∧ 16 ≤ head_dim.val ∧ head_dim.val % 16 = 0 ∧
            16 ≤ value_dim.val ∧ valuePart is_bwd value_dim.val ≤ 256 ∧ value_dim.val % 16 = 0 ⦄ := by
    intro tc_k
    by_cases hd256 : head_dim > 256#u32
    · simp only [hd256, ↓reduceIte, WP.spec_ok]
    · simp only [hd256, ↓reduceIte]
      step as ⟨b3, _⟩
      cases b3
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_mono (hbwK tc_k)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok _ => exact ⟨by scalar_tac, hr⟩
  cases family with
  | BlackwellTcgen05Tmem =>
    simp only [bind_ok, ↓reduceIte]
    step as ⟨bfp4⟩
    cases bfp4
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have htf32 :
          (match dtype with
           | .Bf16 => ok false | .F16 => ok false | .Tf32 => ok true
           | .F8E4M3 => ok false | .F8E5M2 => ok false
           | .NvFp4 => ok false | .MxFp4 => ok false) ⦃ _ => True ⦄ := by
        cases dtype <;> simp
      apply WP.spec_bind htf32
      intro btf32 _
      cases btf32
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (blackwell_rows_hold_spec local_q is_bwd uses_cta_group_2)
        intro valid_q hvq
        cases valid_q
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          have hq_ok := hvq rfl
          step as ⟨tc_k, _⟩
          cases is_bwd
          · simp only [Bool.false_eq_true, ↓reduceIte]
            by_cases hkv16 : block_kv < 16#u32
            · simp only [hkv16, ↓reduceIte, WP.spec_ok]
            · simp only [hkv16, ↓reduceIte]
              step as ⟨b3, hb3⟩
              cases b3
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]
                have hkv_mod : block_kv.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb3
                by_cases hkv256 : block_kv > 256#u32
                · simp only [hkv256, ↓reduceIte, WP.spec_ok]
                · simp only [hkv256, ↓reduceIte]
                  apply WP.spec_mono (hbwK tc_k)
                  intro r hr; cases r with
                  | Err _ => trivial
                  | Ok _ =>
                    obtain ⟨hd16, hdm, hv16, hvp, hvm⟩ := hr
                    exact ⟨by scalar_tac, by scalar_tac, hkv_mod, hd16, fun h => absurd h (by decide), hdm, hv16, hvp,
                      hvm, fun _ => ⟨hq_ok, fun h => absurd h (by decide)⟩, fun h => absurd rfl h⟩
          · simp only [↓reduceIte]
            cases hkv64 : (block_kv != 64#u32)
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hkv_eq : block_kv.val = 64 := by
                have hne : ¬ (block_kv != 64#u32) = true := by simp [hkv64]
                simpa [bne_iff_ne] using hne
              apply WP.spec_mono (hbwB tc_k)
              intro r hr; cases r with
              | Err _ => trivial
              | Ok _ =>
                obtain ⟨hd256, hd16, hdm, hv16, hvp, hvm⟩ := hr
                exact ⟨by omega, by omega, by omega, hd16, fun _ => hd256, hdm, hv16, hvp, hvm,
                  fun _ => ⟨hq_ok, fun _ => Or.inl hkv_eq⟩, fun h => absurd rfl h⟩
            · simp only [↓reduceIte]
              cases hkv128 : (block_kv != 128#u32)
              · simp only [Bool.false_eq_true, ↓reduceIte]
                have hkv_eq : block_kv.val = 128 := by
                  have hne : ¬ (block_kv != 128#u32) = true := by simp [hkv128]
                  simpa [bne_iff_ne] using hne
                apply WP.spec_mono (hbwB tc_k)
                intro r hr; cases r with
                | Err _ => trivial
                | Ok _ =>
                  obtain ⟨hd256, hd16, hdm, hv16, hvp, hvm⟩ := hr
                  exact ⟨by omega, by omega, by omega, hd16, fun _ => hd256, hdm, hv16, hvp, hvm,
                    fun _ => ⟨hq_ok, fun _ => Or.inr hkv_eq⟩, fun h => absurd rfl h⟩
              · simp only [↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte, WP.spec_ok]
  | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_bind (warp_mma_takes_spec _ dtype)
    intro takes _
    cases takes
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · simp only [↓reduceIte]
      -- Heads wider than 128 hold 32 rows (`warpgroups_hold`).
      step as ⟨wide, hwide⟩
      cases uses_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (warpgroups_hold_spec _ is_bwd wide local_q)
        intro holds hholds
        cases holds
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          have hq_ok := hholds rfl
          cases is_bwd
          · simp only [Bool.false_eq_true, ↓reduceIte]
            by_cases hkv16 : block_kv < 16#u32
            · simp only [hkv16, ↓reduceIte, WP.spec_ok]
            · simp only [hkv16, ↓reduceIte]
              step as ⟨b2, hb2⟩
              cases b2
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]
                have hkv_mod : block_kv.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
                split
                · simp only [WP.spec_ok]
                · rename_i hkv_gt
                  by_cases hd16 : head_dim < 16#u32
                  · simp only [hd16, ↓reduceIte, WP.spec_ok]
                  · simp only [hd16, ↓reduceIte]
                    step as ⟨b3, hb3⟩
                    cases b3
                    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    · simp only [↓reduceIte]
                      have hd_mod : head_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb3
                      apply WP.spec_mono hv
                      intro r hr; cases r with
                      | Err _ => trivial
                      | Ok _ =>
                        obtain ⟨hv16, hvp, hvm⟩ := hr
                        refine ⟨by scalar_tac, by scalar_tac, hkv_mod, by scalar_tac, fun h => absurd h (by decide), hd_mod,
                          hv16, hvp, hvm, (fun h => nomatch h), fun _ => ⟨?_, (fun h => by cases h), ?_, (fun h => by cases h)⟩⟩
                        · rcases hq_ok with ⟨h, _⟩ | ⟨h, hh, hb⟩ | ⟨_, hb, _⟩
                          · exact Or.inl h
                          · first | exact absurd hh (by decide) | exact Or.inr (Or.inl ⟨h, rfl, hb⟩)
                          · exact absurd hb (by decide)
                        intro hnhop
                        first | (exact absurd rfl hnhop) | scalar_tac
          · simp only [↓reduceIte]
            apply WP.spec_bind (backward_kv_ok_spec _ wide local_q block_kv)
            intro kv_ok hkv_ok
            cases kv_ok
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              have hkv := hkv_ok rfl
              by_cases hd256 : head_dim > 256#u32
              · simp only [hd256, ↓reduceIte, WP.spec_ok]
              · simp only [hd256, ↓reduceIte]
                by_cases hd16 : head_dim < 16#u32
                · simp only [hd16, ↓reduceIte, WP.spec_ok]
                · simp only [hd16, ↓reduceIte]
                  step as ⟨b2, hb2⟩
                  cases b2
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [↓reduceIte]
                    have hd_mod : head_dim.val % 16 = 0 := by simpa [core.num.U32.is_multiple_of] using hb2
                    apply WP.spec_mono hv
                    intro r hr; cases r with
                    | Err _ => trivial
                    | Ok _ =>
                      obtain ⟨hv16, hvp, hvm⟩ := hr
                      rcases hq_ok with ⟨h, hnw⟩ | ⟨_, _, hb⟩ | ⟨h, _, hh⟩
                      · rcases hkv with ⟨hhop, h64 | ⟨h128, hnw0⟩⟩ | ⟨hnhop, hkv_eq⟩
                        · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inl (by omega), fun hnh => ?_, fun _ hw => ?_⟩⟩
                          · first | exact absurd rfl hnh | omega
                          · first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                        · have hle : head_dim.val ≤ (wideLimit dtype).val ∧ value_dim.val ≤ (wideLimit dtype).val := by
                            have hnot : ¬ ((wideLimit dtype).val < head_dim.val ∨ (wideLimit dtype).val < value_dim.val) := by
                              intro hor; exact absurd (hwide.mpr hor) (by simp [hnw0])
                            omega
                          refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inr ⟨?_, h128, hle.1, hle.2⟩, fun hnh => ?_, fun _ hw => ?_⟩⟩
                          · first | rfl | exact absurd hhop (by decide)
                          · first | exact absurd rfl hnh | exact absurd hhop (by decide)
                          · first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                        · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inl hkv_eq, fun _ => by omega, fun _ hw => ?_⟩⟩
                          first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                      · exact absurd hb (by decide)
                      · rcases hkv with ⟨hhop, _⟩ | ⟨_, hkv_eq⟩
                        · simp at hh hhop
                        · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inr (Or.inr ⟨h, rfl, ?_⟩), fun _ => Or.inl hkv_eq, fun _ => by omega,
                              fun _ _ => Or.inl h⟩⟩
                          intro hhop
                          simp at hh hhop
      · simp only [↓reduceIte, WP.spec_ok]

/-- Whether a backward CTA holds a third tile of probabilities (`ownsProbTile`). -/
private theorem owns_probability_tile_spec (family : codegen.legalize.NvidiaIsaFamily)
    (block_kv head_dim value_dim : Std.U32) (key_grads keeps : Bool) :
    codegen.attention.plan.owns_probability_tile family block_kv head_dim value_dim key_grads keeps ⦃ b =>
      b = ownsProbTile family block_kv.val head_dim.val value_dim.val key_grads keeps ⦄ := by
  unfold codegen.attention.plan.owns_probability_tile ownsProbTile
  cases family <;> cases keeps <;> cases key_grads <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  step as ⟨b, hb⟩
  rw [← hb]
  cases b <;> decide

@[step]
private theorem key_tile_sets_spec (family : codegen.legalize.NvidiaIsaFamily) (stages staged : Std.U32) :
    codegen.attention.plan.key_tile_sets family stages staged ⦃ n => n.val = keyTileSets family stages.val staged.val ⦄ := by
  unfold codegen.attention.plan.key_tile_sets
  by_cases h : staged > 0#u32
  · have h' : 0 < staged.val := by scalar_tac
    cases family <;> simp [keyTileSets, h, h']
  · have h' : ¬ 0 < staged.val := by scalar_tac
    cases family <;> simp [keyTileSets, h, h']

@[step]
private theorem code_areas_spec (family : codegen.legalize.NvidiaIsaFamily) (stages : Std.U32) :
    codegen.attention.plan.code_areas family stages ⦃ n => n.val = codeAreas family stages.val ⦄ := by
  unfold codegen.attention.plan.code_areas
  cases family <;> simp [codeAreas]

/-- A prefill forward's barriers a stage (`ring_barrier_bytes`): `ringBarrierBytes`. -/
@[step]
private theorem ring_barrier_bytes_spec (family : codegen.legalize.NvidiaIsaFamily) (local_dv staged stages : Std.U32) :
    codegen.attention.plan.ring_barrier_bytes family local_dv staged stages ⦃ b =>
      b.val = ringBarrierBytes family local_dv.val staged.val stages.val ⦄ := by
  unfold codegen.attention.plan.ring_barrier_bytes codegen.attention.plan.hopper_values_ring ringBarrierBytes
  cases family
  case HopperWgmmaTma =>
    by_cases h1 : local_dv > 0#u32
    · have h1' : 0 < local_dv.val := by scalar_tac
      by_cases h2 : staged = 0#u32
      · by_cases h3 : stages = 2#u32
        · simp [h1, h2, h3, h1', WP.spec_ok]
        · have h3' : ¬ stages.val = 2 := by scalar_tac
          simp [h1, h2, h3, h3', WP.spec_ok]
      · have h2' : ¬ staged.val = 0 := by scalar_tac
        simp [h1, h2, h2', WP.spec_ok]
    · have h1' : ¬ 0 < local_dv.val := by scalar_tac
      simp [h1, h1', WP.spec_ok]
  all_goals simp [WP.spec_ok]

@[step]
private theorem compute_prefill_smem_for_cfg_spec
    (cfg : codegen.attention.plan.PrefillTileConfig)
    (local_q local_kv local_dv pv_k : Std.U32)
    (hpvk : pv_k.val = prefillPvK cfg.family cfg.is_bwd cfg.dtype cfg.block_kv.val)
    (hd_eq : cfg.is_bwd = true → local_dv.val = cfg.value_dim.val) :
    codegen.attention.plan.compute_prefill_smem_for_cfg cfg local_q local_kv local_dv pv_k ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        prefillSmemBytesMin cfg.family cfg.is_bwd cfg.dtype cfg.split_grads
          local_q.val local_kv.val cfg.head_dim.val local_dv.val cfg.block_kv.val cfg.stages.val
          cfg.staged_key_bytes.val cfg.query_grads (ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities) cfg.walks_keys cfg.ordered_band ≤ smem.val ⦄ := by
  unfold codegen.attention.plan.compute_prefill_smem_for_cfg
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
            cases hm_v : U32.checked_mul pv_k local_dv with
            | none => simp only [WP.spec_ok]
            | some v3 =>
              have hv3 := attn_u32_checked_mul_some hm_v
              dsimp only
              step as ⟨o4, ho4⟩
              cases o4 with
              | none => simp only [WP.spec_ok]
              | some v4 =>
                rw [hv3, hpvk_f] at ho4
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
                                              tileBytesNat cfg.dtype (prefillPvK cfg.family false cfg.dtype cfg.block_kv.val * local_dv.val)) := by
                      rw [hv6_eq, hv5, ho2, ho4]
                    -- The sets of tiles, then each stage's area of the bytes its keys land in.
                    step as ⟨sets, hsets⟩
                    cases hm8 : U32.checked_mul v6 sets with
                    | none => simp only [WP.spec_ok]
                    | some v8 =>
                      have hv8 := attn_u32_checked_mul_some hm8
                      dsimp only
                      cases hm_st : U32.checked_mul local_kv cfg.staged_key_bytes with
                      | none => simp only [WP.spec_ok]
                      | some vs =>
                        have hvs := attn_u32_checked_mul_some hm_st
                        dsimp only
                        apply WP.spec_bind (checked_align_up_spec vs 1024#u32)
                        intro oa hoa
                        cases oa with
                        | none => simp only [WP.spec_ok]
                        | some va =>
                          obtain ⟨_, _, ha1, ha2, ha3⟩ := hoa
                          rw [h1024] at ha2 ha3
                          have hva : va.val = alignUp1024 vs.val := alignUp1024_eq_of_bounds ha1 ha2 ha3
                          dsimp only
                          step as ⟨areas, hareas⟩
                          cases hmt : U32.checked_mul va areas with
                          | none => simp only [WP.spec_ok]
                          | some vt =>
                            have hvt := attn_u32_checked_mul_some hmt
                            dsimp only
                            cases hak : U32.checked_add v8 vt with
                            | none => simp only [WP.spec_ok]
                            | some vk =>
                              have hvk := attn_u32_checked_add_some hak
                              dsimp only
                              have htiles :
                                  v8.val = keyTileSets cfg.family cfg.stages.val cfg.staged_key_bytes.val *
                                    alignUp1024 (tileBytesNat cfg.dtype (local_kv.val * cfg.head_dim.val) +
                                      tileBytesNat cfg.dtype (prefillPvK cfg.family false cfg.dtype cfg.block_kv.val * local_dv.val)) := by
                                rw [hv8, hkv_eq, hsets, Nat.mul_comm (alignUp1024 _)]
                              have hstaged :
                                  vt.val = codeAreas cfg.family cfg.stages.val * alignUp1024 (local_kv.val * cfg.staged_key_bytes.val) := by
                                rw [hvt, hva, hvs, hareas, Nat.mul_comm (alignUp1024 _)]
                              cases ha9 : U32.checked_add vk val with
                              | none => simp only [WP.spec_ok]
                              | some v9 =>
                                have hv9 := attn_u32_checked_add_some ha9
                                dsimp only
                                step as ⟨bars, hbars⟩
                                cases hpa : U32.checked_add bars 4#u32 with
                                | none => simp only [WP.spec_ok]
                                | some per =>
                                have hper := attn_u32_checked_add_some hpa
                                have h4 : (4#u32 : U32).val = 4 := by decide
                                rw [h4] at hper
                                dsimp only
                                cases hm11 : U32.checked_mul cfg.stages per with
                                | none => simp only [WP.spec_ok]
                                | some v11 =>
                                  have hv11 := attn_u32_checked_mul_some hm11
                                  rw [hper, hbars] at hv11
                                  dsimp only
                                  cases ha12 : U32.checked_add v11 256#u32 with
                                  | none => simp only [WP.spec_ok]
                                  | some v12 =>
                                    have hv12 := attn_u32_checked_add_some ha12
                                    have h256 : (256#u32 : U32).val = 256 := by decide
                                    rw [h256] at hv12
                                    dsimp only
                                    apply WP.spec_bind (checked_align_up_spec v12 1024#u32)
                                    intro o13 ho13
                                    cases o13 with
                                    | none => simp only [WP.spec_ok]
                                    | some v13 =>
                                      obtain ⟨_, _, h13a, h13b, h13c⟩ := ho13
                                      rw [h1024] at h13b h13c
                                      have hv13_eq : v13.val =
                                          alignUp1024 (cfg.stages.val * (ringBarrierBytes cfg.family local_dv.val
                                            cfg.staged_key_bytes.val cfg.stages.val + 4) + 256) := by
                                        rw [← hv11, ← hv12]
                                        exact alignUp1024_eq_of_bounds h13a h13b h13c
                                      dsimp only
                                      cases ha14 : U32.checked_add v9 v13 with
                                      | none => simp only [WP.spec_ok]
                                      | some v14 =>
                                        have hv14 := attn_u32_checked_add_some ha14
                                        simp only [WP.spec_ok]
                                        unfold prefillSmemBytesMin
                                        dsimp only
                                        simp only [Bool.false_eq_true, ↓reduceIte]
                                        omega
      · simp only [↓reduceIte]
        rw [hd_eq hisbwd]
        have hpvk_eq : pv_k.val = cfg.block_kv.val := by
          rw [hisbwd] at hpvk
          cases hfc : cfg.family <;> simp [prefillPvK, hfc] at hpvk <;> exact hpvk
        -- Each step a checked product, sum or aligned tile, as the extraction takes them.
        have h2 : (2#u32 : U32).val = 2 := by decide
        have h1024 : (1024#u32 : U32).val = 1024 := by decide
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
            cases hm2 : U32.checked_mul cfg.block_kv cfg.value_dim with
            | none => simp only [WP.spec_ok]
            | some v2 =>
              have hv2 := attn_u32_checked_mul_some hm2
              dsimp only
              step as ⟨r2, hr2⟩
              cases r2 with
              | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
              | Ok val2 =>
                simp only [attn_try_branch_ok, bind_ok]
                rw [hv2] at hr2
                cases hm3 : U32.checked_mul local_q pv_k with
                | none => simp only [WP.spec_ok]
                | some v3 =>
                  have hv3 := attn_u32_checked_mul_some hm3
                  dsimp only
                  step as ⟨r3, hr3⟩
                  cases r3 with
                  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                  | Ok val3 =>
                    simp only [attn_try_branch_ok, bind_ok]
                    rw [hv3, hpvk_eq] at hr3
                    cases ha4 : U32.checked_add val1 val2 with
                    | none => simp only [WP.spec_ok]
                    | some v4 =>
                      have hv4 := attn_u32_checked_add_some ha4
                      dsimp only
                      cases hm5 : U32.checked_mul local_q cfg.value_dim with
                      | none => simp only [WP.spec_ok]
                      | some v5 =>
                        have hv5 := attn_u32_checked_mul_some hm5
                        dsimp only
                        -- `dO`'s tile of its own words (`grad_dtype`).
                        step as ⟨md, hmd⟩
                        step as ⟨r4, hr4⟩
                        cases r4 with
                        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                        | Ok val4 =>
                          simp only [attn_try_branch_ok, bind_ok]
                          rw [hv5, hmd] at hr4
                          cases ha6 : U32.checked_add val val4 with
                          | none => simp only [WP.spec_ok]
                          | some v6 =>
                            have hv6 := attn_u32_checked_add_some ha6
                            dsimp only
                            -- The tiles the CTA holds and those each stage of its ring holds (`walks_keys`).
                            apply WP.spec_bind (Pₘ := fun (n : U32) =>
                              (cfg.walks_keys = true → n.val = v6.val) ∧ (cfg.walks_keys = false → n.val = v4.val))
                            · split
                              · rename_i hw
                                rw [WP.spec_ok]
                                exact ⟨fun _ => rfl, fun h' => by rw [hw] at h'; cases h'⟩
                              · rename_i hw
                                rw [WP.spec_ok]
                                exact ⟨fun h' => absurd h' hw, fun _ => rfl⟩
                            intro held hheld
                            apply WP.spec_bind (Pₘ := fun (n : U32) =>
                              (cfg.walks_keys = true → n.val = v4.val) ∧ (cfg.walks_keys = false → n.val = v6.val))
                            · split
                              · rename_i hw
                                rw [WP.spec_ok]
                                exact ⟨fun _ => rfl, fun h' => by rw [hw] at h'; cases h'⟩
                              · rename_i hw
                                rw [WP.spec_ok]
                                exact ⟨fun h' => absurd h' hw, fun _ => rfl⟩
                            intro staged hstaged
                            cases hm7 : U32.checked_mul staged cfg.stages with
                            | none => simp only [WP.spec_ok]
                            | some v7 =>
                              have hv7 := attn_u32_checked_mul_some hm7
                              dsimp only
                              -- `dS` alone where the CTA walks the keys; `P` and `dS` where it makes the queries' gradient.
                              apply WP.spec_bind (Pₘ := fun (n : U32) =>
                                (cfg.walks_keys = true → n.val = 1) ∧
                                  (cfg.walks_keys = false → n.val = if cfg.query_grads = true then 2 else 0))
                              · split
                                · rename_i hw
                                  simp only [WP.spec_ok]
                                  exact ⟨fun _ => by decide, fun h' => by rw [hw] at h'; cases h'⟩
                                · rename_i hw
                                  split
                                  · simp only [WP.spec_ok]
                                    exact ⟨fun h' => absurd h' hw, fun _ => by decide⟩
                                  · simp only [WP.spec_ok]
                                    exact ⟨fun h' => absurd h' hw, fun _ => by decide⟩
                              intro pn hpn
                              cases hm8 : U32.checked_mul val3 pn with
                              | none => simp only [WP.spec_ok]
                              | some v8 =>
                                have hv8 := attn_u32_checked_mul_some hm8
                                dsimp only
                                -- The header: the barriers, 16 bytes a stage, the spans' reach and the skipped tiles' words.
                                cases hmb : U32.checked_mul cfg.stages 16#u32 with
                                | none => simp only [WP.spec_ok]
                                | some vb =>
                                have hvb := attn_u32_checked_mul_some hmb
                                have h16 : (16#u32 : U32).val = 16 := by decide
                                rw [h16] at hvb
                                dsimp only
                                cases hab : U32.checked_add vb 288#u32 with
                                | none => simp only [WP.spec_ok]
                                | some vh =>
                                have hvh := attn_u32_checked_add_some hab
                                have h288 : (288#u32 : U32).val = 288 := by decide
                                rw [h288] at hvh
                                dsimp only
                                apply WP.spec_bind (checked_align_up_spec vh 1024#u32)
                                intro oh hoh
                                cases oh with
                                | none => simp only [WP.spec_ok]
                                | some hdr =>
                                obtain ⟨_, _, hha, hhb, hhc⟩ := hoh
                                rw [h1024] at hhb hhc
                                have hhdr : hdr.val = alignUp1024 (cfg.stages.val * 16 + 288) := by
                                  rw [← hvb, ← hvh]
                                  exact alignUp1024_eq_of_bounds hha hhb hhc
                                dsimp only
                                cases ha9 : U32.checked_add hdr held with
                                | none => simp only [WP.spec_ok]
                                | some v9 =>
                                  have hv9 := attn_u32_checked_add_some ha9
                                  rw [hhdr] at hv9
                                  dsimp only
                                  cases ha10 : U32.checked_add v9 v7 with
                                  | none => simp only [WP.spec_ok]
                                  | some v10 =>
                                    have hv10 := attn_u32_checked_add_some ha10
                                    dsimp only
                                    cases ha11 : U32.checked_add v10 v8 with
                                    | none => simp only [WP.spec_ok]
                                    | some v11 =>
                                      have hv11 := attn_u32_checked_add_some ha11
                                      rw [hr3] at hv8
                                      dsimp only
                                      -- A walk of the keys' fp32 tile of `dQ` past the header (`query_grads_pitch`).
                                      have h4 : (4#u32 : U32).val = 4 := by decide
                                      have h32 : (32#u32 : U32).val = 32 := by decide
                                      cases hmw : U32.checked_mul cfg.head_dim 4#u32 with
                                      | none => simp only [WP.spec_ok]
                                      | some vw =>
                                      have hvw := attn_u32_checked_mul_some hmw
                                      rw [h4] at hvw
                                      dsimp only
                                      cases hap : U32.checked_add vw 32#u32 with
                                      | none => simp only [WP.spec_ok]
                                      | some vp =>
                                      have hvp := attn_u32_checked_add_some hap
                                      rw [h32, hvw] at hvp
                                      dsimp only
                                      cases hmt : U32.checked_mul local_q vp with
                                      | none => simp only [WP.spec_ok]
                                      | some vt =>
                                      have hvt := attn_u32_checked_mul_some hmt
                                      rw [hvp] at hvt
                                      dsimp only
                                      cases har : U32.checked_add hdr vt with
                                      | none => simp only [WP.spec_ok]
                                      | some vr =>
                                      have hvr := attn_u32_checked_add_some har
                                      rw [hhdr, hvt] at hvr
                                      dsimp only
                                      apply WP.spec_bind (Pₘ := fun (n : U32) =>
                                        (cfg.walks_keys = true → n.val = vr.val) ∧ (cfg.walks_keys = false → n.val = 0))
                                      · split
                                        · rename_i hw
                                          rw [WP.spec_ok]
                                          exact ⟨fun _ => rfl, fun h' => by rw [hw] at h'; cases h'⟩
                                        · rename_i hw
                                          rw [WP.spec_ok]
                                          exact ⟨fun h' => absurd h' hw, fun _ => rfl⟩
                                      intro fl hfl
                                      apply WP.spec_bind (Pₘ := fun (n : U32) => v11.val ≤ n.val ∧ fl.val ≤ n.val)
                                      · split
                                        · rename_i hc
                                          have hlt := (UScalar.lt_equiv _ _).mp hc
                                          rw [WP.spec_ok]
                                          exact ⟨Nat.le_of_lt hlt, Nat.le_refl _⟩
                                        · rename_i hc
                                          have hge : fl.val ≤ v11.val :=
                                            Nat.le_of_not_lt (fun h => hc ((UScalar.lt_equiv _ _).mpr h))
                                          rw [WP.spec_ok]
                                          exact ⟨Nat.le_refl _, hge⟩
                                      intro s3 hs3
                                      -- A third tile of probabilities, where the CTA holds one, then trailing scratch.
                                      apply WP.spec_bind (owns_probability_tile_spec cfg.family cfg.block_kv cfg.head_dim
                                        cfg.value_dim cfg.key_grads cfg.keeps_probabilities)
                                      intro owns howns
                                      rw [← howns]
                                      have hfinish : ∀ (s4 : U32),
                                          (s3.val + (if owns = true then val3.val else 0) ≤ s4.val) →
                                          codegen.attention.plan.add_bwd_tail_smem s4 cfg local_q ⦃ r =>
                                            match r with
                                            | .Err _ => True
                                            | .Ok smem =>
                                              prefillSmemBytesMin cfg.family true cfg.dtype cfg.split_grads
                                                local_q.val local_kv.val cfg.head_dim.val cfg.value_dim.val cfg.block_kv.val cfg.stages.val
                                                cfg.staged_key_bytes.val cfg.query_grads owns
                                                cfg.walks_keys cfg.ordered_band ≤ smem.val ⦄ := by
                                        intro s4 hs4
                                        step as ⟨rt, hrt⟩
                                        cases rt with
                                        | Err _ => trivial
                                        | Ok smem =>
                                          unfold prefillSmemBytesMin
                                          dsimp only
                                          cases hwk : cfg.walks_keys
                                          · have hh := hheld.2 hwk
                                            have hs := hstaged.2 hwk
                                            have hp := hpn.2 hwk
                                            rw [hv4, hr1, hr2] at hh
                                            rw [hs, hv6, hr, hr4, Nat.mul_comm _ cfg.stages.val] at hv7
                                            rw [hp] at hv8
                                            rw [hwk] at hrt
                                            simp only [Bool.false_eq_true, ite_false]
                                            split_ifs at hv8 hs4 ⊢ <;> omega
                                          · have hh := hheld.1 hwk
                                            have hs := hstaged.1 hwk
                                            have hp := hpn.1 hwk
                                            have hf := hfl.1 hwk
                                            rw [hv6, hr, hr4] at hh
                                            rw [hs, hv4, hr1, hr2, Nat.mul_comm _ cfg.stages.val] at hv7
                                            rw [hp] at hv8
                                            simp only [ite_true]
                                            rw [Nat.max_le]
                                            split_ifs at hs4 ⊢ <;> constructor <;> omega
                                      cases owns
                                      · simp only [Bool.false_eq_true, ↓reduceIte]
                                        exact hfinish s3 (by simp)
                                      · simp only [↓reduceIte]
                                        cases ha12 : U32.checked_add s3 val3 with
                                        | none => simp only [WP.spec_ok]
                                        | some v12 =>
                                          have hv12 := attn_u32_checked_add_some ha12
                                          exact hfinish v12 (by simp [hv12])

@[step]
private theorem derive_prefill_resources_spec
    (cfg : codegen.attention.plan.PrefillTileConfig)
    (hdiv1 : cfg.cta_div = 1#u32) :
    codegen.attention.plan.derive_prefill_resources cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        prefillSmemBytesMin cfg.family cfg.is_bwd cfg.dtype cfg.split_grads
          cfg.block_q.val cfg.block_kv.val cfg.head_dim.val
          (prefillLocalDv cfg.family cfg.is_bwd cfg.values_in_key cfg.dtype cfg.staged_key_bytes.val cfg.block_kv.val
            cfg.value_dim.val) cfg.block_kv.val cfg.stages.val
          cfg.staged_key_bytes.val cfg.query_grads (ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities) cfg.walks_keys cfg.ordered_band ≤ res.smem_bytes.val ∧
        128 ≤ res.threads_per_block.val ∧ res.threads_per_block.val ≤ 1024 ∧
        res.tmem_columns.val ≤ 512 ∧
        (cfg.family = .BlackwellTcgen05Tmem →
          32 ≤ res.tmem_columns.val ∧
          (cfg.is_bwd = true →
            prefillBwdCols cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.query_grads cfg.adds_query_grads ≤
              res.tmem_columns.val) ∧
          (cfg.is_bwd = false →
            prefillTmemNeed cfg.one_tile (prefillPCols cfg.dtype cfg.block_kv.val) cfg.block_q.val cfg.block_kv.val
              (valuePart false cfg.value_dim.val) cfg.stages.val ≤ res.tmem_columns.val)) ⦄ := by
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
        step as ⟨b3, _⟩
        cases b3
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        simp only [↓reduceIte]
        have hdiv_val : cfg.cta_div.val = 1 := by rw [hdiv1]; rfl
        step as ⟨local_q, hlq⟩
        step as ⟨local_kv, hlkv⟩
        step as ⟨part, hpart⟩
        -- One CTA a tile: its part of the values as it is (`pair_value_cols`).
        step as ⟨opart, hopart⟩
        rw [hopart (by simp [hdiv1])]
        simp only
        have hlq_eq : local_q.val = cfg.block_q.val := by rw [hlq, hdiv_val, Nat.div_one]
        have hlkv_eq : local_kv.val = cfg.block_kv.val := by rw [hlkv, hdiv_val, Nat.div_one]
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
          -- The value columns each stage holds: none where a forward reads them from its keys' tile, else its part.
          have hpvk' : pv_k.val = prefillPvK cfg.family cfg.is_bwd cfg.dtype cfg.block_kv.val := by
            rw [← hnif]; exact hpvk
          step as ⟨o, ho⟩
          cases o
          · simp only [WP.spec_ok]
          rename_i tpb
          dsimp only at ho ⊢
          step as ⟨o1, ho1⟩
          cases o1
          · simp only [WP.spec_ok]
          rename_i tvb
          dsimp only at ho1 ⊢
          step as ⟨shares, hshares⟩
          have hldv : (if shares = true then ok 0#u32 else part / cfg.cta_div) ⦃ d =>
              d.val = prefillLocalDv cfg.family cfg.is_bwd cfg.values_in_key cfg.dtype cfg.staged_key_bytes.val
                cfg.block_kv.val cfg.value_dim.val ∧ (cfg.is_bwd = true → d.val = cfg.value_dim.val) ⦄ := by
            have hsh : shares = valuesShareKeys cfg.is_bwd cfg.values_in_key cfg.staged_key_bytes.val 1 cfg.block_kv.val
                (prefillPvK cfg.family cfg.is_bwd cfg.dtype cfg.block_kv.val)
                (tileBytesNat cfg.dtype (valuePart cfg.is_bwd cfg.value_dim.val)) (tileBytesNat cfg.dtype cfg.value_dim.val) := by
              rw [hshares, hdiv_val, hpvk', ho, ho1, hpart]
            have hbwd_no : cfg.is_bwd = true → shares = false := by
              intro hb; rw [hsh, hb]; simp [valuesShareKeys]
            unfold prefillLocalDv
            rw [← hsh]
            cases shares
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨d, hd⟩
              rw [hd, hdiv_val, Nat.div_one, hpart]
              exact ⟨rfl, fun hb => by rw [hb, valuePart_bwd]⟩
            · simp only [↓reduceIte, WP.spec_ok]
              exact ⟨by decide, fun hb => absurd (hbwd_no hb) (by decide)⟩
          apply WP.spec_bind hldv
          rintro local_dv ⟨hld, hld_bwd⟩
          apply WP.spec_bind
            (compute_prefill_smem_for_cfg_spec { cfg with family := nif } local_q local_kv local_dv pv_k hpvk hld_bwd)
          intro r1 hr1
          cases r1 with
          | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok ring =>
            simp only [attn_try_branch_ok, bind_ok]
            dsimp only at hr1
            rw [hnif, hlq_eq, hlkv_eq, hld] at hr1
            -- A Hopper forward that takes every part of its values has its slots of probabilities past the ring.
            apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
            · split <;> simp only [WP.spec_ok]
            intro b4 _
            step as ⟨vw, hvw⟩
            step as ⟨r3, hr3⟩
            cases r3
            case Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
            rename_i smem
            simp only [attn_try_branch_ok, bind_ok]
            dsimp only at hr3
            replace hr1 := le_trans hr1 hr3
            have hbits : codegen.ir.MmaDType.element_bits cfg.dtype ⦃ b => b.val = mmaElemBits cfg.dtype ⦄ := by
              generalize cfg.dtype = dt
              cases dt <;> simp [codegen.ir.MmaDType.element_bits, mmaElemBits]
            apply WP.spec_bind hbits
            intro bits hbits_eq
            simp only [lift, bind_ok]
            cases hpm : U32.checked_mul pv_k bits
            · simp only [WP.spec_ok]
            rename_i pb
            have hpb := attn_u32_checked_mul_some hpm
            dsimp only
            step as ⟨p_cols, hp_cols⟩
            have hpc : cfg.family = .BlackwellTcgen05Tmem → cfg.is_bwd = false →
                p_cols.val = prefillPCols cfg.dtype cfg.block_kv.val := by
              intro hbw hfw
              unfold prefillPCols
              rw [hp_cols, hpb, hbits_eq, hpvk, hnif, hbw, hfw]
            step as ⟨r2, hr2⟩
            cases r2 with
            | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
            | Ok tmem =>
              simp only [attn_try_branch_ok, bind_ok]
              rw [hnif, hlq_eq, hpart] at hr2
              have htm : cfg.family = .BlackwellTcgen05Tmem →
                  32 ≤ tmem.val ∧
                  (cfg.is_bwd = true →
                    prefillBwdCols cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.query_grads
                      cfg.adds_query_grads ≤ tmem.val) ∧
                  (cfg.is_bwd = false →
                    prefillTmemNeed cfg.one_tile (prefillPCols cfg.dtype cfg.block_kv.val) cfg.block_q.val
                      cfg.block_kv.val (valuePart false cfg.value_dim.val) cfg.stages.val ≤ tmem.val) := by
                intro hbw
                obtain ⟨h32c, hb, hf⟩ := hr2.2.2 hbw
                refine ⟨h32c, fun hbt => ?_, fun hfw => ?_⟩
                · have hcols := hb hbt
                  rwa [hbt, valuePart_bwd] at hcols
                · rw [← hpc hbw hfw]
                  have hneed := hf hfw
                  rwa [hfw] at hneed
              -- Every family's thread count lies in `128..=1024`: a backward's 128, or 256 with two or four column groups, and a
              -- Hopper forward's warpgroups beside its loader, at most seven.
              step as ⟨wide, _⟩
              split
              · cases is_hopper
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  split_ifs <;> simp only [WP.spec_ok] <;> exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
                · simp only [↓reduceIte]
                  step as ⟨cons, hcons1, hcons2⟩
                  step as ⟨wgs, hwgs⟩
                  step as ⟨t, ht⟩
                  exact ⟨hr1, by clear * - ht hwgs hcons1 hcons2; scalar_tac, by clear * - ht hwgs hcons1 hcons2; scalar_tac, hr2.2.1, htm⟩
              · cases is_hopper
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  cases is_blackwell_dc
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
                  · simp only [↓reduceIte]
                    step as ⟨consumers, _⟩
                    split
                    · simp only [WP.spec_ok]
                      exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
                    · simp only [WP.spec_ok]
                      exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
                · simp only [↓reduceIte]
                  cases vw with
                  | none =>
                    simp only
                    split
                    · simp only [WP.spec_ok]
                      exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
                    · simp only [WP.spec_ok]
                      exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
                  | some w =>
                    obtain ⟨hw1, hw7⟩ := hvw
                    step as ⟨i, hi⟩
                    step as ⟨t, ht⟩
                    exact ⟨hr1, by clear * - ht hi hw1; scalar_tac, by clear * - ht hi hw7; scalar_tac, hr2.2.1, htm⟩

@[step]
private theorem walks_one_key_tile_spec (is_bwd : Bool) (mask : codegen.attention.AttentionMask)
    (block_q block_kv : Std.U32) :
    codegen.attention.plan.walks_one_key_tile is_bwd mask block_q block_kv ⦃ b =>
      b = walksOneTile is_bwd mask block_q.val block_kv.val ⦄ := by
  unfold codegen.attention.plan.walks_one_key_tile walksOneTile
  have h01 : (0#u32 : Std.U32) ≠ 1#u32 := by decide
  cases mask with
  | Full => cases is_bwd <;> simp [WP.spec_ok, h01]
  | Causal => cases is_bwd <;> simp [WP.spec_ok, h01]
  | SlidingWindow w =>
    cases is_bwd
    · by_cases h1 : w = 1#u32
      · simp [h1, WP.spec_ok, core.num.U32.is_multiple_of, UScalar.is_multiple_of]
      · have hv : w.val ≠ 1 := fun h => h1 (by scalar_tac)
        simp [h1, hv, WP.spec_ok]
    · simp [WP.spec_ok]

/-- A delta call from the output takes its own kernel's resources (`output_delta_resources`): the header and its two
tiles, 128 threads, and on Blackwell `dP`'s columns, a power of two from 32 that its rows fill. -/
@[step]
private theorem output_delta_resources_spec (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (block_q block_kv value_dim : Std.U32) (split : Bool) :
    codegen.attention.plan.output_delta_resources family dtype block_q block_kv value_dim split ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => outputDeltaSmem family dtype split block_q.val block_kv.val value_dim.val ≤ res.smem_bytes.val ∧
          res.threads_per_block.val = 128 ∧ res.tmem_columns.val ≤ 512 ∧
          (family = .BlackwellTcgen05Tmem →
            32 ≤ res.tmem_columns.val ∧ (min block_kv.val block_q.val ≤ 512 → min block_kv.val block_q.val ≤ res.tmem_columns.val)) ⦄ := by
  unfold codegen.attention.plan.output_delta_resources
  apply WP.spec_bind (Pₘ := fun (rows : U32) => rows.val = min block_kv.val block_q.val)
  · split
    · rename_i h; simp only [WP.spec_ok]; have : block_kv.val < block_q.val := by scalar_tac
      omega
    · rename_i h; simp only [WP.spec_ok]; have : ¬ block_kv.val < block_q.val := by scalar_tac
      omega
  intro rows hrows
  simp only [lift, bind_ok]
  cases hm : U32.checked_mul block_q value_dim with
  | none => simp only [WP.spec_ok]
  | some v =>
    have hv := attn_u32_checked_mul_some hm
    dsimp only
    step as ⟨r0, hr0⟩
    cases r0 with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok t0 =>
      simp only [attn_try_branch_ok, bind_ok]
      cases hm1 : U32.checked_mul rows value_dim with
      | none => simp only [WP.spec_ok]
      | some v1 =>
        have hv1 := attn_u32_checked_mul_some hm1
        dsimp only
        step as ⟨r1, hr1⟩
        cases r1 with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok t1 =>
          simp only [attn_try_branch_ok, bind_ok]
          cases ha : U32.checked_add t0 t1 with
          | none => simp only [WP.spec_ok]
          | some v2 =>
            have hv2 := attn_u32_checked_add_some ha
            dsimp only
            cases ha1 : U32.checked_add v2 1024#u32 with
            | none => simp only [WP.spec_ok]
            | some v3 =>
              have hv3 := attn_u32_checked_add_some ha1
              have h1024 : (1024#u32 : U32).val = 1024 := by decide
              rw [h1024] at hv3
              have hsm : outputDeltaSmem family dtype split block_q.val block_kv.val value_dim.val ≤ v3.val := by
                unfold outputDeltaSmem
                rw [← hrows, hv3, hv2, hr0, hr1, hv, hv1]
                omega
              dsimp only
              cases family
              case BlackwellTcgen05Tmem =>
                simp only [bind_ok, ↓reduceIte]
                split_ifs with h32 h64 h128 h256
                · simp only [WP.spec_ok]
                  exact ⟨hsm, by decide, by decide, fun _ => ⟨by decide, fun _ => by rw [← hrows]; scalar_tac⟩⟩
                · simp only [WP.spec_ok]
                  exact ⟨hsm, by decide, by decide, fun _ => ⟨by decide, fun _ => by rw [← hrows]; scalar_tac⟩⟩
                · simp only [WP.spec_ok]
                  exact ⟨hsm, by decide, by decide, fun _ => ⟨by decide, fun _ => by rw [← hrows]; scalar_tac⟩⟩
                · simp only [WP.spec_ok]
                  exact ⟨hsm, by decide, by decide, fun _ => ⟨by decide, fun _ => by rw [← hrows]; scalar_tac⟩⟩
                · simp only [WP.spec_ok]
                  exact ⟨hsm, by decide, by decide, fun _ => ⟨by decide, fun hle => by rw [← hrows] at hle; scalar_tac⟩⟩
              all_goals
                simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                exact ⟨hsm, by decide, by decide, fun h => nomatch h⟩

/-- Whether a backward makes at least one gradient (`makes_gradients`), as `makesGradients` has it. -/
@[step]
private theorem makes_gradients_spec (makes : codegen.attention.plan.BackwardMakes) :
    codegen.attention.plan.makes_gradients makes ⦃ b => b = makesGradients makes ⦄ := by
  unfold codegen.attention.plan.makes_gradients makesGradients
  rcases makes with ⟨k, q, bg, _, _, _⟩
  cases k <;> cases q <;> cases bg <;> simp

/-- Whether a call is a delta of the output alone (`delta_of_output`), as `deltaOfOutput` has it. -/
@[step]
private theorem delta_of_output_spec (is_bwd : Bool) (makes : codegen.attention.plan.BackwardMakes) :
    codegen.attention.plan.delta_of_output is_bwd makes ⦃ b => b = deltaOfOutput is_bwd makes ⦄ := by
  unfold codegen.attention.plan.delta_of_output deltaOfOutput
  cases is_bwd
  · simp [WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨mg, hmg⟩
    cases mg <;> rw [← hmg] <;> simp [WP.spec_ok]

/-- Whether a backward is the query-stationary pass (`backward_walks_keys`), as `backwardWalksKeys` has it. -/
@[step]
private theorem backward_walks_keys_spec (is_bwd : Bool) (makes : codegen.attention.plan.BackwardMakes) :
    codegen.attention.plan.backward_walks_keys is_bwd makes ⦃ b => b = backwardWalksKeys is_bwd makes ⦄ := by
  unfold codegen.attention.plan.backward_walks_keys backwardWalksKeys
  rcases makes with ⟨k, q, _, d, a, _⟩
  cases is_bwd <;> cases k <;> cases q <;> cases a <;> cases d <;> simp

/-- A delta call of either form takes 16-bit operands or fp32's, none of 8 bits (`makes_take`, `deltas_take`). -/
@[step]
private theorem makes_take_spec (is_bwd : Bool) (makes : codegen.attention.plan.BackwardMakes)
    (dtype : codegen.ir.MmaDType) :
    codegen.attention.plan.makes_take is_bwd makes dtype ⦃ b =>
      b = true → is_bwd = true → makesGradients makes = false → mmaElemBits dtype ≠ 8 ⦄ := by
  unfold codegen.attention.plan.makes_take codegen.attention.plan.deltas_take
  cases is_bwd
  · simp [WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨mg, hmg⟩
    cases mg
    · rw [← hmg]; cases dtype <;> simp [codegen.ir.MmaDType.element_bits, mmaElemBits, WP.spec_ok]
    · rw [← hmg]; simp [WP.spec_ok]

@[step]
private theorem try_prefill_candidate_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (mask : codegen.attention.AttentionMask)
    (block_q block_kv head_dim value_dim stages : Std.U32) (keeps : Bool) (staged : Std.U32) (values_in_key : Bool)
    (makes : codegen.attention.plan.BackwardMakes) (split : Bool) :
    codegen.attention.plan.try_prefill_candidate facts is_bwd dtype mask block_q block_kv head_dim value_dim stages
      keeps staged values_in_key makes split ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => PrefillCandOk facts is_bwd dtype mask keeps staged.val values_in_key makes split block_q block_kv head_dim value_dim stages res ⦄ := by
  unfold codegen.attention.plan.try_prefill_candidate
  step as ⟨rv, hrv⟩
  cases rv with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    -- The checks every candidate's resources pass, then the contract of what they bound.
    have hchecks : ∀ (res : codegen.attention.plan.PrefillResources),
        (if deltaOfOutput is_bwd makes then outputDeltaSmem facts.family dtype split block_q.val block_kv.val value_dim.val ≤ res.smem_bytes.val
         else
          prefillSmemBytesMin facts.family is_bwd dtype split block_q.val block_kv.val head_dim.val
            (prefillLocalDv facts.family is_bwd values_in_key dtype staged.val block_kv.val value_dim.val) block_kv.val
            stages.val staged.val (!is_bwd || makesGradients makes)
            (ownsProbTile facts.family block_kv.val head_dim.val value_dim.val (!is_bwd || makes.key_grads) keeps)
            (backwardWalksKeys is_bwd makes) (is_bwd && makes.ordered_band) ≤ res.smem_bytes.val) →
        128 ≤ res.threads_per_block.val → res.threads_per_block.val ≤ 1024 → res.tmem_columns.val ≤ 512 →
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ res.tmem_columns.val ∧
          (is_bwd = true →
            if deltaOfOutput is_bwd makes then min block_kv.val block_q.val ≤ res.tmem_columns.val
            else prefillBwdCols block_kv.val head_dim.val value_dim.val makes.key_grads
              (makesGradients makes) makes.adds_query_grads ≤
        res.tmem_columns.val) ∧
          (is_bwd = false →
            prefillTmemNeed (walksOneTile is_bwd mask block_q.val block_kv.val) (prefillPCols dtype block_kv.val) block_q.val
              block_kv.val (valuePart false value_dim.val) stages.val ≤ res.tmem_columns.val)) →
        (if res.smem_bytes > facts.max_smem_bytes then
            ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
          else if res.tmem_columns > facts.max_tmem_columns then
            ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TmemBudgetExceeded)
          else if res.threads_per_block > facts.max_threads_per_block then
            ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Ok res)) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok res => PrefillCandOk facts is_bwd dtype mask keeps staged.val values_in_key makes split block_q block_kv head_dim value_dim stages res ⦄ := by
      intro res hsm h128 h1024 h512 hbw
      by_cases hsmx : res.smem_bytes > facts.max_smem_bytes
      · simp only [hsmx, ↓reduceIte, WP.spec_ok]
      · simp only [hsmx, ↓reduceIte]
        by_cases htmx : res.tmem_columns > facts.max_tmem_columns
        · simp only [htmx, ↓reduceIte, WP.spec_ok]
        · simp only [htmx, ↓reduceIte]
          by_cases htpx : res.threads_per_block > facts.max_threads_per_block
          · simp only [htpx, ↓reduceIte, WP.spec_ok]
          · simp only [htpx, ↓reduceIte, WP.spec_ok, PrefillCandOk]
            exact ⟨hrv, hsm, by scalar_tac, h128, h1024, by scalar_tac, by scalar_tac, h512, hbw⟩
    have hbkv : block_kv.val ≤ 256 := hrv.2.1
    step as ⟨b, hb⟩
    cases b
    · -- A forward's every gradient, unread, or what a backward walk makes: the tiles of its own walk.
      cases is_bwd
      · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
        step as ⟨one_tile, hone⟩
        step as ⟨wk, hwk⟩
        have hwk0 : wk = false := by simpa [backwardWalksKeys] using hwk
        subst hwk0
        apply WP.spec_bind
          (derive_prefill_resources_spec
            { family := facts.family, is_bwd := false, dtype, block_q, block_kv, head_dim, value_dim, stages, cta_div := 1#u32,
              one_tile, walks_keys := false, key_grads := true, query_grads := true, adds_query_grads := false,
              keeps_probabilities := keeps, staged_key_bytes := staged, values_in_key, split_grads := split,
              ordered_band := false } rfl)
        intro rr hrr
        cases rr with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok res =>
          simp only [attn_try_branch_ok, bind_ok]
          apply hchecks res (by simpa [deltaOfOutput, backwardWalksKeys] using hrr.1) hrr.2.1 hrr.2.2.1 hrr.2.2.2.1
          intro hbw
          obtain ⟨h32, _, hf⟩ := hrr.2.2.2.2 hbw
          exact ⟨h32, fun h => absurd h (by decide), fun _ => hone ▸ hf rfl⟩
      · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
        step as ⟨one_tile, hone⟩
        step as ⟨wk, hwk⟩
        step as ⟨mg, hmg⟩
        subst hmg
        apply WP.spec_bind
          (derive_prefill_resources_spec
            { family := facts.family, is_bwd := true, dtype, block_q, block_kv, head_dim, value_dim, stages, cta_div := 1#u32,
              one_tile, walks_keys := wk, key_grads := makes.key_grads,
              query_grads := makesGradients makes,
              adds_query_grads := makes.adds_query_grads, keeps_probabilities := keeps, staged_key_bytes := staged,
              values_in_key, split_grads := split, ordered_band := makes.ordered_band } rfl)
        intro rr hrr
        cases rr with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok res =>
          simp only [attn_try_branch_ok, bind_ok]
          apply hchecks res (by rw [← hb, ← hwk]; simpa using hrr.1) hrr.2.1 hrr.2.2.1 hrr.2.2.2.1
          intro hbw
          obtain ⟨h32, hbc, _⟩ := hrr.2.2.2.2 hbw
          exact ⟨h32, fun _ => by rw [← hb]; simpa using hbc rfl, fun h => absurd h (by decide)⟩
    · -- A delta of the output alone: its own kernel's resources.
      have hbwd : is_bwd = true := by
        cases is_bwd
        · simp [deltaOfOutput] at hb
        · rfl
      subst hbwd
      simp only [↓reduceIte]
      apply WP.spec_bind (output_delta_resources_spec facts.family dtype block_q block_kv value_dim split)
      intro rr hrr
      cases rr with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok res =>
        simp only [attn_try_branch_ok, bind_ok]
        obtain ⟨hsm, hthr, h512, hbw⟩ := hrr
        apply hchecks res (by rw [← hb]; simpa using hsm) (by omega) (by omega) h512
        intro hb'
        obtain ⟨h32, hmin⟩ := hbw hb'
        exact ⟨h32, fun _ => by rw [← hb]; simpa using hmin (by omega), fun h => absurd h (by decide)⟩

@[step]
private theorem pick_prefill_kv_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (block_q stages : Std.U32) :
    codegen.attention.plan.pick_prefill_kv req facts is_bwd block_q stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads block_q p.1 req.head_dim req.value_dim stages p.2 ⦄ := by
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
    · -- Backward: Hopper/Blackwell try 128 keys then 64; `mma.sync` tries square then 64.
      simp only [↓reduceIte]
      have hfam :
          (match facts.family with
           | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, block_q)
           | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, 128#u32)
           | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, 128#u32)
           | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, block_q)) ⦃ q =>
            q.1 = facts.family ⦄ := by
        cases facts.family <;> simp [WP.spec_ok]
      apply attn_spec_bind_prod2 hfam
      intro nif first_kv hnif
      dsimp only at hnif
      have hfeq : ({ facts with family := nif } : codegen.legalize.NvidiaTargetFacts) = facts := by
        cases facts; cases hnif; rfl
      rw [hfeq]
      step as ⟨r, hr⟩
      cases r with
      | Ok res => simp only [WP.spec_ok]; exact hr
      | Err _ =>
        by_cases h64 : first_kv = 64#u32
        · simp only [h64, ↓reduceIte, WP.spec_ok]
        · simp only [h64, ↓reduceIte]
          step as ⟨r1, hr1⟩
          cases r1 with
          | Ok res => simp only [WP.spec_ok]; exact hr1
          | Err _ => simp only [WP.spec_ok]

/-- `hopper_rows_hold_values` never panics. -/
@[step]
private theorem hopper_rows_hold_values_spec (block_q value_dim : Std.U32) :
    codegen.attention.plan.hopper_rows_hold_values block_q value_dim ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.hopper_rows_hold_values
  split
  · simp only [WP.spec_ok]
  · step as ⟨part, _⟩

@[step]
private theorem pick_prefill_rows_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (rows stages : Std.U32) :
    codegen.attention.plan.pick_prefill_rows req facts rows stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => PrefillCandOk facts false req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads t.1 t.2.1 req.head_dim req.value_dim stages t.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill_rows
  step as ⟨r, hr⟩
  cases r with
  | Ok p =>
    rcases p with ⟨bkv, res⟩
    change ok (core.result.Result.Ok (rows, bkv, res)) ⦃ _ ⦄
    rw [WP.spec_ok]; exact hr
  | Err _ =>
    step as ⟨r1, hr1⟩
    cases r1 with
    | Ok p =>
      rcases p with ⟨bkv, res⟩
      change ok (core.result.Result.Ok (64#u32, bkv, res)) ⦃ _ ⦄
      rw [WP.spec_ok]; exact hr1
    | Err _ => simp only [WP.spec_ok]

@[step]
private theorem pick_prefill_for_stages_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) (rows stages : Std.U32)
    (hfwd : rows.val = 0 → is_bwd = false) :
    codegen.attention.plan.pick_prefill_for_stages req facts is_bwd rows stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads t.1 t.2.1 req.head_dim req.value_dim stages t.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill_for_stages
  by_cases hrows : rows > 0#u32
  · simp only [hrows, ↓reduceIte]
    step as ⟨r, hr⟩
    cases r with
    | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok p =>
      rcases p with ⟨bkv, res⟩
      simp only [attn_try_branch_ok, bind_ok]
      change ok (core.result.Result.Ok (rows, bkv, res)) ⦃ _ ⦄
      rw [WP.spec_ok]; exact hr
  · simp only [hrows, ↓reduceIte]
    -- No rows asked for: a forward, its tile as the family has it.
    have hb : is_bwd = false := hfwd (by scalar_tac)
    subst hb
    -- The tile of 64 rows, the one every family has.
    have h64 :
        (do
          let r ← codegen.attention.plan.pick_prefill_kv req facts false 64#u32 stages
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
          | .Ok t => PrefillCandOk facts false req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads t.1 t.2.1 req.head_dim req.value_dim stages t.2.2 ⦄ := by
      step as ⟨r, hr⟩
      cases r with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok p =>
        rcases p with ⟨bkv, res⟩
        simp only [attn_try_branch_ok, bind_ok]
        change ok (core.result.Result.Ok (64#u32, bkv, res)) ⦃ _ ⦄
        rw [WP.spec_ok]; exact hr
    cases hfc : facts.family
    · exact h64
    · -- 64 rows where the CTA takes every part of the values (`hopper_takes_parts`) or two warpgroups' registers would
      -- not hold its part of them (`hopper_rows_hold_values`), else 128.
      dsimp only
      step as ⟨takes⟩
      step as ⟨holds⟩
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · split_ifs <;> simp only [WP.spec_ok]
      intro r64 _
      exact pick_prefill_rows_spec req facts r64 stages
    · -- Two warpgroups of 128 rows where they fit, else the rows the Hopper and older tiles have.
      dsimp only
      step as ⟨r, hr⟩
      cases r with
      | Ok p =>
        rcases p with ⟨bkv, res⟩
        change ok (core.result.Result.Ok (256#u32, bkv, res)) ⦃ _ ⦄
        rw [WP.spec_ok]; exact hr
      | Err _ =>
        step as ⟨r1, hr1⟩
        cases r1 with
        | Ok t => simp only [WP.spec_ok]; exact hr1
        | Err _ => simp only [WP.spec_ok]
    · exact h64

@[step]
private theorem check_prefill_caps_spec
    (req : codegen.attention.plan.AttentionPlanRequest) (is_bwd : Bool) :
    codegen.attention.plan.check_prefill_caps req is_bwd ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
        req.page_size.val = 0 ∧
        (is_bwd = true → makesGradients req.makes = false → mmaElemBits req.dtype ≠ 8) ∧
        (walksKeys is_bwd req.makes = false →
          req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.num_q_heads.val * valueParts is_bwd req.value_dim.val ≤ 65535 ∧
            req.seq_q.val ≤ 2147483647) ∧
        (walksKeys is_bwd req.makes = true →
          req.batch.val * req.num_kv_heads.val ≤ 65535 ∧ req.seq_kv.val ≤ 2147483647) ⦄ := by
  unfold codegen.attention.plan.check_prefill_caps
  have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  have hx : codegen.attention.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_X]
  by_cases hpg : req.page_size > 0#u32
  · simp only [hpg, ↓reduceIte, WP.spec_ok]
  · simp only [hpg, ↓reduceIte]
    have hpg0 : req.page_size.val = 0 := by scalar_tac
    by_cases hsp : req.requested_splits > 1#u32
    · simp only [hsp, ↓reduceIte, WP.spec_ok]
    · simp only [hsp, ↓reduceIte]
      -- A delta call of either form takes the 16-bit passes; a delta of the output runs on a forward's grid.
      step as ⟨bt, hbt⟩
      cases bt
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp only [↓reduceIte]
      have hdt := hbt rfl
      apply WP.spec_bind (Pₘ := fun (w : Bool) => w = walksKeys is_bwd req.makes)
      · cases is_bwd
        · simp [walksKeys]
        · simp only [↓reduceIte]
          step as ⟨b1, hb1⟩
          cases b1
          · simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨b2, hb2⟩
            simp only [walksKeys, ← hb1, ← hb2]
            cases b2 <;> decide
          · simp only [↓reduceIte, WP.spec_ok, walksKeys, ← hb1, Bool.not_true, Bool.and_false, Bool.false_and]
      intro walks hwalks
      have hgy :
          (if walks = true then ok req.num_kv_heads else ok req.num_q_heads) ⦃ h =>
            h = (if walks = true then req.num_kv_heads else req.num_q_heads) ⦄ := by
        cases walks <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      apply WP.spec_bind hgy
      intro grid_y_heads hgy_eq
      simp only [lift, bind_ok]
      have hfit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 grid_y_heads).val ≤ U64.max := by
        have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
        have h2 : (UScalar.cast .U64 grid_y_heads).val ≤ U32.max := by scalar_tac
        rw [U32.max_eq, U64.max_eq] at *
        have := Nat.mul_le_mul h1 h2; omega
      step as ⟨heads_rows, hheads_rows⟩
      -- `[BH, S, D]`'s rows are the batch rows' heads; `[B, S, H, D]` takes its heads to the third axis, beside a
      -- forward's parts of the value head.
      step as ⟨parts, hparts⟩
      have hfit2 : (UScalar.cast .U64 grid_y_heads).val * (UScalar.cast .U64 parts).val ≤ U64.max := by
        have h1 : (UScalar.cast .U64 grid_y_heads).val ≤ U32.max := by scalar_tac
        have h2 : (UScalar.cast .U64 parts).val ≤ U32.max := by scalar_tac
        rw [U32.max_eq, U64.max_eq] at *
        have := Nat.mul_le_mul h1 h2; omega
      step as ⟨heads_parts, hheads_parts⟩
      have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
      have h2 : (UScalar.cast .U64 grid_y_heads).val = grid_y_heads.val := by scalar_tac
      have hp : (UScalar.cast .U64 parts).val = parts.val := by scalar_tac
      have h3 : (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val = codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
      by_cases hgt : heads_rows > UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ
      · simp only [hgt, ↓reduceIte, WP.spec_ok]
      · simp only [hgt, ↓reduceIte]
        by_cases hgt2 : heads_parts > UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ
        · simp only [hgt2, ↓reduceIte, WP.spec_ok]
        · simp only [hgt2, ↓reduceIte]
          have hgy_le : req.batch.val * grid_y_heads.val ≤ 65535 := by
            have hle : heads_rows.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
            rw [hheads_rows, h1, h2] at hle
            omega
          have hgp_le : grid_y_heads.val * parts.val ≤ 65535 := by
            have hle : heads_parts.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
            rw [hheads_parts, h2, hp] at hle
            omega
          have hseq :
              (if walks = true then ok req.seq_kv else ok req.seq_q) ⦃ s =>
                s = (if walks = true then req.seq_kv else req.seq_q) ⦄ := by
            cases walks <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          apply WP.spec_bind hseq
          intro seq_axis hseq_eq
          by_cases hsgt : seq_axis > codegen.attention.plan.CUDA_MAX_GRID_X
          · simp only [hsgt, ↓reduceIte, WP.spec_ok]
          · simp only [hsgt, ↓reduceIte, WP.spec_ok]
            have hs_le : seq_axis.val ≤ 2147483647 := by
              have : seq_axis.val ≤ codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
              omega
            refine ⟨hpg0, hdt, ?_, ?_⟩
            · intro hf
              rw [← hwalks] at hf
              rw [hf] at hgy_eq hseq_eq
              simp only [Bool.false_eq_true, ↓reduceIte] at hgy_eq hseq_eq
              rw [hgy_eq] at hgy_le; rw [hgy_eq, hparts] at hgp_le; rw [hseq_eq] at hs_le
              exact ⟨hgy_le, hgp_le, hs_le⟩
            · intro ht
              rw [← hwalks] at ht
              rw [ht] at hgy_eq hseq_eq
              simp only [↓reduceIte] at hgy_eq hseq_eq
              rw [hgy_eq] at hgy_le; rw [hseq_eq] at hs_le
              exact ⟨hgy_le, hs_le⟩

@[step]
private theorem decode_default_block_kv_spec (page_size : Std.U32) (prefer_64 : Bool) :
    codegen.attention.plan.decode_default_block_kv page_size prefer_64 ⦃ b => b.val > 0 ⦄ := by
  unfold codegen.attention.plan.decode_default_block_kv
  by_cases hpg : page_size > 0#u32
  · simp only [hpg, ↓reduceIte]
    by_cases h64 : page_size <= 64#u32
    · simp only [h64, ↓reduceIte, WP.spec_ok]; scalar_tac
    · simp only [h64, ↓reduceIte]
      have htail :
          (do
            let b ← core.num.U32.is_multiple_of page_size 32#u32
            if b = true then ok 32#u32
            else do
              let b1 ← core.num.U32.is_multiple_of page_size 16#u32
              if b1 = true then ok 16#u32
              else do
                let b2 ← core.num.U32.is_multiple_of page_size 8#u32
                if b2 = true then ok 8#u32
                else do
                  let b3 ← core.num.U32.is_multiple_of page_size 4#u32
                  if b3 = true then ok 4#u32
                  else do
                    let b4 ← core.num.U32.is_multiple_of page_size 2#u32
                    if b4 = true then ok 2#u32
                    else ok 1#u32) ⦃ b => b.val > 0 ⦄ := by
        step as ⟨b, _⟩; cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨b1, _⟩; cases b1
          · simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨b2, _⟩; cases b2
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨b3, _⟩; cases b3
              · simp only [Bool.false_eq_true, ↓reduceIte]
                step as ⟨b4, _⟩; cases b4 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide
              · simp only [↓reduceIte, WP.spec_ok]; decide
            · simp only [↓reduceIte, WP.spec_ok]; decide
          · simp only [↓reduceIte, WP.spec_ok]; decide
        · simp only [↓reduceIte, WP.spec_ok]; decide
      cases prefer_64
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail
      · simp only [↓reduceIte]
        step as ⟨b, _⟩; cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact htail
        · simp only [↓reduceIte, WP.spec_ok]; decide
  · simp only [hpg, ↓reduceIte]
    cases prefer_64 <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> decide

@[step]
private theorem overlapped_stages_spec (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool) :
    codegen.attention.plan.overlapped_stages family is_bwd ⦃ s => 1 ≤ s.val ∧ s.val ≤ 3 ⦄ := by
  unfold codegen.attention.plan.overlapped_stages
  cases family <;> cases is_bwd <;> simp

@[step]
private theorem qsa_tc_valid_block_q_spec
    (is_blackwell_dc is_bwd : Bool) (block_q : Std.U32) :
    codegen.attention.plan.qsa_tc_valid_block_q is_blackwell_dc is_bwd block_q ⦃ b =>
      b = true → block_q.val = 64 ∨ (is_blackwell_dc = true ∧ is_bwd = false ∧ block_q.val = 128) ⦄ := by
  unfold codegen.attention.plan.qsa_tc_valid_block_q
  split
  · simp only [WP.spec_ok]; intro _; left; decide
  · cases is_blackwell_dc <;> cases is_bwd <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;> intro h
    · cases h
    · cases h
    · exact Or.inr ⟨trivial, trivial, by decide⟩
    · simp at h
  · simp only [WP.spec_ok]; intro h; cases h

@[step]
private theorem qsa_tc_valid_block_kv_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool) (block_kv : Std.U32) :
    codegen.attention.plan.qsa_tc_valid_block_kv family is_bwd block_kv ⦃ b =>
      b = true →
        (block_kv.val = 16 ∨ block_kv.val = 32 ∨ block_kv.val = 64) ∧
        (is_bwd = true → (family = .BlackwellTcgen05Tmem ∨ family = .HopperWgmmaTma) → block_kv.val = 64) ⦄ := by
  unfold codegen.attention.plan.qsa_tc_valid_block_kv
  split
  · simp only [WP.spec_ok]; intro _; exact ⟨Or.inr (Or.inr (by decide)), fun _ _ => by decide⟩
  · cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro _; exact ⟨Or.inl (by decide), fun h => by cases h⟩
    · cases family <;> simp only [↓reduceIte, bind_ok, WP.spec_ok] <;> intro h
      · exact ⟨Or.inl (by decide), fun _ hf => by rcases hf with hf | hf <;> cases hf⟩
      · cases h
      · cases h
      · exact ⟨Or.inl (by decide), fun _ hf => by rcases hf with hf | hf <;> cases hf⟩
  · cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro _; exact ⟨Or.inr (Or.inl (by decide)), fun h => by cases h⟩
    · cases family <;> simp only [↓reduceIte, bind_ok, WP.spec_ok] <;> intro h
      · exact ⟨Or.inr (Or.inl (by decide)), fun _ hf => by rcases hf with hf | hf <;> cases hf⟩
      · cases h
      · cases h
      · exact ⟨Or.inr (Or.inl (by decide)), fun _ hf => by rcases hf with hf | hf <;> cases hf⟩
  · simp only [WP.spec_ok]; intro h; cases h

@[step]
private theorem qsa_tc_doc_bytes_spec
    (has_doc_ids : Bool) (block_q block_kv stages : Std.U32) :
    codegen.attention.plan.qsa_tc_doc_bytes has_doc_ids block_q block_kv stages ⦃ o =>
      match o with
      | none => True
      | some d => d.val = (if has_doc_ids = true then alignUp1024 ((block_q.val + block_kv.val * stages.val) * 4) else 0) ⦄ := by
  unfold codegen.attention.plan.qsa_tc_doc_bytes
  cases has_doc_ids
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    simp
  · simp only [↓reduceIte, lift, bind_ok]
    cases hm : U32.checked_mul block_kv stages with
    | none => simp only [bind_ok, WP.spec_ok]
    | some m =>
      have hmv := attn_u32_checked_mul_some hm
      simp only [bind_ok]
      cases ha : U32.checked_add block_q m with
      | none => simp only [WP.spec_ok]
      | some i =>
        have hiv := attn_u32_checked_add_some ha
        simp only []
        cases hb : U32.checked_mul i 4#u32 with
        | none => simp only [WP.spec_ok]
        | some i1 =>
          have hi1v := attn_u32_checked_mul_some hb
          dsimp only
          apply WP.spec_mono (checked_align_up_spec i1 1024#u32)
          intro o ho
          cases o with
          | none => trivial
          | some d =>
            obtain ⟨_, _, h1, h2, h3⟩ := ho
            have h1024 : (1024#u32 : U32).val = 1024 := by decide
            have h4 : (4#u32 : U32).val = 4 := by decide
            rw [h1024] at h2 h3
            have hi1_eq : i1.val = (block_q.val + block_kv.val * stages.val) * 4 := by rw [hi1v, hiv, hmv, h4]
            rw [← hi1_eq]
            exact alignUp1024_eq_of_bounds h1 h2 h3

private theorem qsa_tc_smem_bytes_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (family : codegen.legalize.NvidiaIsaFamily)
    (is_blackwell_dc is_bwd : Bool) (block_q block_kv stages : Std.U32)
    (hbw_iff : is_blackwell_dc = true ↔ family = .BlackwellTcgen05Tmem)
    (hd_le : req.head_dim.val ≤ 256) (hbq : block_q.val ≤ 128) (hbkv : block_kv.val ≤ 64) :
    codegen.attention.plan.qsa_tc_smem_bytes req is_blackwell_dc is_bwd block_q block_kv stages ⦃ o =>
      match o with
      | none => True
      | some sm => sm.val = qsaTcSmemBytes family is_bwd req.has_doc_ids req.dtype block_q.val block_kv.val req.head_dim.val stages.val ⦄ := by
  unfold codegen.attention.plan.qsa_tc_smem_bytes
  apply WP.spec_bind (qsa_tc_doc_bytes_spec req.has_doc_ids block_q block_kv stages)
  intro od hod
  cases od with
  | none => simp only [WP.spec_ok]
  | some v =>
    dsimp only at hod
    have h1024 : (1024#u32 : U32).val = 1024 := by decide
    have hq_fit : block_q.val * req.head_dim.val ≤ U32.max := by rw [U32.max_eq]; nlinarith
    step as ⟨i, hi⟩
    step as ⟨r, hr⟩
    cases r with
    | Err _ => simp only [WP.spec_ok]
    | Ok v1 =>
      have hv_q : v1.val = alignedTileBytesNat req.dtype (block_q.val * req.head_dim.val) := by
        rw [hr, hi]
      have hkv_fit : block_kv.val * req.head_dim.val ≤ U32.max := by rw [U32.max_eq]; nlinarith
      step as ⟨i1, hi1⟩
      have hkv2_fit : i1.val * 2 ≤ U32.max := by rw [hi1, U32.max_eq]; nlinarith
      step as ⟨i2, hi2⟩
      apply WP.spec_bind (Pₘ := fun o => o = U32.checked_mul i2 stages) ((WP.spec_ok _).mpr rfl)
      intro ok2s hok2s
      cases ok2s with
      | none => simp only [WP.spec_ok]
      | some i2s =>
        have hi2s := attn_u32_checked_mul_some hok2s.symm
        dsimp only
        step as ⟨r1, hr1⟩
        cases r1 with
        | Err _ => simp only [WP.spec_ok]
        | Ok v2 =>
          dsimp only
          have hv_kv : v2.val = alignedTileBytesNat req.dtype (block_kv.val * req.head_dim.val * 2 * stages.val) := by
            rw [hr1, hi2s, hi2, hi1]
          cases is_bwd
          · rw [ite_eq_right Bool.false_ne_true]
            cases is_blackwell_dc
            · rw [ite_eq_right Bool.false_ne_true]
              have hnbw : family ≠ .BlackwellTcgen05Tmem := fun h => by
                have := hbw_iff.mpr h; cases this
              simp only [lift, bind_ok]
              cases ha1 : U32.checked_add 1024#u32 v with
              | none => simp only [WP.spec_ok]
              | some v3 =>
                have hv3 := attn_u32_checked_add_some ha1; rw [h1024] at hv3; dsimp only
                cases ha2 : U32.checked_add v3 v1 with
                | none => simp only [WP.spec_ok]
                | some v4 =>
                  have hv4 := attn_u32_checked_add_some ha2; dsimp only
                  cases ha3 : U32.checked_add v4 v2 with
                  | none => simp only [WP.spec_ok]
                  | some v5 =>
                    have hv5 := attn_u32_checked_add_some ha3; dsimp only
                    simp only [WP.spec_ok]
                    cases ha4 : U32.checked_add v5 0#u32 with
                    | none => trivial
                    | some v6 =>
                      have hv6 := attn_u32_checked_add_some ha4
                      have h0 : (0#u32 : U32).val = 0 := rfl
                      unfold qsaTcSmemBytes; simp only [Bool.false_eq_true, ↓reduceIte]; omega
            · rw [ite_eq_left rfl]
              have hbw : family = .BlackwellTcgen05Tmem := hbw_iff.mp rfl
              have hp_fit : block_q.val * block_kv.val ≤ U32.max := by rw [U32.max_eq]; nlinarith
              step as ⟨i3, hi3⟩
              step as ⟨r2, hr2⟩
              cases r2 with
              | Err _ => simp only [WP.spec_ok]
              | Ok v3 =>
                have hv_p : v3.val = alignedTileBytesNat req.dtype (block_q.val * block_kv.val) := by
                  rw [hr2, hi3]
                simp only [lift, bind_ok]
                cases ha1 : U32.checked_add 1024#u32 v with
                | none => simp only [WP.spec_ok]
                | some v4 =>
                  have hv4 := attn_u32_checked_add_some ha1; rw [h1024] at hv4; dsimp only
                  cases ha2 : U32.checked_add v4 v1 with
                  | none => simp only [WP.spec_ok]
                  | some v5 =>
                    have hv5 := attn_u32_checked_add_some ha2; dsimp only
                    cases ha3 : U32.checked_add v5 v2 with
                    | none => simp only [WP.spec_ok]
                    | some v6 =>
                      have hv6 := attn_u32_checked_add_some ha3; dsimp only
                      simp only [WP.spec_ok]
                      cases ha4 : U32.checked_add v6 v3 with
                      | none => trivial
                      | some v7 =>
                        have hv7 := attn_u32_checked_add_some ha4
                        unfold qsaTcSmemBytes; simp only [Bool.false_eq_true, ↓reduceIte, hbw]; omega
          · rw [ite_eq_left rfl]
            have hp_fit : block_q.val * block_kv.val ≤ U32.max := by rw [U32.max_eq]; nlinarith
            step as ⟨i3, hi3⟩
            have hp2_fit : i3.val * 2 ≤ U32.max := by rw [hi3, U32.max_eq]; nlinarith
            step as ⟨i4, hi4⟩
            step as ⟨r2, hr2⟩
            cases r2 with
            | Err _ => simp only [WP.spec_ok]
            | Ok v3 =>
              have hv_pds : v3.val = alignedTileBytesNat req.dtype (block_q.val * block_kv.val * 2) := by
                rw [hr2, hi4, hi3]
              have hm_fit : block_q.val * 8 ≤ U32.max := by rw [U32.max_eq]; omega
              step as ⟨i5, hi5⟩
              apply WP.spec_bind (checked_align_up_spec i5 1024#u32)
              intro o1 ho1
              cases o1 with
              | none => simp only [WP.spec_ok]
              | some v4 =>
                obtain ⟨_, _, hm1, hm2, hm3⟩ := ho1
                rw [h1024] at hm2 hm3
                have hv_meta : v4.val = alignUp1024 (block_q.val * 8) := by
                  rw [← hi5]; exact alignUp1024_eq_of_bounds hm1 hm2 hm3
                simp only [lift, bind_ok]
                cases ha2 : U32.checked_add 1024#u32 v with
                | none => simp only [WP.spec_ok]
                | some v5 =>
                  have hv5 := attn_u32_checked_add_some ha2; rw [h1024] at hv5; dsimp only
                  cases ha3 : U32.checked_add v5 v1 with
                  | none => simp only [WP.spec_ok]
                  | some v6 =>
                    have hv6 := attn_u32_checked_add_some ha3; dsimp only
                    cases ha4 : U32.checked_add v6 v1 with
                    | none => simp only [WP.spec_ok]
                    | some v7 =>
                      have hv7 := attn_u32_checked_add_some ha4; dsimp only
                      cases ha5 : U32.checked_add v7 v2 with
                      | none => simp only [WP.spec_ok]
                      | some v8 =>
                        have hv8 := attn_u32_checked_add_some ha5; dsimp only
                        cases ha6 : U32.checked_add v8 v3 with
                        | none => simp only [WP.spec_ok]
                        | some v9 =>
                          have hv9 := attn_u32_checked_add_some ha6; dsimp only
                          simp only [WP.spec_ok]
                          cases ha7 : U32.checked_add v9 v4 with
                          | none => trivial
                          | some v10 =>
                            have hv10 := attn_u32_checked_add_some ha7
                            unfold qsaTcSmemBytes; simp only [↓reduceIte]; omega

@[step]
private theorem qsa_requests_scalar_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.qsa_requests_scalar req ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_requests_scalar
  split
  · simp only [WP.spec_ok]
  · split <;> simp only [WP.spec_ok]

@[step]
private theorem qsa_requests_explicit_tc_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.qsa_requests_explicit_tc req ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_requests_explicit_tc
  split_ifs <;> simp only [WP.spec_ok]

@[step]
private theorem qsa_allows_auto_tc_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.qsa_allows_auto_tc req ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_allows_auto_tc
  split
  · split
    · split_ifs <;> simp only [WP.spec_ok]
    · simp only [WP.spec_ok]
  · simp only [WP.spec_ok]

@[step]
private theorem try_qsa_tensor_core_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (block_q block_kv stages : Std.U32) :
    codegen.attention.plan.try_qsa_tensor_core req facts is_bwd block_q block_kv stages ⦃ o =>
      match o with
      | none => True
      | some p =>
        (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
        16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
        req.head_dim = req.value_dim ∧
        (block_q.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ block_q.val = 128)) ∧
        (block_kv.val = 16 ∨ block_kv.val = 32 ∨ block_kv.val = 64) ∧
        (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → block_kv.val = 64) ∧
        p.1.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype block_q.val block_kv.val req.head_dim.val stages.val ∧
        p.1.val ≤ facts.max_smem_bytes.val ∧
        p.2.val ≤ facts.max_tmem_columns.val ∧ p.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          (is_bwd = false → block_kv.val + req.head_dim.val ≤ p.2.val) ∧
          (is_bwd = true → req.head_dim.val + max block_kv.val req.head_dim.val ≤ p.2.val)) ⦄ := by
  unfold codegen.attention.plan.try_qsa_tensor_core
  have hfam :
      (match facts.family with
       | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
       | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
       | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
       | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ p =>
        p.1 = facts.family ∧ (p.2 = true ↔ facts.family = .BlackwellTcgen05Tmem) ⦄ := by
    cases facts.family <;> simp
  apply attn_spec_bind_prod2 hfam
  intro nif is_blackwell_dc ⟨hnif, hbw_iff⟩
  dsimp only at hnif hbw_iff
  by_cases hdv : (req.head_dim != req.value_dim) = true
  · rw [ite_eq_left hdv, WP.spec_ok]; trivial
  · rw [ite_eq_right hdv]
    have hdim_eq : req.head_dim = req.value_dim :=
      UScalar.eq_of_val_eq (by simpa [bne_iff_ne] using hdv)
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
    apply attn_spec_bind_prod2 hdt
    intro md b ⟨hmd, hdt_bf⟩
    dsimp only at hmd hdt_bf
    cases b
    · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
    · rw [ite_eq_left rfl]
      have hbf16 : req.dtype = .Bf16 ∨ req.dtype = .F16 := hdt_bf.mp rfl
      by_cases hd16 : req.head_dim < 16#u32
      · simp only [hd16, ↓reduceIte, WP.spec_ok]
      · simp only [hd16, ↓reduceIte]
        have hd_ge16 : 16 ≤ req.head_dim.val := by scalar_tac
        step as ⟨b1, hb1⟩
        cases b1
        · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
        · rw [ite_eq_left rfl]
          have hd_mod16 : req.head_dim.val % 16 = 0 := by
            simpa [core.num.U32.is_multiple_of] using hb1
          by_cases hdg : req.head_dim > 256#u32
          · simp only [hdg, ↓reduceIte, WP.spec_ok]
          · simp only [hdg, ↓reduceIte]
            have hd_le256 : req.head_dim.val ≤ 256 := by scalar_tac
            step as ⟨b2, hb2⟩
            cases b2
            · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
            · rw [ite_eq_left rfl]
              step as ⟨b3, hb3⟩
              cases b3
              · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
              · rw [ite_eq_left rfl]
                have hbq_ok : block_q.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ block_q.val = 128) := by
                  rcases hb2 rfl with h | ⟨hbw, hf, h128⟩
                  · exact Or.inl h
                  · exact Or.inr ⟨hbw_iff.mp hbw, hf, h128⟩
                obtain ⟨hbkv_ok, hbkv_fam⟩ := hb3 rfl
                rw [hnif] at hbkv_fam
                have hbq_le128 : block_q.val ≤ 128 := by rcases hbq_ok with h | ⟨_, _, h⟩ <;> omega
                have hbkv_le64 : block_kv.val ≤ 64 := by rcases hbkv_ok with h | h | h <;> omega
                have hreq_dt : ({ req with dtype := md } : codegen.attention.plan.AttentionPlanRequest) = req := by
                  cases req; cases hmd; rfl
                rw [hreq_dt]
                apply WP.spec_bind (qsa_tc_smem_bytes_spec req facts.family is_blackwell_dc is_bwd block_q block_kv stages hbw_iff hd_le256 hbq_le128 hbkv_le64)
                intro os hos
                cases os with
                | none => simp only [WP.spec_ok]
                | some sm =>
                  by_cases hgt : sm > facts.max_smem_bytes
                  · simp only [hgt, ↓reduceIte, WP.spec_ok]
                  · simp only [hgt, ↓reduceIte]
                    have hsm_le : sm.val ≤ facts.max_smem_bytes.val := by scalar_tac
                    cases is_blackwell_dc
                    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      have hnbw : facts.family ≠ .BlackwellTcgen05Tmem := fun h => by
                        have := hbw_iff.mpr h; cases this
                      exact ⟨hbf16, hd_ge16, hd_le256, hd_mod16, hdim_eq, hbq_ok, hbkv_ok, hbkv_fam,
                        hos, hsm_le, Nat.zero_le _, by decide, fun h => absurd h hnbw⟩
                    · simp only [↓reduceIte]
                      have hneed :
                          (if is_bwd = true then do
                             let scratch ← if block_kv >= req.head_dim then ok block_kv else ok req.head_dim
                             req.head_dim + scratch
                           else block_kv + req.head_dim) ⦃ n =>
                            (is_bwd = false → n.val = block_kv.val + req.head_dim.val) ∧
                            (is_bwd = true → n.val = req.head_dim.val + max block_kv.val req.head_dim.val) ⦄ := by
                        cases is_bwd
                        · simp only [Bool.false_eq_true, ↓reduceIte]
                          have : block_kv.val + req.head_dim.val ≤ U32.max := by rw [U32.max_eq]; omega
                          step as ⟨n, hn⟩
                          exact ⟨hn, fun h => by cases h⟩
                        · simp only [↓reduceIte]
                          have hscr : (if block_kv >= req.head_dim then ok block_kv else ok req.head_dim) ⦃ s =>
                              s.val = max block_kv.val req.head_dim.val ∧ s.val ≤ 256 ⦄ := by
                            by_cases hge : block_kv >= req.head_dim
                            · simp only [hge, ↓reduceIte, WP.spec_ok]
                              have : req.head_dim.val ≤ block_kv.val := by scalar_tac
                              omega
                            · simp only [hge, ↓reduceIte, WP.spec_ok]
                              have : block_kv.val < req.head_dim.val := by scalar_tac
                              omega
                          apply WP.spec_bind hscr
                          intro scratch ⟨hsc_eq, hsc_le⟩
                          have : req.head_dim.val + scratch.val ≤ U32.max := by rw [U32.max_eq]; omega
                          step as ⟨n, hn⟩
                          exact ⟨(fun h => by cases h), by rw [hn, hsc_eq]⟩
                      apply WP.spec_bind hneed
                      intro needed ⟨hneed_f, hneed_b⟩
                      by_cases hn512 : needed > 512#u32
                      · simp only [hn512, ↓reduceIte, WP.spec_ok]
                      · simp only [hn512, ↓reduceIte]
                        have hn_le512 : needed.val ≤ 512 := by scalar_tac
                        have hcols :
                            (if needed <= 32#u32 then ok 32#u32
                             else if needed <= 64#u32 then ok 64#u32
                             else if needed <= 128#u32 then ok 128#u32
                             else if needed <= 256#u32 then ok 256#u32
                             else ok 512#u32) ⦃ c => c.val ≤ 512 ∧ needed.val ≤ c.val ⦄ := by
                          by_cases h32 : needed <= 32#u32
                          · simp only [h32, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by scalar_tac⟩
                          · simp only [h32, ↓reduceIte]
                            by_cases h64 : needed <= 64#u32
                            · simp only [h64, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by scalar_tac⟩
                            · simp only [h64, ↓reduceIte]
                              by_cases h128 : needed <= 128#u32
                              · simp only [h128, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by scalar_tac⟩
                              · simp only [h128, ↓reduceIte]
                                by_cases h256 : needed <= 256#u32
                                · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by scalar_tac⟩
                                · simp only [h256, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, hn_le512⟩
                        apply WP.spec_bind hcols
                        intro cols ⟨hc512, hnc⟩
                        by_cases hct : cols > facts.max_tmem_columns
                        · simp only [hct, ↓reduceIte, WP.spec_ok]
                        · simp only [hct, ↓reduceIte, WP.spec_ok]
                          exact ⟨hbf16, hd_ge16, hd_le256, hd_mod16, hdim_eq, hbq_ok, hbkv_ok, hbkv_fam,
                            hos, hsm_le, by scalar_tac, hc512,
                            fun _ => ⟨fun hf => by rw [← hneed_f hf]; exact hnc, fun ht => by rw [← hneed_b ht]; exact hnc⟩⟩

@[step]
private theorem pick_qsa_tc_for_bq_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (bq stages : Std.U32) :
    codegen.attention.plan.pick_qsa_tc_for_bq req facts is_bwd bq stages ⦃ o =>
      match o with
      | none => True
      | some t =>
        (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
        16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
        req.head_dim = req.value_dim ∧
        (t.1.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ t.1.val = 128)) ∧
        (t.2.1.val = 16 ∨ t.2.1.val = 32 ∨ t.2.1.val = 64) ∧
        (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → t.2.1.val = 64) ∧
        t.2.2.1.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype t.1.val t.2.1.val req.head_dim.val stages.val ∧
        t.2.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          (is_bwd = false → t.2.1.val + req.head_dim.val ≤ t.2.2.2.val) ∧
          (is_bwd = true → req.head_dim.val + max t.2.1.val req.head_dim.val ≤ t.2.2.2.val)) ⦄ := by
  unfold codegen.attention.plan.pick_qsa_tc_for_bq
  by_cases hreq : req.requested_block_kv > 0#u32
  · simp only [hreq, ↓reduceIte]
    step as ⟨o, ho⟩
    cases o with
    | none => simp only [WP.spec_ok]
    | some p =>
      rcases p with ⟨sm, tm⟩; dsimp only at ho
      change ok (some (bq, req.requested_block_kv, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]; exact ho
  · simp only [hreq, ↓reduceIte]
    step as ⟨o, ho⟩
    cases o with
    | some p =>
      rcases p with ⟨sm, tm⟩; dsimp only at ho
      change ok (some (bq, 64#u32, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]; simpa using ho
    | none =>
      step as ⟨o1, ho1⟩
      cases o1 with
      | some p =>
        rcases p with ⟨sm, tm⟩; dsimp only at ho1
        change ok (some (bq, 32#u32, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]; simpa using ho1
      | none =>
        step as ⟨o2, ho2⟩
        cases o2 with
        | none => simp only [WP.spec_ok]
        | some p =>
          rcases p with ⟨sm, tm⟩; dsimp only at ho2
          change ok (some (bq, 16#u32, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]; simpa using ho2

@[step]
private theorem pick_qsa_tc_tile_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (stages : Std.U32) :
    codegen.attention.plan.pick_qsa_tc_tile req facts is_bwd stages ⦃ o =>
      match o with
      | none => True
      | some t =>
        (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
        16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
        req.head_dim = req.value_dim ∧
        (t.1.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ t.1.val = 128)) ∧
        (t.2.1.val = 16 ∨ t.2.1.val = 32 ∨ t.2.1.val = 64) ∧
        (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → t.2.1.val = 64) ∧
        t.2.2.1.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype t.1.val t.2.1.val req.head_dim.val stages.val ∧
        t.2.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          (is_bwd = false → t.2.1.val + req.head_dim.val ≤ t.2.2.2.val) ∧
          (is_bwd = true → req.head_dim.val + max t.2.1.val req.head_dim.val ≤ t.2.2.2.val)) ⦄ := by
  unfold codegen.attention.plan.pick_qsa_tc_tile
  by_cases hreq : req.requested_block_q > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact pick_qsa_tc_for_bq_spec req facts is_bwd req.requested_block_q stages
  · simp only [hreq, ↓reduceIte]
    have hfam :
        (match facts.family with
         | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
         | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
         | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
         | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ p =>
          p.1 = facts.family ⦄ := by
      cases facts.family <;> simp
    apply attn_spec_bind_prod2 hfam
    intro nif is_blackwell_dc hnif
    dsimp only at hnif
    have hfacts_eq : ({ facts with family := nif } : codegen.legalize.NvidiaTargetFacts) = facts := by
      cases facts; cases hnif; rfl
    rw [hfacts_eq]
    cases is_blackwell_dc
    · rw [ite_eq_right Bool.false_ne_true]
      exact pick_qsa_tc_for_bq_spec req facts is_bwd 64#u32 stages
    · rw [ite_eq_left rfl]
      cases is_bwd
      · rw [ite_eq_right Bool.false_ne_true]
        have htry128 :
            (do
              let o ← codegen.attention.plan.pick_qsa_tc_for_bq req facts false 128#u32 stages
              match o with
              | none => codegen.attention.plan.pick_qsa_tc_for_bq req facts false 64#u32 stages
              | some _ => ok o) ⦃ o =>
                match o with
                | none => True
                | some t =>
                  (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
                  16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
                  req.head_dim = req.value_dim ∧
                  (t.1.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ false = false ∧ t.1.val = 128)) ∧
                  (t.2.1.val = 16 ∨ t.2.1.val = 32 ∨ t.2.1.val = 64) ∧
                  (false = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → t.2.1.val = 64) ∧
                  t.2.2.1.val = qsaTcSmemBytes facts.family false req.has_doc_ids req.dtype t.1.val t.2.1.val req.head_dim.val stages.val ∧
                  t.2.2.1.val ≤ facts.max_smem_bytes.val ∧
                  t.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.val ≤ 512 ∧
                  (facts.family = .BlackwellTcgen05Tmem →
                    (false = false → t.2.1.val + req.head_dim.val ≤ t.2.2.2.val) ∧
                    (false = true → req.head_dim.val + max t.2.1.val req.head_dim.val ≤ t.2.2.2.val)) ⦄ := by
          step as ⟨o, ho⟩
          cases o with
          | some _ => simp only [WP.spec_ok]; exact ho
          | none =>
            dsimp only
            apply WP.spec_mono (pick_qsa_tc_for_bq_spec req facts false 64#u32 stages)
            intro o1 ho1
            cases o1 with
            | none => trivial
            | some _ => simpa using ho1
        by_cases hsq : req.seq_q < 128#u32
        · rw [ite_eq_left hsq]
          by_cases hbk0 : req.requested_block_kv = 0#u32
          · rw [ite_eq_left hbk0]; exact pick_qsa_tc_for_bq_spec req facts false 64#u32 stages
          · rw [ite_eq_right hbk0]; exact htry128
        · rw [ite_eq_right hsq]; exact htry128
      · rw [ite_eq_left rfl]
        exact pick_qsa_tc_for_bq_spec req facts true 64#u32 stages

@[step]
private theorem element_bits_spec (dt : codegen.ir.MmaDType) :
    codegen.ir.MmaDType.element_bits dt ⦃ b => b.val = mmaElemBits dt ⦄ := by
  cases dt <;> simp [codegen.ir.MmaDType.element_bits, mmaElemBits]

@[step]
private theorem walk_tiles_spec (is_bwd : Bool) (seq_q seq_kv block_q block_kv : Std.U32) :
    codegen.attention.plan.walk_tiles is_bwd seq_q seq_kv block_q block_kv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.walk_tiles
  split <;> step*

@[step]
private theorem at_most_spec (a b : Std.U64) : codegen.attention.plan.at_most a b ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.at_most
  split <;> exact (WP.spec_ok _).mpr trivial

/-- What a QSA tensor-core candidate of `stages` stages certifies (`try_qsa_tensor_core`). -/
private def QsaTc (req : codegen.attention.plan.AttentionPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (block_q block_kv stages sm tm : Std.U32) : Prop :=
  (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
  16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
  req.head_dim = req.value_dim ∧
  (block_q.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ block_q.val = 128)) ∧
  (block_kv.val = 16 ∨ block_kv.val = 32 ∨ block_kv.val = 64) ∧
  (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → block_kv.val = 64) ∧
  sm.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype block_q.val block_kv.val req.head_dim.val stages.val ∧
  sm.val ≤ facts.max_smem_bytes.val ∧
  tm.val ≤ facts.max_tmem_columns.val ∧ tm.val ≤ 512 ∧
  (facts.family = .BlackwellTcgen05Tmem →
    (is_bwd = false → block_kv.val + req.head_dim.val ≤ tm.val) ∧
    (is_bwd = true → req.head_dim.val + max block_kv.val req.head_dim.val ≤ tm.val))

@[step]
private theorem qsa_id_bits_spec (has_doc_ids : Bool) :
    codegen.attention.plan.qsa_id_bits has_doc_ids ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_id_bits
  split <;> exact (WP.spec_ok _).mpr trivial

@[step]
private theorem qsa_products_spec (is_bwd : Bool) :
    codegen.attention.plan.qsa_products is_bwd ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_products
  split <;> exact (WP.spec_ok _).mpr trivial

/-- `qsa_step_work` never panics: its counts saturate. -/
@[step]
private theorem qsa_step_work_spec (req : codegen.attention.plan.AttentionPlanRequest) (is_bwd : Bool)
    (block_q block_kv : Std.U32) :
    codegen.attention.plan.qsa_step_work req is_bwd block_q block_kv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_step_work
  simp only [core.num.U64.saturating_mul, lift, bind_ok]
  step*

/-- `qsa_ring_stages` never panics. -/
@[step]
private theorem qsa_ring_stages_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) (block_q block_kv : Std.U32) :
    codegen.attention.plan.qsa_ring_stages req facts is_bwd block_q block_kv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.qsa_ring_stages
  split
  · exact (WP.spec_ok _).mpr trivial
  · simp only [lift, bind_ok]
    step*

/-- A QSA tile found with `stages` stages keeps its rows and keys deepened (`deepen_qsa`): at least one stage, and a
candidate with those it has. -/
private theorem deepen_qsa_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) (stages block_q block_kv smem tmem : Std.U32)
    (h1 : 1 ≤ stages.val) (hok : QsaTc req facts is_bwd block_q block_kv stages smem tmem) :
    codegen.attention.plan.deepen_qsa req facts is_bwd stages block_q block_kv smem tmem ⦃ t =>
      1 ≤ t.1.val ∧ t.2.1 = block_q ∧ t.2.2.1 = block_kv ∧
        QsaTc req facts is_bwd block_q block_kv t.1 t.2.2.2.1 t.2.2.2.2 ⦄ := by
  unfold codegen.attention.plan.deepen_qsa
  step as ⟨want⟩
  apply WP.spec_bind (Pₘ := fun (p : Std.U32 × Std.U32 × Std.U32) =>
    1 ≤ p.1.val ∧ QsaTc req facts is_bwd block_q block_kv p.1 p.2.1 p.2.2)
  · unfold codegen.attention.plan.deepen_qsa_loop
    have h1v : (1#u32 : Std.U32).val = 1 := by decide
    apply loop.spec_decr_nat
      (fun (x : Std.U32 × Std.U32 × Std.U32 × Bool) => want.val - x.1.val + (if x.2.2.2 then 1 else 0))
      (fun x => 1 ≤ x.1.val ∧ QsaTc req facts is_bwd block_q block_kv x.1 x.2.1 x.2.2.1)
    · rintro ⟨s, sm, tm, f⟩ ⟨hs1, hsok⟩
      dsimp only at hs1 hsok ⊢
      unfold codegen.attention.plan.deepen_qsa_loop.body
      cases f
      · rw [ite_eq_right Bool.false_ne_true]
        exact (WP.spec_ok _).mpr ⟨hs1, hsok⟩
      · rw [ite_eq_left rfl]
        simp only [lift, bind_ok]
        by_cases hlt : UScalar.cast .U64 s < want
        · rw [ite_eq_left hlt]
          have hlt' : s.val < want.val := by scalar_tac
          cases ha : U32.checked_add s 1#u32 with
          | none =>
            have hdec : want.val - s.val + 0 < want.val - s.val + 1 := by omega
            exact (WP.spec_ok _).mpr ⟨⟨hs1, hsok⟩, hdec⟩
          | some next =>
            have hnext := attn_u32_checked_add_some ha
            rw [h1v] at hnext
            apply WP.spec_bind (try_qsa_tensor_core_spec req facts is_bwd block_q block_kv next)
            intro oo hoo
            cases oo with
            | some p =>
              obtain ⟨psm, ptm⟩ := p
              have hn1 : 1 ≤ next.val := by omega
              have hdec : want.val - next.val + 1 < want.val - s.val + 1 := by omega
              exact (WP.spec_ok _).mpr ⟨⟨hn1, hoo⟩, hdec⟩
            | none =>
              have hdec : want.val - s.val + 0 < want.val - s.val + 1 := by omega
              exact (WP.spec_ok _).mpr ⟨⟨hs1, hsok⟩, hdec⟩
        · rw [ite_eq_right hlt]
          exact (WP.spec_ok _).mpr ⟨hs1, hsok⟩
    · exact ⟨h1, hok⟩
  · rintro ⟨s, sm, tm⟩ ⟨hs1, hsok⟩
    exact (WP.spec_ok _).mpr ⟨hs1, rfl, rfl, hsok⟩

@[step]
private theorem pick_qsa_tc_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) :
    codegen.attention.plan.pick_qsa_tc req facts is_bwd ⦃ o =>
      match o with
      | none => True
      | some t =>
        1 ≤ t.1.val ∧
        (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
        16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
        req.head_dim = req.value_dim ∧
        (t.2.1.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ t.2.1.val = 128)) ∧
        (t.2.2.1.val = 16 ∨ t.2.2.1.val = 32 ∨ t.2.2.1.val = 64) ∧
        (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → t.2.2.1.val = 64) ∧
        t.2.2.2.1.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype t.2.1.val t.2.2.1.val req.head_dim.val t.1.val ∧
        t.2.2.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          (is_bwd = false → t.2.2.1.val + req.head_dim.val ≤ t.2.2.2.2.val) ∧
          (is_bwd = true → req.head_dim.val + max t.2.2.1.val req.head_dim.val ≤ t.2.2.2.2.val)) ⦄ := by
  unfold codegen.attention.plan.pick_qsa_tc
  step as ⟨full, hf1, _⟩
  step as ⟨o, ho⟩
  cases o with
  | some t =>
    rcases t with ⟨bq, bkv, sm, tm⟩
    dsimp only at ho
    apply WP.spec_bind (deepen_qsa_spec req facts is_bwd full bq bkv sm tm hf1 ho)
    rintro ⟨s', bq', bkv', sm', tm'⟩ ⟨hs1, hbq, hbkv, hok⟩
    dsimp only at hbq hbkv
    subst hbq hbkv
    exact (WP.spec_ok _).mpr ⟨hs1, hok⟩
  | none =>
    have h1 :
        (do
          let o1 ← codegen.attention.plan.pick_qsa_tc_tile req facts is_bwd 1#u32
          match o1 with
          | none => ok none
          | some t =>
            let (bq, bkv, smem, tmem) := t
            ok (some (1#u32, bq, bkv, smem, tmem))) ⦃ o =>
          match o with
          | none => True
          | some t =>
            1 ≤ t.1.val ∧
            (req.dtype = .Bf16 ∨ req.dtype = .F16) ∧
            16 ≤ req.head_dim.val ∧ req.head_dim.val ≤ 256 ∧ req.head_dim.val % 16 = 0 ∧
            req.head_dim = req.value_dim ∧
            (t.2.1.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ t.2.1.val = 128)) ∧
            (t.2.2.1.val = 16 ∨ t.2.2.1.val = 32 ∨ t.2.2.1.val = 64) ∧
            (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → t.2.2.1.val = 64) ∧
            t.2.2.2.1.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype t.2.1.val t.2.2.1.val req.head_dim.val t.1.val ∧
            t.2.2.2.1.val ≤ facts.max_smem_bytes.val ∧
            t.2.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.2.val ≤ 512 ∧
            (facts.family = .BlackwellTcgen05Tmem →
              (is_bwd = false → t.2.2.1.val + req.head_dim.val ≤ t.2.2.2.2.val) ∧
              (is_bwd = true → req.head_dim.val + max t.2.2.1.val req.head_dim.val ≤ t.2.2.2.2.val)) ⦄ := by
      step as ⟨o1, ho1⟩
      cases o1 with
      | some t =>
        rcases t with ⟨bq, bkv, sm, tm⟩
        dsimp only at ho1
        change ok (some (1#u32, bq, bkv, sm, tm)) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by simpa using ho1⟩
      | none => simp only [WP.spec_ok]
    by_cases hgt2 : full > 2#u32
    · simp only [hgt2, ↓reduceIte]
      step as ⟨o2, ho2⟩
      cases o2 with
      | some t =>
        rcases t with ⟨bq, bkv, sm, tm⟩
        dsimp only at ho2
        apply WP.spec_bind (deepen_qsa_spec req facts is_bwd 2#u32 bq bkv sm tm (by decide) ho2)
        rintro ⟨s', bq', bkv', sm', tm'⟩ ⟨hs1, hbq, hbkv, hok⟩
        dsimp only at hbq hbkv
        subst hbq hbkv
        exact (WP.spec_ok _).mpr ⟨hs1, hok⟩
      | none => exact h1
    · simp only [hgt2, ↓reduceIte]
      exact h1

set_option maxHeartbeats 800000 in
/-- The splits of a decode kernel: as many as were asked for, one where nothing is merged, and never more than a launch
numbers. Its shared memory is within the device's, and for a merge the FP32 weight of each split. -/
@[step]
private theorem decode_merge_smem_bytes_spec (splits : Std.U32) :
    codegen.attention.plan.decode_merge_smem_bytes splits ⦃ r =>
      match r with
      | none => True
      | some b => b.val = mergeSmemBytes splits.val ⦄ := by
  unfold codegen.attention.plan.decode_merge_smem_bytes
  simp only [lift, bind_ok]
  cases ha : U32.checked_add splits 1#u32 with
  | none => simp only [WP.spec_ok]
  | some w =>
    have hw := attn_u32_checked_add_some ha
    dsimp only
    cases hm : U32.checked_mul w 4#u32 with
    | none => simp only [WP.spec_ok]
    | some v =>
      have hv := attn_u32_checked_mul_some hm
      dsimp only
      apply WP.spec_mono (checked_align_up_spec v 16#u32)
      intro r hr
      cases r with
      | none => trivial
      | some b =>
        obtain ⟨_, _, hlo, hhi, hmod⟩ := hr
        have h1 : (1#u32 : U32).val = 1 := by decide
        have h4 : (4#u32 : U32).val = 4 := by decide
        have h16 : (16#u32 : U32).val = 16 := by decide
        rw [h1] at hw
        rw [h4] at hv
        rw [h16] at hhi hmod
        unfold mergeSmemBytes
        omega

@[step]
private theorem decode_splits_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (block_kv tile_bytes : Std.U32) :
    codegen.attention.plan.decode_splits req facts block_kv tile_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s =>
        1 ≤ s.1.val ∧ s.1.val ≤ 65535 ∧ s.2.val ≤ facts.max_smem_bytes.val ∧
        (req.kind = .DecodeDirect → s.1.val = 1) ∧
        (req.kind ≠ .DecodeDirect → req.requested_splits.val > 0 → s.1 = req.requested_splits) ∧
        (req.kind = .DecodeMerge → s.2.val = mergeSmemBytes s.1.val) ∧
        (req.kind ≠ .DecodeMerge → s.2 = tile_bytes) ⦄ := by
  have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  unfold codegen.attention.plan.decode_splits
  have hkind :
      (match req.kind with
       | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
       | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
       | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, false)
       | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, false)
       | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, true)
       | .QsaForward => ok (codegen.attention.plan.AttentionScheduleKind.QsaForward, false)
       | .QsaBackward => ok (codegen.attention.plan.AttentionScheduleKind.QsaBackward, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .DecodeDirect) ⦄ := by
    cases req.kind <;> simp
  apply attn_spec_bind_prod2 hkind
  intro ask direct ⟨hask, hdirect⟩
  have hfound :
      (if direct = true then ok (facts, core.result.Result.Ok 1#u32)
       else do
         let found1 ← codegen.attention.plan.derive_decode_kv_splits req.batch req.num_kv_heads req.seq_kv block_kv
           facts.multiprocessors req.requested_splits
         ok (facts, found1)) ⦃ p =>
        p.1 = facts ∧
          (match p.2 with
           | .Err _ => True
           | .Ok s => 1 ≤ s.val ∧ (req.kind = .DecodeDirect → s.val = 1) ∧
              (req.kind ≠ .DecodeDirect → req.requested_splits.val > 0 → s = req.requested_splits)) ⦄ := by
    cases direct
    · rw [ite_eq_right Bool.false_ne_true]
      have hother : req.kind ≠ .DecodeDirect := fun h => by have := hdirect.mpr h; cases this
      apply WP.spec_bind (derive_decode_kv_splits_spec _ _ _ _ _ _)
      intro found hfound
      refine (WP.spec_ok _).mpr ⟨rfl, ?_⟩
      cases found with
      | Err _ => trivial
      | Ok s => exact ⟨hfound.1, fun h => absurd h hother, fun _ => hfound.2.1⟩
    · rw [ite_eq_left rfl]
      exact (WP.spec_ok _).mpr ⟨rfl, by decide, fun _ => rfl, fun h => absurd (hdirect.mp rfl) h⟩
  apply attn_spec_bind_prod2 hfound
  intro facts1 found ⟨hfacts1, hfound⟩
  dsimp only at hfacts1 hfound
  rw [hfacts1]
  cases found with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok splits =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hs1, hdir, hasked⟩ := hfound
    by_cases hmax : splits > codegen.attention.plan.CUDA_MAX_GRID_YZ
    · rw [ite_eq_left hmax]
      exact (WP.spec_ok _).mpr trivial
    rw [ite_eq_right hmax]
    have hs : splits.val ≤ 65535 := by
      have : splits.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
      omega
    simp only [lift, bind_ok]
    have hfit : (UScalar.cast .U64 splits).val * (4#u64 : Std.U64).val ≤ U64.max := by
      have h4 : (4#u64 : Std.U64).val = 4 := rfl
      rw [U32.cast_U64_val_eq, h4, U64.max_eq]; omega
    step as ⟨i1, _⟩
    simp only [core.num.U64.saturating_mul, bind_ok]
    split
    · exact (WP.spec_ok _).mpr trivial
    have hmerge :
        (match ask with
         | .PrefillForward => ok false | .PrefillBackward => ok false
         | .DecodeSplitKv => ok false | .DecodeMerge => ok true
         | .DecodeDirect => ok false | .QsaForward => ok false | .QsaBackward => ok false) ⦃ b =>
          b = true ↔ req.kind = .DecodeMerge ⦄ := by
      cases ha : ask <;> simp [← hask, ha]
    apply WP.spec_bind hmerge
    intro is_merge hmerge
    apply WP.spec_bind (Pₘ := fun (o : Option Std.U32) =>
      match o with
      | none => True
      | some v =>
        (req.kind = .DecodeMerge → v.val = mergeSmemBytes splits.val) ∧ (req.kind ≠ .DecodeMerge → v = tile_bytes))
    · cases is_merge
      · rw [ite_eq_right Bool.false_ne_true]
        exact (WP.spec_ok _).mpr ⟨(fun h => by have := hmerge.mpr h; cases this), fun _ => rfl⟩
      · rw [ite_eq_left rfl]
        apply WP.spec_mono (decode_merge_smem_bytes_spec splits)
        intro o ho
        cases o with
        | none => trivial
        | some v => exact ⟨fun _ => ho, fun h => absurd (hmerge.mp rfl) h⟩
    intro o ho
    cases o with
    | none => exact (WP.spec_ok _).mpr trivial
    | some bytes =>
      obtain ⟨hweights, htile⟩ := ho
      dsimp only
      by_cases hbig : bytes > facts.max_smem_bytes
      · rw [ite_eq_left hbig]
        exact (WP.spec_ok _).mpr trivial
      rw [ite_eq_right hbig]
      exact (WP.spec_ok _).mpr ⟨hs1, hs, by dsimp only; scalar_tac, hdir, hasked, hweights, htile⟩

private theorem plan_attention_decode_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (gqa : Std.U32)
    (hkind : req.kind = .DecodeSplitKv ∨ req.kind = .DecodeMerge ∨ req.kind = .DecodeDirect)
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
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hdoc_f, hsq_le, hbh_le⟩ := hrc
    have hmrg :
        (match req.kind with
         | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
         | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
         | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, false)
         | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, true)
         | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, false)
         | .QsaForward => ok (codegen.attention.plan.AttentionScheduleKind.QsaForward, false)
         | .QsaBackward => ok (codegen.attention.plan.AttentionScheduleKind.QsaBackward, false)) ⦃ p =>
          p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .DecodeMerge) ⦄ := by
      cases req.kind <;> simp
    apply attn_spec_bind_prod2 hmrg
    intro ask is_merge ⟨hask, hmrg_iff⟩
    have hdef_bkv :
        (if req.requested_block_kv > 0#u32 then ok req.requested_block_kv
         else codegen.attention.plan.decode_default_block_kv req.page_size false) ⦃ b => b.val > 0 ⦄ := by
      by_cases hreq : req.requested_block_kv > 0#u32
      · simp only [hreq, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [hreq, ↓reduceIte]; exact decode_default_block_kv_spec req.page_size false
    apply WP.spec_bind hdef_bkv
    intro block_kv hbkv_pos
    by_cases htp : 128#u32 > facts.max_threads_per_block
    · simp only [htp, ↓reduceIte, WP.spec_ok]
    · simp only [htp, ↓reduceIte]
      have htp_le : 128 ≤ facts.max_threads_per_block.val := by scalar_tac
      have hreq_eq : ({ req with kind := ask } : codegen.attention.plan.AttentionPlanRequest) = req := by
        cases req; cases hask; rfl
      have hnot_qsa_f : req.kind ≠ .QsaForward := by rcases hkind with h | h | h <;> simp [h]
      have hnot_qsa_b : req.kind ≠ .QsaBackward := by rcases hkind with h | h | h <;> simp [h]
      have hnot_pre_f : req.kind ≠ .PrefillForward := by rcases hkind with h | h | h <;> simp [h]
      have hnot_pre_b : req.kind ≠ .PrefillBackward := by rcases hkind with h | h | h <;> simp [h]
      -- The vector kernel's plan, of any group tile and the shared memory it takes, is sound.
      have hfinish_decode : ∀ (g_tile tb : U32),
          1 ≤ g_tile.val →
          (req.page_size.val > 0 → req.page_size.val % block_kv.val = 0 ∨ block_kv.val % req.page_size.val = 0) →
          ((req.kind = .DecodeSplitKv ∨ req.kind = .DecodeDirect) →
            128 + g_tile.val * ((req.head_dim.val + req.value_dim.val) * 4) ≤ tb.val) →
          (do
             let r2 ← codegen.attention.plan.decode_splits req facts block_kv tb
             let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
             match cf2 with
             | .Continue val =>
               let (kv_splits, smem_bytes) := val
               ok (core.result.Result.Ok
                 ({ family := facts.family, block_q := req.seq_q, block_kv,
                    head_dim := req.head_dim, value_dim := req.value_dim,
                    gqa_ratio := gqa, gqa_packed_q := (gqa > 1#u32),
                    gqa_group_tile := g_tile, uses_tensor_core := false,
                    stages := 1#u32, cluster_ctas := 1#u32, uses_cta_group_2 := false,
                    threads_per_block := 128#u32, smem_bytes, tmem_columns := 0#u32,
                    kv_splits, page_size := req.page_size, swizzle := .None } : codegen.attention.plan.AttentionLaunchPlan))
             | .Break residual =>
               core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                 codegen.attention.plan.AttentionLaunchPlan
                 (core.convert.FromSame codegen.attention.plan.AttentionPlanError) residual) ⦃ r =>
            match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
        intro g_tile tb hgt1 hpg_ok hsc_ok
        step as ⟨r2, hr2⟩
        cases r2 with
        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok val =>
          obtain ⟨sp, sm⟩ := val
          simp only [attn_try_branch_ok, bind_ok]
          dsimp only [uncurry] at hr2 ⊢
          obtain ⟨hsp1, hsp_hi, hsm_hw, hsp_dir, hsp_asked, hsm_mrg, hsm_tile⟩ := hr2
          have hsm_eq : (req.kind = .DecodeSplitKv ∨ req.kind = .DecodeDirect) → sm = tb := fun h =>
            hsm_tile (by rcases h with h | h <;> simp [h])
          refine (WP.spec_ok _).mpr ?_
          unfold AttentionPlanOk
          exact ⟨rfl, rfl, rfl, hhd_pos, hvd_pos, hsq_pos, hbkv_pos,
            hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, hgt1,
            (show 1 ≤ (1#u32 : Std.U32).val by decide), by scalar_tac, by scalar_tac, htp_le,
            hsm_hw, Nat.zero_le _, (show (0#u32 : Std.U32).val ≤ 512 by decide), hsp1, hsp_hi,
            fun h => hsp_asked (by rcases h with h | h <;> simp [h]),
            fun hp => ⟨rfl, fun _ => hpg_ok hp⟩, hpdl_ok,
            fun hds _ => ⟨hdoc_f, rfl, hsq_le, hbh_le,
              by rw [hsm_eq (Or.inl hds)]; exact hsc_ok (Or.inl hds)⟩,
            fun hdm => ⟨hdoc_f, rfl, hsq_le, hbh_le, hsm_mrg hdm⟩,
            fun hdd => ⟨hsp_dir hdd, fun _ => ⟨hdoc_f, rfl, hsq_le, hbh_le,
              by rw [hsm_eq (Or.inr hdd)]; exact hsc_ok (Or.inr hdd)⟩⟩,
            fun _ h => absurd h Bool.false_ne_true,
            fun h => False.elim (hnot_qsa_f h),
            fun h => False.elim (hnot_qsa_b h),
            fun h => False.elim (hnot_pre_f h),
            fun h => False.elim (hnot_pre_b h)⟩
      step as ⟨r1, hr1⟩
      cases r1 with
      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok _ =>
        simp only [attn_try_branch_ok, bind_ok]
        rw [hreq_eq]
        cases is_merge
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨r2, hr2⟩
          cases r2 with
          | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok val =>
            simp only [attn_try_branch_ok, bind_ok]
            rcases val with ⟨g_blk, sc_smem⟩
            dsimp only at hr2
            obtain ⟨hg1, _, _, hlb, _, _⟩ := hr2
            exact hfinish_decode g_blk sc_smem hg1 (fun hp => (hr1 hp).2) (fun _ => hlb)
        · simp only [↓reduceIte]
          have hnot_sp : req.kind ≠ .DecodeSplitKv := fun hs => by
            have hm := hmrg_iff.mp rfl; rw [hs] at hm; cases hm
          have hnot_dd : req.kind ≠ .DecodeDirect := fun hd => by
            have hm := hmrg_iff.mp rfl; rw [hd] at hm; cases hm
          exact hfinish_decode 1#u32 0#u32 (by decide) (fun hp => (hr1 hp).2)
            (fun h => by rcases h with h | h; exact False.elim (hnot_sp h); exact False.elim (hnot_dd h))

private theorem plan_attention_qsa_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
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
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hpg0, hsq_le, hb_le⟩ := hrc
    by_cases htp : 128#u32 > facts.max_threads_per_block
    · simp only [htp, ↓reduceIte, WP.spec_ok]
    · simp only [htp, ↓reduceIte]
      have htp_le : 128 ≤ facts.max_threads_per_block.val := by scalar_tac
      have hisbwd :
          (match req.kind with
           | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
           | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
           | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, false)
           | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, false)
           | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, false)
           | .QsaForward => ok (codegen.attention.plan.AttentionScheduleKind.QsaForward, false)
           | .QsaBackward => ok (codegen.attention.plan.AttentionScheduleKind.QsaBackward, true)) ⦃ p =>
            p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .QsaBackward) ⦄ := by
        cases req.kind <;> simp
      apply attn_spec_bind_prod2 hisbwd
      intro ask is_bwd ⟨hask, hisbwd_iff⟩
      have hreq_eq : ({ req with kind := ask } : codegen.attention.plan.AttentionPlanRequest) = req := by
        cases req; cases hask; rfl
      have hnot_ds : req.kind ≠ .DecodeSplitKv := by rcases hkind with h | h <;> simp [h]
      have hnot_dm : req.kind ≠ .DecodeMerge := by rcases hkind with h | h <;> simp [h]
      have hnot_dd : req.kind ≠ .DecodeDirect := by rcases hkind with h | h <;> simp [h]
      have hnot_pf : req.kind ≠ .PrefillForward := by rcases hkind with h | h <;> simp [h]
      have hnot_pb : req.kind ≠ .PrefillBackward := by rcases hkind with h | h <;> simp [h]
      have hmk_tc : ∀ (st bq bkv sm tm : U32),
          1 ≤ st.val →
          (req.dtype = .Bf16 ∨ req.dtype = .F16) →
          16 ≤ req.head_dim.val → req.head_dim.val ≤ 256 → req.head_dim.val % 16 = 0 →
          req.head_dim = req.value_dim →
          (bq.val = 64 ∨ (facts.family = .BlackwellTcgen05Tmem ∧ is_bwd = false ∧ bq.val = 128)) →
          (bkv.val = 16 ∨ bkv.val = 32 ∨ bkv.val = 64) →
          (is_bwd = true → (facts.family = .BlackwellTcgen05Tmem ∨ facts.family = .HopperWgmmaTma) → bkv.val = 64) →
          sm.val = qsaTcSmemBytes facts.family is_bwd req.has_doc_ids req.dtype bq.val bkv.val req.head_dim.val st.val →
          sm.val ≤ facts.max_smem_bytes.val →
          tm.val ≤ facts.max_tmem_columns.val → tm.val ≤ 512 →
          (facts.family = .BlackwellTcgen05Tmem →
            (is_bwd = false → bkv.val + req.head_dim.val ≤ tm.val) ∧
            (is_bwd = true → req.head_dim.val + max bkv.val req.head_dim.val ≤ tm.val)) →
          AttentionPlanOk
            ({ family := facts.family, block_q := bq, block_kv := bkv,
               head_dim := req.head_dim, value_dim := req.value_dim,
               gqa_ratio := gqa, gqa_packed_q := false, gqa_group_tile := 1#u32,
               uses_tensor_core := true, stages := st, cluster_ctas := 1#u32,
               uses_cta_group_2 := false, threads_per_block := 128#u32,
               smem_bytes := sm, tmem_columns := tm, kv_splits := 1#u32,
               page_size := 0#u32, swizzle := .None } : codegen.attention.plan.AttentionLaunchPlan)
            req facts := by
        intro st bq bkv sm tm hst1 hbf16 hd16 hd256 hdmod hdeq hbq_ok hbkv_ok hbkv_fam hsm_eq hsm_hw htm_hw htm512 htm_bw
        have hbq_pos : bq.val > 0 := by rcases hbq_ok with h | ⟨_, _, h⟩ <;> omega
        have hbkv_pos : bkv.val > 0 := by rcases hbkv_ok with h | h | h <;> omega
        unfold AttentionPlanOk
        dsimp only
        refine ⟨rfl, rfl, rfl, hhd_pos, hvd_pos, hbq_pos, hbkv_pos,
          hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, by scalar_tac,
          hst1, by scalar_tac, by scalar_tac, htp_le,
          hsm_hw, htm_hw, htm512, by scalar_tac, by scalar_tac, fun h => False.elim (h.elim hnot_ds hnot_dm),
          fun hp => by omega, hpdl_ok,
          fun h => False.elim (hnot_ds h), fun h => False.elim (hnot_dm h),
          fun h => False.elim (hnot_dd h), fun h => False.elim (h.elim hnot_ds hnot_dd),
          fun hqf => ?_, fun hqb => ?_,
          fun h => False.elim (hnot_pf h), fun h => False.elim (hnot_pb h)⟩
        · have hf : is_bwd = false := by
            cases h : is_bwd with
            | false => rfl
            | true => have := hisbwd_iff.mp h; rw [hqf] at this; cases this
          rw [hf] at hsm_eq
          exact ⟨hpg0, by scalar_tac, hsq_le, hb_le, (fun h => by cases h),
            fun _ => ⟨hbf16, hd16, hd256, hdmod, hdeq,
              (by rcases hbq_ok with h | ⟨hbw, _, h128⟩ <;> [exact Or.inl h; exact Or.inr ⟨hbw, h128⟩]),
              hbkv_ok, hsm_eq, fun hbw => (htm_bw hbw).1 hf⟩⟩
        · have ht : is_bwd = true := hisbwd_iff.mpr hqb
          rw [ht] at hsm_eq
          have hbq64 : bq.val = 64 := by
            rcases hbq_ok with h | ⟨_, hf, _⟩
            · exact h
            · rw [ht] at hf; cases hf
          exact ⟨hpg0, by scalar_tac, hsq_le, hb_le, (fun h => by cases h),
            fun _ => ⟨hbf16, hd16, hd256, hdmod, hdeq, hbq64,
              hbkv_ok, hbkv_fam ht, hsm_eq, fun hbw => (htm_bw hbw).2 ht⟩⟩
      have hscalar_tail :
          codegen.attention.plan.plan_attention_qsa_scalar req facts gqa is_bwd ⦃ r =>
            match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
        unfold codegen.attention.plan.plan_attention_qsa_scalar
        have hdm :
            (if is_bwd = true then ok 8#u32 else ok 4#u32) ⦃ m =>
              (is_bwd = true → m.val = 8) ∧ (is_bwd = false → m.val = 4) ⦄ := by
          cases is_bwd <;> simp [WP.spec_ok]
        apply WP.spec_bind hdm
        intro dqk_mult ⟨hdm_t, hdm_f⟩
        step as ⟨r1, hr1⟩
        cases r1 with
        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok smem =>
          simp only [attn_try_branch_ok, bind_ok, WP.spec_ok, AttentionPlanOk]
          refine ⟨trivial, trivial, trivial, hhd_pos, hvd_pos, by scalar_tac, by scalar_tac,
            hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, by scalar_tac,
            by scalar_tac, by scalar_tac, by scalar_tac, htp_le,
            hr1.2, Nat.zero_le _, by scalar_tac, by scalar_tac, by scalar_tac,
            fun h => False.elim (h.elim hnot_ds hnot_dm), fun hp => by omega, hpdl_ok,
            fun h => False.elim (hnot_ds h), fun h => False.elim (hnot_dm h),
            fun h => False.elim (hnot_dd h), fun h => False.elim (h.elim hnot_ds hnot_dd),
            fun hqf => ?_, fun hqb => ?_,
            fun h => False.elim (hnot_pf h), fun h => False.elim (hnot_pb h)⟩
          · have hb_f : is_bwd = false := by
              cases h : is_bwd with
              | false => rfl
              | true => have := hisbwd_iff.mp h; rw [hqf] at this; cases this
            have hm4 := hdm_f hb_f
            exact ⟨hpg0, by scalar_tac, hsq_le, hb_le,
              fun _ => ⟨by scalar_tac, by scalar_tac, by rw [hm4] at hr1; exact hr1.1⟩,
              fun h => by cases h⟩
          · have hb_t : is_bwd = true := hisbwd_iff.mpr hqb
            have hm8 := hdm_t hb_t
            exact ⟨hpg0, by scalar_tac, hsq_le, hb_le,
              fun _ => ⟨by scalar_tac, by scalar_tac, by rw [hm8] at hr1; exact hr1.1⟩,
              fun h => by cases h⟩
      step as ⟨force_scalar⟩
      step as ⟨explicit_tc⟩
      cases force_scalar
      · rw [ite_eq_right Bool.false_ne_true]
        cases explicit_tc
        · rw [ite_eq_right Bool.false_ne_true]
          step as ⟨b_auto⟩
          cases b_auto
          · rw [ite_eq_right Bool.false_ne_true, hreq_eq]; exact hscalar_tail
          · rw [ite_eq_left rfl, hreq_eq]
            step as ⟨o, ho⟩
            cases o with
            | none => exact hscalar_tail
            | some t =>
              rcases t with ⟨st, bq, bkv, sm, tm⟩
              dsimp only at ho
              obtain ⟨hst1, hbf16, hd16, hd256, hdmod, hdeq, hbq_ok, hbkv_ok, hbkv_fam,
                hsm_eq, hsm_hw, htm_hw, htm512, htm_bw⟩ := ho
              change ok (core.result.Result.Ok _) ⦃ _ ⦄
              rw [WP.spec_ok]
              exact hmk_tc st bq bkv sm tm hst1 hbf16 hd16 hd256 hdmod hdeq hbq_ok hbkv_ok hbkv_fam
                hsm_eq hsm_hw htm_hw htm512 htm_bw
        · rw [ite_eq_left rfl, hreq_eq]
          step as ⟨o, ho⟩
          cases o with
          | none => simp only [WP.spec_ok]
          | some t =>
            rcases t with ⟨st, bq, bkv, sm, tm⟩
            dsimp only at ho
            obtain ⟨hst1, hbf16, hd16, hd256, hdmod, hdeq, hbq_ok, hbkv_ok, hbkv_fam,
              hsm_eq, hsm_hw, htm_hw, htm512, htm_bw⟩ := ho
            change ok (core.result.Result.Ok _) ⦃ _ ⦄
            rw [WP.spec_ok]
            exact hmk_tc st bq bkv sm tm hst1 hbf16 hd16 hd256 hdmod hdeq hbq_ok hbkv_ok hbkv_fam
              hsm_eq hsm_hw htm_hw htm512 htm_bw
      · rw [ite_eq_left rfl]
        cases explicit_tc
        · rw [ite_eq_right Bool.false_ne_true, hreq_eq]; exact hscalar_tail
        · rw [ite_eq_left rfl, WP.spec_ok]; trivial

/-- `gradient_widths` never panics: its sums saturate. -/
@[step]
private theorem gradient_widths_spec (makes : codegen.attention.plan.BackwardMakes) (hd dv : Std.U64) :
    codegen.attention.plan.gradient_widths makes hd dv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.gradient_widths
  obtain ⟨kg, qg, _⟩ := makes
  cases kg <;> cases qg
  · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
  · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
  · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
  · simp only [↓reduceIte, bind_ok, WP.spec_ok]

/-- `forward_row_bits` never panics: its counts saturate. -/
@[step]
private theorem forward_row_bits_spec (keys_staged : Bool) (staged_bits : Std.U64) (values_in_key : Bool)
    (hd dv bits : Std.U64) :
    codegen.attention.plan.forward_row_bits keys_staged staged_bits values_in_key hd dv bits ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.forward_row_bits
  cases keys_staged <;> cases values_in_key
  · simp only [Bool.false_eq_true, ↓reduceIte, core.num.U64.saturating_mul, bind_ok, WP.spec_ok]
  · simp only [Bool.false_eq_true, ↓reduceIte, core.num.U64.saturating_mul, bind_ok, WP.spec_ok]
  · simp only [Bool.false_eq_true, ↓reduceIte, core.num.U64.saturating_mul, bind_ok, WP.spec_ok]
  · simp only [↓reduceIte, bind_ok, WP.spec_ok]

/-- `forward_held_steps` never panics. -/
@[step]
private theorem forward_held_steps_spec (family : codegen.legalize.NvidiaIsaFamily)
    (block_q block_kv value_dim stages : Std.U32) :
    codegen.attention.plan.forward_held_steps family block_q block_kv value_dim stages ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.forward_held_steps
  cases family
  · exact (WP.spec_ok _).mpr trivial
  · exact (WP.spec_ok _).mpr trivial
  · apply WP.spec_bind (blackwell_prefill_consumers_spec block_q)
    rintro c ⟨hc1, -, -⟩
    exact WP.spec_mono (blackwell_prefill_lookahead_spec c block_kv value_dim stages 512#u32 hc1) (fun _ _ => trivial)
  · exact (WP.spec_ok _).mpr trivial

/-- `prefill_step_work` never panics: its counts saturate. -/
@[step]
private theorem prefill_step_work_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool) (block_q block_kv stages : Std.U32) :
    codegen.attention.plan.prefill_step_work req family is_bwd block_q block_kv stages ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.prefill_step_work
  simp only [core.num.U64.saturating_mul, lift, bind_ok]
  step as ⟨i, _⟩
  split <;> step*

/-- `prefill_ring_stages` never panics. -/
@[step]
private theorem prefill_ring_stages_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) (block_q block_kv stages : Std.U32) :
    codegen.attention.plan.prefill_ring_stages req facts is_bwd block_q block_kv stages ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.prefill_ring_stages
  split
  · exact (WP.spec_ok _).mpr trivial
  · simp only [lift, bind_ok]
    step as ⟨_, _⟩
    cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
      step*
    · simp only [↓reduceIte]
      step as ⟨_, _⟩
      step*

/-- A tile found with `stages` stages keeps its rows and keys deepened (`deepen_prefill`): at least one stage, and a legal
candidate with those it has. -/
private theorem deepen_prefill_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) (stages block_q block_kv : Std.U32)
    (res : codegen.attention.plan.PrefillResources) (h1 : 1 ≤ stages.val)
    (hok : PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val
      req.values_in_key req.makes req.split_grads block_q block_kv req.head_dim req.value_dim stages res) :
    codegen.attention.plan.deepen_prefill req facts is_bwd stages block_q block_kv res ⦃ t =>
      1 ≤ t.1.val ∧ PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val
        req.values_in_key req.makes req.split_grads t.2.1 t.2.2.1 req.head_dim req.value_dim t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.deepen_prefill
  step as ⟨want⟩
  apply WP.spec_bind (Pₘ := fun (p : Std.U32 × codegen.attention.plan.PrefillResources) =>
    1 ≤ p.1.val ∧ PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val
      req.values_in_key req.makes req.split_grads block_q block_kv req.head_dim req.value_dim p.1 p.2)
  · unfold codegen.attention.plan.deepen_prefill_loop
    have h1v : (1#u32 : Std.U32).val = 1 := by decide
    apply loop.spec_decr_nat
      (fun (x : Std.U32 × codegen.attention.plan.PrefillResources × Bool) =>
        want.val - x.1.val + (if x.2.2 then 1 else 0))
      (fun x => 1 ≤ x.1.val ∧ PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities
        req.staged_key_bytes.val req.values_in_key req.makes req.split_grads block_q block_kv req.head_dim req.value_dim x.1 x.2.1)
    · rintro ⟨s, r, f⟩ ⟨hs1, hsok⟩
      dsimp only at hs1 hsok ⊢
      unfold codegen.attention.plan.deepen_prefill_loop.body
      cases f
      · rw [ite_eq_right Bool.false_ne_true]
        exact (WP.spec_ok _).mpr ⟨hs1, hsok⟩
      · rw [ite_eq_left rfl]
        simp only [lift, bind_ok]
        by_cases hlt : UScalar.cast .U64 s < want
        · rw [ite_eq_left hlt]
          have hlt' : s.val < want.val := by scalar_tac
          cases ha : U32.checked_add s 1#u32 with
          | none =>
            refine (WP.spec_ok _).mpr ⟨⟨hs1, hsok⟩, ?_⟩
            show want.val - s.val + 0 < want.val - s.val + 1
            omega
          | some next =>
            have hnext := attn_u32_checked_add_some ha
            rw [h1v] at hnext
            apply WP.spec_bind (try_prefill_candidate_spec facts is_bwd req.dtype req.mask block_q block_kv
              req.head_dim req.value_dim next req.keeps_probabilities req.staged_key_bytes req.values_in_key req.makes
              req.split_grads)
            intro rr hrr
            cases rr with
            | Ok deeper =>
              have hn1 : 1 ≤ next.val := by omega
              have hdec : want.val - next.val + 1 < want.val - s.val + 1 := by omega
              exact (WP.spec_ok _).mpr ⟨⟨hn1, hrr⟩, hdec⟩
            | Err _ =>
              refine (WP.spec_ok _).mpr ⟨⟨hs1, hsok⟩, ?_⟩
              show want.val - s.val + 0 < want.val - s.val + 1
              omega
        · rw [ite_eq_right hlt]
          exact (WP.spec_ok _).mpr ⟨hs1, hsok⟩
    · exact ⟨h1, hok⟩
  · rintro ⟨s, r⟩ ⟨hs1, hsok⟩
    exact (WP.spec_ok _).mpr ⟨hs1, hsok⟩

/-- A prefill tile of `rows` rows (a forward's as its family has it where 0) has the stages asked for, or else as many
as its emission overlaps or as fit, deepened to those its part's latencies take where they fit: at least one, and a
legal candidate with them. -/
@[step]
private theorem pick_prefill_staged_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) (rows : Std.U32)
    (hfwd : rows.val = 0 → is_bwd = false) :
    codegen.attention.plan.pick_prefill_staged req facts is_bwd rows ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧ (deltaOfOutput is_bwd req.makes = true → t.1.val = 1) ∧
          PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads t.2.1 t.2.2.1 req.head_dim req.value_dim t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill_staged
  -- A delta of the output has no ring: one stage, which the loop never lowers.
  step as ⟨ringless, hring⟩
  apply WP.spec_bind (Pₘ := fun (p : codegen.legalize.NvidiaTargetFacts × Std.U32) =>
    p.1 = facts ∧ 1 ≤ p.2.val ∧ (deltaOfOutput is_bwd req.makes = true → p.2.val = 1))
  · cases ringless
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hno : deltaOfOutput is_bwd req.makes = false := hring.symm
      by_cases h : req.requested_stages > 0#u32
      · rw [ite_eq_left h, WP.spec_ok]
        have h1 : 1 ≤ req.requested_stages.val := by clear hno hring; scalar_tac
        exact ⟨rfl, h1, fun hd => absurd (hno.symm.trans hd) (by decide)⟩
      · rw [ite_eq_right h]
        step as ⟨s, h1, h3⟩
        exact ⟨h1, fun hd => absurd (hno.symm.trans hd) (by decide)⟩
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨trivial, by decide, fun _ => by decide⟩
  rintro ⟨facts1, stages⟩ ⟨hf, h1, hone⟩
  dsimp only [uncurry] at hf h1 hone ⊢
  subst hf
  unfold codegen.attention.plan.pick_prefill_staged_loop
  apply loop.spec_decr_nat (fun (s : Std.U32) => s.val)
    (fun s => 1 ≤ s.val ∧ (deltaOfOutput is_bwd req.makes = true → s.val = 1))
  · intro s ⟨hs1, hsone⟩
    unfold codegen.attention.plan.pick_prefill_staged_loop.body
    apply WP.spec_bind (pick_prefill_for_stages_spec req facts1 is_bwd rows s hfwd)
    intro r hr
    cases r with
    | Ok t =>
      obtain ⟨bq, bkv, res⟩ := t
      dsimp only
      cases ringless
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · exact (WP.spec_ok _).mpr ⟨hs1, hsone, hr⟩
        · apply WP.spec_bind (deepen_prefill_spec req facts1 is_bwd s bq bkv res hs1 hr)
          rintro ⟨s', bq', bkv', res'⟩ ⟨hs1', hok'⟩
          exact (WP.spec_ok _).mpr ⟨hs1', fun hd => absurd (hring.trans hd) (by decide), hok'⟩
      · simp only [↓reduceIte]
        exact (WP.spec_ok _).mpr ⟨hs1, hsone, hr⟩
    | Err e =>
      dsimp only
      split
      · simp only [WP.spec_ok]
      · split
        · simp only [WP.spec_ok]
        · rename_i h
          have hgt : 1 < s.val := by scalar_tac
          step as ⟨s1, hs1'⟩
          have hinv1 : 1 ≤ s1.val := by omega
          have hinv2 : deltaOfOutput is_bwd req.makes = true → s1.val = 1 := fun hd => by have := hsone hd; omega
          have hdec : s1.val < s.val := by omega
          exact ⟨hinv1, hinv2, hdec⟩
  · exact ⟨h1, hone⟩

/-- A prefill tile has the stages asked for, or one to three, at least one, and is a legal candidate with them: of the
rows asked for, or a backward's square of 64 or else 32, or a forward's as its family has it. -/
@[step]
private theorem pick_prefill_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool) :
    codegen.attention.plan.pick_prefill req facts is_bwd ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧ (deltaOfOutput is_bwd req.makes = true → t.1.val = 1) ∧
          PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads t.2.1 t.2.2.1 req.head_dim req.value_dim t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill
  by_cases hreq : req.requested_block_q > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact pick_prefill_staged_spec req facts is_bwd req.requested_block_q (fun h => absurd h (by scalar_tac))
  · simp only [hreq, ↓reduceIte]
    cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact pick_prefill_staged_spec req facts false 0#u32 (fun _ => rfl)
    · simp only [↓reduceIte]
      have hfam :
          (match facts.family with
           | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
           | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
           | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
           | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ q =>
            q.1 = facts.family ⦄ := by
        cases facts.family <;> simp [WP.spec_ok]
      apply attn_spec_bind_prod2 hfam
      intro nif is_bw hnif
      dsimp only at hnif
      have hfeq : ({ facts with family := nif } : codegen.legalize.NvidiaTargetFacts) = facts := by
        cases facts; cases hnif; rfl
      rw [hfeq]
      cases is_bw
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (pick_prefill_staged_spec req facts true 64#u32 (fun h => absurd h (by decide)))
        intro r hr
        cases r with
        | Ok _ => simp only [WP.spec_ok]; exact hr
        | Err _ =>
          apply WP.spec_bind (pick_prefill_staged_spec req facts true 32#u32 (fun h => absurd h (by decide)))
          intro r1 hr1
          cases r1 with
          | Ok _ => simp only [WP.spec_ok]; exact hr1
          | Err _ => simp only [WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_bind (pick_prefill_staged_spec req facts true 128#u32 (fun h => absurd h (by decide)))
        intro r hr
        cases r with
        | Ok _ => simp only [WP.spec_ok]; exact hr
        | Err _ =>
          apply WP.spec_bind (pick_prefill_staged_spec req facts true 64#u32 (fun h => absurd h (by decide)))
          intro r1 hr1
          cases r1 with
          | Ok _ => simp only [WP.spec_ok]; exact hr1
          | Err _ => simp only [WP.spec_ok]

/-- Whether tensor cores take a decode (`tensor_cores_take_decode`) is decided without failing. -/
@[step]
private theorem tensor_cores_take_decode_spec (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (head_dim value_dim : Std.U32) :
    codegen.attention.plan.tensor_cores_take_decode family dtype head_dim value_dim ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.tensor_cores_take_decode
  cases dtype
  · step as ⟨r, _⟩
    cases r <;> simp only [WP.spec_ok]
  · step as ⟨r, _⟩
    cases r <;> simp only [WP.spec_ok]
  · step as ⟨r, _⟩
    cases r <;> simp only [WP.spec_ok]
  all_goals simp only [WP.spec_ok]

/-- Whether pages line up with a tile of keys (`decode_pages_line_up`) is decided without failing. -/
@[step]
private theorem decode_pages_line_up_spec (page_size block_kv : Std.U32) :
    codegen.attention.plan.decode_pages_line_up page_size block_kv ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.decode_pages_line_up
  split
  · simp only [WP.spec_ok]
  · step as ⟨b, _⟩
    split
    · simp only [WP.spec_ok]
    · step as ⟨b1, _⟩
      split
      · apply WP.spec_mono (core.num.U32.is_multiple_of.spec page_size 8#u32)
        intro _ _
        trivial
      · simp only [WP.spec_ok]

/-- A decode's tile packs at least one query head and at most its rows (`decode_packed_heads`). -/
@[step]
private theorem decode_packed_heads_spec (gqa_ratio rows : Std.U32) (hrows : 1 ≤ rows.val) :
    codegen.attention.plan.decode_packed_heads gqa_ratio rows ⦃ p => 1 ≤ p.val ∧ p.val ≤ rows.val ⦄ := by
  unfold codegen.attention.plan.decode_packed_heads codegen.attention.plan.decode_packed_heads_loop
  apply loop.spec_decr_nat (fun (p : Std.U32) => p.val) (fun p => 1 ≤ p.val ∧ p.val ≤ rows.val)
  · intro p ⟨h1, hle⟩
    unfold codegen.attention.plan.decode_packed_heads_loop.body
    split
    · rename_i hgt
      have hgt' : 1 < p.val := by scalar_tac
      step as ⟨b, _⟩
      split
      · exact (WP.spec_ok _).mpr ⟨h1, hle⟩
      · step as ⟨p1, hp1⟩
        exact ⟨by omega, by omega, by omega⟩
    · exact (WP.spec_ok _).mpr ⟨h1, hle⟩
  · exact ⟨hrows, le_refl _⟩

/-- A decode's tile of keys (`pick_decode_key_tile`) is a forward tile of the request's (`pick_prefill`), at least one
stage deep. -/
@[step]
private theorem pick_decode_key_tile_spec
    (tile_req : codegen.attention.plan.AttentionPlanRequest) (page_size : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.attention.plan.pick_decode_key_tile tile_req page_size facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧
          PrefillCandOk facts false tile_req.dtype tile_req.mask tile_req.keeps_probabilities tile_req.staged_key_bytes.val tile_req.values_in_key tile_req.makes tile_req.split_grads t.2.1 t.2.2.1
            tile_req.head_dim tile_req.value_dim t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_decode_key_tile
  split
  · apply WP.spec_mono (pick_prefill_spec tile_req facts false)
    intro r hr
    cases r with
    | Err _ => trivial
    | Ok _ => exact ⟨hr.1, hr.2.2⟩
  · have hstart :
        (if page_size >= 8#u32 then
           do
           let b ← core.num.U32.is_multiple_of page_size 8#u32
           if b then ok 128#u32 else ok 0#u32
         else ok 0#u32) ⦃ _ => True ⦄ := by
      split
      · step as ⟨b, _⟩
        split <;> simp only [WP.spec_ok]
      · simp only [WP.spec_ok]
    apply WP.spec_bind hstart
    intro block_kv _
    apply WP.spec_bind (Pₘ := fun (found : core.result.Result (Std.U32 × Std.U32 × Std.U32 ×
        codegen.attention.plan.PrefillResources) codegen.attention.plan.AttentionPlanError) =>
      match found with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧
          PrefillCandOk facts false tile_req.dtype tile_req.mask tile_req.keeps_probabilities tile_req.staged_key_bytes.val tile_req.values_in_key tile_req.makes tile_req.split_grads t.2.1 t.2.2.1
            tile_req.head_dim tile_req.value_dim t.1 t.2.2.2)
    · unfold codegen.attention.plan.pick_decode_key_tile_loop
      apply loop.spec_decr_nat
        (fun (s : core.result.Result (Std.U32 × Std.U32 × Std.U32 × codegen.attention.plan.PrefillResources)
            codegen.attention.plan.AttentionPlanError × Std.U32) => s.2.val)
        (fun s => match s.1 with
          | .Err _ => True
          | .Ok t => 1 ≤ t.1.val ∧
              PrefillCandOk facts false tile_req.dtype tile_req.mask tile_req.keeps_probabilities tile_req.staged_key_bytes.val tile_req.values_in_key tile_req.makes tile_req.split_grads t.2.1 t.2.2.1
                tile_req.head_dim tile_req.value_dim t.1 t.2.2.2)
      · rintro ⟨found, bkv⟩ hinv
        unfold codegen.attention.plan.pick_decode_key_tile_loop.body
        dsimp only at hinv ⊢
        split
        · rename_i hge
          step as ⟨b6⟩
          apply WP.spec_bind (Pₘ := fun (f : core.result.Result (Std.U32 × Std.U32 × Std.U32 ×
              codegen.attention.plan.PrefillResources) codegen.attention.plan.AttentionPlanError) =>
            match f with
            | .Err _ => True
            | .Ok t => 1 ≤ t.1.val ∧
                PrefillCandOk facts false tile_req.dtype tile_req.mask tile_req.keeps_probabilities tile_req.staged_key_bytes.val tile_req.values_in_key tile_req.makes tile_req.split_grads t.2.1 t.2.2.1
                  tile_req.head_dim tile_req.value_dim t.1 t.2.2.2)
          · split
            · apply WP.spec_mono (pick_prefill_spec _ facts false)
              intro r hr
              cases r with
              | Err _ => trivial
              | Ok _ => exact ⟨hr.1, hr.2.2⟩
            · exact (WP.spec_ok _).mpr hinv
          · intro found1 hfound1
            cases found1 with
            | Ok t =>
              simp only [WP.spec_ok]
              have h0 : (0#u32 : Std.U32).val < bkv.val := by scalar_tac
              refine ⟨?_, ?_⟩ <;> first | exact hfound1 | exact h0
            | Err e =>
              dsimp only
              have h16 : 16 ≤ bkv.val := by scalar_tac
              step as ⟨bkv1, hbkv1⟩
              omega
        · exact (WP.spec_ok _).mpr hinv
      · trivial
    · intro found hfound
      cases found with
      | Ok t => exact (WP.spec_ok _).mpr hfound
      | Err _ =>
        apply WP.spec_mono (pick_prefill_spec tile_req facts false)
        intro r hr
        cases r with
        | Err _ => trivial
        | Ok _ => exact ⟨hr.1, hr.2.2⟩

/-- A decode's tile has one warpgroup's rows or two (`decode_rows`). -/
@[step]
private theorem decode_rows_spec (family : codegen.legalize.NvidiaIsaFamily) (gqa_ratio seq_q value_dim : Std.U32) :
    codegen.attention.plan.decode_rows family gqa_ratio seq_q value_dim ⦃ r => 64 ≤ r.val ∧ r.val ≤ 128 ⦄ := by
  unfold codegen.attention.plan.decode_rows
  have hfit : (UScalar.cast .U64 gqa_ratio).val * (UScalar.cast .U64 seq_q).val ≤ U64.max := by
    have h1 : (UScalar.cast .U64 gqa_ratio).val ≤ U32.max := by scalar_tac
    have h2 : (UScalar.cast .U64 seq_q).val ≤ U32.max := by scalar_tac
    rw [U32.max_eq, U64.max_eq] at *
    have := Nat.mul_le_mul h1 h2; omega
  cases family <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok]
  all_goals first
    | scalar_tac
    | (step as ⟨hold⟩
       split
       · simp only [lift, bind_ok]
         step as ⟨i2, _⟩
         split <;> simp only [WP.spec_ok] <;> scalar_tac
       · simp only [WP.spec_ok]
         scalar_tac)

@[step]
private theorem decode_tile_rows_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (family : codegen.legalize.NvidiaIsaFamily) (gqa_ratio : Std.U32) :
    codegen.attention.plan.decode_tile_rows req family gqa_ratio ⦃ r => 1 ≤ r.val ⦄ := by
  unfold codegen.attention.plan.decode_tile_rows
  split
  · rw [WP.spec_ok]; scalar_tac
  · exact WP.spec_mono (decode_rows_spec family gqa_ratio req.seq_q req.value_dim) (fun r hr => by omega)

/-- A decode's tile request on the forward (`decode_tile_request`): the decode's own, of a walk over every key of its
packed queries. -/
private theorem decode_tile_request_spec (req : codegen.attention.plan.AttentionPlanRequest) (rows packed : Std.U32) :
    codegen.attention.plan.decode_tile_request req rows packed ⦃ t =>
      ∃ s, t = { req with
        kind := .PrefillForward, seq_q := s, mask := .Full, page_size := 0#u32,
        requested_block_q := rows, requested_splits := 1#u32 } ⦄ := by
  unfold codegen.attention.plan.decode_tile_request
  step as ⟨s, _⟩
  exact ⟨s, rfl⟩

/-- Whether a forward tile fits a decode (`decode_tile_fits`) is decided without failing. -/
private theorem decode_tile_fits_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (gqa_ratio : Std.U32) :
    codegen.attention.plan.decode_tile_fits req facts gqa_ratio ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.decode_tile_fits
  step as ⟨rows, hrows⟩
  step as ⟨packed, _, _⟩
  apply WP.spec_bind (decode_tile_request_spec req rows packed)
  intro tile_req _
  apply WP.spec_bind (pick_decode_key_tile_spec tile_req req.page_size facts)
  intro r _
  cases r <;> simp only [WP.spec_ok]

/-- The merge of a split on the prefill forward (`plan_decode_merge`): of the split's `splits` parts alone, whatever
tiles the split took, every invariant `AttentionPlanOk` states of a merge. -/
private theorem plan_decode_merge_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (gqa splits : Std.U32)
    (hkind : req.kind = .DecodeMerge)
    (hsq_pos : req.seq_q.val > 0)
    (hhd_pos : req.head_dim.val > 0) (hvd_pos : req.value_dim.val > 0)
    (hq_lo : 1 ≤ req.num_q_heads.val) (hq_hi : req.num_q_heads.val ≤ 65535)
    (hgqa_eq : gqa.val = req.num_q_heads.val / req.num_kv_heads.val)
    (hgqa_ge1 : gqa.val ≥ 1) (hgqa_mod : req.num_q_heads.val % req.num_kv_heads.val = 0)
    (hpdl_ok : req.uses_pdl = true → facts.supports_pdl = true)
    (hs1 : 1 ≤ splits.val) (hs_hi : splits.val ≤ 65535)
    (hasked : req.requested_splits.val > 0 → splits = req.requested_splits) :
    codegen.attention.plan.plan_decode_merge req facts gqa splits ⦃ r =>
      match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.plan_decode_merge
  have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  have hx : codegen.attention.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_X]
  split
  · exact (WP.spec_ok _).mpr trivial
  rename_i hdoc
  have hdoc_f : req.has_doc_ids = false := by simpa using hdoc
  by_cases hsq : req.seq_q > codegen.attention.plan.CUDA_MAX_GRID_YZ
  · simp only [hsq, ↓reduceIte, WP.spec_ok]
  simp only [hsq, ↓reduceIte, lift, bind_ok]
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
  simp only [hgt, ↓reduceIte]
  have hbh_le : req.batch.val * req.num_q_heads.val ≤ 2147483647 := by
    have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
    have h2 : (UScalar.cast .U64 req.num_q_heads).val = req.num_q_heads.val := by scalar_tac
    have h3 : (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X).val = codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
    have hle : bh.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X).val := by scalar_tac
    rw [hbh, h1, h2, h3, hx] at hle; exact hle
  have hfit4 : (UScalar.cast .U64 splits).val * (4#u64 : Std.U64).val ≤ U64.max := by
    have h4 : (4#u64 : Std.U64).val = 4 := rfl
    rw [U32.cast_U64_val_eq, h4, U64.max_eq]; omega
  step as ⟨i5, _⟩
  simp only [core.num.U64.saturating_mul, bind_ok]
  split
  · exact (WP.spec_ok _).mpr trivial
  step as ⟨o, ho⟩
  cases o with
  | none => exact (WP.spec_ok _).mpr trivial
  | some bytes =>
    dsimp only at ho ⊢
    by_cases hsm : bytes > facts.max_smem_bytes
    · simp only [hsm, ↓reduceIte, WP.spec_ok]
    simp only [hsm, ↓reduceIte]
    by_cases htp : 128#u32 > facts.max_threads_per_block
    · simp only [htp, ↓reduceIte, WP.spec_ok]
    simp only [htp, ↓reduceIte, WP.spec_ok]
    have htp_le : 128 ≤ facts.max_threads_per_block.val := by scalar_tac
    have hsm_le : bytes.val ≤ facts.max_smem_bytes.val := by scalar_tac
    unfold AttentionPlanOk
    exact ⟨rfl, rfl, rfl, hhd_pos, hvd_pos, hsq_pos, (show (1#u32 : Std.U32).val > 0 by decide),
      hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, (show 1 ≤ (1#u32 : Std.U32).val by decide),
      (show 1 ≤ (1#u32 : Std.U32).val by decide), by scalar_tac, by scalar_tac, htp_le,
      hsm_le, Nat.zero_le _, (show (0#u32 : Std.U32).val ≤ 512 by decide), hs1, hs_hi,
      fun _ hpos => hasked hpos,
      fun _ => ⟨rfl, fun _ => Or.inl (by simp; scalar_tac)⟩, hpdl_ok,
      fun h => by simp [hkind] at h,
      fun _ => ⟨hdoc_f, rfl, hsq_le, hbh_le, ho⟩,
      fun h => by simp [hkind] at h,
      fun h => by simp [hkind] at h,
      fun h => by simp [hkind] at h,
      fun h => by simp [hkind] at h,
      fun h => by simp [hkind] at h,
      fun h => by simp [hkind] at h⟩

/-- A decode on the prefill forward (`plan_decode_forward`) of a `DecodeSplitKv` or `DecodeDirect` call: every invariant
of `AttentionPlanOk`, the decode's own in `DecodeForwardOk`. -/
private theorem plan_decode_forward_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (gqa : Std.U32)
    (hkind : req.kind = .DecodeSplitKv ∨ req.kind = .DecodeDirect)
    (hsq_pos : req.seq_q.val > 0) (hskv_pos : req.seq_kv.val > 0)
    (hhd_pos : req.head_dim.val > 0) (hvd_pos : req.value_dim.val > 0)
    (hq_lo : 1 ≤ req.num_q_heads.val) (hq_hi : req.num_q_heads.val ≤ 65535)
    (hgqa_eq : gqa.val = req.num_q_heads.val / req.num_kv_heads.val)
    (hgqa_ge1 : gqa.val ≥ 1) (hgqa_mod : req.num_q_heads.val % req.num_kv_heads.val = 0)
    (hpdl_ok : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.attention.plan.plan_decode_forward req facts gqa ⦃ r =>
      match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.plan_decode_forward
  have hkv_pos : 1 ≤ req.num_kv_heads.val := by
    by_contra h
    have h0 : req.num_kv_heads.val = 0 := by omega
    rw [h0, Nat.div_zero] at hgqa_eq
    omega
  have hnot_pf : req.kind ≠ .PrefillForward := by rcases hkind with h | h <;> simp [h]
  have hnot_pb : req.kind ≠ .PrefillBackward := by rcases hkind with h | h <;> simp [h]
  have hnot_dm : req.kind ≠ .DecodeMerge := by rcases hkind with h | h <;> simp [h]
  have hnot_qf : req.kind ≠ .QsaForward := by rcases hkind with h | h <;> simp [h]
  have hnot_qb : req.kind ≠ .QsaBackward := by rcases hkind with h | h <;> simp [h]
  have hk :
      (match req.kind with
       | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
       | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
       | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, false)
       | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, false)
       | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, true)
       | .QsaForward => ok (codegen.attention.plan.AttentionScheduleKind.QsaForward, false)
       | .QsaBackward => ok (codegen.attention.plan.AttentionScheduleKind.QsaBackward, false)) ⦃ p =>
        p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .DecodeDirect) ⦄ := by
    cases req.kind <;> simp
  apply attn_spec_bind_prod2 hk
  intro ask direct ⟨hask, hdirect⟩
  have hreq_eq : ({ req with kind := ask } : codegen.attention.plan.AttentionPlanRequest) = req := by
    cases req; cases hask; rfl
  rw [hreq_eq]
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · split <;> simp only [WP.spec_ok]
  intro parts_of_direct _
  apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
  · split <;> simp only [WP.spec_ok]
  intro sinks_of_split _
  split
  · exact (WP.spec_ok _).mpr trivial
  rename_i hdoc
  have hdoc_f : req.has_doc_ids = false := by simpa using hdoc
  split
  · exact (WP.spec_ok _).mpr trivial
  split
  · exact (WP.spec_ok _).mpr trivial
  step as ⟨rows, hrows⟩
  step as ⟨packed, hp1, hp_le⟩
  apply WP.spec_bind (decode_tile_request_spec req rows packed)
  rintro _ ⟨i, rfl⟩
  apply WP.spec_bind (pick_decode_key_tile_spec _ req.page_size facts)
  intro r hr
  cases r with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok val =>
    simp only [attn_try_branch_ok, bind_ok]
    rcases val with ⟨stages, block_q, block_kv, res⟩
    dsimp only at hr ⊢
    obtain ⟨hst1, hcand⟩ := hr
    have hcand' := hcand
    obtain ⟨htiles, _, hsm_max, htp128, htp1024, htp_hw, htm_hw, htm512, _⟩ := hcand'
    have hbq_pos : block_q.val > 0 := by
      cases hfam_c : facts.family with
      | BlackwellTcgen05Tmem =>
        have hq := (htiles.2.2.2.2.2.2.2.2.2.1 hfam_c).1; omega
      | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
        have hq := (htiles.2.2.2.2.2.2.2.2.2.2 (by rw [hfam_c]; intro h; cases h)).1; omega
    have hbkv_pos : block_kv.val > 0 := by have := htiles.1; omega
    simp only [lift, bind_ok]
    have hmul_fit : (UScalar.cast .U64 req.seq_q).val * (UScalar.cast .U64 packed).val ≤ U64.max := by
      have h1 : (UScalar.cast .U64 req.seq_q).val ≤ U32.max := by scalar_tac
      have h2 : (UScalar.cast .U64 packed).val ≤ U32.max := by scalar_tac
      rw [U32.max_eq, U64.max_eq] at *
      have := Nat.mul_le_mul h1 h2; omega
    step as ⟨i3, hi3⟩
    have hi3_pos : 1 ≤ i3.val := by
      have h1 : 1 ≤ (UScalar.cast .U64 req.seq_q).val := by scalar_tac
      have h2 : 1 ≤ (UScalar.cast .U64 packed).val := by scalar_tac
      rw [hi3]; exact Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (by omega) (by omega))
    step as ⟨i4, hi4⟩
    have hi5_pos : (UScalar.cast .U64 block_q).val ≠ 0 := by scalar_tac
    step as ⟨i6, hi6⟩
    have hi6_le : i6.val ≤ i4.val := by rw [hi6]; exact Nat.div_le_self _ _
    step as ⟨q_tiles, _⟩
    apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
    · split
      · step as ⟨g, _⟩
      · exact (WP.spec_ok _).mpr trivial
    intro groups _
    step as ⟨grid_x, _⟩
    apply WP.spec_bind (Pₘ := fun (h : Std.U32) =>
      h.val = (if 1 < packed.val then req.num_kv_heads.val else req.num_q_heads.val))
    · split
      · rename_i hgt
        have : 1 < packed.val := by scalar_tac
        simp only [WP.spec_ok, this, ↓reduceIte]
      · rename_i hle
        have : ¬ 1 < packed.val := by scalar_tac
        simp only [WP.spec_ok, this, ↓reduceIte]
    intro heads hheads
    have hheads_pos : 1 ≤ heads.val := by rw [hheads]; split <;> omega
    split
    · exact (WP.spec_ok _).mpr trivial
    split
    · exact (WP.spec_ok _).mpr trivial
    rename_i hbatch
    have hbatch_le : req.batch.val ≤ 65535 := by
      have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
        simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
      have : req.batch.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
      omega
    split
    · exact (WP.spec_ok _).mpr trivial
    -- Each part of the value head (`value_parts`) is a CTA of its own beside the heads of every split.
    step as ⟨parts, hparts⟩
    apply WP.spec_bind (Pₘ := fun (k : Std.U32) => 1 ≤ k.val ∧ (req.kind = .DecodeDirect → k.val = 1) ∧
      (req.kind = .DecodeSplitKv → req.requested_splits.val > 0 → k = req.requested_splits))
    · split
      · rename_i hd
        refine (WP.spec_ok _).mpr ⟨by decide, fun _ => by decide, fun hs => ?_⟩
        have := hdirect.mp hd
        rw [this] at hs
        cases hs
      · rename_i hnd
        split
        · rename_i hreq
          refine (WP.spec_ok _).mpr ⟨by scalar_tac, fun hd => absurd (hdirect.mpr hd) hnd, fun _ _ => rfl⟩
        · rename_i hreq
          step as ⟨part_ctas⟩
          step as ⟨c1, _⟩
          step as ⟨c2, _⟩
          step as ⟨ctas, _⟩
          step as ⟨i12, hi12⟩
          step as ⟨i13, hi13⟩
          have hi13_le : i13.val ≤ i12.val := by rw [hi13]; exact Nat.div_le_self _ _
          have hseq : req.seq_kv.val ≤ U32.max := by scalar_tac
          have htiles_fit : i13.val + 1 ≤ U32.max := by omega
          step as ⟨tiles, _⟩
          clear hi13_le htiles_fit hseq
          apply WP.spec_bind (u32_saturating_mul_spec facts.multiprocessors 2#u32)
          intro wave _
          apply WP.spec_mono (Rime.Facts.split_parts_spec _ tiles 1#u32 _ wave)
          intro k hk
          exact ⟨hk.1, fun hd => absurd (hdirect.mpr hd) hnd, fun _ hpos => absurd hpos (by scalar_tac)⟩
    intro kv_splits ⟨hk1, hk_dir, hk_req⟩
    step as ⟨i11, hi11⟩
    step as ⟨i13, hi13⟩
    split
    · exact (WP.spec_ok _).mpr trivial
    rename_i hfit
    have hhkp : heads.val * kv_splits.val * parts.val ≤ 65535 := by
      have hyz : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
        simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
      have hle : i13.val ≤ 65535 := by
        have : i13.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
        have hc : (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val = 65535 := by
          rw [U32.cast_U64_val_eq, hyz]
        omega
      have hm : i11.val = min U64.max ((UScalar.cast .U64 heads).val * (UScalar.cast .U64 kv_splits).val) := hi11
      have hm13 : i13.val = min U64.max (i11.val * (UScalar.cast .U64 parts).val) := hi13
      rw [U32.cast_U64_val_eq, U32.cast_U64_val_eq, U64.max_eq] at hm
      rw [U32.cast_U64_val_eq, U64.max_eq] at hm13
      have hfit_hk : heads.val * kv_splits.val ≤ 4294967295 * 4294967295 :=
        Nat.mul_le_mul (by scalar_tac) (by scalar_tac)
      have hi11v : i11.val = heads.val * kv_splits.val := by omega
      rw [hi11v] at hm13
      omega
    have hp_pos : 0 < parts.val := by rw [hparts]; exact valueParts_pos false req.value_dim.val
    have hhk : heads.val * kv_splits.val ≤ 65535 :=
      Nat.le_trans (Nat.le_mul_of_pos_right (heads.val * kv_splits.val) hp_pos) hhkp
    have hk_le : kv_splits.val ≤ 65535 := by
      have := Nat.le_mul_of_pos_left kv_splits.val hheads_pos
      omega
    apply WP.spec_bind (derive_gemm_swizzle_spec facts.family req.dtype req.head_dim)
    intro sm _
    simp only [WP.spec_ok]
    unfold AttentionPlanOk
    dsimp only
    refine ⟨rfl, rfl, rfl, hhd_pos, hvd_pos, hbq_pos, hbkv_pos,
      hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, hp1, hst1, htp128, htp1024, htp_hw,
      hsm_max, htm_hw, htm512, hk1, hk_le,
      fun hk hpos => hk_req (hk.resolve_right hnot_dm) hpos,
      fun _ => ⟨rfl, fun h => (by cases h)⟩, hpdl_ok,
      fun _ h => (by cases h), fun h => False.elim (hnot_dm h),
      fun hd => ⟨hk_dir hd, fun h => (by cases h)⟩,
      fun _ _ => ⟨hdoc_f, hp1, hbatch_le, ⟨res, hcand, rfl, rfl, rfl⟩, by rw [← hheads, ← hparts]; exact hhkp⟩,
      fun h => False.elim (hnot_qf h), fun h => False.elim (hnot_qb h),
      fun h => False.elim (hnot_pf h), fun h => False.elim (hnot_pb h)⟩

private theorem plan_attention_prefill_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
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
  apply WP.spec_bind (Pₘ := fun (p : codegen.attention.plan.AttentionScheduleKind × Bool) =>
    p.1 = req.kind ∧ (p.2 = true ↔ req.kind = .PrefillBackward))
  · cases req.kind <;> simp
  rintro ⟨ask, is_bwd⟩ ⟨hask, hisbwd_iff⟩
  dsimp only [uncurry] at hask hisbwd_iff ⊢
  have hreq_eq : ({ req with kind := ask } : codegen.attention.plan.AttentionPlanRequest) = req := by
    cases req; cases hask; rfl
  rw [hreq_eq]
  step as ⟨rc, hrc⟩
  cases rc with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hpg0, hdt, hgf, hgb⟩ := hrc
    have hnot_ds : req.kind ≠ .DecodeSplitKv := by rcases hkind with h | h <;> simp [h]
    have hnot_dm : req.kind ≠ .DecodeMerge := by rcases hkind with h | h <;> simp [h]
    have hnot_dd : req.kind ≠ .DecodeDirect := by rcases hkind with h | h <;> simp [h]
    have hnot_qf : req.kind ≠ .QsaForward := by rcases hkind with h | h <;> simp [h]
    have hnot_qb : req.kind ≠ .QsaBackward := by rcases hkind with h | h <;> simp [h]
    have hmk : ∀ (st bq bkv : U32) (res : codegen.attention.plan.PrefillResources),
        1 ≤ st.val → (deltaOfOutput is_bwd req.makes = true → st.val = 1) →
        PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads bq bkv req.head_dim req.value_dim st res →
        (do
          let swizzle ← codegen.gemm.plan.derive_gemm_swizzle facts.family req.dtype req.head_dim
          ok (core.result.Result.Ok (E := codegen.attention.plan.AttentionPlanError)
            ({ family := facts.family, block_q := bq, block_kv := bkv,
               head_dim := req.head_dim, value_dim := req.value_dim,
               gqa_ratio := gqa, gqa_packed_q := false, gqa_group_tile := 1#u32,
               uses_tensor_core := true, stages := st,
               cluster_ctas := 1#u32, uses_cta_group_2 := false,
               threads_per_block := res.threads_per_block, smem_bytes := res.smem_bytes,
               tmem_columns := res.tmem_columns, kv_splits := 1#u32, page_size := 0#u32,
               swizzle } : codegen.attention.plan.AttentionLaunchPlan))) ⦃ r =>
          match r with | .Err _ => True | .Ok p => AttentionPlanOk p req facts ⦄ := by
      intro st bq bkv res hst1 hst_one hcand
      apply WP.spec_bind (derive_gemm_swizzle_spec facts.family req.dtype req.head_dim)
      intro swizzle _
      simp only [WP.spec_ok, AttentionPlanOk]
      obtain ⟨htiles, hsm_min, hsm_max, htp128, htp256, htp_hw, htm_hw, htm512, htm_bw⟩ := hcand
      have hbq_pos : bq.val > 0 := by
        cases hfam_c : facts.family with
        | BlackwellTcgen05Tmem =>
          have hq := (htiles.2.2.2.2.2.2.2.2.2.1 hfam_c).1; omega
        | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
          have hq := (htiles.2.2.2.2.2.2.2.2.2.2 (by rw [hfam_c]; intro h; cases h)).1; omega
      have hbkv_pos : bkv.val > 0 := by have := htiles.1; omega
      refine ⟨trivial, trivial, trivial, hhd_pos, hvd_pos, hbq_pos, hbkv_pos,
        hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, by scalar_tac, hst1, htp128, htp256, htp_hw,
        hsm_max, htm_hw, htm512, by scalar_tac, by scalar_tac, fun h => False.elim (h.elim hnot_ds hnot_dm),
        fun hp => by omega, hpdl_ok,
        fun h => False.elim (hnot_ds h), fun h => False.elim (hnot_dm h),
        fun h => False.elim (hnot_dd h), fun h => False.elim (h.elim hnot_ds hnot_dd),
        fun h => False.elim (hnot_qf h), fun h => False.elim (hnot_qb h),
        fun hpf => ?_, fun hpb => ?_⟩
      · have hf : is_bwd = false := by
          cases h : is_bwd with
          | false => rfl
          | true => have := hisbwd_iff.mp h; rw [hpf] at this; cases this
        obtain ⟨hg1, hgp, hg2⟩ := hgf (by simp [walksKeys, hf])
        rw [hf] at htiles hsm_min hgp
        refine ⟨hpg0, hg1, hgp, hg2, htiles, by simpa [deltaOfOutput, backwardWalksKeys] using hsm_min, fun hbw => ?_⟩
        obtain ⟨hc32, _, hcf⟩ := htm_bw hbw
        exact ⟨hc32, by simpa [hf] using hcf hf⟩
      · have ht : is_bwd = true := hisbwd_iff.mpr hpb
        -- A delta of the output or stationary `dQ` pass runs on a forward's grid; a delta call takes no 8 bits.
        have hgrid : (if deltaOfOutput true req.makes || backwardWalksKeys true req.makes then req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.seq_q.val ≤ 2147483647
            else req.batch.val * req.num_kv_heads.val ≤ 65535 ∧ req.seq_kv.val ≤ 2147483647) := by
          cases hd : deltaOfOutput true req.makes <;> cases hwk : backwardWalksKeys true req.makes
          · simp only [Bool.or_false, Bool.false_eq_true, ↓reduceIte]
            exact hgb (by simp [walksKeys, ht, hd, hwk])
          · simp only [Bool.or_true, ↓reduceIte]
            obtain ⟨hq1, _, hq3⟩ := hgf (by simp [walksKeys, ht, hd, hwk])
            exact ⟨hq1, hq3⟩
          · simp only [Bool.true_or, ↓reduceIte]
            obtain ⟨hq1, _, hq3⟩ := hgf (by simp [walksKeys, ht, hd, hwk])
            exact ⟨hq1, hq3⟩
          · simp only [Bool.true_or, ↓reduceIte]
            obtain ⟨hq1, _, hq3⟩ := hgf (by simp [walksKeys, ht, hd, hwk])
            exact ⟨hq1, hq3⟩
        rw [ht, prefillLocalDv_bwd] at hsm_min
        rw [ht] at htiles hst_one
        refine ⟨hpg0, fun hq => hdt ht hq, hgrid, hst_one, htiles, by simpa using hsm_min, fun hbw => ?_⟩
        obtain ⟨hc32, hcb, _⟩ := htm_bw hbw
        exact ⟨hc32, by simpa [ht] using hcb ht⟩
    step as ⟨r1, hr1⟩
    cases r1 with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok t =>
      obtain ⟨st, bq, bkv, res⟩ := t
      simp only [attn_try_branch_ok, bind_ok]
      exact hmk st bq bkv res hr1.1 hr1.2.1 hr1.2.2

/-- The step of a tile's columns of a head (`checked_tile_cols`): the products' `K`, 32 of an 8-bit type and 16 of any
other. -/
def tileStep (dtype : codegen.ir.MmaDType) : Nat := if mmaElemBits dtype = 8 then 32 else 16

private theorem tileStep_cases (dtype : codegen.ir.MmaDType) : tileStep dtype = 16 ∨ tileStep dtype = 32 := by
  unfold tileStep; split <;> simp

/-- The request a plan of a call is planned on (`derive_attention_plan`): the call's own, or its heads as wide as their
tiles (`checked_tile_cols`), each rounded up to a whole step (`tileStep`). -/
def PlannedOn (req planned : codegen.attention.plan.AttentionPlanRequest) : Prop :=
  planned = req ∨ ∃ h v : Std.U32, h.val = alignUp req.head_dim.val (tileStep req.dtype) ∧
    v.val = alignUp req.value_dim.val (tileStep req.dtype) ∧ planned = { req with head_dim := h, value_dim := v }

/-- A request planned on for a call keeps the call's every field but the heads' widths, which it widens. -/
private theorem planned_on_request {req t : codegen.attention.plan.AttentionPlanRequest} (hp : PlannedOn req t) :
    t.kind = req.kind ∧ t.seq_q = req.seq_q ∧ t.seq_kv = req.seq_kv ∧ t.num_q_heads = req.num_q_heads ∧
      t.num_kv_heads = req.num_kv_heads ∧ t.uses_pdl = req.uses_pdl ∧ t.requested_splits = req.requested_splits ∧
      req.head_dim.val ≤ t.head_dim.val ∧ req.value_dim.val ≤ t.value_dim.val := by
  rcases hp with rfl | ⟨h, v, hh, hv, rfl⟩
  · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, Nat.le_refl _, Nat.le_refl _⟩
  · refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
    · show req.head_dim.val ≤ h.val
      rw [hh]; unfold alignUp
      rcases tileStep_cases req.dtype with hs | hs <;> rw [hs] <;> omega
    · show req.value_dim.val ≤ v.val
      rw [hv]; unfold alignUp
      rcases tileStep_cases req.dtype with hs | hs <;> rw [hs] <;> omega

/-- A plan certified on a request planned on for a call is the call's. -/
private theorem planned_spec {req t : codegen.attention.plan.AttentionPlanRequest}
    {facts : codegen.legalize.NvidiaTargetFacts}
    {m : Result (core.result.Result codegen.attention.plan.AttentionLaunchPlan codegen.attention.plan.AttentionPlanError)}
    (hp : PlannedOn req t) (hfit : req.values_in_key = true → req.value_dim.val ≤ req.head_dim.val)
    (h : m ⦃ r => match r with | .Err _ => True | .Ok p => AttentionPlanOk p t facts ⦄) :
    m ⦃ r => match r with
      | .Err _ => True
      | .Ok p => (req.values_in_key = true → req.value_dim.val ≤ req.head_dim.val) ∧
          ∃ planned, PlannedOn req planned ∧ AttentionPlanOk p planned facts ⦄ :=
  WP.spec_mono h (fun r hr => by
    cases r with
    | Err _ => trivial
    | Ok p => exact ⟨hfit, t, hp, hr⟩)

/-- A tile's columns of a head (`checked_tile_cols`) are at least the head's. -/
@[step]
private theorem checked_tile_cols_spec (dtype : codegen.ir.MmaDType) (width : Std.U32) :
    codegen.attention.plan.checked_tile_cols dtype width ⦃ r =>
      match r with
      | none => True
      | some c => c.val = alignUp width.val (tileStep dtype) ⦄ := by
  unfold codegen.attention.plan.checked_tile_cols
  have hbits : codegen.ir.MmaDType.element_bits dtype ⦃ b => b.val = mmaElemBits dtype ⦄ := by
    cases dtype <;> simp [codegen.ir.MmaDType.element_bits, mmaElemBits]
  have hstep : ∀ step : Std.U32, step.val = tileStep dtype → codegen.ir.checked_align_up width step ⦃ r =>
      match r with
      | none => True
      | some c => c.val = alignUp width.val (tileStep dtype) ⦄ := fun step hs =>
    WP.spec_mono (checked_align_up_spec width step) (fun r hr => by
      cases r with
      | none => trivial
      | some c =>
        obtain ⟨_, _, h1, h2, h3⟩ := hr
        rw [hs] at h2 h3
        have ha : tileStep dtype = 8 ∨ tileStep dtype = 16 ∨ tileStep dtype = 32 ∨ tileStep dtype = 64 := by
          rcases tileStep_cases dtype with h | h <;> simp [h]
        exact alignUp_eq_of_bounds ha h1 h2 h3)
  apply WP.spec_bind hbits
  intro b hb
  split
  · rename_i h8
    simp only [bind_ok]
    apply hstep
    have h8' : mmaElemBits dtype = 8 := by simp [← hb, h8]
    simp [tileStep, h8']
  · rename_i h8
    simp only [bind_ok]
    apply hstep
    have h8' : mmaElemBits dtype ≠ 8 := fun h => h8 (by scalar_tac)
    simp [tileStep, h8']

/-- The request a tensor-core plan takes (`tiled_request`) is planned on for the call. -/
@[step]
private theorem tiled_request_spec (req : codegen.attention.plan.AttentionPlanRequest) :
    codegen.attention.plan.tiled_request req ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => PlannedOn req t ⦄ := by
  unfold codegen.attention.plan.tiled_request
  have hbits : codegen.ir.MmaDType.element_bits req.dtype ⦃ b => b.val = mmaElemBits req.dtype ∧ b.val ≠ 0 ⦄ := by
    cases req.dtype <;> simp [codegen.ir.MmaDType.element_bits, mmaElemBits]
  apply WP.spec_bind hbits
  rintro b ⟨_, hb0⟩
  step as ⟨granule, _⟩
  step as ⟨b1, _⟩
  split
  · step as ⟨b2, _⟩
    split
    · step as ⟨o, ho⟩
      step as ⟨o1, ho1⟩
      cases o with
      | none => simp only [WP.spec_ok]
      | some h =>
        cases o1 with
        | none => simp only [WP.spec_ok]
        | some v =>
          simp only [WP.spec_ok]
          exact Or.inr ⟨h, v, ho, ho1, rfl⟩
    · simp only [WP.spec_ok]
  · simp only [WP.spec_ok]

/-- Where a decode runs (`decode_runs_on_forward`) is decided without failing: of its heads as wide as the forward's
tiles (`tiled_request`). -/
@[step]
private theorem decode_runs_on_forward_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (gqa_ratio : Std.U32) :
    codegen.attention.plan.decode_runs_on_forward req facts gqa_ratio ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.decode_runs_on_forward
  apply WP.spec_bind (tiled_request_spec req)
  intro r _
  cases r with
  | Err _ => simp only [WP.spec_ok]
  | Ok tiled =>
    dsimp only
    step as ⟨takes⟩
    split
    · exact decode_tile_fits_spec tiled facts gqa_ratio
    · simp only [WP.spec_ok]

/-- `derive_attention_plan` never panics and certifies every GQA, paged-KV, split-KV, direct-decode,
tensor-core QSA, CUDA grid, per-family tile legality, thread, layout-size SMEM lower/upper, TMEM,
stage, and PDL invariant in `AttentionPlanOk`, of the request it plans on (`PlannedOn`): the call's own, or on the
tensor cores its heads as wide as their tiles. -/
theorem derive_attention_plan_sound
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.attention.plan.derive_attention_plan req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => (req.values_in_key = true → req.value_dim.val ≤ req.head_dim.val) ∧
          ∃ planned, PlannedOn req planned ∧ AttentionPlanOk p planned facts ⦄ := by
  unfold codegen.attention.plan.derive_attention_plan
  step as ⟨rc, hrc⟩
  cases rc with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok gqa =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hsq_pos, hhd_pos, hvd_pos, hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, hpdl_ok, hskv_pos, _, hfit⟩ := hrc
    step as ⟨tiled, htiled⟩
    step as ⟨on_forward⟩
    -- The vector decode and QSA plan the call's own request.
    have hdecode := fun hk => planned_spec (Or.inl rfl) hfit
      (plan_attention_decode_spec req facts gqa hk hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok)
    have hqsa := fun hk => planned_spec (Or.inl rfl) hfit
      (plan_attention_qsa_spec req facts gqa hk hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok)
    cases tiled with
    | Err _ =>
      -- No tile takes the heads: no tensor core plans them.
      cases hkind : req.kind
      · simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      · simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      · cases on_forward
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdecode (Or.inl hkind)
        · simp only [↓reduceIte, attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      · cases on_forward
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdecode (Or.inr (Or.inl hkind))
        · simp only [↓reduceIte, attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      · cases on_forward
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdecode (Or.inr (Or.inr hkind))
        · simp only [↓reduceIte, attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      · exact hqsa (Or.inl hkind)
      · exact hqsa (Or.inr hkind)
    | Ok t =>
      -- The tensor cores plan the tiled request, whose facts are the call's but for its wider heads.
      obtain ⟨hk, hsq, hskv, hnq, hnkv, hpdl, hrs, hhd, hvd⟩ := planned_on_request htiled
      have hhd_t : t.head_dim.val > 0 := by omega
      have hvd_t : t.value_dim.val > 0 := by omega
      have hsq_t : t.seq_q.val > 0 := by rw [hsq]; exact hsq_pos
      have hskv_t : t.seq_kv.val > 0 := by rw [hskv]; exact hskv_pos
      have hq_lo_t : 1 ≤ t.num_q_heads.val := by rw [hnq]; exact hq_lo
      have hq_hi_t : t.num_q_heads.val ≤ 65535 := by rw [hnq]; exact hq_hi
      have hgqa_eq_t : gqa.val = t.num_q_heads.val / t.num_kv_heads.val := by rw [hnq, hnkv]; exact hgqa_eq
      have hgqa_mod_t : t.num_q_heads.val % t.num_kv_heads.val = 0 := by rw [hnq, hnkv]; exact hgqa_mod
      have hpdl_t : t.uses_pdl = true → facts.supports_pdl = true := by rw [hpdl]; exact hpdl_ok
      have hprefill := fun hk' => planned_spec htiled hfit
        (plan_attention_prefill_spec t facts gqa hk' hhd_t hvd_t hq_lo_t hq_hi_t hgqa_eq_t hgqa_ge1 hgqa_mod_t hpdl_t)
      have hforward := fun hk' => planned_spec htiled hfit
        (plan_decode_forward_spec t facts gqa hk' hsq_t hskv_t hhd_t hvd_t hq_lo_t hq_hi_t hgqa_eq_t hgqa_ge1 hgqa_mod_t hpdl_t)
      cases hkind : req.kind
      · simp only [attn_try_branch_ok, bind_ok]
        exact hprefill (Or.inl (hk.trans hkind))
      · simp only [attn_try_branch_ok, bind_ok]
        exact hprefill (Or.inr (hk.trans hkind))
      · cases on_forward
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdecode (Or.inl hkind)
        · simp only [↓reduceIte, attn_try_branch_ok, bind_ok]
          exact hforward (Or.inl (hk.trans hkind))
      · cases on_forward
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdecode (Or.inr (Or.inl hkind))
        · -- The merge of the parts its split takes, of their count alone.
          simp only [↓reduceIte, attn_try_branch_ok, bind_ok]
          have hfwd := plan_decode_forward_spec { t with kind := .DecodeSplitKv, has_sinks := false } facts gqa (Or.inl rfl)
            hsq_t hskv_t hhd_t hvd_t hq_lo_t hq_hi_t hgqa_eq_t hgqa_ge1 hgqa_mod_t hpdl_t
          refine WP.spec_bind hfwd (fun r1 hr1 => ?_)
          cases r1 with
          | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok parts =>
            simp only [attn_try_branch_ok, bind_ok]
            unfold AttentionPlanOk at hr1
            exact planned_spec (Or.inl rfl) hfit (plan_decode_merge_spec req facts gqa parts.kv_splits hkind hsq_pos hhd_pos
              hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok hr1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
              hr1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
              (fun hpos => (hr1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 (Or.inl rfl)
                (show t.requested_splits.val > 0 by rw [hrs]; exact hpos)).trans hrs))
      · cases on_forward
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hdecode (Or.inr (Or.inr hkind))
        · simp only [↓reduceIte, attn_try_branch_ok, bind_ok]
          exact hforward (Or.inr (hk.trans hkind))
      · exact hqsa (Or.inl hkind)
      · exact hqsa (Or.inr hkind)

/-- `derive_vector_decode_plan` never panics and certifies the vector kernels' plan of a decode call (`DecodeSplitKv`,
`DecodeMerge`, `DecodeDirect`) as `AttentionPlanOk`; it plans no other kind. -/
theorem derive_vector_decode_plan_sound
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.attention.plan.derive_vector_decode_plan req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => AttentionPlanOk p req facts ⦄ := by
  unfold codegen.attention.plan.derive_vector_decode_plan
  step as ⟨rc, hrc⟩
  cases rc with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok gqa =>
    simp only [attn_try_branch_ok, bind_ok]
    obtain ⟨hsq_pos, hhd_pos, hvd_pos, hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, hpdl_ok, _, _⟩ := hrc
    cases hkind : req.kind
    · exact (WP.spec_ok _).mpr trivial
    · exact (WP.spec_ok _).mpr trivial
    · exact plan_attention_decode_spec req facts gqa (Or.inl hkind) hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_decode_spec req facts gqa (Or.inr (Or.inl hkind)) hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact plan_attention_decode_spec req facts gqa (Or.inr (Or.inr hkind)) hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok
    · exact (WP.spec_ok _).mpr trivial
    · exact (WP.spec_ok _).mpr trivial

end Rime.Ptx
